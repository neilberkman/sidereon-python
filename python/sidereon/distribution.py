"""Exact GNSS product acquisition from explicit public distributors.

Product identity is independent from transport.  This module keeps that
boundary explicit while adding authenticated NASA CDDIS/Earthdata access to
the existing direct-analysis-center and caller-provided input paths.
"""

from __future__ import annotations

import datetime as dt
import ftplib
import hashlib
import io
import json
import os
import socket
import time
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from http.cookiejar import CookieJar
from pathlib import Path
from typing import (
    Any,
    Callable,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    cast,
)
from urllib.parse import urlsplit, urlunsplit

import httpx
import ncompress

import sidereon
from sidereon import _exact_cache
from sidereon import data as _data
from sidereon._compression import (
    GzipIntegrityError,
    GzipSizeLimitError,
    gunzip_members,
)
from sidereon._deadline import DownloadDeadline, check_total_timeout
from sidereon._ingress import _STREAM_CHUNK_BYTES, append_bounded
from sidereon._netrc import (
    MalformedNetrc,
    basic_credentials,
    netrc_login,
    read_netrc,
)
from sidereon._sidereon import (
    _PRODUCT_CACHE_LAYOUT_ROOT,
    _validate_unix_compress,
)
from sidereon._sidereon import (
    _candidate_walk_step as _core_candidate_walk_step,
)
from sidereon._sidereon import (
    _catalog_failed_attempt as _core_catalog_failed_attempt,
)
from sidereon._sidereon import (
    _catalog_source_continues as _core_catalog_source_continues,
)
from sidereon._sidereon import (
    _exact_product_set_mismatch as _core_exact_product_set_mismatch,
)
from sidereon._sidereon import (
    _failure_from_status as _core_failure_from_status,
)
from sidereon._sidereon import (
    _failure_is_own_host as _core_failure_is_own_host,
)
from sidereon._sidereon import (
    _failure_outcome as _core_failure_outcome,
)
from sidereon._sidereon import (
    _is_transport_failure_detail as _core_is_transport_failure_detail,
)
from sidereon._sidereon import (
    _product_cache_alternatives as _core_product_cache_alternatives,
)
from sidereon._sidereon import (
    _product_cache_relpath as _core_product_cache_relpath,
)
from sidereon._sidereon import (
    _product_request_target as _core_product_request_target,
)
from sidereon._sidereon import (
    _product_served_by_cached as _core_product_served_by_cached,
)
from sidereon._sidereon import (
    _resolve_product_redirect as _core_resolve_product_redirect,
)
from sidereon._sidereon import (
    data_distribution_location_for_identity as _core_distribution_location,
)
from sidereon._sidereon import data_product_identity as _core_product_identity


class DistributionSource(Enum):
    """Public distributor or caller-provided input for an exact product."""

    DIRECT = "direct"
    NASA_CDDIS = "nasa_cddis"
    LOCAL_FILE = "local_file"
    IN_MEMORY = "in_memory"


@dataclass(frozen=True)
class Distribution:
    """One allowed distributor and any source-specific caller input."""

    source: DistributionSource
    path: Optional[str] = None
    content: Optional[bytes] = field(default=None, repr=False, compare=False)
    compression: Optional[str] = None

    def __post_init__(self) -> None:
        if self.source is DistributionSource.LOCAL_FILE:
            if not self.path or self.content is not None:
                raise ValueError("local_file distribution requires path only")
        elif self.source is DistributionSource.IN_MEMORY:
            if self.content is None or self.path is not None:
                raise ValueError("in_memory distribution requires content only")
        elif self.path is not None or self.content is not None:
            raise ValueError("network distributions do not accept path or content")
        if self.compression not in (None, "none", "gzip", "unix_compress", "auto"):
            raise ValueError(
                "compression must be none, gzip, unix_compress, auto, or None"
            )

    @classmethod
    def direct(cls) -> "Distribution":
        return cls(DistributionSource.DIRECT)

    @classmethod
    def nasa_cddis(cls) -> "Distribution":
        return cls(DistributionSource.NASA_CDDIS)

    @classmethod
    def local_file(
        cls, path: Union[str, os.PathLike[str]], *, compression: str = "auto"
    ) -> "Distribution":
        return cls(
            DistributionSource.LOCAL_FILE, path=os.fspath(path), compression=compression
        )

    @classmethod
    def in_memory(cls, content: bytes, *, compression: str = "auto") -> "Distribution":
        return cls(
            DistributionSource.IN_MEMORY,
            content=bytes(content),
            compression=compression,
        )


@dataclass(frozen=True)
class ProductIdentity:
    """Exact public GNSS product identity, independent of distributor."""

    family: str
    analysis_center: str
    publisher: str
    solution_class: str
    campaign: str
    filename_version: int
    date: dt.date
    issue: str
    span: str
    sample: str
    official_filename: str
    format: str
    format_version: Optional[str] = None
    prediction_horizon_days: Optional[int] = None

    @property
    def key(self) -> str:
        """Stable cache key that retains every exact-request discriminator."""
        _validate_requested_identity(self)
        fields = (
            self.family,
            self.analysis_center,
            self.publisher,
            self.solution_class,
            self.campaign,
            str(self.filename_version),
            self.date.isoformat(),
            self.issue,
            self.span,
            self.sample,
            self.official_filename,
            self.format,
            self.format_version or "",
            ""
            if self.prediction_horizon_days is None
            else str(self.prediction_horizon_days),
        )
        digest = hashlib.sha256("\x00".join(fields).encode("ascii")).hexdigest()[:20]
        return f"{self.publisher.lower()}-{self.solution_class}-{digest}"

    def to_dict(self) -> dict:
        value = asdict(self)
        value["date"] = self.date.isoformat()
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "ProductIdentity":
        fields = dict(value)
        fields["date"] = dt.date.fromisoformat(str(fields["date"]))
        return cls(**fields)  # type: ignore[arg-type]


@dataclass(frozen=True)
class ProductRequest:
    """Exact product identity and ordered acceptable distributors."""

    identity: ProductIdentity
    distributors: Tuple[Distribution, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "distributors", tuple(self.distributors))
        if not self.distributors:
            raise ValueError("exact product request requires at least one distributor")


@dataclass(frozen=True)
class EarthdataAuth:
    """Caller-supplied Earthdata credential mechanism.

    Bearer tokens and netrc-derived passwords are excluded from repr/equality
    and are never copied into failures or provenance.
    """

    bearer_token: Optional[str] = field(default=None, repr=False, compare=False)
    use_netrc: bool = False
    netrc_path: Optional[str] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.bearer_token is not None and not self.bearer_token.strip():
            raise ValueError("bearer_token must not be blank")
        if self.bearer_token is not None and any(
            byte in self.bearer_token for byte in "\r\n"
        ):
            raise ValueError("bearer_token must not contain CR or LF")
        if self.bearer_token is not None and self.use_netrc:
            raise ValueError("choose bearer_token or netrc, not both")

    @classmethod
    def bearer(cls, token: str) -> "EarthdataAuth":
        return cls(bearer_token=token)

    @classmethod
    def from_netrc(
        cls, path: Optional[Union[str, os.PathLike[str]]] = None
    ) -> "EarthdataAuth":
        return cls(use_netrc=True, netrc_path=None if path is None else os.fspath(path))

    @property
    def configured(self) -> bool:
        return self.bearer_token is not None or self.use_netrc


@dataclass(frozen=True)
class SourceFailure:
    """Sanitized structured failure from one explicitly allowed source.

    ``error_type`` is a canonical acquisition-failure spelling. ``detail`` says
    why the transport failed for ``transport_failure`` (``timeout``,
    ``connection``, ``ftp_perm``, ``other`` or ``http_<number>``) and what the
    HTTP client did for ``http_client_failure``. A failure no canonical case
    describes is ``unclassified_failure``, and ``detail`` then keeps its raw
    type and text. ``detail`` is None for every other type, and for a transport
    failure from a record written before 4.10.0. ``status`` is an HTTP status
    (100-599) or None. ``outcome`` follows from the other fields.
    """

    source: DistributionSource
    error_type: str
    message: str
    url: Optional[str] = None
    status: Optional[int] = None
    detail: Optional[str] = None

    @property
    def outcome(self) -> Optional[str]:
        """How the attempt counts for the next source and the next candidate.

        ``not_published``, ``offline_miss``, ``retired``, ``not_carried``,
        ``unavailable``, ``rejected``, ``login_failed`` or ``cache_failed``;
        :func:`sidereon.data.fetch_merged_sp3` says what each does. None for an
        ``error_type`` that only merge reports of schemas 1 and 2 have.
        """
        if self.error_type not in _data._ACQUISITION_FAILURE_TYPES:
            return None
        return _core_failure_outcome(
            self.error_type,
            self.source.value,
            self.status,
            self.detail,
            self.url,
        )

    def to_dict(self) -> dict:
        out = {
            "source": self.source.value,
            "error_type": self.error_type,
            "message": self.message,
            "url": self.url,
            "status": self.status,
        }
        if self.outcome is not None:
            out["outcome"] = self.outcome
        if self.error_type == UNCLASSIFIED_FAILURE or self.detail is not None:
            out["detail"] = self.detail
        return out

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "SourceFailure":
        # Use the same exact field/type/status/detail rules as persisted report
        # parsing. String coercion here would turn malformed JSON into a
        # different record and silently discard detail on classified failures.
        failure = _data._exact_source_failure(value)
        if failure.error_type not in _data._ACQUISITION_FAILURE_TYPES:
            raise ValueError("source failure error_type is not canonical")
        return failure


@dataclass(frozen=True)
class AcquisitionProvenance:
    """Reproducible, secret-free provenance for a successful acquisition."""

    requested_identity: ProductIdentity
    resolved_identity: ProductIdentity
    publisher: str
    distribution_source: DistributionSource
    official_filename: str
    original_url: Optional[str]
    final_url: Optional[str]
    retrieved_at: str
    byte_length: int
    sha256: str
    etag: Optional[str]
    last_modified: Optional[str]
    cache_hit: bool
    archive_compression: str
    archive_byte_length: int
    archive_sha256: str
    attempts: Tuple[SourceFailure, ...] = ()

    def to_dict(self) -> dict:
        value = asdict(self)
        value["requested_identity"] = self.requested_identity.to_dict()
        value["resolved_identity"] = self.resolved_identity.to_dict()
        value["distribution_source"] = self.distribution_source.value
        # Earlier versions read this record in a shared cache. They refuse an
        # outcome, and a detail of any other than an unclassified failure.
        value["attempts"] = [
            {
                name: item
                for name, item in attempt.to_dict().items()
                if name != "outcome"
                and (name != "detail" or attempt.error_type == UNCLASSIFIED_FAILURE)
            }
            for attempt in self.attempts
        ]
        value["schema_version"] = 1
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "AcquisitionProvenance":
        attempts = cast(Sequence[Mapping[str, object]], value.get("attempts", []))
        return cls(
            requested_identity=ProductIdentity.from_dict(
                cast(Mapping[str, object], value["requested_identity"])
            ),
            resolved_identity=ProductIdentity.from_dict(
                cast(Mapping[str, object], value["resolved_identity"])
            ),
            publisher=str(value["publisher"]),
            distribution_source=DistributionSource(str(value["distribution_source"])),
            official_filename=str(value["official_filename"]),
            original_url=None
            if value.get("original_url") is None
            else str(value["original_url"]),
            final_url=None
            if value.get("final_url") is None
            else str(value["final_url"]),
            retrieved_at=str(value["retrieved_at"]),
            byte_length=int(str(value["byte_length"])),
            sha256=str(value["sha256"]),
            etag=None if value.get("etag") is None else str(value["etag"]),
            last_modified=(
                None
                if value.get("last_modified") is None
                else str(value["last_modified"])
            ),
            cache_hit=bool(value["cache_hit"]),
            archive_compression=str(value["archive_compression"]),
            archive_byte_length=int(str(value["archive_byte_length"])),
            archive_sha256=str(value["archive_sha256"]),
            attempts=tuple(SourceFailure.from_dict(item) for item in attempts),
        )


@dataclass(frozen=True)
class AcquiredProduct:
    """Verified local product path plus acquisition provenance."""

    path: str
    provenance: AcquisitionProvenance


class AcquisitionError(_data.DataError):
    """Base class for exact-acquisition failures."""

    code = "acquisition_error"


class UnsupportedDistribution(AcquisitionError):
    code = "unsupported_distribution"


class HttpAcquisitionError(AcquisitionError):
    """HTTP failure carrying only a sanitized public URL and status."""

    def __init__(self, status: int, url: str, message: str) -> None:
        self.status = status
        self.url = _sanitize_url(url)
        super().__init__(f"{message} ({status}) at {self.url}")


class ProductNotPublished(HttpAcquisitionError):
    code = "product_not_published"


class AuthenticationRequired(HttpAcquisitionError):
    code = "authentication_required"


class AuthenticationFailed(HttpAcquisitionError):
    code = "authentication_failed"


class AuthorizationDenied(HttpAcquisitionError):
    code = "authorization_denied"


class _AddressFailure(AcquisitionError):
    """A failure at a sanitized public address, with the HTTP status if one
    belongs to it."""

    def __init__(
        self,
        message: str,
        *,
        url: Optional[str] = None,
        status: Optional[int] = None,
    ) -> None:
        self.url = None if url is None else _sanitize_url(url)
        self.status = status
        super().__init__(message)


class RedirectPolicyFailure(_AddressFailure):
    """A redirect was refused. ``status`` is that of the redirect."""

    code = "redirect_policy_failure"


class RetiredEndpoint(HttpAcquisitionError):
    code = "retired_endpoint"


class MalformedUrl(_AddressFailure):
    """The first address of a request was refused: no HTTPS address, or a host or
    port the source does not have."""

    code = "malformed_url"


class TransportFailure(AcquisitionError):
    code = "transport_failure"

    def __init__(self, kind: str, url: str) -> None:
        self.kind = kind
        self.url = _sanitize_url(url)
        self.status: Optional[int] = None
        super().__init__(f"{kind} transport failure for {self.url}")


class HttpStatusFailure(TransportFailure):
    """An HTTP status (100-599) the acquisition assigns no more specific
    failure.

    A subclass of :class:`TransportFailure`, which it was before it had its
    own code; ``kind`` is ``http_<status>`` and ``status`` the status. A
    response with a status outside 100-599 is no HTTP status (RFC 9110
    section 15) and raises a plain :class:`TransportFailure` of kind
    ``http_<status>`` with no ``status``."""

    code = "http_status"

    def __init__(self, status: int, url: str) -> None:
        super().__init__(f"http_{status}", url)
        self.status = status


class InvalidContentType(_AddressFailure):
    code = "invalid_content_type"


class ErrorDocument(_AddressFailure):
    code = "error_document"


class ContentLengthMismatch(_AddressFailure):
    code = "content_length_mismatch"


class DecompressionFailure(AcquisitionError):
    code = "decompression_failure"


class ProductValidationFailure(AcquisitionError):
    code = "product_validation_failure"


class CacheReadFailure(AcquisitionError):
    code = "cache_read_failure"


class CacheWriteFailure(AcquisitionError):
    code = "cache_write_failure"


class AllDistributorsFailed(AcquisitionError):
    code = "all_distributors_failed"

    def __init__(self, attempts: Sequence[SourceFailure]) -> None:
        self.attempts = tuple(attempts)
        detail = ", ".join(
            f"{item.source.value}={item.error_type}" for item in self.attempts
        )
        super().__init__(f"all explicitly allowed distributors failed ({detail})")


class ExactProductSetError(AcquisitionError):
    """An available identity inventory is not the declared exact product set."""

    code = "exact_product_set_error"

    def __init__(
        self,
        message: str,
        *,
        missing: Sequence[ProductIdentity] = (),
        unexpected: Sequence[ProductIdentity] = (),
        duplicate_expected: Sequence[ProductIdentity] = (),
        duplicate_available: Sequence[ProductIdentity] = (),
    ) -> None:
        self.missing = tuple(missing)
        self.unexpected = tuple(unexpected)
        self.duplicate_expected = tuple(duplicate_expected)
        self.duplicate_available = tuple(duplicate_available)
        super().__init__(message)


_NETWORK_SOURCES = (DistributionSource.DIRECT, DistributionSource.NASA_CDDIS)
_DEFAULT_MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
_DEFAULT_MAX_PRODUCT_BYTES = 500 * 1024 * 1024


def identity(product: _data.Product) -> ProductIdentity:
    """Resolve a legacy :class:`sidereon.data.Product` to exact identity."""
    filename = product.canonical_filename()
    if not _safe_filename(filename):
        raise _data.UnsupportedProduct(f"unsafe official filename: {filename!r}")
    try:
        value = json.loads(
            _core_product_identity(
                product.center,
                product.content,
                product.date.year,
                product.date.month,
                product.date.day,
                product.sample,
                product.issue,
                product.span,
                filename,
            )
        )
    except (TypeError, ValueError) as exc:
        raise _data.UnsupportedProduct(
            f"invalid exact product identity: {exc}"
        ) from None
    return ProductIdentity.from_dict(value)


def request(
    product: _data.Product,
    distributors: Sequence[Union[Distribution, DistributionSource]],
) -> ProductRequest:
    """Build an exact request without permitting product substitution."""
    normalized = tuple(
        item if isinstance(item, Distribution) else Distribution(item)
        for item in distributors
    )
    product_identity = identity(product)
    _validate_requested_identity(product_identity)
    return ProductRequest(product_identity, normalized)


def cddis_url(product_identity: ProductIdentity) -> str:
    """Official NASA CDDIS HTTPS URL for an exact SP3 or IONEX product."""
    url, _, _ = _distribution_location(product_identity, DistributionSource.NASA_CDDIS)
    if url is None:  # pragma: no cover - the network source always has a URL
        raise UnsupportedDistribution("NASA CDDIS source has no public URL")
    return url


def _distribution_location(
    product_identity: ProductIdentity, source: DistributionSource
) -> tuple[Optional[str], str, str]:
    _validate_requested_identity(product_identity)
    try:
        resolved_source, url, archive_filename, compression = (
            _core_distribution_location(
                json.dumps(
                    product_identity.to_dict(),
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                source.value,
            )
        )
    except ValueError as exc:
        message = str(exc)
        if (
            "does not support" in message
            or "unsupported distribution" in message
            or (
                message.startswith("distributor ")
                and (
                    " does not serve " in message
                    or (" has no cataloged " in message and " layout for " in message)
                )
            )
        ):
            raise UnsupportedDistribution(message) from None
        raise ProductValidationFailure(message) from None
    if resolved_source != source.value:
        raise ProductValidationFailure("catalog returned a different distributor")
    return url, archive_filename, compression


def validate_exact_product_set(
    expected: Sequence[ProductIdentity], available: Sequence[ProductIdentity]
) -> None:
    """Require ``available`` to be exactly the declared identity set.

    Both lists are validated, duplicates are rejected, missing products fail,
    and undeclared products fail. Comparison uses the complete
    distributor-independent identity rather than only the official filename.
    An expected identity without a format version accepts the one available
    identity that is equal in every other field; a stated version must match
    exactly. If more than one available version is left for it, none is chosen:
    the expected identity is missing and all of them are unexpected. The order
    of the lists does not matter. For SP3 observed/predicted timing, use
    :meth:`sidereon.Sp3.prediction_summary`; catalog fields and issue times are
    not substitutes for the prediction flags in the parsed product.

    On a mismatch, ``duplicate_expected`` and ``duplicate_available`` also list
    entries of one product that differ only in the format version.
    """
    expected = tuple(expected)
    available = tuple(available)
    if not expected:
        raise ExactProductSetError("exact product set has no expected products")
    for item in (*expected, *available):
        _validate_requested_identity(item)

    mismatch = _core_exact_product_set_mismatch(
        [_exact_cache.identity_json(item) for item in expected],
        [_exact_cache.identity_json(item) for item in available],
    )
    if mismatch is None:
        return
    message, missing, unexpected = mismatch
    expected_counts = _identity_counts(expected)
    available_counts = _identity_counts(available)
    raise ExactProductSetError(
        message,
        missing=_identities_from_json(missing),
        unexpected=_identities_from_json(unexpected),
        duplicate_expected=_unique_by_key(
            item for item in expected if expected_counts[_product_set_key(item)] > 1
        ),
        duplicate_available=_unique_by_key(
            item for item in available if available_counts[_product_set_key(item)] > 1
        ),
    )


def _identities_from_json(values: Sequence[str]) -> Tuple[ProductIdentity, ...]:
    return tuple(ProductIdentity.from_dict(json.loads(value)) for value in values)


def _identity_counts(
    identities: Sequence[ProductIdentity],
) -> dict[tuple[object, ...], int]:
    counts: dict[tuple[object, ...], int] = {}
    for item in identities:
        key = _product_set_key(item)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _unique_by_key(identities) -> Tuple[ProductIdentity, ...]:
    unique: dict[tuple[object, ...], ProductIdentity] = {}
    for item in identities:
        unique.setdefault(_product_set_key(item), item)
    return tuple(unique.values())


def _product_set_key(identity: ProductIdentity) -> tuple[object, ...]:
    # Duplicate detection intentionally uses the catalog identity: two copies
    # that differ only in resolved format version are still duplicate products.
    return (
        identity.family,
        identity.analysis_center,
        identity.publisher,
        identity.solution_class,
        identity.campaign,
        identity.filename_version,
        identity.date,
        identity.issue,
        identity.span,
        identity.sample,
        identity.official_filename,
        identity.format,
        identity.prediction_horizon_days,
    )


def cache_layout_root(cache_dir: Optional[Union[str, os.PathLike[str]]] = None) -> Path:
    """Directory below which acquired products are cached.

    ``cache_dir`` defaults to :func:`sidereon.data.default_cache_dir`. The
    directory need not exist.
    """
    return _cache_root(cache_dir) / _PRODUCT_CACHE_LAYOUT_ROOT


def cache_path(
    product_identity: ProductIdentity,
    source: Union[Distribution, DistributionSource],
    cache_dir: Optional[Union[str, os.PathLike[str]]] = None,
) -> Path:
    """Stable cache path of an identity acquired from ``source``.

    The path names the cache entry; normally there is no file at the path
    itself. The committed files lie below its directory and change with every
    commit. Read them with :func:`sidereon.exact_cache.read`, which takes this
    path. An identity with and one without a format version have different paths.
    """
    distributor = source.source if isinstance(source, Distribution) else source
    return _cache_path(_cache_root(cache_dir), product_identity, distributor)


def _cache_root(cache_dir: Optional[Union[str, os.PathLike[str]]]) -> Path:
    return Path(cache_dir) if cache_dir is not None else Path(_data.default_cache_dir())


def acquire(
    exact_request: ProductRequest,
    *,
    cache_dir: Optional[Union[str, os.PathLike[str]]] = None,
    offline: bool = False,
    earthdata_auth: Optional[EarthdataAuth] = None,
    sha256: Optional[str] = None,
    timeout_s: float = _data._DEFAULT_TIMEOUT_S,
    total_timeout_s: Optional[float] = _data._DEFAULT_TOTAL_TIMEOUT_S,
    cache_lock_timeout_s: float = _exact_cache.LOCK_TIMEOUT_S,
    retries: int = _data._DEFAULT_RETRIES,
    backoff_s: float = _data._DEFAULT_BACKOFF_S,
    max_archive_bytes: int = _DEFAULT_MAX_ARCHIVE_BYTES,
    max_product_bytes: int = _DEFAULT_MAX_PRODUCT_BYTES,
    http_client: Optional[httpx.Client] = None,
    http_client_exception_diagnostics: Optional[
        Callable[[Mapping[str, object]], None]
    ] = None,
) -> AcquiredProduct:
    """Acquire an exact product from the ordered distributors.

    When a caller-supplied HTTP transport raises an unexpected exception, the
    optional diagnostic callback receives only the exception class, a client
    callsite, and up to eight module/function/arity frames. Exception messages,
    arguments, URLs, headers, and response bodies are omitted. The original
    exception is re-raised unchanged, and callback failures are ignored.
    Payload keys are ``exception_class``, ``client_callsite`` and ``stack_frames``.
    """
    return _acquire_impl(
        exact_request,
        cache_dir=cache_dir,
        offline=offline,
        earthdata_auth=earthdata_auth,
        sha256=sha256,
        timeout_s=timeout_s,
        total_timeout_s=total_timeout_s,
        cache_lock_timeout_s=cache_lock_timeout_s,
        retries=retries,
        backoff_s=backoff_s,
        max_archive_bytes=max_archive_bytes,
        max_product_bytes=max_product_bytes,
        http_client=http_client,
        http_client_exception_diagnostics=http_client_exception_diagnostics,
        direct_location=None,
    )


def _acquire_catalog_product(
    product: "_data.Product",
    *,
    distributors: Optional[Sequence[Union[Distribution, DistributionSource]]] = None,
    earlier_attempts: Sequence[SourceFailure] = (),
    login_session: Optional["_LoginSession"] = None,
    **options: object,
) -> AcquiredProduct:
    """Acquire one core-catalog candidate while retaining exact provenance.

    Without ``distributors`` only the direct archive is asked. With them, the
    catalog fallback applies: a source that has not got the product, does not
    carry it or cannot be reached is followed by the next one.
    ``earlier_attempts`` precede those of this call in the provenance.
    """
    product_identity = _catalog_product_identity(product)
    if distributors is None:
        return _acquire_impl(
            ProductRequest(product_identity, (Distribution.direct(),)),
            direct_location=_catalog_direct_location(product, product_identity),
            login_session=login_session,
            **options,
        )
    sources = _catalog_distributors(distributors)
    direct_location = None
    if any(item.source is DistributionSource.DIRECT for item in sources):
        try:
            direct_location = _catalog_direct_location(product, product_identity)
        except UnsupportedDistribution:
            # The attempt at the direct source reports it.
            pass
    return _acquire_impl(
        ProductRequest(product_identity, sources),
        direct_location=direct_location,
        catalog_fallback=True,
        earlier_attempts=earlier_attempts,
        login_session=login_session,
        **options,
    )


def _catalog_distributors(
    distributors: Sequence[Union[Distribution, DistributionSource]],
) -> tuple[Distribution, ...]:
    """The ordered network sources of a catalog fetch."""
    if isinstance(distributors, (Distribution, DistributionSource)):
        raise TypeError("distributors must be a sequence of distributors")
    sources = tuple(
        item if isinstance(item, Distribution) else Distribution(item)
        for item in distributors
    )
    if not sources:
        raise ValueError("distributors must name at least one source")
    for item in sources:
        if item.source not in _NETWORK_SOURCES:
            raise UnsupportedDistribution(
                f"a catalog fetch cannot use the source {item.source.value}"
            )
    if len({item.source for item in sources}) != len(sources):
        raise ValueError("distributors must name each source once")
    return sources


def _failure_outcome(failure: SourceFailure) -> str:
    """The outcome of a failure with a canonical type."""
    outcome = failure.outcome
    if outcome is None:
        raise ValueError("source failure type is not a canonical spelling")
    return outcome


def _deciding_absence(outcomes: Sequence[Optional[str]]) -> int:
    """The attempt that says a product is absent: an archive that answered says
    more than a cache that was not allowed to ask."""
    return outcomes.index(
        "not_published" if "not_published" in outcomes else "offline_miss"
    )


_Parsed = TypeVar("_Parsed")


class _CandidateWalk:
    """Walk over the candidates of a product, newest first.

    The rule is in :func:`sidereon.data.fetch_merged_sp3`; the engine decides
    each step (`candidate_walk_step`). The caller ends the walk with the first
    product. Only the search for a common issue goes on after one, with one walk
    for each center.
    """

    def __init__(
        self,
        distributors: Optional[Sequence[Union[Distribution, DistributionSource]]],
        options: Mapping[str, object],
        login_session: Optional["_LoginSession"] = None,
    ) -> None:
        self._login_session = login_session
        self._listed = distributors is not None
        self._sources = (
            (Distribution.direct(),)
            if distributors is None
            else _catalog_distributors(distributors)
        )
        self._options = options
        self._products: list[_data.Product] = []
        self._steps: list[tuple[int, int, Optional[str]]] = []
        self._tried: list[Optional[tuple[SourceFailure, _data.DataError]]] = []
        self._failure: Optional[int] = None
        #: Whether the walk ended with a failure.
        self.stopped = False

    @property
    def failed(self) -> bool:
        """Whether the result, if no candidate gives a product, is a failure."""
        return self._failure is not None

    @property
    def attempts(self) -> tuple[SourceFailure, ...]:
        """The failed attempts so far, in their order."""
        return tuple(item[0] for item in self._tried if item is not None)

    def load(
        self, product: _data.Product, parse: Callable[[bytes], _Parsed]
    ) -> Optional[tuple[AcquiredProduct, _Parsed]]:
        """Ask the sources for the next candidate and parse it.

        Returns None if it is not there or the walk has ended. A product that does
        not parse is a rejected attempt at its source, and the walk goes on by the
        rule for it. A failure of the cache on this host raises: it says nothing
        about a center.
        """
        self._products.append(product)
        while True:
            acquired = self._ask()
            if acquired is None:
                return None
            content = _read_committed(acquired)
            try:
                return acquired, parse(content)
            except sidereon.ParseError as cause:
                error = ProductValidationFailure("the product does not parse")
                error.__cause__ = cause
                self._tried.pop()
                self._record(self._steps.pop()[1], error)

    def _ask(self) -> Optional[AcquiredProduct]:
        """Ask one source after the other until one has the last candidate."""
        while True:
            kind, position, source_index = _core_candidate_walk_step(
                len(self._products), len(self._sources), self._steps
            )
            if source_index is None:
                self._failure = position
                self.stopped = kind == "stopped"
                return None
            candidate = len(self._products) - 1
            source = self._sources[source_index]
            options = dict(self._options)
            if self._listed:
                options["distributors"] = (source,)
                options["earlier_attempts"] = tuple(
                    tried[0]
                    for step, tried in zip(self._steps, self._tried)
                    if step[0] == candidate and tried is not None
                )
            try:
                acquired = _acquire_catalog_product(
                    self._products[candidate],
                    login_session=self._login_session,
                    **options,
                )
            except _data.DataError as error:
                self._record(source_index, error)
            else:
                self._steps.append((candidate, source_index, None))
                self._tried.append(None)
                return acquired

    def _record(self, source_index: int, error: _data.DataError) -> None:
        """Add the failed attempt at the last candidate."""
        failure = _source_failure(self._sources[source_index].source, error)
        if _core_failure_is_own_host(failure.error_type):
            raise error
        self._steps.append(
            (len(self._products) - 1, source_index, _failure_outcome(failure))
        )
        self._tried.append((failure, error))

    def result(self) -> tuple[_data.Product, SourceFailure, _data.DataError]:
        """The candidate, the attempt and the error that say why there is no
        product: the first failure, or the absence of the last candidate."""
        position = self._failure
        if position is None:
            last = len(self._products) - 1
            position = _deciding_absence(
                [
                    outcome if candidate == last else None
                    for candidate, _, outcome in self._steps
                ]
            )
        tried = self._tried[position]
        assert tried is not None
        return self._products[self._steps[position][0]], *tried

    def failure_before(self) -> Optional[tuple[_data.Product, SourceFailure]]:
        """The first failure at a candidate newer than the last one."""
        for (candidate, _, outcome), tried in zip(self._steps, self._tried):
            if tried is None or candidate == len(self._products) - 1:
                continue
            if outcome not in ("not_published", "offline_miss", "not_carried"):
                return self._products[candidate], tried[0]
        return None


def _acquire_impl(
    exact_request: ProductRequest,
    *,
    cache_dir: Optional[Union[str, os.PathLike[str]]] = None,
    offline: bool = False,
    earthdata_auth: Optional[EarthdataAuth] = None,
    sha256: Optional[str] = None,
    timeout_s: float = _data._DEFAULT_TIMEOUT_S,
    total_timeout_s: Optional[float] = _data._DEFAULT_TOTAL_TIMEOUT_S,
    cache_lock_timeout_s: float = _exact_cache.LOCK_TIMEOUT_S,
    retries: int = _data._DEFAULT_RETRIES,
    backoff_s: float = _data._DEFAULT_BACKOFF_S,
    max_archive_bytes: int = _DEFAULT_MAX_ARCHIVE_BYTES,
    max_product_bytes: int = _DEFAULT_MAX_PRODUCT_BYTES,
    http_client: Optional[httpx.Client] = None,
    http_client_exception_diagnostics: Optional[
        Callable[[Mapping[str, object]], None]
    ] = None,
    direct_location: Optional[tuple[str, str]],
    catalog_fallback: bool = False,
    earlier_attempts: Sequence[SourceFailure] = (),
    login_session: Optional["_LoginSession"] = None,
) -> AcquiredProduct:
    _validate_requested_identity(exact_request.identity)
    login_session = login_session or _LoginSession()
    if retries < 1:
        raise ValueError("retries must be at least one")
    _data._check_retries(retries)
    check_total_timeout(total_timeout_s)
    if timeout_s <= 0 or backoff_s < 0 or cache_lock_timeout_s < 0:
        raise ValueError(
            "timeouts must be non-negative, timeout_s must be positive, "
            "and backoff_s must be non-negative"
        )
    if any(
        isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
        for limit in (max_archive_bytes, max_product_bytes)
    ):
        raise ValueError("byte limits must be positive")
    auth = earthdata_auth or EarthdataAuth()
    root = _cache_root(cache_dir)
    attempts = list(earlier_attempts)
    last_error: Optional[_data.DataError] = None
    first_nonabsence_error: Optional[_data.DataError] = None
    errors: list[_data.DataError] = []
    outcomes: list[str] = []

    for distributor in exact_request.distributors:
        path = _cache_path(root, exact_request.identity, distributor.source)
        try:
            with _exact_cache.entry_lock(
                path,
                exact_request.identity,
                distributor.source,
                cache_lock_timeout_s,
            ) as exact_cache:
                exact_cache.cleanup_abandoned()
                cache_error: Optional[_data.DataError] = None
                try:
                    if catalog_fallback and (
                        direct_location is None
                        or distributor.source is not DistributionSource.DIRECT
                    ):
                        # A source without an address for the product fails with
                        # that, offline too. Its cache cannot have the product.
                        _distribution_location(
                            exact_request.identity, distributor.source
                        )
                    cached = _load_cached(
                        path,
                        exact_request.identity,
                        distributor.source,
                        attempts,
                        sha256,
                        exact_cache,
                    )
                except _data.DataError as caught:
                    if isinstance(caught, CacheWriteFailure):
                        raise
                    cached = None
                    # Cache and cold-acquisition failures use one public error
                    # vocabulary. In particular, a caller checksum pin must
                    # not surface as raw ``data.ChecksumMismatch`` merely
                    # because an otherwise coherent warm entry was present.
                    cache_error = _normalize_error(caught)
                if (
                    cached is None
                    and cache_error is None
                    and distributor.source in _NETWORK_SOURCES
                ):
                    cached = _load_alternative(
                        root,
                        exact_request.identity,
                        distributor.source,
                        attempts,
                        sha256,
                    )
                if cached is not None:
                    return cached
                if offline and distributor.source in _NETWORK_SOURCES:
                    error: _data.DataError = cache_error or _data.OfflineCacheMiss(
                        f"exact product not cached from {distributor.source.value}"
                    )
                else:
                    try:
                        return _acquire_one(
                            exact_request.identity,
                            distributor,
                            path,
                            auth,
                            sha256,
                            timeout_s,
                            total_timeout_s,
                            retries,
                            backoff_s,
                            max_archive_bytes,
                            max_product_bytes,
                            http_client,
                            http_client_exception_diagnostics,
                            attempts,
                            exact_cache,
                            direct_location,
                            login_session,
                        )
                    except (_data.DataError, OSError) as caught:
                        error = _normalize_error(caught)
                        if isinstance(error, CacheWriteFailure):
                            raise error from caught
                    if cache_error is not None:
                        # A bad committed entry may be repaired from the same
                        # source, but source absence cannot erase that earlier
                        # integrity failure or authorize another distributor.
                        error = cache_error
        except _exact_cache.CacheLockTimeout:
            raise CacheWriteFailure(
                f"timed out waiting for exact-product cache lock {path.name}"
            ) from None
        except OSError:
            raise CacheWriteFailure(
                f"cannot coordinate exact-product cache {path.name}"
            ) from None
        failure = _source_failure(distributor.source, error)
        attempts.append(failure)
        last_error = error
        if catalog_fallback:
            errors.append(error)
            outcomes.append(_failure_outcome(failure))
            if _core_catalog_source_continues(outcomes[-1]):
                continue
            raise error
        fallback = _distributor_fallback_kind(error)
        if fallback is None:
            raise error
        if fallback == "availability" and first_nonabsence_error is None:
            first_nonabsence_error = error

    if catalog_fallback:
        failed = _core_catalog_failed_attempt(outcomes)
        if failed is None:
            failed = _deciding_absence(outcomes)
        raise errors[failed]
    if first_nonabsence_error is not None:
        raise first_nonabsence_error
    if len(attempts) == 1 and last_error is not None:
        raise last_error
    raise AllDistributorsFailed(attempts)


def _distributor_fallback_kind(error: _data.DataError) -> Optional[str]:
    """Classify only failures that may advance to another exact distributor."""
    if isinstance(
        error,
        (ProductNotPublished, RetiredEndpoint, _data.OfflineCacheMiss),
    ):
        return "absence"
    if isinstance(error, TransportFailure) and _retryable(error):
        return "availability"
    return None


@dataclass(frozen=True)
class _Download:
    archive: bytes
    original_url: str
    final_url: str
    etag: Optional[str]
    last_modified: Optional[str]
    content_type: Optional[str]


def _acquire_one(
    requested: ProductIdentity,
    distributor: Distribution,
    path: Path,
    auth: EarthdataAuth,
    expected_sha256: Optional[str],
    timeout_s: float,
    total_timeout_s: Optional[float],
    retries: int,
    backoff_s: float,
    max_archive_bytes: int,
    max_product_bytes: int,
    http_client: Optional[httpx.Client],
    http_client_exception_diagnostics: Optional[Callable[[Mapping[str, object]], None]],
    attempts: Sequence[SourceFailure],
    exact_cache: _exact_cache.ExactCache,
    direct_location: Optional[tuple[str, str]],
    login_session: "_LoginSession",
) -> AcquiredProduct:
    source = distributor.source
    if source is DistributionSource.DIRECT:
        if direct_location is None:
            original_url, _, compression = _distribution_location(requested, source)
            if original_url is None:  # pragma: no cover - network source invariant
                raise UnsupportedDistribution("direct source has no public URL")
        else:
            original_url, compression = direct_location
        download = _download_http(
            original_url,
            source,
            auth,
            timeout_s,
            total_timeout_s,
            retries,
            backoff_s,
            max_archive_bytes,
            http_client,
            http_client_exception_diagnostics,
            login_session,
        )
        archive = download.archive
    elif source is DistributionSource.NASA_CDDIS:
        _, _, compression = _distribution_location(requested, source)
        original_url = cddis_url(requested)
        download = _download_http(
            original_url,
            source,
            auth,
            timeout_s,
            total_timeout_s,
            retries,
            backoff_s,
            max_archive_bytes,
            http_client,
            http_client_exception_diagnostics,
            login_session,
        )
        archive = download.archive
    elif source is DistributionSource.LOCAL_FILE:
        original_url = None
        archive = _read_local_archive(Path(distributor.path or ""), max_archive_bytes)
        compression = _detect_compression(archive, distributor.compression)
        download = _Download(archive, "", "", None, None, None)
    elif source is DistributionSource.IN_MEMORY:
        original_url = None
        archive = distributor.content or b""
        if len(archive) > max_archive_bytes:
            raise _data.DownloadSizeExceeded(
                f"caller-provided archive exceeded {max_archive_bytes} bytes"
            )
        compression = _detect_compression(archive, distributor.compression)
        download = _Download(archive, "", "", None, None, None)
    else:  # pragma: no cover - Enum makes this unreachable
        raise UnsupportedDistribution(f"unsupported source {source!r}")

    content = _decompress(archive, compression, max_product_bytes)
    digest = hashlib.sha256(content).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise _data.ChecksumMismatch(expected_sha256.lower(), digest)
    resolved = _validate_product(requested, content)
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    provenance = AcquisitionProvenance(
        requested_identity=requested,
        resolved_identity=resolved,
        publisher=requested.publisher,
        distribution_source=source,
        official_filename=requested.official_filename,
        original_url=None if original_url is None else _sanitize_url(original_url),
        final_url=None if not download.final_url else _sanitize_url(download.final_url),
        retrieved_at=now,
        byte_length=len(content),
        sha256=digest,
        etag=download.etag,
        last_modified=download.last_modified,
        cache_hit=False,
        archive_compression=compression,
        archive_byte_length=len(archive),
        archive_sha256=hashlib.sha256(archive).hexdigest(),
        attempts=tuple(attempts),
    )
    committed_path = _commit_cache(
        path, content, archive, provenance, exact_cache=exact_cache
    )
    return AcquiredProduct(str(committed_path), provenance)


def _catalog_product_identity(product: _data.Product) -> ProductIdentity:
    try:
        return identity(product)
    except _data.DataError:
        raise ProductValidationFailure("invalid catalog product identity") from None


def _catalog_direct_location(
    product: _data.Product, product_identity: ProductIdentity
) -> tuple[str, str]:
    if product.url is None:
        url, _, compression = _distribution_location(
            product_identity, DistributionSource.DIRECT
        )
        if url is None:  # pragma: no cover - network source invariant
            raise UnsupportedDistribution("direct source has no public URL")
        return url, compression
    if product.content != "sp3" or product.issue is None:
        raise ProductValidationFailure("invalid catalog distribution location")
    rows = _data._core_data_ultra_sp3_locations(
        product.center,
        product.date.year,
        product.date.month,
        product.date.day,
        product.issue,
    )
    expected = (
        product.pattern,
        product.span,
        product.sample,
        product.filename,
        product.url,
        product.compression,
    )
    if expected not in rows:
        raise ProductValidationFailure("invalid catalog distribution location")
    return product.url, str(product.compression)


def _validate_requested_identity(value: ProductIdentity) -> None:
    """Reject caller-constructed identities that disagree with the catalog."""
    if not isinstance(value, ProductIdentity):
        raise ProductValidationFailure("invalid requested product identity")
    try:
        _exact_cache.validate_identity(value)
    except (ValueError, TypeError, _data.DataError):
        raise ProductValidationFailure("invalid requested product identity") from None


# The bytes one reply of an FTP server may have, all its lines together.
_FTP_REPLY_LIMIT = 64 * 1024


class _FtpNotFound(ftplib.error_perm):
    """A 550 that answers the command naming the file or directory."""


class _FtpClient(ftplib.FTP):
    """`ftplib.FTP` with a limit on the size and the time of every reply.

    `ftplib` limits one line and one read, so a server that goes on sending
    keeps it waiting without end, from the greeting on. Here a whole reply has
    to be there within the timeout and within `_FTP_REPLY_LIMIT`. A 550 to
    `RETR` or `LIST` is `_FtpNotFound`.
    """

    def __init__(self, host: str, timeout: Optional[float]) -> None:
        self._received = b""
        self._reply_left = _FTP_REPLY_LIMIT
        self._reply_deadline: Optional[float] = None
        self.deadline: Optional[DownloadDeadline] = None
        super().__init__(host, timeout=timeout)

    def connect(self, *args: Any, **kwargs: Any) -> str:
        try:
            return super().connect(*args, **kwargs)
        except BaseException:
            self.close()
            raise

    def sendcmd(self, cmd: str) -> str:
        try:
            return super().sendcmd(cmd)
        except ftplib.error_perm as error:
            named = cmd.partition(" ")[0] in ("RETR", "LIST")
            if named and str(error).startswith("550"):
                raise _FtpNotFound(str(error)) from error
            raise

    def makepasv(self) -> tuple[str, int]:
        """The address of the data connection. A server that refuses `PASV` is
        asked with `EPSV`, as over IPv6."""
        if self.af == socket.AF_INET:
            try:
                return super().makepasv()
            except (ftplib.error_temp, ftplib.error_perm, ftplib.error_reply):
                pass
        return ftplib.parse229(self.sendcmd("EPSV"), self.sock.getpeername())

    def ntransfercmd(
        self, cmd: str, rest: Union[int, str, None] = None
    ) -> tuple[socket.socket, Optional[int]]:
        connection, size = super().ntransfercmd(cmd, rest)
        if self.deadline is not None:
            self.deadline.watch(connection)
        return connection, size

    def getresp(self) -> str:
        self._reply_left = _FTP_REPLY_LIMIT
        self._reply_deadline = (
            None if self.timeout is None else time.monotonic() + self.timeout
        )
        try:
            return super().getresp()
        finally:
            if self.sock is not None:
                self.sock.settimeout(self.timeout)

    def getline(self) -> str:
        while b"\n" not in self._received:
            if len(self._received) > min(self.maxline, self._reply_left):
                raise ftplib.Error("reply is too long")
            if self._reply_deadline is not None:
                left = self._reply_deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("reply did not end in time")
                self.sock.settimeout(left)
            part = self.sock.recv(4096)
            if not part:
                if not self._received:
                    raise EOFError
                self._received += b"\n"
                break
            self._received += part
        line, _, self._received = self._received.partition(b"\n")
        self._reply_left -= len(line) + 1
        if len(line) > self.maxline or self._reply_left < 0:
            raise ftplib.Error("reply is too long")
        return line.rstrip(b"\r").decode(self.encoding, "replace")


# Anonymous-FTP connection factory. Module-level so tests substitute a fake
# duck-typed client (login/voidcmd/retrbinary/retrlines/quit) without a
# network; the transport semantics below stay under test either way.
_ftp_connect = _FtpClient

# What a broken connection, a malformed reply or a listing that is not UTF-8 raises.
_FTP_CONNECTION_ERRORS = (
    OSError,
    EOFError,
    OverflowError,
    ValueError,
    *ftplib.all_errors,
)


def _download_ftp_once(
    original_url: str,
    timeout_s: float,
    max_bytes: int,
    deadline: Optional[DownloadDeadline] = None,
) -> _Download:
    """Bounded anonymous-FTP fetch for cataloged `ftp://` archives.

    Mirrors the Elixir interface's transport semantics: connect timeout, a
    limit on every reply, a streamed byte cap, and a URL ending in `/` fetching
    the directory `LIST` text (interpreted by the core's closed-dialect listing
    parser). An FTP 550 that answers `RETR` or `LIST` is archive absence, like an
    HTTP 404. A 550 to the greeting, to any other command or after the data says
    nothing about the product: the server refused the session or the transfer.
    """
    parts = urlsplit(original_url)
    host = parts.hostname or ""
    path = parts.path or "/"
    sanitized = _sanitize_url(original_url)
    deadline = deadline or DownloadDeadline(None)
    try:
        client = _ftp_connect(host, timeout=deadline.within(timeout_s))
    except ftplib.error_perm as error:
        raise TransportFailure("ftp_perm", sanitized) from error
    except (TimeoutError, socket.timeout) as error:
        raise TransportFailure("timeout", sanitized) from error
    except _FTP_CONNECTION_ERRORS as error:
        raise TransportFailure("connection", sanitized) from error
    try:
        deadline.watch(getattr(client, "sock", None))
        client.deadline = deadline
        client.login()
        chunks: list[bytes] = []
        received = 0

        def sink(chunk: bytes) -> None:
            nonlocal received
            received += len(chunk)
            if received > max_bytes:
                raise _data.DownloadSizeExceeded(
                    f"archive payload exceeded {max_bytes} bytes"
                )
            chunks.append(chunk)

        if path.endswith("/"):
            lines: list[str] = []

            def collect(line: str) -> None:
                nonlocal received
                received += len(line) + 1
                if received > max_bytes:
                    raise _data.DownloadSizeExceeded(
                        f"listing exceeded {max_bytes} bytes"
                    )
                lines.append(line)

            client.retrlines(f"LIST {path}", collect)
            archive = ("\n".join(lines) + "\n").encode()
        else:
            client.voidcmd("TYPE I")
            client.retrbinary(f"RETR {path}", sink)
            archive = b"".join(chunks)
    except _data.DownloadSizeExceeded:
        raise
    except _FtpNotFound as error:
        raise ProductNotPublished(
            404, sanitized, "exact product is not published"
        ) from error
    except ftplib.error_perm as error:
        raise TransportFailure("ftp_perm", sanitized) from error
    except (TimeoutError, socket.timeout) as error:
        raise TransportFailure("timeout", sanitized) from error
    except _FTP_CONNECTION_ERRORS as error:
        raise TransportFailure("connection", sanitized) from error
    finally:
        try:
            client.quit()
        except Exception:  # noqa: BLE001 - closing best effort after transfer
            client.close()
    return _Download(archive, original_url, original_url, None, None, None)


class _LoginSession:
    """The cookies of the login at CDDIS during one call, and the hosts that
    failed in it.

    The call makes the session and drops it at its end. A redirect to the login
    host logs in again. The jar sends a cookie only where its host, path and
    ``Secure`` allow, and threads can share it. It stays private to this class:
    its text has the values of the cookies.

    With ``skips_dead_hosts`` a host that was unavailable fails the other downloads
    of the call from the same source at once. Otherwise a merge would wait for a dead
    archive once for each center. A refused login is no such failure: it can be that of
    one file, and the next login can succeed.
    """

    skips_dead_hosts = False

    def __init__(self) -> None:
        self._jar = CookieJar()
        self._failed: dict[
            tuple[DistributionSource, Optional[str]], AcquisitionError
        ] = {}

    def client(self) -> httpx.Client:
        return httpx.Client(follow_redirects=False, cookies=self._jar)

    def end(self) -> None:
        """Forget the cookies, so that the next request logs in anew."""
        self._jar.clear()

    def failed(
        self, source: DistributionSource, url: str, error: AcquisitionError
    ) -> None:
        """Take note of a failed download from ``url``."""
        outcome = _source_failure(source, error).outcome
        if outcome == "login_failed":
            self.end()
        if outcome == "unavailable" and self.skips_dead_hosts:
            self._failed.setdefault((source, urlsplit(url).hostname), error)

    def refuse_failed_host(self, source: DistributionSource, url: str) -> None:
        """Raise the failure of the host of ``url`` if it has failed before."""
        host = urlsplit(url).hostname
        error = self._failed.get((source, host))
        if error is None:
            return
        repeated = type(error).__new__(type(error))
        repeated.__dict__.update(error.__dict__)
        repeated.args = (f"{host} is not asked again after: {error}",)
        failed_url = getattr(error, "url", None)
        if failed_url is not None and urlsplit(failed_url).hostname == host:
            repeated.__dict__["url"] = _sanitize_url(url)
        raise repeated


def _download_http(
    original_url: str,
    source: DistributionSource,
    auth: EarthdataAuth,
    timeout_s: float,
    total_timeout_s: Optional[float],
    retries: int,
    backoff_s: float,
    max_bytes: int,
    supplied_client: Optional[httpx.Client],
    http_client_exception_diagnostics: Optional[Callable[[Mapping[str, object]], None]],
    login_session: Optional[_LoginSession] = None,
) -> _Download:
    """Download one address, over HTTP or FTP, with all its attempts."""
    session = login_session or _LoginSession()
    session.refuse_failed_host(source, original_url)
    ftp = urlsplit(original_url).scheme == "ftp"
    client = supplied_client
    try:
        with DownloadDeadline(total_timeout_s) as deadline:
            if client is None and not ftp:
                client = (
                    session.client()
                    if source is DistributionSource.NASA_CDDIS
                    else httpx.Client(follow_redirects=False)
                )

            def once() -> _Download:
                if ftp:
                    return _download_ftp_once(
                        original_url, timeout_s, max_bytes, deadline
                    )
                assert client is not None
                return _download_http_once(
                    client,
                    original_url,
                    source,
                    auth,
                    timeout_s,
                    max_bytes,
                    (
                        http_client_exception_diagnostics
                        if supplied_client is not None
                        else None
                    ),
                    deadline,
                )

            return _attempts(once, original_url, retries, backoff_s, deadline)
    except AcquisitionError as error:
        session.failed(source, original_url, error)
        raise
    finally:
        if client is not None and supplied_client is None:
            client.close()


def _attempts(
    once: Callable[[], _Download],
    url: str,
    retries: int,
    backoff_s: float,
    deadline: DownloadDeadline,
) -> _Download:
    """Try a download again while that may help and time is left."""
    for attempt in range(1, retries + 1):
        try:
            download = once()
        except _data.DownloadSizeExceeded:
            raise
        except Exception as error:
            # What a connection cut at the end of the time gives says nothing.
            if deadline.expired:
                raise TransportFailure("timeout", url) from error
            if (
                not isinstance(error, AcquisitionError)
                or not _retryable(error)
                or attempt == retries
            ):
                raise
        else:
            if deadline.expired:
                raise TransportFailure("timeout", url)
            return download
        # A wait that ends with the time leaves none for another attempt.
        wait = backoff_s * (2 ** (attempt - 1))
        if wait >= deadline.left():
            raise TransportFailure("timeout", url)
        if wait:
            time.sleep(wait)
        if deadline.expired:
            raise TransportFailure("timeout", url)
    raise TransportFailure("other", url)


def _http_client_exception_diagnostic(error: Exception) -> Mapping[str, object]:
    """Return bounded exception metadata without reading message or arguments."""
    exception_type = type(error)
    class_name = f"{exception_type.__module__}.{exception_type.__qualname__}"[:256]
    frames: deque[tuple[str, str, int]] = deque(maxlen=8)
    traceback = error.__traceback__
    while traceback is not None:
        frame = traceback.tb_frame
        module = frame.f_globals.get("__name__", "")
        module_name = module[:256] if isinstance(module, str) else ""
        function_name = frame.f_code.co_name[:256]
        frames.append((module_name, function_name, frame.f_code.co_argcount))
        traceback = traceback.tb_next
    stack_frames = tuple(frames)
    caller_frames = [
        frame
        for frame in stack_frames
        if not frame[0].startswith("httpx.")
        and frame[0] not in {"contextlib", __name__}
    ]
    callsite = caller_frames[-1] if caller_frames else ("", "", 0)
    return {
        "exception_class": class_name,
        "client_callsite": callsite,
        "stack_frames": stack_frames,
    }


def _download_http_once(
    client: httpx.Client,
    original_url: str,
    source: DistributionSource,
    auth: EarthdataAuth,
    timeout_s: float,
    max_bytes: int,
    http_client_exception_diagnostics: Optional[Callable[[Mapping[str, object]], None]],
    deadline: DownloadDeadline,
) -> _Download:
    current, credentials = _request_target(original_url, source)
    redirects_followed = 0
    while True:
        headers = _auth_headers(current, credentials, auth)
        try:
            with client.stream(
                "GET",
                current,
                headers=headers,
                follow_redirects=False,
                timeout=deadline.within(timeout_s),
                extensions=dict(deadline.extensions()),
            ) as response:
                stream = response.extensions.get("network_stream")
                if stream is not None:
                    # A connection that a client of the caller had already.
                    deadline.watch(stream.get_extra_info("socket"))
                status = response.status_code
                if 300 <= status < 400:
                    current, credentials = _redirect_target(
                        current,
                        response.headers.get("location") or "",
                        source,
                        redirects_followed,
                        status,
                    )
                    redirects_followed += 1
                    continue
                if status == 401:
                    kind = (
                        AuthenticationFailed
                        if auth.configured
                        else AuthenticationRequired
                    )
                    public_url = _sanitize_url(current)
                    raise kind(
                        status,
                        current,
                        f"authentication rejected for {public_url}",
                    )
                if status == 403:
                    raise AuthorizationDenied(status, current, "authorization denied")
                if status == 404:
                    raise ProductNotPublished(
                        status, current, "exact product is not published"
                    )
                if status == 410:
                    raise RetiredEndpoint(status, current, "retired endpoint")
                if status < 200 or status >= 300:
                    if _http_status(status) is None:
                        raise TransportFailure(f"http_{status}", current)
                    raise HttpStatusFailure(status, current)
                archive = bytearray()
                chunks = (
                    (response.content,)
                    if response.is_stream_consumed
                    else response.iter_raw(chunk_size=_STREAM_CHUNK_BYTES)
                )
                for chunk in chunks:
                    if deadline.expired:
                        raise TransportFailure("timeout", current)
                    if append_bounded(archive, chunk, max_bytes):
                        raise _data.DownloadSizeExceeded(
                            f"archive payload exceeded {max_bytes} bytes"
                        )
                declared = response.headers.get("content-length")
                if declared is not None:
                    try:
                        expected = int(declared)
                    except ValueError:
                        raise ContentLengthMismatch(
                            f"invalid Content-Length for {_sanitize_url(current)}",
                            url=current,
                        ) from None
                    if expected != len(archive):
                        raise ContentLengthMismatch(
                            f"Content-Length mismatch for {_sanitize_url(current)}",
                            url=current,
                        )
                content_type = response.headers.get("content-type")
                _reject_error_document(bytes(archive), content_type, current)
                return _Download(
                    bytes(archive),
                    original_url,
                    current,
                    response.headers.get("etag"),
                    response.headers.get("last-modified"),
                    content_type,
                )
        except httpx.InvalidURL:
            raise MalformedUrl(
                f"malformed URL {_sanitize_url(current)}", url=current
            ) from None
        except httpx.TimeoutException:
            raise TransportFailure("timeout", current) from None
        except httpx.ConnectError:
            raise TransportFailure("connection", current) from None
        except httpx.RequestError:
            raise TransportFailure("other", current) from None
        except Exception as error:  # noqa: BLE001 - caller transports may raise arbitrary errors
            if http_client_exception_diagnostics is not None:
                try:
                    diagnostic = _http_client_exception_diagnostic(error)
                    if diagnostic["client_callsite"] != ("", "", 0):
                        http_client_exception_diagnostics(diagnostic)
                except BaseException:  # noqa: BLE001 - diagnostics never mask the transport
                    pass
            raise


def _auth_headers(url: str, credentials: str, auth: EarthdataAuth) -> Mapping[str, str]:
    """The headers of one request, built from the credentials its checked
    address may carry."""
    if credentials not in ("earthdata_archive", "earthdata_login"):
        return {}
    if auth.bearer_token is not None:
        return {"authorization": f"Bearer {auth.bearer_token}"}
    if auth.use_netrc and credentials == "earthdata_login":
        host = urlsplit(url).hostname or ""
        try:
            entry = netrc_login(read_netrc(auth.netrc_path), host)
        except (MalformedNetrc, OSError):
            raise AuthenticationFailed(
                0, url, "unable to read Earthdata netrc credentials"
            ) from None
        if entry is None:
            raise AuthenticationRequired(
                0, url, "Earthdata netrc has no URS credentials"
            )
        login, password = entry
        if not login or not password:
            raise AuthenticationFailed(
                0, url, "Earthdata netrc entry has no login or no password"
            )
        return {"authorization": f"Basic {basic_credentials(login, password)}"}
    return {}


def _request_target(url: str, source: DistributionSource) -> tuple[str, str]:
    """The checked first address and the credentials it may carry."""
    try:
        target, credentials, _ = _core_product_request_target(source.value, url)
    except ValueError as error:
        text = f"{error.args[0]}: {_sanitize_url(url)}"
        raise MalformedUrl(text, url=url) from None
    return target, credentials


def _redirect_target(
    current: str,
    location: str,
    source: DistributionSource,
    redirects_followed: int,
    status: int,
) -> tuple[str, str]:
    """The checked address after a redirect and the credentials it may carry."""
    try:
        target, credentials, _ = _core_resolve_product_redirect(
            source.value, current, location, redirects_followed
        )
    except ValueError as error:
        raise RedirectPolicyFailure(
            f"redirect refused for {_sanitize_url(current)}: {error.args[0]}",
            url=current,
            status=status,
        ) from None
    return target, credentials


def _sanitize_url(url: str) -> str:
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        if parts.port is not None:
            host = f"{host}:{parts.port}"
        return urlunsplit((parts.scheme, host, parts.path, "", ""))
    except ValueError:
        return "<invalid-url>"


def _reject_error_document(
    content: bytes, content_type: Optional[str], url: str
) -> None:
    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    prefix = content[:512].lstrip().lower()
    if media_type in {"text/html", "application/xhtml+xml"}:
        raise InvalidContentType(
            f"HTML content type refused for {_sanitize_url(url)}", url=url
        )
    if prefix.startswith((b"<!doctype html", b"<html", b"<head", b"<body")):
        raise ErrorDocument(
            f"HTML error document refused for {_sanitize_url(url)}", url=url
        )


def _retryable(error: AcquisitionError) -> bool:
    if isinstance(error, TransportFailure):
        status = getattr(error, "status", None)
        return error.kind in {"timeout", "connection"} or (
            isinstance(status, int) and _data._retryable_status(status)
        )
    return False


def _read_local_archive(path: Path, limit: int) -> bytes:
    """Read at most one byte beyond ``limit`` from a caller-provided file."""
    try:
        with path.open("rb") as handle:
            archive = handle.read(limit + 1)
    except OSError as exc:
        raise CacheReadFailure("unable to read caller-provided local file") from exc
    if len(archive) > limit:
        raise _data.DownloadSizeExceeded(
            f"caller-provided archive exceeded {limit} bytes"
        )
    return archive


def _detect_compression(content: bytes, requested: Optional[str]) -> str:
    if requested in (None, "auto"):
        if content.startswith(b"\x1f\x8b"):
            return "gzip"
        if content.startswith(b"\x1f\x9d"):
            return "unix_compress"
        return "none"
    return requested


class _BoundedBytesIO(io.BytesIO):
    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit
        self.exceeded = False

    def write(self, content: bytes) -> int:
        remaining = max(0, self.limit - self.tell())
        if len(content) > remaining:
            self.exceeded = True
            if remaining:
                super().write(content[:remaining])
            # The native stream adapter cannot safely propagate a Python
            # exception from write(). Report the full write as consumed while
            # retaining at most ``limit`` bytes, then raise after it returns.
            return len(content)
        return super().write(content)


class _BoundedCompressedInput(io.BytesIO):
    def __init__(self, content: bytes, output: _BoundedBytesIO) -> None:
        super().__init__(content)
        self.output = output

    def read(self, size: int = -1) -> bytes:
        # ncompress's native callback cannot safely unwind a Python exception.
        # Once the output cap is reached, return EOF at its next input refill so
        # the native decoder cannot continue consuming the whole archive.
        if self.output.exceeded:
            return b""
        return super().read(size)


def _decompress(content: bytes, compression: str, limit: int) -> bytes:
    if compression == "none":
        if len(content) > limit:
            raise _data.DownloadSizeExceeded(f"product exceeded {limit} bytes")
        return content
    if compression == "unix_compress":
        output = _BoundedBytesIO(limit)
        compressed_input = _BoundedCompressedInput(content, output)
        try:
            # Reject partial terminal codes before ncompress can return their
            # plausible output prefix. The native scan is O(archive bytes),
            # emits no output, and is bounded by the acquisition archive cap.
            _validate_unix_compress(content)
            # Historical compress tools may encode an empty input as an empty
            # stream; ncompress requires the header form, so preserve the
            # format-level empty-stream parity here. Product validation still
            # rejects an empty decoded product during acquisition.
            if content:
                ncompress.decompress(compressed_input, output)
        except _data.DownloadSizeExceeded:
            raise
        except (RuntimeError, TypeError, ValueError):
            raise DecompressionFailure(
                "invalid or truncated Unix-compress product"
            ) from None
        if output.exceeded:
            raise _data.DownloadSizeExceeded(
                f"decompressed product exceeded {limit} bytes"
            )
        result = output.getvalue()
        if len(result) > limit:
            raise _data.DownloadSizeExceeded(
                f"decompressed product exceeded {limit} bytes"
            )
        return result
    if compression != "gzip":
        raise DecompressionFailure(f"unsupported compression {compression!r}")
    try:
        return gunzip_members(content, limit)
    except GzipSizeLimitError:
        raise _data.DownloadSizeExceeded(
            f"decompressed product exceeded {limit} bytes"
        ) from None
    except GzipIntegrityError as exc:
        raise DecompressionFailure(str(exc)) from None


def _validate_product(requested: ProductIdentity, content: bytes) -> ProductIdentity:
    if not content:
        raise ProductValidationFailure("empty product")
    try:
        if requested.family == "sp3":
            exact_request = sidereon.ExactSp3Request.from_identity(requested)
            sidereon.parse_exact_sp3(content, exact_request)
            version = _sp3_version(content)
            format_version = f"SP3-{version}"
        elif requested.family == "ionex":
            ionex = sidereon.load_ionex(content)
            if len(ionex.map_epochs_j2000_s) == 0:
                raise ProductValidationFailure("IONEX product has no maps")
            version = _ionex_version(content)
            _validate_ionex_metadata(requested, content)
            format_version = f"IONEX-{version}"
        else:
            raise UnsupportedDistribution(
                f"validation is unavailable for {requested.family}"
            )
    except ProductValidationFailure:
        raise
    except sidereon.ExactSp3ValidationError as exc:
        raise ProductValidationFailure(str(exc)) from None
    except Exception as exc:
        if isinstance(exc, _data.DataError):
            raise
        raise ProductValidationFailure(
            f"{requested.format} parse or semantic validation failed"
        ) from None
    if (
        requested.format_version is not None
        and requested.format_version != format_version
    ):
        raise ProductValidationFailure(
            "parsed format version differs from exact request"
        )
    return replace(requested, format_version=format_version)


def _sp3_version(content: bytes) -> str:
    if len(content) < 2 or content[:1] != b"#" or content[1:2].lower() not in b"abcd":
        raise ProductValidationFailure("invalid SP3 version header")
    return content[1:2].decode("ascii").lower()


def _ionex_version(content: bytes) -> str:
    first = content.splitlines()[0].decode("ascii", "strict")
    if "IONEX VERSION / TYPE" not in first:
        raise ProductValidationFailure("invalid IONEX version header")
    version = first[:20].strip()
    if not version:
        raise ProductValidationFailure("IONEX version is missing")
    return version


def _validate_ionex_metadata(requested: ProductIdentity, content: bytes) -> None:
    text = content.decode("ascii", "strict")
    first_epoch: Optional[Tuple[int, int, int, int, int]] = None
    interval: Optional[int] = None
    map_epochs: list[dt.datetime] = []
    for line in text.splitlines():
        label = line[60:].strip() if len(line) >= 60 else ""
        if label == "EPOCH OF FIRST MAP":
            fields = line[:36].split()
            if len(fields) >= 5:
                first_epoch = tuple(map(int, fields[:5]))  # type: ignore[assignment]
        elif label == "INTERVAL":
            try:
                interval = int(line[:10].strip())
            except ValueError:
                raise ProductValidationFailure("IONEX cadence is malformed") from None
        elif label == "EPOCH OF CURRENT MAP":
            fields = line[:36].split()
            if len(fields) >= 5:
                year, month, day, hour, minute = map(int, fields[:5])
                map_epochs.append(
                    dt.datetime(
                        year,
                        month,
                        day,
                        hour,
                        minute,
                        tzinfo=dt.timezone.utc,
                    )
                )
    if first_epoch is None and map_epochs:
        epoch = map_epochs[0]
        first_epoch = (epoch.year, epoch.month, epoch.day, epoch.hour, epoch.minute)
    if interval is None and len(map_epochs) >= 2:
        interval = int((map_epochs[1] - map_epochs[0]).total_seconds())
    if first_epoch is None:
        raise ProductValidationFailure("IONEX first-map epoch is missing")
    year, month, day, hour, minute = first_epoch
    if (year, month, day) != (
        requested.date.year,
        requested.date.month,
        requested.date.day,
    ) or f"{hour:02d}{minute:02d}" != requested.issue:
        raise ProductValidationFailure(
            "IONEX coverage start differs from exact request"
        )
    expected = _sample_seconds(requested.sample)
    if interval is not None and expected is not None and interval != expected:
        raise ProductValidationFailure("IONEX cadence differs from exact request")


def _sample_seconds(sample: str) -> Optional[int]:
    if len(sample) != 3 or not sample[:2].isdigit():
        return None
    value = int(sample[:2])
    return {"S": value, "M": value * 60, "H": value * 3600, "D": value * 86400}.get(
        sample[2]
    )


def _cache_path(
    root: Path, product_identity: ProductIdentity, source: DistributionSource
) -> Path:
    _validate_requested_identity(product_identity)
    if not _safe_filename(product_identity.official_filename):
        raise CacheWriteFailure("unsafe official filename")
    return root / _core_product_cache_relpath(
        _exact_cache.identity_json(product_identity), source.value
    )


def _safe_filename(filename: str) -> bool:
    return (
        bool(filename)
        and filename not in {".", ".."}
        and Path(filename).name == filename
        and ".." not in filename
    )


def _load_cached(
    path: Path,
    requested: ProductIdentity,
    source: DistributionSource,
    attempts: Sequence[SourceFailure],
    expected_sha256: Optional[str],
    exact_cache: Optional[_exact_cache.ExactCache] = None,
) -> Optional[AcquiredProduct]:
    return _load_entry(
        path, requested, requested, source, attempts, expected_sha256, exact_cache
    )


def _load_alternative(
    root: Path,
    requested: ProductIdentity,
    source: DistributionSource,
    attempts: Sequence[SourceFailure],
    expected_sha256: Optional[str],
) -> Optional[AcquiredProduct]:
    """The product stored under another statement of its format version.

    An entry that is damaged or does not serve the request is passed over and
    left as it is.
    """
    for alternative in _identities_from_json(
        _core_product_cache_alternatives(_exact_cache.identity_json(requested))
    ):
        try:
            found = _load_entry(
                _cache_path(root, alternative, source),
                requested,
                alternative,
                source,
                attempts,
                expected_sha256,
                None,
            )
        except _data.DataError:
            continue
        if found is not None:
            return found
    return None


def _load_entry(
    path: Path,
    requested: ProductIdentity,
    stored: ProductIdentity,
    source: DistributionSource,
    attempts: Sequence[SourceFailure],
    expected_sha256: Optional[str],
    exact_cache: Optional[_exact_cache.ExactCache],
) -> Optional[AcquiredProduct]:
    """Verify the entry of ``stored`` and return it for ``requested``."""
    try:
        files = _exact_cache.committed_files(path, stored, source)
    except _exact_cache.CacheFormatError:
        raise CacheReadFailure(
            f"invalid cache commit for exact product {path.name}"
        ) from None
    legacy = files is None and stored is requested and _is_there(path)
    if files is None:
        if not legacy:
            return None
        product_path = path
        archive_path = _archive_path(path)
        provenance_path = _provenance_path(path)
        content = archive = provenance_bytes = None
    else:
        product_path = files.product
        archive_path = files.archive
        provenance_path = files.provenance
        content = files.product_bytes
        archive = files.archive_bytes
        provenance_bytes = files.provenance_bytes
    try:
        if content is None:
            content = product_path.read_bytes()
        if archive is None:
            archive = archive_path.read_bytes()
        if provenance_bytes is None:
            provenance_bytes = provenance_path.read_bytes()
        provenance = AcquisitionProvenance.from_dict(json.loads(provenance_bytes))
    except OSError:
        raise CacheReadFailure(
            f"cannot read cached exact product {path.name}"
        ) from None
    except (ValueError, KeyError, TypeError):
        raise CacheReadFailure(
            f"invalid cached provenance for exact product {path.name}"
        ) from None
    if (
        provenance.requested_identity != stored
        or provenance.distribution_source is not source
    ):
        raise CacheReadFailure(f"cached identity mismatch for {path.name}")
    digest = hashlib.sha256(content).hexdigest()
    if provenance.sha256 != digest or provenance.byte_length != len(content):
        raise CacheReadFailure(f"cached content checksum mismatch for {path.name}")
    if provenance.archive_sha256 != hashlib.sha256(
        archive
    ).hexdigest() or provenance.archive_byte_length != len(archive):
        raise CacheReadFailure(f"cached archive checksum mismatch for {path.name}")
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise _data.ChecksumMismatch(expected_sha256.lower(), digest)
    try:
        resolved = _validate_product(requested, content)
    except AcquisitionError:
        raise CacheReadFailure(
            f"cached product validation failed for {path.name}"
        ) from None
    if resolved != provenance.resolved_identity:
        raise CacheReadFailure(f"cached resolved identity mismatch for {path.name}")
    if stored is not requested:
        if not _core_product_served_by_cached(
            _exact_cache.identity_json(requested),
            source.value,
            provenance.distribution_source.value,
            _exact_cache.identity_json(provenance.resolved_identity),
        ):
            raise CacheReadFailure(f"cached product is another one: {path.name}")
        provenance = replace(provenance, requested_identity=requested)
    if legacy:
        committed = _commit_cache(
            path, content, archive, provenance, exact_cache=exact_cache
        )
    else:
        committed = product_path
    return AcquiredProduct(
        str(committed), replace(provenance, cache_hit=True, attempts=tuple(attempts))
    )


def _is_there(path: Path) -> bool:
    """Whether a cache file exists. ``Path.exists`` hides why it cannot be read."""
    try:
        path.stat()
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise CacheReadFailure(f"cannot read cached exact product {path.name}") from exc
    return True


def _read_committed(acquired: AcquiredProduct) -> bytes:
    """The content of a product that the exact cache returned.

    The entry was complete before, so a missing or changed file is a damaged entry.
    """
    path = Path(acquired.path)
    try:
        content = path.read_bytes()
    except OSError as exc:
        raise CacheReadFailure(f"cannot read cached exact product {path.name}") from exc
    if hashlib.sha256(content).hexdigest() != acquired.provenance.sha256:
        raise CacheReadFailure(f"cached content checksum mismatch for {path.name}")
    return content


def _provenance_path(path: Path) -> Path:
    return Path(f"{path}.provenance.json")


def _archive_path(path: Path) -> Path:
    return Path(f"{path}.archive")


def _commit_cache(
    path: Path,
    content: bytes,
    archive: bytes,
    provenance: AcquisitionProvenance,
    *,
    exact_cache: Optional[_exact_cache.ExactCache] = None,
) -> Path:
    if exact_cache is None:
        with _exact_cache.entry_lock(
            path,
            provenance.requested_identity,
            provenance.distribution_source,
            30.0,
        ) as owned_cache:
            return _commit_cache(
                path,
                content,
                archive,
                provenance,
                exact_cache=owned_cache,
            )
    try:
        files = exact_cache.publish(
            content,
            archive,
            json.dumps(provenance.to_dict(), indent=2, sort_keys=True).encode("utf-8"),
        )
    except OSError:
        raise CacheWriteFailure(
            f"cannot atomically commit exact product {path.name}"
        ) from None
    return files.product


def _normalize_error(error: BaseException) -> AcquisitionError:
    if isinstance(error, AcquisitionError):
        return error
    if isinstance(error, _data.ChecksumMismatch):
        normalized: AcquisitionError = ProductValidationFailure(
            "content checksum differs from caller pin"
        )
        normalized.code = "checksum_mismatch"
        return normalized
    if isinstance(error, _data.DownloadSizeExceeded):
        normalized = ProductValidationFailure("product exceeded configured byte limit")
        normalized.code = "download_size_exceeded"
        return normalized
    if isinstance(error, _data.OfflineCacheMiss):
        normalized = CacheReadFailure(str(error))
        normalized.code = "offline_cache_miss"
        return normalized
    if isinstance(error, OSError):
        return CacheReadFailure("caller-provided source could not be read")
    return ProductValidationFailure("unexpected acquisition failure")


UNCLASSIFIED_FAILURE = "unclassified_failure"


def _http_status(value: object) -> Optional[int]:
    """An HTTP status code (RFC 9110 section 15, 100-599), or None."""
    if type(value) is int and 100 <= value <= 599:
        return value
    return None


# Errors of the functions of `sidereon.data` that do not use this module, and of
# the coordination with another process that fills the same cache entry.
_DATA_ERROR_TYPES: tuple[tuple[type[Exception], str], ...] = (
    (_data.OfflineCacheMiss, "offline_cache_miss"),
    (_data.RedirectNotAllowed, "redirect_policy_failure"),
    (_data.ChecksumMismatch, "checksum_mismatch"),
    (_data.DownloadSizeExceeded, "download_size_exceeded"),
    (_data.DecompressError, "decompression_failure"),
    (_data.CacheNotWritable, "cache_write_failure"),
    (_exact_cache.CacheLockTimeout, "cache_write_failure"),
    (_exact_cache.CacheOwnershipLost, "cache_write_failure"),
)


def _failure_classification(error: BaseException) -> tuple[str, Optional[str]]:
    """The canonical failure type of ``error`` and its detail: why the transport
    failed, or the raw text of a failure no canonical case describes."""
    if isinstance(error, (_data.FileNotFoundOnArchive, _data.HttpStatusError)):
        classified = _core_failure_from_status(error.status, False)
        if classified is not None:
            return classified
    if isinstance(error, _data.NetworkError):
        if isinstance(error, _data._TotalTimeout) or isinstance(
            error.__cause__, httpx.TimeoutException
        ):
            return "transport_failure", "timeout"
        connection = isinstance(error.__cause__, httpx.ConnectError)
        return "transport_failure", "connection" if connection else "other"
    for kind, name in _DATA_ERROR_TYPES:
        if isinstance(error, kind):
            return name, None
    raw_code = getattr(error, "code", None)
    raw = raw_code if type(raw_code) is str and raw_code else type(error).__name__
    if raw == "transport_failure":
        reason = getattr(error, "kind", None)
        known = type(reason) is str and _core_is_transport_failure_detail(reason)
        return raw, reason if known else "other"
    if raw == "http_client_failure":
        return raw, "reported_failure"
    if raw in _data._ACQUISITION_FAILURE_TYPES and raw != UNCLASSIFIED_FAILURE:
        return raw, None
    text = str(error)
    return UNCLASSIFIED_FAILURE, f"{raw}: {text}" if text else raw


@dataclass(frozen=True)
class FailureDescription:
    """What failed in an acquisition, in the names of the fetch reports.

    ``type`` is one of the names of ``SourceFailure.error_type``, and
    ``detail``, ``url`` and ``http_status`` are its ``detail``, ``url`` and
    ``status``.
    """

    type: str
    detail: Optional[str]
    url: Optional[str]
    http_status: Optional[int]


def describe_failure(error: BaseException) -> FailureDescription:
    """Name the failure that an error of a fetch stands for.

    Takes any exception of :mod:`sidereon.distribution` and of the fetch
    functions of :mod:`sidereon.data`, and the timeouts and the lost ownership of
    :mod:`sidereon.exact_cache`. An error that is not the failure of one
    download, such as :class:`AllDistributorsFailed`, is
    ``unclassified_failure`` with its text in ``detail``.
    """
    if not isinstance(error, BaseException):
        raise TypeError("error must be an exception")
    error_type, detail = _failure_classification(error)
    return FailureDescription(
        error_type,
        detail,
        _failure_url(error),
        _http_status(getattr(error, "status", None)),
    )


def _failure_url(error: BaseException) -> Optional[str]:
    """The public address an error names, without query and credentials."""
    url = getattr(error, "url", None)
    if type(url) is not str:
        return None
    url = _sanitize_url(url)
    return url if url.startswith(("https://", "http://", "ftp://")) else None


def _source_failure(source: DistributionSource, error: BaseException) -> SourceFailure:
    described = describe_failure(error)
    return SourceFailure(
        source=source,
        error_type=described.type,
        message=str(error) or described.type,
        url=described.url,
        status=described.http_status,
        detail=described.detail,
    )


__all__ = [
    "DistributionSource",
    "Distribution",
    "ProductIdentity",
    "ProductRequest",
    "EarthdataAuth",
    "SourceFailure",
    "FailureDescription",
    "describe_failure",
    "AcquisitionProvenance",
    "AcquiredProduct",
    "AcquisitionError",
    "UnsupportedDistribution",
    "HttpAcquisitionError",
    "ProductNotPublished",
    "AuthenticationRequired",
    "AuthenticationFailed",
    "AuthorizationDenied",
    "RedirectPolicyFailure",
    "RetiredEndpoint",
    "MalformedUrl",
    "TransportFailure",
    "HttpStatusFailure",
    "InvalidContentType",
    "ErrorDocument",
    "ContentLengthMismatch",
    "DecompressionFailure",
    "ProductValidationFailure",
    "CacheReadFailure",
    "CacheWriteFailure",
    "AllDistributorsFailed",
    "ExactProductSetError",
    "identity",
    "request",
    "cddis_url",
    "validate_exact_product_set",
    "cache_layout_root",
    "cache_path",
    "acquire",
]
