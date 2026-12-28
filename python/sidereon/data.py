"""Optional fetch-and-cache layer for GNSS products and terrain.

``sidereon.data`` downloads, decompresses, checksums, and records provenance for
precise-orbit, ionosphere, and terrain products, then hands back a local file
path or parsed handle. It is one-directional: numerical layers never call into
this module, so a solve or terrain lookup never depends on network availability.
Fetch once, then point the solver or terrain reader at the cached data.

Catalog tokens, archive URLs, filenames, terrain tile paths, and HGT-to-DTED
conversion come from the core catalog and converter. This module owns Python
transport, cache IO, checksum verification, provenance, offline behavior, and
typed errors.

Quick start::

    import sidereon.data as data

    # Newest available predicted ionosphere map, parsed:
    ionex = data.fetch_ionex("cod_prd1", date.today())

    # Merged current-day SP3 from several centers + the merge audit report:
    sp3, report = data.fetch_merged_sp3(date.today(), ["igs_ult", "gfz_ult"])

    # Fetch a terrain tile, then read the terrain cache with the core reader:
    terrain_root = data.default_terrain_cache_dir()
    path = data.fetch_dted(36.5, -106.5, cache_dir=terrain_root)
    if path is not None:
        terrain = sidereon.DtedTerrain(terrain_root)
        height_m = terrain.height_m(36.5, -106.5)

Bulk terrain workflow::

    report = data.prefetch_dted_bbox(36.0, -107.0, 37.0, -106.0)
    offline_report = data.prefetch_dted_tiles(
        ["N36W107", "N37W107"], offline=True
    )

Cache-first ``fetch`` returns a local file path; a verified cache hit returns
with no network. Pass ``offline=True`` to forbid all network access (a verified
cache hit is returned, a miss raises :class:`OfflineCacheMiss`).

Failures raise a typed exception from the :class:`DataError` hierarchy rather
than returning sentinels, except that terrain no-coverage returns ``None`` by
default because the terrain reader treats an absent ocean tile as sea level.
"""

from __future__ import annotations

import datetime as _dt
import gzip as _gzip
import hashlib as _hashlib
import json as _json
import math as _math
import os as _os
import warnings as _warnings
from contextlib import contextmanager as _contextmanager
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Optional,
    Sequence,
    TypeVar,
    Union,
)
from urllib.parse import urlsplit

import httpx
import platformdirs

import sidereon
from sidereon import _sidereon  # type: ignore[attr-defined]
from sidereon._compression import GzipIntegrityError as _GzipIntegrityError
from sidereon._compression import GzipSizeLimitError as _GzipSizeLimitError
from sidereon._compression import gunzip_members as _gunzip_members
from sidereon._deadline import DownloadDeadline, check_total_timeout
from sidereon._ingress import _STREAM_CHUNK_BYTES as _STREAM_CHUNK_BYTES
from sidereon._ingress import append_bounded as _append_bounded
from sidereon._sidereon import (
    CelestrakGpRecord,
    CelestrakGpRejectedRecord,
    CelestrakGpRejectionReason,
    CelestrakGpResponse,
    CelestrakTleRecord,
)
from sidereon._sidereon import (
    _center_absence_is_failure as _core_center_absence_is_failure,
)
from sidereon._sidereon import (
    _CommonIssuePlan as _CoreCommonIssuePlan,
)
from sidereon._sidereon import (
    _is_transport_failure_detail as _core_is_transport_failure_detail,
)
from sidereon._sidereon import (
    _julian_date_split_from_nanos as _core_julian_date_split_from_nanos,
)
from sidereon._sidereon import (
    _resolve_product_redirect as _core_resolve_product_redirect,
)
from sidereon._sidereon import (
    _sp3_epoch_second as _core_sp3_epoch_second,
)
from sidereon._sidereon import (
    data_allowed_hosts as _core_data_allowed_hosts,
)
from sidereon._sidereon import (
    data_archive_compression as _core_data_archive_compression,
)
from sidereon._sidereon import (
    data_archive_url as _core_data_archive_url,
)
from sidereon._sidereon import (
    data_canonical_filename as _core_data_canonical_filename,
)
from sidereon._sidereon import (
    data_celestrak_constellation_url as _gp_constellation_url,
)
from sidereon._sidereon import (
    data_celestrak_gp_format_as_str as _gp_format_as_str,
)
from sidereon._sidereon import (
    data_celestrak_gp_format_values as _gp_format_values,
)
from sidereon._sidereon import (
    data_celestrak_gp_source_entry as _gp_source,
)
from sidereon._sidereon import (
    data_celestrak_gp_special_as_str as _gp_special_as_str,
)
from sidereon._sidereon import (
    data_celestrak_gp_special_values as _gp_special_values,
)
from sidereon._sidereon import (
    data_celestrak_gp_url as _gp_url,
)
from sidereon._sidereon import (
    data_celestrak_group as _gp_group,
)
from sidereon._sidereon import (
    data_center_entry as _core_data_center_entry,
)
from sidereon._sidereon import (
    data_centers as _core_data_centers,
)
from sidereon._sidereon import (
    data_content_types as _core_data_content_types,
)
from sidereon._sidereon import (
    data_day_of_year as _core_data_day_of_year,
)
from sidereon._sidereon import (
    data_default_sample as _core_data_default_sample,
)
from sidereon._sidereon import (
    data_default_sample_for_date as _core_data_default_sample_for_date,
)
from sidereon._sidereon import (
    data_dted_block_dir as _core_data_dted_block_dir,
)
from sidereon._sidereon import (
    data_dted_cache_relpath as _core_data_dted_cache_relpath,
)
from sidereon._sidereon import (
    data_dted_tile_filename as _core_data_dted_tile_filename,
)
from sidereon._sidereon import (
    data_earth_orientation_archive_url as _earth_orientation_archive_url,
)
from sidereon._sidereon import (
    data_earth_orientation_cache_relpath as _earth_orientation_cache_relpath,
)
from sidereon._sidereon import (
    data_earth_orientation_filename as _earth_orientation_filename,
)
from sidereon._sidereon import (
    data_gim_date_candidates as _core_data_gim_date_candidates,
)
from sidereon._sidereon import (
    data_gps_week as _core_data_gps_week,
)
from sidereon._sidereon import (
    data_hgt_to_dted as _core_data_hgt_to_dted,
)
from sidereon._sidereon import (
    data_navcen_constellation_url as _navcen_url,
)
from sidereon._sidereon import (
    data_navcen_source_entry as _navcen_source,
)
from sidereon._sidereon import (
    data_newest_published_product as _core_data_newest_published_product,
)
from sidereon._sidereon import (
    data_next_issue_due as _core_data_next_issue_due,
)
from sidereon._sidereon import (
    data_parse_archive_listing as _core_data_parse_archive_listing,
)
from sidereon._sidereon import (
    data_parse_celestrak_gp_response as _parse_gp_response,
)
from sidereon._sidereon import (
    data_parse_skadi_tile_id as _core_data_parse_skadi_tile_id,
)
from sidereon._sidereon import (
    data_predicted_day_offset as _core_data_predicted_day_offset,
)
from sidereon._sidereon import (
    data_predicted_ionex_line_candidates as _core_data_predicted_ionex_line_candidates,
)
from sidereon._sidereon import (
    data_product_sample as _core_data_product_sample,
)
from sidereon._sidereon import (
    data_product_solution_class as _core_data_product_solution_class,
)
from sidereon._sidereon import (
    data_publication_listing_urls as _core_data_publication_listing_urls,
)
from sidereon._sidereon import (
    data_published_issue_age_minutes as _core_data_published_issue_age_minutes,
)
from sidereon._sidereon import (
    data_resolve_first_published as _core_data_resolve_first_published,
)
from sidereon._sidereon import (
    data_skadi_archive_url as _core_data_skadi_archive_url,
)
from sidereon._sidereon import (
    data_skadi_band as _core_data_skadi_band,
)
from sidereon._sidereon import (
    data_skadi_source_entry as _core_data_skadi_source_entry,
)
from sidereon._sidereon import (
    data_skadi_tile_id as _core_data_skadi_tile_id,
)
from sidereon._sidereon import (
    data_sp3_content_start_convention as _core_data_sp3_content_start_convention,
)
from sidereon._sidereon import (
    data_space_weather_archive_url as _core_data_space_weather_archive_url,
)
from sidereon._sidereon import (
    data_space_weather_cache_relpath as _core_data_space_weather_cache_relpath,
)
from sidereon._sidereon import (
    data_space_weather_filename as _core_data_space_weather_filename,
)
from sidereon._sidereon import (
    data_space_weather_source_entry as _core_data_space_weather_source_entry,
)
from sidereon._sidereon import (
    data_station_observations as _core_data_station_observations,
)
from sidereon._sidereon import (
    data_supported_samples as _core_data_supported_samples,
)
from sidereon._sidereon import (
    data_terrain_tile_index as _core_data_terrain_tile_index,
)
from sidereon._sidereon import (
    data_ultra_issue_candidates as _core_data_ultra_issue_candidates,
)
from sidereon._sidereon import (
    data_ultra_sp3_locations as _core_data_ultra_sp3_locations,
)
from sidereon._sidereon import (
    sp3_merge_input_identity as _core_sp3_merge_input_identity,
)
from sidereon._sidereon import (
    sp3_orbit_class_speed_bound_m_s as _core_sp3_orbit_class_speed_bound_m_s,
)

if TYPE_CHECKING:
    from sidereon.distribution import (
        AcquisitionProvenance,
        Distribution,
        DistributionSource,
        EarthdataAuth,
        ProductIdentity,
        SourceFailure,
        _CandidateWalk,
        _LoginSession,
    )

__all__ = [
    "DataError",
    "UnknownCenter",
    "UnsupportedProduct",
    "InvalidCoordinate",
    "InvalidTileIndex",
    "InvalidTileId",
    "OfflineCacheMiss",
    "FileNotFoundOnArchive",
    "HttpStatusError",
    "RedirectNotAllowed",
    "NetworkError",
    "ChecksumMismatch",
    "DownloadSizeExceeded",
    "DecompressError",
    "CacheNotWritable",
    "IncompatibleSources",
    "NoProducts",
    "NoCommonIssue",
    "NoCoverage",
    "Product",
    "ArtifactIdentity",
    "AcquisitionFacts",
    "Sp3MergeInputIdentity",
    "AbsentCenter",
    "Contributor",
    "MergeReport",
    "TerrainSourceEntry",
    "SpaceWeatherSourceEntry",
    "TerrainFetchReport",
    "default_cache_dir",
    "default_terrain_cache_dir",
    "centers",
    "content_types",
    "allowed_hosts",
    "predicted_day_offset",
    "EarthOrientationProduct",
    "earth_orientation_filename",
    "earth_orientation_archive_url",
    "earth_orientation_cache_relpath",
    "CelestrakGpError",
    "InvalidCelestrakGpSelector",
    "CelestrakGpNotModified",
    "CelestrakGpDataNotFound",
    "EmptyCelestrakGpResponse",
    "CelestrakGpHtmlResponse",
    "InvalidCelestrakGpResponse",
    "CelestrakGpResponse",
    "CelestrakGpRecord",
    "CelestrakGpRejectedRecord",
    "CelestrakGpRejectionReason",
    "CelestrakTleRecord",
    "parse_celestrak_gp_response",
    "fetch_celestrak_gp",
    "fetch_constellation",
    "CelestrakGpFormat",
    "CelestrakGpSpecial",
    "CelestrakGpQuery",
    "CelestrakGpSourceEntry",
    "NavcenSourceEntry",
    "celestrak_gp_source_entry",
    "navcen_source_entry",
    "navcen_constellation_url",
    "fetch_navcen_constellation_status",
    "celestrak_group",
    "celestrak_gp_url",
    "celestrak_constellation_url",
    "gps_week",
    "day_of_year",
    "default_sample_for_date",
    "supported_samples",
    "product_solution_class",
    "Sp3ContentStartConvention",
    "sp3_content_start_convention",
    "canonical_filename",
    "archive_url",
    "mgex_ionex",
    "rapid_ionex",
    "predicted_ionex",
    "predicted_ionex_line_candidates",
    "ultra_issue_candidates",
    "ultra_sp3_candidates",
    "gim_date_candidates",
    "StationObservations",
    "station_observations",
    "PublishedObject",
    "PublishedProduct",
    "NominalIssue",
    "parse_archive_listing",
    "newest_published_product",
    "publication_listing_urls",
    "published_issue_age",
    "next_issue_due",
    "resolve_first_published",
    "ops_ultra_sp3",
    "mgex_sp3",
    "product",
    "skadi_source_entry",
    "skadi_tile_id",
    "skadi_band",
    "skadi_archive_url",
    "space_weather_source_entry",
    "space_weather_filename",
    "space_weather_archive_url",
    "space_weather_cache_relpath",
    "terrain_tile_index",
    "dted_tile_filename",
    "dted_block_dir",
    "dted_cache_relpath",
    "parse_skadi_tile_id",
    "hgt_to_dted",
    "fetch",
    "fetch_dted",
    "fetch_space_weather",
    "prefetch_dted_bbox",
    "prefetch_dted_tiles",
    "populate_terrain_cache",
    "fetch_ionex",
    "fetch_merged_sp3",
    "fetch_merged_sp3_file",
    "sp3_merge_input_identity",
    "verify_merge_report",
    "write_sp3",
    "write_sp3_with_rounding",
    "write_sp3_with_accuracy_rounding",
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

_DISTRIBUTION_EXPORTS = frozenset(__all__[__all__.index("DistributionSource") :])


# --- errors --------------------------------------------------------------


class DataError(Exception):
    """Base class for every fetch/cache failure in :mod:`sidereon.data`."""

    detail: Optional[dict[str, object]] = None


class CelestrakGpError(DataError):
    """A GP catalog or response error, with HTTP status and URL when fetched."""

    status: Optional[int] = None
    url: Optional[str] = None


class InvalidCelestrakGpSelector(CelestrakGpError):
    """A GP selector or selector value is invalid."""

    def __init__(self, message: str, selector: str, value: str) -> None:
        super().__init__(message)
        self.selector = selector
        self.value = value


class CelestrakGpNotModified(CelestrakGpError):
    """A repeat download was refused; ``cache_path`` identifies a verified copy."""

    cache_path: Optional[str] = None

    def __init__(
        self,
        message: str,
        query: Optional[str],
        last_successful_download: Optional[str],
    ) -> None:
        super().__init__(message)
        self.query = query
        self.last_successful_download = last_successful_download


class CelestrakGpDataNotFound(CelestrakGpError):
    """The GP service reported no data."""


class EmptyCelestrakGpResponse(CelestrakGpError):
    """The GP response was empty."""


class CelestrakGpHtmlResponse(CelestrakGpError):
    """The GP response was an HTML page."""


class InvalidCelestrakGpResponse(CelestrakGpError):
    """The GP response was malformed."""

    def __init__(
        self, message: str, reason: str, line: Optional[int], column: Optional[int]
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.line = line
        self.column = column


def _gp_error(exc: Exception) -> CelestrakGpError:
    detail = getattr(exc, "detail", None) or {}
    kind = detail.get("kind")
    if kind == "celestrak_gp_not_modified":
        error = CelestrakGpNotModified(
            str(exc), detail["query"], detail["last_successful_download"]
        )
    elif kind == "invalid_celestrak_gp_response":
        error = InvalidCelestrakGpResponse(
            str(exc), detail["reason"], detail["line"], detail["column"]
        )
    elif kind == "celestrak_gp_data_not_found":
        error = CelestrakGpDataNotFound(str(exc))
    elif kind == "empty_celestrak_gp_response":
        error = EmptyCelestrakGpResponse(str(exc))
    elif kind == "celestrak_gp_html_response":
        error = CelestrakGpHtmlResponse(str(exc))
    elif kind in {
        "invalid_celestrak_gp_selector",
        "invalid_celestrak_gp_query_kind",
        "invalid_celestrak_gp_special",
        "invalid_celestrak_gp_format",
    }:
        error = InvalidCelestrakGpSelector(
            str(exc), detail["selector"], detail["value"]
        )
    else:
        error = CelestrakGpError(str(exc))
    _copy_catalog_detail(error, exc)
    return error


def parse_celestrak_gp_response(
    body: bytes, format: CelestrakGpFormat
) -> CelestrakGpResponse:
    """Parse GP response bytes using the core parser."""
    try:
        return _parse_gp_response(body, format.value)
    except ValueError as exc:
        raise _gp_error(exc) from None


_GP_FORMAT_VALUES = _gp_format_values()
_GP_SPECIAL_VALUES = _gp_special_values()


class CelestrakGpFormat(str, Enum):
    """CelesTrak GP output formats."""

    TLE = _GP_FORMAT_VALUES[0]
    THREE_LINE = _GP_FORMAT_VALUES[1]
    TWO_LINE = _GP_FORMAT_VALUES[2]
    XML = _GP_FORMAT_VALUES[3]
    KVN = _GP_FORMAT_VALUES[4]
    JSON = _GP_FORMAT_VALUES[5]
    JSON_PRETTY = _GP_FORMAT_VALUES[6]
    CSV = _GP_FORMAT_VALUES[7]

    def as_str(self) -> str:
        """Return the GP wire-format token."""
        return _gp_format_as_str(self.value)


class CelestrakGpSpecial(str, Enum):
    """Named special GP data sets."""

    GPZ = _GP_SPECIAL_VALUES[0]
    GPZ_PLUS = _GP_SPECIAL_VALUES[1]
    DECAYING = _GP_SPECIAL_VALUES[2]

    def as_str(self) -> str:
        """Return the GP special-selector token."""
        return _gp_special_as_str(self.value)


@dataclass(frozen=True)
class CelestrakGpQuery:
    """GP selector, with a kind and its corresponding value."""

    kind: str
    value: Union[str, int, CelestrakGpSpecial]

    @classmethod
    def group(cls, value: str) -> CelestrakGpQuery:
        """Select a CelesTrak group."""
        return cls("group", value)

    @classmethod
    def catalog_number(cls, value: int) -> CelestrakGpQuery:
        """Select a catalog number."""
        return cls("catalog_number", value)

    @classmethod
    def international_designator(cls, value: str) -> CelestrakGpQuery:
        """Select an international launch designator."""
        return cls("international_designator", value)

    @classmethod
    def name(cls, value: str) -> CelestrakGpQuery:
        """Select a partial object name."""
        return cls("name", value)

    @classmethod
    def special(cls, value: CelestrakGpSpecial) -> CelestrakGpQuery:
        """Select a named special data set."""
        return cls("special", value)


@dataclass(frozen=True)
class CelestrakGpSourceEntry:
    """CelesTrak GP endpoint metadata."""

    protocol: str
    host: str
    root_url: str


@dataclass(frozen=True)
class NavcenSourceEntry:
    """NAVCEN constellation-status page metadata."""

    protocol: str
    host: str
    root_url: str


def celestrak_gp_source_entry() -> CelestrakGpSourceEntry:
    """Return the CelesTrak GP endpoint metadata."""
    return CelestrakGpSourceEntry(*_gp_source())


def navcen_source_entry() -> NavcenSourceEntry:
    """Return the NAVCEN endpoint metadata."""
    return NavcenSourceEntry(*_navcen_source())


def navcen_constellation_url() -> str:
    """Return the NAVCEN constellation-status page URL."""
    return _navcen_url()


def celestrak_group(system: sidereon.GnssSystem) -> str:
    """Return the GP group for a GNSS constellation."""
    return _gp_group(system)


def celestrak_gp_url(query: CelestrakGpQuery, format: CelestrakGpFormat) -> str:
    """Build a validated GP query URL."""
    try:
        return _gp_url(query.kind, query.value, format.value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise _gp_error(exc) from None


def celestrak_constellation_url(
    system: sidereon.GnssSystem, format: CelestrakGpFormat
) -> str:
    """Build a GP URL for a GNSS constellation."""
    try:
        return _gp_constellation_url(system, format.value)
    except ValueError as exc:
        raise _gp_error(exc) from None


class UnknownCenter(DataError):
    """The analysis-center code is not in the catalog."""


class UnsupportedProduct(DataError):
    """The requested center/content/sample combination is not buildable."""


class InvalidCoordinate(DataError):
    """A terrain coordinate is non-finite or outside the supported range."""


class InvalidTileIndex(DataError):
    """A terrain tile index is outside the supported one-degree cell range."""


class InvalidTileId(DataError):
    """A Skadi terrain tile id is malformed."""


class OfflineCacheMiss(DataError):
    """``offline=True`` and the product is not present in the cache."""

    code = "offline_cache_miss"


class FileNotFoundOnArchive(DataError):
    """A candidate URL returned HTTP 404."""

    def __init__(self, url: str, status: int = 404) -> None:
        self.status = status
        self.url = url
        super().__init__(f"HTTP {status} for candidate URL {url}")


class HttpStatusError(DataError):
    """A non-2xx, non-404 HTTP status was returned."""

    def __init__(self, status: int, url: str) -> None:
        self.status = status
        self.url = url
        super().__init__(f"HTTP {status} for {url}")


class RedirectNotAllowed(DataError):
    """A redirect was refused: its target is not allowed, or there were too many."""

    def __init__(self, status: int, url: str) -> None:
        self.status = status
        self.url = url
        super().__init__(f"redirect ({status}) refused for {url}")


class NetworkError(DataError):
    """A connection, timeout, or DNS failure reaching the archive."""


class ChecksumMismatch(DataError):
    """A cached data file failed SHA-256 verification."""

    def __init__(self, expected: str, got: str) -> None:
        self.expected = expected
        self.got = got
        super().__init__(f"checksum mismatch: expected {expected}, got {got}")


class DownloadSizeExceeded(DataError):
    """The compressed payload exceeded the buffered-bytes cap."""


class DecompressError(DataError):
    """The gzip payload was corrupt or exceeded the decompression cap."""


class CacheNotWritable(DataError):
    """The cache directory could not be created or written."""


class IncompatibleSources(DataError):
    """Fetched SP3 sources exist but could not be merged into one frame."""

    def __init__(self, centers: Sequence[str], reason: object) -> None:
        self.centers = list(centers)
        self.reason = reason
        super().__init__(f"incompatible SP3 sources {self.centers}: {reason}")


class NoProducts(DataError):
    """No center contributed a product to a merged SP3 fetch."""

    def __init__(self, reasons: Sequence["AbsentCenter"]) -> None:
        #: One :class:`AbsentCenter` for each center.
        self.reasons = list(reasons)
        detail = ", ".join(f"{r.center}={r.reason}" for r in self.reasons)
        super().__init__(f"no SP3 products available ({detail})")


class NoCommonIssue(NoProducts):
    """No issue is available from enough of the centers.

    ``reasons`` names every center with separate issues: with the first issue it
    lacks, or with its failure. A center that has every issue it was asked for, or
    was asked for none, is ``no_candidate``.
    """


class NoCoverage(DataError):
    """The terrain archive has no tile for a valid ocean/no-data cell."""

    def __init__(self, tile_id: str) -> None:
        self.tile_id = tile_id
        super().__init__(f"no terrain coverage for {tile_id}")


# --- catalog -------------------------------------------------------------

_ALLOWED_HOSTS = frozenset(_core_data_allowed_hosts())

_DEFAULT_MAX_DECOMPRESSED_BYTES = 500 * 1024 * 1024
_DEFAULT_MAX_COMPRESSED_BYTES = 64 * 1024 * 1024
_DEFAULT_TIMEOUT_S: float = _sidereon._PRODUCT_STALL_TIMEOUT_S
_DEFAULT_TOTAL_TIMEOUT_S: Optional[float] = _sidereon._PRODUCT_TOTAL_TIMEOUT_S
_DEFAULT_RETRIES: int = _sidereon._PRODUCT_REQUEST_ATTEMPTS
_DEFAULT_BACKOFF_S: float = _sidereon._PRODUCT_RETRY_WAIT_S


def _retryable_status(status: int) -> bool:
    return 0 <= status <= 65535 and _sidereon._is_retryable_product_status(status)


def _check_retries(retries: int) -> None:
    if retries > _sidereon._MAX_PRODUCT_REQUEST_ATTEMPTS:
        raise ValueError(
            f"retries must be at most {_sidereon._MAX_PRODUCT_REQUEST_ATTEMPTS}"
        )


@dataclass(frozen=True)
class TerrainSourceEntry:
    """Catalog facts for the terrain archive source."""

    protocol: str
    host: str
    compression: str
    root_url: str


@dataclass(frozen=True)
class SpaceWeatherSourceEntry:
    """Catalog facts for the CelesTrak space-weather source."""

    protocol: str
    host: str
    compression: str
    root_url: str


@dataclass(frozen=True)
class TerrainFetchReport:
    """Partitioned result from a terrain region or bulk cache population."""

    fetched: list[str]
    cached: list[str]
    no_coverage: list[str]
    errors: list[tuple[str, DataError]]


def centers() -> list[str]:
    """All supported analysis-center codes."""
    return list(_core_data_centers())


def content_types() -> list[str]:
    """All supported content-type codes."""
    return list(_core_data_content_types())


def allowed_hosts() -> list[str]:
    """Archive hosts allowed by the core public data catalog."""
    return sorted(_ALLOWED_HOSTS)


def _copy_catalog_detail(error: DataError, exc: Exception) -> DataError:
    """Copy a native catalog payload without changing the public exception."""
    detail = getattr(exc, "detail", None)
    if isinstance(detail, Mapping):
        error.detail = dict(detail)
    return error


def _catalog_error(exc: Exception) -> DataError:
    message = str(exc)
    if message.startswith("unknown analysis center"):
        error: DataError = UnknownCenter(message)
    else:
        error = UnsupportedProduct(message)
    return _copy_catalog_detail(error, exc)


def _terrain_catalog_error(exc: ValueError) -> DataError:
    message = str(exc)
    if message.startswith("invalid terrain coordinate"):
        error: DataError = InvalidCoordinate(message)
    elif message.startswith("invalid terrain tile index"):
        error = InvalidTileIndex(message)
    elif message.startswith("invalid skadi tile id"):
        error = InvalidTileId(message)
    else:
        error = UnsupportedProduct(message)
    return _copy_catalog_detail(error, exc)


def _hgt_conversion_error(exc: ValueError) -> DataError:
    message = str(exc)
    if message.startswith("invalid terrain tile index"):
        return _copy_catalog_detail(InvalidTileIndex(message), exc)
    return _copy_catalog_detail(DecompressError(message), exc)


def _center_def(code: str) -> dict:
    if not isinstance(code, str):
        raise UnknownCenter(f"unknown center: {code!r}")
    try:
        protocol, host, products, issues = _core_data_center_entry(code)
    except ValueError as exc:
        raise _catalog_error(exc) from None
    return {
        "protocol": protocol,
        "host": host,
        "products": set(products),
        "issues": tuple(issues),
    }


def gps_week(date: _dt.date) -> int:
    """The GPS week number for a calendar date (week 0 began 1980-01-06)."""
    date = _normalize_date(date)
    try:
        return int(_core_data_gps_week(date.year, date.month, date.day))
    except ValueError as exc:
        raise _copy_catalog_detail(UnsupportedProduct(str(exc)), exc) from None


def day_of_year(date: _dt.date) -> int:
    """The day-of-year (1-366) for a calendar date."""
    date = _normalize_date(date)
    try:
        return int(_core_data_day_of_year(date.year, date.month, date.day))
    except ValueError as exc:
        raise _copy_catalog_detail(UnsupportedProduct(str(exc)), exc) from None


def skadi_source_entry() -> TerrainSourceEntry:
    """Catalog facts for the Skadi SRTM source."""
    protocol, host, compression, root_url = _core_data_skadi_source_entry()
    return TerrainSourceEntry(protocol, host, compression, root_url)


def _space_weather_catalog_error(exc: ValueError) -> DataError:
    return _copy_catalog_detail(UnsupportedProduct(str(exc)), exc)


def space_weather_source_entry() -> SpaceWeatherSourceEntry:
    """Catalog facts for the CelesTrak space-weather source."""
    protocol, host, compression, root_url = _core_data_space_weather_source_entry()
    return SpaceWeatherSourceEntry(protocol, host, compression, root_url)


def space_weather_filename(product: str = "sw_all") -> str:
    """Core-derived CelesTrak space-weather filename for ``product``."""
    try:
        return _core_data_space_weather_filename(product)
    except ValueError as exc:
        raise _space_weather_catalog_error(exc) from None


def space_weather_archive_url(product: str = "sw_all") -> str:
    """Core-derived CelesTrak space-weather source URL for ``product``."""
    try:
        return _core_data_space_weather_archive_url(product)
    except ValueError as exc:
        raise _space_weather_catalog_error(exc) from None


def space_weather_cache_relpath(product: str = "sw_all") -> str:
    """Core-derived cache path below the GNSS cache root."""
    try:
        return _core_data_space_weather_cache_relpath(product)
    except ValueError as exc:
        raise _space_weather_catalog_error(exc) from None


def skadi_tile_id(lat_index: int, lon_index: int) -> str:
    """Core-derived Skadi tile id, for example ``N36W107``."""
    try:
        return _core_data_skadi_tile_id(lat_index, lon_index)
    except ValueError as exc:
        raise _terrain_catalog_error(exc) from None


def skadi_band(lat_index: int) -> str:
    """Core-derived Skadi latitude band, for example ``N36``."""
    try:
        return _core_data_skadi_band(lat_index)
    except ValueError as exc:
        raise _terrain_catalog_error(exc) from None


def skadi_archive_url(lat_index: int, lon_index: int) -> str:
    """Core-derived terrain source URL for one tile."""
    try:
        return _core_data_skadi_archive_url(lat_index, lon_index)
    except ValueError as exc:
        raise _terrain_catalog_error(exc) from None


def terrain_tile_index(lat_deg: float, lon_deg: float) -> tuple[int, int]:
    """Core-derived tile index covering a latitude/longitude coordinate."""
    try:
        lat_index, lon_index = _core_data_terrain_tile_index(lat_deg, lon_deg)
    except ValueError as exc:
        raise _terrain_catalog_error(exc) from None
    return int(lat_index), int(lon_index)


def dted_tile_filename(lat_index: int, lon_index: int) -> str:
    """Core-derived DTED tile filename read by :class:`sidereon.DtedTerrain`."""
    try:
        return _core_data_dted_tile_filename(lat_index, lon_index)
    except ValueError as exc:
        raise _terrain_catalog_error(exc) from None


def dted_block_dir(lat_index: int, lon_index: int) -> str:
    """Core-derived DTED ten-degree cache block directory."""
    try:
        return _core_data_dted_block_dir(lat_index, lon_index)
    except ValueError as exc:
        raise _terrain_catalog_error(exc) from None


def dted_cache_relpath(lat_index: int, lon_index: int) -> str:
    """Core-derived DTED cache path below a terrain root."""
    try:
        return _core_data_dted_cache_relpath(lat_index, lon_index)
    except ValueError as exc:
        raise _terrain_catalog_error(exc) from None


def parse_skadi_tile_id(tile_id: str) -> tuple[int, int]:
    """Parse a Skadi tile id through core validation."""
    try:
        lat_index, lon_index = _core_data_parse_skadi_tile_id(tile_id)
    except ValueError as exc:
        raise _terrain_catalog_error(exc) from None
    return int(lat_index), int(lon_index)


def hgt_to_dted(lat_index: int, lon_index: int, hgt: bytes) -> bytes:
    """Convert decompressed SRTM1 HGT bytes to deterministic DTED bytes."""
    try:
        return bytes(_core_data_hgt_to_dted(lat_index, lon_index, hgt))
    except ValueError as exc:
        raise _hgt_conversion_error(exc) from None


def predicted_day_offset(center: str) -> int:
    """Day offset a predicted IONEX alias maps to relative to its target date.

    ``cod_prd1`` is the current/near-future day (offset 0); ``cod_prd2`` is the
    day after (offset +1). Every other center returns 0.
    """
    try:
        return int(_core_data_predicted_day_offset(center))
    except ValueError as exc:
        raise _catalog_error(exc) from None


def _as_date(target: Union[_dt.date, _dt.datetime]) -> _dt.date:
    if isinstance(target, _dt.datetime):
        return _as_naive_datetime(target).date()
    if isinstance(target, _dt.date):
        return target
    raise UnsupportedProduct(f"target must be a date or datetime, got {target!r}")


def _as_naive_datetime(target: Union[_dt.date, _dt.datetime]) -> _dt.datetime:
    if isinstance(target, _dt.datetime):
        if target.tzinfo is not None and target.utcoffset() is not None:
            return target.astimezone(_dt.timezone.utc).replace(tzinfo=None)
        return target.replace(tzinfo=None)
    if isinstance(target, _dt.date):
        return _dt.datetime(target.year, target.month, target.day)
    raise UnsupportedProduct(f"target must be a date or datetime, got {target!r}")


def _normalize_date(date: _dt.date) -> _dt.date:
    if isinstance(date, _dt.datetime):
        return _as_date(date)
    return date


def _validate_sample(sample: str) -> None:
    if (
        not isinstance(sample, str)
        or len(sample) != 3
        or not sample[:2].isdigit()
        or not ("A" <= sample[2] <= "Z")
    ):
        raise UnsupportedProduct(f"invalid sample code: {sample!r}")


def _validate_issue(issue: str) -> None:
    if not isinstance(issue, str) or len(issue) != 4 or not issue.isdigit():
        raise UnsupportedProduct(f"invalid issue time: {issue!r}")
    hh, mm = int(issue[:2]), int(issue[2:])
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise UnsupportedProduct(f"invalid issue time: {issue!r}")


def _default_sample(center: str, content: str) -> str:
    try:
        return _core_data_default_sample(center, content)
    except ValueError as exc:
        raise _catalog_error(exc) from None


def default_sample_for_date(center: str, content: str, date: _dt.date) -> str:
    """Published default sample token for one center/product/date."""
    date = _normalize_date(date)
    try:
        return _core_data_default_sample_for_date(
            center, content, date.year, date.month, date.day
        )
    except (AttributeError, ValueError) as exc:
        raise _catalog_error(exc) from None


def supported_samples(
    center: str,
    content: str,
    date: _dt.date,
    issue: Optional[str] = None,
) -> list[str]:
    """Officially cataloged sample tokens for one product date and issue.

    The result is product-, date-, and issue-aware. For an issue-based product
    line, omitting ``issue`` queries the ``0000`` issue; product construction
    still requires an explicit issue. Unsupported centers, products, eras, and
    issue values raise :class:`UnsupportedProduct`.
    """
    date = _normalize_date(date)
    try:
        return list(
            _core_data_supported_samples(
                center, content, date.year, date.month, date.day, issue
            )
        )
    except (AttributeError, ValueError) as exc:
        raise _catalog_error(exc) from None


def product_solution_class(center: str, content: str) -> str:
    """Solution class for a supported center/product family.

    This is product-aware: for example, IGS SP3 is ``"final"`` while IGS
    broadcast navigation is ``"broadcast"``.
    """
    try:
        return _core_data_product_solution_class(center, content)
    except ValueError as exc:
        raise _catalog_error(exc) from None


class Sp3ContentStartConvention(Enum):
    """Relationship between an SP3 filename epoch and its first content epoch."""

    FILENAME_EPOCH = "filename_epoch"
    FILENAME_EPOCH_MINUS_ONE_DAY = "filename_epoch_minus_one_day"

    @property
    def content_start_offset_s(self) -> int:
        """Seconds added to the filename epoch to obtain the content start."""
        if self is Sp3ContentStartConvention.FILENAME_EPOCH:
            return 0
        return -86_400


def sp3_content_start_convention(
    center: str, date: _dt.date, issue: Optional[str] = None
) -> Sp3ContentStartConvention:
    """Cataloged first-content convention for one exact SP3 product issue.

    ``issue`` is required for centers with issue times (the ultra-rapid ones and
    ``wum_nrt``), must be one of that center's published issues, and must be
    omitted for product lines without issue times.
    """
    date = _normalize_date(date)
    try:
        code, offset_s = _core_data_sp3_content_start_convention(
            center, date.year, date.month, date.day, issue
        )
    except (AttributeError, ValueError) as exc:
        raise _catalog_error(exc) from None

    try:
        convention = Sp3ContentStartConvention(code)
    except ValueError as exc:
        raise RuntimeError(
            f"core returned unknown SP3 content-start code {code!r}"
        ) from exc
    if convention.content_start_offset_s != offset_s:
        raise RuntimeError(
            "core returned inconsistent SP3 content-start code and offset: "
            f"{code!r}, {offset_s}"
        )
    return convention


# --- product -------------------------------------------------------------


@dataclass(frozen=True)
class Product:
    """A GNSS product specification.

    A pure value identifying one archived file: the analysis center, content
    type, calendar date, temporal sampling, and optional sub-daily issue time.
    It resolves deterministically (no network) to a canonical filename and a
    full archive URL.
    """

    center: str
    content: str
    date: _dt.date
    sample: str
    issue: Optional[str] = None
    span: Optional[str] = None
    pattern: Optional[str] = None
    filename: Optional[str] = None
    cache_filename: Optional[str] = None
    url: Optional[str] = None
    compression: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.date, _dt.datetime):
            object.__setattr__(self, "date", _as_date(self.date))
        cdef = _center_def(self.center)
        if self.content not in content_types():
            raise UnsupportedProduct(f"unknown content type: {self.content!r}")
        if self.content not in cdef["products"]:
            raise UnsupportedProduct(f"{self.center} does not serve {self.content}")
        _validate_sample(self.sample)
        issues = cdef["issues"]
        if issues:
            if self.issue is None:
                raise UnsupportedProduct(f"{self.center} requires an issue time")
            _validate_issue(self.issue)
            if self.issue not in issues:
                raise UnsupportedProduct(
                    f"{self.center} does not publish issue {self.issue!r}"
                )
        elif self.issue is not None:
            raise UnsupportedProduct(f"{self.center} does not take an issue time")
        self.canonical_filename()

    @property
    def gps_week(self) -> int:
        return gps_week(self.date)

    @property
    def day_of_year(self) -> int:
        return day_of_year(self.date)

    def canonical_filename(self) -> str:
        """The canonical official filename, without transport compression."""
        if self.filename is not None:
            return self.filename
        try:
            return _core_data_canonical_filename(
                self.center,
                self.content,
                self.date.year,
                self.date.month,
                self.date.day,
                self.sample,
                self.issue,
            )
        except ValueError as exc:
            raise _catalog_error(exc) from None

    def _compression(self) -> str:
        if self.compression is not None:
            return self.compression
        try:
            # Do not report a center-wide current compression for an era whose
            # direct archive layout is deliberately unsupported.
            if self.url is None:
                self.archive_url()
            return _core_data_archive_compression(self.center, self.content)
        except ValueError as exc:
            raise _catalog_error(exc) from None

    def archive_compression(self) -> str:
        """Transport compression used by this product's direct archive."""
        return self._compression()

    def _protocol(self) -> str:
        return _center_def(self.center)["protocol"]

    def archive_url(self) -> str:
        """The full, compressed (``.gz`` where gzipped) archive URL."""
        if self.url is not None:
            return self.url
        try:
            return _core_data_archive_url(
                self.center,
                self.content,
                self.date.year,
                self.date.month,
                self.date.day,
                self.sample,
                self.issue,
            )
        except ValueError as exc:
            raise _catalog_error(exc) from None


# --- product builders ----------------------------------------------------


def product(
    center: str,
    content: str,
    date: _dt.date,
    sample: Optional[str] = None,
    *,
    issue: Optional[str] = None,
) -> Product:
    """Build a :class:`Product` for any center/content/date/sample."""
    date = _normalize_date(date)
    if sample is None:
        try:
            sample = _core_data_product_sample(
                center,
                content,
                date.year,
                date.month,
                date.day,
                issue,
            )
        except ValueError as exc:
            raise _catalog_error(exc) from None
    return Product(
        center=center, content=content, date=date, sample=sample, issue=issue
    )


def mgex_ionex(center: str, date: _dt.date, *, sample: Optional[str] = None) -> Product:
    """Build an IONEX product for ``center`` on ``date`` (single exact day)."""
    return product(center, "ionex", date, sample)


def rapid_ionex(date: _dt.date, *, sample: Optional[str] = None) -> Product:
    """Build the CODE rapid IONEX product (``COD0OPSRAP``) for a UTC day."""
    return product("cod_rap", "ionex", date, sample)


def predicted_ionex(
    center: str, date: _dt.date, *, sample: Optional[str] = None
) -> Product:
    """Build a CODE predicted IONEX product for a UTC day.

    ``center`` is ``"cod_prd1"`` (1-day-ahead, ``COD0OPSP0D``) or
    ``"cod_prd2"`` (2-day-ahead, ``COD0OPSP1D``); both are archived under
    AIUB's ``CODE/IONO/PRD/``. The horizon is encoded by offsetting the target
    day (:func:`predicted_day_offset`), so the product's date is its map date.
    """
    if center not in ("cod_prd1", "cod_prd2"):
        raise UnknownCenter(
            f"predicted_ionex center must be cod_prd1 or cod_prd2, got {center!r}"
        )
    target = _normalize_date(date) + _dt.timedelta(days=predicted_day_offset(center))
    return product(center, "ionex", target, sample)


def predicted_ionex_line_candidates(
    map_date: _dt.date, *, sample: Optional[str] = None
) -> list[Product]:
    """Ordered cross-line candidates for one predicted IONEX map date.

    Both CODE predicted lines publish a map for every map date, each under its
    own filename token (``COD0OPSP0D`` for ``cod_prd1``, ``COD0OPSP1D`` for
    ``cod_prd2``). The two-day line is produced a day earlier, so ``cod_prd2``
    is routinely published while ``cod_prd1`` is still absent when CODE runs
    behind. Candidates are ordered ``cod_prd1`` first, cover the SAME map
    date (never a neighboring day's map), and keep their distinct line
    identities so resolved provenance names the line actually served. The
    walk is opt-in; :func:`predicted_ionex` keeps its fail-closed single-line
    behavior.
    """
    map_date = _normalize_date(map_date)
    try:
        rows = _core_data_predicted_ionex_line_candidates(
            map_date.year, map_date.month, map_date.day, sample
        )
    except ValueError as exc:
        raise _catalog_error(exc) from None
    return [
        Product(
            center=center,
            content="ionex",
            date=_dt.date(year, month, day),
            sample=row_sample,
            issue=issue or None,
        )
        for (center, year, month, day, row_sample, issue, _filename, _url) in rows
    ]


@dataclass(frozen=True)
class PublishedObject:
    """One object observed in an archive listing.

    ``observed_at`` is the archive-reported modification text, verbatim;
    archives disagree on format and time zone, so it is never reinterpreted.
    """

    path: str
    observed_at: Optional[str] = None


@dataclass(frozen=True)
class PublishedProduct:
    """Newest published issue of one center + product line."""

    date: _dt.date
    issue: str
    filename: str
    observed_at: Optional[str] = None


@dataclass(frozen=True)
class NominalIssue:
    """The next product issue nominally due at or after a UTC instant.

    ``covers`` has ``"observed"`` and ``"predicted"`` entries. Each is either
    ``None`` or a half-open interval with UTC ``"from"`` and ``"until"``
    datetimes.
    """

    identity: "ProductIdentity"
    due_at: _dt.datetime
    covers: Mapping[str, Optional[Mapping[str, _dt.datetime]]]


def parse_archive_listing(body: str) -> list[PublishedObject]:
    """Parse the object entries out of an archive listing body.

    Dialect detection is closed: a body that fits none of the recognized
    listing surfaces (Apache/XHTML autoindex, AIUB whole-tree CSV, FTP
    ``LIST``) raises instead of returning a best-effort empty result, which
    would be indistinguishable from "nothing published".

    An FTP server may answer ``LIST`` of a directory that does not exist yet, as
    that of a new GPS week, with an empty listing. That body is refused here too:
    read it as nothing published in that directory and go on to the next address of
    :func:`publication_listing_urls`.
    """
    try:
        rows = _core_data_parse_archive_listing(body)
    except ValueError as exc:
        raise _catalog_error(exc) from None
    return [PublishedObject(path=path, observed_at=observed) for path, observed in rows]


def newest_published_product(
    center: str, content: str, objects: Sequence[PublishedObject]
) -> Optional[PublishedProduct]:
    """Newest published issue for a center + product line among listed objects.

    ``None`` means the listing was readable but held no object of this line -
    distinct from an unreachable archive, which surfaces as a transport error
    in the caller's fetch layer.
    """
    try:
        row = _core_data_newest_published_product(
            center,
            content,
            [(objekt.path, objekt.observed_at) for objekt in objects],
        )
    except ValueError as exc:
        raise _catalog_error(exc) from None
    if row is None:
        return None
    year, month, day, issue, filename, observed_at = row
    return PublishedProduct(
        date=_dt.date(year, month, day),
        issue=issue,
        filename=filename,
        observed_at=observed_at,
    )


def publication_listing_urls(center: str, content: str, around: _dt.date) -> list[str]:
    """Bounded archive listing URLs answering "newest published issue".

    At most two URLs, newest directory first; never a polling loop.
    """
    around = _normalize_date(around)
    try:
        return _core_data_publication_listing_urls(
            center, content, around.year, around.month, around.day
        )
    except ValueError as exc:
        raise _catalog_error(exc) from None


def published_issue_age(
    published: PublishedProduct, now: _dt.datetime
) -> _dt.timedelta:
    """Time from a published issue's nominal epoch to ``now``.

    This is the "N hours behind nominal" lag number: the newest published
    issue's filename epoch against the caller's clock. A timezone-aware
    ``now`` is converted to UTC; a naive ``now`` is interpreted as UTC. The
    verbatim ``observed_at`` text carries the archive's own modification claim
    where one exists.
    """
    published_date = _normalize_date(published.date)
    now = _as_naive_datetime(now)
    try:
        minutes = _core_data_published_issue_age_minutes(
            published_date.year,
            published_date.month,
            published_date.day,
            published.issue,
            published.filename,
            now.year,
            now.month,
            now.day,
            now.hour,
            now.minute,
            now.second,
        )
    except ValueError as exc:
        raise _catalog_error(exc) from None
    return _dt.timedelta(minutes=minutes)


def _utc_product_datetime(row: tuple[int, int, int, int, int, int]) -> _dt.datetime:
    return _dt.datetime(*row, tzinfo=_dt.timezone.utc)


def _nominal_coverage_interval(
    row: Optional[
        tuple[
            tuple[int, int, int, int, int, int],
            tuple[int, int, int, int, int, int],
        ]
    ],
) -> Optional[Mapping[str, _dt.datetime]]:
    if row is None:
        return None
    start, until = row
    return {
        "from": _utc_product_datetime(start),
        "until": _utc_product_datetime(until),
    }


def next_issue_due(center: str, content: str, now: _dt.datetime) -> NominalIssue:
    """Return the next catalog issue nominally due at or after ``now``.

    This is a network-free schedule query and does not claim the archive has
    published the issue. A timezone-aware input is converted to UTC; a naive
    input is interpreted as UTC. Because the catalog works at whole-second
    resolution, a fractional input second advances to the next whole second.
    """
    if not isinstance(now, _dt.datetime):
        raise UnsupportedProduct(f"now must be a datetime, got {now!r}")
    if now.tzinfo is not None and now.utcoffset() is not None:
        normalized = now.astimezone(_dt.timezone.utc).replace(tzinfo=None)
    else:
        normalized = now
    if normalized.microsecond:
        normalized = (normalized + _dt.timedelta(seconds=1)).replace(microsecond=0)
    try:
        identity_json, due_at, observed, predicted = _core_data_next_issue_due(
            center,
            content,
            normalized.year,
            normalized.month,
            normalized.day,
            normalized.hour,
            normalized.minute,
            normalized.second,
        )
    except ValueError as exc:
        raise _catalog_error(exc) from None
    return NominalIssue(
        identity=_exact_product_identity(_json.loads(identity_json)),
        due_at=_utc_product_datetime(due_at),
        covers={
            "observed": _nominal_coverage_interval(observed),
            "predicted": _nominal_coverage_interval(predicted),
        },
    )


def resolve_first_published(
    candidates: Sequence[Product], objects: Sequence[PublishedObject]
) -> Optional[int]:
    """Index of the first candidate whose exact archive object is listed.

    Candidates stay in preference order and keep their own identities, so
    the resolved index preserves the line actually served in provenance.
    """
    try:
        return _core_data_resolve_first_published(
            [
                (
                    candidate.center,
                    candidate.content,
                    candidate.date.year,
                    candidate.date.month,
                    candidate.date.day,
                    candidate.sample,
                    candidate.issue,
                )
                for candidate in candidates
            ],
            [(objekt.path, objekt.observed_at) for objekt in objects],
        )
    except ValueError as exc:
        raise _catalog_error(exc) from None


def mgex_sp3(center: str, date: _dt.date, *, sample: Optional[str] = None) -> Product:
    """Build an MGEX/precise SP3 product for a center and date."""
    return product(center, "sp3", date, sample)


def ops_ultra_sp3(
    center: str,
    target: Union[_dt.date, _dt.datetime],
    *,
    sample: Optional[str] = None,
    issue: Optional[str] = None,
    available_issues: Optional[Sequence[tuple[_dt.date, str]]] = None,
) -> Product:
    """Build the OPS SP3 product of a center with several issues a day.

    These are the ultra-rapid centers and the near-real-time center ``wum_nrt``.
    Pass a ``date`` with an explicit ``issue`` (defaults to ``"0000"``), or a
    ``datetime`` target and the latest issue not after that time is selected. A
    timezone-aware ``datetime`` is converted to UTC; a naive ``datetime`` is
    interpreted as UTC. If ``available_issues`` is given, selection falls back
    to the newest issue present in that list, and raises ``UnsupportedProduct``
    if the list has none, as an empty list does. When ``sample`` is omitted, the
    core catalog selects the published cadence for that exact issue, including
    intraday transitions.
    """
    cdef = _center_def(center)
    if not cdef["issues"] or "sp3" not in cdef["products"]:
        raise UnsupportedProduct(f"{center} has no SP3 products with issue times")
    if isinstance(target, _dt.datetime):
        if issue is not None:
            date = _as_date(target)
        else:
            date, issue = _latest_ultra_issue(
                center, _as_naive_datetime(target), available_issues
            )
    else:
        date = _as_date(target)
        if issue is None:
            issue = "0000"
    if sample is None:
        try:
            locations = _core_data_ultra_sp3_locations(
                center, date.year, date.month, date.day, issue
            )
        except ValueError as exc:
            raise _catalog_error(exc) from None
        if not locations:
            raise UnsupportedProduct(
                f"{center} has no SP3 location for {date} issue {issue}"
            )
        # The core orders candidates with the exact published cadence for this
        # issue first. This matters at intraday cadence transitions, which a
        # date-only default cannot represent.
        sample = locations[0][2]
    return Product(center, "sp3", date, sample, issue)


def _issue_epoch(date: _dt.date, issue: str) -> _dt.datetime:
    return _dt.datetime(date.year, date.month, date.day, int(issue[:2]), int(issue[2:]))


def _ultra_issue_candidates(
    center: str, target: _dt.datetime
) -> list[tuple[_dt.date, str]]:
    """Candidate ultra issues at or before ``target``, newest first."""
    try:
        rows = _core_data_ultra_issue_candidates(
            center,
            target.year,
            target.month,
            target.day,
            target.hour,
            target.minute,
            target.second,
        )
    except ValueError as exc:
        raise _catalog_error(exc) from None
    return [(_dt.date(year, month, day), issue) for (year, month, day, issue) in rows]


def _latest_ultra_issue(
    center: str,
    target: _dt.datetime,
    available: Optional[Sequence[tuple[_dt.date, str]]],
) -> tuple[_dt.date, str]:
    candidates = _ultra_issue_candidates(center, target)
    if available is None:
        if not candidates:
            raise UnsupportedProduct(f"no ultra issue at or before {target}")
        return candidates[0]
    available_set = {(_normalize_date(d), i) for (d, i) in available}
    for cand in candidates:
        if cand in available_set:
            return cand
    raise UnsupportedProduct(f"no available ultra issue at or before {target}")


def ultra_issue_candidates(
    center: str, target: _dt.datetime
) -> list[tuple[_dt.date, str]]:
    """The issues of a center at or before ``target``, newest first, as date and
    ``HHMM``: those of the target day and the day before.

    A timezone-aware ``datetime`` is converted to UTC; a naive one is UTC. A center
    without separate issues raises ``UnsupportedProduct``.
    """
    if not isinstance(target, _dt.datetime):
        raise TypeError("target must be a datetime")
    return _ultra_issue_candidates(center, _as_naive_datetime(target))


def ultra_sp3_candidates(center: str, date: _dt.date, issue: str) -> list["Product"]:
    """The SP3 products that a center can have for one issue, in the order to try them.

    An issue can have several file names, such as that of an earlier span or sampling.
    """
    return _sp3_products_for_issue(center, _normalize_date(date), issue, None)


def gim_date_candidates(
    center: str, target: Union[_dt.date, _dt.datetime], lookback: int
) -> list[_dt.date]:
    """The dates to try for an ionosphere map, newest first: that of ``target`` and the
    ``lookback`` days before it."""
    return _gim_date_candidates(center, target, lookback)


@dataclass(frozen=True)
class StationObservations:
    """File name and address of the daily observations of a station.

    ``filename`` is without the compression of the archive, ``url`` with it.
    """

    station: str
    date: _dt.date
    sample: str
    filename: str
    url: str
    protocol: str


def station_observations(
    station: str, date: _dt.date, *, sample: Optional[str] = None
) -> StationObservations:
    """The daily RINEX 3 observations of a station of the IGS network.

    ``station`` is the identifier of nine characters, such as ``"WTZR00DEU"``, and
    ``sample`` the sampling in the file name, 30 seconds (``"30S"``) if it is left out.
    """
    date = _normalize_date(date)
    try:
        name, sampling, filename, url, protocol = _core_data_station_observations(
            station, date.year, date.month, date.day, sample
        )
    except ValueError as exc:
        raise _catalog_error(exc) from None
    return StationObservations(name, date, sampling, filename, url, protocol)


def canonical_filename(
    center: str,
    content: str,
    date: _dt.date,
    sample: Optional[str] = None,
    *,
    issue: Optional[str] = None,
) -> str:
    """The canonical official filename for a center/content/date/sample."""
    return product(center, content, date, sample, issue=issue).canonical_filename()


def archive_url(
    center: str,
    content: str,
    date: _dt.date,
    sample: Optional[str] = None,
    *,
    issue: Optional[str] = None,
) -> str:
    """The full, compressed archive URL for a center/content/date/sample."""
    return product(center, content, date, sample, issue=issue).archive_url()


# --- gim candidate days --------------------------------------------------


def _gim_date_candidates(
    center: str, target: Union[_dt.date, _dt.datetime], lookback: int
) -> list[_dt.date]:
    date = _as_date(target)
    try:
        rows = _core_data_gim_date_candidates(
            center, date.year, date.month, date.day, lookback
        )
    except ValueError as exc:
        raise _catalog_error(exc) from None
    return [_dt.date(year, month, day) for (year, month, day) in rows]


# --- cache ---------------------------------------------------------------


def default_cache_dir() -> str:
    """The default cache directory, ``user_cache_dir("sidereon")/gnss``."""
    return _os.path.join(platformdirs.user_cache_dir("sidereon"), "gnss")


def default_terrain_cache_dir() -> str:
    """The default terrain cache root, ``user_cache_dir("sidereon")/terrain``."""
    return _os.path.join(platformdirs.user_cache_dir("sidereon"), "terrain")


def _resolve_cache_dir(cache_dir: Optional[str]) -> str:
    return cache_dir if cache_dir is not None else default_cache_dir()


def _resolve_terrain_cache_dir(cache_dir: Optional[str]) -> str:
    return cache_dir if cache_dir is not None else default_terrain_cache_dir()


def _sha256(data: bytes) -> str:
    return _hashlib.sha256(data).hexdigest()


def _validate_cache_component(component: str) -> None:
    if (
        component in ("", ".", "..")
        or "/" in component
        or "\\" in component
        or "\x00" in component
        or ".." in component
        or _os.path.isabs(component)
    ):
        raise CacheNotWritable(f"unsafe cache path component: {component!r}")


def _validate_cache_name(filename: str) -> None:
    _validate_cache_component(filename)


def _cache_path(cache_dir: str, filename: str) -> str:
    _validate_cache_name(filename)
    return _os.path.join(cache_dir, filename)


def _terrain_cache_path(cache_dir: str, relpath: str) -> str:
    parts = relpath.split("/")
    if len(parts) != 2:
        raise CacheNotWritable(f"unsafe terrain cache path: {relpath!r}")
    for part in parts:
        _validate_cache_component(part)
    return _os.path.join(cache_dir, parts[0], parts[1])


def _catalog_rel_cache_path(cache_dir: str, relpath: str) -> str:
    parts = relpath.split("/")
    if len(parts) != 2:
        raise CacheNotWritable(f"unsafe cache path: {relpath!r}")
    for part in parts:
        _validate_cache_component(part)
    return _os.path.join(cache_dir, parts[0], parts[1])


def _provenance_path(path: str) -> str:
    return path + ".provenance.json"


def _no_coverage_path(path: str) -> str:
    return path + ".no_coverage.json"


def _read_cached(path: str) -> Optional[bytes]:
    """The bytes of a cache file, None if there is none.

    A file that is there and cannot be read is a failure of the cache. It says
    nothing about the product or its source.
    """
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except FileNotFoundError:
        return None
    except OSError as exc:
        from sidereon import distribution

        raise distribution.CacheReadFailure(
            f"cannot read cache file {path}: {exc}"
        ) from exc


def _read_cached_json(path: str) -> Optional[dict]:
    """A provenance sidecar or a no-coverage marker.

    One that is no JSON object counts as missing; the next download writes it anew.
    """
    content = _read_cached(path)
    try:
        value = None if content is None else _json.loads(content)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _read_provenance(path: str) -> Optional[dict]:
    return _read_cached_json(_provenance_path(path))


def _fetched_at(provenance: Optional[dict]) -> Optional[_dt.datetime]:
    if not provenance:
        return None
    value = provenance.get("fetched_at")
    if not isinstance(value, str):
        return None
    try:
        parsed = _dt.datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_dt.timezone.utc)
    return parsed.astimezone(_dt.timezone.utc)


def _fresh_enough(path: str, max_age_s: float) -> bool:
    fetched_at = _fetched_at(_read_provenance(path))
    if fetched_at is None:
        return False
    age_s = (_dt.datetime.now(_dt.timezone.utc) - fetched_at).total_seconds()
    return age_s <= max_age_s


def _classify(path: str, expected_sha256: Optional[str]) -> tuple[str, object]:
    """Classify a cache entry: ('hit'|'absent'|'stale'|'unverified', detail).

    The detail of a hit is the verified content.
    """
    data = _read_cached(path)
    if data is None:
        return ("absent", None)

    got = _sha256(data)
    if expected_sha256 is not None:
        if got == expected_sha256.lower():
            return ("hit", data)
        return ("stale", ChecksumMismatch(expected_sha256.lower(), got))

    prov = _read_provenance(path)
    if prov and isinstance(
        prov.get("sha256_data", prov.get("sha256_decompressed")), str
    ):
        recorded = prov.get("sha256_data", prov.get("sha256_decompressed")).lower()
        if got == recorded:
            return ("hit", data)
        return ("stale", ChecksumMismatch(recorded, got))
    return ("unverified", path)


def _gunzip(compressed: bytes, max_bytes: int) -> bytes:
    """Decompress a complete gzip member sequence under one output cap."""
    try:
        return _gunzip_members(compressed, max_bytes)
    except _GzipSizeLimitError as exc:
        raise DecompressError(str(exc)) from None
    except _GzipIntegrityError as exc:
        raise DecompressError(str(exc)) from None


def _ensure_dir(directory: str) -> None:
    try:
        _os.makedirs(directory, exist_ok=True)
    except OSError as exc:
        raise CacheNotWritable(f"cannot create cache dir {directory}: {exc}") from exc


def _write_temp(directory: str, data: bytes) -> str:
    import tempfile

    try:
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=directory)
        with _os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            _os.fsync(handle.fileno())
        return tmp
    except OSError as exc:
        raise CacheNotWritable(f"cannot write to cache dir {directory}: {exc}") from exc


def _commit(path: str, decompressed: bytes, provenance: dict) -> str:
    """Atomically commit the file and its required provenance sidecar."""
    directory = _os.path.dirname(path)
    sidecar = _provenance_path(path)
    _ensure_dir(directory)
    json_bytes = _json.dumps(provenance, indent=2).encode("utf-8")

    data_tmp = _write_temp(directory, decompressed)
    try:
        prov_tmp = _write_temp(directory, json_bytes)
    except CacheNotWritable:
        _silent_remove(data_tmp)
        raise

    # Publish the provenance sidecar first, then the data file, so a data file is
    # never visible without its provenance (a reader keys on the data file and
    # treats data-without-sidecar as unverified). A crash between the two leaves
    # at most an orphan sidecar, which is harmless and overwritten on the next
    # commit. On failure we only clean up our own temp files and never unlink a
    # path that may already be a valid published product.
    try:
        _os.replace(prov_tmp, sidecar)
    except OSError as exc:
        _silent_remove(prov_tmp)
        _silent_remove(data_tmp)
        raise CacheNotWritable(f"cannot commit provenance for {path}: {exc}") from exc

    try:
        _os.replace(data_tmp, path)
    except OSError as exc:
        _silent_remove(data_tmp)
        raise CacheNotWritable(f"cannot commit {path}: {exc}") from exc
    return path


def _commit_json_sidecar(path: str, payload: dict) -> str:
    directory = _os.path.dirname(path)
    _ensure_dir(directory)
    json_bytes = _json.dumps(payload, indent=2).encode("utf-8")
    tmp = _write_temp(directory, json_bytes)
    try:
        _os.replace(tmp, path)
    except OSError as exc:
        _silent_remove(tmp)
        raise CacheNotWritable(f"cannot commit {path}: {exc}") from exc
    return path


def _commit_no_coverage_marker(path: str, tile_id: str, url: str, protocol: str) -> str:
    return _commit_json_sidecar(
        _no_coverage_path(path),
        {
            "source_url": url,
            "protocol": protocol,
            "status": 404,
            "tile_id": tile_id,
            "fetched_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        },
    )


def _read_no_coverage_marker(path: str, tile_id: str, url: str, protocol: str) -> bool:
    marker = _read_cached_json(_no_coverage_path(path))
    return (
        marker is not None
        and marker.get("status") == 404
        and marker.get("tile_id") == tile_id
        and marker.get("source_url") == url
        and marker.get("protocol") == protocol
    )


def _delete_no_coverage_marker(path: str) -> None:
    _silent_remove(_no_coverage_path(path))


def _silent_remove(path: str) -> None:
    try:
        _os.remove(path)
    except OSError:
        pass


# --- download ------------------------------------------------------------


def _check_host(url: str, protocol: str) -> None:
    parts = urlsplit(url)
    if parts.hostname not in _ALLOWED_HOSTS:
        raise NetworkError(f"host not allowed: {parts.hostname}")
    if parts.scheme != protocol:
        raise NetworkError(f"scheme mismatch: {parts.scheme} != {protocol} for {url}")


def _download(url: str, protocol: str, opts: dict) -> bytes:
    _check_host(url, protocol)
    timeout = opts.get("timeout_s", _DEFAULT_TIMEOUT_S)
    max_bytes = opts.get("max_compressed_bytes", _DEFAULT_MAX_COMPRESSED_BYTES)
    return _attempts(
        lambda deadline: _download_once(url, timeout, max_bytes, deadline), url, opts
    )


_Fetched = TypeVar("_Fetched")


def _attempts(
    once: Callable[[DownloadDeadline], _Fetched], url: str, opts: dict
) -> _Fetched:
    """Try a request again while that may help and time is left."""
    retries = opts.get("retries", _DEFAULT_RETRIES)
    _check_retries(retries)
    backoff = opts.get("backoff_s", _DEFAULT_BACKOFF_S)
    total = opts.get("total_timeout_s", _DEFAULT_TOTAL_TIMEOUT_S)
    with DownloadDeadline(total) as deadline:
        attempt = 0
        while True:
            attempt += 1
            try:
                fetched = once(deadline)
            except DownloadSizeExceeded:
                raise
            except Exception as error:
                # What a connection cut at the end of the time gives says nothing.
                if deadline.expired:
                    raise _total_timeout(url, total) from error
                again = (
                    _retryable_status(error.status)
                    if isinstance(error, HttpStatusError)
                    else isinstance(error, NetworkError)
                )
                if not again or attempt >= retries:
                    raise
            else:
                if deadline.expired:
                    raise _total_timeout(url, total)
                return fetched
            # A wait that ends with the time leaves none for another attempt.
            wait = backoff * (2 ** (attempt - 1))
            if wait >= deadline.left():
                raise _total_timeout(url, total)
            _sleep(wait)
            if deadline.expired:
                raise _total_timeout(url, total)


class _TotalTimeout(NetworkError):
    """A download that did not end within its total time."""


def _total_timeout(url: str, seconds: Optional[float]) -> NetworkError:
    return _TotalTimeout(f"the download of {url} did not end within {seconds} s")


@_contextmanager
def _stream(method: str, url: str, **options: Any) -> Iterator[httpx.Response]:
    """`httpx.stream`, which takes no request extensions."""
    with httpx.Client() as client, client.stream(method, url, **options) as response:
        yield response


def _sleep(seconds: float) -> None:
    if seconds > 0:
        import time

        time.sleep(seconds)


def _download_once(
    url: str,
    timeout: float,
    max_bytes: int,
    deadline: Optional[DownloadDeadline] = None,
) -> bytes:
    deadline = deadline or DownloadDeadline(None)
    current_url = url
    redirects_followed = 0
    while True:
        try:
            with _stream(
                "GET",
                current_url,
                follow_redirects=False,
                timeout=deadline.within(timeout),
                extensions=deadline.extensions(),
            ) as response:
                status = response.status_code
                if status == 200:
                    buf = bytearray()
                    for chunk in response.iter_bytes(chunk_size=_STREAM_CHUNK_BYTES):
                        if deadline.expired:
                            raise NetworkError(f"out of time for {current_url}")
                        if _append_bounded(buf, chunk, max_bytes):
                            response.close()
                            raise DownloadSizeExceeded(
                                f"compressed payload exceeded {max_bytes} bytes"
                            )
                    return bytes(buf)
                if status == 404:
                    raise FileNotFoundOnArchive(current_url, status)
                if 300 <= status < 400:
                    current_url = _validated_redirect_url(
                        current_url,
                        status,
                        response.headers.get("location") or "",
                        redirects_followed,
                    )
                    redirects_followed += 1
                    continue
                raise HttpStatusError(status, current_url)
        except httpx.HTTPError as exc:
            raise NetworkError(f"network error for {current_url}: {exc}") from exc


def _validated_redirect_url(
    source_url: str, status: int, location: str, redirects_followed: int
) -> str:
    try:
        target, _, _ = _core_resolve_product_redirect(
            "direct", source_url, location, redirects_followed
        )
    except ValueError:
        raise RedirectNotAllowed(status, source_url) from None
    return target


def _provenance(
    url: str, protocol: str, compression: str, downloaded: bytes, decompressed: bytes
) -> dict:
    data_digest = _sha256(decompressed)
    return {
        "source_url": url,
        "protocol": protocol,
        "compression": compression,
        "sha256_data": data_digest,
        "size_data": len(decompressed),
        "sha256_downloaded": _sha256(downloaded),
        "sha256_compressed": _sha256(downloaded),
        "sha256_decompressed": data_digest,
        "size_downloaded": len(downloaded),
        "size_compressed": len(downloaded),
        "size_decompressed": len(decompressed),
        "fetched_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "fetcher": "sidereon.data",
    }


# --- fetch ---------------------------------------------------------------


def _check_earthdata_auth(auth: object, distributors: object) -> None:
    """Refuse a login that no request would use."""
    if auth is not None and distributors is None:
        raise ValueError("earthdata_auth is used only with distributors")


def fetch(
    product: Product,
    *,
    cache_dir: Optional[str] = None,
    offline: bool = False,
    sha256: Optional[str] = None,
    max_decompressed_bytes: int = _DEFAULT_MAX_DECOMPRESSED_BYTES,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    total_timeout_s: Optional[float] = _DEFAULT_TOTAL_TIMEOUT_S,
    retries: int = _DEFAULT_RETRIES,
    backoff_s: float = _DEFAULT_BACKOFF_S,
    max_compressed_bytes: int = _DEFAULT_MAX_COMPRESSED_BYTES,
    distributors: Optional[
        Sequence[Union["Distribution", "DistributionSource"]]
    ] = None,
    earthdata_auth: Optional["EarthdataAuth"] = None,
) -> str:
    """Fetch a product, returning the local path to its decompressed file.

    Cache-first: a verified cache hit returns immediately with no network. A
    corrupt cache hit is re-downloaded online and is terminal offline; an
    unverifiable hit (no provenance sidecar and no caller checksum) is
    re-downloaded online and is a miss offline (an untrusted file is never
    returned). A cache file that is there and cannot be read raises
    :class:`sidereon.distribution.CacheReadFailure`; with ``distributors`` it is
    downloaded again, and raises offline or if the download fails. Raises a
    :class:`DataError` subclass on failure.

    ``distributors`` lists the network sources to ask in order, direct archive
    or NASA CDDIS; ``earthdata_auth`` is the login for CDDIS. The product then
    goes through exact acquisition and its cache: the path is another one than
    without the list, and the errors are those of
    :func:`sidereon.distribution.acquire`. A source that has not got the
    product, does not carry it or cannot be reached is followed by the next. A
    wrong checksum or content, a failed login or a refused redirect ends the
    fetch.
    """
    check_total_timeout(total_timeout_s)
    if distributors is not None:
        from sidereon import distribution

        return distribution._acquire_catalog_product(
            product,
            distributors=distributors,
            cache_dir=cache_dir,
            offline=offline,
            earthdata_auth=earthdata_auth,
            sha256=sha256,
            timeout_s=timeout_s,
            total_timeout_s=total_timeout_s,
            retries=retries,
            backoff_s=backoff_s,
            max_archive_bytes=max_compressed_bytes,
            max_product_bytes=max_decompressed_bytes,
        ).path
    _check_earthdata_auth(earthdata_auth, distributors)
    resolved = _resolve_cache_dir(cache_dir)
    filename = product.canonical_filename()
    path = _cache_path(resolved, product.cache_filename or filename)

    state, detail = _classify(path, sha256)
    if state == "hit":
        return path
    if state == "absent":
        if offline:
            raise OfflineCacheMiss(f"not cached: {filename}")
        return _download_and_cache(
            product,
            path,
            sha256,
            max_decompressed_bytes,
            dict(
                timeout_s=timeout_s,
                total_timeout_s=total_timeout_s,
                retries=retries,
                backoff_s=backoff_s,
                max_compressed_bytes=max_compressed_bytes,
            ),
        )
    if state == "unverified":
        if offline:
            raise OfflineCacheMiss(
                f"cached but unverifiable (no provenance sidecar): {filename}"
            )
        return _download_and_cache(
            product,
            path,
            sha256,
            max_decompressed_bytes,
            dict(
                timeout_s=timeout_s,
                total_timeout_s=total_timeout_s,
                retries=retries,
                backoff_s=backoff_s,
                max_compressed_bytes=max_compressed_bytes,
            ),
        )
    # stale
    if offline:
        raise detail  # ChecksumMismatch
    return _download_and_cache(
        product,
        path,
        sha256,
        max_decompressed_bytes,
        dict(
            timeout_s=timeout_s,
            total_timeout_s=total_timeout_s,
            retries=retries,
            backoff_s=backoff_s,
            max_compressed_bytes=max_compressed_bytes,
        ),
    )


def _download_and_cache(
    product: Product,
    path: str,
    sha256: Optional[str],
    max_decompressed_bytes: int,
    opts: dict,
) -> str:
    url = product.archive_url()
    protocol = product._protocol()
    compression = product._compression()
    downloaded = _download(url, protocol, opts)
    if compression == "gzip":
        decompressed = _gunzip(downloaded, max_decompressed_bytes)
    else:
        decompressed = downloaded
    if sha256 is not None:
        got = _sha256(decompressed)
        if got != sha256.lower():
            raise ChecksumMismatch(sha256.lower(), got)
    provenance = _provenance(url, protocol, compression, downloaded, decompressed)
    return _commit(path, decompressed, provenance)


# --- space weather -------------------------------------------------------


def fetch_space_weather(
    product: str = "sw_all",
    *,
    cache_dir: Optional[str] = None,
    offline: bool = False,
    sha256: Optional[str] = None,
    max_age_s: float = 86_400.0,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    total_timeout_s: Optional[float] = _DEFAULT_TOTAL_TIMEOUT_S,
    retries: int = _DEFAULT_RETRIES,
    backoff_s: float = _DEFAULT_BACKOFF_S,
    max_compressed_bytes: int = _DEFAULT_MAX_COMPRESSED_BYTES,
) -> "sidereon.SpaceWeatherTable":
    """Fetch and load a CelesTrak space-weather table.

    The product is mutable, so a verified cache hit is reused only while its
    provenance ``fetched_at`` is no older than ``max_age_s``. ``offline=True``
    returns a verified cached file at any age. A caller-supplied ``sha256`` pins
    an exact snapshot and is verified on every cache read and fetch.
    """
    check_total_timeout(total_timeout_s)
    if not _math.isfinite(max_age_s) or max_age_s < 0.0:
        raise UnsupportedProduct("max_age_s must be finite and non-negative")

    resolved = _resolve_cache_dir(cache_dir)
    relpath = space_weather_cache_relpath(product)
    path = _catalog_rel_cache_path(resolved, relpath)
    filename = space_weather_filename(product)

    state, detail = _classify(path, sha256)
    if state == "hit":
        if offline or sha256 is not None or _fresh_enough(path, max_age_s):
            return sidereon.load_space_weather(detail)
    elif state == "absent":
        if offline:
            raise OfflineCacheMiss(f"not cached: {filename}")
    elif state == "unverified":
        if offline:
            raise OfflineCacheMiss(
                f"cached but unverifiable (no provenance sidecar): {filename}"
            )
    else:
        if sha256 is not None or offline:
            raise detail

    downloaded = _download_space_weather_and_cache(
        product,
        path,
        sha256,
        dict(
            timeout_s=timeout_s,
            total_timeout_s=total_timeout_s,
            retries=retries,
            backoff_s=backoff_s,
            max_compressed_bytes=max_compressed_bytes,
        ),
    )
    return sidereon.load_space_weather(downloaded)


def _download_space_weather_and_cache(
    product: str,
    path: str,
    sha256: Optional[str],
    opts: dict,
) -> bytes:
    source = space_weather_source_entry()
    url = space_weather_archive_url(product)
    downloaded = _download(url, source.protocol, opts)
    if source.compression != "none":
        raise UnsupportedProduct(
            f"unsupported space-weather compression: {source.compression}"
        )
    if sha256 is not None:
        got = _sha256(downloaded)
        if got != sha256.lower():
            raise ChecksumMismatch(sha256.lower(), got)
    provenance = _provenance(
        url, source.protocol, source.compression, downloaded, downloaded
    )
    _commit(path, downloaded, provenance)
    return downloaded


def fetch_navcen_constellation_status(
    *,
    cache_dir: Optional[str] = None,
    offline: bool = False,
    sha256: Optional[str] = None,
    max_age_s: float = 86_400.0,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    total_timeout_s: Optional[float] = _DEFAULT_TOTAL_TIMEOUT_S,
    retries: int = _DEFAULT_RETRIES,
    backoff_s: float = _DEFAULT_BACKOFF_S,
    max_compressed_bytes: int = _DEFAULT_MAX_COMPRESSED_BYTES,
) -> bytes:
    """Fetch the NAVCEN status page as bytes, using the verified cache."""
    check_total_timeout(total_timeout_s)
    if not _math.isfinite(max_age_s) or max_age_s < 0.0:
        raise UnsupportedProduct("max_age_s must be finite and non-negative")
    path = _catalog_rel_cache_path(
        _resolve_cache_dir(cache_dir), "navcen/constellation.html"
    )
    state, detail = _classify(path, sha256)
    if state == "hit" and (
        offline or sha256 is not None or _fresh_enough(path, max_age_s)
    ):
        return detail
    if offline:
        if state == "stale":
            raise detail
        raise OfflineCacheMiss(f"not cached: {path}")
    if state == "stale" and sha256 is not None:
        raise detail
    source = navcen_source_entry()
    url = navcen_constellation_url()
    downloaded = _download(
        url,
        source.protocol,
        dict(
            timeout_s=timeout_s,
            total_timeout_s=total_timeout_s,
            retries=retries,
            backoff_s=backoff_s,
            max_compressed_bytes=max_compressed_bytes,
        ),
    )
    if sha256 is not None and _sha256(downloaded) != sha256.lower():
        raise ChecksumMismatch(sha256.lower(), _sha256(downloaded))
    _commit(
        path,
        downloaded,
        _provenance(url, source.protocol, "none", downloaded, downloaded),
    )
    return downloaded


def _download_gp(
    url: str, format: CelestrakGpFormat, opts: dict, cache_path: Optional[str]
) -> tuple[bytes, CelestrakGpResponse]:
    """Read and classify each GP response before deciding whether to retry."""
    _check_host(url, celestrak_gp_source_entry().protocol)

    def once(deadline: DownloadDeadline) -> tuple[bytes, CelestrakGpResponse]:
        buf = bytearray()
        try:
            with _stream(
                "GET",
                url,
                follow_redirects=False,
                timeout=deadline.within(opts["timeout_s"]),
                extensions=deadline.extensions(),
            ) as response:
                status = response.status_code
                for chunk in response.iter_bytes(chunk_size=_STREAM_CHUNK_BYTES):
                    if deadline.expired:
                        raise NetworkError(f"out of time for {url}")
                    if _append_bounded(buf, chunk, opts["max_compressed_bytes"]):
                        response.close()
                        raise DownloadSizeExceeded(
                            "GP response exceeded the buffered-bytes cap"
                        )
        except httpx.HTTPError as exc:
            raise NetworkError(f"network error for {url}: {exc}") from exc
        body = bytes(buf)
        try:
            parsed = parse_celestrak_gp_response(body, format)
        except CelestrakGpError as error:
            if not 200 <= status < 300 and not isinstance(
                error, (CelestrakGpNotModified, CelestrakGpDataNotFound)
            ):
                raise HttpStatusError(status, url) from None
            error.status = status
            error.url = url
            if error.detail is None:
                error.detail = {}
            error.detail.update(status=status, url=url)
            if isinstance(error, CelestrakGpNotModified):
                error.cache_path = cache_path
                error.detail["cache_path"] = cache_path
            raise
        if not 200 <= status < 300:
            raise HttpStatusError(status, url)
        return body, parsed

    return _attempts(once, url, opts)


def _fetch_celestrak_gp_url(
    url: str,
    format: CelestrakGpFormat,
    *,
    cache_dir: Optional[str],
    offline: bool,
    sha256: Optional[str],
    max_age_s: float,
    timeout_s: float,
    total_timeout_s: Optional[float],
    retries: int,
    backoff_s: float,
    max_compressed_bytes: int,
) -> CelestrakGpResponse:
    check_total_timeout(total_timeout_s)
    if not _math.isfinite(max_age_s) or max_age_s < 0.0:
        raise UnsupportedProduct("max_age_s must be finite and non-negative")
    key = _hashlib.sha256(url.encode("utf-8")).hexdigest()
    path = _catalog_rel_cache_path(_resolve_cache_dir(cache_dir), f"celestrak-gp/{key}")
    state, detail = _classify(path, sha256)
    if state == "hit" and (
        offline or sha256 is not None or _fresh_enough(path, max_age_s)
    ):
        return parse_celestrak_gp_response(detail, format)
    if state == "stale" and (offline or sha256 is not None):
        raise detail
    if offline:
        raise OfflineCacheMiss(f"not cached: {url}")
    source = celestrak_gp_source_entry()
    body, response = _download_gp(
        url,
        format,
        dict(
            timeout_s=timeout_s,
            total_timeout_s=total_timeout_s,
            retries=retries,
            backoff_s=backoff_s,
            max_compressed_bytes=max_compressed_bytes,
        ),
        path if state == "hit" else None,
    )
    if sha256 is not None and _sha256(body) != sha256.lower():
        raise ChecksumMismatch(sha256.lower(), _sha256(body))
    _commit(path, body, _provenance(url, source.protocol, "none", body, body))
    return response


def fetch_celestrak_gp(
    query: CelestrakGpQuery,
    format: CelestrakGpFormat = CelestrakGpFormat.JSON,
    *,
    cache_dir: Optional[str] = None,
    offline: bool = False,
    sha256: Optional[str] = None,
    max_age_s: float = 7_200.0,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    total_timeout_s: Optional[float] = _DEFAULT_TOTAL_TIMEOUT_S,
    retries: int = _DEFAULT_RETRIES,
    backoff_s: float = _DEFAULT_BACKOFF_S,
    max_compressed_bytes: int = _DEFAULT_MAX_COMPRESSED_BYTES,
) -> CelestrakGpResponse:
    """Fetch GP data, reusing verified cached responses for 7,200 seconds."""
    return _fetch_celestrak_gp_url(
        celestrak_gp_url(query, format),
        format,
        cache_dir=cache_dir,
        offline=offline,
        sha256=sha256,
        max_age_s=max_age_s,
        timeout_s=timeout_s,
        total_timeout_s=total_timeout_s,
        retries=retries,
        backoff_s=backoff_s,
        max_compressed_bytes=max_compressed_bytes,
    )


def fetch_constellation(
    system: sidereon.GnssSystem,
    format: CelestrakGpFormat = CelestrakGpFormat.JSON,
    *,
    cache_dir: Optional[str] = None,
    offline: bool = False,
    sha256: Optional[str] = None,
    max_age_s: float = 7_200.0,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    total_timeout_s: Optional[float] = _DEFAULT_TOTAL_TIMEOUT_S,
    retries: int = _DEFAULT_RETRIES,
    backoff_s: float = _DEFAULT_BACKOFF_S,
    max_compressed_bytes: int = _DEFAULT_MAX_COMPRESSED_BYTES,
) -> CelestrakGpResponse:
    """Fetch the GNSS GP group, reusing verified cache entries for 7,200 seconds."""
    return _fetch_celestrak_gp_url(
        celestrak_constellation_url(system, format),
        format,
        cache_dir=cache_dir,
        offline=offline,
        sha256=sha256,
        max_age_s=max_age_s,
        timeout_s=timeout_s,
        total_timeout_s=total_timeout_s,
        retries=retries,
        backoff_s=backoff_s,
        max_compressed_bytes=max_compressed_bytes,
    )


# --- terrain -------------------------------------------------------------


def fetch_dted(
    lat: float,
    lon: float,
    *,
    cache_dir: Optional[str] = None,
    offline: bool = False,
    sha256: Optional[str] = None,
    strict: bool = False,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    total_timeout_s: Optional[float] = _DEFAULT_TOTAL_TIMEOUT_S,
    retries: int = _DEFAULT_RETRIES,
    backoff_s: float = _DEFAULT_BACKOFF_S,
    max_compressed_bytes: int = _DEFAULT_MAX_COMPRESSED_BYTES,
    max_decompressed_bytes: int = _DEFAULT_MAX_DECOMPRESSED_BYTES,
) -> Optional[str]:
    """Fetch the DTED tile covering ``lat``/``lon`` and return its local path.

    A verified cache hit returns without a request. A known ocean/no-coverage
    tile returns ``None`` by default, or raises :class:`NoCoverage` when
    ``strict=True``. The returned file is written below the terrain cache root
    in the block-directory layout read by :class:`sidereon.DtedTerrain`.
    """
    check_total_timeout(total_timeout_s)
    lat_index, lon_index = terrain_tile_index(lat, lon)
    state, value = _fetch_dted_tile(
        lat_index,
        lon_index,
        cache_dir=cache_dir,
        offline=offline,
        sha256=sha256,
        strict=strict,
        timeout_s=timeout_s,
        total_timeout_s=total_timeout_s,
        retries=retries,
        backoff_s=backoff_s,
        max_compressed_bytes=max_compressed_bytes,
        max_decompressed_bytes=max_decompressed_bytes,
    )
    if state == "no_coverage":
        return None
    return str(value)


def _fetch_dted_tile(
    lat_index: int,
    lon_index: int,
    *,
    cache_dir: Optional[str],
    offline: bool,
    sha256: Optional[str],
    strict: bool,
    timeout_s: float,
    total_timeout_s: Optional[float],
    retries: int,
    backoff_s: float,
    max_compressed_bytes: int,
    max_decompressed_bytes: int,
) -> tuple[str, object]:
    tile_id = skadi_tile_id(lat_index, lon_index)
    url = skadi_archive_url(lat_index, lon_index)
    relpath = dted_cache_relpath(lat_index, lon_index)
    source = skadi_source_entry()
    root = _resolve_terrain_cache_dir(cache_dir)
    path = _terrain_cache_path(root, relpath)

    state, detail = _classify(path, sha256)
    if state == "hit" and sha256 is None and _zero_void_conversion(path):
        if offline:
            raise OfflineCacheMiss(
                f"cached {tile_id} was converted with SRTM voids written as 0 m; "
                "fetch it online to reconvert"
            )
        state = "reconvert"
    if state == "hit":
        return ("cached", path)
    if state == "absent":
        if _read_no_coverage_marker(path, tile_id, url, source.protocol):
            if strict:
                raise NoCoverage(tile_id)
            return ("no_coverage", tile_id)
        if offline:
            raise OfflineCacheMiss(f"not cached: {tile_id}")
    elif state == "unverified":
        if offline:
            raise OfflineCacheMiss(
                f"cached but unverifiable (no provenance sidecar): {tile_id}"
            )
    elif offline:
        raise detail

    try:
        downloaded = _download(
            url,
            source.protocol,
            dict(
                timeout_s=timeout_s,
                total_timeout_s=total_timeout_s,
                retries=retries,
                backoff_s=backoff_s,
                max_compressed_bytes=max_compressed_bytes,
            ),
        )
    except FileNotFoundOnArchive:
        _commit_no_coverage_marker(path, tile_id, url, source.protocol)
        if strict:
            raise NoCoverage(tile_id) from None
        return ("no_coverage", tile_id)

    if source.compression == "gzip":
        hgt = _gunzip(downloaded, max_decompressed_bytes)
    elif source.compression == "none":
        hgt = downloaded
    else:
        raise UnsupportedProduct(
            f"unsupported terrain compression: {source.compression}"
        )

    dt2 = hgt_to_dted(lat_index, lon_index, hgt)
    got = _sha256(dt2)
    if sha256 is not None and got != sha256.lower():
        raise ChecksumMismatch(sha256.lower(), got)

    provenance = _terrain_provenance(
        url=url,
        source=source,
        downloaded=downloaded,
        hgt=hgt,
        dt2=dt2,
        tile_id=tile_id,
        lat_index=lat_index,
        lon_index=lon_index,
    )
    committed = _commit(path, dt2, provenance)
    _delete_no_coverage_marker(path)
    return ("fetched", committed)


# The converter label recorded in a converted tile's provenance.
_DTED_CONVERTER = "sidereon-core hgt_to_dted v2"
# Converters that wrote SRTM voids (-32768) as 0 m instead of the DTED null, so
# a tile they wrote reads as sea level at its voids instead of as an unknown
# elevation.
_DTED_ZERO_VOID_CONVERTERS = frozenset({"sidereon-core hgt_to_dted v1"})


def _zero_void_conversion(path: str) -> bool:
    """Whether a cached tile's provenance names a converter that wrote voids
    as 0 m. A tile with no converter record was not converted here."""
    prov = _read_provenance(path)
    if not prov:
        return False
    return prov.get("converter") in _DTED_ZERO_VOID_CONVERTERS


def _terrain_provenance(
    *,
    url: str,
    source: TerrainSourceEntry,
    downloaded: bytes,
    hgt: bytes,
    dt2: bytes,
    tile_id: str,
    lat_index: int,
    lon_index: int,
) -> dict:
    hgt_gz_digest = _sha256(downloaded)
    hgt_digest = _sha256(hgt)
    dt2_digest = _sha256(dt2)
    return {
        "source_url": url,
        "protocol": source.protocol,
        "compression": source.compression,
        "sha256_data": dt2_digest,
        "size_data": len(dt2),
        "sha256_downloaded": hgt_gz_digest,
        "sha256_compressed": hgt_gz_digest,
        "sha256_decompressed": hgt_digest,
        "size_downloaded": len(downloaded),
        "size_compressed": len(downloaded),
        "size_decompressed": len(hgt),
        "sha256_hgt_gz": hgt_gz_digest,
        "sha256_hgt": hgt_digest,
        "sha256_dt2": dt2_digest,
        "size_dt2": len(dt2),
        "converter": _DTED_CONVERTER,
        "tile_id": tile_id,
        "lat_index": lat_index,
        "lon_index": lon_index,
        "fetched_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "fetcher": "sidereon.data",
    }


_DTED_OPTIONS = frozenset(
    (
        "sha256",
        "strict",
        "timeout_s",
        "total_timeout_s",
        "retries",
        "backoff_s",
        "max_compressed_bytes",
        "max_decompressed_bytes",
    )
)


def _check_dted_options(opts: Mapping[str, object]) -> None:
    """Refuse an option the tile fetch does not have."""
    for name in opts:
        if name not in _DTED_OPTIONS:
            raise TypeError(f"unexpected keyword argument {name!r}")


def prefetch_dted_bbox(
    min_lat: float,
    min_lon: float,
    max_lat: float,
    max_lon: float,
    *,
    cache_dir: Optional[str] = None,
    offline: bool = False,
    **opts,
) -> TerrainFetchReport:
    """Fetch every DTED tile intersecting an inclusive bounding box."""
    if max_lat < min_lat:
        raise ValueError("max_lat must be greater than or equal to min_lat")
    if max_lon < min_lon:
        raise ValueError("max_lon must be greater than or equal to min_lon")
    lat_min, lon_min = terrain_tile_index(min_lat, min_lon)
    lat_max, lon_max = terrain_tile_index(max_lat, max_lon)
    tiles = [
        (lat_index, lon_index)
        for lat_index in range(min(lat_min, lat_max), max(lat_min, lat_max) + 1)
        for lon_index in range(min(lon_min, lon_max), max(lon_min, lon_max) + 1)
    ]
    return _prefetch_dted_tile_indices(
        tiles, cache_dir=cache_dir, offline=offline, **opts
    )


def prefetch_dted_tiles(
    tiles: Union[Iterable[tuple[int, int]], Iterable[str], str],
    *,
    cache_dir: Optional[str] = None,
    offline: bool = False,
    **opts,
) -> TerrainFetchReport:
    """Fetch an iterable of ``(lat_index, lon_index)`` pairs or tile-id strings."""
    entries = [tiles] if isinstance(tiles, str) else list(tiles)
    fetched: list[str] = []
    cached: list[str] = []
    no_coverage: list[str] = []
    errors: list[tuple[str, DataError]] = []
    valid_tiles: list[tuple[int, int]] = []

    for entry in entries:
        try:
            lat_index, lon_index = _coerce_tile_entry(entry)
            valid_tiles.append((lat_index, lon_index))
        except DataError as exc:
            errors.append((str(entry), exc))

    report = _prefetch_dted_tile_indices(
        valid_tiles, cache_dir=cache_dir, offline=offline, **opts
    )
    fetched.extend(report.fetched)
    cached.extend(report.cached)
    no_coverage.extend(report.no_coverage)
    errors.extend(report.errors)
    return TerrainFetchReport(fetched, cached, no_coverage, errors)


def populate_terrain_cache(
    region: object,
    *,
    cache_dir: Optional[str] = None,
    offline: bool = False,
    **opts,
) -> TerrainFetchReport:
    """Populate the terrain cache for a bounding box or explicit tile iterable."""
    if isinstance(region, Mapping):
        return prefetch_dted_bbox(
            region["min_lat"],
            region["min_lon"],
            region["max_lat"],
            region["max_lon"],
            cache_dir=cache_dir,
            offline=offline,
            **opts,
        )
    if (
        isinstance(region, (list, tuple))
        and len(region) == 4
        and all(isinstance(value, (int, float)) for value in region)
    ):
        min_lat, min_lon, max_lat, max_lon = region
        return prefetch_dted_bbox(
            float(min_lat),
            float(min_lon),
            float(max_lat),
            float(max_lon),
            cache_dir=cache_dir,
            offline=offline,
            **opts,
        )
    return prefetch_dted_tiles(region, cache_dir=cache_dir, offline=offline, **opts)


def _prefetch_dted_tile_indices(
    tiles: Iterable[tuple[int, int]],
    *,
    cache_dir: Optional[str],
    offline: bool,
    **opts,
) -> TerrainFetchReport:
    fetched: list[str] = []
    cached: list[str] = []
    no_coverage: list[str] = []
    errors: list[tuple[str, DataError]] = []
    seen: set[tuple[int, int]] = set()
    _check_dted_options(opts)
    strict = bool(opts.pop("strict", False))

    for lat_index, lon_index in tiles:
        if (lat_index, lon_index) in seen:
            continue
        seen.add((lat_index, lon_index))
        try:
            tile_id = skadi_tile_id(lat_index, lon_index)
            state, value = _fetch_dted_tile(
                lat_index,
                lon_index,
                cache_dir=cache_dir,
                offline=offline,
                sha256=opts.get("sha256"),
                strict=strict,
                timeout_s=opts.get("timeout_s", _DEFAULT_TIMEOUT_S),
                total_timeout_s=opts.get("total_timeout_s", _DEFAULT_TOTAL_TIMEOUT_S),
                retries=opts.get("retries", _DEFAULT_RETRIES),
                backoff_s=opts.get("backoff_s", _DEFAULT_BACKOFF_S),
                max_compressed_bytes=opts.get(
                    "max_compressed_bytes", _DEFAULT_MAX_COMPRESSED_BYTES
                ),
                max_decompressed_bytes=opts.get(
                    "max_decompressed_bytes", _DEFAULT_MAX_DECOMPRESSED_BYTES
                ),
            )
        except NoCoverage as exc:
            no_coverage.append(exc.tile_id)
        except DataError as exc:
            key = _tile_error_key(lat_index, lon_index)
            errors.append((key, exc))
            continue
        if state == "fetched":
            fetched.append(str(value))
        elif state == "cached":
            cached.append(str(value))
        elif state == "no_coverage":
            no_coverage.append(str(value))
        else:
            errors.append((tile_id, UnsupportedProduct(f"unexpected state: {state}")))

    return TerrainFetchReport(fetched, cached, no_coverage, errors)


def _coerce_tile_entry(entry: object) -> tuple[int, int]:
    if isinstance(entry, str):
        return parse_skadi_tile_id(entry)
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        try:
            lat_index = int(entry[0])
            lon_index = int(entry[1])
        except (TypeError, ValueError) as exc:
            raise InvalidTileIndex(f"invalid terrain tile entry: {entry!r}") from exc
        skadi_tile_id(lat_index, lon_index)
        return lat_index, lon_index
    raise InvalidTileIndex(f"invalid terrain tile entry: {entry!r}")


def _tile_error_key(lat_index: int, lon_index: int) -> str:
    try:
        return skadi_tile_id(lat_index, lon_index)
    except DataError:
        return f"{lat_index},{lon_index}"


def fetch_ionex(
    center: str,
    target: Union[_dt.date, _dt.datetime],
    *,
    cache_dir: Optional[str] = None,
    offline: bool = False,
    sample: Optional[str] = None,
    lookback: int = 2,
    cross_line: bool = False,
    distributors: Optional[
        Sequence[Union["Distribution", "DistributionSource"]]
    ] = None,
    **fetch_opts,
) -> "sidereon.Ionex":
    """Fetch the newest available IONEX map for a target day, parsed.

    Walks candidate days newest-first (the rapid map lands a day or two late,
    predicted maps are published ahead of their target day). Every candidate
    uses the exact-identity acquisition path, including semantic date/cadence
    validation and source-specific cache isolation. Raises the first failure
    when no candidate gives a map, or the last absence when no source failed.

    ``cross_line=True`` (CODE predicted centers only) additionally walks the
    sibling predicted line for the SAME map date before falling back a day:
    the two-day line is produced earlier, so its map for a given day is
    routinely published while the one-day line's is still absent. Each line
    keeps its own exact identity and cache path, so provenance names the
    line actually served; the map date itself is never substituted by this
    step. Off by default: the single-line request stays fail-closed.

    ``distributors`` lists the network sources to ask in order for each
    candidate. Without it only the direct archive is asked, and
    ``earthdata_auth`` raises ``ValueError``. The walk over the candidates is
    that of :func:`fetch_merged_sp3`. A map of a later candidate than the one
    that failed is returned with a ``UserWarning``, because there is no report
    that names the failure.
    """
    from sidereon import distribution

    if cross_line and center not in ("cod_prd1", "cod_prd2"):
        raise UnsupportedProduct(
            f"cross_line applies to CODE predicted centers, got {center!r}"
        )

    _check_earthdata_auth(fetch_opts.get("earthdata_auth"), distributors)
    dates = _gim_date_candidates(center, target, lookback)
    acquire_opts = dict(fetch_opts, cache_dir=cache_dir, offline=offline)
    if "max_compressed_bytes" in acquire_opts:
        acquire_opts["max_archive_bytes"] = acquire_opts.pop("max_compressed_bytes")
    if "max_decompressed_bytes" in acquire_opts:
        acquire_opts["max_product_bytes"] = acquire_opts.pop("max_decompressed_bytes")
    walk = distribution._CandidateWalk(
        distributors, acquire_opts, distribution._LoginSession()
    )
    for date in dates:
        if cross_line:
            # ``dates`` are file/map dates for the requested line; the walk
            # enumerates both lines for that same map date, preferred line
            # first.
            candidates = predicted_ionex_line_candidates(date, sample=sample)
            if center == "cod_prd2":
                candidates = [candidates[1], candidates[0]]
        else:
            candidates = [product(center, "ionex", date, sample)]
        for prod in candidates:
            if distributors is None:
                # An identity that cannot be built is an error of the caller.
                distribution.identity(prod)
            delivered = walk.load(prod, sidereon.load_ionex)
            if delivered is not None:
                failure = walk.failure_before()
                if failure is not None:
                    _warn_of_later_candidate(prod, *failure)
                return delivered[1]
            if walk.stopped:
                raise walk.result()[2]
    if dates:
        raise walk.result()[2]
    raise UnsupportedProduct("no candidate IONEX days to try")


def _warn_of_later_candidate(
    product: Product, failed: Product, failure: "SourceFailure"
) -> None:
    detail = "" if failure.detail is None else f" ({failure.detail})"
    _warnings.warn(
        f"{product.canonical_filename()} is returned instead of "
        f"{failed.canonical_filename()}, because {failure.source.value} failed "
        f"with {failure.error_type}{detail}",
        UserWarning,
        stacklevel=3,
    )


# --- merged SP3 ----------------------------------------------------------


@dataclass(frozen=True)
class AbsentCenter:
    """A center that did not contribute to a merged SP3 fetch."""

    center: str
    filename: Optional[str]
    reason: str
    #: The catalog pattern of the product, ``"canonical"`` if the center has only
    #: one, as in :class:`Contributor`; None without a product.
    pattern: Optional[str] = None
    #: The address of the attempt that ``reason`` speaks of, or else that of the
    #: catalog at the same source. None without a product, and if that source does
    #: not carry it (``unsupported_distribution``).
    url: Optional[str] = None
    http_status: Optional[int] = None
    #: The ``detail`` of the failure, as in :class:`SourceFailure`: why the
    #: transport failed for ``transport_failure``, the raw text for
    #: ``unclassified_failure``; None otherwise.
    detail: Optional[str] = None
    #: The source at which the failure in ``reason`` happened. None if ``reason``
    #: is not a failure: ``failed`` is then false. The attempts say which sources
    #: were asked.
    source: Optional["DistributionSource"] = None
    #: Every attempt at the center in its order, as in
    #: :class:`AcquisitionFacts`: for all candidates, and with ``common_issue``
    #: for all issues asked for. Empty if no source was asked.
    attempts: tuple["SourceFailure", ...] = ()

    @property
    def failed(self) -> bool:
        """Whether the center failed, as opposed to not having the product."""
        return _core_center_absence_is_failure(self.reason)

    def to_dict(self) -> dict:
        """Return the secret-free public absence record."""
        out = {
            "center": self.center,
            "filename": self.filename,
            "reason": self.reason,
            "pattern": self.pattern,
            "url": self.url,
            "http_status": self.http_status,
            "source": None if self.source is None else self.source.value,
            "attempts": [attempt.to_dict() for attempt in self.attempts],
        }
        if self.reason in _DETAILED_ABSENCE_REASONS:
            out["detail"] = self.detail
        return out


_PRODUCT_IDENTITY_FIELDS = {
    "family",
    "analysis_center",
    "publisher",
    "solution_class",
    "campaign",
    "filename_version",
    "date",
    "issue",
    "span",
    "sample",
    "official_filename",
    "format",
    "format_version",
    "prediction_horizon_days",
}
_ARTIFACT_IDENTITY_FIELDS = {
    "schema_version",
    "requested_identity",
    "resolved_identity",
    "distribution_source",
    "official_filename",
    "product_sha256",
    "product_byte_length",
    "archive_sha256",
    "archive_byte_length",
    "compression",
}
_ACQUISITION_FACTS_FIELDS = {
    "schema_version",
    "retrieved_at",
    "cache_hit",
    "original_url",
    "final_url",
    "etag",
    "last_modified",
    "attempts",
}
_SOURCE_FAILURE_FIELDS = {"source", "error_type", "message", "url", "status"}


def _exact_fields(
    value: object, expected: set[str], description: str
) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(type(key) is not str for key in value):
        raise ValueError(f"{description} must be a string-keyed mapping")
    if set(value) != expected:
        raise ValueError(f"invalid {description} fields")
    return value


def _exact_str(value: object, description: str, *, nonempty: bool = True) -> str:
    if type(value) is not str or (nonempty and not value):
        raise ValueError(f"{description} must be a string")
    return value


def _optional_exact_str(value: object, description: str) -> Optional[str]:
    if value is None:
        return None
    return _exact_str(value, description)


def _exact_int(value: object, description: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{description} must be an integer")
    return value


def _exact_float(
    value: object, description: str, *, nonnegative: bool = False
) -> float:
    if type(value) is not float or not _math.isfinite(value):
        raise ValueError(f"{description} must be a finite float")
    if nonnegative and value < 0.0:
        raise ValueError(f"{description} must be non-negative")
    return value


def _exact_schema_version(value: object, description: str) -> None:
    if type(value) is not int or value != 1:
        raise ValueError(f"unsupported {description} schema version")


def _exact_date(value: object, description: str) -> _dt.date:
    text = _exact_str(value, description)
    parsed = _dt.date.fromisoformat(text)
    if parsed.isoformat() != text:
        raise ValueError(f"{description} is not canonical ISO-8601")
    return parsed


def _exact_product_identity(value: object) -> "ProductIdentity":
    from sidereon import distribution

    fields = _exact_fields(value, _PRODUCT_IDENTITY_FIELDS, "product identity")
    for name in (
        "family",
        "analysis_center",
        "publisher",
        "solution_class",
        "campaign",
        "issue",
        "span",
        "sample",
        "official_filename",
        "format",
    ):
        _exact_str(fields[name], f"product identity {name}")
    _exact_int(fields["filename_version"], "product identity filename_version")
    _exact_date(fields["date"], "product identity date")
    _optional_exact_str(fields["format_version"], "product identity format_version")
    horizon = fields["prediction_horizon_days"]
    if horizon is not None:
        _exact_int(horizon, "product identity prediction_horizon_days")
    return distribution.ProductIdentity.from_dict(fields)


def _exact_public_url(value: object, description: str) -> Optional[str]:
    from sidereon import distribution

    result = _optional_exact_str(value, description)
    if result is None:
        return None
    if result != distribution._sanitize_url(result) or not (
        result.startswith(("https://", "http://"))
        or (_is_ftp_url(result) and _on_catalog_ftp_host(result))
    ):
        raise ValueError(f"{description} must be a sanitized public URL")
    return result


def _is_ftp_url(url: str) -> bool:
    return url.startswith("ftp://")


def _ftp_center(center: str) -> bool:
    """Whether the catalog serves the center from an FTP archive."""
    return _center_def(center)["protocol"] == "ftp"


def _on_catalog_ftp_host(url: str) -> bool:
    """Whether an FTP address is on a host the catalog serves over FTP."""
    return any(
        url.startswith(f"ftp://{_center_def(center)['host']}/")
        for center in centers()
        if _ftp_center(center)
    )


def _validate_contributor_location(
    artifact: "ArtifactIdentity", facts: "AcquisitionFacts"
) -> None:
    """Check the addresses and the compression a contributor states.

    The original address is that of the exact product in the catalog, at the
    source the contributor names; a local file or bytes in memory have none.
    The catalog states the archive compression of the network sources, that of
    a local file or of bytes in memory was read from the bytes.

    A redirect may lead to any address, except from an FTP archive, which knows
    none.
    """
    from sidereon import distribution

    requested = artifact.requested_identity
    center = requested.analysis_center
    archive_url, _, compression = distribution._distribution_location(
        requested, artifact.distribution_source
    )
    addresses = {archive_url}
    if (
        center == "cod"
        and artifact.distribution_source is distribution.DistributionSource.DIRECT
    ):
        # Where 0.31.2 and 0.32.0 fetched the daily products of CODE. A cache
        # they filled hands the address on to the reports of later versions.
        addresses.add(
            archive_url.replace(
                "https://www.aiub.unibe.ch/download/", "http://ftp.aiub.unibe.ch/"
            )
        )
    if facts.original_url not in addresses:
        raise ValueError("original URL is not the catalog address of the product")
    if archive_url is not None and artifact.compression != compression:
        raise ValueError("archive compression is not that of the catalog")
    if _ftp_center(center):
        if facts.final_url not in (None, archive_url):
            raise ValueError("final URL is not the catalog address of the product")
    elif facts.final_url is not None and _is_ftp_url(facts.final_url):
        raise ValueError("final URL is not of the center's archive")
    _validate_attempt_addresses(center, facts.attempts)


def _validate_attempt_addresses(
    center: str, attempts: Sequence["SourceFailure"]
) -> None:
    """Check the addresses of the failed attempts at a center.

    An attempt at an FTP archive may be at an earlier candidate, so its address
    is that of any product of the center. FTP addresses belong to no other
    center.
    """
    from sidereon import distribution

    for attempt in attempts:
        url = attempt.url
        if url is None:
            continue
        if not _ftp_center(center):
            if _is_ftp_url(url):
                raise ValueError("source failure URL is not of the center's archive")
            continue
        filename = url.rpartition("/")[2].removesuffix(".gz")
        if (
            attempt.source is not distribution.DistributionSource.DIRECT
            or not _is_catalog_sp3_address(center, filename, url)
        ):
            raise ValueError("source failure URL is not a catalog address of a product")


def _is_catalog_sp3_address(center: str, filename: str, url: str) -> bool:
    """Whether `url` is where the catalog places the center's SP3 file."""
    named = newest_published_product(center, "sp3", [PublishedObject(filename)])
    return named is not None and any(
        candidate.canonical_filename() == filename and candidate.archive_url() == url
        for candidate in _sp3_products_for_issue(center, named.date, named.issue, None)
    )


def _exact_http_status(value: object, description: str) -> Optional[int]:
    """None, or an HTTP status code: an integer in 100-599 (RFC 9110
    section 15)."""
    if value is None:
        return None
    status = _exact_int(value, description, minimum=100)
    if status > 599:
        raise ValueError(f"{description} is not an HTTP status")
    return status


def _exact_failure_detail(error_type: str, value: object, description: str) -> str:
    """The detail of a failure that has one."""
    detail = _exact_str(value, f"{description} detail")
    if (
        error_type == "transport_failure"
        and not _core_is_transport_failure_detail(detail)
    ) or (error_type == "http_client_failure" and detail not in _HTTP_CLIENT_FAILURES):
        raise ValueError(f"{description} detail is unknown")
    return detail


def _exact_source_failure(value: object) -> "SourceFailure":
    from sidereon import distribution

    # An unclassified failure keeps its raw type and text. A transport or client
    # failure states its reason since report schema 4.
    kind = value.get("error_type") if isinstance(value, Mapping) else None
    detailed = kind == distribution.UNCLASSIFIED_FAILURE or (
        kind in ("transport_failure", "http_client_failure") and "detail" in value
    )
    # The outcome follows from the other fields and may be left out.
    stated = isinstance(value, Mapping) and "outcome" in value
    fields = _exact_fields(
        value,
        _SOURCE_FAILURE_FIELDS
        | ({"detail"} if detailed else set())
        | ({"outcome"} if stated else set()),
        "source failure",
    )
    source = distribution.DistributionSource(
        _exact_str(fields["source"], "source failure source")
    )
    error_type = _exact_str(fields["error_type"], "source failure error_type")
    message = _exact_str(fields["message"], "source failure message")
    url = _exact_public_url(fields["url"], "source failure URL")
    status = _exact_http_status(fields["status"], "source failure status")
    detail = None
    if detailed:
        detail = _exact_failure_detail(error_type, fields["detail"], "source failure")
    failure = distribution.SourceFailure(
        source, error_type, message, url, status, detail
    )
    if stated and (
        failure.outcome is None
        or _exact_str(fields["outcome"], "source failure outcome") != failure.outcome
    ):
        raise ValueError("source failure outcome does not follow from the failure")
    return failure


def _report_source_failures(value: object, schema: int) -> list["SourceFailure"]:
    """The attempts of a contributor or an absent center in a merge report."""
    if type(value) is not list:
        raise ValueError("source attempts must be a list")
    failures = []
    for item in value:
        failure = _exact_source_failure(item)
        # Every attempt states its outcome since schema 6, and none did before.
        if ("outcome" in item) != (schema >= 6):
            raise ValueError("source failure outcome disagrees with the report schema")
        _validate_failure_type(failure, schema)
        failures.append(failure)
    return failures


@dataclass(frozen=True)
class ArtifactIdentity:
    """Stable identity of one exact, verified SP3 artifact.

    Only reproducible fields belong here. Retrieval timestamps, HTTP metadata,
    cache status, failures, credentials, and local paths are deliberately kept
    in :class:`AcquisitionFacts` or omitted entirely.
    """

    requested_identity: "ProductIdentity"
    resolved_identity: "ProductIdentity"
    distribution_source: "DistributionSource"
    official_filename: str
    product_sha256: str
    product_byte_length: int
    archive_sha256: str
    archive_byte_length: int
    compression: str

    @classmethod
    def _from_provenance(
        cls, provenance: "AcquisitionProvenance"
    ) -> "ArtifactIdentity":
        return cls(
            requested_identity=provenance.requested_identity,
            resolved_identity=provenance.resolved_identity,
            distribution_source=provenance.distribution_source,
            official_filename=provenance.official_filename,
            product_sha256=provenance.sha256,
            product_byte_length=provenance.byte_length,
            archive_sha256=provenance.archive_sha256,
            archive_byte_length=provenance.archive_byte_length,
            compression=provenance.archive_compression,
        )

    def to_dict(self) -> dict:
        """Return the complete, secret-free reproducible identity."""
        return {
            "schema_version": 1,
            "requested_identity": self.requested_identity.to_dict(),
            "resolved_identity": self.resolved_identity.to_dict(),
            "distribution_source": self.distribution_source.value,
            "official_filename": self.official_filename,
            "product_sha256": self.product_sha256,
            "product_byte_length": self.product_byte_length,
            "archive_sha256": self.archive_sha256,
            "archive_byte_length": self.archive_byte_length,
            "compression": self.compression,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "ArtifactIdentity":
        """Restore a persisted artifact identity for core verification."""
        from sidereon import distribution

        fields = _exact_fields(value, _ARTIFACT_IDENTITY_FIELDS, "artifact identity")
        _exact_schema_version(fields["schema_version"], "artifact identity")
        return cls(
            requested_identity=_exact_product_identity(fields["requested_identity"]),
            resolved_identity=_exact_product_identity(fields["resolved_identity"]),
            distribution_source=distribution.DistributionSource(
                _exact_str(fields["distribution_source"], "distribution source")
            ),
            official_filename=_exact_str(
                fields["official_filename"], "artifact official filename"
            ),
            product_sha256=_exact_str(
                fields["product_sha256"], "artifact product SHA-256"
            ),
            product_byte_length=_exact_int(
                fields["product_byte_length"],
                "artifact product byte length",
                minimum=1,
            ),
            archive_sha256=_exact_str(
                fields["archive_sha256"], "artifact archive SHA-256"
            ),
            archive_byte_length=_exact_int(
                fields["archive_byte_length"],
                "artifact archive byte length",
                minimum=1,
            ),
            compression=_exact_str(fields["compression"], "artifact compression"),
        )


@dataclass(frozen=True)
class AcquisitionFacts:
    """Secret-free observations about how one exact artifact was acquired."""

    retrieved_at: str
    cache_hit: bool
    original_url: Optional[str]
    final_url: Optional[str]
    etag: Optional[str]
    last_modified: Optional[str]
    attempts: tuple["SourceFailure", ...] = ()

    @classmethod
    def _from_provenance(
        cls, provenance: "AcquisitionProvenance"
    ) -> "AcquisitionFacts":
        return cls(
            retrieved_at=provenance.retrieved_at,
            cache_hit=provenance.cache_hit,
            original_url=provenance.original_url,
            final_url=provenance.final_url,
            etag=provenance.etag,
            last_modified=provenance.last_modified,
            attempts=provenance.attempts,
        )

    def to_dict(self) -> dict:
        """Return observations without credentials, cookies, or local paths."""
        return {
            "schema_version": 1,
            "retrieved_at": self.retrieved_at,
            "cache_hit": self.cache_hit,
            "original_url": self.original_url,
            "final_url": self.final_url,
            "etag": self.etag,
            "last_modified": self.last_modified,
            "attempts": [attempt.to_dict() for attempt in self.attempts],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "AcquisitionFacts":
        """Restore persisted secret-free acquisition observations."""
        fields = _exact_fields(value, _ACQUISITION_FACTS_FIELDS, "acquisition facts")
        _exact_schema_version(fields["schema_version"], "acquisition facts")
        attempts = fields["attempts"]
        if type(attempts) is not list:
            raise ValueError("acquisition attempts must be a list")
        cache_hit = fields["cache_hit"]
        if type(cache_hit) is not bool:
            raise ValueError("acquisition cache_hit must be a boolean")
        retrieved_at = _exact_str(fields["retrieved_at"], "retrieval time")
        retrieved = _dt.datetime.fromisoformat(retrieved_at)
        if retrieved.tzinfo is None or retrieved.isoformat() != retrieved_at:
            raise ValueError("retrieval time must be canonical ISO-8601 with an offset")
        return cls(
            retrieved_at=retrieved_at,
            cache_hit=cache_hit,
            original_url=_exact_public_url(fields["original_url"], "original URL"),
            final_url=_exact_public_url(fields["final_url"], "final URL"),
            etag=_optional_exact_str(fields["etag"], "ETag"),
            last_modified=_optional_exact_str(fields["last_modified"], "Last-Modified"),
            attempts=tuple(_exact_source_failure(attempt) for attempt in attempts),
        )


@dataclass(frozen=True)
class Sp3MergeInputIdentity:
    """Complete canonical identity returned by the shared Rust core.

    Iteration yields ``(schema_version, stable_id)`` to preserve compatibility
    with the original two-value return contract.
    """

    schema_version: int
    stable_id: str
    canonical_contributors: tuple[ArtifactIdentity, ...]
    precedence_contributors: Optional[tuple[ArtifactIdentity, ...]]

    def __iter__(self) -> Iterator[Union[int, str]]:
        yield self.schema_version
        yield self.stable_id


@dataclass(frozen=True)
class Contributor:
    """A center that contributed an SP3 product to a merged fetch."""

    center: str
    filename: str
    date: _dt.date
    issue: Optional[str]
    pattern: Optional[str] = None
    artifact_identity: Optional[ArtifactIdentity] = None
    acquisition_facts: Optional[AcquisitionFacts] = None

    def to_dict(self) -> dict:
        """Return a complete, portable contributor record."""
        if self.artifact_identity is None or self.acquisition_facts is None:
            raise ValueError("SP3 contributor provenance is incomplete")
        return {
            "center": self.center,
            "filename": self.filename,
            "date": self.date.isoformat(),
            "issue": self.issue,
            "pattern": self.pattern,
            "artifact_identity": self.artifact_identity.to_dict(),
            "acquisition_facts": self.acquisition_facts.to_dict(),
        }


def _merge_flag_to_dict(flag: "sidereon.Sp3MergeFlag") -> dict:
    return {
        "satellite": flag.satellite,
        "jd_whole": flag.jd_whole,
        "jd_fraction": flag.jd_fraction,
        "sources": flag.sources,
    }


def _transform_to_dict(
    transform: Optional[tuple[list[float], float, list[float]]],
    *,
    rates: bool,
) -> Optional[dict]:
    if transform is None:
        return None
    translation, scale, rotation = transform
    if rates:
        return {
            "translation_mm_per_year": translation,
            "scale_ppb_per_year": scale,
            "rotation_mas_per_year": rotation,
        }
    return {
        "translation_mm": translation,
        "scale_ppb": scale,
        "rotation_mas": rotation,
    }


def _frame_reconciliation_to_dict(
    reconciliation: "sidereon.Sp3FrameReconciliation",
) -> dict:
    span = reconciliation.epoch_year_span
    return {
        "source_index": reconciliation.source_index,
        "source_label": reconciliation.source_label,
        "target_label": reconciliation.target_label,
        "method": reconciliation.method,
        "asserted_label_set": reconciliation.asserted_label_set,
        "source_frame": reconciliation.source_frame,
        "target_frame": reconciliation.target_frame,
        "catalog_source_frame": reconciliation.catalog_source_frame,
        "catalog_target_frame": reconciliation.catalog_target_frame,
        "catalog_inverse": reconciliation.catalog_inverse,
        "reference_epoch_year": reconciliation.reference_epoch_year,
        "parameters": _transform_to_dict(reconciliation.parameters, rates=False),
        "rates": _transform_to_dict(reconciliation.rates, rates=True),
        "provenance": reconciliation.provenance,
        "epoch_year_span": None if span is None else list(span),
        "records_affected": reconciliation.records_affected,
        "identity": reconciliation.identity,
    }


def _agreement_cell_to_dict(metric: "sidereon.Sp3AgreementMetric") -> dict:
    return {
        "satellite": metric.satellite,
        "jd_whole": metric.jd_whole,
        "jd_fraction": metric.jd_fraction,
        "position_members": metric.position_members,
        "position_rms_m": metric.position_rms_m,
        "position_max_m": metric.position_max_m,
        "clock_members": metric.clock_members,
        "clock_rms_s": metric.clock_rms_s,
        "clock_max_s": metric.clock_max_s,
    }


def _agreement_epoch_to_dict(epoch: "sidereon.Sp3EpochAgreement") -> dict:
    return {
        "jd_whole": epoch.jd_whole,
        "jd_fraction": epoch.jd_fraction,
        "satellites": epoch.satellites,
        "position_rms_m": epoch.position_rms_m,
        "position_max_m": epoch.position_max_m,
        "clock_rms_s": epoch.clock_rms_s,
        "clock_max_s": epoch.clock_max_s,
    }


def _merge_epoch_to_dict(epoch: "sidereon.ClockInstant") -> dict:
    """An exact merge epoch: its time scale with the split Julian date, or with
    the integer nanoseconds from J2000 for an epoch held that way."""
    if epoch.repr_kind == "Nanos":
        return {"time_scale": epoch.scale.abbrev, "nanos_since_j2000": epoch.nanos}
    return {
        "time_scale": epoch.scale.abbrev,
        "jd_whole": epoch.jd_whole,
        "jd_fraction": epoch.fraction,
    }


def _optional_merge_epoch_to_dict(
    epoch: Optional["sidereon.ClockInstant"],
) -> Optional[dict]:
    return None if epoch is None else _merge_epoch_to_dict(epoch)


def _cell_selection_to_dict(
    selection: Optional["sidereon.Sp3CellSelection"],
) -> Optional[dict]:
    """How the merge arrived at a written value: the one source it came from,
    or the members a rule combined."""
    if selection is None:
        return None
    if selection.kind == "single_source":
        return {"kind": "single_source", "source": selection.selected_source}
    if selection.kind == "precedence":
        return {
            "kind": "precedence",
            "source": selection.selected_source,
            "members": list(selection.members),
        }
    return {
        "kind": "combined",
        "rule": selection.rule.label,
        "members": list(selection.members),
    }


def _continuity_defect_to_dict(defect: "sidereon.Sp3ContinuityDefect") -> dict:
    """A continuity defect with the summary `Sp3.check_continuity` reports
    (`from_j2000_s`, `to_j2000_s`, `magnitude`, `bound`) and every field of its
    kind."""
    kind = defect.kind
    out = {"kind": kind, "satellite": defect.satellite}
    if kind == "duplicate_epoch":
        out.update(
            from_j2000_s=defect.epoch_j2000_s,
            to_j2000_s=defect.epoch_j2000_s,
            magnitude=float(defect.occurrences),
            bound=None,
            epoch_j2000_s=defect.epoch_j2000_s,
            occurrences=defect.occurrences,
        )
    elif kind == "single_sample_series":
        out.update(from_j2000_s=None, to_j2000_s=None, magnitude=None, bound=None)
    elif kind == "unusable_sample":
        out.update(
            from_j2000_s=defect.epoch_j2000_s,
            to_j2000_s=defect.epoch_j2000_s,
            magnitude=None,
            bound=None,
            epoch_j2000_s=defect.epoch_j2000_s,
            sample_index=defect.sample_index,
            reason=defect.reason,
        )
    elif kind == "speed_bound":
        out.update(
            from_j2000_s=defect.from_j2000_s,
            to_j2000_s=defect.to_j2000_s,
            magnitude=defect.implied_speed_m_s,
            bound=defect.bound_m_s,
            interval_s=defect.interval_s,
            displacement_m=defect.displacement_m,
            implied_speed_m_s=defect.implied_speed_m_s,
            bound_m_s=defect.bound_m_s,
        )
    elif kind == "hold_out_residual":
        out.update(
            from_j2000_s=defect.preceding_j2000_s,
            to_j2000_s=defect.epoch_j2000_s,
            magnitude=defect.residual_m,
            bound=defect.tolerance_m,
            epoch_j2000_s=defect.epoch_j2000_s,
            preceding_j2000_s=defect.preceding_j2000_s,
            residual_m=defect.residual_m,
            tolerance_m=defect.tolerance_m,
            node_epochs_j2000_s=list(defect.node_epochs_j2000_s),
        )
    else:  # pragma: no cover - a defect kind this binding does not name
        raise ValueError(f"unknown SP3 continuity defect kind {kind!r}")
    return out


def _merge_continuity_to_dict(
    continuity: Optional["sidereon.Sp3MergeContinuityReport"],
) -> Optional[dict]:
    if continuity is None:
        return None
    violations = [
        {
            "defect": _continuity_defect_to_dict(violation.defect),
            "from_sources": list(violation.from_sources),
            "to_sources": list(violation.to_sources),
            "cells": [
                {
                    "epoch_j2000_s": cell.epoch_j2000_s,
                    "role": cell.role,
                    "selection": _cell_selection_to_dict(cell.selection),
                }
                for cell in violation.cells
            ],
            "sources": list(violation.sources),
            "crosses_contributors": violation.crosses_contributors,
        }
        for violation in continuity.violations
    ]
    return {
        "defects": [_continuity_defect_to_dict(item) for item in continuity.defects],
        "attested": continuity.attested,
        "pairs_checked": continuity.pairs_checked,
        "residuals_checked": continuity.residuals_checked,
        "residuals_skipped": continuity.residuals_skipped,
        "untested": [
            {
                "satellite": sample.satellite,
                "epoch_j2000_s": sample.epoch_j2000_s,
                "reason": sample.reason,
                "tolerance_m": sample.tolerance_m,
            }
            for sample in continuity.untested
        ],
        "violations": violations,
        "splices": [item for item in violations if item["crosses_contributors"]],
    }


def _merge_provenance_to_dict(
    provenance: Optional["sidereon.Sp3MergeProvenance"],
) -> Optional[dict]:
    if provenance is None:
        return None
    return {
        "mode": provenance.mode.label,
        "cells": [
            {
                "epoch": _merge_epoch_to_dict(cell.epoch),
                "satellite": cell.satellite,
                "position": _cell_selection_to_dict(cell.position),
                "clock": _cell_selection_to_dict(cell.clock),
            }
            for cell in provenance.cells
        ],
        "transitions": [
            {
                "satellite": transition.satellite,
                "epoch": _merge_epoch_to_dict(transition.epoch),
                "from_source": transition.from_source,
                "to_source": transition.to_source,
                "reason": transition.reason,
            }
            for transition in provenance.transitions
        ],
        "coverage": [
            {
                "source": coverage.source,
                "cells_contributed": coverage.cells_contributed,
                "cells_selected": coverage.cells_selected,
                "first_epoch": _optional_merge_epoch_to_dict(coverage.first_epoch),
                "last_epoch": _optional_merge_epoch_to_dict(coverage.last_epoch),
                "cells_absent": coverage.cells_absent,
            }
            for coverage in provenance.coverage
        ],
    }


def _merge_audit_to_dict(report: "sidereon.Sp3MergeReport") -> dict:
    """What a merge did not write, and the continuity and provenance it was
    asked for: the report schema 3 fields."""
    return {
        "dropped_input_epochs": [
            {
                "source": dropped.source,
                "epoch_index": dropped.epoch_index,
                "epoch": _merge_epoch_to_dict(dropped.epoch),
                "reason": dropped.reason,
            }
            for dropped in report.dropped_input_epochs
        ],
        "omitted_epochs": [
            _merge_epoch_to_dict(epoch) for epoch in report.omitted_epochs
        ],
        "arc_withheld": [
            {
                "satellite": flag.satellite,
                "epoch": _merge_epoch_to_dict(flag.epoch),
                "sources": list(flag.sources),
            }
            for flag in report.arc_withheld
        ],
        "clock_omissions": [
            {
                "epoch": _merge_epoch_to_dict(omission.epoch),
                "satellite": omission.satellite,
                "source": omission.source,
                "reason": omission.reason,
                "preferred": omission.preferred_source,
                "cell_has_clock": omission.cell_has_clock,
            }
            for omission in report.clock_omissions
        ],
        "continuity": _merge_continuity_to_dict(report.continuity),
        "provenance": _merge_provenance_to_dict(report.provenance),
    }


def _merge_result_to_dict(report: "sidereon.Sp3MergeReport") -> dict:
    return {
        "frame_reconciliations": [
            _frame_reconciliation_to_dict(item) for item in report.frame_reconciliations
        ],
        "quarantined": [_merge_flag_to_dict(item) for item in report.quarantined],
        "single_source": [_merge_flag_to_dict(item) for item in report.single_source],
        "position_outliers": [
            _merge_flag_to_dict(item) for item in report.position_outliers
        ],
        "clock_outliers": [_merge_flag_to_dict(item) for item in report.clock_outliers],
        "agreement": {
            "position_rms_m": report.position_agreement_rms_m,
            "position_max_m": report.position_agreement_max_m,
            "clock_rms_s": report.clock_agreement_rms_s,
            "clock_max_s": report.clock_agreement_max_s,
            "cells": [_agreement_cell_to_dict(item) for item in report.agreement],
            "epochs": [
                _agreement_epoch_to_dict(item) for item in report.agreement_epochs
            ],
        },
        **_merge_audit_to_dict(report),
    }


@dataclass
class MergeReport:
    """Audit report for a merged SP3 fetch.

    Carries the per-center contribution audit plus the binding's own SP3 merge
    report (``merge_report``). Single contributors deliberately follow the same
    merge path so every supplied merge option is applied consistently.
    :meth:`to_dict` writes schema 6 of the merge report. As in schema 2, an
    agreement cell for a clock-only record has no position metrics and an epoch
    with no multi-source position consensus has no position spread (both
    ``None``). Schema 3 adds what the merge did not write
    (``dropped_input_epochs``, ``omitted_epochs``, ``arc_withheld``,
    ``clock_omissions``) and the ``continuity`` and ``provenance`` records
    (each ``None`` when the merge was not asked for it), and the merge policy
    records the ``verify_continuity`` and ``provenance`` options that asked.
    Schema 4 names the reason of an absent center as the failure of an attempt
    is named, and a transport failure states its ``detail``. Schema 5 states the
    ``source`` and the ``attempts`` of an absent center. Schema 6 states the
    ``outcome`` of every attempt, of contributors too. Version 4.11.0 and older
    refuse schema 6.
    """

    contributors: list[Contributor]
    absent: list[AbsentCenter]
    source_count: int
    single_product: bool
    merged: bool
    merge_report: Optional["sidereon.Sp3MergeReport"] = field(default=None)
    stable_input_identity: Optional[str] = None
    input_identity_schema_version: Optional[int] = None
    merge_policy: Optional[dict] = None
    requested_centers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Return the public merge acquisition report as JSON-safe values."""
        if (
            self.stable_input_identity is None
            or self.input_identity_schema_version is None
            or self.merge_policy is None
        ):
            raise ValueError("merged-SP3 input identity is incomplete")
        if self.merge_report is None:
            raise ValueError("merged-SP3 result audit is incomplete")
        return {
            "schema_version": _MERGE_REPORT_SCHEMA_VERSION,
            "contributors": [
                contributor.to_dict() for contributor in self.contributors
            ],
            "absent": [center.to_dict() for center in self.absent],
            "requested_centers": list(self.requested_centers),
            "source_count": self.source_count,
            "single_product": self.single_product,
            "merged": self.merged,
            "stable_input_identity": self.stable_input_identity,
            "input_identity_schema_version": self.input_identity_schema_version,
            "merge_policy": self.merge_policy,
            "merge_report": _merge_result_to_dict(self.merge_report),
        }


def _ultra_center(center: str) -> bool:
    return bool(_center_def(center)["issues"])


def _sp3_candidates(
    center: str,
    target: Union[_dt.date, _dt.datetime],
    sample: Optional[str],
) -> list[Product]:
    cdef = _center_def(center)
    if "sp3" not in cdef["products"]:
        raise UnsupportedProduct(f"{center} does not serve sp3")
    date = _as_date(target)
    eff_sample = (
        sample if sample is not None else default_sample_for_date(center, "sp3", date)
    )

    if _ultra_center(center) and isinstance(target, _dt.datetime):
        candidates = _ultra_issue_candidates(center, _as_naive_datetime(target))
        return [
            product
            for date, issue in candidates
            for product in _sp3_products_for_issue(center, date, issue, sample)
        ]
    if _ultra_center(center):
        return _sp3_products_for_issue(center, date, "0000", sample)
    return [Product(center, "sp3", date, eff_sample)]


def _sp3_products_for_issue(
    center: str,
    date: _dt.date,
    issue: str,
    requested_sample: Optional[str],
) -> list[Product]:
    if requested_sample is not None:
        return [
            Product(
                center,
                "sp3",
                date,
                requested_sample,
                issue,
                pattern="requested_sample",
            )
        ]
    try:
        locations = _core_data_ultra_sp3_locations(
            center, date.year, date.month, date.day, issue
        )
    except ValueError as exc:
        raise _catalog_error(exc) from None
    return [
        Product(
            center=center,
            content="sp3",
            date=date,
            sample=candidate_sample,
            issue=issue,
            span=span,
            pattern=pattern,
            filename=filename,
            url=url,
            compression=compression,
        )
        for pattern, span, candidate_sample, filename, url, compression in locations
    ]


def _next_sp3(
    walk: "_CandidateWalk", center: str, candidates: Sequence[Product]
) -> Optional[tuple]:
    """Ask for further candidates of a center until one is there.

    Returns ``("ok", contributor, sp3)``, or None if no candidate gives a
    product or the walk has ended. The contributor has every failed attempt of
    the walk so far.
    """
    for prod in candidates:
        delivered = walk.load(prod, sidereon.load_sp3)
        if delivered is not None:
            acquired, sp3 = delivered
            facts = AcquisitionFacts._from_provenance(acquired.provenance)
            contributor = Contributor(
                center,
                prod.canonical_filename(),
                prod.date,
                prod.issue,
                prod.pattern or "canonical",
                ArtifactIdentity._from_provenance(acquired.provenance),
                replace(facts, attempts=walk.attempts),
            )
            return ("ok", contributor, sp3)
        if walk.stopped:
            break
    return None


def _absent_center(center: str, walk: "_CandidateWalk") -> AbsentCenter:
    """The record of a center without a product, from the attempt that says why."""
    prod, attempt, _ = walk.result()
    filename: Optional[str] = None
    try:
        filename = prod.canonical_filename()
    except UnsupportedProduct:
        pass
    return AbsentCenter(
        center,
        filename,
        attempt.error_type,
        None if filename is None else prod.pattern or "canonical",
        attempt.url or _attempted_url(prod, attempt.source),
        None if attempt.error_type == "offline_cache_miss" else attempt.status,
        attempt.detail,
        attempt.source if _core_center_absence_is_failure(attempt.error_type) else None,
        walk.attempts,
    )


def _fetch_center_sp3(
    center: str,
    target: Union[_dt.date, _dt.datetime],
    sample: Optional[str],
    fetch_kwargs: dict,
    record_failure: bool = False,
    login_session: Optional["_LoginSession"] = None,
):
    """Fetch the first available candidate of one center.

    Returns ``("ok", contributor, sp3)`` or ``("absent", record)``. A failure
    raises, or with ``record_failure`` is the record of this center.
    """
    walk = _center_walk(fetch_kwargs, login_session)
    # Unsupported center/product combinations are caller configuration errors,
    # not publication absence, and must fail before any acquisition attempt.
    try:
        candidates = _sp3_candidates(center, target, sample)
    except UnsupportedProduct as error:
        if not _catalog_era_unavailable(error, center, target):
            raise
        return ("absent", AbsentCenter(center, None, "catalog_unavailable"))
    result = _next_sp3(walk, center, candidates)
    if result is not None:
        return result
    if not candidates:
        return ("absent", AbsentCenter(center, None, "no_candidate"))
    if walk.failed and not record_failure:
        raise walk.result()[2]
    return ("absent", _absent_center(center, walk))


def _catalog_era_unavailable(
    error: UnsupportedProduct, center: str, target: Union[_dt.date, _dt.datetime]
) -> bool:
    """Whether the catalog has no naming convention of the center for the date."""
    date = _as_date(target).isoformat()
    return str(error) == (f"{center}/sp3 has no cataloged naming convention for {date}")


def _center_walk(
    fetch_kwargs: dict, login_session: Optional["_LoginSession"]
) -> "_CandidateWalk":
    from sidereon import distribution

    options = dict(fetch_kwargs)
    return distribution._CandidateWalk(
        options.pop("distributors", None), options, login_session
    )


def _attempted_url(product: Product, source: "DistributionSource") -> Optional[str]:
    """The catalog address of a product at a source, None if it has none there."""
    from sidereon import distribution

    try:
        if source is distribution.DistributionSource.NASA_CDDIS:
            return distribution.cddis_url(distribution.identity(product))
        return product.archive_url()
    except (UnsupportedProduct, distribution.UnsupportedDistribution):
        return None


def _fetch_common_issue(
    target: _dt.datetime,
    centers: Sequence[str],
    sample: Optional[str],
    at_least: Optional[int],
    fetch_kwargs: dict,
    record_failure: bool,
    login_session: Optional["_LoginSession"],
) -> dict[str, tuple]:
    """Fetch the newest issue that enough centers have.

    Returns one result per center with separate issues. The engine's plan
    decides which center is asked for which issue.
    """
    when = _as_naive_datetime(target)
    try:
        plan = _CoreCommonIssuePlan(
            list(centers),
            (when.year, when.month, when.day, when.hour, when.minute, when.second),
            at_least,
        )
    except ValueError as exc:
        raise UnsupportedProduct(str(exc)) from None
    results: dict[tuple[str, _dt.date, str], tuple] = {}
    # One walk for the whole search of a center, so that a source that failed is
    # not asked for the other issues.
    walks: dict[str, "_CandidateWalk"] = {}
    failures: list[str] = []
    newest_absent: dict[str, AbsentCenter] = {}

    def absent(center: str, record: Optional[AbsentCenter]) -> AbsentCenter:
        # A failure says more about a center than the issues it does not have.
        if center in failures:
            return _absent_center(center, walks[center])
        record = record or AbsentCenter(center, None, "no_candidate")
        # The attempts at the issues asked for later belong to the center too.
        return replace(
            record, attempts=walks[center].attempts if center in walks else ()
        )

    while True:
        kind, issue_fields, step_centers = plan.step()
        if kind == "exhausted":
            if failures and not record_failure:
                raise walks[failures[0]].result()[2]
            raise NoCommonIssue(
                [
                    absent(center, newest_absent.get(center))
                    for center in centers
                    if _ultra_center(center)
                ]
            )
        (fields, issue) = issue_fields
        date = _dt.date(*fields)
        if kind == "selected":
            selected = {}
            for center in centers:
                if not _ultra_center(center):
                    continue
                result = results.get((center, date, issue))
                if result is None or result[0] != "ok":
                    result = (
                        "absent",
                        absent(center, None if result is None else result[1]),
                    )
                selected[center] = result
            return selected
        (center,) = step_centers
        walk = walks.setdefault(center, _center_walk(fetch_kwargs, login_session))
        products = _sp3_products_for_issue(center, date, issue, sample)
        result = _next_sp3(walk, center, products)
        if walk.failed and center not in failures:
            failures.append(center)
        if result is None:
            if walk.stopped and not record_failure:
                raise walk.result()[2]
            record = _absent_center(center, walk)
            newest_absent.setdefault(center, record)
            result = ("absent", record)
            plan.record("failed" if walk.stopped else "absent")
        else:
            plan.record("available")
        results[center, date, issue] = result


def sp3_merge_input_identity(
    contributors: Sequence[ArtifactIdentity],
    merge_options: Optional["sidereon.Sp3MergeOptions"] = None,
) -> Sp3MergeInputIdentity:
    """Return the complete canonical identity for exact inputs and policy.

    Contributor and mapping insertion order do not affect mean or median merge
    identities. Contributor order is semantic source priority for precedence
    merges and therefore does affect their identity. Observational acquisition
    facts are not accepted and cannot perturb the identity. The shared Rust core
    validates every complete artifact record and fails closed on malformed or
    inconsistent provenance.
    """
    artifacts = list(contributors)
    if not all(isinstance(item, ArtifactIdentity) for item in artifacts):
        raise TypeError("contributors must contain ArtifactIdentity values")
    encoded = [
        _json.dumps(
            item.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        for item in artifacts
    ]
    schema_version, stable_id, canonical_indices, precedence_indices = (
        _core_sp3_merge_input_identity(encoded, merge_options)
    )
    return Sp3MergeInputIdentity(
        schema_version=schema_version,
        stable_id=stable_id,
        canonical_contributors=tuple(artifacts[index] for index in canonical_indices),
        precedence_contributors=(
            None
            if precedence_indices is None
            else tuple(artifacts[index] for index in precedence_indices)
        ),
    )


def _merge_options_from_policy(value: Mapping[str, object]):
    expected_fields = {
        "schema_version",
        "position_tolerance_m",
        "clock_tolerance_s",
        "min_agree",
        "clock_min_common",
        "combine",
        "precedence_scope",
        "outlier_reject",
        "target_epoch_interval_s",
        "systems",
        "asserted_frame_label_sets",
        "helmert",
        "precedence_artifact_sha256",
    }
    if not isinstance(value, Mapping):
        raise ValueError("merged-SP3 policy must be a mapping")
    policy_schema = value.get("schema_version")
    if type(policy_schema) is not int or policy_schema not in (1, 2):
        raise ValueError("unsupported merged-SP3 policy schema version")
    if policy_schema == 2:
        expected_fields = expected_fields | {"verify_continuity", "provenance"}
    fields = _exact_fields(value, expected_fields, "merged-SP3 policy")
    position_tolerance_m = _exact_float(
        fields["position_tolerance_m"],
        "merged-SP3 position tolerance",
        nonnegative=True,
    )
    clock_tolerance_s = _exact_float(
        fields["clock_tolerance_s"],
        "merged-SP3 clock tolerance",
        nonnegative=True,
    )
    min_agree = _exact_int(fields["min_agree"], "merged-SP3 min_agree", minimum=1)
    clock_min_common = _exact_int(
        fields["clock_min_common"],
        "merged-SP3 clock_min_common",
        minimum=1,
    )
    combine = _exact_str(fields["combine"], "merged-SP3 combine")
    if combine not in {"mean", "median", "precedence"}:
        raise ValueError("invalid merged-SP3 combine")
    precedence_scope = _exact_str(
        fields["precedence_scope"], "merged-SP3 precedence_scope"
    )
    if precedence_scope not in {"cell", "satellite_arc"}:
        raise ValueError("invalid merged-SP3 precedence_scope")
    outlier_value = fields["outlier_reject"]
    outlier = None
    if outlier_value is not None:
        outlier_fields = _exact_fields(
            outlier_value,
            {"position_tolerance_m", "clock_tolerance_s"},
            "merged-SP3 outlier policy",
        )
        outlier = sidereon.Sp3OutlierRejectOptions(
            _exact_float(
                outlier_fields["position_tolerance_m"],
                "merged-SP3 outlier position tolerance",
                nonnegative=True,
            ),
            _exact_float(
                outlier_fields["clock_tolerance_s"],
                "merged-SP3 outlier clock tolerance",
                nonnegative=True,
            ),
        )
    target_interval = fields["target_epoch_interval_s"]
    if target_interval is not None:
        target_interval = _exact_float(
            target_interval, "merged-SP3 target epoch interval"
        )
        tick_count = target_interval * 100_000_000.0
        if (
            target_interval <= 0.0
            or target_interval >= 100_000.0
            or tick_count != round(tick_count)
        ):
            raise ValueError("invalid merged-SP3 target epoch interval")
    systems = fields["systems"]
    if systems is not None:
        if type(systems) is not list or not systems:
            raise ValueError("invalid merged-SP3 systems policy")
        if any(
            type(system) is not str or system not in {"G", "R", "E", "C", "J", "I", "S"}
            for system in systems
        ):
            raise ValueError("invalid merged-SP3 systems policy")
        if systems != sorted(set(systems)):
            raise ValueError("merged-SP3 systems policy is not canonical")
    frame_sets = fields["asserted_frame_label_sets"]
    if type(frame_sets) is not list:
        raise ValueError("invalid merged-SP3 frame policy")
    normalized_frame_sets = []
    for labels in frame_sets:
        if type(labels) is not list or len(labels) < 2:
            raise ValueError("invalid merged-SP3 frame policy")
        if any(
            type(label) is not str or not label or label != label.strip()
            for label in labels
        ):
            raise ValueError("invalid merged-SP3 frame policy")
        canonical_labels = sorted(set(labels))
        if len(canonical_labels) < 2 or labels != canonical_labels:
            raise ValueError("merged-SP3 frame policy is not canonical")
        normalized_frame_sets.append(canonical_labels)
    if frame_sets != sorted(normalized_frame_sets):
        raise ValueError("merged-SP3 frame policy is not canonical")
    helmert = fields["helmert"]
    if type(helmert) is not bool:
        raise ValueError("invalid merged-SP3 Helmert policy")
    precedence = fields["precedence_artifact_sha256"]
    if type(precedence) is not list or any(
        type(digest) is not str for digest in precedence
    ):
        raise ValueError("invalid merged-SP3 precedence contributor policy")
    verify_continuity = None
    provenance = None
    if policy_schema == 2:
        verify_continuity = _continuity_options_from_policy(fields["verify_continuity"])
        provenance = fields["provenance"]
        if provenance is not None and provenance not in {"summary", "full"}:
            raise ValueError("invalid merged-SP3 provenance policy")
    return sidereon.Sp3MergeOptions(
        position_tolerance_m=position_tolerance_m,
        clock_tolerance_s=clock_tolerance_s,
        min_agree=min_agree,
        clock_min_common=clock_min_common,
        combine=combine,
        precedence_scope=precedence_scope,
        outlier_reject=outlier,
        target_epoch_interval_s=target_interval,
        systems=systems,
        asserted_frame_label_sets=frame_sets,
        helmert=helmert,
        provenance=provenance,
        verify_continuity=verify_continuity,
    )


def _continuity_options_from_policy(
    value: object,
) -> Optional["sidereon.Sp3ContinuityOptions"]:
    """The continuity post-condition a persisted policy asked for, validated by
    the core as the merge would take it."""
    if value is None:
        return None
    # `max_speed_m_s` is written only for an explicit speed bound, so a policy
    # with a class bound or no speed gate keeps the three original fields.
    # `orbit_residual_tolerance` is written only when the residual was judged by
    # it; a record without it had a flat tolerance or no residual check.
    expected = {"orbit_class", "residual_tolerance_m", "gap_threshold_factor"}
    if isinstance(value, Mapping) and "orbit_residual_tolerance" in value:
        expected = expected | {"orbit_residual_tolerance"}
    if isinstance(value, Mapping) and "max_speed_m_s" in value:
        expected = expected | {"max_speed_m_s"}
    fields = _exact_fields(
        value,
        expected,
        "merged-SP3 continuity policy",
    )
    orbit_class = fields["orbit_class"]
    if orbit_class is not None and orbit_class not in {
        "meo_gnss",
        "geosynchronous",
        "leo",
    }:
        raise ValueError("invalid merged-SP3 continuity orbit class")
    tolerance = fields["residual_tolerance_m"]
    if tolerance is not None:
        _exact_float(tolerance, "merged-SP3 continuity tolerance", nonnegative=True)
    factor = fields["gap_threshold_factor"]
    # The core's interpolation options take a finite factor greater than 1.
    if factor is not None and not (
        _exact_float(factor, "merged-SP3 continuity gap threshold factor") > 1.0
    ):
        raise ValueError("invalid merged-SP3 continuity gap threshold factor")
    orbit_tolerance = None
    if "orbit_residual_tolerance" in fields:
        orbit_tolerance = _orbit_residual_tolerance_from_policy(
            fields["orbit_residual_tolerance"]
        )
    if "max_speed_m_s" in fields:
        if orbit_class is not None:
            raise ValueError(
                "SP3 merge continuity policy names an orbit class and a speed bound"
            )
        return sidereon.Sp3ContinuityOptions(
            residual_tolerance_m=tolerance,
            orbit_residual_tolerance=orbit_tolerance,
            gap_threshold_factor=factor,
            max_speed_m_s=_exact_float(
                fields["max_speed_m_s"],
                "SP3 merge continuity speed bound",
                nonnegative=True,
            ),
        )
    return sidereon.Sp3ContinuityOptions(
        orbit_class=orbit_class,
        residual_tolerance_m=tolerance,
        orbit_residual_tolerance=orbit_tolerance,
        gap_threshold_factor=factor,
    )


def _orbit_residual_tolerance_from_policy(
    value: object,
) -> "sidereon.Sp3OrbitResidualTolerance":
    description = "orbit residual tolerance of an SP3 merge"
    fields = _exact_fields(
        value,
        {
            "base_m",
            "bound_factor",
            "maximum_m",
            "systems",
            "satellites",
            "built_in_limits",
        },
        description,
    )
    if type(fields["built_in_limits"]) is not bool:
        raise ValueError(f"invalid {description}")

    def limits(entries: object) -> dict:
        if not isinstance(entries, Mapping):
            raise ValueError(f"invalid {description}")
        out = {}
        for name, entry in entries.items():
            stated = _exact_fields(
                entry, {"min_semi_major_axis_m", "max_eccentricity"}, description
            )
            out[_exact_str(name, description)] = sidereon.Sp3OrbitLimits(
                _exact_float(stated["min_semi_major_axis_m"], description),
                _exact_float(stated["max_eccentricity"], description),
            )
        return out

    return sidereon.Sp3OrbitResidualTolerance(
        base_m=_exact_float(fields["base_m"], description),
        bound_factor=_exact_float(fields["bound_factor"], description),
        maximum_m=_exact_float(fields["maximum_m"], description),
        systems=limits(fields["systems"]),
        satellites=limits(fields["satellites"]),
        built_in_limits=fields["built_in_limits"],
    )


# Merged-SP3 report schemas `verify_merge_report` reads. Schema 1 was written
# while every accepted merge cell carried an orbit: its agreement cells always
# hold position metrics, and an epoch with no multi-source position consensus
# holds a 0.0 position spread, with the maximum taken over every cell of the
# epoch. Schema 2 is written since the merge retains clock-only records: such a
# cell has no position metrics, and an epoch spread covers only its
# multi-source position cells and is None where it has none. Schema 3 keeps
# the schema 2 agreement and adds what the merge did not write (dropped input
# epochs, omitted epochs, withheld arc cells, clock omissions) and its
# continuity and provenance records, with the two options that ask for them in
# merge policy schema 2. Schema 4 names the reason of an absent center as the
# failure of an attempt is named and states the detail of a transport or client
# failure. Schema 5 states the source and the attempts of an absent center.
# Schema 6 states the outcome of every attempt, and a rejected attempt ends the
# walk only if no source before it lacked the candidate. Each schema is verified
# by the rules its writer followed.
_MERGE_REPORT_SCHEMA_VERSION = 6
_MERGE_REPORT_SCHEMA_VERSIONS = (1, 2, 3, 4, 5, 6)
# The merge policy schema each report schema carries: policy schema 2 adds
# `verify_continuity` and `provenance`, which change neither the merged product
# nor the stable input identity.
_MERGE_POLICY_SCHEMA_FOR_REPORT = {1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 2}

_MERGE_REPORT_FIELDS = {
    "schema_version",
    "contributors",
    "absent",
    "requested_centers",
    "source_count",
    "single_product",
    "merged",
    "stable_input_identity",
    "input_identity_schema_version",
    "merge_policy",
    "merge_report",
}
_CONTRIBUTOR_FIELDS = {
    "center",
    "filename",
    "date",
    "issue",
    "pattern",
    "artifact_identity",
    "acquisition_facts",
}
# One spelling per acquisition-failure case, shared with the Elixir interface
# and written since report schema 3 as a source failure's `error_type`.
_ACQUISITION_FAILURE_TYPES = frozenset(
    {
        "authentication_required",
        "authentication_failed",
        "authorization_denied",
        "product_not_published",
        "retired_endpoint",
        "redirect_policy_failure",
        "malformed_url",
        "transport_failure",
        "http_client_failure",
        "http_status",
        "invalid_content_type",
        "error_document",
        "content_length_mismatch",
        "download_size_exceeded",
        "checksum_mismatch",
        "decompression_failure",
        "product_validation_failure",
        "cache_read_failure",
        "cache_write_failure",
        "offline_cache_miss",
        "unsupported_distribution",
        # A failure no case above describes; its record keeps the raw type
        # and text in a required non-empty `detail`.
        "unclassified_failure",
    }
)
# Spellings report schemas 1 and 2 hold that schema 3 does not write: the
# Elixir interface's earlier names for the same cases, and the unclassified
# catch-alls either interface could record.
_LEGACY_ACQUISITION_FAILURE_TYPES = frozenset(
    {
        "transport",
        "decompression_failed",
        "product_validation_failed",
        "cache_read_failed",
        "cache_write_failed",
        "acquisition",
        "unknown",
        "acquisition_error",
        "all_distributors_failed",
        "exact_product_set_error",
    }
)
# What the HTTP client of the caller did, the `detail` of an
# `http_client_failure` in schema 4. The Elixir interface writes them.
_HTTP_CLIENT_FAILURES = frozenset(
    {
        "raised",
        "thrown",
        "exited",
        "reported_failure",
        "invalid_response",
        "invalid_option",
    }
)
# Failures whose record states a `detail` in schema 4.
_DETAILED_FAILURES = frozenset(
    {"transport_failure", "http_client_failure", "unclassified_failure"}
)
_UNTRIED_ABSENCE_REASONS = frozenset({"no_candidate", "catalog_unavailable"})
# Why a center is absent, since schema 4: no candidate product at all, no
# cataloged naming convention for the date, or the failure of an attempt under
# its own name. A failure of the reader's own cache ends the fetch and is no
# reason.
_ABSENCE_REASONS = (_ACQUISITION_FAILURE_TYPES | _UNTRIED_ABSENCE_REASONS) - {
    "cache_read_failure",
    "cache_write_failure",
}
# The reasons that have a `detail`; schema 3 wrote the second name.
_DETAILED_ABSENCE_REASONS = _DETAILED_FAILURES | {"unclassified"}
# The reasons of schema 3.
_ABSENCE_REASONS_V3 = frozenset(
    {
        "no_candidate",
        "catalog_unavailable",
        "offline_cache_miss",
        "product_not_published",
        "checksum_mismatch",
        "http_status",
        # A candidate failure no case above describes, with its raw text in a
        # required non-empty `detail`.
        "unclassified",
    }
)
# The schema 1 and 2 absence spellings: `offline_miss`, `candidate_not_found`
# and `checksum`, and the parametrized `http_status:<status>` and
# `product_not_published:<status>`.
_LEGACY_ABSENCE_REASONS = frozenset({"offline_miss", "candidate_not_found", "checksum"})
_LEGACY_PARAMETRIZED_ABSENCE_REASONS = ("http_status:", "product_not_published:")

_ABSENT_CENTER_FIELDS = {
    "center",
    "filename",
    "reason",
    "pattern",
    "url",
    "http_status",
}
_MERGE_RESULT_FIELDS = {
    "frame_reconciliations",
    "quarantined",
    "single_source",
    "position_outliers",
    "clock_outliers",
    "agreement",
}
_MERGE_AUDIT_FIELDS = {
    "dropped_input_epochs",
    "omitted_epochs",
    "arc_withheld",
    "clock_omissions",
    "continuity",
    "provenance",
}
_MERGE_FLAG_FIELDS = {"satellite", "jd_whole", "jd_fraction", "sources"}
_AGREEMENT_FIELDS = {
    "position_rms_m",
    "position_max_m",
    "clock_rms_s",
    "clock_max_s",
    "cells",
    "epochs",
}
_AGREEMENT_CELL_FIELDS = {
    "satellite",
    "jd_whole",
    "jd_fraction",
    "position_members",
    "position_rms_m",
    "position_max_m",
    "clock_members",
    "clock_rms_s",
    "clock_max_s",
}
_AGREEMENT_EPOCH_FIELDS = {
    "jd_whole",
    "jd_fraction",
    "satellites",
    "position_rms_m",
    "position_max_m",
    "clock_rms_s",
    "clock_max_s",
}
_FRAME_RECONCILIATION_FIELDS = {
    "source_index",
    "source_label",
    "target_label",
    "method",
    "asserted_label_set",
    "source_frame",
    "target_frame",
    "catalog_source_frame",
    "catalog_target_frame",
    "catalog_inverse",
    "reference_epoch_year",
    "parameters",
    "rates",
    "provenance",
    "epoch_year_span",
    "records_affected",
    "identity",
}
_HELMERT_PARAMETER_FIELDS = {"translation_mm", "scale_ppb", "rotation_mas"}
_HELMERT_RATE_FIELDS = {
    "translation_mm_per_year",
    "scale_ppb_per_year",
    "rotation_mas_per_year",
}
_SYSTEM_ORDER = {"G": 0, "R": 1, "E": 2, "C": 3, "J": 4, "I": 5, "S": 6}
# The core satellite identifier takes the shared SP3-d token range, a system
# letter plus 01..99, for every constellation; a merge cell names a satellite
# the core can hold, so the report is checked against the same range.
_SATELLITE_PRN_RANGES = {system: (1, 99) for system in _SYSTEM_ORDER}
_TERRESTRIAL_FRAMES = {"ITRF2020", "ITRF2014", "ITRF2008"}


def _contributor_matches_catalog(
    contributor: Mapping[str, object], artifact: ArtifactIdentity
) -> bool:
    from sidereon import distribution

    requested = artifact.requested_identity
    center = _exact_str(contributor["center"], "contributor center")
    filename = _exact_str(contributor["filename"], "contributor filename")
    date = _exact_date(contributor["date"], "contributor date")
    issue = contributor["issue"]
    if issue is not None:
        issue = _exact_str(issue, "contributor issue")
    pattern = _exact_str(contributor["pattern"], "contributor pattern")
    if (
        center != requested.analysis_center
        or date != requested.date
        or ("0000" if issue is None else issue) != requested.issue
    ):
        return False

    if pattern in {"canonical", "requested_sample"}:
        if pattern == "canonical" and _ultra_center(center):
            return False
        if pattern == "requested_sample" and not _ultra_center(center):
            return False
        product = Product(
            center,
            "sp3",
            date,
            requested.sample,
            issue=issue,
            pattern=None if pattern == "canonical" else pattern,
        )
        return (
            filename == product.canonical_filename()
            and distribution._catalog_product_identity(product) == requested
        )

    if issue is None:
        return False
    return any(
        candidate.pattern == pattern
        and candidate.canonical_filename() == filename
        and distribution._catalog_product_identity(candidate) == requested
        for candidate in _sp3_products_for_issue(center, date, issue, None)
    )


def _validate_failure_type(attempt: "SourceFailure", schema: int) -> None:
    """A source failure's `error_type` is a canonical spelling in schema 3,
    where an HTTP status failure also carries its status; schemas 1 and 2
    also hold the legacy spellings. Schema 4 requires the detail of a transport
    or client failure, the earlier ones do not have it."""
    error_type = attempt.error_type
    if error_type in ("transport_failure", "http_client_failure") and (
        (attempt.detail is None) == (schema >= 4)
    ):
        raise ValueError("source failure detail disagrees with the report schema")
    if schema >= 3:
        if error_type not in _ACQUISITION_FAILURE_TYPES:
            raise ValueError("source failure type is not a canonical spelling")
        if error_type == "http_status" and attempt.status is None:
            raise ValueError("HTTP status failure carries no status")
    elif error_type == "unclassified_failure" or (
        error_type not in _ACQUISITION_FAILURE_TYPES
        and error_type not in _LEGACY_ACQUISITION_FAILURE_TYPES
    ):
        # Schemas 1 and 2 predate the unclassified case and its detail.
        raise ValueError("source failure type is unknown")


def _legacy_absence_reason(reason: str) -> bool:
    """Whether a schema 1 or 2 record may state this absence reason. Those
    schemas predate the unclassified reason and its detail; their
    parametrized spellings name an HTTP status (100-599)."""
    if reason == "unclassified":
        return False
    if reason in _ABSENCE_REASONS_V3 or reason in _LEGACY_ABSENCE_REASONS:
        return True
    for prefix in _LEGACY_PARAMETRIZED_ABSENCE_REASONS:
        if reason.startswith(prefix):
            status = reason[len(prefix) :]
            return (
                status.isascii()
                and status.isdigit()
                and str(int(status)) == status
                and 100 <= int(status) <= 599
            )
    return False


def _validate_absent_address(center: str, filename: str, url: str) -> None:
    """Check the address of an absent center's candidate against its archive.

    As for a contributor, a center with an FTP archive states the catalog
    address of the named product, and no other center states an FTP address.
    """
    if not _ftp_center(center):
        if _is_ftp_url(url):
            raise ValueError("absent center URL is not of the center's archive")
        return
    if not _is_catalog_sp3_address(center, filename, url):
        raise ValueError("absent center URL is not the catalog address of the product")


def _validate_absent_attempts(
    center: str,
    url: Optional[str],
    reason: str,
    status: Optional[int],
    detail: Optional[str],
    source_value: object,
    attempts_value: object,
    schema: int,
) -> None:
    """Check the source and the attempts of an absent center (since schema 5).

    The attempts follow a contributor's rules. The reason follows from them as
    :func:`fetch_merged_sp3` describes the walk, as far as they tell: they do
    not name the candidate, and the report does not name the listed sources.
    """
    from sidereon import distribution

    source = None
    if source_value is not None:
        source = distribution.DistributionSource(
            _exact_str(source_value, "absent center source")
        )
    if (source is not None) != _core_center_absence_is_failure(reason):
        raise ValueError("absent center source disagrees with its reason")
    attempts = _report_source_failures(attempts_value, schema)
    _validate_attempt_addresses(center, attempts)

    outcomes = [distribution._failure_outcome(attempt) for attempt in attempts]
    left = set()
    for attempt, outcome in zip(attempts, outcomes):
        if attempt.source in left:
            raise ValueError("a source was asked again after its failure")
        if outcome in ("unavailable", "login_failed"):
            left.add(attempt.source)
    # A failure of the cache ends the fetch, which then has no report.
    if "cache_failed" in outcomes:
        raise ValueError("an absent center has a failure of the cache")
    ended = _walk_end(attempts, outcomes, schema)
    if ended is not None and ended != len(attempts) - 1:
        raise ValueError("an attempt follows the failure that ends the walk")

    if reason in _UNTRIED_ABSENCE_REASONS:
        # With separate issues the center may have been asked for others.
        if attempts and not (reason == "no_candidate" and _ultra_center(center)):
            raise ValueError("absent center without a candidate has attempts")
        if "rejected" in outcomes:
            raise ValueError("absent center does not state its failure")
        return
    stated = _deciding_attempt(attempts, outcomes) if ended is None else attempts[ended]
    # A source that does not carry the product has no address for it.
    not_carried = reason == "unsupported_distribution"
    if (
        stated is None
        or stated.error_type != reason
        or (source is not None and stated.source is not source)
        or (stated.url != url and (stated.url is not None or not_carried))
        or stated.detail != detail
        # The absence of an offline cache miss has no status.
        or (stated.status != status and reason != "offline_cache_miss")
    ):
        raise ValueError("absent center reason does not follow from its attempts")
    # The address is that of the source which the attempt names.
    _validate_attempt_addresses(center, [replace(stated, url=url)])


def _walk_end(
    attempts: Sequence["SourceFailure"], outcomes: Sequence[str], schema: int
) -> Optional[int]:
    """The first rejected attempt that ends its walk at once.

    Up to schema 5 every one does. Since schema 6 the walk goes on if the first
    source, or its cache without network access, lacks the candidate. Then the
    attempt there is the one before: there are two sources, and every candidate
    is asked for at the first one first.
    """
    for index, outcome in enumerate(outcomes):
        if outcome != "rejected":
            continue
        lacked = (
            index > 0
            and outcomes[index - 1] in ("not_published", "offline_miss")
            and attempts[index - 1].source is attempts[0].source
            and attempts[index].source is not attempts[0].source
        )
        if schema < 6 or not lacked:
            return index
    return None


def _deciding_attempt(
    attempts: Sequence["SourceFailure"], outcomes: Sequence[str]
) -> Optional["SourceFailure"]:
    """The attempt that says why a walk to its last candidate has no product.

    It is the first failure. Without one every candidate was asked for at the
    first source first, so the last attempt there begins the last candidate.
    """
    if not attempts:
        return None
    begins = max(
        index
        for index, attempt in enumerate(attempts)
        if attempt.source is attempts[0].source
    )
    for start, names in (
        (0, ("retired", "unavailable", "rejected", "login_failed")),
        (begins, ("not_published",)),
        (begins, ("offline_miss",)),
    ):
        for attempt, outcome in zip(attempts[start:], outcomes[start:]):
            if outcome in names:
                return attempt
    return attempts[begins]


def _validate_absent_center(value: object, schema: int) -> str:
    stated = value.get("reason") if isinstance(value, Mapping) else None
    detailed = (
        type(stated) is str and stated in _DETAILED_FAILURES
        if schema >= 4
        else stated == "unclassified"
    )
    fields = _exact_fields(
        value,
        _ABSENT_CENTER_FIELDS
        | ({"detail"} if detailed else set())
        | ({"source", "attempts"} if schema >= 5 else set()),
        "absent center",
    )
    center = _exact_str(fields["center"], "absent center code")
    _center_def(center)
    filename = _optional_exact_str(fields["filename"], "absent center filename")
    pattern = _optional_exact_str(fields["pattern"], "absent center pattern")
    url = _exact_public_url(fields["url"], "absent center URL")
    reason = _exact_str(fields["reason"], "absent center reason")
    status = _exact_http_status(fields["http_status"], "absent center HTTP status")
    detail = None
    if detailed:
        detail = _exact_failure_detail(reason, fields["detail"], "absent center")
    # Since schema 5 a source that does not carry the product has no address for
    # it, and the catalog may have no filename either.
    not_carried = schema >= 5 and reason == "unsupported_distribution"
    if schema >= 3:
        if reason not in (_ABSENCE_REASONS if schema >= 4 else _ABSENCE_REASONS_V3):
            raise ValueError("absent center reason is not a canonical spelling")
        # With no candidate tried there is no candidate to name; a failed
        # candidate is named, an HTTP status failure carries its status, and
        # an offline cache miss has none.
        untried = reason in _UNTRIED_ABSENCE_REASONS
        if (
            (untried and (filename is not None or status is not None))
            or (not untried and filename is None and not not_carried)
            or (reason == "http_status" and status is None)
            or (reason == "offline_cache_miss" and status is not None)
        ):
            raise ValueError("absent center reason disagrees with its candidate")
    elif not _legacy_absence_reason(reason):
        raise ValueError("absent center reason is unknown")
    if ((filename is None) != (url is None) and not (not_carried and url is None)) or (
        (filename is None) != (pattern is None)
        if schema >= 5
        else filename is None and pattern is not None
    ):
        raise ValueError("absent center candidate metadata is incomplete")
    if filename is not None and ("/" in filename or "\\" in filename):
        raise ValueError("absent center filename must not be a path")
    if filename is not None and url is not None:
        _validate_absent_address(center, filename, url)
    if schema >= 5:
        _validate_absent_attempts(
            center,
            url,
            reason,
            status,
            detail,
            fields["source"],
            fields["attempts"],
            schema,
        )
    return center


def _optional_nonnegative_float(value: object, description: str) -> Optional[float]:
    if value is None:
        return None
    return _exact_float(value, description, nonnegative=True)


def _satellite_key(value: object) -> tuple[int, int]:
    satellite = _exact_str(value, "SP3 merge satellite")
    if (
        len(satellite) != 3
        or satellite[0] not in _SATELLITE_PRN_RANGES
        or not satellite[1:].isdigit()
    ):
        raise ValueError("invalid SP3 merge satellite")
    prn = int(satellite[1:])
    minimum, maximum = _SATELLITE_PRN_RANGES[satellite[0]]
    if not minimum <= prn <= maximum:
        raise ValueError("invalid SP3 merge satellite")
    return (_SYSTEM_ORDER[satellite[0]], prn)


def _epoch_key(value: Mapping[str, object]) -> tuple[float, float]:
    return (value["jd_whole"], value["jd_fraction"])


def _cell_key(value: Mapping[str, object]) -> tuple[float, float, int, int]:
    system, prn = _satellite_key(value["satellite"])
    return (value["jd_whole"], value["jd_fraction"], system, prn)


def _strictly_ascending(values: Sequence[object]) -> bool:
    return all(first < second for first, second in zip(values, values[1:]))


def _positive_leap_second_day(jd_whole: float) -> bool:
    """Whether the UTC day starting at ``jd_whole`` ends with a positive leap
    second."""
    try:
        before = sidereon.timescale_offset_at(
            sidereon.TimeScale.UTC, sidereon.TimeScale.TAI, jd_whole
        )
        after = sidereon.timescale_offset_at(
            sidereon.TimeScale.UTC, sidereon.TimeScale.TAI, jd_whole + 1.0
        )
    except (TypeError, ValueError):
        return False
    return after - before == 1.0


def _validate_epoch(fields: Mapping[str, object], description: str) -> None:
    """A canonical split Julian date: a half-integer day and a fraction in
    [0, 1], with the leap-second spellings the core writes for a UTC
    ``23:59:60.x`` label. A fraction of exactly 1.0 is the end of a day that
    ends with a positive leap second (the 2.x spelling); a fraction in
    [-1/86400, 0) is the core's spelling since 3.0.0, on the next day's
    boundary with the negative fraction ``(x - 1) / 86400``, after such a day.
    """
    jd_whole = _exact_float(fields["jd_whole"], f"{description} jd_whole")
    fraction = _exact_float(fields["jd_fraction"], f"{description} jd_fraction")
    if (
        not 1_721_059.5 <= jd_whole <= 5_373_483.5
        or jd_whole - _math.floor(jd_whole) != 0.5
    ):
        raise ValueError(f"{description} jd_whole is not canonical")
    if fraction < 0.0:
        if not (
            fraction >= -1.0 / 86_400.0 and _positive_leap_second_day(jd_whole - 1.0)
        ):
            raise ValueError(f"{description} jd_fraction is not canonical")
    elif fraction > 1.0 or (
        fraction == 1.0 and not _positive_leap_second_day(jd_whole)
    ):
        raise ValueError(f"{description} jd_fraction is not canonical")


def _validate_source_indices(
    value: object, source_count: int, description: str
) -> list[int]:
    if type(value) is not list or not value:
        raise ValueError(f"{description} must be a non-empty list")
    for source in value:
        _exact_int(source, description)
        if source >= source_count:
            raise ValueError(f"{description} contains an unknown source")
    if not _strictly_ascending(value):
        raise ValueError(f"{description} is not strictly ascending")
    return value


def _validate_flags(
    value: object, source_count: int, description: str
) -> list[Mapping[str, object]]:
    if type(value) is not list:
        raise ValueError(f"{description} must be a list")
    flags = []
    for index, item in enumerate(value):
        fields = _exact_fields(item, _MERGE_FLAG_FIELDS, f"{description} flag")
        _satellite_key(fields["satellite"])
        _validate_epoch(fields, f"{description} flag {index}")
        _validate_source_indices(
            fields["sources"], source_count, f"{description} flag sources"
        )
        flags.append(fields)
    if not _strictly_ascending([_cell_key(flag) for flag in flags]):
        raise ValueError(f"{description} flags are not ordered and unique")
    return flags


def _validate_metric_pair(
    rms_value: object, max_value: object, description: str
) -> tuple[float, float]:
    rms = _exact_float(rms_value, f"{description} RMS", nonnegative=True)
    maximum = _exact_float(max_value, f"{description} maximum", nonnegative=True)
    return rms, maximum


def _validate_optional_metric_pair(
    rms_value: object, max_value: object, description: str
) -> tuple[Optional[float], Optional[float]]:
    if rms_value is None and max_value is None:
        return None, None
    if rms_value is None or max_value is None:
        raise ValueError(f"{description} metrics must both be present or absent")
    return _validate_metric_pair(rms_value, max_value, description)


def _validate_member_metric_bound(
    rms: Optional[float],
    maximum: Optional[float],
    members: int,
    description: str,
    *,
    upper_terms: Optional[int] = None,
) -> None:
    if rms is None and maximum is None and members == 0:
        return
    if (
        rms is None
        or maximum is None
        or members <= 0
        or (upper_terms is not None and not 0 <= upper_terms <= members)
    ):
        raise ValueError(f"invalid {description}")
    terms = members if upper_terms is None else upper_terms
    square = maximum * maximum
    upper_sum = 0.0
    for _ in range(terms):
        upper_sum += square
    lower_rms = _math.sqrt(square / members)
    upper_rms = _math.sqrt(upper_sum / members)
    if (
        not _math.isfinite(lower_rms)
        or not _math.isfinite(upper_rms)
        or rms < lower_rms
        or rms > upper_rms
    ):
        raise ValueError(f"invalid {description}")


def _validate_agreement_cells(
    value: object, source_count: int, schema: int
) -> list[Mapping[str, object]]:
    if type(value) is not list:
        raise ValueError("SP3 agreement cells must be a list")
    cells = []
    for index, item in enumerate(value):
        fields = _exact_fields(item, _AGREEMENT_CELL_FIELDS, "SP3 agreement cell")
        _satellite_key(fields["satellite"])
        _validate_epoch(fields, f"SP3 agreement cell {index}")
        # Schema 2 carries clock-only cells: no position members and no
        # position metrics, which the member bound below requires together.
        position_members = _exact_int(
            fields["position_members"],
            "SP3 position member count",
            minimum=1 if schema == 1 else 0,
        )
        clock_members = _exact_int(fields["clock_members"], "SP3 clock member count")
        if position_members > source_count or clock_members > source_count:
            raise ValueError("SP3 agreement member count exceeds source count")
        if position_members == 0 and clock_members == 0:
            raise ValueError("SP3 agreement cell carries neither orbit nor clock")
        validate_position_pair = (
            _validate_metric_pair if schema == 1 else _validate_optional_metric_pair
        )
        position_rms, position_max = validate_position_pair(
            fields["position_rms_m"],
            fields["position_max_m"],
            "SP3 position agreement",
        )
        clock_rms, clock_max = _validate_optional_metric_pair(
            fields["clock_rms_s"],
            fields["clock_max_s"],
            "SP3 clock agreement",
        )
        _validate_member_metric_bound(
            position_rms,
            position_max,
            position_members,
            "SP3 position dispersion",
        )
        _validate_member_metric_bound(
            clock_rms,
            clock_max,
            clock_members,
            "SP3 clock dispersion",
        )
        if clock_members == 0 and (clock_rms is not None or clock_max is not None):
            raise ValueError("clockless SP3 agreement cell has clock metrics")
        if clock_members > 0 and (clock_rms is None or clock_max is None):
            raise ValueError("clocked SP3 agreement cell lacks clock metrics")
        if position_members == 1 and (position_rms != 0.0 or position_max != 0.0):
            raise ValueError("single-source SP3 position dispersion is nonzero")
        if clock_members == 1 and (clock_rms != 0.0 or clock_max != 0.0):
            raise ValueError("single-source SP3 clock dispersion is nonzero")
        cells.append(fields)
    if not _strictly_ascending([_cell_key(cell) for cell in cells]):
        raise ValueError("SP3 agreement cells are not ordered and unique")
    return cells


def _validate_agreement_epochs(
    value: object, schema: int
) -> list[Mapping[str, object]]:
    if type(value) is not list:
        raise ValueError("SP3 agreement epochs must be a list")
    epochs = []
    for index, item in enumerate(value):
        fields = _exact_fields(item, _AGREEMENT_EPOCH_FIELDS, "SP3 agreement epoch")
        _validate_epoch(fields, f"SP3 agreement epoch {index}")
        _exact_int(fields["satellites"], "SP3 agreement epoch satellite count")
        validate_position_pair = (
            _validate_metric_pair if schema == 1 else _validate_optional_metric_pair
        )
        validate_position_pair(
            fields["position_rms_m"],
            fields["position_max_m"],
            "SP3 epoch position agreement",
        )
        _validate_optional_metric_pair(
            fields["clock_rms_s"],
            fields["clock_max_s"],
            "SP3 epoch clock agreement",
        )
        epochs.append(fields)
    if not _strictly_ascending([_epoch_key(epoch) for epoch in epochs]):
        raise ValueError("SP3 agreement epochs are not ordered and unique")
    return epochs


def _pooled_rms(metrics: Iterable[tuple[float, int]]) -> Optional[float]:
    sum_squares = 0.0
    members = 0
    for rms, count in metrics:
        # Keep the same simple ordered accumulation used by the Rust core.
        sum_squares += rms * rms * count
        if not _math.isfinite(sum_squares):
            raise ValueError("SP3 agreement arithmetic is not finite")
        members += count
    if members == 0:
        return None
    result = _math.sqrt(sum_squares / members)
    if not _math.isfinite(result):
        raise ValueError("SP3 agreement arithmetic is not finite")
    return result


def _agreement_aggregate(cells: Sequence[Mapping[str, object]]) -> dict:
    position_max = None
    clock_max = None
    for cell in cells:
        # A clock-only cell has no position spread to fold in.
        value = cell["position_max_m"]
        if value is not None:
            position_max = value if position_max is None else max(position_max, value)
        if cell["clock_members"] > 0:
            value = cell["clock_max_s"]
            clock_max = value if clock_max is None else max(clock_max, value)
    return {
        "position_rms_m": _pooled_rms(
            (cell["position_rms_m"], cell["position_members"])
            for cell in cells
            if cell["position_members"] >= 2
        ),
        "position_max_m": position_max,
        "clock_rms_s": _pooled_rms(
            (cell["clock_rms_s"], cell["clock_members"])
            for cell in cells
            if cell["clock_members"] >= 2
        ),
        "clock_max_s": clock_max,
    }


def _agreement_epoch_aggregates(
    cells: Sequence[Mapping[str, object]], schema: int
) -> list[dict]:
    groups: list[list[Mapping[str, object]]] = []
    for cell in cells:
        if not groups or _epoch_key(groups[-1][0]) != _epoch_key(cell):
            groups.append([])
        groups[-1].append(cell)
    out = []
    for group in groups:
        multi_position = [cell for cell in group if cell["position_members"] >= 2]
        multi_clock = [cell for cell in group if cell["clock_members"] >= 2]
        first = group[0]
        clock_max = None
        for cell in multi_clock:
            value = cell["clock_max_s"]
            clock_max = value if clock_max is None else max(clock_max, value)
        position_rms = _pooled_rms(
            (cell["position_rms_m"], cell["position_members"])
            for cell in multi_position
        )
        position_max = None
        if schema == 1:
            # Schema 1 spelled an epoch without a multi-source position
            # consensus as a 0.0 spread and took the maximum over every cell.
            position_rms = position_rms or 0.0
            position_max = max(cell["position_max_m"] for cell in group)
        else:
            for cell in multi_position:
                value = cell["position_max_m"]
                position_max = (
                    value if position_max is None else max(position_max, value)
                )
        out.append(
            {
                "jd_whole": first["jd_whole"],
                "jd_fraction": first["jd_fraction"],
                "satellites": len(multi_position),
                "position_rms_m": position_rms,
                "position_max_m": position_max,
                "clock_rms_s": _pooled_rms(
                    (cell["clock_rms_s"], cell["clock_members"]) for cell in multi_clock
                ),
                "clock_max_s": clock_max,
            }
        )
    return out


def _validate_agreement(
    value: object, source_count: int, schema: int
) -> tuple[
    Mapping[str, object], list[Mapping[str, object]], list[Mapping[str, object]]
]:
    fields = _exact_fields(value, _AGREEMENT_FIELDS, "SP3 agreement")
    for name in (
        "position_rms_m",
        "position_max_m",
        "clock_rms_s",
        "clock_max_s",
    ):
        _optional_nonnegative_float(fields[name], f"SP3 agreement {name}")
    cells = _validate_agreement_cells(fields["cells"], source_count, schema)
    epochs = _validate_agreement_epochs(fields["epochs"], schema)
    expected = _agreement_aggregate(cells)
    for name in expected:
        if fields[name] != expected[name] or type(fields[name]) is not type(
            expected[name]
        ):
            raise ValueError("SP3 agreement aggregate disagrees with cells")
    if epochs != _agreement_epoch_aggregates(cells, schema):
        raise ValueError("SP3 agreement epoch aggregates disagree with cells")
    return fields, cells, epochs


def _validate_float_vector(value: object, description: str) -> list[float]:
    if type(value) is not list or len(value) != 3:
        raise ValueError(f"{description} must be a three-value list")
    for component in value:
        _exact_float(component, description)
    return value


def _validate_transform(
    value: object, *, rates: bool
) -> Optional[Mapping[str, object]]:
    if value is None:
        return None
    expected = _HELMERT_RATE_FIELDS if rates else _HELMERT_PARAMETER_FIELDS
    fields = _exact_fields(value, expected, "SP3 Helmert transform")
    if rates:
        _validate_float_vector(
            fields["translation_mm_per_year"], "SP3 Helmert translation rates"
        )
        _exact_float(fields["scale_ppb_per_year"], "SP3 Helmert scale rate")
        _validate_float_vector(
            fields["rotation_mas_per_year"], "SP3 Helmert rotation rates"
        )
    else:
        _validate_float_vector(fields["translation_mm"], "SP3 Helmert translation")
        _exact_float(fields["scale_ppb"], "SP3 Helmert scale")
        _validate_float_vector(fields["rotation_mas"], "SP3 Helmert rotation")
    return fields


def _sp3_frame_for_label(label: str) -> Optional[str]:
    if label in {"ITRF2020", "ITRF20", "IGS20", "IGc20"}:
        return "ITRF2020"
    if label in {"ITRF2014", "ITRF14", "IGS14", "IGb14"}:
        return "ITRF2014"
    if label in {"ITRF2008", "ITRF08", "IGS08", "IGb08"}:
        return "ITRF2008"
    return None


def _catalog_transform_dict(transform, *, rates: bool) -> dict:
    if rates:
        return {
            "translation_mm_per_year": transform.translation_mm_per_year.tolist(),
            "scale_ppb_per_year": transform.scale_ppb_per_year,
            "rotation_mas_per_year": transform.rotation_mas_per_year.tolist(),
        }
    return {
        "translation_mm": transform.translation_mm.tolist(),
        "scale_ppb": transform.scale_ppb,
        "rotation_mas": transform.rotation_mas.tolist(),
    }


def _validate_frame_method(
    value: Mapping[str, object], policy: Mapping[str, object]
) -> None:
    source_label = value["source_label"]
    target_label = value["target_label"]
    assertion = next(
        (
            labels
            for labels in policy["asserted_frame_label_sets"]
            if source_label in labels and target_label in labels
        ),
        None,
    )
    if value["method"] == "asserted_equivalence":
        helmert_fields = (
            "source_frame",
            "target_frame",
            "catalog_source_frame",
            "catalog_target_frame",
            "reference_epoch_year",
            "parameters",
            "rates",
            "provenance",
            "epoch_year_span",
        )
        if (
            value["asserted_label_set"] != assertion
            or assertion is None
            or source_label not in assertion
            or target_label not in assertion
            or any(value[name] is not None for name in helmert_fields)
            or value["catalog_inverse"] is not False
            or value["identity"] is not True
        ):
            raise ValueError("invalid asserted SP3 frame reconciliation")
        return

    if value["method"] != "helmert":
        raise ValueError("invalid SP3 frame reconciliation method")
    source_frame = _sp3_frame_for_label(source_label)
    target_frame = _sp3_frame_for_label(target_label)
    if (
        policy["helmert"] is not True
        or assertion is not None
        or source_frame is None
        or target_frame is None
        or value["source_frame"] != source_frame
        or value["target_frame"] != target_frame
        or value["asserted_label_set"] is not None
        or value["identity"] != (source_frame == target_frame)
        or (value["records_affected"] != 0 and value["epoch_year_span"] is None)
    ):
        raise ValueError("invalid Helmert SP3 frame reconciliation")

    if value["identity"]:
        catalog_fields = (
            "catalog_source_frame",
            "catalog_target_frame",
            "reference_epoch_year",
            "parameters",
            "rates",
            "provenance",
        )
        if value["catalog_inverse"] is not False or any(
            value[name] is not None for name in catalog_fields
        ):
            raise ValueError("invalid identity Helmert catalog record")
        return

    catalog_from, catalog_to = (
        (target_frame, source_frame)
        if value["catalog_inverse"]
        else (source_frame, target_frame)
    )
    if (
        value["catalog_source_frame"] != catalog_from
        or value["catalog_target_frame"] != catalog_to
    ):
        raise ValueError("invalid Helmert catalog orientation")
    catalog = sidereon.frame_catalog_entry(catalog_from, catalog_to)
    if catalog is None:
        raise ValueError("missing public Helmert catalog entry")
    if (
        value["reference_epoch_year"] != catalog.reference_epoch_year
        or value["parameters"]
        != _catalog_transform_dict(catalog.parameters, rates=False)
        or value["rates"] != _catalog_transform_dict(catalog.rates, rates=True)
        or value["provenance"] != catalog.provenance
    ):
        raise ValueError("SP3 frame reconciliation disagrees with public catalog")


def _validate_frame_reconciliations(
    value: object, source_count: int, policy: Mapping[str, object]
) -> list[Mapping[str, object]]:
    if type(value) is not list:
        raise ValueError("SP3 frame reconciliations must be a list")
    reconciliations = []
    for item in value:
        fields = _exact_fields(
            item, _FRAME_RECONCILIATION_FIELDS, "SP3 frame reconciliation"
        )
        source_index = _exact_int(
            fields["source_index"], "SP3 frame reconciliation source index"
        )
        if source_index == 0 or source_index >= source_count:
            raise ValueError("SP3 frame reconciliation source index is invalid")
        for name in ("source_label", "target_label"):
            label = _exact_str(fields[name], f"SP3 frame reconciliation {name}")
            if label != label.strip():
                raise ValueError("SP3 frame reconciliation label is not canonical")
        if fields["source_label"] == fields["target_label"]:
            raise ValueError("SP3 frame reconciliation labels are equal")
        method = _exact_str(fields["method"], "SP3 frame reconciliation method")
        if method not in {"asserted_equivalence", "helmert"}:
            raise ValueError("invalid SP3 frame reconciliation method")
        labels = fields["asserted_label_set"]
        if labels is not None:
            if (
                type(labels) is not list
                or len(labels) < 2
                or any(
                    type(label) is not str or not label or label != label.strip()
                    for label in labels
                )
                or labels != sorted(set(labels))
            ):
                raise ValueError("invalid asserted SP3 frame label set")
        for name in (
            "source_frame",
            "target_frame",
            "catalog_source_frame",
            "catalog_target_frame",
        ):
            frame = fields[name]
            if frame is not None and (
                type(frame) is not str or frame not in _TERRESTRIAL_FRAMES
            ):
                raise ValueError("invalid SP3 terrestrial frame")
        if type(fields["catalog_inverse"]) is not bool:
            raise ValueError("SP3 catalog_inverse must be a boolean")
        if fields["reference_epoch_year"] is not None:
            _exact_float(fields["reference_epoch_year"], "SP3 frame reference epoch")
        _validate_transform(fields["parameters"], rates=False)
        _validate_transform(fields["rates"], rates=True)
        _optional_exact_str(fields["provenance"], "SP3 frame provenance")
        span = fields["epoch_year_span"]
        if span is not None:
            if type(span) is not list or len(span) != 2:
                raise ValueError("invalid SP3 frame epoch span")
            first = _exact_float(span[0], "SP3 frame epoch span")
            last = _exact_float(span[1], "SP3 frame epoch span")
            if not 0.0 <= first <= last < 10_000.0:
                raise ValueError("invalid SP3 frame epoch span")
        _exact_int(fields["records_affected"], "SP3 reconciled record count")
        if type(fields["identity"]) is not bool:
            raise ValueError("SP3 frame identity must be a boolean")
        _validate_frame_method(fields, policy)
        reconciliations.append(fields)
    if not _strictly_ascending([item["source_index"] for item in reconciliations]):
        raise ValueError("SP3 frame reconciliations are not ordered and unique")
    if len({item["target_label"] for item in reconciliations}) > 1:
        raise ValueError("SP3 frame reconciliation targets disagree")
    return reconciliations


def _contested_minimum(policy: Mapping[str, object]) -> int:
    if policy["combine"] == "precedence" and policy["outlier_reject"] is not None:
        return max(policy["min_agree"], 2)
    return policy["min_agree"]


def _within_scaled_relative_policy_bound(
    value: float, bound: float, scale: float
) -> bool:
    if bound == 0.0:
        return value == 0.0
    return value / (scale * (1.0 + 1.0e-12)) <= bound


def _validate_selected_member_dispersion(
    cell: Mapping[str, object],
    *,
    position_selects_member: bool,
    clock_selects_member: bool,
) -> None:
    if position_selects_member:
        _validate_member_metric_bound(
            cell["position_rms_m"],
            cell["position_max_m"],
            cell["position_members"],
            "selected SP3 position dispersion",
            upper_terms=cell["position_members"] - 1,
        )
    if clock_selects_member and cell["clock_members"] > 0:
        _validate_member_metric_bound(
            cell["clock_rms_s"],
            cell["clock_max_s"],
            cell["clock_members"],
            "selected SP3 clock dispersion",
            upper_terms=cell["clock_members"] - 1,
        )


def _validate_agreement_policy(
    cells: Sequence[Mapping[str, object]], policy: Mapping[str, object]
) -> None:
    # Mean uses naive floating summation in core. Without the absolute source
    # coordinates, a persisted report cannot derive a safe roundoff bound.
    if policy["combine"] == "mean":
        return
    if policy["combine"] == "precedence":
        if policy["outlier_reject"] is not None:
            position_bound = policy["outlier_reject"]["position_tolerance_m"]
            clock_bound = policy["outlier_reject"]["clock_tolerance_s"]
        else:
            position_bound = policy["position_tolerance_m"]
            clock_bound = policy["clock_tolerance_s"]
        for cell in cells:
            _validate_selected_member_dispersion(
                cell,
                position_selects_member=True,
                clock_selects_member=True,
            )
            if (
                cell["position_max_m"] is not None
                and cell["position_max_m"] > position_bound
            ):
                raise ValueError("SP3 position agreement exceeds merge policy")
            if cell["clock_max_s"] is not None and cell["clock_max_s"] > clock_bound:
                raise ValueError("SP3 clock agreement exceeds merge policy")
        return

    for cell in cells:
        _validate_selected_member_dispersion(
            cell,
            position_selects_member=False,
            clock_selects_member=cell["clock_members"] % 2 == 1,
        )
        if cell["position_max_m"] is not None and not (
            _within_scaled_relative_policy_bound(
                cell["position_max_m"],
                policy["position_tolerance_m"],
                _math.sqrt(3.0),
            )
        ):
            raise ValueError("SP3 position agreement exceeds merge policy")
        if cell["clock_max_s"] is not None and not (
            _within_scaled_relative_policy_bound(
                cell["clock_max_s"], policy["clock_tolerance_s"], 1.0
            )
        ):
            raise ValueError("SP3 clock agreement exceeds merge policy")


def _j2000_second_key(value: Mapping[str, object]) -> int:
    return _core_sp3_epoch_second(value["jd_whole"], value["jd_fraction"])


def _validate_epoch_grid(
    records: Sequence[Mapping[str, object]], interval: Optional[float]
) -> None:
    if not records:
        return
    keyed_epochs = [
        (_j2000_second_key(record), _epoch_key(record)) for record in records
    ]
    exact_epochs_by_second: dict[int, set[tuple[float, float]]] = {}
    for second, exact_epoch in keyed_epochs:
        exact_epochs_by_second.setdefault(second, set()).add(exact_epoch)
    if any(len(epochs) > 1 for epochs in exact_epochs_by_second.values()):
        raise ValueError("SP3 merge report contains aliased epochs")
    if interval is None:
        return
    step = round(interval)
    anchor = keyed_epochs[0][0]
    if not all((second - anchor) % step == 0 for second, _ in keyed_epochs):
        raise ValueError("SP3 merge report is off the requested epoch grid")


def _validate_precedence_flags(
    quarantined: Sequence[Mapping[str, object]],
    single_source: Sequence[Mapping[str, object]],
    position_outliers: Sequence[Mapping[str, object]],
    clock_outliers: Sequence[Mapping[str, object]],
    policy: Mapping[str, object],
) -> None:
    if policy["combine"] != "precedence":
        return
    outliers = list(position_outliers) + list(clock_outliers)
    if policy["outlier_reject"] is None and any(
        0 in flag["sources"] for flag in outliers
    ):
        raise ValueError("precedence outlier contains the preferred source")
    if policy["precedence_scope"] != "satellite_arc":
        return
    all_flags = (
        list(quarantined)
        + list(single_source)
        + list(position_outliers)
        + list(clock_outliers)
    )
    satellites = {flag["satellite"] for flag in single_source}
    for satellite in satellites:
        owners = {
            flag["sources"][0]
            for flag in single_source
            if flag["satellite"] == satellite
        }
        if len(owners) != 1:
            raise ValueError("satellite-arc precedence owner is inconsistent")
        owner = next(iter(owners))
        mentioned = [
            source
            for flag in all_flags
            if flag["satellite"] == satellite
            for source in flag["sources"]
        ]
        if any(source < owner for source in mentioned):
            raise ValueError("satellite-arc precedence owner is inconsistent")
        if policy["outlier_reject"] is None and any(
            flag["satellite"] == satellite and owner in flag["sources"]
            for flag in outliers
        ):
            raise ValueError("satellite-arc precedence rejects its owner")


def _validate_accepted_cells(
    cells: Sequence[Mapping[str, object]],
    single_source: Sequence[Mapping[str, object]],
    position_outliers: Sequence[Mapping[str, object]],
    clock_outliers: Sequence[Mapping[str, object]],
    source_count: int,
    policy: Mapping[str, object],
    schema: int,
) -> None:
    single_by_key = {_cell_key(flag): flag for flag in single_source}
    position_by_key = {_cell_key(flag): flag for flag in position_outliers}
    clock_by_key = {_cell_key(flag): flag for flag in clock_outliers}
    required = _contested_minimum(policy)
    for cell in cells:
        key = _cell_key(cell)
        single = single_by_key.get(key)
        position = position_by_key.get(key)
        clock = clock_by_key.get(key)
        position_sources = cell["position_members"] + (
            0 if position is None else len(position["sources"])
        )
        clock_sources = cell["clock_members"] + (
            0 if clock is None else len(clock["sources"])
        )
        # A clock-only cell (schema 2) has no orbit. Its clock can also come
        # from a source that holds a clock-only record while another source
        # holds the orbit, so schema 2 does not bound clock contributors by
        # position contributors.
        clock_only = cell["position_members"] == 0
        if schema == 1 and clock_sources > position_sources:
            raise ValueError("clock contributor count exceeds position contributors")
        if single is not None:
            if clock_only:
                # One source carried the clock, so nothing was rejected.
                if cell["clock_members"] != 1 or clock is not None:
                    raise ValueError("single-source and outlier flags contradict")
            elif cell["position_members"] != 1 or position is not None:
                raise ValueError("single-source and outlier flags contradict")
        if (
            clock_only
            and cell["clock_members"] == 1
            and clock is None
            and single is None
        ):
            raise ValueError("single-source clock-only SP3 cell lacks an audit flag")
        if position is not None and (
            source_count < 2
            or position_sources > source_count
            or cell["position_members"] < required
        ):
            raise ValueError("invalid SP3 position outlier")
        if cell["position_members"] == 1 and single is None and position is None:
            raise ValueError("single-member SP3 cell lacks an audit flag")
        if cell["position_members"] > 1 and (
            single is not None or cell["position_members"] < policy["min_agree"]
        ):
            raise ValueError("invalid SP3 position consensus")
        if clock is None:
            if 1 < cell["clock_members"] < policy["min_agree"]:
                raise ValueError("invalid SP3 clock consensus")
        elif (
            source_count < 2
            or (cell["clock_members"] > 0 and clock_sources > source_count)
            or (cell["clock_members"] > 0 and cell["clock_members"] < required)
            or (
                cell["clock_members"] == 0
                and not (
                    policy["combine"] == "precedence"
                    and policy["outlier_reject"] is not None
                    and len(clock["sources"]) >= 2
                )
            )
        ):
            raise ValueError("invalid SP3 clock outlier")


def _single_product_cell(cell: Mapping[str, object], schema: int) -> bool:
    """Whether an accepted cell is one a single-product merge can write.

    One source carries at most one orbit and one clock for a cell. Schema 1
    cells always carry the orbit; from schema 2 a cell can instead be a
    clock-only record, which then carries that source's clock.
    """
    if cell["clock_members"] > 1:
        return False
    if cell["position_members"] == 1:
        return True
    return schema >= 2 and cell["position_members"] == 0 and cell["clock_members"] == 1


def _validate_merge_result(
    value: object, source_count: int, policy: Mapping[str, object], schema: int
) -> None:
    expected_fields = _MERGE_RESULT_FIELDS
    if schema >= 3:
        expected_fields = expected_fields | _MERGE_AUDIT_FIELDS
    fields = _exact_fields(value, expected_fields, "SP3 merge result")
    _validate_frame_reconciliations(
        fields["frame_reconciliations"], source_count, policy
    )
    quarantined = _validate_flags(fields["quarantined"], source_count, "quarantined")
    single_source = _validate_flags(
        fields["single_source"], source_count, "single-source"
    )
    position_outliers = _validate_flags(
        fields["position_outliers"], source_count, "position-outlier"
    )
    clock_outliers = _validate_flags(
        fields["clock_outliers"], source_count, "clock-outlier"
    )
    _, cells, epochs = _validate_agreement(fields["agreement"], source_count, schema)
    accepted_keys = {_cell_key(cell) for cell in cells}
    # Accepted cells that carry an orbit. In schema 2 a cell whose orbit was
    # quarantined can still be accepted as a clock-only record.
    orbit_keys = {_cell_key(cell) for cell in cells if cell["position_members"] > 0}
    quarantined_keys = {_cell_key(flag) for flag in quarantined}
    single_keys = {_cell_key(flag) for flag in single_source}
    position_keys = {_cell_key(flag) for flag in position_outliers}
    clock_keys = {_cell_key(flag) for flag in clock_outliers}
    if any(len(flag["sources"]) < 2 for flag in quarantined):
        raise ValueError("quarantined SP3 cells require multiple sources")
    if quarantined and _contested_minimum(policy) < 2:
        raise ValueError("quarantine is impossible under the merge policy")
    if any(len(flag["sources"]) != 1 for flag in single_source):
        raise ValueError("single-source SP3 flags require one source")
    if schema == 1:
        if not quarantined_keys.isdisjoint(
            accepted_keys | single_keys | position_keys | clock_keys
        ):
            raise ValueError("quarantined SP3 flags contradict accepted records")
        if not (
            single_keys <= accepted_keys
            and position_keys <= accepted_keys
            and clock_keys <= accepted_keys
        ):
            raise ValueError("SP3 merge flags refer to unaccepted cells")
        if not single_keys.isdisjoint(position_keys | clock_keys):
            raise ValueError("single-source SP3 flags contradict outliers")
    else:
        # A quarantined orbit leaves no position at that cell, but the clock
        # consensus there is independent: it can still be accepted as a
        # clock-only record, with its own single-source or outlier flag.
        if not quarantined_keys.isdisjoint(orbit_keys | position_keys):
            raise ValueError("quarantined SP3 flags contradict accepted records")
        if not (single_keys <= accepted_keys and position_keys <= accepted_keys):
            raise ValueError("SP3 merge flags refer to unaccepted cells")
        # A guarded precedence clock consensus that fails flags every clock
        # source; with no orbit accepted either, that cell has no record.
        for flag in clock_outliers:
            if _cell_key(flag) in accepted_keys:
                continue
            if not (
                policy["combine"] == "precedence"
                and policy["outlier_reject"] is not None
                and len(flag["sources"]) >= 2
            ):
                raise ValueError("SP3 merge flags refer to unaccepted cells")
        # A single-source orbit can sit beside a clock consensus that rejected
        # a clock-only record from another source, so only position outliers
        # contradict a single-source flag here; the clock-only case is checked
        # per cell.
        if not single_keys.isdisjoint(position_keys):
            raise ValueError("single-source SP3 flags contradict outliers")
    _validate_agreement_policy(cells, policy)
    audited_epochs: list[Mapping[str, object]] = []
    if schema >= 3:
        audited_epochs = _validate_merge_audit(fields, cells, source_count, policy)
    _validate_epoch_grid(
        list(quarantined)
        + list(single_source)
        + list(position_outliers)
        + list(clock_outliers)
        + list(cells)
        + list(epochs)
        + audited_epochs,
        policy["target_epoch_interval_s"],
    )
    _validate_precedence_flags(
        quarantined,
        single_source,
        position_outliers,
        clock_outliers,
        policy,
    )
    _validate_accepted_cells(
        cells,
        single_source,
        position_outliers,
        clock_outliers,
        source_count,
        policy,
        schema,
    )
    if source_count == 1:
        if (
            quarantined
            or position_outliers
            or clock_outliers
            or accepted_keys != single_keys
            or any(not _single_product_cell(cell, schema) for cell in cells)
        ):
            raise ValueError("invalid single-product SP3 merge report")
    systems = policy["systems"]
    audited = []
    if schema >= 3:
        audited = list(fields["arc_withheld"]) + list(fields["clock_omissions"])
    if systems is not None and any(
        record["satellite"][0] not in systems
        for record in list(quarantined)
        + list(single_source)
        + list(position_outliers)
        + list(clock_outliers)
        + list(cells)
        + audited
    ):
        raise ValueError("SP3 merge report contains a filtered system")


# --- report schema 3: what the merge did not write, continuity, provenance ---

_MERGE_TIME_SCALES = {
    "UTC",
    "TAI",
    "TT",
    "TCG",
    "TDB",
    "TCB",
    "GPST",
    "GST",
    "BDT",
    "GLONASST",
    "QZSST",
}
_CONTINUITY_ROLES = {"held_out", "interpolation_node", "pair_end", "repeated_epoch"}
_TRANSITION_REASONS = {
    "sole_availability",
    "precedence",
    "outlier_rejection",
    "consensus_change",
}
_CLOCK_OMISSION_REASONS = {
    "datum_not_observable",
    "preferred_source_without_clock",
    "no_consensus",
}
_DROPPED_EPOCH_REASONS = {"off_target_grid", "not_on_tick_axis"}
_CONTINUITY_DEFECT_SUMMARY = {
    "kind",
    "satellite",
    "from_j2000_s",
    "to_j2000_s",
    "magnitude",
    "bound",
}
_CONTINUITY_DEFECT_KIND_FIELDS = {
    "duplicate_epoch": {"epoch_j2000_s", "occurrences"},
    "single_sample_series": set(),
    "unusable_sample": {"epoch_j2000_s", "sample_index", "reason"},
    "speed_bound": {"interval_s", "displacement_m", "implied_speed_m_s", "bound_m_s"},
    "hold_out_residual": {
        "epoch_j2000_s",
        "preceding_j2000_s",
        "residual_m",
        "tolerance_m",
        "node_epochs_j2000_s",
    },
}


def _merge_epoch_split(
    value: object, description: str, scales: set[str]
) -> tuple[float, float]:
    """Validate a persisted merge epoch and return its split Julian date.

    An integer-nanosecond epoch is split from the civil midnight before the
    J2000 origin, as an SP3 epoch line states it. Every epoch of one report
    carries the product's one time scale, collected in ``scales``.
    """
    if not isinstance(value, Mapping):
        raise ValueError(f"{description} must be a mapping")
    if "nanos_since_j2000" in value:
        fields = _exact_fields(value, {"time_scale", "nanos_since_j2000"}, description)
        nanos = fields["nanos_since_j2000"]
        if type(nanos) is not int:
            raise ValueError(f"{description} nanoseconds must be an integer")
        try:
            jd_whole, jd_fraction = _core_julian_date_split_from_nanos(nanos)
        except (OverflowError, ValueError):
            raise ValueError(f"{description} nanoseconds are out of range") from None
        split = {"jd_whole": jd_whole, "jd_fraction": jd_fraction}
    else:
        fields = _exact_fields(
            value, {"time_scale", "jd_whole", "jd_fraction"}, description
        )
        split = fields
    scale = fields["time_scale"]
    if type(scale) is not str or scale not in _MERGE_TIME_SCALES:
        raise ValueError(f"{description} time scale is unknown")
    scales.add(scale)
    if len(scales) > 1:
        raise ValueError("SP3 merge report epochs disagree on the time scale")
    _validate_epoch(split, description)
    return (split["jd_whole"], split["jd_fraction"])


def _validate_source_index(value: object, source_count: int, description: str) -> int:
    source = _exact_int(value, description)
    if source >= source_count:
        raise ValueError(f"{description} names an unknown source")
    return source


def _validate_optional_source_index(
    value: object, source_count: int, description: str
) -> Optional[int]:
    if value is None:
        return None
    return _validate_source_index(value, source_count, description)


def _validate_possibly_empty_sources(
    value: object, source_count: int, description: str
) -> list[int]:
    if type(value) is list and not value:
        return value
    return _validate_source_indices(value, source_count, description)


def _validate_cell_selection(
    value: object, source_count: int, policy: Mapping[str, object], description: str
) -> Optional[tuple[tuple[int, ...], int]]:
    """Validate a persisted cell selection; return the sources its written
    value came from and its member count, or None for no selection.

    A single-source value came from its one source. A precedence pick came
    from one agreeing member and occurs only under precedence combination; a
    combined value came from every member, by the policy's mean or median.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{description} must be a mapping")
    kind = value.get("kind")
    if kind == "single_source":
        fields = _exact_fields(value, {"kind", "source"}, description)
        source = _validate_source_index(fields["source"], source_count, description)
        return (source,), 1
    if kind == "precedence":
        fields = _exact_fields(value, {"kind", "source", "members"}, description)
        members = _validate_source_indices(
            fields["members"], source_count, f"{description} members"
        )
        source = _validate_source_index(fields["source"], source_count, description)
        if source not in members or policy["combine"] != "precedence":
            raise ValueError(f"{description} is not a precedence pick")
        return (source,), len(members)
    if kind == "combined":
        fields = _exact_fields(value, {"kind", "rule", "members"}, description)
        members = _validate_source_indices(
            fields["members"], source_count, f"{description} members"
        )
        if (
            fields["rule"] not in {"mean", "median"}
            or fields["rule"] != policy["combine"]
        ):
            raise ValueError(f"{description} rule disagrees with the merge policy")
        return tuple(members), len(members)
    raise ValueError(f"{description} kind is unknown")


def _validate_dropped_input_epochs(
    value: object,
    source_count: int,
    policy: Mapping[str, object],
    scales: set[str],
) -> None:
    if type(value) is not list:
        raise ValueError("SP3 dropped input epochs must be a list")
    keys = []
    for index, item in enumerate(value):
        description = f"SP3 dropped input epoch {index}"
        fields = _exact_fields(
            item, {"source", "epoch_index", "epoch", "reason"}, description
        )
        source = _validate_source_index(fields["source"], source_count, description)
        epoch_index = _exact_int(fields["epoch_index"], f"{description} index")
        _merge_epoch_split(fields["epoch"], f"{description} epoch", scales)
        reason = fields["reason"]
        if reason not in _DROPPED_EPOCH_REASONS:
            raise ValueError(f"{description} reason is unknown")
        # The default grid holds every input epoch; only an explicit target
        # grid leaves one off.
        if reason == "off_target_grid" and policy["target_epoch_interval_s"] is None:
            raise ValueError(f"{description} is off a grid the policy never set")
        keys.append((source, epoch_index))
    if not _strictly_ascending(keys):
        raise ValueError("SP3 dropped input epochs are not ordered and unique")


def _validate_arc_withheld(
    value: object,
    source_count: int,
    policy: Mapping[str, object],
    orbit_keys: set[tuple[float, float, int, int]],
    scales: set[str],
) -> None:
    if type(value) is not list:
        raise ValueError("SP3 withheld arc cells must be a list")
    # Cell precedence always prefers a source that carries the cell, so only
    # satellite-arc precedence withholds a position another source carried.
    if value and not (
        policy["combine"] == "precedence"
        and policy["precedence_scope"] == "satellite_arc"
    ):
        raise ValueError("SP3 withheld arc cells need satellite-arc precedence")
    keys = []
    for index, item in enumerate(value):
        description = f"SP3 withheld arc cell {index}"
        fields = _exact_fields(item, {"satellite", "epoch", "sources"}, description)
        system, prn = _satellite_key(fields["satellite"])
        jd_whole, jd_fraction = _merge_epoch_split(
            fields["epoch"], f"{description} epoch", scales
        )
        _validate_source_indices(
            fields["sources"], source_count, f"{description} sources"
        )
        key = (jd_whole, jd_fraction, system, prn)
        # Its position was not written, so no accepted cell there has one.
        if key in orbit_keys:
            raise ValueError(f"{description} is a written position")
        keys.append(key)
    if not _strictly_ascending(keys):
        raise ValueError("SP3 withheld arc cells are not ordered and unique")


def _validate_clock_omissions(
    value: object,
    source_count: int,
    policy: Mapping[str, object],
    clock_members: Mapping[tuple[float, float, int, int], int],
    scales: set[str],
) -> None:
    if type(value) is not list:
        raise ValueError("SP3 clock omissions must be a list")
    keys = []
    omitted_per_cell: dict[tuple[float, float, int, int], int] = {}
    for index, item in enumerate(value):
        description = f"SP3 clock omission {index}"
        fields = _exact_fields(
            item,
            {"epoch", "satellite", "source", "reason", "preferred", "cell_has_clock"},
            description,
        )
        jd_whole, jd_fraction = _merge_epoch_split(
            fields["epoch"], f"{description} epoch", scales
        )
        system, prn = _satellite_key(fields["satellite"])
        source = _validate_source_index(fields["source"], source_count, description)
        reason = fields["reason"]
        if reason not in _CLOCK_OMISSION_REASONS:
            raise ValueError(f"{description} reason is unknown")
        preferred = _validate_optional_source_index(
            fields["preferred"], source_count, f"{description} preferred source"
        )
        if reason == "preferred_source_without_clock":
            if policy["combine"] != "precedence":
                raise ValueError(f"{description} names a preference without one")
        elif preferred is not None:
            raise ValueError(f"{description} names a preferred source")
        # Clock datums are estimated against source 0, which is the datum.
        if reason == "datum_not_observable" and source == 0:
            raise ValueError(f"{description} puts the reference off its own datum")
        has_clock = fields["cell_has_clock"]
        if type(has_clock) is not bool:
            raise ValueError(f"{description} cell_has_clock must be a boolean")
        key = (jd_whole, jd_fraction, system, prn)
        if has_clock != (clock_members.get(key, 0) > 0):
            raise ValueError(f"{description} disagrees with the merged cell's clock")
        omitted_per_cell[key] = omitted_per_cell.get(key, 0) + 1
        keys.append((jd_whole, jd_fraction, system, prn, source))
    if not _strictly_ascending(keys):
        raise ValueError("SP3 clock omissions are not ordered and unique")
    # A source's clock is written or omitted, never both.
    for key, omitted in omitted_per_cell.items():
        if clock_members.get(key, 0) + omitted > source_count:
            raise ValueError("SP3 clock omissions exceed the cell's sources")


def _validate_continuity_defect(value: object, description: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{description} must be a mapping")
    kind = value.get("kind")
    if kind not in _CONTINUITY_DEFECT_KIND_FIELDS:
        raise ValueError(f"{description} kind is unknown")
    fields = _exact_fields(
        value,
        _CONTINUITY_DEFECT_SUMMARY | _CONTINUITY_DEFECT_KIND_FIELDS[kind],
        description,
    )
    _satellite_key(fields["satellite"])
    # The summary restates the kind's own fields as `check_continuity` reports
    # them.
    if kind == "duplicate_epoch":
        epoch = _exact_float(fields["epoch_j2000_s"], f"{description} epoch")
        occurrences = _exact_int(
            fields["occurrences"], f"{description} occurrences", minimum=2
        )
        summary = (epoch, epoch, float(occurrences), None)
    elif kind == "single_sample_series":
        summary = (None, None, None, None)
    elif kind == "unusable_sample":
        epoch = fields["epoch_j2000_s"]
        if epoch is not None:
            epoch = _exact_float(epoch, f"{description} epoch")
        _exact_int(fields["sample_index"], f"{description} sample index")
        if fields["reason"] not in {"epoch_not_placed", "non_finite_position"}:
            raise ValueError(f"{description} unusable-sample reason is unknown")
        if (fields["reason"] == "epoch_not_placed") != (epoch is None):
            raise ValueError(
                f"{description} unusable-sample reason disagrees with epoch"
            )
        summary = (epoch, epoch, None, None)
    elif kind == "speed_bound":
        interval = _exact_float(fields["interval_s"], f"{description} interval")
        displacement = _exact_float(
            fields["displacement_m"], f"{description} displacement", nonnegative=True
        )
        speed = _exact_float(fields["implied_speed_m_s"], f"{description} speed")
        bound = _exact_float(
            fields["bound_m_s"], f"{description} bound", nonnegative=True
        )
        from_s = _exact_float(fields["from_j2000_s"], f"{description} from")
        to_s = _exact_float(fields["to_j2000_s"], f"{description} to")
        # The core forms the interval, and the speed from it, exactly so.
        if (
            interval <= 0.0
            or interval != to_s - from_s
            or speed != displacement / interval
            or speed <= bound
        ):
            raise ValueError(f"{description} speed is inconsistent")
        summary = (from_s, to_s, speed, bound)
    else:
        epoch = _exact_float(fields["epoch_j2000_s"], f"{description} epoch")
        preceding = _exact_float(fields["preceding_j2000_s"], f"{description} pair")
        residual = _exact_float(
            fields["residual_m"], f"{description} residual", nonnegative=True
        )
        tolerance = _exact_float(fields["tolerance_m"], f"{description} tolerance")
        nodes = fields["node_epochs_j2000_s"]
        if type(nodes) is not list:
            raise ValueError(f"{description} nodes must be a list")
        for node in nodes:
            _exact_float(node, f"{description} node")
        if (
            not _strictly_ascending(nodes)
            or preceding >= epoch
            or residual <= tolerance
        ):
            raise ValueError(f"{description} residual is inconsistent")
        summary = (preceding, epoch, residual, tolerance)
    if (
        fields["from_j2000_s"],
        fields["to_j2000_s"],
        fields["magnitude"],
        fields["bound"],
    ) != summary or any(
        type(stated) is not type(expected)
        for stated, expected in zip(
            (
                fields["from_j2000_s"],
                fields["to_j2000_s"],
                fields["magnitude"],
                fields["bound"],
            ),
            summary,
        )
    ):
        raise ValueError(f"{description} summary disagrees with its fields")
    return fields


def _continuity_defect_cells(defect: Mapping[str, object]) -> list[tuple]:
    kind = defect["kind"]
    if kind == "hold_out_residual":
        cells = [(defect["epoch_j2000_s"], "held_out")] + [
            (node, "interpolation_node") for node in defect["node_epochs_j2000_s"]
        ]
    elif kind == "speed_bound":
        cells = [
            (defect["from_j2000_s"], "pair_end"),
            (defect["to_j2000_s"], "pair_end"),
        ]
    elif kind == "duplicate_epoch":
        cells = [(defect["epoch_j2000_s"], "repeated_epoch")]
    else:
        cells = []
    # A stable sort by epoch, as the core orders a violation's cells.
    return sorted(cells, key=lambda cell: cell[0])


def _validate_untested_samples(value: object, skipped: int) -> None:
    description = "SP3 continuity untested sample"
    if type(value) is not list or len(value) != skipped:
        raise ValueError("SP3 continuity untested samples disagree with their count")
    for item in value:
        fields = _exact_fields(
            item, {"satellite", "epoch_j2000_s", "reason", "tolerance_m"}, description
        )
        _satellite_key(fields["satellite"])
        _exact_float(fields["epoch_j2000_s"], f"{description} epoch")
        if fields["reason"] not in {
            "no_prediction",
            "outside_nodes",
            "tolerance_above_maximum",
            "no_orbit_limits",
        }:
            raise ValueError(f"{description} reason is unknown")
        if (fields["tolerance_m"] is None) is (
            fields["reason"] == "tolerance_above_maximum"
        ):
            raise ValueError(f"{description} tolerance disagrees with its reason")
        if fields["tolerance_m"] is not None:
            _exact_float(fields["tolerance_m"], f"{description} tolerance")


def _validate_merge_continuity(
    value: object,
    requested: Optional[Mapping[str, object]],
    source_count: int,
    policy: Mapping[str, object],
) -> None:
    """Present exactly when the policy asked for it. The core attributes one
    violation to each defect, in defect order; the splices are the violations
    that cross a contributor change."""
    if value is None and requested is None:
        return
    if value is None or requested is None:
        raise ValueError("SP3 continuity record disagrees with the merge policy")
    expected = {
        "defects",
        "attested",
        "pairs_checked",
        "residuals_checked",
        "residuals_skipped",
        "violations",
        "splices",
    }
    # `untested` names the samples counted in `residuals_skipped`. A record
    # without it was written while a sample that was not judged did not keep a
    # product from being attested.
    names_untested = isinstance(value, Mapping) and "untested" in value
    if names_untested:
        expected = expected | {"untested"}
    fields = _exact_fields(value, expected, "SP3 continuity record")
    defects_value = fields["defects"]
    if type(defects_value) is not list:
        raise ValueError("SP3 continuity defects must be a list")
    defects = [
        _validate_continuity_defect(item, f"SP3 continuity defect {index}")
        for index, item in enumerate(defects_value)
    ]
    pairs = _exact_int(fields["pairs_checked"], "SP3 continuity pairs checked")
    checked = _exact_int(
        fields["residuals_checked"], "SP3 continuity residuals checked"
    )
    skipped = _exact_int(
        fields["residuals_skipped"], "SP3 continuity residuals skipped"
    )
    if names_untested:
        _validate_untested_samples(fields["untested"], skipped)
    if fields["attested"] is not (not defects and not (names_untested and skipped)):
        raise ValueError("SP3 continuity attestation disagrees with its defects")
    violations_value = fields["violations"]
    if type(violations_value) is not list:
        raise ValueError("SP3 continuity violations must be a list")
    crossing = []
    for index, violation in enumerate(violations_value):
        description = f"SP3 continuity violation {index}"
        violation_fields = _exact_fields(
            violation,
            {
                "defect",
                "from_sources",
                "to_sources",
                "cells",
                "sources",
                "crosses_contributors",
            },
            description,
        )
        defect = _validate_continuity_defect(
            violation_fields["defect"], f"{description} defect"
        )
        for name in ("from_sources", "to_sources", "sources"):
            _validate_possibly_empty_sources(
                violation_fields[name], source_count, f"{description} {name}"
            )
        cells = violation_fields["cells"]
        if type(cells) is not list:
            raise ValueError(f"{description} cells must be a list")
        epochs = []
        stated = []
        written = []
        written_at: dict[float, list[int]] = {}
        for cell_index, cell in enumerate(cells):
            cell_description = f"{description} cell {cell_index}"
            cell_fields = _exact_fields(
                cell, {"epoch_j2000_s", "role", "selection"}, cell_description
            )
            epochs.append(
                _exact_float(cell_fields["epoch_j2000_s"], f"{cell_description} epoch")
            )
            if cell_fields["role"] not in _CONTINUITY_ROLES:
                raise ValueError(f"{cell_description} role is unknown")
            selection = _validate_cell_selection(
                cell_fields["selection"],
                source_count,
                policy,
                f"{cell_description} selection",
            )
            stated.append((epochs[-1], cell_fields["role"]))
            if selection is not None:
                written.append(selection[0])
                written_at[epochs[-1]] = list(selection[0])
        if any(first > second for first, second in zip(epochs, epochs[1:])):
            raise ValueError(f"{description} cells are not in time order")
        # The cells are the records the defect rests on, in time order: the
        # held-out sample and each node of its prediction, both ends of a
        # speed-gated pair, or the repeated epoch.
        if stated != _continuity_defect_cells(defect):
            raise ValueError(f"{description} cells disagree with its defect")
        if defect["kind"] == "speed_bound" and (
            violation_fields["from_sources"]
            != written_at.get(defect["from_j2000_s"], [])
            or violation_fields["to_sources"]
            != written_at.get(defect["to_j2000_s"], [])
        ):
            raise ValueError(f"{description} pair sources disagree with its cells")
        sources = sorted({source for group in written for source in group})
        crosses = any(first != second for first, second in zip(written, written[1:]))
        if violation_fields["sources"] != sources:
            raise ValueError(f"{description} sources disagree with its cells")
        if violation_fields["crosses_contributors"] is not crosses:
            raise ValueError(f"{description} splice flag disagrees with its cells")
        if crosses:
            crossing.append(violation)
    if [item["defect"] for item in violations_value] != defects_value:
        raise ValueError("SP3 continuity violations disagree with the defects")
    if fields["splices"] != crossing:
        raise ValueError("SP3 continuity splices disagree with the violations")
    # What the requested checks allow: with no orbit class and no explicit
    # speed bound no pair is gated and no speed finding exists, and every speed
    # finding states the one requested bound; with no residual tolerance no
    # residual is checked or skipped and no residual finding exists, and every
    # residual finding states a flat one. A tolerance that follows the orbit is
    # its base or more, and not judging a sample for its tolerance or for want of
    # orbit limits happens only with it.
    speed = [defect for defect in defects if defect["kind"] == "speed_bound"]
    residual = [defect for defect in defects if defect["kind"] == "hold_out_residual"]
    # Each finding is on a pair or a sample its check examined.
    if len(speed) > pairs or len(residual) > checked:
        raise ValueError("SP3 continuity findings outnumber what was checked")
    max_speed_m_s = requested.get("max_speed_m_s")
    if max_speed_m_s is not None:
        if any(defect["bound_m_s"] != max_speed_m_s for defect in speed):
            raise ValueError(
                "SP3 continuity speed bound disagrees with the requested bound"
            )
    elif requested["orbit_class"] is None:
        if speed or pairs != 0:
            raise ValueError("SP3 continuity speed gate ran without a request")
    elif speed:
        expected_bound = _core_sp3_orbit_class_speed_bound_m_s(requested["orbit_class"])
        if any(defect["bound_m_s"] != expected_bound for defect in speed):
            raise ValueError(
                "SP3 continuity speed bound disagrees with the orbit class"
            )
    tolerance = requested["residual_tolerance_m"]
    orbit_tolerance = requested.get("orbit_residual_tolerance")
    if orbit_tolerance is not None:
        if any(
            defect["tolerance_m"] < orbit_tolerance["base_m"] for defect in residual
        ):
            raise ValueError("SP3 continuity tolerance disagrees with the request")
        return
    if names_untested and any(
        sample["reason"] in {"tolerance_above_maximum", "no_orbit_limits"}
        for sample in fields["untested"]
    ):
        raise ValueError("SP3 continuity tolerance disagrees with the request")
    if tolerance is None:
        if residual or checked != 0 or skipped != 0:
            raise ValueError("SP3 continuity residual check ran without a request")
    elif any(defect["tolerance_m"] != tolerance for defect in residual):
        raise ValueError("SP3 continuity tolerance disagrees with the request")


def _selected_source(selection: Mapping[str, object]) -> Optional[int]:
    """The one source a validated selection's value came from, or None for a
    combined value."""
    return None if selection["kind"] == "combined" else selection["source"]


def _selection_members(selection: Mapping[str, object]) -> list[int]:
    if selection["kind"] == "single_source":
        return [selection["source"]]
    return list(selection["members"])


def _validate_merge_provenance(
    value: object,
    requested: Optional[str],
    source_count: int,
    policy: Mapping[str, object],
    cells: Sequence[Mapping[str, object]],
    scales: set[str],
) -> None:
    """Present exactly when the policy asked for it, in the mode it asked for.

    Under both modes each source's coverage splits the accepted cells between
    contributed and absent. Under "full" each accepted cell has one entry, in
    the agreement's order, naming as many position and clock members as the
    agreement counts, and the coverage and transitions are what the core
    accumulates from those entries: a source contributes to a cell when it is
    a member of its position or clock selection, is selected when it alone
    supplied the cell's position (or, for a clock-only cell, its clock), and
    a satellite's transitions are its first cell and each change of selected
    source or selection kind, for a reason the change admits."""
    if value is None and requested is None:
        return
    if value is None or requested is None:
        raise ValueError("SP3 provenance record disagrees with the merge policy")
    fields = _exact_fields(
        value, {"mode", "cells", "transitions", "coverage"}, "SP3 provenance"
    )
    if fields["mode"] != requested:
        raise ValueError("SP3 provenance mode disagrees with the merge policy")
    entries = fields["cells"]
    if type(entries) is not list:
        raise ValueError("SP3 provenance cells must be a list")
    if requested == "summary" and entries:
        raise ValueError("summary SP3 provenance carries per-cell entries")
    if requested == "full" and len(entries) != len(cells):
        raise ValueError("SP3 provenance cells disagree with the accepted cells")
    contributed = [0] * source_count
    selected = [0] * source_count
    spans: list[list[tuple[float, float]]] = [[] for _ in range(source_count)]
    accepted_epochs = {_epoch_key(cell) for cell in cells}
    accepted_satellite_epochs = {
        (cell["satellite"], _epoch_key(cell)) for cell in cells
    }
    # Each satellite's previous selection, and the transitions the entries
    # imply: (satellite, epoch, from, to, admissible reasons).
    previous: dict[str, Mapping[str, object]] = {}
    implied: list[tuple[str, tuple[float, float], object, object, set[str]]] = []
    for index, entry in enumerate(entries):
        description = f"SP3 provenance cell {index}"
        entry_fields = _exact_fields(
            entry, {"epoch", "satellite", "position", "clock"}, description
        )
        split = _merge_epoch_split(
            entry_fields["epoch"], f"{description} epoch", scales
        )
        _satellite_key(entry_fields["satellite"])
        position = _validate_cell_selection(
            entry_fields["position"], source_count, policy, f"{description} position"
        )
        clock = _validate_cell_selection(
            entry_fields["clock"], source_count, policy, f"{description} clock"
        )
        agreement = cells[index]
        if (
            entry_fields["satellite"] != agreement["satellite"]
            or split != _epoch_key(agreement)
            or (0 if position is None else position[1]) != agreement["position_members"]
            or (0 if clock is None else clock[1]) != agreement["clock_members"]
        ):
            raise ValueError(f"{description} disagrees with its agreement cell")
        members = set()
        for selection_value in (entry_fields["position"], entry_fields["clock"]):
            if selection_value is not None:
                members.update(_selection_members(selection_value))
        for source in members:
            contributed[source] += 1
            spans[source].append(split)
        current = (
            entry_fields["position"]
            if entry_fields["position"] is not None
            else entry_fields["clock"]
        )
        if current is None:
            raise ValueError(f"{description} names no selection")
        to_source = _selected_source(current)
        if to_source is not None:
            selected[to_source] += 1
        satellite = entry_fields["satellite"]
        before = previous.get(satellite)
        if before is None:
            implied.append((satellite, split, None, to_source, {"sole_availability"}))
        else:
            from_source = _selected_source(before)
            same_kind = before["kind"] == current["kind"]
            if from_source != to_source or not same_kind:
                current_members = _selection_members(current)
                if from_source is None:
                    reasons = {"consensus_change"}
                elif from_source not in current_members:
                    # Not offered this cell, or offered and rejected: the
                    # candidate set that tells them apart is not recorded.
                    reasons = {"sole_availability", "outlier_rejection"}
                elif not same_kind:
                    reasons = {"consensus_change"}
                else:
                    reasons = {"precedence"}
                implied.append((satellite, split, from_source, to_source, reasons))
        previous[satellite] = current
    transitions = fields["transitions"]
    if type(transitions) is not list:
        raise ValueError("SP3 provenance transitions must be a list")
    for index, transition in enumerate(transitions):
        description = f"SP3 provenance transition {index}"
        transition_fields = _exact_fields(
            transition,
            {"satellite", "epoch", "from_source", "to_source", "reason"},
            description,
        )
        _satellite_key(transition_fields["satellite"])
        split = _merge_epoch_split(
            transition_fields["epoch"], f"{description} epoch", scales
        )
        _validate_optional_source_index(
            transition_fields["from_source"], source_count, f"{description} from"
        )
        _validate_optional_source_index(
            transition_fields["to_source"], source_count, f"{description} to"
        )
        if transition_fields["reason"] not in _TRANSITION_REASONS:
            raise ValueError(f"{description} reason is unknown")
        if (transition_fields["satellite"], split) not in accepted_satellite_epochs:
            raise ValueError(f"{description} does not name an accepted cell")
    if requested == "full":
        if len(transitions) != len(implied):
            raise ValueError("SP3 provenance transitions disagree with its cells")
        for transition, (satellite, split, from_source, to_source, reasons) in zip(
            transitions, implied
        ):
            if (
                transition["satellite"] != satellite
                or _merge_epoch_split(
                    transition["epoch"], "SP3 provenance transition epoch", scales
                )
                != split
                or transition["from_source"] != from_source
                or transition["to_source"] != to_source
                or transition["reason"] not in reasons
            ):
                raise ValueError("SP3 provenance transitions disagree with its cells")
    coverage = fields["coverage"]
    if type(coverage) is not list or len(coverage) != source_count:
        raise ValueError("SP3 provenance coverage must list every source")
    for index, entry in enumerate(coverage):
        description = f"SP3 provenance coverage {index}"
        entry_fields = _exact_fields(
            entry,
            {
                "source",
                "cells_contributed",
                "cells_selected",
                "first_epoch",
                "last_epoch",
                "cells_absent",
            },
            description,
        )
        source = entry_fields["source"]
        if type(source) is not int or source != index:
            raise ValueError(f"{description} is out of source order")
        cells_contributed = _exact_int(
            entry_fields["cells_contributed"], f"{description} contributed"
        )
        cells_selected = _exact_int(
            entry_fields["cells_selected"], f"{description} selected"
        )
        cells_absent = _exact_int(entry_fields["cells_absent"], f"{description} absent")
        if (
            cells_contributed + cells_absent != len(cells)
            or cells_selected > cells_contributed
        ):
            raise ValueError(f"{description} counts disagree with the accepted cells")
        first = entry_fields["first_epoch"]
        last = entry_fields["last_epoch"]
        if cells_contributed == 0:
            if first is not None or last is not None:
                raise ValueError(f"{description} names a span it did not cover")
        else:
            first_split = _merge_epoch_split(first, f"{description} first", scales)
            last_split = _merge_epoch_split(last, f"{description} last", scales)
            if (
                first_split > last_split
                or first_split not in accepted_epochs
                or last_split not in accepted_epochs
            ):
                raise ValueError(f"{description} span does not lie on accepted epochs")
        if requested == "full":
            expected_span = (
                (min(spans[index]), max(spans[index])) if spans[index] else None
            )
            stated_span = (
                None
                if cells_contributed == 0
                else (
                    _merge_epoch_split(first, f"{description} first", scales),
                    _merge_epoch_split(last, f"{description} last", scales),
                )
            )
            if (
                cells_contributed != contributed[index]
                or cells_selected != selected[index]
                or stated_span != expected_span
            ):
                raise ValueError(f"{description} disagrees with the provenance cells")


def _validate_merge_audit(
    fields: Mapping[str, object],
    cells: Sequence[Mapping[str, object]],
    source_count: int,
    policy: Mapping[str, object],
) -> list[Mapping[str, object]]:
    """The report schema 3 fields, against the agreement and the policy.

    Returns the split epochs of the merge grid the fields name (omitted epochs,
    withheld and clock-omitted cells, provenance cells and transitions), which
    lie on the grid the merged cells do; a dropped input epoch is off it by
    definition and is not returned."""
    scales: set[str] = set()
    accepted_epochs = {_epoch_key(cell) for cell in cells}
    orbit_keys = {_cell_key(cell) for cell in cells if cell["position_members"] > 0}
    clock_members = {_cell_key(cell): cell["clock_members"] for cell in cells}
    _validate_dropped_input_epochs(
        fields["dropped_input_epochs"], source_count, policy, scales
    )
    omitted = fields["omitted_epochs"]
    if type(omitted) is not list:
        raise ValueError("SP3 omitted epochs must be a list")
    omitted_splits = [
        _merge_epoch_split(epoch, f"SP3 omitted epoch {index}", scales)
        for index, epoch in enumerate(omitted)
    ]
    if not _strictly_ascending(omitted_splits):
        raise ValueError("SP3 omitted epochs are not ordered and unique")
    # An omitted epoch is one at which the merge accepted no cell.
    if not accepted_epochs.isdisjoint(omitted_splits):
        raise ValueError("SP3 omitted epoch holds an accepted cell")
    _validate_arc_withheld(
        fields["arc_withheld"], source_count, policy, orbit_keys, scales
    )
    _validate_clock_omissions(
        fields["clock_omissions"], source_count, policy, clock_members, scales
    )
    _validate_merge_continuity(
        fields["continuity"], policy["verify_continuity"], source_count, policy
    )
    _validate_merge_provenance(
        fields["provenance"], policy["provenance"], source_count, policy, cells, scales
    )
    grid = list(omitted_splits)
    for item in list(fields["arc_withheld"]) + list(fields["clock_omissions"]):
        grid.append(_merge_epoch_split(item["epoch"], "SP3 audited epoch", scales))
    provenance = fields["provenance"]
    if provenance is not None:
        for item in list(provenance["cells"]) + list(provenance["transitions"]):
            grid.append(
                _merge_epoch_split(item["epoch"], "SP3 provenance epoch", scales)
            )
    return [
        {"jd_whole": jd_whole, "jd_fraction": jd_fraction}
        for jd_whole, jd_fraction in grid
    ]


def verify_merge_report(value: Mapping[str, object]) -> bool:
    """Verify a persisted :meth:`MergeReport.to_dict` record with the core.

    Returns ``False`` for incomplete, malformed, internally inconsistent, or
    identity-mismatched reports. Observational acquisition facts are parsed but
    never enter the stable identity. An absent center states the source of its
    failure exactly if it failed, and its reason has to follow from its attempts.
    The attempts do not name the candidate and the report does not name the
    listed sources, so the walk itself is not repeated. The outcome of every
    attempt has to be the one of its failure. Schema 5 records, written without
    the outcome while every rejected attempt ended the walk, schema 4 records, written
    without the source and the attempts, schema 3 records, schema 2 records written
    before the report stated what the merge did not write and its continuity
    and provenance, and schema 1 records written before the merge retained
    clock-only cells, are each checked by the rules their writer followed, and
    each must carry exactly its own fields.
    """
    from sidereon import distribution

    try:
        report = _exact_fields(value, _MERGE_REPORT_FIELDS, "merged-SP3 report")
        schema = report["schema_version"]
        if type(schema) is not int or schema not in _MERGE_REPORT_SCHEMA_VERSIONS:
            raise ValueError("unsupported merged-SP3 report schema version")
        contributors_value = report["contributors"]
        policy_value = report["merge_policy"]
        if type(contributors_value) is not list:
            raise ValueError("contributors must be a list")
        if not isinstance(policy_value, Mapping):
            raise ValueError("merge policy must be a mapping")
        artifacts = []
        contributor_centers = []
        for contributor in contributors_value:
            contributor = _exact_fields(
                contributor, _CONTRIBUTOR_FIELDS, "SP3 contributor"
            )
            artifact_value = contributor["artifact_identity"]
            facts_value = contributor["acquisition_facts"]
            if not isinstance(artifact_value, Mapping) or not isinstance(
                facts_value, Mapping
            ):
                raise ValueError("contributor provenance must be mappings")
            artifact = ArtifactIdentity.from_dict(artifact_value)
            facts = AcquisitionFacts.from_dict(facts_value)
            _report_source_failures(facts_value["attempts"], schema)
            distribution._validate_requested_identity(artifact.requested_identity)
            if not _contributor_matches_catalog(contributor, artifact):
                raise ValueError("contributor fields disagree with artifact identity")
            _validate_contributor_location(artifact, facts)
            artifacts.append(artifact)
            contributor_centers.append(artifact.requested_identity.analysis_center)
        if not artifacts or len(set(contributor_centers)) != len(contributor_centers):
            raise ValueError("contributors must contain unique centers")

        absent_value = report["absent"]
        if type(absent_value) is not list:
            raise ValueError("absent centers must be a list")
        absent_centers = [
            _validate_absent_center(item, schema) for item in absent_value
        ]
        if len(set(absent_centers)) != len(absent_centers):
            raise ValueError("absent centers must be unique")

        requested_centers = report["requested_centers"]
        if type(requested_centers) is not list or any(
            type(center) is not str for center in requested_centers
        ):
            raise ValueError("requested centers must be a list of strings")
        if len(set(requested_centers)) != len(requested_centers):
            raise ValueError("requested centers must be unique")
        for center in requested_centers:
            _center_def(center)
        if set(requested_centers) != set(contributor_centers) | set(absent_centers):
            raise ValueError("contributors and absent centers do not partition request")
        if set(contributor_centers) & set(absent_centers):
            raise ValueError("a center cannot be both contributor and absent")
        order = {center: index for index, center in enumerate(requested_centers)}
        if contributor_centers != sorted(contributor_centers, key=order.__getitem__):
            raise ValueError("contributors are not in request order")
        if absent_centers != sorted(absent_centers, key=order.__getitem__):
            raise ValueError("absent centers are not in request order")

        source_count = _exact_int(report["source_count"], "source count", minimum=1)
        single_product = report["single_product"]
        merged = report["merged"]
        if source_count != len(artifacts):
            raise ValueError("source count disagrees with contributors")
        if type(single_product) is not bool or single_product != (len(artifacts) == 1):
            raise ValueError("single-product flag disagrees with contributors")
        if merged is not True:
            raise ValueError("merged flag must be true")
        options = _merge_options_from_policy(policy_value)
        if policy_value["schema_version"] != _MERGE_POLICY_SCHEMA_FOR_REPORT[schema]:
            raise ValueError("merge policy schema disagrees with the report schema")
        precedence = policy_value["precedence_artifact_sha256"]
        expected_precedence = (
            [artifact.product_sha256 for artifact in artifacts]
            if options.combine.label == "precedence"
            else []
        )
        if precedence != expected_precedence:
            raise ValueError("precedence contributors disagree with contributor order")
        _validate_merge_result(
            report["merge_report"], source_count, policy_value, schema
        )
        identity = sp3_merge_input_identity(artifacts, options)
        return (
            type(report["input_identity_schema_version"]) is int
            and report["input_identity_schema_version"] == identity.schema_version
            and type(report["stable_input_identity"]) is str
            and report["stable_input_identity"] == identity.stable_id
        )
    except (KeyError, TypeError, ValueError, OverflowError, DataError):
        return False


def _continuity_policy_to_dict(continuity: "sidereon.Sp3ContinuityOptions") -> dict:
    """The persisted continuity request. `max_speed_m_s` is written only for an
    explicit speed bound, and `orbit_residual_tolerance` only when the residual is
    judged by it, so the record of the other requests keeps its fields."""
    policy = {
        "orbit_class": continuity.orbit_class,
        "residual_tolerance_m": continuity.residual_tolerance_m,
        "gap_threshold_factor": continuity.gap_threshold_factor,
    }
    if continuity.max_speed_m_s is not None:
        policy["max_speed_m_s"] = continuity.max_speed_m_s
    tolerance = continuity.orbit_residual_tolerance
    if tolerance is not None:

        def limits(entries: Mapping[str, "sidereon.Sp3OrbitLimits"]) -> dict:
            return {
                name: {
                    "min_semi_major_axis_m": entry.min_semi_major_axis_m,
                    "max_eccentricity": entry.max_eccentricity,
                }
                for name, entry in sorted(entries.items())
            }

        policy["orbit_residual_tolerance"] = {
            "base_m": tolerance.base_m,
            "bound_factor": tolerance.bound_factor,
            "maximum_m": tolerance.maximum_m,
            "systems": limits(tolerance.systems),
            "satellites": limits(tolerance.satellites),
            "built_in_limits": tolerance.built_in_limits,
        }
    return policy


def _merge_policy_to_dict(
    merge_options: Optional["sidereon.Sp3MergeOptions"],
    artifacts: Sequence[ArtifactIdentity],
) -> dict:
    options = merge_options or sidereon.Sp3MergeOptions()
    outlier = options.outlier_reject
    combine = options.combine.label
    canonical_frame_sets = sorted(
        sorted(set(labels)) for labels in options.asserted_frame_label_sets
    )
    continuity = options.verify_continuity
    return {
        "schema_version": _MERGE_POLICY_SCHEMA_FOR_REPORT[_MERGE_REPORT_SCHEMA_VERSION],
        "position_tolerance_m": (
            0.0 if options.position_tolerance_m == 0.0 else options.position_tolerance_m
        ),
        "clock_tolerance_s": (
            0.0 if options.clock_tolerance_s == 0.0 else options.clock_tolerance_s
        ),
        "min_agree": options.min_agree,
        "clock_min_common": options.clock_min_common,
        "combine": combine,
        "precedence_scope": options.precedence_scope.label,
        "outlier_reject": (
            None
            if outlier is None
            else {
                "position_tolerance_m": (
                    0.0
                    if outlier.position_tolerance_m == 0.0
                    else outlier.position_tolerance_m
                ),
                "clock_tolerance_s": (
                    0.0
                    if outlier.clock_tolerance_s == 0.0
                    else outlier.clock_tolerance_s
                ),
            }
        ),
        "target_epoch_interval_s": options.target_epoch_interval_s,
        "systems": None if options.systems is None else sorted(set(options.systems)),
        "asserted_frame_label_sets": canonical_frame_sets,
        "helmert": options.helmert,
        "precedence_artifact_sha256": (
            [artifact.product_sha256 for artifact in artifacts]
            if combine == "precedence"
            else []
        ),
        "verify_continuity": (
            None if continuity is None else _continuity_policy_to_dict(continuity)
        ),
        "provenance": (
            None if options.provenance is None else options.provenance.label
        ),
    }


def fetch_merged_sp3(
    target: Union[_dt.date, _dt.datetime],
    centers: Sequence[str],
    *,
    cache_dir: Optional[str] = None,
    offline: bool = False,
    systems: Optional[Sequence[str]] = None,
    epoch_interval_s: Optional[float] = None,
    sample: Optional[str] = None,
    merge_options: Optional["sidereon.Sp3MergeOptions"] = None,
    on_center_error: str = "stop",
    common_issue: Optional[Union[str, int]] = None,
    distributors: Optional[
        Sequence[Union["Distribution", "DistributionSource"]]
    ] = None,
    **fetch_opts,
) -> tuple["sidereon.Sp3", MergeReport]:
    """Fetch SP3 from several centers and merge the available ones.

    ``centers`` are tried in precedence order; a missing or not-yet-published
    center is recorded in the report and does not abort the call. Returns the
    parsed merged :class:`sidereon.Sp3` and a :class:`MergeReport`. Raises
    :class:`NoProducts` when no center contributes and
    :class:`IncompatibleSources` when the fetched sources cannot be combined.
    Ultra-rapid centers probe only officially cataloged dated variants after
    archive misses. A second candidate exists only for an explicitly evidenced
    publication overlap. Pass a complete :class:`Sp3MergeOptions` as
    ``merge_options``; single contributors follow the same merge path.

    ``on_center_error`` says what a center does that fails for another reason
    than an absent product: ``"stop"`` ends the call with its error,
    ``"record"`` lists it in ``report.absent`` with its reason and goes on with
    the other centers (``AbsentCenter.failed`` is then true). A cache that
    cannot be locked, read or written ends the call in both cases: it says
    nothing about a center. ``AbsentCenter.source`` is the source at which the
    center failed, and ``AbsentCenter.attempts`` has every attempt at the center,
    also in the ``reasons`` of :class:`NoProducts` and :class:`NoCommonIssue`.

    ``common_issue`` merges only one issue: the newest that all centers with
    separate issues have (``"all"``), or at least the given number of them. These
    are the ultra-rapid centers and the near-real-time center ``wum_nrt`` with its
    hourly issues. It needs a target with a time. A center without the selected
    issue is absent and does not contribute an older one; centers without separate
    issues are fetched as usual. With ``on_center_error="record"`` a failed
    center leaves the search and ``"all"`` means the remaining ones. Raises
    :class:`NoCommonIssue` when no issue is found. ``cod_ult`` has only the
    ``0000`` issue, and centers with the same issue can still differ in their
    sampling.

    ``distributors`` lists the network sources to ask in order for each
    product, direct archive or NASA CDDIS, as in :func:`fetch`; the report names
    the source that served it. Pass ``earthdata_auth`` for CDDIS. Without the
    list only the direct archive is asked, and ``earthdata_auth`` raises
    ``ValueError``. One login at CDDIS serves all centers and candidates of a call;
    its cookies are kept in memory until the call ends.

    A center can have several candidates, such as the issues of an ultra-rapid
    center from the newest to the oldest. The walk over them:

    - The sources are asked for a candidate in their order. If an archive answers that
      it does not have the candidate and no source gives it, the walk goes on to the
      next candidate, also if another source failed. An older product is then returned,
      and the failure stands in the attempts of the report. ``SourceFailure.outcome``
      names what each attempt was: ``not_published`` for this answer.
    - A source that failed with its login or was unavailable (timeout, no connection,
      HTTP status 408, 429 or 5xx) is not asked again in the walk of this center. No
      entry says so for the later candidates. For them the source counts as failed.
    - The walk of another center does not ask the host of an unavailable source again
      either. It takes the product from the cache, or else has the failure of that host
      as its own attempt. It logs in again after a failed login.
    - If no archive answers that it does not have the candidate, the walk ends. This
      includes the failure of an only source and a candidate that no source carries.
      Without network access the walk goes on if the cache lacks the candidate and no
      source failed.
    - A rejected attempt is a wrong checksum or content, a refused redirect, a final
      refusal of an FTP server, or any other HTTP status except 410. If an earlier
      source answered that it does not have the candidate, or its cache lacks it
      without network access, the walk goes on to the next candidate and asks both
      sources there. Otherwise it ends at once, and this failure is its result.
    - A cache that cannot be read or written, also a damaged entry, ends the fetch.
    - Otherwise, if no candidate gives a product, the result is the first failure. The
      product is absent only if no source failed.

    A ``precedence_scope`` of satellite arcs or an ``outlier_reject`` in
    ``merge_options`` that do not combine by precedence raises ``ValueError``, as
    every other option that no merge takes, before the first download. An
    ``epoch_interval_s`` that no merge takes raises it before the first download, and
    :class:`Sp3MergeOptions` refuses its values when it is made.
    """
    from sidereon import distribution

    _check_earthdata_auth(fetch_opts.get("earthdata_auth"), distributors)
    if merge_options is not None:
        _sidereon._check_sp3_merge_options(merge_options)
    if merge_options is not None and (
        systems is not None or epoch_interval_s is not None
    ):
        raise UnsupportedProduct(
            "merge_options cannot be combined with systems or epoch_interval_s"
        )
    options = merge_options or _merge_options(systems, epoch_interval_s)
    if on_center_error not in ("stop", "record"):
        raise UnsupportedProduct(
            f"on_center_error must be 'stop' or 'record', got {on_center_error!r}"
        )
    if common_issue is not None:
        if common_issue != "all" and type(common_issue) is not int:
            raise UnsupportedProduct(
                f"common_issue must be 'all' or a number, got {common_issue!r}"
            )
        if type(common_issue) is int and common_issue < 1:
            raise UnsupportedProduct("common_issue must be at least one")
        if not isinstance(target, _dt.datetime):
            raise UnsupportedProduct("common_issue needs a target with a time")
    if not isinstance(centers, (list, tuple)):
        raise UnsupportedProduct("centers must be a list of center codes")
    if len(set(centers)) != len(centers):
        raise UnsupportedProduct("centers must not contain duplicates")

    # Validate every center and its SP3 capability before any cache or network
    # acquisition. A known non-SP3 center is caller configuration, not absence.
    for center in centers:
        if "sp3" not in _center_def(center)["products"]:
            raise UnsupportedProduct(f"{center} does not serve sp3")

    fetch_kwargs = dict(cache_dir=cache_dir, offline=offline, **fetch_opts)
    if "max_compressed_bytes" in fetch_kwargs:
        fetch_kwargs["max_archive_bytes"] = fetch_kwargs.pop("max_compressed_bytes")
    if "max_decompressed_bytes" in fetch_kwargs:
        fetch_kwargs["max_product_bytes"] = fetch_kwargs.pop("max_decompressed_bytes")
    if distributors is not None:
        fetch_kwargs["distributors"] = distributors
    record_failure = on_center_error == "record"
    # One login for all centers and candidates of this call.
    login_session = distribution._LoginSession()
    login_session.skips_dead_hosts = True
    by_issue: dict[str, tuple] = {}
    if common_issue is not None and isinstance(target, _dt.datetime):
        by_issue = _fetch_common_issue(
            target,
            centers,
            sample,
            common_issue if isinstance(common_issue, int) else None,
            fetch_kwargs,
            record_failure,
            login_session,
        )
    results = [
        by_issue.get(center)
        or _fetch_center_sp3(
            center, target, sample, fetch_kwargs, record_failure, login_session
        )
        for center in centers
    ]

    contributors = [r for r in results if r[0] == "ok"]
    absent = [r[1] for r in results if r[0] == "absent"]

    if not contributors:
        raise NoProducts(absent)

    sources = [c[2] for c in contributors]
    try:
        merged, merge_report = sidereon.merge_sp3(sources, options)
    except sidereon.SidereonError as exc:
        raise IncompatibleSources([c[1].center for c in contributors], exc) from exc

    artifact_identities = []
    for contributor in contributors:
        artifact_identity = contributor[1].artifact_identity
        if artifact_identity is None:  # pragma: no cover - internal invariant
            raise UnsupportedProduct("SP3 contributor provenance is incomplete")
        artifact_identities.append(artifact_identity)
    input_identity_schema_version, stable_input_identity = sp3_merge_input_identity(
        artifact_identities, options
    )
    report = MergeReport(
        contributors=[c[1] for c in contributors],
        absent=absent,
        source_count=len(contributors),
        single_product=len(contributors) == 1,
        merged=True,
        requested_centers=list(centers),
        merge_report=merge_report,
        stable_input_identity=stable_input_identity,
        input_identity_schema_version=input_identity_schema_version,
        merge_policy=_merge_policy_to_dict(options, artifact_identities),
    )
    return merged, report


def _merge_options(
    systems: Optional[Sequence[str]], epoch_interval_s: Optional[float]
) -> Optional["sidereon.Sp3MergeOptions"]:
    if systems is None and epoch_interval_s is None:
        return None
    kwargs: dict = {}
    if systems is not None:
        kwargs["systems"] = list(systems)
    if epoch_interval_s is not None:
        kwargs["target_epoch_interval_s"] = epoch_interval_s
    return sidereon.Sp3MergeOptions(**kwargs)


def write_sp3(sp3: "sidereon.Sp3", path: str, *, gzip: bool = False) -> str:
    """Write an SP3 product to ``path`` atomically, the inverse of fetch.

    Pass ``gzip=True`` to gzip-compress the output (pair it with a ``.gz``
    extension on ``path``). Returns the written path. Raises
    :class:`sidereon.Sp3WriteError` before anything is written when a product
    holds record values finer than SP3 columns; ``detail`` names the value.
    Merges from column-grid inputs keep records on that grid, including means.
    Higher-precision records can still require :func:`write_sp3_with_rounding`;
    products whose accuracy sigmas need conservative increases under their
    output bases
    can use :func:`write_sp3_with_accuracy_rounding`.
    """
    data = sp3.to_sp3_string().encode("ascii")
    if gzip:
        data = _gzip.compress(data)
    directory = _os.path.dirname(_os.path.abspath(path))
    _ensure_dir(directory)
    tmp = _write_temp(directory, data)
    try:
        _os.replace(tmp, path)
    except OSError as exc:
        _silent_remove(tmp)
        raise CacheNotWritable(f"cannot write {path}: {exc}") from exc
    return path


def write_sp3_with_rounding(
    sp3: "sidereon.Sp3", path: str, *, gzip: bool = False
) -> tuple[str, "sidereon.Sp3RoundingReport"]:
    """Write rounded SP3 record values atomically and return ``(path, report)``.

    Header fields and epochs retain the exact checks of the strict writer. The
    immutable report gives maximum absolute changes in SI units for each field.
    """
    text, report = sp3.to_sp3_string_with_rounding()
    data = text.encode("ascii")
    if gzip:
        data = _gzip.compress(data)
    directory = _os.path.dirname(_os.path.abspath(path))
    _ensure_dir(directory)
    tmp = _write_temp(directory, data)
    try:
        _os.replace(tmp, path)
    except OSError as exc:
        _silent_remove(tmp)
        raise CacheNotWritable(f"cannot write {path}: {exc}") from exc
    return path, report


def write_sp3_with_accuracy_rounding(
    sp3: "sidereon.Sp3",
    path: str,
    *,
    policy: "sidereon.Sp3AccuracyRoundingPolicy",
    gzip: bool = False,
) -> tuple[str, "sidereon.Sp3DetailedRoundingReport"]:
    """Write with the required accuracy-sigma policy, atomically.

    The conservative policy rounds record values and raises encoded finite
    accuracy standard deviations only as much as the SP3 columns require.
    Returns ``(path, detailed_report)``. No file is replaced if serialization
    fails.
    """
    text, report = sp3.to_sp3_string_with_accuracy_rounding(policy)
    data = text.encode("ascii")
    if gzip:
        data = _gzip.compress(data)
    directory = _os.path.dirname(_os.path.abspath(path))
    _ensure_dir(directory)
    tmp = _write_temp(directory, data)
    try:
        _os.replace(tmp, path)
    except OSError as exc:
        _silent_remove(tmp)
        raise CacheNotWritable(f"cannot write {path}: {exc}") from exc
    return path, report


def fetch_merged_sp3_file(
    target: Union[_dt.date, _dt.datetime],
    centers: Sequence[str],
    path: str,
    *,
    gzip: bool = False,
    return_report: bool = False,
    cache_dir: Optional[str] = None,
    offline: bool = False,
    systems: Optional[Sequence[str]] = None,
    epoch_interval_s: Optional[float] = None,
    sample: Optional[str] = None,
    merge_options: Optional["sidereon.Sp3MergeOptions"] = None,
    **fetch_opts,
) -> Union[str, tuple[str, MergeReport]]:
    """Fetch the merged SP3 from several centers and persist it to ``path``.

    Composes :func:`fetch_merged_sp3` with :func:`write_sp3`. Returns the written
    path by default. Pass ``return_report=True`` to receive ``(path, report)``
    and retain the exact contributor provenance and stable input identity.
    Nothing is written if the fetch/merge step raises, or if the merged product
    cannot be written as SP3 text (:class:`sidereon.Sp3WriteError`). When
    contributors are on the SP3 column grid, merge results stay on that grid,
    including means, medians and clock-datum adjustments. Higher-precision
    contributor values can still require :func:`write_sp3_with_rounding` or
    :func:`write_sp3_with_accuracy_rounding` when accuracy columns need
    conservative increases;
    ``detail`` on a strict-writer exception names the value. The other options,
    also ``on_center_error``, ``common_issue`` and ``distributors``, are those of
    :func:`fetch_merged_sp3`.
    """
    merged, report = fetch_merged_sp3(
        target,
        centers,
        cache_dir=cache_dir,
        offline=offline,
        systems=systems,
        epoch_interval_s=epoch_interval_s,
        sample=sample,
        merge_options=merge_options,
        **fetch_opts,
    )
    written = write_sp3(merged, path, gzip=gzip)
    if return_report:
        return written, report
    return written


def __getattr__(name: str):
    """Lazily expose exact-distribution APIs without an import cycle."""
    if name in _DISTRIBUTION_EXPORTS:
        from sidereon import distribution

        return getattr(distribution, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class EarthOrientationProduct(str, Enum):
    """IERS, USNO, and IANA Earth-orientation and leap-second products."""

    FINALS2000A_ALL = "finals2000a_all"
    FINALS2000A_DAILY = "finals2000a_daily"
    FINALS_ALL = "finals_all"
    EOP_20_C04 = "eop_20_c04"
    EOP_14_C04 = "eop_14_c04"
    IERS_LEAP_SECONDS_LIST = "iers_leap_seconds_list"
    IANA_LEAP_SECONDS_LIST = "iana_leap_seconds_list"
    IERS_LEAP_SECOND_DAT = "iers_leap_second_dat"
    USNO_TAI_UTC_DAT = "usno_tai_utc_dat"


def _earth_orientation_catalog_error(exc: ValueError) -> DataError:
    return _copy_catalog_detail(UnsupportedProduct(str(exc)), exc)


def earth_orientation_filename(product: EarthOrientationProduct | str) -> str:
    """Return the catalog filename for an Earth-orientation product."""
    try:
        return _earth_orientation_filename(product)
    except ValueError as exc:
        raise _earth_orientation_catalog_error(exc) from None


def earth_orientation_archive_url(product: EarthOrientationProduct | str) -> str:
    """Return the catalog archive url for an Earth-orientation product."""
    try:
        return _earth_orientation_archive_url(product)
    except ValueError as exc:
        raise _earth_orientation_catalog_error(exc) from None


def earth_orientation_cache_relpath(product: EarthOrientationProduct | str) -> str:
    """Return the catalog cache relpath for an Earth-orientation product."""
    try:
        return _earth_orientation_cache_relpath(product)
    except ValueError as exc:
        raise _earth_orientation_catalog_error(exc) from None
