"""Python adapter for the shared native exact-product cache contract."""

from __future__ import annotations

import contextlib
import datetime
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Union

from . import _sidereon  # type: ignore[attr-defined]

CONTROL_DIRECTORY = _sidereon._EXACT_CACHE_CONTROL_DIRECTORY
LOCK_TIMEOUT_S: float = _sidereon._EXACT_CACHE_LOCK_TIMEOUT_S
_TIMING_S: tuple[float, float, float, float] = (
    _sidereon._EXACT_CACHE_SINGLE_FLIGHT_TIMING_S
)


class CacheLockTimeout(OSError):
    """The per-entry cross-process cache lock was not acquired in time."""


class CacheSingleFlightTimeout(CacheLockTimeout):
    """A live single-flight owner did not publish within the bounded wait."""


class CacheOwnershipLost(OSError):
    """The owner of a single-flight cache miss lost it before it published."""


class CacheFormatError(OSError):
    """The shared atomic cache commit or immutable entry is invalid."""


@dataclass(frozen=True)
class CacheFiles:
    """Paths and authenticated bytes from one immutable transaction."""

    product: Path
    archive: Path
    provenance: Path
    entry_id: str
    product_bytes: bytes
    archive_bytes: bytes
    provenance_bytes: bytes


@dataclass(frozen=True)
class SingleFlightOptions:
    """Bounded timing policy for exact-cache single-flight coordination.

    ``wait_timeout_s=0`` is for :class:`ExactCacheFlight` only: its first poll then
    does not ask to wait."""

    poll_interval_s: float = _TIMING_S[0]
    heartbeat_interval_s: float = _TIMING_S[1]
    liveness_timeout_s: float = _TIMING_S[2]
    wait_timeout_s: float = _TIMING_S[3]

    def __post_init__(self) -> None:
        values = (
            ("poll_interval_s", self.poll_interval_s),
            ("heartbeat_interval_s", self.heartbeat_interval_s),
            ("liveness_timeout_s", self.liveness_timeout_s),
            ("wait_timeout_s", self.wait_timeout_s),
        )
        for name, value in values:
            if (
                not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                or (value == 0 and name != "wait_timeout_s")
            ):
                allowed = "not negative" if name == "wait_timeout_s" else "positive"
                raise ValueError(f"{name} must be finite and {allowed}")
        if self.heartbeat_interval_s >= self.liveness_timeout_s:
            raise ValueError(
                "heartbeat_interval_s must be shorter than liveness_timeout_s"
            )

    def _timing_s(self) -> tuple[float, float, float, float]:
        return (
            float(self.poll_interval_s),
            float(self.heartbeat_interval_s),
            float(self.liveness_timeout_s),
            float(self.wait_timeout_s),
        )


def identity_json(identity) -> str:
    return json.dumps(identity.to_dict(), sort_keys=True, separators=(",", ":"))


def validate_identity(identity) -> None:
    """Validate a complete product identity with the shared Rust catalog."""
    _sidereon.data_validate_product_identity(identity_json(identity))


def _files(value) -> CacheFiles:
    (
        product,
        archive,
        provenance,
        entry_id,
        product_bytes,
        archive_bytes,
        provenance_bytes,
    ) = value
    return CacheFiles(
        product=Path(product),
        archive=Path(archive),
        provenance=Path(provenance),
        entry_id=entry_id,
        product_bytes=bytes(product_bytes),
        archive_bytes=bytes(archive_bytes),
        provenance_bytes=bytes(provenance_bytes),
    )


class ExactCache:
    """Lock-owning adapter over the common Rust cache implementation."""

    def __init__(self, path: Path, identity, source, timeout_s: float) -> None:
        if (
            not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s < 0
        ):
            raise ValueError("cache lock timeout must be finite and non-negative")
        try:
            self._native = _sidereon._ExactProductCache(
                str(path), identity_json(identity), source.value, float(timeout_s)
            )
        except TimeoutError as error:
            raise CacheLockTimeout(str(error)) from None

    def committed_files(self) -> Optional[CacheFiles]:
        try:
            value = self._native.read()
        except OSError as error:
            raise CacheFormatError(str(error)) from None
        return None if value is None else _files(value)

    def publish(self, product: bytes, archive: bytes, provenance: bytes) -> CacheFiles:
        return _files(self._native.publish(product, archive, provenance))

    def cleanup_abandoned(self) -> None:
        self._native.cleanup_abandoned()

    def close(self) -> None:
        self._native.close()


class ExactCacheOwner:
    """Exclusive right to fetch and publish one single-flight cache miss."""

    def __init__(self, native) -> None:
        self._native = native

    def heartbeat(self) -> None:
        try:
            self._native.heartbeat()
        except _sidereon._ExactCacheOwnershipLost as error:
            raise CacheOwnershipLost(str(error)) from None

    def publish(self, product: bytes, archive: bytes, provenance: bytes) -> CacheFiles:
        try:
            return _files(self._native.publish(product, archive, provenance))
        except _sidereon._ExactCacheOwnershipLost as error:
            raise CacheOwnershipLost(str(error)) from None

    def close(self) -> None:
        self._native.close()


class ExactCacheFlight:
    """Single-flight open that never sleeps, for callers with a scheduler of their own.

    The protocol is that of :func:`open_single_flight`. ``replace_entry`` names a
    committed entry, by its ``entry_id``, that the caller read and refused; it counts
    as a miss. With ``replace_unreadable`` so does an entry that cannot be read or
    verified, which otherwise raises.
    """

    def __init__(
        self,
        path: Path,
        identity,
        source,
        options: Optional[SingleFlightOptions] = None,
        *,
        replace_entry: Optional[str] = None,
        replace_unreadable: bool = False,
    ) -> None:
        timing = SingleFlightOptions() if options is None else options
        self._native = _sidereon._ExactCacheFlight(
            str(path),
            identity_json(identity),
            source.value,
            timing._timing_s(),
            replace_entry,
            replace_unreadable,
        )

    def poll(self) -> Union[CacheFiles, ExactCacheOwner, float]:
        """Return a hit, the owner of a miss, or the seconds until the next poll.

        The caller has to fetch and publish with an owner, or close it. Raises
        :class:`CacheSingleFlightTimeout` when the total wait is over.
        """
        try:
            hit, owner, wait_s = self._native.poll()
        except TimeoutError as error:
            raise CacheSingleFlightTimeout(str(error)) from None
        if hit is not None:
            return _files(hit)
        return wait_s if owner is None else ExactCacheOwner(owner)


@dataclass(frozen=True)
class PruneItem:
    """One entry that a prune selected.

    ``reason`` is ``"age"``, ``"total_size"`` or ``"abandoned"``. ``action`` is
    ``"retired"``, ``"removed"``, ``"skipped_locked"``, ``"skipped_in_flight"``,
    ``"skipped_changed"`` or ``"failed"``. ``committed_at`` is ``None`` for an entry
    that is not committed, ``detail`` the error of a failed operation.
    """

    relative_path: str
    source: str
    bytes: int
    committed_at: Optional[datetime.datetime]
    reason: str
    action: str
    detail: Optional[str]


@dataclass(frozen=True)
class PruneUntouched:
    """A path below the cache layout that a prune leaves alone, and why."""

    relative_path: str
    detail: str


@dataclass(frozen=True)
class PruneReport:
    """What :func:`prune` did, or would do with ``dry_run``.

    ``bytes_before`` and ``bytes_after`` count committed entries, ``bytes_retired``
    those this call retired, ``bytes_removed`` what it deleted from disk.
    ``bytes_over_limit`` remains because entries were skipped or failed.
    ``bytes_uncommitted`` is on disk in entries that are not committed; a later prune
    deletes them.
    """

    dry_run: bool
    entries_seen: int
    bytes_before: int
    bytes_after: int
    bytes_retired: int
    bytes_removed: int
    bytes_over_limit: int
    bytes_uncommitted: int
    items: tuple[PruneItem, ...]
    untouched: tuple[PruneUntouched, ...]


def prune(
    cache_dir: Optional[Union[str, os.PathLike[str]]] = None,
    *,
    max_age_s: Optional[float] = None,
    max_total_bytes: Optional[int] = None,
    path_grace_s: float = _sidereon._EXACT_CACHE_PATH_GRACE_S,
    dry_run: bool = False,
) -> PruneReport:
    """Remove committed entries of the exact-product cache by age and total size.

    ``cache_dir`` is that of the fetch functions. Entries committed at least
    ``max_age_s`` ago are selected, then the oldest until the rest has at most
    ``max_total_bytes``; without either limit the call raises ``ValueError``. A
    selected entry is retired: new opens miss, and its files stay for
    ``path_grace_s``, one hour by default, for callers that hold only their path. The
    first prune after that time deletes them. Entries that are locked or being
    fetched are skipped. ``dry_run`` makes the same selection and changes nothing.
    """
    if cache_dir is None:
        from . import data

        cache_dir = data.default_cache_dir()
    counts, items, untouched = _sidereon.data_exact_cache_prune(
        os.fspath(cache_dir), max_age_s, max_total_bytes, path_grace_s, dry_run
    )
    seen, before, after, retired, removed, over_limit, uncommitted = counts
    return PruneReport(
        dry_run=dry_run,
        entries_seen=seen,
        bytes_before=before,
        bytes_after=after,
        bytes_retired=retired,
        bytes_removed=removed,
        bytes_over_limit=over_limit,
        bytes_uncommitted=uncommitted,
        items=tuple(PruneItem(*item) for item in items),
        untouched=tuple(PruneUntouched(*path) for path in untouched),
    )


@contextlib.contextmanager
def entry_lock(path: Path, identity, source, timeout_s: float) -> Iterator[ExactCache]:
    """Hold the common bounded cross-process lock for one exact cache entry."""
    cache = ExactCache(path, identity, source, timeout_s)
    try:
        yield cache
    finally:
        cache.close()


@contextlib.contextmanager
def open_single_flight(
    path: Path,
    identity,
    source,
    options: Optional[SingleFlightOptions] = None,
) -> Iterator[Union[CacheFiles, ExactCacheOwner]]:
    """Return a verified hit or hold ownership of one cache miss."""
    timing = SingleFlightOptions() if options is None else options
    try:
        hit, native_owner = _sidereon.data_exact_cache_open_single_flight(
            str(path),
            identity_json(identity),
            source.value,
            timing._timing_s(),
        )
    except TimeoutError as error:
        raise CacheSingleFlightTimeout(str(error)) from None
    if hit is not None:
        if native_owner is not None:  # pragma: no cover - native enum invariant
            raise RuntimeError("single-flight open returned both hit and owner")
        yield _files(hit)
        return
    if native_owner is None:  # pragma: no cover - native enum invariant
        raise RuntimeError("single-flight open returned neither hit nor owner")
    owner = ExactCacheOwner(native_owner)
    try:
        yield owner
    finally:
        owner.close()


def committed_files(path: Path, identity, source) -> Optional[CacheFiles]:
    """Read a committed immutable entry without waiting for a writer lock."""
    try:
        value = _sidereon.data_exact_cache_read(
            str(path), identity_json(identity), source.value
        )
    except OSError as error:
        raise CacheFormatError(str(error)) from None
    return None if value is None else _files(value)


@dataclass(frozen=True)
class CacheCommit:
    """What a verified commit record binds.

    The entry, the digest of the product identity, the distribution source, and SHA-256
    and length of product, archive and provenance.
    """

    entry_id: str
    identity_sha256: str
    source: str
    product_sha256: str
    product_byte_length: int
    archive_sha256: str
    archive_byte_length: int
    provenance_sha256: str
    provenance_byte_length: int


def identity_sha256(identity) -> str:
    """The SHA-256 that binds every field of a product identity."""
    return _sidereon._exact_cache_identity_sha256(identity_json(identity))


def build_commit_record(
    identity, source, entry_id: str, product: bytes, archive: bytes, provenance: bytes
) -> bytes:
    """The commit record of an entry, for a store of the caller.

    ``entry_id`` names an entry that was never used: 32 lower-case hexadecimal digits,
    such as ``secrets.token_hex(16)``. Store the three contents under it first, and then
    replace the commit marker by the record in one step. :class:`ExactProductCache` does
    this in a directory.
    """
    return _sidereon._exact_cache_build_commit_record(
        identity_json(identity), source.value, entry_id, product, archive, provenance
    )


def verify_commit_record(
    identity, source, record: bytes, product: bytes, archive: bytes, provenance: bytes
) -> CacheCommit:
    """Check that a commit record binds these contents to ``identity`` and ``source``.

    Raises :class:`CacheFormatError` if it does not. The provenance is then that of the
    entry, but its content is not read: the caller compares the identities in it.
    """
    try:
        entry_id, identity_digest, code, digests = (
            _sidereon._exact_cache_verify_commit_record(
                identity_json(identity),
                source.value,
                record,
                product,
                archive,
                provenance,
            )
        )
    except OSError as error:
        raise CacheFormatError(str(error)) from None
    return CacheCommit(
        entry_id, identity_digest, code, *digests[0], *digests[1], *digests[2]
    )
