"""Atomic exact-product cache transactions.

The cache binds a complete distributor-independent product identity, the
resolved distribution source, and SHA-256 digests and lengths for validated
product, distributor archive, and provenance bytes. Native publication uses a
bounded cross-process lock and one atomic reader-visible commit marker.

Transport and product-format validation remain caller responsibilities. A
cache hit returns authenticated bytes; callers must still parse the product
and interpret the authenticated provenance before use.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Iterator, Optional, Union

from ._exact_cache import (
    CONTROL_DIRECTORY,
    LOCK_TIMEOUT_S,
    CacheCommit,
    CacheFiles,
    CacheFormatError,
    CacheLockTimeout,
    CacheOwnershipLost,
    CacheSingleFlightTimeout,
    ExactCacheFlight,
    ExactCacheOwner,
    PruneItem,
    PruneReport,
    PruneUntouched,
    SingleFlightOptions,
    build_commit_record,
    committed_files,
    identity_sha256,
    prune,
    verify_commit_record,
)
from ._exact_cache import (
    ExactCache as _ExactCache,
)
from ._exact_cache import (
    open_single_flight as _open_single_flight,
)


class ExactProductCache(_ExactCache):
    """One lock-owning native exact-product cache transaction."""

    def __init__(
        self, path: Path, identity, source, timeout_s: float = LOCK_TIMEOUT_S
    ) -> None:
        super().__init__(path, identity, source, timeout_s)


@contextlib.contextmanager
def entry_lock(
    path: Path, identity, source, timeout_s: float = LOCK_TIMEOUT_S
) -> Iterator[ExactProductCache]:
    """Hold the bounded cross-process writer lock for one exact cache entry."""
    cache = ExactProductCache(path, identity, source, timeout_s)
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
    with _open_single_flight(path, identity, source, options) as opened:
        yield opened


def read(path: Path, identity, source) -> Optional[CacheFiles]:
    """Read a complete digest-verified entry without taking the writer lock."""
    return committed_files(path, identity, source)


__all__ = [
    "CONTROL_DIRECTORY",
    "CacheCommit",
    "CacheFiles",
    "CacheFormatError",
    "CacheLockTimeout",
    "CacheOwnershipLost",
    "CacheSingleFlightTimeout",
    "ExactCacheFlight",
    "ExactCacheOwner",
    "ExactProductCache",
    "PruneItem",
    "PruneReport",
    "PruneUntouched",
    "SingleFlightOptions",
    "build_commit_record",
    "entry_lock",
    "identity_sha256",
    "open_single_flight",
    "prune",
    "read",
    "verify_commit_record",
]
