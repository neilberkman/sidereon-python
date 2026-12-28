import datetime
import os
from dataclasses import dataclass
from pathlib import Path
from typing import ContextManager, Literal

from .distribution import DistributionSource, ProductIdentity

CONTROL_DIRECTORY: str
LOCK_TIMEOUT_S: float

class CacheLockTimeout(OSError): ...
class CacheSingleFlightTimeout(CacheLockTimeout): ...
class CacheOwnershipLost(OSError): ...
class CacheFormatError(OSError): ...

class CacheFiles:
    product: Path
    archive: Path
    provenance: Path
    entry_id: str
    product_bytes: bytes
    archive_bytes: bytes
    provenance_bytes: bytes

class SingleFlightOptions:
    poll_interval_s: float
    heartbeat_interval_s: float
    liveness_timeout_s: float
    wait_timeout_s: float
    def __init__(
        self,
        poll_interval_s: float = ...,
        heartbeat_interval_s: float = ...,
        liveness_timeout_s: float = ...,
        wait_timeout_s: float = ...,
    ) -> None: ...

class ExactCacheOwner:
    def heartbeat(self) -> None: ...
    def publish(
        self, product: bytes, archive: bytes, provenance: bytes
    ) -> CacheFiles: ...
    def close(self) -> None: ...

class ExactCacheFlight:
    def __init__(
        self,
        path: Path,
        identity: ProductIdentity,
        source: DistributionSource,
        options: SingleFlightOptions | None = ...,
        *,
        replace_entry: str | None = ...,
        replace_unreadable: bool = ...,
    ) -> None: ...
    def poll(self) -> CacheFiles | ExactCacheOwner | float: ...

class PruneItem:
    relative_path: str
    source: str
    bytes: int
    committed_at: datetime.datetime | None
    reason: Literal["age", "total_size", "abandoned"]
    action: Literal[
        "retired",
        "removed",
        "skipped_locked",
        "skipped_in_flight",
        "skipped_changed",
        "failed",
    ]
    detail: str | None

class PruneUntouched:
    relative_path: str
    detail: str

class PruneReport:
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
    cache_dir: str | os.PathLike[str] | None = ...,
    *,
    max_age_s: float | None = ...,
    max_total_bytes: int | None = ...,
    path_grace_s: float = ...,
    dry_run: bool = ...,
) -> PruneReport: ...

class ExactProductCache:
    def __init__(
        self,
        path: Path,
        identity: ProductIdentity,
        source: DistributionSource,
        timeout_s: float = ...,
    ) -> None: ...
    def committed_files(self) -> CacheFiles | None: ...
    def publish(
        self, product: bytes, archive: bytes, provenance: bytes
    ) -> CacheFiles: ...
    def cleanup_abandoned(self) -> None: ...
    def close(self) -> None: ...

def entry_lock(
    path: Path,
    identity: ProductIdentity,
    source: DistributionSource,
    timeout_s: float = ...,
) -> ContextManager[ExactProductCache]: ...
def open_single_flight(
    path: Path,
    identity: ProductIdentity,
    source: DistributionSource,
    options: SingleFlightOptions | None = ...,
) -> ContextManager[CacheFiles | ExactCacheOwner]: ...
def read(
    path: Path, identity: ProductIdentity, source: DistributionSource
) -> CacheFiles | None: ...

@dataclass(frozen=True)
class CacheCommit:
    entry_id: str
    identity_sha256: str
    source: str
    product_sha256: str
    product_byte_length: int
    archive_sha256: str
    archive_byte_length: int
    provenance_sha256: str
    provenance_byte_length: int

def identity_sha256(identity: ProductIdentity) -> str: ...
def build_commit_record(
    identity: ProductIdentity,
    source: DistributionSource,
    entry_id: str,
    product: bytes,
    archive: bytes,
    provenance: bytes,
) -> bytes: ...
def verify_commit_record(
    identity: ProductIdentity,
    source: DistributionSource,
    record: bytes,
    product: bytes,
    archive: bytes,
    provenance: bytes,
) -> CacheCommit: ...
