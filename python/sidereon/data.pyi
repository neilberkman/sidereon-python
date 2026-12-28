"""Type stubs for the optional GNSS data-provisioning layer."""

import datetime as _dt
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Iterator, Literal, Mapping, Optional, Sequence, Union

import sidereon
from sidereon.distribution import (
    AcquiredProduct as AcquiredProduct,
)
from sidereon.distribution import (
    AcquisitionError as AcquisitionError,
)
from sidereon.distribution import (
    AcquisitionProvenance as AcquisitionProvenance,
)
from sidereon.distribution import (
    AllDistributorsFailed as AllDistributorsFailed,
)
from sidereon.distribution import (
    AuthenticationFailed as AuthenticationFailed,
)
from sidereon.distribution import (
    AuthenticationRequired as AuthenticationRequired,
)
from sidereon.distribution import (
    AuthorizationDenied as AuthorizationDenied,
)
from sidereon.distribution import (
    CacheReadFailure as CacheReadFailure,
)
from sidereon.distribution import (
    CacheWriteFailure as CacheWriteFailure,
)
from sidereon.distribution import (
    ContentLengthMismatch as ContentLengthMismatch,
)
from sidereon.distribution import (
    DecompressionFailure as DecompressionFailure,
)
from sidereon.distribution import (
    Distribution as Distribution,
)
from sidereon.distribution import (
    DistributionSource as DistributionSource,
)
from sidereon.distribution import (
    EarthdataAuth as EarthdataAuth,
)
from sidereon.distribution import (
    ErrorDocument as ErrorDocument,
)
from sidereon.distribution import (
    ExactProductSetError as ExactProductSetError,
)
from sidereon.distribution import (
    FailureDescription as FailureDescription,
)
from sidereon.distribution import (
    HttpAcquisitionError as HttpAcquisitionError,
)
from sidereon.distribution import (
    HttpStatusFailure as HttpStatusFailure,
)
from sidereon.distribution import (
    InvalidContentType as InvalidContentType,
)
from sidereon.distribution import (
    MalformedUrl as MalformedUrl,
)
from sidereon.distribution import (
    ProductIdentity as ProductIdentity,
)
from sidereon.distribution import (
    ProductNotPublished as ProductNotPublished,
)
from sidereon.distribution import (
    ProductRequest as ProductRequest,
)
from sidereon.distribution import (
    ProductValidationFailure as ProductValidationFailure,
)
from sidereon.distribution import (
    RedirectPolicyFailure as RedirectPolicyFailure,
)
from sidereon.distribution import (
    RetiredEndpoint as RetiredEndpoint,
)
from sidereon.distribution import (
    SourceFailure as SourceFailure,
)
from sidereon.distribution import (
    TransportFailure as TransportFailure,
)
from sidereon.distribution import (
    UnsupportedDistribution as UnsupportedDistribution,
)
from sidereon.distribution import (
    acquire as acquire,
)
from sidereon.distribution import (
    cache_layout_root as cache_layout_root,
)
from sidereon.distribution import (
    cache_path as cache_path,
)
from sidereon.distribution import (
    cddis_url as cddis_url,
)
from sidereon.distribution import (
    describe_failure as describe_failure,
)
from sidereon.distribution import (
    identity as identity,
)
from sidereon.distribution import (
    request as request,
)
from sidereon.distribution import (
    validate_exact_product_set as validate_exact_product_set,
)

__all__: list[str]

class DataError(Exception):
    detail: dict[str, object] | None

class CelestrakGpError(DataError):
    status: int | None
    url: str | None

class InvalidCelestrakGpSelector(CelestrakGpError):
    selector: str
    value: str
    def __init__(self, message: str, selector: str, value: str) -> None: ...

class CelestrakGpNotModified(CelestrakGpError):
    query: str | None
    last_successful_download: str | None
    cache_path: str | None
    def __init__(
        self, message: str, query: str | None, last_successful_download: str | None
    ) -> None: ...

class CelestrakGpDataNotFound(CelestrakGpError): ...
class EmptyCelestrakGpResponse(CelestrakGpError): ...
class CelestrakGpHtmlResponse(CelestrakGpError): ...

class InvalidCelestrakGpResponse(CelestrakGpError):
    reason: str
    line: int | None
    column: int | None
    def __init__(
        self, message: str, reason: str, line: int | None, column: int | None
    ) -> None: ...

class CelestrakTleRecord:
    """Native TLE elements, source lines, and checksum warnings."""

    @property
    def elements(self) -> sidereon.TleElements: ...
    @property
    def line1(self) -> str: ...
    @property
    def line2(self) -> str: ...
    @property
    def checksum_warnings(self) -> list[sidereon.ChecksumWarning]: ...
    def __eq__(self, other: object) -> bool: ...

class CelestrakGpRecord:
    """Accepted GP record with its native payload and source bytes."""

    @property
    def record_index(self) -> int: ...
    @property
    def line_number(self) -> int | None: ...
    @property
    def raw(self) -> bytes: ...
    @property
    def object_name(self) -> str | None: ...
    @property
    def payload(self) -> CelestrakTleRecord | sidereon.Omm: ...
    def to_element_set(self) -> sidereon.ElementSet: ...
    def to_omm(self) -> sidereon.Omm: ...
    def __eq__(self, other: object) -> bool: ...

class CelestrakGpRejectionReason:
    """Typed GP rejection family and its structured detail."""

    @property
    def kind(self) -> str: ...
    @property
    def detail(self) -> dict[str, object]: ...
    def __eq__(self, other: object) -> bool: ...

class CelestrakGpRejectedRecord:
    """Rejected GP record with its reason and source bytes."""

    @property
    def record_index(self) -> int: ...
    @property
    def line_number(self) -> int | None: ...
    @property
    def raw(self) -> bytes: ...
    @property
    def reason(self) -> CelestrakGpRejectionReason: ...
    def __eq__(self, other: object) -> bool: ...

class CelestrakGpResponse:
    """Accepted and rejected records from a GP response."""

    @property
    def records(self) -> list[CelestrakGpRecord]: ...
    @property
    def rejected(self) -> list[CelestrakGpRejectedRecord]: ...
    def __eq__(self, other: object) -> bool: ...

class CelestrakGpFormat(str, Enum):
    TLE = ...
    THREE_LINE = ...
    TWO_LINE = ...
    XML = ...
    KVN = ...
    JSON = ...
    JSON_PRETTY = ...
    CSV = ...
    def as_str(self) -> str: ...

class CelestrakGpSpecial(str, Enum):
    GPZ = ...
    GPZ_PLUS = ...
    DECAYING = ...
    def as_str(self) -> str: ...

@dataclass(frozen=True)
class CelestrakGpQuery:
    kind: str
    value: Union[str, int, CelestrakGpSpecial]
    @classmethod
    def group(cls, value: str) -> CelestrakGpQuery: ...
    @classmethod
    def catalog_number(cls, value: int) -> CelestrakGpQuery: ...
    @classmethod
    def international_designator(cls, value: str) -> CelestrakGpQuery: ...
    @classmethod
    def name(cls, value: str) -> CelestrakGpQuery: ...
    @classmethod
    def special(cls, value: CelestrakGpSpecial) -> CelestrakGpQuery: ...

@dataclass(frozen=True)
class CelestrakGpSourceEntry:
    protocol: str
    host: str
    root_url: str

@dataclass(frozen=True)
class NavcenSourceEntry:
    protocol: str
    host: str
    root_url: str

def parse_celestrak_gp_response(
    body: bytes, format: CelestrakGpFormat
) -> CelestrakGpResponse: ...
def fetch_celestrak_gp(
    query: CelestrakGpQuery,
    format: CelestrakGpFormat = ...,
    *,
    cache_dir: str | None = ...,
    offline: bool = ...,
    sha256: str | None = ...,
    max_age_s: float = ...,
    timeout_s: float = ...,
    total_timeout_s: float | None = ...,
    retries: int = ...,
    backoff_s: float = ...,
    max_compressed_bytes: int = ...,
) -> CelestrakGpResponse: ...
def fetch_constellation(
    system: sidereon.GnssSystem,
    format: CelestrakGpFormat = ...,
    *,
    cache_dir: str | None = ...,
    offline: bool = ...,
    sha256: str | None = ...,
    max_age_s: float = ...,
    timeout_s: float = ...,
    total_timeout_s: float | None = ...,
    retries: int = ...,
    backoff_s: float = ...,
    max_compressed_bytes: int = ...,
) -> CelestrakGpResponse: ...
def celestrak_gp_source_entry() -> CelestrakGpSourceEntry: ...
def navcen_source_entry() -> NavcenSourceEntry: ...
def navcen_constellation_url() -> str: ...
def fetch_navcen_constellation_status(
    *,
    cache_dir: Optional[str] = ...,
    offline: bool = ...,
    sha256: Optional[str] = ...,
    max_age_s: float = ...,
    timeout_s: float = ...,
    total_timeout_s: float | None = ...,
    retries: int = ...,
    backoff_s: float = ...,
    max_compressed_bytes: int = ...,
) -> bytes: ...
def celestrak_group(system: sidereon.GnssSystem) -> str: ...
def celestrak_gp_url(query: CelestrakGpQuery, format: CelestrakGpFormat) -> str: ...
def celestrak_constellation_url(
    system: sidereon.GnssSystem, format: CelestrakGpFormat
) -> str: ...

class UnknownCenter(DataError): ...
class UnsupportedProduct(DataError): ...
class InvalidCoordinate(DataError): ...
class InvalidTileIndex(DataError): ...
class InvalidTileId(DataError): ...

class OfflineCacheMiss(DataError):
    code: str

class FileNotFoundOnArchive(DataError): ...

class HttpStatusError(DataError):
    status: int
    url: str
    def __init__(self, status: int, url: str) -> None: ...

class RedirectNotAllowed(DataError):
    status: int
    url: str
    def __init__(self, status: int, url: str) -> None: ...

class NetworkError(DataError): ...

class ChecksumMismatch(DataError):
    expected: str
    got: str
    def __init__(self, expected: str, got: str) -> None: ...

class DownloadSizeExceeded(DataError): ...
class DecompressError(DataError): ...
class CacheNotWritable(DataError): ...

class NoCoverage(DataError):
    tile_id: str
    def __init__(self, tile_id: str) -> None: ...

class IncompatibleSources(DataError):
    centers: list[str]
    reason: object
    def __init__(self, centers: Sequence[str], reason: object) -> None: ...

class NoProducts(DataError):
    reasons: list[AbsentCenter]
    def __init__(self, reasons: Sequence[AbsentCenter]) -> None: ...

class NoCommonIssue(NoProducts): ...

@dataclass(frozen=True)
class Product:
    center: str
    content: str
    date: _dt.date
    sample: str
    issue: Optional[str] = ...
    span: Optional[str] = ...
    pattern: Optional[str] = ...
    filename: Optional[str] = ...
    cache_filename: Optional[str] = ...
    url: Optional[str] = ...
    compression: Optional[str] = ...
    @property
    def gps_week(self) -> int: ...
    @property
    def day_of_year(self) -> int: ...
    def canonical_filename(self) -> str: ...
    def archive_url(self) -> str: ...
    def archive_compression(self) -> str: ...

@dataclass(frozen=True)
class AbsentCenter:
    center: str
    filename: Optional[str]
    reason: str
    pattern: Optional[str] = ...
    url: Optional[str] = ...
    http_status: Optional[int] = ...
    detail: Optional[str] = ...
    source: Optional[DistributionSource] = ...
    attempts: tuple[SourceFailure, ...] = ...
    @property
    def failed(self) -> bool: ...
    def to_dict(self) -> dict: ...

@dataclass(frozen=True)
class ArtifactIdentity:
    requested_identity: ProductIdentity
    resolved_identity: ProductIdentity
    distribution_source: DistributionSource
    official_filename: str
    product_sha256: str
    product_byte_length: int
    archive_sha256: str
    archive_byte_length: int
    compression: str
    def to_dict(self) -> dict: ...
    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ArtifactIdentity: ...

@dataclass(frozen=True)
class AcquisitionFacts:
    retrieved_at: str
    cache_hit: bool
    original_url: Optional[str]
    final_url: Optional[str]
    etag: Optional[str]
    last_modified: Optional[str]
    attempts: tuple[SourceFailure, ...] = ...
    def to_dict(self) -> dict: ...
    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> AcquisitionFacts: ...

@dataclass(frozen=True)
class Sp3MergeInputIdentity:
    schema_version: int
    stable_id: str
    canonical_contributors: tuple[ArtifactIdentity, ...]
    precedence_contributors: Optional[tuple[ArtifactIdentity, ...]]
    def __iter__(self) -> Iterator[Union[int, str]]: ...

@dataclass(frozen=True)
class Contributor:
    center: str
    filename: str
    date: _dt.date
    issue: Optional[str]
    pattern: Optional[str] = ...
    artifact_identity: Optional[ArtifactIdentity] = ...
    acquisition_facts: Optional[AcquisitionFacts] = ...
    def to_dict(self) -> dict: ...

@dataclass
class MergeReport:
    contributors: list[Contributor]
    absent: list[AbsentCenter]
    source_count: int
    single_product: bool
    merged: bool
    merge_report: Optional[sidereon.Sp3MergeReport] = ...
    stable_input_identity: Optional[str] = ...
    input_identity_schema_version: Optional[int] = ...
    merge_policy: Optional[dict] = ...
    requested_centers: list[str] = ...
    def to_dict(self) -> dict: ...

@dataclass(frozen=True)
class TerrainSourceEntry:
    protocol: str
    host: str
    compression: str
    root_url: str

@dataclass(frozen=True)
class SpaceWeatherSourceEntry:
    protocol: str
    host: str
    compression: str
    root_url: str

@dataclass(frozen=True)
class TerrainFetchReport:
    fetched: list[str]
    cached: list[str]
    no_coverage: list[str]
    errors: list[tuple[str, DataError]]

class Sp3ContentStartConvention(Enum):
    FILENAME_EPOCH = ...
    FILENAME_EPOCH_MINUS_ONE_DAY = ...
    @property
    def content_start_offset_s(self) -> int: ...

def default_cache_dir() -> str: ...
def default_terrain_cache_dir() -> str: ...
def centers() -> list[str]: ...
def content_types() -> list[str]: ...
def allowed_hosts() -> list[str]: ...
def gps_week(date: _dt.date) -> int: ...
def day_of_year(date: _dt.date) -> int: ...
def default_sample_for_date(center: str, content: str, date: _dt.date) -> str: ...
def supported_samples(
    center: str,
    content: str,
    date: _dt.date,
    issue: Optional[str] = ...,
) -> list[str]: ...
def product_solution_class(center: str, content: str) -> str: ...
def sp3_content_start_convention(
    center: str, date: _dt.date, issue: Optional[str] = ...
) -> Sp3ContentStartConvention: ...
def predicted_day_offset(center: str) -> int: ...
def skadi_source_entry() -> TerrainSourceEntry: ...
def space_weather_source_entry() -> SpaceWeatherSourceEntry: ...
def space_weather_filename(product: str = ...) -> str: ...
def space_weather_archive_url(product: str = ...) -> str: ...
def space_weather_cache_relpath(product: str = ...) -> str: ...
def skadi_tile_id(lat_index: int, lon_index: int) -> str: ...
def skadi_band(lat_index: int) -> str: ...
def skadi_archive_url(lat_index: int, lon_index: int) -> str: ...
def terrain_tile_index(lat_deg: float, lon_deg: float) -> tuple[int, int]: ...
def dted_tile_filename(lat_index: int, lon_index: int) -> str: ...
def dted_block_dir(lat_index: int, lon_index: int) -> str: ...
def dted_cache_relpath(lat_index: int, lon_index: int) -> str: ...
def parse_skadi_tile_id(tile_id: str) -> tuple[int, int]: ...
def hgt_to_dted(lat_index: int, lon_index: int, hgt: bytes) -> bytes: ...
def canonical_filename(
    center: str,
    content: str,
    date: _dt.date,
    sample: Optional[str] = ...,
    *,
    issue: Optional[str] = ...,
) -> str: ...
def archive_url(
    center: str,
    content: str,
    date: _dt.date,
    sample: Optional[str] = ...,
    *,
    issue: Optional[str] = ...,
) -> str: ...
def product(
    center: str,
    content: str,
    date: _dt.date,
    sample: Optional[str] = ...,
    *,
    issue: Optional[str] = ...,
) -> Product: ...
def mgex_ionex(
    center: str, date: _dt.date, *, sample: Optional[str] = ...
) -> Product: ...
def rapid_ionex(date: _dt.date, *, sample: Optional[str] = ...) -> Product: ...
def predicted_ionex(
    center: str, date: _dt.date, *, sample: Optional[str] = ...
) -> Product: ...
def predicted_ionex_line_candidates(
    map_date: _dt.date, *, sample: Optional[str] = ...
) -> list[Product]: ...
def ultra_issue_candidates(
    center: str, target: _dt.datetime
) -> list[tuple[_dt.date, str]]: ...
def ultra_sp3_candidates(center: str, date: _dt.date, issue: str) -> list[Product]: ...
def gim_date_candidates(
    center: str, target: Union[_dt.date, _dt.datetime], lookback: int
) -> list[_dt.date]: ...

@dataclass(frozen=True)
class StationObservations:
    station: str
    date: _dt.date
    sample: str
    filename: str
    url: str
    protocol: str

def station_observations(
    station: str, date: _dt.date, *, sample: Optional[str] = ...
) -> StationObservations: ...

@dataclass(frozen=True)
class NominalIssue:
    identity: ProductIdentity
    due_at: _dt.datetime
    covers: Mapping[str, Optional[Mapping[str, _dt.datetime]]]

def next_issue_due(center: str, content: str, now: _dt.datetime) -> NominalIssue: ...

@dataclass(frozen=True)
class PublishedObject:
    path: str
    observed_at: Optional[str] = ...

@dataclass(frozen=True)
class PublishedProduct:
    date: _dt.date
    issue: str
    filename: str
    observed_at: Optional[str] = ...

def parse_archive_listing(body: str) -> list[PublishedObject]: ...
def newest_published_product(
    center: str, content: str, objects: Sequence[PublishedObject]
) -> Optional[PublishedProduct]: ...
def publication_listing_urls(
    center: str, content: str, around: _dt.date
) -> list[str]: ...
def published_issue_age(
    published: PublishedProduct, now: _dt.datetime
) -> _dt.timedelta: ...
def resolve_first_published(
    candidates: Sequence[Product], objects: Sequence[PublishedObject]
) -> Optional[int]: ...
def mgex_sp3(
    center: str, date: _dt.date, *, sample: Optional[str] = ...
) -> Product: ...
def ops_ultra_sp3(
    center: str,
    target: Union[_dt.date, _dt.datetime],
    *,
    sample: Optional[str] = ...,
    issue: Optional[str] = ...,
    available_issues: Optional[Sequence[tuple[_dt.date, str]]] = ...,
) -> Product: ...
def fetch(
    product: Product,
    *,
    cache_dir: Optional[str] = ...,
    offline: bool = ...,
    sha256: Optional[str] = ...,
    max_decompressed_bytes: int = ...,
    timeout_s: float = ...,
    total_timeout_s: float | None = ...,
    retries: int = ...,
    backoff_s: float = ...,
    max_compressed_bytes: int = ...,
    distributors: Optional[Sequence[Union[Distribution, DistributionSource]]] = ...,
    earthdata_auth: Optional[EarthdataAuth] = ...,
) -> str: ...
def fetch_dted(
    lat: float,
    lon: float,
    *,
    cache_dir: Optional[str] = ...,
    offline: bool = ...,
    sha256: Optional[str] = ...,
    strict: bool = ...,
    timeout_s: float = ...,
    total_timeout_s: float | None = ...,
    retries: int = ...,
    backoff_s: float = ...,
    max_compressed_bytes: int = ...,
    max_decompressed_bytes: int = ...,
) -> Optional[str]: ...
def fetch_space_weather(
    product: str = ...,
    *,
    cache_dir: Optional[str] = ...,
    offline: bool = ...,
    sha256: Optional[str] = ...,
    max_age_s: float = ...,
    timeout_s: float = ...,
    total_timeout_s: float | None = ...,
    retries: int = ...,
    backoff_s: float = ...,
    max_compressed_bytes: int = ...,
) -> sidereon.SpaceWeatherTable: ...
def prefetch_dted_bbox(
    min_lat: float,
    min_lon: float,
    max_lat: float,
    max_lon: float,
    *,
    cache_dir: Optional[str] = ...,
    offline: bool = ...,
    **opts: object,
) -> TerrainFetchReport: ...
def prefetch_dted_tiles(
    tiles: Union[Iterable[tuple[int, int]], Iterable[str], str],
    *,
    cache_dir: Optional[str] = ...,
    offline: bool = ...,
    **opts: object,
) -> TerrainFetchReport: ...
def populate_terrain_cache(
    region: Union[
        Mapping[str, float],
        tuple[float, float, float, float],
        Iterable[tuple[int, int]],
        Iterable[str],
    ],
    *,
    cache_dir: Optional[str] = ...,
    offline: bool = ...,
    **opts: object,
) -> TerrainFetchReport: ...
def fetch_ionex(
    center: str,
    target: Union[_dt.date, _dt.datetime],
    *,
    cache_dir: Optional[str] = ...,
    offline: bool = ...,
    sample: Optional[str] = ...,
    lookback: int = ...,
    cross_line: bool = ...,
    distributors: Optional[Sequence[Union[Distribution, DistributionSource]]] = ...,
    **fetch_opts: object,
) -> sidereon.Ionex: ...
def fetch_merged_sp3(
    target: Union[_dt.date, _dt.datetime],
    centers: Sequence[str],
    *,
    cache_dir: Optional[str] = ...,
    offline: bool = ...,
    systems: Optional[Sequence[str]] = ...,
    epoch_interval_s: Optional[float] = ...,
    sample: Optional[str] = ...,
    merge_options: Optional[sidereon.Sp3MergeOptions] = ...,
    on_center_error: Literal["stop", "record"] = ...,
    common_issue: Optional[Union[Literal["all"], int]] = ...,
    distributors: Optional[Sequence[Union[Distribution, DistributionSource]]] = ...,
    **fetch_opts: object,
) -> tuple[sidereon.Sp3, MergeReport]: ...
def sp3_merge_input_identity(
    contributors: Sequence[ArtifactIdentity],
    merge_options: Optional[sidereon.Sp3MergeOptions] = ...,
) -> Sp3MergeInputIdentity: ...
def verify_merge_report(value: Mapping[str, object]) -> bool: ...
def fetch_merged_sp3_file(
    target: Union[_dt.date, _dt.datetime],
    centers: Sequence[str],
    path: str,
    *,
    gzip: bool = ...,
    return_report: bool = ...,
    cache_dir: Optional[str] = ...,
    offline: bool = ...,
    systems: Optional[Sequence[str]] = ...,
    epoch_interval_s: Optional[float] = ...,
    sample: Optional[str] = ...,
    merge_options: Optional[sidereon.Sp3MergeOptions] = ...,
    on_center_error: Literal["stop", "record"] = ...,
    common_issue: Optional[Union[Literal["all"], int]] = ...,
    distributors: Optional[Sequence[Union[Distribution, DistributionSource]]] = ...,
    **fetch_opts: object,
) -> Union[str, tuple[str, MergeReport]]: ...
def write_sp3(sp3: sidereon.Sp3, path: str, *, gzip: bool = ...) -> str: ...
def write_sp3_with_rounding(
    sp3: sidereon.Sp3, path: str, *, gzip: bool = ...
) -> tuple[str, sidereon.Sp3RoundingReport]: ...
def write_sp3_with_accuracy_rounding(
    sp3: sidereon.Sp3,
    path: str,
    *,
    policy: sidereon.Sp3AccuracyRoundingPolicy,
    gzip: bool = ...,
) -> tuple[str, sidereon.Sp3DetailedRoundingReport]: ...

class EarthOrientationProduct(str, Enum):
    FINALS2000A_ALL = "finals2000a_all"
    FINALS2000A_DAILY = "finals2000a_daily"
    FINALS_ALL = "finals_all"
    EOP_20_C04 = "eop_20_c04"
    EOP_14_C04 = "eop_14_c04"
    IERS_LEAP_SECONDS_LIST = "iers_leap_seconds_list"
    IANA_LEAP_SECONDS_LIST = "iana_leap_seconds_list"
    IERS_LEAP_SECOND_DAT = "iers_leap_second_dat"
    USNO_TAI_UTC_DAT = "usno_tai_utc_dat"

def earth_orientation_filename(product: EarthOrientationProduct | str) -> str: ...
def earth_orientation_archive_url(product: EarthOrientationProduct | str) -> str: ...
def earth_orientation_cache_relpath(product: EarthOrientationProduct | str) -> str: ...
