"""Types for the steps of a product download."""

import datetime as _dt
import enum
from dataclasses import dataclass
from typing import Optional, Sequence, Union

from .distribution import DistributionSource as DistributionSource
from .distribution import MalformedUrl as MalformedUrl
from .distribution import RedirectPolicyFailure as RedirectPolicyFailure

MAX_REDIRECTS: int

class FailureKind(str, enum.Enum):
    AUTHENTICATION_REQUIRED = "authentication_required"
    AUTHENTICATION_FAILED = "authentication_failed"
    AUTHORIZATION_DENIED = "authorization_denied"
    PRODUCT_NOT_PUBLISHED = "product_not_published"
    RETIRED_ENDPOINT = "retired_endpoint"
    REDIRECT_POLICY_FAILURE = "redirect_policy_failure"
    MALFORMED_URL = "malformed_url"
    TRANSPORT_FAILURE = "transport_failure"
    HTTP_CLIENT_FAILURE = "http_client_failure"
    HTTP_STATUS = "http_status"
    INVALID_CONTENT_TYPE = "invalid_content_type"
    ERROR_DOCUMENT = "error_document"
    CONTENT_LENGTH_MISMATCH = "content_length_mismatch"
    DOWNLOAD_SIZE_EXCEEDED = "download_size_exceeded"
    CHECKSUM_MISMATCH = "checksum_mismatch"
    DECOMPRESSION_FAILURE = "decompression_failure"
    PRODUCT_VALIDATION_FAILURE = "product_validation_failure"
    CACHE_READ_FAILURE = "cache_read_failure"
    CACHE_WRITE_FAILURE = "cache_write_failure"
    OFFLINE_CACHE_MISS = "offline_cache_miss"
    UNSUPPORTED_DISTRIBUTION = "unsupported_distribution"
    UNCLASSIFIED_FAILURE = "unclassified_failure"
    @property
    def is_own_host(self) -> bool: ...

class SourceOutcome(str, enum.Enum):
    NOT_PUBLISHED = "not_published"
    OFFLINE_MISS = "offline_miss"
    RETIRED = "retired"
    NOT_CARRIED = "not_carried"
    UNAVAILABLE = "unavailable"
    REJECTED = "rejected"
    LOGIN_FAILED = "login_failed"
    CACHE_FAILED = "cache_failed"

class CenterAbsenceReason(str, enum.Enum):
    NO_CANDIDATE = "no_candidate"
    CATALOG_UNAVAILABLE = "catalog_unavailable"
    OFFLINE_CACHE_MISS = "offline_cache_miss"
    PRODUCT_NOT_PUBLISHED = "product_not_published"
    CHECKSUM_MISMATCH = "checksum_mismatch"
    HTTP_STATUS = "http_status"
    UNCLASSIFIED_FAILURE = "unclassified_failure"
    AUTHENTICATION_REQUIRED = "authentication_required"
    AUTHENTICATION_FAILED = "authentication_failed"
    AUTHORIZATION_DENIED = "authorization_denied"
    RETIRED_ENDPOINT = "retired_endpoint"
    REDIRECT_POLICY_FAILURE = "redirect_policy_failure"
    MALFORMED_URL = "malformed_url"
    TRANSPORT_FAILURE = "transport_failure"
    HTTP_CLIENT_FAILURE = "http_client_failure"
    INVALID_CONTENT_TYPE = "invalid_content_type"
    ERROR_DOCUMENT = "error_document"
    CONTENT_LENGTH_MISMATCH = "content_length_mismatch"
    DOWNLOAD_SIZE_EXCEEDED = "download_size_exceeded"
    DECOMPRESSION_FAILURE = "decompression_failure"
    PRODUCT_VALIDATION_FAILURE = "product_validation_failure"
    UNSUPPORTED_DISTRIBUTION = "unsupported_distribution"
    @classmethod
    def from_failure(cls, kind: FailureKind) -> Optional[CenterAbsenceReason]: ...
    @property
    def failure(self) -> Optional[FailureKind]: ...
    @property
    def is_failure(self) -> bool: ...

def failure_from_status(
    status: int, *, credentials_stated: bool
) -> Optional[tuple[FailureKind, Optional[str]]]: ...
def failure_outcome(
    kind: FailureKind,
    source: DistributionSource,
    *,
    status: Optional[int] = ...,
    detail: Optional[str] = ...,
    url: Optional[str] = ...,
) -> SourceOutcome: ...
def is_retryable_status(status: int) -> bool: ...

class CredentialScope(str, enum.Enum):
    NONE = "none"
    EARTHDATA_ARCHIVE = "earthdata_archive"
    EARTHDATA_LOGIN = "earthdata_login"

@dataclass(frozen=True)
class RequestTarget:
    url: str
    credentials: CredentialScope
    @property
    def host(self) -> str: ...

def request_target(source: DistributionSource, url: str) -> RequestTarget: ...
def redirect_target(
    source: DistributionSource,
    current: str,
    location: str,
    *,
    redirects_followed: int,
    status: int,
) -> RequestTarget: ...

@dataclass(frozen=True)
class CandidateAttempt:
    candidate: int
    source: int
    outcome: Optional[SourceOutcome] = ...

@dataclass(frozen=True)
class AskSource:
    candidate: int
    source: int

@dataclass(frozen=True)
class WalkStopped:
    attempt: int

@dataclass(frozen=True)
class WalkExhausted:
    failure: Optional[int]

def candidate_walk_step(
    candidates: int, sources: int, attempts: Sequence[CandidateAttempt]
) -> Union[AskSource, WalkStopped, WalkExhausted]: ...
def catalog_source_continues(outcome: SourceOutcome) -> bool: ...
def deciding_catalog_attempt(outcomes: Sequence[SourceOutcome]) -> Optional[int]: ...

class CenterIssueOutcome(str, enum.Enum):
    AVAILABLE = "available"
    ABSENT = "absent"
    FAILED = "failed"

@dataclass(frozen=True)
class ProbeIssue:
    center: str
    date: _dt.date
    issue: str

@dataclass(frozen=True)
class IssueSelected:
    date: _dt.date
    issue: str
    centers: tuple[str, ...]

@dataclass(frozen=True)
class NoCommonIssueLeft: ...

class CommonIssuePlan:
    def __init__(
        self,
        centers: Sequence[str],
        target: _dt.datetime,
        *,
        at_least: Optional[int] = ...,
    ) -> None: ...
    def step(self) -> Union[ProbeIssue, IssueSelected, NoCommonIssueLeft]: ...
    def record(self, probe: ProbeIssue, outcome: CenterIssueOutcome) -> None: ...
