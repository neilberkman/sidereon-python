"""The steps of a product download, for callers with an HTTP client of their own.

:mod:`sidereon.data` and :mod:`sidereon.distribution` download products themselves. The
functions here are the decisions that they take on the way, as functions of data: which
address may be asked, what a failure means, which candidate and source come next, and
which issue several centers have in common. Nothing here opens a connection.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence, Union
from urllib.parse import urlsplit

from . import _sidereon  # type: ignore[attr-defined]
from . import data as _data
from .distribution import (
    DistributionSource,
    MalformedUrl,
    RedirectPolicyFailure,
    _redirect_target,
    _request_target,
)

#: Number of redirects that are followed for one product request.
MAX_REDIRECTS: int = _sidereon._MAX_PRODUCT_REDIRECTS


class FailureKind(str, Enum):
    """Why the attempt at one source gave no product. The values are the
    ``error_type`` of a :class:`sidereon.distribution.SourceFailure`."""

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
    def is_own_host(self) -> bool:
        """Whether the cause is on the caller's own host: a cache that cannot be read,
        locked or written. Such a failure ends the whole download."""
        return _sidereon._failure_is_own_host(self.value)


class SourceOutcome(str, Enum):
    """How an attempt without a product counts for the next source and candidate."""

    NOT_PUBLISHED = "not_published"
    OFFLINE_MISS = "offline_miss"
    RETIRED = "retired"
    NOT_CARRIED = "not_carried"
    UNAVAILABLE = "unavailable"
    REJECTED = "rejected"
    LOGIN_FAILED = "login_failed"
    CACHE_FAILED = "cache_failed"


class CenterAbsenceReason(str, Enum):
    """Why one center contributes nothing. The values are the ``reason`` of a
    :class:`sidereon.data.AbsentCenter`."""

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
    def from_failure(cls, kind: FailureKind) -> Optional[CenterAbsenceReason]:
        """The reason for a center whose product could not be fetched. None for a
        failure of the caller's own host, which says nothing about a center."""
        code = _sidereon._center_absence_from_failure(FailureKind(kind).value)
        return None if code is None else cls(code)

    @property
    def failure(self) -> Optional[FailureKind]:
        """The failure that the reason names, or None if no candidate was tried."""
        code = _sidereon._center_absence_failure(self.value)
        return None if code is None else FailureKind(code)

    @property
    def is_failure(self) -> bool:
        """Whether the center failed, as opposed to not having the product."""
        return _sidereon._center_absence_is_failure(self.value)


def failure_from_status(
    status: int, *, credentials_stated: bool
) -> Optional[tuple[FailureKind, Optional[str]]]:
    """The failure that a final HTTP status is, with its detail, or None for 200 to 299.

    ``credentials_stated`` says whether the request had credentials, which decides
    about status 401. A status from 300 to 399 is final only if its redirect was
    refused. A number outside 100 to 599 is no HTTP status: a transport failure whose
    detail is ``http_<number>``.
    """
    found = _sidereon._failure_from_status(status, credentials_stated)
    return None if found is None else (FailureKind(found[0]), found[1])


def failure_outcome(
    kind: FailureKind,
    source: DistributionSource,
    *,
    status: Optional[int] = None,
    detail: Optional[str] = None,
    url: Optional[str] = None,
) -> SourceOutcome:
    """How a failed attempt at ``source`` counts for the next source and candidate.

    ``status`` is the HTTP status of the last answer and ``url`` the address that gave
    it. ``detail`` says why the transport failed: ``timeout``, ``connection``,
    ``ftp_perm``, ``http_<number>`` or ``other``. It belongs to
    :attr:`FailureKind.TRANSPORT_FAILURE` only.
    """
    kind = FailureKind(kind)
    if detail is not None:
        if kind is not FailureKind.TRANSPORT_FAILURE:
            raise ValueError("detail belongs to a transport failure only")
        if not _sidereon._is_transport_failure_detail(detail):
            raise ValueError(f"unknown detail of a transport failure: {detail!r}")
    return SourceOutcome(
        _sidereon._failure_outcome(
            kind.value, DistributionSource(source).value, status, detail, url
        )
    )


def is_retryable_status(status: int) -> bool:
    """Whether another request to the same address may succeed after this HTTP status:
    408, 429 and 500 to 599."""
    return _data._retryable_status(status)


class CredentialScope(str, Enum):
    """Which credentials a request may carry.

    ``EARTHDATA_ARCHIVE`` takes a bearer token only, ``EARTHDATA_LOGIN`` a bearer token,
    or without one the user name and password.
    """

    NONE = "none"
    EARTHDATA_ARCHIVE = "earthdata_archive"
    EARTHDATA_LOGIN = "earthdata_login"


@dataclass(frozen=True)
class RequestTarget:
    """A checked address. Send the request to exactly ``url``, and make its headers anew
    from ``credentials``; nothing is carried over a redirect. The text of the object
    leaves out the query, which can hold a login code."""

    url: str
    credentials: CredentialScope

    @property
    def host(self) -> str:
        """The host of the address in lower case."""
        return urlsplit(self.url).hostname or ""

    def __repr__(self) -> str:
        return (
            f"RequestTarget(url={self.url.split('?')[0]!r}, "
            f"credentials={self.credentials})"
        )


def request_target(source: DistributionSource, url: str) -> RequestTarget:
    """Check the first address of a product request.

    Raises :class:`sidereon.distribution.MalformedUrl` for an address that is not
    HTTPS, or whose host or port ``source`` does not have.
    """
    target, credentials = _request_target(url, DistributionSource(source))
    return RequestTarget(target, CredentialScope(credentials))


def redirect_target(
    source: DistributionSource,
    current: str,
    location: str,
    *,
    redirects_followed: int,
    status: int,
) -> RequestTarget:
    """Check the ``Location`` of a redirect.

    ``current`` is the address that answered with ``status``, and ``redirects_followed``
    the number of redirects before this one. Raises
    :class:`sidereon.distribution.RedirectPolicyFailure` if the redirect must not be
    followed.
    """
    if not 0 <= redirects_followed <= 255:
        raise ValueError("redirects_followed must be from 0 to 255")
    target, credentials = _redirect_target(
        current, location, DistributionSource(source), redirects_followed, status
    )
    return RequestTarget(target, CredentialScope(credentials))


@dataclass(frozen=True)
class CandidateAttempt:
    """One attempt of a walk over candidates. ``candidate`` counts from 0, the newest,
    and ``source`` in the list of the caller. ``outcome`` is None if the source gave the
    product."""

    candidate: int
    source: int
    outcome: Optional[SourceOutcome] = None


@dataclass(frozen=True)
class AskSource:
    """Ask this source for this candidate."""

    candidate: int
    source: int


@dataclass(frozen=True)
class WalkStopped:
    """The walk ends, and the attempt at this position is its result."""

    attempt: int


@dataclass(frozen=True)
class WalkExhausted:
    """There is no further candidate. ``failure`` is the position of the first failed
    attempt, or None if no source failed: the product is absent, unless an attempt gave
    one."""

    failure: Optional[int]


def candidate_walk_step(
    candidates: int, sources: int, attempts: Sequence[CandidateAttempt]
) -> Union[AskSource, WalkStopped, WalkExhausted]:
    """The next step of a walk over ``candidates``, newest first, at ``sources``.

    Repeat: take the step, and for an :class:`AskSource` ask that source and append the
    outcome to ``attempts``. The walk ends with the first product, or with another step.
    If that product is not the one that is needed, as in a :class:`CommonIssuePlan`,
    its attempt stays in the list, and the next step goes on to an older candidate.
    :func:`sidereon.data.fetch_merged_sp3` describes the rule.
    """
    kind, position, source = _sidereon._candidate_walk_step(
        candidates,
        sources,
        [
            (
                attempt.candidate,
                attempt.source,
                None
                if attempt.outcome is None
                else SourceOutcome(attempt.outcome).value,
            )
            for attempt in attempts
        ],
    )
    if kind == "ask":
        return AskSource(position, source)
    return WalkStopped(position) if kind == "stopped" else WalkExhausted(position)


def catalog_source_continues(outcome: SourceOutcome) -> bool:
    """Whether a download of an exact product goes on to its next source."""
    return _sidereon._catalog_source_continues(SourceOutcome(outcome).value)


def deciding_catalog_attempt(outcomes: Sequence[SourceOutcome]) -> Optional[int]:
    """Position of the attempt whose error is the result of a download of one exact
    product that no source gave, or None if the product is absent. An empty list raises
    ``ValueError``."""
    return _sidereon._catalog_failed_attempt(
        [SourceOutcome(outcome).value for outcome in outcomes]
    )


class CenterIssueOutcome(str, Enum):
    """The answer of a center to the question for an issue. A center that failed leaves
    the plan for every issue."""

    AVAILABLE = "available"
    ABSENT = "absent"
    FAILED = "failed"


@dataclass(frozen=True)
class ProbeIssue:
    """Ask this center for the issue ``issue`` (``HHMM``) of ``date``, and record the
    answer."""

    center: str
    date: _dt.date
    issue: str


@dataclass(frozen=True)
class IssueSelected:
    """The issue that enough centers have, and these centers in the order of the
    plan."""

    date: _dt.date
    issue: str
    centers: tuple[str, ...]


@dataclass(frozen=True)
class NoCommonIssueLeft:
    """No issue can meet the requirement."""


class CommonIssuePlan:
    """The search for the newest issue that enough centers have.

    ``centers`` are codes of the catalog. Centers without separate issues do not take
    part, and a repeated center counts once. ``target`` is the latest time of an issue;
    a time with a zone is converted to UTC, and one without is UTC. ``at_least`` is the
    number of centers that must have the issue, and without it every center that has not
    failed.

    Take :meth:`step`, ask the center of a :class:`ProbeIssue` and :meth:`record` its
    answer, until the step is an :class:`IssueSelected` or :class:`NoCommonIssueLeft`.
    """

    def __init__(
        self,
        centers: Sequence[str],
        target: _dt.datetime,
        *,
        at_least: Optional[int] = None,
    ) -> None:
        if not isinstance(target, _dt.datetime):
            raise TypeError("target must be a datetime")
        time = _data._as_naive_datetime(target)
        fields = time.year, time.month, time.day, time.hour, time.minute, time.second
        self._native = _sidereon._CommonIssuePlan(list(centers), fields, at_least)

    def step(self) -> Union[ProbeIssue, IssueSelected, NoCommonIssueLeft]:
        """The next step for the answers recorded so far."""
        kind, issue, centers = self._native.step()
        if issue is None:
            return NoCommonIssueLeft()
        date, code = _dt.date(*issue[0]), issue[1]
        if kind == "probe":
            return ProbeIssue(centers[0], date, code)
        return IssueSelected(date, code, tuple(centers))

    def record(self, probe: ProbeIssue, outcome: CenterIssueOutcome) -> None:
        """Record the answer to ``probe``, which is the current step. Any other raises
        ``ValueError`` and changes nothing."""
        if self.step() != probe:
            raise ValueError("the outcome does not belong to the current issue probe")
        self._native.record(CenterIssueOutcome(outcome).value)


__all__ = [
    "MAX_REDIRECTS",
    "AskSource",
    "CandidateAttempt",
    "CenterAbsenceReason",
    "CenterIssueOutcome",
    "CommonIssuePlan",
    "CredentialScope",
    "FailureKind",
    "IssueSelected",
    "MalformedUrl",
    "NoCommonIssueLeft",
    "ProbeIssue",
    "RedirectPolicyFailure",
    "RequestTarget",
    "SourceOutcome",
    "WalkExhausted",
    "WalkStopped",
    "candidate_walk_step",
    "catalog_source_continues",
    "deciding_catalog_attempt",
    "failure_from_status",
    "failure_outcome",
    "is_retryable_status",
    "redirect_target",
    "request_target",
]
