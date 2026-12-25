"""The walk over the candidates of a product, and the names of its failures.

Every download is answered by an in-process transport; there is no network.
"""

import copy
import datetime as dt
import gzip
import json
import warnings

import httpx
import pytest
import sidereon.data as data
import sidereon.distribution as distribution
import sidereon.exact_cache as exact_cache
from sidereon import _sidereon
from test_fetch_options import (
    BOTH,
    CDDIS,
    DAY,
    DIRECT,
    NOON,
    ULTRA,
    Archive,
    _cddis,
    _issues,
    _merge,
    _packed,
    _redirect,
    _served,
    _stored,
    ionex_for,
)

LOGIN_PAGE = "https://urs.earthdata.nasa.gov/oauth/authorize"
CENTER = "esa_ult"


def _product(issue, center=CENTER, day=DAY):
    (product,) = data._sp3_products_for_issue(center, day, issue, None)
    return product


NEWEST, OLDER = _product("1200"), _product("0600")


def _archive(direct, cddis, older=(True, True)):
    """The answers for the newest issue and the one before at both sources."""
    answers = {}
    for product, at_direct, at_cddis in ((NEWEST, direct, cddis), (OLDER, *older)):
        for url, answer in (
            (product.archive_url(), at_direct),
            (_cddis(product), at_cddis),
        ):
            answers[url] = _packed(product) if answer is True else answer
    return Archive(answers)


def _attempts(report):
    (contributor,) = report.contributors
    return [
        (item.source, item.error_type, item.status, item.detail)
        for item in contributor.acquisition_facts.attempts
    ]


FAILURES = [
    (401, "authentication_required", 401, None),
    (403, "authorization_denied", 403, None),
    (503, "http_status", 503, None),
    (429, "http_status", 429, None),
    (httpx.ReadTimeout("slow"), "transport_failure", None, "timeout"),
    (httpx.ConnectError("no"), "transport_failure", None, "connection"),
    (httpx.ReadError("reset"), "transport_failure", None, "other"),
]


@pytest.mark.parametrize(("answer", "name", "status", "detail"), FAILURES)
def test_an_older_product_after_a_failure_at_cddis(
    tmp_path, answer, name, status, detail
):
    missing = (DIRECT, "product_not_published", 404, None)
    failure = (CDDIS, name, status, detail)
    for folder, sources, attempts in (
        ("a", [DIRECT, CDDIS], [missing, failure]),
        ("b", [CDDIS, DIRECT], [failure, missing]),
    ):
        archive = _archive(404, answer)
        _, report = _merge(
            archive, tmp_path / folder, NOON, [CENTER], distributors=sources
        )
        assert _served(report) == [(CENTER, DAY, "0600")]
        assert report.contributors[0].artifact_identity.distribution_source is DIRECT
        assert _attempts(report) == attempts
        # The source that failed is not asked for the older issue.
        assert archive.urls.count(_cddis(OLDER)) == 0
        assert len(archive.requests) == 3
        record = _stored(report)
        assert record["schema_version"] == 4
        assert data.verify_merge_report(record)


def test_an_older_product_after_a_failure_at_the_direct_archive(tmp_path):
    archive = _archive(503, 404)
    _, report = _merge(archive, tmp_path, NOON, [CENTER], distributors=BOTH)
    assert _served(report) == [(CENTER, DAY, "0600")]
    assert report.contributors[0].artifact_identity.distribution_source is CDDIS
    assert archive.urls[2:] == [_cddis(OLDER)]
    # A withdrawn address of one product says nothing about the next one.
    archive = _archive(410, 404)
    _, report = _merge(archive, tmp_path / "g", NOON, [CENTER], distributors=BOTH)
    assert _attempts(report)[0] == (DIRECT, "retired_endpoint", 410, None)
    assert archive.urls[2:] == [OLDER.archive_url()]


def test_the_next_source_can_have_the_newest_product(tmp_path):
    archive = _archive(True, 401)
    _, report = _merge(archive, tmp_path, NOON, [CENTER], distributors=[CDDIS, DIRECT])
    assert _served(report) == [(CENTER, DAY, "1200")]
    assert _attempts(report) == [(CDDIS, "authentication_required", 401, None)]
    assert data.verify_merge_report(_stored(report))


@pytest.mark.parametrize(
    ("answers", "sources", "error", "asked"),
    [
        # No source says that the newest issue is not there.
        ((503, 404), [DIRECT], distribution.HttpStatusFailure, 1),
        ((410, 404), [DIRECT], distribution.RetiredEndpoint, 1),
        ((404, 401), [CDDIS], distribution.AuthenticationRequired, 1),
        ((503, 401), BOTH, distribution.HttpStatusFailure, 2),
        # Failures that no other source and no older issue covers up.
        ((403, 404), BOTH, distribution.AuthorizationDenied, 1),
        ((400, 404), BOTH, distribution.HttpStatusFailure, 1),
        ((404, 400), BOTH, distribution.HttpStatusFailure, 2),
        ((404, b"<html></html>"), BOTH, distribution.ErrorDocument, 2),
        ((404, _redirect("https://example.org/")), BOTH, None, 2),
        ((404, b"no archive"), BOTH, distribution.AcquisitionError, 2),
    ],
)
def test_failures_that_end_the_walk(tmp_path, answers, sources, error, asked):
    archive = _archive(*answers)
    with pytest.raises(error or distribution.RedirectPolicyFailure):
        _merge(archive, tmp_path, NOON, [CENTER], distributors=sources)
    assert len(archive.requests) == asked


def test_the_first_failure_is_the_result_when_no_issue_is_there(tmp_path):
    archive = Archive({_cddis(NEWEST): 401})
    options = {"distributors": BOTH}
    with pytest.raises(distribution.AuthenticationRequired):
        _merge(archive, tmp_path, NOON, [CENTER], **options)
    issues = len(data._sp3_candidates(CENTER, NOON, None))
    assert len(archive.requests) == issues + 1

    with pytest.raises(data.NoProducts) as caught:
        _merge(archive, tmp_path, NOON, [CENTER], on_center_error="record", **options)
    (absent,) = caught.value.reasons
    assert (absent.reason, absent.http_status, absent.failed) == (
        "authentication_required",
        401,
        True,
    )
    assert absent.filename == NEWEST.canonical_filename()
    assert absent.url == _cddis(NEWEST)


def test_a_failure_at_an_older_issue_ends_the_walk_with_the_first_one(tmp_path):
    archive = _archive(404, 401, older=(503, True))
    with pytest.raises(distribution.AuthenticationRequired):
        _merge(archive, tmp_path, NOON, [CENTER], distributors=BOTH)
    assert archive.urls[2:] == [OLDER.archive_url()]


@pytest.mark.parametrize("content_type", [None, "text/html"])
def test_a_page_of_the_login_host_is_a_failed_login(tmp_path, content_type):
    page = httpx.Response(
        200,
        content=b"<html></html>",
        headers={"content-type": content_type} if content_type else {},
    )
    archive = _archive(404, _redirect(LOGIN_PAGE + "?state=secret"))
    archive.answers[LOGIN_PAGE + "?state=secret"] = page
    _, report = _merge(archive, tmp_path, NOON, [CENTER], distributors=BOTH)
    assert _served(report) == [(CENTER, DAY, "0600")]
    page_attempt = report.contributors[0].acquisition_facts.attempts[1]
    name = "invalid_content_type" if content_type else "error_document"
    assert (page_attempt.error_type, page_attempt.url) == (name, LOGIN_PAGE)
    assert data.verify_merge_report(_stored(report))


def test_credentials_that_cannot_be_read_are_a_failed_login(tmp_path):
    archive = _archive(404, _redirect(LOGIN_PAGE))
    auth = distribution.EarthdataAuth.from_netrc(tmp_path / "missing")
    _, report = _merge(
        archive,
        tmp_path / "cache",
        NOON,
        [CENTER],
        distributors=BOTH,
        earthdata_auth=auth,
    )
    assert _attempts(report)[1] == (CDDIS, "authentication_failed", None, None)
    assert data.verify_merge_report(_stored(report))


# --- one issue for all centers -------------------------------------------


def test_a_center_without_an_issue_stays_in_the_search_after_a_failure(tmp_path):
    both = [(DAY, "1200"), (DAY, "0600")]
    for mode in ("stop", "record"):
        archive = _issues(esa_ult=both, igs_ult=both, gfz_ult=[(DAY, "0600")])
        archive.answers[_cddis(_product("1200", "gfz_ult"))] = 401
        options = {"distributors": BOTH, "on_center_error": mode}
        _, report = _merge(
            archive, tmp_path / mode, NOON, ULTRA, common_issue="all", **options
        )
        assert _served(report) == [(center, DAY, "0600") for center in ULTRA]
        assert archive.urls.count(_cddis(_product("0600", "gfz_ult"))) == 0
        attempts = report.contributors[1].acquisition_facts.attempts
        assert [item.error_type for item in attempts][-1] == "authentication_required"
        assert data.verify_merge_report(_stored(report))

        # The selected issue is one the center lacks.
        _, report = _merge(
            archive, tmp_path / f"{mode}2", NOON, ULTRA, common_issue=2, **options
        )
        assert [item[0] for item in _served(report)] == ["esa_ult", "igs_ult"]
        (absent,) = report.absent
        assert (absent.center, absent.reason) == ("gfz_ult", "authentication_required")
        assert absent.url == _cddis(_product("1200", "gfz_ult"))
        assert data.verify_merge_report(_stored(report))


def test_a_search_without_an_issue_ends_with_the_first_failure(tmp_path):
    archive = _issues(esa_ult=[(DAY, "1200"), (DAY, "0600")])
    archive.answers[_cddis(_product("1200", "igs_ult"))] = 503
    centers = ["esa_ult", "igs_ult"]
    options = {"distributors": BOTH, "common_issue": "all"}
    with pytest.raises(distribution.HttpStatusFailure):
        _merge(archive, tmp_path, NOON, centers, **options)
    with pytest.raises(data.NoCommonIssue) as caught:
        _merge(archive, tmp_path, NOON, centers, on_center_error="record", **options)
    reasons = {item.center: item for item in caught.value.reasons}
    assert reasons["igs_ult"].reason == "http_status"
    assert reasons["igs_ult"].http_status == 503
    assert "20261761200" in reasons["igs_ult"].filename


# --- ionosphere maps -----------------------------------------------------


def _maps():
    target = dt.date(2026, 6, 25)
    days = data._gim_date_candidates("cod_prd1", target, 2)
    return target, [data.product("cod_prd1", "ionex", day) for day in days]


def test_a_later_map_after_a_failure_is_returned_with_a_warning(tmp_path):
    target, (newest, older, *_) = _maps()
    content = gzip.compress(ionex_for(older), mtime=0)

    def fetch(folder, answer, sources=BOTH):
        archive = Archive(
            {_cddis(newest): answer, older.archive_url(): content},
        )
        with archive.client() as client:
            return data.fetch_ionex(
                "cod_prd1",
                target,
                cache_dir=str(tmp_path / folder),
                http_client=client,
                retries=1,
                distributors=sources,
            )

    with pytest.warns(UserWarning, match="nasa_cddis failed with authentication_req"):
        assert fetch("a", 401).map_epochs_j2000_s.size == 2
    with pytest.warns(UserWarning, match=r"transport_failure \(timeout\)"):
        fetch("b", httpx.ReadTimeout("slow"), [CDDIS, DIRECT])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fetch("c", 404)
    with pytest.raises(distribution.AuthenticationRequired):
        fetch("d", 401, [CDDIS])


# --- the caller's own cache ----------------------------------------------


@pytest.mark.parametrize("mode", ["stop", "record"])
def test_a_failure_of_the_own_cache_is_never_an_absent_center(
    tmp_path, monkeypatch, mode
):
    archive = _archive(True, True)

    def commit(*_args, **_options):
        raise distribution.CacheWriteFailure("disk is full")

    with monkeypatch.context() as patch:
        patch.setattr(distribution, "_commit_cache", commit)
        with pytest.raises(distribution.CacheWriteFailure):
            _merge(archive, tmp_path / "w", NOON, [CENTER], on_center_error=mode)

    def load(*_args, **_options):
        raise distribution.CacheReadFailure("damaged")

    monkeypatch.setattr(distribution, "_load_cached", load)
    with pytest.raises(distribution.CacheReadFailure):
        _merge(
            archive,
            tmp_path / "r",
            NOON,
            [CENTER],
            on_center_error=mode,
            offline=True,
        )


# --- names ---------------------------------------------------------------

URL = "https://cddis.nasa.gov/archive/x.gz"


@pytest.mark.parametrize(
    ("error", "described"),
    [
        (
            distribution.TransportFailure("timeout", URL),
            ("transport_failure", "timeout", URL, None),
        ),
        (
            distribution.TransportFailure("http_600", URL),
            ("transport_failure", "http_600", URL, None),
        ),
        (
            distribution.TransportFailure("something", URL),
            ("transport_failure", "other", URL, None),
        ),
        (distribution.HttpStatusFailure(503, URL), ("http_status", None, URL, 503)),
        (
            distribution.AuthenticationFailed(0, URL + "?token=secret", "no netrc"),
            ("authentication_failed", None, URL, None),
        ),
        (
            distribution.RedirectPolicyFailure("refused", url=URL, status=302),
            ("redirect_policy_failure", None, URL, 302),
        ),
        (
            distribution.MalformedUrl("bad", url="https://["),
            ("malformed_url", None, None, None),
        ),
        (
            distribution.AllDistributorsFailed([]),
            (
                "unclassified_failure",
                "all_distributors_failed: all explicitly allowed distributors "
                "failed ()",
                None,
                None,
            ),
        ),
        (data.HttpStatusError(503, URL), ("http_status", None, URL, 503)),
        (data.HttpStatusError(403, URL), ("authorization_denied", None, URL, 403)),
        (
            data.HttpStatusError(600, URL),
            ("transport_failure", "http_600", URL, None),
        ),
        (
            data.FileNotFoundOnArchive(URL),
            ("product_not_published", None, URL, 404),
        ),
        (data.NetworkError("down"), ("transport_failure", "other", None, None)),
        (data.OfflineCacheMiss("no"), ("offline_cache_miss", None, None, None)),
        (
            exact_cache.CacheSingleFlightTimeout("another process fills it"),
            ("cache_write_failure", None, None, None),
        ),
        (data.CacheNotWritable("no"), ("cache_write_failure", None, None, None)),
        (ValueError("odd"), ("unclassified_failure", "ValueError: odd", None, None)),
    ],
)
def test_describe_failure(error, described):
    found = data.describe_failure(error)
    assert (found.type, found.detail, found.url, found.http_status) == described


def test_describe_failure_takes_an_exception():
    with pytest.raises(TypeError):
        distribution.describe_failure("timeout")


def test_the_errors_of_a_download_name_their_address(tmp_path):
    for answer, name, status in (
        (_redirect("https://example.org/"), "redirect_policy_failure", 302),
        (b"<html></html>", "error_document", None),
        (
            httpx.Response(200, content=b"x", headers={"content-type": "text/html"}),
            "invalid_content_type",
            None,
        ),
        (
            httpx.Response(200, content=b"x", headers={"content-length": "7"}),
            "content_length_mismatch",
            None,
        ),
    ):
        archive = _archive(answer, 404)
        with pytest.raises(distribution.AcquisitionError) as caught:
            _merge(archive, tmp_path, NOON, [CENTER])
        found = distribution.describe_failure(caught.value)
        assert (found.type, found.url, found.http_status) == (
            name,
            NEWEST.archive_url(),
            status,
        )


def test_the_names_are_those_of_the_engine():
    for name in data._ACQUISITION_FAILURE_TYPES:
        own = _sidereon._failure_is_own_host(name)
        assert own == (name not in data._ABSENCE_REASONS)
        assert own == name.startswith("cache_")
    with pytest.raises(ValueError):
        _sidereon._failure_is_own_host("unclassified")
    assert _sidereon._failure_from_status(204, False) is None
    assert _sidereon._failure_from_status(401, True) == ("authentication_failed", None)
    assert _sidereon._failure_from_status(-1, False) == ("transport_failure", "http_-1")


def test_a_shared_cache_keeps_the_record_older_versions_read(tmp_path):
    archive = _archive(httpx.ConnectError("no"), True)
    _, report = _merge(archive, tmp_path, NOON, [CENTER], distributors=BOTH)
    assert _attempts(report) == [(DIRECT, "transport_failure", None, "connection")]
    (path,) = [
        path
        for path in tmp_path.rglob("*")
        if path.is_file() and b"transport_failure" in path.read_bytes()
    ]
    (attempt,) = json.loads(path.read_bytes())["attempts"]
    assert set(attempt) == {"source", "error_type", "message", "url", "status"}


# --- report schema 4 -----------------------------------------------------


def _absent_report(tmp_path):
    archive = _archive(404, 401)
    archive.answers[data.mgex_sp3("cod", DAY).archive_url()] = 503
    _, report = _merge(
        archive,
        tmp_path,
        NOON,
        [CENTER, "cod"],
        distributors=BOTH,
        on_center_error="record",
    )
    record = _stored(report)
    assert data.verify_merge_report(record)
    return record


def test_what_schema_4_accepts(tmp_path):
    record = _absent_report(tmp_path)

    def absence(schema=4, **changes):
        value = copy.deepcopy(record)
        value["schema_version"] = schema
        value["absent"][0].update(changes)
        return data.verify_merge_report(value)

    def attempt(schema=4, **changes):
        value = copy.deepcopy(record)
        value["schema_version"] = schema
        value["contributors"][0]["acquisition_facts"]["attempts"][0].update(changes)
        return data.verify_merge_report(value)

    detail = {
        "transport_failure": "timeout",
        "http_client_failure": "raised",
        "unclassified_failure": "SomeError: text",
    }
    old_names = {
        "offline_cache_miss",
        "product_not_published",
        "checksum_mismatch",
        "http_status",
    }
    for name in data._ACQUISITION_FAILURE_TYPES:
        extra = {"detail": detail[name]} if name in detail else {}
        status = 503 if name == "http_status" else None
        own = name.startswith("cache_")
        assert absence(reason=name, http_status=status, **extra) == (not own)
        assert absence(3, reason=name, http_status=status, **extra) == (
            name in old_names
        )
        assert attempt(error_type=name, status=status, **extra)
        # Schema 3 has the names of the attempts, but only one with a detail.
        assert attempt(3, error_type=name, status=status, **extra) == (
            not extra or name == "unclassified_failure"
        )
        if extra:
            assert not absence(reason=name, http_status=None)
            assert not absence(reason=name, http_status=None, detail=None)
            assert not absence(reason=name, http_status=None, detail="")
            assert not attempt(error_type=name, status=None)
        else:
            assert not absence(reason=name, http_status=status, detail="timeout")
    for text in ("ftp_perm", "http_600", "http_0", "other", "connection"):
        assert absence(reason="transport_failure", http_status=None, detail=text)
    for text in ("http_503", "http_", "slow", "raised"):
        assert not absence(reason="transport_failure", http_status=None, detail=text)
    assert not absence(reason="http_client_failure", http_status=None, detail="other")
    assert not absence(reason="unclassified", http_status=None, detail="text")
    assert absence(3, reason="unclassified", http_status=None, detail="text")
    assert not attempt(status=0)
