"""The walk over the candidates of a product, and the names of its failures.

Every download is answered by an in-process transport; there is no network.
"""

import base64
import copy
import datetime as dt
import gzip
import json
import warnings
from pathlib import Path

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
        assert record["schema_version"] == 6
        assert data.verify_merge_report(record)


REJECTIONS = [
    (400, "http_status"),
    (b"<html></html>", "error_document"),
    (_redirect("https://example.org/"), "redirect_policy_failure"),
    (b"no archive", "decompression_failure"),
]


@pytest.mark.parametrize(("answer", "name"), REJECTIONS)
def test_an_older_product_after_a_rejection_at_the_second_source(
    tmp_path, answer, name
):
    archive = _archive(404, answer)
    options = {"distributors": BOTH}
    _, report = _merge(archive, tmp_path / "a", NOON, [CENTER], **options)
    assert _served(report) == [(CENTER, DAY, "0600")]
    attempts = report.contributors[0].acquisition_facts.attempts
    assert [(item.source, item.error_type, item.outcome) for item in attempts] == [
        (DIRECT, "product_not_published", "not_published"),
        (CDDIS, name, "rejected"),
    ]
    assert data.verify_merge_report(_stored(report))

    # The second source is asked again for the older issue.
    archive = _archive(404, answer, older=(404, True))
    _, report = _merge(archive, tmp_path / "b", NOON, [CENTER], **options)
    assert _served(report) == [(CENTER, DAY, "0600")]
    assert report.contributors[0].artifact_identity.distribution_source is CDDIS
    assert len(report.contributors[0].acquisition_facts.attempts) == 3
    assert data.verify_merge_report(_stored(report))

    # A rejection at the first source, or after one that failed, ends the walk.
    for index, (first, second, sources) in enumerate(
        (
            (404, answer, [CDDIS, DIRECT]),
            (answer, 404, BOTH),
            (503, answer, BOTH),
            (410, answer, BOTH),
        )
    ):
        archive = _archive(first, second)
        with pytest.raises(data.DataError) as caught:
            _merge(
                archive, tmp_path / f"c{index}", NOON, [CENTER], distributors=sources
            )
        assert distribution.describe_failure(caught.value).type == name
        assert len(archive.requests) == (1 if index < 2 else 2)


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
    ],
)
def test_failures_that_end_the_walk(tmp_path, answers, sources, error, asked):
    archive = _archive(*answers)
    with pytest.raises(error):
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


# --- the source and the attempts of an absent center ---------------------


def _short(attempts):
    """The attempts as (source, type, status, issue) with the issue of the address."""
    return [
        (
            item.source,
            item.error_type,
            item.status,
            None if item.url == LOGIN_PAGE else item.url.split("_")[1][-4:],
        )
        for item in attempts
    ]


def _absent(caught):
    (absent,) = caught.value.reasons
    assert absent.to_dict()["attempts"] == [
        attempt.to_dict() for attempt in absent.attempts
    ]
    return absent


# What the direct archive and CDDIS answer for every candidate, and the stated
# failure with its source.
ABSENT = {
    "A": (404, 503, "http_status", CDDIS),
    "B": (httpx.ReadTimeout("slow"), 404, "transport_failure", DIRECT),
    "C": (404, 401, "authentication_required", CDDIS),
    "D": (404, _redirect(LOGIN_PAGE), "authentication_failed", CDDIS),
    "E": (404, 404, "product_not_published", None),
    "F": (503, 503, "http_status", DIRECT),
}


@pytest.mark.parametrize("case", ABSENT)
def test_an_absent_center_states_the_source_of_its_failure(tmp_path, case):
    direct, cddis, reason, source = ABSENT[case]
    answers = {}
    issues = data._sp3_candidates(CENTER, NOON, None)
    for product in issues:
        answers[product.archive_url()] = direct
        answers[_cddis(product)] = cddis
    options = {"distributors": BOTH}
    if case == "D":
        missing = tmp_path / "missing"
        options["earthdata_auth"] = distribution.EarthdataAuth.from_netrc(missing)
    with pytest.raises(data.NoProducts) as caught:
        _merge(
            Archive(answers),
            tmp_path / "record",
            NOON,
            [CENTER],
            on_center_error="record",
            **options,
        )
    absent = _absent(caught)
    assert (absent.reason, absent.source) == (reason, source)
    assert absent.failed == (source is not None)
    assert absent.to_dict()["source"] == (source and source.value)
    newest, *older = [product.issue for product in issues]
    asked = [(item[0], item[3]) for item in _short(absent.attempts)]
    first = [(DIRECT, newest), (CDDIS, None if case == "D" else newest)]
    if case == "F":
        assert asked == first
    elif case == "E":
        both = [(place, issue) for issue in older for place in BOTH]
        assert asked == first + both
    else:
        # The source that failed is not asked again.
        other = DIRECT if source is CDDIS else CDDIS
        assert asked == first + [(other, issue) for issue in older]

    with pytest.raises(data.DataError) as stopped:
        _merge(Archive(answers), tmp_path / "stop", NOON, [CENTER], **options)
    if source is None:
        assert _absent(stopped).to_dict() == absent.to_dict()
    else:
        assert data.describe_failure(stopped.value).type == reason


@pytest.mark.parametrize(
    ("answer", "sources", "reason", "source"),
    [
        (404, None, "product_not_published", None),
        (404, [CDDIS], "product_not_published", None),
        (410, None, "retired_endpoint", DIRECT),
        (503, None, "http_status", DIRECT),
        (401, [CDDIS], "authentication_required", CDDIS),
        (b"<html></html>", [DIRECT], "error_document", DIRECT),
    ],
)
def test_an_absent_center_with_one_source(tmp_path, answer, sources, reason, source):
    archive = _archive(answer, answer, older=(404, 404))
    options = {} if sources is None else {"distributors": sources}
    with pytest.raises(data.NoProducts) as caught:
        _merge(archive, tmp_path, NOON, [CENTER], on_center_error="record", **options)
    absent = _absent(caught)
    assert (absent.reason, absent.source) == (reason, source)
    issues = len(data._sp3_candidates(CENTER, NOON, None))
    assert len(absent.attempts) == (issues if source is None else 1)
    assert {item.source for item in absent.attempts} == set(sources or [DIRECT])


def test_a_source_without_the_product_of_an_absent_center(tmp_path):
    # CDDIS does not have the products of this center.
    with pytest.raises(data.NoProducts) as caught:
        _merge(
            Archive({}),
            tmp_path,
            NOON,
            ["wum_nrt"],
            distributors=[CDDIS],
            on_center_error="record",
        )
    absent = _absent(caught)
    assert (absent.reason, absent.source) == ("unsupported_distribution", CDDIS)
    assert absent.failed
    assert [item.error_type for item in absent.attempts] == [absent.reason]
    # It has no address there, and that of the FTP archive is another source's.
    assert absent.filename.startswith("WUM0MGXNRT_")
    assert absent.pattern == "primary_02D_05M"
    assert absent.url is None and absent.attempts[0].url is None


# The catalog has no address of this product at the direct archive, only at CDDIS.
OLD_DAY = dt.date(2022, 11, 26)
OLD_IGS, OLD_ESA = (data.mgex_sp3(center, OLD_DAY) for center in ("igs", "esa"))
OLD_URL = "https://cddis.nasa.gov/archive/gnss/products/2237/igs22376.sp3.Z"
ORDERS = [None, [DIRECT], [CDDIS], BOTH, [CDDIS, DIRECT]]


def _old_archive(cddis):
    if cddis is True:
        fixture = Path(__file__).parent / "fixtures" / "gnss_data"
        cddis = base64.b64decode((fixture / "igs22376.sp3.Z.b64").read_bytes())
    return Archive({OLD_ESA.archive_url(): _packed(OLD_ESA), OLD_URL: cddis})


def _listed(sources):
    return {} if sources is None else {"distributors": sources}


def _absent_igs(archive, folder, sources, **options):
    """The entry of the center beside one that only the direct archive has."""
    options |= _listed(sources) | {"on_center_error": "record"}
    try:
        _, report = _merge(archive, folder, OLD_DAY, ["igs", "esa"], **options)
    except data.NoProducts as error:
        assert sources == [CDDIS]
        return error.reasons[0]
    assert data.verify_merge_report(_stored(report))
    assert [item.center for item in report.contributors] == ["esa"]
    (absent,) = report.absent
    return absent


@pytest.mark.parametrize("sources", ORDERS)
@pytest.mark.parametrize("answer", [404, 503])
def test_a_center_without_an_address_at_one_source(tmp_path, sources, answer):
    archive = _old_archive(answer)
    absent = _absent_igs(archive, tmp_path / "r", sources)
    asked = [url for url in archive.urls if url != OLD_ESA.archive_url()]
    assert asked == ([OLD_URL] if CDDIS in (sources or []) else [])
    none = (DIRECT, "unsupported_distribution", None, None)

    def short(attempts):
        return [(a.source, a.error_type, a.status, a.url) for a in attempts]

    assert (absent.filename, absent.pattern) == ("igs22376.sp3", "canonical")
    if not asked:
        assert (absent.reason, absent.source) == ("unsupported_distribution", DIRECT)
        assert (absent.url, absent.http_status) == (None, None)
        assert short(absent.attempts) == [none]
    else:
        reason = "product_not_published" if answer == 404 else "http_status"
        assert (absent.reason, absent.url) == (reason, OLD_URL)
        failed = (CDDIS, reason, answer, OLD_URL)
        made = {DIRECT: none, CDDIS: failed}
        assert short(absent.attempts) == [made[source] for source in sources]
    if absent.failed:
        with pytest.raises(data.DataError) as stopped:
            _merge(archive, tmp_path / "s", OLD_DAY, ["igs"], **_listed(sources))
        assert data.describe_failure(stopped.value).type == absent.reason


@pytest.mark.parametrize("sources", ORDERS)
def test_a_center_without_an_address_at_one_source_offline(tmp_path, sources):
    archive = _old_archive(404)
    _merge(archive, tmp_path, OLD_DAY, ["esa"])
    archive.requests.clear()
    absent = _absent_igs(archive, tmp_path, sources, offline=True)
    assert archive.urls == []
    if CDDIS in (sources or []):
        assert (absent.reason, absent.url) == ("offline_cache_miss", OLD_URL)
    else:
        assert (absent.reason, absent.url) == ("unsupported_distribution", None)
    kinds = {DIRECT: "unsupported_distribution", CDDIS: "offline_cache_miss"}
    assert [item.error_type for item in absent.attempts] == [
        kinds[source] for source in sources or [DIRECT]
    ]


@pytest.mark.parametrize("sources", ORDERS)
def test_a_product_without_an_address_at_one_source(tmp_path, sources):
    archive = _old_archive(True)
    with archive.client() as client:

        def acquire():
            return distribution._acquire_catalog_product(
                OLD_IGS, cache_dir=tmp_path, http_client=client, **_listed(sources)
            ).provenance

        if CDDIS in (sources or []):
            assert acquire().original_url == OLD_URL
            assert archive.urls == [OLD_URL]
            _, report = _merge(archive, tmp_path, OLD_DAY, ["igs"], **_listed(sources))
            assert data.verify_merge_report(_stored(report))
            assert archive.urls == [OLD_URL]
            assert [item[:2] for item in _attempts(report)] == (
                [(DIRECT, "unsupported_distribution")] if sources[0] is DIRECT else []
            )
        else:
            with pytest.raises(distribution.UnsupportedDistribution):
                acquire()
            assert archive.urls == []


def test_an_absent_center_offline(tmp_path):
    final = data.mgex_sp3("cod", DAY)
    archive = Archive({final.archive_url(): _packed(final)})
    _merge(archive, tmp_path, NOON, ["cod"])
    _, report = _merge(
        archive, tmp_path, NOON, ["cod", CENTER], offline=True, distributors=BOTH
    )
    (absent,) = report.absent
    assert (absent.reason, absent.source) == ("offline_cache_miss", None)
    issues = len(data._sp3_candidates(CENTER, NOON, None))
    assert [(item.source, item.error_type) for item in absent.attempts] == [
        (source, "offline_cache_miss") for _ in range(issues) for source in BOTH
    ]
    assert data.verify_merge_report(_stored(report))


def test_the_only_product_of_a_center_has_the_pattern_canonical(tmp_path):
    archive = _archive(True, True)
    _, report = _merge(archive, tmp_path, NOON, [CENTER, "cod"])
    (absent,) = report.absent
    assert (absent.center, absent.pattern) == ("cod", "canonical")
    assert data.verify_merge_report(_stored(report))


def test_the_absent_centers_of_a_common_issue_have_all_their_attempts(tmp_path):
    both = [(DAY, "1200"), (DAY, "0600")]
    archive = _issues(esa_ult=both, igs_ult=both)
    archive.answers[_cddis(_product("1200", "gfz_ult"))] = 401
    # An older issue than the one that decides about the center.
    archive.answers[_product("0600", "gfz_ult").archive_url()] = 404
    del archive.answers[_product("1200", "igs_ult").archive_url()]
    _, report = _merge(
        archive,
        tmp_path / "a",
        NOON,
        ULTRA,
        common_issue=2,
        distributors=BOTH,
        on_center_error="record",
    )
    assert _served(report) == [("esa_ult", DAY, "0600"), ("igs_ult", DAY, "0600")]
    (absent,) = report.absent
    assert (absent.reason, absent.source) == ("authentication_required", CDDIS)
    attempts = _short(absent.attempts)
    assert attempts[:2] == [
        (DIRECT, "product_not_published", 404, "1200"),
        (CDDIS, "authentication_required", 401, "1200"),
    ]
    # CDDIS is not asked again.
    assert {item[0] for item in attempts[2:]} <= {DIRECT}
    assert data.verify_merge_report(_stored(report))


def test_no_common_issue_names_every_center_with_its_attempts(tmp_path):
    centers = ["cod", *ULTRA, "cod_ult"]
    archive = _issues(esa_ult=[(DAY, "1200"), (DAY, "0600")])
    for mode in ("stop", "record"):
        with pytest.raises(data.NoCommonIssue) as caught:
            _merge(
                archive,
                tmp_path / mode,
                NOON,
                centers,
                common_issue="all",
                on_center_error=mode,
            )
        reasons = {item.center: item for item in caught.value.reasons}
        # "cod" has no separate issues.
        assert list(reasons) == [*ULTRA, "cod_ult"]
        missing = [url for url in archive.urls if url not in archive.answers]
        attempts = [item.url for r in reasons.values() for item in r.attempts]
        assert sorted(attempts) == sorted(missing)
        for absent in reasons.values():
            assert absent.source is None
            if absent.reason == "no_candidate":
                assert absent.filename is None
            else:
                assert absent.url in [item.url for item in absent.attempts]
        archive.requests.clear()


def test_a_center_without_the_selected_issue_keeps_its_attempts(tmp_path):
    # cod_ult has only the issue 0000, and its first source fails for it.
    day = DAY - dt.timedelta(days=1)
    archive = _issues(esa_ult=[(day, "1800")], igs_ult=[(day, "1800")])
    archive.answers[_product("0000", "cod_ult").archive_url()] = 503
    archive.answers[_cddis(_product("0000", "cod_ult"))] = _packed(
        _product("0000", "cod_ult")
    )
    _, report = _merge(
        archive,
        tmp_path,
        dt.datetime(2026, 6, 25, 2, 0, 0),
        ["cod_ult", "esa_ult", "igs_ult"],
        common_issue=2,
        distributors=BOTH,
    )
    assert _served(report) == [("esa_ult", day, "1800"), ("igs_ult", day, "1800")]
    (absent,) = report.absent
    assert (absent.reason, absent.source, absent.failed) == (
        "no_candidate",
        None,
        False,
    )
    assert _short(absent.attempts) == [(DIRECT, "http_status", 503, "0000")]
    assert data.verify_merge_report(_stored(report))


@pytest.mark.parametrize("schema", [5, 6])
def test_what_schemas_5_and_6_accept(tmp_path, schema):
    record = _absent_report(tmp_path)
    record["schema_version"] = schema
    (absent,) = record["absent"]
    attempt, other = absent["attempts"]
    assert (absent["source"], attempt["source"]) == ("direct", "direct")
    assert (other["source"], other["status"]) == ("nasa_cddis", 404)
    missing = dict(attempt, error_type="product_not_published", status=404)
    login = dict(
        attempt, source="nasa_cddis", error_type="authentication_required", status=401
    )
    not_there = {
        "reason": "product_not_published",
        "http_status": 404,
        "source": None,
        "attempts": [missing],
    }
    nothing = dict.fromkeys(("filename", "pattern", "url", "http_status", "source"))
    not_carried = {
        "reason": "unsupported_distribution",
        "http_status": None,
        "url": None,
        "attempts": [
            dict(attempt, error_type="unsupported_distribution", status=None, url=None)
        ],
    }
    unnamed = not_carried | {"filename": None, "pattern": None}

    def accepted(center=None, **changes):
        value = copy.deepcopy(record)
        value["absent"][0].update(copy.deepcopy(changes))
        if center is not None:
            value["absent"][0]["center"] = center
            value["requested_centers"][1] = center
        _state_outcomes(value)
        return data.verify_merge_report(value)

    assert accepted()
    assert accepted(**not_there)
    assert accepted(**not_there | {"attempts": [missing, other]})
    assert accepted(attempts=[missing | {"source": "nasa_cddis"}, attempt])
    assert accepted(attempts=[attempt | {"url": None}])
    assert accepted(reason="no_candidate", attempts=[], **nothing)
    assert accepted(**not_carried)
    assert accepted(**unnamed)
    # The center may have been asked for issues that a source gave.
    assert accepted("gfz_ult", reason="no_candidate", attempts=[attempt], **nothing)
    for refused in (
        {"source": None},
        {"source": "nasa_cddis"},
        {"source": "elsewhere"},
        {"attempts": []},
        {"attempts": None},
        {"attempts": [missing]},
        {"attempts": [attempt | {"status": 500}]},
        {"attempts": [attempt | {"url": attempt["url"] + "x"}]},
        # The first failure is the reason.
        {"attempts": [login, attempt]},
        # The source is not asked again after this failure.
        {"attempts": [attempt, missing]},
        # A wrong checksum ends the walk and is its result.
        {"attempts": [attempt, login | {"error_type": "checksum_mismatch"}]},
        {"attempts": [login | {"error_type": "checksum_mismatch"}, attempt]},
        # An attempt follows the rules of a contributor's.
        {"attempts": [attempt | {"status": 600}]},
        {"attempts": [attempt | {"authorization": "secret"}]},
        {"pattern": None},
        {"url": None},
        {"url": None, "attempts": [attempt | {"url": None}]},
        not_there | {"url": None, "attempts": [missing | {"url": None}]},
        # A source that does not carry the product has no address for it.
        not_carried | {"url": attempt["url"]},
        not_carried | {"attempts": [not_carried["attempts"][0] | {"url": URL}]},
        not_carried | {"pattern": None},
        not_carried | {"filename": None},
        unnamed | {"url": attempt["url"]},
        {"filename": None, "pattern": None, "url": None},
        not_there | {"source": "direct"},
        not_there | {"attempts": [missing, attempt]},
        # The first source of the last candidate says that it is not there.
        not_there | {"attempts": [other, missing]},
        not_there | {"attempts": [missing, missing | {"url": attempt["url"] + "x"}]},
        {"reason": "no_candidate", "attempts": [attempt], **nothing},
    ):
        assert not accepted(**refused), refused
    # A rejected attempt ended every walk up to schema 5. Since schema 6 the walk goes
    # on if the first source lacks the candidate.
    wrong = login | {"error_type": "checksum_mismatch", "status": None}
    rejected = {
        "reason": "checksum_mismatch",
        "http_status": None,
        "source": "nasa_cddis",
    }
    offline = missing | {"error_type": "offline_cache_miss", "status": None}
    late = attempt | {"error_type": "http_status", "status": 503}
    for attempts, right in (
        ([wrong], True),
        ([missing, wrong], True),
        ([missing, missing, wrong], True),
        ([missing, wrong, missing], schema == 6),
        ([missing, wrong, missing, wrong], schema == 6),
        ([offline, wrong, offline, wrong], schema == 6),
        ([missing, wrong, late, other], schema == 6),
        ([missing, wrong, late, wrong], schema == 6),
        ([wrong, missing], False),
        ([late, wrong, other], False),
        ([missing, wrong, wrong | {"error_type": "cache_read_failure"}], False),
    ):
        assert accepted(attempts=attempts, **rejected) == right, attempts
    assert not accepted(**not_there | {"attempts": [missing, wrong, missing]})
    for name in ("source", "attempts"):
        value = copy.deepcopy(record)
        del value["absent"][0][name]
        _state_outcomes(value)
        assert not data.verify_merge_report(value)


def test_every_attempt_of_schema_6_states_its_outcome(tmp_path):
    record = _absent_report(tmp_path)

    def facts(value):
        return value["contributors"][0]["acquisition_facts"]["attempts"][0]

    for attempt in (facts, lambda value: value["absent"][0]["attempts"][0]):
        for change in (None, "rejected", "", 1, "offline_miss"):
            value = copy.deepcopy(record)
            if change is None:
                del attempt(value)["outcome"]
            else:
                attempt(value)["outcome"] = change
            assert not data.verify_merge_report(value)
        # The earlier schemas do not have it.
        value = copy.deepcopy(record)
        value["schema_version"] = 5
        _state_outcomes(value)
        assert data.verify_merge_report(value)
        attempt(value)["outcome"] = attempt(record)["outcome"]
        assert not data.verify_merge_report(value)
    (first, second) = record["contributors"][0]["acquisition_facts"]["attempts"]
    assert (first["outcome"], second["outcome"]) == ("not_published", "login_failed")
    assert distribution.SourceFailure.from_dict(first).to_dict() == first
    del first["outcome"]
    assert distribution.SourceFailure.from_dict(first).outcome == "not_published"
    with pytest.raises(ValueError, match="outcome"):
        distribution.SourceFailure.from_dict(first | {"outcome": "rejected"})
    # A name that only reports of schemas 1 and 2 have.
    assert distribution.SourceFailure(DIRECT, "transport", "text").outcome is None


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


@pytest.mark.parametrize("mode", ["stop", "record"])
@pytest.mark.parametrize("center", ["wum_nrt", "igs_ult"])
@pytest.mark.parametrize("timed", [False, True])
def test_a_center_without_a_naming_convention_for_the_date(
    tmp_path, mode, center, timed
):
    day = dt.date(2024, 6, 25) if center == "wum_nrt" else OLD_DAY
    esa = data.mgex_sp3("esa", day)
    archive = Archive({esa.archive_url(): _packed(esa)})
    target = dt.datetime.combine(day, dt.time(12)) if timed else day
    centers = [center, "esa"]
    _, report = _merge(archive, tmp_path, target, centers, on_center_error=mode)
    assert archive.urls == [esa.archive_url()]
    assert [item.center for item in report.contributors] == ["esa"]
    unavailable = data.AbsentCenter(center, None, "catalog_unavailable")
    assert report.absent == [unavailable]
    assert not unavailable.failed
    assert (unavailable.source, unavailable.attempts) == (None, ())
    assert data.verify_merge_report(_stored(report))
    with pytest.raises(data.NoProducts) as caught:
        _merge(archive, tmp_path, target, [center], on_center_error=mode)
    assert caught.value.reasons == [unavailable]
    # Any other refusal of the catalog is one of the call.
    with pytest.raises(data.UnsupportedProduct):
        _merge(archive, tmp_path, target, centers, sample="7X", on_center_error=mode)


# --- the list of sources -------------------------------------------------


@pytest.mark.parametrize("mode", ["stop", "record"])
def test_a_list_names_each_source_once(tmp_path, mode):
    archive = _archive(True, True)
    cddis = distribution.Distribution.nasa_cddis()
    options = {"cache_dir": str(tmp_path), "retries": 1}
    for sources in ([CDDIS, DIRECT, CDDIS], [DIRECT, DIRECT], [CDDIS, cddis]):
        listed = {"distributors": sources}
        with pytest.raises(ValueError, match="each source once"):
            data.fetch(NEWEST, **options, **listed)
        with archive.client() as client:
            with pytest.raises(ValueError, match="each source once"):
                data.fetch_ionex(
                    "cod_prd1", DAY, http_client=client, **options, **listed
                )
        for more in ({}, {"common_issue": "all"}):
            more = more | listed | {"on_center_error": mode}
            with pytest.raises(ValueError, match="each source once"):
                _merge(archive, tmp_path, NOON, [CENTER], **more)
    with archive.client() as client:
        with pytest.raises(ValueError, match="each source once"):
            data.fetch_merged_sp3_file(
                NOON,
                [CENTER],
                tmp_path / "result.sp3",
                http_client=client,
                on_center_error=mode,
                distributors=[CDDIS, CDDIS],
                **options,
            )
    assert archive.urls == []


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
    # The failure read from the record has its outcome.
    failure = distribution.SourceFailure.from_dict(attempt | {"detail": "connection"})
    assert failure.outcome == "unavailable"


# --- report schemas 4 to 6 -----------------------------------------------


def _state_outcomes(record):
    """Give every attempt of a record the outcome its schema wants."""
    lists = [item["acquisition_facts"]["attempts"] for item in record["contributors"]]
    lists += [absent.get("attempts") for absent in record["absent"]]
    for attempt in (item for attempts in lists for item in attempts or ()):
        attempt.pop("outcome", None)
        if record["schema_version"] >= 6:
            attempt["outcome"] = _sidereon._failure_outcome(
                attempt["error_type"],
                attempt["source"],
                attempt["status"],
                attempt.get("detail"),
                attempt["url"],
            )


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


def _as_schema_4(record):
    value = copy.deepcopy(record)
    value["schema_version"] = 4
    for absent in value["absent"]:
        del absent["source"], absent["attempts"]
    _state_outcomes(value)
    return value


def test_what_schema_4_accepts(tmp_path):
    record = _as_schema_4(_absent_report(tmp_path))
    assert data.verify_merge_report(record)
    not_carried = {"reason": "unsupported_distribution", "http_status": None}
    for new, right in (({}, True), ({"url": None}, False)):
        value = copy.deepcopy(record)
        value["absent"][0].update(not_carried | new)
        assert data.verify_merge_report(value) == right
    for new in ({"source": "direct"}, {"attempts": []}):
        value = copy.deepcopy(record)
        value["absent"][0].update(new)
        assert not data.verify_merge_report(value)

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
