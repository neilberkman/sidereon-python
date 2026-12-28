"""The steps of a product download as functions of their own."""

import datetime as dt
from dataclasses import replace

import pytest
import sidereon.acquisition as steps
import sidereon.data as data
import sidereon.distribution as distribution
import sidereon.exact_cache as exact_cache
from sidereon import _sidereon

DIRECT = distribution.DistributionSource.DIRECT
CDDIS = distribution.DistributionSource.NASA_CDDIS
DAY = dt.date(2026, 7, 12)


def test_the_enums_have_the_names_of_the_engine():
    enums = steps.FailureKind, steps.SourceOutcome, steps.CenterAbsenceReason
    for enum, codes in zip(enums, _sidereon._acquisition_codes()):
        assert [member.value for member in enum] == codes


def test_failures():
    kinds = steps.FailureKind
    decide = steps.failure_from_status
    assert decide(200, credentials_stated=False) is None
    assert decide(404, credentials_stated=False) == (kinds.PRODUCT_NOT_PUBLISHED, None)
    assert decide(401, credentials_stated=False)[0] is kinds.AUTHENTICATION_REQUIRED
    assert decide(401, credentials_stated=True)[0] is kinds.AUTHENTICATION_FAILED
    assert decide(999, credentials_stated=False) == (
        kinds.TRANSPORT_FAILURE,
        "http_999",
    )
    assert [steps.is_retryable_status(code) for code in (404, 408, 429, 503)] == [
        False,
        True,
        True,
        True,
    ]
    assert kinds.CACHE_WRITE_FAILURE.is_own_host
    assert not kinds.HTTP_STATUS.is_own_host

    outcome = steps.failure_outcome
    assert outcome(kinds.PRODUCT_NOT_PUBLISHED, DIRECT, status=404) is (
        steps.SourceOutcome.NOT_PUBLISHED
    )
    assert outcome(kinds.TRANSPORT_FAILURE, DIRECT, detail="timeout") is (
        steps.SourceOutcome.UNAVAILABLE
    )
    with pytest.raises(ValueError, match="belongs to a transport failure"):
        outcome(kinds.HTTP_STATUS, DIRECT, detail="timeout")
    with pytest.raises(ValueError, match="unknown detail"):
        outcome(kinds.TRANSPORT_FAILURE, DIRECT, detail="slow")


def test_absences():
    reasons = steps.CenterAbsenceReason
    failure = steps.FailureKind.HTTP_STATUS
    assert reasons.from_failure(failure) is reasons.HTTP_STATUS
    assert reasons.HTTP_STATUS.failure is failure
    assert reasons.HTTP_STATUS.is_failure
    assert reasons.from_failure(steps.FailureKind.CACHE_READ_FAILURE) is None
    assert reasons.NO_CANDIDATE.failure is None
    assert not reasons.PRODUCT_NOT_PUBLISHED.is_failure


def test_addresses():
    url = data.mgex_sp3("cod", DAY).archive_url()
    target = steps.request_target(DIRECT, url)
    assert (target.url, target.credentials) == (url, steps.CredentialScope.NONE)
    assert target.host in url
    with pytest.raises(steps.MalformedUrl):
        steps.request_target(DIRECT, url.replace("https", "http"))

    archive = "https://cddis.nasa.gov/archive/gnss/products/2427/file.gz"
    login = "https://urs.earthdata.nasa.gov/oauth/authorize?code=secret"

    def follow(followed):
        return steps.redirect_target(
            CDDIS, archive, login, redirects_followed=followed, status=302
        )

    target = follow(0)
    assert target.credentials is steps.CredentialScope.EARTHDATA_LOGIN
    assert target.url == login
    assert "secret" not in repr(target)
    with pytest.raises(steps.RedirectPolicyFailure):
        follow(steps.MAX_REDIRECTS)
    with pytest.raises(ValueError, match="0 to 255"):
        follow(-1)
    with pytest.raises(steps.RedirectPolicyFailure):
        steps.redirect_target(
            CDDIS, archive, "https://example.org/", redirects_followed=0, status=302
        )


def _walk(answers, candidates, sources):
    attempts = []
    while True:
        step = steps.candidate_walk_step(candidates, sources, attempts)
        if not isinstance(step, steps.AskSource):
            return step, attempts
        outcome = answers.get((step.candidate, step.source))
        attempts.append(steps.CandidateAttempt(step.candidate, step.source, outcome))
        if outcome is None:
            return step, attempts


def test_the_walk_over_the_candidates():
    absent = steps.SourceOutcome.NOT_PUBLISHED
    missing = dict.fromkeys([(0, 0), (0, 1)], absent)
    step, attempts = _walk(missing, 2, 2)
    assert attempts[-1] == steps.CandidateAttempt(1, 0)
    assert len(attempts) == 3
    missing |= dict.fromkeys([(1, 0), (1, 1)], absent)
    step, attempts = _walk(missing, 2, 2)
    assert step == steps.WalkExhausted(None)
    assert len(attempts) == 4
    failed = {(0, 0): steps.SourceOutcome.CACHE_FAILED}
    assert _walk(failed, 2, 2)[0] == steps.WalkStopped(0)


def test_the_sources_of_an_exact_product():
    outcomes = steps.SourceOutcome
    assert steps.catalog_source_continues(outcomes.UNAVAILABLE)
    assert not steps.catalog_source_continues(outcomes.CACHE_FAILED)
    decide = steps.deciding_catalog_attempt
    assert decide([outcomes.NOT_PUBLISHED, outcomes.UNAVAILABLE]) == 1
    assert decide([outcomes.NOT_PUBLISHED, outcomes.NOT_PUBLISHED]) is None
    with pytest.raises(ValueError):
        decide([])


def test_the_newest_common_issue():
    target = dt.datetime(2026, 7, 12, 13)
    outcomes = steps.CenterIssueOutcome
    plan = steps.CommonIssuePlan(["esa_ult", "gfz_ult"], target)
    asked = []
    while isinstance(probe := plan.step(), steps.ProbeIssue):
        asked.append(probe)
        newest = (probe.date, probe.issue) == (asked[0].date, asked[0].issue)
        late = newest and probe.center == asked[-1].center and len(asked) > 1
        plan.record(probe, outcomes.ABSENT if late else outcomes.AVAILABLE)
    assert isinstance(probe, steps.IssueSelected)
    assert probe.centers == ("esa_ult", "gfz_ult")
    assert (probe.date, probe.issue) < (asked[0].date, asked[0].issue)

    plan = steps.CommonIssuePlan(["esa_ult"], target)
    probe = plan.step()
    with pytest.raises(ValueError, match="current issue probe"):
        plan.record(replace(probe, issue="0000"), outcomes.AVAILABLE)
    assert plan.step() == probe
    plan.record(probe, outcomes.FAILED)
    assert plan.step() == steps.NoCommonIssueLeft()
    with pytest.raises(TypeError, match="datetime"):
        steps.CommonIssuePlan(["esa_ult"], DAY)


def test_candidates():
    issues = data.ultra_issue_candidates("esa_ult", dt.datetime(2026, 7, 12, 13))
    assert issues[0] == (DAY, "1200")
    assert issues == sorted(issues, reverse=True)
    products = data.ultra_sp3_candidates("esa_ult", *issues[0])
    assert products and all(product.issue == "1200" for product in products)
    with pytest.raises(data.UnsupportedProduct):
        data.ultra_issue_candidates("cod", dt.datetime(2026, 7, 12))
    assert data.gim_date_candidates("cod", DAY, 2) == [
        DAY,
        dt.date(2026, 7, 11),
        dt.date(2026, 7, 10),
    ]


def test_station_observations():
    found = data.station_observations("WTZR00DEU", dt.date(2024, 2, 29))
    assert found.filename == "WTZR00DEU_R_20240600000_01D_30S_MO.crx"
    assert found.url.endswith("/2024/060/" + found.filename + ".gz")
    assert (found.sample, found.protocol) == ("30S", "https")
    stated = data.station_observations("WTZR00DEU", DAY, sample="01S")
    assert "_01S_" in stated.filename
    with pytest.raises(data.UnsupportedProduct):
        data.station_observations("WTZR", DAY)


def test_a_commit_record_binds_the_contents():
    identity = distribution.identity(data.mgex_sp3("cod", DAY))
    entry = "0123456789abcdef" * 2
    contents = b"product", b"archive", b"provenance"
    record = exact_cache.build_commit_record(identity, DIRECT, entry, *contents)
    commit = exact_cache.verify_commit_record(identity, DIRECT, record, *contents)
    assert commit.entry_id == entry
    assert commit.source == DIRECT.value
    assert commit.identity_sha256 == exact_cache.identity_sha256(identity)
    assert commit.product_byte_length == len(contents[0])
    other = distribution.identity(data.mgex_sp3("cod", dt.date(2026, 7, 11)))
    changed = b"Product", *contents[1:]
    for refused in (
        (other, DIRECT, record, *contents),
        (identity, CDDIS, record, *contents),
        (identity, DIRECT, record, *changed),
        (identity, DIRECT, record[:-3], *contents),
    ):
        with pytest.raises(exact_cache.CacheFormatError):
            exact_cache.verify_commit_record(*refused)
    with pytest.raises(ValueError):
        exact_cache.build_commit_record(identity, DIRECT, "entry", *contents)


def test_a_published_entry_has_that_record(tmp_path):
    identity = distribution.identity(data.mgex_sp3("cod", DAY))
    stable = tmp_path / identity.key / identity.official_filename
    contents = b"product", b"archive", b"provenance"
    with exact_cache.entry_lock(stable, identity, DIRECT) as cache:
        entry = cache.publish(*contents)
    record = exact_cache.build_commit_record(
        identity, DIRECT, entry.entry_id, *contents
    )
    stored = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert record in [path.read_bytes() for path in stored]
