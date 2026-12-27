"""One login at CDDIS for each call of a fetch, and the walk behind it.

Every download is answered by an in-process transport; there is no network.
"""

import datetime as dt
import gzip
import json
import logging
import pickle
import traceback

import httpx
import pytest
import sidereon.data as data
import sidereon.distribution as distribution
from test_fetch_options import (
    BOTH,
    CDDIS,
    DIRECT,
    IONEX,
    SP3,
    _cddis,
    _packed,
    _stored,
    ionex_for,
)

TARGET = dt.datetime(2026, 12, 24, 23, 7)
CENTERS = ["esa_ult", "gfz_ult"]
SECRET = "session-value"
LOGIN = "https://urs.earthdata.nasa.gov/oauth/authorize?client=a"


class LoginArchive:
    """CDDIS behind its login, and direct archives without one.

    An address of CDDIS leads to the login host unless the request has the newest
    session cookie. ``answers`` maps an address to a status or content.
    """

    def __init__(self, answers=(), cddis=404):
        self.answers = dict(answers)
        self.cddis = cddis
        self.requests = []
        self.logins = 0
        self.refused_logins = 0
        #: How many files one session gives.
        self.files = None
        self.attributes = "Path=/; Secure"
        self.left = 0
        self.wanted = None

    def __call__(self, request):
        self.requests.append(request)
        url = str(request.url)
        cookie = request.headers.get("cookie")
        if request.url.host == "urs.earthdata.nasa.gov":
            assert cookie is None or SECRET not in cookie
            assert request.headers["authorization"].startswith("Basic ")
            self.logins += 1
            if self.refused_logins:
                self.refused_logins -= 1
                return self._answer(request, 401)
            return self._redirect("https://cddis.nasa.gov/proxyauth?code=1")
        if request.url.path == "/proxyauth":
            self.left = self.files
            return self._redirect(
                self.wanted,
                **{"set-cookie": f"s={SECRET}{self.logins}; {self.attributes}"},
            )
        if request.url.host != "cddis.nasa.gov":
            assert cookie is None
            return self._answer(request, self.answers.get(url, 404))
        if cookie != f"s={SECRET}{self.logins}" or self.left == 0:
            self.wanted = url
            return self._redirect(LOGIN)
        if self.left is not None:
            self.left -= 1
        return self._answer(request, self.answers.get(url, self.cddis))

    @staticmethod
    def _redirect(location, **headers):
        return httpx.Response(302, headers={"location": location, **headers})

    @staticmethod
    def _answer(request, answer):
        if isinstance(answer, list):
            answer = answer.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return httpx.Response(answer, request=request)
        return httpx.Response(200, request=request, content=answer)

    def asked(self, host="cddis.nasa.gov"):
        """The files asked for at a host, each once."""
        urls = [
            str(request.url)
            for request in self.requests
            if (request.url.host == host) and request.url.path != "/proxyauth"
        ]
        return list(dict.fromkeys(urls))


@pytest.fixture
def serve(monkeypatch):
    real_client = httpx.Client

    def use(archive):
        monkeypatch.setattr(
            distribution.httpx,
            "Client",
            lambda **options: real_client(
                transport=httpx.MockTransport(archive), **options
            ),
        )
        return archive

    return use


@pytest.fixture
def auth(tmp_path):
    path = tmp_path / "netrc"
    path.write_text(
        "machine urs.earthdata.nasa.gov login someone password netrc-secret\n"
    )
    return distribution.EarthdataAuth.from_netrc(path)


def _candidates(center):
    return data._sp3_candidates(center, TARGET, None)


def _merge(auth, folder, centers=CENTERS, **options):
    options.setdefault("distributors", BOTH)
    options.setdefault("on_center_error", "record")
    return data.fetch_merged_sp3(
        TARGET,
        centers,
        cache_dir=str(folder),
        earthdata_auth=auth,
        backoff_s=0,
        **options,
    )


def test_one_login_for_all_centers_and_candidates(tmp_path, serve, auth):
    archive = serve(LoginArchive())
    with pytest.raises(data.NoProducts) as caught:
        _merge(auth, tmp_path)
    counts = [len(_candidates(center)) for center in CENTERS]
    assert archive.logins == 1
    assert len(archive.asked()) == sum(counts) == 24
    assert [(item.reason, len(item.attempts)) for item in caught.value.reasons] == [
        ("product_not_published", 2 * count) for count in counts
    ]
    assert {
        attempt.outcome for item in caught.value.reasons for attempt in item.attempts
    } == {"not_published"}


def test_a_wrong_file_at_the_second_source_keeps_the_older_products(
    tmp_path, serve, auth
):
    older = {center: _candidates(center)[2] for center in CENTERS}
    archive = serve(
        LoginArchive(
            {product.archive_url(): _packed(product) for product in older.values()},
            cddis=gzip.compress(b"no orbit file"),
        )
    )
    _, report = _merge(auth, tmp_path)
    assert archive.logins == 1
    assert report.absent == []
    for contributor, product in zip(report.contributors, older.values()):
        assert contributor.filename == product.canonical_filename()
        assert contributor.artifact_identity.distribution_source is DIRECT
        attempts = contributor.acquisition_facts.attempts
        assert [(item.source, item.error_type, item.outcome) for item in attempts] == [
            (DIRECT, "product_not_published", "not_published"),
            (CDDIS, "product_validation_failure", "rejected"),
        ] * 2
    record = _stored(report)
    assert record["schema_version"] == 6
    assert data.verify_merge_report(record)

    # Without an older product the first failure is the result.
    archive = serve(LoginArchive(cddis=gzip.compress(b"no orbit file")))
    with pytest.raises(data.NoProducts) as caught:
        _merge(auth, tmp_path / "none")
    assert archive.logins == 1
    for center, item in zip(CENTERS, caught.value.reasons):
        newest = _candidates(center)[0]
        assert (item.reason, item.source) == ("product_validation_failure", CDDIS)
        assert item.filename == newest.canonical_filename()
        assert item.url == _cddis(newest)
        assert len(item.attempts) == 2 * len(_candidates(center))
    with pytest.raises(distribution.ProductValidationFailure):
        _merge(auth, tmp_path / "stop", on_center_error="stop")


def test_a_session_that_ends_in_the_middle_is_renewed(tmp_path, serve, auth):
    archive = serve(LoginArchive())
    archive.files = 13
    with pytest.raises(data.NoProducts) as caught:
        _merge(auth, tmp_path)
    assert archive.logins == 2
    assert len(archive.asked()) == 24
    assert all(item.reason == "product_not_published" for item in caught.value.reasons)


@pytest.mark.parametrize(
    ("attributes", "logins"),
    [
        ("Path=/; Secure; Max-Age=600", 1),
        ("Path=/; Secure; Expires=Wed, 01 Jan 2098 00:00:00 GMT", 1),
        ("Path=/; Secure; Expires=no date", 1),
        # The age counts before the date.
        ("Path=/; Secure; Expires=Sat, 01 Jan 2000 00:00:00 GMT; Max-Age=600", 1),
    ],
)
def test_the_life_of_a_cookie(tmp_path, serve, auth, attributes, logins):
    archive = serve(LoginArchive())
    archive.attributes = attributes
    with pytest.raises(data.NoProducts):
        _merge(auth, tmp_path)
    assert archive.logins == logins


def test_a_failed_login_is_not_kept(tmp_path, serve, auth):
    archive = serve(LoginArchive())
    archive.refused_logins = 1
    with pytest.raises(data.NoProducts) as caught:
        _merge(auth, tmp_path)
    first, second = caught.value.reasons
    assert (first.reason, first.source) == ("authentication_failed", CDDIS)
    assert [item.outcome for item in first.attempts].count("login_failed") == 1
    assert second.reason == "product_not_published"
    assert archive.logins == 2

    # Nor is the session that a refusal of the archive follows.
    refused = _cddis(_candidates("esa_ult")[3])
    archive = serve(LoginArchive({refused: 403}))
    with pytest.raises(data.NoProducts):
        _merge(auth, tmp_path)
    assert archive.logins == 2


def test_two_calls_have_two_sessions(tmp_path, serve, auth):
    archive = serve(LoginArchive())
    for calls in (1, 2):
        with pytest.raises(data.NoProducts):
            _merge(auth, tmp_path)
        assert archive.logins == calls


def test_a_common_issue_needs_one_login(tmp_path, serve, auth):
    archive = serve(LoginArchive())
    with pytest.raises(data.NoCommonIssue):
        _merge(auth, tmp_path, common_issue="all")
    assert archive.logins == 1
    assert len(archive.asked()) > len(CENTERS)


def test_retries_of_a_download_need_one_login(tmp_path, serve, auth):
    archive = serve(LoginArchive({_cddis(SP3): [503, 503, _packed(SP3)]}))
    acquired = distribution.acquire(
        distribution.request(SP3, [CDDIS]),
        cache_dir=tmp_path,
        earthdata_auth=auth,
        retries=3,
        backoff_s=0,
    )
    assert acquired.provenance.distribution_source is CDDIS
    assert archive.logins == 1
    archive.answers[_cddis(SP3)] = [503, _packed(SP3)]
    data.fetch(
        SP3,
        cache_dir=str(tmp_path / "fetch"),
        distributors=BOTH,
        earthdata_auth=auth,
        retries=2,
        backoff_s=0,
    )
    assert archive.logins == 2


def test_the_days_of_a_map_need_one_login(tmp_path, serve, auth):
    archive = serve(LoginArchive())
    oldest = data.product("cod_prd1", "ionex", IONEX.date - dt.timedelta(days=2))
    archive.answers[_cddis(oldest)] = gzip.compress(ionex_for(oldest), mtime=0)
    data.fetch_ionex(
        "cod_prd1",
        IONEX.date,
        lookback=2,
        cache_dir=str(tmp_path),
        distributors=BOTH,
        earthdata_auth=auth,
    )
    assert archive.logins == 1
    assert len(archive.asked()) == 3


def test_the_client_of_the_caller_keeps_its_own_cookies(tmp_path, auth):
    archive = LoginArchive()
    with httpx.Client(transport=httpx.MockTransport(archive)) as client:
        client.cookies.set("own", "1", domain="example.org")
        for _ in range(2):
            with pytest.raises(data.NoProducts):
                _merge(auth, tmp_path, http_client=client)
        assert client.cookies.get("own") == "1"
        assert client.cookies.get("s") == f"{SECRET}1"
        assert not client.is_closed
    # The client of the caller is the session, also after the call.
    assert archive.logins == 1
    assert all(
        "own" not in request.headers.get("cookie", "") for request in archive.requests
    )


def test_a_session_is_no_option_of_a_fetch(tmp_path):
    session = distribution._LoginSession()
    with pytest.raises(TypeError, match="login_session"):
        _merge(None, tmp_path, login_session=session)
    with pytest.raises(TypeError, match="login_session"):
        data.fetch_ionex("cod_prd1", IONEX.date, login_session=session)


@pytest.mark.parametrize(
    ("answer", "reason"),
    [(503, "http_status"), (httpx.ConnectError("no"), "transport_failure")],
)
def test_a_dead_archive_is_asked_once_in_a_merge(tmp_path, serve, auth, answer, reason):
    archive = serve(LoginArchive(cddis=answer))
    with pytest.raises(data.NoProducts) as caught:
        _merge(auth, tmp_path, retries=1)
    assert (archive.logins, len(archive.asked())) == (1, 1)
    for item, center in zip(caught.value.reasons, CENTERS):
        failed = [entry for entry in item.attempts if entry.outcome == "unavailable"]
        assert [entry.error_type for entry in failed] == [reason]
        # The attempt names the file of its own center.
        assert failed[0].url == _cddis(_candidates(center)[0])
    assert "not asked again" in failed[0].message


def test_a_dead_archive_does_not_hide_the_cache_of_another_center(
    tmp_path, serve, auth
):
    product = _candidates("gfz_ult")[0]
    serve(LoginArchive({_cddis(product): _packed(product)}))
    _merge(auth, tmp_path, centers=["gfz_ult"], distributors=[CDDIS])
    archive = serve(LoginArchive(cddis=503))
    _, report = _merge(auth, tmp_path, retries=1, distributors=[CDDIS])
    assert len(archive.asked()) == 1
    assert [item.center for item in report.contributors] == ["gfz_ult"]


def test_no_output_has_a_cookie(tmp_path, serve, auth, caplog, monkeypatch):
    sessions = []
    make = distribution._LoginSession

    def recorded():
        sessions.append(make())
        return sessions[-1]

    monkeypatch.setattr(distribution, "_LoginSession", recorded)
    caplog.set_level(logging.DEBUG)
    texts = []
    product = _candidates("gfz_ult")[1]
    archive = serve(LoginArchive({_cddis(product): _packed(product)}))
    _, report = _merge(auth, tmp_path / "ok")
    texts += [repr(report), str(report), json.dumps(report.to_dict())]
    texts.append(pickle.dumps(report.to_dict()).decode("latin-1"))
    for answer in (404, 401, 503, 400, b"<html></html>", httpx.ReadError("reset")):
        archive = serve(LoginArchive(cddis=answer))
        for policy in ("stop", "record"):
            with pytest.raises(data.DataError) as caught:
                _merge(auth, tmp_path / "failed", retries=1, on_center_error=policy)
            error = caught.value
            texts += [repr(error), str(error), repr(vars(error))]
            texts += traceback.format_exception(type(error), error, error.__traceback__)
        assert archive.logins >= 2
    texts += [repr(session) + str(session) + repr(vars(make)) for session in sessions]
    texts.append(caplog.text)
    for folder in ("ok", "failed"):
        for path in (tmp_path / folder).rglob("*"):
            if path.is_file():
                texts.append(path.read_bytes().decode("latin-1"))
    assert len(sessions) == 13
    for text in texts:
        assert SECRET not in text
        assert "netrc-secret" not in text
