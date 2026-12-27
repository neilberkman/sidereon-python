"""Redirect rules, source lists, common issues and open format versions.

Every download is answered by an in-process transport that records what it was
asked; there is no network.
"""

import dataclasses
import datetime as dt
import gzip
import itertools
import json
import math
import os
from pathlib import Path

import httpx
import pytest
import sidereon
import sidereon.data as data
import sidereon.distribution as distribution
import sidereon.exact_cache as exact_cache
from _helpers import CORE_FIXTURES
from test_ftp_transport import _FakeFtp

DIRECT = distribution.DistributionSource.DIRECT
CDDIS = distribution.DistributionSource.NASA_CDDIS
AGENCY = {"cod": "AIUB", "esa": "ESOC", "gfz": "GFZ", "igs": "IGS", "wum": "WHU"}
SECONDS = {"M": 60, "H": 3600, "D": 86_400}


def _seconds(text):
    return int(text[:2]) * SECONDS[text[2]]


def sp3_for(product, version="d"):
    """A small synthetic product that answers the exact identity of `product`."""
    identity = distribution._catalog_product_identity(product)
    offset = data.sp3_content_start_convention(
        product.center, product.date, issue=product.issue
    ).content_start_offset_s
    issue = identity.issue or "0000"
    start = dt.datetime(
        product.date.year,
        product.date.month,
        product.date.day,
        int(issue[:2]),
        int(issue[2:]),
    ) + dt.timedelta(seconds=offset)
    step = _seconds(identity.sample)
    count = _seconds(identity.span) // step
    elapsed = start - dt.datetime(1980, 1, 6)
    week, tow = divmod(int(elapsed.total_seconds()), 604_800)
    mjd = (start.date() - dt.date(1858, 11, 17)).days
    day_fraction = (start.hour * 3600 + start.minute * 60) / 86_400

    def stamp(epoch):
        return (
            f"{epoch.year:4d}{epoch.month:3d}{epoch.day:3d}"
            f"{epoch.hour:3d}{epoch.minute:3d}{epoch.second:12.8f}"
        )

    satellites = ["G01", "G02", "G03", "G04"]
    ids = "".join(satellites) + "  0" * (17 - len(satellites))
    lines = [
        f"#{version}P{stamp(start)}{count:8d} ORBIT IGS14 FIT "
        f"{AGENCY[product.center[:3]]:>4}",
        f"## {week:4d} {float(tow):14.8f} {float(step):14.8f} "
        f"{mjd:5d} {day_fraction:15.13f}",
        f"+   {len(satellites):2d}   {ids}",
        *["+        " + "  0" * 17] * 4,
        *["++       " + "  0" * 17] * 5,
        "%c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc",
        "%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc",
        "%f  1.2500000  1.025000000  0.00000000000  0.000000000000000",
        "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000",
        *["%i    0    0    0    0      0      0      0      0         0"] * 2,
        *["/* " + "C" * 57] * 4,
    ]
    for index in range(count):
        epoch = start + dt.timedelta(seconds=index * step)
        lines.append(f"*  {stamp(epoch)}")
        turn = math.tau * (epoch - dt.datetime(2000, 1, 1)).total_seconds() / 43_078.0
        for slot, satellite in enumerate(satellites):
            angle = turn + slot * math.pi / 2
            x, y = 26_560.0 * math.cos(angle), 15_234.0 * math.sin(angle)
            z = 21_757.0 * math.sin(angle)
            lines.append(f"P{satellite}{x:14.6f}{y:14.6f}{z:14.6f}{0.0:14.6f}")
    lines.append("EOF")
    return ("\n".join(lines) + "\n").encode("ascii")


def ionex_for(product, version="1.0"):
    """The committed two-map grid on the date and cadence of `product`."""
    identity = distribution.identity(product)
    path = os.path.join(CORE_FIXTURES, "ionex", "synthetic_2map_7x7.20i")
    with open(path, encoding="ascii") as handle:
        lines = handle.read().splitlines()
    step = _seconds(identity.sample) // 3600
    maps = 0
    for index, line in enumerate(lines):
        if line.rstrip().endswith("IONEX VERSION / TYPE"):
            lines[index] = f"{version:>8}" + line[8:]
        if line.rstrip().endswith("EPOCH OF CURRENT MAP"):
            date = identity.date
            lines[index] = (
                f"{date.year:6d}{date.month:6d}{date.day:6d}"
                f"{maps * step:6d}{0:6d}{0:6d}{line[36:]}"
            )
            maps += 1
    return ("\n".join(lines) + "\n").encode("ascii")


class Archive:
    """Transport stub: a map from URL to status or content, and a log."""

    def __init__(self, answers):
        self.answers = answers
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        answer = self.answers.get(str(request.url), 404)
        if isinstance(answer, httpx.Response):
            return answer
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return httpx.Response(answer, request=request)
        return httpx.Response(200, request=request, content=answer)

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))

    @property
    def urls(self):
        return [str(request.url) for request in self.requests]


def _packed(product, version="d"):
    content = sp3_for(product, version)
    return gzip.compress(content, mtime=0)


def _cddis(product):
    return distribution.cddis_url(distribution.identity(product))


def _redirect(location, **headers):
    if location is not None:
        headers["location"] = location
    return httpx.Response(302, headers=headers)


# --- redirects and credentials -------------------------------------------

SP3 = data.mgex_sp3("cod", dt.date(2026, 6, 25))
IONEX = data.product("cod_prd1", "ionex", dt.date(2026, 12, 22))
START = _cddis(SP3)
LOGIN = "https://urs.earthdata.nasa.gov/oauth/authorize?client=a&state=st%2Fate"
CALLBACK = "cddis.nasa.gov/callback?code=onetime-code&x=%2F"


def _acquire(archive, tmp_path, source=CDDIS, **options):
    with archive.client() as client:
        return distribution.acquire(
            distribution.request(SP3, [source]),
            cache_dir=tmp_path,
            http_client=client,
            retries=1,
            **options,
        )


def _login_flow():
    return Archive(
        {
            START: _redirect(LOGIN, **{"set-cookie": "archive=a1; Path=/; Secure"}),
            LOGIN: _redirect(
                f"http://{CALLBACK}", **{"set-cookie": "login=l1; Path=/; Secure"}
            ),
            f"https://{CALLBACK}": _packed(SP3),
        }
    )


def test_a_login_redirect_to_http_is_followed_over_https(tmp_path):
    archive = _login_flow()
    auth = distribution.EarthdataAuth.bearer("token-secret")
    acquired = _acquire(archive, tmp_path, earthdata_auth=auth)
    assert archive.urls == [START, LOGIN, f"https://{CALLBACK}"]
    assert all(
        request.headers["authorization"] == "Bearer token-secret"
        for request in archive.requests
    )
    cookies = [request.headers.get("cookie") for request in archive.requests]
    assert cookies == [None, None, "archive=a1"]
    # Neither the token nor the code nor any query is kept.
    record = json.dumps(acquired.provenance.to_dict())
    for secret in ("token-secret", "onetime-code", "state", "a1", "l1", "?"):
        assert secret not in record.replace(acquired.provenance.sha256, "").replace(
            acquired.provenance.archive_sha256 or "", ""
        )


@pytest.mark.parametrize(
    ("entry", "error"),
    [
        (
            "machine urs.earthdata.nasa.gov login user",
            distribution.AuthenticationFailed,
        ),
        (
            "machine urs.earthdata.nasa.gov password secret",
            distribution.AuthenticationFailed,
        ),
        ("default login user password secret", distribution.AuthenticationRequired),
        (
            "machine example.org login user password secret",
            distribution.AuthenticationRequired,
        ),
    ],
)
def test_only_a_whole_netrc_entry_of_the_login_host_is_sent(tmp_path, entry, error):
    netrc = tmp_path / "netrc"
    netrc.write_text(entry + "\n")
    netrc.chmod(0o600)
    archive = _login_flow()
    auth = distribution.EarthdataAuth.from_netrc(netrc)
    with pytest.raises(error):
        _acquire(archive, tmp_path / "cache", earthdata_auth=auth)
    assert all("authorization" not in request.headers for request in archive.requests)


def test_the_netrc_login_goes_to_the_login_host_only(tmp_path):
    netrc = tmp_path / "netrc"
    netrc.write_text("machine urs.earthdata.nasa.gov login user password secret\n")
    netrc.chmod(0o600)
    archive = _login_flow()
    auth = distribution.EarthdataAuth.from_netrc(netrc)
    _acquire(archive, tmp_path / "cache", earthdata_auth=auth)
    sent = [request.headers.get("authorization") for request in archive.requests]
    assert sent[0] is None and sent[2] is None
    assert sent[1].startswith("Basic ")


@pytest.mark.parametrize(
    "location",
    [
        "http://example.org/a?code=onetime-code",
        "https://example.org/a?code=onetime-code",
        "//example.org/a",
        "https://cddis.nasa.gov./a",
        "https://cddis.nasa.gov.example.org/a",
        "http://cddis.nasa.gov:8080/a",
        "https://cddis.nasa.gov:8443/a",
        "https://user:word@cddis.nasa.gov/a",
        "https://cddis.nasa.gov@example.org/",
        "https://example.org\\@cddis.nasa.gov/a",
        "ftp://cddis.nasa.gov/a",
        "https:/a",
        "",
        None,
    ],
)
def test_a_refused_redirect_is_not_requested(tmp_path, location):
    archive = Archive({START: _redirect(location)})
    auth = distribution.EarthdataAuth.bearer("token-secret")
    with pytest.raises(distribution.RedirectPolicyFailure) as refused:
        _acquire(archive, tmp_path, earthdata_auth=auth)
    assert archive.urls == [START]
    text = f"{refused.value} {refused.value!r}"
    for secret in ("token-secret", "onetime-code", "word", "example.org"):
        assert secret not in text


@pytest.mark.parametrize(
    ("location", "following"),
    [
        ("http://cddis.nasa.gov/a?x=1&y=%2F", "https://cddis.nasa.gov/a?x=1&y=%2F"),
        ("http://cddis.nasa.gov:80/a", "https://cddis.nasa.gov/a"),
        ("https://cddis.nasa.gov:443/a", "https://cddis.nasa.gov/a"),
        ("HTTP://CDDIS.NASA.GOV/a", "https://cddis.nasa.gov/a"),
        ("/a", "https://cddis.nasa.gov/a"),
        ("//urs.earthdata.nasa.gov/o", "https://urs.earthdata.nasa.gov/o"),
        ("?q=1", START + "?q=1"),
    ],
)
def test_a_redirect_within_the_two_hosts_is_followed(tmp_path, location, following):
    archive = Archive({START: _redirect(location), following: _packed(SP3)})
    auth = distribution.EarthdataAuth.bearer("token-secret")
    _acquire(archive, tmp_path, earthdata_auth=auth)
    assert archive.urls == [START, following]
    assert archive.requests[1].headers["authorization"] == "Bearer token-secret"


@pytest.mark.parametrize(
    ("url", "source"),
    [
        ("https://example.org/a", CDDIS),
        ("https://cddis.nasa.gov:8443/a", CDDIS),
        ("https://user:word@cddis.nasa.gov/a", CDDIS),
        ("http://cddis.nasa.gov/a", CDDIS),
        ("https://example.org:8443/a", DIRECT),
        ("https:/a", DIRECT),
    ],
)
def test_a_refused_first_address_is_malformed(url, source):
    with pytest.raises(distribution.MalformedUrl) as refused:
        distribution._request_target(url, source)
    assert distribution.describe_failure(refused.value).type == "malformed_url"
    assert "word" not in str(refused.value)


def test_a_cookie_is_sent_only_over_https(tmp_path):
    again = "https://cddis.nasa.gov/again"
    archive = Archive(
        {
            START: _redirect(
                "http://cddis.nasa.gov/again", **{"set-cookie": "plain=p1; Path=/"}
            ),
            again: _packed(SP3),
        }
    )
    _acquire(archive, tmp_path)
    assert archive.urls == [START, again]
    assert archive.requests[1].headers["cookie"] == "plain=p1"


@pytest.mark.parametrize(("redirects", "accepted"), [(8, True), (9, False)])
def test_eight_redirects_are_followed(tmp_path, redirects, accepted):
    hops = [START] + [f"https://cddis.nasa.gov/{n}" for n in range(1, redirects + 1)]
    answers = {
        here: _redirect(after.replace("https:", "http:"))
        for here, after in zip(hops, hops[1:])
    }
    archive = Archive({**answers, hops[-1]: _packed(SP3)})
    if accepted:
        _acquire(archive, tmp_path)
    else:
        with pytest.raises(distribution.RedirectPolicyFailure, match="too many"):
            _acquire(archive, tmp_path)
    assert archive.urls == hops[:9]


def test_a_direct_archive_gets_no_credential_and_no_http(tmp_path):
    url = SP3.archive_url()
    auth = distribution.EarthdataAuth.bearer("token-secret")
    archive = Archive({url: _redirect(url.replace("https:", "http:"))})
    with pytest.raises(distribution.RedirectPolicyFailure):
        _acquire(archive, tmp_path, DIRECT, earthdata_auth=auth)
    assert archive.urls == [url]
    assert "authorization" not in archive.requests[0].headers
    archive = Archive({url: _redirect(START)})
    with pytest.raises(distribution.RedirectPolicyFailure):
        _acquire(archive, tmp_path, DIRECT, earthdata_auth=auth)
    assert archive.urls == [url]


# --- exact product sets --------------------------------------------------


@pytest.mark.parametrize(
    ("product", "first", "second"),
    [
        (IONEX, "IONEX-1.0", "IONEX-1.1"),
        (
            data.product("esa_ult", "sp3", dt.date(2026, 10, 30), issue="1800"),
            "SP3-c",
            "SP3-d",
        ),
    ],
    ids=["ionex", "sp3"],
)
def test_an_expected_identity_without_a_version(product, first, second):
    o = distribution.identity(product)
    c = dataclasses.replace(o, format_version=first)
    d = dataclasses.replace(o, format_version=second)
    refused = {
        # expected, available: missing, unexpected
        ((c,), (d,)): ((c,), (d,)),
        ((c,), (o,)): ((c,), (o,)),
        ((o,), (c, d)): ((o,), (c, d)),
        ((o, c), (c,)): ((o,), ()),
    }
    for expected, available in (
        ((o,), (c,)),
        ((o,), (o,)),
        ((c,), (c,)),
        ((o, c), (c, d)),
        ((o, c), (o, c)),
        ((c, d), (c, d)),
    ):
        for left in itertools.permutations(expected):
            for right in itertools.permutations(available):
                assert distribution.validate_exact_product_set(left, right) is None
    for (expected, available), (missing, unexpected) in refused.items():
        for left in itertools.permutations(expected):
            for right in itertools.permutations(available):
                with pytest.raises(distribution.ExactProductSetError) as caught:
                    distribution.validate_exact_product_set(left, right)
                assert caught.value.missing == missing
                assert caught.value.unexpected == unexpected
    with pytest.raises(distribution.ExactProductSetError, match="any format version"):
        distribution.validate_exact_product_set([o], [c, d])


# --- cache entries and the format version --------------------------------


def _open_and_stated(product, version):
    identity = distribution.identity(product)
    return identity, dataclasses.replace(identity, format_version=version)


CACHED = [
    pytest.param(SP3, "SP3-d", "SP3-c", sp3_for, id="sp3"),
    pytest.param(IONEX, "IONEX-1.1", "IONEX-1.0", ionex_for, id="ionex"),
]


def _get(identity, tmp_path, archive=None, **options):
    client = (archive or Archive({})).client()
    with client:
        return distribution.acquire(
            distribution.ProductRequest(
                identity, (distribution.Distribution.nasa_cddis(),)
            ),
            cache_dir=tmp_path,
            http_client=client,
            retries=1,
            **options,
        )


def _stub(product, make, version):
    text = version.rsplit("-", 1)[1]
    return Archive({_cddis(product): gzip.compress(make(product, text), mtime=0)})


@pytest.mark.parametrize(("product", "newest", "older", "make"), CACHED)
def test_a_request_finds_the_entry_of_another_version_statement(
    tmp_path, product, newest, older, make
):
    unstated, stated = _open_and_stated(product, newest)
    other = dataclasses.replace(unstated, format_version=older)

    # Unstated first, then unstated and stated, without a further request.
    first = _get(unstated, tmp_path / "a", _stub(product, make, newest))
    assert first.provenance.resolved_identity == stated
    assert (
        distribution.validate_exact_product_set(
            [unstated], [first.provenance.resolved_identity]
        )
        is None
    )
    for identity in (unstated, stated):
        for offline in (False, True):
            again = _get(identity, tmp_path / "a", offline=offline)
            assert again.path == first.path
            assert again.provenance.cache_hit is True
            assert again.provenance.requested_identity == identity
            assert again.provenance.resolved_identity == stated
    # Another stated version is another product.
    with pytest.raises(data.OfflineCacheMiss):
        _get(other, tmp_path / "a", offline=True)
    # A checksum pin holds for the found entry too.
    with pytest.raises(data.OfflineCacheMiss):
        _get(stated, tmp_path / "a", offline=True, sha256="0" * 64)

    # Stated first, then unstated.
    first = _get(stated, tmp_path / "b", _stub(product, make, newest))
    assert _get(unstated, tmp_path / "b", offline=True).path == first.path

    # Of two stated entries the newest version serves, whatever came first.
    for name, order in (("c", (newest, older)), ("d", (older, newest))):
        for version in order:
            _get(
                dataclasses.replace(unstated, format_version=version),
                tmp_path / name,
                _stub(product, make, version),
            )
        found = _get(unstated, tmp_path / name, offline=True)
        assert found.provenance.resolved_identity == stated


def test_the_engine_decides_whether_a_cached_entry_serves(tmp_path, monkeypatch):
    unstated, stated = _open_and_stated(SP3, "SP3-d")
    _get(stated, tmp_path, _stub(SP3, sp3_for, "SP3-d"))
    asked = []

    def refuse(*identities):
        asked.append(identities)
        return False

    monkeypatch.setattr(distribution, "_core_product_served_by_cached", refuse)
    with pytest.raises(data.OfflineCacheMiss):
        _get(unstated, tmp_path, offline=True)
    assert len(asked) == 1


def test_a_damaged_entry_of_another_version_statement_is_passed_over(tmp_path):
    unstated, stated = _open_and_stated(SP3, "SP3-d")
    first = _get(stated, tmp_path, _stub(SP3, sp3_for, "SP3-d"))
    with open(first.path, "ab") as handle:
        handle.write(b"x")
    damaged = Path(first.path).read_bytes()
    with pytest.raises(data.OfflineCacheMiss):
        _get(unstated, tmp_path, offline=True)
    second = _get(unstated, tmp_path, _stub(SP3, sp3_for, "SP3-d"))
    assert second.provenance.cache_hit is False
    assert second.path != first.path
    assert Path(first.path).read_bytes() == damaged


def test_the_cache_path_names_the_entry_of_an_identity(tmp_path):
    identity = distribution.identity(SP3)
    root = distribution.cache_layout_root(tmp_path)
    assert root == tmp_path / "products" / "v1"
    assert distribution.cache_layout_root().parent.parent == type(root)(
        data.default_cache_dir()
    )
    path = distribution.cache_path(identity, CDDIS, tmp_path)
    assert path == (
        root / "nasa_cddis" / "sp3" / identity.key / identity.official_filename
    )
    assert (
        distribution.cache_path(
            identity, distribution.Distribution.nasa_cddis(), tmp_path
        )
        == path
    )
    assert data.cache_path is distribution.cache_path
    acquired = _get(identity, tmp_path, _stub(SP3, sp3_for, "SP3-d"))
    files = exact_cache.read(path, identity, CDDIS)
    assert str(files.product) == acquired.path
    assert not path.exists()


# --- source lists --------------------------------------------------------

BOTH = [DIRECT, CDDIS]


def test_a_source_list_falls_back_and_names_the_real_source(tmp_path):
    archive = Archive({_cddis(SP3): _packed(SP3)})
    with archive.client() as client:
        product, report = data.fetch_merged_sp3(
            SP3.date,
            ["cod"],
            cache_dir=str(tmp_path),
            distributors=BOTH,
            http_client=client,
        )
        assert archive.urls == [SP3.archive_url(), _cddis(SP3)]
        (contributor,) = report.contributors
        assert contributor.artifact_identity.distribution_source is CDDIS
        assert contributor.acquisition_facts.original_url == _cddis(SP3)
        assert [
            (attempt.source, attempt.error_type)
            for attempt in contributor.acquisition_facts.attempts
        ] == [(DIRECT, "product_not_published")]
        assert data.verify_merge_report(json.loads(json.dumps(report.to_dict())))
        # Without the list only the direct archive is asked, as before.
        with pytest.raises(data.NoProducts) as absent:
            data.fetch_merged_sp3(
                SP3.date, ["cod"], cache_dir=str(tmp_path), http_client=client
            )
        assert archive.urls[2:] == [SP3.archive_url()]
        assert absent.value.reasons[0].failed is False


@pytest.mark.parametrize(
    ("direct", "cddis", "error", "asked"),
    [
        (404, 404, distribution.ProductNotPublished, 2),
        (503, 404, distribution.HttpStatusFailure, 2),
        (httpx.ReadError("reset"), 404, distribution.TransportFailure, 2),
        (410, 404, distribution.RetiredEndpoint, 2),
        (404, 401, distribution.AuthenticationRequired, 2),
        (403, None, distribution.AuthorizationDenied, 1),
        (b"no archive", None, distribution.AcquisitionError, 1),
    ],
)
def test_the_error_of_a_source_list(tmp_path, direct, cddis, error, asked):
    archive = Archive({SP3.archive_url(): direct, _cddis(SP3): cddis or 404})
    with archive.client() as client, pytest.raises(error):
        distribution._acquire_catalog_product(
            SP3, distributors=BOTH, cache_dir=tmp_path, http_client=client, retries=1
        )
    assert len(archive.requests) == asked


def test_a_source_that_does_not_carry_the_product_is_passed(tmp_path):
    # CDDIS has no cataloged layout for this ESA map of 2020.
    product = data.mgex_ionex("esa", dt.date(2020, 6, 24))
    with pytest.raises(distribution.UnsupportedDistribution):
        distribution.cddis_url(distribution.identity(product))
    archive = Archive({})
    with archive.client() as client:
        with pytest.raises(distribution.ProductNotPublished):
            distribution._acquire_catalog_product(
                product, distributors=BOTH, cache_dir=tmp_path, http_client=client
            )
        with pytest.raises(distribution.UnsupportedDistribution):
            distribution._acquire_catalog_product(
                product, distributors=[CDDIS], cache_dir=tmp_path, http_client=client
            )
    assert archive.urls == [product.archive_url()]


def test_ionex_and_single_fetch_take_a_source_list(tmp_path, monkeypatch):
    archive = Archive(
        {
            _cddis(IONEX): gzip.compress(ionex_for(IONEX), mtime=0),
            _cddis(SP3): _packed(SP3),
        }
    )
    with archive.client() as client:
        ionex = data.fetch_ionex(
            "cod_prd1",
            IONEX.date,
            lookback=1,
            cache_dir=str(tmp_path),
            distributors=BOTH,
            http_client=client,
        )
    assert len(ionex.map_epochs_j2000_s) == 2
    assert archive.urls == [IONEX.archive_url(), _cddis(IONEX)]

    real_client = httpx.Client
    monkeypatch.setattr(
        distribution.httpx,
        "Client",
        lambda **options: real_client(
            transport=httpx.MockTransport(archive), **options
        ),
    )
    auth = distribution.EarthdataAuth.bearer("token-secret")
    path = data.fetch(
        SP3, cache_dir=str(tmp_path), distributors=BOTH, earthdata_auth=auth
    )
    assert Path(path).read_bytes() == sp3_for(SP3)
    assert archive.requests[-1].headers["authorization"] == "Bearer token-secret"
    assert (
        data.fetch(SP3, cache_dir=str(tmp_path), distributors=BOTH, offline=True)
        == path
    )
    with pytest.raises(ValueError, match="only with distributors"):
        data.fetch(SP3, cache_dir=str(tmp_path), earthdata_auth=auth)


def test_a_login_without_a_source_list_is_refused(tmp_path):
    archive = Archive({})
    auth = distribution.EarthdataAuth.bearer("token-secret")
    with archive.client() as client:
        options = {
            "cache_dir": str(tmp_path),
            "earthdata_auth": auth,
            "http_client": client,
        }
        for fetch in (
            lambda: data.fetch_ionex("cod_prd1", IONEX.date, **options),
            lambda: data.fetch_merged_sp3(SP3.date, ["cod"], **options),
            lambda: data.fetch_merged_sp3(
                SP3.date, ["cod"], on_center_error="record", **options
            ),
            lambda: data.fetch_merged_sp3_file(
                SP3.date, ["cod"], str(tmp_path / "out.sp3"), **options
            ),
        ):
            with pytest.raises(ValueError, match="only with distributors"):
                fetch()
    assert archive.requests == []


def test_a_source_list_keeps_the_other_options_of_a_fetch(tmp_path, monkeypatch):
    archive = Archive({_cddis(SP3): _packed(SP3)})
    real_client = httpx.Client
    monkeypatch.setattr(
        distribution.httpx,
        "Client",
        lambda **options: real_client(
            transport=httpx.MockTransport(archive), **options
        ),
    )
    waited = []
    monkeypatch.setattr(distribution.time, "sleep", waited.append)

    def fetch(folder, **options):
        return data.fetch(
            SP3, cache_dir=str(tmp_path / folder), distributors=[CDDIS], **options
        )

    with pytest.raises(distribution.ProductValidationFailure, match="checksum"):
        fetch("a", sha256="0" * 64)
    packed, product = len(_packed(SP3)), len(sp3_for(SP3))
    assert packed < product
    limit = pytest.raises(distribution.ProductValidationFailure, match="byte limit")
    with limit:
        fetch("b", max_compressed_bytes=packed - 1)
    with limit:
        fetch("c", max_decompressed_bytes=product - 1)
    fetch("d", max_compressed_bytes=packed, max_decompressed_bytes=product)
    archive.answers[_cddis(SP3)] = 503
    archive.requests.clear()
    waited.clear()
    with pytest.raises(distribution.HttpStatusFailure):
        fetch("e", retries=4, backoff_s=0.25)
    assert len(archive.requests) == 4
    assert waited == [0.25, 0.5, 1.0]


def test_a_catalog_product_with_another_address_is_refused(tmp_path):
    (product, *_) = data._sp3_products_for_issue("esa_ult", DAY, "1200", None)
    assert product.url is not None
    archive = Archive({product.archive_url(): _packed(product)})
    other = dataclasses.replace(product, url=product.url + ".other")
    with archive.client() as client:
        for sources in (None, [DIRECT], BOTH):
            with pytest.raises(distribution.ProductValidationFailure):
                distribution._acquire_catalog_product(
                    other, distributors=sources, cache_dir=tmp_path, http_client=client
                )
        assert archive.requests == []
        distribution._acquire_catalog_product(
            product, distributors=[DIRECT], cache_dir=tmp_path, http_client=client
        )
    assert archive.urls == [product.url]


@pytest.mark.parametrize(("redirects", "accepted"), [(8, True), (9, False)])
def test_a_plain_fetch_follows_eight_redirects(
    tmp_path, monkeypatch, redirects, accepted
):
    start = SP3.archive_url()
    base = start.rsplit("/", 1)[0]
    hops = [start] + [f"{base}/{n}" for n in range(1, redirects + 1)]
    answers = {here: _redirect(after) for here, after in zip(hops, hops[1:])}
    archive = Archive({**answers, hops[-1]: _packed(SP3)})
    with archive.client() as client:
        monkeypatch.setattr(data, "_stream", client.stream)
        if accepted:
            path = data.fetch(SP3, cache_dir=str(tmp_path))
            assert Path(path).read_bytes() == sp3_for(SP3)
        else:
            with pytest.raises(data.RedirectNotAllowed):
                data.fetch(SP3, cache_dir=str(tmp_path))
    assert archive.urls == hops[:9]


@pytest.mark.parametrize(
    ("sources", "error"),
    [
        ([], ValueError),
        (DIRECT, TypeError),
        (
            [distribution.Distribution.in_memory(b"x")],
            distribution.UnsupportedDistribution,
        ),
    ],
)
def test_a_catalog_source_list_names_network_sources(tmp_path, sources, error):
    with pytest.raises(error):
        data.fetch(SP3, cache_dir=str(tmp_path), distributors=sources)


# --- centers that fail ---------------------------------------------------

DAY = dt.date(2026, 6, 25)


def _finals(**answers):
    products = {center: data.mgex_sp3(center, DAY) for center in answers}
    return Archive(
        {
            products[center].archive_url(): (
                _packed(products[center]) if answer is True else answer
            )
            for center, answer in answers.items()
        }
    )


def _merge(archive, tmp_path, target, centers, **options):
    with archive.client() as client:
        return data.fetch_merged_sp3(
            target,
            centers,
            cache_dir=str(tmp_path),
            http_client=client,
            retries=1,
            **options,
        )


def test_a_failed_center_stops_or_is_recorded(tmp_path):
    centers = ["cod", "esa", "gfz"]
    answers = {"cod": 503, "esa": True, "gfz": 404}
    for options in ({}, {"on_center_error": "stop"}):
        with pytest.raises(distribution.HttpStatusFailure):
            _merge(_finals(**answers), tmp_path / "s", DAY, centers, **options)
    _, report = _merge(
        _finals(**answers), tmp_path / "r", DAY, centers, on_center_error="record"
    )
    assert [item.center for item in report.contributors] == ["esa"]
    assert [
        (item.center, item.reason, item.http_status, item.failed)
        for item in report.absent
    ] == [
        ("cod", "http_status", 503, True),
        ("gfz", "product_not_published", 404, False),
    ]
    assert report.requested_centers == centers
    assert data.verify_merge_report(json.loads(json.dumps(report.to_dict())))


@pytest.mark.parametrize(
    ("answer", "options", "reason", "status"),
    [
        (httpx.ConnectError("no"), {}, "transport_failure", None),
        (b"<html></html>", {}, "error_document", None),
        (403, {}, "authorization_denied", 403),
        (True, {"sha256": "0" * 64}, "checksum_mismatch", None),
    ],
)
def test_all_centers_failing_stays_an_error(tmp_path, answer, options, reason, status):
    archive = _finals(cod=answer)
    with pytest.raises(data.NoProducts) as caught:
        _merge(archive, tmp_path, DAY, ["cod"], on_center_error="record", **options)
    (failed,) = caught.value.reasons
    assert (failed.reason, failed.http_status, failed.failed) == (reason, status, True)
    assert failed.detail == ("connection" if reason == "transport_failure" else None)


def test_configuration_errors_are_never_recorded(tmp_path):
    archive = _finals(cod=True)
    for centers, options in (
        (["cod", "cod_prd1"], {}),
        (["cod", "nobody"], {}),
        (["cod"], {"on_center_error": "ignore"}),
        (["cod"], {"common_issue": "all"}),
        (["cod"], {"common_issue": 0}),
        (["cod"], {"common_issue": "most"}),
        (["cod"], {"common_issue": True}),
    ):
        with pytest.raises(data.DataError):
            _merge(
                archive,
                tmp_path,
                DAY,
                centers,
                **{"on_center_error": "record", **options},
            )
    assert archive.requests == []


# --- one issue for all centers -------------------------------------------

NOON = dt.datetime(2026, 6, 25, 13, 0, 0)
ULTRA = ["esa_ult", "gfz_ult", "igs_ult"]


def _issues(**issues):
    answers = {}
    for center, times in issues.items():
        for day, issue in times:
            for product in data._sp3_products_for_issue(center, day, issue, None):
                answers[product.archive_url()] = _packed(product)
    return Archive(answers)


def _served(report):
    return [(item.center, item.date, item.issue) for item in report.contributors]


def test_a_late_center_selects_the_newest_common_issue(tmp_path):
    archive = _issues(
        esa_ult=[(DAY, "0600"), (DAY, "1200")],
        gfz_ult=[(DAY, "0600")],
        igs_ult=[(DAY, "0600"), (DAY, "1200")],
    )
    # Without the option every center brings its own newest issue.
    _, report = _merge(archive, tmp_path / "a", NOON, ULTRA)
    assert [issue for _, _, issue in _served(report)] == ["1200", "0600", "1200"]

    _, report = _merge(archive, tmp_path / "b", NOON, ULTRA, common_issue="all")
    assert _served(report) == [(center, DAY, "0600") for center in ULTRA]
    assert report.absent == []

    _, report = _merge(archive, tmp_path / "c", NOON, ULTRA, common_issue=2)
    assert _served(report) == [
        ("esa_ult", DAY, "1200"),
        ("igs_ult", DAY, "1200"),
    ]
    (late,) = report.absent
    assert (late.center, late.reason) == ("gfz_ult", "product_not_published")
    assert "1200" in late.filename
    assert data.verify_merge_report(json.loads(json.dumps(report.to_dict())))


WUM_HOST = "ftp://igs.gnsswhu.cn"


def _with_ftp(archive, monkeypatch):
    """Serve the archive's FTP addresses through the stand-in FTP server."""
    tree = {url.removeprefix(WUM_HOST): body for url, body in archive.answers.items()}
    monkeypatch.setattr(_FakeFtp, "tree", tree)
    monkeypatch.setattr(distribution, "_ftp_connect", _FakeFtp)
    return archive


def _stored(report):
    return json.loads(json.dumps(report.to_dict()))


def test_the_near_real_time_center_takes_part_in_a_common_issue(tmp_path, monkeypatch):
    # Its issues are hourly, and its archive is an FTP server.
    archive = _with_ftp(
        _issues(
            wum_nrt=[(DAY, "1300"), (DAY, "1200")],
            igs_ult=[(DAY, "1200"), (DAY, "0600")],
        ),
        monkeypatch,
    )
    centers = ["wum_nrt", "igs_ult"]
    _, report = _merge(archive, tmp_path / "a", NOON, centers)
    assert [issue for _, _, issue in _served(report)] == ["1300", "1200"]
    _, report = _merge(archive, tmp_path / "b", NOON, centers, common_issue="all")
    assert _served(report) == [(center, DAY, "1200") for center in centers]
    assert data.verify_merge_report(_stored(report))
    # The same products out of the cache.
    _, report = _merge(archive, tmp_path / "b", NOON, centers, common_issue="all")
    assert all(item.acquisition_facts.cache_hit for item in report.contributors)
    assert data.verify_merge_report(_stored(report))


def _refusal(contributor):
    """Why the check of a stored contributor refuses it."""
    with pytest.raises((ValueError, data.DataError)) as caught:
        artifact = data.ArtifactIdentity.from_dict(contributor["artifact_identity"])
        facts = data.AcquisitionFacts.from_dict(contributor["acquisition_facts"])
        distribution._validate_requested_identity(artifact.requested_identity)
        if not data._contributor_matches_catalog(contributor, artifact):
            raise ValueError("contributor fields disagree")
        data._validate_contributor_location(artifact, facts)
    return str(caught.value)


WUM_DIR = "/pub/gps/products/mgex/2424"
WUM_NAME = "WUM0MGXNRT_20261761200_02D_05M_ORB.SP3"
NOT_PUBLIC = "must be a sanitized public URL"
NOT_CATALOG = "is not the catalog address of the product"


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        (f"ftp://ftp.example.org{WUM_DIR}/{WUM_NAME}.gz", NOT_PUBLIC),
        (f"ftp://igs.gnsswhu.cn.example.org{WUM_DIR}/{WUM_NAME}.gz", NOT_PUBLIC),
        (f"ftp://igs.gnsswhu.cn:2121{WUM_DIR}/{WUM_NAME}.gz", NOT_PUBLIC),
        (f"ftp://user@igs.gnsswhu.cn{WUM_DIR}/{WUM_NAME}.gz", NOT_PUBLIC),
        (f"sftp://igs.gnsswhu.cn{WUM_DIR}/{WUM_NAME}.gz", NOT_PUBLIC),
        (f"https://igs.gnsswhu.cn{WUM_DIR}/{WUM_NAME}.gz", NOT_CATALOG),
        (f"{WUM_HOST}/pub/gps/products/mgex/2423/{WUM_NAME}.gz", NOT_CATALOG),
        (f"{WUM_HOST}{WUM_DIR}/{WUM_NAME}", NOT_CATALOG),
        (f"{WUM_HOST}{WUM_DIR}/{WUM_NAME.replace('1200', '1100')}.gz", NOT_CATALOG),
    ],
)
def test_an_ftp_center_is_accepted_at_its_catalog_address_only(
    tmp_path, monkeypatch, url, reason
):
    archive = _with_ftp(
        _issues(wum_nrt=[(DAY, "1200")], igs_ult=[(DAY, "1200")]), monkeypatch
    )
    _, report = _merge(archive, tmp_path, NOON, ["wum_nrt", "igs_ult"])
    assert data.verify_merge_report(_stored(report))
    for field, name in (("original_url", "original URL"), ("final_url", "final URL")):
        record = _stored(report)
        contributor = record["contributors"][0]
        assert contributor["acquisition_facts"][field] == (
            f"{WUM_HOST}{WUM_DIR}/{WUM_NAME}.gz"
        )
        contributor["acquisition_facts"][field] = url
        assert not data.verify_merge_report(record)
        assert _refusal(contributor) == f"{name} {reason}"
    # The issue asked for first, 13:00, was not there: its address stays in the
    # record, and is held to the catalog in the same way.
    record = _stored(report)
    contributor = record["contributors"][0]
    (attempt,) = contributor["acquisition_facts"]["attempts"]
    newest = WUM_NAME.replace("1200", "1300")
    assert attempt["url"] == f"{WUM_HOST}{WUM_DIR}/{newest}.gz"
    if url.endswith("1100_02D_05M_ORB.SP3.gz"):
        return  # The address of an earlier issue is one of the catalog.
    attempt["url"] = url
    assert not data.verify_merge_report(record)
    if reason == NOT_CATALOG:
        reason = "is not a catalog address of a product"
    assert _refusal(contributor) == f"source failure URL {reason}"


def test_a_changed_near_real_time_contributor_is_refused(tmp_path, monkeypatch):
    archive = _with_ftp(
        _issues(wum_nrt=[(DAY, "1200")], igs_ult=[(DAY, "1200")]), monkeypatch
    )
    _, report = _merge(archive, tmp_path, NOON, ["wum_nrt", "igs_ult"])

    def changed(change, index=0):
        record = _stored(report)
        contributor = record["contributors"][index]
        change(contributor, contributor["artifact_identity"])
        assert not data.verify_merge_report(record)
        return contributor

    def other_issue(contributor, artifact):
        # Another issue in every field but the address.
        product = data.ops_ultra_sp3("wum_nrt", DAY, issue="1100")
        contributor.update(issue="1100", filename=product.canonical_filename())
        name = product.canonical_filename()
        artifact["requested_identity"].update(issue="1100", official_filename=name)
        artifact["resolved_identity"].update(issue="1100", official_filename=name)
        artifact["official_filename"] = name

    def other_class(contributor, artifact):
        for name in ("requested_identity", "resolved_identity"):
            artifact[name]["solution_class"] = "ultra_rapid"

    def ftp_address(contributor, artifact):
        facts = contributor["acquisition_facts"]
        facts["original_url"] = f"{WUM_HOST}{WUM_DIR}/{WUM_NAME}.gz"

    def no_address(contributor, artifact):
        contributor["acquisition_facts"]["original_url"] = None

    def other_source(contributor, artifact):
        artifact["distribution_source"] = "nasa_cddis"

    assert _refusal(changed(lambda c, a: c.update(issue="1100"))) == (
        "contributor fields disagree"
    )
    assert _refusal(changed(other_issue)) == f"original URL {NOT_CATALOG}"
    assert _refusal(changed(other_class)) == "invalid requested product identity"
    assert _refusal(changed(no_address)) == f"original URL {NOT_CATALOG}"
    assert "no cataloged wum_nrt/sp3 layout" in _refusal(changed(other_source))
    # The address of the FTP archive is no address of another center.
    assert _refusal(changed(ftp_address, index=1)) == f"original URL {NOT_CATALOG}"

    # A changed digest is a well-formed record of another file: the identity of
    # the inputs no longer agrees.
    changed(lambda c, a: a.update(product_sha256="0" * 64))
    record = _stored(report)
    record["contributors"][0]["artifact_identity"]["product_sha256"] = "0" * 64
    artifacts = [
        data.ArtifactIdentity.from_dict(item["artifact_identity"])
        for item in record["contributors"]
    ]
    identity = data.sp3_merge_input_identity(
        artifacts, data._merge_options_from_policy(record["merge_policy"])
    )
    assert identity.stable_id != record["stable_input_identity"]


def _signed(record):
    """The record with the identity of the artifacts it now states."""
    artifacts = [
        data.ArtifactIdentity.from_dict(item["artifact_identity"])
        for item in record["contributors"]
    ]
    options = data._merge_options_from_policy(record["merge_policy"])
    identity = data.sp3_merge_input_identity(artifacts, options)
    return dict(record, stable_input_identity=identity.stable_id)


def test_the_compression_of_a_contributor_is_that_of_the_catalog(tmp_path, monkeypatch):
    archive = _with_ftp(
        _issues(wum_nrt=[(DAY, "1200")], igs_ult=[(DAY, "1200")]), monkeypatch
    )
    final = data.mgex_sp3("cod", DAY)
    archive.answers[final.archive_url()] = _packed(final)
    centers = ["wum_nrt", "igs_ult", "cod"]
    _, report = _merge(archive, tmp_path, NOON, centers)
    assert data.verify_merge_report(_signed(_stored(report)))
    for index in range(len(centers)):
        for compression in ("none", "unix_compress"):
            record = _stored(report)
            contributor = record["contributors"][index]
            assert contributor["artifact_identity"]["compression"] == "gzip"
            contributor["artifact_identity"]["compression"] = compression
            assert not data.verify_merge_report(_signed(record))
            assert _refusal(contributor) == (
                "archive compression is not that of the catalog"
            )
    # That of a local file or of bytes in memory was read from the bytes.
    for source in ("local_file", "in_memory"):
        for compression in ("none", "gzip", "unix_compress"):
            record = _stored(report)
            for item in record["contributors"]:
                item["artifact_identity"].update(
                    distribution_source=source, compression=compression
                )
                item["acquisition_facts"].update(original_url=None, final_url=None)
            assert data.verify_merge_report(_signed(record))


def test_the_original_address_of_a_contributor_is_that_of_the_catalog(tmp_path):
    ultra = data.ops_ultra_sp3("igs_ult", DAY, issue="1200")
    finals = [data.mgex_sp3("cod", DAY), data.mgex_sp3("gfz", DAY)]
    moved = finals[0].archive_url().replace("www.aiub", "download.aiub")
    archive = _issues(igs_ult=[(DAY, "1200"), (DAY, "0600")])
    archive.answers[finals[0].archive_url()] = _redirect(moved)
    archive.answers[moved] = _packed(finals[0])
    archive.answers[finals[1].archive_url()] = _packed(finals[1])
    _, report = _merge(archive, tmp_path, NOON, ["igs_ult", "cod", "gfz"])
    # The address after a redirect is not one of the catalog.
    assert report.contributors[1].acquisition_facts.final_url == moved
    assert data.verify_merge_report(_signed(_stored(report)))

    def refused(index, change):
        record = _stored(report)
        contributor = record["contributors"][index]
        change(contributor["artifact_identity"], contributor["acquisition_facts"])
        assert not data.verify_merge_report(_signed(record))
        assert _refusal(contributor) == f"original URL {NOT_CATALOG}"

    for index, product in enumerate((ultra, *finals)):
        url = product.archive_url()
        name = url.rpartition("/")[2]
        for other in (
            None,
            f"https://archive.example.org/{name}",
            url.replace("https://", "http://"),
            url.removesuffix(".gz"),
            url.replace(name, f"old/{name}"),
            _cddis(product),
        ):
            refused(index, lambda _, facts, url=other: facts.update(original_url=url))
        # Another source at the same address.
        for source in ("nasa_cddis", "local_file", "in_memory"):
            refused(
                index,
                lambda artifact, _, source=source: artifact.update(
                    distribution_source=source
                ),
            )

        # A product from CDDIS has the address there, one of the caller none.
        for source, address in (
            ("nasa_cddis", _cddis(product)),
            ("local_file", None),
            ("in_memory", None),
        ):
            record = _stored(report)
            contributor = record["contributors"][index]
            contributor["artifact_identity"]["distribution_source"] = source
            contributor["acquisition_facts"].update(
                original_url=address, final_url=address
            )
            assert data.verify_merge_report(_signed(record))

    # Another issue in every field but the address.
    record = _stored(report)
    contributor = record["contributors"][0]
    artifact = contributor["artifact_identity"]
    name = ultra.canonical_filename().replace("1200", "0600")
    for identity in ("requested_identity", "resolved_identity"):
        artifact[identity].update(issue="0600", official_filename=name)
    artifact["official_filename"] = name
    contributor.update(issue="0600", filename=name)
    assert not data.verify_merge_report(_signed(record))
    assert _refusal(contributor) == f"original URL {NOT_CATALOG}"


def test_an_absent_ftp_center_is_recorded_at_its_catalog_address(tmp_path, monkeypatch):
    archive = _with_ftp(_issues(igs_ult=[(DAY, "1200")]), monkeypatch)
    _, report = _merge(archive, tmp_path, NOON, ["wum_nrt", "igs_ult"])
    record = _stored(report)
    (absent,) = record["absent"]
    assert (absent["center"], absent["reason"]) == ("wum_nrt", "product_not_published")
    assert absent["url"].startswith(f"{WUM_HOST}/")
    assert data.verify_merge_report(record)
    for old, new, reason in (
        ("igs.gnsswhu.cn", "ftp.example.org", NOT_PUBLIC),
        ("ftp:", "https:", NOT_CATALOG),
        ("/mgex/", "/other/", NOT_CATALOG),
    ):
        changed = dict(absent, url=absent["url"].replace(old, new))
        assert not data.verify_merge_report(dict(record, absent=[changed]))
        with pytest.raises(ValueError, match=f"^absent center URL {reason}$"):
            data._validate_absent_center(changed, record["schema_version"])
    other = dict(absent, center="gfz_ult")
    with pytest.raises(ValueError, match="is not of the center's archive"):
        data._validate_absent_center(other, record["schema_version"])


def test_a_center_without_separate_issues_is_fetched_as_usual(tmp_path):
    archive = _issues(esa_ult=[(DAY, "0600")], igs_ult=[(DAY, "0600")])
    final = data.mgex_sp3("cod", DAY)
    archive.answers[final.archive_url()] = _packed(final)
    _, report = _merge(
        archive,
        tmp_path,
        NOON,
        ["cod", "esa_ult", "igs_ult"],
        common_issue="all",
    )
    assert _served(report) == [
        ("cod", DAY, None),
        ("esa_ult", DAY, "0600"),
        ("igs_ult", DAY, "0600"),
    ]


def test_no_common_issue(tmp_path):
    archive = _issues(esa_ult=[(DAY, "1200"), (DAY, "0600")])
    with pytest.raises(data.NoCommonIssue) as caught:
        _merge(archive, tmp_path, NOON, ["esa_ult", "igs_ult"], common_issue="all")
    assert isinstance(caught.value, data.NoProducts)
    (absent,) = [r for r in caught.value.reasons if r.center == "igs_ult"]
    # The newest issue that was asked for, not the last.
    assert "20261761200" in absent.filename
    for number in (3, 99):
        with pytest.raises(data.UnsupportedProduct, match="number of centers"):
            _merge(archive, tmp_path, NOON, ["esa_ult", "igs_ult"], common_issue=number)


def test_a_failed_center_leaves_the_search_for_a_common_issue(tmp_path):
    archive = _issues(
        esa_ult=[(DAY, "1200"), (DAY, "0600")], igs_ult=[(DAY, "1200"), (DAY, "0600")]
    )
    for product in data._sp3_products_for_issue("gfz_ult", DAY, "1200", None):
        archive.answers[product.archive_url()] = 500
    with pytest.raises(distribution.HttpStatusFailure):
        _merge(archive, tmp_path / "a", NOON, ULTRA, common_issue="all")
    _, report = _merge(
        archive,
        tmp_path / "b",
        NOON,
        ULTRA,
        common_issue="all",
        on_center_error="record",
    )
    assert _served(report) == [("esa_ult", DAY, "1200"), ("igs_ult", DAY, "1200")]
    (failed,) = report.absent
    assert (failed.center, failed.reason, failed.http_status) == (
        "gfz_ult",
        "http_status",
        500,
    )


def test_a_center_that_failed_at_a_newer_issue_keeps_its_record(tmp_path):
    archive = _issues(esa_ult=[(DAY, "1200"), (DAY, "0600")], igs_ult=[(DAY, "0600")])
    for product in data._sp3_products_for_issue("gfz_ult", DAY, "1200", None):
        archive.answers[product.archive_url()] = 500
    _, report = _merge(
        archive, tmp_path, NOON, ULTRA, common_issue="all", on_center_error="record"
    )
    assert _served(report) == [("esa_ult", DAY, "0600"), ("igs_ult", DAY, "0600")]
    (failed,) = report.absent
    assert (failed.center, failed.reason, failed.http_status, failed.failed) == (
        "gfz_ult",
        "http_status",
        500,
        True,
    )
    assert "20261761200" in failed.filename


def test_the_target_of_a_common_issue_is_read_in_its_time_zone(tmp_path):
    times = [(DAY, "1200"), (DAY, "1800")]
    archive = _issues(esa_ult=times, igs_ult=times)
    zone = dt.timezone(dt.timedelta(hours=2))
    for hour, issue in ((19, "1200"), (20, "1800")):
        _, report = _merge(
            archive,
            tmp_path / issue,
            dt.datetime(2026, 6, 25, hour, 30, tzinfo=zone),
            ["esa_ult", "igs_ult"],
            common_issue="all",
        )
        assert {item[2] for item in _served(report)} == {issue}


def test_an_offline_miss_has_no_http_status(tmp_path, monkeypatch):
    miss = data.OfflineCacheMiss("not cached")
    miss.status = 404

    def acquire(product, **options):
        raise miss

    monkeypatch.setattr(distribution, "_acquire_catalog_product", acquire)
    with pytest.raises(data.NoProducts) as caught:
        data.fetch_merged_sp3(DAY, ["cod"], cache_dir=str(tmp_path), offline=True)
    (absent,) = caught.value.reasons
    assert (absent.reason, absent.http_status) == ("offline_cache_miss", None)


def test_the_file_function_takes_the_same_options(tmp_path):
    archive = _finals(cod=503, esa=True)
    out = tmp_path / "product.sp3"
    with archive.client() as client:
        _, report = data.fetch_merged_sp3_file(
            DAY,
            ["cod", "esa"],
            str(out),
            return_report=True,
            cache_dir=str(tmp_path / "cache"),
            http_client=client,
            retries=1,
            on_center_error="record",
        )
    assert [item.center for item in report.absent] == ["cod"]
    assert sidereon.load_sp3(out.read_bytes()).epoch_count > 0
