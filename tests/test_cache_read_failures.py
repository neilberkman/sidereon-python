"""A cache file that is there and cannot be read ends a fetch with CacheReadFailure.

Every download is answered by an in-process transport; there is no network.
"""

import datetime as dt
import gzip
import hashlib
from pathlib import Path

import pytest
import sidereon
import sidereon.data as data
import sidereon.distribution as distribution
from test_fetch_options import (
    BOTH,
    CDDIS,
    DAY,
    DIRECT,
    NOON,
    Archive,
    _cddis,
    _merge,
    _packed,
    _served,
    _stored,
    ionex_for,
)

CENTERS = ["esa_ult", "gfz_ult"]
BROKEN = b"no orbit file"
GP = data.CelestrakGpQuery.group("gps-ops")
GP_FORMAT = data.CelestrakGpFormat.JSON


def _issue(center, issue):
    (product,) = data._sp3_products_for_issue(center, DAY, issue, None)
    return product


def _direct(*products):
    return {product.archive_url(): _packed(product) for product in products}


@pytest.fixture
def before_read(monkeypatch):
    """Calls a function with the path between the commit and the read of a product.

    Bytes that it returns are read in the place of the file.
    """
    read = distribution._read_committed

    def install(action):
        def replaced(acquired):
            content = action(Path(acquired.path))
            return read(acquired) if content is None else content

        monkeypatch.setattr(distribution, "_read_committed", replaced)

    return install


def _remove(path):
    path.unlink()


def _folder(path):
    path.unlink()
    path.mkdir()


def _change(path):
    path.write_bytes(path.read_bytes() + b"\n")


# --- a committed product --------------------------------------------------


@pytest.mark.parametrize("damage", [_remove, _folder, _change])
@pytest.mark.parametrize("policy", ["stop", "record"])
@pytest.mark.parametrize("issue", [None, "all", 1])
def test_a_committed_product_that_cannot_be_read_ends_a_merged_fetch(
    tmp_path, before_read, damage, policy, issue
):
    before_read(damage)
    archive = Archive(_direct(*(_issue(center, "1200") for center in CENTERS)))
    with pytest.raises(distribution.CacheReadFailure) as caught:
        _merge(
            archive,
            tmp_path,
            NOON,
            CENTERS,
            on_center_error=policy,
            common_issue=issue,
        )
    assert isinstance(caught.value, data.DataError)
    assert distribution.describe_failure(caught.value).type == "cache_read_failure"
    # Neither an older issue nor the next center is asked for.
    assert len(archive.requests) == 1


def test_a_cached_product_is_read_by_the_same_rule(tmp_path, before_read):
    archive = Archive(_direct(*(_issue(center, "1200") for center in CENTERS)))
    _merge(archive, tmp_path, NOON, CENTERS)
    before_read(_remove)
    with pytest.raises(distribution.CacheReadFailure):
        _merge(archive, tmp_path, NOON, CENTERS, offline=True, on_center_error="record")


def _ionex(archive, tmp_path, **options):
    with archive.client() as client:
        return data.fetch_ionex(
            "cod_prd1",
            dt.date(2026, 12, 22),
            cache_dir=str(tmp_path),
            http_client=client,
            retries=1,
            lookback=1,
            **options,
        )


MAPS = [
    data.product("cod_prd1", "ionex", dt.date(2026, 12, 22)),
    data.product("cod_prd1", "ionex", dt.date(2026, 12, 21)),
]


@pytest.mark.parametrize("damage", [_remove, _folder, _change])
def test_a_committed_map_that_cannot_be_read_ends_the_fetch(
    tmp_path, before_read, damage
):
    before_read(damage)
    archive = Archive({MAPS[0].archive_url(): gzip.compress(ionex_for(MAPS[0]))})
    with pytest.raises(distribution.CacheReadFailure):
        _ionex(archive, tmp_path)
    assert len(archive.requests) == 1


# --- a product that does not parse ----------------------------------------


def test_a_product_that_does_not_parse_is_the_failure_of_its_center(
    tmp_path, before_read
):
    before_read(lambda path: BROKEN if "ESA0" in path.name else None)
    archive = Archive(_direct(*(_issue(center, "1200") for center in CENTERS)))
    with pytest.raises(distribution.ProductValidationFailure) as caught:
        _merge(archive, tmp_path, NOON, CENTERS)
    assert isinstance(caught.value.__cause__, sidereon.Sp3ParseError)
    assert len(archive.requests) == 1

    for index, issue in enumerate((None, 1)):
        _, report = _merge(
            archive,
            tmp_path / str(index),
            NOON,
            CENTERS,
            on_center_error="record",
            common_issue=issue,
        )
        assert _served(report) == [("gfz_ult", DAY, "1200")]
        (absent,) = report.absent
        assert (absent.center, absent.reason) == (
            "esa_ult",
            "product_validation_failure",
        )
        assert absent.source is DIRECT
        assert absent.filename == _issue("esa_ult", "1200").canonical_filename()
        assert [item.outcome for item in absent.attempts] == ["rejected"]
        assert data.verify_merge_report(_stored(report))


@pytest.mark.parametrize("policy", ["stop", "record"])
def test_a_product_that_does_not_parse_at_the_second_source_keeps_the_older_one(
    tmp_path, before_read, policy
):
    newest, older = _issue("esa_ult", "1200"), _issue("esa_ult", "0600")
    before_read(lambda path: BROKEN if "1200_" in path.name else None)
    archive = Archive({_cddis(newest): _packed(newest), **_direct(older)})
    options = {"distributors": BOTH, "on_center_error": policy}
    _, report = _merge(archive, tmp_path, NOON, ["esa_ult"], **options)
    assert _served(report) == [("esa_ult", DAY, "0600")]
    attempts = report.contributors[0].acquisition_facts.attempts
    assert [(item.source, item.error_type, item.outcome) for item in attempts] == [
        (DIRECT, "product_not_published", "not_published"),
        (CDDIS, "product_validation_failure", "rejected"),
    ]
    assert data.verify_merge_report(_stored(report))


@pytest.mark.parametrize("issue", [None, 1])
def test_the_first_of_several_rejections_is_stated(tmp_path, before_read, issue):
    newest, older = _issue("esa_ult", "1200"), _issue("esa_ult", "0600")
    before_read(lambda path: BROKEN if "ESA0" in path.name else None)
    # The other center has only the older issue, so that both are asked for.
    archive = Archive(
        {
            _cddis(newest): b"<html></html>",
            _cddis(older): _packed(older),
            **_direct(_issue("gfz_ult", "0600")),
        }
    )
    _, report = _merge(
        archive,
        tmp_path,
        NOON,
        CENTERS,
        distributors=BOTH,
        on_center_error="record",
        common_issue=issue,
    )
    (absent,) = report.absent
    assert absent.reason == "error_document"
    rejected = [
        item.error_type for item in absent.attempts if item.outcome == "rejected"
    ]
    assert rejected == ["error_document", "product_validation_failure"]
    assert data.verify_merge_report(_stored(report))


def test_a_map_that_does_not_parse_is_rejected(tmp_path, before_read):
    broken = MAPS[0].canonical_filename()
    before_read(lambda path: BROKEN if path.name == broken else None)
    archive = Archive(
        {
            MAPS[0].archive_url(): gzip.compress(ionex_for(MAPS[0])),
            _cddis(MAPS[0]): gzip.compress(ionex_for(MAPS[0])),
            MAPS[1].archive_url(): gzip.compress(ionex_for(MAPS[1])),
        }
    )
    with pytest.raises(distribution.ProductValidationFailure) as caught:
        _ionex(archive, tmp_path)
    assert isinstance(caught.value.__cause__, sidereon.IonexParseError)

    del archive.answers[MAPS[0].archive_url()]
    with pytest.warns(UserWarning, match="product_validation_failure"):
        _ionex(archive, tmp_path / "2", distributors=BOTH)


# --- the caches -----------------------------------------------------------


def test_an_old_entry_behind_an_unreadable_link_is_no_miss(tmp_path):
    product = _issue("esa_ult", "1200")
    path = Path(
        distribution.cache_path(
            distribution.identity(product), DIRECT, cache_dir=str(tmp_path)
        )
    )
    path.parent.mkdir(parents=True)
    try:
        path.symlink_to(path.name)
    except OSError:
        pytest.skip("no symbolic links")
    options = {"cache_dir": str(tmp_path), "distributors": [DIRECT]}
    with pytest.raises(distribution.CacheReadFailure):
        data.fetch(product, offline=True, **options)
    # A download fills the entry, as after any other unreadable one.
    _merge(Archive(_direct(product)), tmp_path, NOON, ["esa_ult"])


def _single_files():
    product = _issue("esa_ult", "1200")
    url = data.celestrak_gp_url(GP, GP_FORMAT)
    return {
        "weather": (data.fetch_space_weather, data.space_weather_cache_relpath()),
        "navcen": (
            data.fetch_navcen_constellation_status,
            "navcen/constellation.html",
        ),
        "gp": (
            lambda **options: data.fetch_celestrak_gp(GP, GP_FORMAT, **options),
            "celestrak-gp/" + hashlib.sha256(url.encode()).hexdigest(),
        ),
        "terrain": (
            lambda **options: data.fetch_dted(36.5, -106.5, **options),
            data.dted_cache_relpath(36, -107),
        ),
        "product": (
            lambda **options: data.fetch(product, **options),
            product.cache_filename or product.canonical_filename(),
        ),
    }


@pytest.fixture
def no_request(monkeypatch):
    def refuse(url, *_args, **_options):
        raise AssertionError(f"no request expected: {url}")

    monkeypatch.setattr(data, "_download", refuse)
    monkeypatch.setattr(data, "_download_gp", refuse)


@pytest.mark.parametrize("name", ["weather", "navcen", "gp", "terrain", "product"])
@pytest.mark.parametrize("part", ["", ".provenance.json"])
@pytest.mark.parametrize("offline", [True, False])
def test_a_single_cache_file_that_cannot_be_read(
    tmp_path, no_request, name, part, offline
):
    fetch, relpath = _single_files()[name]
    path = tmp_path / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    if part:
        path.write_bytes(b"content")
    unreadable = Path(f"{path}{part}")
    unreadable.mkdir()
    with pytest.raises(distribution.CacheReadFailure) as caught:
        fetch(cache_dir=str(tmp_path), offline=offline)
    assert str(unreadable) in str(caught.value)
    assert isinstance(caught.value.__cause__, OSError)


@pytest.mark.parametrize("name", ["weather", "navcen", "gp", "terrain", "product"])
@pytest.mark.parametrize(
    "text", ["{", "[]", "[1]", "1", "{}", pytest.param("[" * 200_000, id="nested")]
)
def test_a_sidecar_that_is_no_json_object_is_none(tmp_path, name, text):
    fetch, relpath = _single_files()[name]
    path = tmp_path / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"content")
    Path(f"{path}.provenance.json").write_text(text)
    with pytest.raises(data.OfflineCacheMiss):
        fetch(cache_dir=str(tmp_path), offline=True)


@pytest.mark.parametrize("offline", [True, False])
def test_an_unreadable_marker_is_no_missing_tile(tmp_path, no_request, offline):
    marker = tmp_path / (data.dted_cache_relpath(36, -107) + ".no_coverage.json")
    marker.mkdir(parents=True)
    options = {"cache_dir": str(tmp_path), "offline": offline}
    with pytest.raises(distribution.CacheReadFailure):
        data.fetch_dted(36.5, -106.5, **options)
    report = data.prefetch_dted_tiles(["N36W107"], **options)
    assert "cannot read cache file" in repr(report.errors)


def test_the_verified_content_is_returned(tmp_path, monkeypatch):
    """A file that changes after its check does not change the result."""
    path = tmp_path / "navcen/constellation.html"
    page = b"<html>status</html>"
    monkeypatch.setattr(data, "_download", lambda *_args: page)
    options = {"cache_dir": str(tmp_path)}
    assert data.fetch_navcen_constellation_status(**options) == page
    read = data._read_cached

    def read_then_change(name):
        content = read(name)
        if Path(name) == path:
            path.write_bytes(b"changed")
        return content

    monkeypatch.setattr(data, "_read_cached", read_then_change)
    assert data.fetch_navcen_constellation_status(offline=True, **options) == page
    assert path.read_bytes() == b"changed"
