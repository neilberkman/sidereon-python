"""Error budget of SBAS corrections and the options of a correction store."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import sidereon as s
from _helpers import CORE_FIXTURES
from test_solve_limits import nav

SCENARIO = json.loads(
    (Path(CORE_FIXTURES) / "rtk" / "rtklib_sbas_corrections.json").read_text("utf-8")
)["scenarios"][0]
GEO = s.sbas_prn_to_satellite_id(SCENARIO["geo_prn"])


def test_the_variances_belong_to_the_indicators():
    udre = [s.sbas_udre_variance_m2(index) for index in range(16)]
    assert udre[14:] == [None, None]
    assert udre[:14] == sorted(udre[:14])
    give = [s.sbas_give_variance_m2(index) for index in range(16)]
    assert give[0] == 0.0084
    assert give[14] == 187.0826
    assert give[15] is None
    for of, name in (
        (s.sbas_udre_variance_m2, "udrei"),
        (s.sbas_give_variance_m2, "givei"),
        (lambda index: s.sbas_sigma_flt_m(index, s.DegradationParams()), "udrei"),
    ):
        with pytest.raises(ValueError, match=f"{name} must be in 0..=15"):
            of(16)


def test_the_degradation_enlarges_the_correction_error():
    variance = s.sbas_udre_variance_m2(5)
    plain = s.sbas_sigma_flt_m(5, s.DegradationParams.none())
    assert plain == math.sqrt(variance)
    terms = {"eps_fc_m": 0.3, "eps_ltc_m": 0.4}
    added = s.sbas_sigma_flt_m(5, s.DegradationParams(**terms))
    assert added == pytest.approx(math.sqrt(variance) + 0.7, rel=1e-15)
    squared = s.sbas_sigma_flt_m(5, s.DegradationParams(rss_udre=True, **terms))
    assert squared == pytest.approx(math.sqrt(variance + 0.25), rel=1e-15)
    assert s.sbas_sigma_flt_m(14, s.DegradationParams()) is None
    with pytest.raises(ValueError, match="degradation"):
        s.sbas_sigma_flt_m(5, s.DegradationParams(eps_fc_m=-1.0))


def test_the_local_errors_follow_the_elevation():
    zenith = math.pi / 2
    assert s.sbas_sigma_tropo_m(zenith) == pytest.approx(0.12, rel=1e-3)
    assert s.sbas_sigma_tropo_m(0.1) > s.sbas_sigma_tropo_m(0.2)
    assert s.sbas_sigma_air_multipath_m(0.0) == pytest.approx(0.66, rel=1e-15)
    for of in (s.sbas_sigma_tropo_m, s.sbas_sigma_air_multipath_m):
        with pytest.raises(ValueError, match="elevation_rad"):
            of(math.nan)


# The variance of UDREI 5 is 0.8315 m2, its root 0.911866218257919674 m.
NONE, DEFAULT = 0.9118662182579197, 8.91186621825792


def test_the_default_adds_eight_metres_and_none_adds_nothing():
    default, none = s.DegradationParams(), s.DegradationParams.none()
    assert (default.eps_fc_m, none.eps_fc_m) == (8.0, 0.0)
    for params in (default, none):
        rest = (params.eps_rrc_m, params.eps_ltc_m, params.eps_er_m, params.eps_iono_m)
        assert (params.delta_udre, params.rss_udre, rest) == (1.0, False, (0.0,) * 4)
    assert s.sbas_sigma_flt_m(5, default) == pytest.approx(DEFAULT, abs=1e-12)
    assert s.sbas_sigma_flt_m(5, none) == pytest.approx(NONE, abs=1e-12)


def test_degradation_terms_are_added_or_squared():
    terms = {"eps_fc_m": 0.5, "eps_rrc_m": 0.25, "eps_ltc_m": 1.0, "eps_er_m": 2.0}
    for params, expected in (
        (s.DegradationParams(delta_udre=3.0, **terms), 6.485598654773759),
        (
            s.DegradationParams(delta_udre=3.0, rss_udre=True, **terms),
            3.5771497033252606,
        ),
        (s.DegradationParams(delta_udre=3.0, eps_fc_m=0.0), 2.735598654773759),
    ):
        assert s.sbas_sigma_flt_m(5, params) == pytest.approx(expected, abs=1e-12)


# G01 with UDREI 5 and four grid points in the mask: PRN mask, fast corrections, IGP
# mask and delays as 226-bit messages. The points are 20 N 0 E with GIVEI 15, 20 N 5 E
# with 5, 25 N 0 E with 7 and 25 N 5 E with 9, and their delays 0.625, 1.5, 2.375 and
# 3.25 m.
UNEQUAL_GRID = (
    "5306000000000000000000000000000000000000000000000000000040",
    "5308400000000000000000000000000000000000000155555555555540",
    "5348500000000000000000000000000000060000018000000000000000",
    "5369000be13706286a4000000000000000000000000000000000000000",
)


def unequal_grid_store():
    store = s.SbasCorrectionStore()
    for body in UNEQUAL_GRID:
        block = s.decode_sbas_block(bytes.fromhex(body), s.SbasWireForm.BODY226)
        store.ingest(block, "S20", 2400, 10.0)
    return store


def zenith_model(latitude_deg, longitude_deg, **options):
    latitude, longitude = math.radians(latitude_deg), math.radians(longitude_deg)
    up = np.array(
        [
            math.cos(latitude) * math.cos(longitude),
            math.cos(latitude) * math.sin(longitude),
            math.sin(latitude),
        ]
    )
    geometry = s.ProtectionGeometry(
        [s.ProtectionRow("G01", up, math.pi / 2)],
        s.Wgs84Geodetic(latitude, longitude, 0.0),
        [s.GnssSystem.GPS],
    )
    time = 2400 * 604_800 + 12.0 - 630_763_200
    return s.SbasErrorModel.from_store(
        unequal_grid_store(), "S20", geometry, time, **options
    )


def test_a_store_gives_the_ionospheric_sigma_of_its_grid_points():
    # 23.75 N 3.5 E is inside the triangle of the three monitored points.
    plain, ionosphere = 0.780182670917523, 1.5232102065393907
    for options, flt, uire in (
        ({}, DEFAULT, plain),
        ({"degradation": None}, DEFAULT, plain),
        ({"degradation": s.DegradationParams()}, DEFAULT, plain),
        ({"degradation": s.DegradationParams.none()}, NONE, plain),
        (
            {"degradation": s.DegradationParams(eps_fc_m=0.0, eps_iono_m=0.75)},
            NONE,
            ionosphere,
        ),
    ):
        (row,) = zenith_model(23.75, 3.5, **options).rows
        assert row.sigma_flt_m == pytest.approx(flt, abs=1e-12)
        assert row.sigma_uire_m == pytest.approx(uire, abs=1e-12)


def test_a_pierce_point_outside_the_monitored_triangle_is_refused():
    grid = unequal_grid_store().iono_grid("S20")
    look = (0.0, math.pi / 2, 0.0, 1_575_420_000.0)
    assert grid.slant_delay_m(23.75, 3.5, *look) == pytest.approx(2.55, abs=1e-12)
    variance = grid.slant_variance_do229_m2(23.75, 3.5, *look)
    assert variance == pytest.approx(0.608685, abs=1e-12)
    assert grid.slant_delay_m(21.40625, 1.40625, *look) is None
    assert grid.slant_variance_do229_m2(21.40625, 1.40625, *look) is None
    for degradation in (None, s.DegradationParams(eps_fc_m=0.0, eps_iono_m=0.75)):
        with pytest.raises(ValueError):
            zenith_model(21.40625, 1.40625, degradation=degradation)


def filled(keep=lambda block: True, **options):
    store = s.SbasCorrectionStore(**options)
    for message in SCENARIO["messages"]:
        body = bytes.fromhex(message["body"])
        block = s.decode_sbas_block(body, s.SbasWireForm.BODY226)
        if keep(block):
            store.ingest(block, GEO, message["week"], float(message["tow"]))
    return store


def last_time():
    return max(
        m["week"] * 604_800 + float(m["tow"]) - 630_763_200
        for m in SCENARIO["messages"]
    )


def test_the_ionosphere_grid_is_usable_while_it_is_recent():
    time = last_time()
    assert filled().has_usable_iono_grid(GEO, time)
    assert not filled().has_usable_iono_grid(GEO, time + 2000.0)
    assert filled(max_staleness_s=3000.0).has_usable_iono_grid(GEO, time + 2000.0)
    assert not s.SbasCorrectionStore().has_usable_iono_grid(GEO, time)
    with pytest.raises(ValueError, match="t_j2000_s"):
        filled().has_usable_iono_grid(GEO, math.inf)


def test_a_fast_correction_gives_its_variance():
    store = filled()
    fast = [store.fast(GEO, f"G{prn:02d}") for prn in range(1, 33)]
    fast = [correction for correction in fast if correction is not None]
    assert fast
    for correction in fast:
        assert correction.udre_variance_m2 == s.sbas_udre_variance_m2(correction.udrei)


def only_fast_corrections(**options):
    """A store with fast corrections, at a time with broadcast ephemerides."""
    bits = "01010011" + "000001" + "1" * 32 + "0" * 178 + "01"
    prn_mask = int(bits + "0" * (-len(bits) % 8), 2).to_bytes(29, "big")
    fast = "01010011" + "000010" + "01" + "01" + "000000001000" * 13 + "0000" * 13
    corrections = int(fast + "0" * (-len(fast) % 8), 2).to_bytes(29, "big")
    store = s.SbasCorrectionStore(**options)
    for index, body in enumerate((prn_mask, corrections)):
        block = s.decode_sbas_block(body, s.SbasWireForm.BODY226)
        store.ingest(block, "S20", 2111, 352_800.0 + index)
    return store


def corrected(later_s=0.0, **options):
    source = s.SbasCorrectedEphemeris(
        nav(), only_fast_corrections(**options), "S20", s.SbasSolveMode.SBAS_ONLY
    )
    time = 2111 * 604_800 + 352_801.0 - 630_763_200 + later_s
    names = [f"G{prn:02d}" for prn in range(1, 14)]
    return [x for x in names if source.position_clock_at_j2000_s(x, time) is not None]


def test_a_part_of_the_corrections_is_used_when_allowed():
    assert corrected() == []
    assert corrected(allow_partial=True) != []


def test_a_stated_age_replaces_every_limit():
    assert corrected(later_s=60.0, allow_partial=True) == []
    assert corrected(later_s=60.0, allow_partial=True, max_staleness_s=120.0) != []
    with pytest.raises(ValueError, match="max_staleness_s"):
        s.SbasCorrectionStore(max_staleness_s=-1.0)


@pytest.mark.parametrize("delta_udre", [0.0, -1.0, math.nan, math.inf])
def test_invalid_terms_are_refused_and_an_unmonitored_satellite_has_no_sigma(
    delta_udre,
):
    message = "delta_udre has to be positive, the other terms non-negative, all finite"
    with pytest.raises(ValueError, match=message):
        s.DegradationParams(delta_udre=delta_udre)
    if delta_udre != 0.0:
        for name in ("eps_fc_m", "eps_rrc_m", "eps_ltc_m", "eps_er_m", "eps_iono_m"):
            with pytest.raises(ValueError, match=message):
                s.DegradationParams(**{name: delta_udre})
    for params in (s.DegradationParams(), s.DegradationParams.none(), None):
        assert s.sbas_sigma_flt_m(14, params) is None
        assert s.sbas_sigma_flt_m(15, params) is None


def test_the_degradation_can_be_left_out():
    default = s.sbas_sigma_flt_m(5, s.DegradationParams())
    assert s.sbas_sigma_flt_m(5) == s.sbas_sigma_flt_m(5, None) == default
    assert default == pytest.approx(DEFAULT, abs=1e-12)
    assert s.sbas_sigma_flt_m(14) is None


def test_a_sigma_is_given_up_to_the_range_of_binary64():
    for rss_udre in (False, True):
        params = s.DegradationParams(eps_fc_m=1e200, rss_udre=rss_udre)
        assert s.sbas_sigma_flt_m(5, params) == pytest.approx(1e200, rel=1e-15)
    beyond = s.DegradationParams(eps_fc_m=1.7e308, eps_ltc_m=1.7e308)
    with pytest.raises(ValueError, match="beyond the range"):
        s.sbas_sigma_flt_m(5, beyond)
    assert s.sbas_sigma_flt_m(14, beyond) is None
