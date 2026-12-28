"""Error budget of SBAS corrections and the options of a correction store."""

import json
import math
from pathlib import Path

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
    assert added == pytest.approx(math.sqrt(variance + 0.49), rel=1e-15)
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
