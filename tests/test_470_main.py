"""Bit-exact oracle checks and refusal payloads for engine 3a77edb9 bindings.

Covers exact pass search, full-precision look angles, `RtklibEpoch` troposphere
and IONEX delays, TEME-to-GCRS covariance transforms and TCA Pc, ISO 8601 /
RFC 3339, scale-dependent GPS coordinates, split MJD, CCSDS CDS / CUC, split TT
time-scale resolution, batch observable predictions with media, and direct DTED
terrain store builders.
"""

import datetime as dt
import json
import math
import struct
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64

FIXTURES = Path(CORE_FIXTURES)


def _bits(value: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", float(value)))[0]


def _assert_bits(actual: float, expected_hex: str) -> None:
    assert _bits(actual) == int(expected_hex, 16)


def _assert_mat3_bits(actual: np.ndarray, expected_rows: list[list[str]]) -> None:
    assert actual.shape == (3, 3)
    assert actual.dtype == np.float64
    for r in range(3):
        for c in range(3):
            _assert_bits(float(actual[r, c]), expected_rows[r][c])


def _assert_instant_matches(instant: sidereon.ClockInstant, expected: dict) -> None:
    assert instant.scale == getattr(sidereon.TimeScale, expected["scale"])
    assert instant.repr_kind == expected["repr"]
    if expected["repr"] == "JulianDate":
        assert instant.jd_whole is not None
        assert instant.fraction is not None
        _assert_bits(instant.jd_whole, expected["jd_whole"])
        _assert_bits(instant.fraction, expected["fraction"])
        assert instant.nanos is None
    else:
        assert instant.nanos == int(expected["nanos"])
        assert instant.jd_whole is None
        assert instant.fraction is None


def _api_470() -> dict:
    return core_goldens()["api_470"]


# ===========================================================================
# Step 2.1: Exact pass times, instant look angles, RtklibEpoch delays
# ===========================================================================


def test_exact_passes_look_angles_and_rtklib_epoch_delays_match_core_bits():
    fx = _api_470()["passes_and_epoch_delays"]
    l1 = fx["tle"]["line1"]
    l2 = fx["tle"]["line2"]
    station = sidereon.GroundStation(
        fx["station"]["latitude_deg"],
        fx["station"]["longitude_deg"],
        fx["station"]["altitude_m"],
    )
    start_us = fx["start_unix_us"]
    end_us = fx["end_unix_us"]

    elements = sidereon.Tle(l1, l2).elements.to_element_set()
    tle = sidereon.Tle(l1, l2, opsmode=sidereon.OpsMode.IMPROVED)
    constellation = sidereon.Constellation([tle])

    passes_fn = sidereon.find_exact_passes(elements, station, start_us, end_us)
    passes_val, degraded = sidereon.find_exact_passes_with_validity(
        elements, station, start_us, end_us
    )
    passes_tle = tle.find_exact_passes(station, start_us, end_us)
    passes_tle_val, degraded_tle = tle.find_exact_passes_with_validity(
        station, start_us, end_us
    )
    batch_serial = sidereon.find_exact_passes_batch(
        [elements, elements], station, start_us, end_us, parallel=False
    )
    batch_parallel = sidereon.find_exact_passes_batch(
        [elements, elements], station, start_us, end_us, parallel=True
    )
    batch_val = sidereon.find_exact_passes_batch_with_validity(
        [elements], station, start_us, end_us, parallel=False
    )
    fleet_passes = constellation.exact_passes(station, start_us, end_us)
    fleet_detailed = constellation.exact_passes_detailed(station, start_us, end_us)

    assert degraded is None
    assert degraded_tle is None
    assert passes_fn == passes_val == passes_tle == passes_tle_val
    assert batch_serial == batch_parallel == [passes_fn, passes_fn]
    assert batch_val == [(passes_fn, None)]
    assert len(fleet_passes) == len(passes_fn)
    assert len(fleet_detailed) == 1 and fleet_detailed[0]["error"] is None
    assert fleet_detailed[0]["value"] == passes_fn

    assert len(passes_fn) == len(fx["passes"])
    for actual, expected in zip(passes_fn, fx["passes"]):
        _assert_instant_matches(actual.aos, expected["aos"])
        _assert_instant_matches(actual.los, expected["los"])
        _assert_instant_matches(actual.culmination, expected["culmination"])
        _assert_bits(actual.max_elevation_deg, expected["max_elevation_deg"])

    # VisibilitySeries retains exact_passes alongside untouched passes
    series = tle.visibility_series(
        station, np.arange(start_us, end_us + 1, 60_000_000, dtype=np.int64)
    )
    assert series.exact_passes == passes_fn
    for fp, exact in zip(fleet_passes, passes_fn):
        assert fp.satellite_index == 0
        assert fp.aos == exact.aos
        assert fp.los == exact.los
        assert fp.culmination == exact.culmination
        assert _bits(fp.max_elevation_deg) == _bits(exact.max_elevation_deg)
        utc_from_exact = exact.to_utc_pass()
        utc_from_fleet = fp.to_utc_pass()
        assert utc_from_exact is not None
        assert utc_from_fleet is not None
        assert utc_from_exact.aos_unix_us == utc_from_fleet.aos_unix_us
        assert utc_from_exact.los_unix_us == utc_from_fleet.los_unix_us

    # Single and arc look angles at exact ClockInstant
    first = passes_fn[0]
    look_fn = sidereon.look_angle_at_instant(elements, station, first.culmination)
    look_val, look_deg = sidereon.look_angle_at_instant_with_validity(
        elements, station, first.culmination
    )
    look_tle = tle.look_angle_at_instant(station, first.culmination)
    look_tle_val, look_tle_deg = tle.look_angle_at_instant_with_validity(
        station, first.culmination
    )
    assert look_deg is None
    assert look_tle_deg is None
    assert look_fn == look_val == look_tle == look_tle_val
    _assert_bits(look_fn.azimuth_deg, fx["single_look"]["azimuth_deg"])
    _assert_bits(look_fn.elevation_deg, fx["single_look"]["elevation_deg"])
    _assert_bits(look_fn.range_km, fx["single_look"]["range_km"])

    arc_instants = [first.aos, first.culmination, first.los]
    arc_fn = sidereon.look_angle_arc_at_instants(tle, station, arc_instants)
    arc_val, arc_deg = sidereon.look_angle_arc_at_instants_with_validity(
        tle, station, arc_instants
    )
    arc_tle = tle.look_angles_at_instants(station, arc_instants)
    arc_tle_val, arc_tle_deg = tle.look_angles_at_instants_with_validity(
        station, arc_instants
    )
    assert arc_deg is None and arc_tle_deg is None
    for arc in (arc_fn, arc_val, arc_tle, arc_tle_val):
        assert len(arc.azimuth_deg) == 3
        for idx, exp in enumerate(fx["arc_looks"]):
            _assert_bits(float(arc.azimuth_deg[idx]), exp["azimuth_deg"])
            _assert_bits(float(arc.elevation_deg[idx]), exp["elevation_deg"])
            _assert_bits(float(arc.range_km[idx]), exp["range_km"])

    batch_looks_serial = sidereon.look_angles_batch_at_instants(
        [(l1, l2)],
        station,
        arc_instants,
        opsmode=sidereon.OpsMode.IMPROVED,
        parallel=False,
    )
    batch_looks_parallel = sidereon.look_angles_batch_at_instants(
        [(l1, l2)],
        station,
        arc_instants,
        opsmode=sidereon.OpsMode.IMPROVED,
        parallel=True,
    )
    batch_looks_val, batch_looks_deg = (
        sidereon.look_angles_batch_at_instants_with_validity(
            [(l1, l2)],
            station,
            arc_instants,
            opsmode=sidereon.OpsMode.IMPROVED,
            parallel=False,
        )
    )
    # The default operation mode is the core's `OpsMode.IMPROVED`.
    batch_looks_default = sidereon.look_angles_batch_at_instants(
        [(l1, l2)], station, arc_instants, parallel=False
    )
    batch_looks_default_val, _ = sidereon.look_angles_batch_at_instants_with_validity(
        [(l1, l2)], station, arc_instants, parallel=False
    )
    fleet_arcs = constellation.look_angle_arcs_at_instants(station, arc_instants)
    fleet_arcs_det = constellation.look_angle_arcs_at_instants_detailed(
        station, arc_instants
    )
    assert batch_looks_deg == [None]
    assert len(fleet_arcs) == 1
    assert len(fleet_arcs_det) == 1 and fleet_arcs_det[0]["error"] is None
    for bl in (
        batch_looks_serial,
        batch_looks_parallel,
        batch_looks_val,
        batch_looks_default,
        batch_looks_default_val,
    ):
        assert bl.azimuth_deg.shape == (1, 3)
        assert bl.elevation_deg.shape == (1, 3)
        assert bl.range_km.shape == (1, 3)
        np.testing.assert_array_equal(
            bl.azimuth_deg[0].view(np.uint64), arc_fn.azimuth_deg.view(np.uint64)
        )
        np.testing.assert_array_equal(
            bl.elevation_deg[0].view(np.uint64), arc_fn.elevation_deg.view(np.uint64)
        )
        np.testing.assert_array_equal(
            bl.range_km[0].view(np.uint64), arc_fn.range_km.view(np.uint64)
        )
    np.testing.assert_array_equal(
        fleet_arcs[0].elevation_deg.view(np.uint64),
        arc_fn.elevation_deg.view(np.uint64),
    )

    # pass_instant_to_utc_epoch + RtklibEpoch tropo mapping/slant
    culm_epoch = sidereon.pass_instant_to_utc_epoch(first.culmination)
    assert culm_epoch is not None
    culm_whole, culm_frac = culm_epoch.parts()
    assert culm_whole == fx["culm_epoch"]["whole_j2000_s"]
    _assert_bits(culm_frac, fx["culm_epoch"]["fraction_s"])

    lat_rad = math.radians(station.latitude_deg)
    lon_rad = math.radians(station.longitude_deg)
    el_rad = math.radians(look_fn.elevation_deg)

    dry_n, wet_n = sidereon.tropo_mapping_at_rtklib_epoch(
        el_rad, lat_rad, station.altitude_m, culm_epoch
    )
    dry_n2, wet_n2 = sidereon.tropo_mapping_at_rtklib_epoch(
        el_rad,
        lat_rad,
        station.altitude_m,
        culm_epoch,
        model=sidereon.MappingModel.niell(),
    )
    assert (_bits(dry_n), _bits(wet_n)) == (_bits(dry_n2), _bits(wet_n2))
    _assert_bits(dry_n, fx["tropo_niell"]["dry"])
    _assert_bits(wet_n, fx["tropo_niell"]["wet"])

    vmf1_model = sidereon.MappingModel.vmf1(0.00123, 0.00055)
    assert vmf1_model.kind == "vmf1"
    assert vmf1_model.ah == 0.00123
    assert vmf1_model.aw == 0.00055
    assert sidereon.MappingModel.niell().kind == "niell"
    assert sidereon.MappingModel.niell().ah is None
    assert sidereon.MappingModel.niell().aw is None
    dry_v, wet_v = sidereon.tropo_mapping_at_rtklib_epoch(
        el_rad, lat_rad, station.altitude_m, culm_epoch, model=vmf1_model
    )
    _assert_bits(dry_v, fx["tropo_vmf1"]["dry"])
    _assert_bits(wet_v, fx["tropo_vmf1"]["wet"])

    met = sidereon.Met.standard(station.altitude_m, 0.7)
    slant = sidereon.tropo_slant_at_rtklib_epoch(
        el_rad,
        lat_rad,
        lon_rad,
        station.altitude_m,
        met.pressure_hpa,
        met.temperature_k,
        met.relative_humidity,
        culm_epoch,
    )
    _assert_bits(slant, fx["tropo_slant_m"])

    # RtklibEpoch IONEX delays (method and top-level, with non-zero height_m)
    ionex_bytes = (
        FIXTURES / "ionex" / "COD0OPSFIN_20240010000_01D_01H_GIM_trim.INX"
    ).read_bytes()
    ionex = sidereon.load_ionex(ionex_bytes)
    l1_hz = sidereon.carrier_frequency_hz(
        sidereon.GnssSystem.GPS, sidereon.CarrierBand.L1
    )
    ionex_epoch = sidereon.RtklibEpoch(
        fx["ionex_rtklib"]["epoch_whole_s"],
        hex_to_f64(fx["ionex_rtklib"]["epoch_fraction_s"]),
    )
    delay_method = ionex.slant_delay_at_rtklib_epoch(
        0.0, 10.0, 90.0, 70.0, ionex_epoch, l1_hz, height_m=424.0
    )
    delay_fn = sidereon.ionex_slant_delay_at_rtklib_epoch(
        ionex, 0.0, 10.0, 90.0, 70.0, ionex_epoch, l1_hz, height_m=424.0
    )
    assert _bits(delay_method) == _bits(delay_fn)
    _assert_bits(delay_method, fx["ionex_rtklib"]["delay_m"])

    hold_epoch = sidereon.RtklibEpoch(
        fx["ionex_rtklib"]["hold_epoch_whole_s"],
        hex_to_f64(fx["ionex_rtklib"]["hold_epoch_fraction_s"]),
    )
    hold_policy = sidereon.IonexSlantPolicy().with_coverage(
        sidereon.IonexCoveragePolicy.HOLD
    )
    eval_method = ionex.slant_delay_with_policy_at_rtklib_epoch(
        0.0, 10.0, 90.0, 70.0, hold_epoch, l1_hz, hold_policy, height_m=424.0
    )
    eval_fn = sidereon.ionex_slant_delay_with_policy_at_rtklib_epoch(
        ionex, 0.0, 10.0, 90.0, 70.0, hold_epoch, l1_hz, hold_policy, height_m=424.0
    )
    delay_hold_flag = ionex.slant_delay_at_rtklib_epoch(
        0.0,
        10.0,
        90.0,
        70.0,
        hold_epoch,
        l1_hz,
        hold_out_of_coverage=True,
        height_m=424.0,
    )
    assert (
        _bits(eval_method.delay_m) == _bits(eval_fn.delay_m) == _bits(delay_hold_flag)
    )
    _assert_bits(eval_method.delay_m, fx["ionex_rtklib"]["hold_delay_m"])


def test_exact_passes_against_skyfield_fixture():
    doc = json.loads((FIXTURES / "skyfield_exact_passes.json").read_text())
    total_passes = 0
    total_events = 0
    saw_high_elevation = False
    saw_polar_station = False

    for case in doc["cases"]:
        l1, l2 = doc["satellites"][case["satellite"]]
        st = doc["stations"][case["station"]]
        station = sidereon.GroundStation(
            st["latitude_deg"], st["longitude_deg"], st["altitude_m"]
        )
        if abs(station.latitude_deg) == 90.0:
            saw_polar_station = True
        tle = sidereon.Tle(l1, l2)
        elements = tle.elements.to_element_set()
        mask_deg = hex_to_f64(case["mask_deg_bits"])
        start_us = case["start_unix_us"]
        end_us = case["end_unix_us"]

        passes = sidereon.find_exact_passes(
            elements,
            station,
            start_us,
            end_us,
            elevation_mask_deg=mask_deg,
        )
        passes_tle = tle.find_exact_passes(
            station, start_us, end_us, elevation_mask_deg=mask_deg
        )
        passes_strict, degraded = sidereon.find_exact_passes_with_validity(
            elements,
            station,
            start_us,
            end_us,
            elevation_mask_deg=mask_deg,
            validity=sidereon.ValidityMode.STRICT,
        )
        assert degraded is None
        assert passes == passes_tle == passes_strict

        legacy_passes = tle.find_passes(
            station, start_us, end_us, elevation_mask_deg=mask_deg
        )
        assert len(passes) == len(legacy_passes) == len(case["passes"])

        for actual, legacy, expected in zip(passes, legacy_passes, case["passes"]):
            total_passes += 1
            if actual.max_elevation_deg > 88.0:
                saw_high_elevation = True
            _assert_bits(actual.max_elevation_deg, expected["max_elevation_deg_bits"])

            converted = actual.to_utc_pass()
            assert converted is not None
            assert (
                converted.aos_unix_us,
                converted.los_unix_us,
                converted.culmination_unix_us,
                _bits(converted.max_elevation_deg),
            ) == (
                legacy.aos_unix_us,
                legacy.los_unix_us,
                legacy.culmination_unix_us,
                _bits(legacy.max_elevation_deg),
            )

            grid = [actual.aos, actual.culmination, actual.los]
            arc = sidereon.look_angle_arc_at_instants(tle, station, grid)
            for idx, (kind, inst) in enumerate(
                zip(("aos", "culmination", "los"), grid)
            ):
                total_events += 1
                ev = expected[kind]
                if inst.repr_kind == "JulianDate":
                    assert inst.scale == sidereon.TimeScale.TT
                    assert inst.jd_whole is not None and inst.fraction is not None
                    _assert_bits(inst.jd_whole, ev["whole_bits"])
                    _assert_bits(inst.fraction, ev["tt_fraction_bits"])
                else:
                    assert inst.scale == sidereon.TimeScale.UTC
                    assert inst.repr_kind == "Nanos"
                    assert inst.nanos is not None and inst.nanos % 1_000 == 0
                    unix_us = inst.nanos // 1_000 + 946_728_000_000_000
                    assert unix_us in (start_us, end_us)
                    edge = sidereon.Instant.from_unix_micros(unix_us)
                    _assert_bits(edge.jd_whole, ev["whole_bits"])
                    _assert_bits(edge.tt_fraction, ev["tt_fraction_bits"])

                utc = sidereon.pass_instant_to_utc_epoch(inst)
                assert utc is not None
                utc_j2000_s, utc_frac_s = utc.parts()
                assert utc_j2000_s == ev["utc_j2000_s"]
                _assert_bits(utc_frac_s, ev["utc_frac_s_bits"])

                look = sidereon.look_angle_at_instant(elements, station, inst)
                _assert_bits(look.elevation_deg, ev["elevation_deg_bits"])
                _assert_bits(look.azimuth_deg, ev["azimuth_deg_bits"])
                _assert_bits(look.range_km, ev["range_km_bits"])
                _assert_bits(float(arc.elevation_deg[idx]), ev["elevation_deg_bits"])
                _assert_bits(float(arc.azimuth_deg[idx]), ev["azimuth_deg_bits"])
                _assert_bits(float(arc.range_km[idx]), ev["range_km_bits"])

    assert saw_high_elevation
    assert saw_polar_station
    assert total_passes == 24
    assert total_events == 72


def test_exact_passes_and_rtklib_epoch_error_paths():
    fx = _api_470()["passes_and_epoch_delays"]
    l1, l2 = fx["tle"]["line1"], fx["tle"]["line2"]
    elements = sidereon.Tle(l1, l2).elements.to_element_set()
    station = sidereon.GroundStation(51.5074, -0.1278, 11.0)
    start_us = fx["start_unix_us"]
    end_us = fx["end_unix_us"]

    # pass_instant_to_utc_epoch returns None on UTC leap second and pre-1972 TT
    leap_utc = sidereon.ClockInstant.parse_iso8601(
        "2016-12-31T23:59:60.5Z", sidereon.TimeScale.UTC
    )
    assert sidereon.pass_instant_to_utc_epoch(leap_utc) is None
    pre_1972_tt = sidereon.ClockInstant.parse_iso8601(
        "1965-06-01T00:00:00", sidereon.TimeScale.TT
    )
    assert sidereon.pass_instant_to_utc_epoch(pre_1972_tt) is None

    # PassError::InvalidInput
    with pytest.raises(sidereon.SolveError) as bad_mask:
        sidereon.find_exact_passes(
            elements, station, start_us, end_us, elevation_mask_deg=95.0
        )
    assert bad_mask.value.detail["kind"] == "invalid_input"
    assert bad_mask.value.detail["fields"]["field"] == "elevation_mask_deg"

    with pytest.raises(sidereon.SolveError) as bad_batch:
        sidereon.find_exact_passes_batch(
            [elements], station, start_us, end_us, step_seconds=-1.0, parallel=False
        )
    assert bad_batch.value.detail["kind"] == "invalid_input"
    assert bad_batch.value.detail["satellite_index"] == 0

    # UT1 outside coverage: strict fails with detail, permissive reports degraded
    far_start = 4_102_444_800_000_000  # 2100-01-01T00:00:00Z
    far_end = far_start + 3_600_000_000
    with pytest.raises(sidereon.SolveError) as strict_ut1:
        sidereon.find_exact_passes_with_validity(
            elements,
            station,
            far_start,
            far_end,
            validity=sidereon.ValidityMode.STRICT,
        )
    assert strict_ut1.value.detail["kind"] == "ut1_outside_coverage"
    assert strict_ut1.value.detail["fields"]["reason"] == "after_coverage"

    # This satellite has decayed long before the window.
    with pytest.raises(sidereon.SolveError, match="decayed") as decayed:
        sidereon.find_exact_passes_with_validity(
            elements,
            station,
            far_start,
            far_end,
            validity=sidereon.ValidityMode.PERMISSIVE,
        )
    assert decayed.value.detail["fields"]["field"] == "elements"

    low_drag = sidereon.Tle(
        "1 08195U 75081A   06176.33215444  .00000099  00000-0  11873-3 0   813",
        "2 08195  64.1586 279.0717 6877146 264.7651  20.2257  2.00491383225656",
    ).elements.to_element_set()
    low_drag_start = 1_906_502_400_000_000  # 2030-06-01T00:00:00Z
    perm_passes, perm_deg = sidereon.find_exact_passes_with_validity(
        low_drag,
        station,
        low_drag_start,
        low_drag_start + 86_400_000_000,
        validity=sidereon.ValidityMode.PERMISSIVE,
    )
    assert isinstance(perm_passes, list)
    assert perm_deg == "after_coverage"

    # LookAngleError::FrameTransform(Ut1OutsideCoverage)
    far_instant = sidereon.ClockInstant.parse_iso8601(
        "2030-06-01T00:00:00Z", sidereon.TimeScale.UTC
    )
    with pytest.raises(sidereon.SolveError) as look_ut1:
        sidereon.look_angle_at_instant(low_drag, station, far_instant)
    assert look_ut1.value.detail["kind"] == "frame_transform"
    assert look_ut1.value.detail["fields"]["cause"]["kind"] == "ut1_outside_coverage"

    look_perm, look_perm_deg = sidereon.look_angle_at_instant_with_validity(
        low_drag, station, far_instant, validity=sidereon.ValidityMode.PERMISSIVE
    )
    assert math.isfinite(look_perm.elevation_deg)
    assert look_perm_deg == "after_coverage"

    # Tropo mapping below 3 deg and invalid met
    epoch = sidereon.RtklibEpoch.from_civil(2024, 1, 1, 12, 0, 0.0)
    with pytest.raises(ValueError) as bad_el:
        sidereon.tropo_mapping_at_rtklib_epoch(math.radians(1.0), 0.5, 100.0, epoch)
    assert hasattr(bad_el.value, "detail")

    with pytest.raises(ValueError) as bad_rh:
        sidereon.tropo_slant_at_rtklib_epoch(
            math.radians(30.0), 0.5, 0.1, 100.0, 1013.25, 290.0, 1.5, epoch
        )
    assert hasattr(bad_rh.value, "detail")

    # IONEX out of coverage under strict policy
    ionex_bytes = (
        FIXTURES / "ionex" / "COD0OPSFIN_20240010000_01D_01H_GIM_trim.INX"
    ).read_bytes()
    ionex = sidereon.load_ionex(ionex_bytes)
    l1_hz = sidereon.carrier_frequency_hz(
        sidereon.GnssSystem.GPS, sidereon.CarrierBand.L1
    )
    outside = sidereon.RtklibEpoch.from_civil(2024, 1, 5, 0, 0, 0.0)
    with pytest.raises(ValueError) as ooc:
        ionex.slant_delay_at_rtklib_epoch(0.0, 10.0, 90.0, 70.0, outside, l1_hz)
    assert ooc.value.detail["kind"] == "ionex_out_of_coverage"


# ===========================================================================
# Step 2.2: TEME -> GCRS rotation, covariance rotation, TCA Pc
# ===========================================================================


def test_covariance_frame_rotation_and_tca_pc_match_core_bits():
    fx = _api_470()["covariance_and_tt_split"]
    jd_whole = hex_to_f64(fx["tca_time"][0])
    jd_frac = hex_to_f64(fx["tca_time"][1])

    ts = sidereon.time_scales_from_tt_split(jd_whole, jd_frac)
    ts_cls = sidereon.ResolvedTimeScales.from_tt_split(jd_whole, jd_frac)
    ts_val = sidereon.time_scales_from_tt_split_validated(
        jd_whole, jd_frac, validity=sidereon.ValidityMode.STRICT
    )
    assert ts == ts_cls == ts_val
    assert ts.degradation is None
    assert ts.ut1_degraded is None
    for field in (
        "jd_whole",
        "tt_fraction",
        "ut1_fraction",
        "tdb_fraction",
        "jd_tt",
        "jd_ut1",
        "jd_tdb",
        "jd_tcg",
        "tcg_fraction",
        "jd_tcb",
        "tcb_fraction",
    ):
        _assert_bits(getattr(ts, field), fx["ts"][field])
    assert 0.0 <= ts.gmst_radians() < 2.0 * math.pi

    # Cancelling split inputs normalize cleanly
    cancel = sidereon.ResolvedTimeScales.from_tt_split(1.0e9, -1.0e9 + 2_459_033.25)
    for field in ("jd_whole", "tt_fraction", "jd_tt", "jd_ut1", "jd_tdb"):
        _assert_bits(getattr(cancel, field), fx["cancel_ts"][field])

    # teme_to_gcrs_matrix via function and methods
    r_fn = sidereon.teme_to_gcrs_matrix(ts)
    r_method = ts.teme_to_gcrs_matrix()
    _assert_mat3_bits(r_fn, fx["teme_to_gcrs_matrix"])
    np.testing.assert_array_equal(r_fn.view(np.uint64), r_method.view(np.uint64))
    # Proper rotation: R @ R.T == I, det(R) == +1
    np.testing.assert_allclose(r_fn @ r_fn.T, np.eye(3), atol=1e-14)
    assert abs(float(np.linalg.det(r_fn)) - 1.0) < 1e-14

    # Instant.teme_to_gcrs_matrix and top-level teme_to_gcrs_matrix(Instant)
    inst = sidereon.Instant.from_utc(2020, 7, 2, 12, 0, 0.0)
    r_inst_fn = sidereon.teme_to_gcrs_matrix(inst)
    r_inst_method = inst.teme_to_gcrs_matrix()
    np.testing.assert_array_equal(
        r_inst_fn.view(np.uint64), r_inst_method.view(np.uint64)
    )
    np.testing.assert_allclose(r_inst_fn @ r_inst_fn.T, np.eye(3), atol=1e-14)

    # teme_to_gcrs_position_covariance with tuple and JulianDate
    cov_teme = np.array(
        [
            [1.0e-2, 2.0e-3, -1.0e-3],
            [2.0e-3, 4.0e-2, 5.0e-4],
            [-1.0e-3, 5.0e-4, 5.0e-3],
        ],
        dtype=np.float64,
    )
    cov_gcrs_tuple = sidereon.teme_to_gcrs_position_covariance(
        cov_teme, (jd_whole, jd_frac)
    )
    cov_gcrs_jd = sidereon.teme_to_gcrs_position_covariance(
        cov_teme, sidereon.JulianDate(jd_whole, jd_frac)
    )
    _assert_mat3_bits(cov_gcrs_tuple, fx["cov_gcrs_km2"])
    np.testing.assert_array_equal(
        cov_gcrs_tuple.view(np.uint64), cov_gcrs_jd.view(np.uint64)
    )

    # tca_collision_probability with direct TcaCandidate
    candidate = sidereon.TcaCandidate(
        jd_whole,
        jd_frac,
        1234.5,
        0.05,
        np.array([0.03, -0.04, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 7.5], dtype=np.float64),
    )
    conj_alfano = sidereon.tca_collision_probability(
        candidate,
        0.02,
        method=sidereon.PcMethod.ALFANO_2005,
        primary_covariance_km2=cov_gcrs_tuple,
        secondary_covariance_km2=cov_gcrs_tuple,
    )
    for field in (
        "pc",
        "miss_km",
        "relative_speed_km_s",
        "sigma_x_km",
        "sigma_z_km",
    ):
        _assert_bits(getattr(conj_alfano, field), fx["conj_alfano"][field])

    conj_foster = sidereon.tca_collision_probability(
        candidate,
        0.02,
        method=sidereon.PcMethod.FOSTER_EQUAL_AREA,
        primary_covariance_km2=cov_gcrs_tuple,
        secondary_covariance_km2=cov_gcrs_tuple,
    )
    for field in ("pc", "sigma_x_km", "sigma_z_km"):
        _assert_bits(getattr(conj_foster, field), fx["conj_foster"][field])

    # Unrotated anisotropic TEME covariance diverges significantly from rotated GCRS
    # (along-track miss spills onto the tight radial axis without rotation)
    aniso_cand = sidereon.TcaCandidate(
        jd_whole,
        jd_frac,
        1234.5,
        5.0,
        np.array([5.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 7.5], dtype=np.float64),
    )
    aniso_teme = np.diag([100.0, 1.0e-4, 1.0e-4])
    aniso_gcrs = sidereon.teme_to_gcrs_position_covariance(
        aniso_teme, (jd_whole, jd_frac)
    )
    pc_gcrs = sidereon.tca_collision_probability(
        aniso_cand, 0.02, sidereon.PcMethod.ALFANO_2005, aniso_gcrs, aniso_gcrs
    ).pc
    pc_unrotated = sidereon.tca_collision_probability(
        aniso_cand, 0.02, sidereon.PcMethod.ALFANO_2005, aniso_teme, aniso_teme
    ).pc
    assert abs(pc_gcrs - pc_unrotated) / max(pc_gcrs, pc_unrotated) > 0.07

    # Docstrings explicitly document GCRS covariance frame
    for fn in (
        sidereon.find_tca_conjunctions,
        sidereon.screen_tca_conjunctions,
        sidereon.tca_collision_probability,
    ):
        doc = fn.__doc__ or ""
        assert "GCRS" in doc
        assert "TEME" in doc


def test_covariance_frame_and_tt_split_errors():
    with pytest.raises(TypeError):
        sidereon.teme_to_gcrs_matrix("not an instant")  # type: ignore[arg-type]

    # Out-of-range Instant fails to resolve time scales
    bad_inst = sidereon.Instant.from_unix_micros((1 << 63) - 1)
    with pytest.raises(ValueError):
        sidereon.teme_to_gcrs_matrix(bad_inst)

    with pytest.raises(sidereon.CoverageError):
        sidereon.ResolvedTimeScales.from_tt_split(float("nan"), 0.0)

    # Strict UT1 refusal vs permissive degradation on far-future split TT
    far_tt_whole = 2_488_070.0
    with pytest.raises(sidereon.CoverageError):
        sidereon.time_scales_from_tt_split_validated(
            far_tt_whole, 0.5, validity=sidereon.ValidityMode.STRICT
        )
    perm_ts = sidereon.time_scales_from_tt_split_validated(
        far_tt_whole, 0.5, validity=sidereon.ValidityMode.PERMISSIVE
    )
    assert perm_ts.degradation == "after_coverage"
    assert perm_ts.ut1_degraded == "after_coverage"
    default_far = sidereon.time_scales_from_tt_split(far_tt_whole, 0.5)
    assert default_far.ut1_degraded == "after_coverage"

    # Non-finite covariance and invalid time_jd
    bad_cov = np.eye(3, dtype=np.float64)
    bad_cov[0, 0] = float("nan")
    with pytest.raises(sidereon.SolveError) as bad_cov_exc:
        sidereon.teme_to_gcrs_position_covariance(bad_cov, (2_459_033.0, 0.25))
    assert bad_cov_exc.value.detail["family"] == "TcaError"
    assert bad_cov_exc.value.detail["kind"] == "invalid_input"

    with pytest.raises(TypeError):
        sidereon.teme_to_gcrs_position_covariance(np.eye(3), "bad")  # type: ignore[arg-type]

    cand = sidereon.TcaCandidate(
        2_459_033.0,
        0.25,
        0.0,
        0.05,
        np.array([0.05, 0.0, 0.0]),
        np.array([0.0, 7.5, 0.0]),
    )
    with pytest.raises(sidereon.SolveError) as bad_hbr:
        sidereon.tca_collision_probability(cand, -0.01)
    assert bad_hbr.value.detail["family"] == "TcaError"

    # Non-finite covariance matrices reach core_tca_collision_probability and
    # raise SolveError with structured TcaError detail (not bare ValueError)
    for bad_val in (float("nan"), float("inf")):
        bad_pc_cov = np.eye(3, dtype=np.float64)
        bad_pc_cov[0, 0] = bad_val
        with pytest.raises(sidereon.SolveError) as bad_prim:
            sidereon.tca_collision_probability(
                cand, 0.02, primary_covariance_km2=bad_pc_cov
            )
        assert bad_prim.value.detail["family"] == "TcaError"
        assert bad_prim.value.detail["kind"] == "conjunction"

        with pytest.raises(sidereon.SolveError) as bad_sec:
            sidereon.tca_collision_probability(
                cand, 0.02, secondary_covariance_km2=bad_pc_cov
            )
        assert bad_sec.value.detail["family"] == "TcaError"
        assert bad_sec.value.detail["kind"] == "conjunction"


def test_tt_split_matches_erfa_tt_fixture():
    doc = json.loads((FIXTURES / "erfa_tt.json").read_text())
    strict_checked = 0
    permissive_checked = 0
    for row in doc["instants"]:
        utc_label = row[0]
        year = utc_label[0]
        tt1 = hex_to_f64(row[5])
        tt2 = hex_to_f64(row[6])
        exact_days = Fraction(tt1) + Fraction(tt2)
        exp_whole_i = math.floor(exact_days)
        exp_frac = float(exact_days - exp_whole_i)
        if exp_frac >= 1.0:
            exp_whole_i += 1
            exp_frac = 0.0
        exp_whole = float(exp_whole_i)
        if 1973 <= year <= 2025:
            ts = sidereon.ResolvedTimeScales.from_tt_split(tt1, tt2)
            strict_checked += 1
        else:
            ts = sidereon.ResolvedTimeScales.from_tt_split_validated(
                tt1, tt2, validity=sidereon.ValidityMode.PERMISSIVE
            )
            permissive_checked += 1
        assert _bits(ts.jd_whole) == _bits(exp_whole)
        assert _bits(ts.tt_fraction) == _bits(exp_frac)
    assert strict_checked >= 1
    assert permissive_checked >= 100


# ===========================================================================
# Step 2.3: ISO 8601 / RFC 3339, GPS coords, split MJD, CCSDS CDS / CUC
# ===========================================================================


def test_time_formats_match_core_bits():
    fx = _api_470()["time_formats"]

    # Constants
    assert sidereon.ISO8601_GUARANTEED_FRACTIONAL_DIGITS == 11
    assert sidereon.ISO8601_LEAP_SECOND_GUARANTEED_FRACTIONAL_DIGITS == 14
    assert sidereon.ISO8601_MAX_FIXED_FRACTIONAL_DIGITS == 18
    assert sidereon.GPS_EPOCH_JD == 2444244.5
    assert sidereon.GPS_EPOCH_MJD == 44244.0
    assert sidereon.GPS_EPOCH_JDN == 2444245
    assert sidereon.CCSDS_EPOCH_MJD == 36204
    assert sidereon.CCSDS_EPOCH_JD == 2436204.5
    assert sidereon.CCSDS_AGENCY_1950_EPOCH_MJD == 33282

    # ISO 8601 leap second with +02:00 offset
    leap_dt = sidereon.Iso8601DateTime.parse(
        "2017-01-01T01:59:60.5+02:00", sidereon.TimeScale.UTC
    )
    assert leap_dt.scale == sidereon.TimeScale.UTC
    assert (leap_dt.year, leap_dt.month, leap_dt.day) == (2016, 12, 31)
    assert (leap_dt.hour, leap_dt.minute, leap_dt.second) == (23, 59, 60)
    assert leap_dt.attosecond == 500_000_000_000_000_000
    assert leap_dt.offset_minutes == 120
    assert not leap_dt.was_ordinal
    assert not leap_dt.was_end_of_day
    assert leap_dt.day_of_year() == 366

    leap_inst = leap_dt.to_instant()
    assert leap_inst == sidereon.ClockInstant.parse_iso8601(
        "2017-01-01T01:59:60.5+02:00", sidereon.TimeScale.UTC
    )
    _assert_instant_matches(leap_inst, fx["leap_instant"])
    assert leap_inst.to_iso8601(3) == fx["leap_iso_fixed3"]
    assert leap_inst.to_iso8601_full_precision() == fx["leap_iso_full"]

    # Format options (ordinal, space separator, no UTC suffix, fixed precision)
    fmt_opts = (
        sidereon.Iso8601FormatOptions.fixed(3)
        .with_date_format(sidereon.Iso8601DateFormat.ORDINAL)
        .with_separator(sidereon.Iso8601Separator.SPACE)
        .with_utc_suffix(sidereon.Iso8601UtcSuffix.NONE)
    )
    assert leap_inst.to_iso8601_with_options(fmt_opts) == "2016-366 23:59:60.500"
    assert fmt_opts.date_format == sidereon.Iso8601DateFormat.ORDINAL
    assert fmt_opts.separator == sidereon.Iso8601Separator.SPACE
    assert fmt_opts.utc_suffix == sidereon.Iso8601UtcSuffix.NONE
    assert fmt_opts.precision == sidereon.Iso8601Precision.fixed(3)
    assert fmt_opts.precision.kind == "fixed"
    assert fmt_opts.precision.digits == 3
    assert sidereon.Iso8601Precision.full().kind == "full"
    assert sidereon.Iso8601Precision.full().digits is None

    # CDS leap second + agency epoch wire bytes
    leap_cds = leap_inst.to_ccsds_cds(
        sidereon.CdsEpoch.standard_1958(),
        sidereon.CdsDayWidth.BITS_16,
        sidereon.CdsSubmillisResolution.MICROSECONDS,
    )
    leap_cds_wire = sidereon.encode_ccsds_cds(leap_cds, True)
    assert list(leap_cds_wire) == fx["leap_cds_wire"]
    decoded_cds = sidereon.decode_ccsds_cds(leap_cds_wire)
    assert decoded_cds == leap_cds
    assert decoded_cds.to_instant() == leap_inst
    assert sidereon.ClockInstant.from_ccsds_cds(decoded_cds) == leap_inst
    # Implicit P-field decode
    decoded_implicit = sidereon.decode_ccsds_cds(
        sidereon.encode_ccsds_cds(leap_cds, False),
        implicit_p_field=leap_cds.p_field_byte(),
    )
    assert decoded_implicit == leap_cds

    agency_epoch = sidereon.CdsEpoch.agency(sidereon.CCSDS_AGENCY_1950_EPOCH_MJD)
    assert agency_epoch.kind == "agency" and agency_epoch.is_agency
    assert agency_epoch.mjd == 33282
    agency_cds = leap_inst.to_ccsds_cds(
        agency_epoch,
        sidereon.CdsDayWidth.BITS_24,
        sidereon.CdsSubmillisResolution.PICOSECONDS,
    )
    agency_wire = sidereon.encode_ccsds_cds(agency_cds, True)
    assert list(agency_wire) == fx["agency_cds_wire"]
    assert (
        sidereon.decode_ccsds_cds(
            agency_wire, agency_epoch_mjd=sidereon.CCSDS_AGENCY_1950_EPOCH_MJD
        )
        == agency_cds
    )

    # GPST coordinate seconds, split seconds, days, split MJD, and 2-octet CUC
    gpst = sidereon.ClockInstant.parse_iso8601(
        "2026-06-17T23:59:59.12345678901", sidereon.TimeScale.GPST
    )
    _assert_instant_matches(gpst, fx["gpst_instant"])
    assert gpst.to_iso8601_full_precision() == fx["gpst_iso_full"]
    _assert_bits(gpst.gps_coord_seconds(), fx["gpst_coord_seconds"])

    gps_split = gpst.gps_coord_seconds_split()
    assert gps_split.scale == sidereon.TimeScale.GPST
    assert gps_split.whole_s == fx["gpst_coord_seconds_split"]["whole_s"]
    _assert_bits(gps_split.frac_s, fx["gpst_coord_seconds_split"]["frac_s"])
    _assert_bits(gps_split.to_seconds(), fx["gpst_coord_seconds_split"]["to_seconds"])
    assert sidereon.GpsCoordSeconds.from_instant(gpst) == gps_split
    assert sidereon.ClockInstant.from_gps_coord_seconds_split(gps_split) == gpst
    assert gps_split.to_instant() == gpst

    gps_days = gpst.gps_coord_days()
    assert gps_days.scale == sidereon.TimeScale.GPST
    assert gps_days.days == fx["gpst_coord_days"]["days"]
    _assert_bits(gps_days.fraction, fx["gpst_coord_days"]["fraction"])
    _assert_bits(gps_days.to_days(), fx["gpst_coord_days"]["to_days"])
    assert sidereon.GpsCoordDays.from_instant(gpst) == gps_days
    assert sidereon.ClockInstant.from_gps_coord_days(gps_days) == gpst

    mjd = gpst.mjd_split()
    assert mjd.scale == sidereon.TimeScale.GPST
    _assert_bits(mjd.mjd_whole, fx["gpst_mjd_split"]["mjd_whole"])
    _assert_bits(mjd.fraction, fx["gpst_mjd_split"]["fraction"])
    _assert_bits(mjd.to_mjd(), fx["gpst_mjd_split"]["to_mjd"])
    assert sidereon.ModifiedJulianDateSplit.from_instant(gpst) == mjd
    assert sidereon.ClockInstant.from_mjd_split(mjd) == gpst

    gpst_cuc_epoch = sidereon.CucEpoch.agency(sidereon.TimeScale.GPST, 44244)
    gpst_cuc = gpst.to_ccsds_cuc(gpst_cuc_epoch, 5, 6)
    assert gpst_cuc.coarse_seconds == fx["gpst_cuc"]["coarse_seconds"]
    assert gpst_cuc.fine_fraction == int(fx["gpst_cuc"]["fine_fraction"])
    gpst_wire = sidereon.encode_ccsds_cuc(gpst_cuc, True)
    assert list(gpst_wire) == fx["gpst_cuc"]["wire"]
    decoded_gpst_cuc = sidereon.decode_ccsds_cuc(
        gpst_wire, agency_epoch=(sidereon.TimeScale.GPST, 44244)
    )
    assert decoded_gpst_cuc == gpst_cuc
    assert sidereon.ClockInstant.from_ccsds_cuc(decoded_gpst_cuc) == gpst
    # 2-octet P-field
    pf, pf_len = sidereon.CcsdsCucPField.from_bytes(gpst_wire)
    assert pf_len == 2
    assert pf == gpst_cuc.p_field()
    assert pf.to_bytes() == gpst_wire[:2]
    assert pf.t_field_len() == 11

    # Level 1 TAI CUC (1-octet P-field)
    tai = sidereon.ClockInstant.parse_iso8601(
        "2017-01-01T00:00:36.5", sidereon.TimeScale.TAI
    )
    tai_cuc = tai.to_ccsds_cuc(sidereon.CucEpoch.standard_1958_tai(), 4, 2)
    assert tai_cuc.coarse_seconds == fx["tai_cuc"]["coarse_seconds"]
    assert tai_cuc.fine_fraction == int(fx["tai_cuc"]["fine_fraction"])
    tai_wire = sidereon.encode_ccsds_cuc(tai_cuc, True)
    assert list(tai_wire) == fx["tai_cuc"]["wire"]
    assert sidereon.decode_ccsds_cuc(tai_wire) == tai_cuc
    # Implicit P-field decode
    assert (
        sidereon.decode_ccsds_cuc(
            sidereon.encode_ccsds_cuc(tai_cuc, False),
            implicit_p_field=tai_cuc.p_field(),
        )
        == tai_cuc
    )


def test_clock_instant_from_datetime_and_timezone_offsets():
    # Aware non-UTC datetimes convert to UTC (never silently drop tzinfo)
    ref_utc = sidereon.ClockInstant.parse_iso8601(
        "2024-06-15T12:30:45.123456Z", sidereon.TimeScale.UTC
    )
    for offset_minutes in (0, 120, -480, 330):
        tz = dt.timezone(dt.timedelta(minutes=offset_minutes))
        local = dt.datetime(
            2024, 6, 15, 12, 30, 45, 123456, tzinfo=dt.timezone.utc
        ).astimezone(tz)
        parsed = sidereon.ClockInstant.from_datetime(local)
        assert parsed == ref_utc

    # Sub-minute offsets in mid-range years crossing UTC midnight both ways
    submin_back = dt.datetime(
        2024,
        6,
        15,
        0,
        0,
        10,
        250000,
        tzinfo=dt.timezone(dt.timedelta(seconds=30, microseconds=500000)),
    )
    assert sidereon.ClockInstant.from_datetime(
        submin_back
    ) == sidereon.ClockInstant.parse_iso8601(
        "2024-06-14T23:59:39.75Z", sidereon.TimeScale.UTC
    )
    submin_fwd = dt.datetime(
        2024, 6, 15, 23, 59, 40, tzinfo=dt.timezone(dt.timedelta(seconds=-30))
    )
    assert sidereon.ClockInstant.from_datetime(
        submin_fwd
    ) == sidereon.ClockInstant.parse_iso8601(
        "2024-06-16T00:00:10Z", sidereon.TimeScale.UTC
    )

    # Year 0001 boundary shifting into valid proleptic Gregorian year 0000
    y0001_whole = dt.datetime(
        1, 1, 1, 0, 0, 0, tzinfo=dt.timezone(dt.timedelta(hours=5))
    )
    inst_y0000_whole = sidereon.ClockInstant.from_datetime(y0001_whole)
    assert inst_y0000_whole == sidereon.ClockInstant.parse_iso8601(
        "0001-01-01T00:00:00+05:00", sidereon.TimeScale.UTC
    )
    assert inst_y0000_whole.to_iso8601(0) == "0000-12-31T19:00:00Z"

    y0001_submin = dt.datetime(
        1,
        1,
        1,
        0,
        0,
        10,
        250000,
        tzinfo=dt.timezone(dt.timedelta(seconds=30, microseconds=500000)),
    )
    inst_y0000_submin = sidereon.ClockInstant.from_datetime(y0001_submin)
    assert inst_y0000_submin == sidereon.ClockInstant.parse_iso8601(
        "0000-12-31T23:59:39.75Z", sidereon.TimeScale.UTC
    )

    # Year 9999 boundary shifting past 9999-12-31 raises Iso8601Error, not OverflowError
    y9999_whole = dt.datetime(
        9999, 12, 31, 20, 0, 0, tzinfo=dt.timezone(dt.timedelta(hours=-5))
    )
    with pytest.raises(sidereon.Iso8601Error) as y9999_whole_exc:
        sidereon.ClockInstant.from_datetime(y9999_whole)
    assert y9999_whole_exc.value.position == 0
    assert y9999_whole_exc.value.detail["kind"] == "invalid_date"

    y9999_submin = dt.datetime(
        9999, 12, 31, 23, 59, 40, tzinfo=dt.timezone(dt.timedelta(seconds=-30))
    )
    with pytest.raises(sidereon.Iso8601Error) as y9999_submin_exc:
        sidereon.ClockInstant.from_datetime(y9999_submin)
    assert y9999_submin_exc.value.position == 0
    assert y9999_submin_exc.value.detail["kind"] == "invalid_date"

    # Extreme valid sub-minute offsets near +/-24h at both year boundaries
    max_pos_offset = dt.timezone(
        dt.timedelta(hours=23, minutes=59, seconds=59, microseconds=999999)
    )
    inst_y0000_extreme = sidereon.ClockInstant.from_datetime(
        dt.datetime(1, 1, 1, 0, 0, 0, tzinfo=max_pos_offset)
    )
    assert inst_y0000_extreme == sidereon.ClockInstant.parse_iso8601(
        "0000-12-31T00:00:00.000001Z", sidereon.TimeScale.UTC
    )

    max_neg_offset = dt.timezone(
        -dt.timedelta(hours=23, minutes=59, seconds=59, microseconds=999999)
    )
    with pytest.raises(sidereon.Iso8601Error) as y9999_extreme_exc:
        sidereon.ClockInstant.from_datetime(
            dt.datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=max_neg_offset)
        )
    assert y9999_extreme_exc.value.position == 0
    assert y9999_extreme_exc.value.detail["kind"] == "invalid_date"

    # Aware datetime with non-UTC scale is refused with Iso8601Error
    aware_utc = dt.datetime(2024, 6, 15, 12, 0, 0, tzinfo=dt.timezone.utc)
    with pytest.raises(sidereon.Iso8601Error) as non_utc_exc:
        sidereon.ClockInstant.from_datetime(aware_utc, scale=sidereon.TimeScale.TAI)
    assert non_utc_exc.value.detail["kind"] == "offset_requires_utc"
    assert non_utc_exc.value.detail["scale"] == sidereon.TimeScale.TAI

    # Naive datetime interpreted directly in the requested scale
    naive = dt.datetime(2024, 6, 15, 12, 0, 0, 500000)
    tai_inst = sidereon.ClockInstant.from_datetime(naive, scale=sidereon.TimeScale.TAI)
    assert tai_inst == sidereon.ClockInstant.parse_iso8601(
        "2024-06-15T12:00:00.5", sidereon.TimeScale.TAI
    )

    # Plain date (not datetime) raises TypeError
    with pytest.raises(TypeError):
        sidereon.ClockInstant.from_datetime(dt.date(2024, 6, 15))  # type: ignore[arg-type]


def test_time_formats_against_upstream_reference_fixture():
    doc = json.loads((FIXTURES / "time" / "time_formats_reference.json").read_text())
    scale_map = {
        "TAI": sidereon.TimeScale.TAI,
        "TT": sidereon.TimeScale.TT,
        "UTC": sidereon.TimeScale.UTC,
        "GPST": sidereon.TimeScale.GPST,
        "TDB": sidereon.TimeScale.TDB,
        "TCG": sidereon.TimeScale.TCG,
        "TCB": sidereon.TimeScale.TCB,
        "tai": sidereon.TimeScale.TAI,
        "tt": sidereon.TimeScale.TT,
        "utc": sidereon.TimeScale.UTC,
        "tdb": sidereon.TimeScale.TDB,
        "tcg": sidereon.TimeScale.TCG,
        "tcb": sidereon.TimeScale.TCB,
    }
    for row in doc["erfa_dtf2d_d2dtf"]:
        scale = scale_map[row["scale"]]
        year, month, day, hour, minute, sec_text = row["civil"]
        suffix = "Z" if scale == sidereon.TimeScale.UTC else ""
        sec_padded = f"0{sec_text}" if len(sec_text.split(".")[0]) == 1 else sec_text
        iso_in = (
            f"{year:04d}-{month:02d}-{day:02d}T"
            f"{hour:02d}:{minute:02d}:{sec_padded}{suffix}"
        )
        inst = sidereon.ClockInstant.parse_iso8601(iso_in, scale)
        full = inst.to_iso8601_full_precision()
        assert sidereon.ClockInstant.parse_iso8601(full, scale) == inst
        if row["exact_split"]:
            mjd = inst.mjd_split()
            _assert_bits(mjd.mjd_whole, row["mjd_whole_bits"])
        pre_1972_step = (not row["exact_split"]) and year < 1972
        if not pre_1972_step:
            for digits_str, expected_text in row["d2dtf"].items():
                ndp = int(digits_str)
                if expected_text.startswith("10000-"):
                    with pytest.raises(sidereon.Iso8601Error):
                        inst.to_iso8601(ndp)
                    continue
                if ndp == 0 and iso_in.endswith("60.5Z"):
                    assert inst.to_iso8601(0) == "1972-07-01T00:00:00Z"
                    continue
                opts = sidereon.Iso8601FormatOptions.fixed(ndp).with_utc_suffix(
                    sidereon.Iso8601UtcSuffix.NONE
                )
                assert inst.to_iso8601_with_options(opts) == expected_text

    for row in doc["astropy_isot_yday"]:
        scale = scale_map[row["scale"]]
        inst = sidereon.ClockInstant.parse_iso8601(row["input"], scale)
        for digits_str, expected_yday in row["yday"].items():
            ndp = int(digits_str)
            y, d, t = expected_yday[:4], expected_yday[5:8], expected_yday[9:]
            expected_ord = f"{y}-{d}T{t}"
            opts = (
                sidereon.Iso8601FormatOptions.fixed(ndp)
                .with_date_format(sidereon.Iso8601DateFormat.ORDINAL)
                .with_utc_suffix(sidereon.Iso8601UtcSuffix.NONE)
            )
            assert inst.to_iso8601_with_options(opts) == expected_ord

    for row in doc["astropy_gps"]:
        gps_s = hex_to_f64(row["gps_bits"])
        inst = sidereon.ClockInstant.from_gps_coord_seconds(
            sidereon.TimeScale.GPST, gps_s
        )
        assert _bits(inst.gps_coord_seconds()) == int(row["gps_bits"], 16)


def test_iso8601_and_ccsds_error_paths():
    # Iso8601Error inherits ValueError and carries byte position + structured detail
    assert issubclass(sidereon.Iso8601Error, ValueError)
    assert issubclass(sidereon.CcsdsTimeError, ValueError)

    with pytest.raises(sidereon.Iso8601Error) as exc:
        sidereon.Iso8601DateTime.parse("2024-06-15T12:00", sidereon.TimeScale.UTC)
    assert exc.value.position == 16
    assert exc.value.detail["kind"] == "unexpected_end"

    with pytest.raises(sidereon.Iso8601Error) as exc:
        sidereon.Iso8601DateTime.parse("2024/06/15T12:00:00Z", sidereon.TimeScale.UTC)
    assert exc.value.position == 4
    assert exc.value.detail["kind"] == "unexpected_syntax"

    with pytest.raises(sidereon.Iso8601Error) as exc:
        sidereon.Iso8601DateTime.parse(
            "2024-06-15T12:00:00Zextra", sidereon.TimeScale.UTC
        )
    assert exc.value.position == 20
    assert exc.value.detail["kind"] == "trailing_characters"

    with pytest.raises(sidereon.Iso8601Error) as exc:
        sidereon.Iso8601DateTime.parse("2023-02-29T00:00:00Z", sidereon.TimeScale.UTC)
    assert exc.value.detail["kind"] == "invalid_date"

    with pytest.raises(sidereon.Iso8601Error) as exc:
        sidereon.Iso8601DateTime.parse("2024-06-15T23:59:60Z", sidereon.TimeScale.UTC)
    assert exc.value.detail["kind"] == "invalid_time"

    with pytest.raises(sidereon.Iso8601Error) as exc:
        sidereon.Iso8601DateTime.parse(
            "2024-06-15T12:00:00+25:00", sidereon.TimeScale.UTC
        )
    assert exc.value.detail["kind"] == "invalid_offset"

    with pytest.raises(sidereon.Iso8601Error) as exc:
        sidereon.Iso8601DateTime.parse("2024-06-15T12:00:00Z", sidereon.TimeScale.TT)
    assert exc.value.detail["kind"] == "offset_requires_utc"

    rfc3339 = sidereon.Iso8601Options.rfc3339()
    assert rfc3339.require_utc_designator and not rfc3339.allow_24_hour
    with pytest.raises(sidereon.Iso8601Error) as exc:
        sidereon.Iso8601DateTime.parse(
            "2024-06-15T12:00:00", sidereon.TimeScale.UTC, rfc3339
        )
    assert exc.value.detail["kind"] == "missing_utc_designator"

    # Negative and >18 fractional digits raise Iso8601Error (never OverflowError)
    inst = sidereon.ClockInstant.parse_iso8601(
        "2024-06-15T12:00:00Z", sidereon.TimeScale.UTC
    )
    for bad_digits in (-1, 19, 300):
        with pytest.raises(sidereon.Iso8601Error) as prec_exc:
            inst.to_iso8601(bad_digits)
        assert prec_exc.value.position is None
        assert prec_exc.value.detail["kind"] == "invalid_precision"
    with pytest.raises(sidereon.Iso8601Error):
        sidereon.Iso8601Precision.fixed(-1)
    with pytest.raises(sidereon.Iso8601Error):
        sidereon.Iso8601FormatOptions.fixed(-1)

    # GPS coord / MJD errors raise ValueError with TimeModelError detail
    with pytest.raises(ValueError) as tm_err:
        sidereon.GpsCoordSeconds(sidereon.TimeScale.GPST, 0, float("nan"))
    assert tm_err.value.detail["family"] == "TimeModelError"
    with pytest.raises(ValueError) as tm_err2:
        sidereon.GpsCoordDays(sidereon.TimeScale.GPST, 0, 1.5)
    assert tm_err2.value.detail["family"] == "TimeModelError"
    with pytest.raises(ValueError) as tm_err3:
        sidereon.ModifiedJulianDateSplit(sidereon.TimeScale.GPST, float("inf"), 0.0)
    assert tm_err3.value.detail["family"] == "TimeModelError"
    leap_utc = sidereon.ClockInstant.parse_iso8601(
        "2016-12-31T23:59:60.5Z", sidereon.TimeScale.UTC
    )
    with pytest.raises(ValueError) as tm_err4:
        leap_utc.gps_coord_seconds()
    assert tm_err4.value.detail["family"] == "TimeModelError"

    # CCSDS errors (negative / oversized counters raise CcsdsTimeError)
    with pytest.raises(sidereon.CcsdsTimeError) as exc:
        sidereon.decode_ccsds_cds(b"")
    assert exc.value.detail["kind"] == "empty_input"

    with pytest.raises(sidereon.CcsdsTimeError) as exc:
        sidereon.decode_ccsds_cds(bytes([0x40, 0x00]))
    assert exc.value.detail["kind"] == "truncated"

    with pytest.raises(sidereon.CcsdsTimeError) as exc:
        sidereon.decode_ccsds_cds(bytes([0x40, 0, 0, 0, 0, 0, 0, 0xFF]))
    assert exc.value.detail["kind"] == "trailing_bytes"

    with pytest.raises(sidereon.CcsdsTimeError) as exc:
        sidereon.CcsdsCdsPField.from_byte(0x10)
    assert exc.value.detail["kind"] == "unsupported_code_id"

    with pytest.raises(sidereon.CcsdsTimeError) as exc:
        sidereon.CcsdsCdsPField.from_byte(0xC0)
    assert exc.value.detail["kind"] == "unsupported_extension"

    with pytest.raises(sidereon.CcsdsTimeError) as exc:
        sidereon.CcsdsCdsPField.from_byte(0x43)
    assert exc.value.detail["kind"] == "reserved_submillis_code"

    with pytest.raises(sidereon.CcsdsTimeError) as exc:
        sidereon.decode_ccsds_cds(bytes([0x48, 0, 0, 0, 0, 0, 0]))
    assert exc.value.detail["kind"] == "missing_agency_epoch"

    with pytest.raises(sidereon.CcsdsTimeError) as exc:
        sidereon.CdsSubmillis.microseconds(-1)
    assert exc.value.detail["kind"] == "invalid_counter"

    with pytest.raises(sidereon.CcsdsTimeError) as exc:
        sidereon.CcsdsCdsTime(
            sidereon.CdsEpoch.standard_1958(), sidereon.CdsDayWidth.BITS_16, -5, 0
        )
    assert exc.value.detail["kind"] == "invalid_counter"

    with pytest.raises(sidereon.CcsdsTimeError) as exc:
        sidereon.CcsdsCdsTime(
            sidereon.CdsEpoch.standard_1958(),
            sidereon.CdsDayWidth.BITS_16,
            0,
            86_400_000,
        ).to_instant()
    assert exc.value.detail["kind"] == "invalid_leap_second"

    with pytest.raises(sidereon.CcsdsTimeError) as exc:
        sidereon.CcsdsCucPField(False, 0, 0)
    assert exc.value.detail["kind"] == "invalid_format"

    with pytest.raises(sidereon.CcsdsTimeError) as exc:
        sidereon.CcsdsCucTime(sidereon.CucEpoch.standard_1958_tai(), 4, 0, -1, 0)
    assert exc.value.detail["kind"] == "invalid_counter"

    with pytest.raises(sidereon.CcsdsTimeError) as exc:
        sidereon.ClockInstant.parse_iso8601(
            "2024-06-15T12:00:00Z", sidereon.TimeScale.UTC
        ).to_ccsds_cuc(sidereon.CucEpoch.standard_1958_tai(), 4, 0)
    assert exc.value.detail["kind"] == "unsupported_scale"


# ===========================================================================
# Step 2.4: Batch observable predictions with media + direct DTED builders
# ===========================================================================


def test_predict_batch_and_media_match_core_bits_and_all_sources():
    fx = _api_470()["batch_observables"]
    sp3_bytes = (
        FIXTURES / "sp3" / "GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    ).read_bytes()
    sp3 = sidereon.load_sp3(sp3_bytes)
    t0 = hex_to_f64(fx["t0"])
    t1 = hex_to_f64(fx["t1"])
    l1_hz = sidereon.carrier_frequency_hz(
        sidereon.GnssSystem.GPS, sidereon.CarrierBand.L1
    )

    sats = ["G08", "G10", "G16"]
    rx_a = np.array([2_849_876.0, 2_196_151.0, 5_249_058.0], dtype=np.float64)
    rx_b = np.array([2_849_906.0, 2_196_111.0, 5_249_078.0], dtype=np.float64)
    receivers = np.vstack([rx_a, rx_a, rx_b])
    epochs = np.array([t0, t0, t1], dtype=np.float64)

    batch_serial = sidereon.predict_batch(
        sp3,
        sats,
        receivers,
        epochs,
        l1_hz,
        light_time=True,
        sagnac=True,
        parallel=False,
    )
    batch_parallel = sidereon.predict_batch(
        sp3, sats, receivers, epochs, l1_hz, light_time=True, sagnac=True, parallel=True
    )
    assert len(batch_serial) == len(batch_parallel) == 3
    for ser, par, exp in zip(batch_serial, batch_parallel, fx["batch"]):
        assert ser is not None and par is not None
        for field in (
            "geometric_range_m",
            "range_rate_m_s",
            "doppler_hz",
            "elevation_deg",
            "azimuth_deg",
            "transmit_time_j2000_s",
        ):
            assert _bits(getattr(ser, field)) == _bits(getattr(par, field))
            _assert_bits(getattr(ser, field), exp[field])

    met = sidereon.Met(1010.0, 290.0, 0.6)
    alpha = [1.1176e-8, 2.2352e-8, -5.9605e-8, -1.1921e-7]
    beta = [1.1674e5, -1.1469e5, -1.3107e5, 1.9661e5]

    tropo_niell = sidereon.ObservableTroposphereCorrection(
        met=met, mapping=sidereon.MappingModel.niell()
    )
    iono_klob = sidereon.ObservableIonosphereCorrection.klobuchar(alpha, beta)
    assert iono_klob.kind == "klobuchar"

    media_ser = sidereon.predict_batch_with_media(
        sp3,
        sats,
        receivers,
        epochs,
        l1_hz,
        light_time=True,
        sagnac=True,
        troposphere=tropo_niell,
        ionosphere=iono_klob,
        parallel=False,
    )
    media_par = sidereon.predict_batch_with_media(
        sp3,
        sats,
        receivers,
        epochs,
        l1_hz,
        light_time=True,
        sagnac=True,
        troposphere=tropo_niell,
        ionosphere=iono_klob,
        parallel=True,
    )
    for idx, (ser, par, exp) in enumerate(zip(media_ser, media_par, fx["batch_klob"])):
        assert ser is not None and par is not None
        scalar = sidereon.predict_with_media(
            sp3,
            sats[idx],
            receivers[idx],
            float(epochs[idx]),
            l1_hz,
            light_time=True,
            sagnac=True,
            troposphere=tropo_niell,
            ionosphere=iono_klob,
        )
        assert ser.media == par.media == scalar.media
        _assert_bits(ser.range_m, exp["range_m"])
        _assert_bits(par.range_m, exp["range_m"])
        _assert_bits(scalar.range_m, exp["range_m"])
        _assert_bits(ser.prediction.geometric_range_m, exp["geometric_range_m"])
        _assert_bits(ser.media.troposphere_m, exp["troposphere_m"])
        _assert_bits(ser.media.ionosphere_m, exp["ionosphere_m"])
        _assert_bits(ser.media.total_m, exp["total_m"])

    # VMF1 + Galileo NeQuick-G
    tropo_vmf1 = sidereon.ObservableTroposphereCorrection(
        met=met, mapping=sidereon.MappingModel.vmf1(0.00123, 0.00055)
    )
    iono_neq = sidereon.ObservableIonosphereCorrection.galileo_nequick_g(63.7, 0.0, 0.0)
    assert iono_neq.kind == "galileo_nequick_g"
    neq_batch = sidereon.predict_batch_with_media(
        sp3,
        sats,
        receivers,
        epochs,
        l1_hz,
        light_time=True,
        sagnac=True,
        troposphere=tropo_vmf1,
        ionosphere=iono_neq,
    )
    for actual, exp in zip(neq_batch, fx["batch_neq"]):
        assert actual is not None
        _assert_bits(actual.range_m, exp["range_m"])
        _assert_bits(actual.media.troposphere_m, exp["troposphere_m"])
        _assert_bits(actual.media.ionosphere_m, exp["ionosphere_m"])

    # IONEX + IONEX with policy
    map0_s = sidereon.RtklibEpoch.from_civil(2020, 6, 24, 0, 0, 0.0).parts()[0]
    map1_s = sidereon.RtklibEpoch.from_civil(2020, 6, 25, 0, 0, 0.0).parts()[0]
    ionex_grid = sidereon.Ionex.from_samples(
        sidereon.TecGridSamples(
            map_epochs_j2000_s=np.array([map0_s, map1_s], dtype=np.int64),
            lat_nodes_deg=np.array([80.0, -80.0], dtype=np.float64),
            lon_nodes_deg=np.array([-180.0, 180.0], dtype=np.float64),
            dlat_deg=-160.0,
            dlon_deg=360.0,
            shell_height_km=450.0,
            base_radius_km=6371.0,
            exponent=-1,
            tec_maps=np.array(
                [[[10.0, 10.0], [10.0, 10.0]], [[14.0, 14.0], [14.0, 14.0]]],
                dtype=np.float64,
            ),
            header=sidereon.IonexHeader(sidereon.IonexMappingFunction.cos_z()),
        )
    )
    iono_ionex = sidereon.ObservableIonosphereCorrection.ionex(ionex_grid)
    iono_ionex_pol = sidereon.ObservableIonosphereCorrection.ionex(
        ionex_grid, sidereon.IonexSlantPolicy()
    )
    assert iono_ionex.kind == "ionex"
    assert iono_ionex_pol.kind == "ionex_with_policy"
    ionex_batch = sidereon.predict_batch_with_media(
        sp3,
        sats,
        receivers,
        epochs,
        l1_hz,
        light_time=True,
        sagnac=True,
        troposphere=tropo_niell,
        ionosphere=iono_ionex,
    )
    ionex_pol_batch = sidereon.predict_batch_with_media(
        sp3,
        sats,
        receivers,
        epochs,
        l1_hz,
        light_time=True,
        sagnac=True,
        troposphere=tropo_niell,
        ionosphere=iono_ionex_pol,
    )
    for a, b, exp in zip(ionex_batch, ionex_pol_batch, fx["batch_ionex"]):
        assert a is not None and b is not None
        _assert_bits(a.range_m, exp["range_m"])
        _assert_bits(b.range_m, exp["range_m"])
        _assert_bits(a.media.ionosphere_m, exp["ionosphere_m"])

    # Exercise all 7 supported ephemeris source types
    samples = sidereon.PreciseEphemerisSamples.from_samples(
        sp3.precise_ephemeris_samples()
    )
    interp = sidereon.PreciseEphemerisInterpolant.from_sp3(sp3)
    artifact = sidereon.PreciseInterpolantArtifact.from_bytes(
        sp3.precise_interpolant_artifact_bytes()
    )
    for precise_src in (samples, interp, artifact):
        res = sidereon.predict_batch(
            precise_src, ["G08"], rx_a.reshape(1, 3), np.array([t0]), l1_hz
        )
        assert res[0] is not None and math.isfinite(res[0].geometric_range_m)

    nav = sidereon.load_rinex_nav(
        (FIXTURES / "nav" / "ESBC00DNK_R_20201770000_01D_MN.rnx").read_bytes()
    )
    sbas = sidereon.SbasCorrectedEphemeris(nav, sidereon.SbasCorrectionStore(), "S35")
    ssr = sidereon.SsrCorrectedEphemeris(
        nav,
        sidereon.SsrCorrectionStore(),
        fallback=sidereon.SsrFallbackPolicy(
            sidereon.MissingCorrectionAction.FALL_BACK_TO_BROADCAST
        ),
    )
    sp3_nav = sidereon.load_sp3(
        (FIXTURES / "sp3" / "COD0MGXFIN_20201770000_01D_05M_ORB.SP3").read_bytes()
    )
    t_nav = float(sp3_nav.epochs_j2000_seconds[len(sp3_nav.epochs_j2000_seconds) // 2])
    rx_nav = np.array([[3_513_000.0, 778_000.0, 5_248_000.0]], dtype=np.float64)
    for bc_src in (nav, sbas, ssr):
        res = sidereon.predict_batch(bc_src, ["G01"], rx_nav, np.array([t_nav]), l1_hz)
        assert len(res) == 1
        assert res[0] is not None and math.isfinite(res[0].geometric_range_m)

    # NoEphemeris returns None in batch (and SP3 out-of-range raises SolveError)
    missing = sidereon.predict_batch(
        nav, ["G01"], rx_nav, np.array([t_nav + 1e7]), l1_hz
    )
    assert missing == [None]
    with pytest.raises(sidereon.SolveError):
        sidereon.predict_batch(
            sp3, ["G32"], rx_a.reshape(1, 3), np.array([t0 + 1e7]), l1_hz
        )

    # Error paths: bad source, mismatched lengths, non-finite receiver
    with pytest.raises(TypeError):
        sidereon.predict_batch("not a source", sats, receivers, epochs, l1_hz)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        sidereon.predict_batch(sp3, ["G08"], receivers, epochs, l1_hz)

    bad_rx = np.array([float("nan"), 0.0, 0.0], dtype=np.float64)
    with pytest.raises(ValueError) as bad_obs:
        sidereon.predict_with_media(sp3, "G08", bad_rx, t0, l1_hz)
    assert bad_obs.value.detail["family"] == "ObservablesError"


def test_mmap_terrain_direct_dted_builders_and_errors(tmp_path):
    tiles_dir = FIXTURES / "dted" / "tiles"
    tile_path = tiles_dir / "n36_w107_1arc_v3.dt2"
    entry = sidereon.DtedTileListEntry.from_indices(36, -107, str(tile_path))

    # from_dted_tile_list matches dted_tile_list_to_mmap_store byte for byte
    expected_list_bytes = sidereon.dted_tile_list_to_mmap_store([entry])
    terrain_list = sidereon.MmapTerrain.from_dted_tile_list([entry])
    assert terrain_list.to_bytes() == expected_list_bytes
    assert terrain_list.digest_provenance() == "verified"
    assert (
        terrain_list.checksum64()
        == sidereon.MmapTerrain.from_bytes(expected_list_bytes).checksum64()
    )

    # from_dted_tree matches dted_tree_to_mmap_store byte for byte
    expected_tree_bytes = sidereon.dted_tree_to_mmap_store(tiles_dir)
    terrain_tree = sidereon.MmapTerrain.from_dted_tree(tiles_dir)
    assert terrain_tree.to_bytes() == expected_tree_bytes
    assert terrain_tree.digest_provenance() == "verified"
    assert (
        terrain_tree.checksum64()
        == sidereon.MmapTerrain.from_bytes(expected_tree_bytes).checksum64()
    )

    # Query heights agree bit for bit with the store opened from bytes
    from_bytes = sidereon.MmapTerrain.from_bytes(expected_tree_bytes)
    assert _bits(terrain_tree.height_m(-106.5, 36.5)) == _bits(
        from_bytes.height_m(-106.5, 36.5)
    )

    # Error paths retain typed TerrainStoreError detail
    with pytest.raises(ValueError) as missing_dir:
        sidereon.MmapTerrain.from_dted_tree(tmp_path / "does_not_exist")
    assert isinstance(missing_dir.value.detail, sidereon.TerrainStoreError)

    empty_terrain = sidereon.MmapTerrain.from_dted_tile_list([])
    with pytest.raises(sidereon.TerrainError) as missing_tile:
        empty_terrain.height_m(-106.5, 36.5)
    assert missing_tile.value.detail.kind == "MissingTerrainTile"

    wrong_id = sidereon.DtedTileListEntry.from_indices(35, -107, str(tile_path))
    with pytest.raises(ValueError) as mismatch:
        sidereon.MmapTerrain.from_dted_tile_list([wrong_id])
    assert isinstance(mismatch.value.detail, sidereon.TerrainStoreError)
    assert mismatch.value.detail.kind == "TileIdMismatch"

    with pytest.raises(ValueError) as dup_list:
        sidereon.MmapTerrain.from_dted_tile_list([entry, entry])
    assert isinstance(dup_list.value.detail, sidereon.TerrainStoreError)
    assert dup_list.value.detail.kind == "DuplicateTile"
