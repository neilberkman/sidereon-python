"""Bit-exact tests for GPS LNAV and CNAV broadcast ephemeris fitting."""

from __future__ import annotations

from pathlib import Path

import pytest
import sidereon
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64


def _fx():
    return core_goldens()["api_460"]["broadcast_fit"]


def _assert_accuracy_bits(actual, expected) -> None:
    for field in (
        "position_max_m",
        "position_rms_m",
        "orbit_ure_max_m",
        "orbit_ure_rms_m",
        "clock_max_m",
        "clock_rms_m",
        "ure_max_m",
        "ure_rms_m",
    ):
        assert float(getattr(actual, field)).hex() == hex_to_f64(expected[field]).hex()


def test_broadcast_fit_constants_and_options():
    fx = _fx()
    assert (
        float(sidereon.GPS_CNAV_A_REF_M).hex()
        == hex_to_f64(fx["GPS_CNAV_A_REF_M"]).hex()
    )
    assert (
        float(sidereon.GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S).hex()
        == hex_to_f64(fx["GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S"]).hex()
    )

    lnav_msg = sidereon.BroadcastFitMessage.GPS_LNAV
    cnav_msg = sidereon.BroadcastFitMessage.GPS_CNAV
    assert lnav_msg.label == "gps_lnav"
    assert cnav_msg.label == "gps_cnav"
    assert lnav_msg.nominal_fit_interval_s() == 14_400.0
    assert cnav_msg.nominal_fit_interval_s() == 10_800.0
    assert lnav_msg.reference_time_step_s() == 16.0
    assert cnav_msg.reference_time_step_s() == 300.0
    assert lnav_msg.nav_message() == sidereon.NavMessage.GPS_LNAV
    assert cnav_msg.nav_message() == sidereon.NavMessage.GPS_CNAV

    cnav_opts = sidereon.BroadcastFitOptions.for_message(cnav_msg)
    assert cnav_opts == sidereon.BroadcastFitOptions(cnav_msg)
    assert cnav_opts.fit_interval_s == 10_800.0
    assert cnav_opts.sample_step_s == 300.0


def test_lnav_and_cnav_fits_match_engine_bits():
    fx = _fx()
    sp3_path = (
        Path(CORE_FIXTURES)
        / "sp3"
        / "IGS0OPSULT_20261791200_02D_15M_ORB_G01_G03_2130_0530.SP3"
    )
    nav_path = Path(CORE_FIXTURES) / "nav" / "BRD400DLR_S_20261800000_01H_MN_trim.rnx"
    sp3 = sidereon.load_sp3(sp3_path.read_bytes())
    nav = sidereon.load_rinex_nav(nav_path.read_bytes())
    interp = sidereon.PreciseEphemerisInterpolant.from_sp3(sp3)

    records = [
        r
        for r in nav.records
        if r.message in (sidereon.NavMessage.GPS_LNAV, sidereon.NavMessage.GPS_CNAV)
    ]
    assert len(records) == len(fx["cases"])

    for record, exp in zip(records, fx["cases"], strict=True):
        msg = (
            sidereon.BroadcastFitMessage.GPS_LNAV
            if exp["message"] == "gps_lnav"
            else sidereon.BroadcastFitMessage.GPS_CNAV
        )
        options = sidereon.BroadcastFitOptions.for_message(msg)
        toe = sidereon.GnssWeekTow(
            sidereon.TimeScale.GPST, exp["toe_week"], hex_to_f64(exp["toe_tow_s"])
        )
        fit = sidereon.fit_broadcast_ephemeris(sp3, exp["satellite"], toe, options)
        assert fit.sample_count == exp["sample_count"]
        assert fit.status == exp["status"]
        assert fit.nfev == exp["nfev"]
        assert fit.njev == exp["njev"]
        assert float(fit.cost).hex() == hex_to_f64(exp["cost"]).hex()
        assert float(fit.optimality).hex() == hex_to_f64(exp["optimality"]).hex()
        _assert_accuracy_bits(fit.float.accuracy, exp["float_accuracy"])
        _assert_accuracy_bits(fit.quantized.accuracy, exp["quantized_accuracy"])

        transmitted = sidereon.broadcast_record_fit_accuracy(sp3, record, options)
        _assert_accuracy_bits(transmitted, exp["transmitted_accuracy"])
        assert fit.quantized.accuracy.position_rms_m < transmitted.position_rms_m

        requantized = sidereon.quantize_broadcast_record(fit.float.record)
        assert (
            float(requantized.elements.sqrt_a).hex()
            == hex_to_f64(exp["quantized_sqrt_a"]).hex()
        )
        assert (
            float(requantized.clock.af0).hex() == hex_to_f64(exp["quantized_af0"]).hex()
        )
        if exp["quantized_adot_m_s"] is None:
            assert requantized.cnav is None
        else:
            assert requantized.cnav is not None
            assert (
                float(requantized.cnav.adot_m_s).hex()
                == hex_to_f64(exp["quantized_adot_m_s"]).hex()
            )

    # Verify non-SP3 EphemerisSource (PreciseEphemerisInterpolant) matches bit-for-bit.
    first = fx["cases"][0]
    toe0 = sidereon.GnssWeekTow(
        sidereon.TimeScale.GPST, first["toe_week"], hex_to_f64(first["toe_tow_s"])
    )
    interp_fit = sidereon.fit_broadcast_ephemeris(interp, first["satellite"], toe0)
    _assert_accuracy_bits(interp_fit.quantized.accuracy, first["quantized_accuracy"])


def test_broadcast_fit_error_payloads():
    sp3_path = (
        Path(CORE_FIXTURES)
        / "sp3"
        / "IGS0OPSULT_20261791200_02D_15M_ORB_G01_G03_2130_0530.SP3"
    )
    sp3 = sidereon.load_sp3(sp3_path.read_bytes())
    toe = sidereon.GnssWeekTow(sidereon.TimeScale.GPST, 2425, 93_600.0)

    with pytest.raises(sidereon.BroadcastFitError) as not_gps:
        sidereon.fit_broadcast_ephemeris(sp3, "E01", toe)
    assert isinstance(not_gps.value, sidereon.SolveError)
    assert not_gps.value.detail["kind"] == "not_gps"
    assert not_gps.value.detail["satellite"] == "E01"

    bad_toe = sidereon.GnssWeekTow(sidereon.TimeScale.GPST, 2425, 93_601.0)
    with pytest.raises(sidereon.BroadcastFitError) as bad_grid:
        sidereon.fit_broadcast_ephemeris(sp3, "G01", bad_toe)
    assert bad_grid.value.detail["kind"] == "reference_time_not_representable"

    opts = sidereon.BroadcastFitOptions(max_nfev=1)
    with pytest.raises(sidereon.BroadcastFitError) as nonconv:
        sidereon.fit_broadcast_ephemeris(sp3, "G01", toe, opts)
    assert nonconv.value.detail["kind"] == "did_not_converge"
    assert isinstance(nonconv.value.detail["result"], sidereon.BroadcastFit)
