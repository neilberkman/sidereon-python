"""Bit-exact tests for prediction_quality assessment and continuity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64


def _fx():
    return core_goldens()["api_460"]["prediction_quality"]


def _assert_los_bits(actual, expected) -> None:
    assert actual is not None
    assert actual.count == expected["count"]
    for field in (
        "range_max_abs_m",
        "range_rms_m",
        "range_rate_max_abs_m_s",
        "range_rate_rms_m_s",
        "code_phase_max_abs_chips",
        "code_phase_rms_chips",
        "doppler_max_abs_hz",
        "doppler_rms_hz",
    ):
        assert float(getattr(actual, field)).hex() == hex_to_f64(expected[field]).hex()


def test_prediction_span_grid_and_constants():
    assert sidereon.MAX_SPAN_EPOCHS == 1_000_000
    assert sidereon.DEFAULT_GRID_LATITUDE_BANDS == 36
    assert sidereon.DEFAULT_GRID_LONGITUDES == 72
    assert sidereon.MAX_GRID_RECEIVERS == 1_000_000
    assert sidereon.ComparedSource.PREDICTED.label == "predicted"
    assert sidereon.ComparedSource.TRUTH.label == "truth"

    span = sidereon.PredictionSpan(100.0, 400.0, 100.0)
    assert span.start_j2000_s == 100.0
    assert span.end_j2000_s == 400.0
    assert span.step_s == 100.0
    assert list(span.epochs_j2000_s()) == [100.0, 200.0, 300.0, 400.0]

    inst = sidereon.PredictionSpan.instant(250.0)
    assert list(inst.epochs_j2000_s()) == [250.0]

    default_grid = sidereon.ReceiverGrid()
    assert default_grid.receiver_count == 36 * 72
    assert default_grid.positions_ecef_m().shape == (36 * 72, 3)

    small_grid = sidereon.ReceiverGrid.equal_area(4, 6)
    assert small_grid.receiver_count == 24
    pos = small_grid.positions_ecef_m()
    assert pos.shape == (24, 3)
    from_arr = sidereon.ReceiverGrid.from_ecef_m(pos)
    from_seq = sidereon.ReceiverGrid.from_ecef_m(pos.tolist())
    assert from_arr == from_seq
    assert np.array_equal(from_arr.positions_ecef_m(), pos)

    with pytest.raises(sidereon.PredictionQualityError) as bad_span:
        sidereon.PredictionSpan(400.0, 100.0, 10.0)
    assert isinstance(bad_span.value, sidereon.SolveError)
    assert bad_span.value.detail["kind"] == "invalid_input"

    with pytest.raises(sidereon.PredictionQualityError) as bad_grid:
        sidereon.ReceiverGrid.from_ecef_m([[0.0, 0.0, 0.0]])
    assert bad_grid.value.detail["kind"] == "invalid_input"


def test_assess_prediction_and_continuity_match_engine_bits():
    fx = _fx()
    sp3_dir = Path(CORE_FIXTURES) / "sp3"
    nav_dir = Path(CORE_FIXTURES) / "nav"

    sp3_fin = sidereon.load_sp3(
        (sp3_dir / "IGS0OPSFIN_20261330000_03H_15M_ORB.SP3").read_bytes()
    )
    sp3_ult_1800 = sidereon.load_sp3(
        (sp3_dir / "IGS0OPSULT_20261311800_02D_15M_ORB_2245_0415.SP3").read_bytes()
    )
    sp3_ult_0000 = sidereon.load_sp3(
        (sp3_dir / "IGS0OPSULT_20261320000_02D_15M_ORB_2145_0415.SP3").read_bytes()
    )

    span = sidereon.PredictionSpan(
        hex_to_f64(fx["span_start_j2000_s"]),
        hex_to_f64(fx["span_end_j2000_s"]),
        900.0,
    )
    sats = ["G01", "G02", "G03"]
    opts = sidereon.PredictionQualityOptions(
        grid=sidereon.ReceiverGrid.equal_area(12, 24)
    )
    report = sidereon.assess_prediction(sp3_ult_1800, sp3_fin, sats, span, opts)
    assert len(report.epochs_j2000_s) == fx["span_epoch_count"]
    g01 = report.per_satellite[0]
    assert g01.satellite == "G01"
    assert g01.orbit_regime == sidereon.OrbitRegime.MEO
    assert g01.sisre_weights is not None
    assert g01.coverage.scored == fx["g01_scored"]
    assert g01.coverage.clocked == fx["g01_clocked"]
    assert float(g01.radial.rms_m).hex() == hex_to_f64(fx["g01_radial_rms_m"]).hex()
    assert float(g01.orbit_3d.rms_m).hex() == hex_to_f64(fx["g01_orbit_3d_rms_m"]).hex()
    assert (
        float(g01.sisre_orbit.rms_m).hex()
        == hex_to_f64(fx["g01_sisre_orbit_rms_m"]).hex()
    )
    assert float(g01.clock.rms_m).hex() == hex_to_f64(fx["g01_clock_rms_m"]).hex()
    assert float(g01.sisre.rms_m).hex() == hex_to_f64(fx["g01_sisre_rms_m"]).hex()
    _assert_los_bits(g01.line_of_sight_orbit, fx["g01_los_orbit"])
    _assert_los_bits(g01.line_of_sight, fx["g01_los"])
    assert (
        float(g01.epochs[0].components.radial_m).hex()
        == hex_to_f64(fx["g01_epoch0_radial_m"]).hex()
    )
    assert (
        float(g01.epochs[0].clock_rate_m_s).hex()
        == hex_to_f64(fx["g01_epoch0_clock_rate_m_s"]).hex()
    )

    # Verify non-SP3 sources (PreciseEphemerisInterpolant) work identically.
    interp_pred = sidereon.PreciseEphemerisInterpolant.from_sp3(sp3_ult_1800)
    interp_truth = sidereon.PreciseEphemerisInterpolant.from_sp3(sp3_fin)
    interp_report = sidereon.assess_prediction(
        interp_pred, interp_truth, sats, span, opts
    )
    assert interp_report == report

    cont = sidereon.prediction_continuity(sp3_ult_1800, sp3_ult_0000, sats, span, opts)
    g01_cont = cont.per_satellite[0]
    assert g01_cont.satellite == "G01"
    assert g01_cont.overlap_epochs == fx["cont_g01_overlap_epochs"]
    assert (
        float(g01_cont.orbit_3d_max_m).hex()
        == hex_to_f64(fx["cont_g01_orbit_3d_max_m"]).hex()
    )
    assert (
        float(g01_cont.clock_max_abs_m).hex()
        == hex_to_f64(fx["cont_g01_clock_max_abs_m"]).hex()
    )
    _assert_los_bits(g01_cont.line_of_sight, fx["cont_g01_los"])

    # Position-only SP3 satellite (G21 on day 120) scores orbit-only with no clock.
    sp3_120 = sidereon.load_sp3(
        (sp3_dir / "IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3").read_bytes()
    )
    nav_120 = sidereon.load_rinex_nav(
        (nav_dir / "BRDC00WRD_2026120_0800-1400_GPS.rnx").read_bytes()
    )
    span_120 = sidereon.PredictionSpan(
        hex_to_f64(fx["day120_span_start_j2000_s"]),
        hex_to_f64(fx["day120_span_end_j2000_s"]),
        900.0,
    )
    report_120 = sidereon.assess_prediction(
        nav_120, sp3_120, ["G01", "G21"], span_120, opts
    )
    g21 = report_120.per_satellite[1]
    assert g21.coverage.scored == fx["day120_g21_scored"]
    assert g21.coverage.clocked == fx["day120_g21_clocked"]
    assert g21.clock is None
    assert g21.sisre is None
    assert (
        float(g21.sisre_orbit.rms_m).hex()
        == hex_to_f64(fx["day120_g21_sisre_orbit_rms_m"]).hex()
    )
    _assert_los_bits(g21.line_of_sight_orbit, fx["day120_g21_los_orbit"])
