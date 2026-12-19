"""Bit-exact tests for optional-clock reads and re-exported engine modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64


def _fx():
    return core_goldens()["api_460"]


def _bits_list(values) -> list[str]:
    return [float(v).hex() for v in values]


def _hex_bits_list(hex_values) -> list[str]:
    return [hex_to_f64(h).hex() for h in hex_values]


def _assert_opt_clock_matches(actual, expected) -> None:
    assert actual is not None
    assert _bits_list(actual.position_ecef_m) == _hex_bits_list(
        expected["position_ecef_m"]
    )
    if expected["clock_s"] is None:
        assert actual.clock_s is None
    else:
        assert actual.clock_s is not None
        assert float(actual.clock_s).hex() == hex_to_f64(expected["clock_s"]).hex()


def test_optional_clock_read_on_all_ephemeris_sources():
    fx = _fx()["optional_clock"]
    sp3_path = Path(CORE_FIXTURES) / "sp3" / "IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3"
    nav_path = Path(CORE_FIXTURES) / "nav" / "ESBC00DNK_R_20201770000_01D_MN.rnx"

    sp3 = sidereon.load_sp3(sp3_path.read_bytes())
    interp = sidereon.PreciseEphemerisInterpolant.from_sp3(sp3)
    artifact = sidereon.PreciseInterpolantArtifact.from_bytes(
        sp3.precise_interpolant_artifact_bytes()
    )
    selection = sidereon.select_sp3([sp3], float(sp3.epochs_j2000_seconds[0]))
    epoch = hex_to_f64(fx["sp3_epoch_j2000_s"])

    _assert_opt_clock_matches(
        sp3.try_position_optional_clock_selected_at_j2000_s("G01", epoch, epoch),
        fx["sp3_g01"],
    )
    _assert_opt_clock_matches(
        sp3.try_position_optional_clock_selected_at_j2000_s("G21", epoch),
        fx["sp3_g21_no_clock"],
    )
    _assert_opt_clock_matches(
        interp.try_position_optional_clock_selected_at_j2000_s("G21", epoch, epoch),
        fx["interpolant_g21_no_clock"],
    )
    _assert_opt_clock_matches(
        artifact.try_position_optional_clock_selected_at_j2000_s("G21", epoch, epoch),
        fx["mmap_g21_no_clock"],
    )
    _assert_opt_clock_matches(
        selection.try_position_optional_clock_selected_at_j2000_s("G21", epoch, epoch),
        fx["selection_g21_no_clock"],
    )

    nav = sidereon.load_rinex_nav(nav_path.read_bytes())
    nav_epoch = hex_to_f64(fx["nav_epoch_j2000_s"])
    sbas = sidereon.SbasCorrectedEphemeris(nav, sidereon.SbasCorrectionStore(), "S35")
    ssr = sidereon.SsrCorrectedEphemeris(
        nav,
        sidereon.SsrCorrectionStore(),
        fallback=sidereon.SsrFallbackPolicy(
            sidereon.MissingCorrectionAction.FALL_BACK_TO_BROADCAST
        ),
    )

    _assert_opt_clock_matches(
        nav.try_position_optional_clock_selected_at_j2000_s("G01", nav_epoch),
        fx["broadcast_g01"],
    )
    _assert_opt_clock_matches(
        sbas.try_position_optional_clock_selected_at_j2000_s("G01", nav_epoch),
        fx["sbas_g01"],
    )
    _assert_opt_clock_matches(
        ssr.try_position_optional_clock_selected_at_j2000_s("G01", nav_epoch),
        fx["ssr_g01"],
    )


def test_tolerances_constants_match_engine_bits():
    fx = _fx()["tolerances"]
    for name, expected_hex in fx.items():
        value = getattr(sidereon, name)
        assert float(value).hex() == hex_to_f64(expected_hex).hex()


def test_frame_geocentric_and_itrf_helpers_match_engine_bits():
    fx = _fx()["frame"]
    pos = [hex_to_f64(h) for h in fx["position_ecef_m"]]
    up = sidereon.geocentric_up(pos)
    east = sidereon.geocentric_east(up)
    neu_n, neu_e, neu_u = sidereon.geocentric_neu_basis(pos)

    assert _bits_list(up) == _hex_bits_list(fx["up"])
    assert _bits_list(east) == _hex_bits_list(fx["east"])
    assert _bits_list(neu_n) == _hex_bits_list(fx["neu_north"])
    assert _bits_list(neu_e) == _hex_bits_list(fx["neu_east"])
    assert _bits_list(neu_u) == _hex_bits_list(fx["neu_up"])

    geo = sidereon.Wgs84Geodetic(0.85, 0.22, 123.45)
    itrf = sidereon.geodetic_to_itrf(geo)
    assert isinstance(itrf, sidereon.ItrfPositionM)
    assert _bits_list(itrf.as_array()) == _hex_bits_list(fx["itrf"])

    back = sidereon.itrf_to_geodetic(itrf)
    assert _bits_list([back.lat_rad, back.lon_rad, back.height_m]) == _hex_bits_list(
        fx["back_geodetic"]
    )

    vel = sidereon.ItrfVelocityMS(1.5, -2.5, 3.5)
    assert vel.as_array() == [1.5, -2.5, 3.5]

    with pytest.raises(sidereon.FrameValueError) as exc_info:
        sidereon.ItrfPositionM(float("nan"), 0.0, 0.0)
    assert exc_info.value.detail == {
        "kind": "invalid_input",
        "field": "x_m",
        "reason": "must be finite",
    }

    for bad_lon in (4.0, -4.0):
        with pytest.raises(sidereon.FrameValueError) as lon_err:
            sidereon.geodetic_to_itrf(sidereon.Wgs84Geodetic(0.0, bad_lon, 0.0))
        assert lon_err.value.detail == {
            "kind": "invalid_input",
            "field": "lon_rad",
            "reason": "must be in [-pi, pi]",
        }

    with pytest.raises(sidereon.FrameValueError) as overflow_err:
        sidereon.itrf_to_geodetic(sidereon.ItrfPositionM(1.5e308, 1.5e308, 0.0))
    assert overflow_err.value.detail == {
        "kind": "invalid_input",
        "field": "height_m",
        "reason": "must be finite",
    }


def test_integrity_primitives_match_engine_bits():
    fx = _fx()["integrity"]
    cov = np.array([[4.0, 1.2], [1.2, 2.5]], dtype=np.float64)
    ell = sidereon.error_ellipse_2x2_unit(cov)
    assert isinstance(ell, sidereon.ErrorEllipse2)
    exp = fx["unit_ellipse"]
    assert float(ell.confidence).hex() == hex_to_f64(exp["confidence"]).hex()
    assert (
        float(ell.chi_square_scale).hex() == hex_to_f64(exp["chi_square_scale"]).hex()
    )
    assert float(ell.semi_major).hex() == hex_to_f64(exp["semi_major"]).hex()
    assert float(ell.semi_minor).hex() == hex_to_f64(exp["semi_minor"]).hex()
    assert float(ell.orientation_rad).hex() == hex_to_f64(exp["orientation_rad"]).hex()

    gain_a = [0.25, -0.4, 0.7, 0.15]
    gain_b = [-0.1, 0.5, 0.2, -0.3]
    sigmas = [1.5, 2.0, 1.25, 3.0]
    assert (
        float(sidereon.metric_sigma(gain_a, sigmas)).hex()
        == hex_to_f64(fx["metric_sigma"]).hex()
    )
    assert (
        float(sidereon.metric_cross(gain_a, gain_b, sigmas)).hex()
        == hex_to_f64(fx["metric_cross"]).hex()
    )
    assert float(sidereon.erfc_inv(0.25)).hex() == hex_to_f64(fx["erfc_inv_0_25"]).hex()
    assert float(sidereon.normal_q(1.96)).hex() == hex_to_f64(fx["normal_q_1_96"]).hex()
    assert (
        float(sidereon.normal_q_inv(0.025)).hex()
        == hex_to_f64(fx["normal_q_inv_0_025"]).hex()
    )

    with pytest.raises(sidereon.IntegrityError) as exc_info:
        sidereon.error_ellipse_2x2_unit(
            np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        )
    assert exc_info.value.detail == {"kind": "not_positive_semidefinite"}


def test_has_mt1_codec_and_ssr_ingestion_match_engine_bits():
    fx = _fx()["has"]
    assert sidereon.HAS_ORBIT_RADIAL_INVALID == -4096
    assert sidereon.HAS_ORBIT_ALONG_CROSS_INVALID == -2048
    assert sidereon.HAS_CLOCK_INVALID == -4096
    assert sidereon.HAS_CLOCK_DO_NOT_USE == 4095
    assert sidereon.HAS_CODE_BIAS_INVALID == -1024
    assert sidereon.HAS_PHASE_BIAS_INVALID == -1024

    msg = sidereon.HasMt1Message(
        header=sidereon.HasMt1Header(
            toh_s=10,
            mask=True,
            orbit=True,
            clock_full_set=True,
            clock_subset=False,
            code_bias=True,
            phase_bias=True,
            reserved=0,
            mask_id=2,
            iod_set_id=5,
        ),
        mask=sidereon.HasMaskBlock(
            systems=[
                sidereon.HasGnssMask(
                    system=sidereon.GnssSystem.GPS,
                    satellites=[1],
                    signals=[0, 9],
                    cell_mask=None,
                    nav_message=0,
                )
            ],
            reserved=0,
        ),
        orbit=sidereon.HasOrbitBlock(
            validity_interval=5,
            records=[
                sidereon.HasOrbitCorrection(
                    sat="G01",
                    nav_message=0,
                    iode=7,
                    radial_m=1.25,
                    along_m=-2.0,
                    cross_m=3.0,
                )
            ],
        ),
        clock_full_set=sidereon.HasClockBlock(
            validity_interval=5,
            systems=[sidereon.HasClockSystem(sidereon.GnssSystem.GPS, 0)],
            records=[
                sidereon.HasClockCorrection(
                    sat="G01", nav_message=0, correction_m=-0.75, do_not_use=False
                )
            ],
        ),
        code_bias=sidereon.HasCodeBiasBlock(
            validity_interval=5,
            records=[
                sidereon.HasCodeBias("G01", 0, 0.24),
                sidereon.HasCodeBias("G01", 9, -0.46),
            ],
        ),
        phase_bias=sidereon.HasPhaseBiasBlock(
            validity_interval=5,
            records=[
                sidereon.HasPhaseBias("G01", 0, 1.25, 1),
                sidereon.HasPhaseBias("G01", 9, -2.5, 2),
            ],
        ),
    )

    encoded = msg.encode()
    assert list(encoded) == fx["encoded_bytes"]
    decoded, ctx = sidereon.HasMt1Message.decode_with_context(encoded)
    assert decoded.header == msg.header
    assert decoded.mask == msg.mask
    assert decoded.orbit == msg.orbit
    assert decoded.clock_full_set == msg.clock_full_set
    assert decoded.clock_subset == msg.clock_subset
    assert decoded.code_bias == msg.code_bias
    assert decoded.phase_bias == msg.phase_bias
    assert all(not bit for bit in decoded.padding_bits)
    assert ctx is not None
    assert ctx.mask_id == 2
    assert ctx.iod_set_id == 5
    assert sidereon.HasMt1Message.decode(encoded) == decoded

    reception = sidereon.GnssWeekTow(sidereon.TimeScale.GST, 2425, 3620.0)
    assert (
        float(sidereon.has_mt1_reference_j2000_s(reception, 10)).hex()
        == hex_to_f64(fx["reference_j2000_s"]).hex()
    )
    assert (
        float(sidereon.has_validity_interval_s(5)).hex()
        == hex_to_f64(fx["vi_5_s"]).hex()
    )
    assert sidereon.has_validity_interval_s(15) is None
    assert float(sidereon.dcm_multiplier(3)).hex() == hex_to_f64(fx["dcm_3"]).hex()

    conv = msg.phase_bias.records[0].conversion()
    assert conv.kind == "available"
    assert float(conv.bias_m).hex() == hex_to_f64(fx["phase_bias_0_m"]).hex()
    assert (
        float(conv.frequency_hz).hex() == hex_to_f64(fx["phase_bias_0_freq_hz"]).hex()
    )
    assert (
        float(msg.phase_bias.records[0].bias_m()).hex()
        == hex_to_f64(fx["phase_bias_0_m"]).hex()
    )

    store = sidereon.SsrCorrectionStore()
    report = store.ingest_has_mt1_with_report(msg, reception)
    assert len(report.code_records) == fx["report_code_count"]
    assert len(report.phase_records) == fx["report_phase_count"]
    assert report.has_refusals() == fx["report_has_refusals"]
    assert (
        float(store.orbit("G01").radial_m).hex()
        == hex_to_f64(fx["stored_orbit_radial_m"]).hex()
    )
    assert (
        float(store.clock("G01").c0_m).hex()
        == hex_to_f64(fx["stored_clock_c0_m"]).hex()
    )

    store2 = sidereon.SsrCorrectionStore()
    store2.ingest_has_mt1(msg, reception)
    assert store2.orbit("G01").radial_m == store.orbit("G01").radial_m


def test_orbit_determination_variants_match_engine_bits():
    fx = _fx()["orbit_determination"]
    sp3_path = (
        Path(CORE_FIXTURES) / "sp3" / "COD0OPSFIN_20250621030_03H_15M_ORB_G04_G18.SP3"
    )
    sp3 = sidereon.load_sp3(sp3_path.read_bytes())

    multi = sidereon.fit_sp3_precise_orbits(sp3, ["G04", "G18"])
    fits_by_sat = {fit.satellite: fit for fit in multi.fits}
    assert (
        float(fits_by_sat["G04"].fit_rms_3d_m).hex()
        == hex_to_f64(fx["multi_g04_rms_3d_m"]).hex()
    )
    assert (
        float(fits_by_sat["G18"].fit_rms_3d_m).hex()
        == hex_to_f64(fx["multi_g18_rms_3d_m"]).hex()
    )

    multi_val_report, _ = sidereon.fit_sp3_precise_orbits_with_validity(
        sp3, ["G04", "G18"], None, sidereon.ValidityMode.PERMISSIVE
    )
    assert multi_val_report.fit_count == fx["multi_val_fit_count"]
    multi_val_g04 = {fit.satellite: fit for fit in multi_val_report.fits}["G04"]
    assert _bits_list(multi_val_g04.initial_state.position_km) == _hex_bits_list(
        fx["multi_val_g04_pos_km"]
    )

    seeded = sidereon.fit_sp3_precise_orbit_with_initial_state(
        sp3, "G04", fits_by_sat["G04"].initial_state
    )
    assert (
        float(seeded.fits[0].fit_rms_3d_m).hex()
        == hex_to_f64(fx["seeded_g04_rms_3d_m"]).hex()
    )

    ecef_report, _ = sidereon.fit_sp3_ecef_precise_orbit_with_validity(
        sp3, "G04", None, sidereon.ValidityMode.PERMISSIVE
    )
    assert _bits_list(ecef_report.fits[0].initial_state.position_km) == _hex_bits_list(
        fx["ecef_g04_pos_km"]
    )

    samples = sp3.precise_ephemeris_samples()
    sample_report, _ = sidereon.fit_precise_ephemeris_sample_orbit_with_validity(
        samples, "G04", None, sidereon.ValidityMode.PERMISSIVE
    )
    assert _bits_list(
        sample_report.fits[0].initial_state.position_km
    ) == _hex_bits_list(fx["sample_g04_pos_km"])

    g04_samples = [s for s in samples if s.satellite == "G04"]
    iers = sidereon.Iers2010EarthOrientationProvider(
        [
            sidereon.Iers2010EopSample(60736, 0.05, 0.35, 0.02, 0.0005, 0.0, 0.0),
            sidereon.Iers2010EopSample(60738, 0.052, 0.352, 0.019, 0.0005, 0.0, 0.0),
        ]
    )
    epochs = [float(t) for t in sp3.epochs_j2000_seconds]
    oriented = []
    for index, s in enumerate(g04_samples):
        if index + 1 < len(g04_samples):
            nxt = g04_samples[index + 1]
            dt = epochs[index + 1] - epochs[index]
            vel = [
                (float(nxt.position_ecef_m[i]) - float(s.position_ecef_m[i])) / dt
                for i in range(3)
            ]
        else:
            prv = g04_samples[index - 1]
            dt = epochs[index] - epochs[index - 1]
            vel = [
                (float(s.position_ecef_m[i]) - float(prv.position_ecef_m[i])) / dt
                for i in range(3)
            ]
        state_sample = sidereon.PreciseEphemerisStateSample.from_instant(
            s.satellite,
            s.epoch,
            [float(x) for x in s.position_ecef_m],
            vel,
            s.clock_s,
            None,
        )
        orientation = iers.orientation_at_tdb_seconds(epochs[index] + 51.184)
        oriented.append(
            sidereon.OrientedPreciseEphemerisStateSample(state_sample, orientation)
        )

    state_report = sidereon.fit_precise_ephemeris_state_sample_orbit(oriented, "G04")
    assert _bits_list(state_report.fits[0].initial_state.position_km) == _hex_bits_list(
        fx["state_g04_pos_km"]
    )
    assert (
        float(state_report.fits[0].fit_rms_3d_m).hex()
        == hex_to_f64(fx["state_g04_rms_3d_m"]).hex()
    )
    assert sidereon.Ut1ProviderRole.ORIENTATION.label == "orientation"
    assert sidereon.Ut1ProviderRole.PROPAGATION.label == "propagation"
