"""Bit-exact tests for the public APIs added in Sidereon 4.5.0."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, FIXTURES, core_goldens, hex_to_f64

SP3_GPS_PATH = Path(FIXTURES) / "sp3" / "IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3"
NAV_PATH = Path(FIXTURES) / "nav" / "ESBC00DNK_R_20201770000_01D_MN.rnx"

GLO_SP3_TEXT = (
    "#cP2020  6 25  0  0  0.00000000       1 ORBIT IGS14 FIT  TST\n"
    "## 2111 432000.00000000   900.00000000 59025 0.0000000000000\n"
    "+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n"
    "++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n"
    "%c G  cc GLO ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n"
    "%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n"
    "%f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n"
    "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n"
    "%i    0    0    0    0      0      0      0      0         0\n"
    "%i    0    0    0    0      0      0      0      0         0\n"
    "/* GLO TIME SCALE TEST\n"
    "*  2020  6 25  0  0  0.00000000\n"
    "PG01  15000.000000 -20000.000000   5000.000000    100.000000\n"
    "EOF\n"
)

PRE_1960_OBS_TEXT = (
    "     3.04           OBSERVATION DATA    G                   "
    "RINEX VERSION / TYPE\n"
    "  3582104.0000   532587.0000  5232754.0000                  "
    "APPROX POSITION XYZ\n"
    "G    1 C1C                                                  "
    "SYS / # / OBS TYPES\n"
    "  1959    12    31    23    59   59.0000000     UTC         "
    "TIME OF FIRST OBS\n"
    "                                                            "
    "END OF HEADER\n"
    "> 1959 12 31 23 59 59.0000000  0  1\n"
    "G01  22000000.000\n"
)


def _fx():
    return core_goldens()["reference_models"]["api_450"]


def _bits_list(values) -> list[str]:
    return [float(v).hex() for v in values]


def _hex_bits_list(hex_values) -> list[str]:
    return [hex_to_f64(h).hex() for h in hex_values]


def _scale_abbrev(scale: sidereon.TimeScale | None) -> str | None:
    return None if scale is None else scale.abbrev


def test_query_time_scale_and_rinex_spp_receive_time_scale():
    fx = _fx()
    sp3_gps = sidereon.load_sp3(SP3_GPS_PATH.read_bytes())
    interp_gps = sidereon.PreciseEphemerisInterpolant.from_sp3(sp3_gps)
    artifact_gps = sidereon.PreciseInterpolantArtifact.from_bytes(
        sp3_gps.precise_interpolant_artifact_bytes()
    )
    selection = sidereon.select_sp3([sp3_gps], float(sp3_gps.epochs_j2000_seconds[0]))
    sp3_glo = sidereon.load_sp3(GLO_SP3_TEXT.encode("ascii"))
    nav = sidereon.load_rinex_nav(NAV_PATH.read_bytes())
    sbas = sidereon.SbasCorrectedEphemeris(nav, sidereon.SbasCorrectionStore(), "S35")
    ssr = sidereon.SsrCorrectedEphemeris(
        nav,
        sidereon.SsrCorrectionStore(),
        fallback=sidereon.SsrFallbackPolicy(
            sidereon.MissingCorrectionAction.FALL_BACK_TO_BROADCAST
        ),
    )

    qts = fx["query_time_scale"]
    assert _scale_abbrev(sp3_gps.query_time_scale()) == qts["sp3_gps"]
    assert _scale_abbrev(interp_gps.query_time_scale()) == qts["interpolant_gps"]
    assert _scale_abbrev(artifact_gps.query_time_scale()) == qts["mmap_gps"]
    assert _scale_abbrev(selection.query_time_scale()) == qts["sp3_selection_gps"]
    assert _scale_abbrev(sp3_glo.query_time_scale()) == qts["sp3_glo"]
    assert _scale_abbrev(nav.query_time_scale()) == qts["broadcast"]
    assert _scale_abbrev(sbas.query_time_scale()) == qts["sbas"]
    assert _scale_abbrev(ssr.query_time_scale()) == qts["ssr"]

    rts = fx["rinex_spp_receive_time_scale"]
    assert _scale_abbrev(sp3_gps.rinex_spp_receive_time_scale()) == rts["sp3_gps"]
    assert _scale_abbrev(sp3_glo.rinex_spp_receive_time_scale()) == rts["sp3_glo"]
    assert _scale_abbrev(nav.rinex_spp_receive_time_scale()) == rts["broadcast"]
    assert (
        _scale_abbrev(sidereon.rinex_spp_receive_time_scale(sp3_glo))
        == rts["rinex_source_glo"]
    )
    assert (
        _scale_abbrev(
            sidereon.rinex_spp_receive_time_scale(sp3_glo, broadcast_context=nav)
        )
        == rts["rinex_source_glo_ctx"]
    )
    assert _scale_abbrev(sidereon.rinex_spp_receive_time_scale(nav)) == rts["broadcast"]


def test_rinex_spp_undefined_receive_time_error_detail():
    fx = _fx()["undefined_receive_time"]
    obs = sidereon.parse_rinex_obs(PRE_1960_OBS_TEXT)
    nav = sidereon.load_rinex_nav(NAV_PATH.read_bytes())

    with pytest.raises(ValueError) as caught:
        sidereon.spp_inputs_from_rinex_obs(nav, obs)

    assert str(caught.value) == fx["message"]
    assert caught.value.detail == {
        "family": "RinexSppError",
        "kind": "undefined_receive_time",
        "message": fx["message"],
        "epoch_index": fx["epoch_index"],
        "observation_scale": fx["observation_scale"],
        "target_scale": fx["target_scale"],
    }


def test_gnss_attitude_batch_and_provider_apis():
    fx = _fx()["gnss_attitude_batch"]
    gravity = sidereon.ZonalHarmonics.earth()
    orbit = sidereon.EcksteinHechlerPropagator.from_mean_elements(
        0.0,
        sidereon.CircularElements(26560.0, 0.0, 0.0, 0.409, 0.0, 4.9),
        gravity,
    )
    traj = sidereon.OrbitAttitudeTrajectory.from_eckstein_hechler(orbit)
    law = sidereon.GnssAttitudeLaw.for_block(sidereon.GnssBlock.GPS_IIR)
    epochs = fx["epochs_s"]

    batch = sidereon.gnss_attitude_batch(law, traj, epochs)
    assert len(batch) == len(epochs)
    for got, exp in zip(batch, fx["geometric"], strict=True):
        assert got.yaw_rad.hex() == hex_to_f64(exp["yaw_rad"]).hex()
        assert got.nominal_yaw_rad.hex() == hex_to_f64(exp["nominal_yaw_rad"]).hex()
        assert got.beta_rad.hex() == hex_to_f64(exp["beta_rad"]).hex()
        assert _bits_list(got.body_x) == _hex_bits_list(exp["body_x"])
        assert _bits_list(got.body_y) == _hex_bits_list(exp["body_y"])
        assert _bits_list(got.body_z) == _hex_bits_list(exp["body_z"])

    # Strided numpy array input produces bit-identical results.
    strided = np.asarray(epochs, dtype=np.float64)[::-1][::-1]
    provider = sidereon.GnssAttitudeProvider(law)
    assert provider.law == law
    assert provider.attitude_batch(traj, strided) == batch
    provider.clear_cache()
    assert [provider.attitude(traj, t) for t in epochs] == batch

    eval_geo = sidereon.gnss_attitude_batch_with_turn_timing(
        law, traj, epochs, sidereon.TurnTiming.GEOMETRIC
    )
    assert provider.evaluation_batch(traj, epochs) == eval_geo
    assert [provider.evaluation(traj, t) for t in epochs] == eval_geo
    for got, exp in zip(eval_geo, fx["eval_geometric"], strict=True):
        assert got.yaw_rad.hex() == hex_to_f64(exp["yaw_rad"]).hex()
        assert _bits_list(got.body_x) == _hex_bits_list(exp["body_x"])

    eval_orekit_single = sidereon.gnss_attitude_batch_with_turn_timing(
        law, traj, epochs, sidereon.TurnTiming.OREKIT_SINGLE_EPOCH
    )
    for got, exp in zip(eval_orekit_single, fx["eval_orekit_single"], strict=True):
        assert got.yaw_rad.hex() == hex_to_f64(exp["yaw_rad"]).hex()
        assert _bits_list(got.body_x) == _hex_bits_list(exp["body_x"])

    orekit_provider = sidereon.OrekitGnssAttitudeProvider(law)
    orekit_batch = orekit_provider.attitude_batch(traj, epochs)
    for got, exp in zip(orekit_batch, fx["orekit_provider_batch"], strict=True):
        assert got.yaw_rad.hex() == hex_to_f64(exp["yaw_rad"]).hex()
        assert _bits_list(got.body_x) == _hex_bits_list(exp["body_x"])
        assert _bits_list(got.body_y) == _hex_bits_list(exp["body_y"])
        assert _bits_list(got.body_z) == _hex_bits_list(exp["body_z"])


def test_orbit_fit_estimator_and_trust_region_options():
    fx = _fx()["orbit_fit_estimator"]
    sp3 = sidereon.load_sp3(SP3_GPS_PATH.read_bytes())

    assert sidereon.OrbitFitEstimator.default() == sidereon.OrbitFitEstimator.AUTO
    assert (
        sidereon.TrustRegionSolve.default()
        == sidereon.TrustRegionSolve.OWNED_GAUSSIAN_FIRST_TIE
    )
    assert (
        len(
            {
                sidereon.OrbitFitEstimator.AUTO,
                sidereon.OrbitFitEstimator.NORMALIZED_QR,
                sidereon.OrbitFitEstimator.TRUST_REGION,
            }
        )
        == 3
    )

    default_opts = sidereon.OrbitFitOptions()
    assert default_opts.estimator == sidereon.OrbitFitEstimator.AUTO
    assert (
        default_opts.linear_solve == sidereon.TrustRegionSolve.OWNED_GAUSSIAN_FIRST_TIE
    )

    qr_opts = sidereon.OrbitFitOptions(
        estimator=sidereon.OrbitFitEstimator.NORMALIZED_QR
    )
    assert qr_opts.estimator == sidereon.OrbitFitEstimator.NORMALIZED_QR

    tr_owned = sidereon.OrbitFitOptions.trust_region(
        sidereon.TrustRegionSolve.OWNED_GAUSSIAN_FIRST_TIE
    )
    assert tr_owned.estimator == sidereon.OrbitFitEstimator.TRUST_REGION
    assert tr_owned.linear_solve == sidereon.TrustRegionSolve.OWNED_GAUSSIAN_FIRST_TIE

    tr_lu = sidereon.OrbitFitOptions.trust_region(sidereon.TrustRegionSolve.NALGEBRA_LU)
    assert tr_lu.estimator == sidereon.OrbitFitEstimator.TRUST_REGION
    assert tr_lu.linear_solve == sidereon.TrustRegionSolve.NALGEBRA_LU

    for options, expected in (
        (qr_opts, fx["normalized_qr"]),
        (tr_owned, fx["trust_region_owned"]),
        (tr_lu, fx["trust_region_nalgebra_lu"]),
    ):
        report = sidereon.fit_sp3_ecef_precise_orbit(sp3, "G01", options)
        fit = report.fits[0]
        assert _bits_list(fit.initial_state.position_km) == _hex_bits_list(
            expected["position_km"]
        )
        assert _bits_list(fit.initial_state.velocity_km_s) == _hex_bits_list(
            expected["velocity_km_s"]
        )
        assert fit.fit_rms_3d_m.hex() == hex_to_f64(expected["fit_rms_3d_m"]).hex()
        assert fit.seed_rms_3d_m.hex() == hex_to_f64(expected["seed_rms_3d_m"]).hex()
        assert fit.iterations == expected["iterations"]


def test_split_epoch_velocity_queries():
    fx = _fx()["velocity_epoch_query"]

    sp3_path = os.path.join(
        CORE_FIXTURES, "sp3", "GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    )
    with open(sp3_path, "rb") as handle:
        sp3 = sidereon.load_sp3(handle.read())
    samples = sidereon.PreciseEphemerisSamples.from_samples(
        sp3.precise_ephemeris_samples()
    )
    interp = sidereon.PreciseEphemerisInterpolant.from_sp3(sp3)
    artifact = sidereon.PreciseInterpolantArtifact.from_bytes(
        sp3.precise_interpolant_artifact_bytes()
    )
    query = sidereon.ExactEpochQuery.from_binary_j2000_seconds(
        hex_to_f64(fx["sp3_epoch_s"])
    )
    sel_s = hex_to_f64(fx["sp3_sel_s"])
    assert _bits_list(
        sp3.velocity_selected_at_epoch_query("G01", query, sel_s)
    ) == _hex_bits_list(fx["sp3"])
    assert _bits_list(
        samples.velocity_selected_at_epoch_query("G01", query, sel_s)
    ) == _hex_bits_list(fx["samples"])
    assert _bits_list(
        interp.velocity_selected_at_epoch_query("G01", query, sel_s)
    ) == _hex_bits_list(fx["interpolant"])
    assert _bits_list(
        artifact.velocity_selected_at_epoch_query("G01", query, sel_s)
    ) == _hex_bits_list(fx["mmap"])

    nav = sidereon.load_rinex_nav(NAV_PATH.read_bytes())
    sbas = sidereon.SbasCorrectedEphemeris(nav, sidereon.SbasCorrectionStore(), "S35")
    ssr = sidereon.SsrCorrectedEphemeris(
        nav,
        sidereon.SsrCorrectionStore(),
        fallback=sidereon.SsrFallbackPolicy(
            sidereon.MissingCorrectionAction.FALL_BACK_TO_BROADCAST
        ),
    )
    tx_s = hex_to_f64(fx["nav_tx_s"])
    sel_s = hex_to_f64(fx["nav_sel_s"])
    tx_query = sidereon.ExactEpochQuery.from_binary_j2000_seconds(tx_s)
    sel_query = sidereon.ExactEpochQuery.from_binary_j2000_seconds(sel_s)

    assert _bits_list(
        nav.velocity_selected_at_epoch_query(
            satellite="G01", epoch=tx_query, selection_j2000_s=sel_s
        )
    ) == _hex_bits_list(fx["broadcast"])
    assert _bits_list(
        nav.record_velocity_at_epoch_query(
            satellite="G01", iode=None, epoch=tx_query, selection_epoch=sel_query
        )
    ) == _hex_bits_list(fx["broadcast_record_none"])
    assert _bits_list(
        nav.record_velocity_at_epoch_query(
            satellite="G01",
            iode=fx["nav_iode"],
            epoch=tx_query,
            selection_epoch=sel_query,
        )
    ) == _hex_bits_list(fx["broadcast_record_iode"])
    assert _bits_list(
        sbas.velocity_selected_at_epoch_query(
            satellite_id="G01", epoch=tx_query, selection_j2000_s=sel_s
        )
    ) == _hex_bits_list(fx["sbas"])
    assert _bits_list(
        ssr.velocity_selected_at_epoch_query(
            satellite_id="G01", epoch=tx_query, selection_j2000_s=sel_s
        )
    ) == _hex_bits_list(fx["ssr"])
