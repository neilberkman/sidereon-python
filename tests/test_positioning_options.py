"""Tests for SPP validation/ionosphere options, geometry quality classification,
PPP auto-init ephemeris sources, RTK receiver antenna calibration, and static
wide-lane RTK arcs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _fx():
    return core_goldens()["api_460"]["positioning_options"]


def test_geometry_quality_thresholds_and_classifier():
    fx = _fx()["geometry_quality"]
    default_t = sidereon.GeometryQualityThresholds()
    assert default_t.cond_cutoff == 1.0e8
    assert default_t.gdop_cutoff == 10.0

    custom_t = sidereon.GeometryQualityThresholds(cond_cutoff=100.0, gdop_cutoff=5.0)
    assert custom_t.cond_cutoff == 100.0
    assert custom_t.gdop_cutoff == 5.0

    inputs = [
        (3, 4, 2, 10.0, 2.0, False, None),
        (4, 4, 0, 10.0, 2.0, False, None),
        (4, 4, 0, 10.0, 2.0, True, None),
        (4, 4, 2, 150.0, 2.0, False, custom_t),
        (4, 4, 2, 50.0, 6.0, False, custom_t),
        (4, 4, 2, 50.0, 3.0, False, custom_t),
    ]
    tier_map = {
        "RankDeficient": sidereon.ObservabilityTier.RANK_DEFICIENT,
        "ZeroRedundancy": sidereon.ObservabilityTier.ZERO_REDUNDANCY,
        "Weak": sidereon.ObservabilityTier.WEAK,
        "Nominal": sidereon.ObservabilityTier.NOMINAL,
    }

    for args, expected in zip(inputs, fx, strict=True):
        q1 = sidereon.classify_geometry_quality(*args)
        q2 = sidereon.GeometryQuality.classify(*args)
        assert q1.tier == tier_map[expected["tier"]]
        assert q2.tier == q1.tier
        assert q1.raim_checkable == expected["raim_checkable"]
        assert q1.covariance_validated == expected["covariance_validated"]
        assert q1.rank == expected["rank"]
        assert q1.redundancy == expected["redundancy"]

    nan_q = sidereon.classify_geometry_quality(4, 4, 2, math.nan, 2.0)
    assert nan_q.tier == sidereon.ObservabilityTier.WEAK


def test_broadcast_fde_spp_config_iono_and_solution_validation_options():
    val = sidereon.SolutionValidationOptions()
    assert val.max_gdop is None
    assert val.max_pdop is None
    assert val.min_plausible_radius_m == 6_344_752.0
    assert val.max_plausible_radius_m == 8_378_137.0
    assert val.max_converged_residual_rms_m == 1.0e4

    custom_val = sidereon.SolutionValidationOptions(
        max_gdop=30.0,
        max_pdop=12.0,
        min_plausible_radius_m=6_000_000.0,
        max_plausible_radius_m=7_000_000.0,
        max_converged_residual_rms_m=50.0,
    )
    assert custom_val.min_plausible_radius_m == 6_000_000.0
    assert custom_val.max_plausible_radius_m == 7_000_000.0
    assert custom_val.max_converged_residual_rms_m == 50.0

    # Wire beidou_klobuchar and sbas_iono on SppConfig.
    bds_klob = sidereon.SppKlobucharCoeffs(
        alpha=[1.0e-8, 2.0e-8, -5.0e-8, 0.0],
        beta=[9.0e4, 0.0, -1.0e5, 0.0],
    )
    sbas_fixture = json.loads(
        (Path(CORE_FIXTURES) / "rtk" / "rtklib_sbas_corrections.json").read_text(
            "utf-8"
        )
    )
    scenario = sbas_fixture["scenarios"][0]
    sbas_store = sidereon.SbasCorrectionStore()
    geo_id = sidereon.sbas_prn_to_satellite_id(scenario["geo_prn"])
    for msg in scenario["messages"]:
        block = sidereon.decode_sbas_block(
            bytes.fromhex(msg["body"]), sidereon.SbasWireForm.BODY226
        )
        sbas_store.ingest(block, geo_id, msg["week"], float(msg["tow"]))
    sbas_grid = sbas_store.iono_grid(geo_id)
    assert sbas_grid is not None

    nav_path = Path(CORE_FIXTURES) / "nav" / "ESBC00DNK_R_20201770000_01D_MN.rnx"
    sp3_path = Path(CORE_FIXTURES) / "sp3" / "COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
    obs_path = (
        Path(CORE_FIXTURES) / "obs" / "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"
    )
    nav = sidereon.load_rinex_nav(str(nav_path))
    sp3 = sidereon.load_sp3(sp3_path.read_bytes())
    rnx_obs = sidereon.load_rinex_obs(str(obs_path))
    epoch0 = rnx_obs.epochs[0]
    t = epoch0.epoch
    a = (14 - t.month) // 12
    y = t.year + 4800 - a
    m = t.month + 12 * a - 3
    jdn = t.day + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    sod = t.hour * 3600.0 + t.minute * 60.0 + t.second
    t_rx = (jdn - 0.5 - 2451545.0) * 86400.0 + sod
    flt = sidereon.ObservationFilter([(sidereon.GnssSystem.GPS, ["C1C"])])
    series = rnx_obs.observation_values(0, flt)
    obs = [
        sidereon.SppObservation(sat, float(val))
        for sat, code, val in zip(series.satellites, series.codes, series.values)
        if sat.startswith("G") and code == "C1C" and np.isfinite(val)
    ]
    approx = rnx_obs.header.approx_position_m
    base_kwargs = dict(
        observations=obs,
        t_rx_j2000_s=t_rx,
        t_rx_second_of_day_s=sod,
        day_of_year=177.0 + sod / 86400.0,
        initial_guess=[float(approx[0]), float(approx[1]), float(approx[2]), 0.0],
    )
    cfg_plain = sidereon.SppConfig(
        **base_kwargs,
        corrections=sidereon.SppCorrections(ionosphere=False, troposphere=True),
    )
    cfg_bds = sidereon.SppConfig(
        **base_kwargs,
        corrections=sidereon.SppCorrections(ionosphere=True, troposphere=True),
        beidou_klobuchar=bds_klob,
    )
    cfg_sbas = sidereon.SppConfig(
        **base_kwargs,
        corrections=sidereon.SppCorrections(ionosphere=True, troposphere=True),
        sbas_iono=sbas_grid,
    )
    # Nothing reads the coefficients of another model beside a grid in use.
    for name, coefficients in (
        ("klobuchar", bds_klob),
        ("beidou_klobuchar", bds_klob),
        ("galileo_nequick", sidereon.GalileoNequickCoeffs(100.0, 0.1, 0.01)),
    ):
        beside = {**base_kwargs, "sbas_iono": sbas_grid, name: coefficients}
        with pytest.raises(ValueError, match=f"^{name} is not used: sbas_iono"):
            sidereon.SppConfig(
                **beside, corrections=sidereon.SppCorrections(ionosphere=True)
            )
        kept = sidereon.SppConfig(
            **beside, corrections=sidereon.SppCorrections(ionosphere=False)
        )
        assert kept.sbas_iono is not None
    assert cfg_bds.beidou_klobuchar is not None
    assert cfg_bds.beidou_klobuchar.alpha == bds_klob.alpha
    assert cfg_sbas.sbas_iono is not None
    assert cfg_sbas.sbas_iono.iodi == sbas_grid.iodi

    ok_plain = sidereon.fde_broadcast(nav, cfg_plain, validation=val)
    assert np.all(np.isfinite(ok_plain.position))
    ok_bds = sidereon.fde_broadcast(nav, cfg_bds, validation=val)
    assert np.all(np.isfinite(ok_bds.position))
    # Confirm sbas_iono reaches the solver: the MSAS grid covers Japan, not Denmark,
    # so enabling it drops all satellites rather than falling back to Klobuchar.
    with pytest.raises(sidereon.SolveError, match="usable satellites"):
        sidereon.fde_broadcast(nav, cfg_sbas, validation=val)

    # Tight plausible-radius and residual-RMS gates reject the surface fix on
    # both SP3 and broadcast FDE entry points.
    impossible_radius = sidereon.SolutionValidationOptions(
        min_plausible_radius_m=7_500_000.0,
        max_plausible_radius_m=8_000_000.0,
    )
    with pytest.raises(sidereon.SolveError, match="radius"):
        sidereon.qc_fde(sp3, cfg_plain, validation=impossible_radius)
    with pytest.raises(sidereon.SolveError, match="radius"):
        sidereon.fde_broadcast(
            nav,
            cfg_plain,
            min_plausible_radius_m=7_500_000.0,
            max_plausible_radius_m=8_000_000.0,
        )
    with pytest.raises(sidereon.SolveError, match="residual"):
        sidereon.qc_fde_broadcast(nav, cfg_plain, max_converged_residual_rms_m=1.0e-6)
    with pytest.raises(sidereon.SolveError, match="radius"):
        sidereon.solve_spp_robust_fde(
            sp3,
            cfg_plain,
            sidereon.SppRobustConfig(),
            min_plausible_radius_m=7_500_000.0,
            max_plausible_radius_m=8_000_000.0,
        )
    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(sidereon.SolveError, match="radius"),
    ):
        sidereon.spp_robust_fde_driver(
            sp3,
            cfg_plain,
            sidereon.SppRobustConfig(),
            validation=impossible_radius,
        )


def test_ppp_auto_init_accepts_all_six_ephemeris_sources():
    fx = json.loads((FIXTURES_DIR / "ppp_esbc.json").read_text("utf-8"))
    sp3 = sidereon.load_sp3((Path(CORE_FIXTURES) / "sp3" / fx["sp3_file"]).read_bytes())
    interp = sidereon.PreciseEphemerisInterpolant.from_sp3(sp3)
    artifact = sidereon.PreciseInterpolantArtifact.from_bytes(
        sp3.precise_interpolant_artifact_bytes()
    )

    epochs = [
        sidereon.PppEpoch(
            sidereon.PppCivilDateTime(
                epoch["civil"]["year"],
                epoch["civil"]["month"],
                epoch["civil"]["day"],
                epoch["civil"]["hour"],
                epoch["civil"]["minute"],
                epoch["civil"]["second"],
            ),
            epoch["jd_whole"],
            epoch["jd_fraction"],
            epoch["t_rx_j2000_s"],
            [
                sidereon.PppObservation(
                    satellite_id=o["satellite_id"],
                    ambiguity_id=o["ambiguity_id"],
                    code_m=o["code_m"],
                    phase_m=o["phase_m"],
                    freq1_hz=o["freq1_hz"],
                    freq2_hz=o["freq2_hz"],
                )
                for o in epoch["observations"]
            ],
        )
        for epoch in fx["epochs"]
    ]
    cfg_raw = fx["config"]
    float_cfg = sidereon.PppFloatConfig(
        weights=sidereon.PppMeasurementWeights(
            code_weight=cfg_raw["weights"]["code"],
            phase_weight=cfg_raw["weights"]["phase"],
            elevation_weighting=cfg_raw["weights"]["elevation_weighting"],
        ),
        tropo=sidereon.PppTroposphereOptions(
            enabled=cfg_raw["tropo"]["enabled"],
            estimate_ztd=cfg_raw["tropo"]["estimate_ztd"],
            estimate_tropo_gradients=cfg_raw["tropo"].get(
                "estimate_tropo_gradients", False
            ),
            pressure_hpa=cfg_raw["tropo"]["pressure_hpa"],
            temperature_k=cfg_raw["tropo"]["temperature_k"],
            relative_humidity=cfg_raw["tropo"]["relative_humidity"],
        ),
        options=sidereon.PppFloatOptions(
            max_iterations=cfg_raw["opts"]["max_iterations"],
            position_tolerance_m=cfg_raw["opts"]["position_tolerance_m"],
            clock_tolerance_m=cfg_raw["opts"]["clock_tolerance_m"],
            ambiguity_tolerance_m=cfg_raw["opts"]["ambiguity_tolerance_m"],
            ztd_tolerance_m=cfg_raw["opts"]["ztd_tolerance_m"],
        ),
        residual_screen=cfg_raw["residual_screen"],
        elevation_cutoff_deg=cfg_raw.get("elevation_cutoff_deg"),
        estimate_residual_ionosphere=cfg_raw.get("estimate_residual_ionosphere", False),
    )
    fcfg_raw = fx["fixed_config"]
    amb_raw = fcfg_raw["ambiguity"]
    fixed_cfg = sidereon.PppFixedConfig(
        ambiguity=sidereon.PppFixedAmbiguityOptions(
            wavelengths_m=amb_raw["wavelengths_m"],
            offsets_m=amb_raw["offsets_m"],
            ratio_threshold=amb_raw["ratio_threshold"],
        ),
        weights=sidereon.PppMeasurementWeights(
            code_weight=fcfg_raw["weights"]["code"],
            phase_weight=fcfg_raw["weights"]["phase"],
            elevation_weighting=fcfg_raw["weights"]["elevation_weighting"],
        ),
        tropo=sidereon.PppTroposphereOptions(
            enabled=fcfg_raw["tropo"]["enabled"],
            estimate_ztd=fcfg_raw["tropo"]["estimate_ztd"],
            estimate_tropo_gradients=fcfg_raw["tropo"].get(
                "estimate_tropo_gradients", False
            ),
            pressure_hpa=fcfg_raw["tropo"]["pressure_hpa"],
            temperature_k=fcfg_raw["tropo"]["temperature_k"],
            relative_humidity=fcfg_raw["tropo"]["relative_humidity"],
        ),
        options=sidereon.PppFloatOptions(
            max_iterations=fcfg_raw["opts"]["max_iterations"],
            position_tolerance_m=fcfg_raw["opts"]["position_tolerance_m"],
            clock_tolerance_m=fcfg_raw["opts"]["clock_tolerance_m"],
            ambiguity_tolerance_m=fcfg_raw["opts"]["ambiguity_tolerance_m"],
            ztd_tolerance_m=fcfg_raw["opts"]["ztd_tolerance_m"],
        ),
        elevation_cutoff_deg=fcfg_raw.get("elevation_cutoff_deg"),
        estimate_residual_ionosphere=fcfg_raw.get(
            "estimate_residual_ionosphere", False
        ),
    )

    ref_float = sidereon.solve_ppp_auto_init_float(sp3, epochs, float_cfg)
    ref_fixed = sidereon.solve_ppp_auto_init_fixed(sp3, epochs, float_cfg, fixed_cfg)
    strat = sidereon.PppAutoInitStrategy.default()
    ref_float_s = sidereon.solve_ppp_auto_init_float_with_strategy(
        sp3, epochs, float_cfg, strat
    )
    ref_fixed_s = sidereon.solve_ppp_auto_init_fixed_with_strategy(
        sp3, epochs, float_cfg, fixed_cfg, strat
    )

    for alt in (interp, artifact):
        got_float = sidereon.solve_ppp_auto_init_float(alt, epochs, float_cfg)
        assert [float(v).hex() for v in got_float.position_m] == [
            float(v).hex() for v in ref_float.position_m
        ]
        got_fixed = sidereon.solve_ppp_auto_init_fixed(
            alt, epochs, float_cfg, fixed_cfg
        )
        assert [float(v).hex() for v in got_fixed.position_m] == [
            float(v).hex() for v in ref_fixed.position_m
        ]
        got_float_s = sidereon.solve_ppp_auto_init_float_with_strategy(
            alt, epochs, float_cfg, strat
        )
        assert [float(v).hex() for v in got_float_s.position_m] == [
            float(v).hex() for v in ref_float_s.position_m
        ]
        got_fixed_s = sidereon.solve_ppp_auto_init_fixed_with_strategy(
            alt, epochs, float_cfg, fixed_cfg, strat
        )
        assert [float(v).hex() for v in got_fixed_s.position_m] == [
            float(v).hex() for v in ref_fixed_s.position_m
        ]

    # Broadcast, SBAS-corrected, and SSR-corrected sources are all dispatched cleanly
    # (passing empty epochs yields typed SolveError("empty_epochs"), not TypeError).
    nav_path = Path(CORE_FIXTURES) / "nav" / "ESBC00DNK_R_20201770000_01D_MN.rnx"
    nav = sidereon.load_rinex_nav(nav_path.read_bytes())
    sbas = sidereon.SbasCorrectedEphemeris(nav, sidereon.SbasCorrectionStore(), "S35")
    ssr = sidereon.SsrCorrectedEphemeris(
        nav,
        sidereon.SsrCorrectionStore(),
        fallback=sidereon.SsrFallbackPolicy(
            sidereon.MissingCorrectionAction.FALL_BACK_TO_BROADCAST
        ),
    )
    for src in (nav, sbas, ssr):
        with pytest.raises(sidereon.SolveError) as err_f:
            sidereon.solve_ppp_auto_init_float(src, [], float_cfg)
        assert err_f.value.detail["kind"] == "empty_epochs"
        with pytest.raises(sidereon.SolveError) as err_x:
            sidereon.solve_ppp_auto_init_fixed(src, [], float_cfg, fixed_cfg)
        assert err_x.value.detail["kind"] == "empty_epochs"

    with pytest.raises(TypeError):
        sidereon.solve_ppp_auto_init_float("not_a_source", [], float_cfg)  # type: ignore[arg-type]


def test_rtk_arc_sequential_and_static_receiver_antenna_corrections():
    fx_ant = _fx()["rtk_wtzr_antenna"]
    wtzr = json.loads((FIXTURES_DIR / "rtk_wtzr.json").read_text("utf-8"))

    base_cal = sidereon.ReceiverAntennaCalibration(
        [0.002, -0.001, 0.050],
        noazi_pcv_m=[(0.0, 0.0), (45.0, 0.003), (90.0, 0.008)],
    )
    rover_cal = sidereon.ReceiverAntennaCalibration(
        [-0.003, 0.004, 0.120],
        noazi_pcv_m=[(0.0, 0.0), (45.0, 0.005), (90.0, 0.012)],
    )
    assert np.allclose(base_cal.pco_neu_m, [0.002, -0.001, 0.050])
    assert base_cal.noazi_pcv_m == [(0.0, 0.0), (45.0, 0.003), (90.0, 0.008)]
    assert base_cal.azi_pcv_m == []

    ant_corr = sidereon.ReceiverAntennaCorrections(base_cal, rover_cal)
    assert ant_corr.base == base_cal
    assert ant_corr.rover == rover_cal

    raw_epochs = []
    for ep in wtzr["epochs"]:
        rows = ep["references"] + ep["nonref"]
        base_obs = [
            sidereon.RtkArcObservation(
                r["sat"], r["sd_ambiguity_id"], r["base_code_m"], r["base_phase_m"]
            )
            for r in rows
        ]
        rover_obs = [
            sidereon.RtkArcObservation(
                r["sat"], r["sd_ambiguity_id"], r["rover_code_m"], r["rover_phase_m"]
            )
            for r in rows
        ]
        raw_epochs.append(
            sidereon.RtkArcEpoch(
                base=base_obs,
                rover=rover_obs,
                satellite_positions_m={r["sat"]: r["pos"] for r in rows},
                base_satellite_positions_m={r["sat"]: r["base_tx_pos"] for r in rows},
                rover_satellite_positions_m={r["sat"]: r["rover_tx_pos"] for r in rows},
                velocity_mps=ep.get("velocity_mps"),
            )
        )

    wavelengths = {}
    offsets = {}
    for k, v in wtzr["wavelengths_m"].items():
        wavelengths[k.split("|", 1)[0]] = v
        wavelengths[k] = v
    for k, v in wtzr["offsets_m"].items():
        offsets[k.split("|", 1)[0]] = v
        offsets[k] = v

    stochastic = wtzr["model"]["stochastic"]
    model = sidereon.RtkMeasurementModel(
        code_sigma_m=wtzr["model"]["code_sigma_m"],
        phase_sigma_m=wtzr["model"]["phase_sigma_m"],
        sagnac=wtzr["model"]["sagnac"],
        stochastic=stochastic["kind"],
        elevation_weighting=stochastic.get("elevation_weighting", False),
    )
    update_with_ant = sidereon.RtkArcUpdateOptions(
        receiver_antenna_corrections=ant_corr
    )
    assert update_with_ant.receiver_antenna_corrections == ant_corr

    arc_cfg = sidereon.RtkArcConfig(
        base=wtzr["base_arp_m"],
        model=model,
        wavelengths_m=wavelengths,
        offsets_m=offsets,
        baseline_prior_sigma_m=30.0,
        ambiguity_prior_sigma_m=30.0,
        initial_baseline_m=[0.0, 0.0, 0.0],
        update_options=update_with_ant,
    )
    seq_sol = sidereon.solve_rtk_arc(raw_epochs, arc_cfg)
    assert [float(v).hex() for v in seq_sol.epochs[-1].reported_baseline_m] == [
        hex_to_f64(h).hex() for h in fx_ant["seq_last_baseline_m"]
    ]

    static_cfg = sidereon.RtkStaticArcConfig(
        arc_cfg,
        float_options=sidereon.RtkFloatOptions(
            position_tol_m=wtzr["float_opts"]["position_tol_m"],
            ambiguity_tol_m=wtzr["float_opts"]["ambiguity_tol_m"],
            max_iterations=wtzr["float_opts"]["max_iterations"],
        ),
        fixed_options=sidereon.RtkFixedOptions(
            position_tol_m=wtzr["fixed_opts"]["position_tol_m"],
            ambiguity_tol_m=wtzr["fixed_opts"]["ambiguity_tol_m"],
            max_iterations=wtzr["fixed_opts"]["max_iterations"],
            ratio_threshold=wtzr["fixed_opts"]["ratio_threshold"],
            partial_ambiguity_resolution=wtzr["fixed_opts"][
                "partial_ambiguity_resolution"
            ],
            partial_min_ambiguities=wtzr["fixed_opts"]["partial_min_ambiguities"],
        ),
        residual_options=sidereon.RtkResidualValidationOptions(
            threshold_sigma=wtzr["residual_opts"]["threshold_sigma"],
            max_exclusions=wtzr["residual_opts"]["max_exclusions"],
        ),
    )
    static_sol = sidereon.solve_static_rtk_arc(raw_epochs, static_cfg)
    assert [float(v).hex() for v in static_sol.fixed_solution.fixed_baseline_m] == [
        hex_to_f64(h).hex() for h in fx_ant["static_fixed_baseline_m"]
    ]


def _find_detail(detail, family, kind):
    if isinstance(detail, dict):
        if detail.get("family") == family and detail.get("kind") == kind:
            return True
        return any(_find_detail(value, family, kind) for value in detail.values())
    if isinstance(detail, (list, tuple)):
        return any(_find_detail(value, family, kind) for value in detail)
    return False


def test_rtk_arc_refuses_a_receiver_calibration_without_pcv():
    wtzr = json.loads((FIXTURES_DIR / "rtk_wtzr.json").read_text("utf-8"))
    for tables in ({}, {"noazi_pcv_m": []}, {"noazi_pcv_m": [], "azi_pcv_m": []}):
        with pytest.raises(ValueError, match="noazi_pcv_m or azi_pcv_m is required"):
            sidereon.ReceiverAntennaCalibration([0.0, 0.0, 0.10], **tables)
    # A table without a usable zenith angle has no variation for any satellite.
    unusable = sidereon.ReceiverAntennaCalibration(
        [0.0, 0.0, 0.10], [(float("nan"), 0.0)]
    )
    corrections = sidereon.ReceiverAntennaCorrections(unusable, unusable)
    epochs = []
    for ep in wtzr["epochs"]:
        rows = ep["references"] + ep["nonref"]
        epochs.append(
            sidereon.RtkArcEpoch(
                base=[
                    sidereon.RtkArcObservation(
                        r["sat"],
                        r["sd_ambiguity_id"],
                        r["base_code_m"],
                        r["base_phase_m"],
                    )
                    for r in rows
                ],
                rover=[
                    sidereon.RtkArcObservation(
                        r["sat"],
                        r["sd_ambiguity_id"],
                        r["rover_code_m"],
                        r["rover_phase_m"],
                    )
                    for r in rows
                ],
                satellite_positions_m={r["sat"]: r["pos"] for r in rows},
                base_satellite_positions_m={r["sat"]: r["base_tx_pos"] for r in rows},
                rover_satellite_positions_m={r["sat"]: r["rover_tx_pos"] for r in rows},
                velocity_mps=ep.get("velocity_mps"),
            )
        )
    wavelengths = {}
    offsets = {}
    for k, v in wtzr["wavelengths_m"].items():
        wavelengths[k.split("|", 1)[0]] = v
        wavelengths[k] = v
    for k, v in wtzr["offsets_m"].items():
        offsets[k.split("|", 1)[0]] = v
        offsets[k] = v
    stochastic = wtzr["model"]["stochastic"]
    arc_cfg = sidereon.RtkArcConfig(
        base=wtzr["base_arp_m"],
        model=sidereon.RtkMeasurementModel(
            code_sigma_m=wtzr["model"]["code_sigma_m"],
            phase_sigma_m=wtzr["model"]["phase_sigma_m"],
            sagnac=wtzr["model"]["sagnac"],
            stochastic=stochastic["kind"],
            elevation_weighting=stochastic.get("elevation_weighting", False),
        ),
        wavelengths_m=wavelengths,
        offsets_m=offsets,
        baseline_prior_sigma_m=30.0,
        ambiguity_prior_sigma_m=30.0,
        initial_baseline_m=[0.0, 0.0, 0.0],
        update_options=sidereon.RtkArcUpdateOptions(
            receiver_antenna_corrections=corrections
        ),
    )
    with pytest.raises(sidereon.SolveError) as refused:
        sidereon.solve_rtk_arc(epochs, arc_cfg)
    assert _find_detail(refused.value.detail, "ReceiverAntennaError", "missing_pcv")


def test_wide_lane_fixed_rtk_arc_accepts_static_and_sequential():
    f_l1_hz = 1_575_420_000.0
    f_l2_hz = 1_227_600_000.0
    fixture = json.loads(
        (Path(CORE_FIXTURES) / "rtk_hold_transport.json").read_text("utf-8")
    )
    case = fixture["scenarios"][0]
    base_m = fixture["base_m"]
    initial = [case["epochs"][0]["rover"][i] - base_m[i] for i in range(3)]
    wavelengths = {f"G{i:02}": case["wavelength_m"] for i in range(2, 7)}
    offsets = {f"G{i:02}": case["offset_m"] for i in range(2, 7)}

    def arc_config(**update):
        return sidereon.RtkArcConfig(
            base_m,
            sidereon.RtkMeasurementModel(0.3, 0.003, sagnac=False),
            wavelengths,
            offsets,
            100.0,
            1000.0,
            initial_baseline_m=initial,
            update_options=sidereon.RtkArcUpdateOptions(hold_sigma_m=1e-4, **update),
            reference_per_system={"G": "G01"},
            preprocessing=sidereon.RtkArcPreprocessing(
                elevation_mask_deg=fixture["mask_deg"]
            ),
        )

    seq_arc = arc_config(dynamics="velocity_propagated")

    epochs = []
    for index, row in enumerate(case["epochs"][:2]):
        positions, observations = {}, []
        for system in ("G", "E"):
            for sat_index, obs in enumerate(row["observations"]):
                token = f"{system}{sat_index + 1:02}"
                positions[token] = row["positions"][sat_index]
                sides = [
                    sidereon.RtkDualFrequencyObservation(
                        token,
                        obs[f"{side}_code"],
                        obs[f"{side}_code"],
                        obs[f"{side}_phi1"],
                        obs[f"{side}_phi2"],
                        f_l1_hz,
                        f_l2_hz,
                    )
                    for side in ("base", "rover")
                ]
                observations.append(
                    sidereon.RtkDualFrequencySatelliteObservation(token, *sides)
                )
        velocity = [
            0.0
            if index == 0
            else (row["rover"][i] - case["epochs"][index - 1]["rover"][i]) / 30.0
            for i in range(3)
        ]
        epochs.append(
            sidereon.RtkDualFrequencyArcEpoch(
                2_460_100.5,
                0.25 + index / 86400,
                observations,
                positions,
                epoch_sort_key=str(index),
                gap_time_s=index * 30.0,
                velocity_mps=velocity,
                prediction_time_s=index * 30.0,
            )
        )

    references = {"G": "G01", "E": "E01"}
    wide = sidereon.RtkWideLaneArcConfig(
        base_m,
        sidereon.RtkWideLaneOptions(2, 0.5),
        reference_per_system=references,
    )
    iono = sidereon.RtkIonosphereFreeArcConfig(
        base_m,
        initial_baseline_m=seq_arc.initial_baseline_m,
        reference_per_system=references,
        apply_troposphere=False,
    )
    seq_res = sidereon.solve_wide_lane_fixed_rtk_arc(epochs, wide, iono, seq_arc)
    assert isinstance(seq_res, sidereon.RtkWideLaneFixedSequentialArcSolution)

    with pytest.raises(ValueError, match=r"update_options\.dynamics"):
        sidereon.RtkStaticArcConfig(seq_arc)
    static_arc = sidereon.RtkStaticArcConfig(arc_config())
    static_res = sidereon.solve_wide_lane_fixed_rtk_arc(epochs, wide, iono, static_arc)
    assert isinstance(static_res, sidereon.RtkWideLaneFixedStaticArcSolution)
    assert static_res.wide_lane.references == references
    assert static_res.ionosphere_free.references == references
    assert isinstance(static_res.solution, sidereon.RtkStaticArcSolution)
    assert (
        static_res.wide_lane_ambiguities_cycles == seq_res.wide_lane_ambiguities_cycles
    )
