"""RTK float and validated-fixed solves through the binding reproduce the engine.

The fixture `rtk_wtzr.json` is emitted by the crate's validated WTZR/WTZZ static
GPS RTK integration test (`SIDEREON_DUMP_FIXTURES=1 cargo test --test
rtk_real_arc ...`); it carries the fully built epoch inputs and the engine's own
float and validated-fixed reference baselines. The binding drives the same
engine path, so it must return the identical baselines (bit-exact).
"""

import json
import os

import _helpers
import numpy as np
import pytest
import sidereon
from _helpers import FIXTURES, core_goldens, hex_to_f64


def _fixture():
    with open(os.path.join(FIXTURES, "rtk_wtzr.json")) as fh:
        return json.load(fh)


WTZR_MARKER_M = np.array([4075580.3111, 931854.0543, 4801568.2808])
WTZZ_MARKER_M = np.array([4075579.1913, 931853.3696, 4801569.1897])
WTZR_OBS = "WTZR00DEU_R_20201770000_01D_30S_MO_120epoch.rnx"
WTZZ_OBS = "WTZZ00DEU_R_20201770000_01D_30S_MO_120epoch.rnx"
WTZR_WTZZ_SP3 = "GBM0MGXRAP_20201770000_01D_05M_ORB_120epoch.sp3"


def _core_fixture(*parts):
    return os.path.join(_helpers.CORE_FIXTURES, *parts)


def _wettzell_rinex_inputs():
    sp3 = sidereon.load_sp3(_core_fixture("sp3", WTZR_WTZZ_SP3))
    base_obs = sidereon.load_rinex_obs(_core_fixture("obs", WTZR_OBS))
    rover_obs = sidereon.load_rinex_obs(_core_fixture("obs", WTZZ_OBS))
    base_arp_m = _arp_position(WTZR_MARKER_M, base_obs)
    rover_arp_m = _arp_position(WTZZ_MARKER_M, rover_obs)
    return sp3, base_obs, rover_obs, base_arp_m, rover_arp_m - base_arp_m


def _arp_position(marker_m, obs):
    delta_hen = obs.header.antenna_delta_hen_m
    assert delta_hen is not None
    height_m, east_m, north_m = delta_hen
    assert east_m == 0.0
    assert north_m == 0.0
    return marker_m + marker_m / np.linalg.norm(marker_m) * height_m


def _real_arc_model():
    return sidereon.RtkMeasurementModel(
        code_sigma_m=2.0,
        phase_sigma_m=0.01,
        sagnac=True,
        stochastic=sidereon.RtkStochasticModel.SIMPLE,
        elevation_weighting=True,
    )


def _real_arc_float_options():
    return sidereon.RtkFloatOptions(
        position_tol_m=1.0e-4,
        ambiguity_tol_m=1.0e-4,
        max_iterations=10,
    )


def _real_arc_fixed_options():
    return sidereon.RtkFixedOptions(
        position_tol_m=1.0e-4,
        ambiguity_tol_m=1.0e-4,
        max_iterations=10,
        ratio_threshold=3.0,
        partial_ambiguity_resolution=False,
        partial_min_ambiguities=4,
    )


def _bits_list(values):
    return np.asarray(values, dtype=np.float64).ravel().view(np.uint64).tolist()


def _golden_bits(hex_values):
    return [int(value, 16) for value in hex_values]


def _vector_error_m(vector, truth):
    return float(np.linalg.norm(np.asarray(vector, dtype=np.float64) - truth))


def _assert_square_covariance(covariance, dim):
    assert covariance.ndim == 2
    assert len(covariance) == dim
    assert len(covariance[0]) == dim
    assert np.all(np.diag(covariance) > 0.0)


def _sat(row):
    return sidereon.RtkSatMeasurement(
        sat=row["sat"],
        sd_ambiguity_id=row["sd_ambiguity_id"],
        base_code_m=row["base_code_m"],
        base_phase_m=row["base_phase_m"],
        rover_code_m=row["rover_code_m"],
        rover_phase_m=row["rover_phase_m"],
        base_tx_pos=row["base_tx_pos"],
        rover_tx_pos=row["rover_tx_pos"],
        pos=row["pos"],
    )


def _epochs(fx):
    return [
        sidereon.RtkEpoch(
            references=[_sat(row) for row in epoch["references"]],
            nonref=[_sat(row) for row in epoch["nonref"]],
            dt_s=epoch["dt_s"],
            velocity_mps=epoch.get("velocity_mps"),
        )
        for epoch in fx["epochs"]
    ]


def _model(fx):
    model = fx["model"]
    stochastic = model["stochastic"]
    return sidereon.RtkMeasurementModel(
        code_sigma_m=model["code_sigma_m"],
        phase_sigma_m=model["phase_sigma_m"],
        sagnac=model["sagnac"],
        stochastic=stochastic["kind"],
        elevation_weighting=stochastic.get("elevation_weighting", False),
    )


def _float_options(fx):
    opts = fx["float_opts"]
    return sidereon.RtkFloatOptions(
        position_tol_m=opts["position_tol_m"],
        ambiguity_tol_m=opts["ambiguity_tol_m"],
        max_iterations=opts["max_iterations"],
    )


def _fixed_options(fx):
    opts = fx["fixed_opts"]
    return sidereon.RtkFixedOptions(
        position_tol_m=opts["position_tol_m"],
        ambiguity_tol_m=opts["ambiguity_tol_m"],
        max_iterations=opts["max_iterations"],
        ratio_threshold=opts["ratio_threshold"],
        partial_ambiguity_resolution=opts["partial_ambiguity_resolution"],
        partial_min_ambiguities=opts["partial_min_ambiguities"],
    )


def _residual_options(fx):
    opts = fx["residual_opts"]
    return sidereon.RtkResidualValidationOptions(
        threshold_sigma=opts["threshold_sigma"],
        max_exclusions=opts["max_exclusions"],
    )


def _integer_status(name):
    return {
        "Fixed": sidereon.IntegerStatus.FIXED,
        "NotFixed": sidereon.IntegerStatus.NOT_FIXED,
    }[name]


def test_rtk_stochastic_model_enum_and_string_alias():
    enum_model = sidereon.RtkMeasurementModel(
        code_sigma_m=0.5,
        phase_sigma_m=0.005,
        stochastic=sidereon.RtkStochasticModel.SIMPLE,
        elevation_weighting=True,
    )
    legacy_model = sidereon.RtkMeasurementModel(
        code_sigma_m=0.5,
        phase_sigma_m=0.005,
        stochastic="simple",
        elevation_weighting=True,
    )

    assert enum_model.stochastic == sidereon.RtkStochasticModel.SIMPLE
    assert legacy_model.stochastic == sidereon.RtkStochasticModel.SIMPLE
    assert enum_model.elevation_weighting
    assert sidereon.RtkStochasticModel.RTKLIB.label == "rtklib"
    assert repr(sidereon.RtkStochasticModel.SIMPLE) == "RtkStochasticModel.SIMPLE"


def test_rtk_float_matches_reference():
    fx = _fixture()
    config = sidereon.RtkFloatConfig(
        epochs=_epochs(fx),
        base=fx["base_arp_m"],
        ambiguity_ids=fx["ambiguity_ids"],
        model=_model(fx),
        initial_baseline_m=fx["initial_baseline_m"],
        options=_float_options(fx),
    )
    sol = sidereon.solve_rtk_float(config)
    assert isinstance(sol.baseline, np.ndarray)
    assert sol.baseline.dtype == np.float64
    assert _bits_list(sol.baseline) == _golden_bits(
        core_goldens()["rtk_wtzr"]["float_baseline_m"]
    )
    # Core rtk_real_arc validates the independent surveyed antenna baseline.
    _, _, _, _, truth = _wettzell_rinex_inputs()
    assert _vector_error_m(sol.baseline, truth) < 0.08
    assert sol.converged
    assert isinstance(sol.geometry_quality, sidereon.GeometryQuality)
    _assert_square_covariance(sol.ambiguity_covariance, len(sol.ambiguities_m))
    assert "RtkFloatSolution(" in repr(sol)


def test_rtk_fixed_matches_reference():
    fx = _fixture()
    config = sidereon.RtkFixedConfig(
        epochs=_epochs(fx),
        base=fx["base_arp_m"],
        ambiguity_ids=fx["ambiguity_ids"],
        ambiguity_satellites=fx["ambiguity_satellites"],
        wavelengths_m=fx["wavelengths_m"],
        offsets_m=fx["offsets_m"],
        model=_model(fx),
        float_options=_float_options(fx),
        fixed_options=_fixed_options(fx),
        residual_options=_residual_options(fx),
        float_only_systems=fx["float_only_systems"],
        initial_baseline_m=fx["initial_baseline_m"],
    )
    sol = sidereon.solve_rtk_fixed(config)
    exp = fx["expected"]
    golden = core_goldens()["rtk_wtzr"]
    assert _bits_list(sol.fixed_baseline) == _golden_bits(golden["fixed_baseline_m"])
    assert _bits_list(sol.float_baseline) == _golden_bits(
        golden["validated_float_baseline_m"]
    )
    _, _, _, _, truth = _wettzell_rinex_inputs()
    assert _vector_error_m(sol.float_baseline, truth) < 0.08
    assert _vector_error_m(sol.fixed_baseline, truth) < 0.01
    assert sol.integer_status == _integer_status(exp["fixed_integer_status"])
    assert "RtkFixedSolution(" in repr(sol)


def test_rtk_residual_validation_failure_retains_complete_outlier():
    import pytest

    base = [4075580.0, 931854.0, 4801568.0]
    truth = [1.2, -0.85, 0.91]
    rover = [base[i] + truth[i] for i in range(3)]
    wavelength = 299792458.0 / 1575.42e6
    sats = [
        ("G01", [15000000.0, 7000000.0, 21000000.0], 0),
        ("G02", [-12000000.0, 18000000.0, 19000000.0], 4),
        ("G03", [20000000.0, -10000000.0, 17000000.0], -7),
        ("G04", [-19000000.0, -13000000.0, 20000000.0], 9),
        ("G05", [9000000.0, 22000000.0, 16000000.0], -3),
    ]

    def range_m(position, receiver):
        return float(np.linalg.norm(np.asarray(position) - np.asarray(receiver)))

    def observation(position, sat, cycles, noise):
        base_range = range_m(position, base)
        rover_range = range_m(position, rover)
        return sidereon.RtkSatMeasurement(
            sat=sat,
            sd_ambiguity_id=sat,
            base_code_m=base_range,
            base_phase_m=base_range,
            rover_code_m=rover_range + noise,
            rover_phase_m=rover_range + cycles * wavelength,
            base_tx_pos=position,
            rover_tx_pos=position,
            pos=position,
        )

    epochs = []
    for noise in (40.0, -40.0, 40.0):
        rows = [
            observation(pos, sat, cycles, noise if sat == "G05" else 0.0)
            for sat, pos, cycles in sats
        ]
        epochs.append(
            sidereon.RtkEpoch(references=[rows[0]], nonref=rows[1:], dt_s=0.0)
        )

    ambiguity_ids = ["G02", "G03", "G04", "G05"]
    config = sidereon.RtkFixedConfig(
        epochs=epochs,
        base=base,
        ambiguity_ids=ambiguity_ids,
        ambiguity_satellites={sat: sat for sat in ambiguity_ids},
        wavelengths_m={sat: wavelength for sat in ambiguity_ids},
        offsets_m={sat: 0.0 for sat in ambiguity_ids},
        model=sidereon.RtkMeasurementModel(
            code_sigma_m=0.3,
            phase_sigma_m=0.003,
            sagnac=False,
            stochastic="simple",
            elevation_weighting=False,
        ),
        float_options=sidereon.RtkFloatOptions(
            position_tol_m=1.0e-3, ambiguity_tol_m=1.0e-6, max_iterations=10
        ),
        fixed_options=sidereon.RtkFixedOptions(
            position_tol_m=1.0e-3,
            ambiguity_tol_m=1.0e-6,
            max_iterations=10,
            ratio_threshold=3.0,
            partial_ambiguity_resolution=False,
            partial_min_ambiguities=4,
        ),
        residual_options=sidereon.RtkResidualValidationOptions(
            threshold_sigma=6.0, max_exclusions=0
        ),
        initial_baseline_m=[-30.0, 25.0, -10.0],
    )

    with pytest.raises(sidereon.SolveError) as exc_info:
        sidereon.solve_rtk_fixed(config)

    error = exc_info.value
    assert error.detail["family"] == "ValidatedFixedSolveError"
    assert error.detail["kind"] == "residual_validation_failed"
    assert error.detail["message"] == str(error)
    outlier = error.detail["outlier"]
    assert outlier["family"] == "ResidualValidationOutlier"
    assert 0 <= outlier["epoch_index"] < len(epochs)
    assert outlier["satellite_id"] == "G05"
    assert outlier["reference_satellite_id"] == "G01"
    assert outlier["ambiguity_id"] == "G05"
    assert outlier["residual_kind"] == "code"
    assert np.isfinite(outlier["residual_m"])
    assert np.isfinite(outlier["sigma_m"]) and outlier["sigma_m"] > 0.0
    assert np.isfinite(outlier["normalized_residual"])
    derived_normalized = outlier["residual_m"] / outlier["sigma_m"]
    division_roundoff = 2.0 * np.finfo(float).eps * max(1.0, abs(derived_normalized))
    assert abs(outlier["normalized_residual"] - derived_normalized) <= division_roundoff
    assert outlier["threshold_sigma"] == 6.0
    assert abs(outlier["normalized_residual"]) > outlier["threshold_sigma"]
    assert error.detail["exclusions"] == []


# --- sequential RTK arc driver ---------------------------------------------
#
# `solve_rtk_arc` is the high-level raw-epochs driver: it selects references
# once, builds the sequential filter, and runs the per-epoch update/search/hold
# loop. Re-shaping the committed static WTZR/WTZZ arc into raw base/rover epochs
# and driving the sequential filter must converge the final reported baseline
# onto the static fixed reference baseline.


def _arc_sd_key(key):
    # The static fixture keys wavelengths/offsets by the double-difference id
    # (`<sd>|ref=G30`); the arc keys them by the single-difference ambiguity id.
    return key.split("|", 1)[0]


def _arc_epochs(fx, lli_by_epoch_side_sat=None):
    lli_by_epoch_side_sat = lli_by_epoch_side_sat or {}
    out = []
    for epoch_index, epoch in enumerate(fx["epochs"]):
        rows = epoch["references"] + epoch["nonref"]
        base = [
            sidereon.RtkArcObservation(
                r["sat"],
                r["sd_ambiguity_id"],
                r["base_code_m"],
                r["base_phase_m"],
                lli=lli_by_epoch_side_sat.get((epoch_index, "base", r["sat"])),
            )
            for r in rows
        ]
        rover = [
            sidereon.RtkArcObservation(
                r["sat"],
                r["sd_ambiguity_id"],
                r["rover_code_m"],
                r["rover_phase_m"],
                lli=lli_by_epoch_side_sat.get((epoch_index, "rover", r["sat"])),
            )
            for r in rows
        ]
        out.append(
            sidereon.RtkArcEpoch(
                base=base,
                rover=rover,
                satellite_positions_m={r["sat"]: r["pos"] for r in rows},
                base_satellite_positions_m={r["sat"]: r["base_tx_pos"] for r in rows},
                rover_satellite_positions_m={r["sat"]: r["rover_tx_pos"] for r in rows},
                velocity_mps=epoch.get("velocity_mps"),
            )
        )
    return out


def _arc_config(fx, preprocessing=None, extra_ambiguity_ids=()):
    wavelengths_m = {_arc_sd_key(k): v for k, v in fx["wavelengths_m"].items()}
    offsets_m = {_arc_sd_key(k): v for k, v in fx["offsets_m"].items()}
    for ambiguity_id in extra_ambiguity_ids:
        sd_id = _arc_sd_key(ambiguity_id)
        sat = sd_id.split("@", 1)[0]
        source_id = sd_id if sd_id in wavelengths_m else sat
        wavelengths_m[ambiguity_id] = wavelengths_m[source_id]
        offsets_m[ambiguity_id] = offsets_m[source_id]
    return sidereon.RtkArcConfig(
        base=fx["base_arp_m"],
        model=_model(fx),
        wavelengths_m=wavelengths_m,
        offsets_m=offsets_m,
        baseline_prior_sigma_m=30.0,
        ambiguity_prior_sigma_m=30.0,
        initial_baseline_m=[0.0, 0.0, 0.0],
        preprocessing=preprocessing,
    )


def test_solve_static_rtk_arc_smoke():
    fx = _fixture()
    config = sidereon.RtkStaticArcConfig(
        _arc_config(fx, extra_ambiguity_ids=fx["wavelengths_m"].keys()),
        float_options=_float_options(fx),
        fixed_options=_fixed_options(fx),
        residual_options=_residual_options(fx),
    )
    sol = sidereon.solve_static_rtk_arc(_arc_epochs(fx), config)

    assert sol.references == {"G": "G30"}
    assert sol.elevation_mask_converged is True
    assert sol.ambiguity_ids
    assert sol.float_solution.converged
    assert sol.fixed_solution.integer_status == _integer_status(
        fx["expected"]["fixed_integer_status"]
    )
    assert _bits_list(sol.fixed_solution.fixed_baseline) == _golden_bits(
        core_goldens()["rtk_wtzr"]["static_fixed_baseline_m"]
    )
    _, _, _, _, truth = _wettzell_rinex_inputs()
    assert _vector_error_m(sol.fixed_solution.fixed_baseline, truth) < 0.01
    assert isinstance(sol.geometry_quality, sidereon.GeometryQuality)
    assert "RtkStaticArcSolution(" in repr(sol)


def test_rtk_arc_converges_to_static_fixed_baseline():
    fx = _fixture()
    sol = sidereon.solve_rtk_arc(_arc_epochs(fx), _arc_config(fx))

    assert len(sol.epochs) == len(fx["epochs"])
    # Reference is the highest-elevation GPS satellite, selected once for the arc.
    assert sol.references == {"G": "G30"}
    assert sol.final_state.epoch_count == len(fx["epochs"])

    last = sol.epochs[-1]
    assert last.reference_satellite_ids == ["G30"]
    assert last.elevation_masked_satellite_ids == []
    assert last.elevation_mask_converged is True
    assert last.released_holds == []
    assert isinstance(last.reported_baseline, np.ndarray)
    assert last.reported_baseline.dtype == np.float64
    # The sequential arc resolves the integers and rides the static reference.
    assert last.integer_fixed is True
    assert isinstance(last.geometry_quality, sidereon.GeometryQuality)
    expected_fixed = np.array(fx["expected"]["fixed_baseline_m"])
    assert np.allclose(last.reported_baseline_m, expected_fixed, atol=1e-6)
    assert "RtkArcSolution(" in repr(sol)
    assert "RtkArcEpochSolution(" in repr(last)


def test_rtk_arc_is_deterministic():
    fx = _fixture()
    a = sidereon.solve_rtk_arc(_arc_epochs(fx), _arc_config(fx))
    b = sidereon.solve_rtk_arc(_arc_epochs(fx), _arc_config(fx))
    assert a.epochs[-1].reported_baseline_m == b.epochs[-1].reported_baseline_m
    assert a.references == b.references


def test_rtk_arc_preprocessing_metadata_fields_are_exposed():
    fx = _fixture()
    slip_sat = "G05"
    slip_epoch = 3
    lli = {(slip_epoch, "rover", slip_sat): 1}

    obs = sidereon.RtkArcObservation("G01", "G01", 1.0, 2.0, lli=1)
    assert obs.lli == 1

    preprocessing = sidereon.RtkArcPreprocessing(
        cycle_slip="split_arc",
        hatch_window_cap=8,
        elevation_mask_deg=10.0,
    )
    assert preprocessing.cycle_slip == "split_arc"
    assert preprocessing.hatch_window_cap == 8
    assert preprocessing.elevation_mask_deg == 10.0

    split_sol = sidereon.solve_rtk_arc(
        _arc_epochs(fx, lli_by_epoch_side_sat=lli),
        _arc_config(
            fx,
            preprocessing=preprocessing,
            extra_ambiguity_ids=[f"{slip_sat}@rover#1", f"{slip_sat}@rover#2"],
        ),
    )

    assert split_sol.dropped_sats == []
    assert split_sol.elevation_masked_sats == ["G08", "G09", "G18", "G21", "G27"]
    split_arcs = split_sol.split_cycle_slip_arcs
    assert [arc.receiver for arc in split_arcs] == ["rover", "rover"]
    assert [arc.satellite_id for arc in split_arcs] == [slip_sat, slip_sat]
    assert [arc.ambiguity_id for arc in split_arcs] == [
        f"{slip_sat}@rover#1",
        f"{slip_sat}@rover#2",
    ]
    assert split_arcs[0].start_epoch_index == 0
    assert split_arcs[0].end_epoch_index == slip_epoch - 1
    assert split_arcs[1].start_epoch_index == slip_epoch
    assert split_arcs[1].end_epoch_index == len(fx["epochs"]) - 1

    covariance = split_sol.measurement_covariance
    dim = 3 + len(split_sol.final_state.sd_ambiguity_ids)
    assert len(covariance) == dim * dim
    assert all(isinstance(value, float) for value in covariance)
    covariance_matrix = split_sol.measurement_covariance_matrix
    assert covariance_matrix.ndim == 2
    assert len(covariance_matrix) == dim
    assert len(covariance_matrix[0]) == dim
    np.testing.assert_allclose(
        covariance_matrix.ravel(),
        np.array(covariance),
        rtol=0.0,
        atol=0.0,
    )

    drop_sol = sidereon.solve_rtk_arc(
        _arc_epochs(fx, lli_by_epoch_side_sat=lli),
        _arc_config(
            fx,
            preprocessing=sidereon.RtkArcPreprocessing(cycle_slip="drop_satellite"),
        ),
    )
    assert drop_sol.dropped_sats == [slip_sat]
    assert drop_sol.split_cycle_slip_arcs == []
    assert all(slip_sat not in epoch.used_satellite_ids for epoch in drop_sol.epochs)


def test_rtk_arc_update_options_round_trip_getters():
    opts = sidereon.RtkArcUpdateOptions(
        hold_sigma_m=1e-3,
        ratio_threshold=2.5,
        dynamics="velocity_propagated",
        report_residuals=True,
    )
    assert opts.hold_sigma_m == 1e-3
    assert opts.ratio_threshold == 2.5
    assert opts.report_residuals is True


def test_rtk_arc_rejects_unknown_dynamics():
    with pytest.raises(ValueError):
        sidereon.RtkArcUpdateOptions(dynamics="bogus")


def test_rtk_arc_unsound_innovation_screen_surface_is_removed():
    assert not hasattr(sidereon, "RtkArcInnovationScreen")
    with pytest.raises(TypeError):
        sidereon.RtkArcUpdateOptions(innovation_threshold_sigma=6.0)

    fx = _fixture()
    sol = sidereon.solve_rtk_arc(_arc_epochs(fx), _arc_config(fx))
    assert all(not hasattr(epoch, "innovation_screen") for epoch in sol.epochs)


def test_rtk_arc_rejects_empty_arc():
    with pytest.raises(sidereon.SolveError) as exc_info:
        sidereon.solve_rtk_arc([], _arc_config(_fixture()))

    assert str(exc_info.value) == "RTK arc requires at least one epoch"
    assert exc_info.value.detail == {
        "family": "RtkArcError",
        "kind": "empty_epochs",
        "message": "RTK arc requires at least one epoch",
    }


def test_rinex_rtk_arc_options_round_trip_getters():
    pair = sidereon.RtkRinexSignalPair.gps_l1_c()
    assert pair.system == sidereon.GnssSystem.GPS
    assert pair.code_observable == "C1C"
    assert pair.phase_observable == "L1C"

    opts = sidereon.RtkRinexArcOptions(
        signal_pairs=[pair],
        max_epochs=12,
        min_common_satellites=5,
        include_prediction_time=False,
    )
    assert opts.signal_pairs[0].code_observable == "C1C"
    assert opts.max_epochs == 12
    assert opts.min_common_satellites == 5
    assert opts.include_prediction_time is False

    dual_pair = sidereon.RtkRinexDualSignalPair.gps_l1_l2_cw()
    assert dual_pair.system == sidereon.GnssSystem.GPS
    assert dual_pair.code1_observable == "C1C"
    assert dual_pair.phase1_observable == "L1C"
    assert dual_pair.code2_observable == "C2W"
    assert dual_pair.phase2_observable == "L2W"

    dual_opts = sidereon.RtkRinexDualArcOptions(
        signal_pairs=[dual_pair],
        max_epochs=12,
        min_common_satellites=5,
        include_prediction_time=False,
    )
    assert dual_opts.signal_pairs[0].code2_observable == "C2W"
    assert dual_opts.max_epochs == 12
    assert dual_opts.min_common_satellites == 5
    assert dual_opts.include_prediction_time is False


def test_rinex_rtk_static_convenience_solves_real_wettzell_arc():
    sp3, base_obs, rover_obs, base_arp_m, truth_baseline_m = _wettzell_rinex_inputs()
    arc_options = sidereon.RtkRinexArcOptions(
        max_epochs=120,
        include_prediction_time=False,
    )

    arc = sidereon.build_rinex_rtk_arc(sp3, base_obs, rover_obs, arc_options)
    assert len(arc.epochs) == 120
    assert arc.skipped_epoch_count == 0
    assert arc.wavelengths_m
    assert set(arc.offsets_m.values()) == {0.0}

    solution = sidereon.solve_static_rinex_rtk_baseline(
        sp3,
        base_obs,
        rover_obs,
        base_arp_m.tolist(),
        model=_real_arc_model(),
        arc_options=arc_options,
        preprocessing=sidereon.RtkArcPreprocessing(cycle_slip="split_arc"),
        float_options=_real_arc_float_options(),
        fixed_options=_real_arc_fixed_options(),
    )

    assert solution.references == {"G": "G30"}
    assert len(solution.split_cycle_slip_arcs) == 4
    assert solution.float_solution.converged
    assert _vector_error_m(solution.float_solution.baseline, truth_baseline_m) < 0.08
    _assert_square_covariance(
        solution.float_solution.ambiguity_covariance,
        len(solution.float_solution.ambiguities_m),
    )

    fixed = solution.fixed_solution
    assert fixed.integer_status == sidereon.IntegerStatus.NOT_FIXED
    assert fixed.integer_ratio is not None
    assert fixed.integer_ratio < 3.0
    assert _vector_error_m(fixed.fixed_baseline, truth_baseline_m) < 0.01


def test_static_reference_station_rinex_matches_core_oracle():
    sp3, base_obs, rover_obs, base_arp_m, truth_baseline_m = _wettzell_rinex_inputs()
    # `scripts/core_goldens` solves the same arc through the core with the
    # options below and writes the reference position it formed from the WTZR
    # marker and antenna height. The solve takes that position, so it does not
    # depend on how numpy rounds the marker norm.
    golden = core_goldens()["rtk_static_reference"]
    reference_position_m = [hex_to_f64(bits) for bits in golden["reference_position_m"]]
    arc_options = sidereon.RtkRinexArcOptions(
        max_epochs=24,
        include_prediction_time=False,
    )
    fixed_options = sidereon.RtkFixedOptions(
        position_tol_m=1.0e-4,
        ambiguity_tol_m=1.0e-4,
        max_iterations=10,
        ratio_threshold=3.0,
        partial_ambiguity_resolution=True,
        partial_min_ambiguities=4,
    )

    solution = sidereon.solve_static_reference_station_rinex(
        sp3,
        base_obs,
        rover_obs,
        reference_position_m,
        model=_real_arc_model(),
        arc_options=arc_options,
        preprocessing=sidereon.RtkArcPreprocessing(cycle_slip="split_arc"),
        float_options=_real_arc_float_options(),
        fixed_options=fixed_options,
        enable_code_dgnss=False,
        enable_carrier_rtk=True,
        with_geodetic=True,
    )

    truth_position_m = base_arp_m + truth_baseline_m
    error_m = np.asarray(solution.position) - truth_position_m
    cov = solution.covariance.position_ecef
    unit = error_m / np.linalg.norm(error_m)
    three_sigma_m = 3.0 * float(np.sqrt(unit @ cov @ unit))

    assert solution.mode == "carrier_fixed"
    assert solution.fix_status == "carrier_fixed"
    assert _bits_list(solution.position) == _golden_bits(golden["position_m"])
    assert _bits_list(solution.baseline_vector_m) == _golden_bits(
        golden["baseline_vector_m"]
    )
    assert _bits_list([solution.baseline_m]) == _golden_bits([golden["baseline_m"]])
    assert _bits_list(cov) == _golden_bits(golden["position_covariance_ecef_m2"])
    assert _bits_list([solution.carrier_solution.integer_ratio]) == _golden_bits(
        [golden["integer_ratio"]]
    )
    assert _vector_error_m(solution.position, truth_position_m) < 0.01
    assert three_sigma_m > np.linalg.norm(error_m)
    assert three_sigma_m < 0.03
    assert np.linalg.eigvalsh(cov).min() >= -1.0e-12
    assert solution.carrier_solution.integer_status == sidereon.IntegerStatus.FIXED
    assert solution.carrier_solution.integer_ratio > 3.0
    assert len(solution.diagnostics) == golden["diagnostic_count"] == 24
    assert solution.mode_reports[0].status == "solved"


def test_rinex_wide_lane_fixed_convenience_solves_real_wettzell_arc():
    sp3, base_obs, rover_obs, base_arp_m, truth_baseline_m = _wettzell_rinex_inputs()
    arc_options = sidereon.RtkRinexDualArcOptions(
        max_epochs=120,
        include_prediction_time=False,
    )

    arc = sidereon.build_dual_frequency_rinex_rtk_arc(
        sp3,
        base_obs,
        rover_obs,
        arc_options,
    )
    assert len(arc.epochs) == 120
    assert arc.skipped_epoch_count == 0

    solution = sidereon.solve_wide_lane_fixed_rinex_rtk_baseline(
        sp3,
        base_obs,
        rover_obs,
        base_arp_m.tolist(),
        model=_real_arc_model(),
        arc_options=arc_options,
        float_options=_real_arc_float_options(),
        fixed_options=_real_arc_fixed_options(),
    )

    assert solution.wide_lane_fixed
    assert solution.integer_status == sidereon.IntegerStatus.FIXED
    assert solution.integer_ratio is not None
    assert solution.integer_ratio > 3.0
    assert solution.wide_lane_ambiguities_cycles
    assert _vector_error_m(solution.fixed_baseline, truth_baseline_m) < 0.01
    assert _vector_error_m(solution.float_baseline, truth_baseline_m) < 0.1
    _assert_square_covariance(
        solution.float_ambiguity_covariance,
        len(solution.solution.float_solution.ambiguities_m),
    )


_F_L1_HZ = 1_575_420_000.0
_F_L2_HZ = 1_227_600_000.0
_DUAL_BASE_M = [3_512_900.0, 780_500.0, 5_248_700.0]
_DUAL_POSITIONS_M = {
    "G01": [14_350_000.0, 3_190_000.0, 21_440_000.0],
    "G02": [20_000_000.0, 3_000_000.0, 18_000_000.0],
    "G03": [9_000_000.0, 9_000_000.0, 22_000_000.0],
    "G04": [16_000_000.0, -4_000_000.0, 21_000_000.0],
}


def _dual_frequency_observation(ambiguity_id, p1_m, p2_m, phi1_cycles):
    return sidereon.RtkDualFrequencyObservation(
        ambiguity_id=ambiguity_id,
        p1_m=p1_m,
        p2_m=p2_m,
        phi1_cycles=phi1_cycles,
        phi2_cycles=0.0,
        f1_hz=_F_L1_HZ,
        f2_hz=_F_L2_HZ,
    )


def _dual_frequency_satellite(
    satellite_id,
    base_p1_m,
    base_p2_m,
    base_phi1_cycles,
    rover_p1_m,
    rover_p2_m,
    rover_phi1_cycles,
):
    return sidereon.RtkDualFrequencySatelliteObservation(
        satellite_id=satellite_id,
        base=_dual_frequency_observation(
            satellite_id,
            base_p1_m,
            base_p2_m,
            base_phi1_cycles,
        ),
        rover=_dual_frequency_observation(
            satellite_id,
            rover_p1_m,
            rover_p2_m,
            rover_phi1_cycles,
        ),
    )


def _dual_frequency_observations():
    return [
        _dual_frequency_satellite(
            "G01", 20_000_020.0, 20_000_022.0, 2.0, 20_000_050.0, 20_000_052.5, 5.0
        ),
        _dual_frequency_satellite(
            "G02", 20_000_010.0, 20_000_012.0, 1.0, 20_000_042.0, 20_000_044.5, 7.0
        ),
        _dual_frequency_satellite(
            "G03", 19_999_980.0, 19_999_982.0, -2.0, 20_000_005.0, 20_000_007.5, 0.0
        ),
        _dual_frequency_satellite(
            "G04", 20_000_040.0, 20_000_042.0, 4.0, 20_000_073.0, 20_000_075.5, 8.0
        ),
    ]


def _dual_frequency_arc():
    return [
        sidereon.RtkDualFrequencyArcEpoch(
            jd_whole=2_460_100.5,
            jd_fraction=jd_fraction,
            epoch_sort_key=f"{idx:03}",
            gap_time_s=float(idx),
            observations=_dual_frequency_observations(),
            satellite_positions_m=_DUAL_POSITIONS_M,
        )
        for idx, jd_fraction in enumerate([0.25, 0.251, 0.252])
    ]


def test_rtk_arc_exact_gap_and_prediction_epochs_preserve_sub_float_precision():
    base_epoch = sidereon.ExactEpoch.new(1_000_000_000, 0)
    next_epoch = sidereon.ExactEpoch.new(1_000_000_000, 1)
    assert base_epoch.j2000_seconds() == next_epoch.j2000_seconds()

    single_frequency_epoch = sidereon.RtkArcEpoch(
        base=[],
        rover=[],
        satellite_positions_m={},
        prediction_epoch=next_epoch,
    )
    assert single_frequency_epoch.prediction_epoch == next_epoch
    assert single_frequency_epoch.prediction_epoch.attoseconds == 1

    dual_frequency_epoch = sidereon.RtkDualFrequencyArcEpoch(
        jd_whole=2_460_100.5,
        jd_fraction=0.25,
        observations=[],
        satellite_positions_m={},
        gap_time_s=0.0,
        prediction_time_s=0.0,
        gap_epoch=base_epoch,
        prediction_epoch=next_epoch,
    )
    assert dual_frequency_epoch.gap_epoch == base_epoch
    assert dual_frequency_epoch.prediction_epoch == next_epoch
    assert dual_frequency_epoch.prediction_epoch.attoseconds == 1


def _wide_lane_arc_config(cycle_slip=None):
    return sidereon.RtkWideLaneArcConfig(
        base=_DUAL_BASE_M,
        options=sidereon.RtkWideLaneOptions(
            min_epochs=2,
            tolerance_cycles=0.5,
            skip_short_fragments=False,
        ),
        cycle_slip=cycle_slip,
    )


def test_fix_wide_lane_rtk_arc_smoke():
    config = _wide_lane_arc_config()
    assert config.options.min_epochs == 2

    sol = sidereon.fix_wide_lane_rtk_arc(_dual_frequency_arc(), config)

    assert sol.references == {"G": "G01"}
    assert sol.wide_lane_cycles
    assert len(sol.epochs) == 3
    assert sol.dropped_sats == []
    assert sol.split_cycle_slip_arcs == []
    assert isinstance(sol.geometry_quality, sidereon.GeometryQuality)
    assert "RtkWideLaneArcSolution(" in repr(sol)


def test_prepare_ionosphere_free_rtk_arc_smoke():
    epochs = _dual_frequency_arc()
    wide_lane = sidereon.fix_wide_lane_rtk_arc(epochs, _wide_lane_arc_config())
    config = sidereon.RtkIonosphereFreeArcConfig(
        base=_DUAL_BASE_M,
        initial_baseline_m=[0.0, 0.0, 0.0],
    )

    sol = sidereon.prepare_ionosphere_free_rtk_arc(
        epochs,
        wide_lane.wide_lane_cycles,
        config,
    )

    assert sol.references == wide_lane.references
    assert len(sol.epochs) == len(epochs)
    assert sol.epochs[0].base_count == 4
    assert sol.wavelengths_m
    assert sol.offsets_m
    assert "RtkIonosphereFreeArcSolution(" in repr(sol)


def _hold_transport_input(case, fixture, *, remove_new_reference=False):
    base_m = fixture["base_m"]
    initial = [case["epochs"][0]["rover"][i] - base_m[i] for i in range(3)]
    wavelengths = {f"G{i:02}": case["wavelength_m"] for i in range(2, 7)}
    offsets = {f"G{i:02}": case["offset_m"] for i in range(2, 7)}
    if "wavelengths_m" in case:
        wavelengths = case["wavelengths_m"]
    config = sidereon.RtkArcConfig(
        base_m,
        sidereon.RtkMeasurementModel(0.3, 0.003, sagnac=False),
        wavelengths,
        offsets,
        100.0,
        1000.0,
        initial_baseline_m=initial,
        update_options=sidereon.RtkArcUpdateOptions(
            hold_sigma_m=1e-4, dynamics="velocity_propagated"
        ),
        reference_per_system={"G": "G01"},
        preprocessing=sidereon.RtkArcPreprocessing(
            elevation_mask_deg=fixture["mask_deg"]
        ),
    )
    epochs = []
    for index, row in enumerate(case["epochs"]):
        base, rover, positions = [], [], {}
        for i, obs in enumerate(row["observations"]):
            token = f"G{i + 1:02}"
            if (
                remove_new_reference
                and index == 0
                and token == case["epochs"][1]["reference"]
            ):
                continue
            positions[token] = row["positions"][i]
            base.append(
                sidereon.RtkArcObservation(
                    token, token, obs["base_code"], obs["base_phase"]
                )
            )
            rover.append(
                sidereon.RtkArcObservation(
                    token, token, obs["rover_code"], obs["rover_phase"]
                )
            )
        velocity = [
            0.0
            if index == 0
            else (row["rover"][i] - case["epochs"][index - 1]["rover"][i]) / 30.0
            for i in range(3)
        ]
        epochs.append(
            sidereon.RtkArcEpoch(
                base,
                rover,
                positions,
                velocity_mps=velocity,
                prediction_time_s=index * 30.0,
            )
        )
    return epochs, config


def test_hold_release_reasons_from_core_fixture():
    with open(_core_fixture("rtk_hold_transport.json")) as handle:
        fixture = json.load(handle)
    for case, remove, expected, expected_ids in [
        (
            fixture["fdma_scenario"],
            False,
            sidereon.RtkHoldReleaseReason.INCOMPATIBLE_WAVELENGTHS,
            ["G03", "G04", "G05", "G06"],
        ),
        (
            fixture["scenarios"][0],
            True,
            sidereon.RtkHoldReleaseReason.UNHELD_REFERENCE,
            ["G03", "G05", "G06"],
        ),
    ]:
        epochs, config = _hold_transport_input(
            case, fixture, remove_new_reference=remove
        )
        changed = sidereon.solve_rtk_arc(epochs[:2], config)
        released = changed.epochs[1].released_holds
        assert [r.ambiguity_id for r in released] == expected_ids
        assert released
        assert all(r.reason == expected for r in released)
        assert changed.epochs[1].reference_satellite_ids == [
            case["epochs"][1]["reference"]
        ]


def test_multi_constellation_combined_wide_lane_from_core_fixture():
    with open(_core_fixture("rtk_hold_transport.json")) as handle:
        fixture = json.load(handle)
    case = fixture["scenarios"][0]
    _, arc = _hold_transport_input(case, fixture)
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
                        _F_L1_HZ,
                        _F_L2_HZ,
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
        fixture["base_m"],
        sidereon.RtkWideLaneOptions(2, 0.5),
        reference_per_system=references,
    )
    iono = sidereon.RtkIonosphereFreeArcConfig(
        fixture["base_m"],
        initial_baseline_m=arc.initial_baseline_m,
        reference_per_system=references,
        apply_troposphere=False,
    )
    result = sidereon.solve_wide_lane_fixed_rtk_arc(epochs, wide, iono, arc)
    assert result.wide_lane.references == references
    assert result.ionosphere_free.references == references
    for reference in references.values():
        assert result.ionosphere_free.wavelengths_m[reference] == pytest.approx(
            fixture["narrow_lane_wavelength_m"], abs=1e-15
        )
        assert result.ionosphere_free.offsets_m[reference] == 0.0
    expected = case["epochs"][1]["reference"][1:]
    assert result.solution.epochs[1].reference_satellite_ids == [
        f"E{expected}",
        f"G{expected}",
    ]


def test_carried_state_without_fixed_cycles_is_refused():
    with open(_core_fixture("rtk_hold_transport.json")) as handle:
        fixture = json.load(handle)
    case = fixture["scenarios"][0]
    epochs, config = _hold_transport_input(case, fixture)
    first = sidereon.solve_rtk_arc(epochs[:1], config)
    state = first.final_state.with_fixed_holds({}, first.final_state.fixed_m)
    row = case["epochs"][0]
    measurements = []
    for i, obs in enumerate(row["observations"]):
        token = f"G{i + 1:02}"
        pos = row["positions"][i]
        measurements.append(
            sidereon.RtkSatMeasurement(
                token,
                token,
                obs["base_code"],
                obs["base_phase"],
                obs["rover_code"],
                obs["rover_phase"],
                pos,
                pos,
                pos,
            )
        )
    epoch = sidereon.RtkEpoch(measurements[:1], measurements[1:], 0.0)
    with pytest.raises(sidereon.SolveError) as exc:
        sidereon.update_rtk_epoch(
            state,
            epoch,
            fixture["base_m"],
            sidereon.RtkMeasurementModel(0.3, 0.003, sagnac=False),
            {f"G{i:02}": case["wavelength_m"] for i in range(2, 7)},
            {f"G{i:02}": case["offset_m"] for i in range(2, 7)},
            sidereon.RtkArcUpdateOptions(),
        )
    assert exc.value.detail["kind"] == "invalid_input"
    assert exc.value.detail["field"] == "state.fixed_cycles"
    assert exc.value.detail["reason"] == "missing"


def test_carried_hold_without_reference_column_refuses_as_singular():
    with open(_core_fixture("rtk_hold_transport.json")) as handle:
        fixture = json.load(handle)
    case = fixture["scenarios"][0]
    epochs, config = _hold_transport_input(case, fixture)
    # This carried Galileo hold has neither its E01 reference column nor E02
    # target column; the epoch contains only the GPS system.
    state = (
        sidereon.solve_rtk_arc(epochs[:1], config)
        .final_state.with_references({"G": "G01", "E": "E01"})
        .with_fixed_holds({"E02": 3}, {"E02": 0.57})
    )
    row = case["epochs"][0]
    measurements = []
    for i, obs in enumerate(row["observations"]):
        token = f"G{i + 1:02}"
        pos = row["positions"][i]
        measurements.append(
            sidereon.RtkSatMeasurement(
                token,
                token,
                obs["base_code"],
                obs["base_phase"],
                obs["rover_code"],
                obs["rover_phase"],
                pos,
                pos,
                pos,
            )
        )
    epoch = sidereon.RtkEpoch(measurements[:1], measurements[1:], 0.0)
    with pytest.raises(sidereon.SolveError) as exc:
        sidereon.update_rtk_epoch(
            state,
            epoch,
            fixture["base_m"],
            sidereon.RtkMeasurementModel(0.3, 0.003, sagnac=False),
            {f"G{i:02}": case["wavelength_m"] for i in range(2, 7)},
            {f"G{i:02}": case["offset_m"] for i in range(2, 7)},
            sidereon.RtkArcUpdateOptions(),
        )
    assert exc.value.detail["kind"] == "singular_geometry"


def test_rtk_preprocessing_defaults_are_those_of_the_engine():
    default = sidereon.RtkArcPreprocessing()
    assert default.cycle_slip == "split_arc"
    assert default.min_ambiguity_epochs == 2
    stated_none = sidereon.RtkArcPreprocessing(
        cycle_slip=None, min_ambiguity_epochs=None
    )
    assert stated_none.cycle_slip == default.cycle_slip
    assert stated_none.min_ambiguity_epochs == default.min_ambiguity_epochs
    assert sidereon.RtkArcPreprocessing(cycle_slip="off").cycle_slip == "off"
    assert (
        sidereon.RtkArcPreprocessing(min_ambiguity_epochs=1).min_ambiguity_epochs == 1
    )
    with pytest.raises(ValueError, match="^min_ambiguity_epochs applies only"):
        sidereon.RtkArcPreprocessing(cycle_slip="off", min_ambiguity_epochs=1)
    with pytest.raises(ValueError):
        sidereon.RtkArcPreprocessing(cycle_slip="none")
    wide_lane = sidereon.RtkWideLaneOptions()
    assert wide_lane.min_epochs == 10
    assert wide_lane.tolerance_cycles == 0.5
    assert wide_lane.skip_short_fragments is True
    assert sidereon.RtkDualCycleSlipConfig().policy == "split_arc"


def test_a_static_rinex_solve_splits_the_ambiguities_at_slips():
    sp3, base_obs, rover_obs, base_arp_m, _ = _wettzell_rinex_inputs()

    def solve(**options):
        return sidereon.solve_static_rinex_rtk_baseline(
            sp3,
            base_obs,
            rover_obs,
            base_arp_m.tolist(),
            model=_real_arc_model(),
            arc_options=sidereon.RtkRinexArcOptions(
                max_epochs=120, include_prediction_time=False
            ),
            float_options=_real_arc_float_options(),
            fixed_options=_real_arc_fixed_options(),
            **options,
        )

    default = solve()
    split = solve(preprocessing=sidereon.RtkArcPreprocessing(cycle_slip="split_arc"))
    off = solve(preprocessing=sidereon.RtkArcPreprocessing(cycle_slip="off"))
    assert default.float_solution.baseline.tolist() == (
        split.float_solution.baseline.tolist()
    )
    assert len(default.split_cycle_slip_arcs) == 4
    assert off.split_cycle_slip_arcs == []


def test_empty_positions_of_one_receiver_are_refused():
    positions = {"G01": [20.0e6, 0.0, 0.0]}
    epochs = (
        lambda **maps: sidereon.RtkArcEpoch([], [], positions, **maps),
        lambda **maps: sidereon.RtkDualFrequencyArcEpoch(
            2_461_160.5, 0.0, [], positions, **maps
        ),
    )
    for epoch in epochs:
        epoch()
        for name in ("base_satellite_positions_m", "rover_satellite_positions_m"):
            epoch(**{name: positions})
            with pytest.raises(ValueError, match=f"^{name} is empty"):
                epoch(**{name: {}})
