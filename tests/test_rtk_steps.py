"""The steps before a baseline solve, and what a baseline solution gives."""

import numpy as np
import pytest
import sidereon as s
from test_ephemeris_sources import OBS, ZERO_STORES, Refusal, function_of
from test_moving_baseline import (
    AMBIGUITY_IDS,
    LAMBDA,
    SATS,
    _epoch,
    _moving_epoch,
    _range_m,
    _sat_meas,
)
from test_rtk import (
    _real_arc_fixed_options,
    _real_arc_float_options,
    _real_arc_model,
    _wettzell_rinex_inputs,
)
from test_solve_limits import nav, sp3

F1, F2 = 1_575_420_000.0, 1_227_600_000.0
BASE = [4_075_580.0, 931_854.0, 4_801_568.0]
TRUTH = np.array([1.2, -0.85, 0.91])


def obs(satellite, code, phase, lli=None, ambiguity=None):
    return s.RtkArcObservation(satellite, ambiguity or satellite, code, phase, lli)


def epoch(satellites, slip=None, code=0.0):
    rover = [obs(sat, 20.0 + code, 20.0, 1 if sat == slip else 0) for sat in satellites]
    return s.RtkObservationEpoch([obs(sat, 10.0, 10.0) for sat in satellites], rover)


def ids(prepared, side, satellite):
    return [
        row.ambiguity_id
        for found in prepared.epochs
        for row in getattr(found, side)
        if row.satellite_id == satellite
    ]


def test_the_policies_at_a_cycle_slip():
    sats = ["G01", "G02"]
    epochs = [epoch(sats), epoch(sats, slip="G02"), epoch(sats)]
    split = s.prepare_rtk_cycle_slips(epochs)
    first, second, third = ids(split, "rover", "G02")
    assert first == "G02" or first.startswith("G02")
    assert first != second == third
    assert ids(split, "rover", "G01") == ["G01"] * 3
    assert split.dropped_sats == []
    assert {(arc.receiver, arc.satellite_id) for arc in split.split_arcs} == {
        ("rover", "G02")
    }
    assert sorted(
        (arc.start_epoch_index, arc.end_epoch_index, arc.n_epochs)
        for arc in split.split_arcs
    ) == [(0, 0, 1), (1, 2, 2)]

    dropped = s.prepare_rtk_cycle_slips(epochs, "drop_satellite")
    assert dropped.dropped_sats == ["G02"]
    assert [[row.satellite_id for row in e.rover] for e in dropped.epochs] == [
        ["G01"]
    ] * 3

    with pytest.raises(s.SolveError, match="cycle slip of G02 at epoch 1") as caught:
        s.prepare_rtk_cycle_slips(epochs, "error")
    assert caught.value.detail["reasons"] == ["lli"]
    assert caught.value.detail["receiver"] == "rover"


def test_a_satellite_that_comes_back_starts_a_new_ambiguity():
    epochs = [epoch(["G01", "G02"]), epoch(["G01"]), epoch(["G01", "G02"])]
    before, after = ids(s.prepare_rtk_cycle_slips(epochs, "error"), "base", "G02")
    assert before != after


def dual(phase_step=0.0, ambiguity="G01"):
    range_m = 2.0e7
    return s.RtkDualFrequencyObservation(
        ambiguity,
        range_m,
        range_m,
        range_m * F1 / 299_792_458.0 + phase_step,
        range_m * F2 / 299_792_458.0,
        F1,
        F2,
    )


def dual_epoch(rover_step=0.0, **stated):
    return s.RtkDualFrequencyObservationEpoch(
        {"G01": dual()}, {"G01": dual(rover_step)}, **stated
    )


def rover_ids(prepared):
    return [found.rover["G01"].ambiguity_id for found in prepared.epochs]


def test_slips_on_two_frequencies_are_found_without_an_indicator():
    # Three cycles of L1 step the geometry-free combination by 0.57 m.
    epochs = [dual_epoch(gap_time_s=0.0), dual_epoch(3.0, gap_time_s=30.0)]
    split = s.prepare_dual_rtk_cycle_slips(epochs)
    assert len(set(rover_ids(split))) == 2
    assert [found.base["G01"].ambiguity_id for found in split.epochs] == ["G01"] * 2
    assert [found.gap_time_s for found in split.epochs] == [0.0, 30.0]
    assert [found.epoch_sort_key for found in split.epochs] == [None, None]
    with pytest.raises(s.SolveError) as caught:
        s.prepare_dual_rtk_cycle_slips(epochs, s.RtkDualCycleSlipConfig("error"))
    assert "geometry_free" in caught.value.detail["reasons"]
    coarse = s.RtkDualCycleSlipConfig(gf_threshold_m=1.0, mw_threshold_cycles=10.0)
    assert rover_ids(s.prepare_dual_rtk_cycle_slips(epochs, coarse)) == ["G01"] * 2


def test_a_gap_on_two_frequencies_needs_a_time():
    def gap(**stated):
        return rover_ids(
            s.prepare_dual_rtk_cycle_slips(
                [dual_epoch(**{k: v[0] for k, v in stated.items()})]
                + [dual_epoch(**{k: v[1] for k, v in stated.items()})]
            )
        )

    assert len(set(gap(gap_time_s=(0.0, 600.0)))) == 2
    start = s.ExactEpoch.from_j2000_seconds(0.0)
    end = s.ExactEpoch.from_j2000_seconds(600.0)
    assert len(set(gap(gap_epoch=(start, end)))) == 2
    assert gap() == ["G01"] * 2


def test_the_order_of_the_epochs_is_that_of_their_keys():
    # In order of the keys the step comes first and the slip is at the epoch without it.
    epochs = [dual_epoch(epoch_sort_key="b"), dual_epoch(3.0, epoch_sort_key="a")]
    with pytest.raises(s.SolveError) as caught:
        s.prepare_dual_rtk_cycle_slips(epochs, s.RtkDualCycleSlipConfig("error"))
    assert caught.value.detail["epoch_index"] == 0
    with pytest.raises(ValueError, match="epoch_sort_key is stated for some epochs"):
        s.prepare_dual_rtk_cycle_slips([epochs[0], dual_epoch()])


def test_the_hatch_filter():
    noise = [3.0, -1.0, 4.0, 0.0]
    epochs = [epoch(["G01"], code=n) for n in noise]
    smoothed = [e.rover[0].code_m for e in s.smooth_rtk_code(epochs, 100)]
    # With a constant phase the filter is the mean of the codes so far.
    np.testing.assert_allclose(
        smoothed, 20.0 + np.cumsum(noise) / np.arange(1, 5), rtol=1e-14
    )
    assert [e.base[0].code_m for e in s.smooth_rtk_code(epochs, 100)] == [10.0] * 4
    alone = [e.rover[0].code_m for e in s.smooth_rtk_code(epochs, 1)]
    assert alone == [20.0 + n for n in noise]
    slipped = epochs[:2] + [epoch(["G01"], slip="G01", code=4.0)]
    assert s.smooth_rtk_code(slipped, 100)[2].rover[0].code_m == 24.0
    with pytest.raises(s.SolveError, match="hatch_window_cap must be at least 1"):
        s.smooth_rtk_code(epochs, 0)


def above(elevation_deg, azimuth_deg):
    """A position at 2e7 m from a base on the equator at longitude zero."""
    el, az = np.radians([elevation_deg, azimuth_deg])
    east, north = np.cos(el) * np.sin(az), np.cos(el) * np.cos(az)
    line = np.array([np.sin(el), east, north])
    return (np.array(EQUATOR) + 2.0e7 * line).tolist()


EQUATOR = [6_378_137.0, 0.0, 0.0]


def test_the_elevation_mask_at_the_base():
    epochs = [
        {"G01": above(9.0, 10.0), "G02": above(50.0, 100.0)},
        {"G01": above(11.0, 10.0), "G02": above(49.0, 100.0)},
    ]
    found = s.apply_rtk_elevation_mask(EQUATOR, epochs, 10.0)
    assert found.kept_sats == [["G02"], ["G01", "G02"]]
    assert found.masked_sats == ["G01"]
    with pytest.raises(s.SolveError, match="mask"):
        s.apply_rtk_elevation_mask(EQUATOR, epochs, 91.0)


def test_the_reference_is_the_highest_satellite_of_all_epochs():
    epochs = [
        {"G01": above(80.0, 0.0), "G02": above(40.0, 90.0), "E05": above(20.0, 0.0)},
        {"G02": above(41.0, 90.0), "G03": above(70.0, 0.0), "E05": above(21.0, 0.0)},
    ]
    assert s.rtk_reference_satellites(EQUATOR, epochs) == {"E": "E05", "G": "G02"}
    both = [epochs[0], epochs[0]]
    assert s.rtk_reference_satellites(EQUATOR, both) == {"E": "E05", "G": "G01"}
    stated = {"E": "E05", "G": "G02"}
    assert (
        s.rtk_reference_satellites(EQUATOR, both, reference_per_system=stated) == stated
    )
    with pytest.raises(s.SolveError, match="more than one system"):
        s.rtk_reference_satellites(EQUATOR, both, reference_satellite="G02")
    with pytest.raises(s.SolveError, match="G03 is not observed throughout"):
        s.rtk_reference_satellites(
            EQUATOR, epochs, reference_per_system={"E": "E05", "G": "G03"}
        )
    with pytest.raises(ValueError, match='states "R", a system without satellites'):
        s.rtk_reference_satellites(
            EQUATOR, both, reference_per_system={**stated, "R": "R01"}
        )


def test_double_differences():
    base = [obs("G01", 1.0, 2.0), obs("G02", 4.0, 8.0), obs("G03", 16.0, 32.0)]
    rover = [obs("G01", 64.0, 3.0), obs("G02", 7.0, 5.0), obs("G04", 1.0, 1.0)]
    pair = s.RtkObservationEpoch(base, rover)
    found = s.rtk_double_differences(pair)
    assert found.references == {"G": "G01"}
    assert found.dropped_sats == ["G03", "G04"]
    (row,) = found.rows
    assert (row.satellite_id, row.reference_satellite_id) == ("G02", "G01")
    assert (row.code_m, row.phase_m) == (3.0 - 63.0, -3.0 - 1.0)

    high = {"G01": 20.0, "G02": 70.0}
    found = s.rtk_double_differences(pair, elevations_deg=high)
    assert found.references == {"G": "G02"}
    assert (found.rows[0].code_m, found.rows[0].phase_m) == (60.0, 4.0)
    stated = s.rtk_double_differences(pair, reference_satellite="G02")
    assert stated.rows == found.rows

    with pytest.raises(ValueError, match="elevations_deg has no effect"):
        s.rtk_double_differences(pair, elevations_deg=high, reference_satellite="G02")
    with pytest.raises(s.SolveError, match="no position or elevation of G02"):
        s.rtk_double_differences(pair, elevations_deg={"G01": 20.0})
    with pytest.raises(s.SolveError, match="1 satellites in common"):
        s.rtk_double_differences(s.RtkObservationEpoch(base[:1], rover))
    with pytest.raises(ValueError, match="base has two observations of G01"):
        s.RtkObservationEpoch([base[0], base[0]], rover)


@pytest.mark.parametrize(
    "call",
    [
        lambda: s.prepare_rtk_cycle_slips([]),
        lambda: s.prepare_dual_rtk_cycle_slips([]),
        lambda: s.smooth_rtk_code([], 10),
        lambda: s.apply_rtk_elevation_mask(EQUATOR, [], 10.0),
        lambda: s.rtk_reference_satellites(EQUATOR, []),
    ],
)
def test_an_empty_arc_is_refused(call):
    with pytest.raises(ValueError, match="epochs must not be empty"):
        call()


def model():
    return s.RtkMeasurementModel(0.3, 0.003, sagnac=False, stochastic="simple")


def antennas(base_up_m, rover_up_m):
    flat = [(0.0, 0.0), (90.0, 0.0)]
    return s.ReceiverAntennaCorrections(
        s.ReceiverAntennaCalibration([0.0, 0.0, base_up_m], flat),
        s.ReceiverAntennaCalibration([0.0, 0.0, rover_up_m], flat),
    )


def fixed_config(**stated):
    return s.RtkFixedConfig(
        [_epoch(BASE, TRUTH.tolist())],
        BASE,
        AMBIGUITY_IDS,
        {sat: sat for sat in AMBIGUITY_IDS},
        {sat: LAMBDA for sat in AMBIGUITY_IDS},
        {sat: 0.0 for sat in AMBIGUITY_IDS},
        model(),
        **stated,
    )


def float_config(**stated):
    epochs = [_epoch(BASE, TRUTH.tolist())]
    return s.RtkFloatConfig(epochs, BASE, AMBIGUITY_IDS, model(), **stated)


def float_baseline(**stated):
    return s.solve_rtk_float(float_config(**stated)).baseline


def fixed_baseline(**stated):
    return s.solve_rtk_fixed(fixed_config(**stated)).fixed_baseline


def moving_baseline(**stated):
    epochs = [_moving_epoch(BASE, TRUTH.tolist())]
    return s.solve_moving_baseline(epochs, model(), **stated)[0].baseline


@pytest.mark.parametrize("solve", [float_baseline, fixed_baseline, moving_baseline])
def test_antenna_corrections_move_the_baseline_to_the_reference_points(solve):
    plain = solve()
    np.testing.assert_allclose(plain, TRUTH, atol=2e-3)
    np.testing.assert_array_equal(
        solve(receiver_antenna_corrections=antennas(0.0, 0.0)), plain
    )
    lat, lon = (
        getattr(s.itrf_to_geodetic(s.ItrfPositionM(*BASE)), name)
        for name in ("lat_rad", "lon_rad")
    )
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    # The observations are those of the phase centers. The reference point of the rover
    # is lower than its phase center, and that of the base moves the other way.
    for base_up, rover_up in ((0.0, 0.1), (0.08, 0.0), (0.08, 0.1)):
        moved = solve(receiver_antenna_corrections=antennas(base_up, rover_up))
        np.testing.assert_allclose(moved - plain, (base_up - rover_up) * up, atol=3e-3)


def test_the_configs_give_their_antenna_corrections():
    stated = antennas(0.08, 0.1)
    for config in (float_config, fixed_config):
        assert config().receiver_antenna_corrections is None
        found = config(receiver_antenna_corrections=stated)
        assert found.receiver_antenna_corrections == stated


def test_a_fixed_solution_gives_its_integers_and_residuals():
    solution = s.solve_rtk_fixed(
        fixed_config(residual_options=s.RtkResidualValidationOptions(5.0, 1))
    )
    assert solution.integer_status == s.IntegerStatus.FIXED
    assert solution.fixed_ambiguities_cycles == {
        "G02": 4,
        "G03": -7,
        "G04": 9,
        "G05": -3,
    }
    for sat, cycles in solution.fixed_ambiguities_cycles.items():
        assert solution.fixed_ambiguities_m[sat] == pytest.approx(cycles * LAMBDA)
    assert solution.free_ambiguities_m == {}
    assert solution.ambiguity_ids == AMBIGUITY_IDS
    assert solution.ambiguity_satellites == {sat: sat for sat in AMBIGUITY_IDS}
    assert solution.iterations >= 1
    assert solution.n_observations == 8
    assert [row.satellite_id for row in solution.residuals] == AMBIGUITY_IDS
    assert max(abs(row.phase_m) for row in solution.residuals) < 1e-3
    rms = np.sqrt(np.mean([row.phase_m**2 for row in solution.residuals]))
    assert solution.phase_rms_m == pytest.approx(rms, abs=1e-12)
    assert solution.weighted_rms_m < 1.0 and solution.code_rms_m < 0.01

    check = solution.residual_validation
    assert (check.threshold_sigma, check.max_exclusions) == (5.0, 1)
    assert check.excluded_sats == [] and check.exclusions == []
    assert s.solve_rtk_fixed(fixed_config()).residual_validation is None

    search = solution.search
    assert search.integer_ratio == solution.integer_ratio
    assert sorted(search.ambiguity_order) == AMBIGUITY_IDS
    covariance = search.ambiguity_covariance_cycles2
    assert covariance.shape == (4, 4)
    float_solution = solution.float_solution
    order = [AMBIGUITY_IDS.index(sat) for sat in search.ambiguity_order]
    np.testing.assert_allclose(
        covariance,
        float_solution.ambiguity_covariance[np.ix_(order, order)] / LAMBDA**2,
        rtol=1e-9,
    )
    for sat, cycles in search.float_ambiguities_cycles.items():
        assert cycles == pytest.approx(
            float_solution.ambiguities_m[sat] / LAMBDA, abs=1e-9
        )
    assert search.ambiguity_offsets_m == {sat: 0.0 for sat in AMBIGUITY_IDS}
    assert not search.partial.enabled and not search.partial.fixed
    np.testing.assert_array_equal(float_solution.baseline, solution.float_baseline)
    assert len(float_solution.residuals) == 4


def test_an_excluded_satellite_is_named_with_its_residual():
    sats = [*AMBIGUITY_IDS, "G06"]
    rover = np.add(BASE, TRUTH)
    position = [2_000_000.0, 14_000_000.0, 22_000_000.0]
    bad = s.RtkSatMeasurement(
        sat="G06",
        sd_ambiguity_id="G06",
        base_code_m=_range_m(position, BASE),
        base_phase_m=_range_m(position, BASE),
        rover_code_m=_range_m(position, rover) + 60.0,
        rover_phase_m=_range_m(position, rover),
        base_tx_pos=position,
        rover_tx_pos=position,
        pos=position,
    )
    reference, *others = (
        _sat_meas(place, sat, cycles, BASE, rover) for sat, place, cycles in SATS
    )
    config = s.RtkFixedConfig(
        [s.RtkEpoch([reference], [*others, bad], dt_s=0.0)],
        BASE,
        sats,
        {sat: sat for sat in sats},
        {sat: LAMBDA for sat in sats},
        {sat: 0.0 for sat in sats},
        model(),
        residual_options=s.RtkResidualValidationOptions(5.0, 1),
    )
    check = s.solve_rtk_fixed(config).residual_validation
    assert check.excluded_sats == ["G06"]
    (outlier,) = check.exclusions
    assert (outlier.satellite_id, outlier.kind, outlier.epoch_index) == (
        "G06",
        "code",
        0,
    )
    assert outlier.normalized_residual == pytest.approx(
        outlier.residual_m / outlier.sigma_m
    )
    assert abs(outlier.normalized_residual) > outlier.threshold_sigma == 5.0


def test_a_moving_epoch_gives_its_whole_solution():
    epochs = [_moving_epoch(BASE, TRUTH.tolist())]
    (epoch_solution,) = s.solve_moving_baseline(epochs, model())
    solution = epoch_solution.solution
    np.testing.assert_array_equal(solution.fixed_baseline, epoch_solution.baseline)
    assert solution.fixed_ambiguities_cycles["G03"] == -7
    assert solution.ambiguity_ids == AMBIGUITY_IDS
    assert solution.fixed_baseline_covariance.shape == (3, 3)
    assert solution.residual_validation is None


def select_sp3(product):
    return s.select_sp3([product], product.epochs_j2000_seconds[0])


ARC = s.RtkRinexArcOptions(max_epochs=30, include_prediction_time=False)


def test_a_baseline_from_files_takes_every_source():
    product, base_obs, rover_obs, base, _ = _wettzell_rinex_inputs()

    def solve(source):
        return s.solve_static_rinex_rtk_baseline(
            source,
            base_obs,
            rover_obs,
            base.tolist(),
            model=_real_arc_model(),
            arc_options=ARC,
            float_options=_real_arc_float_options(),
            fixed_options=_real_arc_fixed_options(),
        ).float_solution.baseline

    plain = solve(product)
    interpolant = s.PreciseEphemerisInterpolant.from_sp3(product)
    for source in (interpolant, function_of(product), select_sp3(product)):
        np.testing.assert_allclose(solve(source), plain, atol=1e-5)


def test_the_arcs_of_files_take_corrected_sources():
    obs_file = s.load_rinex_obs(OBS)

    def arcs(source):
        single = s.build_rinex_rtk_arc(source, obs_file, obs_file)
        dual_arc = s.build_dual_frequency_rinex_rtk_arc(source, obs_file, obs_file)
        return [
            [(e.base_count, e.rover_count) for e in single.epochs],
            [e.observation_count for e in dual_arc.epochs],
        ]

    plain = arcs(nav())
    assert plain[0] and plain[0][0][0] > 4
    for source in ZERO_STORES.values():
        assert arcs(source()) == plain

    def refuse(satellite, t_j2000_s, remainder_s):
        raise Refusal(satellite)

    for build in (s.build_rinex_rtk_arc, s.build_dual_frequency_rinex_rtk_arc):
        with pytest.raises(Refusal):
            build(s.EphemerisFunctionSource(refuse), obs_file, obs_file)
        with pytest.raises(TypeError, match="source must be Sp3, .* not str"):
            build("nav", obs_file, obs_file)
        assert build(source=sp3(), base_obs=obs_file, rover_obs=obs_file).epochs
