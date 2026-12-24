"""Public numerical contract for a sample-backed precise interpolant."""

import math

import numpy as np
import pytest
import sidereon
from _helpers import core_goldens, hex_to_f64

C_M_S = 299_792_458.0
STEP_S = 900
BASE = np.asarray([20_200_000.0, 13_400_000.0, 21_700_000.0])
SLOPE_PER_NODE = np.asarray([12.0, -8.0, 5.0])
CURVE_PER_NODE2 = np.asarray([0.03, -0.02, 0.01])


def _samples():
    rows = []
    for index in range(15):
        position = BASE + SLOPE_PER_NODE * index + CURVE_PER_NODE2 * index * index
        rows.append(
            sidereon.PreciseEphemerisSample.from_instant(
                "G01",
                sidereon.ClockInstant.from_nanos(
                    sidereon.TimeScale.GPST, index * STEP_S * 10**9
                ),
                position.tolist(),
                1.0e-6 + index * 1.0e-10,
            )
        )
    return rows


def _position_at_index(index):
    return BASE + SLOPE_PER_NODE * index + CURVE_PER_NODE2 * index * index


@pytest.mark.parametrize("accuracy", [False, True], ids=["position", "accuracy"])
def test_scalar_sample_epoch_round_trip(accuracy):
    if accuracy:
        unknown = sidereon.Sp3AccuracyValue.unknown()
        variances = [unknown, unknown, unknown]
        sample = sidereon.PreciseEphemerisAccuracySample.new(
            "G01", 900.0, variances, unknown
        )
        rebuilt = sidereon.PreciseEphemerisAccuracySample.from_instant(
            "G01", sample.epoch, variances, unknown
        )
    else:
        position = BASE.tolist()
        sample = sidereon.PreciseEphemerisSample("G01", 900.0, position)
        rebuilt = sidereon.PreciseEphemerisSample.from_instant(
            "G01", sample.epoch, position
        )

    assert (sample.epoch.gps_seconds, rebuilt.epoch_j2000_seconds) == (
        630_764_100.0,
        900.0,
    )
    assert rebuilt.epoch.gps_seconds == sample.epoch.gps_seconds
    assert rebuilt.epoch == sample.epoch


def test_fractional_scalar_sample_epoch_queries_clock_reset():
    samples = [
        sidereon.PreciseEphemerisSample(
            "G01",
            0.1 + index * STEP_S,
            _position_at_index(index).tolist(),
            1.0e-6 + index * 1.0e-10,
            clock_event=index == 7,
        )
        for index in range(17)
    ]
    interpolant = sidereon.PreciseEphemerisInterpolant.from_samples(samples)
    reset = samples[7]
    state = interpolant.position_at_j2000_seconds("G01", reset.epoch_j2000_seconds)
    assert state.clock_s == reset.clock_s
    assert reset.epoch_j2000_seconds == 6300.1


@pytest.mark.parametrize(
    ("first_epoch_ns", "query_s"),
    [(0, 15_300.0), (-14_400 * 10**9, -15_300.0), (125_000_000, 15_300.125)],
)
def test_scalar_sample_epochs_preserve_extrapolation_limit(first_epoch_ns, query_s):
    scalar_samples = []
    exact_samples = []
    for index in range(17):
        epoch_ns = first_epoch_ns + index * STEP_S * 10**9
        position = _position_at_index(index).tolist()
        clock_s = 1.0e-6 + index * 1.0e-10
        scalar_samples.append(
            sidereon.PreciseEphemerisSample("G01", epoch_ns / 10**9, position, clock_s)
        )
        exact_samples.append(
            sidereon.PreciseEphemerisSample.from_instant(
                "G01",
                sidereon.ClockInstant.from_nanos(sidereon.TimeScale.GPST, epoch_ns),
                position,
                clock_s,
            )
        )
    scalar = sidereon.PreciseEphemerisInterpolant.from_samples(scalar_samples)
    exact = sidereon.PreciseEphemerisInterpolant.from_samples(exact_samples)
    for without in (scalar, exact):
        with pytest.raises(sidereon.SolveError, match="epoch out of range"):
            without.position_at_j2000_seconds("G01", query_s)
    scalar, exact = scalar.with_extrapolate(True), exact.with_extrapolate(True)
    expected = exact.position_at_j2000_seconds("G01", query_s)
    actual = scalar.position_at_j2000_seconds("G01", query_s)
    assert actual.position_m.tobytes() == expected.position_m.tobytes()
    assert actual.clock_s == expected.clock_s
    beyond_limit = math.nextafter(query_s, math.copysign(math.inf, query_s))
    with pytest.raises(sidereon.SolveError, match="epoch out of range"):
        scalar.position_at_j2000_seconds("G01", beyond_limit)
    for index, sample in enumerate(scalar_samples):
        assert sample.epoch_j2000_seconds == first_epoch_ns / 10**9 + index * STEP_S


@pytest.mark.parametrize("first_epoch_s", [-646_272_000.1, -14_400.1])
def test_fractional_scalar_sample_extrapolation_limit(first_epoch_s):
    samples = [
        sidereon.PreciseEphemerisSample(
            "G01",
            first_epoch_s + index * STEP_S,
            _position_at_index(index).tolist(),
            1.0e-6 + index * 1.0e-10,
        )
        for index in range(17)
    ]
    interpolant = sidereon.PreciseEphemerisInterpolant.from_samples(samples)
    interpolant = interpolant.with_extrapolate(True)
    limit = first_epoch_s - STEP_S
    assert first_epoch_s - limit == STEP_S
    state = interpolant.position_at_j2000_seconds("G01", limit)
    assert np.isfinite(state.position_m).all()
    assert state.clock_s == samples[0].clock_s
    with pytest.raises(sidereon.SolveError, match="epoch out of range"):
        interpolant.position_at_j2000_seconds("G01", math.nextafter(limit, -math.inf))


def test_precise_interpolant_scalar_batch_and_exact_query_values():
    interpolant = sidereon.PreciseEphemerisInterpolant.from_samples(_samples())
    widened = interpolant.with_interpolation_options(13.0)
    assert interpolant.gap_threshold_factor == 1.5
    assert widened.gap_threshold_factor == 13.0
    assert interpolant.satellites == ["G01"]

    epoch_s = 5.5 * STEP_S
    node_index = epoch_s / STEP_S
    expected_position = _position_at_index(node_index)
    expected_clock = 1.0e-6 + node_index * 1.0e-10
    state = interpolant.position_at_j2000_seconds("G01", epoch_s)
    np.testing.assert_allclose(state.position_m, expected_position, rtol=0.0, atol=2e-8)
    assert state.clock_s == pytest.approx(expected_clock, rel=0.0, abs=1e-16)
    # These public samples carry position and clock only, so no velocity is supplied.
    assert state.velocity_m_s is None

    epochs = np.asarray([epoch_s], dtype=np.float64)
    batch = interpolant.observable_states_at_j2000_s(["G01"], epochs)
    assert batch.statuses == [sidereon.ObservableStateElementStatus.VALID]
    np.testing.assert_allclose(
        batch.positions_ecef_m[0], expected_position, rtol=0.0, atol=2e-8
    )
    assert batch.clocks_s[0] == pytest.approx(expected_clock, rel=0.0, abs=1e-16)
    shared = interpolant.observable_states_at_shared_j2000_s(["G01"], epoch_s)
    np.testing.assert_array_equal(shared.positions_ecef_m, batch.positions_ecef_m)
    np.testing.assert_array_equal(shared.clocks_s, batch.clocks_s)

    query = sidereon.ExactEpochQuery.from_binary_j2000_seconds(epoch_s)
    exact_state = interpolant.position_at_epoch_query("G01", query)
    np.testing.assert_array_equal(exact_state.position_m, state.position_m)
    selected = interpolant.selected_state_at_epoch_query("G01", query, query)
    assert selected is not None
    np.testing.assert_allclose(
        selected.position_ecef_m, expected_position, rtol=0.0, atol=2e-8
    )
    assert selected.clock_s == pytest.approx(expected_clock, rel=0.0, abs=1e-16)
    assert selected.group_delay_s is None
    assert selected.degraded_reason is None
    assert interpolant.transmit_epoch_clock_at_epoch_query("G01", query, query) == (
        pytest.approx(expected_clock, rel=0.0, abs=1e-16),
        None,
    )
    variance = interpolant.ephemeris_variance_at_epoch_query("G01", query, query)
    assert (
        variance.hex() == hex_to_f64(core_goldens()["measurements"]["variance"]).hex()
    )

    # The core's peph2pos term uses the exact query advanced by its 1 ms step.
    after_query = query.checked_add_binary_seconds(0.001)
    after_state = interpolant.position_at_epoch_query("G01", after_query)
    velocity_over_step = (
        np.asarray(after_state.position_m) - np.asarray(exact_state.position_m)
    ) / 0.001
    expected_relativity = (
        -2.0
        * math.fsum(
            float(a * b) for a, b in zip(exact_state.position_m, velocity_over_step)
        )
        / C_M_S
        / C_M_S
    )
    relativity = interpolant.clock_relativity_for_state_at_epoch_query(
        "G01", query, exact_state.position_m
    )
    assert relativity.kind == "term"
    assert relativity.term_s == pytest.approx(expected_relativity, rel=2e-10, abs=1e-25)
