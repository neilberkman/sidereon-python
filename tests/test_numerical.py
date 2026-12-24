"""Numerical state-vector propagation reproduces the engine bit-for-bit.

The fixture ``numerical_propagation.json`` is emitted by the crate's validated
arc test (``SIDEREON_DUMP_FIXTURES=1 cargo test -p sidereon-core --test
numerical_propagation reference_arc``); it carries an initial ECI state, the
integrator options, an output epoch grid, and the engine's reference ephemeris
as IEEE-754 hex bits. The binding propagates the same state with the same
options and must return the identical bits -- a wrapper that diverges is a
wrapper bug, not a new answer.
"""

import json
import os

import numpy as np
import pytest
import sidereon
from _helpers import FIXTURES, hex_to_f64


def _load_fixture():
    with open(os.path.join(FIXTURES, "numerical_propagation.json")) as fh:
        return json.load(fh)


def _propagate(fx):
    opts = fx["options"]
    return sidereon.propagate_state(
        hex_to_f64(fx["epoch_s_hex"]),
        np.asarray([hex_to_f64(h) for h in fx["position_km_hex"]], dtype=np.float64),
        np.asarray([hex_to_f64(h) for h in fx["velocity_km_s_hex"]], dtype=np.float64),
        np.asarray(
            [hex_to_f64(s["time_s_hex"]) for s in fx["samples"]], dtype=np.float64
        ),
        force_model=fx["force_model"],
        integrator=fx["integrator"],
        abs_tol=opts["abs_tol"],
        rel_tol=opts["rel_tol"],
        initial_step_s=opts["initial_step_s"],
        min_step_s=opts["min_step_s"],
        max_step_s=opts["max_step_s"],
        max_steps=opts["max_steps"],
    )


def _force_model(name):
    return {
        "two_body": sidereon.ForceModel.TWO_BODY,
        "two_body_j2": sidereon.ForceModel.TWO_BODY_J2,
    }[name]


def _integrator(name):
    return {
        "dp54": sidereon.Integrator.DP54,
        "rk4": sidereon.Integrator.RK4,
    }[name]


def test_propagation_matches_reference_bits():
    fx = _load_fixture()
    eph = _propagate(fx)

    n = len(fx["samples"])
    assert isinstance(eph.position_km, np.ndarray)
    assert eph.position_km.dtype == np.float64
    assert eph.position_km.shape == (n, 3)
    assert eph.velocity_km_s.shape == (n, 3)
    assert eph.times_s.shape == (n,)
    assert eph.states.shape == (n, 6)
    assert eph.epoch_count == n
    assert len(eph) == n

    for i, sample in enumerate(fx["samples"]):
        expected_pos = [hex_to_f64(h) for h in sample["position_km_hex"]]
        expected_vel = [hex_to_f64(h) for h in sample["velocity_km_s_hex"]]
        assert eph.times_s[i] == hex_to_f64(sample["time_s_hex"])
        for axis in range(3):
            assert eph.position_km[i, axis] == expected_pos[axis]
            assert eph.velocity_km_s[i, axis] == expected_vel[axis]
            # states column layout is [x, y, z, vx, vy, vz].
            assert eph.states[i, axis] == expected_pos[axis]
            assert eph.states[i, axis + 3] == expected_vel[axis]


def test_selector_enums_match_string_aliases():
    fx = _load_fixture()
    opts = fx["options"]
    legacy = _propagate(fx)
    enum_eph = sidereon.propagate_state(
        hex_to_f64(fx["epoch_s_hex"]),
        np.asarray([hex_to_f64(h) for h in fx["position_km_hex"]], dtype=np.float64),
        np.asarray([hex_to_f64(h) for h in fx["velocity_km_s_hex"]], dtype=np.float64),
        np.asarray(
            [hex_to_f64(s["time_s_hex"]) for s in fx["samples"]], dtype=np.float64
        ),
        force_model=_force_model(fx["force_model"]),
        integrator=_integrator(fx["integrator"]),
        abs_tol=opts["abs_tol"],
        rel_tol=opts["rel_tol"],
        initial_step_s=opts["initial_step_s"],
        min_step_s=opts["min_step_s"],
        max_step_s=opts["max_step_s"],
        max_steps=opts["max_steps"],
    )

    assert np.array_equal(enum_eph.position_km, legacy.position_km)
    assert np.array_equal(enum_eph.velocity_km_s, legacy.velocity_km_s)
    assert sidereon.ForceModel.TWO_BODY_J2.label == "two_body_j2"
    assert repr(sidereon.Integrator.DP54) == "Integrator.DP54"


@pytest.mark.parametrize("integrator", ["dp54", sidereon.Integrator.DP54])
def test_explicit_dp54_selects_the_adaptive_54_method(integrator):
    args = (0.0, np.array([7000.0, 0.0, 0.0]), np.array([0.0, 7.5, 0.5]))
    times = np.array([600.0])
    explicit = sidereon.propagate_state(*args, times, integrator=integrator)
    dp54 = sidereon.propagate_state(*args, times, integrator=integrator, method=None)
    assert explicit.states.tobytes() == dp54.states.tobytes()
    automatic = sidereon.propagate_state(*args, times)
    override = sidereon.propagate_state(
        *args, times, integrator=integrator, method=sidereon.IntegrationMethod.AUTOMATIC
    )
    assert override.states.tobytes() == automatic.states.tobytes()
    assert explicit.states.tobytes() != automatic.states.tobytes()


def test_first_sample_is_initial_state():
    fx = _load_fixture()
    eph = _propagate(fx)
    expected_pos = [hex_to_f64(h) for h in fx["position_km_hex"]]
    for axis in range(3):
        assert eph.position_km[0, axis] == expected_pos[axis]


def test_packed_initial_state():
    position = np.zeros(3, dtype=[("value", "f8"), ("tag", "u1")])["value"]
    position[:] = [7000.0, 0.0, 100.0]
    velocity = np.zeros(3, dtype=[("tag", "u1"), ("value", "f8")])["value"]
    velocity[:] = [0.0, 7.5, 0.25]
    times = np.asarray([0.0, 20.0])
    expected = sidereon.propagate_state(0.0, position.copy(), velocity.copy(), times)
    actual = sidereon.propagate_state(0.0, position, velocity, times)
    assert actual.states.tobytes() == expected.states.tobytes()


@pytest.mark.parametrize("stride", [2, -2])
def test_strided_propagation_epochs(stride):
    position = np.array([7000.0, 0.0, 0.0])
    velocity = np.array([0.0, 7.5, 0.5])
    times = np.array([0.0, 999.0, 600.0])[::stride]
    expected = sidereon.propagate_state(times[0], position, velocity, times.copy())
    actual = sidereon.propagate_state(times[0], position, velocity, times)
    assert actual.times_s.tobytes() == expected.times_s.tobytes()
    assert actual.states.tobytes() == expected.states.tobytes()


def test_dp853_returns_its_accepted_steps_without_an_interpolant():
    initial = sidereon.CartesianState(0.0, [7000.0, 0.0, 0.0], [0.0, 7.5, 0.0])
    force = sidereon.ForceModelKind.two_body(398600.4418)
    method = sidereon.IntegrationMethod.DORMAND_PRINCE_853
    dense = sidereon.StatePropagator(
        initial,
        force,
        sidereon.Integrator.DP54,
        sidereon.IntegratorOptions(dense_output=True, method=method),
    )
    plain = sidereon.StatePropagator(
        initial,
        force,
        sidereon.Integrator.DP54,
        sidereon.IntegratorOptions(method=method),
    )
    stepped = dense.propagate_to(300.0)
    assert stepped.dense is None
    ends = [point.epoch_tdb_seconds for point in stepped.points]
    assert len(ends) > 2 and ends == sorted(ends)
    assert (ends[0], ends[-1]) == (0.0, 300.0)
    bare = plain.propagate_to(300.0)
    assert [point.epoch_tdb_seconds for point in bare.points] == [0.0, 300.0]
    end, expected = stepped.final_state, bare.final_state
    assert end.position_km.tobytes() == expected.position_km.tobytes()
    automatic = sidereon.StatePropagator(
        initial,
        force,
        sidereon.Integrator.DP54,
        sidereon.IntegratorOptions(dense_output=True),
    ).propagate_to(300.0)
    assert automatic.dense is None
    assert [point.epoch_tdb_seconds for point in automatic.points] == ends
    context = sidereon.PropagationContext()
    states = dense.ephemeris_with_context([150.0, 300.0], context)
    assert [state.epoch_tdb_seconds for state in states] == [150.0, 300.0]
    assert dense.state_transition_matrix_to_with_context(300.0, context).tobytes() == (
        plain.state_transition_matrix_to_with_context(300.0, context).tobytes()
    )


def test_two_body_circular_returns_to_start():
    # A circular orbit returns to its start after one dynamical period in TT.
    mu = 398600.4418
    r = 7000.0
    v = (mu / r) ** 0.5
    period_tt = 2.0 * np.pi * (r**3 / mu) ** 0.5
    end_tdb = sidereon.tdb_from_tt_j2000_seconds(
        sidereon.tt_from_tdb_j2000_seconds(0.0) + period_tt
    )
    eph = sidereon.propagate_state(
        0.0,
        np.asarray([r, 0.0, 0.0]),
        np.asarray([0.0, v, 0.0]),
        np.asarray([0.0, end_tdb]),
        force_model="two_body",
        integrator="dp54",
        abs_tol=1e-12,
        rel_tol=1e-12,
    )
    assert abs(eph.position_km[1, 0] - r) < 1e-6
    assert abs(eph.position_km[1, 1]) < 1e-6


def test_bad_position_shape_raises():
    with pytest.raises(ValueError):
        sidereon.propagate_state(
            0.0,
            np.asarray([7000.0, 0.0]),  # length 2, not 3
            np.asarray([0.0, 7.5, 0.0]),
            np.asarray([0.0, 60.0]),
        )


def test_empty_times_returns_empty_ephemeris():
    eph = sidereon.propagate_state(
        0.0,
        np.asarray([7000.0, 0.0, 0.0]),
        np.asarray([0.0, 7.5, 0.0]),
        np.asarray([], dtype=np.float64),
    )

    assert eph.epoch_count == 0
    assert len(eph) == 0
    assert eph.times_s.shape == (0,)
    assert eph.position_km.shape == (0, 3)
    assert eph.velocity_km_s.shape == (0, 3)
    assert eph.states.shape == (0, 6)


def test_unknown_force_model_raises():
    with pytest.raises(ValueError):
        sidereon.propagate_state(
            0.0,
            np.asarray([7000.0, 0.0, 0.0]),
            np.asarray([0.0, 7.5, 0.0]),
            np.asarray([0.0, 60.0]),
            force_model="newtonian_soup",
        )
