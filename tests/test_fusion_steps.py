"""The steps of the inertial filter as calls of their own."""

import numpy as np
import pytest
import sidereon as s
from test_ephemeris_sources import ZERO_STORES, Refusal, precise_sources, states_of
from test_solve_limits import config, nav, sp3

FIFTEEN, TWENTY_ONE = s.ErrorStateLayout.FIFTEEN, s.ErrorStateLayout.TWENTY_ONE
OMEGA_RAD_S = 7.292115e-5
FORCE, RATE = [0.3, -0.2, 9.7], [0.01, -0.02, 0.03]


def state(layout=FIFTEEN, variance=4.0):
    nominal = s.NavState(0.0, [6_378_137.0, 0.0, 0.0], [1.0, 2.0, 3.0])
    return s.InsFilterState.from_diagonal(
        nominal, layout, [variance] * (15 if layout == FIFTEEN else 21)
    )


def spec():
    return s.ImuSpec.mems()


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rows(dimension=15):
    """Two correlated rows: the x position and the sum of y position and z velocity."""
    design = np.zeros((2, dimension))
    design[0, 0] = design[1, 1] = design[1, 5] = 1.0
    return np.array([0.5, -0.25]), design, np.array([[1.0, 0.2], [0.2, 2.0]])


def test_a_covariance_of_any_size_is_checked_and_repaired():
    good = np.diag([1.0, 2.0, 3.0, 4.0, 5.0])
    assert s.fusion_covariance_is_psd(good)
    np.testing.assert_array_equal(s.reproject_covariance_psd(good), good)

    # Two dimensions of five have a variance; the others are zero up to rounding.
    factor = np.random.default_rng(1).normal(size=(5, 2))
    rounded = factor @ factor.T
    rounded[0, 1] += 1e-17
    assert np.linalg.eigvalsh(rounded).min() < 0.0
    repaired = s.reproject_covariance_psd(rounded)
    np.testing.assert_array_equal(repaired, repaired.T)
    np.testing.assert_allclose(repaired, rounded, atol=1e-14)
    assert s.fusion_covariance_is_psd(repaired)

    bad = np.diag([1.0, -1.0])
    assert not s.fusion_covariance_is_psd(bad)
    with pytest.raises(ValueError) as caught:
        s.reproject_covariance_psd(bad)
    assert caught.value.detail["kind"] == "non_positive_semidefinite"
    assert not s.fusion_covariance_is_psd(np.array([[1.0, 0.5], [0.0, 1.0]]))
    for call in (s.fusion_covariance_is_psd, s.reproject_covariance_psd):
        with pytest.raises(ValueError, match="covariance.*must not be empty"):
            call(np.zeros((0, 0)))
        with pytest.raises(ValueError, match="covariance must be square"):
            call(np.zeros((2, 3)))


@pytest.mark.parametrize("layout", [FIFTEEN, TWENTY_ONE])
def test_the_error_state_model(layout):
    found = s.linearize_error_state(state().nominal, FORCE, RATE, spec(), 0.5, layout)
    system = found.system_matrix
    n = 15 if layout == FIFTEEN else 21
    assert system.shape == (n, n)
    turn = s.NavState(0.0, [6_378_137.0, 0.0, 0.0], [0.0] * 3).attitude_body_to_ecef
    force = np.asarray(turn).reshape(3, 3) @ FORCE
    np.testing.assert_allclose(found.specific_force_ecef_mps2, force, rtol=1e-14)
    np.testing.assert_array_equal(system[0:3, 3:6], np.eye(3))
    np.testing.assert_allclose(
        system[3:6, 3:6], -2.0 * skew([0, 0, OMEGA_RAD_S]), rtol=1e-5
    )
    np.testing.assert_allclose(np.abs(system[3:6, 6:9]), np.abs(skew(force)))

    step = system * 0.5
    transition = np.eye(n) + step + step @ step / 2.0
    np.testing.assert_allclose(found.transition_matrix, transition, atol=1e-15)
    np.testing.assert_array_equal(
        s.error_state_transition_matrix(system, 0.5), found.transition_matrix
    )
    noise = found.process_noise
    np.testing.assert_array_equal(
        s.error_state_process_noise(spec(), 0.5, layout), noise
    )
    np.testing.assert_allclose(
        noise[3, 3], spec().accel_vrw_mps_sqrt_s ** 2 * 0.5, rtol=1e-12
    )
    assert found.dt_s == 0.5

    before = state(layout).covariance
    np.testing.assert_allclose(
        s.predict_error_state_covariance(before, transition, noise),
        transition @ before @ transition.T + noise,
        rtol=1e-12,
        atol=1e-12,
    )


def test_the_axes_of_the_unit_turn_its_biases():
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    arguments = state().nominal, FORCE, RATE, spec(), 0.5, FIFTEEN
    plain = s.linearize_error_state(*arguments).system_matrix
    turned = s.linearize_error_state(*arguments, imu_to_body_dcm=turn).system_matrix
    np.testing.assert_allclose(turned[3:6, 9:12], plain[3:6, 9:12] @ turn, atol=1e-15)
    with pytest.raises(ValueError):
        s.linearize_error_state(*arguments, imu_to_body_dcm=2.0 * turn)


def test_a_correction_with_stated_rows():
    before = state()
    innovation, design, noise = rows()
    after, report = s.ekf_correct(before, innovation, design, noise)
    prior = before.covariance
    innovation_covariance = design @ prior @ design.T + noise
    gain = prior @ design.T @ np.linalg.inv(innovation_covariance)
    assert report.applied and report.accepted_rows == 2
    np.testing.assert_allclose(report.innovation_covariance, innovation_covariance)
    np.testing.assert_allclose(report.kalman_gain, gain, atol=1e-14)
    np.testing.assert_allclose(report.dx, gain @ innovation, atol=1e-14)
    assert report.normalized_innovation_squared == pytest.approx(
        innovation @ np.linalg.solve(innovation_covariance, innovation)
    )
    left = np.eye(15) - gain @ design
    joseph = left @ prior @ left.T + gain @ noise @ gain.T
    np.testing.assert_allclose(after.covariance, joseph, atol=1e-13)
    np.testing.assert_allclose(
        s.joseph_covariance_update(prior, design, gain, noise), joseph, atol=1e-13
    )
    moved = np.subtract(after.nominal.position_ecef_m, before.nominal.position_ecef_m)
    np.testing.assert_allclose(np.abs(moved), np.abs(report.dx[:3]), atol=1e-8)
    np.testing.assert_array_equal(before.covariance, prior)

    # The rows are linear, so the unscented update gives the same.
    unscented, unscented_report = s.ukf_correct(before, innovation, design, noise)
    np.testing.assert_allclose(unscented_report.dx, report.dx, atol=1e-9)
    np.testing.assert_allclose(unscented.covariance, after.covariance, atol=1e-9)

    applied = s.apply_error_state(before.nominal, report.dx, FIFTEEN)
    np.testing.assert_array_equal(
        applied.position_ecef_m, after.nominal.position_ecef_m
    )
    np.testing.assert_array_equal(
        applied.velocity_ecef_mps, after.nominal.velocity_ecef_mps
    )


@pytest.mark.parametrize(
    "correct,options",
    [(s.ekf_correct, s.EkfUpdateOptions), (s.ukf_correct, s.UkfUpdateOptions)],
)
def test_a_refused_correction_leaves_the_state(correct, options):
    before = state()
    innovation, design, noise = rows()
    after, report = correct(
        before,
        innovation * 1e3,
        design,
        noise,
        options(joint_innovation_gate_probability=0.01),
    )
    assert not report.applied
    np.testing.assert_array_equal(after.covariance, before.covariance)
    np.testing.assert_array_equal(
        after.nominal.position_ecef_m, before.nominal.position_ecef_m
    )
    for bad in (
        ([], np.zeros((0, 15)), np.zeros((0, 0))),
        (innovation, design[:, :14], noise),
        (innovation, design, np.zeros((2, 2))),
        ([np.nan, 0.0], design, noise),
    ):
        with pytest.raises(ValueError):
            correct(before, *bad)


def test_scale_factors_are_part_of_the_filter_state():
    before = state(TWENTY_ONE)
    np.testing.assert_array_equal(before.accel_scale_factor, np.zeros(3))
    design = np.zeros((2, 21))
    design[0, 15] = design[1, 20] = 1.0
    after, report = s.ekf_correct(before, [1e-3, 2e-3], design, np.eye(2))
    np.testing.assert_allclose(np.abs(after.accel_scale_factor), [8e-4, 0, 0])
    np.testing.assert_allclose(np.abs(after.gyro_scale_factor), [0, 0, 1.6e-3])
    with pytest.raises(ValueError):
        s.apply_error_state(before.nominal, report.dx, TWENTY_ONE)


def filter_at_station():
    epoch = config()
    nominal = s.NavState(epoch.t_rx_j2000_s, epoch.initial_guess[:3], [0.0] * 3)
    start = s.InsFilterState.from_diagonal(nominal, FIFTEEN, [100.0] * 15)
    return s.InertialFilter(start, spec())


def tight_epoch():
    observations = [
        s.TightGnssObservation(row.satellite_id, row.pseudorange_m, 25.0)
        for row in config().observations
    ]
    return s.TightGnssEpoch(config().t_rx_j2000_s, observations)


def recorded(source):
    found = filter_at_station()
    history = s.FusionRtsHistoryBuilder.from_filter(found)
    found.update_tight_recorded(source, tight_epoch(), history)
    return found


def updated(source):
    found = filter_at_station()
    assert found.update_tight(source, tight_epoch()).applied
    return found


def synchronized(source):
    found = filter_at_station()
    found.configure_time_sync_history(s.TimeSyncHistoryConfig(8, 4))
    found.update_tight_time_sync(source, tight_epoch())
    return found


@pytest.mark.parametrize("update", [updated, recorded, synchronized])
def test_a_tight_update_takes_every_source(update):
    def position(source):
        return update(source).state.nominal.position_ecef_m

    precise = position(sp3())
    assert np.linalg.norm(np.subtract(precise, config().initial_guess[:3])) > 1e-3
    for kind, source in precise_sources().items():
        np.testing.assert_allclose(position(source), precise, atol=1e-4, err_msg=kind)
    broadcast = position(nav())
    for kind, source in ZERO_STORES.items():
        np.testing.assert_allclose(
            position(source()), broadcast, atol=1e-6, err_msg=kind
        )
    with pytest.raises(TypeError, match="source must be Sp3, .* not str"):
        update("nav")


@pytest.mark.parametrize("wrapped", [False, True])
def test_an_exception_of_the_function_leaves_the_filter(wrapped):
    known, seen = states_of(sp3()), []

    def failing(satellite, t_j2000_s, remainder_s):
        seen.append(satellite)
        if len(set(seen)) > 3:
            raise Refusal(satellite)
        return known(satellite, t_j2000_s, remainder_s)

    source = s.EphemerisFunctionSource(failing, time_scale=s.TimeScale.GPST)
    if wrapped:
        source = s.IonosphereSetSource(
            source, s.BroadcastIonosphere(gps=s.SppKlobucharCoeffs.GPS_2004_01_01)
        )
    found = filter_at_station()
    found.configure_time_sync_history(s.TimeSyncHistoryConfig(8, 4))
    history = s.FusionRtsHistoryBuilder.from_filter(found)
    before = found.encode_state()
    for call in (
        lambda: found.update_tight(source, tight_epoch()),
        lambda: found.update_tight_recorded(source, tight_epoch(), history),
        lambda: found.update_tight_time_sync(source, tight_epoch()),
    ):
        seen.clear()
        with pytest.raises(Refusal):
            call()
        assert found.encode_state() == before
