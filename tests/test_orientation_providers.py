"""Earth orientation at stated time scales and from providers of the caller."""

import math
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import sidereon as s

PERMISSIVE = s.ValidityMode.PERMISSIVE
POLE = s.PolarMotion.from_arcseconds(0.1, 0.4)
EPOCH = s.Instant.from_utc(2024, 1, 4)
TDB = s.CalendarDateTime(s.TimeScale.TDB, 2024, 1, 4).to_instant().to_j2000_seconds()
FAR = s.Instant.from_utc(2100, 1, 1)
FAR_TDB = 3_155_760_000.0
POSITION = [7000.0, -1200.0, 3400.0]
VELOCITY = [1.0, 7.0, 0.5]


def _orientation(epoch_tdb_seconds):
    """The orientation of the constant provider, by a function."""
    return s.TdbEarthOrientationProvider(POLE).orientation_at_tdb_seconds(
        epoch_tdb_seconds
    )


def test_orientation_at_time_scales():
    orientation = s.EarthOrientation.from_time_scales(EPOCH, POLE)
    assert orientation.ut1_degraded() is None
    pole = orientation.polar_motion()
    assert (pole.xp_rad, pole.yp_rad) == (POLE.xp_rad, POLE.yp_rad)
    assert orientation.time_scales().tt_fraction == EPOCH.tt_fraction
    matrix = orientation.gcrf_to_itrf_matrix()
    np.testing.assert_allclose(
        matrix, s.gcrs_to_itrs_matrix(EPOCH, polar_motion=POLE), atol=1e-14
    )
    fixed = orientation.gcrf_to_itrf_position_km(POSITION)
    np.testing.assert_allclose(fixed, matrix @ POSITION, atol=1e-9)
    np.testing.assert_allclose(
        orientation.itrf_to_gcrf_position_km(fixed), POSITION, atol=1e-9
    )
    position, velocity = orientation.gcrf_to_itrf_state_km(POSITION, VELOCITY)
    assert position == pytest.approx(fixed, abs=1e-9)
    back = orientation.itrf_to_gcrf_state_km(position, velocity)
    np.testing.assert_allclose(back[0], POSITION, atol=1e-9)
    np.testing.assert_allclose(back[1], VELOCITY, atol=1e-12)
    # The velocity is that seen from the turning Earth.
    turning = np.cross([0.0, 0.0, 7.292115e-5], fixed)
    np.testing.assert_allclose(velocity, matrix @ VELOCITY - turning, atol=1e-6)


def test_orientation_outside_the_ut1_table():
    with pytest.raises(s.SidereonError):
        s.EarthOrientation.from_time_scales(FAR)
    far = s.EarthOrientation.from_time_scales(FAR, validity=PERMISSIVE)
    assert far.ut1_degraded() == "after_coverage"
    strict = s.TdbEarthOrientationProvider()
    with pytest.raises(s.SidereonError):
        strict.orientation_at_tdb_seconds(FAR_TDB)
    permissive = s.TdbEarthOrientationProvider(validity=PERMISSIVE)
    assert permissive.orientation_at_tdb_seconds(FAR_TDB).ut1_degraded() == (
        "after_coverage"
    )


def test_constant_polar_motion():
    provider = s.TdbEarthOrientationProvider(POLE)
    assert provider.polar_motion.yp_rad == POLE.yp_rad
    assert provider == s.TdbEarthOrientationProvider(POLE)
    assert provider != s.TdbEarthOrientationProvider()
    for epoch in (TDB, TDB + 86400.0):
        pole = provider.orientation_at_tdb_seconds(epoch).polar_motion()
        assert (pole.xp_rad, pole.yp_rad) == (POLE.xp_rad, POLE.yp_rad)


def test_function_provider():
    provider = s.EarthOrientationFunctionProvider(_orientation)
    assert provider.orientation is _orientation
    assert np.array_equal(
        provider.orientation_at_tdb_seconds(TDB).gcrf_to_itrf_matrix(),
        _orientation(TDB).gcrf_to_itrf_matrix(),
    )

    def fail(epoch_tdb_seconds):
        raise KeyError(epoch_tdb_seconds)

    with pytest.raises(KeyError):
        s.EarthOrientationFunctionProvider(fail).orientation_at_tdb_seconds(TDB)
    with pytest.raises(TypeError, match="must return an EarthOrientation"):
        s.EarthOrientationFunctionProvider(math.cos).orientation_at_tdb_seconds(TDB)
    with pytest.raises(TypeError, match="callable"):
        s.EarthOrientationFunctionProvider(POLE)

    def far(epoch_tdb_seconds):
        return s.EarthOrientation.from_time_scales(FAR, validity=PERMISSIVE)

    with pytest.raises(s.SidereonError):
        s.EarthOrientationFunctionProvider(far).orientation_at_tdb_seconds(TDB)
    accepted = s.EarthOrientationFunctionProvider(far, validity=PERMISSIVE)
    assert accepted.orientation_at_tdb_seconds(TDB).ut1_degraded() == "after_coverage"


def _propagated(provider):
    context = s.PropagationContext().with_body_fixed_frame_provider(provider)
    force = s.ForceModelKind.composite(
        s.ForceModelComponents(
            two_body_mu_km3_s2=398600.4418,
            spherical_harmonic_max_degree=4,
            spherical_harmonic_max_order=4,
        )
    )
    propagator = s.StatePropagator(
        s.CartesianState(TDB, POSITION, VELOCITY), force, s.Integrator.DP54
    )
    (state,) = propagator.ephemeris_with_context([TDB + 600.0], context)
    return state.position_km


def test_propagation_with_each_provider():
    constant = _propagated(s.TdbEarthOrientationProvider(POLE))
    given = _propagated(s.EarthOrientationFunctionProvider(_orientation))
    assert np.array_equal(given, constant)
    assert not np.array_equal(_propagated(s.TdbEarthOrientationProvider()), constant)

    def fail(epoch_tdb_seconds):
        raise KeyError(epoch_tdb_seconds)

    with pytest.raises(KeyError):
        _propagated(s.EarthOrientationFunctionProvider(fail))
    with pytest.raises(TypeError, match="EarthOrientationFunctionProvider"):
        s.PropagationContext().with_body_fixed_frame_provider(_orientation)


def test_a_function_is_refused_where_its_exception_could_not_be_raised():
    context = s.PropagationContext().with_body_fixed_frame_provider(
        s.EarthOrientationFunctionProvider(_orientation)
    )
    with pytest.raises(ValueError, match="EarthOrientationFunctionProvider"):
        s.OrbitFitOptions(propagation_context=context)
    constant = s.PropagationContext().with_body_fixed_frame_provider(
        s.TdbEarthOrientationProvider(POLE)
    )
    assert s.OrbitFitOptions(propagation_context=constant) is not None


def test_each_call_raises_the_exception_of_its_own_thread():
    def fail(epoch_tdb_seconds):
        raise KeyError(threading.get_ident())

    provider = s.EarthOrientationFunctionProvider(fail)
    context = s.PropagationContext().with_body_fixed_frame_provider(provider)
    drag = s.DragParameters.from_area_mass(2.2, 10.0, 500.0)
    barrier = threading.Barrier(4)

    def run(_):
        barrier.wait()
        found = []
        for _ in range(100):
            with pytest.raises(KeyError) as caught:
                s.estimate_decay_with_context(
                    TDB, [6678.0, 0.0, 0.0], [0.0, 7.7, 0.0], drag, context
                )
            found.append(caught.value.args[0] == threading.get_ident())
        return all(found)

    with ThreadPoolExecutor(4) as pool:
        assert all(pool.map(run, range(4)))


def test_the_context_records_a_departure_that_a_function_reports():
    given = s.EarthOrientationFunctionProvider(
        lambda _: s.EarthOrientation.from_time_scales(FAR, validity=PERMISSIVE),
        validity=PERMISSIVE,
    )
    context = s.PropagationContext().with_body_fixed_frame_provider(given)
    force = s.SolidEarthPoleTideGravity()
    state = s.CartesianState(TDB, POSITION, VELOCITY)
    assert context.ut1_departure() is None
    force.acceleration(state, context)
    assert context.ut1_departure() == "after_coverage"
