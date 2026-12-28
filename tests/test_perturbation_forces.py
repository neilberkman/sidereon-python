"""Single forces, the derivative of a state and difference quotients."""

import math

import numpy as np
import pytest
import sidereon as s

TDB = 757339269.184
STATE = s.CartesianState(TDB, [6800.0, 1500.0, 2100.0], [-1.2, 6.9, 2.4])
CONTEXT = s.PropagationContext().with_body_fixed_frame_provider(
    s.TdbEarthOrientationProvider(s.PolarMotion(1e-6, 2e-6))
)
FORCES = (
    s.ZonalGravity(),
    s.ThirdBodyGravity(),
    s.SchwarzschildRelativity(),
    s.SolidEarthTideGravity(),
    s.SolidEarthPoleTideGravity(),
)


def test_components_of_single_forces_are_those_of_the_switches():
    switched = s.ForceModelComponents(
        zonal_max_degree=6,
        third_body=True,
        solid_earth_tide=True,
        solid_earth_pole_tide=True,
        relativity=True,
    )
    single = (
        s.ForceModelComponents.empty()
        .with_zonal(FORCES[0])
        .with_third_body(FORCES[1])
        .with_relativity(FORCES[2])
        .with_solid_earth_tide(FORCES[3])
        .with_solid_earth_pole_tide(FORCES[4])
    )
    kinds = [s.ForceModelKind.composite(parts) for parts in (switched, single)]
    first, second = (s.state_derivative(kind, STATE, CONTEXT) for kind in kinds)
    assert first.velocity_rate_km_s2 == second.velocity_rate_km_s2
    parts = [force.acceleration(STATE, CONTEXT) for force in FORCES]
    np.testing.assert_allclose(
        np.sum(parts, axis=0), first.velocity_rate_km_s2, rtol=1e-12
    )


def test_zonal_gravity():
    only = s.ZonalGravity([2]).acceleration(STATE)
    without = s.ZonalGravity([3, 4, 5, 6])
    assert without.degrees == [3, 4, 5, 6]
    np.testing.assert_allclose(
        np.add(only, without.acceleration(STATE)),
        s.ZonalGravity().acceleration(STATE),
        rtol=1e-12,
    )
    double = s.ZonalGravity([2], j2=2 * s.ZonalGravity().coefficients[0])
    np.testing.assert_allclose(double.acceleration(STATE), np.multiply(only, 2))
    for refused in (
        lambda: s.ZonalGravity([]),
        lambda: s.ZonalGravity([7]),
        lambda: s.ZonalGravity([3], j2=1e-3),
        lambda: s.ZonalGravity([3], tide_system=s.TideSystem.ZERO_TIDE),
    ):
        with pytest.raises(ValueError):
            refused()


def test_third_bodies():
    sun, moon = s.ThirdBodyGravity(moon=False), s.ThirdBodyGravity(sun=False)
    assert (sun.sun, sun.moon, moon.sun, moon.moon) == (True, False, False, True)
    np.testing.assert_allclose(
        np.add(sun.acceleration(STATE), moon.acceleration(STATE)),
        s.ThirdBodyGravity().acceleration(STATE),
        rtol=1e-12,
    )
    with pytest.raises(ValueError):
        s.ThirdBodyGravity(sun=False, moon=False)
    with pytest.raises(ValueError, match="gm_sun_km3_s2"):
        s.ThirdBodyGravity(sun=False, gm_sun_km3_s2=1.0)


def test_relativity_scales_with_the_speed_of_light():
    plain = s.SchwarzschildRelativity()
    slow = s.SchwarzschildRelativity(c_km_s=plain.c_km_s / 2)
    np.testing.assert_allclose(
        slow.acceleration(STATE), np.multiply(plain.acceleration(STATE), 4)
    )


def test_tide_coefficients():
    tide = s.SolidEarthTideGravity(frequency_dependent=False)
    distance = 384400.0
    pole = [0.0, 0.0, distance]
    corrections = tide.coefficient_corrections_for_body_fixed_bodies(
        [0.0, 0.0, 149597870.7], pole
    )
    by_degree = {(one.degree, one.order): one for one in corrections}
    assert len(by_degree) == 10
    # IERS Conventions (2010), equation 6.6, for a Moon over the pole, where the
    # normalized Legendre function of degree 3 is the root of 7.
    scale = tide.gm_moon_km3_s2 / tide.mu_earth_km3_s2
    expected = 0.093 / 7 * scale * (tide.reference_radius_km / distance) ** 4
    assert by_degree[3, 0].c == pytest.approx(expected * math.sqrt(7), rel=1e-6)
    assert by_degree[2, 2].c == pytest.approx(0.0, abs=1e-20)

    zero = s.SolidEarthTideGravity(
        frequency_dependent=False, tide_system=s.TideSystem.ZERO_TIDE
    ).coefficient_corrections_for_body_fixed_bodies([0.0, 0.0, 149597870.7], pole)
    # Equation 6.14, the permanent part.
    permanent = 4.4228e-8 * 0.31460 * 0.30190
    assert abs(zero[0].c - corrections[0].c) == pytest.approx(permanent, rel=1e-6)

    at_epoch = [
        s.SolidEarthTideGravity(
            frequency_dependent=dependent
        ).coefficient_corrections_at_epoch(TDB, CONTEXT)
        for dependent in (False, True)
    ]
    differs = [one != other for one, other in zip(*at_epoch)]
    assert differs[:3] == [True] * 3
    assert not any(differs[3:])
    with pytest.raises(s.SidereonError):
        tide.coefficient_corrections_at_epoch(TDB, s.PropagationContext())


def test_the_pole_tide():
    orientation = s.TdbEarthOrientationProvider(
        s.PolarMotion(1e-6, 2e-6)
    ).orientation_at_tdb_seconds(TDB)
    correction = s.SolidEarthPoleTideGravity().coefficient_correction(
        orientation.time_scales(), orientation.polar_motion()
    )
    assert (correction.degree, correction.order) == (2, 1)
    assert 0 < abs(correction.c) < 1e-8


def test_state_derivative():
    derivative = s.state_derivative(s.ForceModel.TWO_BODY, STATE)
    assert derivative.position_rate_km_s == pytest.approx([-1.2, 6.9, 2.4], abs=0)
    assert derivative.velocity_rate_km_s2 == s.ForceModel.TWO_BODY.acceleration(STATE)
    with pytest.raises(TypeError):
        s.state_derivative("two_body", STATE)
    with pytest.raises(s.SidereonError):
        s.state_derivative(FORCES[3], STATE)


def test_difference_quotients():
    body = s.ForceModel.TWO_BODY
    exact = body.acceleration_partials([], STATE)
    of_model = s.difference_quotient_partials(body, STATE)
    of_function = s.difference_quotient_partials(body.acceleration, STATE)
    assert of_function == of_model
    np.testing.assert_allclose(of_model.wrt_position, exact.wrt_position, rtol=1e-6)
    drag = s.difference_quotient_partials(
        lambda state: [-0.5 * rate for rate in state.velocity_km_s], STATE
    )
    np.testing.assert_allclose(drag.wrt_velocity, -0.5 * np.eye(3), atol=1e-9)

    def fail(state):
        raise KeyError("function")

    with pytest.raises(KeyError, match="function"):
        s.difference_quotient_partials(fail, STATE)
    with pytest.raises(ValueError, match="context"):
        s.difference_quotient_partials(body.acceleration, STATE, context=CONTEXT)
    with pytest.raises(ValueError, match="parameters"):
        s.difference_quotient_partials(body.acceleration, STATE, parameters=[])
    with pytest.raises(TypeError):
        s.difference_quotient_partials("two_body", STATE)


def test_difference_quotients_at_stated_parameters():
    force = s.EmpiricalRtnAcceleration().with_term(
        s.RtnAxis.RADIAL, s.EmpiricalHarmonic.CONSTANT, 1e-9
    )
    values = [parameter.value for parameter in force.parameters()]
    first = s.difference_quotient_partials(force, STATE)
    assert first == s.difference_quotient_partials(force, STATE, parameters=values)
    twice = s.difference_quotient_partials(
        force, STATE, parameters=[2 * value for value in values]
    )
    np.testing.assert_allclose(
        twice.wrt_position, np.multiply(first.wrt_position, 2), rtol=1e-6, atol=1e-20
    )


def test_propagate_state_takes_a_context():
    kind = s.ForceModelKind.composite(
        s.ForceModelComponents(
            two_body_mu_km3_s2=398600.4418,
            spherical_harmonic_max_degree=4,
            spherical_harmonic_max_order=4,
            solid_earth_tide=True,
        )
    )
    times = np.array([TDB + 600.0])

    def run(context):
        return s.propagate_state(
            TDB,
            np.array(STATE.position_km),
            np.array(STATE.velocity_km_s),
            times,
            force_model=kind,
            context=context,
        )

    states = s.StatePropagator(STATE, kind, s.Integrator.DP54).ephemeris_with_context(
        list(times), CONTEXT
    )
    np.testing.assert_allclose(run(CONTEXT).position_km[0], states[0].position_km)
    with pytest.raises(s.SidereonError):
        run(None)

    def fail(epoch):
        raise KeyError("orientation")

    given = s.EarthOrientationFunctionProvider(fail)
    with pytest.raises(KeyError, match="orientation"):
        run(s.PropagationContext().with_body_fixed_frame_provider(given))


def test_albedo_and_emissivity():
    model = s.EarthRadiationPressure(1.3, 0.01)
    # Over the equator, 0.34 - 0.29 / 2 and 0.68 + 0.18 / 2 at every season.
    assert model.albedo_emissivity(TDB, 0.0) == pytest.approx((0.195, 0.77))
    albedo, emissivity = model.albedo_emissivity(TDB, math.pi / 2)
    assert (albedo, emissivity) == pytest.approx((0.63, 0.5), abs=0.11)
    with pytest.raises(s.SidereonError):
        model.albedo_emissivity(TDB, 2.0)
