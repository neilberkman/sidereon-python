"""A call that does not state an option gets the value of the engine."""

import inspect

import numpy as np
import pytest
import sidereon as s

POSITIONS = np.array([[7000.0, 100.0, 200.0], [-3000.0, 6500.0, 1500.0]])
VELOCITIES = np.array([[-0.5, 7.3, 1.0], [-6.0, -3.0, 2.5]])
EPOCHS = np.array([1_600_000_000_000_000, 1_600_003_600_000_000], dtype=np.int64)


def default_of(function, name):
    return inspect.signature(function).parameters[name].default


def test_signatures_show_the_values():
    assert default_of(s.bounded_ils_search, "ratio_threshold") == 3.0
    assert default_of(s.RtkFixedOptions, "max_iterations") == 10
    assert default_of(s.find_moon_transits, "step_seconds") == 300.0
    assert default_of(s.Sp3MergeOptions, "clock_min_common") == 5
    assert default_of(s.TleFitMetadata, "classification") == "U"
    assert default_of(s.propagate_state, "abs_tol") == 1e-9


def test_frame_transforms_use_the_matrices_of_their_inverse():
    itrs = s.gcrs_to_itrs(POSITIONS, EPOCHS)
    stated = s.gcrs_to_itrs(POSITIONS, EPOCHS, skyfield_compat=False)
    assert itrs.tobytes() == stated.tobytes()
    states = s.teme_to_gcrs(POSITIONS, VELOCITIES, EPOCHS)
    stated = s.teme_to_gcrs(POSITIONS, VELOCITIES, EPOCHS, skyfield_compat=False)
    assert states.position_km.tobytes() == stated.position_km.tobytes()
    assert states.velocity_km_s.tobytes() == stated.velocity_km_s.tobytes()
    skyfield = s.gcrs_to_itrs(POSITIONS, EPOCHS, skyfield_compat=True)
    np.testing.assert_allclose(itrs, skyfield, rtol=0, atol=1e-9)


def test_collision_probability_integrates_the_circle():
    covariance = np.diag([0.01, 0.02, 0.03])
    first = s.ConjunctionState(
        np.array([7000.0, 0.0, 0.0]), np.array([0.0, 7.5, 0.0]), covariance
    )
    second = s.ConjunctionState(
        np.array([7000.1, 0.0, 0.05]), np.array([0.0, 0.0, 7.5]), covariance
    )
    omitted = s.collision_probability(first, second, 0.02).pc
    stated = s.collision_probability(first, second, 0.02, s.PcMethod.ALFANO_2005).pc
    square = s.collision_probability(
        first, second, 0.02, s.PcMethod.FOSTER_EQUAL_AREA
    ).pc
    assert omitted == stated
    assert omitted != square


def test_estimator_selection_is_exactly_the_stated_one():
    names = ("adev", "overlapping_adev", "mdev", "hdev", "tdev")

    def flags(selection):
        return {name: getattr(selection, name) for name in names}

    assert flags(s.AllanEstimatorSet()) == flags(s.AllanEstimatorSet.standard())
    assert flags(s.AllanEstimatorSet(mdev=True)) == {
        name: name == "mdev" for name in names
    }
    assert flags(s.AllanEstimatorSet(adev=False)) == flags(s.AllanEstimatorSet.none())


def test_a_constructor_and_default_agree():
    assert s.PppTecConfig() == s.PppTecConfig.default()
    assert s.PppTecConfig().earth_radius_m == 6_371_000.0


def test_dense_output_does_not_change_the_state():
    def propagator(**options):
        return s.StatePropagator(
            s.CartesianState(0.0, [7000.0, 0.0, 0.0], [0.0, 7.5, 0.5]),
            s.ForceModelKind.two_body(398600.4418),
            s.Integrator.DP54,
            s.IntegratorOptions(**options),
        ).propagate_to(3600.0)

    plain = propagator()
    dense = propagator(dense_output=True)
    assert s.IntegratorOptions(dense_output=True).method == (
        s.IntegrationMethod.AUTOMATIC
    )
    for name in ("position_km", "velocity_km_s"):
        with_output, without = (
            getattr(result.final_state, name) for result in (dense, plain)
        )
        assert with_output.tobytes() == without.tobytes()
    stated = propagator(dense_output=True, method=s.IntegrationMethod.DORMAND_PRINCE_54)
    assert stated.dense is not None


def test_ionosphere_free_arc_corrects_the_troposphere():
    assert s.RtkIonosphereFreeArcConfig([6378137.0, 0.0, 0.0]).apply_troposphere
    assert not s.RtkIonosphereFreeArcConfig(
        [6378137.0, 0.0, 0.0], apply_troposphere=False
    ).apply_troposphere


@pytest.mark.parametrize("method", ["visible_mask", "access_counts"])
def test_coverage_threshold_must_be_finite(method):
    tle = s.Tle(
        "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993",
        "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106",
    )
    grid = s.coverage_look_angles([tle], [s.GroundStation(0.0, 0.0)], int(EPOCHS[0]))
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError):
        getattr(grid, method)(float("nan"))
