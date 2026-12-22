"""Two-body conversions, initial orbits and Lambert transfers match the engine.

`scripts/core_goldens` writes the engine's results for the same inputs to the
`two_body` section of `fixtures/core_goldens.json`; every value is compared by
its bits.
"""

import math

import numpy as np
import pytest
import sidereon
from _helpers import core_goldens, hex_to_f64

MU = 398600.4418
RE = 6378.1363
GOLDEN = core_goldens()["two_body"]
STATES = GOLDEN["states"]
ANOMALIES = GOLDEN["anomalies"]
CLASSICAL = (
    "p",
    "a",
    "ecc",
    "incl",
    "raan",
    "argp",
    "nu",
    "arglat",
    "truelon",
    "lonper",
)


def _floats(values):
    return np.array([hex_to_f64(value) for value in values], dtype=np.float64)


def _assert_bits(actual, expected):
    actual = np.atleast_1d(np.asarray(actual, dtype=np.float64))
    if isinstance(expected, str):
        expected = [expected]
    np.testing.assert_array_equal(
        actual.view(np.uint64), _floats(expected).view(np.uint64)
    )


def _assert_state(actual, expected):
    _assert_bits(actual[0], expected["r_km"])
    _assert_bits(actual[1], expected["v_km_s"])


def _assert_classical(actual, expected):
    for field in CLASSICAL:
        value = getattr(actual, field)
        if expected[field] is None:
            assert math.isnan(value), field
        else:
            _assert_bits(value, expected[field])


def _assert_equinoctial(actual, expected):
    fields = ("a", "h", "k", "p", "q", "lambda_")
    _assert_bits([getattr(actual, field) for field in fields], expected)


def _assert_modified(actual, expected):
    fields = ("p", "f", "g", "h", "k", "l")
    _assert_bits([getattr(actual, field) for field in fields], expected)


@pytest.mark.parametrize("label", sorted(STATES))
def test_element_conversions_match_engine_bits(label):
    golden = STATES[label]
    r = _floats(golden["state"]["r_km"])
    v = _floats(golden["state"]["v_km_s"])

    coe = sidereon.rv2coe(r, v, MU)
    _assert_classical(coe, golden["rv2coe"])
    _assert_state(sidereon.coe2rv(coe, MU), golden["coe2rv"])
    _assert_classical(
        sidereon.propagate_kepler(coe, MU, 1234.5), golden["propagate_kepler"]
    )

    eq = sidereon.rv2eq(r, v, MU)
    _assert_equinoctial(eq, golden["rv2eq"])
    _assert_state(sidereon.eq2rv(eq, MU), golden["eq2rv"])
    _assert_classical(sidereon.eq2coe(eq), golden["eq2coe"])
    _assert_equinoctial(sidereon.coe2eq(coe), golden["coe2eq"])

    mee = sidereon.rv2mee(r, v, MU)
    _assert_modified(mee, golden["rv2mee"])
    _assert_state(sidereon.mee2rv(mee, MU), golden["mee2rv"])
    _assert_classical(sidereon.mee2coe(mee), golden["mee2coe"])
    _assert_modified(sidereon.coe2mee(coe), golden["coe2mee"])

    if golden["mean_motion_rad_s"] is not None:
        _assert_bits(
            sidereon.mean_motion_from_state(sidereon.CartesianState(0.0, r, v)),
            golden["mean_motion_rad_s"],
        )


@pytest.mark.parametrize("label", sorted(ANOMALIES))
def test_anomaly_conversions_match_engine_bits(label):
    golden = ANOMALIES[label]
    ecc, mean = hex_to_f64(golden["ecc"]), hex_to_f64(golden["mean"])
    solution = sidereon.solve_kepler(mean, ecc)
    _assert_bits(solution.anomaly, golden["anomaly"])
    assert solution.iterations == golden["iterations"]
    nu = sidereon.mean_to_true(mean, ecc)
    _assert_bits(nu, golden["mean_to_true"])
    _assert_bits(sidereon.mean_to_eccentric(mean, ecc), golden["mean_to_eccentric"])
    for name, value in (
        ("eccentric_to_mean", solution.anomaly),
        ("eccentric_to_true", solution.anomaly),
        ("true_to_eccentric", nu),
        ("true_to_mean", nu),
    ):
        _assert_bits(getattr(sidereon, name)(value, ecc), golden[name])


def test_gibbs_and_hgibbs_match_engine_bits():
    golden = GOLDEN["initial_orbits"]
    v2, *angles = sidereon.gibbs(
        np.array([0.0, 0.0, RE]),
        np.array([0.0, -4464.696, -5102.509]),
        np.array([0.0, 5740.323, 3189.068]),
    )
    _assert_bits(v2, golden["gibbs"]["v2_km_s"])
    _assert_bits(angles, golden["gibbs"]["angles_rad"])
    v2, *angles = sidereon.hgibbs(
        np.array([3419.85564, 6019.82602, 2784.60022]),
        np.array([2935.91195, 6326.18324, 2660.59584]),
        np.array([2434.95202, 6597.38674, 2521.52311]),
        0.0,
        (60.0 + 16.48) / 86400.0,
        (120.0 + 33.04) / 86400.0,
    )
    _assert_bits(v2, golden["hgibbs"]["v2_km_s"])
    _assert_bits(angles, golden["hgibbs"]["angles_rad"])


@pytest.mark.parametrize("label", ["gauss", "gauss_reversed"])
def test_gauss_angles_match_engine_bits(label):
    golden = GOLDEN["initial_orbits"][label]
    actual = sidereon.gauss_angles(
        _floats(golden["decl_rad"]),
        _floats(golden["rtasc_rad"]),
        np.full(3, 2_456_159.5),
        _floats(golden["jdf"]),
        np.array([_floats(site) for site in golden["sites_km"]]),
    )
    _assert_state(actual, golden["result"])


@pytest.mark.parametrize(
    ("label", "motion", "energy", "revolutions", "dt_s"),
    [
        ("short_low", "short", "low", 0, 1000.0),
        ("long_low", "long", "low", 0, 21000.0),
        ("long_hyperbolic", "long", "low", 0, 3000.0),
        ("short_low_one_rev", "short", "low", 1, 92854.234),
        ("short_high_one_rev", "short", "high", 1, 92854.234),
        ("half_turn", "short", "low", 0, 9000.0),
    ],
)
def test_lambert_matches_engine_bits(label, motion, energy, revolutions, dt_s):
    r2 = [1.9151111 * RE, 1.6069690 * RE, 0.0]
    if label == "half_turn":
        r2 = [-3.0 * RE, 0.0, 0.0]
    actual = sidereon.lambert_battin(
        np.array([2.5 * RE, 0.0, 0.0]),
        np.array(r2),
        np.array([0.0, 4.999792554221911, 0.0]),
        dt_s,
        direction_of_motion=motion,
        direction_of_energy=energy,
        nrev=revolutions,
    )
    _assert_state(actual, GOLDEN["lambert"][label])


R = np.array([7000.0, 0.0, 0.0])
V = np.array([0.0, 7.5, 1.0])


@pytest.mark.parametrize(
    "call",
    [
        lambda: sidereon.solve_kepler(0.5, 2.0e6),
        lambda: sidereon.solve_kepler(2.0e9, 0.5),
        lambda: sidereon.eccentric_to_mean(141.0, 1.5),
        lambda: sidereon.true_to_eccentric(math.acos(-1.0 / 1.5) + 0.01, 1.5),
        lambda: sidereon.true_to_mean(math.pi, 1.0),
        lambda: sidereon.rv2coe(R * 1.0e12, V, MU),
        lambda: sidereon.rv2coe(R, V * 1.0e9, MU),
        lambda: sidereon.rv2coe(R, V, 2.0e15),
        lambda: sidereon.rv2coe(R, np.array([7.5, 0.0, 0.0]), MU),
        lambda: sidereon.coe2rv(
            sidereon.ClassicalElements(9000.0, 1.5, 0.5, 0.1, 0.2, 2.4), MU
        ),
        lambda: sidereon.rv2mee(R, V, 2.0e15),
        lambda: sidereon.rv2eq(R, V * 1.0e9, MU),
        lambda: sidereon.eq2coe(
            sidereon.EquinoctialElements(7000.0, 0.0, 0.1, 0.0, 0.0, 2.0e9)
        ),
        lambda: sidereon.mee2coe(
            sidereon.ModifiedEquinoctialElements(2.0e15, 0.0, 0.1, 0.0, 0.0, 0.3)
        ),
    ],
)
def test_two_body_input_outside_the_range_raises_value_error(call):
    with pytest.raises(ValueError):
        call()


def test_classical_elements_outside_the_range_have_no_semi_major_axis():
    assert math.isnan(sidereon.ClassicalElements(9000.0, 2.0e6, 0.5, 0.1, 0.2, 0.3).a)
    assert math.isnan(sidereon.ClassicalElements(2.0e15, 0.1, 0.5, 0.1, 0.2, 0.3).a)


def test_initial_orbit_input_outside_the_range_raises_solve_error():
    middle = np.array([0.0, -4464.696, -5102.509])
    last = np.array([0.0, 5740.323, 3189.068])
    with pytest.raises(sidereon.SolveError):
        sidereon.gibbs(np.array([0.0, 0.0, 2.0e15]), middle, last)
    # Two positions on the same ray define no orbit.
    with pytest.raises(sidereon.SolveError) as same_ray:
        sidereon.gibbs(2.0 * middle, middle, last)
    assert same_ray.value.detail == {
        "family": "IodError",
        "kind": "orbit_not_possible",
    }
    with pytest.raises(sidereon.SolveError):
        sidereon.lambert_battin(R, 2.0 * R, V, 1000.0)
    with pytest.raises(sidereon.SolveError):
        sidereon.lambert_battin(R, np.array([0.0, 7000.0, 0.0]), V, 2.0e15)


def test_two_body_limits_of_inclination_and_eccentricity():
    def elements(ecc=0.1, incl=0.5, p=7000.0, nu=0.4):
        return sidereon.ClassicalElements(p, ecc, incl, 0.1, 0.2, nu)

    for incl in (-5e-11, math.pi + 5e-11):
        assert sidereon.propagate_kepler(elements(incl=incl), MU, 60.0).incl == incl
    for ecc, incl in ((0.0, 0.5), (0.1, 0.0), (0.0, 0.0)):
        sidereon.propagate_kepler(elements(ecc, incl), MU, 60.0)
    for incl in (-0.2, 3.5):
        sidereon.coe2rv(elements(incl=incl), MU)
        for call in (
            lambda e: sidereon.propagate_kepler(e, MU, 60.0),
            sidereon.coe2eq,
            sidereon.coe2mee,
        ):
            with pytest.raises(ValueError):
                call(elements(incl=incl))
    for call in (lambda e: sidereon.coe2rv(e, MU), sidereon.coe2eq, sidereon.coe2mee):
        with pytest.raises(ValueError):
            call(elements(ecc=-0.1))
        with pytest.raises(ValueError):
            call(elements(ecc=1.5, nu=2.5))
