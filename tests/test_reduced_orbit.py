"""Compact mean-element (reduced-orbit) fit / eval / drift.

`reduced_orbit_fit` and the `ReducedOrbit` evaluation methods are thin wrappers
over the `sidereon_core::orbit` public API. The test builds ECEF truth samples by
sampling a real GPS satellite arc out of the MGEX precise product, fits the
circular secular model, and asserts the round trip: a GPS-class semi-major axis
and orbital speed, a small fit residual, and a drift evaluation whose errors line
up with the fit.
"""

import os

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES

SP3_PATH = os.path.join(CORE_FIXTURES, "sp3", "GRG0MGXFIN_20201760000_01D_15M_ORB.SP3")

# The product is GRG0MGXFIN_2020 DOY176 0000 = 2020-06-24 00:00:00 GPST, on a
# 15-minute (900 s) node grid; node i is i*900 s into that GPST day.
BASE_Y, BASE_MO, BASE_D = 2020, 6, 24
NODE_STEP_S = 900
FIRST, COUNT = 4, 20  # interior nodes (neighbors available for interpolation)


def _load_sp3():
    with open(SP3_PATH, "rb") as fh:
        return sidereon.load_sp3(fh.read())


def _epoch_for_node(i):
    total = i * NODE_STEP_S
    return sidereon.CalendarEpoch(
        BASE_Y, BASE_MO, BASE_D, total // 3600, (total % 3600) // 60, 0.0
    )


def _samples():
    sp3 = _load_sp3()
    sat = next(s for s in sp3.satellites if s.startswith("G"))
    axis = sp3.epochs_j2000_seconds
    nodes = list(range(FIRST, FIRST + COUNT))
    query = np.asarray([axis[i] for i in nodes], dtype=np.float64)
    positions = sp3.interpolate(sat, query).position_m
    return [
        (_epoch_for_node(i), float(p[0]), float(p[1]), float(p[2]))
        for i, p in zip(nodes, positions)
    ]


def _fit():
    return sidereon.reduced_orbit_fit(
        _samples(), sidereon.TimeScale.GPST, sidereon.ReducedOrbitModel.CIRCULAR_SECULAR
    )


def test_fit_recovers_gps_class_elements():
    orbit = _fit()
    assert orbit.model == sidereon.ReducedOrbitModel.CIRCULAR_SECULAR
    assert orbit.scale == sidereon.TimeScale.GPST
    assert orbit.n_samples == COUNT
    # GPS semi-major axis is ~26,560 km.
    assert 25.0e6 < orbit.a_m < 28.0e6
    # A reduced-orbit fit to a clean 5 h arc has a small residual.
    assert np.isfinite(orbit.rms_m) and orbit.rms_m < 1.0e5
    assert np.isfinite(orbit.max_m) and orbit.max_m >= orbit.rms_m


def test_position_and_velocity_eval():
    orbit = _fit()
    samples = _samples()
    epoch, x, y, z = samples[0]

    pos = orbit.position(epoch, sidereon.ReducedOrbitFrame.ECEF)
    assert pos.shape == (3,)
    # The model reproduces the truth sample to within a few fit residuals.
    err = np.linalg.norm(pos - np.asarray([x, y, z]))
    assert err < max(10.0 * orbit.rms_m, 5.0e3)

    pos2, vel = orbit.position_velocity(epoch, sidereon.ReducedOrbitFrame.ECEF)
    assert pos2.shape == (3,) and vel.shape == (3,)
    assert np.array_equal(pos2, pos)
    # ECEF speed of a GPS satellite is a few km/s.
    speed = np.linalg.norm(vel)
    assert 2.0e3 < speed < 5.0e3


def test_drift_against_truth_matches_fit():
    orbit = _fit()
    samples = _samples()

    report = orbit.drift(samples, threshold_m=1.0e9)
    assert report.errors_m.shape == (COUNT,)
    assert np.all(np.isfinite(report.errors_m))
    assert report.max_m == float(np.max(report.errors_m))
    assert abs(report.rms_m - float(np.sqrt(np.mean(report.errors_m**2)))) < 1.0e-6
    # No sample crosses the (huge) threshold.
    assert report.threshold_horizon is None

    # A zero threshold is crossed at the first sample.
    crossed = orbit.drift(samples, threshold_m=0.0)
    assert crossed.threshold_horizon is not None


def test_sp3_source_fit_and_drift_match_manual_sampling():
    sp3 = _load_sp3()
    sat = next(s for s in sp3.satellites if s.startswith("G"))
    t0 = _epoch_for_node(FIRST)
    t1 = _epoch_for_node(FIRST + COUNT - 1)
    model = sidereon.ReducedOrbitModel.CIRCULAR_SECULAR

    source_fit = sidereon.reduced_orbit_fit_source(
        sp3, t0, t1, float(NODE_STEP_S), model, satellite=sat
    )
    manual_fit = sidereon.reduced_orbit_fit(_samples(), sidereon.TimeScale.GPST, model)

    assert source_fit.requested_samples == COUNT
    assert source_fit.orbit.n_samples == manual_fit.n_samples
    assert abs(source_fit.orbit.a_m - manual_fit.a_m) < 1.0e-9
    assert abs(source_fit.orbit.rms_m - manual_fit.rms_m) < 1.0e-9
    assert abs(source_fit.orbit.max_m - manual_fit.max_m) < 1.0e-9

    source_drift = sidereon.reduced_orbit_drift_source(
        source_fit.orbit, sp3, t0, t1, float(NODE_STEP_S), 1.0e9, satellite=sat
    )
    manual_drift = source_fit.orbit.drift(_samples(), threshold_m=1.0e9)

    assert source_drift.requested_samples == COUNT
    np.testing.assert_allclose(
        source_drift.report.errors_m, manual_drift.errors_m, rtol=0.0, atol=1.0e-9
    )
    assert abs(source_drift.report.max_m - manual_drift.max_m) < 1.0e-9
    assert abs(source_drift.report.rms_m - manual_drift.rms_m) < 1.0e-9

    # A step without a position is an error in both.
    after = sidereon.CalendarEpoch(2020, 6, 27, 0, 0, 0.0)
    for call in (
        lambda: sidereon.reduced_orbit_fit_source(
            sp3, t0, after, float(NODE_STEP_S), model, satellite=sat
        ),
        lambda: sidereon.reduced_orbit_drift_source(
            source_fit.orbit, sp3, t0, after, float(NODE_STEP_S), 1.0e9, satellite=sat
        ),
    ):
        with pytest.raises(sidereon.SolveError) as refused:
            call()
        assert refused.value.detail["field"] == "source"


def test_an_orbit_in_another_time_scale_than_the_source_is_refused():
    sp3 = _load_sp3()
    sat = next(s for s in sp3.satellites if s.startswith("G"))
    span = (_epoch_for_node(FIRST), _epoch_for_node(FIRST + COUNT - 1))
    utc = sidereon.TimeScale.UTC
    model = sidereon.ReducedOrbitModel.CIRCULAR_SECULAR
    orbit = sidereon.reduced_orbit_fit(_samples(), utc, model)
    pieces = sidereon.reduced_orbit_fit_piecewise(_samples(), utc, model, *span, 9000)
    source = sidereon.reduced_orbit_drift_source
    piecewise = sidereon.reduced_orbit_drift_piecewise_source
    for drift, given in ((source, orbit), (piecewise, pieces)):
        with pytest.raises(ValueError, match="time scale UTC and the source in GPST"):
            drift(given, sp3, *span, 900.0, 1.0e9, satellite=sat)
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="UTC"):
        sidereon.reduced_orbit_drift_sp3_source(orbit, sp3, sat, *span, 900.0, 1.0e9)
    # An element set is in UTC.
    satellite = sidereon.Tle(
        "1 25544U 98067A   20176.50000000  .00000000  00000-0  00000-0 0  9991",
        "2 25544  51.6400 200.0000 0001000  90.0000 270.0000 15.49000000    19",
    )
    gps = sidereon.reduced_orbit_fit(_samples(), sidereon.TimeScale.GPST, model)
    with pytest.raises(ValueError, match="time scale GPST and the source in UTC"):
        source(gps, satellite, *span, 900.0, 1.0e9)
    assert source(orbit, satellite, *span, 900.0, 1.0e9).requested_samples == COUNT


def test_the_deprecated_sp3_calls_give_what_the_source_calls_give():
    sp3 = _load_sp3()
    sat = next(s for s in sp3.satellites if s.startswith("G"))
    span = (_epoch_for_node(FIRST), _epoch_for_node(FIRST + COUNT - 1), 900.0)
    model = sidereon.ReducedOrbitModel.CIRCULAR_SECULAR
    fit = sidereon.reduced_orbit_fit_source(sp3, *span, model, satellite=sat)
    drift = sidereon.reduced_orbit_drift_source(
        fit.orbit, sp3, *span, 1.0e9, satellite=sat
    )
    with pytest.warns(DeprecationWarning, match="reduced_orbit_fit_source"):
        old_fit = sidereon.reduced_orbit_fit_sp3_source(sp3, sat, *span, model)
    with pytest.warns(DeprecationWarning, match="reduced_orbit_drift_source"):
        old_drift = sidereon.reduced_orbit_drift_sp3_source(
            fit.orbit, sp3, sat, *span, 1.0e9
        )
    assert old_fit.orbit.a_m == fit.orbit.a_m
    assert old_fit.requested_samples == fit.requested_samples
    assert old_drift.report.max_m == drift.report.max_m


def test_the_rule_for_instants_outside_the_ut1_table():
    sp3 = _load_sp3()
    sat = next(s for s in sp3.satellites if s.startswith("G"))
    span = (_epoch_for_node(FIRST), _epoch_for_node(FIRST + COUNT - 1), 900.0)
    model = sidereon.ReducedOrbitModel.CIRCULAR_SECULAR
    frame = sidereon.ReducedOrbitFrame.ECEF
    scale = sidereon.TimeScale.GPST
    permissive = sidereon.ValidityMode.PERMISSIVE
    samples = _samples()
    ends = span[:2]

    # Inside the table the result is that of the plain call and there is no reason.
    fit, reason = sidereon.reduced_orbit_fit_with_validity(samples, scale, model)
    plain = sidereon.reduced_orbit_fit(samples, scale, model)
    assert reason is None and fit.a_m == plain.a_m
    pieces, reason = sidereon.reduced_orbit_fit_piecewise_with_validity(
        samples, scale, model, *ends, 9000, validity=permissive
    )
    assert reason is None and pieces.n_segments >= 1
    found, reason = sidereon.reduced_orbit_fit_source_with_validity(
        sp3, *span, model, satellite=sat, validity=permissive
    )
    assert reason is None and found.requested_samples == COUNT
    found, reason = sidereon.reduced_orbit_fit_piecewise_source_with_validity(
        sp3, *span, model, 9000.0, satellite=sat, validity=permissive
    )
    assert reason is None and found.requested_samples == COUNT
    for drift, orbit in (
        (sidereon.reduced_orbit_drift_source_with_validity, fit),
        (sidereon.reduced_orbit_drift_piecewise_source_with_validity, pieces),
    ):
        drifted, reason = drift(
            orbit, sp3, *span, 1.0e9, satellite=sat, validity=permissive
        )
        assert reason is None and drifted.requested_samples == COUNT

    # Decades later the strict rule refuses the instant; the other one names the side.
    far = sidereon.CalendarEpoch(2100, 1, 1, 0, 0, 0.0)
    with pytest.raises(sidereon.SolveError):
        plain.position(far, frame)
    with pytest.raises(sidereon.SolveError):
        plain.position_with_validity(far, frame)
    position, reason = plain.position_with_validity(far, frame, validity=permissive)
    assert reason == "after_coverage" and np.isfinite(position).all()
    (same, velocity), reason = plain.position_velocity_with_validity(
        far, frame, validity=permissive
    )
    assert reason == "after_coverage" and np.array_equal(same, position)
    assert np.isfinite(velocity).all()
    truth = [(far, *(float(x) for x in position))]
    with pytest.raises(sidereon.SolveError):
        plain.drift(truth, 1.0)
    report, reason = plain.drift_with_validity(truth, 1.0, validity=permissive)
    assert reason == "after_coverage" and report.max_m < 1.0e-3

    # A piecewise orbit has no instant outside its span.
    epoch = ends[0]
    position, reason = pieces.position_with_validity(epoch, frame, validity=permissive)
    assert reason is None and np.array_equal(position, pieces.position(epoch, frame))
    pair, reason = pieces.position_velocity_with_validity(epoch, frame)
    assert reason is None
    assert np.array_equal(pair[1], pieces.position_velocity(epoch, frame)[1])
    report, reason = pieces.drift_with_validity(samples, 1.0e9)
    assert reason is None and report.max_m == pieces.drift(samples, 1.0e9).max_m
