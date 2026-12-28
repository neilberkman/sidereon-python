"""Every call that takes a satellite for SGP4 takes each of its forms.

`Tle`, `OmmSatellite`, `Sgp4Satellite` and `ElementSet` of the same elements have the
same states to the bit, so each call has to give the same result for all of them.
"""

import json
import os

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, FIXTURES

L1 = "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993"
L2 = "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106"
EPOCH_US = int(np.datetime64("2018-07-03T20:00:00", "us").astype("int64"))
EPOCHS = EPOCH_US + np.arange(5, dtype=np.int64) * 60_000_000
STATION = sidereon.GroundStation(latitude_deg=51.5, longitude_deg=-0.1, altitude_m=11.0)
PERMISSIVE = sidereon.ValidityMode.PERMISSIVE


def _with_checksum(line):
    return line[:68] + str(sidereon.tle_line_checksum(line))


def _tle(l1=L1, l2=L2):
    return sidereon.Tle(_with_checksum(l1), _with_checksum(l2))


# The whole orbit lies inside the Earth: initialized, but without a state.
def _decayed():
    return _tle(l2=L2[:52] + "17.90000000" + L2[63:])


# Elements of an epoch after the UT1 table.
def _late():
    return _tle(l1=L1[:18] + "45" + L1[20:])


LATE_US = int(np.datetime64("2045-07-03T20:00:00", "us").astype("int64"))


def _forms():
    tle = _tle()
    return {
        "tle": tle,
        "satellite": sidereon.Sgp4Satellite(tle.element_set),
        "elements": tle.element_set,
    }


def _omm_satellite():
    with open(os.path.join(CORE_FIXTURES, "omm", "25544.json")) as file:
        return sidereon.parse_omm_json(file.read()).to_satellite()


def _same(left, right):
    return np.asarray(left).tobytes() == np.asarray(right).tobytes()


def test_tle_and_omm_satellite_are_satellites():
    omm = _omm_satellite()
    assert isinstance(_tle(), sidereon.Sgp4Satellite)
    assert isinstance(omm, sidereon.Sgp4Satellite)
    again = sidereon.Sgp4Satellite(omm.element_set, opsmode=omm.opsmode)
    minutes = np.array([-30.0, 0.0, 45.5])
    assert _same(
        omm.propagate_minutes(minutes).position_km,
        again.propagate_minutes(minutes).position_km,
    )
    epoch_us = round((omm.epoch.whole - 2440587.5 + omm.epoch.fraction) * 86_400e6)
    epochs = epoch_us + np.arange(3, dtype=np.int64) * 60_000_000
    assert len(omm.look_angles(STATION, epochs)) == 3
    assert len(omm.ground_track(epochs)) == 3
    assert omm.visibility_series(STATION, epochs).epoch_count == 3
    window = (STATION, epoch_us, epoch_us + 86_400_000_000)
    passes = omm.find_passes(*window)
    assert len(passes) == len(omm.find_exact_passes(*window))
    assert len(passes) == len(sidereon.Constellation([omm], ids=["1"]).passes(*window))


def test_minutes_and_split_julian_dates_agree_with_unix_epochs():
    satellite = _tle()
    epoch = satellite.epoch
    minutes = np.array([0.0, 10.0, 1440.0])
    by_minutes = satellite.propagate_minutes(minutes)
    by_date = satellite.propagate_jd(
        np.full(3, epoch.whole), epoch.fraction + minutes / 1440.0
    )
    epoch_us = (epoch.whole - 2440587.5) * 86_400e6 + epoch.fraction * 86_400e6
    by_unix = satellite.propagate(np.round(epoch_us + minutes * 60e6).astype(np.int64))
    # A microsecond of rounding is below 1e-5 km along the orbit.
    np.testing.assert_allclose(by_minutes.position_km, by_date.position_km, atol=1e-5)
    np.testing.assert_allclose(by_minutes.position_km, by_unix.position_km, atol=1e-5)


def test_bad_arguments_of_a_satellite_are_refused():
    satellite = _tle()
    with pytest.raises(ValueError):
        satellite.propagate_jd(np.zeros(2), np.zeros(3))
    with pytest.raises(sidereon.SolveError):
        satellite.propagate_minutes(np.array([np.nan]))
    with pytest.raises(TypeError):
        sidereon.Sgp4Satellite(satellite)
    with pytest.raises(sidereon.SolveError) as refused:
        _decayed().propagate_minutes(np.array([0.0]))
    assert refused.value.detail["kind"] == "sgp4"


def test_the_latch_holds_for_minutes_and_julian_dates():
    satellite = _decayed()
    latch = sidereon.DecayLatch()
    outcome = satellite.propagate_minutes_with_decay_latch(np.array([0.0, 1.0]), latch)
    assert len(outcome) == 2
    first = latch.first_failing_minutes_since_epoch
    assert first is not None
    epoch = satellite.epoch
    satellite.propagate_jd_with_decay_latch(
        np.array([epoch.whole + 1.0]), np.array([epoch.fraction]), latch
    )
    assert latch.first_failing_minutes_since_epoch == first


def test_resonance_steps_limit_a_deep_space_orbit():
    # A geostationary orbit has a period of 24 hours and is integrated from its epoch.
    line2 = "2 25544   0.0500  95.0000 0002000 262.6267 204.2868  1.00270000121106"
    satellite = _tle(l2=line2)
    minutes = np.array([100_000.0])
    assert len(satellite.propagate_minutes(minutes)) == 1
    with pytest.raises(sidereon.SolveError) as refused:
        satellite.propagate_minutes(minutes, max_resonance_steps=3)
    assert refused.value.detail["kind"] == "resonance_step_budget"


@pytest.mark.parametrize("parallel", [True, False])
def test_batches_take_every_form_and_lines(parallel):
    fleet = [*_forms().values(), (L1, L2)]
    one = _tle()
    states = sidereon.propagate_batch(fleet, EPOCHS, parallel=parallel)
    looks = sidereon.look_angles_batch(fleet, STATION, EPOCHS, parallel=parallel)
    tracks = sidereon.ground_tracks_batch(fleet, EPOCHS, parallel=parallel)
    for row in range(len(fleet)):
        assert _same(states.position_km[row], one.propagate(EPOCHS).position_km)
        assert _same(
            looks.elevation_deg[row], one.look_angles(STATION, EPOCHS).elevation_deg
        )
        np.testing.assert_allclose(
            tracks.latitude_deg[row],
            [np.degrees(point.lat_rad) for point in one.ground_track(EPOCHS)],
            rtol=0.0,
            atol=1e-12,
        )


def test_batches_refuse_options_that_do_not_apply():
    improved = sidereon.OpsMode.IMPROVED
    assert len(sidereon.propagate_batch([(L1, L2)], EPOCHS, opsmode=improved)) == 1
    elements = _tle().element_set
    assert len(sidereon.propagate_batch([elements], EPOCHS, opsmode=improved)) == 1
    with pytest.raises(ValueError, match="satellite 1 has its own"):
        sidereon.propagate_batch([(L1, L2), _tle()], EPOCHS, opsmode=improved)
    with pytest.raises(ValueError, match="satellite 1 is ElementSet"):
        sidereon.propagate_batch(
            [(L1, L2), elements], EPOCHS, policy=sidereon.TlePolicy.LENIENT
        )
    with pytest.raises(TypeError, match="satellite 1 must be"):
        sidereon.propagate_batch([(L1, L2), 5], EPOCHS)
    with pytest.raises(sidereon.TleParseError, match="satellite 1"):
        sidereon.propagate_batch([(L1, L2), ("no line", "no line")], EPOCHS)


def test_a_failing_member_is_named_and_the_others_stay():
    fleet = sidereon.Constellation([_tle(), _decayed()], ids=["good", "bad"])
    assert fleet.catalog_numbers == ["good", "bad"]
    minutes = np.array([0.0, 5.0])
    with pytest.raises(sidereon.SolveError) as refused:
        fleet.propagate_minutes(minutes)
    assert refused.value.detail["satellite_index"] == 1
    for outcomes in (
        fleet.propagate_detailed(EPOCHS),
        fleet.propagate_minutes_detailed(minutes),
        fleet.propagate_minutes_detailed(minutes, parallel=False),
        fleet.visible_detailed(STATION, EPOCH_US, -90.0),
        sidereon.visible_from_satellites_detailed(
            [_tle(), _decayed()],
            ["good", "bad"],
            STATION,
            EPOCH_US,
            min_elevation_deg=-90.0,
        ),
    ):
        assert [row["satellite_index"] for row in outcomes] == [0, 1]
        assert outcomes[0]["error"] is None and outcomes[0]["value"] is not None
        assert outcomes[1]["error"] is not None and outcomes[1]["value"] is None
    below = fleet.visible_detailed(STATION, EPOCH_US, 90.0)[0]
    assert below["value"] is None and below["error"] is None


def test_a_constellation_requires_an_id_for_each_satellite():
    with pytest.raises(ValueError):
        sidereon.Constellation([_tle(), _tle()], ids=["one"])
    values = {
        name: getattr(_tle().element_set, name)
        for name in (
            "epoch",
            "bstar",
            "eccentricity",
            "argument_of_perigee_deg",
            "inclination_deg",
            "mean_anomaly_deg",
            "mean_motion_rev_per_day",
            "right_ascension_deg",
        )
    }
    nameless = sidereon.ElementSet(**values)
    assert nameless.catalog_number is None
    with pytest.raises(ValueError, match="ids"):
        sidereon.Constellation([nameless])
    assert sidereon.Constellation([nameless], ids=["x"]).catalog_numbers == ["x"]


def test_epochs_outside_the_ut1_table_follow_the_stated_rule():
    late = _late()
    fleet = sidereon.Constellation([late])
    epochs = np.array([LATE_US], dtype=np.int64)
    calls = [
        lambda **rule: late.look_angles(STATION, epochs, **rule).ut1_degraded,
        lambda **rule: late.ground_track_with_validity(epochs, **rule)[1],
        lambda **rule: (
            sidereon.look_angles_batch([late], STATION, epochs, **rule).ut1_degraded
        ),
        lambda **rule: (
            sidereon.ground_tracks_batch([late], epochs, **rule).ut1_degraded
        ),
        lambda **rule: fleet.visible(STATION, LATE_US, -90.0, **rule)[0].ut1_degraded,
        lambda **rule: (
            sidereon.visible_from_satellites(
                [late], ["1"], STATION, LATE_US, min_elevation_deg=-90.0, **rule
            )[0].ut1_degraded
        ),
        lambda **rule: fleet.look_angle_arcs(STATION, epochs, **rule)[0].ut1_degraded,
        lambda **rule: fleet.ground_tracks(epochs, **rule)[0].ut1_degraded,
    ]
    for call in calls:
        with pytest.raises(sidereon.SidereonError):
            call()
        assert call(validity=PERMISSIVE) == "after_coverage"
    refused = sidereon.coverage_look_angles([late], [STATION], LATE_US)
    assert refused.cell_error(0, 0) is not None
    grid = sidereon.coverage_look_angles(
        [late], [STATION], LATE_US, validity=PERMISSIVE
    )
    assert grid.cell_error(0, 0) is None
    assert grid.ut1_degraded == "after_coverage"
    assert _tle().look_angles(STATION, EPOCHS, validity=PERMISSIVE).ut1_degraded is None
    detailed = fleet.look_angle_arcs_detailed(STATION, epochs, validity=PERMISSIVE)
    assert detailed[0]["degraded"] == "after_coverage"


def test_station_coverage_names_the_satellites_without_a_look_angle():
    grid = sidereon.coverage_look_angles([_tle(), _decayed()], [STATION], EPOCH_US)
    (station,) = grid.station_coverage(-90.0)
    assert station.visible == 1
    assert [index for index, _ in station.failed] == [1]
    assert station.max_elevation_deg == grid.elevation_deg()[0, 0]
    assert grid.visible_outcomes(-90.0) == [[True], [None]]
    for reduce in (
        grid.try_max_elevation,
        lambda: grid.try_visible_mask(0.0),
        lambda: grid.try_access_counts(0.0),
    ):
        with pytest.raises(sidereon.SolveError, match="satellite 1") as refused:
            reduce()
        assert refused.value.detail["satellite_index"] == 1
        assert refused.value.detail["station_index"] == 0
    alone = sidereon.coverage_look_angles([_tle()], [STATION], EPOCH_US)
    assert alone.try_max_elevation() == [station.max_elevation_deg]


def test_close_approaches_take_every_form():
    other = _tle(l2=L2.replace("295.8524", "100.0000").replace("204.2868", "010.0000"))
    window = ((2458303.0, 0.30), (2458303.0, 0.40))
    expected = sidereon.find_tca_candidates(_tle(), other, *window)
    assert expected
    for form in _forms().values():
        for found in (
            sidereon.find_tca_candidates(form, other, *window),
            [
                hit.candidate
                for hit in sidereon.screen_tca_candidates(form, [other], *window, 1.0e9)
            ],
            [
                hit.candidate
                for hit in sidereon.screen_tca_candidates(
                    form, [other.element_set], *window, 1.0e9, parallel=False
                )
            ],
        ):
            assert [c.miss_distance_km for c in found] == [
                c.miss_distance_km for c in expected
            ]
    covariance = np.diag([1.0e-6, 1.2e-6, 1.4e-6, 1.0e-10, 1.1e-10, 1.2e-10])
    found = sidereon.find_tca_conjunctions_with_propagated_covariance(
        _tle(), other, covariance, covariance, *window, hard_body_radius_km=0.02
    )
    single = sidereon.tca_collision_probability_with_propagated_covariance(
        _tle(), other, found[0].candidate, covariance, covariance, 0.02
    )
    assert single.pc == found[0].pc
    assert single.sigma_x_km == found[0].sigma_x_km
    entry = sidereon.TcaCatalogEntry.from_satellite("a", _tle())
    assert entry.name == "a"
    lines = (L1, L2)
    with pytest.raises(TypeError, match="must be Tle"):
        sidereon.find_tca_candidates(lines, other, *window)


def _state(position, name=None, covariance=None):
    covariance = np.eye(3) * 1e-4 if covariance is None else covariance
    return sidereon.CatalogStateVector(
        position, [0.0, 7.5, 0.1 * position[0] % 1.0], covariance, 0.01, id=name
    )


def test_states_of_one_epoch_are_screened_in_pairs():
    positions = np.array([[7000.0, 0.0, 0.0], [7000.5, 0.0, 0.0], [7100.0, 0.0, 0.0]])
    ((first, second, miss),) = sidereon.screen_catalog_pairs(positions, 1.0)
    assert (first, second) == (0, 1)
    assert miss == pytest.approx(0.5, abs=1e-12)
    objects = [_state(list(row), name) for row, name in zip(positions, ["a", "b", "c"])]
    (hit,) = sidereon.screen_state_vector_catalog(
        objects, miss_threshold_km=1.0, pc_threshold=0.0
    )
    assert (hit.first_index, hit.second_index) == (0, 1)
    assert (hit.first_id, hit.second_id) == ("a", "b")
    assert hit.miss_km == miss
    assert hit.error is None and 0.0 <= hit.probability.pc <= 1.0
    with pytest.raises(ValueError):
        sidereon.screen_catalog_pairs(positions[:, :2], 1.0)
    with pytest.raises((ValueError, sidereon.SidereonError)):
        sidereon.screen_catalog_pairs(positions, float("nan"))


def _calendar(minute, year=2018):
    return sidereon.CalendarEpoch(year, 7, 3, 20, minute, 0.0)


def test_reduced_orbits_take_a_satellite_as_the_source():
    span = (_calendar(0), _calendar(50), 60.0)
    model = sidereon.ReducedOrbitModel.CIRCULAR_SECULAR
    fits = [
        sidereon.reduced_orbit_fit_source(form, *span, model)
        for form in _forms().values()
    ]
    steps, degraded = sidereon.reduced_orbit_sample_source(_tle(), *span)
    assert degraded is None
    assert len(steps) == 51 == fits[0].requested_samples
    samples = [(step.epoch, *step.position_m) for step in steps]
    manual = sidereon.reduced_orbit_fit(samples, sidereon.TimeScale.UTC, model)
    assert {fit.orbit.a_m for fit in fits} == {manual.a_m}
    drift = sidereon.reduced_orbit_drift_source(manual, _tle(), *span, 1.0e6)
    assert drift.report.max_m == manual.drift(samples, threshold_m=1.0e6).max_m

    pieces = sidereon.reduced_orbit_fit_piecewise_source(_tle(), *span, model, 1500)
    assert pieces.requested_samples == 51
    by_samples = sidereon.reduced_orbit_fit_piecewise(
        samples, sidereon.TimeScale.UTC, model, *span[:2], 1500
    )
    piece_drift = sidereon.reduced_orbit_drift_piecewise_source(
        pieces.orbit, _tle(), *span, 1.0e6
    )
    assert (
        piece_drift.report.max_m == by_samples.drift(samples, threshold_m=1.0e6).max_m
    )

    with pytest.raises(ValueError, match="one satellite"):
        sidereon.reduced_orbit_sample_source(_tle(), *span, satellite="G01")
    with pytest.raises(TypeError, match="source must be"):
        sidereon.reduced_orbit_sample_source((L1, L2), *span)


def test_steps_without_a_position_say_why():
    span = (_calendar(0), _calendar(2), 60.0)
    steps, _ = sidereon.reduced_orbit_sample_source(_decayed(), *span)
    assert [step.error_kind for step in steps] == ["sgp4"] * 3
    assert all(step.position_m is None and step.error for step in steps)
    late = (_calendar(0, 2045), _calendar(2, 2045), 60.0)
    with pytest.raises(sidereon.SolveError, match="UT1"):
        sidereon.reduced_orbit_sample_source(_late(), *late)
    steps, degraded = sidereon.reduced_orbit_sample_source(
        _late(), *late, validity=PERMISSIVE
    )
    assert degraded == "after_coverage"
    assert all(step.error is None for step in steps)


def test_lines_and_catalog_numbers_are_written():
    assert sidereon.encode_tle(_tle().elements) == (L1, L2)
    assert sidereon.tle_line_checksum(L1) == int(L1[68])
    for number, field in ((5, "00005"), (99_999, "99999"), (100_000, "A0000")):
        assert sidereon.encode_tle_catalog_number(number) == field
        assert sidereon.decode_tle_catalog_number(field) == number
    assert sidereon.encode_tle_catalog_number(339_999) == "Z9999"
    with pytest.raises(sidereon.TleParseError):
        sidereon.encode_tle_catalog_number(340_000)
    with pytest.raises(sidereon.TleParseError):
        sidereon.decode_tle_catalog_number("I0000")


def test_the_fleet_fixture_has_the_same_states_in_every_batch_form():
    with open(os.path.join(FIXTURES, "batch_fleet.json")) as file:
        fixture = json.load(file)
    lenient = sidereon.TlePolicy.LENIENT
    pairs = [(entry["line1"], entry["line2"]) for entry in fixture["tles"]]
    epochs = np.asarray(fixture["epochs_unix_us"], dtype=np.int64)
    satellites = [sidereon.Tle(*pair, policy=lenient) for pair in pairs]
    lines = sidereon.propagate_batch(pairs, epochs, policy=lenient)
    built = sidereon.propagate_batch(satellites, epochs)
    fleet = sidereon.Constellation(satellites).propagate(epochs)
    assert _same(lines.position_km, built.position_km)
    assert _same(lines.position_km, fleet.position_km)
