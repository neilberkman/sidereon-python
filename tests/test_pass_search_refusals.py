"""Bad windows and refused elements are errors of the pass searches, not "no passes"."""

import pytest
import sidereon as s

LINES = (
    "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993",
    "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106",
)
START = 1_530_662_400_000_000
END = START + 86_400_000_000
STATION = s.GroundStation(51.5074, -0.1278, 11.0)
FIELDS = (
    "catalog_number",
    "classification",
    "international_designator",
    "epoch_year",
    "epoch_day_of_year",
    "mean_motion_dot",
    "mean_motion_double_dot",
    "mean_motion_double_dot_text",
    "bstar",
    "bstar_text",
    "ephemeris_type",
    "elset_number",
    "inclination_deg",
    "raan_deg",
    "eccentricity",
    "arg_perigee_deg",
    "mean_anomaly_deg",
    "mean_motion",
    "rev_number",
)


def _elements(**changes):
    own = s.Tle(*LINES).elements
    fields = {name: getattr(own, name) for name in FIELDS}
    return s.TleElements(**{**fields, **changes}).to_element_set()


def _searches(tle, elements):
    fleet = s.Constellation([tle])
    return {
        "Tle.find_passes": tle.find_passes,
        "Tle.find_exact_passes": tle.find_exact_passes,
        "Tle.find_exact_passes_with_validity": lambda *window: (
            tle.find_exact_passes_with_validity(*window)[0]
        ),
        "Constellation.passes": fleet.passes,
        "Constellation.exact_passes": fleet.exact_passes,
        "Constellation.passes_detailed": lambda *window: fleet.passes_detailed(*window)[
            0
        ]["value"],
        "Constellation.exact_passes_detailed": lambda *window: (
            fleet.exact_passes_detailed(*window)[0]["value"]
        ),
        "find_exact_passes": lambda *window: s.find_exact_passes(elements, *window),
        "find_exact_passes_with_validity": lambda *window: (
            s.find_exact_passes_with_validity(elements, *window)[0]
        ),
        "find_exact_passes_batch": lambda *window: s.find_exact_passes_batch(
            [elements], *window
        )[0],
        "find_exact_passes_batch_with_validity": lambda *window: (
            s.find_exact_passes_batch_with_validity([elements], *window)[0][0]
        ),
    }


SEARCHES = _searches(s.Tle(*LINES), _elements())


@pytest.mark.parametrize("search", SEARCHES.values(), ids=SEARCHES)
def test_a_reversed_window_is_refused_and_an_instant_holds_no_pass(search):
    assert len(search(STATION, START, END)) > 0
    assert search(STATION, START, START) == []
    with pytest.raises(ValueError, match="end_unix_us must not be before"):
        search(STATION, END, START)


def test_an_error_that_is_not_of_sgp4_has_no_code():
    with pytest.raises(s.SolveError) as error:
        s.Tle(*LINES).find_passes(STATION, START, END, elevation_mask_deg=95.0)
    assert "sgp4_code" not in error.value.detail["fields"]


def test_elements_that_sgp4_refuses_are_an_error():
    refused = _elements(mean_motion=17.9)  # the whole orbit lies inside the Earth
    with pytest.raises(s.SolveError, match="SGP4 error 6") as one:
        s.find_exact_passes(refused, STATION, START, END)
    assert one.value.detail["kind"] == "invalid_input"
    assert one.value.detail["fields"]["field"] == "elements"
    assert one.value.detail["fields"]["sgp4_code"] == 6
    for parallel in (False, True):
        with pytest.raises(s.SolveError, match="satellite 1") as batch:
            s.find_exact_passes_batch(
                [_elements(), refused], STATION, START, END, parallel=parallel
            )
        assert batch.value.detail["satellite_index"] == 1


def test_a_satellite_that_has_decayed_is_an_error_and_the_fleet_keeps_the_others():
    # The whole orbit lies inside the Earth.
    low = s.Tle(
        "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993",
        "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 17.90000000121100",
        policy=s.TlePolicy.LENIENT,
    )
    for search in (low.find_passes, low.find_exact_passes):
        with pytest.raises(s.SolveError, match="SGP4 error 6") as error:
            search(STATION, START, END)
        assert error.value.detail["fields"]["field"] == "elements"
    fleet = s.Constellation([s.Tle(*LINES), low])
    for search in (fleet.passes, fleet.exact_passes):
        with pytest.raises(s.SolveError, match="satellite 1"):
            search(STATION, START, END)
    for outcomes in (
        fleet.passes_detailed(STATION, START, END),
        fleet.exact_passes_detailed(STATION, START, END),
    ):
        assert outcomes[0]["error"] is None and len(outcomes[0]["value"]) > 0
        assert outcomes[1]["value"] is None
        assert outcomes[1]["error"]["fields"]["sgp4_code"] == 6
