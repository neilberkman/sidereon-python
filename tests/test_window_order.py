"""A window that ends before it starts is an error, and equal ends are one instant."""

import pytest
import sidereon as s
from test_empty_selection import STATION, _time, sp3

DAY_US = 86_400_000_000
START_US = 1_592_784_000_000_000  # 2020-06-22

SEARCHES = {
    "seasons": s.seasons,
    "moon_phases": s.moon_phases,
    "lunar_solar_eclipses": s.lunar_solar_eclipses,
    "meridian_transits": lambda start, end: s.meridian_transits(
        s.TransitBody.sun(), 50.0, 14.0, 0.2, start, end
    ),
    "find_moon_elevation_crossings": lambda start, end: s.find_moon_elevation_crossings(
        50.0, 14.0, 0.2, start, end
    ),
    "find_moon_transits": lambda start, end: s.find_moon_transits(
        50.0, 14.0, 0.2, start, end
    ),
}
SERIES = {
    "gnss_dop_series_uniform": lambda start, end: s.gnss_dop_series_uniform(
        sp3(), STATION, start, end, 300
    ),
    "visibility_series": lambda start, end: s.visibility_series(
        sp3(), STATION, start, end, 300, 5.0
    ),
    "ephemeris_sample": lambda start, end: s.ephemeris_sample(
        sp3(), ["G21"], start, end, 300.0
    ),
}


@pytest.mark.parametrize("search", SEARCHES.values(), ids=SEARCHES)
def test_a_search_refuses_a_reversed_window(search):
    with pytest.raises((ValueError, s.SolveError)):
        search(START_US + 40 * DAY_US, START_US)
    assert search(START_US, START_US) == []
    search(START_US, START_US + 40 * DAY_US)


def test_an_eclipse_at_the_instant_of_equal_ends_is_not_in_the_window():
    start = 1_709_251_200_000_000  # 2024-03-01
    eclipses = s.lunar_solar_eclipses(start, start + 50 * DAY_US, 3600.0, 1.0)
    assert len(eclipses) == 2
    for eclipse in eclipses:
        instant = eclipse.time_maximum_unix_us
        assert s.lunar_solar_eclipses(instant, instant, 3600.0, 1.0) == []
    split = [
        s.JulianDate(2_460_370.5, 0.0),
        s.JulianDate(2_460_420.5, 0.0),
    ]
    eclipses = s.lunar_solar_eclipses_jd(*split, step_seconds=3600.0)
    assert len(eclipses) == 2
    for eclipse in eclipses:
        instant = eclipse.time_maximum
        assert s.lunar_solar_eclipses_jd(instant, instant, step_seconds=3600.0) == []


@pytest.mark.parametrize("series", SERIES.values(), ids=SERIES)
def test_a_series_refuses_a_reversed_window(series):
    start = _time()
    with pytest.raises((ValueError, s.SolveError)):
        series(start + 900.0, start)
    assert len(series(start, start)) == 1
    assert len(series(start, start + 900.0)) == 4


def test_the_passes_over_precise_orbits_refuse_a_reversed_window():
    start = _time()
    with pytest.raises((ValueError, s.SolveError)):
        s.passes(sp3(), STATION, start + 900.0, start, 300, 5.0)
    assert s.passes(sp3(), STATION, start, start + 900.0, 300, 5.0)
