"""The rule for instants outside the UT1 table in the Sun, Moon and almanac calls."""

import datetime as dt
import pathlib

import numpy as np
import pytest
import sidereon as s

PERMISSIVE = s.ValidityMode.PERMISSIVE
STATION = (51.4769, 0.0, 0.046)
SPK = pathlib.Path(__file__).parent / "fixtures" / "spk" / "horizons_eros_type21.bsp"
HOUR = 3_600_000_000
DAY = 24 * HOUR


def _us(*fields):
    moment = dt.datetime(*fields, tzinfo=dt.timezone.utc)
    return int(moment.timestamp()) * 1_000_000


INSIDE = _us(2024, 6, 20, 12)
OUTSIDE = _us(2100, 1, 1)


def test_values_at_one_instant():
    calls = [
        s.sun_az_el,
        s.moon_az_el,
        s.moon_illumination,
        lambda *at, **rule: s.observe_body(*at, s.Target.sun(), **rule),
        lambda *at, **rule: s.observe_body(*at, s.Target.moon(), **rule),
    ]
    for call in calls:
        assert call(*STATION, INSIDE).ut1_degraded is None
        with pytest.raises(s.Ut1OutsideCoverageError):
            call(*STATION, OUTSIDE)
        assert call(*STATION, OUTSIDE, validity=PERMISSIVE).ut1_degraded == (
            "after_coverage"
        )


def test_elevations():
    for body in ("sun", "moon"):
        plain = getattr(s, f"{body}_elevation_deg")
        stated = getattr(s, f"{body}_elevation_deg_with_validity")
        look = getattr(s, f"{body}_az_el")
        assert stated(*STATION, INSIDE) == (plain(*STATION, INSIDE), None)
        assert plain(*STATION, INSIDE) == pytest.approx(
            look(*STATION, INSIDE).elevation_deg, abs=0.2
        )
        with pytest.raises(s.Ut1OutsideCoverageError):
            plain(*STATION, OUTSIDE)
        with pytest.raises(s.Ut1OutsideCoverageError):
            stated(*STATION, OUTSIDE)
        elevation, reason = stated(*STATION, OUTSIDE, validity=PERMISSIVE)
        assert -90.0 <= elevation <= 90.0
        assert reason == "after_coverage"
        with pytest.raises(ValueError):
            plain(120.0, 0.0, 0.0, INSIDE)


def test_searches():
    def transits(*window, **rule):
        return s.meridian_transits(s.TransitBody.sun(), *window, **rule)

    def transits_with_validity(*window, **rule):
        return s.meridian_transits_with_validity(s.TransitBody.sun(), *window, **rule)

    for plain, stated in [
        (s.find_sun_elevation_crossings, s.find_sun_elevation_crossings_with_validity),
        (
            s.find_moon_elevation_crossings,
            s.find_moon_elevation_crossings_with_validity,
        ),
        (s.find_moon_transits, s.find_moon_transits_with_validity),
        (transits, transits_with_validity),
    ]:
        found = plain(*STATION, INSIDE, INSIDE + 2 * DAY)
        events, reason = stated(*STATION, INSIDE, INSIDE + 2 * DAY)
        assert found and reason is None
        assert [repr(event) for event in events] == [repr(event) for event in found]
        with pytest.raises(s.Ut1OutsideCoverageError):
            plain(*STATION, OUTSIDE, OUTSIDE + 2 * DAY)
        with pytest.raises(s.Ut1OutsideCoverageError):
            stated(*STATION, OUTSIDE, OUTSIDE + 2 * DAY)
        events, reason = stated(
            *STATION, OUTSIDE, OUTSIDE + 2 * DAY, validity=PERMISSIVE
        )
        assert len(events) >= 2
        assert reason == "after_coverage"


def test_sunrise_and_sunset():
    # Greenwich on 2024-06-20: sunrise 03:43 and sunset 20:21 UTC.
    day = _us(2024, 6, 20)
    rise, down = s.find_sun_elevation_crossings(*STATION, day, day + DAY)
    assert (rise.kind, down.kind) == ("rising", "setting")
    assert abs(rise.time_unix_us - (day + 3 * HOUR + 43 * HOUR // 60)) < HOUR // 20
    assert abs(down.time_unix_us - (day + 20 * HOUR + 21 * HOUR // 60)) < HOUR // 20
    assert rise.elevation_deg == pytest.approx(-0.833, abs=1e-2)
    assert s.find_sun_elevation_crossings(*STATION, day, day + DAY, -30.0) == []


def test_moon_phase_angle():
    # Full Moon on 2024-04-23 23:49 UTC and new Moon on 2024-05-08 03:22 UTC.
    assert s.moon_phase_deg(_us(2024, 4, 23, 23, 49)) == pytest.approx(180.0, abs=0.5)
    new = s.moon_phase_deg(_us(2024, 5, 8, 3, 22))
    assert min(new, 360.0 - new) < 0.5
    full = [
        event.time_unix_us
        for event in s.moon_phases(_us(2024, 4, 20), _us(2024, 4, 28))
        if event.kind == s.MoonPhaseKind.FULL
    ]
    assert s.moon_phase_deg(full[0]) == pytest.approx(180.0, abs=1e-4)


def test_observation_at_time_scales():
    instant = s.Instant.from_unix_micros(INSIDE)
    resolved = instant.time_scales_with_tables(s.TimeTables.embedded())
    plain = s.observe_body(*STATION, INSIDE, s.Target.moon())
    for epoch in (instant, resolved):
        seen = s.observe_body_at_time_scales(*STATION, epoch, s.Target.moon())
        assert seen.horizontal.azimuth_deg == plain.horizontal.azimuth_deg
        assert seen.horizontal.elevation_deg == plain.horizontal.elevation_deg
    with pytest.raises(TypeError):
        s.observe_body_at_time_scales(*STATION, INSIDE, s.Target.moon())

    # UT1 later by 1 s turns the hour angle by 15.04 arcseconds.
    def at(offset):
        days = [s.Ut1Entry(60478 + day, offset) for day in range(5)]
        tables = s.TimeTables([s.LeapSecondEntry(57754, 37)], days)
        epoch = instant.time_scales_with_tables(tables)
        return s.observe_body_at_time_scales(*STATION, epoch, s.Target.sun())

    turned = at(1.0).hour_angle_deg - at(0.0).hour_angle_deg
    assert turned == pytest.approx(15.04 / 3600.0, rel=1e-2)

    pole = s.ObserveOptions(polar_motion=s.PolarMotion(1e-6, 1e-6))
    with pytest.raises(ValueError, match="polar_motion"):
        s.observe_body_at_time_scales(*STATION, instant, s.Target.sun(), pole)


def test_observation_of_a_kernel_body_states_the_rule():
    # The kernel has no Earth, so a call that passes the rule fails on the kernel.
    kernel = s.load_spk(SPK)
    with pytest.raises(s.Ut1OutsideCoverageError):
        s.observe_spk_body(*STATION, OUTSIDE, kernel, 20000433)
    with pytest.raises(ValueError, match="SPK") as refused:
        s.observe_spk_body(*STATION, OUTSIDE, kernel, 20000433, validity=PERMISSIVE)
    assert not isinstance(refused.value, s.Ut1OutsideCoverageError)


def test_positions_of_the_sun_and_moon():
    inside = np.array([INSIDE], dtype=np.int64)
    both = np.array([INSIDE, OUTSIDE], dtype=np.int64)
    plain = s.sun_moon_ecef(inside)
    assert plain.ut1_degraded is None
    with pytest.raises(s.Ut1OutsideCoverageError):
        s.sun_moon_ecef(both)
    permissive = s.sun_moon_ecef(both, validity=PERMISSIVE)
    assert permissive.ut1_degraded == "after_coverage"
    assert np.array_equal(permissive.sun[0], plain.sun[0])
    # The series of the inertial positions reads no UT1.
    assert s.sun_moon_eci(both).ut1_degraded is None

    tables = s.TimeTables.embedded()
    for call in (s.sun_moon_eci, s.sun_moon_ecef):
        assert np.array_equal(call(inside, tables=tables).moon, call(inside).moon)
    pole = s.PolarMotion.from_arcseconds(0.1, 0.4)
    turned = s.sun_moon_ecef(inside, polar_motion=pole)
    shift = np.linalg.norm(turned.moon - plain.moon)
    assert 0.0 < shift < 4.1e8 * 0.42 / 206264.8
    with pytest.raises(ValueError):
        s.sun_moon_ecef(both, polar_motion=[pole], validity=PERMISSIVE)
