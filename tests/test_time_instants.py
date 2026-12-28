"""Conversions of `ClockInstant`, calendar fields, Julian dates and coordinate time."""

import math

import pytest
import sidereon as s

SCALE = s.TimeScale
UTC = SCALE.UTC
GPST = SCALE.GPST
# 2020-06-25 09:00:00 as unix seconds, week 2111 and seconds since J2000.
UNIX = 1_593_075_600
NOON_J2000 = 946_728_000


def fields(calendar):
    return (
        calendar.year,
        calendar.month,
        calendar.day,
        calendar.hour,
        calendar.minute,
        calendar.second,
    )


def test_calendar_fields():
    calendar = s.CalendarDateTime(GPST, 2020, 6, 25, 9, 0, 0.5)
    instant = calendar.to_instant()
    assert instant == s.ClockInstant.from_civil(GPST, 2020, 6, 25, 9, 0, 0.5)
    assert s.ClockInstant.from_calendar(calendar) == instant
    assert instant.to_calendar() == calendar
    assert fields(calendar) == (2020, 6, 25, 9, 0, 0.5)
    assert calendar.scale == GPST
    assert "2020" in repr(calendar)

    leap = s.CalendarDateTime(UTC, 2016, 12, 31, 23, 59, 60.0)
    assert leap.second == 60.0
    for refused in [(2020, 13, 1), (2021, 2, 29), (2020, 6, 25, 24)]:
        with pytest.raises(ValueError):
            s.CalendarDateTime(UTC, *refused)
    with pytest.raises(ValueError):
        s.CalendarDateTime(UTC, 2020, 6, 25, 23, 59, 60.0)


def test_calendar_time_scales():
    tables = s.TimeTables.embedded()
    calendar = s.CalendarDateTime(UTC, 2020, 6, 25, 9)
    scales = calendar.to_time_scales()
    instant = s.Instant.from_utc(2020, 6, 25, 9)
    assert (scales.jd_whole, scales.tt_fraction, scales.ut1_fraction) == (
        instant.jd_whole,
        instant.tt_fraction,
        instant.ut1_fraction,
    )
    assert calendar.to_time_scales(tables=tables).ut1_fraction == scales.ut1_fraction
    assert scales.ut1_degraded is None

    far = s.CalendarDateTime(UTC, 2100, 1, 1)
    with pytest.raises(s.CoverageError):
        far.to_time_scales()
    permissive = far.to_time_scales(validity=s.ValidityMode.PERMISSIVE)
    assert permissive.ut1_degraded == "after_coverage"


def test_day_of_year():
    instant = s.ClockInstant.from_civil(UTC, 2020, 12, 31, 12, 0, 0.0)
    assert instant.to_day_of_year() == (2020, 366.5)
    assert s.ClockInstant.from_day_of_year(UTC, 2020, 366.5) == instant
    # A day after the end of the year is one of the next year.
    carried = s.ClockInstant.from_day_of_year(UTC, 2020, 367.0).to_calendar()
    assert fields(carried) == (2021, 1, 1, 0, 0, 0.0)
    with pytest.raises(ValueError):
        s.ClockInstant.from_day_of_year(UTC, 2020, math.nan)


def test_gnss_week():
    instant = s.ClockInstant.from_civil(GPST, 2020, 6, 25, 9, 0, 0.0)
    week = instant.to_gnss_week_tow()
    assert (week.system, week.week, week.tow_s) == (GPST, 2111, 378000.0)
    assert (
        s.ClockInstant.from_gnss_week_tow(week).to_calendar() == instant.to_calendar()
    )
    beidou = s.ClockInstant.from_civil(SCALE.BDT, 2020, 6, 25, 9, 0, 0.0)
    assert beidou.to_gnss_week_tow().week == 755
    with pytest.raises(ValueError):
        s.ClockInstant.from_civil(UTC, 2020, 6, 25, 9, 0, 0.0).to_gnss_week_tow()


def test_julian_date():
    instant = s.ClockInstant.from_civil(UTC, 2020, 6, 25, 9, 0, 0.0)
    date = instant.to_julian_date()
    assert (date.whole, date.fraction) == (2459025.5, 0.375)
    again = s.ClockInstant.from_julian_date(UTC, date)
    assert again.to_calendar() == instant.to_calendar()
    assert date.to_civil() == (2020, 6, 25, 9, 0, 0.0)

    seconds = date.j2000_seconds()
    assert seconds == UNIX - NOON_J2000
    assert s.JulianDate.from_j2000_seconds(seconds) == date
    later = date.add_seconds(86_400.0 + 21_600.0)
    assert (later.whole, later.fraction) == (2459026.5, 0.625)
    assert later.seconds_since(date) == 108_000.0
    for refused in (math.nan, math.inf):
        with pytest.raises(ValueError):
            date.add_seconds(refused)
        with pytest.raises(ValueError):
            s.JulianDate.from_j2000_seconds(refused)


def test_j2000_seconds():
    instant = s.ClockInstant.from_civil(GPST, 2020, 6, 25, 9, 0, 0.5)
    seconds = UNIX - NOON_J2000
    assert instant.to_j2000_seconds() == seconds + 0.5
    whole = s.ClockInstant.from_whole_j2000_seconds(GPST, seconds)
    assert whole.to_whole_j2000_seconds() == seconds
    assert s.ClockInstant.from_j2000_seconds(GPST, float(seconds)).to_calendar() == (
        whole.to_calendar()
    )
    with pytest.raises(ValueError):
        instant.to_whole_j2000_seconds()
    assert instant.to_whole_j2000_seconds(rounding=s.TimeRounding.FLOOR) == seconds
    with pytest.raises(ValueError):
        s.ClockInstant.from_j2000_seconds(GPST, math.nan)


def test_unix_counts_of_the_own_scale():
    instant = s.ClockInstant.from_civil(GPST, 2020, 6, 25, 9, 0, 0.0)
    assert instant.unix_seconds() == UNIX
    assert instant.unix_microseconds() == UNIX * 10**6
    assert instant.unix_nanoseconds() == UNIX * 10**9
    for name, count in [
        ("from_unix_seconds", UNIX),
        ("from_unix_microseconds", UNIX * 10**6),
        ("from_unix_nanoseconds", UNIX * 10**9),
    ]:
        made = getattr(s.ClockInstant, name)(GPST, count)
        assert made.to_calendar() == instant.to_calendar(), name


def test_unix_counts_in_utc():
    # GPS time is 18 s ahead of UTC in 2020.
    instant = s.ClockInstant.from_civil(GPST, 2020, 6, 25, 9, 0, 18.0)
    assert instant.to_utc_unix_seconds() == UNIX
    assert instant.to_utc_unix_microseconds() == UNIX * 10**6
    assert instant.to_utc_unix_nanoseconds() == UNIX * 10**9
    for name, count in [
        ("from_utc_unix_seconds", UNIX),
        ("from_utc_unix_microseconds", UNIX * 10**6),
        ("from_utc_unix_nanoseconds", UNIX * 10**9),
    ]:
        made = getattr(s.ClockInstant, name)(GPST, count)
        assert made.to_calendar() == instant.to_calendar(), name


def test_rounding_is_stated():
    instant = s.ClockInstant.from_civil(UTC, 2020, 6, 25, 9, 0, 0.75)
    for name in ("unix_seconds", "to_utc_unix_seconds"):
        count = getattr(instant, name)
        with pytest.raises(ValueError):
            count()
        assert count(rounding=s.TimeRounding.FLOOR) == UNIX
        assert count(rounding=s.TimeRounding.NEAREST) == UNIX + 1
        with pytest.raises(ValueError):
            count(leap_second=s.LeapSecondHandling.FOLLOWING_SECOND)
    assert {s.TimeRounding.FLOOR: 1}[s.TimeRounding.FLOOR] == 1


def test_an_instant_inside_a_leap_second():
    leap = s.ClockInstant.from_civil(UTC, 2016, 12, 31, 23, 59, 60.0)
    with pytest.raises(ValueError):
        leap.to_utc_unix_seconds()
    with pytest.raises(ValueError):
        leap.to_utc_unix_seconds(rounding=s.TimeRounding.FLOOR)
    following = leap.to_utc_unix_seconds(
        rounding=s.TimeRounding.FLOOR,
        leap_second=s.LeapSecondHandling.FOLLOWING_SECOND,
    )
    assert following == 1_483_228_800


def test_civil_dates():
    assert s.civil_from_j2000_seconds(0) == (2000, 1, 1, 12, 0, 0)
    assert s.civil_from_j2000_seconds(UNIX - NOON_J2000) == (2020, 6, 25, 9, 0, 0)
    assert s.julian_day_number(2000, 1, 1) == 2_451_545
    assert s.civil_from_julian_day_number(2_451_545) == (2000, 1, 1)
    with pytest.raises(ValueError):
        s.julian_day_number(2021, 2, 29)


def test_label_states_time():
    assert s.label_states_time(1000.0, 1000.0, GPST)
    assert not s.label_states_time(1000.0, 1001.0, GPST)
    assert not s.label_states_time(math.nan, 1000.0)
    # The label 09:00:18 in GPS time is 09:00:00 in UTC.
    utc = float(UNIX - NOON_J2000)
    assert s.label_states_time(utc + 18.0, utc, UTC)


def test_coordinate_time():
    # The scales agree at 1977-01-01 00:00:32.184, and TCB - TDB has 6.55e-5 s there.
    origin = 2_443_144.5003725
    assert s.tt_to_tcg_jd(origin) == pytest.approx(origin, abs=1e-9)
    tt = origin + 10_000.0
    tcg = s.tt_to_tcg_jd(tt)
    assert (tcg - tt) * 86400 == pytest.approx(6.969290134e-10 * 1e4 * 86400, abs=1e-4)
    assert s.tcg_to_tt_jd(tcg) == pytest.approx(tt, abs=1e-9)
    tcb = s.tdb_to_tcb_jd(tt)
    assert (tcb - tt) * 86400 == pytest.approx(1.550519768e-8 * 1e4 * 86400, abs=1e-3)
    assert s.tcb_to_tdb_jd(tcb) == pytest.approx(tt, abs=1e-9)
    for convert in (s.tt_to_tcg_jd, s.tcg_to_tt_jd, s.tdb_to_tcb_jd, s.tcb_to_tdb_jd):
        with pytest.raises(ValueError):
            convert(math.nan)


def test_ut1_coverage():
    info = s.ut1_coverage_info()
    assert info.covers_jd_tt(info.first_jd_tt)
    assert not info.covers_jd_tt(info.last_jd_tt + 1.0)
    assert not info.covers_jd_tt(math.nan)
    assert s.check_ut1_coverage(2_459_025.5) is None
    with pytest.raises(s.CoverageError):
        s.check_ut1_coverage(info.last_jd_tt + 1.0)
    permissive = s.ValidityMode.PERMISSIVE
    after = s.check_ut1_coverage(info.last_jd_tt + 1.0, validity=permissive)
    assert after == "after_coverage"
    before = s.check_ut1_coverage(info.first_jd_tt - 1.0, validity=permissive)
    assert before == "before_coverage"


def test_coverage_of_stated_tables():
    embedded = s.TimeTables.embedded()
    assert embedded.ut1_coverage().entries == s.ut1_coverage_info().entries
    assert embedded.leap_second_table().entries == s.leap_second_table_info().entries

    short = s.TimeTables(
        [s.LeapSecondEntry(57754, 37)],
        [s.Ut1Entry(59000, -0.2), s.Ut1Entry(59001, -0.2)],
    )
    coverage = short.ut1_coverage()
    assert (coverage.first_mjd, coverage.last_mjd, coverage.entries) == (
        59000,
        59001,
        2,
    )
    assert s.check_ut1_coverage(2_459_001.0, coverage=coverage) is None
    with pytest.raises(s.CoverageError):
        s.check_ut1_coverage(2_459_025.5, coverage=coverage)
