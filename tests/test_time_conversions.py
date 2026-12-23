"""Epochs keep their digits, their leap seconds and their typed refusals."""

import datetime as dt

import numpy as np
import pytest
import sidereon
import sidereon.data
import sidereon.ntrip

UTC = sidereon.TimeScale.UTC
GPST = sidereon.TimeScale.GPST
# 2017-01-01T00:00:00 as a count of UTC seconds since J2000.
AFTER_LEAP_J2000_S = 536_500_800


def _sp3_with_first_epoch(epoch_line, system="UTC"):
    header = sidereon.PreciseEphemerisSample("G01", 0.0, [2.0e7, 1.0e6, 3.0e5])
    assert header.satellite == "G01"
    return (
        "#dP2016 12 31 23 59  0.00000000       1 ORBIT IGS14 FIT  TST\n"
        "## 1929 604740.00000000   900.00000000 57753 0.9993055555556\n"
        "+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n"
        "++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n"
        f"%c G  cc {system} ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n"
        "%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n"
        "%f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n"
        "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n"
        "%i    0    0    0    0      0      0      0      0         0\n"
        "%i    0    0    0    0      0      0      0      0         0\n"
        f"{epoch_line}\n"
        "PG01  20000.000000   1000.000000    300.000000    100.000000\n"
        "EOF\n"
    )


@pytest.mark.parametrize("fraction", [0.0, 0.25, 0.5])
def test_a_leap_second_label_counts_as_the_second_after_it(fraction):
    second = f"{60 + fraction:11.8f}"
    sp3 = sidereon.load_sp3(
        _sp3_with_first_epoch(f"*  2016 12 31 23 59 {second}").encode()
    )
    (epoch,) = sp3.prediction_summary().epochs
    assert epoch.epoch_j2000_seconds == AFTER_LEAP_J2000_S + fraction


@pytest.mark.parametrize(
    ("jd_whole", "fraction", "second"),
    [
        (2_457_753.5, 0.0, AFTER_LEAP_J2000_S - 86_400),
        (2_457_753.5, 86_399 / 86_400, AFTER_LEAP_J2000_S - 1),
        # The two stored forms of 23:59:60, and 23:59:60.5.
        (2_457_753.5, 1.0, AFTER_LEAP_J2000_S),
        (2_457_754.5, -1 / 86_400, AFTER_LEAP_J2000_S),
        (2_457_754.5, -0.5 / 86_400, AFTER_LEAP_J2000_S),
        (2_457_754.5, 0.0, AFTER_LEAP_J2000_S),
        (2_451_544.5, 0.5 + 0.25 / 86_400, 0),
    ],
)
def test_the_second_of_a_persisted_sp3_epoch(jd_whole, fraction, second):
    record = {"jd_whole": jd_whole, "jd_fraction": fraction}
    assert sidereon.data._j2000_second_key(record) == second


def test_a_persisted_nanosecond_epoch_is_split_at_midnight():
    split = sidereon.data._merge_epoch_split
    for nanos, expected in (
        (0, (2_451_544.5, 0.5)),
        (-43_200 * 10**9, (2_451_544.5, 0.0)),
        (43_200 * 10**9 + 1, (2_451_545.5, 1 / 86_400_000_000_000)),
    ):
        fields = {"time_scale": "GPST", "nanos_since_j2000": nanos}
        assert split(fields, "epoch", set()) == expected
    fields = {"time_scale": "GPST", "nanos_since_j2000": 2**127}
    with pytest.raises(ValueError, match="epoch nanoseconds are out of range"):
        split(fields, "epoch", set())


def test_scalar_sample_epochs_keep_their_digits():
    for seconds in (0.0, 772_140_930.5, -119_908_794.5, 0.1, 1e-9, 536_500_799.75):
        for scale in (GPST, UTC):
            sample = sidereon.PreciseEphemerisSample(
                "G01", seconds, [2.0e7, 1.0e6, 3.0e5], time_scale=scale
            )
            assert sample.epoch_j2000_seconds == seconds
            assert sample.epoch.scale == scale
    sample = sidereon.PreciseEphemerisSample("G01", 772_140_930.5, [2.0e7, 1.0e6, 3e5])
    # 7,300.5 days and 19 weeks of days lie between the two epochs.
    assert sample.epoch.gps_seconds == 772_140_930.5 + 630_763_200.0


def test_from_utc_rounds_to_the_nearest_microsecond():
    from_utc = sidereon.Instant.from_utc
    assert from_utc(2020, 1, 1, 0, 0, 1.0000005).unix_micros == 1_577_836_801_000_001
    # A second that rounds to 60 carries into the next minute.
    assert from_utc(2016, 12, 30, 23, 59, 59.9999996).unix_micros == (
        1_483_142_400_000_000
    )
    for fields in (
        (2016, 12, 31, 23, 59, 60.25),
        (2016, 12, 30, 23, 59, 60.0),
        (2016, 13, 1),
        (2016, 256 + 12, 1),
        (2016, 2, 30),
        (2016, 1, 1, 24),
    ):
        with pytest.raises(ValueError, match="UTC calendar field out of range"):
            from_utc(*fields)
    with pytest.raises(ValueError) as refused:
        from_utc(2016, 12, 31, 23, 59, 60.25)
    assert refused.value.detail["family"] == "TimeConversionError"
    assert refused.value.detail["kind"] == "invalid_leap_second"


def test_split_dates_have_a_day_fraction():
    # TT is on the next day while TAI is still on this one.
    instant = sidereon.Instant.from_utc(2020, 1, 1, 11, 59, 59.0)
    for split in (instant.tt_jd_split, instant.ut1_jd_split, instant.tdb_jd_split):
        assert 0.0 <= split.fraction < 1.0
    assert instant.tt_jd_split.jd == instant.tt_jd
    # The label of an inserted second keeps the form that names it.
    label = sidereon.split_julian_date(2016, 12, 31, 23, 59, 60.0)
    assert (label.whole, label.fraction) == (2_457_753.5, 1.0)


@pytest.mark.parametrize("seconds", [-61, -1, 1, 61, 19 * 60 + 32])
def test_aware_datetime_with_a_seconds_offset(seconds):
    offset = dt.timedelta(seconds=seconds, microseconds=7)
    local = dt.datetime(2017, 1, 1, 0, 0, 3, 125_000, dt.timezone(offset))
    got = sidereon.ClockInstant.from_datetime(local, UTC)
    naive = local.astimezone(dt.timezone.utc).replace(tzinfo=None)
    assert got == sidereon.ClockInstant.from_datetime(naive, UTC)


def test_aware_datetime_out_of_the_calendar_is_refused():
    late = dt.datetime(9999, 12, 31, 23, 59, 59, tzinfo=dt.timezone.min)
    with pytest.raises(sidereon.Iso8601Error):
        sidereon.ClockInstant.from_datetime(late, UTC)


def test_a_negative_mjd_fraction_is_a_date_and_not_a_leap_second_label():
    # Half a second before the midnight that follows an inserted second.
    mjd = sidereon.ModifiedJulianDateSplit(UTC, 57_754.0, -0.5 / 86_400)
    instant = sidereon.ClockInstant.from_mjd_split(mjd)
    assert instant.jd_whole == 2_457_753.5
    assert instant.to_iso8601(1) == "2016-12-31T23:59:59.5Z"


def test_troposphere_refuses_times_before_the_leap_second_table():
    first = -315_619_200_000_000
    assert all(np.isfinite(sidereon.tropo_mapping_factors(0.5, 0.7, 100.0, first)))
    with pytest.raises(ValueError, match="1960-01-01") as refused:
        sidereon.tropo_mapping_factors(0.5, 0.7, 100.0, first - 1)
    assert refused.value.detail["kind"] == "before_leap_second_table"


def test_gps_week_of_a_datetime():
    week_of = sidereon.ntrip._default_week_of
    start = dt.datetime(2017, 1, 1, tzinfo=dt.timezone.utc)
    assert week_of(start) == (1930, 18.0)
    assert week_of(start - dt.timedelta(microseconds=1)) == (1930, 16.999999)
    assert week_of(start.replace(tzinfo=None)) == (1930, 18.0)


def test_observation_epochs_name_real_leap_seconds():
    for fields in ((2016, 12, 31, 23, 59, 60.5), (2017, 1, 1, 2, 59, 60.5)):
        assert sidereon.ObsEpochTime(*fields).second == 60.5
    for fields in (
        (2016, 12, 30, 23, 59, 60.0),
        (2016, 12, 31, 2, 59, 60.0),
        (2016, 12, 31, 22, 59, 60.0),
    ):
        with pytest.raises(ValueError, match="invalid civil observation epoch"):
            sidereon.ObsEpochTime(*fields)
