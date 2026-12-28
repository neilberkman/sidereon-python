# ruff: noqa: E501
"""The package makes every time through the engine's conversions.

A conversion written here from day lengths, epoch constants or the parts of a
split Julian date can lose bits, miss a leap second or misread a ``:60`` label.
This test reads the Rust and Python sources and refuses the constants and forms
such code is made of. A line that matches for another reason is listed in
``ALLOWED`` with that reason.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Names that hold a time, a date or a scale.
TIME = (
    r"(?:[a-z0-9_]*_)?(?:s|ms|us|ns|sec|secs|seconds?|minutes?|mins?|hours?|days?|weeks?"
    r"|nanos|micros|millis|nanoseconds?|microseconds?|milliseconds?|unix|utc|tai|gpst?"
    r"|tt|tdb|bdt|gst|sod|sow|tow|mjd|jd|epoch|j2000)(?:_[a-z0-9]+)?"
)
CAST = r"(?:\s+as\s+\w+|\.0)?[)\]\"']*"

FORMS = {
    "named time constant": (
        r"\b(?:J2000_JD|(?:\w+_)?PER_(?:DAY|WEEK|HOUR|MINUTE)|UNIX_EPOCH\w*"
        r"|\w*EPOCH_(?:JD|MJD|UNIX)\w*|MJD_\w*(?:JD|EPOCH)\w*|DAY|DAY_S|WEEK|(?<!\")EPOCH(?! OF|\")"
        r"|(?:NANOS|NANOSECONDS|MICROS|MICROSECONDS|MILLIS|MILLISECONDS)_PER_SECOND)\b"
    ),
    "arithmetic on a split date": (
        r"\b(?:jd_whole|mjd_whole|jd_fraction|[a-z0-9]*_?fraction)\b[\"'\])]*"
        r"(?:\(\))?\s*(?:[*/]|[-+](?!>))"
        r"|(?:[*/]|(?<![-\w])[-+])\s*[\w.\[\"'(]*\b(?:jd_whole|mjd_whole|(?:\w+_)?fraction)\b"
        r"|\b(?:jd_whole|mjd_whole|jd_fraction|fraction)\.(?:mul_add|add|sub|mul|div)\("
        r"|\b(\w+)\.0 [-+] \1\.1\b|\bjd\w*\.(?:floor|round|trunc|fract)\(\)"
    ),
    "split date built from its fields": r"\bJulianDateSplit\s*\{",
    "part of a conversion": (
        r"\b(?:seconds_between_splits|j2000_seconds_from_split"
        r"|split_julian_date_from_j2000_seconds|civil_from_julian_day_number"
        r"|julian_day_number|div_euclid|rem_euclid)\b"
    ),
    "product of unit lengths": (
        r"\b(?:24|60|3_?600)(?:\.0*)?(?:_?[fiu]\d+)?\s*\*\s*(?:24|60|3_?600)(?:\.0*)?(?![\d.])"
    ),
    "hours or minutes in seconds": (
        rf"\b{TIME}{CAST}\s*(?:[*/%]|//)\s*(?:60|1_?440|3_?600)(?:\.0*)?(?![\d.])"
        r"|\b[hm]\s*\*\s*(?:60|3_?600)(?:\.0*)?(?![\d.])"
    ),
    "thousand between units of time": (
        rf"\b{TIME}{CAST}\s*(?:[*/%]|//)\s*1_?000(?:\.0*)?(?![\d.])"
        rf"|\b{TIME}\.\w+_(?:mul|div|rem)\(\s*1_?000\b"
    ),
    "power of ten between units of time": (
        r"\b10(?:\.0*)?(?:_?[fiu]\d+)?\)?\s*(?:\*\*|\.\w*pow\w*\()\s*-?[369]\b"
    ),
    "leap seconds or offset of a scale": (
        rf"\b{TIME}{CAST}\s*[-+]\s*(?:14|18|19|3[2-7])(?:\.0*)?(?![\d.])"
    ),
    "half days, days of hours or thousands": (
        rf"\b{TIME}{CAST}\s*(?:[*/%]|//)\s*(?:24(?:\.0*)?|1(?:\.0*)?[eE][+-]?0*3)(?![\d.])"
        rf"|\b{TIME}\.mul_add\(\s*(?:1_?000(?:\.0*)?|1(?:\.0*)?[eE]3)\b"
        r"|\b43_?200(?:\.0*)?(?![\d.])"
    ),
    "leap seconds by name": (
        r"[-+]\s*(?:\w+(?:::\w+)*\()?(?:\w+\.)*(?:leap\w*|\w+_minus_\w+)\b"
        r"|\b(?:leap\w*|\w+_minus_\w+)\s+[-+]\s"
    ),
    "calendar by day counts": (
        r"\b(?:365|365\.25|1_?461|146_?097|36_?525(?:\.0)?)\s*[*/]|[*/]\s*"
        r"(?:365\.25|1_?461|146_?097|36_?525(?:\.0)?)(?![\d.])|\bjd\w*\b.*\)\.floor\(\)"
        r"|\)\.days\b"
    ),
    "conversion of another library": (
        r"\b(?:timegm|mktime|gmtime|fromtimestamp|utcfromtimestamp|total_seconds|toordinal"
        r"|fromordinal|timestamp\w*|num_(?:micro|milli|nano)?seconds|as_(?:micros|millis|nanos"
        r"|secs\w*)|(?<!Duration::)(?<!Instant::)(?<!fn )from_(?:micros|millis|nanos|secs\w*))\("
        r"|\btimedelta\("
    ),
    "epoch as a calendar date": r"datetime\(\s*(?:1970|1980|1999|2000|2006)\s*,",
}

# Values that only a time conversion uses, however the number is written.
_SECONDS = {
    "length of a day or week": (86_400, 604_800),
    "J2000 or its midnight": (946_684_800, 946_727_935.816, 946_728_000),
    "MJD or GPS epoch": (315_964_800, 315_964_782, 315_964_819),
}
VALUES = {
    value * 10**power: name
    for name, values in _SECONDS.items()
    for value in values
    for power in (0, 3, 6, 9)
}
VALUES.update(
    {
        2_451_544: "J2000 or its midnight",
        2_451_544.5: "J2000 or its midnight",
        2_451_545: "J2000 or its midnight",
        51_544: "J2000 or its midnight",
        51_544.5: "J2000 or its midnight",
        40_587: "Unix epoch as a day number",
        719_163: "Unix epoch as a day number",
        2_440_587: "Unix epoch as a day number",
        2_440_587.5: "Unix epoch as a day number",
        2_440_588: "Unix epoch as a day number",
        2_400_000: "MJD or GPS epoch",
        2_400_000.5: "MJD or GPS epoch",
        2_400_001: "MJD or GPS epoch",
        44_244: "MJD or GPS epoch",
        2_444_244: "MJD or GPS epoch",
        2_444_244.5: "MJD or GPS epoch",
        32.184: "leap seconds or offset of a scale",
        51.184: "leap seconds or offset of a scale",
        1e6: "steps of Unix time",
        1e9: "steps of Unix time",
        1e-6: "steps of Unix time",
        1e-9: "steps of Unix time",
    }
)
NUMBER = re.compile(
    r"(?<!\w)(?<!(?<!\.)\.)(\d[\d_]*(?:\.(?![A-Za-z_.])[\d_]*)?(?:[eE][+-]?\d+)?)(?:_?[fiu]\d+)?(?![\w.])"
)

STEP_LIMIT = "default limit on the number of integrator steps"
INTEGRATOR = "default tolerance or step length of an integrator"
EXPECTED = "expected value of a unit test, formed apart from the engine"
WAIT = "waiting time or time limit in seconds, a duration"
OFFERED = "the conversion of the engine, offered under its name"
SAMPLE = "epoch of a sample, kept closer than the split at midnight of the engine"

# (file, line without surrounding space, reason)
ALLOWED: list[tuple[str, str, str]] = [
    (
        "src/acquisition.rs",
        "DEFAULT_PRODUCT_RETRY_WAIT.as_secs_f64(),",
        WAIT,
    ),
    (
        "src/acquisition.rs",
        "DEFAULT_PRODUCT_STALL_TIMEOUT.as_secs_f64(),",
        WAIT,
    ),
    (
        "src/acquisition.rs",
        "DEFAULT_PRODUCT_TOTAL_TIMEOUT.as_secs_f64(),",
        WAIT,
    ),
    (
        "src/exact_cache.rs",
        "ExactCacheFlightStep::Wait(delay) => Ok((None, None, Some(delay.as_secs_f64()))),",
        WAIT,
    ),
    (
        "src/exact_cache.rs",
        "DEFAULT_EXACT_CACHE_LOCK_TIMEOUT.as_secs_f64(),",
        WAIT,
    ),
    (
        "src/exact_cache.rs",
        "ExactCachePruneOptions::default().path_grace.as_secs_f64(),",
        WAIT,
    ),
    (
        "src/exact_cache.rs",
        "timing.poll_interval.as_secs_f64(),",
        WAIT,
    ),
    (
        "src/exact_cache.rs",
        "timing.heartbeat_interval.as_secs_f64(),",
        WAIT,
    ),
    (
        "src/exact_cache.rs",
        "timing.liveness_timeout.as_secs_f64(),",
        WAIT,
    ),
    (
        "src/exact_cache.rs",
        "timing.wait_timeout.as_secs_f64(),",
        WAIT,
    ),
    (
        "src/propagation.rs",
        "const LONG_SGP4_MINUTES: f64 = 1.0e6;",
        "minutes from an epoch, a duration",
    ),
    (
        "src/ephemeris.rs",
        "use sidereon_core::constants::J2000_JD;",
        SAMPLE,
    ),
    (
        "src/ephemeris.rs",
        "const SECONDS_PER_DAY: f64 = 86_400.0;",
        SAMPLE,
    ),
    (
        "src/ephemeris.rs",
        "const NANOS_PER_SECOND: i128 = 1_000_000_000;",
        SAMPLE,
    ),
    (
        "src/ephemeris.rs",
        "let fraction_nanos = (fraction * NANOS_PER_SECOND as f64).round();",
        SAMPLE,
    ),
    (
        "src/ephemeris.rs",
        "if whole_seconds_in_range && fraction.mul_add(NANOS_PER_SECOND as f64, -fraction_nanos) == 0.0 {",
        SAMPLE,
    ),
    (
        "src/ephemeris.rs",
        "let nanos = whole as i128 * NANOS_PER_SECOND + fraction_nanos as i128;",
        SAMPLE,
    ),
    (
        "src/ephemeris.rs",
        "let days = seconds / SECONDS_PER_DAY;",
        SAMPLE,
    ),
    (
        "src/ephemeris.rs",
        "let day_jd = J2000_JD + nearest_day;",
        SAMPLE,
    ),
    (
        "src/ephemeris.rs",
        "let seconds_from_day = (-nearest_day).mul_add(SECONDS_PER_DAY, seconds);",
        SAMPLE,
    ),
    (
        "src/ephemeris.rs",
        "let mut jd = day_jd + seconds_from_day / SECONDS_PER_DAY;",
        SAMPLE,
    ),
    (
        "src/ephemeris.rs",
        "if matches!(jd.rem_euclid(1.0), 0.5 | 0.625) {",
        SAMPLE,
    ),
    (
        "src/ephemeris.rs",
        "let residual_s = (day_jd - jd).mul_add(SECONDS_PER_DAY, seconds_from_day);",
        SAMPLE,
    ),
    (
        "src/ephemeris.rs",
        "(jd, residual_s / SECONDS_PER_DAY)",
        SAMPLE,
    ),
    (
        "src/ephemeris.rs",
        "(J2000_JD + whole_days, days - whole_days)",
        SAMPLE,
    ),
    (
        "src/frames.rs",
        "use sidereon_core::constants::SECONDS_PER_DAY;",
        "import for Delta-T",
    ),
    (
        "src/frames.rs",
        "Ok((ts.tt_fraction - ts.ut1_fraction) * SECONDS_PER_DAY)",
        "Delta-T, the difference of two day fractions in seconds",
    ),
    (
        "src/propagation.rs",
        "let seconds = (end_us as f64 - start_us as f64) * 1.0e-6 * satellites as f64;",
        "size of a search, to decide whether the interpreter is released",
    ),
    (
        "src/propagation.rs",
        "seconds > 86_400.0 || seconds / step_seconds >= 2_000.0",
        "size of a search, to decide whether the interpreter is released",
    ),
    (
        "src/propagation.rs",
        "(self.los_unix_us - self.aos_unix_us) as f64 / 1.0e6",
        "duration of a pass",
    ),
    (
        "src/propagation.rs",
        "(self.pass.los_unix_us - self.pass.aos_unix_us) as f64 / 1.0e6",
        "duration of a pass",
    ),
    (
        "src/rinex_clock.rs",
        "use sidereon_core::constants::MICROSECONDS_PER_SECOND;",
        "import for the second field of a datetime",
    ),
    (
        "src/rinex_clock.rs",
        "f64::from(second) + microsecond / MICROSECONDS_PER_SECOND,",
        "second field of a datetime with its microseconds",
    ),
    (
        "src/tropo.rs",
        "const J2000_UNIX_US: i64 = 946_728_000_000_000;",
        EXPECTED,
    ),
    (
        "src/tropo.rs",
        "+ i128::from(gps_minus_utc_s) * 1_000_000;",
        EXPECTED,
    ),
    (
        "src/tropo.rs",
        "for second in 0..86_400 {",
        EXPECTED,
    ),
    (
        "src/tropo.rs",
        "let utc = start + second * 1_000_000;",
        EXPECTED,
    ),
    (
        "src/tropo.rs",
        "Instant::from_nanos(TimeScale::Gpst, us * 1_000)",
        EXPECTED,
    ),
    (
        "python/sidereon/data.py",
        "target = _normalize_date(date) + _dt.timedelta(days=predicted_day_offset(center))",
        "calendar day of a prediction",
    ),
    (
        "python/sidereon/data.py",
        "return _dt.timedelta(minutes=minutes)",
        "delay of a publication, a duration",
    ),
    (
        "python/sidereon/data.py",
        "normalized = (normalized + _dt.timedelta(seconds=1)).replace(microsecond=0)",
        "next whole second of a datetime",
    ),
    (
        "python/sidereon/data.py",
        "age_s = (_dt.datetime.now(_dt.timezone.utc) - fetched_at).total_seconds()",
        "age of a cached file, a duration",
    ),
    (
        "python/sidereon/distribution.py",
        "interval = int((map_epochs[1] - map_epochs[0]).total_seconds())",
        "interval of two maps, a duration",
    ),
    (
        "python/sidereon/ntrip.py",
        "unix_epoch = _dt.datetime.fromtimestamp(0, _dt.timezone.utc)",
        "whole microseconds of a datetime, which the engine converts",
    ),
    (
        "python/sidereon/ntrip.py",
        "unix_us = (utc - unix_epoch) // _dt.timedelta(microseconds=1)",
        "whole microseconds of a datetime, which the engine converts",
    ),
    (
        "python/sidereon/data.py",
        "return -86_400",
        "day offset of a catalog issue in seconds",
    ),
    (
        "python/sidereon/data.py",
        "max_age_s: float = 86_400.0,",
        "default age limit of a cached file",
    ),
    (
        "python/sidereon/data.py",
        "sidereon.TimeScale.UTC, sidereon.TimeScale.TAI, jd_whole + 1.0",
        "following midnight, to read the leap second table",
    ),
    (
        "python/sidereon/data.py",
        "or jd_whole - _math.floor(jd_whole) != 0.5",
        "check that a persisted day is a midnight",
    ),
    (
        "python/sidereon/data.py",
        "fraction >= -1.0 / 86_400.0 and _positive_leap_second_day(jd_whole - 1.0)",
        "check of the range of a persisted :60 label",
    ),
    (
        "python/sidereon/distribution.py",
        'return {"S": value, "M": value * 60, "H": value * 3600, "D": value * 86400}.get(',
        "length of a sampling interval",
    ),
    (
        "python/sidereon/ntrip.py",
        "now.hour, now.minute, now.second + now.microsecond / 1e6",
        "second field of the clock with its microseconds",
    ),
    (
        "src/frames.rs",
        "j2000_seconds as core_j2000_seconds, j2000_seconds_from_split,",
        OFFERED,
    ),
    (
        "src/frames.rs",
        "second_of_day as core_second_of_day, seconds_between_splits,",
        OFFERED,
    ),
    (
        "src/frames.rs",
        "j2000_seconds_from_split(self.whole, self.fraction)",
        OFFERED,
    ),
    (
        "src/frames.rs",
        "seconds_between_splits(self.whole, self.fraction, earlier.whole, earlier.fraction)",
        OFFERED,
    ),
    (
        "src/time_labels.rs",
        "fn civil_from_julian_day_number(julian_day_number: i64) -> (i64, i64, i64) {",
        OFFERED,
    ),
    (
        "src/time_labels.rs",
        "time::civil_from_julian_day_number(julian_day_number)",
        OFFERED,
    ),
    (
        "src/time_labels.rs",
        "fn julian_day_number(year: i32, month: u8, day: u8) -> PyResult<i64> {",
        OFFERED,
    ),
    (
        "src/time_labels.rs",
        "Ok(time::scales::julian_day_number(",
        OFFERED,
    ),
    (
        "src/time_labels.rs",
        "m.add_function(wrap_pyfunction!(civil_from_julian_day_number, m)?)?;",
        OFFERED,
    ),
    (
        "src/time_labels.rs",
        "m.add_function(wrap_pyfunction!(julian_day_number, m)?)?;",
        OFFERED,
    ),
    (
        "python/sidereon/__init__.py",
        "civil_from_julian_day_number,",
        OFFERED,
    ),
    (
        "python/sidereon/__init__.py",
        "julian_day_number,",
        OFFERED,
    ),
]


def _sources():
    yield from sorted((ROOT / "src").rglob("*.rs"))
    yield from sorted((ROOT / "python" / "sidereon").glob("*.py"))


def _code_lines(path, text):
    """Lines of code with their numbers: no comments, no docstrings."""
    quoted = False
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if path.suffix == ".rs":
            if stripped.startswith("//"):
                continue
            stripped = re.sub(r"\s+// .*$", "", stripped)
            # The values it shows are compared with the engine's by a unit test.
            stripped = re.sub(r'text_signature = "(?:[^"\\]|\\.)*"', "", stripped)
        else:
            marks = stripped.count('"""')
            if quoted or marks:
                quoted ^= marks % 2 == 1
                continue
            if stripped.startswith("#"):
                continue
            stripped = re.sub(r"\s+# .*$", "", stripped)
        yield number, stripped


def _findings(path, text):
    return [
        (number, line, name)
        for number, line in _code_lines(path, text)
        for name in _names(line)
    ]


HEXADECIMAL = re.compile(r"\b0[xX]([0-9a-fA-F_]+?)(?:_?[iu]\d+)?\b")
# A constant of the engine passed on under its name.
EXPORT = re.compile(r'(?:[A-Z]\w*,\s*)+|"\w+",|m\.add\("(\w+)", \1\)\?;')


def _names(line):
    if EXPORT.fullmatch(line):
        return []
    names = [name for name, form in FORMS.items() if re.search(form, line)]
    written = [match[1].replace("_", "") for match in NUMBER.finditer(line)]
    values = [float(number) for number in written]
    values += [
        float(int(number.replace("_", ""), 16)) for number in HEXADECIMAL.findall(line)
    ]
    for value in values:
        # A number a decimal rounds to is the same number.
        names += [name for known, name in VALUES.items() if value == float(known)]
    return names


def test_no_time_conversion_is_written_by_hand():
    allowed = {(file, line) for file, line, _ in ALLOWED}
    used = set()
    refused = []
    for path in _sources():
        file = path.relative_to(ROOT).as_posix()
        for number, line, name in _findings(path, path.read_text(encoding="utf-8")):
            if (file, line) in allowed:
                used.add((file, line))
            else:
                refused.append(f"{file}:{number}: {name}: {line}")
    assert not refused, (
        "use the conversions of sidereon_core::astro::time, or add the line to "
        "ALLOWED with a reason:\n" + "\n".join(refused)
    )
    assert not allowed - used, "entries of ALLOWED that match no line"


def test_every_exception_has_a_reason():
    assert all(reason.strip() for _, _, reason in ALLOWED)
    assert len({(file, line) for file, line, _ in ALLOWED}) == len(ALLOWED)


# Other spellings of the same conversions.
RUST_FORMS = [
    "let d = t_s / 86400f64;",
    "let t = d * 0x15180 as f64;",
    "let s = (day * 24 + hour) * 3600;",
    "let us = millis * 1000;",
    "let ns = (sec * 1_000_000_000u64) + nsec;",
    "let tt = tai_s + 32.0 + 0.184;",
    "let utc = gps_s - f64::from(leap);",
    "let gps_week = (jd - 2444244.5) / 7.0;",
    "let sow = t % 604800.0;",
    "let doy = (jd - jan1).floor() + 1.0;",
    "let mjd = jd - 2400000.5_f64;",
    "let (h, rem) = (sod / 3600, sod % 3600);",
    "let t2 = t1 + 43_200.0;",
    "let ms = secs.mul_add(1e3, 0.0);",
    "let jd = day0 + hours / 24.0;",
    "let days = 365 * y + y / 4 - y / 100;",
    "let us = i64::from(minute) * 60_000_000;",
    "let jd = a.jd_whole + a.fraction;",
    "let x = split.jd_whole.mul_add(SPD, 0.0);",
    "let s = jd.trunc();",
    "let d = seconds / (24.0 * 3600.0);",
    "let s = hours * 60 * 60 * 24;",
    "let ns = us * 1_000;",
    "let ns = us.saturating_mul(1_000);",
    "let ms = us / 1_000;",
    "let s = ns / 10_i64.pow(9);",
    "let s = 8.64e4 * d;",
    "let s = t - 9.46728e8;",
    "let jd = 2.451545e6 + x;",
    "let tt = tai + 32.184;",
    "let gps = unix + 18;",
    "let jd = whole + fraction;",
    "let gps = tai - 19.0;",
    "let tt = gps + 51.184;",
    "let bdt = gps - 14.0;",
    "let s = h * 3600.0 + m * 60.0 + sec;",
    "let day = minutes / 1440.0;",
    "let us = (seconds * 1e6_f64) as i64;",
    "let ns = seconds * 1.0e+9;",
    "let ms = 86_400_000 * days;",
    "let ns = days * 86_400_000_000_000;",
    "let us = d.checked_mul(1_000_000);",
    "let s = us as f64 / 10f64.powi(6);",
    "let week = t / (7.0 * DAY);",
    "let us = Duration::from_secs(s).as_micros();",
    "let s = days * DAY_S;",
    "let jd = mjd + 2.4000005e6;",
    "let s = unix - 3.159648e8;",
    "let t = us as f64 * 0.000001;",
    "let t = ns as f64 * 0.000_000_001;",
    "let jd = split.0 + split.1;",
    "let us = t.num_microseconds();",
    "let x = t.timestamp_micros();",
    "let whole = jd.floor() + 0.5;",
]

PYTHON_FORMS = [
    "d = (dt.date(2020,1,1) - d0).days",
    "s = h * 3600 + mi * 60 + sec",
    "us = int(t * 1_000_000)",
    "ms = secs * 1e3",
    "frac = sod / 86400",
    "t = time.mktime(tup)",
    "utc = gps - leap_seconds",
    "t = dt.timestamp()",
    "t = calendar.timegm(dt.timetuple())",
    "t = (a - EPOCH).total_seconds()",
    "t = _dt.datetime.fromtimestamp(x, tz=_dt.timezone.utc)",
    "t = epoch + _dt.timedelta(seconds=x)",
    "us = x // 10**6",
    "ns = us * 1000",
    "s = x * 24 * 60 * 60",
    'jd = a["jd_whole"] + a["fraction"]',
    "d = date.toordinal() - 719163",
    "tt = tai + 32.184",
    "gps = unix + 18",
]


@pytest.mark.parametrize(
    ("name", "line"),
    [
        ("planted.rs", "let days = seconds / 86_400.0;"),
        ("planted.rs", "let days = us.div_euclid(MICROSECONDS_PER_DAY);"),
        ("planted.rs", "let jd = J2000_JD + t / DAY;"),
        ("planted.rs", "let jd = 2451545.0 + t / day;"),
        ("planted.rs", "let jd = 2_440_587.5 + days;"),
        ("planted.rs", "let mjd = jd - 2_400_000.5;"),
        ("planted.rs", "let us = seconds * 1_000_000 + micros;"),
        ("planted.rs", "let t = us as f64 / 1e6;"),
        ("planted.rs", "let t = nanos as f64 * 1.0e-9;"),
        ("planted.rs", "let jd = split.jd_whole + split.fraction;"),
        ("planted.rs", "let t = (epoch.jd_whole - start) * day;"),
        ("planted.rs", "let split = JulianDateSplit { jd_whole, fraction };"),
        ("planted.rs", "seconds_between_splits(a, b, c, 0.0)"),
        ("planted.py", 'seconds = (value["jd_whole"] - epoch) * day'),
        ("planted.py", 'within = value["jd_fraction"] * day'),
        ("planted.py", "gps = _dt.datetime(1980, 1, 6, tzinfo=_dt.timezone.utc)"),
        ("planted.py", "week = int(elapsed // 604800.0)"),
    ]
    + [("planted.rs", line) for line in RUST_FORMS]
    + [("planted.py", line) for line in PYTHON_FORMS],
)
def test_a_planted_conversion_is_found(name, line):
    assert _findings(Path(name), f"x = 1\n    {line}\n")


def test_comments_and_docstrings_are_not_code():
    assert not _findings(Path("a.rs"), "/// `t / 86400`\n// jd - 2400000.5\n")
    assert not _findings(Path("a.py"), '"""Days of 86400 s\n\n2451545\n"""\n# 1e6\n')


@pytest.mark.parametrize(
    "line",
    [
        "let row = &rows[18];",
        "let range_m = pseudorange_m + 19.0;",
        "let km = distance_m / 1_000.0;",
        "Instant::from_nanos(scale, nanos)",
        "GPS_EPOCH_JD, GPS_EPOCH_MJD,",
    ],
)
def test_other_arithmetic_is_not_refused(line):
    assert not _findings(Path("a.rs"), line + "\n")
