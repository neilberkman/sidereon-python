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

FORMS = {
    "length of a day or week": r"86_?400(?!\d)|604_?800(?!\d)",
    "J2000 or its midnight": r"2_?451_?54[45](?!\d)|946_?(?:684|727|728)_?\d{3}",
    "Unix epoch as a day number": r"2_?440_?58[78](?!\d)|\b40_?587\b",
    "MJD or GPS epoch": r"2_?400_?000(?!\d)|2_?444_?244|\b44_?244\b|315_?964_?\d{3}",
    "steps of Unix time": (
        r"\b1_?000_?000(?:_?000)?\b|\b1(?:\.0*)?[eE][+-]?0*[69](?![\d.])"
    ),
    "named time constant": (
        r"\b(?:J2000_JD|(?:\w+_)?PER_(?:DAY|WEEK)|UNIX_EPOCH\w*|MJD_\w*(?:JD|EPOCH)\w*"
        r"|(?:NANOS|NANOSECONDS|MICROS|MICROSECONDS|MILLISECONDS)_PER_SECOND)\b"
    ),
    "arithmetic on a split date": (
        r"\b(?:jd_whole|mjd_whole|jd_fraction|[a-z0-9]*_?fraction)\b[\"'\])]*"
        r"(?:\(\))?\s*(?:[*/]|[-+](?!>))"
        r"|(?:[*/]|(?<!-)[-+])\s*[\w.\[\"'(]*\b(?:jd_whole|mjd_whole|jd_fraction)\b"
    ),
    "split date built from its fields": r"\bJulianDateSplit\s*\{",
    "part of a conversion": (
        r"\b(?:seconds_between_splits|j2000_seconds_from_split"
        r"|split_julian_date_from_j2000_seconds|civil_from_julian_day_number"
        r"|julian_day_number|div_euclid|rem_euclid)\b"
    ),
    "epoch as a calendar date": r"datetime\(\s*(?:1970|1980|1999|2000|2006)\s*,",
}

DAY_STEP = "default step of a search, a duration"
STEP_LIMIT = "default limit on the number of integrator steps"
INTEGRATOR = "default tolerance or step length of an integrator"
EXPECTED = "expected value of a unit test, formed apart from the engine"
SAMPLE = "epoch of a sample, kept closer than the split at midnight of the engine"

# (file, line without surrounding space, reason)
ALLOWED: list[tuple[str, str, str]] = [
    (
        "src/almanac.rs",
        "#[pyo3(signature = (start_unix_us, end_unix_us, step_seconds=86_400.0, time_tolerance_seconds=60.0, spk=None))]",
        DAY_STEP,
    ),
    (
        "src/almanac.rs",
        "#[pyo3(signature = (spk, planet, kind, start_unix_us, end_unix_us, step_seconds=86_400.0, time_tolerance_seconds=60.0))]",
        DAY_STEP,
    ),
    (
        "src/almanac.rs",
        "#[pyo3(signature = (start, end, *, scale=PyAlmanacTimeScale::TT, step_seconds=86_400.0, time_tolerance_seconds=60.0, spk=None))]",
        DAY_STEP,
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
        "src/fusion.rs",
        "initial_clock_drift_variance_m2_s2=1.0e6,",
        "default clock drift variance in m2/s2",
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
        "src/satellite_events.rs",
        "clock_step_bound_s=1.0e-6,",
        "default bound on a clock step in seconds",
    ),
    (
        "src/time_formats.rs",
        'ccsds_counter_out_of_range(py, "millis_of_day", i128::from(millis_of_day), 86_400_999)',
        "largest millisecond of day named in a refusal",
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
        for name, form in FORMS.items()
        if re.search(form, line)
    ]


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
    ],
)
def test_a_planted_conversion_is_found(name, line):
    assert _findings(Path(name), f"x = 1\n    {line}\n")


def test_comments_and_docstrings_are_not_code():
    assert not _findings(Path("a.rs"), "/// `t / 86400`\n// jd - 2400000.5\n")
    assert not _findings(Path("a.py"), '"""Days of 86400 s\n\n2451545\n"""\n# 1e6\n')
