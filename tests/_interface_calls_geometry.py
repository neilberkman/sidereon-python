"""Adapters of the shared cases for time, frames, geodesy, orbits and troposphere."""

import math

import numpy as np
import sidereon as s
from _interface_calls import call, civil, refusal, stated
from _interface_cases import CaseError

DEGREE = math.pi / 180.0


def scale_of(name):
    return getattr(s.TimeScale, name)


def clock_instant(time):
    """A civil time as an instant in its own scale."""
    return s.ClockInstant.from_civil(scale_of(time["scale"]), *civil(time))


def utc_instant(time):
    if time["scale"] != "UTC":
        raise NotImplementedError(time["scale"])
    return s.Instant.from_utc(*civil(time))


def _epoch(time):
    return np.array([utc_instant(time).unix_micros], dtype=np.int64)


def _row(vector):
    return np.array([vector], dtype=np.float64)


# --- Time ----------------------------------------------------------------------


@call("time.scale_offset")
def scale_offset(given, options, folder):
    scales = scale_of(given["from"]), scale_of(given["to"])
    try:
        if "utc_julian_date" in given:
            offset = s.timescale_offset_at(*scales, given["utc_julian_date"])
        else:
            offset = s.timescale_offset(*scales)
    except Exception as error:
        raise refusal(error, "unsupported") from error
    return {"offset_s": offset}


@call("time.scales")
def time_scales(given, options, folder):
    try:
        text = clock_instant(given["time"]).to_iso8601_full_precision()
        scales = s.Iso8601DateTime.parse(text, s.TimeScale.UTC).to_time_scales()
    except Exception as error:
        raise refusal(error, "unsupported") from error
    return {
        "jd_whole": scales.jd_whole,
        "ut1_fraction": scales.ut1_fraction,
        "tt_fraction": scales.tt_fraction,
        "tdb_fraction": scales.tdb_fraction,
        "ut1_in_table": scales.ut1_degraded is None,
    }


@call("time.j2000_seconds")
def j2000_seconds(given, options, folder):
    time = given["time"]
    scale_of(time["scale"])  # the seconds are on the scale of the time, whichever it is
    try:
        seconds = s.j2000_seconds(*civil(time))
    except Exception as error:
        raise refusal(error, "unsupported") from error
    return {"j2000_s": seconds}


@call("time.to_gnss_week")
def to_gnss_week(given, options, folder):
    try:
        week = clock_instant(given["time"]).to_gnss_week_tow()
    except ValueError as error:
        raise CaseError("invalid_input", str(error)) from error
    return {"week": week.week, "time_of_week_s": week.tow_s}


@call("time.from_gnss_week")
def from_gnss_week(given, options, folder):
    week = given["week"], given["time_of_week_s"]
    try:
        week_tow = s.GnssWeekTow(scale_of(given["scale"]), *week)
        time = s.ClockInstant.from_gnss_week_tow(week_tow).to_calendar()
    except Exception as error:
        raise refusal(error, "unsupported") from error
    return {
        "civil": [time.year, time.month, time.day, time.hour, time.minute],
        "second": time.second,
    }


@call("time.parse_iso8601")
def parse_iso8601(given, options, folder):
    scale = scale_of(given["scale"])
    reading = stated(options, require_utc_designator="require_utc_designator")
    try:
        instant = s.ClockInstant.parse_iso8601(
            given["text"], scale, s.Iso8601Options(**reading)
        )
        fields = s.Iso8601DateTime.parse(instant.to_iso8601_full_precision(), scale)
    except s.Iso8601Error as error:
        raise CaseError("parse", str(error)) from error
    return {
        "civil": [fields.year, fields.month, fields.day, fields.hour, fields.minute],
        "second": fields.second + fields.attosecond / 1e18,
    }


@call("time.format_iso8601")
def format_iso8601(given, options, folder):
    try:
        text = clock_instant(given["time"]).to_iso8601(given["fractional_digits"])
    except Exception as error:
        raise refusal(error, "unsupported") from error
    return {"text": text}


# --- Frames and geodesy --------------------------------------------------------


@call("frames.teme_to_gcrs")
def teme_to_gcrs(given, options, folder):
    try:
        states = s.teme_to_gcrs(
            _row(given["position_km"]),
            _row(given["velocity_km_s"]),
            _epoch(given["time"]),
            skyfield_compat=given["skyfield_arithmetic"],
        )
    except Exception as error:
        raise refusal(error, "unsupported") from error
    return {
        "position_km": states.position_km[0],
        "velocity_km_s": states.velocity_km_s[0],
    }


@call("frames.gcrs_to_itrs")
def gcrs_to_itrs(given, options, folder):
    try:
        rows = s.gcrs_to_itrs(
            _row(given["position_km"]),
            _epoch(given["time"]),
            skyfield_compat=given["skyfield_arithmetic"],
        )
    except Exception as error:
        raise refusal(error, "unsupported") from error
    return {"position_km": rows[0]}


@call("frames.itrs_to_gcrs")
def itrs_to_gcrs(given, options, folder):
    try:
        rows = s.itrs_to_gcrs(_row(given["position_km"]), _epoch(given["time"]))
    except Exception as error:
        raise refusal(error, "unsupported") from error
    return {"position_km": rows[0]}


@call("frames.sidereal_time")
def sidereal_time(given, options, folder):
    try:
        instant = utc_instant(given["time"])
        return {
            "mean_rad": instant.gmst_radians(),
            "apparent_rad": instant.gast_radians(),
        }
    except Exception as error:
        raise refusal(error, "unsupported") from error


@call("geodetic.to_itrf")
def to_itrf(given, options, folder):
    names = ("latitude_rad", "longitude_rad", "height_m")
    try:
        point = s.Wgs84Geodetic(*(given[name] for name in names))
        position = s.geodetic_to_itrf(point)
    except Exception as error:
        raise refusal(error, "unsupported") from error
    return {"position_m": position.as_array()}


@call("geodetic.from_itrf")
def from_itrf(given, options, folder):
    try:
        point = s.itrf_to_geodetic(s.ItrfPositionM(*given["position_m"]))
    except Exception as error:
        raise refusal(error, "unsupported") from error
    return {
        "latitude_rad": point.lat_rad,
        "longitude_rad": point.lon_rad,
        "height_m": point.height_m,
    }


@call("geodesic.inverse")
def geodesic_inverse(given, options, folder):
    names = ("latitude_1_deg", "longitude_1_deg", "latitude_2_deg", "longitude_2_deg")
    try:
        found = s.geodesic_inverse(*(given[name] for name in names))
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return dict(
        zip(("distance_m", "azimuth_1_deg", "azimuth_2_deg"), found, strict=True)
    )


@call("geodesic.direct")
def geodesic_direct(given, options, folder):
    names = ("latitude_1_deg", "longitude_1_deg", "azimuth_1_deg", "distance_m")
    try:
        found = s.geodesic_direct(*(given[name] for name in names))
    except Exception as error:
        raise refusal(error, "no_solution") from error
    results = ("latitude_2_deg", "longitude_2_deg", "azimuth_2_deg")
    return dict(zip(results, found, strict=True))


@call("geoid.undulation")
def geoid_undulation(given, options, folder):
    try:
        height = s.egm96_undulation(given["latitude_rad"], given["longitude_rad"])
    except Exception as error:
        raise refusal(error, "unsupported") from error
    return {"undulation_m": height}


@call("dop.from_line_of_sight")
def dop_from_line_of_sight(given, options, folder):
    try:
        receiver = s.Wgs84Geodetic(
            given["latitude_deg"] * DEGREE, given["longitude_deg"] * DEGREE
        )
        lines = np.array(given["lines_of_sight"])
        dop = s.gnss_dop(lines, np.array(given["weights"]), receiver)
    except Exception as error:
        if "at least four" in str(error):
            raise CaseError("no_solution", str(error)) from error
        raise refusal(error, "no_solution") from error
    names = ("gdop", "pdop", "hdop", "vdop", "tdop")
    return {name: getattr(dop, name) for name in names}


# --- Troposphere ---------------------------------------------------------------

WEATHER = ("pressure_hpa", "temperature_k", "relative_humidity")


@call("troposphere.zenith_delay")
def zenith_delay(given, options, folder):
    given["longitude_deg"]  # the zenith delay does not depend on it
    try:
        dry, wet = s.tropo_zenith_delay(
            given["latitude_deg"] * DEGREE,
            given["height_m"],
            *(given[name] for name in WEATHER),
        )
    except Exception as error:
        raise refusal(error, "unsupported") from error
    return {"dry_m": dry, "wet_m": wet}


@call("troposphere.slant_delay")
def slant_delay(given, options, folder):
    time = given["time"]
    if time["scale"] != "GPST":
        raise NotImplementedError(time["scale"])
    try:
        delay = s.tropo_slant_at_rtklib_epoch(
            given["elevation_deg"] * DEGREE,
            given["latitude_deg"] * DEGREE,
            given["longitude_deg"] * DEGREE,
            given["height_m"],
            *(given[name] for name in WEATHER),
            s.RtklibEpoch.from_civil(*civil(time)),
        )
    except Exception as error:
        raise refusal(error, "unsupported") from error
    return {"delay_m": delay}


@call("combinations.ionosphere_free")
def ionosphere_free(given, options, folder):
    names = ("observation_1_m", "observation_2_m", "frequency_1_hz", "frequency_2_hz")
    try:
        combined = s.ionosphere_free(*(given[name] for name in names))
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return {"combined_m": combined}


# --- Orbits --------------------------------------------------------------------

ELEMENTS = {
    "semi_latus_rectum_km": "p",
    "eccentricity": "ecc",
    "inclination_rad": "incl",
    "right_ascension_rad": "raan",
    "argument_of_perigee_rad": "argp",
    "true_anomaly_rad": "nu",
}


@call("elements.from_state")
def elements_from_state(given, options, folder):
    try:
        elements = s.rv2coe(
            np.array(given["position_km"]),
            np.array(given["velocity_km_s"]),
            **stated(options, mu="mu_km3_s2"),
        )
    except Exception as error:
        raise refusal(error, "no_solution") from error
    names = {**ELEMENTS, "semi_major_axis_km": "a"}
    return {name: getattr(elements, own) for name, own in names.items()}


@call("elements.to_state")
def elements_to_state(given, options, folder):
    try:
        elements = s.ClassicalElements(*(given[name] for name in ELEMENTS))
        position, velocity = s.coe2rv(elements, **stated(options, mu="mu_km3_s2"))
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return {"position_km": position, "velocity_km_s": velocity}


@call("relative.state")
def relative_state(given, options, folder):
    def state(name):
        source = given[name]
        return s.CartesianState(0.0, source["position_km"], source["velocity_km_s"])

    try:
        found = s.relative_state(state("chief"), state("deputy"))
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return {"position_km": found.position_km, "velocity_km_s": found.velocity_km_s}


@call("conjunction.collision_probability")
def collision_probability(given, options, folder):
    def body(name):
        source = given[name]
        rows = ("position_km", "velocity_km_s", "covariance_km2")
        return s.ConjunctionState(*(np.array(source[row]) for row in rows))

    method = {}
    if "method" in options:
        method["method"] = getattr(s.PcMethod, options["method"].upper())
    try:
        found = s.collision_probability(
            body("object_1"), body("object_2"), given["hard_body_radius_km"], **method
        )
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return {
        "probability": found.pc,
        "miss_distance_km": found.miss_km,
        "relative_speed_km_s": found.relative_speed_km_s,
    }


@call("events.eclipse_status")
def eclipse_status(given, options, folder):
    satellite = _row(given["satellite_position_km"])
    sun = _row(given["sun_position_km"])
    try:
        status = s.eclipse_status(satellite, sun)[0]
        fraction = s.shadow_fraction(satellite, sun)[0]
    except Exception as error:
        raise refusal(error, "no_solution") from error
    names = ("SUNLIT", "PENUMBRA", "UMBRA")
    label = next(name for name in names if getattr(s.EclipseStatus, name) == status)
    return {"status": label.lower(), "shadow_fraction": fraction}


@call("doppler.range_rate")
def range_rate(given, options, folder):
    station = given["station"]
    try:
        shift = s.doppler_shift(
            np.array(given["position_km"]),
            np.array(given["velocity_km_s"]),
            station["latitude_deg"],
            station["longitude_deg"],
            station["altitude_m"] / 1000.0,
            utc_instant(given["time"]),
            given["frequency_hz"],
        )
    except Exception as error:
        raise refusal(error, "unsupported") from error
    return {"range_rate_km_s": shift.range_rate_km_s, "doppler_hz": shift.doppler_hz}
