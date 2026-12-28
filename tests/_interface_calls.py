"""One adapter for each call of the shared cases, over the public interface.

The calls, their inputs, options and results are described in the file
``interface/cases/CALLS.md`` of the engine crate.
"""

import datetime as dt
import re

import numpy as np
import sidereon as s
from _interface_cases import CaseError

CALLS = {}

# The names this package gives to inputs that the calls name otherwise.
FIELD_NAMES = {
    "carrier_hz": ("carrier", "InvalidCarrier"),
    "end": ("end_unix_us",),
    "epoch_tdb_j2000_s": ("epoch_s", "epoch_tdb_seconds"),
    "fractional_digits": ("digits",),
    "initial_position_m": ("initial_guess",),
    "latitude_1_deg": ("lat1_deg",),
    "latitude_deg": ("lat_rad", "lat_deg"),
    "lines_of_sight": ("los",),
    "normal": ("q_normal_km2_s3",),
    "observables": ("obs1", "obs2"),
    "observations": ("duplicate_observation", "invalid_observation"),
    "p_fa": ("probability",),
    "pair": ("obs1", "obs2"),
    "position_km": ("gcrs_position_km",),
    "probability": ("p",),
    "radial": ("q_radial_km2_s3",),
    "receiver_position_m": ("receiver_ecef_m",),
    "satellites": ("used_sats",),
    "scale": ("time_scale",),
    "signals": ("signal policy",),
    "step_s": ("step_seconds", "coarse_step_seconds"),
    "system_count": ("n_systems",),
    "time": ("calendar field",),
    "time_of_week_s": ("tow_s",),
    "transverse": ("q_transverse_km2_s3",),
    "utc_julian_date": ("epoch_required",),
    "variances_m2": ("variances",),
}


def call(name):
    def register(function):
        CALLS[name] = function
        return function

    return register


class Unavailable(Exception):
    """The package has no public function for a call."""


def names_field(text, field):
    """Whether a message names an input, by its name here or in the calls."""
    names = (field, *FIELD_NAMES.get(field, ()))
    return any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) for name in names)


def _is_bad_input(kind, text):
    """Whether a `SolveError` with this kind and text is about an input."""
    if kind.startswith(("invalid", "duplicate", "missing", "empty")):
        return True
    return re.search(r"invalid [\w-]*( [\w-]*)? ?input", text.lower()) is not None


def refusal(error, otherwise):
    """The `CaseError` for an exception of the package.

    `otherwise` is the kind of a `SolveError` that is no bad input.
    """
    text = f"{error} {getattr(error, 'detail', '')}"
    detail = getattr(error, "detail", None)
    own_kind = str(detail.get("kind", "")).lower() if isinstance(detail, dict) else ""
    if isinstance(error, TypeError):
        if "missing" not in text and "required" not in text:
            raise error
        kind = "invalid_input"
    elif isinstance(error, s.ParseError):
        kind = "parse"
    elif isinstance(error, s.Ut1OutsideCoverageError) or "UT1 table" in text:
        kind = "unsupported"
    elif isinstance(error, s.SolveError):
        kind = "invalid_input" if _is_bad_input(own_kind, text) else otherwise
    elif isinstance(error, KeyError):
        kind = "not_found"
    elif isinstance(error, ValueError):
        if "unknown_satellite" in text:
            kind = "not_found"
        else:
            kind = "unsupported" if own_kind == "unsupported" else "invalid_input"
    else:
        raise error
    return CaseError(kind, text)


def given_file(reference, folder):
    if "text" in reference:
        return reference["text"].encode()
    return (folder / reference["file"]).read_bytes()


def stated(source, **names):
    """The entries of a case that are there, under the names of the package."""
    return {own: source[name] for own, name in names.items() if name in source}


def civil(time):
    year, month, day, hour, minute = time["civil"]
    return year, month, day, hour, minute, time["second"]


def unix_microseconds(time):
    if time["scale"] != "UTC":
        raise NotImplementedError(time["scale"])
    return time["unix_us"]


def j2000_seconds(time):
    """Seconds since 2000-01-01 12:00 of a civil time, in its own scale."""
    if time["scale"] != "GPST":
        raise NotImplementedError(time["scale"])
    whole, fraction = s.RtklibEpoch.from_civil(*civil(time)).parts()
    return whole + fraction


# --- Positioning ---------------------------------------------------------------


def _corrections(options):
    if "ionosphere" not in options and "troposphere" not in options:
        return {}
    switches = stated(options, ionosphere="ionosphere", troposphere="troposphere")
    return {"corrections": s.SppCorrections(**switches)}


def _models(options):
    """The keywords that a row config and the RINEX options share."""
    keywords = _corrections(options)
    if "weather" in options:
        weather = dict(options["weather"].items())
        keywords["met"] = s.SppSurfaceMet(**weather)
    if "robust" in options:
        keywords["robust"] = s.SppRobustConfig(**dict(options["robust"].items()))
    if "troposphere_model" in options:
        model = options["troposphere_model"].upper()
        keywords["troposphere_model"] = getattr(s.TroposphereModel, model)
    return keywords


def _validation(options):
    limits = stated(options, max_pdop="max_pdop", max_gdop="max_gdop")
    return {"validation": s.SolutionValidationOptions(**limits)} if limits else {}


@call("static.solve")
def solve_static(given, options, folder):
    keywords = stated(options, initial_position_m="initial_position_m")
    try:
        nav = s.load_rinex_nav(given_file(given["navigation"], folder))
        epochs = [
            s.StaticEpoch(_row_config(epoch, options)) for epoch in given["epochs"]
        ]
        solution = s.solve_static(nav, epochs, s.StaticSolveOptions(**keywords))
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return {
        "position_m": solution.position,
        "clocks_s": [clock for _epoch, _system, clock in solution.per_epoch_clock],
        "used_satellites": solution.used_sats,
    }


def _solution(solution):
    latitude, longitude, height = solution.geodetic
    dop = solution.dop
    return {
        "position_m": solution.position,
        "clock_s": solution.rx_clock_s,
        "latitude_longitude_rad": [latitude, longitude],
        "height_m": height,
        "used_satellites": solution.used_sats,
        "rejected_satellites": [name for name, _reason in solution.rejected_sats],
        "residuals_m": solution.residuals_m,
        "residual_rms_m": s.spp_residual_rms_m(solution.residuals_m),
        "gdop": dop.gdop if dop else None,
        "pdop": dop.pdop if dop else None,
        "converged": solution.converged,
        "ionosphere_applied": solution.ionosphere_applied,
        "troposphere_applied": solution.troposphere_applied,
        "ionosphere_models": {
            system.letter: model.label for system, model in solution.ionosphere_models
        },
        "redundancy": solution.redundancy,
    }


def _rinex(given, options, folder):
    obs = s.load_rinex_obs(given_file(given["observations"], folder))
    nav = s.load_rinex_nav(given_file(given["navigation"], folder))
    keywords = _models(options)
    if "initial_position_m" in options:
        keywords["initial_guess"] = [*options["initial_position_m"], 0.0]
    if "satellites" in options:
        keywords["satellites"] = options["satellites"]
    if "galileo_ionosphere" in options:
        model = options["galileo_ionosphere"].upper()
        keywords["galileo_ionosphere"] = getattr(s.GalileoIonosphereModel, model)
    return obs, nav, s.RinexSppOptions(obs, **keywords)


def _at_epoch(rows, index):
    for row in rows:
        if row.epoch_index == index:
            return row
    raise CaseError("not_found", f"no epoch {index}")


@call("spp.solve_rinex")
def solve_rinex(given, options, folder):
    index = given["epoch_index"]
    try:
        obs, nav, own = _rinex(given, options, folder)
        rows = s.solve_spp_from_rinex_obs(nav, obs, own, **_validation(options))
    except Exception as error:
        raise refusal(error, "no_solution") from error
    row = _at_epoch(rows, index)
    if row.solution is None:
        kind = str((row.error_detail or {}).get("kind", "")).lower()
        bad = _is_bad_input(kind, row.error)
        raise CaseError("invalid_input" if bad else "no_solution", row.error)
    return _solution(row.solution)


@call("spp.solve_assembled")
def solve_assembled(given, options, folder):
    index = given["epoch_index"]
    try:
        obs, nav, own = _rinex(given, options, folder)
        inputs = _at_epoch(s.spp_inputs_from_rinex_obs(nav, obs, own), index).inputs
        return _solution(s.solve_broadcast(nav, inputs, **_validation(options)))
    except CaseError:
        raise
    except Exception as error:
        raise refusal(error, "no_solution") from error


def _coefficients(options, name):
    if name not in options:
        return {}
    return {name: s.SppKlobucharCoeffs(**dict(options[name].items()))}


def _row_config(given, options):
    time = given["time"]
    year, month, day, hour, minute, second = civil(time)
    second_of_day = hour * 3600.0 + minute * 60.0 + second
    ordinal = dt.date(year, month, day).timetuple().tm_yday
    keywords = _models(options)
    keywords.update(_coefficients(options, "klobuchar"))
    keywords.update(_coefficients(options, "beidou_klobuchar"))
    if "galileo_nequick" in options:
        values = s.GalileoNequickCoeffs(*options["galileo_nequick"])
        keywords["galileo_nequick"] = values
    if "galileo_ionosphere" in options:
        model = options["galileo_ionosphere"].upper()
        keywords["galileo_nequick"] = getattr(s.GalileoIonosphereModel, model)
    if "glonass_channels" in options:
        rows = options["glonass_channels"]
        keywords["glonass_channels"] = {row["slot"]: row["channel"] for row in rows}
    observations = [
        s.SppObservation(row["satellite"], row["pseudorange_m"])
        for row in given["observations"]
    ]
    start = options.get("initial_position_m", [0.0, 0.0, 0.0])
    return s.SppConfig(
        observations,
        j2000_seconds(time),
        second_of_day,
        ordinal + second_of_day / 86400.0,
        [*start, 0.0],
        **keywords,
    )


@call("spp.solve_rows")
def solve_rows(given, options, folder):
    try:
        nav = s.load_rinex_nav(given_file(given["navigation"], folder))
        config = _row_config(given, options)
        return _solution(s.solve_broadcast(nav, config, **_validation(options)))
    except Exception as error:
        raise refusal(error, "no_solution") from error


@call("fde.solve_rows")
def fde_rows(given, options, folder):
    keywords = stated(
        options,
        p_fa="p_fa",
        max_exclusions="max_exclusions",
        max_exclusion_rms_m="max_exclusion_rms_m",
        max_pdop="max_pdop",
        max_gdop="max_gdop",
    )
    try:
        nav = s.load_rinex_nav(given_file(given["navigation"], folder))
        result = s.fde_broadcast(nav, _row_config(given, options), **keywords)
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return {
        **_solution(result.solution),
        "excluded_satellites": result.excluded,
        "fault_detected": result.raim.fault_detected,
    }


@call("velocity.solve_doppler")
def solve_doppler(given, options, folder):
    names = {
        "satellite_id": "satellite",
        "value": "doppler_hz",
        "carrier_hz": "carrier_hz",
        "sat_clock_drift_s_s": "satellite_clock_drift_s_s",
    }
    switches = stated(options, light_time="light_time", sagnac="sagnac")
    try:
        nav = s.load_rinex_nav(given_file(given["navigation"], folder))
        solution = s.solve_velocity_broadcast(
            nav,
            [
                s.VelocityObservation(**stated(row, **names))
                for row in given["observations"]
            ],
            np.array(given["receiver_position_m"]),
            j2000_seconds(given["time"]),
            s.VelocitySolveOptions(observable=s.VelocityObservable.DOPPLER, **switches),
        )
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return {
        "velocity_m_s": solution.velocity_m_s,
        "speed_m_s": solution.speed_m_s,
        "clock_drift_s_s": solution.clock_drift_s_s,
        "used_satellites": solution.used_sats,
        "residuals_m_s": solution.residuals_m_s,
    }


@call("velocity.doppler_to_range_rate")
def doppler_to_range_rate(given, options, folder):
    try:
        rate = s.doppler_to_range_rate(**dict(given.items()))
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return {"range_rate_m_s": rate}


@call("raim.check")
def raim_check(given, options, folder):
    names = {
        "used_sats": "satellites",
        "residuals_m": "residuals_m",
        "variances_m2": "variances_m2",
    }
    keywords = stated(options, p_fa="p_fa", n_systems="system_count")
    if "weights" in options:
        keywords["weights"] = getattr(s.RaimWeights, options["weights"])()
    if "satellite_weights" in options:
        keywords["weights"] = dict(options["satellite_weights"].items())
    try:
        result = s.raim(**stated(given, **names), **keywords)
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return {
        "fault_detected": result.fault_detected,
        "test_statistic": result.test_statistic,
        "threshold": result.threshold,
        "degrees_of_freedom": result.dof,
        "testable": result.testable,
        "worst_satellite": result.worst_sat,
    }


@call("quality.check_solution")
def check_solution(given, options, folder):
    try:
        s.validate_solution_values(
            given["position_m"],
            given["residuals_m"],
            **stated(given, pdop="pdop", single_clock_gdop="gdop"),
            **_validation(options),
        )
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return {"accepted": True}


@call("raim.chi2_inv")
def chi2_inv(given, options, folder):
    try:
        quantile = s.chi2_inv(given["probability"], given["degrees_of_freedom"])
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return {"quantile": quantile}


# --- Almanac -------------------------------------------------------------------


@call("almanac.seasons")
def almanac_seasons(given, options, folder):
    keywords = stated(
        options, step_seconds="step_s", time_tolerance_seconds="time_tolerance_s"
    )
    try:
        start, end = (unix_microseconds(given[name]) for name in ("start", "end"))
        events = s.seasons(start, end, **keywords)
    except Exception as error:
        raise refusal(error, "no_solution") from error
    kinds = [getattr(s.SeasonKind, name.upper()) for name in SEASONS]
    return {
        "kinds": [SEASONS[kinds.index(event.kind)] for event in events],
        "times_unix_us": [event.time_unix_us for event in events],
    }


SEASONS = ("march_equinox", "june_solstice", "september_equinox", "december_solstice")


# --- Products ------------------------------------------------------------------


def _label(scale):
    return next(name for name in SCALES if getattr(s.TimeScale, name) == scale)


SCALES = (
    "UTC",
    "TAI",
    "TT",
    "TCG",
    "TDB",
    "TCB",
    "GPST",
    "GST",
    "BDT",
    "GLONASST",
    "QZSST",
)


def _with_position(product):
    rows = product.satellite_coverage().satellites
    return sorted(row.satellite for row in rows if row.positions.epochs)


@call("sp3.read")
def sp3_read(given, options, folder):
    try:
        product = s.load_sp3(given_file(given["product"], folder))
    except Exception as error:
        raise refusal(error, "no_solution") from error
    header = product.header
    return {
        "epoch_count": product.epoch_count,
        "satellites": _with_position(product),
        "time_scale": _label(header.time_scale),
        "coordinate_system": header.coordinate_system.strip(),
        "agency": header.agency.strip(),
        "epoch_interval_s": header.epoch_interval_s,
        "skipped_records": product.skipped_records,
    }


@call("sp3.position")
def sp3_position(given, options, folder):
    time = np.array([j2000_seconds(given["time"])])
    try:
        product = s.load_sp3(given_file(given["product"], folder))
        states = product.interpolate(given["satellite"], time)
    except Exception as error:
        raise refusal(error, "not_found") from error
    return {"position_m": states.position_m[0], "clock_s": states.clock_s[0]}


@call("sp3.merge")
def sp3_merge(given, options, folder):
    names = (
        "position_tolerance_m",
        "clock_tolerance_s",
        "min_agree",
        "clock_min_common",
        "combine",
        "precedence_scope",
        "target_epoch_interval_s",
        "systems",
    )
    keywords = stated(options, **{name: name for name in names})
    try:
        if "outlier_reject" in options:
            limits = dict(options["outlier_reject"].items())
            keywords["outlier_reject"] = s.Sp3OutlierRejectOptions(**limits)
        products = [s.load_sp3(given_file(p, folder)) for p in given["products"]]
        product, report = s.merge_sp3(products, s.Sp3MergeOptions(**keywords))
        values = {
            "epoch_count": product.epoch_count,
            "satellites": product.satellites,
            "single_source_count": report.single_source_count,
            "quarantined_count": report.quarantined_count,
            "position_outlier_count": report.position_outlier_count,
            "clock_outlier_count": report.clock_outlier_count,
        }
        if "sample" in given:
            sample = given["sample"]
            state = product.state(sample["satellite"], sample["epoch_index"])
            values["position_m"] = state.position_m
            values["clock_s"] = state.clock_s
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return values


def _klobuchar(pair):
    return pair and {"alpha": pair.alpha, "beta": pair.beta}


@call("broadcast.read")
def broadcast_read(given, options, folder):
    try:
        nav = s.load_rinex_nav(given_file(given["navigation"], folder))
    except Exception as error:
        raise refusal(error, "no_solution") from error
    leap_seconds = nav.leap_seconds
    channels = nav.glonass_frequency_channels
    galileo = nav.iono_corrections.galileo
    return {
        "record_count": nav.record_count,
        "glonass_record_count": nav.glonass_record_count,
        "leap_seconds": None if leap_seconds is None else int(leap_seconds),
        "gps_klobuchar": _klobuchar(nav.iono_corrections.gps),
        "beidou_klobuchar": _klobuchar(nav.iono_corrections.beidou),
        "galileo_nequick": None
        if galileo is None
        else [galileo.ai0, galileo.ai1, galileo.ai2],
        "glonass_channels": [
            {"slot": slot, "channel": channels[slot]} for slot in sorted(channels)
        ],
    }


@call("broadcast.position")
def broadcast_position(given, options, folder):
    time = j2000_seconds(given["time"])
    try:
        nav = s.load_rinex_nav(given_file(given["navigation"], folder))
        state = nav.try_position_optional_clock_selected_at_j2000_s(
            given["satellite"], time
        )
    except Exception as error:
        raise refusal(error, "not_found") from error
    if state is None:
        raise CaseError("not_found", "no record")
    return {"position_m": state.position_ecef_m, "clock_s": state.clock_s}


# --- Biases --------------------------------------------------------------------


def _bias(lookup):
    if lookup.status == "available":
        return lookup.value
    if lookup.status == "unsupported_scale":
        raise CaseError("invalid_input", "time_scale is not that of the product")
    raise CaseError("not_found", lookup.status)


def _bias_time(given, options):
    year, month, day, hour, minute, second = civil(given["time"])
    if second != int(second):
        raise CaseError("unsupported", "a bias epoch has whole seconds")
    ordinal = dt.date(year, month, day).timetuple().tm_yday
    if "time_scale" in options:
        scale = {"time_scale": getattr(s.TimeScale, options["time_scale"])}
    else:
        scale = {}
    return (year, ordinal, hour * 3600 + minute * 60 + int(second)), scale


@call("bias.code_osb")
def code_osb(given, options, folder):
    when, scale = _bias_time(given, options)
    try:
        product = s.parse_bias_sinex(given_file(given["product"], folder))
        lookup = product.code_osb_seconds(
            given["satellite"], given["observable"], *when, **scale
        )
    except Exception as error:
        raise refusal(error, "not_found") from error
    return {"bias_s": _bias(lookup)}


@call("bias.phase_osb")
def phase_osb(given, options, folder):
    when, keywords = _bias_time(given, options)
    keywords.update(stated(given, carrier_hz="carrier_hz"))
    try:
        product = s.parse_bias_sinex(given_file(given["product"], folder))
        lookup = product.phase_osb_cycles(
            given["satellite"], given["observable"], *when, **keywords
        )
    except Exception as error:
        raise refusal(error, "not_found") from error
    return {"bias_cycles": _bias(lookup)}


@call("bias.code_dcb")
def code_dcb(given, options, folder):
    when, scale = _bias_time(given, options)
    keywords = stated(given, year="year", month="month")
    if "pair" in given:
        keywords["obs1"], keywords["obs2"] = given["pair"]
    try:
        reading = s.CodeDcbOptions(**keywords)
        product = s.parse_code_dcb(given_file(given["product"], folder), reading)
        lookup = product.code_dsb_seconds(
            given["satellite"], *given["observables"], *when, **scale
        )
    except Exception as error:
        raise refusal(error, "not_found") from error
    return {"bias_s": _bias(lookup), "record_count": product.record_count}


# --- Ionosphere ----------------------------------------------------------------


def _ray(given):
    names = ("latitude_deg", "longitude_deg", "azimuth_deg", "elevation_deg")
    return [given[name] for name in names]


@call("ionosphere.klobuchar_delay")
def klobuchar_delay(given, options, folder):
    try:
        delay = s.klobuchar_native(
            given["alpha"],
            given["beta"],
            *_ray(given),
            given["gps_seconds"],
            given["frequency_hz"],
        )
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return {"delay_m": delay}


@call("ionosphere.galileo_nequick_delay")
def galileo_nequick_delay(given, options, folder):
    time = given["time"]
    if "scale" in time:
        scale = {"time_scale": getattr(s.TimeScale, time["scale"])}
    else:
        scale = {}
    try:
        delay = s.ionosphere_delay_nequick(
            *given["coefficients"],
            *_ray(given),
            *civil(time),
            given["frequency_hz"],
            **scale,
        )
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return {"delay_m": delay}


# --- SGP4 and passes -----------------------------------------------------------


def _tle(given, options):
    if "mode" in options:
        return s.Tle(*given["tle"], getattr(s.OpsMode, options["mode"].upper()))
    return s.Tle(*given["tle"])


@call("sgp4.propagate")
def sgp4_propagate(given, options, folder):
    try:
        time = np.array([unix_microseconds(given["time"])], dtype=np.int64)
        arc = _tle(given, options).propagate(time)
    except Exception as error:
        raise refusal(error, "propagation") from error
    return {"position_km": arc.position_km[0], "velocity_km_s": arc.velocity_km_s[0]}


@call("sgp4.propagate_minutes")
def sgp4_propagate_minutes(given, options, folder):
    try:
        minutes = np.array([given["minutes_since_epoch"]], dtype=np.float64)
        arc = _tle(given, options).propagate_minutes(minutes)
    except Exception as error:
        raise refusal(error, "propagation") from error
    return {"position_km": arc.position_km[0], "velocity_km_s": arc.velocity_km_s[0]}


def _window(given):
    return unix_microseconds(given["start"]), unix_microseconds(given["end"])


def _pass_options(options):
    return stated(
        options,
        elevation_mask_deg="elevation_mask_deg",
        step_seconds="step_s",
        time_tolerance_s="time_tolerance_s",
    )


def _passes(found):
    found = [one.to_utc_pass() for one in found]
    return {
        "count": len(found),
        "rise_unix_us": [one.aos_unix_us for one in found],
        "culmination_unix_us": [one.culmination_unix_us for one in found],
        "set_unix_us": [one.los_unix_us for one in found],
        "max_elevation_deg": [one.max_elevation_deg for one in found],
    }


@call("passes.find")
def passes_find(given, options, folder):
    try:
        station = s.GroundStation(**dict(given["station"].items()))
        found = _tle(given, options).find_exact_passes(
            station, *_window(given), **_pass_options(options)
        )
    except Exception as error:
        raise refusal(error, "propagation") from error
    return _passes(found)


@call("passes.find_elements")
def passes_find_elements(given, options, folder):
    elements = given["elements"]
    epoch = dt.datetime(1970, 1, 1) + dt.timedelta(
        microseconds=unix_microseconds(elements["epoch"])
    )
    new_year = dt.datetime(epoch.year, 1, 1)
    microseconds = (epoch - new_year) // dt.timedelta(microseconds=1)
    try:
        own = s.TleElements(
            catalog_number="1",
            classification="U",
            international_designator="",
            epoch_year=epoch.year,
            epoch_day_of_year=1.0 + microseconds / 86_400_000_000,
            mean_motion_dot=0.0,
            mean_motion_double_dot=0.0,
            mean_motion_double_dot_text=None,
            bstar=elements["bstar"],
            bstar_text=None,
            ephemeris_type=0,
            elset_number=0,
            inclination_deg=elements["inclination_deg"],
            raan_deg=elements["right_ascension_deg"],
            eccentricity=elements["eccentricity"],
            arg_perigee_deg=elements["argument_of_perigee_deg"],
            mean_anomaly_deg=elements["mean_anomaly_deg"],
            mean_motion=elements["mean_motion_rev_per_day"],
            rev_number=0,
        )
        found = s.find_exact_passes(
            own.to_element_set(),
            s.GroundStation(**dict(given["station"].items())),
            *_window(given),
            **_pass_options(options),
        )
    except s.TleParseError as error:  # no text is read here, only fields
        raise CaseError("invalid_input", str(error)) from error
    except Exception as error:
        raise refusal(error, "propagation") from error
    return _passes(found)


@call("passes.look_angle")
def look_angle(given, options, folder):
    try:
        station = s.GroundStation(**dict(given["station"].items()))
        time = np.array([unix_microseconds(given["time"])], dtype=np.int64)
        angles = _tle(given, options).look_angles(station, time)
    except Exception as error:
        raise refusal(error, "propagation") from error
    return {
        "azimuth_deg": angles.azimuth_deg[0],
        "elevation_deg": angles.elevation_deg[0],
        "range_km": angles.range_km[0],
    }


# --- Numerical propagation -----------------------------------------------------


def _forces(options):
    keywords = stated(options, mu_km3_s2="mu_km3_s2")
    if "force_model" in options:
        keywords["force_model"] = options["force_model"]
    return keywords


@call("propagation.state")
def propagation_state(given, options, folder):
    arrays = {
        "position_km": np.array(given["position_km"]),
        "velocity_km_s": np.array(given["velocity_km_s"]),
        "times_s": np.array(given["times_tdb_j2000_s"]),
    }
    epoch = stated(given, epoch_s="epoch_tdb_j2000_s")
    try:
        arc = s.propagate_state(**epoch, **arrays, **_forces(options))
    except Exception as error:
        raise refusal(error, "propagation") from error
    return {"positions_km": arc.position_km, "velocities_km_s": arc.velocity_km_s}


@call("propagation.covariance")
def propagation_covariance(given, options, folder):
    start = stated(
        given,
        epoch_tdb_seconds="epoch_tdb_j2000_s",
        position_km="position_km",
        velocity_km_s="velocity_km_s",
    )
    keywords = stated(options, mu_km3_s2="mu_km3_s2")
    try:
        if "force_model" in options:
            model = getattr(s.ForceModel, options["force_model"].upper())
            keywords["force_model"] = model
        if "process_noise_km2_s3" in options:
            noise = options["process_noise_km2_s3"]
            keywords["process_noise"] = s.ProcessNoise.rtn_acceleration_psd(
                **stated(
                    noise,
                    q_radial_km2_s3="radial",
                    q_transverse_km2_s3="transverse",
                    q_normal_km2_s3="normal",
                )
            )
        if "output_frame" in options:
            frame = getattr(s.CovarianceFrame, options["output_frame"].upper())
            keywords["output_frame"] = frame
        frame = getattr(s.CovarianceFrame, given["covariance_frame"].upper())
        covariance = s.LabeledCovariance6(np.array(given["covariance"]), frame)
        times = np.array(given["times_tdb_j2000_s"])
        state = s.CartesianState(**start)
        last = s.propagate_covariance(state, covariance, times, **keywords).nodes[-1]
    except Exception as error:
        raise refusal(error, "propagation") from error
    return {
        "last_covariance": last.covariance,
        "last_position_km": last.state.position_km,
    }
