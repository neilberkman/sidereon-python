"""Adapters of the shared cases for messages and files."""

import sidereon as s
from _interface_calls import call, given_file, refusal
from _interface_calls_geometry import clock_instant
from _interface_cases import CaseError


def _text(reference, folder):
    return given_file(reference, folder).decode()


@call("nmea.read")
def nmea_read(given, options, folder):
    try:
        log = s.parse_nmea(given_file(given["log"], folder))
    except Exception as error:
        raise refusal(error, "parse") from error
    fixes = [one.gga for one in log.sentences if one.gga is not None]
    return {
        "sentence_count": len(log.sentences),
        "skipped_count": log.diagnostics.skip_count,
        "gga_latitude_deg": [fix.lat_deg for fix in fixes],
        "gga_longitude_deg": [fix.lon_deg for fix in fixes],
        "gga_altitude_m": [fix.altitude_msl_m for fix in fixes],
        "gga_quality": [fix.quality for fix in fixes],
        "gga_satellites_used": [fix.satellites_used for fix in fixes],
    }


@call("nmea.write_gga")
def nmea_write_gga(given, options, folder):
    minutes, seconds = divmod(int(given["second_of_day"]), 60)
    fraction = given["second_of_day"] % 1.0
    try:
        fields = s.NmeaGga(
            time=(*divmod(minutes, 60), seconds, round(fraction * 100) * 10_000_000, 2),
            lat_deg=given["latitude_deg"],
            lon_deg=given["longitude_deg"],
            quality=1,
            satellites_used=given["satellites_used"],
            hdop=given["hdop"],
            altitude_msl_m=given["altitude_m"],
            geoid_separation_m=given["geoid_separation_m"],
            minute_decimals=4,
        )
        sentence = s.write_gga_fields(fields, talker=given["talker"])
    except Exception as error:
        raise refusal(error, "no_solution") from error
    return {"sentence": sentence.rstrip("\r\n")}


@call("rtcm.decode_station")
def rtcm_decode_station(given, options, folder):
    try:
        (message,) = s.decode_rtcm(bytes.fromhex(given["frame_hex"]))
    except Exception as error:
        raise refusal(error, "parse") from error
    station = message.station_coordinates
    return {
        "message_number": station.message_number,
        "station_id": station.reference_station_id,
        "position_m": [station.x_m, station.y_m, station.z_m],
        "antenna_height_m": station.antenna_height_m,
    }


@call("oem.read")
def oem_read(given, options, folder):
    try:
        message = s.parse_oem_kvn(_text(given["message"], folder))
    except Exception as error:
        raise refusal(error, "parse") from error
    segment = message.segments[0]
    return {
        "segment_count": len(message.segments),
        "object_id": segment.metadata.object_id,
        "ref_frame": segment.metadata.ref_frame,
        "time_system": segment.metadata.time_system,
        "epochs": [state.epoch for state in segment.states],
        "positions_km": [state.position_km for state in segment.states],
        "velocities_km_s": [state.velocity_km_s for state in segment.states],
        "covariance_count": len(segment.covariances),
    }


@call("opm.read")
def opm_read(given, options, folder):
    try:
        message = s.parse_opm_kvn(_text(given["message"], folder))
    except Exception as error:
        raise refusal(error, "parse") from error
    return {
        "object_id": message.metadata.object_id,
        "ref_frame": message.metadata.ref_frame,
        "time_system": message.metadata.time_system,
        "epoch": message.state.epoch,
        "position_km": message.state.position_km,
        "velocity_km_s": message.state.velocity_km_s,
        "mass_kg": message.spacecraft and message.spacecraft.mass_kg,
        "maneuver_count": len(message.maneuvers),
    }


@call("cdm.read")
def cdm_read(given, options, folder):
    try:
        message = s.parse_cdm_kvn(_text(given["message"], folder))
    except Exception as error:
        raise refusal(error, "parse") from error
    first = message.object1
    return {
        "message_id": message.message_id,
        "tca": message.tca,
        "miss_distance_m": message.miss_distance_m,
        "relative_speed_m_s": message.relative_speed_m_s,
        "collision_probability": message.collision_probability,
        "object_1_name": first.object_name,
        "object_2_name": message.object2.object_name,
        "object_1_position_km": first.position_km,
        "object_1_velocity_km_s": first.velocity_km_s,
        "object_1_covariance_rtn_m2": first.covariance_rtn,
    }


@call("omm.read")
def omm_read(given, options, folder):
    text = _text(given["message"], folder)
    reader = s.parse_omm_json if text.lstrip()[0] in "[{" else s.parse_omm_kvn
    try:
        message = reader(text)
    except Exception as error:
        raise refusal(error, "parse") from error
    names = ("year", "month", "day", "hour", "minute", "second", "microsecond")
    return {
        "object_name": message.object_name,
        "object_id": message.object_id,
        "norad_cat_id": message.norad_cat_id,
        "epoch": [getattr(message.epoch, name) for name in names],
        "mean_motion_rev_per_day": message.mean_motion,
        "eccentricity": message.eccentricity,
        "inclination_deg": message.inclination_deg,
        "right_ascension_deg": message.ra_of_asc_node_deg,
        "argument_of_perigee_deg": message.arg_of_pericenter_deg,
        "mean_anomaly_deg": message.mean_anomaly_deg,
        "bstar": message.bstar,
    }


@call("tle.read")
def tle_read(given, options, folder):
    try:
        tle = s.Tle(given["line_1"], given["line_2"])
    except Exception as error:
        raise refusal(error, "parse") from error
    elements = tle.elements
    return {
        "catalog_number": elements.catalog_number.strip(),
        "epoch_year": elements.epoch_year,
        "epoch_day_of_year": elements.epoch_day_of_year,
        "mean_motion_rev_per_day": elements.mean_motion,
        "eccentricity": elements.eccentricity,
        "inclination_deg": elements.inclination_deg,
        "right_ascension_deg": elements.raan_deg,
        "argument_of_perigee_deg": elements.arg_perigee_deg,
        "mean_anomaly_deg": elements.mean_anomaly_deg,
        "bstar": elements.bstar,
        "checksum_warning_count": len(tle.checksum_warnings),
    }


SYSTEMS = (
    s.GnssSystem.GPS,
    s.GnssSystem.GLONASS,
    s.GnssSystem.GALILEO,
    s.GnssSystem.BEIDOU,
    s.GnssSystem.QZSS,
    s.GnssSystem.NAVIC,
    s.GnssSystem.SBAS,
)


@call("rinex_obs.pseudoranges")
def rinex_obs_pseudoranges(given, options, folder):
    index = given["epoch_index"]
    try:
        obs = s.load_rinex_obs(given_file(given["observations"], folder))
        if index >= len(obs.epochs):
            raise CaseError("not_found", f"no epoch {index}")
        policy = None
        if "signals" in options:
            systems = {member.letter: member for member in SYSTEMS}
            signals = options["signals"].items()
            policy = s.SignalPolicy([(systems[name], codes) for name, codes in signals])
        rows = obs.pseudoranges(index, policy)
    except CaseError:
        raise
    except Exception as error:
        raise refusal(error, "not_found") from error
    return {"satellites": rows.satellites, "pseudoranges_m": rows.ranges_m}


@call("rinex_clock.value")
def rinex_clock_value(given, options, folder):
    try:
        product = s.load_rinex_clock(given_file(given["product"], folder))
        clock = product.clock_s_at_instant(
            given["satellite"], clock_instant(given["time"])
        )
    except Exception as error:
        raise refusal(error, "parse") from error
    if clock is None:
        raise CaseError("not_found", "no clock at this time")
    return {"clock_s": clock}


@call("ionex.slant_delay")
def ionex_slant_delay(given, options, folder):
    names = ("latitude_deg", "longitude_deg", "azimuth_deg", "elevation_deg")
    policy = s.IonexSlantPolicy.default_policy()
    if "coverage" in options:
        coverage = getattr(s.IonexCoveragePolicy, options["coverage"].upper())
        policy = policy.with_coverage(coverage)
    try:
        product = s.load_ionex(given_file(given["product"], folder))
        found = s.ionex_slant_delay_at_instant_with_policy(
            product,
            *(given[name] for name in names),
            clock_instant(given["time"]),
            given["frequency_hz"],
            policy,
        )
    except Exception as error:
        if "out of coverage" in str(error):
            raise CaseError("not_found", str(error)) from error
        raise refusal(error, "parse") from error
    return {"delay_m": found.delay_m}
