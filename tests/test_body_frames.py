"""Tests for body-fixed frames, IAU WGCCRE 2015, binary PCK, lunar PA/ME,
ellipsoids, planetocentric/planetographic coordinates, sub-observer points,
illumination angles, and planetary/lunar surface observers.
"""

import json
import math
import pathlib
import struct

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64

BF_FIXTURES = pathlib.Path(CORE_FIXTURES) / "body_frames"


def _f64_bits(value: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", float(value)))[0]


def _assert_bits(actual: float, expected_hex: str, label: str = "") -> None:
    expected = int(expected_hex, 16)
    got = _f64_bits(actual)
    assert got == expected, f"{label}: {got:#018x} != {expected:#018x}"


def _assert_vec_bits(
    actual: np.ndarray, expected_hexes: list[str], label: str = ""
) -> None:
    assert isinstance(actual, np.ndarray)
    assert actual.dtype == np.float64
    assert actual.shape == (len(expected_hexes),)
    for i, exp in enumerate(expected_hexes):
        _assert_bits(float(actual[i]), exp, f"{label}[{i}]")


def _assert_mat_bits(
    actual: np.ndarray, expected_rows: list[list[str]], label: str = ""
) -> None:
    assert isinstance(actual, np.ndarray)
    assert actual.dtype == np.float64
    assert actual.shape == (len(expected_rows), len(expected_rows[0]))
    for i, row in enumerate(expected_rows):
        for j, exp in enumerate(row):
            _assert_bits(float(actual[i, j]), exp, f"{label}[{i},{j}]")


def _assert_orientation(
    orient: sidereon.BodyOrientation, expected: dict, label: str
) -> None:
    _assert_bits(orient.et_tdb_s, expected["et_tdb_s"], f"{label}.et_tdb_s")
    _assert_mat_bits(
        orient.rotation_icrf_to_fixed,
        expected["rotation_icrf_to_fixed"],
        f"{label}.R",
    )
    _assert_mat_bits(
        orient.rotation_rate_icrf_to_fixed,
        expected["rotation_rate_icrf_to_fixed"],
        f"{label}.dRdt",
    )
    _assert_mat_bits(
        orient.state_transform_6x6(),
        expected["state_transform_6x6"],
        f"{label}.sxform",
    )
    _assert_vec_bits(
        orient.angular_velocity_icrf_rad_s(),
        expected["angular_velocity_icrf_rad_s"],
        f"{label}.av_icrf",
    )
    _assert_vec_bits(
        orient.angular_velocity_fixed_rad_s(),
        expected["angular_velocity_fixed_rad_s"],
        f"{label}.av_fixed",
    )


def _assert_pck_transform(
    tf: sidereon.PckTransform, expected: dict, label: str
) -> None:
    assert tf.frame_id == expected["frame_id"]
    assert tf.base_frame_id == expected["base_frame_id"]
    _assert_bits(tf.et_tdb_s, expected["et_tdb_s"], f"{label}.et_tdb_s")
    _assert_mat_bits(tf.rotation, expected["rotation"], f"{label}.R")
    _assert_mat_bits(tf.rotation_rate, expected["rotation_rate"], f"{label}.dRdt")
    _assert_mat_bits(
        tf.state_transform_6x6(),
        expected["state_transform_6x6"],
        f"{label}.sxform",
    )
    _assert_vec_bits(
        tf.angular_velocity_base_rad_s(),
        expected["angular_velocity_base_rad_s"],
        f"{label}.av_base",
    )


def _assert_observation(
    obs: sidereon.BodySurfaceObservation, expected: dict, label: str
) -> None:
    _assert_bits(obs.look_angle.azimuth_deg, expected["azimuth_deg"], f"{label}.az")
    _assert_bits(obs.look_angle.elevation_deg, expected["elevation_deg"], f"{label}.el")
    _assert_bits(obs.look_angle.range_km, expected["range_km"], f"{label}.range")
    _assert_vec_bits(
        obs.look_angle.topocentric_enu_km,
        expected["topocentric_enu_km"],
        f"{label}.enu",
    )
    _assert_bits(obs.light_time_s, expected["light_time_s"], f"{label}.lt")
    _assert_vec_bits(
        obs.astrometric_icrf_km, expected["astrometric_icrf_km"], f"{label}.astro"
    )
    _assert_vec_bits(
        obs.apparent_icrf_km, expected["apparent_icrf_km"], f"{label}.app_icrf"
    )
    _assert_vec_bits(
        obs.apparent_body_fixed_km,
        expected["apparent_body_fixed_km"],
        f"{label}.app_fixed",
    )


def test_constants_and_iau_body_catalogue():
    assert sidereon.NAIF_MOON_ID == 301
    assert sidereon.MOON_MEAN_RADIUS_KM == 1737.4
    assert sidereon.MOON_PA_DE421_FRAME_ID == 31006
    assert sidereon.MOON_ME_DE421_FRAME_ID == 31007
    assert sidereon.MOON_PA_DE440_FRAME_ID == 31008
    assert sidereon.MOON_ME_DE440_ME421_FRAME_ID == 31009

    bodies = sidereon.IauBody.all()
    assert len(bodies) == 61
    assert sidereon.IauBody.from_naif_id(499) == sidereon.IauBody.MARS
    assert sidereon.IauBody.from_naif_id(999999) is None
    assert sidereon.IauBody.MARS.naif_id == 499
    assert sidereon.IauBody.MARS.iau_frame_name == "IAU_MARS"
    assert sidereon.IauBody.MARS.frame == sidereon.BodyFixedFrame.iau(
        sidereon.IauBody.MARS
    )
    assert sidereon.IauBody.MARS.frame.center_body_id == 499
    assert sidereon.IauBody.MARS.frame.kind == "iau"
    assert sidereon.IauBody.MARS.frame.iau_body == sidereon.IauBody.MARS
    assert sidereon.IauBody.MARS.frame.moon_series is None
    assert sidereon.IauBody.MARS.frame.frame_id is None
    assert sidereon.IauBody.MARS.frame.body_id is None
    assert sidereon.IauBody.VENUS.is_retrograde is True
    assert sidereon.IauBody.MARS.is_retrograde is False
    radii = sidereon.IauBody.PHOBOS.radii_km
    assert isinstance(radii, np.ndarray)
    assert radii.shape == (3,)
    assert list(sidereon.IauBody.MOON.radii_km) == [1737.4, 1737.4, 1737.4]


def test_iau_orientation_matches_goldens_and_cspice():
    g = core_goldens()["api_470_final"]["body_frames"]
    et = hex_to_f64(g["et"])
    iau = g["iau"]

    mars_angles = sidereon.iau_orientation_angles(sidereon.IauBody.MARS, et)
    assert mars_angles.body == sidereon.IauBody.MARS
    _assert_bits(mars_angles.pole_ra_rad, iau["mars_angles"]["pole_ra_rad"])
    _assert_bits(mars_angles.pole_dec_rad, iau["mars_angles"]["pole_dec_rad"])
    _assert_bits(
        mars_angles.prime_meridian_rad, iau["mars_angles"]["prime_meridian_rad"]
    )
    _assert_bits(
        mars_angles.pole_ra_rate_rad_s, iau["mars_angles"]["pole_ra_rate_rad_s"]
    )
    _assert_bits(
        mars_angles.pole_dec_rate_rad_s, iau["mars_angles"]["pole_dec_rate_rad_s"]
    )
    _assert_bits(
        mars_angles.prime_meridian_rate_rad_s,
        iau["mars_angles"]["prime_meridian_rate_rad_s"],
    )
    _assert_bits(mars_angles.pole_ra_0_2pi_rad, iau["mars_angles"]["pole_ra_0_2pi_rad"])
    _assert_bits(
        mars_angles.prime_meridian_0_2pi_rad,
        iau["mars_angles"]["prime_meridian_0_2pi_rad"],
    )

    phobos_angles = sidereon.iau_orientation_angles(
        sidereon.IauBody.PHOBOS, -123_456_789.25
    )
    _assert_bits(phobos_angles.pole_ra_rad, iau["phobos_angles"]["pole_ra_rad"])
    _assert_bits(phobos_angles.pole_dec_rad, iau["phobos_angles"]["pole_dec_rad"])
    _assert_bits(
        phobos_angles.prime_meridian_rad, iau["phobos_angles"]["prime_meridian_rad"]
    )

    mars_orient = sidereon.iau_orientation(sidereon.IauBody.MARS, et)
    assert mars_orient == mars_angles.to_orientation()
    assert mars_orient == sidereon.iau_orientation_by_naif_id(499, et)
    _assert_orientation(mars_orient, iau["mars_orientation"], "iau_mars")

    icrf_pos = sidereon.BodyInertialPositionKm(499, [3500.0, -1200.0, 800.0])
    fixed_pos = mars_orient.icrf_to_body_fixed_position(icrf_pos)
    assert fixed_pos.frame == sidereon.IauBody.MARS.frame
    assert fixed_pos.center_body_id == 499
    _assert_vec_bits(fixed_pos.position_km, iau["mars_fixed_pos"], "mars_fixed_pos")
    icrf_back = mars_orient.body_fixed_to_icrf_position(fixed_pos)
    assert icrf_back.center_body_id == 499
    _assert_vec_bits(
        icrf_back.position_km, iau["mars_icrf_pos_back"], "mars_icrf_pos_back"
    )

    icrf_state = sidereon.BodyInertialStateKm(
        499, [3500.0, -1200.0, 800.0], [1.2, 2.3, -0.7]
    )
    fixed_state = mars_orient.icrf_to_body_fixed_state(icrf_state)
    _assert_vec_bits(
        fixed_state.position_km, iau["mars_fixed_state_pos"], "mars_fixed_state_pos"
    )
    _assert_vec_bits(
        fixed_state.velocity_km_s, iau["mars_fixed_state_vel"], "mars_fixed_state_vel"
    )
    icrf_state_back = mars_orient.body_fixed_to_icrf_state(fixed_state)
    _assert_vec_bits(
        icrf_state_back.position_km,
        iau["mars_icrf_state_back_pos"],
        "mars_icrf_state_back_pos",
    )
    _assert_vec_bits(
        icrf_state_back.velocity_km_s,
        iau["mars_icrf_state_back_vel"],
        "mars_icrf_state_back_vel",
    )

    # Check every body/epoch in the CSPICE IAU pck00011 reference table bit-for-bit.
    cspice_iau = json.loads((BF_FIXTURES / "iau_pck00011_cspice.json").read_text())
    for case in cspice_iau["cases"]:
        case_et = hex_to_f64(case["et_bits"])
        orient = sidereon.iau_orientation_by_naif_id(case["naif_id"], case_et)
        _assert_mat_bits(orient.rotation_icrf_to_fixed, case["rot_bits"], case["name"])
        _assert_mat_bits(
            orient.rotation_rate_icrf_to_fixed, case["drdt_bits"], case["name"]
        )
        _assert_vec_bits(
            orient.angular_velocity_icrf_rad_s(), case["av_bits"], case["name"]
        )


def test_binary_pck_and_kernels_match_goldens_and_cspice():
    g = core_goldens()["api_470_final"]["body_frames"]
    et = hex_to_f64(g["et"])
    pck_g = g["pck"]

    moon_de440_bytes = (BF_FIXTURES / "moon_pa_de440_excerpt.bpc").read_bytes()
    daf = sidereon.parse_daf_pck(moon_de440_bytes)
    assert daf.file_record.id_word == "DAF/PCK"
    assert daf.file_record.byte_order == sidereon.DafByteOrder.LITTLE_ENDIAN
    assert daf.file_record.double_components == 2
    assert daf.file_record.integer_components == 5
    assert len(daf.segments) == 4

    moon_de440 = sidereon.BinaryPck.from_bytes(moon_de440_bytes)
    assert moon_de440 == sidereon.BinaryPck.load(
        BF_FIXTURES / "moon_pa_de440_excerpt.bpc"
    )
    assert moon_de440.file_record == daf.file_record
    assert moon_de440.segments == daf.segments

    earth_pck = sidereon.BinaryPck.load(BF_FIXTURES / "earth_itrf93_excerpt.bpc")
    assert earth_pck.segments[0].base_frame_id == 17  # ECLIPJ2000
    type3_pck = sidereon.BinaryPck.load(BF_FIXTURES / "synthetic_type3.bpc")
    type20_pck = sidereon.BinaryPck.load(BF_FIXTURES / "synthetic_type20.bpc")

    _assert_pck_transform(
        moon_de440.raw_transform(31008, et), pck_g["moon_de440_raw"], "moon_de440_raw"
    )
    _assert_pck_transform(
        earth_pck.raw_transform(3000, et), pck_g["earth_raw"], "earth_raw"
    )
    _assert_pck_transform(
        earth_pck.transform_from_inertial_frame(3000, 1, et),
        pck_g["earth_from_j2000"],
        "earth_from_j2000",
    )
    earth_orient = earth_pck.orientation(3000, 399, et)
    assert earth_orient.frame == sidereon.BodyFixedFrame.pck_frame(3000, 399)
    assert earth_orient.frame.kind == "pck_frame"
    assert earth_orient.frame.frame_id == 3000
    assert earth_orient.frame.body_id == 399
    assert earth_orient.frame.center_body_id == 399
    _assert_orientation(earth_orient, pck_g["earth_orientation"], "earth_orient")
    _assert_orientation(
        type3_pck.orientation(31099, 301, 2000.0),
        pck_g["type3_orientation"],
        "type3_orient",
    )
    _assert_orientation(
        type20_pck.orientation(31098, 301, 129_600.25),
        pck_g["type20_orientation"],
        "type20_orient",
    )

    pool = sidereon.BinaryPckKernels()
    assert pool.is_empty()
    assert len(pool) == 0
    pool.push(moon_de440)
    pool.push_bytes((BF_FIXTURES / "earth_itrf93_excerpt.bpc").read_bytes())
    pool.load(BF_FIXTURES / "synthetic_type3.bpc")
    assert not pool.is_empty()
    assert len(pool) == 3
    assert len(pool.kernels) == 3
    assert pool.raw_transform(3000, et) == earth_pck.raw_transform(3000, et)
    assert pool.transform_from_inertial_frame(3000, 1, et) == (
        earth_pck.transform_from_inertial_frame(3000, 1, et)
    )
    assert pool.orientation(31099, 301, 2000.0) == type3_pck.orientation(
        31099, 301, 2000.0
    )

    # Full CSPICE binary PCK fixture comparison (Types 2, 3, 20).
    cspice_pck = json.loads((BF_FIXTURES / "pck_binary_cspice.json").read_text())
    for case in cspice_pck["moon_pa_de440_cases"]:
        orient = moon_de440.orientation(31008, 301, hex_to_f64(case["et_bits"]))
        _assert_mat_bits(orient.rotation_icrf_to_fixed, case["rot_bits"])
        _assert_mat_bits(orient.rotation_rate_icrf_to_fixed, case["drdt_bits"])
        _assert_vec_bits(orient.angular_velocity_icrf_rad_s(), case["av_bits"])
    for case in cspice_pck["type3_cases"]:
        orient = type3_pck.orientation(31099, 301, hex_to_f64(case["et_bits"]))
        _assert_mat_bits(orient.rotation_icrf_to_fixed, case["rot_bits"])
        _assert_mat_bits(orient.rotation_rate_icrf_to_fixed, case["drdt_bits"])
    for case in cspice_pck["type20_cases"]:
        orient = type20_pck.orientation(31098, 301, hex_to_f64(case["et_bits"]))
        _assert_mat_bits(orient.rotation_icrf_to_fixed, case["rot_bits"])
        _assert_mat_bits(orient.rotation_rate_icrf_to_fixed, case["drdt_bits"])


def test_lunar_pa_me_frames_match_goldens_and_cspice():
    g = core_goldens()["api_470_final"]["body_frames"]
    et = hex_to_f64(g["et"])
    mg = g["moon"]

    de421 = sidereon.MoonFrameSeries.DE421
    de440 = sidereon.MoonFrameSeries.DE440
    assert de421.pa_frame_id == sidereon.MOON_PA_DE421_FRAME_ID
    assert de421.me_frame_id == sidereon.MOON_ME_DE421_FRAME_ID
    assert de440.pa_frame_id == sidereon.MOON_PA_DE440_FRAME_ID
    assert de440.me_frame_id == sidereon.MOON_ME_DE440_ME421_FRAME_ID
    assert de440.pa_frame == sidereon.BodyFixedFrame.moon_pa(de440)
    assert de440.me_frame == sidereon.BodyFixedFrame.moon_me(de440)
    assert de440.pa_frame.kind == "moon_pa"
    assert de440.me_frame.kind == "moon_me"
    assert de440.pa_frame.moon_series == de440

    _assert_mat_bits(sidereon.moon_pa_to_me_matrix(de421), mg["de421_pa_to_me"])
    _assert_mat_bits(sidereon.moon_me_to_pa_matrix(de421), mg["de421_me_to_pa"])
    _assert_mat_bits(sidereon.moon_pa_to_me_matrix(de440), mg["de440_pa_to_me"])
    _assert_mat_bits(sidereon.moon_me_to_pa_matrix(de440), mg["de440_me_to_pa"])

    pck_421 = sidereon.BinaryPck.load(BF_FIXTURES / "moon_pa_de421_excerpt.bpc")
    pck_440 = sidereon.BinaryPck.load(BF_FIXTURES / "moon_pa_de440_excerpt.bpc")
    pool = sidereon.BinaryPckKernels([pck_421, pck_440])

    de421_pa = sidereon.moon_pa_orientation_from_pck(pck_421, de421, et)
    de421_me = sidereon.moon_me_orientation_from_pck(pck_421, de421, et)
    de440_pa = sidereon.moon_pa_orientation_from_kernels(pool, de440, et)
    de440_me = sidereon.moon_me_orientation_from_kernels(pool, de440, et)
    assert de440_pa == sidereon.moon_pa_orientation_from_pck(pck_440, de440, et)
    assert de440_me == sidereon.moon_me_orientation_from_pck(pck_440, de440, et)
    assert de440_me == sidereon.moon_pa_to_me_orientation(de440_pa)
    de440_pa_back = sidereon.moon_me_to_pa_orientation(de440_me)

    _assert_orientation(de421_pa, mg["de421_pa_orient"], "de421_pa")
    _assert_orientation(de421_me, mg["de421_me_orient"], "de421_me")
    _assert_orientation(de440_pa, mg["de440_pa_orient"], "de440_pa")
    _assert_orientation(de440_me, mg["de440_me_orient"], "de440_me")
    _assert_orientation(de440_pa_back, mg["de440_pa_from_me_orient"], "de440_pa_back")

    pa_pos = sidereon.BodyFixedPositionKm(de440.pa_frame, [1500.25, -420.5, 760.125])
    me_pos = sidereon.moon_pa_to_me_position(pa_pos)
    assert me_pos.frame == de440.me_frame
    _assert_vec_bits(me_pos.position_km, mg["sample_me_pos"], "sample_me_pos")
    pa_pos_back = sidereon.moon_me_to_pa_position(me_pos)
    assert pa_pos_back.frame == de440.pa_frame
    _assert_vec_bits(
        pa_pos_back.position_km, mg["sample_pa_pos_back"], "sample_pa_pos_back"
    )

    pa_state = sidereon.BodyFixedStateKm(
        de440.pa_frame, [1500.25, -420.5, 760.125], [-0.025, 0.045, 0.118]
    )
    me_state = sidereon.moon_pa_to_me_state(pa_state)
    assert me_state.frame == de440.me_frame
    _assert_vec_bits(me_state.position_km, mg["sample_me_state_pos"])
    _assert_vec_bits(me_state.velocity_km_s, mg["sample_me_state_vel"])
    pa_state_back = sidereon.moon_me_to_pa_state(me_state)
    _assert_vec_bits(pa_state_back.position_km, mg["sample_pa_state_back_pos"])
    _assert_vec_bits(pa_state_back.velocity_km_s, mg["sample_pa_state_back_vel"])


def test_surface_ellipsoids_coords_and_observations_match_goldens():
    g = core_goldens()["api_470_final"]["body_frames"]
    et = hex_to_f64(g["et"])
    sg = g["surface"]

    phobos_ell = sidereon.BodyEllipsoid.triaxial(13.0, 11.4, 9.1)
    assert not phobos_ell.is_biaxial
    assert phobos_ell.a_km == 13.0
    assert phobos_ell.b_km == 11.4
    assert phobos_ell.c_km == 9.1
    _assert_bits(phobos_ell.flattening, sg["phobos_flattening"])

    sphere = sidereon.BodyEllipsoid.sphere(1737.4)
    assert sphere.is_biaxial
    assert sphere.flattening == 0.0
    oblate = sidereon.BodyEllipsoid.oblate(3396.19, 3376.20)
    assert oblate.is_biaxial

    wgs84 = sidereon.BodyEllipsoid.from_flattening(6378.137, 1.0 / 298.257_223_563)
    _assert_bits(wgs84.c_km, sg["wgs84_c_km"])

    phobos_query = [18.5, -14.2, 9.75]
    nearest, alt = phobos_ell.nearest_point(phobos_query)
    _assert_vec_bits(nearest, sg["phobos_nearest"])
    _assert_bits(alt, sg["phobos_alt"])
    _assert_vec_bits(phobos_ell.surface_normal(nearest), sg["phobos_normal"])
    _assert_vec_bits(
        phobos_ell.surface_point_at_direction(phobos_query), sg["phobos_edpnt"]
    )
    hit = phobos_ell.surface_intercept([30.0, 0.0, 0.0], [-1.0, 0.1, 0.05])
    assert hit is not None
    _assert_vec_bits(hit, sg["phobos_intercept"])
    miss = phobos_ell.surface_intercept([30.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert miss is None

    # Planetocentric
    de440_me_frame = sidereon.MoonFrameSeries.DE440.me_frame
    pc_in = sidereon.PlanetocentricPosition.from_degrees(35.25, -18.5, 1739.4)
    assert pc_in == sidereon.PlanetocentricPosition.from_radians(
        math.radians(35.25), math.radians(-18.5), 1739.4
    )
    pc_rect = sidereon.planetocentric_to_body_fixed(de440_me_frame, pc_in)
    _assert_vec_bits(pc_rect.position_km, sg["pc_rect"])
    pc_back = sidereon.body_fixed_to_planetocentric(pc_rect)
    _assert_bits(pc_back.longitude_east_rad, sg["pc_back"]["longitude_east_rad"])
    _assert_bits(pc_back.latitude_rad, sg["pc_back"]["latitude_rad"])
    _assert_bits(pc_back.radius_km, sg["pc_back"]["radius_km"])
    pc_surface = sidereon.planetocentric_surface_to_body_fixed(
        sidereon.IauBody.PHOBOS.frame, phobos_ell, 0.75, -0.35
    )
    _assert_vec_bits(pc_surface.position_km, sg["pc_surface"])

    # Planetographic (biaxial Mars and triaxial Phobos, plus longitude sense)
    assert (
        sidereon.PositiveLongitudeSense.for_iau_body(sidereon.IauBody.EARTH)
        == sidereon.PositiveLongitudeSense.EAST
    )
    assert (
        sidereon.PositiveLongitudeSense.for_iau_body(sidereon.IauBody.MOON)
        == sidereon.PositiveLongitudeSense.EAST
    )
    assert (
        sidereon.PositiveLongitudeSense.for_iau_body(sidereon.IauBody.MARS)
        == sidereon.PositiveLongitudeSense.WEST
    )
    assert (
        sidereon.PositiveLongitudeSense.for_iau_body(sidereon.IauBody.VENUS)
        == sidereon.PositiveLongitudeSense.EAST
    )

    mars_ell = sidereon.BodyEllipsoid.from_iau_body(sidereon.IauBody.MARS)
    mars_pgr_in = sidereon.PlanetographicPosition.from_degrees(
        215.4, 18.65, 2.5, sidereon.PositiveLongitudeSense.WEST
    )
    mars_pgr_rect = sidereon.planetographic_to_body_fixed(
        sidereon.IauBody.MARS.frame, mars_ell, mars_pgr_in
    )
    _assert_vec_bits(mars_pgr_rect.position_km, sg["mars_pgr_rect"])
    mars_pgr_back = sidereon.body_fixed_to_planetographic(
        mars_pgr_rect, mars_ell, sidereon.PositiveLongitudeSense.WEST
    )
    _assert_bits(mars_pgr_back.longitude_rad, sg["mars_pgr_back"]["longitude_rad"])
    _assert_bits(mars_pgr_back.latitude_rad, sg["mars_pgr_back"]["latitude_rad"])
    _assert_bits(mars_pgr_back.altitude_km, sg["mars_pgr_back"]["altitude_km"])

    phobos_pgr_in = sidereon.PlanetographicPosition.from_degrees(
        125.0, 28.0, 1.25, sidereon.PositiveLongitudeSense.WEST
    )
    phobos_pgr_rect = sidereon.planetographic_to_body_fixed(
        sidereon.IauBody.PHOBOS.frame, phobos_ell, phobos_pgr_in
    )
    _assert_vec_bits(phobos_pgr_rect.position_km, sg["phobos_pgr_rect"])
    phobos_pgr_back = sidereon.body_fixed_to_planetographic(
        phobos_pgr_rect, phobos_ell, sidereon.PositiveLongitudeSense.WEST
    )
    _assert_bits(phobos_pgr_back.longitude_rad, sg["phobos_pgr_back"]["longitude_rad"])
    _assert_bits(phobos_pgr_back.latitude_rad, sg["phobos_pgr_back"]["latitude_rad"])
    _assert_bits(phobos_pgr_back.altitude_km, sg["phobos_pgr_back"]["altitude_km"])

    # Sub-observer point (NearPoint & Intercept)
    sub_obs_pos = sidereon.BodyFixedPositionKm(
        sidereon.IauBody.PHOBOS.frame, [45.0, -30.0, 22.0]
    )
    sub_near = sidereon.sub_observer_point_on_body(
        phobos_ell, sub_obs_pos, sidereon.SubPointMethod.NEAR_POINT
    )
    _assert_vec_bits(
        sub_near.surface_point.position_km, sg["sub_near"]["surface_point"]
    )
    _assert_bits(sub_near.altitude_km, sg["sub_near"]["altitude_km"])
    _assert_vec_bits(
        sub_near.observer_to_surface_km, sg["sub_near"]["observer_to_surface_km"]
    )
    sub_int = sidereon.sub_observer_point_on_body(
        phobos_ell, sub_obs_pos, sidereon.SubPointMethod.INTERCEPT
    )
    _assert_vec_bits(sub_int.surface_point.position_km, sg["sub_int"]["surface_point"])
    _assert_bits(sub_int.altitude_km, sg["sub_int"]["altitude_km"])
    _assert_vec_bits(
        sub_int.observer_to_surface_km, sg["sub_int"]["observer_to_surface_km"]
    )

    # Illumination angles
    illum_surface = sidereon.planetocentric_surface_to_body_fixed(
        sidereon.IauBody.MARS.frame, mars_ell, 0.4, 0.3
    )
    illum_obs = sidereon.BodyFixedPositionKm(
        sidereon.IauBody.MARS.frame, [9000.0, 4500.0, 3200.0]
    )
    illum_sun = sidereon.BodyFixedPositionKm(
        sidereon.IauBody.MARS.frame, [1.5e8, 8.0e7, 5.0e7]
    )
    illum = sidereon.surface_illumination_angles(
        mars_ell, illum_surface, illum_obs, illum_sun
    )
    _assert_bits(illum.phase_rad, sg["illumination"]["phase_rad"])
    _assert_bits(illum.incidence_rad, sg["illumination"]["incidence_rad"])
    _assert_bits(illum.emission_rad, sg["illumination"]["emission_rad"])
    assert math.isclose(
        illum.phase_deg, math.degrees(illum.phase_rad), rel_tol=0, abs_tol=1e-12
    )

    # Surface observer & observe_from_body_surface
    moon_ell = sidereon.BodyEllipsoid.from_iau_body(sidereon.IauBody.MOON)
    lunar_observer = sidereon.BodySurfaceObserver.from_planetocentric(
        de440_me_frame,
        moon_ell,
        sidereon.PlanetocentricPosition.from_degrees(
            23.473_14, 0.674_16, moon_ell.a_km
        ),
    )
    assert lunar_observer == sidereon.BodySurfaceObserver.from_body_fixed(
        lunar_observer.position, moon_ell
    )
    mars_obs = sidereon.BodySurfaceObserver.from_planetographic(
        sidereon.IauBody.MARS.frame, mars_ell, mars_pgr_in
    )
    assert mars_obs.position == mars_pgr_rect

    enu = lunar_observer.local_enu_basis()
    _assert_vec_bits(enu.east, sg["enu_basis"]["east"])
    _assert_vec_bits(enu.north, sg["enu_basis"]["north"])
    _assert_vec_bits(enu.up, sg["enu_basis"]["up"])

    direct_target = sidereon.BodyFixedPositionKm(
        de440_me_frame, [374_008.654, -23_435.970, 10_141.334]
    )
    direct_look = lunar_observer.look_angle_from_body_fixed(direct_target)
    _assert_bits(direct_look.azimuth_deg, sg["direct_look"]["azimuth_deg"])
    _assert_bits(direct_look.elevation_deg, sg["direct_look"]["elevation_deg"])
    _assert_bits(direct_look.range_km, sg["direct_look"]["range_km"])
    _assert_vec_bits(
        direct_look.topocentric_enu_km, sg["direct_look"]["topocentric_enu_km"]
    )

    pck_440 = sidereon.BinaryPck.load(BF_FIXTURES / "moon_pa_de440_excerpt.bpc")
    de440_me = sidereon.moon_me_orientation_from_pck(
        pck_440, sidereon.MoonFrameSeries.DE440, et
    )
    spk = sidereon.load_spk(BF_FIXTURES / "moon_mars_de440s_excerpt.bsp")
    spk_pool = sidereon.SpkKernels([spk])

    obs_app = sidereon.observe_from_body_surface(
        lunar_observer, de440_me, sidereon.BodyTarget.spk(spk, 399)
    )
    _assert_observation(obs_app, sg["obs_spk_apparent"], "obs_spk_apparent")
    assert obs_app == sidereon.observe_from_body_surface(
        lunar_observer,
        de440_me,
        sidereon.BodyTarget.spk_kernels(spk_pool, 399),
        sidereon.BodyObserveOptions(),
    )

    obs_geo = sidereon.observe_from_body_surface(
        lunar_observer,
        de440_me,
        sidereon.BodyTarget.spk(spk, 399),
        sidereon.BodyObserveOptions.geometric(),
    )
    _assert_observation(obs_geo, sg["obs_spk_geometric"], "obs_spk_geometric")

    obs_astro = sidereon.observe_from_body_surface(
        lunar_observer,
        de440_me,
        sidereon.BodyTarget.spk(spk, 399),
        sidereon.BodyObserveOptions.astrometric(),
    )
    _assert_observation(obs_astro, sg["obs_spk_astrometric"], "obs_spk_astrometric")
    assert (
        sidereon.BodyObserveOptions()
        .with_light_time(True)
        .with_deflection(False)
        .with_aberration(False)
        == sidereon.BodyObserveOptions.astrometric()
    )

    obs_bary = sidereon.observe_from_body_surface(
        lunar_observer,
        de440_me,
        sidereon.BodyTarget.barycentric_state(
            spk, [1.45e8, -3.2e7, 1.1e7], [-5.0, 24.0, 9.5]
        ),
    )
    _assert_observation(obs_bary, sg["obs_bary_state"], "obs_bary_state")

    moon_ssb = spk.state_in_frame(301, 0, et, 1)
    earth_ssb = spk.state_in_frame(399, 0, et, 1)
    sun_ssb = spk.state_in_frame(10, 0, et, 1)
    obs_direct = sidereon.observe_from_body_surface(
        lunar_observer,
        de440_me,
        sidereon.BodyTarget.direct_barycentric_states(
            moon_ssb.position_km,
            moon_ssb.velocity_km_s,
            earth_ssb.position_km,
            earth_ssb.velocity_km_s,
            sun_position_km=sun_ssb.position_km,
        ),
    )
    _assert_observation(obs_direct, sg["obs_direct"], "obs_direct")

    obs_direct_no_sun = sidereon.observe_from_body_surface(
        lunar_observer,
        de440_me,
        sidereon.BodyTarget.direct_barycentric_states(
            moon_ssb.position_km,
            moon_ssb.velocity_km_s,
            earth_ssb.position_km,
            earth_ssb.velocity_km_s,
        ),
    )
    _assert_observation(obs_direct_no_sun, sg["obs_direct_no_sun"], "obs_direct_no_sun")


def test_body_frames_error_paths_and_frame_mixing_safety():
    g = core_goldens()["api_470_final"]["body_frames"]
    et = hex_to_f64(g["et"])

    # Base class hierarchy and default detail attribute on hand-built errors.
    assert issubclass(sidereon.BodyFrameError, sidereon.SidereonError)
    assert issubclass(sidereon.BodyFrameError, ValueError)
    assert issubclass(sidereon.PckError, sidereon.SidereonError)
    assert issubclass(sidereon.BodyObserveError, sidereon.SidereonError)
    assert sidereon.BodyFrameError("manual").detail is None
    assert sidereon.PckError("manual").detail is None
    assert sidereon.BodyObserveError("manual").detail is None

    # Unknown IAU body
    with pytest.raises(sidereon.BodyFrameError) as exc:
        sidereon.iau_orientation_by_naif_id(999999, 0.0)
    assert exc.value.detail["kind"] == "unknown_body"
    assert exc.value.detail["naif_id"] == 999999

    # Frame mismatch: Moon PA position passed to Mars orientation
    mars_orient = sidereon.iau_orientation(sidereon.IauBody.MARS, et)
    moon_pa_pos = sidereon.BodyFixedPositionKm(
        sidereon.MoonFrameSeries.DE440.pa_frame, [1737.4, 0.0, 0.0]
    )
    with pytest.raises(sidereon.BodyFrameError) as exc:
        mars_orient.body_fixed_to_icrf_position(moon_pa_pos)
    assert exc.value.detail["kind"] == "frame_mismatch"
    assert exc.value.detail["expected"] == sidereon.IauBody.MARS.frame
    assert exc.value.detail["actual"] == sidereon.MoonFrameSeries.DE440.pa_frame

    # Mixing PA vs ME on lunar helpers raises BodyFrameError(frame_mismatch)
    with pytest.raises(sidereon.BodyFrameError) as exc:
        sidereon.moon_me_to_pa_position(moon_pa_pos)
    assert exc.value.detail["kind"] == "frame_mismatch"

    # Center mismatch: Earth-centered ICRF position passed to Mars orientation
    earth_icrf = sidereon.BodyInertialPositionKm(399, [7000.0, 0.0, 0.0])
    with pytest.raises(sidereon.BodyFrameError) as exc:
        mars_orient.icrf_to_body_fixed_position(earth_icrf)
    assert exc.value.detail["kind"] == "center_mismatch"
    assert exc.value.detail["expected"] == 499
    assert exc.value.detail["actual"] == 399

    # Mixing frames in surface_illumination_angles
    mars_ell = sidereon.BodyEllipsoid.from_iau_body(sidereon.IauBody.MARS)
    mars_pt = sidereon.BodyFixedPositionKm(
        sidereon.IauBody.MARS.frame, [3396.19, 0.0, 0.0]
    )
    with pytest.raises(sidereon.BodyFrameError) as exc:
        sidereon.surface_illumination_angles(mars_ell, mars_pt, moon_pa_pos, mars_pt)
    assert exc.value.detail["kind"] == "frame_mismatch"

    # Mixing frames between observer and orientation in observe_from_body_surface
    moon_ell = sidereon.BodyEllipsoid.from_iau_body(sidereon.IauBody.MOON)
    lunar_obs = sidereon.BodySurfaceObserver.from_body_fixed(moon_pa_pos, moon_ell)
    with pytest.raises(sidereon.BodyObserveError) as exc:
        sidereon.observe_from_body_surface(
            lunar_obs,
            mars_orient,
            sidereon.BodyTarget.direct_barycentric_states(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0e8, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ),
        )
    assert exc.value.detail["kind"] == "body_frame"
    assert exc.value.detail["cause"]["kind"] == "frame_mismatch"

    # Non-finite input and degenerate geometry
    with pytest.raises(sidereon.BodyFrameError) as exc:
        sidereon.BodyFixedPositionKm(
            sidereon.IauBody.MARS.frame, [float("nan"), 0.0, 0.0]
        )
    assert exc.value.detail["kind"] == "invalid_input"

    with pytest.raises(sidereon.BodyFrameError) as exc:
        sidereon.BodyEllipsoid.triaxial(0.0, 1.0, 1.0)
    assert exc.value.detail["kind"] == "invalid_input"

    with pytest.raises(sidereon.BodyFrameError) as exc:
        mars_ell.surface_normal([0.0, 0.0, 0.0])
    assert exc.value.detail["kind"] == "degenerate_geometry"

    # PCK errors: truncated, wrong DAF ID, unknown frame, coverage gap, non-finite ET
    with pytest.raises(sidereon.PckError) as exc:
        sidereon.BinaryPck.from_bytes(b"short")
    assert exc.value.detail["kind"] == "truncated"

    with pytest.raises(sidereon.PckError) as exc:
        sidereon.BinaryPck.from_bytes(
            (BF_FIXTURES / "moon_mars_de440s_excerpt.bsp").read_bytes()
        )
    assert exc.value.detail["kind"] == "unsupported_daf_id"

    pck_440 = sidereon.BinaryPck.load(BF_FIXTURES / "moon_pa_de440_excerpt.bpc")
    with pytest.raises(sidereon.PckError) as exc:
        pck_440.orientation(99999, 301, et)
    assert exc.value.detail["kind"] == "unknown_frame"
    assert exc.value.detail["frame_id"] == 99999

    with pytest.raises(sidereon.PckError) as exc:
        pck_440.orientation(31008, 301, 0.0)
    assert exc.value.detail["kind"] == "coverage_gap"

    with pytest.raises(sidereon.PckError) as exc:
        pck_440.orientation(31008, 301, float("nan"))
    assert exc.value.detail["kind"] == "invalid_double_field"

    # ObserverSpeedExceedsLimit (c / 2 relativistic speed guard)
    de440_me = sidereon.moon_me_orientation_from_pck(
        pck_440, sidereon.MoonFrameSeries.DE440, et
    )
    me_obs = sidereon.BodySurfaceObserver.from_planetocentric(
        sidereon.MoonFrameSeries.DE440.me_frame,
        moon_ell,
        sidereon.PlanetocentricPosition.from_degrees(
            23.473_14, 0.674_16, moon_ell.a_km
        ),
    )
    with pytest.raises(sidereon.BodyObserveError) as exc:
        sidereon.observe_from_body_surface(
            me_obs,
            de440_me,
            sidereon.BodyTarget.direct_barycentric_states(
                [0.0, 0.0, 0.0],
                [200_000.0, 0.0, 0.0],
                [1.0e8, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ),
        )
    assert exc.value.detail["kind"] == "observer_speed_exceeds_limit"
    _assert_bits(
        exc.value.detail["speed_km_s"],
        g["surface"]["speed_limit_error"]["speed_km_s"],
    )
    _assert_bits(
        exc.value.detail["limit_km_s"],
        g["surface"]["speed_limit_error"]["limit_km_s"],
    )

    # SPK error propagation inside BodyObserveError
    spk = sidereon.load_spk(BF_FIXTURES / "moon_mars_de440s_excerpt.bsp")
    with pytest.raises(sidereon.BodyObserveError) as exc:
        sidereon.observe_from_body_surface(
            me_obs, de440_me, sidereon.BodyTarget.spk(spk, 999999)
        )
    assert exc.value.detail["kind"] == "spk"
    assert exc.value.detail["cause"]["kind"] == "UnknownBody"
