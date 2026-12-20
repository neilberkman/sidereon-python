use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{json, Value};
use sidereon_core::astro::body_frames::{
    body_fixed_to_planetocentric, body_fixed_to_planetographic, iau_orientation,
    iau_orientation_angles, iau_orientation_by_naif_id, moon_me_orientation_from_kernels,
    moon_me_orientation_from_pck, moon_me_to_pa_matrix, moon_me_to_pa_orientation,
    moon_me_to_pa_position, moon_me_to_pa_state, moon_pa_orientation_from_kernels,
    moon_pa_orientation_from_pck, moon_pa_to_me_matrix, moon_pa_to_me_orientation,
    moon_pa_to_me_position, moon_pa_to_me_state, observe_from_body_surface,
    planetocentric_surface_to_body_fixed, planetocentric_to_body_fixed,
    planetographic_to_body_fixed, sub_observer_point_on_body, surface_illumination_angles,
    BinaryPck, BinaryPckKernels, BodyEllipsoid, BodyFixedPositionKm, BodyFixedStateKm,
    BodyInertialPositionKm, BodyInertialStateKm, BodyObserveError, BodyObserveOptions,
    BodyOrientation, BodySurfaceObservation, BodySurfaceObserver, BodyTarget, IauBody,
    MoonFrameSeries, PckTransform, PlanetocentricPosition, PlanetographicPosition,
    PositiveLongitudeSense, SubPointMethod,
};
use sidereon_core::astro::spk::{Spk, SpkKernels};
use sidereon_core::astro::time::{j2000_seconds, GnssWeekTow, RtklibEpoch, TimeScale};
use sidereon_core::combinations::ionosphere_free;
use sidereon_core::constants::GPST_MINUS_BDT_S;
use sidereon_core::ephemeris::{
    BroadcastEphemeris, ClockPolynomial, EphemerisSource, ObservableEphemerisSource,
};
use sidereon_core::positioning::{
    solve_broadcast, solve_rtklib, solve_with_placement_pseudoranges, Corrections, Observation,
    PseudorangeCode, RtklibSppOptions, SolveInputs, SppPlacementOptions,
};
use sidereon_core::rinex::nav::{
    encode_nav_file, parse_nav_file, BeidouCnavFields, BeidouSatelliteType, BeidouSppSignal,
    ModernBroadcastRecord, ModernNavMessage, ModernNavParameters, NavEntry, NavEpoch, NavFile,
    NavHeader, NavMessagePreference, NavVersion, NavicL1Fields,
};
use sidereon_core::rinex::observations::PgmRunByDate;
use sidereon_core::GnssSatelliteId;

fn hex(value: f64) -> Value {
    Value::String(format!("{:#018x}", value.to_bits()))
}

fn hex_vec3(v: [f64; 3]) -> Value {
    Value::Array(v.into_iter().map(hex).collect())
}

fn hex_mat3(m: &[[f64; 3]; 3]) -> Value {
    Value::Array(
        m.iter()
            .map(|row| Value::Array(row.iter().copied().map(hex).collect()))
            .collect(),
    )
}

fn hex_mat6(m: &[[f64; 6]; 6]) -> Value {
    Value::Array(
        m.iter()
            .map(|row| Value::Array(row.iter().copied().map(hex).collect()))
            .collect(),
    )
}

fn orientation_json(orient: &BodyOrientation) -> Value {
    json!({
        "et_tdb_s": hex(orient.et_tdb_s),
        "rotation_icrf_to_fixed": hex_mat3(&orient.rotation_icrf_to_fixed),
        "rotation_rate_icrf_to_fixed": hex_mat3(&orient.rotation_rate_icrf_to_fixed),
        "state_transform_6x6": hex_mat6(&orient.state_transform_6x6()),
        "angular_velocity_icrf_rad_s": hex_vec3(orient.angular_velocity_icrf_rad_s()),
        "angular_velocity_fixed_rad_s": hex_vec3(orient.angular_velocity_fixed_rad_s()),
    })
}

fn pck_transform_json(tf: &PckTransform) -> Value {
    json!({
        "frame_id": tf.frame_id,
        "base_frame_id": tf.base_frame_id,
        "et_tdb_s": hex(tf.et_tdb_s),
        "rotation": hex_mat3(&tf.rotation),
        "rotation_rate": hex_mat3(&tf.rotation_rate),
        "state_transform_6x6": hex_mat6(&tf.state_transform_6x6()),
        "angular_velocity_base_rad_s": hex_vec3(tf.angular_velocity_base_rad_s()),
    })
}

fn observation_json(obs: &BodySurfaceObservation) -> Value {
    json!({
        "azimuth_deg": hex(obs.look_angle.azimuth_deg),
        "elevation_deg": hex(obs.look_angle.elevation_deg),
        "range_km": hex(obs.look_angle.range_km),
        "topocentric_enu_km": hex_vec3(obs.look_angle.topocentric_enu_km),
        "light_time_s": hex(obs.light_time_s),
        "astrometric_icrf_km": hex_vec3(obs.astrometric_icrf_km),
        "apparent_icrf_km": hex_vec3(obs.apparent_icrf_km),
        "apparent_body_fixed_km": hex_vec3(obs.apparent_body_fixed_km),
    })
}

fn body_frames_section(core: &Path) -> Value {
    let bf_dir = core.join("body_frames");
    let et = 755_000_000.5_f64;

    // 1. IAU WGCCRE 2015 angles, orientation, and vector/state transforms.
    let mars_angles = iau_orientation_angles(IauBody::Mars, et).unwrap();
    let mars_orient = iau_orientation(IauBody::Mars, et).unwrap();
    assert_eq!(mars_orient, iau_orientation_by_naif_id(499, et).unwrap());
    let mars_icrf_pos = BodyInertialPositionKm::new(499, [3500.0, -1200.0, 800.0]).unwrap();
    let mars_fixed_pos = mars_orient
        .icrf_to_body_fixed_position(mars_icrf_pos)
        .unwrap();
    let mars_icrf_pos_back = mars_orient
        .body_fixed_to_icrf_position(mars_fixed_pos)
        .unwrap();
    let mars_icrf_state =
        BodyInertialStateKm::new(499, [3500.0, -1200.0, 800.0], [1.2, 2.3, -0.7]).unwrap();
    let mars_fixed_state = mars_orient
        .icrf_to_body_fixed_state(mars_icrf_state)
        .unwrap();
    let mars_icrf_state_back = mars_orient
        .body_fixed_to_icrf_state(mars_fixed_state)
        .unwrap();
    let phobos_angles = iau_orientation_angles(IauBody::Phobos, -123_456_789.25).unwrap();

    // 2. NAIF binary PCK (types 2, 3, 20 and BinaryPckKernels).
    let moon_de421_pck = BinaryPck::load(bf_dir.join("moon_pa_de421_excerpt.bpc")).unwrap();
    let moon_de440_pck = BinaryPck::load(bf_dir.join("moon_pa_de440_excerpt.bpc")).unwrap();
    let earth_itrf93_pck = BinaryPck::load(bf_dir.join("earth_itrf93_excerpt.bpc")).unwrap();
    let type3_pck = BinaryPck::load(bf_dir.join("synthetic_type3.bpc")).unwrap();
    let type20_pck = BinaryPck::load(bf_dir.join("synthetic_type20.bpc")).unwrap();

    let moon_de440_raw = moon_de440_pck.raw_transform(31008, et).unwrap();
    let earth_raw = earth_itrf93_pck.raw_transform(3000, et).unwrap();
    let earth_from_j2000 = earth_itrf93_pck
        .transform_from_inertial_frame(3000, 1, et)
        .unwrap();
    let earth_orient = earth_itrf93_pck.orientation(3000, 399, et).unwrap();
    let type3_orient = type3_pck.orientation(31099, 301, 2000.0).unwrap();
    let type20_orient = type20_pck.orientation(31098, 301, 129_600.25).unwrap();

    let mut pck_pool = BinaryPckKernels::new();
    pck_pool.push(moon_de421_pck.clone());
    pck_pool.push(moon_de440_pck.clone());
    pck_pool.push(earth_itrf93_pck.clone());

    // 3. Lunar PA / ME frames (DE421 & DE440).
    let de421_pa =
        moon_pa_orientation_from_pck(&moon_de421_pck, MoonFrameSeries::De421, et).unwrap();
    let de421_me =
        moon_me_orientation_from_pck(&moon_de421_pck, MoonFrameSeries::De421, et).unwrap();
    let de440_pa = moon_pa_orientation_from_kernels(&pck_pool, MoonFrameSeries::De440, et).unwrap();
    let de440_me = moon_me_orientation_from_kernels(&pck_pool, MoonFrameSeries::De440, et).unwrap();
    assert_eq!(de440_me, moon_pa_to_me_orientation(&de440_pa).unwrap());
    let de440_pa_from_me = moon_me_to_pa_orientation(&de440_me).unwrap();

    let sample_pa_pos = BodyFixedPositionKm::new(
        MoonFrameSeries::De440.pa_frame(),
        [1500.25, -420.5, 760.125],
    )
    .unwrap();
    let sample_me_pos = moon_pa_to_me_position(sample_pa_pos).unwrap();
    let sample_pa_pos_back = moon_me_to_pa_position(sample_me_pos).unwrap();
    let sample_pa_state = BodyFixedStateKm::new(
        MoonFrameSeries::De440.pa_frame(),
        [1500.25, -420.5, 760.125],
        [-0.025, 0.045, 0.118],
    )
    .unwrap();
    let sample_me_state = moon_pa_to_me_state(sample_pa_state).unwrap();
    let sample_pa_state_back = moon_me_to_pa_state(sample_me_state).unwrap();

    // 4. Ellipsoids, planetocentric, planetographic, sub-observer, illumination.
    let phobos_ell = BodyEllipsoid::triaxial(13.0, 11.4, 9.1).unwrap();
    let mars_ell = BodyEllipsoid::from_iau_body(IauBody::Mars);
    let moon_ell = BodyEllipsoid::from_iau_body(IauBody::Moon);
    let wgs84_ell = BodyEllipsoid::from_flattening(6378.137, 1.0 / 298.257_223_563).unwrap();

    let phobos_query = [18.5, -14.2, 9.75];
    let (phobos_nearest, phobos_alt) = phobos_ell.nearest_point(phobos_query).unwrap();
    let phobos_normal = phobos_ell.surface_normal(phobos_nearest).unwrap();
    let phobos_edpnt = phobos_ell.surface_point_at_direction(phobos_query).unwrap();
    let phobos_intercept = phobos_ell
        .surface_intercept([30.0, 0.0, 0.0], [-1.0, 0.1, 0.05])
        .unwrap()
        .unwrap();

    let pc_in = PlanetocentricPosition::from_degrees(35.25, -18.5, 1739.4).unwrap();
    let pc_rect = planetocentric_to_body_fixed(MoonFrameSeries::De440.me_frame(), pc_in).unwrap();
    let pc_back = body_fixed_to_planetocentric(pc_rect).unwrap();
    let pc_surface =
        planetocentric_surface_to_body_fixed(IauBody::Phobos.frame(), phobos_ell, 0.75, -0.35)
            .unwrap();

    let mars_pgr_in =
        PlanetographicPosition::from_degrees(215.4, 18.65, 2.5, PositiveLongitudeSense::West)
            .unwrap();
    let mars_pgr_rect =
        planetographic_to_body_fixed(IauBody::Mars.frame(), mars_ell, mars_pgr_in).unwrap();
    let mars_pgr_back =
        body_fixed_to_planetographic(mars_pgr_rect, mars_ell, PositiveLongitudeSense::West)
            .unwrap();

    let phobos_pgr_in =
        PlanetographicPosition::from_degrees(125.0, 28.0, 1.25, PositiveLongitudeSense::West)
            .unwrap();
    let phobos_pgr_rect =
        planetographic_to_body_fixed(IauBody::Phobos.frame(), phobos_ell, phobos_pgr_in).unwrap();
    let phobos_pgr_back =
        body_fixed_to_planetographic(phobos_pgr_rect, phobos_ell, PositiveLongitudeSense::West)
            .unwrap();

    let sub_obs_pos =
        BodyFixedPositionKm::new(IauBody::Phobos.frame(), [45.0, -30.0, 22.0]).unwrap();
    let sub_near =
        sub_observer_point_on_body(phobos_ell, sub_obs_pos, SubPointMethod::NearPoint).unwrap();
    let sub_int =
        sub_observer_point_on_body(phobos_ell, sub_obs_pos, SubPointMethod::Intercept).unwrap();

    let illum_surface =
        planetocentric_surface_to_body_fixed(IauBody::Mars.frame(), mars_ell, 0.4, 0.3).unwrap();
    let illum_obs =
        BodyFixedPositionKm::new(IauBody::Mars.frame(), [9000.0, 4500.0, 3200.0]).unwrap();
    let illum_sun = BodyFixedPositionKm::new(IauBody::Mars.frame(), [1.5e8, 8.0e7, 5.0e7]).unwrap();
    let illum = surface_illumination_angles(mars_ell, illum_surface, illum_obs, illum_sun).unwrap();

    // 5. Surface observers and observe_from_body_surface across all target kinds & options.
    let spk = Spk::from_bytes(&std::fs::read(bf_dir.join("moon_mars_de440s_excerpt.bsp")).unwrap())
        .unwrap();
    let mut spk_pool = SpkKernels::new();
    spk_pool.push(spk.clone());

    // Lunar surface observer (Apollo 11 Tranquillity Base-like site in MOON_ME_DE440_ME421).
    let lunar_observer = BodySurfaceObserver::from_planetocentric(
        MoonFrameSeries::De440.me_frame(),
        moon_ell,
        PlanetocentricPosition::from_degrees(23.473_14, 0.674_16, moon_ell.a_km).unwrap(),
    )
    .unwrap();
    let enu_basis = lunar_observer.local_enu_basis().unwrap();
    let direct_target_fixed = BodyFixedPositionKm::new(
        MoonFrameSeries::De440.me_frame(),
        [374_008.654, -23_435.970, 10_141.334],
    )
    .unwrap();
    let direct_look = lunar_observer
        .look_angle_from_body_fixed(direct_target_fixed)
        .unwrap();

    let obs_spk_apparent = observe_from_body_surface(
        &lunar_observer,
        &de440_me,
        BodyTarget::Spk {
            kernel: &spk,
            naif_id: 399,
        },
        BodyObserveOptions::default(),
    )
    .unwrap();
    let obs_spk_geometric = observe_from_body_surface(
        &lunar_observer,
        &de440_me,
        BodyTarget::Spk {
            kernel: &spk,
            naif_id: 399,
        },
        BodyObserveOptions::geometric(),
    )
    .unwrap();
    let obs_spk_astrometric = observe_from_body_surface(
        &lunar_observer,
        &de440_me,
        BodyTarget::Spk {
            kernel: &spk,
            naif_id: 399,
        },
        BodyObserveOptions::astrometric(),
    )
    .unwrap();
    let obs_kernels = observe_from_body_surface(
        &lunar_observer,
        &de440_me,
        BodyTarget::SpkKernels {
            kernels: &spk_pool,
            naif_id: 399,
        },
        BodyObserveOptions::default(),
    )
    .unwrap();
    assert_eq!(obs_kernels, obs_spk_apparent);

    let target_bary_pos = [1.45e8, -3.2e7, 1.1e7];
    let target_bary_vel = [-5.0, 24.0, 9.5];
    let obs_bary_state = observe_from_body_surface(
        &lunar_observer,
        &de440_me,
        BodyTarget::BarycentricState {
            kernel: &spk,
            position_km: target_bary_pos,
            velocity_km_s: target_bary_vel,
        },
        BodyObserveOptions::default(),
    )
    .unwrap();

    let moon_ssb = spk.spk_state_in_frame(301, 0, et, 1).unwrap();
    let earth_ssb = spk.spk_state_in_frame(399, 0, et, 1).unwrap();
    let sun_ssb = spk.spk_state_in_frame(10, 0, et, 1).unwrap();
    let obs_direct = observe_from_body_surface(
        &lunar_observer,
        &de440_me,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: moon_ssb.position_km,
            observer_body_velocity_km_s: moon_ssb.velocity_km_s,
            target_position_km: earth_ssb.position_km,
            target_velocity_km_s: earth_ssb.velocity_km_s,
            sun_position_km: Some(sun_ssb.position_km),
        },
        BodyObserveOptions::default(),
    )
    .unwrap();
    let obs_direct_no_sun = observe_from_body_surface(
        &lunar_observer,
        &de440_me,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: moon_ssb.position_km,
            observer_body_velocity_km_s: moon_ssb.velocity_km_s,
            target_position_km: earth_ssb.position_km,
            target_velocity_km_s: earth_ssb.velocity_km_s,
            sun_position_km: None,
        },
        BodyObserveOptions::default(),
    )
    .unwrap();

    // ObserverSpeedExceedsLimit check.
    let speed_err = observe_from_body_surface(
        &lunar_observer,
        &de440_me,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [0.0, 0.0, 0.0],
            observer_body_velocity_km_s: [200_000.0, 0.0, 0.0],
            target_position_km: [1.0e8, 0.0, 0.0],
            target_velocity_km_s: [0.0, 0.0, 0.0],
            sun_position_km: None,
        },
        BodyObserveOptions::default(),
    )
    .unwrap_err();
    let (speed_km_s, limit_km_s) = match speed_err {
        BodyObserveError::ObserverSpeedExceedsLimit {
            speed_km_s,
            limit_km_s,
        } => (speed_km_s, limit_km_s),
        other => panic!("expected ObserverSpeedExceedsLimit, got {other:?}"),
    };

    json!({
        "et": hex(et),
        "iau": {
            "mars_angles": {
                "pole_ra_rad": hex(mars_angles.pole_ra_rad),
                "pole_dec_rad": hex(mars_angles.pole_dec_rad),
                "prime_meridian_rad": hex(mars_angles.prime_meridian_rad),
                "pole_ra_rate_rad_s": hex(mars_angles.pole_ra_rate_rad_s),
                "pole_dec_rate_rad_s": hex(mars_angles.pole_dec_rate_rad_s),
                "prime_meridian_rate_rad_s": hex(mars_angles.prime_meridian_rate_rad_s),
                "pole_ra_0_2pi_rad": hex(mars_angles.pole_ra_0_2pi_rad()),
                "prime_meridian_0_2pi_rad": hex(mars_angles.prime_meridian_0_2pi_rad()),
            },
            "phobos_angles": {
                "pole_ra_rad": hex(phobos_angles.pole_ra_rad),
                "pole_dec_rad": hex(phobos_angles.pole_dec_rad),
                "prime_meridian_rad": hex(phobos_angles.prime_meridian_rad),
                "pole_ra_rate_rad_s": hex(phobos_angles.pole_ra_rate_rad_s),
                "pole_dec_rate_rad_s": hex(phobos_angles.pole_dec_rate_rad_s),
                "prime_meridian_rate_rad_s": hex(phobos_angles.prime_meridian_rate_rad_s),
            },
            "mars_orientation": orientation_json(&mars_orient),
            "mars_fixed_pos": hex_vec3(mars_fixed_pos.position_km),
            "mars_icrf_pos_back": hex_vec3(mars_icrf_pos_back.position_km),
            "mars_fixed_state_pos": hex_vec3(mars_fixed_state.position_km),
            "mars_fixed_state_vel": hex_vec3(mars_fixed_state.velocity_km_s),
            "mars_icrf_state_back_pos": hex_vec3(mars_icrf_state_back.position_km),
            "mars_icrf_state_back_vel": hex_vec3(mars_icrf_state_back.velocity_km_s),
        },
        "pck": {
            "moon_de440_raw": pck_transform_json(&moon_de440_raw),
            "earth_raw": pck_transform_json(&earth_raw),
            "earth_from_j2000": pck_transform_json(&earth_from_j2000),
            "earth_orientation": orientation_json(&earth_orient),
            "type3_orientation": orientation_json(&type3_orient),
            "type20_orientation": orientation_json(&type20_orient),
        },
        "moon": {
            "de421_pa_to_me": hex_mat3(&moon_pa_to_me_matrix(MoonFrameSeries::De421)),
            "de421_me_to_pa": hex_mat3(&moon_me_to_pa_matrix(MoonFrameSeries::De421)),
            "de440_pa_to_me": hex_mat3(&moon_pa_to_me_matrix(MoonFrameSeries::De440)),
            "de440_me_to_pa": hex_mat3(&moon_me_to_pa_matrix(MoonFrameSeries::De440)),
            "de421_pa_orient": orientation_json(&de421_pa),
            "de421_me_orient": orientation_json(&de421_me),
            "de440_pa_orient": orientation_json(&de440_pa),
            "de440_me_orient": orientation_json(&de440_me),
            "de440_pa_from_me_orient": orientation_json(&de440_pa_from_me),
            "sample_me_pos": hex_vec3(sample_me_pos.position_km),
            "sample_pa_pos_back": hex_vec3(sample_pa_pos_back.position_km),
            "sample_me_state_pos": hex_vec3(sample_me_state.position_km),
            "sample_me_state_vel": hex_vec3(sample_me_state.velocity_km_s),
            "sample_pa_state_back_pos": hex_vec3(sample_pa_state_back.position_km),
            "sample_pa_state_back_vel": hex_vec3(sample_pa_state_back.velocity_km_s),
        },
        "surface": {
            "wgs84_c_km": hex(wgs84_ell.c_km),
            "phobos_flattening": hex(phobos_ell.flattening()),
            "phobos_nearest": hex_vec3(phobos_nearest),
            "phobos_alt": hex(phobos_alt),
            "phobos_normal": hex_vec3(phobos_normal),
            "phobos_edpnt": hex_vec3(phobos_edpnt),
            "phobos_intercept": hex_vec3(phobos_intercept),
            "pc_rect": hex_vec3(pc_rect.position_km),
            "pc_back": {
                "longitude_east_rad": hex(pc_back.longitude_east_rad),
                "latitude_rad": hex(pc_back.latitude_rad),
                "radius_km": hex(pc_back.radius_km),
            },
            "pc_surface": hex_vec3(pc_surface.position_km),
            "mars_pgr_rect": hex_vec3(mars_pgr_rect.position_km),
            "mars_pgr_back": {
                "longitude_rad": hex(mars_pgr_back.longitude_rad),
                "latitude_rad": hex(mars_pgr_back.latitude_rad),
                "altitude_km": hex(mars_pgr_back.altitude_km),
            },
            "phobos_pgr_rect": hex_vec3(phobos_pgr_rect.position_km),
            "phobos_pgr_back": {
                "longitude_rad": hex(phobos_pgr_back.longitude_rad),
                "latitude_rad": hex(phobos_pgr_back.latitude_rad),
                "altitude_km": hex(phobos_pgr_back.altitude_km),
            },
            "sub_near": {
                "surface_point": hex_vec3(sub_near.surface_point.position_km),
                "altitude_km": hex(sub_near.altitude_km),
                "observer_to_surface_km": hex_vec3(sub_near.observer_to_surface_km),
            },
            "sub_int": {
                "surface_point": hex_vec3(sub_int.surface_point.position_km),
                "altitude_km": hex(sub_int.altitude_km),
                "observer_to_surface_km": hex_vec3(sub_int.observer_to_surface_km),
            },
            "illumination": {
                "phase_rad": hex(illum.phase_rad),
                "incidence_rad": hex(illum.incidence_rad),
                "emission_rad": hex(illum.emission_rad),
            },
            "enu_basis": {
                "east": hex_vec3(enu_basis.east),
                "north": hex_vec3(enu_basis.north),
                "up": hex_vec3(enu_basis.up),
            },
            "direct_look": {
                "azimuth_deg": hex(direct_look.azimuth_deg),
                "elevation_deg": hex(direct_look.elevation_deg),
                "range_km": hex(direct_look.range_km),
                "topocentric_enu_km": hex_vec3(direct_look.topocentric_enu_km),
            },
            "obs_spk_apparent": observation_json(&obs_spk_apparent),
            "obs_spk_geometric": observation_json(&obs_spk_geometric),
            "obs_spk_astrometric": observation_json(&obs_spk_astrometric),
            "obs_bary_state": observation_json(&obs_bary_state),
            "obs_direct": observation_json(&obs_direct),
            "obs_direct_no_sun": observation_json(&obs_direct_no_sun),
            "speed_limit_error": {
                "speed_km_s": hex(speed_km_s),
                "limit_km_s": hex(limit_km_s),
            },
        }
    })
}

fn eval_modern_json(rec: &ModernBroadcastRecord, offset: f64) -> Value {
    let (state, vel) = rec.evaluate(offset, offset).unwrap();
    json!({
        "offset_s": offset,
        "position_m": hex_vec3([state.orbit.x_m, state.orbit.y_m, state.orbit.z_m]),
        "velocity_m_s": hex_vec3(vel),
        "clock_s": hex(state.clock.dt_clock_total_s),
        "clock_poly_s": hex(state.clock.dt_clock_poly_s),
        "relativistic_clock_s": hex(state.clock.dt_rel_s),
        "group_delay_s": hex(state.clock.tgd_s),
        "kepler_iterations": state.orbit.kepler_iterations,
    })
}

fn rinex_nav_modern_section(core: &Path) -> Value {
    let dir = core.join("rinex_nav_modern");
    let beidou_text = std::fs::read_to_string(dir.join("beidou.rnx")).unwrap();
    let navic_text = std::fs::read_to_string(dir.join("navic.rnx")).unwrap();
    let station_nav = std::fs::read_to_string(dir.join("station.rnx")).unwrap();
    let station_tsv = std::fs::read_to_string(dir.join("station.tsv")).unwrap();

    let bds_file = parse_nav_file(&beidou_text).unwrap();
    let navic_file = parse_nav_file(&navic_text).unwrap();
    let bds_records: Vec<ModernBroadcastRecord> = bds_file
        .modern_ephemerides()
        .collect::<Result<_, _>>()
        .unwrap();
    let navic_records: Vec<ModernBroadcastRecord> = navic_file
        .modern_ephemerides()
        .collect::<Result<_, _>>()
        .unwrap();

    // 1. Evaluate all parsed records and their group delays.
    let parsed_beidou: Vec<Value> = bds_records
        .iter()
        .map(|rec| {
            let evals: Vec<Value> = [-600.0, 0.0, 600.0]
                .into_iter()
                .map(|off| eval_modern_json(rec, off))
                .collect();
            let mut delays = serde_json::Map::new();
            for (name, sig) in [
                ("b3i", BeidouSppSignal::B3i),
                ("b1c_pilot", BeidouSppSignal::B1cPilot),
                ("b1c_data", BeidouSppSignal::B1cData),
                ("b2a_pilot", BeidouSppSignal::B2aPilot),
                ("b2a_data", BeidouSppSignal::B2aData),
                ("b2b_i", BeidouSppSignal::B2bI),
            ] {
                if let Ok(d) = rec.beidou_code_delay_s(sig) {
                    delays.insert(name.to_string(), hex(d));
                }
            }
            let if_pilot = rec
                .beidou_ionosphere_free_delay_s(
                    BeidouSppSignal::B1cPilot,
                    BeidouSppSignal::B2aPilot,
                )
                .ok()
                .map(hex);
            let if_data_pilot = rec
                .beidou_ionosphere_free_delay_s(BeidouSppSignal::B1cData, BeidouSppSignal::B2aPilot)
                .ok()
                .map(hex);
            json!({
                "satellite": rec.satellite_id.to_string(),
                "message": rec.message.rinex_token(),
                "issue": rec.issue(),
                "is_usable": rec.is_usable(),
                "delta_a_m": rec.delta_a_m().map(hex),
                "evals": evals,
                "code_delays_s": delays,
                "if_b1cp_b2ap_s": if_pilot,
                "if_b1cd_b2ap_s": if_data_pilot,
            })
        })
        .collect();

    let navic_rec = &navic_records[0];
    let navic_evals: Vec<Value> = [-600.0, 0.0, 600.0]
        .into_iter()
        .map(|off| eval_modern_json(navic_rec, off))
        .collect();
    let parsed_navic = json!({
        "satellite": navic_rec.satellite_id.to_string(),
        "message": navic_rec.message.rinex_token(),
        "issue": navic_rec.issue(),
        "is_usable": navic_rec.is_usable(),
        "evals": navic_evals,
        "l1_pilot_s": hex(navic_rec.navic_l1_code_delay_s(false).unwrap()),
        "l1_data_s": hex(navic_rec.navic_l1_code_delay_s(true).unwrap()),
        "l5_s": hex(navic_rec.navic_l5_code_delay_s().unwrap()),
    });

    // 2. Programmatically constructed records with every field populated, written & re-parsed.
    let mut cnav1_fields = BeidouCnavFields::new();
    cnav1_fields.satellite_type = Some(BeidouSatelliteType::Meo);
    cnav1_fields.top_sow = Some(172_800.0);
    cnav1_fields.sisai = [Some(2), Some(-3), Some(1), Some(4)];
    cnav1_fields.isc_b1cd_s = Some(-1.25e-9);
    cnav1_fields.tgd_b1cp_s = Some(8.5e-9);
    cnav1_fields.tgd_b2ap_s = Some(2.25e-9);
    cnav1_fields.sismai = Some(3);
    cnav1_fields.integrity = Some(1);
    cnav1_fields.iodc = Some(17);
    cnav1_fields.iode = Some(9);

    let custom_cnav1_toc = GnssWeekTow::new(TimeScale::Bdt, 1044, 0.0).unwrap();
    let custom_cnav1_toe = GnssWeekTow::new(TimeScale::Bdt, 1044, 0.0).unwrap();
    let mut custom_cnav1 = ModernBroadcastRecord::new(
        "C19".parse().unwrap(),
        ModernNavMessage::BeidouCnav1,
        NavEpoch {
            year: 2026,
            month: 1,
            day: 4,
            hour: 0,
            minute: 0,
            second: 0.0,
        },
        custom_cnav1_toc,
        custom_cnav1_toe,
        bds_records[0].elements,
        ClockPolynomial {
            af0: -9.5e-4,
            af1: -3.5e-12,
            af2: 1.0e-18,
            toc_sow: 0.0,
        },
        ModernNavParameters::Beidou(cnav1_fields),
    )
    .unwrap();
    custom_cnav1.adot_m_s = Some(-1.25e-2);
    custom_cnav1.delta_n_dot_rad_s2 = Some(1.15e-13);
    custom_cnav1.health = Some(0);
    custom_cnav1.stated_transmission_time_sow = Some(1800.0);

    let mut custom_navic_fields = NavicL1Fields::new();
    custom_navic_fields.iodec = Some(12);
    custom_navic_fields.urai = Some(4);
    custom_navic_fields.rsf = Some(0);
    custom_navic_fields.tgd_l1p_l5_s = Some(-3.5e-9);
    custom_navic_fields.isc_s_l1p_s = Some(1.5e-9);
    custom_navic_fields.isc_l1d_l1p_s = Some(2.75e-9);
    let mut custom_navic = ModernBroadcastRecord::new(
        "I10".parse().unwrap(),
        ModernNavMessage::NavicL1,
        navic_rec.clock_epoch,
        navic_rec.toc,
        navic_rec.toe,
        navic_rec.elements,
        navic_rec.clock,
        ModernNavParameters::Navic(custom_navic_fields),
    )
    .unwrap();
    custom_navic.adot_m_s = Some(9.765625e-4);
    custom_navic.delta_n_dot_rad_s2 = Some(1.0e-14);
    custom_navic.health = Some(0);
    custom_navic.stated_transmission_time_sow = Some(300.0);

    let mut header = NavHeader::new(NavVersion::new(4, 2));
    header.program = Some(PgmRunByDate {
        program: "sidereon".to_string(),
        run_by: String::new(),
        date: String::new(),
    });
    let mut custom_file = NavFile::new(header);
    custom_file
        .entries
        .push(NavEntry::from_modern_ephemeris(&custom_cnav1).unwrap());
    custom_file
        .entries
        .push(NavEntry::from_modern_ephemeris(&custom_navic).unwrap());
    let custom_encoded = encode_nav_file(&custom_file).unwrap();

    // 3. Store message preference & issue selection on beidou.rnx.
    let mut store = BroadcastEphemeris::from_nav(&beidou_text).unwrap();
    let c19: GnssSatelliteId = "C19".parse().unwrap();
    let epoch = j2000_seconds(2026, 1, 4, 0, 0, 0.0) + GPST_MINUS_BDT_S + 300.0;

    store.set_message_preference(NavMessagePreference::PreferLegacy);
    let (legacy_pos, legacy_clk) = store.position_clock_at_j2000_s(c19, epoch).unwrap();
    let legacy_vel = store.velocity_at_j2000_s(c19, epoch).unwrap().unwrap();
    let legacy_tgd = store.single_frequency_group_delay_s(c19, epoch);
    let d1_delays = store.select_record_at(c19, epoch).unwrap().group_delays;

    store.set_message_preference(NavMessagePreference::PreferModern);
    store
        .set_beidou_spp_signals(BeidouSppSignal::B1cPilot, BeidouSppSignal::B3i)
        .unwrap();
    let (modern_pos, modern_clk) = store.position_clock_at_j2000_s(c19, epoch).unwrap();
    let modern_vel = store.velocity_at_j2000_s(c19, epoch).unwrap().unwrap();
    let modern_tgd = store.single_frequency_group_delay_s(c19, epoch);

    // 4. Station positioning (NICO00CYP) across single-frequency & IF & RTKLIB & placement.
    let mut station_store = BroadcastEphemeris::from_nav(&station_nav).unwrap();
    let mut lines = station_tsv.lines();
    lines.next();
    let nominal: Vec<f64> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    let raw: Vec<(GnssSatelliteId, f64, f64)> = lines
        .map(|line| {
            let cols: Vec<_> = line.split_whitespace().collect();
            (
                cols[0].parse().unwrap(),
                cols[1].parse().unwrap(),
                cols[2].parse().unwrap(),
            )
        })
        .collect();
    let t_rx_j2000_s = j2000_seconds(2026, 1, 4, 0, 0, 0.0);
    let rx_epoch = RtklibEpoch::from_civil(2026, 1, 4, 0, 0, 0.0).unwrap();
    let base_inputs = SolveInputs {
        t_rx_j2000_s,
        day_of_year: 4.0,
        initial_guess: [nominal[0] + 30.0, nominal[1] + 30.0, nominal[2] + 30.0, 0.0],
        corrections: Corrections {
            ionosphere: false,
            troposphere: true,
        },
        ..SolveInputs::default()
    };

    let solve_mode = |store: &mut BroadcastEphemeris,
                      first: BeidouSppSignal,
                      second: BeidouSppSignal,
                      code: PseudorangeCode| {
        store.set_beidou_spp_signals(first, second).unwrap();
        let mut inputs = base_inputs.clone();
        inputs.pseudorange_code = code;
        inputs.observations = raw
            .iter()
            .map(|&(satellite_id, p1, p2)| {
                let pseudorange_m = match code {
                    PseudorangeCode::SingleFrequency if first == BeidouSppSignal::B2aPilot => p2,
                    PseudorangeCode::SingleFrequency => p1,
                    PseudorangeCode::IonosphereFree => {
                        ionosphere_free(p1, p2, first.frequency_hz(), second.frequency_hz())
                            .unwrap()
                    }
                };
                Observation {
                    satellite_id,
                    pseudorange_m,
                }
            })
            .collect();
        let sol = solve_broadcast(store, &inputs, false).unwrap();
        json!({
            "position": hex_vec3(sol.position.as_array()),
            "rx_clock_s": hex(sol.rx_clock_s),
            "residuals_m": sol.residuals_m.iter().copied().map(hex).collect::<Vec<_>>(),
        })
    };

    let spp_b1cp = solve_mode(
        &mut station_store,
        BeidouSppSignal::B1cPilot,
        BeidouSppSignal::B3i,
        PseudorangeCode::SingleFrequency,
    );
    let spp_b2ap = solve_mode(
        &mut station_store,
        BeidouSppSignal::B2aPilot,
        BeidouSppSignal::B3i,
        PseudorangeCode::SingleFrequency,
    );
    let spp_if = solve_mode(
        &mut station_store,
        BeidouSppSignal::B1cPilot,
        BeidouSppSignal::B2aPilot,
        PseudorangeCode::IonosphereFree,
    );

    // RTKLIB SPP on B1cPilot and B2aPilot.
    station_store
        .set_beidou_spp_signals(BeidouSppSignal::B1cPilot, BeidouSppSignal::B3i)
        .unwrap();
    let mut rtklib_inputs = base_inputs.clone();
    rtklib_inputs.observations = raw
        .iter()
        .map(|&(satellite_id, p1, _)| Observation {
            satellite_id,
            pseudorange_m: p1,
        })
        .collect();
    let rtklib_b1cp = solve_rtklib(
        &station_store,
        &rtklib_inputs,
        rx_epoch,
        RtklibSppOptions::default(),
    )
    .unwrap();

    // Placement pseudoranges with beidou_ionosphere_free_code_at.
    station_store
        .set_beidou_spp_signals(BeidouSppSignal::B1cPilot, BeidouSppSignal::B2aPilot)
        .unwrap();
    let mut placed_inputs = base_inputs.clone();
    placed_inputs.pseudorange_code = PseudorangeCode::IonosphereFree;
    placed_inputs.observations = raw
        .iter()
        .map(|&(satellite_id, p1, p2)| Observation {
            satellite_id,
            pseudorange_m: station_store
                .beidou_ionosphere_free_code_at(satellite_id, rx_epoch, p1, p2)
                .unwrap(),
        })
        .collect();
    let placement_map: BTreeMap<GnssSatelliteId, f64> =
        raw.iter().map(|&(sat, p1, _)| (sat, p1)).collect();
    let mut place_opts = SppPlacementOptions::new(&placement_map);
    place_opts.beidou_if_bias_corrected = true;
    let spp_placed =
        solve_with_placement_pseudoranges(&station_store, &placed_inputs, place_opts, false)
            .unwrap();

    json!({
        "parsed_beidou": parsed_beidou,
        "parsed_navic": parsed_navic,
        "custom_cnav1_rinex": custom_cnav1.to_rinex().unwrap(),
        "custom_navic_rinex": custom_navic.to_rinex().unwrap(),
        "custom_encoded": custom_encoded,
        "custom_cnav1_eval_300": eval_modern_json(&custom_cnav1, 300.0),
        "custom_cnav1_b1cd_delay_s": hex(custom_cnav1.beidou_code_delay_s(BeidouSppSignal::B1cData).unwrap()),
        "custom_navic_eval_300": eval_modern_json(&custom_navic, 300.0),
        "custom_navic_l1_pilot_s": hex(custom_navic.navic_l1_code_delay_s(false).unwrap()),
        "custom_navic_l1_data_s": hex(custom_navic.navic_l1_code_delay_s(true).unwrap()),
        "custom_navic_l5_s": hex(custom_navic.navic_l5_code_delay_s().unwrap()),
        "store_preference": {
            "epoch": hex(epoch),
            "legacy_pos": hex_vec3(legacy_pos),
            "legacy_clk": hex(legacy_clk),
            "legacy_vel": hex_vec3(legacy_vel),
            "legacy_tgd": legacy_tgd.map(hex),
            "d1_try_b1i_m": hex(d1_delays.try_beidou_code_delay_m(BeidouSppSignal::B1i).unwrap()),
            "d1_try_b2i_m": hex(d1_delays.try_beidou_code_delay_m(BeidouSppSignal::B2i).unwrap()),
            "d1_try_b3i_m": hex(d1_delays.try_beidou_code_delay_m(BeidouSppSignal::B3i).unwrap()),
            "modern_pos": hex_vec3(modern_pos),
            "modern_clk": hex(modern_clk),
            "modern_vel": hex_vec3(modern_vel),
            "modern_tgd": modern_tgd.map(hex),
        },
        "station": {
            "t_rx_j2000_s": hex(t_rx_j2000_s),
            "spp_b1cp": spp_b1cp,
            "spp_b2ap": spp_b2ap,
            "spp_if": spp_if,
            "rtklib_b1cp": {
                "position_m": hex_vec3(rtklib_b1cp.position_m),
                "gps_clock_s": hex(rtklib_b1cp.gps_clock_s),
                "inter_system_clock_s": rtklib_b1cp
                    .inter_system_clock_s
                    .into_iter()
                    .map(hex)
                    .collect::<Vec<_>>(),
            },
            "spp_placed_if_bias_corrected": {
                "position": hex_vec3(spp_placed.position.as_array()),
                "rx_clock_s": hex(spp_placed.rx_clock_s),
            },
        },
    })
}

pub(crate) fn section(core: &Path, _fixtures: &Path) -> Value {
    json!({
        "body_frames": body_frames_section(core),
        "rinex_nav_modern": rinex_nav_modern_section(core),
    })
}
