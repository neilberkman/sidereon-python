use std::path::Path;

use serde_json::{json, Value};
use sidereon::astro::attitude::gnss::{GnssAttitudeLaw, GnssBlock, OrbitAttitudeTrajectory};
use sidereon::astro::frames::{
    EarthOrientationProvider, Iers2010EarthOrientationProvider, Iers2010EopSample,
    TdbEarthOrientationProvider,
};
use sidereon::astro::omm::parse_json_array;
use sidereon::astro::propagator::analytic::{
    CircularElements, EcksteinHechlerPropagator, ZonalHarmonics,
};
use sidereon::astro::time::model::{GnssWeekTow, TimeScale};
use sidereon::astro::time::ValidityMode;
use sidereon::broadcast_fit::{
    broadcast_record_fit_accuracy, fit_broadcast_ephemeris, quantize_broadcast_record,
    BroadcastFitAccuracy, BroadcastFitMessage, BroadcastFitOptions, GPS_CNAV_A_REF_M,
    GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S,
};
use sidereon::constellation::{
    dated_records, from_celestrak_omm, from_sat_metadata_at, merge_sat_metadata_at,
};
use sidereon::eclipse_season::{
    constellation_seasons_parallel, constellation_seasons_serial, eclipse_seasons,
    gnss_turn_seasons, yaw_rate_beta_limit_rad, SeasonOptions,
};
use sidereon::ephemeris::{
    BroadcastEphemeris, EphemerisSource, MmapPreciseEphemerisInterpolant,
    PreciseEphemerisInterpolant, PreciseEphemerisStateSample,
};
use sidereon::frame::{
    geocentric_east, geocentric_neu_basis, geocentric_up, geodetic_to_itrf, itrf_to_geodetic,
    ItrfPositionM, Wgs84Geodetic,
};
use sidereon::has::{
    dcm_multiplier, has_mt1_reference_j2000_s, has_validity_interval_s, HasClockBlock,
    HasClockCorrection, HasClockSystem, HasCodeBias, HasCodeBiasBlock, HasGnssMask, HasMaskBlock,
    HasMt1Header, HasMt1Message, HasOrbitBlock, HasOrbitCorrection, HasPhaseBias,
    HasPhaseBiasBlock, HasPhaseBiasConversion,
};
use sidereon::integrity::{
    erfc_inv, error_ellipse_2x2_unit, metric_cross, metric_sigma, normal_q, normal_q_inv,
};
use sidereon::orbit_determination::{
    fit_precise_ephemeris_sample_orbit_with_validity, fit_precise_ephemeris_state_sample_orbit,
    fit_sp3_ecef_precise_orbit_with_validity, fit_sp3_precise_orbit_with_initial_state,
    fit_sp3_precise_orbits, fit_sp3_precise_orbits_with_validity, OrbitFitOptions,
    OrientedPreciseEphemerisStateSample,
};
use sidereon::prediction_quality::{
    assess_prediction, prediction_continuity, LineOfSightErrorStats, PredictionQualityOptions,
    PredictionSpan, ReceiverGrid,
};
use sidereon::sat_metadata::{MetadataEpoch, SatelliteMetadata, Svn};
use sidereon::satellite_events::{
    broadcast_events, clock_series_jumps, post_event_broadcast_seed, sp3_clock_events,
    sp3_orbit_events, BroadcastEventOptions, ClockJumpOptions, ClockSample, EventEvidence,
    EventSize, FitTarget, GapFitOptions, PostEventSeed, SatelliteEvent, SatelliteEventKind,
    SatelliteTimeline, Sp3OrbitEventOptions, UntestedReason,
};
use sidereon::sbas::{SbasCorrectedEphemeris, SbasCorrectionStore};
use sidereon::ssr::{
    MissingCorrectionAction, SsrCorrectedEphemeris, SsrCorrectionStore, SsrFallbackPolicy,
};
use sidereon::staleness::{select_sp3, StalenessPolicy};
use sidereon::tolerances;
use sidereon::{GnssSatelliteId, GnssSystem};

use crate::{hex, hexes, load_sp3};

fn sat(token: &str) -> GnssSatelliteId {
    token.parse().expect("valid satellite token")
}

fn opt_clock_json(
    result: Option<sidereon_core::astro::time::Validated<([f64; 3], Option<f64>)>>,
) -> Value {
    match result {
        None => Value::Null,
        Some(v) => json!({
            "position_ecef_m": hexes(&v.value.0),
            "clock_s": v.value.1.map(hex),
        }),
    }
}

fn optional_clock_section(core: &Path) -> Value {
    let sp3 = load_sp3(core, "IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3");
    let interp = PreciseEphemerisInterpolant::from_sp3(&sp3);
    let artifact_bytes = sp3
        .precise_interpolant_store_bytes()
        .expect("artifact bytes");
    let mmap = MmapPreciseEphemerisInterpolant::from_vec(artifact_bytes).expect("mmap");
    let epoch = sp3.epochs_j2000_seconds()[5] + 300.0;
    let sp3_slice = [sp3.clone()];
    let selection = select_sp3(
        &sp3_slice,
        sp3.epochs_j2000_seconds()[0],
        StalenessPolicy::default(),
    )
    .expect("select_sp3");

    let nav_text = std::fs::read_to_string(core.join("nav/ESBC00DNK_R_20201770000_01D_MN.rnx"))
        .expect("read nav");
    let nav = BroadcastEphemeris::from_nav(&nav_text).expect("parse nav");
    let nav_epoch = 646_315_200.0 + 7200.0;
    let sbas_store = SbasCorrectionStore::new();
    let sbas = SbasCorrectedEphemeris::new(&nav, &sbas_store, sat("S35"));
    let ssr_store = SsrCorrectionStore::new();
    let ssr = SsrCorrectedEphemeris::new(&nav, &ssr_store).with_fallback(SsrFallbackPolicy {
        on_missing_correction: MissingCorrectionAction::FallBackToBroadcast,
        ..SsrFallbackPolicy::default()
    });
    let broadcast_g01 = nav
        .try_position_optional_clock_selected_at_j2000_s(sat("G01"), nav_epoch, nav_epoch)
        .expect("nav g01");
    assert!(
        broadcast_g01.is_some(),
        "expected nav G01 sample at nav_epoch"
    );
    let sbas_g01 = sbas
        .try_position_optional_clock_selected_at_j2000_s(sat("G01"), nav_epoch, nav_epoch)
        .expect("sbas g01");
    assert!(sbas_g01.is_some(), "expected sbas G01 sample at nav_epoch");
    let ssr_g01 = ssr
        .try_position_optional_clock_selected_at_j2000_s(sat("G01"), nav_epoch, nav_epoch)
        .expect("ssr g01");
    assert!(ssr_g01.is_some(), "expected ssr G01 sample at nav_epoch");

    json!({
        "sp3_epoch_j2000_s": hex(epoch),
        "sp3_g01": opt_clock_json(sp3.try_position_optional_clock_selected_at_j2000_s(sat("G01"), epoch, epoch).expect("sp3 g01")),
        "sp3_g21_no_clock": opt_clock_json(sp3.try_position_optional_clock_selected_at_j2000_s(sat("G21"), epoch, epoch).expect("sp3 g21")),
        "interpolant_g21_no_clock": opt_clock_json(interp.try_position_optional_clock_selected_at_j2000_s(sat("G21"), epoch, epoch).expect("interp g21")),
        "mmap_g21_no_clock": opt_clock_json(mmap.try_position_optional_clock_selected_at_j2000_s(sat("G21"), epoch, epoch).expect("mmap g21")),
        "selection_g21_no_clock": opt_clock_json(selection.try_position_optional_clock_selected_at_j2000_s(sat("G21"), epoch, epoch).expect("selection g21")),
        "nav_epoch_j2000_s": hex(nav_epoch),
        "broadcast_g01": opt_clock_json(broadcast_g01),
        "sbas_g01": opt_clock_json(sbas_g01),
        "ssr_g01": opt_clock_json(ssr_g01),
    })
}

fn tolerances_section() -> Value {
    json!({
        "PIVOT_EPSILON": hex(tolerances::PIVOT_EPSILON),
        "FREQUENCY_MATCH_EPS_HZ": hex(tolerances::FREQUENCY_MATCH_EPS_HZ),
        "FREQUENCY_DENOMINATOR_EPS_HZ": hex(tolerances::FREQUENCY_DENOMINATOR_EPS_HZ),
        "WHOLE_SECOND_EPS_S": hex(tolerances::WHOLE_SECOND_EPS_S),
        "ECCENTRICITY_ZERO_EPS": hex(tolerances::ECCENTRICITY_ZERO_EPS),
        "VECTOR_NORM_ZERO_EPS": hex(tolerances::VECTOR_NORM_ZERO_EPS),
        "YAW_SINGULARITY_EPS_RAD": hex(tolerances::YAW_SINGULARITY_EPS_RAD),
        "GLONASS_TIME_EPS_S": hex(tolerances::GLONASS_TIME_EPS_S),
        "DOPPLER_GRID_EDGE_EPS_HZ": hex(tolerances::DOPPLER_GRID_EDGE_EPS_HZ),
        "SBAS_IGP_COORD_EPS_DEG": hex(tolerances::SBAS_IGP_COORD_EPS_DEG),
        "PPP_FREQUENCY_REL_EPS": hex(tolerances::PPP_FREQUENCY_REL_EPS),
        "PPP_FREQUENCY_ABS_EPS_HZ": hex(tolerances::PPP_FREQUENCY_ABS_EPS_HZ),
        "LAMBDA_REDUCTION_EPS": hex(tolerances::LAMBDA_REDUCTION_EPS),
        "REDUCED_ORBIT_SOLVER_TOL": hex(tolerances::REDUCED_ORBIT_SOLVER_TOL),
        "REDUCED_ORBIT_KEPLER_STEP_EPS_RAD": hex(tolerances::REDUCED_ORBIT_KEPLER_STEP_EPS_RAD),
    })
}

fn frame_section() -> Value {
    let pos = [4_075_539.8, 931_735.1, 4_801_629.3];
    let up = geocentric_up(pos);
    let east = geocentric_east(up);
    let (n, e, u) = geocentric_neu_basis(pos);
    let geo = Wgs84Geodetic::new(0.85, 0.22, 123.45).expect("wgs84");
    let itrf = geodetic_to_itrf(geo).expect("geodetic_to_itrf");
    let back = itrf_to_geodetic(ItrfPositionM::new(itrf.x_m, itrf.y_m, itrf.z_m).expect("itrf"))
        .expect("itrf_to_geodetic");
    json!({
        "position_ecef_m": hexes(&pos),
        "up": hexes(&up),
        "east": hexes(&east),
        "neu_north": hexes(&n),
        "neu_east": hexes(&e),
        "neu_up": hexes(&u),
        "itrf": hexes(&itrf.as_array()),
        "back_geodetic": hexes(&[back.lat_rad, back.lon_rad, back.height_m]),
    })
}

fn integrity_section() -> Value {
    let cov = [[4.0, 1.2], [1.2, 2.5]];
    let ell = error_ellipse_2x2_unit(cov).expect("unit ellipse");
    let gain_a = [0.25, -0.4, 0.7, 0.15];
    let gain_b = [-0.1, 0.5, 0.2, -0.3];
    let sigmas = [1.5, 2.0, 1.25, 3.0];
    json!({
        "unit_ellipse": {
            "confidence": hex(ell.confidence),
            "chi_square_scale": hex(ell.chi_square_scale),
            "semi_major": hex(ell.semi_major),
            "semi_minor": hex(ell.semi_minor),
            "orientation_rad": hex(ell.orientation_rad),
        },
        "metric_sigma": hex(metric_sigma(&gain_a, &sigmas)),
        "metric_cross": hex(metric_cross(&gain_a, &gain_b, &sigmas)),
        "erfc_inv_0_25": erfc_inv(0.25).map(hex),
        "normal_q_1_96": hex(normal_q(1.96)),
        "normal_q_inv_0_025": normal_q_inv(0.025).map(hex),
    })
}

fn has_section() -> Value {
    let g01 = sat("G01");
    let msg = HasMt1Message {
        header: HasMt1Header {
            toh_s: 10,
            mask: true,
            orbit: true,
            clock_full_set: true,
            clock_subset: false,
            code_bias: true,
            phase_bias: true,
            reserved: 0,
            mask_id: 2,
            iod_set_id: 5,
        },
        mask: Some(HasMaskBlock {
            systems: vec![HasGnssMask {
                system: GnssSystem::Gps,
                satellites: vec![1],
                signals: vec![0, 9],
                cell_mask: None,
                nav_message: 0,
            }],
            reserved: 0,
        }),
        orbit: Some(HasOrbitBlock {
            validity_interval: 5,
            records: vec![HasOrbitCorrection {
                sat: g01,
                nav_message: 0,
                iode: 7,
                radial_m: Some(1.25),
                along_m: Some(-2.0),
                cross_m: Some(3.0),
            }],
        }),
        clock_full_set: Some(HasClockBlock {
            validity_interval: 5,
            systems: vec![HasClockSystem {
                system: GnssSystem::Gps,
                multiplier_index: 0,
            }],
            records: vec![HasClockCorrection {
                sat: g01,
                nav_message: 0,
                correction_m: Some(-0.75),
                do_not_use: false,
            }],
        }),
        clock_subset: None,
        code_bias: Some(HasCodeBiasBlock {
            validity_interval: 5,
            records: vec![
                HasCodeBias {
                    sat: g01,
                    signal_id: 0,
                    bias_m: Some(0.24),
                },
                HasCodeBias {
                    sat: g01,
                    signal_id: 9,
                    bias_m: Some(-0.46),
                },
            ],
        }),
        phase_bias: Some(HasPhaseBiasBlock {
            validity_interval: 5,
            records: vec![
                HasPhaseBias {
                    sat: g01,
                    signal_id: 0,
                    bias_cycles: Some(1.25),
                    discontinuity_indicator: 1,
                },
                HasPhaseBias {
                    sat: g01,
                    signal_id: 9,
                    bias_cycles: Some(-2.5),
                    discontinuity_indicator: 2,
                },
            ],
        }),
        padding_bits: Vec::new(),
    };
    let encoded = msg.encode().expect("encode has mt1");
    let reception = GnssWeekTow::new(TimeScale::Gst, 2425, 3620.0).expect("gst");
    let ref_epoch = has_mt1_reference_j2000_s(reception, 10).expect("ref epoch");
    let conv = msg.phase_bias.as_ref().expect("pb").records[0].conversion();
    let (pb_m, pb_freq) = match conv {
        HasPhaseBiasConversion::Available {
            bias_m,
            frequency_hz,
        } => (bias_m, frequency_hz),
        _ => panic!("expected available phase bias conversion"),
    };
    let mut store = SsrCorrectionStore::new();
    let report = store
        .ingest_has_mt1_with_report(&msg, reception)
        .expect("ingest has");

    json!({
        "encoded_bytes": encoded,
        "reference_j2000_s": hex(ref_epoch),
        "vi_5_s": has_validity_interval_s(5).map(hex),
        "dcm_3": hex(dcm_multiplier(3)),
        "phase_bias_0_m": hex(pb_m),
        "phase_bias_0_freq_hz": hex(pb_freq),
        "report_code_count": report.code_records.len(),
        "report_phase_count": report.phase_records.len(),
        "report_has_refusals": report.has_refusals(),
        "stored_orbit_radial_m": hex(store.orbit(g01).expect("orbit").radial_m),
        "stored_clock_c0_m": hex(store.clock(g01).expect("clock").c0_m),
    })
}

fn orbit_determination_section(core: &Path) -> Value {
    let sp3 = load_sp3(core, "COD0OPSFIN_20250621030_03H_15M_ORB_G04_G18.SP3");
    let options = OrbitFitOptions::default();
    let g04 = sat("G04");
    let g18 = sat("G18");

    let multi = fit_sp3_precise_orbits(&sp3, &[g04, g18], &options).expect("multi");
    let multi_val =
        fit_sp3_precise_orbits_with_validity(&sp3, &[g04, g18], &options, ValidityMode::Permissive)
            .expect("multi_val");
    let seed = multi.fits[&g04].initial_state;
    let seeded =
        fit_sp3_precise_orbit_with_initial_state(&sp3, g04, seed, &options).expect("seeded");

    let provider = TdbEarthOrientationProvider::new().with_validity(ValidityMode::Permissive);
    let ecef_val = fit_sp3_ecef_precise_orbit_with_validity(
        &sp3,
        g04,
        &provider,
        &options,
        ValidityMode::Permissive,
    )
    .expect("ecef");

    let samples = sp3.precise_ephemeris_samples();
    let sample_val = fit_precise_ephemeris_sample_orbit_with_validity(
        &samples,
        g04,
        &options,
        ValidityMode::Permissive,
    )
    .expect("sample");

    let g04_samples: Vec<_> = samples.iter().filter(|s| s.sat == g04).copied().collect();
    let iers = Iers2010EarthOrientationProvider::new(vec![
        Iers2010EopSample {
            mjd_utc: 60736,
            xp_arcsec: 0.05,
            yp_arcsec: 0.35,
            ut1_minus_utc_s: 0.02,
            lod_s: 0.0005,
            dx_arcsec: 0.0,
            dy_arcsec: 0.0,
            pole_rates_rad_s: None,
        },
        Iers2010EopSample {
            mjd_utc: 60738,
            xp_arcsec: 0.052,
            yp_arcsec: 0.352,
            ut1_minus_utc_s: 0.019,
            lod_s: 0.0005,
            dx_arcsec: 0.0,
            dy_arcsec: 0.0,
            pole_rates_rad_s: None,
        },
    ])
    .expect("iers");
    let epochs = sp3.epochs_j2000_seconds();
    let mut oriented = Vec::new();
    for (index, &s) in g04_samples.iter().enumerate() {
        let vel = if index + 1 < g04_samples.len() {
            let next = g04_samples[index + 1];
            let dt = epochs[index + 1] - epochs[index];
            [
                (next.position_ecef_m[0] - s.position_ecef_m[0]) / dt,
                (next.position_ecef_m[1] - s.position_ecef_m[1]) / dt,
                (next.position_ecef_m[2] - s.position_ecef_m[2]) / dt,
            ]
        } else {
            let prev = g04_samples[index - 1];
            let dt = epochs[index] - epochs[index - 1];
            [
                (s.position_ecef_m[0] - prev.position_ecef_m[0]) / dt,
                (s.position_ecef_m[1] - prev.position_ecef_m[1]) / dt,
                (s.position_ecef_m[2] - prev.position_ecef_m[2]) / dt,
            ]
        };
        let state_sample = PreciseEphemerisStateSample::new(
            s.sat,
            s.epoch,
            s.position_ecef_m,
            vel,
            s.clock_s,
            None,
        );
        let orientation = iers
            .orientation_at_tdb_seconds(epochs[index] + 51.184)
            .expect("iers orientation");
        oriented.push(OrientedPreciseEphemerisStateSample::new(
            state_sample,
            orientation,
        ));
    }
    let state_fit =
        fit_precise_ephemeris_state_sample_orbit(&oriented, g04, &options).expect("state fit");

    json!({
        "multi_g04_rms_3d_m": hex(multi.fits[&g04].fit_rms_3d_m),
        "multi_g18_rms_3d_m": hex(multi.fits[&g18].fit_rms_3d_m),
        "multi_val_fit_count": multi_val.value.fits.len(),
        "multi_val_g04_pos_km": hexes(&multi_val.value.fits[&g04].initial_state.position_array()),
        "seeded_g04_rms_3d_m": hex(seeded.fits[&g04].fit_rms_3d_m),
        "ecef_g04_pos_km": hexes(&ecef_val.value.fits[&g04].initial_state.position_array()),
        "sample_g04_pos_km": hexes(&sample_val.value.fits[&g04].initial_state.position_array()),
        "state_g04_pos_km": hexes(&state_fit.fits[&g04].initial_state.position_array()),
        "state_g04_rms_3d_m": hex(state_fit.fits[&g04].fit_rms_3d_m),
    })
}

fn sat_metadata_section(core: &Path) -> Value {
    let text = std::fs::read_to_string(core.join("sat_metadata/igs_satellite_metadata.snx"))
        .expect("read igs_satellite_metadata.snx");
    let meta = SatelliteMetadata::parse(&text).expect("parse igs_satellite_metadata.snx");
    let epoch_2024 = MetadataEpoch::from_calendar(2024, 1, 1, 0).expect("2024 epoch");
    let epoch_2019_start = MetadataEpoch::new(2019, 1, 0).expect("2019 start");
    let epoch_2020_start = MetadataEpoch::new(2020, 1, 0).expect("2020 start");
    let g04 = sat("G04");
    let g074: Svn = "G074".parse().expect("G074");
    let r802: Svn = "R802".parse().expect("R802");

    let reassignments_2019 = meta.prn_reassignments(epoch_2019_start, epoch_2020_start);
    let g074_id = meta.identity_at(g074, epoch_2024).expect("G074 identity");
    let g04_id = meta
        .identity_for_prn_at(g04, epoch_2024)
        .expect("G04 identity");
    let g074_com = meta.center_of_mass_at(g074, epoch_2024).expect("G074 CoM");
    let g074_slot = meta.orbital_slot_at(g074, epoch_2024).expect("G074 slot");
    let g074_ecc: Vec<Value> = meta
        .eccentricities_of(g074)
        .map(|e| {
            json!({
                "equipment": e.equipment,
                "position_m": hexes(&e.position_m),
                "line": e.line,
            })
        })
        .collect();

    let gps_dated = from_sat_metadata_at(GnssSystem::Gps, &meta, epoch_2024);
    let glo_dated = from_sat_metadata_at(GnssSystem::Glonass, &meta, epoch_2024);
    let gps_json = std::fs::read_to_string(core.join("constellation/gps_ops_sample.json"))
        .expect("read gps_ops_sample.json");
    let omm = parse_json_array(&gps_json).expect("parse gps_ops_sample.json");
    let base_records = from_celestrak_omm(GnssSystem::Gps, &omm.omms).expect("gps records");
    let overlaid_2024 = merge_sat_metadata_at(&base_records, &meta, epoch_2024);
    let overlaid_2015 = merge_sat_metadata_at(
        &base_records,
        &meta,
        MetadataEpoch::from_calendar(2015, 1, 1, 0).expect("2015 epoch"),
    );

    let reassignments_2019_first = reassignments_2019.first().map(|r| {
        json!({
            "prn": r.prn.to_string(),
            "epoch": r.epoch.to_string(),
            "from_svn": r.from_svn.to_string(),
            "from_end": r.from_end.to_string(),
            "to_svn": r.to_svn.to_string(),
        })
    });
    let glo_dated_fdma_channels: Vec<Value> = glo_dated
        .records
        .iter()
        .take(5)
        .map(|r| {
            json!({
                "sp3_id": r.record.sp3_id,
                "fdma_channel": r.record.fdma_channel,
                "raw_channel": r.metadata.as_ref().and_then(|m| m.frequency_channel),
            })
        })
        .collect();
    let gps_dated_without_norad: Vec<String> = gps_dated
        .without_norad_id
        .iter()
        .map(|s| s.to_string())
        .collect();

    let mut out = serde_json::Map::new();
    out.insert("header_version".into(), json!(meta.header().version));
    out.insert(
        "header_file_agency".into(),
        json!(meta.header().file_agency),
    );
    out.insert(
        "header_created".into(),
        json!(meta.header().created.map(|e| e.to_string())),
    );
    out.insert("identifier_count".into(), json!(meta.identifiers().len()));
    out.insert(
        "orbital_slot_count".into(),
        json!(meta.orbital_slots().len()),
    );
    out.insert(
        "prn_assignment_count".into(),
        json!(meta.prn_assignments().len()),
    );
    out.insert(
        "frequency_channel_count".into(),
        json!(meta.frequency_channels().len()),
    );
    out.insert("mass_count".into(), json!(meta.masses().len()));
    out.insert("com_count".into(), json!(meta.centers_of_mass().len()));
    out.insert(
        "eccentricity_count".into(),
        json!(meta.eccentricities().len()),
    );
    out.insert("tx_power_count".into(), json!(meta.transmit_powers().len()));
    out.insert("other_block_count".into(), json!(meta.other_blocks().len()));
    out.insert(
        "g04_svn_2024".into(),
        json!(meta.svn_at(g04, epoch_2024).map(|s| s.to_string())),
    );
    out.insert(
        "g074_prn_2024".into(),
        json!(meta.prn_at(g074, epoch_2024).map(|p| p.to_string())),
    );
    out.insert("g074_norad_id".into(), json!(meta.norad_id(g074)));
    out.insert("g074_cospar_id".into(), json!(meta.cospar_id(g074)));
    out.insert("g074_block".into(), json!(meta.block(g074)));
    out.insert(
        "g074_launch_date".into(),
        json!(meta.launch_date(g074).map(|e| e.to_string())),
    );
    out.insert(
        "g074_decommission_epoch".into(),
        json!(meta.decommission_epoch(g074).map(|e| e.to_string())),
    );
    out.insert("g074_mass_kg".into(), json!(g074_id.mass_kg.map(hex)));
    out.insert("g074_tx_power_w".into(), json!(g074_id.tx_power_w));
    out.insert("g074_com_m".into(), json!(hexes(&g074_com)));
    out.insert("g074_plane".into(), json!(g074_slot.plane.to_string()));
    out.insert("g074_slot".into(), json!(g074_slot.slot));
    out.insert("g074_eccentricities".into(), Value::Array(g074_ecc));
    out.insert("g04_identity_svn".into(), json!(g04_id.svn.to_string()));
    out.insert(
        "r802_channel_2024".into(),
        json!(meta.frequency_channel_at(r802, epoch_2024)),
    );
    out.insert("g04_history_len".into(), json!(meta.prn_history(g04).len()));
    out.insert(
        "reassignments_2019_len".into(),
        json!(reassignments_2019.len()),
    );
    out.insert(
        "reassignments_2019_first".into(),
        json!(reassignments_2019_first),
    );
    out.insert(
        "satellites_2024_count".into(),
        json!(meta.satellites_at(epoch_2024).len()),
    );
    out.insert("gps_dated_count".into(), json!(gps_dated.records.len()));
    out.insert(
        "gps_dated_without_norad".into(),
        json!(gps_dated_without_norad),
    );
    out.insert(
        "gps_dated_plain_count".into(),
        json!(dated_records(&gps_dated.records).len()),
    );
    out.insert(
        "gps_dated_first_sp3_id".into(),
        json!(gps_dated.records.first().map(|r| r.record.sp3_id.clone())),
    );
    out.insert(
        "gps_dated_first_svn".into(),
        json!(gps_dated.records.first().and_then(|r| r.record.svn)),
    );
    out.insert("glo_dated_count".into(), json!(glo_dated.records.len()));
    out.insert(
        "glo_dated_fdma_channels".into(),
        Value::Array(glo_dated_fdma_channels),
    );
    out.insert(
        "overlaid_2024_matched".into(),
        json!(overlaid_2024
            .iter()
            .filter(|r| r.metadata.is_some())
            .count()),
    );
    out.insert(
        "overlaid_2024_conflicts".into(),
        json!(overlaid_2024
            .iter()
            .filter(|r| r.metadata_conflict.is_some())
            .count()),
    );
    out.insert(
        "overlaid_2015_matched".into(),
        json!(overlaid_2015
            .iter()
            .filter(|r| r.metadata.is_some())
            .count()),
    );
    out.insert(
        "overlaid_2015_conflicts".into(),
        json!(overlaid_2015
            .iter()
            .filter(|r| r.metadata_conflict.is_some())
            .count()),
    );
    Value::Object(out)
}

fn accuracy_json(acc: BroadcastFitAccuracy) -> Value {
    json!({
        "position_max_m": hex(acc.position_max_m),
        "position_rms_m": hex(acc.position_rms_m),
        "orbit_ure_max_m": hex(acc.orbit_ure_max_m),
        "orbit_ure_rms_m": hex(acc.orbit_ure_rms_m),
        "clock_max_m": hex(acc.clock_max_m),
        "clock_rms_m": hex(acc.clock_rms_m),
        "ure_max_m": hex(acc.ure_max_m),
        "ure_rms_m": hex(acc.ure_rms_m),
    })
}

fn broadcast_fit_section(core: &Path) -> Value {
    let sp3 = load_sp3(
        core,
        "IGS0OPSULT_20261791200_02D_15M_ORB_G01_G03_2130_0530.SP3",
    );
    let nav_text =
        std::fs::read_to_string(core.join("nav/BRD400DLR_S_20261800000_01H_MN_trim.rnx"))
            .expect("read day 180 nav");
    let nav = BroadcastEphemeris::from_nav(&nav_text).expect("parse day 180 nav");

    let mut cases = Vec::new();
    for record in nav.records() {
        let message = match record.message {
            sidereon::ephemeris::NavMessage::GpsLnav => BroadcastFitMessage::GpsLnav,
            sidereon::ephemeris::NavMessage::GpsCnav => BroadcastFitMessage::GpsCnav,
            _ => continue,
        };
        let options = BroadcastFitOptions::for_message(message);
        let fit = fit_broadcast_ephemeris(&sp3, record.satellite_id, record.toe, &options)
            .expect("fit converges");
        let transmitted =
            broadcast_record_fit_accuracy(&sp3, record, &options).expect("transmitted accuracy");
        let requantized = quantize_broadcast_record(&fit.float.record).expect("quantize");
        cases.push(json!({
            "satellite": record.satellite_id.to_string(),
            "message": match message {
                BroadcastFitMessage::GpsLnav => "gps_lnav",
                BroadcastFitMessage::GpsCnav => "gps_cnav",
                _ => unreachable!(),
            },
            "toe_week": record.toe.week,
            "toe_tow_s": hex(record.toe.tow_s),
            "sample_count": fit.sample_count,
            "status": fit.status,
            "nfev": fit.nfev,
            "njev": fit.njev,
            "cost": hex(fit.cost),
            "optimality": hex(fit.optimality),
            "float_accuracy": accuracy_json(fit.float.accuracy),
            "quantized_accuracy": accuracy_json(fit.quantized.accuracy),
            "transmitted_accuracy": accuracy_json(transmitted),
            "quantized_sqrt_a": hex(requantized.elements.sqrt_a),
            "quantized_af0": hex(requantized.clock.af0),
            "quantized_adot_m_s": requantized.cnav.map(|c| hex(c.adot_m_s)),
        }));
    }

    json!({
        "GPS_CNAV_A_REF_M": hex(GPS_CNAV_A_REF_M),
        "GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S": hex(GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S),
        "cases": cases,
    })
}

fn eclipse_season_section() -> Value {
    let start_s = 9_132.0 * 86_400.0;
    let end_s = start_s + 200.0 * 86_400.0;
    let orbit0 = EcksteinHechlerPropagator::from_mean_elements(
        start_s,
        CircularElements {
            a_km: 26_560.0,
            ex: 0.003,
            ey: -0.004,
            i_rad: 55.0_f64.to_radians(),
            raan_rad: 0.0,
            mean_latitude_argument_rad: 0.4,
        },
        &ZonalHarmonics::earth(),
    )
    .expect("orbit0");
    let orbit1 = EcksteinHechlerPropagator::from_mean_elements(
        start_s,
        CircularElements {
            a_km: 26_560.0,
            ex: 0.0,
            ey: 0.0,
            i_rad: 55.0_f64.to_radians(),
            raan_rad: 60.0_f64.to_radians(),
            mean_latitude_argument_rad: 0.0,
        },
        &ZonalHarmonics::earth(),
    )
    .expect("orbit1");

    let traj0 = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit0);
    let seasons_full =
        eclipse_seasons(&traj0, start_s, end_s, &SeasonOptions::default()).expect("seasons");
    let first_season = &seasons_full[0];
    let longest = first_season.longest_pass().expect("longest pass");

    let law_iif = GnssAttitudeLaw::for_block(GnssBlock::GpsIIF, None).expect("law iif");
    let law_iii = GnssAttitudeLaw::for_block(GnssBlock::GpsIII, None).expect("law iii");
    let fast_opts = SeasonOptions::default().with_shadow_passes(false);
    // The search of the turns lists no shadow passes and refuses the option.
    let turns = gnss_turn_seasons(&law_iif, &traj0, start_s, end_s, &SeasonOptions::default())
        .expect("turns");

    let orbits = [orbit0, orbit1];
    let laws = [Some(law_iif), Some(law_iii), None];
    let serial = constellation_seasons_serial(
        &laws,
        |i| OrbitAttitudeTrajectory::from_eckstein_hechler(&orbits[i.min(1)]),
        start_s,
        end_s,
        &fast_opts,
    );
    let parallel = constellation_seasons_parallel(
        &laws,
        |i| OrbitAttitudeTrajectory::from_eckstein_hechler(&orbits[i.min(1)]),
        start_s,
        end_s,
        &fast_opts,
    );
    assert_eq!(serial, parallel);

    let beta_limit_iir = yaw_rate_beta_limit_rad(0.00836_f64.to_radians(), 0.20_f64.to_radians())
        .expect("beta limit iir");

    json!({
        "start_s": hex(start_s),
        "end_s": hex(end_s),
        "beta_limit_iir_rad": hex(beta_limit_iir),
        "season_count": seasons_full.len(),
        "first_entry_s": hex(first_season.span.entry_s),
        "first_exit_s": hex(first_season.span.exit_s),
        "first_min_abs_beta_rad": hex(first_season.span.min_abs_beta_rad),
        "first_min_abs_beta_epoch_s": hex(first_season.span.min_abs_beta_epoch_s),
        "first_pass_count": first_season.passes.len(),
        "longest_pass_deepest_s": hex(longest.deepest_s),
        "longest_pass_duration_s": hex(longest.duration_s),
        "longest_pass_umbra_duration_s": hex(longest.umbra_duration_s),
        "turns_noon_count": turns.noon.len(),
        "turns_midnight_count": turns.midnight.len(),
        "turns_noon_0_entry_s": hex(turns.noon[0].span.entry_s),
        "turns_noon_0_exit_s": hex(turns.noon[0].span.exit_s),
        "turns_midnight_0_entry_s": hex(turns.midnight[0].span.entry_s),
        "constellation_sat1_eclipse_entry_s": hex(
            serial[1].as_ref().expect("sat1").eclipse[0].span.entry_s
        ),
        "constellation_sat1_noon_entry_s": hex(
            serial[1].as_ref().expect("sat1").turns.noon[0].span.entry_s
        ),
    })
}

fn los_json(los: LineOfSightErrorStats) -> Value {
    json!({
        "count": los.count,
        "range_max_abs_m": hex(los.range_max_abs_m),
        "range_rms_m": hex(los.range_rms_m),
        "range_rate_max_abs_m_s": hex(los.range_rate_max_abs_m_s),
        "range_rate_rms_m_s": hex(los.range_rate_rms_m_s),
        "code_phase_max_abs_chips": hex(los.code_phase_max_abs_chips),
        "code_phase_rms_chips": hex(los.code_phase_rms_chips),
        "doppler_max_abs_hz": hex(los.doppler_max_abs_hz),
        "doppler_rms_hz": hex(los.doppler_rms_hz),
    })
}

fn prediction_quality_section(core: &Path) -> Value {
    let sp3_fin = load_sp3(core, "IGS0OPSFIN_20261330000_03H_15M_ORB.SP3");
    let sp3_ult_1800 = load_sp3(core, "IGS0OPSULT_20261311800_02D_15M_ORB_2245_0415.SP3");
    let sp3_ult_0000 = load_sp3(core, "IGS0OPSULT_20261320000_02D_15M_ORB_2145_0415.SP3");

    let start = 831_902_400.0;
    let span = PredictionSpan::new(start, start + 10_800.0, 900.0).expect("span");
    let sats = [sat("G01"), sat("G02"), sat("G03")];
    let mut opts = PredictionQualityOptions::default();
    opts.grid = ReceiverGrid::equal_area(12, 24).expect("grid");
    let report = assess_prediction(&sp3_ult_1800, &sp3_fin, &sats, &span, &opts).expect("assess");
    let cont = prediction_continuity(&sp3_ult_1800, &sp3_ult_0000, &sats, &span, &opts)
        .expect("continuity");

    let sp3_120 = load_sp3(core, "IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3");
    let nav_120_text =
        std::fs::read_to_string(core.join("nav/BRDC00WRD_2026120_0800-1400_GPS.rnx"))
            .expect("read day 120 nav");
    let nav_120 = BroadcastEphemeris::from_nav(&nav_120_text).expect("parse day 120 nav");
    let e120 = sp3_120.epochs_j2000_seconds();
    let span_120 = PredictionSpan::new(e120[1], e120[e120.len() - 2], 900.0).expect("span 120");
    let report_120 = assess_prediction(
        &nav_120,
        &sp3_120,
        &[sat("G01"), sat("G21")],
        &span_120,
        &opts,
    )
    .expect("assess 120");

    let g01 = &report.per_satellite[0];
    let g01_cont = &cont.per_satellite[0];
    let g21_120 = &report_120.per_satellite[1];

    json!({
        "span_start_j2000_s": hex(start),
        "span_end_j2000_s": hex(start + 10_800.0),
        "span_epoch_count": report.epochs_j2000_s.len(),
        "g01_scored": g01.coverage.scored,
        "g01_clocked": g01.coverage.clocked,
        "g01_radial_rms_m": hex(g01.radial.expect("radial").rms_m),
        "g01_orbit_3d_rms_m": hex(g01.orbit_3d.expect("orbit_3d").rms_m),
        "g01_sisre_orbit_rms_m": hex(g01.sisre_orbit.expect("sisre_orbit").rms_m),
        "g01_clock_rms_m": hex(g01.clock.expect("clock").rms_m),
        "g01_sisre_rms_m": hex(g01.sisre.expect("sisre").rms_m),
        "g01_los_orbit": los_json(g01.line_of_sight_orbit.expect("los_orbit")),
        "g01_los": los_json(g01.line_of_sight.expect("los")),
        "g01_epoch0_radial_m": hex(g01.epochs[0].components.radial_m),
        "g01_epoch0_clock_rate_m_s": g01.epochs[0].clock_rate_m_s.map(hex),
        "cont_g01_overlap_epochs": g01_cont.overlap_epochs,
        "cont_g01_orbit_3d_max_m": g01_cont.orbit_3d_max_m.map(hex),
        "cont_g01_clock_max_abs_m": g01_cont.clock_max_abs_m.map(hex),
        "cont_g01_los": g01_cont.line_of_sight.map(los_json),
        "day120_span_start_j2000_s": hex(e120[1]),
        "day120_span_end_j2000_s": hex(e120[e120.len() - 2]),
        "day120_g21_scored": g21_120.coverage.scored,
        "day120_g21_clocked": g21_120.coverage.clocked,
        "day120_g21_sisre_orbit_rms_m": hex(g21_120.sisre_orbit.expect("g21 sisre_orbit").rms_m),
        "day120_g21_los_orbit": los_json(g21_120.line_of_sight_orbit.expect("g21 los_orbit")),
    })
}

fn positioning_options_section(fixtures: &Path) -> Value {
    use sidereon_core::geometry_quality::{classify, GeometryQualityThresholds};
    let default_t = GeometryQualityThresholds::default();
    let custom_t = GeometryQualityThresholds {
        cond_cutoff: 100.0,
        gdop_cutoff: 5.0,
    };
    let cases = [
        classify(3, 4, 2, 10.0, 2.0, false, default_t),
        classify(4, 4, 0, 10.0, 2.0, false, default_t),
        classify(4, 4, 0, 10.0, 2.0, true, default_t),
        classify(4, 4, 2, 150.0, 2.0, false, custom_t),
        classify(4, 4, 2, 50.0, 6.0, false, custom_t),
        classify(4, 4, 2, 50.0, 3.0, false, custom_t),
    ];
    let gq: Vec<Value> = cases
        .iter()
        .map(|q| {
            json!({
                "tier": format!("{:?}", q.tier),
                "raim_checkable": q.raim_checkable,
                "covariance_validated": q.covariance_validated,
                "rank": q.rank,
                "redundancy": q.redundancy,
            })
        })
        .collect();
    json!({
        "geometry_quality": gq,
        "rtk_wtzr_antenna": crate::rtk_wtzr::generate_with_antenna(fixtures),
    })
}

fn event_kind_label(kind: SatelliteEventKind) -> &'static str {
    match kind {
        SatelliteEventKind::Maneuver => "maneuver",
        SatelliteEventKind::ClockJump => "clock_jump",
        SatelliteEventKind::Outage => "outage",
        _ => "unknown",
    }
}

fn untested_reason_label(reason: UntestedReason) -> &'static str {
    match reason {
        UntestedReason::TooFewSamples => "too_few_samples",
        UntestedReason::GapTooLong => "gap_too_long",
        UntestedReason::FitFailed => "fit_failed",
        UntestedReason::ClockGap => "clock_gap",
        UntestedReason::BroadcastExtrapolation => "broadcast_extrapolation",
        UntestedReason::IsolatedDataSet => "isolated_data_set",
        UntestedReason::RunEnd => "run_end",
        UntestedReason::ToleranceAboveMaximum => "tolerance_above_maximum",
        UntestedReason::NoOrbitLimits => "no_orbit_limits",
        _ => "unknown",
    }
}

fn evidence_json(evidence: &EventEvidence) -> Value {
    match *evidence {
        EventEvidence::Sp3ManeuverFlag { records } => {
            json!({"kind": "sp3_maneuver_flag", "records": records})
        }
        EventEvidence::Sp3ClockEventFlag { records } => {
            json!({"kind": "sp3_clock_event_flag", "records": records})
        }
        EventEvidence::ProductDisagreement {
            separation_m,
            bound_m,
        } => json!({
            "kind": "product_disagreement",
            "separation_m": hex(separation_m),
            "bound_m": hex(bound_m),
        }),
        EventEvidence::HoldOutResidual {
            residual_m,
            tolerance_m,
        } => json!({
            "kind": "hold_out_residual",
            "residual_m": hex(residual_m),
            "tolerance_m": hex(tolerance_m),
        }),
        EventEvidence::ArcFitResidual {
            rms_3d_m,
            bound_m,
            samples,
        } => json!({
            "kind": "arc_fit_residual",
            "rms_3d_m": hex(rms_3d_m),
            "bound_m": hex(bound_m),
            "samples": samples,
        }),
        EventEvidence::BroadcastHealth { health, records } => json!({
            "kind": "broadcast_health",
            "health": health,
            "records": records,
        }),
        EventEvidence::BroadcastUpload { toe_offset_s } => json!({
            "kind": "broadcast_upload",
            "toe_offset_s": hex(toe_offset_s),
        }),
        EventEvidence::BroadcastOrbitStep {
            separation_m,
            bound_m,
            semi_major_axis_step_m,
            along_track_delta_v_m_s,
        } => json!({
            "kind": "broadcast_orbit_step",
            "separation_m": hex(separation_m),
            "bound_m": hex(bound_m),
            "semi_major_axis_step_m": hex(semi_major_axis_step_m),
            "along_track_delta_v_m_s": hex(along_track_delta_v_m_s),
        }),
        EventEvidence::BroadcastClockStep { step_s, bound_s } => json!({
            "kind": "broadcast_clock_step",
            "step_s": hex(step_s),
            "bound_s": hex(bound_s),
        }),
        EventEvidence::ClockSeriesStep {
            step_s,
            noise_s,
            threshold_sigmas,
        } => json!({
            "kind": "clock_series_step",
            "step_s": hex(step_s),
            "noise_s": hex(noise_s),
            "threshold_sigmas": hex(threshold_sigmas),
        }),
        _ => json!({"kind": "unknown"}),
    }
}

fn event_size_json(size: Option<EventSize>) -> Value {
    match size {
        None => Value::Null,
        Some(EventSize::PositionM(v)) => json!({"kind": "position_m", "value": hex(v)}),
        Some(EventSize::AlongTrackDeltaVMS(v)) => {
            json!({"kind": "along_track_delta_v_m_s", "value": hex(v)})
        }
        Some(EventSize::ClockS(v)) => json!({"kind": "clock_s", "value": hex(v)}),
        Some(_) => json!({"kind": "unknown"}),
    }
}

fn event_json(event: &SatelliteEvent) -> Value {
    json!({
        "satellite": event.satellite.to_string(),
        "kind": event_kind_label(event.kind),
        "start_j2000_s": hex(event.start_j2000_s),
        "end_j2000_s": event.end_j2000_s.map(hex),
        "evidence": event.evidence.iter().map(evidence_json).collect::<Vec<_>>(),
        "size": event_size_json(event.size()),
    })
}

fn arcs_json(timeline: &SatelliteTimeline, target: FitTarget) -> Value {
    Value::Array(
        timeline
            .event_free_arcs(target)
            .into_iter()
            .map(|arc| {
                json!({
                    "satellite": arc.satellite.to_string(),
                    "start_j2000_s": hex(arc.start_j2000_s),
                    "end_j2000_s": hex(arc.end_j2000_s),
                    "duration_s": hex(arc.duration_s()),
                })
            })
            .collect(),
    )
}

fn timeline_json(timeline: &SatelliteTimeline) -> Value {
    let clean_history: Vec<Value> = (0..timeline.events.len())
        .map(|i| {
            timeline
                .clean_history_after_s(i)
                .map(hex)
                .unwrap_or(Value::Null)
        })
        .collect();
    json!({
        "satellite": timeline.satellite.to_string(),
        "first_j2000_s": hex(timeline.first_j2000_s),
        "last_j2000_s": hex(timeline.last_j2000_s),
        "events": timeline.events.iter().map(event_json).collect::<Vec<_>>(),
        "untested": timeline.untested.iter().map(|span| json!({
            "start_j2000_s": hex(span.start_j2000_s),
            "end_j2000_s": hex(span.end_j2000_s),
            "reason": untested_reason_label(span.reason),
        })).collect::<Vec<_>>(),
        "clean_history_after_s": clean_history,
        "arcs_orbit": arcs_json(timeline, FitTarget::Orbit),
        "arcs_clock": arcs_json(timeline, FitTarget::Clock),
        "arcs_orbit_and_clock": arcs_json(timeline, FitTarget::OrbitAndClock),
    })
}

fn seed_json(seed: &PostEventSeed) -> Value {
    json!({
        "satellite": seed.satellite.to_string(),
        "epoch_j2000_s": hex(seed.epoch_j2000_s),
        "position_ecef_m": hexes(&seed.position_ecef_m),
        "velocity_ecef_m_s": hexes(&seed.velocity_ecef_m_s),
        "clock_s": hex(seed.clock_s),
        "clock_drift_s_s": hex(seed.clock_drift_s_s),
        "toe_j2000_s": hex(seed.toe_j2000_s),
        "transmitted_j2000_s": hex(seed.transmitted_j2000_s),
        "post_event_j2000_s": hex(seed.post_event_j2000_s),
        "issue_of_data": seed.issue_of_data.map(|issue| json!({
            "issue": issue.issue,
            "message": format!("{:?}", issue.message),
        })),
        "sv_accuracy_m": seed.sv_accuracy_m.map(hex),
        "broadcast_history_s": hex(seed.broadcast_history_s),
    })
}

fn satellite_events_section(core: &Path) -> Value {
    let sp3_004 = load_sp3(core, "IGS0OPSFIN_20240040000_01D_15M_ORB_G03_G04_G05.SP3");
    let sp3_005 = load_sp3(core, "IGS0OPSFIN_20240050000_01D_15M_ORB_G03_G04_G05.SP3");
    let sp3_006 = load_sp3(core, "IGS0OPSFIN_20240060000_01D_15M_ORB_G03_G04_G05.SP3");
    let products = [&sp3_004, &sp3_005, &sp3_006];

    let orbit_report =
        sp3_orbit_events(&products, &Sp3OrbitEventOptions::default()).expect("sp3_orbit_events");
    let clock_report =
        sp3_clock_events(&products, &ClockJumpOptions::default()).expect("sp3_clock_events");

    let mut short_gap_opts = Sp3OrbitEventOptions::default();
    let mut short_gap = GapFitOptions::default();
    short_gap.max_gap_s = 3600.0;
    short_gap_opts.gap_fit = Some(short_gap);
    let declined_gap = sp3_orbit_events(&products, &short_gap_opts).expect("declined gap");

    let mut custom_gap_opts = Sp3OrbitEventOptions::default();
    custom_gap_opts.satellites =
        sidereon::satellite_events::SatelliteSelection::Satellites(vec![sat("G03")]);
    let mut custom_gap = GapFitOptions::default();
    custom_gap.fit.force_model = sidereon_core::astro::propagator::ForceModelKind::two_body();
    custom_gap.fit.estimator = sidereon_core::orbit_determination::OrbitFitEstimator::TrustRegion;
    custom_gap.fit.solver_options.gtol = 1.0e-10;
    custom_gap.fit.solver_options.ftol = 1.0e-11;
    custom_gap.fit.solver_options.xtol = 1.0e-9;
    custom_gap.fit.solver_options.max_nfev = 40;
    custom_gap.fit.integrator_options.method =
        Some(sidereon_core::astro::propagator::IntegrationMethod::DormandPrince54);
    custom_gap.fit.geometry_thresholds =
        sidereon_core::geometry_quality::GeometryQualityThresholds {
            cond_cutoff: 10.0,
            gdop_cutoff: 0.5,
        };
    custom_gap.fit.min_ledger_samples = 4;
    custom_gap_opts.gap_fit = Some(custom_gap);
    let custom_gap_report = sp3_orbit_events(&products, &custom_gap_opts).expect("custom gap fit");

    let ultra_1800 = load_sp3(core, "IGS0OPSULT_20261311800_02D_15M_ORB_2245_0415.SP3");
    let ultra_0000 = load_sp3(core, "IGS0OPSULT_20261320000_02D_15M_ORB_2145_0415.SP3");
    let mut ultra_opts = Sp3OrbitEventOptions::default();
    ultra_opts.gap_fit = None;
    ultra_opts.orbit_residual_tolerance = None;
    ultra_opts.product_disagreement_bound_m = Some(1.0e-6);
    let ultra_report =
        sp3_orbit_events(&[&ultra_1800, &ultra_0000], &ultra_opts).expect("ultra_report");
    let ultra_largest = ultra_report
        .events()
        .filter_map(|event| match event.size() {
            Some(EventSize::PositionM(sep)) => Some(sep),
            _ => None,
        })
        .fold(0.0_f64, f64::max);

    let g05_id = sat("G05");
    let step_at = sidereon::astro::time::civil::j2000_seconds(2024, 1, 5, 6, 0, 0.0);
    let mut g05_samples = Vec::new();
    for product in &products {
        let epochs = product.epochs_j2000_seconds();
        for (index, &epoch_s) in epochs.iter().enumerate() {
            if let Some(clock_s) = product.state(g05_id, index).ok().and_then(|s| s.clock_s) {
                let offset = if epoch_s >= step_at { 2.0e-9 } else { 0.0 };
                g05_samples.push(ClockSample::new(epoch_s, clock_s + offset));
            }
        }
    }
    let g05_clock_step = clock_series_jumps(g05_id, &g05_samples, &ClockJumpOptions::default())
        .expect("clock_series_jumps");

    let nav_text =
        std::fs::read_to_string(core.join("nav/BRDC00IGS_R_20240050000_01D_MN_G03_G04_G05.rnx"))
            .expect("read G03 nav");
    let nav = BroadcastEphemeris::from_nav(&nav_text).expect("parse G03 nav");
    let nav_opts = BroadcastEventOptions::default();
    let broadcast_report = broadcast_events(&nav, &nav_opts).expect("broadcast_events");

    let combined = orbit_report
        .clone()
        .combine(clock_report.clone())
        .expect("combine orbit+clock")
        .combine(broadcast_report.clone())
        .expect("combine +broadcast");

    let g03_nav_event = &broadcast_report
        .timeline(sat("G03"))
        .expect("g03 nav")
        .events[0];
    let g03_sp3_event = &orbit_report.timeline(sat("G03")).expect("g03 sp3").events[0];
    let seed_default =
        post_event_broadcast_seed(&nav, g03_nav_event, None, &nav_opts).expect("seed default");
    let seed_from_sp3 =
        post_event_broadcast_seed(&nav, g03_sp3_event, None, &nav_opts).expect("seed sp3");
    assert_eq!(seed_default, seed_from_sp3);

    let oracle_text = std::fs::read_to_string(core.join("rtk/rtklib_ephpos_post_event_seed.json"))
        .expect("read seed oracle");
    let oracle: Value = serde_json::from_str(&oracle_text).expect("parse seed oracle");
    let oracle_cases = oracle["cases"].as_array().expect("oracle cases");
    let mut seed_cases = Vec::with_capacity(oracle_cases.len());
    for (index, case) in oracle_cases.iter().enumerate() {
        let arr = case.as_array().expect("case array");
        let frac_bits = u64::from_str_radix(arr[1].as_str().expect("frac hex"), 16).expect("hex");
        let epoch_s = arr[0].as_f64().expect("epoch whole") + f64::from_bits(frac_bits);
        let requested = (index > 0).then_some(epoch_s);
        let seed =
            post_event_broadcast_seed(&nav, g03_nav_event, requested, &nav_opts).expect("seed");
        seed_cases.push(seed_json(&seed));
    }

    json!({
        "sp3_orbit": {
            "time_scale": orbit_report.time_scale.abbrev(),
            "G03": timeline_json(orbit_report.timeline(sat("G03")).expect("G03")),
            "G04": timeline_json(orbit_report.timeline(sat("G04")).expect("G04")),
            "G05": timeline_json(orbit_report.timeline(sat("G05")).expect("G05")),
        },
        "sp3_orbit_declined_gap_g03": timeline_json(declined_gap.timeline(sat("G03")).expect("G03")),
        "sp3_orbit_custom_gap_fit_g03": timeline_json(
            custom_gap_report.timeline(sat("G03")).expect("G03"),
        ),
        "ultra_disagreement": {
            "event_count": ultra_report.events().count(),
            "largest_separation_m": hex(ultra_largest),
        },
        "sp3_clock": {
            "time_scale": clock_report.time_scale.abbrev(),
            "G03": timeline_json(clock_report.timeline(sat("G03")).expect("G03")),
            "G04": timeline_json(clock_report.timeline(sat("G04")).expect("G04")),
            "G05": timeline_json(clock_report.timeline(sat("G05")).expect("G05")),
        },
        "clock_series_g05_step": timeline_json(&g05_clock_step),
        "broadcast": {
            "time_scale": broadcast_report.time_scale.abbrev(),
            "G03": timeline_json(broadcast_report.timeline(sat("G03")).expect("G03")),
            "G04": timeline_json(broadcast_report.timeline(sat("G04")).expect("G04")),
            "G05": timeline_json(broadcast_report.timeline(sat("G05")).expect("G05")),
        },
        "combined": {
            "time_scale": combined.time_scale.abbrev(),
            "G03": timeline_json(combined.timeline(sat("G03")).expect("G03")),
            "G04": timeline_json(combined.timeline(sat("G04")).expect("G04")),
            "G05": timeline_json(combined.timeline(sat("G05")).expect("G05")),
        },
        "post_event_seed_cases": seed_cases,
    })
}

pub fn section(core: &Path, fixtures: &Path) -> Value {
    json!({
        "optional_clock": optional_clock_section(core),
        "tolerances": tolerances_section(),
        "frame": frame_section(),
        "integrity": integrity_section(),
        "has": has_section(),
        "orbit_determination": orbit_determination_section(core),
        "sat_metadata": sat_metadata_section(core),
        "broadcast_fit": broadcast_fit_section(core),
        "eclipse_season": eclipse_season_section(),
        "prediction_quality": prediction_quality_section(core),
        "positioning_options": positioning_options_section(fixtures),
        "satellite_events": satellite_events_section(core),
    })
}
