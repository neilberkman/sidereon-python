//! Engine results for request fields of existing calls: the receiver height of
//! the single IONEX queries, the media of the emission batch, the SPP
//! validation gates, the ZWD troposphere model, explicit integrators and force
//! models in covariance transport and decay, and the default light time of the
//! observable predictions, the IMU error model of the inertial filter, and an
//! explicit SP3 continuity speed bound. Each case uses values that are not the
//! defaults, so a field that is dropped or replaced before the engine call
//! changes the bits.

use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

use serde_json::{json, Value};
use sidereon_core::astro::atmosphere::{
    gtd7d, local_solar_time, nrlmsise00_with_lst, ApArray, Flags, NrlmsiseInput,
};
use sidereon_core::astro::conjunction::PcMethod;
use sidereon_core::astro::covariance::Covariance6;
use sidereon_core::astro::de::DeEphemeris;
use sidereon_core::astro::forces::{DragForce, DragParameters, SpaceWeather};
use sidereon_core::astro::frames::orientation::TdbEarthOrientationProvider;
use sidereon_core::astro::propagator::decay::{estimate_decay, DecayConfig};
use sidereon_core::astro::propagator::{
    CovarianceFrame, CovariancePropagationOptions, ForceModelKind, IntegrationMethod,
    IntegratorKind, IntegratorOptions, LabeledCovariance6, ProcessNoise, PropagationContext,
    PropagationForceModel,
};
use sidereon_core::astro::sgp4::JulianDate;
use sidereon_core::astro::tca::{
    find_tca_conjunctions_with_propagated_covariance_from_tles,
    screen_tca_conjunctions_with_propagated_covariance_from_tle_catalog_serial, TcaConjunction,
    TcaFinderOptions, TcaPropagatedCovarianceOptions, TcaPropagatedCovariancePcOptions, TcaTle,
    TcaTleWithCovariance, TcaWindow,
};
use sidereon_core::astro::time::{j2000_seconds, Instant, TimeScale};
use sidereon_core::atmosphere::troposphere::{
    tropo_mapping, tropo_zenith, tropo_zwd_delay_xyz, zwd_zenith_wet_delay, AltitudeClamp,
    MappingModel, Met, TropoModel, ZwdEpoch, ZwdProfile, ZwdSlantOptions,
};
use sidereon_core::atmosphere::{
    ionex_slant_delay, ionex_slant_delay_with_policy, GalileoNequickCoeffs, Ionex,
    IonexCoveragePolicy, IonexSlantPolicy, IonoModel, KlobucharParams,
};
use sidereon_core::ephemeris::{
    check_continuity, BroadcastEphemeris, ContinuityDefect, ContinuityOptions, EpochWindow,
    OrbitClass, Sp3, SpeedBound, StencilExtent, WindowContinuityDecision,
};
use sidereon_core::fusion::{
    ErrorStateLayout, FusionUpdate, GnssFixMeasurement, InertialFilter, InertialFilterConfig,
    InsFilterState,
};
use sidereon_core::geometry_quality::GeometryQualityThresholds;
use sidereon_core::inertial::{
    ImuBias, ImuCalibration, ImuErrorModel, ImuSample, ImuSpec, NavState,
};
use sidereon_core::observables::{
    emission_media_batch_at_j2000_s, predict, EmissionMediaBatch, EmissionMediaBatchOptions,
    ObservableIonosphereCorrection, ObservableMediaOptions, ObservableTroposphereCorrection,
    PredictOptions,
};
use sidereon_core::orbit_determination::{fit_sp3_ecef_precise_orbit, OrbitFitOptions};
use sidereon_core::positioning::{SolvePolicy, SolvePolicyError};
use sidereon_core::quality::{SolutionValidationError, SolutionValidationOptions};
use sidereon_core::{GnssSatelliteId, Wgs84Geodetic};

use crate::{hex, hexes, load_sp3, Trace, CONSISTENT_SATS, C_M_S, F_L1_HZ, F_L2_HZ, VEL_SP3};

const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;

pub fn section(core: &Path, fixtures: &Path, sp3: &Sp3, trace: &Trace) -> Value {
    json!({
        "ionex_height": ionex_height(core),
        "emission_media": emission_media(core),
        "spp_validation": spp_validation(sp3, trace),
        "troposphere": troposphere(),
        "covariance_integrator": covariance_integrator(),
        "tca_transport": tca_transport(),
        "decay": decay(),
        "predict_default": predict_default(core),
        "orbit_fit": orbit_fit(core, fixtures),
        "imu_model": imu_model(),
        "continuity_speed_bound": continuity_speed_bound(core),
        "atmosphere_ap_history": atmosphere_ap_history(core),
    })
}

/// IONEX slant delays at receiver heights of 0, 3 km and 10 km. The
/// `epoch_j2000_s` epoch is a whole UTC J2000 second; the `instant_nanos`
/// epoch is a UTC instant with a fractional second.
fn ionex_height(core: &Path) -> Value {
    let ionex = Ionex::parse(
        &std::fs::read(core.join("ionex/COD0OPSFIN_20240010000_01D_01H_GIM_trim.INX"))
            .expect("read IONEX fixture"),
    )
    .expect("parse IONEX fixture");
    let epoch_s: i64 = 757_342_800;
    let instant_nanos: i128 = i128::from(epoch_s) * 1_000_000_000 + 250_000_000;
    let (lat_deg, lon_deg, azimuth_deg, elevation_deg) = (0.0_f64, 8.0_f64, 90.0_f64, 10.0_f64);
    let hold = IonexSlantPolicy::default().with_coverage(IonexCoveragePolicy::Hold);
    let cases = [0.0_f64, 3_000.0, 10_000.0]
        .into_iter()
        .map(|height_m| {
            let receiver = Wgs84Geodetic::new(lat_deg * DEG_TO_RAD, lon_deg * DEG_TO_RAD, height_m)
                .expect("receiver");
            let at = |epoch: Instant, policy: IonexSlantPolicy| {
                ionex_slant_delay_with_policy(
                    &ionex,
                    receiver,
                    elevation_deg * DEG_TO_RAD,
                    azimuth_deg * DEG_TO_RAD,
                    epoch,
                    F_L1_HZ,
                    policy,
                )
                .expect("IONEX slant delay")
                .delay_m
            };
            let seconds = Instant::from_nanos(TimeScale::Utc, i128::from(epoch_s) * 1_000_000_000);
            let instant = Instant::from_nanos(TimeScale::Utc, instant_nanos);
            let plain = |epoch: Instant| {
                ionex_slant_delay(
                    &ionex,
                    receiver,
                    elevation_deg * DEG_TO_RAD,
                    azimuth_deg * DEG_TO_RAD,
                    epoch,
                    F_L1_HZ,
                )
                .expect("IONEX slant delay")
            };
            json!({
                "height_m": hex(height_m),
                "strict_s": hex(at(seconds, IonexSlantPolicy::default())),
                "hold_s": hex(at(seconds, hold)),
                "plain_s": hex(plain(seconds)),
                "plain_instant": hex(plain(instant)),
                "strict_instant": hex(at(instant, IonexSlantPolicy::default())),
                "hold_instant": hex(at(instant, hold)),
            })
        })
        .collect::<Vec<_>>();
    json!({
        "epoch_j2000_s": epoch_s,
        "instant_nanos": instant_nanos.to_string(),
        "lat_deg": hex(lat_deg),
        "lon_deg": hex(lon_deg),
        "azimuth_deg": hex(azimuth_deg),
        "elevation_deg": hex(elevation_deg),
        "cases": cases,
    })
}

fn batch_json(batch: &EmissionMediaBatch) -> Value {
    json!({
        "statuses": batch.statuses.iter().map(|status| format!("{status:?}")).collect::<Vec<_>>(),
        "errors": batch.element_errors.iter()
            .map(|error| error.as_ref().map(ToString::to_string))
            .collect::<Vec<_>>(),
        "positions_ecef_m": batch.positions_ecef_m.iter()
            .map(|position| position.as_ref().map(|position| hexes(position)))
            .collect::<Vec<_>>(),
        "troposphere_delays_m": batch.troposphere_delays_m.iter()
            .map(|delay| delay.map(hex)).collect::<Vec<_>>(),
        "ionosphere_delays_m": batch.ionosphere_slant_delays_m.iter()
            .map(|delay| delay.map(hex)).collect::<Vec<_>>(),
    })
}

/// Emission batches with local meteorology and VMF1 mapping, and each kind of
/// ionosphere correction, on the L2 carrier.
fn emission_media(core: &Path) -> Value {
    let source = load_sp3(core, VEL_SP3);
    let ionex = Ionex::parse(
        &std::fs::read(core.join("ionex/COD0OPSFIN_20240010000_01D_01H_GIM_trim.INX"))
            .expect("read IONEX fixture"),
    )
    .expect("parse IONEX fixture");
    let satellites = ["G08", "G10", "G16"].map(|token| token.parse().expect("satellite"));
    let epochs = [source.epochs_j2000_seconds()[20]; 3];
    let receiver = [4_484_127.99232578, 550_581.68657014, 4_487_560.54090027];
    let troposphere = ObservableTroposphereCorrection {
        met: Met::new(795.0, 275.0, 0.2).expect("met"),
        mapping: MappingModel::Vmf1 {
            ah: 0.001_23,
            aw: 0.000_57,
        },
    };
    let klobuchar = IonoModel::Klobuchar(KlobucharParams {
        alpha: [1.1176e-8, 7.4506e-9, -5.9605e-8, -5.9605e-8],
        beta: [90_112.0, 0.0, -196_608.0, -65_536.0],
    });
    let nequick = IonoModel::GalileoNequickG(GalileoNequickCoeffs {
        ai0: 236.831_641,
        ai1: -0.393_628_78,
        ai2: 0.004_028_266_13,
    });
    let hold = IonexSlantPolicy::default().with_coverage(IonexCoveragePolicy::Hold);
    let run = |ionosphere: Option<ObservableIonosphereCorrection<'_>>| {
        let mut media = ObservableMediaOptions::default();
        media.troposphere = Some(troposphere);
        media.ionosphere = ionosphere;
        let mut options = EmissionMediaBatchOptions::default();
        options.carrier_hz = F_L2_HZ;
        options.media = media;
        options.min_elevation_rad = Some(0.0);
        batch_json(
            &emission_media_batch_at_j2000_s(&source, &satellites, &epochs, receiver, options)
                .expect("emission batch"),
        )
    };
    json!({
        "satellites": ["G08", "G10", "G16"],
        "epoch_j2000_s": hex(epochs[0]),
        "receiver_ecef_m": hexes(&receiver),
        "carrier_hz": hex(F_L2_HZ),
        "met": [hex(795.0), hex(275.0), hex(0.2)],
        "vmf1": [hex(0.001_23), hex(0.000_57)],
        "klobuchar_alpha": hexes(&[1.1176e-8, 7.4506e-9, -5.9605e-8, -5.9605e-8]),
        "klobuchar_beta": hexes(&[90_112.0, 0.0, -196_608.0, -65_536.0]),
        "nequick": hexes(&[236.831_641, -0.393_628_78, 0.004_028_266_13]),
        "troposphere_only": run(None),
        "klobuchar": run(Some(ObservableIonosphereCorrection::Broadcast(klobuchar))),
        "nequick_g": run(Some(ObservableIonosphereCorrection::Broadcast(nequick))),
        "ionex_strict": run(Some(ObservableIonosphereCorrection::Ionex(&ionex))),
        "ionex_hold": run(Some(ObservableIonosphereCorrection::IonexWithPolicy(&ionex, hold))),
    })
}

fn policy_with(validation: SolutionValidationOptions) -> SolvePolicy {
    SolvePolicy {
        validation,
        coarse_search_seeds: None,
    }
}

fn validation_error(error: sidereon::Error) -> SolutionValidationError {
    match error {
        sidereon::Error::Spp(SolvePolicyError::Validation(cause)) => cause,
        other => panic!("expected a validation refusal, got {other:?}"),
    }
}

/// SPP validation gates. A receiver 8,500 km from the geocentre (synthetic
/// codes from the engine's own predicted ranges and clocks) is refused by the
/// default radius band and accepted with a 10,000 km ceiling; the trace epoch
/// is refused by a tight residual gate; crossed radius bounds are refused as
/// invalid options.
fn spp_validation(sp3: &Sp3, trace: &Trace) -> Value {
    let ground = trace.four(&trace.doc["fixture"]["frozen"]["initial_guess_x0"]);
    let ground_radius =
        libm::sqrt(ground[0] * ground[0] + ground[1] * ground[1] + ground[2] * ground[2]);
    let scale = 8_500_000.0 / ground_radius;
    let receiver = [ground[0] * scale, ground[1] * scale, ground[2] * scale];
    let t_rx = crate::from_hex(&trace.inputs()["t_rx_j2000_s"]);
    let mut codes = Vec::new();
    for token in CONSISTENT_SATS {
        let satellite = GnssSatelliteId::from_str(token).expect("satellite");
        let predicted =
            predict(sp3, satellite, receiver, t_rx, PredictOptions::default()).expect("predict");
        if predicted.elevation_deg <= 10.0 {
            continue;
        }
        let clock_s = predicted.sat_clock_s.expect("satellite clock");
        codes.push((
            token.to_string(),
            predicted.geometric_range_m - C_M_S * clock_s,
        ));
    }
    let inputs = trace.inputs_for(&codes, true);
    let default_refusal = validation_error(
        sidereon::solve_spp(
            sp3,
            &inputs,
            true,
            policy_with(SolutionValidationOptions::default()),
        )
        .expect_err("the default radius band refuses the receiver"),
    );
    let SolutionValidationError::ImplausiblePosition(default_radius_m) = default_refusal else {
        panic!("expected an implausible position, got {default_refusal:?}");
    };
    let mut wide = SolutionValidationOptions::default();
    wide.max_plausible_radius_m = 10_000_000.0;
    let accepted = sidereon::solve_spp(sp3, &inputs, true, policy_with(wide)).expect("accepted");

    let trace_inputs = trace.inputs_for(&trace.observations(), true);
    let mut tight = SolutionValidationOptions::default();
    tight.max_converged_residual_rms_m = 1.0e-9;
    let tight_refusal = validation_error(
        sidereon::solve_spp(sp3, &trace_inputs, true, policy_with(tight))
            .expect_err("the residual gate refuses the trace epoch"),
    );
    let SolutionValidationError::NoConvergence(residual_rms_m) = tight_refusal else {
        panic!("expected a residual refusal, got {tight_refusal:?}");
    };
    let mut crossed = SolutionValidationOptions::default();
    crossed.min_plausible_radius_m = 9_000_000.0;
    crossed.max_plausible_radius_m = 8_000_000.0;
    let crossed_refusal = validation_error(
        sidereon::solve_spp(sp3, &trace_inputs, true, policy_with(crossed))
            .expect_err("crossed radius bounds are refused"),
    );
    let SolutionValidationError::InvalidOptions { field, reason } = crossed_refusal else {
        panic!("expected invalid options, got {crossed_refusal:?}");
    };
    let mut raised_floor = SolutionValidationOptions::default();
    raised_floor.min_plausible_radius_m = 8_600_000.0;
    raised_floor.max_plausible_radius_m = 10_000_000.0;
    let floor_refusal = validation_error(
        sidereon::solve_spp(sp3, &inputs, true, policy_with(raised_floor))
            .expect_err("the raised floor refuses the receiver"),
    );
    let SolutionValidationError::ImplausiblePosition(floor_radius_m) = floor_refusal else {
        panic!("expected an implausible position, got {floor_refusal:?}");
    };
    json!({
        "observations": codes.iter()
            .map(|(token, code)| json!({"sat_id": token, "pseudorange_m": hex(*code)}))
            .collect::<Vec<_>>(),
        "spaceborne_default_radius_m": hex(default_radius_m),
        "spaceborne_floor_radius_m": hex(floor_radius_m),
        "spaceborne_position_m": hexes(&[
            accepted.position.x_m,
            accepted.position.y_m,
            accepted.position.z_m,
        ]),
        "spaceborne_rx_clock_s": hex(accepted.rx_clock_s),
        "residual_refusal_rms_m": hex(residual_rms_m),
        "crossed_field": field,
        "crossed_reason": reason,
    })
}

/// The ZWD wet profile, VMF1 mapping on the microsecond-epoch call, and the
/// ZWD XYZ slant delay, with values away from the core defaults.
fn troposphere() -> Value {
    let profile = ZwdProfile {
        altitude_clamp: AltitudeClamp {
            min_m: -200.0,
            max_m: 5_000.0,
        },
        sea_level_zenith_wet_delay_m: 0.31,
        wet_scale_height_m: 2_450.0,
    };
    let met = Met::new(900.0, 280.0, 0.6).expect("met");
    let zenith = [1_500.0_f64, 6_000.0]
        .into_iter()
        .map(|height_m| {
            let receiver = Wgs84Geodetic::new(0.7, 0.0, height_m).expect("receiver");
            let zwd = tropo_zenith(TropoModel::ZwdAltitudeScaled(profile), receiver, met)
                .expect("ZWD zenith");
            let saastamoinen =
                tropo_zenith(TropoModel::Saastamoinen, receiver, met).expect("zenith");
            json!({
                "height_m": hex(height_m),
                "zwd": [hex(zwd.dry_m), hex(zwd.wet_m)],
                "saastamoinen": [hex(saastamoinen.dry_m), hex(saastamoinen.wet_m)],
                "zwd_wet_delay_m": hex(zwd_zenith_wet_delay(profile, height_m).expect("ZWD")),
            })
        })
        .collect::<Vec<_>>();
    // 2024-03-10 12:00:00 UTC is 12:00:18 GPST, the scale the microsecond
    // epoch call evaluates the mapping in.
    let gpst = Instant::from_nanos(
        TimeScale::Gpst,
        (j2000_seconds(2024, 3, 10, 12, 0, 18.0) as i128) * 1_000_000_000,
    );
    let receiver = Wgs84Geodetic::new(0.7, 0.0, 1_500.0).expect("receiver");
    let vmf1 = tropo_mapping(
        MappingModel::Vmf1 {
            ah: 0.001_23,
            aw: 0.000_57,
        },
        0.3,
        receiver,
        gpst,
    )
    .expect("VMF1 mapping");
    let niell = tropo_mapping(MappingModel::Niell, 0.3, receiver, gpst).expect("Niell");
    let options = ZwdSlantOptions::new(
        ZwdEpoch::new(1_710_072_000_000_000_000, 70).expect("epoch"),
        profile,
    )
    .expect("options");
    let sat_xyz = [15_000_000.0, 10_000_000.0, 20_000_000.0];
    let receiver_xyz = [4_027_894.0, 307_046.0, 4_919_474.0];
    let lla = [4.36, 50.8, 100.0];
    let xyz_delay =
        tropo_zwd_delay_xyz(options, &sat_xyz, &receiver_xyz, |_| lla).expect("ZWD XYZ");
    let mut bad_profile = profile;
    bad_profile.wet_scale_height_m = 0.0;
    let bad_zenith = tropo_zenith(TropoModel::ZwdAltitudeScaled(bad_profile), receiver, met)
        .expect_err("zero scale height is refused");
    let bad_day = ZwdEpoch::new(0, 367).expect_err("day 367 is refused");
    json!({
        "profile": {
            "clamp": [hex(-200.0), hex(5_000.0)],
            "sea_level_zenith_wet_delay_m": hex(0.31),
            "wet_scale_height_m": hex(2_450.0),
        },
        "met": [hex(900.0), hex(280.0), hex(0.6)],
        "zenith": zenith,
        "mapping_epoch_unix_us": 1_710_072_000_000_000_i64,
        "vmf1": [hex(vmf1.dry), hex(vmf1.wet)],
        "niell": [hex(niell.dry), hex(niell.wet)],
        "xyz_delay_m": hex(xyz_delay),
        "bad_profile_message": bad_zenith.to_string(),
        "bad_day_message": bad_day.to_string(),
    })
}

fn diagonal(diagonal: [f64; 6]) -> Covariance6 {
    Covariance6::try_from_matrix(std::array::from_fn(|row| {
        std::array::from_fn(|col| if row == col { diagonal[row] } else { 0.0 })
    }))
    .expect("covariance")
}

fn explicit_options(rel_tol: f64, initial_step: f64) -> IntegratorOptions {
    let mut options = IntegratorOptions::default();
    options.method = None;
    options.rel_tol = rel_tol;
    options.initial_step = initial_step;
    options
}

/// Covariance transport with an explicit Dormand-Prince 5(4), with default and
/// non-default tolerances, beside the automatic method.
fn covariance_integrator() -> Value {
    let run = |kind: IntegratorKind, options: IntegratorOptions| {
        let mut config =
            sidereon::propagator::PropagationConfig::new(0.0, [7000.0, 0.0, 0.0], [0.0, 7.5, 1.0]);
        config.force_model = PropagationForceModel::TwoBodyJ2;
        config.mu_km3_s2 = None;
        config.integrator = kind;
        config.options = options;
        config.drag = None;
        let mut propagation = CovariancePropagationOptions::default();
        propagation.process_noise = ProcessNoise::default();
        propagation.output_frame = CovarianceFrame::Inertial;
        let initial = LabeledCovariance6 {
            covariance: diagonal([1e-6, 2e-6, 3e-6, 1e-10, 2e-10, 3e-10]),
            frame: CovarianceFrame::Inertial,
        };
        let ephemeris = config
            .to_propagator()
            .propagate_covariance(initial, &[0.0, 60.0, 120.0], &propagation)
            .expect("covariance transport");
        let node = ephemeris.nodes().last().expect("node");
        (node.state.position_array(), *node.covariance.as_matrix())
    };
    let automatic = run(IntegratorKind::Dp54, IntegratorOptions::default());
    let dp54 = run(IntegratorKind::Dp54, explicit_options(1e-12, 60.0));
    let tuned = run(IntegratorKind::Dp54, explicit_options(1e-10, 10.0));
    let position_change_km = (0..3)
        .map(|axis| (dp54.0[axis] - automatic.0[axis]).abs())
        .fold(0.0, f64::max);
    let covariance_change = (0..6)
        .map(|axis| {
            ((dp54.1[axis][axis] - automatic.1[axis][axis]) / automatic.1[axis][axis]).abs()
        })
        .fold(0.0, f64::max);
    eprintln!(
        "covariance transport, explicit DP54 against the automatic method at 120 s: \
         position {position_change_km:e} km, covariance diagonal relative {covariance_change:e}"
    );
    let matrix = |m: &[[f64; 6]; 6]| m.iter().map(|row| hexes(row)).collect::<Vec<_>>();
    json!({
        "dp54_position_km": hexes(&dp54.0),
        "dp54_covariance": matrix(&dp54.1),
        "tuned_position_km": hexes(&tuned.0),
        "tuned_covariance": matrix(&tuned.1),
        "automatic_position_km": hexes(&automatic.0),
        "position_change_km": hex(position_change_km),
        "covariance_relative_change": hex(covariance_change),
    })
}

fn conjunction_json(conjunction: &TcaConjunction) -> Value {
    let collision = conjunction.collision_probability;
    json!({
        "tca_s": hex(conjunction.candidate.tca_seconds_since_window_start),
        "miss_km": hex(conjunction.candidate.miss_distance_km),
        "collision": [hex(collision.pc), hex(collision.miss_km), hex(collision.sigma_x_km), hex(collision.sigma_z_km)],
    })
}

/// TCA covariance transport with custom J2 constants and an explicit
/// Dormand-Prince 5(4).
fn tca_transport() -> Value {
    let line1 = "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993";
    let primary2 = "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106";
    let secondary2 = "2 25544  51.6414 100.0000 0003435 262.6267 010.0000 15.54005638121103";
    let covariance = diagonal([1.0e-6, 1.2e-6, 1.4e-6, 1.0e-10, 1.1e-10, 1.2e-10]);
    let mut force = ForceModelKind::two_body_j2();
    if let ForceModelKind::TwoBodyJ2 { re_km, j2, .. } = &mut force {
        *re_km = 6_378.0;
        *j2 = 1.1e-3;
    }
    let start = JulianDate(2458303.0, 0.30);
    let end = JulianDate(2458303.0, 0.40);
    let pairwise = |force: ForceModelKind, options: IntegratorOptions| {
        find_tca_conjunctions_with_propagated_covariance_from_tles(
            TcaTle::new(line1, primary2),
            TcaTle::new(line1, secondary2),
            start,
            end,
            TcaFinderOptions::default(),
            TcaPropagatedCovariancePcOptions::new(
                0.02,
                PcMethod::FosterEqualArea,
                covariance,
                covariance,
            )
            .with_covariance_propagator(force, IntegratorKind::Dp54, options)
            .with_process_noise(ProcessNoise::default()),
        )
        .expect("TCA conjunctions")
    };
    let dp54 = pairwise(ForceModelKind::two_body_j2(), explicit_options(1e-12, 60.0));
    let custom = pairwise(force, explicit_options(1e-10, 10.0));
    let automatic = pairwise(ForceModelKind::two_body_j2(), IntegratorOptions::default());
    let sigma_change = |pick: fn(&TcaConjunction) -> f64| {
        ((pick(&dp54[0]) - pick(&automatic[0])) / pick(&automatic[0])).abs()
    };
    let sigma_x_change = sigma_change(|c| c.collision_probability.sigma_x_km);
    let sigma_z_change = sigma_change(|c| c.collision_probability.sigma_z_km);
    eprintln!(
        "TCA encounter-plane sigmas, explicit DP54 against the automatic method: \
         x {sigma_x_change:e}, z {sigma_z_change:e} relative"
    );
    let hits = screen_tca_conjunctions_with_propagated_covariance_from_tle_catalog_serial(
        TcaTleWithCovariance::new(line1, primary2, covariance),
        &[TcaTleWithCovariance::new(line1, secondary2, covariance)],
        TcaWindow::new(start, end),
        3000.0,
        TcaFinderOptions::default(),
        TcaPropagatedCovarianceOptions::new(0.02, PcMethod::FosterEqualArea)
            .with_covariance_propagator(force, IntegratorKind::Dp54, explicit_options(1e-10, 10.0))
            .with_process_noise(ProcessNoise::default()),
    )
    .expect("TCA screening");
    json!({
        "dp54_count": dp54.len(),
        "dp54_first": conjunction_json(&dp54[0]),
        "custom_count": custom.len(),
        "custom_first": conjunction_json(&custom[0]),
        "screen_count": hits.len(),
        "screen_first_pc": hex(hits[0].conjunction.collision_probability.pc),
        "sigma_x_relative_change": hex(sigma_x_change),
        "sigma_z_relative_change": hex(sigma_z_change),
    })
}

/// Reentry under J2 gravity with a custom gravitational parameter and an
/// explicit Dormand-Prince 5(4) with its own tolerances and steps.
fn decay() -> Value {
    let drag = DragParameters::from_bc_factor_m2_kg(
        0.8,
        SpaceWeather::default(),
        DragForce::DEFAULT_REENTRY_ALTITUDE_KM,
    )
    .expect("drag");
    let mut options = IntegratorOptions::default();
    options.method = None;
    options.abs_tol = 1.0e-8;
    options.rel_tol = 1.0e-10;
    options.initial_step = 5.0;
    options.min_step = 1.0e-6;
    options.max_step = 30.0;
    options.max_steps = 200_000;
    let config = DecayConfig::new(drag)
        .with_force_model(PropagationForceModel::TwoBodyJ2)
        .with_mu_km3_s2(Some(398_600.441_8))
        .with_integrator(IntegratorKind::Dp54)
        .with_options(options)
        .with_scan_step_s(60.0)
        .with_crossing_tolerance_s(2.0)
        .with_max_duration_s(20_000.0)
        .with_max_scan_samples(2_000);
    let initial =
        sidereon_core::astro::state::CartesianState::new(0.0, [6_520.0, 0.0, 0.0], [0.0, 7.8, 0.0]);
    let estimate = estimate_decay(initial, &config).expect("decay");
    json!({
        "time_to_decay_s": hex(estimate.time_to_decay_s),
        "reentry_position_km": hexes(&estimate.reentry_state.position_array()),
        "reentry_velocity_km_s": hexes(&estimate.reentry_state.velocity_array()),
        "reentry_altitude_km": hex(estimate.reentry_altitude_km),
    })
}

/// Observable predictions with the engine's default options (light time and
/// Sagnac on), beside the light-time-off result the 4.6.0 default gave.
fn predict_default(core: &Path) -> Value {
    let source = load_sp3(core, VEL_SP3);
    let t_rx = source.epochs_j2000_seconds()[20];
    let receiver = [4_484_127.99232578, 550_581.68657014, 4_487_560.54090027];
    let satellite = GnssSatelliteId::from_str("G10").expect("satellite");
    let default = predict(
        &source,
        satellite,
        receiver,
        t_rx,
        PredictOptions::default(),
    )
    .expect("predict");
    let mut geometric = PredictOptions::default();
    geometric.light_time = false;
    let off = predict(&source, satellite, receiver, t_rx, geometric).expect("predict");
    eprintln!(
        "observe G10 at epoch 20: light time on minus off {:e} m",
        default.geometric_range_m - off.geometric_range_m
    );
    let largest_change_m = (1..=32)
        .filter_map(|prn| {
            let satellite = GnssSatelliteId::from_str(&format!("G{prn:02}")).ok()?;
            let on = predict(
                &source,
                satellite,
                receiver,
                t_rx,
                PredictOptions::default(),
            )
            .ok()?;
            let off = predict(&source, satellite, receiver, t_rx, geometric).ok()?;
            (on.elevation_deg > 0.0).then(|| (on.geometric_range_m - off.geometric_range_m).abs())
        })
        .fold(0.0, f64::max);
    eprintln!("observe, GPS above the horizon at epoch 20: largest light-time change {largest_change_m:e} m");
    let nav = BroadcastEphemeris::from_nav(
        &std::fs::read_to_string(core.join("nav/ESBC00DNK_R_20201770000_01D_MN.rnx"))
            .expect("read NAV fixture"),
    )
    .expect("parse NAV fixture");
    let nav_t_rx = j2000_seconds(2020, 6, 25, 12, 0, 0.0);
    let nav_receiver = [3_513_000.0, 778_000.0, 5_248_000.0];
    let (nav_satellite, nav_default) = (1..=32)
        .find_map(|prn| {
            let satellite = GnssSatelliteId::from_str(&format!("G{prn:02}")).ok()?;
            predict(
                &nav,
                satellite,
                nav_receiver,
                nav_t_rx,
                PredictOptions::default(),
            )
            .ok()
            .map(|predicted| (satellite, predicted))
        })
        .expect("a broadcast GPS prediction");
    json!({
        "satellite": "G10",
        "t_rx_j2000_s": hex(t_rx),
        "receiver_ecef_m": hexes(&receiver),
        "geometric_range_m": hex(default.geometric_range_m),
        "range_rate_m_s": hex(default.range_rate_m_s),
        "transmit_offset_us": default.transmit_offset_us,
        "sat_pos_ecef_m": hexes(&default.sat_pos_ecef_m),
        "light_time_off_range_m": hex(off.geometric_range_m),
        "light_time_off_transmit_offset_us": off.transmit_offset_us,
        "broadcast": {
            "satellite": nav_satellite.to_string(),
            "t_rx_j2000_s": hex(nav_t_rx),
            "receiver_ecef_m": hexes(&nav_receiver),
            "geometric_range_m": hex(nav_default.geometric_range_m),
            "transmit_offset_us": nav_default.transmit_offset_us,
        },
    })
}

/// Precise-orbit fits with a changed trust-region tolerance, an explicit
/// Dormand-Prince 5(4), custom geometry thresholds, and a propagation context
/// whose DE ephemeris does not cover the fit epoch.
fn orbit_fit(core: &Path, fixtures: &Path) -> Value {
    let source = Sp3::parse(
        &std::fs::read(fixtures.join("sp3/IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3"))
            .expect("read orbit product"),
    )
    .expect("parse orbit product");
    let base = || {
        let mut options = OrbitFitOptions::default();
        options.force_model = ForceModelKind::two_body();
        options.integrator = IntegratorKind::Dp54;
        options.integrator_options.abs_tol = 1.0e-9;
        options.integrator_options.rel_tol = 1.0e-12;
        options.integrator_options.initial_step = 60.0;
        options.integrator_options.min_step = 1.0e-6;
        options.integrator_options.max_step = 3600.0;
        options.integrator_options.max_steps = 200_000;
        options.min_ledger_samples = 3;
        options
    };
    let satellite = GnssSatelliteId::from_str("G01").expect("satellite");
    let fit = |options: &OrbitFitOptions| {
        fit_sp3_ecef_precise_orbit(
            &source,
            satellite,
            &TdbEarthOrientationProvider::new(),
            options,
        )
    };
    let summary = |options: &OrbitFitOptions| {
        let report = fit(options).expect("orbit fit");
        let solution = &report.fits[&satellite];
        json!({
            "fit_rms_3d_m": hex(solution.fit_rms_3d_m),
            "iterations": solution.iterations,
            "tier": format!("{:?}", solution.geometry_quality.tier),
            "ledger_rms_3d_m": hex(report.ledger.per_sat[&satellite].rms_3d_m),
        })
    };
    let mut tolerance = base();
    tolerance.solver_options.gtol = 1.0e-10;
    let mut dp54 = base();
    dp54.integrator_options.method = Some(IntegrationMethod::DormandPrince54);
    let mut thresholds = base();
    thresholds.geometry_thresholds = GeometryQualityThresholds {
        cond_cutoff: 10.0,
        gdop_cutoff: 0.5,
    };
    let de = DeEphemeris::load(core.join("bodies/de440/lnxp1990.440")).expect("DE ephemeris");
    let mut context = base();
    context.force_model = ForceModelKind::earth_phase_a(None);
    context.propagation_context = PropagationContext::default().with_de_ephemeris(Arc::new(de));
    let context_error = fit(&context).expect_err("the DE ephemeris does not cover the fit epoch");
    json!({
        "default": summary(&base()),
        "gtol": summary(&tolerance),
        "dp54": summary(&dp54),
        "thresholds": summary(&thresholds),
        "context_error": context_error.to_string(),
    })
}

/// A loose EKF filter with a deterministic IMU bias and scale/misalignment
/// calibration: `ImuSpec::mems()`, the unit 15-state filter at the WGS84
/// equator, four rate samples at 0.1 s steps, then one position and velocity
/// fix. The same steps with the default model give different bits.
fn imu_model() -> Value {
    const A_M: f64 = 6_378_137.0;
    let bias = ImuBias {
        accel_mps2: [0.012, -0.021, 0.034],
        gyro_rps: [1.5e-4, -2.5e-4, 3.5e-4],
    };
    let calibration = ImuCalibration {
        accel_scale_misalignment: [
            [1.2e-4, 2.0e-4, -1.0e-4],
            [3.0e-4, -2.2e-4, 1.0e-4],
            [-2.0e-4, 1.0e-4, 3.2e-4],
        ],
        gyro_scale_misalignment: [
            [-5.0e-5, 1.0e-4, 2.0e-5],
            [-1.0e-4, 6.0e-5, -3.0e-5],
            [4.0e-5, 2.0e-5, -7.0e-5],
        ],
    };
    let model = ImuErrorModel { bias, calibration };
    let run = |model: ImuErrorModel| {
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let nav = NavState::new(0.0, [A_M, 0.0, 0.0], [0.0; 3], identity)
            .and_then(|state| state.with_biases([0.0; 3], [0.0; 3]))
            .expect("nav state");
        let state = InsFilterState::from_diagonal(nav, ErrorStateLayout::Fifteen, &[1.0; 15])
            .expect("filter state");
        let mut config = InertialFilterConfig::new(ImuSpec::mems()).expect("filter config");
        config.imu_model = model;
        config.validate().expect("filter config");
        let mut filter = InertialFilter::with_config(state, config).expect("filter");
        for t_j2000_s in [0.1, 0.2, 0.3, 0.4] {
            filter
                .propagate(ImuSample::rate(
                    t_j2000_s,
                    [9.79, 0.02, -0.01],
                    [1.0e-3, -2.0e-3, 5.0e-4],
                ))
                .expect("propagate");
        }
        let mut identity6 = vec![vec![0.0; 6]; 6];
        for (index, row) in identity6.iter_mut().enumerate() {
            row[index] = 1.0;
        }
        let fix = GnssFixMeasurement::position_velocity(
            0.4,
            [A_M + 1.0, 2.0, -3.0],
            [0.4, -0.2, 0.1],
            identity6,
            8,
        )
        .expect("fix");
        let update = filter.update_loose(&fix).expect("loose update");
        (update, filter.state().clone())
    };
    let block = |update: &FusionUpdate, state: &InsFilterState| {
        let covariance_diagonal: Vec<f64> = (0..state.covariance.len())
            .map(|index| state.covariance[index][index])
            .collect();
        json!({
            "applied": update.applied,
            "nis": hex(update.nis),
            "rows": update.rows,
            "position_ecef_m": hexes(&state.nominal.position_ecef_m),
            "velocity_ecef_mps": hexes(&state.nominal.velocity_ecef_mps),
            "attitude_body_to_ecef": hexes(&state.nominal.attitude_body_to_ecef.concat()),
            "accel_bias_mps2": hexes(&state.nominal.accel_bias_mps2),
            "gyro_bias_rps": hexes(&state.nominal.gyro_bias_rps),
            "covariance_diagonal": hexes(&covariance_diagonal),
        })
    };
    let (update, state) = run(model);
    let (default_update, default_state) = run(ImuErrorModel::default());
    assert_ne!(
        state.nominal.position_ecef_m, default_state.nominal.position_ecef_m,
        "the IMU model changes the filter position"
    );
    json!({
        "bias_accel_mps2": hexes(&bias.accel_mps2),
        "bias_gyro_rps": hexes(&bias.gyro_rps),
        "accel_scale_misalignment": hexes(&calibration.accel_scale_misalignment.concat()),
        "gyro_scale_misalignment": hexes(&calibration.gyro_scale_misalignment.concat()),
        "calibrated": block(&update, &state),
        "default": block(&default_update, &default_state),
    })
}

/// SP3 continuity with an explicit earth-fixed speed bound on the daily
/// CODE MGEX product, residual check off. The bound is the fourth-largest
/// implied speed of any adjacent pair, so the gate flags the three fastest
/// pairs, where the GNSS MEO class bound flags none and the window around the
/// first flagged pair is accepted. Non-finite and negative bounds give the
/// engine's `ContinuityOptionsError`.
fn continuity_speed_bound(core: &Path) -> Value {
    let product = Sp3::parse(
        &std::fs::read(core.join("sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3"))
            .expect("read SP3 fixture"),
    )
    .expect("parse SP3 fixture");
    let samples = product.precise_ephemeris_samples();
    let run = |bound: SpeedBound| {
        check_continuity(
            &samples,
            &ContinuityOptions::new(Some(bound), None).expect("continuity options"),
        )
        .expect("continuity check")
    };
    let speed_defects = |defects: &[ContinuityDefect]| -> Vec<(String, f64, f64, f64, f64)> {
        defects
            .iter()
            .filter_map(|defect| match defect {
                ContinuityDefect::SpeedBound {
                    sat,
                    from_j2000_s,
                    to_j2000_s,
                    implied_speed_m_s,
                    bound_m_s,
                    ..
                } => Some((
                    sat.to_string(),
                    *from_j2000_s,
                    *to_j2000_s,
                    *implied_speed_m_s,
                    *bound_m_s,
                )),
                _ => None,
            })
            .collect()
    };
    let every_pair = run(SpeedBound::ExplicitMaxSpeed(0.0));
    let mut speeds: Vec<f64> = speed_defects(&every_pair.defects)
        .into_iter()
        .map(|defect| defect.3)
        .collect();
    speeds.sort_by(|a, b| b.total_cmp(a));
    let bound_m_s = speeds[3];
    let explicit = run(SpeedBound::ExplicitMaxSpeed(bound_m_s));
    let class = run(SpeedBound::OrbitClass(OrbitClass::MeoGnss));
    let flagged = speed_defects(&explicit.defects);
    assert_eq!(flagged.len(), explicit.defects.len(), "speed findings only");
    assert!(class.defects.is_empty(), "the class bound flags no pair");
    let stencil = StencilExtent::for_sp3(&product).expect("stencil");
    let window = EpochWindow::new(flagged[0].1, flagged[0].2).expect("window");
    let decision = |decision: WindowContinuityDecision| match decision {
        WindowContinuityDecision::Accept => "accept",
        WindowContinuityDecision::Refuse => "refuse",
    };
    let explicit_decision = decision(explicit.verdict_for_window(window, stencil).decision);
    let class_decision = decision(class.verdict_for_window(window, stencil).decision);
    assert_ne!(
        explicit_decision, class_decision,
        "the bound changes the verdict"
    );
    let refusal = |value: f64| {
        let error = ContinuityOptions::new(Some(SpeedBound::ExplicitMaxSpeed(value)), None)
            .expect_err("refused speed bound");
        json!({
            "field": error.field,
            "value": format!("{:?}", error.value),
            "reason": format!("{:?}", error.reason),
            "message": error.to_string(),
        })
    };
    json!({
        "bound_m_s": hex(bound_m_s),
        "pairs_checked": explicit.pairs_checked,
        "every_pair_defects": every_pair.defects.len(),
        "defects": flagged
            .iter()
            .map(|(satellite, from_s, to_s, speed_m_s, bound)| json!({
                "satellite": satellite,
                "from_j2000_s": hex(*from_s),
                "to_j2000_s": hex(*to_s),
                "implied_speed_m_s": hex(*speed_m_s),
                "bound_m_s": hex(*bound),
            }))
            .collect::<Vec<_>>(),
        "window": [hex(flagged[0].1), hex(flagged[0].2)],
        "explicit_decision": explicit_decision,
        "class_decision": class_decision,
        "refusals": {
            "nan": refusal(f64::NAN),
            "infinity": refusal(f64::INFINITY),
            "negative": refusal(-1.0),
        },
    })
}

/// NRLMSISE-00 neutral-atmosphere evaluations with daily Ap and 3-hour Ap
/// histories (quiet, storm, differing from daily Ap, and from a CelesTrak
/// space-weather table).
fn atmosphere_ap_history(core: &Path) -> Value {
    let pack = |out: sidereon_core::astro::atmosphere::NrlmsiseOutput| {
        json!({
            "density_kg_m3": hex(out.density()),
            "temperature_k": hex(out.temperature_alt()),
        })
    };
    let mut switches = Flags::metric().switches;
    switches[9] = -1;
    let history_flags = Flags::new(switches);

    let eval_daily = |input: NrlmsiseInput, lst: Option<f64>| {
        nrlmsise00_with_lst(&input, lst).expect("nrlmsise00 daily")
    };
    let eval_history = |mut input: NrlmsiseInput, lst: Option<f64>, ap_array: ApArray| {
        input.lst = lst.unwrap_or_else(|| local_solar_time(input.sec, input.g_long));
        input.ap_array = Some(ap_array);
        gtd7d(&input, &history_flags).expect("nrlmsise00 ap_array")
    };

    let base = NrlmsiseInput {
        year: 2003,
        doy: 172,
        sec: 29_000.0,
        alt: 400.0,
        g_lat: 60.0,
        g_long: -70.0,
        lst: 0.0,
        f107a: 150.0,
        f107: 150.0,
        ap: 4.0,
        ap_array: None,
    };
    let explicit_lst = 16.0_f64;
    let quiet_ap: ApArray = [6.0, 5.0, 4.0, 7.0, 9.0, 6.0, 5.0];
    let storm_ap: ApArray = [150.0, 200.0, 180.0, 120.0, 80.0, 45.0, 20.0];
    let differs_ap: ApArray = [4.0, 150.0, 80.0, 40.0, 20.0, 12.0, 8.0];

    let daily_explicit = eval_daily(base, Some(explicit_lst));
    let daily_derived = eval_daily(base, None);
    let quiet_explicit = eval_history(base, Some(explicit_lst), quiet_ap);
    let quiet_derived = eval_history(base, None, quiet_ap);
    let storm_explicit = eval_history(base, Some(explicit_lst), storm_ap);
    let storm_derived = eval_history(base, None, storm_ap);
    let differs_derived = eval_history(base, None, differs_ap);

    assert_ne!(
        quiet_derived.density().to_bits(),
        daily_derived.density().to_bits(),
        "quiet 3-hour history must differ from ap=4 daily baseline"
    );

    assert_ne!(
        storm_derived.density().to_bits(),
        quiet_derived.density().to_bits(),
        "storm history must differ from quiet history"
    );
    assert_ne!(
        differs_derived.density().to_bits(),
        daily_derived.density().to_bits(),
        "3-hour history must differ from daily Ap"
    );

    let weather = sidereon_core::astro::space_weather::parse(
        &std::fs::read(core.join("space_weather/SW-All-20260702-trim.csv"))
            .expect("read space weather fixture"),
    )
    .expect("parse space weather fixture")
    .value;
    // 2003-10-30 12:00:00 UTC (Halloween storm, all bins observed).
    let epoch_j2000_s = 1398.0 * 86_400.0;
    let sw = weather
        .space_weather_at(epoch_j2000_s)
        .expect("space weather at epoch");
    let table_ap = weather
        .ap_array_at(epoch_j2000_s)
        .expect("ap array at epoch");
    let table_input = NrlmsiseInput {
        year: 2003,
        doy: 303,
        sec: 43_200.0,
        alt: 400.0,
        g_lat: 45.0,
        g_long: 15.0,
        lst: 0.0,
        f107a: sw.f107a,
        f107: sw.f107,
        ap: sw.ap,
        ap_array: None,
    };
    // Below 62.5 km with a daily Ap above about 590, and over the pole where
    // the anomalous oxygen density is negative.
    let strong_low = eval_daily(
        NrlmsiseInput {
            alt: 50.0,
            ap: 700.0,
            ..base
        },
        Some(explicit_lst),
    );
    let polar = eval_daily(
        NrlmsiseInput {
            alt: 118.0,
            g_lat: 90.0,
            g_long: 0.0,
            ap: 275.0,
            ..base
        },
        Some(explicit_lst),
    );
    assert!(polar.d[8] < 0.0 && polar.density() > 0.0);
    let helium_boundary = eval_daily(NrlmsiseInput { alt: 200.0, ..base }, Some(explicit_lst));

    let table_daily = eval_daily(table_input, None);
    let table_history = eval_history(table_input, None, table_ap);
    assert_ne!(
        table_history.density().to_bits(),
        table_daily.density().to_bits(),
        "table Ap history must differ from table daily Ap"
    );

    json!({
        "quiet_ap": hexes(&quiet_ap),
        "storm_ap": hexes(&storm_ap),
        "differs_ap": hexes(&differs_ap),
        "daily_explicit_lst": pack(daily_explicit),
        "daily_derived_lst": pack(daily_derived),
        "quiet_explicit_lst": pack(quiet_explicit),
        "quiet_derived_lst": pack(quiet_derived),
        "storm_explicit_lst": pack(storm_explicit),
        "storm_derived_lst": pack(storm_derived),
        "differs_from_daily": pack(differs_derived),
        "strong_ap_50_km": pack(strong_low),
        "strong_ap_polar_118_km": pack(polar),
        "daily_200_km": pack(helium_boundary),
        "table_epoch_j2000_s": hex(epoch_j2000_s),
        "table_ap": hexes(&table_ap),
        "table_daily": pack(table_daily),
        "table_history": pack(table_history),
    })
}
