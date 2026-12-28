//! The defaults a signature shows are those of the engine.

use pyo3::prelude::*;
use pyo3::types::PyModule;

/// One line for every parameter whose `inspect.signature(object)` default is not
/// the expected value.
fn differences<'py>(
    module: &Bound<'py, PyModule>,
    path: &str,
    expected: &[(&str, PyObject)],
) -> Vec<String> {
    let mut found = Vec::new();
    let py = module.py();
    let object = path
        .split('.')
        .fold(module.clone().into_any(), |object, name| {
            object.getattr(name).expect("public name")
        });
    let parameters = py
        .import("inspect")
        .and_then(|inspect| inspect.call_method1("signature", (object,)))
        .and_then(|signature| signature.getattr("parameters"))
        .unwrap_or_else(|error| panic!("{path}: {error}"));
    for (parameter, value) in expected {
        let shown = parameters
            .get_item(parameter)
            .and_then(|parameter| parameter.getattr("default"))
            .unwrap_or_else(|error| panic!("{path}: {error}"));
        if !shown.eq(value).expect("comparable") {
            found.push(format!(
                "{path} shows {parameter}={shown}, the engine has {value}"
            ));
        }
    }
    found
}

#[test]
fn shown_defaults_are_the_engine_defaults() {
    Python::with_gil(|py| {
        let module = PyModule::new(py, "_sidereon").expect("module");
        crate::_sidereon(py, &module).expect("module contents");
        let object = |value: Bound<'_, PyAny>| value.unbind();
        let mut found: Vec<String> = Vec::new();
        macro_rules! defaults {
            ($($path:literal: $($name:ident = $value:expr),+;)+) => {$(
                found.extend(differences(&module, $path, &[$((
                    stringify!($name),
                    object($value.into_pyobject(py).expect("value").to_owned().into_any()),
                )),+]));
            )+};
        }
        defaults! {
            "IntegrityAllocation":
                p_emt = sidereon_core::araim::IntegrityAllocation::lpv_200().p_emt;
            "BodyObserveOptions":
                light_time = sidereon_core::astro::body_frames::BodyObserveOptions::default().light_time,
                deflection = sidereon_core::astro::body_frames::BodyObserveOptions::default().deflection,
                aberration = sidereon_core::astro::body_frames::BodyObserveOptions::default().aberration;
            "ObserveOptions":
                deflection = sidereon_core::astro::bodies::ObserveOptions::default().deflection,
                aberration = sidereon_core::astro::bodies::ObserveOptions::default().aberration;
            "propagate_covariance":
                abs_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().abs_tol,
                rel_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().rel_tol,
                initial_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().initial_step,
                min_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().min_step,
                max_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_step,
                max_steps = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_steps;
            "FinalsConversionOptions":
                prefer_bulletin_b = sidereon_core::astro::time::eop::FinalsConversionOptions::default().prefer_bulletin_b,
                include_predictions = sidereon_core::astro::time::eop::FinalsConversionOptions::default().include_predictions;
            "C04ConversionOptions":
                use_pole_rates = sidereon_core::astro::time::eop::C04ConversionOptions::default().use_pole_rates;
            "sp3_clock_reference_offset":
                min_common = sidereon_core::ephemeris::MergeOptions::default().clock_min_common;
            "align_sp3_clock_reference":
                min_common = sidereon_core::ephemeris::MergeOptions::default().clock_min_common;
            "gnss_dop_series":
                elevation_mask_deg = sidereon_core::geometry::DopOptions::default().visibility.elevation_mask_deg,
                light_time = sidereon_core::geometry::DopOptions::default().light_time;
            "gnss_dop_at_epoch":
                elevation_mask_deg = sidereon_core::geometry::DopOptions::default().visibility.elevation_mask_deg,
                light_time = sidereon_core::geometry::DopOptions::default().light_time;
            "gnss_dop_series_uniform":
                elevation_mask_deg = sidereon_core::geometry::DopOptions::default().visibility.elevation_mask_deg,
                light_time = sidereon_core::geometry::DopOptions::default().light_time;
            "DragParameters.from_area_mass":
                cutoff_altitude_km = sidereon_core::astro::forces::DragForce::DEFAULT_REENTRY_ALTITUDE_KM;
            "DragParameters.from_bc_factor_m2_kg":
                cutoff_altitude_km = sidereon_core::astro::forces::DragForce::DEFAULT_REENTRY_ALTITUDE_KM;
            "DragParameters.from_ballistic_coefficient":
                cutoff_altitude_km = sidereon_core::astro::forces::DragForce::DEFAULT_REENTRY_ALTITUDE_KM;
            "DragForce.from_area_mass":
                cutoff_altitude_km = sidereon_core::astro::forces::DragForce::DEFAULT_REENTRY_ALTITUDE_KM;
            "DragForce.from_bc_factor_m2_kg":
                cutoff_altitude_km = sidereon_core::astro::forces::DragForce::DEFAULT_REENTRY_ALTITUDE_KM;
            "DragForce.from_ballistic_coefficient":
                cutoff_altitude_km = sidereon_core::astro::forces::DragForce::DEFAULT_REENTRY_ALTITUDE_KM;
            "estimate_decay":
                reentry_altitude_km = sidereon_core::astro::propagator::DecayConfig::DEFAULT_REENTRY_ALTITUDE_KM,
                scan_step_s = sidereon_core::astro::propagator::DecayConfig::DEFAULT_SCAN_STEP_S,
                crossing_tolerance_s = sidereon_core::astro::propagator::DecayConfig::DEFAULT_CROSSING_TOLERANCE_S,
                max_duration_s = sidereon_core::astro::propagator::DecayConfig::DEFAULT_MAX_DURATION_S,
                max_scan_samples = sidereon_core::astro::propagator::DecayConfig::DEFAULT_MAX_SCAN_SAMPLES,
                abs_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().abs_tol,
                rel_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().rel_tol,
                initial_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().initial_step,
                min_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().min_step,
                max_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_step,
                max_steps = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_steps,
                dense_output = sidereon_core::astro::propagator::api::IntegratorOptions::default().dense_output;
            "estimate_decay_with_context":
                reentry_altitude_km = sidereon_core::astro::propagator::DecayConfig::DEFAULT_REENTRY_ALTITUDE_KM,
                scan_step_s = sidereon_core::astro::propagator::DecayConfig::DEFAULT_SCAN_STEP_S,
                crossing_tolerance_s = sidereon_core::astro::propagator::DecayConfig::DEFAULT_CROSSING_TOLERANCE_S,
                max_duration_s = sidereon_core::astro::propagator::DecayConfig::DEFAULT_MAX_DURATION_S,
                max_scan_samples = sidereon_core::astro::propagator::DecayConfig::DEFAULT_MAX_SCAN_SAMPLES,
                abs_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().abs_tol,
                rel_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().rel_tol,
                initial_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().initial_step,
                min_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().min_step,
                max_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_step,
                max_steps = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_steps,
                dense_output = sidereon_core::astro::propagator::api::IntegratorOptions::default().dense_output;
            "estimate_decay_with_source_and_context":
                reentry_altitude_km = sidereon_core::astro::propagator::DecayConfig::DEFAULT_REENTRY_ALTITUDE_KM,
                scan_step_s = sidereon_core::astro::propagator::DecayConfig::DEFAULT_SCAN_STEP_S,
                crossing_tolerance_s = sidereon_core::astro::propagator::DecayConfig::DEFAULT_CROSSING_TOLERANCE_S,
                max_duration_s = sidereon_core::astro::propagator::DecayConfig::DEFAULT_MAX_DURATION_S,
                max_scan_samples = sidereon_core::astro::propagator::DecayConfig::DEFAULT_MAX_SCAN_SAMPLES,
                abs_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().abs_tol,
                rel_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().rel_tol,
                initial_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().initial_step,
                min_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().min_step,
                max_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_step,
                max_steps = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_steps,
                dense_output = sidereon_core::astro::propagator::api::IntegratorOptions::default().dense_output;
            "UnscentedTransformOptions":
                alpha = sidereon_core::fusion::UnscentedTransformOptions::default().alpha,
                beta = sidereon_core::fusion::UnscentedTransformOptions::default().beta,
                kappa = sidereon_core::fusion::UnscentedTransformOptions::default().kappa;
            "GnssFixStatusWeighting":
                single_sigma_multiplier = sidereon_core::fusion::GnssFixStatusWeighting::default().single_sigma_multiplier,
                float_sigma_multiplier = sidereon_core::fusion::GnssFixStatusWeighting::default().float_sigma_multiplier,
                fixed_sigma_multiplier = sidereon_core::fusion::GnssFixStatusWeighting::default().fixed_sigma_multiplier;
            "TightCouplingConfig":
                light_time = sidereon_core::fusion::TightCouplingConfig::default().light_time,
                sagnac = sidereon_core::fusion::TightCouplingConfig::default().sagnac,
                initial_clock_bias_variance_m2 = sidereon_core::fusion::TightCouplingConfig::default().initial_clock_bias_variance_m2,
                initial_clock_drift_variance_m2_s2 = sidereon_core::fusion::TightCouplingConfig::default().initial_clock_drift_variance_m2_s2,
                clock_bias_random_walk_m2_s = sidereon_core::fusion::TightCouplingConfig::default().clock_bias_random_walk_m2_s,
                clock_drift_random_walk_m2_s3 = sidereon_core::fusion::TightCouplingConfig::default().clock_drift_random_walk_m2_s3;
            "TimeSyncHistoryConfig":
                imu_capacity = sidereon_core::fusion::TimeSyncHistoryConfig::default().imu_capacity,
                checkpoint_capacity = sidereon_core::fusion::TimeSyncHistoryConfig::default().checkpoint_capacity;
            "GeodesicPolygonOptions":
                reverse = sidereon_core::geodesic::GeodesicPolygonOptions::default().reverse,
                signed = sidereon_core::geodesic::GeodesicPolygonOptions::default().signed;
            "MidasOptions":
                dominant_period_years = sidereon_core::geodetic_time_series::MidasOptions::default().dominant_period_years,
                period_tolerance_years = sidereon_core::geodetic_time_series::MidasOptions::default().period_tolerance_years,
                min_pairs = sidereon_core::geodetic_time_series::MidasOptions::default().min_pairs;
            "TrajectoryModel":
                include_annual = sidereon_core::geodetic_time_series::TrajectoryModel::default().include_annual,
                include_semiannual = sidereon_core::geodetic_time_series::TrajectoryModel::default().include_semiannual;
            "TrajectoryFitOptions":
                f_scale_m = sidereon_core::geodetic_time_series::TrajectoryFitOptions::default().f_scale_m;
            "StepDetectionOptions":
                window_years = sidereon_core::geodetic_time_series::StepDetectionOptions::default().window_years,
                score_threshold = sidereon_core::geodetic_time_series::StepDetectionOptions::default().score_threshold,
                min_offset_m = sidereon_core::geodetic_time_series::StepDetectionOptions::default().min_offset_m,
                min_samples_each_side = sidereon_core::geodetic_time_series::StepDetectionOptions::default().min_samples_each_side,
                min_separation_years = sidereon_core::geodetic_time_series::StepDetectionOptions::default().min_separation_years;
            "GeometryQualityThresholds":
                cond_cutoff = sidereon_core::geometry_quality::GeometryQualityThresholds::default().cond_cutoff,
                gdop_cutoff = sidereon_core::geometry_quality::GeometryQualityThresholds::default().gdop_cutoff;
            "AlmanacParseOptions":
                auto_detect_qzss_prns = sidereon_core::gnss_almanac::AlmanacParseOptions::default().auto_detect_qzss_prns,
                rollover_modulus = sidereon_core::gnss_almanac::AlmanacParseOptions::default().rollover_modulus;
            "AlmanacWriteOptions":
                week_modulo_1024 = sidereon_core::gnss_almanac::AlmanacWriteOptions::default().week_modulo_1024;
            "resolve_week_rollover":
                modulus = sidereon_core::gnss_almanac::AlmanacParseOptions::default().rollover_modulus;
            "lambda_ils_search":
                ratio_threshold = sidereon_core::rtk_filter::defaults::RATIO_THRESHOLD;
            "lambda_ils_search_with_options":
                ratio_threshold = sidereon_core::rtk_filter::defaults::RATIO_THRESHOLD;
            "bounded_ils_search":
                ratio_threshold = sidereon_core::rtk_filter::defaults::RATIO_THRESHOLD;
            "lsq_linear_bvls":
                tol = sidereon_core::astro::math::least_squares::BvlsOptions::default().tol;
            "write_gga":
                fix_quality = sidereon_core::ntrip::GgaPosition::default().fix_quality,
                num_satellites = sidereon_core::ntrip::GgaPosition::default().num_satellites,
                hdop = sidereon_core::ntrip::GgaPosition::default().hdop;
            "NmeaParseOptions":
                allow_proprietary = sidereon_core::nmea::NmeaParseOptions::default().allow_proprietary,
                require_checksum = sidereon_core::nmea::NmeaParseOptions::default().require_checksum;
            "GgaPosition":
                fix_quality = sidereon_core::ntrip::GgaPosition::default().fix_quality,
                num_satellites = sidereon_core::ntrip::GgaPosition::default().num_satellites,
                hdop = sidereon_core::ntrip::GgaPosition::default().hdop;
            "NtripConfig":
                port = sidereon_core::ntrip::NtripConfig::default().port;
            "PseudorangeVarianceOptions":
                a_m = sidereon_core::quality::PseudorangeVarianceOptions::default().a_m,
                b_m = sidereon_core::quality::PseudorangeVarianceOptions::default().b_m,
                cn0_scale_m2 = sidereon_core::quality::PseudorangeVarianceOptions::default().cn0_scale_m2;
            "CycleSlipOptions":
                gf_threshold_m = sidereon_core::carrier_phase::CycleSlipOptions::default().gf_threshold_m,
                mw_threshold_cycles = sidereon_core::carrier_phase::CycleSlipOptions::default().mw_threshold_cycles,
                min_arc_gap_s = sidereon_core::carrier_phase::CycleSlipOptions::default().min_arc_gap_s;
            "VelocitySolveOptions":
                light_time = sidereon_core::velocity::VelocitySolveOptions::default().light_time,
                sagnac = sidereon_core::velocity::VelocitySolveOptions::default().sagnac;
            "ReplicaOptions":
                sample_rate_hz = sidereon_core::signal::CorrelateOptions::default().sample_rate_hz;
            "CorrelateOptions":
                sample_rate_hz = sidereon_core::signal::CorrelateOptions::default().sample_rate_hz,
                doppler_hz = sidereon_core::signal::CorrelateOptions::default().doppler_hz,
                code_phase_chips = sidereon_core::signal::CorrelateOptions::default().code_phase_chips,
                code_doppler_hz = sidereon_core::signal::CorrelateOptions::default().code_doppler_hz;
            "AcquisitionOptions":
                sample_rate_hz = sidereon_core::signal::AcquisitionOptions::default().sample_rate_hz,
                doppler_min_hz = sidereon_core::signal::AcquisitionOptions::default().doppler_min_hz,
                doppler_max_hz = sidereon_core::signal::AcquisitionOptions::default().doppler_max_hz,
                doppler_step_hz = sidereon_core::signal::AcquisitionOptions::default().doppler_step_hz;
            "smooth_code":
                hatch_window_cap = sidereon_core::carrier_phase::DEFAULT_HATCH_WINDOW_CAP;
            "smooth_iono_free_code":
                hatch_window_cap = sidereon_core::carrier_phase::DEFAULT_HATCH_WINDOW_CAP;
            "observe":
                light_time = sidereon_core::observables::PredictOptions::default().light_time,
                sagnac = sidereon_core::observables::PredictOptions::default().sagnac,
                extrapolate = sidereon_core::observables::PredictOptions::default().extrapolate;
            "observe_broadcast":
                light_time = sidereon_core::observables::PredictOptions::default().light_time,
                sagnac = sidereon_core::observables::PredictOptions::default().sagnac;
            "predict_ranges":
                light_time = sidereon_core::observables::PredictOptions::default().light_time,
                sagnac = sidereon_core::observables::PredictOptions::default().sagnac,
                extrapolate = sidereon_core::observables::PredictOptions::default().extrapolate;
            "observe_batch":
                light_time = sidereon_core::observables::PredictOptions::default().light_time,
                sagnac = sidereon_core::observables::PredictOptions::default().sagnac,
                extrapolate = sidereon_core::observables::PredictOptions::default().extrapolate;
            "predict_with_media":
                light_time = sidereon_core::observables::PredictOptions::default().light_time,
                sagnac = sidereon_core::observables::PredictOptions::default().sagnac,
                extrapolate = sidereon_core::observables::PredictOptions::default().extrapolate;
            "predict_batch":
                light_time = sidereon_core::observables::PredictOptions::default().light_time,
                sagnac = sidereon_core::observables::PredictOptions::default().sagnac,
                extrapolate = sidereon_core::observables::PredictOptions::default().extrapolate;
            "predict_batch_with_media":
                light_time = sidereon_core::observables::PredictOptions::default().light_time,
                sagnac = sidereon_core::observables::PredictOptions::default().sagnac,
                extrapolate = sidereon_core::observables::PredictOptions::default().extrapolate;
            "OrbitFitOptions":
                abs_tol = sidereon_core::orbit_determination::OrbitFitOptions::default().integrator_options.abs_tol,
                rel_tol = sidereon_core::orbit_determination::OrbitFitOptions::default().integrator_options.rel_tol,
                initial_step_s = sidereon_core::orbit_determination::OrbitFitOptions::default().integrator_options.initial_step,
                min_step_s = sidereon_core::orbit_determination::OrbitFitOptions::default().integrator_options.min_step,
                max_step_s = sidereon_core::orbit_determination::OrbitFitOptions::default().integrator_options.max_step,
                max_steps = sidereon_core::orbit_determination::OrbitFitOptions::default().integrator_options.max_steps,
                min_ledger_samples = sidereon_core::orbit_determination::OrbitFitOptions::default().min_ledger_samples,
                dense_output = sidereon_core::orbit_determination::OrbitFitOptions::default().integrator_options.dense_output;
            "PppFloatOptions":
                max_iterations = sidereon_core::precise_positioning::defaults::MAX_ITERATIONS,
                position_tolerance_m = sidereon_core::precise_positioning::defaults::POSITION_TOLERANCE_M,
                clock_tolerance_m = sidereon_core::precise_positioning::defaults::CLOCK_TOLERANCE_M,
                ambiguity_tolerance_m = sidereon_core::precise_positioning::defaults::AMBIGUITY_TOLERANCE_M,
                ztd_tolerance_m = sidereon_core::precise_positioning::defaults::ZTD_TOLERANCE_M;
            "PppFixedAmbiguityOptions":
                ratio_threshold = sidereon_core::precise_positioning::defaults::RATIO_THRESHOLD;
            "PppCorrectionsOptions":
                solid_earth_tide = sidereon_core::ppp_corrections::PppCorrectionsOptions::new().solid_earth_tide,
                phase_windup = sidereon_core::ppp_corrections::PppCorrectionsOptions::new().phase_windup;
            "ppp_corrections":
                solid_earth_tide = sidereon_core::ppp_corrections::PppCorrectionsOptions::new().solid_earth_tide,
                phase_windup = sidereon_core::ppp_corrections::PppCorrectionsOptions::new().phase_windup;
            "ppp_corrections_with_validity_and_tide_constants":
                solid_earth_tide = sidereon_core::ppp_corrections::PppCorrectionsOptions::new().solid_earth_tide,
                phase_windup = sidereon_core::ppp_corrections::PppCorrectionsOptions::new().phase_windup;
            "PppCycleSlipConfig":
                melbourne_wubbena_threshold_cycles = sidereon_core::precise_positioning::CycleSlipConfig::default().melbourne_wubbena_threshold_cycles,
                geometry_free_threshold_m = sidereon_core::precise_positioning::CycleSlipConfig::default().geometry_free_threshold_m,
                minimum_arc_length = sidereon_core::precise_positioning::CycleSlipConfig::default().minimum_arc_length,
                running_statistic_k_factor = sidereon_core::precise_positioning::CycleSlipConfig::default().running_statistic_k_factor,
                maximum_gap_s = sidereon_core::precise_positioning::CycleSlipConfig::default().maximum_gap_s;
            "PppTecConfig":
                shell_height_m = sidereon_core::precise_positioning::TecConfig::default().shell_height_m,
                earth_radius_m = sidereon_core::precise_positioning::TecConfig::default().earth_radius_m;
            "PppRaimConfig":
                false_alarm_probability = sidereon_core::precise_positioning::RaimConfig::default().false_alarm_probability,
                missed_detection_probability = sidereon_core::precise_positioning::RaimConfig::default().missed_detection_probability,
                measurement_sigma_m = sidereon_core::precise_positioning::RaimConfig::default().measurement_sigma_m;
            "PppKinematicState":
                clock_m = sidereon_core::precise_positioning::KinematicState::default().clock_m,
                ztd_residual_m = sidereon_core::precise_positioning::KinematicState::default().ztd_residual_m;
            "Sp3MergeOptions":
                position_tolerance_m = sidereon_core::ephemeris::MergeOptions::default().position_tolerance_m,
                clock_tolerance_s = sidereon_core::ephemeris::MergeOptions::default().clock_tolerance_s,
                min_agree = sidereon_core::ephemeris::MergeOptions::default().min_agree,
                clock_min_common = sidereon_core::ephemeris::MergeOptions::default().clock_min_common;
            "TleFitMetadata":
                catalog_number = sidereon_core::astro::sgp4::TleMetadata::default().catalog_number,
                classification = sidereon_core::astro::sgp4::TleMetadata::default().classification,
                international_designator = sidereon_core::astro::sgp4::TleMetadata::default().international_designator,
                element_set_number = sidereon_core::astro::sgp4::TleMetadata::default().element_set_number,
                rev_at_epoch = sidereon_core::astro::sgp4::TleMetadata::default().rev_at_epoch,
                object_name = sidereon_core::astro::sgp4::TleMetadata::default().object_name;
            "fit_tle":
                fit_bstar = sidereon_core::astro::sgp4::FitConfig::default().fit_bstar,
                bstar_seed = sidereon_core::astro::sgp4::FitConfig::default().bstar_seed,
                use_velocity = sidereon_core::astro::sgp4::FitConfig::default().use_velocity,
                f_scale = sidereon_core::astro::sgp4::FitConfig::default().f_scale;
            "Tle.visibility_series":
                elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg;
            "Tle.find_passes":
                elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg;
            "Tle.find_exact_passes":
                elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg;
            "Tle.find_exact_passes_with_validity":
                elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg;
            "propagate_state":
                abs_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().abs_tol,
                rel_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().rel_tol,
                initial_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().initial_step,
                min_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().min_step,
                max_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_step,
                max_steps = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_steps;
            "visible_from_satellites":
                min_elevation_deg = sidereon_core::astro::passes::PassPredictionOptions::default().min_elevation_deg;
            "Constellation.visible":
                min_elevation_deg = sidereon_core::astro::passes::PassPredictionOptions::default().min_elevation_deg;
            "Constellation.passes":
                elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg;
            "Constellation.passes_detailed":
                elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg;
            "Constellation.exact_passes":
                elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg;
            "Constellation.exact_passes_detailed":
                elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg;
            "find_exact_passes":
                elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg;
            "find_exact_passes_with_validity":
                elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg;
            "find_exact_passes_batch":
                elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg;
            "find_exact_passes_batch_with_validity":
                elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg;
            "raim":
                p_fa = sidereon_core::quality::DEFAULT_P_FA;
            "raim_for_solution":
                p_fa = sidereon_core::quality::DEFAULT_P_FA;
            "qc_raim":
                p_fa = sidereon_core::quality::DEFAULT_P_FA;
            "qc_fde":
                p_fa = sidereon_core::quality::DEFAULT_P_FA,
                max_exclusion_rms_m = sidereon_core::quality::DEFAULT_FDE_MAX_EXCLUSION_RMS_M;
            "qc_fde_broadcast":
                p_fa = sidereon_core::quality::DEFAULT_P_FA,
                max_exclusion_rms_m = sidereon_core::quality::DEFAULT_FDE_MAX_EXCLUSION_RMS_M;
            "fde_broadcast":
                p_fa = sidereon_core::quality::DEFAULT_P_FA,
                max_exclusion_rms_m = sidereon_core::quality::DEFAULT_FDE_MAX_EXCLUSION_RMS_M;
            "solve_spp_robust_fde":
                p_fa = sidereon_core::quality::DEFAULT_P_FA,
                max_exclusion_rms_m = sidereon_core::quality::DEFAULT_FDE_MAX_EXCLUSION_RMS_M;
            "spp_robust_fde_driver":
                p_fa = sidereon_core::quality::DEFAULT_P_FA,
                max_exclusion_rms_m = sidereon_core::quality::DEFAULT_FDE_MAX_EXCLUSION_RMS_M;
            "qc_raim_fde_design":
                p_fa = sidereon_core::quality::DEFAULT_P_FA,
                max_exclusion_rms_m = sidereon_core::quality::DEFAULT_FDE_MAX_EXCLUSION_RMS_M;
            "observation_qc":
                gap_factor = sidereon_core::observation_qc::ObservationQcOptions::default().gap_factor,
                clock_jump_threshold_s = sidereon_core::observation_qc::ObservationQcOptions::default().clock_jump_threshold_s;
            "detect_clock_jumps":
                threshold_s = sidereon_core::observation_qc::ObservationQcOptions::default().clock_jump_threshold_s;
            "TecGrid.slant_tec_xyz":
                min_elevation_rad = sidereon_core::atmosphere::TecGridEvalOptions::l1(sidereon_core::atmosphere::TecGridEpoch::new(0, 0)).min_elevation_rad,
                earth_radius_m = sidereon_core::atmosphere::TecGridShellGeometry::default_shell().earth_radius_m,
                shell_height_m = sidereon_core::atmosphere::TecGridShellGeometry::default_shell().shell_height_m;
            "TecGrid.slant_delay_xyz":
                min_elevation_rad = sidereon_core::atmosphere::TecGridEvalOptions::l1(sidereon_core::atmosphere::TecGridEpoch::new(0, 0)).min_elevation_rad,
                earth_radius_m = sidereon_core::atmosphere::TecGridShellGeometry::default_shell().earth_radius_m,
                shell_height_m = sidereon_core::atmosphere::TecGridShellGeometry::default_shell().shell_height_m;
            "RinexRepairOptions":
                set_interval = sidereon_core::rinex::qc::RepairOptions::default().set_interval,
                set_time_of_last_obs = sidereon_core::rinex::qc::RepairOptions::default().set_time_of_last_obs,
                set_obs_counts = sidereon_core::rinex::qc::RepairOptions::default().set_obs_counts,
                drop_empty_records = sidereon_core::rinex::qc::RepairOptions::default().drop_empty_records,
                sort_records = sidereon_core::rinex::qc::RepairOptions::default().sort_records,
                drop_unsupported = sidereon_core::rinex::qc::RepairOptions::default().drop_unsupported;
            "RtkFloatOptions":
                position_tol_m = sidereon_core::rtk_filter::defaults::POSITION_TOL_M,
                ambiguity_tol_m = sidereon_core::rtk_filter::defaults::AMBIGUITY_TOL_M,
                max_iterations = sidereon_core::rtk_filter::defaults::MAX_ITERATIONS;
            "RtkFixedOptions":
                position_tol_m = sidereon_core::rtk_filter::defaults::POSITION_TOL_M,
                ambiguity_tol_m = sidereon_core::rtk_filter::defaults::AMBIGUITY_TOL_M,
                max_iterations = sidereon_core::rtk_filter::defaults::MAX_ITERATIONS,
                ratio_threshold = sidereon_core::rtk_filter::defaults::RATIO_THRESHOLD,
                partial_ambiguity_resolution = sidereon_core::rtk_filter::FixedSolveOpts::default().partial_ambiguity_resolution,
                partial_min_ambiguities = sidereon_core::rtk_filter::defaults::PARTIAL_MIN_AMBIGUITIES;
            "RtkResidualValidationOptions":
                max_exclusions = sidereon_core::rtk_filter::ResidualValidationOpts::default().max_exclusions;
            "RtkArcUpdateOptions":
                hold_sigma_m = sidereon_core::rtk_filter::defaults::HOLD_SIGMA_M,
                position_tol_m = sidereon_core::rtk_filter::defaults::POSITION_TOL_M,
                ambiguity_tol_m = sidereon_core::rtk_filter::defaults::AMBIGUITY_TOL_M,
                max_iterations = sidereon_core::rtk_filter::defaults::MAX_ITERATIONS,
                process_noise_baseline_sigma_m = sidereon_core::rtk_filter::UpdateOpts::default().process_noise_baseline_sigma_m,
                report_residuals = sidereon_core::rtk_filter::UpdateOpts::default().report_residuals,
                ratio_threshold = sidereon_core::rtk_filter::defaults::RATIO_THRESHOLD;
            "solve_static_reference_station_rinex":
                with_geodetic = sidereon_core::static_positioning::StaticSolveOptions::default().with_geodetic;
            "RtkDualCycleSlipConfig":
                gf_threshold_m = sidereon_core::carrier_phase::CycleSlipOptions::default().gf_threshold_m,
                mw_threshold_cycles = sidereon_core::carrier_phase::CycleSlipOptions::default().mw_threshold_cycles,
                min_arc_gap_s = sidereon_core::carrier_phase::CycleSlipOptions::default().min_arc_gap_s;
            "GapFitOptions":
                side_s = sidereon_core::satellite_events::GapFitOptions::default().side_s,
                min_side_samples = sidereon_core::satellite_events::GapFitOptions::default().min_side_samples,
                max_gap_s = sidereon_core::satellite_events::GapFitOptions::default().max_gap_s,
                bound_m = sidereon_core::satellite_events::GapFitOptions::default().bound_m;
            "Sp3OrbitEventOptions":
                product_disagreement_bound_m = sidereon_core::satellite_events::Sp3OrbitEventOptions::default().product_disagreement_bound_m,
                hold_out_tolerance_m = sidereon_core::satellite_events::Sp3OrbitEventOptions::default().hold_out_tolerance_m;
            "ClockJumpOptions":
                threshold_sigmas = sidereon_core::satellite_events::ClockJumpOptions::default().threshold_sigmas,
                min_step_s = sidereon_core::satellite_events::ClockJumpOptions::default().min_step_s,
                min_differences = sidereon_core::satellite_events::ClockJumpOptions::default().min_differences,
                gap_factor = sidereon_core::satellite_events::ClockJumpOptions::default().gap_factor;
            "BroadcastEventOptions":
                orbit_step_bound_m = sidereon_core::satellite_events::BroadcastEventOptions::default().orbit_step_bound_m,
                clock_step_bound_s = sidereon_core::satellite_events::BroadcastEventOptions::default().clock_step_bound_s,
                max_extrapolation_s = sidereon_core::satellite_events::BroadcastEventOptions::default().max_extrapolation_s;
            "AirborneModel":
                sigma_noise_divergence_m = sidereon_core::sbas_pl::AirborneModel::default().sigma_noise_divergence_m;
            "DegradationParams":
                delta_udre = sidereon_core::sbas_pl::DegradationParams::default().delta_udre,
                eps_fc_m = sidereon_core::sbas_pl::DegradationParams::default().eps_fc_m,
                eps_rrc_m = sidereon_core::sbas_pl::DegradationParams::default().eps_rrc_m,
                eps_ltc_m = sidereon_core::sbas_pl::DegradationParams::default().eps_ltc_m,
                eps_er_m = sidereon_core::sbas_pl::DegradationParams::default().eps_er_m,
                eps_iono_m = sidereon_core::sbas_pl::DegradationParams::default().eps_iono_m,
                rss_udre = sidereon_core::sbas_pl::DegradationParams::default().rss_udre;
            "SiderealFilterOptions":
                sample_interval_s = sidereon_core::sidereal::SiderealFilterOptions::default().sample_interval.as_seconds(),
                prior_periods = sidereon_core::sidereal::SiderealFilterOptions::default().prior_periods,
                min_coverage = sidereon_core::sidereal::SiderealFilterOptions::default().min_coverage;
            "find_moon_elevation_crossings":
                elevation_threshold_deg = sidereon_core::astro::bodies::MoonElevationOptions::default().elevation_threshold_deg,
                step_seconds = sidereon_core::astro::bodies::MoonElevationOptions::default().step_seconds,
                time_tolerance_seconds = sidereon_core::astro::bodies::MoonElevationOptions::default().time_tolerance_seconds;
            "find_moon_transits":
                step_seconds = sidereon_core::astro::bodies::MoonElevationOptions::default().step_seconds,
                time_tolerance_seconds = sidereon_core::astro::bodies::MoonElevationOptions::default().time_tolerance_seconds;
            "SourceLocateOptions":
                timing_sigma_s = sidereon_core::source_localization::SourceLocateConfig::default().options.timing_sigma_s,
                f_scale_s = sidereon_core::source_localization::SourceLocateConfig::default().options.f_scale_s,
                include_influence = sidereon_core::source_localization::SourceLocateConfig::default().include_influence;
            "SpaceWeatherTable.sample_at_with_policy":
                allow_interpolated = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().allow_interpolated,
                allow_daily_predicted = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().allow_daily_predicted,
                allow_monthly_predicted = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().allow_monthly_predicted,
                require_geomagnetic = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().require_geomagnetic,
                allow_not_observed = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().allow_not_observed;
            "SpaceWeatherTable.ap_history_at_with_policy":
                allow_interpolated = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().allow_interpolated,
                allow_daily_predicted = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().allow_daily_predicted,
                allow_monthly_predicted = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().allow_monthly_predicted,
                require_geomagnetic = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().require_geomagnetic,
                allow_not_observed = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().allow_not_observed;
            "SpaceWeatherTable.with_drag_policy":
                allow_interpolated = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().allow_interpolated,
                allow_daily_predicted = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().allow_daily_predicted,
                allow_monthly_predicted = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().allow_monthly_predicted,
                require_geomagnetic = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().require_geomagnetic,
                allow_not_observed = sidereon_core::astro::space_weather::SpaceWeatherPolicy::default().allow_not_observed;
            "StaticSolveOptions":
                with_geodetic = sidereon_core::static_positioning::StaticSolveOptions::default().with_geodetic;
            "find_tca_conjunctions_with_propagated_covariance":
                abs_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().abs_tol,
                rel_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().rel_tol,
                initial_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().initial_step,
                min_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().min_step,
                max_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_step,
                max_steps = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_steps;
            "screen_tca_conjunctions_with_propagated_covariance":
                abs_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().abs_tol,
                rel_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().rel_tol,
                initial_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().initial_step,
                min_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().min_step,
                max_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_step,
                max_steps = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_steps;
            "TcaCatalogScreeningOptions":
                coarse_step_seconds = sidereon_core::astro::tca::TcaFinderOptions::default().coarse_step_seconds,
                time_tolerance_seconds = sidereon_core::astro::tca::TcaFinderOptions::default().time_tolerance_seconds;
            "Iso8601Options":
                allow_24_hour = sidereon_core::astro::time::Iso8601Options::default().allow_24_hour,
                require_utc_designator = sidereon_core::astro::time::Iso8601Options::default().require_utc_designator,
                allow_space_separator = sidereon_core::astro::time::Iso8601Options::default().allow_space_separator,
                allow_ordinal_date = sidereon_core::astro::time::Iso8601Options::default().allow_ordinal_date,
                allow_lowercase = sidereon_core::astro::time::Iso8601Options::default().allow_lowercase;
            "HorizonMaskOptions":
                azimuth_step_deg = sidereon_core::terrain_horizon::HorizonMaskOptions::default().azimuth_step_deg,
                min_range_m = sidereon_core::terrain_horizon::HorizonMaskOptions::default().min_range_m,
                max_range_m = sidereon_core::terrain_horizon::HorizonMaskOptions::default().max_range_m,
                range_step_m = sidereon_core::terrain_horizon::HorizonMaskOptions::default().range_step_m,
                antenna_height_m = sidereon_core::terrain_horizon::HorizonMaskOptions::default().antenna_height_m;
            "StationDisplacementOptions":
                solid_earth_tide = sidereon_core::tides::StationDisplacementOptions::default().solid_earth_tide,
                pole_tide = sidereon_core::tides::StationDisplacementOptions::default().pole_tide;
            "station_displacement_ecef_m":
                solid_earth_tide = sidereon_core::tides::StationDisplacementOptions::default().solid_earth_tide,
                pole_tide = sidereon_core::tides::StationDisplacementOptions::default().pole_tide;
            "Sp3ContinuityOptions":
                residual_tolerance_m = sidereon_core::ephemeris::ContinuityOptions::for_orbit_class(sidereon_core::ephemeris::OrbitClass::MeoGnss).residual_tolerance_m;
            "Sp3.check_continuity":
                residual_tolerance_m = sidereon_core::ephemeris::ContinuityOptions::for_orbit_class(sidereon_core::ephemeris::OrbitClass::MeoGnss).residual_tolerance_m;
            "check_sample_continuity":
                residual_tolerance_m = sidereon_core::ephemeris::ContinuityOptions::for_orbit_class(sidereon_core::ephemeris::OrbitClass::MeoGnss).residual_tolerance_m;
            "Sp3.continuity_verdict":
                residual_tolerance_m = sidereon_core::ephemeris::ContinuityOptions::for_orbit_class(sidereon_core::ephemeris::OrbitClass::MeoGnss).residual_tolerance_m;
            "RtkRinexArcOptions":
                min_common_satellites = sidereon_core::rtk_filter::RtkRinexArcOptions::gps_l1_c().min_common_satellites,
                include_prediction_time = sidereon_core::rtk_filter::RtkRinexArcOptions::gps_l1_c().include_prediction_time;
            "RtkRinexDualArcOptions":
                min_common_satellites = sidereon_core::rtk_filter::RtkRinexDualArcOptions::gps_l1_l2_cw().min_common_satellites,
                include_prediction_time = sidereon_core::rtk_filter::RtkRinexDualArcOptions::gps_l1_l2_cw().include_prediction_time;
            "IggIiiMeasurementReweighting":
                k0_sigma = sidereon_core::fusion::IggIiiMeasurementReweighting::standard().k0_sigma,
                k1_sigma = sidereon_core::fusion::IggIiiMeasurementReweighting::standard().k1_sigma;
            "YangPredictionAdaptiveFactor":
                threshold = sidereon_core::fusion::YangPredictionAdaptiveFactor::standard().threshold,
                outlier_gate_probability = sidereon_core::fusion::YangPredictionAdaptiveFactor::standard().outlier_gate_probability;
            "least_squares":
                ftol = sidereon_core::astro::math::least_squares::SolveOptions::default().ftol,
                xtol = sidereon_core::astro::math::least_squares::SolveOptions::default().xtol,
                gtol = sidereon_core::astro::math::least_squares::SolveOptions::default().gtol;
            "least_squares_drop_one":
                ftol = sidereon_core::astro::math::least_squares::SolveOptions::default().ftol,
                xtol = sidereon_core::astro::math::least_squares::SolveOptions::default().xtol,
                gtol = sidereon_core::astro::math::least_squares::SolveOptions::default().gtol;
            "FinalsRow.resolved_ut1_utc_s":
                prefer_bulletin_b = sidereon_core::astro::time::eop::FinalsConversionOptions::default().prefer_bulletin_b;
            "FinalsRow.resolved_polar_motion_arcsec":
                prefer_bulletin_b = sidereon_core::astro::time::eop::FinalsConversionOptions::default().prefer_bulletin_b;
            "FinalsRow.resolved_celestial_pole_iau2000a_mas":
                prefer_bulletin_b = sidereon_core::astro::time::eop::FinalsConversionOptions::default().prefer_bulletin_b;
            "FinalsRow.resolved_celestial_pole_iau1980_mas":
                prefer_bulletin_b = sidereon_core::astro::time::eop::FinalsConversionOptions::default().prefer_bulletin_b;
            "ReplicaOptions":
                code_phase_chips = sidereon_core::signal::CorrelateOptions::default().code_phase_chips,
                code_doppler_hz = sidereon_core::signal::CorrelateOptions::default().code_doppler_hz;
            "RtkWideLaneOptions":
                min_epochs = sidereon_core::rtk::WideLaneOptions::default().min_epochs,
                tolerance_cycles = sidereon_core::rtk::WideLaneOptions::default().tolerance_cycles,
                skip_short_fragments = sidereon_core::rtk::WideLaneOptions::default().skip_short_fragments;
            "RtkArcPreprocessing":
                min_ambiguity_epochs = sidereon_core::rtk_filter::defaults::MIN_AMBIGUITY_EPOCHS;
            "bounded_ils_search":
                candidate_limit = sidereon_core::ils::DEFAULT_CANDIDATE_LIMIT;
            "SppConfig":
                with_geodetic = sidereon_core::positioning::DEFAULT_WITH_GEODETIC;
            "solve_spp_from_rinex_obs":
                with_geodetic = sidereon_core::positioning::DEFAULT_WITH_GEODETIC;
            "solve_spp_batch":
                parallel = sidereon_core::DEFAULT_PARALLEL;
            "propagate_batch":
                parallel = sidereon_core::DEFAULT_PARALLEL;
            "predict_batch":
                parallel = sidereon_core::DEFAULT_PARALLEL;
            "Sp3OrbitResidualTolerance":
                base_m = sidereon_core::ephemeris::OrbitResidualTolerance::default().base_m,
                bound_factor = sidereon_core::ephemeris::OrbitResidualTolerance::default().bound_factor,
                maximum_m = sidereon_core::ephemeris::OrbitResidualTolerance::default().maximum_m;
        }
        assert!(found.is_empty(), "{}", found.join("\n"));
    });
}
