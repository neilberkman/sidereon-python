//! Every field of an engine option struct has a parameter here.
//!
//! The option structs are built from the engine's default and its setters, so a
//! field that the engine adds keeps its default without a compile error. This
//! list fails instead, and the field gets a parameter.

use std::fmt::Debug;

fn fields(value: &impl Debug) -> Vec<String> {
    format!("{value:#?}")
        .lines()
        .filter_map(|line| line.strip_prefix("    ")?.split_once(": "))
        .filter(|(name, _)| !name.starts_with(' '))
        .map(|(name, _)| name.to_owned())
        .collect()
}

#[test]
fn every_engine_option_is_passed_on() {
    macro_rules! passed {
        ($($options:expr => [$($field:literal),+];)+) => {
            $(assert_eq!(fields(&$options), [$($field),+], stringify!($options));)+
        };
    }
    passed! {
        sidereon_core::astro::math::least_squares::BvlsOptions::default() => [
            "tol",
            "max_iter",
            "start"
        ];
        sidereon_core::astro::math::least_squares::NnlsOptions::default() => [
            "max_iter",
            "start"
        ];
        sidereon_core::astro::math::least_squares::QpOptions::default() => [
            "tolerance",
            "max_steps"
        ];
        sidereon_core::astro::propagator::api::IntegratorOptions::default() => [
            "method",
            "abs_tol",
            "rel_tol",
            "min_step",
            "max_step",
            "initial_step",
            "max_steps",
            "dense_output"
        ];
        sidereon_core::astro::sgp4::FitConfig::default() => [
            "epoch",
            "fit_bstar",
            "bstar_seed",
            "use_velocity",
            "velocity_weight_s",
            "weights",
            "opsmode",
            "ftol",
            "xtol",
            "gtol",
            "max_nfev",
            "x_scale",
            "subproblem",
            "loss",
            "f_scale",
            "metadata",
            "omm_header"
        ];
        sidereon_core::astro::passes::PassFinderOptions::default() => [
            "elevation_mask_deg",
            "coarse_step_seconds",
            "time_tolerance_seconds"
        ];
        sidereon_core::astro::bodies::ObserveOptions::default() => [
            "polar_motion",
            "refraction",
            "deflection",
            "aberration"
        ];
        sidereon_core::astro::tca::TcaFinderOptions::default() => [
            "coarse_step_seconds",
            "time_tolerance_seconds"
        ];
        sidereon_core::astro::tca::TcaPcOptions::from_optional_covariances(0.01, sidereon_core::astro::conjunction::PcMethod::Alfano2005, None, None) => [
            "hard_body_radius_km",
            "method",
            "covariances"
        ];
        sidereon_core::fusion::EkfUpdateOptions::default() => [
            "innovation_gate",
            "joint_innovation_gate_probability"
        ];
        sidereon_core::fusion::UkfUpdateOptions::default() => [
            "transform",
            "innovation_gate",
            "joint_innovation_gate_probability"
        ];
        sidereon_core::fusion::UnscentedTransformOptions::default() => [
            "alpha",
            "beta",
            "kappa"
        ];
        sidereon_core::fusion::LooseCouplingConfig::default() => [
            "lever_arm_body_m",
            "update_options",
            "fix_status_weighting",
            "measurement_reweighting",
            "prediction_adaptation",
            "stationary_updates",
            "non_holonomic"
        ];
        sidereon_core::fusion::TightCouplingConfig::default() => [
            "lever_arm_body_m",
            "light_time",
            "sagnac",
            "initial_clock_bias_variance_m2",
            "initial_clock_drift_variance_m2_s2",
            "clock_bias_random_walk_m2_s",
            "clock_drift_random_walk_m2_s3",
            "update_options"
        ];
        sidereon_core::geodetic_time_series::MidasOptions::default() => [
            "dominant_period_years",
            "period_tolerance_years",
            "min_pairs"
        ];
        sidereon_core::geodetic_time_series::StepDetectionOptions::default() => [
            "window_years",
            "score_threshold",
            "min_offset_m",
            "min_samples_each_side",
            "min_separation_years",
            "midas"
        ];
        sidereon_core::geodetic_time_series::TrajectoryFitOptions::default() => [
            "loss",
            "f_scale_m",
            "max_nfev",
            "subproblem"
        ];
        sidereon_core::geoid::GeoidGridSpec::new(0.0, 0.0, 1.0, 1.0, 2, 2) => [
            "lat_min_deg",
            "lon_min_deg",
            "dlat_deg",
            "dlon_deg",
            "n_lat",
            "n_lon",
            "registration",
            "row_order",
            "unit",
            "reference"
        ];
        sidereon_core::observables::EmissionMediaBatchOptions::default() => [
            "carrier_hz",
            "media",
            "min_elevation_rad"
        ];
        sidereon_core::observables::MediaPredictOptions::default() => [
            "prediction",
            "media"
        ];
        sidereon_core::observables::ObservableMediaOptions::default() => [
            "troposphere",
            "ionosphere"
        ];
        sidereon_core::observables::PredictOptions::default() => [
            "carrier_hz",
            "light_time",
            "sagnac",
            "extrapolate"
        ];
        sidereon_core::ppp_corrections::PppCorrectionsOptions::new() => [
            "solid_earth_tide",
            "pole_tide",
            "ocean_loading",
            "phase_windup",
            "satellite_antenna",
            "code_bias"
        ];
        sidereon_core::source_localization::SourceLocateOptions::default() => [
            "mode",
            "timing_sigma_s",
            "loss",
            "f_scale_s",
            "ftol",
            "xtol",
            "gtol",
            "max_nfev"
        ];
        sidereon_core::source_localization::SourceLocateConfig::default() => [
            "options",
            "include_influence",
            "subproblem"
        ];
        sidereon_core::terrain::DtedLookupOptions::default() => [
            "interpolation"
        ];
        sidereon_core::terrain_horizon::HorizonMaskOptions::default() => [
            "azimuth_step_deg",
            "min_range_m",
            "max_range_m",
            "range_step_m",
            "antenna_height_m",
            "earth_model",
            "interpolation",
            "coverage"
        ];
        sidereon_core::tides::StationDisplacementOptions::default() => [
            "solid_earth_tide",
            "pole_tide",
            "ocean_loading",
            "solid_earth_tide_constants"
        ];
    }
}
