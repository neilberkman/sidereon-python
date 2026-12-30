//! Time of closest approach (TCA) finding, conjunction Pc, and catalog screening.
//!
//! Thin INTERFACE over `sidereon_core::astro::tca`. It marshals the satellites, the
//! two-part Julian-date search window, the finder tolerances, and the
//! collision-probability options into the core TCA finders and screeners and
//! packages the results. Every number (the refined TCA, miss distance, relative
//! state, and Pc) is produced by the core; no orbital logic lives here.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyModule};
use pyo3::Bound;

use sidereon_core::astro::conjunction::ConjunctionError;
use sidereon_core::astro::propagator::api::IntegratorOptions;
use sidereon_core::astro::propagator::{IntegratorKind as CoreIntegratorKind, ProcessNoise};
use sidereon_core::astro::sgp4::JulianDate;
use sidereon_core::astro::tca::{
    find_tca_candidates as core_find_tca_candidates,
    find_tca_conjunctions as core_find_tca_conjunctions,
    find_tca_conjunctions_with_propagated_covariance as core_find_tca_conjunctions_propagated,
    screen_tca_candidates_parallel, screen_tca_candidates_serial, screen_tca_conjunctions_parallel,
    screen_tca_conjunctions_serial, screen_tca_conjunctions_with_propagated_covariance_parallel,
    screen_tca_conjunctions_with_propagated_covariance_serial,
    tca_collision_probability as core_tca_collision_probability,
    tca_collision_probability_with_propagated_covariance as core_tca_probability_propagated,
    teme_to_gcrs_position_covariance as core_teme_to_gcrs_position_covariance, TcaCandidate,
    TcaCatalogEntry, TcaCatalogHit, TcaCatalogSatelliteError, TcaCatalogScreeningOptions,
    TcaCatalogScreeningReport, TcaCatalogStageCounts, TcaConjunction, TcaError, TcaFinderOptions,
    TcaObject, TcaPcOptions, TcaPropagatedCovarianceOptions, TcaPropagatedCovariancePcOptions,
    TcaSatelliteWithCovariance, TcaScreeningConjunctionHit, TcaScreeningHit, TcaWindow,
    DEFAULT_CATALOG_GRID_MEMORY_BYTES,
};

use crate::conjunction::PyPcMethod;
use crate::covariance::PyProcessNoise;
use crate::frames::PyJulianDate;
use crate::gil::{detached, PyErrExt};
use crate::marshal::{
    covariance6_from_array, mat3_to_array, matrix3_from_array, option_py_or_default, FinitePolicy,
};
use crate::propagation::{
    extract_explicit_integrator, ForceModelArgument, PyForceModel, PyIntegrator, PyOpsMode,
    PySgp4Satellite,
};
use crate::satellites::{satellites_of, SatelliteArgument};
use crate::sgp4_elements::PyElementSet;
use crate::variational::IntegrationMethodArgument;
use crate::{np_array, to_solve_err, SolveError};

fn julian_date(jd: (f64, f64)) -> JulianDate {
    JulianDate(jd.0, jd.1)
}

fn extract_julian_date(obj: &Bound<'_, PyAny>) -> PyResult<JulianDate> {
    if let Ok(jd) = obj.extract::<PyRef<'_, PyJulianDate>>() {
        return Ok(JulianDate(jd.whole, jd.fraction));
    }
    if let Ok((whole, fraction)) = obj.extract::<(f64, f64)>() {
        return Ok(JulianDate(whole, fraction));
    }
    Err(PyTypeError::new_err(
        "time_jd must be a (whole, fraction) tuple or JulianDate",
    ))
}

fn tca_object_label(object: TcaObject) -> &'static str {
    match object {
        TcaObject::Primary => "primary",
        TcaObject::Secondary => "secondary",
    }
}

fn tca_solve_error(py: Python<'_>, error: TcaError) -> PyErr {
    let message = error.to_string();
    let py_err = SolveError::new_err(message.clone());
    let detail = PyDict::new(py);
    let populated = (|| -> PyResult<()> {
        detail.set_item("family", "TcaError")?;
        detail.set_item("message", &message)?;
        match &error {
            TcaError::InvalidInput { field, reason } => {
                detail.set_item("kind", "invalid_input")?;
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)?;
            }
            TcaError::Init { object, source } => {
                detail.set_item("kind", "init")?;
                detail.set_item("object", tca_object_label(*object))?;
                detail.set_item("source", source.to_string())?;
            }
            TcaError::Propagate { object, source } => {
                detail.set_item("kind", "propagate")?;
                detail.set_item("object", tca_object_label(*object))?;
                detail.set_item("source", source.to_string())?;
            }
            TcaError::CovariancePropagation { object, reason } => {
                detail.set_item("kind", "covariance_propagation")?;
                detail.set_item("object", tca_object_label(*object))?;
                detail.set_item("reason", reason)?;
            }
            TcaError::EventFinder(cause) => {
                detail.set_item("kind", "event_finder")?;
                detail.set_item("source", cause.to_string())?;
            }
            TcaError::Conjunction(cause) => {
                detail.set_item("kind", "conjunction")?;
                detail.set_item("source", cause.to_string())?;
            }
        }
        py_err.exception(py).setattr("detail", detail)?;
        Ok(())
    })();
    match populated {
        Ok(()) => py_err,
        Err(err) => err,
    }
}

/// Whether one secondary of a screening is the cause of an error, not an option or the
/// primary.
fn is_secondary_error(error: &TcaError) -> bool {
    matches!(
        error,
        TcaError::Init {
            object: TcaObject::Secondary,
            ..
        } | TcaError::Propagate {
            object: TcaObject::Secondary,
            ..
        } | TcaError::CovariancePropagation {
            object: TcaObject::Secondary,
            ..
        } | TcaError::Conjunction(ConjunctionError::UndefinedFrame)
    )
}

/// The first secondary whose screening fails, and its error. The core screens a list
/// and does not say which entry failed, so the failing list is halved down to one.
fn failed_secondary<S, H>(
    mut secondaries: &[S],
    mut error: TcaError,
    screen: impl Fn(&[S]) -> Result<Vec<H>, TcaError>,
) -> (Option<usize>, TcaError) {
    if secondaries.is_empty() || !is_secondary_error(&error) {
        return (None, error);
    }
    let mut index = 0;
    while secondaries.len() > 1 {
        let (first, second) = secondaries.split_at(secondaries.len() / 2);
        if let Err(cause) = screen(first) {
            (secondaries, error) = (first, cause);
        } else {
            index += first.len();
            secondaries = second;
        }
    }
    (Some(index), screen(secondaries).err().unwrap_or(error))
}

/// Screen a list of secondaries; the error of one names its index in the list.
fn screen_secondaries<S: Sync, H: Send>(
    py: Python<'_>,
    secondaries: &[S],
    screen: impl Fn(&[S]) -> Result<Vec<H>, TcaError> + Send + Sync,
) -> PyResult<Vec<H>> {
    let screened = detached(|| {
        screen(secondaries).map_err(|error| failed_secondary(secondaries, error, &screen))
    });
    screened.map_err(|(index, error)| {
        let Some(index) = index else {
            return tca_solve_error(py, error);
        };
        let message = format!("secondary {index}: {error}");
        let detail = tca_solve_error(py, error);
        let py_err = SolveError::new_err(message);
        let named = detail.exception(py).getattr("detail").and_then(|detail| {
            detail.set_item("secondary_index", index)?;
            py_err.exception(py).setattr("detail", detail)
        });
        match named {
            Ok(()) => py_err,
            Err(err) => err,
        }
    })
}

fn finder_options(coarse_step_seconds: f64, time_tolerance_seconds: f64) -> TcaFinderOptions {
    TcaFinderOptions::default()
        .with_coarse_step_seconds(coarse_step_seconds)
        .with_time_tolerance_seconds(time_tolerance_seconds)
}

fn pc_options(
    hard_body_radius_km: f64,
    method: PyPcMethod,
    primary_covariance_km2: Option<PyReadonlyArray2<'_, f64>>,
    secondary_covariance_km2: Option<PyReadonlyArray2<'_, f64>>,
    finite_policy: FinitePolicy,
) -> PyResult<TcaPcOptions> {
    let primary = primary_covariance_km2
        .map(|matrix| matrix3_from_array(&matrix, "primary_covariance_km2", finite_policy))
        .transpose()?;
    let secondary = secondary_covariance_km2
        .map(|matrix| matrix3_from_array(&matrix, "secondary_covariance_km2", finite_policy))
        .transpose()?;
    Ok(TcaPcOptions::from_optional_covariances(
        hard_body_radius_km,
        method.into(),
        primary,
        secondary,
    ))
}

/// One local time of closest approach candidate. The relative state is
/// `primary - secondary` in the TEME frame SGP4 returns.
#[pyclass(module = "sidereon._sidereon", name = "TcaCandidate")]
#[derive(Clone, Copy)]
pub struct PyTcaCandidate {
    inner: TcaCandidate,
}

#[pymethods]
impl PyTcaCandidate {
    /// Construct a TCA candidate from its split TCA Julian date, elapsed window
    /// seconds, miss distance, and primary-minus-secondary TEME relative state.
    #[new]
    fn new(
        tca_time_jd_whole: f64,
        tca_time_jd_fraction: f64,
        tca_seconds_since_window_start: f64,
        miss_distance_km: f64,
        relative_position_km: [f64; 3],
        relative_velocity_km_s: [f64; 3],
    ) -> Self {
        Self {
            inner: TcaCandidate {
                tca_time: JulianDate(tca_time_jd_whole, tca_time_jd_fraction),
                tca_seconds_since_window_start,
                miss_distance_km,
                relative_position_km,
                relative_velocity_km_s,
            },
        }
    }

    /// Refined absolute TCA, recombined single-`float` Julian date.
    #[getter]
    fn tca_time_jd(&self) -> f64 {
        self.inner.tca_time.0 + self.inner.tca_time.1
    }

    /// Integer-day boundary of the refined TCA Julian date.
    #[getter]
    fn tca_time_jd_whole(&self) -> f64 {
        self.inner.tca_time.0
    }

    /// Residual day fraction of the refined TCA Julian date.
    #[getter]
    fn tca_time_jd_fraction(&self) -> f64 {
        self.inner.tca_time.1
    }

    /// Refined seconds since the search window start.
    #[getter]
    fn tca_seconds_since_window_start(&self) -> f64 {
        self.inner.tca_seconds_since_window_start
    }

    /// Miss distance (norm of the relative position), km.
    #[getter]
    fn miss_distance_km(&self) -> f64 {
        self.inner.miss_distance_km
    }

    /// Primary minus secondary TEME position as a numpy `(3,)` array, km.
    #[getter]
    fn relative_position_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.relative_position_km)
    }

    /// Primary minus secondary TEME velocity as a numpy `(3,)` array, km/s.
    #[getter]
    fn relative_velocity_km_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.relative_velocity_km_s)
    }

    fn __repr__(&self) -> String {
        format!(
            "TcaCandidate(miss_distance_km={:.6}, tca_seconds_since_window_start={:.6})",
            self.inner.miss_distance_km, self.inner.tca_seconds_since_window_start
        )
    }
}

/// A TCA candidate with the conjunction-module collision probability at that TCA.
#[pyclass(module = "sidereon._sidereon", name = "TcaConjunction")]
#[derive(Clone, Copy)]
pub struct PyTcaConjunction {
    inner: TcaConjunction,
}

#[pymethods]
impl PyTcaConjunction {
    /// Refined TCA candidate and miss-distance summary.
    #[getter]
    fn candidate(&self) -> PyTcaCandidate {
        PyTcaCandidate {
            inner: self.inner.candidate,
        }
    }

    /// Collision probability at the TCA.
    #[getter]
    fn pc(&self) -> f64 {
        self.inner.collision_probability.pc
    }

    /// Miss distance from the encounter-plane summary, km.
    #[getter]
    fn miss_km(&self) -> f64 {
        self.inner.collision_probability.miss_km
    }

    /// Relative speed at the encounter, km/s.
    #[getter]
    fn relative_speed_km_s(&self) -> f64 {
        self.inner.collision_probability.relative_speed_km_s
    }

    /// Encounter-plane standard deviation along x, km.
    #[getter]
    fn sigma_x_km(&self) -> f64 {
        self.inner.collision_probability.sigma_x_km
    }

    /// Encounter-plane standard deviation along z, km.
    #[getter]
    fn sigma_z_km(&self) -> f64 {
        self.inner.collision_probability.sigma_z_km
    }

    fn __repr__(&self) -> String {
        format!(
            "TcaConjunction(pc={:.6e}, miss_km={:.6})",
            self.inner.collision_probability.pc, self.inner.collision_probability.miss_km
        )
    }
}

/// One threshold-screening hit: the secondary catalog index and its TCA.
#[pyclass(module = "sidereon._sidereon", name = "TcaScreeningHit")]
#[derive(Clone, Copy)]
pub struct PyTcaScreeningHit {
    inner: TcaScreeningHit,
}

#[pymethods]
impl PyTcaScreeningHit {
    /// Index of the secondary satellite in the supplied catalog list.
    #[getter]
    fn secondary_index(&self) -> usize {
        self.inner.secondary_index
    }

    /// Refined TCA candidate at or below the miss-distance threshold.
    #[getter]
    fn candidate(&self) -> PyTcaCandidate {
        PyTcaCandidate {
            inner: self.inner.candidate,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "TcaScreeningHit(secondary_index={}, miss_distance_km={:.6})",
            self.inner.secondary_index, self.inner.candidate.miss_distance_km
        )
    }
}

/// One threshold-screening hit with collision probability at the TCA.
#[pyclass(module = "sidereon._sidereon", name = "TcaScreeningConjunctionHit")]
#[derive(Clone, Copy)]
pub struct PyTcaScreeningConjunctionHit {
    inner: TcaScreeningConjunctionHit,
}

#[pymethods]
impl PyTcaScreeningConjunctionHit {
    /// Index of the secondary satellite in the supplied catalog list.
    #[getter]
    fn secondary_index(&self) -> usize {
        self.inner.secondary_index
    }

    /// TCA and Pc result for this threshold breach.
    #[getter]
    fn conjunction(&self) -> PyTcaConjunction {
        PyTcaConjunction {
            inner: self.inner.conjunction,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "TcaScreeningConjunctionHit(secondary_index={}, pc={:.6e})",
            self.inner.secondary_index, self.inner.conjunction.collision_probability.pc
        )
    }
}

/// Find local TCA candidates between two satellites over a two-part Julian-date window.
///
/// `primary` and `secondary` are a `Tle`, `OmmSatellite`, `Sgp4Satellite` or `ElementSet`.
/// `window_start_jd` and `window_end_jd` are `(whole, fraction)` Julian dates.
/// Both `coarse_step_seconds` and `time_tolerance_seconds` default to `0.0`,
/// selecting Skyfield 1.54's TEME range-minima search (falling back to the
/// fixed-step scan if a sample outside the window fails to propagate). Setting
/// either control to a positive value selects the fixed-step scan, where a zero
/// step uses `60.0` s and a zero tolerance uses `1.0e-3` s. Raises `SolveError`
/// on SGP4 or finder failure.
#[pyfunction]
#[pyo3(signature = (
    primary,
    secondary,
    window_start_jd,
    window_end_jd,
    coarse_step_seconds=TcaFinderOptions::default().coarse_step_seconds,
    time_tolerance_seconds=TcaFinderOptions::default().time_tolerance_seconds,
))]
#[allow(clippy::too_many_arguments)]
fn find_tca_candidates(
    py: Python<'_>,
    primary: SatelliteArgument,
    secondary: SatelliteArgument,
    window_start_jd: (f64, f64),
    window_end_jd: (f64, f64),
    coarse_step_seconds: f64,
    time_tolerance_seconds: f64,
) -> PyResult<Vec<PyTcaCandidate>> {
    let candidates = detached(|| {
        core_find_tca_candidates(
            &primary.0,
            &secondary.0,
            julian_date(window_start_jd),
            julian_date(window_end_jd),
            finder_options(coarse_step_seconds, time_tolerance_seconds),
        )
    })
    .map_err(|error| tca_solve_error(py, error))?;
    Ok(candidates
        .into_iter()
        .map(|inner| PyTcaCandidate { inner })
        .collect())
}

/// Find TCA candidates between two satellites and compute Pc at each TCA.
///
/// `hard_body_radius_km` and `method` drive the conjunction Pc module;
/// `primary_covariance_km2` / `secondary_covariance_km2` must be `(3, 3)`
/// **GCRS** position covariances in km^2 (not TEME; each defaults to the 1 km^2
/// identity). Rotate TEME position covariances into GCRS at the TCA epoch with
/// [`teme_to_gcrs_position_covariance`] (or [`teme_to_gcrs_matrix`]).
/// `coarse_step_seconds` and `time_tolerance_seconds` default to `0.0`
/// (Skyfield 1.54 TEME range minima; positive values select the fixed-step
/// scan). Raises `SolveError` on SGP4, finder, or Pc failure.
#[pyfunction]
#[pyo3(signature = (
    primary,
    secondary,
    window_start_jd,
    window_end_jd,
    hard_body_radius_km,
    method=PyPcMethod::default(),
    primary_covariance_km2=None,
    secondary_covariance_km2=None,
    coarse_step_seconds=TcaFinderOptions::default().coarse_step_seconds,
    time_tolerance_seconds=TcaFinderOptions::default().time_tolerance_seconds,
))]
#[allow(clippy::too_many_arguments)]
fn find_tca_conjunctions(
    py: Python<'_>,
    primary: SatelliteArgument,
    secondary: SatelliteArgument,
    window_start_jd: (f64, f64),
    window_end_jd: (f64, f64),
    hard_body_radius_km: f64,
    method: PyPcMethod,
    primary_covariance_km2: Option<PyReadonlyArray2<'_, f64>>,
    secondary_covariance_km2: Option<PyReadonlyArray2<'_, f64>>,
    coarse_step_seconds: f64,
    time_tolerance_seconds: f64,
) -> PyResult<Vec<PyTcaConjunction>> {
    let pc = pc_options(
        hard_body_radius_km,
        method,
        primary_covariance_km2,
        secondary_covariance_km2,
        FinitePolicy::RequireFinite,
    )?;
    let conjunctions = detached(|| {
        core_find_tca_conjunctions(
            &primary.0,
            &secondary.0,
            julian_date(window_start_jd),
            julian_date(window_end_jd),
            finder_options(coarse_step_seconds, time_tolerance_seconds),
            pc,
        )
    })
    .map_err(|error| tca_solve_error(py, error))?;
    Ok(conjunctions
        .into_iter()
        .map(|inner| PyTcaConjunction { inner })
        .collect())
}

/// Find TCA conjunctions and propagate each object's initial 6x6 covariance to TCA.
///
/// `force_model` is a `ForceModel` selector (resolved with `mu_km3_s2`) or a
/// concrete `ForceModelKind` (custom J2 constants or a composite model), which
/// has its own gravitational parameter: `mu_km3_s2` given beside it raises
/// `ValueError`.
/// With `integrator` omitted the core's automatic method transports the
/// covariance (adaptive Dormand-Prince 8(5,3)); an explicit `integrator` runs
/// that integrator, so `Integrator.DP54` honours `rel_tol` and
/// `initial_step_s`. `integration_method` selects an `IntegrationMethod`
/// directly.
#[pyfunction]
#[pyo3(signature = (
    primary,
    secondary,
    primary_covariance0,
    secondary_covariance0,
    window_start_jd,
    window_end_jd,
    hard_body_radius_km,
    method=PyPcMethod::default(),
    force_model=ForceModelArgument::Model(PyForceModel::TWO_BODY_J2),
    integrator=None,
    abs_tol=sidereon_core::astro::propagator::api::IntegratorOptions::default().abs_tol,
    rel_tol=sidereon_core::astro::propagator::api::IntegratorOptions::default().rel_tol,
    initial_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().initial_step,
    min_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().min_step,
    max_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().max_step,
    max_steps=sidereon_core::astro::propagator::api::IntegratorOptions::default().max_steps,
    mu_km3_s2=None,
    process_noise=None,
    coarse_step_seconds=TcaFinderOptions::default().coarse_step_seconds,
    time_tolerance_seconds=TcaFinderOptions::default().time_tolerance_seconds,
    *,
    integration_method=IntegrationMethodArgument::Omitted,
), text_signature = "(primary, secondary, primary_covariance0, secondary_covariance0, window_start_jd, window_end_jd, hard_body_radius_km, method=..., force_model=..., integrator=None, abs_tol=1.0e-9, rel_tol=1.0e-12, initial_step_s=60.0, min_step_s=1.0e-6, max_step_s=3600.0, max_steps=1000000, mu_km3_s2=None, process_noise=None, coarse_step_seconds=..., time_tolerance_seconds=..., *, integration_method=...)")]
#[allow(clippy::too_many_arguments)]
fn find_tca_conjunctions_with_propagated_covariance(
    py: Python<'_>,
    primary: SatelliteArgument,
    secondary: SatelliteArgument,
    primary_covariance0: PyReadonlyArray2<'_, f64>,
    secondary_covariance0: PyReadonlyArray2<'_, f64>,
    window_start_jd: (f64, f64),
    window_end_jd: (f64, f64),
    hard_body_radius_km: f64,
    method: PyPcMethod,
    #[pyo3(from_py_with = ForceModelArgument::extract)] force_model: ForceModelArgument,
    #[pyo3(from_py_with = extract_explicit_integrator)] integrator: Option<PyIntegrator>,
    abs_tol: f64,
    rel_tol: f64,
    initial_step_s: f64,
    min_step_s: f64,
    max_step_s: f64,
    max_steps: u32,
    mu_km3_s2: Option<f64>,
    process_noise: Option<Py<PyProcessNoise>>,
    coarse_step_seconds: f64,
    time_tolerance_seconds: f64,
    #[pyo3(from_py_with = IntegrationMethodArgument::extract)]
    integration_method: IntegrationMethodArgument,
) -> PyResult<Vec<PyTcaConjunction>> {
    let primary_covariance0 = covariance6_from_array(&primary_covariance0, "primary_covariance0")?;
    let secondary_covariance0 =
        covariance6_from_array(&secondary_covariance0, "secondary_covariance0")?;
    let process_noise = option_py_or_default(
        py,
        process_noise.as_ref(),
        PyProcessNoise::inner,
        ProcessNoise::default,
    );
    let force_model = force_model.resolve(mu_km3_s2)?;
    let integrator_options = IntegratorOptions::default()
        .with_method(integration_method.resolve(integrator.is_some()))
        .with_abs_tol(abs_tol)
        .with_rel_tol(rel_tol)
        .with_initial_step(initial_step_s)
        .with_min_step(min_step_s)
        .with_max_step(max_step_s)
        .with_max_steps(max_steps)
        .with_dense_output(false);

    let pc_options = TcaPropagatedCovariancePcOptions::new(
        hard_body_radius_km,
        method.into(),
        primary_covariance0,
        secondary_covariance0,
    )
    .with_covariance_propagator(
        force_model,
        CoreIntegratorKind::from(integrator.unwrap_or(PyIntegrator::DP54)),
        integrator_options,
    )
    .with_process_noise(process_noise);

    let conjunctions = detached(|| {
        core_find_tca_conjunctions_propagated(
            &primary.0,
            &secondary.0,
            julian_date(window_start_jd),
            julian_date(window_end_jd),
            finder_options(coarse_step_seconds, time_tolerance_seconds),
            pc_options,
        )
    })
    .map_err(|error| tca_solve_error(py, error))?;
    Ok(conjunctions
        .into_iter()
        .map(|inner| PyTcaConjunction { inner })
        .collect())
}

/// The conjunction of a [`TcaCandidate`] of two satellites, with each object's initial 6x6
/// covariance propagated to its time. The options are those of
/// [`find_tca_conjunctions_with_propagated_covariance`].
#[pyfunction]
#[pyo3(signature = (
    primary,
    secondary,
    candidate,
    primary_covariance0,
    secondary_covariance0,
    hard_body_radius_km,
    method=PyPcMethod::default(),
    force_model=ForceModelArgument::Model(PyForceModel::TWO_BODY_J2),
    integrator=None,
    abs_tol=sidereon_core::astro::propagator::api::IntegratorOptions::default().abs_tol,
    rel_tol=sidereon_core::astro::propagator::api::IntegratorOptions::default().rel_tol,
    initial_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().initial_step,
    min_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().min_step,
    max_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().max_step,
    max_steps=sidereon_core::astro::propagator::api::IntegratorOptions::default().max_steps,
    mu_km3_s2=None,
    process_noise=None,
    *,
    integration_method=IntegrationMethodArgument::Omitted,
), text_signature = "(primary, secondary, candidate, primary_covariance0, secondary_covariance0, hard_body_radius_km, method=..., force_model=..., integrator=None, abs_tol=1.0e-9, rel_tol=1.0e-12, initial_step_s=60.0, min_step_s=1.0e-6, max_step_s=3600.0, max_steps=1000000, mu_km3_s2=None, process_noise=None, *, integration_method=...)")]
#[allow(clippy::too_many_arguments)]
fn tca_collision_probability_with_propagated_covariance(
    py: Python<'_>,
    primary: SatelliteArgument,
    secondary: SatelliteArgument,
    candidate: PyTcaCandidate,
    primary_covariance0: PyReadonlyArray2<'_, f64>,
    secondary_covariance0: PyReadonlyArray2<'_, f64>,
    hard_body_radius_km: f64,
    method: PyPcMethod,
    #[pyo3(from_py_with = ForceModelArgument::extract)] force_model: ForceModelArgument,
    #[pyo3(from_py_with = extract_explicit_integrator)] integrator: Option<PyIntegrator>,
    abs_tol: f64,
    rel_tol: f64,
    initial_step_s: f64,
    min_step_s: f64,
    max_step_s: f64,
    max_steps: u32,
    mu_km3_s2: Option<f64>,
    process_noise: Option<Py<PyProcessNoise>>,
    #[pyo3(from_py_with = IntegrationMethodArgument::extract)]
    integration_method: IntegrationMethodArgument,
) -> PyResult<PyTcaConjunction> {
    let primary_covariance0 = covariance6_from_array(&primary_covariance0, "primary_covariance0")?;
    let secondary_covariance0 =
        covariance6_from_array(&secondary_covariance0, "secondary_covariance0")?;
    let process_noise = option_py_or_default(
        py,
        process_noise.as_ref(),
        PyProcessNoise::inner,
        ProcessNoise::default,
    );
    let force_model = force_model.resolve(mu_km3_s2)?;
    let integrator_options = IntegratorOptions::default()
        .with_method(integration_method.resolve(integrator.is_some()))
        .with_abs_tol(abs_tol)
        .with_rel_tol(rel_tol)
        .with_initial_step(initial_step_s)
        .with_min_step(min_step_s)
        .with_max_step(max_step_s)
        .with_max_steps(max_steps)
        .with_dense_output(false);

    let pc_options = TcaPropagatedCovariancePcOptions::new(
        hard_body_radius_km,
        method.into(),
        primary_covariance0,
        secondary_covariance0,
    )
    .with_covariance_propagator(
        force_model,
        CoreIntegratorKind::from(integrator.unwrap_or(PyIntegrator::DP54)),
        integrator_options,
    )
    .with_process_noise(process_noise);

    detached(|| {
        core_tca_probability_propagated(&primary.0, &secondary.0, candidate.inner, pc_options)
    })
    .map(|inner| PyTcaConjunction { inner })
    .map_err(|error| tca_solve_error(py, error))
}

/// Screen a primary satellite against a list of secondaries, keeping TCAs at or
/// below `miss_distance_threshold_km`.
///
/// `primary` and each of `secondaries` are a `Tle`, `OmmSatellite`, `Sgp4Satellite` or
/// `ElementSet`. `parallel` has no effect on the result. Each returned hit carries
/// the secondary's index in that list. Raises `SolveError` on SGP4 or finder
/// failure; `detail["secondary_index"]` is the secondary that failed.
/// [`screen_tca_catalog_serial`] keeps the other satellites.
#[pyfunction]
#[pyo3(signature = (
    primary,
    secondaries,
    window_start_jd,
    window_end_jd,
    miss_distance_threshold_km,
    coarse_step_seconds=TcaFinderOptions::default().coarse_step_seconds,
    time_tolerance_seconds=TcaFinderOptions::default().time_tolerance_seconds,
    *,
    parallel=sidereon_core::DEFAULT_PARALLEL,
), text_signature = "(primary, secondaries, window_start_jd, window_end_jd, miss_distance_threshold_km, coarse_step_seconds=..., time_tolerance_seconds=..., *, parallel=True)")]
#[allow(clippy::too_many_arguments)]
fn screen_tca_candidates(
    py: Python<'_>,
    primary: SatelliteArgument,
    secondaries: Vec<Bound<'_, PyAny>>,
    window_start_jd: (f64, f64),
    window_end_jd: (f64, f64),
    miss_distance_threshold_km: f64,
    coarse_step_seconds: f64,
    time_tolerance_seconds: f64,
    parallel: bool,
) -> PyResult<Vec<PyTcaScreeningHit>> {
    let secondaries = satellites_of(&secondaries)?;
    let hits = screen_secondaries(py, &secondaries, |secondaries| {
        let screen = if parallel {
            screen_tca_candidates_parallel
        } else {
            screen_tca_candidates_serial
        };
        screen(
            &primary.0,
            secondaries,
            julian_date(window_start_jd),
            julian_date(window_end_jd),
            miss_distance_threshold_km,
            finder_options(coarse_step_seconds, time_tolerance_seconds),
        )
    })?;
    Ok(hits
        .into_iter()
        .map(|inner| PyTcaScreeningHit { inner })
        .collect())
}

/// Screen a primary satellite against a list of secondaries and compute Pc for
/// each threshold breach.
///
/// The satellites are those of [`screen_tca_candidates`]. `hard_body_radius_km` and
/// `method` drive the Pc module; `primary_covariance_km2` /
/// `secondary_covariance_km2` must be `(3, 3)` **GCRS** position covariances in
/// km^2 (not TEME; each defaults to the 1 km^2 identity). Rotate TEME position
/// covariances into GCRS at the TCA epoch with
/// [`teme_to_gcrs_position_covariance`] (or [`teme_to_gcrs_matrix`]). Raises
/// `SolveError` on SGP4, finder, or Pc failure; `detail["secondary_index"]` is
/// the secondary that failed.
#[pyfunction]
#[pyo3(signature = (
    primary,
    secondaries,
    window_start_jd,
    window_end_jd,
    miss_distance_threshold_km,
    hard_body_radius_km,
    method=PyPcMethod::default(),
    primary_covariance_km2=None,
    secondary_covariance_km2=None,
    coarse_step_seconds=TcaFinderOptions::default().coarse_step_seconds,
    time_tolerance_seconds=TcaFinderOptions::default().time_tolerance_seconds,
    *,
    parallel=sidereon_core::DEFAULT_PARALLEL,
), text_signature = "(primary, secondaries, window_start_jd, window_end_jd, miss_distance_threshold_km, hard_body_radius_km, method=..., primary_covariance_km2=None, secondary_covariance_km2=None, coarse_step_seconds=..., time_tolerance_seconds=..., *, parallel=True)")]
#[allow(clippy::too_many_arguments)]
fn screen_tca_conjunctions(
    py: Python<'_>,
    primary: SatelliteArgument,
    secondaries: Vec<Bound<'_, PyAny>>,
    window_start_jd: (f64, f64),
    window_end_jd: (f64, f64),
    miss_distance_threshold_km: f64,
    hard_body_radius_km: f64,
    method: PyPcMethod,
    primary_covariance_km2: Option<PyReadonlyArray2<'_, f64>>,
    secondary_covariance_km2: Option<PyReadonlyArray2<'_, f64>>,
    coarse_step_seconds: f64,
    time_tolerance_seconds: f64,
    parallel: bool,
) -> PyResult<Vec<PyTcaScreeningConjunctionHit>> {
    let pc = pc_options(
        hard_body_radius_km,
        method,
        primary_covariance_km2,
        secondary_covariance_km2,
        FinitePolicy::RequireFinite,
    )?;
    let secondaries = satellites_of(&secondaries)?;
    let hits = screen_secondaries(py, &secondaries, |secondaries| {
        let screen = if parallel {
            screen_tca_conjunctions_parallel
        } else {
            screen_tca_conjunctions_serial
        };
        screen(
            &primary.0,
            secondaries,
            julian_date(window_start_jd),
            julian_date(window_end_jd),
            miss_distance_threshold_km,
            finder_options(coarse_step_seconds, time_tolerance_seconds),
            pc,
        )
    })?;
    Ok(hits
        .into_iter()
        .map(|inner| PyTcaScreeningConjunctionHit { inner })
        .collect())
}

/// Screen a list of satellites and propagate each object's initial 6x6 covariance to TCA.
///
/// `secondaries` is a list of `(satellite, covariance0)`.
/// `force_model` is a `ForceModel` selector (resolved with `mu_km3_s2`) or a
/// concrete `ForceModelKind` (custom J2 constants or a composite model), which
/// has its own gravitational parameter: `mu_km3_s2` given beside it raises
/// `ValueError`.
/// With `integrator` omitted the core's automatic method transports the
/// covariance (adaptive Dormand-Prince 8(5,3)); an explicit `integrator` runs
/// that integrator, so `Integrator.DP54` honours `rel_tol` and
/// `initial_step_s`. `integration_method` selects an `IntegrationMethod`
/// directly. Raises as [`screen_tca_conjunctions`].
#[pyfunction]
#[pyo3(signature = (
    primary,
    primary_covariance0,
    secondaries,
    window_start_jd,
    window_end_jd,
    miss_distance_threshold_km,
    hard_body_radius_km,
    method=PyPcMethod::default(),
    force_model=ForceModelArgument::Model(PyForceModel::TWO_BODY_J2),
    integrator=None,
    abs_tol=sidereon_core::astro::propagator::api::IntegratorOptions::default().abs_tol,
    rel_tol=sidereon_core::astro::propagator::api::IntegratorOptions::default().rel_tol,
    initial_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().initial_step,
    min_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().min_step,
    max_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().max_step,
    max_steps=sidereon_core::astro::propagator::api::IntegratorOptions::default().max_steps,
    mu_km3_s2=None,
    process_noise=None,
    coarse_step_seconds=TcaFinderOptions::default().coarse_step_seconds,
    time_tolerance_seconds=TcaFinderOptions::default().time_tolerance_seconds,
    *,
    integration_method=IntegrationMethodArgument::Omitted,
    parallel=sidereon_core::DEFAULT_PARALLEL,
), text_signature = "(primary, primary_covariance0, secondaries, window_start_jd, window_end_jd, miss_distance_threshold_km, hard_body_radius_km, method=..., force_model=..., integrator=None, abs_tol=1.0e-9, rel_tol=1.0e-12, initial_step_s=60.0, min_step_s=1.0e-6, max_step_s=3600.0, max_steps=1000000, mu_km3_s2=None, process_noise=None, coarse_step_seconds=..., time_tolerance_seconds=..., *, integration_method=..., parallel=True)")]
#[allow(clippy::too_many_arguments)]
fn screen_tca_conjunctions_with_propagated_covariance(
    py: Python<'_>,
    primary: SatelliteArgument,
    primary_covariance0: PyReadonlyArray2<'_, f64>,
    secondaries: Vec<(Bound<'_, PyAny>, Bound<'_, PyArray2<f64>>)>,
    window_start_jd: (f64, f64),
    window_end_jd: (f64, f64),
    miss_distance_threshold_km: f64,
    hard_body_radius_km: f64,
    method: PyPcMethod,
    #[pyo3(from_py_with = ForceModelArgument::extract)] force_model: ForceModelArgument,
    #[pyo3(from_py_with = extract_explicit_integrator)] integrator: Option<PyIntegrator>,
    abs_tol: f64,
    rel_tol: f64,
    initial_step_s: f64,
    min_step_s: f64,
    max_step_s: f64,
    max_steps: u32,
    mu_km3_s2: Option<f64>,
    process_noise: Option<Py<PyProcessNoise>>,
    coarse_step_seconds: f64,
    time_tolerance_seconds: f64,
    #[pyo3(from_py_with = IntegrationMethodArgument::extract)]
    integration_method: IntegrationMethodArgument,
    parallel: bool,
) -> PyResult<Vec<PyTcaScreeningConjunctionHit>> {
    let primary_covariance0 = covariance6_from_array(&primary_covariance0, "primary_covariance0")?;
    let (satellites, covariances): (Vec<_>, Vec<_>) = secondaries.into_iter().unzip();
    let satellites = satellites_of(&satellites)?;
    let secondaries = satellites
        .iter()
        .zip(&covariances)
        .enumerate()
        .map(|(index, (satellite, covariance0))| {
            // One borrow at a time: a new one is compared with every live one of the same
            // base array.
            covariance6_from_array(&covariance0.readonly(), &format!("secondaries[{index}][1]"))
                .map(|covariance0| TcaSatelliteWithCovariance::new(satellite, covariance0))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let process_noise = option_py_or_default(
        py,
        process_noise.as_ref(),
        PyProcessNoise::inner,
        ProcessNoise::default,
    );
    let force_model = force_model.resolve(mu_km3_s2)?;
    let integrator_options = IntegratorOptions::default()
        .with_method(integration_method.resolve(integrator.is_some()))
        .with_abs_tol(abs_tol)
        .with_rel_tol(rel_tol)
        .with_initial_step(initial_step_s)
        .with_min_step(min_step_s)
        .with_max_step(max_step_s)
        .with_max_steps(max_steps)
        .with_dense_output(false);

    let pc_options = TcaPropagatedCovarianceOptions::new(hard_body_radius_km, method.into())
        .with_covariance_propagator(
            force_model,
            CoreIntegratorKind::from(integrator.unwrap_or(PyIntegrator::DP54)),
            integrator_options,
        )
        .with_process_noise(process_noise);
    let hits = screen_secondaries(py, &secondaries, |secondaries| {
        let screen = if parallel {
            screen_tca_conjunctions_with_propagated_covariance_parallel
        } else {
            screen_tca_conjunctions_with_propagated_covariance_serial
        };
        screen(
            TcaSatelliteWithCovariance::new(&primary.0, primary_covariance0),
            secondaries,
            TcaWindow::new(julian_date(window_start_jd), julian_date(window_end_jd)),
            miss_distance_threshold_km,
            finder_options(coarse_step_seconds, time_tolerance_seconds),
            pc_options,
        )
    })?;
    Ok(hits
        .into_iter()
        .map(|inner| PyTcaScreeningConjunctionHit { inner })
        .collect())
}

/// Rotate a 3x3 Cartesian TEME position covariance matrix (km^2) into **GCRS**
/// at `time_jd` (`P_gcrs = R @ P_teme @ R.T`).
///
/// `covariance_teme_km2` is a `(3, 3)` numpy array in km^2; `time_jd` is a
/// `(whole, fraction)` Julian date tuple or [`JulianDate`]. Returns a `(3, 3)`
/// numpy `float64` GCRS covariance matrix in km^2. Uses the same TEME->GCRS
/// rotation that [`tca_collision_probability`] applies to the candidate
/// relative state. Raises `SolveError` with typed `detail` on invalid inputs.
#[pyfunction]
fn teme_to_gcrs_position_covariance<'py>(
    py: Python<'py>,
    covariance_teme_km2: PyReadonlyArray2<'_, f64>,
    time_jd: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let cov = matrix3_from_array(
        &covariance_teme_km2,
        "covariance_teme_km2",
        FinitePolicy::AllowNonFinite,
    )?;
    let jd = extract_julian_date(time_jd)?;
    let rotated =
        core_teme_to_gcrs_position_covariance(cov, jd).map_err(|err| tca_solve_error(py, err))?;
    Ok(mat3_to_array(py, &rotated))
}

/// Compute collision probability in **GCRS** for an already-refined TEME
/// [`TcaCandidate`].
///
/// `primary_covariance_km2` and `secondary_covariance_km2` must be `(3, 3)`
/// **GCRS** position covariances in km^2 (not TEME; each defaults to the 1 km^2
/// identity). The candidate's TEME relative state is transformed into GCRS
/// before computing Pc; rotate TEME position covariances into GCRS at
/// `(candidate.tca_time_jd_whole, candidate.tca_time_jd_fraction)` with
/// [`teme_to_gcrs_position_covariance`] (or [`teme_to_gcrs_matrix`]). Raises
/// `SolveError` with typed `detail` on invalid inputs or Pc failure.
#[pyfunction]
#[pyo3(signature = (
    candidate,
    hard_body_radius_km,
    method=PyPcMethod::default(),
    primary_covariance_km2=None,
    secondary_covariance_km2=None,
))]
fn tca_collision_probability(
    py: Python<'_>,
    candidate: &PyTcaCandidate,
    hard_body_radius_km: f64,
    method: PyPcMethod,
    primary_covariance_km2: Option<PyReadonlyArray2<'_, f64>>,
    secondary_covariance_km2: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<PyTcaConjunction> {
    let options = pc_options(
        hard_body_radius_km,
        method,
        primary_covariance_km2,
        secondary_covariance_km2,
        FinitePolicy::AllowNonFinite,
    )?;
    let inner = core_tca_collision_probability(candidate.inner, options)
        .map_err(|err| tca_solve_error(py, err))?;
    Ok(PyTcaConjunction { inner })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTcaCandidate>()?;
    m.add_class::<PyTcaConjunction>()?;
    m.add_class::<PyTcaScreeningHit>()?;
    m.add_class::<PyTcaScreeningConjunctionHit>()?;
    m.add_function(wrap_pyfunction!(find_tca_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(find_tca_conjunctions, m)?)?;
    m.add_function(wrap_pyfunction!(
        find_tca_conjunctions_with_propagated_covariance,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        tca_collision_probability_with_propagated_covariance,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(screen_tca_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(screen_tca_conjunctions, m)?)?;
    m.add_function(wrap_pyfunction!(
        screen_tca_conjunctions_with_propagated_covariance,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(teme_to_gcrs_position_covariance, m)?)?;
    m.add_function(wrap_pyfunction!(tca_collision_probability, m)?)?;
    m.add_class::<PyTcaCatalogEntry>()?;
    m.add_class::<PyTcaCatalogHit>()?;
    m.add_class::<PyTcaCatalogSatelliteError>()?;
    m.add_class::<PyTcaCatalogScreeningOptions>()?;
    m.add_class::<PyTcaCatalogScreeningReport>()?;
    m.add_class::<PyTcaCatalogStageCounts>()?;
    m.add_function(wrap_pyfunction!(screen_tca_catalog_serial, m)?)?;
    m.add_function(wrap_pyfunction!(screen_tca_catalog_parallel, m)?)?;
    m.add(
        "DEFAULT_CATALOG_GRID_MEMORY_BYTES",
        DEFAULT_CATALOG_GRID_MEMORY_BYTES,
    )?;
    Ok(())
}

/// One named SGP4 element set in a catalog.
#[pyclass(module = "sidereon._sidereon", name = "TcaCatalogEntry", frozen)]
struct PyTcaCatalogEntry(TcaCatalogEntry);

impl PyTcaCatalogEntry {
    fn of(name: String, satellite: &sidereon_core::astro::sgp4::Satellite) -> Self {
        Self(
            TcaCatalogEntry::new(name, satellite.elements().clone())
                .with_opsmode(satellite.opsmode()),
        )
    }
}

#[pymethods]
impl PyTcaCatalogEntry {
    #[new]
    #[pyo3(signature = (name, elements, *, opsmode=PyOpsMode::default()))]
    fn new(name: String, elements: &PyElementSet, opsmode: PyOpsMode) -> Self {
        Self(TcaCatalogEntry::new(name, elements.inner.clone()).with_opsmode(opsmode.into()))
    }

    /// An entry with the elements and the operation mode of a satellite.
    #[staticmethod]
    fn from_satellite(name: String, satellite: PyRef<'_, PySgp4Satellite>) -> Self {
        Self::of(name, satellite.satellite())
    }

    /// As `from_satellite`.
    #[staticmethod]
    fn from_tle(name: String, tle: PyRef<'_, PySgp4Satellite>) -> Self {
        Self::of(name, tle.satellite())
    }

    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    #[getter]
    fn elements(&self) -> PyElementSet {
        PyElementSet {
            inner: self.0.elements.clone(),
        }
    }

    #[getter]
    fn opsmode(&self) -> PyOpsMode {
        self.0.opsmode.into()
    }
}

/// Per-pair search controls and the shared-grid memory budget.
#[pyclass(
    module = "sidereon._sidereon",
    name = "TcaCatalogScreeningOptions",
    frozen
)]
struct PyTcaCatalogScreeningOptions(TcaCatalogScreeningOptions);

#[pymethods]
impl PyTcaCatalogScreeningOptions {
    #[new]
    #[pyo3(signature = (*, coarse_step_seconds=sidereon_core::astro::tca::TcaFinderOptions::default().coarse_step_seconds, time_tolerance_seconds=sidereon_core::astro::tca::TcaFinderOptions::default().time_tolerance_seconds, max_grid_memory_bytes=DEFAULT_CATALOG_GRID_MEMORY_BYTES), text_signature = "(*, coarse_step_seconds=0.0, time_tolerance_seconds=0.0, max_grid_memory_bytes=...)")]
    fn new(
        coarse_step_seconds: f64,
        time_tolerance_seconds: f64,
        max_grid_memory_bytes: usize,
    ) -> Self {
        Self(
            TcaCatalogScreeningOptions::new()
                .with_finder(finder_options(coarse_step_seconds, time_tolerance_seconds))
                .with_max_grid_memory_bytes(max_grid_memory_bytes),
        )
    }

    #[getter]
    fn coarse_step_seconds(&self) -> f64 {
        self.0.finder.coarse_step_seconds
    }

    #[getter]
    fn time_tolerance_seconds(&self) -> f64 {
        self.0.finder.time_tolerance_seconds
    }

    #[getter]
    fn max_grid_memory_bytes(&self) -> usize {
        self.0.max_grid_memory_bytes
    }
}

/// A screened pair and its refined closest approach.
#[pyclass(module = "sidereon._sidereon", name = "TcaCatalogHit", frozen)]
struct PyTcaCatalogHit(TcaCatalogHit);

#[pymethods]
impl PyTcaCatalogHit {
    #[getter]
    fn primary_index(&self) -> usize {
        self.0.primary_index
    }

    #[getter]
    fn primary_name(&self) -> &str {
        &self.0.primary_name
    }

    #[getter]
    fn secondary_index(&self) -> usize {
        self.0.secondary_index
    }

    #[getter]
    fn secondary_name(&self) -> &str {
        &self.0.secondary_name
    }

    #[getter]
    fn candidate(&self) -> PyTcaCandidate {
        PyTcaCandidate {
            inner: self.0.candidate,
        }
    }
}

/// An initialization or propagation failure associated with a catalog entry.
#[pyclass(
    module = "sidereon._sidereon",
    name = "TcaCatalogSatelliteError",
    frozen,
    get_all
)]
struct PyTcaCatalogSatelliteError {
    index: usize,
    name: String,
    kind: &'static str,
    message: String,
    field: Option<&'static str>,
    reason: Option<String>,
    code: Option<i32>,
    budget: Option<u64>,
}

impl From<TcaCatalogSatelliteError> for PyTcaCatalogSatelliteError {
    fn from(error: TcaCatalogSatelliteError) -> Self {
        use sidereon_core::astro::sgp4::Error;
        let mut out = Self {
            index: error.index,
            name: error.name,
            kind: "unknown",
            message: error.error.to_string(),
            field: None,
            reason: None,
            code: None,
            budget: None,
        };
        out.kind = match error.error {
            Error::InvalidInput { field, kind } => {
                out.field = Some(field);
                out.reason = Some(kind.to_string());
                "invalid_input"
            }
            Error::NonFiniteOutput { field } => {
                out.field = Some(field);
                "non_finite_output"
            }
            Error::InvalidTle(_) => "invalid_tle",
            Error::Sgp4 { code } => {
                out.code = Some(code);
                "sgp4"
            }
            Error::ResonanceStepBudget { budget } => {
                out.budget = Some(budget);
                "resonance_step_budget"
            }
        };
        out
    }
}

#[pyclass(module = "sidereon._sidereon", name = "TcaCatalogStageCounts", frozen)]
struct PyTcaCatalogStageCounts(TcaCatalogStageCounts);

#[pymethods]
impl PyTcaCatalogStageCounts {
    #[getter]
    fn pairs_total(&self) -> u64 {
        self.0.pairs_total
    }

    #[getter]
    fn discarded_radial(&self) -> u64 {
        self.0.discarded_radial
    }

    #[getter]
    fn discarded_orbit_geometry(&self) -> u64 {
        self.0.discarded_orbit_geometry
    }

    #[getter]
    fn discarded_time_window(&self) -> u64 {
        self.0.discarded_time_window
    }

    #[getter]
    fn discarded_grid(&self) -> u64 {
        self.0.discarded_grid
    }

    #[getter]
    fn searched_pairs(&self) -> u64 {
        self.0.searched_pairs
    }

    #[getter]
    fn unbounded_satellites(&self) -> usize {
        self.0.unbounded_satellites
    }

    #[getter]
    fn time_tiles(&self) -> usize {
        self.0.time_tiles
    }
}

#[pyclass(
    module = "sidereon._sidereon",
    name = "TcaCatalogScreeningReport",
    frozen
)]
struct PyTcaCatalogScreeningReport(TcaCatalogScreeningReport);

#[pymethods]
impl PyTcaCatalogScreeningReport {
    #[getter]
    fn hits(&self) -> Vec<PyTcaCatalogHit> {
        self.0.hits.iter().cloned().map(PyTcaCatalogHit).collect()
    }

    #[getter]
    fn errors(&self) -> Vec<PyTcaCatalogSatelliteError> {
        self.0.errors.iter().cloned().map(Into::into).collect()
    }

    #[getter]
    fn stats(&self) -> PyTcaCatalogStageCounts {
        PyTcaCatalogStageCounts(self.0.stats)
    }
}

type ScreenCatalog = fn(
    &[TcaCatalogEntry],
    TcaWindow,
    f64,
    TcaCatalogScreeningOptions,
) -> Result<TcaCatalogScreeningReport, sidereon_core::astro::tca::TcaError>;

fn screen_catalog(
    py: Python<'_>,
    screen: ScreenCatalog,
    catalog: Vec<PyRef<'_, PyTcaCatalogEntry>>,
    window_start_jd: (f64, f64),
    window_end_jd: (f64, f64),
    miss_distance_threshold_km: f64,
    options: Option<&PyTcaCatalogScreeningOptions>,
) -> PyResult<PyTcaCatalogScreeningReport> {
    let entries: Vec<_> = catalog.iter().map(|entry| entry.0.clone()).collect();
    let window = TcaWindow::new(julian_date(window_start_jd), julian_date(window_end_jd));
    let options = options.map_or_else(TcaCatalogScreeningOptions::default, |options| options.0);
    crate::gil::release(py, || {
        screen(&entries, window, miss_distance_threshold_km, options)
    })
    .map(PyTcaCatalogScreeningReport)
    .map_err(to_solve_err)
}

/// Screen every unordered pair for close approaches within the threshold.
#[pyfunction]
#[pyo3(signature = (catalog, window_start_jd, window_end_jd, miss_distance_threshold_km, *, options=None))]
fn screen_tca_catalog_serial(
    py: Python<'_>,
    catalog: Vec<PyRef<'_, PyTcaCatalogEntry>>,
    window_start_jd: (f64, f64),
    window_end_jd: (f64, f64),
    miss_distance_threshold_km: f64,
    options: Option<&PyTcaCatalogScreeningOptions>,
) -> PyResult<PyTcaCatalogScreeningReport> {
    screen_catalog(
        py,
        sidereon_core::astro::tca::screen_tca_catalog_serial,
        catalog,
        window_start_jd,
        window_end_jd,
        miss_distance_threshold_km,
        options,
    )
}

/// Screen every unordered pair for close approaches within the threshold.
#[pyfunction]
#[pyo3(signature = (catalog, window_start_jd, window_end_jd, miss_distance_threshold_km, *, options=None))]
fn screen_tca_catalog_parallel(
    py: Python<'_>,
    catalog: Vec<PyRef<'_, PyTcaCatalogEntry>>,
    window_start_jd: (f64, f64),
    window_end_jd: (f64, f64),
    miss_distance_threshold_km: f64,
    options: Option<&PyTcaCatalogScreeningOptions>,
) -> PyResult<PyTcaCatalogScreeningReport> {
    screen_catalog(
        py,
        sidereon_core::astro::tca::screen_tca_catalog_parallel,
        catalog,
        window_start_jd,
        window_end_jd,
        miss_distance_threshold_km,
        options,
    )
}
