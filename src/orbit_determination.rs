//! SP3-anchored precise orbit-fit bindings.

use numpy::PyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::astro::frames::orientation::{
    EarthOrientationProvider, TdbEarthOrientationProvider,
};
use sidereon_core::astro::math::least_squares::TrustRegionSolve;
use sidereon_core::orbit_determination::{
    fit_all_sp3_ecef_precise_orbits as core_fit_all_sp3_ecef_precise_orbits,
    fit_all_sp3_ecef_precise_orbits_with_validity as core_fit_all_sp3_ecef_precise_orbits_with_validity,
    fit_all_sp3_precise_orbits as core_fit_all_sp3_precise_orbits,
    fit_all_sp3_precise_orbits_with_validity as core_fit_all_sp3_precise_orbits_with_validity,
    fit_precise_ephemeris_sample_orbit as core_fit_precise_ephemeris_sample_orbit,
    fit_precise_ephemeris_sample_orbit_with_initial_state as core_fit_precise_ephemeris_sample_orbit_with_initial_state,
    fit_precise_ephemeris_sample_orbit_with_initial_state_with_validity as core_fit_precise_ephemeris_sample_orbit_with_initial_state_with_validity,
    fit_precise_ephemeris_sample_orbit_with_validity as core_fit_precise_ephemeris_sample_orbit_with_validity,
    fit_precise_ephemeris_sample_orbits as core_fit_precise_ephemeris_sample_orbits,
    fit_precise_ephemeris_sample_orbits_with_validity as core_fit_precise_ephemeris_sample_orbits_with_validity,
    fit_precise_ephemeris_state_sample_orbit as core_fit_precise_ephemeris_state_sample_orbit,
    fit_precise_ephemeris_state_sample_orbit_with_validity as core_fit_precise_ephemeris_state_sample_orbit_with_validity,
    fit_precise_ephemeris_state_sample_orbits as core_fit_precise_ephemeris_state_sample_orbits,
    fit_precise_ephemeris_state_sample_orbits_with_validity as core_fit_precise_ephemeris_state_sample_orbits_with_validity,
    fit_sp3_ecef_precise_orbit as core_fit_sp3_ecef_precise_orbit,
    fit_sp3_ecef_precise_orbit_with_validity as core_fit_sp3_ecef_precise_orbit_with_validity,
    fit_sp3_ecef_precise_orbits as core_fit_sp3_ecef_precise_orbits,
    fit_sp3_ecef_precise_orbits_with_validity as core_fit_sp3_ecef_precise_orbits_with_validity,
    fit_sp3_precise_orbit as core_fit_sp3_precise_orbit,
    fit_sp3_precise_orbit_with_initial_state as core_fit_sp3_precise_orbit_with_initial_state,
    fit_sp3_precise_orbit_with_initial_state_with_validity as core_fit_sp3_precise_orbit_with_initial_state_with_validity,
    fit_sp3_precise_orbit_with_validity as core_fit_sp3_precise_orbit_with_validity,
    fit_sp3_precise_orbits as core_fit_sp3_precise_orbits,
    fit_sp3_precise_orbits_with_validity as core_fit_sp3_precise_orbits_with_validity,
    OrbitArcSpan, OrbitFitCovariance, OrbitFitEstimator, OrbitFitOptions, OrbitFitReport,
    OrbitFitSolution, OrbitResidualLedger, OrbitResidualStats, OrientedPreciseEphemerisStateSample,
    Ut1ProviderRole,
};
use sidereon_core::GnssSatelliteId;

use crate::earth_orientation::{
    PyEarthOrientation, PyIers2010EarthOrientationProvider, PyPropagationContext,
};
use crate::ephemeris::{PyPreciseEphemerisSample, PyPreciseEphemerisStateSample, PySp3};
use crate::forces::PyDragParameters;
use crate::frames::PyTimeScale;
use crate::geometry_quality::{PyGeometryQuality, PyGeometryQualityThresholds};
use crate::gil::detached;
use crate::marshal::{check_applies, rows_to_array, PyGnssSystem};
use crate::propagation::{PyForceModelKind, PyIntegrator};
use crate::relative::PyCartesianState;
use crate::space_weather::PySpaceWeatherTable;
use crate::variational::{IntegrationMethodArgument, PyIntegrationMethod};
use crate::{degrade_reason_label, PyValidityMode};

fn parse_satellite(token: &str) -> PyResult<GnssSatelliteId> {
    token
        .parse::<GnssSatelliteId>()
        .map_err(|err| PyValueError::new_err(format!("invalid satellite token {token:?}: {err}")))
}

fn parse_satellites(tokens: &[String]) -> PyResult<Vec<GnssSatelliteId>> {
    tokens.iter().map(|token| parse_satellite(token)).collect()
}

fn to_orbit_fit_err<E: std::fmt::Display>(err: E) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// Least-squares estimator for a state-only precise-orbit fit.
#[pyclass(
    module = "sidereon._sidereon",
    name = "OrbitFitEstimator",
    eq,
    eq_int,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum PyOrbitFitEstimator {
    /// Try normalized QR and fall back to trust region on failure.
    AUTO,
    /// Orekit normalized Gauss-Newton QR with six Cartesian drivers.
    NORMALIZED_QR,
    /// Levenberg-damped finite-difference trust-region solver.
    TRUST_REGION,
}

crate::engine_default!(PyOrbitFitEstimator: sidereon_core::orbit_determination::OrbitFitEstimator = sidereon_core::orbit_determination::OrbitFitEstimator::default(), [AUTO, NORMALIZED_QR, TRUST_REGION]);

#[pymethods]
impl PyOrbitFitEstimator {
    /// Core default orbit-fit estimator.
    #[staticmethod]
    fn default() -> PyResult<Self> {
        OrbitFitEstimator::default().try_into()
    }

    /// Hash consistently with the integer value used in comparisons.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyOrbitFitEstimator> for OrbitFitEstimator {
    fn from(value: PyOrbitFitEstimator) -> Self {
        match value {
            PyOrbitFitEstimator::AUTO => Self::Auto,
            PyOrbitFitEstimator::NORMALIZED_QR => Self::NormalizedQr,
            PyOrbitFitEstimator::TRUST_REGION => Self::TrustRegion,
        }
    }
}

impl TryFrom<OrbitFitEstimator> for PyOrbitFitEstimator {
    type Error = PyErr;

    fn try_from(value: OrbitFitEstimator) -> PyResult<Self> {
        match value {
            OrbitFitEstimator::Auto => Ok(Self::AUTO),
            OrbitFitEstimator::NormalizedQr => Ok(Self::NORMALIZED_QR),
            OrbitFitEstimator::TrustRegion => Ok(Self::TRUST_REGION),
            _ => Err(PyValueError::new_err("unsupported OrbitFitEstimator value")),
        }
    }
}

/// Dense subproblem linear solver used by the trust-region orbit-fit estimator.
#[pyclass(
    module = "sidereon._sidereon",
    name = "TrustRegionSolve",
    eq,
    eq_int,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum PyTrustRegionSolve {
    /// Dense nalgebra LU factorization.
    NALGEBRA_LU,
    /// Fixed-order Gaussian elimination with partial pivoting.
    OWNED_GAUSSIAN_FIRST_TIE,
}

#[pymethods]
impl PyTrustRegionSolve {
    /// Core default trust-region linear solver.
    #[staticmethod]
    fn default() -> Self {
        TrustRegionSolve::default().into()
    }

    /// Hash consistently with the integer value used in comparisons.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyTrustRegionSolve> for TrustRegionSolve {
    fn from(value: PyTrustRegionSolve) -> Self {
        match value {
            PyTrustRegionSolve::NALGEBRA_LU => Self::NalgebraLu,
            PyTrustRegionSolve::OWNED_GAUSSIAN_FIRST_TIE => Self::OwnedGaussianFirstTie,
        }
    }
}

impl From<TrustRegionSolve> for PyTrustRegionSolve {
    fn from(value: TrustRegionSolve) -> Self {
        match value {
            TrustRegionSolve::NalgebraLu => Self::NALGEBRA_LU,
            TrustRegionSolve::OwnedGaussianFirstTie => Self::OWNED_GAUSSIAN_FIRST_TIE,
        }
    }
}

/// Options controlling precise-orbit fitting.
#[pyclass(module = "sidereon._sidereon", name = "OrbitFitOptions")]
#[derive(Clone)]
pub struct PyOrbitFitOptions {
    inner: OrbitFitOptions,
}

impl PyOrbitFitOptions {
    pub(crate) fn inner(&self) -> OrbitFitOptions {
        self.inner.clone()
    }

    pub(crate) fn from_core(inner: OrbitFitOptions) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyOrbitFitOptions {
    /// Build precise-orbit fit options.
    ///
    /// `gtol`, `ftol`, `xtol` and `max_nfev` set the trust-region stopping
    /// tolerances and evaluation budget (a changed tolerance selects the trust
    /// region under `OrbitFitEstimator.AUTO`); an explicit `method` runs the
    /// trust region with the current propagation arithmetic. With
    /// `OrbitFitEstimator.NORMALIZED_QR` a tolerance or a `linear_solve` other than
    /// the default raises `ValueError`; `max_nfev` limits that estimator too.
    /// `geometry_thresholds` classifies the final design, and
    /// `propagation_context` is shared with the force models (tide models
    /// need its body-fixed frame provider).
    #[new]
    #[pyo3(signature = (
        force_model=None,
        integrator=PyIntegrator::DP54,
        abs_tol=sidereon_core::orbit_determination::OrbitFitOptions::default().integrator_options.abs_tol,
        rel_tol=sidereon_core::orbit_determination::OrbitFitOptions::default().integrator_options.rel_tol,
        initial_step_s=sidereon_core::orbit_determination::OrbitFitOptions::default().integrator_options.initial_step,
        min_step_s=sidereon_core::orbit_determination::OrbitFitOptions::default().integrator_options.min_step,
        max_step_s=sidereon_core::orbit_determination::OrbitFitOptions::default().integrator_options.max_step,
        max_steps=sidereon_core::orbit_determination::OrbitFitOptions::default().integrator_options.max_steps,
        min_ledger_samples=sidereon_core::orbit_determination::OrbitFitOptions::default().min_ledger_samples,
        drag=None,
        space_weather_table=None,
        estimator=<PyOrbitFitEstimator as Default>::default(),
        linear_solve=None,
        *,
        method=IntegrationMethodArgument::Omitted,
        dense_output=sidereon_core::orbit_determination::OrbitFitOptions::default().integrator_options.dense_output,
        gtol=None,
        ftol=None,
        xtol=None,
        max_nfev=None,
        geometry_thresholds=None,
        propagation_context=None,
    ), text_signature = "(force_model=None, integrator=..., abs_tol=1.0e-9, rel_tol=1.0e-12, initial_step_s=60.0, min_step_s=1.0e-6, max_step_s=3600.0, max_steps=1000000, min_ledger_samples=3, drag=None, space_weather_table=None, estimator=..., linear_solve=None, *, method=..., dense_output=False, gtol=None, ftol=None, xtol=None, max_nfev=None, geometry_thresholds=None, propagation_context=None)")]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        force_model: Option<&PyForceModelKind>,
        integrator: PyIntegrator,
        abs_tol: f64,
        rel_tol: f64,
        initial_step_s: f64,
        min_step_s: f64,
        max_step_s: f64,
        max_steps: u32,
        min_ledger_samples: usize,
        drag: Option<Py<PyDragParameters>>,
        space_weather_table: Option<Py<PySpaceWeatherTable>>,
        estimator: PyOrbitFitEstimator,
        linear_solve: Option<PyTrustRegionSolve>,
        #[pyo3(from_py_with = IntegrationMethodArgument::extract)]
        method: IntegrationMethodArgument,
        dense_output: bool,
        gtol: Option<f64>,
        ftol: Option<f64>,
        xtol: Option<f64>,
        max_nfev: Option<usize>,
        geometry_thresholds: Option<PyGeometryQualityThresholds>,
        propagation_context: Option<PyRef<'_, PyPropagationContext>>,
    ) -> PyResult<Self> {
        let mut inner = OrbitFitOptions::default().with_estimator(estimator.into());
        if estimator == PyOrbitFitEstimator::NORMALIZED_QR {
            let solver = &inner.solver_options;
            check_applies(
                "an estimator other than NORMALIZED_QR",
                &[
                    ("gtol", gtol.is_some_and(|value| value != solver.gtol)),
                    ("ftol", ftol.is_some_and(|value| value != solver.ftol)),
                    ("xtol", xtol.is_some_and(|value| value != solver.xtol)),
                    (
                        "linear_solve",
                        linear_solve.is_some_and(|value| {
                            TrustRegionSolve::from(value) != inner.linear_solve
                        }),
                    ),
                ],
            )?;
        }
        if let Some(linear_solve) = linear_solve {
            inner = inner.with_linear_solve(linear_solve.into());
        }
        if let Some(force_model) = force_model {
            inner = inner.with_force_model(force_model.inner());
        }
        inner = inner.with_integrator(integrator.into());
        inner.integrator_options.abs_tol = abs_tol;
        inner.integrator_options.rel_tol = rel_tol;
        inner.integrator_options.initial_step = initial_step_s;
        inner.integrator_options.min_step = min_step_s;
        inner.integrator_options.max_step = max_step_s;
        inner.integrator_options.max_steps = max_steps;
        // An omitted method keeps the core default `Automatic`, which a fit
        // resolves as it resolves `None`.
        inner.integrator_options.method = method.resolve(false);
        inner.integrator_options.dense_output = dense_output;
        if let Some(gtol) = gtol {
            inner.solver_options.gtol = gtol;
        }
        if let Some(ftol) = ftol {
            inner.solver_options.ftol = ftol;
        }
        if let Some(xtol) = xtol {
            inner.solver_options.xtol = xtol;
        }
        if let Some(max_nfev) = max_nfev {
            inner.solver_options.max_nfev = max_nfev;
        }
        if let Some(thresholds) = geometry_thresholds {
            inner = inner.with_geometry_thresholds(thresholds.inner);
        }
        if let Some(context) = propagation_context {
            inner = inner.with_propagation_context(context.inner.clone());
        }
        inner = inner.with_min_ledger_samples(min_ledger_samples);
        inner = inner.with_drag(drag.map(|value| value.borrow(py).inner()));
        inner =
            inner.with_space_weather(space_weather_table.map(|value| value.borrow(py).source()));
        Ok(Self { inner })
    }

    /// Select the damped finite-difference trust-region fit and its default settings.
    #[staticmethod]
    #[pyo3(signature = (linear_solve=PyTrustRegionSolve::OWNED_GAUSSIAN_FIRST_TIE))]
    fn trust_region(linear_solve: PyTrustRegionSolve) -> Self {
        Self {
            inner: OrbitFitOptions::trust_region(linear_solve.into()),
        }
    }

    /// Estimator selection and recovery policy.
    #[getter]
    fn estimator(&self) -> PyResult<PyOrbitFitEstimator> {
        self.inner.estimator.try_into()
    }

    /// Dense subproblem linear solver used by the trust-region estimator.
    #[getter]
    fn linear_solve(&self) -> PyTrustRegionSolve {
        self.inner.linear_solve.into()
    }

    /// Minimum residual count before a ledger entry is no longer low sample count.
    #[getter]
    fn min_ledger_samples(&self) -> usize {
        self.inner.min_ledger_samples
    }

    /// Integration method; `None` and `AUTOMATIC` keep the estimator's default.
    #[getter]
    fn method(&self) -> PyResult<Option<PyIntegrationMethod>> {
        self.inner
            .integrator_options
            .method
            .map(TryInto::try_into)
            .transpose()
    }

    /// Trust-region first-order optimality tolerance.
    #[getter]
    fn gtol(&self) -> f64 {
        self.inner.solver_options.gtol
    }

    /// Trust-region relative cost-reduction tolerance.
    #[getter]
    fn ftol(&self) -> f64 {
        self.inner.solver_options.ftol
    }

    /// Trust-region relative step tolerance.
    #[getter]
    fn xtol(&self) -> f64 {
        self.inner.solver_options.xtol
    }

    /// Maximum number of residual evaluations.
    #[getter]
    fn max_nfev(&self) -> usize {
        self.inner.solver_options.max_nfev
    }

    /// Geometry classifier thresholds for the final design matrix.
    #[getter]
    fn geometry_thresholds(&self) -> PyGeometryQualityThresholds {
        PyGeometryQualityThresholds {
            inner: self.inner.geometry_thresholds,
        }
    }
}

/// State covariance result for a fitted initial state.
#[pyclass(module = "sidereon._sidereon", name = "OrbitFitCovariance")]
#[derive(Clone)]
pub struct PyOrbitFitCovariance {
    inner: OrbitFitCovariance,
}

impl From<OrbitFitCovariance> for PyOrbitFitCovariance {
    fn from(inner: OrbitFitCovariance) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyOrbitFitCovariance {
    /// Stable covariance kind: `estimated` or `unbounded`.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            OrbitFitCovariance::Estimated { .. } => "estimated",
            OrbitFitCovariance::Unbounded => "unbounded",
        }
    }

    /// Whether the arc has no finite residual-scaled covariance bound.
    #[getter]
    fn is_unbounded(&self) -> bool {
        matches!(self.inner, OrbitFitCovariance::Unbounded)
    }

    /// Estimated row-major state covariance, or `None` when unbounded.
    #[getter]
    fn matrix<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        match &self.inner {
            OrbitFitCovariance::Estimated { matrix } => Some(rows_to_array(py, matrix.as_ref())),
            OrbitFitCovariance::Unbounded => None,
        }
    }

    fn __repr__(&self) -> String {
        format!("OrbitFitCovariance(kind={})", self.kind())
    }
}

/// Initial-state fit result for one satellite.
#[pyclass(module = "sidereon._sidereon", name = "OrbitFitSolution")]
#[derive(Clone)]
pub struct PyOrbitFitSolution {
    inner: OrbitFitSolution,
}

impl From<OrbitFitSolution> for PyOrbitFitSolution {
    fn from(inner: OrbitFitSolution) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyOrbitFitSolution {
    /// Satellite fitted by this solution.
    #[getter]
    fn satellite(&self) -> String {
        self.inner.satellite.to_string()
    }

    /// Estimated inertial initial state.
    #[getter]
    fn initial_state(&self) -> PyCartesianState {
        PyCartesianState::from_inner(self.inner.initial_state)
    }

    /// Fitted state covariance, or an unbounded marker for short arcs.
    #[getter]
    fn covariance(&self) -> PyOrbitFitCovariance {
        self.inner.covariance.clone().into()
    }

    /// Singular-value geometry diagnostics for the final design matrix.
    #[getter]
    fn geometry_quality(&self) -> PyGeometryQuality {
        self.inner.geometry_quality.into()
    }

    /// Three-dimensional RMS residual of the automatically seeded state, metres.
    #[getter]
    fn seed_rms_3d_m(&self) -> f64 {
        self.inner.seed_rms_3d_m
    }

    /// Three-dimensional RMS residual of the fitted state, metres.
    #[getter]
    fn fit_rms_3d_m(&self) -> f64 {
        self.inner.fit_rms_3d_m
    }

    /// Accepted nonlinear least-squares iterations.
    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }
}

/// Arc span covered by a residual ledger.
#[pyclass(module = "sidereon._sidereon", name = "OrbitArcSpan")]
#[derive(Clone, Copy)]
pub struct PyOrbitArcSpan {
    inner: OrbitArcSpan,
}

impl From<OrbitArcSpan> for PyOrbitArcSpan {
    fn from(inner: OrbitArcSpan) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyOrbitArcSpan {
    /// Time scale shared by all residual epochs.
    #[getter]
    fn time_scale(&self) -> PyTimeScale {
        self.inner.time_scale.into()
    }

    /// First residual epoch, seconds since J2000 in `time_scale`.
    #[getter]
    fn start_j2000_s(&self) -> f64 {
        self.inner.start_j2000_s
    }

    /// Last residual epoch, seconds since J2000 in `time_scale`.
    #[getter]
    fn end_j2000_s(&self) -> f64 {
        self.inner.end_j2000_s
    }

    /// Arc duration, seconds.
    #[getter]
    fn duration_s(&self) -> f64 {
        self.inner.duration_s
    }
}

/// RTN residual RMS summary.
#[pyclass(module = "sidereon._sidereon", name = "OrbitResidualStats")]
#[derive(Clone, Copy)]
pub struct PyOrbitResidualStats {
    inner: OrbitResidualStats,
}

impl From<OrbitResidualStats> for PyOrbitResidualStats {
    fn from(inner: OrbitResidualStats) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyOrbitResidualStats {
    /// Radial RMS residual, metres.
    #[getter]
    fn radial_rms_m(&self) -> f64 {
        self.inner.radial_rms_m
    }

    /// Along-track RMS residual, metres.
    #[getter]
    fn along_rms_m(&self) -> f64 {
        self.inner.along_rms_m
    }

    /// Cross-track RMS residual, metres.
    #[getter]
    fn cross_rms_m(&self) -> f64 {
        self.inner.cross_rms_m
    }

    /// Three-dimensional RMS residual, metres.
    #[getter]
    fn rms_3d_m(&self) -> f64 {
        self.inner.rms_3d_m
    }

    /// Number of residual epochs.
    #[getter]
    fn n(&self) -> usize {
        self.inner.n
    }

    /// Whether this entry has fewer samples than the configured ledger threshold.
    #[getter]
    fn low_sample_count(&self) -> bool {
        self.inner.low_sample_count
    }
}

/// Residual RMS ledger grouped by satellite and constellation.
#[pyclass(module = "sidereon._sidereon", name = "OrbitResidualLedger")]
#[derive(Clone)]
pub struct PyOrbitResidualLedger {
    inner: OrbitResidualLedger,
}

impl From<OrbitResidualLedger> for PyOrbitResidualLedger {
    fn from(inner: OrbitResidualLedger) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyOrbitResidualLedger {
    /// Per-satellite RTN residual RMS values.
    #[getter]
    fn per_sat(&self) -> Vec<(String, PyOrbitResidualStats)> {
        self.inner
            .per_sat
            .iter()
            .map(|(sat, stats)| (sat.to_string(), (*stats).into()))
            .collect()
    }

    /// Per-constellation RTN residual RMS values.
    #[getter]
    fn per_constellation(&self) -> Vec<(PyGnssSystem, PyOrbitResidualStats)> {
        self.inner
            .per_constellation
            .iter()
            .map(|(system, stats)| ((*system).into(), (*stats).into()))
            .collect()
    }

    /// Time span covered by all residuals.
    #[getter]
    fn arc_span(&self) -> PyOrbitArcSpan {
        self.inner.arc_span.into()
    }
}

/// Batch orbit-fit report.
#[pyclass(module = "sidereon._sidereon", name = "OrbitFitReport")]
#[derive(Clone)]
pub struct PyOrbitFitReport {
    inner: OrbitFitReport,
}

impl From<OrbitFitReport> for PyOrbitFitReport {
    fn from(inner: OrbitFitReport) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyOrbitFitReport {
    /// Fitted solutions in satellite order.
    #[getter]
    fn fits(&self) -> Vec<PyOrbitFitSolution> {
        self.inner.fits.values().cloned().map(Into::into).collect()
    }

    /// RTN residual RMS ledger.
    #[getter]
    fn ledger(&self) -> PyOrbitResidualLedger {
        self.inner.ledger.clone().into()
    }

    /// Number of fitted satellites.
    #[getter]
    fn fit_count(&self) -> usize {
        self.inner.fits.len()
    }
}

/// Provider whose UT1 policy an orbit fit checks against its own.
#[pyclass(
    module = "sidereon._sidereon",
    name = "Ut1ProviderRole",
    eq,
    eq_int,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyUt1ProviderRole {
    ORIENTATION,
    PROPAGATION,
}

impl From<Ut1ProviderRole> for PyUt1ProviderRole {
    fn from(role: Ut1ProviderRole) -> Self {
        match role {
            Ut1ProviderRole::Orientation => Self::ORIENTATION,
            Ut1ProviderRole::Propagation => Self::PROPAGATION,
        }
    }
}

#[pymethods]
impl PyUt1ProviderRole {
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::ORIENTATION => "orientation",
            Self::PROPAGATION => "propagation",
        }
    }

    fn __repr__(&self) -> &'static str {
        match self {
            Self::ORIENTATION => "Ut1ProviderRole.ORIENTATION",
            Self::PROPAGATION => "Ut1ProviderRole.PROPAGATION",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// One ECEF SP3 state sample paired with the Earth orientation for that epoch.
#[pyclass(
    module = "sidereon._sidereon",
    name = "OrientedPreciseEphemerisStateSample",
    frozen
)]
#[derive(Clone)]
pub struct PyOrientedPreciseEphemerisStateSample {
    inner: OrientedPreciseEphemerisStateSample,
}

#[pymethods]
impl PyOrientedPreciseEphemerisStateSample {
    #[new]
    #[pyo3(signature = (sample, orientation))]
    fn new(sample: &PyPreciseEphemerisStateSample, orientation: &PyEarthOrientation) -> Self {
        Self {
            inner: OrientedPreciseEphemerisStateSample::new(sample.to_core(), orientation.0),
        }
    }

    #[getter]
    fn sample(&self) -> PyPreciseEphemerisStateSample {
        self.inner.sample.into()
    }

    #[getter]
    fn orientation(&self) -> PyEarthOrientation {
        PyEarthOrientation(self.inner.orientation)
    }

    fn __repr__(&self) -> String {
        format!(
            "OrientedPreciseEphemerisStateSample(satellite={:?})",
            self.inner.sample.sat.to_string()
        )
    }
}

fn with_orientation_provider<R>(
    orientation_provider: Option<&PyIers2010EarthOrientationProvider>,
    mode: PyValidityMode,
    f: impl FnOnce(&dyn EarthOrientationProvider) -> PyResult<R>,
) -> PyResult<R> {
    match orientation_provider {
        Some(provider) => f(provider.0.as_ref()),
        None => {
            let default_provider = TdbEarthOrientationProvider::new().with_validity(mode.into());
            f(&default_provider)
        }
    }
}

fn validated_report(
    validated: sidereon_core::astro::time::Validated<OrbitFitReport>,
) -> (PyOrbitFitReport, Option<&'static str>) {
    (
        validated.value.into(),
        validated.degraded.map(degrade_reason_label),
    )
}

/// Fit one satellite from a parsed SP3 product.
#[pyfunction]
#[pyo3(signature = (product, satellite, options=None))]
fn fit_sp3_precise_orbit(
    product: &PySp3,
    satellite: &str,
    options: Option<&PyOrbitFitOptions>,
) -> PyResult<PyOrbitFitReport> {
    let satellite = parse_satellite(satellite)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| core_fit_sp3_precise_orbit(&product.inner, satellite, &options))
        .map(Into::into)
        .map_err(to_orbit_fit_err)
}

/// Fit one satellite from a parsed SP3 product with an explicit UT1 validity mode.
#[pyfunction]
#[pyo3(signature = (product, satellite, options=None, mode=PyValidityMode::default()))]
fn fit_sp3_precise_orbit_with_validity(
    product: &PySp3,
    satellite: &str,
    options: Option<&PyOrbitFitOptions>,
    mode: PyValidityMode,
) -> PyResult<(PyOrbitFitReport, Option<&'static str>)> {
    let satellite = parse_satellite(satellite)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| {
        core_fit_sp3_precise_orbit_with_validity(&product.inner, satellite, &options, mode.into())
    })
    .map(validated_report)
    .map_err(to_orbit_fit_err)
}

/// Fit one satellite from a parsed SP3 product with an arc-start initial-state seed.
#[pyfunction]
#[pyo3(signature = (product, satellite, initial_state, options=None))]
fn fit_sp3_precise_orbit_with_initial_state(
    product: &PySp3,
    satellite: &str,
    initial_state: &PyCartesianState,
    options: Option<&PyOrbitFitOptions>,
) -> PyResult<PyOrbitFitReport> {
    let satellite = parse_satellite(satellite)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| {
        core_fit_sp3_precise_orbit_with_initial_state(
            &product.inner,
            satellite,
            *initial_state.inner(),
            &options,
        )
    })
    .map(Into::into)
    .map_err(to_orbit_fit_err)
}

/// Fit one satellite from a parsed SP3 product with an initial-state seed and UT1 validity mode.
#[pyfunction]
#[pyo3(signature = (product, satellite, initial_state, options=None, mode=PyValidityMode::default()))]
fn fit_sp3_precise_orbit_with_initial_state_with_validity(
    product: &PySp3,
    satellite: &str,
    initial_state: &PyCartesianState,
    options: Option<&PyOrbitFitOptions>,
    mode: PyValidityMode,
) -> PyResult<(PyOrbitFitReport, Option<&'static str>)> {
    let satellite = parse_satellite(satellite)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| {
        core_fit_sp3_precise_orbit_with_initial_state_with_validity(
            &product.inner,
            satellite,
            *initial_state.inner(),
            &options,
            mode.into(),
        )
    })
    .map(validated_report)
    .map_err(to_orbit_fit_err)
}

/// Fit selected satellites from a parsed SP3 product.
#[pyfunction]
#[pyo3(signature = (product, satellites, options=None))]
fn fit_sp3_precise_orbits(
    product: &PySp3,
    satellites: Vec<String>,
    options: Option<&PyOrbitFitOptions>,
) -> PyResult<PyOrbitFitReport> {
    let satellites = parse_satellites(&satellites)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| core_fit_sp3_precise_orbits(&product.inner, &satellites, &options))
        .map(Into::into)
        .map_err(to_orbit_fit_err)
}

/// Fit selected satellites from a parsed SP3 product with an explicit UT1 validity mode.
#[pyfunction]
#[pyo3(signature = (product, satellites, options=None, mode=PyValidityMode::default()))]
fn fit_sp3_precise_orbits_with_validity(
    product: &PySp3,
    satellites: Vec<String>,
    options: Option<&PyOrbitFitOptions>,
    mode: PyValidityMode,
) -> PyResult<(PyOrbitFitReport, Option<&'static str>)> {
    let satellites = parse_satellites(&satellites)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| {
        core_fit_sp3_precise_orbits_with_validity(
            &product.inner,
            &satellites,
            &options,
            mode.into(),
        )
    })
    .map(validated_report)
    .map_err(to_orbit_fit_err)
}

/// Fit every satellite in a parsed SP3 product.
#[pyfunction]
#[pyo3(signature = (product, options=None))]
fn fit_all_sp3_precise_orbits(
    product: &PySp3,
    options: Option<&PyOrbitFitOptions>,
) -> PyResult<PyOrbitFitReport> {
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| core_fit_all_sp3_precise_orbits(&product.inner, &options))
        .map(Into::into)
        .map_err(to_orbit_fit_err)
}

/// Fit every satellite in a parsed SP3 product with an explicit UT1 validity mode.
#[pyfunction]
#[pyo3(signature = (product, options=None, mode=PyValidityMode::default()))]
fn fit_all_sp3_precise_orbits_with_validity(
    product: &PySp3,
    options: Option<&PyOrbitFitOptions>,
    mode: PyValidityMode,
) -> PyResult<(PyOrbitFitReport, Option<&'static str>)> {
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| {
        core_fit_all_sp3_precise_orbits_with_validity(&product.inner, &options, mode.into())
    })
    .map(validated_report)
    .map_err(to_orbit_fit_err)
}

/// Fit one satellite from a parsed ECEF SP3 product.
#[pyfunction]
#[pyo3(signature = (product, satellite, options=None, *, orientation_provider=None))]
fn fit_sp3_ecef_precise_orbit(
    product: &PySp3,
    satellite: &str,
    options: Option<&PyOrbitFitOptions>,
    orientation_provider: Option<&PyIers2010EarthOrientationProvider>,
) -> PyResult<PyOrbitFitReport> {
    let satellite = parse_satellite(satellite)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    with_orientation_provider(orientation_provider, PyValidityMode::STRICT, |provider| {
        detached(|| core_fit_sp3_ecef_precise_orbit(&product.inner, satellite, provider, &options))
            .map(Into::into)
            .map_err(to_orbit_fit_err)
    })
}

/// Fit one satellite from a parsed ECEF SP3 product with an explicit UT1 validity mode.
#[pyfunction]
#[pyo3(signature = (product, satellite, options=None, mode=PyValidityMode::default(), *, orientation_provider=None))]
fn fit_sp3_ecef_precise_orbit_with_validity(
    product: &PySp3,
    satellite: &str,
    options: Option<&PyOrbitFitOptions>,
    mode: PyValidityMode,
    orientation_provider: Option<&PyIers2010EarthOrientationProvider>,
) -> PyResult<(PyOrbitFitReport, Option<&'static str>)> {
    let satellite = parse_satellite(satellite)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    with_orientation_provider(orientation_provider, mode, |provider| {
        detached(|| {
            core_fit_sp3_ecef_precise_orbit_with_validity(
                &product.inner,
                satellite,
                provider,
                &options,
                mode.into(),
            )
        })
        .map(validated_report)
        .map_err(to_orbit_fit_err)
    })
}

/// Fit selected satellites from a parsed ECEF SP3 product.
#[pyfunction]
#[pyo3(signature = (product, satellites, options=None, *, orientation_provider=None))]
fn fit_sp3_ecef_precise_orbits(
    product: &PySp3,
    satellites: Vec<String>,
    options: Option<&PyOrbitFitOptions>,
    orientation_provider: Option<&PyIers2010EarthOrientationProvider>,
) -> PyResult<PyOrbitFitReport> {
    let satellites = parse_satellites(&satellites)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    with_orientation_provider(orientation_provider, PyValidityMode::STRICT, |provider| {
        detached(|| {
            core_fit_sp3_ecef_precise_orbits(&product.inner, &satellites, provider, &options)
        })
        .map(Into::into)
        .map_err(to_orbit_fit_err)
    })
}

/// Fit selected satellites from a parsed ECEF SP3 product with an explicit UT1 validity mode.
#[pyfunction]
#[pyo3(signature = (product, satellites, options=None, mode=PyValidityMode::default(), *, orientation_provider=None))]
fn fit_sp3_ecef_precise_orbits_with_validity(
    product: &PySp3,
    satellites: Vec<String>,
    options: Option<&PyOrbitFitOptions>,
    mode: PyValidityMode,
    orientation_provider: Option<&PyIers2010EarthOrientationProvider>,
) -> PyResult<(PyOrbitFitReport, Option<&'static str>)> {
    let satellites = parse_satellites(&satellites)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    with_orientation_provider(orientation_provider, mode, |provider| {
        detached(|| {
            core_fit_sp3_ecef_precise_orbits_with_validity(
                &product.inner,
                &satellites,
                provider,
                &options,
                mode.into(),
            )
        })
        .map(validated_report)
        .map_err(to_orbit_fit_err)
    })
}

/// Fit every satellite in a parsed ECEF SP3 product.
#[pyfunction]
#[pyo3(signature = (product, options=None, *, orientation_provider=None))]
fn fit_all_sp3_ecef_precise_orbits(
    product: &PySp3,
    options: Option<&PyOrbitFitOptions>,
    orientation_provider: Option<&PyIers2010EarthOrientationProvider>,
) -> PyResult<PyOrbitFitReport> {
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    with_orientation_provider(orientation_provider, PyValidityMode::STRICT, |provider| {
        detached(|| core_fit_all_sp3_ecef_precise_orbits(&product.inner, provider, &options))
            .map(Into::into)
            .map_err(to_orbit_fit_err)
    })
}

/// Fit every satellite in a parsed ECEF SP3 product with an explicit UT1 validity mode.
#[pyfunction]
#[pyo3(signature = (product, options=None, mode=PyValidityMode::default(), *, orientation_provider=None))]
fn fit_all_sp3_ecef_precise_orbits_with_validity(
    product: &PySp3,
    options: Option<&PyOrbitFitOptions>,
    mode: PyValidityMode,
    orientation_provider: Option<&PyIers2010EarthOrientationProvider>,
) -> PyResult<(PyOrbitFitReport, Option<&'static str>)> {
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    with_orientation_provider(orientation_provider, mode, |provider| {
        detached(|| {
            core_fit_all_sp3_ecef_precise_orbits_with_validity(
                &product.inner,
                provider,
                &options,
                mode.into(),
            )
        })
        .map(validated_report)
        .map_err(to_orbit_fit_err)
    })
}

/// Fit one satellite from precise ephemeris sample handles.
#[pyfunction]
#[pyo3(signature = (samples, satellite, options=None))]
fn fit_precise_ephemeris_sample_orbit(
    py: Python<'_>,
    samples: Vec<Py<PyPreciseEphemerisSample>>,
    satellite: &str,
    options: Option<&PyOrbitFitOptions>,
) -> PyResult<PyOrbitFitReport> {
    let samples = samples
        .iter()
        .map(|sample| sample.borrow(py).to_core())
        .collect::<Vec<_>>();
    let satellite = parse_satellite(satellite)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| core_fit_precise_ephemeris_sample_orbit(&samples, satellite, &options))
        .map(Into::into)
        .map_err(to_orbit_fit_err)
}

/// Fit one satellite from precise ephemeris sample handles with an explicit UT1 validity mode.
#[pyfunction]
#[pyo3(signature = (samples, satellite, options=None, mode=PyValidityMode::default()))]
fn fit_precise_ephemeris_sample_orbit_with_validity(
    py: Python<'_>,
    samples: Vec<Py<PyPreciseEphemerisSample>>,
    satellite: &str,
    options: Option<&PyOrbitFitOptions>,
    mode: PyValidityMode,
) -> PyResult<(PyOrbitFitReport, Option<&'static str>)> {
    let samples = samples
        .iter()
        .map(|sample| sample.borrow(py).to_core())
        .collect::<Vec<_>>();
    let satellite = parse_satellite(satellite)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| {
        core_fit_precise_ephemeris_sample_orbit_with_validity(
            &samples,
            satellite,
            &options,
            mode.into(),
        )
    })
    .map(validated_report)
    .map_err(to_orbit_fit_err)
}

/// Fit one satellite from precise ephemeris samples with an arc-start initial-state seed.
#[pyfunction]
#[pyo3(signature = (samples, satellite, initial_state, options=None))]
fn fit_precise_ephemeris_sample_orbit_with_initial_state(
    py: Python<'_>,
    samples: Vec<Py<PyPreciseEphemerisSample>>,
    satellite: &str,
    initial_state: &PyCartesianState,
    options: Option<&PyOrbitFitOptions>,
) -> PyResult<PyOrbitFitReport> {
    let samples = samples
        .iter()
        .map(|sample| sample.borrow(py).to_core())
        .collect::<Vec<_>>();
    let satellite = parse_satellite(satellite)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| {
        core_fit_precise_ephemeris_sample_orbit_with_initial_state(
            &samples,
            satellite,
            *initial_state.inner(),
            &options,
        )
    })
    .map(Into::into)
    .map_err(to_orbit_fit_err)
}

/// Fit one satellite from precise ephemeris samples with an initial-state seed and UT1 validity mode.
#[pyfunction]
#[pyo3(signature = (samples, satellite, initial_state, options=None, mode=PyValidityMode::default()))]
fn fit_precise_ephemeris_sample_orbit_with_initial_state_with_validity(
    py: Python<'_>,
    samples: Vec<Py<PyPreciseEphemerisSample>>,
    satellite: &str,
    initial_state: &PyCartesianState,
    options: Option<&PyOrbitFitOptions>,
    mode: PyValidityMode,
) -> PyResult<(PyOrbitFitReport, Option<&'static str>)> {
    let samples = samples
        .iter()
        .map(|sample| sample.borrow(py).to_core())
        .collect::<Vec<_>>();
    let satellite = parse_satellite(satellite)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| {
        core_fit_precise_ephemeris_sample_orbit_with_initial_state_with_validity(
            &samples,
            satellite,
            *initial_state.inner(),
            &options,
            mode.into(),
        )
    })
    .map(validated_report)
    .map_err(to_orbit_fit_err)
}

/// Fit selected satellites from precise ephemeris sample handles.
#[pyfunction]
#[pyo3(signature = (samples, satellites, options=None))]
fn fit_precise_ephemeris_sample_orbits(
    py: Python<'_>,
    samples: Vec<Py<PyPreciseEphemerisSample>>,
    satellites: Vec<String>,
    options: Option<&PyOrbitFitOptions>,
) -> PyResult<PyOrbitFitReport> {
    let samples = samples
        .iter()
        .map(|sample| sample.borrow(py).to_core())
        .collect::<Vec<_>>();
    let satellites = parse_satellites(&satellites)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| core_fit_precise_ephemeris_sample_orbits(&samples, &satellites, &options))
        .map(Into::into)
        .map_err(to_orbit_fit_err)
}

/// Fit selected satellites from precise ephemeris samples with an explicit UT1 validity mode.
#[pyfunction]
#[pyo3(signature = (samples, satellites, options=None, mode=PyValidityMode::default()))]
fn fit_precise_ephemeris_sample_orbits_with_validity(
    py: Python<'_>,
    samples: Vec<Py<PyPreciseEphemerisSample>>,
    satellites: Vec<String>,
    options: Option<&PyOrbitFitOptions>,
    mode: PyValidityMode,
) -> PyResult<(PyOrbitFitReport, Option<&'static str>)> {
    let samples = samples
        .iter()
        .map(|sample| sample.borrow(py).to_core())
        .collect::<Vec<_>>();
    let satellites = parse_satellites(&satellites)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| {
        core_fit_precise_ephemeris_sample_orbits_with_validity(
            &samples,
            &satellites,
            &options,
            mode.into(),
        )
    })
    .map(validated_report)
    .map_err(to_orbit_fit_err)
}

/// Fit one satellite from ECEF state samples paired with Earth orientation.
#[pyfunction]
#[pyo3(signature = (samples, satellite, options=None))]
fn fit_precise_ephemeris_state_sample_orbit(
    py: Python<'_>,
    samples: Vec<Py<PyOrientedPreciseEphemerisStateSample>>,
    satellite: &str,
    options: Option<&PyOrbitFitOptions>,
) -> PyResult<PyOrbitFitReport> {
    let samples = samples
        .iter()
        .map(|sample| sample.borrow(py).inner)
        .collect::<Vec<_>>();
    let satellite = parse_satellite(satellite)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| core_fit_precise_ephemeris_state_sample_orbit(&samples, satellite, &options))
        .map(Into::into)
        .map_err(to_orbit_fit_err)
}

/// Fit one satellite from oriented ECEF state samples with an explicit UT1 validity mode.
#[pyfunction]
#[pyo3(signature = (samples, satellite, options=None, mode=PyValidityMode::default()))]
fn fit_precise_ephemeris_state_sample_orbit_with_validity(
    py: Python<'_>,
    samples: Vec<Py<PyOrientedPreciseEphemerisStateSample>>,
    satellite: &str,
    options: Option<&PyOrbitFitOptions>,
    mode: PyValidityMode,
) -> PyResult<(PyOrbitFitReport, Option<&'static str>)> {
    let samples = samples
        .iter()
        .map(|sample| sample.borrow(py).inner)
        .collect::<Vec<_>>();
    let satellite = parse_satellite(satellite)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| {
        core_fit_precise_ephemeris_state_sample_orbit_with_validity(
            &samples,
            satellite,
            &options,
            mode.into(),
        )
    })
    .map(validated_report)
    .map_err(to_orbit_fit_err)
}

/// Fit selected satellites from ECEF state samples paired with Earth orientation.
#[pyfunction]
#[pyo3(signature = (samples, satellites, options=None))]
fn fit_precise_ephemeris_state_sample_orbits(
    py: Python<'_>,
    samples: Vec<Py<PyOrientedPreciseEphemerisStateSample>>,
    satellites: Vec<String>,
    options: Option<&PyOrbitFitOptions>,
) -> PyResult<PyOrbitFitReport> {
    let samples = samples
        .iter()
        .map(|sample| sample.borrow(py).inner)
        .collect::<Vec<_>>();
    let satellites = parse_satellites(&satellites)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| core_fit_precise_ephemeris_state_sample_orbits(&samples, &satellites, &options))
        .map(Into::into)
        .map_err(to_orbit_fit_err)
}

/// Fit selected satellites from oriented ECEF state samples with an explicit UT1 validity mode.
#[pyfunction]
#[pyo3(signature = (samples, satellites, options=None, mode=PyValidityMode::default()))]
fn fit_precise_ephemeris_state_sample_orbits_with_validity(
    py: Python<'_>,
    samples: Vec<Py<PyOrientedPreciseEphemerisStateSample>>,
    satellites: Vec<String>,
    options: Option<&PyOrbitFitOptions>,
    mode: PyValidityMode,
) -> PyResult<(PyOrbitFitReport, Option<&'static str>)> {
    let samples = samples
        .iter()
        .map(|sample| sample.borrow(py).inner)
        .collect::<Vec<_>>();
    let satellites = parse_satellites(&satellites)?;
    let options = options.map(PyOrbitFitOptions::inner).unwrap_or_default();
    detached(|| {
        core_fit_precise_ephemeris_state_sample_orbits_with_validity(
            &samples,
            &satellites,
            &options,
            mode.into(),
        )
    })
    .map(validated_report)
    .map_err(to_orbit_fit_err)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOrbitFitEstimator>()?;
    m.add_class::<PyTrustRegionSolve>()?;
    m.add_class::<PyOrbitFitOptions>()?;
    m.add_class::<PyOrbitFitCovariance>()?;
    m.add_class::<PyOrbitFitSolution>()?;
    m.add_class::<PyOrbitArcSpan>()?;
    m.add_class::<PyOrbitResidualStats>()?;
    m.add_class::<PyOrbitResidualLedger>()?;
    m.add_class::<PyOrbitFitReport>()?;
    m.add_class::<PyUt1ProviderRole>()?;
    m.add_class::<PyOrientedPreciseEphemerisStateSample>()?;
    m.add_function(wrap_pyfunction!(fit_sp3_precise_orbit, m)?)?;
    m.add_function(wrap_pyfunction!(fit_sp3_precise_orbit_with_validity, m)?)?;
    m.add_function(wrap_pyfunction!(
        fit_sp3_precise_orbit_with_initial_state,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        fit_sp3_precise_orbit_with_initial_state_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(fit_sp3_precise_orbits, m)?)?;
    m.add_function(wrap_pyfunction!(fit_sp3_precise_orbits_with_validity, m)?)?;
    m.add_function(wrap_pyfunction!(fit_all_sp3_precise_orbits, m)?)?;
    m.add_function(wrap_pyfunction!(
        fit_all_sp3_precise_orbits_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(fit_sp3_ecef_precise_orbit, m)?)?;
    m.add_function(wrap_pyfunction!(
        fit_sp3_ecef_precise_orbit_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(fit_sp3_ecef_precise_orbits, m)?)?;
    m.add_function(wrap_pyfunction!(
        fit_sp3_ecef_precise_orbits_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(fit_all_sp3_ecef_precise_orbits, m)?)?;
    m.add_function(wrap_pyfunction!(
        fit_all_sp3_ecef_precise_orbits_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(fit_precise_ephemeris_sample_orbit, m)?)?;
    m.add_function(wrap_pyfunction!(
        fit_precise_ephemeris_sample_orbit_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        fit_precise_ephemeris_sample_orbit_with_initial_state,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        fit_precise_ephemeris_sample_orbit_with_initial_state_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(fit_precise_ephemeris_sample_orbits, m)?)?;
    m.add_function(wrap_pyfunction!(
        fit_precise_ephemeris_sample_orbits_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        fit_precise_ephemeris_state_sample_orbit,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        fit_precise_ephemeris_state_sample_orbit_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        fit_precise_ephemeris_state_sample_orbits,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        fit_precise_ephemeris_state_sample_orbits_with_validity,
        m
    )?)?;
    Ok(())
}
