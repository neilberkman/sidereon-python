//! Multi-epoch static positioning binding.
//!
//! Static epochs are built from the binding's existing [`SppConfig`] marshaling,
//! then forwarded to [`sidereon_core::positioning::solve_static`]. The binding
//! does no measurement modeling of its own.

use numpy::ndarray::Array2;
use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule};
use sidereon_core::astro::math::least_squares::Status;
use sidereon_core::positioning::{
    solve_static as core_solve_static, QzssClock, RejectedSat, RobustConfig, SolveInputs,
    StaticCovariance, StaticEpoch, StaticInfluenceStatus, StaticSolution, StaticSolveOptions,
    TroposphereModel,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};

use crate::any_source::{with_borrowed_source, with_source};
use crate::events::PyWgs84Geodetic;
use crate::geometry_quality::PyGeometryQuality;
use crate::ionex::PyNequickGArithmetic;
use crate::least_squares::PyTrustRegionSubproblem;
use crate::marshal::{mat3_to_array, PyGnssSystem};
use crate::np_array;
use crate::qc::PySolutionValidationOptions;
use crate::spp::{
    check_met_is_read, check_nequick_g_arithmetic, given, rejected_rows,
    rejected_rows_with_details, solve_policy, IonosphereSwitch, PyQzssClock, PySppConfig,
    PySppRobustConfig, PyTroposphereModel, StatedModels,
};

type PyStaticEpochInfluence = (
    usize,
    usize,
    &'static str,
    Option<[f64; 3]>,
    Option<f64>,
    Option<f64>,
    f64,
);

type PyRejectedSatelliteRow = (String, &'static str, Option<(f64, f64)>);
type PyRejectedSatelliteRowsByEpoch = Vec<Vec<PyRejectedSatelliteRow>>;

fn rejected_rows_by_epoch_with_details(
    rejected: &[Vec<RejectedSat>],
) -> PyRejectedSatelliteRowsByEpoch {
    rejected
        .iter()
        .map(|epoch| rejected_rows_with_details(epoch.as_slice()))
        .collect()
}
type PyStaticSatelliteInfluence = (
    usize,
    String,
    &'static str,
    Option<[f64; 3]>,
    Option<f64>,
    Option<f64>,
    f64,
    f64,
    f64,
    f64,
);
type PyStaticSatelliteBatchInfluence = (
    String,
    usize,
    &'static str,
    Option<[f64; 3]>,
    Option<f64>,
    Option<f64>,
    f64,
);

/// The label of how a solve ended, shared by the SPP and static metadata.
pub(crate) fn status_label(status: Status) -> &'static str {
    match status {
        Status::GradientTolerance => "gradient_tolerance",
        Status::CostTolerance => "cost_tolerance",
        Status::StepTolerance => "step_tolerance",
        Status::MaxEvaluations => "max_evaluations",
        Status::SelectionSettled => "selection_settled",
        Status::OuterBudgetExhausted => "outer_budget_exhausted",
        Status::OuterOscillation => "outer_oscillation",
    }
}

fn influence_status_label(status: StaticInfluenceStatus) -> &'static str {
    match status {
        StaticInfluenceStatus::Solved => "solved",
        StaticInfluenceStatus::TooFewMeasurements => "too_few_measurements",
        StaticInfluenceStatus::SingularGeometry => "singular_geometry",
        StaticInfluenceStatus::InvalidInput => "invalid_input",
        StaticInfluenceStatus::EphemerisUnavailable => "ephemeris_unavailable",
        StaticInfluenceStatus::SolveFailed => "solve_failed",
    }
}

fn vec_matrix_to_array<'py>(py: Python<'py>, rows: &[Vec<f64>]) -> Bound<'py, PyArray2<f64>> {
    let nrows = rows.len();
    let ncols = rows.first().map_or(0, Vec::len);
    let mut array = Array2::<f64>::zeros((nrows, ncols));
    for (row_index, row) in rows.iter().enumerate() {
        for (col_index, value) in row.iter().enumerate() {
            array[[row_index, col_index]] = *value;
        }
    }
    PyArray2::from_owned_array(py, array)
}

/// One receive epoch for a multi-epoch static positioning solve.
#[pyclass(module = "sidereon._sidereon", name = "StaticEpoch")]
#[derive(Clone)]
pub struct PyStaticEpoch {
    inner: StaticEpoch,
    /// The options the config states for its own solve.
    config: StaticSolveOptions,
    /// The initial position of the config.
    start_m: [f64; 3],
    stated: StatedModels,
    /// The inputs of a config without a model of the ionosphere, for a source with a grid.
    without_model: Option<Box<SolveInputs>>,
}

impl PyStaticEpoch {
    fn stated_robust(&self) -> Option<RobustConfig> {
        self.config.robust
    }

    fn stated_with_geodetic(&self) -> Option<bool> {
        self.stated
            .with_geodetic
            .then_some(self.config.with_geodetic)
    }

    /// The clock of an epoch without a QZSS pseudorange is not used and not compared.
    fn stated_qzss_clock(&self) -> Option<QzssClock> {
        let used = self
            .inner
            .measurements
            .iter()
            .any(|row| row.satellite_id.system == GnssSystem::Qzss);
        (self.stated.qzss_clock && used).then_some(self.config.qzss_clock)
    }

    /// The model of an epoch without the correction is not used and not compared.
    fn stated_troposphere_model(&self) -> Option<TroposphereModel> {
        (self.stated.troposphere_model && self.inner.corrections.troposphere)
            .then_some(self.config.troposphere_model)
    }

    /// The epoch for a solve over `source`, with the ionosphere grid of an
    /// `SbasCorrectedEphemeris` where the config states no model.
    fn over(&self, source: &Bound<'_, PyAny>) -> PyResult<StaticEpoch> {
        let Some(inputs) = &self.without_model else {
            return Ok(self.inner.clone());
        };
        let mut epoch = StaticEpoch::from_solve_inputs(crate::spp::with_sbas_grid(
            (**inputs).clone(),
            self.stated.ionosphere,
            source,
        )?);
        epoch.weights.clone_from(&self.inner.weights);
        Ok(epoch)
    }
}

/// The value of one setting for the whole solve: the one the options state, else
/// the one the epochs state. Refuses an epoch that states another one.
fn shared_setting<T: Copy + PartialEq>(
    name: &str,
    option: Option<T>,
    epochs: &[PyStaticEpoch],
    stated: impl Fn(&PyStaticEpoch) -> Option<T>,
) -> PyResult<Option<T>> {
    let mut shared = option.map(|value| (value, "StaticSolveOptions".to_string()));
    for (index, epoch) in epochs.iter().enumerate() {
        let Some(value) = stated(epoch) else {
            continue;
        };
        match &shared {
            Some((other, owner)) if *other != value => {
                return Err(PyValueError::new_err(format!(
                    "epoch {index}: the config states {name} other than {owner}; \
                     a static solve has one for all epochs"
                )));
            }
            Some(_) => {}
            None => shared = Some((value, format!("epoch {index}"))),
        }
    }
    Ok(shared.map(|(value, _)| value))
}

#[pymethods]
impl PyStaticEpoch {
    /// Build a static epoch from an existing SPP config.
    ///
    /// The observations, the times, the initial clock and the measurement model
    /// are taken from the config. All epochs share one position and one set of
    /// `StaticSolveOptions`. The solve starts at the initial position of the options, or
    /// at that of the config of the first epoch when they state none. A `robust`,
    /// `with_geodetic`, `qzss_clock` or `troposphere_model` that the config states
    /// is taken for the solve when the options do not state it;
    /// `solve_static` refuses epochs that state different ones. An empty `weights`
    /// raises `ValueError`.
    #[new]
    #[pyo3(signature = (config, weights=None))]
    fn new(config: &PySppConfig, weights: Option<Vec<f64>>) -> PyResult<Self> {
        if weights.as_ref().is_some_and(Vec::is_empty) {
            return Err(PyValueError::new_err("weights must not be empty"));
        }
        let stated = config.stated_models();
        let inputs = config.to_inputs();
        let without_model = (!config.states_ionosphere_model()).then(|| Box::new(inputs.clone()));
        let config = StaticSolveOptions::from_solve_inputs(&inputs, config.with_geodetic_flag());
        let start_m = config.initial_position_m;
        let mut inner = StaticEpoch::from_solve_inputs(inputs);
        inner.weights = weights;
        Ok(Self {
            inner,
            config,
            start_m,
            stated,
            without_model,
        })
    }

    /// Number of pseudorange measurements in the epoch.
    #[getter]
    fn measurement_count(&self) -> usize {
        self.inner.measurements.len()
    }

    /// Receive epoch, seconds since J2000 in the ephemeris time scale.
    #[getter]
    fn t_rx_j2000_s(&self) -> f64 {
        self.inner.t_rx_j2000_s
    }

    /// GPS second of day for the receive epoch.
    #[getter]
    fn t_rx_second_of_day_s(&self) -> f64 {
        self.inner.t_rx_second_of_day_s
    }

    /// Fractional day of year for the receive epoch.
    #[getter]
    fn day_of_year(&self) -> f64 {
        self.inner.day_of_year
    }

    /// Initial receiver clock range bias for this epoch, metres.
    #[getter]
    fn clock_initial_m(&self) -> f64 {
        self.inner.clock_initial_m
    }

    /// Optional row weight multipliers.
    #[getter]
    fn weights(&self) -> Option<Vec<f64>> {
        self.inner.weights.clone()
    }

    /// Which pseudorange the epoch carries, from the config it was built
    /// from; the broadcast group delay applies to single-frequency code only.
    #[getter]
    fn pseudorange_code(&self) -> crate::spp::PyPseudorangeCode {
        self.inner.pseudorange_code.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticEpoch(measurements={}, t_rx_j2000_s={})",
            self.inner.measurements.len(),
            self.inner.t_rx_j2000_s
        )
    }
}

/// Options for a multi-epoch static positioning solve.
#[pyclass(module = "sidereon._sidereon", name = "StaticSolveOptions")]
#[derive(Clone, Copy, Default)]
pub struct PyStaticSolveOptions {
    inner: StaticSolveOptions,
    states_start: bool,
    stated: StatedModels,
}

impl PyStaticSolveOptions {
    /// The options with the settings that only the epochs state.
    fn with_epoch_settings(&self, epochs: &[PyStaticEpoch]) -> PyResult<StaticSolveOptions> {
        let mut options = self.inner;
        options.robust = shared_setting(
            "robust",
            options.robust,
            epochs,
            PyStaticEpoch::stated_robust,
        )?;
        let qzss_clock = shared_setting(
            "qzss_clock",
            self.stated.qzss_clock.then_some(options.qzss_clock),
            epochs,
            PyStaticEpoch::stated_qzss_clock,
        )?;
        let troposphere_model = shared_setting(
            "troposphere_model",
            self.stated
                .troposphere_model
                .then_some(options.troposphere_model),
            epochs,
            PyStaticEpoch::stated_troposphere_model,
        )?;
        let with_geodetic = shared_setting(
            "with_geodetic",
            self.stated.with_geodetic.then_some(options.with_geodetic),
            epochs,
            PyStaticEpoch::stated_with_geodetic,
        )?;
        for (index, epoch) in epochs.iter().enumerate() {
            check_met_is_read(
                &format!("epoch {index}: "),
                epoch.inner.corrections,
                epoch.inner.met,
                troposphere_model,
            )?;
        }
        if let (false, Some(first)) = (self.states_start, epochs.first()) {
            options.initial_position_m = first.start_m;
        }
        options.with_geodetic = with_geodetic.unwrap_or(options.with_geodetic);
        options.qzss_clock = qzss_clock.unwrap_or(options.qzss_clock);
        options.troposphere_model = troposphere_model.unwrap_or(options.troposphere_model);
        Ok(options)
    }
}

#[pymethods]
impl PyStaticSolveOptions {
    /// Create static solve options.
    ///
    /// Without `initial_position_m` the solve starts at the `initial_guess` of the config
    /// of the first epoch.
    /// A `robust`, `qzss_clock` or `troposphere_model` that is left out is the one
    /// the configs of the epochs state, and the default when none does.
    /// `validation`, a `SolutionValidationOptions`, sets the limits the fix has to
    /// meet; those of `SolutionValidationOptions()` apply when it is left out.
    /// `coarse_search_seeds` starts the solve from that many points near the
    /// surface too. `subproblem` is the method of the trust-region step.
    #[new]
    #[pyo3(signature = (
        initial_position_m=None,
        with_geodetic=None,
        robust=None,
        qzss_clock=None,
        troposphere_model=None,
        *,
        coarse_search_seeds=None,
        validation=None,
        subproblem=PyTrustRegionSubproblem::default(),
    ), text_signature = "(initial_position_m=None, with_geodetic=True, robust=None, qzss_clock=..., troposphere_model=..., *, coarse_search_seeds=None, validation=None, subproblem=...)")]
    #[allow(clippy::too_many_arguments)]
    fn new(
        initial_position_m: Option<[f64; 3]>,
        #[pyo3(from_py_with = given)] with_geodetic: Option<bool>,
        robust: Option<&PySppRobustConfig>,
        #[pyo3(from_py_with = given)] qzss_clock: Option<PyQzssClock>,
        #[pyo3(from_py_with = given)] troposphere_model: Option<PyTroposphereModel>,
        coarse_search_seeds: Option<usize>,
        validation: Option<&PySolutionValidationOptions>,
        subproblem: PyTrustRegionSubproblem,
    ) -> PyResult<Self> {
        let policy = solve_policy(coarse_search_seeds, validation)?;
        let stated = StatedModels {
            qzss_clock: qzss_clock.is_some(),
            troposphere_model: troposphere_model.is_some(),
            with_geodetic: with_geodetic.is_some(),
            ..StatedModels::default()
        };
        let mut inner = StaticSolveOptions::default()
            .with_validation(policy.validation)
            .with_coarse_search_seeds(policy.coarse_search_seeds)
            .with_subproblem(subproblem.into());
        inner.initial_position_m = initial_position_m.unwrap_or(inner.initial_position_m);
        inner.with_geodetic = with_geodetic.unwrap_or(inner.with_geodetic);
        inner.robust = robust.map(PySppRobustConfig::inner);
        inner.qzss_clock = qzss_clock.unwrap_or_default().into();
        inner.troposphere_model = troposphere_model.unwrap_or_default().into();
        Ok(Self {
            inner,
            states_start: initial_position_m.is_some(),
            stated,
        })
    }

    /// The stated initial receiver ECEF position, metres, or `None`.
    #[getter]
    fn initial_position_m(&self) -> Option<[f64; 3]> {
        self.states_start.then_some(self.inner.initial_position_m)
    }

    /// Whether the solution includes geodetic coordinates.
    #[getter]
    fn with_geodetic(&self) -> bool {
        self.inner.with_geodetic
    }

    /// Huber/IRLS config when static robust reweighting is enabled.
    #[getter]
    fn robust(&self) -> Option<PySppRobustConfig> {
        self.inner
            .robust
            .map(|inner: RobustConfig| PySppRobustConfig { inner })
    }

    #[getter]
    fn qzss_clock(&self) -> PyQzssClock {
        self.inner.qzss_clock.into()
    }

    #[getter]
    fn troposphere_model(&self) -> PyTroposphereModel {
        self.inner.troposphere_model.into()
    }

    /// Limits the fix has to meet.
    #[getter]
    fn validation(&self) -> PySolutionValidationOptions {
        self.inner.validation.into()
    }

    /// Number of further starting points near the surface, if any.
    #[getter]
    fn coarse_search_seeds(&self) -> Option<usize> {
        self.inner.coarse_search_seeds
    }

    /// Method of the trust-region step.
    #[getter]
    fn subproblem(&self) -> PyTrustRegionSubproblem {
        self.inner.subproblem.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticSolveOptions(initial_position_m={:?}, with_geodetic={}, qzss_clock={:?}, troposphere_model={:?})",
            self.initial_position_m(),
            self.inner.with_geodetic,
            self.inner.qzss_clock,
            self.inner.troposphere_model
        )
    }
}

/// State covariance for a static solution.
#[pyclass(module = "sidereon._sidereon", name = "StaticCovariance")]
#[derive(Clone)]
pub struct PyStaticCovariance {
    inner: StaticCovariance,
}

impl From<StaticCovariance> for PyStaticCovariance {
    fn from(inner: StaticCovariance) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyStaticCovariance {
    /// Full state covariance in square metres.
    #[getter]
    fn state_m2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        vec_matrix_to_array(py, &self.inner.state_m2)
    }

    /// ECEF position covariance block in square metres.
    #[getter]
    fn position_ecef_m2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.position_ecef_m2)
    }

    /// Local ENU position covariance block in square metres.
    #[getter]
    fn position_enu_m2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.position_enu_m2)
    }

    fn __repr__(&self) -> String {
        format!("StaticCovariance(parameters={})", self.inner.state_m2.len())
    }
}

/// Iteration and redundancy metadata for a static solution.
#[pyclass(module = "sidereon._sidereon", name = "StaticSolutionMetadata")]
#[derive(Clone)]
pub struct PyStaticSolutionMetadata {
    inner: sidereon_core::positioning::StaticSolutionMetadata,
}

impl From<sidereon_core::positioning::StaticSolutionMetadata> for PyStaticSolutionMetadata {
    fn from(inner: sidereon_core::positioning::StaticSolutionMetadata) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyStaticSolutionMetadata {
    /// The UT1 departure a permissive UT1 policy accepted, `before_coverage`
    /// or `after_coverage`; `None` when every UT1 read was inside the table.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.inner.ut1_degraded.map(crate::degrade_reason_label)
    }

    /// Number of accepted trust-region iterations.
    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    /// Whether the final solve reached a convergence criterion.
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    /// Stable termination status label.
    #[getter]
    fn status(&self) -> &'static str {
        status_label(self.inner.status)
    }

    /// Number of robust outer iterations.
    #[getter]
    fn outer_iterations(&self) -> usize {
        self.inner.outer_iterations
    }

    /// Final MAD robust scale, metres, when robust reweighting ran.
    #[getter]
    fn final_robust_scale_m(&self) -> Option<f64> {
        self.inner.final_robust_scale_m
    }

    /// Number of measurements used by the final solve.
    #[getter]
    fn used_measurements(&self) -> usize {
        self.inner.used_measurements
    }

    /// Number of fitted state parameters.
    #[getter]
    fn n_parameters(&self) -> usize {
        self.inner.n_parameters
    }

    /// Degrees of freedom.
    #[getter]
    fn redundancy(&self) -> isize {
        self.inner.redundancy
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticSolutionMetadata(iterations={}, converged={}, redundancy={})",
            self.inner.iterations, self.inner.converged, self.inner.redundancy
        )
    }
}

/// Multi-epoch static receiver solution.
#[pyclass(module = "sidereon._sidereon", name = "StaticSolution")]
pub struct PyStaticSolution {
    inner: StaticSolution,
    extrapolated_sats: Vec<Vec<GnssSatelliteId>>,
}

#[pymethods]
impl PyStaticSolution {
    /// ECEF receiver position as a numpy `(3,)` array, metres.
    #[getter]
    fn position<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(
            py,
            &[
                self.inner.position.x_m,
                self.inner.position.y_m,
                self.inner.position.z_m,
            ],
        )
    }

    /// ECEF X coordinate, metres.
    #[getter]
    fn x_m(&self) -> f64 {
        self.inner.position.x_m
    }

    /// ECEF Y coordinate, metres.
    #[getter]
    fn y_m(&self) -> f64 {
        self.inner.position.y_m
    }

    /// ECEF Z coordinate, metres.
    #[getter]
    fn z_m(&self) -> f64 {
        self.inner.position.z_m
    }

    /// Geodetic solution if requested.
    #[getter]
    fn geodetic(&self) -> Option<PyWgs84Geodetic> {
        self.inner.geodetic.map(PyWgs84Geodetic::from_core)
    }

    /// Epoch-local receiver clocks as `(epoch_index, system, clock_s)`.
    #[getter]
    fn per_epoch_clock(&self) -> Vec<(usize, PyGnssSystem, f64)> {
        self.inner
            .per_epoch_clock
            .iter()
            .map(|clock| (clock.epoch_index, clock.system.into(), clock.clock_s))
            .collect()
    }

    /// State and position covariance blocks.
    #[getter]
    fn covariance(&self) -> PyStaticCovariance {
        self.inner.covariance.clone().into()
    }

    /// Post-fit residual rows as `(epoch_index, satellite, residual_m, base_weight, effective_weight, robust_weight_ratio)`.
    #[getter]
    fn residuals_m(&self) -> Vec<(usize, String, f64, f64, f64, f64)> {
        self.inner
            .residuals_m
            .iter()
            .map(|residual| {
                (
                    residual.epoch_index,
                    residual.satellite_id.to_string(),
                    residual.residual_m,
                    residual.base_weight,
                    residual.effective_weight,
                    residual.robust_weight_ratio,
                )
            })
            .collect()
    }

    /// Residual RMS in metres.
    #[getter]
    fn residual_rms_m(&self) -> f64 {
        self.inner.residual_rms_m()
    }

    /// Used satellites by epoch, in solver row order.
    #[getter]
    fn used_sats(&self) -> Vec<Vec<String>> {
        self.inner
            .used_sats
            .iter()
            .map(|epoch| epoch.iter().map(ToString::to_string).collect())
            .collect()
    }

    /// The used satellites of each epoch whose state the solve extrapolated from
    /// outside the records of a precise product, as in
    /// `SppSolution.extrapolated_sats`.
    #[getter]
    fn extrapolated_sats(&self) -> Vec<Vec<String>> {
        self.extrapolated_sats
            .iter()
            .map(|epoch| epoch.iter().map(ToString::to_string).collect())
            .collect()
    }

    /// Rejected satellites by epoch as `(satellite, reason)` rows, the reason
    /// being the core `RejectionReason` variant name. An ionosphere-corrected
    /// epoch excludes a satellite it has no carrier frequency for with
    /// `IonosphereCarrierUnresolved` and keeps its other satellites.
    #[getter]
    fn rejected_sats(&self) -> Vec<Vec<(String, &'static str)>> {
        self.inner
            .rejected_sats
            .iter()
            .map(|epoch| rejected_rows(epoch.as_slice()))
            .collect()
    }

    /// Rejected satellites by epoch with SSR orbit and clock correction sizes.
    #[getter]
    fn rejected_sats_with_details(&self) -> PyRejectedSatelliteRowsByEpoch {
        rejected_rows_by_epoch_with_details(&self.inner.rejected_sats)
    }

    /// Leave-one-epoch diagnostics as tuple rows.
    #[getter]
    fn per_epoch_influence(&self) -> Vec<PyStaticEpochInfluence> {
        self.inner
            .per_epoch_influence
            .iter()
            .map(|row| {
                (
                    row.epoch_index,
                    row.omitted_measurements,
                    influence_status_label(row.status),
                    row.position_delta_m,
                    row.position_delta_norm_m,
                    row.residual_rms_m,
                    row.min_robust_weight_ratio,
                )
            })
            .collect()
    }

    /// Leave-one-satellite diagnostics as tuple rows.
    #[getter]
    fn per_satellite_influence(&self) -> Vec<PyStaticSatelliteInfluence> {
        self.inner
            .per_satellite_influence
            .iter()
            .map(|row| {
                (
                    row.epoch_index,
                    row.satellite_id.to_string(),
                    influence_status_label(row.status),
                    row.position_delta_m,
                    row.position_delta_norm_m,
                    row.residual_rms_m,
                    row.residual_m,
                    row.base_weight,
                    row.effective_weight,
                    row.robust_weight_ratio,
                )
            })
            .collect()
    }

    /// Leave-one-satellite-across-batch diagnostics as tuple rows.
    #[getter]
    fn per_satellite_batch_influence(&self) -> Vec<PyStaticSatelliteBatchInfluence> {
        self.inner
            .per_satellite_batch_influence
            .iter()
            .map(|row| {
                (
                    row.satellite_id.to_string(),
                    row.omitted_measurements,
                    influence_status_label(row.status),
                    row.position_delta_m,
                    row.position_delta_norm_m,
                    row.residual_rms_m,
                    row.min_robust_weight_ratio,
                )
            })
            .collect()
    }

    /// Geometry observability and covariance-validation diagnostics.
    #[getter]
    fn geometry_quality(&self) -> PyGeometryQuality {
        self.inner.geometry_quality.into()
    }

    /// Iteration and redundancy metadata.
    #[getter]
    fn metadata(&self) -> PyStaticSolutionMetadata {
        self.inner.metadata.clone().into()
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticSolution(position=[{:.3}, {:.3}, {:.3}], epochs={})",
            self.inner.position.x_m,
            self.inner.position.y_m,
            self.inner.position.z_m,
            self.inner.used_sats.len()
        )
    }
}

/// Solve one static receiver position from multiple pseudorange epochs.
///
/// `source` is any ephemeris source. With an `SbasCorrectedEphemeris`, an epoch whose config
/// has no ionosphere coefficients or grid takes the grid of the GEO, as in `solve_spp`.
///
/// `nequick_g_arithmetic`, a `NequickGArithmetic`, chooses how NeQuick-G is
/// evaluated. `FAST` raises `ValueError` unless
/// the config of an epoch corrects the ionosphere of Galileo satellites with NeQuick-G, by its
/// `galileo_nequick` coefficients or by those of a navigation product in the source,
/// or every config states that the correction is off.
///
/// A `robust`, `with_geodetic`, `qzss_clock` or `troposphere_model` that `options`
/// does not state is the one the configs of the epochs state. Raises `ValueError`
/// when configs state different ones or another one than `options`. The model of an
/// epoch without the troposphere correction and the clock of an epoch without a QZSS
/// pseudorange do not count.
#[pyfunction]
#[pyo3(signature = (source, epochs, options=None, *, nequick_g_arithmetic=PyNequickGArithmetic::default()))]
fn solve_static(
    source: &Bound<'_, PyAny>,
    epochs: Vec<PyStaticEpoch>,
    options: Option<&PyStaticSolveOptions>,
    nequick_g_arithmetic: PyNequickGArithmetic,
) -> PyResult<PyStaticSolution> {
    let options = match options {
        Some(options) => options.with_epoch_settings(&epochs)?,
        None => PyStaticSolveOptions::default().with_epoch_settings(&epochs)?,
    };
    let epochs = epochs
        .iter()
        .map(|epoch| epoch.over(source))
        .collect::<PyResult<Vec<_>>>()?;
    if nequick_g_arithmetic != PyNequickGArithmetic::default() {
        let switches: Vec<_> = epochs
            .iter()
            .map(|epoch| {
                IonosphereSwitch::new(
                    epoch.corrections.ionosphere,
                    epoch.galileo_nequick,
                    epoch.sbas_iono.is_some(),
                    epoch.t_rx_j2000_s,
                )
            })
            .collect();
        with_borrowed_source(source, |source| {
            check_nequick_g_arithmetic(nequick_g_arithmetic, &switches, |time| {
                source.has_galileo_set_at(time)
            })
        })??;
    }
    let (inner, extrapolated_sats) = with_source(source, |source| {
        let source = source.solve(nequick_g_arithmetic);
        core_solve_static(&source, &epochs, options).map(|solution| {
            let extrapolated_sats = solution.extrapolated_sats(&source, &epochs);
            (solution, extrapolated_sats)
        })
    })?
    .map_err(crate::static_solve_err)?;
    Ok(PyStaticSolution {
        inner,
        extrapolated_sats,
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStaticEpoch>()?;
    m.add_class::<PyStaticSolveOptions>()?;
    m.add_class::<PyStaticCovariance>()?;
    m.add_class::<PyStaticSolutionMetadata>()?;
    m.add_class::<PyStaticSolution>()?;
    m.add_function(wrap_pyfunction!(solve_static, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn static_rejection_rows_retain_ssr_sizes_in_each_epoch() {
        let satellite_id = sidereon_core::GnssSatelliteId::from_str("G12").expect("satellite");
        let ssr_rejection = RejectedSat {
            satellite_id,
            reason: sidereon_core::positioning::RejectionReason::SsrCorrectionExceedsLimit(
                sidereon_core::ssr::SsrCorrectionSize {
                    orbit_m: 15.5,
                    clock_m: 2.25,
                },
            ),
        };
        let ordinary_rejection = RejectedSat {
            satellite_id,
            reason: sidereon_core::positioning::RejectionReason::LowElevation,
        };

        let rows =
            rejected_rows_by_epoch_with_details(&[vec![ssr_rejection], vec![ordinary_rejection]]);

        assert_eq!(
            rows,
            vec![
                vec![(
                    "G12".to_owned(),
                    "SsrCorrectionExceedsLimit",
                    Some((15.5, 2.25)),
                )],
                vec![("G12".to_owned(), "LowElevation", None)],
            ]
        );
    }
}
