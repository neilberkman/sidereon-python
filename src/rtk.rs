//! RTK baseline binding: static float and validated fixed solves.
//!
//! The RTK epoch input is a structured record (per-satellite base/rover
//! code+phase plus transmit-time satellite positions) that the engine builds
//! from RINEX+SP3 upstream. This binding only MARSHALS that record: Python dicts
//! are deserialized into mirror structs and rebuilt into the `sidereon-core`
//! input types, then handed to `sidereon::solve_rtk_float` /
//! `sidereon::solve_rtk_fixed`. No modeling happens here.

use std::collections::BTreeMap;

use numpy::ndarray::Array2;
use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule};
use pyo3::IntoPyObjectExt;

use sidereon_core::estimation::{EstimateError, EstimateInput, EstimateOutput};
use sidereon_core::positioning::{
    solve_static_reference_station_rinex as core_solve_static_reference_station_rinex,
    RinexSppAssemblySource, RinexSppOptions, StaticReferenceCarrierRinexOptions,
    StaticReferenceCarrierSolution, StaticReferenceCodeSolution, StaticReferenceEpochDiagnostic,
    StaticReferenceFixStatus, StaticReferenceModeError, StaticReferenceModeReport,
    StaticReferenceModeStatus, StaticReferenceStationCovariance, StaticReferenceStationError,
    StaticReferenceStationMode, StaticReferenceStationRinexOptions, StaticReferenceStationSolution,
};
use sidereon_core::rtk::{BaselineReferenceSelection, CycleSlipReceiver};
use sidereon_core::rtk_filter::defaults::{
    AMBIGUITY_TOL_M, HOLD_SIGMA_M, MAX_ITERATIONS, PARTIAL_MIN_AMBIGUITIES, POSITION_TOL_M,
    RATIO_THRESHOLD,
};
use sidereon_core::rtk_filter::{
    build_dual_frequency_rinex_rtk_arc as core_build_dual_frequency_rinex_rtk_arc,
    build_rinex_rtk_arc as core_build_rinex_rtk_arc,
    fix_wide_lane_rtk_arc as core_fix_wide_lane_rtk_arc,
    prepare_ionosphere_free_rtk_arc as core_prepare_ionosphere_free_rtk_arc,
    solve_moving_baseline as core_solve_moving_baseline, solve_rtk_arc as core_solve_rtk_arc,
    solve_static_rtk_arc as core_solve_static_rtk_arc,
    solve_wide_lane_fixed_rtk_arc as core_solve_wide_lane_fixed_rtk_arc, AmbiguityScale,
    AmbiguitySet, CycleSlipOptions, CycleSlipPolicy, CycleSlipSplitArc, DynamicsModel, Epoch,
    FilterState, FixedSolveOpts, FloatBaselineSolution, FloatResidual, FloatSolveOpts,
    IntegerSearchMeta, IntegerStatus as RtkIntegerStatus, MeasModel, MovingBaselineEpoch,
    MovingBaselineEpochSolution, MovingBaselineOpts, MovingBaselineStatus, PartialSearchMeta,
    ReceiverAntennaCalibration, ReceiverAntennaCorrections, ResidualComponentKind,
    ResidualValidationMeta, ResidualValidationOpts, ResidualValidationOutlier, RtkArcConfig,
    RtkArcEpoch, RtkArcEpochSolution, RtkArcObservation, RtkArcPreprocessing, RtkArcSolution,
    RtkDualCycleSlipConfig, RtkDualFrequencyArcEpoch, RtkDualFrequencyObservation,
    RtkDualFrequencySatelliteObservation, RtkIonosphereFreeArcConfig, RtkIonosphereFreeArcSolution,
    RtkRinexArc as CoreRtkRinexArc, RtkRinexArcOptions as CoreRtkRinexArcOptions,
    RtkRinexDualArcOptions, RtkRinexDualFrequencyArc as CoreRtkRinexDualFrequencyArc,
    RtkRinexDualSignalPair, RtkRinexReceiver as CoreRtkRinexReceiver, RtkRinexSignalPair,
    RtkRinexUnresolvedCarrier as CoreRtkRinexUnresolvedCarrier, RtkStaticArcConfig,
    RtkStaticArcSolution, RtkWideLaneArcConfig, RtkWideLaneArcSolution, RtkWideLaneFixedArcConfig,
    RtkWideLaneFixedArcSolution, RtkWideLaneFixedArcSolveConfig, RtkWideLaneFixedStaticArcSolution,
    SatMeas, SearchOpts, StochasticModel, UpdateOpts, ValidatedFixedBaselineSolution,
    ValidatedFixedSolveOpts, WideLaneOptions,
};

use crate::any_source::{with_observables, with_source, AnySource, AssemblyCall};
use crate::estimation_strategy::{PyEstimationStrategy, PyEstimationTechnique};
use crate::exact_time::PyExactEpoch;
use crate::geometry_quality::PyGeometryQuality;
use crate::gil::detached;
use crate::ionex::PyNequickGArithmetic;
use crate::marshal::{check_applies, mat3_to_array, option_py_or_default, PyGnssSystem};
use crate::np_array;
use crate::rinex::PyRinexObs;

// --- input value/config objects -------------------------------------------

/// Integer ambiguity-fix status.
#[pyclass(module = "sidereon._sidereon", name = "IntegerStatus", eq, eq_int)]
#[derive(Clone, Copy, PartialEq)]
#[allow(non_camel_case_types)]
#[allow(clippy::upper_case_acronyms)]
pub(crate) enum PyIntegerStatus {
    /// The ambiguity search accepted an integer fix.
    FIXED,
    /// The ambiguity search rejected the integer fix.
    NOT_FIXED,
}

impl From<RtkIntegerStatus> for PyIntegerStatus {
    fn from(status: RtkIntegerStatus) -> Self {
        match status {
            RtkIntegerStatus::Fixed => PyIntegerStatus::FIXED,
            RtkIntegerStatus::NotFixed => PyIntegerStatus::NOT_FIXED,
        }
    }
}

#[pymethods]
impl PyIntegerStatus {
    fn __repr__(&self) -> &'static str {
        match self {
            PyIntegerStatus::FIXED => "IntegerStatus.FIXED",
            PyIntegerStatus::NOT_FIXED => "IntegerStatus.NOT_FIXED",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// RTK stochastic measurement weighting model.
#[pyclass(module = "sidereon._sidereon", name = "RtkStochasticModel", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(clippy::upper_case_acronyms)]
pub enum PyRtkStochasticModel {
    /// Simple sigma model, optionally elevation weighted.
    SIMPLE,
    /// RTKLIB-compatible stochastic model.
    RTKLIB,
}

impl PyRtkStochasticModel {
    fn from_label(value: &str) -> PyResult<Self> {
        match value {
            "simple" => Ok(Self::SIMPLE),
            "rtklib" => Ok(Self::RTKLIB),
            other => Err(PyValueError::new_err(format!(
                "unknown stochastic model {other:?}; expected \"simple\" or \"rtklib\""
            ))),
        }
    }
}

impl From<StochasticModel> for PyRtkStochasticModel {
    fn from(model: StochasticModel) -> Self {
        match model {
            StochasticModel::Simple { .. } => Self::SIMPLE,
            StochasticModel::Rtklib => Self::RTKLIB,
        }
    }
}

#[pymethods]
impl PyRtkStochasticModel {
    /// Stable lowercase selector accepted as a string alias.
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            PyRtkStochasticModel::SIMPLE => "simple",
            PyRtkStochasticModel::RTKLIB => "rtklib",
        }
    }

    fn __repr__(&self) -> &'static str {
        match self {
            PyRtkStochasticModel::SIMPLE => "RtkStochasticModel.SIMPLE",
            PyRtkStochasticModel::RTKLIB => "RtkStochasticModel.RTKLIB",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

fn extract_stochastic_model(obj: &Bound<'_, PyAny>) -> PyResult<PyRtkStochasticModel> {
    if let Ok(model) = obj.extract::<PyRtkStochasticModel>() {
        return Ok(model);
    }
    PyRtkStochasticModel::from_label(&obj.extract::<String>()?)
}

fn default_rtk_model() -> MeasModel {
    MeasModel {
        code_sigma_m: sidereon_core::rtk_filter::defaults::CODE_SIGMA_M,
        phase_sigma_m: sidereon_core::rtk_filter::defaults::PHASE_SIGMA_M,
        sagnac: sidereon_core::rtk_filter::defaults::SAGNAC,
        stochastic: StochasticModel::Rtklib,
    }
}

fn flat_square_to_array<'py>(
    py: Python<'py>,
    values: &[f64],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = (values.len() as f64).sqrt() as usize;
    if n * n != values.len() {
        return Err(PyValueError::new_err(
            "covariance length is not a square matrix",
        ));
    }
    let mut array = Array2::<f64>::zeros((n, n));
    for row in 0..n {
        for col in 0..n {
            array[[row, col]] = values[row * n + col];
        }
    }
    Ok(PyArray2::from_owned_array(py, array))
}

/// One satellite's base/rover measurements for an RTK epoch.
#[pyclass(module = "sidereon._sidereon", name = "RtkSatMeasurement")]
#[derive(Clone)]
pub struct PyRtkSatMeasurement {
    inner: SatMeas,
}

#[pymethods]
impl PyRtkSatMeasurement {
    /// Create one base/rover code+phase measurement row.
    #[new]
    #[pyo3(signature = (
        sat,
        sd_ambiguity_id,
        base_code_m,
        base_phase_m,
        rover_code_m,
        rover_phase_m,
        base_tx_pos,
        rover_tx_pos,
        pos,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        sat: String,
        sd_ambiguity_id: String,
        base_code_m: f64,
        base_phase_m: f64,
        rover_code_m: f64,
        rover_phase_m: f64,
        base_tx_pos: [f64; 3],
        rover_tx_pos: [f64; 3],
        pos: [f64; 3],
    ) -> Self {
        Self {
            inner: SatMeas {
                sat,
                sd_ambiguity_id,
                base_code_m,
                base_phase_m,
                rover_code_m,
                rover_phase_m,
                base_tx_pos,
                rover_tx_pos,
                pos,
            },
        }
    }

    #[getter]
    fn sat(&self) -> &str {
        &self.inner.sat
    }

    #[getter]
    fn sd_ambiguity_id(&self) -> &str {
        &self.inner.sd_ambiguity_id
    }

    #[getter]
    fn base_code_m(&self) -> f64 {
        self.inner.base_code_m
    }

    #[getter]
    fn base_phase_m(&self) -> f64 {
        self.inner.base_phase_m
    }

    #[getter]
    fn rover_code_m(&self) -> f64 {
        self.inner.rover_code_m
    }

    #[getter]
    fn rover_phase_m(&self) -> f64 {
        self.inner.rover_phase_m
    }

    #[getter]
    fn base_tx_pos(&self) -> [f64; 3] {
        self.inner.base_tx_pos
    }

    #[getter]
    fn rover_tx_pos(&self) -> [f64; 3] {
        self.inner.rover_tx_pos
    }

    #[getter]
    fn pos(&self) -> [f64; 3] {
        self.inner.pos
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkSatMeasurement(sat={:?}, sd_ambiguity_id={:?})",
            self.inner.sat, self.inner.sd_ambiguity_id
        )
    }
}

impl PyRtkSatMeasurement {
    fn to_core(&self) -> SatMeas {
        self.inner.clone()
    }
}

/// One RTK epoch with reference and non-reference satellite rows.
#[pyclass(module = "sidereon._sidereon", name = "RtkEpoch")]
#[derive(Clone)]
pub struct PyRtkEpoch {
    inner: Epoch,
}

#[pymethods]
impl PyRtkEpoch {
    /// Create one RTK epoch.
    #[new]
    #[pyo3(signature = (references, nonref, dt_s, velocity_mps=None))]
    fn new(
        py: Python<'_>,
        references: Vec<Py<PyRtkSatMeasurement>>,
        nonref: Vec<Py<PyRtkSatMeasurement>>,
        dt_s: f64,
        velocity_mps: Option<[f64; 3]>,
    ) -> Self {
        let references = references
            .iter()
            .map(|row| row.borrow(py).to_core())
            .collect();
        let nonref = nonref.iter().map(|row| row.borrow(py).to_core()).collect();
        Self {
            inner: Epoch {
                references,
                nonref,
                velocity_mps,
                dt_s,
            },
        }
    }

    #[getter]
    fn reference_count(&self) -> usize {
        self.inner.references.len()
    }

    #[getter]
    fn nonref_count(&self) -> usize {
        self.inner.nonref.len()
    }

    #[getter]
    fn velocity_mps(&self) -> Option<[f64; 3]> {
        self.inner.velocity_mps
    }

    #[getter]
    fn dt_s(&self) -> f64 {
        self.inner.dt_s
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkEpoch(references={}, nonref={}, dt_s={:.3})",
            self.inner.references.len(),
            self.inner.nonref.len(),
            self.inner.dt_s
        )
    }
}

impl PyRtkEpoch {
    fn to_core(&self) -> Epoch {
        self.inner.clone()
    }
}

/// RTK measurement weighting and correction model.
#[pyclass(module = "sidereon._sidereon", name = "RtkMeasurementModel")]
#[derive(Clone, Copy)]
pub struct PyRtkMeasurementModel {
    inner: MeasModel,
}

#[pymethods]
impl PyRtkMeasurementModel {
    /// Create an RTK measurement model.
    ///
    /// `elevation_weighting` applies only with the `SIMPLE` stochastic model and
    /// raises `ValueError` with `RTKLIB`, which always weights by elevation.
    #[new]
    #[pyo3(signature = (
        code_sigma_m,
        phase_sigma_m,
        sagnac=sidereon_core::rtk_filter::defaults::SAGNAC,
        stochastic=PyRtkStochasticModel::SIMPLE,
        elevation_weighting=false,
    ), text_signature = "(code_sigma_m, phase_sigma_m, sagnac=True, stochastic=..., elevation_weighting=False)")]
    fn new(
        code_sigma_m: f64,
        phase_sigma_m: f64,
        sagnac: bool,
        #[pyo3(from_py_with = extract_stochastic_model)] stochastic: PyRtkStochasticModel,
        elevation_weighting: bool,
    ) -> PyResult<Self> {
        if stochastic == PyRtkStochasticModel::RTKLIB {
            check_applies(
                "the SIMPLE stochastic model",
                &[("elevation_weighting", elevation_weighting)],
            )?;
        }
        let stochastic = match stochastic {
            PyRtkStochasticModel::SIMPLE => StochasticModel::Simple {
                elevation_weighting,
            },
            PyRtkStochasticModel::RTKLIB => StochasticModel::Rtklib,
        };
        Ok(Self {
            inner: MeasModel {
                code_sigma_m,
                phase_sigma_m,
                sagnac,
                stochastic,
            },
        })
    }

    #[getter]
    fn code_sigma_m(&self) -> f64 {
        self.inner.code_sigma_m
    }

    #[getter]
    fn phase_sigma_m(&self) -> f64 {
        self.inner.phase_sigma_m
    }

    #[getter]
    fn sagnac(&self) -> bool {
        self.inner.sagnac
    }

    #[getter]
    fn stochastic(&self) -> PyRtkStochasticModel {
        PyRtkStochasticModel::from(self.inner.stochastic)
    }

    #[getter]
    fn elevation_weighting(&self) -> bool {
        match self.inner.stochastic {
            StochasticModel::Simple {
                elevation_weighting,
            } => elevation_weighting,
            StochasticModel::Rtklib => false,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkMeasurementModel(code_sigma_m={:.3}, phase_sigma_m={:.5}, stochastic={:?})",
            self.inner.code_sigma_m,
            self.inner.phase_sigma_m,
            self.stochastic().label()
        )
    }
}

/// Iteration controls for an RTK float solve.
#[pyclass(module = "sidereon._sidereon", name = "RtkFloatOptions")]
#[derive(Clone, Copy)]
pub struct PyRtkFloatOptions {
    inner: FloatSolveOpts,
}

#[pymethods]
impl PyRtkFloatOptions {
    /// Create RTK float solve controls.
    #[new]
    #[pyo3(signature = (position_tol_m=POSITION_TOL_M, ambiguity_tol_m=AMBIGUITY_TOL_M, max_iterations=MAX_ITERATIONS), text_signature = "(position_tol_m=1.0e-4, ambiguity_tol_m=1.0e-4, max_iterations=10)")]
    fn new(position_tol_m: f64, ambiguity_tol_m: f64, max_iterations: usize) -> Self {
        Self {
            inner: FloatSolveOpts {
                position_tol_m,
                ambiguity_tol_m,
                max_iterations,
            },
        }
    }

    #[getter]
    fn position_tol_m(&self) -> f64 {
        self.inner.position_tol_m
    }

    #[getter]
    fn ambiguity_tol_m(&self) -> f64 {
        self.inner.ambiguity_tol_m
    }

    #[getter]
    fn max_iterations(&self) -> usize {
        self.inner.max_iterations
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkFloatOptions(position_tol_m={:.3e}, ambiguity_tol_m={:.3e}, max_iterations={})",
            self.inner.position_tol_m, self.inner.ambiguity_tol_m, self.inner.max_iterations
        )
    }
}

impl Default for PyRtkFloatOptions {
    fn default() -> Self {
        Self::new(POSITION_TOL_M, AMBIGUITY_TOL_M, MAX_ITERATIONS)
    }
}

/// Iteration and integer-search controls for RTK fixed solving.
#[pyclass(module = "sidereon._sidereon", name = "RtkFixedOptions")]
#[derive(Clone, Copy)]
pub struct PyRtkFixedOptions {
    inner: FixedSolveOpts,
}

#[pymethods]
impl PyRtkFixedOptions {
    /// Create RTK fixed solve controls.
    ///
    /// A `partial_min_ambiguities` other than the default raises `ValueError`
    /// without `partial_ambiguity_resolution`.
    #[new]
    #[pyo3(signature = (
        position_tol_m=POSITION_TOL_M,
        ambiguity_tol_m=AMBIGUITY_TOL_M,
        max_iterations=MAX_ITERATIONS,
        ratio_threshold=RATIO_THRESHOLD,
        partial_ambiguity_resolution=sidereon_core::rtk_filter::FixedSolveOpts::default().partial_ambiguity_resolution,
        partial_min_ambiguities=PARTIAL_MIN_AMBIGUITIES,
    ), text_signature = "(position_tol_m=1.0e-4, ambiguity_tol_m=1.0e-4, max_iterations=10, ratio_threshold=3.0, partial_ambiguity_resolution=False, partial_min_ambiguities=4)")]
    fn new(
        position_tol_m: f64,
        ambiguity_tol_m: f64,
        max_iterations: usize,
        ratio_threshold: f64,
        partial_ambiguity_resolution: bool,
        partial_min_ambiguities: usize,
    ) -> PyResult<Self> {
        if !partial_ambiguity_resolution {
            check_applies(
                "partial_ambiguity_resolution=True",
                &[(
                    "partial_min_ambiguities",
                    partial_min_ambiguities != PARTIAL_MIN_AMBIGUITIES,
                )],
            )?;
        }
        Ok(Self {
            inner: FixedSolveOpts {
                position_tol_m,
                ambiguity_tol_m,
                max_iterations,
                ratio_threshold,
                partial_ambiguity_resolution,
                partial_min_ambiguities,
            },
        })
    }

    #[getter]
    fn position_tol_m(&self) -> f64 {
        self.inner.position_tol_m
    }

    #[getter]
    fn ambiguity_tol_m(&self) -> f64 {
        self.inner.ambiguity_tol_m
    }

    #[getter]
    fn max_iterations(&self) -> usize {
        self.inner.max_iterations
    }

    #[getter]
    fn ratio_threshold(&self) -> f64 {
        self.inner.ratio_threshold
    }

    #[getter]
    fn partial_ambiguity_resolution(&self) -> bool {
        self.inner.partial_ambiguity_resolution
    }

    #[getter]
    fn partial_min_ambiguities(&self) -> usize {
        self.inner.partial_min_ambiguities
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkFixedOptions(ratio_threshold={:.3}, partial_ambiguity_resolution={})",
            self.inner.ratio_threshold, self.inner.partial_ambiguity_resolution
        )
    }
}

impl Default for PyRtkFixedOptions {
    fn default() -> Self {
        Self {
            inner: FixedSolveOpts {
                position_tol_m: POSITION_TOL_M,
                ambiguity_tol_m: AMBIGUITY_TOL_M,
                max_iterations: MAX_ITERATIONS,
                ratio_threshold: RATIO_THRESHOLD,
                partial_ambiguity_resolution: false,
                partial_min_ambiguities: PARTIAL_MIN_AMBIGUITIES,
            },
        }
    }
}

/// Residual validation controls for RTK fixed solving.
#[pyclass(module = "sidereon._sidereon", name = "RtkResidualValidationOptions")]
#[derive(Clone, Copy, Default)]
pub struct PyRtkResidualValidationOptions {
    inner: ResidualValidationOpts,
}

#[pymethods]
impl PyRtkResidualValidationOptions {
    /// Create residual-validation controls.
    #[new]
    #[pyo3(signature = (threshold_sigma=None, max_exclusions=ResidualValidationOpts::default().max_exclusions), text_signature = "(threshold_sigma=None, max_exclusions=0)")]
    fn new(threshold_sigma: Option<f64>, max_exclusions: usize) -> Self {
        Self {
            inner: ResidualValidationOpts {
                threshold_sigma,
                max_exclusions,
            },
        }
    }

    #[getter]
    fn threshold_sigma(&self) -> Option<f64> {
        self.inner.threshold_sigma
    }

    #[getter]
    fn max_exclusions(&self) -> usize {
        self.inner.max_exclusions
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkResidualValidationOptions(threshold_sigma={:?}, max_exclusions={})",
            self.inner.threshold_sigma, self.inner.max_exclusions
        )
    }
}

fn validated_fixed_opts_from_py(
    py: Python<'_>,
    float_options: Option<&Py<PyRtkFloatOptions>>,
    fixed_options: Option<&Py<PyRtkFixedOptions>>,
    residual_options: Option<&Py<PyRtkResidualValidationOptions>>,
) -> ValidatedFixedSolveOpts {
    let float = option_py_or_default(
        py,
        float_options,
        |value| value.inner,
        || PyRtkFloatOptions::default().inner,
    );
    let fixed = option_py_or_default(
        py,
        fixed_options,
        |value| value.inner,
        || PyRtkFixedOptions::default().inner,
    );
    let residual = option_py_or_default(
        py,
        residual_options,
        |value| value.inner,
        || PyRtkResidualValidationOptions::default().inner,
    );
    ValidatedFixedSolveOpts {
        float,
        fixed,
        residual,
    }
}

fn antenna_corrections(
    stated: Option<&ReceiverAntennaCorrections>,
) -> Option<PyReceiverAntennaCorrections> {
    stated
        .cloned()
        .map(|inner| PyReceiverAntennaCorrections { inner })
}

/// Complete typed input bundle for an RTK float solve.
#[pyclass(module = "sidereon._sidereon", name = "RtkFloatConfig")]
pub struct PyRtkFloatConfig {
    epochs: Vec<Epoch>,
    base: [f64; 3],
    ambiguity_ids: Vec<String>,
    model: MeasModel,
    initial_baseline_m: [f64; 3],
    opts: FloatSolveOpts,
    receiver_antenna_corrections: Option<ReceiverAntennaCorrections>,
}

#[pymethods]
impl PyRtkFloatConfig {
    /// Create an RTK float solve configuration.
    ///
    /// `receiver_antenna_corrections` moves the observations of both receivers from the
    /// phase centers of their antennas to the reference points.
    #[new]
    #[pyo3(signature = (
        epochs,
        base,
        ambiguity_ids,
        model,
        initial_baseline_m=[0.0; 3],
        options=None,
        receiver_antenna_corrections=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        epochs: Vec<Py<PyRtkEpoch>>,
        base: [f64; 3],
        ambiguity_ids: Vec<String>,
        model: &PyRtkMeasurementModel,
        initial_baseline_m: [f64; 3],
        options: Option<Py<PyRtkFloatOptions>>,
        receiver_antenna_corrections: Option<PyReceiverAntennaCorrections>,
    ) -> Self {
        let epochs = epochs
            .iter()
            .map(|epoch| epoch.borrow(py).to_core())
            .collect();
        let opts = option_py_or_default(
            py,
            options.as_ref(),
            |value| value.inner,
            || PyRtkFloatOptions::default().inner,
        );
        Self {
            epochs,
            base,
            ambiguity_ids,
            model: model.inner,
            initial_baseline_m,
            opts,
            receiver_antenna_corrections: receiver_antenna_corrections.map(|c| c.inner),
        }
    }

    #[getter]
    fn epoch_count(&self) -> usize {
        self.epochs.len()
    }

    #[getter]
    fn base(&self) -> [f64; 3] {
        self.base
    }

    #[getter]
    fn ambiguity_ids(&self) -> Vec<String> {
        self.ambiguity_ids.clone()
    }

    #[getter]
    fn initial_baseline_m(&self) -> [f64; 3] {
        self.initial_baseline_m
    }

    /// Antenna calibrations of base and rover, when stated.
    #[getter]
    fn receiver_antenna_corrections(&self) -> Option<PyReceiverAntennaCorrections> {
        antenna_corrections(self.receiver_antenna_corrections.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkFloatConfig(epochs={}, ambiguity_ids={})",
            self.epochs.len(),
            self.ambiguity_ids.len()
        )
    }
}

/// Complete typed input bundle for an RTK fixed solve.
#[pyclass(module = "sidereon._sidereon", name = "RtkFixedConfig")]
pub struct PyRtkFixedConfig {
    epochs: Vec<Epoch>,
    base: [f64; 3],
    ambiguity_ids: Vec<String>,
    ambiguity_satellites: BTreeMap<String, String>,
    wavelengths_m: BTreeMap<String, f64>,
    offsets_m: BTreeMap<String, f64>,
    model: MeasModel,
    opts: ValidatedFixedSolveOpts,
    float_only_systems: Vec<String>,
    initial_baseline_m: [f64; 3],
    receiver_antenna_corrections: Option<ReceiverAntennaCorrections>,
}

#[pymethods]
impl PyRtkFixedConfig {
    /// Create an RTK fixed solve configuration.
    ///
    /// `receiver_antenna_corrections` moves the observations of both receivers from the
    /// phase centers of their antennas to the reference points.
    #[new]
    #[pyo3(signature = (
        epochs,
        base,
        ambiguity_ids,
        ambiguity_satellites,
        wavelengths_m,
        offsets_m,
        model,
        float_options=None,
        fixed_options=None,
        residual_options=None,
        float_only_systems=Vec::new(),
        initial_baseline_m=[0.0; 3],
        receiver_antenna_corrections=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        epochs: Vec<Py<PyRtkEpoch>>,
        base: [f64; 3],
        ambiguity_ids: Vec<String>,
        ambiguity_satellites: BTreeMap<String, String>,
        wavelengths_m: BTreeMap<String, f64>,
        offsets_m: BTreeMap<String, f64>,
        model: &PyRtkMeasurementModel,
        float_options: Option<Py<PyRtkFloatOptions>>,
        fixed_options: Option<Py<PyRtkFixedOptions>>,
        residual_options: Option<Py<PyRtkResidualValidationOptions>>,
        float_only_systems: Vec<String>,
        initial_baseline_m: [f64; 3],
        receiver_antenna_corrections: Option<PyReceiverAntennaCorrections>,
    ) -> Self {
        let epochs = epochs
            .iter()
            .map(|epoch| epoch.borrow(py).to_core())
            .collect();
        let opts = validated_fixed_opts_from_py(
            py,
            float_options.as_ref(),
            fixed_options.as_ref(),
            residual_options.as_ref(),
        );
        Self {
            epochs,
            base,
            ambiguity_ids,
            ambiguity_satellites,
            wavelengths_m,
            offsets_m,
            model: model.inner,
            opts,
            float_only_systems,
            initial_baseline_m,
            receiver_antenna_corrections: receiver_antenna_corrections.map(|c| c.inner),
        }
    }

    #[getter]
    fn epoch_count(&self) -> usize {
        self.epochs.len()
    }

    #[getter]
    fn base(&self) -> [f64; 3] {
        self.base
    }

    #[getter]
    fn ambiguity_ids(&self) -> Vec<String> {
        self.ambiguity_ids.clone()
    }

    #[getter]
    fn float_only_systems(&self) -> Vec<String> {
        self.float_only_systems.clone()
    }

    #[getter]
    fn initial_baseline_m(&self) -> [f64; 3] {
        self.initial_baseline_m
    }

    /// Antenna calibrations of base and rover, when stated.
    #[getter]
    fn receiver_antenna_corrections(&self) -> Option<PyReceiverAntennaCorrections> {
        antenna_corrections(self.receiver_antenna_corrections.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkFixedConfig(epochs={}, ambiguity_ids={}, float_only_systems={})",
            self.epochs.len(),
            self.ambiguity_ids.len(),
            self.float_only_systems.len()
        )
    }
}

// --- result objects --------------------------------------------------------

/// Static float RTK baseline solution.
///
/// `baseline` is the rover-minus-base ECEF baseline as a numpy `float64` array
/// of shape `(3,)`, metres. Ambiguity estimates are keyed by ambiguity id.
#[pyclass(module = "sidereon._sidereon", name = "RtkFloatSolution")]
pub struct PyRtkFloatSolution {
    inner: FloatBaselineSolution,
}

#[pymethods]
impl PyRtkFloatSolution {
    /// Baseline (rover minus base) as a numpy array `[dx, dy, dz]` metres.
    #[getter]
    fn baseline<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.baseline_m)
    }

    #[getter]
    fn baseline_m(&self) -> [f64; 3] {
        self.inner.baseline_m
    }

    /// Baseline covariance matrix, metres squared.
    #[getter]
    fn baseline_covariance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.baseline_covariance_m2)
    }

    /// Float single-difference ambiguities in metres, keyed by ambiguity id.
    #[getter]
    fn ambiguities_m(&self) -> BTreeMap<String, f64> {
        self.inner.ambiguities_m.iter().cloned().collect()
    }

    /// Float ambiguity covariance matrix, metres squared, in the order of the ambiguity ids
    /// of the config.
    #[getter]
    fn ambiguity_covariance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        flat_square_to_array(py, &self.inner.ambiguity_covariance_m)
    }

    /// Residuals of every satellite and epoch.
    #[getter]
    fn residuals(&self) -> Vec<PyRtkArcResidual> {
        residual_rows(&self.inner.residuals)
    }

    #[getter]
    fn code_rms_m(&self) -> f64 {
        self.inner.code_rms_m
    }

    #[getter]
    fn phase_rms_m(&self) -> f64 {
        self.inner.phase_rms_m
    }

    #[getter]
    fn weighted_rms_m(&self) -> f64 {
        self.inner.weighted_rms_m
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    #[getter]
    fn n_observations(&self) -> usize {
        self.inner.n_observations
    }

    /// Geometry observability and covariance-validation diagnostics.
    #[getter]
    fn geometry_quality(&self) -> PyGeometryQuality {
        self.inner.geometry_quality.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkFloatSolution(baseline=[{:.4}, {:.4}, {:.4}], phase_rms_m={:.4}, converged={})",
            self.inner.baseline_m[0],
            self.inner.baseline_m[1],
            self.inner.baseline_m[2],
            self.inner.phase_rms_m,
            self.inner.converged
        )
    }
}

/// Validated fixed RTK baseline solution.
///
/// `fixed_baseline` and `float_baseline` are rover-minus-base ECEF baselines as
/// numpy `float64` arrays of shape `(3,)`, metres.
#[pyclass(module = "sidereon._sidereon", name = "RtkFixedSolution")]
pub struct PyRtkFixedSolution {
    inner: ValidatedFixedBaselineSolution,
}

#[pymethods]
impl PyRtkFixedSolution {
    /// Fixed (integer-resolved) baseline as a numpy array `[dx, dy, dz]` metres.
    #[getter]
    fn fixed_baseline<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.fixed_solution.baseline_m)
    }

    #[getter]
    fn fixed_baseline_m(&self) -> [f64; 3] {
        self.inner.fixed_solution.baseline_m
    }

    /// Fixed baseline covariance matrix, metres squared.
    #[getter]
    fn fixed_baseline_covariance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.fixed_solution.baseline_covariance_m2)
    }

    /// The underlying float baseline as a numpy array `[dx, dy, dz]` metres.
    #[getter]
    fn float_baseline<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.float_solution.baseline_m)
    }

    #[getter]
    fn float_baseline_m(&self) -> [f64; 3] {
        self.inner.float_solution.baseline_m
    }

    /// Integer ambiguity-fix status.
    #[getter]
    fn integer_status(&self) -> PyIntegerStatus {
        self.inner.fixed_solution.search.integer_status.into()
    }

    #[getter]
    fn integer_ratio(&self) -> Option<f64> {
        self.inner.fixed_solution.search.integer_ratio
    }

    #[getter]
    fn integer_candidates(&self) -> usize {
        self.inner.fixed_solution.search.integer_candidates
    }

    /// Diagnostics of the integer search.
    #[getter]
    fn search(&self) -> PyRtkArcIntegerSearch {
        PyRtkArcIntegerSearch {
            inner: self.inner.fixed_solution.search.clone(),
        }
    }

    /// Fixed integers in cycles, keyed by ambiguity id.
    #[getter]
    fn fixed_ambiguities_cycles(&self) -> BTreeMap<String, i64> {
        let fixed = &self.inner.fixed_solution.fixed_ambiguities_cycles;
        fixed.iter().cloned().collect()
    }

    /// Fixed ambiguities in metres, keyed by ambiguity id.
    #[getter]
    fn fixed_ambiguities_m(&self) -> BTreeMap<String, f64> {
        let fixed = &self.inner.fixed_solution.fixed_ambiguities_m;
        fixed.iter().cloned().collect()
    }

    /// Ambiguities that stayed float, in metres, keyed by ambiguity id.
    #[getter]
    fn free_ambiguities_m(&self) -> BTreeMap<String, f64> {
        let free = &self.inner.fixed_solution.free_ambiguities_m;
        free.iter().cloned().collect()
    }

    /// Residuals of every satellite and epoch at the fixed solution.
    #[getter]
    fn residuals(&self) -> Vec<PyRtkArcResidual> {
        residual_rows(&self.inner.fixed_solution.residuals)
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.fixed_solution.converged
    }

    /// Iterations of the fixed solution.
    #[getter]
    fn iterations(&self) -> usize {
        self.inner.fixed_solution.iterations
    }

    #[getter]
    fn code_rms_m(&self) -> f64 {
        self.inner.fixed_solution.code_rms_m
    }

    #[getter]
    fn phase_rms_m(&self) -> f64 {
        self.inner.fixed_solution.phase_rms_m
    }

    #[getter]
    fn weighted_rms_m(&self) -> f64 {
        self.inner.fixed_solution.weighted_rms_m
    }

    #[getter]
    fn n_observations(&self) -> usize {
        self.inner.fixed_solution.n_observations
    }

    /// The float solution under the fixed one.
    #[getter]
    fn float_solution(&self) -> PyRtkFloatSolution {
        PyRtkFloatSolution {
            inner: self.inner.float_solution.clone(),
        }
    }

    /// The test of the residuals, when a threshold is stated for it.
    #[getter]
    fn residual_validation(&self) -> Option<PyRtkResidualValidation> {
        self.inner
            .residual_validation
            .clone()
            .map(|inner| PyRtkResidualValidation { inner })
    }

    /// Ambiguity ids of the satellites that the solution uses.
    #[getter]
    fn ambiguity_ids(&self) -> Vec<String> {
        self.inner.ambiguity_ids.clone()
    }

    /// Satellite of each ambiguity id.
    #[getter]
    fn ambiguity_satellites(&self) -> BTreeMap<String, String> {
        self.inner.ambiguity_satellites.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkFixedSolution(fixed_baseline=[{:.4}, {:.4}, {:.4}], integer_status={:?})",
            self.inner.fixed_solution.baseline_m[0],
            self.inner.fixed_solution.baseline_m[1],
            self.inner.fixed_solution.baseline_m[2],
            self.inner.fixed_solution.search.integer_status
        )
    }
}

fn residual_rows(rows: &[FloatResidual]) -> Vec<PyRtkArcResidual> {
    rows.iter()
        .cloned()
        .map(|inner| PyRtkArcResidual { inner })
        .collect()
}

/// The satellites that the test of the residuals left out of a fixed solution.
#[pyclass(module = "sidereon._sidereon", name = "RtkResidualValidation", frozen)]
pub struct PyRtkResidualValidation {
    inner: ResidualValidationMeta,
}

#[pymethods]
impl PyRtkResidualValidation {
    #[getter]
    fn threshold_sigma(&self) -> f64 {
        self.inner.threshold_sigma
    }

    #[getter]
    fn max_exclusions(&self) -> usize {
        self.inner.max_exclusions
    }

    #[getter]
    fn excluded_sats(&self) -> Vec<String> {
        self.inner.excluded_sats.clone()
    }

    /// The residuals that led to the exclusions, in their order.
    #[getter]
    fn exclusions(&self) -> Vec<PyRtkResidualOutlier> {
        self.inner
            .exclusions
            .iter()
            .cloned()
            .map(|inner| PyRtkResidualOutlier { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkResidualValidation(threshold_sigma={:.3}, excluded_sats={:?})",
            self.inner.threshold_sigma, self.inner.excluded_sats
        )
    }
}

/// One residual above the threshold of the test.
#[pyclass(module = "sidereon._sidereon", name = "RtkResidualOutlier", frozen)]
pub struct PyRtkResidualOutlier {
    inner: ResidualValidationOutlier,
}

#[pymethods]
impl PyRtkResidualOutlier {
    #[getter]
    fn epoch_index(&self) -> usize {
        self.inner.epoch_index
    }

    #[getter]
    fn satellite_id(&self) -> &str {
        &self.inner.satellite_id
    }

    #[getter]
    fn reference_satellite_id(&self) -> &str {
        &self.inner.reference_satellite_id
    }

    #[getter]
    fn ambiguity_id(&self) -> &str {
        &self.inner.ambiguity_id
    }

    /// `"code"` or `"phase"`.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner.kind {
            ResidualComponentKind::Code => "code",
            ResidualComponentKind::Phase => "phase",
        }
    }

    #[getter]
    fn residual_m(&self) -> f64 {
        self.inner.residual_m
    }

    #[getter]
    fn sigma_m(&self) -> f64 {
        self.inner.sigma_m
    }

    #[getter]
    fn normalized_residual(&self) -> f64 {
        self.inner.normalized_residual
    }

    #[getter]
    fn threshold_sigma(&self) -> f64 {
        self.inner.threshold_sigma
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkResidualOutlier(satellite_id={:?}, epoch_index={}, normalized_residual={:.3})",
            self.inner.satellite_id, self.inner.epoch_index, self.inner.normalized_residual
        )
    }
}

// --- solve entry points ----------------------------------------------------

#[pyfunction]
#[pyo3(signature = (config, *, strategy=None))]
/// Solve a float RTK baseline over static epochs.
///
/// `strategy`, an `EstimationStrategy` for `RTK`, solves in another operation order.
fn solve_rtk_float(
    py: Python<'_>,
    config: &PyRtkFloatConfig,
    strategy: Option<PyEstimationStrategy>,
) -> PyResult<PyRtkFloatSolution> {
    if let Some(strategy) = strategy {
        strategy.check_technique(PyEstimationTechnique::RTK)?;
    }
    let inner = detached(|| match strategy {
        Some(strategy) => match strategy.estimate(EstimateInput::RtkFloat {
            epochs: &config.epochs,
            base: config.base,
            ambiguity_ids: &config.ambiguity_ids,
            initial_baseline_m: config.initial_baseline_m,
            model: &config.model,
            opts: config.opts,
            receiver_antenna_corrections: config.receiver_antenna_corrections.as_ref(),
        }) {
            Ok(EstimateOutput::RtkFloat(solution)) => Ok(*solution),
            Err(EstimateError::RtkFloat(error)) => Err(error),
            _ => unreachable!("the strategy is one for baselines"),
        },
        None => sidereon_core::rtk_filter::solve_float_baseline(
            &config.epochs,
            config.base,
            &config.ambiguity_ids,
            config.initial_baseline_m,
            &config.model,
            config.opts,
            config.receiver_antenna_corrections.as_ref(),
        ),
    })
    .map_err(|error| crate::solve_error_detail::rtk_float_error(py, error))?;
    Ok(PyRtkFloatSolution { inner })
}

#[pyfunction]
#[pyo3(signature = (config, *, strategy=None))]
/// Solve a fixed RTK baseline over static epochs, with the test of its residuals.
///
/// `strategy`, an `EstimationStrategy` for `RTK`, solves in another operation order.
fn solve_rtk_fixed(
    py: Python<'_>,
    config: &PyRtkFixedConfig,
    strategy: Option<PyEstimationStrategy>,
) -> PyResult<PyRtkFixedSolution> {
    if let Some(strategy) = strategy {
        strategy.check_technique(PyEstimationTechnique::RTK)?;
    }
    let ambiguities = AmbiguitySet {
        ids: &config.ambiguity_ids,
        satellites: &config.ambiguity_satellites,
        scale: AmbiguityScale {
            wavelengths_m: &config.wavelengths_m,
            offsets_m: &config.offsets_m,
        },
        float_only_systems: &config.float_only_systems,
    };

    let inner = detached(|| match strategy {
        Some(strategy) => match strategy.estimate(EstimateInput::RtkFixed {
            epochs: &config.epochs,
            base: config.base,
            initial_ambiguities: ambiguities,
            initial_baseline_m: config.initial_baseline_m,
            model: &config.model,
            opts: config.opts,
            receiver_antenna_corrections: config.receiver_antenna_corrections.as_ref(),
        }) {
            Ok(EstimateOutput::RtkFixed(solution)) => Ok(*solution),
            Err(EstimateError::RtkFixed(error)) => Err(error),
            _ => unreachable!("the strategy is one for baselines"),
        },
        None => sidereon_core::rtk_filter::solve_fixed_baseline_validated(
            &config.epochs,
            config.base,
            ambiguities,
            config.initial_baseline_m,
            &config.model,
            config.opts,
            config.receiver_antenna_corrections.as_ref(),
        ),
    })
    .map_err(|error| crate::solve_error_detail::rtk_fixed_error(py, error))?;
    Ok(PyRtkFixedSolution { inner })
}

// --- moving-baseline RTK ---------------------------------------------------

/// One moving-baseline epoch: the base receiver's own ECEF position this epoch,
/// the double-difference observations, and the ambiguity set to resolve.
///
/// Both receivers move, so the base position is supplied per epoch (typically
/// the base's own navigation fix) rather than held constant. The observation
/// epoch and ambiguity set are exactly the inputs the static fixed-base solver
/// takes.
#[pyclass(module = "sidereon._sidereon", name = "MovingBaselineEpoch")]
pub struct PyMovingBaselineEpoch {
    base_position_m: [f64; 3],
    epoch: Epoch,
    ambiguity_ids: Vec<String>,
    ambiguity_satellites: BTreeMap<String, String>,
    wavelengths_m: BTreeMap<String, f64>,
    offsets_m: BTreeMap<String, f64>,
    float_only_systems: Vec<String>,
}

#[pymethods]
impl PyMovingBaselineEpoch {
    /// Create one moving-baseline epoch.
    #[new]
    #[pyo3(signature = (
        base_position_m,
        epoch,
        ambiguity_ids,
        ambiguity_satellites,
        wavelengths_m,
        offsets_m,
        float_only_systems=Vec::new(),
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        base_position_m: [f64; 3],
        epoch: &PyRtkEpoch,
        ambiguity_ids: Vec<String>,
        ambiguity_satellites: BTreeMap<String, String>,
        wavelengths_m: BTreeMap<String, f64>,
        offsets_m: BTreeMap<String, f64>,
        float_only_systems: Vec<String>,
    ) -> Self {
        Self {
            base_position_m,
            epoch: epoch.to_core(),
            ambiguity_ids,
            ambiguity_satellites,
            wavelengths_m,
            offsets_m,
            float_only_systems,
        }
    }

    #[getter]
    fn base_position_m(&self) -> [f64; 3] {
        self.base_position_m
    }

    #[getter]
    fn ambiguity_ids(&self) -> Vec<String> {
        self.ambiguity_ids.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "MovingBaselineEpoch(base_position_m=[{:.3}, {:.3}, {:.3}], ambiguity_ids={})",
            self.base_position_m[0],
            self.base_position_m[1],
            self.base_position_m[2],
            self.ambiguity_ids.len()
        )
    }
}

/// One solved moving-baseline epoch.
///
/// `baseline` is the rover-minus-base ECEF baseline as a numpy `float64` array
/// of shape `(3,)`, metres: the integer-fixed baseline when `fixed` is true,
/// otherwise the float baseline.
#[pyclass(module = "sidereon._sidereon", name = "MovingBaselineEpochSolution")]
pub struct PyMovingBaselineEpochSolution {
    inner: MovingBaselineEpochSolution,
    ambiguity_ids: Vec<String>,
    ambiguity_satellites: BTreeMap<String, String>,
}

#[pymethods]
impl PyMovingBaselineEpochSolution {
    /// Base receiver ECEF position used for this epoch, numpy `[x, y, z]` metres.
    #[getter]
    fn base_position<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.base_position_m)
    }

    #[getter]
    fn base_position_m(&self) -> [f64; 3] {
        self.inner.base_position_m
    }

    /// Baseline (rover minus base) as a numpy array `[dx, dy, dz]` metres.
    #[getter]
    fn baseline<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.baseline_m)
    }

    #[getter]
    fn baseline_m(&self) -> [f64; 3] {
        self.inner.baseline_m
    }

    /// Euclidean baseline length, metres.
    #[getter]
    fn baseline_length_m(&self) -> f64 {
        self.inner.baseline_length_m
    }

    /// Whether the integer ambiguities were fixed this epoch.
    #[getter]
    fn fixed(&self) -> bool {
        matches!(self.inner.status, MovingBaselineStatus::Fixed)
    }

    /// Integer ambiguity-fix status this epoch.
    #[getter]
    fn integer_status(&self) -> PyIntegerStatus {
        self.inner.fixed.search.integer_status.into()
    }

    #[getter]
    fn integer_ratio(&self) -> Option<f64> {
        self.inner.fixed.search.integer_ratio
    }

    /// The fixed solution of the epoch, with the float one under it, whether its integers
    /// were accepted or not.
    #[getter]
    fn solution(&self) -> PyRtkFixedSolution {
        PyRtkFixedSolution {
            inner: ValidatedFixedBaselineSolution {
                float_solution: self.inner.float.clone(),
                fixed_solution: self.inner.fixed.clone(),
                residual_validation: None,
                ambiguity_ids: self.ambiguity_ids.clone(),
                ambiguity_satellites: self.ambiguity_satellites.clone(),
            },
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "MovingBaselineEpochSolution(baseline=[{:.4}, {:.4}, {:.4}], baseline_length_m={:.4}, \
             fixed={})",
            self.inner.baseline_m[0],
            self.inner.baseline_m[1],
            self.inner.baseline_m[2],
            self.inner.baseline_length_m,
            matches!(self.inner.status, MovingBaselineStatus::Fixed),
        )
    }
}

/// Solve a sequence of moving-baseline RTK epochs, each against its own base
/// position.
///
/// `epochs` is a list of `MovingBaselineEpoch`. With `warm_start` enabled, each
/// solved baseline seeds the next epoch's float linearization point for
/// continuity; the first epoch always starts from `initial_baseline_m`. Raises
/// `SolveError` (tagged with the failing epoch index) on a solve failure.
/// `receiver_antenna_corrections` moves the observations of both receivers from the phase
/// centers of their antennas to the reference points.
#[pyfunction]
#[pyo3(signature = (
    epochs,
    model,
    float_options=None,
    fixed_options=None,
    initial_baseline_m=None,
    warm_start=None,
    receiver_antenna_corrections=None,
))]
#[allow(clippy::too_many_arguments)]
fn solve_moving_baseline(
    py: Python<'_>,
    epochs: Vec<Py<PyMovingBaselineEpoch>>,
    model: &PyRtkMeasurementModel,
    float_options: Option<Py<PyRtkFloatOptions>>,
    fixed_options: Option<Py<PyRtkFixedOptions>>,
    initial_baseline_m: Option<[f64; 3]>,
    warm_start: Option<bool>,
    receiver_antenna_corrections: Option<PyReceiverAntennaCorrections>,
) -> PyResult<Vec<PyMovingBaselineEpochSolution>> {
    let antennas = receiver_antenna_corrections.map(|corrections| corrections.inner);
    let defaults = MovingBaselineOpts::new(model.inner);
    let float = option_py_or_default(
        py,
        float_options.as_ref(),
        |value| value.inner,
        || PyRtkFloatOptions::default().inner,
    );
    let fixed = option_py_or_default(
        py,
        fixed_options.as_ref(),
        |value| value.inner,
        || PyRtkFixedOptions::default().inner,
    );
    let opts = MovingBaselineOpts {
        model: model.inner,
        float,
        fixed,
        initial_baseline_m: initial_baseline_m.unwrap_or(defaults.initial_baseline_m),
        warm_start: warm_start.unwrap_or(defaults.warm_start),
    };

    // Hold the borrows alive for the duration of the solve so the borrowed
    // `MovingBaselineEpoch` views into each epoch's owned data stay valid.
    let borrows: Vec<PyRef<'_, PyMovingBaselineEpoch>> =
        epochs.iter().map(|epoch| epoch.borrow(py)).collect();
    let mb_epochs: Vec<MovingBaselineEpoch<'_>> = borrows
        .iter()
        .map(|epoch| MovingBaselineEpoch {
            base_position_m: epoch.base_position_m,
            epoch: &epoch.epoch,
            ambiguities: AmbiguitySet {
                ids: &epoch.ambiguity_ids,
                satellites: &epoch.ambiguity_satellites,
                scale: AmbiguityScale {
                    wavelengths_m: &epoch.wavelengths_m,
                    offsets_m: &epoch.offsets_m,
                },
                float_only_systems: &epoch.float_only_systems,
            },
        })
        .collect();

    let solutions = detached(|| core_solve_moving_baseline(&mb_epochs, opts, antennas.as_ref()))
        .map_err(|error| crate::solve_error_detail::moving_sequence_error(py, error))?;
    Ok(solutions
        .into_iter()
        .zip(&borrows)
        .map(|(inner, epoch)| PyMovingBaselineEpochSolution {
            inner,
            ambiguity_ids: epoch.ambiguity_ids.clone(),
            ambiguity_satellites: epoch.ambiguity_satellites.clone(),
        })
        .collect())
}

// --- sequential RTK arc driver ---------------------------------------------

/// One raw single-frequency code/carrier observation at a receiver, for the
/// sequential RTK arc driver.
#[pyclass(module = "sidereon._sidereon", name = "RtkArcObservation")]
#[derive(Clone)]
pub struct PyRtkArcObservation {
    pub(crate) inner: RtkArcObservation,
}

#[pymethods]
impl PyRtkArcObservation {
    /// Create one raw base/rover code+carrier observation.
    ///
    /// `ambiguity_id` is the ambiguity-arc id: a clean arc uses the satellite id;
    /// a cycle-slip split carries a distinct id (e.g. `"G05#2"`) so the
    /// single-difference key resets.
    ///
    /// `lli` is the optional loss-of-lock indicator consumed only by the optional
    /// cycle-slip preprocessing (`RtkArcPreprocessing.cycle_slip`): bit 0 set marks
    /// a slip on this satellite at this epoch. `None` (default) is no-LLI and
    /// leaves the solve unchanged.
    #[new]
    #[pyo3(signature = (satellite_id, ambiguity_id, code_m, phase_m, lli=None))]
    fn new(
        satellite_id: String,
        ambiguity_id: String,
        code_m: f64,
        phase_m: f64,
        lli: Option<i64>,
    ) -> Self {
        Self {
            inner: RtkArcObservation {
                satellite_id,
                ambiguity_id,
                code_m,
                phase_m,
                lli,
            },
        }
    }

    #[getter]
    fn satellite_id(&self) -> &str {
        &self.inner.satellite_id
    }

    #[getter]
    fn ambiguity_id(&self) -> &str {
        &self.inner.ambiguity_id
    }

    #[getter]
    fn code_m(&self) -> f64 {
        self.inner.code_m
    }

    #[getter]
    fn phase_m(&self) -> f64 {
        self.inner.phase_m
    }

    #[getter]
    fn lli(&self) -> Option<i64> {
        self.inner.lli
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkArcObservation(satellite_id={:?}, ambiguity_id={:?})",
            self.inner.satellite_id, self.inner.ambiguity_id
        )
    }
}

/// The satellite positions of one receiver. Left out, the shared ones apply, which
/// an empty map means to the engine.
fn receiver_positions(
    name: &str,
    positions_m: Option<BTreeMap<String, [f64; 3]>>,
) -> PyResult<BTreeMap<String, [f64; 3]>> {
    match positions_m {
        Some(positions_m) if positions_m.is_empty() => Err(PyValueError::new_err(format!(
            "{name} is empty; leave it out to use satellite_positions_m"
        ))),
        stated => Ok(stated.unwrap_or_default()),
    }
}

/// One raw RTK arc epoch: paired base/rover observations and the satellite
/// positions needed to form double differences.
#[pyclass(module = "sidereon._sidereon", name = "RtkArcEpoch")]
#[derive(Clone)]
pub struct PyRtkArcEpoch {
    inner: RtkArcEpoch,
}

#[pymethods]
impl PyRtkArcEpoch {
    /// Create one raw RTK arc epoch.
    ///
    /// `satellite_positions_m` are the shared receive-time satellite ECEF
    /// positions (used for the variance model and reference geometry). The
    /// per-receiver `base_satellite_positions_m` / `rover_satellite_positions_m`
    /// default to the shared map when left out; an empty one raises `ValueError`.
    /// `prediction_time_s` is the
    /// optional epoch time coordinate (seconds) used to form prediction deltas.
    #[new]
    #[pyo3(signature = (
        base,
        rover,
        satellite_positions_m,
        base_satellite_positions_m=None,
        rover_satellite_positions_m=None,
        velocity_mps=None,
        prediction_time_s=None,
        prediction_epoch=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        base: Vec<Py<PyRtkArcObservation>>,
        rover: Vec<Py<PyRtkArcObservation>>,
        satellite_positions_m: BTreeMap<String, [f64; 3]>,
        base_satellite_positions_m: Option<BTreeMap<String, [f64; 3]>>,
        rover_satellite_positions_m: Option<BTreeMap<String, [f64; 3]>>,
        velocity_mps: Option<[f64; 3]>,
        prediction_time_s: Option<f64>,
        prediction_epoch: Option<&PyExactEpoch>,
    ) -> PyResult<Self> {
        let base_satellite_positions_m =
            receiver_positions("base_satellite_positions_m", base_satellite_positions_m)?;
        let rover_satellite_positions_m =
            receiver_positions("rover_satellite_positions_m", rover_satellite_positions_m)?;
        let base = base.iter().map(|o| o.borrow(py).inner.clone()).collect();
        let rover = rover.iter().map(|o| o.borrow(py).inner.clone()).collect();
        Ok(Self {
            inner: RtkArcEpoch {
                base,
                rover,
                satellite_positions_m,
                base_satellite_positions_m,
                rover_satellite_positions_m,
                velocity_mps,
                prediction_time_s,
                prediction_epoch: prediction_epoch.map(|epoch| epoch.inner),
            },
        })
    }

    #[getter]
    fn base_count(&self) -> usize {
        self.inner.base.len()
    }

    #[getter]
    fn rover_count(&self) -> usize {
        self.inner.rover.len()
    }

    #[getter]
    fn velocity_mps(&self) -> Option<[f64; 3]> {
        self.inner.velocity_mps
    }

    #[getter]
    fn prediction_time_s(&self) -> Option<f64> {
        self.inner.prediction_time_s
    }

    #[getter]
    fn prediction_epoch(&self) -> Option<PyExactEpoch> {
        self.inner
            .prediction_epoch
            .map(|inner| PyExactEpoch { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkArcEpoch(base={}, rover={})",
            self.inner.base.len(),
            self.inner.rover.len()
        )
    }
}

/// Map a cycle-slip policy selector string into the core [`CycleSlipPolicy`].
pub(crate) fn extract_cycle_slip_policy(label: &str) -> PyResult<CycleSlipPolicy> {
    match label {
        "error" => Ok(CycleSlipPolicy::Error),
        "drop_satellite" => Ok(CycleSlipPolicy::DropSatellite),
        "split_arc" => Ok(CycleSlipPolicy::SplitArc),
        other => Err(PyValueError::new_err(format!(
            "unknown cycle-slip policy {other:?}; expected \"error\", \"drop_satellite\", or \
             \"split_arc\""
        ))),
    }
}

/// Selector string for a core [`CycleSlipPolicy`] (inverse of
/// [`extract_cycle_slip_policy`]).
pub(crate) fn cycle_slip_policy_label(policy: CycleSlipPolicy) -> &'static str {
    match policy {
        CycleSlipPolicy::Error => "error",
        CycleSlipPolicy::DropSatellite => "drop_satellite",
        CycleSlipPolicy::SplitArc => "split_arc",
    }
}

/// Selector string for a core [`CycleSlipReceiver`].
fn cycle_slip_receiver_label(receiver: CycleSlipReceiver) -> &'static str {
    match receiver {
        CycleSlipReceiver::Base => "base",
        CycleSlipReceiver::Rover => "rover",
    }
}

/// Map a dynamics-model selector string into the core [`DynamicsModel`].
fn extract_dynamics_model(label: &str) -> PyResult<DynamicsModel> {
    match label {
        "constant_position" => Ok(DynamicsModel::ConstantPosition),
        "velocity_propagated" => Ok(DynamicsModel::VelocityPropagated),
        other => Err(PyValueError::new_err(format!(
            "unknown dynamics model {other:?}; expected \"constant_position\" or \
             \"velocity_propagated\""
        ))),
    }
}

/// Receiver-antenna phase-center offset and variation calibration for RTK solves.
#[pyclass(
    module = "sidereon._sidereon",
    name = "ReceiverAntennaCalibration",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PyReceiverAntennaCalibration {
    inner: ReceiverAntennaCalibration,
}

#[pymethods]
impl PyReceiverAntennaCalibration {
    /// Build a receiver-antenna calibration from local NEU PCO (metres) and PCV tables.
    ///
    /// A solve takes the azimuth-dependent table where there is one and the
    /// elevation-only one otherwise, so one of them is required; two empty ones raise
    /// `ValueError`. For an antenna with an offset only, state
    /// `noazi_pcv_m=[(0.0, 0.0), (90.0, 0.0)]`.
    #[new]
    #[pyo3(signature = (pco_neu_m, noazi_pcv_m=Vec::new(), azi_pcv_m=Vec::new()))]
    fn new(
        pco_neu_m: [f64; 3],
        noazi_pcv_m: Vec<(f64, f64)>,
        azi_pcv_m: Vec<(f64, f64, f64)>,
    ) -> PyResult<Self> {
        if noazi_pcv_m.is_empty() && azi_pcv_m.is_empty() {
            return Err(PyValueError::new_err(
                "noazi_pcv_m or azi_pcv_m is required, the phase center variations of the \
                 antenna; state noazi_pcv_m=[(0.0, 0.0), (90.0, 0.0)] for an antenna without any",
            ));
        }
        Ok(Self {
            inner: ReceiverAntennaCalibration {
                pco_neu_m,
                noazi_pcv_m,
                azi_pcv_m,
            },
        })
    }

    /// Local North/East/Up phase-center offset in metres.
    #[getter]
    fn pco_neu_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.pco_neu_m)
    }

    /// Elevation-only PCV table as `(zenith_deg, value_m)` pairs.
    #[getter]
    fn noazi_pcv_m(&self) -> Vec<(f64, f64)> {
        self.inner.noazi_pcv_m.clone()
    }

    /// Azimuth-dependent PCV table as `(azimuth_deg, zenith_deg, value_m)` triples.
    #[getter]
    fn azi_pcv_m(&self) -> Vec<(f64, f64, f64)> {
        self.inner.azi_pcv_m.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "ReceiverAntennaCalibration(pco_neu_m={:?}, noazi_pcv_m={}, azi_pcv_m={})",
            self.inner.pco_neu_m,
            self.inner.noazi_pcv_m.len(),
            self.inner.azi_pcv_m.len()
        )
    }
}

/// Base and rover receiver-antenna calibrations applied during RTK updates.
#[pyclass(
    module = "sidereon._sidereon",
    name = "ReceiverAntennaCorrections",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PyReceiverAntennaCorrections {
    inner: ReceiverAntennaCorrections,
}

#[pymethods]
impl PyReceiverAntennaCorrections {
    /// Pair base and rover receiver-antenna calibrations.
    #[new]
    #[pyo3(signature = (base, rover))]
    fn new(base: PyReceiverAntennaCalibration, rover: PyReceiverAntennaCalibration) -> Self {
        Self {
            inner: ReceiverAntennaCorrections {
                base: base.inner,
                rover: rover.inner,
            },
        }
    }

    /// Base-station receiver antenna calibration.
    #[getter]
    fn base(&self) -> PyReceiverAntennaCalibration {
        PyReceiverAntennaCalibration {
            inner: self.inner.base.clone(),
        }
    }

    /// Rover-station receiver antenna calibration.
    #[getter]
    fn rover(&self) -> PyReceiverAntennaCalibration {
        PyReceiverAntennaCalibration {
            inner: self.inner.rover.clone(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "ReceiverAntennaCorrections(base_pco={:?}, rover_pco={:?})",
            self.inner.base.pco_neu_m, self.inner.rover.pco_neu_m
        )
    }
}

/// Per-epoch sequential-update controls for the RTK arc driver.
#[pyclass(module = "sidereon._sidereon", name = "RtkArcUpdateOptions")]
#[derive(Clone)]
pub struct PyRtkArcUpdateOptions {
    inner: UpdateOpts,
}

#[pymethods]
impl PyRtkArcUpdateOptions {
    /// Create RTK arc per-epoch update controls.
    ///
    /// `dynamics` is `"constant_position"` (default) or `"velocity_propagated"`.
    /// `process_noise_baseline_sigma_m` at `0.0` is the static filter.
    #[new]
    #[pyo3(signature = (
        hold_sigma_m=HOLD_SIGMA_M,
        position_tol_m=POSITION_TOL_M,
        ambiguity_tol_m=AMBIGUITY_TOL_M,
        max_iterations=MAX_ITERATIONS,
        process_noise_baseline_sigma_m=UpdateOpts::default().process_noise_baseline_sigma_m,
        dynamics="constant_position".to_string(),
        float_only_systems=Vec::new(),
        report_residuals=UpdateOpts::default().report_residuals,
        ar_arming_sigma_m=None,
        ratio_threshold=RATIO_THRESHOLD,
        receiver_antenna_corrections=None,
    ), text_signature = "(hold_sigma_m=1.0e-4, position_tol_m=1.0e-4, ambiguity_tol_m=1.0e-4, max_iterations=10, process_noise_baseline_sigma_m=0.0, dynamics=\"constant_position\", float_only_systems=..., report_residuals=False, ar_arming_sigma_m=None, ratio_threshold=3.0, receiver_antenna_corrections=None)")]
    #[allow(clippy::too_many_arguments)]
    fn new(
        hold_sigma_m: f64,
        position_tol_m: f64,
        ambiguity_tol_m: f64,
        max_iterations: usize,
        process_noise_baseline_sigma_m: f64,
        dynamics: String,
        float_only_systems: Vec<String>,
        report_residuals: bool,
        ar_arming_sigma_m: Option<f64>,
        ratio_threshold: f64,
        receiver_antenna_corrections: Option<PyReceiverAntennaCorrections>,
    ) -> PyResult<Self> {
        let dynamics_model = extract_dynamics_model(&dynamics)?;
        Ok(Self {
            inner: UpdateOpts {
                hold_sigma_m,
                position_tol_m,
                ambiguity_tol_m,
                max_iterations,
                process_noise_baseline_sigma_m,
                dynamics_model,
                float_only_systems,
                report_residuals,
                receiver_antenna_corrections: receiver_antenna_corrections.map(|c| c.inner),
                ar_arming_sigma_m,
                search: SearchOpts { ratio_threshold },
            },
        })
    }

    #[getter]
    fn hold_sigma_m(&self) -> f64 {
        self.inner.hold_sigma_m
    }

    #[getter]
    fn report_residuals(&self) -> bool {
        self.inner.report_residuals
    }

    #[getter]
    fn ratio_threshold(&self) -> f64 {
        self.inner.search.ratio_threshold
    }

    #[getter]
    fn receiver_antenna_corrections(&self) -> Option<PyReceiverAntennaCorrections> {
        self.inner
            .receiver_antenna_corrections
            .clone()
            .map(|inner| PyReceiverAntennaCorrections { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkArcUpdateOptions(hold_sigma_m={:.3e}, ratio_threshold={:.3})",
            self.inner.hold_sigma_m, self.inner.search.ratio_threshold
        )
    }
}

impl Default for PyRtkArcUpdateOptions {
    fn default() -> Self {
        Self::new(
            1.0e-4,
            POSITION_TOL_M,
            AMBIGUITY_TOL_M,
            MAX_ITERATIONS,
            0.0,
            "constant_position".to_string(),
            Vec::new(),
            false,
            None,
            RATIO_THRESHOLD,
            None,
        )
        .expect("constant_position is a valid dynamics model")
    }
}

/// Optional preprocessing chained ahead of the sequential RTK arc solve.
#[pyclass(module = "sidereon._sidereon", name = "RtkArcPreprocessing")]
#[derive(Clone, PartialEq)]
pub struct PyRtkArcPreprocessing {
    inner: RtkArcPreprocessing,
    /// `RtkArcConfig::min_ambiguity_epochs`, kept here because every solve that
    /// splits arcs takes this class.
    min_ambiguity_epochs: usize,
}

impl Default for PyRtkArcPreprocessing {
    fn default() -> Self {
        Self {
            inner: RtkArcPreprocessing::default(),
            min_ambiguity_epochs: sidereon_core::rtk_filter::defaults::MIN_AMBIGUITY_EPOCHS,
        }
    }
}

/// The label that switches the search for cycle slips off.
const NO_CYCLE_SLIP_SEARCH: &str = "off";

fn cycle_slip_label(policy: Option<CycleSlipPolicy>) -> &'static str {
    policy.map_or(NO_CYCLE_SLIP_SEARCH, cycle_slip_policy_label)
}

fn default_cycle_slip_label() -> &'static str {
    cycle_slip_label(RtkArcPreprocessing::default().cycle_slip)
}

#[pymethods]
impl PyRtkArcPreprocessing {
    /// Create optional RTK arc preprocessing controls.
    ///
    /// Stages run before the solve in this fixed order: cycle-slip handling, then
    /// Hatch code smoothing, then elevation masking.
    ///
    /// `cycle_slip` reads each observation's `lli` and the gaps of a satellite.
    /// `"split_arc"`, the default and the meaning of `None`, starts a new
    /// ambiguity at a slip or after a gap, `"drop_satellite"` leaves the
    /// satellite out, `"error"` raises, and `"off"` does not look for slips.
    /// `min_ambiguity_epochs` is the least number of epochs of a part that a slip
    /// or a gap has cut off; shorter parts are left out unless an epoch or a
    /// constellation needs them, and 1 keeps every part. It applies only with
    /// `"split_arc"` and raises `ValueError` otherwise.
    /// `hatch_window_cap` is the code-smoothing window cap (`None` skips
    /// smoothing). `elevation_mask_deg` masks satellites at the base receiver below
    /// the given elevation (`None` skips masking).
    #[new]
    #[pyo3(signature = (
        cycle_slip=Some(default_cycle_slip_label()),
        hatch_window_cap=None,
        elevation_mask_deg=None,
        min_ambiguity_epochs=Some(sidereon_core::rtk_filter::defaults::MIN_AMBIGUITY_EPOCHS),
    ), text_signature = "(cycle_slip='split_arc', hatch_window_cap=None, elevation_mask_deg=None, min_ambiguity_epochs=2)")]
    fn new(
        cycle_slip: Option<&str>,
        hatch_window_cap: Option<usize>,
        elevation_mask_deg: Option<f64>,
        min_ambiguity_epochs: Option<usize>,
    ) -> PyResult<Self> {
        let default = Self::default();
        let cycle_slip = match cycle_slip {
            None => default.inner.cycle_slip,
            Some(NO_CYCLE_SLIP_SEARCH) => None,
            Some(label) => Some(extract_cycle_slip_policy(label)?),
        };
        let min_ambiguity_epochs = min_ambiguity_epochs.unwrap_or(default.min_ambiguity_epochs);
        if cycle_slip != Some(CycleSlipPolicy::SplitArc) {
            check_applies(
                "cycle_slip=\"split_arc\"",
                &[(
                    "min_ambiguity_epochs",
                    min_ambiguity_epochs != default.min_ambiguity_epochs,
                )],
            )?;
        }
        Ok(Self {
            min_ambiguity_epochs,
            inner: RtkArcPreprocessing {
                cycle_slip,
                hatch_window_cap,
                elevation_mask_deg,
            },
        })
    }

    #[getter]
    fn cycle_slip(&self) -> &'static str {
        cycle_slip_label(self.inner.cycle_slip)
    }

    /// Least number of epochs of a part of an arc that a slip or a gap has cut off.
    #[getter]
    fn min_ambiguity_epochs(&self) -> usize {
        self.min_ambiguity_epochs
    }

    #[getter]
    fn hatch_window_cap(&self) -> Option<usize> {
        self.inner.hatch_window_cap
    }

    #[getter]
    fn elevation_mask_deg(&self) -> Option<f64> {
        self.inner.elevation_mask_deg
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkArcPreprocessing(cycle_slip={:?}, hatch_window_cap={:?}, elevation_mask_deg={:?}, min_ambiguity_epochs={})",
            cycle_slip_label(self.inner.cycle_slip),
            self.inner.hatch_window_cap,
            self.inner.elevation_mask_deg,
            self.min_ambiguity_epochs,
        )
    }
}

pub(crate) fn reference_selection(
    reference_satellite: Option<String>,
    reference_per_system: Option<BTreeMap<String, String>>,
) -> PyResult<BaselineReferenceSelection> {
    match (reference_per_system, reference_satellite) {
        (Some(per_system), Some(sat)) if !per_system.values().any(|value| *value == sat) => {
            Err(PyValueError::new_err(
                "reference_satellite is not among the satellites of reference_per_system",
            ))
        }
        (Some(per_system), _) => Ok(BaselineReferenceSelection::PerSystem(per_system)),
        (None, Some(sat)) => Ok(BaselineReferenceSelection::Satellite(sat)),
        (None, None) => Ok(BaselineReferenceSelection::Auto),
    }
}

/// Refuse an update option that a static solve leaves out. It takes the antenna
/// corrections and the float-only systems of the update options.
fn check_static_update_options(options: &UpdateOpts) -> PyResult<()> {
    let default = PyRtkArcUpdateOptions::default().inner;
    let stated = [
        ("hold_sigma_m", options.hold_sigma_m != default.hold_sigma_m),
        (
            "position_tol_m",
            options.position_tol_m != default.position_tol_m,
        ),
        (
            "ambiguity_tol_m",
            options.ambiguity_tol_m != default.ambiguity_tol_m,
        ),
        (
            "max_iterations",
            options.max_iterations != default.max_iterations,
        ),
        (
            "process_noise_baseline_sigma_m",
            options.process_noise_baseline_sigma_m != default.process_noise_baseline_sigma_m,
        ),
        ("dynamics", options.dynamics_model != default.dynamics_model),
        ("report_residuals", options.report_residuals),
        ("ar_arming_sigma_m", options.ar_arming_sigma_m.is_some()),
        (
            "ratio_threshold",
            options.search.ratio_threshold != default.search.ratio_threshold,
        ),
    ];
    match stated.iter().find(|(_, stated)| *stated) {
        Some((name, _)) => Err(PyValueError::new_err(format!(
            "update_options.{name} is not applied by a static solve"
        ))),
        None => Ok(()),
    }
}

/// Default prior sigma of the RINEX baseline solves, metres.
const PRIOR_SIGMA_M: f64 = 30.0;

/// Refuse a prior that a static solve leaves out.
fn check_static_priors(baseline_prior_sigma_m: f64, ambiguity_prior_sigma_m: f64) -> PyResult<()> {
    for (name, value) in [
        ("baseline_prior_sigma_m", baseline_prior_sigma_m),
        ("ambiguity_prior_sigma_m", ambiguity_prior_sigma_m),
    ] {
        if value != PRIOR_SIGMA_M {
            return Err(PyValueError::new_err(format!(
                "{name} is not applied by a static solve"
            )));
        }
    }
    Ok(())
}

/// Complete typed configuration for a sequential RTK arc solve.
#[pyclass(module = "sidereon._sidereon", name = "RtkArcConfig")]
pub struct PyRtkArcConfig {
    inner: RtkArcConfig,
}

#[pymethods]
impl PyRtkArcConfig {
    /// Create a sequential RTK arc configuration.
    ///
    /// Reference selection is geometry-based per constellation by default;
    /// pass `reference_per_system` (a constellation-letter to satellite-id map)
    /// or `reference_satellite` (single-system data only) to fix it.
    #[new]
    #[pyo3(signature = (
        base,
        model,
        wavelengths_m,
        offsets_m,
        baseline_prior_sigma_m,
        ambiguity_prior_sigma_m,
        initial_baseline_m=[0.0; 3],
        update_options=None,
        reference_satellite=None,
        reference_per_system=None,
        preprocessing=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        base: [f64; 3],
        model: &PyRtkMeasurementModel,
        wavelengths_m: BTreeMap<String, f64>,
        offsets_m: BTreeMap<String, f64>,
        baseline_prior_sigma_m: f64,
        ambiguity_prior_sigma_m: f64,
        initial_baseline_m: [f64; 3],
        update_options: Option<Py<PyRtkArcUpdateOptions>>,
        reference_satellite: Option<String>,
        reference_per_system: Option<BTreeMap<String, String>>,
        preprocessing: Option<Py<PyRtkArcPreprocessing>>,
    ) -> PyResult<Self> {
        let reference = reference_selection(reference_satellite, reference_per_system)?;
        let update_opts = option_py_or_default(
            py,
            update_options.as_ref(),
            |value| value.inner.clone(),
            || PyRtkArcUpdateOptions::default().inner,
        );
        let PyRtkArcPreprocessing {
            inner: preprocessing,
            min_ambiguity_epochs,
        } = preprocessing_from_optional(py, preprocessing);
        let mut inner = RtkArcConfig::new(
            base,
            reference.clone(),
            model.inner,
            baseline_prior_sigma_m,
            ambiguity_prior_sigma_m,
            initial_baseline_m,
            wavelengths_m.clone(),
            offsets_m.clone(),
            update_opts.clone(),
            preprocessing.clone(),
        );
        inner.base_m = base;
        inner.reference = reference;
        inner.model = model.inner;
        inner.baseline_prior_sigma_m = baseline_prior_sigma_m;
        inner.ambiguity_prior_sigma_m = ambiguity_prior_sigma_m;
        inner.initial_baseline_m = initial_baseline_m;
        inner.wavelengths_m = wavelengths_m;
        inner.offsets_m = offsets_m;
        inner.update_opts = update_opts;
        inner.preprocessing = preprocessing;
        inner.min_ambiguity_epochs = min_ambiguity_epochs;
        Ok(Self { inner })
    }

    #[getter]
    fn base(&self) -> [f64; 3] {
        self.inner.base_m
    }

    #[getter]
    fn initial_baseline_m(&self) -> [f64; 3] {
        self.inner.initial_baseline_m
    }

    /// Optional preprocessing chained ahead of the solve.
    #[getter]
    fn preprocessing(&self) -> PyRtkArcPreprocessing {
        PyRtkArcPreprocessing {
            inner: self.inner.preprocessing.clone(),
            min_ambiguity_epochs: self.inner.min_ambiguity_epochs,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkArcConfig(base=[{:.3}, {:.3}, {:.3}], ambiguities={})",
            self.inner.base_m[0],
            self.inner.base_m[1],
            self.inner.base_m[2],
            self.inner.wavelengths_m.len()
        )
    }
}

/// LAMBDA integer-search diagnostics for one RTK arc epoch.
#[pyclass(module = "sidereon._sidereon", name = "RtkArcIntegerSearch")]
#[derive(Clone)]
pub struct PyRtkArcIntegerSearch {
    inner: IntegerSearchMeta,
}

#[pymethods]
impl PyRtkArcIntegerSearch {
    #[getter]
    fn integer_status(&self) -> PyIntegerStatus {
        self.inner.integer_status.into()
    }

    #[getter]
    fn integer_method(&self) -> &str {
        self.inner.integer_method
    }

    #[getter]
    fn integer_ratio(&self) -> Option<f64> {
        self.inner.integer_ratio
    }

    #[getter]
    fn integer_best_score(&self) -> Option<f64> {
        self.inner.integer_best_score
    }

    #[getter]
    fn integer_second_best_score(&self) -> Option<f64> {
        self.inner.integer_second_best_score
    }

    #[getter]
    fn integer_candidates(&self) -> usize {
        self.inner.integer_candidates
    }

    /// Ambiguity ids in the order of the search and of its covariance.
    #[getter]
    fn ambiguity_order(&self) -> Vec<String> {
        self.inner.ambiguity_search.order.clone()
    }

    /// Float ambiguities that the search started from, in cycles, keyed by ambiguity id.
    #[getter]
    fn float_ambiguities_cycles(&self) -> BTreeMap<String, f64> {
        let float = &self.inner.ambiguity_search.float_cycles;
        float.iter().cloned().collect()
    }

    /// Covariance of the float ambiguities, cycles squared, in the order of the search.
    #[getter]
    fn ambiguity_covariance_cycles2<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        flat_square_to_array(py, &self.inner.ambiguity_search.covariance_cycles)
    }

    /// Offsets between metres and whole cycles, in metres, keyed by ambiguity id.
    #[getter]
    fn ambiguity_offsets_m(&self) -> BTreeMap<String, f64> {
        self.inner.ambiguity_offsets_m.iter().cloned().collect()
    }

    /// The search over parts of the ambiguities.
    #[getter]
    fn partial(&self) -> PyRtkPartialSearch {
        PyRtkPartialSearch {
            inner: self.inner.partial.clone(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkArcIntegerSearch(integer_status={:?}, integer_candidates={})",
            self.inner.integer_status, self.inner.integer_candidates
        )
    }
}

/// The search that fixes only a part of the ambiguities when not all of them can be fixed.
#[pyclass(module = "sidereon._sidereon", name = "RtkPartialSearch", frozen)]
pub struct PyRtkPartialSearch {
    inner: PartialSearchMeta,
}

#[pymethods]
impl PyRtkPartialSearch {
    /// Whether the options allow to fix a part.
    #[getter]
    fn enabled(&self) -> bool {
        self.inner.enabled
    }

    /// Whether a part was fixed.
    #[getter]
    fn fixed(&self) -> bool {
        self.inner.fixed
    }

    /// Ids of the fixed ambiguities.
    #[getter]
    fn fixed_ambiguities(&self) -> Vec<String> {
        self.inner.fixed_ambiguities.clone()
    }

    /// Ids of the ambiguities that stayed float.
    #[getter]
    fn free_ambiguities(&self) -> Vec<String> {
        self.inner.free_ambiguities.clone()
    }

    /// Ratio of the search over all ambiguities that came before.
    #[getter]
    fn full_set_ratio(&self) -> Option<f64> {
        self.inner.full_set.as_ref()?.integer_ratio
    }

    /// Integer status of the search over all ambiguities that came before.
    #[getter]
    fn full_set_status(&self) -> Option<PyIntegerStatus> {
        let full_set = self.inner.full_set.as_ref()?;
        Some(full_set.integer_status.into())
    }

    /// Number of parts tried, where every part was.
    #[getter]
    fn exhaustive_subsets_evaluated(&self) -> Option<usize> {
        self.inner.exhaustive_subsets_evaluated
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkPartialSearch(enabled={}, fixed={}, free_ambiguities={:?})",
            if self.inner.enabled { "True" } else { "False" },
            if self.inner.fixed { "True" } else { "False" },
            self.inner.free_ambiguities
        )
    }
}

/// One public residual row at an RTK arc epoch's reported solution.
#[pyclass(module = "sidereon._sidereon", name = "RtkArcResidual")]
#[derive(Clone)]
pub struct PyRtkArcResidual {
    inner: FloatResidual,
}

#[pymethods]
impl PyRtkArcResidual {
    #[getter]
    fn epoch_index(&self) -> usize {
        self.inner.epoch_index
    }
    #[getter]
    fn satellite_id(&self) -> &str {
        &self.inner.satellite_id
    }
    #[getter]
    fn reference_satellite_id(&self) -> &str {
        &self.inner.reference_satellite_id
    }
    #[getter]
    fn ambiguity_id(&self) -> &str {
        &self.inner.ambiguity_id
    }
    #[getter]
    fn code_m(&self) -> f64 {
        self.inner.code_m
    }
    #[getter]
    fn phase_m(&self) -> f64 {
        self.inner.phase_m
    }
    #[getter]
    fn code_sigma_m(&self) -> f64 {
        self.inner.code_sigma_m
    }
    #[getter]
    fn phase_sigma_m(&self) -> f64 {
        self.inner.phase_sigma_m
    }
    #[getter]
    fn code_normalized(&self) -> f64 {
        self.inner.code_normalized
    }
    #[getter]
    fn phase_normalized(&self) -> f64 {
        self.inner.phase_normalized
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkArcResidual(satellite_id={:?}, reference_satellite_id={:?})",
            self.inner.satellite_id, self.inner.reference_satellite_id
        )
    }
}

/// One epoch's reported baseline/ambiguity solution from the RTK arc driver.
/// Reason a held ambiguity was released during a reference change.
#[pyclass(
    module = "sidereon._sidereon",
    name = "RtkHoldReleaseReason",
    eq,
    eq_int
)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyRtkHoldReleaseReason {
    /// The new reference did not have a held integer.
    UNHELD_REFERENCE,
    /// Carrier wavelengths do not share an integer lattice.
    INCOMPATIBLE_WAVELENGTHS,
}

#[pymethods]
impl PyRtkHoldReleaseReason {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// A released held ambiguity and its reason.
#[pyclass(module = "sidereon._sidereon", name = "ReleasedRtkHold")]
#[derive(Clone)]
pub struct PyReleasedRtkHold {
    inner: sidereon_core::rtk_filter::ReleasedRtkHold,
}
#[pymethods]
impl PyReleasedRtkHold {
    #[getter]
    fn ambiguity_id(&self) -> &str {
        &self.inner.ambiguity_id
    }
    #[getter]
    fn reason(&self) -> PyRtkHoldReleaseReason {
        match self.inner.reason {
            sidereon_core::rtk_filter::RtkHoldReleaseReason::UnheldReference => {
                PyRtkHoldReleaseReason::UNHELD_REFERENCE
            }
            sidereon_core::rtk_filter::RtkHoldReleaseReason::IncompatibleWavelengths => {
                PyRtkHoldReleaseReason::INCOMPATIBLE_WAVELENGTHS
            }
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "RtkArcEpochSolution")]
#[derive(Clone)]
pub struct PyRtkArcEpochSolution {
    inner: RtkArcEpochSolution,
}

#[pymethods]
impl PyRtkArcEpochSolution {
    /// Ambiguity-conditioned reported baseline, numpy `[dx, dy, dz]` metres.
    #[getter]
    fn reported_baseline<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.reported_baseline_m)
    }

    #[getter]
    fn reported_baseline_m(&self) -> [f64; 3] {
        self.inner.reported_baseline_m
    }

    /// Carried float (Kalman posterior) baseline, numpy `[dx, dy, dz]` metres.
    #[getter]
    fn float_baseline<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.float_baseline_m)
    }

    #[getter]
    fn float_baseline_m(&self) -> [f64; 3] {
        self.inner.float_baseline_m
    }

    #[getter]
    fn integer_fixed(&self) -> bool {
        self.inner.integer_fixed
    }

    #[getter]
    fn integer_ratio(&self) -> f64 {
        self.inner.integer_ratio
    }

    #[getter]
    fn newly_fixed(&self) -> Vec<String> {
        self.inner.newly_fixed.clone()
    }

    #[getter]
    fn fixed_ids(&self) -> Vec<String> {
        self.inner.fixed_ids.clone()
    }

    /// Reported single-difference ambiguities as `(id, metres)` in column order.
    #[getter]
    fn sd_ambiguities_m(&self) -> Vec<(String, f64)> {
        self.inner.sd_ambiguities_m.clone()
    }

    #[getter]
    fn fixed_double_difference_ids(&self) -> Vec<String> {
        self.inner.fixed_double_difference_ids.clone()
    }

    #[getter]
    fn used_satellite_ids(&self) -> Vec<String> {
        self.inner.used_satellite_ids.clone()
    }

    /// Satellites screened by the rover elevation mask.
    #[getter]
    fn elevation_masked_satellite_ids(&self) -> Vec<String> {
        self.inner.elevation_masked_satellite_ids.clone()
    }
    /// Per-system reference satellites used in this epoch.
    #[getter]
    fn reference_satellite_ids(&self) -> Vec<String> {
        self.inner.reference_satellite_ids.clone()
    }
    /// Whether the elevation-mask iteration converged.
    #[getter]
    fn elevation_mask_converged(&self) -> bool {
        self.inner.elevation_mask_converged
    }
    /// Released ambiguity IDs and their distinct release reasons.
    #[getter]
    fn released_holds(&self) -> Vec<PyReleasedRtkHold> {
        self.inner
            .released_holds
            .iter()
            .cloned()
            .map(|inner| PyReleasedRtkHold { inner })
            .collect()
    }

    /// LAMBDA search diagnostics, or `None` when no search ran this epoch.
    #[getter]
    fn search(&self) -> Option<PyRtkArcIntegerSearch> {
        self.inner
            .search
            .clone()
            .map(|inner| PyRtkArcIntegerSearch { inner })
    }

    /// Public residual rows at the reported solution (empty unless enabled).
    #[getter]
    fn residuals(&self) -> Vec<PyRtkArcResidual> {
        self.inner
            .residuals
            .iter()
            .map(|inner| PyRtkArcResidual {
                inner: inner.clone(),
            })
            .collect()
    }

    /// Geometry observability and covariance-validation diagnostics.
    #[getter]
    fn geometry_quality(&self) -> PyGeometryQuality {
        self.inner.geometry_quality.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkArcEpochSolution(reported_baseline=[{:.4}, {:.4}, {:.4}], integer_fixed={})",
            self.inner.reported_baseline_m[0],
            self.inner.reported_baseline_m[1],
            self.inner.reported_baseline_m[2],
            self.inner.integer_fixed
        )
    }
}

/// The carried sequential filter state after the last RTK arc epoch.
#[pyclass(module = "sidereon._sidereon", name = "RtkFilterState")]
#[derive(Clone)]
pub struct PyRtkFilterState {
    inner: FilterState,
}

#[pymethods]
impl PyRtkFilterState {
    /// Copy this carried state with caller-supplied per-system reference ids.
    fn with_references(&self, references: BTreeMap<String, String>) -> Self {
        let mut inner = self.inner.clone();
        inner.references = references;
        Self { inner }
    }

    /// Copy this carried state with caller-supplied held integer and metre maps.
    fn with_fixed_holds(
        &self,
        fixed_cycles: BTreeMap<String, i64>,
        fixed_m: BTreeMap<String, f64>,
    ) -> Self {
        let mut inner = self.inner.clone();
        inner.fixed_cycles = fixed_cycles;
        inner.fixed_m = fixed_m;
        Self { inner }
    }
    #[getter]
    fn version(&self) -> u16 {
        self.inner.version
    }

    /// Per-constellation reference single-difference ambiguity ids.
    #[getter]
    fn references(&self) -> BTreeMap<String, String> {
        self.inner.references.clone()
    }

    /// Single-difference ambiguity ids, in information-matrix column order.
    #[getter]
    fn sd_ambiguity_ids(&self) -> Vec<String> {
        self.inner.sd_ambiguity_ids.clone()
    }

    /// Float (Kalman posterior) baseline, numpy `[dx, dy, dz]` metres.
    #[getter]
    fn baseline<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.baseline_m)
    }

    #[getter]
    fn baseline_m(&self) -> [f64; 3] {
        self.inner.baseline_m
    }

    /// Float single-difference ambiguities (metres), parallel to the ids.
    #[getter]
    fn sd_ambiguities_m(&self) -> Vec<f64> {
        self.inner.sd_ambiguities_m.clone()
    }

    /// Row-major `n x n` information matrix, `n = 3 + sd_ambiguity_ids.len()`.
    #[getter]
    fn information(&self) -> Vec<f64> {
        self.inner.information.clone()
    }

    #[getter]
    fn ambiguity_prior_sigma_m(&self) -> f64 {
        self.inner.ambiguity_prior_sigma_m
    }

    #[getter]
    fn epoch_count(&self) -> usize {
        self.inner.epoch_count
    }

    /// Held fixed integer double-difference ambiguities (id to cycles).
    #[getter]
    fn fixed_cycles(&self) -> BTreeMap<String, i64> {
        self.inner.fixed_cycles.clone()
    }

    /// Held fixed double-difference ambiguities (id to metres).
    #[getter]
    fn fixed_m(&self) -> BTreeMap<String, f64> {
        self.inner.fixed_m.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkFilterState(sd_ambiguity_ids={}, epoch_count={})",
            self.inner.sd_ambiguity_ids.len(),
            self.inner.epoch_count
        )
    }
}

/// One streaming RTK update result.
#[pyclass(module = "sidereon._sidereon", name = "RtkEpochUpdate")]
pub struct PyRtkEpochUpdate {
    inner: sidereon_core::rtk_filter::EpochUpdate,
}
#[pymethods]
impl PyRtkEpochUpdate {
    #[getter]
    fn state(&self) -> PyRtkFilterState {
        PyRtkFilterState {
            inner: self.inner.state.clone(),
        }
    }
    #[getter]
    fn reported_baseline_m(&self) -> [f64; 3] {
        self.inner.reported_baseline_m
    }
    #[getter]
    fn integer_fixed(&self) -> bool {
        self.inner.integer_fixed
    }
    #[getter]
    fn fixed_ids(&self) -> Vec<String> {
        self.inner.fixed_ids.clone()
    }
}

/// Update a carried RTK filter state with a prepared epoch.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn update_rtk_epoch(
    py: Python<'_>,
    state: &PyRtkFilterState,
    epoch: &PyRtkEpoch,
    base: [f64; 3],
    model: &PyRtkMeasurementModel,
    wavelengths_m: BTreeMap<String, f64>,
    offsets_m: BTreeMap<String, f64>,
    options: &PyRtkArcUpdateOptions,
) -> PyResult<PyRtkEpochUpdate> {
    sidereon_core::rtk_filter::update_epoch(
        state.inner.clone(),
        &epoch.inner,
        base,
        &model.inner,
        &wavelengths_m,
        &offsets_m,
        &options.inner,
    )
    .map(|inner| PyRtkEpochUpdate { inner })
    .map_err(|e| crate::solve_error_detail::rtk_update_error(py, e))
}

/// Split-arc metadata produced by cycle-slip preprocessing under the
/// `"split_arc"` policy.
#[pyclass(module = "sidereon._sidereon", name = "CycleSlipSplitArc")]
#[derive(Clone)]
pub struct PyCycleSlipSplitArc {
    pub(crate) inner: CycleSlipSplitArc,
}

#[pymethods]
impl PyCycleSlipSplitArc {
    /// Receiver side the split occurred on (`"base"` or `"rover"`).
    #[getter]
    fn receiver(&self) -> &'static str {
        cycle_slip_receiver_label(self.inner.receiver)
    }

    #[getter]
    fn satellite_id(&self) -> &str {
        &self.inner.satellite_id
    }

    #[getter]
    fn ambiguity_id(&self) -> &str {
        &self.inner.ambiguity_id
    }

    #[getter]
    fn start_epoch_index(&self) -> usize {
        self.inner.start_epoch_index
    }

    #[getter]
    fn end_epoch_index(&self) -> usize {
        self.inner.end_epoch_index
    }

    #[getter]
    fn n_epochs(&self) -> usize {
        self.inner.n_epochs
    }

    fn __repr__(&self) -> String {
        format!(
            "CycleSlipSplitArc(satellite_id={:?}, ambiguity_id={:?}, start_epoch_index={}, \
             end_epoch_index={})",
            self.inner.satellite_id,
            self.inner.ambiguity_id,
            self.inner.start_epoch_index,
            self.inner.end_epoch_index,
        )
    }
}

/// Full sequential RTK arc solution.
#[pyclass(module = "sidereon._sidereon", name = "RtkArcSolution")]
pub struct PyRtkArcSolution {
    inner: RtkArcSolution,
}

#[pymethods]
impl PyRtkArcSolution {
    /// Per-constellation reference single-difference ambiguity ids.
    #[getter]
    fn references(&self) -> BTreeMap<String, String> {
        self.inner.references.clone()
    }

    /// Per-epoch reported solutions, in input order.
    #[getter]
    fn epochs(&self) -> Vec<PyRtkArcEpochSolution> {
        self.inner
            .epochs
            .iter()
            .map(|inner| PyRtkArcEpochSolution {
                inner: inner.clone(),
            })
            .collect()
    }

    /// Final carried filter state after the last epoch.
    #[getter]
    fn final_state(&self) -> PyRtkFilterState {
        PyRtkFilterState {
            inner: self.inner.final_state.clone(),
        }
    }

    /// Satellites dropped during cycle-slip preprocessing under the
    /// `"drop_satellite"` policy, sorted. Empty when cycle-slip preprocessing is
    /// disabled or no slip occurred.
    #[getter]
    fn dropped_sats(&self) -> Vec<String> {
        self.inner.dropped_sats.clone()
    }

    /// Split-arc metadata produced by cycle-slip preprocessing under the
    /// `"split_arc"` policy. Empty otherwise.
    #[getter]
    fn split_cycle_slip_arcs(&self) -> Vec<PyCycleSlipSplitArc> {
        self.inner
            .split_cycle_slip_arcs
            .iter()
            .map(|inner| PyCycleSlipSplitArc {
                inner: inner.clone(),
            })
            .collect()
    }

    /// Satellites masked below the elevation mask in any epoch, sorted. Empty when
    /// elevation masking is disabled.
    #[getter]
    fn elevation_masked_sats(&self) -> Vec<String> {
        self.inner.elevation_masked_sats.clone()
    }

    /// Posterior measurement covariance (row-major `n x n`, metres squared): the
    /// inverse of `final_state`'s information matrix. Empty only if that inversion
    /// is singular.
    #[getter]
    fn measurement_covariance(&self) -> Vec<f64> {
        self.inner.measurement_covariance.clone()
    }

    /// Posterior measurement covariance as a square numpy matrix.
    #[getter]
    fn measurement_covariance_matrix<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        flat_square_to_array(py, &self.inner.measurement_covariance)
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkArcSolution(references={}, epochs={})",
            self.inner.references.len(),
            self.inner.epochs.len()
        )
    }
}

/// Solve a sequential RTK baseline arc from raw rover+base epochs.
///
/// `epochs` is a list of `RtkArcEpoch`; `config` is an `RtkArcConfig`. Reference
/// satellites are selected once for the whole arc; an epoch whose update fails
/// aborts the arc at that epoch. Returns an `RtkArcSolution`. Raises `SolveError`
/// on an empty arc, too few satellites, reference-selection failure, or a
/// per-epoch update failure.
#[pyfunction]
#[pyo3(signature = (epochs, config))]
fn solve_rtk_arc(
    py: Python<'_>,
    epochs: Vec<Py<PyRtkArcEpoch>>,
    config: &PyRtkArcConfig,
) -> PyResult<PyRtkArcSolution> {
    let epochs: Vec<RtkArcEpoch> = epochs
        .iter()
        .map(|epoch| epoch.borrow(py).inner.clone())
        .collect();
    let inner = detached(|| core_solve_rtk_arc(&epochs, &config.inner))
        .map_err(|error| crate::solve_error_detail::rtk_arc_error(py, error))?;
    Ok(PyRtkArcSolution { inner })
}

/// Complete typed configuration for a static RTK arc solve.
#[pyclass(module = "sidereon._sidereon", name = "RtkStaticArcConfig")]
pub struct PyRtkStaticArcConfig {
    inner: RtkStaticArcConfig,
}

#[pymethods]
impl PyRtkStaticArcConfig {
    /// Create a static RTK arc configuration.
    ///
    /// A static solve takes `receiver_antenna_corrections` and
    /// `float_only_systems` of the arc's update options; any other one that is
    /// not its default raises `ValueError`. It does not apply the prior sigmas
    /// of `arc`.
    #[new]
    #[pyo3(signature = (
        arc,
        float_options=None,
        fixed_options=None,
        residual_options=None,
    ))]
    fn new(
        py: Python<'_>,
        arc: &PyRtkArcConfig,
        float_options: Option<Py<PyRtkFloatOptions>>,
        fixed_options: Option<Py<PyRtkFixedOptions>>,
        residual_options: Option<Py<PyRtkResidualValidationOptions>>,
    ) -> PyResult<Self> {
        check_static_update_options(&arc.inner.update_opts)?;
        let opts = validated_fixed_opts_from_py(
            py,
            float_options.as_ref(),
            fixed_options.as_ref(),
            residual_options.as_ref(),
        );
        let mut inner = RtkStaticArcConfig::new(arc.inner.clone(), opts);
        inner.arc = arc.inner.clone();
        inner.opts = opts;
        Ok(Self { inner })
    }

    #[getter]
    fn base(&self) -> [f64; 3] {
        self.inner.arc.base_m
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkStaticArcConfig(base=[{:.3}, {:.3}, {:.3}])",
            self.inner.arc.base_m[0], self.inner.arc.base_m[1], self.inner.arc.base_m[2]
        )
    }
}

/// Static arc float and fixed RTK solution.
#[pyclass(module = "sidereon._sidereon", name = "RtkStaticArcSolution")]
pub struct PyRtkStaticArcSolution {
    inner: RtkStaticArcSolution,
    /// The measurements the RINEX arc builder left out for want of a carrier
    /// frequency, when this binding built the arc from RINEX observations.
    unresolved_carriers: Option<Vec<CoreRtkRinexUnresolvedCarrier>>,
}

impl PyRtkStaticArcSolution {
    fn from_arc_records(inner: RtkStaticArcSolution) -> Self {
        Self {
            inner,
            unresolved_carriers: None,
        }
    }
}

#[pymethods]
impl PyRtkStaticArcSolution {
    /// Measurements the RINEX arc builder left out of an epoch because a
    /// selected phase observable has no carrier frequency, for a solution
    /// solved directly from RINEX by `solve_static_rinex_rtk_baseline` or
    /// `solve_wide_lane_fixed_rinex_rtk_baseline`. None for a solution solved
    /// from arc records the caller supplied, and for the reference-station
    /// solve, whose core entry point does not return the list.
    #[getter]
    fn unresolved_carriers(&self) -> Option<Vec<PyRtkRinexUnresolvedCarrier>> {
        self.unresolved_carriers.as_deref().map(unresolved_carriers)
    }

    #[getter]
    fn references(&self) -> BTreeMap<String, String> {
        self.inner.references.clone()
    }

    #[getter]
    fn ambiguity_ids(&self) -> Vec<String> {
        self.inner.ambiguity_ids.clone()
    }

    #[getter]
    fn ambiguity_satellites(&self) -> BTreeMap<String, String> {
        self.inner.ambiguity_satellites.clone()
    }

    #[getter]
    fn float_solution(&self) -> PyRtkFloatSolution {
        PyRtkFloatSolution {
            inner: self.inner.float_solution.clone(),
        }
    }

    #[getter]
    fn fixed_solution(&self) -> PyRtkFixedSolution {
        PyRtkFixedSolution {
            inner: self.inner.fixed_solution.clone(),
        }
    }

    #[getter]
    fn dropped_sats(&self) -> Vec<String> {
        self.inner.dropped_sats.clone()
    }

    #[getter]
    fn split_cycle_slip_arcs(&self) -> Vec<PyCycleSlipSplitArc> {
        self.inner
            .split_cycle_slip_arcs
            .iter()
            .map(|inner| PyCycleSlipSplitArc {
                inner: inner.clone(),
            })
            .collect()
    }

    #[getter]
    fn elevation_masked_sats(&self) -> Vec<String> {
        self.inner.elevation_masked_sats.clone()
    }

    /// Whether the elevation-mask iteration converged.
    #[getter]
    fn elevation_mask_converged(&self) -> bool {
        self.inner.elevation_mask_converged
    }

    /// Geometry observability and covariance-validation diagnostics.
    #[getter]
    fn geometry_quality(&self) -> PyGeometryQuality {
        self.inner.geometry_quality.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkStaticArcSolution(references={}, ambiguity_ids={})",
            self.inner.references.len(),
            self.inner.ambiguity_ids.len()
        )
    }
}

/// Solve one static RTK baseline over a raw rover+base arc.
#[pyfunction]
#[pyo3(signature = (epochs, config))]
fn solve_static_rtk_arc(
    py: Python<'_>,
    epochs: Vec<Py<PyRtkArcEpoch>>,
    config: &PyRtkStaticArcConfig,
) -> PyResult<PyRtkStaticArcSolution> {
    let epochs: Vec<RtkArcEpoch> = epochs
        .iter()
        .map(|epoch| epoch.borrow(py).inner.clone())
        .collect();
    let inner = detached(|| core_solve_static_rtk_arc(&epochs, &config.inner))
        .map_err(|error| crate::solve_error_detail::rtk_static_arc_error(py, error))?;
    Ok(PyRtkStaticArcSolution::from_arc_records(inner))
}

/// One single-frequency RINEX code/carrier pair used to build RTK arc records.
#[pyclass(module = "sidereon._sidereon", name = "RtkRinexSignalPair")]
#[derive(Clone)]
pub struct PyRtkRinexSignalPair {
    inner: RtkRinexSignalPair,
}

#[pymethods]
impl PyRtkRinexSignalPair {
    /// Create a RINEX signal pair for one constellation.
    #[new]
    fn new(system: PyGnssSystem, code_observable: String, phase_observable: String) -> Self {
        Self {
            inner: RtkRinexSignalPair {
                system: system.into(),
                code_observable,
                phase_observable,
            },
        }
    }

    /// GPS `C1C` plus `L1C`.
    #[staticmethod]
    fn gps_l1_c() -> Self {
        Self {
            inner: RtkRinexSignalPair::gps_l1_c(),
        }
    }

    #[getter]
    fn system(&self) -> PyGnssSystem {
        self.inner.system.into()
    }

    #[getter]
    fn code_observable(&self) -> &str {
        &self.inner.code_observable
    }

    #[getter]
    fn phase_observable(&self) -> &str {
        &self.inner.phase_observable
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkRinexSignalPair(code_observable={:?}, phase_observable={:?})",
            self.inner.code_observable, self.inner.phase_observable
        )
    }
}

/// Options for building single-frequency RTK arc records from RINEX.
#[pyclass(module = "sidereon._sidereon", name = "RtkRinexArcOptions")]
#[derive(Clone)]
pub struct PyRtkRinexArcOptions {
    inner: CoreRtkRinexArcOptions,
}

#[pymethods]
impl PyRtkRinexArcOptions {
    /// Create RINEX RTK arc build options.
    #[new]
    #[pyo3(signature = (
        signal_pairs=None,
        max_epochs=None,
        min_common_satellites=sidereon_core::rtk_filter::RtkRinexArcOptions::gps_l1_c().min_common_satellites,
        include_prediction_time=sidereon_core::rtk_filter::RtkRinexArcOptions::gps_l1_c().include_prediction_time,
    ), text_signature = "(signal_pairs=None, max_epochs=None, min_common_satellites=4, include_prediction_time=True)")]
    fn new(
        py: Python<'_>,
        signal_pairs: Option<Vec<Py<PyRtkRinexSignalPair>>>,
        max_epochs: Option<usize>,
        min_common_satellites: usize,
        include_prediction_time: bool,
    ) -> Self {
        let signal_pairs = signal_pairs
            .map(|pairs| {
                pairs
                    .iter()
                    .map(|pair| pair.borrow(py).inner.clone())
                    .collect()
            })
            .unwrap_or_else(|| CoreRtkRinexArcOptions::gps_l1_c().signal_pairs);
        let mut inner = CoreRtkRinexArcOptions::new(
            signal_pairs.clone(),
            max_epochs,
            min_common_satellites,
            include_prediction_time,
        );
        inner.signal_pairs = signal_pairs;
        inner.max_epochs = max_epochs;
        inner.min_common_satellites = min_common_satellites;
        inner.include_prediction_time = include_prediction_time;
        Self { inner }
    }

    /// GPS `C1C` plus `L1C` defaults.
    #[staticmethod]
    fn gps_l1_c() -> Self {
        Self {
            inner: CoreRtkRinexArcOptions::gps_l1_c(),
        }
    }

    #[getter]
    fn signal_pairs(&self) -> Vec<PyRtkRinexSignalPair> {
        self.inner
            .signal_pairs
            .iter()
            .cloned()
            .map(|inner| PyRtkRinexSignalPair { inner })
            .collect()
    }

    #[getter]
    fn max_epochs(&self) -> Option<usize> {
        self.inner.max_epochs
    }

    #[getter]
    fn min_common_satellites(&self) -> usize {
        self.inner.min_common_satellites
    }

    #[getter]
    fn include_prediction_time(&self) -> bool {
        self.inner.include_prediction_time
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkRinexArcOptions(signal_pairs={}, max_epochs={:?})",
            self.inner.signal_pairs.len(),
            self.inner.max_epochs
        )
    }
}

/// The receiver whose observation file a reported RTK measurement comes from.
#[pyclass(module = "sidereon._sidereon", name = "RtkRinexReceiver", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(clippy::upper_case_acronyms)]
pub enum PyRtkRinexReceiver {
    /// The base receiver's file.
    BASE,
    /// The rover receiver's file.
    ROVER,
}

#[pymethods]
impl PyRtkRinexReceiver {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<CoreRtkRinexReceiver> for PyRtkRinexReceiver {
    fn from(receiver: CoreRtkRinexReceiver) -> Self {
        match receiver {
            CoreRtkRinexReceiver::Base => Self::BASE,
            CoreRtkRinexReceiver::Rover => Self::ROVER,
        }
    }
}

/// A satellite's measurement left out of one epoch because a selected phase
/// observable has no carrier frequency in the file's context.
///
/// `epoch_index` indexes the epochs of the receiver's own file.
#[pyclass(module = "sidereon._sidereon", name = "RtkRinexUnresolvedCarrier")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PyRtkRinexUnresolvedCarrier {
    inner: CoreRtkRinexUnresolvedCarrier,
}

fn unresolved_carriers(
    carriers: &[CoreRtkRinexUnresolvedCarrier],
) -> Vec<PyRtkRinexUnresolvedCarrier> {
    carriers
        .iter()
        .cloned()
        .map(|inner| PyRtkRinexUnresolvedCarrier { inner })
        .collect()
}

#[pymethods]
impl PyRtkRinexUnresolvedCarrier {
    /// The receiver whose file holds the measurement.
    #[getter]
    fn receiver(&self) -> PyRtkRinexReceiver {
        self.inner.receiver.into()
    }

    /// Index of the epoch in that receiver's file.
    #[getter]
    fn epoch_index(&self) -> usize {
        self.inner.epoch_index
    }

    /// Satellite token.
    #[getter]
    fn satellite_id(&self) -> &str {
        &self.inner.satellite_id
    }

    /// Full RINEX phase observable code with no carrier frequency.
    #[getter]
    fn observable_code(&self) -> &str {
        &self.inner.observable_code
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkRinexUnresolvedCarrier(receiver=RtkRinexReceiver.{:?}, epoch_index={}, satellite_id={:?}, observable_code={:?})",
            PyRtkRinexReceiver::from(self.inner.receiver),
            self.inner.epoch_index,
            self.inner.satellite_id,
            self.inner.observable_code
        )
    }

    fn __eq__(&self, other: &PyRtkRinexUnresolvedCarrier) -> bool {
        self.inner == other.inner
    }
}

/// Single-frequency RTK arc records built from RINEX.
#[pyclass(module = "sidereon._sidereon", name = "RinexRtkArc")]
pub struct PyRinexRtkArc {
    inner: CoreRtkRinexArc,
}

#[pymethods]
impl PyRinexRtkArc {
    #[getter]
    fn epochs(&self) -> Vec<PyRtkArcEpoch> {
        self.inner
            .epochs
            .iter()
            .cloned()
            .map(|inner| PyRtkArcEpoch { inner })
            .collect()
    }

    #[getter]
    fn wavelengths_m(&self) -> BTreeMap<String, f64> {
        self.inner.wavelengths_m.clone()
    }

    #[getter]
    fn offsets_m(&self) -> BTreeMap<String, f64> {
        self.inner.offsets_m.clone()
    }

    #[getter]
    fn skipped_epoch_count(&self) -> usize {
        self.inner.skipped_epoch_count
    }

    /// Measurements left out of an epoch because no configured signal pair of
    /// the satellite has a carrier frequency in the file's context - a GLONASS
    /// slot with no `GLONASS SLOT / FRQ #` channel, or one outside `-7..=6`.
    /// Only that satellite is left out of that epoch; the arc is built from
    /// the rest.
    #[getter]
    fn unresolved_carriers(&self) -> Vec<PyRtkRinexUnresolvedCarrier> {
        unresolved_carriers(&self.inner.unresolved_carriers)
    }

    fn __repr__(&self) -> String {
        format!(
            "RinexRtkArc(epochs={}, ambiguities={}, unresolved_carriers={})",
            self.inner.epochs.len(),
            self.inner.wavelengths_m.len(),
            self.inner.unresolved_carriers.len()
        )
    }
}

/// One dual-frequency RINEX signal selection for one constellation.
#[pyclass(module = "sidereon._sidereon", name = "RtkRinexDualSignalPair")]
#[derive(Clone)]
pub struct PyRtkRinexDualSignalPair {
    inner: RtkRinexDualSignalPair,
}

#[pymethods]
impl PyRtkRinexDualSignalPair {
    /// Create a dual-frequency RINEX signal selection.
    #[new]
    #[pyo3(signature = (
        system,
        code1_observable,
        phase1_observable,
        code2_observable,
        phase2_observable,
    ))]
    fn new(
        system: PyGnssSystem,
        code1_observable: String,
        phase1_observable: String,
        code2_observable: String,
        phase2_observable: String,
    ) -> Self {
        Self {
            inner: RtkRinexDualSignalPair {
                system: system.into(),
                code1_observable,
                phase1_observable,
                code2_observable,
                phase2_observable,
            },
        }
    }

    /// GPS `C1C`/`L1C` plus `C2W`/`L2W`.
    #[staticmethod]
    fn gps_l1_l2_cw() -> Self {
        Self {
            inner: RtkRinexDualSignalPair::gps_l1_l2_cw(),
        }
    }

    #[getter]
    fn system(&self) -> PyGnssSystem {
        self.inner.system.into()
    }

    #[getter]
    fn code1_observable(&self) -> &str {
        &self.inner.code1_observable
    }

    #[getter]
    fn phase1_observable(&self) -> &str {
        &self.inner.phase1_observable
    }

    #[getter]
    fn code2_observable(&self) -> &str {
        &self.inner.code2_observable
    }

    #[getter]
    fn phase2_observable(&self) -> &str {
        &self.inner.phase2_observable
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkRinexDualSignalPair(code1_observable={:?}, code2_observable={:?})",
            self.inner.code1_observable, self.inner.code2_observable
        )
    }
}

/// Options for building dual-frequency RTK arc records from RINEX.
#[pyclass(module = "sidereon._sidereon", name = "RtkRinexDualArcOptions")]
#[derive(Clone)]
pub struct PyRtkRinexDualArcOptions {
    inner: RtkRinexDualArcOptions,
}

#[pymethods]
impl PyRtkRinexDualArcOptions {
    /// Create dual-frequency RINEX RTK arc build options.
    #[new]
    #[pyo3(signature = (
        signal_pairs=None,
        max_epochs=None,
        min_common_satellites=sidereon_core::rtk_filter::RtkRinexDualArcOptions::gps_l1_l2_cw().min_common_satellites,
        include_prediction_time=sidereon_core::rtk_filter::RtkRinexDualArcOptions::gps_l1_l2_cw().include_prediction_time,
    ), text_signature = "(signal_pairs=None, max_epochs=None, min_common_satellites=4, include_prediction_time=True)")]
    fn new(
        py: Python<'_>,
        signal_pairs: Option<Vec<Py<PyRtkRinexDualSignalPair>>>,
        max_epochs: Option<usize>,
        min_common_satellites: usize,
        include_prediction_time: bool,
    ) -> Self {
        let signal_pairs = signal_pairs
            .map(|pairs| {
                pairs
                    .iter()
                    .map(|pair| pair.borrow(py).inner.clone())
                    .collect()
            })
            .unwrap_or_else(|| RtkRinexDualArcOptions::gps_l1_l2_cw().signal_pairs);
        let mut inner = RtkRinexDualArcOptions::new(
            signal_pairs.clone(),
            max_epochs,
            min_common_satellites,
            include_prediction_time,
        );
        inner.signal_pairs = signal_pairs;
        inner.max_epochs = max_epochs;
        inner.min_common_satellites = min_common_satellites;
        inner.include_prediction_time = include_prediction_time;
        Self { inner }
    }

    /// GPS `C1C`/`L1C` plus `C2W`/`L2W` defaults.
    #[staticmethod]
    fn gps_l1_l2_cw() -> Self {
        Self {
            inner: RtkRinexDualArcOptions::gps_l1_l2_cw(),
        }
    }

    #[getter]
    fn signal_pairs(&self) -> Vec<PyRtkRinexDualSignalPair> {
        self.inner
            .signal_pairs
            .iter()
            .cloned()
            .map(|inner| PyRtkRinexDualSignalPair { inner })
            .collect()
    }

    #[getter]
    fn max_epochs(&self) -> Option<usize> {
        self.inner.max_epochs
    }

    #[getter]
    fn min_common_satellites(&self) -> usize {
        self.inner.min_common_satellites
    }

    #[getter]
    fn include_prediction_time(&self) -> bool {
        self.inner.include_prediction_time
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkRinexDualArcOptions(signal_pairs={}, max_epochs={:?})",
            self.inner.signal_pairs.len(),
            self.inner.max_epochs
        )
    }
}

/// Dual-frequency RTK arc records built from RINEX.
#[pyclass(module = "sidereon._sidereon", name = "RinexDualFrequencyRtkArc")]
pub struct PyRinexDualFrequencyRtkArc {
    inner: CoreRtkRinexDualFrequencyArc,
}

#[pymethods]
impl PyRinexDualFrequencyRtkArc {
    #[getter]
    fn epochs(&self) -> Vec<PyRtkDualFrequencyArcEpoch> {
        self.inner
            .epochs
            .iter()
            .cloned()
            .map(|inner| PyRtkDualFrequencyArcEpoch { inner })
            .collect()
    }

    #[getter]
    fn skipped_epoch_count(&self) -> usize {
        self.inner.skipped_epoch_count
    }

    /// Measurements left out of an epoch because no configured signal pair of
    /// the satellite has both carrier frequencies in the file's context.
    #[getter]
    fn unresolved_carriers(&self) -> Vec<PyRtkRinexUnresolvedCarrier> {
        unresolved_carriers(&self.inner.unresolved_carriers)
    }

    fn __repr__(&self) -> String {
        format!(
            "RinexDualFrequencyRtkArc(epochs={}, unresolved_carriers={})",
            self.inner.epochs.len(),
            self.inner.unresolved_carriers.len()
        )
    }
}

fn rinex_arc_options_from_py(
    py: Python<'_>,
    options: Option<Py<PyRtkRinexArcOptions>>,
) -> CoreRtkRinexArcOptions {
    option_py_or_default(
        py,
        options.as_ref(),
        |value| value.inner.clone(),
        CoreRtkRinexArcOptions::gps_l1_c,
    )
}

fn rinex_dual_arc_options_from_py(
    py: Python<'_>,
    options: Option<Py<PyRtkRinexDualArcOptions>>,
) -> RtkRinexDualArcOptions {
    option_py_or_default(
        py,
        options.as_ref(),
        |value| value.inner.clone(),
        RtkRinexDualArcOptions::gps_l1_l2_cw,
    )
}

fn model_from_optional(py: Python<'_>, model: Option<Py<PyRtkMeasurementModel>>) -> MeasModel {
    option_py_or_default(py, model.as_ref(), |value| value.inner, default_rtk_model)
}

fn arc_update_options_from_optional(
    py: Python<'_>,
    update_options: Option<Py<PyRtkArcUpdateOptions>>,
) -> UpdateOpts {
    option_py_or_default(
        py,
        update_options.as_ref(),
        |value| value.inner.clone(),
        || PyRtkArcUpdateOptions::default().inner,
    )
}

fn preprocessing_from_optional(
    py: Python<'_>,
    preprocessing: Option<Py<PyRtkArcPreprocessing>>,
) -> PyRtkArcPreprocessing {
    option_py_or_default(
        py,
        preprocessing.as_ref(),
        PyRtkArcPreprocessing::clone,
        PyRtkArcPreprocessing::default,
    )
}

#[allow(clippy::too_many_arguments)]
fn static_arc_config_from_parts(
    py: Python<'_>,
    base: [f64; 3],
    model: MeasModel,
    wavelengths_m: BTreeMap<String, f64>,
    offsets_m: BTreeMap<String, f64>,
    initial_baseline_m: [f64; 3],
    baseline_prior_sigma_m: f64,
    ambiguity_prior_sigma_m: f64,
    update_options: Option<Py<PyRtkArcUpdateOptions>>,
    preprocessing: Option<Py<PyRtkArcPreprocessing>>,
    float_options: Option<Py<PyRtkFloatOptions>>,
    fixed_options: Option<Py<PyRtkFixedOptions>>,
    residual_options: Option<Py<PyRtkResidualValidationOptions>>,
) -> PyResult<RtkStaticArcConfig> {
    let update_opts = arc_update_options_from_optional(py, update_options);
    check_static_update_options(&update_opts)?;
    check_static_priors(baseline_prior_sigma_m, ambiguity_prior_sigma_m)?;
    let PyRtkArcPreprocessing {
        inner: preprocessing,
        min_ambiguity_epochs,
    } = preprocessing_from_optional(py, preprocessing);
    let mut arc = RtkArcConfig::new(
        base,
        BaselineReferenceSelection::Auto,
        model,
        baseline_prior_sigma_m,
        ambiguity_prior_sigma_m,
        initial_baseline_m,
        wavelengths_m.clone(),
        offsets_m.clone(),
        update_opts.clone(),
        preprocessing.clone(),
    );
    arc.base_m = base;
    arc.reference = BaselineReferenceSelection::Auto;
    arc.model = model;
    arc.baseline_prior_sigma_m = baseline_prior_sigma_m;
    arc.ambiguity_prior_sigma_m = ambiguity_prior_sigma_m;
    arc.initial_baseline_m = initial_baseline_m;
    arc.wavelengths_m = wavelengths_m;
    arc.offsets_m = offsets_m;
    arc.update_opts = update_opts;
    arc.preprocessing = preprocessing;
    arc.min_ambiguity_epochs = min_ambiguity_epochs;

    let opts = validated_fixed_opts_from_py(
        py,
        float_options.as_ref(),
        fixed_options.as_ref(),
        residual_options.as_ref(),
    );
    let mut static_arc = RtkStaticArcConfig::new(arc.clone(), opts);
    static_arc.arc = arc;
    static_arc.opts = opts;
    Ok(static_arc)
}

fn single_frequency_arc(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    base_obs: &PyRinexObs,
    rover_obs: &PyRinexObs,
    options: &CoreRtkRinexArcOptions,
) -> PyResult<CoreRtkRinexArc> {
    let (base, rover) = (base_obs.inner(), rover_obs.inner());
    with_observables(source, true, |source| {
        core_build_rinex_rtk_arc(source.source, base, rover, options)
    })?
    .map_err(|error| crate::solve_error_detail::rtk_rinex_arc_error(py, error))
}

fn dual_frequency_arc(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    base_obs: &PyRinexObs,
    rover_obs: &PyRinexObs,
    options: &RtkRinexDualArcOptions,
) -> PyResult<CoreRtkRinexDualFrequencyArc> {
    let (base, rover) = (base_obs.inner(), rover_obs.inner());
    with_observables(source, true, |source| {
        core_build_dual_frequency_rinex_rtk_arc(source.source, base, rover, options)
    })?
    .map_err(|error| crate::solve_error_detail::rtk_rinex_arc_error(py, error))
}

/// Build single-frequency RTK arc records from parsed RINEX OBS products.
///
/// `source` is any ephemeris source.
#[pyfunction]
#[pyo3(signature = (source, base_obs, rover_obs, options=None))]
fn build_rinex_rtk_arc(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    base_obs: &PyRinexObs,
    rover_obs: &PyRinexObs,
    options: Option<Py<PyRtkRinexArcOptions>>,
) -> PyResult<PyRinexRtkArc> {
    let options = rinex_arc_options_from_py(py, options);
    single_frequency_arc(py, source, base_obs, rover_obs, &options)
        .map(|inner| PyRinexRtkArc { inner })
}

/// Build dual-frequency RTK arc records from parsed RINEX OBS products.
///
/// `source` is any ephemeris source.
#[pyfunction]
#[pyo3(signature = (source, base_obs, rover_obs, options=None))]
fn build_dual_frequency_rinex_rtk_arc(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    base_obs: &PyRinexObs,
    rover_obs: &PyRinexObs,
    options: Option<Py<PyRtkRinexDualArcOptions>>,
) -> PyResult<PyRinexDualFrequencyRtkArc> {
    let options = rinex_dual_arc_options_from_py(py, options);
    dual_frequency_arc(py, source, base_obs, rover_obs, &options)
        .map(|inner| PyRinexDualFrequencyRtkArc { inner })
}

/// Solve a static single-frequency RTK baseline directly from RINEX OBS.
///
/// A static solve takes `receiver_antenna_corrections` and `float_only_systems`
/// of `update_options`; any other one that is not its default, and a prior sigma
/// that is not its default, raises `ValueError`.
#[pyfunction]
#[pyo3(signature = (
    source,
    base_obs,
    rover_obs,
    base,
    model=None,
    arc_options=None,
    preprocessing=None,
    update_options=None,
    float_options=None,
    fixed_options=None,
    residual_options=None,
    initial_baseline_m=[0.0; 3],
    baseline_prior_sigma_m=30.0,
    ambiguity_prior_sigma_m=30.0,
))]
#[allow(clippy::too_many_arguments)]
fn solve_static_rinex_rtk_baseline(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    base_obs: &PyRinexObs,
    rover_obs: &PyRinexObs,
    base: [f64; 3],
    model: Option<Py<PyRtkMeasurementModel>>,
    arc_options: Option<Py<PyRtkRinexArcOptions>>,
    preprocessing: Option<Py<PyRtkArcPreprocessing>>,
    update_options: Option<Py<PyRtkArcUpdateOptions>>,
    float_options: Option<Py<PyRtkFloatOptions>>,
    fixed_options: Option<Py<PyRtkFixedOptions>>,
    residual_options: Option<Py<PyRtkResidualValidationOptions>>,
    initial_baseline_m: [f64; 3],
    baseline_prior_sigma_m: f64,
    ambiguity_prior_sigma_m: f64,
) -> PyResult<PyRtkStaticArcSolution> {
    let arc_options = rinex_arc_options_from_py(py, arc_options);
    let model = model_from_optional(py, model);
    let arc = single_frequency_arc(py, source, base_obs, rover_obs, &arc_options)?;
    let config = static_arc_config_from_parts(
        py,
        base,
        model,
        arc.wavelengths_m.clone(),
        arc.offsets_m.clone(),
        initial_baseline_m,
        baseline_prior_sigma_m,
        ambiguity_prior_sigma_m,
        update_options,
        preprocessing,
        float_options,
        fixed_options,
        residual_options,
    )?;
    detached(|| core_solve_static_rtk_arc(&arc.epochs, &config))
        .map(|inner| PyRtkStaticArcSolution {
            inner,
            unresolved_carriers: Some(arc.unresolved_carriers.clone()),
        })
        .map_err(|error| crate::solve_error_detail::rtk_static_arc_error(py, error))
}

fn reference_station_mode_label(mode: StaticReferenceStationMode) -> &'static str {
    match mode {
        StaticReferenceStationMode::CodeDgnss => "code_dgnss",
        StaticReferenceStationMode::CarrierFloat => "carrier_float",
        StaticReferenceStationMode::CarrierFixed => "carrier_fixed",
    }
}

fn reference_station_fix_status_label(status: StaticReferenceFixStatus) -> &'static str {
    match status {
        StaticReferenceFixStatus::CodeDgnss => "code_dgnss",
        StaticReferenceFixStatus::CarrierFloat => "carrier_float",
        StaticReferenceFixStatus::CarrierFixed => "carrier_fixed",
    }
}

fn reference_mode_status_label(status: StaticReferenceModeStatus) -> &'static str {
    match status {
        StaticReferenceModeStatus::Solved => "solved",
        StaticReferenceModeStatus::Failed => "failed",
    }
}

fn reference_mode_error_kind(error: &StaticReferenceModeError) -> &'static str {
    match error {
        StaticReferenceModeError::RinexAssembly { .. } => "rinex_assembly",
        StaticReferenceModeError::NoMatchedCodeEpochs => "no_matched_code_epochs",
        StaticReferenceModeError::CodeDgnss { .. } => "code_dgnss",
        StaticReferenceModeError::StaticSolve { .. } => "static_solve",
        StaticReferenceModeError::CarrierArc { .. } => "carrier_arc",
        StaticReferenceModeError::CarrierSolve { .. } => "carrier_solve",
        StaticReferenceModeError::Frame { .. } => "frame",
        StaticReferenceModeError::CorrectedObservation { .. } => "corrected_observation",
        StaticReferenceModeError::InvalidCorrectedSatelliteId { .. } => {
            "invalid_corrected_satellite_id"
        }
        StaticReferenceModeError::Ut1OutsideCoverage(_) => "ut1_outside_coverage",
    }
}

/// Failure detail for one attempted static reference-station mode.
#[pyclass(module = "sidereon._sidereon", name = "StaticReferenceModeError")]
#[derive(Clone)]
pub struct PyStaticReferenceModeError {
    inner: StaticReferenceModeError,
}

#[pymethods]
impl PyStaticReferenceModeError {
    /// Stable variant label.
    #[getter]
    fn kind(&self) -> &'static str {
        reference_mode_error_kind(&self.inner)
    }

    /// Human-readable failure text.
    #[getter]
    fn message(&self) -> String {
        self.inner.to_string()
    }

    /// RINEX side when `kind == "rinex_assembly"`.
    #[getter]
    fn side(&self) -> Option<&'static str> {
        match &self.inner {
            StaticReferenceModeError::RinexAssembly { side, .. } => Some(*side),
            _ => None,
        }
    }

    /// Conversion field when `kind == "frame"`.
    #[getter]
    fn field(&self) -> Option<&'static str> {
        match &self.inner {
            StaticReferenceModeError::Frame { field, .. } => Some(*field),
            _ => None,
        }
    }

    /// Source failure text when the core variant carries one.
    #[getter]
    fn reason(&self) -> Option<String> {
        match &self.inner {
            StaticReferenceModeError::RinexAssembly { reason, .. }
            | StaticReferenceModeError::CodeDgnss { reason }
            | StaticReferenceModeError::StaticSolve { reason }
            | StaticReferenceModeError::CarrierArc { reason }
            | StaticReferenceModeError::CarrierSolve { reason }
            | StaticReferenceModeError::Frame { reason, .. }
            | StaticReferenceModeError::CorrectedObservation { reason } => Some(reason.clone()),
            StaticReferenceModeError::NoMatchedCodeEpochs
            | StaticReferenceModeError::InvalidCorrectedSatelliteId { .. }
            | StaticReferenceModeError::Ut1OutsideCoverage(_) => None,
        }
    }

    /// The UT1 departure, `before_coverage` or `after_coverage`, when
    /// `kind == "ut1_outside_coverage"`.
    #[getter]
    fn ut1_reason(&self) -> Option<&'static str> {
        match &self.inner {
            StaticReferenceModeError::Ut1OutsideCoverage(reason) => {
                Some(crate::degrade_reason_label(*reason))
            }
            _ => None,
        }
    }

    /// Invalid satellite id when `kind == "invalid_corrected_satellite_id"`.
    #[getter]
    fn satellite_id(&self) -> Option<String> {
        match &self.inner {
            StaticReferenceModeError::InvalidCorrectedSatelliteId { satellite_id } => {
                Some(satellite_id.clone())
            }
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticReferenceModeError(kind={}, message={:?})",
            reference_mode_error_kind(&self.inner),
            self.inner.to_string()
        )
    }
}

/// Position covariance for a static reference-station coordinate.
#[pyclass(
    module = "sidereon._sidereon",
    name = "StaticReferenceStationCovariance"
)]
#[derive(Clone)]
pub struct PyStaticReferenceStationCovariance {
    inner: StaticReferenceStationCovariance,
}

#[pymethods]
impl PyStaticReferenceStationCovariance {
    /// ECEF covariance matrix, metres squared.
    #[getter]
    fn position_ecef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.position_ecef_m2)
    }

    /// Local ENU covariance matrix, metres squared.
    #[getter]
    fn position_enu<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.position_enu_m2)
    }

    fn __repr__(&self) -> String {
        "StaticReferenceStationCovariance()".to_string()
    }
}

/// Per-epoch diagnostic row from the selected static station mode.
#[pyclass(module = "sidereon._sidereon", name = "StaticReferenceEpochDiagnostic")]
#[derive(Clone)]
pub struct PyStaticReferenceEpochDiagnostic {
    inner: StaticReferenceEpochDiagnostic,
}

#[pymethods]
impl PyStaticReferenceEpochDiagnostic {
    #[getter]
    fn mode(&self) -> &'static str {
        reference_station_mode_label(self.inner.mode)
    }

    #[getter]
    fn epoch_index(&self) -> usize {
        self.inner.epoch_index
    }

    #[getter]
    fn used_satellites(&self) -> Vec<String> {
        self.inner.used_satellites.clone()
    }

    #[getter]
    fn rejected_satellite_count(&self) -> usize {
        self.inner.rejected_satellite_count
    }

    #[getter]
    fn code_residual_rms_m(&self) -> Option<f64> {
        self.inner.code_residual_rms_m
    }

    #[getter]
    fn phase_residual_rms_m(&self) -> Option<f64> {
        self.inner.phase_residual_rms_m
    }

    #[getter]
    fn residual_rms_m(&self) -> Option<f64> {
        self.inner.residual_rms_m
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticReferenceEpochDiagnostic(mode={}, epoch_index={}, used={})",
            reference_station_mode_label(self.inner.mode),
            self.inner.epoch_index,
            self.inner.used_satellites.len()
        )
    }
}

/// Per-mode attempt report for the static reference-station wrapper.
#[pyclass(module = "sidereon._sidereon", name = "StaticReferenceModeReport")]
#[derive(Clone)]
pub struct PyStaticReferenceModeReport {
    inner: StaticReferenceModeReport,
}

#[pymethods]
impl PyStaticReferenceModeReport {
    #[getter]
    fn mode(&self) -> &'static str {
        reference_station_mode_label(self.inner.mode)
    }

    #[getter]
    fn status(&self) -> &'static str {
        reference_mode_status_label(self.inner.status)
    }

    #[getter]
    fn used_epochs(&self) -> usize {
        self.inner.used_epochs
    }

    #[getter]
    fn skipped_epochs(&self) -> usize {
        self.inner.skipped_epochs
    }

    #[getter]
    fn used_measurements(&self) -> usize {
        self.inner.used_measurements
    }

    #[getter]
    fn error(&self) -> Option<PyStaticReferenceModeError> {
        self.inner
            .error
            .clone()
            .map(|inner| PyStaticReferenceModeError { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticReferenceModeReport(mode={}, status={})",
            reference_station_mode_label(self.inner.mode),
            reference_mode_status_label(self.inner.status)
        )
    }
}

/// Code-DGNSS detail from a static reference-station solve.
#[pyclass(module = "sidereon._sidereon", name = "StaticReferenceCodeSolution")]
#[derive(Clone)]
pub struct PyStaticReferenceCodeSolution {
    inner: StaticReferenceCodeSolution,
}

#[pymethods]
impl PyStaticReferenceCodeSolution {
    /// The UT1 departure a permissive UT1 policy accepted, `before_coverage` or `after_coverage`; `None` when every UT1 read was inside the table.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.inner.ut1_degraded.map(crate::degrade_reason_label)
    }

    /// ECEF coordinate as a numpy array `[x, y, z]` metres.
    #[getter]
    fn position<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let p = self.inner.position;
        np_array(py, &[p.x_m, p.y_m, p.z_m])
    }

    #[getter]
    fn position_m(&self) -> [f64; 3] {
        self.inner.position.as_array()
    }

    #[getter]
    fn covariance(&self) -> PyStaticReferenceStationCovariance {
        PyStaticReferenceStationCovariance {
            inner: self.inner.covariance,
        }
    }

    /// Rover-minus-reference baseline vector as a numpy array, metres.
    #[getter]
    fn baseline_vector<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.baseline_vector_m)
    }

    #[getter]
    fn baseline_vector_m(&self) -> [f64; 3] {
        self.inner.baseline_vector_m
    }

    #[getter]
    fn baseline_m(&self) -> f64 {
        self.inner.baseline_m
    }

    #[getter]
    fn diagnostics(&self) -> Vec<PyStaticReferenceEpochDiagnostic> {
        self.inner
            .diagnostics
            .iter()
            .cloned()
            .map(|inner| PyStaticReferenceEpochDiagnostic { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticReferenceCodeSolution(baseline_m={:.3}, epochs={})",
            self.inner.baseline_m,
            self.inner.diagnostics.len()
        )
    }
}

/// Carrier RTK detail from a static reference-station solve.
#[pyclass(module = "sidereon._sidereon", name = "StaticReferenceCarrierSolution")]
#[derive(Clone)]
pub struct PyStaticReferenceCarrierSolution {
    inner: StaticReferenceCarrierSolution,
}

#[pymethods]
impl PyStaticReferenceCarrierSolution {
    /// The UT1 departure a permissive UT1 policy accepted, `before_coverage` or `after_coverage`; `None` when every UT1 read was inside the table.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.inner.ut1_degraded.map(crate::degrade_reason_label)
    }

    /// ECEF coordinate as a numpy array `[x, y, z]` metres.
    #[getter]
    fn position<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let p = self.inner.position;
        np_array(py, &[p.x_m, p.y_m, p.z_m])
    }

    #[getter]
    fn position_m(&self) -> [f64; 3] {
        self.inner.position.as_array()
    }

    #[getter]
    fn covariance(&self) -> PyStaticReferenceStationCovariance {
        PyStaticReferenceStationCovariance {
            inner: self.inner.covariance,
        }
    }

    /// Selected rover-minus-reference baseline vector as a numpy array, metres.
    #[getter]
    fn baseline_vector<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.baseline_vector_m)
    }

    #[getter]
    fn baseline_vector_m(&self) -> [f64; 3] {
        self.inner.baseline_vector_m
    }

    #[getter]
    fn baseline_m(&self) -> f64 {
        self.inner.baseline_m
    }

    #[getter]
    fn integer_status(&self) -> PyIntegerStatus {
        self.inner.integer_status.into()
    }

    #[getter]
    fn integer_ratio(&self) -> Option<f64> {
        self.inner.integer_ratio
    }

    #[getter]
    fn rtk_solution(&self) -> PyRtkStaticArcSolution {
        PyRtkStaticArcSolution::from_arc_records(self.inner.rtk_solution.clone())
    }

    #[getter]
    fn diagnostics(&self) -> Vec<PyStaticReferenceEpochDiagnostic> {
        self.inner
            .diagnostics
            .iter()
            .cloned()
            .map(|inner| PyStaticReferenceEpochDiagnostic { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticReferenceCarrierSolution(baseline_m={:.4}, integer_status={})",
            self.inner.baseline_m,
            self.integer_status().__repr__()
        )
    }
}

/// Static reference-station coordinate with covariance and mode diagnostics.
#[pyclass(module = "sidereon._sidereon", name = "StaticReferenceStationSolution")]
pub struct PyStaticReferenceStationSolution {
    inner: StaticReferenceStationSolution,
}

#[pymethods]
impl PyStaticReferenceStationSolution {
    /// The selected mode's UT1 departure a permissive UT1 policy accepted, `before_coverage` or `after_coverage`; `None` when there was none.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.inner.ut1_degraded.map(crate::degrade_reason_label)
    }

    #[getter]
    fn mode(&self) -> &'static str {
        reference_station_mode_label(self.inner.mode)
    }

    #[getter]
    fn fix_status(&self) -> &'static str {
        reference_station_fix_status_label(self.inner.fix_status)
    }

    /// ECEF coordinate as a numpy array `[x, y, z]` metres.
    #[getter]
    fn position<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let p = self.inner.position;
        np_array(py, &[p.x_m, p.y_m, p.z_m])
    }

    #[getter]
    fn position_m(&self) -> [f64; 3] {
        self.inner.position.as_array()
    }

    #[getter]
    fn covariance(&self) -> PyStaticReferenceStationCovariance {
        PyStaticReferenceStationCovariance {
            inner: self.inner.covariance,
        }
    }

    /// Selected rover-minus-reference baseline vector as a numpy array, metres.
    #[getter]
    fn baseline_vector<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.baseline_vector_m)
    }

    #[getter]
    fn baseline_vector_m(&self) -> [f64; 3] {
        self.inner.baseline_vector_m
    }

    #[getter]
    fn baseline_m(&self) -> f64 {
        self.inner.baseline_m
    }

    #[getter]
    fn code_solution(&self) -> Option<PyStaticReferenceCodeSolution> {
        self.inner
            .code_solution
            .clone()
            .map(|inner| PyStaticReferenceCodeSolution { inner })
    }

    #[getter]
    fn carrier_solution(&self) -> Option<PyStaticReferenceCarrierSolution> {
        self.inner
            .carrier_solution
            .clone()
            .map(|inner| PyStaticReferenceCarrierSolution { inner })
    }

    #[getter]
    fn mode_reports(&self) -> Vec<PyStaticReferenceModeReport> {
        self.inner
            .mode_reports
            .iter()
            .cloned()
            .map(|inner| PyStaticReferenceModeReport { inner })
            .collect()
    }

    #[getter]
    fn diagnostics(&self) -> Vec<PyStaticReferenceEpochDiagnostic> {
        self.inner
            .diagnostics
            .iter()
            .cloned()
            .map(|inner| PyStaticReferenceEpochDiagnostic { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticReferenceStationSolution(mode={}, baseline_m={:.4}, epochs={})",
            reference_station_mode_label(self.inner.mode),
            self.inner.baseline_m,
            self.inner.diagnostics.len()
        )
    }
}

/// The solve of a station over any source.
struct ReferenceStationSolve<'a> {
    reference_obs: &'a sidereon_core::rinex::observations::RinexObs,
    rover_obs: &'a sidereon_core::rinex::observations::RinexObs,
    reference_position_m: [f64; 3],
    options: &'a StaticReferenceStationRinexOptions,
}

impl AssemblyCall for ReferenceStationSolve<'_> {
    type Output = Result<StaticReferenceStationSolution, StaticReferenceStationError>;

    fn run<S: AnySource + RinexSppAssemblySource>(self, source: &S) -> Self::Output {
        core_solve_static_reference_station_rinex(
            source,
            self.reference_obs,
            self.rover_obs,
            self.reference_position_m,
            self.options,
        )
    }
}

/// Solve one static reference-station coordinate from paired RINEX observations.
///
/// `source` is any ephemeris source.
///
/// A static solve takes `receiver_antenna_corrections` and `float_only_systems`
/// of `update_options`; any other one that is not its default, and a prior sigma
/// that is not its default, raises `ValueError`.
/// Without `enable_carrier_rtk` so does every option of the carrier solve that is
/// not its default.
///
/// `validation`, a `SolutionValidationOptions`, sets the limits the solution of the
/// code solve has to meet, and `coarse_search_seeds` starts it from that many points
/// near the surface too. Without `enable_code_dgnss` they raise `ValueError`.
#[pyfunction]
#[pyo3(signature = (
    source,
    reference_obs,
    rover_obs,
    reference_position_m,
    *,
    model=None,
    arc_options=None,
    preprocessing=None,
    update_options=None,
    float_options=None,
    fixed_options=None,
    residual_options=None,
    initial_baseline_m=[0.0; 3],
    baseline_prior_sigma_m=30.0,
    ambiguity_prior_sigma_m=30.0,
    enable_code_dgnss=true,
    enable_carrier_rtk=true,
    with_geodetic=sidereon_core::static_positioning::StaticSolveOptions::default().with_geodetic,
    coarse_search_seeds=None,
    validation=None,
), text_signature = "(source, reference_obs, rover_obs, reference_position_m, *, model=None, arc_options=None, preprocessing=None, update_options=None, float_options=None, fixed_options=None, residual_options=None, initial_baseline_m=..., baseline_prior_sigma_m=30.0, ambiguity_prior_sigma_m=30.0, enable_code_dgnss=True, enable_carrier_rtk=True, with_geodetic=True, coarse_search_seeds=None, validation=None)")]
#[allow(clippy::too_many_arguments)]
fn solve_static_reference_station_rinex(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    reference_obs: &PyRinexObs,
    rover_obs: &PyRinexObs,
    reference_position_m: [f64; 3],
    model: Option<Py<PyRtkMeasurementModel>>,
    arc_options: Option<Py<PyRtkRinexArcOptions>>,
    preprocessing: Option<Py<PyRtkArcPreprocessing>>,
    update_options: Option<Py<PyRtkArcUpdateOptions>>,
    float_options: Option<Py<PyRtkFloatOptions>>,
    fixed_options: Option<Py<PyRtkFixedOptions>>,
    residual_options: Option<Py<PyRtkResidualValidationOptions>>,
    initial_baseline_m: [f64; 3],
    baseline_prior_sigma_m: f64,
    ambiguity_prior_sigma_m: f64,
    enable_code_dgnss: bool,
    enable_carrier_rtk: bool,
    with_geodetic: bool,
    coarse_search_seeds: Option<usize>,
    validation: Option<&crate::qc::PySolutionValidationOptions>,
) -> PyResult<PyStaticReferenceStationSolution> {
    let code_policy = crate::spp::solve_policy(coarse_search_seeds, validation)?;
    if !enable_code_dgnss && code_policy != sidereon_core::positioning::SolvePolicy::default() {
        let name = if coarse_search_seeds.is_some() {
            "coarse_search_seeds"
        } else {
            "validation"
        };
        return Err(PyValueError::new_err(format!(
            "{name} applies only with enable_code_dgnss=True"
        )));
    }
    let model = model_from_optional(py, model);
    let arc_options = rinex_arc_options_from_py(py, arc_options);
    if !enable_carrier_rtk {
        let default = validated_fixed_opts_from_py(py, None, None, None);
        let opts = validated_fixed_opts_from_py(
            py,
            float_options.as_ref(),
            fixed_options.as_ref(),
            residual_options.as_ref(),
        );
        let stated = [
            ("model", model != model_from_optional(py, None)),
            (
                "arc_options",
                arc_options != rinex_arc_options_from_py(py, None),
            ),
            (
                "preprocessing",
                preprocessing_from_optional(
                    py,
                    preprocessing.as_ref().map(|value| value.clone_ref(py)),
                ) != preprocessing_from_optional(py, None),
            ),
            (
                "update_options",
                arc_update_options_from_optional(
                    py,
                    update_options.as_ref().map(|value| value.clone_ref(py)),
                ) != arc_update_options_from_optional(py, None),
            ),
            ("float_options", opts.float != default.float),
            ("fixed_options", opts.fixed != default.fixed),
            ("residual_options", opts.residual != default.residual),
            ("initial_baseline_m", initial_baseline_m != [0.0; 3]),
            (
                "baseline_prior_sigma_m",
                baseline_prior_sigma_m != PRIOR_SIGMA_M,
            ),
            (
                "ambiguity_prior_sigma_m",
                ambiguity_prior_sigma_m != PRIOR_SIGMA_M,
            ),
        ];
        if let Some((name, _)) = stated.iter().find(|(_, stated)| *stated) {
            return Err(PyValueError::new_err(format!(
                "{name} applies only with enable_carrier_rtk=True"
            )));
        }
    }
    let code_options = if enable_code_dgnss {
        Some(
            RinexSppOptions::default_for(rover_obs.inner())
                .map_err(|error| PyValueError::new_err(error.to_string()))?,
        )
    } else {
        None
    };
    let carrier_options = if enable_carrier_rtk {
        let static_config = static_arc_config_from_parts(
            py,
            reference_position_m,
            model,
            BTreeMap::new(),
            BTreeMap::new(),
            initial_baseline_m,
            baseline_prior_sigma_m,
            ambiguity_prior_sigma_m,
            update_options,
            preprocessing,
            float_options,
            fixed_options,
            residual_options,
        )?;
        let mut carrier =
            StaticReferenceCarrierRinexOptions::new(arc_options.clone(), static_config.clone());
        carrier.arc_options = arc_options;
        carrier.static_config = static_config;
        Some(carrier)
    } else {
        None
    };
    let mut options = StaticReferenceStationRinexOptions::new(
        code_options.clone(),
        carrier_options.clone(),
        with_geodetic,
    )
    .with_code_policy(code_policy);
    options.code_options = code_options;
    options.carrier_options = carrier_options;
    options.with_geodetic = with_geodetic;
    let solve = ReferenceStationSolve {
        reference_obs: reference_obs.inner(),
        rover_obs: rover_obs.inner(),
        reference_position_m,
        options: &options,
    };
    let inner = with_source(source, |source| {
        source.assemble(None, PyNequickGArithmetic::default(), solve)
    })?
    .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(PyStaticReferenceStationSolution { inner })
}

/// Static dual-frequency wide-lane fixed RTK solution built from RINEX.
#[pyclass(module = "sidereon._sidereon", name = "RinexWideLaneFixedRtkSolution")]
pub struct PyRinexWideLaneFixedRtkSolution {
    inner: RtkWideLaneFixedStaticArcSolution,
    unresolved_carriers: Vec<CoreRtkRinexUnresolvedCarrier>,
}

#[pymethods]
impl PyRinexWideLaneFixedRtkSolution {
    /// Measurements the dual-frequency RINEX arc builder left out of an epoch
    /// because a selected phase observable has no carrier frequency.
    #[getter]
    fn unresolved_carriers(&self) -> Vec<PyRtkRinexUnresolvedCarrier> {
        unresolved_carriers(&self.unresolved_carriers)
    }

    #[getter]
    fn wide_lane(&self) -> PyRtkWideLaneArcSolution {
        PyRtkWideLaneArcSolution {
            inner: self.inner.wide_lane.clone(),
        }
    }

    #[getter]
    fn ionosphere_free(&self) -> PyRtkIonosphereFreeArcSolution {
        PyRtkIonosphereFreeArcSolution {
            inner: self.inner.ionosphere_free.clone(),
        }
    }

    #[getter]
    fn solution(&self) -> PyRtkStaticArcSolution {
        PyRtkStaticArcSolution {
            inner: self.inner.solution.clone(),
            unresolved_carriers: Some(self.unresolved_carriers.clone()),
        }
    }

    /// Integer-fixed baseline as a numpy array `[dx, dy, dz]` metres.
    #[getter]
    fn fixed_baseline<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(
            py,
            &self.inner.solution.fixed_solution.fixed_solution.baseline_m,
        )
    }

    #[getter]
    fn fixed_baseline_m(&self) -> [f64; 3] {
        self.inner.solution.fixed_solution.fixed_solution.baseline_m
    }

    /// Underlying float baseline as a numpy array `[dx, dy, dz]` metres.
    #[getter]
    fn float_baseline<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.solution.float_solution.baseline_m)
    }

    #[getter]
    fn float_baseline_m(&self) -> [f64; 3] {
        self.inner.solution.float_solution.baseline_m
    }

    #[getter]
    fn integer_status(&self) -> PyIntegerStatus {
        self.inner
            .solution
            .fixed_solution
            .fixed_solution
            .search
            .integer_status
            .into()
    }

    #[getter]
    fn integer_ratio(&self) -> Option<f64> {
        self.inner
            .solution
            .fixed_solution
            .fixed_solution
            .search
            .integer_ratio
    }

    #[getter]
    fn float_ambiguity_covariance<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        flat_square_to_array(
            py,
            &self.inner.solution.float_solution.ambiguity_covariance_m,
        )
    }

    #[getter]
    fn wide_lane_fixed(&self) -> bool {
        self.inner.metadata.wide_lane_fixed
    }

    #[getter]
    fn wide_lane_ambiguities_cycles(&self) -> BTreeMap<String, i64> {
        self.inner.metadata.wide_lane_ambiguities_cycles.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "RinexWideLaneFixedRtkSolution(fixed_baseline=[{:.4}, {:.4}, {:.4}], integer_status={:?})",
            self.inner.solution.fixed_solution.fixed_solution.baseline_m[0],
            self.inner.solution.fixed_solution.fixed_solution.baseline_m[1],
            self.inner.solution.fixed_solution.fixed_solution.baseline_m[2],
            self.inner.solution.fixed_solution.fixed_solution.search.integer_status
        )
    }
}

/// Solve a static dual-frequency wide-lane fixed RTK baseline from RINEX OBS.
///
/// A cycle slip or a gap starts a new ambiguity, and the wide lane of a part is
/// fixed from at least 10 epochs; shorter parts are left out.
///
/// A static solve takes `receiver_antenna_corrections` and `float_only_systems`
/// of `update_options`; any other one that is not its default, and a prior sigma
/// that is not its default, raises `ValueError`.
#[pyfunction]
#[pyo3(signature = (
    source,
    base_obs,
    rover_obs,
    base,
    model=None,
    arc_options=None,
    update_options=None,
    float_options=None,
    fixed_options=None,
    residual_options=None,
    initial_baseline_m=[0.0; 3],
    baseline_prior_sigma_m=30.0,
    ambiguity_prior_sigma_m=30.0,
    apply_troposphere=sidereon_core::rtk_filter::defaults::APPLY_TROPOSPHERE,
), text_signature = "(source, base_obs, rover_obs, base, model=None, arc_options=None, update_options=None, float_options=None, fixed_options=None, residual_options=None, initial_baseline_m=..., baseline_prior_sigma_m=30.0, ambiguity_prior_sigma_m=30.0, apply_troposphere=True)")]
#[allow(clippy::too_many_arguments)]
fn solve_wide_lane_fixed_rinex_rtk_baseline(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    base_obs: &PyRinexObs,
    rover_obs: &PyRinexObs,
    base: [f64; 3],
    model: Option<Py<PyRtkMeasurementModel>>,
    arc_options: Option<Py<PyRtkRinexDualArcOptions>>,
    update_options: Option<Py<PyRtkArcUpdateOptions>>,
    float_options: Option<Py<PyRtkFloatOptions>>,
    fixed_options: Option<Py<PyRtkFixedOptions>>,
    residual_options: Option<Py<PyRtkResidualValidationOptions>>,
    initial_baseline_m: [f64; 3],
    baseline_prior_sigma_m: f64,
    ambiguity_prior_sigma_m: f64,
    apply_troposphere: bool,
) -> PyResult<PyRinexWideLaneFixedRtkSolution> {
    let arc_options = rinex_dual_arc_options_from_py(py, arc_options);
    let model = model_from_optional(py, model);
    let arc = dual_frequency_arc(py, source, base_obs, rover_obs, &arc_options)?;
    let static_config = static_arc_config_from_parts(
        py,
        base,
        model,
        BTreeMap::new(),
        BTreeMap::new(),
        initial_baseline_m,
        baseline_prior_sigma_m,
        ambiguity_prior_sigma_m,
        update_options,
        None,
        float_options,
        fixed_options,
        residual_options,
    )?;
    let wl_options = WideLaneOptions::default();
    let cs_config = RtkDualCycleSlipConfig::default();

    let mut wide_lane = RtkWideLaneArcConfig::new(
        base,
        BaselineReferenceSelection::Auto,
        wl_options,
        Some(cs_config),
    );
    wide_lane.base_m = base;
    wide_lane.reference = BaselineReferenceSelection::Auto;
    wide_lane.options = wl_options;
    wide_lane.cycle_slip = Some(cs_config);

    let mut ionosphere_free = RtkIonosphereFreeArcConfig::new(
        base,
        initial_baseline_m,
        BaselineReferenceSelection::Auto,
        apply_troposphere,
    );
    ionosphere_free.base_m = base;
    ionosphere_free.initial_baseline_m = initial_baseline_m;
    ionosphere_free.reference = BaselineReferenceSelection::Auto;
    ionosphere_free.apply_troposphere = apply_troposphere;

    let solve = RtkWideLaneFixedArcSolveConfig::Static(static_config);
    let mut config =
        RtkWideLaneFixedArcConfig::new(wide_lane.clone(), ionosphere_free.clone(), solve.clone());
    config.wide_lane = wide_lane;
    config.ionosphere_free = ionosphere_free;
    config.solve = solve;
    let inner = detached(|| core_solve_wide_lane_fixed_rtk_arc(&arc.epochs, &config))
        .map_err(|error| crate::solve_error_detail::rtk_wide_lane_fixed_arc_error(py, error))?;
    match inner {
        RtkWideLaneFixedArcSolution::Static(inner) => Ok(PyRinexWideLaneFixedRtkSolution {
            inner,
            unresolved_carriers: arc.unresolved_carriers.clone(),
        }),
        RtkWideLaneFixedArcSolution::Sequential(_) => Err(PyTypeError::new_err(
            "wide-lane RINEX convenience expected a static solution",
        )),
    }
}

/// One dual-frequency observation at a receiver.
#[pyclass(module = "sidereon._sidereon", name = "RtkDualFrequencyObservation")]
#[derive(Clone)]
pub struct PyRtkDualFrequencyObservation {
    pub(crate) inner: RtkDualFrequencyObservation,
}

#[pymethods]
impl PyRtkDualFrequencyObservation {
    /// Create one dual-frequency code+carrier observation.
    #[new]
    #[pyo3(signature = (
        ambiguity_id,
        p1_m,
        p2_m,
        phi1_cycles,
        phi2_cycles,
        f1_hz,
        f2_hz,
        lli1=None,
        lli2=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        ambiguity_id: String,
        p1_m: f64,
        p2_m: f64,
        phi1_cycles: f64,
        phi2_cycles: f64,
        f1_hz: f64,
        f2_hz: f64,
        lli1: Option<i64>,
        lli2: Option<i64>,
    ) -> Self {
        Self {
            inner: RtkDualFrequencyObservation {
                ambiguity_id,
                p1_m,
                p2_m,
                phi1_cycles,
                phi2_cycles,
                f1_hz,
                f2_hz,
                lli1,
                lli2,
            },
        }
    }

    #[getter]
    fn ambiguity_id(&self) -> &str {
        &self.inner.ambiguity_id
    }

    #[getter]
    fn p1_m(&self) -> f64 {
        self.inner.p1_m
    }

    #[getter]
    fn p2_m(&self) -> f64 {
        self.inner.p2_m
    }

    #[getter]
    fn phi1_cycles(&self) -> f64 {
        self.inner.phi1_cycles
    }

    #[getter]
    fn phi2_cycles(&self) -> f64 {
        self.inner.phi2_cycles
    }

    #[getter]
    fn f1_hz(&self) -> f64 {
        self.inner.f1_hz
    }

    #[getter]
    fn f2_hz(&self) -> f64 {
        self.inner.f2_hz
    }

    #[getter]
    fn lli1(&self) -> Option<i64> {
        self.inner.lli1
    }

    #[getter]
    fn lli2(&self) -> Option<i64> {
        self.inner.lli2
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkDualFrequencyObservation(ambiguity_id={:?})",
            self.inner.ambiguity_id
        )
    }
}

/// One satellite's paired base and rover dual-frequency observations.
#[pyclass(
    module = "sidereon._sidereon",
    name = "RtkDualFrequencySatelliteObservation"
)]
#[derive(Clone)]
pub struct PyRtkDualFrequencySatelliteObservation {
    inner: RtkDualFrequencySatelliteObservation,
}

#[pymethods]
impl PyRtkDualFrequencySatelliteObservation {
    /// Create one satellite row for a dual-frequency RTK arc epoch.
    #[new]
    #[pyo3(signature = (satellite_id, base, rover))]
    fn new(
        satellite_id: String,
        base: &PyRtkDualFrequencyObservation,
        rover: &PyRtkDualFrequencyObservation,
    ) -> Self {
        Self {
            inner: RtkDualFrequencySatelliteObservation {
                satellite_id,
                base: base.inner.clone(),
                rover: rover.inner.clone(),
            },
        }
    }

    #[getter]
    fn satellite_id(&self) -> &str {
        &self.inner.satellite_id
    }

    #[getter]
    fn base(&self) -> PyRtkDualFrequencyObservation {
        PyRtkDualFrequencyObservation {
            inner: self.inner.base.clone(),
        }
    }

    #[getter]
    fn rover(&self) -> PyRtkDualFrequencyObservation {
        PyRtkDualFrequencyObservation {
            inner: self.inner.rover.clone(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkDualFrequencySatelliteObservation(satellite_id={:?})",
            self.inner.satellite_id
        )
    }
}

/// One dual-frequency RTK arc epoch.
#[pyclass(module = "sidereon._sidereon", name = "RtkDualFrequencyArcEpoch")]
#[derive(Clone)]
pub struct PyRtkDualFrequencyArcEpoch {
    inner: RtkDualFrequencyArcEpoch,
}

#[pymethods]
impl PyRtkDualFrequencyArcEpoch {
    /// Create one dual-frequency RTK arc epoch.
    ///
    /// `base_satellite_positions_m` and `rover_satellite_positions_m` default to
    /// `satellite_positions_m`; an empty one raises `ValueError`.
    #[new]
    #[pyo3(signature = (
        jd_whole,
        jd_fraction,
        observations,
        satellite_positions_m,
        epoch_sort_key=None,
        gap_time_s=None,
        base_satellite_positions_m=None,
        rover_satellite_positions_m=None,
        velocity_mps=None,
        prediction_time_s=None,
        gap_epoch=None,
        prediction_epoch=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        jd_whole: f64,
        jd_fraction: f64,
        observations: Vec<Py<PyRtkDualFrequencySatelliteObservation>>,
        satellite_positions_m: BTreeMap<String, [f64; 3]>,
        epoch_sort_key: Option<String>,
        gap_time_s: Option<f64>,
        base_satellite_positions_m: Option<BTreeMap<String, [f64; 3]>>,
        rover_satellite_positions_m: Option<BTreeMap<String, [f64; 3]>>,
        velocity_mps: Option<[f64; 3]>,
        prediction_time_s: Option<f64>,
        gap_epoch: Option<&PyExactEpoch>,
        prediction_epoch: Option<&PyExactEpoch>,
    ) -> PyResult<Self> {
        let base_satellite_positions_m =
            receiver_positions("base_satellite_positions_m", base_satellite_positions_m)?;
        let rover_satellite_positions_m =
            receiver_positions("rover_satellite_positions_m", rover_satellite_positions_m)?;
        let observations = observations
            .iter()
            .map(|observation| observation.borrow(py).inner.clone())
            .collect();
        Ok(Self {
            inner: RtkDualFrequencyArcEpoch {
                jd_whole,
                jd_fraction,
                epoch_sort_key,
                gap_time_s,
                gap_epoch: gap_epoch.map(|epoch| epoch.inner),
                observations,
                satellite_positions_m,
                base_satellite_positions_m,
                rover_satellite_positions_m,
                velocity_mps,
                prediction_time_s,
                prediction_epoch: prediction_epoch.map(|epoch| epoch.inner),
            },
        })
    }

    #[getter]
    fn jd_whole(&self) -> f64 {
        self.inner.jd_whole
    }

    #[getter]
    fn jd_fraction(&self) -> f64 {
        self.inner.jd_fraction
    }

    #[getter]
    fn epoch_sort_key(&self) -> Option<String> {
        self.inner.epoch_sort_key.clone()
    }

    #[getter]
    fn gap_time_s(&self) -> Option<f64> {
        self.inner.gap_time_s
    }

    #[getter]
    fn gap_epoch(&self) -> Option<PyExactEpoch> {
        self.inner.gap_epoch.map(|inner| PyExactEpoch { inner })
    }

    #[getter]
    fn observation_count(&self) -> usize {
        self.inner.observations.len()
    }

    #[getter]
    fn velocity_mps(&self) -> Option<[f64; 3]> {
        self.inner.velocity_mps
    }

    #[getter]
    fn prediction_time_s(&self) -> Option<f64> {
        self.inner.prediction_time_s
    }

    #[getter]
    fn prediction_epoch(&self) -> Option<PyExactEpoch> {
        self.inner
            .prediction_epoch
            .map(|inner| PyExactEpoch { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkDualFrequencyArcEpoch(observations={})",
            self.inner.observations.len()
        )
    }
}

/// Wide-lane integer estimation controls.
#[pyclass(module = "sidereon._sidereon", name = "RtkWideLaneOptions")]
#[derive(Clone, Copy)]
pub struct PyRtkWideLaneOptions {
    inner: WideLaneOptions,
}

#[pymethods]
impl PyRtkWideLaneOptions {
    /// Create wide-lane integer estimation controls.
    #[new]
    ///
    /// The defaults are those for arcs split at cycle slips: at least 10 epochs, a
    /// tolerance of half a cycle, and shorter parts left out. With
    /// `skip_short_fragments=False` a shorter part raises.
    #[pyo3(signature = (
        min_epochs=WideLaneOptions::default().min_epochs,
        tolerance_cycles=WideLaneOptions::default().tolerance_cycles,
        skip_short_fragments=WideLaneOptions::default().skip_short_fragments,
    ), text_signature = "(min_epochs=10, tolerance_cycles=0.5, skip_short_fragments=True)")]
    fn new(min_epochs: usize, tolerance_cycles: f64, skip_short_fragments: bool) -> Self {
        let mut inner = WideLaneOptions::new(min_epochs, tolerance_cycles);
        inner.min_epochs = min_epochs;
        inner.tolerance_cycles = tolerance_cycles;
        inner.skip_short_fragments = skip_short_fragments;
        Self { inner }
    }

    #[getter]
    fn min_epochs(&self) -> usize {
        self.inner.min_epochs
    }

    #[getter]
    fn tolerance_cycles(&self) -> f64 {
        self.inner.tolerance_cycles
    }

    #[getter]
    fn skip_short_fragments(&self) -> bool {
        self.inner.skip_short_fragments
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkWideLaneOptions(min_epochs={}, tolerance_cycles={:.3}, \
             skip_short_fragments={})",
            self.inner.min_epochs, self.inner.tolerance_cycles, self.inner.skip_short_fragments
        )
    }
}

/// Optional dual-frequency cycle-slip preprocessing controls.
#[pyclass(module = "sidereon._sidereon", name = "RtkDualCycleSlipConfig")]
#[derive(Clone, Copy)]
pub struct PyRtkDualCycleSlipConfig {
    pub(crate) inner: RtkDualCycleSlipConfig,
}

#[pymethods]
impl PyRtkDualCycleSlipConfig {
    /// Create dual-frequency cycle-slip preprocessing controls.
    #[new]
    #[pyo3(signature = (
        policy=cycle_slip_policy_label(CycleSlipPolicy::default()),
        gf_threshold_m=sidereon_core::carrier_phase::CycleSlipOptions::default().gf_threshold_m,
        mw_threshold_cycles=sidereon_core::carrier_phase::CycleSlipOptions::default().mw_threshold_cycles,
        min_arc_gap_s=sidereon_core::carrier_phase::CycleSlipOptions::default().min_arc_gap_s,
    ), text_signature = "(policy='split_arc', gf_threshold_m=0.05, mw_threshold_cycles=4.0, min_arc_gap_s=300.0)")]
    fn new(
        policy: &str,
        gf_threshold_m: f64,
        mw_threshold_cycles: f64,
        min_arc_gap_s: f64,
    ) -> PyResult<Self> {
        let policy = extract_cycle_slip_policy(policy)?;
        let mut options = CycleSlipOptions::default();
        options.gf_threshold_m = gf_threshold_m;
        options.mw_threshold_cycles = mw_threshold_cycles;
        options.min_arc_gap_s = min_arc_gap_s;

        let mut inner = RtkDualCycleSlipConfig::new(policy, options);
        inner.policy = policy;
        inner.options = options;
        Ok(Self { inner })
    }

    #[getter]
    fn policy(&self) -> &'static str {
        cycle_slip_policy_label(self.inner.policy)
    }

    #[getter]
    fn gf_threshold_m(&self) -> f64 {
        self.inner.options.gf_threshold_m
    }

    #[getter]
    fn mw_threshold_cycles(&self) -> f64 {
        self.inner.options.mw_threshold_cycles
    }

    #[getter]
    fn min_arc_gap_s(&self) -> f64 {
        self.inner.options.min_arc_gap_s
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkDualCycleSlipConfig(policy={:?})",
            cycle_slip_policy_label(self.inner.policy)
        )
    }
}

/// Complete typed configuration for wide-lane RTK arc fixing.
#[pyclass(module = "sidereon._sidereon", name = "RtkWideLaneArcConfig")]
pub struct PyRtkWideLaneArcConfig {
    inner: RtkWideLaneArcConfig,
}

#[pymethods]
impl PyRtkWideLaneArcConfig {
    /// Create a wide-lane RTK arc configuration.
    #[new]
    #[pyo3(signature = (
        base,
        options,
        reference_satellite=None,
        reference_per_system=None,
        cycle_slip=None,
    ))]
    fn new(
        py: Python<'_>,
        base: [f64; 3],
        options: &PyRtkWideLaneOptions,
        reference_satellite: Option<String>,
        reference_per_system: Option<BTreeMap<String, String>>,
        cycle_slip: Option<Py<PyRtkDualCycleSlipConfig>>,
    ) -> PyResult<Self> {
        let cycle_slip = cycle_slip.as_ref().map(|config| config.borrow(py).inner);
        let reference = reference_selection(reference_satellite, reference_per_system)?;
        let mut inner =
            RtkWideLaneArcConfig::new(base, reference.clone(), options.inner, cycle_slip);
        inner.base_m = base;
        inner.reference = reference;
        inner.options = options.inner;
        inner.cycle_slip = cycle_slip;
        Ok(Self { inner })
    }

    #[getter]
    fn base(&self) -> [f64; 3] {
        self.inner.base_m
    }

    #[getter]
    fn options(&self) -> PyRtkWideLaneOptions {
        PyRtkWideLaneOptions {
            inner: self.inner.options,
        }
    }

    #[getter]
    fn cycle_slip(&self) -> Option<PyRtkDualCycleSlipConfig> {
        self.inner
            .cycle_slip
            .map(|inner| PyRtkDualCycleSlipConfig { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkWideLaneArcConfig(base=[{:.3}, {:.3}, {:.3}])",
            self.inner.base_m[0], self.inner.base_m[1], self.inner.base_m[2]
        )
    }
}

/// Wide-lane RTK arc fixing result.
#[pyclass(module = "sidereon._sidereon", name = "RtkWideLaneArcSolution")]
pub struct PyRtkWideLaneArcSolution {
    inner: RtkWideLaneArcSolution,
}

#[pymethods]
impl PyRtkWideLaneArcSolution {
    #[getter]
    fn references(&self) -> BTreeMap<String, String> {
        self.inner.references.clone()
    }

    #[getter]
    fn wide_lane_cycles(&self) -> BTreeMap<String, i64> {
        self.inner.wide_lane_cycles.clone()
    }

    #[getter]
    fn epochs(&self) -> Vec<PyRtkDualFrequencyArcEpoch> {
        self.inner
            .epochs
            .iter()
            .map(|inner| PyRtkDualFrequencyArcEpoch {
                inner: inner.clone(),
            })
            .collect()
    }

    #[getter]
    fn dropped_sats(&self) -> Vec<String> {
        self.inner.dropped_sats.clone()
    }

    #[getter]
    fn split_cycle_slip_arcs(&self) -> Vec<PyCycleSlipSplitArc> {
        self.inner
            .split_cycle_slip_arcs
            .iter()
            .map(|inner| PyCycleSlipSplitArc {
                inner: inner.clone(),
            })
            .collect()
    }

    /// Geometry observability and covariance-validation diagnostics.
    #[getter]
    fn geometry_quality(&self) -> PyGeometryQuality {
        self.inner.geometry_quality.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkWideLaneArcSolution(references={}, wide_lane_cycles={})",
            self.inner.references.len(),
            self.inner.wide_lane_cycles.len()
        )
    }
}

/// Fix wide-lane RTK ambiguities over a dual-frequency arc.
#[pyfunction]
#[pyo3(signature = (epochs, config))]
fn fix_wide_lane_rtk_arc(
    py: Python<'_>,
    epochs: Vec<Py<PyRtkDualFrequencyArcEpoch>>,
    config: &PyRtkWideLaneArcConfig,
) -> PyResult<PyRtkWideLaneArcSolution> {
    let epochs: Vec<RtkDualFrequencyArcEpoch> = epochs
        .iter()
        .map(|epoch| epoch.borrow(py).inner.clone())
        .collect();
    let inner = core_fix_wide_lane_rtk_arc(&epochs, &config.inner)
        .map_err(|error| crate::solve_error_detail::rtk_wide_lane_arc_error(py, error))?;
    Ok(PyRtkWideLaneArcSolution { inner })
}

/// Complete typed configuration for ionosphere-free RTK arc setup.
#[pyclass(module = "sidereon._sidereon", name = "RtkIonosphereFreeArcConfig")]
pub struct PyRtkIonosphereFreeArcConfig {
    inner: RtkIonosphereFreeArcConfig,
}

#[pymethods]
impl PyRtkIonosphereFreeArcConfig {
    /// Create an ionosphere-free RTK arc setup configuration.
    #[new]
    #[pyo3(signature = (
        base,
        initial_baseline_m=[0.0; 3],
        reference_satellite=None,
        reference_per_system=None,
        apply_troposphere=true,
    ))]
    fn new(
        base: [f64; 3],
        initial_baseline_m: [f64; 3],
        reference_satellite: Option<String>,
        reference_per_system: Option<BTreeMap<String, String>>,
        apply_troposphere: bool,
    ) -> PyResult<Self> {
        let reference = reference_selection(reference_satellite, reference_per_system)?;
        let mut inner = RtkIonosphereFreeArcConfig::new(
            base,
            initial_baseline_m,
            reference.clone(),
            apply_troposphere,
        );
        inner.base_m = base;
        inner.initial_baseline_m = initial_baseline_m;
        inner.reference = reference;
        inner.apply_troposphere = apply_troposphere;
        Ok(Self { inner })
    }

    #[getter]
    fn base(&self) -> [f64; 3] {
        self.inner.base_m
    }

    #[getter]
    fn initial_baseline_m(&self) -> [f64; 3] {
        self.inner.initial_baseline_m
    }

    #[getter]
    fn apply_troposphere(&self) -> bool {
        self.inner.apply_troposphere
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkIonosphereFreeArcConfig(base=[{:.3}, {:.3}, {:.3}], \
             apply_troposphere={})",
            self.inner.base_m[0],
            self.inner.base_m[1],
            self.inner.base_m[2],
            self.inner.apply_troposphere
        )
    }
}

/// Ionosphere-free RTK arc setup result.
#[pyclass(module = "sidereon._sidereon", name = "RtkIonosphereFreeArcSolution")]
pub struct PyRtkIonosphereFreeArcSolution {
    inner: RtkIonosphereFreeArcSolution,
}

#[pymethods]
impl PyRtkIonosphereFreeArcSolution {
    #[getter]
    fn references(&self) -> BTreeMap<String, String> {
        self.inner.references.clone()
    }

    #[getter]
    fn epochs(&self) -> Vec<PyRtkArcEpoch> {
        self.inner
            .epochs
            .iter()
            .map(|inner| PyRtkArcEpoch {
                inner: inner.clone(),
            })
            .collect()
    }

    #[getter]
    fn wavelengths_m(&self) -> BTreeMap<String, f64> {
        self.inner.wavelengths_m.clone()
    }

    #[getter]
    fn offsets_m(&self) -> BTreeMap<String, f64> {
        self.inner.offsets_m.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkIonosphereFreeArcSolution(references={}, epochs={})",
            self.inner.references.len(),
            self.inner.epochs.len()
        )
    }
}

/// Prepare ionosphere-free single-frequency RTK arc inputs from dual-frequency data.
#[pyfunction]
#[pyo3(signature = (epochs, wide_lane_cycles, config))]
fn prepare_ionosphere_free_rtk_arc(
    py: Python<'_>,
    epochs: Vec<Py<PyRtkDualFrequencyArcEpoch>>,
    wide_lane_cycles: BTreeMap<String, i64>,
    config: &PyRtkIonosphereFreeArcConfig,
) -> PyResult<PyRtkIonosphereFreeArcSolution> {
    let epochs: Vec<RtkDualFrequencyArcEpoch> = epochs
        .iter()
        .map(|epoch| epoch.borrow(py).inner.clone())
        .collect();
    let inner = core_prepare_ionosphere_free_rtk_arc(&epochs, &wide_lane_cycles, &config.inner)
        .map_err(|error| crate::solve_error_detail::rtk_ionosphere_free_arc_error(py, error))?;
    Ok(PyRtkIonosphereFreeArcSolution { inner })
}

/// Combined wide-lane and ionosphere-free sequential RTK result.
#[pyclass(
    module = "sidereon._sidereon",
    name = "RtkWideLaneFixedSequentialArcSolution"
)]
pub struct PyRtkWideLaneFixedSequentialArcSolution {
    inner: sidereon_core::rtk_filter::RtkWideLaneFixedSequentialArcSolution,
}
#[pymethods]
impl PyRtkWideLaneFixedSequentialArcSolution {
    #[getter]
    fn wide_lane(&self) -> PyRtkWideLaneArcSolution {
        PyRtkWideLaneArcSolution {
            inner: self.inner.wide_lane.clone(),
        }
    }
    #[getter]
    fn ionosphere_free(&self) -> PyRtkIonosphereFreeArcSolution {
        PyRtkIonosphereFreeArcSolution {
            inner: self.inner.ionosphere_free.clone(),
        }
    }
    #[getter]
    fn solution(&self) -> PyRtkArcSolution {
        PyRtkArcSolution {
            inner: self.inner.solution.clone(),
        }
    }
    #[getter]
    fn wide_lane_ambiguities_cycles(&self) -> BTreeMap<String, i64> {
        self.inner.metadata.wide_lane_ambiguities_cycles.clone()
    }
}

/// Combined wide-lane and ionosphere-free static RTK result.
#[pyclass(
    module = "sidereon._sidereon",
    name = "RtkWideLaneFixedStaticArcSolution"
)]
pub struct PyRtkWideLaneFixedStaticArcSolution {
    inner: RtkWideLaneFixedStaticArcSolution,
}

#[pymethods]
impl PyRtkWideLaneFixedStaticArcSolution {
    #[getter]
    fn wide_lane(&self) -> PyRtkWideLaneArcSolution {
        PyRtkWideLaneArcSolution {
            inner: self.inner.wide_lane.clone(),
        }
    }

    #[getter]
    fn ionosphere_free(&self) -> PyRtkIonosphereFreeArcSolution {
        PyRtkIonosphereFreeArcSolution {
            inner: self.inner.ionosphere_free.clone(),
        }
    }

    #[getter]
    fn solution(&self) -> PyRtkStaticArcSolution {
        PyRtkStaticArcSolution {
            inner: self.inner.solution.clone(),
            unresolved_carriers: None,
        }
    }

    #[getter]
    fn wide_lane_ambiguities_cycles(&self) -> BTreeMap<String, i64> {
        self.inner.metadata.wide_lane_ambiguities_cycles.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkWideLaneFixedStaticArcSolution(wide_lane_ambiguities={})",
            self.inner.metadata.wide_lane_ambiguities_cycles.len()
        )
    }
}

/// Run the combined wide-lane, ionosphere-free, and sequential or static RTK arc driver.
#[pyfunction]
fn solve_wide_lane_fixed_rtk_arc(
    py: Python<'_>,
    epochs: Vec<Py<PyRtkDualFrequencyArcEpoch>>,
    wide_lane: &PyRtkWideLaneArcConfig,
    ionosphere_free: &PyRtkIonosphereFreeArcConfig,
    arc: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let solve = if let Ok(seq) = arc.extract::<PyRef<'_, PyRtkArcConfig>>() {
        RtkWideLaneFixedArcSolveConfig::Sequential(seq.inner.clone())
    } else if let Ok(stat) = arc.extract::<PyRef<'_, PyRtkStaticArcConfig>>() {
        RtkWideLaneFixedArcSolveConfig::Static(stat.inner.clone())
    } else {
        return Err(PyTypeError::new_err(
            "arc must be RtkArcConfig or RtkStaticArcConfig",
        ));
    };
    let epochs = epochs
        .iter()
        .map(|epoch| epoch.borrow(py).inner.clone())
        .collect::<Vec<_>>();
    let config = RtkWideLaneFixedArcConfig::new(
        wide_lane.inner.clone(),
        ionosphere_free.inner.clone(),
        solve,
    );
    match detached(|| core_solve_wide_lane_fixed_rtk_arc(&epochs, &config))
        .map_err(|e| crate::solve_error_detail::rtk_wide_lane_fixed_arc_error(py, e))?
    {
        RtkWideLaneFixedArcSolution::Sequential(inner) => {
            PyRtkWideLaneFixedSequentialArcSolution { inner }.into_py_any(py)
        }
        RtkWideLaneFixedArcSolution::Static(inner) => {
            PyRtkWideLaneFixedStaticArcSolution { inner }.into_py_any(py)
        }
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRtkFloatSolution>()?;
    m.add_class::<PyRtkFixedSolution>()?;
    m.add_class::<PyMovingBaselineEpoch>()?;
    m.add_class::<PyMovingBaselineEpochSolution>()?;
    m.add_function(wrap_pyfunction!(solve_moving_baseline, m)?)?;
    m.add_function(wrap_pyfunction!(solve_rtk_float, m)?)?;
    m.add_function(wrap_pyfunction!(solve_rtk_fixed, m)?)?;
    m.add_class::<PyIntegerStatus>()?;
    m.add_class::<PyRtkStochasticModel>()?;
    m.add_class::<PyRtkSatMeasurement>()?;
    m.add_class::<PyRtkEpoch>()?;
    m.add_class::<PyRtkMeasurementModel>()?;
    m.add_class::<PyRtkFloatOptions>()?;
    m.add_class::<PyRtkFixedOptions>()?;
    m.add_class::<PyRtkResidualValidationOptions>()?;
    m.add_class::<PyRtkFloatConfig>()?;
    m.add_class::<PyRtkFixedConfig>()?;
    m.add_class::<PyRtkArcObservation>()?;
    m.add_class::<PyRtkArcEpoch>()?;
    m.add_class::<PyReceiverAntennaCalibration>()?;
    m.add_class::<PyReceiverAntennaCorrections>()?;
    m.add_class::<PyRtkArcUpdateOptions>()?;
    m.add_class::<PyRtkArcPreprocessing>()?;
    m.add_class::<PyRtkArcConfig>()?;
    m.add_class::<PyRtkArcIntegerSearch>()?;
    m.add_class::<PyRtkArcResidual>()?;
    m.add_class::<PyRtkPartialSearch>()?;
    m.add_class::<PyRtkResidualValidation>()?;
    m.add_class::<PyRtkResidualOutlier>()?;
    m.add_class::<PyRtkArcEpochSolution>()?;
    m.add_class::<PyReleasedRtkHold>()?;
    m.add_class::<PyRtkHoldReleaseReason>()?;
    m.add_class::<PyCycleSlipSplitArc>()?;
    m.add_class::<PyRtkFilterState>()?;
    m.add_class::<PyRtkEpochUpdate>()?;
    m.add_function(wrap_pyfunction!(update_rtk_epoch, m)?)?;
    m.add_class::<PyRtkArcSolution>()?;
    m.add_class::<PyRtkWideLaneFixedSequentialArcSolution>()?;
    m.add_class::<PyRtkWideLaneFixedStaticArcSolution>()?;
    m.add_function(wrap_pyfunction!(solve_wide_lane_fixed_rtk_arc, m)?)?;
    m.add_function(wrap_pyfunction!(solve_rtk_arc, m)?)?;
    m.add_class::<PyRtkStaticArcConfig>()?;
    m.add_class::<PyRtkStaticArcSolution>()?;
    m.add_function(wrap_pyfunction!(solve_static_rtk_arc, m)?)?;
    m.add_class::<PyRtkRinexSignalPair>()?;
    m.add_class::<PyRtkRinexArcOptions>()?;
    m.add_class::<PyRinexRtkArc>()?;
    m.add_function(wrap_pyfunction!(build_rinex_rtk_arc, m)?)?;
    m.add_function(wrap_pyfunction!(solve_static_rinex_rtk_baseline, m)?)?;
    m.add_class::<PyStaticReferenceStationCovariance>()?;
    m.add_class::<PyStaticReferenceEpochDiagnostic>()?;
    m.add_class::<PyStaticReferenceModeError>()?;
    m.add_class::<PyStaticReferenceModeReport>()?;
    m.add_class::<PyStaticReferenceCodeSolution>()?;
    m.add_class::<PyStaticReferenceCarrierSolution>()?;
    m.add_class::<PyStaticReferenceStationSolution>()?;
    m.add_function(wrap_pyfunction!(solve_static_reference_station_rinex, m)?)?;
    m.add_class::<PyRtkRinexDualSignalPair>()?;
    m.add_class::<PyRtkRinexDualArcOptions>()?;
    m.add_class::<PyRinexDualFrequencyRtkArc>()?;
    m.add_function(wrap_pyfunction!(build_dual_frequency_rinex_rtk_arc, m)?)?;
    m.add_class::<PyRinexWideLaneFixedRtkSolution>()?;
    m.add_class::<PyRtkRinexReceiver>()?;
    m.add_class::<PyRtkRinexUnresolvedCarrier>()?;
    m.add_function(wrap_pyfunction!(
        solve_wide_lane_fixed_rinex_rtk_baseline,
        m
    )?)?;
    m.add_class::<PyRtkDualFrequencyObservation>()?;
    m.add_class::<PyRtkDualFrequencySatelliteObservation>()?;
    m.add_class::<PyRtkDualFrequencyArcEpoch>()?;
    m.add_class::<PyRtkWideLaneOptions>()?;
    m.add_class::<PyRtkDualCycleSlipConfig>()?;
    m.add_class::<PyRtkWideLaneArcConfig>()?;
    m.add_class::<PyRtkWideLaneArcSolution>()?;
    m.add_function(wrap_pyfunction!(fix_wide_lane_rtk_arc, m)?)?;
    m.add_class::<PyRtkIonosphereFreeArcConfig>()?;
    m.add_class::<PyRtkIonosphereFreeArcSolution>()?;
    m.add_function(wrap_pyfunction!(prepare_ionosphere_free_rtk_arc, m)?)?;
    Ok(())
}
