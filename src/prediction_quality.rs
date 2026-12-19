//! Prediction quality and continuity assessment over receiver grids.

use numpy::{PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::create_exception;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule};
use sidereon::prediction_quality::{
    assess_prediction as core_assess_prediction,
    prediction_continuity as core_prediction_continuity, ComparedSource, LineOfSightErrorStats,
    PredictionContinuity, PredictionContinuityReport, PredictionCoverage, PredictionEpochQuality,
    PredictionQualityError as CorePredictionQualityError, PredictionQualityOptions,
    PredictionQualityReport, PredictionSpan, ReceiverGrid, SatellitePredictionQuality,
    DEFAULT_GRID_LATITUDE_BANDS, DEFAULT_GRID_LONGITUDES, MAX_GRID_RECEIVERS, MAX_SPAN_EPOCHS,
};

use crate::ephemeris::{parse_satellites, with_ephemeris_source};
use crate::frames::PyTimeScale;
use crate::marshal::rows3_to_array;
use crate::orbit_scoring::{
    PyClockDatum, PyErrorStats, PyOrbitRegime, PyRtnComponents, PySisreWeightSelection,
    PySisreWeights, PyTriadVelocity,
};
use crate::{binding_error, np_array, SolveError};

create_exception!(
    _sidereon,
    PredictionQualityError,
    SolveError,
    "Raised when prediction quality or continuity assessment fails. `detail` carries the structured core error payload."
);

fn prediction_quality_error(err: CorePredictionQualityError) -> PyErr {
    let msg = err.to_string();
    let py_err = PredictionQualityError::new_err(msg);
    match err {
        CorePredictionQualityError::InvalidInput { field, reason } => {
            binding_error(py_err, "invalid_input", |detail| {
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)
            })
        }
        CorePredictionQualityError::TimeScaleMismatch { predicted, truth } => {
            binding_error(py_err, "time_scale_mismatch", |detail| {
                detail.set_item("predicted", PyTimeScale::from(predicted))?;
                detail.set_item("truth", PyTimeScale::from(truth))
            })
        }
        CorePredictionQualityError::SourceRefused {
            product,
            satellite,
            epoch_index,
            error,
        } => binding_error(py_err, "source_refused", |detail| {
            detail.set_item("product", PyComparedSource::from(product))?;
            detail.set_item("satellite", satellite.to_string())?;
            detail.set_item("epoch_index", epoch_index)?;
            detail.set_item(
                "error",
                crate::core_error_detail::core_error_detail(detail.py(), &error)?,
            )
        }),
        CorePredictionQualityError::NonFiniteState {
            product,
            satellite,
            epoch_index,
        } => binding_error(py_err, "non_finite_state", |detail| {
            detail.set_item("product", PyComparedSource::from(product))?;
            detail.set_item("satellite", satellite.to_string())?;
            detail.set_item("epoch_index", epoch_index)
        }),
        CorePredictionQualityError::DegenerateTruthState {
            satellite,
            epoch_index,
        } => binding_error(py_err, "degenerate_truth_state", |detail| {
            detail.set_item("satellite", satellite.to_string())?;
            detail.set_item("epoch_index", epoch_index)
        }),
        CorePredictionQualityError::NoSisreWeights { satellite, regime } => {
            binding_error(py_err, "no_sisre_weights", |detail| {
                detail.set_item("satellite", satellite.to_string())?;
                detail.set_item("regime", PyOrbitRegime::from(regime))
            })
        }
        CorePredictionQualityError::UndeterminedOrbitRegime { satellite } => {
            binding_error(py_err, "undetermined_orbit_regime", |detail| {
                detail.set_item("satellite", satellite.to_string())
            })
        }
        CorePredictionQualityError::NonFiniteResult { satellite } => {
            binding_error(py_err, "non_finite_result", |detail| {
                detail.set_item("satellite", satellite.to_string())
            })
        }
        _ => binding_error(py_err, "prediction_quality_error", |_| Ok(())),
    }
}

/// Which of the two compared ephemeris sources a finding concerns.
#[pyclass(
    module = "sidereon._sidereon",
    name = "ComparedSource",
    eq,
    eq_int,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyComparedSource {
    /// The predicted (or later) ephemeris source.
    PREDICTED,
    /// The truth (or earlier) ephemeris source.
    TRUTH,
}

impl From<ComparedSource> for PyComparedSource {
    fn from(value: ComparedSource) -> Self {
        match value {
            ComparedSource::Predicted => Self::PREDICTED,
            ComparedSource::Truth => Self::TRUTH,
            _ => Self::PREDICTED,
        }
    }
}

#[pymethods]
impl PyComparedSource {
    /// Lowercase label (`"predicted"` or `"truth"`).
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::PREDICTED => "predicted",
            Self::TRUTH => "truth",
        }
    }

    fn __hash__(&self) -> isize {
        *self as isize
    }

    fn __str__(&self) -> &'static str {
        match self {
            Self::PREDICTED => "predicted source",
            Self::TRUTH => "truth source",
        }
    }

    fn __repr__(&self) -> &'static str {
        match self {
            Self::PREDICTED => "ComparedSource.PREDICTED",
            Self::TRUTH => "ComparedSource.TRUTH",
        }
    }
}

/// Regularly sampled J2000 time span for prediction quality and continuity checks.
#[pyclass(module = "sidereon._sidereon", name = "PredictionSpan", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyPredictionSpan {
    inner: PredictionSpan,
}

impl From<PredictionSpan> for PyPredictionSpan {
    fn from(inner: PredictionSpan) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPredictionSpan {
    #[new]
    #[pyo3(signature = (start_j2000_s, end_j2000_s, step_s))]
    fn new(start_j2000_s: f64, end_j2000_s: f64, step_s: f64) -> PyResult<Self> {
        PredictionSpan::new(start_j2000_s, end_j2000_s, step_s)
            .map(Self::from)
            .map_err(prediction_quality_error)
    }

    /// Single-epoch span at `t_j2000_s`.
    #[staticmethod]
    #[pyo3(signature = (t_j2000_s))]
    fn instant(t_j2000_s: f64) -> PyResult<Self> {
        PredictionSpan::instant(t_j2000_s)
            .map(Self::from)
            .map_err(prediction_quality_error)
    }

    #[getter]
    fn start_j2000_s(&self) -> f64 {
        self.inner.start_j2000_s()
    }

    #[getter]
    fn end_j2000_s(&self) -> f64 {
        self.inner.end_j2000_s()
    }

    #[getter]
    fn step_s(&self) -> f64 {
        self.inner.step_s()
    }

    /// Strictly increasing span epochs in J2000 seconds as a 1D float64 array.
    fn epochs_j2000_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.epochs_j2000_s())
    }

    fn __repr__(&self) -> String {
        format!(
            "PredictionSpan(start_j2000_s={}, end_j2000_s={}, step_s={})",
            self.inner.start_j2000_s(),
            self.inner.end_j2000_s(),
            self.inner.step_s()
        )
    }
}

/// Earth-fixed receiver grid used to compute line-of-sight error statistics.
#[pyclass(module = "sidereon._sidereon", name = "ReceiverGrid", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyReceiverGrid {
    inner: ReceiverGrid,
}

impl From<ReceiverGrid> for PyReceiverGrid {
    fn from(inner: ReceiverGrid) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyReceiverGrid {
    /// Default equal-area grid (36 latitude bands x 72 longitudes = 2592 receivers).
    #[new]
    fn new() -> Self {
        Self {
            inner: ReceiverGrid::default(),
        }
    }

    /// Equal-area WGS84 ellipsoid grid with `latitude_bands` x `longitudes` receivers.
    #[staticmethod]
    #[pyo3(signature = (latitude_bands, longitudes))]
    fn equal_area(latitude_bands: usize, longitudes: usize) -> PyResult<Self> {
        ReceiverGrid::equal_area(latitude_bands, longitudes)
            .map(Self::from)
            .map_err(prediction_quality_error)
    }

    /// Receiver grid from explicit ECEF positions in metres (shape `(n, 3)` array or sequence of triples).
    #[staticmethod]
    #[pyo3(signature = (positions_ecef_m))]
    fn from_ecef_m(positions_ecef_m: &Bound<'_, PyAny>) -> PyResult<Self> {
        let positions: Vec<[f64; 3]> = if let Ok(arr) =
            positions_ecef_m.extract::<PyReadonlyArray2<'_, f64>>()
        {
            let view = arr.as_array();
            if view.ncols() != 3 {
                return Err(PyValueError::new_err(format!(
                    "positions_ecef_m must have shape (n, 3), got ({}, {})",
                    view.nrows(),
                    view.ncols()
                )));
            }
            let mut rows = Vec::with_capacity(view.nrows());
            for r in 0..view.nrows() {
                rows.push([view[[r, 0]], view[[r, 1]], view[[r, 2]]]);
            }
            rows
        } else if let Ok(seq) = positions_ecef_m.extract::<Vec<[f64; 3]>>() {
            seq
        } else {
            return Err(PyTypeError::new_err(
                "positions_ecef_m must be an (n, 3) float64 array or sequence of 3-element positions",
            ));
        };
        ReceiverGrid::from_ecef_m(positions)
            .map(Self::from)
            .map_err(prediction_quality_error)
    }

    /// Number of receivers in the grid.
    #[getter]
    fn receiver_count(&self) -> usize {
        self.inner.receiver_count()
    }

    /// Receiver ECEF positions in metres as an `(n, 3)` float64 array.
    fn positions_ecef_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let rows: Vec<[f64; 3]> = self.inner.positions_ecef_m().collect();
        rows3_to_array(py, &rows)
    }

    fn __repr__(&self) -> String {
        format!(
            "ReceiverGrid(receiver_count={})",
            self.inner.receiver_count()
        )
    }
}

/// Options for `assess_prediction` and `prediction_continuity`.
#[pyclass(
    module = "sidereon._sidereon",
    name = "PredictionQualityOptions",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PyPredictionQualityOptions {
    inner: PredictionQualityOptions,
}

impl From<PredictionQualityOptions> for PyPredictionQualityOptions {
    fn from(inner: PredictionQualityOptions) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPredictionQualityOptions {
    #[new]
    #[pyo3(signature = (
        triad=None,
        velocity_half_step_s=None,
        sisre_weights=None,
        clock_datum=None,
        grid=None,
        elevation_mask_deg=None,
        chip_rate_hz=None,
        carrier_hz=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        triad: Option<PyTriadVelocity>,
        velocity_half_step_s: Option<f64>,
        sisre_weights: Option<PySisreWeightSelection>,
        clock_datum: Option<PyClockDatum>,
        grid: Option<PyReceiverGrid>,
        elevation_mask_deg: Option<f64>,
        chip_rate_hz: Option<f64>,
        carrier_hz: Option<f64>,
    ) -> Self {
        let mut inner = PredictionQualityOptions::default();
        if let Some(value) = triad {
            inner.triad = value.into();
        }
        if let Some(value) = velocity_half_step_s {
            inner.velocity_half_step_s = value;
        }
        if let Some(value) = sisre_weights {
            inner.sisre_weights = value.0;
        }
        if let Some(value) = clock_datum {
            inner.clock_datum = value.into();
        }
        if let Some(value) = grid {
            inner.grid = value.inner;
        }
        if let Some(value) = elevation_mask_deg {
            inner.elevation_mask_deg = value;
        }
        if let Some(value) = chip_rate_hz {
            inner.chip_rate_hz = value;
        }
        if let Some(value) = carrier_hz {
            inner.carrier_hz = value;
        }
        Self { inner }
    }

    #[getter]
    fn triad(&self) -> PyTriadVelocity {
        self.inner.triad.into()
    }

    #[getter]
    fn velocity_half_step_s(&self) -> f64 {
        self.inner.velocity_half_step_s
    }

    #[getter]
    fn sisre_weights(&self) -> PySisreWeightSelection {
        PySisreWeightSelection(self.inner.sisre_weights)
    }

    #[getter]
    fn clock_datum(&self) -> PyClockDatum {
        self.inner.clock_datum.into()
    }

    #[getter]
    fn grid(&self) -> PyReceiverGrid {
        self.inner.grid.clone().into()
    }

    #[getter]
    fn elevation_mask_deg(&self) -> f64 {
        self.inner.elevation_mask_deg
    }

    #[getter]
    fn chip_rate_hz(&self) -> f64 {
        self.inner.chip_rate_hz
    }

    #[getter]
    fn carrier_hz(&self) -> f64 {
        self.inner.carrier_hz
    }

    fn __repr__(&self) -> String {
        format!(
            "PredictionQualityOptions(triad={:?}, clock_datum={:?}, receivers={}, elevation_mask_deg={})",
            self.inner.triad,
            self.inner.clock_datum,
            self.inner.grid.receiver_count(),
            self.inner.elevation_mask_deg
        )
    }
}

/// Line-of-sight range, range-rate, code-phase, and Doppler error statistics over a receiver grid.
#[pyclass(
    module = "sidereon._sidereon",
    name = "LineOfSightErrorStats",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyLineOfSightErrorStats {
    inner: LineOfSightErrorStats,
}

impl From<LineOfSightErrorStats> for PyLineOfSightErrorStats {
    fn from(inner: LineOfSightErrorStats) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyLineOfSightErrorStats {
    #[getter]
    fn count(&self) -> usize {
        self.inner.count
    }

    #[getter]
    fn range_max_abs_m(&self) -> f64 {
        self.inner.range_max_abs_m
    }

    #[getter]
    fn range_rms_m(&self) -> f64 {
        self.inner.range_rms_m
    }

    #[getter]
    fn range_rate_max_abs_m_s(&self) -> f64 {
        self.inner.range_rate_max_abs_m_s
    }

    #[getter]
    fn range_rate_rms_m_s(&self) -> f64 {
        self.inner.range_rate_rms_m_s
    }

    #[getter]
    fn code_phase_max_abs_chips(&self) -> f64 {
        self.inner.code_phase_max_abs_chips
    }

    #[getter]
    fn code_phase_rms_chips(&self) -> f64 {
        self.inner.code_phase_rms_chips
    }

    #[getter]
    fn doppler_max_abs_hz(&self) -> f64 {
        self.inner.doppler_max_abs_hz
    }

    #[getter]
    fn doppler_rms_hz(&self) -> f64 {
        self.inner.doppler_rms_hz
    }

    fn __repr__(&self) -> String {
        format!(
            "LineOfSightErrorStats(count={}, range_rms_m={}, range_rate_rms_m_s={})",
            self.inner.count, self.inner.range_rms_m, self.inner.range_rate_rms_m_s
        )
    }
}

/// Per-epoch orbit, clock, SISRE, and line-of-sight differences for one satellite.
#[pyclass(
    module = "sidereon._sidereon",
    name = "PredictionEpochQuality",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyPredictionEpochQuality {
    inner: PredictionEpochQuality,
}

impl From<PredictionEpochQuality> for PyPredictionEpochQuality {
    fn from(inner: PredictionEpochQuality) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPredictionEpochQuality {
    #[getter]
    fn epoch_index(&self) -> usize {
        self.inner.epoch_index
    }

    #[getter]
    fn t_j2000_s(&self) -> f64 {
        self.inner.t_j2000_s
    }

    #[getter]
    fn components(&self) -> PyRtnComponents {
        PyRtnComponents(self.inner.components)
    }

    #[getter]
    fn orbit_3d_m(&self) -> f64 {
        self.inner.orbit_3d_m
    }

    #[getter]
    fn clock_m(&self) -> Option<f64> {
        self.inner.clock_m
    }

    #[getter]
    fn clock_rate_m_s(&self) -> Option<f64> {
        self.inner.clock_rate_m_s
    }

    #[getter]
    fn sisre_orbit_m(&self) -> f64 {
        self.inner.sisre_orbit_m
    }

    #[getter]
    fn sisre_m(&self) -> Option<f64> {
        self.inner.sisre_m
    }

    #[getter]
    fn line_of_sight_orbit(&self) -> Option<PyLineOfSightErrorStats> {
        self.inner
            .line_of_sight_orbit
            .map(PyLineOfSightErrorStats::from)
    }

    #[getter]
    fn line_of_sight(&self) -> Option<PyLineOfSightErrorStats> {
        self.inner.line_of_sight.map(PyLineOfSightErrorStats::from)
    }

    fn __repr__(&self) -> String {
        format!(
            "PredictionEpochQuality(epoch_index={}, orbit_3d_m={}, sisre_orbit_m={})",
            self.inner.epoch_index, self.inner.orbit_3d_m, self.inner.sisre_orbit_m
        )
    }
}

/// Epoch accounting for one satellite in a prediction assessment.
#[pyclass(module = "sidereon._sidereon", name = "PredictionCoverage", eq, frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyPredictionCoverage {
    inner: PredictionCoverage,
}

impl From<PredictionCoverage> for PyPredictionCoverage {
    fn from(inner: PredictionCoverage) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPredictionCoverage {
    #[getter]
    fn epochs(&self) -> usize {
        self.inner.epochs
    }

    #[getter]
    fn scored(&self) -> usize {
        self.inner.scored
    }

    #[getter]
    fn clocked(&self) -> usize {
        self.inner.clocked
    }

    #[getter]
    fn truth_missing(&self) -> usize {
        self.inner.truth_missing
    }

    #[getter]
    fn predicted_missing(&self) -> usize {
        self.inner.predicted_missing
    }

    fn __repr__(&self) -> String {
        format!(
            "PredictionCoverage(epochs={}, scored={}, clocked={}, truth_missing={}, predicted_missing={})",
            self.inner.epochs,
            self.inner.scored,
            self.inner.clocked,
            self.inner.truth_missing,
            self.inner.predicted_missing
        )
    }
}

/// Summary assessment for one satellite over a prediction span.
#[pyclass(
    module = "sidereon._sidereon",
    name = "SatellitePredictionQuality",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PySatellitePredictionQuality {
    inner: SatellitePredictionQuality,
}

impl From<SatellitePredictionQuality> for PySatellitePredictionQuality {
    fn from(inner: SatellitePredictionQuality) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySatellitePredictionQuality {
    #[getter]
    fn satellite(&self) -> String {
        self.inner.satellite.to_string()
    }

    #[getter]
    fn orbit_regime(&self) -> Option<PyOrbitRegime> {
        self.inner.orbit_regime.map(Into::into)
    }

    #[getter]
    fn sisre_weights(&self) -> Option<PySisreWeights> {
        self.inner.sisre_weights.map(PySisreWeights)
    }

    #[getter]
    fn epochs(&self) -> Vec<PyPredictionEpochQuality> {
        self.inner
            .epochs
            .iter()
            .copied()
            .map(PyPredictionEpochQuality::from)
            .collect()
    }

    #[getter]
    fn radial(&self) -> Option<PyErrorStats> {
        self.inner.radial.map(PyErrorStats)
    }

    #[getter]
    fn transverse(&self) -> Option<PyErrorStats> {
        self.inner.transverse.map(PyErrorStats)
    }

    #[getter]
    fn normal(&self) -> Option<PyErrorStats> {
        self.inner.normal.map(PyErrorStats)
    }

    #[getter]
    fn orbit_3d(&self) -> Option<PyErrorStats> {
        self.inner.orbit_3d.map(PyErrorStats)
    }

    #[getter]
    fn sisre_orbit(&self) -> Option<PyErrorStats> {
        self.inner.sisre_orbit.map(PyErrorStats)
    }

    #[getter]
    fn clock(&self) -> Option<PyErrorStats> {
        self.inner.clock.map(PyErrorStats)
    }

    #[getter]
    fn sisre(&self) -> Option<PyErrorStats> {
        self.inner.sisre.map(PyErrorStats)
    }

    #[getter]
    fn line_of_sight_orbit(&self) -> Option<PyLineOfSightErrorStats> {
        self.inner
            .line_of_sight_orbit
            .map(PyLineOfSightErrorStats::from)
    }

    #[getter]
    fn line_of_sight(&self) -> Option<PyLineOfSightErrorStats> {
        self.inner.line_of_sight.map(PyLineOfSightErrorStats::from)
    }

    #[getter]
    fn coverage(&self) -> PyPredictionCoverage {
        self.inner.coverage.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "SatellitePredictionQuality(satellite={:?}, scored={}, clocked={})",
            self.inner.satellite.to_string(),
            self.inner.coverage.scored,
            self.inner.coverage.clocked
        )
    }
}

/// Full report returned by `assess_prediction`.
#[pyclass(
    module = "sidereon._sidereon",
    name = "PredictionQualityReport",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PyPredictionQualityReport {
    inner: PredictionQualityReport,
}

impl From<PredictionQualityReport> for PyPredictionQualityReport {
    fn from(inner: PredictionQualityReport) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPredictionQualityReport {
    /// Span epochs in J2000 seconds as a 1D float64 array.
    #[getter]
    fn epochs_j2000_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.epochs_j2000_s)
    }

    /// Assessments in the requested satellite order.
    #[getter]
    fn per_satellite(&self) -> Vec<PySatellitePredictionQuality> {
        self.inner
            .per_satellite
            .iter()
            .cloned()
            .map(PySatellitePredictionQuality::from)
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "PredictionQualityReport(epochs={}, satellites={})",
            self.inner.epochs_j2000_s.len(),
            self.inner.per_satellite.len()
        )
    }
}

/// Largest overlap differences between two predictions for one satellite.
#[pyclass(
    module = "sidereon._sidereon",
    name = "PredictionContinuity",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyPredictionContinuity {
    inner: PredictionContinuity,
}

impl From<PredictionContinuity> for PyPredictionContinuity {
    fn from(inner: PredictionContinuity) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPredictionContinuity {
    #[getter]
    fn satellite(&self) -> String {
        self.inner.satellite.to_string()
    }

    #[getter]
    fn overlap_epochs(&self) -> usize {
        self.inner.overlap_epochs
    }

    #[getter]
    fn overlap_start_j2000_s(&self) -> Option<f64> {
        self.inner.overlap_start_j2000_s
    }

    #[getter]
    fn overlap_end_j2000_s(&self) -> Option<f64> {
        self.inner.overlap_end_j2000_s
    }

    #[getter]
    fn orbit_3d_max_m(&self) -> Option<f64> {
        self.inner.orbit_3d_max_m
    }

    #[getter]
    fn clock_max_abs_m(&self) -> Option<f64> {
        self.inner.clock_max_abs_m
    }

    #[getter]
    fn line_of_sight_orbit(&self) -> Option<PyLineOfSightErrorStats> {
        self.inner
            .line_of_sight_orbit
            .map(PyLineOfSightErrorStats::from)
    }

    #[getter]
    fn line_of_sight(&self) -> Option<PyLineOfSightErrorStats> {
        self.inner.line_of_sight.map(PyLineOfSightErrorStats::from)
    }

    fn __repr__(&self) -> String {
        format!(
            "PredictionContinuity(satellite={:?}, overlap_epochs={}, orbit_3d_max_m={:?})",
            self.inner.satellite.to_string(),
            self.inner.overlap_epochs,
            self.inner.orbit_3d_max_m
        )
    }
}

/// Full report returned by `prediction_continuity`.
#[pyclass(
    module = "sidereon._sidereon",
    name = "PredictionContinuityReport",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PyPredictionContinuityReport {
    inner: PredictionContinuityReport,
}

impl From<PredictionContinuityReport> for PyPredictionContinuityReport {
    fn from(inner: PredictionContinuityReport) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPredictionContinuityReport {
    /// Span epochs in J2000 seconds as a 1D float64 array.
    #[getter]
    fn epochs_j2000_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.epochs_j2000_s)
    }

    /// Continuity summaries in the requested satellite order.
    #[getter]
    fn per_satellite(&self) -> Vec<PyPredictionContinuity> {
        self.inner
            .per_satellite
            .iter()
            .copied()
            .map(PyPredictionContinuity::from)
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "PredictionContinuityReport(epochs={}, satellites={})",
            self.inner.epochs_j2000_s.len(),
            self.inner.per_satellite.len()
        )
    }
}

/// Assess predicted orbit and clock accuracy against truth over a receiver grid.
#[pyfunction]
#[pyo3(signature = (predicted, truth, satellites, span, options=None))]
fn assess_prediction(
    py: Python<'_>,
    predicted: &Bound<'_, PyAny>,
    truth: &Bound<'_, PyAny>,
    satellites: Vec<String>,
    span: &PyPredictionSpan,
    options: Option<&PyPredictionQualityOptions>,
) -> PyResult<PyPredictionQualityReport> {
    let sats = parse_satellites(&satellites)?;
    let opts = options.map(|o| o.inner.clone()).unwrap_or_default();
    with_ephemeris_source(py, predicted, |pred_src| {
        with_ephemeris_source(py, truth, |truth_src| {
            core_assess_prediction(pred_src, truth_src, &sats, &span.inner, &opts)
                .map(PyPredictionQualityReport::from)
                .map_err(prediction_quality_error)
        })
    })
}

/// Assess largest orbit, clock, and line-of-sight discontinuities between two predictions over their overlap.
#[pyfunction]
#[pyo3(signature = (earlier, later, satellites, span, options=None))]
fn prediction_continuity(
    py: Python<'_>,
    earlier: &Bound<'_, PyAny>,
    later: &Bound<'_, PyAny>,
    satellites: Vec<String>,
    span: &PyPredictionSpan,
    options: Option<&PyPredictionQualityOptions>,
) -> PyResult<PyPredictionContinuityReport> {
    let sats = parse_satellites(&satellites)?;
    let opts = options.map(|o| o.inner.clone()).unwrap_or_default();
    with_ephemeris_source(py, earlier, |earlier_src| {
        with_ephemeris_source(py, later, |later_src| {
            core_prediction_continuity(earlier_src, later_src, &sats, &span.inner, &opts)
                .map(PyPredictionContinuityReport::from)
                .map_err(prediction_quality_error)
        })
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let err_ty = py.get_type::<PredictionQualityError>();
    err_ty.setattr("detail", py.None())?;
    m.add("PredictionQualityError", err_ty)?;
    m.add("MAX_SPAN_EPOCHS", MAX_SPAN_EPOCHS)?;
    m.add("DEFAULT_GRID_LATITUDE_BANDS", DEFAULT_GRID_LATITUDE_BANDS)?;
    m.add("DEFAULT_GRID_LONGITUDES", DEFAULT_GRID_LONGITUDES)?;
    m.add("MAX_GRID_RECEIVERS", MAX_GRID_RECEIVERS)?;
    m.add_class::<PyComparedSource>()?;
    m.add_class::<PyPredictionSpan>()?;
    m.add_class::<PyReceiverGrid>()?;
    m.add_class::<PyPredictionQualityOptions>()?;
    m.add_class::<PyLineOfSightErrorStats>()?;
    m.add_class::<PyPredictionEpochQuality>()?;
    m.add_class::<PyPredictionCoverage>()?;
    m.add_class::<PySatellitePredictionQuality>()?;
    m.add_class::<PyPredictionQualityReport>()?;
    m.add_class::<PyPredictionContinuity>()?;
    m.add_class::<PyPredictionContinuityReport>()?;
    m.add_function(wrap_pyfunction!(assess_prediction, m)?)?;
    m.add_function(wrap_pyfunction!(prediction_continuity, m)?)?;
    Ok(())
}
