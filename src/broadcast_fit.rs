//! GPS LNAV and CNAV broadcast ephemeris fitting and quantization.

use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyModule};
use sidereon::broadcast_fit::{
    broadcast_record_fit_accuracy as core_broadcast_record_fit_accuracy,
    fit_broadcast_ephemeris as core_fit_broadcast_ephemeris,
    quantize_broadcast_record as core_quantize_broadcast_record, BroadcastFit,
    BroadcastFitAccuracy, BroadcastFitError as CoreBroadcastFitError, BroadcastFitMessage,
    BroadcastFitOptions, BroadcastFitSolution,
    BroadcastQuantizeError as CoreBroadcastQuantizeError, GPS_CNAV_A_REF_M,
    GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S,
};

use crate::ephemeris::{parse_sat, with_ephemeris_source};
use crate::frames::{PyGnssWeekTow, PyTimeScale};
use crate::rinex::{PyBroadcastRecord, PyNavMessage};
use crate::{binding_error, SolveError};

create_exception!(
    _sidereon,
    BroadcastQuantizeError,
    PyValueError,
    "Raised when a broadcast record has no representable IS-GPS-200 quantized fields. `detail` carries the structured core error payload."
);

create_exception!(
    _sidereon,
    BroadcastFitError,
    SolveError,
    "Raised when fitting or evaluating a GPS broadcast ephemeris parameter set fails. `detail` carries the structured core error payload."
);

fn quantize_detail<'py>(
    py: Python<'py>,
    err: CoreBroadcastQuantizeError,
) -> PyResult<Bound<'py, PyDict>> {
    let detail = PyDict::new(py);
    match err {
        CoreBroadcastQuantizeError::UnsupportedRecord { satellite, message } => {
            detail.set_item("kind", "unsupported_record")?;
            detail.set_item("satellite", satellite.to_string())?;
            detail.set_item("message", PyNavMessage::from(message))?;
        }
        CoreBroadcastQuantizeError::ReferenceTime {
            field,
            tow_s,
            step_s,
        } => {
            detail.set_item("kind", "reference_time")?;
            detail.set_item("field", field)?;
            detail.set_item("tow_s", tow_s)?;
            detail.set_item("step_s", step_s)?;
        }
        CoreBroadcastQuantizeError::OutOfRange { field, value } => {
            detail.set_item("kind", "out_of_range")?;
            detail.set_item("field", field)?;
            detail.set_item("value", value)?;
        }
        _ => {
            detail.set_item("kind", "quantize_error")?;
        }
    }
    Ok(detail)
}

fn broadcast_quantize_error(err: CoreBroadcastQuantizeError) -> PyErr {
    let msg = err.to_string();
    let py_err = BroadcastQuantizeError::new_err(msg);
    match err {
        CoreBroadcastQuantizeError::UnsupportedRecord { satellite, message } => {
            binding_error(py_err, "unsupported_record", |detail| {
                detail.set_item("satellite", satellite.to_string())?;
                detail.set_item("message", PyNavMessage::from(message))
            })
        }
        CoreBroadcastQuantizeError::ReferenceTime {
            field,
            tow_s,
            step_s,
        } => binding_error(py_err, "reference_time", |detail| {
            detail.set_item("field", field)?;
            detail.set_item("tow_s", tow_s)?;
            detail.set_item("step_s", step_s)
        }),
        CoreBroadcastQuantizeError::OutOfRange { field, value } => {
            binding_error(py_err, "out_of_range", |detail| {
                detail.set_item("field", field)?;
                detail.set_item("value", value)
            })
        }
        _ => binding_error(py_err, "quantize_error", |_| Ok(())),
    }
}

fn broadcast_fit_error(err: CoreBroadcastFitError) -> PyErr {
    let msg = err.to_string();
    let py_err = BroadcastFitError::new_err(msg);
    match err {
        CoreBroadcastFitError::InvalidInput { field, reason } => {
            binding_error(py_err, "invalid_input", |detail| {
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)
            })
        }
        CoreBroadcastFitError::NotGps(satellite) => binding_error(py_err, "not_gps", |detail| {
            detail.set_item("satellite", satellite.to_string())
        }),
        CoreBroadcastFitError::ReferenceTimeNotRepresentable { tow_s, step_s } => {
            binding_error(py_err, "reference_time_not_representable", |detail| {
                detail.set_item("tow_s", tow_s)?;
                detail.set_item("step_s", step_s)
            })
        }
        CoreBroadcastFitError::SourceTimeUndefined {
            time_scale,
            t_j2000_s,
        } => binding_error(py_err, "source_time_undefined", |detail| {
            detail.set_item("time_scale", PyTimeScale::from(time_scale))?;
            detail.set_item("t_j2000_s", t_j2000_s)
        }),
        CoreBroadcastFitError::TooFewSamples { samples, needed } => {
            binding_error(py_err, "too_few_samples", |detail| {
                detail.set_item("samples", samples)?;
                detail.set_item("needed", needed)
            })
        }
        CoreBroadcastFitError::SourceGap {
            satellite,
            t_j2000_s,
        } => binding_error(py_err, "source_gap", |detail| {
            detail.set_item("satellite", satellite.to_string())?;
            detail.set_item("t_j2000_s", t_j2000_s)
        }),
        CoreBroadcastFitError::Source(source_err) => binding_error(py_err, "source", |detail| {
            detail.set_item("source", source_err.to_string())
        }),
        CoreBroadcastFitError::ClockRelativityUnavailable {
            satellite,
            t_j2000_s,
        } => binding_error(py_err, "clock_relativity_unavailable", |detail| {
            detail.set_item("satellite", satellite.to_string())?;
            detail.set_item("t_j2000_s", t_j2000_s)
        }),
        CoreBroadcastFitError::NotElliptical => binding_error(py_err, "not_elliptical", |_| Ok(())),
        CoreBroadcastFitError::RecordState { tk_s, source } => {
            binding_error(py_err, "record_state", |detail| {
                detail.set_item("tk_s", tk_s)?;
                detail.set_item("source", source.to_string())
            })
        }
        CoreBroadcastFitError::DifferenceNotFinite { tk_s } => {
            binding_error(py_err, "difference_not_finite", |detail| {
                detail.set_item("tk_s", tk_s)
            })
        }
        CoreBroadcastFitError::Solver(trf_err) => binding_error(py_err, "solver", |detail| {
            detail.set_item("solver", trf_err.to_string())
        }),
        CoreBroadcastFitError::DidNotConverge { result } => {
            binding_error(py_err, "did_not_converge", |detail| {
                detail.set_item("result", PyBroadcastFit::from(*result))
            })
        }
        CoreBroadcastFitError::NotRepresentable { source, float } => {
            binding_error(py_err, "not_representable", |detail| {
                let q_dict = quantize_detail(detail.py(), source)?;
                detail.set_item("quantize_error", q_dict)?;
                detail.set_item("float", PyBroadcastFitSolution::from(*float))
            })
        }
        _ => binding_error(py_err, "broadcast_fit_error", |_| Ok(())),
    }
}

/// The GPS navigation message whose broadcast parameter set is fitted.
#[pyclass(
    module = "sidereon._sidereon",
    name = "BroadcastFitMessage",
    eq,
    eq_int,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum PyBroadcastFitMessage {
    /// Legacy GPS LNAV message (IS-GPS-200 Tables 20-I and 20-III).
    GPS_LNAV,
    /// Civil GPS CNAV message (IS-GPS-200 Tables 30-I and 30-III).
    GPS_CNAV,
}

impl From<PyBroadcastFitMessage> for BroadcastFitMessage {
    fn from(value: PyBroadcastFitMessage) -> Self {
        match value {
            PyBroadcastFitMessage::GPS_LNAV => Self::GpsLnav,
            PyBroadcastFitMessage::GPS_CNAV => Self::GpsCnav,
        }
    }
}

impl From<BroadcastFitMessage> for PyBroadcastFitMessage {
    fn from(value: BroadcastFitMessage) -> Self {
        match value {
            BroadcastFitMessage::GpsLnav => Self::GPS_LNAV,
            BroadcastFitMessage::GpsCnav => Self::GPS_CNAV,
            _ => Self::GPS_LNAV,
        }
    }
}

#[pymethods]
impl PyBroadcastFitMessage {
    /// Lowercase message label (`"gps_lnav"` or `"gps_cnav"`).
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::GPS_LNAV => "gps_lnav",
            Self::GPS_CNAV => "gps_cnav",
        }
    }

    /// Nominal curve-fit interval in seconds (14400 s for LNAV, 10800 s for CNAV).
    fn nominal_fit_interval_s(&self) -> f64 {
        BroadcastFitMessage::from(*self).nominal_fit_interval_s()
    }

    /// Reference-time scale factor in seconds (16 s for LNAV, 300 s for CNAV).
    fn reference_time_step_s(&self) -> f64 {
        BroadcastFitMessage::from(*self).reference_time_step_s()
    }

    /// Corresponding RINEX `NavMessage` carried by fitted records.
    fn nav_message(&self) -> PyNavMessage {
        BroadcastFitMessage::from(*self).nav_message().into()
    }

    fn __hash__(&self) -> isize {
        *self as isize
    }

    fn __repr__(&self) -> &'static str {
        match self {
            Self::GPS_LNAV => "BroadcastFitMessage.GPS_LNAV",
            Self::GPS_CNAV => "BroadcastFitMessage.GPS_CNAV",
        }
    }
}

/// Configuration for `fit_broadcast_ephemeris` and `broadcast_record_fit_accuracy`.
#[pyclass(
    module = "sidereon._sidereon",
    name = "BroadcastFitOptions",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PyBroadcastFitOptions {
    inner: BroadcastFitOptions,
}

impl From<BroadcastFitOptions> for PyBroadcastFitOptions {
    fn from(inner: BroadcastFitOptions) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBroadcastFitOptions {
    /// Construct fit options, defaulting `fit_interval_s` to the message's nominal interval.
    #[new]
    #[pyo3(signature = (
        message=PyBroadcastFitMessage::GPS_LNAV,
        fit_interval_s=None,
        sample_step_s=None,
        ftol=None,
        xtol=None,
        gtol=None,
        max_nfev=None,
        *,
        subproblem=crate::least_squares::PyTrustRegionSubproblem::default(),
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        message: PyBroadcastFitMessage,
        fit_interval_s: Option<f64>,
        sample_step_s: Option<f64>,
        ftol: Option<f64>,
        xtol: Option<f64>,
        gtol: Option<f64>,
        max_nfev: Option<usize>,
        subproblem: crate::least_squares::PyTrustRegionSubproblem,
    ) -> Self {
        let mut inner =
            BroadcastFitOptions::for_message(message.into()).with_subproblem(subproblem.into());
        if let Some(value) = fit_interval_s {
            inner = inner.with_fit_interval_s(value);
        }
        if let Some(value) = sample_step_s {
            inner = inner.with_sample_step_s(value);
        }
        if let Some(value) = ftol {
            inner = inner.with_ftol(value);
        }
        if let Some(value) = xtol {
            inner = inner.with_xtol(value);
        }
        if let Some(value) = gtol {
            inner = inner.with_gtol(value);
        }
        if let Some(value) = max_nfev {
            inner = inner.with_max_nfev(value);
        }
        Self { inner }
    }

    /// Return the default options for `message` with its nominal curve-fit interval.
    #[staticmethod]
    #[pyo3(signature = (message))]
    fn for_message(message: PyBroadcastFitMessage) -> Self {
        Self {
            inner: BroadcastFitOptions::for_message(message.into()),
        }
    }

    #[getter]
    fn message(&self) -> PyBroadcastFitMessage {
        self.inner.message.into()
    }

    #[getter]
    fn fit_interval_s(&self) -> f64 {
        self.inner.fit_interval_s
    }

    #[getter]
    fn sample_step_s(&self) -> f64 {
        self.inner.sample_step_s
    }

    #[getter]
    fn ftol(&self) -> f64 {
        self.inner.ftol
    }

    #[getter]
    fn xtol(&self) -> f64 {
        self.inner.xtol
    }

    #[getter]
    fn gtol(&self) -> f64 {
        self.inner.gtol
    }

    #[getter]
    fn max_nfev(&self) -> usize {
        self.inner.max_nfev
    }

    /// Method of the trust-region step.
    #[getter]
    fn subproblem(&self) -> crate::least_squares::PyTrustRegionSubproblem {
        self.inner.subproblem.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "BroadcastFitOptions(message={}, fit_interval_s={}, sample_step_s={}, max_nfev={})",
            PyBroadcastFitMessage::from(self.inner.message).__repr__(),
            self.inner.fit_interval_s,
            self.inner.sample_step_s,
            self.inner.max_nfev
        )
    }
}

/// Orbit, clock, and user range error summary of a broadcast parameter set against a source.
#[pyclass(
    module = "sidereon._sidereon",
    name = "BroadcastFitAccuracy",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyBroadcastFitAccuracy {
    inner: BroadcastFitAccuracy,
}

impl From<BroadcastFitAccuracy> for PyBroadcastFitAccuracy {
    fn from(inner: BroadcastFitAccuracy) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBroadcastFitAccuracy {
    #[getter]
    fn position_max_m(&self) -> f64 {
        self.inner.position_max_m
    }

    #[getter]
    fn position_rms_m(&self) -> f64 {
        self.inner.position_rms_m
    }

    #[getter]
    fn orbit_ure_max_m(&self) -> f64 {
        self.inner.orbit_ure_max_m
    }

    #[getter]
    fn orbit_ure_rms_m(&self) -> f64 {
        self.inner.orbit_ure_rms_m
    }

    #[getter]
    fn clock_max_m(&self) -> f64 {
        self.inner.clock_max_m
    }

    #[getter]
    fn clock_rms_m(&self) -> f64 {
        self.inner.clock_rms_m
    }

    #[getter]
    fn ure_max_m(&self) -> f64 {
        self.inner.ure_max_m
    }

    #[getter]
    fn ure_rms_m(&self) -> f64 {
        self.inner.ure_rms_m
    }

    fn __repr__(&self) -> String {
        format!(
            "BroadcastFitAccuracy(position_rms_m={}, clock_rms_m={}, ure_rms_m={})",
            self.inner.position_rms_m, self.inner.clock_rms_m, self.inner.ure_rms_m
        )
    }
}

/// One broadcast parameter set paired with its differences from the source.
#[pyclass(
    module = "sidereon._sidereon",
    name = "BroadcastFitSolution",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyBroadcastFitSolution {
    inner: BroadcastFitSolution,
}

impl From<BroadcastFitSolution> for PyBroadcastFitSolution {
    fn from(inner: BroadcastFitSolution) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBroadcastFitSolution {
    /// Fitted or quantized broadcast record.
    #[getter]
    fn record(&self) -> PyBroadcastRecord {
        self.inner.record.into()
    }

    /// Orbit, clock, and URE differences of `record` against the source.
    #[getter]
    fn accuracy(&self) -> PyBroadcastFitAccuracy {
        self.inner.accuracy.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "BroadcastFitSolution(satellite={:?}, message={:?}, ure_rms_m={})",
            self.inner.record.satellite_id.to_string(),
            self.inner.record.message,
            self.inner.accuracy.ure_rms_m
        )
    }
}

/// Result of `fit_broadcast_ephemeris`, carrying both binary64 and quantized parameter sets.
#[pyclass(module = "sidereon._sidereon", name = "BroadcastFit", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyBroadcastFit {
    inner: BroadcastFit,
}

impl From<BroadcastFit> for PyBroadcastFit {
    fn from(inner: BroadcastFit) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBroadcastFit {
    /// Solution in binary64 precision before broadcast quantization.
    #[getter]
    fn float(&self) -> PyBroadcastFitSolution {
        self.inner.float.into()
    }

    /// Solution with every transmitted ephemeris and clock field quantized to IS-GPS-200 scale factors.
    #[getter]
    fn quantized(&self) -> PyBroadcastFitSolution {
        self.inner.quantized.into()
    }

    /// Number of samples across the fit interval.
    #[getter]
    fn sample_count(&self) -> usize {
        self.inner.sample_count
    }

    /// Trust-region solver termination status (1 gradient, 2 cost, 3 step, 4 cost+step, 0 max_nfev).
    #[getter]
    fn status(&self) -> i32 {
        self.inner.status
    }

    /// Residual evaluations spent by the orbit iteration.
    #[getter]
    fn nfev(&self) -> usize {
        self.inner.nfev
    }

    /// Jacobian evaluations spent by the orbit iteration.
    #[getter]
    fn njev(&self) -> usize {
        self.inner.njev
    }

    /// Final cost (half sum of squared position residuals, m^2).
    #[getter]
    fn cost(&self) -> f64 {
        self.inner.cost
    }

    /// Final gradient infinity norm on the scaled unknowns.
    #[getter]
    fn optimality(&self) -> f64 {
        self.inner.optimality
    }

    fn __repr__(&self) -> String {
        format!(
            "BroadcastFit(sample_count={}, status={}, nfev={}, quantized_ure_rms_m={})",
            self.inner.sample_count,
            self.inner.status,
            self.inner.nfev,
            self.inner.quantized.accuracy.ure_rms_m
        )
    }
}

/// Fit a GPS LNAV or CNAV broadcast ephemeris and clock parameter set to `source` centred on `toe`.
#[pyfunction]
#[pyo3(signature = (source, satellite, toe, options=None))]
fn fit_broadcast_ephemeris(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    satellite: &str,
    toe: &PyGnssWeekTow,
    options: Option<&PyBroadcastFitOptions>,
) -> PyResult<PyBroadcastFit> {
    let sat = parse_sat(satellite)?;
    let opts = options.map(|o| o.inner.clone()).unwrap_or_default();
    with_ephemeris_source(py, source, |src| {
        core_fit_broadcast_ephemeris(src, sat, toe.inner, &opts)
            .map(PyBroadcastFit::from)
            .map_err(broadcast_fit_error)
    })
}

/// Evaluate orbit, clock, and URE differences of a GPS LNAV or CNAV broadcast record against `source`.
#[pyfunction]
#[pyo3(signature = (source, record, options=None))]
fn broadcast_record_fit_accuracy(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    record: &PyBroadcastRecord,
    options: Option<&PyBroadcastFitOptions>,
) -> PyResult<PyBroadcastFitAccuracy> {
    let opts = options.map(|o| o.inner.clone()).unwrap_or_default();
    with_ephemeris_source(py, source, |src| {
        core_broadcast_record_fit_accuracy(src, &record.inner, &opts)
            .map(PyBroadcastFitAccuracy::from)
            .map_err(broadcast_fit_error)
    })
}

/// Quantize a GPS LNAV or CNAV broadcast record to IS-GPS-200 transmitted scale factors.
#[pyfunction]
#[pyo3(signature = (record))]
fn quantize_broadcast_record(record: &PyBroadcastRecord) -> PyResult<PyBroadcastRecord> {
    core_quantize_broadcast_record(&record.inner)
        .map(PyBroadcastRecord::from)
        .map_err(broadcast_quantize_error)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let q_err = py.get_type::<BroadcastQuantizeError>();
    q_err.setattr("detail", py.None())?;
    m.add("BroadcastQuantizeError", q_err)?;
    let f_err = py.get_type::<BroadcastFitError>();
    f_err.setattr("detail", py.None())?;
    m.add("BroadcastFitError", f_err)?;
    m.add("GPS_CNAV_A_REF_M", GPS_CNAV_A_REF_M)?;
    m.add(
        "GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S",
        GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S,
    )?;
    m.add_class::<PyBroadcastFitMessage>()?;
    m.add_class::<PyBroadcastFitOptions>()?;
    m.add_class::<PyBroadcastFitAccuracy>()?;
    m.add_class::<PyBroadcastFitSolution>()?;
    m.add_class::<PyBroadcastFit>()?;
    m.add_function(wrap_pyfunction!(fit_broadcast_ephemeris, m)?)?;
    m.add_function(wrap_pyfunction!(broadcast_record_fit_accuracy, m)?)?;
    m.add_function(wrap_pyfunction!(quantize_broadcast_record, m)?)?;
    Ok(())
}
