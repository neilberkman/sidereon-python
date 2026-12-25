//! Ephemeris binding: the parsed SP3 precise product, arbitrary-epoch
//! position/clock interpolation, per-record state access, and serialization.
//!
//! Marshals SP3 bytes (or a file path) into [`sidereon_core::ephemeris::Sp3`] and
//! exposes its query surface Pythonically: the node epoch axis as J2000 seconds,
//! batched interpolation to numpy `(n, 3)` / `(n,)` arrays, the exact per-record
//! state, the retained clock-only records and header descriptors, and the SP3
//! text writer. No modeling lives here: the interpolation is the engine's
//! `position_at_j2000_seconds` recipe and the writer is `to_sp3_string`, so the
//! numbers and bytes are exactly what `sidereon-core` produces, and a product
//! the writer refuses raises `Sp3WriteError` with the core refusal as its
//! typed `detail`. The per-query loop runs inside Rust, one FFI crossing per
//! call.

use std::path::PathBuf;
use std::sync::Arc;

use numpy::{PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::{PyIndexError, PyKeyError, PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyByteArray, PyBytes, PyDict, PyList, PyModule};

use sidereon_core::astro::time::{Instant, JulianDateSplit};
use sidereon_core::constants::J2000_JD;
use sidereon_core::data::ProductDate;
use sidereon_core::ephemeris::{
    align_clock_reference as core_align_clock_reference,
    clock_reference_offset as core_clock_reference_offset,
    observable_states_at_j2000_s as core_observable_states_at_j2000_s,
    observable_states_at_shared_j2000_s as core_observable_states_at_shared_j2000_s,
    parse_exact_sp3 as core_parse_exact_sp3, sample as core_sample,
    validate_exact_sp3 as core_validate_exact_sp3, ClockReferenceOffset, EphemerisSampleRow,
    EphemerisSampleStatus, ExactSp3Coverage, ExactSp3Request, ExactSp3ValidationError,
    MmapPreciseEphemerisInterpolant, ObservableEphemerisSource, ObservableStateBatch,
    ObservableStateElementStatus, ObservablesError, PreciseEphemerisAccuracySample,
    PreciseEphemerisInterpolant, PreciseEphemerisSample, PreciseEphemerisSamples,
    PreciseEphemerisStateSample, PreciseInterpolantError, PreciseInterpolantStoreError,
    PreciseSamplesError as CorePreciseSamplesError, Sp3, Sp3AccuracyCodeGroup,
    Sp3AccuracyRoundingPolicy, Sp3AccuracyRoundingReport, Sp3AccuracyValue, Sp3ClockRecord,
    Sp3DataType, Sp3DetailedRoundingReport, Sp3Header, Sp3PositionClockAccuracy,
    Sp3RawRecordAccuracy, Sp3RecordAccuracy, Sp3RoundingReport, Sp3VelocityAccuracy, Sp3Version,
    Sp3WriteError, OBSERVABLE_STATE_MISSING_POSITION_ECEF_M,
};
use sidereon_core::ephemeris::{
    assess_continuity, CellSelection, ContinuityDefect, ContinuityOptions, ContinuityOptionsError,
    ContinuityReport, EpochWindow, MergeCombine, MergeContinuityReport, MergeContinuityViolation,
    OrbitClass, Sp3InterpolationOptions, SpeedBound, StencilExtent, UntestedContinuitySample,
    UntestedSampleReason, UnusableSampleReason, WindowContinuityDecision, WindowContinuityVerdict,
};
use sidereon_core::positioning::{
    ClockRelativity as CoreClockRelativity, EphemerisSource, RinexSppAssemblySource,
};
use sidereon_core::DigestProvenance;
use sidereon_core::Error as CoreError;
use sidereon_core::GnssSatelliteId;

use crate::core_error_detail::{
    attach_core_error_detail, attach_observables_error_detail, observables_error_detail,
};
use crate::exact_time::{PyExactEpochQuery, PyRtklibEpoch};
use crate::frames::PyTimeScale;
use crate::gil::{detached, detached_if, PyErrExt, LONG_TEXT};
use crate::marshal::{rows3_to_array, PyGnssSystem};
use crate::products::{continuity_cell_role, PySp3Coverage, PySp3OrbitResidualTolerance};
use crate::rinex::PyBroadcastEphemeris;
use crate::rinex_clock::PyClockInstant;
use crate::time_convert::split_epoch_j2000_seconds;
use crate::{
    np_array, parse_claimed_checksum64, sp3_write_error_type, to_solve_err, to_sp3_err,
    AccuracySamplesMismatchError, InvalidAccuracyValueError,
    PreciseInterpolantArtifactCorruptError, PreciseInterpolantArtifactError,
    PreciseInterpolantArtifactTruncatedError, PreciseSamplesError,
};

/// A parsed SP3 precise-ephemeris product.
///
/// Construct with [`load_sp3`]. Query satellite states by epoch
/// ([`Sp3.interpolate`] for arbitrary epochs, [`Sp3.state`] for the exact parsed
/// records, [`Sp3.clock_record`] for a clock kept beside a missing orbit), read
/// the node epoch grid with [`Sp3.epochs_j2000_seconds`] and the header with
/// [`Sp3.header`], and serialize back to SP3 text with [`Sp3.to_sp3_string`].
/// Also passed to the solve functions as the ephemeris source. Wraps
/// [`sidereon_core::ephemeris::Sp3`] unchanged.
#[pyclass(module = "sidereon._sidereon", name = "Sp3")]
pub struct PySp3 {
    pub(crate) inner: Sp3,
}

#[pyclass(module = "sidereon._sidereon", name = "EphemerisQueryState")]
#[derive(Clone, Copy)]
pub struct PyEphemerisQueryState {
    position_m: [f64; 3],
    clock_s: f64,
    group_delay_s: Option<f64>,
    degraded_reason: Option<&'static str>,
}

#[pymethods]
impl PyEphemerisQueryState {
    #[getter]
    fn position_ecef_m(&self) -> [f64; 3] {
        self.position_m
    }

    #[getter]
    fn clock_s(&self) -> f64 {
        self.clock_s
    }

    #[getter]
    fn group_delay_s(&self) -> Option<f64> {
        self.group_delay_s
    }

    #[getter]
    fn degraded_reason(&self) -> Option<&'static str> {
        self.degraded_reason
    }
}

#[pyclass(
    module = "sidereon._sidereon",
    name = "PositionOptionalClock",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyPositionOptionalClock {
    position_m: [f64; 3],
    clock_s: Option<f64>,
    degraded_reason: Option<&'static str>,
}

#[pymethods]
impl PyPositionOptionalClock {
    #[getter]
    fn position_ecef_m(&self) -> [f64; 3] {
        self.position_m
    }

    #[getter]
    fn clock_s(&self) -> Option<f64> {
        self.clock_s
    }

    #[getter]
    fn degraded_reason(&self) -> Option<&'static str> {
        self.degraded_reason
    }

    fn __repr__(&self) -> String {
        format!(
            "PositionOptionalClock(position_ecef_m={:?}, clock_s={:?}, degraded_reason={:?})",
            self.position_m, self.clock_s, self.degraded_reason
        )
    }
}

#[pyclass(module = "sidereon._sidereon", name = "ClockRelativity")]
#[derive(Clone, Copy)]
pub struct PyClockRelativity {
    inner: CoreClockRelativity,
}

#[pymethods]
impl PyClockRelativity {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            CoreClockRelativity::NotApplicable => "not_applicable",
            CoreClockRelativity::Term(_) => "term",
            CoreClockRelativity::Unavailable => "unavailable",
        }
    }

    #[getter]
    fn term_s(&self) -> Option<f64> {
        self.inner.term()
    }
}

pub(crate) fn source_state_at_epoch_query<Source: EphemerisSource + ?Sized>(
    source: &Source,
    satellite_id: &str,
    epoch: &PyExactEpochQuery,
    selection_epoch: &PyExactEpochQuery,
) -> PyResult<Option<PyEphemerisQueryState>> {
    let satellite = parse_sat(satellite_id)?;
    source
        .try_position_clock_group_delay_selected_at_epoch_query(
            satellite,
            &epoch.inner,
            &selection_epoch.inner,
        )
        .map(|state| {
            state.map(|state| PyEphemerisQueryState {
                position_m: state.value.0,
                clock_s: state.value.1,
                group_delay_s: state.value.2,
                degraded_reason: state.degraded.map(crate::degrade_reason_label),
            })
        })
        .map_err(ephemeris_source_query_error)
}

pub(crate) fn source_transmit_clock_at_epoch_query<Source: EphemerisSource + ?Sized>(
    source: &Source,
    satellite_id: &str,
    epoch: &PyExactEpochQuery,
    selection_epoch: &PyExactEpochQuery,
) -> PyResult<Option<(f64, Option<&'static str>)>> {
    let satellite = parse_sat(satellite_id)?;
    source
        .try_transmit_epoch_clock_at_epoch_query(satellite, &epoch.inner, &selection_epoch.inner)
        .map(|clock| {
            clock.map(|clock| (clock.value, clock.degraded.map(crate::degrade_reason_label)))
        })
        .map_err(ephemeris_source_query_error)
}

pub(crate) fn source_variance_at_epoch_query<Source: EphemerisSource + ?Sized>(
    source: &Source,
    satellite_id: &str,
    state_epoch: &PyExactEpochQuery,
    selection_epoch: &PyExactEpochQuery,
) -> PyResult<f64> {
    let satellite = parse_sat(satellite_id)?;
    Ok(source.ephemeris_variance_at_epoch_query(
        satellite,
        &state_epoch.inner,
        &selection_epoch.inner,
    ))
}

pub(crate) fn source_clock_relativity_at_epoch_query<Source: EphemerisSource + ?Sized>(
    source: &Source,
    satellite_id: &str,
    epoch: &PyExactEpochQuery,
    position_ecef_m: [f64; 3],
) -> PyResult<PyClockRelativity> {
    let satellite = parse_sat(satellite_id)?;
    Ok(PyClockRelativity {
        inner: source.clock_relativity_for_state_at_epoch_query(
            satellite,
            &epoch.inner,
            position_ecef_m,
        ),
    })
}

pub(crate) fn source_query_time_scale<Source: EphemerisSource + ?Sized>(
    source: &Source,
) -> Option<PyTimeScale> {
    source.query_time_scale().map(Into::into)
}

pub(crate) fn source_position_optional_clock_selected_at_j2000_s<
    Source: EphemerisSource + ?Sized,
>(
    source: &Source,
    satellite_id: &str,
    t_j2000_s: f64,
    selection_j2000_s: Option<f64>,
) -> PyResult<Option<PyPositionOptionalClock>> {
    let satellite = parse_sat(satellite_id)?;
    let selection = selection_j2000_s.unwrap_or(t_j2000_s);
    source
        .try_position_optional_clock_selected_at_j2000_s(satellite, t_j2000_s, selection)
        .map(|state| {
            state.map(|state| PyPositionOptionalClock {
                position_m: state.value.0,
                clock_s: state.value.1,
                degraded_reason: state.degraded.map(crate::degrade_reason_label),
            })
        })
        .map_err(ephemeris_source_query_error)
}

pub(crate) fn source_velocity_selected_at_epoch_query<
    Source: ObservableEphemerisSource + ?Sized,
>(
    source: &Source,
    satellite_id: &str,
    epoch: &PyExactEpochQuery,
    selection_j2000_s: f64,
) -> PyResult<[f64; 3]> {
    let satellite = parse_sat(satellite_id)?;
    source
        .velocity_selected_at_epoch_query(satellite, &epoch.inner, selection_j2000_s)
        .map_err(observable_state_batch_error)
}

pub(crate) fn ephemeris_source_query_error(error: sidereon_core::Error) -> PyErr {
    let python_error = match &error {
        sidereon_core::Error::Ut1OutsideCoverage(reason) => {
            crate::ut1_outside_coverage_err("ephemeris source query", *reason)
        }
        _ => to_solve_err(error.clone()),
    };
    attach_core_error_detail(python_error, &error)
}

#[pyclass(module = "sidereon._sidereon", name = "Sp3AccuracyValue")]
#[derive(Clone)]
pub struct PySp3AccuracyValue {
    kind: String,
    value: Option<f64>,
}

impl From<Sp3AccuracyValue> for PySp3AccuracyValue {
    fn from(value: Sp3AccuracyValue) -> Self {
        match value {
            Sp3AccuracyValue::Known(number) => Self {
                kind: "known".to_owned(),
                value: Some(number),
            },
            Sp3AccuracyValue::Unknown => Self {
                kind: "unknown".to_owned(),
                value: None,
            },
            Sp3AccuracyValue::TooLarge => Self {
                kind: "too_large".to_owned(),
                value: None,
            },
            Sp3AccuracyValue::InvalidBase => Self {
                kind: "invalid_base".to_owned(),
                value: None,
            },
            Sp3AccuracyValue::Overflow => Self {
                kind: "overflow".to_owned(),
                value: None,
            },
            other => Self {
                kind: format!("other:{other:?}"),
                value: None,
            },
        }
    }
}

impl PySp3AccuracyValue {
    fn to_core(&self) -> PyResult<Sp3AccuracyValue> {
        match (self.kind.as_str(), self.value) {
            ("known", Some(value)) if value.is_finite() && value >= 0.0 => {
                Ok(Sp3AccuracyValue::Known(value))
            }
            ("known", _) => Err(PyValueError::new_err(
                "known accuracy must be finite and non-negative",
            )),
            ("unknown", None) => Ok(Sp3AccuracyValue::Unknown),
            ("too_large", None) => Ok(Sp3AccuracyValue::TooLarge),
            ("invalid_base", None) => Ok(Sp3AccuracyValue::InvalidBase),
            ("overflow", None) => Ok(Sp3AccuracyValue::Overflow),
            _ => Err(PyValueError::new_err("invalid accuracy outcome")),
        }
    }
}

#[pymethods]
impl PySp3AccuracyValue {
    #[staticmethod]
    fn known(value: f64) -> PyResult<Self> {
        if !value.is_finite() || value < 0.0 {
            return Err(PyValueError::new_err(
                "known accuracy must be finite and non-negative",
            ));
        }
        Ok(Self {
            kind: "known".to_owned(),
            value: Some(value),
        })
    }

    #[staticmethod]
    fn unknown() -> Self {
        Self {
            kind: "unknown".to_owned(),
            value: None,
        }
    }

    #[staticmethod]
    fn too_large() -> Self {
        Self {
            kind: "too_large".to_owned(),
            value: None,
        }
    }

    #[staticmethod]
    fn invalid_base() -> Self {
        Self {
            kind: "invalid_base".to_owned(),
            value: None,
        }
    }

    #[staticmethod]
    fn overflow() -> Self {
        Self {
            kind: "overflow".to_owned(),
            value: None,
        }
    }

    #[getter]
    fn kind(&self) -> String {
        self.kind.clone()
    }

    #[getter]
    fn value(&self) -> Option<f64> {
        self.value
    }

    fn variance(&self) -> Self {
        self.to_core()
            .map(Sp3AccuracyValue::variance)
            .unwrap_or(Sp3AccuracyValue::Overflow)
            .into()
    }

    fn __repr__(&self) -> String {
        match self.value {
            Some(value) => format!("Sp3AccuracyValue(kind={:?}, value={value})", self.kind),
            None => format!("Sp3AccuracyValue(kind={:?})", self.kind),
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "Sp3AccuracyCodeGroup")]
#[derive(Clone, Copy)]
pub struct PySp3AccuracyCodeGroup {
    inner: Sp3AccuracyCodeGroup,
}

impl From<Sp3AccuracyCodeGroup> for PySp3AccuracyCodeGroup {
    fn from(inner: Sp3AccuracyCodeGroup) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySp3AccuracyCodeGroup {
    #[getter]
    fn axis_exponents(&self) -> [Option<i16>; 3] {
        self.inner.axis_exponents
    }
    #[getter]
    fn clock_exponent(&self) -> Option<i16> {
        self.inner.clock_exponent
    }
    #[getter]
    fn position_velocity_base(&self) -> Option<f64> {
        self.inner.position_velocity_base
    }
    #[getter]
    fn clock_rate_base(&self) -> Option<f64> {
        self.inner.clock_rate_base
    }
}

#[pyclass(module = "sidereon._sidereon", name = "Sp3RawRecordAccuracy")]
#[derive(Clone, Copy)]
pub struct PySp3RawRecordAccuracy {
    inner: Sp3RawRecordAccuracy,
}

impl From<Sp3RawRecordAccuracy> for PySp3RawRecordAccuracy {
    fn from(inner: Sp3RawRecordAccuracy) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySp3RawRecordAccuracy {
    #[getter]
    fn p(&self) -> Option<PySp3AccuracyCodeGroup> {
        self.inner.p.map(Into::into)
    }
    #[getter]
    fn v(&self) -> Option<PySp3AccuracyCodeGroup> {
        self.inner.v.map(Into::into)
    }
}

#[pyclass(module = "sidereon._sidereon", name = "Sp3PositionClockAccuracy")]
#[derive(Clone, Copy)]
pub struct PySp3PositionClockAccuracy {
    inner: Sp3PositionClockAccuracy,
}

impl From<Sp3PositionClockAccuracy> for PySp3PositionClockAccuracy {
    fn from(inner: Sp3PositionClockAccuracy) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySp3PositionClockAccuracy {
    #[getter]
    fn position_sigma_m(&self) -> [PySp3AccuracyValue; 3] {
        self.inner.position_sigma_m.map(Into::into)
    }
    #[getter]
    fn clock_sigma_m(&self) -> PySp3AccuracyValue {
        self.inner.clock_sigma_m.into()
    }
    fn position_variance_m2(&self) -> [PySp3AccuracyValue; 3] {
        self.inner.position_variance_m2().map(Into::into)
    }
    fn clock_variance_m2(&self) -> PySp3AccuracyValue {
        self.inner.clock_variance_m2().into()
    }
}

#[pyclass(module = "sidereon._sidereon", name = "Sp3VelocityAccuracy")]
#[derive(Clone, Copy)]
pub struct PySp3VelocityAccuracy {
    inner: Sp3VelocityAccuracy,
}

impl From<Sp3VelocityAccuracy> for PySp3VelocityAccuracy {
    fn from(inner: Sp3VelocityAccuracy) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySp3VelocityAccuracy {
    #[getter]
    fn velocity_sigma_m_s(&self) -> [PySp3AccuracyValue; 3] {
        self.inner.velocity_sigma_m_s.map(Into::into)
    }
    #[getter]
    fn clock_rate_sigma_m_s(&self) -> PySp3AccuracyValue {
        self.inner.clock_rate_sigma_m_s.into()
    }
    fn velocity_variance_m2_s2(&self) -> [PySp3AccuracyValue; 3] {
        self.inner.velocity_variance_m2_s2().map(Into::into)
    }
    fn clock_rate_variance_m2_s2(&self) -> PySp3AccuracyValue {
        self.inner.clock_rate_variance_m2_s2().into()
    }
}

#[pyclass(module = "sidereon._sidereon", name = "Sp3RecordAccuracy")]
#[derive(Clone, Copy)]
pub struct PySp3RecordAccuracy {
    inner: Sp3RecordAccuracy,
}

impl From<Sp3RecordAccuracy> for PySp3RecordAccuracy {
    fn from(inner: Sp3RecordAccuracy) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySp3RecordAccuracy {
    #[getter]
    fn p(&self) -> Option<PySp3PositionClockAccuracy> {
        self.inner.p.map(Into::into)
    }
    #[getter]
    fn v(&self) -> Option<PySp3VelocityAccuracy> {
        self.inner.v.map(Into::into)
    }
}

#[pyclass(module = "sidereon._sidereon", name = "PreciseEphemerisAccuracySample")]
#[derive(Clone, Copy)]
pub struct PyPreciseEphemerisAccuracySample {
    inner: PreciseEphemerisAccuracySample,
    scalar_epoch_seconds: Option<f64>,
}

impl From<PreciseEphemerisAccuracySample> for PyPreciseEphemerisAccuracySample {
    fn from(inner: PreciseEphemerisAccuracySample) -> Self {
        Self {
            inner,
            scalar_epoch_seconds: None,
        }
    }
}

impl PyPreciseEphemerisAccuracySample {
    fn to_core(self) -> PreciseEphemerisAccuracySample {
        self.inner
    }
}

#[pymethods]
impl PyPreciseEphemerisAccuracySample {
    #[staticmethod]
    #[pyo3(signature = (satellite, epoch_j2000_seconds, position_variance_m2, clock_variance_m2, *, time_scale=PyTimeScale::GPST))]
    fn new(
        py: Python<'_>,
        satellite: &str,
        epoch_j2000_seconds: f64,
        position_variance_m2: Vec<Py<PySp3AccuracyValue>>,
        clock_variance_m2: Py<PySp3AccuracyValue>,
        time_scale: PyTimeScale,
    ) -> PyResult<Self> {
        if position_variance_m2.len() != 3 {
            return Err(PyValueError::new_err(
                "position_variance_m2 must contain three components",
            ));
        }
        let mut variances = [Sp3AccuracyValue::Unknown; 3];
        for (axis_index, variance) in position_variance_m2.iter().enumerate() {
            variances[axis_index] = variance.borrow(py).to_core()?;
        }
        let inner = PreciseEphemerisAccuracySample::new(
            parse_sat(satellite)?,
            instant_from_j2000_seconds(epoch_j2000_seconds, time_scale.into())?,
            variances,
            clock_variance_m2.borrow(py).to_core()?,
        );
        Ok(Self {
            inner,
            scalar_epoch_seconds: Some(epoch_j2000_seconds),
        })
    }

    #[staticmethod]
    fn from_instant(
        py: Python<'_>,
        satellite: &str,
        epoch: &PyClockInstant,
        position_variance_m2: Vec<Py<PySp3AccuracyValue>>,
        clock_variance_m2: Py<PySp3AccuracyValue>,
    ) -> PyResult<Self> {
        if position_variance_m2.len() != 3 {
            return Err(PyValueError::new_err(
                "position_variance_m2 must contain three components",
            ));
        }
        let mut variances = [Sp3AccuracyValue::Unknown; 3];
        for (axis_index, variance) in position_variance_m2.iter().enumerate() {
            variances[axis_index] = variance.borrow(py).to_core()?;
        }
        let inner = PreciseEphemerisAccuracySample::new(
            parse_sat(satellite)?,
            epoch.to_core(),
            variances,
            clock_variance_m2.borrow(py).to_core()?,
        );
        Ok(Self {
            inner,
            scalar_epoch_seconds: epoch.scalar_epoch_seconds(),
        })
    }

    #[getter]
    fn satellite(&self) -> String {
        self.inner.sat.to_string()
    }
    #[getter]
    fn epoch_j2000_seconds(&self) -> f64 {
        self.scalar_epoch_seconds
            .or_else(|| split_epoch_j2000_seconds(self.inner.epoch))
            .unwrap_or(f64::NAN)
    }
    #[getter]
    fn epoch(&self) -> PyClockInstant {
        PyClockInstant::from_core_with_scalar_epoch(self.inner.epoch, self.scalar_epoch_seconds)
    }
    #[getter]
    fn time_scale(&self) -> PyTimeScale {
        self.inner.epoch.scale.into()
    }
    #[getter]
    fn position_variance_m2(&self) -> [PySp3AccuracyValue; 3] {
        self.inner.position_variance_m2.map(Into::into)
    }
    #[getter]
    fn clock_variance_m2(&self) -> PySp3AccuracyValue {
        self.inner.clock_variance_m2.into()
    }
}

/// Prediction status aggregated over every satellite record at one SP3 epoch.
#[pyclass(module = "sidereon._sidereon", name = "Sp3EpochPrediction")]
#[derive(Clone)]
pub struct PySp3EpochPrediction {
    epoch_j2000_seconds: f64,
    orbit_predicted_satellites: Vec<String>,
    clock_predicted_satellites: Vec<String>,
}

#[pymethods]
impl PySp3EpochPrediction {
    #[getter]
    fn epoch_j2000_seconds(&self) -> f64 {
        self.epoch_j2000_seconds
    }

    #[getter]
    fn observed(&self) -> bool {
        self.orbit_predicted_satellites.is_empty() && self.clock_predicted_satellites.is_empty()
    }

    #[getter]
    fn orbit_predicted_satellites(&self) -> Vec<String> {
        self.orbit_predicted_satellites.clone()
    }

    #[getter]
    fn clock_predicted_satellites(&self) -> Vec<String> {
        self.clock_predicted_satellites.clone()
    }
}

/// Product-wide prediction metadata derived from SP3 record flags.
#[pyclass(module = "sidereon._sidereon", name = "Sp3PredictionSummary")]
#[derive(Clone)]
pub struct PySp3PredictionSummary {
    epochs: Vec<PySp3EpochPrediction>,
    observed_through_j2000_seconds: Option<f64>,
}

#[pymethods]
impl PySp3PredictionSummary {
    #[getter]
    fn epochs(&self) -> Vec<PySp3EpochPrediction> {
        self.epochs.clone()
    }

    #[getter]
    fn observed_through_j2000_seconds(&self) -> Option<f64> {
        self.observed_through_j2000_seconds
    }
}

impl PySp3 {
    /// Wrap an owned core product, for the staleness selection layer which hands
    /// back the selected (present or nearest-prior) product.
    pub(crate) fn from_sp3(inner: Sp3) -> Self {
        Self { inner }
    }
}

/// Parse a satellite token (e.g. `"G01"`) into a typed id, raising `ValueError`
/// on a malformed token (bad input, never a domain error).
pub(crate) fn parse_sat(token: &str) -> PyResult<GnssSatelliteId> {
    token
        .parse::<GnssSatelliteId>()
        .map_err(|e| PyValueError::new_err(format!("invalid satellite token {token:?}: {e}")))
}

fn precise_interpolant_error(py: Python<'_>, error: PreciseInterpolantError) -> PyErr {
    match error {
        PreciseInterpolantError::Samples(error) => precise_samples_error(py, error),
    }
}

fn precise_samples_error(py: Python<'_>, error: CorePreciseSamplesError) -> PyErr {
    let (error_type, kind, satellite) = match &error {
        CorePreciseSamplesError::Empty => (py.get_type::<PreciseSamplesError>(), "empty", None),
        CorePreciseSamplesError::SingleSampleSatellite(satellite) => (
            py.get_type::<PreciseSamplesError>(),
            "single_sample_satellite",
            Some(satellite.to_string()),
        ),
        CorePreciseSamplesError::NonMonotonicEpochs(satellite) => (
            py.get_type::<PreciseSamplesError>(),
            "non_monotonic_epochs",
            Some(satellite.to_string()),
        ),
        CorePreciseSamplesError::MixedTimeScales => (
            py.get_type::<PreciseSamplesError>(),
            "mixed_time_scales",
            None,
        ),
        CorePreciseSamplesError::EpochNotRepresentable(satellite) => (
            py.get_type::<PreciseSamplesError>(),
            "epoch_not_representable",
            Some(satellite.to_string()),
        ),
        CorePreciseSamplesError::NonFiniteSample(satellite) => (
            py.get_type::<PreciseSamplesError>(),
            "non_finite_sample",
            Some(satellite.to_string()),
        ),
        CorePreciseSamplesError::AccuracySamplesMismatch => (
            py.get_type::<AccuracySamplesMismatchError>(),
            "accuracy_samples_mismatch",
            None,
        ),
        CorePreciseSamplesError::InvalidAccuracyValue(satellite) => (
            py.get_type::<InvalidAccuracyValueError>(),
            "invalid_accuracy_value",
            Some(satellite.to_string()),
        ),
        _ => (py.get_type::<PreciseSamplesError>(), "unknown", None),
    };
    let python_error = PyErr::from_type(error_type, error.to_string());
    let value = python_error.exception(py);
    if let Err(set_error) = value.setattr("kind", kind) {
        return set_error;
    }
    if let Err(set_error) = value.setattr("satellite", satellite) {
        return set_error;
    }
    python_error
}

/// The `orbit_class` argument of the continuity calls: omitted (the GNSS MEO
/// class), `None` (speed gate off), or a class name.
#[derive(Clone, Debug)]
pub(crate) enum OrbitClassArgument {
    Omitted,
    Disabled,
    Named(String),
}

impl<'py> FromPyObject<'py> for OrbitClassArgument {
    fn extract_bound(value: &Bound<'py, PyAny>) -> PyResult<Self> {
        if value.is_none() {
            Ok(Self::Disabled)
        } else {
            value.extract::<String>().map(Self::Named)
        }
    }
}

impl OrbitClassArgument {
    /// The class name the speed gate uses, `None` when the gate is off.
    pub(crate) fn class_name(&self) -> Option<&str> {
        match self {
            Self::Omitted => Some("meo_gnss"),
            Self::Disabled => None,
            Self::Named(name) => Some(name),
        }
    }
}

/// The `orbit_residual_tolerance` argument of the continuity calls: omitted
/// (the engine default unless a flat tolerance is stated), `None` (off), or the
/// tolerance.
#[derive(Clone, Debug)]
pub(crate) enum OrbitResidualArgument {
    Omitted,
    Disabled,
    Stated(PySp3OrbitResidualTolerance),
}

impl<'py> FromPyObject<'py> for OrbitResidualArgument {
    fn extract_bound(value: &Bound<'py, PyAny>) -> PyResult<Self> {
        if value.is_none() {
            Ok(Self::Disabled)
        } else {
            value.extract().map(Self::Stated)
        }
    }
}

/// The speed bound of the continuity calls: an explicit earth-fixed bound
/// (`max_speed_m_s`, refused together with an `orbit_class` argument), the
/// bound of the named orbit class, or none.
fn continuity_speed_bound(
    orbit_class: &OrbitClassArgument,
    max_speed_m_s: Option<f64>,
) -> PyResult<Option<SpeedBound>> {
    if let Some(bound_m_s) = max_speed_m_s {
        if !matches!(orbit_class, OrbitClassArgument::Omitted) {
            return Err(PyValueError::new_err(
                "pass either orbit_class or max_speed_m_s, not both",
            ));
        }
        return Ok(Some(SpeedBound::ExplicitMaxSpeed(bound_m_s)));
    }
    match orbit_class.class_name() {
        None => Ok(None),
        Some("meo_gnss") => Ok(Some(SpeedBound::OrbitClass(OrbitClass::MeoGnss))),
        Some("geosynchronous") => Ok(Some(SpeedBound::OrbitClass(OrbitClass::Geosynchronous))),
        Some("leo") => Ok(Some(SpeedBound::OrbitClass(OrbitClass::Leo))),
        Some(other) => Err(PyValueError::new_err(format!(
            "unknown orbit class: {other}"
        ))),
    }
}

pub(crate) fn continuity_options(
    py: Python<'_>,
    orbit_class: &OrbitClassArgument,
    max_speed_m_s: Option<f64>,
    residual_tolerance_m: Option<f64>,
    orbit_residual_tolerance: OrbitResidualArgument,
    gap_threshold_factor: Option<f64>,
) -> PyResult<ContinuityOptions> {
    let speed_bound = continuity_speed_bound(orbit_class, max_speed_m_s)?;
    let mut options = ContinuityOptions::new(speed_bound, residual_tolerance_m)
        .map_err(|error| continuity_options_error(py, error))?;
    options.orbit_residual_tolerance = match (orbit_residual_tolerance, residual_tolerance_m) {
        (OrbitResidualArgument::Stated(_), Some(_)) => {
            return Err(PyValueError::new_err(
                "pass either residual_tolerance_m or orbit_residual_tolerance, not both",
            ))
        }
        (OrbitResidualArgument::Stated(tolerance), None) => Some(tolerance.inner),
        (OrbitResidualArgument::Omitted, None) => {
            ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss).orbit_residual_tolerance
        }
        (OrbitResidualArgument::Omitted, Some(_)) | (OrbitResidualArgument::Disabled, _) => None,
    };
    options
        .validate()
        .map_err(|error| continuity_options_error(py, error))?;
    if let Some(factor) = gap_threshold_factor {
        let interpolation = Sp3InterpolationOptions::new(factor)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        options = options.with_interpolation_options(interpolation);
    }
    Ok(options)
}

pub(crate) fn continuity_options_error(py: Python<'_>, error: ContinuityOptionsError) -> PyErr {
    let python_error = PyValueError::new_err(error.to_string());
    let value = python_error.exception(py);
    let _ = value.setattr("kind", "continuity_options");
    let _ = value.setattr("field", error.field);
    // A string retains NaN/infinity without introducing non-JSON numeric values.
    let _ = value.setattr("value", format!("{:?}", error.value));
    let _ = value.setattr("reason", format!("{:?}", error.reason));
    python_error
}

/// `options` with another gap threshold factor.
fn with_gap_factor(
    options: Sp3InterpolationOptions,
    gap_threshold_factor: f64,
) -> PyResult<Sp3InterpolationOptions> {
    Sp3InterpolationOptions::new(gap_threshold_factor)
        .map(|changed| changed.with_extrapolate(options.extrapolate()))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

fn continuity_defect_to_dict<'py>(
    py: Python<'py>,
    defect: &ContinuityDefect,
) -> PyResult<Bound<'py, PyDict>> {
    let entry = PyDict::new(py);
    let (kind, from_s, to_s, magnitude, bound) = match defect {
        ContinuityDefect::DuplicateEpoch {
            epoch_j2000_s,
            occurrences,
            ..
        } => (
            "duplicate_epoch",
            Some(*epoch_j2000_s),
            Some(*epoch_j2000_s),
            Some(*occurrences as f64),
            None,
        ),
        ContinuityDefect::SingleSampleSeries { .. } => {
            ("single_sample_series", None, None, None, None)
        }
        ContinuityDefect::UnusableSample { epoch_j2000_s, .. } => (
            "unusable_sample",
            *epoch_j2000_s,
            *epoch_j2000_s,
            None,
            None,
        ),
        ContinuityDefect::SpeedBound {
            from_j2000_s,
            to_j2000_s,
            implied_speed_m_s,
            bound_m_s,
            ..
        } => (
            "speed_bound",
            Some(*from_j2000_s),
            Some(*to_j2000_s),
            Some(*implied_speed_m_s),
            Some(*bound_m_s),
        ),
        ContinuityDefect::HoldOutResidual {
            preceding_j2000_s,
            epoch_j2000_s,
            residual_m,
            tolerance_m,
            ..
        } => (
            "hold_out_residual",
            Some(*preceding_j2000_s),
            Some(*epoch_j2000_s),
            Some(*residual_m),
            Some(*tolerance_m),
        ),
    };
    entry.set_item("kind", kind)?;
    entry.set_item("satellite", defect.satellite().to_string())?;
    entry.set_item("from_j2000_s", from_s)?;
    entry.set_item("to_j2000_s", to_s)?;
    entry.set_item("magnitude", magnitude)?;
    entry.set_item("bound", bound)?;
    // Every field of the variant under its core name, beside the flattened
    // summary above, so the dict loses nothing the defect states.
    match defect {
        ContinuityDefect::DuplicateEpoch {
            epoch_j2000_s,
            occurrences,
            ..
        } => {
            entry.set_item("epoch_j2000_s", *epoch_j2000_s)?;
            entry.set_item("occurrences", *occurrences)?;
        }
        ContinuityDefect::SingleSampleSeries { .. } => {}
        ContinuityDefect::UnusableSample {
            sample_index,
            epoch_j2000_s,
            reason,
            ..
        } => {
            entry.set_item("sample_index", *sample_index)?;
            entry.set_item("epoch_j2000_s", *epoch_j2000_s)?;
            entry.set_item(
                "reason",
                match reason {
                    UnusableSampleReason::EpochNotPlaced => "epoch_not_placed",
                    UnusableSampleReason::NonFinitePosition => "non_finite_position",
                    _ => "unknown",
                },
            )?;
        }
        ContinuityDefect::SpeedBound {
            interval_s,
            displacement_m,
            implied_speed_m_s,
            bound_m_s,
            ..
        } => {
            entry.set_item("interval_s", *interval_s)?;
            entry.set_item("displacement_m", *displacement_m)?;
            entry.set_item("implied_speed_m_s", *implied_speed_m_s)?;
            entry.set_item("bound_m_s", *bound_m_s)?;
        }
        ContinuityDefect::HoldOutResidual {
            epoch_j2000_s,
            preceding_j2000_s,
            residual_m,
            tolerance_m,
            node_epochs_j2000_s,
            ..
        } => {
            entry.set_item("epoch_j2000_s", *epoch_j2000_s)?;
            entry.set_item("preceding_j2000_s", *preceding_j2000_s)?;
            entry.set_item("residual_m", *residual_m)?;
            entry.set_item("tolerance_m", *tolerance_m)?;
            entry.set_item("node_epochs_j2000_s", node_epochs_j2000_s.clone())?;
        }
    }
    Ok(entry)
}

fn cell_selection_to_dict<'py>(
    py: Python<'py>,
    selection: &CellSelection,
) -> PyResult<Bound<'py, PyDict>> {
    let entry = PyDict::new(py);
    let (kind, rule) = match selection {
        CellSelection::SingleSource { .. } => ("single_source", None),
        CellSelection::Precedence { .. } => ("precedence", None),
        CellSelection::Combined { rule, .. } => (
            "combined",
            Some(match rule {
                MergeCombine::Mean => "mean",
                MergeCombine::Median => "median",
                MergeCombine::Precedence => "precedence",
            }),
        ),
    };
    entry.set_item("kind", kind)?;
    entry.set_item("selected_source", selection.selected_source())?;
    entry.set_item("members", selection.members())?;
    entry.set_item("rule", rule)?;
    Ok(entry)
}

fn continuity_defects_to_list<'py, 'a>(
    py: Python<'py>,
    defects: impl IntoIterator<Item = &'a ContinuityDefect>,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for defect in defects {
        out.append(continuity_defect_to_dict(py, defect)?)?;
    }
    Ok(out)
}

fn untested_samples_to_list<'py, 'a>(
    py: Python<'py>,
    samples: impl IntoIterator<Item = &'a UntestedContinuitySample>,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for sample in samples {
        let entry = PyDict::new(py);
        entry.set_item("satellite", sample.sat.to_string())?;
        entry.set_item("epoch_j2000_s", sample.epoch_j2000_s)?;
        entry.set_item("reason", untested_reason(sample.reason))?;
        entry.set_item("tolerance_m", untested_tolerance_m(sample.reason))?;
        out.append(entry)?;
    }
    Ok(out)
}

/// Why the hold-out residual check did not judge a sample.
pub(crate) fn untested_reason(reason: UntestedSampleReason) -> &'static str {
    match reason {
        UntestedSampleReason::NoPrediction => "no_prediction",
        UntestedSampleReason::OutsideNodes => "outside_nodes",
        UntestedSampleReason::ToleranceAboveMaximum { .. } => "tolerance_above_maximum",
        UntestedSampleReason::NoOrbitLimits => "no_orbit_limits",
        _ => "unknown",
    }
}

/// The tolerance of a sample whose tolerance is above the largest one.
pub(crate) fn untested_tolerance_m(reason: UntestedSampleReason) -> Option<f64> {
    match reason {
        UntestedSampleReason::ToleranceAboveMaximum { tolerance_m } => Some(tolerance_m),
        _ => None,
    }
}

fn continuity_violation_to_dict<'py>(
    py: Python<'py>,
    violation: &MergeContinuityViolation,
) -> PyResult<Bound<'py, PyDict>> {
    let entry = PyDict::new(py);
    entry.set_item("defect", continuity_defect_to_dict(py, &violation.defect)?)?;
    entry.set_item("from_sources", &violation.from_sources)?;
    entry.set_item("to_sources", &violation.to_sources)?;
    entry.set_item("crosses_contributors", violation.crosses_contributors)?;
    let cells = PyList::empty(py);
    for cell in &violation.cells {
        let cell_entry = PyDict::new(py);
        cell_entry.set_item("epoch_j2000_s", cell.epoch_j2000_s)?;
        cell_entry.set_item("role", continuity_cell_role(cell.role))?;
        match &cell.selection {
            Some(selection) => {
                cell_entry.set_item("selection", cell_selection_to_dict(py, selection)?)?
            }
            None => cell_entry.set_item("selection", py.None())?,
        }
        cells.append(cell_entry)?;
    }
    entry.set_item("cells", cells)?;
    entry.set_item("sources", &violation.sources)?;
    Ok(entry)
}

fn continuity_violations_to_list<'py, 'a>(
    py: Python<'py>,
    violations: impl IntoIterator<Item = &'a MergeContinuityViolation>,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for violation in violations {
        out.append(continuity_violation_to_dict(py, violation)?)?;
    }
    Ok(out)
}

/// The dict of `Sp3.check_continuity`.
fn continuity_report_to_dict<'py>(
    py: Python<'py>,
    report: &ContinuityReport,
    untested: &[UntestedContinuitySample],
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("attested", report.attested())?;
    out.set_item("defects", continuity_defects_to_list(py, &report.defects)?)?;
    out.set_item("pairs_checked", report.pairs_checked)?;
    out.set_item("residuals_checked", report.residuals_checked)?;
    out.set_item("residuals_skipped", report.residuals_skipped)?;
    out.set_item("untested", untested_samples_to_list(py, untested)?)?;
    Ok(out)
}

/// The dict of `Sp3.check_continuity` for a merge, with its `violations` and
/// those of them that are `splices`.
fn merge_continuity_report_to_dict<'py>(
    py: Python<'py>,
    report: &MergeContinuityReport,
) -> PyResult<Bound<'py, PyDict>> {
    let out = continuity_report_to_dict(py, &report.report, report.untested())?;
    let (violations, splices) = (PyList::empty(py), PyList::empty(py));
    for violation in &report.violations {
        let entry = continuity_violation_to_dict(py, violation)?;
        if violation.crosses_contributors {
            splices.append(&entry)?;
        }
        violations.append(entry)?;
    }
    out.set_item("violations", violations)?;
    out.set_item("splices", splices)?;
    Ok(out)
}

/// The verdict of a merge's continuity check.
pub(crate) fn merge_continuity_verdict_to_py(
    py: Python<'_>,
    report: &MergeContinuityReport,
    window: EpochWindow,
) -> PyResult<PyObject> {
    continuity_verdict_to_py(
        py,
        report.verdict_for_window(window),
        report.untested_influencing(window),
        merge_continuity_report_to_dict(py, report)?,
    )
}

/// A window verdict beside the whole report of the same check. `all_defects` and
/// `all_splices` are the lists of the report.
fn continuity_verdict_to_py(
    py: Python<'_>,
    verdict: WindowContinuityVerdict<'_>,
    influencing_untested: Vec<&UntestedContinuitySample>,
    report: Bound<'_, PyDict>,
) -> PyResult<PyObject> {
    let out = PyDict::new(py);
    out.set_item(
        "decision",
        match verdict.decision {
            WindowContinuityDecision::Accept => "accept",
            WindowContinuityDecision::Refuse => "refuse",
        },
    )?;
    out.set_item("accepted", verdict.accepted())?;
    out.set_item(
        "influencing_defects",
        continuity_defects_to_list(py, verdict.influencing_defects)?,
    )?;
    out.set_item(
        "influencing_splices",
        continuity_violations_to_list(py, verdict.influencing_splices)?,
    )?;
    let untested = untested_samples_to_list(py, influencing_untested)?;
    out.set_item("influencing_untested", &untested)?;
    // The former name, until the next major version.
    out.set_item("untested_influencing", untested)?;
    out.set_item("all_defects", report.get_item("defects")?)?;
    let splices = match report.get_item("splices")? {
        Some(splices) => splices,
        None => PyList::empty(py).into_any(),
    };
    out.set_item("all_splices", splices)?;
    out.set_item("report", report)?;
    Ok(out.into())
}

impl PySp3 {
    /// Whether work on every record takes about a millisecond or more.
    fn is_long(&self) -> bool {
        self.inner.epoch_count() * self.inner.satellites().len() >= 1000
    }
}

#[pymethods]
impl PySp3 {
    /// Number of epochs in the product.
    #[getter]
    fn epoch_count(&self) -> usize {
        self.inner.epoch_count()
    }

    /// Epoch count declared on SP3 header line 1.
    #[getter]
    fn declared_epoch_count(&self) -> u64 {
        self.inner.declared_epoch_count()
    }

    /// Start epoch declared on SP3 header line 1, as J2000 seconds.
    #[getter]
    fn declared_start_j2000_s(&self) -> Option<f64> {
        self.inner.declared_start_j2000_s()
    }

    /// The satellite tokens (e.g. `"G01"`) present in the product, ascending.
    #[getter]
    fn satellites(&self) -> Vec<String> {
        self.inner
            .satellites()
            .iter()
            .map(|sat| sat.to_string())
            .collect()
    }

    /// SP3 interpolation gap threshold factor carried by this product.
    #[getter]
    fn gap_threshold_factor(&self) -> f64 {
        self.inner.interpolation_options().gap_threshold_factor()
    }

    /// Return a copy of this product with an explicit gap threshold factor.
    fn with_interpolation_options(&self, gap_threshold_factor: f64) -> PyResult<Self> {
        let options = with_gap_factor(self.inner.interpolation_options(), gap_threshold_factor)?;
        Ok(Self {
            inner: self.inner.clone().with_interpolation_options(options),
        })
    }

    /// Whether the functions that return a state give an extrapolated one
    /// outside the records of a satellite.
    #[getter]
    fn extrapolate(&self) -> bool {
        self.inner.interpolation_options().extrapolate()
    }

    /// Return a copy whose state functions extrapolate or not.
    ///
    /// Without extrapolation, the default, they raise `SolveError` before the
    /// first and after the last record of a satellite. With it they reach 900
    /// seconds outside by the default gap policy, with an error that can reach
    /// decimetres. Positioning solves extrapolate in either case and name the
    /// satellites in `extrapolated_sats`.
    fn with_extrapolate(&self, extrapolate: bool) -> Self {
        let options = self
            .inner
            .interpolation_options()
            .with_extrapolate(extrapolate);
        Self {
            inner: self.inner.clone().with_interpolation_options(options),
        }
    }

    /// The product's parsed epochs as seconds since J2000, in the file's own time
    /// scale, ascending, as a numpy `(n,)` `float64` array.
    ///
    /// This is the exact query axis [`Sp3.interpolate`] consumes; read it, form
    /// query times on it (e.g. midpoints, a finer grid), and pass them straight
    /// back without a Julian-date round-trip.
    /// Attest that this product is physically continuous, or report each
    /// violation.
    ///
    /// A merged product is assembled per satellite and epoch from several
    /// analysis centers, which is exactly the operation that can splice two
    /// physically inconsistent arcs together while every input stays
    /// individually well-formed. Two checks run, with different jobs: a
    /// physical earth-fixed speed gate whose bound is a true upper bound for
    /// the orbit class, so it cannot false-positive and catches gross
    /// corruption; and a hold-out interpolation residual, which supplies the
    /// sensitivity a speed gate structurally cannot (adjacent GNSS MEO epochs
    /// are hundreds of kilometres apart, so a metre-scale splice moves the
    /// implied speed by a fraction of a percent).
    ///
    /// `orbit_class` is one of `"meo_gnss"` (default), `"geosynchronous"`,
    /// `"leo"`, or `None` to disable the speed gate. `max_speed_m_s` sets an
    /// explicit earth-fixed speed bound, meters per second, in place of a class
    /// bound; it is refused together with an `orbit_class` argument, and a
    /// bound that is not finite or is negative raises the `continuity_options`
    /// error.
    /// The residual of a sample is judged against a tolerance that follows the
    /// interpolation error of its orbit, `orbit_residual_tolerance`, an
    /// `Sp3OrbitResidualTolerance` with its defaults if it is left out.
    /// `residual_tolerance_m` states one flat tolerance for all samples instead.
    /// `orbit_residual_tolerance=None` without a flat tolerance switches the
    /// residual check off.
    /// `gap_threshold_factor` configures the hold-out interpolation policy;
    /// `None` leaves the core default (1.5).
    ///
    /// Returns a dict with `defects`, `attested`, the counts of what was
    /// examined, and `untested`, the samples the residual check did not judge,
    /// each with its `reason`. `attested` is true only without defects and
    /// without such samples. This reports rather than refuses: whether a product with
    /// defects is acceptable is the caller's decision.
    #[pyo3(
        signature = (
            orbit_class = OrbitClassArgument::Omitted,
            residual_tolerance_m = sidereon_core::ephemeris::ContinuityOptions::for_orbit_class(sidereon_core::ephemeris::OrbitClass::MeoGnss).residual_tolerance_m,
            gap_threshold_factor = None,
            *,
            max_speed_m_s = None,
            orbit_residual_tolerance = OrbitResidualArgument::Omitted,
        ),
        text_signature = "($self, orbit_class=\"meo_gnss\", residual_tolerance_m=None, gap_threshold_factor=None, *, max_speed_m_s=None, orbit_residual_tolerance=...)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn check_continuity(
        &self,
        py: Python<'_>,
        orbit_class: OrbitClassArgument,
        residual_tolerance_m: Option<f64>,
        gap_threshold_factor: Option<f64>,
        max_speed_m_s: Option<f64>,
        orbit_residual_tolerance: OrbitResidualArgument,
    ) -> PyResult<PyObject> {
        let options = continuity_options(
            py,
            &orbit_class,
            max_speed_m_s,
            residual_tolerance_m,
            orbit_residual_tolerance,
            gap_threshold_factor,
        )?;
        let assessment = detached_if(self.is_long(), || {
            assess_continuity(&self.inner.precise_ephemeris_samples(), &options)
        })
        .map_err(|error| continuity_options_error(py, error))?;
        let report = continuity_report_to_dict(py, &assessment.report, &assessment.untested)?;
        Ok(report.into())
    }

    /// Time reach of the SP3 position interpolator before and after a query.
    ///
    /// The values are derived by the core from this product's declared epoch
    /// interval and interpolation-node count; callers do not supply a stencil
    /// duration.
    fn stencil_extent(&self) -> PyResult<(f64, f64)> {
        let stencil = StencilExtent::for_sp3(&self.inner)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok((stencil.before_s(), stencil.after_s()))
    }

    /// Decide whether product-wide continuity findings can influence an
    /// inclusive evaluation window through this product's interpolation
    /// stencil. The check arguments are those of `check_continuity`. A window
    /// that rests on a sample the residual check did not judge is refused too;
    /// `influencing_untested` lists those samples. `untested_influencing` is the
    /// former name of that list and goes with the next major version. `report` is
    /// what `check_continuity` returns for the same arguments, from the same pass.
    #[pyo3(
        signature = (
            from_j2000_s,
            through_j2000_s,
            orbit_class = OrbitClassArgument::Omitted,
            residual_tolerance_m = sidereon_core::ephemeris::ContinuityOptions::for_orbit_class(sidereon_core::ephemeris::OrbitClass::MeoGnss).residual_tolerance_m,
            gap_threshold_factor = None,
            *,
            max_speed_m_s = None,
            orbit_residual_tolerance = OrbitResidualArgument::Omitted,
        ),
        text_signature = "($self, from_j2000_s, through_j2000_s, orbit_class=\"meo_gnss\", residual_tolerance_m=None, gap_threshold_factor=None, *, max_speed_m_s=None, orbit_residual_tolerance=...)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn continuity_verdict(
        &self,
        py: Python<'_>,
        from_j2000_s: f64,
        through_j2000_s: f64,
        orbit_class: OrbitClassArgument,
        residual_tolerance_m: Option<f64>,
        gap_threshold_factor: Option<f64>,
        max_speed_m_s: Option<f64>,
        orbit_residual_tolerance: OrbitResidualArgument,
    ) -> PyResult<PyObject> {
        let window = EpochWindow::new(from_j2000_s, through_j2000_s)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let stencil = StencilExtent::for_sp3(&self.inner)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let options = continuity_options(
            py,
            &orbit_class,
            max_speed_m_s,
            residual_tolerance_m,
            orbit_residual_tolerance,
            gap_threshold_factor,
        )?;
        let assessment = assess_continuity(&self.inner.precise_ephemeris_samples(), &options)
            .map_err(|error| continuity_options_error(py, error))?;
        continuity_verdict_to_py(
            py,
            assessment.verdict_for_window(window, stencil),
            assessment.untested_influencing(window, stencil),
            continuity_report_to_dict(py, &assessment.report, &assessment.untested)?,
        )
    }

    #[getter]
    fn epochs_j2000_seconds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.epochs_j2000_seconds())
    }

    /// The product's parsed epochs in file order, each scale-tagged in the
    /// core's own representation, so two products' epochs compare exactly.
    #[getter]
    fn epoch_instants(&self) -> Vec<PyClockInstant> {
        self.inner
            .epochs
            .iter()
            .copied()
            .map(PyClockInstant::from_core)
            .collect()
    }

    /// Position and clock coverage of every satellite, with the grid the
    /// product's epochs lie on.
    ///
    /// Every satellite the header declares is listed, including one with no
    /// record, and so is every satellite with a record the header does not
    /// declare. A clock-only record counts as a clock and not a position; a
    /// position record with the missing-clock sentinel counts as a position
    /// and not a clock. Coverage states which records exist, not where an
    /// interpolation is served.
    fn satellite_coverage(&self) -> PySp3Coverage {
        PySp3Coverage::from(self.inner.satellite_coverage())
    }

    /// Per-epoch observed/predicted status and the contiguous observed-through
    /// boundary, derived from actual SP3 record flags.
    fn prediction_summary(&self) -> PySp3PredictionSummary {
        let summary = self.inner.prediction_summary();
        PySp3PredictionSummary {
            epochs: summary
                .epochs
                .into_iter()
                .map(|epoch| PySp3EpochPrediction {
                    epoch_j2000_seconds: split_epoch_j2000_seconds(epoch.epoch).unwrap_or(f64::NAN),
                    orbit_predicted_satellites: epoch
                        .orbit_predicted_satellites
                        .into_iter()
                        .map(|satellite| satellite.to_string())
                        .collect(),
                    clock_predicted_satellites: epoch
                        .clock_predicted_satellites
                        .into_iter()
                        .map(|satellite| satellite.to_string())
                        .collect(),
                })
                .collect(),
            observed_through_j2000_seconds: summary
                .observed_through
                .and_then(split_epoch_j2000_seconds),
        }
    }

    /// Interpolate `satellite`'s position and clock at each query epoch.
    ///
    /// `j2000_seconds` is a 1-D `float64` array of query times in seconds since
    /// J2000, in the product's own time scale (see
    /// [`epochs_j2000_seconds`](Self::epochs_j2000_seconds)). Returns a
    /// [`Sp3Interpolation`] whose `position_m` is a numpy `(n, 3)` ECEF array in
    /// metres and `clock_s` is a numpy `(n,)` array in seconds (NaN where the
    /// satellite has no clock estimate at that epoch).
    ///
    /// Raises `ValueError` if `satellite` is not present in the product or the
    /// query array is empty, and `SolveError` if a query lies outside the
    /// satellite's coverage (the engine refuses to interpolate across a gap rather
    /// than returning a diverging extrapolation).
    fn interpolate(
        &self,
        satellite: &str,
        j2000_seconds: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<PySp3Interpolation> {
        let sat = parse_sat(satellite)?;
        let queries = j2000_seconds
            .as_slice()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if queries.is_empty() {
            return Err(PyValueError::new_err("j2000_seconds array is empty"));
        }

        let mut positions = Vec::with_capacity(queries.len());
        let mut clocks = Vec::with_capacity(queries.len());
        for &q in queries {
            let state = self
                .inner
                .position_at_j2000_seconds(sat, q)
                .map_err(|error| {
                    let python_error = match &error {
                        // The satellite simply is not in the product: bad input.
                        CoreError::UnknownSatellite(id) => {
                            PyValueError::new_err(format!("satellite {id} is not in the product"))
                        }
                        // Out of coverage / too few nodes: a solve condition.
                        other => {
                            to_solve_err(format!("interpolation at j2000 second {q}: {other}"))
                        }
                    };
                    attach_core_error_detail(python_error, &error)
                })?;
            positions.push(state.position.as_array());
            clocks.push(state.clock_s.unwrap_or(f64::NAN));
        }
        Ok(PySp3Interpolation { positions, clocks })
    }

    fn position_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
    ) -> PyResult<PySp3State> {
        let sat = parse_sat(satellite)?;
        self.inner
            .position_at_epoch_query(sat, &epoch.inner)
            .map(PySp3State::from_state)
            .map_err(|error| attach_core_error_detail(to_solve_err(error.to_string()), &error))
    }

    fn selected_state_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
        selection_epoch: &PyExactEpochQuery,
    ) -> PyResult<Option<PyEphemerisQueryState>> {
        source_state_at_epoch_query(&self.inner, satellite, epoch, selection_epoch)
    }

    fn transmit_epoch_clock_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
        selection_epoch: &PyExactEpochQuery,
    ) -> PyResult<Option<(f64, Option<&'static str>)>> {
        source_transmit_clock_at_epoch_query(&self.inner, satellite, epoch, selection_epoch)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        satellite: &str,
        state_epoch: &PyExactEpochQuery,
        selection_epoch: &PyExactEpochQuery,
    ) -> PyResult<f64> {
        source_variance_at_epoch_query(&self.inner, satellite, state_epoch, selection_epoch)
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
        position_ecef_m: [f64; 3],
    ) -> PyResult<PyClockRelativity> {
        source_clock_relativity_at_epoch_query(&self.inner, satellite, epoch, position_ecef_m)
    }

    fn query_time_scale(&self) -> Option<PyTimeScale> {
        source_query_time_scale(&self.inner)
    }

    #[pyo3(signature = (satellite, t_j2000_s, selection_j2000_s=None))]
    fn try_position_optional_clock_selected_at_j2000_s(
        &self,
        satellite: &str,
        t_j2000_s: f64,
        selection_j2000_s: Option<f64>,
    ) -> PyResult<Option<PyPositionOptionalClock>> {
        source_position_optional_clock_selected_at_j2000_s(
            &self.inner,
            satellite,
            t_j2000_s,
            selection_j2000_s,
        )
    }

    fn rinex_spp_receive_time_scale(&self) -> Option<PyTimeScale> {
        self.inner.rinex_spp_receive_time_scale().map(Into::into)
    }

    fn velocity_selected_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
        selection_j2000_s: f64,
    ) -> PyResult<[f64; 3]> {
        source_velocity_selected_at_epoch_query(&self.inner, satellite, epoch, selection_j2000_s)
    }

    /// The exact parsed state of `satellite` at the record with index
    /// `epoch_index` (no interpolation).
    ///
    /// Returns an [`Sp3State`]. Raises `IndexError` if `epoch_index` is past the
    /// last epoch and `KeyError` if the satellite has no state at that epoch. A
    /// record whose orbit is the missing-orbit sentinel beside a valid clock is
    /// not a state: read it with [`Sp3.clock_record`].
    fn state(&self, satellite: &str, epoch_index: usize) -> PyResult<PySp3State> {
        let sat = parse_sat(satellite)?;
        let state = self
            .inner
            .state(sat, epoch_index)
            .map_err(|e| record_lookup_error(e, epoch_index, "record"))?;
        Ok(PySp3State::from_state(state))
    }

    /// Evaluate a GPS-time SP3 product using RTKLIB's 11-point Neville interpolant
    /// in metres, linear clock interpolation, and 1 ms velocity difference.
    fn position_rtklib(&self, satellite: &str, epoch: &PyRtklibEpoch) -> PyResult<PySp3State> {
        let sat = parse_sat(satellite)?;
        self.inner
            .position_rtklib(sat, epoch.inner)
            .map(PySp3State::from_state)
            .map_err(ephemeris_source_query_error)
    }

    /// Evaluate an SP3 transmission state with RTKLIB's light-time and SP3 clock
    /// subtraction. Returns `(transmit_epoch, state)`.
    fn transmit_state_rtklib(
        &self,
        satellite: &str,
        receive_epoch: &PyRtklibEpoch,
        pseudorange_m: f64,
    ) -> PyResult<(PyRtklibEpoch, PySp3State)> {
        let sat = parse_sat(satellite)?;
        self.inner
            .transmit_state_rtklib(sat, receive_epoch.inner, pseudorange_m)
            .map(|(tx, state)| (PyRtklibEpoch { inner: tx }, PySp3State::from_state(state)))
            .map_err(ephemeris_source_query_error)
    }

    /// The retained clock-only record of `satellite` at the record with index
    /// `epoch_index`: a record whose orbit is the missing-orbit sentinel
    /// (`0.0 0.0 0.0`) beside a valid clock estimate.
    ///
    /// Returns an [`Sp3ClockRecord`]. Raises `IndexError` if `epoch_index` is
    /// past the last epoch and `KeyError` if the satellite has no clock-only
    /// record at that epoch. A satellite with an orbit at that epoch has a state
    /// ([`Sp3.state`]) and no clock-only record.
    fn clock_record(&self, satellite: &str, epoch_index: usize) -> PyResult<PySp3ClockRecord> {
        let sat = parse_sat(satellite)?;
        let record = self
            .inner
            .clock_record(sat, epoch_index)
            .map_err(|e| record_lookup_error(e, epoch_index, "clock-only record"))?;
        Ok(PySp3ClockRecord::from(record))
    }

    fn record_accuracy_codes(
        &self,
        satellite: &str,
        epoch_index: usize,
    ) -> PyResult<PySp3RawRecordAccuracy> {
        self.inner
            .record_accuracy_codes(parse_sat(satellite)?, epoch_index)
            .map(Into::into)
            .map_err(|error| record_lookup_error(error, epoch_index, "accuracy record"))
    }

    fn record_accuracy(
        &self,
        satellite: &str,
        epoch_index: usize,
    ) -> PyResult<PySp3RecordAccuracy> {
        self.inner
            .record_accuracy(parse_sat(satellite)?, epoch_index)
            .map(Into::into)
            .map_err(|error| record_lookup_error(error, epoch_index, "accuracy record"))
    }

    /// Every clock-only record at the epoch with index `epoch_index`, as a dict
    /// from satellite token to [`Sp3ClockRecord`] in ascending satellite order.
    /// An epoch with none returns an empty dict. Raises `IndexError` if
    /// `epoch_index` is past the last epoch.
    fn clock_records_at<'py>(
        &self,
        py: Python<'py>,
        epoch_index: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let records = self
            .inner
            .clock_records_at(epoch_index)
            .map_err(|e| record_lookup_error(e, epoch_index, "clock-only record"))?;
        let out = PyDict::new(py);
        for (sat, record) in records {
            out.set_item(sat.to_string(), PySp3ClockRecord::from(*record))?;
        }
        Ok(out)
    }

    /// The parsed header: format version and record type, the line-1
    /// descriptors, the line-2 timing fields, the first `%c` line's file type
    /// and time system, the first `%f` line's bases, and the satellite list
    /// with its accuracy codes.
    #[getter]
    fn header(&self) -> PySp3Header {
        PySp3Header {
            inner: self.inner.header.clone(),
        }
    }

    /// The text of every `/*` comment record that carries text, in file order,
    /// with trailing blanks removed as the reader removes them.
    #[getter]
    fn comments(&self) -> Vec<String> {
        self.inner.comments.clone()
    }

    /// Entries the parser skipped rather than stored: records and `+` header
    /// declarations whose satellite token names no representable satellite,
    /// and `EP`/`EV` correlation records, which the product does not model.
    #[getter]
    fn skipped_records(&self) -> usize {
        self.inner.skipped_records
    }

    /// Serialize this product to standard SP3 text (the format named by its
    /// header version). Pure and deterministic: the same product always
    /// produces byte-identical text, and re-parsing it yields every value the
    /// product holds, bit for bit.
    ///
    /// Raises `Sp3WriteError`, a subclass of `Sp3ParseError` and `ValueError`,
    /// when a value cannot be stated in its fixed columns without changing it:
    /// a record value finer than the `F14.6` column, a value that would read
    /// back as an absence sentinel,
    /// a header base finer than its field, text wider than its columns, or an
    /// epoch no record restates exactly. Nothing is rounded, shifted or dropped
    /// to make the write succeed. The exception's `detail` is an
    /// [`Sp3WriteErrorDetail`] naming the core refusal and its fields.
    fn to_sp3_string(&self, py: Python<'_>) -> PyResult<String> {
        detached_if(self.is_long(), || self.inner.to_sp3_string())
            .map_err(|err| to_sp3_write_err(py, err))
    }

    /// Write SP3 text after rounding record values to the columns' precision.
    /// Header fields and epochs retain the strict writer's exact checks.
    /// Returns `(text, report)`; the report gives each field's maximum absolute
    /// change in SI units. Raises `Sp3WriteError` for any remaining refusal.
    fn to_sp3_string_with_rounding(
        &self,
        py: Python<'_>,
    ) -> PyResult<(String, PySp3RoundingReport)> {
        detached_if(self.is_long(), || self.inner.to_sp3_string_with_rounding())
            .map(|(text, report)| (text, PySp3RoundingReport::from(report)))
            .map_err(|err| to_sp3_write_err(py, err))
    }

    /// Write after explicitly rounding record values and conservatively
    /// increasing accuracy standard deviations when the output bases cannot
    /// otherwise represent the decoded values.
    /// The policy is required; it cannot be omitted or selected implicitly.
    fn to_sp3_string_with_accuracy_rounding(
        &self,
        py: Python<'_>,
        policy: &str,
    ) -> PyResult<(String, PySp3DetailedRoundingReport)> {
        let policy = match policy {
            "conservative" => Sp3AccuracyRoundingPolicy::Conservative,
            _ => {
                return Err(PyValueError::new_err(
                    "unknown SP3 accuracy rounding policy",
                ))
            }
        };
        detached_if(self.is_long(), || {
            self.inner.to_sp3_string_with_accuracy_rounding(policy)
        })
        .map(|(text, report)| (text, PySp3DetailedRoundingReport::from(report)))
        .map_err(|err| to_sp3_write_err(py, err))
    }

    /// Extract this product as the canonical precise-ephemeris samples, in SI
    /// units, one per parsed position record in ascending epoch order.
    ///
    /// [`PreciseEphemerisSamples.from_samples`] reproduces the parsed positions
    /// and clocks when the samples contain all contributing epochs and records.
    /// Use `PreciseEphemerisInterpolant.from_sp3` to retain clock-only records,
    /// epochs without positions, and record accuracy.
    fn precise_ephemeris_samples(&self) -> Vec<PyPreciseEphemerisSample> {
        self.inner
            .precise_ephemeris_samples()
            .into_iter()
            .map(PyPreciseEphemerisSample::from)
            .collect()
    }

    /// Extract this product as precise-ephemeris state samples with ECEF velocity.
    fn precise_ephemeris_state_samples(&self) -> Vec<PyPreciseEphemerisStateSample> {
        self.inner
            .precise_ephemeris_state_samples()
            .into_iter()
            .map(PyPreciseEphemerisStateSample::from)
            .collect()
    }

    fn precise_ephemeris_accuracy_samples(&self) -> Vec<PyPreciseEphemerisAccuracySample> {
        self.inner
            .precise_ephemeris_accuracy_samples()
            .into_iter()
            .map(Into::into)
            .collect()
    }

    /// Export the RTKLIB positioning variances aligned with the position samples.
    fn precise_ephemeris_positioning_accuracy_samples(
        &self,
    ) -> Vec<PyPreciseEphemerisAccuracySample> {
        self.inner
            .precise_ephemeris_positioning_accuracy_samples()
            .into_iter()
            .map(Into::into)
            .collect()
    }

    /// Build deterministic memory-mappable precise-interpolant artifact bytes.
    #[pyo3(signature = (gap_threshold_factor = None))]
    fn precise_interpolant_artifact_bytes<'py>(
        &self,
        py: Python<'py>,
        gap_threshold_factor: Option<f64>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let options = gap_threshold_factor
            .map(Sp3InterpolationOptions::new)
            .transpose()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let bytes = detached_if(self.is_long(), || match options {
            Some(options) => self
                .inner
                .clone()
                .with_interpolation_options(options)
                .precise_interpolant_store_bytes(),
            None => self.inner.precise_interpolant_store_bytes(),
        })
        .map_err(precise_artifact_error_without_bytes)?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn __repr__(&self) -> String {
        format!(
            "Sp3(epoch_count={}, satellites={})",
            self.inner.epoch_count(),
            self.inner.satellites().len()
        )
    }
}

/// Immutable SI-unit summary of changes made by the opt-in SP3 writer.
#[pyclass(module = "sidereon._sidereon", name = "Sp3RoundingReport", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PySp3RoundingReport {
    position_x_m: f64,
    position_y_m: f64,
    position_z_m: f64,
    velocity_x_m_s: f64,
    velocity_y_m_s: f64,
    velocity_z_m_s: f64,
    clock_s: f64,
    clock_rate_s_s: f64,
}

impl From<Sp3RoundingReport> for PySp3RoundingReport {
    fn from(report: Sp3RoundingReport) -> Self {
        Self {
            position_x_m: report.position_x_m,
            position_y_m: report.position_y_m,
            position_z_m: report.position_z_m,
            velocity_x_m_s: report.velocity_x_m_s,
            velocity_y_m_s: report.velocity_y_m_s,
            velocity_z_m_s: report.velocity_z_m_s,
            clock_s: report.clock_s,
            clock_rate_s_s: report.clock_rate_s_s,
        }
    }
}

#[pymethods]
impl PySp3RoundingReport {
    #[getter]
    fn position_x_m(&self) -> f64 {
        self.position_x_m
    }
    #[getter]
    fn position_y_m(&self) -> f64 {
        self.position_y_m
    }
    #[getter]
    fn position_z_m(&self) -> f64 {
        self.position_z_m
    }
    #[getter]
    fn velocity_x_m_s(&self) -> f64 {
        self.velocity_x_m_s
    }
    #[getter]
    fn velocity_y_m_s(&self) -> f64 {
        self.velocity_y_m_s
    }
    #[getter]
    fn velocity_z_m_s(&self) -> f64 {
        self.velocity_z_m_s
    }
    #[getter]
    fn clock_s(&self) -> f64 {
        self.clock_s
    }
    #[getter]
    fn clock_rate_s_s(&self) -> f64 {
        self.clock_rate_s_s
    }

    fn __repr__(&self) -> String {
        format!(
            "Sp3RoundingReport(position_x_m={}, position_y_m={}, position_z_m={}, velocity_x_m_s={}, velocity_y_m_s={}, velocity_z_m_s={}, clock_s={}, clock_rate_s_s={})",
            self.position_x_m, self.position_y_m, self.position_z_m,
            self.velocity_x_m_s, self.velocity_y_m_s, self.velocity_z_m_s,
            self.clock_s, self.clock_rate_s_s
        )
    }

    fn __eq__(&self, other: &PySp3RoundingReport) -> bool {
        self == other
    }
}

/// Immutable maximum absolute changes to decoded SP3 standard deviations.
#[pyclass(
    module = "sidereon._sidereon",
    name = "Sp3AccuracyRoundingReport",
    frozen
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PySp3AccuracyRoundingReport {
    inner: Sp3AccuracyRoundingReport,
}

impl From<Sp3AccuracyRoundingReport> for PySp3AccuracyRoundingReport {
    fn from(inner: Sp3AccuracyRoundingReport) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySp3AccuracyRoundingReport {
    #[getter]
    fn position_sigma_x_m(&self) -> f64 {
        self.inner.position_sigma_x_m
    }
    #[getter]
    fn position_sigma_y_m(&self) -> f64 {
        self.inner.position_sigma_y_m
    }
    #[getter]
    fn position_sigma_z_m(&self) -> f64 {
        self.inner.position_sigma_z_m
    }
    #[getter]
    fn velocity_sigma_x_m_s(&self) -> f64 {
        self.inner.velocity_sigma_x_m_s
    }
    #[getter]
    fn velocity_sigma_y_m_s(&self) -> f64 {
        self.inner.velocity_sigma_y_m_s
    }
    #[getter]
    fn velocity_sigma_z_m_s(&self) -> f64 {
        self.inner.velocity_sigma_z_m_s
    }
    #[getter]
    fn clock_sigma_m(&self) -> f64 {
        self.inner.clock_sigma_m
    }
    #[getter]
    fn clock_rate_sigma_m_s(&self) -> f64 {
        self.inner.clock_rate_sigma_m_s
    }

    fn __repr__(&self) -> String {
        format!(
            "Sp3AccuracyRoundingReport(position_sigma_x_m={}, position_sigma_y_m={}, position_sigma_z_m={}, velocity_sigma_x_m_s={}, velocity_sigma_y_m_s={}, velocity_sigma_z_m_s={}, clock_sigma_m={}, clock_rate_sigma_m_s={})",
            self.inner.position_sigma_x_m, self.inner.position_sigma_y_m,
            self.inner.position_sigma_z_m, self.inner.velocity_sigma_x_m_s,
            self.inner.velocity_sigma_y_m_s, self.inner.velocity_sigma_z_m_s,
            self.inner.clock_sigma_m, self.inner.clock_rate_sigma_m_s
        )
    }

    fn __eq__(&self, other: &PySp3AccuracyRoundingReport) -> bool {
        self == other
    }
}

/// Combined record-value and accuracy-sigma changes from the accuracy writer.
#[pyclass(
    module = "sidereon._sidereon",
    name = "Sp3DetailedRoundingReport",
    frozen
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PySp3DetailedRoundingReport {
    record_values: PySp3RoundingReport,
    accuracy_sigmas: PySp3AccuracyRoundingReport,
}

impl From<Sp3DetailedRoundingReport> for PySp3DetailedRoundingReport {
    fn from(report: Sp3DetailedRoundingReport) -> Self {
        Self {
            record_values: report.record_values.into(),
            accuracy_sigmas: report.accuracy_sigmas.into(),
        }
    }
}

#[pymethods]
impl PySp3DetailedRoundingReport {
    #[getter]
    fn record_values(&self) -> PySp3RoundingReport {
        self.record_values
    }
    #[getter]
    fn accuracy_sigmas(&self) -> PySp3AccuracyRoundingReport {
        self.accuracy_sigmas
    }

    fn __eq__(&self, other: &PySp3DetailedRoundingReport) -> bool {
        self == other
    }
}

/// A batch of interpolated SP3 states: `position_m` as a numpy `(n, 3)` ECEF
/// array in metres and `clock_s` as a numpy `(n,)` array in seconds (NaN where no
/// clock estimate exists). Returned by [`Sp3.interpolate`].
#[pyclass(module = "sidereon._sidereon", name = "Sp3Interpolation")]
pub struct PySp3Interpolation {
    positions: Vec<[f64; 3]>,
    clocks: Vec<f64>,
}

#[pymethods]
impl PySp3Interpolation {
    /// Interpolated ECEF positions as a numpy `(n, 3)` array, metres.
    #[getter]
    fn position_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.positions)
    }

    /// Interpolated clock offsets as a numpy `(n,)` array, seconds (NaN where the
    /// satellite has no clock estimate at that epoch).
    #[getter]
    fn clock_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.clocks)
    }

    /// Number of query epochs in the batch.
    #[getter]
    fn epoch_count(&self) -> usize {
        self.positions.len()
    }

    fn __len__(&self) -> usize {
        self.positions.len()
    }

    fn __repr__(&self) -> String {
        format!("Sp3Interpolation(epoch_count={})", self.positions.len())
    }
}

#[pyclass(
    module = "sidereon._sidereon",
    name = "EphemerisSampleStatus",
    eq,
    eq_int
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyEphemerisSampleStatus {
    VALID,
    GAP,
}

impl From<EphemerisSampleStatus> for PyEphemerisSampleStatus {
    fn from(value: EphemerisSampleStatus) -> Self {
        match value {
            EphemerisSampleStatus::Valid => Self::VALID,
            EphemerisSampleStatus::Gap => Self::GAP,
        }
    }
}

#[pymethods]
impl PyEphemerisSampleStatus {
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::VALID => "valid",
            Self::GAP => "gap",
        }
    }

    fn __repr__(&self) -> &'static str {
        match self {
            Self::VALID => "EphemerisSampleStatus.VALID",
            Self::GAP => "EphemerisSampleStatus.GAP",
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "EphemerisSampleRow")]
#[derive(Clone)]
pub struct PyEphemerisSampleRow {
    inner: EphemerisSampleRow,
}

impl From<EphemerisSampleRow> for PyEphemerisSampleRow {
    fn from(inner: EphemerisSampleRow) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyEphemerisSampleRow {
    #[getter]
    fn satellite(&self) -> String {
        self.inner.sat.to_string()
    }

    #[getter]
    fn epoch_j2000_s(&self) -> f64 {
        self.inner.epoch_j2000_s
    }

    #[getter]
    fn status(&self) -> PyEphemerisSampleStatus {
        self.inner.status.into()
    }

    #[getter]
    fn position_ecef_m<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .position_ecef_m
            .map(|position| np_array(py, &position))
    }

    #[getter]
    fn clock_s(&self) -> Option<f64> {
        self.inner.clock_s
    }

    #[getter]
    fn is_gap(&self) -> bool {
        self.inner.is_gap()
    }

    fn __repr__(&self) -> String {
        format!(
            "EphemerisSampleRow(satellite={:?}, epoch_j2000_s={}, status={})",
            self.inner.sat.to_string(),
            self.inner.epoch_j2000_s,
            PyEphemerisSampleStatus::from(self.inner.status).label()
        )
    }
}

/// Status for one element of an [`ObservableStateBatch`].
#[pyclass(
    module = "sidereon._sidereon",
    name = "ObservableStateElementStatus",
    eq,
    eq_int
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyObservableStateElementStatus {
    /// The element contains a usable ECEF state.
    VALID,
    /// The source has no usable state for this satellite and epoch.
    GAP,
    /// The scalar evaluator returned a non-gap error.
    ERROR,
}

impl From<ObservableStateElementStatus> for PyObservableStateElementStatus {
    fn from(value: ObservableStateElementStatus) -> Self {
        match value {
            ObservableStateElementStatus::Valid => Self::VALID,
            ObservableStateElementStatus::Gap => Self::GAP,
            ObservableStateElementStatus::Error => Self::ERROR,
        }
    }
}

#[pymethods]
impl PyObservableStateElementStatus {
    /// Stable lowercase status label.
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::VALID => "valid",
            Self::GAP => "gap",
            Self::ERROR => "error",
        }
    }

    fn __repr__(&self) -> &'static str {
        match self {
            Self::VALID => "ObservableStateElementStatus.VALID",
            Self::GAP => "ObservableStateElementStatus.GAP",
            Self::ERROR => "ObservableStateElementStatus.ERROR",
        }
    }
}

/// Contiguous output arrays for a batched satellite-state query.
///
/// Entry `i` belongs to input satellite `i` and epoch `i` for
/// [`observable_states_at_j2000_s`], or to input satellite `i` at the shared
/// epoch for [`observable_states_at_shared_j2000_s`]. `positions_ecef_m` is
/// numpy `(n, 3)` in ECEF metres. `clocks_s` is numpy `(n,)` in seconds, with
/// NaN when the core result has no clock. Failed elements use the public missing
/// position sentinel and carry their error text in `element_results`, with
/// structured core failures available through `element_error_details`.
#[pyclass(module = "sidereon._sidereon", name = "ObservableStateBatch")]
#[derive(Clone)]
pub struct PyObservableStateBatch {
    inner: ObservableStateBatch,
}

impl From<ObservableStateBatch> for PyObservableStateBatch {
    fn from(inner: ObservableStateBatch) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyObservableStateBatch {
    /// Satellite ECEF positions as numpy `(n, 3)`, metres.
    ///
    /// Failed elements are filled with
    /// `OBSERVABLE_STATE_MISSING_POSITION_ECEF_M`.
    #[getter]
    fn positions_ecef_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.inner.positions_ecef_m)
    }

    /// Satellite clock offsets as numpy `(n,)`, seconds.
    ///
    /// Entries are NaN when the source has no clock or the element failed.
    #[getter]
    fn clocks_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let clocks: Vec<_> = self
            .inner
            .clocks_s
            .iter()
            .map(|clock| clock.unwrap_or(f64::NAN))
            .collect();
        np_array(py, &clocks)
    }

    /// Per-element status categories.
    #[getter]
    fn statuses(&self) -> Vec<PyObservableStateElementStatus> {
        (0..self.inner.len())
            .filter_map(|index| self.inner.element_status(index))
            .map(Into::into)
            .collect()
    }

    /// Per-element result text: `None` for success, error text for failure.
    #[getter]
    fn element_results(&self) -> Vec<Option<String>> {
        self.inner
            .element_results
            .iter()
            .map(|result| result.as_ref().err().map(ToString::to_string))
            .collect()
    }

    /// Fresh structured details for each failed element; successful elements
    /// contain `None`. Mutating a returned dictionary does not change this batch.
    #[getter]
    fn element_error_details(&self, py: Python<'_>) -> PyResult<Vec<Option<Py<PyDict>>>> {
        self.inner
            .element_results
            .iter()
            .map(|result| {
                result
                    .as_ref()
                    .err()
                    .map(|error| observables_error_detail(py, error))
                    .transpose()
            })
            .collect()
    }

    /// Number of batch elements.
    #[getter]
    fn element_count(&self) -> usize {
        self.inner.len()
    }

    /// Whether this batch has no elements.
    #[getter]
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Return the status category for one element.
    fn element_status(&self, index: usize) -> PyResult<PyObservableStateElementStatus> {
        self.inner
            .element_status(index)
            .map(Into::into)
            .ok_or_else(|| PyIndexError::new_err(format!("element index {index} out of range")))
    }

    /// Return `None` for a successful element or the core error text on failure.
    fn element_result(&self, index: usize) -> PyResult<Option<String>> {
        self.inner
            .element_results
            .get(index)
            .map(|result| result.as_ref().err().map(ToString::to_string))
            .ok_or_else(|| PyIndexError::new_err(format!("element index {index} out of range")))
    }

    /// Return a fresh structured detail dictionary for one failed element, or
    /// `None` when that element succeeded.
    fn element_error_detail(&self, py: Python<'_>, index: usize) -> PyResult<Option<Py<PyDict>>> {
        self.inner
            .element_results
            .get(index)
            .map(|result| {
                result
                    .as_ref()
                    .err()
                    .map(|error| observables_error_detail(py, error))
                    .transpose()
            })
            .ok_or_else(|| PyIndexError::new_err(format!("element index {index} out of range")))?
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!("ObservableStateBatch(element_count={})", self.inner.len())
    }
}

/// One epoch's clock-reference datum offset between two SP3 products.
#[pyclass(module = "sidereon._sidereon", name = "Sp3ClockReferenceOffset")]
#[derive(Clone)]
pub struct PySp3ClockReferenceOffset {
    epoch_j2000_seconds: f64,
    offset_s: f64,
    satellites: usize,
}

#[pymethods]
impl PySp3ClockReferenceOffset {
    /// Matched epoch as seconds since J2000 in the product time scale.
    #[getter]
    fn epoch_j2000_seconds(&self) -> f64 {
        self.epoch_j2000_seconds
    }

    /// Clock datum offset, seconds, computed as `other - reference`.
    #[getter]
    fn offset_s(&self) -> f64 {
        self.offset_s
    }

    /// Number of common clocked satellites used in the median estimate.
    #[getter]
    fn satellites(&self) -> usize {
        self.satellites
    }

    fn __repr__(&self) -> String {
        format!(
            "Sp3ClockReferenceOffset(epoch_j2000_seconds={}, offset_s={}, satellites={})",
            self.epoch_j2000_seconds, self.offset_s, self.satellites
        )
    }
}

impl From<ClockReferenceOffset> for PySp3ClockReferenceOffset {
    fn from(value: ClockReferenceOffset) -> Self {
        Self {
            epoch_j2000_seconds: split_epoch_j2000_seconds(value.epoch).unwrap_or(f64::NAN),
            offset_s: value.offset_s,
            satellites: value.satellites,
        }
    }
}

/// The exact parsed state of one satellite at one SP3 epoch.
///
/// `position_m` is the ECEF position (metres); `clock_s` is the clock offset
/// (seconds) or `None` for the bad-clock sentinel; `velocity_m_s` is the ECEF
/// velocity (metres per second) or `None` for a position-only product;
/// `clock_rate_s_s` is the clock rate (seconds per second) from the paired `V`
/// record, or `None` where there is none or it holds the bad-rate sentinel. The
/// four status flags are surfaced verbatim from the record.
#[pyclass(module = "sidereon._sidereon", name = "Sp3State")]
pub struct PySp3State {
    position: [f64; 3],
    clock_s: Option<f64>,
    velocity: Option<[f64; 3]>,
    clock_rate_s_s: Option<f64>,
    clock_event: bool,
    clock_predicted: bool,
    maneuver: bool,
    orbit_predicted: bool,
}

impl PySp3State {
    /// Build from a core parsed or interpolated state. [`Sp3.state`], the
    /// interpolant queries and the staleness selection layer all construct
    /// through here, so every field reaches Python by one path.
    pub(crate) fn from_state(state: sidereon_core::ephemeris::Sp3State) -> Self {
        Self {
            position: state.position.as_array(),
            clock_s: state.clock_s,
            velocity: state.velocity.map(|v| v.as_array()),
            clock_rate_s_s: state.clock_rate_s_s,
            clock_event: state.flags.clock_event,
            clock_predicted: state.flags.clock_predicted,
            maneuver: state.flags.maneuver,
            orbit_predicted: state.flags.orbit_predicted,
        }
    }
}

#[pymethods]
impl PySp3State {
    /// ECEF position as a numpy `(3,)` array, metres.
    #[getter]
    fn position_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.position)
    }

    /// Clock offset in seconds, or `None` for the bad-clock sentinel.
    #[getter]
    fn clock_s(&self) -> Option<f64> {
        self.clock_s
    }

    /// ECEF velocity as a numpy `(3,)` array in metres per second, or `None` for a
    /// position-only product.
    #[getter]
    fn velocity_m_s<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.velocity.map(|v| np_array(py, &v))
    }

    /// Clock rate in seconds per second from the paired `V` record, or `None`
    /// for a position-only product or the bad-rate sentinel.
    #[getter]
    fn clock_rate_s_s(&self) -> Option<f64> {
        self.clock_rate_s_s
    }

    /// Clock discontinuity (`E`) flagged at this epoch (clock interpolation across
    /// it is unsafe).
    #[getter]
    fn clock_event(&self) -> bool {
        self.clock_event
    }

    /// The clock is predicted, not fitted.
    #[getter]
    fn clock_predicted(&self) -> bool {
        self.clock_predicted
    }

    /// The satellite was being maneuvered at this epoch.
    #[getter]
    fn maneuver(&self) -> bool {
        self.maneuver
    }

    /// The orbit is predicted, not fitted.
    #[getter]
    fn orbit_predicted(&self) -> bool {
        self.orbit_predicted
    }

    fn __repr__(&self) -> String {
        format!(
            "Sp3State(position_m=[{}, {}, {}], clock_s={:?})",
            self.position[0], self.position[1], self.position[2], self.clock_s
        )
    }
}

/// A clock-only SP3 record: a satellite whose orbit is the missing-orbit
/// sentinel (`0.0 0.0 0.0`) at one epoch beside a valid clock estimate.
///
/// Kept apart from [`Sp3State`] so a consumer of positions never meets a
/// fabricated geocentre, and never interpolated as an orbit node. `clock_s` is
/// the clock in seconds and `clock_us` the same value in the file's own
/// microseconds, exactly as read. `velocity_m_s`, `clock_rate_s_s` and
/// `clock_rate_raw` (the rate in the file's 1e-4 microseconds per second) come
/// from the paired `V` record and are `None` where there is none or it holds
/// the format's absence sentinel. The four status flags are surfaced verbatim.
#[pyclass(module = "sidereon._sidereon", name = "Sp3ClockRecord")]
#[derive(Clone, Copy)]
pub struct PySp3ClockRecord {
    inner: Sp3ClockRecord,
}

impl From<Sp3ClockRecord> for PySp3ClockRecord {
    fn from(inner: Sp3ClockRecord) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySp3ClockRecord {
    /// Clock offset in seconds.
    #[getter]
    fn clock_s(&self) -> f64 {
        self.inner.clock_s
    }

    /// Clock offset in the file's microseconds, exactly as read.
    #[getter]
    fn clock_us(&self) -> f64 {
        self.inner.clock_us
    }

    /// ECEF velocity as a numpy `(3,)` array in metres per second, or `None`.
    #[getter]
    fn velocity_m_s<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner.velocity.map(|v| np_array(py, &v.as_array()))
    }

    /// Clock rate in seconds per second, or `None`.
    #[getter]
    fn clock_rate_s_s(&self) -> Option<f64> {
        self.inner.clock_rate_s_s
    }

    /// Clock rate in the file's 1e-4 microseconds per second, exactly as read,
    /// or `None`.
    #[getter]
    fn clock_rate_raw(&self) -> Option<f64> {
        self.inner.clock_rate_raw
    }

    /// Clock discontinuity (`E`) flagged at this epoch.
    #[getter]
    fn clock_event(&self) -> bool {
        self.inner.flags.clock_event
    }

    /// The clock is predicted, not fitted.
    #[getter]
    fn clock_predicted(&self) -> bool {
        self.inner.flags.clock_predicted
    }

    /// The satellite was being maneuvered at this epoch.
    #[getter]
    fn maneuver(&self) -> bool {
        self.inner.flags.maneuver
    }

    /// The orbit is predicted, not fitted.
    #[getter]
    fn orbit_predicted(&self) -> bool {
        self.inner.flags.orbit_predicted
    }

    fn __eq__(&self, other: &PySp3ClockRecord) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "Sp3ClockRecord(clock_s={:?}, clock_us={:?}, clock_rate_s_s={:?})",
            self.inner.clock_s, self.inner.clock_us, self.inner.clock_rate_s_s
        )
    }
}

/// The parsed SP3 header, as the core holds it.
///
/// `version` is the format letter (`"a"` to `"d"`) and `data_type` the record
/// type letter (`"P"` or `"V"`). `data_used` (line 1, columns 41-45) and
/// `file_type` (first `%c` line, columns 4-5) are `None` when their columns are
/// blank. `pos_vel_base` and `clock_rate_base` are the first `%f` line's bases,
/// `None` when blank; an explicit zero is kept with its sign. `time_system` is
/// the exact SP3 label (`"GPS"`, `"GLO"`, `"GAL"`, `"TAI"`, `"UTC"`, `"QZS"`,
/// `"BDT"`, `"IRN"`) and `time_scale` the core scale the epochs are tagged
/// with. `satellite_accuracy_codes` is index-aligned with `satellites`.
/// `num_epochs` is the number of epoch records parsed, which the writer states
/// on line 1; the count line 1 declared is `Sp3.declared_epoch_count`.
#[pyclass(module = "sidereon._sidereon", name = "Sp3Header")]
#[derive(Clone)]
pub struct PySp3Header {
    inner: Sp3Header,
}

#[pymethods]
impl PySp3Header {
    /// SP3 format version letter: `"a"`, `"b"`, `"c"` or `"d"`.
    #[getter]
    fn version(&self) -> &'static str {
        match self.inner.version {
            Sp3Version::A => "a",
            Sp3Version::B => "b",
            Sp3Version::C => "c",
            Sp3Version::D => "d",
        }
    }

    /// Record type letter: `"P"` (position) or `"V"` (position and velocity).
    #[getter]
    fn data_type(&self) -> &'static str {
        match self.inner.data_type {
            Sp3DataType::Position => "P",
            Sp3DataType::Velocity => "V",
        }
    }

    /// Number of epoch records parsed.
    #[getter]
    fn num_epochs(&self) -> u64 {
        self.inner.num_epochs
    }

    /// Data-used descriptor from line 1 (for example `"ORBIT"`), or `None`.
    #[getter]
    fn data_used(&self) -> Option<String> {
        self.inner.data_used.clone()
    }

    /// Coordinate-system label (for example `"IGS20"`).
    #[getter]
    fn coordinate_system(&self) -> String {
        self.inner.coordinate_system.clone()
    }

    /// Orbit-type label (for example `"FIT"`).
    #[getter]
    fn orbit_type(&self) -> String {
        self.inner.orbit_type.clone()
    }

    /// Producing agency.
    #[getter]
    fn agency(&self) -> String {
        self.inner.agency.clone()
    }

    /// GNSS week of the first epoch, in the file's time system.
    #[getter]
    fn gnss_week(&self) -> u32 {
        self.inner.gnss_week
    }

    /// Seconds of week of the first epoch.
    #[getter]
    fn seconds_of_week(&self) -> f64 {
        self.inner.seconds_of_week
    }

    /// Nominal epoch spacing in seconds.
    #[getter]
    fn epoch_interval_s(&self) -> f64 {
        self.inner.epoch_interval_s
    }

    /// Modified Julian Day of the first epoch (integer part).
    #[getter]
    fn mjd(&self) -> u32 {
        self.inner.mjd
    }

    /// Fractional day of the first epoch.
    #[getter]
    fn mjd_fraction(&self) -> f64 {
        self.inner.mjd_fraction
    }

    /// File-type descriptor from the first `%c` line (for example `"G"`,
    /// `"M"`), or `None`.
    #[getter]
    fn file_type(&self) -> Option<String> {
        self.inner.file_type.clone()
    }

    /// The exact SP3 time-system label from the first `%c` line.
    #[getter]
    fn time_system(&self) -> &'static str {
        self.inner.time_system.label()
    }

    /// The core time scale the parsed epochs are tagged with.
    #[getter]
    fn time_scale(&self) -> PyTimeScale {
        PyTimeScale::from(self.inner.time_scale)
    }

    /// Position/velocity standard-deviation base from the first `%f` line, or
    /// `None` when blank.
    #[getter]
    fn pos_vel_base(&self) -> Option<f64> {
        self.inner.pos_vel_base
    }

    /// Clock/clock-rate standard-deviation base from the first `%f` line, or
    /// `None` when blank.
    #[getter]
    fn clock_rate_base(&self) -> Option<f64> {
        self.inner.clock_rate_base
    }

    /// The satellite tokens declared in the `+` lines, in declaration order.
    #[getter]
    fn satellites(&self) -> Vec<String> {
        self.inner
            .satellites
            .iter()
            .map(|sat| sat.to_string())
            .collect()
    }

    /// Accuracy exponent codes from the `++` lines, index-aligned with
    /// `satellites`.
    #[getter]
    fn satellite_accuracy_codes(&self) -> Vec<u16> {
        self.inner.satellite_accuracy_codes.clone()
    }

    fn __eq__(&self, other: &PySp3Header) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "Sp3Header(version={:?}, data_type={:?}, agency={:?}, time_system={:?}, satellites={})",
            self.version(),
            self.data_type(),
            self.inner.agency,
            self.time_system(),
            self.inner.satellites.len()
        )
    }
}

/// The typed payload an `Sp3WriteError` carries on its `detail` attribute.
///
/// `kind` is the core `Sp3WriteError` variant name and `details()` that
/// variant's own fields, so a caller reads the native values rather than
/// parsing `message`. Keys are the core field names, except that a satellite
/// is the token under `"satellite"`, a time scale is a `TimeScale`, and the
/// SP3 time system is its label. `EpochNotRestatable`'s `residual_s` is None
/// where the core holds NaN, its spelling of "no statement could be read back".
/// `field`, `epoch_index`, `satellite`, `columns` and `decimals` are
/// conveniences that return None for a variant that names no such field.
///
/// A variant this build does not name - one a later core adds - still maps:
/// `kind` is its core name and `details()` holds its complete core `Debug`
/// rendering under `"debug"`.
#[pyclass(module = "sidereon._sidereon", name = "Sp3WriteErrorDetail")]
#[derive(Clone, Debug, PartialEq)]
pub struct PySp3WriteErrorDetail {
    inner: Sp3WriteError,
}

impl From<Sp3WriteError> for PySp3WriteErrorDetail {
    fn from(inner: Sp3WriteError) -> Self {
        Self { inner }
    }
}

/// The variant name at the head of the core's derived `Debug` rendering.
///
/// `Sp3WriteError` is `#[non_exhaustive]`, so a core newer than this binding
/// can hand back a variant no arm here names. Its derived `Debug` output starts
/// with the variant name, which is the `kind` it reports.
fn debug_variant_name(err: &Sp3WriteError) -> String {
    format!("{err:?}")
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect()
}

#[pymethods]
impl PySp3WriteErrorDetail {
    /// Error kind string matching the core `Sp3WriteError` variant name.
    #[getter]
    fn kind(&self) -> String {
        let name = match &self.inner {
            Sp3WriteError::TextNotColumnSafe { .. } => "TextNotColumnSafe",
            Sp3WriteError::TextNotColumnStable { .. } => "TextNotColumnStable",
            Sp3WriteError::BlankDescriptor { .. } => "BlankDescriptor",
            Sp3WriteError::EmptyComment { .. } => "EmptyComment",
            Sp3WriteError::TextTooWide { .. } => "TextTooWide",
            Sp3WriteError::IntegerTooWide { .. } => "IntegerTooWide",
            Sp3WriteError::NonFinite { .. } => "NonFinite",
            Sp3WriteError::NumberTooWide { .. } => "NumberTooWide",
            Sp3WriteError::PrecisionNotRepresentable { .. } => "PrecisionNotRepresentable",
            Sp3WriteError::YearNotRepresentable { .. } => "YearNotRepresentable",
            Sp3WriteError::AccuracyNotRepresentable { .. } => "AccuracyNotRepresentable",
            Sp3WriteError::AccuracyRecordMismatch { .. } => "AccuracyRecordMismatch",
            Sp3WriteError::AccuracyBasisMissing { .. } => "AccuracyBasisMissing",
            Sp3WriteError::EpochNotRestatable { .. } => "EpochNotRestatable",
            Sp3WriteError::EpochTimeScaleMismatch { .. } => "EpochTimeScaleMismatch",
            Sp3WriteError::HeaderTimeScaleMismatch { .. } => "HeaderTimeScaleMismatch",
            Sp3WriteError::EpochCountMismatch { .. } => "EpochCountMismatch",
            Sp3WriteError::AccuracyCodeCountMismatch { .. } => "AccuracyCodeCountMismatch",
            Sp3WriteError::DuplicateSatellite { .. } => "DuplicateSatellite",
            Sp3WriteError::SatelliteNotRepresentable { .. } => "SatelliteNotRepresentable",
            Sp3WriteError::EpochArrayLengthMismatch { .. } => "EpochArrayLengthMismatch",
            Sp3WriteError::UndeclaredSatelliteRecord { .. } => "UndeclaredSatelliteRecord",
            Sp3WriteError::ConflictingRecords { .. } => "ConflictingRecords",
            Sp3WriteError::VelocityStateInPositionProduct { .. } => {
                "VelocityStateInPositionProduct"
            }
            Sp3WriteError::RecordValueNonFinite { .. } => "RecordValueNonFinite",
            Sp3WriteError::RecordValueTooWide { .. } => "RecordValueTooWide",
            Sp3WriteError::RecordValueNotRepresentable { .. } => "RecordValueNotRepresentable",
            Sp3WriteError::RecordReadsAsAbsent { .. } => "RecordReadsAsAbsent",
            Sp3WriteError::RecordFieldsDisagree { .. } => "RecordFieldsDisagree",
            other => return debug_variant_name(other),
        };
        name.to_string()
    }

    /// Formatted core error message.
    #[getter]
    fn message(&self) -> String {
        self.inner.to_string()
    }

    /// The field the refusal names, for the variants that name one.
    #[getter]
    fn field(&self) -> Option<&'static str> {
        match &self.inner {
            Sp3WriteError::TextNotColumnSafe { field, .. }
            | Sp3WriteError::TextNotColumnStable { field, .. }
            | Sp3WriteError::BlankDescriptor { field, .. }
            | Sp3WriteError::TextTooWide { field, .. }
            | Sp3WriteError::IntegerTooWide { field, .. }
            | Sp3WriteError::NonFinite { field }
            | Sp3WriteError::NumberTooWide { field, .. }
            | Sp3WriteError::PrecisionNotRepresentable { field, .. }
            | Sp3WriteError::EpochArrayLengthMismatch { field, .. }
            | Sp3WriteError::VelocityStateInPositionProduct { field, .. }
            | Sp3WriteError::RecordValueNonFinite { field, .. }
            | Sp3WriteError::RecordValueTooWide { field, .. }
            | Sp3WriteError::RecordValueNotRepresentable { field, .. }
            | Sp3WriteError::RecordReadsAsAbsent { field, .. }
            | Sp3WriteError::RecordFieldsDisagree { field, .. } => Some(*field),
            _ => None,
        }
    }

    /// Index into `Sp3.epochs_j2000_seconds` of the epoch the refusal names.
    #[getter]
    fn epoch_index(&self) -> Option<usize> {
        match &self.inner {
            Sp3WriteError::YearNotRepresentable { epoch_index, .. }
            | Sp3WriteError::EpochNotRestatable { epoch_index, .. }
            | Sp3WriteError::EpochTimeScaleMismatch { epoch_index, .. }
            | Sp3WriteError::AccuracyNotRepresentable { epoch_index, .. }
            | Sp3WriteError::AccuracyRecordMismatch { epoch_index, .. }
            | Sp3WriteError::AccuracyBasisMissing { epoch_index, .. }
            | Sp3WriteError::UndeclaredSatelliteRecord { epoch_index, .. }
            | Sp3WriteError::ConflictingRecords { epoch_index, .. }
            | Sp3WriteError::VelocityStateInPositionProduct { epoch_index, .. }
            | Sp3WriteError::RecordValueNonFinite { epoch_index, .. }
            | Sp3WriteError::RecordValueTooWide { epoch_index, .. }
            | Sp3WriteError::RecordValueNotRepresentable { epoch_index, .. }
            | Sp3WriteError::RecordReadsAsAbsent { epoch_index, .. }
            | Sp3WriteError::RecordFieldsDisagree { epoch_index, .. } => Some(*epoch_index),
            _ => None,
        }
    }

    /// The satellite token the refusal names.
    #[getter]
    fn satellite(&self) -> Option<String> {
        match &self.inner {
            Sp3WriteError::DuplicateSatellite { sat }
            | Sp3WriteError::SatelliteNotRepresentable { sat }
            | Sp3WriteError::AccuracyNotRepresentable { sat, .. }
            | Sp3WriteError::AccuracyRecordMismatch { sat, .. }
            | Sp3WriteError::AccuracyBasisMissing { sat, .. }
            | Sp3WriteError::UndeclaredSatelliteRecord { sat, .. }
            | Sp3WriteError::ConflictingRecords { sat, .. }
            | Sp3WriteError::VelocityStateInPositionProduct { sat, .. }
            | Sp3WriteError::RecordValueNonFinite { sat, .. }
            | Sp3WriteError::RecordValueTooWide { sat, .. }
            | Sp3WriteError::RecordValueNotRepresentable { sat, .. }
            | Sp3WriteError::RecordReadsAsAbsent { sat, .. }
            | Sp3WriteError::RecordFieldsDisagree { sat, .. } => Some(sat.to_string()),
            _ => None,
        }
    }

    /// Columns the refused field occupies.
    #[getter]
    fn columns(&self) -> Option<usize> {
        match &self.inner {
            Sp3WriteError::TextTooWide { columns, .. }
            | Sp3WriteError::IntegerTooWide { columns, .. }
            | Sp3WriteError::NumberTooWide { columns, .. }
            | Sp3WriteError::PrecisionNotRepresentable { columns, .. }
            | Sp3WriteError::RecordValueTooWide { columns, .. }
            | Sp3WriteError::RecordValueNotRepresentable { columns, .. } => Some(*columns),
            _ => None,
        }
    }

    /// Decimal places the refused `F` field carries.
    #[getter]
    fn decimals(&self) -> Option<usize> {
        match &self.inner {
            Sp3WriteError::NumberTooWide { decimals, .. }
            | Sp3WriteError::PrecisionNotRepresentable { decimals, .. }
            | Sp3WriteError::RecordValueTooWide { decimals, .. }
            | Sp3WriteError::RecordValueNotRepresentable { decimals, .. } => Some(*decimals),
            _ => None,
        }
    }

    /// Dictionary containing every field of this refusal variant.
    fn details<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        match &self.inner {
            Sp3WriteError::TextNotColumnSafe { field, value }
            | Sp3WriteError::TextNotColumnStable { field, value }
            | Sp3WriteError::BlankDescriptor { field, value } => {
                dict.set_item("field", *field)?;
                dict.set_item("value", value.as_str())?;
            }
            Sp3WriteError::EmptyComment { index, value } => {
                dict.set_item("index", *index)?;
                dict.set_item("value", value.as_str())?;
            }
            Sp3WriteError::TextTooWide {
                field,
                columns,
                value,
            } => {
                dict.set_item("field", *field)?;
                dict.set_item("columns", *columns)?;
                dict.set_item("value", value.as_str())?;
            }
            Sp3WriteError::IntegerTooWide {
                field,
                columns,
                value,
            } => {
                dict.set_item("field", *field)?;
                dict.set_item("columns", *columns)?;
                dict.set_item("value", *value)?;
            }
            Sp3WriteError::NonFinite { field } => {
                dict.set_item("field", *field)?;
            }
            Sp3WriteError::NumberTooWide {
                field,
                columns,
                decimals,
                value,
            }
            | Sp3WriteError::PrecisionNotRepresentable {
                field,
                columns,
                decimals,
                value,
            } => {
                dict.set_item("field", *field)?;
                dict.set_item("columns", *columns)?;
                dict.set_item("decimals", *decimals)?;
                dict.set_item("value", *value)?;
            }
            Sp3WriteError::YearNotRepresentable { epoch_index, year } => {
                dict.set_item("epoch_index", *epoch_index)?;
                dict.set_item("year", *year)?;
            }
            Sp3WriteError::EpochNotRestatable {
                epoch_index,
                field_seconds,
                residual_s,
            } => {
                dict.set_item("epoch_index", *epoch_index)?;
                dict.set_item("field_seconds", *field_seconds)?;
                dict.set_item("residual_s", (!residual_s.is_nan()).then_some(*residual_s))?;
            }
            Sp3WriteError::EpochTimeScaleMismatch {
                epoch_index,
                epoch_scale,
                header_scale,
            } => {
                dict.set_item("epoch_index", *epoch_index)?;
                dict.set_item("epoch_scale", PyTimeScale::from(*epoch_scale))?;
                dict.set_item("header_scale", PyTimeScale::from(*header_scale))?;
            }
            Sp3WriteError::HeaderTimeScaleMismatch {
                time_system,
                time_scale,
            } => {
                dict.set_item("time_system", time_system.label())?;
                dict.set_item("time_scale", PyTimeScale::from(*time_scale))?;
            }
            Sp3WriteError::EpochCountMismatch { declared, epochs } => {
                dict.set_item("declared", *declared)?;
                dict.set_item("epochs", *epochs)?;
            }
            Sp3WriteError::AccuracyCodeCountMismatch { satellites, codes } => {
                dict.set_item("satellites", *satellites)?;
                dict.set_item("codes", *codes)?;
            }
            Sp3WriteError::AccuracyNotRepresentable {
                sat,
                epoch_index,
                component,
                exponent,
            } => {
                dict.set_item("satellite", sat.to_string())?;
                dict.set_item("epoch_index", *epoch_index)?;
                dict.set_item("component", *component)?;
                dict.set_item("exponent", *exponent)?;
            }
            Sp3WriteError::AccuracyRecordMismatch { sat, epoch_index }
            | Sp3WriteError::AccuracyBasisMissing { sat, epoch_index } => {
                dict.set_item("satellite", sat.to_string())?;
                dict.set_item("epoch_index", *epoch_index)?;
            }
            Sp3WriteError::DuplicateSatellite { sat } => {
                dict.set_item("satellite", sat.to_string())?;
            }
            Sp3WriteError::SatelliteNotRepresentable { sat } => {
                // The satellite has no `01`..`99` token, so its system and
                // number are given apart from the rendered text.
                dict.set_item("satellite", sat.to_string())?;
                dict.set_item("system", PyGnssSystem::from(sat.system))?;
                dict.set_item("prn", sat.prn)?;
            }
            Sp3WriteError::EpochArrayLengthMismatch {
                field,
                epochs,
                entries,
            } => {
                dict.set_item("field", *field)?;
                dict.set_item("epochs", *epochs)?;
                dict.set_item("entries", *entries)?;
            }
            Sp3WriteError::UndeclaredSatelliteRecord { sat, epoch_index }
            | Sp3WriteError::ConflictingRecords { sat, epoch_index } => {
                dict.set_item("satellite", sat.to_string())?;
                dict.set_item("epoch_index", *epoch_index)?;
            }
            Sp3WriteError::VelocityStateInPositionProduct {
                field,
                sat,
                epoch_index,
            }
            | Sp3WriteError::RecordValueNonFinite {
                field,
                sat,
                epoch_index,
            } => {
                dict.set_item("field", *field)?;
                dict.set_item("satellite", sat.to_string())?;
                dict.set_item("epoch_index", *epoch_index)?;
            }
            Sp3WriteError::RecordValueTooWide {
                field,
                sat,
                epoch_index,
                columns,
                decimals,
                column_value,
            } => {
                dict.set_item("field", *field)?;
                dict.set_item("satellite", sat.to_string())?;
                dict.set_item("epoch_index", *epoch_index)?;
                dict.set_item("columns", *columns)?;
                dict.set_item("decimals", *decimals)?;
                dict.set_item("column_value", *column_value)?;
            }
            Sp3WriteError::RecordValueNotRepresentable {
                field,
                sat,
                epoch_index,
                columns,
                decimals,
                stored,
                column_value,
            } => {
                dict.set_item("field", *field)?;
                dict.set_item("satellite", sat.to_string())?;
                dict.set_item("epoch_index", *epoch_index)?;
                dict.set_item("columns", *columns)?;
                dict.set_item("decimals", *decimals)?;
                dict.set_item("stored", *stored)?;
                dict.set_item("column_value", *column_value)?;
            }
            Sp3WriteError::RecordReadsAsAbsent {
                field,
                sat,
                epoch_index,
                column_value,
            } => {
                dict.set_item("field", *field)?;
                dict.set_item("satellite", sat.to_string())?;
                dict.set_item("epoch_index", *epoch_index)?;
                dict.set_item("column_value", *column_value)?;
            }
            Sp3WriteError::RecordFieldsDisagree {
                field,
                sat,
                epoch_index,
                stored,
                native,
            } => {
                dict.set_item("field", *field)?;
                dict.set_item("satellite", sat.to_string())?;
                dict.set_item("epoch_index", *epoch_index)?;
                dict.set_item("stored", *stored)?;
                dict.set_item("native", *native)?;
            }
            other => {
                dict.set_item("debug", format!("{other:?}"))?;
            }
        }
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!(
            "Sp3WriteErrorDetail(kind=\"{}\", message={:?})",
            self.kind(),
            self.message()
        )
    }

    fn __eq__(&self, other: &PySp3WriteErrorDetail) -> bool {
        self.inner == other.inner
    }
}

/// Map an SP3 write refusal into `Sp3WriteError`, carrying its typed payload
/// as `detail`.
pub(crate) fn to_sp3_write_err(py: Python<'_>, err: Sp3WriteError) -> PyErr {
    let ty = match sp3_write_error_type(py) {
        Ok(ty) => ty,
        Err(e) => return e,
    };
    let py_err = PyErr::from_type(ty, err.to_string());
    let detail = match PySp3WriteErrorDetail::from(err).into_pyobject(py) {
        Ok(detail) => detail,
        Err(e) => return e,
    };
    if let Err(e) = py_err.exception(py).setattr("detail", detail) {
        return e;
    }
    py_err
}

/// Map a per-record lookup failure: an epoch past the end is `IndexError`, a
/// satellite with no such record at that epoch is `KeyError`.
fn record_lookup_error(err: CoreError, epoch_index: usize, what: &str) -> PyErr {
    let python_error = match &err {
        CoreError::EpochOutOfRange => {
            PyIndexError::new_err(format!("epoch index {epoch_index} out of range"))
        }
        CoreError::UnknownSatellite(id) => PyKeyError::new_err(format!(
            "satellite {id} has no {what} at epoch {epoch_index}"
        )),
        other => to_solve_err(other.to_string()),
    };
    let python_error = attach_core_error_detail(python_error, &err);
    Python::with_gil(|py| {
        let value = python_error.exception(py);
        if let Ok(detail) = value.getattr("detail") {
            if let Ok(detail) = detail.downcast::<PyDict>() {
                if let Err(error) = detail.set_item("epoch_index", epoch_index) {
                    return error;
                }
            }
        }
        python_error
    })
}

/// One precise-ephemeris sample: a satellite's ECEF position (and optional
/// clock) at one epoch, in SI units.
///
/// This is the canonical serialization-independent element behind
/// [`PreciseEphemerisSamples`]. `position_ecef_m` is the ITRF/IGS ECEF position
/// in metres; `clock_s` is the satellite clock offset in seconds, `None` when
/// the source carried no clock estimate. `clock_event` mirrors the SP3 `E`
/// clock-event flag: `True` marks a clock discontinuity, splitting the
/// interpolated clock arc there. The epoch is carried as seconds since J2000 in
/// the sample's own `time_scale`.
#[pyclass(module = "sidereon._sidereon", name = "PreciseEphemerisSample")]
#[derive(Clone)]
pub struct PyPreciseEphemerisSample {
    inner: PreciseEphemerisSample,
    scalar_epoch_seconds: Option<f64>,
}

impl From<PreciseEphemerisSample> for PyPreciseEphemerisSample {
    fn from(inner: PreciseEphemerisSample) -> Self {
        Self {
            inner,
            scalar_epoch_seconds: None,
        }
    }
}

impl PyPreciseEphemerisSample {
    pub(crate) fn to_core(&self) -> PreciseEphemerisSample {
        self.inner
    }
}

#[pymethods]
impl PyPreciseEphemerisSample {
    /// Build one precise-ephemeris sample.
    ///
    /// `satellite` is a canonical token such as `"G01"`, `epoch_j2000_seconds`
    /// is the sample epoch in `time_scale`, `position_ecef_m` is a length-3 ECEF
    /// position in metres, and `clock_s` is the optional clock offset in seconds.
    /// Set `clock_event=True` to reconstruct an epoch that carries the SP3 `E`
    /// clock reset.
    #[new]
    #[pyo3(signature = (
        satellite,
        epoch_j2000_seconds,
        position_ecef_m,
        clock_s=None,
        *,
        time_scale=PyTimeScale::GPST,
        clock_event=false,
    ))]
    fn new(
        satellite: &str,
        epoch_j2000_seconds: f64,
        position_ecef_m: [f64; 3],
        clock_s: Option<f64>,
        time_scale: PyTimeScale,
        clock_event: bool,
    ) -> PyResult<Self> {
        let sat = parse_sat(satellite)?;
        let epoch = instant_from_j2000_seconds(epoch_j2000_seconds, time_scale.into())?;
        let mut inner = PreciseEphemerisSample::new(sat, epoch, position_ecef_m, clock_s);
        inner.clock_event = clock_event;
        Ok(Self {
            inner,
            scalar_epoch_seconds: Some(epoch_j2000_seconds),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (satellite, epoch, position_ecef_m, clock_s=None, *, clock_event=false))]
    fn from_instant(
        satellite: &str,
        epoch: &PyClockInstant,
        position_ecef_m: [f64; 3],
        clock_s: Option<f64>,
        clock_event: bool,
    ) -> PyResult<Self> {
        let mut inner = PreciseEphemerisSample::new(
            parse_sat(satellite)?,
            epoch.to_core(),
            position_ecef_m,
            clock_s,
        );
        inner.clock_event = clock_event;
        Ok(Self {
            inner,
            scalar_epoch_seconds: epoch.scalar_epoch_seconds(),
        })
    }

    /// Satellite token, e.g. `"G01"`.
    #[getter]
    fn satellite(&self) -> String {
        self.inner.sat.to_string()
    }

    /// Sample epoch as seconds since J2000, in `time_scale`.
    #[getter]
    fn epoch_j2000_seconds(&self) -> f64 {
        self.scalar_epoch_seconds
            .or_else(|| split_epoch_j2000_seconds(self.inner.epoch))
            .unwrap_or(f64::NAN)
    }

    #[getter]
    fn epoch(&self) -> PyClockInstant {
        PyClockInstant::from_core_with_scalar_epoch(self.inner.epoch, self.scalar_epoch_seconds)
    }

    /// Time scale the epoch is expressed in.
    #[getter]
    fn time_scale(&self) -> PyTimeScale {
        self.inner.epoch.scale.into()
    }

    /// ECEF position as a numpy `(3,)` array, metres.
    #[getter]
    fn position_ecef_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.position_ecef_m)
    }

    /// Clock offset in seconds, or `None` when the source carried no estimate.
    #[getter]
    fn clock_s(&self) -> Option<f64> {
        self.inner.clock_s
    }

    /// Whether this epoch carries the SP3 `E` clock-event flag.
    #[getter]
    fn clock_event(&self) -> bool {
        self.inner.clock_event
    }

    fn __repr__(&self) -> String {
        format!(
            "PreciseEphemerisSample(satellite={:?}, epoch_j2000_seconds={}, clock_s={:?}, clock_event={})",
            self.inner.sat.to_string(),
            self.epoch_j2000_seconds(),
            self.inner.clock_s,
            self.inner.clock_event
        )
    }
}

/// One ECEF precise-ephemeris position and velocity sample.
#[pyclass(module = "sidereon._sidereon", name = "PreciseEphemerisStateSample")]
#[derive(Clone)]
pub struct PyPreciseEphemerisStateSample {
    inner: PreciseEphemerisStateSample,
    scalar_epoch_seconds: Option<f64>,
}

impl From<PreciseEphemerisStateSample> for PyPreciseEphemerisStateSample {
    fn from(inner: PreciseEphemerisStateSample) -> Self {
        Self {
            inner,
            scalar_epoch_seconds: None,
        }
    }
}

impl PyPreciseEphemerisStateSample {
    pub(crate) fn to_core(&self) -> PreciseEphemerisStateSample {
        self.inner
    }
}

#[pymethods]
impl PyPreciseEphemerisStateSample {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        satellite,
        epoch_j2000_seconds,
        position_ecef_m,
        velocity_ecef_m_s,
        clock_s=None,
        clock_rate_s_s=None,
        *,
        time_scale=PyTimeScale::GPST,
        clock_event=false,
    ))]
    fn new(
        satellite: &str,
        epoch_j2000_seconds: f64,
        position_ecef_m: [f64; 3],
        velocity_ecef_m_s: [f64; 3],
        clock_s: Option<f64>,
        clock_rate_s_s: Option<f64>,
        time_scale: PyTimeScale,
        clock_event: bool,
    ) -> PyResult<Self> {
        let sat = parse_sat(satellite)?;
        let epoch = instant_from_j2000_seconds(epoch_j2000_seconds, time_scale.into())?;
        let mut inner = PreciseEphemerisStateSample::new(
            sat,
            epoch,
            position_ecef_m,
            velocity_ecef_m_s,
            clock_s,
            clock_rate_s_s,
        );
        inner.clock_event = clock_event;
        Ok(Self {
            inner,
            scalar_epoch_seconds: Some(epoch_j2000_seconds),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        satellite,
        epoch,
        position_ecef_m,
        velocity_ecef_m_s,
        clock_s=None,
        clock_rate_s_s=None,
        *,
        clock_event=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_instant(
        satellite: &str,
        epoch: &PyClockInstant,
        position_ecef_m: [f64; 3],
        velocity_ecef_m_s: [f64; 3],
        clock_s: Option<f64>,
        clock_rate_s_s: Option<f64>,
        clock_event: bool,
    ) -> PyResult<Self> {
        let mut inner = PreciseEphemerisStateSample::new(
            parse_sat(satellite)?,
            epoch.to_core(),
            position_ecef_m,
            velocity_ecef_m_s,
            clock_s,
            clock_rate_s_s,
        );
        inner.clock_event = clock_event;
        Ok(Self {
            inner,
            scalar_epoch_seconds: epoch.scalar_epoch_seconds(),
        })
    }

    #[getter]
    fn satellite(&self) -> String {
        self.inner.sat.to_string()
    }

    #[getter]
    fn epoch_j2000_seconds(&self) -> f64 {
        self.scalar_epoch_seconds
            .or_else(|| split_epoch_j2000_seconds(self.inner.epoch))
            .unwrap_or(f64::NAN)
    }

    #[getter]
    fn epoch(&self) -> PyClockInstant {
        PyClockInstant::from_core_with_scalar_epoch(self.inner.epoch, self.scalar_epoch_seconds)
    }

    #[getter]
    fn time_scale(&self) -> PyTimeScale {
        self.inner.epoch.scale.into()
    }

    #[getter]
    fn position_ecef_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.position_ecef_m)
    }

    #[getter]
    fn velocity_ecef_m_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.velocity_ecef_m_s)
    }

    #[getter]
    fn clock_s(&self) -> Option<f64> {
        self.inner.clock_s
    }

    #[getter]
    fn clock_rate_s_s(&self) -> Option<f64> {
        self.inner.clock_rate_s_s
    }

    #[getter]
    fn clock_event(&self) -> bool {
        self.inner.clock_event
    }

    fn __repr__(&self) -> String {
        format!(
            "PreciseEphemerisStateSample(satellite={:?}, epoch_j2000_seconds={}, clock_s={:?}, clock_event={})",
            self.inner.sat.to_string(),
            self.epoch_j2000_seconds(),
            self.inner.clock_s,
            self.inner.clock_event
        )
    }
}

/// A precise-ephemeris source built from samples rather than parsed SP3 text.
///
/// Construct with [`PreciseEphemerisSamples.from_samples`] and pass the source
/// to [`predict_ranges`](crate). Positions and clocks follow parsed SP3 rules.
#[pyclass(module = "sidereon._sidereon", name = "PreciseEphemerisSamples")]
pub struct PyPreciseEphemerisSamples {
    pub(crate) inner: PreciseEphemerisSamples,
}

#[pymethods]
impl PyPreciseEphemerisSamples {
    /// Build a source from a sequence of [`PreciseEphemerisSample`].
    ///
    /// Samples are grouped by satellite in supplied order and validated.
    /// Raises `PreciseSamplesError` for validation failures. `kind` names
    /// the core variant and `satellite` is populated for satellite-specific
    /// failures.
    #[staticmethod]
    #[pyo3(signature = (samples, gap_threshold_factor = None))]
    fn from_samples(
        py: Python<'_>,
        samples: Vec<Py<PyPreciseEphemerisSample>>,
        gap_threshold_factor: Option<f64>,
    ) -> PyResult<Self> {
        let samples = samples.iter().map(|s| s.borrow(py).to_core());
        let mut inner = PreciseEphemerisSamples::from_samples(samples)
            .map_err(|error| precise_samples_error(py, error))?;
        if let Some(factor) = gap_threshold_factor {
            let options = with_gap_factor(inner.interpolation_options(), factor)?;
            inner = inner.with_interpolation_options(options);
        }
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_samples_with_accuracy(
        py: Python<'_>,
        samples: Vec<Py<PyPreciseEphemerisSample>>,
        accuracy: Vec<Py<PyPreciseEphemerisAccuracySample>>,
    ) -> PyResult<Self> {
        let samples = samples.iter().map(|sample| sample.borrow(py).to_core());
        let accuracy = accuracy.iter().map(|item| item.borrow(py).to_core());
        let inner = PreciseEphemerisSamples::from_samples_with_accuracy(samples, accuracy)
            .map_err(|error| precise_samples_error(py, error))?;
        Ok(Self { inner })
    }

    /// Build a source with orbit nodes at the epochs of the samples and per-arc
    /// cubic clocks.
    #[staticmethod]
    fn from_cubic_clock_samples(
        py: Python<'_>,
        samples: Vec<Py<PyPreciseEphemerisSample>>,
    ) -> PyResult<Self> {
        let samples = samples.iter().map(|sample| sample.borrow(py).to_core());
        let inner = PreciseEphemerisSamples::from_cubic_clock_samples(samples)
            .map_err(|error| precise_samples_error(py, error))?;
        Ok(Self { inner })
    }

    /// Build a cubic clock source with identity-aligned accuracy sidecars.
    #[staticmethod]
    fn from_cubic_clock_samples_with_accuracy(
        py: Python<'_>,
        samples: Vec<Py<PyPreciseEphemerisSample>>,
        accuracy: Vec<Py<PyPreciseEphemerisAccuracySample>>,
    ) -> PyResult<Self> {
        let samples = samples.iter().map(|sample| sample.borrow(py).to_core());
        let accuracy = accuracy.iter().map(|item| item.borrow(py).to_core());
        let inner =
            PreciseEphemerisSamples::from_cubic_clock_samples_with_accuracy(samples, accuracy)
                .map_err(|error| precise_samples_error(py, error))?;
        Ok(Self { inner })
    }

    /// SP3 interpolation gap threshold factor carried by this source.
    #[getter]
    fn gap_threshold_factor(&self) -> f64 {
        self.inner.interpolation_options().gap_threshold_factor()
    }

    /// Return a copy of these samples with an explicit gap threshold factor.
    fn with_interpolation_options(&self, gap_threshold_factor: f64) -> PyResult<Self> {
        let options = with_gap_factor(self.inner.interpolation_options(), gap_threshold_factor)?;
        Ok(Self {
            inner: self.inner.clone().with_interpolation_options(options),
        })
    }

    /// Whether the functions that return a state give an extrapolated one
    /// outside the records of a satellite.
    #[getter]
    fn extrapolate(&self) -> bool {
        self.inner.interpolation_options().extrapolate()
    }

    /// Return a copy whose state functions extrapolate or not.
    ///
    /// Without extrapolation, the default, they raise `SolveError` before the
    /// first and after the last record of a satellite. With it they reach 900
    /// seconds outside by the default gap policy, with an error that can reach
    /// decimetres. Positioning solves extrapolate in either case and name the
    /// satellites in `extrapolated_sats`.
    fn with_extrapolate(&self, extrapolate: bool) -> Self {
        let options = self
            .inner
            .interpolation_options()
            .with_extrapolate(extrapolate);
        Self {
            inner: self.inner.clone().with_interpolation_options(options),
        }
    }

    /// Time scale every sample epoch is expressed in.
    #[getter]
    fn time_scale(&self) -> PyTimeScale {
        self.inner.time_scale().into()
    }

    /// Satellite tokens this source can interpolate, ascending.
    #[getter]
    fn satellites(&self) -> Vec<String> {
        self.inner.satellites().map(|sat| sat.to_string()).collect()
    }

    fn velocity_selected_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
        selection_j2000_s: f64,
    ) -> PyResult<[f64; 3]> {
        source_velocity_selected_at_epoch_query(&self.inner, satellite, epoch, selection_j2000_s)
    }

    fn __repr__(&self) -> String {
        format!(
            "PreciseEphemerisSamples(satellites={})",
            self.inner.satellites().count()
        )
    }
}

/// A reusable precise-ephemeris interpolant with cached per-satellite nodes.
///
/// Build it once from an [`Sp3`] product, from raw [`PreciseEphemerisSample`]
/// rows, or from an existing [`PreciseEphemerisSamples`] source. State queries
/// use seconds since J2000 in the source time scale and return ECEF metres plus
/// optional clock seconds, matching the scalar precise-ephemeris evaluator.
#[pyclass(module = "sidereon._sidereon", name = "PreciseEphemerisInterpolant")]
#[derive(Clone)]
pub struct PyPreciseEphemerisInterpolant {
    pub(crate) inner: PreciseEphemerisInterpolant,
}

#[pymethods]
impl PyPreciseEphemerisInterpolant {
    /// Build a cached interpolant from a parsed SP3 product.
    #[staticmethod]
    #[pyo3(signature = (source, gap_threshold_factor = None))]
    fn from_sp3(source: &PySp3, gap_threshold_factor: Option<f64>) -> PyResult<Self> {
        let mut inner = PreciseEphemerisInterpolant::from_sp3(&source.inner);
        if let Some(factor) = gap_threshold_factor {
            let options = with_gap_factor(inner.interpolation_options(), factor)?;
            inner = inner.with_interpolation_options(options);
        }
        Ok(Self { inner })
    }

    /// Rebuild the product's orbit and linear clock interpolant from samples.
    /// Split UTC and GLONASS epoch labels retain their leap seconds.
    #[staticmethod]
    fn from_sp3_samples(
        py: Python<'_>,
        samples: Vec<Py<PyPreciseEphemerisSample>>,
    ) -> PyResult<Self> {
        let samples = samples.iter().map(|sample| sample.borrow(py).to_core());
        let inner = PreciseEphemerisInterpolant::from_sp3_samples(samples)
            .map_err(|error| precise_interpolant_error(py, error))?;
        Ok(Self { inner })
    }

    /// Build a cached interpolant directly from precise-ephemeris samples.
    #[staticmethod]
    #[pyo3(signature = (samples, gap_threshold_factor = None))]
    fn from_samples(
        py: Python<'_>,
        samples: Vec<Py<PyPreciseEphemerisSample>>,
        gap_threshold_factor: Option<f64>,
    ) -> PyResult<Self> {
        let samples = samples.iter().map(|s| s.borrow(py).to_core());
        let mut inner = PreciseEphemerisInterpolant::from_samples(samples)
            .map_err(|error| precise_interpolant_error(py, error))?;
        if let Some(factor) = gap_threshold_factor {
            let options = with_gap_factor(inner.interpolation_options(), factor)?;
            inner = inner.with_interpolation_options(options);
        }
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_samples_with_accuracy(
        py: Python<'_>,
        samples: Vec<Py<PyPreciseEphemerisSample>>,
        accuracy: Vec<Py<PyPreciseEphemerisAccuracySample>>,
    ) -> PyResult<Self> {
        let samples = samples.iter().map(|sample| sample.borrow(py).to_core());
        let accuracy = accuracy.iter().map(|item| item.borrow(py).to_core());
        let inner = PreciseEphemerisInterpolant::from_samples_with_accuracy(samples, accuracy)
            .map_err(|error| precise_interpolant_error(py, error))?;
        Ok(Self { inner })
    }

    /// Build a cached interpolant from an existing sample-backed source.
    #[staticmethod]
    #[pyo3(signature = (source, gap_threshold_factor = None))]
    fn from_precise_ephemeris_samples(
        source: &PyPreciseEphemerisSamples,
        gap_threshold_factor: Option<f64>,
    ) -> PyResult<Self> {
        let mut inner = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&source.inner);
        if let Some(factor) = gap_threshold_factor {
            let options = with_gap_factor(inner.interpolation_options(), factor)?;
            inner = inner.with_interpolation_options(options);
        }
        Ok(Self { inner })
    }

    /// SP3 interpolation gap threshold factor carried by this interpolant.
    #[getter]
    fn gap_threshold_factor(&self) -> f64 {
        self.inner.interpolation_options().gap_threshold_factor()
    }

    /// Return a copy of this interpolant with an explicit gap threshold factor.
    fn with_interpolation_options(&self, gap_threshold_factor: f64) -> PyResult<Self> {
        let options = with_gap_factor(self.inner.interpolation_options(), gap_threshold_factor)?;
        Ok(Self {
            inner: self.inner.clone().with_interpolation_options(options),
        })
    }

    /// Whether the functions that return a state give an extrapolated one
    /// outside the records of a satellite.
    #[getter]
    fn extrapolate(&self) -> bool {
        self.inner.interpolation_options().extrapolate()
    }

    /// Return a copy whose state functions extrapolate or not.
    ///
    /// Without extrapolation, the default, they raise `SolveError` before the
    /// first and after the last record of a satellite. With it they reach 900
    /// seconds outside by the default gap policy, with an error that can reach
    /// decimetres. Positioning solves extrapolate in either case and name the
    /// satellites in `extrapolated_sats`.
    fn with_extrapolate(&self, extrapolate: bool) -> Self {
        let options = self
            .inner
            .interpolation_options()
            .with_extrapolate(extrapolate);
        Self {
            inner: self.inner.clone().with_interpolation_options(options),
        }
    }

    /// Time scale of the source epochs used to build this handle.
    #[getter]
    fn time_scale(&self) -> PyTimeScale {
        self.inner.time_scale().into()
    }

    /// Satellite tokens this handle can interpolate, ascending.
    #[getter]
    fn satellites(&self) -> Vec<String> {
        self.inner.satellites().map(|sat| sat.to_string()).collect()
    }

    /// Interpolate one satellite state at seconds since J2000.
    ///
    /// Returns an [`Sp3State`] whose position is ECEF metres and whose clock is
    /// seconds or `None`. Raises `ValueError` for a malformed satellite token and
    /// `SolveError` for out-of-coverage or missing-source cases.
    fn position_at_j2000_seconds(
        &self,
        satellite: &str,
        epoch_j2000_s: f64,
    ) -> PyResult<PySp3State> {
        let sat = parse_sat(satellite)?;
        let state = self
            .inner
            .position_at_j2000_seconds(sat, epoch_j2000_s)
            .map_err(|error| attach_core_error_detail(to_solve_err(error.to_string()), &error))?;
        Ok(PySp3State::from_state(state))
    }

    fn position_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
    ) -> PyResult<PySp3State> {
        let sat = parse_sat(satellite)?;
        self.inner
            .position_at_epoch_query(sat, &epoch.inner)
            .map(PySp3State::from_state)
            .map_err(|error| attach_core_error_detail(to_solve_err(error.to_string()), &error))
    }

    fn selected_state_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
        selection_epoch: &PyExactEpochQuery,
    ) -> PyResult<Option<PyEphemerisQueryState>> {
        source_state_at_epoch_query(&self.inner, satellite, epoch, selection_epoch)
    }

    fn transmit_epoch_clock_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
        selection_epoch: &PyExactEpochQuery,
    ) -> PyResult<Option<(f64, Option<&'static str>)>> {
        source_transmit_clock_at_epoch_query(&self.inner, satellite, epoch, selection_epoch)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        satellite: &str,
        state_epoch: &PyExactEpochQuery,
        selection_epoch: &PyExactEpochQuery,
    ) -> PyResult<f64> {
        source_variance_at_epoch_query(&self.inner, satellite, state_epoch, selection_epoch)
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
        position_ecef_m: [f64; 3],
    ) -> PyResult<PyClockRelativity> {
        source_clock_relativity_at_epoch_query(&self.inner, satellite, epoch, position_ecef_m)
    }

    fn query_time_scale(&self) -> Option<PyTimeScale> {
        source_query_time_scale(&self.inner)
    }

    #[pyo3(signature = (satellite, t_j2000_s, selection_j2000_s=None))]
    fn try_position_optional_clock_selected_at_j2000_s(
        &self,
        satellite: &str,
        t_j2000_s: f64,
        selection_j2000_s: Option<f64>,
    ) -> PyResult<Option<PyPositionOptionalClock>> {
        source_position_optional_clock_selected_at_j2000_s(
            &self.inner,
            satellite,
            t_j2000_s,
            selection_j2000_s,
        )
    }

    fn velocity_selected_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
        selection_j2000_s: f64,
    ) -> PyResult<[f64; 3]> {
        source_velocity_selected_at_epoch_query(&self.inner, satellite, epoch, selection_j2000_s)
    }

    /// Evaluate ECEF states for parallel satellite and epoch arrays.
    ///
    /// `satellites[i]` is evaluated at `epochs_j2000_s[i]`. The result keeps
    /// contiguous position and clock arrays plus per-element status and error
    /// text and structured details.
    fn observable_states_at_j2000_s(
        &self,
        satellites: Vec<String>,
        epochs_j2000_s: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<PyObservableStateBatch> {
        let satellites = parse_satellites(&satellites)?;
        let epochs = epochs_j2000_s
            .as_slice()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.inner
            .observable_states_at_j2000_s(&satellites, epochs)
            .map(PyObservableStateBatch::from)
            .map_err(observable_state_batch_error)
    }

    /// Evaluate ECEF states for many satellites at one shared J2000-second epoch.
    fn observable_states_at_shared_j2000_s(
        &self,
        satellites: Vec<String>,
        epoch_j2000_s: f64,
    ) -> PyResult<PyObservableStateBatch> {
        let satellites = parse_satellites(&satellites)?;
        Ok(self
            .inner
            .observable_states_at_shared_j2000_s(&satellites, epoch_j2000_s)
            .into())
    }

    fn __repr__(&self) -> String {
        format!(
            "PreciseEphemerisInterpolant(satellites={})",
            self.inner.satellites().count()
        )
    }
}

/// Precise-interpolant artifact opened from canonical store bytes.
#[pyclass(module = "sidereon._sidereon", name = "PreciseInterpolantArtifact")]
pub struct PyPreciseInterpolantArtifact {
    pub(crate) inner: MmapPreciseEphemerisInterpolant<'static>,
}

impl PyPreciseInterpolantArtifact {
    fn from_vec(bytes: Vec<u8>, extrapolate: bool) -> PyResult<Self> {
        let truncated = artifact_looks_truncated(&bytes);
        MmapPreciseEphemerisInterpolant::from_vec(bytes)
            .map(|inner| Self {
                inner: inner.with_extrapolate(extrapolate),
            })
            .map_err(|err| precise_artifact_error(err, truncated))
    }
}

#[pymethods]
impl PyPreciseInterpolantArtifact {
    /// Open an owned artifact from Python bytes.
    ///
    /// `extrapolate` is that of `PreciseEphemerisInterpolant.with_extrapolate`; the
    /// artifact does not hold it.
    #[staticmethod]
    #[pyo3(signature = (source, *, extrapolate=sidereon_core::ephemeris::Sp3InterpolationOptions::default().extrapolate()), text_signature = "(source, *, extrapolate=False)")]
    fn from_bytes(source: &Bound<'_, PyAny>, extrapolate: bool) -> PyResult<Self> {
        if let Ok(bytes) = source.downcast::<PyBytes>() {
            return Self::from_vec(bytes.as_bytes().to_vec(), extrapolate);
        }
        if let Ok(buf) = source.downcast::<PyByteArray>() {
            // SAFETY: the bytes are copied before control returns to Python.
            return Self::from_vec(unsafe { buf.as_bytes() }.to_vec(), extrapolate);
        }
        Err(PyTypeError::new_err(
            "PreciseInterpolantArtifact.from_bytes expects bytes or bytearray",
        ))
    }

    /// Read and open an artifact from a filesystem path.
    #[staticmethod]
    #[pyo3(signature = (path, *, extrapolate=sidereon_core::ephemeris::Sp3InterpolationOptions::default().extrapolate()), text_signature = "(path, *, extrapolate=False)")]
    fn from_path(path: PathBuf, extrapolate: bool) -> PyResult<Self> {
        let bytes = std::fs::read(&path)?;
        Self::from_vec(bytes, extrapolate)
    }

    /// Open an artifact from disk using a caller-attested checksum.
    ///
    /// The claim must fit an unsigned 64-bit integer and match the checksum in
    /// the artifact header. The payload is not hashed; call [`Self.verify`] to
    /// escalate the handle to verified provenance.
    #[staticmethod]
    #[pyo3(signature = (path, claimed_checksum64, *, extrapolate=sidereon_core::ephemeris::Sp3InterpolationOptions::default().extrapolate()), text_signature = "(path, claimed_checksum64, *, extrapolate=False)")]
    fn from_path_attested(
        path: PathBuf,
        claimed_checksum64: &Bound<'_, PyAny>,
        extrapolate: bool,
    ) -> PyResult<Self> {
        let claimed_checksum64 = parse_claimed_checksum64(claimed_checksum64)?;
        MmapPreciseEphemerisInterpolant::from_path_attested(path, claimed_checksum64)
            .map(|inner| Self {
                inner: inner.with_extrapolate(extrapolate),
            })
            .map_err(precise_artifact_path_error)
    }

    /// Artifact byte length.
    #[getter]
    fn byte_len(&self) -> usize {
        self.inner.as_bytes().len()
    }

    /// File-level checksum stored by the artifact format.
    #[getter]
    fn checksum64(&self) -> u64 {
        self.inner.checksum64()
    }

    /// Whether the checksum was measured by the library or attested by the
    /// caller.
    #[getter]
    fn digest_provenance(&self) -> &'static str {
        match self.inner.digest_provenance() {
            DigestProvenance::Verified => "verified",
            DigestProvenance::Attested => "attested",
        }
    }

    /// Verify file-level and per-satellite payload checksums for this handle.
    ///
    /// Success changes [`Self.digest_provenance`] to `"verified"`.
    fn verify(&mut self) -> PyResult<()> {
        self.inner
            .verify()
            .map_err(precise_artifact_error_without_bytes)
    }

    /// Time scale of the stored epoch axis.
    #[getter]
    fn time_scale(&self) -> PyTimeScale {
        self.inner.time_scale().into()
    }

    /// SP3 interpolation gap threshold factor read from the artifact header.
    #[getter]
    fn gap_threshold_factor(&self) -> f64 {
        self.inner.interpolation_options().gap_threshold_factor()
    }

    /// Whether the state functions extrapolate outside the records of a satellite.
    #[getter]
    fn extrapolate(&self) -> bool {
        self.inner.interpolation_options().extrapolate()
    }

    /// Satellite tokens present in the artifact.
    #[getter]
    fn satellites(&self) -> Vec<String> {
        self.inner
            .satellites()
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    /// Copy the backing artifact bytes into a Python `bytes` object.
    fn as_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.inner.as_bytes())
    }

    /// Interpolate one satellite state at seconds since J2000.
    fn position_at_j2000_seconds(
        &self,
        satellite: &str,
        epoch_j2000_s: f64,
    ) -> PyResult<PySp3State> {
        let sat = parse_sat(satellite)?;
        let state = self
            .inner
            .position_at_j2000_seconds(sat, epoch_j2000_s)
            .map_err(|error| attach_core_error_detail(to_solve_err(error.to_string()), &error))?;
        Ok(PySp3State::from_state(state))
    }

    fn position_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
    ) -> PyResult<PySp3State> {
        let sat = parse_sat(satellite)?;
        self.inner
            .position_at_epoch_query(sat, &epoch.inner)
            .map(PySp3State::from_state)
            .map_err(|error| attach_core_error_detail(to_solve_err(error.to_string()), &error))
    }

    fn selected_state_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
        selection_epoch: &PyExactEpochQuery,
    ) -> PyResult<Option<PyEphemerisQueryState>> {
        source_state_at_epoch_query(&self.inner, satellite, epoch, selection_epoch)
    }

    fn transmit_epoch_clock_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
        selection_epoch: &PyExactEpochQuery,
    ) -> PyResult<Option<(f64, Option<&'static str>)>> {
        source_transmit_clock_at_epoch_query(&self.inner, satellite, epoch, selection_epoch)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        satellite: &str,
        state_epoch: &PyExactEpochQuery,
        selection_epoch: &PyExactEpochQuery,
    ) -> PyResult<f64> {
        source_variance_at_epoch_query(&self.inner, satellite, state_epoch, selection_epoch)
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
        position_ecef_m: [f64; 3],
    ) -> PyResult<PyClockRelativity> {
        source_clock_relativity_at_epoch_query(&self.inner, satellite, epoch, position_ecef_m)
    }

    fn query_time_scale(&self) -> Option<PyTimeScale> {
        source_query_time_scale(&self.inner)
    }

    #[pyo3(signature = (satellite, t_j2000_s, selection_j2000_s=None))]
    fn try_position_optional_clock_selected_at_j2000_s(
        &self,
        satellite: &str,
        t_j2000_s: f64,
        selection_j2000_s: Option<f64>,
    ) -> PyResult<Option<PyPositionOptionalClock>> {
        source_position_optional_clock_selected_at_j2000_s(
            &self.inner,
            satellite,
            t_j2000_s,
            selection_j2000_s,
        )
    }

    fn velocity_selected_at_epoch_query(
        &self,
        satellite: &str,
        epoch: &PyExactEpochQuery,
        selection_j2000_s: f64,
    ) -> PyResult<[f64; 3]> {
        source_velocity_selected_at_epoch_query(&self.inner, satellite, epoch, selection_j2000_s)
    }

    /// Evaluate ECEF states for parallel satellite and epoch arrays.
    fn observable_states_at_j2000_s(
        &self,
        satellites: Vec<String>,
        epochs_j2000_s: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<PyObservableStateBatch> {
        let satellites = parse_satellites(&satellites)?;
        let epochs = epochs_j2000_s
            .as_slice()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.inner
            .observable_states_at_j2000_s(&satellites, epochs)
            .map(PyObservableStateBatch::from)
            .map_err(observable_state_batch_error)
    }

    /// Evaluate ECEF states for many satellites at one shared J2000-second epoch.
    fn observable_states_at_shared_j2000_s(
        &self,
        satellites: Vec<String>,
        epoch_j2000_s: f64,
    ) -> PyResult<PyObservableStateBatch> {
        let satellites = parse_satellites(&satellites)?;
        Ok(self
            .inner
            .observable_states_at_shared_j2000_s(&satellites, epoch_j2000_s)
            .into())
    }

    fn __repr__(&self) -> String {
        format!(
            "PreciseInterpolantArtifact(byte_len={}, satellites={})",
            self.inner.as_bytes().len(),
            self.inner.satellites().len()
        )
    }
}

/// Build a scale-tagged [`Instant`] from binary J2000 seconds.
///
/// Uses exact nanoseconds when available and a small Julian-date residual for
/// other epochs within the interpolant's whole-second range. The engine's
/// `instant_from_j2000_seconds` rounds to a split at midnight, up to some
/// `1e-12` s away, and an interpolant then refuses a query at exactly one step
/// before its first epoch.
fn instant_from_j2000_seconds(
    seconds: f64,
    scale: sidereon_core::astro::time::TimeScale,
) -> PyResult<Instant> {
    const SECONDS_PER_DAY: f64 = 86_400.0;
    const NANOS_PER_SECOND: i128 = 1_000_000_000;
    if !seconds.is_finite() {
        return Err(PyValueError::new_err("epoch_j2000_seconds must be finite"));
    }
    let whole = seconds.trunc();
    let fraction = seconds.fract();
    let whole_seconds_in_range = (i64::MIN as f64..i64::MAX as f64).contains(&whole);
    let fraction_nanos = (fraction * NANOS_PER_SECOND as f64).round();
    // The fused residual tests whether the binary fraction lies on the nanosecond grid.
    if whole_seconds_in_range && fraction.mul_add(NANOS_PER_SECOND as f64, -fraction_nanos) == 0.0 {
        let nanos = whole as i128 * NANOS_PER_SECOND + fraction_nanos as i128;
        return Ok(Instant::from_nanos(scale, nanos));
    }
    let days = seconds / SECONDS_PER_DAY;
    let (jd, fraction) = if whole_seconds_in_range {
        let nearest_day = days.round();
        let day_jd = J2000_JD + nearest_day;
        let seconds_from_day = (-nearest_day).mul_add(SECONDS_PER_DAY, seconds);
        let mut jd = day_jd + seconds_from_day / SECONDS_PER_DAY;
        // A split anchored at UTC midnight (03:00 GLONASS) can encode a leap label.
        if matches!(jd.rem_euclid(1.0), 0.5 | 0.625) {
            jd = jd.next_down();
        }
        let residual_s = (day_jd - jd).mul_add(SECONDS_PER_DAY, seconds_from_day);
        (jd, residual_s / SECONDS_PER_DAY)
    } else {
        let whole_days = days.floor();
        (J2000_JD + whole_days, days - whole_days)
    };
    let split = JulianDateSplit::new(jd, fraction)
        .map_err(|e| PyValueError::new_err(format!("invalid epoch: {e}")))?;
    Ok(Instant::from_julian_date(scale, split))
}

fn artifact_looks_truncated(bytes: &[u8]) -> bool {
    const HEADER_LEN: usize = 64;
    const MAGIC: &[u8; 8] = b"PEMAP001";
    const TOTAL_LEN_OFFSET: usize = 32;

    if bytes.len() < HEADER_LEN {
        return true;
    }
    if &bytes[..MAGIC.len()] == MAGIC {
        let mut raw = [0_u8; 8];
        raw.copy_from_slice(&bytes[TOTAL_LEN_OFFSET..TOTAL_LEN_OFFSET + 8]);
        let total_len = u64::from_le_bytes(raw) as usize;
        return total_len > bytes.len();
    }
    false
}

fn precise_artifact_error_without_bytes(err: PreciseInterpolantStoreError) -> PyErr {
    precise_artifact_error(err, false)
}

fn precise_artifact_path_error(err: PreciseInterpolantStoreError) -> PyErr {
    match err {
        PreciseInterpolantStoreError::Io { .. } => PyOSError::new_err(err.to_string()),
        other => precise_artifact_error_without_bytes(other),
    }
}

fn precise_artifact_error(err: PreciseInterpolantStoreError, truncated: bool) -> PyErr {
    if truncated {
        return PreciseInterpolantArtifactTruncatedError::new_err(err.to_string());
    }
    match err {
        PreciseInterpolantStoreError::Checksum { .. }
        | PreciseInterpolantStoreError::SatelliteChecksum { .. } => {
            PreciseInterpolantArtifactCorruptError::new_err(err.to_string())
        }
        PreciseInterpolantStoreError::Parse { ref reason }
            if reason.contains("past store length") || reason.contains("out of bounds") =>
        {
            PreciseInterpolantArtifactTruncatedError::new_err(err.to_string())
        }
        other => PreciseInterpolantArtifactError::new_err(other.to_string()),
    }
}

/// Parse an SP3-c or SP3-d product from in-memory bytes or a file path.
///
/// `source` may be:
/// - `bytes` / `bytearray`: the full, already-decompressed file content, parsed
///   directly; or
/// - a path (`str` or `os.PathLike`): the file is read and parsed.
///
/// `gap_threshold_factor` optionally configures the product-carried SP3
/// coverage-gap interpolation policy; `None` leaves the core default (1.5).
///
/// Raises [`Sp3ParseError`](crate::Sp3ParseError) on malformed content, `OSError`
/// if the path cannot be read, `ValueError` if `gap_threshold_factor` is not
/// finite or <= 1.0, and `TypeError` if `source` is neither bytes nor a path.
#[pyfunction]
#[pyo3(signature = (source, gap_threshold_factor = None))]
fn load_sp3(source: &Bound<'_, PyAny>, gap_threshold_factor: Option<f64>) -> PyResult<PySp3> {
    // bytes-like first, so a `bytes` argument keeps the prior "content" meaning.
    let mut inner = if let Ok(bytes) = source.downcast::<PyBytes>() {
        let bytes = bytes.as_bytes();
        detached_if(bytes.len() >= LONG_TEXT, || sidereon::load_sp3(bytes)).map_err(to_sp3_err)?
    } else if let Ok(buf) = source.downcast::<PyByteArray>() {
        let bytes = buf.to_vec();
        detached_if(bytes.len() >= LONG_TEXT, || sidereon::load_sp3(&bytes)).map_err(to_sp3_err)?
    } else {
        // Otherwise treat it as a path (str / os.PathLike via PyO3's fspath support).
        let path: PathBuf = source.extract().map_err(|_| {
            PyValueError::new_err("load_sp3 expects bytes, bytearray, or a path (str/os.PathLike)")
        })?;
        let data = std::fs::read(&path)?;
        detached_if(data.len() >= LONG_TEXT, || sidereon::load_sp3(&data)).map_err(to_sp3_err)?
    };
    if let Some(factor) = gap_threshold_factor {
        let options = Sp3InterpolationOptions::new(factor)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        inner = inner.with_interpolation_options(options);
    }
    Ok(PySp3 { inner })
}

fn exact_sp3_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn set_exact_float(detail: &Bound<'_, PyDict>, key: &str, value: f64) {
    if value.is_finite() {
        let _ = detail.set_item(key, value);
    } else {
        let _ = detail.set_item(key, format!("{value:?}"));
    }
}

fn exact_validation_detail<'py>(
    py: Python<'py>,
    error: &ExactSp3ValidationError,
) -> (&'static str, Bound<'py, PyDict>) {
    use ExactSp3ValidationError as E;

    let detail = PyDict::new(py);
    macro_rules! put {
        ($key:literal, $value:expr) => {
            let _ = detail.set_item($key, $value);
        };
    }
    let kind = match error {
        E::Parse(value) => {
            put!("error", value.to_string());
            put!("debug", format!("{value:?}"));
            "parse"
        }
        E::Catalog(value) => {
            put!("error", value.to_string());
            put!("debug", format!("{value:?}"));
            "catalog"
        }
        E::WrongProductFamily { actual } => {
            put!("actual", actual.code());
            "wrong_product_family"
        }
        E::InvalidIssue { issue } => {
            put!("issue", issue);
            "invalid_issue"
        }
        E::UnsupportedSpanToken { token } => {
            put!("token", token);
            "unsupported_span_token"
        }
        E::UnsupportedSampleToken { token } => {
            put!("token", token);
            "unsupported_sample_token"
        }
        E::NonCanonicalSpanToken { token, canonical } => {
            put!("token", token);
            put!("canonical", canonical);
            "non_canonical_span_token"
        }
        E::NonCanonicalSampleToken { token, canonical } => {
            put!("token", token);
            put!("canonical", canonical);
            "non_canonical_sample_token"
        }
        E::InvalidExpectedAgency { agency } => {
            put!("agency", agency);
            "invalid_expected_agency"
        }
        E::AgencyMismatch { expected, actual } => {
            put!("expected", expected);
            put!("actual", actual);
            "agency_mismatch"
        }
        E::MissingEof => "missing_eof",
        E::MalformedEofRecord {
            line_number,
            record_length,
        } => {
            put!("line_number", line_number.to_string());
            put!("record_length", record_length.to_string());
            "malformed_eof_record"
        }
        E::TrailingContentAfterEof => "trailing_content_after_eof",
        E::MandatoryHeaderRecordCount {
            record,
            expected,
            actual,
        } => {
            put!("record", record);
            put!("expected", expected.to_string());
            put!("actual", actual.to_string());
            "mandatory_header_record_count"
        }
        E::MissingDeclaredSatelliteCount => "missing_declared_satellite_count",
        E::DeclaredSatelliteCountMismatch { declared, tokens } => {
            put!("declared", declared.to_string());
            put!("tokens", tokens.to_string());
            "declared_satellite_count_mismatch"
        }
        E::DuplicateDeclaredSatellite {
            token,
            first_index,
            duplicate_index,
        } => {
            put!("token", token);
            put!("first_index", first_index.to_string());
            put!("duplicate_index", duplicate_index.to_string());
            "duplicate_declared_satellite"
        }
        E::NoDeclaredSatellites => "no_declared_satellites",
        E::SatelliteRecordSequenceMismatch {
            record,
            epoch_index,
            expected,
            actual,
        } => {
            put!("record", record);
            put!("epoch_index", epoch_index.to_string());
            put!("expected", expected);
            put!("actual", actual);
            "satellite_record_sequence_mismatch"
        }
        E::BodyRecordInterleavingMismatch {
            epoch_index,
            expected,
            actual,
        } => {
            put!("epoch_index", epoch_index.to_string());
            put!("expected", expected);
            put!("actual", actual);
            "body_record_interleaving_mismatch"
        }
        E::NonFiniteHeaderCadence => "non_finite_header_cadence",
        E::NonPositiveHeaderCadence { actual_s } => {
            put!("actual_s", actual_s.to_string());
            "non_positive_header_cadence"
        }
        E::UnsupportedHeaderCadence { actual_s } => {
            put!("actual_s", actual_s.to_string());
            "unsupported_header_cadence"
        }
        E::CadenceMismatch {
            requested_s,
            header_s,
        } => {
            put!("requested_s", requested_s.to_string());
            put!("header_s", header_s.to_string());
            "cadence_mismatch"
        }
        E::DeclaredEpochCountMismatch { declared, parsed } => {
            put!("declared", declared.to_string());
            put!("parsed", parsed.to_string());
            "declared_epoch_count_mismatch"
        }
        E::MissingDeclaredStart => "missing_declared_start",
        E::DeclaredStartMismatch {
            requested_j2000_s,
            declared_j2000_s,
            requested_tick,
            declared_tick,
        } => {
            set_exact_float(&detail, "requested_j2000_s", *requested_j2000_s);
            set_exact_float(&detail, "declared_j2000_s", *declared_j2000_s);
            put!("requested_tick", requested_tick.to_string());
            put!("declared_tick", declared_tick.map(|tick| tick.to_string()));
            "declared_start_mismatch"
        }
        E::RequestBeforeGpsEpoch => "request_before_gps_epoch",
        E::NonFiniteHeaderStartMetadata { field } => {
            put!("field", field);
            "non_finite_header_start_metadata"
        }
        E::InvalidHeaderStartMetadata { field, actual } => {
            put!("field", field);
            put!("actual", actual.to_string());
            "invalid_header_start_metadata"
        }
        E::HeaderStartMetadataMismatch {
            field,
            requested,
            actual,
        } => {
            put!("field", field);
            put!("requested", requested.to_string());
            put!("actual", actual.to_string());
            "header_start_metadata_mismatch"
        }
        E::EmptyEpochGrid => "empty_epoch_grid",
        E::FirstEpochMismatch {
            requested_j2000_s,
            actual_j2000_s,
        } => {
            put!("requested_j2000_s", requested_j2000_s.to_string());
            put!("actual_j2000_s", actual_j2000_s.to_string());
            "first_epoch_mismatch"
        }
        E::IrregularEpochGrid {
            epoch_index,
            requested_s,
            actual_s,
        } => {
            put!("epoch_index", epoch_index.to_string());
            put!("requested_s", requested_s.to_string());
            put!("actual_s", actual_s.to_string());
            "irregular_epoch_grid"
        }
        E::SpanNotMultipleOfCadence { span_s, cadence_s } => {
            put!("span_s", span_s.to_string());
            put!("cadence_s", cadence_s.to_string());
            "span_not_multiple_of_cadence"
        }
        E::SpanMismatch {
            parsed,
            half_open,
            inclusive,
        } => {
            put!("parsed", parsed.to_string());
            put!("half_open", half_open.to_string());
            put!("inclusive", inclusive.to_string());
            "span_mismatch"
        }
        E::FormatVersionMismatch { requested, actual } => {
            put!("requested", requested);
            put!("actual", actual);
            "format_version_mismatch"
        }
        other => {
            put!("error", other.to_string());
            put!("debug", format!("{other:?}"));
            "unknown"
        }
    };
    put!("kind", kind);
    (kind, detail)
}

fn exact_validation_error(py: Python<'_>, error: ExactSp3ValidationError) -> PyErr {
    let python_error = PyValueError::new_err(error.to_string());
    let object = python_error.exception(py);
    let (kind, detail) = exact_validation_detail(py, &error);
    let _ = object.setattr("detail", detail);
    let _ = object.setattr("kind", kind);
    python_error
}

#[allow(clippy::too_many_arguments)]
fn exact_sp3_request(
    year: i32,
    month: u8,
    day: u8,
    issue: Option<&str>,
    span: &str,
    sample: &str,
    expected_agency: Option<&str>,
    identity_json: Option<&str>,
) -> PyResult<ExactSp3Request> {
    let mut request = if let Some(identity_json) = identity_json {
        ExactSp3Request::from_identity(&crate::exact_cache::identity(identity_json)?)
            .map_err(exact_sp3_error)?
    } else {
        ExactSp3Request::new(
            ProductDate::new(year, month, day).map_err(exact_sp3_error)?,
            issue,
            span,
            sample,
        )
        .map_err(exact_sp3_error)?
    };
    if let Some(agency) = expected_agency {
        request = request
            .with_expected_agency(agency)
            .map_err(exact_sp3_error)?;
    }
    Ok(request)
}

fn exact_sp3_coverage(coverage: ExactSp3Coverage) -> &'static str {
    match coverage {
        ExactSp3Coverage::HalfOpen => "half_open",
        ExactSp3Coverage::Inclusive => "inclusive",
    }
}

type ExactSp3RequestFields = (
    i32,
    u8,
    u8,
    Option<String>,
    String,
    String,
    Option<String>,
    Option<String>,
);

#[pyfunction]
fn _exact_sp3_request_from_identity(identity_json: &str) -> PyResult<ExactSp3RequestFields> {
    let request = ExactSp3Request::from_identity(&crate::exact_cache::identity(identity_json)?)
        .map_err(exact_sp3_error)?;
    let date = request.date();
    Ok((
        date.year,
        date.month,
        date.day,
        request.issue().map(ToOwned::to_owned),
        request.span().to_owned(),
        request.sample().to_owned(),
        request.format_version().map(ToOwned::to_owned),
        request.expected_agency().map(ToOwned::to_owned),
    ))
}

#[pyfunction]
#[pyo3(signature = (year, month, day, issue, span, sample, expected_agency=None, identity_json=None))]
#[allow(clippy::too_many_arguments)]
fn _validate_exact_sp3_request(
    year: i32,
    month: u8,
    day: u8,
    issue: Option<&str>,
    span: &str,
    sample: &str,
    expected_agency: Option<&str>,
    identity_json: Option<&str>,
) -> PyResult<()> {
    exact_sp3_request(
        year,
        month,
        day,
        issue,
        span,
        sample,
        expected_agency,
        identity_json,
    )
    .map(|_| ())
}

#[pyfunction]
#[pyo3(signature = (content, year, month, day, issue, span, sample, expected_agency=None, identity_json=None))]
#[allow(clippy::too_many_arguments)]
fn _parse_exact_sp3(
    py: Python<'_>,
    content: &[u8],
    year: i32,
    month: u8,
    day: u8,
    issue: Option<&str>,
    span: &str,
    sample: &str,
    expected_agency: Option<&str>,
    identity_json: Option<&str>,
) -> PyResult<(PySp3, &'static str)> {
    let request = exact_sp3_request(
        year,
        month,
        day,
        issue,
        span,
        sample,
        expected_agency,
        identity_json,
    )?;
    let (sp3, coverage) = core_parse_exact_sp3(content, &request)
        .map_err(|error| exact_validation_error(py, error))?;
    Ok((PySp3 { inner: sp3 }, exact_sp3_coverage(coverage)))
}

#[pyfunction]
#[pyo3(signature = (sp3, year, month, day, issue, span, sample, expected_agency=None, identity_json=None))]
#[allow(clippy::too_many_arguments)]
fn _validate_exact_sp3(
    py: Python<'_>,
    sp3: &PySp3,
    year: i32,
    month: u8,
    day: u8,
    issue: Option<&str>,
    span: &str,
    sample: &str,
    expected_agency: Option<&str>,
    identity_json: Option<&str>,
) -> PyResult<&'static str> {
    let request = exact_sp3_request(
        year,
        month,
        day,
        issue,
        span,
        sample,
        expected_agency,
        identity_json,
    )?;
    core_validate_exact_sp3(&sp3.inner, &request)
        .map(exact_sp3_coverage)
        .map_err(|error| exact_validation_error(py, error))
}

/// Build deterministic precise-interpolant artifact bytes from an SP3 product.
#[pyfunction]
#[pyo3(signature = (sp3, gap_threshold_factor = None))]
fn build_precise_interpolant_artifact_bytes<'py>(
    py: Python<'py>,
    sp3: &PySp3,
    gap_threshold_factor: Option<f64>,
) -> PyResult<Bound<'py, PyBytes>> {
    sp3.precise_interpolant_artifact_bytes(py, gap_threshold_factor)
}

pub(crate) fn parse_satellites(tokens: &[String]) -> PyResult<Vec<GnssSatelliteId>> {
    tokens.iter().map(|token| parse_sat(token)).collect()
}

pub(crate) fn observable_state_batch_error(err: ObservablesError) -> PyErr {
    let python_error = match &err {
        ObservablesError::InvalidInput { .. } | ObservablesError::Media(_) => {
            PyValueError::new_err(err.to_string())
        }
        ObservablesError::NoEphemeris | ObservablesError::Ephemeris(_) => to_solve_err(err.clone()),
    };
    attach_observables_error_detail(python_error, &err)
}

pub(crate) fn with_ephemeris_source<R>(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    f: impl FnOnce(&dyn EphemerisSource) -> PyResult<R>,
) -> PyResult<R> {
    if let Ok(sp3) = source.extract::<PyRef<'_, PySp3>>() {
        f(&sp3.inner)
    } else if let Ok(interpolant) = source.extract::<PyRef<'_, PyPreciseEphemerisInterpolant>>() {
        f(&interpolant.inner)
    } else if let Ok(artifact) = source.extract::<PyRef<'_, PyPreciseInterpolantArtifact>>() {
        f(&artifact.inner)
    } else if let Ok(selection) = source.extract::<PyRef<'_, crate::staleness::PySp3Selection>>() {
        f(&selection.sp3)
    } else if let Ok(broadcast) = source.extract::<PyRef<'_, PyBroadcastEphemeris>>() {
        f(&*broadcast.inner)
    } else if let Ok(sbas) =
        source.extract::<PyRef<'_, crate::sbas_ssr::PySbasCorrectedEphemeris>>()
    {
        let broadcast = sbas.broadcast.borrow(py);
        let store = sbas.store.borrow(py);
        let src = sbas.source(&broadcast, &store);
        f(&src)
    } else if let Ok(ssr) = source.extract::<PyRef<'_, crate::sbas_ssr::PySsrCorrectedEphemeris>>()
    {
        let broadcast = ssr.broadcast.borrow(py);
        let store = ssr.store.borrow(py);
        let src = ssr.source(&broadcast, &store);
        f(&src)
    } else {
        Err(PyTypeError::new_err(
            "source must be Sp3, PreciseEphemerisInterpolant, PreciseInterpolantArtifact, Sp3Selection, BroadcastEphemeris, SbasCorrectedEphemeris, or SsrCorrectedEphemeris",
        ))
    }
}

/// As [`with_ephemeris_source`], with the GIL released for SP3, broadcast and
/// corrected broadcast sources.
pub(crate) fn with_detached_ephemeris_source<R: Send>(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    f: impl FnOnce(&dyn EphemerisSource) -> R + Send,
) -> PyResult<R> {
    if let Ok(sp3) = source.extract::<PyRef<'_, PySp3>>() {
        let sp3 = &sp3.inner;
        Ok(detached(|| f(sp3)))
    } else if let Ok(broadcast) = source.extract::<PyRef<'_, PyBroadcastEphemeris>>() {
        let store = Arc::clone(&broadcast.inner);
        drop(broadcast);
        Ok(detached(|| f(&*store)))
    } else if let Ok(sbas) =
        source.extract::<PyRef<'_, crate::sbas_ssr::PySbasCorrectedEphemeris>>()
    {
        let broadcast = Arc::clone(&sbas.broadcast.borrow(py).inner);
        let store = Arc::clone(&sbas.store.borrow(py).inner);
        let sbas = &*sbas;
        Ok(detached(|| f(&sbas.source_from(&broadcast, &store))))
    } else if let Ok(ssr) = source.extract::<PyRef<'_, crate::sbas_ssr::PySsrCorrectedEphemeris>>()
    {
        let broadcast = Arc::clone(&ssr.broadcast.borrow(py).inner);
        let store = Arc::clone(&ssr.store.borrow(py).inner);
        let ssr = &*ssr;
        Ok(detached(|| f(&ssr.source_from(&broadcast, &store))))
    } else {
        with_ephemeris_source(py, source, |source| Ok(f(source)))
    }
}

pub(crate) fn with_observable_source<R>(
    source: &Bound<'_, PyAny>,
    f: impl FnOnce(&dyn ObservableEphemerisSource) -> PyResult<R>,
) -> PyResult<R> {
    if let Ok(sp3) = source.extract::<PyRef<'_, PySp3>>() {
        f(&sp3.inner)
    } else if let Ok(samples) = source.extract::<PyRef<'_, PyPreciseEphemerisSamples>>() {
        f(&samples.inner)
    } else if let Ok(interpolant) = source.extract::<PyRef<'_, PyPreciseEphemerisInterpolant>>() {
        f(&interpolant.inner)
    } else if let Ok(artifact) = source.extract::<PyRef<'_, PyPreciseInterpolantArtifact>>() {
        f(&artifact.inner)
    } else if let Ok(broadcast) = source.extract::<PyRef<'_, PyBroadcastEphemeris>>() {
        f(&*broadcast.inner)
    } else {
        Err(PyTypeError::new_err(
            "source must be Sp3, PreciseEphemerisSamples, PreciseEphemerisInterpolant, PreciseInterpolantArtifact, or BroadcastEphemeris",
        ))
    }
}

/// Evaluate ECEF states for parallel satellite and epoch arrays.
///
/// `source` may be [`Sp3`], [`PreciseEphemerisSamples`],
/// [`PreciseEphemerisInterpolant`], [`PreciseInterpolantArtifact`], or
/// [`BroadcastEphemeris`](crate). The input arrays are parallel:
/// `satellites[i]` is evaluated at `epochs_j2000_s[i]`. The returned
/// [`ObservableStateBatch`] keeps ECEF position metres, clock seconds,
/// per-element status, and per-element error text.
#[pyfunction]
fn observable_states_at_j2000_s(
    source: &Bound<'_, PyAny>,
    satellites: Vec<String>,
    epochs_j2000_s: PyReadonlyArray1<'_, f64>,
) -> PyResult<PyObservableStateBatch> {
    let satellites = parse_satellites(&satellites)?;
    let epochs = epochs_j2000_s
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    with_observable_source(source, |source| {
        core_observable_states_at_j2000_s(source, &satellites, epochs)
            .map(PyObservableStateBatch::from)
            .map_err(observable_state_batch_error)
    })
}

/// Evaluate ECEF states for many satellites at one shared J2000-second epoch.
///
/// `source` may be [`Sp3`], [`PreciseEphemerisSamples`],
/// [`PreciseEphemerisInterpolant`], [`PreciseInterpolantArtifact`], or
/// [`BroadcastEphemeris`](crate). The result is index-aligned with `satellites`.
#[pyfunction]
fn observable_states_at_shared_j2000_s(
    source: &Bound<'_, PyAny>,
    satellites: Vec<String>,
    epoch_j2000_s: f64,
) -> PyResult<PyObservableStateBatch> {
    let satellites = parse_satellites(&satellites)?;
    with_observable_source(source, |source| {
        Ok(core_observable_states_at_shared_j2000_s(source, &satellites, epoch_j2000_s).into())
    })
}

#[pyfunction]
fn ephemeris_sample(
    source: &Bound<'_, PyAny>,
    satellites: Vec<String>,
    start_j2000_s: f64,
    stop_j2000_s: f64,
    step_s: f64,
) -> PyResult<Vec<PyEphemerisSampleRow>> {
    let satellites = satellites
        .iter()
        .map(|token| parse_sat(token))
        .collect::<PyResult<Vec<_>>>()?;

    let rows = if let Ok(sp3) = source.extract::<PyRef<'_, PySp3>>() {
        core_sample(&sp3.inner, &satellites, start_j2000_s, stop_j2000_s, step_s)
    } else if let Ok(samples) = source.extract::<PyRef<'_, PyPreciseEphemerisSamples>>() {
        core_sample(
            &samples.inner,
            &satellites,
            start_j2000_s,
            stop_j2000_s,
            step_s,
        )
    } else if let Ok(interpolant) = source.extract::<PyRef<'_, PyPreciseEphemerisInterpolant>>() {
        core_sample(
            &interpolant.inner,
            &satellites,
            start_j2000_s,
            stop_j2000_s,
            step_s,
        )
    } else if let Ok(artifact) = source.extract::<PyRef<'_, PyPreciseInterpolantArtifact>>() {
        core_sample(
            &artifact.inner,
            &satellites,
            start_j2000_s,
            stop_j2000_s,
            step_s,
        )
    } else if let Ok(broadcast) = source.extract::<PyRef<'_, PyBroadcastEphemeris>>() {
        core_sample(
            &*broadcast.inner,
            &satellites,
            start_j2000_s,
            stop_j2000_s,
            step_s,
        )
    } else {
        return Err(PyValueError::new_err(
            "source must be Sp3, PreciseEphemerisSamples, PreciseEphemerisInterpolant, PreciseInterpolantArtifact, or BroadcastEphemeris",
        ));
    }
    .map_err(|error| {
        attach_observables_error_detail(to_solve_err(error.to_string()), &error)
    })?;

    Ok(rows.into_iter().map(PyEphemerisSampleRow::from).collect())
}

/// Estimate per-epoch clock-reference offsets of `other` relative to
/// `reference`.
#[pyfunction]
#[pyo3(signature = (reference, other, min_common=sidereon_core::ephemeris::MergeOptions::default().clock_min_common), text_signature = "(reference, other, min_common=5)")]
fn sp3_clock_reference_offset(
    reference: &PySp3,
    other: &PySp3,
    min_common: usize,
) -> Vec<PySp3ClockReferenceOffset> {
    core_clock_reference_offset(&reference.inner, &other.inner, min_common)
        .into_iter()
        .map(PySp3ClockReferenceOffset::from)
        .collect()
}

/// Return a copy of `other` with clocks aligned to `reference` where possible.
#[pyfunction]
#[pyo3(signature = (reference, other, min_common=sidereon_core::ephemeris::MergeOptions::default().clock_min_common), text_signature = "(reference, other, min_common=5)")]
fn align_sp3_clock_reference(reference: &PySp3, other: &PySp3, min_common: usize) -> PySp3 {
    PySp3 {
        inner: core_align_clock_reference(&reference.inner, &other.inner, min_common),
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySp3>()?;
    m.add_class::<PySp3RoundingReport>()?;
    m.add_class::<PySp3AccuracyRoundingReport>()?;
    m.add_class::<PySp3DetailedRoundingReport>()?;
    m.add_class::<PyEphemerisQueryState>()?;
    m.add_class::<PyPositionOptionalClock>()?;
    m.add_class::<PyClockRelativity>()?;
    m.add_class::<PySp3AccuracyValue>()?;
    m.add_class::<PySp3AccuracyCodeGroup>()?;
    m.add_class::<PySp3RawRecordAccuracy>()?;
    m.add_class::<PySp3PositionClockAccuracy>()?;
    m.add_class::<PySp3VelocityAccuracy>()?;
    m.add_class::<PySp3RecordAccuracy>()?;
    m.add_class::<PyPreciseEphemerisAccuracySample>()?;
    m.add_class::<PySp3EpochPrediction>()?;
    m.add_class::<PySp3PredictionSummary>()?;
    m.add_class::<PySp3Interpolation>()?;
    m.add_class::<PyEphemerisSampleStatus>()?;
    m.add_class::<PyEphemerisSampleRow>()?;
    m.add_class::<PyObservableStateElementStatus>()?;
    m.add_class::<PyObservableStateBatch>()?;
    m.add_class::<PySp3ClockReferenceOffset>()?;
    m.add_class::<PySp3State>()?;
    m.add_class::<PySp3ClockRecord>()?;
    m.add_class::<PySp3Header>()?;
    m.add_class::<PySp3WriteErrorDetail>()?;
    m.add_class::<PyPreciseEphemerisSample>()?;
    m.add_class::<PyPreciseEphemerisStateSample>()?;
    m.add_class::<PyPreciseEphemerisSamples>()?;
    m.add_class::<PyPreciseEphemerisInterpolant>()?;
    m.add_class::<PyPreciseInterpolantArtifact>()?;
    m.add(
        "OBSERVABLE_STATE_MISSING_POSITION_ECEF_M",
        OBSERVABLE_STATE_MISSING_POSITION_ECEF_M,
    )?;
    m.add_function(wrap_pyfunction!(load_sp3, m)?)?;
    m.add_function(wrap_pyfunction!(_exact_sp3_request_from_identity, m)?)?;
    m.add_function(wrap_pyfunction!(_validate_exact_sp3_request, m)?)?;
    m.add_function(wrap_pyfunction!(_parse_exact_sp3, m)?)?;
    m.add_function(wrap_pyfunction!(_validate_exact_sp3, m)?)?;
    m.add_function(wrap_pyfunction!(
        build_precise_interpolant_artifact_bytes,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(observable_states_at_j2000_s, m)?)?;
    m.add_function(wrap_pyfunction!(observable_states_at_shared_j2000_s, m)?)?;
    m.add_function(wrap_pyfunction!(ephemeris_sample, m)?)?;
    m.add_function(wrap_pyfunction!(sp3_clock_reference_offset, m)?)?;
    m.add_function(wrap_pyfunction!(align_sp3_clock_reference, m)?)?;
    Ok(())
}

#[cfg(test)]
mod exact_sp3_validation_error_mapping_tests {
    use super::*;
    use serde_json::json;
    use sidereon_core::data::{DataCatalogError, ProductType};

    #[test]
    fn every_current_exact_sp3_refusal_keeps_its_complete_public_payload() {
        use ExactSp3ValidationError as E;

        let cases = vec![
            (
                E::Parse(CoreError::Parse("bad product".to_string())),
                json!({"kind":"parse","error":"parse error: bad product","debug":"Parse(\"bad product\")"}),
            ),
            (
                E::Catalog(DataCatalogError::UnknownCenter("bad".to_string())),
                json!({"kind":"catalog","error":"unknown analysis center \"bad\"","debug":"UnknownCenter(\"bad\")"}),
            ),
            (
                E::WrongProductFamily {
                    actual: ProductType::Clk,
                },
                json!({"kind":"wrong_product_family","actual":"clk"}),
            ),
            (
                E::InvalidIssue {
                    issue: "2460".to_string(),
                },
                json!({"kind":"invalid_issue","issue":"2460"}),
            ),
            (
                E::UnsupportedSpanToken {
                    token: "02Q".to_string(),
                },
                json!({"kind":"unsupported_span_token","token":"02Q"}),
            ),
            (
                E::UnsupportedSampleToken {
                    token: "00S".to_string(),
                },
                json!({"kind":"unsupported_sample_token","token":"00S"}),
            ),
            (
                E::NonCanonicalSpanToken {
                    token: "24H".to_string(),
                    canonical: "01D".to_string(),
                },
                json!({"kind":"non_canonical_span_token","token":"24H","canonical":"01D"}),
            ),
            (
                E::NonCanonicalSampleToken {
                    token: "300S".to_string(),
                    canonical: "05M".to_string(),
                },
                json!({"kind":"non_canonical_sample_token","token":"300S","canonical":"05M"}),
            ),
            (
                E::InvalidExpectedAgency {
                    agency: "ABCDE".to_string(),
                },
                json!({"kind":"invalid_expected_agency","agency":"ABCDE"}),
            ),
            (
                E::AgencyMismatch {
                    expected: "IGS0".to_string(),
                    actual: "COD0".to_string(),
                },
                json!({"kind":"agency_mismatch","expected":"IGS0","actual":"COD0"}),
            ),
            (E::MissingEof, json!({"kind":"missing_eof"})),
            (
                E::MalformedEofRecord {
                    line_number: 42,
                    record_length: 79,
                },
                json!({"kind":"malformed_eof_record","line_number":"42","record_length":"79"}),
            ),
            (
                E::TrailingContentAfterEof,
                json!({"kind":"trailing_content_after_eof"}),
            ),
            (
                E::MandatoryHeaderRecordCount {
                    record: "++",
                    expected: 5,
                    actual: 4,
                },
                json!({"kind":"mandatory_header_record_count","record":"++","expected":"5","actual":"4"}),
            ),
            (
                E::MissingDeclaredSatelliteCount,
                json!({"kind":"missing_declared_satellite_count"}),
            ),
            (
                E::DeclaredSatelliteCountMismatch {
                    declared: 3,
                    tokens: 2,
                },
                json!({"kind":"declared_satellite_count_mismatch","declared":"3","tokens":"2"}),
            ),
            (
                E::DuplicateDeclaredSatellite {
                    token: "G01".to_string(),
                    first_index: 1,
                    duplicate_index: 4,
                },
                json!({"kind":"duplicate_declared_satellite","token":"G01","first_index":"1","duplicate_index":"4"}),
            ),
            (
                E::NoDeclaredSatellites,
                json!({"kind":"no_declared_satellites"}),
            ),
            (
                E::SatelliteRecordSequenceMismatch {
                    record: "P",
                    epoch_index: 7,
                    expected: vec!["G01".to_string(), "G02".to_string()],
                    actual: vec!["G02".to_string()],
                },
                json!({"kind":"satellite_record_sequence_mismatch","record":"P","epoch_index":"7","expected":["G01","G02"],"actual":["G02"]}),
            ),
            (
                E::BodyRecordInterleavingMismatch {
                    epoch_index: 8,
                    expected: vec!["PG01".to_string(), "VG01".to_string()],
                    actual: vec!["VG01".to_string(), "PG01".to_string()],
                },
                json!({"kind":"body_record_interleaving_mismatch","epoch_index":"8","expected":["PG01","VG01"],"actual":["VG01","PG01"]}),
            ),
            (
                E::NonFiniteHeaderCadence,
                json!({"kind":"non_finite_header_cadence"}),
            ),
            (
                E::NonPositiveHeaderCadence { actual_s: -1.5 },
                json!({"kind":"non_positive_header_cadence","actual_s":"-1.5"}),
            ),
            (
                E::UnsupportedHeaderCadence { actual_s: 99_999.5 },
                json!({"kind":"unsupported_header_cadence","actual_s":"99999.5"}),
            ),
            (
                E::CadenceMismatch {
                    requested_s: 300.0,
                    header_s: 900.0,
                },
                json!({"kind":"cadence_mismatch","requested_s":"300","header_s":"900"}),
            ),
            (
                E::DeclaredEpochCountMismatch {
                    declared: u64::MAX,
                    parsed: 288,
                },
                json!({"kind":"declared_epoch_count_mismatch","declared":u64::MAX.to_string(),"parsed":"288"}),
            ),
            (
                E::MissingDeclaredStart,
                json!({"kind":"missing_declared_start"}),
            ),
            (
                E::DeclaredStartMismatch {
                    requested_j2000_s: 1.25,
                    declared_j2000_s: f64::NAN,
                    requested_tick: i128::MAX,
                    declared_tick: None,
                },
                json!({
                    "kind":"declared_start_mismatch",
                    "requested_j2000_s":1.25,
                    "declared_j2000_s":"NaN",
                    "requested_tick":i128::MAX.to_string(),
                    "declared_tick":null
                }),
            ),
            (
                E::RequestBeforeGpsEpoch,
                json!({"kind":"request_before_gps_epoch"}),
            ),
            (
                E::NonFiniteHeaderStartMetadata { field: "mjd" },
                json!({"kind":"non_finite_header_start_metadata","field":"mjd"}),
            ),
            (
                E::InvalidHeaderStartMetadata {
                    field: "seconds_of_week",
                    actual: -1.5,
                },
                json!({"kind":"invalid_header_start_metadata","field":"seconds_of_week","actual":"-1.5"}),
            ),
            (
                E::HeaderStartMetadataMismatch {
                    field: "gps_week",
                    requested: 2200.0,
                    actual: 2201.0,
                },
                json!({"kind":"header_start_metadata_mismatch","field":"gps_week","requested":"2200","actual":"2201"}),
            ),
            (E::EmptyEpochGrid, json!({"kind":"empty_epoch_grid"})),
            (
                E::FirstEpochMismatch {
                    requested_j2000_s: 1.25,
                    actual_j2000_s: 2.5,
                },
                json!({"kind":"first_epoch_mismatch","requested_j2000_s":"1.25","actual_j2000_s":"2.5"}),
            ),
            (
                E::IrregularEpochGrid {
                    epoch_index: 100,
                    requested_s: 300.0,
                    actual_s: 301.0,
                },
                json!({"kind":"irregular_epoch_grid","epoch_index":"100","requested_s":"300","actual_s":"301"}),
            ),
            (
                E::SpanNotMultipleOfCadence {
                    span_s: 86_401,
                    cadence_s: 300,
                },
                json!({"kind":"span_not_multiple_of_cadence","span_s":"86401","cadence_s":"300"}),
            ),
            (
                E::SpanMismatch {
                    parsed: 287,
                    half_open: 288,
                    inclusive: 289,
                },
                json!({"kind":"span_mismatch","parsed":"287","half_open":"288","inclusive":"289"}),
            ),
            (
                E::FormatVersionMismatch {
                    requested: "d".to_string(),
                    actual: "c".to_string(),
                },
                json!({"kind":"format_version_mismatch","requested":"d","actual":"c"}),
            ),
        ];

        assert_eq!(cases.len(), 37);
        Python::with_gil(|py| {
            for (error, expected) in cases {
                let (kind, detail) = exact_validation_detail(py, &error);
                let actual: serde_json::Value =
                    pythonize::depythonize(&detail).expect("detail is JSON-compatible");
                assert_eq!(actual, expected, "{kind}: {error:?}");
                assert_eq!(actual["kind"], kind);
            }
        });
    }
}

#[cfg(test)]
mod sp3_write_error_detail_tests {
    use super::*;

    enum ExpectedValue {
        Text(&'static str),
        Usize(usize),
        U64(u64),
        I64(i64),
        F64(f64),
        OptionalF64(Option<f64>),
        OptionalI16(Option<i16>),
        TimeScale(PyTimeScale),
        GnssSystem(PyGnssSystem),
    }

    struct Case {
        error: Sp3WriteError,
        kind: &'static str,
        fields: Vec<(&'static str, ExpectedValue)>,
    }

    fn expected_text(fields: &[(&str, ExpectedValue)], key: &str) -> Option<&'static str> {
        fields
            .iter()
            .find_map(|(name, value)| match (name == &key, value) {
                (true, ExpectedValue::Text(value)) => Some(*value),
                _ => None,
            })
    }

    fn expected_usize(fields: &[(&str, ExpectedValue)], key: &str) -> Option<usize> {
        fields
            .iter()
            .find_map(|(name, value)| match (name == &key, value) {
                (true, ExpectedValue::Usize(value)) => Some(*value),
                _ => None,
            })
    }

    fn assert_case(case: Case) {
        let detail = PySp3WriteErrorDetail::from(case.error.clone());
        assert_eq!(detail.kind(), case.kind);
        assert_eq!(detail.message(), case.error.to_string());
        assert_eq!(detail.field(), expected_text(&case.fields, "field"));
        assert_eq!(
            detail.epoch_index(),
            expected_usize(&case.fields, "epoch_index")
        );
        assert_eq!(
            detail.satellite().as_deref(),
            expected_text(&case.fields, "satellite")
        );
        assert_eq!(detail.columns(), expected_usize(&case.fields, "columns"));
        assert_eq!(detail.decimals(), expected_usize(&case.fields, "decimals"));
        assert!(detail.__repr__().contains(case.kind));

        Python::with_gil(|py| {
            let actual = detail.details(py).expect("detail dictionary");
            assert_eq!(actual.len(), case.fields.len());
            for (key, expected) in case.fields {
                let value = actual
                    .get_item(key)
                    .expect("dictionary lookup")
                    .unwrap_or_else(|| panic!("missing {key} for {}", case.kind));
                match expected {
                    ExpectedValue::Text(expected) => {
                        assert_eq!(value.extract::<String>().unwrap(), expected)
                    }
                    ExpectedValue::Usize(expected) => {
                        assert_eq!(value.extract::<usize>().unwrap(), expected)
                    }
                    ExpectedValue::U64(expected) => {
                        assert_eq!(value.extract::<u64>().unwrap(), expected)
                    }
                    ExpectedValue::I64(expected) => {
                        assert_eq!(value.extract::<i64>().unwrap(), expected)
                    }
                    ExpectedValue::F64(expected) => assert_eq!(
                        value.extract::<f64>().unwrap().to_bits(),
                        expected.to_bits()
                    ),
                    ExpectedValue::OptionalF64(expected) => match expected {
                        Some(expected) => assert_eq!(
                            value.extract::<f64>().unwrap().to_bits(),
                            expected.to_bits()
                        ),
                        None => assert!(value.is_none()),
                    },
                    ExpectedValue::OptionalI16(expected) => match expected {
                        Some(expected) => assert_eq!(value.extract::<i16>().unwrap(), expected),
                        None => assert!(value.is_none()),
                    },
                    ExpectedValue::TimeScale(expected) => {
                        let actual = value.extract::<PyRef<'_, PyTimeScale>>().unwrap();
                        assert!(*actual == expected);
                    }
                    ExpectedValue::GnssSystem(expected) => {
                        let actual = value.extract::<PyRef<'_, PyGnssSystem>>().unwrap();
                        assert_eq!(*actual, expected);
                    }
                }
            }
        });
    }

    #[test]
    fn every_sp3_write_refusal_keeps_its_complete_public_payload() {
        use sidereon_core::astro::time::TimeScale;
        use sidereon_core::ephemeris::Sp3TimeSystem;

        let satellite = "G07".parse::<GnssSatelliteId>().unwrap();
        let unrepresentable = GnssSatelliteId {
            system: sidereon_core::GnssSystem::Gps,
            prn: 100,
        };
        let cases = vec![
            Case {
                error: Sp3WriteError::TextNotColumnSafe {
                    field: "agency",
                    value: "A\nB".into(),
                },
                kind: "TextNotColumnSafe",
                fields: vec![
                    ("field", ExpectedValue::Text("agency")),
                    ("value", ExpectedValue::Text("A\nB")),
                ],
            },
            Case {
                error: Sp3WriteError::TextNotColumnStable {
                    field: "orbit type",
                    value: " FIT ".into(),
                },
                kind: "TextNotColumnStable",
                fields: vec![
                    ("field", ExpectedValue::Text("orbit type")),
                    ("value", ExpectedValue::Text(" FIT ")),
                ],
            },
            Case {
                error: Sp3WriteError::BlankDescriptor {
                    field: "data used",
                    value: "".into(),
                },
                kind: "BlankDescriptor",
                fields: vec![
                    ("field", ExpectedValue::Text("data used")),
                    ("value", ExpectedValue::Text("")),
                ],
            },
            Case {
                error: Sp3WriteError::EmptyComment {
                    index: 3,
                    value: "".into(),
                },
                kind: "EmptyComment",
                fields: vec![
                    ("index", ExpectedValue::Usize(3)),
                    ("value", ExpectedValue::Text("")),
                ],
            },
            Case {
                error: Sp3WriteError::TextTooWide {
                    field: "agency",
                    columns: 4,
                    value: "ABCDE".into(),
                },
                kind: "TextTooWide",
                fields: vec![
                    ("field", ExpectedValue::Text("agency")),
                    ("columns", ExpectedValue::Usize(4)),
                    ("value", ExpectedValue::Text("ABCDE")),
                ],
            },
            Case {
                error: Sp3WriteError::IntegerTooWide {
                    field: "epoch count",
                    columns: 7,
                    value: 9_007_199_254_740_993,
                },
                kind: "IntegerTooWide",
                fields: vec![
                    ("field", ExpectedValue::Text("epoch count")),
                    ("columns", ExpectedValue::Usize(7)),
                    ("value", ExpectedValue::U64(9_007_199_254_740_993)),
                ],
            },
            Case {
                error: Sp3WriteError::NonFinite { field: "interval" },
                kind: "NonFinite",
                fields: vec![("field", ExpectedValue::Text("interval"))],
            },
            Case {
                error: Sp3WriteError::NumberTooWide {
                    field: "clock base",
                    columns: 10,
                    decimals: 7,
                    value: 12_345.25,
                },
                kind: "NumberTooWide",
                fields: vec![
                    ("field", ExpectedValue::Text("clock base")),
                    ("columns", ExpectedValue::Usize(10)),
                    ("decimals", ExpectedValue::Usize(7)),
                    ("value", ExpectedValue::F64(12_345.25)),
                ],
            },
            Case {
                error: Sp3WriteError::PrecisionNotRepresentable {
                    field: "position base",
                    columns: 10,
                    decimals: 7,
                    value: 1.25000001,
                },
                kind: "PrecisionNotRepresentable",
                fields: vec![
                    ("field", ExpectedValue::Text("position base")),
                    ("columns", ExpectedValue::Usize(10)),
                    ("decimals", ExpectedValue::Usize(7)),
                    ("value", ExpectedValue::F64(1.25000001)),
                ],
            },
            Case {
                error: Sp3WriteError::AccuracyNotRepresentable {
                    sat: satellite,
                    epoch_index: 5,
                    component: "position",
                    exponent: Some(-12),
                },
                kind: "AccuracyNotRepresentable",
                fields: vec![
                    ("satellite", ExpectedValue::Text("G07")),
                    ("epoch_index", ExpectedValue::Usize(5)),
                    ("component", ExpectedValue::Text("position")),
                    ("exponent", ExpectedValue::OptionalI16(Some(-12))),
                ],
            },
            Case {
                error: Sp3WriteError::AccuracyRecordMismatch {
                    sat: satellite,
                    epoch_index: 6,
                },
                kind: "AccuracyRecordMismatch",
                fields: vec![
                    ("satellite", ExpectedValue::Text("G07")),
                    ("epoch_index", ExpectedValue::Usize(6)),
                ],
            },
            Case {
                error: Sp3WriteError::AccuracyBasisMissing {
                    sat: satellite,
                    epoch_index: 8,
                },
                kind: "AccuracyBasisMissing",
                fields: vec![
                    ("satellite", ExpectedValue::Text("G07")),
                    ("epoch_index", ExpectedValue::Usize(8)),
                ],
            },
            Case {
                error: Sp3WriteError::YearNotRepresentable {
                    epoch_index: 9,
                    year: -12_345,
                },
                kind: "YearNotRepresentable",
                fields: vec![
                    ("epoch_index", ExpectedValue::Usize(9)),
                    ("year", ExpectedValue::I64(-12_345)),
                ],
            },
            Case {
                error: Sp3WriteError::EpochNotRestatable {
                    epoch_index: 10,
                    field_seconds: 59.125,
                    residual_s: 0.000_000_01,
                },
                kind: "EpochNotRestatable",
                fields: vec![
                    ("epoch_index", ExpectedValue::Usize(10)),
                    ("field_seconds", ExpectedValue::F64(59.125)),
                    ("residual_s", ExpectedValue::OptionalF64(Some(0.000_000_01))),
                ],
            },
            Case {
                error: Sp3WriteError::EpochTimeScaleMismatch {
                    epoch_index: 11,
                    epoch_scale: TimeScale::Gpst,
                    header_scale: TimeScale::Utc,
                },
                kind: "EpochTimeScaleMismatch",
                fields: vec![
                    ("epoch_index", ExpectedValue::Usize(11)),
                    ("epoch_scale", ExpectedValue::TimeScale(PyTimeScale::GPST)),
                    ("header_scale", ExpectedValue::TimeScale(PyTimeScale::UTC)),
                ],
            },
            Case {
                error: Sp3WriteError::HeaderTimeScaleMismatch {
                    time_system: Sp3TimeSystem::Galileo,
                    time_scale: TimeScale::Gpst,
                },
                kind: "HeaderTimeScaleMismatch",
                fields: vec![
                    ("time_system", ExpectedValue::Text("GAL")),
                    ("time_scale", ExpectedValue::TimeScale(PyTimeScale::GPST)),
                ],
            },
            Case {
                error: Sp3WriteError::EpochCountMismatch {
                    declared: 9_007_199_254_740_993,
                    epochs: 12,
                },
                kind: "EpochCountMismatch",
                fields: vec![
                    ("declared", ExpectedValue::U64(9_007_199_254_740_993)),
                    ("epochs", ExpectedValue::Usize(12)),
                ],
            },
            Case {
                error: Sp3WriteError::AccuracyCodeCountMismatch {
                    satellites: 13,
                    codes: 12,
                },
                kind: "AccuracyCodeCountMismatch",
                fields: vec![
                    ("satellites", ExpectedValue::Usize(13)),
                    ("codes", ExpectedValue::Usize(12)),
                ],
            },
            Case {
                error: Sp3WriteError::DuplicateSatellite { sat: satellite },
                kind: "DuplicateSatellite",
                fields: vec![("satellite", ExpectedValue::Text("G07"))],
            },
            Case {
                error: Sp3WriteError::SatelliteNotRepresentable {
                    sat: unrepresentable,
                },
                kind: "SatelliteNotRepresentable",
                fields: vec![
                    ("satellite", ExpectedValue::Text("G100")),
                    ("system", ExpectedValue::GnssSystem(PyGnssSystem::GPS)),
                    ("prn", ExpectedValue::Usize(100)),
                ],
            },
            Case {
                error: Sp3WriteError::EpochArrayLengthMismatch {
                    field: "clocks",
                    epochs: 14,
                    entries: 13,
                },
                kind: "EpochArrayLengthMismatch",
                fields: vec![
                    ("field", ExpectedValue::Text("clocks")),
                    ("epochs", ExpectedValue::Usize(14)),
                    ("entries", ExpectedValue::Usize(13)),
                ],
            },
            Case {
                error: Sp3WriteError::UndeclaredSatelliteRecord {
                    sat: satellite,
                    epoch_index: 15,
                },
                kind: "UndeclaredSatelliteRecord",
                fields: vec![
                    ("satellite", ExpectedValue::Text("G07")),
                    ("epoch_index", ExpectedValue::Usize(15)),
                ],
            },
            Case {
                error: Sp3WriteError::ConflictingRecords {
                    sat: satellite,
                    epoch_index: 16,
                },
                kind: "ConflictingRecords",
                fields: vec![
                    ("satellite", ExpectedValue::Text("G07")),
                    ("epoch_index", ExpectedValue::Usize(16)),
                ],
            },
            Case {
                error: Sp3WriteError::VelocityStateInPositionProduct {
                    field: "velocity x",
                    sat: satellite,
                    epoch_index: 17,
                },
                kind: "VelocityStateInPositionProduct",
                fields: vec![
                    ("field", ExpectedValue::Text("velocity x")),
                    ("satellite", ExpectedValue::Text("G07")),
                    ("epoch_index", ExpectedValue::Usize(17)),
                ],
            },
            Case {
                error: Sp3WriteError::RecordValueNonFinite {
                    field: "clock",
                    sat: satellite,
                    epoch_index: 18,
                },
                kind: "RecordValueNonFinite",
                fields: vec![
                    ("field", ExpectedValue::Text("clock")),
                    ("satellite", ExpectedValue::Text("G07")),
                    ("epoch_index", ExpectedValue::Usize(18)),
                ],
            },
            Case {
                error: Sp3WriteError::RecordValueTooWide {
                    field: "position x",
                    sat: satellite,
                    epoch_index: 19,
                    columns: 14,
                    decimals: 6,
                    column_value: 123_456_789.25,
                },
                kind: "RecordValueTooWide",
                fields: vec![
                    ("field", ExpectedValue::Text("position x")),
                    ("satellite", ExpectedValue::Text("G07")),
                    ("epoch_index", ExpectedValue::Usize(19)),
                    ("columns", ExpectedValue::Usize(14)),
                    ("decimals", ExpectedValue::Usize(6)),
                    ("column_value", ExpectedValue::F64(123_456_789.25)),
                ],
            },
            Case {
                error: Sp3WriteError::RecordValueNotRepresentable {
                    field: "clock",
                    sat: satellite,
                    epoch_index: 20,
                    columns: 14,
                    decimals: 6,
                    stored: 0.000_001_25,
                    column_value: 1.250_000_01,
                },
                kind: "RecordValueNotRepresentable",
                fields: vec![
                    ("field", ExpectedValue::Text("clock")),
                    ("satellite", ExpectedValue::Text("G07")),
                    ("epoch_index", ExpectedValue::Usize(20)),
                    ("columns", ExpectedValue::Usize(14)),
                    ("decimals", ExpectedValue::Usize(6)),
                    ("stored", ExpectedValue::F64(0.000_001_25)),
                    ("column_value", ExpectedValue::F64(1.250_000_01)),
                ],
            },
            Case {
                error: Sp3WriteError::RecordReadsAsAbsent {
                    field: "clock",
                    sat: satellite,
                    epoch_index: 21,
                    column_value: 999_999.999_999,
                },
                kind: "RecordReadsAsAbsent",
                fields: vec![
                    ("field", ExpectedValue::Text("clock")),
                    ("satellite", ExpectedValue::Text("G07")),
                    ("epoch_index", ExpectedValue::Usize(21)),
                    ("column_value", ExpectedValue::F64(999_999.999_999)),
                ],
            },
            Case {
                error: Sp3WriteError::RecordFieldsDisagree {
                    field: "velocity y",
                    sat: satellite,
                    epoch_index: 22,
                    stored: Some(-0.0),
                    native: None,
                },
                kind: "RecordFieldsDisagree",
                fields: vec![
                    ("field", ExpectedValue::Text("velocity y")),
                    ("satellite", ExpectedValue::Text("G07")),
                    ("epoch_index", ExpectedValue::Usize(22)),
                    ("stored", ExpectedValue::OptionalF64(Some(-0.0))),
                    ("native", ExpectedValue::OptionalF64(None)),
                ],
            },
        ];
        assert_eq!(cases.len(), 29);
        for case in cases {
            assert_case(case);
        }
        assert_case(Case {
            error: Sp3WriteError::AccuracyNotRepresentable {
                sat: satellite,
                epoch_index: 23,
                component: "clock",
                exponent: None,
            },
            kind: "AccuracyNotRepresentable",
            fields: vec![
                ("satellite", ExpectedValue::Text("G07")),
                ("epoch_index", ExpectedValue::Usize(23)),
                ("component", ExpectedValue::Text("clock")),
                ("exponent", ExpectedValue::OptionalI16(None)),
            ],
        });
        assert_case(Case {
            error: Sp3WriteError::EpochNotRestatable {
                epoch_index: 24,
                field_seconds: 0.0,
                residual_s: f64::NAN,
            },
            kind: "EpochNotRestatable",
            fields: vec![
                ("epoch_index", ExpectedValue::Usize(24)),
                ("field_seconds", ExpectedValue::F64(0.0)),
                ("residual_s", ExpectedValue::OptionalF64(None)),
            ],
        });
    }
}

#[cfg(test)]
mod precise_samples_error_tests {
    use super::*;

    #[test]
    fn invalid_accuracy_from_valid_samples_keeps_typed_satellite_payload() {
        let satellite = "G07".parse::<GnssSatelliteId>().unwrap();
        let epochs = [
            instant_from_j2000_seconds(0.0, sidereon_core::astro::time::TimeScale::Gpst).unwrap(),
            instant_from_j2000_seconds(1.0, sidereon_core::astro::time::TimeScale::Gpst).unwrap(),
        ];
        let samples = epochs
            .map(|epoch| PreciseEphemerisSample::new(satellite, epoch, [1.0, 2.0, 3.0], None));
        let invalid_accuracy = samples.map(|sample| {
            PreciseEphemerisAccuracySample::new(
                sample.sat,
                sample.epoch,
                [
                    Sp3AccuracyValue::Known(f64::NAN),
                    Sp3AccuracyValue::Unknown,
                    Sp3AccuracyValue::Unknown,
                ],
                Sp3AccuracyValue::Unknown,
            )
        });
        let valid_accuracy = samples.map(|sample| {
            PreciseEphemerisAccuracySample::new(
                sample.sat,
                sample.epoch,
                [Sp3AccuracyValue::Known(1.0); 3],
                Sp3AccuracyValue::Known(1.0),
            )
        });

        assert!(
            PreciseEphemerisSamples::from_samples_with_accuracy(samples, valid_accuracy).is_ok()
        );

        let error = PreciseEphemerisSamples::from_samples_with_accuracy(samples, invalid_accuracy)
            .unwrap_err();
        Python::with_gil(|py| {
            let python_error = precise_samples_error(py, error);
            assert!(python_error
                .exception(py)
                .is_instance_of::<InvalidAccuracyValueError>());
            let value = python_error.exception(py);
            assert_eq!(
                value.getattr("kind").unwrap().extract::<String>().unwrap(),
                "invalid_accuracy_value"
            );
            assert_eq!(
                value
                    .getattr("satellite")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "G07"
            );
        });
    }
}
