//! Satellite maneuver and clock-jump detection and post-event broadcast seeding.

use numpy::PyArray1;
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};
use sidereon::satellite_events::{
    broadcast_events as core_broadcast_events, clock_series_jumps as core_clock_series_jumps,
    post_event_broadcast_seed as core_post_event_broadcast_seed,
    sp3_clock_events as core_sp3_clock_events, sp3_orbit_events as core_sp3_orbit_events,
    BroadcastEventOptions, ClockJumpOptions, ClockSample, EventEvidence, EventFreeArc, EventSize,
    FitTarget, GapFitOptions, PostEventSeed, SatelliteEvent,
    SatelliteEventError as CoreSatelliteEventError, SatelliteEventKind, SatelliteEventReport,
    SatelliteSelection, SatelliteTimeline, Sp3OrbitEventOptions, UntestedInterval, UntestedReason,
};
use sidereon_core::ephemeris::{BroadcastIssue, ContinuityOptionRejection, Sp3};

use crate::ephemeris::{parse_sat, parse_satellites, OrbitResidualArgument, PySp3};
use crate::frames::PyTimeScale;
use crate::marshal::PyGnssSystem;
use crate::orbit_determination::PyOrbitFitOptions;
use crate::orbit_parameters::orbit_fit_options_detail;
use crate::products::PySp3OrbitResidualTolerance;
use crate::rinex::{PyBroadcastEphemeris, PyNavMessage};
use crate::{binding_error, np_array, PyValidityMode, SolveError};

create_exception!(
    _sidereon,
    SatelliteEventError,
    SolveError,
    "Raised when satellite event detection, report combination, or post-event broadcast seeding fails. `detail` carries the structured core error payload."
);

fn continuity_rejection_label(reason: ContinuityOptionRejection) -> &'static str {
    match reason {
        ContinuityOptionRejection::NotFinite => "not_finite",
        ContinuityOptionRejection::Negative => "negative",
        _ => "unknown",
    }
}

fn satellite_event_error(err: CoreSatelliteEventError) -> PyErr {
    let msg = err.to_string();
    let py_err = SatelliteEventError::new_err(msg);
    match err {
        CoreSatelliteEventError::NoProducts => binding_error(py_err, "no_products", |_| Ok(())),
        CoreSatelliteEventError::EmptySeries => binding_error(py_err, "empty_series", |_| Ok(())),
        CoreSatelliteEventError::MixedTimeScales { first, other } => {
            binding_error(py_err, "mixed_time_scales", |detail| {
                detail.set_item("first", PyTimeScale::from(first))?;
                detail.set_item("other", PyTimeScale::from(other))
            })
        }
        CoreSatelliteEventError::InvalidOption { field, reason } => {
            binding_error(py_err, "invalid_option", |detail| {
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)
            })
        }
        CoreSatelliteEventError::InvalidSample { index, reason } => {
            binding_error(py_err, "invalid_sample", |detail| {
                detail.set_item("index", index)?;
                detail.set_item("reason", reason)
            })
        }
        CoreSatelliteEventError::Continuity(err) => binding_error(py_err, "continuity", |detail| {
            detail.set_item("field", err.field)?;
            detail.set_item("value", err.value)?;
            detail.set_item("reason", continuity_rejection_label(err.reason))
        }),
        CoreSatelliteEventError::GapFitOptions(source) => {
            binding_error(py_err, "gap_fit_options", |detail| {
                detail.set_item("source", orbit_fit_options_detail(detail.py(), source)?)
            })
        }
        CoreSatelliteEventError::EventNotEnded { satellite } => {
            binding_error(py_err, "event_not_ended", |detail| {
                detail.set_item("satellite", satellite.to_string())
            })
        }
        CoreSatelliteEventError::NoPostEventEphemeris { satellite } => {
            binding_error(py_err, "no_post_event_ephemeris", |detail| {
                detail.set_item("satellite", satellite.to_string())
            })
        }
        CoreSatelliteEventError::SeedEpochOutsideEphemeris {
            epoch_j2000_s,
            distance_s,
            limit_s,
        } => binding_error(py_err, "seed_epoch_outside_ephemeris", |detail| {
            detail.set_item("epoch_j2000_s", epoch_j2000_s)?;
            detail.set_item("distance_s", distance_s)?;
            detail.set_item("limit_s", limit_s)
        }),
        CoreSatelliteEventError::UnsupportedSystem(system) => {
            binding_error(py_err, "unsupported_system", |detail| {
                detail.set_item("system", PyGnssSystem::from(system))
            })
        }
        CoreSatelliteEventError::SeedStateUnavailable { satellite } => {
            binding_error(py_err, "seed_state_unavailable", |detail| {
                detail.set_item("satellite", satellite.to_string())
            })
        }
        CoreSatelliteEventError::InvalidEvent { satellite, reason } => {
            binding_error(py_err, "invalid_event", |detail| {
                detail.set_item("satellite", satellite.to_string())?;
                detail.set_item("reason", reason)
            })
        }
        CoreSatelliteEventError::InvalidTimeline { satellite, reason } => {
            binding_error(py_err, "invalid_timeline", |detail| {
                detail.set_item("satellite", satellite.to_string())?;
                detail.set_item("reason", reason)
            })
        }
        CoreSatelliteEventError::NumericOverflow {
            satellite,
            quantity,
        } => binding_error(py_err, "numeric_overflow", |detail| {
            detail.set_item("satellite", satellite.to_string())?;
            detail.set_item("quantity", quantity)
        }),
        _ => binding_error(py_err, "satellite_event_error", |_| Ok(())),
    }
}

/// Kind of satellite event detected in ephemeris or clock products.
#[pyclass(
    module = "sidereon._sidereon",
    name = "SatelliteEventKind",
    eq,
    eq_int,
    frozen
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum PySatelliteEventKind {
    /// Trajectory discontinuity: a flagged maneuver or an unflagged orbit break.
    MANEUVER,
    /// Clock discontinuity: a flagged clock event, phase jump, or reset.
    CLOCK_JUMP,
    /// Broadcast unhealthy interval with no established orbit or clock step.
    OUTAGE,
}

impl From<SatelliteEventKind> for PySatelliteEventKind {
    fn from(value: SatelliteEventKind) -> Self {
        match value {
            SatelliteEventKind::Maneuver => Self::MANEUVER,
            SatelliteEventKind::ClockJump => Self::CLOCK_JUMP,
            SatelliteEventKind::Outage => Self::OUTAGE,
            _ => Self::OUTAGE,
        }
    }
}

impl From<PySatelliteEventKind> for SatelliteEventKind {
    fn from(value: PySatelliteEventKind) -> Self {
        match value {
            PySatelliteEventKind::MANEUVER => Self::Maneuver,
            PySatelliteEventKind::CLOCK_JUMP => Self::ClockJump,
            PySatelliteEventKind::OUTAGE => Self::Outage,
        }
    }
}

#[pymethods]
impl PySatelliteEventKind {
    /// Lowercase label (`"maneuver"`, `"clock_jump"`, or `"outage"`).
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::MANEUVER => "maneuver",
            Self::CLOCK_JUMP => "clock_jump",
            Self::OUTAGE => "outage",
        }
    }

    fn __hash__(&self) -> isize {
        *self as isize
    }

    fn __repr__(&self) -> &'static str {
        match self {
            Self::MANEUVER => "SatelliteEventKind.MANEUVER",
            Self::CLOCK_JUMP => "SatelliteEventKind.CLOCK_JUMP",
            Self::OUTAGE => "SatelliteEventKind.OUTAGE",
        }
    }
}

/// Why a span of a satellite series could not be examined for events.
#[pyclass(
    module = "sidereon._sidereon",
    name = "UntestedReason",
    eq,
    eq_int,
    frozen
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum PyUntestedReason {
    /// Too few samples on one side of a gap, or too few clock first differences.
    TOO_FEW_SAMPLES,
    /// Gap exceeds the arc-fit maximum gap limit.
    GAP_TOO_LONG,
    /// Orbit fit across the gap failed on its samples. Options the fit
    /// refuses raise `SatelliteEventError` instead.
    FIT_FAILED,
    /// Interval between consecutive clock samples exceeds nominal spacing.
    CLOCK_GAP,
    /// Two broadcast data sets lie too far apart to compare at one epoch.
    BROADCAST_EXTRAPOLATION,
    /// Isolated defective broadcast data set excluded from comparison.
    ISOLATED_DATA_SET,
    /// Span at an end of a position run without a centered hold-out stencil.
    RUN_END,
    /// The interpolation error of the orbit at this spacing is too large for the
    /// hold-out check: the tolerance is above
    /// `Sp3OrbitResidualTolerance.maximum_m`. A residual above the tolerance is
    /// still an event.
    TOLERANCE_ABOVE_MAXIMUM,
    /// The hold-out check has no orbit limits for the satellite.
    NO_ORBIT_LIMITS,
}

impl From<UntestedReason> for PyUntestedReason {
    fn from(value: UntestedReason) -> Self {
        match value {
            UntestedReason::TooFewSamples => Self::TOO_FEW_SAMPLES,
            UntestedReason::GapTooLong => Self::GAP_TOO_LONG,
            UntestedReason::FitFailed => Self::FIT_FAILED,
            UntestedReason::ClockGap => Self::CLOCK_GAP,
            UntestedReason::BroadcastExtrapolation => Self::BROADCAST_EXTRAPOLATION,
            UntestedReason::IsolatedDataSet => Self::ISOLATED_DATA_SET,
            UntestedReason::RunEnd => Self::RUN_END,
            UntestedReason::ToleranceAboveMaximum => Self::TOLERANCE_ABOVE_MAXIMUM,
            UntestedReason::NoOrbitLimits => Self::NO_ORBIT_LIMITS,
            _ => Self::TOO_FEW_SAMPLES,
        }
    }
}

#[pymethods]
impl PyUntestedReason {
    /// Lowercase label matching the engine variant name.
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::TOO_FEW_SAMPLES => "too_few_samples",
            Self::GAP_TOO_LONG => "gap_too_long",
            Self::FIT_FAILED => "fit_failed",
            Self::CLOCK_GAP => "clock_gap",
            Self::BROADCAST_EXTRAPOLATION => "broadcast_extrapolation",
            Self::ISOLATED_DATA_SET => "isolated_data_set",
            Self::RUN_END => "run_end",
            Self::TOLERANCE_ABOVE_MAXIMUM => "tolerance_above_maximum",
            Self::NO_ORBIT_LIMITS => "no_orbit_limits",
        }
    }

    fn __hash__(&self) -> isize {
        *self as isize
    }

    fn __repr__(&self) -> &'static str {
        match self {
            Self::TOO_FEW_SAMPLES => "UntestedReason.TOO_FEW_SAMPLES",
            Self::GAP_TOO_LONG => "UntestedReason.GAP_TOO_LONG",
            Self::FIT_FAILED => "UntestedReason.FIT_FAILED",
            Self::CLOCK_GAP => "UntestedReason.CLOCK_GAP",
            Self::BROADCAST_EXTRAPOLATION => "UntestedReason.BROADCAST_EXTRAPOLATION",
            Self::ISOLATED_DATA_SET => "UntestedReason.ISOLATED_DATA_SET",
            Self::RUN_END => "UntestedReason.RUN_END",
            Self::TOLERANCE_ABOVE_MAXIMUM => "UntestedReason.TOLERANCE_ABOVE_MAXIMUM",
            Self::NO_ORBIT_LIMITS => "UntestedReason.NO_ORBIT_LIMITS",
        }
    }
}

/// Which fit target an event-free arc serves.
#[pyclass(module = "sidereon._sidereon", name = "FitTarget", eq, eq_int, frozen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum PyFitTarget {
    /// Orbit fit: arcs split at maneuvers and outages.
    ORBIT,
    /// Clock fit: arcs split at clock jumps and outages.
    CLOCK,
    /// Joint orbit and clock fit: arcs split at every event.
    ORBIT_AND_CLOCK,
}

impl From<PyFitTarget> for FitTarget {
    fn from(value: PyFitTarget) -> Self {
        match value {
            PyFitTarget::ORBIT => Self::Orbit,
            PyFitTarget::CLOCK => Self::Clock,
            PyFitTarget::ORBIT_AND_CLOCK => Self::OrbitAndClock,
        }
    }
}

#[pymethods]
impl PyFitTarget {
    /// Lowercase label (`"orbit"`, `"clock"`, or `"orbit_and_clock"`).
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::ORBIT => "orbit",
            Self::CLOCK => "clock",
            Self::ORBIT_AND_CLOCK => "orbit_and_clock",
        }
    }

    fn __hash__(&self) -> isize {
        *self as isize
    }

    fn __repr__(&self) -> &'static str {
        match self {
            Self::ORBIT => "FitTarget.ORBIT",
            Self::CLOCK => "FitTarget.CLOCK",
            Self::ORBIT_AND_CLOCK => "FitTarget.ORBIT_AND_CLOCK",
        }
    }
}

/// Which satellites an event detector examines.
#[pyclass(module = "sidereon._sidereon", name = "SatelliteSelection", eq, frozen)]
#[derive(Clone, PartialEq, Eq)]
pub struct PySatelliteSelection {
    inner: SatelliteSelection,
}

impl From<SatelliteSelection> for PySatelliteSelection {
    fn from(inner: SatelliteSelection) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySatelliteSelection {
    /// Examine every satellite the products carry.
    #[classattr]
    #[allow(non_snake_case)]
    fn ALL() -> Self {
        Self {
            inner: SatelliteSelection::All,
        }
    }

    /// Construct the default selection (all satellites).
    #[new]
    fn new() -> Self {
        Self {
            inner: SatelliteSelection::All,
        }
    }

    /// Examine every satellite the products carry.
    #[staticmethod]
    fn all() -> Self {
        Self {
            inner: SatelliteSelection::All,
        }
    }

    /// Examine every satellite of one GNSS constellation.
    #[staticmethod]
    #[pyo3(signature = (system))]
    fn system(system: PyGnssSystem) -> Self {
        Self {
            inner: SatelliteSelection::System(system.into()),
        }
    }

    /// Examine only the listed satellite identifiers (e.g. `["G03", "G04"]`).
    /// An empty list raises `ValueError`.
    #[staticmethod]
    #[pyo3(signature = (satellites))]
    fn satellites(satellites: Vec<String>) -> PyResult<Self> {
        if satellites.is_empty() {
            return Err(PyValueError::new_err("satellites must not be empty"));
        }
        let parsed = parse_satellites(&satellites)?;
        Ok(Self {
            inner: SatelliteSelection::Satellites(parsed),
        })
    }

    /// Lowercase selection kind (`"all"`, `"system"`, or `"satellites"`).
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            SatelliteSelection::All => "all",
            SatelliteSelection::System(_) => "system",
            SatelliteSelection::Satellites(_) => "satellites",
            _ => "unknown",
        }
    }

    /// Selected constellation for `SatelliteSelection.system(...)`, otherwise `None`.
    #[getter]
    fn selected_system(&self) -> Option<PyGnssSystem> {
        match self.inner {
            SatelliteSelection::System(system) => Some(system.into()),
            _ => None,
        }
    }

    /// Selected satellite identifiers for `SatelliteSelection.satellites(...)`, otherwise `None`.
    #[getter]
    fn selected_satellites(&self) -> Option<Vec<String>> {
        match &self.inner {
            SatelliteSelection::Satellites(list) => {
                Some(list.iter().map(ToString::to_string).collect())
            }
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            SatelliteSelection::All => "SatelliteSelection.ALL".to_string(),
            SatelliteSelection::System(system) => {
                format!(
                    "SatelliteSelection.system({:?})",
                    PyGnssSystem::from(*system)
                )
            }
            SatelliteSelection::Satellites(list) => {
                let ids: Vec<String> = list.iter().map(ToString::to_string).collect();
                format!("SatelliteSelection.satellites({ids:?})")
            }
            _ => format!("{:?}", self.inner),
        }
    }
}

/// Broadcast issue-of-data paired with its navigation message identity.
#[pyclass(module = "sidereon._sidereon", name = "BroadcastIssue", eq, frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyBroadcastIssue {
    inner: BroadcastIssue,
}

impl From<BroadcastIssue> for PyBroadcastIssue {
    fn from(inner: BroadcastIssue) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBroadcastIssue {
    #[new]
    #[pyo3(signature = (issue, message))]
    fn new(issue: u32, message: PyNavMessage) -> Self {
        Self {
            inner: BroadcastIssue {
                issue,
                message: message.into(),
            },
        }
    }

    /// Native issue value (IODE, IODnav, AODE, or IODEC).
    #[getter]
    fn issue(&self) -> u32 {
        self.inner.issue
    }

    /// Navigation message carrying the issue value.
    #[getter]
    fn message(&self) -> PyNavMessage {
        self.inner.message.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "BroadcastIssue(issue={}, message={:?})",
            self.inner.issue, self.inner.message
        )
    }
}

/// One piece of evidence supporting a detected satellite event.
#[pyclass(module = "sidereon._sidereon", name = "EventEvidence", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyEventEvidence {
    inner: EventEvidence,
}

impl From<EventEvidence> for PyEventEvidence {
    fn from(inner: EventEvidence) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyEventEvidence {
    /// Lowercase evidence kind matching the engine variant name.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            EventEvidence::Sp3ManeuverFlag { .. } => "sp3_maneuver_flag",
            EventEvidence::Sp3ClockEventFlag { .. } => "sp3_clock_event_flag",
            EventEvidence::ProductDisagreement { .. } => "product_disagreement",
            EventEvidence::HoldOutResidual { .. } => "hold_out_residual",
            EventEvidence::ArcFitResidual { .. } => "arc_fit_residual",
            EventEvidence::BroadcastHealth { .. } => "broadcast_health",
            EventEvidence::BroadcastUpload { .. } => "broadcast_upload",
            EventEvidence::BroadcastOrbitStep { .. } => "broadcast_orbit_step",
            EventEvidence::BroadcastClockStep { .. } => "broadcast_clock_step",
            EventEvidence::ClockSeriesStep { .. } => "clock_series_step",
            _ => "unknown",
        }
    }

    /// Consecutive flagged or unhealthy record count, where applicable.
    #[getter]
    fn records(&self) -> Option<usize> {
        match self.inner {
            EventEvidence::Sp3ManeuverFlag { records }
            | EventEvidence::Sp3ClockEventFlag { records }
            | EventEvidence::BroadcastHealth { records, .. } => Some(records),
            _ => None,
        }
    }

    /// Position separation in metres for product disagreement or broadcast orbit step.
    #[getter]
    fn separation_m(&self) -> Option<f64> {
        match self.inner {
            EventEvidence::ProductDisagreement { separation_m, .. }
            | EventEvidence::BroadcastOrbitStep { separation_m, .. } => Some(separation_m),
            _ => None,
        }
    }

    /// Position or RMS bound in metres, where applicable.
    #[getter]
    fn bound_m(&self) -> Option<f64> {
        match self.inner {
            EventEvidence::ProductDisagreement { bound_m, .. }
            | EventEvidence::ArcFitResidual { bound_m, .. }
            | EventEvidence::BroadcastOrbitStep { bound_m, .. } => Some(bound_m),
            _ => None,
        }
    }

    /// Largest hold-out residual in metres (`"hold_out_residual"`).
    #[getter]
    fn residual_m(&self) -> Option<f64> {
        match self.inner {
            EventEvidence::HoldOutResidual { residual_m, .. } => Some(residual_m),
            _ => None,
        }
    }

    /// Hold-out residual tolerance in metres (`"hold_out_residual"`).
    #[getter]
    fn tolerance_m(&self) -> Option<f64> {
        match self.inner {
            EventEvidence::HoldOutResidual { tolerance_m, .. } => Some(tolerance_m),
            _ => None,
        }
    }

    /// Three-dimensional RMS residual in metres (`"arc_fit_residual"`).
    #[getter]
    fn rms_3d_m(&self) -> Option<f64> {
        match self.inner {
            EventEvidence::ArcFitResidual { rms_3d_m, .. } => Some(rms_3d_m),
            _ => None,
        }
    }

    /// Number of samples used by the gap arc fit (`"arc_fit_residual"`).
    #[getter]
    fn samples(&self) -> Option<usize> {
        match self.inner {
            EventEvidence::ArcFitResidual { samples, .. } => Some(samples),
            _ => None,
        }
    }

    /// Broadcast health word of the first unhealthy record (`"broadcast_health"`).
    #[getter]
    fn health(&self) -> Option<u32> {
        match self.inner {
            EventEvidence::BroadcastHealth { health, .. } => Some(health),
            _ => None,
        }
    }

    /// Offset of `toe` from the nearest hour in seconds (`"broadcast_upload"`).
    #[getter]
    fn toe_offset_s(&self) -> Option<f64> {
        match self.inner {
            EventEvidence::BroadcastUpload { toe_offset_s } => Some(toe_offset_s),
            _ => None,
        }
    }

    /// Semi-major axis change in metres (`"broadcast_orbit_step"`).
    #[getter]
    fn semi_major_axis_step_m(&self) -> Option<f64> {
        match self.inner {
            EventEvidence::BroadcastOrbitStep {
                semi_major_axis_step_m,
                ..
            } => Some(semi_major_axis_step_m),
            _ => None,
        }
    }

    /// Equivalent along-track delta-V in m/s (`"broadcast_orbit_step"`).
    #[getter]
    fn along_track_delta_v_m_s(&self) -> Option<f64> {
        match self.inner {
            EventEvidence::BroadcastOrbitStep {
                along_track_delta_v_m_s,
                ..
            } => Some(along_track_delta_v_m_s),
            _ => None,
        }
    }

    /// Clock step in seconds (`"broadcast_clock_step"` or `"clock_series_step"`).
    #[getter]
    fn step_s(&self) -> Option<f64> {
        match self.inner {
            EventEvidence::BroadcastClockStep { step_s, .. }
            | EventEvidence::ClockSeriesStep { step_s, .. } => Some(step_s),
            _ => None,
        }
    }

    /// Broadcast clock step bound in seconds (`"broadcast_clock_step"`).
    #[getter]
    fn bound_s(&self) -> Option<f64> {
        match self.inner {
            EventEvidence::BroadcastClockStep { bound_s, .. } => Some(bound_s),
            _ => None,
        }
    }

    /// Robust first-difference clock noise in seconds (`"clock_series_step"`).
    #[getter]
    fn noise_s(&self) -> Option<f64> {
        match self.inner {
            EventEvidence::ClockSeriesStep { noise_s, .. } => Some(noise_s),
            _ => None,
        }
    }

    /// Sigma threshold applied to the clock series (`"clock_series_step"`).
    #[getter]
    fn threshold_sigmas(&self) -> Option<f64> {
        match self.inner {
            EventEvidence::ClockSeriesStep {
                threshold_sigmas, ..
            } => Some(threshold_sigmas),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        format!("EventEvidence({:?})", self.inner)
    }
}

/// Magnitude summary of a satellite event from its strongest quantitative evidence.
#[pyclass(module = "sidereon._sidereon", name = "EventSize", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyEventSize {
    inner: EventSize,
}

impl From<EventSize> for PyEventSize {
    fn from(inner: EventSize) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyEventSize {
    /// Lowercase size kind (`"position_m"`, `"along_track_delta_v_m_s"`, or `"clock_s"`).
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            EventSize::PositionM(_) => "position_m",
            EventSize::AlongTrackDeltaVMS(_) => "along_track_delta_v_m_s",
            EventSize::ClockS(_) => "clock_s",
            _ => "unknown",
        }
    }

    /// Numeric magnitude in the units indicated by `kind`.
    #[getter]
    fn value(&self) -> f64 {
        match self.inner {
            EventSize::PositionM(v) | EventSize::AlongTrackDeltaVMS(v) | EventSize::ClockS(v) => v,
            _ => f64::NAN,
        }
    }

    /// Position departure in metres when `kind == "position_m"`, otherwise `None`.
    #[getter]
    fn position_m(&self) -> Option<f64> {
        match self.inner {
            EventSize::PositionM(v) => Some(v),
            _ => None,
        }
    }

    /// Along-track delta-V in m/s when `kind == "along_track_delta_v_m_s"`, otherwise `None`.
    #[getter]
    fn along_track_delta_v_m_s(&self) -> Option<f64> {
        match self.inner {
            EventSize::AlongTrackDeltaVMS(v) => Some(v),
            _ => None,
        }
    }

    /// Clock phase step in seconds when `kind == "clock_s"`, otherwise `None`.
    #[getter]
    fn clock_s(&self) -> Option<f64> {
        match self.inner {
            EventSize::ClockS(v) => Some(v),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        match self.inner {
            EventSize::PositionM(v) => format!("EventSize(kind='position_m', value={v})"),
            EventSize::AlongTrackDeltaVMS(v) => {
                format!("EventSize(kind='along_track_delta_v_m_s', value={v})")
            }
            EventSize::ClockS(v) => format!("EventSize(kind='clock_s', value={v})"),
            _ => format!("EventSize({:?})", self.inner),
        }
    }
}

/// One sample of a satellite clock series (`epoch_j2000_s`, `clock_s`).
#[pyclass(module = "sidereon._sidereon", name = "ClockSample", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyClockSample {
    inner: ClockSample,
}

#[pymethods]
impl PyClockSample {
    #[new]
    #[pyo3(signature = (epoch_j2000_s, clock_s))]
    fn new(epoch_j2000_s: f64, clock_s: f64) -> Self {
        Self {
            inner: ClockSample::new(epoch_j2000_s, clock_s),
        }
    }

    /// Epoch in seconds since J2000.
    #[getter]
    fn epoch_j2000_s(&self) -> f64 {
        self.inner.epoch_j2000_s
    }

    /// Clock offset in seconds.
    #[getter]
    fn clock_s(&self) -> f64 {
        self.inner.clock_s
    }

    fn __repr__(&self) -> String {
        format!(
            "ClockSample(epoch_j2000_s={}, clock_s={})",
            self.inner.epoch_j2000_s, self.inner.clock_s
        )
    }
}

/// Options for the arc-fit test across a gap in an SP3 position series.
///
/// `fit` takes an `OrbitFitOptions` configuring every field of the underlying
/// orbit fit (estimator, force model, integrator and integration options,
/// trust-region tolerances and evaluation budget, linear solver, geometry
/// thresholds, minimum ledger samples, drag, space-weather table, and
/// propagation context). `sp3_orbit_events` requires positive finite
/// `geometry_thresholds` cutoffs (`cond_cutoff` and `gdop_cutoff`) when
/// `gap_fit` is enabled, raising `SatelliteEventError` (`invalid_option`)
/// otherwise. Any other `fit` that no samples can be fitted with, such as a
/// space-weather table without drag or a tide force without a body-fixed frame
/// provider, raises `SatelliteEventError` (`gap_fit_options`). A body-fixed
/// frame provider in the propagation context must have the same UT1 mode as
/// `validity`. The default `validity` is `ValidityMode.PERMISSIVE` and a
/// provider is built strict, so with the default pass
/// `provider.with_validity(ValidityMode.PERMISSIVE)`; a policy that differs is
/// refused (`ut1_validity_mismatch`). No provider is used in place of a
/// missing one.
#[pyclass(module = "sidereon._sidereon", name = "GapFitOptions", frozen)]
#[derive(Clone, Default)]
pub struct PyGapFitOptions {
    inner: GapFitOptions,
}

impl From<GapFitOptions> for PyGapFitOptions {
    fn from(inner: GapFitOptions) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyGapFitOptions {
    #[new]
    #[pyo3(signature = (
        side_s=sidereon_core::satellite_events::GapFitOptions::default().side_s,
        min_side_samples=sidereon_core::satellite_events::GapFitOptions::default().min_side_samples,
        max_gap_s=sidereon_core::satellite_events::GapFitOptions::default().max_gap_s,
        bound_m=sidereon_core::satellite_events::GapFitOptions::default().bound_m,
        fit=None,
        validity=sidereon_core::satellite_events::GapFitOptions::default().validity.into(),
    ), text_signature = "(side_s=21600.0, min_side_samples=9, max_gap_s=172800.0, bound_m=500.0, fit=None, validity=...)")]
    fn new(
        side_s: f64,
        min_side_samples: usize,
        max_gap_s: f64,
        bound_m: f64,
        fit: Option<&PyOrbitFitOptions>,
        validity: PyValidityMode,
    ) -> Self {
        let mut inner = GapFitOptions::default();
        inner.side_s = side_s;
        inner.min_side_samples = min_side_samples;
        inner.max_gap_s = max_gap_s;
        inner.bound_m = bound_m;
        if let Some(fit) = fit {
            inner.fit = fit.inner();
        }
        inner.validity = validity.into();
        Self { inner }
    }

    /// Span of samples taken on each side of a gap, seconds.
    #[getter]
    fn side_s(&self) -> f64 {
        self.inner.side_s
    }

    /// Fewest samples required on each side of a gap.
    #[getter]
    fn min_side_samples(&self) -> usize {
        self.inner.min_side_samples
    }

    /// Longest gap tested by the arc fit, seconds.
    #[getter]
    fn max_gap_s(&self) -> f64 {
        self.inner.max_gap_s
    }

    /// Bound on the 3D RMS residual of the gap arc fit, metres.
    #[getter]
    fn bound_m(&self) -> f64 {
        self.inner.bound_m
    }

    /// Orbit-fit options used by the gap fit.
    #[getter]
    fn fit(&self) -> PyOrbitFitOptions {
        PyOrbitFitOptions::from_core(self.inner.fit.clone())
    }

    /// UT1 validity mode used by the gap fit.
    #[getter]
    fn validity(&self) -> PyValidityMode {
        self.inner.validity.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "GapFitOptions(side_s={}, min_side_samples={}, max_gap_s={}, bound_m={})",
            self.inner.side_s,
            self.inner.min_side_samples,
            self.inner.max_gap_s,
            self.inner.bound_m
        )
    }
}

/// Options for `sp3_orbit_events`.
#[pyclass(module = "sidereon._sidereon", name = "Sp3OrbitEventOptions", frozen)]
#[derive(Clone)]
pub struct PySp3OrbitEventOptions {
    inner: Sp3OrbitEventOptions,
}

#[pymethods]
impl PySp3OrbitEventOptions {
    #[new]
    #[pyo3(signature = (
        satellites=None,
        product_disagreement_bound_m=sidereon_core::satellite_events::Sp3OrbitEventOptions::default().product_disagreement_bound_m,
        hold_out_tolerance_m=sidereon_core::satellite_events::Sp3OrbitEventOptions::default().hold_out_tolerance_m,
        gap_fit=Some(PyGapFitOptions::default()),
        orbit_residual_tolerance=OrbitResidualArgument::Omitted,
    ), text_signature = "(satellites=None, product_disagreement_bound_m=10.0, hold_out_tolerance_m=None, gap_fit=..., orbit_residual_tolerance=...)")]
    fn new(
        satellites: Option<PySatelliteSelection>,
        product_disagreement_bound_m: Option<f64>,
        hold_out_tolerance_m: Option<f64>,
        gap_fit: Option<PyGapFitOptions>,
        orbit_residual_tolerance: OrbitResidualArgument,
    ) -> PyResult<Self> {
        let mut inner = Sp3OrbitEventOptions::default();
        match (orbit_residual_tolerance, hold_out_tolerance_m) {
            (OrbitResidualArgument::Stated(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "pass either hold_out_tolerance_m or orbit_residual_tolerance, not both",
                ))
            }
            (OrbitResidualArgument::Stated(tolerance), None) => {
                inner.orbit_residual_tolerance = Some(tolerance.inner);
            }
            (OrbitResidualArgument::Omitted, None) => {}
            (OrbitResidualArgument::Omitted, Some(_)) | (OrbitResidualArgument::Disabled, _) => {
                inner.orbit_residual_tolerance = None;
            }
        }
        if let Some(satellites) = satellites {
            inner.satellites = satellites.inner;
        }
        inner.product_disagreement_bound_m = product_disagreement_bound_m;
        inner.hold_out_tolerance_m = hold_out_tolerance_m;
        inner.gap_fit = gap_fit.map(|g| g.inner);
        Ok(Self { inner })
    }

    /// Satellites examined by the detector.
    #[getter]
    fn satellites(&self) -> PySatelliteSelection {
        PySatelliteSelection::from(self.inner.satellites.clone())
    }

    /// Product-disagreement bound in metres, or `None` when disabled.
    #[getter]
    fn product_disagreement_bound_m(&self) -> Option<f64> {
        self.inner.product_disagreement_bound_m
    }

    /// Flat hold-out tolerance in metres, or `None` when the residual is judged by
    /// `orbit_residual_tolerance`.
    #[getter]
    fn hold_out_tolerance_m(&self) -> Option<f64> {
        self.inner.hold_out_tolerance_m
    }

    /// The hold-out tolerance that follows the orbit of the satellite, or `None`
    /// when a flat one is stated or the check is off.
    #[getter]
    fn orbit_residual_tolerance(&self) -> Option<PySp3OrbitResidualTolerance> {
        self.inner
            .orbit_residual_tolerance
            .clone()
            .map(|inner| PySp3OrbitResidualTolerance { inner })
    }

    /// Gap arc-fit options, or `None` when disabled.
    #[getter]
    fn gap_fit(&self) -> Option<PyGapFitOptions> {
        self.inner.gap_fit.clone().map(PyGapFitOptions::from)
    }

    fn __repr__(&self) -> String {
        format!(
            "Sp3OrbitEventOptions(product_disagreement_bound_m={:?}, hold_out_tolerance_m={:?}, gap_fit={}, orbit_residual_tolerance={})",
            self.inner.product_disagreement_bound_m,
            self.inner.hold_out_tolerance_m,
            if self.inner.gap_fit.is_some() {
                "GapFitOptions(...)"
            } else {
                "None"
            },
            if self.inner.orbit_residual_tolerance.is_some() {
                "Sp3OrbitResidualTolerance(...)"
            } else {
                "None"
            }
        )
    }
}

/// Options for `clock_series_jumps` and `sp3_clock_events`.
#[pyclass(module = "sidereon._sidereon", name = "ClockJumpOptions", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyClockJumpOptions {
    inner: ClockJumpOptions,
}

#[pymethods]
impl PyClockJumpOptions {
    #[new]
    #[pyo3(signature = (
        satellites=None,
        threshold_sigmas=sidereon_core::satellite_events::ClockJumpOptions::default().threshold_sigmas,
        min_step_s=sidereon_core::satellite_events::ClockJumpOptions::default().min_step_s,
        min_differences=sidereon_core::satellite_events::ClockJumpOptions::default().min_differences,
        gap_factor=sidereon_core::satellite_events::ClockJumpOptions::default().gap_factor,
    ), text_signature = "(satellites=None, threshold_sigmas=5.0, min_step_s=1.0e-12, min_differences=10, gap_factor=1.5)")]
    fn new(
        satellites: Option<PySatelliteSelection>,
        threshold_sigmas: f64,
        min_step_s: f64,
        min_differences: usize,
        gap_factor: f64,
    ) -> Self {
        let mut inner = ClockJumpOptions::default();
        if let Some(satellites) = satellites {
            inner.satellites = satellites.inner;
        }
        inner.threshold_sigmas = threshold_sigmas;
        inner.min_step_s = min_step_s;
        inner.min_differences = min_differences;
        inner.gap_factor = gap_factor;
        Self { inner }
    }

    /// Satellites examined by `sp3_clock_events`.
    #[getter]
    fn satellites(&self) -> PySatelliteSelection {
        PySatelliteSelection::from(self.inner.satellites.clone())
    }

    /// Robust standard-deviation multiple for detecting rate outliers.
    #[getter]
    fn threshold_sigmas(&self) -> f64 {
        self.inner.threshold_sigmas
    }

    /// Smallest clock phase step reported, seconds.
    #[getter]
    fn min_step_s(&self) -> f64 {
        self.inner.min_step_s
    }

    /// Fewest first differences required for a noise estimate.
    #[getter]
    fn min_differences(&self) -> usize {
        self.inner.min_differences
    }

    /// Multiple of nominal spacing beyond which a pair is treated as a gap.
    #[getter]
    fn gap_factor(&self) -> f64 {
        self.inner.gap_factor
    }

    fn __repr__(&self) -> String {
        format!(
            "ClockJumpOptions(threshold_sigmas={}, min_step_s={}, min_differences={}, gap_factor={})",
            self.inner.threshold_sigmas,
            self.inner.min_step_s,
            self.inner.min_differences,
            self.inner.gap_factor
        )
    }
}

/// Options for `broadcast_events` and `post_event_broadcast_seed`.
#[pyclass(
    module = "sidereon._sidereon",
    name = "BroadcastEventOptions",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PyBroadcastEventOptions {
    inner: BroadcastEventOptions,
}

#[pymethods]
impl PyBroadcastEventOptions {
    #[new]
    #[pyo3(signature = (
        satellites=None,
        orbit_step_bound_m=sidereon_core::satellite_events::BroadcastEventOptions::default().orbit_step_bound_m,
        clock_step_bound_s=sidereon_core::satellite_events::BroadcastEventOptions::default().clock_step_bound_s,
        max_extrapolation_s=sidereon_core::satellite_events::BroadcastEventOptions::default().max_extrapolation_s,
    ), text_signature = "(satellites=None, orbit_step_bound_m=300.0, clock_step_bound_s=1.0e-6, max_extrapolation_s=3600.0)")]
    fn new(
        satellites: Option<PySatelliteSelection>,
        orbit_step_bound_m: f64,
        clock_step_bound_s: f64,
        max_extrapolation_s: f64,
    ) -> Self {
        let mut inner = BroadcastEventOptions::default();
        if let Some(satellites) = satellites {
            inner.satellites = satellites.inner;
        }
        inner.orbit_step_bound_m = orbit_step_bound_m;
        inner.clock_step_bound_s = clock_step_bound_s;
        inner.max_extrapolation_s = max_extrapolation_s;
        Self { inner }
    }

    /// Satellites examined by `broadcast_events`.
    #[getter]
    fn satellites(&self) -> PySatelliteSelection {
        PySatelliteSelection::from(self.inner.satellites.clone())
    }

    /// Position-separation bound between consecutive healthy broadcast data sets, metres.
    #[getter]
    fn orbit_step_bound_m(&self) -> f64 {
        self.inner.orbit_step_bound_m
    }

    /// Clock-polynomial difference bound between consecutive healthy data sets, seconds.
    #[getter]
    fn clock_step_bound_s(&self) -> f64 {
        self.inner.clock_step_bound_s
    }

    /// Extrapolation margin beyond each system's nominal `toe` age limit, seconds.
    #[getter]
    fn max_extrapolation_s(&self) -> f64 {
        self.inner.max_extrapolation_s
    }

    fn __repr__(&self) -> String {
        format!(
            "BroadcastEventOptions(orbit_step_bound_m={}, clock_step_bound_s={}, max_extrapolation_s={})",
            self.inner.orbit_step_bound_m,
            self.inner.clock_step_bound_s,
            self.inner.max_extrapolation_s
        )
    }
}

/// One detected event of one satellite.
#[pyclass(module = "sidereon._sidereon", name = "SatelliteEvent", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PySatelliteEvent {
    inner: SatelliteEvent,
}

impl From<SatelliteEvent> for PySatelliteEvent {
    fn from(inner: SatelliteEvent) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySatelliteEvent {
    /// Satellite identifier (for example `"G03"`).
    #[getter]
    fn satellite(&self) -> String {
        self.inner.satellite.to_string()
    }

    /// Event classification (`MANEUVER`, `CLOCK_JUMP`, or `OUTAGE`).
    #[getter]
    fn kind(&self) -> PySatelliteEventKind {
        self.inner.kind.into()
    }

    /// Last epoch known to precede the event, seconds since J2000.
    #[getter]
    fn start_j2000_s(&self) -> f64 {
        self.inner.start_j2000_s
    }

    /// First epoch known to follow the event, seconds since J2000, or `None` when open-ended.
    #[getter]
    fn end_j2000_s(&self) -> Option<f64> {
        self.inner.end_j2000_s
    }

    /// Ordered evidence records pointing at the event.
    #[getter]
    fn evidence(&self) -> Vec<PyEventEvidence> {
        self.inner
            .evidence
            .iter()
            .copied()
            .map(PyEventEvidence::from)
            .collect()
    }

    /// Event magnitude from its strongest quantitative evidence, or `None` for flags/health alone.
    fn size(&self) -> Option<PyEventSize> {
        self.inner.size().map(PyEventSize::from)
    }

    fn __repr__(&self) -> String {
        format!(
            "SatelliteEvent(satellite={:?}, kind={:?}, start_j2000_s={}, end_j2000_s={:?})",
            self.inner.satellite.to_string(),
            PySatelliteEventKind::from(self.inner.kind),
            self.inner.start_j2000_s,
            self.inner.end_j2000_s
        )
    }
}

/// Span a detector could not examine for events.
#[pyclass(module = "sidereon._sidereon", name = "UntestedInterval", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyUntestedInterval {
    inner: UntestedInterval,
}

impl From<UntestedInterval> for PyUntestedInterval {
    fn from(inner: UntestedInterval) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyUntestedInterval {
    /// Start of the untested span, seconds since J2000.
    #[getter]
    fn start_j2000_s(&self) -> f64 {
        self.inner.start_j2000_s
    }

    /// End of the untested span, seconds since J2000.
    #[getter]
    fn end_j2000_s(&self) -> f64 {
        self.inner.end_j2000_s
    }

    /// Reason the span was not tested.
    #[getter]
    fn reason(&self) -> PyUntestedReason {
        self.inner.reason.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "UntestedInterval(start_j2000_s={}, end_j2000_s={}, reason={:?})",
            self.inner.start_j2000_s,
            self.inner.end_j2000_s,
            PyUntestedReason::from(self.inner.reason)
        )
    }
}

/// Maximal span of one satellite's data containing no splitting event.
#[pyclass(module = "sidereon._sidereon", name = "EventFreeArc", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyEventFreeArc {
    inner: EventFreeArc,
}

impl From<EventFreeArc> for PyEventFreeArc {
    fn from(inner: EventFreeArc) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyEventFreeArc {
    /// Satellite identifier.
    #[getter]
    fn satellite(&self) -> String {
        self.inner.satellite.to_string()
    }

    /// First usable epoch of the arc, seconds since J2000.
    #[getter]
    fn start_j2000_s(&self) -> f64 {
        self.inner.start_j2000_s
    }

    /// Last usable epoch of the arc, seconds since J2000.
    #[getter]
    fn end_j2000_s(&self) -> f64 {
        self.inner.end_j2000_s
    }

    /// Arc length in seconds (`end_j2000_s - start_j2000_s`).
    fn duration_s(&self) -> f64 {
        self.inner.duration_s()
    }

    fn __repr__(&self) -> String {
        format!(
            "EventFreeArc(satellite={:?}, start_j2000_s={}, end_j2000_s={})",
            self.inner.satellite.to_string(),
            self.inner.start_j2000_s,
            self.inner.end_j2000_s
        )
    }
}

/// Events and untested spans of one satellite over the data examined for it.
#[pyclass(module = "sidereon._sidereon", name = "SatelliteTimeline", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PySatelliteTimeline {
    inner: SatelliteTimeline,
}

impl From<SatelliteTimeline> for PySatelliteTimeline {
    fn from(inner: SatelliteTimeline) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySatelliteTimeline {
    /// Satellite identifier.
    #[getter]
    fn satellite(&self) -> String {
        self.inner.satellite.to_string()
    }

    /// First epoch examined, seconds since J2000.
    #[getter]
    fn first_j2000_s(&self) -> f64 {
        self.inner.first_j2000_s
    }

    /// Last epoch examined, seconds since J2000.
    #[getter]
    fn last_j2000_s(&self) -> f64 {
        self.inner.last_j2000_s
    }

    /// Detected events in start-epoch order.
    #[getter]
    fn events(&self) -> Vec<PySatelliteEvent> {
        self.inner
            .events
            .iter()
            .cloned()
            .map(PySatelliteEvent::from)
            .collect()
    }

    /// Spans not examined by a detector, in start-epoch order.
    #[getter]
    fn untested(&self) -> Vec<PyUntestedInterval> {
        self.inner
            .untested
            .iter()
            .copied()
            .map(PyUntestedInterval::from)
            .collect()
    }

    /// Events of one kind, in order.
    #[pyo3(signature = (kind))]
    fn events_of(&self, kind: PySatelliteEventKind) -> Vec<PySatelliteEvent> {
        self.inner
            .events_of(kind.into())
            .cloned()
            .map(PySatelliteEvent::from)
            .collect()
    }

    /// Event-free data length after the event at `index`, in seconds, or `None` if open-ended or out of range.
    #[pyo3(signature = (index))]
    fn clean_history_after_s(&self, index: usize) -> Option<f64> {
        self.inner.clean_history_after_s(index)
    }

    /// Maximal event-free arcs for `target`, in chronological order.
    #[pyo3(signature = (target))]
    fn event_free_arcs(&self, target: PyFitTarget) -> Vec<PyEventFreeArc> {
        self.inner
            .event_free_arcs(target.into())
            .into_iter()
            .map(PyEventFreeArc::from)
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "SatelliteTimeline(satellite={:?}, first_j2000_s={}, last_j2000_s={}, events={})",
            self.inner.satellite.to_string(),
            self.inner.first_j2000_s,
            self.inner.last_j2000_s,
            self.inner.events.len()
        )
    }
}

/// Timelines of every examined satellite in one time scale.
#[pyclass(
    module = "sidereon._sidereon",
    name = "SatelliteEventReport",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PySatelliteEventReport {
    inner: SatelliteEventReport,
}

impl From<SatelliteEventReport> for PySatelliteEventReport {
    fn from(inner: SatelliteEventReport) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySatelliteEventReport {
    /// Time scale of every epoch in the report.
    #[getter]
    fn time_scale(&self) -> PyTimeScale {
        self.inner.time_scale.into()
    }

    /// Mapping from satellite identifier to its `SatelliteTimeline`.
    #[getter]
    fn satellites<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (sat, timeline) in &self.inner.satellites {
            out.set_item(sat.to_string(), PySatelliteTimeline::from(timeline.clone()))?;
        }
        Ok(out)
    }

    /// Timeline of one satellite, or `None` if the satellite had no data.
    #[pyo3(signature = (satellite))]
    fn timeline(&self, satellite: &str) -> PyResult<Option<PySatelliteTimeline>> {
        let sat = parse_sat(satellite)?;
        Ok(self
            .inner
            .timeline(sat)
            .cloned()
            .map(PySatelliteTimeline::from))
    }

    /// Every event across all satellites, ordered by satellite then start epoch.
    fn events(&self) -> Vec<PySatelliteEvent> {
        self.inner
            .events()
            .cloned()
            .map(PySatelliteEvent::from)
            .collect()
    }

    /// Event-free arcs across all satellites for `target`.
    #[pyo3(signature = (target))]
    fn event_free_arcs(&self, target: PyFitTarget) -> Vec<PyEventFreeArc> {
        self.inner
            .event_free_arcs(target.into())
            .into_iter()
            .map(PyEventFreeArc::from)
            .collect()
    }

    /// Combine this report with another report in the same time scale.
    #[pyo3(signature = (other))]
    fn combine(&self, other: &PySatelliteEventReport) -> PyResult<PySatelliteEventReport> {
        self.inner
            .clone()
            .combine(other.inner.clone())
            .map(PySatelliteEventReport::from)
            .map_err(satellite_event_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "SatelliteEventReport(time_scale=TimeScale.{}, satellites={})",
            self.inner.time_scale.abbrev(),
            self.inner.satellites.len()
        )
    }
}

/// Post-event orbit and clock state seeded from the first healthy post-event broadcast data set.
#[pyclass(module = "sidereon._sidereon", name = "PostEventSeed", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyPostEventSeed {
    inner: PostEventSeed,
}

impl From<PostEventSeed> for PyPostEventSeed {
    fn from(inner: PostEventSeed) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPostEventSeed {
    /// Satellite identifier.
    #[getter]
    fn satellite(&self) -> String {
        self.inner.satellite.to_string()
    }

    /// State epoch in seconds since J2000 (GPS time).
    #[getter]
    fn epoch_j2000_s(&self) -> f64 {
        self.inner.epoch_j2000_s
    }

    /// ECEF antenna phase-center position in metres as a `(3,)` float64 array.
    #[getter]
    fn position_ecef_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.position_ecef_m)
    }

    /// ECEF velocity in m/s as a `(3,)` float64 array.
    #[getter]
    fn velocity_ecef_m_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.velocity_ecef_m_s)
    }

    /// Satellite clock offset in seconds (with relativity, without group delay).
    #[getter]
    fn clock_s(&self) -> f64 {
        self.inner.clock_s
    }

    /// Satellite clock drift in seconds per second.
    #[getter]
    fn clock_drift_s_s(&self) -> f64 {
        self.inner.clock_drift_s_s
    }

    /// Broadcast reference epoch `toe` in seconds since J2000 (GPS time).
    #[getter]
    fn toe_j2000_s(&self) -> f64 {
        self.inner.toe_j2000_s
    }

    /// Broadcast transmission epoch in seconds since J2000 (GPS time).
    #[getter]
    fn transmitted_j2000_s(&self) -> f64 {
        self.inner.transmitted_j2000_s
    }

    /// Broadcast-resolved event end epoch in seconds since J2000 (GPS time).
    #[getter]
    fn post_event_j2000_s(&self) -> f64 {
        self.inner.post_event_j2000_s
    }

    /// Issue of data of the selected broadcast data set, or `None`.
    #[getter]
    fn issue_of_data(&self) -> Option<PyBroadcastIssue> {
        self.inner.issue_of_data.map(PyBroadcastIssue::from)
    }

    /// Signal-in-space accuracy (URA/SISA) in metres, or `None`.
    #[getter]
    fn sv_accuracy_m(&self) -> Option<f64> {
        self.inner.sv_accuracy_m
    }

    /// Broadcast history available after the event, in seconds.
    #[getter]
    fn broadcast_history_s(&self) -> f64 {
        self.inner.broadcast_history_s
    }

    /// Post-event history available at `epoch_j2000_s`, in seconds (zero before `post_event_j2000_s`).
    #[pyo3(signature = (epoch_j2000_s))]
    fn history_s_at(&self, epoch_j2000_s: f64) -> f64 {
        self.inner.history_s_at(epoch_j2000_s)
    }

    fn __repr__(&self) -> String {
        format!(
            "PostEventSeed(satellite={:?}, epoch_j2000_s={}, post_event_j2000_s={})",
            self.inner.satellite.to_string(),
            self.inner.epoch_j2000_s,
            self.inner.post_event_j2000_s
        )
    }
}

/// Detect orbit maneuvers and discontinuities across a series of SP3 products.
///
/// When `options.gap_fit` is enabled, `gap_fit.fit.geometry_thresholds` must
/// have positive finite `cond_cutoff` and `gdop_cutoff` values; invalid values
/// raise `SatelliteEventError` with `detail["kind"] == "invalid_option"`.
///
/// Other `gap_fit.fit` options that no samples can be fitted with raise
/// `SatelliteEventError` with `detail["kind"] == "gap_fit_options"`, with or
/// without a gap in the series. `detail["source"]` has the cause: its `kind` is
/// `invalid_option`, `ut1_validity_mismatch`, `propagation`, `least_squares` or
/// `did_not_converge`, with the fields of that kind. A fit that fails on the
/// samples of one gap lists that gap in `SatelliteTimeline.untested` with
/// `UntestedReason.FIT_FAILED`.
#[pyfunction]
#[pyo3(signature = (products, options=None))]
fn sp3_orbit_events(
    py: Python<'_>,
    products: Vec<PyRef<'_, PySp3>>,
    options: Option<&PySp3OrbitEventOptions>,
) -> PyResult<PySatelliteEventReport> {
    let owned: Vec<Sp3> = products.iter().map(|p| p.inner.clone()).collect();
    let opts = options.map(|o| o.inner.clone()).unwrap_or_default();
    if let Some(gap_fit) = &opts.gap_fit {
        let thresholds = gap_fit.fit.geometry_thresholds;
        if !thresholds.cond_cutoff.is_finite() || thresholds.cond_cutoff <= 0.0 {
            return Err(satellite_event_error(
                CoreSatelliteEventError::InvalidOption {
                    field: "gap_fit.fit.geometry_thresholds.cond_cutoff",
                    reason: "not a positive finite number",
                },
            ));
        }
        if !thresholds.gdop_cutoff.is_finite() || thresholds.gdop_cutoff <= 0.0 {
            return Err(satellite_event_error(
                CoreSatelliteEventError::InvalidOption {
                    field: "gap_fit.fit.geometry_thresholds.gdop_cutoff",
                    reason: "not a positive finite number",
                },
            ));
        }
    }
    let report = crate::gil::release(py, move || {
        let refs: Vec<&Sp3> = owned.iter().collect();
        core_sp3_orbit_events(&refs, &opts)
    })
    .map_err(satellite_event_error)?;
    Ok(PySatelliteEventReport::from(report))
}

/// Detect clock jumps and clock-event flags across a series of SP3 products.
#[pyfunction]
#[pyo3(signature = (products, options=None))]
fn sp3_clock_events(
    py: Python<'_>,
    products: Vec<PyRef<'_, PySp3>>,
    options: Option<&PyClockJumpOptions>,
) -> PyResult<PySatelliteEventReport> {
    let owned: Vec<Sp3> = products.iter().map(|p| p.inner.clone()).collect();
    let opts = options.map(|o| o.inner.clone()).unwrap_or_default();
    let report = crate::gil::release(py, move || {
        let refs: Vec<&Sp3> = owned.iter().collect();
        core_sp3_clock_events(&refs, &opts)
    })
    .map_err(satellite_event_error)?;
    Ok(PySatelliteEventReport::from(report))
}

/// Detect phase jumps in one satellite's clock sample series.
#[pyfunction]
#[pyo3(signature = (satellite, samples, options=None))]
fn clock_series_jumps(
    satellite: &str,
    samples: Vec<PyClockSample>,
    options: Option<&PyClockJumpOptions>,
) -> PyResult<PySatelliteTimeline> {
    let sat = parse_sat(satellite)?;
    let core_samples: Vec<ClockSample> = samples.into_iter().map(|s| s.inner).collect();
    let opts = options.map(|o| o.inner.clone()).unwrap_or_default();
    core_clock_series_jumps(sat, &core_samples, &opts)
        .map(PySatelliteTimeline::from)
        .map_err(satellite_event_error)
}

/// Detect outages, maneuvers, and clock steps in a broadcast ephemeris product.
#[pyfunction]
#[pyo3(signature = (broadcast, options=None))]
fn broadcast_events(
    broadcast: &PyBroadcastEphemeris,
    options: Option<&PyBroadcastEventOptions>,
) -> PyResult<PySatelliteEventReport> {
    let opts = options.map(|o| o.inner.clone()).unwrap_or_default();
    core_broadcast_events(&broadcast.inner, &opts)
        .map(PySatelliteEventReport::from)
        .map_err(satellite_event_error)
}

/// Seed a satellite's post-event orbit and clock state from the first healthy broadcast data set.
#[pyfunction]
#[pyo3(signature = (broadcast, event, epoch_j2000_s=None, options=None))]
fn post_event_broadcast_seed(
    broadcast: &PyBroadcastEphemeris,
    event: &PySatelliteEvent,
    epoch_j2000_s: Option<f64>,
    options: Option<&PyBroadcastEventOptions>,
) -> PyResult<PyPostEventSeed> {
    let opts = options.map(|o| o.inner.clone()).unwrap_or_default();
    core_post_event_broadcast_seed(&broadcast.inner, &event.inner, epoch_j2000_s, &opts)
        .map(PyPostEventSeed::from)
        .map_err(satellite_event_error)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let event_err = py.get_type::<SatelliteEventError>();
    event_err.setattr("detail", py.None())?;
    m.add("SatelliteEventError", &event_err)?;
    m.add_class::<PySatelliteEventKind>()?;
    m.add_class::<PyUntestedReason>()?;
    m.add_class::<PyFitTarget>()?;
    m.add_class::<PySatelliteSelection>()?;
    m.add_class::<PyBroadcastIssue>()?;
    m.add_class::<PyEventEvidence>()?;
    m.add_class::<PyEventSize>()?;
    m.add_class::<PyClockSample>()?;
    m.add_class::<PyGapFitOptions>()?;
    m.add_class::<PySp3OrbitEventOptions>()?;
    m.add_class::<PyClockJumpOptions>()?;
    m.add_class::<PyBroadcastEventOptions>()?;
    m.add_class::<PySatelliteEvent>()?;
    m.add_class::<PyUntestedInterval>()?;
    m.add_class::<PyEventFreeArc>()?;
    m.add_class::<PySatelliteTimeline>()?;
    m.add_class::<PySatelliteEventReport>()?;
    m.add_class::<PyPostEventSeed>()?;
    m.add_function(wrap_pyfunction!(sp3_orbit_events, m)?)?;
    m.add_function(wrap_pyfunction!(sp3_clock_events, m)?)?;
    m.add_function(wrap_pyfunction!(clock_series_jumps, m)?)?;
    m.add_function(wrap_pyfunction!(broadcast_events, m)?)?;
    m.add_function(wrap_pyfunction!(post_event_broadcast_seed, m)?)?;
    Ok(())
}

#[cfg(all(test, feature = "test-harness"))]
mod error_detail_tests {
    use super::*;
    use crate::gil::PyErrExt;
    use sidereon_core::astro::time::model::TimeScale;
    use sidereon_core::ephemeris::{ContinuityOptionRejection, ContinuityOptionsError};
    use sidereon_core::{GnssSatelliteId, GnssSystem};

    #[test]
    fn satellite_event_error_maps_all_variants_with_structured_detail() {
        let g03 = GnssSatelliteId::new(GnssSystem::Gps, 3).expect("G03");
        let cases: Vec<(CoreSatelliteEventError, &'static str)> = vec![
            (CoreSatelliteEventError::NoProducts, "no_products"),
            (CoreSatelliteEventError::EmptySeries, "empty_series"),
            (
                CoreSatelliteEventError::MixedTimeScales {
                    first: TimeScale::Gpst,
                    other: TimeScale::Utc,
                },
                "mixed_time_scales",
            ),
            (
                CoreSatelliteEventError::InvalidOption {
                    field: "bound_m",
                    reason: "not a positive finite number",
                },
                "invalid_option",
            ),
            (
                CoreSatelliteEventError::InvalidSample {
                    index: 2,
                    reason: "epoch or clock is not finite",
                },
                "invalid_sample",
            ),
            (
                CoreSatelliteEventError::Continuity(ContinuityOptionsError {
                    field: "residual_tolerance_m",
                    value: -1.0,
                    reason: ContinuityOptionRejection::Negative,
                }),
                "continuity",
            ),
            (
                CoreSatelliteEventError::EventNotEnded { satellite: g03 },
                "event_not_ended",
            ),
            (
                CoreSatelliteEventError::NoPostEventEphemeris { satellite: g03 },
                "no_post_event_ephemeris",
            ),
            (
                CoreSatelliteEventError::SeedEpochOutsideEphemeris {
                    epoch_j2000_s: 100.0,
                    distance_s: 8000.0,
                    limit_s: 7201.0,
                },
                "seed_epoch_outside_ephemeris",
            ),
            (
                CoreSatelliteEventError::UnsupportedSystem(GnssSystem::Glonass),
                "unsupported_system",
            ),
            (
                CoreSatelliteEventError::SeedStateUnavailable { satellite: g03 },
                "seed_state_unavailable",
            ),
            (
                CoreSatelliteEventError::InvalidEvent {
                    satellite: g03,
                    reason: "start epoch follows end epoch",
                },
                "invalid_event",
            ),
            (
                CoreSatelliteEventError::InvalidTimeline {
                    satellite: g03,
                    reason: "first epoch follows last epoch",
                },
                "invalid_timeline",
            ),
            (
                CoreSatelliteEventError::NumericOverflow {
                    satellite: g03,
                    quantity: "clock_step_s",
                },
                "numeric_overflow",
            ),
        ];

        Python::with_gil(|py| {
            for (core_err, expected_kind) in cases {
                let py_err = satellite_event_error(core_err);
                assert!(py_err.exception(py).is_instance_of::<SatelliteEventError>());
                assert!(py_err.exception(py).is_instance_of::<SolveError>());
                let detail = py_err
                    .exception(py)
                    .getattr("detail")
                    .expect("detail attr")
                    .downcast_into::<PyDict>()
                    .expect("detail dict");
                let kind: String = detail
                    .get_item("kind")
                    .expect("kind lookup")
                    .expect("kind present")
                    .extract()
                    .expect("kind str");
                assert_eq!(kind, expected_kind);
            }
        });
    }
}
