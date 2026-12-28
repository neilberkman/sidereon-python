//! Compact mean-element (reduced-orbit) fitting and evaluation.
//!
//! Thin INTERFACE over the `sidereon_core::orbit` public API. It decodes
//! calendar epochs, ECEF samples, the time scale, and the model/frame selectors,
//! calls the functions of `sidereon_core::orbit`, and encodes the results back. No
//! fitting, element, or frame math lives here.

use numpy::PyArray1;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi::c_str;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3::Bound;

use sidereon_core::astro::math::least_squares::{
    NetlibNumerics, SolveError as LeastSquaresSolveError, SolveOptions,
};
use sidereon_core::astro::time::{TimeScale, Validated};
use sidereon_core::orbit::{
    drift_piecewise_reduced_orbit_source_with_validity as core_drift_piecewise_reduced_orbit_source,
    drift_reduced_orbit_source_with_validity as core_drift_reduced_orbit_source,
    drift_with_validity as core_drift, fit_gcrs_trust_region as core_fit_gcrs_trust_region,
    fit_piecewise_reduced_orbit_source_with_validity as core_fit_piecewise_reduced_orbit_source,
    fit_piecewise_with_validity as core_fit_piecewise,
    fit_reduced_orbit_source_with_validity as core_fit_reduced_orbit_source,
    fit_with_validity as core_fit, piecewise_drift_with_validity as core_piecewise_drift,
    piecewise_position_velocity_with_validity as core_piecewise_position_velocity,
    piecewise_position_with_validity as core_piecewise_position,
    position_velocity_gcrs_at_offset as core_position_velocity_gcrs_at_offset,
    position_velocity_with_validity as core_position_velocity,
    position_with_validity as core_position, sample_reduced_orbit_source_steps,
    select_piecewise_segment as core_select_segment, CalendarEpoch, EcefSample, Elements, Frame,
    Model, PiecewiseOrbit, PiecewiseOrbitError, PiecewiseOrbitSourceFitOptions, PiecewiseSegment,
    ReducedOrbit, ReducedOrbitError, ReducedOrbitSource, ReducedOrbitSourceDriftOptions,
    ReducedOrbitSourceError, ReducedOrbitSourceFitOptions, ReducedOrbitSourceSampling,
    ReducedOrbitSourceStepError, DEFAULT_MAX_SOURCE_STEPS,
};
use sidereon_core::GnssSatelliteId;

use crate::frames::PyTimeScale;
use crate::gil::PyErrExt;
use crate::satellites::{satellite_of, type_name, SatelliteArgument};
use crate::{
    binding_error, binding_error_detail, degrade_reason_label, PySp3, PyValidityMode, SolveError,
};

/// Map a core [`ReducedOrbitError`] into [`SolveError`] with typed `detail`.
fn reduced_orbit_err(err: ReducedOrbitError) -> PyErr {
    let exception = SolveError::new_err(err.to_string());
    match err {
        ReducedOrbitError::TooFewSamples { got, required } => {
            binding_error(exception, "too_few_samples", |detail| {
                detail.set_item("got", got)?;
                detail.set_item("required", required)
            })
        }
        ReducedOrbitError::InvalidWindow => binding_error(exception, "invalid_window", |_| Ok(())),
        ReducedOrbitError::SingularPlaneFit => {
            binding_error(exception, "singular_plane_fit", |_| Ok(()))
        }
        ReducedOrbitError::RaanAmbiguous => binding_error(exception, "raan_ambiguous", |_| Ok(())),
        ReducedOrbitError::Singular(source) => binding_error(exception, "singular", |detail| {
            let source = match source {
                LeastSquaresSolveError::SingularJacobian => {
                    binding_error_detail(detail.py(), "singular_jacobian", |_| Ok(()))
                }
                LeastSquaresSolveError::InvalidInput { field, reason } => {
                    binding_error_detail(detail.py(), "invalid_input", |source| {
                        source.set_item("field", field)?;
                        source.set_item("reason", reason)
                    })
                }
            }?;
            detail.set_item("source", source)
        }),
        ReducedOrbitError::FitDidNotConverge => {
            binding_error(exception, "fit_did_not_converge", |_| Ok(()))
        }
        ReducedOrbitError::InvalidInput { field, reason } => {
            binding_error(exception, "invalid_input", |detail| {
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)
            })
        }
        ReducedOrbitError::Ut1OutsideCoverage(reason) => {
            binding_error(exception, "ut1_outside_coverage", |detail| {
                detail.set_item("reason", degrade_reason_label(reason))
            })
        }
    }
}

/// Map a source-backed reduced-orbit failure into [`SolveError`] with typed `detail`.
fn reduced_orbit_source_err(err: ReducedOrbitSourceError) -> PyErr {
    let message = err.to_string();
    match err {
        ReducedOrbitSourceError::InvalidWindow => {
            binding_error(SolveError::new_err(message), "invalid_window", |_| Ok(()))
        }
        ReducedOrbitSourceError::InvalidCadence => {
            binding_error(SolveError::new_err(message), "invalid_cadence", |_| Ok(()))
        }
        ReducedOrbitSourceError::InvalidSegment => {
            binding_error(SolveError::new_err(message), "invalid_segment", |_| Ok(()))
        }
        ReducedOrbitSourceError::TooFewSamples { got, required } => {
            binding_error(SolveError::new_err(message), "too_few_samples", |detail| {
                detail.set_item("got", got)?;
                detail.set_item("required", required)
            })
        }
        ReducedOrbitSourceError::Reduced(inner) => reduced_orbit_err(inner),
        ReducedOrbitSourceError::Piecewise(inner) => piecewise_err(inner),
    }
}

/// Which mean-element model a reduced-orbit fit uses.
#[pyclass(module = "sidereon._sidereon", name = "ReducedOrbitModel", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyReducedOrbitModel {
    /// Circular orbit, eccentricity fixed at zero.
    CIRCULAR_SECULAR,
    /// Eccentric orbit via a nonsingular `(h, k)` parameterization.
    ECCENTRIC_SECULAR,
}

#[pymethods]
impl PyReducedOrbitModel {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyReducedOrbitModel> for Model {
    fn from(model: PyReducedOrbitModel) -> Self {
        match model {
            PyReducedOrbitModel::CIRCULAR_SECULAR => Model::CircularSecular,
            PyReducedOrbitModel::ECCENTRIC_SECULAR => Model::EccentricSecular,
        }
    }
}

impl From<Model> for PyReducedOrbitModel {
    fn from(model: Model) -> Self {
        match model {
            Model::CircularSecular => PyReducedOrbitModel::CIRCULAR_SECULAR,
            Model::EccentricSecular => PyReducedOrbitModel::ECCENTRIC_SECULAR,
        }
    }
}

/// Pair of `(3,)` numpy arrays returned for position/velocity queries.
type PyVec3Pair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

/// Reference frame for a reduced-orbit position/velocity evaluation.
#[pyclass(module = "sidereon._sidereon", name = "ReducedOrbitFrame", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types, clippy::upper_case_acronyms)]
pub enum PyReducedOrbitFrame {
    /// Inertial GCRS (ECI).
    GCRS,
    /// Earth-fixed ITRF/IGS ECEF.
    ECEF,
}

#[pymethods]
impl PyReducedOrbitFrame {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyReducedOrbitFrame> for Frame {
    fn from(frame: PyReducedOrbitFrame) -> Self {
        match frame {
            PyReducedOrbitFrame::GCRS => Frame::Gcrs,
            PyReducedOrbitFrame::ECEF => Frame::Ecef,
        }
    }
}

/// A calendar epoch (year, month, day, hour, minute, fractional second).
#[pyclass(module = "sidereon._sidereon", name = "CalendarEpoch")]
#[derive(Clone, Copy)]
pub struct PyCalendarEpoch {
    inner: CalendarEpoch,
}

#[pymethods]
impl PyCalendarEpoch {
    #[new]
    fn new(year: i32, month: i32, day: i32, hour: i32, minute: i32, second: f64) -> PyResult<Self> {
        if !second.is_finite() {
            return Err(PyValueError::new_err(
                "CalendarEpoch second must be finite (not NaN or infinite)",
            ));
        }
        Ok(Self {
            inner: CalendarEpoch::new(year, month, day, hour, minute, second),
        })
    }

    #[getter]
    fn year(&self) -> i32 {
        self.inner.year
    }

    #[getter]
    fn month(&self) -> i32 {
        self.inner.month
    }

    #[getter]
    fn day(&self) -> i32 {
        self.inner.day
    }

    #[getter]
    fn hour(&self) -> i32 {
        self.inner.hour
    }

    #[getter]
    fn minute(&self) -> i32 {
        self.inner.minute
    }

    #[getter]
    fn second(&self) -> f64 {
        self.inner.second
    }

    fn __repr__(&self) -> String {
        format!(
            "CalendarEpoch(year={}, month={}, day={}, hour={}, minute={}, second={})",
            self.inner.year,
            self.inner.month,
            self.inner.day,
            self.inner.hour,
            self.inner.minute,
            self.inner.second
        )
    }
}

/// Mean secular orbital elements for a reduced-orbit model.
#[pyclass(
    module = "sidereon._sidereon",
    name = "ReducedOrbitElements",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyReducedOrbitElements {
    inner: Elements,
}

#[pymethods]
impl PyReducedOrbitElements {
    /// Construct secular reduced-orbit elements.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        model,
        epoch,
        a_m,
        i_rad,
        raan_rad,
        raan_rate_rad_s,
        arg_lat_rad,
        mean_motion_rad_s,
        *,
        e,
        raan_rate_j2_rad_s,
        h,
        k,
        arg_perigee_rad,
    ))]
    fn new(
        model: PyReducedOrbitModel,
        epoch: &PyCalendarEpoch,
        a_m: f64,
        i_rad: f64,
        raan_rad: f64,
        raan_rate_rad_s: f64,
        arg_lat_rad: f64,
        mean_motion_rad_s: f64,
        e: f64,
        raan_rate_j2_rad_s: f64,
        h: f64,
        k: f64,
        arg_perigee_rad: f64,
    ) -> Self {
        Self {
            inner: Elements {
                model: model.into(),
                epoch: epoch.inner,
                a_m,
                e,
                i_rad,
                raan_rad,
                raan_rate_rad_s,
                raan_rate_j2_rad_s,
                arg_lat_rad,
                mean_motion_rad_s,
                h,
                k,
                arg_perigee_rad,
            },
        }
    }

    /// Mean-element model kind.
    #[getter]
    fn model(&self) -> PyReducedOrbitModel {
        self.inner.model.into()
    }

    /// Reference epoch `t0`.
    #[getter]
    fn epoch(&self) -> PyCalendarEpoch {
        PyCalendarEpoch {
            inner: self.inner.epoch,
        }
    }

    /// Semi-major axis `a`, metres.
    #[getter]
    fn a_m(&self) -> f64 {
        self.inner.a_m
    }

    /// Eccentricity.
    #[getter]
    fn e(&self) -> f64 {
        self.inner.e
    }

    /// Inclination `i`, radians.
    #[getter]
    fn i_rad(&self) -> f64 {
        self.inner.i_rad
    }

    /// Right ascension of the ascending node at `t0`, radians.
    #[getter]
    fn raan_rad(&self) -> f64 {
        self.inner.raan_rad
    }

    /// Nodal regression rate, radians per second.
    #[getter]
    fn raan_rate_rad_s(&self) -> f64 {
        self.inner.raan_rate_rad_s
    }

    /// J2 nodal-regression seed, radians per second.
    #[getter]
    fn raan_rate_j2_rad_s(&self) -> f64 {
        self.inner.raan_rate_j2_rad_s
    }

    /// Argument of latitude at `t0`, radians.
    #[getter]
    fn arg_lat_rad(&self) -> f64 {
        self.inner.arg_lat_rad
    }

    /// Mean motion `n`, radians per second.
    #[getter]
    fn mean_motion_rad_s(&self) -> f64 {
        self.inner.mean_motion_rad_s
    }

    /// Eccentricity vector component `h = e * sin(omega)`.
    #[getter]
    fn h(&self) -> f64 {
        self.inner.h
    }

    /// Eccentricity vector component `k = e * cos(omega)`.
    #[getter]
    fn k(&self) -> f64 {
        self.inner.k
    }

    /// Argument of perigee `omega`, radians.
    #[getter]
    fn arg_perigee_rad(&self) -> f64 {
        self.inner.arg_perigee_rad
    }

    fn __repr__(&self) -> String {
        format!(
            "ReducedOrbitElements(model={:?}, a_m={:.3}, i_rad={:.6})",
            self.inner.model, self.inner.a_m, self.inner.i_rad
        )
    }
}

/// A fitted reduced-orbit model: mean elements plus fit residual statistics.
///
/// Carries the time scale the fit was performed in; evaluation reinterprets
/// query epochs in that same scale.
#[pyclass(module = "sidereon._sidereon", name = "ReducedOrbit")]
#[derive(Clone, Copy)]
pub struct PyReducedOrbit {
    inner: ReducedOrbit,
    scale: TimeScale,
}

#[pymethods]
impl PyReducedOrbit {
    /// Fitted secular elements.
    #[getter]
    fn elements(&self) -> PyReducedOrbitElements {
        PyReducedOrbitElements {
            inner: self.inner.elements,
        }
    }

    /// Which mean-element model these elements belong to.
    #[getter]
    fn model(&self) -> PyReducedOrbitModel {
        self.inner.elements.model.into()
    }

    /// Time scale the model was fitted in.
    #[getter]
    fn scale(&self) -> PyTimeScale {
        self.scale.into()
    }

    /// Reference epoch `t0`; all linear angle advances are measured from here.
    #[getter]
    fn epoch(&self) -> PyCalendarEpoch {
        PyCalendarEpoch {
            inner: self.inner.elements.epoch,
        }
    }

    /// Semi-major axis `a`, meters.
    #[getter]
    fn a_m(&self) -> f64 {
        self.inner.elements.a_m
    }

    /// Eccentricity.
    #[getter]
    fn eccentricity(&self) -> f64 {
        self.inner.elements.e
    }

    /// Inclination `i`, radians.
    #[getter]
    fn inclination_rad(&self) -> f64 {
        self.inner.elements.i_rad
    }

    /// Right ascension of the ascending node at `t0`, radians.
    #[getter]
    fn raan_rad(&self) -> f64 {
        self.inner.elements.raan_rad
    }

    /// Fitted nodal regression rate, radians per second.
    #[getter]
    fn raan_rate_rad_s(&self) -> f64 {
        self.inner.elements.raan_rate_rad_s
    }

    /// J2 nodal-regression seed for `raan_rate`, radians per second.
    #[getter]
    fn raan_rate_j2_rad_s(&self) -> f64 {
        self.inner.elements.raan_rate_j2_rad_s
    }

    /// Argument of latitude at `t0`, radians.
    #[getter]
    fn arg_lat_rad(&self) -> f64 {
        self.inner.elements.arg_lat_rad
    }

    /// Mean motion `n`, radians per second.
    #[getter]
    fn mean_motion_rad_s(&self) -> f64 {
        self.inner.elements.mean_motion_rad_s
    }

    /// Eccentricity vector component `h = e*sin(omega)`.
    #[getter]
    fn h(&self) -> f64 {
        self.inner.elements.h
    }

    /// Eccentricity vector component `k = e*cos(omega)`.
    #[getter]
    fn k(&self) -> f64 {
        self.inner.elements.k
    }

    /// Argument of perigee `omega = atan2(h, k)`, radians.
    #[getter]
    fn arg_perigee_rad(&self) -> f64 {
        self.inner.elements.arg_perigee_rad
    }

    /// Root-mean-square GCRS position residual over the fit samples, meters.
    #[getter]
    fn rms_m(&self) -> f64 {
        self.inner.stats.rms_m
    }

    /// Maximum GCRS position residual over the fit samples, meters.
    #[getter]
    fn max_m(&self) -> f64 {
        self.inner.stats.max_m
    }

    /// Number of samples used in the fit.
    #[getter]
    fn n_samples(&self) -> usize {
        self.inner.stats.n_samples
    }

    /// Evaluate the model position at `epoch` in `frame`, meters.
    ///
    /// `epoch` is in the time scale of the orbit. An instant outside the UT1 table raises
    /// `SolveError`; `position_with_validity` takes another rule.
    fn position<'py>(
        &self,
        py: Python<'py>,
        epoch: &PyCalendarEpoch,
        frame: PyReducedOrbitFrame,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        strict(|validity| self.position_with_validity(py, epoch, frame, validity))
    }

    /// `position` with the rule for an instant outside the UT1 table. Returns the position and
    /// the reason, `"before_coverage"` or `"after_coverage"`, or `None`.
    #[pyo3(signature = (epoch, frame, *, validity=PyValidityMode::default()), text_signature = "($self, epoch, frame, *, validity=...)")]
    fn position_with_validity<'py>(
        &self,
        py: Python<'py>,
        epoch: &PyCalendarEpoch,
        frame: PyReducedOrbitFrame,
        validity: PyValidityMode,
    ) -> PyResult<WithReason<Bound<'py, PyArray1<f64>>>> {
        let found = core_position(
            &self.inner.elements,
            epoch.inner,
            self.scale,
            frame.into(),
            validity.into(),
        )
        .map_err(reduced_orbit_err)?;
        Ok(with_reason(found, |r| PyArray1::from_slice(py, &r)))
    }

    /// Evaluate the model position and velocity at `epoch` in `frame`.
    ///
    /// Returns `(position_m, velocity_m_s)`, each a `(3,)` array.
    fn position_velocity<'py>(
        &self,
        py: Python<'py>,
        epoch: &PyCalendarEpoch,
        frame: PyReducedOrbitFrame,
    ) -> PyResult<PyVec3Pair<'py>> {
        strict(|validity| self.position_velocity_with_validity(py, epoch, frame, validity))
    }

    /// `position_velocity` with the rule for an instant outside the UT1 table. Returns the pair
    /// and the reason, or `None`.
    #[pyo3(signature = (epoch, frame, *, validity=PyValidityMode::default()), text_signature = "($self, epoch, frame, *, validity=...)")]
    fn position_velocity_with_validity<'py>(
        &self,
        py: Python<'py>,
        epoch: &PyCalendarEpoch,
        frame: PyReducedOrbitFrame,
        validity: PyValidityMode,
    ) -> PyResult<WithReason<PyVec3Pair<'py>>> {
        let found = core_position_velocity(
            &self.inner.elements,
            epoch.inner,
            self.scale,
            frame.into(),
            validity.into(),
        )
        .map_err(reduced_orbit_err)?;
        Ok(with_reason(found, |(r, v)| {
            (PyArray1::from_slice(py, &r), PyArray1::from_slice(py, &v))
        }))
    }

    /// Evaluate the model against truth ECEF samples.
    ///
    /// `truth` is a list of `(CalendarEpoch, x_m, y_m, z_m)` with times in the time scale of
    /// the orbit. Returns a [`DriftReport`].
    fn drift(
        &self,
        truth: Vec<(Py<PyCalendarEpoch>, f64, f64, f64)>,
        threshold_m: f64,
        py: Python<'_>,
    ) -> PyResult<PyDriftReport> {
        strict(|validity| self.drift_with_validity(truth, threshold_m, validity, py))
    }

    /// `drift` with the rule for instants outside the UT1 table. Returns the report and the
    /// reason for the first such instant, or `None`.
    #[pyo3(signature = (truth, threshold_m, *, validity=PyValidityMode::default()), text_signature = "($self, truth, threshold_m, *, validity=...)")]
    fn drift_with_validity(
        &self,
        truth: Vec<(Py<PyCalendarEpoch>, f64, f64, f64)>,
        threshold_m: f64,
        validity: PyValidityMode,
        py: Python<'_>,
    ) -> PyResult<WithReason<PyDriftReport>> {
        let samples = decode_samples(py, &truth)?;
        let found = core_drift(
            &self.inner.elements,
            &samples,
            self.scale,
            threshold_m,
            validity.into(),
        )
        .map_err(reduced_orbit_err)?;
        Ok(with_reason(found, py_drift_report))
    }

    fn __repr__(&self) -> String {
        format!(
            "ReducedOrbit(model={:?}, a_m={:.3}, rms_m={:.3}, max_m={:.3}, n_samples={})",
            self.inner.elements.model,
            self.inner.elements.a_m,
            self.inner.stats.rms_m,
            self.inner.stats.max_m,
            self.inner.stats.n_samples
        )
    }
}

/// Model-vs-truth drift evaluation over a horizon of truth samples.
#[pyclass(module = "sidereon._sidereon", name = "DriftReport")]
#[derive(Clone)]
pub struct PyDriftReport {
    errors_m: Vec<f64>,
    max_m: f64,
    rms_m: f64,
    threshold_horizon: Option<PyCalendarEpoch>,
}

#[pymethods]
impl PyDriftReport {
    /// Per-epoch position error magnitudes, in input order, meters.
    #[getter]
    fn errors_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.errors_m)
    }

    /// Maximum error over the horizon, meters.
    #[getter]
    fn max_m(&self) -> f64 {
        self.max_m
    }

    /// Root-mean-square error over the horizon, meters.
    #[getter]
    fn rms_m(&self) -> f64 {
        self.rms_m
    }

    /// First epoch at which the error crosses the threshold, or `None`.
    #[getter]
    fn threshold_horizon(&self) -> Option<PyCalendarEpoch> {
        self.threshold_horizon
    }

    fn __repr__(&self) -> String {
        format!(
            "DriftReport(n={}, max_m={:.3}, rms_m={:.3}, crossed={})",
            self.errors_m.len(),
            self.max_m,
            self.rms_m,
            self.threshold_horizon.is_some()
        )
    }
}

/// A source-backed reduced-orbit fit plus sampling metadata.
#[pyclass(module = "sidereon._sidereon", name = "ReducedOrbitSourceFit")]
#[derive(Clone, Copy)]
pub struct PyReducedOrbitSourceFit {
    orbit: PyReducedOrbit,
    requested_samples: usize,
}

#[pymethods]
impl PyReducedOrbitSourceFit {
    /// The fitted reduced-orbit model.
    #[getter]
    fn orbit(&self) -> PyReducedOrbit {
        self.orbit
    }

    /// Number of source samples requested from the sampling window.
    #[getter]
    fn requested_samples(&self) -> usize {
        self.requested_samples
    }

    fn __repr__(&self) -> String {
        format!(
            "ReducedOrbitSourceFit(requested_samples={}, orbit={:?})",
            self.requested_samples, self.orbit.inner.elements.model
        )
    }
}

/// A sequence of reduced orbits fitted to a source, with the number of its samples.
#[pyclass(
    module = "sidereon._sidereon",
    name = "PiecewiseOrbitSourceFit",
    frozen,
    get_all
)]
struct PyPiecewiseOrbitSourceFit {
    /// The fitted orbits.
    orbit: PyPiecewiseOrbit,
    /// Number of steps of the window, each of which gave a position.
    requested_samples: usize,
}

#[pymethods]
impl PyPiecewiseOrbitSourceFit {
    fn __repr__(&self) -> String {
        format!(
            "PiecewiseOrbitSourceFit(requested_samples={}, n_segments={})",
            self.requested_samples,
            self.orbit.inner.segments.len()
        )
    }
}

/// A source-backed reduced-orbit drift report plus sampling metadata.
#[pyclass(module = "sidereon._sidereon", name = "ReducedOrbitSourceDrift")]
#[derive(Clone)]
pub struct PyReducedOrbitSourceDrift {
    report: PyDriftReport,
    requested_samples: usize,
}

impl PyReducedOrbitSourceDrift {
    fn from_core(drift: sidereon_core::orbit::ReducedOrbitSourceDrift) -> Self {
        Self {
            report: py_drift_report(drift.report),
            requested_samples: drift.requested_samples,
        }
    }
}

#[pymethods]
impl PyReducedOrbitSourceDrift {
    /// Model-vs-source drift report.
    #[getter]
    fn report(&self) -> PyDriftReport {
        self.report.clone()
    }

    /// Number of source samples requested from the sampling window.
    #[getter]
    fn requested_samples(&self) -> usize {
        self.requested_samples
    }

    fn __repr__(&self) -> String {
        format!(
            "ReducedOrbitSourceDrift(requested_samples={}, max_m={:.3})",
            self.requested_samples, self.report.max_m
        )
    }
}

/// A value, and the reason for an instant outside the UT1 table where the rule allows one.
type WithReason<T> = (T, Option<&'static str>);

fn with_reason<T, U>(found: Validated<T>, value: impl FnOnce(T) -> U) -> WithReason<U> {
    (value(found.value), found.degraded.map(degrade_reason_label))
}

/// The value of a call under the strict rule, which has no reason to give.
fn strict<T>(call: impl FnOnce(PyValidityMode) -> PyResult<WithReason<T>>) -> PyResult<T> {
    call(PyValidityMode::STRICT).map(|(value, _)| value)
}

fn decode_samples(
    py: Python<'_>,
    samples: &[(Py<PyCalendarEpoch>, f64, f64, f64)],
) -> PyResult<Vec<EcefSample>> {
    samples
        .iter()
        .map(|(epoch, x_m, y_m, z_m)| {
            Ok(EcefSample::new(
                epoch.try_borrow(py)?.inner,
                *x_m,
                *y_m,
                *z_m,
            ))
        })
        .collect()
}

/// Fit a reduced-orbit model to ECEF samples.
///
/// `samples` is a list of `(CalendarEpoch, x_m, y_m, z_m)` in ITRF meters,
/// interpreted in `scale`.
#[pyfunction]
#[pyo3(signature = (samples, scale, model))]
fn reduced_orbit_fit(
    py: Python<'_>,
    samples: Vec<(Py<PyCalendarEpoch>, f64, f64, f64)>,
    scale: PyTimeScale,
    model: PyReducedOrbitModel,
) -> PyResult<PyReducedOrbit> {
    strict(|validity| reduced_orbit_fit_with_validity(py, samples, scale, model, validity))
}

/// [`reduced_orbit_fit`] with the rule for instants outside the UT1 table. Returns the orbit and the
/// reason for the first such instant, `"before_coverage"` or `"after_coverage"`, or `None`.
#[pyfunction]
#[pyo3(signature = (samples, scale, model, *, validity=PyValidityMode::default()), text_signature = "(samples, scale, model, *, validity=...)")]
#[allow(clippy::too_many_arguments)]
fn reduced_orbit_fit_with_validity(
    py: Python<'_>,
    samples: Vec<(Py<PyCalendarEpoch>, f64, f64, f64)>,
    scale: PyTimeScale,
    model: PyReducedOrbitModel,
    validity: PyValidityMode,
) -> PyResult<WithReason<PyReducedOrbit>> {
    let ecef = decode_samples(py, &samples)?;
    let scale: TimeScale = scale.into();
    let found = core_fit(&ecef, scale, model.into(), validity.into()).map_err(reduced_orbit_err)?;
    Ok(with_reason(found, |inner| PyReducedOrbit { inner, scale }))
}

fn parse_satellite(token: &str) -> PyResult<GnssSatelliteId> {
    token
        .parse::<GnssSatelliteId>()
        .map_err(|err| PyValueError::new_err(format!("invalid satellite token {token:?}: {err}")))
}

fn source_sampling(
    t0: &PyCalendarEpoch,
    t1: &PyCalendarEpoch,
    cadence_s: f64,
) -> ReducedOrbitSourceSampling {
    ReducedOrbitSourceSampling::new(t0.inner, t1.inner, cadence_s)
}

fn py_drift_report(report: sidereon_core::orbit::DriftReport) -> PyDriftReport {
    PyDriftReport {
        errors_m: report.per_epoch.iter().map(|entry| entry.error_m).collect(),
        max_m: report.max_m,
        rms_m: report.rms_m,
        threshold_horizon: report
            .threshold_horizon
            .map(|epoch| PyCalendarEpoch { inner: epoch }),
    }
}

/// The source of the calls that sample one: an SP3 product and its satellite, or a
/// satellite for SGP4.
enum SampledSource<'py> {
    Sp3(PyRef<'py, PySp3>, GnssSatelliteId),
    Sgp4(Box<SatelliteArgument>),
}

impl<'py> SampledSource<'py> {
    fn new(source: &Bound<'py, PyAny>, satellite: Option<&str>) -> PyResult<Self> {
        if let Ok(sp3) = source.extract::<PyRef<'py, PySp3>>() {
            let satellite = satellite
                .ok_or_else(|| PyValueError::new_err("satellite is required for the source Sp3"))?;
            return Ok(Self::Sp3(sp3, parse_satellite(satellite)?));
        }
        let found = satellite_of(source).map_err(|error| {
            if error.exception(source.py()).is_instance_of::<PyTypeError>() {
                PyTypeError::new_err(format!(
                    "source must be Sp3, Tle, OmmSatellite, Sgp4Satellite or ElementSet, not {}",
                    type_name(source)
                ))
            } else {
                error
            }
        })?;
        if satellite.is_some() {
            return Err(PyValueError::new_err(
                "satellite selects one of an Sp3 product; this source is one satellite",
            ));
        }
        Ok(Self::Sgp4(Box::new(found)))
    }

    fn core(&self) -> ReducedOrbitSource<'_> {
        match self {
            Self::Sp3(sp3, satellite) => ReducedOrbitSource::Sp3 {
                product: &sp3.inner,
                satellite: *satellite,
            },
            Self::Sgp4(satellite) => ReducedOrbitSource::Sgp4 {
                satellite: &satellite.0,
            },
        }
    }

    fn scale(&self) -> TimeScale {
        match self {
            Self::Sp3(sp3, _) => sp3.inner.header.time_scale,
            Self::Sgp4(_) => TimeScale::Utc,
        }
    }

    /// Refuse an orbit in another time scale: the engine reads its epochs in that of the
    /// source.
    fn check_scale(&self, orbit: TimeScale) -> PyResult<()> {
        let source = self.scale();
        if orbit == source {
            return Ok(());
        }
        Err(PyValueError::new_err(format!(
            "orbit is in the time scale {} and the source in {}; fit the orbit to samples with \
             times in {}",
            orbit.abbrev(),
            source.abbrev(),
            source.abbrev()
        )))
    }
}

/// Fit a reduced-orbit model to the positions of a source at equal steps.
///
/// `source` is an `Sp3` product, with the `satellite` to sample, or a `Tle`, `OmmSatellite`,
/// `Sgp4Satellite` or `ElementSet`. `t0` and `t1` are in the time scale of the source, that
/// of the header of the product or UTC, and `cadence_s` is the step. A step without a
/// position raises `SolveError`; [`reduced_orbit_sample_source`] names the steps that have
/// none. A window with more than `max_steps` steps and an instant outside the UT1 table
/// raise `SolveError` too.
#[pyfunction]
#[pyo3(signature = (source, t0, t1, cadence_s, model, *, satellite=None, max_steps=DEFAULT_MAX_SOURCE_STEPS), text_signature = "(source, t0, t1, cadence_s, model, *, satellite=None, max_steps=...)")]
#[allow(clippy::too_many_arguments)]
fn reduced_orbit_fit_source(
    source: &Bound<'_, PyAny>,
    t0: &PyCalendarEpoch,
    t1: &PyCalendarEpoch,
    cadence_s: f64,
    model: PyReducedOrbitModel,
    satellite: Option<&str>,
    max_steps: u64,
) -> PyResult<PyReducedOrbitSourceFit> {
    strict(|validity| {
        reduced_orbit_fit_source_with_validity(
            source, t0, t1, cadence_s, model, satellite, max_steps, validity,
        )
    })
}

/// [`reduced_orbit_fit_source`] with the rule for instants outside the UT1 table. Returns the fit and the
/// reason for the first such instant, `"before_coverage"` or `"after_coverage"`, or `None`.
#[pyfunction]
#[pyo3(signature = (source, t0, t1, cadence_s, model, *, satellite=None, max_steps=DEFAULT_MAX_SOURCE_STEPS, validity=PyValidityMode::default()), text_signature = "(source, t0, t1, cadence_s, model, *, satellite=None, max_steps=..., validity=...)")]
#[allow(clippy::too_many_arguments)]
fn reduced_orbit_fit_source_with_validity(
    source: &Bound<'_, PyAny>,
    t0: &PyCalendarEpoch,
    t1: &PyCalendarEpoch,
    cadence_s: f64,
    model: PyReducedOrbitModel,
    satellite: Option<&str>,
    max_steps: u64,
    validity: PyValidityMode,
) -> PyResult<WithReason<PyReducedOrbitSourceFit>> {
    let source = SampledSource::new(source, satellite)?;
    let options =
        ReducedOrbitSourceFitOptions::new(source_sampling(t0, t1, cadence_s), model.into())
            .with_max_steps(max_steps);
    let found = core_fit_reduced_orbit_source(source.core(), options, validity.into())
        .map_err(reduced_orbit_source_err)?;
    Ok(with_reason(found, |fit| PyReducedOrbitSourceFit {
        orbit: PyReducedOrbit {
            inner: fit.orbit,
            scale: source.scale(),
        },
        requested_samples: fit.requested_samples,
    }))
}

/// Compare a reduced orbit with the positions of a source at equal steps. The source and
/// the options are those of [`reduced_orbit_fit_source`]; the times are in the time scale of
/// the source. An orbit in another time scale raises `ValueError`.
#[pyfunction]
#[pyo3(signature = (orbit, source, t0, t1, cadence_s, threshold_m, *, satellite=None, max_steps=DEFAULT_MAX_SOURCE_STEPS), text_signature = "(orbit, source, t0, t1, cadence_s, threshold_m, *, satellite=None, max_steps=...)")]
#[allow(clippy::too_many_arguments)]
fn reduced_orbit_drift_source(
    orbit: &PyReducedOrbit,
    source: &Bound<'_, PyAny>,
    t0: &PyCalendarEpoch,
    t1: &PyCalendarEpoch,
    cadence_s: f64,
    threshold_m: f64,
    satellite: Option<&str>,
    max_steps: u64,
) -> PyResult<PyReducedOrbitSourceDrift> {
    strict(|validity| {
        reduced_orbit_drift_source_with_validity(
            orbit,
            source,
            t0,
            t1,
            cadence_s,
            threshold_m,
            satellite,
            max_steps,
            validity,
        )
    })
}

/// [`reduced_orbit_drift_source`] with the rule for instants outside the UT1 table. Returns the drift and the
/// reason for the first such instant, `"before_coverage"` or `"after_coverage"`, or `None`.
#[pyfunction]
#[pyo3(signature = (orbit, source, t0, t1, cadence_s, threshold_m, *, satellite=None, max_steps=DEFAULT_MAX_SOURCE_STEPS, validity=PyValidityMode::default()), text_signature = "(orbit, source, t0, t1, cadence_s, threshold_m, *, satellite=None, max_steps=..., validity=...)")]
#[allow(clippy::too_many_arguments)]
fn reduced_orbit_drift_source_with_validity(
    orbit: &PyReducedOrbit,
    source: &Bound<'_, PyAny>,
    t0: &PyCalendarEpoch,
    t1: &PyCalendarEpoch,
    cadence_s: f64,
    threshold_m: f64,
    satellite: Option<&str>,
    max_steps: u64,
    validity: PyValidityMode,
) -> PyResult<WithReason<PyReducedOrbitSourceDrift>> {
    let source = SampledSource::new(source, satellite)?;
    source.check_scale(orbit.scale)?;
    let options =
        ReducedOrbitSourceDriftOptions::new(source_sampling(t0, t1, cadence_s), threshold_m)
            .with_max_steps(max_steps);
    core_drift_reduced_orbit_source(
        &orbit.inner.elements,
        source.core(),
        options,
        validity.into(),
    )
    .map(|found| with_reason(found, PyReducedOrbitSourceDrift::from_core))
    .map_err(reduced_orbit_source_err)
}

/// Fit a sequence of reduced orbits of `segment_s` seconds each to the positions of a source.
/// The source and the options are those of [`reduced_orbit_fit_source`].
#[pyfunction]
#[pyo3(signature = (source, t0, t1, cadence_s, model, segment_s, *, satellite=None, max_steps=DEFAULT_MAX_SOURCE_STEPS), text_signature = "(source, t0, t1, cadence_s, model, segment_s, *, satellite=None, max_steps=...)")]
#[allow(clippy::too_many_arguments)]
fn reduced_orbit_fit_piecewise_source(
    source: &Bound<'_, PyAny>,
    t0: &PyCalendarEpoch,
    t1: &PyCalendarEpoch,
    cadence_s: f64,
    model: PyReducedOrbitModel,
    segment_s: f64,
    satellite: Option<&str>,
    max_steps: u64,
) -> PyResult<PyPiecewiseOrbitSourceFit> {
    strict(|validity| {
        reduced_orbit_fit_piecewise_source_with_validity(
            source, t0, t1, cadence_s, model, segment_s, satellite, max_steps, validity,
        )
    })
}

/// [`reduced_orbit_fit_piecewise_source`] with the rule for instants outside the UT1 table. Returns the fit and the
/// reason for the first such instant, `"before_coverage"` or `"after_coverage"`, or `None`.
#[pyfunction]
#[pyo3(signature = (source, t0, t1, cadence_s, model, segment_s, *, satellite=None, max_steps=DEFAULT_MAX_SOURCE_STEPS, validity=PyValidityMode::default()), text_signature = "(source, t0, t1, cadence_s, model, segment_s, *, satellite=None, max_steps=..., validity=...)")]
#[allow(clippy::too_many_arguments)]
fn reduced_orbit_fit_piecewise_source_with_validity(
    source: &Bound<'_, PyAny>,
    t0: &PyCalendarEpoch,
    t1: &PyCalendarEpoch,
    cadence_s: f64,
    model: PyReducedOrbitModel,
    segment_s: f64,
    satellite: Option<&str>,
    max_steps: u64,
    validity: PyValidityMode,
) -> PyResult<WithReason<PyPiecewiseOrbitSourceFit>> {
    let source = SampledSource::new(source, satellite)?;
    let options = PiecewiseOrbitSourceFitOptions::new(
        source_sampling(t0, t1, cadence_s),
        model.into(),
        segment_s,
    )
    .with_max_steps(max_steps);
    let found = core_fit_piecewise_reduced_orbit_source(source.core(), options, validity.into())
        .map_err(reduced_orbit_source_err)?;
    Ok(with_reason(found, |fit| PyPiecewiseOrbitSourceFit {
        orbit: PyPiecewiseOrbit {
            inner: fit.orbit,
            scale: source.scale(),
        },
        requested_samples: fit.requested_samples,
    }))
}

/// Compare a sequence of reduced orbits with the positions of a source at equal steps, as
/// [`reduced_orbit_drift_source`] does for one orbit.
#[pyfunction]
#[pyo3(signature = (orbit, source, t0, t1, cadence_s, threshold_m, *, satellite=None, max_steps=DEFAULT_MAX_SOURCE_STEPS), text_signature = "(orbit, source, t0, t1, cadence_s, threshold_m, *, satellite=None, max_steps=...)")]
#[allow(clippy::too_many_arguments)]
fn reduced_orbit_drift_piecewise_source(
    orbit: &PyPiecewiseOrbit,
    source: &Bound<'_, PyAny>,
    t0: &PyCalendarEpoch,
    t1: &PyCalendarEpoch,
    cadence_s: f64,
    threshold_m: f64,
    satellite: Option<&str>,
    max_steps: u64,
) -> PyResult<PyReducedOrbitSourceDrift> {
    strict(|validity| {
        reduced_orbit_drift_piecewise_source_with_validity(
            orbit,
            source,
            t0,
            t1,
            cadence_s,
            threshold_m,
            satellite,
            max_steps,
            validity,
        )
    })
}

/// [`reduced_orbit_drift_piecewise_source`] with the rule for instants outside the UT1 table. Returns the drift and the
/// reason for the first such instant, `"before_coverage"` or `"after_coverage"`, or `None`.
#[pyfunction]
#[pyo3(signature = (orbit, source, t0, t1, cadence_s, threshold_m, *, satellite=None, max_steps=DEFAULT_MAX_SOURCE_STEPS, validity=PyValidityMode::default()), text_signature = "(orbit, source, t0, t1, cadence_s, threshold_m, *, satellite=None, max_steps=..., validity=...)")]
#[allow(clippy::too_many_arguments)]
fn reduced_orbit_drift_piecewise_source_with_validity(
    orbit: &PyPiecewiseOrbit,
    source: &Bound<'_, PyAny>,
    t0: &PyCalendarEpoch,
    t1: &PyCalendarEpoch,
    cadence_s: f64,
    threshold_m: f64,
    satellite: Option<&str>,
    max_steps: u64,
    validity: PyValidityMode,
) -> PyResult<WithReason<PyReducedOrbitSourceDrift>> {
    let source = SampledSource::new(source, satellite)?;
    source.check_scale(orbit.scale)?;
    let options =
        ReducedOrbitSourceDriftOptions::new(source_sampling(t0, t1, cadence_s), threshold_m)
            .with_max_steps(max_steps);
    core_drift_piecewise_reduced_orbit_source(&orbit.inner, source.core(), options, validity.into())
        .map(|found| with_reason(found, PyReducedOrbitSourceDrift::from_core))
        .map_err(reduced_orbit_source_err)
}

/// One step of [`reduced_orbit_sample_source`]: its epoch in the time scale of the source and
/// the earth-fixed position in metres, or `None` and the `error` that says why there is none.
#[pyclass(
    module = "sidereon._sidereon",
    name = "ReducedOrbitSourceStep",
    frozen,
    get_all
)]
struct PyReducedOrbitSourceStep {
    epoch: PyCalendarEpoch,
    position_m: Option<[f64; 3]>,
    error: Option<String>,
    error_kind: Option<&'static str>,
}

#[pymethods]
impl PyReducedOrbitSourceStep {
    fn __repr__(&self) -> String {
        format!(
            "ReducedOrbitSourceStep(epoch={}, position_m={}, error={})",
            self.epoch.__repr__(),
            self.position_m
                .map_or_else(|| "None".to_owned(), |position| format!("{position:?}")),
            self.error
                .as_ref()
                .map_or_else(|| "None".to_owned(), |error| format!("{error:?}"))
        )
    }
}

/// The positions of a source at the equal steps that [`reduced_orbit_fit_source`] samples,
/// with the reason for each step without one.
///
/// Returns the steps as `ReducedOrbitSourceStep` and the reason for the first instant outside
/// the UT1 table, or `None`. `validity` is the rule for such instants. `error_kind` of a step
/// is `"no_instant"`, `"sp3"`, `"sgp4"` or `"frame"`. The positions go to
/// [`reduced_orbit_fit`] and [`reduced_orbit_fit_piecewise`].
#[pyfunction]
#[pyo3(signature = (source, t0, t1, cadence_s, *, satellite=None, max_steps=DEFAULT_MAX_SOURCE_STEPS, validity=PyValidityMode::default()), text_signature = "(source, t0, t1, cadence_s, *, satellite=None, max_steps=..., validity=...)")]
#[allow(clippy::too_many_arguments)]
fn reduced_orbit_sample_source(
    source: &Bound<'_, PyAny>,
    t0: &PyCalendarEpoch,
    t1: &PyCalendarEpoch,
    cadence_s: f64,
    satellite: Option<&str>,
    max_steps: u64,
    validity: PyValidityMode,
) -> PyResult<(Vec<PyReducedOrbitSourceStep>, Option<&'static str>)> {
    let source = SampledSource::new(source, satellite)?;
    let steps = sample_reduced_orbit_source_steps(
        source.core(),
        source_sampling(t0, t1, cadence_s),
        max_steps,
        validity.into(),
    )
    .map_err(reduced_orbit_source_err)?;
    let degraded = steps.degraded.map(degrade_reason_label);
    let steps = steps
        .value
        .into_iter()
        .map(|step| {
            let (position_m, error) = match step.outcome {
                Ok(sample) => (Some([sample.x_m, sample.y_m, sample.z_m]), None),
                Err(error) => (None, Some(error)),
            };
            PyReducedOrbitSourceStep {
                epoch: PyCalendarEpoch { inner: step.epoch },
                position_m,
                error_kind: error.as_ref().map(step_error_kind),
                error: error.map(|error| error.to_string()),
            }
        })
        .collect();
    Ok((steps, degraded))
}

fn step_error_kind(error: &ReducedOrbitSourceStepError) -> &'static str {
    match error {
        ReducedOrbitSourceStepError::NoInstant => "no_instant",
        ReducedOrbitSourceStepError::Sp3(_) => "sp3",
        ReducedOrbitSourceStepError::Sgp4(_) => "sgp4",
        ReducedOrbitSourceStepError::Frame(_) => "frame",
        _ => "other",
    }
}

fn warn_sp3_source(py: Python<'_>, message: &std::ffi::CStr) -> PyResult<()> {
    PyErr::warn(
        py,
        &py.get_type::<pyo3::exceptions::PyDeprecationWarning>(),
        message,
        2,
    )
}

/// Deprecated: use [`reduced_orbit_fit_source`]. Sample an SP3 product and fit a
/// reduced-orbit model.
#[pyfunction]
#[pyo3(signature = (sp3, satellite, t0, t1, cadence_s, model))]
fn reduced_orbit_fit_sp3_source(
    sp3: &Bound<'_, PySp3>,
    satellite: &str,
    t0: &PyCalendarEpoch,
    t1: &PyCalendarEpoch,
    cadence_s: f64,
    model: PyReducedOrbitModel,
) -> PyResult<PyReducedOrbitSourceFit> {
    warn_sp3_source(
        sp3.py(),
        c_str!("reduced_orbit_fit_sp3_source is deprecated; use reduced_orbit_fit_source"),
    )?;
    reduced_orbit_fit_source(
        sp3.as_any(),
        t0,
        t1,
        cadence_s,
        model,
        Some(satellite),
        DEFAULT_MAX_SOURCE_STEPS,
    )
}

/// Deprecated: use [`reduced_orbit_drift_source`]. Sample an SP3 product and evaluate a
/// reduced orbit against it.
#[pyfunction]
#[pyo3(signature = (orbit, sp3, satellite, t0, t1, cadence_s, threshold_m))]
fn reduced_orbit_drift_sp3_source(
    orbit: &PyReducedOrbit,
    sp3: &Bound<'_, PySp3>,
    satellite: &str,
    t0: &PyCalendarEpoch,
    t1: &PyCalendarEpoch,
    cadence_s: f64,
    threshold_m: f64,
) -> PyResult<PyReducedOrbitSourceDrift> {
    warn_sp3_source(
        sp3.py(),
        c_str!("reduced_orbit_drift_sp3_source is deprecated; use reduced_orbit_drift_source"),
    )?;
    reduced_orbit_drift_source(
        orbit,
        sp3.as_any(),
        t0,
        t1,
        cadence_s,
        threshold_m,
        Some(satellite),
        DEFAULT_MAX_SOURCE_STEPS,
    )
}

/// Map a piecewise reduced-orbit failure to a [`SolveError`](crate::SolveError),
/// preserving the engine's reason and typed `detail` (the underlying
/// single-segment error keeps its own message and typed `detail`).
fn piecewise_err(err: PiecewiseOrbitError) -> PyErr {
    match err {
        PiecewiseOrbitError::InvalidSegment => binding_error(
            SolveError::new_err(
                "piecewise segment length is missing, non-positive, or rounds below one second",
            ),
            "invalid_segment",
            |_| Ok(()),
        ),
        PiecewiseOrbitError::OutOfRange => binding_error(
            SolveError::new_err("query epoch is outside the piecewise model coverage"),
            "out_of_range",
            |_| Ok(()),
        ),
        PiecewiseOrbitError::TooFewSamples { got, required } => binding_error(
            SolveError::new_err(format!(
                "piecewise fit needs at least {required} samples, got {got}"
            )),
            "too_few_samples",
            |detail| {
                detail.set_item("got", got)?;
                detail.set_item("required", required)
            },
        ),
        PiecewiseOrbitError::Reduced(inner) => reduced_orbit_err(inner),
    }
}

/// One contiguous segment of a piecewise reduced orbit: its `[t0, t1)` coverage
/// (inclusive `t1` only for the final segment) and the fitted model.
#[pyclass(module = "sidereon._sidereon", name = "PiecewiseSegment")]
#[derive(Clone)]
pub struct PyPiecewiseSegment {
    inner: PiecewiseSegment,
    scale: TimeScale,
}

#[pymethods]
impl PyPiecewiseSegment {
    /// Inclusive segment start epoch.
    #[getter]
    fn t0(&self) -> PyCalendarEpoch {
        PyCalendarEpoch {
            inner: self.inner.t0,
        }
    }

    /// Segment end epoch (exclusive, except inclusive on the final segment).
    #[getter]
    fn t1(&self) -> PyCalendarEpoch {
        PyCalendarEpoch {
            inner: self.inner.t1,
        }
    }

    /// The fitted reduced-orbit model for this segment.
    #[getter]
    fn orbit(&self) -> PyReducedOrbit {
        PyReducedOrbit {
            inner: self.inner.orbit,
            scale: self.scale,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "PiecewiseSegment(rms_m={:.3}, n_samples={})",
            self.inner.orbit.stats.rms_m, self.inner.orbit.stats.n_samples
        )
    }
}

/// A long span represented by contiguous independently-fitted reduced-orbit
/// segments. Evaluation selects the segment covering the query epoch.
#[pyclass(module = "sidereon._sidereon", name = "PiecewiseOrbit")]
#[derive(Clone)]
pub struct PyPiecewiseOrbit {
    inner: PiecewiseOrbit,
    scale: TimeScale,
}

#[pymethods]
impl PyPiecewiseOrbit {
    /// The mean-element model fitted in every segment.
    #[getter]
    fn model(&self) -> PyReducedOrbitModel {
        self.inner.model.into()
    }

    /// Time scale the model was fitted in.
    #[getter]
    fn scale(&self) -> PyTimeScale {
        self.scale.into()
    }

    /// Advertised coverage start epoch.
    #[getter]
    fn t0(&self) -> PyCalendarEpoch {
        PyCalendarEpoch {
            inner: self.inner.t0,
        }
    }

    /// Advertised coverage end epoch (inclusive on the final segment).
    #[getter]
    fn t1(&self) -> PyCalendarEpoch {
        PyCalendarEpoch {
            inner: self.inner.t1,
        }
    }

    /// Rounded segment length used to tile the requested window, seconds.
    #[getter]
    fn segment_s(&self) -> i64 {
        self.inner.segment_s
    }

    /// Number of contiguous fitted segments.
    #[getter]
    fn n_segments(&self) -> usize {
        self.inner.segments.len()
    }

    /// The contiguous fitted segments in coverage order.
    #[getter]
    fn segments(&self) -> Vec<PyPiecewiseSegment> {
        self.inner
            .segments
            .iter()
            .map(|segment| PyPiecewiseSegment {
                inner: segment.clone(),
                scale: self.scale,
            })
            .collect()
    }

    /// The segment covering `epoch`.
    fn select_segment(&self, epoch: &PyCalendarEpoch) -> PyResult<PyPiecewiseSegment> {
        let segment = core_select_segment(&self.inner, epoch.inner).map_err(piecewise_err)?;
        Ok(PyPiecewiseSegment {
            inner: segment.clone(),
            scale: self.scale,
        })
    }

    /// Evaluate the piecewise model position at `epoch` in `frame`, meters.
    ///
    /// `epoch` is in the time scale of the orbit. An instant outside the UT1 table raises
    /// `SolveError`; `position_with_validity` takes another rule.
    fn position<'py>(
        &self,
        py: Python<'py>,
        epoch: &PyCalendarEpoch,
        frame: PyReducedOrbitFrame,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        strict(|validity| self.position_with_validity(py, epoch, frame, validity))
    }

    /// `position` with the rule for an instant outside the UT1 table. Returns the position and
    /// the reason, `"before_coverage"` or `"after_coverage"`, or `None`.
    #[pyo3(signature = (epoch, frame, *, validity=PyValidityMode::default()), text_signature = "($self, epoch, frame, *, validity=...)")]
    fn position_with_validity<'py>(
        &self,
        py: Python<'py>,
        epoch: &PyCalendarEpoch,
        frame: PyReducedOrbitFrame,
        validity: PyValidityMode,
    ) -> PyResult<WithReason<Bound<'py, PyArray1<f64>>>> {
        let found = core_piecewise_position(
            &self.inner,
            epoch.inner,
            self.scale,
            frame.into(),
            validity.into(),
        )
        .map_err(piecewise_err)?;
        Ok(with_reason(found, |r| PyArray1::from_slice(py, &r)))
    }

    /// Evaluate piecewise position and velocity at `epoch` in `frame`.
    ///
    /// Returns `(position_m, velocity_m_s)`, each a `(3,)` array.
    fn position_velocity<'py>(
        &self,
        py: Python<'py>,
        epoch: &PyCalendarEpoch,
        frame: PyReducedOrbitFrame,
    ) -> PyResult<PyVec3Pair<'py>> {
        strict(|validity| self.position_velocity_with_validity(py, epoch, frame, validity))
    }

    /// `position_velocity` with the rule for an instant outside the UT1 table. Returns the pair
    /// and the reason, or `None`.
    #[pyo3(signature = (epoch, frame, *, validity=PyValidityMode::default()), text_signature = "($self, epoch, frame, *, validity=...)")]
    fn position_velocity_with_validity<'py>(
        &self,
        py: Python<'py>,
        epoch: &PyCalendarEpoch,
        frame: PyReducedOrbitFrame,
        validity: PyValidityMode,
    ) -> PyResult<WithReason<PyVec3Pair<'py>>> {
        let found = core_piecewise_position_velocity(
            &self.inner,
            epoch.inner,
            self.scale,
            frame.into(),
            validity.into(),
        )
        .map_err(piecewise_err)?;
        Ok(with_reason(found, |(r, v)| {
            (PyArray1::from_slice(py, &r), PyArray1::from_slice(py, &v))
        }))
    }

    /// Evaluate the piecewise model against truth ECEF samples.
    ///
    /// `truth` is a list of `(CalendarEpoch, x_m, y_m, z_m)` with times in the time scale of
    /// the orbit; samples outside the model span are skipped. Returns a [`DriftReport`].
    fn drift(
        &self,
        truth: Vec<(Py<PyCalendarEpoch>, f64, f64, f64)>,
        threshold_m: f64,
        py: Python<'_>,
    ) -> PyResult<PyDriftReport> {
        strict(|validity| self.drift_with_validity(truth, threshold_m, validity, py))
    }

    /// `drift` with the rule for instants outside the UT1 table. Returns the report and the
    /// reason for the first such instant, or `None`.
    #[pyo3(signature = (truth, threshold_m, *, validity=PyValidityMode::default()), text_signature = "($self, truth, threshold_m, *, validity=...)")]
    fn drift_with_validity(
        &self,
        truth: Vec<(Py<PyCalendarEpoch>, f64, f64, f64)>,
        threshold_m: f64,
        validity: PyValidityMode,
        py: Python<'_>,
    ) -> PyResult<WithReason<PyDriftReport>> {
        let samples = decode_samples(py, &truth)?;
        let found = core_piecewise_drift(
            &self.inner,
            &samples,
            self.scale,
            threshold_m,
            validity.into(),
        )
        .map_err(piecewise_err)?;
        Ok(with_reason(found, py_drift_report))
    }

    fn __repr__(&self) -> String {
        format!(
            "PiecewiseOrbit(model={:?}, n_segments={}, segment_s={})",
            self.inner.model,
            self.inner.segments.len(),
            self.inner.segment_s
        )
    }
}

/// Fit a piecewise reduced-orbit model over `[t0, t1]` tiled into `segment_s`
/// segments.
///
/// `samples` is a list of `(CalendarEpoch, x_m, y_m, z_m)` in ITRF meters,
/// interpreted in `scale`. Each segment is fitted independently from the samples
/// that fall in it. Delegates to the core `fit_piecewise`.
#[pyfunction]
#[pyo3(signature = (samples, scale, model, t0, t1, segment_s))]
fn reduced_orbit_fit_piecewise(
    py: Python<'_>,
    samples: Vec<(Py<PyCalendarEpoch>, f64, f64, f64)>,
    scale: PyTimeScale,
    model: PyReducedOrbitModel,
    t0: &PyCalendarEpoch,
    t1: &PyCalendarEpoch,
    segment_s: i64,
) -> PyResult<PyPiecewiseOrbit> {
    strict(|validity| {
        reduced_orbit_fit_piecewise_with_validity(
            py, samples, scale, model, t0, t1, segment_s, validity,
        )
    })
}

/// [`reduced_orbit_fit_piecewise`] with the rule for instants outside the UT1 table. Returns the orbit and the
/// reason for the first such instant, `"before_coverage"` or `"after_coverage"`, or `None`.
#[pyfunction]
#[pyo3(signature = (samples, scale, model, t0, t1, segment_s, *, validity=PyValidityMode::default()), text_signature = "(samples, scale, model, t0, t1, segment_s, *, validity=...)")]
#[allow(clippy::too_many_arguments)]
fn reduced_orbit_fit_piecewise_with_validity(
    py: Python<'_>,
    samples: Vec<(Py<PyCalendarEpoch>, f64, f64, f64)>,
    scale: PyTimeScale,
    model: PyReducedOrbitModel,
    t0: &PyCalendarEpoch,
    t1: &PyCalendarEpoch,
    segment_s: i64,
    validity: PyValidityMode,
) -> PyResult<WithReason<PyPiecewiseOrbit>> {
    let ecef = decode_samples(py, &samples)?;
    let scale: TimeScale = scale.into();
    let found = core_fit_piecewise(
        &ecef,
        scale,
        model.into(),
        t0.inner,
        t1.inner,
        segment_s,
        validity.into(),
    )
    .map_err(piecewise_err)?;
    Ok(with_reason(found, |inner| PyPiecewiseOrbit {
        inner,
        scale,
    }))
}

/// Fit secular reduced-orbit elements to inertial GCRS positions `(elapsed_s, [x_m, y_m, z_m])`
/// with caller-supplied diagonal parameter scales using the core-provided `NetlibNumerics`
/// trust-region least-squares backend.
#[pyfunction]
#[pyo3(signature = (samples, initial, scale, parameter_scales, *, gtol=None, ftol=None, xtol=None, max_nfev=None))]
#[allow(clippy::too_many_arguments)]
fn fit_gcrs_trust_region(
    samples: Vec<(f64, [f64; 3])>,
    initial: &PyReducedOrbitElements,
    scale: PyTimeScale,
    parameter_scales: Vec<f64>,
    gtol: Option<f64>,
    ftol: Option<f64>,
    xtol: Option<f64>,
    max_nfev: Option<usize>,
) -> PyResult<PyReducedOrbit> {
    let mut options = SolveOptions::default();
    if let Some(value) = gtol {
        options.gtol = value;
    }
    if let Some(value) = ftol {
        options.ftol = value;
    }
    if let Some(value) = xtol {
        options.xtol = value;
    }
    if let Some(value) = max_nfev {
        options.max_nfev = value;
    }
    let scale: TimeScale = scale.into();
    let numerics = NetlibNumerics;
    let inner = core_fit_gcrs_trust_region(
        &samples,
        &initial.inner,
        scale,
        &parameter_scales,
        &options,
        &numerics,
    )
    .map_err(reduced_orbit_err)?;
    Ok(PyReducedOrbit { inner, scale })
}

/// Evaluate GCRS position in metres and velocity in metres per second at an elapsed SI offset
/// relative to `elements.epoch`.
#[pyfunction]
#[pyo3(signature = (elements, elapsed_seconds, scale))]
fn position_velocity_gcrs_at_offset<'py>(
    py: Python<'py>,
    elements: &PyReducedOrbitElements,
    elapsed_seconds: f64,
    scale: PyTimeScale,
) -> PyResult<PyVec3Pair<'py>> {
    let (r, v) =
        core_position_velocity_gcrs_at_offset(&elements.inner, elapsed_seconds, scale.into())
            .map_err(reduced_orbit_err)?;
    Ok((PyArray1::from_slice(py, &r), PyArray1::from_slice(py, &v)))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyReducedOrbitModel>()?;
    m.add_class::<PyReducedOrbitFrame>()?;
    m.add_class::<PyCalendarEpoch>()?;
    m.add_class::<PyReducedOrbitElements>()?;
    m.add_class::<PyReducedOrbit>()?;
    m.add_class::<PyDriftReport>()?;
    m.add_class::<PyReducedOrbitSourceFit>()?;
    m.add_class::<PyReducedOrbitSourceDrift>()?;
    m.add_class::<PyPiecewiseSegment>()?;
    m.add_class::<PyPiecewiseOrbit>()?;
    m.add_function(wrap_pyfunction!(reduced_orbit_fit, m)?)?;
    m.add_function(wrap_pyfunction!(reduced_orbit_fit_with_validity, m)?)?;
    m.add_function(wrap_pyfunction!(fit_gcrs_trust_region, m)?)?;
    m.add_function(wrap_pyfunction!(position_velocity_gcrs_at_offset, m)?)?;
    m.add_class::<PyPiecewiseOrbitSourceFit>()?;
    m.add_class::<PyReducedOrbitSourceStep>()?;
    m.add_function(wrap_pyfunction!(reduced_orbit_fit_source, m)?)?;
    m.add_function(wrap_pyfunction!(reduced_orbit_fit_source_with_validity, m)?)?;
    m.add_function(wrap_pyfunction!(reduced_orbit_drift_source, m)?)?;
    m.add_function(wrap_pyfunction!(
        reduced_orbit_drift_source_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(reduced_orbit_fit_piecewise_source, m)?)?;
    m.add_function(wrap_pyfunction!(
        reduced_orbit_fit_piecewise_source_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(reduced_orbit_drift_piecewise_source, m)?)?;
    m.add_function(wrap_pyfunction!(
        reduced_orbit_drift_piecewise_source_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(reduced_orbit_sample_source, m)?)?;
    m.add_function(wrap_pyfunction!(reduced_orbit_fit_sp3_source, m)?)?;
    m.add_function(wrap_pyfunction!(reduced_orbit_drift_sp3_source, m)?)?;
    m.add_function(wrap_pyfunction!(reduced_orbit_fit_piecewise, m)?)?;
    m.add_function(wrap_pyfunction!(
        reduced_orbit_fit_piecewise_with_validity,
        m
    )?)?;
    Ok(())
}
