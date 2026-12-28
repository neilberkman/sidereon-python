//! Zeros, crossings, extrema and state changes of a function of the caller.

use std::cell::RefCell;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::astro::events::root::{
    bisect_crossing_by_iterations as core_bisect_by_iterations,
    sign_change_bracketed as core_sign_change_bracketed, try_bisect_crossing_until,
};
use sidereon_core::astro::events::{
    CrossingDirection, CrossingEvent, EventFinder, EventFinderError, ExtremumEvent, ExtremumKind,
    StateChangeEvent,
};

/// A function of the caller. After its first exception it is not called again.
struct Function<'py> {
    function: &'py Bound<'py, PyAny>,
    failure: RefCell<Option<PyErr>>,
}

impl<'py> Function<'py> {
    fn new(function: &'py Bound<'py, PyAny>) -> PyResult<Self> {
        if !function.is_callable() {
            return Err(PyTypeError::new_err("function must be callable"));
        }
        Ok(Self {
            function,
            failure: RefCell::new(None),
        })
    }

    /// The value at a time, or `failed` from the first exception on.
    fn at<T: FromPyObject<'py>>(&self, time: f64, failed: T) -> T {
        if self.failure.borrow().is_some() {
            return failed;
        }
        let given = self
            .function
            .call1((time,))
            .and_then(|value| value.extract());
        given.unwrap_or_else(|error| {
            self.failure.replace(Some(error));
            failed
        })
    }

    /// `result`, or the exception of the function.
    fn raised<T>(self, result: Result<T, impl std::fmt::Display>) -> PyResult<T> {
        match self.failure.into_inner() {
            Some(error) => Err(error),
            None => result.map_err(|error| PyValueError::new_err(error.to_string())),
        }
    }
}

fn middle(low: f64, high: f64) -> f64 {
    (low + high) * 0.5
}

fn check_bracket(function: &Function<'_>, low: f64, high: f64) -> PyResult<()> {
    for (name, value) in [("low", low), ("high", high)] {
        if !value.is_finite() {
            return Err(PyValueError::new_err(format!("{name} must be finite")));
        }
    }
    if high < low {
        return Err(PyValueError::new_err("high must not be before low"));
    }
    let ends = [low, high].map(|time| function.at(time, f64::NAN));
    if function.failure.borrow().is_some() {
        // The caller of this function raises it.
        return Ok(());
    }
    if !sign_change_bracketed(ends[0], ends[1])? {
        return Err(PyValueError::new_err(
            "the function has the same sign at low and high",
        ));
    }
    Ok(())
}

/// Whether zero lies between two values of a function. Zero itself counts as positive.
///
/// Raises `ValueError` for a value that is not finite.
#[pyfunction]
fn sign_change_bracketed(low_value: f64, high_value: f64) -> PyResult<bool> {
    core_sign_change_bracketed(low_value, high_value)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// The time between `low` and `high` at which `function(time)` changes its sign, by halving
/// the interval until it is no wider than `tolerance`.
///
/// The result is the middle of the last interval. A `tolerance` of 0 ends at neighbouring
/// numbers. The function returns a float. An exception that it raises is raised unchanged.
/// Raises `ValueError` where the function has the same sign at both ends, returns a number
/// that is not finite, or `high` is before `low`.
#[pyfunction]
fn bisect_crossing(
    function: &Bound<'_, PyAny>,
    low: f64,
    high: f64,
    tolerance: f64,
) -> PyResult<f64> {
    if !(tolerance.is_finite() && tolerance >= 0.0) {
        return Err(PyValueError::new_err(
            "tolerance must be finite and not negative",
        ));
    }
    let called = Function::new(function)?;
    check_bracket(&called, low, high)?;
    let found = try_bisect_crossing_until(
        low,
        high,
        |time| Ok::<_, std::convert::Infallible>(called.at(time, f64::NAN)),
        middle,
        |low, high| (high - low).abs() <= tolerance,
    );
    called.raised(found)
}

/// The same as `bisect_crossing` with a number of halvings in place of a tolerance.
#[pyfunction]
fn bisect_crossing_by_iterations(
    function: &Bound<'_, PyAny>,
    low: f64,
    high: f64,
    iterations: usize,
) -> PyResult<f64> {
    let called = Function::new(function)?;
    check_bracket(&called, low, high)?;
    let found = core_bisect_by_iterations(
        low,
        high,
        iterations,
        |time| called.at(time, f64::NAN),
        middle,
    );
    called.raised(found)
}

/// The direction in which a function passes a threshold.
#[pyclass(module = "sidereon._sidereon", name = "CrossingDirection", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(clippy::upper_case_acronyms)]
pub enum PyCrossingDirection {
    /// From below the threshold to it or above it.
    RISING,
    /// From the threshold or above it to below it.
    FALLING,
}

#[pymethods]
impl PyCrossingDirection {
    /// Stable lowercase name.
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::RISING => "rising",
            Self::FALLING => "falling",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// Whether an extremum is a maximum or a minimum.
#[pyclass(module = "sidereon._sidereon", name = "ExtremumKind", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(clippy::upper_case_acronyms)]
pub enum PyExtremumKind {
    /// A local maximum.
    MAXIMUM,
    /// A local minimum.
    MINIMUM,
}

#[pymethods]
impl PyExtremumKind {
    /// Stable lowercase name.
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::MAXIMUM => "maximum",
            Self::MINIMUM => "minimum",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// A time at which a function passes a threshold.
#[pyclass(module = "sidereon._sidereon", name = "CrossingEvent", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyCrossingEvent(CrossingEvent);

#[pymethods]
impl PyCrossingEvent {
    /// The refined time.
    #[getter]
    fn time_seconds(&self) -> f64 {
        self.0.time_seconds
    }

    /// The value of the function at that time.
    #[getter]
    fn value(&self) -> f64 {
        self.0.value
    }

    /// The threshold that was passed.
    #[getter]
    fn threshold(&self) -> f64 {
        self.0.threshold
    }

    /// The direction.
    #[getter]
    fn direction(&self) -> PyCrossingDirection {
        match self.0.direction {
            CrossingDirection::Rising => PyCrossingDirection::RISING,
            CrossingDirection::Falling => PyCrossingDirection::FALLING,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "CrossingEvent(time_seconds={}, value={}, direction={})",
            self.0.time_seconds,
            self.0.value,
            self.direction().label()
        )
    }
}

/// A local maximum or minimum of a function.
#[pyclass(module = "sidereon._sidereon", name = "ExtremumEvent", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyExtremumEvent(ExtremumEvent);

#[pymethods]
impl PyExtremumEvent {
    /// The refined time.
    #[getter]
    fn time_seconds(&self) -> f64 {
        self.0.time_seconds
    }

    /// The value of the function at that time.
    #[getter]
    fn value(&self) -> f64 {
        self.0.value
    }

    /// Whether it is a maximum or a minimum.
    #[getter]
    fn kind(&self) -> PyExtremumKind {
        match self.0.kind {
            ExtremumKind::Maximum => PyExtremumKind::MAXIMUM,
            ExtremumKind::Minimum => PyExtremumKind::MINIMUM,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "ExtremumEvent(time_seconds={}, value={}, kind={})",
            self.0.time_seconds,
            self.0.value,
            self.kind().label()
        )
    }
}

/// A time at which a yes-or-no function changes.
#[pyclass(module = "sidereon._sidereon", name = "StateChangeEvent", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyStateChangeEvent(StateChangeEvent);

#[pymethods]
impl PyStateChangeEvent {
    /// The refined time.
    #[getter]
    fn time_seconds(&self) -> f64 {
        self.0.time_seconds
    }

    /// The state before that time.
    #[getter]
    fn previous_state(&self) -> bool {
        self.0.previous_state
    }

    /// The state after that time.
    #[getter]
    fn next_state(&self) -> bool {
        self.0.next_state
    }

    fn __repr__(&self) -> String {
        format!(
            "StateChangeEvent(time_seconds={}, previous_state={}, next_state={})",
            self.0.time_seconds,
            if self.0.previous_state {
                "True"
            } else {
                "False"
            },
            if self.0.next_state { "True" } else { "False" }
        )
    }
}

fn finder_error(error: EventFinderError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// A search for the events of a function of the caller in a window of time.
///
/// The function is called with a time in seconds, at every `step_seconds` of the window and
/// then between two steps until the time of an event is known to `time_tolerance_seconds`.
/// Two events within one step can stay unseen. An exception of the function is raised
/// unchanged. Raises `ValueError` for a window that ends before it starts, for a step or a
/// tolerance that is not positive, and for a value of the function that is not finite.
#[pyclass(module = "sidereon._sidereon", name = "EventFinder", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyEventFinder(EventFinder);

#[pymethods]
impl PyEventFinder {
    #[new]
    fn new(
        start_seconds: f64,
        end_seconds: f64,
        step_seconds: f64,
        time_tolerance_seconds: f64,
    ) -> PyResult<Self> {
        EventFinder::new(
            start_seconds,
            end_seconds,
            step_seconds,
            time_tolerance_seconds,
        )
        .map(Self)
        .map_err(finder_error)
    }

    /// Start of the window.
    #[getter]
    fn start_seconds(&self) -> f64 {
        self.0.start_seconds()
    }

    /// End of the window.
    #[getter]
    fn end_seconds(&self) -> f64 {
        self.0.end_seconds()
    }

    /// Step of the search.
    #[getter]
    fn step_seconds(&self) -> f64 {
        self.0.step_seconds()
    }

    /// Tolerance of the times of the events.
    #[getter]
    fn time_tolerance_seconds(&self) -> f64 {
        self.0.time_tolerance_seconds()
    }

    /// The times at which `function(time_seconds)`, a float, passes `threshold`.
    fn find_crossings(
        &self,
        function: &Bound<'_, PyAny>,
        threshold: f64,
    ) -> PyResult<Vec<PyCrossingEvent>> {
        let called = Function::new(function)?;
        let found = self
            .0
            .find_crossings(|time: f64| called.at(time, f64::NAN), threshold);
        Ok(called
            .raised(found)?
            .into_iter()
            .map(PyCrossingEvent)
            .collect())
    }

    /// The local maxima and minima of `function(time_seconds)`, a float.
    fn find_extrema(&self, function: &Bound<'_, PyAny>) -> PyResult<Vec<PyExtremumEvent>> {
        let called = Function::new(function)?;
        let found = self.0.find_extrema(|time: f64| called.at(time, f64::NAN));
        Ok(called
            .raised(found)?
            .into_iter()
            .map(PyExtremumEvent)
            .collect())
    }

    /// The times at which `function(time_seconds)`, a bool, changes.
    fn find_state_changes(&self, function: &Bound<'_, PyAny>) -> PyResult<Vec<PyStateChangeEvent>> {
        let called = Function::new(function)?;
        let found = self
            .0
            .find_state_changes(|time: f64| called.at(time, false));
        Ok(called
            .raised(found)?
            .into_iter()
            .map(PyStateChangeEvent)
            .collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "EventFinder(start_seconds={}, end_seconds={}, step_seconds={}, time_tolerance_seconds={})",
            self.0.start_seconds(),
            self.0.end_seconds(),
            self.0.step_seconds(),
            self.0.time_tolerance_seconds()
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCrossingDirection>()?;
    m.add_class::<PyExtremumKind>()?;
    m.add_class::<PyCrossingEvent>()?;
    m.add_class::<PyExtremumEvent>()?;
    m.add_class::<PyStateChangeEvent>()?;
    m.add_class::<PyEventFinder>()?;
    m.add_function(wrap_pyfunction!(sign_change_bracketed, m)?)?;
    m.add_function(wrap_pyfunction!(bisect_crossing, m)?)?;
    m.add_function(wrap_pyfunction!(bisect_crossing_by_iterations, m)?)?;
    Ok(())
}
