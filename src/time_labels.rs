//! Calendar times in a time scale, the rules of whole counts, and the conversions between
//! dates, day numbers and seconds.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::astro::time::{
    self, eop::check_ut1_coverage as core_check_ut1_coverage, CalendarDateTime, LeapSecondHandling,
    TimeRounding, TimeTables,
};

use crate::eop::{PyResolvedTimeScales, PyTimeTables};
use crate::frames::{PyTimeScale, PyUt1Coverage};
use crate::rinex_clock::PyClockInstant;
use crate::time_convert::py_error;
use crate::{degrade_reason_label, PyValidityMode};

/// Which whole unit a rounded count is.
#[pyclass(module = "sidereon._sidereon", name = "TimeRounding", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(clippy::upper_case_acronyms)]
pub enum PyTimeRounding {
    /// The nearest whole unit, and the later one of two that are equally near.
    NEAREST,
    /// The last whole unit at or before the instant.
    FLOOR,
}

#[pymethods]
impl PyTimeRounding {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// What a rounded count is for an instant inside a leap second.
#[pyclass(module = "sidereon._sidereon", name = "LeapSecondHandling", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types, clippy::upper_case_acronyms)]
pub enum PyLeapSecondHandling {
    /// Raise `ValueError`.
    REFUSE,
    /// The count of the second that follows, as in unix time.
    FOLLOWING_SECOND,
}

#[pymethods]
impl PyLeapSecondHandling {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

crate::engine_default!(PyLeapSecondHandling: LeapSecondHandling = LeapSecondHandling::default(), [REFUSE, FOLLOWING_SECOND]);

impl From<PyLeapSecondHandling> for LeapSecondHandling {
    fn from(value: PyLeapSecondHandling) -> Self {
        match value {
            PyLeapSecondHandling::REFUSE => Self::Refuse,
            PyLeapSecondHandling::FOLLOWING_SECOND => Self::FollowingSecond,
        }
    }
}

/// The rule of a rounded count, or `None` for one that has to be whole.
pub(crate) fn rounding_rule(
    rounding: Option<PyTimeRounding>,
    leap_second: PyLeapSecondHandling,
) -> PyResult<Option<(TimeRounding, LeapSecondHandling)>> {
    match rounding {
        Some(rounding) => {
            let rounding = match rounding {
                PyTimeRounding::NEAREST => TimeRounding::Nearest,
                PyTimeRounding::FLOOR => TimeRounding::Floor,
            };
            Ok(Some((rounding, leap_second.into())))
        }
        None if leap_second == PyLeapSecondHandling::FOLLOWING_SECOND => Err(
            PyValueError::new_err("leap_second applies to a rounded count; state rounding with it"),
        ),
        None => Ok(None),
    }
}

/// Calendar fields read in a time scale.
///
/// The second can have a fraction. `23:59:60` is a time in UTC on a day that ends with a
/// leap second. Fields that name no time raise `ValueError`.
#[pyclass(module = "sidereon._sidereon", name = "CalendarDateTime", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyCalendarDateTime(pub(crate) CalendarDateTime);

#[pymethods]
impl PyCalendarDateTime {
    #[new]
    #[pyo3(signature = (scale, year, month, day, hour=0, minute=0, second=0.0))]
    fn new(
        scale: PyTimeScale,
        year: i32,
        month: u8,
        day: u8,
        hour: u8,
        minute: u8,
        second: f64,
    ) -> PyResult<Self> {
        CalendarDateTime::new(scale.into(), year, month, day, hour, minute, second)
            .map(Self)
            .map_err(py_error)
    }

    /// The time scale of the fields.
    #[getter]
    fn scale(&self) -> PyTimeScale {
        self.0.scale.into()
    }

    #[getter]
    fn year(&self) -> i32 {
        self.0.year
    }

    #[getter]
    fn month(&self) -> u8 {
        self.0.month
    }

    #[getter]
    fn day(&self) -> u8 {
        self.0.day
    }

    #[getter]
    fn hour(&self) -> u8 {
        self.0.hour
    }

    #[getter]
    fn minute(&self) -> u8 {
        self.0.minute
    }

    #[getter]
    fn second(&self) -> f64 {
        self.0.second
    }

    /// The instant of these fields.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn to_instant(&self) -> PyResult<PyClockInstant> {
        self.0
            .to_instant()
            .map(PyClockInstant::from_core)
            .map_err(py_error)
    }

    /// The TT, UT1 and TDB of these fields, by the `tables` of the caller if stated.
    /// `validity` is the rule for a time outside the UT1 table.
    #[pyo3(signature = (*, tables=None, validity=PyValidityMode::default()))]
    #[allow(clippy::wrong_self_convention)]
    fn to_time_scales(
        &self,
        tables: Option<&PyTimeTables>,
        validity: PyValidityMode,
    ) -> PyResult<PyResolvedTimeScales> {
        let tables = match tables {
            Some(tables) => tables.as_core(),
            None => TimeTables::embedded(),
        };
        let resolved = self
            .0
            .to_time_scales_validated_with_tables(validity.into(), tables)
            .map_err(crate::leap::coverage_error)?;
        Ok(PyResolvedTimeScales::from_core(
            resolved.value,
            resolved.degraded.map(degrade_reason_label),
        ))
    }

    fn __repr__(&self) -> String {
        let time = &self.0;
        format!(
            "CalendarDateTime(TimeScale.{}, {}, {}, {}, {}, {}, {:?})",
            time.scale.abbrev(),
            time.year,
            time.month,
            time.day,
            time.hour,
            time.minute,
            time.second
        )
    }
}

/// `(year, month, day, hour, minute, second)` of whole seconds since J2000, in the time
/// scale of the seconds.
#[pyfunction]
fn civil_from_j2000_seconds(seconds: i64) -> (i64, i64, i64, i64, i64, i64) {
    time::civil_from_j2000_seconds(seconds)
}

/// `(year, month, day)` of a Julian day number in the Gregorian calendar.
#[pyfunction]
fn civil_from_julian_day_number(julian_day_number: i64) -> (i64, i64, i64) {
    time::civil_from_julian_day_number(julian_day_number)
}

/// The Julian day number of a date in the Gregorian calendar, the Julian date at its noon.
/// A date that does not exist raises `ValueError`.
#[pyfunction]
fn julian_day_number(year: i32, month: u8, day: u8) -> PyResult<i64> {
    CalendarDateTime::new(time::TimeScale::Tai, year, month, day, 0, 0, 0.0).map_err(py_error)?;
    Ok(time::scales::julian_day_number(
        year,
        i32::from(month),
        i32::from(day),
    ))
}

/// Whether an epoch label and a count of seconds since J2000 state one instant.
///
/// `label_j2000_s` is the label counted in seconds since J2000 in its own time scale, as by
/// `j2000_seconds`. `t_j2000_s` counts in `time_scale`, or in one that is not known. The two
/// agree if they are equal within 1e-4 s or are the same instant with the label in GPS time,
/// UTC, BeiDou time or TAI. `False` for a value that is not finite.
#[pyfunction]
#[pyo3(signature = (label_j2000_s, t_j2000_s, time_scale=None))]
fn label_states_time(label_j2000_s: f64, t_j2000_s: f64, time_scale: Option<PyTimeScale>) -> bool {
    time::label_states_time(label_j2000_s, t_j2000_s, time_scale.map(Into::into))
}

fn finite(name: &str, value: f64) -> PyResult<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(PyValueError::new_err(format!("{name} must be finite")))
    }
}

/// The TCG Julian date of a TT Julian date.
#[pyfunction]
fn tt_to_tcg_jd(jd_tt: f64) -> PyResult<f64> {
    finite("jd_tt", jd_tt).map(time::tt_to_tcg_jd)
}

/// The TT Julian date of a TCG Julian date.
#[pyfunction]
fn tcg_to_tt_jd(jd_tcg: f64) -> PyResult<f64> {
    finite("jd_tcg", jd_tcg).map(time::tcg_to_tt_jd)
}

/// The TCB Julian date of a TDB Julian date.
#[pyfunction]
fn tdb_to_tcb_jd(jd_tdb: f64) -> PyResult<f64> {
    finite("jd_tdb", jd_tdb).map(time::tdb_to_tcb_jd)
}

/// The TDB Julian date of a TCB Julian date.
#[pyfunction]
fn tcb_to_tdb_jd(jd_tcb: f64) -> PyResult<f64> {
    finite("jd_tcb", jd_tcb).map(time::tcb_to_tdb_jd)
}

/// Check a TT Julian date against the UT1 table.
///
/// Returns `None` inside the table. Outside it, `ValidityMode.PERMISSIVE` returns
/// `"before_coverage"` or `"after_coverage"` and `ValidityMode.STRICT` raises
/// `CoverageError`. `coverage` is that of the built-in table unless stated, such as
/// `TimeTables.ut1_coverage()`.
#[pyfunction]
#[pyo3(signature = (jd_tt, *, validity=PyValidityMode::default(), coverage=None))]
fn check_ut1_coverage(
    jd_tt: f64,
    validity: PyValidityMode,
    coverage: Option<PyRef<'_, PyUt1Coverage>>,
) -> PyResult<Option<&'static str>> {
    let coverage = coverage.map_or_else(time::scales::ut1_coverage, |coverage| coverage.inner);
    core_check_ut1_coverage(&coverage, jd_tt, validity.into())
        .map(|reason| reason.map(degrade_reason_label))
        .map_err(crate::leap::coverage_error)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTimeRounding>()?;
    m.add_class::<PyLeapSecondHandling>()?;
    m.add_class::<PyCalendarDateTime>()?;
    m.add_function(wrap_pyfunction!(civil_from_j2000_seconds, m)?)?;
    m.add_function(wrap_pyfunction!(civil_from_julian_day_number, m)?)?;
    m.add_function(wrap_pyfunction!(julian_day_number, m)?)?;
    m.add_function(wrap_pyfunction!(label_states_time, m)?)?;
    m.add_function(wrap_pyfunction!(tt_to_tcg_jd, m)?)?;
    m.add_function(wrap_pyfunction!(tcg_to_tt_jd, m)?)?;
    m.add_function(wrap_pyfunction!(tdb_to_tcb_jd, m)?)?;
    m.add_function(wrap_pyfunction!(tcb_to_tdb_jd, m)?)?;
    m.add_function(wrap_pyfunction!(check_ut1_coverage, m)?)?;
    Ok(())
}
