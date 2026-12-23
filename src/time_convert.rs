//! Python-facing side of the core's time conversions: typed refusals and the
//! numbers that getters report for an epoch.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sidereon_core::astro::time::{
    instant_from_julian_date_split, instant_to_calendar, instant_to_gps_week_tow,
    instant_to_j2000_seconds, instant_to_julian_date_split, instant_to_rounded_whole_j2000_seconds,
    normalize_julian_date_split, utc_unix_microseconds_to_instant, Instant, InstantRepr,
    LeapSecondHandling, TimeConversionError, TimeRounding, TimeScale,
};

use crate::frames::PyJulianDate;
use crate::gil::PyErrExt;

/// Raise a refused conversion as `ValueError` with a `detail` mapping.
pub(crate) fn py_error(error: TimeConversionError) -> PyErr {
    py_error_with_message(error, error.to_string())
}

pub(crate) fn py_error_with_message(error: TimeConversionError, message: String) -> PyErr {
    let (kind, reason) = match error {
        TimeConversionError::NotFinite { .. } => ("not_finite", None),
        TimeConversionError::OutOfRange { reason, .. } => ("out_of_range", Some(reason)),
        TimeConversionError::InvalidLeapSecond { reason, .. } => {
            ("invalid_leap_second", Some(reason))
        }
        TimeConversionError::BeforeLeapSecondTable { earliest, .. } => {
            ("before_leap_second_table", Some(earliest))
        }
        TimeConversionError::UnsupportedScale { reason, .. } => ("unsupported_scale", Some(reason)),
        TimeConversionError::NotWholeUnit { reason, .. } => ("not_whole_unit", Some(reason)),
        _ => ("unknown", None),
    };
    Python::with_gil(|py| {
        let value_error = PyValueError::new_err(message);
        let result = (|| -> PyResult<()> {
            let detail = PyDict::new(py);
            detail.set_item("family", "TimeConversionError")?;
            detail.set_item("kind", kind)?;
            detail.set_item("message", error.to_string())?;
            detail.set_item("field", error.field())?;
            detail.set_item("reason", reason)?;
            value_error.exception(py).setattr("detail", detail)
        })();
        match result {
            Ok(()) => value_error,
            Err(error) => error,
        }
    })
}

/// Seconds since J2000 of an epoch in its own scale.
///
/// A `:60` label has no continuous count of its own. It gives the count of the
/// second that follows it, plus its fraction, so `23:59:60.25` and
/// `00:00:00.25` give the same number. `None` for an epoch that is not finite.
pub(crate) fn epoch_j2000_seconds(epoch: Instant) -> Option<f64> {
    match instant_to_j2000_seconds(epoch) {
        Ok(seconds) => Some(seconds),
        Err(TimeConversionError::InvalidLeapSecond { .. }) => {
            let following = instant_to_rounded_whole_j2000_seconds(
                epoch,
                TimeRounding::Floor,
                LeapSecondHandling::FollowingSecond,
            )
            .ok()?;
            let second = instant_to_calendar(epoch).ok()?.second;
            Some(following as f64 + (second - 60.0))
        }
        Err(_) => None,
    }
}

/// Seconds since J2000 of an epoch held as a two-part Julian date. `None` for
/// integer nanoseconds, which one double cannot tell apart.
pub(crate) fn split_epoch_j2000_seconds(epoch: Instant) -> Option<f64> {
    match epoch.repr {
        InstantRepr::JulianDate(_) => epoch_j2000_seconds(epoch),
        InstantRepr::Nanos(_) => None,
    }
}

/// A two-part Julian date with its fraction carried into `[0, 1)`.
pub(crate) fn normalized_julian_date(whole: f64, fraction: f64) -> PyResult<PyJulianDate> {
    normalize_julian_date_split(whole, fraction)
        .map(PyJulianDate::from)
        .map_err(py_error)
}

/// The whole second since J2000 that holds a persisted SP3 epoch. A `:60` label
/// counts as the second that follows it.
#[pyfunction]
fn _sp3_epoch_second(jd_whole: f64, jd_fraction: f64) -> PyResult<i64> {
    instant_from_julian_date_split(TimeScale::Utc, jd_whole, jd_fraction)
        .and_then(|epoch| {
            instant_to_rounded_whole_j2000_seconds(
                epoch,
                TimeRounding::Floor,
                LeapSecondHandling::FollowingSecond,
            )
        })
        .map_err(py_error)
}

/// The Julian date at civil midnight and the day fraction of an epoch stored as
/// integer nanoseconds since J2000. The split has no scale.
#[pyfunction]
fn _julian_date_split_from_nanos(nanos_since_j2000: i128) -> PyResult<(f64, f64)> {
    instant_to_julian_date_split(Instant::from_nanos(TimeScale::Tai, nanos_since_j2000))
        .map(|split| (split.jd_whole, split.fraction))
        .map_err(py_error)
}

/// GPS week and seconds of week of a UTC Unix microsecond.
#[pyfunction]
fn _gps_week_tow_from_unix_microseconds(unix_us: i64) -> PyResult<(u32, f64)> {
    utc_unix_microseconds_to_instant(TimeScale::Gpst, unix_us)
        .and_then(instant_to_gps_week_tow)
        .map_err(py_error)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_sp3_epoch_second, m)?)?;
    m.add_function(wrap_pyfunction!(_julian_date_split_from_nanos, m)?)?;
    m.add_function(wrap_pyfunction!(_gps_week_tow_from_unix_microseconds, m)?)?;
    Ok(())
}
