//! Leap-second accessor binding.
//!
//! Thin INTERFACE over `sidereon_core`'s time-scale offset accessors
//! ([`gps_utc_offset_s`](sidereon_core::astro::time::scales::gps_utc_offset_s) and
//! [`tai_utc_offset_s`](sidereon_core::astro::time::scales::tai_utc_offset_s)).
//! Each takes a UTC Julian date and returns the offset in seconds; no leap-second
//! table lives here.

use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::astro::time::scales::{
    gps_utc_offset_s as core_gps_utc_offset_s, tai_utc_offset_s as core_tai_utc_offset_s,
};

/// GPS - UTC (the GNSS leap-second offset since the GPS epoch) at a UTC Julian
/// date, seconds. This is the IS-GPS-200 quantity (18 s from 2017-01-01 onward).
#[pyfunction]
#[pyo3(signature = (jd_utc))]
fn gps_utc_offset_s(jd_utc: f64) -> f64 {
    core_gps_utc_offset_s(jd_utc)
}

/// TAI - UTC (the IERS / Bulletin C leap-second offset) at a UTC Julian date,
/// seconds. This is `gps_utc_offset_s + 19` (37 s from 2017-01-01 onward); use
/// [`gps_utc_offset_s`] for the leap seconds a GPS receiver applies.
#[pyfunction]
#[pyo3(signature = (jd_utc))]
fn tai_utc_offset_s(jd_utc: f64) -> f64 {
    core_tai_utc_offset_s(jd_utc)
}

pyo3::create_exception!(
    _sidereon,
    CoverageError,
    pyo3::exceptions::PyValueError,
    "A Julian date is invalid or outside the supported interval."
);

fn coverage_error(error: sidereon_core::astro::time::CoverageError) -> PyErr {
    use sidereon_core::astro::time::CoverageError as E;
    let exc = CoverageError::new_err(error.to_string());
    match error {
        E::InvalidInput { field, kind } => crate::binding_error(exc, "invalid_input", |detail| {
            detail.set_item("field", field)?;
            detail.set_item("reason", crate::marshal::debug_variant_snake(&kind))
        }),
        E::OutsideCoverage(reason) => crate::binding_error(exc, "outside_coverage", |detail| {
            detail.set_item("reason", crate::degrade_reason_label(reason))
        }),
    }
}

/// TAI minus UTC in seconds for a UTC Julian date from 1960 onwards.
#[pyfunction]
fn try_find_leap_seconds(jd_utc: f64) -> PyResult<f64> {
    sidereon_core::astro::time::try_find_leap_seconds(jd_utc).map_err(coverage_error)
}

/// Convert a two-part UTC quasi-Julian date to TAI, preserving part order.
#[pyfunction]
fn utc_to_tai_jd(utc: [f64; 2]) -> PyResult<(f64, f64)> {
    sidereon_core::astro::time::utc_to_tai_jd(utc)
        .map(Into::into)
        .map_err(coverage_error)
}

/// Convert a two-part TAI Julian date to UTC, preserving part order.
#[pyfunction]
fn tai_to_utc_jd(tai: [f64; 2]) -> PyResult<(f64, f64)> {
    sidereon_core::astro::time::tai_to_utc_jd(tai)
        .map(Into::into)
        .map_err(coverage_error)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gps_utc_offset_s, m)?)?;
    m.add_function(wrap_pyfunction!(tai_utc_offset_s, m)?)?;
    m.add("CoverageError", m.py().get_type::<CoverageError>())?;
    m.add_function(wrap_pyfunction!(try_find_leap_seconds, m)?)?;
    m.add_function(wrap_pyfunction!(utc_to_tai_jd, m)?)?;
    m.add_function(wrap_pyfunction!(tai_to_utc_jd, m)?)?;
    Ok(())
}
