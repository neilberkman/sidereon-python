//! WGS84 geodesic direct and inverse binding.
//!
//! Thin marshaling over `sidereon_core::geodesic`: inputs and outputs are
//! degree angles plus metre distances, and the Karney solver stays wholly in
//! the core.

use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::geodesic::{
    geodesic_direct as core_geodesic_direct, geodesic_inverse as core_geodesic_inverse,
};

use crate::GeodesicError;

fn to_geodesic_err<E: std::fmt::Display>(err: E) -> PyErr {
    GeodesicError::new_err(err.to_string())
}

/// Solve the WGS84 inverse geodesic problem.
///
/// Inputs are point 1 latitude and longitude followed by point 2 latitude and
/// longitude, all degrees. Returns `(distance_m, azimuth1_deg, azimuth2_deg)`.
/// Raises `GeodesicError` when an input is non-finite or a latitude is outside
/// `[-90, 90]` degrees.
#[pyfunction]
fn geodesic_inverse(
    lat1_deg: f64,
    lon1_deg: f64,
    lat2_deg: f64,
    lon2_deg: f64,
) -> PyResult<(f64, f64, f64)> {
    core_geodesic_inverse(lat1_deg, lon1_deg, lat2_deg, lon2_deg).map_err(to_geodesic_err)
}

/// Solve the WGS84 direct geodesic problem.
///
/// Inputs are point 1 latitude, longitude, forward azimuth, and geodesic
/// distance. Angles are degrees and distance is metres. Returns
/// `(lat2_deg, lon2_deg, azimuth2_deg)`. Raises `GeodesicError` when an input is
/// non-finite or latitude is outside `[-90, 90]` degrees.
#[pyfunction]
fn geodesic_direct(
    lat1_deg: f64,
    lon1_deg: f64,
    azi1_deg: f64,
    s12_m: f64,
) -> PyResult<(f64, f64, f64)> {
    core_geodesic_direct(lat1_deg, lon1_deg, azi1_deg, s12_m).map_err(to_geodesic_err)
}

/// Direct geodesic with auxiliary arc, reduced length and both geodesic scales.
#[pyclass(
    module = "sidereon._sidereon",
    name = "GeodesicDirectResult",
    frozen,
    get_all
)]
struct PyGeodesicDirectResult {
    lat2_deg: f64,
    lon2_deg: f64,
    azi2_deg: f64,
    s12_m: f64,
    a12_deg: f64,
    m12_m: f64,
    scale12: f64,
    scale21: f64,
}

/// Solve the WGS84 direct problem with angles in degrees and lengths in metres.
#[pyfunction]
fn geodesic_direct_detailed(
    lat1_deg: f64,
    lon1_deg: f64,
    azi1_deg: f64,
    s12_m: f64,
) -> PyResult<PyGeodesicDirectResult> {
    let result =
        sidereon_core::geodesic::geodesic_direct_detailed(lat1_deg, lon1_deg, azi1_deg, s12_m)
            .map_err(to_geodesic_err)?;
    Ok(PyGeodesicDirectResult {
        lat2_deg: result.lat2_deg,
        lon2_deg: result.lon2_deg,
        azi2_deg: result.azi2_deg,
        s12_m: result.s12_m,
        a12_deg: result.a12_deg,
        m12_m: result.m12_m,
        scale12: result.scale12,
        scale21: result.scale21,
    })
}

/// Inverse geodesic with auxiliary arc, reduced length and both geodesic scales.
#[pyclass(
    module = "sidereon._sidereon",
    name = "GeodesicInverseResult",
    frozen,
    get_all
)]
struct PyGeodesicInverseResult {
    s12_m: f64,
    azi1_deg: f64,
    azi2_deg: f64,
    a12_deg: f64,
    m12_m: f64,
    scale12: f64,
    scale21: f64,
}

/// Solve the WGS84 inverse problem with angles in degrees and lengths in metres.
#[pyfunction]
fn geodesic_inverse_detailed(
    lat1_deg: f64,
    lon1_deg: f64,
    lat2_deg: f64,
    lon2_deg: f64,
) -> PyResult<PyGeodesicInverseResult> {
    let result =
        sidereon_core::geodesic::geodesic_inverse_detailed(lat1_deg, lon1_deg, lat2_deg, lon2_deg)
            .map_err(to_geodesic_err)?;
    Ok(PyGeodesicInverseResult {
        s12_m: result.s12_m,
        azi1_deg: result.azi1_deg,
        azi2_deg: result.azi2_deg,
        a12_deg: result.a12_deg,
        m12_m: result.m12_m,
        scale12: result.scale12,
        scale21: result.scale21,
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(geodesic_inverse, m)?)?;
    m.add_function(wrap_pyfunction!(geodesic_direct, m)?)?;
    m.add_class::<PyGeodesicDirectResult>()?;
    m.add_function(wrap_pyfunction!(geodesic_direct_detailed, m)?)?;
    m.add_class::<PyGeodesicInverseResult>()?;
    m.add_function(wrap_pyfunction!(geodesic_inverse_detailed, m)?)?;
    Ok(())
}
