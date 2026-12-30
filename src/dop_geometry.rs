//! The covariance and the error ellipse that a satellite geometry gives, without a solve.

use numpy::{
    PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods, ToPyArray,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::dop::{self, DesignGeometryCofactor, GeometryCofactor, LineOfSight};

use crate::array_read::ReadArray;
use crate::covariance::PyErrorEllipse;
use crate::error_metrics::PyPositionCovariance;
use crate::events::{
    dop_error, extract_enu_convention, weights_or_unit, PyEnuConvention, PyWgs84Geodetic,
};
use crate::marshal::{
    mat3_to_array, matrix3_from_array, rows3_from_array, EmptyPolicy, FinitePolicy,
};
use crate::np_array;

/// The cofactor matrix `(H^T W H)^-1` of a geometry with one receiver clock.
#[pyclass(module = "sidereon._sidereon", name = "GeometryCofactor", frozen)]
pub struct PyGeometryCofactor(GeometryCofactor);

#[pymethods]
impl PyGeometryCofactor {
    /// The cofactors of x, y, z in the earth-fixed frame and the clock, `(4, 4)`.
    #[getter]
    fn state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        numpy::ndarray::arr2(&self.0.state).to_pyarray(py)
    }

    /// The cofactors of the position in the earth-fixed frame, `(3, 3)`.
    #[getter]
    fn position_ecef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.0.position_ecef)
    }

    /// The cofactors of the position in east, north and up, `(3, 3)`.
    #[getter]
    fn position_enu<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.0.position_enu)
    }
}

/// The cofactor matrix `(H^T W H)^-1` of stated design rows.
#[pyclass(module = "sidereon._sidereon", name = "DesignGeometryCofactor", frozen)]
pub struct PyDesignGeometryCofactor(DesignGeometryCofactor);

#[pymethods]
impl PyDesignGeometryCofactor {
    /// The cofactors of the columns of the rows, `(p, p)`.
    #[getter]
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(PyArray2::from_vec2(py, &self.0.state)?)
    }

    /// The cofactors of the position, `(3, 3)`, zero for an axis without a column.
    #[getter]
    fn position<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.0.position)
    }

    /// `position` in the axes of the rotation, `(3, 3)`.
    #[getter]
    fn position_rotated<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.0.position_rotated)
    }
}

/// The unit vector in the earth-fixed frame toward an azimuth and elevation, `(3,)`.
///
/// `azimuth_deg` is clockwise from north and `elevation_deg` above the horizon of `receiver`.
#[pyfunction]
fn line_of_sight_from_az_el_deg<'py>(
    py: Python<'py>,
    azimuth_deg: f64,
    elevation_deg: f64,
    receiver: &PyWgs84Geodetic,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let los = dop::line_of_sight_from_az_el_deg(azimuth_deg, elevation_deg, receiver.try_into()?)
        .map_err(dop_error)?;
    Ok(np_array(py, &[los.e_x, los.e_y, los.e_z]))
}

/// The rotation from the earth-fixed frame to east, north and up at a geodetic latitude and
/// longitude, `(3, 3)`. Its rows are the unit vectors east, north and up.
#[pyfunction]
fn ecef_to_enu_rotation(
    py: Python<'_>,
    lat_rad: f64,
    lon_rad: f64,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    for (name, value) in [("lat_rad", lat_rad), ("lon_rad", lon_rad)] {
        if !value.is_finite() {
            return Err(PyValueError::new_err(format!("{name} must be finite")));
        }
    }
    Ok(mat3_to_array(
        py,
        &dop::ecef_to_enu_rotation(lat_rad, lon_rad),
    ))
}

/// The directions and weights of a geometry, with weights of one when none are stated.
fn geometry(
    line_of_sight: &PyReadonlyArray2<'_, f64>,
    weights: Option<&PyReadonlyArray1<'_, f64>>,
) -> PyResult<(Vec<LineOfSight>, Vec<f64>)> {
    let rows = rows3_from_array(
        "line_of_sight",
        line_of_sight,
        EmptyPolicy::Reject,
        FinitePolicy::RequireFinite,
    )?;
    let weights = weights_or_unit(weights, rows.len())?;
    let rows = rows
        .into_iter()
        .map(|[e_x, e_y, e_z]| LineOfSight::new(e_x, e_y, e_z))
        .collect();
    Ok((rows, weights))
}

/// The cofactor matrix that `gnss_dop` takes its values from.
///
/// `line_of_sight` are unit vectors from the receiver to the satellites in the earth-fixed
/// frame, `(n, 3)` with at least four rows. `weights` are positive, `(n,)`, and one when left
/// out. `convention` is that of `position_enu`. Raises `SolveError` for a geometry that leaves
/// a state undetermined.
#[pyfunction]
#[pyo3(signature = (line_of_sight, receiver, weights=None, *, convention=PyEnuConvention::GEODETIC_NORMAL), text_signature = "(line_of_sight, receiver, weights=None, *, convention=...)")]
fn geometry_cofactor(
    line_of_sight: PyReadonlyArray2<'_, f64>,
    receiver: &PyWgs84Geodetic,
    weights: Option<PyReadonlyArray1<'_, f64>>,
    #[pyo3(from_py_with = extract_enu_convention)] convention: PyEnuConvention,
) -> PyResult<PyGeometryCofactor> {
    let (los, weights) = geometry(&line_of_sight, weights.as_ref())?;
    dop::geometry_cofactor_with_convention(&los, &weights, receiver.try_into()?, convention.into())
        .map(PyGeometryCofactor)
        .map_err(dop_error)
}

/// The cofactor matrix of stated design rows.
///
/// `rows` is `(n, p + 1)` with one to three position columns before the clock column, and
/// `position_rotation` the `(3, 3)` rotation of `position_rotated`: the identity for a local
/// frame, or `ecef_to_enu_rotation` for earth-fixed rows. `weights` are positive, `(n,)`, and
/// one when left out. Raises `SolveError` for rows that leave a column undetermined.
#[pyfunction]
#[pyo3(signature = (rows, position_rotation, weights=None))]
fn geometry_cofactor_from_design_rows(
    rows: PyReadonlyArray2<'_, f64>,
    position_rotation: PyReadonlyArray2<'_, f64>,
    weights: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyDesignGeometryCofactor> {
    if !(2..=4).contains(&rows.shape()[1]) {
        return Err(PyValueError::new_err(
            "rows must have one to three position columns and a clock column",
        ));
    }
    if rows.shape()[0] < rows.shape()[1] {
        return Err(PyValueError::new_err(format!(
            "at least {} rows are required",
            rows.shape()[1]
        )));
    }
    let view = rows.read_array();
    let rows: Vec<Vec<f64>> = view.rows().into_iter().map(|row| row.to_vec()).collect();
    let weights = weights_or_unit(weights.as_ref(), rows.len())?;
    let rotation = matrix3_from_array(
        &position_rotation,
        "position_rotation",
        FinitePolicy::RequireFinite,
    )?;
    dop::geometry_cofactor_from_design_rows(&rows, &weights, view.ncols() - 1, rotation)
        .map(PyDesignGeometryCofactor)
        .map_err(dop_error)
}

/// The position covariance that a geometry gives without a solve, in square metres.
///
/// `range_variance_scale_m2` is the variance of the ranges for a weight of one, in square
/// metres: `sigma ** 2` without `weights`, and 1.0 for `weights` that are inverse variances.
/// The other arguments and the errors are those of `geometry_cofactor`.
#[pyfunction]
#[pyo3(signature = (line_of_sight, receiver, range_variance_scale_m2, weights=None))]
fn position_covariance_from_geometry(
    line_of_sight: PyReadonlyArray2<'_, f64>,
    receiver: &PyWgs84Geodetic,
    range_variance_scale_m2: f64,
    weights: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyPositionCovariance> {
    let (los, weights) = geometry(&line_of_sight, weights.as_ref())?;
    dop::position_covariance_from_geometry_m2(
        &los,
        &weights,
        receiver.try_into()?,
        range_variance_scale_m2,
    )
    .map(Into::into)
    .map_err(dop_error)
}

/// The horizontal error ellipse that a geometry gives without a solve.
///
/// `confidence` is the probability of the ellipse, in `[0, 1)`. The other arguments are those
/// of `position_covariance_from_geometry`. The orientation is from east toward north.
#[pyfunction]
#[pyo3(signature = (line_of_sight, receiver, range_variance_scale_m2, confidence, weights=None))]
fn error_ellipse_from_geometry(
    line_of_sight: PyReadonlyArray2<'_, f64>,
    receiver: &PyWgs84Geodetic,
    range_variance_scale_m2: f64,
    confidence: f64,
    weights: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<PyErrorEllipse> {
    let (los, weights) = geometry(&line_of_sight, weights.as_ref())?;
    dop::error_ellipse_from_geometry(
        &los,
        &weights,
        receiver.try_into()?,
        range_variance_scale_m2,
        confidence,
    )
    .map(Into::into)
    .map_err(dop_error)
}

/// The horizontal error ellipse of a covariance in east, north and up, `(3, 3)` in square
/// metres.
///
/// `confidence` is the probability of the ellipse, in `[0, 1)`; `error_ellipse_from_enu_m2`
/// gives the ellipse of one sigma. The orientation is from east toward north.
#[pyfunction]
fn horizontal_error_ellipse(
    covariance_enu_m2: PyReadonlyArray2<'_, f64>,
    confidence: f64,
) -> PyResult<PyErrorEllipse> {
    let covariance = matrix3_from_array(
        &covariance_enu_m2,
        "covariance_enu_m2",
        FinitePolicy::RequireFinite,
    )?;
    dop::horizontal_error_ellipse(covariance, confidence)
        .map(Into::into)
        .map_err(dop_error)
}

/// A position covariance in the earth-fixed frame, `(3, 3)`, in east, north and up at
/// `receiver`.
#[pyfunction]
fn rotate_covariance_ecef_to_enu<'py>(
    py: Python<'py>,
    covariance_ecef_m2: PyReadonlyArray2<'py, f64>,
    receiver: &PyWgs84Geodetic,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let covariance = matrix3_from_array(
        &covariance_ecef_m2,
        "covariance_ecef_m2",
        FinitePolicy::RequireFinite,
    )?;
    let rotated = dop::rotate_covariance_ecef_to_enu_m2(covariance, receiver.try_into()?)
        .map_err(dop_error)?;
    Ok(mat3_to_array(py, &rotated))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGeometryCofactor>()?;
    m.add_class::<PyDesignGeometryCofactor>()?;
    m.add_function(wrap_pyfunction!(line_of_sight_from_az_el_deg, m)?)?;
    m.add_function(wrap_pyfunction!(ecef_to_enu_rotation, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_cofactor, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_cofactor_from_design_rows, m)?)?;
    m.add_function(wrap_pyfunction!(position_covariance_from_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(error_ellipse_from_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_error_ellipse, m)?)?;
    m.add_function(wrap_pyfunction!(rotate_covariance_ecef_to_enu, m)?)?;
    Ok(())
}
