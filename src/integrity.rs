//! Shared covariance-ellipse, gain-row, and normal-tail integrity primitives.
//!
//! Thin marshaling over [`sidereon::integrity`].

use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon::integrity::{
    erfc_inv as core_erfc_inv, error_ellipse_2x2_unit as core_error_ellipse_2x2_unit,
    metric_cross as core_metric_cross, metric_sigma as core_metric_sigma,
    normal_q as core_normal_q, normal_q_inv as core_normal_q_inv, ErrorEllipse2,
    IntegrityError as CoreIntegrityError,
};

use crate::array_read::ReadArray;
use crate::binding_error;

create_exception!(
    _sidereon,
    IntegrityError,
    PyValueError,
    "Raised when an integrity primitive rejects its covariance, probability, or design inputs."
);

fn integrity_error(error: CoreIntegrityError) -> PyErr {
    match error {
        CoreIntegrityError::NonFinite => binding_error(
            IntegrityError::new_err("integrity input is not finite"),
            "non_finite",
            |_| Ok(()),
        ),
        CoreIntegrityError::NotPositiveSemidefinite => binding_error(
            IntegrityError::new_err("covariance matrix is not positive semidefinite"),
            "not_positive_semidefinite",
            |_| Ok(()),
        ),
        CoreIntegrityError::InvalidProbability { reason } => binding_error(
            IntegrityError::new_err(format!("invalid probability: {reason}")),
            "invalid_probability",
            |detail| detail.set_item("reason", reason),
        ),
        CoreIntegrityError::InvalidInput { field, reason } => binding_error(
            IntegrityError::new_err(format!("invalid {field}: {reason}")),
            "invalid_input",
            |detail| {
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)
            },
        ),
        CoreIntegrityError::Singular => binding_error(
            IntegrityError::new_err("weighted design matrix is singular"),
            "singular",
            |_| Ok(()),
        ),
    }
}

/// A 2-D confidence ellipse from a symmetric 2x2 covariance block.
#[pyclass(module = "sidereon._sidereon", name = "ErrorEllipse2", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyErrorEllipse2 {
    inner: ErrorEllipse2,
}

impl From<ErrorEllipse2> for PyErrorEllipse2 {
    fn from(inner: ErrorEllipse2) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyErrorEllipse2 {
    /// Confidence probability associated with `chi_square_scale`.
    #[getter]
    fn confidence(&self) -> f64 {
        self.inner.confidence
    }

    /// Two-degree-of-freedom chi-square scale applied to the eigenvalues.
    #[getter]
    fn chi_square_scale(&self) -> f64 {
        self.inner.chi_square_scale
    }

    /// Semi-major axis length.
    #[getter]
    fn semi_major(&self) -> f64 {
        self.inner.semi_major
    }

    /// Semi-minor axis length.
    #[getter]
    fn semi_minor(&self) -> f64 {
        self.inner.semi_minor
    }

    /// Semi-major-axis orientation in radians, from axis 0 toward axis 1.
    #[getter]
    fn orientation_rad(&self) -> f64 {
        self.inner.orientation_rad
    }

    fn __repr__(&self) -> String {
        format!(
            "ErrorEllipse2(confidence={}, chi_square_scale={}, semi_major={}, semi_minor={}, orientation_rad={})",
            self.inner.confidence,
            self.inner.chi_square_scale,
            self.inner.semi_major,
            self.inner.semi_minor,
            self.inner.orientation_rad,
        )
    }
}

/// One-sigma confidence ellipse for a symmetric 2x2 covariance block.
#[pyfunction]
#[pyo3(signature = (covariance))]
fn error_ellipse_2x2_unit(covariance: PyReadonlyArray2<'_, f64>) -> PyResult<PyErrorEllipse2> {
    if covariance.shape() != [2, 2] {
        return Err(PyValueError::new_err("covariance must have shape (2, 2)"));
    }
    let view = covariance.read_array();
    let block = [[view[[0, 0]], view[[0, 1]]], [view[[1, 0]], view[[1, 1]]]];
    core_error_ellipse_2x2_unit(block)
        .map(Into::into)
        .map_err(integrity_error)
}

/// Standard deviation for one gain row and per-measurement sigmas.
#[pyfunction]
#[pyo3(signature = (gain_row, sigmas_m))]
fn metric_sigma(gain_row: Vec<f64>, sigmas_m: Vec<f64>) -> f64 {
    core_metric_sigma(&gain_row, &sigmas_m)
}

/// Covariance cross term for two gain rows and per-measurement sigmas.
#[pyfunction]
#[pyo3(signature = (gain_row_a, gain_row_b, sigmas_m))]
fn metric_cross(gain_row_a: Vec<f64>, gain_row_b: Vec<f64>, sigmas_m: Vec<f64>) -> f64 {
    core_metric_cross(&gain_row_a, &gain_row_b, &sigmas_m)
}

/// Inverse complementary error function `erfc^-1(x)`.
#[pyfunction]
#[pyo3(signature = (x))]
fn erfc_inv(x: f64) -> Option<f64> {
    core_erfc_inv(x)
}

/// Standard normal upper-tail probability `Q(x) = P(Z > x)`.
#[pyfunction]
#[pyo3(signature = (x))]
fn normal_q(x: f64) -> f64 {
    core_normal_q(x)
}

/// Inverse standard normal upper-tail probability `Q^-1(p)`.
#[pyfunction]
#[pyo3(signature = (p))]
fn normal_q_inv(p: f64) -> Option<f64> {
    core_normal_q_inv(p)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let err_ty = py.get_type::<IntegrityError>();
    err_ty.setattr("detail", py.None())?;
    m.add("IntegrityError", &err_ty)?;
    m.add_class::<PyErrorEllipse2>()?;
    m.add_function(wrap_pyfunction!(error_ellipse_2x2_unit, m)?)?;
    m.add_function(wrap_pyfunction!(metric_sigma, m)?)?;
    m.add_function(wrap_pyfunction!(metric_cross, m)?)?;
    m.add_function(wrap_pyfunction!(erfc_inv, m)?)?;
    m.add_function(wrap_pyfunction!(normal_q, m)?)?;
    m.add_function(wrap_pyfunction!(normal_q_inv, m)?)?;
    Ok(())
}
