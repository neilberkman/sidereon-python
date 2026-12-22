//! Kepler anomaly conversion binding.
//!
//! Two-body anomaly conversions and Kepler propagation return the double nearest
//! to the exact value of the published equations.
//!
//! Accepted inputs, refused with `ValueError` outside: eccentricities up to
//! `1e6`, angles up to `1e9` rad, open-orbit mean anomalies up to `1e60`,
//! Barker anomalies up to `1e20` and hyperbolic anomalies up to `140`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::astro::anomaly as core;

use crate::elements::PyClassicalElements;

fn to_anomaly_err<E: std::fmt::Display>(err: E) -> PyErr {
    PyValueError::new_err(err.to_string())
}

#[pyclass(module = "sidereon._sidereon", name = "KeplerSolution")]
#[derive(Clone, Copy)]
/// Result of an iterative Kepler equation solve.
pub struct PyKeplerSolution {
    anomaly: f64,
    iterations: usize,
}

#[pymethods]
impl PyKeplerSolution {
    #[getter]
    fn anomaly(&self) -> f64 {
        self.anomaly
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.iterations
    }

    fn __repr__(&self) -> String {
        format!(
            "KeplerSolution(anomaly={:.16e}, iterations={})",
            self.anomaly, self.iterations
        )
    }
}

#[pyfunction]
/// Solve Kepler's equation for eccentric anomaly in radians.
///
/// The anomaly is the double nearest to the exact solution. `iterations` is the
/// count of iterations until convergence, `0` for parabolic and exactly circular
/// orbits. The eccentricity is at most `1e6`
/// and the mean anomaly at most `1e9` rad for an ellipse and `1e60` for an open
/// orbit.
fn solve_kepler(mean_anomaly_rad: f64, eccentricity: f64) -> PyResult<PyKeplerSolution> {
    core::solve_kepler(mean_anomaly_rad, eccentricity)
        .map(|solution| PyKeplerSolution {
            anomaly: solution.anomaly,
            iterations: solution.iterations,
        })
        .map_err(to_anomaly_err)
}

#[pyfunction]
/// Convert mean anomaly to eccentric anomaly, in radians.
///
/// Takes the input range of `solve_kepler`.
fn mean_to_eccentric(mean_anomaly_rad: f64, eccentricity: f64) -> PyResult<f64> {
    core::mean_to_eccentric(mean_anomaly_rad, eccentricity).map_err(to_anomaly_err)
}

#[pyfunction]
/// Convert eccentric anomaly to mean anomaly, in radians.
///
/// The eccentricity is at most `1e6` and the anomaly at most `1e9` rad for an
/// ellipse, `1e20` for a parabola and `140` for a hyperbola.
fn eccentric_to_mean(eccentric_anomaly_rad: f64, eccentricity: f64) -> PyResult<f64> {
    core::eccentric_to_mean(eccentric_anomaly_rad, eccentricity).map_err(to_anomaly_err)
}

#[pyfunction]
/// Convert eccentric anomaly to true anomaly, in radians.
///
/// Takes the input range of `eccentric_to_mean`.
fn eccentric_to_true(eccentric_anomaly_rad: f64, eccentricity: f64) -> PyResult<f64> {
    core::eccentric_to_true(eccentric_anomaly_rad, eccentricity).map_err(to_anomaly_err)
}

#[pyfunction]
/// Convert true anomaly to eccentric anomaly, in radians.
///
/// The eccentricity is at most `1e6` and the angle at most `1e9` rad. On an
/// open orbit a true anomaly at or beyond the asymptote raises `ValueError`; the
/// double nearest to `pi` counts as the asymptote of a parabola.
fn true_to_eccentric(true_anomaly_rad: f64, eccentricity: f64) -> PyResult<f64> {
    core::true_to_eccentric(true_anomaly_rad, eccentricity).map_err(to_anomaly_err)
}

#[pyfunction]
/// Convert mean anomaly to true anomaly, in radians.
///
/// Takes the input range of `solve_kepler`.
fn mean_to_true(mean_anomaly_rad: f64, eccentricity: f64) -> PyResult<f64> {
    core::mean_to_true(mean_anomaly_rad, eccentricity).map_err(to_anomaly_err)
}

#[pyfunction]
/// Convert true anomaly to mean anomaly, in radians.
///
/// Takes the input range of `true_to_eccentric`.
fn true_to_mean(true_anomaly_rad: f64, eccentricity: f64) -> PyResult<f64> {
    core::true_to_mean(true_anomaly_rad, eccentricity).map_err(to_anomaly_err)
}

#[pyfunction]
/// Propagate classical elements through a two-body Kepler step.
///
/// `mu_km3_s2` is the gravitational parameter (`1e-9` to `1e15` km^3/s^2) and
/// `dt_s` is the time step (zero, or `1e-9` to `1e15` s in magnitude). A
/// semi-latus rectum from `1e-9` to `1e15` km, a semi-major axis from `1e-21` to
/// `1e25` km in magnitude (any for a parabola), eccentricities up to `1e6`,
/// angles up to `1e9` rad and a swept elliptic mean anomaly up to `1e9` rad are
/// accepted. The inclination is returned unchanged and may lie outside `[0, pi]` by
/// less than `1e-10` rad. Other input raises `ValueError`, as does a true anomaly at
/// or beyond the asymptote of an open orbit; the double nearest to `pi` counts as the
/// asymptote of a parabola.
fn propagate_kepler(
    elements: &PyClassicalElements,
    mu_km3_s2: f64,
    dt_s: f64,
) -> PyResult<PyClassicalElements> {
    core::propagate_kepler(elements.inner(), mu_km3_s2, dt_s)
        .map(PyClassicalElements::from_inner)
        .map_err(to_anomaly_err)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyKeplerSolution>()?;
    m.add_function(wrap_pyfunction!(solve_kepler, m)?)?;
    m.add_function(wrap_pyfunction!(mean_to_eccentric, m)?)?;
    m.add_function(wrap_pyfunction!(eccentric_to_mean, m)?)?;
    m.add_function(wrap_pyfunction!(eccentric_to_true, m)?)?;
    m.add_function(wrap_pyfunction!(true_to_eccentric, m)?)?;
    m.add_function(wrap_pyfunction!(mean_to_true, m)?)?;
    m.add_function(wrap_pyfunction!(true_to_mean, m)?)?;
    m.add_function(wrap_pyfunction!(propagate_kepler, m)?)?;
    Ok(())
}
