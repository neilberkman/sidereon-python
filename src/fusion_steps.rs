//! The steps of the inertial filter, each as a call of its own: the error-state model, the
//! prediction of the covariance and one correction with stated rows.

use numpy::{PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::fusion::{
    apply_closed_loop_error, covariance_is_positive_semidefinite, ekf_correct_closed_loop,
    error_state_process_noise_discrete, error_state_transition_matrix as core_transition_matrix,
    joseph_covariance_update as core_joseph_covariance_update,
    linearize_error_state_ecef_with_imu_to_body, predict_error_state_covariance as core_predict,
    reproject_covariance_psd as core_reproject_covariance_psd, ukf_correct_closed_loop,
    EkfCorrection, ErrorStateImuKinematics, ErrorStateLinearization,
};

use crate::fusion::{
    fusion_err, matrix_to_array, square_matrix_from_array, PyEkfCorrectionReport,
    PyEkfUpdateOptions, PyErrorStateLayout, PyImuSpec, PyInsFilterState, PyNavState,
    PyUkfUpdateOptions,
};
use crate::marshal::{matrix3_from_array, FinitePolicy};
use crate::np_array;

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn rows(values: &PyReadonlyArray2<'_, f64>) -> Vec<Vec<f64>> {
    values
        .as_array()
        .rows()
        .into_iter()
        .map(|row| row.to_vec())
        .collect()
}

fn covariance_rows(values: &PyReadonlyArray2<'_, f64>) -> PyResult<Vec<Vec<f64>>> {
    let rows = square_matrix_from_array(values, "covariance", None)?;
    if rows.is_empty() {
        return Err(PyValueError::new_err("covariance must not be empty"));
    }
    Ok(rows)
}

/// Whether a covariance of any size is symmetric and positive semidefinite up to rounding
/// errors, as the filter requires it.
#[pyfunction]
fn fusion_covariance_is_psd(covariance: PyReadonlyArray2<'_, f64>) -> PyResult<bool> {
    covariance_is_positive_semidefinite(&covariance_rows(&covariance)?).map_err(fusion_err)
}

/// Make a covariance of any size exactly symmetric and take out negative eigenvalues of the
/// size of a rounding error.
///
/// A matrix with a larger negative eigenvalue raises `ValueError`.
#[pyfunction]
fn reproject_covariance_psd<'py>(
    py: Python<'py>,
    covariance: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut covariance = covariance_rows(&covariance)?;
    core_reproject_covariance_psd(&mut covariance, "covariance").map_err(fusion_err)?;
    Ok(matrix_to_array(py, &covariance))
}

/// The error-state model of one prediction.
#[pyclass(
    module = "sidereon._sidereon",
    name = "ErrorStateLinearization",
    frozen
)]
pub struct PyErrorStateLinearization {
    inner: ErrorStateLinearization,
}

#[pymethods]
impl PyErrorStateLinearization {
    /// System matrix of the errors in continuous time.
    #[getter]
    fn system_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        matrix_to_array(py, &self.inner.f)
    }

    /// Transition matrix over `dt_s`, to the second order.
    #[getter]
    fn transition_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        matrix_to_array(py, &self.inner.phi)
    }

    /// Covariance of the process noise over `dt_s`.
    #[getter]
    fn process_noise<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        matrix_to_array(py, &self.inner.q_d)
    }

    #[getter]
    fn dt_s(&self) -> f64 {
        self.inner.dt_s
    }

    /// Specific force in earth-fixed axes, metres per second squared.
    #[getter]
    fn specific_force_ecef_mps2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.specific_force_ecef_mps2)
    }

    fn __repr__(&self) -> String {
        format!(
            "ErrorStateLinearization(dimension={}, dt_s={})",
            self.inner.f.len(),
            self.inner.dt_s
        )
    }
}

/// Give the error-state model of the filter for one prediction over `dt_s` seconds.
///
/// `specific_force_body_mps2` and `angular_rate_body_rps` are what the unit measures, in
/// body axes and without its biases. The errors are those of position, velocity and attitude
/// in earth-fixed axes, then of the accelerometer and gyro biases, and with
/// `ErrorStateLayout.TWENTY_ONE` of their scale factors. `imu_to_body_dcm` turns the axes of
/// the unit into those of the body, which are the same when it is left out.
#[pyfunction]
#[pyo3(signature = (state, specific_force_body_mps2, angular_rate_body_rps, imu_spec, dt_s, layout, *, imu_to_body_dcm=None))]
#[allow(clippy::too_many_arguments)]
fn linearize_error_state(
    state: &PyNavState,
    specific_force_body_mps2: [f64; 3],
    angular_rate_body_rps: [f64; 3],
    imu_spec: &PyImuSpec,
    dt_s: f64,
    layout: PyErrorStateLayout,
    imu_to_body_dcm: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<PyErrorStateLinearization> {
    let kinematics = ErrorStateImuKinematics::new(specific_force_body_mps2, angular_rate_body_rps)
        .map_err(fusion_err)?;
    let imu_to_body = match &imu_to_body_dcm {
        Some(dcm) => matrix3_from_array(dcm, "imu_to_body_dcm", FinitePolicy::RequireFinite)?,
        None => IDENTITY,
    };
    linearize_error_state_ecef_with_imu_to_body(
        &state.inner(),
        kinematics,
        &imu_spec.inner(),
        dt_s,
        layout.into(),
        imu_to_body,
    )
    .map(|inner| PyErrorStateLinearization { inner })
    .map_err(fusion_err)
}

/// The transition matrix of a stated system matrix over `dt_s` seconds, to the second order.
#[pyfunction]
fn error_state_transition_matrix<'py>(
    py: Python<'py>,
    system_matrix: PyReadonlyArray2<'py, f64>,
    dt_s: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let system_matrix = square_matrix_from_array(&system_matrix, "system_matrix", None)?;
    core_transition_matrix(&system_matrix, dt_s)
        .map(|matrix| matrix_to_array(py, &matrix))
        .map_err(fusion_err)
}

/// The covariance of the process noise of an inertial unit over `dt_s` seconds.
#[pyfunction]
fn error_state_process_noise<'py>(
    py: Python<'py>,
    imu_spec: &PyImuSpec,
    dt_s: f64,
    layout: PyErrorStateLayout,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    error_state_process_noise_discrete(&imu_spec.inner(), dt_s, layout.into())
        .map(|matrix| matrix_to_array(py, &matrix))
        .map_err(fusion_err)
}

/// Predict the covariance of the errors: the transition matrix times it times the
/// transposed transition matrix, plus the process noise.
#[pyfunction]
fn predict_error_state_covariance<'py>(
    py: Python<'py>,
    covariance: PyReadonlyArray2<'py, f64>,
    transition_matrix: PyReadonlyArray2<'py, f64>,
    process_noise: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut covariance = covariance_rows(&covariance)?;
    let dimension = Some(covariance.len());
    let transition = square_matrix_from_array(&transition_matrix, "transition_matrix", dimension)?;
    let noise = square_matrix_from_array(&process_noise, "process_noise", dimension)?;
    core_predict(&mut covariance, &transition, &noise).map_err(fusion_err)?;
    Ok(matrix_to_array(py, &covariance))
}

/// Take estimated errors out of a navigation state.
///
/// `dx` has the errors in the order of `layout`. A navigation state has no scale factors, so
/// errors of them that are not zero raise `ValueError`; `ekf_correct` applies them.
#[pyfunction]
fn apply_error_state(
    state: &PyNavState,
    dx: Vec<f64>,
    layout: PyErrorStateLayout,
) -> PyResult<PyNavState> {
    let mut state = state.inner();
    apply_closed_loop_error(&mut state, &dx, layout.into()).map_err(fusion_err)?;
    Ok(state.into())
}

/// The covariance after an update with any gain, in the form of Joseph.
#[pyfunction]
fn joseph_covariance_update<'py>(
    py: Python<'py>,
    covariance: PyReadonlyArray2<'py, f64>,
    design: PyReadonlyArray2<'py, f64>,
    kalman_gain: PyReadonlyArray2<'py, f64>,
    measurement_covariance: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    core_joseph_covariance_update(
        &covariance_rows(&covariance)?,
        &rows(&design),
        &rows(&kalman_gain),
        &rows(&measurement_covariance),
    )
    .map(|matrix| matrix_to_array(py, &matrix))
    .map_err(fusion_err)
}

/// Correct a filter state with stated rows, by an extended Kalman update.
///
/// `innovation` is the measurement minus its prediction, `design` has one row per innovation
/// and one column per error state, and `measurement_covariance` is positive definite. Returns
/// the corrected state and the report. The report says whether a gate of `options` refused the
/// rows, and then the state is the stated one.
#[pyfunction]
#[pyo3(signature = (state, innovation, design, measurement_covariance, options=None))]
fn ekf_correct(
    state: &PyInsFilterState,
    innovation: Vec<f64>,
    design: PyReadonlyArray2<'_, f64>,
    measurement_covariance: PyReadonlyArray2<'_, f64>,
    options: Option<&PyEkfUpdateOptions>,
) -> PyResult<(PyInsFilterState, PyEkfCorrectionReport)> {
    let correction = EkfCorrection {
        innovation,
        design: rows(&design),
        measurement_covariance: rows(&measurement_covariance),
    };
    let mut state = state.inner();
    let options = options.map(PyEkfUpdateOptions::inner).unwrap_or_default();
    let report = ekf_correct_closed_loop(&mut state, &correction, options).map_err(fusion_err)?;
    Ok((state.into(), report.into()))
}

/// Correct a filter state with stated rows, by an unscented Kalman update.
///
/// The arguments and the result are those of `ekf_correct`; the design rows are the linear
/// measurement function at each sigma point.
#[pyfunction]
#[pyo3(signature = (state, innovation, design, measurement_covariance, options=None))]
fn ukf_correct(
    state: &PyInsFilterState,
    innovation: Vec<f64>,
    design: PyReadonlyArray2<'_, f64>,
    measurement_covariance: PyReadonlyArray2<'_, f64>,
    options: Option<&PyUkfUpdateOptions>,
) -> PyResult<(PyInsFilterState, PyEkfCorrectionReport)> {
    let correction = EkfCorrection {
        innovation,
        design: rows(&design),
        measurement_covariance: rows(&measurement_covariance),
    };
    let mut state = state.inner();
    let options = options.map(PyUkfUpdateOptions::inner).unwrap_or_default();
    let report = ukf_correct_closed_loop(&mut state, &correction, options).map_err(fusion_err)?;
    Ok((state.into(), report.into()))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyErrorStateLinearization>()?;
    m.add_function(wrap_pyfunction!(fusion_covariance_is_psd, m)?)?;
    m.add_function(wrap_pyfunction!(reproject_covariance_psd, m)?)?;
    m.add_function(wrap_pyfunction!(linearize_error_state, m)?)?;
    m.add_function(wrap_pyfunction!(error_state_transition_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(error_state_process_noise, m)?)?;
    m.add_function(wrap_pyfunction!(predict_error_state_covariance, m)?)?;
    m.add_function(wrap_pyfunction!(apply_error_state, m)?)?;
    m.add_function(wrap_pyfunction!(joseph_covariance_update, m)?)?;
    m.add_function(wrap_pyfunction!(ekf_correct, m)?)?;
    m.add_function(wrap_pyfunction!(ukf_correct, m)?)?;
    Ok(())
}
