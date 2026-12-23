//! Generic data-driven trust-region least-squares binding.
//!
//! Thin INTERFACE over the standalone `trust-region-least-squares` crate. A
//! caller selects a built-in residual kind (linear / polynomial / exponential),
//! hands over the data arrays, and the whole trust-region iteration runs in Rust:
//! the residual and its 2-point Jacobian are evaluated entirely inside the crate,
//! so there is NO per-iteration Python callback on this path. The binding only
//! marshals the inputs into a [`DataProblem`], picks the SVD backend, calls
//! [`solve_data_problem`] / [`solve_data_problem_drop_one`], and packages the
//! [`TrfResult`]. No solver logic lives here.
//!
//! The default `backend="native"` uses the in-crate `nalgebra` SVD (a legitimate
//! independent decomposition, not bit-identical to SciPy). `backend="lapack"`
//! injects the crate's [`LapackSvd`], which loads the host LAPACK/BLAS configured
//! through the crate's environment variables
//! (`TRUST_REGION_LEAST_SQUARES_LAPACK_PATH` and the numpy BLAS path) to
//! reproduce a pinned SciPy runtime bit-for-bit.

use numpy::ndarray::Array2;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use trust_region_least_squares::batch::{
    solve_data_problem_drop_one, solve_data_problem_drop_one_with, DropOneReport,
};
use trust_region_least_squares::data::{
    solve_data_problem, solve_data_problem_with, BuiltinResidual, DataProblem,
};
use trust_region_least_squares::hostlapack::LapackSvd;
use trust_region_least_squares::loss::Loss;
use trust_region_least_squares::lsq_linear::{
    lsq_linear_bvls as core_lsq_linear_bvls, BvlsOptions, BvlsResult, LeastSquaresStart,
    LinearLeastSquaresError,
};
use trust_region_least_squares::model::{solve_model_with_host_and_options, ResidualModel};
use trust_region_least_squares::nnls::{nnls_with_options, NnlsOptions, NnlsResult};
use trust_region_least_squares::numdiff::{DiffStep, FiniteDiffScaling};
use trust_region_least_squares::qp::{
    solve_dense_qp as core_solve_dense_qp, QpConstraint, QpError, QpOptions, QpResult, QpStatus,
};
use trust_region_least_squares::trf::{
    BackendError, HostNumerics, TrfError, TrfResult, TrfSolveOptions, TrustRegionSubproblem, XScale,
};
use trust_region_least_squares::NetlibNumerics;

use crate::SolveError;

/// Map a [`TrfError`] to a Python exception. Shape/validation failures (empty,
/// mismatched length, bad scale) are `ValueError`; numerical backend failures are
/// [`SolveError`].
fn to_trf_err(err: TrfError) -> PyErr {
    match err {
        TrfError::Backend(_) | TrfError::InvalidSvdOutput(_) => {
            SolveError::new_err(err.to_string())
        }
        other => PyValueError::new_err(other.to_string()),
    }
}

/// Parse the SciPy `loss` selector string into the crate's [`Loss`].
fn parse_loss(loss: &str) -> PyResult<Loss> {
    Loss::from_label(loss).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown loss {loss:?}; expected one of 'linear', 'soft_l1', 'huber', 'cauchy', 'arctan'"
        ))
    })
}

/// Resolve the `x_scale` argument: the float `1.0`, the string `"jac"`, or a
/// per-parameter sequence of positive finite values, into the crate's [`XScale`].
fn parse_x_scale(x_scale: &Bound<'_, PyAny>) -> PyResult<XScale> {
    if let Ok(text) = x_scale.extract::<String>() {
        return if text == "jac" {
            Ok(XScale::Jac)
        } else {
            Err(PyValueError::new_err(format!(
                "unknown x_scale {text:?}; expected 1.0, 'jac', or a sequence of positive values"
            )))
        };
    }
    if let Ok(scalar) = x_scale.extract::<f64>() {
        if scalar == 1.0 {
            return Ok(XScale::Unit);
        }
        return Err(PyValueError::new_err(
            "scalar x_scale must be 1.0; pass a per-parameter sequence for other scales",
        ));
    }
    let values: Vec<f64> = x_scale.extract().map_err(|_| {
        PyValueError::new_err("x_scale must be 1.0, 'jac', or a sequence of positive values")
    })?;
    Ok(XScale::Values(values))
}

/// Build the [`BuiltinResidual`] for the requested kind from the supplied data
/// arrays, rejecting a missing or wrong-shaped array with `ValueError`.
fn build_kind(
    kind: &str,
    a: Option<PyReadonlyArray2<'_, f64>>,
    b: Option<PyReadonlyArray1<'_, f64>>,
    t: Option<PyReadonlyArray1<'_, f64>>,
    y: Option<PyReadonlyArray1<'_, f64>>,
    degree: Option<usize>,
) -> PyResult<BuiltinResidual> {
    match kind {
        "linear" => {
            let a = a.ok_or_else(|| {
                PyValueError::new_err("kind='linear' requires the design matrix `a` (m, n)")
            })?;
            let b = b.ok_or_else(|| {
                PyValueError::new_err("kind='linear' requires the right-hand side `b` (m,)")
            })?;
            let view = a.as_array();
            let m = view.nrows();
            let n = view.ncols();
            let mut flat = Vec::with_capacity(m * n);
            for row in view.outer_iter() {
                for value in row.iter() {
                    flat.push(*value);
                }
            }
            let b = b
                .as_slice()
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .to_vec();
            Ok(BuiltinResidual::Linear { a: flat, b, m, n })
        }
        "polynomial" => {
            let t = require_pairs("polynomial", t, &y)?;
            let degree = degree.ok_or_else(|| {
                PyValueError::new_err("kind='polynomial' requires the integer `degree`")
            })?;
            let y = pairs_y(y)?;
            Ok(BuiltinResidual::Polynomial { degree, t, y })
        }
        "exponential" => {
            let t = require_pairs("exponential", t, &y)?;
            let y = pairs_y(y)?;
            Ok(BuiltinResidual::Exponential { t, y })
        }
        other => Err(PyValueError::new_err(format!(
            "unknown kind {other:?}; expected one of 'linear', 'polynomial', 'exponential'"
        ))),
    }
}

fn require_pairs(
    kind: &str,
    t: Option<PyReadonlyArray1<'_, f64>>,
    y: &Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Vec<f64>> {
    let t = t.ok_or_else(|| {
        PyValueError::new_err(format!(
            "kind='{kind}' requires the sample abscissae `t` (m,)"
        ))
    })?;
    if y.is_none() {
        return Err(PyValueError::new_err(format!(
            "kind='{kind}' requires the sample ordinates `y` (m,)"
        )));
    }
    Ok(t.as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .to_vec())
}

fn pairs_y(y: Option<PyReadonlyArray1<'_, f64>>) -> PyResult<Vec<f64>> {
    Ok(
        y.ok_or_else(|| PyValueError::new_err("kind requires the sample ordinates `y` (m,)"))?
            .as_slice()
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .to_vec(),
    )
}

/// A converged trust-region least-squares solve, mirroring the fields
/// `scipy.optimize.least_squares` reports on its result object.
#[pyclass(module = "sidereon._sidereon", name = "LeastSquaresResult")]
#[derive(Clone)]
pub struct PyLeastSquaresResult {
    x: Vec<f64>,
    cost: f64,
    fun: Vec<f64>,
    jac: Vec<f64>,
    n: usize,
    grad: Vec<f64>,
    optimality: f64,
    nfev: usize,
    njev: usize,
    status: i32,
}

impl PyLeastSquaresResult {
    fn from_result(result: TrfResult) -> Self {
        let n = result.x.len();
        Self {
            x: result.x,
            cost: result.cost,
            fun: result.fun,
            jac: result.jac,
            n,
            grad: result.grad,
            optimality: result.optimality,
            nfev: result.nfev,
            njev: result.njev,
            status: result.status,
        }
    }
}

#[pymethods]
impl PyLeastSquaresResult {
    /// Solution parameter vector, numpy `(n,)` float64.
    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.x)
    }

    /// Final cost `0.5 * sum(rho(residual^2))`.
    #[getter]
    fn cost(&self) -> f64 {
        self.cost
    }

    /// Residual vector at the solution, numpy `(m,)` float64.
    #[getter]
    fn fun<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fun)
    }

    /// Jacobian at the solution, numpy `(m, n)` float64.
    #[getter]
    fn jac<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = self.jac.len().checked_div(self.n).unwrap_or(0);
        let array = Array2::from_shape_vec((m, self.n), self.jac.clone())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(array.to_pyarray(py))
    }

    /// Gradient `J^T f` at the solution, numpy `(n,)` float64.
    #[getter]
    fn grad<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.grad)
    }

    /// First-order optimality `||grad||_inf` at the solution.
    #[getter]
    fn optimality(&self) -> f64 {
        self.optimality
    }

    /// Number of residual evaluations.
    #[getter]
    fn nfev(&self) -> usize {
        self.nfev
    }

    /// Number of Jacobian evaluations.
    #[getter]
    fn njev(&self) -> usize {
        self.njev
    }

    /// SciPy-compatible termination status: 0 max evaluations, 1 gtol, 2 ftol,
    /// 3 xtol, 4 both ftol and xtol.
    #[getter]
    fn status(&self) -> i32 {
        self.status
    }

    /// Whether the solve converged (any positive `status`).
    #[getter]
    fn success(&self) -> bool {
        self.status > 0
    }

    fn __repr__(&self) -> String {
        format!(
            "LeastSquaresResult(cost={}, optimality={}, nfev={}, njev={}, status={}, success={})",
            self.cost,
            self.optimality,
            self.nfev,
            self.njev,
            self.status,
            self.status > 0
        )
    }
}

/// The result of a leave-one-out sweep: the base solve plus one re-solve per
/// masked residual row, and the per-row cost deltas (the RAIM/FDE pattern).
#[pyclass(module = "sidereon._sidereon", name = "LeastSquaresDropOneReport")]
#[derive(Clone)]
pub struct PyLeastSquaresDropOneReport {
    base: PyLeastSquaresResult,
    drops: Vec<PyLeastSquaresResult>,
    cost_delta: Vec<f64>,
}

#[pymethods]
impl PyLeastSquaresDropOneReport {
    /// The solve over the full residual.
    #[getter]
    fn base(&self) -> PyLeastSquaresResult {
        self.base.clone()
    }

    /// One re-solve per masked residual row, in residual-row order.
    #[getter]
    fn drops(&self) -> Vec<PyLeastSquaresResult> {
        self.drops.clone()
    }

    /// `cost_delta[i] = drops[i].cost - base.cost`, numpy `(m,)` float64.
    #[getter]
    fn cost_delta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.cost_delta)
    }

    fn __len__(&self) -> usize {
        self.drops.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "LeastSquaresDropOneReport(base_cost={}, n_drops={})",
            self.base.cost,
            self.drops.len()
        )
    }
}

/// Assemble a [`DataProblem`] from the marshalled inputs.
#[allow(clippy::too_many_arguments)]
fn build_problem(
    kind: &str,
    x0: Vec<f64>,
    a: Option<PyReadonlyArray2<'_, f64>>,
    b: Option<PyReadonlyArray1<'_, f64>>,
    t: Option<PyReadonlyArray1<'_, f64>>,
    y: Option<PyReadonlyArray1<'_, f64>>,
    degree: Option<usize>,
    loss: &str,
    f_scale: f64,
    x_scale: &Bound<'_, PyAny>,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: Option<usize>,
) -> PyResult<DataProblem> {
    let residual = build_kind(kind, a, b, t, y, degree)?;
    let mut problem = DataProblem::new(residual, x0);
    problem.loss = parse_loss(loss)?;
    // The scale of the problem is still the engine's default here.
    crate::propagation::check_loss_scale(
        "f_scale",
        f_scale,
        problem.f_scale,
        problem.loss == Loss::Linear,
    )?;
    problem.f_scale = f_scale;
    problem.x_scale = parse_x_scale(x_scale)?;
    problem.ftol = ftol;
    problem.xtol = xtol;
    problem.gtol = gtol;
    problem.max_nfev = max_nfev;
    Ok(problem)
}

/// Solve a built-in data-driven least-squares problem.
///
/// `kind` selects the residual model: `'linear'` (pass `a` (m, n) and `b` (m,)),
/// `'polynomial'` (pass `t`, `y`, and `degree`), or `'exponential'` (pass `t`
/// and `y`, fitting `amp * exp(rate * t) + offset`). `x0` is the starting
/// parameter vector. The residual and its 2-point Jacobian are evaluated entirely
/// in Rust; no Python callback runs inside the trust-region loop.
///
/// `loss` is one of `'linear'`, `'soft_l1'`, `'huber'`, `'cauchy'`, `'arctan'`;
/// `f_scale` rescales the residual for a robust loss, and one other than `1.0`
/// raises `ValueError` with the linear loss; `x_scale` is `1.0`,
/// `'jac'`, or a per-parameter sequence. `backend='native'` uses the in-crate
/// SVD; `backend='lapack'` injects the host LAPACK/BLAS for bit-for-bit SciPy
/// parity (configured via the crate's environment variables).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    kind,
    x0,
    *,
    a=None,
    b=None,
    t=None,
    y=None,
    degree=None,
    loss="linear",
    f_scale=1.0,
    x_scale=None,
    ftol=sidereon_core::astro::math::least_squares::SolveOptions::default().ftol,
    xtol=sidereon_core::astro::math::least_squares::SolveOptions::default().xtol,
    gtol=sidereon_core::astro::math::least_squares::SolveOptions::default().gtol,
    max_nfev=None,
    backend="native",
    subproblem=PyTrustRegionSubproblem::default(),
    diff_step=None,
    diff_step_scaling=PyFiniteDiffScaling::default(),
), text_signature = "(kind, x0, *, a=None, b=None, t=None, y=None, degree=None, loss=\"linear\", f_scale=1.0, x_scale=None, ftol=1e-8, xtol=1e-8, gtol=1e-10, max_nfev=None, backend=\"native\", subproblem=..., diff_step=None, diff_step_scaling=...)")]
fn least_squares(
    py: Python<'_>,
    kind: &str,
    x0: Vec<f64>,
    a: Option<PyReadonlyArray2<'_, f64>>,
    b: Option<PyReadonlyArray1<'_, f64>>,
    t: Option<PyReadonlyArray1<'_, f64>>,
    y: Option<PyReadonlyArray1<'_, f64>>,
    degree: Option<usize>,
    loss: &str,
    f_scale: f64,
    x_scale: Option<&Bound<'_, PyAny>>,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: Option<usize>,
    backend: &str,
    subproblem: PyTrustRegionSubproblem,
    diff_step: Option<&PyDiffStep>,
    diff_step_scaling: PyFiniteDiffScaling,
) -> PyResult<PyLeastSquaresResult> {
    let unit = 1.0f64.into_pyobject(py)?.into_any();
    let x_scale = x_scale.unwrap_or(&unit);
    let problem = build_problem(
        kind, x0, a, b, t, y, degree, loss, f_scale, x_scale, ftol, xtol, gtol, max_nfev,
    )?;
    // The problem is fully owned (the input arrays were copied into `problem`
    // under the GIL), so the trust-region iteration runs with the GIL released
    // and reacquires it only to package the result.
    let options = solve_options(&problem, subproblem, diff_step, diff_step_scaling);
    let extended = !matches!(options.subproblem, TrustRegionSubproblem::SciPy)
        || !matches!(options.diff_step, DiffStep::Default)
        || !matches!(options.diff_step_scaling, FiniteDiffScaling::Unscaled);
    let solve = |host: &dyn HostNumerics| {
        problem.kind.validate(&problem.x0)?;
        solve_model_with_host_and_options(&problem.kind, &problem.x0, host, &options)
    };
    let result = match backend {
        "native" if extended => {
            crate::gil::release(py, || solve(&NetlibNumerics)).map_err(to_trf_err)?
        }
        "lapack" if extended => {
            crate::gil::release(py, || solve(&LapackSvd::from_env())).map_err(to_trf_err)?
        }
        "native" => crate::gil::release(py, || solve_data_problem(&problem)).map_err(to_trf_err)?,
        "lapack" => crate::gil::release(py, || {
            solve_data_problem_with(&problem, &LapackSvd::from_env())
        })
        .map_err(to_trf_err)?,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown backend {other:?}; expected 'native' or 'lapack'"
            )))
        }
    };
    Ok(PyLeastSquaresResult::from_result(result))
}

/// Leave-one-out (jackknife / RAIM-FDE) over a built-in data-driven problem.
///
/// Solves the base problem over all rows, then re-solves with each residual row
/// masked in turn, fanning the independent re-solves across a thread pool. The
/// per-row solve at index `i` is bit-identical to an independent serial drop-`i`
/// solve. Arguments match [`least_squares`].
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    kind,
    x0,
    *,
    a=None,
    b=None,
    t=None,
    y=None,
    degree=None,
    loss="linear",
    f_scale=1.0,
    x_scale=None,
    ftol=sidereon_core::astro::math::least_squares::SolveOptions::default().ftol,
    xtol=sidereon_core::astro::math::least_squares::SolveOptions::default().xtol,
    gtol=sidereon_core::astro::math::least_squares::SolveOptions::default().gtol,
    max_nfev=None,
    backend="native",
    subproblem=PyTrustRegionSubproblem::default(),
    diff_step=None,
    diff_step_scaling=PyFiniteDiffScaling::default(),
), text_signature = "(kind, x0, *, a=None, b=None, t=None, y=None, degree=None, loss=\"linear\", f_scale=1.0, x_scale=None, ftol=1e-8, xtol=1e-8, gtol=1e-10, max_nfev=None, backend=\"native\", subproblem=..., diff_step=None, diff_step_scaling=...)")]
fn least_squares_drop_one(
    py: Python<'_>,
    kind: &str,
    x0: Vec<f64>,
    a: Option<PyReadonlyArray2<'_, f64>>,
    b: Option<PyReadonlyArray1<'_, f64>>,
    t: Option<PyReadonlyArray1<'_, f64>>,
    y: Option<PyReadonlyArray1<'_, f64>>,
    degree: Option<usize>,
    loss: &str,
    f_scale: f64,
    x_scale: Option<&Bound<'_, PyAny>>,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: Option<usize>,
    backend: &str,
    subproblem: PyTrustRegionSubproblem,
    diff_step: Option<&PyDiffStep>,
    diff_step_scaling: PyFiniteDiffScaling,
) -> PyResult<PyLeastSquaresDropOneReport> {
    let unit = 1.0f64.into_pyobject(py)?.into_any();
    let x_scale = x_scale.unwrap_or(&unit);
    let problem = build_problem(
        kind, x0, a, b, t, y, degree, loss, f_scale, x_scale, ftol, xtol, gtol, max_nfev,
    )?;
    // The problem is fully owned, so the drop-one sweep (a base solve plus one
    // re-solve per masked row) runs with the GIL released and reacquires it only
    // to package the report.
    let options = solve_options(&problem, subproblem, diff_step, diff_step_scaling);
    let extended = !matches!(options.subproblem, TrustRegionSubproblem::SciPy)
        || !matches!(options.diff_step, DiffStep::Default)
        || !matches!(options.diff_step_scaling, FiniteDiffScaling::Unscaled);
    let report = match backend {
        "native" if extended => crate::gil::release(py, || {
            drop_one_with_options(&problem, &NetlibNumerics, &options)
        })
        .map_err(to_trf_err)?,
        "lapack" if extended => crate::gil::release(py, || {
            drop_one_with_options(&problem, &LapackSvd::from_env(), &options)
        })
        .map_err(to_trf_err)?,
        "native" => {
            crate::gil::release(py, || solve_data_problem_drop_one(&problem)).map_err(to_trf_err)?
        }
        "lapack" => crate::gil::release(py, || {
            solve_data_problem_drop_one_with(&problem, &LapackSvd::from_env())
        })
        .map_err(to_trf_err)?,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown backend {other:?}; expected 'native' or 'lapack'"
            )))
        }
    };
    Ok(PyLeastSquaresDropOneReport {
        base: PyLeastSquaresResult::from_result(report.base),
        drops: report
            .drops
            .into_iter()
            .map(PyLeastSquaresResult::from_result)
            .collect(),
        cost_delta: report.cost_delta,
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLeastSquaresResult>()?;
    m.add_class::<PyLeastSquaresDropOneReport>()?;
    m.add_function(wrap_pyfunction!(least_squares, m)?)?;
    m.add_function(wrap_pyfunction!(least_squares_drop_one, m)?)?;
    m.add_class::<PyBvlsResult>()?;
    m.add_class::<PyNnlsResult>()?;
    m.add_class::<PyQpResult>()?;
    m.add_class::<PyLeastSquaresStart>()?;
    m.add_class::<PyQpOptions>()?;
    m.add_class::<PyQpConstraint>()?;
    m.add_class::<PyTrustRegionSubproblem>()?;
    m.add_class::<PyFiniteDiffScaling>()?;
    m.add_class::<PyDiffStep>()?;
    m.add_function(wrap_pyfunction!(lsq_linear_bvls, m)?)?;
    m.add_function(wrap_pyfunction!(nnls, m)?)?;
    m.add_function(wrap_pyfunction!(solve_dense_qp, m)?)?;
    Ok(())
}

/// Trust-region subproblem solver used by the nonlinear least-squares fit.
#[pyclass(
    module = "sidereon._sidereon",
    name = "TrustRegionSubproblem",
    eq,
    eq_int
)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyTrustRegionSubproblem {
    SCIPY,
    MINPACK_LMPAR,
}

crate::engine_default!(PyTrustRegionSubproblem: trust_region_least_squares::trf::TrustRegionSubproblem = trust_region_least_squares::trf::TrustRegionSubproblem::default(), [SCIPY, MINPACK_LMPAR]);

/// Finite-difference step scaling used by the nonlinear fit.
#[pyclass(module = "sidereon._sidereon", name = "FiniteDiffScaling", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyFiniteDiffScaling {
    UNSCALED,
    FROM_X_SCALE,
}

crate::engine_default!(PyFiniteDiffScaling: trust_region_least_squares::numdiff::FiniteDiffScaling = trust_region_least_squares::numdiff::FiniteDiffScaling::default(), [UNSCALED, FROM_X_SCALE]);

/// Relative finite-difference step for the nonlinear fit.
#[pyclass(module = "sidereon._sidereon", name = "DiffStep", frozen, eq)]
#[derive(Clone, PartialEq)]
struct PyDiffStep(DiffStep);

#[pymethods]
impl PyDiffStep {
    #[staticmethod]
    fn default() -> Self {
        Self(DiffStep::Default)
    }

    #[staticmethod]
    fn scalar(step: f64) -> Self {
        Self(DiffStep::Scalar(step))
    }

    #[staticmethod]
    fn per_parameter(steps: Vec<f64>) -> Self {
        Self(DiffStep::PerParameter(steps))
    }
}

impl From<PyTrustRegionSubproblem> for TrustRegionSubproblem {
    fn from(value: PyTrustRegionSubproblem) -> Self {
        match value {
            PyTrustRegionSubproblem::SCIPY => Self::SciPy,
            PyTrustRegionSubproblem::MINPACK_LMPAR => Self::MinpackLmpar,
        }
    }
}

impl From<PyFiniteDiffScaling> for FiniteDiffScaling {
    fn from(value: PyFiniteDiffScaling) -> Self {
        match value {
            PyFiniteDiffScaling::UNSCALED => Self::Unscaled,
            PyFiniteDiffScaling::FROM_X_SCALE => Self::FromXScale,
        }
    }
}

fn solve_options(
    problem: &DataProblem,
    subproblem: PyTrustRegionSubproblem,
    diff_step: Option<&PyDiffStep>,
    diff_step_scaling: PyFiniteDiffScaling,
) -> TrfSolveOptions {
    problem
        .options()
        .with_subproblem(subproblem.into())
        .with_diff_step(diff_step.map_or_else(DiffStep::default, |step| step.0.clone()))
        .with_diff_step_scaling(diff_step_scaling.into())
}

struct OmitResidual<'a> {
    model: &'a BuiltinResidual,
    row: usize,
}

impl ResidualModel for OmitResidual<'_> {
    fn residual(&self, x: &[f64], out: &mut Vec<f64>) {
        self.model.residual(x, out);
        out.remove(self.row);
    }
}

fn drop_one_with_options(
    problem: &DataProblem,
    host: &(dyn HostNumerics + Sync),
    options: &TrfSolveOptions,
) -> Result<DropOneReport, TrfError> {
    use rayon::prelude::*;
    problem.kind.validate(&problem.x0)?;
    let base = solve_model_with_host_and_options(&problem.kind, &problem.x0, host, options)?;
    let runs: Vec<_> = (0..base.fun.len())
        .into_par_iter()
        .map(|row| {
            let model = OmitResidual {
                model: &problem.kind,
                row,
            };
            solve_model_with_host_and_options(&model, &problem.x0, host, options)
        })
        .collect();
    let drops = runs.into_iter().collect::<Result<Vec<_>, _>>()?;
    let cost_delta = drops
        .iter()
        .map(|drop| {
            let delta = drop.cost - base.cost;
            if delta.is_nan() {
                Err(TrfError::Backend(BackendError::Failed(
                    "undefined cost difference".to_string(),
                )))
            } else {
                Ok(delta)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(DropOneReport {
        base,
        drops,
        cost_delta,
    })
}

/// A prior parameter vector or active bounds from a related linear fit.
#[pyclass(module = "sidereon._sidereon", name = "LeastSquaresStart", frozen)]
struct PyLeastSquaresStart(LeastSquaresStart);

#[pymethods]
impl PyLeastSquaresStart {
    #[staticmethod]
    fn parameters(values: PyReadonlyArray1<'_, f64>) -> Self {
        Self(LeastSquaresStart::Parameters(values.as_array().to_vec()))
    }

    #[staticmethod]
    fn active_mask(values: PyReadonlyArray1<'_, i8>) -> Self {
        Self(LeastSquaresStart::ActiveMask(values.as_array().to_vec()))
    }
}

fn dense_rows(matrix: &PyReadonlyArray2<'_, f64>) -> Vec<f64> {
    matrix.as_array().iter().copied().collect()
}

fn linear_error(error: LinearLeastSquaresError) -> PyErr {
    use LinearLeastSquaresError as Error;
    match error {
        Error::InvalidArgument { argument, reason } => crate::binding_error(
            PyValueError::new_err(error.to_string()),
            "invalid_argument",
            |detail| {
                detail.set_item("argument", argument)?;
                detail.set_item("reason", reason)
            },
        ),
        Error::NumericalFailure { operation } => crate::binding_error(
            SolveError::new_err(error.to_string()),
            "numerical_failure",
            |detail| detail.set_item("operation", operation),
        ),
        Error::IterationLimit { limit } => crate::binding_error(
            SolveError::new_err(error.to_string()),
            "iteration_limit",
            |detail| detail.set_item("limit", limit),
        ),
        _ => SolveError::new_err(error.to_string()),
    }
}

/// Fit a linear model with lower and upper parameter bounds.
///
/// The result is that of the exact minimizer for the given doubles, each number rounded
/// once; dependent columns give the minimizer of least norm. If the steps reach a given
/// `max_iter`, `success` is false and the values are those of the last step.
/// `start` changes the work and not the minimum. A solve beyond a fixed limit of work, or
/// a result beyond the range of binary64, raises `SolveError`.
#[pyfunction]
#[pyo3(signature = (a, b, lower=None, upper=None, *, tol=BvlsOptions::default().tol, max_iter=None, start=None), text_signature = "(a, b, lower=None, upper=None, *, tol=1e-10, max_iter=None, start=None)")]
#[allow(clippy::too_many_arguments)]
fn lsq_linear_bvls(
    py: Python<'_>,
    a: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray1<'_, f64>,
    lower: Option<PyReadonlyArray1<'_, f64>>,
    upper: Option<PyReadonlyArray1<'_, f64>>,
    tol: f64,
    max_iter: Option<usize>,
    start: Option<&PyLeastSquaresStart>,
) -> PyResult<PyBvlsResult> {
    let (m, n) = a.as_array().dim();
    let matrix = dense_rows(&a);
    let rhs = b.as_array().to_vec();
    let lower = lower.map_or_else(
        || vec![f64::NEG_INFINITY; n],
        |lower| lower.as_array().to_vec(),
    );
    let upper = upper.map_or_else(|| vec![f64::INFINITY; n], |upper| upper.as_array().to_vec());
    let options = BvlsOptions::default()
        .with_tol(tol)
        .with_max_iter(max_iter)
        .with_start(start.map(|start| start.0.clone()));
    crate::gil::release(py, || {
        core_lsq_linear_bvls(&matrix, &rhs, m, n, &lower, &upper, &options)
    })
    .map(PyBvlsResult)
    .map_err(linear_error)
}

/// Fit a linear model subject to nonnegative parameters.
///
/// The result is that of the exact minimizer for the given doubles, each number rounded
/// once; dependent columns give the minimizer of least norm. A given `max_iter` that
/// does not suffice raises `SolveError`.
/// `start` changes the work and not the minimum. A solve beyond a fixed limit of work, or
/// a result beyond the range of binary64, raises `SolveError`.
#[pyfunction]
#[pyo3(signature = (a, b, *, max_iter=None, start=None))]
fn nnls(
    py: Python<'_>,
    a: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray1<'_, f64>,
    max_iter: Option<usize>,
    start: Option<&PyLeastSquaresStart>,
) -> PyResult<PyNnlsResult> {
    let (m, n) = a.as_array().dim();
    let matrix = dense_rows(&a);
    let rhs = b.as_array().to_vec();
    let options = NnlsOptions::default()
        .with_max_iter(max_iter)
        .with_start(start.map(|start| start.0.clone()));
    crate::gil::release(py, || nnls_with_options(&matrix, &rhs, m, n, &options))
        .map(PyNnlsResult)
        .map_err(linear_error)
}

#[pyclass(module = "sidereon._sidereon", name = "QpOptions", frozen)]
struct PyQpOptions(QpOptions);

#[pymethods]
impl PyQpOptions {
    #[new]
    #[pyo3(signature = (*, tolerance=None, max_steps=None))]
    fn new(tolerance: Option<f64>, max_steps: Option<usize>) -> Self {
        let mut options = QpOptions::default();
        if let Some(tolerance) = tolerance {
            options = options.with_tolerance(tolerance);
        }
        if let Some(max_steps) = max_steps {
            options = options.with_max_steps(max_steps);
        }
        Self(options)
    }

    #[getter]
    fn tolerance(&self) -> f64 {
        self.0.tolerance
    }

    #[getter]
    fn max_steps(&self) -> usize {
        self.0.max_steps
    }
}

#[pyclass(module = "sidereon._sidereon", name = "QpConstraint", frozen, get_all)]
struct PyQpConstraint {
    kind: &'static str,
    index: usize,
}

impl TryFrom<QpConstraint> for PyQpConstraint {
    type Error = PyErr;

    fn try_from(value: QpConstraint) -> PyResult<Self> {
        let (kind, index) = match value {
            QpConstraint::Equality(index) => ("equality", index),
            QpConstraint::Inequality(index) => ("inequality", index),
            QpConstraint::LowerBound(index) => ("lower_bound", index),
            QpConstraint::UpperBound(index) => ("upper_bound", index),
            QpConstraint::FixedBound(index) => ("fixed_bound", index),
            _ => return Err(SolveError::new_err("unrecognized quadratic constraint")),
        };
        Ok(Self { kind, index })
    }
}

type ConstraintBlock<'py> = (PyReadonlyArray2<'py, f64>, PyReadonlyArray1<'py, f64>);

fn constraint_rows(
    block: ConstraintBlock<'_>,
    n: usize,
    argument: &'static str,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let (matrix, rhs) = block;
    if matrix.as_array().dim() != (rhs.as_array().len(), n) {
        return Err(qp_error(QpError::InvalidArgument {
            argument,
            reason: "expected one row of n finite entries per finite right-hand side",
        }));
    }
    Ok((dense_rows(&matrix), rhs.as_array().to_vec()))
}

fn qp_error(error: QpError) -> PyErr {
    let exception = match error {
        QpError::InvalidArgument { .. } => PyValueError::new_err(error.to_string()),
        _ => SolveError::new_err(error.to_string()),
    };
    match error {
        QpError::InvalidArgument { argument, reason } => {
            crate::binding_error(exception, "invalid_argument", |detail| {
                detail.set_item("argument", argument)?;
                detail.set_item("reason", reason)
            })
        }
        QpError::StepLimit { limit } => crate::binding_error(exception, "step_limit", |detail| {
            detail.set_item("limit", limit)
        }),
        QpError::Infeasible => crate::binding_error(exception, "infeasible", |_| Ok(())),
        QpError::Unbounded => crate::binding_error(exception, "unbounded", |_| Ok(())),
        QpError::NonConvex => crate::binding_error(exception, "non_convex", |_| Ok(())),
        QpError::SemidefiniteHessian => {
            crate::binding_error(exception, "semidefinite_hessian", |_| Ok(()))
        }
        QpError::Cycling => crate::binding_error(exception, "cycling", |_| Ok(())),
        QpError::NumericalFailure => {
            crate::binding_error(exception, "numerical_failure", |_| Ok(()))
        }
        _ => exception,
    }
}

/// Minimize a strictly convex quadratic objective with equalities, inequalities and bounds.
///
/// The solution, the objective and the multipliers are those of the exact minimizer for
/// the given doubles, each rounded once.
///
/// If the equalities, inequalities and bounds have no common point, the right-hand sides
/// of all equalities and inequalities are relaxed by `QpOptions.tolerance` (at least 0 and
/// below 1, 64 eps by default). An equality `a @ x = b` becomes `b - d <= a @ x <= b + d`,
/// and an inequality `a @ x >= b` becomes `a @ x >= b - d`, with
/// `d = tolerance * (abs(b) + max(abs(a)) + sum(abs(a) * m))`, where `m` is the least size
/// that the bounds of each variable admit. Bounds stay as they are, and the status is then
/// `"relaxed"`. A tolerance of zero refuses every contradiction. It changes no result of a
/// feasible problem.
///
/// Raises `SolveError`; its `detail["kind"]` is `"infeasible"`, `"unbounded"`,
/// `"non_convex"` or `"semidefinite_hessian"` for such a problem, `"step_limit"` after
/// `QpOptions.max_steps` changes of the active set (10000 by default), and
/// `"numerical_failure"` where a result is beyond the range of binary64 or the exact solve
/// exceeds a fixed limit of work, which takes one to two minutes. Invalid input raises
/// `ValueError`.
#[pyfunction]
#[pyo3(signature = (h, c, *, equalities=None, inequalities=None, lower=None, upper=None, options=None))]
#[allow(clippy::too_many_arguments)]
fn solve_dense_qp(
    py: Python<'_>,
    h: PyReadonlyArray2<'_, f64>,
    c: PyReadonlyArray1<'_, f64>,
    equalities: Option<ConstraintBlock<'_>>,
    inequalities: Option<ConstraintBlock<'_>>,
    lower: Option<PyReadonlyArray1<'_, f64>>,
    upper: Option<PyReadonlyArray1<'_, f64>>,
    options: Option<&PyQpOptions>,
) -> PyResult<PyQpResult> {
    let c = c.as_array().to_vec();
    let n = c.len();
    if h.as_array().dim() != (n, n) {
        return Err(qp_error(QpError::InvalidArgument {
            argument: "h",
            reason: "expected n times n finite entries",
        }));
    }
    let h = dense_rows(&h);
    let equalities = equalities
        .map(|block| constraint_rows(block, n, "eq"))
        .transpose()?;
    let inequalities = inequalities
        .map(|block| constraint_rows(block, n, "ineq"))
        .transpose()?;
    let lower = lower.map_or_else(
        || vec![f64::NEG_INFINITY; n],
        |lower| lower.as_array().to_vec(),
    );
    let upper = upper.map_or_else(|| vec![f64::INFINITY; n], |upper| upper.as_array().to_vec());
    let options = options.map_or_else(QpOptions::default, |options| options.0);
    crate::gil::release(py, || {
        core_solve_dense_qp(
            &h,
            &c,
            equalities
                .as_ref()
                .map(|(matrix, rhs)| (matrix.as_slice(), rhs.as_slice())),
            inequalities
                .as_ref()
                .map(|(matrix, rhs)| (matrix.as_slice(), rhs.as_slice())),
            &lower,
            &upper,
            &options,
        )
    })
    .map(PyQpResult)
    .map_err(qp_error)
}

#[pyclass(module = "sidereon._sidereon", name = "BvlsResult", frozen)]
struct PyBvlsResult(BvlsResult);

#[pymethods]
impl PyBvlsResult {
    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.0.x)
    }

    #[getter]
    fn fun<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.0.fun)
    }

    #[getter]
    fn active_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i8>> {
        PyArray1::from_slice(py, &self.0.active_mask)
    }

    #[getter]
    fn cost(&self) -> f64 {
        self.0.cost
    }

    #[getter]
    fn optimality(&self) -> f64 {
        self.0.optimality
    }

    #[getter]
    fn nit(&self) -> usize {
        self.0.nit
    }

    #[getter]
    fn factorizations(&self) -> usize {
        self.0.factorizations
    }

    #[getter]
    fn status(&self) -> u8 {
        self.0.status as u8
    }

    #[getter]
    fn success(&self) -> bool {
        self.0.success()
    }
}

#[pyclass(module = "sidereon._sidereon", name = "NnlsResult", frozen)]
struct PyNnlsResult(NnlsResult);

#[pymethods]
impl PyNnlsResult {
    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.0.x)
    }

    #[getter]
    fn active_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i8>> {
        PyArray1::from_slice(py, &self.0.active_mask)
    }

    #[getter]
    fn residual_norm(&self) -> f64 {
        self.0.residual_norm
    }

    #[getter]
    fn factorizations(&self) -> usize {
        self.0.factorizations
    }
}

#[pyclass(module = "sidereon._sidereon", name = "QpResult", frozen)]
struct PyQpResult(QpResult);

#[pymethods]
impl PyQpResult {
    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.0.x)
    }

    #[getter]
    fn equality_multipliers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.0.equality_multipliers)
    }

    #[getter]
    fn inequality_multipliers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.0.inequality_multipliers)
    }

    #[getter]
    fn lower_multipliers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.0.lower_multipliers)
    }

    #[getter]
    fn upper_multipliers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.0.upper_multipliers)
    }

    #[getter]
    fn objective(&self) -> f64 {
        self.0.objective
    }

    /// Changes of the active set, including those of attempts that had to be continued with
    /// exact decisions.
    #[getter]
    fn steps(&self) -> usize {
        self.0.steps
    }

    /// The constraints that hold as equations at the exact minimizer.
    #[getter]
    fn active_set(&self) -> PyResult<Vec<PyQpConstraint>> {
        self.0
            .active_set
            .iter()
            .copied()
            .map(TryInto::try_into)
            .collect()
    }

    /// `"optimal"`, or `"relaxed"` when the constraints have no common point and the result
    /// is optimal with all equalities and inequalities relaxed by `QpOptions.tolerance`.
    #[getter]
    fn status(&self) -> &'static str {
        match self.0.status {
            QpStatus::Optimal => "optimal",
            QpStatus::Relaxed => "relaxed",
            _ => "unknown",
        }
    }
}
