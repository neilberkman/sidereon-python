//! Comparison of an ephemeris source with positions from elsewhere.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::ephemeris::{
    compare_position_series as core_compare_position_series, InterpolationComparison,
    InterpolationDivergence, ReferenceState,
};

use crate::any_source::with_observables;
use crate::ephemeris::{observable_state_batch_error, parse_sat};

/// Epochs from which a comparison takes a millisecond.
const LONG_SERIES: usize = 200;

/// The position of a satellite at one epoch, to compare a source with.
///
/// `query_j2000_s` is in the time scale of the source, `position_ecef_m` in ECEF metres and
/// `clock_s` in seconds, `None` where the clock is unknown.
#[pyclass(
    module = "sidereon._sidereon",
    name = "ReferenceState",
    eq,
    frozen,
    get_all
)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyReferenceState {
    query_j2000_s: f64,
    position_ecef_m: [f64; 3],
    clock_s: Option<f64>,
}

#[pymethods]
impl PyReferenceState {
    #[new]
    #[pyo3(signature = (query_j2000_s, position_ecef_m, clock_s=None))]
    fn new(query_j2000_s: f64, position_ecef_m: [f64; 3], clock_s: Option<f64>) -> PyResult<Self> {
        for (name, finite) in [
            ("query_j2000_s", query_j2000_s.is_finite()),
            (
                "position_ecef_m",
                position_ecef_m.iter().all(|value| value.is_finite()),
            ),
            ("clock_s", clock_s.is_none_or(f64::is_finite)),
        ] {
            if !finite {
                return Err(PyValueError::new_err(format!("{name} must be finite")));
            }
        }
        Ok(Self {
            query_j2000_s,
            position_ecef_m,
            clock_s,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "ReferenceState(query_j2000_s={}, position_ecef_m={:?}, clock_s={:?})",
            self.query_j2000_s, self.position_ecef_m, self.clock_s
        )
    }
}

/// The difference between a source and the reference at one epoch, source minus reference.
#[pyclass(
    module = "sidereon._sidereon",
    name = "InterpolationDivergence",
    eq,
    frozen
)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyInterpolationDivergence(InterpolationDivergence);

#[pymethods]
impl PyInterpolationDivergence {
    #[getter]
    fn query_j2000_s(&self) -> f64 {
        self.0.query_j2000_s
    }

    #[getter]
    fn interpolated_position_m(&self) -> [f64; 3] {
        self.0.interpolated_position_m
    }

    #[getter]
    fn reference_position_m(&self) -> [f64; 3] {
        self.0.reference_position_m
    }

    #[getter]
    fn position_diff_m(&self) -> [f64; 3] {
        self.0.position_diff_m
    }

    /// The length of `position_diff_m`.
    #[getter]
    fn position_norm_m(&self) -> f64 {
        self.0.position_norm_m
    }

    #[getter]
    fn interpolated_clock_s(&self) -> Option<f64> {
        self.0.interpolated_clock_s
    }

    #[getter]
    fn reference_clock_s(&self) -> Option<f64> {
        self.0.reference_clock_s
    }

    /// `None` unless both clocks are known.
    #[getter]
    fn clock_diff_s(&self) -> Option<f64> {
        self.0.clock_diff_s
    }

    fn __repr__(&self) -> String {
        format!(
            "InterpolationDivergence(query_j2000_s={}, position_norm_m={}, clock_diff_s={:?})",
            self.0.query_j2000_s, self.0.position_norm_m, self.0.clock_diff_s
        )
    }
}

/// The differences between a source and a reference series.
#[pyclass(
    module = "sidereon._sidereon",
    name = "InterpolationComparison",
    eq,
    frozen
)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyInterpolationComparison(InterpolationComparison);

#[pymethods]
impl PyInterpolationComparison {
    /// One difference for each epoch, in the order of the reference.
    #[getter]
    fn per_epoch(&self) -> Vec<PyInterpolationDivergence> {
        self.0
            .per_epoch
            .iter()
            .copied()
            .map(PyInterpolationDivergence)
            .collect()
    }

    /// The longest position difference.
    #[getter]
    fn max_position_norm_m(&self) -> f64 {
        self.0.max_position_norm_m
    }

    /// The root mean square of the lengths of the position differences.
    #[getter]
    fn rms_position_norm_m(&self) -> f64 {
        self.0.rms_position_norm_m
    }

    /// The largest clock difference without its sign, `None` where no epoch has both clocks.
    #[getter]
    fn max_abs_clock_diff_s(&self) -> Option<f64> {
        self.0.max_abs_clock_diff_s
    }

    fn __repr__(&self) -> String {
        format!(
            "InterpolationComparison(epochs={}, max_position_norm_m={}, rms_position_norm_m={})",
            self.0.per_epoch.len(),
            self.0.max_position_norm_m,
            self.0.rms_position_norm_m
        )
    }
}

/// Compare the positions and clocks of a satellite from any ephemeris source with a series of
/// `ReferenceState`.
///
/// An epoch at which the source has no state ends the call with a `SolveError`, and so does
/// one before the first or after the last record of the satellite. To compare there, give a
/// source made with `with_extrapolate(True)`.
#[pyfunction]
fn compare_position_series(
    source: &Bound<'_, PyAny>,
    satellite: &str,
    reference: Vec<PyRef<'_, PyReferenceState>>,
) -> PyResult<PyInterpolationComparison> {
    let satellite = parse_sat(satellite)?;
    if reference.is_empty() {
        return Err(PyValueError::new_err("reference must not be empty"));
    }
    let reference: Vec<ReferenceState> = reference
        .iter()
        .map(|state| ReferenceState {
            query_j2000_s: state.query_j2000_s,
            position_ecef_m: state.position_ecef_m,
            clock_s: state.clock_s,
        })
        .collect();
    with_observables(source, reference.len() >= LONG_SERIES, |source| {
        core_compare_position_series(source.source, satellite, &reference)
    })?
    .map(PyInterpolationComparison)
    .map_err(observable_state_batch_error)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyReferenceState>()?;
    m.add_class::<PyInterpolationDivergence>()?;
    m.add_class::<PyInterpolationComparison>()?;
    m.add_function(wrap_pyfunction!(compare_position_series, m)?)?;
    Ok(())
}
