//! Screening of a catalog of state vectors at one epoch.

use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::astro::tca::{
    screen_catalog_pairs as core_screen_pairs, screen_state_vector_catalog as core_screen_states,
    CatalogScreeningOptions, CatalogScreeningResult, CatalogStateVector,
};

use crate::array_read::ReadArray;
use crate::conjunction::{PyCollisionProbability, PyPcMethod};
use crate::gil::detached_if;
use crate::marshal::{matrix3_from_array, FinitePolicy};

/// Pairs of a catalog that take about a millisecond.
const LONG_PAIRS: usize = 300_000;

/// One object of a catalog: its inertial state at the epoch of the catalog, the covariance
/// of its position in the same frame, a `(3, 3)` array in km^2, and its radius.
#[pyclass(module = "sidereon._sidereon", name = "CatalogStateVector", frozen)]
struct PyCatalogStateVector(CatalogStateVector);

#[pymethods]
impl PyCatalogStateVector {
    #[new]
    #[pyo3(signature = (position_km, velocity_km_s, covariance_km2, hard_body_radius_km, *, id=None))]
    fn new(
        position_km: [f64; 3],
        velocity_km_s: [f64; 3],
        covariance_km2: PyReadonlyArray2<'_, f64>,
        hard_body_radius_km: f64,
        id: Option<String>,
    ) -> PyResult<Self> {
        for (name, values) in [
            ("position_km", position_km),
            ("velocity_km_s", velocity_km_s),
        ] {
            if !values.iter().all(|value| value.is_finite()) {
                return Err(PyValueError::new_err(format!("{name} must be finite")));
            }
        }
        if !hard_body_radius_km.is_finite() || hard_body_radius_km < 0.0 {
            return Err(PyValueError::new_err(
                "hard_body_radius_km must be finite and not negative",
            ));
        }
        let covariance_km2 = matrix3_from_array(
            &covariance_km2,
            "covariance_km2",
            FinitePolicy::RequireFinite,
        )?;
        Ok(Self(CatalogStateVector {
            id,
            position_km,
            velocity_km_s,
            covariance_km2,
            hard_body_radius_km,
        }))
    }

    #[getter]
    fn id(&self) -> Option<&str> {
        self.0.id.as_deref()
    }

    #[getter]
    fn position_km(&self) -> [f64; 3] {
        self.0.position_km
    }

    #[getter]
    fn velocity_km_s(&self) -> [f64; 3] {
        self.0.velocity_km_s
    }

    #[getter]
    fn covariance_km2(&self) -> [[f64; 3]; 3] {
        self.0.covariance_km2
    }

    #[getter]
    fn hard_body_radius_km(&self) -> f64 {
        self.0.hard_body_radius_km
    }

    fn __repr__(&self) -> String {
        format!(
            "CatalogStateVector(id={:?}, position_km={:?})",
            self.0.id.as_deref().unwrap_or("None"),
            self.0.position_km
        )
    }
}

/// One pair of a catalog within the distance: the indices of its objects, their ids and
/// their distance. `probability` is `None` where the probability of collision could not be
/// computed, and `error` says why.
#[pyclass(module = "sidereon._sidereon", name = "CatalogScreeningResult", frozen)]
struct PyCatalogScreeningResult(CatalogScreeningResult);

#[pymethods]
impl PyCatalogScreeningResult {
    #[getter]
    fn first_index(&self) -> usize {
        self.0.candidate.i
    }

    #[getter]
    fn second_index(&self) -> usize {
        self.0.candidate.j
    }

    #[getter]
    fn first_id(&self) -> Option<&str> {
        self.0.candidate.id1.as_deref()
    }

    #[getter]
    fn second_id(&self) -> Option<&str> {
        self.0.candidate.id2.as_deref()
    }

    #[getter]
    fn miss_km(&self) -> f64 {
        self.0.candidate.miss_km
    }

    #[getter]
    fn probability(&self) -> Option<PyCollisionProbability> {
        self.0
            .collision
            .map(|collision| PyCollisionProbability::from_core(collision.probability))
    }

    #[getter]
    fn error(&self) -> Option<String> {
        self.0.error.as_ref().map(ToString::to_string)
    }

    fn __repr__(&self) -> String {
        format!(
            "CatalogScreeningResult(first_index={}, second_index={}, miss_km={:.6})",
            self.0.candidate.i, self.0.candidate.j, self.0.candidate.miss_km
        )
    }
}

fn check_distance(miss_threshold_km: f64) -> PyResult<()> {
    if miss_threshold_km.is_finite() && miss_threshold_km >= 0.0 {
        return Ok(());
    }
    Err(PyValueError::new_err(
        "miss_threshold_km must be finite and not negative",
    ))
}

fn pairs(objects: usize) -> usize {
    objects.saturating_mul(objects.saturating_sub(1)) / 2
}

/// The pairs of positions at one epoch that are at most `miss_threshold_km` apart.
///
/// `positions_km` is an `(n, 3)` array in one frame. The result lists `(first, second,
/// miss_km)` with the indices of each pair, in their order.
#[pyfunction]
fn screen_catalog_pairs(
    positions_km: PyReadonlyArray2<'_, f64>,
    miss_threshold_km: f64,
) -> PyResult<Vec<(usize, usize, f64)>> {
    check_distance(miss_threshold_km)?;
    if positions_km.shape()[1] != 3 {
        return Err(PyValueError::new_err("positions_km must have shape (n, 3)"));
    }
    let view = positions_km.read_array();
    if !view.iter().all(|value| value.is_finite()) {
        return Err(PyValueError::new_err("positions_km must be finite"));
    }
    let positions: Vec<[f64; 3]> = view
        .rows()
        .into_iter()
        .map(|row| [row[0], row[1], row[2]])
        .collect();
    Ok(detached_if(pairs(positions.len()) >= LONG_PAIRS, || {
        core_screen_pairs(&positions, miss_threshold_km)
    }))
}

/// The pairs of a catalog of `CatalogStateVector` at one epoch that are at most
/// `miss_threshold_km` apart, with their probability of collision.
///
/// The states and covariances of all objects are in one inertial frame. A pair with a
/// probability below `pc_threshold` is left out; one whose probability cannot be computed
/// stays, with its `error`, after the others. The most probable collision is first.
#[pyfunction]
#[pyo3(signature = (objects, *, miss_threshold_km=CatalogScreeningOptions::default().miss_threshold_km, pc_threshold=CatalogScreeningOptions::default().pc_threshold, method=PyPcMethod::default()), text_signature = "(objects, *, miss_threshold_km=50.0, pc_threshold=0.0, method=...)")]
fn screen_state_vector_catalog(
    objects: Vec<PyRef<'_, PyCatalogStateVector>>,
    miss_threshold_km: f64,
    pc_threshold: f64,
    method: PyPcMethod,
) -> PyResult<Vec<PyCatalogScreeningResult>> {
    check_distance(miss_threshold_km)?;
    if !(0.0..=1.0).contains(&pc_threshold) {
        return Err(PyValueError::new_err("pc_threshold must be from 0 to 1"));
    }
    let objects: Vec<_> = objects.iter().map(|object| object.0.clone()).collect();
    let mut options = CatalogScreeningOptions::default();
    options.miss_threshold_km = miss_threshold_km;
    options.pc_threshold = pc_threshold;
    options.method = method.into();
    let results = detached_if(pairs(objects.len()) >= LONG_PAIRS, || {
        core_screen_states(&objects, options)
    });
    Ok(results.into_iter().map(PyCatalogScreeningResult).collect())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCatalogStateVector>()?;
    m.add_class::<PyCatalogScreeningResult>()?;
    m.add_function(wrap_pyfunction!(screen_catalog_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(screen_state_vector_catalog, m)?)?;
    Ok(())
}
