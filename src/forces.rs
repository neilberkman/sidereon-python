//! Force-model acceleration binding.
//!
//! Thin marshaling over [`sidereon_core::astro::forces`]: builds a
//! [`CartesianState`] from a position (km) and velocity (km/s) and returns the
//! force model's acceleration (km/s^2) as a numpy `(3,)` array. No acceleration
//! formula lives here; the numbers are exactly what `sidereon-core` produces
//! (0-ULP against the core goldens).

use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::astro::forces::{
    DragForce, DragParameters, ForceModel, J2Gravity, SourcedDragForce, SpaceWeather,
    TwoBodyGravity,
};
use sidereon_core::astro::propagator::api::{IntegratorOptions, PropagationContext};
use sidereon_core::astro::propagator::decay::{
    estimate_decay as core_estimate_decay,
    estimate_decay_with_context as core_estimate_decay_with_context,
    estimate_decay_with_source as core_estimate_decay_with_source,
    estimate_decay_with_source_and_context as core_estimate_decay_with_source_and_context,
    DecayConfig, DecayError, DecayEstimate,
};
use sidereon_core::astro::state::CartesianState;

use crate::earth_orientation::PyPropagationContext;
use crate::force_models::{
    propagation_error, with_context, PyAccelerationPartials, PyForceParameter,
};
use crate::gil::PyErrExt;
use crate::propagation::{
    extract_explicit_integrator, extract_optional_force_model, PyForceModel, PyIntegrator,
};
use crate::relative::PyCartesianState;
use crate::space_weather::PySpaceWeatherTable;
use crate::variational::IntegrationMethodArgument;
use crate::{binding_error, np_array, SolveError};

fn acceleration<'py>(
    py: Python<'py>,
    force: &dyn ForceModel,
    position_km: [f64; 3],
    velocity_km_s: [f64; 3],
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let state = CartesianState::new(0.0, position_km, velocity_km_s);
    let accel = force
        .acceleration(&state, &PropagationContext::default())
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(np_array(py, &[accel.x, accel.y, accel.z]))
}

#[pyclass(module = "sidereon._sidereon", name = "SpaceWeather")]
#[derive(Clone, Copy)]
pub struct PySpaceWeather {
    inner: SpaceWeather,
}

impl PySpaceWeather {
    fn inner(&self) -> SpaceWeather {
        self.inner
    }
}

#[pymethods]
impl PySpaceWeather {
    #[new]
    #[pyo3(signature = (
        f107=SpaceWeather::default().f107,
        f107a=SpaceWeather::default().f107a,
        ap=SpaceWeather::default().ap,
    ))]
    fn new(f107: f64, f107a: f64, ap: f64) -> Self {
        Self {
            inner: SpaceWeather { f107, f107a, ap },
        }
    }

    #[getter]
    fn f107(&self) -> f64 {
        self.inner.f107
    }

    #[getter]
    fn f107a(&self) -> f64 {
        self.inner.f107a
    }

    #[getter]
    fn ap(&self) -> f64 {
        self.inner.ap
    }

    fn __repr__(&self) -> String {
        format!(
            "SpaceWeather(f107={}, f107a={}, ap={})",
            self.inner.f107, self.inner.f107a, self.inner.ap
        )
    }
}

impl From<SpaceWeather> for PySpaceWeather {
    fn from(inner: SpaceWeather) -> Self {
        Self { inner }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "DragParameters")]
#[derive(Clone, Copy)]
pub struct PyDragParameters {
    pub(crate) inner: DragParameters,
}

impl PyDragParameters {
    pub(crate) fn inner(&self) -> DragParameters {
        self.inner
    }

    fn sw(space_weather: Option<&PySpaceWeather>) -> SpaceWeather {
        space_weather.map(PySpaceWeather::inner).unwrap_or_default()
    }
}

#[pymethods]
impl PyDragParameters {
    /// Return estimable parameters in model order.
    fn parameters(&self) -> Vec<PyForceParameter> {
        self.inner
            .to_force()
            .parameters()
            .into_iter()
            .map(PyForceParameter)
            .collect()
    }

    /// Return the number of estimable parameters.
    fn parameter_count(&self) -> usize {
        self.inner.to_force().parameter_count()
    }

    /// Evaluate acceleration in kilometres per square second.
    #[pyo3(signature = (state, context=None))]
    fn acceleration(
        &self,
        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<[f64; 3]> {
        with_context(context, |ctx| {
            self.inner.to_force().acceleration(state.inner(), ctx)
        })
        .map(Into::into)
        .map_err(propagation_error)
    }

    /// Evaluate acceleration with replacement parameter values.
    #[pyo3(signature = (parameters, state, context=None))]
    fn acceleration_with_parameters(
        &self,
        parameters: Vec<f64>,
        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<[f64; 3]> {
        with_context(context, |ctx| {
            self.inner
                .to_force()
                .acceleration_with_parameters(&parameters, state.inner(), ctx)
        })
        .map(Into::into)
        .map_err(propagation_error)
    }

    /// Evaluate position and velocity derivatives at the supplied parameter values.
    #[pyo3(signature = (parameters, state, context=None))]
    fn acceleration_partials(
        &self,
        parameters: Vec<f64>,
        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<PyAccelerationPartials> {
        with_context(context, |ctx| {
            self.inner
                .to_force()
                .acceleration_partials(&parameters, state.inner(), ctx)
        })
        .map(PyAccelerationPartials)
        .map_err(propagation_error)
    }

    /// Evaluate one acceleration derivative per parameter in model order.
    #[pyo3(signature = (parameters, state, context=None))]
    fn parameter_partials(
        &self,
        parameters: Vec<f64>,
        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<Vec<[f64; 3]>> {
        with_context(context, |ctx| {
            self.inner
                .to_force()
                .parameter_partials(&parameters, state.inner(), ctx)
        })
        .map(|partials| partials.into_iter().map(Into::into).collect())
        .map_err(propagation_error)
    }

    #[staticmethod]
    #[pyo3(signature = (cd, area_m2, mass_kg, space_weather=None, cutoff_altitude_km=DragForce::DEFAULT_REENTRY_ALTITUDE_KM), text_signature = "(cd, area_m2, mass_kg, space_weather=None, cutoff_altitude_km=100.0)")]
    fn from_area_mass(
        cd: f64,
        area_m2: f64,
        mass_kg: f64,
        space_weather: Option<&PySpaceWeather>,
        cutoff_altitude_km: f64,
    ) -> PyResult<Self> {
        DragParameters::from_area_mass(
            cd,
            area_m2,
            mass_kg,
            Self::sw(space_weather),
            cutoff_altitude_km,
        )
        .map(|inner| Self { inner })
        .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    #[staticmethod]
    #[pyo3(signature = (bc_factor_m2_kg, space_weather=None, cutoff_altitude_km=DragForce::DEFAULT_REENTRY_ALTITUDE_KM), text_signature = "(bc_factor_m2_kg, space_weather=None, cutoff_altitude_km=100.0)")]
    fn from_bc_factor_m2_kg(
        bc_factor_m2_kg: f64,
        space_weather: Option<&PySpaceWeather>,
        cutoff_altitude_km: f64,
    ) -> PyResult<Self> {
        DragParameters::from_bc_factor_m2_kg(
            bc_factor_m2_kg,
            Self::sw(space_weather),
            cutoff_altitude_km,
        )
        .map(|inner| Self { inner })
        .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    #[staticmethod]
    #[pyo3(signature = (bc_kg_m2, space_weather=None, cutoff_altitude_km=DragForce::DEFAULT_REENTRY_ALTITUDE_KM), text_signature = "(bc_kg_m2, space_weather=None, cutoff_altitude_km=100.0)")]
    fn from_ballistic_coefficient(
        bc_kg_m2: f64,
        space_weather: Option<&PySpaceWeather>,
        cutoff_altitude_km: f64,
    ) -> PyResult<Self> {
        DragParameters::from_ballistic_coefficient(
            bc_kg_m2,
            Self::sw(space_weather),
            cutoff_altitude_km,
        )
        .map(|inner| Self { inner })
        .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    #[allow(clippy::wrong_self_convention)] // Public Python API keeps to_force while the Rust wrapper is Copy.
    fn to_force(&self) -> PyDragForce {
        PyDragForce {
            inner: self.inner.to_force(),
        }
    }

    #[getter]
    fn bc_factor_m2_kg(&self) -> f64 {
        self.inner.bc_factor_m2_kg()
    }

    #[getter]
    fn space_weather(&self) -> PySpaceWeather {
        self.inner.space_weather().into()
    }

    #[getter]
    fn cutoff_altitude_km(&self) -> f64 {
        self.inner.cutoff_altitude_km()
    }

    fn __repr__(&self) -> String {
        format!(
            "DragParameters(bc_factor_m2_kg={}, cutoff_altitude_km={})",
            self.inner.bc_factor_m2_kg(),
            self.inner.cutoff_altitude_km()
        )
    }
}

#[pyclass(module = "sidereon._sidereon", name = "DragForce")]
#[derive(Clone, Copy)]
pub struct PyDragForce {
    pub(crate) inner: DragForce,
}

impl PyDragForce {
    fn sw(space_weather: Option<&PySpaceWeather>) -> SpaceWeather {
        space_weather.map(PySpaceWeather::inner).unwrap_or_default()
    }
}

#[pymethods]
impl PyDragForce {
    /// Return estimable parameters in model order.
    fn parameters(&self) -> Vec<PyForceParameter> {
        self.inner
            .parameters()
            .into_iter()
            .map(PyForceParameter)
            .collect()
    }

    /// Return the number of estimable parameters.
    fn parameter_count(&self) -> usize {
        self.inner.parameter_count()
    }

    /// Evaluate acceleration in kilometres per square second.
    #[pyo3(signature = (state, context=None))]
    fn acceleration(
        &self,
        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<[f64; 3]> {
        with_context(context, |ctx| self.inner.acceleration(state.inner(), ctx))
            .map(Into::into)
            .map_err(propagation_error)
    }

    /// Evaluate acceleration with replacement parameter values.
    #[pyo3(signature = (parameters, state, context=None))]
    fn acceleration_with_parameters(
        &self,
        parameters: Vec<f64>,
        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<[f64; 3]> {
        with_context(context, |ctx| {
            self.inner
                .acceleration_with_parameters(&parameters, state.inner(), ctx)
        })
        .map(Into::into)
        .map_err(propagation_error)
    }

    /// Evaluate position and velocity derivatives at the supplied parameter values.
    #[pyo3(signature = (parameters, state, context=None))]
    fn acceleration_partials(
        &self,
        parameters: Vec<f64>,
        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<PyAccelerationPartials> {
        with_context(context, |ctx| {
            self.inner
                .acceleration_partials(&parameters, state.inner(), ctx)
        })
        .map(PyAccelerationPartials)
        .map_err(propagation_error)
    }

    /// Evaluate one acceleration derivative per parameter in model order.
    #[pyo3(signature = (parameters, state, context=None))]
    fn parameter_partials(
        &self,
        parameters: Vec<f64>,
        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<Vec<[f64; 3]>> {
        with_context(context, |ctx| {
            self.inner
                .parameter_partials(&parameters, state.inner(), ctx)
        })
        .map(|partials| partials.into_iter().map(Into::into).collect())
        .map_err(propagation_error)
    }

    #[staticmethod]
    #[pyo3(signature = (cd, area_m2, mass_kg, space_weather=None, cutoff_altitude_km=DragForce::DEFAULT_REENTRY_ALTITUDE_KM), text_signature = "(cd, area_m2, mass_kg, space_weather=None, cutoff_altitude_km=100.0)")]
    fn from_area_mass(
        cd: f64,
        area_m2: f64,
        mass_kg: f64,
        space_weather: Option<&PySpaceWeather>,
        cutoff_altitude_km: f64,
    ) -> PyResult<Self> {
        DragForce::from_area_mass(
            cd,
            area_m2,
            mass_kg,
            Self::sw(space_weather),
            cutoff_altitude_km,
        )
        .map(|inner| Self { inner })
        .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    #[staticmethod]
    #[pyo3(signature = (bc_factor_m2_kg, space_weather=None, cutoff_altitude_km=DragForce::DEFAULT_REENTRY_ALTITUDE_KM), text_signature = "(bc_factor_m2_kg, space_weather=None, cutoff_altitude_km=100.0)")]
    fn from_bc_factor_m2_kg(
        bc_factor_m2_kg: f64,
        space_weather: Option<&PySpaceWeather>,
        cutoff_altitude_km: f64,
    ) -> PyResult<Self> {
        DragForce::from_bc_factor_m2_kg(
            bc_factor_m2_kg,
            Self::sw(space_weather),
            cutoff_altitude_km,
        )
        .map(|inner| Self { inner })
        .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    #[staticmethod]
    #[pyo3(signature = (bc_kg_m2, space_weather=None, cutoff_altitude_km=DragForce::DEFAULT_REENTRY_ALTITUDE_KM), text_signature = "(bc_kg_m2, space_weather=None, cutoff_altitude_km=100.0)")]
    fn from_ballistic_coefficient(
        bc_kg_m2: f64,
        space_weather: Option<&PySpaceWeather>,
        cutoff_altitude_km: f64,
    ) -> PyResult<Self> {
        DragForce::from_ballistic_coefficient(bc_kg_m2, Self::sw(space_weather), cutoff_altitude_km)
            .map(|inner| Self { inner })
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    #[getter]
    fn bc_factor_m2_kg(&self) -> f64 {
        self.inner.bc_factor_m2_kg()
    }

    #[getter]
    fn space_weather(&self) -> PySpaceWeather {
        self.inner.space_weather().into()
    }

    #[getter]
    fn cutoff_altitude_km(&self) -> f64 {
        self.inner.cutoff_altitude_km()
    }

    fn __repr__(&self) -> String {
        format!(
            "DragForce(bc_factor_m2_kg={}, cutoff_altitude_km={})",
            self.inner.bc_factor_m2_kg(),
            self.inner.cutoff_altitude_km()
        )
    }
}

#[pyclass(module = "sidereon._sidereon", name = "SourcedDragForce")]
pub struct PySourcedDragForce {
    pub(crate) inner: SourcedDragForce,
}

#[pymethods]
impl PySourcedDragForce {
    /// Return estimable parameters in model order.
    fn parameters(&self) -> Vec<PyForceParameter> {
        self.inner
            .parameters()
            .into_iter()
            .map(PyForceParameter)
            .collect()
    }

    /// Return the number of estimable parameters.
    fn parameter_count(&self) -> usize {
        self.inner.parameter_count()
    }

    /// Evaluate acceleration with replacement parameter values.
    #[pyo3(signature = (parameters, state, context=None))]
    fn acceleration_with_parameters(
        &self,
        parameters: Vec<f64>,
        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<[f64; 3]> {
        with_context(context, |ctx| {
            self.inner
                .acceleration_with_parameters(&parameters, state.inner(), ctx)
        })
        .map(Into::into)
        .map_err(propagation_error)
    }

    /// Evaluate position and velocity derivatives at the supplied parameter values.
    #[pyo3(signature = (parameters, state, context=None))]
    fn acceleration_partials(
        &self,
        parameters: Vec<f64>,
        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<PyAccelerationPartials> {
        with_context(context, |ctx| {
            self.inner
                .acceleration_partials(&parameters, state.inner(), ctx)
        })
        .map(PyAccelerationPartials)
        .map_err(propagation_error)
    }

    /// Evaluate one acceleration derivative per parameter in model order.
    #[pyo3(signature = (parameters, state, context=None))]
    fn parameter_partials(
        &self,
        parameters: Vec<f64>,
        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<Vec<[f64; 3]>> {
        with_context(context, |ctx| {
            self.inner
                .parameter_partials(&parameters, state.inner(), ctx)
        })
        .map(|partials| partials.into_iter().map(Into::into).collect())
        .map_err(propagation_error)
    }

    #[new]
    fn new(drag: &PyDragParameters, space_weather_table: &PySpaceWeatherTable) -> Self {
        Self {
            inner: SourcedDragForce::new(drag.inner(), space_weather_table.source()),
        }
    }

    #[getter]
    fn bc_factor_m2_kg(&self) -> f64 {
        self.inner.bc_factor_m2_kg()
    }

    #[getter]
    fn cutoff_altitude_km(&self) -> f64 {
        self.inner.cutoff_altitude_km()
    }

    fn acceleration<'py>(
        &self,
        py: Python<'py>,
        epoch_tdb_seconds: f64,
        position_km: [f64; 3],
        velocity_km_s: [f64; 3],
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let state = CartesianState::new(epoch_tdb_seconds, position_km, velocity_km_s);
        let accel = self
            .inner
            .acceleration(&state, &PropagationContext::default())
            .map_err(|err| {
                let exception = PyValueError::new_err(err.to_string());
                crate::force_models::propagation_error_detail(err, exception)
            })?;
        Ok(np_array(py, &[accel.x, accel.y, accel.z]))
    }

    fn __repr__(&self) -> String {
        format!(
            "SourcedDragForce(bc_factor_m2_kg={}, cutoff_altitude_km={})",
            self.inner.bc_factor_m2_kg(),
            self.inner.cutoff_altitude_km()
        )
    }
}

#[pyclass(module = "sidereon._sidereon", name = "DecayEstimate")]
pub struct PyDecayEstimate {
    inner: DecayEstimate,
}

#[pymethods]
impl PyDecayEstimate {
    #[getter]
    fn time_to_decay_s(&self) -> f64 {
        self.inner.time_to_decay_s
    }

    #[getter]
    fn epoch_tdb_seconds(&self) -> f64 {
        self.inner.reentry_state.epoch_tdb_seconds
    }

    #[getter]
    fn reentry_position_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.reentry_state.position_array())
    }

    #[getter]
    fn reentry_velocity_km_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.reentry_state.velocity_array())
    }

    #[getter]
    fn reentry_altitude_km(&self) -> f64 {
        self.inner.reentry_altitude_km
    }

    fn __repr__(&self) -> String {
        format!(
            "DecayEstimate(time_to_decay_s={}, reentry_altitude_km={})",
            self.inner.time_to_decay_s, self.inner.reentry_altitude_km
        )
    }
}

/// Two-body (point-mass Earth gravity) acceleration in km/s^2.
///
/// `position_km` is the ECI position (km); `velocity_km_s` is accepted for a
/// uniform force-model signature but does not affect the conservative two-body
/// term. Returns a numpy `(3,)` array. Raises `ValueError` on a zero position.
#[pyfunction]
fn force_twobody_acceleration<'py>(
    py: Python<'py>,
    position_km: [f64; 3],
    velocity_km_s: [f64; 3],
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    acceleration(py, &TwoBodyGravity::default(), position_km, velocity_km_s)
}

/// J2 oblateness perturbing acceleration in km/s^2.
///
/// `position_km` is the ECI position (km); `velocity_km_s` is accepted for a
/// uniform force-model signature but does not affect the J2 term. Returns a
/// numpy `(3,)` array. Raises `ValueError` on a zero position.
#[pyfunction]
fn force_j2_acceleration<'py>(
    py: Python<'py>,
    position_km: [f64; 3],
    velocity_km_s: [f64; 3],
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    acceleration(py, &J2Gravity::default(), position_km, velocity_km_s)
}

#[pyfunction]
fn force_drag_acceleration<'py>(
    py: Python<'py>,
    drag: &PyDragForce,
    epoch_tdb_seconds: f64,
    position_km: [f64; 3],
    velocity_km_s: [f64; 3],
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let state = CartesianState::new(epoch_tdb_seconds, position_km, velocity_km_s);
    let accel = drag
        .inner
        .acceleration(&state, &PropagationContext::default())
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(np_array(py, &[accel.x, accel.y, accel.z]))
}

/// Estimate the reentry time of a decaying orbit under drag.
///
/// `force_model` and `mu_km3_s2` select the gravity under the drag. With
/// `integrator` omitted the core's automatic method runs (adaptive
/// Dormand-Prince 8(5,3)); an explicit `integrator` runs that integrator with
/// the given tolerances and steps unless `method` names another. Invalid
/// settings raise `ValueError` with the typed core detail.
#[pyfunction]
#[pyo3(signature = (
    epoch_tdb_seconds,
    position_km,
    velocity_km_s,
    drag,
    *,
    reentry_altitude_km=DecayConfig::DEFAULT_REENTRY_ALTITUDE_KM,
    scan_step_s=DecayConfig::DEFAULT_SCAN_STEP_S,
    crossing_tolerance_s=DecayConfig::DEFAULT_CROSSING_TOLERANCE_S,
    max_duration_s=DecayConfig::DEFAULT_MAX_DURATION_S,
    max_scan_samples=DecayConfig::DEFAULT_MAX_SCAN_SAMPLES,
    force_model=None,
    mu_km3_s2=None,
    integrator=None,
    method=IntegrationMethodArgument::Omitted,
    abs_tol=sidereon_core::astro::propagator::api::IntegratorOptions::default().abs_tol,
    rel_tol=sidereon_core::astro::propagator::api::IntegratorOptions::default().rel_tol,
    initial_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().initial_step,
    min_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().min_step,
    max_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().max_step,
    max_steps=sidereon_core::astro::propagator::api::IntegratorOptions::default().max_steps,
    dense_output=sidereon_core::astro::propagator::api::IntegratorOptions::default().dense_output,
    space_weather_table=None,
), text_signature = "(epoch_tdb_seconds, position_km, velocity_km_s, drag, *, reentry_altitude_km=100.0, scan_step_s=60.0, crossing_tolerance_s=1.0, max_duration_s=12000000.0, max_scan_samples=200000, force_model=None, mu_km3_s2=None, integrator=None, method=..., abs_tol=1.0e-9, rel_tol=1.0e-12, initial_step_s=60.0, min_step_s=1.0e-6, max_step_s=3600.0, max_steps=1000000, dense_output=False, space_weather_table=None)")]
#[allow(clippy::too_many_arguments)]
fn estimate_decay(
    py: Python<'_>,
    epoch_tdb_seconds: f64,
    position_km: [f64; 3],
    velocity_km_s: [f64; 3],
    drag: &PyDragParameters,
    reentry_altitude_km: f64,
    scan_step_s: f64,
    crossing_tolerance_s: f64,
    max_duration_s: f64,
    max_scan_samples: u32,
    #[pyo3(from_py_with = extract_optional_force_model)] force_model: Option<PyForceModel>,
    mu_km3_s2: Option<f64>,
    #[pyo3(from_py_with = extract_explicit_integrator)] integrator: Option<PyIntegrator>,
    #[pyo3(from_py_with = IntegrationMethodArgument::extract)] method: IntegrationMethodArgument,
    abs_tol: f64,
    rel_tol: f64,
    initial_step_s: f64,
    min_step_s: f64,
    max_step_s: f64,
    max_steps: u32,
    dense_output: bool,
    space_weather_table: Option<&PySpaceWeatherTable>,
) -> PyResult<PyDecayEstimate> {
    let initial = CartesianState::new(epoch_tdb_seconds, position_km, velocity_km_s);
    let config = decay_config(
        drag,
        reentry_altitude_km,
        scan_step_s,
        crossing_tolerance_s,
        max_duration_s,
        max_scan_samples,
        force_model,
    )
    .with_mu_km3_s2(mu_km3_s2)
    .with_integrator(integrator.unwrap_or(PyIntegrator::DP54).into())
    .with_options(decay_integrator_options(
        integrator.is_some(),
        method,
        abs_tol,
        rel_tol,
        initial_step_s,
        min_step_s,
        max_step_s,
        max_steps,
        dense_output,
    ));
    if let Some(table) = space_weather_table {
        let source = table.source();
        crate::gil::release(py, move || {
            core_estimate_decay_with_source(initial, &config, &source)
        })
        .map(|inner| PyDecayEstimate { inner })
        .map_err(decay_value_error)
    } else {
        crate::gil::release(py, move || core_estimate_decay(initial, &config))
            .map(|inner| PyDecayEstimate { inner })
            .map_err(decay_value_error)
    }
}

fn decay_config(
    drag: &PyDragParameters,
    reentry_altitude_km: f64,
    scan_step_s: f64,
    crossing_tolerance_s: f64,
    max_duration_s: f64,
    max_scan_samples: u32,
    force_model: Option<PyForceModel>,
) -> DecayConfig {
    let config = DecayConfig::new(drag.inner())
        .with_reentry_altitude_km(reentry_altitude_km)
        .with_scan_step_s(scan_step_s)
        .with_crossing_tolerance_s(crossing_tolerance_s)
        .with_max_duration_s(max_duration_s)
        .with_max_scan_samples(max_scan_samples);
    match force_model {
        Some(model) => config.with_force_model(model.to_core()),
        None => config,
    }
}

/// Integrator controls for a decay run. With `integrator` omitted the core's
/// automatic method runs, as `DecayConfig::new` selects; an explicit integrator
/// runs that integrator unless `method` names another.
#[allow(clippy::too_many_arguments)]
fn decay_integrator_options(
    explicit_integrator: bool,
    method: IntegrationMethodArgument,
    abs_tol: f64,
    rel_tol: f64,
    initial_step_s: f64,
    min_step_s: f64,
    max_step_s: f64,
    max_steps: u32,
    dense_output: bool,
) -> IntegratorOptions {
    IntegratorOptions::default()
        .with_method(method.resolve(explicit_integrator))
        .with_abs_tol(abs_tol)
        .with_rel_tol(rel_tol)
        .with_initial_step(initial_step_s)
        .with_min_step(min_step_s)
        .with_max_step(max_step_s)
        .with_max_steps(max_steps)
        .with_dense_output(dense_output)
}

fn decay_error(error: DecayError) -> PyErr {
    let exception = SolveError::new_err(error.to_string());
    decay_error_detail(error, exception)
}

fn decay_value_error(error: DecayError) -> PyErr {
    let exception = PyValueError::new_err(error.to_string());
    decay_error_detail(error, exception)
}

fn decay_error_detail(error: DecayError, exception: PyErr) -> PyErr {
    match error {
        DecayError::Propagation(source) => binding_error(exception, "propagation", |detail| {
            detail.set_item(
                "source",
                propagation_error(source)
                    .exception(detail.py())
                    .getattr("detail")?,
            )
        }),
        DecayError::InvalidConfig(field) => binding_error(exception, "invalid_config", |detail| {
            detail.set_item("field", field)
        }),
        DecayError::NoDecayWithinHorizon { horizon_s } => {
            binding_error(exception, "no_decay_within_horizon", |detail| {
                detail.set_item("horizon_s", horizon_s)
            })
        }
        DecayError::ScanBudgetExhausted { samples, scanned_s } => {
            binding_error(exception, "scan_budget_exhausted", |detail| {
                detail.set_item("samples", samples)?;
                detail.set_item("scanned_s", scanned_s)
            })
        }
    }
}

/// Estimate reentry time using an explicit propagation context.
#[pyfunction]
#[pyo3(signature = (
    epoch_tdb_seconds,
    position_km,
    velocity_km_s,
    drag,

    context,
    *,
    reentry_altitude_km=DecayConfig::DEFAULT_REENTRY_ALTITUDE_KM,
    scan_step_s=DecayConfig::DEFAULT_SCAN_STEP_S,
    crossing_tolerance_s=DecayConfig::DEFAULT_CROSSING_TOLERANCE_S,
    max_duration_s=DecayConfig::DEFAULT_MAX_DURATION_S,
    max_scan_samples=DecayConfig::DEFAULT_MAX_SCAN_SAMPLES,
    force_model=None,
    mu_km3_s2=None,
    integrator=None,
    method=IntegrationMethodArgument::Omitted,
    abs_tol=sidereon_core::astro::propagator::api::IntegratorOptions::default().abs_tol,
    rel_tol=sidereon_core::astro::propagator::api::IntegratorOptions::default().rel_tol,
    initial_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().initial_step,
    min_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().min_step,
    max_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().max_step,
    max_steps=sidereon_core::astro::propagator::api::IntegratorOptions::default().max_steps,
    dense_output=sidereon_core::astro::propagator::api::IntegratorOptions::default().dense_output,
), text_signature = "(epoch_tdb_seconds, position_km, velocity_km_s, drag, context, *, reentry_altitude_km=100.0, scan_step_s=60.0, crossing_tolerance_s=1.0, max_duration_s=12000000.0, max_scan_samples=200000, force_model=None, mu_km3_s2=None, integrator=None, method=..., abs_tol=1.0e-9, rel_tol=1.0e-12, initial_step_s=60.0, min_step_s=1.0e-6, max_step_s=3600.0, max_steps=1000000, dense_output=False)")]
#[allow(clippy::too_many_arguments)]
fn estimate_decay_with_context(
    py: Python<'_>,
    epoch_tdb_seconds: f64,
    position_km: [f64; 3],
    velocity_km_s: [f64; 3],
    drag: &PyDragParameters,
    context: &PyPropagationContext,
    reentry_altitude_km: f64,
    scan_step_s: f64,
    crossing_tolerance_s: f64,
    max_duration_s: f64,
    max_scan_samples: u32,
    #[pyo3(from_py_with = extract_optional_force_model)] force_model: Option<PyForceModel>,
    mu_km3_s2: Option<f64>,
    #[pyo3(from_py_with = extract_explicit_integrator)] integrator: Option<PyIntegrator>,
    #[pyo3(from_py_with = IntegrationMethodArgument::extract)] method: IntegrationMethodArgument,
    abs_tol: f64,
    rel_tol: f64,
    initial_step_s: f64,
    min_step_s: f64,
    max_step_s: f64,
    max_steps: u32,
    dense_output: bool,
) -> PyResult<PyDecayEstimate> {
    let initial = CartesianState::new(epoch_tdb_seconds, position_km, velocity_km_s);
    let config = decay_config(
        drag,
        reentry_altitude_km,
        scan_step_s,
        crossing_tolerance_s,
        max_duration_s,
        max_scan_samples,
        force_model,
    )
    .with_mu_km3_s2(mu_km3_s2)
    .with_integrator(integrator.unwrap_or(PyIntegrator::DP54).into())
    .with_options(decay_integrator_options(
        integrator.is_some(),
        method,
        abs_tol,
        rel_tol,
        initial_step_s,
        min_step_s,
        max_step_s,
        max_steps,
        dense_output,
    ));

    let context = &context.inner;
    crate::gil::release(py, move || {
        core_estimate_decay_with_context(initial, &config, context)
    })
    .map(|inner| PyDecayEstimate { inner })
    .map_err(decay_error)
}

/// Estimate reentry time using an explicit propagation context and per-epoch space weather.
#[pyfunction]
#[pyo3(signature = (
    epoch_tdb_seconds,
    position_km,
    velocity_km_s,
    drag,
    source,
    context,
    *,
    reentry_altitude_km=DecayConfig::DEFAULT_REENTRY_ALTITUDE_KM,
    scan_step_s=DecayConfig::DEFAULT_SCAN_STEP_S,
    crossing_tolerance_s=DecayConfig::DEFAULT_CROSSING_TOLERANCE_S,
    max_duration_s=DecayConfig::DEFAULT_MAX_DURATION_S,
    max_scan_samples=DecayConfig::DEFAULT_MAX_SCAN_SAMPLES,
    force_model=None,
    mu_km3_s2=None,
    integrator=None,
    method=IntegrationMethodArgument::Omitted,
    abs_tol=sidereon_core::astro::propagator::api::IntegratorOptions::default().abs_tol,
    rel_tol=sidereon_core::astro::propagator::api::IntegratorOptions::default().rel_tol,
    initial_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().initial_step,
    min_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().min_step,
    max_step_s=sidereon_core::astro::propagator::api::IntegratorOptions::default().max_step,
    max_steps=sidereon_core::astro::propagator::api::IntegratorOptions::default().max_steps,
    dense_output=sidereon_core::astro::propagator::api::IntegratorOptions::default().dense_output,
), text_signature = "(epoch_tdb_seconds, position_km, velocity_km_s, drag, source, context, *, reentry_altitude_km=100.0, scan_step_s=60.0, crossing_tolerance_s=1.0, max_duration_s=12000000.0, max_scan_samples=200000, force_model=None, mu_km3_s2=None, integrator=None, method=..., abs_tol=1.0e-9, rel_tol=1.0e-12, initial_step_s=60.0, min_step_s=1.0e-6, max_step_s=3600.0, max_steps=1000000, dense_output=False)")]
#[allow(clippy::too_many_arguments)]
fn estimate_decay_with_source_and_context(
    py: Python<'_>,
    epoch_tdb_seconds: f64,
    position_km: [f64; 3],
    velocity_km_s: [f64; 3],
    drag: &PyDragParameters,
    source: &PySpaceWeatherTable,
    context: &PyPropagationContext,
    reentry_altitude_km: f64,
    scan_step_s: f64,
    crossing_tolerance_s: f64,
    max_duration_s: f64,
    max_scan_samples: u32,
    #[pyo3(from_py_with = extract_optional_force_model)] force_model: Option<PyForceModel>,
    mu_km3_s2: Option<f64>,
    #[pyo3(from_py_with = extract_explicit_integrator)] integrator: Option<PyIntegrator>,
    #[pyo3(from_py_with = IntegrationMethodArgument::extract)] method: IntegrationMethodArgument,
    abs_tol: f64,
    rel_tol: f64,
    initial_step_s: f64,
    min_step_s: f64,
    max_step_s: f64,
    max_steps: u32,
    dense_output: bool,
) -> PyResult<PyDecayEstimate> {
    let initial = CartesianState::new(epoch_tdb_seconds, position_km, velocity_km_s);
    let config = decay_config(
        drag,
        reentry_altitude_km,
        scan_step_s,
        crossing_tolerance_s,
        max_duration_s,
        max_scan_samples,
        force_model,
    )
    .with_mu_km3_s2(mu_km3_s2)
    .with_integrator(integrator.unwrap_or(PyIntegrator::DP54).into())
    .with_options(decay_integrator_options(
        integrator.is_some(),
        method,
        abs_tol,
        rel_tol,
        initial_step_s,
        min_step_s,
        max_step_s,
        max_steps,
        dense_output,
    ));
    let weather = source.source();
    let context = &context.inner;
    crate::gil::release(py, move || {
        core_estimate_decay_with_source_and_context(initial, &config, &weather, context)
    })
    .map(|inner| PyDecayEstimate { inner })
    .map_err(decay_error)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySpaceWeather>()?;
    m.add_class::<PyDragParameters>()?;
    m.add_class::<PyDragForce>()?;
    m.add_class::<PySourcedDragForce>()?;
    m.add_class::<PyDecayEstimate>()?;
    m.add_function(wrap_pyfunction!(force_twobody_acceleration, m)?)?;
    m.add_function(wrap_pyfunction!(force_j2_acceleration, m)?)?;
    m.add_function(wrap_pyfunction!(force_drag_acceleration, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_decay, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_decay_with_context, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_decay_with_source_and_context, m)?)?;

    Ok(())
}
