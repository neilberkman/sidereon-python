//! Zonal, third-body, tidal and relativistic forces as objects of their own, the
//! derivative of a state and difference quotients of an acceleration.

use std::sync::{Arc, Mutex, PoisonError};

use nalgebra::Vector3;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use sidereon_core::astro::error::PropagationError;
use sidereon_core::astro::forces::{
    self, ForceModel, SchwarzschildRelativity, SolidEarthPoleTideGravity, SolidEarthTideGravity,
    ThirdBodyBodies, ThirdBodyGravity, ZonalDegrees, ZonalGravity,
};
use sidereon_core::astro::integrators::DynamicsModel;
use sidereon_core::astro::propagator::api::PropagationContext;
use sidereon_core::astro::propagator::OrbitalDynamics;
use sidereon_core::astro::state::{CartesianState, StateDerivative};

use crate::body_observe::PyPolarMotion;
use crate::earth_orientation::PyPropagationContext;
use crate::eop::PyResolvedTimeScales;
use crate::force_models::{
    force_object, propagation_error, with_context, PyAccelerationPartials, PyForceParameter,
};
use crate::gravity_field::{PySphericalHarmonicCoefficient, PySphericalHarmonicGravity};
use crate::propagation::{PyForceModelKind, PyTideSystem};
use crate::relative::PyCartesianState;

/// The methods of a class with its force, and the methods that every force has.
macro_rules! force_class {
    ($class:ident { $($own:tt)* }) => {
        #[pymethods]
        impl $class {
            $($own)*

            /// Return estimable parameters in model order.
            fn parameters(&self) -> Vec<PyForceParameter> {
                self.0.parameters().into_iter().map(PyForceParameter).collect()
            }

            /// Return the number of estimable parameters.
            fn parameter_count(&self) -> usize {
                self.0.parameter_count()
            }

            /// Evaluate acceleration in kilometres per square second.
            #[pyo3(signature = (state, context=None))]
            fn acceleration(
                &self,
                state: &PyCartesianState,
                context: Option<&PyPropagationContext>,
            ) -> PyResult<[f64; 3]> {
                with_context(context, |ctx| self.0.acceleration(state.inner(), ctx))
                    .map(Into::into)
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
                    self.0.acceleration_with_parameters(&parameters, state.inner(), ctx)
                })
                .map(Into::into)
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
                    self.0.acceleration_partials(&parameters, state.inner(), ctx)
                })
                .map(PyAccelerationPartials)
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
                    self.0.parameter_partials(&parameters, state.inner(), ctx)
                })
                .map(|partials| partials.into_iter().map(Into::into).collect())
            }
        }
    };
}

/// Replaces an engine constant by a stated one.
fn state(constant: &mut f64, stated: Option<f64>) {
    if let Some(value) = stated {
        *constant = value;
    }
}

/// The zonal gravity of the Earth of degree 2 to 6.
///
/// `degrees` lists the degrees that act, by default all of them. A constant that is not
/// stated is the one of `ForceModelComponents`. `tide_system` says what permanent tide the
/// coefficient J2 contains. Raises `ValueError` for a coefficient or a tide system of a
/// degree that does not act.
#[pyclass(module = "sidereon._sidereon", name = "ZonalGravity", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyZonalGravity(pub(crate) ZonalGravity);

force_class! { PyZonalGravity {
    #[new]
    #[pyo3(signature = (degrees=None, *, mu_km3_s2=None, re_km=None, j2=None, j3=None, j4=None, j5=None, j6=None, tide_system=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        degrees: Option<Vec<u8>>,
        mu_km3_s2: Option<f64>,
        re_km: Option<f64>,
        j2: Option<f64>,
        j3: Option<f64>,
        j4: Option<f64>,
        j5: Option<f64>,
        j6: Option<f64>,
        tide_system: Option<PyTideSystem>,
    ) -> PyResult<Self> {
        let mut zonal = ZonalGravity::earth_j2_through_j6();
        if let Some(degrees) = degrees {
            if degrees.is_empty() {
                return Err(PyValueError::new_err("degrees must not be empty"));
            }
            zonal.degrees = ZonalDegrees::NONE;
            for degree in degrees {
                match degree {
                    2 => zonal.degrees.j2 = true,
                    3 => zonal.degrees.j3 = true,
                    4 => zonal.degrees.j4 = true,
                    5 => zonal.degrees.j5 = true,
                    6 => zonal.degrees.j6 = true,
                    _ => return Err(PyValueError::new_err("degrees must be in 2..=6")),
                }
            }
        }
        let acting = zonal.degrees;
        for (name, stated, acts) in [
            ("j2", j2.is_some(), acting.j2),
            ("j3", j3.is_some(), acting.j3),
            ("j4", j4.is_some(), acting.j4),
            ("j5", j5.is_some(), acting.j5),
            ("j6", j6.is_some(), acting.j6),
            ("tide_system", tide_system.is_some(), acting.j2),
        ] {
            if stated && !acts {
                return Err(PyValueError::new_err(format!(
                    "{name} is stated for a degree that is not in degrees"
                )));
            }
        }
        state(&mut zonal.mu_km3_s2, mu_km3_s2);
        state(&mut zonal.re_km, re_km);
        state(&mut zonal.coefficients.j2, j2);
        state(&mut zonal.coefficients.j3, j3);
        state(&mut zonal.coefficients.j4, j4);
        state(&mut zonal.coefficients.j5, j5);
        state(&mut zonal.coefficients.j6, j6);
        if let Some(system) = tide_system {
            zonal.coefficients.tide_system = system.into();
        }
        Ok(Self(zonal))
    }

    /// The degrees that act.
    #[getter]
    fn degrees(&self) -> Vec<u16> {
        let acting = self.0.degrees;
        [acting.j2, acting.j3, acting.j4, acting.j5, acting.j6]
            .into_iter()
            .zip(2..)
            .filter_map(|(acts, degree)| acts.then_some(degree))
            .collect()
    }

    /// Gravitational parameter of the Earth, km^3/s^2.
    #[getter]
    fn mu_km3_s2(&self) -> f64 {
        self.0.mu_km3_s2
    }

    /// Reference radius of the coefficients, kilometres.
    #[getter]
    fn re_km(&self) -> f64 {
        self.0.re_km
    }

    /// The coefficients J2 to J6, not normalized, also those of degrees that do not act.
    #[getter]
    fn coefficients(&self) -> [f64; 5] {
        let values = self.0.coefficients;
        [values.j2, values.j3, values.j4, values.j5, values.j6]
    }

    /// The tide system of J2.
    #[getter]
    fn tide_system(&self) -> PyTideSystem {
        self.0.coefficients.tide_system.into()
    }
}}

/// The gravity of the Sun and the Moon as point masses.
///
/// Raises `ValueError` without a body, and for the gravitational parameter of a body that is
/// switched off.
#[pyclass(module = "sidereon._sidereon", name = "ThirdBodyGravity", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyThirdBodyGravity(pub(crate) ThirdBodyGravity);

force_class! { PyThirdBodyGravity {
    #[new]
    #[pyo3(signature = (*, sun=true, moon=true, gm_sun_km3_s2=None, gm_moon_km3_s2=None))]
    fn new(
        sun: bool,
        moon: bool,
        gm_sun_km3_s2: Option<f64>,
        gm_moon_km3_s2: Option<f64>,
    ) -> PyResult<Self> {
        if !sun && !moon {
            return Err(PyValueError::new_err("sun or moon must be True"));
        }
        for (name, stated, acts) in [
            ("gm_sun_km3_s2", gm_sun_km3_s2, sun),
            ("gm_moon_km3_s2", gm_moon_km3_s2, moon),
        ] {
            if stated.is_some() && !acts {
                return Err(PyValueError::new_err(format!(
                    "{name} is stated for a body that is switched off"
                )));
            }
        }
        let mut gravity = ThirdBodyGravity {
            bodies: ThirdBodyBodies { sun, moon },
            ..ThirdBodyGravity::default()
        };
        state(&mut gravity.gm_sun_km3_s2, gm_sun_km3_s2);
        state(&mut gravity.gm_moon_km3_s2, gm_moon_km3_s2);
        Ok(Self(gravity))
    }

    /// Whether the Sun acts.
    #[getter]
    fn sun(&self) -> bool {
        self.0.bodies.sun
    }

    /// Whether the Moon acts.
    #[getter]
    fn moon(&self) -> bool {
        self.0.bodies.moon
    }

    /// Gravitational parameter of the Sun, km^3/s^2.
    #[getter]
    fn gm_sun_km3_s2(&self) -> f64 {
        self.0.gm_sun_km3_s2
    }

    /// Gravitational parameter of the Moon, km^3/s^2.
    #[getter]
    fn gm_moon_km3_s2(&self) -> f64 {
        self.0.gm_moon_km3_s2
    }
}}

/// The relativistic correction of the gravity of the Earth in the Schwarzschild field.
#[pyclass(
    module = "sidereon._sidereon",
    name = "SchwarzschildRelativity",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PySchwarzschildRelativity(pub(crate) SchwarzschildRelativity);

force_class! { PySchwarzschildRelativity {
    #[new]
    #[pyo3(signature = (*, mu_km3_s2=None, c_km_s=None))]
    fn new(mu_km3_s2: Option<f64>, c_km_s: Option<f64>) -> Self {
        let mut relativity = SchwarzschildRelativity::default();
        state(&mut relativity.mu_km3_s2, mu_km3_s2);
        state(&mut relativity.c_km_s, c_km_s);
        Self(relativity)
    }

    /// Gravitational parameter of the Earth, km^3/s^2.
    #[getter]
    fn mu_km3_s2(&self) -> f64 {
        self.0.mu_km3_s2
    }

    /// Speed of light, km/s.
    #[getter]
    fn c_km_s(&self) -> f64 {
        self.0.c_km_s
    }
}}

fn coefficients(
    corrections: [forces::SphericalHarmonicCoefficient; 10],
) -> Vec<PySphericalHarmonicCoefficient> {
    corrections
        .into_iter()
        .map(PySphericalHarmonicCoefficient)
        .collect()
}

/// The change of the gravity of the Earth by its solid tides, IERS Conventions (2010),
/// section 6.2.1.
///
/// `frequency_dependent` adds the corrections of the tables 6.5a to 6.5c. `tide_system` is
/// the one of the gravity field that the corrections are added to; the permanent tide that
/// this field contains is taken out of them. An acceleration takes a `PropagationContext`
/// with an orientation of the Earth.
#[pyclass(
    module = "sidereon._sidereon",
    name = "SolidEarthTideGravity",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PySolidEarthTideGravity(pub(crate) SolidEarthTideGravity);

force_class! { PySolidEarthTideGravity {
    #[new]
    #[pyo3(signature = (*, mu_earth_km3_s2=None, reference_radius_km=None, gm_sun_km3_s2=None, gm_moon_km3_s2=None, frequency_dependent=true, tide_system=PyTideSystem::TIDE_FREE), text_signature = "(*, mu_earth_km3_s2=None, reference_radius_km=None, gm_sun_km3_s2=None, gm_moon_km3_s2=None, frequency_dependent=True, tide_system=...)")]
    fn new(
        mu_earth_km3_s2: Option<f64>,
        reference_radius_km: Option<f64>,
        gm_sun_km3_s2: Option<f64>,
        gm_moon_km3_s2: Option<f64>,
        frequency_dependent: bool,
        tide_system: PyTideSystem,
    ) -> Self {
        let mut tide = SolidEarthTideGravity {
            frequency_dependent,
            tide_system: tide_system.into(),
            ..SolidEarthTideGravity::default()
        };
        state(&mut tide.mu_earth_km3_s2, mu_earth_km3_s2);
        state(&mut tide.reference_radius_km, reference_radius_km);
        state(&mut tide.gm_sun_km3_s2, gm_sun_km3_s2);
        state(&mut tide.gm_moon_km3_s2, gm_moon_km3_s2);
        Self(tide)
    }

    /// The tide for a gravity field, with its gravitational parameter, reference radius and
    /// tide system.
    #[staticmethod]
    fn for_geopotential(geopotential: &PySphericalHarmonicGravity) -> Self {
        Self(SolidEarthTideGravity::for_geopotential(&geopotential.0))
    }

    /// Gravitational parameter of the Earth, km^3/s^2.
    #[getter]
    fn mu_earth_km3_s2(&self) -> f64 {
        self.0.mu_earth_km3_s2
    }

    /// Reference radius of the coefficients, kilometres.
    #[getter]
    fn reference_radius_km(&self) -> f64 {
        self.0.reference_radius_km
    }

    /// Gravitational parameter of the Sun, km^3/s^2.
    #[getter]
    fn gm_sun_km3_s2(&self) -> f64 {
        self.0.gm_sun_km3_s2
    }

    /// Gravitational parameter of the Moon, km^3/s^2.
    #[getter]
    fn gm_moon_km3_s2(&self) -> f64 {
        self.0.gm_moon_km3_s2
    }

    /// Whether the corrections that depend on the frequency are added.
    #[getter]
    fn frequency_dependent(&self) -> bool {
        self.0.frequency_dependent
    }

    /// The tide system of the gravity field.
    #[getter]
    fn tide_system(&self) -> PyTideSystem {
        self.0.tide_system.into()
    }

    /// The corrections of the normalized coefficients at TDB seconds from J2000.
    ///
    /// `context` has an orientation of the Earth, for the positions of the Sun and the Moon
    /// in the rotating frame.
    fn coefficient_corrections_at_epoch(
        &self,
        epoch_tdb_seconds: f64,
        context: &PyPropagationContext,
    ) -> PyResult<Vec<PySphericalHarmonicCoefficient>> {
        with_context(Some(context), |ctx| {
            self.0.coefficient_corrections_at_epoch(epoch_tdb_seconds, ctx)
        })
        .map(coefficients)
    }

    /// The corrections of the normalized coefficients for stated positions of the Sun and
    /// the Moon in the rotating frame, in kilometres.
    ///
    /// They leave out the corrections that `frequency_dependent` adds: these depend on the
    /// epoch, and `coefficient_corrections_at_epoch` gives them.
    fn coefficient_corrections_for_body_fixed_bodies(
        &self,
        sun_itrf_km: [f64; 3],
        moon_itrf_km: [f64; 3],
    ) -> PyResult<Vec<PySphericalHarmonicCoefficient>> {
        self.0
            .coefficient_corrections_for_body_fixed_bodies(sun_itrf_km, moon_itrf_km)
            .map(coefficients)
            .map_err(propagation_error)
    }
}}

/// The change of the gravity of the Earth by its pole tide, IERS Conventions (2010),
/// section 6.4.
///
/// An acceleration takes a `PropagationContext` with an orientation of the Earth.
#[pyclass(
    module = "sidereon._sidereon",
    name = "SolidEarthPoleTideGravity",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PySolidEarthPoleTideGravity(pub(crate) SolidEarthPoleTideGravity);

force_class! { PySolidEarthPoleTideGravity {
    #[new]
    #[pyo3(signature = (*, mu_earth_km3_s2=None, reference_radius_km=None))]
    fn new(mu_earth_km3_s2: Option<f64>, reference_radius_km: Option<f64>) -> Self {
        let mut tide = SolidEarthPoleTideGravity::default();
        state(&mut tide.mu_earth_km3_s2, mu_earth_km3_s2);
        state(&mut tide.reference_radius_km, reference_radius_km);
        Self(tide)
    }

    /// Gravitational parameter of the Earth, km^3/s^2.
    #[getter]
    fn mu_earth_km3_s2(&self) -> f64 {
        self.0.mu_earth_km3_s2
    }

    /// Reference radius of the coefficients, kilometres.
    #[getter]
    fn reference_radius_km(&self) -> f64 {
        self.0.reference_radius_km
    }

    /// The correction of the normalized coefficients of degree 2 and order 1.
    fn coefficient_correction(
        &self,
        time_scales: &PyResolvedTimeScales,
        polar_motion: &PyPolarMotion,
    ) -> PyResult<PySphericalHarmonicCoefficient> {
        self.0
            .coefficient_correction(time_scales.scales(), polar_motion.inner)
            .map(PySphericalHarmonicCoefficient)
            .map_err(propagation_error)
    }
}}

/// The force of one of the classes in this module.
pub(crate) fn perturbation(value: &Bound<'_, PyAny>) -> Option<Arc<dyn ForceModel>> {
    if let Ok(model) = value.downcast::<PyZonalGravity>() {
        return Some(Arc::new(model.get().0));
    }
    if let Ok(model) = value.downcast::<PyThirdBodyGravity>() {
        return Some(Arc::new(model.get().0));
    }
    if let Ok(model) = value.downcast::<PySchwarzschildRelativity>() {
        return Some(Arc::new(model.get().0));
    }
    if let Ok(model) = value.downcast::<PySolidEarthTideGravity>() {
        return Some(Arc::new(model.get().0));
    }
    if let Ok(model) = value.downcast::<PySolidEarthPoleTideGravity>() {
        return Some(Arc::new(model.get().0));
    }
    None
}

/// A force model, or the whole force of a `ForceModelKind`.
fn force_or_kind(value: &Bound<'_, PyAny>) -> PyResult<Arc<dyn ForceModel>> {
    match value.extract::<PyRef<'_, PyForceModelKind>>() {
        Ok(kind) => kind.inner.build().map(Arc::from).map_err(propagation_error),
        Err(_) => force_object(value),
    }
}

/// The rates of a Cartesian state under a force.
#[pyclass(module = "sidereon._sidereon", name = "StateDerivative", frozen)]
#[derive(Clone)]
pub struct PyStateDerivative(StateDerivative);

#[pymethods]
impl PyStateDerivative {
    /// Rate of the position, km/s.
    #[getter]
    fn position_rate_km_s(&self) -> [f64; 3] {
        self.0.dpos_km_s.into()
    }

    /// Rate of the velocity, km/s^2.
    #[getter]
    fn velocity_rate_km_s2(&self) -> [f64; 3] {
        self.0.dvel_km_s2.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "StateDerivative(position_rate_km_s={:?}, velocity_rate_km_s2={:?})",
            self.position_rate_km_s(),
            self.velocity_rate_km_s2()
        )
    }
}

/// The equations of motion that the integrators solve: the rates of `state` under `force`.
///
/// `force` is a force model, a `ForceModelKind` or a `CompositeForceModel` of several.
#[pyfunction]
#[pyo3(signature = (force, state, context=None))]
fn state_derivative(
    force: &Bound<'_, PyAny>,
    state: &PyCartesianState,
    context: Option<&PyPropagationContext>,
) -> PyResult<PyStateDerivative> {
    let force = force_or_kind(force)?;
    with_context(context, |context| {
        OrbitalDynamics {
            force_model: &*force,
        }
        .derivative(state.inner(), context)
    })
    .map(PyStateDerivative)
}

/// An acceleration that a function of the caller gives.
struct FunctionForce {
    function: Py<PyAny>,
    failure: Mutex<Option<PyErr>>,
}

impl ForceModel for FunctionForce {
    fn acceleration(
        &self,
        state: &CartesianState,
        _ctx: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        let given = Python::with_gil(|py| {
            self.function
                .call1(py, (PyCartesianState::from_inner(*state),))?
                .extract::<[f64; 3]>(py)
        });
        given.map(Into::into).map_err(|error| {
            self.failure
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get_or_insert(error);
            PropagationError::ForceModelFailure("the function raised an exception".to_string())
        })
    }
}

/// The derivatives of an acceleration by position and velocity, as central difference
/// quotients.
///
/// `force` is a force model, a `ForceModelKind` or a function of the caller. That function
/// takes a `CartesianState` and returns three numbers in km/s^2. Every component of the state is
/// moved by a millionth of the position or the velocity, at least by 1 mm or 1 um/s.
/// `parameters` replaces the values of the parameters of a force model. An exception of the
/// function is raised unchanged. Raises `ValueError` for `parameters` or `context` with a
/// function, which takes neither.
#[pyfunction]
#[pyo3(signature = (force, state, *, parameters=None, context=None))]
fn difference_quotient_partials(
    force: &Bound<'_, PyAny>,
    state: &PyCartesianState,
    parameters: Option<Vec<f64>>,
    context: Option<&PyPropagationContext>,
) -> PyResult<PyAccelerationPartials> {
    if force.is_callable() {
        for (name, stated) in [
            ("parameters", parameters.is_some()),
            ("context", context.is_some()),
        ] {
            if stated {
                return Err(PyValueError::new_err(format!(
                    "{name} has no effect on a function"
                )));
            }
        }
        let function = FunctionForce {
            function: force.clone().unbind(),
            failure: Mutex::new(None),
        };
        let partials = forces::difference_quotient_partials(
            &function,
            &[],
            state.inner(),
            &PropagationContext::default(),
        );
        let failure = function
            .failure
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        return match failure {
            Some(error) => Err(error),
            None => partials
                .map(PyAccelerationPartials)
                .map_err(propagation_error),
        };
    }
    let force = force_or_kind(force)?;
    let parameters = parameters.unwrap_or_else(|| {
        force
            .parameters()
            .into_iter()
            .map(|parameter| parameter.value)
            .collect()
    });
    with_context(context, |context| {
        forces::difference_quotient_partials(&*force, &parameters, state.inner(), context)
    })
    .map(PyAccelerationPartials)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyZonalGravity>()?;
    m.add_class::<PyThirdBodyGravity>()?;
    m.add_class::<PySchwarzschildRelativity>()?;
    m.add_class::<PySolidEarthTideGravity>()?;
    m.add_class::<PySolidEarthPoleTideGravity>()?;
    m.add_class::<PyStateDerivative>()?;
    m.add_function(wrap_pyfunction!(state_derivative, m)?)?;
    m.add_function(wrap_pyfunction!(difference_quotient_partials, m)?)?;
    Ok(())
}
