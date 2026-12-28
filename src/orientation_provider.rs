//! The Earth orientation providers a call can take, and those of constant polar motion and
//! of a function of the caller.

use std::sync::{Arc, Mutex, PoisonError};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use sidereon_core::astro::frames::transforms::{FrameTransformError, PolarMotion};
use sidereon_core::astro::frames::{
    EarthOrientation, EarthOrientationProvider, TdbEarthOrientationProvider,
};
use sidereon_core::astro::time::ValidityMode;

use crate::body_observe::PyPolarMotion;
use crate::earth_orientation::{
    frame_error, PyEarthOrientation, PyIers2010EarthOrientationProvider,
};
use crate::eop::PyPolarMotionProvider;
use crate::satellites::type_name;
use crate::PyValidityMode;

/// The orientation from the UT1 table, with the same polar motion at every epoch.
///
/// `polar_motion` is zero unless stated. `validity` is the rule for epochs outside the UT1
/// table.
#[pyclass(
    module = "sidereon._sidereon",
    name = "TdbEarthOrientationProvider",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PyTdbEarthOrientationProvider(TdbEarthOrientationProvider);

#[pymethods]
impl PyTdbEarthOrientationProvider {
    #[new]
    #[pyo3(signature = (polar_motion=None, *, validity=PyValidityMode::default()))]
    fn new(polar_motion: Option<PyPolarMotion>, validity: PyValidityMode) -> Self {
        let pole = polar_motion.map_or(PolarMotion::ZERO, |pole| pole.inner);
        Self(TdbEarthOrientationProvider::with_polar_motion(pole).with_validity(validity.into()))
    }

    /// The polar motion of every epoch.
    #[getter]
    fn polar_motion(&self) -> PyPolarMotion {
        PyPolarMotion {
            inner: self.0.polar_motion(),
        }
    }

    /// Evaluate at TDB seconds from J2000.
    fn orientation_at_tdb_seconds(&self, epoch_tdb_seconds: f64) -> PyResult<PyEarthOrientation> {
        self.0
            .orientation_at_tdb_seconds(epoch_tdb_seconds)
            .map(PyEarthOrientation)
            .map_err(frame_error)
    }
}

/// The orientation that a function of the caller gives.
///
/// `orientation(epoch_tdb_seconds)` returns the `EarthOrientation` at TDB seconds from J2000,
/// such as one of `EarthOrientation.from_time_scales` or of another provider. It can be
/// called from another thread than that of the caller. An exception that it raises is raised
/// by the call that uses the provider. `validity` is the rule for an orientation outside the
/// UT1 table.
#[pyclass(
    module = "sidereon._sidereon",
    name = "EarthOrientationFunctionProvider",
    frozen
)]
pub struct PyEarthOrientationFunctionProvider(Arc<FunctionProvider>);

struct FunctionProvider {
    orientation: Py<PyAny>,
    validity: ValidityMode,
    failure: Mutex<Option<PyErr>>,
}

impl FunctionProvider {
    fn stated(&self, py: Python<'_>, epoch_tdb_seconds: f64) -> PyResult<EarthOrientation> {
        let given = self.orientation.bind(py).call1((epoch_tdb_seconds,))?;
        match given.downcast::<PyEarthOrientation>() {
            Ok(orientation) => Ok(orientation.get().0),
            Err(_) => Err(PyTypeError::new_err(format!(
                "the orientation function must return an EarthOrientation, not {}",
                type_name(&given)
            ))),
        }
    }

    fn take_failure(&self) -> Option<PyErr> {
        self.failure
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
}

impl EarthOrientationProvider for FunctionProvider {
    fn orientation_at_tdb_seconds(
        &self,
        epoch_tdb_seconds: f64,
    ) -> Result<EarthOrientation, FrameTransformError> {
        let given = Python::with_gil(|py| self.stated(py, epoch_tdb_seconds));
        let orientation = given.map_err(|error| {
            self.failure
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get_or_insert(error);
            FrameTransformError::InvalidInput {
                field: "orientation",
                reason: "the orientation function raised an exception",
            }
        })?;
        match (self.validity, orientation.ut1_degraded()) {
            (ValidityMode::Strict, Some(reason)) => {
                Err(FrameTransformError::Ut1OutsideCoverage { reason })
            }
            _ => Ok(orientation),
        }
    }

    fn ut1_validity(&self) -> ValidityMode {
        self.validity
    }
}

#[pymethods]
impl PyEarthOrientationFunctionProvider {
    #[new]
    #[pyo3(signature = (orientation, *, validity=PyValidityMode::default()))]
    fn new(orientation: Bound<'_, PyAny>, validity: PyValidityMode) -> PyResult<Self> {
        if !orientation.is_callable() {
            return Err(PyTypeError::new_err("orientation must be callable"));
        }
        Ok(Self(Arc::new(FunctionProvider {
            orientation: orientation.unbind(),
            validity: validity.into(),
            failure: Mutex::new(None),
        })))
    }

    /// The function of the caller.
    #[getter]
    fn orientation(&self, py: Python<'_>) -> Py<PyAny> {
        self.0.orientation.clone_ref(py)
    }

    /// Evaluate at TDB seconds from J2000.
    fn orientation_at_tdb_seconds(&self, epoch_tdb_seconds: f64) -> PyResult<PyEarthOrientation> {
        let given = self
            .0
            .orientation_at_tdb_seconds(epoch_tdb_seconds)
            .map(PyEarthOrientation)
            .map_err(frame_error);
        raised(Some(&self.0), given)
    }
}

/// Any of the providers, as an argument.
#[derive(Clone)]
pub(crate) struct ProviderArgument {
    pub(crate) provider: Arc<dyn EarthOrientationProvider>,
    function: Option<Arc<FunctionProvider>>,
}

impl ProviderArgument {
    /// Refuse a function of the caller where its exception could not be raised.
    pub(crate) fn without_function(self, place: &str) -> PyResult<Self> {
        if self.function.is_some() {
            return Err(PyValueError::new_err(format!(
                "{place} takes no EarthOrientationFunctionProvider"
            )));
        }
        Ok(self)
    }

    /// `result`, or the exception of the function of the caller that made it fail.
    pub(crate) fn raised<T>(&self, result: PyResult<T>) -> PyResult<T> {
        raised(self.function.as_ref(), result)
    }
}

fn raised<T>(function: Option<&Arc<FunctionProvider>>, result: PyResult<T>) -> PyResult<T> {
    let failure = function.and_then(|function| function.take_failure());
    result.map_err(|error| failure.unwrap_or(error))
}

impl<'py> FromPyObject<'py> for ProviderArgument {
    fn extract_bound(object: &Bound<'py, PyAny>) -> PyResult<Self> {
        let mut function = None;
        let provider: Arc<dyn EarthOrientationProvider> =
            if let Ok(iers) = object.downcast::<PyIers2010EarthOrientationProvider>() {
                iers.get().0.clone()
            } else if let Ok(series) = object.downcast::<PyPolarMotionProvider>() {
                series.get().0.clone()
            } else if let Ok(constant) = object.downcast::<PyTdbEarthOrientationProvider>() {
                Arc::new(constant.get().0)
            } else if let Ok(stated) = object.downcast::<PyEarthOrientationFunctionProvider>() {
                function = Some(stated.get().0.clone());
                stated.get().0.clone()
            } else {
                return Err(PyTypeError::new_err(format!(
                    "the orientation provider must be Iers2010EarthOrientationProvider, \
                     PolarMotionSeriesEarthOrientationProvider, TdbEarthOrientationProvider or \
                     EarthOrientationFunctionProvider, not {}",
                    type_name(object)
                )));
            };
        Ok(Self { provider, function })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTdbEarthOrientationProvider>()?;
    m.add_class::<PyEarthOrientationFunctionProvider>()?;
    Ok(())
}
