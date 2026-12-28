//! SGP4 / TLE propagation + topocentric look-angle binding.
//!
//! Marshals a parsed TLE plus a numpy epoch grid into the core's
//! [`sidereon::passes`] arc walkers and returns numpy-native states / angles.
//! No modeling: the satellite is built once by
//! [`sidereon::sgp4::Satellite::from_tle_with_opsmode`] and stepped by
//! [`sidereon::passes::propagate_teme_arc`] / [`sidereon::passes::look_angle_arc`],
//! so the numbers are exactly what the engine produces. Epochs cross the FFI
//! boundary once as a 1-D `int64` array of unix microseconds.

use std::sync::Arc;

use numpy::{PyArray1, PyArray2, PyArray3, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyModule};

use sidereon::astro::forces::TideSystem;
use sidereon::astro::forces::{SolidEarthPoleTideGravity, SolidEarthTideGravity};
use sidereon::geometry::visible_at_elevation_mask;
use sidereon::passes::{
    find_passes_for_satellite, ground_track as core_ground_track, look_angle_arc,
    propagate_teme_arc, propagate_teme_batch_parallel, propagate_teme_batch_serial, GroundStation,
    PassFinderOptions, UtcInstant, VisibleSatellite,
};
use sidereon::propagator::api::IntegratorOptions;
use sidereon::propagator::{
    ForceModelComponents, ForceModelKind, IntegratorKind, PropagationForceModel, StatePropagator,
};
use sidereon::sgp4::{
    fit_tle as core_fit_tle, parse_tle_file_with_policy, DecayLatch as CoreDecayLatch, ElementSet,
    FitConfig, FitEpoch, FitSample, FitStatistics, JulianDate as Sgp4JulianDate, Loss as CoreLoss,
    MinutesSinceEpoch, OpsMode as CoreOpsMode, RejectedTleRecord, Satellite, TleFit, TleMetadata,
    TleRecordIssue, XScale,
};
use sidereon::tle::{
    encode as encode_tle_lines, parse_with_policy as parse_tle_lines_with_policy, ChecksumWarning,
    ChecksumWarningKind, TleElements, TlePolicy,
};
use sidereon::{
    SchwarzschildRelativity, SolarRadiationPressure, SphericalHarmonicGravityConfig,
    ThirdBodyGravity, ZonalDegrees, ZonalGravity,
};
use sidereon_core::astro::passes::{
    find_exact_passes_batch_parallel_with_opsmode, find_exact_passes_batch_parallel_with_validity,
    find_exact_passes_batch_serial_with_opsmode, find_exact_passes_batch_serial_with_validity,
    find_exact_passes_for_satellite, find_exact_passes_for_satellite_with_validity,
    find_exact_passes_with_opsmode,
    find_exact_passes_with_validity as core_find_exact_passes_with_validity,
    ground_track_batch_parallel_with_validity, ground_track_batch_serial_with_validity,
    ground_track_with_validity, look_angle_arc_at_instants as core_look_angle_arc_at_instants,
    look_angle_arc_at_instants_with_validity as core_look_angle_arc_at_instants_with_validity,
    look_angle_arc_with_validity, look_angle_at_instant as core_look_angle_at_instant,
    look_angle_at_instant_with_validity as core_look_angle_at_instant_with_validity,
    look_angle_batch_at_instants_parallel, look_angle_batch_at_instants_parallel_with_validity,
    look_angle_batch_at_instants_serial, look_angle_batch_at_instants_serial_with_validity,
    look_angle_batch_parallel_with_validity, look_angle_batch_serial_with_validity,
    pass_instant_to_utc_epoch as core_pass_instant_to_utc_epoch, visible_from_satellites_outcomes,
    visible_from_satellites_with_validity, ExactSatellitePass as CoreExactSatellitePass,
    LookAngle as CoreLookAngle, LookAngleError as CoreLookAngleError, PassError as CorePassError,
};

use crate::earth_orientation::PyPropagationContext;
use crate::eclipse::PyShadowFunction;
use crate::events::PyEarthShadowModel;
use crate::events::PyWgs84Geodetic;
use crate::exact_time::PyRtklibEpoch;
use crate::force_models::{force_object, PyEarthRadiationPressure};
use crate::force_models::{
    propagation_error, with_context, PyAccelerationPartials, PyForceParameter,
};
use crate::forces::PyDragParameters;
use crate::frames::PyJulianDate;
use crate::gil::{detached_if, PyErrExt};
use crate::marshal::{
    aligned_f64_copy, fixed_array, instants_from_unix_micros, rows3_to_array, rows6_to_array,
    scalar_rows_to_array2, unix_microseconds_slice, vec3_rows_to_array3, EmptyPolicy, FinitePolicy,
};
use crate::omm::PyOmm;
use crate::perturbations::{
    PySchwarzschildRelativity, PySolidEarthPoleTideGravity, PySolidEarthTideGravity,
    PyThirdBodyGravity, PyZonalGravity,
};
use crate::relative::PyCartesianState;
use crate::rinex_clock::PyClockInstant;
use crate::satellites::{satellites_of, satellites_or_lines, SatelliteArgument};
use crate::sgp4_elements::PyElementSet;
use crate::space_weather::PySpaceWeatherTable;
use crate::variational::IntegrationMethodArgument;
use crate::{degrade_reason_label, to_solve_err, to_tle_err, PyValidityMode, SolveError};
use sidereon_core::astro::error::PropagationError;
use sidereon_core::astro::forces::ForceModel as CoreForceModel;
use sidereon_core::astro::time::Validated;

/// SGP4 states (satellites times epochs) that take about a millisecond.
const LONG_SGP4_EPOCHS: usize = 4000;

/// Minutes from the epoch at which one state of a resonant orbit can take about a
/// millisecond.
const LONG_SGP4_MINUTES: f64 = 1.0e6;

/// Look angles that take about a millisecond.
const LONG_LOOK_EPOCHS: usize = 100;

/// Whether a pass search takes about a millisecond or more: over a day of one
/// satellite, or many steps when the caller asks for short ones.
fn pass_search_is_long(satellites: usize, start_us: i64, end_us: i64, step_seconds: f64) -> bool {
    let seconds = (end_us as f64 - start_us as f64) * 1.0e-6 * satellites as f64;
    seconds > 86_400.0 || seconds / step_seconds >= 2_000.0
}

/// The window of a pass search. Equal ends are one instant, which holds no pass.
fn pass_window(start_unix_us: i64, end_unix_us: i64) -> PyResult<(UtcInstant, UtcInstant)> {
    if end_unix_us < start_unix_us {
        return Err(PyValueError::new_err(
            "end_unix_us must not be before start_unix_us",
        ));
    }
    Ok((
        UtcInstant::from_unix_microseconds(start_unix_us),
        UtcInstant::from_unix_microseconds(end_unix_us),
    ))
}

/// The split Julian date `Tle.propagate` propagates at for a unix-microsecond
/// instant: the core's, Skyfield 1.54's split for that UTC instant.
fn sgp4_julian_date_from_unix_microseconds(unix_microseconds: i64) -> Sgp4JulianDate {
    Sgp4JulianDate::from_unix_microseconds(unix_microseconds)
}

/// SGP4 operation mode for TLE initialization.
#[pyclass(module = "sidereon._sidereon", name = "OpsMode", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(clippy::upper_case_acronyms)]
pub enum PyOpsMode {
    /// AFSPC-compatible mode.
    AFSPC,
    /// Improved Vallado mode.
    IMPROVED,
}

impl PyOpsMode {
    fn from_label(value: &str) -> PyResult<Self> {
        CoreOpsMode::from_label(value)
            .map(Self::from)
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unknown opsmode {value:?}; expected \"afspc\" or \"improved\""
                ))
            })
    }
}

impl Default for PyOpsMode {
    fn default() -> Self {
        CoreOpsMode::default().into()
    }
}

impl From<CoreOpsMode> for PyOpsMode {
    fn from(mode: CoreOpsMode) -> Self {
        match mode {
            CoreOpsMode::Afspc => Self::AFSPC,
            CoreOpsMode::Improved => Self::IMPROVED,
        }
    }
}

impl From<PyOpsMode> for CoreOpsMode {
    fn from(mode: PyOpsMode) -> Self {
        match mode {
            PyOpsMode::AFSPC => CoreOpsMode::Afspc,
            PyOpsMode::IMPROVED => CoreOpsMode::Improved,
        }
    }
}

#[pymethods]
impl PyOpsMode {
    /// Stable lowercase selector accepted as a string alias.
    #[getter]
    fn label(&self) -> &'static str {
        CoreOpsMode::from(*self).label()
    }

    fn __repr__(&self) -> &'static str {
        match self {
            PyOpsMode::AFSPC => "OpsMode.AFSPC",
            PyOpsMode::IMPROVED => "OpsMode.IMPROVED",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// How a TLE reader treats column 69, the modulo-10 checksum of columns
/// 1-68, mirroring the core `TlePolicy`. Under both policies a line that ends
/// before column 69 is read and reported.
#[pyclass(module = "sidereon._sidereon", name = "TlePolicy", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(clippy::upper_case_acronyms)]
pub enum PyTlePolicy {
    /// Refuse a checksum digit that disagrees and a column 69 that is not a
    /// digit.
    STRICT,
    /// Accept both and report each in `checksum_warnings`, as Vallado's
    /// `twoline2rv` reads.
    LENIENT,
}

#[pymethods]
impl PyTlePolicy {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

crate::engine_default!(PyTlePolicy: sidereon_core::astro::tle::TlePolicy = sidereon_core::astro::tle::TlePolicy::default(), [STRICT, LENIENT]);

impl From<PyTlePolicy> for TlePolicy {
    fn from(policy: PyTlePolicy) -> Self {
        match policy {
            PyTlePolicy::STRICT => TlePolicy::Strict,
            PyTlePolicy::LENIENT => TlePolicy::Lenient,
        }
    }
}

pub(crate) fn extract_optional_opsmode(obj: &Bound<'_, PyAny>) -> PyResult<Option<PyOpsMode>> {
    if obj.is_none() {
        return Ok(None);
    }
    extract_opsmode(obj).map(Some)
}

fn extract_opsmode(obj: &Bound<'_, PyAny>) -> PyResult<PyOpsMode> {
    if let Ok(mode) = obj.extract::<PyOpsMode>() {
        return Ok(mode);
    }
    PyOpsMode::from_label(&obj.extract::<String>()?)
}

/// Numerical propagation force model.
#[pyclass(module = "sidereon._sidereon", name = "ForceModel", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyForceModel {
    /// Point-mass two-body gravity.
    TWO_BODY,
    /// Two-body gravity plus Earth J2 oblateness.
    TWO_BODY_J2,
}

impl PyForceModel {
    fn from_label(value: &str) -> PyResult<Self> {
        match value {
            "two_body" => Ok(Self::TWO_BODY),
            "two_body_j2" => Ok(Self::TWO_BODY_J2),
            other => Err(PyValueError::new_err(format!(
                "unknown force_model {other:?}; expected \"two_body\" or \"two_body_j2\""
            ))),
        }
    }

    pub(crate) fn to_core(self) -> PropagationForceModel {
        match self {
            PyForceModel::TWO_BODY => PropagationForceModel::TwoBody,
            PyForceModel::TWO_BODY_J2 => PropagationForceModel::TwoBodyJ2,
        }
    }

    pub(crate) fn core_force(self) -> Result<Box<dyn CoreForceModel>, PropagationError> {
        self.to_kind(None).build()
    }

    fn to_kind(self, mu_km3_s2: Option<f64>) -> ForceModelKind {
        match self {
            PyForceModel::TWO_BODY => match mu_km3_s2 {
                Some(mu_km3_s2) => ForceModelKind::TwoBody { mu_km3_s2 },
                None => ForceModelKind::two_body(),
            },
            PyForceModel::TWO_BODY_J2 => {
                let mut kind = ForceModelKind::two_body_j2();
                if let Some(mu_km3_s2) = mu_km3_s2 {
                    if let ForceModelKind::TwoBodyJ2 {
                        mu_km3_s2: value, ..
                    } = &mut kind
                    {
                        *value = mu_km3_s2;
                    }
                }
                kind
            }
        }
    }
}

#[pymethods]
impl PyForceModel {
    /// Estimable parameters in gravity model order.
    fn parameters(&self) -> PyResult<Vec<PyForceParameter>> {
        Ok(self
            .core_force()
            .map_err(propagation_error)?
            .parameters()
            .into_iter()
            .map(PyForceParameter)
            .collect())
    }

    /// Number of estimable parameters.
    fn parameter_count(&self) -> PyResult<usize> {
        Ok(self
            .core_force()
            .map_err(propagation_error)?
            .parameter_count())
    }

    /// Evaluate the gravitational acceleration in kilometres per square second.
    #[pyo3(signature = (state, context=None))]
    fn acceleration(
        &self,

        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<[f64; 3]> {
        let force = self.core_force().map_err(propagation_error)?;
        with_context(context, |context| {
            force.acceleration(state.inner(), context)
        })
        .map(Into::into)
    }

    /// Evaluate gravitational acceleration with replacement parameter values.
    #[pyo3(signature = (parameters, state, context=None))]
    fn acceleration_with_parameters(
        &self,
        parameters: Vec<f64>,
        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<[f64; 3]> {
        let force = self.core_force().map_err(propagation_error)?;
        with_context(context, |context| {
            force.acceleration_with_parameters(&parameters, state.inner(), context)
        })
        .map(Into::into)
    }

    /// Evaluate the gravitational acceleration derivative blocks.
    #[pyo3(signature = (parameters, state, context=None))]
    fn acceleration_partials(
        &self,
        parameters: Vec<f64>,
        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<PyAccelerationPartials> {
        let force = self.core_force().map_err(propagation_error)?;
        with_context(context, |context| {
            force.acceleration_partials(&parameters, state.inner(), context)
        })
        .map(PyAccelerationPartials)
    }

    /// Evaluate one gravitational acceleration derivative per parameter.
    #[pyo3(signature = (parameters, state, context=None))]
    fn parameter_partials(
        &self,
        parameters: Vec<f64>,
        state: &PyCartesianState,
        context: Option<&PyPropagationContext>,
    ) -> PyResult<Vec<[f64; 3]>> {
        let force = self.core_force().map_err(propagation_error)?;
        with_context(context, |context| {
            force.parameter_partials(&parameters, state.inner(), context)
        })
        .map(|values| values.into_iter().map(Into::into).collect())
    }

    /// Stable lowercase selector accepted as a string alias.
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            PyForceModel::TWO_BODY => "two_body",
            PyForceModel::TWO_BODY_J2 => "two_body_j2",
        }
    }

    fn __repr__(&self) -> &'static str {
        match self {
            PyForceModel::TWO_BODY => "ForceModel.TWO_BODY",
            PyForceModel::TWO_BODY_J2 => "ForceModel.TWO_BODY_J2",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// A force-model argument that may be omitted or `None`.
pub(crate) fn extract_optional_force_model(
    obj: &Bound<'_, PyAny>,
) -> PyResult<Option<PyForceModel>> {
    if obj.is_none() {
        return Ok(None);
    }
    extract_force_model(obj).map(Some)
}

pub(crate) fn extract_force_model(obj: &Bound<'_, PyAny>) -> PyResult<PyForceModel> {
    if let Ok(model) = obj.extract::<PyForceModel>() {
        return Ok(model);
    }
    PyForceModel::from_label(&obj.extract::<String>()?)
}

/// Cannonball solar-radiation-pressure parameters for composite propagation.
#[pyclass(module = "sidereon._sidereon", name = "SolarRadiationPressure")]
#[derive(Clone, Copy)]
pub struct PySolarRadiationPressure {
    pub(crate) inner: SolarRadiationPressure,
    /// Lunar occultation was switched on by name.
    moon_stated: bool,
}

impl PySolarRadiationPressure {
    fn inner(&self) -> SolarRadiationPressure {
        self.inner
    }
}

#[pymethods]
impl PySolarRadiationPressure {
    /// Select the eclipse lighting function.
    ///
    /// `CONICAL` has no lunar occultation and switches it off. Raises
    /// `ValueError` after `with_moon_eclipse(True)`.
    fn with_shadow_function(&self, function: PyShadowFunction) -> PyResult<Self> {
        crate::force_models::check_conical_shadow(function, self.moon_stated)?;
        Ok(Self {
            inner: self.inner.with_shadow_function(function.into()),
            ..*self
        })
    }

    /// Select the Earth figure for occultation.
    fn with_earth_shadow_model(&self, model: PyEarthShadowModel) -> Self {
        Self {
            inner: self.inner.with_earth_shadow_model(model.into()),
            ..*self
        }
    }

    /// Enable or disable lunar occultation.
    ///
    /// Raises `ValueError` for `True` with `ShadowFunction.CONICAL`.
    fn with_moon_eclipse(&self, enabled: bool) -> PyResult<Self> {
        crate::force_models::check_conical_shadow(self.shadow_function()?, enabled)?;
        Ok(Self {
            inner: self.inner.with_moon_eclipse(enabled),
            moon_stated: enabled,
        })
    }

    /// Configured eclipse lighting function.
    fn shadow_function(&self) -> PyResult<PyShadowFunction> {
        self.inner.shadow_function().try_into()
    }

    /// Configured Earth figure for occultation.
    fn earth_shadow_model(&self) -> PyEarthShadowModel {
        self.inner.earth_shadow_model().into()
    }

    /// Whether the model includes lunar occultation.
    fn moon_eclipse_enabled(&self) -> bool {
        self.inner.moon_eclipse_enabled()
    }

    /// Estimation parameter name for the reflectivity coefficient.
    #[classattr]
    const CR_PARAMETER: &'static str = SolarRadiationPressure::CR_PARAMETER;
    /// Evaluate solar radiation pressure with explicit Sun and Moon positions.
    fn acceleration_with_sun_moon(
        &self,
        sat_pos_km: [f64; 3],
        sun_pos_km: [f64; 3],
        moon_pos_km: [f64; 3],
    ) -> PyResult<[f64; 3]> {
        self.inner
            .acceleration_with_sun_moon(sat_pos_km.into(), sun_pos_km.into(), moon_pos_km.into())
            .map(Into::into)
            .map_err(propagation_error)
    }

    /// Evaluate solar radiation pressure in SI metres per square second using Orekit's eclipse masking.
    fn acceleration_with_orekit_eclipse_m(
        &self,
        sat_pos_m: [f64; 3],
        sun_pos_m: [f64; 3],
        moon_pos_m: [f64; 3],
    ) -> PyResult<[f64; 3]> {
        self.inner
            .acceleration_with_orekit_eclipse_m(
                sat_pos_m.into(),
                sun_pos_m.into(),
                moon_pos_m.into(),
            )
            .map(Into::into)
            .map_err(propagation_error)
    }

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
        with_context(context, |ctx| self.inner.acceleration(state.inner(), ctx)).map(Into::into)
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
    }

    /// Build SRP parameters from reflectivity coefficient and area-to-mass ratio.
    #[new]
    fn new(cr: f64, area_to_mass_m2_kg: f64) -> PyResult<Self> {
        SolarRadiationPressure::new(cr, area_to_mass_m2_kg)
            .map(|inner| Self {
                inner,
                moon_stated: false,
            })
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    /// Build SRP parameters with explicit pressure and astronomical unit constants.
    #[staticmethod]
    fn with_pressure(
        cr: f64,
        area_to_mass_m2_kg: f64,
        pressure_n_m2: f64,
        au_km: f64,
    ) -> PyResult<Self> {
        SolarRadiationPressure::with_pressure(cr, area_to_mass_m2_kg, pressure_n_m2, au_km)
            .map(|inner| Self {
                inner,
                moon_stated: false,
            })
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    /// Build SRP parameters with explicit cross-section, mass, solar pressure, and reference distance in metres.
    #[staticmethod]
    fn with_pressure_and_spacecraft(
        cr: f64,
        area_m2: f64,
        mass_kg: f64,
        pressure_n_m2: f64,
        reference_distance_m: f64,
    ) -> PyResult<Self> {
        SolarRadiationPressure::with_pressure_and_spacecraft(
            cr,
            area_m2,
            mass_kg,
            pressure_n_m2,
            reference_distance_m,
        )
        .map(|inner| Self {
            inner,
            moon_stated: false,
        })
        .map_err(propagation_error)
    }

    /// Reflectivity coefficient.
    #[getter]
    fn cr(&self) -> f64 {
        self.inner.cr()
    }

    /// Area-to-mass ratio, square metres per kilogram.
    #[getter]
    fn area_to_mass_m2_kg(&self) -> f64 {
        self.inner.area_to_mass_m2_kg()
    }

    /// Solar radiation pressure at 1 AU, newtons per square metre.
    #[getter]
    fn pressure_n_m2(&self) -> f64 {
        self.inner.pressure_n_m2()
    }

    /// Astronomical unit used by the inverse-square scale, kilometres.
    #[getter]
    fn au_km(&self) -> f64 {
        self.inner.au_km()
    }

    fn __repr__(&self) -> String {
        format!(
            "SolarRadiationPressure(cr={}, area_to_mass_m2_kg={})",
            self.inner.cr(),
            self.inner.area_to_mass_m2_kg()
        )
    }
}

/// Additive force components for composite numerical propagation.
#[pyclass(module = "sidereon._sidereon", name = "ForceModelComponents")]
#[derive(Clone, Copy)]
pub struct PyForceModelComponents {
    inner: ForceModelComponents,
}

#[pyclass(module = "sidereon._sidereon", name = "TideSystem", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyTideSystem {
    TIDE_FREE,
    ZERO_TIDE,
    MEAN_TIDE,
}

impl From<PyTideSystem> for TideSystem {
    fn from(value: PyTideSystem) -> Self {
        match value {
            PyTideSystem::TIDE_FREE => Self::TideFree,
            PyTideSystem::ZERO_TIDE => Self::ZeroTide,
            PyTideSystem::MEAN_TIDE => Self::MeanTide,
        }
    }
}

impl From<TideSystem> for PyTideSystem {
    fn from(value: TideSystem) -> Self {
        match value {
            TideSystem::TideFree => Self::TIDE_FREE,
            TideSystem::ZeroTide => Self::ZERO_TIDE,
            TideSystem::MeanTide => Self::MEAN_TIDE,
        }
    }
}

#[pymethods]
impl PyTideSystem {
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::TIDE_FREE => "tide_free",
            Self::ZERO_TIDE => "zero_tide",
            Self::MEAN_TIDE => "mean_tide",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl PyForceModelComponents {
    fn inner(&self) -> ForceModelComponents {
        self.inner
    }
}

fn zonal_degree_label(zonal: Option<ZonalGravity>) -> Option<u8> {
    let degrees = zonal?.degrees;
    if degrees.j6 {
        Some(6)
    } else if degrees.j5 {
        Some(5)
    } else if degrees.j4 {
        Some(4)
    } else if degrees.j3 {
        Some(3)
    } else if degrees.j2 {
        Some(2)
    } else {
        None
    }
}

#[pymethods]
impl PyForceModelComponents {
    /// Add cannonball Earth albedo and infrared radiation pressure.
    fn with_earth_radiation_pressure(&self, pressure: &PyEarthRadiationPressure) -> Self {
        Self {
            inner: self.inner.with_earth_radiation_pressure(pressure.0),
        }
    }

    /// Add zonal gravity, in place of one that is there.
    ///
    /// A propagation refuses it together with spherical harmonics.
    fn with_zonal(&self, zonal: &PyZonalGravity) -> Self {
        Self {
            inner: self.inner.with_zonal(zonal.0),
        }
    }

    /// Add the gravity of the Sun, the Moon or both, in place of one that is there.
    fn with_third_body(&self, third_body: &PyThirdBodyGravity) -> Self {
        Self {
            inner: self.inner.with_third_body(third_body.0),
        }
    }

    /// Add the solid tide of the Earth, in place of one that is there.
    ///
    /// A propagation refuses a tide system other than that of the gravity field.
    fn with_solid_earth_tide(&self, tide: &PySolidEarthTideGravity) -> Self {
        Self {
            inner: self.inner.with_solid_earth_tide(tide.0),
        }
    }

    /// Add the pole tide of the Earth, in place of one that is there.
    fn with_solid_earth_pole_tide(&self, tide: &PySolidEarthPoleTideGravity) -> Self {
        Self {
            inner: self.inner.with_solid_earth_pole_tide(tide.0),
        }
    }

    /// Add the relativistic correction, in place of one that is there.
    fn with_relativity(&self, relativity: &PySchwarzschildRelativity) -> Self {
        Self {
            inner: self.inner.with_relativity(relativity.0),
        }
    }

    /// Earth radiation pressure component, if configured.
    #[getter]
    fn earth_radiation_pressure(&self) -> Option<PyEarthRadiationPressure> {
        self.inner
            .earth_radiation_pressure
            .map(PyEarthRadiationPressure)
    }

    /// Build an additive force-component set.
    ///
    /// `tide_system` declares the tide system of zonal coefficients and selects
    /// the solid-Earth-tide correction. It does not transform coefficient values.
    #[new]
    #[pyo3(signature = (
        two_body_mu_km3_s2=None,
        zonal_max_degree=None,
        spherical_harmonic_max_degree=None,
        spherical_harmonic_max_order=None,
        third_body=false,
        solid_earth_tide=false,
        solid_earth_pole_tide=false,
        solar_radiation_pressure=None,
        relativity=false,
        tide_system=PyTideSystem::TIDE_FREE,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        two_body_mu_km3_s2: Option<f64>,
        zonal_max_degree: Option<u8>,
        spherical_harmonic_max_degree: Option<u16>,
        spherical_harmonic_max_order: Option<u16>,
        third_body: bool,
        solid_earth_tide: bool,
        solid_earth_pole_tide: bool,
        solar_radiation_pressure: Option<&PySolarRadiationPressure>,
        relativity: bool,
        tide_system: PyTideSystem,
    ) -> PyResult<Self> {
        let tide_system: TideSystem = tide_system.into();
        let mut inner = ForceModelComponents {
            two_body_mu_km3_s2,
            ..ForceModelComponents::EMPTY
        };
        if let Some(max_degree) = zonal_max_degree {
            let zonal = ZonalGravity {
                degrees: ZonalDegrees::through(max_degree)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
                ..ZonalGravity::default()
            };
            inner.zonal = Some(ZonalGravity {
                coefficients: sidereon::astro::forces::ZonalCoefficients {
                    tide_system,
                    ..zonal.coefficients
                },
                ..zonal
            });
        }
        match (spherical_harmonic_max_degree, spherical_harmonic_max_order) {
            (Some(max_degree), Some(max_order)) => {
                if inner.zonal.is_some() {
                    return Err(PyValueError::new_err(
                        "zonal and spherical harmonic gravity cannot both be selected",
                    ));
                }
                inner.spherical_harmonic = Some(
                    SphericalHarmonicGravityConfig::earth(max_degree, max_order)
                        .map_err(|err| PyValueError::new_err(err.to_string()))?,
                );
                if tide_system != TideSystem::TideFree {
                    return Err(PyValueError::new_err(
                        "embedded EGM96 spherical harmonics use the tide-free system",
                    ));
                }
            }
            (None, None) => {}
            _ => {
                return Err(PyValueError::new_err(
                    "spherical_harmonic_max_degree and spherical_harmonic_max_order must be provided together",
                ));
            }
        }
        if third_body {
            inner.third_body = Some(ThirdBodyGravity::default());
        }
        if solid_earth_tide {
            inner.solid_earth_tide = Some(SolidEarthTideGravity {
                tide_system,
                ..SolidEarthTideGravity::default()
            });
        }
        if solid_earth_pole_tide {
            inner.solid_earth_pole_tide = Some(SolidEarthPoleTideGravity::default());
        }
        inner.solar_radiation_pressure =
            solar_radiation_pressure.map(PySolarRadiationPressure::inner);
        if relativity {
            inner.relativity = Some(SchwarzschildRelativity::default());
        }
        if tide_system != TideSystem::TideFree
            && inner.solid_earth_tide.is_none()
            && inner.zonal.is_none()
        {
            return Err(PyValueError::new_err(
                "a non-default tide system requires zonal gravity or solid Earth tide",
            ));
        }
        Ok(Self { inner })
    }

    /// Empty component set.
    #[staticmethod]
    fn empty() -> Self {
        Self {
            inner: ForceModelComponents::EMPTY,
        }
    }

    /// Canonical Earth central gravity only.
    #[staticmethod]
    fn earth_two_body() -> Self {
        Self {
            inner: ForceModelComponents::earth_two_body(),
        }
    }

    /// Canonical Earth Phase A components, with optional SRP parameters.
    #[staticmethod]
    #[pyo3(signature = (solar_radiation_pressure=None))]
    fn earth_phase_a(solar_radiation_pressure: Option<&PySolarRadiationPressure>) -> Self {
        Self {
            inner: ForceModelComponents::earth_phase_a(
                solar_radiation_pressure.map(PySolarRadiationPressure::inner),
            ),
        }
    }

    /// Central gravity parameter, if central gravity is enabled.
    #[getter]
    fn two_body_mu_km3_s2(&self) -> Option<f64> {
        self.inner.two_body_mu_km3_s2
    }

    /// Highest enabled Earth zonal degree, or `None` when zonals are disabled.
    #[getter]
    fn zonal_max_degree(&self) -> Option<u8> {
        zonal_degree_label(self.inner.zonal)
    }

    /// Highest enabled spherical-harmonic degree, or `None` when disabled.
    #[getter]
    fn spherical_harmonic_max_degree(&self) -> Option<u16> {
        self.inner
            .spherical_harmonic
            .map(|gravity| gravity.max_degree)
    }

    /// Highest enabled spherical-harmonic order, or `None` when disabled.
    #[getter]
    fn spherical_harmonic_max_order(&self) -> Option<u16> {
        self.inner
            .spherical_harmonic
            .map(|gravity| gravity.max_order)
    }

    /// Whether Sun and Moon third-body acceleration is enabled.
    #[getter]
    fn third_body(&self) -> bool {
        self.inner.third_body.is_some()
    }

    /// Whether solid Earth tide geopotential perturbation is enabled.
    #[getter]
    fn solid_earth_tide(&self) -> bool {
        self.inner.solid_earth_tide.is_some()
    }

    /// Whether solid Earth pole tide geopotential perturbation is enabled.
    #[getter]
    fn solid_earth_pole_tide(&self) -> bool {
        self.inner.solid_earth_pole_tide.is_some()
    }

    /// Whether cannonball solar radiation pressure is enabled.
    #[getter]
    fn solar_radiation_pressure(&self) -> bool {
        self.inner.solar_radiation_pressure.is_some()
    }

    /// Whether Schwarzschild relativity is enabled.
    #[getter]
    fn relativity(&self) -> bool {
        self.inner.relativity.is_some()
    }

    #[getter]
    fn tide_system(&self) -> PyTideSystem {
        self.inner
            .solid_earth_tide
            .map(|gravity| gravity.tide_system)
            .or_else(|| self.inner.zonal.map(|zonal| zonal.coefficients.tide_system))
            .unwrap_or(TideSystem::TideFree)
            .into()
    }

    fn __repr__(&self) -> String {
        format!(
            "ForceModelComponents(two_body_mu_km3_s2={:?}, zonal_max_degree={:?}, spherical_harmonic_max_degree={:?}, spherical_harmonic_max_order={:?}, third_body={}, solid_earth_tide={}, solid_earth_pole_tide={}, solar_radiation_pressure={}, relativity={}, tide_system={})",
            self.two_body_mu_km3_s2(),
            self.zonal_max_degree(),
            self.spherical_harmonic_max_degree(),
            self.spherical_harmonic_max_order(),
            self.third_body(),
            self.solid_earth_tide(),
            self.solid_earth_pole_tide(),
            self.solar_radiation_pressure(),
            self.relativity(),
            self.tide_system().label()
        )
    }
}

/// Concrete numerical propagation force selector.
#[pyclass(module = "sidereon._sidereon", name = "ForceModelKind")]
#[derive(Clone, Copy)]
pub struct PyForceModelKind {
    pub(crate) inner: ForceModelKind,
}

impl PyForceModelKind {
    pub(crate) fn inner(&self) -> ForceModelKind {
        self.inner
    }
}

#[pymethods]
impl PyForceModelKind {
    /// Canonical or custom two-body central gravity.
    #[staticmethod]
    #[pyo3(signature = (mu_km3_s2=None))]
    fn two_body(mu_km3_s2: Option<f64>) -> Self {
        Self {
            inner: PyForceModel::TWO_BODY.to_kind(mu_km3_s2),
        }
    }

    /// Canonical or custom Earth two-body plus J2 gravity. Each of
    /// `mu_km3_s2`, `re_km` (reference equatorial radius) and `j2` (zonal
    /// coefficient) replaces the canonical Earth value when given.
    #[staticmethod]
    #[pyo3(signature = (mu_km3_s2=None, re_km=None, j2=None))]
    fn two_body_j2(mu_km3_s2: Option<f64>, re_km: Option<f64>, j2: Option<f64>) -> Self {
        let mut inner = PyForceModel::TWO_BODY_J2.to_kind(mu_km3_s2);
        if let ForceModelKind::TwoBodyJ2 {
            re_km: radius,
            j2: coefficient,
            ..
        } = &mut inner
        {
            if let Some(re_km) = re_km {
                *radius = re_km;
            }
            if let Some(j2) = j2 {
                *coefficient = j2;
            }
        }
        Self { inner }
    }

    /// Additive force model from component switches.
    #[staticmethod]
    fn composite(components: &PyForceModelComponents) -> Self {
        Self {
            inner: ForceModelKind::composite(components.inner()),
        }
    }

    /// Canonical Earth Phase A force set, with optional SRP parameters.
    #[staticmethod]
    #[pyo3(signature = (solar_radiation_pressure=None))]
    fn earth_phase_a(solar_radiation_pressure: Option<&PySolarRadiationPressure>) -> Self {
        Self {
            inner: ForceModelKind::earth_phase_a(
                solar_radiation_pressure.map(PySolarRadiationPressure::inner),
            ),
        }
    }

    /// Canonical Earth Phase B force set with embedded EGM96 harmonics.
    #[staticmethod]
    #[pyo3(signature = (max_degree, max_order, solar_radiation_pressure=None))]
    fn earth_phase_b(
        max_degree: u16,
        max_order: u16,
        solar_radiation_pressure: Option<&PySolarRadiationPressure>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ForceModelKind::earth_phase_b(
                max_degree,
                max_order,
                solar_radiation_pressure.map(PySolarRadiationPressure::inner),
            )
            .map_err(|err| PyValueError::new_err(err.to_string()))?,
        })
    }

    /// Stable lowercase selector label.
    #[getter]
    fn label(&self) -> &'static str {
        match self.inner {
            ForceModelKind::TwoBody { .. } => "two_body",
            ForceModelKind::TwoBodyJ2 { .. } => "two_body_j2",
            ForceModelKind::Composite { .. } => "composite",
        }
    }

    fn __repr__(&self) -> String {
        format!("ForceModelKind.{}()", self.label())
    }
}

fn force_kind_from_any(
    obj: Option<&Bound<'_, PyAny>>,
    mu_km3_s2: Option<f64>,
) -> PyResult<ForceModelKind> {
    let Some(obj) = obj else {
        return Ok(PyForceModel::TWO_BODY.to_kind(mu_km3_s2));
    };
    if let Ok(kind) = obj.extract::<PyRef<'_, PyForceModelKind>>() {
        if mu_km3_s2.is_some() {
            return Err(PyValueError::new_err(
                "mu_km3_s2 may only be used with ForceModel.TWO_BODY or ForceModel.TWO_BODY_J2",
            ));
        }
        return Ok(kind.inner());
    }
    if let Ok(model) = obj.extract::<PyForceModel>() {
        return Ok(model.to_kind(mu_km3_s2));
    }
    let label = obj.extract::<String>()?;
    match label.as_str() {
        "two_body" => Ok(PyForceModel::TWO_BODY.to_kind(mu_km3_s2)),
        "two_body_j2" => Ok(PyForceModel::TWO_BODY_J2.to_kind(mu_km3_s2)),
        "earth_phase_a" => {
            if mu_km3_s2.is_some() {
                return Err(PyValueError::new_err(
                    "mu_km3_s2 may only be used with ForceModel.TWO_BODY or ForceModel.TWO_BODY_J2",
                ));
            }
            Ok(ForceModelKind::earth_phase_a(None))
        }
        other => Err(PyValueError::new_err(format!(
            "unknown force_model {other:?}; expected a ForceModel, ForceModelKind, \"two_body\", \"two_body_j2\", or \"earth_phase_a\""
        ))),
    }
}

/// A force-model argument of the covariance-transport calls: a
/// [`PyForceModel`] selector (or its label), resolved with `mu_km3_s2`, or a
/// concrete [`PyForceModelKind`].
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy)]
pub(crate) enum ForceModelArgument {
    Model(PyForceModel),
    Kind(ForceModelKind),
}

impl ForceModelArgument {
    pub(crate) fn extract(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(kind) = obj.extract::<PyRef<'_, PyForceModelKind>>() {
            return Ok(Self::Kind(kind.inner()));
        }
        extract_force_model(obj).map(Self::Model)
    }

    /// The concrete force model; `mu_km3_s2` applies only to a selector.
    pub(crate) fn resolve(self, mu_km3_s2: Option<f64>) -> PyResult<ForceModelKind> {
        match self {
            Self::Model(model) => Ok(model.to_kind(mu_km3_s2)),
            Self::Kind(_) if mu_km3_s2.is_some() => Err(PyValueError::new_err(
                "mu_km3_s2 may only be used with ForceModel.TWO_BODY or ForceModel.TWO_BODY_J2",
            )),
            Self::Kind(kind) => Ok(kind),
        }
    }
}

/// Numerical propagation integrator.
#[pyclass(module = "sidereon._sidereon", name = "Integrator", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(clippy::upper_case_acronyms)]
pub enum PyIntegrator {
    /// Dormand-Prince 5(4) adaptive integrator.
    DP54,
    /// Fixed-step fourth-order Runge-Kutta integrator.
    RK4,
}

impl PyIntegrator {
    fn from_label(value: &str) -> PyResult<Self> {
        match value {
            "dp54" => Ok(Self::DP54),
            "rk4" => Ok(Self::RK4),
            other => Err(PyValueError::new_err(format!(
                "unknown integrator {other:?}; expected \"dp54\" or \"rk4\""
            ))),
        }
    }
}

impl From<PyIntegrator> for IntegratorKind {
    fn from(integrator: PyIntegrator) -> Self {
        match integrator {
            PyIntegrator::DP54 => IntegratorKind::Dp54,
            PyIntegrator::RK4 => IntegratorKind::Rk4,
        }
    }
}

#[pymethods]
impl PyIntegrator {
    /// Stable lowercase selector accepted as a string alias.
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            PyIntegrator::DP54 => "dp54",
            PyIntegrator::RK4 => "rk4",
        }
    }

    fn __repr__(&self) -> &'static str {
        match self {
            PyIntegrator::DP54 => "Integrator.DP54",
            PyIntegrator::RK4 => "Integrator.RK4",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

pub(crate) fn extract_integrator(obj: &Bound<'_, PyAny>) -> PyResult<PyIntegrator> {
    if let Ok(integrator) = obj.extract::<PyIntegrator>() {
        return Ok(integrator);
    }
    PyIntegrator::from_label(&obj.extract::<String>()?)
}

pub(crate) fn extract_explicit_integrator(
    obj: &Bound<'_, PyAny>,
) -> PyResult<Option<PyIntegrator>> {
    extract_integrator(obj).map(Some)
}

/// A geodetic ground station: WGS84 latitude/longitude in degrees and altitude
/// in metres. Pass to [`Tle.look_angles`].
#[pyclass(module = "sidereon._sidereon", name = "GroundStation")]
#[derive(Clone)]
pub struct PyGroundStation {
    inner: GroundStation,
}

impl PyGroundStation {
    /// The core ground station this handle wraps, for sibling binding modules.
    pub(crate) fn core(&self) -> GroundStation {
        self.inner
    }
}

#[pymethods]
impl PyGroundStation {
    #[new]
    #[pyo3(signature = (latitude_deg, longitude_deg, altitude_m))]
    fn new(latitude_deg: f64, longitude_deg: f64, altitude_m: f64) -> Self {
        Self {
            inner: GroundStation {
                latitude_deg,
                longitude_deg,
                altitude_m,
            },
        }
    }

    #[getter]
    fn latitude_deg(&self) -> f64 {
        self.inner.latitude_deg
    }

    #[getter]
    fn longitude_deg(&self) -> f64 {
        self.inner.longitude_deg
    }

    #[getter]
    fn altitude_m(&self) -> f64 {
        self.inner.altitude_m
    }

    fn __repr__(&self) -> String {
        format!(
            "GroundStation(latitude_deg={}, longitude_deg={}, altitude_m={})",
            self.inner.latitude_deg, self.inner.longitude_deg, self.inner.altitude_m
        )
    }
}

/// One result per epoch of a propagation with a [`DecayLatch`].
#[pyclass(module = "sidereon._sidereon", name = "DecayLatchPropagation")]
pub struct PyDecayLatchPropagation {
    positions_km: Vec<[f64; 3]>,
    velocities_km_s: Vec<[f64; 3]>,
    errors: Vec<Option<String>>,
}

#[pymethods]
impl PyDecayLatchPropagation {
    /// TEME positions, `(n_epochs, 3)`, kilometres; NaN where `errors` has a text.
    #[getter]
    fn position_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.positions_km)
    }

    /// TEME velocities, `(n_epochs, 3)`, km/s; NaN where `errors` has a text.
    #[getter]
    fn velocity_km_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.velocities_km_s)
    }

    /// Per epoch, why it has no state, or `None`.
    #[getter]
    fn errors(&self) -> Vec<Option<String>> {
        self.errors.clone()
    }

    /// Number of epochs asked for.
    #[getter]
    fn epoch_count(&self) -> usize {
        self.errors.len()
    }

    fn __len__(&self) -> usize {
        self.errors.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "DecayLatchPropagation(epoch_count={}, failed={})",
            self.errors.len(),
            self.errors.iter().flatten().count()
        )
    }
}

/// TEME states from a batched SGP4 propagation: `position_km` and
/// `velocity_km_s` as numpy `float64` arrays of shape `(n_epochs, 3)`.
#[pyclass(module = "sidereon._sidereon", name = "TlePropagation")]
pub struct PyTlePropagation {
    positions_km: Vec<[f64; 3]>,
    velocities_km_s: Vec<[f64; 3]>,
}

impl PyTlePropagation {
    fn from_predictions(predictions: Vec<sidereon::sgp4::Prediction>) -> Self {
        Self {
            positions_km: predictions.iter().map(|p| p.position).collect(),
            velocities_km_s: predictions.iter().map(|p| p.velocity).collect(),
        }
    }
}

#[pymethods]
impl PyTlePropagation {
    /// TEME positions as a numpy array of shape `(n_epochs, 3)`, kilometres.
    #[getter]
    fn position_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.positions_km)
    }

    /// TEME velocities as a numpy array of shape `(n_epochs, 3)`, km/s.
    #[getter]
    fn velocity_km_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.velocities_km_s)
    }

    /// Number of epochs propagated.
    #[getter]
    fn epoch_count(&self) -> usize {
        self.positions_km.len()
    }

    fn __len__(&self) -> usize {
        self.positions_km.len()
    }

    fn __repr__(&self) -> String {
        format!("TlePropagation(epoch_count={})", self.positions_km.len())
    }
}

/// Topocentric look angle from a ground station to a satellite at one epoch.
#[pyclass(module = "sidereon._sidereon", name = "LookAngle", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyLookAngle {
    inner: CoreLookAngle,
}

impl From<CoreLookAngle> for PyLookAngle {
    fn from(inner: CoreLookAngle) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyLookAngle {
    /// Azimuth in degrees, clockwise from north, in `[0, 360)`.
    #[getter]
    fn azimuth_deg(&self) -> f64 {
        self.inner.azimuth_deg
    }

    /// Elevation in degrees above the horizon.
    #[getter]
    fn elevation_deg(&self) -> f64 {
        self.inner.elevation_deg
    }

    /// Slant range in kilometres.
    #[getter]
    fn range_km(&self) -> f64 {
        self.inner.range_km
    }

    fn __eq__(&self, other: &PyLookAngle) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "LookAngle(azimuth_deg={:.4}, elevation_deg={:.4}, range_km={:.4})",
            self.inner.azimuth_deg, self.inner.elevation_deg, self.inner.range_km
        )
    }
}

/// Topocentric look angles from a batched arc: `azimuth_deg`, `elevation_deg`
/// (each numpy `float64` of shape `(n_epochs,)`), and `range_km`.
#[pyclass(module = "sidereon._sidereon", name = "LookAngles")]
pub struct PyLookAngles {
    azimuth_deg: Vec<f64>,
    elevation_deg: Vec<f64>,
    range_km: Vec<f64>,
    ut1_degraded: Option<&'static str>,
}

impl PyLookAngles {
    fn from_validated(looks: Validated<Vec<CoreLookAngle>>) -> Self {
        Self {
            azimuth_deg: looks.value.iter().map(|l| l.azimuth_deg).collect(),
            elevation_deg: looks.value.iter().map(|l| l.elevation_deg).collect(),
            range_km: looks.value.iter().map(|l| l.range_km).collect(),
            ut1_degraded: looks.degraded.map(degrade_reason_label),
        }
    }
}

#[pymethods]
impl PyLookAngles {
    /// Why an epoch is outside the UT1 table, `"before_coverage"` or `"after_coverage"`,
    /// for the first such epoch; `None` for epochs inside it.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.ut1_degraded
    }

    /// Azimuth in degrees, clockwise from north, as a numpy array `(n_epochs,)`.
    #[getter]
    fn azimuth_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.azimuth_deg)
    }

    /// Elevation in degrees above the horizon, as a numpy array `(n_epochs,)`.
    #[getter]
    fn elevation_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.elevation_deg)
    }

    /// Slant range in kilometres, as a numpy array `(n_epochs,)`.
    #[getter]
    fn range_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.range_km)
    }

    /// Number of epochs evaluated.
    #[getter]
    fn epoch_count(&self) -> usize {
        self.azimuth_deg.len()
    }

    fn __len__(&self) -> usize {
        self.azimuth_deg.len()
    }

    fn __repr__(&self) -> String {
        format!("LookAngles(epoch_count={})", self.azimuth_deg.len())
    }
}

/// Per-epoch topocentric visibility for one TLE plus the pass list over the
/// grid window.
///
/// `epoch_unix_us` is the UTC unix-microsecond input grid. `azimuth_deg`,
/// `elevation_deg`, and `range_km` have shape `(n_epochs,)`; `visible` is true
/// where `elevation_deg >= elevation_mask_deg`. `passes` is computed by the
/// core pass finder over `[epoch_unix_us[0], epoch_unix_us[-1]]`.
#[pyclass(module = "sidereon._sidereon", name = "VisibilitySeries")]
pub struct PyVisibilitySeries {
    epochs_unix_us: Vec<i64>,
    azimuth_deg: Vec<f64>,
    elevation_deg: Vec<f64>,
    range_km: Vec<f64>,
    visible: Vec<bool>,
    passes: Vec<PySatellitePass>,
    exact_passes: Vec<PyExactSatellitePass>,
}

#[pymethods]
impl PyVisibilitySeries {
    /// Epoch grid, UTC unix microseconds, as a numpy `int64` array `(n_epochs,)`.
    #[getter]
    fn epoch_unix_us<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_slice(py, &self.epochs_unix_us)
    }

    /// Azimuth in degrees clockwise from north, shape `(n_epochs,)`.
    #[getter]
    fn azimuth_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.azimuth_deg)
    }

    /// Elevation in degrees above the horizon, shape `(n_epochs,)`.
    #[getter]
    fn elevation_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.elevation_deg)
    }

    /// Slant range in kilometres, shape `(n_epochs,)`.
    #[getter]
    fn range_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.range_km)
    }

    /// Boolean visibility mask, shape `(n_epochs,)`.
    #[getter]
    fn visible<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        PyArray1::from_slice(py, &self.visible)
    }

    /// Dense pass-finder results over the epoch-grid window.
    #[getter]
    fn passes(&self) -> Vec<PySatellitePass> {
        self.passes.clone()
    }

    /// Full-precision pass-finder results over the epoch-grid window.
    #[getter]
    fn exact_passes(&self) -> Vec<PyExactSatellitePass> {
        self.exact_passes.clone()
    }

    /// Number of epochs evaluated.
    #[getter]
    fn epoch_count(&self) -> usize {
        self.epochs_unix_us.len()
    }

    /// Number of passes found over the epoch-grid window.
    #[getter]
    fn pass_count(&self) -> usize {
        self.passes.len()
    }

    fn __len__(&self) -> usize {
        self.epochs_unix_us.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "VisibilitySeries(epoch_count={}, pass_count={})",
            self.epochs_unix_us.len(),
            self.passes.len()
        )
    }
}

/// A satellite pass over a ground station: acquisition of signal (rise above the
/// elevation mask), loss of signal (set below it), the culmination time, and the
/// elevation at culmination. Times are unix microseconds (UTC), matching the
/// epoch convention used by [`Tle.propagate`] / [`Tle.look_angles`].
#[pyclass(module = "sidereon._sidereon", name = "SatellitePass")]
#[derive(Clone, Copy)]
pub struct PySatellitePass {
    aos_unix_us: i64,
    los_unix_us: i64,
    culmination_unix_us: i64,
    max_elevation_deg: f64,
}

#[pymethods]
impl PySatellitePass {
    /// Acquisition of signal (rise above the mask), unix microseconds UTC.
    #[getter]
    fn aos_unix_us(&self) -> i64 {
        self.aos_unix_us
    }

    /// Loss of signal (set below the mask), unix microseconds UTC.
    #[getter]
    fn los_unix_us(&self) -> i64 {
        self.los_unix_us
    }

    /// Culmination (maximum elevation) time, unix microseconds UTC.
    #[getter]
    fn culmination_unix_us(&self) -> i64 {
        self.culmination_unix_us
    }

    /// Elevation at culmination, degrees.
    #[getter]
    fn max_elevation_deg(&self) -> f64 {
        self.max_elevation_deg
    }

    /// Pass duration (LOS minus AOS), seconds.
    #[getter]
    fn duration_s(&self) -> f64 {
        (self.los_unix_us - self.aos_unix_us) as f64 / 1.0e6
    }

    fn __repr__(&self) -> String {
        format!(
            "SatellitePass(aos_unix_us={}, los_unix_us={}, culmination_unix_us={}, max_elevation_deg={:.4})",
            self.aos_unix_us, self.los_unix_us, self.culmination_unix_us, self.max_elevation_deg
        )
    }
}

/// A satellite pass over a ground station with full-precision event instants.
///
/// Interior rise, culmination, and set events (`aos`, `culmination`, `los`)
/// are split-Julian-date [`ClockInstant`] values in `TimeScale.TT`; events
/// clipped to the window boundaries are exact `TimeScale.UTC` instants.
#[pyclass(module = "sidereon._sidereon", name = "ExactSatellitePass", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyExactSatellitePass {
    inner: CoreExactSatellitePass,
}

impl From<CoreExactSatellitePass> for PyExactSatellitePass {
    fn from(inner: CoreExactSatellitePass) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyExactSatellitePass {
    /// Acquisition of signal (rise above the mask) as a full-precision instant.
    #[getter]
    fn aos(&self) -> PyClockInstant {
        PyClockInstant::from_core(self.inner.aos)
    }

    /// Loss of signal (set below the mask) as a full-precision instant.
    #[getter]
    fn los(&self) -> PyClockInstant {
        PyClockInstant::from_core(self.inner.los)
    }

    /// Culmination (maximum elevation) time as a full-precision instant.
    #[getter]
    fn culmination(&self) -> PyClockInstant {
        PyClockInstant::from_core(self.inner.culmination)
    }

    /// Elevation at culmination, degrees.
    #[getter]
    fn max_elevation_deg(&self) -> f64 {
        self.inner.max_elevation_deg
    }

    /// Project the three event instants onto UTC unix microseconds as a
    /// [`SatellitePass`], or `None` if any event instant cannot be converted.
    #[allow(clippy::wrong_self_convention)]
    fn to_utc_pass(&self) -> Option<PySatellitePass> {
        self.inner.to_utc_pass().map(|pass| to_py_pass(&pass))
    }

    fn __eq__(&self, other: &PyExactSatellitePass) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "ExactSatellitePass(aos={}, los={}, culmination={}, max_elevation_deg={:.4})",
            self.aos().__repr__(),
            self.los().__repr__(),
            self.culmination().__repr__(),
            self.inner.max_elevation_deg
        )
    }
}

fn to_py_pass(pass: &sidereon::passes::SatellitePass) -> PySatellitePass {
    PySatellitePass {
        aos_unix_us: pass.aos.unix_microseconds(),
        los_unix_us: pass.los.unix_microseconds(),
        culmination_unix_us: pass.culmination.unix_microseconds(),
        max_elevation_deg: pass.max_elevation_deg,
    }
}

/// One satellite above a ground station's horizon at a single instant.
///
/// `catalog_number` is the identity supplied for the corresponding satellite
/// (its `ids[i]`). `azimuth_deg` / `elevation_deg` are topocentric degrees and
/// `range_km` is the slant range; `position_km` is the satellite's TEME position
/// `(3,)` in kilometres at the instant. Returned by [`visible_from_satellites`].
#[pyclass(module = "sidereon._sidereon", name = "VisibleSatellite")]
pub struct PyVisibleSatellite {
    catalog_number: String,
    azimuth_deg: f64,
    elevation_deg: f64,
    range_km: f64,
    position_km: [f64; 3],
    ut1_degraded: Option<&'static str>,
}

impl PyVisibleSatellite {
    fn from_core(v: VisibleSatellite, ut1_degraded: Option<&'static str>) -> Self {
        Self {
            catalog_number: v.catalog_number,
            azimuth_deg: v.azimuth_deg,
            elevation_deg: v.elevation_deg,
            range_km: v.range_km,
            position_km: v.position_km,
            ut1_degraded,
        }
    }
}

#[pymethods]
impl PyVisibleSatellite {
    /// Why an epoch is outside the UT1 table, `"before_coverage"` or `"after_coverage"`,
    /// for the first such epoch; `None` for epochs inside it.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.ut1_degraded
    }

    /// The caller-supplied identity for this satellite (its `ids[i]`).
    #[getter]
    fn catalog_number(&self) -> String {
        self.catalog_number.clone()
    }

    /// Topocentric azimuth, degrees clockwise from north.
    #[getter]
    fn azimuth_deg(&self) -> f64 {
        self.azimuth_deg
    }

    /// Topocentric elevation, degrees above the horizon.
    #[getter]
    fn elevation_deg(&self) -> f64 {
        self.elevation_deg
    }

    /// Slant range to the satellite, kilometres.
    #[getter]
    fn range_km(&self) -> f64 {
        self.range_km
    }

    /// Satellite TEME position at the instant, numpy `(3,)` array, kilometres.
    #[getter]
    fn position_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.position_km)
    }

    fn __repr__(&self) -> String {
        format!(
            "VisibleSatellite(catalog_number={:?}, azimuth_deg={:.4}, elevation_deg={:.4}, range_km={:.4})",
            self.catalog_number, self.azimuth_deg, self.elevation_deg, self.range_km
        )
    }
}

/// A TLE line whose column 69 did not confirm its checksum.
///
/// `line_label` is `"line 1"` or `"line 2"`. `kind` is `"mismatch"` (a digit
/// that differs from the checksum, in `expected`), `"not_digit"` (another
/// character, in `found`) or `"missing"` (the line ends before column 69).
/// `computed` is the checksum of columns 1-68, or of as many as the line has.
/// A strict read refuses a mismatch and a non-digit; a lenient read reports
/// them here. A missing checksum is reported under both.
#[pyclass(module = "sidereon._sidereon", name = "ChecksumWarning")]
#[derive(Clone, PartialEq)]
pub struct PyChecksumWarning {
    line_label: &'static str,
    kind: ChecksumWarningKind,
    computed: u8,
}

#[pymethods]
impl PyChecksumWarning {
    /// Which line the finding is on: `"line 1"` or `"line 2"`.
    #[getter]
    fn line_label(&self) -> &'static str {
        self.line_label
    }

    /// What column 69 held: `"mismatch"`, `"not_digit"` or `"missing"`.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.kind {
            ChecksumWarningKind::Mismatch { .. } => "mismatch",
            ChecksumWarningKind::NotDigit { .. } => "not_digit",
            ChecksumWarningKind::Missing => "missing",
        }
    }

    /// The checksum digit found in column 69, for a `"mismatch"`.
    #[getter]
    fn expected(&self) -> Option<u8> {
        match self.kind {
            ChecksumWarningKind::Mismatch { expected } => Some(expected),
            _ => None,
        }
    }

    /// The character found in column 69, for a `"not_digit"`.
    #[getter]
    fn found(&self) -> Option<String> {
        match self.kind {
            ChecksumWarningKind::NotDigit { found } => Some(found.to_string()),
            _ => None,
        }
    }

    /// The checksum digit recomputed from columns 1-68.
    #[getter]
    fn computed(&self) -> u8 {
        self.computed
    }

    fn __repr__(&self) -> String {
        format!(
            "ChecksumWarning(line_label={:?}, kind={:?}, computed={})",
            self.line_label,
            self.kind(),
            self.computed
        )
    }

    fn __eq__(&self, other: &PyChecksumWarning) -> bool {
        self == other
    }
}

impl From<&ChecksumWarning> for PyChecksumWarning {
    fn from(w: &ChecksumWarning) -> Self {
        Self {
            line_label: w.line_label,
            kind: w.kind,
            computed: w.computed,
        }
    }
}

fn vec3_from_vec(name: &str, values: Vec<f64>) -> PyResult<[f64; 3]> {
    let array: [f64; 3] = values
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must have length 3")))?;
    if !array.iter().all(|value| value.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "{name} must contain only finite values"
        )));
    }
    Ok(array)
}

fn extract_loss(obj: &Bound<'_, PyAny>) -> PyResult<PyLoss> {
    if let Ok(loss) = obj.extract::<PyLoss>() {
        return Ok(loss);
    }
    PyLoss::from_label(&obj.extract::<String>()?)
}

/// Robust loss selector for TLE fitting.
#[pyclass(module = "sidereon._sidereon", name = "Loss", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyLoss {
    LINEAR,
    SOFT_L1,
    HUBER,
    CAUCHY,
    ARCTAN,
}

crate::engine_default!(PyLoss: trust_region_least_squares::loss::Loss = trust_region_least_squares::loss::Loss::default(), [LINEAR, SOFT_L1, HUBER, CAUCHY, ARCTAN]);

/// Refuse a loss scale that a linear loss would leave out. A scale that is not a
/// positive finite number is left to the engine, which names the reason.
pub(crate) fn check_loss_scale(name: &str, scale: f64, default: f64, linear: bool) -> PyResult<()> {
    if linear && scale != default && scale.is_finite() && scale > 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} applies only with a loss other than linear"
        )));
    }
    Ok(())
}

impl PyLoss {
    pub(crate) fn from_label(value: &str) -> PyResult<Self> {
        match value {
            "linear" => Ok(Self::LINEAR),
            "soft_l1" => Ok(Self::SOFT_L1),
            "huber" => Ok(Self::HUBER),
            "cauchy" => Ok(Self::CAUCHY),
            "arctan" => Ok(Self::ARCTAN),
            other => Err(PyValueError::new_err(format!(
                "unknown loss {other:?}; expected linear, soft_l1, huber, cauchy, or arctan"
            ))),
        }
    }

    pub(crate) fn to_trf_loss(self) -> CoreLoss {
        match self {
            Self::LINEAR => CoreLoss::Linear,
            Self::SOFT_L1 => CoreLoss::SoftL1,
            Self::HUBER => CoreLoss::Huber,
            Self::CAUCHY => CoreLoss::Cauchy,
            Self::ARCTAN => CoreLoss::Arctan,
        }
    }
}

impl From<PyLoss> for CoreLoss {
    fn from(loss: PyLoss) -> Self {
        match loss {
            PyLoss::LINEAR => CoreLoss::Linear,
            PyLoss::SOFT_L1 => CoreLoss::SoftL1,
            PyLoss::HUBER => CoreLoss::Huber,
            PyLoss::CAUCHY => CoreLoss::Cauchy,
            PyLoss::ARCTAN => CoreLoss::Arctan,
        }
    }
}

#[pymethods]
impl PyLoss {
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::LINEAR => "linear",
            Self::SOFT_L1 => "soft_l1",
            Self::HUBER => "huber",
            Self::CAUCHY => "cauchy",
            Self::ARCTAN => "arctan",
        }
    }

    fn __repr__(&self) -> &'static str {
        match self {
            Self::LINEAR => "Loss.LINEAR",
            Self::SOFT_L1 => "Loss.SOFT_L1",
            Self::HUBER => "Loss.HUBER",
            Self::CAUCHY => "Loss.CAUCHY",
            Self::ARCTAN => "Loss.ARCTAN",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// TLE fit parameter scaling selector.
#[pyclass(module = "sidereon._sidereon", name = "XScale")]
#[derive(Clone)]
pub struct PyXScale {
    inner: XScale,
}

impl PyXScale {
    fn inner(&self) -> XScale {
        self.inner.clone()
    }
}

#[pymethods]
impl PyXScale {
    #[staticmethod]
    fn unit() -> Self {
        Self {
            inner: XScale::Unit,
        }
    }

    #[staticmethod]
    fn jac() -> Self {
        Self { inner: XScale::Jac }
    }

    #[staticmethod]
    fn values(values: Vec<f64>) -> PyResult<Self> {
        if values.is_empty()
            || values
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(PyValueError::new_err(
                "x_scale values must be finite positive numbers",
            ));
        }
        Ok(Self {
            inner: XScale::Values(values),
        })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            XScale::Unit => "unit",
            XScale::Values(_) => "values",
            XScale::Jac => "jac",
        }
    }

    #[getter]
    fn scale_values(&self) -> Option<Vec<f64>> {
        match &self.inner {
            XScale::Values(values) => Some(values.clone()),
            XScale::Unit | XScale::Jac => None,
        }
    }

    fn __repr__(&self) -> String {
        format!("XScale(kind={:?})", self.kind())
    }
}

/// One target TEME sample for inverse SGP4 fitting.
#[pyclass(module = "sidereon._sidereon", name = "FitSample")]
#[derive(Clone, Copy)]
pub struct PyFitSample {
    inner: FitSample,
}

#[pymethods]
impl PyFitSample {
    #[new]
    #[pyo3(signature = (
        jd_whole,
        jd_fraction,
        position_teme_km,
        velocity_teme_km_s=None,
    ))]
    fn new(
        jd_whole: f64,
        jd_fraction: f64,
        position_teme_km: Vec<f64>,
        velocity_teme_km_s: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: FitSample {
                epoch: Sgp4JulianDate(jd_whole, jd_fraction),
                position_teme_km: vec3_from_vec("position_teme_km", position_teme_km)?,
                velocity_teme_km_s: velocity_teme_km_s
                    .map(|value| vec3_from_vec("velocity_teme_km_s", value))
                    .transpose()?,
            },
        })
    }

    #[getter]
    fn jd_whole(&self) -> f64 {
        self.inner.epoch.0
    }

    #[getter]
    fn jd_fraction(&self) -> f64 {
        self.inner.epoch.1
    }

    #[getter]
    fn position_teme_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.position_teme_km)
    }

    #[getter]
    fn velocity_teme_km_s<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .velocity_teme_km_s
            .map(|velocity| PyArray1::from_slice(py, &velocity))
    }

    fn __repr__(&self) -> String {
        format!(
            "FitSample(jd_whole={}, jd_fraction={})",
            self.inner.epoch.0, self.inner.epoch.1
        )
    }
}

/// Selector for the fitted TLE epoch.
#[pyclass(module = "sidereon._sidereon", name = "FitEpoch")]
#[derive(Clone, Copy)]
pub struct PyFitEpoch {
    inner: FitEpoch,
}

impl PyFitEpoch {
    fn inner(&self) -> FitEpoch {
        self.inner
    }
}

#[pymethods]
impl PyFitEpoch {
    #[staticmethod]
    fn midpoint() -> Self {
        Self {
            inner: FitEpoch::Midpoint,
        }
    }

    #[staticmethod]
    fn first() -> Self {
        Self {
            inner: FitEpoch::First,
        }
    }

    #[staticmethod]
    fn last() -> Self {
        Self {
            inner: FitEpoch::Last,
        }
    }

    #[staticmethod]
    fn sample(index: usize) -> Self {
        Self {
            inner: FitEpoch::Sample(index),
        }
    }

    #[staticmethod]
    fn jd(jd_whole: f64, jd_fraction: f64) -> Self {
        Self {
            inner: FitEpoch::Jd(Sgp4JulianDate(jd_whole, jd_fraction)),
        }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            FitEpoch::Midpoint => "midpoint",
            FitEpoch::First => "first",
            FitEpoch::Last => "last",
            FitEpoch::Sample(_) => "sample",
            FitEpoch::Jd(_) => "jd",
        }
    }

    #[getter]
    fn sample_index(&self) -> Option<usize> {
        match self.inner {
            FitEpoch::Sample(index) => Some(index),
            _ => None,
        }
    }

    #[getter]
    fn jd_pair(&self) -> Option<(f64, f64)> {
        match self.inner {
            FitEpoch::Jd(epoch) => Some((epoch.0, epoch.1)),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        format!("FitEpoch(kind={:?})", self.kind())
    }
}

/// Metadata carried into fitted TLE and OMM encodings.
#[pyclass(module = "sidereon._sidereon", name = "TleFitMetadata")]
#[derive(Clone)]
pub struct PyTleFitMetadata {
    inner: TleMetadata,
}

impl PyTleFitMetadata {
    fn inner(&self) -> TleMetadata {
        self.inner.clone()
    }
}

#[pymethods]
impl PyTleFitMetadata {
    #[new]
    #[pyo3(signature = (
        catalog_number=sidereon_core::astro::sgp4::TleMetadata::default().catalog_number,
        classification=sidereon_core::astro::sgp4::TleMetadata::default().classification,
        international_designator=sidereon_core::astro::sgp4::TleMetadata::default().international_designator,
        element_set_number=sidereon_core::astro::sgp4::TleMetadata::default().element_set_number,
        rev_at_epoch=sidereon_core::astro::sgp4::TleMetadata::default().rev_at_epoch,
        object_name=sidereon_core::astro::sgp4::TleMetadata::default().object_name,
    ), text_signature = "(catalog_number=0, classification=\"U\", international_designator=\"\", element_set_number=999, rev_at_epoch=0, object_name=\"\")")]
    fn new(
        catalog_number: u32,
        classification: String,
        international_designator: String,
        element_set_number: i32,
        rev_at_epoch: i64,
        object_name: String,
    ) -> Self {
        Self {
            inner: TleMetadata {
                catalog_number,
                classification,
                international_designator,
                element_set_number,
                rev_at_epoch,
                object_name,
            },
        }
    }

    #[getter]
    fn catalog_number(&self) -> u32 {
        self.inner.catalog_number
    }

    #[getter]
    fn classification(&self) -> &str {
        &self.inner.classification
    }

    #[getter]
    fn international_designator(&self) -> &str {
        &self.inner.international_designator
    }

    #[getter]
    fn element_set_number(&self) -> i32 {
        self.inner.element_set_number
    }

    #[getter]
    fn rev_at_epoch(&self) -> i64 {
        self.inner.rev_at_epoch
    }

    #[getter]
    fn object_name(&self) -> &str {
        &self.inner.object_name
    }

    fn __repr__(&self) -> String {
        format!(
            "TleFitMetadata(catalog_number={}, object_name={:?})",
            self.inner.catalog_number, self.inner.object_name
        )
    }
}

/// Diagnostics from inverse SGP4 fitting.
#[pyclass(module = "sidereon._sidereon", name = "FitStatistics")]
#[derive(Clone)]
pub struct PyFitStatistics {
    inner: FitStatistics,
}

#[pymethods]
impl PyFitStatistics {
    #[getter]
    fn rms_position_km(&self) -> f64 {
        self.inner.rms_position_km
    }

    #[getter]
    fn max_position_km(&self) -> f64 {
        self.inner.max_position_km
    }

    #[getter]
    fn rms_position_axes_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.rms_position_axes_km)
    }

    #[getter]
    fn rms_velocity_km_s(&self) -> Option<f64> {
        self.inner.rms_velocity_km_s
    }

    #[getter]
    fn tle_rms_position_km(&self) -> f64 {
        self.inner.tle_rms_position_km
    }

    #[getter]
    fn status(&self) -> i32 {
        self.inner.status
    }

    #[getter]
    fn nfev(&self) -> usize {
        self.inner.nfev
    }

    #[getter]
    fn njev(&self) -> usize {
        self.inner.njev
    }

    #[getter]
    fn cost(&self) -> f64 {
        self.inner.cost
    }

    #[getter]
    fn optimality(&self) -> f64 {
        self.inner.optimality
    }

    #[getter]
    fn bstar_observable(&self) -> bool {
        self.inner.bstar_observable
    }

    #[getter]
    fn seed_refine_passes(&self) -> usize {
        self.inner.seed_refine_passes
    }

    fn __repr__(&self) -> String {
        format!(
            "FitStatistics(rms_position_km={}, bstar_observable={})",
            self.inner.rms_position_km, self.inner.bstar_observable
        )
    }
}

/// Fitted SGP4 element set plus TLE and OMM encodings.
#[pyclass(module = "sidereon._sidereon", name = "TleFit")]
#[derive(Clone)]
pub(crate) struct PyTleFit {
    pub(crate) inner: TleFit,
}

impl PyTleFit {
    fn elements(&self) -> &ElementSet {
        &self.inner.elements
    }
}

#[pymethods]
impl PyTleFit {
    #[getter]
    fn line1(&self) -> &str {
        &self.inner.line1
    }

    #[getter]
    fn line2(&self) -> &str {
        &self.inner.line2
    }

    #[getter]
    fn omm(&self) -> PyOmm {
        PyOmm::from_inner(self.inner.omm.clone())
    }

    #[getter]
    fn stats(&self) -> PyFitStatistics {
        PyFitStatistics {
            inner: self.inner.stats.clone(),
        }
    }

    #[getter]
    fn jd_whole(&self) -> f64 {
        self.elements().epoch.0
    }

    #[getter]
    fn jd_fraction(&self) -> f64 {
        self.elements().epoch.1
    }

    #[getter]
    fn bstar(&self) -> f64 {
        self.elements().bstar
    }

    /// First mean-motion derivative field (TLE ṅ/2, rev/day^2), `None` when
    /// the element set does not state it.
    #[getter]
    fn mean_motion_dot(&self) -> Option<f64> {
        self.elements().mean_motion_dot
    }

    /// Second mean-motion derivative field (TLE n̈/6, rev/day^3), `None`
    /// when the element set does not state it.
    #[getter]
    fn mean_motion_double_dot(&self) -> Option<f64> {
        self.elements().mean_motion_double_dot
    }

    #[getter]
    fn eccentricity(&self) -> f64 {
        self.elements().eccentricity
    }

    #[getter]
    fn argument_of_perigee_deg(&self) -> f64 {
        self.elements().argument_of_perigee_deg
    }

    #[getter]
    fn inclination_deg(&self) -> f64 {
        self.elements().inclination_deg
    }

    #[getter]
    fn mean_anomaly_deg(&self) -> f64 {
        self.elements().mean_anomaly_deg
    }

    #[getter]
    fn mean_motion_rev_per_day(&self) -> f64 {
        self.elements().mean_motion_rev_per_day
    }

    #[getter]
    fn right_ascension_deg(&self) -> f64 {
        self.elements().right_ascension_deg
    }

    /// Catalog number of the fitted element set, `None` when it states none.
    #[getter]
    fn catalog_number(&self) -> Option<u32> {
        self.elements().catalog_number
    }

    /// Days since 1949-12-31 00:00 UTC used by the OMM SGP4 initialization
    /// path, or `None` when the exact split epoch side channel is used.
    #[getter]
    fn omm_epoch_days(&self) -> Option<f64> {
        self.elements().omm_epoch_days
    }

    fn to_lines(&self) -> (String, String) {
        (self.inner.line1.clone(), self.inner.line2.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "TleFit(catalog_number={:?}, rms_position_km={})",
            self.elements().catalog_number,
            self.inner.stats.rms_position_km
        )
    }
}

/// CCSDS header values for a fitted OMM.
#[pyclass(module = "sidereon._sidereon", name = "FitOmmHeader")]
#[derive(Clone)]
pub struct PyFitOmmHeader {
    inner: sidereon_core::astro::sgp4::fit::FitOmmHeader,
}

#[pymethods]
impl PyFitOmmHeader {
    #[new]
    fn new(creation_date: String, originator: String) -> Self {
        Self {
            inner: sidereon_core::astro::sgp4::fit::FitOmmHeader {
                creation_date,
                originator,
            },
        }
    }
    /// Actual message creation date in CCSDS UTC date-time form.
    #[getter]
    fn creation_date(&self) -> &str {
        &self.inner.creation_date
    }
    /// Organization or system that produced the fitted message.
    #[getter]
    fn originator(&self) -> &str {
        &self.inner.originator
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

/// Fit a TLE to a TEME state arc.
///
/// `f_scale` applies only with a `loss` other than linear and `velocity_weight_s`
/// only with `use_velocity`; a value stated without them raises `ValueError`.
/// `subproblem` is the method of the trust-region step.
#[pyfunction]
#[pyo3(signature = (
    samples,
    *,
    epoch = None,
    fit_bstar = sidereon_core::astro::sgp4::FitConfig::default().fit_bstar,
    bstar_seed = sidereon_core::astro::sgp4::FitConfig::default().bstar_seed,
    use_velocity = sidereon_core::astro::sgp4::FitConfig::default().use_velocity,
    velocity_weight_s = None,
    weights = None,
    opsmode = PyOpsMode::default(),
    ftol = None,
    xtol = None,
    gtol = None,
    max_nfev = None,
    x_scale = None,
    loss = PyLoss::default(),
    f_scale = sidereon_core::astro::sgp4::FitConfig::default().f_scale,
    metadata = None,
    omm_header = None,
    subproblem = crate::least_squares::PyTrustRegionSubproblem::default(),
), text_signature = "(samples, *, epoch=None, fit_bstar=True, bstar_seed=0.0, use_velocity=True, velocity_weight_s=None, weights=None, opsmode=..., ftol=None, xtol=None, gtol=None, max_nfev=None, x_scale=None, loss=..., f_scale=1.0, metadata=None, omm_header=None, subproblem=...)")]
#[allow(clippy::too_many_arguments)]
fn fit_tle(
    py: Python<'_>,
    samples: Vec<Py<PyFitSample>>,
    epoch: Option<Py<PyFitEpoch>>,
    fit_bstar: bool,
    bstar_seed: f64,
    use_velocity: bool,
    velocity_weight_s: Option<f64>,
    weights: Option<Vec<f64>>,
    #[pyo3(from_py_with = extract_opsmode)] opsmode: PyOpsMode,
    ftol: Option<f64>,
    xtol: Option<f64>,
    gtol: Option<f64>,
    max_nfev: Option<usize>,
    x_scale: Option<Py<PyXScale>>,
    #[pyo3(from_py_with = extract_loss)] loss: PyLoss,
    f_scale: f64,
    metadata: Option<Py<PyTleFitMetadata>>,
    omm_header: Option<Py<PyFitOmmHeader>>,
    subproblem: crate::least_squares::PyTrustRegionSubproblem,
) -> PyResult<PyTleFit> {
    check_loss_scale(
        "f_scale",
        f_scale,
        FitConfig::default().f_scale,
        loss == PyLoss::LINEAR,
    )?;
    if velocity_weight_s.is_some() && !use_velocity {
        return Err(PyValueError::new_err(
            "velocity_weight_s applies only with use_velocity=True",
        ));
    }
    let samples: Vec<FitSample> = samples.iter().map(|s| s.borrow(py).inner).collect();
    let config = FitConfig::default()
        .with_epoch(
            epoch
                .as_ref()
                .map(|value| value.borrow(py).inner())
                .unwrap_or_default(),
        )
        .with_fit_bstar(fit_bstar)
        .with_bstar_seed(bstar_seed)
        .with_use_velocity(use_velocity)
        .with_velocity_weight_s(velocity_weight_s)
        .with_weights(weights)
        .with_opsmode(opsmode.into())
        .with_ftol(ftol)
        .with_xtol(xtol)
        .with_gtol(gtol)
        .with_max_nfev(max_nfev)
        .with_x_scale(x_scale.as_ref().map(|value| value.borrow(py).inner()))
        .with_loss(loss.into())
        .with_f_scale(f_scale)
        .with_metadata(
            metadata
                .as_ref()
                .map(|value| value.borrow(py).inner())
                .unwrap_or_default(),
        )
        .with_omm_header(
            omm_header
                .as_ref()
                .map(|value| value.borrow(py).inner.clone()),
        )
        .with_subproblem(subproblem.into());
    let inner = crate::gil::release(py, move || core_fit_tle(&samples, &config))
        .map_err(|error| crate::tle_fit_error_detail::tle_fit_error(py, error))?;
    Ok(PyTleFit { inner })
}

/// Stateful latch for SGP4 decay-like failures.
#[pyclass(module = "sidereon._sidereon", name = "DecayLatch")]
#[derive(Clone, Copy, Default)]
pub struct PyDecayLatch {
    inner: CoreDecayLatch,
}

#[pymethods]
impl PyDecayLatch {
    /// Construct an empty decay latch.
    #[new]
    fn new() -> Self {
        Self {
            inner: CoreDecayLatch::new(),
        }
    }

    /// First recorded failing epoch in minutes since the TLE epoch.
    #[getter]
    fn first_failing_minutes_since_epoch(&self) -> Option<f64> {
        self.inner.first_failing_epoch().map(|epoch| epoch.0)
    }

    /// Clear the recorded decay state.
    fn clear(&mut self) {
        self.inner.clear();
    }

    fn __repr__(&self) -> String {
        format!(
            "DecayLatch(first_failing_minutes_since_epoch={:?})",
            self.first_failing_minutes_since_epoch()
        )
    }
}

/// A satellite that is initialized for SGP4.
///
/// `Tle` and `OmmSatellite` are satellites of this kind. `Sgp4Satellite(elements)` makes one
/// from an `ElementSet`; it raises `SolveError` for elements that SGP4 refuses. `opsmode`
/// is the operation mode of SGP4. Epochs are a 1-D numpy `int64` array of UTC unix
/// microseconds unless a method says otherwise.
#[pyclass(
    module = "sidereon._sidereon",
    name = "Sgp4Satellite",
    subclass,
    frozen
)]
pub struct PySgp4Satellite {
    satellite: Satellite,
}

impl PySgp4Satellite {
    pub(crate) fn from_satellite(satellite: Satellite) -> Self {
        Self { satellite }
    }

    pub(crate) fn satellite(&self) -> &Satellite {
        &self.satellite
    }

    /// One prediction for each of `count` times, without the GIL for many of them.
    fn states(
        &self,
        py: Python<'_>,
        count: usize,
        long: bool,
        state: impl Fn(usize) -> Result<sidereon::sgp4::Prediction, sidereon::sgp4::Error> + Send + Sync,
    ) -> PyResult<PyTlePropagation> {
        detached_if(long || count >= LONG_SGP4_EPOCHS, || {
            (0..count).map(state).collect::<Result<Vec<_>, _>>()
        })
        .map(PyTlePropagation::from_predictions)
        .map_err(|error| sgp4_solve_error(py, None, &error))
    }
}

#[pymethods]
impl PySgp4Satellite {
    #[new]
    #[pyo3(signature = (elements, *, opsmode=PyOpsMode::default()))]
    fn new(
        py: Python<'_>,
        elements: &PyElementSet,
        #[pyo3(from_py_with = extract_opsmode)] opsmode: PyOpsMode,
    ) -> PyResult<Self> {
        Satellite::from_elements_with_opsmode(&elements.inner, opsmode.into())
            .map(Self::from_satellite)
            .map_err(|error| sgp4_solve_error(py, None, &error))
    }

    /// The elements that SGP4 was initialized with.
    #[getter]
    fn element_set(&self) -> PyElementSet {
        PyElementSet {
            inner: self.satellite.elements().clone(),
        }
    }

    /// The operation mode of SGP4.
    #[getter]
    fn opsmode(&self) -> PyOpsMode {
        self.satellite.opsmode().into()
    }

    /// The epoch of the elements, a split Julian date in UTC.
    #[getter]
    fn epoch(&self) -> PyJulianDate {
        let epoch = self.satellite.epoch_jd();
        PyJulianDate {
            whole: epoch.0,
            fraction: epoch.1,
        }
    }

    /// TEME states at `minutes_since_epoch`, a 1-D numpy `float64` array of minutes since
    /// the epoch of the elements, negative before it.
    ///
    /// A deep-space orbit with a period of 12 or 24 hours is integrated from the epoch in
    /// steps of 720 minutes. `max_resonance_steps` raises `SolveError` for a time that takes
    /// more of them; without it a time far from the epoch can take long.
    #[pyo3(signature = (minutes_since_epoch, *, max_resonance_steps=None))]
    fn propagate_minutes(
        &self,
        py: Python<'_>,
        minutes_since_epoch: PyReadonlyArray1<'_, f64>,
        max_resonance_steps: Option<u64>,
    ) -> PyResult<PyTlePropagation> {
        let minutes = float_values(&minutes_since_epoch)?;
        let long = minutes
            .iter()
            .any(|minutes| minutes.abs() > LONG_SGP4_MINUTES);
        self.states(py, minutes.len(), long, |index| {
            let time = MinutesSinceEpoch(minutes[index]);
            match max_resonance_steps {
                Some(steps) => self.satellite.propagate_with_step_budget(time, steps),
                None => self.satellite.propagate(time),
            }
        })
    }

    /// TEME states at split Julian dates in UTC, two 1-D numpy `float64` arrays of the same
    /// length whose sum is the date in days. Every split is accepted; a whole day and its
    /// fraction keep the most digits.
    fn propagate_jd(
        &self,
        py: Python<'_>,
        jd_whole: PyReadonlyArray1<'_, f64>,
        jd_fraction: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<PyTlePropagation> {
        let dates = split_dates(&jd_whole, &jd_fraction)?;
        let epoch = self.satellite.epoch_jd();
        let long = dates
            .iter()
            .any(|date| (date.0 - epoch.0).abs() * 1440.0 > LONG_SGP4_MINUTES);
        self.states(py, dates.len(), long, |index| {
            self.satellite.propagate_jd(dates[index])
        })
    }

    /// As [`Sgp4Satellite.propagate_with_decay_latch`], at minutes since the epoch.
    fn propagate_minutes_with_decay_latch(
        &self,
        minutes_since_epoch: PyReadonlyArray1<'_, f64>,
        mut latch: PyRefMut<'_, PyDecayLatch>,
    ) -> PyResult<PyDecayLatchPropagation> {
        Ok(latched_states(
            float_values(&minutes_since_epoch)?,
            |minutes| {
                self.satellite
                    .propagate_with_decay_latch(MinutesSinceEpoch(minutes), &mut latch.inner)
            },
        ))
    }

    /// As [`Sgp4Satellite.propagate_with_decay_latch`], at split Julian dates in UTC.
    fn propagate_jd_with_decay_latch(
        &self,
        jd_whole: PyReadonlyArray1<'_, f64>,
        jd_fraction: PyReadonlyArray1<'_, f64>,
        mut latch: PyRefMut<'_, PyDecayLatch>,
    ) -> PyResult<PyDecayLatchPropagation> {
        let dates = split_dates(&jd_whole, &jd_fraction)?;
        Ok(latched_states(dates, |date| {
            self.satellite
                .propagate_jd_with_decay_latch(date, &mut latch.inner)
        }))
    }

    /// Propagate over a 1-D numpy `int64` array of unix-microsecond epochs.
    ///
    /// Returns a [`TlePropagation`] whose `position_km` / `velocity_km_s` are
    /// `(n_epochs, 3)` numpy arrays in the TEME frame.
    fn propagate(
        &self,
        py: Python<'_>,
        epochs_unix_us: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<PyTlePropagation> {
        let instants = instants_from_unix_micros(&epochs_unix_us, EmptyPolicy::Allow)?;
        detached_if(instants.len() >= LONG_SGP4_EPOCHS, || {
            propagate_teme_arc(&self.satellite, &instants)
        })
        .map(PyTlePropagation::from_predictions)
        .map_err(|error| sgp4_solve_error(py, None, &error))
    }

    /// Propagate with a mutable decay latch, with one result per epoch.
    ///
    /// Once a decay-like SGP4 failure is observed, the latch rejects the epochs
    /// past it even if the raw SGP4 call would otherwise return a state. The
    /// states of a rejected epoch are NaN and its entry in `errors` says why; the
    /// other epochs keep their states. `latch` can be passed to later calls.
    fn propagate_with_decay_latch(
        &self,
        epochs_unix_us: PyReadonlyArray1<'_, i64>,
        mut latch: PyRefMut<'_, PyDecayLatch>,
    ) -> PyResult<PyDecayLatchPropagation> {
        let micros = unix_microseconds_slice(&epochs_unix_us, EmptyPolicy::Allow)?;
        Ok(latched_states(micros.to_vec(), |unix_microseconds| {
            self.satellite.propagate_jd_with_decay_latch(
                sgp4_julian_date_from_unix_microseconds(unix_microseconds),
                &mut latch.inner,
            )
        }))
    }

    /// Topocentric az/el/range from `station` over a 1-D numpy `int64` array of
    /// unix-microsecond epochs. `validity` is the rule for epochs outside the UT1 table;
    /// `LookAngles.ut1_degraded` gives the reason for the first of them.
    #[pyo3(signature = (station, epochs_unix_us, *, validity=PyValidityMode::default()))]
    fn look_angles(
        &self,
        py: Python<'_>,
        station: PyGroundStation,
        epochs_unix_us: PyReadonlyArray1<'_, i64>,
        validity: PyValidityMode,
    ) -> PyResult<PyLookAngles> {
        let instants = instants_from_unix_micros(&epochs_unix_us, EmptyPolicy::Allow)?;
        detached_if(instants.len() >= LONG_LOOK_EPOCHS, || {
            look_angle_arc_with_validity(&self.satellite, station.inner, &instants, validity.into())
        })
        .map(PyLookAngles::from_validated)
        .map_err(|error| look_angle_solve_error(py, error))
    }

    /// Topocentric look angle from `station` at one full-precision
    /// [`ClockInstant`], honoring this TLE's configured `OpsMode`.
    fn look_angle_at_instant(
        &self,
        py: Python<'_>,
        station: PyGroundStation,
        instant: &PyClockInstant,
    ) -> PyResult<PyLookAngle> {
        let looks =
            core_look_angle_arc_at_instants(&self.satellite, station.inner, &[instant.to_core()])
                .map_err(|err| look_angle_solve_error(py, err))?;
        Ok(PyLookAngle::from(looks[0]))
    }

    /// [`Tle.look_angle_at_instant`] under an explicit UT1 [`ValidityMode`].
    #[pyo3(signature = (station, instant, *, validity=PyValidityMode::default()))]
    fn look_angle_at_instant_with_validity(
        &self,
        py: Python<'_>,
        station: PyGroundStation,
        instant: &PyClockInstant,
        validity: PyValidityMode,
    ) -> PyResult<(PyLookAngle, Option<&'static str>)> {
        let validated = core_look_angle_arc_at_instants_with_validity(
            &self.satellite,
            station.inner,
            &[instant.to_core()],
            validity.into(),
        )
        .map_err(|err| look_angle_solve_error(py, err))?;
        Ok((
            PyLookAngle::from(validated.value[0]),
            validated.degraded.map(degrade_reason_label),
        ))
    }

    /// Topocentric look angles from `station` over a sequence of full-precision
    /// [`ClockInstant`] epochs, honoring this TLE's configured `OpsMode`.
    fn look_angles_at_instants(
        &self,
        py: Python<'_>,
        station: PyGroundStation,
        instants: Vec<Py<PyClockInstant>>,
    ) -> PyResult<PyLookAngles> {
        let core_instants = extract_clock_instants(py, &instants);
        let looks = core_look_angle_arc_at_instants(&self.satellite, station.inner, &core_instants)
            .map_err(|err| look_angle_solve_error(py, err))?;
        Ok(PyLookAngles::from_validated(Validated::ok(looks)))
    }

    /// [`Tle.look_angles_at_instants`] under an explicit UT1 [`ValidityMode`].
    #[pyo3(signature = (station, instants, *, validity=PyValidityMode::default()))]
    fn look_angles_at_instants_with_validity(
        &self,
        py: Python<'_>,
        station: PyGroundStation,
        instants: Vec<Py<PyClockInstant>>,
        validity: PyValidityMode,
    ) -> PyResult<(PyLookAngles, Option<&'static str>)> {
        let core_instants = extract_clock_instants(py, &instants);
        let validated = core_look_angle_arc_at_instants_with_validity(
            &self.satellite,
            station.inner,
            &core_instants,
            validity.into(),
        )
        .map_err(|err| look_angle_solve_error(py, err))?;
        let looks = PyLookAngles::from_validated(validated);
        let degraded = looks.ut1_degraded;
        Ok((looks, degraded))
    }

    /// Topocentric visibility arrays and pass list over an epoch grid.
    ///
    /// `epochs_unix_us` must be a strictly increasing 1-D numpy `int64` array of
    /// UTC unix microseconds with at least two samples. The azimuth/elevation
    /// geometry is evaluated exactly through the same core path as
    /// [`Tle.look_angles`]. The pass search spans the first through last epochs; it
    /// and what it can miss are those of [`Tle.find_passes`].
    /// A search of more than `1e8` sampling steps raises `SolveError`, and so does
    /// a satellite without an SGP4 state in the whole window.
    #[pyo3(signature = (
        station,
        epochs_unix_us,
        *,
        elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg,
        step_seconds = PassFinderOptions::default().coarse_step_seconds,
        time_tolerance_s = PassFinderOptions::default().time_tolerance_seconds,
    ), text_signature = "($self, station, epochs_unix_us, *, elevation_mask_deg=0.0, step_seconds=..., time_tolerance_s=...)")]
    fn visibility_series(
        &self,
        station: PyGroundStation,
        epochs_unix_us: PyReadonlyArray1<'_, i64>,
        elevation_mask_deg: f64,
        step_seconds: f64,
        time_tolerance_s: f64,
    ) -> PyResult<PyVisibilitySeries> {
        if !elevation_mask_deg.is_finite() {
            return Err(PyValueError::new_err("elevation_mask_deg must be finite"));
        }
        if !step_seconds.is_finite() || step_seconds <= 0.0 {
            return Err(PyValueError::new_err("step_seconds must be positive"));
        }
        if !time_tolerance_s.is_finite() || time_tolerance_s < 0.0 {
            return Err(PyValueError::new_err(
                "time_tolerance_s must be nonnegative",
            ));
        }

        let instants = instants_from_unix_micros(&epochs_unix_us, EmptyPolicy::Reject)?;
        if instants.len() < 2 {
            return Err(PyValueError::new_err(
                "epochs_unix_us must contain at least two samples",
            ));
        }
        if instants.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(PyValueError::new_err(
                "epochs_unix_us must be strictly increasing",
            ));
        }

        let ground_station = station.inner;
        let long = instants.len() >= LONG_LOOK_EPOCHS;
        let looks = detached_if(long, || {
            look_angle_arc(&self.satellite, ground_station, &instants)
        })
        .map_err(to_solve_err)?;
        let options = PassFinderOptions::default()
            .with_elevation_mask_deg(elevation_mask_deg)
            .with_coarse_step_seconds(step_seconds)
            .with_time_tolerance_seconds(time_tolerance_s);
        let passes = detached_if(long, || {
            find_passes_for_satellite(
                &self.satellite,
                ground_station,
                instants[0],
                *instants.last().expect("non-empty instants checked"),
                options,
            )
        })
        .map_err(to_solve_err)?;
        let exact_passes = detached_if(long, || {
            find_exact_passes_for_satellite(
                &self.satellite,
                ground_station,
                instants[0],
                *instants.last().expect("non-empty instants checked"),
                options,
            )
        })
        .map_err(to_solve_err)?;

        Ok(PyVisibilitySeries {
            epochs_unix_us: instants
                .iter()
                .map(|instant| instant.unix_microseconds())
                .collect(),
            azimuth_deg: looks.iter().map(|l| l.azimuth_deg).collect(),
            elevation_deg: looks.iter().map(|l| l.elevation_deg).collect(),
            range_km: looks.iter().map(|l| l.range_km).collect(),
            visible: looks
                .iter()
                .map(|l| visible_at_elevation_mask(l.elevation_deg, elevation_mask_deg))
                .collect(),
            passes: passes.iter().map(to_py_pass).collect(),
            exact_passes: exact_passes
                .into_iter()
                .map(PyExactSatellitePass::from)
                .collect(),
        })
    }

    /// Find passes over `station` in a window of UTC unix microseconds.
    ///
    /// The default search, with `time_tolerance_s` zero, samples by orbital period,
    /// capped by `step_seconds`, and refines the events to 0.5 s. It also finds the
    /// dips below the mask between two maxima, or a maximum and a window end, and for
    /// satellites of at most six revolutions per day at apogee the dips and short
    /// passes between two samples. Dips and passes of at most 0.5 s can be missed.
    ///
    /// A positive `time_tolerance_s` selects crossing refinement by bisection. That
    /// search misses dips and passes that lie between two of its samples, which can be
    /// 30 minutes apart at one revolution per day; a smaller `step_seconds` finds them.
    ///
    /// Returns a list of [`SatellitePass`]. Raises `ValueError` on a
    /// non-positive step or an end before the start, and `SolveError` on a
    /// search of more than `1e8` sampling steps and when SGP4 gives no state in the
    /// window, as after a decay. Equal ends are one instant, which holds no pass.
    #[pyo3(signature = (
        station,
        start_unix_us,
        end_unix_us,
        *,
        elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg,
        step_seconds = PassFinderOptions::default().coarse_step_seconds,
        time_tolerance_s = PassFinderOptions::default().time_tolerance_seconds,
    ), text_signature = "($self, station, start_unix_us, end_unix_us, *, elevation_mask_deg=0.0, step_seconds=..., time_tolerance_s=...)")]
    #[allow(clippy::too_many_arguments)]
    fn find_passes(
        &self,
        py: Python<'_>,
        station: PyGroundStation,
        start_unix_us: i64,
        end_unix_us: i64,
        elevation_mask_deg: f64,
        step_seconds: f64,
        time_tolerance_s: f64,
    ) -> PyResult<Vec<PySatellitePass>> {
        let (start, end) = pass_window(start_unix_us, end_unix_us)?;
        if step_seconds <= 0.0 {
            return Err(PyValueError::new_err("step_seconds must be positive"));
        }

        let options = PassFinderOptions::default()
            .with_elevation_mask_deg(elevation_mask_deg)
            .with_coarse_step_seconds(step_seconds)
            .with_time_tolerance_seconds(time_tolerance_s);
        let passes = detached_if(
            pass_search_is_long(1, start_unix_us, end_unix_us, step_seconds),
            || find_passes_for_satellite(&self.satellite, station.inner, start, end, options),
        )
        .map_err(|err| pass_solve_error(py, err))?;
        Ok(passes.iter().map(to_py_pass).collect())
    }

    /// Find passes over `station` keeping full-precision event instants.
    ///
    /// Raises as [`Tle.find_passes`].
    #[pyo3(signature = (
        station,
        start_unix_us,
        end_unix_us,
        *,
        elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg,
        step_seconds = PassFinderOptions::default().coarse_step_seconds,
        time_tolerance_s = PassFinderOptions::default().time_tolerance_seconds,
    ), text_signature = "($self, station, start_unix_us, end_unix_us, *, elevation_mask_deg=0.0, step_seconds=..., time_tolerance_s=...)")]
    #[allow(clippy::too_many_arguments)]
    fn find_exact_passes(
        &self,
        py: Python<'_>,
        station: PyGroundStation,
        start_unix_us: i64,
        end_unix_us: i64,
        elevation_mask_deg: f64,
        step_seconds: f64,
        time_tolerance_s: f64,
    ) -> PyResult<Vec<PyExactSatellitePass>> {
        let (start, end) = pass_window(start_unix_us, end_unix_us)?;
        let options = make_pass_finder_options(elevation_mask_deg, step_seconds, time_tolerance_s);
        let passes =
            find_exact_passes_for_satellite(&self.satellite, station.inner, start, end, options)
                .map_err(|err| pass_solve_error(py, err))?;
        Ok(passes.into_iter().map(PyExactSatellitePass::from).collect())
    }

    /// [`Tle.find_exact_passes`] under an explicit UT1 [`ValidityMode`], with the
    /// same limit.
    #[pyo3(signature = (
        station,
        start_unix_us,
        end_unix_us,
        *,
        elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg,
        step_seconds = PassFinderOptions::default().coarse_step_seconds,
        time_tolerance_s = PassFinderOptions::default().time_tolerance_seconds,
        validity = PyValidityMode::default(),
    ), text_signature = "($self, station, start_unix_us, end_unix_us, *, elevation_mask_deg=0.0, step_seconds=..., time_tolerance_s=..., validity=...)")]
    #[allow(clippy::too_many_arguments)]
    fn find_exact_passes_with_validity(
        &self,
        py: Python<'_>,
        station: PyGroundStation,
        start_unix_us: i64,
        end_unix_us: i64,
        elevation_mask_deg: f64,
        step_seconds: f64,
        time_tolerance_s: f64,
        validity: PyValidityMode,
    ) -> PyResult<(Vec<PyExactSatellitePass>, Option<&'static str>)> {
        let (start, end) = pass_window(start_unix_us, end_unix_us)?;
        let options = make_pass_finder_options(elevation_mask_deg, step_seconds, time_tolerance_s);
        let validated = find_exact_passes_for_satellite_with_validity(
            &self.satellite,
            station.inner,
            start,
            end,
            options,
            validity.into(),
        )
        .map_err(|err| pass_solve_error(py, err))?;
        Ok((
            validated
                .value
                .into_iter()
                .map(PyExactSatellitePass::from)
                .collect(),
            validated.degraded.map(degrade_reason_label),
        ))
    }

    /// Sub-satellite (ground-track) WGS84 geodetic points over a 1-D numpy
    /// `int64` array of unix-microsecond epochs.
    ///
    /// Returns a list of [`Wgs84Geodetic`] (geodetic latitude/longitude in
    /// radians, ellipsoidal height in metres), one per epoch, computed by the
    /// core `passes::ground_track`: propagate to TEME, TEME->GCRS->ITRS, then the
    /// shared ECEF->geodetic reduction. Same epoch convention as
    /// [`Tle.propagate`] / [`Tle.look_angles`]; the first propagation or frame
    /// error aborts the whole arc.
    fn ground_track(
        &self,
        py: Python<'_>,
        epochs_unix_us: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<Vec<PyWgs84Geodetic>> {
        let instants = instants_from_unix_micros(&epochs_unix_us, EmptyPolicy::Allow)?;
        let track = core_ground_track(&self.satellite, &instants)
            .map_err(|error| look_angle_solve_error(py, error))?;
        Ok(track.into_iter().map(PyWgs84Geodetic::from_core).collect())
    }

    /// [`Sgp4Satellite.ground_track`] under an explicit UT1 [`ValidityMode`], with the reason
    /// for the first epoch outside the UT1 table or `None`.
    #[pyo3(signature = (epochs_unix_us, *, validity=PyValidityMode::default()))]
    fn ground_track_with_validity(
        &self,
        py: Python<'_>,
        epochs_unix_us: PyReadonlyArray1<'_, i64>,
        validity: PyValidityMode,
    ) -> PyResult<(Vec<PyWgs84Geodetic>, Option<&'static str>)> {
        let instants = instants_from_unix_micros(&epochs_unix_us, EmptyPolicy::Allow)?;
        let track = detached_if(instants.len() >= LONG_LOOK_EPOCHS, || {
            ground_track_with_validity(&self.satellite, &instants, validity.into())
        })
        .map_err(|error| look_angle_solve_error(py, error))?;
        Ok((
            track
                .value
                .into_iter()
                .map(PyWgs84Geodetic::from_core)
                .collect(),
            track.degraded.map(degrade_reason_label),
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "Sgp4Satellite(catalog_number={}, opsmode={})",
            self.satellite
                .elements()
                .catalog_number
                .map_or_else(|| "None".to_owned(), |number| number.to_string()),
            self.opsmode().__repr__()
        )
    }
}

/// Propagation-ready satellite initialized from a CCSDS OMM, by `Omm.to_satellite`.
#[pyclass(
    module = "sidereon._sidereon",
    name = "OmmSatellite",
    extends = PySgp4Satellite,
    frozen
)]
pub(crate) struct PyOmmSatellite;

impl PyOmmSatellite {
    pub(crate) fn from_satellite(py: Python<'_>, satellite: Satellite) -> PyResult<Py<Self>> {
        Py::new(py, (Self, PySgp4Satellite::from_satellite(satellite)))
    }
}

#[pymethods]
impl PyOmmSatellite {
    fn __repr__(&self) -> &'static str {
        "OmmSatellite()"
    }
}

fn float_values(values: &PyReadonlyArray1<'_, f64>) -> PyResult<Vec<f64>> {
    let copy = aligned_f64_copy(values)?;
    Ok(copy.as_ref().unwrap_or(values).as_array().to_vec())
}

/// The split Julian dates of two arrays.
fn split_dates(
    whole: &PyReadonlyArray1<'_, f64>,
    fraction: &PyReadonlyArray1<'_, f64>,
) -> PyResult<Vec<Sgp4JulianDate>> {
    let (whole, fraction) = (float_values(whole)?, float_values(fraction)?);
    if whole.len() != fraction.len() {
        return Err(PyValueError::new_err(format!(
            "jd_whole and jd_fraction must have equal lengths, got {} and {}",
            whole.len(),
            fraction.len()
        )));
    }
    Ok(whole
        .into_iter()
        .zip(fraction)
        .map(|(whole, fraction)| Sgp4JulianDate(whole, fraction))
        .collect())
}

/// One state or error for each time, in order, which the latch depends on.
fn latched_states<T>(
    times: Vec<T>,
    mut state: impl FnMut(T) -> Result<sidereon::sgp4::Prediction, sidereon::sgp4::DecayLatchedError>,
) -> PyDecayLatchPropagation {
    let mut out = PyDecayLatchPropagation {
        positions_km: Vec::with_capacity(times.len()),
        velocities_km_s: Vec::with_capacity(times.len()),
        errors: Vec::with_capacity(times.len()),
    };
    for time in times {
        let (position, velocity, error) = match state(time) {
            Ok(prediction) => (prediction.position, prediction.velocity, None),
            Err(err) => ([f64::NAN; 3], [f64::NAN; 3], Some(err.to_string())),
        };
        out.positions_km.push(position);
        out.velocities_km_s.push(velocity);
        out.errors.push(error);
    }
    out
}

/// A parsed two-line element set, ready to propagate.
///
/// Construct from the two TLE lines. `opsmode` selects the SGP4 operation mode:
/// `OpsMode.IMPROVED` (default) or `OpsMode.AFSPC`, which reproduces systems
/// that run that mode. Element fields are exposed as read-only properties; the
/// `propagate` and `look_angles` methods take a 1-D numpy `int64` array of unix
/// microseconds (e.g. `np.asarray(times, "datetime64[us]").astype("int64")`).
#[pyclass(
    module = "sidereon._sidereon",
    name = "Tle",
    extends = PySgp4Satellite,
    frozen
)]
pub struct PyTle {
    elements: TleElements,
    checksum_warnings: Vec<ChecksumWarning>,
}

impl PyTle {
    /// The catalog number as the lines state it.
    pub(crate) fn catalog_field(&self) -> &str {
        &self.elements.catalog_number
    }
}

#[pymethods]
impl PyTle {
    /// Parsed fixed-column element fields.
    #[getter]
    fn elements(&self) -> crate::sgp4_elements::PyTleElements {
        crate::sgp4_elements::PyTleElements {
            inner: self.elements.clone(),
        }
    }
    #[new]
    #[pyo3(signature = (line1, line2, opsmode=PyOpsMode::default(), *, policy=PyTlePolicy::default()))]
    fn new(
        line1: &str,
        line2: &str,
        #[pyo3(from_py_with = extract_opsmode)] opsmode: PyOpsMode,
        policy: PyTlePolicy,
    ) -> PyResult<(Self, PySgp4Satellite)> {
        let mode = CoreOpsMode::from(opsmode);
        let policy = TlePolicy::from(policy);
        let parsed = parse_tle_lines_with_policy(line1, line2, policy).map_err(to_tle_err)?;
        let (satellite, _) =
            Satellite::from_tle_with_policy(line1, line2, mode, policy).map_err(to_tle_err)?;
        Ok((
            Self {
                elements: parsed.elements,
                checksum_warnings: parsed.checksum_warnings,
            },
            PySgp4Satellite::from_satellite(satellite),
        ))
    }

    /// Re-encode the parsed elements as the two 69-character TLE lines (with
    /// checksums), via the engine's `tle::encode`. For a well-formed input the
    /// round-trip is character-exact.
    fn to_lines(&self) -> PyResult<(String, String)> {
        encode_tle_lines(&self.elements).map_err(to_tle_err)
    }

    /// Checksum findings the read accepted, as a list of [`ChecksumWarning`]:
    /// a line with no column 69 under either policy, and under
    /// `TlePolicy.LENIENT` also a mismatching or non-digit column 69. Empty
    /// when both lines' checksums confirm them.
    #[getter]
    fn checksum_warnings(&self) -> Vec<PyChecksumWarning> {
        self.checksum_warnings
            .iter()
            .map(PyChecksumWarning::from)
            .collect()
    }

    /// NORAD catalog number (as recorded in the TLE).
    #[getter]
    fn catalog_number(&self) -> String {
        self.elements.catalog_number.clone()
    }

    /// Classification character (`U`/`C`/`S`).
    #[getter]
    fn classification(&self) -> String {
        self.elements.classification.clone()
    }

    /// International designator (COSPAR ID).
    #[getter]
    fn international_designator(&self) -> String {
        self.elements.international_designator.clone()
    }

    /// Four-digit epoch year.
    #[getter]
    fn epoch_year(&self) -> i32 {
        self.elements.epoch_year
    }

    /// Fractional day-of-year of the epoch.
    #[getter]
    fn epoch_day_of_year(&self) -> f64 {
        self.elements.epoch_day_of_year
    }

    /// Inclination in degrees.
    #[getter]
    fn inclination_deg(&self) -> f64 {
        self.elements.inclination_deg
    }

    /// Right ascension of the ascending node, degrees.
    #[getter]
    fn raan_deg(&self) -> f64 {
        self.elements.raan_deg
    }

    /// Orbital eccentricity (dimensionless).
    #[getter]
    fn eccentricity(&self) -> f64 {
        self.elements.eccentricity
    }

    /// Argument of perigee, degrees.
    #[getter]
    fn arg_perigee_deg(&self) -> f64 {
        self.elements.arg_perigee_deg
    }

    /// Mean anomaly at epoch, degrees.
    #[getter]
    fn mean_anomaly_deg(&self) -> f64 {
        self.elements.mean_anomaly_deg
    }

    /// Mean motion, revolutions per day.
    #[getter]
    fn mean_motion_rev_per_day(&self) -> f64 {
        self.elements.mean_motion
    }

    /// First derivative of mean motion (rev/day^2).
    #[getter]
    fn mean_motion_dot(&self) -> f64 {
        self.elements.mean_motion_dot
    }

    /// Second derivative of mean motion (rev/day^3).
    #[getter]
    fn mean_motion_double_dot(&self) -> f64 {
        self.elements.mean_motion_double_dot
    }

    /// B* drag term (TLE dimensionless convention).
    #[getter]
    fn bstar(&self) -> f64 {
        self.elements.bstar
    }

    /// Revolution number at epoch, `None` when the field is blank.
    #[getter]
    fn rev_number(&self) -> Option<i32> {
        self.elements.rev_number
    }

    /// Element-set number, `None` when the field is blank.
    #[getter]
    fn elset_number(&self) -> Option<i32> {
        self.elements.elset_number
    }

    /// Ephemeris type (column 63), `None` when the column is blank.
    #[getter]
    fn ephemeris_type(&self) -> Option<i32> {
        self.elements.ephemeris_type
    }

    /// The eight characters of the B* field as read, written back by
    /// `to_lines` while they decode to exactly `bstar`.
    #[getter]
    fn bstar_text(&self) -> Option<String> {
        self.elements.bstar_text.clone()
    }

    /// The eight characters of the second-derivative field as read.
    #[getter]
    fn mean_motion_double_dot_text(&self) -> Option<String> {
        self.elements.mean_motion_double_dot_text.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "Tle(catalog_number={:?}, epoch_year={}, epoch_day_of_year={:.8}, inclination_deg={:.4})",
            self.elements.catalog_number,
            self.elements.epoch_year,
            self.elements.epoch_day_of_year,
            self.elements.inclination_deg
        )
    }
}

/// A named satellite from a parsed TLE file: a [`Tle`] paired with its name
/// line.
#[pyclass(module = "sidereon._sidereon", name = "NamedTle")]
pub struct PyNamedTle {
    name: String,
    tle: Py<PyTle>,
    line_number: usize,
}

#[pymethods]
impl PyNamedTle {
    /// The name line preceding the element set (a leading CelesTrak `0 ` marker
    /// stripped). Empty when the record was a bare 2-line set with no name.
    #[getter]
    fn name(&self) -> String {
        self.name.clone()
    }

    /// The parsed satellite, ready to `propagate` / `look_angles`. Its
    /// `checksum_warnings` are the findings the file's policy accepted.
    #[getter]
    fn tle(&self, py: Python<'_>) -> Py<PyTle> {
        self.tle.clone_ref(py)
    }

    /// One-based line number of the record's line 1 in the file text.
    #[getter]
    fn line_number(&self) -> usize {
        self.line_number
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let catalog = self.tle.borrow(py).elements.catalog_number.clone();
        format!(
            "NamedTle(name={:?}, catalog_number={:?})",
            self.name, catalog
        )
    }
}

/// A stretch of a TLE file the reader did not turn into a satellite.
///
/// `issue` is `"invalid"` (a line 1 and line 2 whose element set the TLE
/// grammar, the checksum policy or SGP4 initialization refused, with the
/// reason in `message`), `"missing_line2"`, `"orphan_line2"` or
/// `"orphan_name"`.
#[pyclass(module = "sidereon._sidereon", name = "RejectedTleRecord")]
#[derive(Clone)]
pub struct PyRejectedTleRecord {
    inner: RejectedTleRecord,
}

#[pymethods]
impl PyRejectedTleRecord {
    /// One-based line number of the first rejected line: the name line when
    /// the record had one, otherwise its line 1 or line 2.
    #[getter]
    fn line_number(&self) -> usize {
        self.inner.line_number
    }

    /// The name line belonging to the rejected lines, empty when there was
    /// none.
    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    /// Why the lines were rejected.
    #[getter]
    fn issue(&self) -> &'static str {
        match self.inner.issue {
            TleRecordIssue::Invalid(_) => "invalid",
            TleRecordIssue::MissingLine2 => "missing_line2",
            TleRecordIssue::OrphanLine2 => "orphan_line2",
            TleRecordIssue::OrphanName => "orphan_name",
        }
    }

    /// The reason as the core states it.
    #[getter]
    fn message(&self) -> String {
        self.inner.issue.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "RejectedTleRecord(line_number={}, issue={:?}, message={:?})",
            self.inner.line_number,
            self.issue(),
            self.message()
        )
    }
}

/// The result of parsing a multi-record TLE file: the satellites that parsed,
/// and every other non-blank line with the reason it did not.
#[pyclass(module = "sidereon._sidereon", name = "TleFile")]
pub struct PyTleFile {
    satellites: Vec<Py<PyNamedTle>>,
    rejected: Vec<RejectedTleRecord>,
}

#[pymethods]
impl PyTleFile {
    /// The successfully parsed satellites, in file order, as [`NamedTle`].
    #[getter]
    fn satellites(&self, py: Python<'_>) -> Vec<Py<PyNamedTle>> {
        self.satellites.iter().map(|s| s.clone_ref(py)).collect()
    }

    /// Every rejected record, stray line and orphan name line, in file
    /// order, as [`RejectedTleRecord`].
    #[getter]
    fn rejected(&self) -> Vec<PyRejectedTleRecord> {
        self.rejected
            .iter()
            .cloned()
            .map(|inner| PyRejectedTleRecord { inner })
            .collect()
    }

    /// The number of entries in `rejected`.
    #[getter]
    fn skipped(&self) -> usize {
        self.rejected.len()
    }

    /// Number of satellites that parsed successfully.
    fn __len__(&self) -> usize {
        self.satellites.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "TleFile(satellites={}, rejected={})",
            self.satellites.len(),
            self.rejected.len()
        )
    }
}

/// Parse a multi-record TLE file (CelesTrak / Space-Track style) into satellites
/// paired with their names.
///
/// Handles, in a single pass, bare 2-line element sets, 3-line sets (a name line
/// followed by lines 1 and 2), and CelesTrak `0 NAME` name lines. Blank lines,
/// CRLF endings, and surrounding whitespace are tolerated. A record that fails,
/// a stray line 1 or line 2 and a name line with no element set after it are
/// listed in `TleFile.rejected` with their line numbers and reasons; the rest
/// of the file is still read.
///
/// `opsmode` selects the SGP4 operation mode (default `OpsMode.IMPROVED`); each
/// returned [`Tle`] is initialized with it. `policy` selects the checksum
/// policy (default `TlePolicy.STRICT`, which rejects a record whose checksum
/// disagrees).
#[pyfunction]
#[pyo3(signature = (text, *, opsmode=PyOpsMode::default(), policy=PyTlePolicy::default()))]
fn parse_tle_file(
    py: Python<'_>,
    text: &str,
    #[pyo3(from_py_with = extract_opsmode)] opsmode: PyOpsMode,
    policy: PyTlePolicy,
) -> PyResult<PyTleFile> {
    let mode = CoreOpsMode::from(opsmode);
    let policy = TlePolicy::from(policy);
    let parsed = parse_tle_file_with_policy(text, mode, policy);
    let mut satellites = Vec::with_capacity(parsed.satellites.len());
    for named in parsed.satellites {
        // The core already initialized this satellite with `mode` under
        // `policy`; wrap it directly (no re-init) and recover the element
        // fields by re-reading its source lines under the same policy.
        let elements =
            parse_tle_lines_with_policy(named.satellite.line1(), named.satellite.line2(), policy)
                .map_err(to_tle_err)?;
        let tle = Py::new(
            py,
            (
                PyTle {
                    elements: elements.elements,
                    checksum_warnings: named.checksum_warnings,
                },
                PySgp4Satellite::from_satellite(named.satellite),
            ),
        )?;
        satellites.push(Py::new(
            py,
            PyNamedTle {
                name: named.name,
                tle,
                line_number: named.line_number,
            },
        )?);
    }
    Ok(PyTleFile {
        satellites,
        rejected: parsed.rejected,
    })
}

/// An ephemeris from numerical state-vector propagation: the requested output
/// epochs plus the Cartesian state at each, as numpy `float64` arrays.
#[pyclass(module = "sidereon._sidereon", name = "Ephemeris")]
pub struct PyEphemeris {
    times_s: Vec<f64>,
    positions_km: Vec<[f64; 3]>,
    velocities_km_s: Vec<[f64; 3]>,
}

#[pymethods]
impl PyEphemeris {
    /// The output epochs (TDB seconds), as a numpy array of shape `(n,)`.
    #[getter]
    fn times_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.times_s)
    }

    /// ECI positions as a numpy array of shape `(n, 3)`, kilometres.
    #[getter]
    fn position_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.positions_km)
    }

    /// ECI velocities as a numpy array of shape `(n, 3)`, km/s.
    #[getter]
    fn velocity_km_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.velocities_km_s)
    }

    /// The full state ephemeris as a single `(n, 6)` numpy array whose columns
    /// are `[x, y, z, vx, vy, vz]` (km, km/s) -- times by states.
    #[getter]
    fn states<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let rows: Vec<[f64; 6]> = self
            .positions_km
            .iter()
            .zip(self.velocities_km_s.iter())
            .map(|(p, v)| [p[0], p[1], p[2], v[0], v[1], v[2]])
            .collect();
        rows6_to_array(py, &rows)
    }

    /// Number of output epochs.
    #[getter]
    fn epoch_count(&self) -> usize {
        self.times_s.len()
    }

    fn __len__(&self) -> usize {
        self.times_s.len()
    }

    fn __repr__(&self) -> String {
        format!("Ephemeris(epoch_count={})", self.times_s.len())
    }
}

/// Numerically propagate an ECI Cartesian state and sample it at a grid of
/// epochs.
///
/// `position_km` and `velocity_km_s` are length-3 numpy arrays; `times_s` is a
/// 1-D numpy `float64` array of absolute TDB epochs (seconds) at which to sample
/// the trajectory, monotonic in the propagation direction. The propagator
/// evaluates the configured gravity and optional fixed or table-driven drag,
/// then sums `additional_forces` in list order. Omit `integrator` for automatic
/// method selection, or pass `Integrator.DP54` or `Integrator.RK4` directly.
/// The `method` keyword overrides that selection.
/// `mu_km3_s2` sets the gravitational parameter of `ForceModel.TWO_BODY` and
/// `ForceModel.TWO_BODY_J2`. A `ForceModelKind` and the label `"earth_phase_a"`
/// have their own, and a `mu_km3_s2` given beside them raises `ValueError`.
/// `context`, a `PropagationContext`, states the orientation of the Earth, which spherical
/// harmonics with an order above 0 and the tides of the Earth take, and a DE ephemeris for
/// the Sun and the Moon. Its `ut1_departure` tells after the call whether the orientation
/// left the UT1 table.
/// The tolerance and step keywords are forwarded to the integrator. Bad input
/// (wrong array length, unknown selector, non-positive step) raises
/// `ValueError`; a propagation failure raises `SidereonError`.
#[pyfunction]
#[pyo3(signature = (
    epoch_s,
    position_km,
    velocity_km_s,
    times_s,
    *,
    force_model = None,
    integrator = None,
    method = IntegrationMethodArgument::Omitted,
    abs_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().abs_tol,
    rel_tol = sidereon_core::astro::propagator::api::IntegratorOptions::default().rel_tol,
    initial_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().initial_step,
    min_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().min_step,
    max_step_s = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_step,
    max_steps = sidereon_core::astro::propagator::api::IntegratorOptions::default().max_steps,
    mu_km3_s2 = None,
    drag = None,
    space_weather_table = None,
    additional_forces = Vec::new(),
    context = None,
), text_signature = "(epoch_s, position_km, velocity_km_s, times_s, *, force_model=None, integrator=None, method=..., abs_tol=1.0e-9, rel_tol=1.0e-12, initial_step_s=60.0, min_step_s=1.0e-6, max_step_s=3600.0, max_steps=1000000, mu_km3_s2=None, drag=None, space_weather_table=None, additional_forces=..., context=None)")]
#[allow(clippy::too_many_arguments)]
fn propagate_state(
    py: Python<'_>,
    epoch_s: f64,
    position_km: PyReadonlyArray1<'_, f64>,
    velocity_km_s: PyReadonlyArray1<'_, f64>,
    times_s: PyReadonlyArray1<'_, f64>,
    force_model: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_explicit_integrator)] integrator: Option<PyIntegrator>,
    #[pyo3(from_py_with = IntegrationMethodArgument::extract)] method: IntegrationMethodArgument,
    abs_tol: f64,
    rel_tol: f64,
    initial_step_s: f64,
    min_step_s: f64,
    max_step_s: f64,
    max_steps: u32,
    mu_km3_s2: Option<f64>,
    drag: Option<Py<PyDragParameters>>,
    space_weather_table: Option<Py<PySpaceWeatherTable>>,
    additional_forces: Vec<Py<PyAny>>,
    context: Option<PyPropagationContext>,
) -> PyResult<PyEphemeris> {
    let position = fixed_array::<3>("position_km", &position_km, FinitePolicy::AllowNonFinite)?;
    let velocity = fixed_array::<3>(
        "velocity_km_s",
        &velocity_km_s,
        FinitePolicy::AllowNonFinite,
    )?;
    let aligned_times = aligned_f64_copy(&times_s)?;
    let times = aligned_times.as_ref().unwrap_or(&times_s);
    let times_vec = times.as_array().iter().copied().collect::<Vec<_>>();
    if initial_step_s <= 0.0 {
        return Err(PyValueError::new_err("initial_step_s must be positive"));
    }
    let drag = drag.map(|value| value.borrow(py).inner());

    let options = IntegratorOptions::default()
        .with_method(method.resolve(integrator.is_some()))
        .with_abs_tol(abs_tol)
        .with_rel_tol(rel_tol)
        .with_initial_step(initial_step_s)
        .with_min_step(min_step_s)
        .with_max_step(max_step_s)
        .with_max_steps(max_steps)
        .with_dense_output(false);

    let initial = sidereon::state::CartesianState::new(epoch_s, position, velocity);
    let force_model = force_kind_from_any(force_model, mu_km3_s2)?;

    let propagator = StatePropagator {
        initial,
        force_model,
        integrator: integrator.unwrap_or(PyIntegrator::DP54).into(),
        options,
        drag,
        space_weather: space_weather_table.map(|table| table.borrow(py).source()),
    };

    let additional_forces: Vec<Arc<dyn CoreForceModel>> = additional_forces
        .iter()
        .map(|force| force_object(force.bind(py)))
        .collect::<PyResult<_>>()?;
    let states = crate::gil::release(py, || {
        with_context(context.as_ref(), |context| {
            propagator.ephemeris_with_additional_forces(&times_vec, &additional_forces, context)
        })
    })?;
    Ok(PyEphemeris {
        times_s: times_vec,
        positions_km: states.iter().map(|s| s.position_array()).collect(),
        velocities_km_s: states.iter().map(|s| s.velocity_array()).collect(),
    })
}

/// TEME states from a batched multi-satellite propagation: `position_km` and
/// `velocity_km_s` as numpy `float64` arrays of shape `(n_satellites, n_epochs,
/// 3)`. Row `i` is satellite `i`'s arc over the shared epoch grid, in the same
/// order as the input TLEs.
#[pyclass(module = "sidereon._sidereon", name = "BatchPropagation")]
pub struct PyBatchPropagation {
    epoch_count: usize,
    positions_km: Vec<Vec<[f64; 3]>>,
    velocities_km_s: Vec<Vec<[f64; 3]>>,
}

impl PyBatchPropagation {
    fn from_results(
        py: Python<'_>,
        epoch_count: usize,
        results: Vec<Result<Vec<sidereon::sgp4::Prediction>, sidereon::sgp4::Error>>,
    ) -> PyResult<Self> {
        let arcs = unwrap_batch(results, |index, error| {
            sgp4_solve_error(py, Some(index), &error)
        })?;
        Ok(Self {
            epoch_count,
            positions_km: arcs
                .iter()
                .map(|arc| arc.iter().map(|p| p.position).collect())
                .collect(),
            velocities_km_s: arcs
                .iter()
                .map(|arc| arc.iter().map(|p| p.velocity).collect())
                .collect(),
        })
    }
}

#[pymethods]
impl PyBatchPropagation {
    /// TEME positions as a numpy array of shape `(n_satellites, n_epochs, 3)`,
    /// kilometres.
    #[getter]
    fn position_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        vec3_rows_to_array3(py, &self.positions_km, self.epoch_count)
    }

    /// TEME velocities as a numpy array of shape `(n_satellites, n_epochs, 3)`,
    /// km/s.
    #[getter]
    fn velocity_km_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        vec3_rows_to_array3(py, &self.velocities_km_s, self.epoch_count)
    }

    /// Number of satellites in the batch.
    #[getter]
    fn satellite_count(&self) -> usize {
        self.positions_km.len()
    }

    /// Number of epochs each satellite was propagated over.
    #[getter]
    fn epoch_count(&self) -> usize {
        self.epoch_count
    }

    fn __len__(&self) -> usize {
        self.positions_km.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "BatchPropagation(satellite_count={}, epoch_count={})",
            self.positions_km.len(),
            self.epoch_count
        )
    }
}

/// Topocentric look angles for a batch of satellites over a shared epoch grid:
/// `azimuth_deg`, `elevation_deg`, and `range_km`, each a numpy `float64` array
/// of shape `(n_satellites, n_epochs)`. Row `i` corresponds to input TLE `i`.
#[pyclass(module = "sidereon._sidereon", name = "BatchLookAngles")]
pub struct PyBatchLookAngles {
    epoch_count: usize,
    azimuth_deg: Vec<Vec<f64>>,
    elevation_deg: Vec<Vec<f64>>,
    range_km: Vec<Vec<f64>>,
    ut1_degraded: Option<&'static str>,
}

impl PyBatchLookAngles {
    fn from_arcs(epoch_count: usize, arcs: &[Validated<Vec<CoreLookAngle>>]) -> Self {
        let rows = |value: fn(&CoreLookAngle) -> f64| {
            arcs.iter()
                .map(|arc| arc.value.iter().map(value).collect())
                .collect()
        };
        Self {
            epoch_count,
            azimuth_deg: rows(|look| look.azimuth_deg),
            elevation_deg: rows(|look| look.elevation_deg),
            range_km: rows(|look| look.range_km),
            ut1_degraded: arcs
                .iter()
                .find_map(|arc| arc.degraded)
                .map(degrade_reason_label),
        }
    }
}

#[pymethods]
impl PyBatchLookAngles {
    /// Why an epoch is outside the UT1 table, `"before_coverage"` or `"after_coverage"`,
    /// for the first such epoch; `None` for epochs inside it.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.ut1_degraded
    }

    /// Azimuth in degrees, clockwise from north, shape `(n_satellites, n_epochs)`.
    #[getter]
    fn azimuth_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        scalar_rows_to_array2(py, &self.azimuth_deg, self.epoch_count)
    }

    /// Elevation in degrees above the horizon, shape `(n_satellites, n_epochs)`.
    #[getter]
    fn elevation_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        scalar_rows_to_array2(py, &self.elevation_deg, self.epoch_count)
    }

    /// Slant range in kilometres, shape `(n_satellites, n_epochs)`.
    #[getter]
    fn range_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        scalar_rows_to_array2(py, &self.range_km, self.epoch_count)
    }

    /// Number of satellites in the batch.
    #[getter]
    fn satellite_count(&self) -> usize {
        self.azimuth_deg.len()
    }

    /// Number of epochs each satellite was evaluated over.
    #[getter]
    fn epoch_count(&self) -> usize {
        self.epoch_count
    }

    fn __len__(&self) -> usize {
        self.azimuth_deg.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "BatchLookAngles(satellite_count={}, epoch_count={})",
            self.azimuth_deg.len(),
            self.epoch_count
        )
    }
}

/// Sub-satellite WGS84 ground tracks for a batch of satellites over a shared
/// epoch grid: `latitude_deg`, `longitude_deg`, and `altitude_km`, each a
/// numpy `float64` array of shape `(n_satellites, n_epochs)`. Row `i`
/// corresponds to input TLE `i`.
#[pyclass(module = "sidereon._sidereon", name = "BatchGroundTracks")]
pub struct PyBatchGroundTracks {
    epoch_count: usize,
    latitude_deg: Vec<Vec<f64>>,
    longitude_deg: Vec<Vec<f64>>,
    altitude_km: Vec<Vec<f64>>,
    ut1_degraded: Option<&'static str>,
}

#[pymethods]
impl PyBatchGroundTracks {
    /// Why an epoch is outside the UT1 table, `"before_coverage"` or `"after_coverage"`,
    /// for the first such epoch; `None` for epochs inside it.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.ut1_degraded
    }

    /// Geodetic latitude of the sub-satellite point, degrees north, shape
    /// `(n_satellites, n_epochs)`.
    #[getter]
    fn latitude_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        scalar_rows_to_array2(py, &self.latitude_deg, self.epoch_count)
    }

    /// Geodetic longitude of the sub-satellite point, degrees east in
    /// `[-180, 180]`, shape `(n_satellites, n_epochs)`.
    #[getter]
    fn longitude_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        scalar_rows_to_array2(py, &self.longitude_deg, self.epoch_count)
    }

    /// Ellipsoidal height above the WGS84 ellipsoid, kilometres, shape
    /// `(n_satellites, n_epochs)`.
    #[getter]
    fn altitude_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        scalar_rows_to_array2(py, &self.altitude_km, self.epoch_count)
    }

    /// Number of satellites in the batch.
    #[getter]
    fn satellite_count(&self) -> usize {
        self.latitude_deg.len()
    }

    /// Number of epochs each satellite was evaluated over.
    #[getter]
    fn epoch_count(&self) -> usize {
        self.epoch_count
    }

    fn __len__(&self) -> usize {
        self.latitude_deg.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "BatchGroundTracks(satellite_count={}, epoch_count={})",
            self.latitude_deg.len(),
            self.epoch_count
        )
    }
}

/// The first satellite that failed, by its index, or the result of each.
fn unwrap_batch<T, E>(
    results: Vec<Result<T, E>>,
    refusal: impl Fn(usize, E) -> PyErr,
) -> PyResult<Vec<T>> {
    results
        .into_iter()
        .enumerate()
        .map(|(index, result)| result.map_err(|error| refusal(index, error)))
        .collect()
}

/// Propagate a fleet of satellites over a shared epoch grid, releasing the GIL for the
/// whole compute.
///
/// `satellites` is a list of `Tle`, `OmmSatellite`, `Sgp4Satellite`, `ElementSet` or
/// `(line1, line2)` pairs; `epochs_unix_us` is a 1-D numpy `int64` array of
/// unix-microsecond UTC epochs shared by every satellite. `opsmode` is the mode of the
/// pairs of lines and element sets, improved unless stated, and `policy` the rule for the
/// checksums of the lines; stating one beside a satellite that it does not apply to raises
/// `ValueError`. The per-satellite SGP4 arcs run inside `Python::allow_threads` -- by default across a rayon thread
/// pool (`parallel=True`), so the fleet saturates all cores with no interpreter
/// lock held. Each satellite's arc is computed by the same serial kernel and
/// rayon's indexed collect preserves order, so the result is bit-identical to
/// the serial path (`parallel=False`) element by element. Returns a
/// [`BatchPropagation`] with `(n_satellites, n_epochs, 3)` TEME state arrays.
/// Empty fleets and empty epoch grids return empty arrays. Raises
/// `SidereonError` (naming the index) if a satellite fails to parse or
/// propagate.
#[pyfunction]
#[pyo3(signature = (satellites, epochs_unix_us, *, opsmode=None, parallel=sidereon_core::DEFAULT_PARALLEL, policy=None), text_signature = "(satellites, epochs_unix_us, *, opsmode=None, parallel=True, policy=None)")]
fn propagate_batch(
    py: Python<'_>,
    satellites: Vec<Bound<'_, PyAny>>,
    epochs_unix_us: PyReadonlyArray1<'_, i64>,
    #[pyo3(from_py_with = extract_optional_opsmode)] opsmode: Option<PyOpsMode>,
    parallel: bool,
    policy: Option<PyTlePolicy>,
) -> PyResult<PyBatchPropagation> {
    let satellites = satellites_or_lines(&satellites, opsmode, policy)?;
    let instants = instants_from_unix_micros(&epochs_unix_us, EmptyPolicy::Allow)?;
    let epoch_count = instants.len();

    // GIL released for the entire propagation: the closure owns plain Rust data
    // (satellites + instants) and touches no Python object.
    let results = crate::gil::release(py, move || {
        if parallel {
            propagate_teme_batch_parallel(&satellites, &instants)
        } else {
            propagate_teme_batch_serial(&satellites, &instants)
        }
    });

    PyBatchPropagation::from_results(py, epoch_count, results)
}

/// Topocentric look angles for a fleet of satellites from one ground station over a
/// shared epoch grid, releasing the GIL for the whole compute.
///
/// Same input/threading contract as [`propagate_batch`]: the rayon look-angle batch runs inside `Python::allow_threads`
/// (`parallel=True` by default), bit-identical to the serial path. Returns a
/// [`BatchLookAngles`] with `(n_satellites, n_epochs)` az/el/range arrays.
#[pyfunction]
#[pyo3(signature = (satellites, station, epochs_unix_us, *, opsmode=None, parallel=sidereon_core::DEFAULT_PARALLEL, policy=None, validity=PyValidityMode::default()), text_signature = "(satellites, station, epochs_unix_us, *, opsmode=None, parallel=True, policy=None, validity=...)")]
#[allow(clippy::too_many_arguments)]
fn look_angles_batch(
    py: Python<'_>,
    satellites: Vec<Bound<'_, PyAny>>,
    station: PyGroundStation,
    epochs_unix_us: PyReadonlyArray1<'_, i64>,
    #[pyo3(from_py_with = extract_optional_opsmode)] opsmode: Option<PyOpsMode>,
    parallel: bool,
    policy: Option<PyTlePolicy>,
    validity: PyValidityMode,
) -> PyResult<PyBatchLookAngles> {
    let satellites = satellites_or_lines(&satellites, opsmode, policy)?;
    let ground_station = station.inner;
    let instants = instants_from_unix_micros(&epochs_unix_us, EmptyPolicy::Allow)?;
    let epoch_count = instants.len();

    let results = crate::gil::release(py, move || {
        if parallel {
            look_angle_batch_parallel_with_validity(
                &satellites,
                ground_station,
                &instants,
                validity.into(),
            )
        } else {
            look_angle_batch_serial_with_validity(
                &satellites,
                ground_station,
                &instants,
                validity.into(),
            )
        }
    });
    let arcs = unwrap_batch(results, |index, error| {
        batch_look_angle_solve_error(py, index, error)
    })?;
    Ok(PyBatchLookAngles::from_arcs(epoch_count, &arcs))
}

/// Sub-satellite WGS84 ground tracks for a fleet of satellites over a shared epoch
/// grid, releasing the GIL for the whole compute.
///
/// Same input/threading contract as [`propagate_batch`] and
/// [`look_angles_batch`]: the rayon ground-track batch runs inside `Python::allow_threads` (`parallel=True` by
/// default), bit-identical to the serial path. Returns a [`BatchGroundTracks`]
/// with `(n_satellites, n_epochs)` geodetic latitude/longitude (degrees) and
/// altitude (kilometres) arrays.
#[pyfunction]
#[pyo3(signature = (satellites, epochs_unix_us, *, opsmode=None, parallel=sidereon_core::DEFAULT_PARALLEL, policy=None, validity=PyValidityMode::default()), text_signature = "(satellites, epochs_unix_us, *, opsmode=None, parallel=True, policy=None, validity=...)")]
fn ground_tracks_batch(
    py: Python<'_>,
    satellites: Vec<Bound<'_, PyAny>>,
    epochs_unix_us: PyReadonlyArray1<'_, i64>,
    #[pyo3(from_py_with = extract_optional_opsmode)] opsmode: Option<PyOpsMode>,
    parallel: bool,
    policy: Option<PyTlePolicy>,
    validity: PyValidityMode,
) -> PyResult<PyBatchGroundTracks> {
    let satellites = satellites_or_lines(&satellites, opsmode, policy)?;
    let instants = instants_from_unix_micros(&epochs_unix_us, EmptyPolicy::Allow)?;
    let epoch_count = instants.len();

    let results = crate::gil::release(py, move || {
        if parallel {
            ground_track_batch_parallel_with_validity(&satellites, &instants, validity.into())
        } else {
            ground_track_batch_serial_with_validity(&satellites, &instants, validity.into())
        }
    });
    let tracks: Vec<PyGroundTrack> = unwrap_batch(results, |index, error| {
        batch_look_angle_solve_error(py, index, error)
    })?
    .into_iter()
    .map(PyGroundTrack::from_validated)
    .collect();
    Ok(PyBatchGroundTracks {
        epoch_count,
        ut1_degraded: tracks.iter().find_map(|track| track.ut1_degraded),
        latitude_deg: tracks
            .iter()
            .map(|track| track.latitude_deg.clone())
            .collect(),
        longitude_deg: tracks
            .iter()
            .map(|track| track.longitude_deg.clone())
            .collect(),
        altitude_km: tracks.into_iter().map(|track| track.altitude_km).collect(),
    })
}

/// The satellites at or above `min_elevation_deg` from a station at one instant, highest
/// first.
///
/// `satellites` is a list of `Tle`, `OmmSatellite`, `Sgp4Satellite` or `ElementSet`, and `ids`
/// holds one identity for each, which becomes `VisibleSatellite.catalog_number`. Each is
/// propagated in its own operation mode, an `ElementSet` in the improved one.
/// `epoch_unix_us` is in UTC unix microseconds. `validity` is the rule for an epoch outside
/// the UT1 table, which `VisibleSatellite.ut1_degraded` reports.
///
/// Raises `SolveError` for the first satellite without a state, for a station or elevation
/// that is not valid and for lists of different lengths.
/// [`visible_from_satellites_detailed`] keeps the other satellites.
#[pyfunction]
#[pyo3(signature = (satellites, ids, station, epoch_unix_us, *, min_elevation_deg=sidereon_core::astro::passes::PassPredictionOptions::default().min_elevation_deg, validity=PyValidityMode::default()), text_signature = "(satellites, ids, station, epoch_unix_us, *, min_elevation_deg=0.0, validity=...)")]
fn visible_from_satellites(
    py: Python<'_>,
    satellites: Vec<Bound<'_, PyAny>>,
    ids: Vec<String>,
    station: PyGroundStation,
    epoch_unix_us: i64,
    min_elevation_deg: f64,
    validity: PyValidityMode,
) -> PyResult<Vec<PyVisibleSatellite>> {
    let satellites = satellites_of(&satellites)?;
    visible_satellites(
        py,
        &satellites,
        &ids,
        station.inner,
        epoch_unix_us,
        min_elevation_deg,
        validity,
    )
}

/// The outcome of each satellite of [`visible_from_satellites`], in their order.
///
/// Each dictionary has `satellite_index`, `value`, the `VisibleSatellite` or `None` for a
/// satellite below the elevation, `degraded`, the reason for an epoch outside the UT1 table,
/// and `error`, which describes why a satellite has no state.
#[pyfunction]
#[pyo3(signature = (satellites, ids, station, epoch_unix_us, *, min_elevation_deg=sidereon_core::astro::passes::PassPredictionOptions::default().min_elevation_deg, validity=PyValidityMode::default()), text_signature = "(satellites, ids, station, epoch_unix_us, *, min_elevation_deg=0.0, validity=...)")]
fn visible_from_satellites_detailed<'py>(
    py: Python<'py>,
    satellites: Vec<Bound<'py, PyAny>>,
    ids: Vec<String>,
    station: PyGroundStation,
    epoch_unix_us: i64,
    min_elevation_deg: f64,
    validity: PyValidityMode,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let satellites = satellites_of(&satellites)?;
    visible_outcomes(
        py,
        &satellites,
        &ids,
        station.inner,
        epoch_unix_us,
        min_elevation_deg,
        validity,
    )
}

fn visible_satellites(
    py: Python<'_>,
    satellites: &[Satellite],
    ids: &[String],
    station: GroundStation,
    epoch_unix_us: i64,
    min_elevation_deg: f64,
    validity: PyValidityMode,
) -> PyResult<Vec<PyVisibleSatellite>> {
    let epoch = UtcInstant::from_unix_microseconds(epoch_unix_us);
    let visible = detached_if(satellites.len() >= LONG_LOOK_EPOCHS, || {
        visible_from_satellites_with_validity(
            satellites,
            ids,
            station,
            epoch,
            min_elevation_deg,
            validity.into(),
        )
    })
    .map_err(|error| pass_solve_error(py, error))?;
    let degraded = visible.degraded.map(degrade_reason_label);
    Ok(visible
        .value
        .into_iter()
        .map(|visible| PyVisibleSatellite::from_core(visible, degraded))
        .collect())
}

fn visible_outcomes<'py>(
    py: Python<'py>,
    satellites: &[Satellite],
    ids: &[String],
    station: GroundStation,
    epoch_unix_us: i64,
    min_elevation_deg: f64,
    validity: PyValidityMode,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let epoch = UtcInstant::from_unix_microseconds(epoch_unix_us);
    let outcomes = detached_if(satellites.len() >= LONG_LOOK_EPOCHS, || {
        visible_from_satellites_outcomes(
            satellites,
            ids,
            station,
            epoch,
            min_elevation_deg,
            validity.into(),
        )
    })
    .map_err(|error| pass_solve_error(py, error))?;
    let degraded = outcomes.degraded.map(degrade_reason_label);
    fleet_outcomes(
        py,
        outcomes.value,
        |outcome, visible| {
            outcome.set_item("degraded", degraded)?;
            outcome.set_item(
                "value",
                visible.map(|visible| PyVisibleSatellite::from_core(visible, degraded)),
            )
        },
        |outcome, error| {
            outcome.set_item("degraded", py.None())?;
            outcome.set_item("error", pass_error_detail(py, &error)?)
        },
    )
}

/// One dictionary for each satellite with its index, its value or `None`, and its error or
/// `None`. `set_value` and `set_error` state what they have.
fn fleet_outcomes<'py, T, E>(
    py: Python<'py>,
    results: Vec<Result<T, E>>,
    set_value: impl Fn(&Bound<'py, PyDict>, T) -> PyResult<()>,
    set_error: impl Fn(&Bound<'py, PyDict>, E) -> PyResult<()>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    results
        .into_iter()
        .enumerate()
        .map(|(satellite_index, result)| {
            let outcome = PyDict::new(py);
            outcome.set_item("satellite_index", satellite_index)?;
            outcome.set_item("value", py.None())?;
            outcome.set_item("error", py.None())?;
            match result {
                Ok(value) => set_value(&outcome, value)?,
                Err(error) => set_error(&outcome, error)?,
            }
            Ok(outcome)
        })
        .collect()
}

/// Sub-satellite WGS84 ground track for one satellite over an epoch grid:
/// `latitude_deg`, `longitude_deg`, and `altitude_km`, each a numpy `float64`
/// array of shape `(n_epochs,)` aligned to the input grid. Latitude/longitude
/// are geodetic degrees (longitude in `[-180, 180]`) and altitude is the
/// ellipsoidal height above the WGS84 ellipsoid in kilometres. The per-epoch
/// geometry is the same core reduction as [`Tle.ground_track`].
#[pyclass(module = "sidereon._sidereon", name = "GroundTrack")]
pub struct PyGroundTrack {
    latitude_deg: Vec<f64>,
    longitude_deg: Vec<f64>,
    altitude_km: Vec<f64>,
    ut1_degraded: Option<&'static str>,
}

impl PyGroundTrack {
    fn from_validated(track: Validated<Vec<sidereon_core::frame::Wgs84Geodetic>>) -> Self {
        Self {
            latitude_deg: track.value.iter().map(|g| g.lat_rad.to_degrees()).collect(),
            longitude_deg: track.value.iter().map(|g| g.lon_rad.to_degrees()).collect(),
            altitude_km: track.value.iter().map(|g| g.height_m / 1000.0).collect(),
            ut1_degraded: track.degraded.map(degrade_reason_label),
        }
    }
}

#[pymethods]
impl PyGroundTrack {
    /// Why an epoch is outside the UT1 table, `"before_coverage"` or `"after_coverage"`,
    /// for the first such epoch; `None` for epochs inside it.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.ut1_degraded
    }

    /// Geodetic latitude of the sub-satellite point, degrees north, `(n_epochs,)`.
    #[getter]
    fn latitude_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.latitude_deg)
    }

    /// Geodetic longitude of the sub-satellite point, degrees east in
    /// `[-180, 180]`, `(n_epochs,)`.
    #[getter]
    fn longitude_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.longitude_deg)
    }

    /// Ellipsoidal height above the WGS84 ellipsoid, kilometres, `(n_epochs,)`.
    #[getter]
    fn altitude_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.altitude_km)
    }

    /// Number of epochs evaluated.
    #[getter]
    fn epoch_count(&self) -> usize {
        self.latitude_deg.len()
    }

    fn __len__(&self) -> usize {
        self.latitude_deg.len()
    }

    fn __repr__(&self) -> String {
        format!("GroundTrack(epoch_count={})", self.latitude_deg.len())
    }
}

/// One pass in a [`Constellation.passes`] result: the pass geometry plus the
/// fleet-order `satellite_index` of the satellite it belongs to. Map that index
/// to your own per-satellite metadata (or to [`Constellation.catalog_numbers`]).
/// Times are unix microseconds (UTC), matching every other epoch in the binding.
#[pyclass(module = "sidereon._sidereon", name = "FleetPass")]
#[derive(Clone, Copy)]
pub struct PyFleetPass {
    satellite_index: usize,
    pass: PySatellitePass,
}

#[pymethods]
impl PyFleetPass {
    /// Fleet-order index of the satellite this pass belongs to.
    #[getter]
    fn satellite_index(&self) -> usize {
        self.satellite_index
    }

    /// Acquisition of signal (rise above the mask), unix microseconds UTC.
    #[getter]
    fn aos_unix_us(&self) -> i64 {
        self.pass.aos_unix_us
    }

    /// Loss of signal (set below the mask), unix microseconds UTC.
    #[getter]
    fn los_unix_us(&self) -> i64 {
        self.pass.los_unix_us
    }

    /// Culmination (maximum elevation) time, unix microseconds UTC.
    #[getter]
    fn culmination_unix_us(&self) -> i64 {
        self.pass.culmination_unix_us
    }

    /// Elevation at culmination, degrees.
    #[getter]
    fn max_elevation_deg(&self) -> f64 {
        self.pass.max_elevation_deg
    }

    /// Pass duration (LOS minus AOS), seconds.
    #[getter]
    fn duration_s(&self) -> f64 {
        (self.pass.los_unix_us - self.pass.aos_unix_us) as f64 / 1.0e6
    }

    fn __repr__(&self) -> String {
        format!(
            "FleetPass(satellite_index={}, aos_unix_us={}, los_unix_us={}, culmination_unix_us={}, max_elevation_deg={:.4})",
            self.satellite_index,
            self.pass.aos_unix_us,
            self.pass.los_unix_us,
            self.pass.culmination_unix_us,
            self.pass.max_elevation_deg
        )
    }
}

/// One full-precision pass in a [`Constellation.exact_passes`] result: the
/// [`ExactSatellitePass`] paired with the fleet-order `satellite_index`.
#[pyclass(module = "sidereon._sidereon", name = "ExactFleetPass", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyExactFleetPass {
    satellite_index: usize,
    pass: CoreExactSatellitePass,
}

#[pymethods]
impl PyExactFleetPass {
    /// Fleet-order index of the satellite this pass belongs to.
    #[getter]
    fn satellite_index(&self) -> usize {
        self.satellite_index
    }

    /// Acquisition of signal (rise above the mask) as a full-precision instant.
    #[getter]
    fn aos(&self) -> PyClockInstant {
        PyClockInstant::from_core(self.pass.aos)
    }

    /// Loss of signal (set below the mask) as a full-precision instant.
    #[getter]
    fn los(&self) -> PyClockInstant {
        PyClockInstant::from_core(self.pass.los)
    }

    /// Culmination (maximum elevation) time as a full-precision instant.
    #[getter]
    fn culmination(&self) -> PyClockInstant {
        PyClockInstant::from_core(self.pass.culmination)
    }

    /// Elevation at culmination, degrees.
    #[getter]
    fn max_elevation_deg(&self) -> f64 {
        self.pass.max_elevation_deg
    }

    /// Project this pass's event instants onto UTC unix microseconds as a
    /// [`FleetPass`], or `None` if any instant cannot be converted.
    #[allow(clippy::wrong_self_convention)]
    fn to_utc_pass(&self) -> Option<PyFleetPass> {
        self.pass.to_utc_pass().map(|pass| PyFleetPass {
            satellite_index: self.satellite_index,
            pass: to_py_pass(&pass),
        })
    }

    fn __eq__(&self, other: &PyExactFleetPass) -> bool {
        self.satellite_index == other.satellite_index && self.pass == other.pass
    }

    fn __repr__(&self) -> String {
        format!(
            "ExactFleetPass(satellite_index={}, aos={}, los={}, culmination={}, max_elevation_deg={:.4})",
            self.satellite_index,
            self.aos().__repr__(),
            self.los().__repr__(),
            self.culmination().__repr__(),
            self.pass.max_elevation_deg
        )
    }
}

/// A built-once fleet of already-parsed SGP4 satellites for repeated batch
/// geometry over a shared ground station and epoch grid.
///
/// Build it once from parsed [`Tle`] objects, then call `propagate`, `visible`,
/// `look_angle_arcs`, `ground_tracks`, and `passes` as often as you like: the
/// constellation OWNS its satellites and BORROWS them on each call, so the same
/// instance drives a live scene across frames with no re-parse. Each satellite
/// keeps the opsmode its [`Tle`] was constructed with, and its NORAD catalog
/// number becomes its id in `visible` / `catalog_numbers`. Input order is the
/// fleet order: the leading axis of every batch result and the `satellite_index`
/// of every [`FleetPass`].
///
/// It does no parsing or I/O: TLE text becomes satellites at the interface
/// boundary ([`Tle`] / [`parse_tle_file`]); the constellation only batches the
/// core geometry over the satellites it was handed. This is the Python form of
/// the WASM `Constellation` and Elixir's `Sidereon.Constellation`.
#[pyclass(module = "sidereon._sidereon", name = "Constellation")]
pub struct PyConstellation {
    satellites: Vec<Satellite>,
    ids: Vec<String>,
}

impl PyConstellation {
    fn teme_arcs(&self, instants: &[UtcInstant]) -> Vec<Sgp4Arc> {
        detached_if(
            self.satellites.len() * instants.len() >= LONG_SGP4_EPOCHS,
            || propagate_teme_batch_serial(&self.satellites, instants),
        )
    }

    fn look_arcs(
        &self,
        py: Python<'_>,
        station: PyGroundStation,
        epochs_unix_us: &PyReadonlyArray1<'_, i64>,
        validity: PyValidityMode,
    ) -> PyResult<Vec<EpochArc<CoreLookAngle>>> {
        let instants = instants_from_unix_micros(epochs_unix_us, EmptyPolicy::Allow)?;
        Ok(crate::gil::release(py, || {
            look_angle_batch_parallel_with_validity(
                &self.satellites,
                station.inner,
                &instants,
                validity.into(),
            )
        }))
    }

    fn track_arcs(
        &self,
        py: Python<'_>,
        epochs_unix_us: &PyReadonlyArray1<'_, i64>,
        validity: PyValidityMode,
    ) -> PyResult<Vec<EpochArc<sidereon_core::frame::Wgs84Geodetic>>> {
        let instants = instants_from_unix_micros(epochs_unix_us, EmptyPolicy::Allow)?;
        Ok(crate::gil::release(py, || {
            ground_track_batch_parallel_with_validity(&self.satellites, &instants, validity.into())
        }))
    }

    fn minute_arcs(&self, py: Python<'_>, minutes: Vec<f64>, parallel: bool) -> Vec<Sgp4Arc> {
        let times: Vec<_> = minutes.into_iter().map(MinutesSinceEpoch).collect();
        crate::gil::release(py, || {
            if parallel {
                sidereon::sgp4::propagate_batch_parallel(&self.satellites, &times)
            } else {
                sidereon::sgp4::propagate_batch(&self.satellites, &times)
            }
        })
    }
}

/// The values of one satellite over the epochs of a call.
type EpochArc<T> = Result<Validated<Vec<T>>, CoreLookAngleError>;

fn arc_outcomes<'py, T>(
    py: Python<'py>,
    arcs: Vec<EpochArc<T>>,
    value: impl Fn(Validated<Vec<T>>) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    fleet_outcomes(
        py,
        arcs,
        |outcome, arc| {
            outcome.set_item("degraded", arc.degraded.map(degrade_reason_label))?;
            outcome.set_item("value", value(arc)?)
        },
        |outcome, error| {
            outcome.set_item("degraded", py.None())?;
            outcome.set_item(
                "error",
                crate::coverage::look_angle_error_value(py, &error)?,
            )
        },
    )
}

type Sgp4Arc = Result<Vec<sidereon::sgp4::Prediction>, sidereon::sgp4::Error>;

fn propagation_outcomes(py: Python<'_>, arcs: Vec<Sgp4Arc>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    fleet_outcomes(
        py,
        arcs,
        |outcome, arc| outcome.set_item("value", PyTlePropagation::from_predictions(arc)),
        |outcome, error| outcome.set_item("error", crate::coverage::sgp4_error_value(py, &error)?),
    )
}

#[pymethods]
impl PyConstellation {
    /// Build a constellation from a list of `Tle`, `OmmSatellite`, `Sgp4Satellite` or
    /// `ElementSet`, which are copied. An `ElementSet` is propagated in the improved mode.
    ///
    /// `ids` holds one identity for each satellite. Without it they are the catalog numbers;
    /// a satellite without one raises `ValueError`.
    #[new]
    #[pyo3(signature = (satellites, *, ids=None))]
    fn new(satellites: Vec<Bound<'_, PyAny>>, ids: Option<Vec<String>>) -> PyResult<Self> {
        let cores = satellites_of(&satellites)?;
        let ids = match ids {
            Some(ids) if ids.len() == cores.len() => ids,
            Some(ids) => {
                return Err(PyValueError::new_err(format!(
                    "ids must hold one id for each of the {} satellites, got {}",
                    cores.len(),
                    ids.len()
                )))
            }
            None => satellites
                .iter()
                .zip(&cores)
                .enumerate()
                .map(|(index, (stated, core))| {
                    if let Ok(tle) = stated.downcast::<PyTle>() {
                        return Ok(tle.get().catalog_field().to_owned());
                    }
                    core.elements()
                        .catalog_number
                        .map(|number| number.to_string())
                        .ok_or_else(|| {
                            PyValueError::new_err(format!(
                                "ids is required: satellite {index} has no catalog number"
                            ))
                        })
                })
                .collect::<PyResult<_>>()?,
        };
        Ok(Self {
            satellites: cores,
            ids,
        })
    }

    /// Number of satellites in the constellation (the leading axis of every batch
    /// result).
    #[getter]
    fn satellite_count(&self) -> usize {
        self.satellites.len()
    }

    /// The satellites' NORAD catalog numbers, in fleet order.
    #[getter]
    fn catalog_numbers(&self) -> Vec<String> {
        self.ids.clone()
    }

    /// Propagate the whole constellation over a shared epoch grid in one call,
    /// borrowing it (the constellation is not consumed).
    ///
    /// `epochs_unix_us` is a 1-D numpy `int64` array of unix-microsecond UTC
    /// epochs shared by every satellite. Element `(i, j)` of the result is
    /// satellite `i` propagated to epoch `j`, bit-for-bit identical to the
    /// per-satellite [`Tle.propagate`] path. An empty constellation or empty
    /// epoch grid yields empty arrays. Raises `SidereonError` (naming the
    /// satellite index) if a satellite fails to propagate.
    fn propagate(
        &self,
        py: Python<'_>,
        epochs_unix_us: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<PyBatchPropagation> {
        let instants = instants_from_unix_micros(&epochs_unix_us, EmptyPolicy::Allow)?;
        PyBatchPropagation::from_results(py, instants.len(), self.teme_arcs(&instants))
    }

    /// The outcome of each satellite of [`Constellation.propagate`]. Each dictionary has
    /// `satellite_index`, `value`, a `TlePropagation` or `None`, and `error`, which describes
    /// the failure or is `None`.
    fn propagate_detailed<'py>(
        &self,
        py: Python<'py>,
        epochs_unix_us: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let instants = instants_from_unix_micros(&epochs_unix_us, EmptyPolicy::Allow)?;
        propagation_outcomes(py, self.teme_arcs(&instants))
    }

    /// TEME states of every satellite at `minutes_since_epoch`, a 1-D numpy `float64` array
    /// of minutes since the epoch of its own elements. Raises `SolveError` for the first
    /// satellite that fails; [`Constellation.propagate_minutes_detailed`] keeps the others.
    #[pyo3(signature = (minutes_since_epoch, *, parallel=sidereon_core::DEFAULT_PARALLEL), text_signature = "($self, minutes_since_epoch, *, parallel=True)")]
    fn propagate_minutes(
        &self,
        py: Python<'_>,
        minutes_since_epoch: PyReadonlyArray1<'_, f64>,
        parallel: bool,
    ) -> PyResult<PyBatchPropagation> {
        let minutes = float_values(&minutes_since_epoch)?;
        let count = minutes.len();
        PyBatchPropagation::from_results(py, count, self.minute_arcs(py, minutes, parallel))
    }

    /// The outcome of each satellite of [`Constellation.propagate_minutes`], as
    /// [`Constellation.propagate_detailed`] gives them.
    #[pyo3(signature = (minutes_since_epoch, *, parallel=sidereon_core::DEFAULT_PARALLEL), text_signature = "($self, minutes_since_epoch, *, parallel=True)")]
    fn propagate_minutes_detailed<'py>(
        &self,
        py: Python<'py>,
        minutes_since_epoch: PyReadonlyArray1<'_, f64>,
        parallel: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let minutes = float_values(&minutes_since_epoch)?;
        propagation_outcomes(py, self.minute_arcs(py, minutes, parallel))
    }

    /// Satellites above `min_elevation_deg` from `station` at a single epoch,
    /// each with its catalog number and topocentric az/el/range, sorted by
    /// elevation (highest first).
    ///
    /// `epoch_unix_us` is a UTC unix-microsecond instant. The constellation form
    /// of [`visible_from_satellites`] (Elixir `Constellation.visible_from`).
    /// Raises `SolveError` for the first satellite that fails, which
    /// [`Constellation.visible_detailed`] keeps apart, and on an invalid station or
    /// threshold. `validity` is the rule for an epoch outside the UT1 table, which
    /// `VisibleSatellite.ut1_degraded` reports.
    #[pyo3(signature = (station, epoch_unix_us, min_elevation_deg=sidereon_core::astro::passes::PassPredictionOptions::default().min_elevation_deg, *, validity=PyValidityMode::default()), text_signature = "($self, station, epoch_unix_us, min_elevation_deg=0.0, *, validity=...)")]
    fn visible(
        &self,
        py: Python<'_>,
        station: PyGroundStation,
        epoch_unix_us: i64,
        min_elevation_deg: f64,
        validity: PyValidityMode,
    ) -> PyResult<Vec<PyVisibleSatellite>> {
        visible_satellites(
            py,
            &self.satellites,
            &self.ids,
            station.inner,
            epoch_unix_us,
            min_elevation_deg,
            validity,
        )
    }

    /// The outcome of each satellite of [`Constellation.visible`], in fleet order, as
    /// [`visible_from_satellites_detailed`] gives them.
    #[pyo3(signature = (station, epoch_unix_us, min_elevation_deg=sidereon_core::astro::passes::PassPredictionOptions::default().min_elevation_deg, *, validity=PyValidityMode::default()), text_signature = "($self, station, epoch_unix_us, min_elevation_deg=0.0, *, validity=...)")]
    fn visible_detailed<'py>(
        &self,
        py: Python<'py>,
        station: PyGroundStation,
        epoch_unix_us: i64,
        min_elevation_deg: f64,
        validity: PyValidityMode,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        visible_outcomes(
            py,
            &self.satellites,
            &self.ids,
            station.inner,
            epoch_unix_us,
            min_elevation_deg,
            validity,
        )
    }

    /// Topocentric az/el/range arcs from `station` for every satellite over a
    /// shared epoch grid, in fleet order (element `i` is satellite `i`'s arc).
    ///
    /// Raises `SolveError` for the first satellite that fails, with its
    /// `satellite_index` in `detail`; `look_angle_arcs_detailed` keeps the others.
    /// The batched form of [`Tle.look_angles`].
    #[pyo3(signature = (station, epochs_unix_us, *, validity=PyValidityMode::default()))]
    fn look_angle_arcs(
        &self,
        py: Python<'_>,
        station: PyGroundStation,
        epochs_unix_us: PyReadonlyArray1<'_, i64>,
        validity: PyValidityMode,
    ) -> PyResult<Vec<PyLookAngles>> {
        let arcs = self.look_arcs(py, station, &epochs_unix_us, validity)?;
        fleet_results(py, arcs, PyLookAngles::from_validated)
    }

    /// The outcome of each satellite of `look_angle_arcs`. Each dictionary has
    /// `satellite_index`, `value`, a dictionary of the angle arrays or `None`, `degraded`, the
    /// reason for the first epoch outside the UT1 table, and `error`, which describes the
    /// failure or is `None`.
    #[pyo3(signature = (station, epochs_unix_us, *, validity=PyValidityMode::default()))]
    fn look_angle_arcs_detailed<'py>(
        &self,
        py: Python<'py>,
        station: PyGroundStation,
        epochs_unix_us: PyReadonlyArray1<'_, i64>,
        validity: PyValidityMode,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let arcs = self.look_arcs(py, station, &epochs_unix_us, validity)?;
        arc_outcomes(py, arcs, |arc| {
            let looks = PyLookAngles::from_validated(arc);
            let value = PyDict::new(py);
            value.set_item("azimuth_deg", looks.azimuth_deg)?;
            value.set_item("elevation_deg", looks.elevation_deg)?;
            value.set_item("range_km", looks.range_km)?;
            Ok(value.into_any())
        })
    }

    /// Topocentric look-angle arcs from `station` over full-precision
    /// [`ClockInstant`] epochs for every satellite, in fleet order. Raises
    /// `SolveError` for the first satellite that fails, with its `satellite_index` in
    /// `detail`; `look_angle_arcs_at_instants_detailed` keeps the others.
    fn look_angle_arcs_at_instants(
        &self,
        py: Python<'_>,
        station: PyGroundStation,
        instants: Vec<Py<PyClockInstant>>,
    ) -> PyResult<Vec<PyLookAngles>> {
        let core_instants = extract_clock_instants(py, &instants);
        let ground_station = station.inner;
        let satellites = &self.satellites;
        let results = crate::gil::release(py, || {
            look_angle_batch_at_instants_parallel(satellites, ground_station, &core_instants)
        });
        fleet_results(py, results, |looks| {
            PyLookAngles::from_validated(Validated::ok(looks))
        })
    }

    /// Detailed per-satellite outcomes for `look_angle_arcs_at_instants`.
    #[pyo3(signature = (station, instants, *, validity=PyValidityMode::default()))]
    fn look_angle_arcs_at_instants_detailed<'py>(
        &self,
        py: Python<'py>,
        station: PyGroundStation,
        instants: Vec<Py<PyClockInstant>>,
        validity: PyValidityMode,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let core_instants = extract_clock_instants(py, &instants);
        let ground_station = station.inner;
        let satellites = &self.satellites;
        let mode = validity.into();
        let arcs = crate::gil::release(py, || {
            look_angle_batch_at_instants_parallel_with_validity(
                satellites,
                ground_station,
                &core_instants,
                mode,
            )
        });
        arc_outcomes(py, arcs, |arc| {
            Ok(Bound::new(py, PyLookAngles::from_validated(arc))?.into_any())
        })
    }

    /// Sub-satellite WGS84 ground tracks for every satellite over a shared epoch
    /// grid, in fleet order (element `i` is satellite `i`'s track).
    ///
    /// Each track is reduced TEME->GCRS->ITRS->geodetic by the engine's
    /// validated transforms (the same path as [`Tle.ground_track`]). Raises
    /// `SolveError` for the first satellite that fails, with its `satellite_index` in
    /// `detail`; `ground_tracks_detailed` keeps the others.
    #[pyo3(signature = (epochs_unix_us, *, validity=PyValidityMode::default()))]
    fn ground_tracks(
        &self,
        py: Python<'_>,
        epochs_unix_us: PyReadonlyArray1<'_, i64>,
        validity: PyValidityMode,
    ) -> PyResult<Vec<PyGroundTrack>> {
        let tracks = self.track_arcs(py, &epochs_unix_us, validity)?;
        fleet_results(py, tracks, PyGroundTrack::from_validated)
    }

    /// The outcome of each satellite of `ground_tracks`, with the keys of
    /// `look_angle_arcs_detailed`.
    #[pyo3(signature = (epochs_unix_us, *, validity=PyValidityMode::default()))]
    fn ground_tracks_detailed<'py>(
        &self,
        py: Python<'py>,
        epochs_unix_us: PyReadonlyArray1<'_, i64>,
        validity: PyValidityMode,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let tracks = self.track_arcs(py, &epochs_unix_us, validity)?;
        arc_outcomes(py, tracks, |track| {
            let track = PyGroundTrack::from_validated(track);
            let value = PyDict::new(py);
            value.set_item("latitude_deg", track.latitude_deg)?;
            value.set_item("longitude_deg", track.longitude_deg)?;
            value.set_item("altitude_km", track.altitude_km)?;
            Ok(value.into_any())
        })
    }

    /// Passes over `station` within `[start_unix_us, end_unix_us)` for every
    /// satellite, flattened across the constellation: each [`FleetPass`] carries
    /// the fleet-order `satellite_index` it belongs to.
    ///
    /// The search, its defaults and what it can miss are those of [`Tle.find_passes`].
    /// Raises `SolveError` that names the satellite when the search fails for one, such
    /// as one that decays before the window; [`Constellation.passes_detailed`] keeps the
    /// others. Raises `ValueError` on a non-positive step or an end before the start.
    /// Equal ends are one instant, which holds no pass.
    #[pyo3(signature = (
        station,
        start_unix_us,
        end_unix_us,
        *,
        elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg,
        step_seconds = PassFinderOptions::default().coarse_step_seconds,
        time_tolerance_s = PassFinderOptions::default().time_tolerance_seconds,
    ), text_signature = "($self, station, start_unix_us, end_unix_us, *, elevation_mask_deg=0.0, step_seconds=..., time_tolerance_s=...)")]
    #[allow(clippy::too_many_arguments)]
    fn passes(
        &self,
        py: Python<'_>,
        station: PyGroundStation,
        start_unix_us: i64,
        end_unix_us: i64,
        elevation_mask_deg: f64,
        step_seconds: f64,
        time_tolerance_s: f64,
    ) -> PyResult<Vec<PyFleetPass>> {
        let (start, end) = pass_window(start_unix_us, end_unix_us)?;
        if step_seconds <= 0.0 {
            return Err(PyValueError::new_err("step_seconds must be positive"));
        }

        let options = PassFinderOptions::default()
            .with_elevation_mask_deg(elevation_mask_deg)
            .with_coarse_step_seconds(step_seconds)
            .with_time_tolerance_seconds(time_tolerance_s);

        let results = detached_if(
            pass_search_is_long(
                self.satellites.len(),
                start_unix_us,
                end_unix_us,
                step_seconds,
            ),
            || {
                self.satellites
                    .iter()
                    .map(|satellite| {
                        find_passes_for_satellite(satellite, station.inner, start, end, options)
                    })
                    .collect::<Vec<_>>()
            },
        );
        let mut out = Vec::new();
        for (index, passes) in results.into_iter().enumerate() {
            for pass in &passes.map_err(|err| batch_pass_solve_error(py, index, err))? {
                out.push(PyFleetPass {
                    satellite_index: index,
                    pass: to_py_pass(pass),
                });
            }
        }
        Ok(out)
    }

    /// Detailed per-satellite pass-search outcomes. Each dictionary carries
    /// its fleet index, that satellite's pass list (possibly empty), or the full
    /// typed `PassError`. The legacy flattened pass list remains unchanged.
    /// The search is that of [`Constellation.passes`].
    #[pyo3(signature = (
        station,
        start_unix_us,
        end_unix_us,
        *,
        elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg,
        step_seconds = PassFinderOptions::default().coarse_step_seconds,
        time_tolerance_s = PassFinderOptions::default().time_tolerance_seconds,
    ), text_signature = "($self, station, start_unix_us, end_unix_us, *, elevation_mask_deg=0.0, step_seconds=..., time_tolerance_s=...)")]
    #[allow(clippy::too_many_arguments)]
    fn passes_detailed<'py>(
        &self,
        py: Python<'py>,
        station: PyGroundStation,
        start_unix_us: i64,
        end_unix_us: i64,
        elevation_mask_deg: f64,
        step_seconds: f64,
        time_tolerance_s: f64,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let (start, end) = pass_window(start_unix_us, end_unix_us)?;
        if step_seconds <= 0.0 {
            return Err(PyValueError::new_err("step_seconds must be positive"));
        }
        let options = PassFinderOptions::default()
            .with_elevation_mask_deg(elevation_mask_deg)
            .with_coarse_step_seconds(step_seconds)
            .with_time_tolerance_seconds(time_tolerance_s);
        let results = detached_if(
            pass_search_is_long(
                self.satellites.len(),
                start_unix_us,
                end_unix_us,
                step_seconds,
            ),
            || {
                self.satellites
                    .iter()
                    .map(|satellite| {
                        find_passes_for_satellite(satellite, station.inner, start, end, options)
                    })
                    .collect::<Vec<_>>()
            },
        );
        results
            .into_iter()
            .enumerate()
            .map(|(satellite_index, passes)| {
                let outcome = PyDict::new(py);
                outcome.set_item("satellite_index", satellite_index)?;
                match passes {
                    Ok(passes) => {
                        let values = passes
                            .iter()
                            .map(|pass| {
                                (
                                    pass.aos.unix_microseconds(),
                                    pass.los.unix_microseconds(),
                                    pass.max_elevation_deg,
                                    pass.culmination.unix_microseconds(),
                                )
                            })
                            .collect::<Vec<_>>();
                        outcome.set_item("value", values)?;
                        outcome.set_item("error", py.None())?;
                    }
                    Err(error) => {
                        outcome.set_item("value", py.None())?;
                        outcome.set_item("error", pass_error_detail(py, &error)?)?;
                    }
                }
                Ok(outcome)
            })
            .collect()
    }

    /// Full-precision passes over `station` within `[start_unix_us, end_unix_us)`
    /// for every satellite, flattened across the constellation. The search and what it can miss are those
    /// of [`Tle.find_passes`], and it raises as [`Constellation.passes`].
    #[pyo3(signature = (
        station,
        start_unix_us,
        end_unix_us,
        *,
        elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg,
        step_seconds = PassFinderOptions::default().coarse_step_seconds,
        time_tolerance_s = PassFinderOptions::default().time_tolerance_seconds,
    ), text_signature = "($self, station, start_unix_us, end_unix_us, *, elevation_mask_deg=0.0, step_seconds=..., time_tolerance_s=...)")]
    #[allow(clippy::too_many_arguments)]
    fn exact_passes(
        &self,
        py: Python<'_>,
        station: PyGroundStation,
        start_unix_us: i64,
        end_unix_us: i64,
        elevation_mask_deg: f64,
        step_seconds: f64,
        time_tolerance_s: f64,
    ) -> PyResult<Vec<PyExactFleetPass>> {
        let (start, end) = pass_window(start_unix_us, end_unix_us)?;
        let options = make_pass_finder_options(elevation_mask_deg, step_seconds, time_tolerance_s);

        let mut out = Vec::new();
        for (index, satellite) in self.satellites.iter().enumerate() {
            let passes =
                find_exact_passes_for_satellite(satellite, station.inner, start, end, options)
                    .map_err(|err| batch_pass_solve_error(py, index, err))?;
            for pass in passes {
                out.push(PyExactFleetPass {
                    satellite_index: index,
                    pass,
                });
            }
        }
        Ok(out)
    }

    /// Detailed per-satellite full-precision pass-search outcomes.
    #[pyo3(signature = (
        station,
        start_unix_us,
        end_unix_us,
        *,
        elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg,
        step_seconds = PassFinderOptions::default().coarse_step_seconds,
        time_tolerance_s = PassFinderOptions::default().time_tolerance_seconds,
        validity = PyValidityMode::default(),
    ), text_signature = "($self, station, start_unix_us, end_unix_us, *, elevation_mask_deg=0.0, step_seconds=..., time_tolerance_s=..., validity=...)")]
    #[allow(clippy::too_many_arguments)]
    fn exact_passes_detailed<'py>(
        &self,
        py: Python<'py>,
        station: PyGroundStation,
        start_unix_us: i64,
        end_unix_us: i64,
        elevation_mask_deg: f64,
        step_seconds: f64,
        time_tolerance_s: f64,
        validity: PyValidityMode,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let (start, end) = pass_window(start_unix_us, end_unix_us)?;
        let options = make_pass_finder_options(elevation_mask_deg, step_seconds, time_tolerance_s);
        let mode = validity.into();
        self.satellites
            .iter()
            .enumerate()
            .map(|(satellite_index, satellite)| {
                let outcome = PyDict::new(py);
                outcome.set_item("satellite_index", satellite_index)?;
                match find_exact_passes_for_satellite_with_validity(
                    satellite,
                    station.inner,
                    start,
                    end,
                    options,
                    mode,
                ) {
                    Ok(validated) => {
                        let values: Vec<PyExactSatellitePass> = validated
                            .value
                            .into_iter()
                            .map(PyExactSatellitePass::from)
                            .collect();
                        outcome.set_item("value", values)?;
                        outcome
                            .set_item("degraded", validated.degraded.map(degrade_reason_label))?;
                        outcome.set_item("error", py.None())?;
                    }
                    Err(error) => {
                        outcome.set_item("value", py.None())?;
                        outcome.set_item("degraded", py.None())?;
                        outcome.set_item("error", pass_error_detail(py, &error)?)?;
                    }
                }
                Ok(outcome)
            })
            .collect()
    }

    fn __len__(&self) -> usize {
        self.satellites.len()
    }

    fn __repr__(&self) -> String {
        format!("Constellation(satellite_count={})", self.satellites.len())
    }
}

fn make_pass_finder_options(
    elevation_mask_deg: f64,
    step_seconds: f64,
    time_tolerance_s: f64,
) -> PassFinderOptions {
    PassFinderOptions::default()
        .with_elevation_mask_deg(elevation_mask_deg)
        .with_coarse_step_seconds(step_seconds)
        .with_time_tolerance_seconds(time_tolerance_s)
}

fn extract_clock_instants(
    py: Python<'_>,
    instants: &[Py<PyClockInstant>],
) -> Vec<sidereon_core::astro::time::Instant> {
    instants
        .iter()
        .map(|instant| instant.borrow(py).to_core())
        .collect()
}

/// One value per satellite, or the error of the first satellite that failed.
fn fleet_results<T, U>(
    py: Python<'_>,
    results: Vec<Result<T, CoreLookAngleError>>,
    value: impl Fn(T) -> U,
) -> PyResult<Vec<U>> {
    let values = unwrap_batch(results, |index, error| {
        batch_look_angle_solve_error(py, index, error)
    })?;
    Ok(values.into_iter().map(value).collect())
}

/// The refusal of SGP4, with its parts in `detail`.
pub(crate) fn sgp4_solve_error(
    py: Python<'_>,
    satellite: Option<usize>,
    error: &sidereon::sgp4::Error,
) -> PyErr {
    let py_err = SolveError::new_err(match satellite {
        Some(index) => format!("satellite {index}: {error}"),
        None => error.to_string(),
    });
    let detail = crate::coverage::sgp4_error_value(py, error).and_then(|detail| {
        if let Some(index) = satellite {
            detail.set_item("satellite_index", index)?;
        }
        py_err.exception(py).setattr("detail", detail)
    });
    detail.err().unwrap_or(py_err)
}

fn pass_solve_error(py: Python<'_>, error: CorePassError) -> PyErr {
    let py_err = SolveError::new_err(error.to_string());
    if let Ok(detail) = pass_error_detail(py, &error) {
        let _ = py_err.exception(py).setattr("detail", detail);
    }
    py_err
}

fn batch_pass_solve_error(py: Python<'_>, idx: usize, error: CorePassError) -> PyErr {
    let py_err = SolveError::new_err(format!("satellite {idx}: {error}"));
    if let Ok(detail) = pass_error_detail(py, &error) {
        let _ = detail.set_item("satellite_index", idx);
        let _ = py_err.exception(py).setattr("detail", detail);
    }
    py_err
}

fn look_angle_solve_error(py: Python<'_>, error: CoreLookAngleError) -> PyErr {
    let py_err = SolveError::new_err(error.to_string());
    if let Ok(detail) = crate::coverage::look_angle_error_value(py, &error) {
        let _ = py_err.exception(py).setattr("detail", detail);
    }
    py_err
}

fn batch_look_angle_solve_error(py: Python<'_>, idx: usize, error: CoreLookAngleError) -> PyErr {
    let py_err = SolveError::new_err(format!("satellite {idx}: {error}"));
    if let Ok(detail) = crate::coverage::look_angle_error_value(py, &error) {
        let _ = detail.set_item("satellite_index", idx);
        let _ = py_err.exception(py).setattr("detail", detail);
    }
    py_err
}

/// Convert a full-precision pass event [`ClockInstant`] to a UTC [`RtklibEpoch`].
#[pyfunction]
fn pass_instant_to_utc_epoch(instant: &PyClockInstant) -> Option<PyRtklibEpoch> {
    core_pass_instant_to_utc_epoch(instant.to_core()).map(|inner| PyRtklibEpoch { inner })
}

/// Find full-precision satellite passes for a pre-parsed SGP4 [`ElementSet`].
///
/// The search and what it can miss are those of [`Tle.find_passes`].
/// Raises `ValueError` on an end before the start, and `SolveError` on a search of more
/// than `1e8` sampling steps, for elements that SGP4 refuses and when it gives no state in
/// the window. The `detail` of the error names the field and, where SGP4 has one, its
/// error code as `sgp4_code`. Equal ends hold no pass.
#[pyfunction]
#[pyo3(signature = (
    elements,
    station,
    start_unix_us,
    end_unix_us,
    *,
    opsmode = PyOpsMode::default(),
    elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg,
    step_seconds = PassFinderOptions::default().coarse_step_seconds,
    time_tolerance_s = PassFinderOptions::default().time_tolerance_seconds,
), text_signature = "(elements, station, start_unix_us, end_unix_us, *, opsmode=..., elevation_mask_deg=0.0, step_seconds=..., time_tolerance_s=...)")]
#[allow(clippy::too_many_arguments)]
fn find_exact_passes(
    py: Python<'_>,
    elements: &PyElementSet,
    station: PyGroundStation,
    start_unix_us: i64,
    end_unix_us: i64,
    #[pyo3(from_py_with = extract_opsmode)] opsmode: PyOpsMode,
    elevation_mask_deg: f64,
    step_seconds: f64,
    time_tolerance_s: f64,
) -> PyResult<Vec<PyExactSatellitePass>> {
    let (start, end) = pass_window(start_unix_us, end_unix_us)?;
    let options = make_pass_finder_options(elevation_mask_deg, step_seconds, time_tolerance_s);
    let passes = find_exact_passes_with_opsmode(
        &elements.inner,
        station.inner,
        start,
        end,
        options,
        opsmode.into(),
    )
    .map_err(|err| pass_solve_error(py, err))?;
    Ok(passes.into_iter().map(PyExactSatellitePass::from).collect())
}

/// [`find_exact_passes`] under an explicit UT1 [`ValidityMode`].
#[pyfunction]
#[pyo3(signature = (
    elements,
    station,
    start_unix_us,
    end_unix_us,
    *,
    opsmode = PyOpsMode::default(),
    elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg,
    step_seconds = PassFinderOptions::default().coarse_step_seconds,
    time_tolerance_s = PassFinderOptions::default().time_tolerance_seconds,
    validity = PyValidityMode::default(),
), text_signature = "(elements, station, start_unix_us, end_unix_us, *, opsmode=..., elevation_mask_deg=0.0, step_seconds=..., time_tolerance_s=..., validity=...)")]
#[allow(clippy::too_many_arguments)]
fn find_exact_passes_with_validity(
    py: Python<'_>,
    elements: &PyElementSet,
    station: PyGroundStation,
    start_unix_us: i64,
    end_unix_us: i64,
    #[pyo3(from_py_with = extract_opsmode)] opsmode: PyOpsMode,
    elevation_mask_deg: f64,
    step_seconds: f64,
    time_tolerance_s: f64,
    validity: PyValidityMode,
) -> PyResult<(Vec<PyExactSatellitePass>, Option<&'static str>)> {
    let (start, end) = pass_window(start_unix_us, end_unix_us)?;
    let options = make_pass_finder_options(elevation_mask_deg, step_seconds, time_tolerance_s);
    let validated = core_find_exact_passes_with_validity(
        &elements.inner,
        station.inner,
        start,
        end,
        options,
        opsmode.into(),
        validity.into(),
    )
    .map_err(|err| pass_solve_error(py, err))?;
    Ok((
        validated
            .value
            .into_iter()
            .map(PyExactSatellitePass::from)
            .collect(),
        validated.degraded.map(degrade_reason_label),
    ))
}

/// Find full-precision satellite passes for many [`ElementSet`] entries.
///
/// The search and what it can miss are those of [`Tle.find_passes`]. Raises as
/// [`find_exact_passes`]; `detail["satellite_index"]` is the entry of a `SolveError`.
#[pyfunction]
#[pyo3(signature = (
    elements,
    station,
    start_unix_us,
    end_unix_us,
    *,
    opsmode = PyOpsMode::default(),
    elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg,
    step_seconds = PassFinderOptions::default().coarse_step_seconds,
    time_tolerance_s = PassFinderOptions::default().time_tolerance_seconds,
    parallel = sidereon_core::DEFAULT_PARALLEL,
), text_signature = "(elements, station, start_unix_us, end_unix_us, *, opsmode=..., elevation_mask_deg=0.0, step_seconds=..., time_tolerance_s=..., parallel=True)")]
#[allow(clippy::too_many_arguments)]
fn find_exact_passes_batch(
    py: Python<'_>,
    elements: Vec<Py<PyElementSet>>,
    station: PyGroundStation,
    start_unix_us: i64,
    end_unix_us: i64,
    #[pyo3(from_py_with = extract_opsmode)] opsmode: PyOpsMode,
    elevation_mask_deg: f64,
    step_seconds: f64,
    time_tolerance_s: f64,
    parallel: bool,
) -> PyResult<Vec<Vec<PyExactSatellitePass>>> {
    let core_elements: Vec<ElementSet> = elements
        .iter()
        .map(|entry| entry.borrow(py).inner.clone())
        .collect();
    let ground_station = station.inner;
    let (start, end) = pass_window(start_unix_us, end_unix_us)?;
    let options = make_pass_finder_options(elevation_mask_deg, step_seconds, time_tolerance_s);
    let mode = opsmode.into();

    let results = crate::gil::release(py, move || {
        if parallel {
            find_exact_passes_batch_parallel_with_opsmode(
                &core_elements,
                ground_station,
                start,
                end,
                options,
                mode,
            )
        } else {
            find_exact_passes_batch_serial_with_opsmode(
                &core_elements,
                ground_station,
                start,
                end,
                options,
                mode,
            )
        }
    });

    results
        .into_iter()
        .enumerate()
        .map(|(idx, row)| {
            row.map(|passes| passes.into_iter().map(PyExactSatellitePass::from).collect())
                .map_err(|err| batch_pass_solve_error(py, idx, err))
        })
        .collect()
}

/// [`find_exact_passes_batch`] under an explicit UT1 [`ValidityMode`].
#[pyfunction]
#[pyo3(signature = (
    elements,
    station,
    start_unix_us,
    end_unix_us,
    *,
    opsmode = PyOpsMode::default(),
    elevation_mask_deg = sidereon_core::astro::passes::PassFinderOptions::default().elevation_mask_deg,
    step_seconds = PassFinderOptions::default().coarse_step_seconds,
    time_tolerance_s = PassFinderOptions::default().time_tolerance_seconds,
    parallel = sidereon_core::DEFAULT_PARALLEL,
    validity = PyValidityMode::default(),
), text_signature = "(elements, station, start_unix_us, end_unix_us, *, opsmode=..., elevation_mask_deg=0.0, step_seconds=..., time_tolerance_s=..., parallel=True, validity=...)")]
#[allow(clippy::too_many_arguments)]
fn find_exact_passes_batch_with_validity(
    py: Python<'_>,
    elements: Vec<Py<PyElementSet>>,
    station: PyGroundStation,
    start_unix_us: i64,
    end_unix_us: i64,
    #[pyo3(from_py_with = extract_opsmode)] opsmode: PyOpsMode,
    elevation_mask_deg: f64,
    step_seconds: f64,
    time_tolerance_s: f64,
    parallel: bool,
    validity: PyValidityMode,
) -> PyResult<Vec<(Vec<PyExactSatellitePass>, Option<&'static str>)>> {
    let core_elements: Vec<ElementSet> = elements
        .iter()
        .map(|entry| entry.borrow(py).inner.clone())
        .collect();
    let ground_station = station.inner;
    let (start, end) = pass_window(start_unix_us, end_unix_us)?;
    let options = make_pass_finder_options(elevation_mask_deg, step_seconds, time_tolerance_s);
    let mode = opsmode.into();
    let validity_mode = validity.into();

    let results = crate::gil::release(py, move || {
        if parallel {
            find_exact_passes_batch_parallel_with_validity(
                &core_elements,
                ground_station,
                start,
                end,
                options,
                mode,
                validity_mode,
            )
        } else {
            find_exact_passes_batch_serial_with_validity(
                &core_elements,
                ground_station,
                start,
                end,
                options,
                mode,
                validity_mode,
            )
        }
    });

    results
        .into_iter()
        .enumerate()
        .map(|(idx, row)| {
            row.map(|validated| {
                (
                    validated
                        .value
                        .into_iter()
                        .map(PyExactSatellitePass::from)
                        .collect(),
                    validated.degraded.map(degrade_reason_label),
                )
            })
            .map_err(|err| batch_pass_solve_error(py, idx, err))
        })
        .collect()
}

/// Topocentric look angle from `station` to an [`ElementSet`] at one
/// full-precision [`ClockInstant`].
#[pyfunction]
fn look_angle_at_instant(
    py: Python<'_>,
    elements: &PyElementSet,
    station: PyGroundStation,
    instant: &PyClockInstant,
) -> PyResult<PyLookAngle> {
    core_look_angle_at_instant(&elements.inner, station.inner, instant.to_core())
        .map(PyLookAngle::from)
        .map_err(|err| look_angle_solve_error(py, err))
}

/// [`look_angle_at_instant`] under an explicit UT1 [`ValidityMode`].
#[pyfunction]
#[pyo3(signature = (elements, station, instant, *, validity=PyValidityMode::default()))]
fn look_angle_at_instant_with_validity(
    py: Python<'_>,
    elements: &PyElementSet,
    station: PyGroundStation,
    instant: &PyClockInstant,
    validity: PyValidityMode,
) -> PyResult<(PyLookAngle, Option<&'static str>)> {
    let validated = core_look_angle_at_instant_with_validity(
        &elements.inner,
        station.inner,
        instant.to_core(),
        validity.into(),
    )
    .map_err(|err| look_angle_solve_error(py, err))?;
    Ok((
        PyLookAngle::from(validated.value),
        validated.degraded.map(degrade_reason_label),
    ))
}

/// Topocentric look-angle arc for an initialized [`Tle`] at full-precision
/// [`ClockInstant`] epochs.
#[pyfunction]
fn look_angle_arc_at_instants(
    py: Python<'_>,
    satellite: SatelliteArgument,
    station: PyGroundStation,
    instants: Vec<Py<PyClockInstant>>,
) -> PyResult<PyLookAngles> {
    PySgp4Satellite::from_satellite(satellite.0).look_angles_at_instants(py, station, instants)
}

/// [`look_angle_arc_at_instants`] under an explicit UT1 [`ValidityMode`].
#[pyfunction]
#[pyo3(signature = (satellite, station, instants, *, validity=PyValidityMode::default()))]
fn look_angle_arc_at_instants_with_validity(
    py: Python<'_>,
    satellite: SatelliteArgument,
    station: PyGroundStation,
    instants: Vec<Py<PyClockInstant>>,
    validity: PyValidityMode,
) -> PyResult<(PyLookAngles, Option<&'static str>)> {
    PySgp4Satellite::from_satellite(satellite.0)
        .look_angles_at_instants_with_validity(py, station, instants, validity)
}

/// Topocentric look angles for a fleet of satellites over shared full-precision
/// [`ClockInstant`] epochs, releasing the GIL for the batch compute. `opsmode`
/// defaults to the core's `OpsMode.IMPROVED`, as the other full-precision
/// pass and look-angle calls do.
#[pyfunction]
#[pyo3(signature = (satellites, station, instants, *, opsmode=None, parallel=sidereon_core::DEFAULT_PARALLEL, policy=None), text_signature = "(satellites, station, instants, *, opsmode=None, parallel=True, policy=None)")]
fn look_angles_batch_at_instants(
    py: Python<'_>,
    satellites: Vec<Bound<'_, PyAny>>,
    station: PyGroundStation,
    instants: Vec<Py<PyClockInstant>>,
    #[pyo3(from_py_with = extract_optional_opsmode)] opsmode: Option<PyOpsMode>,
    parallel: bool,
    policy: Option<PyTlePolicy>,
) -> PyResult<PyBatchLookAngles> {
    let satellites = satellites_or_lines(&satellites, opsmode, policy)?;
    let ground_station = station.inner;
    let core_instants = extract_clock_instants(py, &instants);
    let epoch_count = core_instants.len();

    let results = crate::gil::release(py, move || {
        if parallel {
            look_angle_batch_at_instants_parallel(&satellites, ground_station, &core_instants)
        } else {
            look_angle_batch_at_instants_serial(&satellites, ground_station, &core_instants)
        }
    });

    let arcs: Vec<_> = unwrap_batch(results, |index, error| {
        batch_look_angle_solve_error(py, index, error)
    })?
    .into_iter()
    .map(Validated::ok)
    .collect();
    Ok(PyBatchLookAngles::from_arcs(epoch_count, &arcs))
}

/// [`look_angles_batch_at_instants`] under an explicit UT1 [`ValidityMode`].
#[pyfunction]
#[pyo3(signature = (satellites, station, instants, *, opsmode=None, parallel=sidereon_core::DEFAULT_PARALLEL, policy=None, validity=PyValidityMode::default()), text_signature = "(satellites, station, instants, *, opsmode=None, parallel=True, policy=None, validity=...)")]
#[allow(clippy::too_many_arguments)]
fn look_angles_batch_at_instants_with_validity(
    py: Python<'_>,
    satellites: Vec<Bound<'_, PyAny>>,
    station: PyGroundStation,
    instants: Vec<Py<PyClockInstant>>,
    #[pyo3(from_py_with = extract_optional_opsmode)] opsmode: Option<PyOpsMode>,
    parallel: bool,
    policy: Option<PyTlePolicy>,
    validity: PyValidityMode,
) -> PyResult<(PyBatchLookAngles, Vec<Option<&'static str>>)> {
    let satellites = satellites_or_lines(&satellites, opsmode, policy)?;
    let ground_station = station.inner;
    let core_instants = extract_clock_instants(py, &instants);
    let epoch_count = core_instants.len();
    let validity_mode = validity.into();

    let results = crate::gil::release(py, move || {
        if parallel {
            look_angle_batch_at_instants_parallel_with_validity(
                &satellites,
                ground_station,
                &core_instants,
                validity_mode,
            )
        } else {
            look_angle_batch_at_instants_serial_with_validity(
                &satellites,
                ground_station,
                &core_instants,
                validity_mode,
            )
        }
    });

    let arcs = unwrap_batch(results, |index, error| {
        batch_look_angle_solve_error(py, index, error)
    })?;
    let degraded = arcs
        .iter()
        .map(|arc| arc.degraded.map(degrade_reason_label))
        .collect();
    Ok((PyBatchLookAngles::from_arcs(epoch_count, &arcs), degraded))
}

fn pass_error_detail<'py>(py: Python<'py>, error: &CorePassError) -> PyResult<Bound<'py, PyDict>> {
    let node = PyDict::new(py);
    let fields = PyDict::new(py);
    match error {
        CorePassError::InvalidInput { field, reason } => {
            node.set_item("kind", "invalid_input")?;
            fields.set_item("field", field)?;
            fields.set_item("reason", reason)?;
            if let Some(code) = error.sgp4_code() {
                fields.set_item("sgp4_code", code)?;
            }
        }
        CorePassError::Ut1OutsideCoverage(reason) => {
            node.set_item("kind", "ut1_outside_coverage")?;
            fields.set_item("reason", crate::degrade_reason_label(*reason))?;
        }
    }
    node.set_item("fields", fields)?;
    Ok(node)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOpsMode>()?;
    m.add_class::<PyTideSystem>()?;
    m.add_class::<PyForceModel>()?;
    m.add_class::<PySolarRadiationPressure>()?;
    m.add_class::<PyForceModelComponents>()?;
    m.add_class::<PyForceModelKind>()?;
    m.add_class::<PyIntegrator>()?;
    m.add_class::<PyGroundStation>()?;
    m.add_class::<PyChecksumWarning>()?;
    m.add_class::<PyLoss>()?;
    m.add_class::<PyXScale>()?;
    m.add_class::<PyFitSample>()?;
    m.add_class::<PyFitEpoch>()?;
    m.add_class::<PyTleFitMetadata>()?;
    m.add_class::<PyFitOmmHeader>()?;
    m.add_class::<PyFitStatistics>()?;
    m.add_class::<PyTleFit>()?;
    m.add_class::<PyDecayLatch>()?;
    m.add_class::<PyDecayLatchPropagation>()?;
    m.add_class::<PySgp4Satellite>()?;
    m.add_class::<PyOmmSatellite>()?;
    m.add_class::<PyTle>()?;
    m.add_class::<PyNamedTle>()?;
    m.add_class::<PyRejectedTleRecord>()?;
    m.add_class::<PyTleFile>()?;
    m.add_class::<PyTlePolicy>()?;
    m.add_class::<PyTlePropagation>()?;
    m.add_class::<PyLookAngle>()?;
    m.add_class::<PyLookAngles>()?;
    m.add_class::<PyVisibilitySeries>()?;
    m.add_class::<PySatellitePass>()?;
    m.add_class::<PyExactSatellitePass>()?;
    m.add_class::<PyEphemeris>()?;
    m.add_class::<PyBatchPropagation>()?;
    m.add_class::<PyBatchLookAngles>()?;
    m.add_class::<PyBatchGroundTracks>()?;
    m.add_class::<PyVisibleSatellite>()?;
    m.add_class::<PyGroundTrack>()?;
    m.add_class::<PyFleetPass>()?;
    m.add_class::<PyExactFleetPass>()?;
    m.add_class::<PyConstellation>()?;
    m.add_function(wrap_pyfunction!(parse_tle_file, m)?)?;
    m.add_function(wrap_pyfunction!(fit_tle, m)?)?;
    m.add_function(wrap_pyfunction!(propagate_state, m)?)?;
    m.add_function(wrap_pyfunction!(propagate_batch, m)?)?;
    m.add_function(wrap_pyfunction!(look_angles_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ground_tracks_batch, m)?)?;
    m.add_function(wrap_pyfunction!(visible_from_satellites, m)?)?;
    m.add_function(wrap_pyfunction!(visible_from_satellites_detailed, m)?)?;
    m.add_function(wrap_pyfunction!(pass_instant_to_utc_epoch, m)?)?;
    m.add_function(wrap_pyfunction!(find_exact_passes, m)?)?;
    m.add_function(wrap_pyfunction!(find_exact_passes_with_validity, m)?)?;
    m.add_function(wrap_pyfunction!(find_exact_passes_batch, m)?)?;
    m.add_function(wrap_pyfunction!(find_exact_passes_batch_with_validity, m)?)?;
    m.add_function(wrap_pyfunction!(look_angle_at_instant, m)?)?;
    m.add_function(wrap_pyfunction!(look_angle_at_instant_with_validity, m)?)?;
    m.add_function(wrap_pyfunction!(look_angle_arc_at_instants, m)?)?;
    m.add_function(wrap_pyfunction!(
        look_angle_arc_at_instants_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(look_angles_batch_at_instants, m)?)?;
    m.add_function(wrap_pyfunction!(
        look_angles_batch_at_instants_with_validity,
        m
    )?)?;
    Ok(())
}
