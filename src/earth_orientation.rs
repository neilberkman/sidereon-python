//! IERS 2010 orientation from daily Earth orientation parameters.

use std::sync::Arc;

use numpy::PyArray2;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use sidereon_core::astro::frames::iau2006::Iau2006Rotation;
use sidereon_core::astro::frames::transforms::{FrameTransformError, PolarMotion};
use sidereon_core::astro::frames::{
    EarthOrientation, EarthOrientationProvider, Iers2010EarthOrientationProvider, Iers2010EopSample,
};
use sidereon_core::astro::propagator::api::PropagationContext;

use crate::de::PyDeEphemeris;
use crate::frame_rotations::EpochArgument;
use crate::marshal::rows3_to_array;
use crate::orientation_provider::ProviderArgument;
use crate::{binding_error, degrade_reason_label, PyValidityMode, SolveError};

pub(crate) fn frame_error(error: FrameTransformError) -> PyErr {
    let exception = SolveError::new_err(error.to_string());
    match error {
        FrameTransformError::InvalidInput { field, reason } => {
            binding_error(exception, "invalid_input", |detail| {
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)
            })
        }
        FrameTransformError::Ut1OutsideCoverage { reason } => {
            binding_error(exception, "ut1_outside_coverage", |detail| {
                detail.set_item("reason", degrade_reason_label(reason))
            })
        }
    }
}

/// Daily Earth orientation sample for IERS 2010.
///
/// `lod_s`, `dx_arcsec` and `dy_arcsec` are `None` where they are missing, as in
/// predicted rows of IERS files.
#[pyclass(module = "sidereon._sidereon", name = "Iers2010EopSample", eq, frozen)]
#[derive(Clone)]
pub struct PyIers2010EopSample(pub(crate) Iers2010EopSample);

impl PartialEq for PyIers2010EopSample {
    /// A missing value, which the engine marks with NaN, equals a missing value.
    fn eq(&self, other: &Self) -> bool {
        let values = |sample: &Iers2010EopSample| {
            (
                (sample.mjd_utc, sample.xp_arcsec, sample.yp_arcsec),
                (sample.ut1_minus_utc_s, sample.lod()),
                (stated(sample.dx_arcsec), stated(sample.dy_arcsec)),
                sample.pole_rates_rad_s,
            )
        };
        values(&self.0) == values(&other.0)
    }
}

/// `None` for the engine's mark of a missing value.
fn stated(value: f64) -> Option<f64> {
    (!value.is_nan()).then_some(value)
}

#[pymethods]
impl PyIers2010EopSample {
    /// Specify daily Earth orientation parameters and optional pole rates.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (mjd_utc, xp_arcsec, yp_arcsec, ut1_minus_utc_s, lod_s, dx_arcsec, dy_arcsec, pole_rates_rad_s=None))]
    fn new(
        mjd_utc: i32,
        xp_arcsec: f64,
        yp_arcsec: f64,
        ut1_minus_utc_s: f64,
        lod_s: Option<f64>,
        dx_arcsec: Option<f64>,
        dy_arcsec: Option<f64>,
        pole_rates_rad_s: Option<[f64; 2]>,
    ) -> Self {
        Self(Iers2010EopSample {
            mjd_utc,
            xp_arcsec,
            yp_arcsec,
            ut1_minus_utc_s,
            lod_s: lod_s.unwrap_or(Iers2010EopSample::MISSING),
            dx_arcsec: dx_arcsec.unwrap_or(Iers2010EopSample::MISSING),
            dy_arcsec: dy_arcsec.unwrap_or(Iers2010EopSample::MISSING),
            pole_rates_rad_s,
        })
    }

    /// UTC Modified Julian Date at midnight.
    #[getter]
    fn mjd_utc(&self) -> i32 {
        self.0.mjd_utc
    }

    /// Polar motion X in arcseconds.
    #[getter]
    fn xp_arcsec(&self) -> f64 {
        self.0.xp_arcsec
    }

    /// Polar motion Y in arcseconds.
    #[getter]
    fn yp_arcsec(&self) -> f64 {
        self.0.yp_arcsec
    }

    /// UT1 minus UTC in seconds.
    #[getter]
    fn ut1_minus_utc_s(&self) -> f64 {
        self.0.ut1_minus_utc_s
    }

    /// Excess length of day in seconds, or `None` if it is missing.
    #[getter]
    fn lod_s(&self) -> Option<f64> {
        self.0.lod()
    }

    /// Celestial intermediate pole X correction in arcseconds, or `None` if it is
    /// missing.
    #[getter]
    fn dx_arcsec(&self) -> Option<f64> {
        stated(self.0.dx_arcsec)
    }

    /// Celestial intermediate pole Y correction in arcseconds, or `None` if it is
    /// missing.
    #[getter]
    fn dy_arcsec(&self) -> Option<f64> {
        stated(self.0.dy_arcsec)
    }

    /// Optional x and y pole rates in radians per second.
    #[getter]
    fn pole_rates_rad_s(&self) -> Option<[f64; 2]> {
        self.0.pole_rates_rad_s
    }
}

/// Orientation and rotation rates between GCRF and ITRF.
#[pyclass(module = "sidereon._sidereon", name = "EarthOrientation", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyEarthOrientation(pub(crate) EarthOrientation);

#[pymethods]
impl PyEarthOrientation {
    /// The orientation from the UT1 of an `Instant` or `ResolvedTimeScales` and the stated
    /// polar motion, which is zero when it is left out. `validity` is the rule for an epoch
    /// outside the UT1 table, which `ut1_degraded` reports.
    #[staticmethod]
    #[pyo3(signature = (epoch, polar_motion=None, *, validity=PyValidityMode::default()))]
    fn from_time_scales(
        epoch: EpochArgument,
        polar_motion: Option<crate::body_observe::PyPolarMotion>,
        validity: PyValidityMode,
    ) -> PyResult<Self> {
        let pole = polar_motion.map_or(PolarMotion::ZERO, |pole| pole.inner);
        EarthOrientation::from_time_scales_with_validity(&epoch.0, pole, validity.into())
            .map(|orientation| Self(orientation.value))
            .map_err(frame_error)
    }

    /// The time scales of the epoch.
    fn time_scales(&self) -> crate::eop::PyResolvedTimeScales {
        let scales = self.0.time_scales();
        crate::eop::PyResolvedTimeScales::from_core(scales, self.ut1_degraded())
    }

    /// The polar motion of the orientation.
    fn polar_motion(&self) -> crate::body_observe::PyPolarMotion {
        crate::body_observe::PyPolarMotion {
            inner: self.0.polar_motion(),
        }
    }

    /// Rotate a position in kilometres from GCRF into ITRF.
    fn gcrf_to_itrf_position_km(&self, position_gcrf_km: [f64; 3]) -> PyResult<[f64; 3]> {
        self.0
            .gcrf_to_itrf_position_km(position_gcrf_km)
            .map_err(frame_error)
    }

    /// Rotate a position in kilometres from ITRF into GCRF.
    fn itrf_to_gcrf_position_km(&self, position_itrf_km: [f64; 3]) -> PyResult<[f64; 3]> {
        self.0
            .itrf_to_gcrf_position_km(position_itrf_km)
            .map_err(frame_error)
    }

    /// Convert position and velocity from GCRF into ITRF, in kilometres and km/s. The
    /// velocity is that relative to the rotating Earth.
    fn gcrf_to_itrf_state_km(
        &self,
        position_gcrf_km: [f64; 3],
        velocity_gcrf_km_s: [f64; 3],
    ) -> PyResult<([f64; 3], [f64; 3])> {
        self.0
            .gcrf_to_itrf_state_km(position_gcrf_km, velocity_gcrf_km_s)
            .map_err(frame_error)
    }

    /// Convert position and velocity from ITRF into GCRF, in kilometres and km/s.
    fn itrf_to_gcrf_state_km(
        &self,
        position_itrf_km: [f64; 3],
        velocity_itrf_km_s: [f64; 3],
    ) -> PyResult<([f64; 3], [f64; 3])> {
        self.0
            .itrf_to_gcrf_state_km(position_itrf_km, velocity_itrf_km_s)
            .map_err(frame_error)
    }

    /// IERS 2010 rotation quaternion, scalar component first.
    fn iers2010_quaternion(&self) -> Option<[f64; 4]> {
        self.0.iers2010_quaternion()
    }

    /// Rate of Earth rotation in ITRF, radians per second.
    fn earth_rotation_vector_itrf_rad_s(&self) -> [f64; 3] {
        self.0.earth_rotation_vector_itrf_rad_s()
    }

    /// First UT1 table departure, if this orientation contains one.
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.0.ut1_degraded().map(degrade_reason_label)
    }

    /// Rotation from GCRF into ITRF.
    fn gcrf_to_itrf_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.0.gcrf_to_itrf_matrix())
    }

    /// Rotation from ITRF into GCRF.
    fn itrf_to_gcrf_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.0.itrf_to_gcrf_matrix())
    }

    /// Time derivative of the GCRF to ITRF rotation, per second.
    fn gcrf_to_itrf_rotation_rate_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.0.gcrf_to_itrf_rotation_rate_matrix())
    }

    /// Time derivative of the ITRF to GCRF rotation, per second.
    fn itrf_to_gcrf_rotation_rate_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.0.itrf_to_gcrf_rotation_rate_matrix())
    }

    /// Rotate a terrestrial ITRF position vector in metres into GCRF.
    fn itrf_to_gcrf_position_m(&self, position_itrf_m: [f64; 3]) -> PyResult<[f64; 3]> {
        self.0
            .itrf_to_gcrf_position_m(position_itrf_m)
            .map_err(frame_error)
    }
}

/// IAU 2006 orientation with separate celestial and terrestrial rotations through CIRS.
#[pyclass(module = "sidereon._sidereon", name = "Iau2006Rotation", frozen)]
#[derive(Clone, Copy)]
pub struct PyIau2006Rotation(Iau2006Rotation);

#[pymethods]
impl PyIau2006Rotation {
    /// Evaluate orientation from two-part TT and UT1 Julian dates and polar motion `[xp, yp]` in radians.
    #[new]
    fn new(tt: [f64; 2], ut1: [f64; 2], polar_motion_rad: [f64; 2]) -> PyResult<Self> {
        Iau2006Rotation::new(tt, ut1, polar_motion_rad)
            .map(Self)
            .map_err(frame_error)
    }

    /// Evaluate orientation from a two-part UTC Julian date and bracketing IERS samples.
    #[staticmethod]
    fn from_utc(
        utc: [f64; 2],
        before: &PyIers2010EopSample,
        after: &PyIers2010EopSample,
    ) -> PyResult<Self> {
        Iau2006Rotation::from_utc(utc, before.0, after.0)
            .map(Self)
            .map_err(frame_error)
    }

    /// Evaluate the rotation using a caller-supplied leap-second table.
    #[staticmethod]
    fn from_utc_with_leap_seconds(
        utc: [f64; 2],
        before: &PyIers2010EopSample,
        after: &PyIers2010EopSample,
        leap_seconds: &crate::eop::PyLeapSecondFile,
    ) -> PyResult<Self> {
        Iau2006Rotation::from_utc_with_leap_seconds(
            utc,
            before.0,
            after.0,
            &leap_seconds.core_entries(),
        )
        .map(Self)
        .map_err(frame_error)
    }

    /// Interpolate UT1 minus UTC and polar motion between daily rows.
    #[staticmethod]
    #[pyo3(signature = (utc, before, after, *, leap_seconds=None))]
    fn interpolate_eop_utc(
        utc: [f64; 2],
        before: &PyIers2010EopSample,
        after: &PyIers2010EopSample,
        leap_seconds: Option<&crate::eop::PyLeapSecondFile>,
    ) -> PyResult<(f64, crate::body_observe::PyPolarMotion)> {
        let result = match leap_seconds {
            Some(leaps) => Iau2006Rotation::interpolate_eop_utc_with_leap_seconds(
                utc,
                before.0,
                after.0,
                &leaps.core_entries(),
            ),
            None => Iau2006Rotation::interpolate_eop_utc(utc, before.0, after.0),
        };
        result
            .map(|(ut1, inner)| (ut1, crate::body_observe::PyPolarMotion { inner }))
            .map_err(frame_error)
    }

    /// Interpolate EOP using a caller-supplied leap-second table.
    #[staticmethod]
    fn interpolate_eop_utc_with_leap_seconds(
        utc: [f64; 2],
        before: &PyIers2010EopSample,
        after: &PyIers2010EopSample,
        leap_seconds: &crate::eop::PyLeapSecondFile,
    ) -> PyResult<(f64, crate::body_observe::PyPolarMotion)> {
        Self::interpolate_eop_utc(utc, before, after, Some(leap_seconds))
    }

    /// GCRS-to-CIRS rotation matrix as a `(3, 3)` numpy array.
    fn gcrs_to_cirs_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, self.0.gcrs_to_cirs_matrix())
    }

    /// CIRS-to-ITRS rotation matrix as a `(3, 3)` numpy array.
    fn cirs_to_itrs_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, self.0.cirs_to_itrs_matrix())
    }

    /// Rotate a geocentric vector from GCRS to ITRS, preserving its units.
    #[allow(clippy::wrong_self_convention)]
    fn to_itrs(&self, position: [f64; 3]) -> [f64; 3] {
        self.0.to_itrs(position)
    }

    /// Rotate a geocentric vector from ITRS to GCRS, preserving its units.
    #[allow(clippy::wrong_self_convention)]
    fn to_gcrs(&self, position: [f64; 3]) -> [f64; 3] {
        self.0.to_gcrs(position)
    }

    fn __repr__(&self) -> String {
        "Iau2006Rotation(...)".to_string()
    }
}

/// CIO-based IERS 2010 provider from daily Earth orientation samples.
#[pyclass(
    module = "sidereon._sidereon",
    name = "Iers2010EarthOrientationProvider",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PyIers2010EarthOrientationProvider(pub(crate) Arc<Iers2010EarthOrientationProvider>);

#[pymethods]
impl PyIers2010EarthOrientationProvider {
    /// Build a strict provider from samples in increasing UTC MJD order.
    #[new]
    fn new(samples: Vec<PyIers2010EopSample>) -> PyResult<Self> {
        Iers2010EarthOrientationProvider::new(samples.into_iter().map(|sample| sample.0).collect())
            .map(Arc::new)
            .map(Self)
            .map_err(frame_error)
    }

    /// Build a provider using daily EOP rows and a caller-supplied leap-second table.
    #[staticmethod]
    fn new_with_leap_seconds(
        samples: Vec<PyIers2010EopSample>,
        leap_seconds: &crate::eop::PyLeapSecondFile,
    ) -> PyResult<Self> {
        Iers2010EarthOrientationProvider::new_with_leap_seconds(
            samples.into_iter().map(|sample| sample.0).collect(),
            leap_seconds.core_entries(),
        )
        .map(Arc::new)
        .map(Self)
        .map_err(frame_error)
    }

    /// Select the policy for epochs outside available samples.
    fn with_validity(&self, validity: PyValidityMode) -> Self {
        Self(Arc::new(
            self.0.as_ref().clone().with_validity(validity.into()),
        ))
    }

    /// Evaluate at UTC MJD and seconds within that UTC day.
    fn orientation_at_utc_mjd(
        &self,
        mjd_utc: i32,
        seconds_in_day: f64,
    ) -> PyResult<PyEarthOrientation> {
        self.0
            .orientation_at_utc_mjd(mjd_utc, seconds_in_day)
            .map(PyEarthOrientation)
            .map_err(frame_error)
    }

    /// Evaluate at TDB seconds from J2000.
    fn orientation_at_tdb_seconds(&self, epoch_tdb_seconds: f64) -> PyResult<PyEarthOrientation> {
        self.0
            .orientation_at_tdb_seconds(epoch_tdb_seconds)
            .map(PyEarthOrientation)
            .map_err(frame_error)
    }
}

/// Optional external ephemeris and terrestrial orientation for force evaluation.
#[pyclass(module = "sidereon._sidereon", name = "PropagationContext")]
#[derive(Clone, Default)]
pub struct PyPropagationContext {
    inner: PropagationContext,
    de: Option<PyDeEphemeris>,
    provider: Option<ProviderArgument>,
}

impl PyPropagationContext {
    /// Make one call with the context. An exception of an orientation function that made it
    /// fail is raised in place of its error.
    pub(crate) fn call<T>(
        &self,
        call: impl FnOnce(&PropagationContext) -> PyResult<T>,
    ) -> PyResult<T> {
        match &self.provider {
            Some(provider) if provider.has_function() => {
                let provider = provider.for_call();
                // The copy records departures from the UT1 table in the same place.
                let context = self
                    .inner
                    .clone()
                    .with_body_fixed_frame_provider(provider.provider.clone());
                provider.raised(call(&context))
            }
            _ => call(&self.inner),
        }
    }

    /// The context for the options of a fit, which cannot raise the exception of an
    /// orientation function.
    pub(crate) fn for_fit(&self) -> PyResult<PropagationContext> {
        if let Some(provider) = &self.provider {
            provider
                .clone()
                .without_function("the propagation_context of a fit")?;
        }
        Ok(self.inner.clone())
    }
}

#[pymethods]
impl PyPropagationContext {
    /// Build an empty context using the core defaults.
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Use a DE ephemeris for Sun and Moon positions during propagation.
    fn with_de_ephemeris(&self, ephemeris: &PyDeEphemeris) -> Self {
        Self {
            inner: self.inner.clone().with_de_ephemeris(ephemeris.0.clone()),
            de: Some(ephemeris.clone()),
            provider: self.provider.clone(),
        }
    }

    /// Return the attached ephemeris if supplied.
    fn de_ephemeris(&self) -> Option<PyDeEphemeris> {
        self.de.clone()
    }

    /// Use an Earth orientation provider for the terrestrial frame during propagation: a
    /// `Iers2010EarthOrientationProvider`, `PolarMotionSeriesEarthOrientationProvider`,
    /// `TdbEarthOrientationProvider` or `EarthOrientationFunctionProvider`.
    fn with_body_fixed_frame_provider(&self, provider: ProviderArgument) -> Self {
        Self {
            inner: self
                .inner
                .clone()
                .with_body_fixed_frame_provider(provider.provider.clone()),
            de: self.de.clone(),
            provider: Some(provider),
        }
    }

    /// The same as `with_body_fixed_frame_provider`.
    fn with_polar_motion_provider(&self, provider: ProviderArgument) -> Self {
        self.with_body_fixed_frame_provider(provider)
    }

    /// First recorded departure from UT1 coverage, if any.
    fn ut1_departure(&self) -> Option<&'static str> {
        self.inner.ut1_departure().map(degrade_reason_label)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyIers2010EopSample>()?;
    m.add_class::<PyEarthOrientation>()?;
    m.add_class::<PyIau2006Rotation>()?;
    m.add_class::<PyIers2010EarthOrientationProvider>()?;
    m.add_class::<PyPropagationContext>()?;
    Ok(())
}
