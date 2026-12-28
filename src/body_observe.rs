//! General ground-site body observation binding.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule};

use sidereon::passes::UtcInstant;
use sidereon_core::astro::bodies::observe as core;
use sidereon_core::astro::frames::transforms::{
    with_ut1_validity, FrameTransformError, GeodeticStationKm, PolarMotion,
};
use sidereon_core::astro::time::{TimeScales, Validated};

use crate::frame_rotations::EpochArgument;
use crate::marshal::{fixed_array_from_any, FinitePolicy};
use crate::spk::PySpk;
use crate::{degrade_reason_label, PyValidityMode};

/// `Ut1OutsideCoverageError` for an instant outside the UT1 table, `ValueError` for every
/// other refusal.
fn to_observe_err(err: core::ObserveError) -> PyErr {
    match err {
        core::ObserveError::FrameTransform(FrameTransformError::Ut1OutsideCoverage { reason }) => {
            crate::ut1_outside_coverage_err("body observation", reason)
        }
        core::ObserveError::SunMoon(error) => crate::bodies::sun_moon_value_error(error),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn station(latitude_deg: f64, longitude_deg: f64, altitude_km: f64) -> GeodeticStationKm {
    GeodeticStationKm {
        latitude_deg,
        longitude_deg,
        altitude_km,
    }
}

#[pyclass(module = "sidereon._sidereon", name = "PolarMotion")]
#[derive(Clone, Copy)]
/// Polar motion offsets for apparent-place reductions.
pub struct PyPolarMotion {
    pub(crate) inner: PolarMotion,
}

impl PyPolarMotion {
    fn inner(&self) -> PolarMotion {
        self.inner
    }
}

#[pymethods]
impl PyPolarMotion {
    /// Build polar motion offsets in radians.
    #[new]
    fn new(xp_rad: f64, yp_rad: f64) -> PyResult<Self> {
        PolarMotion::from_radians(xp_rad, yp_rad)
            .map(|inner| Self { inner })
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Build polar motion offsets in arcseconds, the unit of the IERS tables.
    #[staticmethod]
    fn from_arcseconds(xp_arcsec: f64, yp_arcsec: f64) -> PyResult<Self> {
        PolarMotion::from_arcseconds(xp_arcsec, yp_arcsec)
            .map(|inner| Self { inner })
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    #[getter]
    fn xp_rad(&self) -> f64 {
        self.inner.xp_rad
    }

    #[getter]
    fn yp_rad(&self) -> f64 {
        self.inner.yp_rad
    }

    fn __repr__(&self) -> String {
        format!(
            "PolarMotion(xp_rad={:.6e}, yp_rad={:.6e})",
            self.inner.xp_rad, self.inner.yp_rad
        )
    }
}

#[pyclass(module = "sidereon._sidereon", name = "Refraction")]
#[derive(Clone, Copy)]
/// Simple atmospheric refraction settings for topocentric apparent places.
pub struct PyRefraction {
    inner: core::Refraction,
}

impl PyRefraction {
    fn inner(&self) -> core::Refraction {
        self.inner
    }
}

#[pymethods]
impl PyRefraction {
    /// Build refraction settings from pressure and temperature.
    #[new]
    fn new(pressure_mbar: f64, temperature_c: f64) -> Self {
        Self {
            inner: core::Refraction {
                pressure_mbar,
                temperature_c,
            },
        }
    }

    #[getter]
    fn pressure_mbar(&self) -> f64 {
        self.inner.pressure_mbar
    }

    #[getter]
    fn temperature_c(&self) -> f64 {
        self.inner.temperature_c
    }

    fn __repr__(&self) -> String {
        format!(
            "Refraction(pressure_mbar={:.3}, temperature_c={:.3})",
            self.inner.pressure_mbar, self.inner.temperature_c
        )
    }
}

#[pyclass(module = "sidereon._sidereon", name = "ObserveOptions")]
#[derive(Clone, Copy)]
/// Options controlling apparent-place corrections for body observation.
pub struct PyObserveOptions {
    inner: core::ObserveOptions,
}

impl PyObserveOptions {
    fn inner(&self) -> core::ObserveOptions {
        self.inner
    }
}

#[pymethods]
impl PyObserveOptions {
    /// Build body-observation options.
    ///
    /// Omitted polar motion and refraction use the core defaults for those corrections.
    #[new]
    #[pyo3(signature = (polar_motion=None, refraction=None, deflection=sidereon_core::astro::bodies::ObserveOptions::default().deflection, aberration=sidereon_core::astro::bodies::ObserveOptions::default().aberration), text_signature = "(polar_motion=None, refraction=None, deflection=True, aberration=True)")]
    fn new(
        polar_motion: Option<&PyPolarMotion>,
        refraction: Option<&PyRefraction>,
        deflection: bool,
        aberration: bool,
    ) -> Self {
        let inner = core::ObserveOptions::default()
            .with_polar_motion(polar_motion.map(PyPolarMotion::inner))
            .with_refraction(refraction.map(PyRefraction::inner))
            .with_deflection(deflection)
            .with_aberration(aberration);
        Self { inner }
    }

    #[getter]
    fn deflection(&self) -> bool {
        self.inner.deflection
    }

    #[getter]
    fn aberration(&self) -> bool {
        self.inner.aberration
    }

    #[getter]
    fn polar_motion(&self) -> Option<PyPolarMotion> {
        self.inner.polar_motion.map(|inner| PyPolarMotion { inner })
    }

    #[getter]
    fn refraction(&self) -> Option<PyRefraction> {
        self.inner.refraction.map(|inner| PyRefraction { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "ObserveOptions(polar_motion={}, refraction={}, deflection={}, aberration={})",
            self.inner.polar_motion.is_some(),
            self.inner.refraction.is_some(),
            self.inner.deflection,
            self.inner.aberration
        )
    }
}

enum TargetKind {
    Sun,
    Moon,
    Spk {
        kernel: Py<PySpk>,
        naif_id: i32,
    },
    BarycentricState {
        kernel: Py<PySpk>,
        position_km: [f64; 3],
        velocity_km_s: [f64; 3],
    },
}

#[pyclass(module = "sidereon._sidereon", name = "Target")]
/// Target body selector for `observe_body`.
pub struct PyTarget {
    kind: TargetKind,
}

#[pymethods]
impl PyTarget {
    /// Select the Sun as the observation target.
    #[staticmethod]
    fn sun() -> Self {
        Self {
            kind: TargetKind::Sun,
        }
    }

    /// Select the Moon as the observation target.
    #[staticmethod]
    fn moon() -> Self {
        Self {
            kind: TargetKind::Moon,
        }
    }

    /// Select a body from an SPK kernel by NAIF id.
    #[staticmethod]
    fn spk(kernel: Py<PySpk>, naif_id: i32) -> Self {
        Self {
            kind: TargetKind::Spk { kernel, naif_id },
        }
    }

    /// Select a barycentric state evaluated against an SPK kernel.
    ///
    /// Position and velocity may be numpy arrays or ordinary Python sequences of three finite floats.
    #[staticmethod]
    fn barycentric_state(
        kernel: Py<PySpk>,
        position_km: &Bound<'_, PyAny>,
        velocity_km_s: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let position_km =
            fixed_array_from_any::<3>("position_km", position_km, FinitePolicy::RequireFinite)?;
        let velocity_km_s =
            fixed_array_from_any::<3>("velocity_km_s", velocity_km_s, FinitePolicy::RequireFinite)?;
        Ok(Self {
            kind: TargetKind::BarycentricState {
                kernel,
                position_km,
                velocity_km_s,
            },
        })
    }
}

#[pyclass(module = "sidereon._sidereon", name = "Equatorial")]
#[derive(Clone, Copy)]
/// Equatorial coordinates for an observed body.
pub struct PyEquatorial {
    inner: core::Equatorial,
}

#[pymethods]
impl PyEquatorial {
    #[getter]
    fn right_ascension_deg(&self) -> f64 {
        self.inner.right_ascension_deg
    }

    #[getter]
    fn right_ascension_hours(&self) -> f64 {
        self.inner.right_ascension_hours
    }

    #[getter]
    fn declination_deg(&self) -> f64 {
        self.inner.declination_deg
    }

    #[getter]
    fn distance_km(&self) -> f64 {
        self.inner.distance_km
    }

    fn __repr__(&self) -> String {
        format!(
            "Equatorial(right_ascension_deg={:.6}, declination_deg={:.6}, distance_km={:.3})",
            self.inner.right_ascension_deg, self.inner.declination_deg, self.inner.distance_km
        )
    }
}

#[pyclass(module = "sidereon._sidereon", name = "Horizontal")]
#[derive(Clone, Copy)]
/// Topocentric horizontal coordinates for an observed body.
pub struct PyHorizontal {
    inner: core::Horizontal,
}

#[pymethods]
impl PyHorizontal {
    #[getter]
    fn azimuth_deg(&self) -> f64 {
        self.inner.azimuth_deg
    }

    #[getter]
    fn elevation_deg(&self) -> f64 {
        self.inner.elevation_deg
    }

    #[getter]
    fn range_km(&self) -> f64 {
        self.inner.range_km
    }

    fn __repr__(&self) -> String {
        format!(
            "Horizontal(azimuth_deg={:.6}, elevation_deg={:.6}, range_km={:.3})",
            self.inner.azimuth_deg, self.inner.elevation_deg, self.inner.range_km
        )
    }
}

#[pyclass(module = "sidereon._sidereon", name = "Ecliptic")]
#[derive(Clone, Copy)]
/// Ecliptic coordinates for an observed body.
pub struct PyEcliptic {
    inner: core::Ecliptic,
}

#[pymethods]
impl PyEcliptic {
    #[getter]
    fn longitude_deg(&self) -> f64 {
        self.inner.longitude_deg
    }

    #[getter]
    fn latitude_deg(&self) -> f64 {
        self.inner.latitude_deg
    }

    #[getter]
    fn distance_km(&self) -> f64 {
        self.inner.distance_km
    }

    fn __repr__(&self) -> String {
        format!(
            "Ecliptic(longitude_deg={:.6}, latitude_deg={:.6}, distance_km={:.3})",
            self.inner.longitude_deg, self.inner.latitude_deg, self.inner.distance_km
        )
    }
}

#[pyclass(module = "sidereon._sidereon", name = "Observation")]
#[derive(Clone, Copy)]
/// Complete apparent-place observation result for a target body.
pub struct PyObservation {
    inner: core::Observation,
    ut1_degraded: Option<&'static str>,
}

impl From<Validated<core::Observation>> for PyObservation {
    fn from(result: Validated<core::Observation>) -> Self {
        Self {
            inner: result.value,
            ut1_degraded: result.degraded.map(degrade_reason_label),
        }
    }
}

#[pymethods]
impl PyObservation {
    #[getter]
    fn astrometric(&self) -> PyEquatorial {
        PyEquatorial {
            inner: self.inner.astrometric,
        }
    }

    #[getter]
    fn apparent_icrs(&self) -> PyEquatorial {
        PyEquatorial {
            inner: self.inner.apparent_icrs,
        }
    }

    #[getter]
    fn apparent(&self) -> PyEquatorial {
        PyEquatorial {
            inner: self.inner.apparent,
        }
    }

    #[getter]
    fn horizontal(&self) -> PyHorizontal {
        PyHorizontal {
            inner: self.inner.horizontal,
        }
    }

    #[getter]
    fn hour_angle_deg(&self) -> f64 {
        self.inner.hour_angle_deg
    }

    #[getter]
    fn hour_angle_hours(&self) -> f64 {
        self.inner.hour_angle_hours
    }

    #[getter]
    fn ecliptic(&self) -> PyEcliptic {
        PyEcliptic {
            inner: self.inner.ecliptic,
        }
    }

    #[getter]
    fn reduced(&self) -> bool {
        self.inner.reduced
    }

    /// `"before_coverage"` or `"after_coverage"` if the epoch lies outside the UT1 table and
    /// `validity` let it through, otherwise `None`.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.ut1_degraded
    }

    fn __repr__(&self) -> String {
        format!(
            "Observation(hour_angle_deg={:.6}, reduced={})",
            self.inner.hour_angle_deg, self.inner.reduced
        )
    }
}

/// Observe `target` at time scales under a UT1 rule.
fn observe_at(
    py: Python<'_>,
    station: &GeodeticStationKm,
    scales: &TimeScales,
    target: &PyTarget,
    options: Option<&PyObserveOptions>,
    validity: PyValidityMode,
) -> PyResult<PyObservation> {
    let options = options.map(PyObserveOptions::inner).unwrap_or_default();
    if options.polar_motion.is_some() && matches!(target.kind, TargetKind::Sun | TargetKind::Moon) {
        return Err(PyValueError::new_err(
            "polar_motion applies only to a target from an SPK kernel",
        ));
    }
    let kernel = match &target.kind {
        TargetKind::Sun | TargetKind::Moon => None,
        TargetKind::Spk { kernel, .. } | TargetKind::BarycentricState { kernel, .. } => {
            Some(kernel.borrow(py))
        }
    };
    let target = match (&target.kind, &kernel) {
        (TargetKind::Spk { naif_id, .. }, Some(kernel)) => core::Target::Spk {
            kernel: &kernel.inner,
            naif_id: *naif_id,
        },
        (
            TargetKind::BarycentricState {
                position_km,
                velocity_km_s,
                ..
            },
            Some(kernel),
        ) => core::Target::BarycentricState {
            kernel: &kernel.inner,
            position_km: *position_km,
            velocity_km_s: *velocity_km_s,
        },
        (TargetKind::Moon, _) => core::Target::Moon,
        _ => core::Target::Sun,
    };
    with_ut1_validity(scales, validity.into(), |scales| {
        core::observe_with_time_scales(station, scales, target, options)
    })
    .map(PyObservation::from)
    .map_err(to_observe_err)
}

fn utc_scales(epoch_unix_us: i64) -> PyResult<TimeScales> {
    UtcInstant::from_unix_microseconds(epoch_unix_us)
        .try_time_scales()
        .ok_or_else(|| {
            PyValueError::new_err("invalid frame transform datetime: invalid UTC instant")
        })
}

#[pyfunction]
#[pyo3(signature = (latitude_deg, longitude_deg, altitude_km, epoch_unix_us, target, options=None, *, validity=PyValidityMode::default()))]
/// Observe the Sun, Moon, SPK body, or barycentric target from a ground station.
///
/// Latitude and longitude are supplied in degrees and the epoch is Unix microseconds.
/// The analytic Sun and Moon have no deflection, aberration or polar motion:
/// `ObserveOptions.deflection` and `aberration` do not apply to them, and
/// `polar_motion` raises `ValueError`. `validity` is the rule for an epoch outside the
/// UT1 table.
#[allow(clippy::too_many_arguments)]
fn observe_body(
    py: Python<'_>,
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    epoch_unix_us: i64,
    target: &PyTarget,
    options: Option<&PyObserveOptions>,
    validity: PyValidityMode,
) -> PyResult<PyObservation> {
    observe_at(
        py,
        &station(latitude_deg, longitude_deg, altitude_km),
        &utc_scales(epoch_unix_us)?,
        target,
        options,
        validity,
    )
}

#[pyfunction]
#[pyo3(signature = (latitude_deg, longitude_deg, altitude_km, epoch, target, options=None, *, validity=PyValidityMode::default()))]
/// As `observe_body`, at an `Instant` or at the `ResolvedTimeScales` of the caller's
/// time tables.
#[allow(clippy::too_many_arguments)]
fn observe_body_at_time_scales(
    py: Python<'_>,
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    epoch: EpochArgument,
    target: &PyTarget,
    options: Option<&PyObserveOptions>,
    validity: PyValidityMode,
) -> PyResult<PyObservation> {
    observe_at(
        py,
        &station(latitude_deg, longitude_deg, altitude_km),
        &epoch.0,
        target,
        options,
        validity,
    )
}

#[pyfunction]
#[pyo3(signature = (latitude_deg, longitude_deg, altitude_km, epoch_unix_us, kernel, naif_id, *, validity=PyValidityMode::default()))]
/// Observe one SPK body from a ground station.
///
/// This convenience wrapper uses the default observation options. `validity` is the rule
/// for an epoch outside the UT1 table.
fn observe_spk_body(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    epoch_unix_us: i64,
    kernel: &PySpk,
    naif_id: i32,
    validity: PyValidityMode,
) -> PyResult<PyObservation> {
    core::observe_spk_body_with_validity(
        &station(latitude_deg, longitude_deg, altitude_km),
        UtcInstant::from_unix_microseconds(epoch_unix_us),
        &kernel.inner,
        naif_id,
        validity.into(),
    )
    .map(PyObservation::from)
    .map_err(to_observe_err)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPolarMotion>()?;
    m.add_class::<PyRefraction>()?;
    m.add_class::<PyObserveOptions>()?;
    m.add_class::<PyTarget>()?;
    m.add_class::<PyEquatorial>()?;
    m.add_class::<PyHorizontal>()?;
    m.add_class::<PyEcliptic>()?;
    m.add_class::<PyObservation>()?;
    m.add_function(wrap_pyfunction!(observe_body, m)?)?;
    m.add_function(wrap_pyfunction!(observe_body_at_time_scales, m)?)?;
    m.add_function(wrap_pyfunction!(observe_spk_body, m)?)?;
    Ok(())
}
