//! Ground-observer Sun/Moon geometry binding.
//!
//! Thin INTERFACE over `sidereon_core::astro::bodies` ground-site helpers
//! ([`sun_az_el`](sidereon_core::astro::bodies::sun_az_el),
//! [`moon_az_el`](sidereon_core::astro::bodies::moon_az_el),
//! [`moon_illumination`](sidereon_core::astro::bodies::moon_illumination)) and the
//! rise/set finders
//! ([`moon_elevation_deg`](sidereon_core::astro::bodies::moon_elevation_deg),
//! [`find_moon_elevation_crossings`](sidereon_core::astro::bodies::find_moon_elevation_crossings),
//! [`find_moon_transits`](sidereon_core::astro::bodies::find_moon_transits)). The
//! binding marshals the station (geodetic degrees/km) and unix-microsecond UTC
//! instants; every angle is produced by the analytic core ephemeris.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon::passes::UtcInstant;
use sidereon_core::astro::bodies::{
    self as core, moon_az_el_with_validity as core_moon_az_el,
    moon_illumination_with_validity as core_moon_illumination,
    sun_az_el_with_validity as core_sun_az_el, BodyObservationError,
};
use sidereon_core::astro::events::EventFinderError;
use sidereon_core::astro::frames::transforms::{FrameTransformError, GeodeticStationKm};
use sidereon_core::astro::time::Validated;

use crate::{degrade_reason_label, PyValidityMode};

/// Every [`BodyObservationError`] refuses an input of the caller: `ValueError`, and
/// `Ut1OutsideCoverageError` for an instant outside the UT1 table.
fn body_observation_error(err: BodyObservationError) -> PyErr {
    match err {
        BodyObservationError::FrameTransform(FrameTransformError::Ut1OutsideCoverage {
            reason,
        }) => crate::ut1_outside_coverage_err("Sun and Moon observation", reason),
        BodyObservationError::Ephemeris(error) => crate::bodies::sun_moon_value_error(error),
        BodyObservationError::FrameTransform(_) | BodyObservationError::Angle(_) => {
            PyValueError::new_err(err.to_string())
        }
    }
}

/// Map an event-finder failure to a Python exception. The caller controls the
/// station, the time window, and the scan step/tolerance, so an invalid input
/// maps to `ValueError`. A search that reads UT1 outside the UT1 table raises
/// `Ut1OutsideCoverageError`, itself a `ValueError`.
fn event_finder_error(err: EventFinderError) -> PyErr {
    match err {
        EventFinderError::InvalidInput { .. } => PyValueError::new_err(err.to_string()),
        EventFinderError::Ut1OutsideCoverage(reason) => {
            crate::ut1_outside_coverage_err("event search", reason)
        }
    }
}

fn station(latitude_deg: f64, longitude_deg: f64, altitude_km: f64) -> GeodeticStationKm {
    GeodeticStationKm {
        latitude_deg,
        longitude_deg,
        altitude_km,
    }
}

/// Topocentric look angle of a body from a ground site.
#[pyclass(module = "sidereon._sidereon", name = "BodyAzEl")]
#[derive(Clone)]
pub struct PyBodyAzEl {
    azimuth_deg: f64,
    elevation_deg: f64,
    range_km: f64,
    ut1_degraded: Option<&'static str>,
}

#[pymethods]
impl PyBodyAzEl {
    /// Azimuth, degrees clockwise from north on `[0, 360)`.
    #[getter]
    fn azimuth_deg(&self) -> f64 {
        self.azimuth_deg
    }

    /// Elevation above the local horizon, degrees on `[-90, 90]`.
    #[getter]
    fn elevation_deg(&self) -> f64 {
        self.elevation_deg
    }

    /// Slant range from the site to the body, kilometres.
    #[getter]
    fn range_km(&self) -> f64 {
        self.range_km
    }

    /// `"before_coverage"` or `"after_coverage"` if the epoch lies outside the UT1 table and
    /// `validity` let it through, otherwise `None`.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.ut1_degraded
    }

    fn __repr__(&self) -> String {
        format!(
            "BodyAzEl(azimuth_deg={:.3}, elevation_deg={:.3}, range_km={:.3})",
            self.azimuth_deg, self.elevation_deg, self.range_km
        )
    }
}

/// The Moon's illuminated state as seen from a ground site.
#[pyclass(module = "sidereon._sidereon", name = "MoonIllumination")]
#[derive(Clone)]
pub struct PyMoonIllumination {
    illuminated_fraction: f64,
    phase_angle_deg: f64,
    ut1_degraded: Option<&'static str>,
}

#[pymethods]
impl PyMoonIllumination {
    /// Sunlit fraction of the lunar disk on `[0, 1]` (0 = new, 1 = full).
    #[getter]
    fn illuminated_fraction(&self) -> f64 {
        self.illuminated_fraction
    }

    /// Sun-Moon-observer phase angle, degrees on `[0, 180]` (0 = full).
    #[getter]
    fn phase_angle_deg(&self) -> f64 {
        self.phase_angle_deg
    }

    /// `"before_coverage"` or `"after_coverage"` if the epoch lies outside the UT1 table and
    /// `validity` let it through, otherwise `None`.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.ut1_degraded
    }

    fn __repr__(&self) -> String {
        format!(
            "MoonIllumination(illuminated_fraction={:.4}, phase_angle_deg={:.3})",
            self.illuminated_fraction, self.phase_angle_deg
        )
    }
}

/// One Sun elevation threshold crossing (sunrise / sunset).
#[pyclass(module = "sidereon._sidereon", name = "SunElevationCrossing")]
#[derive(Clone)]
pub struct PySunElevationCrossing {
    time_unix_us: i64,
    kind: &'static str,
    elevation_deg: f64,
}

#[pymethods]
impl PySunElevationCrossing {
    /// Refined crossing instant as a unix-microsecond UTC stamp.
    #[getter]
    fn time_unix_us(&self) -> i64 {
        self.time_unix_us
    }

    /// `"rising"` (sunrise) or `"setting"` (sunset).
    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }

    /// Topocentric Sun elevation at the refined instant, degrees.
    #[getter]
    fn elevation_deg(&self) -> f64 {
        self.elevation_deg
    }

    fn __repr__(&self) -> String {
        format!(
            "SunElevationCrossing(time_unix_us={}, kind={:?}, elevation_deg={:.3})",
            self.time_unix_us, self.kind, self.elevation_deg
        )
    }
}

/// One Moon elevation threshold crossing (moonrise / moonset).
#[pyclass(module = "sidereon._sidereon", name = "MoonElevationCrossing")]
#[derive(Clone)]
pub struct PyMoonElevationCrossing {
    time_unix_us: i64,
    kind: &'static str,
    elevation_deg: f64,
}

#[pymethods]
impl PyMoonElevationCrossing {
    /// Refined crossing instant as a unix-microsecond UTC stamp.
    #[getter]
    fn time_unix_us(&self) -> i64 {
        self.time_unix_us
    }

    /// `"rising"` (moonrise) or `"setting"` (moonset).
    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }

    /// Topocentric Moon elevation at the refined instant, degrees.
    #[getter]
    fn elevation_deg(&self) -> f64 {
        self.elevation_deg
    }

    fn __repr__(&self) -> String {
        format!(
            "MoonElevationCrossing(time_unix_us={}, kind={:?}, elevation_deg={:.3})",
            self.time_unix_us, self.kind, self.elevation_deg
        )
    }
}

/// One Moon meridian transit (culmination).
#[pyclass(module = "sidereon._sidereon", name = "MoonTransit")]
#[derive(Clone)]
pub struct PyMoonTransit {
    time_unix_us: i64,
    kind: &'static str,
    elevation_deg: f64,
}

#[pymethods]
impl PyMoonTransit {
    /// Refined culmination instant as a unix-microsecond UTC stamp.
    #[getter]
    fn time_unix_us(&self) -> i64 {
        self.time_unix_us
    }

    /// `"upper"` (due south, highest) or `"lower"` (due north, lowest).
    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }

    /// Topocentric Moon elevation at the refined instant, degrees.
    #[getter]
    fn elevation_deg(&self) -> f64 {
        self.elevation_deg
    }

    fn __repr__(&self) -> String {
        format!(
            "MoonTransit(time_unix_us={}, kind={:?}, elevation_deg={:.3})",
            self.time_unix_us, self.kind, self.elevation_deg
        )
    }
}

/// Topocentric azimuth/elevation/range of the Sun from a ground site at a
/// unix-microsecond UTC instant. The station is geodetic latitude/longitude in
/// degrees and altitude in kilometres. `validity` is the rule for an instant outside the
/// UT1 table.
#[pyfunction]
#[pyo3(signature = (latitude_deg, longitude_deg, altitude_km, epoch_unix_us, *, validity=PyValidityMode::default()))]
fn sun_az_el(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    epoch_unix_us: i64,
    validity: PyValidityMode,
) -> PyResult<PyBodyAzEl> {
    let station = station(latitude_deg, longitude_deg, altitude_km);
    let time = UtcInstant::from_unix_microseconds(epoch_unix_us);
    let look = core_sun_az_el(&station, time, validity.into()).map_err(body_observation_error)?;
    Ok(PyBodyAzEl {
        azimuth_deg: look.value.azimuth_deg,
        elevation_deg: look.value.elevation_deg,
        range_km: look.value.range_km,
        ut1_degraded: look.degraded.map(degrade_reason_label),
    })
}

/// Topocentric azimuth/elevation/range of the Moon from a ground site at a
/// unix-microsecond UTC instant (parallax-corrected for the nearby Moon). `validity` is
/// the rule for an instant outside the UT1 table.
#[pyfunction]
#[pyo3(signature = (latitude_deg, longitude_deg, altitude_km, epoch_unix_us, *, validity=PyValidityMode::default()))]
fn moon_az_el(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    epoch_unix_us: i64,
    validity: PyValidityMode,
) -> PyResult<PyBodyAzEl> {
    let station = station(latitude_deg, longitude_deg, altitude_km);
    let time = UtcInstant::from_unix_microseconds(epoch_unix_us);
    let look = core_moon_az_el(&station, time, validity.into()).map_err(body_observation_error)?;
    Ok(PyBodyAzEl {
        azimuth_deg: look.value.azimuth_deg,
        elevation_deg: look.value.elevation_deg,
        range_km: look.value.range_km,
        ut1_degraded: look.degraded.map(degrade_reason_label),
    })
}

/// Illuminated fraction and phase angle of the Moon as seen from a ground site at
/// a unix-microsecond UTC instant. `validity` is the rule for an instant outside the UT1
/// table.
#[pyfunction]
#[pyo3(signature = (latitude_deg, longitude_deg, altitude_km, epoch_unix_us, *, validity=PyValidityMode::default()))]
fn moon_illumination(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    epoch_unix_us: i64,
    validity: PyValidityMode,
) -> PyResult<PyMoonIllumination> {
    let station = station(latitude_deg, longitude_deg, altitude_km);
    let time = UtcInstant::from_unix_microseconds(epoch_unix_us);
    let illum =
        core_moon_illumination(&station, time, validity.into()).map_err(body_observation_error)?;
    Ok(PyMoonIllumination {
        illuminated_fraction: illum.value.illuminated_fraction,
        phase_angle_deg: illum.value.phase_angle_deg,
        ut1_degraded: illum.degraded.map(degrade_reason_label),
    })
}

/// Topocentric geometric elevation of the Sun (centre of the disc) at a ground site and a
/// unix-microsecond UTC instant, degrees. An instant outside the UT1 table raises
/// `Ut1OutsideCoverageError`; `sun_elevation_deg_with_validity` takes another rule.
#[pyfunction]
fn sun_elevation_deg(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    epoch_unix_us: i64,
) -> PyResult<f64> {
    sun_elevation_deg_with_validity(
        latitude_deg,
        longitude_deg,
        altitude_km,
        epoch_unix_us,
        PyValidityMode::STRICT,
    )
    .map(|(elevation, _)| elevation)
}

/// As `sun_elevation_deg`, with `validity` as the rule for an instant outside the UT1
/// table. Returns the elevation and the reason, `None` inside the table.
#[pyfunction]
#[pyo3(signature = (latitude_deg, longitude_deg, altitude_km, epoch_unix_us, *, validity=PyValidityMode::default()))]
fn sun_elevation_deg_with_validity(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    epoch_unix_us: i64,
    validity: PyValidityMode,
) -> PyResult<(f64, Option<&'static str>)> {
    core::sun_elevation_deg_with_validity(
        &station(latitude_deg, longitude_deg, altitude_km),
        UtcInstant::from_unix_microseconds(epoch_unix_us),
        validity.into(),
    )
    .map(labelled)
    .map_err(body_observation_error)
}

/// Topocentric geometric elevation of the Moon (centre of the disc) at a ground site and a
/// unix-microsecond UTC instant, degrees. An instant outside the UT1 table raises
/// `Ut1OutsideCoverageError`; `moon_elevation_deg_with_validity` takes another rule.
#[pyfunction]
fn moon_elevation_deg(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    epoch_unix_us: i64,
) -> PyResult<f64> {
    moon_elevation_deg_with_validity(
        latitude_deg,
        longitude_deg,
        altitude_km,
        epoch_unix_us,
        PyValidityMode::STRICT,
    )
    .map(|(elevation, _)| elevation)
}

/// As `moon_elevation_deg`, with `validity` as the rule for an instant outside the UT1
/// table. Returns the elevation and the reason, `None` inside the table.
#[pyfunction]
#[pyo3(signature = (latitude_deg, longitude_deg, altitude_km, epoch_unix_us, *, validity=PyValidityMode::default()))]
fn moon_elevation_deg_with_validity(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    epoch_unix_us: i64,
    validity: PyValidityMode,
) -> PyResult<(f64, Option<&'static str>)> {
    core::moon_elevation_deg_with_validity(
        &station(latitude_deg, longitude_deg, altitude_km),
        UtcInstant::from_unix_microseconds(epoch_unix_us),
        validity.into(),
    )
    .map(labelled)
    .map_err(body_observation_error)
}

fn labelled<T>(result: Validated<T>) -> (T, Option<&'static str>) {
    (result.value, result.degraded.map(degrade_reason_label))
}

/// Find Sun elevation threshold crossings (sunrise / sunset) over a UTC
/// window.
///
/// `start_unix_us` / `end_unix_us` bound the window; `elevation_threshold_deg`
/// defaults to the standard `-0.833` upper-limb-on-horizon convention.
/// `step_seconds` is the scan step and `time_tolerance_seconds` the refinement
/// tolerance. A window that reaches past the UT1 table raises
/// `Ut1OutsideCoverageError`; `find_sun_elevation_crossings_with_validity` takes
/// another rule.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    latitude_deg,
    longitude_deg,
    altitude_km,
    start_unix_us,
    end_unix_us,
    elevation_threshold_deg=sidereon_core::astro::bodies::SunElevationOptions::default().elevation_threshold_deg,
    step_seconds=sidereon_core::astro::bodies::SunElevationOptions::default().step_seconds,
    time_tolerance_seconds=sidereon_core::astro::bodies::SunElevationOptions::default().time_tolerance_seconds,
), text_signature = "(latitude_deg, longitude_deg, altitude_km, start_unix_us, end_unix_us, elevation_threshold_deg=-0.833, step_seconds=300.0, time_tolerance_seconds=1.0)")]
fn find_sun_elevation_crossings(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    start_unix_us: i64,
    end_unix_us: i64,
    elevation_threshold_deg: f64,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> PyResult<Vec<PySunElevationCrossing>> {
    find_sun_elevation_crossings_with_validity(
        latitude_deg,
        longitude_deg,
        altitude_km,
        start_unix_us,
        end_unix_us,
        elevation_threshold_deg,
        step_seconds,
        time_tolerance_seconds,
        PyValidityMode::STRICT,
    )
    .map(|(crossings, _)| crossings)
}

/// As `find_sun_elevation_crossings`, with `validity` as the rule for instants outside
/// the UT1 table. Returns the crossings and the reason for the first such instant that the
/// search evaluated, or `None`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    latitude_deg,
    longitude_deg,
    altitude_km,
    start_unix_us,
    end_unix_us,
    elevation_threshold_deg=sidereon_core::astro::bodies::SunElevationOptions::default().elevation_threshold_deg,
    step_seconds=sidereon_core::astro::bodies::SunElevationOptions::default().step_seconds,
    time_tolerance_seconds=sidereon_core::astro::bodies::SunElevationOptions::default().time_tolerance_seconds,
    *,
    validity=PyValidityMode::default(),
), text_signature = "(latitude_deg, longitude_deg, altitude_km, start_unix_us, end_unix_us, elevation_threshold_deg=-0.833, step_seconds=300.0, time_tolerance_seconds=1.0, *, validity=...)")]
fn find_sun_elevation_crossings_with_validity(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    start_unix_us: i64,
    end_unix_us: i64,
    elevation_threshold_deg: f64,
    step_seconds: f64,
    time_tolerance_seconds: f64,
    validity: PyValidityMode,
) -> PyResult<(Vec<PySunElevationCrossing>, Option<&'static str>)> {
    let mut options = core::SunElevationOptions::default();
    options.elevation_threshold_deg = elevation_threshold_deg;
    options.step_seconds = step_seconds;
    options.time_tolerance_seconds = time_tolerance_seconds;
    let (crossings, degraded) = core::find_sun_elevation_crossings_with_validity(
        &station(latitude_deg, longitude_deg, altitude_km),
        UtcInstant::from_unix_microseconds(start_unix_us),
        UtcInstant::from_unix_microseconds(end_unix_us),
        options,
        validity.into(),
    )
    .map(labelled)
    .map_err(event_finder_error)?;
    let crossings = crossings
        .into_iter()
        .map(|crossing| PySunElevationCrossing {
            time_unix_us: crossing.time.unix_microseconds(),
            kind: match crossing.kind {
                core::SunElevationCrossingKind::Rising => "rising",
                core::SunElevationCrossingKind::Setting => "setting",
            },
            elevation_deg: crossing.elevation_deg,
        })
        .collect();
    Ok((crossings, degraded))
}

/// Find Moon elevation threshold crossings (moonrise / moonset) over a UTC
/// window.
///
/// `start_unix_us` / `end_unix_us` bound the window; `elevation_threshold_deg`
/// defaults to the standard `-0.833` upper-limb-on-horizon convention.
/// `step_seconds` is the scan step and `time_tolerance_seconds` the refinement
/// tolerance. A window that reaches past the UT1 table raises
/// `Ut1OutsideCoverageError`; `find_moon_elevation_crossings_with_validity` takes
/// another rule.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    latitude_deg,
    longitude_deg,
    altitude_km,
    start_unix_us,
    end_unix_us,
    elevation_threshold_deg=sidereon_core::astro::bodies::MoonElevationOptions::default().elevation_threshold_deg,
    step_seconds=sidereon_core::astro::bodies::MoonElevationOptions::default().step_seconds,
    time_tolerance_seconds=sidereon_core::astro::bodies::MoonElevationOptions::default().time_tolerance_seconds,
), text_signature = "(latitude_deg, longitude_deg, altitude_km, start_unix_us, end_unix_us, elevation_threshold_deg=-0.833, step_seconds=300.0, time_tolerance_seconds=1.0)")]
fn find_moon_elevation_crossings(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    start_unix_us: i64,
    end_unix_us: i64,
    elevation_threshold_deg: f64,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> PyResult<Vec<PyMoonElevationCrossing>> {
    find_moon_elevation_crossings_with_validity(
        latitude_deg,
        longitude_deg,
        altitude_km,
        start_unix_us,
        end_unix_us,
        elevation_threshold_deg,
        step_seconds,
        time_tolerance_seconds,
        PyValidityMode::STRICT,
    )
    .map(|(crossings, _)| crossings)
}

/// As `find_moon_elevation_crossings`, with `validity` as the rule for instants outside
/// the UT1 table. Returns the crossings and the reason for the first such instant that the
/// search evaluated, or `None`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    latitude_deg,
    longitude_deg,
    altitude_km,
    start_unix_us,
    end_unix_us,
    elevation_threshold_deg=sidereon_core::astro::bodies::MoonElevationOptions::default().elevation_threshold_deg,
    step_seconds=sidereon_core::astro::bodies::MoonElevationOptions::default().step_seconds,
    time_tolerance_seconds=sidereon_core::astro::bodies::MoonElevationOptions::default().time_tolerance_seconds,
    *,
    validity=PyValidityMode::default(),
), text_signature = "(latitude_deg, longitude_deg, altitude_km, start_unix_us, end_unix_us, elevation_threshold_deg=-0.833, step_seconds=300.0, time_tolerance_seconds=1.0, *, validity=...)")]
fn find_moon_elevation_crossings_with_validity(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    start_unix_us: i64,
    end_unix_us: i64,
    elevation_threshold_deg: f64,
    step_seconds: f64,
    time_tolerance_seconds: f64,
    validity: PyValidityMode,
) -> PyResult<(Vec<PyMoonElevationCrossing>, Option<&'static str>)> {
    let mut options = core::MoonElevationOptions::default();
    options.elevation_threshold_deg = elevation_threshold_deg;
    options.step_seconds = step_seconds;
    options.time_tolerance_seconds = time_tolerance_seconds;
    let (crossings, degraded) = core::find_moon_elevation_crossings_with_validity(
        &station(latitude_deg, longitude_deg, altitude_km),
        UtcInstant::from_unix_microseconds(start_unix_us),
        UtcInstant::from_unix_microseconds(end_unix_us),
        options,
        validity.into(),
    )
    .map(labelled)
    .map_err(event_finder_error)?;
    let crossings = crossings
        .into_iter()
        .map(|crossing| PyMoonElevationCrossing {
            time_unix_us: crossing.time.unix_microseconds(),
            kind: match crossing.kind {
                core::MoonElevationCrossingKind::Rising => "rising",
                core::MoonElevationCrossingKind::Setting => "setting",
            },
            elevation_deg: crossing.elevation_deg,
        })
        .collect();
    Ok((crossings, degraded))
}

/// Find Moon meridian transits (upper and lower culminations) over a UTC window.
///
/// `step_seconds` is the scan step and `time_tolerance_seconds` the refinement
/// tolerance. A window that reaches past the UT1 table raises `Ut1OutsideCoverageError`;
/// `find_moon_transits_with_validity` takes another rule.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    latitude_deg,
    longitude_deg,
    altitude_km,
    start_unix_us,
    end_unix_us,
    step_seconds=sidereon_core::astro::bodies::MoonElevationOptions::default().step_seconds,
    time_tolerance_seconds=sidereon_core::astro::bodies::MoonElevationOptions::default().time_tolerance_seconds,
), text_signature = "(latitude_deg, longitude_deg, altitude_km, start_unix_us, end_unix_us, step_seconds=300.0, time_tolerance_seconds=1.0)")]
fn find_moon_transits(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    start_unix_us: i64,
    end_unix_us: i64,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> PyResult<Vec<PyMoonTransit>> {
    find_moon_transits_with_validity(
        latitude_deg,
        longitude_deg,
        altitude_km,
        start_unix_us,
        end_unix_us,
        step_seconds,
        time_tolerance_seconds,
        PyValidityMode::STRICT,
    )
    .map(|(transits, _)| transits)
}

/// As `find_moon_transits`, with `validity` as the rule for instants outside the UT1 table.
/// Returns the transits and the reason for the first such instant that the search
/// evaluated, or `None`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    latitude_deg,
    longitude_deg,
    altitude_km,
    start_unix_us,
    end_unix_us,
    step_seconds=sidereon_core::astro::bodies::MoonElevationOptions::default().step_seconds,
    time_tolerance_seconds=sidereon_core::astro::bodies::MoonElevationOptions::default().time_tolerance_seconds,
    *,
    validity=PyValidityMode::default(),
), text_signature = "(latitude_deg, longitude_deg, altitude_km, start_unix_us, end_unix_us, step_seconds=300.0, time_tolerance_seconds=1.0, *, validity=...)")]
fn find_moon_transits_with_validity(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    start_unix_us: i64,
    end_unix_us: i64,
    step_seconds: f64,
    time_tolerance_seconds: f64,
    validity: PyValidityMode,
) -> PyResult<(Vec<PyMoonTransit>, Option<&'static str>)> {
    let (transits, degraded) = core::find_moon_transits_with_validity(
        &station(latitude_deg, longitude_deg, altitude_km),
        UtcInstant::from_unix_microseconds(start_unix_us),
        UtcInstant::from_unix_microseconds(end_unix_us),
        step_seconds,
        time_tolerance_seconds,
        validity.into(),
    )
    .map(labelled)
    .map_err(event_finder_error)?;
    let transits = transits
        .into_iter()
        .map(|transit| PyMoonTransit {
            time_unix_us: transit.time.unix_microseconds(),
            kind: match transit.kind {
                core::MoonTransitKind::Upper => "upper",
                core::MoonTransitKind::Lower => "lower",
            },
            elevation_deg: transit.elevation_deg,
        })
        .collect();
    Ok((transits, degraded))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBodyAzEl>()?;
    m.add_class::<PyMoonIllumination>()?;
    m.add_class::<PySunElevationCrossing>()?;
    m.add_class::<PyMoonElevationCrossing>()?;
    m.add_class::<PyMoonTransit>()?;
    m.add_function(wrap_pyfunction!(sun_az_el, m)?)?;
    m.add_function(wrap_pyfunction!(moon_az_el, m)?)?;
    m.add_function(wrap_pyfunction!(moon_illumination, m)?)?;
    m.add_function(wrap_pyfunction!(moon_elevation_deg, m)?)?;
    m.add_function(wrap_pyfunction!(find_moon_elevation_crossings, m)?)?;
    m.add_function(wrap_pyfunction!(find_moon_transits, m)?)?;
    m.add_function(wrap_pyfunction!(sun_elevation_deg, m)?)?;
    m.add_function(wrap_pyfunction!(sun_elevation_deg_with_validity, m)?)?;
    m.add_function(wrap_pyfunction!(moon_elevation_deg_with_validity, m)?)?;
    m.add_function(wrap_pyfunction!(find_sun_elevation_crossings, m)?)?;
    m.add_function(wrap_pyfunction!(
        find_sun_elevation_crossings_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        find_moon_elevation_crossings_with_validity,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(find_moon_transits_with_validity, m)?)?;
    Ok(())
}
