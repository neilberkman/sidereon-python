//! GNSS geometry over an ephemeris source: visibility, visibility series, and passes.
//!
//! This module is a thin INTERFACE over `sidereon_core::geometry`. It decodes
//! the source, receiver ECEF, epoch/window scalars, and the API-level
//! elevation mask and constellation filter, then calls the crate's
//! [`visible`](sidereon_core::geometry::visible) /
//! [`visibility_series`](sidereon_core::geometry::visibility_series) /
//! [`passes`](sidereon_core::geometry::passes) functions. Every number it
//! returns is produced by the core; no visibility, masking, or pass-segmentation
//! logic lives here.

use std::collections::BTreeSet;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3::Bound;

use numpy::{PyArray1, PyReadonlyArray1};

use sidereon_core::constants::{C_M_S, OMEGA_E_DOT_RAD_S};
use sidereon_core::geometry::{
    azimuth_elevation_rtklib as core_azimuth_elevation_rtklib,
    sagnac_range_first_order_m_with_rate, sagnac_rotate_ecef_m_with_rate,
    try_azimuth_elevation_rtklib as core_try_azimuth_elevation_rtklib, visible as core_visible,
    DopError, VisibilityOptions, DEFAULT_MAX_SERIES_SAMPLES,
};
use sidereon_core::GnssSystem;

use crate::any_source::{satellites_of, with_observables};
use crate::marshal::{fixed_array, FinitePolicy};
use crate::{binding_error, np_array, to_solve_err};

/// One satellite visible from the receiver at an epoch.
#[pyclass(module = "sidereon._sidereon", name = "GnssVisibleSatellite")]
#[derive(Clone)]
pub struct PyVisibleSatellite {
    satellite: String,
    elevation_deg: f64,
    azimuth_deg: f64,
}

#[pymethods]
impl PyVisibleSatellite {
    /// Canonical satellite identifier (e.g. `"G05"`).
    #[getter]
    fn satellite(&self) -> &str {
        &self.satellite
    }

    /// Topocentric elevation, degrees.
    #[getter]
    fn elevation_deg(&self) -> f64 {
        self.elevation_deg
    }

    /// Topocentric azimuth in `[0, 360)`, degrees.
    #[getter]
    fn azimuth_deg(&self) -> f64 {
        self.azimuth_deg
    }

    fn __repr__(&self) -> String {
        format!(
            "VisibleSatellite(satellite={:?}, elevation_deg={:.3}, azimuth_deg={:.3})",
            self.satellite, self.elevation_deg, self.azimuth_deg
        )
    }
}

/// Visible-satellite count for one sampled epoch.
#[pyclass(module = "sidereon._sidereon", name = "VisibilitySeriesPoint")]
#[derive(Clone)]
pub struct PyVisibilitySeriesPoint {
    step_index: usize,
    n_visible: usize,
}

#[pymethods]
impl PyVisibilitySeriesPoint {
    /// Zero-based sample index from the series start.
    #[getter]
    fn step_index(&self) -> usize {
        self.step_index
    }

    /// Number of satellites visible at this sample.
    #[getter]
    fn n_visible(&self) -> usize {
        self.n_visible
    }

    fn __repr__(&self) -> String {
        format!(
            "VisibilitySeriesPoint(step_index={}, n_visible={})",
            self.step_index, self.n_visible
        )
    }
}

/// One sampled rise/set/peak visibility pass.
#[pyclass(module = "sidereon._sidereon", name = "VisibilityPass")]
#[derive(Clone)]
pub struct PyVisibilityPass {
    satellite: String,
    rise_step_index: usize,
    set_step_index: usize,
    peak_elevation_deg: f64,
    peak_step_index: usize,
}

#[pymethods]
impl PyVisibilityPass {
    /// Canonical satellite identifier.
    #[getter]
    fn satellite(&self) -> &str {
        &self.satellite
    }

    /// Zero-based sample index of the first above-mask sample.
    #[getter]
    fn rise_step_index(&self) -> usize {
        self.rise_step_index
    }

    /// Zero-based sample index of the last above-mask sample.
    #[getter]
    fn set_step_index(&self) -> usize {
        self.set_step_index
    }

    /// Maximum sampled elevation in the pass, degrees.
    #[getter]
    fn peak_elevation_deg(&self) -> f64 {
        self.peak_elevation_deg
    }

    /// Zero-based sample index of the maximum sampled elevation.
    #[getter]
    fn peak_step_index(&self) -> usize {
        self.peak_step_index
    }

    fn __repr__(&self) -> String {
        format!(
            "VisibilityPass(satellite={:?}, rise_step_index={}, set_step_index={}, \
             peak_elevation_deg={:.3}, peak_step_index={})",
            self.satellite,
            self.rise_step_index,
            self.set_step_index,
            self.peak_elevation_deg,
            self.peak_step_index
        )
    }
}

fn system_filter(systems: Option<Vec<String>>) -> PyResult<Option<BTreeSet<GnssSystem>>> {
    let Some(systems) = systems else {
        return Ok(None);
    };
    if systems.is_empty() {
        return Err(PyValueError::new_err("systems must not be empty"));
    }
    let mut set = BTreeSet::new();
    for system in &systems {
        let mut chars = system.chars();
        let parsed = chars
            .next()
            .filter(|_| chars.next().is_none())
            .and_then(GnssSystem::from_letter);
        match parsed {
            Some(system) => {
                set.insert(system);
            }
            None => {
                return Err(PyValueError::new_err(format!(
                    "invalid GNSS system letter {system:?}; expected one of G, R, E, C, J, I, S"
                )));
            }
        }
    }
    Ok(Some(set))
}

fn visibility_options(
    elevation_mask_deg: f64,
    systems: Option<Vec<String>>,
) -> PyResult<VisibilityOptions> {
    let mut options = VisibilityOptions::default();
    options.elevation_mask_deg = elevation_mask_deg;
    options.systems = system_filter(systems)?;
    Ok(options)
}

/// Satellites visible from a static receiver at one epoch.
///
/// `receiver_ecef_m` is a 3-vector in ITRF meters; `t_rx_j2000_s` is the receive
/// time in seconds since J2000. Rows are sorted by descending elevation.
/// `source` is any ephemeris source. `systems` and `satellites` are `None` for all; an
/// empty list raises `ValueError`. An `EphemerisFunctionSource` lists no satellites, so
/// `satellites` is required for it.
#[pyfunction]
#[pyo3(signature = (source, receiver_ecef_m, t_rx_j2000_s, elevation_mask_deg, systems=None, *, satellites=None))]
fn visible(
    source: &Bound<'_, PyAny>,
    receiver_ecef_m: PyReadonlyArray1<'_, f64>,
    t_rx_j2000_s: f64,
    elevation_mask_deg: f64,
    systems: Option<Vec<String>>,
    satellites: Option<Vec<String>>,
) -> PyResult<Vec<PyVisibleSatellite>> {
    let receiver_ecef_m = fixed_array::<3>(
        "receiver_ecef_m",
        &receiver_ecef_m,
        FinitePolicy::RequireFinite,
    )?;
    let options = visibility_options(elevation_mask_deg, systems)?;
    let satellites = satellites_of(source, satellites)?;
    let rows = with_observables(source, false, |source| {
        core_visible(
            source.source,
            &satellites,
            receiver_ecef_m,
            t_rx_j2000_s,
            &options,
        )
    })?
    .map_err(to_solve_err)?;
    Ok(rows
        .into_iter()
        .map(|row| PyVisibleSatellite {
            satellite: row.satellite.to_string(),
            elevation_deg: row.elevation_deg,
            azimuth_deg: row.azimuth_deg,
        })
        .collect())
}

/// Count visible satellites over an inclusive sampled time window.
///
/// `source` is any ephemeris source. `systems` and `satellites` are `None` for all; an
/// empty list raises `ValueError`. An `EphemerisFunctionSource` lists no satellites, so
/// `satellites` is required for it. More than `max_samples` samples in the window raise
/// `SolveError`.
#[pyfunction]
#[pyo3(signature = (
    source,
    receiver_ecef_m,
    start_j2000_s,
    end_j2000_s,
    step_seconds,
    elevation_mask_deg,
    systems=None,
    *,
    satellites=None,
    max_samples=DEFAULT_MAX_SERIES_SAMPLES,
), text_signature = "(source, receiver_ecef_m, start_j2000_s, end_j2000_s, step_seconds, elevation_mask_deg, systems=None, *, satellites=None, max_samples=...)")]
#[allow(clippy::too_many_arguments)]
fn visibility_series(
    source: &Bound<'_, PyAny>,
    receiver_ecef_m: PyReadonlyArray1<'_, f64>,
    start_j2000_s: f64,
    end_j2000_s: f64,
    step_seconds: u64,
    elevation_mask_deg: f64,
    systems: Option<Vec<String>>,
    satellites: Option<Vec<String>>,
    max_samples: u64,
) -> PyResult<Vec<PyVisibilitySeriesPoint>> {
    let receiver_ecef_m = fixed_array::<3>(
        "receiver_ecef_m",
        &receiver_ecef_m,
        FinitePolicy::RequireFinite,
    )?;
    let options = visibility_options(elevation_mask_deg, systems)?;
    let satellites = satellites_of(source, satellites)?;
    let points = with_observables(source, true, |source| {
        sidereon_core::geometry::visibility_series_with_limit(
            source.source,
            &satellites,
            receiver_ecef_m,
            (start_j2000_s, end_j2000_s),
            step_seconds,
            &options,
            max_samples,
        )
    })?
    .map_err(to_solve_err)?;
    Ok(points
        .into_iter()
        .map(|point| PyVisibilitySeriesPoint {
            step_index: point.step_index,
            n_visible: point.n_visible,
        })
        .collect())
}

/// Build sampled rise/set/peak passes over an inclusive time window.
///
/// `source` is any ephemeris source. `systems` and `satellites` are `None` for all; an
/// empty list raises `ValueError`. An `EphemerisFunctionSource` lists no satellites, so
/// `satellites` is required for it. More than `max_samples` samples in the window raise
/// `SolveError`.
#[pyfunction]
#[pyo3(signature = (
    source,
    receiver_ecef_m,
    start_j2000_s,
    end_j2000_s,
    step_seconds,
    elevation_mask_deg,
    systems=None,
    *,
    satellites=None,
    max_samples=DEFAULT_MAX_SERIES_SAMPLES,
), text_signature = "(source, receiver_ecef_m, start_j2000_s, end_j2000_s, step_seconds, elevation_mask_deg, systems=None, *, satellites=None, max_samples=...)")]
#[allow(clippy::too_many_arguments)]
fn passes(
    source: &Bound<'_, PyAny>,
    receiver_ecef_m: PyReadonlyArray1<'_, f64>,
    start_j2000_s: f64,
    end_j2000_s: f64,
    step_seconds: u64,
    elevation_mask_deg: f64,
    systems: Option<Vec<String>>,
    satellites: Option<Vec<String>>,
    max_samples: u64,
) -> PyResult<Vec<PyVisibilityPass>> {
    let receiver_ecef_m = fixed_array::<3>(
        "receiver_ecef_m",
        &receiver_ecef_m,
        FinitePolicy::RequireFinite,
    )?;
    let options = visibility_options(elevation_mask_deg, systems)?;
    let satellites = satellites_of(source, satellites)?;
    let found = with_observables(source, true, |source| {
        sidereon_core::geometry::passes_with_limit(
            source.source,
            &satellites,
            receiver_ecef_m,
            (start_j2000_s, end_j2000_s),
            step_seconds,
            &options,
            max_samples,
        )
    })?
    .map_err(to_solve_err)?;
    Ok(found
        .into_iter()
        .map(|pass| PyVisibilityPass {
            satellite: pass.satellite.to_string(),
            rise_step_index: pass.rise_step_index,
            set_step_index: pass.set_step_index,
            peak_elevation_deg: pass.peak_elevation_deg,
            peak_step_index: pass.peak_step_index,
        })
        .collect())
}

/// The position of a satellite at the emission of a signal, in the earth-fixed frame of
/// its reception.
///
/// `position_ecef_m` is a 3-vector in the earth-fixed frame of the emission, in metres. The
/// frame turns by `earth_rotation_rate_rad_s` during `signal_flight_time_s`.
#[pyfunction]
#[pyo3(name = "sagnac_rotate_ecef_m", signature = (position_ecef_m, signal_flight_time_s, *, earth_rotation_rate_rad_s=OMEGA_E_DOT_RAD_S), text_signature = "(position_ecef_m, signal_flight_time_s, *, earth_rotation_rate_rad_s=7.2921151467e-05)")]
fn sagnac_rotate_ecef_m_py<'py>(
    py: Python<'py>,
    position_ecef_m: [f64; 3],
    signal_flight_time_s: f64,
    earth_rotation_rate_rad_s: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    finite("position_ecef_m", &position_ecef_m)?;
    finite("signal_flight_time_s", &[signal_flight_time_s])?;
    finite("earth_rotation_rate_rad_s", &[earth_rotation_rate_rad_s])?;
    let rotated = sagnac_rotate_ecef_m_with_rate(
        position_ecef_m,
        signal_flight_time_s,
        earth_rotation_rate_rad_s,
    );
    Ok(np_array(py, &rotated))
}

/// The distance from a satellite to a receiver, with the rotation of the earth during the
/// flight of the signal to first order, in metres.
///
/// Both positions are 3-vectors in metres, the satellite in the earth-fixed frame of the
/// emission and the receiver in that of the reception. This is `geodist` of RTKLIB, which
/// the solves use; `sagnac_rotate_ecef_m` rotates the position itself.
#[pyfunction]
#[pyo3(signature = (satellite_ecef_m, receiver_ecef_m, *, earth_rotation_rate_rad_s=OMEGA_E_DOT_RAD_S, speed_of_light_m_s=C_M_S), text_signature = "(satellite_ecef_m, receiver_ecef_m, *, earth_rotation_rate_rad_s=7.2921151467e-05, speed_of_light_m_s=299792458.0)")]
fn sagnac_range_m(
    satellite_ecef_m: [f64; 3],
    receiver_ecef_m: [f64; 3],
    earth_rotation_rate_rad_s: f64,
    speed_of_light_m_s: f64,
) -> PyResult<f64> {
    finite("satellite_ecef_m", &satellite_ecef_m)?;
    finite("receiver_ecef_m", &receiver_ecef_m)?;
    finite("earth_rotation_rate_rad_s", &[earth_rotation_rate_rad_s])?;
    if !(speed_of_light_m_s.is_finite() && speed_of_light_m_s > 0.0) {
        return Err(PyValueError::new_err(
            "speed_of_light_m_s must be finite and positive",
        ));
    }
    Ok(sagnac_range_first_order_m_with_rate(
        satellite_ecef_m,
        receiver_ecef_m,
        earth_rotation_rate_rad_s,
        speed_of_light_m_s,
    ))
}

fn finite(name: &str, values: &[f64]) -> PyResult<()> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!("{name} must be finite")))
    }
}

/// RTKLIB azimuth and elevation in radians from ECEF receiver and satellite positions in metres.
/// Undefined angles are returned as NaNs.
#[pyfunction]
fn azimuth_elevation_rtklib(receiver: [f64; 3], satellite: [f64; 3]) -> (f64, f64) {
    let [azimuth_rad, elevation_rad] = core_azimuth_elevation_rtklib(receiver, satellite);
    (azimuth_rad, elevation_rad)
}

/// RTKLIB azimuth and elevation in radians from ECEF positions in metres.
/// Raises SolveError for coincident positions, non-finite coordinates, or undefined angles.
#[pyfunction]
fn try_azimuth_elevation_rtklib(receiver: [f64; 3], satellite: [f64; 3]) -> PyResult<(f64, f64)> {
    let [azimuth_rad, elevation_rad] = core_try_azimuth_elevation_rtklib(receiver, satellite)
        .map_err(|error| {
            let exception = to_solve_err(error);
            match error {
                DopError::InvalidInput { field, reason } => {
                    binding_error(exception, "invalid_input", |detail| {
                        detail.set_item("field", field)?;
                        detail.set_item("reason", reason)
                    })
                }
                DopError::TooFewSatellites => {
                    binding_error(exception, "too_few_satellites", |_| Ok(()))
                }
                DopError::Singular => binding_error(exception, "singular", |_| Ok(())),
            }
        })?;
    Ok((azimuth_rad, elevation_rad))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVisibleSatellite>()?;
    m.add_class::<PyVisibilitySeriesPoint>()?;
    m.add_class::<PyVisibilityPass>()?;
    m.add_function(wrap_pyfunction!(visible, m)?)?;
    m.add_function(wrap_pyfunction!(visibility_series, m)?)?;
    m.add_function(wrap_pyfunction!(passes, m)?)?;
    m.add_function(wrap_pyfunction!(sagnac_range_m, m)?)?;
    m.add_function(wrap_pyfunction!(sagnac_rotate_ecef_m_py, m)?)?;
    m.add_function(wrap_pyfunction!(azimuth_elevation_rtklib, m)?)?;
    m.add_function(wrap_pyfunction!(try_azimuth_elevation_rtklib, m)?)?;
    Ok(())
}
