#![allow(deprecated)]
//! One-epoch satellite/station coverage grid binding.
//!
//! Thin INTERFACE over `sidereon_core::astro::coverage`. It collects the
//! initialized SGP4 satellites and ground stations, resolves the epoch, and
//! calls
//! [`look_angles_batch_with_validity`](sidereon_core::astro::coverage::look_angles_batch_with_validity)
//! to build the `[satellite][station]` look-angle grid, then delegates the
//! reductions to
//! [`visible_mask`](sidereon_core::astro::coverage::visible_mask),
//! [`access_counts`](sidereon_core::astro::coverage::access_counts), and
//! [`max_elevation`](sidereon_core::astro::coverage::max_elevation). No look
//! angle, visibility, or reduction math lives here.

use pyo3::ffi::c_str;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};
use pyo3::Bound;

use sidereon::passes::UtcInstant;
use sidereon_core::astro::coverage::{
    look_angles_batch_with_validity, station_coverage as core_station_coverage,
    try_max_elevation as core_try_max_elevation, visible_outcomes as core_visible_outcomes,
    LookAngleGrid, StationCoverage,
};
use sidereon_core::astro::passes::LookAngleError;

use crate::gil::PyErrExt;
use crate::propagation::PyGroundStation;
use crate::satellites::satellites_of;
use crate::{degrade_reason_label, PyValidityMode};

/// A `[satellite][station]` look-angle grid for one epoch.
///
/// Each cell is the topocentric look angle of one satellite from one station, or
/// a failure (surfaced as `NaN` in the angle arrays). The visibility reductions
/// are delegated to the core.
#[pyclass(module = "sidereon._sidereon", name = "CoverageGrid")]
pub struct PyCoverageGrid {
    grid: LookAngleGrid,
    n_satellites: usize,
    n_stations: usize,
    ut1_degraded: Option<&'static str>,
}

/// What one station sees of the satellites of a [`CoverageGrid`].
#[pyclass(module = "sidereon._sidereon", name = "StationCoverage", frozen)]
struct PyStationCoverage(StationCoverage);

#[pymethods]
impl PyStationCoverage {
    /// Number of satellites at or above the elevation.
    #[getter]
    fn visible(&self) -> usize {
        self.0.visible
    }

    /// Highest elevation of the satellites with a look angle, degrees; `None` without one.
    #[getter]
    fn max_elevation_deg(&self) -> Option<f64> {
        self.0.max_elevation_deg
    }

    /// The satellites without a look angle as `(satellite_index, error)`, with the error that
    /// `CoverageGrid.cell_error` gives. They are not in the other values.
    #[getter]
    fn failed<'py>(&self, py: Python<'py>) -> PyResult<Vec<(usize, Bound<'py, PyDict>)>> {
        self.0
            .failed
            .iter()
            .map(|(index, error)| Ok((*index, look_angle_error_value(py, error)?)))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "StationCoverage(visible={}, max_elevation_deg={:?}, failed={})",
            self.0.visible,
            self.0.max_elevation_deg,
            self.0.failed.len()
        )
    }
}

/// Build a `(n_satellites, n_stations)` float64 array, mapping a successful cell
/// through `value` and an error cell to `NaN`.
fn cell_array<'py>(
    py: Python<'py>,
    grid: &LookAngleGrid,
    shape: (usize, usize),
    value: impl Fn(&sidereon_core::astro::passes::LookAngle) -> f64,
) -> Bound<'py, PyArray2<f64>> {
    let mut array = Array2::<f64>::from_elem(shape, f64::NAN);
    for (sat_index, row) in grid.iter().enumerate() {
        for (station_index, cell) in row.iter().enumerate() {
            if let Ok(look) = cell {
                array[[sat_index, station_index]] = value(look);
            }
        }
    }
    array.into_pyarray(py)
}

impl PyCoverageGrid {
    /// The error of a reduction: `SolveError` for the first cell without a look angle,
    /// `ValueError` for a refused elevation.
    fn reduction_error(&self, py: Python<'_>, error: &LookAngleError) -> PyErr {
        let cell = self.grid.iter().enumerate().find_map(|(satellite, row)| {
            let failed = |cell: &Result<_, LookAngleError>| cell.as_ref().err() == Some(error);
            row.iter()
                .position(failed)
                .map(|station| (satellite, station))
        });
        let Some((satellite, station)) = cell else {
            return pyo3::exceptions::PyValueError::new_err(error.to_string());
        };
        let raised = crate::SolveError::new_err(format!(
            "satellite {satellite} at station {station}: {error}"
        ));
        let detail = look_angle_error_value(py, error).and_then(|detail| {
            detail.set_item("satellite_index", satellite)?;
            detail.set_item("station_index", station)?;
            raised.exception(py).setattr("detail", detail)
        });
        detail.err().unwrap_or(raised)
    }
}

#[pymethods]
impl PyCoverageGrid {
    /// Number of satellites (grid rows).
    #[getter]
    fn n_satellites(&self) -> usize {
        self.n_satellites
    }

    /// Number of stations (grid columns).
    #[getter]
    fn n_stations(&self) -> usize {
        self.n_stations
    }

    /// Azimuth per pair, numpy `(n_satellites, n_stations)` degrees, `NaN` where
    /// the look angle could not be evaluated.
    fn azimuth_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        cell_array(py, &self.grid, (self.n_satellites, self.n_stations), |l| {
            l.azimuth_deg
        })
    }

    /// Elevation per pair, numpy `(n_satellites, n_stations)` degrees, `NaN`
    /// where the look angle could not be evaluated.
    fn elevation_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        cell_array(py, &self.grid, (self.n_satellites, self.n_stations), |l| {
            l.elevation_deg
        })
    }

    /// Slant range per pair, numpy `(n_satellites, n_stations)` kilometres,
    /// `NaN` where the look angle could not be evaluated.
    fn range_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        cell_array(py, &self.grid, (self.n_satellites, self.n_stations), |l| {
            l.range_km
        })
    }

    /// Complete typed error payload for a failed cell, or `None` for a
    /// successful cell or out-of-range index. The existing NaN arrays remain
    /// unchanged; this accessor retains the original core error variants.
    fn cell_error<'py>(
        &self,
        py: Python<'py>,
        satellite_index: usize,
        station_index: usize,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(Err(error)) = self
            .grid
            .get(satellite_index)
            .and_then(|row| row.get(station_index))
        else {
            return Ok(None);
        };
        look_angle_error_value(py, error).map(Some)
    }

    /// Why the epoch is outside the UT1 table, `"before_coverage"` or `"after_coverage"`, or
    /// `None`.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.ut1_degraded
    }

    /// What each station sees at or above `min_elevation_deg`, with the satellites that have
    /// no look angle there.
    fn station_coverage(&self, min_elevation_deg: f64) -> PyResult<Vec<PyStationCoverage>> {
        Ok(core_station_coverage(&self.grid, min_elevation_deg)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
            .into_iter()
            .map(PyStationCoverage)
            .collect())
    }

    /// The visibility mask with `None` for a cell without a look angle, whose error
    /// `cell_error` gives.
    fn visible_outcomes(&self, min_elevation_deg: f64) -> PyResult<Vec<Vec<Option<bool>>>> {
        Ok(core_visible_outcomes(&self.grid, min_elevation_deg)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
            .into_iter()
            .map(|row| row.into_iter().map(Result::ok).collect())
            .collect())
    }

    /// Highest elevation of each station, degrees; `None` in a grid without satellites. A
    /// cell without a look angle raises `SolveError`, as in `try_visible_mask`.
    fn try_max_elevation(&self, py: Python<'_>) -> PyResult<Vec<Option<f64>>> {
        core_try_max_elevation(&self.grid).map_err(|error| self.reduction_error(py, &error))
    }

    /// Boolean `[satellite][station]` visibility at or above `min_elevation_deg`. An elevation
    /// that is not finite raises `ValueError`. A cell without a look angle raises `SolveError`,
    /// whose `detail` is that of `cell_error` with `satellite_index` and `station_index`;
    /// `visible_outcomes` keeps the other cells.
    fn try_visible_mask(&self, py: Python<'_>, min_elevation_deg: f64) -> PyResult<Vec<Vec<bool>>> {
        sidereon_core::astro::coverage::try_visible_mask(&self.grid, min_elevation_deg)
            .map_err(|error| self.reduction_error(py, &error))
    }

    /// Visible satellites of each station, with the errors of `try_visible_mask`.
    /// `station_coverage` keeps the other satellites.
    fn try_access_counts(&self, py: Python<'_>, min_elevation_deg: f64) -> PyResult<Vec<usize>> {
        sidereon_core::astro::coverage::try_access_counts(&self.grid, min_elevation_deg)
            .map_err(|error| self.reduction_error(py, &error))
    }

    /// Deprecated: use `try_visible_mask`. Boolean `[satellite][station]` visibility at or above `min_elevation_deg`.
    fn visible_mask(&self, py: Python<'_>, min_elevation_deg: f64) -> PyResult<Vec<Vec<bool>>> {
        PyErr::warn(
            py,
            &py.get_type::<pyo3::exceptions::PyDeprecationWarning>(),
            c_str!("visible_mask is deprecated; use try_visible_mask"),
            2,
        )?;
        self.try_visible_mask(py, min_elevation_deg)
    }

    /// Deprecated: use `try_access_counts`. Visible-satellite count per station.
    fn access_counts(&self, py: Python<'_>, min_elevation_deg: f64) -> PyResult<Vec<usize>> {
        PyErr::warn(
            py,
            &py.get_type::<pyo3::exceptions::PyDeprecationWarning>(),
            c_str!("access_counts is deprecated; use try_access_counts"),
            2,
        )?;
        self.try_access_counts(py, min_elevation_deg)
    }

    /// Deprecated: use `try_max_elevation` or `station_coverage`. Maximum successful elevation
    /// per station, degrees, or `None` for a station with no successful look angle.
    fn max_elevation(&self, py: Python<'_>) -> PyResult<Vec<Option<f64>>> {
        PyErr::warn(
            py,
            &py.get_type::<pyo3::exceptions::PyDeprecationWarning>(),
            c_str!("max_elevation is deprecated; use try_max_elevation or station_coverage"),
            2,
        )?;
        Ok(sidereon_core::astro::coverage::max_elevation(&self.grid))
    }

    fn __repr__(&self) -> String {
        format!(
            "CoverageGrid(n_satellites={}, n_stations={})",
            self.n_satellites, self.n_stations
        )
    }
}

fn error_node<'py>(
    py: Python<'py>,
    kind: &str,
    fields: impl FnOnce(&Bound<'py, PyDict>) -> PyResult<()>,
) -> PyResult<Bound<'py, PyDict>> {
    let node = PyDict::new(py);
    node.set_item("kind", kind)?;
    let payload = PyDict::new(py);
    fields(&payload)?;
    node.set_item("fields", payload)?;
    Ok(node)
}

pub(crate) fn sgp4_error_value<'py>(
    py: Python<'py>,
    error: &sidereon::sgp4::Error,
) -> PyResult<Bound<'py, PyDict>> {
    use sidereon::sgp4::Error as E;
    match error {
        E::InvalidInput { field, kind } => error_node(py, "invalid_input", |fields| {
            fields.set_item("field", field)?;
            fields.set_item("kind", sgp4_input_kind(*kind))
        }),
        E::NonFiniteOutput { field } => error_node(py, "non_finite_output", |fields| {
            fields.set_item("field", field)
        }),
        E::InvalidTle(message) => error_node(py, "invalid_tle", |fields| {
            fields.set_item("message", message)
        }),
        E::Sgp4 { code } => error_node(py, "sgp4", |fields| fields.set_item("code", code)),
        E::ResonanceStepBudget { budget } => error_node(py, "resonance_step_budget", |fields| {
            fields.set_item("budget", budget)
        }),
    }
}

fn sgp4_input_kind(kind: sidereon::sgp4::Sgp4InputErrorKind) -> &'static str {
    use sidereon::sgp4::Sgp4InputErrorKind as K;
    match kind {
        K::NonFinite => "non_finite",
        K::NotPositive => "not_positive",
        K::Negative => "negative",
        K::OutOfRange => "out_of_range",
        K::Missing => "missing",
        K::FloatParse => "float_parse",
        K::IntParse => "int_parse",
        K::InvalidCivilDate => "invalid_civil_date",
        K::InvalidCivilTime => "invalid_civil_time",
    }
}

pub(crate) fn look_angle_error_value<'py>(
    py: Python<'py>,
    error: &LookAngleError,
) -> PyResult<Bound<'py, PyDict>> {
    use LookAngleError as E;
    match error {
        E::InvalidInput { field, reason } => error_node(py, "invalid_input", |fields| {
            fields.set_item("field", field)?;
            fields.set_item("reason", reason)
        }),
        E::Init(source) => error_node(py, "init", |fields| {
            fields.set_item("cause", sgp4_error_value(py, source)?)
        }),
        E::Propagate(source) => error_node(py, "propagate", |fields| {
            fields.set_item("cause", sgp4_error_value(py, source)?)
        }),
        E::FrameTransform(source) => {
            use sidereon_core::astro::frames::transforms::FrameTransformError as F;
            error_node(py, "frame_transform", |fields| {
                let cause = match source {
                    F::InvalidInput { field, reason } => {
                        error_node(py, "invalid_input", |details| {
                            details.set_item("field", field)?;
                            details.set_item("reason", reason)
                        })?
                    }
                    F::Ut1OutsideCoverage { reason } => {
                        error_node(py, "ut1_outside_coverage", |details| {
                            details.set_item(
                                "reason",
                                match reason {
                                    sidereon_core::astro::time::DegradeReason::BeforeCoverage => {
                                        "before_coverage"
                                    }
                                    sidereon_core::astro::time::DegradeReason::AfterCoverage => {
                                        "after_coverage"
                                    }
                                },
                            )
                        })?
                    }
                };
                fields.set_item("cause", cause)
            })
        }
    }
}

/// Compute the `[satellite][station]` look-angle grid at one epoch.
///
/// `satellites` is a list of `Tle`, `OmmSatellite`, `Sgp4Satellite` or `ElementSet`;
/// `stations` a list of `GroundStation`; `epoch_unix_us` the UTC unix-microsecond epoch.
/// `validity` is the rule for an epoch outside the UT1 table: `ValidityMode.STRICT` gives
/// each cell an error, `ValidityMode.PERMISSIVE` computes it and `CoverageGrid.ut1_degraded`
/// says why the epoch is outside. Returns a [`CoverageGrid`].
#[pyfunction]
#[pyo3(signature = (satellites, stations, epoch_unix_us, *, validity=PyValidityMode::default()))]
fn coverage_look_angles(
    satellites: Vec<Bound<'_, PyAny>>,
    stations: Vec<PyRef<'_, PyGroundStation>>,
    epoch_unix_us: i64,
    validity: PyValidityMode,
) -> PyResult<PyCoverageGrid> {
    let satellites = satellites_of(&satellites)?;
    let core_stations: Vec<_> = stations.iter().map(|station| station.core()).collect();
    let datetime = UtcInstant::from_unix_microseconds(epoch_unix_us);
    let grid = crate::gil::detached_if(satellites.len() * core_stations.len() >= 100, || {
        look_angles_batch_with_validity(&satellites, &core_stations, datetime, validity.into())
    });
    Ok(PyCoverageGrid {
        ut1_degraded: grid.degraded.map(degrade_reason_label),
        grid: grid.value,
        n_satellites: satellites.len(),
        n_stations: core_stations.len(),
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCoverageGrid>()?;
    m.add_class::<PyStationCoverage>()?;
    m.add_function(wrap_pyfunction!(coverage_look_angles, m)?)?;
    Ok(())
}
