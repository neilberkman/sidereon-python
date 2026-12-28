//! Terrain horizon masks for DTED directories and memory-mapped terrain stores.

use pyo3::create_exception;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule};
use sidereon_core::terrain_horizon as core;

use crate::events::PyWgs84Geodetic;
use crate::frames::PyItrfPositionM;
use crate::geoid::PyGeoidGrid;
use crate::terrain::{PyDtedInterpolation, PyDtedTerrain};
use crate::terrain_store::{PyEgm96FifteenMinuteGeoid, PyMmapTerrain};
use crate::{binding_error, SidereonError};

create_exception!(
    _sidereon,
    HorizonMaskError,
    SidereonError,
    "Terrain horizon computation or lookup failed."
);

fn horizon_error(error: core::HorizonMaskError) -> PyErr {
    use core::HorizonMaskError as Error;
    let exception = HorizonMaskError::new_err(error.to_string());
    match error {
        Error::InvalidInput { field, reason } => {
            binding_error(exception, "invalid_input", |detail| {
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)
            })
        }
        Error::UndefinedLocalFrame => binding_error(exception, "undefined_local_frame", |_| Ok(())),
        Error::MissingTile {
            lat_index,
            lon_index,
            azimuth_deg,
            horizontal_range_m,
        } => binding_error(exception, "missing_tile", |detail| {
            detail.set_item("lat_index", lat_index)?;
            detail.set_item("lon_index", lon_index)?;
            detail.set_item("azimuth_deg", azimuth_deg)?;
            detail.set_item("horizontal_range_m", horizontal_range_m)
        }),
        Error::Terrain(source) => binding_error(exception, "terrain", |detail| {
            detail.set_item("source", source.to_string())
        }),
        Error::StationElevationUnavailable(source) => {
            binding_error(exception, "station_elevation_unavailable", |detail| {
                detail.set_item("source", source.to_string())
            })
        }
        Error::GeoidNoData {
            lat_deg,
            lon_deg,
            azimuth_deg,
            horizontal_range_m,
        } => binding_error(exception, "geoid_no_data", |detail| {
            detail.set_item("lat_deg", lat_deg)?;
            detail.set_item("lon_deg", lon_deg)?;
            detail.set_item("azimuth_deg", azimuth_deg)?;
            detail.set_item("horizontal_range_m", horizontal_range_m)
        }),
        Error::StationGeoidNoData { lat_deg, lon_deg } => {
            binding_error(exception, "station_geoid_no_data", |detail| {
                detail.set_item("lat_deg", lat_deg)?;
                detail.set_item("lon_deg", lon_deg)
            })
        }
        Error::SampleCountOverflow {
            sector_count,
            range_count,
        } => binding_error(exception, "sample_count_overflow", |detail| {
            detail.set_item("sector_count", sector_count)?;
            detail.set_item("range_count", range_count)
        }),
        Error::CoincidentSample {
            azimuth_deg,
            horizontal_range_m,
        } => binding_error(exception, "coincident_sample", |detail| {
            detail.set_item("azimuth_deg", azimuth_deg)?;
            detail.set_item("horizontal_range_m", horizontal_range_m)
        }),
        Error::NonFiniteSample {
            azimuth_deg,
            horizontal_range_m,
            reason,
        } => binding_error(exception, "non_finite_sample", |detail| {
            detail.set_item("azimuth_deg", azimuth_deg)?;
            detail.set_item("horizontal_range_m", horizontal_range_m)?;
            detail.set_item("reason", reason)
        }),
        _ => exception,
    }
}

#[pyclass(module = "sidereon._sidereon", name = "HorizonStation", frozen)]
struct PyHorizonStation(core::HorizonStation);

#[pymethods]
impl PyHorizonStation {
    #[staticmethod]
    fn itrf(position: &PyItrfPositionM) -> Self {
        Self(position.inner.into())
    }

    #[staticmethod]
    fn geodetic(position: &PyWgs84Geodetic) -> PyResult<Self> {
        Ok(Self(
            sidereon_core::Wgs84Geodetic::try_from(position)?.into(),
        ))
    }

    #[staticmethod]
    fn terrain_surface_rad(lat_rad: f64, lon_rad: f64) -> PyResult<Self> {
        core::HorizonStation::terrain_surface_rad(lat_rad, lon_rad)
            .map(Self)
            .map_err(horizon_error)
    }

    #[staticmethod]
    fn terrain_surface_deg(lat_deg: f64, lon_deg: f64) -> PyResult<Self> {
        core::HorizonStation::terrain_surface_deg(lat_deg, lon_deg)
            .map(Self)
            .map_err(horizon_error)
    }
}

enum EarthModel {
    OneDegree,
    FifteenMinute(Py<PyEgm96FifteenMinuteGeoid>),
    Grid(Py<PyGeoidGrid>),
}

#[pyclass(module = "sidereon._sidereon", name = "HorizonEarthModel", frozen)]
struct PyHorizonEarthModel(EarthModel);

#[pymethods]
impl PyHorizonEarthModel {
    #[staticmethod]
    fn wgs84_egm96_one_degree() -> Self {
        Self(EarthModel::OneDegree)
    }

    #[staticmethod]
    fn wgs84_egm96_fifteen_minute(geoid: Py<PyEgm96FifteenMinuteGeoid>) -> Self {
        Self(EarthModel::FifteenMinute(geoid))
    }

    #[staticmethod]
    fn wgs84_geoid_grid(geoid: Py<PyGeoidGrid>) -> Self {
        Self(EarthModel::Grid(geoid))
    }
}

#[pyclass(
    module = "sidereon._sidereon",
    name = "HorizonCoveragePolicy",
    eq,
    eq_int
)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyHorizonCoveragePolicy {
    REQUIRE_COMPLETE,
    ALLOW_PARTIAL,
}

#[pymethods]
impl PyHorizonCoveragePolicy {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyHorizonCoveragePolicy> for core::HorizonCoveragePolicy {
    fn from(value: PyHorizonCoveragePolicy) -> Self {
        match value {
            PyHorizonCoveragePolicy::REQUIRE_COMPLETE => Self::RequireComplete,
            PyHorizonCoveragePolicy::ALLOW_PARTIAL => Self::AllowPartial,
        }
    }
}

crate::engine_default!(PyHorizonCoveragePolicy: sidereon_core::terrain_horizon::HorizonCoveragePolicy = sidereon_core::terrain_horizon::HorizonCoveragePolicy::default(), [REQUIRE_COMPLETE, ALLOW_PARTIAL]);

#[pyclass(module = "sidereon._sidereon", name = "HorizonMaskOptions", frozen)]
struct PyHorizonMaskOptions {
    options: core::HorizonMaskOptions<'static>,
    earth_model: Option<Py<PyHorizonEarthModel>>,
    coverage: PyHorizonCoveragePolicy,
}

#[pymethods]
impl PyHorizonMaskOptions {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, azimuth_step_deg=sidereon_core::terrain_horizon::HorizonMaskOptions::default().azimuth_step_deg, min_range_m=sidereon_core::terrain_horizon::HorizonMaskOptions::default().min_range_m, max_range_m=sidereon_core::terrain_horizon::HorizonMaskOptions::default().max_range_m, range_step_m=sidereon_core::terrain_horizon::HorizonMaskOptions::default().range_step_m, antenna_height_m=sidereon_core::terrain_horizon::HorizonMaskOptions::default().antenna_height_m, earth_model=None, interpolation=sidereon_core::terrain_horizon::HorizonMaskOptions::default().interpolation.into(), coverage=PyHorizonCoveragePolicy::default()), text_signature = "(*, azimuth_step_deg=1.0, min_range_m=300.0, max_range_m=30000.0, range_step_m=30.0, antenna_height_m=0.0, earth_model=None, interpolation=..., coverage=...)")]
    fn new(
        azimuth_step_deg: f64,
        min_range_m: f64,
        max_range_m: f64,
        range_step_m: f64,
        antenna_height_m: f64,
        earth_model: Option<Py<PyHorizonEarthModel>>,
        interpolation: PyDtedInterpolation,
        coverage: PyHorizonCoveragePolicy,
    ) -> Self {
        let options = core::HorizonMaskOptions::default()
            .with_azimuth_step_deg(azimuth_step_deg)
            .with_min_range_m(min_range_m)
            .with_max_range_m(max_range_m)
            .with_range_step_m(range_step_m)
            .with_antenna_height_m(antenna_height_m)
            .with_interpolation(interpolation.into())
            .with_coverage(coverage.into());
        Self {
            options,
            earth_model,
            coverage,
        }
    }

    #[getter]
    fn earth_model(&self, py: Python<'_>) -> Option<Py<PyHorizonEarthModel>> {
        self.earth_model.as_ref().map(|model| model.clone_ref(py))
    }

    #[getter]
    fn coverage(&self) -> PyHorizonCoveragePolicy {
        self.coverage
    }

    #[getter]
    fn interpolation(&self) -> PyDtedInterpolation {
        self.options.interpolation.into()
    }

    #[getter]
    fn azimuth_step_deg(&self) -> f64 {
        self.options.azimuth_step_deg
    }

    #[getter]
    fn min_range_m(&self) -> f64 {
        self.options.min_range_m
    }

    #[getter]
    fn max_range_m(&self) -> f64 {
        self.options.max_range_m
    }

    #[getter]
    fn range_step_m(&self) -> f64 {
        self.options.range_step_m
    }

    #[getter]
    fn antenna_height_m(&self) -> f64 {
        self.options.antenna_height_m
    }
}

#[pyclass(module = "sidereon._sidereon", name = "HorizonLimitingPoint", frozen)]
struct PyHorizonLimitingPoint(core::HorizonLimitingPoint);

#[pymethods]
impl PyHorizonLimitingPoint {
    #[getter]
    fn elevation_deg(&self) -> f64 {
        self.0.elevation_deg()
    }

    #[getter]
    fn elevation_rad(&self) -> f64 {
        self.0.elevation_rad
    }

    #[getter]
    fn range_m(&self) -> f64 {
        self.0.range_m
    }

    #[getter]
    fn horizontal_range_m(&self) -> f64 {
        self.0.horizontal_range_m
    }
}

#[pyclass(module = "sidereon._sidereon", name = "UnknownHorizonReason", frozen)]
struct PyUnknownHorizonReason(core::UnknownHorizonReason);

#[pymethods]
impl PyUnknownHorizonReason {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            core::UnknownHorizonReason::AllSamplesVoid => "all_samples_void",
            core::UnknownHorizonReason::MissingTile { .. } => "missing_tile",
            core::UnknownHorizonReason::GeoidNoData => "geoid_no_data",
            _ => "unknown",
        }
    }

    #[getter]
    fn missing_tile(&self) -> Option<(i32, i32)> {
        match self.0 {
            core::UnknownHorizonReason::MissingTile {
                lat_index,
                lon_index,
            } => Some((lat_index, lon_index)),
            _ => None,
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "HorizonSectorStatus", frozen)]
struct PyHorizonSectorStatus(core::HorizonSectorStatus);

#[pymethods]
impl PyHorizonSectorStatus {
    #[getter]
    fn is_known(&self) -> bool {
        self.0.is_known()
    }

    #[getter]
    fn limiting_point(&self) -> Option<PyHorizonLimitingPoint> {
        self.0.limiting_point().map(PyHorizonLimitingPoint)
    }

    #[getter]
    fn unknown_reason(&self) -> Option<PyUnknownHorizonReason> {
        self.0.unknown_reason().map(PyUnknownHorizonReason)
    }

    #[getter]
    fn elevation_rad(&self) -> Option<f64> {
        self.0.elevation_rad()
    }

    #[getter]
    fn elevation_deg(&self) -> Option<f64> {
        self.0.elevation_deg()
    }

    #[getter]
    fn range_m(&self) -> Option<f64> {
        self.0.range_m()
    }
}

#[pyclass(module = "sidereon._sidereon", name = "HorizonSector", frozen)]
struct PyHorizonSector(core::HorizonSector);

#[pymethods]
impl PyHorizonSector {
    #[getter]
    fn azimuth_rad(&self) -> f64 {
        self.0.azimuth_rad
    }

    #[getter]
    fn azimuth_deg(&self) -> f64 {
        self.0.azimuth_deg
    }

    #[getter]
    fn status(&self) -> PyHorizonSectorStatus {
        PyHorizonSectorStatus(self.0.status)
    }
}

#[pyclass(module = "sidereon._sidereon", name = "HorizonVerdict", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyHorizonVerdict {
    BLOCKED,
    CLEAR,
    UNKNOWN,
}

#[pymethods]
impl PyHorizonVerdict {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl TryFrom<core::HorizonVerdict> for PyHorizonVerdict {
    type Error = PyErr;

    fn try_from(value: core::HorizonVerdict) -> PyResult<Self> {
        match value {
            core::HorizonVerdict::Blocked => Ok(Self::BLOCKED),
            core::HorizonVerdict::Clear => Ok(Self::CLEAR),
            core::HorizonVerdict::Unknown => Ok(Self::UNKNOWN),
            _ => Err(HorizonMaskError::new_err("unrecognized horizon verdict")),
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "HorizonMask", frozen)]
struct PyHorizonMask(core::HorizonMask);

#[pymethods]
impl PyHorizonMask {
    #[staticmethod]
    #[pyo3(signature = (terrain, station, options=None))]
    fn compute(
        terrain: &Bound<'_, PyAny>,
        station: &PyHorizonStation,
        options: Option<&PyHorizonMaskOptions>,
    ) -> PyResult<Self> {
        horizon_mask(terrain, station, options)
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    #[getter]
    fn sectors(&self) -> Vec<PyHorizonSector> {
        self.0
            .sectors()
            .iter()
            .copied()
            .map(PyHorizonSector)
            .collect()
    }

    #[getter]
    fn observer_ecef_m(&self) -> PyItrfPositionM {
        PyItrfPositionM {
            inner: self.0.observer_ecef_m(),
        }
    }

    #[getter]
    fn observer_geodetic(&self) -> PyWgs84Geodetic {
        PyWgs84Geodetic::from_core(self.0.observer_geodetic())
    }

    #[getter]
    fn azimuth_step_deg(&self) -> f64 {
        self.0.azimuth_step_deg()
    }

    #[getter]
    fn min_range_m(&self) -> f64 {
        self.0.min_range_m()
    }

    #[getter]
    fn max_range_m(&self) -> f64 {
        self.0.max_range_m()
    }

    #[getter]
    fn range_step_m(&self) -> f64 {
        self.0.range_step_m()
    }

    #[getter]
    fn antenna_height_m(&self) -> f64 {
        self.0.antenna_height_m()
    }

    fn sector_at_azimuth_deg(&self, azimuth_deg: f64) -> PyResult<PyHorizonSector> {
        self.0
            .sector_at_azimuth_deg(azimuth_deg)
            .copied()
            .map(PyHorizonSector)
            .map_err(horizon_error)
    }

    fn sector_at_azimuth_rad(&self, azimuth_rad: f64) -> PyResult<PyHorizonSector> {
        self.0
            .sector_at_azimuth_rad(azimuth_rad)
            .copied()
            .map(PyHorizonSector)
            .map_err(horizon_error)
    }

    fn verdict_deg(&self, azimuth_deg: f64, elevation_deg: f64) -> PyResult<PyHorizonVerdict> {
        self.0
            .verdict_deg(azimuth_deg, elevation_deg)
            .map_err(horizon_error)?
            .try_into()
    }

    fn verdict_rad(&self, azimuth_rad: f64, elevation_rad: f64) -> PyResult<PyHorizonVerdict> {
        self.0
            .verdict_rad(azimuth_rad, elevation_rad)
            .map_err(horizon_error)?
            .try_into()
    }

    fn verdict_for_target(&self, target: &PyItrfPositionM) -> PyResult<PyHorizonVerdict> {
        self.0
            .verdict_for_target(target.inner)
            .map_err(horizon_error)?
            .try_into()
    }
}

/// Compute an azimuth-indexed horizon mask from terrain elevations.
#[pyfunction]
#[pyo3(signature = (terrain, station, options=None))]
fn horizon_mask(
    terrain: &Bound<'_, PyAny>,
    station: &PyHorizonStation,
    options: Option<&PyHorizonMaskOptions>,
) -> PyResult<PyHorizonMask> {
    let py = terrain.py();
    let mut core_options =
        options.map_or_else(core::HorizonMaskOptions::default, |options| options.options);
    let model = options
        .and_then(|options| options.earth_model.as_ref())
        .map(|model| model.borrow(py));
    let mut fine_geoid = None;
    let mut geoid_grid = None;
    match model.as_deref().map(|model| &model.0) {
        None | Some(EarthModel::OneDegree) => {}
        Some(EarthModel::FifteenMinute(geoid)) => {
            let geoid = fine_geoid.insert(geoid.try_borrow(py)?);
            core_options.earth_model =
                core::HorizonEarthModel::Wgs84Egm96FifteenMinute(&geoid.inner);
        }
        Some(EarthModel::Grid(grid)) => {
            let grid = geoid_grid.insert(grid.try_borrow(py)?);
            core_options.earth_model = core::HorizonEarthModel::Wgs84GeoidGrid(&grid.inner);
        }
    }
    let result = if let Ok(mmap) = terrain.downcast::<PyMmapTerrain>() {
        let mmap = mmap.try_borrow()?;
        let source = &mmap.inner;
        crate::gil::release(py, || core::horizon_mask(source, station.0, &core_options))
    } else if let Ok(dted) = terrain.downcast::<PyDtedTerrain>() {
        let mut dted = dted.try_borrow_mut()?;
        let source = &mut dted.inner;
        crate::gil::release(py, || core::horizon_mask(source, station.0, &core_options))
    } else {
        return Err(PyTypeError::new_err(
            "terrain must be MmapTerrain or DtedTerrain",
        ));
    };
    result.map(PyHorizonMask).map_err(horizon_error)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("HorizonMaskError", m.py().get_type::<HorizonMaskError>())?;
    m.add_class::<PyHorizonStation>()?;
    m.add_class::<PyHorizonEarthModel>()?;
    m.add_class::<PyHorizonCoveragePolicy>()?;
    m.add_class::<PyHorizonMaskOptions>()?;
    m.add_class::<PyHorizonLimitingPoint>()?;
    m.add_class::<PyUnknownHorizonReason>()?;
    m.add_class::<PyHorizonSectorStatus>()?;
    m.add_class::<PyHorizonSector>()?;
    m.add_class::<PyHorizonVerdict>()?;
    m.add_class::<PyHorizonMask>()?;
    m.add_function(wrap_pyfunction!(horizon_mask, m)?)?;
    Ok(())
}
