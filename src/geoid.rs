//! Geoid undulation lookup and orthometric/ellipsoidal height conversion.
//!
//! Thin INTERFACE over `sidereon_core::geoid`. It marshals the grid origin,
//! spacing, dimensions, and samples (or a grid text blob) into the core
//! [`GeoidGrid`](sidereon_core::geoid::GeoidGrid) and exposes the bilinear
//! undulation query, plus the zero-setup built-in-grid helpers
//! [`geoid_undulation`](sidereon_core::geoid::geoid_undulation) /
//! [`orthometric_height_m`](sidereon_core::geoid::orthometric_height_m) /
//! [`ellipsoidal_height_m`](sidereon_core::geoid::ellipsoidal_height_m). All
//! interpolation lives in the core; no geoid logic lives here.

use numpy::{PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3::Bound;

use sidereon_core::geoid::{
    coarse_ellipsoidal_height_m as core_coarse_ellipsoidal_height_m,
    coarse_geoid_undulation as core_coarse_geoid_undulation,
    coarse_geoid_undulations_deg as core_coarse_geoid_undulations_deg,
    coarse_geoid_undulations_rad as core_coarse_geoid_undulations_rad,
    coarse_orthometric_height_m as core_coarse_orthometric_height_m,
    egm96_ellipsoidal_height_m as core_egm96_ellipsoidal_height_m,
    egm96_orthometric_height_m as core_egm96_orthometric_height_m,
    egm96_undulation as core_egm96_undulation, egm96_undulations_deg as core_egm96_undulations_deg,
    egm96_undulations_rad as core_egm96_undulations_rad,
    ellipsoidal_height_m as core_ellipsoidal_height_m, geoid_undulation as core_geoid_undulation,
    geoid_undulations_deg as core_geoid_undulations_deg,
    geoid_undulations_rad as core_geoid_undulations_rad,
    orthometric_height_m as core_orthometric_height_m, Egm2008GridSpacing, Egm2008RasterWindow,
    GeoidError, GeoidGrid, GeoidGridSpec, GeoidInterpolation, GeoidLengthUnit,
    GeoidLookupError as CoreGeoidLookupError, GeoidReference, GeoidReferenceFrame,
    GridRegistration, GridRowOrder, ProjVgridshiftArithmetic, ProjVgridshiftError, VerticalDatum,
};

use crate::array_read::ReadArray;
use crate::{ProjVgridshiftCoordinateOutsideGridError, ProjVgridshiftNonFiniteCoordinateError};

fn to_geoid_err<E: std::fmt::Debug>(err: E) -> PyErr {
    PyValueError::new_err(format!("{err:?}"))
}

fn to_proj_vgridshift_err(err: ProjVgridshiftError) -> PyErr {
    match err {
        ProjVgridshiftError::NonFiniteCoordinate { .. } => {
            ProjVgridshiftNonFiniteCoordinateError::new_err(err.to_string())
        }
        ProjVgridshiftError::CoordinateOutsideGrid { .. } => {
            ProjVgridshiftCoordinateOutsideGridError::new_err(err.to_string())
        }
    }
}

fn points2_from_array(name: &str, points: &PyReadonlyArray2<'_, f64>) -> PyResult<Vec<(f64, f64)>> {
    if points.shape()[1] != 2 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (n, 2), got (_, {})",
            points.shape()[1]
        )));
    }
    let view = points.read_array();
    let mut out = Vec::with_capacity(view.nrows());
    for (row_index, row) in view.outer_iter().enumerate() {
        let value = (row[0], row[1]);
        if !value.0.is_finite() || !value.1.is_finite() {
            return Err(PyValueError::new_err(format!(
                "{name}[{row_index}] must contain only finite values"
            )));
        }
        out.push(value);
    }
    Ok(out)
}

#[pyclass(module = "sidereon._sidereon", name = "Egm2008GridSpacing", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyEgm2008GridSpacing {
    /// The 1-arcminute EGM2008 grid.
    ONE_MINUTE,
    /// The 2.5-arcminute EGM2008 grid.
    TWO_POINT_FIVE_MINUTE,
}

impl From<PyEgm2008GridSpacing> for Egm2008GridSpacing {
    fn from(value: PyEgm2008GridSpacing) -> Self {
        match value {
            PyEgm2008GridSpacing::ONE_MINUTE => Self::OneMinute,
            PyEgm2008GridSpacing::TWO_POINT_FIVE_MINUTE => Self::TwoPointFiveMinute,
        }
    }
}

impl From<Egm2008GridSpacing> for PyEgm2008GridSpacing {
    fn from(value: Egm2008GridSpacing) -> Self {
        match value {
            Egm2008GridSpacing::OneMinute => Self::ONE_MINUTE,
            Egm2008GridSpacing::TwoPointFiveMinute => Self::TWO_POINT_FIVE_MINUTE,
        }
    }
}

#[pymethods]
impl PyEgm2008GridSpacing {
    /// Grid spacing in arcminutes.
    #[getter]
    fn arc_minutes(&self) -> f64 {
        Egm2008GridSpacing::from(*self).arc_minutes()
    }

    /// Grid spacing in degrees.
    #[getter]
    fn degrees(&self) -> f64 {
        Egm2008GridSpacing::from(*self).degrees()
    }

    /// Official global row and column counts.
    #[getter]
    fn global_dimensions(&self) -> (usize, usize) {
        Egm2008GridSpacing::from(*self).global_dimensions()
    }

    fn __repr__(&self) -> &'static str {
        match self {
            Self::ONE_MINUTE => "Egm2008GridSpacing.ONE_MINUTE",
            Self::TWO_POINT_FIVE_MINUTE => "Egm2008GridSpacing.TWO_POINT_FIVE_MINUTE",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// Floating-point evaluation recipe for PROJ vertical-grid interpolation.
#[pyclass(
    module = "sidereon._sidereon",
    name = "ProjVgridshiftArithmetic",
    eq,
    eq_int
)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyProjVgridshiftArithmetic {
    /// Round each multiplication and addition separately.
    SEPARATE_MULTIPLY_ADD,
    /// Evaluate each accumulation as a fused multiply-add.
    FUSED_MULTIPLY_ADD,
}

impl From<PyProjVgridshiftArithmetic> for ProjVgridshiftArithmetic {
    fn from(value: PyProjVgridshiftArithmetic) -> Self {
        match value {
            PyProjVgridshiftArithmetic::SEPARATE_MULTIPLY_ADD => Self::SeparateMultiplyAdd,
            PyProjVgridshiftArithmetic::FUSED_MULTIPLY_ADD => Self::FusedMultiplyAdd,
        }
    }
}

#[pymethods]
impl PyProjVgridshiftArithmetic {
    fn __repr__(&self) -> &'static str {
        match self {
            Self::SEPARATE_MULTIPLY_ADD => "ProjVgridshiftArithmetic.SEPARATE_MULTIPLY_ADD",
            Self::FUSED_MULTIPLY_ADD => "ProjVgridshiftArithmetic.FUSED_MULTIPLY_ADD",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// Descriptor for a full or cropped EGM2008 row-framed raster window.
#[pyclass(module = "sidereon._sidereon", name = "Egm2008RasterWindow")]
#[derive(Clone, Copy)]
pub struct PyEgm2008RasterWindow {
    inner: Egm2008RasterWindow,
}

impl PyEgm2008RasterWindow {
    fn inner(&self) -> Egm2008RasterWindow {
        self.inner
    }
}

#[pymethods]
impl PyEgm2008RasterWindow {
    /// Build an EGM2008 raster-window descriptor.
    #[new]
    fn new(
        spacing: PyEgm2008GridSpacing,
        lat_min_deg: f64,
        lon_min_deg: f64,
        n_lat: usize,
        n_lon: usize,
    ) -> PyResult<Self> {
        let inner =
            Egm2008RasterWindow::new(spacing.into(), lat_min_deg, lon_min_deg, n_lat, n_lon)
                .map_err(to_geoid_err)?;
        Ok(Self { inner })
    }

    /// Build the official full-global EGM2008 window for a spacing.
    #[staticmethod]
    fn global_window(spacing: PyEgm2008GridSpacing) -> Self {
        Self {
            inner: Egm2008RasterWindow::global(spacing.into()),
        }
    }

    /// Raster spacing for this window.
    #[getter]
    fn spacing(&self) -> PyEgm2008GridSpacing {
        self.inner.spacing().into()
    }

    /// Southwest latitude of this window in degrees.
    #[getter]
    fn lat_min_deg(&self) -> f64 {
        self.inner.lat_min_deg()
    }

    /// Western longitude of this window in degrees.
    #[getter]
    fn lon_min_deg(&self) -> f64 {
        self.inner.lon_min_deg()
    }

    /// Latitude node count in this window.
    #[getter]
    fn n_lat(&self) -> usize {
        self.inner.n_lat()
    }

    /// Longitude node count in this window.
    #[getter]
    fn n_lon(&self) -> usize {
        self.inner.n_lon()
    }

    fn __repr__(&self) -> String {
        let spacing = match self.inner.spacing() {
            Egm2008GridSpacing::OneMinute => "ONE_MINUTE",
            Egm2008GridSpacing::TwoPointFiveMinute => "TWO_POINT_FIVE_MINUTE",
        };
        format!(
            "Egm2008RasterWindow(spacing={}, lat_min_deg={}, lon_min_deg={}, n_lat={}, n_lon={})",
            spacing,
            self.inner.lat_min_deg(),
            self.inner.lon_min_deg(),
            self.inner.n_lat(),
            self.inner.n_lon()
        )
    }
}

/// A regular latitude/longitude grid of geoid undulation samples (metres) with
/// bilinear interpolation. Construct from explicit arrays or via
/// [`GeoidGrid.from_text`]; wraps [`sidereon_core::geoid::GeoidGrid`] unchanged.
#[pyclass(module = "sidereon._sidereon", name = "GeoidGrid")]
pub struct PyGeoidGrid {
    pub(crate) inner: GeoidGrid,
}

#[pymethods]
impl PyGeoidGrid {
    /// Build a geoid grid from its origin, spacing, dimensions, and row-major
    /// samples (metres). `values_m` must have exactly `n_lat * n_lon` entries in
    /// latitude-ascending-outer, longitude-ascending-inner order. Raises
    /// `ValueError` on a zero dimension, a sample-count mismatch, a non-finite or
    /// non-positive spacing, or a non-finite sample.
    #[new]
    #[pyo3(signature = (lat_min_deg, lon_min_deg, dlat_deg, dlon_deg, n_lat, n_lon, values_m))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        lat_min_deg: f64,
        lon_min_deg: f64,
        dlat_deg: f64,
        dlon_deg: f64,
        n_lat: usize,
        n_lon: usize,
        values_m: Vec<f64>,
    ) -> PyResult<Self> {
        let inner = GeoidGrid::new(
            lat_min_deg,
            lon_min_deg,
            dlat_deg,
            dlon_deg,
            n_lat,
            n_lon,
            values_m,
        )
        .map_err(to_geoid_err)?;
        Ok(Self { inner })
    }

    /// Parse a geoid grid from the documented whitespace-delimited text format:
    /// a six-field header `lat_min lon_min dlat dlon n_lat n_lon` followed by
    /// `n_lat * n_lon` undulation samples in metres. Raises `ValueError` on a
    /// malformed grid.
    #[staticmethod]
    fn from_text(text: &str) -> PyResult<Self> {
        let inner = GeoidGrid::from_text(text).map_err(to_geoid_err)?;
        Ok(Self { inner })
    }

    /// Parse the NGA EGM96 `WW15MGH.DAC` binary grid from bytes.
    #[staticmethod]
    fn from_egm96_dac(data: &[u8]) -> PyResult<Self> {
        let inner = GeoidGrid::from_egm96_dac(data).map_err(to_geoid_err)?;
        Ok(Self { inner })
    }

    /// Parse PROJ's public EGM96 15-arcminute `egm96_15.gtx` grid from bytes.
    /// Use `undulation_proj_rad` for PROJ-compatible interpolation.
    #[staticmethod]
    fn from_proj_egm96_gtx(data: &[u8]) -> PyResult<Self> {
        let inner = GeoidGrid::from_proj_egm96_gtx(data).map_err(to_geoid_err)?;
        Ok(Self { inner })
    }

    /// Parse an official full-global NGA EGM2008 interpolation raster.
    #[staticmethod]
    fn from_egm2008_raster(data: &[u8], spacing: PyEgm2008GridSpacing) -> PyResult<Self> {
        let inner = GeoidGrid::from_egm2008_raster(data, spacing.into()).map_err(to_geoid_err)?;
        Ok(Self { inner })
    }

    /// Parse a full or cropped NGA EGM2008 interpolation raster window.
    #[staticmethod]
    fn from_egm2008_raster_window(data: &[u8], window: &PyEgm2008RasterWindow) -> PyResult<Self> {
        let inner =
            GeoidGrid::from_egm2008_raster_window(data, window.inner()).map_err(to_geoid_err)?;
        Ok(Self { inner })
    }

    /// Bilinearly interpolated undulation `N` (metres) at a geodetic position in
    /// degrees (latitude positive north, longitude positive east).
    fn undulation_deg(&self, lat_deg: f64, lon_deg: f64) -> f64 {
        self.inner.undulation_deg(lat_deg, lon_deg)
    }

    /// Bilinearly interpolated undulation `N` (metres) at a geodetic position in
    /// radians (latitude positive north, longitude positive east).
    fn undulation_rad(&self, lat_rad: f64, lon_rad: f64) -> f64 {
        self.inner.undulation_rad(lat_rad, lon_rad)
    }

    /// PROJ 9.3.0-compatible EGM96 vertical-grid interpolation in radians.
    /// The arithmetic recipe is required because reference PROJ builds may
    /// contract multiply-add operations differently. Invalid coordinates raise
    /// a typed `ProjVgridshiftError` subclass.
    fn undulation_proj_rad(
        &self,
        lat_rad: f64,
        lon_rad: f64,
        arithmetic: PyProjVgridshiftArithmetic,
    ) -> PyResult<f64> {
        self.inner
            .undulation_proj_rad(lat_rad, lon_rad, arithmetic.into())
            .map_err(to_proj_vgridshift_err)
    }

    /// Batch bilinear undulations for `(lat_deg, lon_deg)` rows.
    fn undulations_deg<'py>(
        &self,
        py: Python<'py>,
        points_deg: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let points = points2_from_array("points_deg", &points_deg)?;
        Ok(PyArray1::from_vec(py, self.inner.undulations_deg(&points)))
    }

    /// Batch bilinear undulations for `(lat_rad, lon_rad)` rows.
    fn undulations_rad<'py>(
        &self,
        py: Python<'py>,
        points_rad: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let points = points2_from_array("points_rad", &points_rad)?;
        Ok(PyArray1::from_vec(py, self.inner.undulations_rad(&points)))
    }

    /// Orthometric height using this grid and degree geodetic input.
    fn orthometric_height_deg(&self, ellipsoidal_height_m: f64, lat_deg: f64, lon_deg: f64) -> f64 {
        self.inner
            .orthometric_height_deg(ellipsoidal_height_m, lat_deg, lon_deg)
    }

    /// Ellipsoidal height using this grid and degree geodetic input.
    fn ellipsoidal_height_deg(&self, orthometric_height_m: f64, lat_deg: f64, lon_deg: f64) -> f64 {
        self.inner
            .ellipsoidal_height_deg(orthometric_height_m, lat_deg, lon_deg)
    }

    /// Orthometric height using this grid and radian geodetic input.
    fn orthometric_height_rad(&self, ellipsoidal_height_m: f64, lat_rad: f64, lon_rad: f64) -> f64 {
        self.inner
            .orthometric_height_rad(ellipsoidal_height_m, lat_rad, lon_rad)
    }

    /// Ellipsoidal height using this grid and radian geodetic input.
    fn ellipsoidal_height_rad(&self, orthometric_height_m: f64, lat_rad: f64, lon_rad: f64) -> f64 {
        self.inner
            .ellipsoidal_height_rad(orthometric_height_m, lat_rad, lon_rad)
    }

    /// Load a general PROJ/NOAA GTX grid from bytes, with an optional sample unit.
    #[staticmethod]
    #[pyo3(signature = (data, *, unit=PyGeoidLengthUnit::default()))]
    fn from_proj_gtx(data: &[u8], unit: PyGeoidLengthUnit) -> PyResult<Self> {
        Self::from_grid(GeoidGrid::from_proj_gtx_with_unit(data, unit.into()))
    }

    /// Load a NOAA NGS grid from bytes, detecting its byte order.
    #[staticmethod]
    #[pyo3(signature = (data, *, reference=None))]
    fn from_ngs_bin(data: &[u8], reference: Option<&PyGeoidReference>) -> PyResult<Self> {
        Self::from_grid(match reference {
            Some(reference) => GeoidGrid::from_ngs_bin_with_reference(data, reference.0.clone()),
            None => GeoidGrid::from_ngs_bin(data),
        })
    }

    /// Load an ISG 2.0 grid and its header metadata from bytes.
    #[staticmethod]
    fn from_isg(data: &[u8]) -> PyResult<Self> {
        Self::from_grid(GeoidGrid::from_isg(data))
    }

    /// Build a grid from samples in the order and units given by the specification.
    #[staticmethod]
    #[pyo3(signature = (spec, values, *, nodata_sentinel=None))]
    fn from_samples(
        spec: &PyGeoidGridSpec,
        values: Vec<f64>,
        nodata_sentinel: Option<f64>,
    ) -> PyResult<Self> {
        Self::from_grid(GeoidGrid::from_samples(&spec.0, &values, nodata_sentinel))
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn new_cell_centered(
        south_edge_deg: f64,
        west_edge_deg: f64,
        dlat_deg: f64,
        dlon_deg: f64,
        n_lat: usize,
        n_lon: usize,
        values_m: Vec<f64>,
    ) -> PyResult<Self> {
        Self::from_grid(GeoidGrid::new_cell_centered(
            south_edge_deg,
            west_edge_deg,
            dlat_deg,
            dlon_deg,
            n_lat,
            n_lon,
            values_m,
        ))
    }

    #[getter]
    fn registration(&self) -> PyResult<PyGridRegistration> {
        self.inner.registration().try_into()
    }

    #[getter]
    fn reference(&self) -> PyGeoidReference {
        PyGeoidReference(self.inner.reference().clone())
    }

    fn with_reference(&self, reference: &PyGeoidReference) -> Self {
        Self {
            inner: self.inner.clone().with_reference(reference.0.clone()),
        }
    }

    fn set_reference(&mut self, reference: &PyGeoidReference) {
        self.inner.set_reference(reference.0.clone());
    }

    fn check_frame_compatibility(&self, coordinate_frame: &PyGeoidReferenceFrame) -> PyResult<()> {
        self.inner
            .check_frame_compatibility(&coordinate_frame.0)
            .map_err(geoid_lookup_error)
    }

    fn sample_m(&self, row: usize, col: usize) -> Option<f64> {
        self.inner.sample_m(row, col)
    }

    fn is_nodata(&self, row: usize, col: usize) -> bool {
        self.inner.is_nodata(row, col)
    }

    #[getter]
    fn lat_min_deg(&self) -> f64 {
        self.inner.lat_min_deg()
    }

    #[getter]
    fn lon_min_deg(&self) -> f64 {
        self.inner.lon_min_deg()
    }

    #[getter]
    fn dlat_deg(&self) -> f64 {
        self.inner.dlat_deg()
    }

    #[getter]
    fn dlon_deg(&self) -> f64 {
        self.inner.dlon_deg()
    }

    #[getter]
    fn n_lat(&self) -> usize {
        self.inner.n_lat()
    }

    #[getter]
    fn n_lon(&self) -> usize {
        self.inner.n_lon()
    }

    #[getter]
    fn has_nodata(&self) -> bool {
        self.inner.has_nodata()
    }

    #[getter]
    fn nodata_count(&self) -> usize {
        self.inner.nodata_count()
    }

    #[getter]
    fn node_lat_min_deg(&self) -> f64 {
        self.inner.node_lat_min_deg()
    }

    #[getter]
    fn node_lat_max_deg(&self) -> f64 {
        self.inner.node_lat_max_deg()
    }

    #[getter]
    fn node_lon_min_deg(&self) -> f64 {
        self.inner.node_lon_min_deg()
    }

    #[getter]
    fn node_lon_max_deg(&self) -> f64 {
        self.inner.node_lon_max_deg()
    }
    fn undulation_biquadratic_deg(&self, lat_deg: f64, lon_deg: f64) -> PyResult<f64> {
        self.inner
            .undulation_biquadratic_deg(lat_deg, lon_deg)
            .map_err(geoid_lookup_error)
    }
    fn undulation_ngs_intg_deg(&self, lat_deg: f64, lon_deg: f64) -> PyResult<f64> {
        self.inner
            .undulation_ngs_intg_deg(lat_deg, lon_deg)
            .map_err(geoid_lookup_error)
    }

    #[pyo3(signature = (lat_deg, lon_deg, method=PyGeoidInterpolation::BILINEAR))]
    fn undulation_checked_deg(
        &self,
        lat_deg: f64,
        lon_deg: f64,
        method: PyGeoidInterpolation,
    ) -> PyResult<f64> {
        self.inner
            .undulation_checked_deg(lat_deg, lon_deg, method.into())
            .map_err(geoid_lookup_error)
    }

    #[pyo3(signature = (lat_deg, lon_deg, method=PyGeoidInterpolation::BILINEAR))]
    fn undulation_or_gap_deg(
        &self,
        lat_deg: f64,
        lon_deg: f64,
        method: PyGeoidInterpolation,
    ) -> PyResult<Option<f64>> {
        self.inner
            .undulation_or_gap_deg(lat_deg, lon_deg, method.into())
            .map_err(geoid_lookup_error)
    }

    #[pyo3(signature = (ellipsoidal_height_m, lat_deg, lon_deg, coordinate_frame, method=PyGeoidInterpolation::BILINEAR))]
    fn orthometric_height_checked_deg(
        &self,
        ellipsoidal_height_m: f64,
        lat_deg: f64,
        lon_deg: f64,
        coordinate_frame: &PyGeoidReferenceFrame,
        method: PyGeoidInterpolation,
    ) -> PyResult<f64> {
        self.inner
            .orthometric_height_checked_deg(
                ellipsoidal_height_m,
                lat_deg,
                lon_deg,
                &coordinate_frame.0,
                method.into(),
            )
            .map_err(geoid_lookup_error)
    }

    #[pyo3(signature = (ellipsoidal_height_m, lat_deg, lon_deg, coordinate_frame, method=PyGeoidInterpolation::BILINEAR))]
    fn orthometric_height_or_gap_deg(
        &self,
        ellipsoidal_height_m: f64,
        lat_deg: f64,
        lon_deg: f64,
        coordinate_frame: &PyGeoidReferenceFrame,
        method: PyGeoidInterpolation,
    ) -> PyResult<Option<f64>> {
        self.inner
            .orthometric_height_or_gap_deg(
                ellipsoidal_height_m,
                lat_deg,
                lon_deg,
                &coordinate_frame.0,
                method.into(),
            )
            .map_err(geoid_lookup_error)
    }

    #[pyo3(signature = (orthometric_height_m, lat_deg, lon_deg, coordinate_frame, method=PyGeoidInterpolation::BILINEAR))]
    fn ellipsoidal_height_checked_deg(
        &self,
        orthometric_height_m: f64,
        lat_deg: f64,
        lon_deg: f64,
        coordinate_frame: &PyGeoidReferenceFrame,
        method: PyGeoidInterpolation,
    ) -> PyResult<f64> {
        self.inner
            .ellipsoidal_height_checked_deg(
                orthometric_height_m,
                lat_deg,
                lon_deg,
                &coordinate_frame.0,
                method.into(),
            )
            .map_err(geoid_lookup_error)
    }

    #[pyo3(signature = (orthometric_height_m, lat_deg, lon_deg, coordinate_frame, method=PyGeoidInterpolation::BILINEAR))]
    fn ellipsoidal_height_or_gap_deg(
        &self,
        orthometric_height_m: f64,
        lat_deg: f64,
        lon_deg: f64,
        coordinate_frame: &PyGeoidReferenceFrame,
        method: PyGeoidInterpolation,
    ) -> PyResult<Option<f64>> {
        self.inner
            .ellipsoidal_height_or_gap_deg(
                orthometric_height_m,
                lat_deg,
                lon_deg,
                &coordinate_frame.0,
                method.into(),
            )
            .map_err(geoid_lookup_error)
    }
    fn undulation_biquadratic_rad(&self, lat_rad: f64, lon_rad: f64) -> PyResult<f64> {
        self.inner
            .undulation_biquadratic_rad(lat_rad, lon_rad)
            .map_err(geoid_lookup_error)
    }
    fn undulation_ngs_intg_rad(&self, lat_rad: f64, lon_rad: f64) -> PyResult<f64> {
        self.inner
            .undulation_ngs_intg_rad(lat_rad, lon_rad)
            .map_err(geoid_lookup_error)
    }

    #[pyo3(signature = (lat_rad, lon_rad, method=PyGeoidInterpolation::BILINEAR))]
    fn undulation_checked_rad(
        &self,
        lat_rad: f64,
        lon_rad: f64,
        method: PyGeoidInterpolation,
    ) -> PyResult<f64> {
        self.inner
            .undulation_checked_rad(lat_rad, lon_rad, method.into())
            .map_err(geoid_lookup_error)
    }

    #[pyo3(signature = (lat_rad, lon_rad, method=PyGeoidInterpolation::BILINEAR))]
    fn undulation_or_gap_rad(
        &self,
        lat_rad: f64,
        lon_rad: f64,
        method: PyGeoidInterpolation,
    ) -> PyResult<Option<f64>> {
        self.inner
            .undulation_or_gap_rad(lat_rad, lon_rad, method.into())
            .map_err(geoid_lookup_error)
    }

    #[pyo3(signature = (ellipsoidal_height_m, lat_rad, lon_rad, coordinate_frame, method=PyGeoidInterpolation::BILINEAR))]
    fn orthometric_height_checked_rad(
        &self,
        ellipsoidal_height_m: f64,
        lat_rad: f64,
        lon_rad: f64,
        coordinate_frame: &PyGeoidReferenceFrame,
        method: PyGeoidInterpolation,
    ) -> PyResult<f64> {
        self.inner
            .orthometric_height_checked_rad(
                ellipsoidal_height_m,
                lat_rad,
                lon_rad,
                &coordinate_frame.0,
                method.into(),
            )
            .map_err(geoid_lookup_error)
    }

    #[pyo3(signature = (ellipsoidal_height_m, lat_rad, lon_rad, coordinate_frame, method=PyGeoidInterpolation::BILINEAR))]
    fn orthometric_height_or_gap_rad(
        &self,
        ellipsoidal_height_m: f64,
        lat_rad: f64,
        lon_rad: f64,
        coordinate_frame: &PyGeoidReferenceFrame,
        method: PyGeoidInterpolation,
    ) -> PyResult<Option<f64>> {
        self.inner
            .orthometric_height_or_gap_rad(
                ellipsoidal_height_m,
                lat_rad,
                lon_rad,
                &coordinate_frame.0,
                method.into(),
            )
            .map_err(geoid_lookup_error)
    }

    #[pyo3(signature = (orthometric_height_m, lat_rad, lon_rad, coordinate_frame, method=PyGeoidInterpolation::BILINEAR))]
    fn ellipsoidal_height_checked_rad(
        &self,
        orthometric_height_m: f64,
        lat_rad: f64,
        lon_rad: f64,
        coordinate_frame: &PyGeoidReferenceFrame,
        method: PyGeoidInterpolation,
    ) -> PyResult<f64> {
        self.inner
            .ellipsoidal_height_checked_rad(
                orthometric_height_m,
                lat_rad,
                lon_rad,
                &coordinate_frame.0,
                method.into(),
            )
            .map_err(geoid_lookup_error)
    }

    #[pyo3(signature = (orthometric_height_m, lat_rad, lon_rad, coordinate_frame, method=PyGeoidInterpolation::BILINEAR))]
    fn ellipsoidal_height_or_gap_rad(
        &self,
        orthometric_height_m: f64,
        lat_rad: f64,
        lon_rad: f64,
        coordinate_frame: &PyGeoidReferenceFrame,
        method: PyGeoidInterpolation,
    ) -> PyResult<Option<f64>> {
        self.inner
            .ellipsoidal_height_or_gap_rad(
                orthometric_height_m,
                lat_rad,
                lon_rad,
                &coordinate_frame.0,
                method.into(),
            )
            .map_err(geoid_lookup_error)
    }

    fn __repr__(&self) -> String {
        "GeoidGrid(...)".to_string()
    }
}

/// Geoid undulation `N` (metres above the WGS84 ellipsoid) at a geodetic
/// position in radians, from the embedded EGM96 1-degree grid, as
/// [`egm96_undulation`].
#[pyfunction]
#[pyo3(signature = (lat_rad, lon_rad))]
fn geoid_undulation(lat_rad: f64, lon_rad: f64) -> f64 {
    core_geoid_undulation(lat_rad, lon_rad)
}

/// Batch geoid undulations for `(lat_rad, lon_rad)` rows from the embedded
/// EGM96 1-degree grid.
#[pyfunction]
fn geoid_undulations_rad<'py>(
    py: Python<'py>,
    points_rad: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let points = points2_from_array("points_rad", &points_rad)?;
    Ok(PyArray1::from_vec(py, core_geoid_undulations_rad(&points)))
}

/// Batch geoid undulations for `(lat_deg, lon_deg)` rows from the embedded
/// EGM96 1-degree grid.
#[pyfunction]
fn geoid_undulations_deg<'py>(
    py: Python<'py>,
    points_deg: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let points = points2_from_array("points_deg", &points_deg)?;
    Ok(PyArray1::from_vec(py, core_geoid_undulations_deg(&points)))
}

/// Orthometric height `H = h - N` (metres above mean sea level) from an
/// ellipsoidal height and a geodetic position in radians, using the embedded
/// EGM96 1-degree grid.
#[pyfunction]
#[pyo3(signature = (ellipsoidal_height_m, lat_rad, lon_rad))]
fn orthometric_height_m(ellipsoidal_height_m: f64, lat_rad: f64, lon_rad: f64) -> f64 {
    core_orthometric_height_m(ellipsoidal_height_m, lat_rad, lon_rad)
}

/// Ellipsoidal height `h = H + N` (metres above the WGS84 ellipsoid) from an
/// orthometric height and a geodetic position in radians, using the embedded
/// EGM96 1-degree grid.
#[pyfunction]
#[pyo3(signature = (orthometric_height_m, lat_rad, lon_rad))]
fn ellipsoidal_height_m(orthometric_height_m: f64, lat_rad: f64, lon_rad: f64) -> f64 {
    core_ellipsoidal_height_m(orthometric_height_m, lat_rad, lon_rad)
}

/// Geoid undulation `N` (metres above the WGS84 ellipsoid) at a geodetic
/// position in radians, from the built-in 30-degree grid. It is up to 78 m
/// from [`geoid_undulation`].
#[pyfunction]
#[pyo3(signature = (lat_rad, lon_rad))]
fn coarse_geoid_undulation(lat_rad: f64, lon_rad: f64) -> f64 {
    core_coarse_geoid_undulation(lat_rad, lon_rad)
}

/// Batch geoid undulations for `(lat_rad, lon_rad)` rows from the built-in
/// 30-degree grid.
#[pyfunction]
fn coarse_geoid_undulations_rad<'py>(
    py: Python<'py>,
    points_rad: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let points = points2_from_array("points_rad", &points_rad)?;
    Ok(PyArray1::from_vec(
        py,
        core_coarse_geoid_undulations_rad(&points),
    ))
}

/// Batch geoid undulations for `(lat_deg, lon_deg)` rows from the built-in
/// 30-degree grid.
#[pyfunction]
fn coarse_geoid_undulations_deg<'py>(
    py: Python<'py>,
    points_deg: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let points = points2_from_array("points_deg", &points_deg)?;
    Ok(PyArray1::from_vec(
        py,
        core_coarse_geoid_undulations_deg(&points),
    ))
}

/// Orthometric height `H = h - N` (metres above mean sea level) from an
/// ellipsoidal height and a geodetic position in radians, using the built-in
/// 30-degree grid.
#[pyfunction]
#[pyo3(signature = (ellipsoidal_height_m, lat_rad, lon_rad))]
fn coarse_orthometric_height_m(ellipsoidal_height_m: f64, lat_rad: f64, lon_rad: f64) -> f64 {
    core_coarse_orthometric_height_m(ellipsoidal_height_m, lat_rad, lon_rad)
}

/// Ellipsoidal height `h = H + N` (metres above the WGS84 ellipsoid) from an
/// orthometric height and a geodetic position in radians, using the built-in
/// 30-degree grid.
#[pyfunction]
#[pyo3(signature = (orthometric_height_m, lat_rad, lon_rad))]
fn coarse_ellipsoidal_height_m(orthometric_height_m: f64, lat_rad: f64, lon_rad: f64) -> f64 {
    core_coarse_ellipsoidal_height_m(orthometric_height_m, lat_rad, lon_rad)
}

/// Geoid undulation `N` (metres above the WGS84 ellipsoid) at a geodetic
/// position in radians, from the embedded GENUINE EGM96 1-degree global grid.
///
/// Latitude positive north, longitude positive east, both radians. The
/// bilinear lookup tracks the full 15-arcminute EGM96 grid to ~0.4 m RMS.
/// [`geoid_undulation`] gives the same value.
#[pyfunction]
#[pyo3(signature = (lat_rad, lon_rad))]
fn egm96_undulation(lat_rad: f64, lon_rad: f64) -> f64 {
    core_egm96_undulation(lat_rad, lon_rad)
}

/// Batch EGM96 undulations for `(lat_rad, lon_rad)` rows.
#[pyfunction]
fn egm96_undulations_rad<'py>(
    py: Python<'py>,
    points_rad: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let points = points2_from_array("points_rad", &points_rad)?;
    Ok(PyArray1::from_vec(py, core_egm96_undulations_rad(&points)))
}

/// Batch EGM96 undulations for `(lat_deg, lon_deg)` rows.
#[pyfunction]
fn egm96_undulations_deg<'py>(
    py: Python<'py>,
    points_deg: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let points = points2_from_array("points_deg", &points_deg)?;
    Ok(PyArray1::from_vec(py, core_egm96_undulations_deg(&points)))
}

/// Orthometric height `H = h - N` (metres above mean sea level) from an
/// ellipsoidal height and a geodetic position in radians, using the embedded
/// genuine EGM96 1-degree model.
#[pyfunction]
#[pyo3(signature = (ellipsoidal_height_m, lat_rad, lon_rad))]
fn egm96_orthometric_height_m(ellipsoidal_height_m: f64, lat_rad: f64, lon_rad: f64) -> f64 {
    core_egm96_orthometric_height_m(ellipsoidal_height_m, lat_rad, lon_rad)
}

/// Ellipsoidal height `h = H + N` (metres above the WGS84 ellipsoid) from an
/// orthometric height and a geodetic position in radians, using the embedded
/// genuine EGM96 1-degree model.
#[pyfunction]
#[pyo3(signature = (orthometric_height_m, lat_rad, lon_rad))]
fn egm96_ellipsoidal_height_m(orthometric_height_m: f64, lat_rad: f64, lon_rad: f64) -> f64 {
    core_egm96_ellipsoidal_height_m(orthometric_height_m, lat_rad, lon_rad)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEgm2008GridSpacing>()?;
    m.add_class::<PyProjVgridshiftArithmetic>()?;
    m.add_class::<PyEgm2008RasterWindow>()?;
    m.add_class::<PyGeoidGrid>()?;
    m.add_function(wrap_pyfunction!(geoid_undulation, m)?)?;
    m.add_function(wrap_pyfunction!(geoid_undulations_rad, m)?)?;
    m.add_function(wrap_pyfunction!(geoid_undulations_deg, m)?)?;
    m.add_function(wrap_pyfunction!(orthometric_height_m, m)?)?;
    m.add_function(wrap_pyfunction!(ellipsoidal_height_m, m)?)?;
    m.add_function(wrap_pyfunction!(coarse_geoid_undulation, m)?)?;
    m.add_function(wrap_pyfunction!(coarse_geoid_undulations_rad, m)?)?;
    m.add_function(wrap_pyfunction!(coarse_geoid_undulations_deg, m)?)?;
    m.add_function(wrap_pyfunction!(coarse_orthometric_height_m, m)?)?;
    m.add_function(wrap_pyfunction!(coarse_ellipsoidal_height_m, m)?)?;
    m.add_function(wrap_pyfunction!(egm96_undulation, m)?)?;
    m.add_function(wrap_pyfunction!(egm96_undulations_rad, m)?)?;
    m.add_function(wrap_pyfunction!(egm96_undulations_deg, m)?)?;
    m.add_function(wrap_pyfunction!(egm96_orthometric_height_m, m)?)?;
    m.add_function(wrap_pyfunction!(egm96_ellipsoidal_height_m, m)?)?;
    m.add_class::<PyGeoidInterpolation>()?;
    m.add_class::<PyGeoidLengthUnit>()?;
    m.add_class::<PyGridRegistration>()?;
    m.add_class::<PyGridRowOrder>()?;
    m.add_class::<PyGeoidReferenceFrame>()?;
    m.add_class::<PyGeoidVerticalDatum>()?;
    m.add_class::<PyGeoidReference>()?;
    m.add_class::<PyGeoidGridSpec>()?;
    m.add("GeoidLookupError", m.py().get_type::<GeoidLookupError>())?;
    Ok(())
}

#[pyclass(module = "sidereon._sidereon", name = "GeoidInterpolation", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyGeoidInterpolation {
    BILINEAR,
    BILINEAR_PROJ_FUSED,
    NGS_BIQUADRATIC,
    NGS_INTG_SPLINE,
}

#[pymethods]
impl PyGeoidInterpolation {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyGeoidInterpolation> for GeoidInterpolation {
    fn from(value: PyGeoidInterpolation) -> Self {
        match value {
            PyGeoidInterpolation::BILINEAR => Self::Bilinear,
            PyGeoidInterpolation::BILINEAR_PROJ_FUSED => Self::BilinearProjFused,
            PyGeoidInterpolation::NGS_BIQUADRATIC => Self::NgsBiquadratic,
            PyGeoidInterpolation::NGS_INTG_SPLINE => Self::NgsIntgSpline,
        }
    }
}

impl TryFrom<GeoidInterpolation> for PyGeoidInterpolation {
    type Error = PyErr;

    fn try_from(value: GeoidInterpolation) -> PyResult<Self> {
        match value {
            GeoidInterpolation::Bilinear => Ok(Self::BILINEAR),
            GeoidInterpolation::BilinearProjFused => Ok(Self::BILINEAR_PROJ_FUSED),
            GeoidInterpolation::NgsBiquadratic => Ok(Self::NGS_BIQUADRATIC),
            GeoidInterpolation::NgsIntgSpline => Ok(Self::NGS_INTG_SPLINE),
            _ => Err(PyValueError::new_err(format!(
                "unsupported GeoidInterpolation {value:?}"
            ))),
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "GeoidLengthUnit", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyGeoidLengthUnit {
    METERS,
    MILLIMETERS,
    CENTIMETERS,
    FEET,
    US_SURVEY_FEET,
}

#[pymethods]
impl PyGeoidLengthUnit {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

crate::engine_default!(PyGeoidLengthUnit: sidereon_core::geoid::GeoidLengthUnit = sidereon_core::geoid::GeoidLengthUnit::default(), [METERS, MILLIMETERS, CENTIMETERS, FEET, US_SURVEY_FEET]);

impl From<PyGeoidLengthUnit> for GeoidLengthUnit {
    fn from(value: PyGeoidLengthUnit) -> Self {
        match value {
            PyGeoidLengthUnit::METERS => Self::Meters,
            PyGeoidLengthUnit::MILLIMETERS => Self::Millimeters,
            PyGeoidLengthUnit::CENTIMETERS => Self::Centimeters,
            PyGeoidLengthUnit::FEET => Self::Feet,
            PyGeoidLengthUnit::US_SURVEY_FEET => Self::UsSurveyFeet,
        }
    }
}

impl TryFrom<GeoidLengthUnit> for PyGeoidLengthUnit {
    type Error = PyErr;

    fn try_from(value: GeoidLengthUnit) -> PyResult<Self> {
        match value {
            GeoidLengthUnit::Meters => Ok(Self::METERS),
            GeoidLengthUnit::Millimeters => Ok(Self::MILLIMETERS),
            GeoidLengthUnit::Centimeters => Ok(Self::CENTIMETERS),
            GeoidLengthUnit::Feet => Ok(Self::FEET),
            GeoidLengthUnit::UsSurveyFeet => Ok(Self::US_SURVEY_FEET),
            _ => Err(PyValueError::new_err(format!(
                "unsupported GeoidLengthUnit {value:?}"
            ))),
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "GridRegistration", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyGridRegistration {
    NODE_CENTERED,
    CELL_CENTERED,
}

#[pymethods]
impl PyGridRegistration {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

crate::engine_default!(PyGridRegistration: sidereon_core::geoid::GridRegistration = sidereon_core::geoid::GridRegistration::default(), [NODE_CENTERED, CELL_CENTERED]);

impl From<PyGridRegistration> for GridRegistration {
    fn from(value: PyGridRegistration) -> Self {
        match value {
            PyGridRegistration::NODE_CENTERED => Self::NodeCentered,
            PyGridRegistration::CELL_CENTERED => Self::CellCentered,
        }
    }
}

impl TryFrom<GridRegistration> for PyGridRegistration {
    type Error = PyErr;

    fn try_from(value: GridRegistration) -> PyResult<Self> {
        match value {
            GridRegistration::NodeCentered => Ok(Self::NODE_CENTERED),
            GridRegistration::CellCentered => Ok(Self::CELL_CENTERED),
            _ => Err(PyValueError::new_err(format!(
                "unsupported GridRegistration {value:?}"
            ))),
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "GridRowOrder", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyGridRowOrder {
    SOUTH_TO_NORTH,
    NORTH_TO_SOUTH,
}

#[pymethods]
impl PyGridRowOrder {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

crate::engine_default!(PyGridRowOrder: sidereon_core::geoid::GridRowOrder = sidereon_core::geoid::GridRowOrder::default(), [SOUTH_TO_NORTH, NORTH_TO_SOUTH]);

impl From<PyGridRowOrder> for GridRowOrder {
    fn from(value: PyGridRowOrder) -> Self {
        match value {
            PyGridRowOrder::SOUTH_TO_NORTH => Self::SouthToNorth,
            PyGridRowOrder::NORTH_TO_SOUTH => Self::NorthToSouth,
        }
    }
}

impl TryFrom<GridRowOrder> for PyGridRowOrder {
    type Error = PyErr;

    fn try_from(value: GridRowOrder) -> PyResult<Self> {
        match value {
            GridRowOrder::SouthToNorth => Ok(Self::SOUTH_TO_NORTH),
            GridRowOrder::NorthToSouth => Ok(Self::NORTH_TO_SOUTH),
            _ => Err(PyValueError::new_err(format!(
                "unsupported GridRowOrder {value:?}"
            ))),
        }
    }
}

/// A recognized grid metadata label or a name supplied by the source.
#[pyclass(
    module = "sidereon._sidereon",
    name = "GeoidReferenceFrame",
    frozen,
    eq
)]
#[derive(Clone, PartialEq, Eq)]
struct PyGeoidReferenceFrame(GeoidReferenceFrame);

#[pymethods]
impl PyGeoidReferenceFrame {
    #[new]
    fn new(label: &str) -> Self {
        Self(GeoidReferenceFrame::parse_label(label))
    }

    #[staticmethod]
    fn parse_label(label: &str) -> Self {
        Self::new(label)
    }

    #[getter]
    fn label(&self) -> String {
        self.0.to_string()
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }
}

/// A recognized grid metadata label or a name supplied by the source.
#[pyclass(module = "sidereon._sidereon", name = "GeoidVerticalDatum", frozen, eq)]
#[derive(Clone, PartialEq, Eq)]
struct PyGeoidVerticalDatum(VerticalDatum);

#[pymethods]
impl PyGeoidVerticalDatum {
    #[new]
    fn new(label: &str) -> Self {
        Self(VerticalDatum::parse_label(label))
    }

    #[staticmethod]
    fn parse_label(label: &str) -> Self {
        Self::new(label)
    }

    #[getter]
    fn label(&self) -> String {
        self.0.to_string()
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }
}

create_exception!(
    _sidereon,
    GeoidLookupError,
    PyValueError,
    "A checked geoid lookup failed."
);

fn geoid_lookup_error(error: CoreGeoidLookupError) -> PyErr {
    use CoreGeoidLookupError as Core;
    let exception = GeoidLookupError::new_err(error.to_string());
    match error {
        Core::NonFiniteCoordinate { field } => {
            crate::binding_error(exception, "non_finite_coordinate", |detail| {
                detail.set_item("field", field)
            })
        }
        Core::CoordinateOutsideGrid { field } => {
            crate::binding_error(exception, "coordinate_outside_grid", |detail| {
                detail.set_item("field", field)
            })
        }
        Core::NoData => crate::binding_error(exception, "no_data", |_| Ok(())),
        Core::InsufficientGridSize {
            min_rows,
            min_cols,
            rows,
            cols,
        } => crate::binding_error(exception, "insufficient_grid_size", |detail| {
            detail.set_item("min_rows", min_rows)?;
            detail.set_item("min_cols", min_cols)?;
            detail.set_item("rows", rows)?;
            detail.set_item("cols", cols)
        }),
        Core::ReferenceFrameMismatch {
            grid_frame,
            coordinate_frame,
        } => crate::binding_error(exception, "reference_frame_mismatch", |detail| {
            detail.set_item("grid_frame", grid_frame.to_string())?;
            detail.set_item("coordinate_frame", coordinate_frame.to_string())
        }),
        Core::UnspecifiedGridFrame { coordinate_frame } => {
            crate::binding_error(exception, "unspecified_grid_frame", |detail| {
                detail.set_item("coordinate_frame", coordinate_frame.to_string())
            })
        }
        _ => exception,
    }
}

/// Datum, horizontal frame and metadata associated with undulation samples.
#[pyclass(module = "sidereon._sidereon", name = "GeoidReference", frozen, eq)]
#[derive(Clone, PartialEq, Eq)]
struct PyGeoidReference(GeoidReference);

#[pymethods]
impl PyGeoidReference {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (reference_frame, vertical_datum, *, model_name=None, model_year=None, reference_ellipsoid=None, tide_system=None, epsg_code=None, prescribed_interpolation=None))]
    fn new(
        reference_frame: &PyGeoidReferenceFrame,
        vertical_datum: &PyGeoidVerticalDatum,
        model_name: Option<String>,
        model_year: Option<String>,
        reference_ellipsoid: Option<String>,
        tide_system: Option<String>,
        epsg_code: Option<String>,
        prescribed_interpolation: Option<PyGeoidInterpolation>,
    ) -> Self {
        let mut reference =
            GeoidReference::new(reference_frame.0.clone(), vertical_datum.0.clone());
        reference.model_name = model_name;
        reference.model_year = model_year;
        reference.reference_ellipsoid = reference_ellipsoid;
        reference.tide_system = tide_system;
        reference.epsg_code = epsg_code;
        reference.prescribed_interpolation = prescribed_interpolation.map(Into::into);
        Self(reference)
    }

    #[getter]
    fn reference_frame(&self) -> PyGeoidReferenceFrame {
        PyGeoidReferenceFrame(self.0.reference_frame.clone())
    }

    #[getter]
    fn vertical_datum(&self) -> PyGeoidVerticalDatum {
        PyGeoidVerticalDatum(self.0.vertical_datum.clone())
    }

    #[getter]
    fn prescribed_interpolation(&self) -> PyResult<Option<PyGeoidInterpolation>> {
        self.0
            .prescribed_interpolation
            .map(TryInto::try_into)
            .transpose()
    }

    #[getter]
    fn model_name(&self) -> Option<&str> {
        self.0.model_name.as_deref()
    }

    #[getter]
    fn model_year(&self) -> Option<&str> {
        self.0.model_year.as_deref()
    }

    #[getter]
    fn reference_ellipsoid(&self) -> Option<&str> {
        self.0.reference_ellipsoid.as_deref()
    }

    #[getter]
    fn tide_system(&self) -> Option<&str> {
        self.0.tide_system.as_deref()
    }

    #[getter]
    fn epsg_code(&self) -> Option<&str> {
        self.0.epsg_code.as_deref()
    }

    #[staticmethod]
    fn unspecified() -> Self {
        Self(GeoidReference::unspecified())
    }

    #[staticmethod]
    fn egm96() -> Self {
        Self(GeoidReference::egm96())
    }

    #[staticmethod]
    fn egm2008() -> Self {
        Self(GeoidReference::egm2008())
    }

    #[staticmethod]
    fn geoid18_conus() -> Self {
        Self(GeoidReference::geoid18_conus())
    }

    #[staticmethod]
    fn geoid18_prvi() -> Self {
        Self(GeoidReference::geoid18_prvi())
    }

    #[staticmethod]
    fn geoid12b_conus() -> Self {
        Self(GeoidReference::geoid12b_conus())
    }

    #[staticmethod]
    fn geoid12b_alaska() -> Self {
        Self(GeoidReference::geoid12b_alaska())
    }

    #[staticmethod]
    fn geoid12b_hawaii() -> Self {
        Self(GeoidReference::geoid12b_hawaii())
    }

    #[staticmethod]
    fn geoid12b_samoa() -> Self {
        Self(GeoidReference::geoid12b_samoa())
    }

    #[staticmethod]
    fn geoid12b_guam() -> Self {
        Self(GeoidReference::geoid12b_guam())
    }
}

/// Layout and reference information for caller-supplied geoid samples.
#[pyclass(module = "sidereon._sidereon", name = "GeoidGridSpec", frozen)]
struct PyGeoidGridSpec(GeoidGridSpec);

#[pymethods]
impl PyGeoidGridSpec {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (lat_min_deg, lon_min_deg, dlat_deg, dlon_deg, n_lat, n_lon, *, registration=PyGridRegistration::default(), row_order=PyGridRowOrder::default(), unit=PyGeoidLengthUnit::default(), reference=None))]
    fn new(
        lat_min_deg: f64,
        lon_min_deg: f64,
        dlat_deg: f64,
        dlon_deg: f64,
        n_lat: usize,
        n_lon: usize,
        registration: PyGridRegistration,
        row_order: PyGridRowOrder,
        unit: PyGeoidLengthUnit,
        reference: Option<&PyGeoidReference>,
    ) -> Self {
        let mut spec =
            GeoidGridSpec::new(lat_min_deg, lon_min_deg, dlat_deg, dlon_deg, n_lat, n_lon)
                .with_registration(registration.into())
                .with_row_order(row_order.into())
                .with_unit(unit.into());
        if let Some(reference) = reference {
            spec = spec.with_reference(reference.0.clone());
        }
        Self(spec)
    }

    #[getter]
    fn lat_min_deg(&self) -> f64 {
        self.0.lat_min_deg
    }

    #[getter]
    fn lon_min_deg(&self) -> f64 {
        self.0.lon_min_deg
    }

    #[getter]
    fn dlat_deg(&self) -> f64 {
        self.0.dlat_deg
    }

    #[getter]
    fn dlon_deg(&self) -> f64 {
        self.0.dlon_deg
    }

    #[getter]
    fn n_lat(&self) -> usize {
        self.0.n_lat
    }

    #[getter]
    fn n_lon(&self) -> usize {
        self.0.n_lon
    }

    #[getter]
    fn registration(&self) -> PyResult<PyGridRegistration> {
        self.0.registration.try_into()
    }

    #[getter]
    fn row_order(&self) -> PyResult<PyGridRowOrder> {
        self.0.row_order.try_into()
    }

    #[getter]
    fn unit(&self) -> PyResult<PyGeoidLengthUnit> {
        self.0.unit.try_into()
    }

    #[getter]
    fn reference(&self) -> PyGeoidReference {
        PyGeoidReference(self.0.reference.clone())
    }
}

impl PyGeoidGrid {
    fn from_grid(result: Result<GeoidGrid, GeoidError>) -> PyResult<Self> {
        result.map(|inner| Self { inner }).map_err(to_geoid_err)
    }
}
