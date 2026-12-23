//! WGS84 geodesic direct and inverse binding.
//!
//! Thin marshaling over `sidereon_core::geodesic`: inputs and outputs are
//! degree angles plus metre distances, and the Karney solver stays wholly in
//! the core.

use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::geodesic::{
    geodesic_direct as core_geodesic_direct, geodesic_inverse as core_geodesic_inverse,
    GeodesicDirectResult, GeodesicEllipsoid, GeodesicInverseResult, GeodesicPolygon,
    GeodesicPolygonOptions, GeodesicPolygonResult, GeodesicPolygonWithHolesResult,
};

use crate::GeodesicError;

fn to_geodesic_err<E: std::fmt::Display>(err: E) -> PyErr {
    GeodesicError::new_err(err.to_string())
}

/// Solve the WGS84 inverse geodesic problem.
///
/// Inputs are point 1 latitude and longitude followed by point 2 latitude and
/// longitude, all degrees. Returns `(distance_m, azimuth1_deg, azimuth2_deg)`.
/// Raises `GeodesicError` when an input is non-finite or a latitude is outside
/// `[-90, 90]` degrees.
#[pyfunction]
fn geodesic_inverse(
    lat1_deg: f64,
    lon1_deg: f64,
    lat2_deg: f64,
    lon2_deg: f64,
) -> PyResult<(f64, f64, f64)> {
    core_geodesic_inverse(lat1_deg, lon1_deg, lat2_deg, lon2_deg).map_err(to_geodesic_err)
}

/// Solve the WGS84 direct geodesic problem.
///
/// Inputs are point 1 latitude, longitude, forward azimuth, and geodesic
/// distance. Angles are degrees and distance is metres. Returns
/// `(lat2_deg, lon2_deg, azimuth2_deg)`. Raises `GeodesicError` when an input is
/// non-finite or latitude is outside `[-90, 90]` degrees.
#[pyfunction]
fn geodesic_direct(
    lat1_deg: f64,
    lon1_deg: f64,
    azi1_deg: f64,
    s12_m: f64,
) -> PyResult<(f64, f64, f64)> {
    core_geodesic_direct(lat1_deg, lon1_deg, azi1_deg, s12_m).map_err(to_geodesic_err)
}

/// Direct geodesic with auxiliary arc, reduced length and both geodesic scales.
#[pyclass(
    module = "sidereon._sidereon",
    name = "GeodesicDirectResult",
    frozen,
    get_all
)]
struct PyGeodesicDirectResult {
    lat2_deg: f64,
    lon2_deg: f64,
    azi2_deg: f64,
    s12_m: f64,
    a12_deg: f64,
    m12_m: f64,
    scale12: f64,
    scale21: f64,
}

impl From<GeodesicDirectResult> for PyGeodesicDirectResult {
    fn from(result: GeodesicDirectResult) -> Self {
        Self {
            lat2_deg: result.lat2_deg,
            lon2_deg: result.lon2_deg,
            azi2_deg: result.azi2_deg,
            s12_m: result.s12_m,
            a12_deg: result.a12_deg,
            m12_m: result.m12_m,
            scale12: result.scale12,
            scale21: result.scale21,
        }
    }
}

/// Solve the WGS84 direct problem with angles in degrees and lengths in metres.
#[pyfunction]
fn geodesic_direct_detailed(
    lat1_deg: f64,
    lon1_deg: f64,
    azi1_deg: f64,
    s12_m: f64,
) -> PyResult<PyGeodesicDirectResult> {
    let result = sidereon::geodesic_direct_detailed(lat1_deg, lon1_deg, azi1_deg, s12_m)
        .map_err(to_geodesic_err)?;
    Ok(result.into())
}

/// Inverse geodesic with auxiliary arc, reduced length and both geodesic scales.
#[pyclass(
    module = "sidereon._sidereon",
    name = "GeodesicInverseResult",
    frozen,
    get_all
)]
struct PyGeodesicInverseResult {
    s12_m: f64,
    azi1_deg: f64,
    azi2_deg: f64,
    a12_deg: f64,
    m12_m: f64,
    scale12: f64,
    scale21: f64,
}

impl From<GeodesicInverseResult> for PyGeodesicInverseResult {
    fn from(result: GeodesicInverseResult) -> Self {
        Self {
            s12_m: result.s12_m,
            azi1_deg: result.azi1_deg,
            azi2_deg: result.azi2_deg,
            a12_deg: result.a12_deg,
            m12_m: result.m12_m,
            scale12: result.scale12,
            scale21: result.scale21,
        }
    }
}

/// Solve the WGS84 inverse problem with angles in degrees and lengths in metres.
#[pyfunction]
fn geodesic_inverse_detailed(
    lat1_deg: f64,
    lon1_deg: f64,
    lat2_deg: f64,
    lon2_deg: f64,
) -> PyResult<PyGeodesicInverseResult> {
    let result = sidereon::geodesic_inverse_detailed(lat1_deg, lon1_deg, lat2_deg, lon2_deg)
        .map_err(to_geodesic_err)?;
    Ok(result.into())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(geodesic_inverse, m)?)?;
    m.add_function(wrap_pyfunction!(geodesic_direct, m)?)?;
    m.add_class::<PyGeodesicDirectResult>()?;
    m.add_function(wrap_pyfunction!(geodesic_direct_detailed, m)?)?;
    m.add_class::<PyGeodesicInverseResult>()?;
    m.add_function(wrap_pyfunction!(geodesic_inverse_detailed, m)?)?;
    m.add_class::<PyGeodesicEllipsoid>()?;
    m.add_class::<PyGeodesicPolygon>()?;
    m.add_class::<PyGeodesicPolygonOptions>()?;
    m.add_class::<PyGeodesicPolygonResult>()?;
    m.add_class::<PyGeodesicPolygonWithHolesResult>()?;
    m.add_function(wrap_pyfunction!(geodesic_polygon_area_perimeter, m)?)?;
    m.add_function(wrap_pyfunction!(geodesic_polyline_length, m)?)?;
    m.add_function(wrap_pyfunction!(
        geodesic_polygon_with_holes_area_perimeter,
        m
    )?)?;
    Ok(())
}

/// A geodesic ellipsoid of revolution.
#[pyclass(module = "sidereon._sidereon", name = "GeodesicEllipsoid", frozen)]
struct PyGeodesicEllipsoid(GeodesicEllipsoid);

#[pymethods]
impl PyGeodesicEllipsoid {
    #[new]
    fn new(equatorial_radius_m: f64, flattening: f64) -> PyResult<Self> {
        GeodesicEllipsoid::new(equatorial_radius_m, flattening)
            .map(Self)
            .map_err(to_geodesic_err)
    }

    #[staticmethod]
    fn wgs84() -> Self {
        Self(GeodesicEllipsoid::wgs84())
    }

    #[staticmethod]
    fn grs80() -> Self {
        Self(GeodesicEllipsoid::grs80())
    }

    #[staticmethod]
    fn sphere(radius_m: f64) -> PyResult<Self> {
        GeodesicEllipsoid::sphere(radius_m)
            .map(Self)
            .map_err(to_geodesic_err)
    }

    #[getter]
    fn equatorial_radius_m(&self) -> f64 {
        self.0.equatorial_radius_m()
    }

    #[getter]
    fn flattening(&self) -> f64 {
        self.0.flattening()
    }

    #[getter]
    fn polar_radius_m(&self) -> f64 {
        self.0.polar_radius_m()
    }

    fn total_area_m2(&self) -> f64 {
        self.0.total_area_m2()
    }

    fn direct(
        &self,
        lat1_deg: f64,
        lon1_deg: f64,
        azi1_deg: f64,
        s12_m: f64,
    ) -> PyResult<PyGeodesicDirectResult> {
        self.0
            .direct(lat1_deg, lon1_deg, azi1_deg, s12_m)
            .map(Into::into)
            .map_err(to_geodesic_err)
    }

    fn inverse(
        &self,
        lat1_deg: f64,
        lon1_deg: f64,
        lat2_deg: f64,
        lon2_deg: f64,
    ) -> PyResult<PyGeodesicInverseResult> {
        self.0
            .inverse(lat1_deg, lon1_deg, lat2_deg, lon2_deg)
            .map(Into::into)
            .map_err(to_geodesic_err)
    }

    fn polygon(&self) -> PyGeodesicPolygon {
        PyGeodesicPolygon(self.0.polygon())
    }

    fn polyline(&self) -> PyGeodesicPolygon {
        PyGeodesicPolygon(self.0.polyline())
    }

    #[pyo3(signature = (vertices_deg, *, options=None))]
    fn polygon_area_perimeter(
        &self,
        vertices_deg: Vec<(f64, f64)>,
        options: Option<&PyGeodesicPolygonOptions>,
    ) -> PyResult<PyGeodesicPolygonResult> {
        self.0
            .polygon_area_perimeter_with(&vertices_deg, polygon_options(options))
            .map(PyGeodesicPolygonResult)
            .map_err(to_geodesic_err)
    }

    fn polyline_length(&self, vertices_deg: Vec<(f64, f64)>) -> PyResult<PyGeodesicPolygonResult> {
        self.0
            .polyline_length(&vertices_deg)
            .map(PyGeodesicPolygonResult)
            .map_err(to_geodesic_err)
    }

    #[pyo3(signature = (exterior_deg, holes_deg, *, options=None))]
    fn polygon_with_holes_area_perimeter(
        &self,
        exterior_deg: Vec<(f64, f64)>,
        holes_deg: Vec<Vec<(f64, f64)>>,
        options: Option<&PyGeodesicPolygonOptions>,
    ) -> PyResult<PyGeodesicPolygonWithHolesResult> {
        let holes = holes_deg.iter().map(Vec::as_slice).collect::<Vec<_>>();
        self.0
            .polygon_with_holes_area_perimeter_with(&exterior_deg, &holes, polygon_options(options))
            .map(PyGeodesicPolygonWithHolesResult)
            .map_err(to_geodesic_err)
    }
}

#[pyclass(module = "sidereon._sidereon", name = "GeodesicPolygonOptions", frozen)]
struct PyGeodesicPolygonOptions(GeodesicPolygonOptions);

#[pymethods]
impl PyGeodesicPolygonOptions {
    #[new]
    #[pyo3(signature = (*, reverse=sidereon_core::geodesic::GeodesicPolygonOptions::default().reverse, signed=sidereon_core::geodesic::GeodesicPolygonOptions::default().signed), text_signature = "(*, reverse=False, signed=True)")]
    fn new(reverse: bool, signed: bool) -> Self {
        Self(GeodesicPolygonOptions::new(reverse, signed))
    }

    #[getter]
    fn reverse(&self) -> bool {
        self.0.reverse
    }

    #[getter]
    fn signed(&self) -> bool {
        self.0.signed
    }
}

fn polygon_options(options: Option<&PyGeodesicPolygonOptions>) -> GeodesicPolygonOptions {
    options.map_or_else(GeodesicPolygonOptions::default, |options| options.0)
}

#[pyclass(module = "sidereon._sidereon", name = "GeodesicPolygonResult", frozen)]
struct PyGeodesicPolygonResult(GeodesicPolygonResult);

#[pymethods]
impl PyGeodesicPolygonResult {
    #[getter]
    fn vertices(&self) -> usize {
        self.0.vertices
    }

    #[getter]
    fn perimeter_m(&self) -> f64 {
        self.0.perimeter_m
    }

    #[getter]
    fn area_m2(&self) -> Option<f64> {
        self.0.area_m2
    }
}

#[pyclass(
    module = "sidereon._sidereon",
    name = "GeodesicPolygonWithHolesResult",
    frozen
)]
struct PyGeodesicPolygonWithHolesResult(GeodesicPolygonWithHolesResult);

#[pymethods]
impl PyGeodesicPolygonWithHolesResult {
    #[getter]
    fn exterior_area_m2(&self) -> f64 {
        self.0.exterior_area_m2
    }

    #[getter]
    fn holes_area_m2(&self) -> f64 {
        self.0.holes_area_m2
    }

    #[getter]
    fn area_m2(&self) -> f64 {
        self.0.area_m2
    }

    #[getter]
    fn perimeter_m(&self) -> f64 {
        self.0.perimeter_m
    }

    #[getter]
    fn hole_count(&self) -> usize {
        self.0.hole_count
    }
}

/// An incremental geodesic polygon or open polyline.
#[pyclass(module = "sidereon._sidereon", name = "GeodesicPolygon")]
struct PyGeodesicPolygon(GeodesicPolygon);

#[pymethods]
impl PyGeodesicPolygon {
    #[new]
    #[pyo3(signature = (ellipsoid=None))]
    fn new(ellipsoid: Option<&PyGeodesicEllipsoid>) -> Self {
        ellipsoid.map_or_else(Self::wgs84, PyGeodesicEllipsoid::polygon)
    }

    #[staticmethod]
    fn wgs84() -> Self {
        Self(GeodesicPolygon::wgs84())
    }

    #[staticmethod]
    #[pyo3(signature = (ellipsoid=None))]
    fn polyline(ellipsoid: Option<&PyGeodesicEllipsoid>) -> Self {
        ellipsoid.map_or_else(Self::wgs84_polyline, PyGeodesicEllipsoid::polyline)
    }

    #[staticmethod]
    fn wgs84_polyline() -> Self {
        Self(GeodesicPolygon::wgs84_polyline())
    }

    fn add_point(&mut self, lat_deg: f64, lon_deg: f64) -> PyResult<()> {
        self.0.add_point(lat_deg, lon_deg).map_err(to_geodesic_err)
    }

    fn add_edge(&mut self, azi_deg: f64, length_m: f64) -> PyResult<()> {
        self.0.add_edge(azi_deg, length_m).map_err(to_geodesic_err)
    }

    #[pyo3(signature = (*, options=None))]
    fn compute(
        &self,
        options: Option<&PyGeodesicPolygonOptions>,
    ) -> PyResult<PyGeodesicPolygonResult> {
        self.0
            .compute_with(polygon_options(options))
            .map(PyGeodesicPolygonResult)
            .map_err(to_geodesic_err)
    }

    #[pyo3(signature = (lat_deg, lon_deg, *, options=None))]
    fn test_point(
        &self,
        lat_deg: f64,
        lon_deg: f64,
        options: Option<&PyGeodesicPolygonOptions>,
    ) -> PyResult<PyGeodesicPolygonResult> {
        self.0
            .test_point_with(lat_deg, lon_deg, polygon_options(options))
            .map(PyGeodesicPolygonResult)
            .map_err(to_geodesic_err)
    }

    #[pyo3(signature = (azi_deg, length_m, *, options=None))]
    fn test_edge(
        &self,
        azi_deg: f64,
        length_m: f64,
        options: Option<&PyGeodesicPolygonOptions>,
    ) -> PyResult<PyGeodesicPolygonResult> {
        self.0
            .test_edge_with(azi_deg, length_m, polygon_options(options))
            .map(PyGeodesicPolygonResult)
            .map_err(to_geodesic_err)
    }

    fn clear(&mut self) {
        self.0.clear();
    }

    #[getter]
    fn count(&self) -> usize {
        self.0.count()
    }

    #[getter]
    fn is_polyline(&self) -> bool {
        self.0.is_polyline()
    }

    #[getter]
    fn ellipsoid(&self) -> PyGeodesicEllipsoid {
        PyGeodesicEllipsoid(self.0.ellipsoid())
    }

    #[getter]
    fn current_point_deg(&self) -> Option<(f64, f64)> {
        self.0.current_point_deg()
    }
}

/// Measure a closed WGS 84 polygon from its latitude/longitude vertices.
#[pyfunction]
#[pyo3(signature = (vertices_deg, *, options=None))]
fn geodesic_polygon_area_perimeter(
    vertices_deg: Vec<(f64, f64)>,
    options: Option<&PyGeodesicPolygonOptions>,
) -> PyResult<PyGeodesicPolygonResult> {
    PyGeodesicEllipsoid::wgs84().polygon_area_perimeter(vertices_deg, options)
}

/// Measure an open polyline on WGS 84.
#[pyfunction]
fn geodesic_polyline_length(vertices_deg: Vec<(f64, f64)>) -> PyResult<PyGeodesicPolygonResult> {
    PyGeodesicEllipsoid::wgs84().polyline_length(vertices_deg)
}

/// Measure a WGS 84 polygon with separate hole rings.
#[pyfunction]
#[pyo3(signature = (exterior_deg, holes_deg, *, options=None))]
fn geodesic_polygon_with_holes_area_perimeter(
    exterior_deg: Vec<(f64, f64)>,
    holes_deg: Vec<Vec<(f64, f64)>>,
    options: Option<&PyGeodesicPolygonOptions>,
) -> PyResult<PyGeodesicPolygonWithHolesResult> {
    PyGeodesicEllipsoid::wgs84().polygon_with_holes_area_perimeter(exterior_deg, holes_deg, options)
}
