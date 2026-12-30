//! A regular grid of vertical electron content from the caller.

use numpy::ndarray::Array3;
use numpy::{IntoPyArray, PyArray1, PyArray3, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::atmosphere::{
    TecGrid, TecGridDelayXyzConversion, TecGridDelayXyzStep, TecGridEpoch, TecGridError,
    TecGridEvalOptions, TecGridShellGeometry, TecGridXyzConversion, TecGridXyzStep,
};

use crate::array_read::ReadArray;
use crate::ionex::{maps_from_array3_with_mask, PyIonexMissingNodePolicy, PyIonexNodeGap};
use crate::{np_array, to_solve_err};

fn to_tec_grid_err(error: TecGridError) -> PyErr {
    match error {
        TecGridError::NodesNotAvailable(_) => to_solve_err(error),
        other => PyValueError::new_err(other.to_string()),
    }
}

/// The grid is read at the instant alone. The day of the year beside it is not used.
fn grid_epoch(unix_nanos: i64) -> TecGridEpoch {
    TecGridEpoch::new(unix_nanos, 0)
}

/// A value read from a `TecGrid`, in TECU or metres.
///
/// `degraded` holds the nodes without a value that `IonexMissingNodePolicy.RENORMALIZE`
/// left out, and is `None` where every node had one.
#[pyclass(
    module = "sidereon._sidereon",
    name = "TecGridValue",
    eq,
    frozen,
    get_all
)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyTecGridValue {
    value: f64,
    degraded: Option<PyIonexNodeGap>,
}

#[pymethods]
impl PyTecGridValue {
    fn __repr__(&self) -> String {
        format!(
            "TecGridValue(value={}, degraded={})",
            self.value,
            if self.degraded.is_some() {
                "IonexNodeGap(...)"
            } else {
                "None"
            }
        )
    }
}

/// The electron content between a satellite and a receiver, in TECU.
///
/// `vertical_tecu` is read from the grid at the pierce point and `slant_tecu` is along the
/// line of sight. `degraded` is as in `TecGridValue`.
#[pyclass(
    module = "sidereon._sidereon",
    name = "TecGridSlantTec",
    eq,
    frozen,
    get_all
)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyTecGridSlantTec {
    vertical_tecu: f64,
    slant_tecu: f64,
    degraded: Option<PyIonexNodeGap>,
}

#[pymethods]
impl PyTecGridSlantTec {
    fn __repr__(&self) -> String {
        format!(
            "TecGridSlantTec(vertical_tecu={}, slant_tecu={}, degraded={})",
            self.vertical_tecu,
            self.slant_tecu,
            if self.degraded.is_some() {
                "IonexNodeGap(...)"
            } else {
                "None"
            }
        )
    }
}

/// Vertical electron content on a regular grid of time, latitude and longitude.
///
/// `epochs_ns` are nanoseconds since 1970-01-01, and every axis has at least two strictly
/// increasing entries. `values` holds TECU in the order epoch, latitude, longitude. `mask`,
/// of the same shape, is `False` for a node without a value.
#[pyclass(module = "sidereon._sidereon", name = "TecGrid", frozen)]
pub struct PyTecGrid {
    inner: TecGrid,
}

/// The options of a line of sight, with the height of the shell also where the pierce point
/// has no coordinates.
fn eval_options(
    unix_nanos: i64,
    frequency_hz: f64,
    min_elevation_rad: f64,
    earth_radius_m: f64,
    shell_height_m: f64,
) -> TecGridEvalOptions {
    let mut options = TecGridEvalOptions::new(grid_epoch(unix_nanos), frequency_hz)
        .with_shell_geometry(TecGridShellGeometry::new(earth_radius_m, shell_height_m));
    options.min_elevation_rad = min_elevation_rad;
    options
}

fn lon_lat_alt(to_geodetic: &Bound<'_, PyAny>, xyz: [f64; 3]) -> PyResult<[f64; 3]> {
    to_geodetic
        .call1((np_array(to_geodetic.py(), &xyz),))?
        .extract()
}

#[pymethods]
impl PyTecGrid {
    #[new]
    #[pyo3(signature = (epochs_ns, latitudes_deg, longitudes_deg, values, mask=None))]
    fn new(
        epochs_ns: Vec<f64>,
        latitudes_deg: Vec<f64>,
        longitudes_deg: Vec<f64>,
        values: PyReadonlyArray3<'_, f64>,
        mask: Option<PyReadonlyArray3<'_, bool>>,
    ) -> PyResult<Self> {
        let shape = values.read_array().dim();
        let axes = (epochs_ns.len(), latitudes_deg.len(), longitudes_deg.len());
        if shape != axes {
            return Err(PyValueError::new_err(format!(
                "values shape {shape:?} does not match the axes {axes:?}"
            )));
        }
        let values = maps_from_array3_with_mask(values, mask)?
            .into_iter()
            .flatten()
            .flatten()
            .collect();
        TecGrid::new(epochs_ns, latitudes_deg, longitudes_deg, values)
            .map(|inner| Self { inner })
            .map_err(to_tec_grid_err)
    }

    /// Nanoseconds since 1970-01-01, as the floating-point numbers the grid is read with.
    #[getter]
    fn epochs_ns<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, self.inner.epochs_ns())
    }

    #[getter]
    fn latitudes_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, self.inner.latitudes_deg())
    }

    #[getter]
    fn longitudes_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, self.inner.longitudes_deg())
    }

    /// TECU by epoch, latitude and longitude, NaN for a node without a value.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        self.array(|value| value.unwrap_or(f64::NAN))
            .into_pyarray(py)
    }

    /// `False` for a node without a value.
    #[getter]
    fn mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<bool>> {
        self.array(|value| value.is_some()).into_pyarray(py)
    }

    /// The vertical electron content at a point, in TECU.
    ///
    /// A latitude beyond 87.5 degrees is read at 87.5 degrees. Raises `ValueError` outside
    /// the grid, and `SolveError` where a node of the cell has no value and
    /// `missing_nodes` is `STRICT`.
    #[pyo3(signature = (unix_nanos, latitude_deg, longitude_deg, missing_nodes=PyIonexMissingNodePolicy::STRICT))]
    fn vertical_tec(
        &self,
        unix_nanos: i64,
        latitude_deg: f64,
        longitude_deg: f64,
        missing_nodes: PyIonexMissingNodePolicy,
    ) -> PyResult<PyTecGridValue> {
        let evaluation = self
            .inner
            .vtec_at_pierce_point_with_policy(
                grid_epoch(unix_nanos),
                longitude_deg,
                latitude_deg,
                missing_nodes.into(),
            )
            .map_err(to_tec_grid_err)?;
        Ok(PyTecGridValue {
            value: evaluation.value,
            degraded: evaluation.degraded.map(|inner| PyIonexNodeGap { inner }),
        })
    }

    /// The vertical and slant electron content between two ECEF positions.
    ///
    /// The line of sight crosses a sphere of `earth_radius_m + shell_height_m`.
    /// `to_geodetic` turns the point where it does, an array of ECEF metres, into
    /// `(longitude_deg, latitude_deg, altitude_m)`: the caller decides whether the grid has
    /// geodetic or geocentric latitudes. Where it returns NaN, it is called again with the
    /// receiver. Its exceptions are raised as they are. An elevation below
    /// `min_elevation_rad` counts as that elevation in the slant factor.
    #[pyo3(signature = (
        unix_nanos, receiver_ecef_m, satellite_ecef_m, to_geodetic, *,
        missing_nodes=PyIonexMissingNodePolicy::STRICT,
        min_elevation_rad=TecGridEvalOptions::l1(grid_epoch(0)).min_elevation_rad,
        earth_radius_m=TecGridShellGeometry::default_shell().earth_radius_m,
        shell_height_m=TecGridShellGeometry::default_shell().shell_height_m
    ), text_signature = "($self, unix_nanos, receiver_ecef_m, satellite_ecef_m, to_geodetic, *, missing_nodes=..., min_elevation_rad=0.08726646259971647, earth_radius_m=6371000.0, shell_height_m=450000.0)")]
    #[allow(clippy::too_many_arguments)]
    fn slant_tec_xyz(
        &self,
        unix_nanos: i64,
        receiver_ecef_m: [f64; 3],
        satellite_ecef_m: [f64; 3],
        to_geodetic: &Bound<'_, PyAny>,
        missing_nodes: PyIonexMissingNodePolicy,
        min_elevation_rad: f64,
        earth_radius_m: f64,
        shell_height_m: f64,
    ) -> PyResult<PyTecGridSlantTec> {
        // The electron content is that of every frequency; the evaluation does not read one.
        let options = eval_options(
            unix_nanos,
            TecGridEvalOptions::l1(grid_epoch(unix_nanos)).frequency_hz,
            min_elevation_rad,
            earth_radius_m,
            shell_height_m,
        );
        let mut conversion = TecGridXyzConversion::prepare(
            options,
            &satellite_ecef_m,
            &receiver_ecef_m,
            missing_nodes.into(),
        )
        .map_err(to_tec_grid_err)?;
        loop {
            let answer = lon_lat_alt(to_geodetic, conversion.xyz())?;
            match conversion
                .resume(&self.inner, answer)
                .map_err(to_tec_grid_err)?
            {
                TecGridXyzStep::Convert(next) => conversion = next,
                TecGridXyzStep::Complete(evaluation) => {
                    return Ok(PyTecGridSlantTec {
                        vertical_tecu: evaluation.value.0,
                        slant_tecu: evaluation.value.1,
                        degraded: evaluation.degraded.map(|inner| PyIonexNodeGap { inner }),
                    })
                }
            }
        }
    }

    /// The group delay between two ECEF positions at `frequency_hz`, in metres.
    ///
    /// The electron content is that of `slant_tec_xyz`, with the same options.
    #[pyo3(signature = (
        unix_nanos, receiver_ecef_m, satellite_ecef_m, frequency_hz, to_geodetic, *,
        missing_nodes=PyIonexMissingNodePolicy::STRICT,
        min_elevation_rad=TecGridEvalOptions::l1(grid_epoch(0)).min_elevation_rad,
        earth_radius_m=TecGridShellGeometry::default_shell().earth_radius_m,
        shell_height_m=TecGridShellGeometry::default_shell().shell_height_m
    ), text_signature = "($self, unix_nanos, receiver_ecef_m, satellite_ecef_m, frequency_hz, to_geodetic, *, missing_nodes=..., min_elevation_rad=0.08726646259971647, earth_radius_m=6371000.0, shell_height_m=450000.0)")]
    #[allow(clippy::too_many_arguments)]
    fn slant_delay_xyz(
        &self,
        unix_nanos: i64,
        receiver_ecef_m: [f64; 3],
        satellite_ecef_m: [f64; 3],
        frequency_hz: f64,
        to_geodetic: &Bound<'_, PyAny>,
        missing_nodes: PyIonexMissingNodePolicy,
        min_elevation_rad: f64,
        earth_radius_m: f64,
        shell_height_m: f64,
    ) -> PyResult<PyTecGridValue> {
        let mut conversion = TecGridDelayXyzConversion::prepare(
            eval_options(
                unix_nanos,
                frequency_hz,
                min_elevation_rad,
                earth_radius_m,
                shell_height_m,
            ),
            &satellite_ecef_m,
            &receiver_ecef_m,
            missing_nodes.into(),
        )
        .map_err(to_tec_grid_err)?;
        loop {
            let answer = lon_lat_alt(to_geodetic, conversion.xyz())?;
            match conversion
                .resume(&self.inner, answer)
                .map_err(to_tec_grid_err)?
            {
                TecGridDelayXyzStep::Convert(next) => conversion = next,
                TecGridDelayXyzStep::Complete(evaluation) => {
                    return Ok(PyTecGridValue {
                        value: evaluation.value,
                        degraded: evaluation.degraded.map(|inner| PyIonexNodeGap { inner }),
                    })
                }
            }
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "TecGrid({} epochs, {} latitudes, {} longitudes)",
            self.inner.epochs_ns().len(),
            self.inner.latitudes_deg().len(),
            self.inner.longitudes_deg().len()
        )
    }
}

impl PyTecGrid {
    fn array<T>(&self, of: impl Fn(&Option<f64>) -> T) -> Array3<T> {
        let shape = (
            self.inner.epochs_ns().len(),
            self.inner.latitudes_deg().len(),
            self.inner.longitudes_deg().len(),
        );
        Array3::from_shape_vec(shape, self.inner.values().iter().map(of).collect())
            .expect("a grid holds one value for every node")
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTecGridValue>()?;
    m.add_class::<PyTecGridSlantTec>()?;
    m.add_class::<PyTecGrid>()?;
    Ok(())
}
