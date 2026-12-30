//! Epochs, UT1 rules and polar motion of the frame conversions, the rotation matrices of an
//! epoch, and the look angles from positions.

use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::astro::frames::transforms::{
    self, with_ut1_validity as core_with_ut1_validity, FrameTransformError, GeodeticStationKm,
    PolarMotion,
};
use sidereon_core::astro::time::{DegradeReason, TimeScales, Validated, ValidityMode};

use crate::body_observe::PyPolarMotion;
use crate::eop::{PyResolvedTimeScales, PyTimeTables};
use crate::frames::{frame_transform_value_error, PyInstant};
use crate::marshal::{
    mat3_to_array, rows3_from_array, rows3_to_array, time_scales_from_unix_micros, EmptyPolicy,
    FinitePolicy,
};
use crate::satellites::type_name;
use crate::{degrade_reason_label, PyValidityMode};

/// The time scales of an `Instant` or `ResolvedTimeScales`.
pub(crate) struct EpochArgument(pub(crate) TimeScales);

impl<'py> FromPyObject<'py> for EpochArgument {
    fn extract_bound(object: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(instant) = object.extract::<PyRef<'_, PyInstant>>() {
            instant.time_scales().map(Self)
        } else if let Ok(resolved) = object.downcast::<PyResolvedTimeScales>() {
            Ok(Self(resolved.get().scales()))
        } else {
            Err(PyTypeError::new_err(format!(
                "epoch must be an Instant or ResolvedTimeScales, not {}",
                type_name(object)
            )))
        }
    }
}

/// `Ut1OutsideCoverageError` for an epoch outside the UT1 table, `FrameValueError` for a
/// refused value.
pub(crate) fn frame_refusal(error: FrameTransformError) -> PyErr {
    match error {
        FrameTransformError::Ut1OutsideCoverage { reason } => {
            crate::ut1_outside_coverage_err("frame conversion", reason)
        }
        FrameTransformError::InvalidInput { .. } => frame_transform_value_error(error),
    }
}

/// The time scales of UTC unix microseconds, by the tables of the caller if stated. A scale
/// outside the UT1 table carries its mark, on which the conversion applies its rule.
pub(crate) fn epoch_scales(
    epochs_unix_us: &PyReadonlyArray1<'_, i64>,
    tables: Option<&PyTimeTables>,
) -> PyResult<Vec<TimeScales>> {
    let Some(tables) = tables else {
        return time_scales_from_unix_micros(epochs_unix_us, EmptyPolicy::Reject);
    };
    crate::marshal::unix_microseconds_slice(epochs_unix_us, EmptyPolicy::Reject)?
        .iter()
        .map(|&us| {
            tables
                .resolve_utc_unix_microseconds(us, PyValidityMode::PERMISSIVE)
                .map(|resolved| resolved.scales())
        })
        .collect()
}

/// Run `convert` at each epoch under one UT1 rule. The mark is that of the first epoch
/// outside the table.
pub(crate) fn at_epochs<T, E: From<FrameTransformError>>(
    scales: &[TimeScales],
    validity: ValidityMode,
    convert: impl Fn(usize, &TimeScales) -> Result<T, E>,
) -> Result<Validated<Vec<T>>, E> {
    let mut degraded: Option<DegradeReason> = None;
    let mut values = Vec::with_capacity(scales.len());
    for (index, scales) in scales.iter().enumerate() {
        let one = core_with_ut1_validity(scales, validity, |scales| convert(index, scales))?;
        degraded = degraded.or(one.degraded);
        values.push(one.value);
    }
    Ok(Validated {
        value: values,
        degraded,
    })
}

/// The polar motion of each epoch: none, one for all of them, or a list with one for each.
pub(crate) fn poles(
    stated: Option<&Bound<'_, PyAny>>,
    epochs: usize,
) -> PyResult<Vec<PolarMotion>> {
    let Some(stated) = stated else {
        return Ok(vec![PolarMotion::ZERO; epochs]);
    };
    if let Ok(one) = stated.extract::<PyPolarMotion>() {
        return Ok(vec![one.inner; epochs]);
    }
    let list: Vec<PyPolarMotion> = stated.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "polar_motion must be a PolarMotion or a list of them, not {}",
            type_name(stated)
        ))
    })?;
    if list.len() != epochs {
        return Err(PyValueError::new_err(format!(
            "polar_motion ({}) and epochs ({epochs}) must have the same length",
            list.len()
        )));
    }
    Ok(list.into_iter().map(|pole| pole.inner).collect())
}

fn positions_of(position_km: &PyReadonlyArray2<'_, f64>) -> PyResult<Vec<[f64; 3]>> {
    rows3_from_array(
        "position_km",
        position_km,
        EmptyPolicy::Allow,
        FinitePolicy::AllowNonFinite,
    )
}

type Converted<'py> = (Bound<'py, PyArray2<f64>>, Option<&'static str>);

fn converted(
    py: Python<'_>,
    result: Result<Validated<Vec<[f64; 3]>>, FrameTransformError>,
) -> PyResult<Converted<'_>> {
    let result = result.map_err(frame_refusal)?;
    Ok((
        rows3_to_array(py, &result.value),
        result.degraded.map(degrade_reason_label),
    ))
}

/// As `gcrs_to_itrs`, with `validity` as the rule for epochs outside the UT1 table. Returns
/// the positions and the reason for the first such epoch, or `None`.
#[pyfunction]
#[pyo3(signature = (position_km, epochs_unix_us, *, skyfield_compat=false, polar_motion=None, tables=None, validity=PyValidityMode::default()))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gcrs_to_itrs_with_validity<'py>(
    py: Python<'py>,
    position_km: PyReadonlyArray2<'_, f64>,
    epochs_unix_us: PyReadonlyArray1<'_, i64>,
    skyfield_compat: bool,
    polar_motion: Option<&Bound<'_, PyAny>>,
    tables: Option<&PyTimeTables>,
    validity: PyValidityMode,
) -> PyResult<Converted<'py>> {
    crate::frames::check_lengths(&[&position_km], &epochs_unix_us)?;
    let scales = epoch_scales(&epochs_unix_us, tables)?;
    let positions = positions_of(&position_km)?;
    let poles = poles(polar_motion, scales.len())?;
    let result = at_epochs(&scales, validity.into(), |index, scales| {
        let [x, y, z] = positions[index];
        transforms::gcrs_to_itrs_compute_with_polar_motion(
            x,
            y,
            z,
            scales,
            skyfield_compat,
            poles[index],
        )
        .map(|(x, y, z)| [x, y, z])
    });
    converted(py, result)
}

/// As `itrs_to_gcrs`, with `validity` as the rule for epochs outside the UT1 table. Returns
/// the positions and the reason for the first such epoch, or `None`.
#[pyfunction]
#[pyo3(signature = (position_km, epochs_unix_us, *, polar_motion=None, tables=None, validity=PyValidityMode::default()))]
pub(crate) fn itrs_to_gcrs_with_validity<'py>(
    py: Python<'py>,
    position_km: PyReadonlyArray2<'_, f64>,
    epochs_unix_us: PyReadonlyArray1<'_, i64>,
    polar_motion: Option<&Bound<'_, PyAny>>,
    tables: Option<&PyTimeTables>,
    validity: PyValidityMode,
) -> PyResult<Converted<'py>> {
    crate::frames::check_lengths(&[&position_km], &epochs_unix_us)?;
    let scales = epoch_scales(&epochs_unix_us, tables)?;
    let positions = positions_of(&position_km)?;
    let poles = poles(polar_motion, scales.len())?;
    let result = at_epochs(&scales, validity.into(), |index, scales| {
        let [x, y, z] = positions[index];
        transforms::itrs_to_gcrs_compute_with_polar_motion(x, y, z, scales, poles[index])
            .map(|(x, y, z)| [x, y, z])
    });
    converted(py, result)
}

/// Call `compute` with the time scales of an epoch under a rule for those outside the UT1
/// table.
///
/// The functions that take a `ResolvedTimeScales` refuse one outside the table with an
/// error. Under `ValidityMode.PERMISSIVE`, `compute` gets time scales that they accept, with
/// UT1 from the long-term curve. Returns what `compute` returns and the reason, or `None`
/// for an epoch inside the table. `ValidityMode.STRICT` raises `Ut1OutsideCoverageError`
/// before `compute` is called.
#[pyfunction]
#[pyo3(signature = (epoch, compute, *, validity=PyValidityMode::default()))]
fn with_ut1_validity<'py>(
    epoch: EpochArgument,
    compute: &Bound<'py, PyAny>,
    validity: PyValidityMode,
) -> PyResult<(Bound<'py, PyAny>, Option<&'static str>)> {
    let accepted = core_with_ut1_validity(&epoch.0, validity.into(), |scales| {
        Ok::<_, FrameTransformError>(*scales)
    })
    .map_err(frame_refusal)?;
    let scales = PyResolvedTimeScales::from_core(accepted.value, None);
    Ok((
        compute.call1((scales,))?,
        accepted.degraded.map(degrade_reason_label),
    ))
}

fn pole(polar_motion: Option<PyPolarMotion>) -> PolarMotion {
    polar_motion.map_or(PolarMotion::ZERO, |pole| pole.inner)
}

fn rotation(
    py: Python<'_>,
    matrix: Result<[[f64; 3]; 3], FrameTransformError>,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    matrix
        .map(|matrix| mat3_to_array(py, &matrix))
        .map_err(frame_refusal)
}

/// The `(3, 3)` rotation from the GCRS to the ITRS at an `Instant` or `ResolvedTimeScales`,
/// with zero polar motion unless stated.
#[pyfunction]
#[pyo3(signature = (epoch, *, polar_motion=None))]
fn gcrs_to_itrs_matrix(
    py: Python<'_>,
    epoch: EpochArgument,
    polar_motion: Option<PyPolarMotion>,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let pole = pole(polar_motion);
    rotation(
        py,
        transforms::gcrs_to_itrs_matrix_with_polar_motion(&epoch.0, pole),
    )
}

/// The `(3, 3)` rotation from the ITRS to the GCRS at an `Instant` or `ResolvedTimeScales`,
/// with zero polar motion unless stated.
#[pyfunction]
#[pyo3(signature = (epoch, *, polar_motion=None))]
fn itrs_to_gcrs_matrix(
    py: Python<'_>,
    epoch: EpochArgument,
    polar_motion: Option<PyPolarMotion>,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let pole = pole(polar_motion);
    rotation(
        py,
        transforms::itrs_to_gcrs_matrix_with_polar_motion(&epoch.0, pole),
    )
}

/// The `(3, 3)` rotation from the mean equator and equinox of date to the ITRS at an
/// `Instant` or `ResolvedTimeScales`, with zero polar motion unless stated.
#[pyfunction]
#[pyo3(signature = (epoch, *, polar_motion=None))]
fn mean_of_date_to_itrs_matrix(
    py: Python<'_>,
    epoch: EpochArgument,
    polar_motion: Option<PyPolarMotion>,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let pole = pole(polar_motion);
    rotation(
        py,
        transforms::mean_of_date_to_itrs_matrix_with_polar_motion(&epoch.0, pole),
    )
}

/// The `(3, 3)` rotation from the GCRS to the true equator and equinox of date at an
/// `Instant` or `ResolvedTimeScales`.
#[pyfunction]
fn gcrs_to_true_of_date_matrix(
    py: Python<'_>,
    epoch: EpochArgument,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    rotation(py, transforms::gcrs_to_true_of_date_matrix(&epoch.0))
}

/// `(azimuth_deg, elevation_deg, range_km)` from a station to a position in the GCRS, in
/// kilometres, at an `Instant` or `ResolvedTimeScales`.
///
/// `skyfield_compat=True` repeats the arithmetic of Skyfield.
#[pyfunction]
#[pyo3(signature = (position_km, latitude_deg, longitude_deg, altitude_km, epoch, *, skyfield_compat=false))]
fn gcrs_to_topocentric(
    position_km: [f64; 3],
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
    epoch: EpochArgument,
    skyfield_compat: bool,
) -> PyResult<(f64, f64, f64)> {
    let station = GeodeticStationKm {
        latitude_deg,
        longitude_deg,
        altitude_km,
    };
    transforms::gcrs_to_topocentric_compute(position_km, &station, &epoch.0, skyfield_compat)
        .map_err(frame_refusal)
}

/// `(azimuth_deg, elevation_deg, range_km)` from a station to a position in the ITRS, in
/// kilometres.
#[pyfunction]
fn itrs_to_topocentric(
    position_km: [f64; 3],
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
) -> PyResult<(f64, f64, f64)> {
    let station = GeodeticStationKm {
        latitude_deg,
        longitude_deg,
        altitude_km,
    };
    transforms::itrs_to_topocentric(position_km, &station).map_err(frame_refusal)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gcrs_to_itrs_with_validity, m)?)?;
    m.add_function(wrap_pyfunction!(itrs_to_gcrs_with_validity, m)?)?;
    m.add_function(wrap_pyfunction!(with_ut1_validity, m)?)?;
    m.add_function(wrap_pyfunction!(gcrs_to_itrs_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(itrs_to_gcrs_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(mean_of_date_to_itrs_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(gcrs_to_true_of_date_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(gcrs_to_topocentric, m)?)?;
    m.add_function(wrap_pyfunction!(itrs_to_topocentric, m)?)?;
    Ok(())
}
