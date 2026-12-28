//! What the calls take as a satellite for SGP4, and the fields and lines of two-line element
//! sets.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon::sgp4::{OpsMode, Satellite};
use sidereon::tle::{self, TlePolicy};

use crate::propagation::{sgp4_solve_error, PyOpsMode, PySgp4Satellite, PyTlePolicy};
use crate::sgp4_elements::{PyElementSet, PyTleElements};
use crate::{to_tle_err, TleParseError};

/// One satellite: a `Tle`, `OmmSatellite`, `Sgp4Satellite` or `ElementSet`.
pub(crate) struct SatelliteArgument(pub(crate) Satellite);

impl<'py> FromPyObject<'py> for SatelliteArgument {
    fn extract_bound(object: &Bound<'py, PyAny>) -> PyResult<Self> {
        satellite_of(object)
    }
}

pub(crate) fn satellite_of(object: &Bound<'_, PyAny>) -> PyResult<SatelliteArgument> {
    match Stated::of(object) {
        Some(Stated::Ready(satellite)) => Ok(SatelliteArgument(satellite)),
        Some(Stated::Elements(elements)) => Satellite::from_elements(&elements.inner)
            .map(SatelliteArgument)
            .map_err(|error| sgp4_solve_error(object.py(), None, &error)),
        None => Err(PyTypeError::new_err(format!(
            "a satellite must be Tle, OmmSatellite, Sgp4Satellite or ElementSet, not {}",
            type_name(object)
        ))),
    }
}

/// The satellites of a list. An error names the index of the one it is about.
pub(crate) fn satellites_of(objects: &[Bound<'_, PyAny>]) -> PyResult<Vec<Satellite>> {
    objects
        .iter()
        .enumerate()
        .map(|(index, object)| match Stated::of(object) {
            Some(stated) => stated.satellite(object.py(), index, None),
            None => Err(PyTypeError::new_err(format!(
                "satellite {index} must be Tle, OmmSatellite, Sgp4Satellite or ElementSet, not {}",
                type_name(object)
            ))),
        })
        .collect()
}

/// As [`satellites_of`], with pairs of lines too, which `policy` reads. `opsmode` is the
/// mode of the lines and the element sets; the other satellites have theirs.
pub(crate) fn satellites_or_lines(
    objects: &[Bound<'_, PyAny>],
    opsmode: Option<PyOpsMode>,
    policy: Option<PyTlePolicy>,
) -> PyResult<Vec<Satellite>> {
    let mode = opsmode.map(OpsMode::from);
    objects
        .iter()
        .enumerate()
        .map(|(index, object)| {
            if let Some(stated) = Stated::of(object) {
                if policy.is_some() {
                    return Err(PyValueError::new_err(format!(
                        "policy is the rule for pairs of lines; satellite {index} is {}",
                        type_name(object)
                    )));
                }
                return stated.satellite(object.py(), index, mode);
            }
            let Ok((line1, line2)) = object.extract::<(String, String)>() else {
                return Err(PyTypeError::new_err(format!(
                    "satellite {index} must be Tle, OmmSatellite, Sgp4Satellite, ElementSet or \
                     a (line1, line2) pair, not {}",
                    type_name(object)
                )));
            };
            Satellite::from_tle_with_policy(
                &line1,
                &line2,
                mode.unwrap_or_default(),
                TlePolicy::from(policy.unwrap_or_default()),
            )
            .map(|(satellite, _)| satellite)
            .map_err(|error| TleParseError::new_err(format!("satellite {index}: {error}")))
        })
        .collect()
}

enum Stated<'py> {
    Ready(Satellite),
    Elements(PyRef<'py, PyElementSet>),
}

impl<'py> Stated<'py> {
    fn of(object: &Bound<'py, PyAny>) -> Option<Self> {
        if let Ok(satellite) = object.downcast::<PySgp4Satellite>() {
            return Some(Self::Ready(satellite.get().satellite().clone()));
        }
        object.extract().ok().map(Self::Elements)
    }

    fn satellite(
        self,
        py: Python<'_>,
        index: usize,
        opsmode: Option<OpsMode>,
    ) -> PyResult<Satellite> {
        match self {
            Self::Ready(_) if opsmode.is_some() => Err(PyValueError::new_err(format!(
                "opsmode is the mode of pairs of lines and element sets; satellite {index} has \
                 its own"
            ))),
            Self::Ready(satellite) => Ok(satellite),
            Self::Elements(elements) => {
                Satellite::from_elements_with_opsmode(&elements.inner, opsmode.unwrap_or_default())
                    .map_err(|error| sgp4_solve_error(py, Some(index), &error))
            }
        }
    }
}

pub(crate) fn type_name(object: &Bound<'_, PyAny>) -> String {
    object
        .get_type()
        .name()
        .map_or_else(|_| "another type".to_owned(), |name| name.to_string())
}

/// The two lines of a two-line element set with their checksums, from its elements. Raises
/// `TleParseError` for a value that its field cannot hold.
#[pyfunction]
fn encode_tle(elements: &PyTleElements) -> PyResult<(String, String)> {
    tle::encode(&elements.inner).map_err(to_tle_err)
}

/// The checksum of the columns 1 to 68 of a line of a two-line element set, which column 69
/// states: the sum of the digits and of 1 for each minus sign, modulo 10.
#[pyfunction]
fn tle_line_checksum(line: &str) -> u8 {
    tle::line_checksum(line)
}

/// The five characters of a catalog number in a two-line element set: digits up to 99999
/// and a letter with four digits up to 339999. A larger number raises `TleParseError`.
#[pyfunction]
fn encode_tle_catalog_number(catalog_number: u32) -> PyResult<String> {
    tle::encode_catalog_number(catalog_number).map_err(to_tle_err)
}

/// The catalog number of the five characters of a two-line element set.
#[pyfunction]
fn decode_tle_catalog_number(field: &str) -> PyResult<u32> {
    tle::decode_catalog_number(field).map_err(to_tle_err)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_tle, m)?)?;
    m.add_function(wrap_pyfunction!(tle_line_checksum, m)?)?;
    m.add_function(wrap_pyfunction!(encode_tle_catalog_number, m)?)?;
    m.add_function(wrap_pyfunction!(decode_tle_catalog_number, m)?)?;
    Ok(())
}
