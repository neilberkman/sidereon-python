//! IGS satellite metadata SINEX reader and dated satellite identity lookups.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::str::FromStr;

use numpy::PyArray1;
use pyo3::create_exception;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyByteArray, PyBytes, PyModule};
use sidereon::passes::UtcInstant;
use sidereon::sat_metadata::{
    CenterOfMass, Eccentricity, FrequencyChannel, MetadataEpoch, OrbitalSlot, PrnAssignment,
    PrnReassignment, RawBlock, SatMetadataError as CoreSatMetadataError, SatelliteIdentifier,
    SatelliteIdentity, SatelliteMass, SatelliteMetadata, SinexHeader, Svn, Technique,
    TransmitPower, Validity,
};

use crate::ephemeris::parse_sat;
use crate::frames::PyInstant;
use crate::marshal::PyGnssSystem;
use crate::{binding_error, np_array, ParseError};

create_exception!(
    _sidereon,
    SatMetadataError,
    ParseError,
    "Raised when reading an IGS satellite metadata SINEX file or constructing a metadata value fails. `detail` carries the structured core error payload."
);

fn sat_metadata_error(err: CoreSatMetadataError) -> PyErr {
    let msg = err.to_string();
    let py_err = SatMetadataError::new_err(msg);
    match err {
        CoreSatMetadataError::MissingHeader => binding_error(py_err, "missing_header", |_| Ok(())),
        CoreSatMetadataError::InvalidHeader { field, reason } => {
            binding_error(py_err, "invalid_header", |detail| {
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)
            })
        }
        CoreSatMetadataError::InvalidLineStart { line } => {
            binding_error(py_err, "invalid_line_start", |detail| {
                detail.set_item("line", line)
            })
        }
        CoreSatMetadataError::UnexpectedControlLine { line } => {
            binding_error(py_err, "unexpected_control_line", |detail| {
                detail.set_item("line", line)
            })
        }
        CoreSatMetadataError::DataOutsideBlock { line } => {
            binding_error(py_err, "data_outside_block", |detail| {
                detail.set_item("line", line)
            })
        }
        CoreSatMetadataError::MissingBlockName { line } => {
            binding_error(py_err, "missing_block_name", |detail| {
                detail.set_item("line", line)
            })
        }
        CoreSatMetadataError::NestedBlock { line, open, found } => {
            binding_error(py_err, "nested_block", |detail| {
                detail.set_item("line", line)?;
                detail.set_item("open", open)?;
                detail.set_item("found", found)
            })
        }
        CoreSatMetadataError::UnmatchedBlockEnd { line, found, open } => {
            binding_error(py_err, "unmatched_block_end", |detail| {
                detail.set_item("line", line)?;
                detail.set_item("found", found)?;
                detail.set_item("open", open)
            })
        }
        CoreSatMetadataError::UnterminatedBlock { line, block } => {
            binding_error(py_err, "unterminated_block", |detail| {
                detail.set_item("line", line)?;
                detail.set_item("block", block)
            })
        }
        CoreSatMetadataError::DuplicateBlock { line, block } => {
            binding_error(py_err, "duplicate_block", |detail| {
                detail.set_item("line", line)?;
                detail.set_item("block", block)
            })
        }
        CoreSatMetadataError::MissingFooter => binding_error(py_err, "missing_footer", |_| Ok(())),
        CoreSatMetadataError::ContentAfterFooter { line } => {
            binding_error(py_err, "content_after_footer", |detail| {
                detail.set_item("line", line)
            })
        }
        CoreSatMetadataError::InvalidField {
            line,
            block,
            field,
            reason,
        } => binding_error(py_err, "invalid_field", |detail| {
            detail.set_item("line", line)?;
            detail.set_item("block", block)?;
            detail.set_item("field", field)?;
            detail.set_item("reason", reason)
        }),
        CoreSatMetadataError::OverlappingValidity {
            line,
            other_line,
            block,
        } => binding_error(py_err, "overlapping_validity", |detail| {
            detail.set_item("line", line)?;
            detail.set_item("other_line", other_line)?;
            detail.set_item("block", block)
        }),
        CoreSatMetadataError::OverlappingPrn {
            line,
            other_line,
            prn,
        } => binding_error(py_err, "overlapping_prn", |detail| {
            detail.set_item("line", line)?;
            detail.set_item("other_line", other_line)?;
            detail.set_item("prn", prn.to_string())
        }),
        CoreSatMetadataError::DuplicateIdentifier {
            line,
            other_line,
            field,
        } => binding_error(py_err, "duplicate_identifier", |detail| {
            detail.set_item("line", line)?;
            detail.set_item("other_line", other_line)?;
            detail.set_item("field", field)
        }),
        CoreSatMetadataError::InvalidEpoch { reason } => {
            binding_error(py_err, "invalid_epoch", |detail| {
                detail.set_item("reason", reason)
            })
        }
        CoreSatMetadataError::InvalidSvn { reason } => {
            binding_error(py_err, "invalid_svn", |detail| {
                detail.set_item("reason", reason)
            })
        }
        _ => binding_error(py_err, "sat_metadata_error", |_| Ok(())),
    }
}

fn hash_value<T: Hash>(value: &T) -> isize {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish() as isize
}

/// Space Vehicle Number: constellation and three-digit spacecraft number (`G074`, `R802`).
#[pyclass(module = "sidereon._sidereon", name = "Svn", eq, ord, frozen)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PySvn {
    pub(crate) inner: Svn,
}

impl From<Svn> for PySvn {
    fn from(inner: Svn) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySvn {
    /// Build an SVN from a constellation and a number in `0..=999`.
    #[new]
    #[pyo3(signature = (system, number))]
    fn new(system: PyGnssSystem, number: u16) -> PyResult<Self> {
        Svn::new(system.into(), number)
            .map(Self::from)
            .map_err(sat_metadata_error)
    }

    /// Parse a four-character SVN token such as `"G074"`.
    #[staticmethod]
    #[pyo3(signature = (text))]
    fn parse(text: &str) -> PyResult<Self> {
        Svn::from_str(text)
            .map(Self::from)
            .map_err(sat_metadata_error)
    }

    /// Constellation of this SVN.
    #[getter]
    fn system(&self) -> PyGnssSystem {
        self.inner.system().into()
    }

    /// Three-digit spacecraft number (`74` for `G074`).
    #[getter]
    fn number(&self) -> u16 {
        self.inner.number()
    }

    fn __hash__(&self) -> isize {
        hash_value(&self.inner)
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!("Svn({:?})", self.inner.to_string())
    }
}

pub(crate) fn extract_svn(obj: &Bound<'_, PyAny>) -> PyResult<Svn> {
    if let Ok(svn) = obj.extract::<PySvn>() {
        return Ok(svn.inner);
    }
    if let Ok(text) = obj.extract::<String>() {
        return Svn::from_str(&text).map_err(sat_metadata_error);
    }
    Err(PyTypeError::new_err(
        "expected Svn or four-character SVN string",
    ))
}

/// UTC date and time of day to the second in SINEX form (`YYYY:DDD:SSSSS`).
#[pyclass(module = "sidereon._sidereon", name = "MetadataEpoch", eq, ord, frozen)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PyMetadataEpoch {
    pub(crate) inner: MetadataEpoch,
}

impl From<MetadataEpoch> for PyMetadataEpoch {
    fn from(inner: MetadataEpoch) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyMetadataEpoch {
    /// Build an epoch from year (`1..=9999`), 1-based day of year, and second of day (`0..=86400`).
    #[new]
    #[pyo3(signature = (year, day_of_year, second_of_day=0))]
    fn new(year: u16, day_of_year: u16, second_of_day: u32) -> PyResult<Self> {
        MetadataEpoch::new(year, day_of_year, second_of_day)
            .map(Self::from)
            .map_err(sat_metadata_error)
    }

    /// Build an epoch from a UTC calendar date and second of day (`0..=86400`).
    #[staticmethod]
    #[pyo3(signature = (year, month, day, second_of_day=0))]
    fn from_calendar(year: u16, month: u8, day: u8, second_of_day: u32) -> PyResult<Self> {
        MetadataEpoch::from_calendar(year, month, day, second_of_day)
            .map(Self::from)
            .map_err(sat_metadata_error)
    }

    /// Build an epoch from an `Instant` or UTC Unix microseconds integer.
    #[staticmethod]
    #[pyo3(signature = (instant))]
    fn from_utc_instant(instant: &Bound<'_, PyAny>) -> PyResult<Self> {
        let utc = if let Ok(py_inst) = instant.extract::<PyInstant>() {
            py_inst.to_utc_instant()
        } else if let Ok(unix_us) = instant.extract::<i64>() {
            UtcInstant::from_unix_microseconds(unix_us)
        } else {
            return Err(PyTypeError::new_err(
                "expected Instant or integer UTC Unix microseconds",
            ));
        };
        MetadataEpoch::from_utc_instant(utc)
            .map(Self::from)
            .map_err(sat_metadata_error)
    }

    /// Parse a SINEX `YYYY:DDD:SSSSS` epoch string.
    #[staticmethod]
    #[pyo3(signature = (text))]
    fn parse(text: &str) -> PyResult<Self> {
        MetadataEpoch::from_str(text)
            .map(Self::from)
            .map_err(sat_metadata_error)
    }

    /// Convert to a UTC `Instant`.
    #[allow(clippy::wrong_self_convention)]
    fn to_utc_instant(&self) -> PyInstant {
        PyInstant::from_utc_instant(self.inner.to_utc_instant())
    }

    /// Convert to UTC Unix microseconds.
    #[allow(clippy::wrong_self_convention)]
    fn to_unix_microseconds(&self) -> i64 {
        self.inner.to_utc_instant().unix_microseconds()
    }

    /// Four-digit year.
    #[getter]
    fn year(&self) -> u16 {
        self.inner.year()
    }

    /// One-based day of the year.
    #[getter]
    fn day_of_year(&self) -> u16 {
        self.inner.day_of_year()
    }

    /// Second of the day in `0..=86399`.
    #[getter]
    fn second_of_day(&self) -> u32 {
        self.inner.second_of_day()
    }

    /// Calendar date as `(year, month, day)`.
    fn calendar_date(&self) -> (u16, u8, u8) {
        self.inner.calendar_date()
    }

    fn __hash__(&self) -> isize {
        hash_value(&self.inner)
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!("MetadataEpoch({:?})", self.inner.to_string())
    }
}

pub(crate) fn extract_metadata_epoch(obj: &Bound<'_, PyAny>) -> PyResult<MetadataEpoch> {
    if let Ok(epoch) = obj.extract::<PyMetadataEpoch>() {
        return Ok(epoch.inner);
    }
    if let Ok(text) = obj.extract::<String>() {
        return MetadataEpoch::from_str(&text).map_err(sat_metadata_error);
    }
    Err(PyTypeError::new_err(
        "expected MetadataEpoch or YYYY:DDD:SSSSS string",
    ))
}

/// Half-open validity interval `[start, end)` of a SINEX satellite metadata row.
#[pyclass(module = "sidereon._sidereon", name = "Validity", eq, frozen)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyValidity {
    inner: Validity,
}

impl From<Validity> for PyValidity {
    fn from(inner: Validity) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyValidity {
    /// Inclusive lower bound (`Valid_From`), or `None` when open.
    #[getter]
    fn start(&self) -> Option<PyMetadataEpoch> {
        self.inner.start().map(PyMetadataEpoch::from)
    }

    /// Exclusive upper bound (`Valid_To`), or `None` when open.
    #[getter]
    fn end(&self) -> Option<PyMetadataEpoch> {
        self.inner.end().map(PyMetadataEpoch::from)
    }

    /// Whether the interval holds at `epoch`.
    #[pyo3(signature = (epoch))]
    fn contains(&self, epoch: &Bound<'_, PyAny>) -> PyResult<bool> {
        let epoch = extract_metadata_epoch(epoch)?;
        Ok(self.inner.contains(epoch))
    }

    fn __hash__(&self) -> isize {
        hash_value(&self.inner)
    }

    fn __repr__(&self) -> String {
        format!(
            "Validity(start={:?}, end={:?})",
            self.inner.start().map(|e| e.to_string()),
            self.inner.end().map(|e| e.to_string())
        )
    }
}

/// SINEX technique code of a `SATELLITE/ECCENTRICITY` row.
#[pyclass(module = "sidereon._sidereon", name = "Technique", eq, eq_int, frozen)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyTechnique {
    /// `D`: DORIS.
    DORIS,
    /// `L`: satellite laser ranging.
    SLR,
    /// `P`: GNSS.
    GNSS,
}

impl From<Technique> for PyTechnique {
    fn from(value: Technique) -> Self {
        match value {
            Technique::Doris => Self::DORIS,
            Technique::Slr => Self::SLR,
            Technique::Gnss => Self::GNSS,
            _ => Self::GNSS,
        }
    }
}

#[pymethods]
impl PyTechnique {
    /// Lowercase technique label (`"doris"`, `"slr"`, `"gnss"`).
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::DORIS => "doris",
            Self::SLR => "slr",
            Self::GNSS => "gnss",
        }
    }

    fn __hash__(&self) -> isize {
        *self as isize
    }

    fn __repr__(&self) -> &'static str {
        match self {
            Self::DORIS => "Technique.DORIS",
            Self::SLR => "Technique.SLR",
            Self::GNSS => "Technique.GNSS",
        }
    }
}

/// Parsed fields of the `%=SNX` header line.
#[pyclass(module = "sidereon._sidereon", name = "SinexHeader", eq, frozen)]
#[derive(Clone, PartialEq, Eq)]
pub struct PySinexHeader {
    inner: SinexHeader,
}

impl From<SinexHeader> for PySinexHeader {
    fn from(inner: SinexHeader) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySinexHeader {
    #[getter]
    fn version(&self) -> &str {
        &self.inner.version
    }

    #[getter]
    fn file_agency(&self) -> &str {
        &self.inner.file_agency
    }

    #[getter]
    fn created(&self) -> Option<PyMetadataEpoch> {
        self.inner.created.map(PyMetadataEpoch::from)
    }

    #[getter]
    fn data_agency(&self) -> &str {
        &self.inner.data_agency
    }

    #[getter]
    fn data_start(&self) -> Option<PyMetadataEpoch> {
        self.inner.data_start.map(PyMetadataEpoch::from)
    }

    #[getter]
    fn data_end(&self) -> Option<PyMetadataEpoch> {
        self.inner.data_end.map(PyMetadataEpoch::from)
    }

    #[getter]
    fn line(&self) -> &str {
        &self.inner.line
    }

    fn __repr__(&self) -> String {
        format!(
            "SinexHeader(version={:?}, file_agency={:?}, data_agency={:?})",
            self.inner.version, self.inner.file_agency, self.inner.data_agency
        )
    }
}

/// One `SATELLITE/IDENTIFIER` row.
#[pyclass(
    module = "sidereon._sidereon",
    name = "SatelliteIdentifier",
    eq,
    frozen
)]
#[derive(Clone, PartialEq, Eq)]
pub struct PySatelliteIdentifier {
    inner: SatelliteIdentifier,
}

impl From<SatelliteIdentifier> for PySatelliteIdentifier {
    fn from(inner: SatelliteIdentifier) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySatelliteIdentifier {
    #[getter]
    fn svn(&self) -> PySvn {
        self.inner.svn.into()
    }

    #[getter]
    fn cospar_id(&self) -> Option<&str> {
        self.inner.cospar_id.as_deref()
    }

    #[getter]
    fn norad_id(&self) -> Option<u32> {
        self.inner.norad_id
    }

    #[getter]
    fn block(&self) -> Option<&str> {
        self.inner.block.as_deref()
    }

    #[getter]
    fn comment(&self) -> &str {
        &self.inner.comment
    }

    #[getter]
    fn line(&self) -> usize {
        self.inner.line
    }

    fn __repr__(&self) -> String {
        format!(
            "SatelliteIdentifier(svn={:?}, norad_id={:?}, block={:?})",
            self.inner.svn.to_string(),
            self.inner.norad_id,
            self.inner.block
        )
    }
}

/// One `SATELLITE/PRN` row.
#[pyclass(module = "sidereon._sidereon", name = "PrnAssignment", eq, frozen)]
#[derive(Clone, PartialEq, Eq)]
pub struct PyPrnAssignment {
    inner: PrnAssignment,
}

impl From<PrnAssignment> for PyPrnAssignment {
    fn from(inner: PrnAssignment) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPrnAssignment {
    #[getter]
    fn svn(&self) -> PySvn {
        self.inner.svn.into()
    }

    #[getter]
    fn validity(&self) -> PyValidity {
        self.inner.validity.into()
    }

    #[getter]
    fn prn(&self) -> String {
        self.inner.prn.to_string()
    }

    #[getter]
    fn comment(&self) -> &str {
        &self.inner.comment
    }

    #[getter]
    fn line(&self) -> usize {
        self.inner.line
    }

    fn __repr__(&self) -> String {
        format!(
            "PrnAssignment(svn={:?}, prn={:?}, line={})",
            self.inner.svn.to_string(),
            self.inner.prn.to_string(),
            self.inner.line
        )
    }
}

/// One `SATELLITE/PLANE` row.
#[pyclass(module = "sidereon._sidereon", name = "OrbitalSlot", eq, frozen)]
#[derive(Clone, PartialEq, Eq)]
pub struct PyOrbitalSlot {
    inner: OrbitalSlot,
}

impl From<OrbitalSlot> for PyOrbitalSlot {
    fn from(inner: OrbitalSlot) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyOrbitalSlot {
    #[getter]
    fn svn(&self) -> PySvn {
        self.inner.svn.into()
    }

    #[getter]
    fn validity(&self) -> PyValidity {
        self.inner.validity.into()
    }

    #[getter]
    fn plane(&self) -> String {
        self.inner.plane.to_string()
    }

    #[getter]
    fn slot(&self) -> &str {
        &self.inner.slot
    }

    #[getter]
    fn comment(&self) -> &str {
        &self.inner.comment
    }

    #[getter]
    fn line(&self) -> usize {
        self.inner.line
    }

    fn __repr__(&self) -> String {
        format!(
            "OrbitalSlot(svn={:?}, plane={:?}, slot={:?})",
            self.inner.svn.to_string(),
            self.inner.plane.to_string(),
            self.inner.slot
        )
    }
}

/// One `SATELLITE/FREQUENCY_CHANNEL` row.
#[pyclass(module = "sidereon._sidereon", name = "FrequencyChannel", eq, frozen)]
#[derive(Clone, PartialEq, Eq)]
pub struct PyFrequencyChannel {
    inner: FrequencyChannel,
}

impl From<FrequencyChannel> for PyFrequencyChannel {
    fn from(inner: FrequencyChannel) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyFrequencyChannel {
    #[getter]
    fn svn(&self) -> PySvn {
        self.inner.svn.into()
    }

    #[getter]
    fn validity(&self) -> PyValidity {
        self.inner.validity.into()
    }

    #[getter]
    fn channel(&self) -> i8 {
        self.inner.channel
    }

    #[getter]
    fn comment(&self) -> &str {
        &self.inner.comment
    }

    #[getter]
    fn line(&self) -> usize {
        self.inner.line
    }

    fn __repr__(&self) -> String {
        format!(
            "FrequencyChannel(svn={:?}, channel={})",
            self.inner.svn.to_string(),
            self.inner.channel
        )
    }
}

/// One `SATELLITE/MASS` row.
#[pyclass(module = "sidereon._sidereon", name = "SatelliteMass", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PySatelliteMass {
    inner: SatelliteMass,
}

impl From<SatelliteMass> for PySatelliteMass {
    fn from(inner: SatelliteMass) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySatelliteMass {
    #[getter]
    fn svn(&self) -> PySvn {
        self.inner.svn.into()
    }

    #[getter]
    fn validity(&self) -> PyValidity {
        self.inner.validity.into()
    }

    #[getter]
    fn mass_kg(&self) -> f64 {
        self.inner.mass_kg
    }

    #[getter]
    fn comment(&self) -> &str {
        &self.inner.comment
    }

    #[getter]
    fn line(&self) -> usize {
        self.inner.line
    }

    fn __repr__(&self) -> String {
        format!(
            "SatelliteMass(svn={:?}, mass_kg={})",
            self.inner.svn.to_string(),
            self.inner.mass_kg
        )
    }
}

/// One `SATELLITE/COM` row.
#[pyclass(module = "sidereon._sidereon", name = "CenterOfMass", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyCenterOfMass {
    inner: CenterOfMass,
}

impl From<CenterOfMass> for PyCenterOfMass {
    fn from(inner: CenterOfMass) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyCenterOfMass {
    #[getter]
    fn svn(&self) -> PySvn {
        self.inner.svn.into()
    }

    #[getter]
    fn validity(&self) -> PyValidity {
        self.inner.validity.into()
    }

    #[getter]
    fn position_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.position_m)
    }

    #[getter]
    fn comment(&self) -> &str {
        &self.inner.comment
    }

    #[getter]
    fn line(&self) -> usize {
        self.inner.line
    }

    fn __repr__(&self) -> String {
        format!(
            "CenterOfMass(svn={:?}, position_m={:?})",
            self.inner.svn.to_string(),
            self.inner.position_m
        )
    }
}

/// One `SATELLITE/ECCENTRICITY` row.
#[pyclass(module = "sidereon._sidereon", name = "Eccentricity", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyEccentricity {
    inner: Eccentricity,
}

impl From<Eccentricity> for PyEccentricity {
    fn from(inner: Eccentricity) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyEccentricity {
    #[getter]
    fn svn(&self) -> PySvn {
        self.inner.svn.into()
    }

    #[getter]
    fn equipment(&self) -> &str {
        &self.inner.equipment
    }

    #[getter]
    fn technique(&self) -> PyTechnique {
        self.inner.technique.into()
    }

    #[getter]
    fn position_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.position_m)
    }

    #[getter]
    fn comment(&self) -> &str {
        &self.inner.comment
    }

    #[getter]
    fn line(&self) -> usize {
        self.inner.line
    }

    fn __repr__(&self) -> String {
        format!(
            "Eccentricity(svn={:?}, equipment={:?}, technique={})",
            self.inner.svn.to_string(),
            self.inner.equipment,
            PyTechnique::from(self.inner.technique).__repr__()
        )
    }
}

/// One `SATELLITE/TX_POWER` row.
#[pyclass(module = "sidereon._sidereon", name = "TransmitPower", eq, frozen)]
#[derive(Clone, PartialEq, Eq)]
pub struct PyTransmitPower {
    inner: TransmitPower,
}

impl From<TransmitPower> for PyTransmitPower {
    fn from(inner: TransmitPower) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyTransmitPower {
    #[getter]
    fn svn(&self) -> PySvn {
        self.inner.svn.into()
    }

    #[getter]
    fn validity(&self) -> PyValidity {
        self.inner.validity.into()
    }

    #[getter]
    fn power_w(&self) -> u16 {
        self.inner.power_w
    }

    #[getter]
    fn comment(&self) -> &str {
        &self.inner.comment
    }

    #[getter]
    fn line(&self) -> usize {
        self.inner.line
    }

    fn __repr__(&self) -> String {
        format!(
            "TransmitPower(svn={:?}, power_w={})",
            self.inner.svn.to_string(),
            self.inner.power_w
        )
    }
}

/// An unmodelled SINEX block preserved line-for-line.
#[pyclass(module = "sidereon._sidereon", name = "RawBlock", eq, frozen)]
#[derive(Clone, PartialEq, Eq)]
pub struct PyRawBlock {
    inner: RawBlock,
}

impl From<RawBlock> for PyRawBlock {
    fn from(inner: RawBlock) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyRawBlock {
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn title(&self) -> &str {
        &self.inner.title
    }

    #[getter]
    fn line(&self) -> usize {
        self.inner.line
    }

    #[getter]
    fn lines(&self) -> Vec<String> {
        self.inner.lines.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "RawBlock(name={:?}, line={}, lines={})",
            self.inner.name,
            self.inner.line,
            self.inner.lines.len()
        )
    }
}

/// A change of the satellite behind a PRN.
#[pyclass(module = "sidereon._sidereon", name = "PrnReassignment", eq, frozen)]
#[derive(Clone, PartialEq, Eq)]
pub struct PyPrnReassignment {
    inner: PrnReassignment,
}

impl From<PrnReassignment> for PyPrnReassignment {
    fn from(inner: PrnReassignment) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPrnReassignment {
    #[getter]
    fn prn(&self) -> String {
        self.inner.prn.to_string()
    }

    #[getter]
    fn epoch(&self) -> PyMetadataEpoch {
        self.inner.epoch.into()
    }

    #[getter]
    #[allow(clippy::wrong_self_convention)]
    fn from_svn(&self) -> PySvn {
        self.inner.from_svn.into()
    }

    #[getter]
    #[allow(clippy::wrong_self_convention)]
    fn from_end(&self) -> PyMetadataEpoch {
        self.inner.from_end.into()
    }

    #[getter]
    fn to_svn(&self) -> PySvn {
        self.inner.to_svn.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "PrnReassignment(prn={:?}, epoch={:?}, from_svn={:?}, to_svn={:?})",
            self.inner.prn.to_string(),
            self.inner.epoch.to_string(),
            self.inner.from_svn.to_string(),
            self.inner.to_svn.to_string()
        )
    }
}

/// Combined metadata snapshot for one satellite at one epoch.
#[pyclass(module = "sidereon._sidereon", name = "SatelliteIdentity", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PySatelliteIdentity {
    inner: SatelliteIdentity,
}

impl From<SatelliteIdentity> for PySatelliteIdentity {
    fn from(inner: SatelliteIdentity) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySatelliteIdentity {
    #[getter]
    fn svn(&self) -> PySvn {
        self.inner.svn.into()
    }

    #[getter]
    fn prn(&self) -> Option<String> {
        self.inner.prn.map(|prn| prn.to_string())
    }

    #[getter]
    fn cospar_id(&self) -> Option<&str> {
        self.inner.cospar_id.as_deref()
    }

    #[getter]
    fn norad_id(&self) -> Option<u32> {
        self.inner.norad_id
    }

    #[getter]
    fn block(&self) -> Option<&str> {
        self.inner.block.as_deref()
    }

    #[getter]
    fn launch_date(&self) -> Option<PyMetadataEpoch> {
        self.inner.launch_date.map(PyMetadataEpoch::from)
    }

    #[getter]
    fn decommission_epoch(&self) -> Option<PyMetadataEpoch> {
        self.inner.decommission_epoch.map(PyMetadataEpoch::from)
    }

    #[getter]
    fn mass_kg(&self) -> Option<f64> {
        self.inner.mass_kg
    }

    #[getter]
    fn tx_power_w(&self) -> Option<u16> {
        self.inner.tx_power_w
    }

    #[getter]
    fn frequency_channel(&self) -> Option<i8> {
        self.inner.frequency_channel
    }

    fn __repr__(&self) -> String {
        format!(
            "SatelliteIdentity(svn={:?}, prn={:?}, norad_id={:?}, block={:?})",
            self.inner.svn.to_string(),
            self.inner.prn.map(|prn| prn.to_string()),
            self.inner.norad_id,
            self.inner.block
        )
    }
}

fn parse_sat_metadata_bytes(bytes: &[u8]) -> PyResult<PySatelliteMetadata> {
    let text = std::str::from_utf8(bytes)
        .map_err(|err| SatMetadataError::new_err(format!("metadata bytes are not UTF-8: {err}")))?;
    SatelliteMetadata::parse(text)
        .map(|inner| PySatelliteMetadata { inner })
        .map_err(sat_metadata_error)
}

fn load_sat_metadata_source(source: &Bound<'_, PyAny>) -> PyResult<PySatelliteMetadata> {
    if let Ok(bytes) = source.downcast::<PyBytes>() {
        return parse_sat_metadata_bytes(bytes.as_bytes());
    }
    if let Ok(buf) = source.downcast::<PyByteArray>() {
        // SAFETY: bytes are read synchronously before returning to Python.
        return parse_sat_metadata_bytes(unsafe { buf.as_bytes() });
    }
    let path: PathBuf = source.extract().map_err(|_| {
        PyValueError::new_err(
            "expected bytes, bytearray, or a file path (str/os.PathLike) for satellite metadata",
        )
    })?;
    let data = std::fs::read(&path)?;
    parse_sat_metadata_bytes(&data)
}

/// Parsed IGS satellite metadata SINEX file (`igs_satellite_metadata.snx`).
#[pyclass(module = "sidereon._sidereon", name = "SatelliteMetadata", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PySatelliteMetadata {
    pub(crate) inner: SatelliteMetadata,
}

#[pymethods]
impl PySatelliteMetadata {
    /// Parse an IGS satellite metadata SINEX document from text.
    #[staticmethod]
    #[pyo3(signature = (text))]
    fn parse(text: &str) -> PyResult<Self> {
        SatelliteMetadata::parse(text)
            .map(|inner| Self { inner })
            .map_err(sat_metadata_error)
    }

    /// Load an IGS satellite metadata SINEX document from bytes or a file path.
    #[staticmethod]
    #[pyo3(signature = (source))]
    fn load(source: &Bound<'_, PyAny>) -> PyResult<Self> {
        load_sat_metadata_source(source)
    }

    #[getter]
    fn header(&self) -> PySinexHeader {
        self.inner.header().clone().into()
    }

    #[getter]
    fn identifiers(&self) -> Vec<PySatelliteIdentifier> {
        self.inner
            .identifiers()
            .iter()
            .cloned()
            .map(PySatelliteIdentifier::from)
            .collect()
    }

    #[getter]
    fn orbital_slots(&self) -> Vec<PyOrbitalSlot> {
        self.inner
            .orbital_slots()
            .iter()
            .cloned()
            .map(PyOrbitalSlot::from)
            .collect()
    }

    #[getter]
    fn prn_assignments(&self) -> Vec<PyPrnAssignment> {
        self.inner
            .prn_assignments()
            .iter()
            .cloned()
            .map(PyPrnAssignment::from)
            .collect()
    }

    #[getter]
    fn frequency_channels(&self) -> Vec<PyFrequencyChannel> {
        self.inner
            .frequency_channels()
            .iter()
            .cloned()
            .map(PyFrequencyChannel::from)
            .collect()
    }

    #[getter]
    fn masses(&self) -> Vec<PySatelliteMass> {
        self.inner
            .masses()
            .iter()
            .cloned()
            .map(PySatelliteMass::from)
            .collect()
    }

    #[getter]
    fn centers_of_mass(&self) -> Vec<PyCenterOfMass> {
        self.inner
            .centers_of_mass()
            .iter()
            .cloned()
            .map(PyCenterOfMass::from)
            .collect()
    }

    #[getter]
    fn eccentricities(&self) -> Vec<PyEccentricity> {
        self.inner
            .eccentricities()
            .iter()
            .cloned()
            .map(PyEccentricity::from)
            .collect()
    }

    #[getter]
    fn transmit_powers(&self) -> Vec<PyTransmitPower> {
        self.inner
            .transmit_powers()
            .iter()
            .cloned()
            .map(PyTransmitPower::from)
            .collect()
    }

    #[getter]
    fn other_blocks(&self) -> Vec<PyRawBlock> {
        self.inner
            .other_blocks()
            .iter()
            .cloned()
            .map(PyRawBlock::from)
            .collect()
    }

    /// The `SATELLITE/IDENTIFIER` row for `svn`.
    #[pyo3(signature = (svn))]
    fn identifier(&self, svn: &Bound<'_, PyAny>) -> PyResult<Option<PySatelliteIdentifier>> {
        let svn = extract_svn(svn)?;
        Ok(self.inner.identifier(svn).cloned().map(Into::into))
    }

    /// COSPAR ID for `svn`.
    #[pyo3(signature = (svn))]
    fn cospar_id(&self, svn: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
        let svn = extract_svn(svn)?;
        Ok(self.inner.cospar_id(svn).map(str::to_owned))
    }

    /// NORAD catalog number for `svn`.
    #[pyo3(signature = (svn))]
    fn norad_id(&self, svn: &Bound<'_, PyAny>) -> PyResult<Option<u32>> {
        let svn = extract_svn(svn)?;
        Ok(self.inner.norad_id(svn))
    }

    /// Satellite block type for `svn`.
    #[pyo3(signature = (svn))]
    fn block(&self, svn: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
        let svn = extract_svn(svn)?;
        Ok(self.inner.block(svn).map(str::to_owned))
    }

    /// Look up the SVN carrying a NORAD catalog number.
    #[pyo3(signature = (norad_id))]
    fn svn_for_norad_id(&self, norad_id: u32) -> Option<PySvn> {
        self.inner.svn_for_norad_id(norad_id).map(PySvn::from)
    }

    /// Look up the SVN carrying a COSPAR ID.
    #[pyo3(signature = (cospar_id))]
    fn svn_for_cospar_id(&self, cospar_id: &str) -> Option<PySvn> {
        self.inner.svn_for_cospar_id(cospar_id).map(PySvn::from)
    }

    /// Satellite launch date parsed from the `SATELLITE/IDENTIFIER` comment.
    #[pyo3(signature = (svn))]
    fn launch_date(&self, svn: &Bound<'_, PyAny>) -> PyResult<Option<PyMetadataEpoch>> {
        let svn = extract_svn(svn)?;
        Ok(self.inner.launch_date(svn).map(PyMetadataEpoch::from))
    }

    /// End of a satellite's latest PRN assignment, or `None` when still open.
    #[pyo3(signature = (svn))]
    fn decommission_epoch(&self, svn: &Bound<'_, PyAny>) -> PyResult<Option<PyMetadataEpoch>> {
        let svn = extract_svn(svn)?;
        Ok(self
            .inner
            .decommission_epoch(svn)
            .map(PyMetadataEpoch::from))
    }

    /// PRN token held by `svn` at `epoch`.
    #[pyo3(signature = (svn, epoch))]
    fn prn_at(&self, svn: &Bound<'_, PyAny>, epoch: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
        let svn = extract_svn(svn)?;
        let epoch = extract_metadata_epoch(epoch)?;
        Ok(self.inner.prn_at(svn, epoch).map(|prn| prn.to_string()))
    }

    /// SVN holding `prn` at `epoch`.
    #[pyo3(signature = (prn, epoch))]
    fn svn_at(&self, prn: &str, epoch: &Bound<'_, PyAny>) -> PyResult<Option<PySvn>> {
        let prn = parse_sat(prn)?;
        let epoch = extract_metadata_epoch(epoch)?;
        Ok(self.inner.svn_at(prn, epoch).map(PySvn::from))
    }

    /// Every assignment of `prn`, earliest first.
    #[pyo3(signature = (prn))]
    fn prn_history(&self, prn: &str) -> PyResult<Vec<PyPrnAssignment>> {
        let prn = parse_sat(prn)?;
        Ok(self
            .inner
            .prn_history(prn)
            .into_iter()
            .cloned()
            .map(PyPrnAssignment::from)
            .collect())
    }

    /// Every change of satellite behind any PRN with epoch in `[start, end)`.
    #[pyo3(signature = (start, end))]
    fn prn_reassignments(
        &self,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyPrnReassignment>> {
        let start = extract_metadata_epoch(start)?;
        let end = extract_metadata_epoch(end)?;
        Ok(self
            .inner
            .prn_reassignments(start, end)
            .into_iter()
            .map(PyPrnReassignment::from)
            .collect())
    }

    /// Orbital plane and slot row for `svn` at `epoch`.
    #[pyo3(signature = (svn, epoch))]
    fn orbital_slot_at(
        &self,
        svn: &Bound<'_, PyAny>,
        epoch: &Bound<'_, PyAny>,
    ) -> PyResult<Option<PyOrbitalSlot>> {
        let svn = extract_svn(svn)?;
        let epoch = extract_metadata_epoch(epoch)?;
        Ok(self
            .inner
            .orbital_slot_at(svn, epoch)
            .cloned()
            .map(PyOrbitalSlot::from))
    }

    /// GLONASS frequency channel number for `svn` at `epoch`.
    #[pyo3(signature = (svn, epoch))]
    fn frequency_channel_at(
        &self,
        svn: &Bound<'_, PyAny>,
        epoch: &Bound<'_, PyAny>,
    ) -> PyResult<Option<i8>> {
        let svn = extract_svn(svn)?;
        let epoch = extract_metadata_epoch(epoch)?;
        Ok(self.inner.frequency_channel_at(svn, epoch))
    }

    /// Satellite mass in kilograms for `svn` at `epoch`.
    #[pyo3(signature = (svn, epoch))]
    fn mass_kg_at(
        &self,
        svn: &Bound<'_, PyAny>,
        epoch: &Bound<'_, PyAny>,
    ) -> PyResult<Option<f64>> {
        let svn = extract_svn(svn)?;
        let epoch = extract_metadata_epoch(epoch)?;
        Ok(self.inner.mass_kg_at(svn, epoch))
    }

    /// Satellite centre of mass `[x, y, z]` in metres for `svn` at `epoch`.
    #[pyo3(signature = (svn, epoch))]
    fn center_of_mass_at<'py>(
        &self,
        py: Python<'py>,
        svn: &Bound<'_, PyAny>,
        epoch: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let svn = extract_svn(svn)?;
        let epoch = extract_metadata_epoch(epoch)?;
        Ok(self
            .inner
            .center_of_mass_at(svn, epoch)
            .map(|pos| np_array(py, &pos)))
    }

    /// Satellite total transmit power in watts for `svn` at `epoch`.
    #[pyo3(signature = (svn, epoch))]
    fn tx_power_w_at(
        &self,
        svn: &Bound<'_, PyAny>,
        epoch: &Bound<'_, PyAny>,
    ) -> PyResult<Option<u16>> {
        let svn = extract_svn(svn)?;
        let epoch = extract_metadata_epoch(epoch)?;
        Ok(self.inner.tx_power_w_at(svn, epoch))
    }

    /// All `SATELLITE/ECCENTRICITY` rows for `svn`, in file order.
    #[pyo3(signature = (svn))]
    fn eccentricities_of(&self, svn: &Bound<'_, PyAny>) -> PyResult<Vec<PyEccentricity>> {
        let svn = extract_svn(svn)?;
        Ok(self
            .inner
            .eccentricities_of(svn)
            .cloned()
            .map(PyEccentricity::from)
            .collect())
    }

    /// Combined metadata snapshot for `svn` at `epoch`.
    #[pyo3(signature = (svn, epoch))]
    fn identity_at(
        &self,
        svn: &Bound<'_, PyAny>,
        epoch: &Bound<'_, PyAny>,
    ) -> PyResult<Option<PySatelliteIdentity>> {
        let svn = extract_svn(svn)?;
        let epoch = extract_metadata_epoch(epoch)?;
        Ok(self
            .inner
            .identity_at(svn, epoch)
            .map(PySatelliteIdentity::from))
    }

    /// Combined metadata snapshot for the satellite holding `prn` at `epoch`.
    #[pyo3(signature = (prn, epoch))]
    fn identity_for_prn_at(
        &self,
        prn: &str,
        epoch: &Bound<'_, PyAny>,
    ) -> PyResult<Option<PySatelliteIdentity>> {
        let prn = parse_sat(prn)?;
        let epoch = extract_metadata_epoch(epoch)?;
        Ok(self
            .inner
            .identity_for_prn_at(prn, epoch)
            .map(PySatelliteIdentity::from))
    }

    /// Every satellite holding a PRN at `epoch`, ordered by PRN.
    #[pyo3(signature = (epoch))]
    fn satellites_at(&self, epoch: &Bound<'_, PyAny>) -> PyResult<Vec<PySatelliteIdentity>> {
        let epoch = extract_metadata_epoch(epoch)?;
        Ok(self
            .inner
            .satellites_at(epoch)
            .into_iter()
            .map(PySatelliteIdentity::from)
            .collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "SatelliteMetadata(identifiers={}, prn_assignments={})",
            self.inner.identifiers().len(),
            self.inner.prn_assignments().len()
        )
    }
}

/// Parse an IGS satellite metadata SINEX document from text.
#[pyfunction]
#[pyo3(signature = (text))]
fn parse_sat_metadata(text: &str) -> PyResult<PySatelliteMetadata> {
    PySatelliteMetadata::parse(text)
}

/// Load an IGS satellite metadata SINEX document from bytes or a file path.
#[pyfunction]
#[pyo3(signature = (source))]
fn load_sat_metadata(source: &Bound<'_, PyAny>) -> PyResult<PySatelliteMetadata> {
    load_sat_metadata_source(source)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let err_ty = py.get_type::<SatMetadataError>();
    err_ty.setattr("detail", py.None())?;
    m.add("SatMetadataError", err_ty)?;
    m.add_class::<PySvn>()?;
    m.add_class::<PyMetadataEpoch>()?;
    m.add_class::<PyValidity>()?;
    m.add_class::<PyTechnique>()?;
    m.add_class::<PySinexHeader>()?;
    m.add_class::<PySatelliteIdentifier>()?;
    m.add_class::<PyPrnAssignment>()?;
    m.add_class::<PyOrbitalSlot>()?;
    m.add_class::<PyFrequencyChannel>()?;
    m.add_class::<PySatelliteMass>()?;
    m.add_class::<PyCenterOfMass>()?;
    m.add_class::<PyEccentricity>()?;
    m.add_class::<PyTransmitPower>()?;
    m.add_class::<PyRawBlock>()?;
    m.add_class::<PyPrnReassignment>()?;
    m.add_class::<PySatelliteIdentity>()?;
    m.add_class::<PySatelliteMetadata>()?;
    m.add_function(wrap_pyfunction!(parse_sat_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(load_sat_metadata, m)?)?;
    Ok(())
}
