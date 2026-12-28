//! A Compact RINEX file as a sequence of typed records.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::rinex::crinex::{
    encode_stream, parse_stream, CrinexVersion, EpochRecord, ObsEpoch, ObsStream, SatRecord,
};

use crate::gil::{detached_if, LONG_TEXT};
use crate::rinex::to_crinex_err;

/// Records from which a stream takes a millisecond to write.
const LONG_STREAM: usize = 50;

/// Generation of the Compact RINEX format, which decides the form of the epoch lines.
#[pyclass(module = "sidereon._sidereon", name = "CrinexVersion", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PyCrinexVersion {
    /// CRINEX 1, for RINEX 2 files.
    V1,
    /// CRINEX 3, for RINEX 3 and 4 files.
    V3,
}

#[pymethods]
impl PyCrinexVersion {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// The recovered values of one satellite at one epoch.
///
/// `satellite` is the token of the epoch line, `values` the observations as the integers
/// the file holds, in thousandths, with `None` for a blank field, and `flags` the
/// loss-of-lock and signal-strength characters, two for each observation.
#[pyclass(
    module = "sidereon._sidereon",
    name = "CrinexSatellite",
    eq,
    frozen,
    get_all
)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyCrinexSatellite {
    satellite: String,
    values: Vec<Option<i64>>,
    flags: String,
}

#[pymethods]
impl PyCrinexSatellite {
    #[new]
    fn new(satellite: String, values: Vec<Option<i64>>, flags: String) -> Self {
        Self {
            satellite,
            values,
            flags,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "CrinexSatellite(satellite={:?}, {} values)",
            self.satellite,
            self.values.len()
        )
    }
}

/// An epoch with observations.
///
/// `descriptor` is the whole epoch line with its satellite list, `clock` the receiver clock
/// offset as the integer the file holds, and `picoseconds` the five digits a RINEX 4.02
/// epoch line has after it.
#[pyclass(
    module = "sidereon._sidereon",
    name = "CrinexEpoch",
    eq,
    frozen,
    get_all
)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyCrinexEpoch {
    descriptor: String,
    satellites: Vec<PyCrinexSatellite>,
    clock: Option<i64>,
    picoseconds: Option<String>,
}

#[pymethods]
impl PyCrinexEpoch {
    #[new]
    #[pyo3(signature = (descriptor, satellites, clock=None, picoseconds=None))]
    fn new(
        descriptor: String,
        satellites: Vec<PyCrinexSatellite>,
        clock: Option<i64>,
        picoseconds: Option<String>,
    ) -> Self {
        Self {
            descriptor,
            satellites,
            clock,
            picoseconds,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "CrinexEpoch(descriptor={:?}, {} satellites)",
            self.descriptor,
            self.satellites.len()
        )
    }
}

/// An event record: its epoch line and the lines that follow it, as they are in the file.
#[pyclass(
    module = "sidereon._sidereon",
    name = "CrinexEvent",
    eq,
    frozen,
    get_all
)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyCrinexEvent {
    descriptor: String,
    lines: Vec<String>,
}

#[pymethods]
impl PyCrinexEvent {
    #[new]
    fn new(descriptor: String, lines: Vec<String>) -> Self {
        Self { descriptor, lines }
    }

    fn __repr__(&self) -> String {
        format!(
            "CrinexEvent(descriptor={:?}, {} lines)",
            self.descriptor,
            self.lines.len()
        )
    }
}

/// A Compact RINEX observation file with its differences undone.
///
/// `header` is the RINEX header, line by line up to `END OF HEADER`, without the two lines
/// of the compact format before it. `epochs` holds a `CrinexEpoch` or a `CrinexEvent` for
/// every record. A stream that cannot be written and read back raises `ValueError`.
#[pyclass(module = "sidereon._sidereon", name = "CrinexStream", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyCrinexStream {
    inner: ObsStream,
}

fn record_from_py(item: &Bound<'_, PyAny>) -> PyResult<EpochRecord> {
    if let Ok(epoch) = item.downcast::<PyCrinexEpoch>() {
        let epoch = epoch.get();
        return Ok(EpochRecord::Obs(ObsEpoch {
            descriptor: epoch.descriptor.clone(),
            clock: epoch.clock,
            picoseconds: epoch.picoseconds.clone(),
            sats: epoch
                .satellites
                .iter()
                .map(|satellite| SatRecord {
                    sv: satellite.satellite.clone(),
                    values: satellite.values.clone(),
                    flags: satellite.flags.clone(),
                })
                .collect(),
        }));
    }
    if let Ok(event) = item.downcast::<PyCrinexEvent>() {
        let event = event.get();
        return Ok(EpochRecord::Event {
            descriptor: event.descriptor.clone(),
            lines: event.lines.clone(),
        });
    }
    Err(PyTypeError::new_err(
        "epochs must hold CrinexEpoch or CrinexEvent",
    ))
}

fn record_to_py(py: Python<'_>, record: &EpochRecord) -> PyResult<PyObject> {
    Ok(match record {
        EpochRecord::Obs(epoch) => Py::new(
            py,
            PyCrinexEpoch {
                descriptor: epoch.descriptor.clone(),
                satellites: epoch
                    .sats
                    .iter()
                    .map(|satellite| PyCrinexSatellite {
                        satellite: satellite.sv.clone(),
                        values: satellite.values.clone(),
                        flags: satellite.flags.clone(),
                    })
                    .collect(),
                clock: epoch.clock,
                picoseconds: epoch.picoseconds.clone(),
            },
        )?
        .into_any(),
        EpochRecord::Event { descriptor, lines } => Py::new(
            py,
            PyCrinexEvent {
                descriptor: descriptor.clone(),
                lines: lines.clone(),
            },
        )?
        .into_any(),
    })
}

#[pymethods]
impl PyCrinexStream {
    #[new]
    fn new(
        version: PyCrinexVersion,
        header: Vec<String>,
        epochs: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let inner = ObsStream {
            version: match version {
                PyCrinexVersion::V1 => CrinexVersion::V1,
                PyCrinexVersion::V3 => CrinexVersion::V3,
            },
            header,
            epochs: epochs
                .iter()
                .map(record_from_py)
                .collect::<PyResult<Vec<_>>>()?,
        };
        let read = detached_if(inner.epochs.len() >= LONG_STREAM, || {
            parse_stream(&encode_stream(&inner))
        })
        .map_err(|error| {
            PyValueError::new_err(format!("the format cannot hold this stream: {error}"))
        })?;
        if read != inner {
            return Err(PyValueError::new_err(
                "the format cannot hold this stream: it reads back with other values",
            ));
        }
        Ok(Self { inner })
    }

    /// Read a Compact RINEX file. Raises `CrinexParseError` for malformed text.
    #[staticmethod]
    fn parse(text: &str) -> PyResult<Self> {
        detached_if(text.len() >= LONG_TEXT, || parse_stream(text))
            .map(|inner| Self { inner })
            .map_err(to_crinex_err)
    }

    #[getter]
    fn version(&self) -> PyCrinexVersion {
        match self.inner.version {
            CrinexVersion::V1 => PyCrinexVersion::V1,
            CrinexVersion::V3 => PyCrinexVersion::V3,
        }
    }

    #[getter]
    fn header(&self) -> Vec<String> {
        self.inner.header.clone()
    }

    #[getter]
    fn epochs(&self, py: Python<'_>) -> PyResult<Vec<PyObject>> {
        self.inner
            .epochs
            .iter()
            .map(|record| record_to_py(py, record))
            .collect()
    }

    /// The stream as Compact RINEX text.
    ///
    /// Every value is written whole, without differences to the epoch before. The text is
    /// longer than that of the usual tools and decodes to the same observation file.
    fn encode(&self) -> String {
        detached_if(self.inner.epochs.len() >= LONG_STREAM, || {
            encode_stream(&self.inner)
        })
    }

    fn __len__(&self) -> usize {
        self.inner.epochs.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "CrinexStream(version={:?}, {} records)",
            self.version(),
            self.inner.epochs.len()
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCrinexVersion>()?;
    m.add_class::<PyCrinexSatellite>()?;
    m.add_class::<PyCrinexEpoch>()?;
    m.add_class::<PyCrinexEvent>()?;
    m.add_class::<PyCrinexStream>()?;
    Ok(())
}
