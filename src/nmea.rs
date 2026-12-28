//! NMEA parser and accumulator binding.
//!
//! This module wraps the core sans-I/O NMEA parser. It exposes the pieces that
//! callers need for rover feeds without duplicating sentence parsing in Python.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::nmea::{
    self as core, group_epochs as core_group_epochs, parse_nmea as core_parse_nmea,
    parse_sentence as core_parse_sentence, write_gga as core_write_gga, Diagnostics, EpochSnapshot,
    Gga, GgaQuality, NmeaAccumulator, NmeaBody, NmeaChunkOutput, NmeaSentence, NmeaTalker,
    NmeaTime,
};
use sidereon_core::Wgs84Geodetic;

/// The engine raises a smaller limit to this one.
const MIN_SENTENCES_PER_EPOCH: usize = 16;

fn to_nmea_err<E: std::fmt::Display>(err: E) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn talker_code(talker: NmeaTalker) -> String {
    match talker.code() {
        Ok(code) => String::from_utf8_lossy(&code).into_owned(),
        Err(_) => "??".to_string(),
    }
}

fn sentence_kind(sentence: &NmeaSentence) -> &'static str {
    match sentence.body {
        NmeaBody::Gga(_) => "GGA",
        NmeaBody::Rmc(_) => "RMC",
        NmeaBody::Gsa(_) => "GSA",
        NmeaBody::Gsv(_) => "GSV",
        NmeaBody::Gst(_) => "GST",
        NmeaBody::Vtg(_) => "VTG",
        NmeaBody::Gll(_) => "GLL",
        NmeaBody::Zda(_) => "ZDA",
    }
}

fn quality(value: u8) -> GgaQuality {
    match value {
        0 => GgaQuality::Invalid,
        1 => GgaQuality::GpsSps,
        2 => GgaQuality::Differential,
        3 => GgaQuality::Pps,
        4 => GgaQuality::RtkFixed,
        5 => GgaQuality::RtkFloat,
        6 => GgaQuality::Estimated,
        7 => GgaQuality::Manual,
        8 => GgaQuality::Simulator,
        other => GgaQuality::Other(other),
    }
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaGga")]
#[derive(Clone)]
pub struct PyNmeaGga {
    inner: Gga,
}

#[pymethods]
impl PyNmeaGga {
    /// The fields of a GGA sentence, for `write_gga_fields`. A field that is not stated is
    /// left empty.
    ///
    /// `time` is hour, minute, second, nanosecond and the number of decimals, which a
    /// sentence has two of. `altitude_msl_m` is above mean sea level and
    /// `geoid_separation_m` the height of that level above the ellipsoid.
    /// `minute_decimals`, up to 9, is the number of decimals of the minutes of the
    /// coordinates.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, time=None, lat_deg=None, lon_deg=None, quality=None, satellites_used=None, hdop=None, altitude_msl_m=None, geoid_separation_m=None, differential_age_s=None, differential_station_id=None, minute_decimals=7))]
    fn new(
        time: Option<TimeFields>,
        lat_deg: Option<f64>,
        lon_deg: Option<f64>,
        quality: Option<u8>,
        satellites_used: Option<u8>,
        hdop: Option<f64>,
        altitude_msl_m: Option<f64>,
        geoid_separation_m: Option<f64>,
        differential_age_s: Option<f64>,
        differential_station_id: Option<u16>,
        minute_decimals: u8,
    ) -> PyResult<Self> {
        for (name, value) in [("hdop", hdop), ("differential_age_s", differential_age_s)] {
            if value.is_some_and(|value| !(value.is_finite() && value >= 0.0)) {
                return Err(PyValueError::new_err(format!(
                    "{name} must be finite and not negative"
                )));
            }
        }
        for (name, value) in [
            ("altitude_msl_m", altitude_msl_m),
            ("geoid_separation_m", geoid_separation_m),
        ] {
            if value.is_some_and(|value| !value.is_finite()) {
                return Err(PyValueError::new_err(format!("{name} must be finite")));
            }
        }
        if satellites_used.is_some_and(|count| count > 99) {
            return Err(PyValueError::new_err("satellites_used must be at most 99"));
        }
        if differential_station_id.is_some_and(|station| station > 9999) {
            return Err(PyValueError::new_err(
                "differential_station_id must be at most 9999",
            ));
        }
        if time.is_some_and(|(hour, minute, second, nanos, _)| {
            hour > 23 || minute > 59 || second > 60 || nanos > 999_999_999
        }) {
            return Err(PyValueError::new_err("time is not a time of day"));
        }
        let coordinate = |name: &str, degrees: Option<f64>, is_latitude| {
            degrees
                .map(|value| {
                    core::NmeaCoordinate::from_degrees(value, is_latitude, minute_decimals)
                })
                .transpose()
                .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))
        };
        if minute_decimals > 9 {
            return Err(PyValueError::new_err("minute_decimals must be at most 9"));
        }
        Ok(Self {
            inner: Gga {
                time: time.map(nmea_time),
                latitude: coordinate("lat_deg", lat_deg, true)?,
                longitude: coordinate("lon_deg", lon_deg, false)?,
                quality: quality.map(self::quality),
                satellites_used,
                hdop,
                altitude_msl_m,
                geoid_separation_m,
                differential_age_s,
                differential_station_id,
            },
        })
    }

    #[getter]
    fn time(&self) -> Option<(u8, u8, u8, u32, u8)> {
        self.inner
            .time
            .map(|t| (t.hour, t.minute, t.second, t.nanos, t.decimals))
    }

    #[getter]
    fn lat_deg(&self) -> Option<f64> {
        self.inner.latitude.map(|value| value.degrees_f64())
    }

    #[getter]
    fn lon_deg(&self) -> Option<f64> {
        self.inner.longitude.map(|value| value.degrees_f64())
    }

    #[getter]
    fn quality(&self) -> Option<u8> {
        self.inner.quality.map(GgaQuality::value)
    }

    #[getter]
    fn satellites_used(&self) -> Option<u8> {
        self.inner.satellites_used
    }

    #[getter]
    fn hdop(&self) -> Option<f64> {
        self.inner.hdop
    }

    #[getter]
    fn altitude_msl_m(&self) -> Option<f64> {
        self.inner.altitude_msl_m
    }

    #[getter]
    fn geoid_separation_m(&self) -> Option<f64> {
        self.inner.geoid_separation_m
    }

    #[getter]
    fn differential_age_s(&self) -> Option<f64> {
        self.inner.differential_age_s
    }

    #[getter]
    fn differential_station_id(&self) -> Option<u16> {
        self.inner.differential_station_id
    }

    fn __repr__(&self) -> String {
        format!(
            "NmeaGga(lat_deg={:?}, lon_deg={:?}, quality={:?})",
            self.lat_deg(),
            self.lon_deg(),
            self.quality()
        )
    }
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaSentence")]
#[derive(Clone)]
pub struct PyNmeaSentence {
    inner: NmeaSentence,
}

#[pymethods]
impl PyNmeaSentence {
    #[getter]
    fn talker(&self) -> String {
        talker_code(self.inner.talker)
    }

    #[getter]
    fn kind(&self) -> &'static str {
        sentence_kind(&self.inner)
    }

    #[getter]
    fn gga(&self) -> Option<PyNmeaGga> {
        match &self.inner.body {
            NmeaBody::Gga(gga) => Some(PyNmeaGga { inner: gga.clone() }),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "NmeaSentence(talker={:?}, kind={:?})",
            self.talker(),
            self.kind()
        )
    }
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaEpochSnapshot")]
#[derive(Clone)]
pub struct PyNmeaEpochSnapshot {
    inner: EpochSnapshot,
}

#[pymethods]
impl PyNmeaEpochSnapshot {
    #[getter]
    fn time(&self) -> Option<(u8, u8, u8, u32, u8)> {
        self.inner
            .time_of_day
            .map(|t| (t.hour, t.minute, t.second, t.nanos, t.decimals))
    }

    #[getter]
    fn date(&self) -> Option<(u16, u8, u8)> {
        self.inner.date.map(|d| (d.year, d.month, d.day))
    }

    #[getter]
    fn gga(&self) -> Option<PyNmeaGga> {
        self.inner
            .gga
            .as_ref()
            .map(|gga| PyNmeaGga { inner: gga.clone() })
    }

    #[getter]
    fn position_geodetic(&self) -> Option<(f64, f64, f64)> {
        self.inner.position().map(|position| {
            (
                position.lat_rad.to_degrees(),
                position.lon_rad.to_degrees(),
                position.height_m,
            )
        })
    }

    #[getter]
    fn pdop(&self) -> Option<f64> {
        self.inner.pdop()
    }

    #[getter]
    fn hdop(&self) -> Option<f64> {
        self.inner.hdop()
    }

    #[getter]
    fn vdop(&self) -> Option<f64> {
        self.inner.vdop()
    }

    #[getter]
    fn satellites_in_view(&self) -> usize {
        self.inner.satellites_in_view()
    }

    #[getter]
    fn sentence_count(&self) -> usize {
        self.inner.sentence_count
    }

    #[getter]
    fn diagnostics(&self) -> crate::format_diagnostics::PyFormatDiagnostics {
        crate::format_diagnostics::PyFormatDiagnostics::from_inner(self.inner.diagnostics.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "NmeaEpochSnapshot(sentence_count={})",
            self.inner.sentence_count
        )
    }
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaLog")]
#[derive(Clone)]
pub struct PyNmeaLog {
    sentences: Vec<NmeaSentence>,
    diagnostics: Diagnostics,
}

#[pymethods]
impl PyNmeaLog {
    #[getter]
    fn sentences(&self) -> Vec<PyNmeaSentence> {
        self.sentences
            .iter()
            .cloned()
            .map(|inner| PyNmeaSentence { inner })
            .collect()
    }

    #[getter]
    fn diagnostics(&self) -> crate::format_diagnostics::PyFormatDiagnostics {
        crate::format_diagnostics::PyFormatDiagnostics::from_inner(self.diagnostics.clone())
    }

    fn group_epochs(&self) -> Vec<PyNmeaEpochSnapshot> {
        let log = sidereon_core::nmea::NmeaLog {
            sentences: self.sentences.clone(),
        };
        core_group_epochs(&log)
            .into_iter()
            .map(|inner| PyNmeaEpochSnapshot { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!("NmeaLog(sentences={})", self.sentences.len())
    }
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaChunkOutput")]
#[derive(Clone)]
pub struct PyNmeaChunkOutput {
    inner: NmeaChunkOutput,
}

#[pymethods]
impl PyNmeaChunkOutput {
    #[getter]
    fn snapshots(&self) -> Vec<PyNmeaEpochSnapshot> {
        self.inner
            .snapshots
            .iter()
            .cloned()
            .map(|inner| PyNmeaEpochSnapshot { inner })
            .collect()
    }

    #[getter]
    fn sentences(&self) -> Vec<PyNmeaSentence> {
        self.inner
            .sentences
            .iter()
            .cloned()
            .map(|inner| PyNmeaSentence { inner })
            .collect()
    }

    #[getter]
    fn diagnostics(&self) -> crate::format_diagnostics::PyFormatDiagnostics {
        crate::format_diagnostics::PyFormatDiagnostics::from_inner(self.inner.diagnostics.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "NmeaChunkOutput(sentences={}, snapshots={})",
            self.inner.sentences.len(),
            self.inner.snapshots.len()
        )
    }
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaAccumulator")]
pub struct PyNmeaAccumulator {
    inner: NmeaAccumulator,
}

#[pymethods]
impl PyNmeaAccumulator {
    /// `start_date`, year, month and day, is the date of the epochs before the first
    /// sentence with a date. `max_sentences_per_epoch`, at least 16, closes an epoch with a
    /// warning.
    #[new]
    #[pyo3(signature = (max_sentences_per_epoch=None, *, start_date=None))]
    fn new(
        max_sentences_per_epoch: Option<usize>,
        start_date: Option<(u16, u8, u8)>,
    ) -> PyResult<Self> {
        let mut inner = match start_date {
            Some((year, month, day)) => NmeaAccumulator::with_date(
                core::NmeaDate::new(year, month, day).map_err(to_nmea_err)?,
            ),
            None => NmeaAccumulator::new(),
        };
        if let Some(max) = max_sentences_per_epoch {
            if max < MIN_SENTENCES_PER_EPOCH {
                return Err(PyValueError::new_err(format!(
                    "max_sentences_per_epoch must be at least {MIN_SENTENCES_PER_EPOCH}"
                )));
            }
            inner = inner.with_max_sentences_per_epoch(max);
        }
        Ok(Self { inner })
    }

    fn push_bytes(&mut self, chunk: &[u8]) -> PyNmeaChunkOutput {
        PyNmeaChunkOutput {
            inner: self.inner.push_bytes(chunk),
        }
    }

    fn finish(&mut self) -> Option<PyNmeaEpochSnapshot> {
        self.inner
            .finish()
            .map(|inner| PyNmeaEpochSnapshot { inner })
    }

    /// Finish buffered input and return every final sentence, epoch snapshot,
    /// and parser diagnostic. Unlike `finish`, this preserves all results
    /// produced from an unterminated final line.
    fn finish_with_output(&mut self) -> PyNmeaChunkOutput {
        PyNmeaChunkOutput {
            inner: self.inner.finish_with_output(),
        }
    }

    fn retained_len(&self) -> usize {
        self.inner.retained_len()
    }

    fn __repr__(&self) -> String {
        format!(
            "NmeaAccumulator(retained_len={})",
            self.inner.retained_len()
        )
    }
}

#[pyfunction]
fn parse_nmea_sentence(line: &str) -> PyResult<PyNmeaSentence> {
    core_parse_sentence(line)
        .map(|parsed| PyNmeaSentence {
            inner: parsed.value,
        })
        .map_err(to_nmea_err)
}

#[pyfunction]
fn parse_nmea(data: &[u8]) -> PyNmeaLog {
    let parsed = core_parse_nmea(data);
    PyNmeaLog {
        sentences: parsed.value.sentences,
        diagnostics: parsed.diagnostics,
    }
}

#[pyfunction]
#[pyo3(signature = (
    lat_deg,
    lon_deg,
    height_m,
    utc_seconds_of_day,
    *,
    fix_quality=sidereon_core::ntrip::GgaPosition::default().fix_quality,
    num_satellites=sidereon_core::ntrip::GgaPosition::default().num_satellites,
    hdop=sidereon_core::ntrip::GgaPosition::default().hdop,
    talker="GP",
), text_signature = "(lat_deg, lon_deg, height_m, utc_seconds_of_day, *, fix_quality=1, num_satellites=10, hdop=1.0, talker=\"GP\")")]
#[allow(clippy::too_many_arguments)]
fn write_gga(
    lat_deg: f64,
    lon_deg: f64,
    height_m: f64,
    utc_seconds_of_day: f64,
    fix_quality: u8,
    num_satellites: u8,
    hdop: f64,
    talker: &str,
) -> PyResult<String> {
    let position = Wgs84Geodetic::new(lat_deg.to_radians(), lon_deg.to_radians(), height_m)
        .map_err(to_nmea_err)?;
    let time =
        NmeaTime::from_seconds_of_day_floor_centis(utc_seconds_of_day).map_err(to_nmea_err)?;
    let gga = Gga::vrs_position(
        position,
        time,
        quality(fix_quality),
        num_satellites,
        hdop,
        7,
    )
    .map_err(to_nmea_err)?;
    core_write_gga(NmeaTalker::parse(talker), &gga).map_err(to_nmea_err)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNmeaGga>()?;
    m.add_class::<PyNmeaSentence>()?;
    m.add_class::<PyNmeaEpochSnapshot>()?;
    m.add_class::<PyNmeaLog>()?;
    m.add_class::<PyNmeaChunkOutput>()?;
    m.add_class::<PyNmeaAccumulator>()?;
    m.add_function(wrap_pyfunction!(parse_nmea_sentence, m)?)?;
    m.add_function(wrap_pyfunction!(parse_nmea, m)?)?;
    m.add_function(wrap_pyfunction!(write_gga, m)?)?;
    m.add_function(wrap_pyfunction!(write_gga_fields, m)?)?;
    m.add_class::<PyNmeaGns>()?;
    m.add_class::<PyNmeaHdt>()?;
    m.add_class::<PyNmeaThs>()?;
    m.add_class::<PyNmeaRot>()?;
    m.add_class::<PyNmeaVtg>()?;
    m.add_class::<PyNmeaGst>()?;
    m.add_class::<PyNmeaParseOptions>()?;
    m.add_class::<PyNmeaChecksumState>()?;
    m.add_class::<PyProprietarySentence>()?;
    m.add_class::<PyNmeaMessage>()?;
    m.add_class::<PyNmeaMessageLog>()?;
    m.add_function(wrap_pyfunction!(write_gns, m)?)?;
    m.add_function(wrap_pyfunction!(write_hdt, m)?)?;
    m.add_function(wrap_pyfunction!(write_ths, m)?)?;
    m.add_function(wrap_pyfunction!(write_rot, m)?)?;
    m.add_function(wrap_pyfunction!(write_vtg, m)?)?;
    m.add_function(wrap_pyfunction!(write_gst, m)?)?;
    m.add_function(wrap_pyfunction!(write_proprietary, m)?)?;
    m.add_function(wrap_pyfunction!(parse_nmea_message, m)?)?;
    m.add_function(wrap_pyfunction!(parse_nmea_messages, m)?)?;
    Ok(())
}

type TimeFields = (u8, u8, u8, u32, u8);

fn nmea_time(fields: TimeFields) -> NmeaTime {
    let (hour, minute, second, nanos, decimals) = fields;
    NmeaTime {
        hour,
        minute,
        second,
        nanos,
        decimals,
    }
}

fn time_fields(time: NmeaTime) -> TimeFields {
    (
        time.hour,
        time.minute,
        time.second,
        time.nanos,
        time.decimals,
    )
}

/// Options controlling proprietary passthrough and checksum requirements.
#[pyclass(module = "sidereon._sidereon", name = "NmeaParseOptions", frozen)]
struct PyNmeaParseOptions(core::NmeaParseOptions);

#[pymethods]
impl PyNmeaParseOptions {
    #[new]
    #[pyo3(signature = (*, allow_proprietary=sidereon_core::nmea::NmeaParseOptions::default().allow_proprietary, require_checksum=sidereon_core::nmea::NmeaParseOptions::default().require_checksum), text_signature = "(*, allow_proprietary=True, require_checksum=False)")]
    fn new(allow_proprietary: bool, require_checksum: bool) -> Self {
        Self(
            core::NmeaParseOptions::new()
                .with_proprietary(allow_proprietary)
                .with_require_checksum(require_checksum),
        )
    }

    #[getter]
    fn allow_proprietary(&self) -> bool {
        self.0.allow_proprietary
    }

    #[getter]
    fn require_checksum(&self) -> bool {
        self.0.require_checksum
    }
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaChecksumState", frozen, eq)]
#[derive(Clone, PartialEq, Eq)]
struct PyNmeaChecksumState(core::NmeaChecksumState);

#[pymethods]
impl PyNmeaChecksumState {
    #[getter]
    fn is_present(&self) -> bool {
        self.0.is_present()
    }

    #[getter]
    fn checksum_byte(&self) -> u8 {
        self.0.checksum_byte()
    }
}

#[pyclass(
    module = "sidereon._sidereon",
    name = "ProprietarySentence",
    frozen,
    eq
)]
#[derive(Clone, PartialEq, Eq)]
struct PyProprietarySentence(core::ProprietarySentence);

#[pymethods]
impl PyProprietarySentence {
    #[new]
    #[pyo3(signature = (talker, fields, *, checksum=true))]
    fn new(talker: String, fields: Vec<String>, checksum: bool) -> PyResult<Self> {
        let value = if checksum {
            core::ProprietarySentence::new(talker, fields)
        } else {
            core::ProprietarySentence::without_checksum(talker, fields)
        };
        value.map(Self).map_err(to_nmea_err)
    }

    #[getter]
    fn talker(&self) -> &str {
        &self.0.talker
    }

    #[getter]
    fn fields(&self) -> Vec<String> {
        self.0.fields.clone()
    }

    #[getter]
    fn checksum(&self) -> PyNmeaChecksumState {
        PyNmeaChecksumState(self.0.checksum)
    }

    #[getter]
    fn manufacturer_id(&self) -> Option<&str> {
        self.0.manufacturer_id()
    }

    #[getter]
    fn sentence_code(&self) -> &str {
        self.0.sentence_code()
    }
}

#[pyfunction]
fn write_proprietary(sentence: &PyProprietarySentence) -> PyResult<String> {
    core::write_proprietary(&sentence.0).map_err(to_nmea_err)
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaGns", frozen, eq)]
#[derive(Clone, PartialEq)]
struct PyNmeaGns(core::Gns);

#[pymethods]
impl PyNmeaGns {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, time=None, lat_deg=None, lon_deg=None, mode_indicator="", satellites_used=None, hdop=None, altitude_msl_m=None, geoid_separation_m=None, differential_age_s=None, differential_station_id=None, navigational_status=None))]
    fn new(
        time: Option<TimeFields>,
        lat_deg: Option<f64>,
        lon_deg: Option<f64>,
        mode_indicator: &str,
        satellites_used: Option<u8>,
        hdop: Option<f64>,
        altitude_msl_m: Option<f64>,
        geoid_separation_m: Option<f64>,
        differential_age_s: Option<f64>,
        differential_station_id: Option<u16>,
        navigational_status: Option<char>,
    ) -> PyResult<Self> {
        let mut record = core::Gns::new();
        record.time = time.map(nmea_time);
        record.latitude = lat_deg
            .map(|value| core::NmeaCoordinate::from_degrees(value, true, 7))
            .transpose()
            .map_err(to_nmea_err)?;
        record.longitude = lon_deg
            .map(|value| core::NmeaCoordinate::from_degrees(value, false, 7))
            .transpose()
            .map_err(to_nmea_err)?;
        record.mode_indicator = mode_indicator
            .chars()
            .map(core::GnsMode::from_char)
            .collect();
        record.satellites_used = satellites_used;
        record.hdop = hdop;
        record.altitude_msl_m = altitude_msl_m;
        record.geoid_separation_m = geoid_separation_m;
        record.differential_age_s = differential_age_s;
        record.differential_station_id = differential_station_id;
        record.navigational_status = navigational_status;
        Ok(Self(record))
    }

    #[getter]
    fn time(&self) -> Option<TimeFields> {
        self.0.time.map(time_fields)
    }

    #[getter]
    fn lat_deg(&self) -> Option<f64> {
        self.0.latitude.map(|position| position.degrees_f64())
    }

    #[getter]
    fn lon_deg(&self) -> Option<f64> {
        self.0.longitude.map(|position| position.degrees_f64())
    }

    #[getter]
    fn mode_indicator(&self) -> String {
        self.0
            .mode_indicator
            .iter()
            .map(|mode| mode.as_char())
            .collect()
    }

    fn mode_for_system(&self, system: crate::marshal::PyGnssSystem) -> Option<char> {
        self.0
            .mode_for_system(system.into())
            .map(core::GnsMode::as_char)
    }

    #[getter]
    fn satellites_used(&self) -> Option<u8> {
        self.0.satellites_used
    }

    #[getter]
    fn hdop(&self) -> Option<f64> {
        self.0.hdop
    }

    #[getter]
    fn altitude_msl_m(&self) -> Option<f64> {
        self.0.altitude_msl_m
    }

    #[getter]
    fn geoid_separation_m(&self) -> Option<f64> {
        self.0.geoid_separation_m
    }

    #[getter]
    fn differential_age_s(&self) -> Option<f64> {
        self.0.differential_age_s
    }

    #[getter]
    fn differential_station_id(&self) -> Option<u16> {
        self.0.differential_station_id
    }

    #[getter]
    fn navigational_status(&self) -> Option<char> {
        self.0.navigational_status
    }
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaHdt", frozen, eq)]
#[derive(Clone, PartialEq)]
struct PyNmeaHdt(core::Hdt);

#[pymethods]
impl PyNmeaHdt {
    #[new]
    #[pyo3(signature = (heading_true_deg=None))]
    fn new(heading_true_deg: Option<f64>) -> PyResult<Self> {
        core::Hdt::new(heading_true_deg)
            .map(Self)
            .map_err(to_nmea_err)
    }

    #[getter]
    fn heading_true_deg(&self) -> Option<f64> {
        self.0.heading_true_deg
    }
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaThs", frozen, eq)]
#[derive(Clone, PartialEq)]
struct PyNmeaThs(core::Ths);

#[pymethods]
impl PyNmeaThs {
    #[new]
    #[pyo3(signature = (heading_true_deg=None, mode=None))]
    fn new(heading_true_deg: Option<f64>, mode: Option<char>) -> PyResult<Self> {
        core::Ths::new(heading_true_deg, mode.map(core::ThsMode::from_char))
            .map(Self)
            .map_err(to_nmea_err)
    }

    #[getter]
    fn heading_true_deg(&self) -> Option<f64> {
        self.0.heading_true_deg
    }

    #[getter]
    fn mode(&self) -> Option<char> {
        self.0.mode.map(core::ThsMode::as_char)
    }
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaRot", frozen, eq)]
#[derive(Clone, PartialEq)]
struct PyNmeaRot(core::Rot);

#[pymethods]
impl PyNmeaRot {
    #[new]
    #[pyo3(signature = (rate_of_turn_deg_min=None, status=None))]
    fn new(rate_of_turn_deg_min: Option<f64>, status: Option<char>) -> PyResult<Self> {
        core::Rot::new(
            rate_of_turn_deg_min,
            status.map(|status| match status {
                'A' => core::RmcStatus::Valid,
                'V' => core::RmcStatus::Warning,
                other => core::RmcStatus::Other(other),
            }),
        )
        .map(Self)
        .map_err(to_nmea_err)
    }

    #[getter]
    fn rate_of_turn_deg_min(&self) -> Option<f64> {
        self.0.rate_of_turn_deg_min
    }

    #[getter]
    fn status(&self) -> Option<char> {
        self.0.status.map(|status| match status {
            core::RmcStatus::Valid => 'A',
            core::RmcStatus::Warning => 'V',
            core::RmcStatus::Other(value) => value,
        })
    }
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaVtg", frozen, eq)]
#[derive(Clone, PartialEq)]
struct PyNmeaVtg(core::Vtg);

#[pymethods]
impl PyNmeaVtg {
    #[new]
    #[pyo3(signature = (*, course_true_deg=None, course_magnetic_deg=None, speed_kn=None, speed_kmh=None, faa_mode=None))]
    fn new(
        course_true_deg: Option<f64>,
        course_magnetic_deg: Option<f64>,
        speed_kn: Option<f64>,
        speed_kmh: Option<f64>,
        faa_mode: Option<char>,
    ) -> Self {
        Self(core::Vtg {
            course_true_deg,
            course_magnetic_deg,
            speed_kn,
            speed_kmh,
            faa_mode,
        })
    }

    #[getter]
    fn course_true_deg(&self) -> Option<f64> {
        self.0.course_true_deg
    }

    #[getter]
    fn course_magnetic_deg(&self) -> Option<f64> {
        self.0.course_magnetic_deg
    }

    #[getter]
    fn speed_kn(&self) -> Option<f64> {
        self.0.speed_kn
    }

    #[getter]
    fn speed_kmh(&self) -> Option<f64> {
        self.0.speed_kmh
    }

    #[getter]
    fn faa_mode(&self) -> Option<char> {
        self.0.faa_mode
    }
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaGst", frozen, eq)]
#[derive(Clone, PartialEq)]
struct PyNmeaGst(core::Gst);

#[pymethods]
impl PyNmeaGst {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, time=None, rms_range_residual_m=None, semi_major_error_m=None, semi_minor_error_m=None, orientation_deg=None, latitude_sigma_m=None, longitude_sigma_m=None, altitude_sigma_m=None))]
    fn new(
        time: Option<TimeFields>,
        rms_range_residual_m: Option<f64>,
        semi_major_error_m: Option<f64>,
        semi_minor_error_m: Option<f64>,
        orientation_deg: Option<f64>,
        latitude_sigma_m: Option<f64>,
        longitude_sigma_m: Option<f64>,
        altitude_sigma_m: Option<f64>,
    ) -> Self {
        Self(core::Gst {
            time: time.map(nmea_time),
            rms_range_residual_m,
            semi_major_error_m,
            semi_minor_error_m,
            orientation_deg,
            latitude_sigma_m,
            longitude_sigma_m,
            altitude_sigma_m,
        })
    }

    #[getter]
    fn time(&self) -> Option<TimeFields> {
        self.0.time.map(time_fields)
    }

    #[getter]
    fn rms_range_residual_m(&self) -> Option<f64> {
        self.0.rms_range_residual_m
    }

    #[getter]
    fn semi_major_error_m(&self) -> Option<f64> {
        self.0.semi_major_error_m
    }

    #[getter]
    fn semi_minor_error_m(&self) -> Option<f64> {
        self.0.semi_minor_error_m
    }

    #[getter]
    fn orientation_deg(&self) -> Option<f64> {
        self.0.orientation_deg
    }

    #[getter]
    fn latitude_sigma_m(&self) -> Option<f64> {
        self.0.latitude_sigma_m
    }

    #[getter]
    fn longitude_sigma_m(&self) -> Option<f64> {
        self.0.longitude_sigma_m
    }

    #[getter]
    fn altitude_sigma_m(&self) -> Option<f64> {
        self.0.altitude_sigma_m
    }
}

/// Write a GGA sentence from its fields, with checksum, CR and LF.
///
/// `write_gga` writes one for a position; it puts the ellipsoidal height in the field of the
/// altitude and 0 in that of the geoid separation.
#[pyfunction]
#[pyo3(signature = (sentence, *, talker="GP"))]
fn write_gga_fields(sentence: &PyNmeaGga, talker: &str) -> PyResult<String> {
    core_write_gga(NmeaTalker::parse(talker), &sentence.inner).map_err(to_nmea_err)
}

#[pyfunction]
#[pyo3(signature = (sentence, *, talker="GN"))]
fn write_gns(sentence: &PyNmeaGns, talker: &str) -> PyResult<String> {
    core::write_gns(NmeaTalker::parse(talker), &sentence.0).map_err(to_nmea_err)
}

#[pyfunction]
#[pyo3(signature = (sentence, *, talker="GP"))]
fn write_hdt(sentence: &PyNmeaHdt, talker: &str) -> PyResult<String> {
    core::write_hdt(NmeaTalker::parse(talker), &sentence.0).map_err(to_nmea_err)
}

#[pyfunction]
#[pyo3(signature = (sentence, *, talker="GP"))]
fn write_ths(sentence: &PyNmeaThs, talker: &str) -> PyResult<String> {
    core::write_ths(NmeaTalker::parse(talker), &sentence.0).map_err(to_nmea_err)
}

#[pyfunction]
#[pyo3(signature = (sentence, *, talker="GP"))]
fn write_rot(sentence: &PyNmeaRot, talker: &str) -> PyResult<String> {
    core::write_rot(NmeaTalker::parse(talker), &sentence.0).map_err(to_nmea_err)
}

#[pyfunction]
#[pyo3(signature = (sentence, *, talker="GP"))]
fn write_vtg(sentence: &PyNmeaVtg, talker: &str) -> PyResult<String> {
    core::write_vtg(NmeaTalker::parse(talker), &sentence.0).map_err(to_nmea_err)
}

#[pyfunction]
#[pyo3(signature = (sentence, *, talker="GP"))]
fn write_gst(sentence: &PyNmeaGst, talker: &str) -> PyResult<String> {
    core::write_gst(NmeaTalker::parse(talker), &sentence.0).map_err(to_nmea_err)
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaMessage", frozen)]
struct PyNmeaMessage(core::NmeaMessage);

#[pymethods]
impl PyNmeaMessage {
    #[getter]
    fn talker(&self) -> Option<String> {
        self.0.talker.map(talker_code)
    }

    #[getter]
    fn checksum(&self) -> PyNmeaChecksumState {
        PyNmeaChecksumState(self.0.checksum)
    }

    #[getter]
    fn kind(&self) -> &'static str {
        use core::NmeaMessageBody::*;
        match &self.0.body {
            Gga(_) => "GGA",
            Rmc(_) => "RMC",
            Gsa(_) => "GSA",
            Gsv(_) => "GSV",
            Gll(_) => "GLL",
            Zda(_) => "ZDA",
            Gns(_) => "GNS",
            Hdt(_) => "HDT",
            Ths(_) => "THS",
            Rot(_) => "ROT",
            Vtg(_) => "VTG",
            Gst(_) => "GST",
            Proprietary(_) => "PROPRIETARY",
            _ => "UNKNOWN",
        }
    }

    #[pyo3(name = "into_sentence")]
    fn to_legacy_sentence(&self) -> Option<PyNmeaSentence> {
        self.0
            .clone()
            .into_sentence()
            .map(|inner| PyNmeaSentence { inner })
    }

    #[getter]
    fn gns(&self) -> Option<PyNmeaGns> {
        match &self.0.body {
            core::NmeaMessageBody::Gns(value) => Some(PyNmeaGns(value.clone())),
            _ => None,
        }
    }

    #[getter]
    fn hdt(&self) -> Option<PyNmeaHdt> {
        match &self.0.body {
            core::NmeaMessageBody::Hdt(value) => Some(PyNmeaHdt(value.clone())),
            _ => None,
        }
    }

    #[getter]
    fn ths(&self) -> Option<PyNmeaThs> {
        match &self.0.body {
            core::NmeaMessageBody::Ths(value) => Some(PyNmeaThs(value.clone())),
            _ => None,
        }
    }

    #[getter]
    fn rot(&self) -> Option<PyNmeaRot> {
        match &self.0.body {
            core::NmeaMessageBody::Rot(value) => Some(PyNmeaRot(value.clone())),
            _ => None,
        }
    }

    #[getter]
    fn vtg(&self) -> Option<PyNmeaVtg> {
        match &self.0.body {
            core::NmeaMessageBody::Vtg(value) => Some(PyNmeaVtg(value.clone())),
            _ => None,
        }
    }

    #[getter]
    fn gst(&self) -> Option<PyNmeaGst> {
        match &self.0.body {
            core::NmeaMessageBody::Gst(value) => Some(PyNmeaGst(value.clone())),
            _ => None,
        }
    }

    #[getter]
    fn proprietary(&self) -> Option<PyProprietarySentence> {
        match &self.0.body {
            core::NmeaMessageBody::Proprietary(value) => Some(PyProprietarySentence(value.clone())),
            _ => None,
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "NmeaMessageLog", frozen)]
struct PyNmeaMessageLog {
    messages: Vec<core::NmeaMessage>,
    diagnostics: Diagnostics,
}

#[pymethods]
impl PyNmeaMessageLog {
    #[getter]
    fn messages(&self) -> Vec<PyNmeaMessage> {
        self.messages.iter().cloned().map(PyNmeaMessage).collect()
    }

    #[getter]
    fn diagnostics(&self) -> crate::format_diagnostics::PyFormatDiagnostics {
        crate::format_diagnostics::PyFormatDiagnostics::from_inner(self.diagnostics.clone())
    }
}

/// Parse standard and extended NMEA messages, including proprietary payloads.
#[pyfunction]
#[pyo3(signature = (line, *, options=None))]
fn parse_nmea_message(line: &str, options: Option<&PyNmeaParseOptions>) -> PyResult<PyNmeaMessage> {
    let options = options.map_or_else(core::NmeaParseOptions::default, |options| options.0);
    core::parse_message_with_options(line, options)
        .map(|parsed| PyNmeaMessage(parsed.value))
        .map_err(to_nmea_err)
}

/// Parse extended NMEA messages and collect diagnostics in line order.
#[pyfunction]
#[pyo3(signature = (data, *, options=None))]
fn parse_nmea_messages(data: &[u8], options: Option<&PyNmeaParseOptions>) -> PyNmeaMessageLog {
    let options = options.map_or_else(core::NmeaParseOptions::default, |options| options.0);
    let parsed = core::parse_messages_with_options(data, options);
    PyNmeaMessageLog {
        messages: parsed.value.messages,
        diagnostics: parsed.diagnostics,
    }
}
