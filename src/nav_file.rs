//! A whole RINEX navigation file: its header, its blocks and the lines they came from.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

use sidereon_core::rinex::nav::{
    encode_nav_file, parse_nav_file, GalileoNequickCoeffs, HeaderIonoRow, IonoCorrections,
    IonosphereFrame, IonosphereModel, KlobucharAlphaBeta, NavDiagnostic, NavEntry, NavEntryKind,
    NavFile, NavHeader, NavItem, NavVersion, TimeSystemCorrection, UndecodedBlock, UndecodedReason,
};
use sidereon_core::rinex::observations::PgmRunByDate;
use sidereon_core::GnssSystem;

use crate::ephemeris::parse_sat;
use crate::gil::{detached_if, LONG_TEXT};
use crate::marshal::PyGnssSystem;
use crate::rinex::{
    to_nav_err, PyBroadcastRecord, PyGlonassRecord, PyIonoCorrections, PyModernBroadcastRecord,
    PyNavDiagnostic, PyNavEpoch, PyObsLeapSeconds, PyRinexNavEarthOrientation, PySbasRecord,
    PySystemTimeOffset,
};
use crate::to_rinex_nav_write_err;

/// Entries from which a file takes a millisecond to write.
const LONG_FILE: usize = 200;

/// The file that the writer makes of `file`, read again. A value that the format has no
/// room for is found here and not lost in a written file.
fn written_and_read(py: Python<'_>, file: &NavFile) -> PyResult<NavFile> {
    let text = encode_nav_file(file).map_err(|error| to_rinex_nav_write_err(py, error))?;
    parse_nav_file(&text).map_err(to_nav_err)
}

fn require_representable(holds: bool, what: &str) -> PyResult<()> {
    if holds {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "a navigation file of this version cannot hold {what} as stated"
    )))
}

fn one_line(what: &str, text: &str) -> PyResult<()> {
    if text.contains(['\n', '\r']) {
        return Err(PyValueError::new_err(format!("{what} must be one line")));
    }
    Ok(())
}

/// One ionosphere coefficient record of a navigation header.
///
/// `label` is `GPSA`, `GPSB`, `GAL`, `QZSA`, `QZSB`, `BDSA`, `BDSB`, `IRNA` or `IRNB`, and
/// `values` are its four numbers, `None` where the file leaves one blank. RINEX 3.04 has a
/// time mark (`A` to `X`) and a satellite beside them.
#[pyclass(module = "sidereon._sidereon", name = "RinexNavIonoRow", eq, frozen)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyRinexNavIonoRow(HeaderIonoRow);

#[pymethods]
impl PyRinexNavIonoRow {
    #[new]
    #[pyo3(signature = (label, values, *, time_mark=None, satellite=None))]
    fn new(
        label: String,
        values: [Option<f64>; 4],
        time_mark: Option<char>,
        satellite: Option<String>,
    ) -> Self {
        Self(HeaderIonoRow {
            label,
            values,
            time_mark,
            satellite,
        })
    }

    #[getter]
    fn label(&self) -> &str {
        &self.0.label
    }

    #[getter]
    fn values(&self) -> [Option<f64>; 4] {
        self.0.values
    }

    #[getter]
    fn time_mark(&self) -> Option<char> {
        self.0.time_mark
    }

    #[getter]
    fn satellite(&self) -> Option<&str> {
        self.0.satellite.as_deref()
    }

    fn __repr__(&self) -> String {
        format!(
            "RinexNavIonoRow(label={:?}, values={:?})",
            self.0.label, self.0.values
        )
    }
}

/// One time system correction of a navigation header, such as `GPUT` or `GAGP`.
#[pyclass(
    module = "sidereon._sidereon",
    name = "RinexNavTimeSystemCorrection",
    eq,
    frozen
)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyRinexNavTimeSystemCorrection(TimeSystemCorrection);

#[pymethods]
impl PyRinexNavTimeSystemCorrection {
    #[new]
    #[pyo3(signature = (
        code, a0_s, a1_s_s=None, *, reference_time_s=None, reference_week=None, source=None,
        utc_id=None,
    ))]
    fn new(
        code: String,
        a0_s: f64,
        a1_s_s: Option<f64>,
        reference_time_s: Option<f64>,
        reference_week: Option<f64>,
        source: Option<String>,
        utc_id: Option<String>,
    ) -> Self {
        Self(TimeSystemCorrection {
            code,
            a0_s,
            a1_s_s,
            reference_time_s,
            reference_week,
            source,
            utc_id,
        })
    }

    #[getter]
    fn code(&self) -> &str {
        &self.0.code
    }

    /// The offset in seconds.
    #[getter]
    fn a0_s(&self) -> f64 {
        self.0.a0_s
    }

    /// The drift in seconds per second, `None` where the file leaves it blank.
    #[getter]
    fn a1_s_s(&self) -> Option<f64> {
        self.0.a1_s_s
    }

    /// The reference time in seconds of the week.
    #[getter]
    fn reference_time_s(&self) -> Option<f64> {
        self.0.reference_time_s
    }

    #[getter]
    fn reference_week(&self) -> Option<f64> {
        self.0.reference_week
    }

    /// The satellite or the augmentation system the values are from.
    #[getter]
    fn source(&self) -> Option<&str> {
        self.0.source.as_deref()
    }

    #[getter]
    fn utc_id(&self) -> Option<&str> {
        self.0.utc_id.as_deref()
    }

    fn __repr__(&self) -> String {
        format!(
            "RinexNavTimeSystemCorrection(code={:?}, a0_s={}, a1_s_s={:?})",
            self.0.code, self.0.a0_s, self.0.a1_s_s
        )
    }
}

/// The coefficient sets that `rows` state, by the rules of the reader: a later row of a
/// label replaces an earlier one, and a set needs all of its coefficients.
fn sets_of_rows(rows: &[HeaderIonoRow]) -> IonoCorrections {
    let last = |label: &str| rows.iter().rev().find(|row| row.label == label);
    let four = |label: &str| -> Option<[f64; 4]> {
        match last(label)?.values {
            [Some(a), Some(b), Some(c), Some(d)] => Some([a, b, c, d]),
            _ => None,
        }
    };
    let klobuchar = |alpha: &str, beta: &str| {
        Some(KlobucharAlphaBeta {
            alpha: four(alpha)?,
            beta: four(beta)?,
        })
    };
    let galileo = last("GAL").and_then(|row| match row.values {
        [Some(ai0), Some(ai1), Some(ai2), flags] => {
            Some((GalileoNequickCoeffs { ai0, ai1, ai2 }, flags))
        }
        _ => None,
    });
    IonoCorrections {
        gps: klobuchar("GPSA", "GPSB"),
        beidou: klobuchar("BDSA", "BDSB"),
        galileo: galileo.map(|(set, _)| set),
        galileo_disturbance_flags: galileo.and_then(|(_, flags)| flags),
        qzss: klobuchar("QZSA", "QZSB"),
        navic: klobuchar("IRNA", "IRNB"),
        beidou_bdgim: None,
    }
}

/// Which coefficient sets there are.
fn stated_sets(iono: &IonoCorrections) -> [bool; 6] {
    [
        iono.gps.is_some(),
        iono.beidou.is_some(),
        iono.galileo.is_some(),
        iono.galileo_disturbance_flags.is_some(),
        iono.qzss.is_some(),
        iono.navic.is_some(),
    ]
}

/// The header of a RINEX navigation file.
///
/// `version` is the pair of numbers of the format, `(3, 5)` for 3.05, and `program` the
/// three texts of `PGM / RUN BY / DATE`. `other_records` are the lines of the records without
/// a field here, each with its label from column 61. A value the format has no room for is a
/// `ValueError`; the coefficients of `iono_rows` and `time_system_corrections` are written
/// with the digits of the format.
#[pyclass(module = "sidereon._sidereon", name = "RinexNavHeader", frozen)]
#[derive(Clone)]
pub struct PyRinexNavHeader(pub(crate) NavHeader);

impl PyRinexNavHeader {
    fn set(header: &mut NavHeader, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        match name {
            "version" => {
                let (major, minor) = value.extract()?;
                header.version = NavVersion::new(major, minor);
            }
            "file_type" => header.file_type = value.extract()?,
            "satellite_system" => header.satellite_system = value.extract()?,
            "program" => {
                header.program = value.extract::<Option<(String, String, String)>>()?.map(
                    |(program, run_by, date)| PgmRunByDate {
                        program: program.trim().to_string(),
                        run_by: run_by.trim().to_string(),
                        date: date.trim().to_string(),
                    },
                );
            }
            "comments" => {
                let comments: Vec<String> = value.extract()?;
                header.comments = comments
                    .iter()
                    .map(|text| text.trim_end().to_string())
                    .collect();
            }
            "iono_rows" => {
                let rows: Vec<PyRinexNavIonoRow> = value.extract()?;
                header.iono_rows = rows.into_iter().map(|row| row.0).collect();
                header.iono = sets_of_rows(&header.iono_rows);
            }
            "time_system_corrections" => {
                let rows: Vec<PyRinexNavTimeSystemCorrection> = value.extract()?;
                header.time_system_corrections = rows.into_iter().map(|row| row.0).collect();
            }
            "leap_seconds" => {
                header.leap_seconds = value
                    .extract::<Option<PyRef<'_, PyObsLeapSeconds>>>()?
                    .map(|leap| leap.inner.clone());
            }
            "other_records" => header.other_records = value.extract()?,
            other => {
                return Err(PyTypeError::new_err(format!(
                    "a navigation header has no value {other:?} that can be set"
                )))
            }
        }
        Ok(())
    }

    /// `header`, where the format holds each of its values.
    fn checked(py: Python<'_>, header: NavHeader) -> PyResult<Self> {
        for (what, texts) in [
            ("a comment", &header.comments),
            ("a header record", &header.other_records),
        ] {
            for text in texts {
                one_line(what, text)?;
            }
        }
        let built = NavHeader {
            text: Vec::new(),
            ..header.clone()
        };
        let read = written_and_read(py, &NavFile::new(built))?.header;
        let iono_shape = |rows: &[HeaderIonoRow]| -> Vec<_> {
            rows.iter()
                .map(|row| {
                    (
                        row.label.clone(),
                        row.values.map(|value| value.is_some()),
                        row.time_mark,
                        row.satellite.clone(),
                    )
                })
                .collect()
        };
        let time_shape = |rows: &[TimeSystemCorrection]| -> Vec<_> {
            rows.iter()
                .map(|row| {
                    (
                        row.code.clone(),
                        row.a1_s_s.is_some(),
                        row.reference_time_s.map(f64::to_bits),
                        row.reference_week.map(f64::to_bits),
                        row.source.clone(),
                        row.utc_id.clone(),
                    )
                })
                .collect()
        };
        for (holds, what) in [
            (read.version == header.version, "version"),
            (read.file_type == header.file_type, "file_type"),
            (
                read.satellite_system == header.satellite_system,
                "satellite_system",
            ),
            (read.program == header.program, "program"),
            (read.comments == header.comments, "comments"),
            (read.leap_seconds == header.leap_seconds, "leap_seconds"),
            (
                iono_shape(&read.iono_rows) == iono_shape(&header.iono_rows)
                    && stated_sets(&read.iono) == stated_sets(&header.iono),
                "iono_rows",
            ),
            (
                time_shape(&read.time_system_corrections)
                    == time_shape(&header.time_system_corrections),
                "time_system_corrections",
            ),
            (read.other_records == header.other_records, "other_records"),
        ] {
            require_representable(holds, what)?;
        }
        Ok(Self(header))
    }
}

#[pymethods]
impl PyRinexNavHeader {
    #[new]
    #[pyo3(signature = (version, **values))]
    #[pyo3(
        text_signature = "(version, *, file_type='N', satellite_system='M', program=None, comments=(), iono_rows=(), time_system_corrections=(), leap_seconds=None, other_records=())"
    )]
    fn new(
        py: Python<'_>,
        version: (u8, u8),
        values: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let header = NavHeader::new(NavVersion::new(version.0, version.1));
        let header = Self::checked(py, header)?;
        header.replace(py, values)
    }

    /// A copy with other values; the names are those of the constructor.
    ///
    /// The lines of a header that was read are written as they were unless a value
    /// changes, and then all of them are formatted anew.
    #[pyo3(
        signature = (**values),
        text_signature = "($self, *, version=..., file_type=..., satellite_system=..., program=..., comments=..., iono_rows=..., time_system_corrections=..., leap_seconds=..., other_records=...)"
    )]
    fn replace(&self, py: Python<'_>, values: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let Some(values) = values.filter(|values| !values.is_empty()) else {
            return Ok(self.clone());
        };
        let mut header = self.0.clone();
        for (name, value) in values {
            Self::set(&mut header, &name.extract::<String>()?, &value)?;
        }
        Self::checked(py, header)
    }

    #[getter]
    fn version(&self) -> (u8, u8) {
        (self.0.version.major, self.0.version.minor)
    }

    /// `N`, or `G` and `H` for the GLONASS and SBAS files of RINEX 2.
    #[getter]
    fn file_type(&self) -> char {
        self.0.file_type
    }

    /// The letter of the satellite system, `M` for a file of several.
    #[getter]
    fn satellite_system(&self) -> Option<char> {
        self.0.satellite_system
    }

    /// Program, agency and date.
    #[getter]
    fn program(&self) -> Option<(&str, &str, &str)> {
        self.0
            .program
            .as_ref()
            .map(|p| (p.program.as_str(), p.run_by.as_str(), p.date.as_str()))
    }

    #[getter]
    fn comments(&self) -> Vec<String> {
        self.0.comments.clone()
    }

    /// The coefficient sets that `iono_rows` form.
    #[getter]
    fn iono(&self) -> PyIonoCorrections {
        self.0.iono.into()
    }

    #[getter]
    fn iono_rows(&self) -> Vec<PyRinexNavIonoRow> {
        self.0
            .iono_rows
            .iter()
            .cloned()
            .map(PyRinexNavIonoRow)
            .collect()
    }

    #[getter]
    fn time_system_corrections(&self) -> Vec<PyRinexNavTimeSystemCorrection> {
        self.0
            .time_system_corrections
            .iter()
            .cloned()
            .map(PyRinexNavTimeSystemCorrection)
            .collect()
    }

    #[getter]
    fn leap_seconds(&self) -> Option<PyObsLeapSeconds> {
        self.0.leap_seconds.clone().map(Into::into)
    }

    /// The lines of the other records, and of records whose values could not be read.
    #[getter]
    fn other_records(&self) -> Vec<String> {
        self.0.other_records.clone()
    }

    /// The lines of the header as read; empty for one that was built.
    #[getter]
    fn text(&self) -> Vec<String> {
        self.0.text.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "RinexNavHeader(version=({}, {}), file_type={:?}, satellite_system={:?})",
            self.0.version.major, self.0.version.minor, self.0.file_type, self.0.satellite_system
        )
    }
}

/// What part of the format an entry of a navigation file is.
#[pyclass(module = "sidereon._sidereon", name = "RinexNavEntryKind", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyRinexNavEntryKind {
    /// A record, or a RINEX 4 `> EPH` frame.
    EPHEMERIS,
    /// A RINEX 4 `> STO` frame.
    SYSTEM_TIME_OFFSET,
    /// A RINEX 4 `> EOP` frame.
    EARTH_ORIENTATION,
    /// A RINEX 4 `> ION` frame.
    IONOSPHERE,
    /// Lines that belong to no record or frame.
    STRAY,
}

#[pymethods]
impl PyRinexNavEntryKind {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<NavEntryKind> for PyRinexNavEntryKind {
    fn from(kind: NavEntryKind) -> Self {
        match kind {
            NavEntryKind::Ephemeris => Self::EPHEMERIS,
            NavEntryKind::SystemTimeOffset => Self::SYSTEM_TIME_OFFSET,
            NavEntryKind::EarthOrientation => Self::EARTH_ORIENTATION,
            NavEntryKind::Ionosphere => Self::IONOSPHERE,
            NavEntryKind::Stray => Self::STRAY,
        }
    }
}

/// Ionosphere coefficients of a RINEX 4 `> ION` frame.
///
/// `values` are the numbers of the frame in their order, `None` for a blank one. The satellite
/// and `message_token` say which model they form: `LNAV` and `CNVX` of GPS and QZSS, `D1D2` of
/// BeiDou and `LNAV` of NavIC hold eight Klobuchar coefficients and an area code, `IFNV` of
/// Galileo the three NeQuick-G coefficients and the disturbance flags, and `CNVX` of BeiDou the
/// nine coefficients of its global model.
#[pyclass(
    module = "sidereon._sidereon",
    name = "RinexNavIonosphereFrame",
    eq,
    frozen
)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyRinexNavIonosphereFrame(IonosphereFrame);

fn ionosphere_model(
    system: GnssSystem,
    token: &str,
    values: &[Option<f64>],
) -> PyResult<IonosphereModel> {
    let need = |place: usize| {
        values
            .get(place)
            .copied()
            .flatten()
            .ok_or_else(|| PyValueError::new_err(format!("the frame requires values[{place}]")))
    };
    let at_most = |count: usize| {
        if values.len() > count {
            return Err(PyValueError::new_err(format!(
                "the frame has at most {count} values"
            )));
        }
        Ok(())
    };
    match (system, token) {
        (GnssSystem::Gps | GnssSystem::Qzss, "LNAV" | "CNVX")
        | (GnssSystem::BeiDou, "D1D2")
        | (GnssSystem::Navic, "LNAV") => {
            at_most(9)?;
            Ok(IonosphereModel::Klobuchar {
                coefficients: KlobucharAlphaBeta {
                    alpha: [need(0)?, need(1)?, need(2)?, need(3)?],
                    beta: [need(4)?, need(5)?, need(6)?, need(7)?],
                },
                region_code: values.get(8).copied().flatten(),
            })
        }
        (GnssSystem::Galileo, "IFNV") => {
            at_most(4)?;
            Ok(IonosphereModel::NequickG {
                coefficients: GalileoNequickCoeffs {
                    ai0: need(0)?,
                    ai1: need(1)?,
                    ai2: need(2)?,
                },
                disturbance_flags: values.get(3).copied().flatten(),
            })
        }
        (GnssSystem::BeiDou, "CNVX") => {
            at_most(9)?;
            let mut set = [0.0; 9];
            for (place, value) in set.iter_mut().enumerate() {
                *value = need(place)?;
            }
            Ok(IonosphereModel::Bdgim(set))
        }
        _ => Err(PyValueError::new_err(format!(
            "no ionosphere frame of {system:?} has the message_token {token:?}"
        ))),
    }
}

#[pymethods]
impl PyRinexNavIonosphereFrame {
    #[new]
    fn new(
        satellite_id: &str,
        message_token: String,
        transmission_epoch: &PyNavEpoch,
        mut values: Vec<Option<f64>>,
    ) -> PyResult<Self> {
        let satellite_id = parse_sat(satellite_id)?;
        while values.last().is_some_and(Option::is_none) {
            values.pop();
        }
        let model = ionosphere_model(satellite_id.system, &message_token, &values)?;
        Ok(Self(IonosphereFrame {
            satellite_id,
            message_token,
            transmission_epoch: transmission_epoch.inner,
            values,
            model,
        }))
    }

    #[getter]
    fn satellite_id(&self) -> String {
        self.0.satellite_id.to_string()
    }

    #[getter]
    fn message_token(&self) -> &str {
        &self.0.message_token
    }

    /// The transmission time as stated, in the time scale of the system.
    #[getter]
    fn transmission_epoch(&self) -> PyNavEpoch {
        self.0.transmission_epoch.into()
    }

    /// The transmission time in GPS seconds since J2000, from which the values hold.
    #[getter]
    fn transmission_gpst_j2000_s(&self) -> f64 {
        self.0.transmission_gpst_j2000_s()
    }

    #[getter]
    fn values(&self) -> Vec<Option<f64>> {
        self.0.values.clone()
    }

    /// `"klobuchar"`, `"nequick_g"` or `"bdgim"`.
    #[getter]
    fn model(&self) -> &'static str {
        match self.0.model {
            IonosphereModel::Klobuchar { .. } => "klobuchar",
            IonosphereModel::NequickG { .. } => "nequick_g",
            IonosphereModel::Bdgim(_) => "bdgim",
        }
    }

    /// The area of a QZSS set, as stated: 0 for the wide one, 1 for that around Japan.
    #[getter]
    fn region_code(&self) -> Option<f64> {
        match self.0.model {
            IonosphereModel::Klobuchar { region_code, .. } => region_code,
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "RinexNavIonosphereFrame(satellite_id='{}', message_token={:?}, model='{}')",
            self.0.satellite_id,
            self.0.message_token,
            self.model()
        )
    }
}

/// A block of a navigation file that is held as text only.
///
/// `reason` is `"not_decoded"` for a message without a decoder, `"malformed"` for a block
/// that could not be read, with the cause in `error`, and `"stray"` for lines outside of
/// every block.
#[pyclass(
    module = "sidereon._sidereon",
    name = "RinexNavUndecodedBlock",
    eq,
    frozen,
    get_all
)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyRinexNavUndecodedBlock {
    satellite: String,
    message_token: Option<String>,
    reason: &'static str,
    error: Option<String>,
}

#[pymethods]
impl PyRinexNavUndecodedBlock {
    fn __repr__(&self) -> String {
        format!(
            "RinexNavUndecodedBlock(satellite={:?}, reason={:?})",
            self.satellite, self.reason
        )
    }
}

fn undecoded(block: &UndecodedBlock, unread: Option<String>) -> PyRinexNavUndecodedBlock {
    let (reason, error) = match &block.reason {
        UndecodedReason::Malformed(error) => ("malformed", Some(error.to_string())),
        UndecodedReason::Stray => ("stray", None),
        UndecodedReason::NotDecoded if unread.is_some() => ("malformed", unread),
        UndecodedReason::NotDecoded => ("not_decoded", None),
    };
    PyRinexNavUndecodedBlock {
        satellite: block.satellite.clone(),
        message_token: block.message_token.clone(),
        reason,
        error,
    }
}

fn diagnostics(found: Vec<NavDiagnostic>) -> Vec<PyNavDiagnostic> {
    found
        .into_iter()
        .map(|one| PyNavDiagnostic {
            line: one.line,
            satellite: one.satellite,
            message: one.error.to_string(),
        })
        .collect()
}

/// What of an entry reads again as it is; the numbers are rounded to the digits of the
/// format.
fn entry_shape(item: &NavItem) -> (String, Vec<String>) {
    let terms = |terms: &[Option<f64>]| {
        let stated: Vec<bool> = terms.iter().map(Option::is_some).collect();
        format!("{stated:?}")
    };
    let (satellite, texts) = match item {
        NavItem::Ephemeris(record) => (record.satellite_id, vec![format!("{:?}", record.message)]),
        NavItem::Glonass(record) => (record.satellite_id, vec!["glonass".into()]),
        NavItem::Sbas(record) => (record.satellite_id, vec![format!("{:?}", record.epoch)]),
        NavItem::SystemTimeOffset(frame) => (
            frame.satellite_id,
            vec![
                frame.message_token.clone(),
                format!("{:?}", frame.reference_epoch),
                frame.offset_code.clone(),
                format!("{:?} {:?}", frame.sbas_id, frame.utc_id),
                terms(&[frame.a1_s_s, frame.a2_s_s2]),
            ],
        ),
        NavItem::EarthOrientation(frame) => (
            frame.satellite_id,
            vec![
                frame.message_token.clone(),
                format!("{:?}", frame.reference_epoch),
                terms(&frame.xp),
                terms(&frame.yp),
                terms(&frame.dut1),
            ],
        ),
        NavItem::Ionosphere(frame) => (
            frame.satellite_id,
            vec![
                frame.message_token.clone(),
                format!("{:?}", frame.transmission_epoch),
                terms(&frame.values),
            ],
        ),
        NavItem::Undecoded(block) => {
            return (
                block.satellite.clone(),
                block.message_token.iter().cloned().collect(),
            )
        }
    };
    (satellite.to_string(), texts)
}

/// One block of a navigation file.
///
/// An entry built from `item` is written from it. An entry that was read keeps its lines, and
/// they are written as they were unless the version of the file changes.
#[pyclass(module = "sidereon._sidereon", name = "RinexNavEntry", frozen)]
#[derive(Clone)]
pub struct PyRinexNavEntry(NavEntry);

#[pymethods]
impl PyRinexNavEntry {
    #[new]
    fn new(py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<Self> {
        let item = if let Ok(record) = item.extract::<PyRef<'_, PyBroadcastRecord>>() {
            NavItem::Ephemeris(record.inner)
        } else if let Ok(record) = item.extract::<PyRef<'_, PyGlonassRecord>>() {
            NavItem::Glonass(record.inner)
        } else if let Ok(record) = item.extract::<PyRef<'_, PySbasRecord>>() {
            NavItem::Sbas(record.0)
        } else if let Ok(frame) = item.extract::<PyRef<'_, PySystemTimeOffset>>() {
            NavItem::SystemTimeOffset(frame.0.clone())
        } else if let Ok(frame) = item.extract::<PyRef<'_, PyRinexNavEarthOrientation>>() {
            NavItem::EarthOrientation(frame.0.clone())
        } else if let Ok(frame) = item.extract::<PyRef<'_, PyRinexNavIonosphereFrame>>() {
            NavItem::Ionosphere(frame.0.clone())
        } else if let Ok(record) = item.extract::<PyRef<'_, PyModernBroadcastRecord>>() {
            return NavEntry::from_modern_ephemeris(&record.inner)
                .map(Self)
                .map_err(|error| to_rinex_nav_write_err(py, error));
        } else {
            return Err(PyTypeError::new_err(format!(
                "item must be BroadcastRecord, GlonassRecord, SbasRecord, \
                 ModernBroadcastRecord, SystemTimeOffset, RinexNavEarthOrientation or \
                 RinexNavIonosphereFrame, not {}",
                item.get_type().name()?
            )));
        };
        Ok(Self(NavEntry::new(item)))
    }

    /// 1-based line of the first line of the block; 0 for one that was built.
    #[getter]
    fn line(&self) -> usize {
        self.0.line
    }

    #[getter]
    fn kind(&self) -> PyRinexNavEntryKind {
        self.0.kind.into()
    }

    /// The satellite system, where the block names one.
    #[getter]
    fn system(&self) -> Option<PyGnssSystem> {
        self.0.system.map(Into::into)
    }

    /// The record or the frame of the block, or a `RinexNavUndecodedBlock`.
    #[getter]
    fn item(&self, py: Python<'_>) -> PyResult<PyObject> {
        Ok(match &self.0.item {
            NavItem::Ephemeris(record) => Py::new(py, PyBroadcastRecord::from(*record))?.into_any(),
            NavItem::Glonass(record) => Py::new(py, PyGlonassRecord::from(*record))?.into_any(),
            NavItem::Sbas(record) => Py::new(py, PySbasRecord(*record))?.into_any(),
            NavItem::SystemTimeOffset(frame) => {
                Py::new(py, PySystemTimeOffset(frame.clone()))?.into_any()
            }
            NavItem::EarthOrientation(frame) => {
                Py::new(py, PyRinexNavEarthOrientation(frame.clone()))?.into_any()
            }
            NavItem::Ionosphere(frame) => {
                Py::new(py, PyRinexNavIonosphereFrame(frame.clone()))?.into_any()
            }
            NavItem::Undecoded(block) => match self.0.modern_ephemeris() {
                Ok(Some(record)) => Py::new(py, PyModernBroadcastRecord::from(record))?.into_any(),
                Ok(None) => Py::new(py, undecoded(block, None))?.into_any(),
                Err(error) => Py::new(py, undecoded(block, Some(error.to_string())))?.into_any(),
            },
        })
    }

    /// Where the block departs from the format and was read all the same.
    #[getter]
    fn departures(&self) -> Vec<String> {
        self.0.departures.iter().map(ToString::to_string).collect()
    }

    /// The lines of the block as read, with the frame marker of RINEX 4.
    #[getter]
    fn text(&self) -> Vec<String> {
        self.0.text.clone()
    }

    fn __repr__(&self) -> String {
        let (satellite, _) = entry_shape(&self.0.item);
        format!(
            "RinexNavEntry(line={}, satellite={satellite:?})",
            self.0.line
        )
    }
}

/// A RINEX navigation file as one object.
///
/// Every line of a file that was read is in the header or in an entry, and `encode` gives the
/// text back as it was. A changed file is a new object, from `replace` or from the
/// constructor.
#[pyclass(module = "sidereon._sidereon", name = "RinexNavFile", frozen)]
pub struct PyRinexNavFile(NavFile);

impl PyRinexNavFile {
    /// Refuse an entry that was built and that a file with this header cannot hold.
    fn checked(py: Python<'_>, file: NavFile) -> PyResult<Self> {
        let mut header = NavHeader::new(file.header.version);
        header.file_type = file.header.file_type;
        header.satellite_system = file.header.satellite_system;
        let mut alone = NavFile::new(header);
        for (index, entry) in file.entries.iter().enumerate() {
            if !entry.text.is_empty() {
                continue;
            }
            alone.entries = vec![entry.clone()];
            let read = written_and_read(py, &alone)?;
            let holds = match read.entries.as_slice() {
                [back] => {
                    entry_shape(&back.item) == entry_shape(&entry.item)
                        && back.departures.is_empty()
                }
                _ => false,
            };
            require_representable(holds, &format!("entries[{index}]"))?;
        }
        Ok(Self(file))
    }
}

#[pymethods]
impl PyRinexNavFile {
    #[new]
    #[pyo3(signature = (header, entries, *, crlf=false, final_newline=true))]
    fn new(
        py: Python<'_>,
        header: &PyRinexNavHeader,
        entries: Vec<PyRinexNavEntry>,
        crlf: bool,
        final_newline: bool,
    ) -> PyResult<Self> {
        let mut file = NavFile::new(header.0.clone());
        file.entries = entries.into_iter().map(|entry| entry.0).collect();
        file.crlf = crlf;
        file.final_newline = final_newline;
        Self::checked(py, file)
    }

    /// Read a file of RINEX 2, 3 or 4.
    ///
    /// A block that does not read is an entry with a `RinexNavUndecodedBlock`. A file without
    /// its version record or the end of its header is a `RinexNavParseError`.
    #[staticmethod]
    fn parse(text: &str) -> PyResult<Self> {
        detached_if(text.len() >= LONG_TEXT, || parse_nav_file(text))
            .map(Self)
            .map_err(to_nav_err)
    }

    /// A copy with other parts; what is left out stays.
    #[pyo3(signature = (*, header=None, entries=None, crlf=None, final_newline=None))]
    fn replace(
        &self,
        py: Python<'_>,
        header: Option<&PyRinexNavHeader>,
        entries: Option<Vec<PyRinexNavEntry>>,
        crlf: Option<bool>,
        final_newline: Option<bool>,
    ) -> PyResult<Self> {
        let mut file = self.0.clone();
        if let Some(header) = header {
            file.header = header.0.clone();
        }
        if let Some(entries) = entries {
            file.entries = entries.into_iter().map(|entry| entry.0).collect();
        }
        file.crlf = crlf.unwrap_or(file.crlf);
        file.final_newline = final_newline.unwrap_or(file.final_newline);
        Self::checked(py, file)
    }

    #[getter]
    fn header(&self) -> PyRinexNavHeader {
        PyRinexNavHeader(self.0.header.clone())
    }

    /// The blocks in the order of the file. Each access makes a new list.
    #[getter]
    fn entries(&self) -> Vec<PyRinexNavEntry> {
        self.0
            .entries
            .iter()
            .cloned()
            .map(PyRinexNavEntry)
            .collect()
    }

    /// Whether the lines end in `CR LF`.
    #[getter]
    fn crlf(&self) -> bool {
        self.0.crlf
    }

    /// Whether the last line ends with a line terminator.
    #[getter]
    fn final_newline(&self) -> bool {
        self.0.final_newline
    }

    /// Where the file departs from the format and was read all the same, the header first.
    #[getter]
    fn departures(&self) -> Vec<PyNavDiagnostic> {
        diagnostics(self.0.departures())
    }

    /// The header records whose values could not be read.
    #[getter]
    fn header_departures(&self) -> Vec<PyNavDiagnostic> {
        diagnostics(self.0.header_departures())
    }

    /// The text of the file. A block that the version of the header cannot hold is a
    /// `RinexNavWriteError`.
    fn encode(&self, py: Python<'_>) -> PyResult<String> {
        detached_if(self.0.entries.len() >= LONG_FILE, || {
            encode_nav_file(&self.0)
        })
        .map_err(|error| to_rinex_nav_write_err(py, error))
    }

    fn __len__(&self) -> usize {
        self.0.entries.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "RinexNavFile(version=({}, {}), entries={})",
            self.0.header.version.major,
            self.0.header.version.minor,
            self.0.entries.len()
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRinexNavIonoRow>()?;
    m.add_class::<PyRinexNavTimeSystemCorrection>()?;
    m.add_class::<PyRinexNavHeader>()?;
    m.add_class::<PyRinexNavEntryKind>()?;
    m.add_class::<PyRinexNavIonosphereFrame>()?;
    m.add_class::<PyRinexNavUndecodedBlock>()?;
    m.add_class::<PyRinexNavEntry>()?;
    m.add_class::<PyRinexNavFile>()?;
    Ok(())
}
