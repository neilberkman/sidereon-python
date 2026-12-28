//! SEM and YUMA navigation almanacs.

use numpy::PyArray1;
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule};
use sidereon_core::{gnss_almanac as core, GnssSatelliteId};

use crate::marshal::PyGnssSystem;
use crate::rinex_clock::PyClockInstant;
use crate::{binding_error, np_array};

create_exception!(
    _sidereon,
    AlmanacError,
    PyValueError,
    "A GNSS almanac could not be read, written, or evaluated."
);

fn almanac_error(error: core::AlmanacError) -> PyErr {
    use core::AlmanacError as Error;
    let exception = AlmanacError::new_err(error.to_string());
    match error {
        Error::EmptyInput => binding_error(exception, "empty_input", |_| Ok(())),
        Error::InvalidUtf8 => binding_error(exception, "invalid_utf8", |_| Ok(())),
        Error::MalformedLine { line, reason } => {
            binding_error(exception, "malformed_line", |detail| {
                detail.set_item("line", line)?;
                detail.set_item("reason", reason)
            })
        }
        Error::MissingField { record, field } => {
            binding_error(exception, "missing_field", |detail| {
                detail.set_item("record", record)?;
                detail.set_item("field", field)
            })
        }
        Error::MalformedField { line, error } => {
            binding_error(exception, "malformed_field", |detail| {
                detail.set_item("line", line)?;
                detail.set_item("reason", error.to_string())
            })
        }
        Error::RecordCountMismatch { declared, actual } => {
            binding_error(exception, "record_count_mismatch", |detail| {
                detail.set_item("declared", declared)?;
                detail.set_item("actual", actual)
            })
        }
        Error::UnsupportedPrn { prn, system } => {
            binding_error(exception, "unsupported_prn", |detail| {
                detail.set_item("prn", prn)?;
                detail.set_item("system", PyGnssSystem::from(system))
            })
        }
        Error::InvalidReferenceTime { reason } => {
            binding_error(exception, "invalid_reference_time", |detail| {
                detail.set_item("reason", reason)
            })
        }
        Error::InvalidOrbit { field, reason } => {
            binding_error(exception, "invalid_orbit", |detail| {
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)
            })
        }
        Error::KeplerDidNotConverge { satellite } => {
            binding_error(exception, "kepler_did_not_converge", |detail| {
                detail.set_item("satellite", satellite.to_string())
            })
        }
        Error::InvalidSemWrite { reason } => {
            binding_error(exception, "invalid_sem_write", |detail| {
                detail.set_item("reason", reason)
            })
        }
        _ => exception,
    }
}

fn satellite_id(satellite: &str) -> PyResult<GnssSatelliteId> {
    satellite
        .parse::<GnssSatelliteId>()
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyclass(module = "sidereon._sidereon", name = "AlmanacFormat", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyAlmanacFormat {
    SEM,
    YUMA,
}

#[pymethods]
impl PyAlmanacFormat {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

#[pyclass(module = "sidereon._sidereon", name = "AlmanacHealth", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyAlmanacHealth {
    HEALTHY,
    PARTIALLY_HEALTHY,
    UNHEALTHY,
}

#[pymethods]
impl PyAlmanacHealth {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

#[pyclass(module = "sidereon._sidereon", name = "AlmanacParseOptions", frozen)]
struct PyAlmanacParseOptions(core::AlmanacParseOptions);

#[pymethods]
impl PyAlmanacParseOptions {
    #[new]
    #[pyo3(signature = (*, default_system=PyGnssSystem::GPS, auto_detect_qzss_prns=sidereon_core::gnss_almanac::AlmanacParseOptions::default().auto_detect_qzss_prns, rollover_modulus=sidereon_core::gnss_almanac::AlmanacParseOptions::default().rollover_modulus), text_signature = "(*, default_system=..., auto_detect_qzss_prns=True, rollover_modulus=1024)")]
    fn new(
        default_system: PyGnssSystem,
        auto_detect_qzss_prns: bool,
        rollover_modulus: u32,
    ) -> Self {
        Self(
            core::AlmanacParseOptions::new()
                .with_default_system(default_system.into())
                .with_auto_detect_qzss_prns(auto_detect_qzss_prns)
                .with_rollover_modulus(rollover_modulus),
        )
    }

    #[getter]
    fn default_system(&self) -> PyGnssSystem {
        self.0.default_system.into()
    }

    #[getter]
    fn auto_detect_qzss_prns(&self) -> bool {
        self.0.auto_detect_qzss_prns
    }

    #[getter]
    fn rollover_modulus(&self) -> u32 {
        self.0.rollover_modulus
    }
}

#[pyclass(module = "sidereon._sidereon", name = "AlmanacWriteOptions", frozen)]
struct PyAlmanacWriteOptions(core::AlmanacWriteOptions);

#[pymethods]
impl PyAlmanacWriteOptions {
    #[new]
    #[pyo3(signature = (*, week_modulo_1024=sidereon_core::gnss_almanac::AlmanacWriteOptions::default().week_modulo_1024), text_signature = "(*, week_modulo_1024=True)")]
    fn new(week_modulo_1024: bool) -> Self {
        Self(core::AlmanacWriteOptions::new().with_week_modulo_1024(week_modulo_1024))
    }

    #[getter]
    fn week_modulo_1024(&self) -> bool {
        self.0.week_modulo_1024
    }
}

#[pyclass(module = "sidereon._sidereon", name = "AlmanacState", frozen)]
struct PyAlmanacState(core::AlmanacState);

#[pymethods]
impl PyAlmanacState {
    #[getter]
    fn position_ecef_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.0.position_ecef_m.as_array())
    }

    #[getter]
    fn clock_bias_s(&self) -> f64 {
        self.0.clock_bias_s
    }

    #[getter]
    fn tk_s(&self) -> f64 {
        self.0.tk_s
    }
}

#[pyclass(module = "sidereon._sidereon", name = "AlmanacRecord", frozen, eq)]
#[derive(Clone, PartialEq)]
struct PyAlmanacRecord(core::AlmanacRecord);

#[pymethods]
impl PyAlmanacRecord {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (satellite, week, toa_s, *, prn=None, raw_week=None, health=0, svn=None, ura=None, satellite_config=None, eccentricity=0.0, inclination_rad=0.0, omega_dot_rad_s=0.0, sqrt_a_m_sqrt=0.0, omega0_rad=0.0, argument_of_perigee_rad=0.0, mean_anomaly_rad=0.0, af0_s=0.0, af1_s_s=0.0))]
    fn new(
        satellite: &str,
        week: u32,
        toa_s: f64,
        prn: Option<u16>,
        raw_week: Option<u32>,
        health: u8,
        svn: Option<u16>,
        ura: Option<u8>,
        satellite_config: Option<u8>,
        eccentricity: f64,
        inclination_rad: f64,
        omega_dot_rad_s: f64,
        sqrt_a_m_sqrt: f64,
        omega0_rad: f64,
        argument_of_perigee_rad: f64,
        mean_anomaly_rad: f64,
        af0_s: f64,
        af1_s_s: f64,
    ) -> PyResult<Self> {
        let mut record = core::AlmanacRecord::new(satellite_id(satellite)?, week, toa_s)
            .map_err(almanac_error)?;
        record.prn = prn.unwrap_or(record.prn);
        record.raw_week = raw_week.unwrap_or(record.raw_week);
        record.health = health;
        record.svn = svn;
        record.ura = ura;
        record.satellite_config = satellite_config;
        record.eccentricity = eccentricity;
        record.inclination_rad = inclination_rad;
        record.omega_dot_rad_s = omega_dot_rad_s;
        record.sqrt_a_m_sqrt = sqrt_a_m_sqrt;
        record.omega0_rad = omega0_rad;
        record.argument_of_perigee_rad = argument_of_perigee_rad;
        record.mean_anomaly_rad = mean_anomaly_rad;
        record.af0_s = af0_s;
        record.af1_s_s = af1_s_s;
        Ok(Self(record))
    }

    #[getter]
    fn satellite(&self) -> String {
        self.0.satellite.to_string()
    }

    #[getter]
    fn prn(&self) -> u16 {
        self.0.prn
    }

    #[getter]
    fn svn(&self) -> Option<u16> {
        self.0.svn
    }

    #[getter]
    fn ura(&self) -> Option<u8> {
        self.0.ura
    }

    #[getter]
    fn health(&self) -> u8 {
        self.0.health
    }

    #[getter]
    fn satellite_config(&self) -> Option<u8> {
        self.0.satellite_config
    }

    #[getter]
    fn week(&self) -> u32 {
        self.0.week
    }

    #[getter]
    fn raw_week(&self) -> u32 {
        self.0.raw_week
    }

    #[getter]
    fn toa_s(&self) -> f64 {
        self.0.toa_s
    }

    #[getter]
    fn eccentricity(&self) -> f64 {
        self.0.eccentricity
    }

    #[getter]
    fn inclination_rad(&self) -> f64 {
        self.0.inclination_rad
    }

    #[getter]
    fn omega_dot_rad_s(&self) -> f64 {
        self.0.omega_dot_rad_s
    }

    #[getter]
    fn sqrt_a_m_sqrt(&self) -> f64 {
        self.0.sqrt_a_m_sqrt
    }

    #[getter]
    fn omega0_rad(&self) -> f64 {
        self.0.omega0_rad
    }

    #[getter]
    fn argument_of_perigee_rad(&self) -> f64 {
        self.0.argument_of_perigee_rad
    }

    #[getter]
    fn mean_anomaly_rad(&self) -> f64 {
        self.0.mean_anomaly_rad
    }

    #[getter]
    fn af0_s(&self) -> f64 {
        self.0.af0_s
    }

    #[getter]
    fn af1_s_s(&self) -> f64 {
        self.0.af1_s_s
    }

    fn toa_instant(&self) -> PyResult<PyClockInstant> {
        self.0
            .toa_instant()
            .map(PyClockInstant::from_core)
            .map_err(almanac_error)
    }

    fn satellite_state_at(&self, epoch: &PyClockInstant) -> PyResult<PyAlmanacState> {
        self.0
            .satellite_state_at(epoch.to_core())
            .map(PyAlmanacState)
            .map_err(almanac_error)
    }

    fn position_ecef_at<'py>(
        &self,
        py: Python<'py>,
        epoch: &PyClockInstant,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let value = self
            .0
            .position_ecef_at(epoch.to_core())
            .map_err(almanac_error)?;
        Ok(np_array(py, &value.as_array()))
    }

    fn is_all_signals_healthy(&self) -> bool {
        self.0.is_all_signals_healthy()
    }

    fn health_status(&self) -> PyResult<PyAlmanacHealth> {
        match self.0.health_status() {
            core::AlmanacHealth::Healthy => Ok(PyAlmanacHealth::HEALTHY),
            core::AlmanacHealth::PartiallyHealthy => Ok(PyAlmanacHealth::PARTIALLY_HEALTHY),
            core::AlmanacHealth::Unhealthy => Ok(PyAlmanacHealth::UNHEALTHY),
            _ => Err(AlmanacError::new_err("unrecognized almanac health status")),
        }
    }

    fn gps_health(&self) -> Option<PyGpsAlmanacHealth> {
        self.0.gps_health().map(PyGpsAlmanacHealth)
    }

    fn qzss_health(&self) -> Option<PyQzssAlmanacHealth> {
        self.0.qzss_health().map(PyQzssAlmanacHealth)
    }
}

#[pyclass(module = "sidereon._sidereon", name = "GnssAlmanac", frozen, eq)]
#[derive(Clone, PartialEq)]
struct PyGnssAlmanac(core::GnssAlmanac);

#[pymethods]
impl PyGnssAlmanac {
    #[new]
    #[pyo3(signature = (format, records, *, title=None))]
    fn new(
        format: PyAlmanacFormat,
        records: Vec<PyRef<'_, PyAlmanacRecord>>,
        title: Option<String>,
    ) -> Self {
        let format = match format {
            PyAlmanacFormat::SEM => core::AlmanacFormat::Sem,
            PyAlmanacFormat::YUMA => core::AlmanacFormat::Yuma,
        };
        let mut almanac = core::GnssAlmanac::new(
            format,
            records.iter().map(|record| record.0.clone()).collect(),
        );
        almanac.title = title;
        Self(almanac)
    }

    #[staticmethod]
    #[pyo3(signature = (data, reference, *, options=None))]
    fn parse_sem(
        data: &Bound<'_, PyAny>,
        reference: &Bound<'_, PyAny>,
        options: Option<&PyAlmanacParseOptions>,
    ) -> PyResult<Self> {
        let text = almanac_text(data)?;
        let options = options.map_or_else(core::AlmanacParseOptions::default, |options| options.0);
        let result = if let Ok(week) = reference.extract::<u32>() {
            core::GnssAlmanac::parse_sem_with_reference_week(&text, week, options)
        } else {
            let epoch = reference.extract::<PyRef<'_, PyClockInstant>>()?;
            core::GnssAlmanac::parse_sem_with_options(&text, epoch.to_core(), options)
        };
        result.map(Self).map_err(almanac_error)
    }

    #[staticmethod]
    #[pyo3(signature = (data, reference, *, options=None))]
    fn parse_yuma(
        data: &Bound<'_, PyAny>,
        reference: &Bound<'_, PyAny>,
        options: Option<&PyAlmanacParseOptions>,
    ) -> PyResult<Self> {
        let text = almanac_text(data)?;
        let options = options.map_or_else(core::AlmanacParseOptions::default, |options| options.0);
        let result = if let Ok(week) = reference.extract::<u32>() {
            core::GnssAlmanac::parse_yuma_with_reference_week(&text, week, options)
        } else {
            let epoch = reference.extract::<PyRef<'_, PyClockInstant>>()?;
            core::GnssAlmanac::parse_yuma_with_options(&text, epoch.to_core(), options)
        };
        result.map(Self).map_err(almanac_error)
    }

    #[getter]
    fn format(&self) -> PyResult<PyAlmanacFormat> {
        match self.0.format {
            core::AlmanacFormat::Sem => Ok(PyAlmanacFormat::SEM),
            core::AlmanacFormat::Yuma => Ok(PyAlmanacFormat::YUMA),
            _ => Err(AlmanacError::new_err("unrecognized almanac format")),
        }
    }

    #[getter]
    fn title(&self) -> Option<&str> {
        self.0.title.as_deref()
    }

    #[getter]
    fn records(&self) -> Vec<PyAlmanacRecord> {
        self.0
            .records
            .iter()
            .cloned()
            .map(PyAlmanacRecord)
            .collect()
    }

    fn record(&self, satellite: &str) -> PyResult<Option<PyAlmanacRecord>> {
        Ok(self
            .0
            .record(satellite_id(satellite)?)
            .cloned()
            .map(PyAlmanacRecord))
    }

    #[pyo3(signature = (title, *, options=None))]
    fn to_sem(&self, title: &str, options: Option<&PyAlmanacWriteOptions>) -> PyResult<String> {
        self.0
            .to_sem_with_options(
                title,
                options.map_or_else(core::AlmanacWriteOptions::default, |options| options.0),
            )
            .map_err(almanac_error)
    }

    #[pyo3(signature = (*, options=None))]
    fn to_yuma(&self, options: Option<&PyAlmanacWriteOptions>) -> PyResult<String> {
        self.0
            .to_yuma_with_options(
                options.map_or_else(core::AlmanacWriteOptions::default, |options| options.0),
            )
            .map_err(almanac_error)
    }
}

fn almanac_text(data: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(text) = data.extract::<String>() {
        return Ok(text);
    }
    String::from_utf8(data.extract::<&[u8]>()?.to_vec())
        .map_err(|_| almanac_error(core::AlmanacError::InvalidUtf8))
}

#[pyfunction]
#[pyo3(signature = (raw_week, reference_week, modulus=sidereon_core::gnss_almanac::AlmanacParseOptions::default().rollover_modulus), text_signature = "(raw_week, reference_week, modulus=1024)")]
fn resolve_week_rollover(raw_week: u32, reference_week: u32, modulus: u32) -> u32 {
    core::resolve_week_rollover(raw_week, reference_week, modulus)
}

#[pyclass(module = "sidereon._sidereon", name = "GpsAlmanacHealth", frozen)]
struct PyGpsAlmanacHealth(core::GpsAlmanacHealth);

#[pymethods]
impl PyGpsAlmanacHealth {
    #[staticmethod]
    fn decode(raw: u8) -> Self {
        Self(core::GpsAlmanacHealth::decode(raw))
    }

    #[getter]
    fn raw(&self) -> u8 {
        self.0.raw
    }

    #[getter]
    fn nav_data_health(&self) -> u8 {
        self.0.nav_data_health
    }

    #[getter]
    fn signal_health(&self) -> u8 {
        self.0.signal_health
    }

    #[getter]
    fn all_ok(&self) -> bool {
        self.0.all_ok
    }

    #[getter]
    fn satellite_absent(&self) -> bool {
        self.0.satellite_absent
    }
}

#[pyclass(module = "sidereon._sidereon", name = "QzssAlmanacHealth", frozen)]
struct PyQzssAlmanacHealth(core::QzssAlmanacHealth);

#[pymethods]
impl PyQzssAlmanacHealth {
    #[staticmethod]
    fn decode(raw: u8) -> Self {
        Self(core::QzssAlmanacHealth::decode(raw))
    }

    #[getter]
    fn raw(&self) -> u8 {
        self.0.raw
    }

    #[getter]
    fn l1ca_healthy(&self) -> bool {
        self.0.l1ca_healthy
    }

    #[getter]
    fn l2c_healthy(&self) -> bool {
        self.0.l2c_healthy
    }

    #[getter]
    fn l5_healthy(&self) -> bool {
        self.0.l5_healthy
    }

    #[getter]
    fn l1c_healthy(&self) -> bool {
        self.0.l1c_healthy
    }

    #[getter]
    fn l1cb_healthy(&self) -> bool {
        self.0.l1cb_healthy
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("AlmanacError", m.py().get_type::<AlmanacError>())?;
    m.add_class::<PyAlmanacFormat>()?;
    m.add_class::<PyAlmanacHealth>()?;
    m.add_class::<PyAlmanacParseOptions>()?;
    m.add_class::<PyAlmanacWriteOptions>()?;
    m.add_class::<PyAlmanacState>()?;
    m.add_class::<PyAlmanacRecord>()?;
    m.add_class::<PyGnssAlmanac>()?;
    m.add_class::<PyGpsAlmanacHealth>()?;
    m.add_class::<PyQzssAlmanacHealth>()?;
    m.add_function(wrap_pyfunction!(resolve_week_rollover, m)?)?;
    Ok(())
}
