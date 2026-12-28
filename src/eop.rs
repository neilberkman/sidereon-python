//! Earth-orientation and leap-second files, and caller-supplied time tables.

use numpy::PyArray2;
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use sidereon_core::astro::data::iers::Ut1Entry;
use sidereon_core::astro::frames::{
    EarthOrientationProvider, PolarMotionSample, PolarMotionSeriesEarthOrientationProvider,
};
use sidereon_core::astro::time::eop as core;
use sidereon_core::astro::time::scales::{LeapSecondEntry, TimeScales, TimeTables};
use std::sync::Arc;

use crate::earth_orientation::{
    frame_error, PyEarthOrientation, PyIers2010EarthOrientationProvider, PyIers2010EopSample,
};
use crate::frames::{PyJulianDate, PyTimeScale};
use crate::{binding_error, degrade_reason_label, PyValidityMode};

create_exception!(
    _sidereon,
    EopFileError,
    PyValueError,
    "An Earth-orientation or leap-second file could not be parsed or converted."
);

fn eop_error(error: core::EopFileError) -> PyErr {
    use core::EopFileError as Error;
    let exception = EopFileError::new_err(error.to_string());
    match error {
        Error::NotUtf8 => binding_error(exception, "not_utf8", |_| Ok(())),
        Error::Empty => binding_error(exception, "empty", |_| Ok(())),
        Error::MalformedLine { line, reason } => {
            binding_error(exception, "malformed_line", |detail| {
                detail.set_item("line", line)?;
                detail.set_item("reason", reason)
            })
        }
        Error::NonFinite { line, field } => binding_error(exception, "non_finite", |detail| {
            detail.set_item("line", line)?;
            detail.set_item("field", field)
        }),
        Error::MissingChecksum => binding_error(exception, "missing_checksum", |_| Ok(())),
        Error::ChecksumMismatch {
            line,
            expected,
            computed,
        } => binding_error(exception, "checksum_mismatch", |detail| {
            detail.set_item("line", line)?;
            detail.set_item("expected", expected)?;
            detail.set_item("computed", computed)
        }),
        Error::NonMonotonicEpoch { line, reason } => {
            binding_error(exception, "non_monotonic_epoch", |detail| {
                detail.set_item("line", line)?;
                detail.set_item("reason", reason)
            })
        }
        Error::Conversion { reason } => binding_error(exception, "conversion", |detail| {
            detail.set_item("reason", reason)
        }),
        _ => exception,
    }
}

#[pyclass(module = "sidereon._sidereon", name = "Ut1Entry", frozen, get_all)]
struct PyUt1Entry {
    mjd: i32,
    ut1_utc: f64,
}

#[pymethods]
impl PyUt1Entry {
    #[new]
    fn new(mjd: i32, ut1_utc: f64) -> Self {
        Self { mjd, ut1_utc }
    }
}

impl From<Ut1Entry> for PyUt1Entry {
    fn from(entry: Ut1Entry) -> Self {
        Self::new(entry.mjd, entry.ut1_utc)
    }
}

#[pyclass(
    module = "sidereon._sidereon",
    name = "LeapSecondEntry",
    frozen,
    get_all
)]
struct PyLeapSecondEntry {
    mjd: i32,
    tai_utc: f64,
}

#[pymethods]
impl PyLeapSecondEntry {
    #[new]
    fn new(mjd: i32, tai_utc: f64) -> Self {
        Self { mjd, tai_utc }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "PolarMotionSample", frozen)]
pub(crate) struct PyPolarMotionSample(pub(crate) PolarMotionSample);

#[pymethods]
impl PyPolarMotionSample {
    #[staticmethod]
    fn from_radians(epoch_tdb_seconds: f64, xp_rad: f64, yp_rad: f64) -> PyResult<Self> {
        PolarMotionSample::from_radians(epoch_tdb_seconds, xp_rad, yp_rad)
            .map(Self)
            .map_err(frame_error)
    }

    #[staticmethod]
    fn from_arcseconds(epoch_tdb_seconds: f64, xp_arcsec: f64, yp_arcsec: f64) -> PyResult<Self> {
        PolarMotionSample::from_arcseconds(epoch_tdb_seconds, xp_arcsec, yp_arcsec)
            .map(Self)
            .map_err(frame_error)
    }

    #[getter]
    fn epoch_tdb_seconds(&self) -> f64 {
        self.0.epoch_tdb_seconds
    }

    #[getter]
    fn xp_rad(&self) -> f64 {
        self.0.polar_motion.xp_rad
    }

    #[getter]
    fn yp_rad(&self) -> f64 {
        self.0.polar_motion.yp_rad
    }
}

#[pyclass(
    module = "sidereon._sidereon",
    name = "PolarMotionSeriesEarthOrientationProvider",
    frozen
)]
pub(crate) struct PyPolarMotionProvider(pub(crate) Arc<PolarMotionSeriesEarthOrientationProvider>);

#[pymethods]
impl PyPolarMotionProvider {
    #[new]
    fn new(samples: Vec<PyRef<'_, PyPolarMotionSample>>) -> PyResult<Self> {
        PolarMotionSeriesEarthOrientationProvider::new(
            samples.iter().map(|sample| sample.0).collect(),
        )
        .map(Arc::new)
        .map(Self)
        .map_err(frame_error)
    }

    fn with_time_tables(&self, tables: &PyTimeTables) -> PyResult<Self> {
        self.0
            .as_ref()
            .clone()
            .with_time_tables(tables.leap_seconds.clone(), tables.ut1_utc.clone())
            .map(Arc::new)
            .map(Self)
            .map_err(frame_error)
    }

    fn with_validity(&self, validity: PyValidityMode) -> Self {
        Self(Arc::new(
            self.0.as_ref().clone().with_validity(validity.into()),
        ))
    }

    fn orientation_at_tdb_seconds(&self, epoch_tdb_seconds: f64) -> PyResult<PyEarthOrientation> {
        self.0
            .orientation_at_tdb_seconds(epoch_tdb_seconds)
            .map(PyEarthOrientation)
            .map_err(frame_error)
    }
}

/// Validated caller-supplied leap seconds and UT1 rows.
#[pyclass(module = "sidereon._sidereon", name = "TimeTables", frozen)]
pub(crate) struct PyTimeTables {
    leap_seconds: Vec<LeapSecondEntry>,
    ut1_utc: Vec<Ut1Entry>,
}

impl PyTimeTables {
    fn from_entries(leap_seconds: Vec<LeapSecondEntry>, ut1_utc: Vec<Ut1Entry>) -> PyResult<Self> {
        TimeTables::new(&leap_seconds, &ut1_utc).map_err(crate::leap::coverage_error)?;
        Ok(Self {
            leap_seconds,
            ut1_utc,
        })
    }

    pub(crate) fn as_core(&self) -> TimeTables<'_> {
        TimeTables {
            leap_seconds: &self.leap_seconds,
            ut1_utc: &self.ut1_utc,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve(
        &self,
        scale: PyTimeScale,
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
        validity: PyValidityMode,
    ) -> PyResult<PyResolvedTimeScales> {
        let result = TimeScales::from_scale_validated_with_tables(
            scale.into(),
            year,
            month,
            day,
            hour,
            minute,
            second,
            validity.into(),
            self.as_core(),
        )
        .map_err(crate::leap::coverage_error)?;
        Ok(PyResolvedTimeScales {
            scales: result.value,
            degradation: result.degraded.map(degrade_reason_label),
        })
    }

    pub(crate) fn resolve_utc_unix_microseconds(
        &self,
        unix_micros: i64,
        validity: PyValidityMode,
    ) -> PyResult<PyResolvedTimeScales> {
        let result = TimeScales::from_utc_unix_microseconds_validated_with_tables(
            unix_micros,
            validity.into(),
            self.as_core(),
        )
        .map_err(crate::leap::coverage_error)?;
        Ok(PyResolvedTimeScales {
            scales: result.value,
            degradation: result.degraded.map(degrade_reason_label),
        })
    }
}

#[pymethods]
impl PyTimeTables {
    #[new]
    fn new(
        leap_seconds: Vec<PyRef<'_, PyLeapSecondEntry>>,
        ut1_utc: Vec<PyRef<'_, PyUt1Entry>>,
    ) -> PyResult<Self> {
        Self::from_entries(
            leap_seconds
                .iter()
                .map(|row| LeapSecondEntry {
                    mjd: row.mjd,
                    tai_utc: row.tai_utc,
                })
                .collect(),
            ut1_utc
                .iter()
                .map(|row| Ut1Entry {
                    mjd: row.mjd,
                    ut1_utc: row.ut1_utc,
                })
                .collect(),
        )
    }

    /// The built-in tables.
    #[staticmethod]
    fn embedded() -> Self {
        let tables = TimeTables::embedded();
        Self {
            leap_seconds: tables.leap_seconds.to_vec(),
            ut1_utc: tables.ut1_utc.to_vec(),
        }
    }

    /// The first and last day of the leap seconds.
    fn leap_second_table(&self) -> crate::frames::PyLeapSecondTable {
        self.as_core().leap_second_table().into()
    }

    /// The interval of the UT1 table, for `check_ut1_coverage`.
    fn ut1_coverage(&self) -> crate::frames::PyUt1Coverage {
        crate::frames::PyUt1Coverage {
            inner: self.as_core().ut1_coverage(),
        }
    }

    #[pyo3(signature = (scale, year, month, day, hour=0, minute=0, second=0.0, *, validity=PyValidityMode::default()))]
    #[allow(clippy::too_many_arguments, clippy::wrong_self_convention)]
    fn from_scale(
        &self,
        scale: PyTimeScale,
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
        validity: PyValidityMode,
    ) -> PyResult<PyResolvedTimeScales> {
        self.resolve(scale, year, month, day, hour, minute, second, validity)
    }
}

#[pyclass(module = "sidereon._sidereon", name = "ResolvedTimeScales", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct PyResolvedTimeScales {
    scales: TimeScales,
    degradation: Option<&'static str>,
}

impl PyResolvedTimeScales {
    pub(crate) fn from_core(scales: TimeScales, degradation: Option<&'static str>) -> Self {
        Self {
            scales,
            degradation,
        }
    }

    pub(crate) fn scales(&self) -> TimeScales {
        self.scales
    }
}

#[pymethods]
impl PyResolvedTimeScales {
    /// Resolve time scales directly from a split Terrestrial Time Julian date.
    #[staticmethod]
    fn from_tt_split(jd_whole: f64, tt_fraction: f64) -> PyResult<Self> {
        let scales = TimeScales::from_tt_split(jd_whole, tt_fraction)
            .map_err(crate::leap::coverage_error)?;
        Ok(Self {
            scales,
            degradation: scales.ut1_degraded.map(degrade_reason_label),
        })
    }

    /// Resolve time scales from a split Terrestrial Time Julian date under an
    /// explicit UT1 [`ValidityMode`].
    #[staticmethod]
    #[pyo3(signature = (jd_whole, tt_fraction, *, validity=PyValidityMode::default()))]
    fn from_tt_split_validated(
        jd_whole: f64,
        tt_fraction: f64,
        validity: PyValidityMode,
    ) -> PyResult<Self> {
        let result = TimeScales::from_tt_split_validated(jd_whole, tt_fraction, validity.into())
            .map_err(crate::leap::coverage_error)?;
        Ok(Self {
            scales: result.value,
            degradation: result.degraded.map(degrade_reason_label),
        })
    }

    /// Shared integer Julian-day boundary (TAI-aligned).
    #[getter]
    fn jd_whole(&self) -> f64 {
        self.scales.jd_whole
    }

    /// TT day fraction relative to `jd_whole`.
    #[getter]
    fn tt_fraction(&self) -> f64 {
        self.scales.tt_fraction
    }

    /// UT1 day fraction relative to `jd_whole`.
    #[getter]
    fn ut1_fraction(&self) -> f64 {
        self.scales.ut1_fraction
    }

    /// TDB day fraction relative to `jd_whole`.
    #[getter]
    fn tdb_fraction(&self) -> f64 {
        self.scales.tdb_fraction
    }

    /// Full TT Julian date.
    #[getter]
    fn jd_tt(&self) -> f64 {
        self.scales.jd_tt
    }

    /// Full UT1 Julian date.
    #[getter]
    fn jd_ut1(&self) -> f64 {
        self.scales.jd_ut1
    }

    /// Full TDB Julian date.
    #[getter]
    fn jd_tdb(&self) -> f64 {
        self.scales.jd_tdb
    }

    /// Full TCG Julian date.
    #[getter]
    fn jd_tcg(&self) -> f64 {
        self.scales.jd_tcg()
    }

    /// TCG day fraction relative to `jd_whole`.
    #[getter]
    fn tcg_fraction(&self) -> f64 {
        self.scales.tcg_fraction()
    }

    /// Full TCB Julian date.
    #[getter]
    fn jd_tcb(&self) -> f64 {
        self.scales.jd_tcb()
    }

    /// TCB day fraction relative to `jd_whole`.
    #[getter]
    fn tcb_fraction(&self) -> f64 {
        self.scales.tcb_fraction()
    }

    /// UT1 degradation reason reported on the resolved time scales, or `None`.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.scales.ut1_degraded.map(degrade_reason_label)
    }

    #[getter]
    fn tt_jd_split(&self) -> PyResult<PyJulianDate> {
        self.scales
            .tt_julian_date_split()
            .map(PyJulianDate::from)
            .map_err(crate::time_convert::py_error)
    }

    #[getter]
    fn ut1_jd_split(&self) -> PyResult<PyJulianDate> {
        self.scales
            .ut1_julian_date_split()
            .map(PyJulianDate::from)
            .map_err(crate::time_convert::py_error)
    }

    #[getter]
    fn tdb_jd_split(&self) -> PyResult<PyJulianDate> {
        self.scales
            .tdb_julian_date_split()
            .map(PyJulianDate::from)
            .map_err(crate::time_convert::py_error)
    }

    #[getter]
    fn degradation(&self) -> Option<&'static str> {
        self.degradation
    }

    /// Greenwich Mean Sidereal Time, radians in `[0, 2pi)`.
    fn gmst_radians(&self) -> PyResult<f64> {
        sidereon_core::astro::frames::transforms::greenwich_mean_sidereal_time_radians(&self.scales)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn gast_radians(&self) -> PyResult<f64> {
        sidereon_core::astro::frames::transforms::greenwich_apparent_sidereal_time_radians(
            &self.scales,
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// 3x3 TEME-to-GCRS rotation matrix at these time scales as a numpy `(3, 3)` array.
    fn teme_to_gcrs_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let matrix = sidereon_core::astro::frames::transforms::teme_to_gcrs_matrix(&self.scales)
            .map_err(crate::frames::frame_transform_value_error)?;
        Ok(crate::marshal::mat3_to_array(py, &matrix))
    }

    fn __eq__(&self, other: &PyResolvedTimeScales) -> bool {
        self.scales == other.scales && self.degradation == other.degradation
    }

    fn __repr__(&self) -> String {
        format!(
            "ResolvedTimeScales(jd_whole={}, tt_fraction={}, degradation={:?})",
            self.scales.jd_whole, self.scales.tt_fraction, self.degradation
        )
    }
}

/// Resolve time scales directly from a split Terrestrial Time Julian date.
#[pyfunction]
fn time_scales_from_tt_split(jd_whole: f64, tt_fraction: f64) -> PyResult<PyResolvedTimeScales> {
    PyResolvedTimeScales::from_tt_split(jd_whole, tt_fraction)
}

/// Resolve time scales from a split Terrestrial Time Julian date under an
/// explicit UT1 [`ValidityMode`].
#[pyfunction]
#[pyo3(signature = (jd_whole, tt_fraction, *, validity=PyValidityMode::default()))]
fn time_scales_from_tt_split_validated(
    jd_whole: f64,
    tt_fraction: f64,
    validity: PyValidityMode,
) -> PyResult<PyResolvedTimeScales> {
    PyResolvedTimeScales::from_tt_split_validated(jd_whole, tt_fraction, validity)
}

#[pyclass(module = "sidereon._sidereon", name = "EopFlag", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyEopFlag {
    FINAL,
    PREDICTED,
}

#[pymethods]
impl PyEopFlag {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl TryFrom<core::EopFlag> for PyEopFlag {
    type Error = PyErr;

    fn try_from(value: core::EopFlag) -> PyResult<Self> {
        match value {
            core::EopFlag::Final => Ok(Self::FINAL),
            core::EopFlag::Predicted => Ok(Self::PREDICTED),
            _ => Err(EopFileError::new_err("unrecognized EopFlag")),
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "FinalsValueSource", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyFinalsValueSource {
    BULLETIN_B,
    BULLETIN_A_FINAL,
    BULLETIN_A_PREDICTED,
}

#[pymethods]
impl PyFinalsValueSource {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl TryFrom<core::FinalsValueSource> for PyFinalsValueSource {
    type Error = PyErr;

    fn try_from(value: core::FinalsValueSource) -> PyResult<Self> {
        match value {
            core::FinalsValueSource::BulletinB => Ok(Self::BULLETIN_B),
            core::FinalsValueSource::BulletinAFinal => Ok(Self::BULLETIN_A_FINAL),
            core::FinalsValueSource::BulletinAPredicted => Ok(Self::BULLETIN_A_PREDICTED),
            _ => Err(EopFileError::new_err("unrecognized FinalsValueSource")),
        }
    }
}

#[pyclass(
    module = "sidereon._sidereon",
    name = "CelestialPoleConvention",
    eq,
    eq_int
)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyCelestialPoleConvention {
    IAU2000A,
    IAU1980,
}

#[pymethods]
impl PyCelestialPoleConvention {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl TryFrom<core::CelestialPoleConvention> for PyCelestialPoleConvention {
    type Error = PyErr;

    fn try_from(value: core::CelestialPoleConvention) -> PyResult<Self> {
        match value {
            core::CelestialPoleConvention::Iau2000A => Ok(Self::IAU2000A),
            core::CelestialPoleConvention::Iau1980 => Ok(Self::IAU1980),
            _ => Err(EopFileError::new_err(
                "unrecognized CelestialPoleConvention",
            )),
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "C04Series", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyC04Series {
    EOP_20_C04,
    EOP_14_C04,
}

#[pymethods]
impl PyC04Series {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl TryFrom<core::C04Series> for PyC04Series {
    type Error = PyErr;

    fn try_from(value: core::C04Series) -> PyResult<Self> {
        match value {
            core::C04Series::Eop20C04 => Ok(Self::EOP_20_C04),
            core::C04Series::Eop14C04 => Ok(Self::EOP_14_C04),
            _ => Err(EopFileError::new_err("unrecognized C04Series")),
        }
    }
}

#[pyclass(
    module = "sidereon._sidereon",
    name = "LeapSecondFileFormat",
    eq,
    eq_int
)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyLeapSecondFileFormat {
    LEAP_SECONDS_LIST,
    IERS_LEAP_SECOND_DAT,
    USNO_TAI_UTC_DAT,
}

#[pymethods]
impl PyLeapSecondFileFormat {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl TryFrom<core::LeapSecondFileFormat> for PyLeapSecondFileFormat {
    type Error = PyErr;

    fn try_from(value: core::LeapSecondFileFormat) -> PyResult<Self> {
        match value {
            core::LeapSecondFileFormat::LeapSecondsList => Ok(Self::LEAP_SECONDS_LIST),
            core::LeapSecondFileFormat::IersLeapSecondDat => Ok(Self::IERS_LEAP_SECOND_DAT),
            core::LeapSecondFileFormat::UsnoTaiUtcDat => Ok(Self::USNO_TAI_UTC_DAT),
            _ => Err(EopFileError::new_err("unrecognized LeapSecondFileFormat")),
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "MissingFieldPolicy", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub(crate) enum PyMissingFieldPolicy {
    SKIP_ROW,
    ZERO,
    KEEP,
}

#[pymethods]
impl PyMissingFieldPolicy {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

crate::engine_default!(PyMissingFieldPolicy: sidereon_core::astro::time::eop::MissingFieldPolicy = sidereon_core::astro::time::eop::MissingFieldPolicy::default(), [SKIP_ROW, ZERO, KEEP]);

impl TryFrom<core::MissingFieldPolicy> for PyMissingFieldPolicy {
    type Error = PyErr;

    fn try_from(value: core::MissingFieldPolicy) -> PyResult<Self> {
        match value {
            core::MissingFieldPolicy::SkipRow => Ok(Self::SKIP_ROW),
            core::MissingFieldPolicy::Zero => Ok(Self::ZERO),
            core::MissingFieldPolicy::Keep => Ok(Self::KEEP),
            _ => Err(EopFileError::new_err("unrecognized MissingFieldPolicy")),
        }
    }
}

impl From<PyMissingFieldPolicy> for core::MissingFieldPolicy {
    fn from(policy: PyMissingFieldPolicy) -> Self {
        match policy {
            PyMissingFieldPolicy::SKIP_ROW => Self::SkipRow,
            PyMissingFieldPolicy::ZERO => Self::Zero,
            PyMissingFieldPolicy::KEEP => Self::Keep,
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "FinalsRow", frozen)]
struct PyFinalsRow(core::FinalsRow);

#[pymethods]
impl PyFinalsRow {
    #[getter]
    fn year(&self) -> i32 {
        self.0.year
    }

    #[getter]
    fn month(&self) -> u8 {
        self.0.month
    }

    #[getter]
    fn day(&self) -> u8 {
        self.0.day
    }

    #[getter]
    fn mjd(&self) -> f64 {
        self.0.mjd
    }

    #[getter]
    fn mjd_utc(&self) -> i32 {
        self.0.mjd_utc
    }

    #[getter]
    fn pm_flag_a(&self) -> PyResult<Option<PyEopFlag>> {
        self.0.pm_flag_a.map(TryInto::try_into).transpose()
    }

    #[getter]
    fn pm_x_a_arcsec(&self) -> Option<f64> {
        self.0.pm_x_a_arcsec
    }

    #[getter]
    fn pm_x_a_sigma_arcsec(&self) -> Option<f64> {
        self.0.pm_x_a_sigma_arcsec
    }

    #[getter]
    fn pm_y_a_arcsec(&self) -> Option<f64> {
        self.0.pm_y_a_arcsec
    }

    #[getter]
    fn pm_y_a_sigma_arcsec(&self) -> Option<f64> {
        self.0.pm_y_a_sigma_arcsec
    }

    #[getter]
    fn ut1_flag_a(&self) -> PyResult<Option<PyEopFlag>> {
        self.0.ut1_flag_a.map(TryInto::try_into).transpose()
    }

    #[getter]
    fn ut1_utc_a_s(&self) -> Option<f64> {
        self.0.ut1_utc_a_s
    }

    #[getter]
    fn ut1_utc_a_sigma_s(&self) -> Option<f64> {
        self.0.ut1_utc_a_sigma_s
    }

    #[getter]
    fn lod_a_ms(&self) -> Option<f64> {
        self.0.lod_a_ms
    }

    #[getter]
    fn lod_a_sigma_ms(&self) -> Option<f64> {
        self.0.lod_a_sigma_ms
    }

    #[getter]
    fn celestial_flag_a(&self) -> PyResult<Option<PyEopFlag>> {
        self.0.celestial_flag_a.map(TryInto::try_into).transpose()
    }

    #[getter]
    fn dx_a_mas(&self) -> Option<f64> {
        self.0.dx_a_mas
    }

    #[getter]
    fn dx_a_sigma_mas(&self) -> Option<f64> {
        self.0.dx_a_sigma_mas
    }

    #[getter]
    fn dy_a_mas(&self) -> Option<f64> {
        self.0.dy_a_mas
    }

    #[getter]
    fn dy_a_sigma_mas(&self) -> Option<f64> {
        self.0.dy_a_sigma_mas
    }

    #[getter]
    fn dpsi_a_mas(&self) -> Option<f64> {
        self.0.dpsi_a_mas
    }

    #[getter]
    fn dpsi_a_sigma_mas(&self) -> Option<f64> {
        self.0.dpsi_a_sigma_mas
    }

    #[getter]
    fn deps_a_mas(&self) -> Option<f64> {
        self.0.deps_a_mas
    }

    #[getter]
    fn deps_a_sigma_mas(&self) -> Option<f64> {
        self.0.deps_a_sigma_mas
    }

    #[getter]
    fn pm_x_b_arcsec(&self) -> Option<f64> {
        self.0.pm_x_b_arcsec
    }

    #[getter]
    fn pm_y_b_arcsec(&self) -> Option<f64> {
        self.0.pm_y_b_arcsec
    }

    #[getter]
    fn ut1_utc_b_s(&self) -> Option<f64> {
        self.0.ut1_utc_b_s
    }

    #[getter]
    fn dx_b_mas(&self) -> Option<f64> {
        self.0.dx_b_mas
    }

    #[getter]
    fn dy_b_mas(&self) -> Option<f64> {
        self.0.dy_b_mas
    }

    #[getter]
    fn dpsi_b_mas(&self) -> Option<f64> {
        self.0.dpsi_b_mas
    }

    #[getter]
    fn deps_b_mas(&self) -> Option<f64> {
        self.0.deps_b_mas
    }

    #[pyo3(signature = (prefer_bulletin_b=sidereon_core::astro::time::eop::FinalsConversionOptions::default().prefer_bulletin_b), text_signature = "($self, prefer_bulletin_b=True)")]
    fn resolved_ut1_utc_s(
        &self,
        prefer_bulletin_b: bool,
    ) -> PyResult<Option<(f64, PyFinalsValueSource)>> {
        self.0
            .resolved_ut1_utc_s(prefer_bulletin_b)
            .map(|(value, source)| Ok((value, source.try_into()?)))
            .transpose()
    }

    #[pyo3(signature = (prefer_bulletin_b=sidereon_core::astro::time::eop::FinalsConversionOptions::default().prefer_bulletin_b), text_signature = "($self, prefer_bulletin_b=True)")]
    fn resolved_polar_motion_arcsec(
        &self,
        prefer_bulletin_b: bool,
    ) -> PyResult<Option<([f64; 2], PyFinalsValueSource)>> {
        self.0
            .resolved_polar_motion_arcsec(prefer_bulletin_b)
            .map(|(value, source)| Ok((value, source.try_into()?)))
            .transpose()
    }

    #[pyo3(signature = (prefer_bulletin_b=sidereon_core::astro::time::eop::FinalsConversionOptions::default().prefer_bulletin_b), text_signature = "($self, prefer_bulletin_b=True)")]
    fn resolved_celestial_pole_iau2000a_mas(
        &self,
        prefer_bulletin_b: bool,
    ) -> PyResult<Option<([f64; 2], PyFinalsValueSource)>> {
        self.0
            .resolved_celestial_pole_iau2000a_mas(prefer_bulletin_b)
            .map(|(value, source)| Ok((value, source.try_into()?)))
            .transpose()
    }

    #[pyo3(signature = (prefer_bulletin_b=sidereon_core::astro::time::eop::FinalsConversionOptions::default().prefer_bulletin_b), text_signature = "($self, prefer_bulletin_b=True)")]
    fn resolved_celestial_pole_iau1980_mas(
        &self,
        prefer_bulletin_b: bool,
    ) -> PyResult<Option<([f64; 2], PyFinalsValueSource)>> {
        self.0
            .resolved_celestial_pole_iau1980_mas(prefer_bulletin_b)
            .map(|(value, source)| Ok((value, source.try_into()?)))
            .transpose()
    }
}

#[pyclass(module = "sidereon._sidereon", name = "C04Row", frozen)]
struct PyC04Row(core::C04Row);

#[pymethods]
impl PyC04Row {
    #[getter]
    fn year(&self) -> i32 {
        self.0.year
    }

    #[getter]
    fn month(&self) -> u8 {
        self.0.month
    }

    #[getter]
    fn day(&self) -> u8 {
        self.0.day
    }

    #[getter]
    fn hour(&self) -> u8 {
        self.0.hour
    }

    #[getter]
    fn mjd(&self) -> f64 {
        self.0.mjd
    }

    #[getter]
    fn mjd_utc(&self) -> i32 {
        self.0.mjd_utc
    }

    #[getter]
    fn pm_x_arcsec(&self) -> Option<f64> {
        self.0.pm_x_arcsec
    }

    #[getter]
    fn pm_x_sigma_arcsec(&self) -> Option<f64> {
        self.0.pm_x_sigma_arcsec
    }

    #[getter]
    fn pm_y_arcsec(&self) -> Option<f64> {
        self.0.pm_y_arcsec
    }

    #[getter]
    fn pm_y_sigma_arcsec(&self) -> Option<f64> {
        self.0.pm_y_sigma_arcsec
    }

    #[getter]
    fn ut1_utc_s(&self) -> Option<f64> {
        self.0.ut1_utc_s
    }

    #[getter]
    fn ut1_utc_sigma_s(&self) -> Option<f64> {
        self.0.ut1_utc_sigma_s
    }

    #[getter]
    fn lod_s(&self) -> Option<f64> {
        self.0.lod_s
    }

    #[getter]
    fn lod_sigma_s(&self) -> Option<f64> {
        self.0.lod_sigma_s
    }

    #[getter]
    fn dx_arcsec(&self) -> Option<f64> {
        self.0.dx_arcsec
    }

    #[getter]
    fn dx_sigma_arcsec(&self) -> Option<f64> {
        self.0.dx_sigma_arcsec
    }

    #[getter]
    fn dy_arcsec(&self) -> Option<f64> {
        self.0.dy_arcsec
    }

    #[getter]
    fn dy_sigma_arcsec(&self) -> Option<f64> {
        self.0.dy_sigma_arcsec
    }

    #[getter]
    fn dpsi_arcsec(&self) -> Option<f64> {
        self.0.dpsi_arcsec
    }

    #[getter]
    fn dpsi_sigma_arcsec(&self) -> Option<f64> {
        self.0.dpsi_sigma_arcsec
    }

    #[getter]
    fn deps_arcsec(&self) -> Option<f64> {
        self.0.deps_arcsec
    }

    #[getter]
    fn deps_sigma_arcsec(&self) -> Option<f64> {
        self.0.deps_sigma_arcsec
    }

    #[getter]
    fn pm_x_rate_arcsec_per_day(&self) -> Option<f64> {
        self.0.pm_x_rate_arcsec_per_day
    }

    #[getter]
    fn pm_x_rate_sigma_arcsec_per_day(&self) -> Option<f64> {
        self.0.pm_x_rate_sigma_arcsec_per_day
    }

    #[getter]
    fn pm_y_rate_arcsec_per_day(&self) -> Option<f64> {
        self.0.pm_y_rate_arcsec_per_day
    }

    #[getter]
    fn pm_y_rate_sigma_arcsec_per_day(&self) -> Option<f64> {
        self.0.pm_y_rate_sigma_arcsec_per_day
    }
}

#[pyclass(module = "sidereon._sidereon", name = "LeapSecondFileEntry", frozen)]
struct PyLeapSecondFileEntry(core::LeapSecondFileEntry);

#[pymethods]
impl PyLeapSecondFileEntry {
    #[getter]
    fn mjd_utc(&self) -> i32 {
        self.0.mjd_utc
    }

    #[getter]
    fn year(&self) -> i32 {
        self.0.year
    }

    #[getter]
    fn month(&self) -> u8 {
        self.0.month
    }

    #[getter]
    fn day(&self) -> u8 {
        self.0.day
    }

    #[getter]
    fn tai_utc_s(&self) -> f64 {
        self.0.tai_utc_s
    }

    #[getter]
    fn ntp_seconds(&self) -> Option<u64> {
        self.0.ntp_seconds
    }

    #[getter]
    fn drift_ref_mjd(&self) -> Option<f64> {
        self.0.drift_ref_mjd
    }

    #[getter]
    fn drift_rate_s_per_day(&self) -> Option<f64> {
        self.0.drift_rate_s_per_day
    }
}

#[pyclass(module = "sidereon._sidereon", name = "LeapSecondFile", frozen)]
pub(crate) struct PyLeapSecondFile(core::LeapSecondFile);

impl PyLeapSecondFile {
    pub(crate) fn core_entries(&self) -> Vec<LeapSecondEntry> {
        self.0.to_leap_second_entries()
    }
}

#[pymethods]
impl PyLeapSecondFile {
    #[getter]
    fn format(&self) -> PyResult<PyLeapSecondFileFormat> {
        self.0.format.try_into()
    }

    #[getter]
    fn entries(&self) -> Vec<PyLeapSecondFileEntry> {
        self.0
            .entries
            .iter()
            .copied()
            .map(PyLeapSecondFileEntry)
            .collect()
    }

    #[getter]
    fn updated_ntp_s(&self) -> Option<u64> {
        self.0.updated_ntp_s
    }

    #[getter]
    fn expires_ntp_s(&self) -> Option<u64> {
        self.0.expires_ntp_s
    }

    #[getter]
    fn expires_mjd(&self) -> Option<i32> {
        self.0.expires_mjd
    }

    #[getter]
    fn expires_date(&self) -> Option<(i32, u8, u8)> {
        self.0.expires_date
    }

    #[getter]
    fn sha1_digest(&self) -> Option<[u32; 5]> {
        self.0.sha1_digest
    }

    fn to_leap_second_entries(&self) -> Vec<PyLeapSecondEntry> {
        self.core_entries()
            .into_iter()
            .map(|entry| PyLeapSecondEntry::new(entry.mjd, entry.tai_utc))
            .collect()
    }

    fn leap_second_table(&self) -> crate::frames::PyLeapSecondTable {
        self.0.leap_second_table().into()
    }

    fn tai_minus_utc_at_mjd(&self, mjd_utc: f64) -> Option<f64> {
        self.0.tai_minus_utc_at_mjd(mjd_utc)
    }

    fn is_expired_at_mjd(&self, mjd_utc: i32) -> Option<bool> {
        self.0.is_expired_at_mjd(mjd_utc)
    }

    fn is_expired_at_jd(&self, jd_utc: f64) -> Option<bool> {
        self.0.is_expired_at_jd(jd_utc)
    }

    fn expiration_status_at_mjd(&self, mjd_utc: i32) -> PyResult<PyLeapSecondExpirationStatus> {
        use core::LeapSecondExpirationStatus as Status;
        match self.0.expiration_status_at_mjd(mjd_utc) {
            Status::Valid { expires_mjd } => Ok(PyLeapSecondExpirationStatus {
                kind: "valid",
                expires_mjd: Some(expires_mjd),
                days_expired: None,
            }),
            Status::Expired {
                expires_mjd,
                days_expired,
            } => Ok(PyLeapSecondExpirationStatus {
                kind: "expired",
                expires_mjd: Some(expires_mjd),
                days_expired: Some(days_expired),
            }),
            Status::Unspecified => Ok(PyLeapSecondExpirationStatus {
                kind: "unspecified",
                expires_mjd: None,
                days_expired: None,
            }),
            _ => Err(EopFileError::new_err(
                "unrecognized leap-second expiration status",
            )),
        }
    }
}

#[pyclass(
    module = "sidereon._sidereon",
    name = "LeapSecondExpirationStatus",
    frozen,
    get_all
)]
struct PyLeapSecondExpirationStatus {
    kind: &'static str,
    expires_mjd: Option<i32>,
    days_expired: Option<i32>,
}

#[pyclass(
    module = "sidereon._sidereon",
    name = "FinalsConversionOptions",
    frozen
)]
struct PyFinalsConversionOptions(core::FinalsConversionOptions);

#[pymethods]
impl PyFinalsConversionOptions {
    #[new]
    #[pyo3(signature = (*, prefer_bulletin_b=sidereon_core::astro::time::eop::FinalsConversionOptions::default().prefer_bulletin_b, include_predictions=sidereon_core::astro::time::eop::FinalsConversionOptions::default().include_predictions, missing_lod=PyMissingFieldPolicy::default(), missing_celestial_pole=PyMissingFieldPolicy::default()), text_signature = "(*, prefer_bulletin_b=True, include_predictions=True, missing_lod=..., missing_celestial_pole=...)")]
    fn new(
        prefer_bulletin_b: bool,
        include_predictions: bool,
        missing_lod: PyMissingFieldPolicy,
        missing_celestial_pole: PyMissingFieldPolicy,
    ) -> Self {
        Self(
            core::FinalsConversionOptions::new()
                .with_prefer_bulletin_b(prefer_bulletin_b)
                .with_include_predictions(include_predictions)
                .with_missing_lod(missing_lod.into())
                .with_missing_celestial_pole(missing_celestial_pole.into()),
        )
    }

    #[getter]
    fn prefer_bulletin_b(&self) -> bool {
        self.0.prefer_bulletin_b
    }

    #[getter]
    fn include_predictions(&self) -> bool {
        self.0.include_predictions
    }

    #[getter]
    fn missing_lod(&self) -> PyResult<PyMissingFieldPolicy> {
        self.0.missing_lod.try_into()
    }

    #[getter]
    fn missing_celestial_pole(&self) -> PyResult<PyMissingFieldPolicy> {
        self.0.missing_celestial_pole.try_into()
    }
}

#[pyclass(module = "sidereon._sidereon", name = "FinalsTable", frozen)]
struct PyFinalsTable(core::FinalsTable);

#[pymethods]
impl PyFinalsTable {
    #[getter]
    fn rows(&self) -> Vec<PyFinalsRow> {
        self.0.rows.iter().copied().map(PyFinalsRow).collect()
    }

    #[getter]
    fn convention(&self) -> PyResult<PyCelestialPoleConvention> {
        self.0.convention.try_into()
    }

    #[getter]
    fn first_predicted_mjd(&self) -> Option<i32> {
        self.0.first_predicted_mjd()
    }

    #[getter]
    fn last_bulletin_b_mjd(&self) -> Option<i32> {
        self.0.last_bulletin_b_mjd()
    }

    #[pyo3(signature = (*, options=None))]
    fn to_ut1_entries(&self, options: Option<&PyFinalsConversionOptions>) -> Vec<PyUt1Entry> {
        let options =
            options.map_or_else(core::FinalsConversionOptions::default, |options| options.0);
        self.0
            .to_ut1_entries(&options)
            .into_iter()
            .map(Into::into)
            .collect()
    }

    #[pyo3(signature = (*, options=None))]
    fn to_iers2010_samples(
        &self,
        options: Option<&PyFinalsConversionOptions>,
    ) -> PyResult<Vec<PyIers2010EopSample>> {
        let options =
            options.map_or_else(core::FinalsConversionOptions::default, |options| options.0);
        self.0
            .to_iers2010_samples(&options)
            .map(|rows| rows.into_iter().map(PyIers2010EopSample).collect())
            .map_err(eop_error)
    }

    #[pyo3(signature = (*, options=None, leap_seconds=None))]
    fn to_iers2010_provider(
        &self,
        options: Option<&PyFinalsConversionOptions>,
        leap_seconds: Option<&PyLeapSecondFile>,
    ) -> PyResult<PyIers2010EarthOrientationProvider> {
        let options =
            options.map_or_else(core::FinalsConversionOptions::default, |options| options.0);
        let value = match leap_seconds {
            Some(leaps) => self
                .0
                .to_iers2010_provider_with_leap_seconds(leaps.core_entries(), &options),
            None => self.0.to_iers2010_provider(&options),
        };
        value
            .map(Arc::new)
            .map(PyIers2010EarthOrientationProvider)
            .map_err(eop_error)
    }

    #[pyo3(signature = (mjd_utc, *, options=None))]
    fn bracket_iers2010_samples(
        &self,
        mjd_utc: i32,
        options: Option<&PyFinalsConversionOptions>,
    ) -> PyResult<(PyIers2010EopSample, PyIers2010EopSample)> {
        let options =
            options.map_or_else(core::FinalsConversionOptions::default, |options| options.0);
        self.0
            .bracket_iers2010_samples(mjd_utc, &options)
            .map(|(before, after)| (PyIers2010EopSample(before), PyIers2010EopSample(after)))
            .map_err(eop_error)
    }

    #[pyo3(signature = (leap_seconds, *, options=None))]
    fn to_polar_motion_samples(
        &self,
        leap_seconds: &PyLeapSecondFile,
        options: Option<&PyFinalsConversionOptions>,
    ) -> PyResult<Vec<PyPolarMotionSample>> {
        let options =
            options.map_or_else(core::FinalsConversionOptions::default, |options| options.0);
        self.0
            .to_polar_motion_samples(&leap_seconds.core_entries(), &options)
            .map(|rows| rows.into_iter().map(PyPolarMotionSample).collect())
            .map_err(eop_error)
    }

    #[pyo3(signature = (leap_seconds, *, options=None))]
    fn to_polar_motion_provider(
        &self,
        leap_seconds: &PyLeapSecondFile,
        options: Option<&PyFinalsConversionOptions>,
    ) -> PyResult<PyPolarMotionProvider> {
        let options =
            options.map_or_else(core::FinalsConversionOptions::default, |options| options.0);
        self.0
            .to_polar_motion_provider(leap_seconds.core_entries(), &options)
            .map(Arc::new)
            .map(PyPolarMotionProvider)
            .map_err(eop_error)
    }

    #[pyo3(signature = (leap_seconds, *, options=None))]
    fn to_time_tables(
        &self,
        leap_seconds: &PyLeapSecondFile,
        options: Option<&PyFinalsConversionOptions>,
    ) -> PyResult<PyTimeTables> {
        let options =
            options.map_or_else(core::FinalsConversionOptions::default, |options| options.0);
        PyTimeTables::from_entries(leap_seconds.core_entries(), self.0.to_ut1_entries(&options))
    }
}

#[pyclass(module = "sidereon._sidereon", name = "C04ConversionOptions", frozen)]
struct PyC04ConversionOptions(core::C04ConversionOptions);

#[pymethods]
impl PyC04ConversionOptions {
    #[new]
    #[pyo3(signature = (*, use_pole_rates=sidereon_core::astro::time::eop::C04ConversionOptions::default().use_pole_rates, missing_lod=PyMissingFieldPolicy::default(), missing_celestial_pole=PyMissingFieldPolicy::default()), text_signature = "(*, use_pole_rates=True, missing_lod=..., missing_celestial_pole=...)")]
    fn new(
        use_pole_rates: bool,
        missing_lod: PyMissingFieldPolicy,
        missing_celestial_pole: PyMissingFieldPolicy,
    ) -> Self {
        Self(
            core::C04ConversionOptions::new()
                .with_use_pole_rates(use_pole_rates)
                .with_missing_lod(missing_lod.into())
                .with_missing_celestial_pole(missing_celestial_pole.into()),
        )
    }

    #[getter]
    fn use_pole_rates(&self) -> bool {
        self.0.use_pole_rates
    }

    #[getter]
    fn missing_lod(&self) -> PyResult<PyMissingFieldPolicy> {
        self.0.missing_lod.try_into()
    }

    #[getter]
    fn missing_celestial_pole(&self) -> PyResult<PyMissingFieldPolicy> {
        self.0.missing_celestial_pole.try_into()
    }
}

#[pyclass(module = "sidereon._sidereon", name = "C04Table", frozen)]
struct PyC04Table(core::C04Table);

#[pymethods]
impl PyC04Table {
    #[getter]
    fn rows(&self) -> Vec<PyC04Row> {
        self.0.rows.iter().copied().map(PyC04Row).collect()
    }

    #[getter]
    fn convention(&self) -> PyResult<PyCelestialPoleConvention> {
        self.0.convention.try_into()
    }

    #[getter]
    fn series(&self) -> PyResult<PyC04Series> {
        self.0.series.try_into()
    }

    fn to_ut1_entries(&self) -> PyResult<Vec<PyUt1Entry>> {
        self.0
            .to_ut1_entries()
            .map(|rows| rows.into_iter().map(Into::into).collect())
            .map_err(eop_error)
    }

    #[pyo3(signature = (*, options=None))]
    fn to_iers2010_samples(
        &self,
        options: Option<&PyC04ConversionOptions>,
    ) -> PyResult<Vec<PyIers2010EopSample>> {
        let options = options.map_or_else(core::C04ConversionOptions::default, |options| options.0);
        self.0
            .to_iers2010_samples(&options)
            .map(|rows| rows.into_iter().map(PyIers2010EopSample).collect())
            .map_err(eop_error)
    }

    #[pyo3(signature = (*, options=None, leap_seconds=None))]
    fn to_iers2010_provider(
        &self,
        options: Option<&PyC04ConversionOptions>,
        leap_seconds: Option<&PyLeapSecondFile>,
    ) -> PyResult<PyIers2010EarthOrientationProvider> {
        let options = options.map_or_else(core::C04ConversionOptions::default, |options| options.0);
        let value = match leap_seconds {
            Some(leaps) => self
                .0
                .to_iers2010_provider_with_leap_seconds(leaps.core_entries(), &options),
            None => self.0.to_iers2010_provider(&options),
        };
        value
            .map(Arc::new)
            .map(PyIers2010EarthOrientationProvider)
            .map_err(eop_error)
    }

    #[pyo3(signature = (mjd_utc, *, options=None))]
    fn bracket_iers2010_samples(
        &self,
        mjd_utc: i32,
        options: Option<&PyC04ConversionOptions>,
    ) -> PyResult<(PyIers2010EopSample, PyIers2010EopSample)> {
        let options = options.map_or_else(core::C04ConversionOptions::default, |options| options.0);
        self.0
            .bracket_iers2010_samples(mjd_utc, &options)
            .map(|(before, after)| (PyIers2010EopSample(before), PyIers2010EopSample(after)))
            .map_err(eop_error)
    }

    fn to_polar_motion_samples(
        &self,
        leap_seconds: &PyLeapSecondFile,
    ) -> PyResult<Vec<PyPolarMotionSample>> {
        self.0
            .to_polar_motion_samples(&leap_seconds.core_entries())
            .map(|rows| rows.into_iter().map(PyPolarMotionSample).collect())
            .map_err(eop_error)
    }

    fn to_polar_motion_provider(
        &self,
        leap_seconds: &PyLeapSecondFile,
    ) -> PyResult<PyPolarMotionProvider> {
        self.0
            .to_polar_motion_provider(leap_seconds.core_entries())
            .map(Arc::new)
            .map(PyPolarMotionProvider)
            .map_err(eop_error)
    }

    fn to_time_tables(&self, leap_seconds: &PyLeapSecondFile) -> PyResult<PyTimeTables> {
        PyTimeTables::from_entries(
            leap_seconds.core_entries(),
            self.0.to_ut1_entries().map_err(eop_error)?,
        )
    }
}

#[pyfunction]
fn parse_finals2000a(data: &[u8]) -> PyResult<PyFinalsTable> {
    core::parse_finals2000a(data)
        .map(PyFinalsTable)
        .map_err(eop_error)
}

#[pyfunction]
fn parse_finals_iau1980(data: &[u8]) -> PyResult<PyFinalsTable> {
    core::parse_finals_iau1980(data)
        .map(PyFinalsTable)
        .map_err(eop_error)
}

#[pyfunction]
fn parse_eop_20_c04(data: &[u8]) -> PyResult<PyC04Table> {
    core::parse_eop_20_c04(data)
        .map(PyC04Table)
        .map_err(eop_error)
}

#[pyfunction]
fn parse_eop_14_c04(data: &[u8]) -> PyResult<PyC04Table> {
    core::parse_eop_14_c04(data)
        .map(PyC04Table)
        .map_err(eop_error)
}

#[pyfunction]
fn parse_leap_seconds_list(data: &[u8]) -> PyResult<PyLeapSecondFile> {
    core::parse_leap_seconds_list(data)
        .map(PyLeapSecondFile)
        .map_err(eop_error)
}

#[pyfunction]
fn parse_iers_leap_second_dat(data: &[u8]) -> PyResult<PyLeapSecondFile> {
    core::parse_iers_leap_second_dat(data)
        .map(PyLeapSecondFile)
        .map_err(eop_error)
}

#[pyfunction]
fn parse_tai_utc_dat(data: &[u8]) -> PyResult<PyLeapSecondFile> {
    core::parse_tai_utc_dat(data)
        .map(PyLeapSecondFile)
        .map_err(eop_error)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("EopFileError", m.py().get_type::<EopFileError>())?;
    m.add_class::<PyEopFlag>()?;
    m.add_class::<PyFinalsValueSource>()?;
    m.add_class::<PyCelestialPoleConvention>()?;
    m.add_class::<PyC04Series>()?;
    m.add_class::<PyLeapSecondFileFormat>()?;
    m.add_class::<PyMissingFieldPolicy>()?;
    m.add_class::<PyFinalsRow>()?;
    m.add_class::<PyC04Row>()?;
    m.add_class::<PyLeapSecondFileEntry>()?;
    m.add_class::<PyLeapSecondFile>()?;
    m.add_class::<PyUt1Entry>()?;
    m.add_class::<PyLeapSecondEntry>()?;
    m.add_class::<PyPolarMotionSample>()?;
    m.add_class::<PyPolarMotionProvider>()?;
    m.add_class::<PyTimeTables>()?;
    m.add_class::<PyResolvedTimeScales>()?;
    m.add_class::<PyLeapSecondExpirationStatus>()?;
    m.add_class::<PyFinalsConversionOptions>()?;
    m.add_class::<PyC04ConversionOptions>()?;
    m.add_class::<PyFinalsTable>()?;
    m.add_class::<PyC04Table>()?;
    m.add_function(wrap_pyfunction!(parse_finals2000a, m)?)?;
    m.add_function(wrap_pyfunction!(parse_finals_iau1980, m)?)?;
    m.add_function(wrap_pyfunction!(parse_eop_20_c04, m)?)?;
    m.add_function(wrap_pyfunction!(parse_eop_14_c04, m)?)?;
    m.add_function(wrap_pyfunction!(parse_leap_seconds_list, m)?)?;
    m.add_function(wrap_pyfunction!(parse_iers_leap_second_dat, m)?)?;
    m.add_function(wrap_pyfunction!(parse_tai_utc_dat, m)?)?;
    m.add_function(wrap_pyfunction!(time_scales_from_tt_split, m)?)?;
    m.add_function(wrap_pyfunction!(time_scales_from_tt_split_validated, m)?)?;
    Ok(())
}
