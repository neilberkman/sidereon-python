//! Frames + time binding: scale-tagged instants, batched coordinate transforms,
//! sidereal time, precession/nutation, and the GNSS week/TOW + leap-second
//! value types.
//!
//! Marshals numpy state arrays plus a unix-microsecond epoch grid into the core's
//! [`sidereon_core::astro::frames`] compute functions and the precise
//! [`sidereon_core::astro::time`] scales. No modeling lives here: every instant's
//! scales come from the [`UtcInstant::try_time_scales`] path and every
//! transform is the engine's own `*_compute`, so the numbers are bit-identical to
//! what `sidereon-core` produces. Each batched call crosses the FFI boundary once,
//! with the per-row loop inside Rust.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};

use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

use sidereon::frame::{
    geocentric_east as core_geocentric_east, geocentric_neu_basis as core_geocentric_neu_basis,
    geocentric_up as core_geocentric_up, geodetic_to_itrf as core_geodetic_to_itrf,
    itrf_to_geodetic as core_itrf_to_geodetic, FrameValueError as CoreFrameValueError,
    ItrfPositionM, ItrfVelocityMS,
};
use sidereon::passes::UtcInstant;
use sidereon_core::astro::frames::nutation::{
    build_skyfield_nutation_matrix, skyfield_iau2000a_radians, skyfield_mean_obliquity_radians,
};
use sidereon_core::astro::frames::precession::compute_skyfield_precession_matrix;
use sidereon_core::astro::frames::transforms::{
    gcrs_to_teme_compute, geodetic_to_itrs, greenwich_apparent_sidereal_time_radians,
    greenwich_mean_sidereal_time_radians, itrs_to_geodetic_compute, teme_to_gcrs_compute,
    teme_to_gcrs_matrix as core_teme_to_gcrs_matrix, FrameTransformError, TemeStateKm, Vec3,
};
use sidereon_core::astro::time::civil::{
    civil_from_split_julian_date, day_of_year as core_day_of_year,
    j2000_seconds as core_j2000_seconds, j2000_seconds_from_split,
    second_of_day as core_second_of_day, seconds_between_splits,
    split_julian_date as core_split_julian_date, split_julian_date_add_seconds,
};
use sidereon_core::astro::time::scales::{
    find_leap_seconds, leap_second_table, timescale_offset_at_s, timescale_offset_s, ut1_coverage,
    TimeOffsetError, TimeOffsetErrorCode,
};
use sidereon_core::astro::time::{
    instant_from_calendar, instant_to_rounded_unix_microseconds,
    split_julian_date_from_binary_j2000_seconds, GnssWeekTow, JulianDateSplit, LeapSecondHandling,
    TimeRounding, TimeScale, TimeScales, Ut1Provenance,
};
use sidereon_core::constants::SECONDS_PER_DAY;

use crate::array_read::ReadArray;
use crate::events::PyWgs84Geodetic;
use crate::frame_rotations::{
    epoch_scales, frame_refusal, gcrs_to_itrs_with_validity, itrs_to_gcrs_with_validity,
    EpochArgument,
};
use crate::gil::PyErrExt;
use crate::marshal::{mat3_to_array, rows3_from_array, rows3_to_array, EmptyPolicy, FinitePolicy};
use crate::{binding_error, np_array};

create_exception!(
    _sidereon,
    FrameValueError,
    PyValueError,
    "Raised when constructing or converting a frame-tagged position or velocity from invalid inputs."
);

fn frame_value_error(err: CoreFrameValueError) -> PyErr {
    match err {
        CoreFrameValueError::InvalidInput { field, reason } => binding_error(
            FrameValueError::new_err(err.to_string()),
            "invalid_input",
            |detail| {
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)
            },
        ),
    }
}

pub(crate) fn frame_transform_value_error(err: FrameTransformError) -> PyErr {
    let msg = err.to_string();
    match err {
        FrameTransformError::InvalidInput { field, reason } => {
            binding_error(FrameValueError::new_err(msg), "invalid_input", |detail| {
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)
            })
        }
        FrameTransformError::Ut1OutsideCoverage { reason } => binding_error(
            FrameValueError::new_err(msg),
            "ut1_outside_coverage",
            |detail| detail.set_item("reason", reason.to_string()),
        ),
    }
}

/// An ITRF / IGS-realization ECEF position in metres.
#[pyclass(module = "sidereon._sidereon", name = "ItrfPositionM", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyItrfPositionM {
    pub(crate) inner: ItrfPositionM,
}

#[pymethods]
impl PyItrfPositionM {
    #[new]
    #[pyo3(signature = (x_m, y_m, z_m))]
    fn new(x_m: f64, y_m: f64, z_m: f64) -> PyResult<Self> {
        ItrfPositionM::new(x_m, y_m, z_m)
            .map(|inner| Self { inner })
            .map_err(frame_value_error)
    }

    #[getter]
    fn x_m(&self) -> f64 {
        self.inner.x_m
    }

    #[getter]
    fn y_m(&self) -> f64 {
        self.inner.y_m
    }

    #[getter]
    fn z_m(&self) -> f64 {
        self.inner.z_m
    }

    /// Components as `[x_m, y_m, z_m]`.
    fn as_array(&self) -> [f64; 3] {
        self.inner.as_array()
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "ItrfPositionM(x_m={}, y_m={}, z_m={})",
            self.inner.x_m, self.inner.y_m, self.inner.z_m
        )
    }
}

/// An ITRF / IGS-realization ECEF velocity in metres per second.
#[pyclass(module = "sidereon._sidereon", name = "ItrfVelocityMS", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyItrfVelocityMS {
    pub(crate) inner: ItrfVelocityMS,
}

#[pymethods]
impl PyItrfVelocityMS {
    #[new]
    #[pyo3(signature = (vx_m_s, vy_m_s, vz_m_s))]
    fn new(vx_m_s: f64, vy_m_s: f64, vz_m_s: f64) -> PyResult<Self> {
        ItrfVelocityMS::new(vx_m_s, vy_m_s, vz_m_s)
            .map(|inner| Self { inner })
            .map_err(frame_value_error)
    }

    #[getter]
    fn vx_m_s(&self) -> f64 {
        self.inner.vx_m_s
    }

    #[getter]
    fn vy_m_s(&self) -> f64 {
        self.inner.vy_m_s
    }

    #[getter]
    fn vz_m_s(&self) -> f64 {
        self.inner.vz_m_s
    }

    /// Components as `[vx_m_s, vy_m_s, vz_m_s]`.
    fn as_array(&self) -> [f64; 3] {
        self.inner.as_array()
    }

    fn __str__(&self) -> String {
        format!(
            "ITRF[{:.6}, {:.6}, {:.6}] m/s",
            self.inner.vx_m_s, self.inner.vy_m_s, self.inner.vz_m_s
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "ItrfVelocityMS(vx_m_s={}, vy_m_s={}, vz_m_s={})",
            self.inner.vx_m_s, self.inner.vy_m_s, self.inner.vz_m_s
        )
    }
}

/// Convert a WGS84 geodetic position to an ITRF/ECEF position in metres.
#[pyfunction]
#[pyo3(signature = (geodetic))]
fn geodetic_to_itrf(geodetic: &PyWgs84Geodetic) -> PyResult<PyItrfPositionM> {
    let core_geodetic = geodetic.to_core_frame_value().map_err(frame_value_error)?;
    core_geodetic_to_itrf(core_geodetic)
        .map(|inner| PyItrfPositionM { inner })
        .map_err(frame_transform_value_error)
}

/// Convert an ITRF/ECEF position in metres to a WGS84 geodetic position.
#[pyfunction]
#[pyo3(signature = (position))]
fn itrf_to_geodetic(position: &PyItrfPositionM) -> PyResult<PyWgs84Geodetic> {
    core_itrf_to_geodetic(position.inner)
        .map(PyWgs84Geodetic::from_core)
        .map_err(frame_transform_value_error)
}

/// Geocentric local vertical unit vector at an ECEF position in metres.
#[pyfunction]
#[pyo3(signature = (position_ecef_m))]
fn geocentric_up(position_ecef_m: [f64; 3]) -> [f64; 3] {
    core_geocentric_up(position_ecef_m)
}

/// East unit vector of the geocentric local frame for a given local `up` vector.
#[pyfunction]
#[pyo3(signature = (up))]
fn geocentric_east(up: [f64; 3]) -> [f64; 3] {
    core_geocentric_east(up)
}

/// Geocentric local `(north, east, up)` unit basis at an ECEF position in metres.
#[pyfunction]
#[pyo3(signature = (position_ecef_m))]
fn geocentric_neu_basis(position_ecef_m: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    core_geocentric_neu_basis(position_ecef_m)
}

/// A named time scale, mirroring [`sidereon_core::astro::time::TimeScale`].
#[pyclass(module = "sidereon._sidereon", name = "TimeScale", eq, eq_int)]
#[derive(Clone, Copy, PartialEq)]
#[allow(clippy::upper_case_acronyms)]
pub enum PyTimeScale {
    /// Coordinated Universal Time.
    UTC,
    /// International Atomic Time.
    TAI,
    /// Terrestrial Time.
    TT,
    /// Barycentric Dynamical Time.
    TDB,
    /// GPS time.
    GPST,
    /// Galileo System Time.
    GST,
    /// BeiDou Time.
    BDT,
    /// GLONASS system time (UTC(SU)-based; offset is leap-second dependent).
    GLONASST,
    /// Geocentric Coordinate Time.
    TCG,
    /// Barycentric Coordinate Time.
    TCB,
    /// QZSS system time (steered synchronous with GPST).
    QZSST,
}

impl From<TimeScale> for PyTimeScale {
    fn from(scale: TimeScale) -> Self {
        match scale {
            TimeScale::Utc => PyTimeScale::UTC,
            TimeScale::Tai => PyTimeScale::TAI,
            TimeScale::Tt => PyTimeScale::TT,
            TimeScale::Tdb => PyTimeScale::TDB,
            TimeScale::Gpst => PyTimeScale::GPST,
            TimeScale::Gst => PyTimeScale::GST,
            TimeScale::Bdt => PyTimeScale::BDT,
            TimeScale::Glonasst => PyTimeScale::GLONASST,
            TimeScale::Qzsst => PyTimeScale::QZSST,
            TimeScale::Tcg => PyTimeScale::TCG,
            TimeScale::Tcb => PyTimeScale::TCB,
        }
    }
}

impl From<PyTimeScale> for TimeScale {
    fn from(scale: PyTimeScale) -> Self {
        match scale {
            PyTimeScale::UTC => TimeScale::Utc,
            PyTimeScale::TAI => TimeScale::Tai,
            PyTimeScale::TT => TimeScale::Tt,
            PyTimeScale::TDB => TimeScale::Tdb,
            PyTimeScale::GPST => TimeScale::Gpst,
            PyTimeScale::GST => TimeScale::Gst,
            PyTimeScale::BDT => TimeScale::Bdt,
            PyTimeScale::GLONASST => TimeScale::Glonasst,
            PyTimeScale::QZSST => TimeScale::Qzsst,
            PyTimeScale::TCG => TimeScale::Tcg,
            PyTimeScale::TCB => TimeScale::Tcb,
        }
    }
}

#[pymethods]
impl PyTimeScale {
    /// Short uppercase identifier (`"UTC"`, `"TAI"`, ...).
    #[getter]
    fn abbrev(&self) -> &'static str {
        TimeScale::from(*self).abbrev()
    }

    fn __repr__(&self) -> String {
        format!("TimeScale.{}", TimeScale::from(*self).abbrev())
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// A two-part Julian date (whole-day boundary plus residual fraction), mirroring
/// [`sidereon_core::astro::time::JulianDateSplit`]. Carrying the integer day
/// separately preserves sub-microsecond precision across the Julian-date range.
#[pyclass(module = "sidereon._sidereon", name = "JulianDate")]
#[derive(Clone, Copy)]
pub struct PyJulianDate {
    pub(crate) whole: f64,
    pub(crate) fraction: f64,
}

impl From<JulianDateSplit> for PyJulianDate {
    fn from(split: JulianDateSplit) -> Self {
        Self {
            whole: split.jd_whole,
            fraction: split.fraction,
        }
    }
}

#[pymethods]
impl PyJulianDate {
    #[new]
    fn new(whole: f64, fraction: f64) -> PyResult<Self> {
        sidereon_core::astro::time::JulianDateSplit::new(whole, fraction)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { whole, fraction })
    }

    /// Integer day boundary (typically `*.0` or `*.5`).
    #[getter]
    fn whole(&self) -> f64 {
        self.whole
    }

    /// Residual day fraction relative to `whole`.
    #[getter]
    fn fraction(&self) -> f64 {
        self.fraction
    }

    /// The recombined single-`float` Julian date (`whole + fraction`).
    #[getter]
    fn jd(&self) -> PyResult<f64> {
        sidereon_core::astro::time::JulianDateSplit::new(self.whole, self.fraction)
            .map(|split| split.to_jd())
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// The Julian date of seconds since J2000, with the time scale of the seconds.
    #[staticmethod]
    fn from_j2000_seconds(seconds: f64) -> PyResult<Self> {
        split_julian_date_from_binary_j2000_seconds(seconds)
            .map(Self::from)
            .map_err(crate::time_convert::py_error)
    }

    /// Seconds since J2000.
    fn j2000_seconds(&self) -> f64 {
        j2000_seconds_from_split(self.whole, self.fraction)
    }

    /// The date `seconds` later, with a fraction in `[0, 1)`.
    fn add_seconds(&self, seconds: f64) -> PyResult<Self> {
        let (whole, fraction) = split_julian_date_add_seconds(self.whole, self.fraction, seconds);
        Self::new(whole, fraction)
    }

    /// Seconds from `earlier` to this date, both in one time scale.
    fn seconds_since(&self, earlier: &PyJulianDate) -> f64 {
        seconds_between_splits(self.whole, self.fraction, earlier.whole, earlier.fraction)
    }

    /// `(year, month, day, hour, minute, second)` in the time scale of the date.
    #[allow(clippy::wrong_self_convention)]
    fn to_civil(&self) -> (i64, i64, i64, i64, i64, f64) {
        civil_from_split_julian_date(self.whole, self.fraction)
    }

    fn __repr__(&self) -> String {
        format!(
            "JulianDate(whole={}, fraction={})",
            self.whole, self.fraction
        )
    }

    fn __eq__(&self, other: &PyJulianDate) -> bool {
        self.whole == other.whole && self.fraction == other.fraction
    }
}

/// A point in time, tagged UTC, with the precise time scales resolved.
///
/// Construct from a unix-microsecond UTC stamp (matching the epoch convention
/// used elsewhere in the binding) or from UTC calendar fields. The resolved
/// TT/UT1/TDB Julian dates, sidereal time, and precession/nutation are exposed as
/// read-only properties and methods, all from the engine's parity-critical
/// pipeline.
#[pyclass(module = "sidereon._sidereon", name = "Instant")]
#[derive(Clone, Copy)]
pub struct PyInstant {
    unix_micros: i64,
}

impl PyInstant {
    pub(crate) fn from_utc_instant(instant: UtcInstant) -> Self {
        Self {
            unix_micros: instant.unix_microseconds(),
        }
    }

    pub(crate) fn to_utc_instant(self) -> UtcInstant {
        UtcInstant::from_unix_microseconds(self.unix_micros)
    }

    pub(crate) fn try_time_scales(&self) -> Option<TimeScales> {
        UtcInstant::from_unix_microseconds(self.unix_micros).try_time_scales()
    }

    pub(crate) fn time_scales(&self) -> PyResult<TimeScales> {
        self.try_time_scales().ok_or_else(|| {
            PyValueError::new_err("invalid frame transform datetime: invalid UTC instant")
        })
    }
}

#[pymethods]
impl PyInstant {
    /// Build an instant from a unix-microsecond UTC stamp.
    #[staticmethod]
    fn from_unix_micros(unix_micros: i64) -> Self {
        Self { unix_micros }
    }

    /// Build an instant from UTC calendar fields. `second` may be fractional and
    /// is held to microsecond resolution. Raises `ValueError` on an out-of-range
    /// calendar field.
    #[staticmethod]
    #[pyo3(signature = (year, month, day, hour=0, minute=0, second=0.0))]
    fn from_utc(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
    ) -> PyResult<Self> {
        if !second.is_finite() || second < 0.0 {
            return Err(PyValueError::new_err(
                "second must be finite and non-negative",
            ));
        }
        let field = |value: i32| {
            u8::try_from(value)
                .map_err(|_| PyValueError::new_err("UTC calendar field out of range"))
        };
        let unix_micros = instant_from_calendar(
            TimeScale::Utc,
            year,
            field(month)?,
            field(day)?,
            field(hour)?,
            field(minute)?,
            second,
        )
        .and_then(|instant| {
            instant_to_rounded_unix_microseconds(
                instant,
                TimeRounding::Nearest,
                LeapSecondHandling::Refuse,
            )
        })
        .map_err(|error| {
            crate::time_convert::py_error_with_message(
                error,
                "UTC calendar field out of range".to_owned(),
            )
        })?;
        Ok(Self { unix_micros })
    }

    /// Resolve the UTC instant using caller-supplied time tables.
    #[pyo3(signature = (tables, *, validity=crate::PyValidityMode::default()))]
    fn time_scales_with_tables(
        &self,
        tables: &crate::eop::PyTimeTables,
        validity: crate::PyValidityMode,
    ) -> PyResult<crate::eop::PyResolvedTimeScales> {
        tables.resolve_utc_unix_microseconds(self.unix_micros, validity)
    }

    /// The unix-microsecond UTC stamp backing this instant.
    #[getter]
    fn unix_micros(&self) -> i64 {
        self.unix_micros
    }

    /// The shared integer Julian-day boundary (TAI-aligned).
    #[getter]
    fn jd_whole(&self) -> PyResult<f64> {
        Ok(self.time_scales()?.jd_whole)
    }

    /// Full Terrestrial Time (TT) Julian date.
    #[getter]
    fn tt_jd(&self) -> PyResult<f64> {
        Ok(self.time_scales()?.jd_tt)
    }

    /// Full UT1 Julian date.
    #[getter]
    fn ut1_jd(&self) -> PyResult<f64> {
        Ok(self.time_scales()?.jd_ut1)
    }

    /// Full Barycentric Dynamical Time (TDB) Julian date.
    #[getter]
    fn tdb_jd(&self) -> PyResult<f64> {
        Ok(self.time_scales()?.jd_tdb)
    }

    /// TT day fraction relative to [`jd_whole`](Self::jd_whole).
    #[getter]
    fn tt_fraction(&self) -> PyResult<f64> {
        Ok(self.time_scales()?.tt_fraction)
    }

    /// UT1 day fraction relative to [`jd_whole`](Self::jd_whole).
    #[getter]
    fn ut1_fraction(&self) -> PyResult<f64> {
        Ok(self.time_scales()?.ut1_fraction)
    }

    /// TDB day fraction relative to [`jd_whole`](Self::jd_whole).
    #[getter]
    fn tdb_fraction(&self) -> PyResult<f64> {
        Ok(self.time_scales()?.tdb_fraction)
    }

    /// The two-part TT Julian date, with the day fraction carried into `[0, 1)`.
    #[getter]
    fn tt_jd_split(&self) -> PyResult<PyJulianDate> {
        self.time_scales()?
            .tt_julian_date_split()
            .map(PyJulianDate::from)
            .map_err(crate::time_convert::py_error)
    }

    /// The two-part UT1 Julian date, with the day fraction carried into `[0, 1)`.
    #[getter]
    fn ut1_jd_split(&self) -> PyResult<PyJulianDate> {
        self.time_scales()?
            .ut1_julian_date_split()
            .map(PyJulianDate::from)
            .map_err(crate::time_convert::py_error)
    }

    /// The two-part TDB Julian date, with the day fraction carried into `[0, 1)`.
    #[getter]
    fn tdb_jd_split(&self) -> PyResult<PyJulianDate> {
        self.time_scales()?
            .tdb_julian_date_split()
            .map(PyJulianDate::from)
            .map_err(crate::time_convert::py_error)
    }

    /// Delta-T (TT minus UT1) in seconds at this instant.
    #[getter]
    fn delta_t_seconds(&self) -> PyResult<f64> {
        let ts = self.time_scales()?;
        Ok((ts.tt_fraction - ts.ut1_fraction) * SECONDS_PER_DAY)
    }

    /// IAU mean obliquity of the ecliptic, radians.
    #[getter]
    fn mean_obliquity_radians(&self) -> PyResult<f64> {
        skyfield_mean_obliquity_radians(self.time_scales()?.jd_tdb)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    /// Greenwich Mean Sidereal Time, radians in `[0, 2pi)`.
    fn gmst_radians(&self) -> PyResult<f64> {
        greenwich_mean_sidereal_time_radians(&self.time_scales()?)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    /// Greenwich Apparent Sidereal Time, radians in `[0, 2pi)`.
    fn gast_radians(&self) -> PyResult<f64> {
        greenwich_apparent_sidereal_time_radians(&self.time_scales()?)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    /// IAU 2000A nutation in longitude and obliquity `(dpsi, deps)`, radians.
    fn nutation_angles(&self) -> PyResult<(f64, f64)> {
        skyfield_iau2000a_radians(self.time_scales()?.jd_tt)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    /// IAU 2006 precession rotation matrix, as a numpy `(3, 3)` array.
    fn precession_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let matrix = compute_skyfield_precession_matrix(self.time_scales()?.jd_tdb)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok(mat3_to_array(py, &matrix))
    }

    /// IAU 2000A nutation rotation matrix, as a numpy `(3, 3)` array.
    fn nutation_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let ts = self.time_scales()?;
        let (dpsi, deps) = skyfield_iau2000a_radians(ts.jd_tt)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let mean_ob = skyfield_mean_obliquity_radians(ts.jd_tdb)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let matrix = build_skyfield_nutation_matrix(mean_ob, mean_ob + deps, dpsi)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok(mat3_to_array(py, &matrix))
    }

    /// 3x3 TEME-to-GCRS rotation matrix at this instant as a numpy `(3, 3)` array.
    fn teme_to_gcrs_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let ts = self.time_scales()?;
        let matrix = core_teme_to_gcrs_matrix(&ts).map_err(frame_transform_value_error)?;
        Ok(mat3_to_array(py, &matrix))
    }

    fn __repr__(&self) -> String {
        match self.try_time_scales() {
            Some(ts) => format!(
                "Instant(unix_micros={}, tt_jd={})",
                self.unix_micros, ts.jd_tt
            ),
            None => format!("Instant(unix_micros={})", self.unix_micros),
        }
    }

    fn __eq__(&self, other: &PyInstant) -> bool {
        self.unix_micros == other.unix_micros
    }
}

/// A GNSS week number plus time-of-week, tagged by constellation, mirroring
/// [`sidereon_core::astro::time::GnssWeekTow`].
#[pyclass(module = "sidereon._sidereon", name = "GnssWeekTow")]
#[derive(Clone, Copy)]
pub struct PyGnssWeekTow {
    pub(crate) inner: GnssWeekTow,
}

#[pymethods]
impl PyGnssWeekTow {
    #[new]
    fn new(system: PyTimeScale, week: u32, tow_s: f64) -> PyResult<Self> {
        Ok(Self {
            inner: GnssWeekTow::new(system.into(), week, tow_s)
                .map_err(|err| crate::time_model_error::py_error(err, err.to_string()))?,
        })
    }

    /// The constellation/system whose week/TOW convention this uses.
    #[getter]
    fn system(&self) -> PyTimeScale {
        self.inner.system.into()
    }

    /// Week number (constellation-native, may have rolled over).
    #[getter]
    fn week(&self) -> u32 {
        self.inner.week
    }

    /// Time of week in seconds, nominally `[0, 604800)`.
    #[getter]
    fn tow_s(&self) -> f64 {
        self.inner.tow_s
    }

    /// Normalize so `tow_s` lands in `[0, 604800)`, carrying whole weeks into
    /// `week`. Negative `tow_s` borrows from the week count.
    fn normalized(&self) -> PyResult<PyGnssWeekTow> {
        Ok(PyGnssWeekTow {
            inner: self
                .inner
                .normalized()
                .map_err(|err| crate::time_model_error::py_error(err, err.to_string()))?,
        })
    }

    /// Apply a 1024-week rollover count to recover the continuous week number.
    fn unrolled_week(&self, rollovers: u32) -> PyResult<u32> {
        self.inner
            .unrolled_week(rollovers)
            .map_err(|err| crate::time_model_error::py_error(err, err.to_string()))
    }

    fn __repr__(&self) -> String {
        format!(
            "GnssWeekTow(system=TimeScale.{}, week={}, tow_s={})",
            self.inner.system.abbrev(),
            self.inner.week,
            self.inner.tow_s
        )
    }

    fn __eq__(&self, other: &PyGnssWeekTow) -> bool {
        self.inner.system == other.inner.system
            && self.inner.week == other.inner.week
            && self.inner.tow_s == other.inner.tow_s
    }
}

/// Provenance and coverage of the embedded IERS leap-second (TAI-UTC) table.
#[pyclass(module = "sidereon._sidereon", name = "LeapSecondTable")]
pub struct PyLeapSecondTable {
    source: &'static str,
    first_mjd: i32,
    last_mjd: i32,
    entries: usize,
}

impl From<sidereon_core::astro::time::eop::LeapSecondTable> for PyLeapSecondTable {
    fn from(table: sidereon_core::astro::time::eop::LeapSecondTable) -> Self {
        Self {
            source: table.source,
            first_mjd: table.first_mjd,
            last_mjd: table.last_mjd,
            entries: table.entries,
        }
    }
}

#[pymethods]
impl PyLeapSecondTable {
    /// Human-readable provenance string for the table.
    #[getter]
    fn source(&self) -> &'static str {
        self.source
    }

    /// Modified Julian date of the first table entry.
    #[getter]
    fn first_mjd(&self) -> i32 {
        self.first_mjd
    }

    /// Modified Julian date of the last table entry.
    #[getter]
    fn last_mjd(&self) -> i32 {
        self.last_mjd
    }

    /// Number of entries in the table.
    #[getter]
    fn entries(&self) -> usize {
        self.entries
    }

    fn __repr__(&self) -> String {
        format!(
            "LeapSecondTable(entries={}, first_mjd={}, last_mjd={})",
            self.entries, self.first_mjd, self.last_mjd
        )
    }
}

/// Provenance and coverage of the embedded UT1-UTC / delta-T (EOP) table.
#[pyclass(module = "sidereon._sidereon", name = "Ut1Coverage")]
pub struct PyUt1Coverage {
    pub(crate) inner: Ut1Provenance,
}

#[pymethods]
impl PyUt1Coverage {
    /// Human-readable provenance string for the table.
    #[getter]
    fn source(&self) -> &'static str {
        self.inner.source
    }

    /// Modified Julian date of the first table entry.
    #[getter]
    fn first_mjd(&self) -> i32 {
        self.inner.first_mjd
    }

    /// Modified Julian date of the last table entry.
    #[getter]
    fn last_mjd(&self) -> i32 {
        self.inner.last_mjd
    }

    /// TT Julian date of the first table entry (coverage lower bound).
    #[getter]
    fn first_jd_tt(&self) -> f64 {
        self.inner.first_jd_tt
    }

    /// TT Julian date of the last table entry (coverage upper bound).
    #[getter]
    fn last_jd_tt(&self) -> f64 {
        self.inner.last_jd_tt
    }

    /// Number of entries in the table.
    #[getter]
    fn entries(&self) -> usize {
        self.inner.entries
    }

    fn __repr__(&self) -> String {
        format!(
            "Ut1Coverage(entries={}, first_mjd={}, last_mjd={})",
            self.inner.entries, self.inner.first_mjd, self.inner.last_mjd
        )
    }

    /// Whether a TT Julian date lies in the table. `False` for one that is not finite.
    fn covers_jd_tt(&self, jd_tt: f64) -> bool {
        self.inner.covers_jd_tt(jd_tt)
    }
}

/// TAI-UTC (cumulative leap seconds) in effect on a UTC calendar date.
///
/// Composes the engine's `split_julian_date` and `find_leap_seconds`; the lookup
/// uses the date only (leap seconds change at a day boundary). Returns the value
/// from the embedded IERS table, clamped at the table edges exactly as the
/// engine's own time-scale path does.
#[pyfunction]
fn leap_seconds(year: i32, month: i32, day: i32) -> f64 {
    // jd at UTC midnight of the given date: matches TimeScales::from_utc's jd1.
    let (jd_utc_midnight, _) = core_split_julian_date(year, month, day, 0, 0, 0.0);
    find_leap_seconds(jd_utc_midnight)
}

#[pyfunction]
fn split_julian_date(
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    second: f64,
) -> PyResult<PyJulianDate> {
    let (whole, fraction) = core_split_julian_date(year, month, day, hour, minute, second);
    if fraction.is_finite() && fraction.abs() > 1.0 {
        return crate::time_convert::normalized_julian_date(whole, fraction);
    }
    Ok(PyJulianDate { whole, fraction })
}

#[pyfunction]
fn j2000_seconds(year: i32, month: i32, day: i32, hour: i32, minute: i32, second: f64) -> f64 {
    core_j2000_seconds(year, month, day, hour, minute, second)
}

#[pyfunction]
fn second_of_day(hour: i32, minute: i32, second: f64) -> f64 {
    core_second_of_day(hour, minute, second)
}

#[pyfunction]
fn day_of_year(year: i32, month: i32, day: i32, hour: i32, minute: i32, second: f64) -> f64 {
    core_day_of_year(year, month, day, hour, minute, second)
}

/// Provenance and coverage of the embedded leap-second (TAI-UTC) table.
#[pyfunction]
fn leap_second_table_info() -> PyLeapSecondTable {
    leap_second_table().into()
}

/// Provenance and coverage of the embedded UT1-UTC / delta-T (EOP) table.
#[pyfunction]
fn ut1_coverage_info() -> PyUt1Coverage {
    PyUt1Coverage {
        inner: ut1_coverage(),
    }
}

/// Stable machine-readable discriminant for a time-scale offset failure,
/// mirroring [`sidereon_core::astro::time::scales::TimeOffsetErrorCode`].
///
/// Surfaced as the `.code` attribute on the `ValueError` raised by
/// [`timescale_offset`] / [`timescale_offset_at`], so a caller can branch on the
/// failure kind without parsing the message text.
#[pyclass(
    module = "sidereon._sidereon",
    name = "TimeOffsetErrorCode",
    eq,
    eq_int
)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types, clippy::upper_case_acronyms)]
pub enum PyTimeOffsetErrorCode {
    /// The scale is UTC-based; its offset is epoch-dependent (use
    /// `timescale_offset_at`).
    EPOCH_REQUIRED = 1,
    /// The scale (TDB) has no fixed/constant offset.
    UNSUPPORTED = 2,
    /// A leap-aware query received a non-finite UTC Julian date.
    NON_FINITE_EPOCH = 3,
}

impl From<TimeOffsetErrorCode> for PyTimeOffsetErrorCode {
    fn from(code: TimeOffsetErrorCode) -> Self {
        match code {
            TimeOffsetErrorCode::EpochRequired => Self::EPOCH_REQUIRED,
            TimeOffsetErrorCode::Unsupported => Self::UNSUPPORTED,
            TimeOffsetErrorCode::NonFiniteEpoch => Self::NON_FINITE_EPOCH,
        }
    }
}

#[pymethods]
impl PyTimeOffsetErrorCode {
    /// Stable lowercase selector.
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::EPOCH_REQUIRED => "epoch_required",
            Self::UNSUPPORTED => "unsupported",
            Self::NON_FINITE_EPOCH => "non_finite_epoch",
        }
    }

    fn __repr__(&self) -> &'static str {
        match self {
            Self::EPOCH_REQUIRED => "TimeOffsetErrorCode.EPOCH_REQUIRED",
            Self::UNSUPPORTED => "TimeOffsetErrorCode.UNSUPPORTED",
            Self::NON_FINITE_EPOCH => "TimeOffsetErrorCode.NON_FINITE_EPOCH",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// Map a core [`TimeOffsetError`] onto a `ValueError` that also carries the
/// machine-readable [`PyTimeOffsetErrorCode`] as its `.code` attribute.
fn time_offset_err(py: Python<'_>, err: TimeOffsetError) -> PyErr {
    let message = err.to_string();
    let (kind, scale) = match err {
        TimeOffsetError::EpochRequired(scale) => ("epoch_required", scale),
        TimeOffsetError::Unsupported(scale) => ("unsupported", scale),
        TimeOffsetError::NonFiniteEpoch(scale) => ("non_finite_epoch", scale),
    };
    let exc = PyValueError::new_err(message.clone());
    let code = PyTimeOffsetErrorCode::from(err.code());
    let detail = PyDict::new(py);
    let result = (|| -> PyResult<()> {
        detail.set_item("family", "TimeOffsetError")?;
        detail.set_item("kind", kind)?;
        detail.set_item("message", message)?;
        detail.set_item("scale", scale)?;
        exc.exception(py).setattr("code", code)?;
        exc.exception(py).setattr("detail", detail)?;
        Ok(())
    })();
    match result {
        Ok(()) => exc,
        Err(error) => error,
    }
}

/// Fixed inter-system time-scale offset `to - from` in seconds.
///
/// Returns the value that, added to a `from`-scale reading, yields the
/// `to`-scale reading of the same instant. Defined for the atomic scales
/// (TAI/TT/GPST/GST/QZSST/BDT) whose mutual offsets are constants. Raises
/// `ValueError` for the UTC-based scales (UTC/GLONASST) whose offset is
/// leap-second dependent, use [`timescale_offset_at`] with an epoch, and for
/// TDB (epoch-dependent periodic term). The raised `ValueError` carries a
/// `.code` attribute (a `TimeOffsetErrorCode`).
#[pyfunction]
fn timescale_offset(py: Python<'_>, from_: PyTimeScale, to: PyTimeScale) -> PyResult<f64> {
    timescale_offset_s(from_.into(), to.into()).map_err(|e| time_offset_err(py, e))
}

/// Leap-aware inter-system time-scale offset `to - from` in seconds at a UTC
/// instant.
///
/// `utc_jd` is the UTC Julian date of the instant, used to resolve the
/// leap-second count when `from` or `to` is UTC-based (UTC/GLONASST); it is
/// ignored for purely atomic pairs. The result, added to a `from`-scale
/// reading, yields the `to`-scale reading of the same instant. Raises
/// `ValueError` for TDB or a non-finite `utc_jd` with a UTC-based scale.
#[pyfunction]
fn timescale_offset_at(
    py: Python<'_>,
    from_: PyTimeScale,
    to: PyTimeScale,
    utc_jd: f64,
) -> PyResult<f64> {
    timescale_offset_at_s(from_.into(), to.into(), utc_jd).map_err(|e| time_offset_err(py, e))
}

/// Require that a position array's row count matches the epoch count.
/// Compare the rows of `(n, 3)` arrays with the epochs before any of them is read. An
/// array that is empty or has another shape is refused by the read.
pub(crate) fn check_lengths(
    arrays: &[&PyReadonlyArray2<'_, f64>],
    epochs_unix_us: &PyReadonlyArray1<'_, i64>,
) -> PyResult<()> {
    let epochs = epochs_unix_us.len();
    if epochs == 0 || arrays.iter().any(|array| array.shape()[1] != 3) {
        return Ok(());
    }
    for rows in arrays.iter().map(|array| array.shape()[0]) {
        if rows != epochs {
            return Err(PyValueError::new_err(format!(
                "positions ({rows}) and epochs ({epochs}) must have the same length"
            )));
        }
    }
    Ok(())
}

/// A batch of transformed states: `position_km` and `velocity_km_s` as numpy
/// `float64` arrays of shape `(n, 3)`. Returned by [`teme_to_gcrs`].
#[pyclass(module = "sidereon._sidereon", name = "FrameStates")]
pub struct PyFrameStates {
    positions: Vec<[f64; 3]>,
    velocities: Vec<[f64; 3]>,
}

#[pymethods]
impl PyFrameStates {
    /// Transformed positions as a numpy `(n, 3)` array, kilometres.
    #[getter]
    fn position_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.positions)
    }

    /// Transformed velocities as a numpy `(n, 3)` array, km/s.
    #[getter]
    fn velocity_km_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.velocities)
    }

    /// Number of states in the batch.
    #[getter]
    fn epoch_count(&self) -> usize {
        self.positions.len()
    }

    fn __len__(&self) -> usize {
        self.positions.len()
    }

    fn __repr__(&self) -> String {
        format!("FrameStates(epoch_count={})", self.positions.len())
    }
}

/// Transform a batch of TEME states to GCRS, each at its own epoch.
///
/// `position_km` and `velocity_km_s` are numpy `(n, 3)` arrays; `epochs_unix_us`
/// is a 1-D `int64` array of unix-microsecond UTC stamps. Returns a
/// [`FrameStates`] whose `position_km` / `velocity_km_s` are numpy `(n, 3)` arrays
/// in GCRS. The default applies the matrices of the other frame transforms to
/// kilometres. `skyfield_compat=True` repeats the arithmetic of Skyfield, which
/// scales by the astronomical unit. `tables` replaces the built-in leap seconds
/// and UT1.
#[pyfunction]
#[pyo3(signature = (position_km, velocity_km_s, epochs_unix_us, *, skyfield_compat=false, tables=None))]
fn teme_to_gcrs(
    position_km: PyReadonlyArray2<'_, f64>,
    velocity_km_s: PyReadonlyArray2<'_, f64>,
    epochs_unix_us: PyReadonlyArray1<'_, i64>,
    skyfield_compat: bool,
    tables: Option<&crate::eop::PyTimeTables>,
) -> PyResult<PyFrameStates> {
    check_lengths(&[&position_km, &velocity_km_s], &epochs_unix_us)?;
    teme_states(
        &position_km,
        &velocity_km_s,
        &epoch_scales(&epochs_unix_us, tables)?,
        |state, scales| teme_to_gcrs_compute(state, scales, skyfield_compat),
    )
}

/// Transform a batch of GCRS states to TEME, each at its own epoch: the inverse of
/// `teme_to_gcrs`, with the same arguments.
#[pyfunction]
#[pyo3(signature = (position_km, velocity_km_s, epochs_unix_us, *, skyfield_compat=false, tables=None))]
fn gcrs_to_teme(
    position_km: PyReadonlyArray2<'_, f64>,
    velocity_km_s: PyReadonlyArray2<'_, f64>,
    epochs_unix_us: PyReadonlyArray1<'_, i64>,
    skyfield_compat: bool,
    tables: Option<&crate::eop::PyTimeTables>,
) -> PyResult<PyFrameStates> {
    check_lengths(&[&position_km, &velocity_km_s], &epochs_unix_us)?;
    teme_states(
        &position_km,
        &velocity_km_s,
        &epoch_scales(&epochs_unix_us, tables)?,
        |state, scales| gcrs_to_teme_compute(state, scales, skyfield_compat),
    )
}

fn teme_states(
    position_km: &PyReadonlyArray2<'_, f64>,
    velocity_km_s: &PyReadonlyArray2<'_, f64>,
    scales: &[TimeScales],
    convert: impl Fn(&TemeStateKm, &TimeScales) -> Result<(Vec3, Vec3), FrameTransformError>,
) -> PyResult<PyFrameStates> {
    let positions = rows3_from_array(
        "position_km",
        position_km,
        EmptyPolicy::Allow,
        FinitePolicy::AllowNonFinite,
    )?;
    let velocities = rows3_from_array(
        "velocity_km_s",
        velocity_km_s,
        EmptyPolicy::Allow,
        FinitePolicy::AllowNonFinite,
    )?;

    let mut out_pos = Vec::with_capacity(scales.len());
    let mut out_vel = Vec::with_capacity(scales.len());
    for ((pos, vel), scales) in positions.iter().zip(&velocities).zip(scales) {
        let state = TemeStateKm {
            position_km: *pos,
            velocity_km_s: *vel,
        };
        let (p, v) = convert(&state, scales).map_err(frame_refusal)?;
        out_pos.push([p.0, p.1, p.2]);
        out_vel.push([v.0, v.1, v.2]);
    }
    Ok(PyFrameStates {
        positions: out_pos,
        velocities: out_vel,
    })
}

/// Transform a batch of GCRS positions to ITRS (Earth-fixed / ECEF), each at its
/// own epoch.
///
/// `position_km` is a numpy `(n, 3)` array; `epochs_unix_us` is a 1-D `int64`
/// array of unix-microsecond UTC stamps. Returns a numpy `(n, 3)` ITRS array.
/// `skyfield_compat=True` repeats the arithmetic of Skyfield, which scales by
/// the astronomical unit; the default works in kilometres. `polar_motion` is one
/// `PolarMotion` for all epochs or a list with one for each, and zero when it is
/// left out. `tables` replaces the built-in leap seconds and UT1. An epoch outside
/// the UT1 table raises `Ut1OutsideCoverageError`; `gcrs_to_itrs_with_validity`
/// takes another rule.
#[pyfunction]
#[pyo3(signature = (position_km, epochs_unix_us, *, skyfield_compat=false, polar_motion=None, tables=None))]
fn gcrs_to_itrs<'py>(
    py: Python<'py>,
    position_km: PyReadonlyArray2<'_, f64>,
    epochs_unix_us: PyReadonlyArray1<'_, i64>,
    skyfield_compat: bool,
    polar_motion: Option<&Bound<'_, PyAny>>,
    tables: Option<&crate::eop::PyTimeTables>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    gcrs_to_itrs_with_validity(
        py,
        position_km,
        epochs_unix_us,
        skyfield_compat,
        polar_motion,
        tables,
        crate::PyValidityMode::STRICT,
    )
    .map(|(positions, _)| positions)
}

/// Transform a batch of ITRS (ECEF) positions to GCRS, each at its own epoch.
///
/// `position_km` is a numpy `(n, 3)` array; `epochs_unix_us` is a 1-D `int64`
/// array of unix-microsecond UTC stamps. Returns a numpy `(n, 3)` GCRS array.
/// `polar_motion`, `tables` and epochs outside the UT1 table are as in
/// `gcrs_to_itrs`; `itrs_to_gcrs_with_validity` takes another rule.
#[pyfunction]
#[pyo3(signature = (position_km, epochs_unix_us, *, polar_motion=None, tables=None))]
fn itrs_to_gcrs<'py>(
    py: Python<'py>,
    position_km: PyReadonlyArray2<'_, f64>,
    epochs_unix_us: PyReadonlyArray1<'_, i64>,
    polar_motion: Option<&Bound<'_, PyAny>>,
    tables: Option<&crate::eop::PyTimeTables>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    itrs_to_gcrs_with_validity(
        py,
        position_km,
        epochs_unix_us,
        polar_motion,
        tables,
        crate::PyValidityMode::STRICT,
    )
    .map(|(positions, _)| positions)
}

/// Convert a batch of geodetic coordinates to ITRS (ECEF).
///
/// `geodetic` is a numpy `(n, 3)` array whose columns are
/// `[latitude_deg, longitude_deg, altitude_km]` (WGS84). Returns a numpy `(n, 3)`
/// ITRS array in kilometres. Time-independent.
#[pyfunction]
fn geodetic_to_ecef<'py>(
    py: Python<'py>,
    geodetic: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows = rows3_from_array(
        "geodetic",
        &geodetic,
        EmptyPolicy::Allow,
        FinitePolicy::AllowNonFinite,
    )?;
    let out: Vec<[f64; 3]> = rows
        .iter()
        .map(|g| {
            geodetic_to_itrs(g[0], g[1], g[2])
                .map(|(x, y, z)| [x, y, z])
                .map_err(|err| PyValueError::new_err(err.to_string()))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(rows3_to_array(py, &out))
}

/// Convert a batch of ITRS (ECEF) positions to geodetic coordinates.
///
/// `position_km` is a numpy `(n, 3)` array in kilometres. Returns a numpy
/// `(n, 3)` array whose columns are `[latitude_deg, longitude_deg, altitude_km]`
/// (WGS84). Time-independent.
#[pyfunction]
fn ecef_to_geodetic<'py>(
    py: Python<'py>,
    position_km: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows = rows3_from_array(
        "position_km",
        &position_km,
        EmptyPolicy::Allow,
        FinitePolicy::AllowNonFinite,
    )?;
    let out: Vec<[f64; 3]> = rows
        .iter()
        .map(|p| {
            itrs_to_geodetic_compute(p[0], p[1], p[2])
                .map(|(lat, lon, alt)| [lat, lon, alt])
                .map_err(|err| PyValueError::new_err(err.to_string()))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(rows3_to_array(py, &out))
}

/// 3x3 TEME-to-GCRS rotation matrix for an [`Instant`] or [`ResolvedTimeScales`].
///
/// Returns a numpy `(3, 3)` `float64` orthogonal rotation matrix `R` such that
/// `r_gcrs = R @ r_teme` and `P_gcrs = R @ P_teme @ R.T`.
#[pyfunction]
fn teme_to_gcrs_matrix(py: Python<'_>, epoch: EpochArgument) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let matrix = core_teme_to_gcrs_matrix(&epoch.0).map_err(frame_transform_value_error)?;
    Ok(mat3_to_array(py, &matrix))
}

/// Leap seconds for a batch of UTC dates, as a numpy `(n,)` array. Convenience
/// over [`leap_seconds`] for many dates; columns of `dates` are
/// `[year, month, day]`.
/// A number that does not fit in 32 bits raises `OverflowError`, as in
/// [`leap_seconds`].
#[pyfunction]
fn leap_seconds_batch<'py>(
    py: Python<'py>,
    dates: PyReadonlyArray2<'_, i64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if dates.shape()[1] != 3 {
        return Err(PyValueError::new_err(
            "dates must have shape (n, 3) with columns [year, month, day]",
        ));
    }
    let view = dates.read_array();
    let field = |row: usize, column: usize| {
        let value = view[[row, column]];
        i32::try_from(value).map_err(|_| {
            pyo3::exceptions::PyOverflowError::new_err(format!(
                "dates[{row}, {column}] = {value} does not fit in 32 bits"
            ))
        })
    };
    let values = (0..view.nrows())
        .map(|row| Ok(leap_seconds(field(row, 0)?, field(row, 1)?, field(row, 2)?)))
        .collect::<PyResult<Vec<f64>>>()?;
    Ok(np_array(py, &values))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let frame_value_err = py.get_type::<FrameValueError>();
    frame_value_err.setattr("detail", py.None())?;
    m.add("FrameValueError", &frame_value_err)?;
    m.add_class::<PyItrfPositionM>()?;
    m.add_class::<PyItrfVelocityMS>()?;
    m.add_class::<PyTimeScale>()?;
    m.add_class::<PyTimeOffsetErrorCode>()?;
    m.add_class::<PyInstant>()?;
    m.add_class::<PyJulianDate>()?;
    m.add_class::<PyGnssWeekTow>()?;
    m.add_class::<PyLeapSecondTable>()?;
    m.add_class::<PyUt1Coverage>()?;
    m.add_class::<PyFrameStates>()?;
    m.add_function(wrap_pyfunction!(geodetic_to_itrf, m)?)?;
    m.add_function(wrap_pyfunction!(itrf_to_geodetic, m)?)?;
    m.add_function(wrap_pyfunction!(geocentric_up, m)?)?;
    m.add_function(wrap_pyfunction!(geocentric_east, m)?)?;
    m.add_function(wrap_pyfunction!(geocentric_neu_basis, m)?)?;
    m.add_function(wrap_pyfunction!(leap_seconds, m)?)?;
    m.add_function(wrap_pyfunction!(split_julian_date, m)?)?;
    m.add_function(wrap_pyfunction!(j2000_seconds, m)?)?;
    m.add_function(wrap_pyfunction!(second_of_day, m)?)?;
    m.add_function(wrap_pyfunction!(day_of_year, m)?)?;
    m.add_function(wrap_pyfunction!(leap_seconds_batch, m)?)?;
    m.add_function(wrap_pyfunction!(leap_second_table_info, m)?)?;
    m.add_function(wrap_pyfunction!(ut1_coverage_info, m)?)?;
    m.add_function(wrap_pyfunction!(timescale_offset, m)?)?;
    m.add_function(wrap_pyfunction!(timescale_offset_at, m)?)?;
    m.add_function(wrap_pyfunction!(teme_to_gcrs, m)?)?;
    m.add_function(wrap_pyfunction!(gcrs_to_teme, m)?)?;
    m.add_function(wrap_pyfunction!(teme_to_gcrs_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(gcrs_to_itrs, m)?)?;
    m.add_function(wrap_pyfunction!(itrs_to_gcrs, m)?)?;
    m.add_function(wrap_pyfunction!(geodetic_to_ecef, m)?)?;
    m.add_function(wrap_pyfunction!(ecef_to_geodetic, m)?)?;
    Ok(())
}
