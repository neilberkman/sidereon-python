//! Standalone tropospheric-delay binding.
//!
//! Thin marshaling over [`sidereon_core::atmosphere::troposphere`]: the
//! Saastamoinen zenith hydrostatic/wet delays, the Niell (NMF) mapping factors,
//! and the composed slant delay, exposed as standalone calls rather than only as
//! a side effect of an SPP/PPP solve. No delay or mapping numerics live here;
//! the numbers are exactly what `sidereon-core` produces.
//!
//! Epochs cross the boundary as unix-microsecond UTC stamps (the binding's epoch
//! convention). The epoch only feeds the Niell seasonal day-of-year term; its
//! Julian date is expressed in GPS time.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

use sidereon::passes::UtcInstant;
use sidereon_core::astro::time::model::{Instant, JulianDateSplit, TimeModelError, TimeScale};
use sidereon_core::astro::time::tai_utc_offset_s;
use sidereon_core::atmosphere::troposphere::{
    tropo_mapping, tropo_mapping_at_rtklib_epoch as core_tropo_mapping_at_rtklib_epoch,
    tropo_slant, tropo_slant_at_rtklib_epoch as core_tropo_slant_at_rtklib_epoch, tropo_zenith,
    tropo_zwd_delay_xyz as core_tropo_zwd_delay_xyz,
    zwd_zenith_wet_delay as core_zwd_zenith_wet_delay, AltitudeClamp, MappingModel, Met,
    TropoModel, ZwdEpoch, ZwdProfile, ZwdSlantOptions,
};
use sidereon_core::{Error as CoreError, FrameValueError, Wgs84Geodetic};

use crate::exact_time::PyRtklibEpoch;
use crate::gil::PyErrExt;

const SECONDS_PER_DAY: f64 = 86_400.0;
const TT_MINUS_GPST_S: f64 = 51.184;
const TAI_MINUS_GPST_S: i64 = 19;
const MICROSECONDS_PER_DAY: i64 = 86_400_000_000;
const UNIX_EPOCH_MJD: i64 = 40_587;
const MJD_EPOCH_JD: f64 = 2_400_000.5;
/// 1972-01-01 00:00:00 UTC in unix microseconds (730 days after 1970-01-01).
const POST_1972_UNIX_US: i64 = 730 * MICROSECONDS_PER_DAY;
/// 2000-01-01 12:00:00 in unix microseconds (10,957.5 days after 1970-01-01).
const J2000_UNIX_US: i64 = 946_728_000_000_000;

fn tropo_error(err: CoreError) -> PyErr {
    crate::core_error_detail::attach_core_error_detail(PyValueError::new_err(err.to_string()), &err)
}

fn attach_typed_input_detail(
    error: PyErr,
    family: &str,
    kind: &str,
    message: &str,
    field: Option<&str>,
    reason: Option<&str>,
) -> PyErr {
    Python::with_gil(|py| {
        let detail = PyDict::new(py);
        let result = (|| -> PyResult<()> {
            detail.set_item("family", family)?;
            detail.set_item("kind", kind)?;
            detail.set_item("message", message)?;
            if let Some(field) = field {
                detail.set_item("field", field)?;
            }
            if let Some(reason) = reason {
                detail.set_item("reason", reason)?;
            }
            error.exception(py).setattr("detail", detail)?;
            Ok(())
        })();
        match result {
            Ok(()) => error,
            Err(py_error) => py_error,
        }
    })
}

fn frame_value_error(error: FrameValueError) -> PyErr {
    let message = error.to_string();
    match error {
        FrameValueError::InvalidInput { field, reason } => attach_typed_input_detail(
            PyValueError::new_err(message.clone()),
            "FrameValueError",
            "invalid_input",
            &message,
            Some(field),
            Some(reason),
        ),
    }
}

fn time_model_error(error: TimeModelError) -> PyErr {
    let message = error.to_string();
    match error {
        TimeModelError::InvalidInput { field, reason } => attach_typed_input_detail(
            PyValueError::new_err(message.clone()),
            "TimeModelError",
            "invalid_input",
            &message,
            Some(field),
            Some(reason),
        ),
    }
}

/// Build the core [`Instant`] for the Niell seasonal term from a unix-microsecond
/// UTC stamp. Niell uses the GPS calendar date and time.
///
/// From 1972-01-01 UTC onward, `TAI - UTC` is an exact integer number of seconds,
/// so the GPST timestamp is formed directly as exact integer nanoseconds from
/// J2000 without rounding through floating-point day fractions. Pre-1972
/// rubber-second timestamps fall back to the split Julian date.
fn instant_from_unix_micros(epoch_unix_us: i64) -> PyResult<Instant> {
    let scales = UtcInstant::from_unix_microseconds(epoch_unix_us)
        .try_time_scales()
        .ok_or_else(|| {
            let message = "invalid frame transform datetime: invalid UTC instant";
            attach_typed_input_detail(
                PyValueError::new_err(message),
                "FrameTransformError",
                "invalid_input",
                message,
                Some("datetime"),
                Some("invalid UTC instant"),
            )
        })?;
    if epoch_unix_us >= POST_1972_UNIX_US {
        let unix_days = epoch_unix_us.div_euclid(MICROSECONDS_PER_DAY);
        let midnight_jd = MJD_EPOCH_JD + (unix_days + UNIX_EPOCH_MJD) as f64;
        let tai_minus_utc_s = tai_utc_offset_s(midnight_jd);
        if tai_minus_utc_s.is_finite() && tai_minus_utc_s.fract() == 0.0 {
            let gps_minus_utc_s = tai_minus_utc_s as i64 - TAI_MINUS_GPST_S;
            let gps_us = i128::from(epoch_unix_us) - i128::from(J2000_UNIX_US)
                + i128::from(gps_minus_utc_s) * 1_000_000;
            return Ok(Instant::from_nanos(TimeScale::Gpst, gps_us * 1_000));
        }
    }
    let fraction = scales.tt_fraction - TT_MINUS_GPST_S / SECONDS_PER_DAY;
    let carry = fraction.floor();
    let split = JulianDateSplit::new(scales.jd_whole + carry, fraction - carry)
        .map_err(time_model_error)?;
    Ok(Instant::from_julian_date(TimeScale::Gpst, split))
}

/// Pressure, temperature and relative humidity for the standard atmosphere.
#[pyclass(module = "sidereon._sidereon", name = "Met", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct PyMet(pub(crate) Met);

#[pymethods]
impl PyMet {
    #[new]
    fn new(pressure_hpa: f64, temperature_k: f64, relative_humidity: f64) -> PyResult<Self> {
        Met::new(pressure_hpa, temperature_k, relative_humidity)
            .map(Self)
            .map_err(tropo_error)
    }

    /// Standard pressure and temperature for the ellipsoidal height.
    #[staticmethod]
    fn standard(height_m: f64, relative_humidity: f64) -> PyResult<Self> {
        Met::standard(height_m, relative_humidity)
            .map(Self)
            .map_err(tropo_error)
    }

    #[getter]
    fn pressure_hpa(&self) -> f64 {
        self.0.pressure_hpa
    }

    #[getter]
    fn temperature_k(&self) -> f64 {
        self.0.temperature_k
    }

    #[getter]
    fn relative_humidity(&self) -> f64 {
        self.0.relative_humidity
    }

    fn __eq__(&self, other: &PyMet) -> bool {
        self == other
    }

    pub(crate) fn __repr__(&self) -> String {
        format!(
            "Met(pressure_hpa={}, temperature_k={}, relative_humidity={})",
            self.0.pressure_hpa, self.0.temperature_k, self.0.relative_humidity
        )
    }
}

/// Troposphere mapping function model (`Niell` or `Vmf1`).
#[pyclass(module = "sidereon._sidereon", name = "MappingModel", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct PyMappingModel(pub(crate) MappingModel);

#[pymethods]
impl PyMappingModel {
    /// Niell Mapping Function (NMF).
    #[staticmethod]
    fn niell() -> Self {
        Self(MappingModel::Niell)
    }

    /// Site-wise Vienna Mapping Function 1 (VMF1; Böhm, Werl, and Schuh 2006;
    /// *IERS Conventions (2010)*) with hydrostatic `ah` and wet `aw`
    /// coefficients. Both factors are the exact value of the published equations,
    /// rounded once.
    #[staticmethod]
    fn vmf1(ah: f64, aw: f64) -> Self {
        Self(MappingModel::Vmf1 { ah, aw })
    }

    /// Model selector string: `"niell"` or `"vmf1"`.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            MappingModel::Niell => "niell",
            MappingModel::Vmf1 { .. } => "vmf1",
        }
    }

    /// Hydrostatic `ah` coefficient for VMF1, or `None` for Niell.
    #[getter]
    fn ah(&self) -> Option<f64> {
        match self.0 {
            MappingModel::Vmf1 { ah, .. } => Some(ah),
            MappingModel::Niell => None,
        }
    }

    /// Wet `aw` coefficient for VMF1, or `None` for Niell.
    #[getter]
    fn aw(&self) -> Option<f64> {
        match self.0 {
            MappingModel::Vmf1 { aw, .. } => Some(aw),
            MappingModel::Niell => None,
        }
    }

    fn __eq__(&self, other: &PyMappingModel) -> bool {
        self == other
    }

    pub(crate) fn __repr__(&self) -> String {
        match self.0 {
            MappingModel::Niell => "MappingModel.niell()".to_string(),
            MappingModel::Vmf1 { ah, aw } => format!("MappingModel.vmf1(ah={ah}, aw={aw})"),
        }
    }
}

/// Closed altitude interval (metres) a ZWD profile clamps a height into before
/// evaluating the wet delay. The defaults are the core's `-500` to `9000` m.
#[pyclass(module = "sidereon._sidereon", name = "AltitudeClamp", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct PyAltitudeClamp(pub(crate) AltitudeClamp);

#[pymethods]
impl PyAltitudeClamp {
    #[new]
    #[pyo3(signature = (min_m=AltitudeClamp::default().min_m, max_m=AltitudeClamp::default().max_m))]
    fn new(min_m: f64, max_m: f64) -> Self {
        Self(AltitudeClamp { min_m, max_m })
    }

    /// Lower endpoint, metres.
    #[getter]
    fn min_m(&self) -> f64 {
        self.0.min_m
    }

    /// Upper endpoint, metres.
    #[getter]
    fn max_m(&self) -> f64 {
        self.0.max_m
    }

    fn __eq__(&self, other: &PyAltitudeClamp) -> bool {
        self == other
    }

    fn __repr__(&self) -> String {
        format!(
            "AltitudeClamp(min_m={}, max_m={})",
            self.0.min_m, self.0.max_m
        )
    }
}

/// Exponential zenith wet delay profile: `sea_level_zenith_wet_delay_m *
/// exp(-h / wet_scale_height_m)` at the height clamped into `altitude_clamp`.
/// The defaults are the core's (`0.25` m, `2000` m, `-500` to `9000` m). The
/// calls that use a profile validate it and raise `ValueError` with the typed
/// core detail for a malformed one.
#[pyclass(module = "sidereon._sidereon", name = "ZwdProfile", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct PyZwdProfile(pub(crate) ZwdProfile);

#[pymethods]
impl PyZwdProfile {
    #[new]
    #[pyo3(signature = (
        sea_level_zenith_wet_delay_m=ZwdProfile::default().sea_level_zenith_wet_delay_m,
        wet_scale_height_m=ZwdProfile::default().wet_scale_height_m,
        altitude_clamp=None,
    ))]
    fn new(
        sea_level_zenith_wet_delay_m: f64,
        wet_scale_height_m: f64,
        altitude_clamp: Option<&PyAltitudeClamp>,
    ) -> Self {
        Self(ZwdProfile {
            altitude_clamp: altitude_clamp.map_or_else(AltitudeClamp::default, |clamp| clamp.0),
            sea_level_zenith_wet_delay_m,
            wet_scale_height_m,
        })
    }

    /// Zenith wet delay at zero altitude, metres.
    #[getter]
    fn sea_level_zenith_wet_delay_m(&self) -> f64 {
        self.0.sea_level_zenith_wet_delay_m
    }

    /// Exponential scale height, metres.
    #[getter]
    fn wet_scale_height_m(&self) -> f64 {
        self.0.wet_scale_height_m
    }

    /// Altitude interval applied before evaluating the profile.
    #[getter]
    fn altitude_clamp(&self) -> PyAltitudeClamp {
        PyAltitudeClamp(self.0.altitude_clamp)
    }

    fn __eq__(&self, other: &PyZwdProfile) -> bool {
        self == other
    }

    fn __repr__(&self) -> String {
        format!(
            "ZwdProfile(sea_level_zenith_wet_delay_m={}, wet_scale_height_m={}, altitude_clamp={})",
            self.0.sea_level_zenith_wet_delay_m,
            self.0.wet_scale_height_m,
            self.altitude_clamp().__repr__()
        )
    }
}

/// Zenith tropospheric delay model: Saastamoinen hydrostatic and wet delays, or
/// the Saastamoinen hydrostatic delay with an exponential ZWD wet profile.
#[pyclass(module = "sidereon._sidereon", name = "TropoModel", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct PyTropoModel(pub(crate) TropoModel);

#[pymethods]
impl PyTropoModel {
    /// Saastamoinen (1972) zenith hydrostatic and wet delays.
    #[staticmethod]
    fn saastamoinen() -> Self {
        Self(TropoModel::Saastamoinen)
    }

    /// Saastamoinen hydrostatic delay plus the exponential wet `profile`.
    #[staticmethod]
    fn zwd_altitude_scaled(profile: &PyZwdProfile) -> Self {
        Self(TropoModel::ZwdAltitudeScaled(profile.0))
    }

    /// Model selector string: `"saastamoinen"` or `"zwd_altitude_scaled"`.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            TropoModel::Saastamoinen => "saastamoinen",
            TropoModel::ZwdAltitudeScaled(_) => "zwd_altitude_scaled",
        }
    }

    /// The wet profile of `zwd_altitude_scaled`, or `None` for Saastamoinen.
    #[getter]
    fn profile(&self) -> Option<PyZwdProfile> {
        match self.0 {
            TropoModel::ZwdAltitudeScaled(profile) => Some(PyZwdProfile(profile)),
            TropoModel::Saastamoinen => None,
        }
    }

    fn __eq__(&self, other: &PyTropoModel) -> bool {
        self == other
    }

    fn __repr__(&self) -> String {
        match self.0 {
            TropoModel::Saastamoinen => "TropoModel.saastamoinen()".to_string(),
            TropoModel::ZwdAltitudeScaled(profile) => format!(
                "TropoModel.zwd_altitude_scaled({})",
                PyZwdProfile(profile).__repr__()
            ),
        }
    }
}

/// Epoch metadata for the ZWD XYZ slant delay: a unix timestamp in nanoseconds
/// kept with the epoch, and the day of year (`1..=366`) the Niell seasonal term
/// reads. A day outside that range raises `ValueError` with the typed core
/// detail.
#[pyclass(module = "sidereon._sidereon", name = "ZwdEpoch", frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct PyZwdEpoch(pub(crate) ZwdEpoch);

#[pymethods]
impl PyZwdEpoch {
    #[new]
    fn new(unix_nanos: i64, day_of_year: i64) -> PyResult<Self> {
        // A day that does not fit the core's `u16` is outside `1..=366` too;
        // the core refuses `0` with the same typed out-of-range error.
        let day_of_year = u16::try_from(day_of_year).unwrap_or(0);
        ZwdEpoch::new(unix_nanos, day_of_year)
            .map(Self)
            .map_err(tropo_error)
    }

    /// Unix timestamp, nanoseconds.
    #[getter]
    fn unix_nanos(&self) -> i64 {
        self.0.unix_nanos
    }

    /// Day of year used by the Niell seasonal term.
    #[getter]
    fn day_of_year(&self) -> u16 {
        self.0.day_of_year
    }

    fn __eq__(&self, other: &PyZwdEpoch) -> bool {
        self == other
    }

    fn __repr__(&self) -> String {
        format!(
            "ZwdEpoch(unix_nanos={}, day_of_year={})",
            self.0.unix_nanos, self.0.day_of_year
        )
    }
}

/// Options for [`tropo_zwd_delay_xyz`]: the epoch and the validated wet profile.
#[pyclass(module = "sidereon._sidereon", name = "ZwdSlantOptions", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct PyZwdSlantOptions(pub(crate) ZwdSlantOptions);

#[pymethods]
impl PyZwdSlantOptions {
    #[new]
    fn new(epoch: &PyZwdEpoch, profile: &PyZwdProfile) -> PyResult<Self> {
        ZwdSlantOptions::new(epoch.0, profile.0)
            .map(Self)
            .map_err(tropo_error)
    }

    #[getter]
    fn epoch(&self) -> PyZwdEpoch {
        PyZwdEpoch(self.0.epoch)
    }

    #[getter]
    fn profile(&self) -> PyZwdProfile {
        PyZwdProfile(self.0.profile)
    }

    fn __eq__(&self, other: &PyZwdSlantOptions) -> bool {
        self == other
    }

    fn __repr__(&self) -> String {
        format!(
            "ZwdSlantOptions(epoch={}, profile={})",
            self.epoch().__repr__(),
            self.profile().__repr__()
        )
    }
}

fn receiver(lat_rad: f64, lon_rad: f64, height_m: f64) -> PyResult<Wgs84Geodetic> {
    Wgs84Geodetic::new(lat_rad, lon_rad, height_m).map_err(frame_value_error)
}

/// Zenith hydrostatic and wet tropospheric delays (positive metres).
///
/// Returns `(dry_m, wet_m)` from the Saastamoinen model, or from `model` (such
/// as `TropoModel.zwd_altitude_scaled(profile)`): `lat_rad` and `height_m` set
/// the hydrostatic gravity correction; `pressure_hpa`, `temperature_k`, and
/// `relative_humidity` (unit fraction in `[0, 1]`) drive the formulas. Raises
/// `ValueError` on out-of-domain input; core refusals have the complete typed
/// `CoreError` dictionary on the exception's `detail` field.
#[pyfunction]
#[pyo3(signature = (lat_rad, height_m, pressure_hpa, temperature_k, relative_humidity, *, model=None))]
fn tropo_zenith_delay(
    lat_rad: f64,
    height_m: f64,
    pressure_hpa: f64,
    temperature_k: f64,
    relative_humidity: f64,
    model: Option<&PyTropoModel>,
) -> PyResult<(f64, f64)> {
    let rx = receiver(lat_rad, 0.0, height_m)?;
    let met = Met::new(pressure_hpa, temperature_k, relative_humidity).map_err(tropo_error)?;
    let model = model.map_or(TropoModel::Saastamoinen, |m| m.0);
    let z = tropo_zenith(model, rx, met).map_err(tropo_error)?;
    Ok((z.dry_m, z.wet_m))
}

/// Hydrostatic and wet mapping factors at an elevation (dimensionless).
///
/// Returns `(dry, wet)` using `MappingModel.niell()` by default or an explicit
/// `model` (such as `MappingModel.vmf1(ah, aw)`). The mapping depends on
/// `elevation_rad`, the receiver `lat_rad` and `height_m`, and the seasonal
/// day-of-year taken from `epoch_unix_us` (unix-microsecond UTC). Elevations
/// outside the mapping validity range of 3 to 90 degrees raise `ValueError`
/// with the core error message and complete typed detail on the exception's
/// `detail` field.
#[pyfunction]
#[pyo3(signature = (elevation_rad, lat_rad, height_m, epoch_unix_us, *, model=None))]
fn tropo_mapping_factors(
    elevation_rad: f64,
    lat_rad: f64,
    height_m: f64,
    epoch_unix_us: i64,
    model: Option<&PyMappingModel>,
) -> PyResult<(f64, f64)> {
    let rx = receiver(lat_rad, 0.0, height_m)?;
    let epoch = instant_from_unix_micros(epoch_unix_us)?;
    let mapping_model = model.map_or(MappingModel::Niell, |m| m.0);
    let m = tropo_mapping(mapping_model, elevation_rad, rx, epoch).map_err(tropo_error)?;
    Ok((m.dry, m.wet))
}

/// Full slant tropospheric delay (positive metres).
///
/// Composes the Saastamoinen zenith delays with the Niell mapping at
/// `elevation_rad`. The receiver `lat_rad`/`lon_rad`/`height_m` and the
/// meteorology drive the zenith terms; `epoch_unix_us` (unix-microsecond UTC)
/// sets the seasonal day-of-year. A sub-horizon (`<= 0`) elevation saturates the
/// slant to exactly `0.0` rather than erroring; out-of-domain meteorology or a
/// non-finite input still raises `ValueError`. Core refusals carry complete
/// typed detail on the exception's `detail` field.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn tropo_slant_delay(
    elevation_rad: f64,
    lat_rad: f64,
    lon_rad: f64,
    height_m: f64,
    pressure_hpa: f64,
    temperature_k: f64,
    relative_humidity: f64,
    epoch_unix_us: i64,
) -> PyResult<f64> {
    let rx = receiver(lat_rad, lon_rad, height_m)?;
    let met = Met::new(pressure_hpa, temperature_k, relative_humidity).map_err(tropo_error)?;
    let epoch = instant_from_unix_micros(epoch_unix_us)?;
    tropo_slant(elevation_rad, rx, met, epoch).map_err(tropo_error)
}

/// Troposphere hydrostatic and wet mapping factors at an [`RtklibEpoch`].
///
/// Returns `(dry, wet)` using `MappingModel.niell()` by default or an explicit
/// `model` (such as `MappingModel.vmf1(ah, aw)`). Preserves the whole seconds
/// and binary64 second fraction of `epoch` directly.
#[pyfunction]
#[pyo3(signature = (elevation_rad, lat_rad, height_m, epoch, *, model=None))]
fn tropo_mapping_at_rtklib_epoch(
    elevation_rad: f64,
    lat_rad: f64,
    height_m: f64,
    epoch: &PyRtklibEpoch,
    model: Option<&PyMappingModel>,
) -> PyResult<(f64, f64)> {
    let rx = receiver(lat_rad, 0.0, height_m)?;
    let mapping_model = model.map_or(MappingModel::Niell, |m| m.0);
    let m = core_tropo_mapping_at_rtklib_epoch(mapping_model, elevation_rad, rx, epoch.inner)
        .map_err(tropo_error)?;
    Ok((m.dry, m.wet))
}

/// Full slant tropospheric delay (positive metres) at an [`RtklibEpoch`].
///
/// Matches [`tropo_slant_delay`] while reading the whole seconds and binary64
/// second fraction of `epoch` directly without truncating to microseconds.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn tropo_slant_at_rtklib_epoch(
    elevation_rad: f64,
    lat_rad: f64,
    lon_rad: f64,
    height_m: f64,
    pressure_hpa: f64,
    temperature_k: f64,
    relative_humidity: f64,
    epoch: &PyRtklibEpoch,
) -> PyResult<f64> {
    let rx = receiver(lat_rad, lon_rad, height_m)?;
    let met = Met::new(pressure_hpa, temperature_k, relative_humidity).map_err(tropo_error)?;
    core_tropo_slant_at_rtklib_epoch(elevation_rad, rx, met, epoch.inner).map_err(tropo_error)
}

/// Exponential zenith wet delay (positive metres) of `profile` at `height_m`,
/// the height first clamped into the profile's altitude interval. A malformed
/// profile, a non-finite height, or a delay that overflows raises `ValueError`
/// with the typed core detail.
#[pyfunction]
fn zwd_zenith_wet_delay(profile: &PyZwdProfile, height_m: f64) -> PyResult<f64> {
    core_zwd_zenith_wet_delay(profile.0, height_m).map_err(tropo_error)
}

/// ZWD-variant slant tropospheric delay (positive metres) from ECEF positions.
///
/// `sat_xyz_m` and `receiver_xyz_m` are ECEF metres. `ecef_to_lla` is called
/// with the receiver position and must return `(longitude_deg, latitude_deg,
/// ellipsoidal_height_m)`; the height is clamped by the profile, and the
/// standard-atmosphere Saastamoinen hydrostatic and exponential wet delays are
/// mapped by the Niell factors at the satellite's elevation above the geodetic
/// horizon at that latitude and longitude. An exception raised by
/// `ecef_to_lla` propagates unchanged; invalid positions or a callback result
/// out of range raise `ValueError` with the typed core detail.
#[pyfunction]
fn tropo_zwd_delay_xyz(
    options: &PyZwdSlantOptions,
    sat_xyz_m: [f64; 3],
    receiver_xyz_m: [f64; 3],
    ecef_to_lla: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    if !ecef_to_lla.is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "ecef_to_lla must be callable",
        ));
    }
    let callback_error: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
    let convert = |xyz: &[f64; 3]| -> [f64; 3] {
        let result = ecef_to_lla
            .call1(((xyz[0], xyz[1], xyz[2]),))
            .and_then(|value| value.extract::<[f64; 3]>());
        match result {
            Ok(lla) => lla,
            Err(error) => {
                callback_error.borrow_mut().get_or_insert(error);
                [f64::NAN; 3]
            }
        }
    };
    let delay = core_tropo_zwd_delay_xyz(options.0, &sat_xyz_m, &receiver_xyz_m, convert);
    if let Some(error) = callback_error.into_inner() {
        return Err(error);
    }
    delay.map_err(tropo_error)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMet>()?;
    m.add_class::<PyMappingModel>()?;
    m.add_class::<PyAltitudeClamp>()?;
    m.add_class::<PyZwdProfile>()?;
    m.add_class::<PyTropoModel>()?;
    m.add_class::<PyZwdEpoch>()?;
    m.add_class::<PyZwdSlantOptions>()?;
    m.add_function(wrap_pyfunction!(zwd_zenith_wet_delay, m)?)?;
    m.add_function(wrap_pyfunction!(tropo_zwd_delay_xyz, m)?)?;
    m.add_function(wrap_pyfunction!(tropo_zenith_delay, m)?)?;
    m.add_function(wrap_pyfunction!(tropo_mapping_factors, m)?)?;
    m.add_function(wrap_pyfunction!(tropo_mapping_at_rtklib_epoch, m)?)?;
    m.add_function(wrap_pyfunction!(tropo_slant_delay, m)?)?;
    m.add_function(wrap_pyfunction!(tropo_slant_at_rtklib_epoch, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_day_matches_exact_gpst(year: i32, month: i32, day: i32, gps_minus_utc_s: i64) {
        let start = UtcInstant::from_utc(year, month, day, 0, 0, 0, 0)
            .unwrap()
            .unix_microseconds();
        let j2000 = UtcInstant::from_utc(2000, 1, 1, 12, 0, 0, 0)
            .unwrap()
            .unix_microseconds();
        assert_eq!(j2000, J2000_UNIX_US);
        let elevation = 3.0_f64.to_radians();
        let sites = [
            Wgs84Geodetic::new(0.75, 0.0, 424.0).unwrap(),
            Wgs84Geodetic::new(-0.75, 0.0, 424.0).unwrap(),
            Wgs84Geodetic::new(-75.0_f64.to_radians(), 0.0, 0.0).unwrap(),
            Wgs84Geodetic::new(-65.0_f64.to_radians(), 0.0, 0.0).unwrap(),
        ];
        for second in 0..86_400 {
            let utc = start + second * 1_000_000;
            let gps_nanos = (i128::from(utc) - i128::from(j2000)
                + i128::from(gps_minus_utc_s) * 1_000_000)
                * 1_000;
            let expected = Instant::from_nanos(TimeScale::Gpst, gps_nanos);
            let epoch = instant_from_unix_micros(utc).unwrap();
            assert_eq!(epoch, expected, "{year}-{month:02}-{day:02} +{second}s");
            for rx in sites {
                let (dry, wet) =
                    tropo_mapping_factors(elevation, rx.lat_rad, rx.height_m, utc, None).unwrap();
                let mapping = tropo_mapping(MappingModel::Niell, elevation, rx, expected).unwrap();
                assert_eq!(
                    dry.to_bits(),
                    mapping.dry.to_bits(),
                    "{year}-{month:02}-{day:02} +{second}s lat={}",
                    rx.lat_rad
                );
                assert_eq!(
                    wet.to_bits(),
                    mapping.wet.to_bits(),
                    "{year}-{month:02}-{day:02} +{second}s lat={}",
                    rx.lat_rad
                );
                let met = Met::standard(rx.height_m, 0.5).unwrap();
                let slant = tropo_slant_delay(
                    elevation,
                    rx.lat_rad,
                    rx.lon_rad,
                    rx.height_m,
                    met.pressure_hpa,
                    met.temperature_k,
                    met.relative_humidity,
                    utc,
                )
                .unwrap();
                assert_eq!(
                    slant.to_bits(),
                    tropo_slant(elevation, rx, met, expected).unwrap().to_bits(),
                    "{year}-{month:02}-{day:02} +{second}s lat={}",
                    rx.lat_rad
                );
            }
        }
    }

    #[test]
    fn mapping_and_slant_use_gps_time_throughout_a_utc_day() {
        assert_eq!(
            UtcInstant::from_utc(1972, 1, 1, 0, 0, 0, 0)
                .unwrap()
                .unix_microseconds(),
            POST_1972_UNIX_US
        );
        assert_day_matches_exact_gpst(2020, 6, 24, 18);
        assert_day_matches_exact_gpst(2020, 1, 1, 18);
    }

    #[test]
    fn leap_second_boundary_and_pre_1972_fallback() {
        // 2016-12-31 23:59:59.999999 UTC still uses TAI-UTC = 36 s (GPST-UTC = 17 s).
        let before = UtcInstant::from_utc(2016, 12, 31, 23, 59, 59, 999_999)
            .unwrap()
            .unix_microseconds();
        let after = UtcInstant::from_utc(2017, 1, 1, 0, 0, 0, 0)
            .unwrap()
            .unix_microseconds();
        let expected_before = Instant::from_nanos(
            TimeScale::Gpst,
            (i128::from(before) - i128::from(J2000_UNIX_US) + 17_000_000) * 1_000,
        );
        let expected_after = Instant::from_nanos(
            TimeScale::Gpst,
            (i128::from(after) - i128::from(J2000_UNIX_US) + 18_000_000) * 1_000,
        );
        assert_eq!(instant_from_unix_micros(before).unwrap(), expected_before);
        assert_eq!(instant_from_unix_micros(after).unwrap(), expected_after);

        // 1972-01-01 00:00:00 UTC uses TAI-UTC = 10 s (GPST-UTC = -9 s).
        let start_1972 = POST_1972_UNIX_US;
        let expected_1972 = Instant::from_nanos(
            TimeScale::Gpst,
            (i128::from(start_1972) - i128::from(J2000_UNIX_US) - 9_000_000) * 1_000,
        );
        assert_eq!(instant_from_unix_micros(start_1972).unwrap(), expected_1972);

        // Pre-1972 rubber-second timestamps use the split-JD fallback without error.
        let pre_1972 = UtcInstant::from_utc(1965, 3, 10, 11, 59, 10, 0)
            .unwrap()
            .unix_microseconds();
        let epoch = instant_from_unix_micros(pre_1972).unwrap();
        assert!(epoch.julian_date().is_some());
        let (dry, wet) =
            tropo_mapping_factors(3.0_f64.to_radians(), -0.75, 424.0, pre_1972, None).unwrap();
        assert!(dry.is_finite() && wet.is_finite());
    }
}
