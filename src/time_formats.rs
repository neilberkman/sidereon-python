//! ISO 8601 / RFC 3339, scale-dependent GPS coordinates, split MJD, and
//! CCSDS 301.0-B-4 (CDS / CUC) time format bindings.
//!
//! Thin marshaling over [`sidereon_core::astro::time`]. Every parse, format,
//! conversion, and validation delegates directly to the engine without
//! hand-built split Julian dates or instants.

use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyModule};

use sidereon_core::astro::time::{
    decode_ccsds_cds as core_decode_ccsds_cds, decode_ccsds_cuc as core_decode_ccsds_cuc,
    encode_ccsds_cds as core_encode_ccsds_cds, encode_ccsds_cuc as core_encode_ccsds_cuc,
    CcsdsCdsPField, CcsdsCdsTime, CcsdsCucPField, CcsdsCucTime, CcsdsTimeError as CoreCcsdsError,
    CdsDayWidth, CdsEpoch, CdsSubmillis, CdsSubmillisResolution, CucEpoch, GpsCoordDays,
    GpsCoordSeconds, Iso8601DateFormat, Iso8601DateTime, Iso8601Error as CoreIso8601Error,
    Iso8601FormatOptions, Iso8601Options, Iso8601Precision, Iso8601Separator, Iso8601UtcSuffix,
    ModifiedJulianDateSplit, TimeScale, CCSDS_AGENCY_1950_EPOCH_MJD, CCSDS_EPOCH_JD,
    CCSDS_EPOCH_MJD, GPS_EPOCH_JD, GPS_EPOCH_JDN, GPS_EPOCH_MJD,
    ISO8601_GUARANTEED_FRACTIONAL_DIGITS, ISO8601_LEAP_SECOND_GUARANTEED_FRACTIONAL_DIGITS,
    ISO8601_MAX_FIXED_FRACTIONAL_DIGITS,
};

use crate::eop::PyResolvedTimeScales;
use crate::frames::PyTimeScale;
use crate::gil::PyErrExt;
use crate::rinex_clock::PyClockInstant;

create_exception!(
    _sidereon,
    Iso8601Error,
    PyValueError,
    "Raised when parsing or formatting an ISO 8601 / RFC 3339 timestamp fails. `position` carries the zero-based byte offset for parse errors (or None for formatting errors); `detail` carries the structured core error payload."
);

create_exception!(
    _sidereon,
    CcsdsTimeError,
    PyValueError,
    "Raised when decoding, encoding, or converting a CCSDS 301.0-B-4 CDS or CUC time code fails. `detail` carries the structured core error payload."
);

pub(crate) fn iso8601_error(py: Python<'_>, error: CoreIso8601Error) -> PyErr {
    let message = error.to_string();
    let position = error.position();
    let py_err = Iso8601Error::new_err(message.clone());
    let detail = PyDict::new(py);
    let populated = (|| -> PyResult<()> {
        detail.set_item("family", "Iso8601Error")?;
        detail.set_item("message", &message)?;
        if let Some(pos) = position {
            detail.set_item("position", pos)?;
        }
        match error {
            CoreIso8601Error::UnexpectedEnd { expected, .. } => {
                detail.set_item("kind", "unexpected_end")?;
                detail.set_item("expected", expected)?;
            }
            CoreIso8601Error::UnexpectedSyntax { expected, .. } => {
                detail.set_item("kind", "unexpected_syntax")?;
                detail.set_item("expected", expected)?;
            }
            CoreIso8601Error::TrailingCharacters { .. } => {
                detail.set_item("kind", "trailing_characters")?;
            }
            CoreIso8601Error::InvalidDate { reason, .. } => {
                detail.set_item("kind", "invalid_date")?;
                detail.set_item("reason", reason)?;
            }
            CoreIso8601Error::InvalidTime { reason, .. } => {
                detail.set_item("kind", "invalid_time")?;
                detail.set_item("reason", reason)?;
            }
            CoreIso8601Error::InvalidOffset { reason, .. } => {
                detail.set_item("kind", "invalid_offset")?;
                detail.set_item("reason", reason)?;
            }
            CoreIso8601Error::OffsetRequiresUtc { scale, .. } => {
                detail.set_item("kind", "offset_requires_utc")?;
                detail.set_item("scale", PyTimeScale::from(scale))?;
            }
            CoreIso8601Error::MissingUtcDesignator { .. } => {
                detail.set_item("kind", "missing_utc_designator")?;
            }
            CoreIso8601Error::UnformattableInstant { reason } => {
                detail.set_item("kind", "unformattable_instant")?;
                detail.set_item("reason", reason)?;
            }
            CoreIso8601Error::InvalidPrecision { digits, max } => {
                detail.set_item("kind", "invalid_precision")?;
                detail.set_item("digits", digits)?;
                detail.set_item("max", max)?;
            }
            #[allow(unreachable_patterns)]
            _ => {
                detail.set_item("kind", "unknown")?;
            }
        }
        py_err.exception(py).setattr("position", position)?;
        py_err.exception(py).setattr("detail", detail)?;
        Ok(())
    })();
    match populated {
        Ok(()) => py_err,
        Err(err) => err,
    }
}

pub(crate) fn iso8601_invalid_precision_i64(py: Python<'_>, digits: i64) -> PyErr {
    let max = ISO8601_MAX_FIXED_FRACTIONAL_DIGITS;
    let message = format!("invalid ISO 8601 fractional digit count {digits}: maximum is {max}");
    let py_err = Iso8601Error::new_err(message.clone());
    let detail = PyDict::new(py);
    let populated = (|| -> PyResult<()> {
        detail.set_item("family", "Iso8601Error")?;
        detail.set_item("kind", "invalid_precision")?;
        detail.set_item("digits", digits)?;
        detail.set_item("max", max)?;
        detail.set_item("message", &message)?;
        py_err.exception(py).setattr("position", py.None())?;
        py_err.exception(py).setattr("detail", detail)?;
        Ok(())
    })();
    match populated {
        Ok(()) => py_err,
        Err(err) => err,
    }
}

pub(crate) fn ccsds_error(py: Python<'_>, error: CoreCcsdsError) -> PyErr {
    let message = error.to_string();
    let py_err = CcsdsTimeError::new_err(message.clone());
    let detail = PyDict::new(py);
    let populated = (|| -> PyResult<()> {
        detail.set_item("family", "CcsdsTimeError")?;
        detail.set_item("message", &message)?;
        match error {
            CoreCcsdsError::EmptyInput => {
                detail.set_item("kind", "empty_input")?;
            }
            CoreCcsdsError::Truncated { expected, actual } => {
                detail.set_item("kind", "truncated")?;
                detail.set_item("expected", expected)?;
                detail.set_item("actual", actual)?;
            }
            CoreCcsdsError::TrailingBytes { expected, actual } => {
                detail.set_item("kind", "trailing_bytes")?;
                detail.set_item("expected", expected)?;
                detail.set_item("actual", actual)?;
            }
            CoreCcsdsError::UnsupportedCodeId { code_id } => {
                detail.set_item("kind", "unsupported_code_id")?;
                detail.set_item("code_id", code_id)?;
            }
            CoreCcsdsError::UnsupportedExtension => {
                detail.set_item("kind", "unsupported_extension")?;
            }
            CoreCcsdsError::ReservedSubmillisCode => {
                detail.set_item("kind", "reserved_submillis_code")?;
            }
            CoreCcsdsError::MissingAgencyEpoch => {
                detail.set_item("kind", "missing_agency_epoch")?;
            }
            CoreCcsdsError::InvalidCounter { field, value, max } => {
                detail.set_item("kind", "invalid_counter")?;
                detail.set_item("field", field)?;
                detail.set_item("value", value)?;
                detail.set_item("max", max)?;
            }
            CoreCcsdsError::InvalidFormat { field, reason } => {
                detail.set_item("kind", "invalid_format")?;
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)?;
            }
            CoreCcsdsError::UnsupportedScale { expected, actual } => {
                detail.set_item("kind", "unsupported_scale")?;
                detail.set_item("expected", expected)?;
                detail.set_item("actual", PyTimeScale::from(actual))?;
            }
            CoreCcsdsError::InvalidLeapSecond { mjd, millis_of_day } => {
                detail.set_item("kind", "invalid_leap_second")?;
                detail.set_item("mjd", mjd)?;
                detail.set_item("millis_of_day", millis_of_day)?;
            }
            CoreCcsdsError::OutOfRange { reason } => {
                detail.set_item("kind", "out_of_range")?;
                detail.set_item("reason", reason)?;
            }
            #[allow(unreachable_patterns)]
            _ => {
                detail.set_item("kind", "unknown")?;
            }
        }
        py_err.exception(py).setattr("detail", detail)?;
        Ok(())
    })();
    match populated {
        Ok(()) => py_err,
        Err(err) => err,
    }
}

fn ccsds_counter_out_of_range(
    py: Python<'_>,
    field: &'static str,
    value: i128,
    max: u128,
) -> PyErr {
    let message = format!("CCSDS counter {field} value {value} exceeds maximum {max}");
    let py_err = CcsdsTimeError::new_err(message.clone());
    let detail = PyDict::new(py);
    let populated = (|| -> PyResult<()> {
        detail.set_item("family", "CcsdsTimeError")?;
        detail.set_item("kind", "invalid_counter")?;
        detail.set_item("field", field)?;
        detail.set_item("value", value)?;
        detail.set_item("max", max)?;
        detail.set_item("message", &message)?;
        py_err.exception(py).setattr("detail", detail)?;
        Ok(())
    })();
    match populated {
        Ok(()) => py_err,
        Err(err) => err,
    }
}

pub(crate) fn parse_u8_ccsds_format(
    py: Python<'_>,
    value: i64,
    field: &'static str,
    reason: &'static str,
) -> PyResult<u8> {
    u8::try_from(value)
        .map_err(|_| ccsds_error(py, CoreCcsdsError::InvalidFormat { field, reason }))
}

// ===========================================================================
// ISO 8601 / RFC 3339
// ===========================================================================

/// Options controlling ISO 8601 / RFC 3339 parsing.
#[pyclass(module = "sidereon._sidereon", name = "Iso8601Options", frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyIso8601Options {
    pub(crate) inner: Iso8601Options,
}

#[pymethods]
impl PyIso8601Options {
    #[new]
    #[pyo3(signature = (
        *,
        allow_24_hour = sidereon_core::astro::time::Iso8601Options::default().allow_24_hour,
        require_utc_designator = sidereon_core::astro::time::Iso8601Options::default().require_utc_designator,
        allow_space_separator = sidereon_core::astro::time::Iso8601Options::default().allow_space_separator,
        allow_ordinal_date = sidereon_core::astro::time::Iso8601Options::default().allow_ordinal_date,
        allow_lowercase = sidereon_core::astro::time::Iso8601Options::default().allow_lowercase,
    ), text_signature = "(*, allow_24_hour=True, require_utc_designator=False, allow_space_separator=True, allow_ordinal_date=True, allow_lowercase=True)")]
    fn new(
        allow_24_hour: bool,
        require_utc_designator: bool,
        allow_space_separator: bool,
        allow_ordinal_date: bool,
        allow_lowercase: bool,
    ) -> Self {
        Self {
            inner: Iso8601Options::new()
                .with_allow_24_hour(allow_24_hour)
                .with_require_utc_designator(require_utc_designator)
                .with_allow_space_separator(allow_space_separator)
                .with_allow_ordinal_date(allow_ordinal_date)
                .with_allow_lowercase(allow_lowercase),
        }
    }

    /// Strict RFC 3339 profile: calendar dates only, UTC designator required,
    /// `24:00:00` disallowed, space separator and lowercase `t`/`z` allowed.
    #[staticmethod]
    fn rfc3339() -> Self {
        Self {
            inner: Iso8601Options::rfc3339(),
        }
    }

    fn with_allow_24_hour(&self, allow: bool) -> Self {
        Self {
            inner: self.inner.with_allow_24_hour(allow),
        }
    }

    fn with_require_utc_designator(&self, require: bool) -> Self {
        Self {
            inner: self.inner.with_require_utc_designator(require),
        }
    }

    fn with_allow_space_separator(&self, allow: bool) -> Self {
        Self {
            inner: self.inner.with_allow_space_separator(allow),
        }
    }

    fn with_allow_ordinal_date(&self, allow: bool) -> Self {
        Self {
            inner: self.inner.with_allow_ordinal_date(allow),
        }
    }

    fn with_allow_lowercase(&self, allow: bool) -> Self {
        Self {
            inner: self.inner.with_allow_lowercase(allow),
        }
    }

    #[getter]
    fn allow_24_hour(&self) -> bool {
        self.inner.allow_24_hour
    }

    #[getter]
    fn require_utc_designator(&self) -> bool {
        self.inner.require_utc_designator
    }

    #[getter]
    fn allow_space_separator(&self) -> bool {
        self.inner.allow_space_separator
    }

    #[getter]
    fn allow_ordinal_date(&self) -> bool {
        self.inner.allow_ordinal_date
    }

    #[getter]
    fn allow_lowercase(&self) -> bool {
        self.inner.allow_lowercase
    }

    fn __eq__(&self, other: &PyIso8601Options) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "Iso8601Options(allow_24_hour={}, require_utc_designator={}, allow_space_separator={}, allow_ordinal_date={}, allow_lowercase={})",
            self.inner.allow_24_hour,
            self.inner.require_utc_designator,
            self.inner.allow_space_separator,
            self.inner.allow_ordinal_date,
            self.inner.allow_lowercase
        )
    }
}

/// Date layout emitted by ISO 8601 formatting.
#[pyclass(module = "sidereon._sidereon", name = "Iso8601DateFormat", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyIso8601DateFormat {
    /// Extended calendar date `YYYY-MM-DD`.
    CALENDAR,
    /// Extended ordinal date `YYYY-DDD`.
    ORDINAL,
}

#[pymethods]
impl PyIso8601DateFormat {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

crate::engine_default!(PyIso8601DateFormat: sidereon_core::astro::time::Iso8601DateFormat = sidereon_core::astro::time::Iso8601DateFormat::default(), [CALENDAR, ORDINAL]);

impl From<PyIso8601DateFormat> for Iso8601DateFormat {
    fn from(value: PyIso8601DateFormat) -> Self {
        match value {
            PyIso8601DateFormat::CALENDAR => Self::Calendar,
            PyIso8601DateFormat::ORDINAL => Self::Ordinal,
        }
    }
}

impl From<Iso8601DateFormat> for PyIso8601DateFormat {
    fn from(value: Iso8601DateFormat) -> Self {
        match value {
            Iso8601DateFormat::Calendar => Self::CALENDAR,
            Iso8601DateFormat::Ordinal => Self::ORDINAL,
            #[allow(unreachable_patterns)]
            _ => Self::CALENDAR,
        }
    }
}

/// Date-time separator emitted by ISO 8601 formatting.
#[pyclass(module = "sidereon._sidereon", name = "Iso8601Separator", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyIso8601Separator {
    /// ISO 8601 `'T'` separator.
    T,
    /// RFC 3339 ASCII space `' '` separator.
    SPACE,
}

#[pymethods]
impl PyIso8601Separator {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

crate::engine_default!(PyIso8601Separator: sidereon_core::astro::time::Iso8601Separator = sidereon_core::astro::time::Iso8601Separator::default(), [T, SPACE]);

impl From<PyIso8601Separator> for Iso8601Separator {
    fn from(value: PyIso8601Separator) -> Self {
        match value {
            PyIso8601Separator::T => Self::T,
            PyIso8601Separator::SPACE => Self::Space,
        }
    }
}

impl From<Iso8601Separator> for PyIso8601Separator {
    fn from(value: Iso8601Separator) -> Self {
        match value {
            Iso8601Separator::T => Self::T,
            Iso8601Separator::Space => Self::SPACE,
            #[allow(unreachable_patterns)]
            _ => Self::T,
        }
    }
}

/// UTC suffix policy for ISO 8601 formatting.
#[pyclass(module = "sidereon._sidereon", name = "Iso8601UtcSuffix", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyIso8601UtcSuffix {
    /// Append `'Z'` for `TimeScale.UTC` only; omit for all other scales.
    AUTO,
    /// Omit `'Z'` even for `TimeScale.UTC`.
    NONE,
}

#[pymethods]
impl PyIso8601UtcSuffix {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

crate::engine_default!(PyIso8601UtcSuffix: sidereon_core::astro::time::Iso8601UtcSuffix = sidereon_core::astro::time::Iso8601UtcSuffix::default(), [AUTO, NONE]);

impl From<PyIso8601UtcSuffix> for Iso8601UtcSuffix {
    fn from(value: PyIso8601UtcSuffix) -> Self {
        match value {
            PyIso8601UtcSuffix::AUTO => Self::Auto,
            PyIso8601UtcSuffix::NONE => Self::None,
        }
    }
}

impl From<Iso8601UtcSuffix> for PyIso8601UtcSuffix {
    fn from(value: Iso8601UtcSuffix) -> Self {
        match value {
            Iso8601UtcSuffix::Auto => Self::AUTO,
            Iso8601UtcSuffix::None => Self::NONE,
            #[allow(unreachable_patterns)]
            _ => Self::AUTO,
        }
    }
}

/// Fractional-second precision policy for ISO 8601 formatting.
#[pyclass(module = "sidereon._sidereon", name = "Iso8601Precision", frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyIso8601Precision {
    pub(crate) inner: Iso8601Precision,
}

#[pymethods]
impl PyIso8601Precision {
    /// Fixed number of fractional digits (`0..=18`).
    #[staticmethod]
    fn fixed(py: Python<'_>, digits: i64) -> PyResult<Self> {
        let digits = u8::try_from(digits).map_err(|_| iso8601_invalid_precision_i64(py, digits))?;
        Ok(Self {
            inner: Iso8601Precision::Fixed(digits),
        })
    }

    /// Shortest decimal representation that reads back to the exact same bits.
    #[staticmethod]
    fn full() -> Self {
        Self {
            inner: Iso8601Precision::Full,
        }
    }

    /// `"fixed"` or `"full"`.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            Iso8601Precision::Fixed(_) => "fixed",
            Iso8601Precision::Full => "full",
            #[allow(unreachable_patterns)]
            _ => "full",
        }
    }

    /// Fixed fractional digit count, or `None` for `"full"`.
    #[getter]
    fn digits(&self) -> Option<u8> {
        match self.inner {
            Iso8601Precision::Fixed(d) => Some(d),
            Iso8601Precision::Full => None,
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    fn __eq__(&self, other: &PyIso8601Precision) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            Iso8601Precision::Fixed(d) => format!("Iso8601Precision.fixed({d})"),
            Iso8601Precision::Full => "Iso8601Precision.full()".to_string(),
            #[allow(unreachable_patterns)]
            _ => "Iso8601Precision.full()".to_string(),
        }
    }
}

/// Formatting options for `ClockInstant.to_iso8601_with_options`.
#[pyclass(module = "sidereon._sidereon", name = "Iso8601FormatOptions", frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyIso8601FormatOptions {
    pub(crate) inner: Iso8601FormatOptions,
}

#[pymethods]
impl PyIso8601FormatOptions {
    #[new]
    #[pyo3(signature = (
        *,
        date_format = PyIso8601DateFormat::default(),
        separator = PyIso8601Separator::default(),
        precision = None,
        utc_suffix = PyIso8601UtcSuffix::default(),
    ))]
    fn new(
        date_format: PyIso8601DateFormat,
        separator: PyIso8601Separator,
        precision: Option<&PyIso8601Precision>,
        utc_suffix: PyIso8601UtcSuffix,
    ) -> Self {
        let mut inner = Iso8601FormatOptions::full()
            .with_date_format(date_format.into())
            .with_separator(separator.into())
            .with_utc_suffix(utc_suffix.into());
        if let Some(precision) = precision {
            inner = inner.with_precision(precision.inner);
        }
        Self { inner }
    }

    /// Calendar date, `'T'` separator, fixed fractional digits, and `'Z'` for UTC.
    #[staticmethod]
    fn fixed(py: Python<'_>, fractional_digits: i64) -> PyResult<Self> {
        let digits = u8::try_from(fractional_digits)
            .map_err(|_| iso8601_invalid_precision_i64(py, fractional_digits))?;
        Ok(Self {
            inner: Iso8601FormatOptions::fixed(digits),
        })
    }

    /// Calendar date, `'T'` separator, shortest full-precision representation, and `'Z'` for UTC.
    #[staticmethod]
    fn full() -> Self {
        Self {
            inner: Iso8601FormatOptions::full(),
        }
    }

    fn with_date_format(&self, date_format: PyIso8601DateFormat) -> Self {
        Self {
            inner: self.inner.with_date_format(date_format.into()),
        }
    }

    fn with_separator(&self, separator: PyIso8601Separator) -> Self {
        Self {
            inner: self.inner.with_separator(separator.into()),
        }
    }

    fn with_precision(&self, precision: &PyIso8601Precision) -> Self {
        Self {
            inner: self.inner.with_precision(precision.inner),
        }
    }

    fn with_utc_suffix(&self, utc_suffix: PyIso8601UtcSuffix) -> Self {
        Self {
            inner: self.inner.with_utc_suffix(utc_suffix.into()),
        }
    }

    #[getter]
    fn date_format(&self) -> PyIso8601DateFormat {
        self.inner.date_format.into()
    }

    #[getter]
    fn separator(&self) -> PyIso8601Separator {
        self.inner.separator.into()
    }

    #[getter]
    fn precision(&self) -> PyIso8601Precision {
        PyIso8601Precision {
            inner: self.inner.precision,
        }
    }

    #[getter]
    fn utc_suffix(&self) -> PyIso8601UtcSuffix {
        self.inner.utc_suffix.into()
    }

    fn __eq__(&self, other: &PyIso8601FormatOptions) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "Iso8601FormatOptions(precision={})",
            self.precision().__repr__()
        )
    }
}

/// Validated civil date-time parsed from an ISO 8601 / RFC 3339 string.
#[pyclass(module = "sidereon._sidereon", name = "Iso8601DateTime", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyIso8601DateTime {
    inner: Iso8601DateTime,
}

#[pymethods]
impl PyIso8601DateTime {
    /// Parse a complete ISO 8601 / RFC 3339 timestamp string in `scale`.
    ///
    /// Non-UTC offsets (`±hh:mm`, `±hhmm`, `Z`) are converted to UTC when
    /// `scale == TimeScale.UTC` and refused with `Iso8601Error` for all other
    /// scales.
    #[staticmethod]
    #[pyo3(signature = (text, scale, options=None))]
    fn parse(
        py: Python<'_>,
        text: &str,
        scale: PyTimeScale,
        options: Option<&PyIso8601Options>,
    ) -> PyResult<Self> {
        let opts = options.map_or_else(Iso8601Options::default, |o| o.inner);
        let inner = Iso8601DateTime::parse(text, scale.into(), opts)
            .map_err(|err| iso8601_error(py, err))?;
        Ok(Self { inner })
    }

    #[getter]
    fn scale(&self) -> PyTimeScale {
        self.inner.scale.into()
    }

    #[getter]
    fn year(&self) -> i32 {
        self.inner.year
    }

    #[getter]
    fn month(&self) -> u8 {
        self.inner.month
    }

    #[getter]
    fn day(&self) -> u8 {
        self.inner.day
    }

    #[getter]
    fn hour(&self) -> u8 {
        self.inner.hour
    }

    #[getter]
    fn minute(&self) -> u8 {
        self.inner.minute
    }

    #[getter]
    fn second(&self) -> u8 {
        self.inner.second
    }

    #[getter]
    fn attosecond(&self) -> u64 {
        self.inner.attosecond
    }

    #[getter]
    fn offset_minutes(&self) -> Option<i16> {
        self.inner.offset_minutes
    }

    #[getter]
    fn was_ordinal(&self) -> bool {
        self.inner.was_ordinal
    }

    #[getter]
    fn was_end_of_day(&self) -> bool {
        self.inner.was_end_of_day
    }

    /// Return the full-precision scale-tagged [`ClockInstant`].
    #[allow(clippy::wrong_self_convention)]
    fn to_instant(&self) -> PyClockInstant {
        PyClockInstant::from_core(self.inner.to_instant())
    }

    /// One-based day of year (`1..=366`).
    fn day_of_year(&self) -> u16 {
        self.inner.day_of_year()
    }

    /// Resolve UT1/TT/TDB time scales at this civil date-time.
    #[allow(clippy::wrong_self_convention)]
    fn to_time_scales(&self) -> PyResult<PyResolvedTimeScales> {
        let scales = self
            .inner
            .to_time_scales()
            .map_err(crate::leap::coverage_error)?;
        let degradation = scales.ut1_degraded.map(crate::degrade_reason_label);
        Ok(PyResolvedTimeScales::from_core(scales, degradation))
    }

    fn __eq__(&self, other: &PyIso8601DateTime) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "Iso8601DateTime(scale=TimeScale.{}, {:04}-{:02}-{:02}T{:02}:{:02}:{:02}, attosecond={})",
            self.inner.scale.abbrev(),
            self.inner.year,
            self.inner.month,
            self.inner.day,
            self.inner.hour,
            self.inner.minute,
            self.inner.second,
            self.inner.attosecond
        )
    }
}

// ===========================================================================
// Scale-dependent GPS coordinates and split Modified Julian Date
// ===========================================================================

/// Scale-dependent continuous seconds elapsed since `1980-01-06T00:00:00`
/// split into integer `whole_s` and sub-second `frac_s` in `[0, 1)`.
#[pyclass(module = "sidereon._sidereon", name = "GpsCoordSeconds", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyGpsCoordSeconds {
    pub(crate) inner: GpsCoordSeconds,
}

#[pymethods]
impl PyGpsCoordSeconds {
    #[new]
    fn new(scale: PyTimeScale, whole_s: i64, frac_s: f64) -> PyResult<Self> {
        let inner = GpsCoordSeconds::new(scale.into(), whole_s, frac_s)
            .map_err(|err| crate::time_model_error::py_error(err, err.to_string()))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_seconds(scale: PyTimeScale, seconds: f64) -> PyResult<Self> {
        let inner = GpsCoordSeconds::from_seconds(scale.into(), seconds)
            .map_err(|err| crate::time_model_error::py_error(err, err.to_string()))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_instant(instant: &PyClockInstant) -> PyResult<Self> {
        let inner = GpsCoordSeconds::from_instant(instant.to_core())
            .map_err(|err| crate::time_model_error::py_error(err, err.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn scale(&self) -> PyTimeScale {
        self.inner.scale.into()
    }

    #[getter]
    fn whole_s(&self) -> i64 {
        self.inner.whole_s
    }

    #[getter]
    fn frac_s(&self) -> f64 {
        self.inner.frac_s
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_seconds(&self) -> f64 {
        self.inner.to_seconds()
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_instant(&self) -> PyResult<PyClockInstant> {
        self.inner
            .to_instant()
            .map(PyClockInstant::from_core)
            .map_err(|err| crate::time_model_error::py_error(err, err.to_string()))
    }

    fn __eq__(&self, other: &PyGpsCoordSeconds) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "GpsCoordSeconds(scale=TimeScale.{}, whole_s={}, frac_s={})",
            self.inner.scale.abbrev(),
            self.inner.whole_s,
            self.inner.frac_s
        )
    }
}

/// Scale-dependent continuous days elapsed since `1980-01-06T00:00:00`
/// split into integer `days` and day `fraction` in `[0, 1)`.
#[pyclass(module = "sidereon._sidereon", name = "GpsCoordDays", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyGpsCoordDays {
    pub(crate) inner: GpsCoordDays,
}

#[pymethods]
impl PyGpsCoordDays {
    #[new]
    fn new(scale: PyTimeScale, days: i64, fraction: f64) -> PyResult<Self> {
        let inner = GpsCoordDays::new(scale.into(), days, fraction)
            .map_err(|err| crate::time_model_error::py_error(err, err.to_string()))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_instant(instant: &PyClockInstant) -> PyResult<Self> {
        let inner = GpsCoordDays::from_instant(instant.to_core())
            .map_err(|err| crate::time_model_error::py_error(err, err.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn scale(&self) -> PyTimeScale {
        self.inner.scale.into()
    }

    #[getter]
    fn days(&self) -> i64 {
        self.inner.days
    }

    #[getter]
    fn fraction(&self) -> f64 {
        self.inner.fraction
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_days(&self) -> f64 {
        self.inner.to_days()
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_instant(&self) -> PyResult<PyClockInstant> {
        self.inner
            .to_instant()
            .map(PyClockInstant::from_core)
            .map_err(|err| crate::time_model_error::py_error(err, err.to_string()))
    }

    fn __eq__(&self, other: &PyGpsCoordDays) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "GpsCoordDays(scale=TimeScale.{}, days={}, fraction={})",
            self.inner.scale.abbrev(),
            self.inner.days,
            self.inner.fraction
        )
    }
}

/// Scale-dependent two-part Modified Julian Date (`MJD = JD - 2400000.5`).
#[pyclass(
    module = "sidereon._sidereon",
    name = "ModifiedJulianDateSplit",
    frozen
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyModifiedJulianDateSplit {
    pub(crate) inner: ModifiedJulianDateSplit,
}

#[pymethods]
impl PyModifiedJulianDateSplit {
    #[new]
    fn new(scale: PyTimeScale, mjd_whole: f64, fraction: f64) -> PyResult<Self> {
        let inner = ModifiedJulianDateSplit::new(scale.into(), mjd_whole, fraction)
            .map_err(|err| crate::time_model_error::py_error(err, err.to_string()))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_instant(instant: &PyClockInstant) -> PyResult<Self> {
        let inner = ModifiedJulianDateSplit::from_instant(instant.to_core())
            .map_err(|err| crate::time_model_error::py_error(err, err.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn scale(&self) -> PyTimeScale {
        self.inner.scale.into()
    }

    #[getter]
    fn mjd_whole(&self) -> f64 {
        self.inner.mjd_whole
    }

    #[getter]
    fn fraction(&self) -> f64 {
        self.inner.fraction
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_mjd(&self) -> f64 {
        self.inner.to_mjd()
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_instant(&self) -> PyResult<PyClockInstant> {
        self.inner
            .to_instant()
            .map(PyClockInstant::from_core)
            .map_err(|err| crate::time_model_error::py_error(err, err.to_string()))
    }

    fn __eq__(&self, other: &PyModifiedJulianDateSplit) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "ModifiedJulianDateSplit(scale=TimeScale.{}, mjd_whole={}, fraction={})",
            self.inner.scale.abbrev(),
            self.inner.mjd_whole,
            self.inner.fraction
        )
    }
}

// ===========================================================================
// CCSDS 301.0-B-4 Day Segmented (CDS) and Unsegmented (CUC)
// ===========================================================================

/// Reference epoch for a CCSDS Day Segmented (CDS) time code.
#[pyclass(module = "sidereon._sidereon", name = "CdsEpoch", frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyCdsEpoch {
    pub(crate) inner: CdsEpoch,
}

#[pymethods]
impl PyCdsEpoch {
    /// Standard Level 1 CCSDS epoch: `1958-01-01T00:00:00 UTC` (`MJD 36204`).
    #[staticmethod]
    fn standard_1958() -> Self {
        Self {
            inner: CdsEpoch::Standard1958,
        }
    }

    /// Level 2 agency-defined epoch at `00:00:00 UTC` of integer Modified Julian Date `mjd`.
    #[staticmethod]
    fn agency(mjd: i32) -> Self {
        Self {
            inner: CdsEpoch::Agency { mjd },
        }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            CdsEpoch::Standard1958 => "standard_1958",
            CdsEpoch::Agency { .. } => "agency",
            #[allow(unreachable_patterns)]
            _ => "agency",
        }
    }

    #[getter]
    fn mjd(&self) -> i32 {
        self.inner.mjd()
    }

    #[getter]
    fn is_agency(&self) -> bool {
        self.inner.is_agency()
    }

    fn __eq__(&self, other: &PyCdsEpoch) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            CdsEpoch::Standard1958 => "CdsEpoch.standard_1958()".to_string(),
            CdsEpoch::Agency { mjd } => format!("CdsEpoch.agency({mjd})"),
            #[allow(unreachable_patterns)]
            _ => format!("CdsEpoch.agency({})", self.inner.mjd()),
        }
    }
}

/// Day-counter width in a CCSDS CDS T-field.
#[pyclass(module = "sidereon._sidereon", name = "CdsDayWidth", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyCdsDayWidth {
    /// 16-bit unsigned big-endian day counter (`0..=65535`).
    BITS_16,
    /// 24-bit unsigned big-endian day counter (`0..=16777215`).
    BITS_24,
}

impl From<PyCdsDayWidth> for CdsDayWidth {
    fn from(value: PyCdsDayWidth) -> Self {
        match value {
            PyCdsDayWidth::BITS_16 => Self::Bits16,
            PyCdsDayWidth::BITS_24 => Self::Bits24,
        }
    }
}

impl From<CdsDayWidth> for PyCdsDayWidth {
    fn from(value: CdsDayWidth) -> Self {
        match value {
            CdsDayWidth::Bits16 => Self::BITS_16,
            CdsDayWidth::Bits24 => Self::BITS_24,
            #[allow(unreachable_patterns)]
            _ => Self::BITS_16,
        }
    }
}

#[pymethods]
impl PyCdsDayWidth {
    /// Maximum day counter value representable in this width.
    #[getter]
    fn max_days(&self) -> u32 {
        CdsDayWidth::from(*self).max_days()
    }

    /// Number of T-field octets occupied by the day segment (`2` or `3`).
    #[getter]
    fn octets(&self) -> usize {
        CdsDayWidth::from(*self).octets()
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// Sub-millisecond resolution selector for CCSDS CDS timestamps.
#[pyclass(
    module = "sidereon._sidereon",
    name = "CdsSubmillisResolution",
    eq,
    eq_int
)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyCdsSubmillisResolution {
    /// No sub-millisecond segment (millisecond resolution).
    NONE,
    /// 16-bit microsecond-of-millisecond segment (`0..=999`).
    MICROSECONDS,
    /// 32-bit picosecond-of-millisecond segment (`0..=999_999_999`).
    PICOSECONDS,
}

impl From<PyCdsSubmillisResolution> for CdsSubmillisResolution {
    fn from(value: PyCdsSubmillisResolution) -> Self {
        match value {
            PyCdsSubmillisResolution::NONE => Self::None,
            PyCdsSubmillisResolution::MICROSECONDS => Self::Microseconds,
            PyCdsSubmillisResolution::PICOSECONDS => Self::Picoseconds,
        }
    }
}

impl From<CdsSubmillisResolution> for PyCdsSubmillisResolution {
    fn from(value: CdsSubmillisResolution) -> Self {
        match value {
            CdsSubmillisResolution::None => Self::NONE,
            CdsSubmillisResolution::Microseconds => Self::MICROSECONDS,
            CdsSubmillisResolution::Picoseconds => Self::PICOSECONDS,
            #[allow(unreachable_patterns)]
            _ => Self::NONE,
        }
    }
}

#[pymethods]
impl PyCdsSubmillisResolution {
    /// Number of T-field octets occupied by the sub-millisecond segment (`0`, `2`, or `4`).
    #[getter]
    fn octets(&self) -> usize {
        CdsSubmillisResolution::from(*self).octets()
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// Sub-millisecond segment value of a CCSDS CDS timestamp.
#[pyclass(module = "sidereon._sidereon", name = "CdsSubmillis", frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyCdsSubmillis {
    pub(crate) inner: CdsSubmillis,
}

#[pymethods]
impl PyCdsSubmillis {
    /// No sub-millisecond segment.
    #[staticmethod]
    fn none() -> Self {
        Self {
            inner: CdsSubmillis::None,
        }
    }

    /// Whole microseconds within the millisecond (`0..=999`).
    #[staticmethod]
    fn microseconds(py: Python<'_>, value: i64) -> PyResult<Self> {
        let us = u16::try_from(value)
            .map_err(|_| ccsds_counter_out_of_range(py, "microseconds", i128::from(value), 999))?;
        Ok(Self {
            inner: CdsSubmillis::Microseconds(us),
        })
    }

    /// Whole picoseconds within the millisecond (`0..=999_999_999`).
    #[staticmethod]
    fn picoseconds(py: Python<'_>, value: i64) -> PyResult<Self> {
        let ps = u32::try_from(value).map_err(|_| {
            ccsds_counter_out_of_range(py, "picoseconds", i128::from(value), 999_999_999)
        })?;
        Ok(Self {
            inner: CdsSubmillis::Picoseconds(ps),
        })
    }

    #[getter]
    fn resolution(&self) -> PyCdsSubmillisResolution {
        self.inner.resolution().into()
    }

    #[getter]
    fn microseconds_value(&self) -> Option<u16> {
        match self.inner {
            CdsSubmillis::Microseconds(us) => Some(us),
            _ => None,
        }
    }

    #[getter]
    fn picoseconds_value(&self) -> Option<u32> {
        match self.inner {
            CdsSubmillis::Picoseconds(ps) => Some(ps),
            _ => None,
        }
    }

    fn __eq__(&self, other: &PyCdsSubmillis) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            CdsSubmillis::None => "CdsSubmillis.none()".to_string(),
            CdsSubmillis::Microseconds(us) => format!("CdsSubmillis.microseconds({us})"),
            CdsSubmillis::Picoseconds(ps) => format!("CdsSubmillis.picoseconds({ps})"),
            #[allow(unreachable_patterns)]
            _ => "CdsSubmillis.none()".to_string(),
        }
    }
}

/// Decoded 1-octet P-field for CCSDS Day Segmented (CDS) time.
#[pyclass(module = "sidereon._sidereon", name = "CcsdsCdsPField", frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyCcsdsCdsPField {
    pub(crate) inner: CcsdsCdsPField,
}

#[pymethods]
impl PyCcsdsCdsPField {
    #[new]
    fn new(
        agency_epoch: bool,
        day_width: PyCdsDayWidth,
        submillis_resolution: PyCdsSubmillisResolution,
    ) -> Self {
        Self {
            inner: CcsdsCdsPField::new(agency_epoch, day_width.into(), submillis_resolution.into()),
        }
    }

    #[staticmethod]
    fn from_byte(py: Python<'_>, byte: i64) -> PyResult<Self> {
        let b = parse_u8_ccsds_format(py, byte, "p_field", "must be a byte in 0..=255")?;
        let inner = CcsdsCdsPField::from_byte(b).map_err(|err| ccsds_error(py, err))?;
        Ok(Self { inner })
    }

    #[getter]
    fn agency_epoch(&self) -> bool {
        self.inner.agency_epoch
    }

    #[getter]
    fn day_width(&self) -> PyCdsDayWidth {
        self.inner.day_width.into()
    }

    #[getter]
    fn submillis_resolution(&self) -> PyCdsSubmillisResolution {
        self.inner.submillis_resolution.into()
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_byte(&self) -> u8 {
        self.inner.to_byte()
    }

    fn t_field_len(&self) -> usize {
        self.inner.t_field_len()
    }

    fn __eq__(&self, other: &PyCcsdsCdsPField) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "CcsdsCdsPField(agency_epoch={}, byte=0x{:02x})",
            self.inner.agency_epoch,
            self.inner.to_byte()
        )
    }
}

/// CCSDS 301.0-B-4 Day Segmented (CDS) UTC timestamp.
#[pyclass(module = "sidereon._sidereon", name = "CcsdsCdsTime", frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyCcsdsCdsTime {
    pub(crate) inner: CcsdsCdsTime,
}

#[pymethods]
impl PyCcsdsCdsTime {
    #[new]
    #[pyo3(signature = (epoch, day_width, days, millis_of_day, sub_millis=None))]
    fn new(
        py: Python<'_>,
        epoch: &PyCdsEpoch,
        day_width: PyCdsDayWidth,
        days: i64,
        millis_of_day: i64,
        sub_millis: Option<&PyCdsSubmillis>,
    ) -> PyResult<Self> {
        let width: CdsDayWidth = day_width.into();
        let days_u32 = u32::try_from(days).map_err(|_| {
            ccsds_counter_out_of_range(py, "days", i128::from(days), u128::from(width.max_days()))
        })?;
        let millis_u32 = u32::try_from(millis_of_day).map_err(|_| {
            ccsds_counter_out_of_range(py, "millis_of_day", i128::from(millis_of_day), 86_400_999)
        })?;
        let sub = sub_millis.map_or(CdsSubmillis::None, |s| s.inner);
        let inner = CcsdsCdsTime::new(epoch.inner, width, days_u32, millis_u32, sub)
            .map_err(|err| ccsds_error(py, err))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_instant(
        py: Python<'_>,
        instant: &PyClockInstant,
        epoch: &PyCdsEpoch,
        day_width: PyCdsDayWidth,
        resolution: PyCdsSubmillisResolution,
    ) -> PyResult<Self> {
        let inner = CcsdsCdsTime::from_instant(
            instant.to_core(),
            epoch.inner,
            day_width.into(),
            resolution.into(),
        )
        .map_err(|err| ccsds_error(py, err))?;
        Ok(Self { inner })
    }

    #[getter]
    fn epoch(&self) -> PyCdsEpoch {
        PyCdsEpoch {
            inner: self.inner.epoch,
        }
    }

    #[getter]
    fn day_width(&self) -> PyCdsDayWidth {
        self.inner.day_width.into()
    }

    #[getter]
    fn days(&self) -> u32 {
        self.inner.days
    }

    #[getter]
    fn millis_of_day(&self) -> u32 {
        self.inner.millis_of_day
    }

    #[getter]
    fn sub_millis(&self) -> PyCdsSubmillis {
        PyCdsSubmillis {
            inner: self.inner.sub_millis,
        }
    }

    #[getter]
    fn epoch_mjd(&self) -> i32 {
        self.inner.epoch_mjd()
    }

    fn p_field(&self) -> PyCcsdsCdsPField {
        PyCcsdsCdsPField {
            inner: self.inner.p_field(),
        }
    }

    fn p_field_byte(&self) -> u8 {
        self.inner.p_field_byte()
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_instant(&self, py: Python<'_>) -> PyResult<PyClockInstant> {
        self.inner
            .to_instant()
            .map(PyClockInstant::from_core)
            .map_err(|err| ccsds_error(py, err))
    }

    fn __eq__(&self, other: &PyCcsdsCdsTime) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "CcsdsCdsTime(epoch={}, days={}, millis_of_day={}, sub_millis={})",
            self.epoch().__repr__(),
            self.inner.days,
            self.inner.millis_of_day,
            self.sub_millis().__repr__()
        )
    }
}

/// Reference epoch and continuous scale for a CCSDS Unsegmented (CUC) time code.
#[pyclass(module = "sidereon._sidereon", name = "CucEpoch", frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyCucEpoch {
    pub(crate) inner: CucEpoch,
}

#[pymethods]
impl PyCucEpoch {
    /// Standard Level 1 CCSDS epoch: `1958-01-01T00:00:00 TAI` (`MJD 36204`).
    #[staticmethod]
    fn standard_1958_tai() -> Self {
        Self {
            inner: CucEpoch::Standard1958Tai,
        }
    }

    /// Level 2 agency-defined epoch at `00:00:00` of `epoch_mjd` in a continuous `scale`.
    #[staticmethod]
    fn agency(scale: PyTimeScale, epoch_mjd: i32) -> Self {
        Self {
            inner: CucEpoch::Agency {
                scale: scale.into(),
                epoch_mjd,
            },
        }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            CucEpoch::Standard1958Tai => "standard_1958_tai",
            CucEpoch::Agency { .. } => "agency",
            #[allow(unreachable_patterns)]
            _ => "agency",
        }
    }

    #[getter]
    fn scale(&self) -> PyTimeScale {
        self.inner.scale().into()
    }

    #[getter]
    fn epoch_mjd(&self) -> i32 {
        self.inner.epoch_mjd()
    }

    #[getter]
    fn is_agency(&self) -> bool {
        self.inner.is_agency()
    }

    fn __eq__(&self, other: &PyCucEpoch) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            CucEpoch::Standard1958Tai => "CucEpoch.standard_1958_tai()".to_string(),
            CucEpoch::Agency { scale, epoch_mjd } => {
                format!("CucEpoch.agency(TimeScale.{}, {epoch_mjd})", scale.abbrev())
            }
            #[allow(unreachable_patterns)]
            _ => format!(
                "CucEpoch.agency(TimeScale.{}, {})",
                self.inner.scale().abbrev(),
                self.inner.epoch_mjd()
            ),
        }
    }
}

/// Decoded 1- or 2-octet P-field for CCSDS Unsegmented (CUC) time.
#[pyclass(module = "sidereon._sidereon", name = "CcsdsCucPField", frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyCcsdsCucPField {
    pub(crate) inner: CcsdsCucPField,
}

#[pymethods]
impl PyCcsdsCucPField {
    #[new]
    #[pyo3(signature = (agency_epoch, coarse_octets, fine_octets, *, agency_reserved_bits=0))]
    fn new(
        py: Python<'_>,
        agency_epoch: bool,
        coarse_octets: i64,
        fine_octets: i64,
        agency_reserved_bits: i64,
    ) -> PyResult<Self> {
        let coarse = parse_u8_ccsds_format(py, coarse_octets, "coarse_octets", "must be in 1..=7")?;
        let fine = parse_u8_ccsds_format(py, fine_octets, "fine_octets", "must be in 0..=10")?;
        let reserved = parse_u8_ccsds_format(
            py,
            agency_reserved_bits,
            "agency_reserved_bits",
            "must be in 0..=3",
        )?;
        let mut inner =
            CcsdsCucPField::new(agency_epoch, coarse, fine).map_err(|err| ccsds_error(py, err))?;
        inner.agency_reserved_bits = reserved;
        inner.to_bytes().map_err(|err| ccsds_error(py, err))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_bytes(py: Python<'_>, data: &[u8]) -> PyResult<(Self, usize)> {
        let (inner, len) = CcsdsCucPField::from_bytes(data).map_err(|err| ccsds_error(py, err))?;
        Ok((Self { inner }, len))
    }

    #[getter]
    fn agency_epoch(&self) -> bool {
        self.inner.agency_epoch
    }

    #[getter]
    fn coarse_octets(&self) -> u8 {
        self.inner.coarse_octets
    }

    #[getter]
    fn fine_octets(&self) -> u8 {
        self.inner.fine_octets
    }

    #[getter]
    fn agency_reserved_bits(&self) -> u8 {
        self.inner.agency_reserved_bits
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.to_bytes().map_err(|err| ccsds_error(py, err))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn t_field_len(&self) -> usize {
        self.inner.t_field_len()
    }

    fn __eq__(&self, other: &PyCcsdsCucPField) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "CcsdsCucPField(agency_epoch={}, coarse_octets={}, fine_octets={}, agency_reserved_bits={})",
            self.inner.agency_epoch,
            self.inner.coarse_octets,
            self.inner.fine_octets,
            self.inner.agency_reserved_bits
        )
    }
}

/// CCSDS 301.0-B-4 Unsegmented (CUC) binary timestamp.
#[pyclass(module = "sidereon._sidereon", name = "CcsdsCucTime", frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyCcsdsCucTime {
    pub(crate) inner: CcsdsCucTime,
}

#[pymethods]
impl PyCcsdsCucTime {
    #[new]
    #[pyo3(signature = (epoch, coarse_octets, fine_octets, coarse_seconds, fine_fraction=0))]
    fn new(
        py: Python<'_>,
        epoch: &PyCucEpoch,
        coarse_octets: i64,
        fine_octets: i64,
        coarse_seconds: i128,
        fine_fraction: i128,
    ) -> PyResult<Self> {
        let coarse = parse_u8_ccsds_format(py, coarse_octets, "coarse_octets", "must be in 1..=7")?;
        let fine = parse_u8_ccsds_format(py, fine_octets, "fine_octets", "must be in 0..=10")?;
        let max_coarse = if (1..=7).contains(&coarse) {
            (1_u128 << (u32::from(coarse) * 8)) - 1
        } else {
            u128::from(u64::MAX)
        };
        let coarse_u64 = u64::try_from(coarse_seconds).map_err(|_| {
            ccsds_counter_out_of_range(py, "coarse_seconds", coarse_seconds, max_coarse)
        })?;
        let max_fine = if fine == 0 {
            0
        } else if fine <= 10 {
            (1_u128 << (u32::from(fine) * 8)) - 1
        } else {
            u128::MAX
        };
        let fine_u128 = u128::try_from(fine_fraction).map_err(|_| {
            ccsds_counter_out_of_range(py, "fine_fraction", fine_fraction, max_fine)
        })?;
        let inner = CcsdsCucTime::new(epoch.inner, coarse, fine, coarse_u64, fine_u128)
            .map_err(|err| ccsds_error(py, err))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_instant(
        py: Python<'_>,
        instant: &PyClockInstant,
        epoch: &PyCucEpoch,
        coarse_octets: i64,
        fine_octets: i64,
    ) -> PyResult<Self> {
        let coarse = parse_u8_ccsds_format(py, coarse_octets, "coarse_octets", "must be in 1..=7")?;
        let fine = parse_u8_ccsds_format(py, fine_octets, "fine_octets", "must be in 0..=10")?;
        let inner = CcsdsCucTime::from_instant(instant.to_core(), epoch.inner, coarse, fine)
            .map_err(|err| ccsds_error(py, err))?;
        Ok(Self { inner })
    }

    #[getter]
    fn epoch(&self) -> PyCucEpoch {
        PyCucEpoch {
            inner: self.inner.epoch,
        }
    }

    #[getter]
    fn coarse_octets(&self) -> u8 {
        self.inner.coarse_octets
    }

    #[getter]
    fn fine_octets(&self) -> u8 {
        self.inner.fine_octets
    }

    #[getter]
    fn coarse_seconds(&self) -> u64 {
        self.inner.coarse_seconds
    }

    #[getter]
    fn fine_fraction(&self) -> u128 {
        self.inner.fine_fraction
    }

    fn p_field(&self, py: Python<'_>) -> PyResult<PyCcsdsCucPField> {
        let inner = self.inner.p_field().map_err(|err| ccsds_error(py, err))?;
        Ok(PyCcsdsCucPField { inner })
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_instant(&self, py: Python<'_>) -> PyResult<PyClockInstant> {
        self.inner
            .to_instant()
            .map(PyClockInstant::from_core)
            .map_err(|err| ccsds_error(py, err))
    }

    fn __eq__(&self, other: &PyCcsdsCucTime) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "CcsdsCucTime(epoch={}, coarse_octets={}, fine_octets={}, coarse_seconds={}, fine_fraction={})",
            self.epoch().__repr__(),
            self.inner.coarse_octets,
            self.inner.fine_octets,
            self.inner.coarse_seconds,
            self.inner.fine_fraction
        )
    }
}

/// Decode a CCSDS 301.0-B-4 Day Segmented (CDS) binary time code.
#[pyfunction]
#[pyo3(signature = (data, implicit_p_field=None, agency_epoch_mjd=None))]
fn decode_ccsds_cds(
    py: Python<'_>,
    data: &[u8],
    implicit_p_field: Option<i64>,
    agency_epoch_mjd: Option<i32>,
) -> PyResult<PyCcsdsCdsTime> {
    let implicit = implicit_p_field
        .map(|b| parse_u8_ccsds_format(py, b, "implicit_p_field", "must be a byte in 0..=255"))
        .transpose()?;
    let inner = core_decode_ccsds_cds(data, implicit, agency_epoch_mjd)
        .map_err(|err| ccsds_error(py, err))?;
    Ok(PyCcsdsCdsTime { inner })
}

/// Encode a CCSDS 301.0-B-4 Day Segmented (CDS) time code into big-endian bytes.
#[pyfunction]
#[pyo3(signature = (time, include_p_field=true))]
fn encode_ccsds_cds<'py>(
    py: Python<'py>,
    time: &PyCcsdsCdsTime,
    include_p_field: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes =
        core_encode_ccsds_cds(time.inner, include_p_field).map_err(|err| ccsds_error(py, err))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Decode a CCSDS 301.0-B-4 Unsegmented (CUC) binary time code.
#[pyfunction]
#[pyo3(signature = (data, implicit_p_field=None, agency_epoch=None))]
fn decode_ccsds_cuc(
    py: Python<'_>,
    data: &[u8],
    implicit_p_field: Option<&PyCcsdsCucPField>,
    agency_epoch: Option<(PyTimeScale, i32)>,
) -> PyResult<PyCcsdsCucTime> {
    let agency: Option<(TimeScale, i32)> = agency_epoch.map(|(scale, mjd)| (scale.into(), mjd));
    let inner = core_decode_ccsds_cuc(data, implicit_p_field.map(|p| p.inner), agency)
        .map_err(|err| ccsds_error(py, err))?;
    Ok(PyCcsdsCucTime { inner })
}

/// Encode a CCSDS 301.0-B-4 Unsegmented (CUC) time code into big-endian bytes.
#[pyfunction]
#[pyo3(signature = (time, include_p_field=true))]
fn encode_ccsds_cuc<'py>(
    py: Python<'py>,
    time: &PyCcsdsCucTime,
    include_p_field: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes =
        core_encode_ccsds_cuc(time.inner, include_p_field).map_err(|err| ccsds_error(py, err))?;
    Ok(PyBytes::new(py, &bytes))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let iso_err = py.get_type::<Iso8601Error>();
    iso_err.setattr("position", py.None())?;
    iso_err.setattr("detail", py.None())?;
    m.add("Iso8601Error", &iso_err)?;

    let ccsds_err = py.get_type::<CcsdsTimeError>();
    ccsds_err.setattr("detail", py.None())?;
    m.add("CcsdsTimeError", &ccsds_err)?;

    m.add(
        "ISO8601_GUARANTEED_FRACTIONAL_DIGITS",
        ISO8601_GUARANTEED_FRACTIONAL_DIGITS,
    )?;
    m.add(
        "ISO8601_LEAP_SECOND_GUARANTEED_FRACTIONAL_DIGITS",
        ISO8601_LEAP_SECOND_GUARANTEED_FRACTIONAL_DIGITS,
    )?;
    m.add(
        "ISO8601_MAX_FIXED_FRACTIONAL_DIGITS",
        ISO8601_MAX_FIXED_FRACTIONAL_DIGITS,
    )?;
    m.add("GPS_EPOCH_JD", GPS_EPOCH_JD)?;
    m.add("GPS_EPOCH_MJD", GPS_EPOCH_MJD)?;
    m.add("GPS_EPOCH_JDN", GPS_EPOCH_JDN)?;
    m.add("CCSDS_EPOCH_MJD", CCSDS_EPOCH_MJD)?;
    m.add("CCSDS_EPOCH_JD", CCSDS_EPOCH_JD)?;
    m.add("CCSDS_AGENCY_1950_EPOCH_MJD", CCSDS_AGENCY_1950_EPOCH_MJD)?;

    m.add_class::<PyIso8601Options>()?;
    m.add_class::<PyIso8601DateFormat>()?;
    m.add_class::<PyIso8601Separator>()?;
    m.add_class::<PyIso8601UtcSuffix>()?;
    m.add_class::<PyIso8601Precision>()?;
    m.add_class::<PyIso8601FormatOptions>()?;
    m.add_class::<PyIso8601DateTime>()?;
    m.add_class::<PyGpsCoordSeconds>()?;
    m.add_class::<PyGpsCoordDays>()?;
    m.add_class::<PyModifiedJulianDateSplit>()?;
    m.add_class::<PyCdsEpoch>()?;
    m.add_class::<PyCdsDayWidth>()?;
    m.add_class::<PyCdsSubmillisResolution>()?;
    m.add_class::<PyCdsSubmillis>()?;
    m.add_class::<PyCcsdsCdsPField>()?;
    m.add_class::<PyCcsdsCdsTime>()?;
    m.add_class::<PyCucEpoch>()?;
    m.add_class::<PyCcsdsCucPField>()?;
    m.add_class::<PyCcsdsCucTime>()?;
    m.add_function(wrap_pyfunction!(decode_ccsds_cds, m)?)?;
    m.add_function(wrap_pyfunction!(encode_ccsds_cds, m)?)?;
    m.add_function(wrap_pyfunction!(decode_ccsds_cuc, m)?)?;
    m.add_function(wrap_pyfunction!(encode_ccsds_cuc, m)?)?;
    Ok(())
}
