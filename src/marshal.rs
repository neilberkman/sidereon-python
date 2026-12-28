//! Shared PyO3/numpy marshalling helpers for the Python binding.

use numpy::ndarray::{Array2, Array3};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pyclass::PyClass;
use pyo3::types::PyAny;

use sidereon::passes::UtcInstant;
use sidereon_core::astro::covariance::{Covariance6, Covariance6Error};
use sidereon_core::astro::time::TimeScales;
use sidereon_core::GnssSystem;

/// A pair of 1-D `f64` numpy arrays returned across the FFI boundary, e.g. the
/// two state vectors produced by a Lambert or Gauss IOD solve.
pub(crate) type ArrayPairF64<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

/// GNSS constellation identifier shared across the RINEX and observable bindings.
#[pyclass(module = "sidereon._sidereon", name = "GnssSystem", eq, eq_int, frozen)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[allow(clippy::upper_case_acronyms)]
pub enum PyGnssSystem {
    /// GPS, RINEX letter `G`.
    GPS,
    /// GLONASS, RINEX letter `R`.
    GLONASS,
    /// Galileo, RINEX letter `E`.
    GALILEO,
    /// BeiDou, RINEX letter `C`.
    BEIDOU,
    /// QZSS, RINEX letter `J`.
    QZSS,
    /// NavIC, RINEX letter `I`.
    NAVIC,
    /// SBAS, RINEX letter `S`.
    SBAS,
}

impl From<GnssSystem> for PyGnssSystem {
    fn from(system: GnssSystem) -> Self {
        match system {
            GnssSystem::Gps => Self::GPS,
            GnssSystem::Glonass => Self::GLONASS,
            GnssSystem::Galileo => Self::GALILEO,
            GnssSystem::BeiDou => Self::BEIDOU,
            GnssSystem::Qzss => Self::QZSS,
            GnssSystem::Navic => Self::NAVIC,
            GnssSystem::Sbas => Self::SBAS,
        }
    }
}

impl From<PyGnssSystem> for GnssSystem {
    fn from(system: PyGnssSystem) -> Self {
        match system {
            PyGnssSystem::GPS => GnssSystem::Gps,
            PyGnssSystem::GLONASS => GnssSystem::Glonass,
            PyGnssSystem::GALILEO => GnssSystem::Galileo,
            PyGnssSystem::BEIDOU => GnssSystem::BeiDou,
            PyGnssSystem::QZSS => GnssSystem::Qzss,
            PyGnssSystem::NAVIC => GnssSystem::Navic,
            PyGnssSystem::SBAS => GnssSystem::Sbas,
        }
    }
}

#[pymethods]
impl PyGnssSystem {
    /// Canonical RINEX one-letter system identifier.
    #[getter]
    pub fn letter(&self) -> char {
        GnssSystem::from(*self).letter()
    }

    /// Stable display name for the constellation.
    #[getter]
    pub fn label(&self) -> &'static str {
        GnssSystem::from(*self).as_str()
    }

    fn __repr__(&self) -> &'static str {
        match self {
            Self::GPS => "GnssSystem.GPS",
            Self::GLONASS => "GnssSystem.GLONASS",
            Self::GALILEO => "GnssSystem.GALILEO",
            Self::BEIDOU => "GnssSystem.BEIDOU",
            Self::QZSS => "GnssSystem.QZSS",
            Self::NAVIC => "GnssSystem.NAVIC",
            Self::SBAS => "GnssSystem.SBAS",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

#[derive(Clone, Copy)]
pub(crate) enum EmptyPolicy {
    /// Accept empty arrays for pure map/sample APIs where the core naturally
    /// returns an empty result with the same outer shape.
    Allow,
    /// Reject empty arrays for APIs that need at least one sample, query, or
    /// interval endpoint to define the requested operation.
    Reject,
}

impl EmptyPolicy {
    fn rejects(self) -> bool {
        matches!(self, Self::Reject)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum FinitePolicy {
    AllowNonFinite,
    RequireFinite,
}

impl FinitePolicy {
    fn requires(self) -> bool {
        matches!(self, Self::RequireFinite)
    }
}

/// Refuse the options that differ from their default where nothing reads them.
pub(crate) fn check_applies(condition: &str, given: &[(&str, bool)]) -> PyResult<()> {
    match given.iter().find(|(_, given)| *given) {
        Some((name, _)) => Err(PyValueError::new_err(format!(
            "{name} applies only with {condition}"
        ))),
        None => Ok(()),
    }
}

/// Refuse the first given name: it belongs to a switch that the caller left out
/// and that is off then, so nothing would use it.
pub(crate) fn check_switch_stated(
    switch: &str,
    owner: &str,
    given: &[(&str, bool)],
) -> PyResult<()> {
    match given.iter().find(|(_, given)| *given) {
        Some((name, _)) => Err(PyValueError::new_err(format!(
            "{name} is not used: {switch}{owner} is not stated and is off then; state \
             {switch}=True to apply {name} or {switch}=False to keep it unused"
        ))),
        None => Ok(()),
    }
}

pub(crate) fn option_py_or_default<T, U>(
    py: Python<'_>,
    value: Option<&Py<T>>,
    inner: impl FnOnce(&T) -> U,
    default: impl FnOnce() -> U,
) -> U
where
    T: PyClass,
{
    value
        .map(|value| {
            let borrowed = value.borrow(py);
            inner(&*borrowed)
        })
        .unwrap_or_else(default)
}

pub(crate) fn fixed_array<const N: usize>(
    name: &str,
    values: &PyReadonlyArray1<'_, f64>,
    finite: FinitePolicy,
) -> PyResult<[f64; N]> {
    if values.len() != N {
        return Err(PyValueError::new_err(format!(
            "{name} must be a length-{N} numeric vector ({N},)"
        )));
    }

    let aligned = aligned_f64_copy(values)?;
    let values = aligned.as_ref().unwrap_or(values);
    let mut out = [0.0; N];
    for (index, value) in values.as_array().iter().copied().enumerate() {
        out[index] = value;
    }
    validate_fixed_array(name, out, finite)
}

pub(crate) fn aligned_f64_copy<'py>(
    values: &PyReadonlyArray1<'py, f64>,
) -> PyResult<Option<PyReadonlyArray1<'py, f64>>> {
    // NumPy handles byte strides and unaligned addresses when copying.
    if values.data().is_aligned() && values.strides()[0] % std::mem::size_of::<f64>() as isize == 0
    {
        Ok(None)
    } else {
        Ok(Some(values.cast::<f64>(true)?.readonly()))
    }
}

pub(crate) fn fixed_array_from_any<const N: usize>(
    name: &str,
    values: &Bound<'_, PyAny>,
    finite: FinitePolicy,
) -> PyResult<[f64; N]> {
    if let Ok(array) = values.extract::<PyReadonlyArray1<'_, f64>>() {
        return fixed_array(name, &array, finite);
    }

    if let Ok(array) = values.extract::<[f64; N]>() {
        return validate_fixed_array(name, array, finite);
    }

    let vec = values.extract::<Vec<f64>>().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a length-{N} numeric vector ({N},)"))
    })?;
    let array: [f64; N] = vec.try_into().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a length-{N} numeric vector ({N},)"))
    })?;
    validate_fixed_array(name, array, finite)
}

fn validate_fixed_array<const N: usize>(
    name: &str,
    array: [f64; N],
    finite: FinitePolicy,
) -> PyResult<[f64; N]> {
    if finite.requires() {
        for (index, value) in array.iter().copied().enumerate() {
            if !value.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "{name}[{index}] must be finite"
                )));
            }
        }
    }
    Ok(array)
}

pub(crate) fn rows3_from_array(
    name: &str,
    arr: &PyReadonlyArray2<'_, f64>,
    empty: EmptyPolicy,
    finite: FinitePolicy,
) -> PyResult<Vec<[f64; 3]>> {
    let view = arr.as_array();
    if empty.rejects() && view.nrows() == 0 {
        return Err(PyValueError::new_err(format!("{name} array is empty")));
    }
    if view.ncols() != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (n, 3), got (_, {})",
            view.ncols()
        )));
    }

    let mut rows = Vec::with_capacity(view.nrows());
    for (row_index, row) in view.outer_iter().enumerate() {
        let value = [row[0], row[1], row[2]];
        if finite.requires() && !value.iter().all(|x| x.is_finite()) {
            return Err(PyValueError::new_err(format!(
                "{name}[{row_index}] must contain only finite values"
            )));
        }
        rows.push(value);
    }
    Ok(rows)
}

pub(crate) fn matrix3_from_array(
    values: &PyReadonlyArray2<'_, f64>,
    name: &str,
    finite: FinitePolicy,
) -> PyResult<[[f64; 3]; 3]> {
    let view = values.as_array();
    if view.shape() != [3, 3] {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (3, 3)"
        )));
    }

    let matrix = [
        [view[[0, 0]], view[[0, 1]], view[[0, 2]]],
        [view[[1, 0]], view[[1, 1]], view[[1, 2]]],
        [view[[2, 0]], view[[2, 1]], view[[2, 2]]],
    ];
    if finite.requires() && matrix.iter().flatten().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "{name} must contain only finite values"
        )));
    }
    Ok(matrix)
}

/// Stable hash of a value's canonical `Debug` form, so a value object that
/// defines structural `__eq__` can also define `__hash__` (equal values hash
/// equal) and stay usable as a set member or dict key.
/// The variant name of a value's `Debug` form in snake case, such as
/// `code_not_positive` for `CodeNotPositive` or `missing_record` for
/// `MissingRecord("END OF HEADER")`. Labels for variants a newer core adds to a
/// `#[non_exhaustive]` enum come from here, so a new variant keeps its name.
pub(crate) fn debug_variant_snake<T: std::fmt::Debug>(value: &T) -> String {
    let text = format!("{value:?}");
    let name: String = text
        .chars()
        .take_while(|ch| ch.is_ascii_alphanumeric() || *ch == '_')
        .collect();
    let mut out = String::with_capacity(name.len() + 4);
    let chars: Vec<char> = name.chars().collect();
    for (index, ch) in chars.iter().enumerate() {
        if ch.is_ascii_uppercase() {
            let prev = index.checked_sub(1).map(|i| chars[i]);
            let next = chars.get(index + 1);
            let boundary = match prev {
                Some(p) if p.is_ascii_lowercase() || p.is_ascii_digit() => true,
                Some(p) if p.is_ascii_uppercase() => next.is_some_and(|n| n.is_ascii_lowercase()),
                _ => false,
            };
            if boundary {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(*ch);
        }
    }
    out
}

/// [`debug_variant_snake`] in upper case, for labels spelled `MISSING_RECORD`.
pub(crate) fn debug_variant_upper<T: std::fmt::Debug>(value: &T) -> String {
    debug_variant_snake(value).to_ascii_uppercase()
}

/// Hash value fields with an explicit type and field layout. Floating-point
/// zero is canonicalized only in the hash input, matching `f64::PartialEq`;
/// the value held by the caller is never modified.
pub(crate) struct EqualityHasher(std::collections::hash_map::DefaultHasher);

impl EqualityHasher {
    pub(crate) fn new() -> Self {
        Self(std::collections::hash_map::DefaultHasher::new())
    }

    pub(crate) fn begin(&mut self, type_name: &'static str) {
        use std::hash::Hash;
        "struct".hash(&mut self.0);
        type_name.hash(&mut self.0);
    }

    pub(crate) fn field<T: std::hash::Hash + ?Sized>(&mut self, name: &'static str, value: &T) {
        use std::hash::Hash;
        "field".hash(&mut self.0);
        name.hash(&mut self.0);
        value.hash(&mut self.0);
    }

    fn normalized_float_bits(value: f64) -> u64 {
        if value == 0.0 {
            0.0f64.to_bits()
        } else {
            value.to_bits()
        }
    }

    pub(crate) fn float_field(&mut self, name: &'static str, value: f64) {
        self.field(name, &"f64");
        self.field("f64 bits", &Self::normalized_float_bits(value));
    }

    pub(crate) fn float_array<const N: usize>(&mut self, name: &'static str, values: &[f64; N]) {
        self.field(name, &"[f64]");
        self.field("array length", &N);
        for value in values {
            self.field("f64 bits", &Self::normalized_float_bits(*value));
        }
    }

    pub(crate) fn optional_float_field(&mut self, name: &'static str, value: Option<f64>) {
        self.field(name, &"Option<f64>");
        match value {
            Some(value) => {
                self.field("present", &true);
                self.field("f64 bits", &Self::normalized_float_bits(value));
            }
            None => self.field("present", &false),
        }
    }

    pub(crate) fn finish(self) -> u64 {
        use std::hash::Hasher;
        self.0.finish()
    }
}

/// Read a `(6, 6)` numpy array into a row-major `6x6` matrix, the layout the
/// core's [`Covariance6`] uses for a state `[r_x, r_y, r_z, v_x, v_y, v_z]`.
pub(crate) fn matrix6_from_array(
    values: &PyReadonlyArray2<'_, f64>,
    name: &str,
    finite: FinitePolicy,
) -> PyResult<[[f64; 6]; 6]> {
    let view = values.as_array();
    if view.shape() != [6, 6] {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (6, 6)"
        )));
    }

    let mut matrix = [[0.0_f64; 6]; 6];
    for (row_index, row) in matrix.iter_mut().enumerate() {
        for (col_index, cell) in row.iter_mut().enumerate() {
            let value = view[[row_index, col_index]];
            if finite.requires() && !value.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "{name} must contain only finite values"
                )));
            }
            *cell = value;
        }
    }
    Ok(matrix)
}

/// Validate a `(6, 6)` numpy array into a typed core [`Covariance6`], mapping the
/// core's symmetry / positive-semidefinite rejection to `ValueError`.
pub(crate) fn covariance6_from_array(
    values: &PyReadonlyArray2<'_, f64>,
    name: &str,
) -> PyResult<Covariance6> {
    let matrix = matrix6_from_array(values, name, FinitePolicy::RequireFinite)?;
    Covariance6::try_from_matrix(matrix).map_err(|err| covariance6_error(name, err))
}

/// Map a [`Covariance6Error`] refusal of the covariance named `name` into a
/// `ValueError` stating why.
pub(crate) fn covariance6_error(name: &str, err: Covariance6Error) -> PyErr {
    let reason = match err {
        Covariance6Error::NonFinite => "contains a non-finite entry",
        Covariance6Error::Asymmetric => "is not symmetric",
        Covariance6Error::NotPositiveSemidefinite => "is not positive semidefinite",
        Covariance6Error::NotFactorizable => "is not factorable",
        Covariance6Error::InvalidInterpolationParameter => "has an invalid interpolation parameter",
    };
    PyValueError::new_err(format!("{name} {reason}"))
}

/// Pack a typed core [`Covariance6`] into a `(6, 6)` numpy `float64` array.
pub(crate) fn covariance6_to_array<'py>(
    py: Python<'py>,
    covariance: &Covariance6,
) -> Bound<'py, PyArray2<f64>> {
    rows_to_array(py, covariance.as_matrix())
}

pub(crate) fn unix_microseconds_slice<'a>(
    epochs_unix_us: &'a PyReadonlyArray1<'_, i64>,
    empty: EmptyPolicy,
) -> PyResult<&'a [i64]> {
    let micros = epochs_unix_us
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    if empty.rejects() && micros.is_empty() {
        return Err(PyValueError::new_err("epochs array is empty"));
    }
    Ok(micros)
}

pub(crate) fn time_scales_from_unix_micros(
    epochs_unix_us: &PyReadonlyArray1<'_, i64>,
    empty: EmptyPolicy,
) -> PyResult<Vec<TimeScales>> {
    let micros = unix_microseconds_slice(epochs_unix_us, empty)?;
    micros
        .iter()
        .map(|&us| {
            UtcInstant::from_unix_microseconds(us)
                .try_time_scales()
                .ok_or_else(|| {
                    PyValueError::new_err("invalid frame transform datetime: invalid UTC instant")
                })
        })
        .collect()
}

pub(crate) fn instants_from_unix_micros(
    epochs_unix_us: &PyReadonlyArray1<'_, i64>,
    empty: EmptyPolicy,
) -> PyResult<Vec<UtcInstant>> {
    let micros = unix_microseconds_slice(epochs_unix_us, empty)?;
    Ok(micros
        .iter()
        .map(|&us| UtcInstant::from_unix_microseconds(us))
        .collect())
}

pub(crate) fn rows_to_array<'py, const N: usize>(
    py: Python<'py>,
    rows: &[[f64; N]],
) -> Bound<'py, PyArray2<f64>> {
    let mut array = Array2::<f64>::zeros((rows.len(), N));
    for (row_index, row) in rows.iter().enumerate() {
        for (col_index, value) in row.iter().enumerate() {
            array[[row_index, col_index]] = *value;
        }
    }
    PyArray2::from_owned_array(py, array)
}

/// Pack per-row `[x, y, z]` triples into an `(n, 3)` numpy `float64` array.
pub(crate) fn rows3_to_array<'py>(py: Python<'py>, rows: &[[f64; 3]]) -> Bound<'py, PyArray2<f64>> {
    rows_to_array(py, rows)
}

/// Pack per-row six-state vectors into an `(n, 6)` numpy `float64` array.
pub(crate) fn rows6_to_array<'py>(py: Python<'py>, rows: &[[f64; 6]]) -> Bound<'py, PyArray2<f64>> {
    rows_to_array(py, rows)
}

pub(crate) fn mat3_to_array<'py>(
    py: Python<'py>,
    matrix: &[[f64; 3]; 3],
) -> Bound<'py, PyArray2<f64>> {
    rows_to_array(py, matrix)
}

pub(crate) fn vec3_rows_to_array3<'py>(
    py: Python<'py>,
    rows: &[Vec<[f64; 3]>],
    n_epochs: usize,
) -> Bound<'py, PyArray3<f64>> {
    let n_sats = rows.len();
    debug_assert!(rows.iter().all(|arc| arc.len() == n_epochs));
    let mut array = Array3::<f64>::zeros((n_sats, n_epochs, 3));
    for (sat_idx, arc) in rows.iter().enumerate() {
        for (epoch_idx, value) in arc.iter().enumerate() {
            array[[sat_idx, epoch_idx, 0]] = value[0];
            array[[sat_idx, epoch_idx, 1]] = value[1];
            array[[sat_idx, epoch_idx, 2]] = value[2];
        }
    }
    array.into_pyarray(py)
}

pub(crate) fn scalar_rows_to_array2<'py>(
    py: Python<'py>,
    rows: &[Vec<f64>],
    n_epochs: usize,
) -> Bound<'py, PyArray2<f64>> {
    let n_sats = rows.len();
    debug_assert!(rows.iter().all(|arc| arc.len() == n_epochs));
    let mut array = Array2::<f64>::zeros((n_sats, n_epochs));
    for (sat_idx, arc) in rows.iter().enumerate() {
        for (epoch_idx, value) in arc.iter().enumerate() {
            array[[sat_idx, epoch_idx]] = *value;
        }
    }
    array.into_pyarray(py)
}
