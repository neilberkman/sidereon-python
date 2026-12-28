//! Bodies binding: analytic Sun and Moon positions over an epoch grid.
//!
//! Marshals a unix-microsecond UTC epoch array into the core's analytic
//! ephemerides ([`sidereon_core::astro::bodies`]) and packages the per-epoch
//! Sun/Moon vectors as numpy `(n, 3)` arrays. No modeling lives here: each epoch's
//! precise time scales come from the [`UtcInstant::try_time_scales`]
//! path and the positions are exactly `sun_moon_eci_at` / `sun_moon_ecef`, so the
//! numbers are bit-identical to what `sidereon-core` produces. The per-epoch loop
//! runs inside Rust, so the call crosses the FFI boundary once.

use numpy::{PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::astro::bodies::{self as core_bodies, SunMoon, SunMoonError};
use sidereon_core::astro::frames::transforms::FrameTransformError;
use sidereon_core::astro::time::Validated;

use crate::eop::PyTimeTables;
use crate::frame_rotations::{at_epochs, epoch_scales, poles};
use crate::marshal::rows3_to_array;
use crate::PyValidityMode;

/// A batch of Sun and Moon positions, one per epoch: `sun` and `moon` as numpy
/// `float64` arrays of shape `(n, 3)`, in **metres**.
///
/// The frame (geocentric ECI, mean equator and equinox of date, vs Earth-fixed
/// ITRS/ECEF) is fixed by which function produced this object: [`sun_moon_eci`]
/// or [`sun_moon_ecef`].
#[pyclass(module = "sidereon._sidereon", name = "SunMoon")]
pub struct PySunMoon {
    sun: Vec<[f64; 3]>,
    moon: Vec<[f64; 3]>,
    frame: &'static str,
    ut1_degraded: Option<&'static str>,
}

#[pymethods]
impl PySunMoon {
    /// Sun positions as a numpy `(n, 3)` array, metres, in this object's frame.
    #[getter]
    fn sun<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.sun)
    }

    /// Moon positions as a numpy `(n, 3)` array, metres, in this object's frame.
    #[getter]
    fn moon<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows3_to_array(py, &self.moon)
    }

    /// `"before_coverage"` or `"after_coverage"` if an epoch lies outside the UT1 table and
    /// `validity` let it through, otherwise `None`. `None` in the ECI frame.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.ut1_degraded
    }

    /// Number of epochs in the batch.
    #[getter]
    fn epoch_count(&self) -> usize {
        self.sun.len()
    }

    fn __len__(&self) -> usize {
        self.sun.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "SunMoon(frame='{}', epoch_count={})",
            self.frame,
            self.sun.len()
        )
    }
}

/// `Ut1OutsideCoverageError` for an epoch outside the UT1 table, `ValueError` for a value
/// that the ephemeris refuses.
pub(crate) fn sun_moon_value_error(error: SunMoonError) -> PyErr {
    match error {
        SunMoonError::FrameTransform(FrameTransformError::Ut1OutsideCoverage { reason }) => {
            crate::ut1_outside_coverage_err("Sun and Moon positions", reason)
        }
        other => PyValueError::new_err(other.to_string()),
    }
}

impl PySunMoon {
    fn collect(
        result: Result<Validated<Vec<SunMoon>>, SunMoonError>,
        frame: &'static str,
    ) -> PyResult<Self> {
        let Validated { value, degraded } = result.map_err(sun_moon_value_error)?;
        Ok(Self {
            sun: value.iter().map(|bodies| bodies.sun).collect(),
            moon: value.iter().map(|bodies| bodies.moon).collect(),
            frame,
            ut1_degraded: degraded.map(crate::degrade_reason_label),
        })
    }
}

/// Analytic Sun and Moon positions in the geocentric ECI frame (mean equator and
/// equinox of date), metres, for a batch of epochs.
///
/// `epochs_unix_us` is a 1-D `int64` array of unix-microsecond UTC stamps. Returns
/// a [`SunMoon`] whose `sun` / `moon` are numpy `(n, 3)` arrays in metres. The
/// model is the low-precision analytic series (Montenbruck & Gill); precision is
/// at the few-centimetre / sub-degree level. Raises `ValueError` on an empty grid.
/// The series reads TT and no UT1. `tables` replaces the built-in leap seconds.
#[pyfunction]
#[pyo3(signature = (epochs_unix_us, *, tables=None))]
fn sun_moon_eci(
    epochs_unix_us: PyReadonlyArray1<'_, i64>,
    tables: Option<&PyTimeTables>,
) -> PyResult<PySunMoon> {
    let value = epoch_scales(&epochs_unix_us, tables)?
        .iter()
        .map(core_bodies::sun_moon_eci_at)
        .collect::<Result<Vec<_>, _>>();
    PySunMoon::collect(
        value.map(|value| Validated {
            value,
            degraded: None,
        }),
        "eci",
    )
}

/// Analytic Sun and Moon geocentric positions in the Earth-fixed ITRS (ECEF)
/// frame, metres, for a batch of epochs.
///
/// `epochs_unix_us` is a 1-D `int64` array of unix-microsecond UTC stamps. Returns
/// a [`SunMoon`] whose `sun` / `moon` are numpy `(n, 3)` arrays in metres, rotated
/// to ITRS with the crate's nutation + GAST (precession is implicit in the
/// of-date series and not re-applied). Raises `ValueError` on an empty grid.
///
/// `polar_motion` is one `PolarMotion` for all epochs or a list with one for each, and
/// zero when it is left out. `tables` replaces the built-in leap seconds and UT1.
/// `validity` is the rule for an epoch outside the UT1 table; `SunMoon.ut1_degraded`
/// says whether there was one.
#[pyfunction]
#[pyo3(signature = (epochs_unix_us, *, polar_motion=None, tables=None, validity=PyValidityMode::default()))]
fn sun_moon_ecef(
    epochs_unix_us: PyReadonlyArray1<'_, i64>,
    polar_motion: Option<&Bound<'_, PyAny>>,
    tables: Option<&PyTimeTables>,
    validity: PyValidityMode,
) -> PyResult<PySunMoon> {
    let scales = epoch_scales(&epochs_unix_us, tables)?;
    let poles = poles(polar_motion, scales.len())?;
    PySunMoon::collect(
        at_epochs(&scales, validity.into(), |index, scales| {
            core_bodies::sun_moon::sun_moon_ecef_with_polar_motion(scales, poles[index])
        }),
        "ecef",
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySunMoon>()?;
    m.add_function(wrap_pyfunction!(sun_moon_eci, m)?)?;
    m.add_function(wrap_pyfunction!(sun_moon_ecef, m)?)?;
    Ok(())
}
