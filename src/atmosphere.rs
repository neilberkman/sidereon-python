//! Neutral-atmosphere density via NRLMSISE-00.
//!
//! Thin interface over `sidereon_core::astro::atmosphere`. This layer assembles
//! the [`NrlmsiseInput`](sidereon_core::astro::atmosphere::NrlmsiseInput) struct
//! and calls
//! [`nrlmsise00_with_lst`](sidereon_core::astro::atmosphere::nrlmsise00_with_lst)
//! in daily-Ap mode or
//! [`gtd7d`](sidereon_core::astro::atmosphere::gtd7d) with `Flags::metric()`
//! and `switches[9] = -1` when a 3-hour Ap history (`ap_array`) is supplied.
//! All numeric logic, the local-solar-time derivation, and input/output
//! validation live in the core engine; the binding adds none.

use numpy::{PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyByteArray, PyBytes, PyDict, PyFrozenSet, PyModule, PySequence, PySet, PyString,
};
use pyo3::Bound;

use sidereon_core::astro::atmosphere::{
    gtd7, gtd7d, local_solar_time, nrlmsise00_with_lst, ApArray, AtmosphereError, Flags,
    NrlmsiseInput, NrlmsiseOutput,
};

use crate::gil::PyErrExt;
use crate::marshal::{fixed_array, FinitePolicy};
use crate::space_weather::PyApHistorySample;
use crate::to_solve_err;

const AP_ARRAY_LENGTH: usize = 7;

fn extract_ap_array(value: &Bound<'_, PyAny>) -> PyResult<ApArray> {
    if let Ok(sample) = value.extract::<PyRef<'_, PyApHistorySample>>() {
        return Ok(sample.ap_array());
    }
    if value.is_instance_of::<PyBytes>()
        || value.is_instance_of::<PyByteArray>()
        || value.is_instance_of::<PyString>()
        || value.is_instance_of::<PyDict>()
        || value.is_instance_of::<PySet>()
        || value.is_instance_of::<PyFrozenSet>()
    {
        return Err(PyTypeError::new_err(
            "ap_array must be a length-7 numeric sequence or ApHistorySample",
        ));
    }
    if let Ok(array) = value.extract::<PyReadonlyArray1<'_, f64>>() {
        return fixed_array::<AP_ARRAY_LENGTH>("ap_array", &array, FinitePolicy::AllowNonFinite);
    }
    if let Ok(array) = value.downcast::<PyUntypedArray>() {
        if array.ndim() != 1 || array.shape() != [AP_ARRAY_LENGTH] {
            return Err(PyValueError::new_err(
                "ap_array must be a length-7 numeric vector (7,)",
            ));
        }
        let mut out = [0.0; AP_ARRAY_LENGTH];
        for (index, slot) in out.iter_mut().enumerate() {
            *slot = value.get_item(index)?.extract::<f64>()?;
        }
        return Ok(out);
    }
    // Python 3.9 does not register array.array as a sequence.
    let is_array = || {
        let array = value.py().import("array")?.getattr("array")?;
        value.is_instance(&array)
    };
    if value.downcast::<PySequence>().is_err() && !is_array()? {
        return Err(PyTypeError::new_err(
            "ap_array must be a length-7 numeric sequence or ApHistorySample",
        ));
    }
    if value.len()? != AP_ARRAY_LENGTH {
        return Err(PyValueError::new_err(
            "ap_array must be a length-7 numeric vector (7,)",
        ));
    }
    let mut out = [0.0; AP_ARRAY_LENGTH];
    for (index, slot) in out.iter_mut().enumerate() {
        *slot = value.get_item(index)?.extract::<f64>()?;
    }
    Ok(out)
}

fn to_atmosphere_err(py: Python<'_>, err: AtmosphereError) -> PyErr {
    let py_err = to_solve_err(err);
    let detail = PyDict::new(py);
    let _ = detail.set_item("family", "AtmosphereError");
    match err {
        AtmosphereError::MissingApArray => {
            let _ = detail.set_item("kind", "missing_ap_array");
        }
        AtmosphereError::NonFiniteInput(field) => {
            let _ = detail.set_item("kind", "non_finite_input");
            let _ = detail.set_item("field", field);
        }
        AtmosphereError::OutOfDomain(field) => {
            let _ = detail.set_item("kind", "out_of_domain");
            let _ = detail.set_item("field", field);
        }
    }
    let _ = py_err.exception(py).setattr("detail", detail);
    py_err
}

/// One NRLMSISE-00 neutral-atmosphere evaluation.
#[pyclass(module = "sidereon._sidereon", name = "NeutralDensity")]
#[derive(Clone)]
pub struct PyNeutralDensity {
    density_kg_m3: f64,
    temperature_k: f64,
}

#[pymethods]
impl PyNeutralDensity {
    /// Total mass density at the requested altitude, kg/m^3.
    #[getter]
    fn density_kg_m3(&self) -> f64 {
        self.density_kg_m3
    }

    /// Temperature at the requested altitude, kelvin.
    #[getter]
    fn temperature_k(&self) -> f64 {
        self.temperature_k
    }

    fn __repr__(&self) -> String {
        format!(
            "NeutralDensity(density_kg_m3={:.6e}, temperature_k={:.3})",
            self.density_kg_m3, self.temperature_k
        )
    }
}

/// Evaluate NRLMSISE-00 neutral-atmosphere density and temperature (Picone et
/// al., J. Geophys. Res., 2002; Hedin, J. Geophys. Res., 1987).
///
/// `alt_km` is geodetic altitude in `[0, 1000]` km, `g_lat_deg` geodetic
/// latitude in `[-90, 90]` degrees, `g_long_deg` geodetic longitude (finite),
/// `doy` the day of year in `1..=366`, `sec` finite seconds in the UT day,
/// `f107` the previous-day F10.7 flux (`>= 0`, finite), `f107a` the centered
/// 81-day F10.7 average (`>= 0`, finite), and `ap` the daily magnetic Ap index
/// (`>= 0`, finite). Local solar time defaults to the core-derived value when
/// `lst` is omitted; pass a finite `lst` to override it.
///
/// When `ap_array` is omitted or `None`, the model runs in daily-Ap mode
/// (metric drag-effective total density with anomalous oxygen included). Pass
/// `ap_array` as a 7-element numeric sequence or an `ApHistorySample` (for
/// example from `SpaceWeatherTable.ap_array_at` or
/// `SpaceWeatherTable.ap_history_at_with_policy`) to evaluate 3-hour magnetic
/// history mode (`switches[9] = -1`) in the order `[daily_ap, ap_0h, ap_3h,
/// ap_6h, ap_9h, ap_12_33h_avg, ap_36_57h_avg]`: daily Ap, 3-hour Ap for the
/// current time, 3-hour Ap at -3/-6/-9 h, average of eight 3-hour indices from
/// 12 to 33 h prior, and average of eight from 36 to 57 h prior.
///
/// Example:
///
/// ```python
/// sw = table.space_weather_at(epoch_j2000_s)
/// ap_history = table.ap_array_at(epoch_j2000_s)
/// out = sidereon.atmosphere_density(
///     g_lat_deg=60.0,
///     g_long_deg=-70.0,
///     alt_km=400.0,
///     year=2003,
///     doy=303,
///     sec=43200.0,
///     f107=sw.f107,
///     f107a=sw.f107a,
///     ap=sw.ap,
///     ap_array=ap_history,
/// )
/// ```
///
/// Inputs outside these limits, non-finite inputs (including non-finite or
/// negative entries in `ap_array`), and evaluations whose result is not finite
/// raise `SolveError` with structured
/// `AtmosphereError` `detail` (`"out_of_domain"`, `"non_finite_input"`, or
/// `"missing_ap_array"`, plus `"field"` when applicable). An `ap_array` with a
/// length other than 7 raises `ValueError`; a non-sequence object raises
/// `TypeError`.
#[pyfunction]
#[pyo3(signature = (g_lat_deg, g_long_deg, alt_km, year, doy, sec, f107, f107a, ap, lst=None, ap_array=None))]
#[allow(clippy::too_many_arguments)]
fn atmosphere_density(
    py: Python<'_>,
    g_lat_deg: f64,
    g_long_deg: f64,
    alt_km: f64,
    year: i32,
    doy: i32,
    sec: f64,
    f107: f64,
    f107a: f64,
    ap: f64,
    lst: Option<f64>,
    ap_array: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyNeutralDensity> {
    let ap_array = ap_array.map(extract_ap_array).transpose()?;
    let output = match ap_array {
        None => {
            let input = NrlmsiseInput {
                year,
                doy,
                sec,
                alt: alt_km,
                g_lat: g_lat_deg,
                g_long: g_long_deg,
                // Overwritten by `nrlmsise00_with_lst`, which sets `lst` to the supplied
                // value or derives it; the placeholder here is never read.
                lst: 0.0,
                f107a,
                f107,
                ap,
                ap_array: None,
            };
            nrlmsise00_with_lst(&input, lst).map_err(|err| to_atmosphere_err(py, err))?
        }
        Some(values) => {
            let input = NrlmsiseInput {
                year,
                doy,
                sec,
                alt: alt_km,
                g_lat: g_lat_deg,
                g_long: g_long_deg,
                lst: lst.unwrap_or_else(|| local_solar_time(sec, g_long_deg)),
                f107a,
                f107,
                ap,
                ap_array: Some(values),
            };
            let mut switches = Flags::metric().switches;
            switches[9] = -1;
            let flags = Flags::new(switches);
            gtd7d(&input, &flags).map_err(|err| to_atmosphere_err(py, err))?
        }
    };
    Ok(PyNeutralDensity {
        density_kg_m3: output.density(),
        temperature_k: output.temperature_alt(),
    })
}

/// The local apparent solar time in hours, 0 to 24, at UT seconds of the day and a longitude.
///
/// It is the value that `atmosphere_density` and `nrlmsise00` take without a stated one.
/// Raises `ValueError` for a value that is not finite.
#[pyfunction(name = "local_solar_time")]
fn py_local_solar_time(sec: f64, g_long_deg: f64) -> PyResult<f64> {
    if !(sec.is_finite() && g_long_deg.is_finite()) {
        return Err(PyValueError::new_err("sec and g_long_deg must be finite"));
    }
    Ok(local_solar_time(sec, g_long_deg))
}

/// All values of NRLMSISE-00 for a place and a time.
///
/// Number densities are per cubic metre and the mass density in kg/m^3, or per cubic
/// centimetre and in g/cm^3 where `metric` is false.
#[pyclass(
    module = "sidereon._sidereon",
    name = "AtmosphereComposition",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PyAtmosphereComposition {
    output: NrlmsiseOutput,
    metric: bool,
}

#[pymethods]
impl PyAtmosphereComposition {
    /// Number density of helium.
    #[getter]
    fn helium(&self) -> f64 {
        self.output.d[0]
    }

    /// Number density of atomic oxygen.
    #[getter]
    fn oxygen(&self) -> f64 {
        self.output.d[1]
    }

    /// Number density of molecular nitrogen.
    #[getter]
    fn nitrogen_molecules(&self) -> f64 {
        self.output.d[2]
    }

    /// Number density of molecular oxygen.
    #[getter]
    fn oxygen_molecules(&self) -> f64 {
        self.output.d[3]
    }

    /// Number density of argon.
    #[getter]
    fn argon(&self) -> f64 {
        self.output.d[4]
    }

    /// Number density of hydrogen.
    #[getter]
    fn hydrogen(&self) -> f64 {
        self.output.d[6]
    }

    /// Number density of atomic nitrogen.
    #[getter]
    fn nitrogen(&self) -> f64 {
        self.output.d[7]
    }

    /// Number density of anomalous oxygen.
    #[getter]
    fn anomalous_oxygen(&self) -> f64 {
        self.output.d[8]
    }

    /// Total mass density.
    #[getter]
    fn mass_density(&self) -> f64 {
        self.output.density()
    }

    /// Exospheric temperature, kelvin.
    #[getter]
    fn exospheric_temperature_k(&self) -> f64 {
        self.output.temperature_exo()
    }

    /// Temperature at the altitude, kelvin.
    #[getter]
    fn temperature_k(&self) -> f64 {
        self.output.temperature_alt()
    }

    /// Whether the densities are in metres and kilograms.
    #[getter]
    fn metric(&self) -> bool {
        self.metric
    }

    fn __repr__(&self) -> String {
        format!(
            "AtmosphereComposition(mass_density={:.6e}, temperature_k={:.3}, exospheric_temperature_k={:.3})",
            self.mass_density(),
            self.temperature_k(),
            self.exospheric_temperature_k()
        )
    }
}

/// The switches of a call: those stated, or the metric ones for the Ap mode of the input.
fn model_flags(switches: Option<[i32; 24]>, history: bool) -> PyResult<Flags> {
    let Some(switches) = switches else {
        let mut switches = Flags::metric().switches;
        if history {
            switches[9] = -1;
        }
        return Ok(Flags::new(switches));
    };
    if !matches!(switches[0], 0 | 1) {
        return Err(PyValueError::new_err("switches[0] must be 0 or 1"));
    }
    for (index, value) in switches.iter().enumerate().skip(1) {
        if !(matches!(value, 0..=2) || index == 9 && *value == -1) {
            return Err(PyValueError::new_err(format!(
                "switches[{index}] must be 0, 1 or 2, and switches[9] can be -1"
            )));
        }
    }
    if history && switches[9] != -1 {
        return Err(PyValueError::new_err(
            "ap_array has no effect unless switches[9] is -1",
        ));
    }
    Ok(Flags::new(switches))
}

/// Evaluate NRLMSISE-00 with all its values and switches.
///
/// The inputs are those of `atmosphere_density`, without the year, which the model does not
/// use. `switches` has 24 numbers. The first is 1 for metres and kilograms and 0 for
/// centimetres and grams. The others turn a variation off with 0 and on with 1; 2 keeps only
/// its cross terms. In their order: F10.7, time independent, symmetrical annual, symmetrical
/// semiannual, asymmetrical annual, asymmetrical semiannual, diurnal, semidiurnal, daily Ap,
/// all UT and longitude effects, longitudinal, UT and mixed UT with longitude, mixed Ap with
/// UT and longitude, terdiurnal, departures from diffusive equilibrium, and the
/// temperatures and densities TINF, TLB, TN1, S, TN2, NLB, TN3 and the turbopause. The ninth
/// variation is -1 for `ap_array`. Without `switches`, everything is on in metres and
/// kilograms.
///
/// `anomalous_oxygen_in_total` adds the anomalous oxygen to the mass density, as
/// `atmosphere_density` does; it counts for the drag above 500 km. Raises `ValueError` for
/// switches that the model does not know and for an `ap_array` that they turn off, and
/// `SolveError` as `atmosphere_density`.
#[pyfunction]
#[pyo3(signature = (g_lat_deg, g_long_deg, alt_km, *, doy, sec, f107, f107a, ap, lst=None, ap_array=None, switches=None, anomalous_oxygen_in_total=true))]
#[allow(clippy::too_many_arguments)]
fn nrlmsise00(
    py: Python<'_>,
    g_lat_deg: f64,
    g_long_deg: f64,
    alt_km: f64,
    doy: i32,
    sec: f64,
    f107: f64,
    f107a: f64,
    ap: f64,
    lst: Option<f64>,
    ap_array: Option<&Bound<'_, PyAny>>,
    switches: Option<[i32; 24]>,
    anomalous_oxygen_in_total: bool,
) -> PyResult<PyAtmosphereComposition> {
    let ap_array = ap_array.map(extract_ap_array).transpose()?;
    let flags = model_flags(switches, ap_array.is_some())?;
    let input = NrlmsiseInput {
        // The model does not read the year.
        year: 0,
        doy,
        sec,
        alt: alt_km,
        g_lat: g_lat_deg,
        g_long: g_long_deg,
        lst: lst.unwrap_or_else(|| local_solar_time(sec, g_long_deg)),
        f107a,
        f107,
        ap,
        ap_array,
    };
    let evaluate = if anomalous_oxygen_in_total {
        gtd7d
    } else {
        gtd7
    };
    evaluate(&input, &flags)
        .map(|output| PyAtmosphereComposition {
            output,
            metric: flags.switches[0] != 0,
        })
        .map_err(|error| to_atmosphere_err(py, error))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNeutralDensity>()?;
    m.add_class::<PyAtmosphereComposition>()?;
    m.add_function(wrap_pyfunction!(py_local_solar_time, m)?)?;
    m.add_function(wrap_pyfunction!(nrlmsise00, m)?)?;
    m.add_function(wrap_pyfunction!(atmosphere_density, m)?)?;
    Ok(())
}

#[cfg(all(test, feature = "test-harness"))]
mod error_detail_tests {
    use super::*;

    #[test]
    fn atmosphere_error_maps_all_variants_with_structured_detail() {
        Python::with_gil(|py| {
            let missing = to_atmosphere_err(py, AtmosphereError::MissingApArray);
            assert!(missing.exception(py).is_instance_of::<crate::SolveError>());
            let detail = missing
                .exception(py)
                .getattr("detail")
                .expect("detail attribute");
            assert_eq!(
                detail
                    .get_item("family")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "AtmosphereError"
            );
            assert_eq!(
                detail
                    .get_item("kind")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "missing_ap_array"
            );

            let out = to_atmosphere_err(py, AtmosphereError::OutOfDomain("doy"));
            let out_detail = out
                .exception(py)
                .getattr("detail")
                .expect("detail attribute");
            assert_eq!(
                out_detail
                    .get_item("kind")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "out_of_domain"
            );
            assert_eq!(
                out_detail
                    .get_item("field")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "doy"
            );

            let non_finite = to_atmosphere_err(py, AtmosphereError::NonFiniteInput("g_lat"));
            let nf_detail = non_finite
                .exception(py)
                .getattr("detail")
                .expect("detail attribute");
            assert_eq!(
                nf_detail
                    .get_item("kind")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "non_finite_input"
            );
            assert_eq!(
                nf_detail
                    .get_item("field")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "g_lat"
            );
        });
    }
}
