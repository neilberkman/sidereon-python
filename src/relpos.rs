//! Stateful RTKLIB relative positioning.

use numpy::{ndarray::Array2, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sidereon::rtk_filter as core;

use crate::exact_time::PyRtklibEpoch;
use crate::marshal::{debug_variant_snake, PyGnssSystem};

pyo3::create_exception!(
    _sidereon,
    RelposError,
    crate::SolveError,
    "Invalid relative positioning options, observations or filter state."
);

fn relpos_error(error: core::RelposError) -> PyErr {
    use core::RelposError as E;
    let exc = RelposError::new_err(error.to_string());
    crate::binding_error(exc, &debug_variant_snake(&error), |detail| {
        match error {
            E::InvalidOptions(reason) => detail.set_item("reason", reason)?,
            E::UnknownSatellite { system, prn } | E::NonFiniteObservation { system, prn, .. } => {
                detail.set_item("system", PyGnssSystem::from(system))?;
                detail.set_item("prn", prn)?;
                if let E::NonFiniteObservation { receiver, .. } = error {
                    detail.set_item("receiver", PyRelposReceiver::try_from(receiver)?)?;
                }
            }
            E::RoverAngles { expected, found } => {
                detail.set_item("expected", expected)?;
                detail.set_item("found", found)?;
            }
            _ => {}
        }
        Ok(())
    })
}

#[pyfunction]
fn rtklib_satellite_number(system: PyGnssSystem, prn: u16) -> Option<usize> {
    core::rtklib_satellite_number(system.into(), prn)
}

#[pyfunction]
fn rtklib_satellite_system(sat: usize) -> Option<(PyGnssSystem, u16)> {
    core::rtklib_satellite_system(sat).map(|(system, prn)| (system.into(), prn))
}

macro_rules! relpos_enum {
    ($ty:ident, $name:literal, $core:ident, $($variant:ident => $value:ident),+ $(,)?) => {
        #[pyclass(module = "sidereon._sidereon", name = $name, eq, hash, frozen)]
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        #[allow(non_camel_case_types)]
        enum $ty { $($variant),+ }

        impl From<$ty> for core::$core {
            fn from(value: $ty) -> Self {
                match value { $($ty::$variant => Self::$value),+ }
            }
        }

        impl TryFrom<core::$core> for $ty {
            type Error = PyErr;
            fn try_from(value: core::$core) -> PyResult<Self> {
                match value {
                    $(core::$core::$value => Ok(Self::$variant),)+
                    _ => Err(RelposError::new_err(format!("unknown {} value {value:?}", $name))),
                }
            }
        }
    };
}

relpos_enum!(PyRelposMode, "RelposMode", RelposMode,
    KINEMATIC => Kinematic,
    STATIC => Static,
);
relpos_enum!(PyRelposAmbiguityMode, "RelposAmbiguityMode", RelposAmbiguityMode,
    OFF => Off,
    CONTINUOUS => Continuous,
    INSTANTANEOUS => Instantaneous,
    FIX_AND_HOLD => FixAndHold,
);
relpos_enum!(PyRelposGlonassAmbiguityMode, "RelposGlonassAmbiguityMode", RelposGlonassAmbiguityMode,
    OFF => Off,
    ON => On,
    AUTOCAL => Autocal,
    FIX_AND_HOLD => FixAndHold,
);
relpos_enum!(PyRelposReceiver, "RelposReceiver", RelposReceiver,
    ROVER => Rover,
    BASE => Base,
);
relpos_enum!(PyRelposStatus, "RelposStatus", RelposStatus,
    NONE => None,
    FIXED => Fixed,
    FLOAT => Float,
    DIFFERENTIAL => Differential,
    SINGLE => Single,
);

#[pymethods]
impl PyRelposStatus {
    fn rtklib_code(&self) -> u8 {
        core::RelposStatus::from(*self).rtklib_code()
    }

    #[staticmethod]
    fn from_rtklib_code(code: u8) -> PyResult<Option<Self>> {
        core::RelposStatus::from_rtklib_code(code)
            .map(Self::try_from)
            .transpose()
    }
}

/// RTKLIB defaults with keyword overrides. Disable dynamics and select a
/// supported GLONASS mode before constructing a filter.
#[pyclass(module = "sidereon._sidereon", name = "RelposOptions", frozen)]
struct PyRelposOptions(core::RelposOptions);

// Keep each scalar and fixed-size option beside its constructor argument and getter.
macro_rules! relpos_options {
    ($($field:ident, $with_field:ident: $ty:ty),+ $(,)?) => {
        #[pymethods]
        impl PyRelposOptions {
            #[new]
            #[allow(clippy::too_many_arguments)]
            #[pyo3(signature = (*, mode=None, systems=None, ambiguity_mode=None, glonass_ambiguity_mode=None, $($field=None),+))]
            fn new(
                mode: Option<PyRelposMode>,
                systems: Option<Vec<PyGnssSystem>>,
                ambiguity_mode: Option<PyRelposAmbiguityMode>,
                glonass_ambiguity_mode: Option<PyRelposGlonassAmbiguityMode>,
                $($field: Option<$ty>),+
            ) -> PyResult<Self> {
                if systems.as_ref().is_some_and(Vec::is_empty) {
                    return Err(PyValueError::new_err("systems must not be empty"));
                }
                let mut options = core::RelposOptions::default();
                if let Some(value) = mode { options = options.with_mode(value.into()); }
                if let Some(value) = systems { options = options.with_systems(value.into_iter().map(Into::into).collect()); }
                if let Some(value) = ambiguity_mode { options = options.with_ambiguity_mode(value.into()); }
                if let Some(value) = glonass_ambiguity_mode { options = options.with_glonass_ambiguity_mode(value.into()); }
                $(if let Some(value) = $field { options = options.$with_field(value); })+
                Ok(Self(options))
            }

            #[staticmethod]
            fn default() -> Self { Self(core::RelposOptions::default()) }

            #[getter]
            fn mode(&self) -> PyResult<PyRelposMode> { self.0.mode.try_into() }

            #[getter]
            fn systems(&self) -> Vec<PyGnssSystem> { self.0.systems.iter().copied().map(Into::into).collect() }

            #[getter]
            fn ambiguity_mode(&self) -> PyResult<PyRelposAmbiguityMode> { self.0.ambiguity_mode.try_into() }

            #[getter]
            fn glonass_ambiguity_mode(&self) -> PyResult<PyRelposGlonassAmbiguityMode> { self.0.glonass_ambiguity_mode.try_into() }

            $(#[getter]
            fn $field(&self) -> $ty { self.0.$field })+
        }
    };
}

relpos_options!(
    dynamics, with_dynamics: bool,
    frequencies, with_frequencies: usize,
    elevation_mask_rad, with_elevation_mask_rad: f64,
    beidou_ambiguities, with_beidou_ambiguities: bool,
    ambiguity_filter, with_ambiguity_filter: bool,
    max_outage, with_max_outage: u32,
    min_lock, with_min_lock: i32,
    min_fix_satellites, with_min_fix_satellites: i32,
    min_hold_satellites, with_min_hold_satellites: i32,
    min_drop_satellites, with_min_drop_satellites: i32,
    min_fix, with_min_fix: i32,
    code_phase_ratio, with_code_phase_ratio: [f64; 3],
    phase_error_m, with_phase_error_m: f64,
    phase_error_elevation_m, with_phase_error_elevation_m: f64,
    phase_error_baseline_m, with_phase_error_baseline_m: f64,
    satellite_clock_stability, with_satellite_clock_stability: f64,
    initial_bias_std_cycles, with_initial_bias_std_cycles: f64,
    bias_process_noise, with_bias_process_noise: f64,
    ratio_threshold, with_ratio_threshold: f64,
    max_position_variance_m2, with_max_position_variance_m2: f64,
    min_ratio_threshold, with_min_ratio_threshold: f64,
    max_ratio_threshold, with_max_ratio_threshold: f64,
    ambiguity_elevation_mask_rad, with_ambiguity_elevation_mask_rad: f64,
    hold_elevation_mask_rad, with_hold_elevation_mask_rad: f64,
    slip_threshold_m, with_slip_threshold_m: f64,
    hold_variance_cycles2, with_hold_variance_cycles2: f64,
    max_age_s, with_max_age_s: f64,
    max_innovation_m, with_max_innovation_m: [f64; 2],
    iterations, with_iterations: usize,
    base_ecef_m, with_base_ecef_m: [f64; 3],
    solid_earth_tide, with_solid_earth_tide: bool,
    hydrostatic_troposphere, with_hydrostatic_troposphere: bool,
    antenna_offset_enu_m, with_antenna_offset_enu_m: [[[f64; 3]; 3]; 2],
    antenna_delta_enu_m, with_antenna_delta_enu_m: [[f64; 3]; 2],
);

/// One receiver observation and its satellite state at transmission.
#[pyclass(module = "sidereon._sidereon", name = "RelposObservation", frozen)]
#[derive(Clone)]
struct PyRelposObservation(core::RelposObservation);

#[pymethods]
impl PyRelposObservation {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (system, prn, receiver, time, *, codes=None, lli=None, frequency_hz=None,
        carrier_phase_cycles=None, pseudorange_m=None, satellite_position_m=None,
        satellite_clock_s=None, ephemeris_variance_m2=None, satellite_health=None))]
    fn new(
        system: PyGnssSystem,
        prn: u16,
        receiver: PyRelposReceiver,
        time: &PyRtklibEpoch,
        codes: Option<[u8; 3]>,
        lli: Option<[u8; 3]>,
        frequency_hz: Option<[f64; 3]>,
        carrier_phase_cycles: Option<[f64; 3]>,
        pseudorange_m: Option<[f64; 3]>,
        satellite_position_m: Option<[f64; 3]>,
        satellite_clock_s: Option<f64>,
        ephemeris_variance_m2: Option<f64>,
        satellite_health: Option<i32>,
    ) -> Self {
        let mut obs = core::RelposObservation::new(system.into(), prn, receiver.into(), time.inner);
        obs.codes = codes.unwrap_or(obs.codes);
        obs.lli = lli.unwrap_or(obs.lli);
        obs.frequency_hz = frequency_hz.unwrap_or(obs.frequency_hz);
        obs.carrier_phase_cycles = carrier_phase_cycles.unwrap_or(obs.carrier_phase_cycles);
        obs.pseudorange_m = pseudorange_m.unwrap_or(obs.pseudorange_m);
        obs.satellite_position_m = satellite_position_m.unwrap_or(obs.satellite_position_m);
        obs.satellite_clock_s = satellite_clock_s.unwrap_or(obs.satellite_clock_s);
        obs.ephemeris_variance_m2 = ephemeris_variance_m2.unwrap_or(obs.ephemeris_variance_m2);
        obs.satellite_health = satellite_health.unwrap_or(obs.satellite_health);
        Self(obs)
    }

    #[getter]
    fn system(&self) -> PyGnssSystem {
        self.0.system.into()
    }
    #[getter]
    fn prn(&self) -> u16 {
        self.0.prn
    }
    #[getter]
    fn receiver(&self) -> PyResult<PyRelposReceiver> {
        self.0.receiver.try_into()
    }
    #[getter]
    fn time(&self) -> PyRtklibEpoch {
        PyRtklibEpoch { inner: self.0.time }
    }
    #[getter]
    fn codes(&self) -> [u8; 3] {
        self.0.codes
    }
    #[getter]
    fn lli(&self) -> [u8; 3] {
        self.0.lli
    }
    #[getter]
    fn frequency_hz(&self) -> [f64; 3] {
        self.0.frequency_hz
    }
    #[getter]
    fn carrier_phase_cycles(&self) -> [f64; 3] {
        self.0.carrier_phase_cycles
    }
    #[getter]
    fn pseudorange_m(&self) -> [f64; 3] {
        self.0.pseudorange_m
    }
    #[getter]
    fn satellite_position_m(&self) -> [f64; 3] {
        self.0.satellite_position_m
    }
    #[getter]
    fn satellite_clock_s(&self) -> f64 {
        self.0.satellite_clock_s
    }
    #[getter]
    fn ephemeris_variance_m2(&self) -> f64 {
        self.0.ephemeris_variance_m2
    }
    #[getter]
    fn satellite_health(&self) -> i32 {
        self.0.satellite_health
    }
}

/// The rover single-point solution. Angles follow rover observation order.
#[pyclass(module = "sidereon._sidereon", name = "RelposRoverFix", frozen)]
#[derive(Clone)]
struct PyRelposRoverFix(core::RelposRoverFix);

#[pymethods]
impl PyRelposRoverFix {
    #[new]
    #[pyo3(signature = (solved, time, ecef_m, *, status=None, satellites=None, ratio=None, azimuth_elevation_rad=None))]
    fn new(
        solved: bool,
        time: &PyRtklibEpoch,
        ecef_m: [f64; 3],
        status: Option<PyRelposStatus>,
        satellites: Option<u8>,
        ratio: Option<f32>,
        azimuth_elevation_rad: Option<Vec<[f64; 2]>>,
    ) -> Self {
        let mut fix = core::RelposRoverFix::new(solved, time.inner, ecef_m);
        if let Some(status) = status {
            fix.status = status.into();
        }
        fix.satellites = satellites.unwrap_or(fix.satellites);
        fix.ratio = ratio.unwrap_or(fix.ratio);
        if let Some(pairs) = azimuth_elevation_rad {
            fix.azimuth_elevation_rad = pairs;
        }
        Self(fix)
    }

    #[getter]
    fn solved(&self) -> bool {
        self.0.solved
    }
    #[getter]
    fn time(&self) -> PyRtklibEpoch {
        PyRtklibEpoch { inner: self.0.time }
    }
    #[getter]
    fn ecef_m(&self) -> [f64; 3] {
        self.0.ecef_m
    }
    #[getter]
    fn status(&self) -> PyResult<PyRelposStatus> {
        self.0.status.try_into()
    }
    #[getter]
    fn satellites(&self) -> u8 {
        self.0.satellites
    }
    #[getter]
    fn ratio(&self) -> f32 {
        self.0.ratio
    }
    #[getter]
    fn azimuth_elevation_rad(&self) -> Vec<[f64; 2]> {
        self.0.azimuth_elevation_rad.clone()
    }
}

/// Rover observations followed by base observations, each in satellite order.
#[pyclass(module = "sidereon._sidereon", name = "RelposEpoch", frozen)]
struct PyRelposEpoch(core::RelposEpoch);

#[pymethods]
impl PyRelposEpoch {
    #[new]
    fn new(observations: Vec<PyRelposObservation>, rover_fix: &PyRelposRoverFix) -> Self {
        Self(core::RelposEpoch::new(
            observations.into_iter().map(|obs| obs.0).collect(),
            rover_fix.0.clone(),
        ))
    }
    #[getter]
    fn observations(&self) -> Vec<PyRelposObservation> {
        self.0
            .observations
            .iter()
            .cloned()
            .map(PyRelposObservation)
            .collect()
    }
    #[getter]
    fn rover_fix(&self) -> PyRelposRoverFix {
        PyRelposRoverFix(self.0.rover_fix.clone())
    }
}

/// Static or kinematic relative positioning. State and covariance arrays are snapshots.
#[pyclass(module = "sidereon._sidereon", name = "RtklibRelpos")]
struct PyRtklibRelpos(core::RtklibRelpos);

fn covariance_matrix<'py>(py: Python<'py>, values: &[f64], n: usize) -> Bound<'py, PyArray2<f64>> {
    PyArray2::from_owned_array(
        py,
        Array2::from_shape_fn((n, n), |(i, j)| values[i + n * j]),
    )
}

#[pymethods]
impl PyRtklibRelpos {
    #[new]
    fn new(options: &PyRelposOptions) -> PyResult<Self> {
        core::RtklibRelpos::new(options.0.clone())
            .map(Self)
            .map_err(relpos_error)
    }

    /// Advance one epoch. A false result means the rover fix failed.
    fn update(&mut self, epoch: &PyRelposEpoch) -> PyResult<bool> {
        self.0.update(&epoch.0).map_err(relpos_error)
    }

    #[getter]
    fn state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.0.state())
    }
    #[getter]
    fn covariance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        covariance_matrix(py, self.0.covariance(), self.0.state().len())
    }
    #[getter]
    fn fixed_state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.0.fixed_state())
    }
    #[getter]
    fn fixed_covariance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        covariance_matrix(py, self.0.fixed_covariance(), self.0.fixed_state().len())
    }
    #[getter]
    fn position_ecef_m(&self) -> [f64; 3] {
        self.0.position_ecef_m()
    }
    #[getter]
    fn status(&self) -> PyResult<PyRelposStatus> {
        self.0.status().try_into()
    }
    #[getter]
    fn satellites(&self) -> u8 {
        self.0.satellites()
    }
    #[getter]
    fn ratio(&self) -> f32 {
        self.0.ratio()
    }
    #[getter]
    fn fix_count(&self) -> i32 {
        self.0.fix_count()
    }
    #[getter]
    fn base_ecef_m(&self) -> [f64; 3] {
        self.0.base_ecef_m()
    }
    #[getter]
    fn relative_epochs(&self) -> u64 {
        self.0.relative_epochs()
    }

    /// Test a one-based satellite number and zero-based carrier index.
    fn valid_satellite(&self, sat: usize, frequency: usize) -> bool {
        self.0.valid_satellite(sat, frequency)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("RTKLIB_MAXSAT", core::RTKLIB_MAXSAT)?;
    m.add("RelposError", m.py().get_type::<RelposError>())?;
    m.add_function(wrap_pyfunction!(rtklib_satellite_number, m)?)?;
    m.add_function(wrap_pyfunction!(rtklib_satellite_system, m)?)?;
    m.add_class::<PyRelposMode>()?;
    m.add_class::<PyRelposAmbiguityMode>()?;
    m.add_class::<PyRelposGlonassAmbiguityMode>()?;
    m.add_class::<PyRelposReceiver>()?;
    m.add_class::<PyRelposStatus>()?;
    m.add_class::<PyRelposOptions>()?;
    m.add_class::<PyRelposObservation>()?;
    m.add_class::<PyRelposRoverFix>()?;
    m.add_class::<PyRelposEpoch>()?;
    m.add_class::<PyRtklibRelpos>()?;
    Ok(())
}
