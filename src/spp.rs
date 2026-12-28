//! Single-point positioning (SPP) binding.
//!
//! Marshals Pythonic scalars/lists into [`sidereon_core::positioning::SolveInputs`]
//! and returns the reference [`ReceiverSolution`] as a Pythonic object. No
//! modeling: the solve is `sidereon::solve_spp`, unchanged.

use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;
use std::sync::Arc;

use numpy::{PyArray1, PyArray2};
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyModule};
use rayon::prelude::*;

use crate::any_source::{
    is_navigation, with_borrowed_source, with_source, AnySource, AssemblyCall,
};
use crate::estimation_strategy::{PyEstimationStrategy, PyEstimationTechnique, PySolverRecipe};
use crate::qc::{resolve_validation_options, PySolutionValidationOptions};
use sidereon::{
    GalileoIonosphereModel, RinexSppEpochInputs, RinexSppEpochSolution, RinexSppOptions,
};
use sidereon_core::astro::time::ExactEpoch;
use sidereon_core::estimation::{EstimateError, EstimateInput, EstimateOutput};
use sidereon_core::positioning::{
    residual_rms as core_residual_rms, solve_rtklib as core_solve_rtklib, AppliedIonosphere,
    Corrections, EphemerisSource, ExactSolveInputs, GalileoNequickCoeffs, KlobucharCoeffs,
    Observation, PseudorangeCode, QzssClock, ReceiverSolution, RejectedSat, RejectionReason,
    RinexSppAssemblySource, RobustConfig, RtklibFaultExclusion,
    RtklibSppError as CoreRtklibSppError, RtklibSppOptions, RtklibSppSolution, SolveInputs,
    SolvePolicy, SurfaceMet, TroposphereModel,
};
use sidereon_core::GnssSatelliteId;

use crate::events::PyDop;
use crate::exact_time::{PyExactEpoch, PyRtklibEpoch};
use crate::geometry_quality::PyGeometryQuality;
use crate::ionex::PyNequickGArithmetic;
use crate::marshal::{mat3_to_array, option_py_or_default, PyGnssSystem};
use crate::rinex::{PyBroadcastEphemeris, PyObsEpochTime, PyRinexObs, PySignalPolicy};
use crate::{binding_error, np_array, SolveError};
use pyo3::IntoPyObjectExt;
use sidereon_core::rinex::observations::SignalPolicy as CoreSignalPolicy;

type PyRejectedSatelliteRow = (String, &'static str, Option<(f64, f64)>);

/// The core `RejectionReason` variant name a rejected satellite reports.
///
/// SPP selection tests a satellite in the order RTKLIB `rescode` does and
/// reports the first reason that applies: `NoEphemeris` (or strict SSR-size
/// refusal), `LowElevation`, `SbasIonoUncovered`, then `IonosphereCarrierUnresolved` (an
/// ionosphere-corrected solve with no carrier frequency for the satellite, a
/// GLONASS satellite with no channel or one outside `-7..=6`).
pub(crate) fn rejection_reason_label(reason: RejectionReason) -> &'static str {
    match reason {
        RejectionReason::NonFinitePseudorange => "NonFinitePseudorange",
        RejectionReason::NonPositivePseudorange => "NonPositivePseudorange",
        RejectionReason::NoEphemeris => "NoEphemeris",
        RejectionReason::SsrCorrectionExceedsLimit(_) => "SsrCorrectionExceedsLimit",
        RejectionReason::LowElevation => "LowElevation",
        RejectionReason::SbasWithdrawn => "SbasWithdrawn",
        RejectionReason::SbasIonoUncovered => "SbasIonoUncovered",
        RejectionReason::IonosphereCarrierUnresolved => "IonosphereCarrierUnresolved",
    }
}

/// `(satellite, reason)` rows for rejected satellites, in the core's order.
pub(crate) fn rejected_rows(rejected: &[RejectedSat]) -> Vec<(String, &'static str)> {
    rejected
        .iter()
        .map(|sat| {
            (
                sat.satellite_id.to_string(),
                rejection_reason_label(sat.reason),
            )
        })
        .collect()
}

pub(crate) fn rejected_rows_with_details(rejected: &[RejectedSat]) -> Vec<PyRejectedSatelliteRow> {
    rejected
        .iter()
        .map(|satellite| {
            let size = match satellite.reason {
                RejectionReason::SsrCorrectionExceedsLimit(size) => {
                    Some((size.orbit_m, size.clock_m))
                }
                _ => None,
            };
            (
                satellite.satellite_id.to_string(),
                rejection_reason_label(satellite.reason),
                size,
            )
        })
        .collect()
}

/// One pseudorange observation for an SPP solve.
#[pyclass(module = "sidereon._sidereon", name = "SppObservation")]
#[derive(Clone)]
pub struct PySppObservation {
    satellite_id: GnssSatelliteId,
    token: String,
    pseudorange_m: f64,
}

#[pymethods]
impl PySppObservation {
    /// Create a pseudorange observation keyed by a RINEX/IGS satellite token.
    #[new]
    fn new(satellite_id: String, pseudorange_m: f64) -> PyResult<Self> {
        let parsed = GnssSatelliteId::from_str(&satellite_id).map_err(|_| {
            PyValueError::new_err(format!("invalid satellite token: {satellite_id}"))
        })?;
        Ok(Self {
            satellite_id: parsed,
            token: satellite_id,
            pseudorange_m,
        })
    }

    /// Satellite token, for example `"G01"`.
    #[getter]
    fn satellite_id(&self) -> &str {
        &self.token
    }

    /// Pseudorange in metres.
    #[getter]
    fn pseudorange_m(&self) -> f64 {
        self.pseudorange_m
    }

    fn __repr__(&self) -> String {
        format!(
            "SppObservation(satellite_id={:?}, pseudorange_m={:.3})",
            self.token, self.pseudorange_m
        )
    }
}

impl PySppObservation {
    fn from_core(obs: &Observation) -> Self {
        Self {
            satellite_id: obs.satellite_id,
            token: obs.satellite_id.to_string(),
            pseudorange_m: obs.pseudorange_m,
        }
    }

    fn to_core(&self) -> Observation {
        Observation {
            satellite_id: self.satellite_id,
            pseudorange_m: self.pseudorange_m,
        }
    }
}

/// Boolean correction switches for an SPP solve.
#[pyclass(module = "sidereon._sidereon", name = "SppCorrections")]
#[derive(Clone, Copy, Default)]
pub struct PySppCorrections {
    /// The switches as the caller stated them.
    ionosphere: Option<bool>,
    troposphere: Option<bool>,
}

impl PySppCorrections {
    fn to_core(self) -> Corrections {
        let default = Corrections::default();
        Corrections {
            ionosphere: self.ionosphere.unwrap_or(default.ionosphere),
            troposphere: self.troposphere.unwrap_or(default.troposphere),
        }
    }
}

#[pymethods]
impl PySppCorrections {
    /// Create SPP correction switches.
    ///
    /// A switch that is left out, or `None`, is on. The data and the model of a
    /// correction, such as Klobuchar coefficients or surface meteorology, may
    /// stay in a config whose switch states `False` and are not used then.
    #[new]
    #[pyo3(signature = (ionosphere=None, troposphere=None), text_signature = "(ionosphere=True, troposphere=True)")]
    fn new(ionosphere: Option<bool>, troposphere: Option<bool>) -> Self {
        Self {
            ionosphere,
            troposphere,
        }
    }

    /// Whether to apply the GPS Klobuchar ionosphere correction.
    #[getter]
    fn ionosphere(&self) -> bool {
        self.to_core().ionosphere
    }

    /// Whether to apply the Saastamoinen/Niell troposphere correction.
    #[getter]
    fn troposphere(&self) -> bool {
        self.to_core().troposphere
    }

    fn __repr__(&self) -> String {
        let corrections = self.to_core();
        format!(
            "SppCorrections(ionosphere={}, troposphere={})",
            corrections.ionosphere, corrections.troposphere
        )
    }
}

/// Refuse surface weather beside a stated troposphere model that does not read it.
pub(crate) fn check_met_is_read(
    owner: &str,
    corrections: Corrections,
    met: SurfaceMet,
    stated_model: Option<TroposphereModel>,
) -> PyResult<()> {
    if corrections.troposphere
        && stated_model == Some(TroposphereModel::Rtklib)
        && met != SurfaceMet::UNSTATED
    {
        return Err(PyValueError::new_err(format!(
            "{owner}met is not used: the stated troposphere_model RTKLIB does not read it"
        )));
    }
    Ok(())
}

/// How a solve corrects the ionosphere of Galileo satellites.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GalileoDelay {
    NequickG,
    /// NeQuick-G where the navigation product of the source has coefficients.
    OfProduct,
    /// The GPS Klobuchar set or an SBAS grid.
    Other,
}

impl GalileoDelay {
    fn of_inputs(galileo_nequick: Option<GalileoNequickCoeffs>, has_sbas_grid: bool) -> Self {
        match galileo_nequick {
            _ if has_sbas_grid => Self::Other,
            Some(GalileoNequickCoeffs::USE_GPS_KLOBUCHAR) => Self::Other,
            Some(_) => Self::NequickG,
            None => Self::OfProduct,
        }
    }
}

/// How one solve corrects the ionosphere.
#[derive(Clone, Copy)]
pub(crate) struct IonosphereSwitch {
    on: bool,
    galileo: GalileoDelay,
    t_rx_j2000_s: f64,
}

impl IonosphereSwitch {
    pub(crate) fn new(
        on: bool,
        galileo_nequick: Option<GalileoNequickCoeffs>,
        has_sbas_grid: bool,
        t_rx_j2000_s: f64,
    ) -> Self {
        Self {
            on,
            galileo: GalileoDelay::of_inputs(galileo_nequick, has_sbas_grid),
            t_rx_j2000_s,
        }
    }

    pub(crate) fn of(inputs: &SolveInputs) -> Self {
        Self::new(
            inputs.corrections.ionosphere,
            inputs.galileo_nequick,
            inputs.sbas_iono.is_some(),
            inputs.t_rx_j2000_s,
        )
    }

    /// The same for a solve over a product without coefficients.
    pub(crate) fn over_precise_product(mut self) -> Self {
        if self.galileo == GalileoDelay::OfProduct {
            self.galileo = GalileoDelay::Other;
        }
        self
    }
}

/// Refuse a NeQuick-G arithmetic for solves that do not evaluate NeQuick-G,
/// unless each of them states that the ionosphere correction is off.
/// `has_galileo_set_at` says whether the source has coefficients at a receive time.
pub(crate) fn check_nequick_g_arithmetic(
    arithmetic: PyNequickGArithmetic,
    switches: &[IonosphereSwitch],
    has_galileo_set_at: impl Fn(f64) -> bool,
) -> PyResult<()> {
    let corrected = || switches.iter().filter(|switch| switch.on);
    let evaluates = |switch: &IonosphereSwitch| match switch.galileo {
        GalileoDelay::NequickG => true,
        GalileoDelay::OfProduct => has_galileo_set_at(switch.t_rx_j2000_s),
        GalileoDelay::Other => false,
    };
    if arithmetic != PyNequickGArithmetic::default()
        && corrected().next().is_some()
        && !corrected().any(evaluates)
    {
        return Err(PyValueError::new_err(
            "nequick_g_arithmetic is not used: nothing corrects the ionosphere with NeQuick-G",
        ));
    }
    Ok(())
}

/// [`check_nequick_g_arithmetic`] for solves with these inputs over `source`.
pub(crate) fn check_nequick_g_arithmetic_over<'a>(
    arithmetic: PyNequickGArithmetic,
    source: &Bound<'_, PyAny>,
    inputs: impl IntoIterator<Item = &'a SolveInputs>,
) -> PyResult<()> {
    if arithmetic == PyNequickGArithmetic::default() {
        return Ok(());
    }
    let switches: Vec<_> = inputs.into_iter().map(IonosphereSwitch::of).collect();
    with_borrowed_source(source, |source| {
        check_nequick_g_arithmetic(arithmetic, &switches, |time| {
            source.has_galileo_set_at(time)
        })
    })?
}

/// Klobuchar ionosphere coefficients.
///
/// Eight zeros, the default, state no set: a solve takes the one of the navigation
/// product then, as if the argument were left out.
#[pyclass(module = "sidereon._sidereon", name = "SppKlobucharCoeffs")]
#[derive(Clone, Copy)]
pub struct PySppKlobucharCoeffs {
    pub(crate) inner: KlobucharCoeffs,
}

#[pymethods]
impl PySppKlobucharCoeffs {
    /// Create Klobuchar alpha/beta coefficient vectors.
    #[new]
    #[pyo3(signature = (alpha=[0.0; 4], beta=[0.0; 4]))]
    fn new(alpha: [f64; 4], beta: [f64; 4]) -> Self {
        Self {
            inner: KlobucharCoeffs { alpha, beta },
        }
    }

    /// The GPS coefficients of 2004-01-01, which RTKLIB takes where it has no set. They
    /// describe an average ionosphere, not that of the day.
    #[classattr]
    #[allow(non_snake_case)]
    fn GPS_2004_01_01() -> Self {
        Self {
            inner: KlobucharCoeffs::GPS_2004_01_01,
        }
    }

    /// Alpha coefficients.
    #[getter]
    fn alpha(&self) -> [f64; 4] {
        self.inner.alpha
    }

    /// Beta coefficients.
    #[getter]
    fn beta(&self) -> [f64; 4] {
        self.inner.beta
    }

    fn __repr__(&self) -> String {
        format!(
            "SppKlobucharCoeffs(alpha={:?}, beta={:?})",
            self.inner.alpha, self.inner.beta
        )
    }
}

impl PySppKlobucharCoeffs {
    /// The set, unless it is eight zeros.
    pub(crate) fn stated(&self) -> Option<KlobucharCoeffs> {
        (self.inner != KlobucharCoeffs::UNSTATED).then_some(self.inner)
    }
}

/// The surface weather of three optional arguments: `None` where none is stated.
/// Three zeros, which mark that inside the engine, are refused like any other
/// invalid pressure.
pub(crate) fn stated_surface_met(
    pressure_hpa: Option<f64>,
    temperature_k: Option<f64>,
    relative_humidity: Option<f64>,
) -> PyResult<Option<SurfaceMet>> {
    match (pressure_hpa, temperature_k, relative_humidity) {
        (None, None, None) => Ok(None),
        (Some(pressure_hpa), Some(temperature_k), Some(relative_humidity)) => {
            let met = SurfaceMet {
                pressure_hpa,
                temperature_k,
                relative_humidity,
            };
            if met == SurfaceMet::UNSTATED {
                return Err(PyValueError::new_err(
                    "pressure_hpa and temperature_k have to be positive; leave the weather out where none is stated",
                ));
            }
            Ok(Some(met))
        }
        _ => Err(PyValueError::new_err(
            "pressure_hpa, temperature_k and relative_humidity have to be stated together",
        )),
    }
}

/// Surface meteorology for troposphere-corrected SPP.
///
/// Without values no weather is stated: a solve takes the standard atmosphere at
/// the height of the receiver, and the attributes are `None`. Stated values hold at
/// the receiver. One or two of the three, or three zeros, raise `ValueError`.
#[pyclass(module = "sidereon._sidereon", name = "SppSurfaceMet")]
#[derive(Clone, Copy, Default)]
pub struct PySppSurfaceMet {
    inner: SurfaceMet,
}

impl PySppSurfaceMet {
    /// The weather, unless it is the engine's mark for "not stated".
    fn stated(&self) -> Option<SurfaceMet> {
        (self.inner != SurfaceMet::UNSTATED).then_some(self.inner)
    }
}

#[pymethods]
impl PySppSurfaceMet {
    /// Create surface meteorology values.
    #[new]
    #[pyo3(signature = (
        pressure_hpa=None,
        temperature_k=None,
        relative_humidity=None,
    ))]
    fn new(
        pressure_hpa: Option<f64>,
        temperature_k: Option<f64>,
        relative_humidity: Option<f64>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: stated_surface_met(pressure_hpa, temperature_k, relative_humidity)?
                .unwrap_or_default(),
        })
    }

    #[getter]
    fn pressure_hpa(&self) -> Option<f64> {
        self.stated().map(|met| met.pressure_hpa)
    }

    #[getter]
    fn temperature_k(&self) -> Option<f64> {
        self.stated().map(|met| met.temperature_k)
    }

    #[getter]
    fn relative_humidity(&self) -> Option<f64> {
        self.stated().map(|met| met.relative_humidity)
    }

    fn __repr__(&self) -> String {
        if self.stated().is_none() {
            return "SppSurfaceMet()".to_string();
        }
        format!(
            "SppSurfaceMet(pressure_hpa={:.2}, temperature_k={:.2}, relative_humidity={:.3})",
            self.inner.pressure_hpa, self.inner.temperature_k, self.inner.relative_humidity
        )
    }
}

/// Opt-in Huber/IRLS robust reweighting for an SPP solve.
///
/// Pass an instance as `SppConfig(robust=...)` to route the solve through the
/// outer iteratively-reweighted least-squares loop in the core
/// ([`sidereon_core::positioning::RobustConfig`]): a warm start at the static
/// variance weights (bit-identical to the non-robust solve), then resolves that
/// rebuild each weight as `inverse_variance * huber(residual / scale)`, with a
/// floored MAD scale. The loop settles when the position moves less than
/// `outer_tol_m` and the selection holds (status `selection_settled`); a loop
/// that returns to an earlier state without settling stops with
/// `outer_oscillation`, and one that reaches `max_outer` solves with
/// `outer_budget_exhausted`; neither has converged. With no `robust` config the
/// solve is byte-identical to the static path. The defaults match the core
/// `RobustConfig::default()` (textbook `huber_k = 1.345`; `max_outer = 100`, a
/// safety cap rather than a working budget, so the reweighting runs to its
/// settled fixed point).
#[pyclass(module = "sidereon._sidereon", name = "SppRobustConfig")]
#[derive(Clone, Copy, Default)]
pub struct PySppRobustConfig {
    pub(crate) inner: RobustConfig,
}

impl PySppRobustConfig {
    pub(crate) fn inner(&self) -> RobustConfig {
        self.inner
    }
}

#[pymethods]
impl PySppRobustConfig {
    /// Create a Huber/IRLS robust reweighting config. Omitted fields take the
    /// core `RobustConfig` defaults.
    #[new]
    #[pyo3(signature = (
        huber_k=RobustConfig::default().huber_k,
        scale_floor_m=RobustConfig::default().scale_floor_m,
        max_outer=RobustConfig::default().max_outer,
        outer_tol_m=RobustConfig::default().outer_tol_m,
    ))]
    fn new(huber_k: f64, scale_floor_m: f64, max_outer: usize, outer_tol_m: f64) -> Self {
        let mut inner = RobustConfig::default();
        inner.huber_k = huber_k;
        inner.scale_floor_m = scale_floor_m;
        inner.max_outer = max_outer;
        inner.outer_tol_m = outer_tol_m;
        Self { inner }
    }

    /// Huber tuning constant `k`; residuals scaled below this keep full weight.
    #[getter]
    fn huber_k(&self) -> f64 {
        self.inner.huber_k
    }

    /// Floor (metres) on the MAD robust scale.
    #[getter]
    fn scale_floor_m(&self) -> f64 {
        self.inner.scale_floor_m
    }

    /// Maximum total outer solves (the warm start plus reweighted resolves), a
    /// cap the reweighting reaches only when it does not settle.
    #[getter]
    fn max_outer(&self) -> usize {
        self.inner.max_outer
    }

    /// Outer-loop position L2 step tolerance (metres).
    #[getter]
    fn outer_tol_m(&self) -> f64 {
        self.inner.outer_tol_m
    }

    fn __repr__(&self) -> String {
        format!(
            "SppRobustConfig(huber_k={}, scale_floor_m={}, max_outer={}, outer_tol_m={})",
            self.inner.huber_k,
            self.inner.scale_floor_m,
            self.inner.max_outer,
            self.inner.outer_tol_m
        )
    }
}

/// Which pseudorange an SPP or static solve reads, mirroring the core
/// `PseudorangeCode`. The broadcast single-frequency group delay (GPS/QZSS
/// TGD, Galileo BGD, BeiDou TGD1) applies to single-frequency code only, as
/// RTKLIB `prange` applies it to `P1` and none under `IFLC`.
#[pyclass(module = "sidereon._sidereon", name = "PseudorangeCode", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyPseudorangeCode {
    /// A single-frequency code (L1 C/A, E1, B1I): the group delay applies.
    SINGLE_FREQUENCY,
    /// The ionosphere-free combination: no group delay applies.
    IONOSPHERE_FREE,
}

#[pymethods]
impl PyPseudorangeCode {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

crate::engine_default!(PyPseudorangeCode: sidereon_core::positioning::PseudorangeCode = sidereon_core::positioning::PseudorangeCode::default(), [SINGLE_FREQUENCY, IONOSPHERE_FREE]);

#[pyclass(module = "sidereon._sidereon", name = "QzssClock", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyQzssClock {
    GPS,
    SEPARATE,
}

crate::engine_default!(PyQzssClock: sidereon_core::positioning::QzssClock = sidereon_core::positioning::QzssClock::default(), [GPS, SEPARATE]);

impl From<PyQzssClock> for QzssClock {
    fn from(value: PyQzssClock) -> Self {
        match value {
            PyQzssClock::GPS => Self::Gps,
            PyQzssClock::SEPARATE => Self::Separate,
        }
    }
}

impl From<QzssClock> for PyQzssClock {
    fn from(value: QzssClock) -> Self {
        match value {
            QzssClock::Gps => Self::GPS,
            QzssClock::Separate => Self::SEPARATE,
        }
    }
}

#[pymethods]
impl PyQzssClock {
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::GPS => "gps",
            Self::SEPARATE => "separate",
        }
    }

    fn __repr__(&self) -> String {
        format!("QzssClock.{}", self.label().to_ascii_uppercase())
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

#[pyclass(module = "sidereon._sidereon", name = "TroposphereModel", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyTroposphereModel {
    RTKLIB,
    SAASTAMOINEN_NIELL,
}

crate::engine_default!(PyTroposphereModel: sidereon_core::positioning::TroposphereModel = sidereon_core::positioning::TroposphereModel::default(), [RTKLIB, SAASTAMOINEN_NIELL]);

impl From<PyTroposphereModel> for TroposphereModel {
    fn from(value: PyTroposphereModel) -> Self {
        match value {
            PyTroposphereModel::RTKLIB => Self::Rtklib,
            PyTroposphereModel::SAASTAMOINEN_NIELL => Self::SaastamoinenNiell,
        }
    }
}

impl From<TroposphereModel> for PyTroposphereModel {
    fn from(value: TroposphereModel) -> Self {
        match value {
            TroposphereModel::Rtklib => Self::RTKLIB,
            TroposphereModel::SaastamoinenNiell => Self::SAASTAMOINEN_NIELL,
        }
    }
}

#[pymethods]
impl PyTroposphereModel {
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::RTKLIB => "rtklib",
            Self::SAASTAMOINEN_NIELL => "saastamoinen_niell",
        }
    }

    fn __repr__(&self) -> String {
        format!("TroposphereModel.{}", self.label().to_ascii_uppercase())
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyPseudorangeCode> for PseudorangeCode {
    fn from(code: PyPseudorangeCode) -> Self {
        match code {
            PyPseudorangeCode::SINGLE_FREQUENCY => PseudorangeCode::SingleFrequency,
            PyPseudorangeCode::IONOSPHERE_FREE => PseudorangeCode::IonosphereFree,
        }
    }
}

impl From<PseudorangeCode> for PyPseudorangeCode {
    fn from(code: PseudorangeCode) -> Self {
        match code {
            PseudorangeCode::SingleFrequency => PyPseudorangeCode::SINGLE_FREQUENCY,
            PseudorangeCode::IonosphereFree => PyPseudorangeCode::IONOSPHERE_FREE,
        }
    }
}

/// Broadcast Galileo NeQuick-G coefficients.
#[pyclass(
    module = "sidereon._sidereon",
    name = "GalileoNequickCoeffs",
    frozen,
    get_all
)]
#[derive(Clone, Copy)]
pub(crate) struct PyGalileoNequickCoeffs {
    ai0: f64,
    ai1: f64,
    ai2: f64,
}

impl PyGalileoNequickCoeffs {
    pub(crate) fn from_core(set: GalileoNequickCoeffs) -> Self {
        Self {
            ai0: set.ai0,
            ai1: set.ai1,
            ai2: set.ai2,
        }
    }

    pub(crate) fn to_core(self) -> GalileoNequickCoeffs {
        GalileoNequickCoeffs {
            ai0: self.ai0,
            ai1: self.ai1,
            ai2: self.ai2,
        }
    }
}

#[pymethods]
impl PyGalileoNequickCoeffs {
    #[new]
    fn new(ai0: f64, ai1: f64, ai2: f64) -> Self {
        Self { ai0, ai1, ai2 }
    }
}

/// The `galileo_nequick` argument: coefficients, or the word for the GPS set.
#[derive(FromPyObject)]
enum GalileoNequickArg {
    Coefficients(PyGalileoNequickCoeffs),
    Model(PyGalileoIonosphereModel),
}

impl GalileoNequickArg {
    /// `None` leaves the choice to the navigation product.
    fn to_core(&self) -> PyResult<Option<GalileoNequickCoeffs>> {
        match self {
            Self::Coefficients(c) => Ok(Some(c.to_core())),
            Self::Model(PyGalileoIonosphereModel::GPS_KLOBUCHAR) => {
                Ok(Some(GalileoNequickCoeffs::USE_GPS_KLOBUCHAR))
            }
            Self::Model(PyGalileoIonosphereModel::BROADCAST) => Ok(None),
            Self::Model(PyGalileoIonosphereModel::NEQUICK_G) => Err(PyValueError::new_err(
                "galileo_nequick: state the GalileoNequickCoeffs for NeQuick-G",
            )),
        }
    }
}

/// The models and switches that the caller of a constructor named, whatever their
/// value.
#[derive(Clone, Copy, Default)]
pub(crate) struct StatedModels {
    pub(crate) qzss_clock: bool,
    pub(crate) troposphere_model: bool,
    pub(crate) ionosphere: bool,
    pub(crate) troposphere: bool,
    pub(crate) with_geodetic: bool,
}

/// An argument that was given; its default is `None`.
pub(crate) fn given<'py, T: FromPyObject<'py>>(value: &Bound<'py, PyAny>) -> PyResult<Option<T>> {
    value.extract().map(Some)
}

/// Complete typed input bundle for an SPP solve.
#[pyclass(module = "sidereon._sidereon", name = "SppConfig")]
pub struct PySppConfig {
    inputs: SolveInputs,
    receive_epoch: Option<ExactEpoch>,
    stated: StatedModels,
    /// Built by an observation assembly, not by the caller.
    assembled: bool,
    with_geodetic: bool,
}

#[pymethods]
impl PySppConfig {
    /// Create a complete SPP solve configuration.
    ///
    /// `klobuchar`, `beidou_klobuchar`, `galileo_nequick` and `sbas_iono` belong
    /// to the ionosphere correction, `met` and `troposphere_model` to the
    /// troposphere correction. Both corrections are on unless `corrections` states
    /// them as off; with the switch stated as `False` the values are kept and not
    /// used. With the correction on, the coefficients of another model beside
    /// `sbas_iono`, and `met` beside a stated `troposphere_model` of `RTKLIB`, raise
    /// `ValueError`: nothing reads them. An ionosphere-free `pseudorange_code` has no
    /// ionosphere delay left to correct, so it raises `ValueError` until `corrections`
    /// states `ionosphere=False`.
    ///
    /// Each set that is left out, or eight zeros, is the one the navigation product of
    /// the source states for the reception time. Where neither states a set, BeiDou,
    /// Galileo, QZSS and NavIC take the GPS set, and a solve without a GPS set raises
    /// `SolveError`. `SppKlobucharCoeffs.GPS_2004_01_01` is a set to state then. The
    /// delay of the BeiDou set is that on B1I. `galileo_nequick` takes the coefficients
    /// of NeQuick-G or `GalileoIonosphereModel.GPS_KLOBUCHAR`, which corrects Galileo
    /// with the GPS set and saves the few milliseconds that NeQuick-G takes for an epoch.
    #[new]
    #[pyo3(signature = (
        observations,
        t_rx_j2000_s,
        t_rx_second_of_day_s,
        day_of_year,
        initial_guess,
        corrections=None,
        klobuchar=None,
        glonass_channels=None,
        met=None,
        with_geodetic=None,
        robust=None,
        pseudorange_code=PyPseudorangeCode::default(),
        qzss_clock=None,
        troposphere_model=None,
        galileo_nequick=None,
        beidou_klobuchar=None,
        sbas_iono=None,
    ), text_signature = "(observations, t_rx_j2000_s, t_rx_second_of_day_s, day_of_year, initial_guess, corrections=None, klobuchar=None, glonass_channels=None, met=None, with_geodetic=True, robust=None, pseudorange_code=..., qzss_clock=..., troposphere_model=..., galileo_nequick=None, beidou_klobuchar=None, sbas_iono=None)")]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        observations: Vec<Py<PySppObservation>>,
        t_rx_j2000_s: f64,
        t_rx_second_of_day_s: f64,
        day_of_year: f64,
        initial_guess: [f64; 4],
        corrections: Option<Py<PySppCorrections>>,
        klobuchar: Option<Py<PySppKlobucharCoeffs>>,
        glonass_channels: Option<BTreeMap<u8, i8>>,
        met: Option<Py<PySppSurfaceMet>>,
        #[pyo3(from_py_with = given)] with_geodetic: Option<bool>,
        robust: Option<Py<PySppRobustConfig>>,
        pseudorange_code: PyPseudorangeCode,
        #[pyo3(from_py_with = given)] qzss_clock: Option<PyQzssClock>,
        #[pyo3(from_py_with = given)] troposphere_model: Option<PyTroposphereModel>,
        galileo_nequick: Option<GalileoNequickArg>,
        beidou_klobuchar: Option<Py<PySppKlobucharCoeffs>>,
        sbas_iono: Option<Py<crate::sbas_ssr::PySbasIonoGrid>>,
    ) -> PyResult<Self> {
        let switches =
            option_py_or_default(py, corrections.as_ref(), |value| *value, Default::default);
        let stated = StatedModels {
            qzss_clock: qzss_clock.is_some(),
            troposphere_model: troposphere_model.is_some(),
            ionosphere: switches.ionosphere.is_some(),
            troposphere: switches.troposphere.is_some(),
            with_geodetic: with_geodetic.is_some(),
        };
        if pseudorange_code == PyPseudorangeCode::IONOSPHERE_FREE && switches.to_core().ionosphere {
            return Err(PyValueError::new_err(
                "corrections: an ionosphere-free pseudorange_code has no ionosphere delay \
                 left to correct; state SppCorrections(ionosphere=False)",
            ));
        }
        let qzss_clock = qzss_clock.unwrap_or_default();
        let troposphere_model = troposphere_model.unwrap_or_default();
        let observations = observations
            .iter()
            .map(|obs| obs.borrow(py).to_core())
            .collect();
        let klobuchar = klobuchar.and_then(|cfg| cfg.borrow(py).stated());
        let beidou_klobuchar = beidou_klobuchar.and_then(|cfg| cfg.borrow(py).stated());
        let galileo_nequick = galileo_nequick
            .map(|galileo| galileo.to_core())
            .transpose()?
            .flatten();
        let sbas_iono = sbas_iono.map(|grid| grid.borrow(py).inner.clone());
        let met = option_py_or_default(
            py,
            met.as_ref(),
            |value| value.inner,
            || PySppSurfaceMet::default().inner,
        );
        if switches.to_core().ionosphere && sbas_iono.is_some() {
            for (name, given) in [
                ("klobuchar", klobuchar.is_some()),
                ("galileo_nequick", galileo_nequick.is_some()),
                ("beidou_klobuchar", beidou_klobuchar.is_some()),
            ] {
                if given {
                    return Err(PyValueError::new_err(format!(
                        "{name} is not used: sbas_iono corrects the ionosphere of every satellite"
                    )));
                }
            }
        }
        check_met_is_read(
            "",
            switches.to_core(),
            met,
            stated.troposphere_model.then(|| troposphere_model.into()),
        )?;
        let robust = robust.map(|cfg| cfg.borrow(py).inner);
        let inputs = SolveInputs {
            observations,
            t_rx_j2000_s,
            t_rx_second_of_day_s,
            day_of_year,
            initial_guess,
            corrections: switches.to_core(),
            klobuchar: klobuchar.unwrap_or(KlobucharCoeffs::UNSTATED),
            beidou_klobuchar,
            galileo_nequick,
            sbas_iono,
            glonass_channels: glonass_channels.unwrap_or_default(),
            met,
            robust,
            pseudorange_code: pseudorange_code.into(),
            qzss_clock: qzss_clock.into(),
            troposphere_model: troposphere_model.into(),
        };
        Ok(Self {
            inputs,
            receive_epoch: None,
            stated,
            assembled: false,
            with_geodetic: with_geodetic
                .unwrap_or(sidereon_core::positioning::DEFAULT_WITH_GEODETIC),
        })
    }

    /// The stated GPS set, or `None`.
    #[getter]
    fn klobuchar(&self) -> Option<PySppKlobucharCoeffs> {
        let set = PySppKlobucharCoeffs {
            inner: self.inputs.klobuchar,
        };
        set.stated().map(|inner| PySppKlobucharCoeffs { inner })
    }

    #[getter]
    fn beidou_klobuchar(&self) -> Option<PySppKlobucharCoeffs> {
        self.inputs
            .beidou_klobuchar
            .map(|inner| PySppKlobucharCoeffs { inner })
    }

    #[getter]
    fn sbas_iono(&self) -> Option<crate::sbas_ssr::PySbasIonoGrid> {
        self.inputs
            .sbas_iono
            .clone()
            .map(|inner| crate::sbas_ssr::PySbasIonoGrid { inner })
    }

    /// The Galileo coefficients, `GalileoIonosphereModel.GPS_KLOBUCHAR` where the GPS
    /// set is stated for Galileo, or `None`.
    #[getter]
    fn galileo_nequick<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.inputs
            .galileo_nequick
            .map(|c| {
                if c == GalileoNequickCoeffs::USE_GPS_KLOBUCHAR {
                    PyGalileoIonosphereModel::GPS_KLOBUCHAR.into_bound_py_any(py)
                } else {
                    PyGalileoNequickCoeffs::new(c.ai0, c.ai1, c.ai2).into_bound_py_any(py)
                }
            })
            .transpose()
    }

    #[getter]
    fn observations(&self) -> Vec<PySppObservation> {
        self.inputs
            .observations
            .iter()
            .map(PySppObservation::from_core)
            .collect()
    }

    /// Which pseudorange the observations carry; the broadcast group delay
    /// applies to single-frequency code only.
    #[getter]
    fn pseudorange_code(&self) -> PyPseudorangeCode {
        self.inputs.pseudorange_code.into()
    }

    #[getter]
    fn qzss_clock(&self) -> PyQzssClock {
        self.inputs.qzss_clock.into()
    }

    #[getter]
    fn troposphere_model(&self) -> PyTroposphereModel {
        self.inputs.troposphere_model.into()
    }

    /// Number of observations in this solve.
    #[getter]
    fn observation_count(&self) -> usize {
        self.inputs.observations.len()
    }

    #[getter]
    fn t_rx_j2000_s(&self) -> f64 {
        self.inputs.t_rx_j2000_s
    }

    #[getter]
    fn t_rx_second_of_day_s(&self) -> f64 {
        self.inputs.t_rx_second_of_day_s
    }

    #[getter]
    fn day_of_year(&self) -> f64 {
        self.inputs.day_of_year
    }

    #[getter]
    fn initial_guess(&self) -> [f64; 4] {
        self.inputs.initial_guess
    }

    #[getter]
    fn with_geodetic(&self) -> bool {
        self.with_geodetic
    }

    /// The opt-in Huber/IRLS robust reweighting config for this solve, or `None`
    /// when the solve runs the static elevation-weighted path.
    #[getter]
    fn robust(&self) -> Option<PySppRobustConfig> {
        self.inputs.robust.map(|inner| PySppRobustConfig { inner })
    }

    /// GLONASS FDMA frequency channels for this solve, as a dict mapping each
    /// GLONASS slot/PRN (int) to its channel number `k` (int). Empty unless
    /// `glonass_channels` was supplied at construction.
    #[getter]
    fn glonass_channels(&self) -> BTreeMap<u8, i8> {
        self.inputs.glonass_channels.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "SppConfig(observations={}, t_rx_j2000_s={:.3}, with_geodetic={}, qzss_clock={}, troposphere_model={})",
            self.inputs.observations.len(),
            self.inputs.t_rx_j2000_s,
            self.with_geodetic,
            PyQzssClock::from(self.inputs.qzss_clock).label(),
            PyTroposphereModel::from(self.inputs.troposphere_model).label()
        )
    }
}

impl PySppConfig {
    /// The `with_geodetic` flag, for reuse by sibling solvers (DGNSS, FDE).
    pub(crate) fn with_geodetic_flag(&self) -> bool {
        self.with_geodetic
    }

    /// The corrections the caller switched on in this config: none for one that
    /// an observation assembly built, and not one that is on by default.
    pub(crate) fn requested_corrections(&self) -> Corrections {
        let stated = |switch: bool, on: bool| !self.assembled && switch && on;
        Corrections {
            ionosphere: stated(self.stated.ionosphere, self.inputs.corrections.ionosphere),
            troposphere: stated(self.stated.troposphere, self.inputs.corrections.troposphere),
        }
    }

    /// Whether the config has no observations or the given ones, in any order.
    /// Raises `ValueError` for a row whose satellite cannot be read.
    pub(crate) fn observes_none_or(&self, rows: &[(String, f64)]) -> PyResult<bool> {
        let own = &self.inputs.observations;
        if own.is_empty() {
            return Ok(true);
        }
        let rows = rows
            .iter()
            .map(|(token, code)| Ok((parse_satellite_token(token)?, *code)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(own.len() == rows.len()
            && rows.iter().all(|(satellite, code)| {
                own.iter()
                    .any(|row| row.pseudorange_m == *code && row.satellite_id == *satellite)
            }))
    }

    /// Whether an observation assembly built the config.
    pub(crate) fn is_assembled(&self) -> bool {
        self.assembled
    }

    /// Refuse the stated settings that `solve_rtklib` does not read and the engine
    /// cannot tell from their defaults.
    fn check_read_by_rtklib(&self) -> PyResult<()> {
        let unread = [
            ("troposphere_model", self.stated.troposphere_model),
            ("qzss_clock", self.stated.qzss_clock),
            ("with_geodetic", self.stated.with_geodetic),
        ];
        match unread.iter().find(|(_, stated)| *stated) {
            Some((name, _)) => Err(PyValueError::new_err(format!(
                "config: {name} is not used: solve_rtklib does not read it"
            ))),
            None => Ok(()),
        }
    }

    /// The settings of this config that `solve_rtklib` may have refused.
    fn unread_by_rtklib(&self) -> Vec<&'static str> {
        let inputs = &self.inputs;
        let on = inputs.corrections.ionosphere;
        [
            ("met", inputs.met != SurfaceMet::UNSTATED),
            ("robust", inputs.robust.is_some()),
            ("sbas_iono", on && inputs.sbas_iono.is_some()),
            ("beidou_klobuchar", on && inputs.beidou_klobuchar.is_some()),
            ("galileo_nequick", on && inputs.galileo_nequick.is_some()),
            ("glonass_channels", !inputs.glonass_channels.is_empty()),
        ]
        .into_iter()
        .filter_map(|(name, stated)| stated.then_some(name))
        .collect()
    }

    /// Whether the config has coefficients or a grid of its own.
    pub(crate) fn states_ionosphere_model(&self) -> bool {
        self.inputs.sbas_iono.is_some()
            || self.inputs.galileo_nequick.is_some()
            || self.inputs.beidou_klobuchar.is_some()
            || self.inputs.klobuchar != KlobucharCoeffs::UNSTATED
    }

    pub(crate) fn stated_models(&self) -> StatedModels {
        self.stated
    }

    pub(crate) fn to_inputs(&self) -> SolveInputs {
        self.inputs.clone()
    }

    /// The inputs of a solve over `source`: with the ionosphere grid of an
    /// `SbasCorrectedEphemeris` where the config states neither coefficients nor a grid.
    pub(crate) fn inputs_over(&self, source: &Bound<'_, PyAny>) -> PyResult<SolveInputs> {
        let inputs = self.to_inputs();
        if self.states_ionosphere_model() {
            return Ok(inputs);
        }
        with_sbas_grid(inputs, self.stated.ionosphere, source)
    }

    /// As [`Self::inputs_over`], with the exact receive epoch where the config has one.
    pub(crate) fn epoch_over(&self, source: &Bound<'_, PyAny>) -> PyResult<SppEpoch> {
        Ok(SppEpoch {
            inputs: self.inputs_over(source)?,
            receive_epoch: self.receive_epoch,
            with_geodetic: self.with_geodetic,
        })
    }
}

/// `inputs` with the ionosphere grid of an `SbasCorrectedEphemeris`, where its store holds a
/// usable one at the receive time. `stated` says whether the switch of the correction is the
/// caller's, which then stays as it is.
pub(crate) fn with_sbas_grid(
    mut inputs: SolveInputs,
    stated: bool,
    source: &Bound<'_, PyAny>,
) -> PyResult<SolveInputs> {
    if let Ok(sbas) = source.extract::<PyRef<'_, crate::sbas_ssr::PySbasCorrectedEphemeris>>() {
        let py = source.py();
        let stated = stated.then_some(inputs.corrections.ionosphere);
        let broadcast = sbas.broadcast.try_borrow(py)?;
        let store = sbas.store.try_borrow(py)?;
        sbas.source(&broadcast, &store)
            .apply_ionosphere(&mut inputs, stated);
    }
    Ok(inputs)
}

pub(crate) fn check_coarse_search_seeds(coarse_search_seeds: Option<usize>) -> PyResult<()> {
    if coarse_search_seeds == Some(0) {
        return Err(PyValueError::new_err(
            "coarse_search_seeds must be a positive integer",
        ));
    }
    Ok(())
}

/// Build the SPP solve policy from the boundary's optional gates: the
/// receiver-solution validation gates and a cold-start coarse-search seed
/// count. A non-positive `max_pdop` or a zero `coarse_search_seeds` is rejected
/// here rather than silently ignored. `validation` supplies every gate at once;
/// a gate given on its own beside it has to state the same value. The core
/// validates the resolved gates and refuses malformed ones with a typed
/// `SolutionValidationError::InvalidOptions`.
#[allow(clippy::too_many_arguments)]
fn build_policy(
    max_pdop: Option<f64>,
    coarse_search_seeds: Option<usize>,
    max_gdop: Option<f64>,
    min_plausible_radius_m: Option<f64>,
    max_plausible_radius_m: Option<f64>,
    max_converged_residual_rms_m: Option<f64>,
    validation: Option<&PySolutionValidationOptions>,
) -> PyResult<SolvePolicy> {
    if let Some(pdop) = max_pdop {
        if !(pdop.is_finite() && pdop > 0.0) {
            return Err(PyValueError::new_err(format!(
                "max_pdop must be a positive finite number, got {pdop}"
            )));
        }
    }
    check_coarse_search_seeds(coarse_search_seeds)?;
    let validation = resolve_validation_options(
        max_pdop,
        max_gdop,
        min_plausible_radius_m,
        max_plausible_radius_m,
        max_converged_residual_rms_m,
        validation,
    )?;
    Ok(SolvePolicy {
        validation,
        coarse_search_seeds,
    })
}

/// The solve policy of a function that takes its limits as `validation` only.
pub(crate) fn solve_policy(
    coarse_search_seeds: Option<usize>,
    validation: Option<&PySolutionValidationOptions>,
) -> PyResult<SolvePolicy> {
    build_policy(
        None,
        coarse_search_seeds,
        None,
        None,
        None,
        None,
        validation,
    )
}

fn parse_satellite_token(token: &str) -> PyResult<GnssSatelliteId> {
    GnssSatelliteId::from_str(token)
        .map_err(|_| PyValueError::new_err(format!("invalid satellite token: {token}")))
}

#[allow(clippy::too_many_arguments)]
fn rinex_spp_options(
    py: Python<'_>,
    obs: Option<&PyRinexObs>,
    signal_policy: Option<&PySignalPolicy>,
    corrections: Option<&PySppCorrections>,
    initial_guess: Option<[f64; 4]>,
    satellites: Option<Vec<String>>,
    met: Option<&PySppSurfaceMet>,
    robust: Option<&PySppRobustConfig>,
    qzss_clock: PyQzssClock,
    troposphere_model: PyTroposphereModel,
) -> PyResult<RinexSppOptions> {
    let mut options = match (signal_policy, obs) {
        (Some(policy), obs) => {
            RinexSppOptions::new(policy.resolve(obs.map(|obs| obs.inner().header().version))?)
        }
        (None, Some(obs)) => RinexSppOptions::default_for(obs.inner())
            .map_err(|err| crate::spp_error_detail::rinex_spp_error(py, err))?,
        (None, None) => RinexSppOptions::new(CoreSignalPolicy::rtcm_default()),
    };
    if let Some(corrections) = corrections {
        options = options.with_corrections(corrections.to_core());
    }
    if let Some(initial_guess) = initial_guess {
        options = options.with_initial_guess(initial_guess);
    }
    if let Some(satellites) = satellites {
        if satellites.is_empty() {
            return Err(PyValueError::new_err("satellites must not be empty"));
        }
        let parsed = satellites
            .iter()
            .map(|sat| parse_satellite_token(sat))
            .collect::<PyResult<BTreeSet<_>>>()?;
        options = options.with_satellites(parsed);
    }
    if let Some(met) = met {
        options = options.with_surface_met(met.inner);
    }
    if let Some(robust) = robust {
        options = options.with_robust(Some(robust.inner()));
    }
    options = options
        .with_qzss_clock(qzss_clock.into())
        .with_troposphere_model(troposphere_model.into());
    Ok(options)
}

/// Broadcast ionosphere model for Galileo code measurements.
#[pyclass(
    module = "sidereon._sidereon",
    name = "GalileoIonosphereModel",
    eq,
    eq_int,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyGalileoIonosphereModel {
    /// The GPS Klobuchar set.
    GPS_KLOBUCHAR,
    /// NeQuick-G. An epoch with a Galileo pseudorange and without coefficients in
    /// effect is refused.
    NEQUICK_G,
    /// NeQuick-G where the navigation product has coefficients in effect, otherwise the
    /// GPS Klobuchar set. The default.
    BROADCAST,
}

#[pymethods]
impl PyGalileoIonosphereModel {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

crate::engine_default!(PyGalileoIonosphereModel: sidereon_core::positioning::GalileoIonosphereModel = sidereon_core::positioning::GalileoIonosphereModel::default(), [GPS_KLOBUCHAR, NEQUICK_G, BROADCAST]);

impl From<PyGalileoIonosphereModel> for GalileoIonosphereModel {
    fn from(value: PyGalileoIonosphereModel) -> Self {
        match value {
            PyGalileoIonosphereModel::GPS_KLOBUCHAR => Self::GpsKlobuchar,
            PyGalileoIonosphereModel::NEQUICK_G => Self::NequickG,
            PyGalileoIonosphereModel::BROADCAST => Self::Broadcast,
        }
    }
}

/// Options for assembling RINEX OBS or RTCM MSM epochs into SPP inputs.
#[pyclass(module = "sidereon._sidereon", name = "RinexSppOptions")]
pub struct PyRinexSppOptions {
    inner: RinexSppOptions,
    stated: StatedModels,
}

#[pymethods]
impl PyRinexSppOptions {
    /// Build SPP assembly options.
    ///
    /// If `signal_policy` is omitted, the default policy for the RINEX version of `obs`
    /// is used, and without `obs` the one for RTCM. A policy replaces the codes of the
    /// systems it names and keeps those of the others. If `initial_guess` is omitted, the RINEX
    /// header `APPROX POSITION XYZ` value seeds the receiver position. If
    /// `corrections`, or a switch of it, is omitted, the correction is applied. With
    /// a switch stated as `False`, `galileo_ionosphere` (ionosphere), `met` and
    /// `troposphere_model` (troposphere) are kept and not used.
    #[new]
    #[pyo3(signature = (
        obs=None,
        signal_policy=None,
        corrections=None,
        initial_guess=None,
        satellites=None,
        met=None,
        robust=None,
        qzss_clock=None,
        troposphere_model=None,
        galileo_ionosphere=PyGalileoIonosphereModel::default(),
    ), text_signature = "(obs=None, signal_policy=None, corrections=None, initial_guess=None, satellites=None, met=None, robust=None, qzss_clock=..., troposphere_model=..., galileo_ionosphere=...)")]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        obs: Option<&PyRinexObs>,
        signal_policy: Option<&PySignalPolicy>,
        corrections: Option<&PySppCorrections>,
        initial_guess: Option<[f64; 4]>,
        satellites: Option<Vec<String>>,
        met: Option<&PySppSurfaceMet>,
        robust: Option<&PySppRobustConfig>,
        #[pyo3(from_py_with = given)] qzss_clock: Option<PyQzssClock>,
        #[pyo3(from_py_with = given)] troposphere_model: Option<PyTroposphereModel>,
        galileo_ionosphere: PyGalileoIonosphereModel,
    ) -> PyResult<Self> {
        let switches = corrections.copied().unwrap_or_default();
        let stated = StatedModels {
            qzss_clock: qzss_clock.is_some(),
            troposphere_model: troposphere_model.is_some(),
            ionosphere: switches.ionosphere.is_some(),
            troposphere: switches.troposphere.is_some(),
            ..StatedModels::default()
        };
        let qzss_clock = qzss_clock.unwrap_or_default();
        let troposphere_model = troposphere_model.unwrap_or_default();
        if let Some(met) = met {
            check_met_is_read(
                "",
                switches.to_core(),
                met.inner,
                stated.troposphere_model.then(|| troposphere_model.into()),
            )?;
        }
        Ok(Self {
            stated,
            inner: rinex_spp_options(
                py,
                obs,
                signal_policy,
                corrections,
                initial_guess,
                satellites,
                met,
                robust,
                qzss_clock,
                troposphere_model,
            )?
            .with_galileo_ionosphere(galileo_ionosphere.into()),
        })
    }

    /// Return a copy with the specified Galileo ionosphere model.
    fn with_galileo_ionosphere(&self, model: PyGalileoIonosphereModel) -> Self {
        Self {
            stated: self.stated,
            inner: self.inner().with_galileo_ionosphere(model.into()),
        }
    }

    #[getter]
    fn galileo_ionosphere(&self) -> PyResult<PyGalileoIonosphereModel> {
        match self.inner.galileo_ionosphere {
            GalileoIonosphereModel::GpsKlobuchar => Ok(PyGalileoIonosphereModel::GPS_KLOBUCHAR),
            GalileoIonosphereModel::NequickG => Ok(PyGalileoIonosphereModel::NEQUICK_G),
            GalileoIonosphereModel::Broadcast => Ok(PyGalileoIonosphereModel::BROADCAST),
            _ => Err(PyValueError::new_err("unknown Galileo ionosphere model")),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "RinexSppOptions(satellites={}, qzss_clock={:?}, troposphere_model={:?})",
            self.inner.satellites.as_ref().map_or(0, BTreeSet::len),
            self.inner.qzss_clock,
            self.inner.troposphere_model
        )
    }

    #[getter]
    fn qzss_clock(&self) -> PyQzssClock {
        self.inner.qzss_clock.into()
    }

    #[getter]
    fn troposphere_model(&self) -> PyTroposphereModel {
        self.inner.troposphere_model.into()
    }
}

impl PyRinexSppOptions {
    fn inner(&self) -> RinexSppOptions {
        self.inner.clone()
    }
}

/// One assembled RINEX OBS epoch and its SPP input bundle.
#[pyclass(module = "sidereon._sidereon", name = "RinexSppEpochInputs")]
pub struct PyRinexSppEpochInputs {
    inner: RinexSppEpochInputs,
    stated: StatedModels,
}

#[pymethods]
impl PyRinexSppEpochInputs {
    /// Solve configuration including the broadcast coefficients for this epoch.
    #[getter]
    fn inputs(&self) -> PySppConfig {
        let (inputs, receive_epoch) = match self.inner.exact_solve_inputs() {
            Some(exact) => (exact.inputs, Some(exact.receive_epoch)),
            None => (self.inner.inputs.clone(), None),
        };
        PySppConfig {
            inputs,
            receive_epoch,
            stated: self.stated,
            assembled: true,
            with_geodetic: sidereon_core::positioning::DEFAULT_WITH_GEODETIC,
        }
    }

    /// Index in the source RINEX observation epoch list.
    #[getter]
    fn epoch_index(&self) -> usize {
        self.inner.epoch_index
    }

    /// Civil epoch exactly as it appears in the RINEX OBS file.
    #[getter]
    fn epoch(&self) -> PyObsEpochTime {
        self.inner.epoch.into()
    }

    /// Whether `epoch` is the instant of the receive time of `inputs`. `time_scale`, a
    /// `TimeScale`, is that of the ephemeris queries; `None` accepts every scale of the
    /// observation files.
    #[pyo3(signature = (time_scale))]
    fn epoch_states_receive_time(&self, time_scale: Option<crate::frames::PyTimeScale>) -> bool {
        self.inner
            .epoch_states_receive_time(time_scale.map(Into::into))
    }

    /// Number of pseudorange observations assembled for this epoch.
    #[getter]
    fn observation_count(&self) -> usize {
        self.inner.inputs.observations.len()
    }

    /// Satellite tokens assembled for this epoch.
    #[getter]
    fn satellites(&self) -> Vec<String> {
        self.inner
            .inputs
            .observations
            .iter()
            .map(|obs| obs.satellite_id.to_string())
            .collect()
    }

    /// Pseudorange observations assembled for this epoch.
    #[getter]
    fn observations(&self) -> Vec<PySppObservation> {
        self.inner
            .inputs
            .observations
            .iter()
            .map(PySppObservation::from_core)
            .collect()
    }

    #[getter]
    fn t_rx_j2000_s(&self) -> f64 {
        self.inner.inputs.t_rx_j2000_s
    }

    #[getter]
    fn t_rx_second_of_day_s(&self) -> f64 {
        self.inner.inputs.t_rx_second_of_day_s
    }

    #[getter]
    fn day_of_year(&self) -> f64 {
        self.inner.inputs.day_of_year
    }

    #[getter]
    fn qzss_clock(&self) -> PyQzssClock {
        self.inner.inputs.qzss_clock.into()
    }

    #[getter]
    fn troposphere_model(&self) -> PyTroposphereModel {
        self.inner.inputs.troposphere_model.into()
    }

    #[getter]
    fn exact_receive_epoch(&self) -> Option<PyExactEpoch> {
        self.inner.exact_solve_inputs().map(|inputs| PyExactEpoch {
            inner: inputs.receive_epoch,
        })
    }

    #[getter]
    fn initial_guess(&self) -> [f64; 4] {
        self.inner.inputs.initial_guess
    }

    fn __repr__(&self) -> String {
        format!(
            "RinexSppEpochInputs(epoch_index={}, observations={})",
            self.inner.epoch_index,
            self.inner.inputs.observations.len()
        )
    }
}

/// One RINEX OBS epoch paired with its SPP solve result.
#[pyclass(module = "sidereon._sidereon", name = "RinexSppEpochSolution")]
pub struct PyRinexSppEpochSolution {
    inner: RinexSppEpochSolution,
}

impl From<RinexSppEpochSolution> for PyRinexSppEpochSolution {
    fn from(inner: RinexSppEpochSolution) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyRinexSppEpochSolution {
    /// Index in the source RINEX observation epoch list.
    #[getter]
    fn epoch_index(&self) -> usize {
        self.inner.epoch_index
    }

    /// Civil epoch exactly as it appears in the RINEX OBS file.
    #[getter]
    fn epoch(&self) -> PyObsEpochTime {
        self.inner.epoch.into()
    }

    /// `True` when this epoch produced a receiver solution.
    #[getter]
    fn solved(&self) -> bool {
        self.inner.solution.is_ok()
    }

    /// Receiver solution for this epoch, or `None` if the epoch did not solve.
    #[getter]
    fn solution(&self) -> Option<PySppSolution> {
        self.inner
            .solution
            .as_ref()
            .ok()
            .cloned()
            .map(PySppSolution::from_solution)
    }

    /// Per-epoch solve error text, or `None` when the epoch solved.
    #[getter]
    fn error(&self) -> Option<String> {
        self.inner.solution.as_ref().err().map(ToString::to_string)
    }

    /// Owned typed detail for a failed solve, or `None` after a successful solve.
    #[getter]
    fn error_detail(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        self.inner
            .solution
            .as_ref()
            .err()
            .map(|error| {
                crate::spp_error_detail::policy_detail(py, error, Some(self.inner.epoch_index), "")
                    .map(Bound::unbind)
            })
            .transpose()
    }

    fn __repr__(&self) -> String {
        format!(
            "RinexSppEpochSolution(epoch_index={}, solved={})",
            self.inner.epoch_index,
            self.inner.solution.is_ok()
        )
    }
}

/// The ionosphere model that corrected the satellites of a system.
#[pyclass(
    module = "sidereon._sidereon",
    name = "AppliedIonosphere",
    eq,
    eq_int,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum PyAppliedIonosphere {
    /// The Klobuchar model with the GPS set.
    GPS_KLOBUCHAR,
    /// The Klobuchar model of the BeiDou interface document with the BeiDou set, scaled
    /// from B1I.
    BEIDOU_KLOBUCHAR,
    /// NeQuick-G with the Galileo coefficients.
    NEQUICK_G,
    /// The Klobuchar model with the QZSS set for the wide area.
    QZSS_WIDE_AREA_KLOBUCHAR,
    /// The Klobuchar model with the QZSS set for the area around Japan.
    QZSS_JAPAN_AREA_KLOBUCHAR,
    /// The Klobuchar model with the NavIC set, scaled from L5.
    NAVIC_KLOBUCHAR,
    /// The SBAS ionosphere grid.
    SBAS_GRID,
}

#[pymethods]
impl PyAppliedIonosphere {
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::GPS_KLOBUCHAR => "gps_klobuchar",
            Self::BEIDOU_KLOBUCHAR => "beidou_klobuchar",
            Self::NEQUICK_G => "nequick_g",
            Self::QZSS_WIDE_AREA_KLOBUCHAR => "qzss_wide_area_klobuchar",
            Self::QZSS_JAPAN_AREA_KLOBUCHAR => "qzss_japan_area_klobuchar",
            Self::NAVIC_KLOBUCHAR => "navic_klobuchar",
            Self::SBAS_GRID => "sbas_grid",
        }
    }

    fn __repr__(&self) -> String {
        format!("AppliedIonosphere.{}", self.label().to_ascii_uppercase())
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl TryFrom<AppliedIonosphere> for PyAppliedIonosphere {
    type Error = PyErr;

    fn try_from(model: AppliedIonosphere) -> PyResult<Self> {
        Ok(match model {
            AppliedIonosphere::GpsKlobuchar => Self::GPS_KLOBUCHAR,
            AppliedIonosphere::BeidouKlobuchar => Self::BEIDOU_KLOBUCHAR,
            AppliedIonosphere::NequickG => Self::NEQUICK_G,
            AppliedIonosphere::QzssWideAreaKlobuchar => Self::QZSS_WIDE_AREA_KLOBUCHAR,
            AppliedIonosphere::QzssJapanAreaKlobuchar => Self::QZSS_JAPAN_AREA_KLOBUCHAR,
            AppliedIonosphere::NavicKlobuchar => Self::NAVIC_KLOBUCHAR,
            AppliedIonosphere::SbasGrid => Self::SBAS_GRID,
            _ => return Err(PyValueError::new_err("unknown ionosphere model")),
        })
    }
}

/// The result of an SPP solve.
///
/// `position` is the ECEF receiver position as a numpy `float64` array of shape
/// `(3,)`, `[x, y, z]` metres; `geodetic` is `(lat_rad, lon_rad, height_m)` or
/// `None`.
#[pyclass(module = "sidereon._sidereon", name = "SppSolution")]
pub struct PySppSolution {
    inner: ReceiverSolution,
}

impl PySppSolution {
    /// Wrap a core receiver solution, for sibling entry points (broadcast SPP,
    /// precise-with-broadcast fallback) that return the same solution shape.
    pub(crate) fn from_solution(inner: ReceiverSolution) -> Self {
        Self { inner }
    }

    pub(crate) fn inner(&self) -> &ReceiverSolution {
        &self.inner
    }
}

#[pymethods]
impl PySppSolution {
    /// ECEF position as a numpy array `[x_m, y_m, z_m]`.
    #[getter]
    fn position<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(
            py,
            &[
                self.inner.position.x_m,
                self.inner.position.y_m,
                self.inner.position.z_m,
            ],
        )
    }

    #[getter]
    fn x_m(&self) -> f64 {
        self.inner.position.x_m
    }

    #[getter]
    fn y_m(&self) -> f64 {
        self.inner.position.y_m
    }

    #[getter]
    fn z_m(&self) -> f64 {
        self.inner.position.z_m
    }

    /// Receiver clock bias in seconds.
    #[getter]
    fn rx_clock_s(&self) -> f64 {
        self.inner.rx_clock_s
    }

    /// Receiver clock drift in seconds per second, when solved from Doppler rows.
    #[getter]
    fn rx_clock_drift_s_s(&self) -> Option<f64> {
        self.inner.rx_clock_drift_s_s
    }

    /// ECEF position covariance in square metres.
    #[getter]
    fn position_covariance_ecef_m2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.position_covariance.ecef_m2)
    }

    /// Local ENU position covariance in square metres.
    #[getter]
    fn position_covariance_enu_m2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.position_covariance.enu_m2)
    }

    /// `(lat_rad, lon_rad, height_m)` if the solve was asked for geodetic.
    #[getter]
    fn geodetic(&self) -> Option<(f64, f64, f64)> {
        self.inner
            .geodetic
            .map(|g| (g.lat_rad, g.lon_rad, g.height_m))
    }

    /// Satellite tokens used in the accepted solution, ascending.
    #[getter]
    fn used_sats(&self) -> Vec<String> {
        self.inner
            .used_sats
            .iter()
            .map(|sat| sat.to_string())
            .collect()
    }

    /// The satellites of `used_sats` whose state the solve extrapolated: the
    /// receive and the transmission epoch both lie outside the records of the
    /// satellite in a precise product. A solve takes a product up to 900 seconds
    /// past its end, where the orbit error can reach decimetres.
    #[getter]
    fn extrapolated_sats(&self) -> Vec<String> {
        self.inner
            .extrapolated_sats
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    /// Post-fit residuals in metres, index-aligned to `used_sats`.
    #[getter]
    fn residuals_m(&self) -> Vec<f64> {
        self.inner.residuals_m.clone()
    }

    /// Root mean square of `residuals_m`, without weights.
    #[getter]
    fn residual_rms_m(&self) -> f64 {
        self.inner.residual_rms_m()
    }

    /// The pseudorange error variance of each used satellite, square metres,
    /// index-aligned to `used_sats`: the RTKLIB `rescode` variance the solve
    /// weighted the satellite by (ephemeris, code-bias, ionosphere, troposphere
    /// and code-error terms), taken at the selection the solution reports.
    /// Residual chi-square fault detection standardizes `residuals_m` by these,
    /// as RTKLIB `valsol` forms `sum (v / sigma)^2`.
    #[getter]
    fn pseudorange_variances_m2(&self) -> Vec<f64> {
        self.inner.pseudorange_variances_m2.clone()
    }

    /// The weight each used satellite carried in the reported solve, inverse
    /// square metres, index-aligned to `used_sats`: `1 /
    /// pseudorange_variances_m2` on the least-squares path, and that inverse
    /// variance times the final Huber factor on the robust path.
    /// `position_covariance_ecef_m2` is `(H^T W H)^-1` with these weights.
    #[getter]
    fn weights(&self) -> Vec<f64> {
        self.inner.weights.clone()
    }

    /// Satellites excluded from the solve as `(satellite, reason)` rows, the
    /// reason being the core `RejectionReason` variant name: `NoEphemeris`,
    /// `NonFinitePseudorange`, `NonPositivePseudorange`, `SsrCorrectionExceedsLimit`,
    /// `LowElevation`, `SbasWithdrawn`, `SbasIonoUncovered` or
    /// `IonosphereCarrierUnresolved`. An ionosphere-corrected solve excludes a
    /// satellite it has no carrier frequency for (a GLONASS satellite with no
    /// channel, or one outside `-7..=6`) with the last reason and solves the
    /// rest of the epoch.
    #[getter]
    fn rejected_sats(&self) -> Vec<(String, &'static str)> {
        rejected_rows(&self.inner.rejected_sats)
    }

    #[getter]
    fn rejected_sats_with_details(&self) -> Vec<PyRejectedSatelliteRow> {
        rejected_rows_with_details(&self.inner.rejected_sats)
    }

    /// Absolute per-constellation receiver clock as `(system, clock_s)` pairs,
    /// one entry per GNSS in the solve in ascending system order. The first
    /// entry's value equals `rx_clock_s` (the reference clock); an inter-system
    /// bias is any other system's clock minus that reference. One entry for a
    /// single-system solve.
    #[getter]
    fn system_clocks_s(&self) -> Vec<(PyGnssSystem, f64)> {
        self.inner
            .system_clocks_s
            .iter()
            .map(|&(sys, clk)| (sys.into(), clk))
            .collect()
    }

    /// The ionosphere model that corrected each system of the solution, as
    /// `(system, AppliedIonosphere)` pairs in ascending system order. Empty for a solve
    /// without the ionosphere correction.
    #[getter]
    fn ionosphere_models(&self) -> PyResult<Vec<(PyGnssSystem, PyAppliedIonosphere)>> {
        self.inner
            .ionosphere_models
            .iter()
            .map(|&(system, model)| Ok((system.into(), model.try_into()?)))
            .collect()
    }

    /// Per-constellation time (clock) DOP as `(system, tdop)` pairs, one entry
    /// per GNSS in the solve in ascending system order. The first entry's value
    /// equals the geometry's scalar `tdop` (the reference clock). One entry for
    /// a single-system solve; empty only when the geometry is rank-deficient.
    #[getter]
    fn system_tdops(&self) -> Vec<(PyGnssSystem, f64)> {
        self.inner
            .system_tdops
            .iter()
            .map(|&(sys, tdop)| (sys.into(), tdop))
            .collect()
    }

    /// Dilution-of-precision diagnostics for the accepted geometry, or `None`
    /// when the geometry was rank-deficient (so no covariance was formed).
    #[getter]
    fn rtklib_single_clock_dop(&self) -> Option<PyDop> {
        self.inner.rtklib_single_clock_dop.clone().map(PyDop::from)
    }

    #[getter]
    fn dop(&self) -> Option<PyDop> {
        self.inner.dop.clone().map(PyDop::from)
    }

    /// Geometry observability and covariance-validation diagnostics.
    #[getter]
    fn geometry_quality(&self) -> PyGeometryQuality {
        self.inner.geometry_quality.into()
    }

    /// How the whole solve ended: `selection_settled` for a solve whose last
    /// least-squares step at a held selection fell below 1e-4 m (or a robust
    /// solve whose position and selection settled), `outer_budget_exhausted`
    /// for a robust solve whose reweighting budget ran out first,
    /// `outer_oscillation` for a robust reweighting that returned to an earlier
    /// state without settling. A robust solve whose last trust-region solve
    /// spent its evaluations reports that solve's own status.
    #[getter]
    fn status(&self) -> &'static str {
        crate::static_positioning::status_label(self.inner.metadata.status)
    }

    /// Whether the solve corrected the ionosphere.
    #[getter]
    fn ionosphere_applied(&self) -> bool {
        self.inner.metadata.ionosphere_applied
    }

    /// Whether the solve corrected the troposphere.
    #[getter]
    fn troposphere_applied(&self) -> bool {
        self.inner.metadata.troposphere_applied
    }

    /// Whether the whole solve converged.
    #[getter]
    fn converged(&self) -> bool {
        self.inner.metadata.converged
    }

    /// Trust-region iterations of every solve plus one per least-squares
    /// step.
    #[getter]
    fn iterations(&self) -> usize {
        self.inner.metadata.iterations
    }

    /// Reweighted solves beyond the first one; 0 for a solve without `robust`.
    #[getter]
    fn outer_iterations(&self) -> usize {
        self.inner.metadata.outer_iterations
    }

    /// The robust scale of the last reweighting in metres, from the median absolute
    /// deviation of the residuals. `None` for a solve without `robust`.
    #[getter]
    fn final_robust_scale_m(&self) -> Option<f64> {
        self.inner.metadata.final_robust_scale_m
    }

    /// Solution degrees of freedom, `used_count - (3 + systems)`.
    #[getter]
    fn redundancy(&self) -> isize {
        self.inner.metadata.redundancy
    }

    /// Whether residual-based RAIM can test the accepted solution.
    #[getter]
    fn raim_checkable(&self) -> bool {
        self.inner.metadata.raim_checkable
    }

    /// The UT1 departure a permissive UT1 policy accepted, `before_coverage`
    /// or `after_coverage`; `None` when every UT1 read was inside the table.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.inner
            .metadata
            .ut1_degraded
            .map(crate::degrade_reason_label)
    }

    fn __repr__(&self) -> String {
        format!(
            "SppSolution(position=[{:.3}, {:.3}, {:.3}], rx_clock_s={:.6e}, used_sats={})",
            self.inner.position.x_m,
            self.inner.position.y_m,
            self.inner.position.z_m,
            self.inner.rx_clock_s,
            self.inner.used_sats.len()
        )
    }
}

#[pyfunction]
fn spp_residual_rms_m(residuals_m: Vec<f64>) -> f64 {
    core_residual_rms(&residuals_m)
}

/// One epoch of a position solve.
#[derive(Clone)]
pub(crate) struct SppEpoch {
    pub(crate) inputs: SolveInputs,
    pub(crate) receive_epoch: Option<ExactEpoch>,
    pub(crate) with_geodetic: bool,
}

impl SppEpoch {
    pub(crate) fn solve(
        self,
        ephemeris: &dyn EphemerisSource,
        policy: SolvePolicy,
    ) -> sidereon::Result<ReceiverSolution> {
        match self.receive_epoch {
            Some(receive_epoch) => sidereon_core::positioning::solve_with_exact_epoch_and_policy(
                ephemeris,
                &ExactSolveInputs {
                    inputs: self.inputs,
                    receive_epoch,
                },
                self.with_geodetic,
                policy,
            )
            .map_err(sidereon::Error::Spp),
            None => sidereon::solve_spp(ephemeris, &self.inputs, self.with_geodetic, policy),
        }
    }

    /// Solve with the trust region of `solver`, at the epoch in seconds.
    fn solve_with(
        self,
        ephemeris: &dyn EphemerisSource,
        policy: SolvePolicy,
        solver: PySolverRecipe,
    ) -> sidereon::Result<ReceiverSolution> {
        sidereon_core::positioning::solve_with_solver_and_policy(
            ephemeris,
            &self.inputs,
            self.with_geodetic,
            solver.into(),
            policy,
        )
        .map_err(sidereon::Error::Spp)
    }

    /// Solve with a strategy for single-point positions, at the epoch in seconds.
    fn estimate(
        self,
        ephemeris: &dyn EphemerisSource,
        policy: SolvePolicy,
        strategy: PyEstimationStrategy,
    ) -> sidereon::Result<ReceiverSolution> {
        match strategy.estimate(EstimateInput::Spp {
            eph: ephemeris,
            inputs: &self.inputs,
            with_geodetic: self.with_geodetic,
            policy,
        }) {
            Ok(EstimateOutput::Spp(solution)) => Ok(*solution),
            Err(EstimateError::Spp(error)) => Err(sidereon::Error::Spp(error)),
            _ => unreachable!("the strategy is one for single-point positions"),
        }
    }
}

/// Solve every epoch over `source`, on several threads with `parallel`. A source that
/// calls a function of the caller takes one thread.
fn solve_epochs(
    source: &Bound<'_, PyAny>,
    epochs: Vec<SppEpoch>,
    parallel: bool,
    policy: SolvePolicy,
    arithmetic: PyNequickGArithmetic,
) -> PyResult<Vec<PySppSolution>> {
    let results = with_source(source, |source| match source.solve_shared(arithmetic) {
        Some(shared) if parallel => epochs
            .into_par_iter()
            .map(|epoch| epoch.solve(&shared, policy))
            .collect::<Vec<_>>(),
        _ => {
            let source = source.solve(arithmetic);
            epochs
                .into_iter()
                .map(|epoch| epoch.solve(&source, policy))
                .collect()
        }
    })?;
    results
        .into_iter()
        .enumerate()
        .map(|(index, result)| {
            result.map(PySppSolution::from_solution).map_err(|error| {
                crate::spp_error_detail::facade_spp_error(
                    source.py(),
                    error,
                    &format!("epoch {index}: "),
                    Some(index),
                )
            })
        })
        .collect()
}

/// Raw codes for satellite placement, keyed by satellite identifier.
#[pyclass(module = "sidereon._sidereon", name = "SppPlacementOptions", frozen)]
struct PySppPlacementOptions {
    pseudoranges_m: BTreeMap<GnssSatelliteId, f64>,
    #[pyo3(get)]
    beidou_if_bias_corrected: bool,
}

#[pymethods]
impl PySppPlacementOptions {
    #[new]
    #[pyo3(signature = (pseudoranges_m, *, beidou_if_bias_corrected=false))]
    fn new(
        pseudoranges_m: BTreeMap<String, f64>,
        beidou_if_bias_corrected: bool,
    ) -> PyResult<Self> {
        let mut codes = BTreeMap::new();
        for (satellite, code) in pseudoranges_m {
            let satellite = crate::ephemeris::parse_sat(&satellite)?;
            if codes.insert(satellite, code).is_some() {
                return Err(PyValueError::new_err(format!(
                    "duplicate satellite {satellite}"
                )));
            }
        }
        Ok(Self {
            pseudoranges_m: codes,
            beidou_if_bias_corrected,
        })
    }

    #[getter]
    fn pseudoranges_m(&self) -> BTreeMap<String, f64> {
        self.pseudoranges_m
            .iter()
            .map(|(satellite, code)| (satellite.to_string(), *code))
            .collect()
    }
}

/// Place satellites using the raw codes while fitting the configured observations.
///
/// With an `SbasCorrectedEphemeris` and a config that has no ionosphere
/// coefficients or grid, the ionosphere is corrected with the grid of the GEO where
/// the store holds a usable one at the receive time, unless the config states that
/// the correction is off.
///
/// `validation`, a `SolutionValidationOptions`, sets the limits the fix has to
/// meet; those of `SolutionValidationOptions()` apply when it is left out.
/// `coarse_search_seeds` starts the solve from that many points near the surface
/// too, for a config without a usable `initial_guess`.
///
/// `nequick_g_arithmetic`, a `NequickGArithmetic`, chooses how NeQuick-G is
/// evaluated. `FAST` raises `ValueError` unless
/// `config` corrects the ionosphere of Galileo satellites with NeQuick-G, by its
/// `galileo_nequick` coefficients or by those of a navigation product in the source,
/// or states that the correction is off.
#[pyfunction]
#[pyo3(signature = (source, config, placement, *, coarse_search_seeds=None, validation=None, nequick_g_arithmetic=PyNequickGArithmetic::default()))]
fn solve_with_placement_pseudoranges(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    config: &PySppConfig,
    placement: &PySppPlacementOptions,
    coarse_search_seeds: Option<usize>,
    validation: Option<&PySolutionValidationOptions>,
    nequick_g_arithmetic: PyNequickGArithmetic,
) -> PyResult<PySppSolution> {
    let inputs = config.inputs_over(source)?;
    check_nequick_g_arithmetic_over(nequick_g_arithmetic, source, [&inputs])?;
    let policy = solve_policy(coarse_search_seeds, validation)?;
    let mut options =
        sidereon_core::positioning::SppPlacementOptions::new(&placement.pseudoranges_m);
    options.beidou_if_bias_corrected = placement.beidou_if_bias_corrected;
    let with_geodetic = config.with_geodetic;
    with_source(source, |source| {
        sidereon_core::positioning::solve_with_placement_pseudoranges_and_policy(
            &source.solve(nequick_g_arithmetic),
            &inputs,
            options,
            with_geodetic,
            policy,
        )
    })?
    .map(|inner| PySppSolution { inner })
    .map_err(|error| crate::spp_error_detail::policy_error(py, error, "", None))
}

/// Run single-point positioning.
///
/// `max_gdop` optionally caps RTKLIB single-clock GDOP.
/// `max_pdop` optionally caps the accepted geometry's PDOP (a fix that is
/// rank-deficient or exceeds the ceiling is refused). `coarse_search_seeds`
/// optionally widens the cold-start convergence basin: the solve runs once from
/// each of that many deterministic golden-spiral near-surface seeds (plus the
/// config's `initial_guess`) and selects the best redundant converged fix, so no
/// good position prior is needed. Both delegate to the core `SolvePolicy`; raise
/// `ValueError` on a non-positive value. `min_plausible_radius_m`,
/// `max_plausible_radius_m` and `max_converged_residual_rms_m` set the remaining
/// receiver-solution gates (for example a wider radius band for a spaceborne
/// receiver); `validation` supplies all five gates as one
/// `SolutionValidationOptions`; a gate given on its own as well has to state the same
/// value, or `ValueError` is raised.
///
/// `source` is any ephemeris source: `Sp3`, `Sp3Selection`, `PreciseEphemerisSamples`,
/// `PreciseEphemerisInterpolant`, `PreciseInterpolantArtifact`, `BroadcastEphemeris`,
/// `SbasCorrectedEphemeris`, `SsrCorrectedEphemeris`, `EphemerisFunctionSource` or
/// `IonosphereSetSource`. With an `SbasCorrectedEphemeris` and a config that has no
/// ionosphere coefficients or grid, the ionosphere is corrected with the grid of the GEO
/// where the store holds a usable one at the receive time, unless the config states that the
/// correction is off.
///
/// `strategy`, an `EstimationStrategy` for `SPP`, or `solver`, a `SolverRecipe`, solves in
/// another way; both together raise `ValueError`. These solves take the epoch of `config` in
/// seconds; the exact epoch of an assembled RINEX config, less than a microsecond away, is
/// not used.
///
/// `nequick_g_arithmetic`, a `NequickGArithmetic`, chooses how NeQuick-G is
/// evaluated. `FAST` raises `ValueError` unless
/// `config` corrects the ionosphere of Galileo satellites with NeQuick-G, by its
/// `galileo_nequick` coefficients or by those of a navigation product in the source,
/// or states that the correction is off.
#[pyfunction]
#[pyo3(signature = (source, config, *, max_pdop=None, coarse_search_seeds=None, max_gdop=None, min_plausible_radius_m=None, max_plausible_radius_m=None, max_converged_residual_rms_m=None, validation=None, nequick_g_arithmetic=PyNequickGArithmetic::default(), strategy=None, solver=None))]
#[allow(clippy::too_many_arguments)]
fn solve_spp(
    source: &Bound<'_, PyAny>,
    config: &PySppConfig,
    max_pdop: Option<f64>,
    coarse_search_seeds: Option<usize>,
    max_gdop: Option<f64>,
    min_plausible_radius_m: Option<f64>,
    max_plausible_radius_m: Option<f64>,
    max_converged_residual_rms_m: Option<f64>,
    validation: Option<&PySolutionValidationOptions>,
    nequick_g_arithmetic: PyNequickGArithmetic,
    strategy: Option<PyEstimationStrategy>,
    solver: Option<PySolverRecipe>,
) -> PyResult<PySppSolution> {
    if strategy.is_some() && solver.is_some() {
        return Err(PyValueError::new_err(
            "state strategy or solver, not both: a strategy has a solver of its own",
        ));
    }
    if let Some(strategy) = strategy {
        strategy.check_technique(PyEstimationTechnique::SPP)?;
    }
    let epoch = config.epoch_over(source)?;
    check_nequick_g_arithmetic_over(nequick_g_arithmetic, source, [&epoch.inputs])?;
    let policy = build_policy(
        max_pdop,
        coarse_search_seeds,
        max_gdop,
        min_plausible_radius_m,
        max_plausible_radius_m,
        max_converged_residual_rms_m,
        validation,
    )?;
    with_source(source, |source| {
        let source = source.solve(nequick_g_arithmetic);
        match (strategy, solver) {
            (Some(strategy), _) => epoch.estimate(&source, policy, strategy),
            (None, Some(solver)) => epoch.solve_with(&source, policy, solver),
            (None, None) => epoch.solve(&source, policy),
        }
    })?
    .map(PySppSolution::from_solution)
    .map_err(|err| crate::spp_error_detail::facade_spp_error(source.py(), err, "", None))
}

/// Run single-point positioning at an exact receive epoch.
///
/// `receive_epoch` is the exact receive time of `config`, an `ExactEpoch`; the
/// seconds of `config` must be the nearest `float` to it. The other arguments,
/// the result and the errors are those of `solve_spp`.
///
/// `nequick_g_arithmetic`, a `NequickGArithmetic`, chooses how NeQuick-G is
/// evaluated. `FAST` raises `ValueError` unless
/// `config` corrects the ionosphere of Galileo satellites with NeQuick-G, by its
/// `galileo_nequick` coefficients or by those of a navigation product in the source,
/// or states that the correction is off.
#[pyfunction]
#[pyo3(signature = (source, config, receive_epoch, *, max_pdop=None, coarse_search_seeds=None, max_gdop=None, min_plausible_radius_m=None, max_plausible_radius_m=None, max_converged_residual_rms_m=None, validation=None, nequick_g_arithmetic=PyNequickGArithmetic::default()))]
#[allow(clippy::too_many_arguments)]
fn solve_spp_exact(
    source: &Bound<'_, PyAny>,
    config: &PySppConfig,
    receive_epoch: &PyExactEpoch,
    max_pdop: Option<f64>,
    coarse_search_seeds: Option<usize>,
    max_gdop: Option<f64>,
    min_plausible_radius_m: Option<f64>,
    max_plausible_radius_m: Option<f64>,
    max_converged_residual_rms_m: Option<f64>,
    validation: Option<&PySolutionValidationOptions>,
    nequick_g_arithmetic: PyNequickGArithmetic,
) -> PyResult<PySppSolution> {
    let epoch = SppEpoch {
        receive_epoch: Some(receive_epoch.inner),
        ..config.epoch_over(source)?
    };
    check_nequick_g_arithmetic_over(nequick_g_arithmetic, source, [&epoch.inputs])?;
    let policy = build_policy(
        max_pdop,
        coarse_search_seeds,
        max_gdop,
        min_plausible_radius_m,
        max_plausible_radius_m,
        max_converged_residual_rms_m,
        validation,
    )?;
    with_source(source, |source| {
        epoch.solve(&source.solve(nequick_g_arithmetic), policy)
    })?
    .map(PySppSolution::from_solution)
    .map_err(|err| crate::spp_error_detail::facade_spp_error(source.py(), err, "", None))
}

/// Solve a batch of independent SPP epochs against a shared SP3 ephemeris,
/// releasing the GIL for the whole compute.
///
/// `configs` is a sequence of `SppConfig`, each a self-contained receive epoch
/// (its own pseudoranges, receive time, and initial guess). The configs are
/// marshalled into core inputs with the GIL held, then the independent per-epoch
/// solves run inside `Python::allow_threads` -- by default across a rayon thread
/// pool (`parallel=True`), so a stream of fixes saturates all cores with no
/// interpreter lock held. Each epoch is solved by the same serial kernel as
/// `solve_spp` and rayon's indexed collect preserves order, so the result is
/// bit-identical to the serial path (`parallel=False`) element by element.
/// Each config's own `with_geodetic` applies to its epoch; an empty batch returns
/// an empty list. Raises `SidereonError` (naming the epoch index)
/// if an epoch fails to solve.
///
/// `nequick_g_arithmetic`, a `NequickGArithmetic`, chooses how NeQuick-G is
/// evaluated. `FAST` raises `ValueError` unless
/// a config corrects the ionosphere of Galileo satellites with NeQuick-G, by its
/// `galileo_nequick` coefficients or by those of a navigation product in the source,
/// or every config states that the correction is off.
#[pyfunction]
#[pyo3(signature = (source, configs, *, parallel=sidereon_core::DEFAULT_PARALLEL, max_pdop=None, coarse_search_seeds=None, max_gdop=None, min_plausible_radius_m=None, max_plausible_radius_m=None, max_converged_residual_rms_m=None, validation=None, nequick_g_arithmetic=PyNequickGArithmetic::default()), text_signature = "(source, configs, *, parallel=True, max_pdop=None, coarse_search_seeds=None, max_gdop=None, min_plausible_radius_m=None, max_plausible_radius_m=None, max_converged_residual_rms_m=None, validation=None, nequick_g_arithmetic=...)")]
#[allow(clippy::too_many_arguments)]
fn solve_spp_batch(
    source: &Bound<'_, PyAny>,
    configs: Vec<PyRef<'_, PySppConfig>>,
    parallel: bool,
    max_pdop: Option<f64>,
    coarse_search_seeds: Option<usize>,
    max_gdop: Option<f64>,
    min_plausible_radius_m: Option<f64>,
    max_plausible_radius_m: Option<f64>,
    max_converged_residual_rms_m: Option<f64>,
    validation: Option<&PySolutionValidationOptions>,
    nequick_g_arithmetic: PyNequickGArithmetic,
) -> PyResult<Vec<PySppSolution>> {
    let epochs: Vec<_> = configs
        .iter()
        .map(|config| config.epoch_over(source))
        .collect::<PyResult<_>>()?;
    check_nequick_g_arithmetic_over(
        nequick_g_arithmetic,
        source,
        epochs.iter().map(|epoch| &epoch.inputs),
    )?;
    let policy = build_policy(
        max_pdop,
        coarse_search_seeds,
        max_gdop,
        min_plausible_radius_m,
        max_plausible_radius_m,
        max_converged_residual_rms_m,
        validation,
    )?;
    solve_epochs(source, epochs, parallel, policy, nequick_g_arithmetic)
}

/// Solve a batch of independent epochs, each at its exact receive epoch.
///
/// `receive_epochs` holds one `ExactEpoch` per config, as in `solve_spp_exact`.
/// The other arguments, the order of the results and the errors are those of
/// `solve_spp_batch`.
///
/// `nequick_g_arithmetic`, a `NequickGArithmetic`, chooses how NeQuick-G is
/// evaluated. `FAST` raises `ValueError` unless
/// a config corrects the ionosphere of Galileo satellites with NeQuick-G, by its
/// `galileo_nequick` coefficients or by those of a navigation product in the source,
/// or every config states that the correction is off.
#[pyfunction]
#[pyo3(signature = (source, configs, receive_epochs, *, parallel=sidereon_core::DEFAULT_PARALLEL, max_pdop=None, coarse_search_seeds=None, max_gdop=None, min_plausible_radius_m=None, max_plausible_radius_m=None, max_converged_residual_rms_m=None, validation=None, nequick_g_arithmetic=PyNequickGArithmetic::default()), text_signature = "(source, configs, receive_epochs, *, parallel=True, max_pdop=None, coarse_search_seeds=None, max_gdop=None, min_plausible_radius_m=None, max_plausible_radius_m=None, max_converged_residual_rms_m=None, validation=None, nequick_g_arithmetic=...)")]
#[allow(clippy::too_many_arguments)]
fn solve_spp_batch_exact(
    source: &Bound<'_, PyAny>,
    configs: Vec<PyRef<'_, PySppConfig>>,
    receive_epochs: Vec<PyRef<'_, PyExactEpoch>>,
    parallel: bool,
    max_pdop: Option<f64>,
    coarse_search_seeds: Option<usize>,
    max_gdop: Option<f64>,
    min_plausible_radius_m: Option<f64>,
    max_plausible_radius_m: Option<f64>,
    max_converged_residual_rms_m: Option<f64>,
    validation: Option<&PySolutionValidationOptions>,
    nequick_g_arithmetic: PyNequickGArithmetic,
) -> PyResult<Vec<PySppSolution>> {
    if configs.len() != receive_epochs.len() {
        return Err(PyValueError::new_err(
            "configs and receive_epochs must have equal lengths",
        ));
    }
    let epochs: Vec<_> = configs
        .iter()
        .zip(receive_epochs.iter())
        .map(|(config, epoch)| {
            Ok(SppEpoch {
                receive_epoch: Some(epoch.inner),
                ..config.epoch_over(source)?
            })
        })
        .collect::<PyResult<_>>()?;
    check_nequick_g_arithmetic_over(
        nequick_g_arithmetic,
        source,
        epochs.iter().map(|epoch| &epoch.inputs),
    )?;
    let policy = build_policy(
        max_pdop,
        coarse_search_seeds,
        max_gdop,
        min_plausible_radius_m,
        max_plausible_radius_m,
        max_converged_residual_rms_m,
        validation,
    )?;
    solve_epochs(source, epochs, parallel, policy, nequick_g_arithmetic)
}

fn default_or_supplied_rinex_options(
    py: Python<'_>,
    obs: &PyRinexObs,
    options: Option<&PyRinexSppOptions>,
) -> PyResult<RinexSppOptions> {
    match options {
        Some(options) => Ok(options.inner()),
        None => RinexSppOptions::default_for(obs.inner())
            .map_err(|err| crate::spp_error_detail::rinex_spp_error(py, err)),
    }
}

/// Refuse a `broadcast_context` beside a source that is a broadcast product itself.
fn check_broadcast_context_is_read(stated: bool) -> PyResult<()> {
    if stated {
        return Err(PyValueError::new_err(
            "broadcast_context is not used: the source is a BroadcastEphemeris",
        ));
    }
    Ok(())
}

/// `source` for the assembly of observation files, with `broadcast_context`, which a
/// source that is a navigation product refuses.
fn assembly_context(
    source: &Bound<'_, PyAny>,
    broadcast_context: Option<&PyBroadcastEphemeris>,
) -> PyResult<Option<Arc<sidereon_core::ephemeris::BroadcastEphemeris>>> {
    check_broadcast_context_is_read(broadcast_context.is_some() && is_navigation(source))?;
    Ok(broadcast_context.map(|broadcast| Arc::clone(&broadcast.inner)))
}

/// The time scale of the receive epochs of an assembly.
struct ReceiveTimeScale;

impl AssemblyCall for ReceiveTimeScale {
    type Output = Option<sidereon_core::astro::time::TimeScale>;

    fn run<S: AnySource + RinexSppAssemblySource>(self, source: &S) -> Self::Output {
        source.rinex_spp_receive_time_scale()
    }
}

/// The inputs of the epochs of an observation file.
struct RinexInputs<'a> {
    obs: &'a sidereon_core::rinex::observations::RinexObs,
    options: &'a RinexSppOptions,
}

impl AssemblyCall for RinexInputs<'_> {
    type Output = Result<Vec<RinexSppEpochInputs>, sidereon::RinexSppError>;

    fn run<S: AnySource + RinexSppAssemblySource>(self, source: &S) -> Self::Output {
        sidereon::spp_inputs_from_rinex_obs(self.obs, source, self.options)
    }
}

/// The solutions of the epochs of an observation file.
struct RinexSolve<'a> {
    obs: &'a sidereon_core::rinex::observations::RinexObs,
    options: &'a RinexSppOptions,
    with_geodetic: bool,
    policy: SolvePolicy,
}

impl AssemblyCall for RinexSolve<'_> {
    type Output = Result<Vec<RinexSppEpochSolution>, sidereon::RinexSppError>;

    fn run<S: AnySource + RinexSppAssemblySource>(self, source: &S) -> Self::Output {
        sidereon_core::positioning::solve_spp_from_rinex_obs_exact_with_policy(
            source,
            self.obs,
            self.options,
            self.with_geodetic,
            self.policy,
        )
    }
}

/// Time scale of the receive epochs RINEX SPP assembly gives the solve for `source`.
#[pyfunction]
#[pyo3(signature = (source, *, broadcast_context=None))]
fn rinex_spp_receive_time_scale(
    source: &Bound<'_, PyAny>,
    broadcast_context: Option<&PyBroadcastEphemeris>,
) -> PyResult<Option<crate::frames::PyTimeScale>> {
    let context = assembly_context(source, broadcast_context)?;
    let scale = with_source(source, |source| {
        source.assemble(
            context.as_deref(),
            PyNequickGArithmetic::default(),
            ReceiveTimeScale,
        )
    })?;
    Ok(scale.map(Into::into))
}

/// Assemble RINEX OBS epochs into SPP solve inputs.
///
/// The inputs carry the NeQuick-G coefficients but no arithmetic: pass
/// `nequick_g_arithmetic` to the solve that takes them, which is exact otherwise.
#[pyfunction]
#[pyo3(signature = (source, obs, options=None, *, broadcast_context=None))]
fn spp_inputs_from_rinex_obs(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    obs: &PyRinexObs,
    options: Option<&PyRinexSppOptions>,
    broadcast_context: Option<&PyBroadcastEphemeris>,
) -> PyResult<Vec<PyRinexSppEpochInputs>> {
    let stated = options.map(|options| options.stated).unwrap_or_default();
    let options = default_or_supplied_rinex_options(py, obs, options)?;
    let context = assembly_context(source, broadcast_context)?;
    let epochs = with_source(source, |source| {
        source.assemble(
            context.as_deref(),
            PyNequickGArithmetic::default(),
            RinexInputs {
                obs: obs.inner(),
                options: &options,
            },
        )
    })?
    .map_err(|err| crate::spp_error_detail::rinex_spp_error(py, err))?;
    Ok(epochs
        .into_iter()
        .map(|inner| PyRinexSppEpochInputs { inner, stated })
        .collect())
}

/// One RTCM observation epoch with its stream index and complete solve inputs.
#[pyclass(module = "sidereon._sidereon", name = "RtcmSppEpochInputs", frozen)]
struct PyRtcmSppEpochInputs(sidereon::RtcmSppEpochInputs, StatedModels);

#[pymethods]
impl PyRtcmSppEpochInputs {
    #[getter]
    fn epoch_index(&self) -> usize {
        self.0.epoch_index
    }

    #[getter]
    fn epoch(&self) -> PyObsEpochTime {
        self.0.epoch.into()
    }

    /// Whether `epoch` is the instant of the receive time of `inputs`. `time_scale`, a
    /// `TimeScale`, is that of the ephemeris queries; `None` accepts every scale of the
    /// observation files.
    #[pyo3(signature = (time_scale))]
    fn epoch_states_receive_time(&self, time_scale: Option<crate::frames::PyTimeScale>) -> bool {
        self.0.epoch_states_receive_time(time_scale.map(Into::into))
    }

    #[getter]
    fn inputs(&self) -> PySppConfig {
        PySppConfig {
            inputs: self.0.inputs.clone(),
            receive_epoch: None,
            stated: self.1,
            assembled: true,
            with_geodetic: sidereon_core::positioning::DEFAULT_WITH_GEODETIC,
        }
    }
}

/// The inputs of the observation messages of a stream.
struct RtcmInputs<'a> {
    messages: &'a [sidereon_core::rtcm::MsmMessage],
    options: &'a RinexSppOptions,
    /// The function of the caller that dates a group.
    map_epoch: &'a Py<PyAny>,
}

impl AssemblyCall for RtcmInputs<'_> {
    type Output = PyResult<Result<Vec<sidereon::RtcmSppEpochInputs>, sidereon::RinexSppError>>;

    fn run<S: AnySource + RinexSppAssemblySource>(self, source: &S) -> Self::Output {
        let date = |system, time| {
            Python::with_gil(|py| {
                match self
                    .map_epoch
                    .call1(py, (PyGnssSystem::from(system), time))?
                    .extract::<Option<(f64, PyObsEpochTime)>>(py)?
                {
                    Some((seconds, _)) if !seconds.is_finite() => {
                        Err(PyValueError::new_err("expected finite J2000 seconds"))
                    }
                    dated => Ok(dated.map(|(seconds, epoch)| (seconds, epoch.inner))),
                }
            })
        };
        let mut failure = None;
        let epochs = sidereon::spp_inputs_from_rtcm_msm(
            self.messages,
            source,
            self.options,
            |system, time| {
                if failure.is_some() {
                    return None;
                }
                date(system, time).unwrap_or_else(|error| {
                    failure = Some(error);
                    None
                })
            },
        );
        match failure {
            Some(error) => Err(error),
            None => Ok(epochs),
        }
    }
}

/// Group MSM messages by receiver station, constellation and time in stream order.
/// map_epoch(system, epoch_time) returns (J2000 seconds, ObsEpochTime)
/// or None to skip a group. The inputs carry the NeQuick-G coefficients but no
/// arithmetic: pass `nequick_g_arithmetic` to the solve that takes them, which is
/// exact otherwise.
#[pyfunction]
#[pyo3(signature = (source, messages, options, map_epoch, *, broadcast_context=None))]
fn spp_inputs_from_rtcm_msm(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    messages: Vec<crate::rtcm::PyRtcmMsmMessage>,
    options: &PyRinexSppOptions,
    map_epoch: &Bound<'_, PyAny>,
    broadcast_context: Option<&PyBroadcastEphemeris>,
) -> PyResult<Vec<PyRtcmSppEpochInputs>> {
    let messages: Vec<_> = messages.into_iter().map(|m| m.inner).collect();
    let context = assembly_context(source, broadcast_context)?;
    let map_epoch = map_epoch.clone().unbind();
    let epochs = with_borrowed_source(source, |source| {
        source.assemble(
            context.as_deref(),
            PyNequickGArithmetic::default(),
            RtcmInputs {
                messages: &messages,
                options: &options.inner,
                map_epoch: &map_epoch,
            },
        )
    })??
    .map_err(|err| crate::spp_error_detail::rinex_spp_error(py, err))?;
    Ok(epochs
        .into_iter()
        .map(|inner| PyRtcmSppEpochInputs(inner, options.stated))
        .collect())
}

/// Assemble RINEX OBS epochs and solve each epoch serially with SPP.
///
/// `nequick_g_arithmetic` applies to `GalileoIonosphereModel.NEQUICK_G` and `BROADCAST`
/// of `options`. NeQuick-G is not evaluated with `GPS_KLOBUCHAR`, nor with `BROADCAST`
/// without a navigation product, and `FAST` raises `ValueError` then unless the
/// correction is stated as off.
#[pyfunction]
#[pyo3(signature = (
    source,
    obs,
    options=None,
    *,
    with_geodetic=sidereon_core::positioning::DEFAULT_WITH_GEODETIC,
    max_pdop=None,
    coarse_search_seeds=None,
    broadcast_context=None,
    max_gdop=None,
    min_plausible_radius_m=None,
    max_plausible_radius_m=None,
    max_converged_residual_rms_m=None,
    validation=None,
    nequick_g_arithmetic=PyNequickGArithmetic::default(),
), text_signature = "(source, obs, options=None, *, with_geodetic=True, max_pdop=None, coarse_search_seeds=None, broadcast_context=None, max_gdop=None, min_plausible_radius_m=None, max_plausible_radius_m=None, max_converged_residual_rms_m=None, validation=None, nequick_g_arithmetic=...)")]
#[allow(clippy::too_many_arguments)]
fn solve_spp_from_rinex_obs(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    obs: &PyRinexObs,
    options: Option<&PyRinexSppOptions>,
    with_geodetic: bool,
    max_pdop: Option<f64>,
    coarse_search_seeds: Option<usize>,
    broadcast_context: Option<PyRef<'_, PyBroadcastEphemeris>>,
    max_gdop: Option<f64>,
    min_plausible_radius_m: Option<f64>,
    max_plausible_radius_m: Option<f64>,
    max_converged_residual_rms_m: Option<f64>,
    validation: Option<&PySolutionValidationOptions>,
    nequick_g_arithmetic: PyNequickGArithmetic,
) -> PyResult<Vec<PyRinexSppEpochSolution>> {
    let options = default_or_supplied_rinex_options(py, obs, options)?;
    let policy = build_policy(
        max_pdop,
        coarse_search_seeds,
        max_gdop,
        min_plausible_radius_m,
        max_plausible_radius_m,
        max_converged_residual_rms_m,
        validation,
    )?;
    let context = assembly_context(source, broadcast_context.as_deref())?;
    if nequick_g_arithmetic != PyNequickGArithmetic::default() {
        let epochs = with_source(source, |source| {
            source.assemble(
                context.as_deref(),
                nequick_g_arithmetic,
                RinexInputs {
                    obs: obs.inner(),
                    options: &options,
                },
            )
        })?
        .map_err(|err| crate::spp_error_detail::rinex_spp_error(py, err))?;
        let inputs = epochs.iter().map(|epoch| &epoch.inputs);
        check_nequick_g_arithmetic_over(nequick_g_arithmetic, source, inputs)?;
    }
    let solved = with_source(source, |source| {
        source.assemble(
            context.as_deref(),
            nequick_g_arithmetic,
            RinexSolve {
                obs: obs.inner(),
                options: &options,
                with_geodetic,
                policy,
            },
        )
    })?;
    solved
        .map(|epochs| epochs.into_iter().map(Into::into).collect())
        .map_err(|err| crate::spp_error_detail::rinex_spp_error(py, err))
}

create_exception!(
    _sidereon,
    RtklibSppError,
    SolveError,
    "Failure of the RTKLIB single-frequency broadcast SPP estimator."
);

/// `unread` are the settings of the config that the solve does not read.
fn rtklib_spp_error(error: CoreRtklibSppError, unread: &[&str]) -> PyErr {
    let mut message = error.to_string();
    if error == CoreRtklibSppError::InvalidInput && !unread.is_empty() {
        message = format!(
            "{message}: solve_rtklib does not read {}",
            unread.join(", ")
        );
    }
    let exception = RtklibSppError::new_err(message);
    let kind = match error {
        CoreRtklibSppError::InvalidInput => "invalid_input",
        CoreRtklibSppError::Singular => "singular",
        CoreRtklibSppError::IterationLimit => "iteration_limit",
        CoreRtklibSppError::Gdop => "gdop",
        CoreRtklibSppError::MissingGroupDelay => "missing_group_delay",
        _ => return exception,
    };
    binding_error(exception, kind, |_| Ok(()))
}

/// When to run RTKLIB's ordered leave-one-out fault exclusion search.
#[pyclass(
    module = "sidereon._sidereon",
    name = "RtklibFaultExclusion",
    eq,
    eq_int,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum PyRtklibFaultExclusion {
    /// Run the full solve alone.
    OFF,
    /// Run exclusion when the full solve fails, as in `pntpos`.
    ON_FAILURE,
    /// Run exclusion even when the full solve succeeds.
    ALWAYS,
}

#[pymethods]
impl PyRtklibFaultExclusion {
    /// Hash consistently with the integer value used in comparisons.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyRtklibFaultExclusion> for RtklibFaultExclusion {
    fn from(value: PyRtklibFaultExclusion) -> Self {
        match value {
            PyRtklibFaultExclusion::OFF => Self::Off,
            PyRtklibFaultExclusion::ON_FAILURE => Self::OnFailure,
            PyRtklibFaultExclusion::ALWAYS => Self::Always,
        }
    }
}

impl TryFrom<RtklibFaultExclusion> for PyRtklibFaultExclusion {
    type Error = PyErr;

    fn try_from(value: RtklibFaultExclusion) -> PyResult<Self> {
        match value {
            RtklibFaultExclusion::Off => Ok(Self::OFF),
            RtklibFaultExclusion::OnFailure => Ok(Self::ON_FAILURE),
            RtklibFaultExclusion::Always => Ok(Self::ALWAYS),
            _ => Err(PyValueError::new_err(
                "unsupported RtklibFaultExclusion value",
            )),
        }
    }
}

/// Options for RTKLIB's single-frequency broadcast SPP estimator.
#[pyclass(module = "sidereon._sidereon", name = "RtklibSppOptions", frozen)]
#[derive(Clone, Copy)]
pub struct PyRtklibSppOptions {
    inner: RtklibSppOptions,
}

#[pymethods]
impl PyRtklibSppOptions {
    /// Create RTKLIB SPP options, defaulting omitted fields to core defaults.
    #[new]
    #[pyo3(signature = (elevation_mask_rad=None, fault_exclusion=None))]
    fn new(
        elevation_mask_rad: Option<f64>,
        fault_exclusion: Option<PyRtklibFaultExclusion>,
    ) -> Self {
        let mut inner = RtklibSppOptions::default();
        if let Some(mask) = elevation_mask_rad {
            inner.elevation_mask_rad = mask;
        }
        if let Some(exclusion) = fault_exclusion {
            inner.fault_exclusion = exclusion.into();
        }
        Self { inner }
    }

    /// Core default options.
    #[staticmethod]
    fn default() -> Self {
        Self {
            inner: RtklibSppOptions::default(),
        }
    }

    /// Inclusive elevation cutoff in radians.
    #[getter]
    fn elevation_mask_rad(&self) -> f64 {
        self.inner.elevation_mask_rad
    }

    /// Policy for trying one-satellite exclusions.
    #[getter]
    fn fault_exclusion(&self) -> PyResult<PyRtklibFaultExclusion> {
        self.inner.fault_exclusion.try_into()
    }

    fn __repr__(&self) -> String {
        format!(
            "RtklibSppOptions(elevation_mask_rad={}, fault_exclusion={:?})",
            self.inner.elevation_mask_rad, self.inner.fault_exclusion
        )
    }
}

/// Single-frequency broadcast SPP estimate and diagnostics from RTKLIB's estimator.
#[pyclass(module = "sidereon._sidereon", name = "RtklibSppSolution", frozen)]
#[derive(Clone)]
pub struct PyRtklibSppSolution {
    inner: RtklibSppSolution,
}

#[pymethods]
impl PyRtklibSppSolution {
    /// Receiver ECEF position in metres as a `(3,)` numpy array, after the last update.
    #[getter]
    fn position_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.position_m)
    }

    /// GPS clock offset in seconds.
    #[getter]
    fn gps_clock_s(&self) -> f64 {
        self.inner.gps_clock_s
    }

    /// Inter-system clock offsets in seconds (GLONASS, Galileo, BeiDou, NavIC, QZSS).
    #[getter]
    fn inter_system_clock_s(&self) -> [f64; 5] {
        self.inner.inter_system_clock_s
    }

    /// Count of least-squares updates in the selected solve.
    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    /// Reverse-order dot product of the pre-update whitened residuals.
    #[getter]
    fn chi_square(&self) -> f64 {
        self.inner.chi_square
    }

    /// Satellites retained at the last pre-update iterate, in observation order.
    #[getter]
    fn used_satellites(&self) -> Vec<String> {
        self.inner
            .used_satellites
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    /// Unweighted residuals in metres at the last pre-update iterate.
    #[getter]
    fn residuals_m(&self) -> Vec<f64> {
        self.inner.residuals_m.clone()
    }

    /// Pseudorange variances in square metres at the last pre-update iterate.
    #[getter]
    fn variances_m2(&self) -> Vec<f64> {
        self.inner.variances_m2.clone()
    }

    /// Satellite dropped by a successful fault exclusion, if any.
    #[getter]
    fn excluded(&self) -> Option<String> {
        self.inner.excluded.map(|sat| sat.to_string())
    }

    /// Single-clock geometry at the last pre-update iterate.
    #[getter]
    fn dop(&self) -> PyDop {
        self.inner.dop.clone().into()
    }

    fn __repr__(&self) -> String {
        format!(
            "RtklibSppSolution(position_m={:?}, gps_clock_s={:.6e}, iterations={}, used_satellites={})",
            self.inner.position_m,
            self.inner.gps_clock_s,
            self.inner.iterations,
            self.inner.used_satellites.len()
        )
    }
}

/// Solve a single-frequency broadcast epoch with RTKLIB's iterative normal equations.
///
/// `receive_epoch` in GPST supplies reception time for ephemeris selection, light time
/// and ionosphere corrections. From `config`, this solver reads `observations`,
/// `initial_guess[:3]`, `pseudorange_code` (must be `SINGLE_FREQUENCY`), `corrections`,
/// and `klobuchar`, and the GPS set of `source` where `klobuchar` is left out. Like
/// RTKLIB it corrects every system with the GPS set. A stated `troposphere_model`,
/// `qzss_clock` or `with_geodetic` raises `ValueError`. A stated `met`, `robust` or, with
/// the ionosphere corrected, `sbas_iono` raises `RtklibSppError`, and so do
/// `beidou_klobuchar`, `galileo_nequick` and `glonass_channels` that differ from what
/// `source` states. The time fields of `config` are not used.
#[pyfunction]
#[pyo3(signature = (source, config, receive_epoch, options=None))]
fn solve_rtklib(
    source: &PyBroadcastEphemeris,
    config: &PySppConfig,
    receive_epoch: &PyRtklibEpoch,
    options: Option<&PyRtklibSppOptions>,
) -> PyResult<PyRtklibSppSolution> {
    config.check_read_by_rtklib()?;
    let inputs = config.to_inputs();
    let options = options.map(|opt| opt.inner).unwrap_or_default();
    core_solve_rtklib(&source.inner, &inputs, receive_epoch.inner, options)
        .map(|inner| PyRtklibSppSolution { inner })
        .map_err(|error| rtklib_spp_error(error, &config.unread_by_rtklib()))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("RtklibSppError", m.py().get_type::<RtklibSppError>())?;
    m.add_class::<PyRtklibFaultExclusion>()?;
    m.add_class::<PyRtklibSppOptions>()?;
    m.add_class::<PyRtklibSppSolution>()?;
    m.add_function(wrap_pyfunction!(solve_rtklib, m)?)?;
    m.add_class::<PyAppliedIonosphere>()?;
    m.add_class::<PySppSolution>()?;
    m.add_class::<PyPseudorangeCode>()?;
    m.add_class::<PyQzssClock>()?;
    m.add_class::<PyTroposphereModel>()?;
    m.add_class::<PyGalileoIonosphereModel>()?;
    m.add_class::<PyGalileoNequickCoeffs>()?;
    m.add_class::<PyRtcmSppEpochInputs>()?;
    m.add_class::<PyRinexSppOptions>()?;
    m.add_class::<PyRinexSppEpochInputs>()?;
    m.add_class::<PyRinexSppEpochSolution>()?;
    m.add_function(wrap_pyfunction!(spp_residual_rms_m, m)?)?;
    m.add_class::<PySppPlacementOptions>()?;
    m.add_function(wrap_pyfunction!(solve_with_placement_pseudoranges, m)?)?;
    m.add_function(wrap_pyfunction!(solve_spp, m)?)?;
    m.add_function(wrap_pyfunction!(solve_spp_exact, m)?)?;
    m.add_function(wrap_pyfunction!(solve_spp_batch, m)?)?;
    m.add_function(wrap_pyfunction!(solve_spp_batch_exact, m)?)?;
    m.add_function(wrap_pyfunction!(rinex_spp_receive_time_scale, m)?)?;
    m.add_function(wrap_pyfunction!(spp_inputs_from_rinex_obs, m)?)?;
    m.add_function(wrap_pyfunction!(spp_inputs_from_rtcm_msm, m)?)?;
    m.add_function(wrap_pyfunction!(solve_spp_from_rinex_obs, m)?)?;
    m.add_class::<PySppObservation>()?;
    m.add_class::<PySppCorrections>()?;
    m.add_class::<PySppKlobucharCoeffs>()?;
    m.add_class::<PySppSurfaceMet>()?;
    m.add_class::<PySppRobustConfig>()?;
    m.add_class::<PySppConfig>()?;
    Ok(())
}
