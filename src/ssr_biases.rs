//! The signals of SSR biases, what a store answers for them and its ionosphere model.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::ssr::{
    GnssSignal, PhaseContinuityToken, SignalCode, SsrBiasResolutionDetails, SsrBiasStatus,
    SsrCodeBiasQueryResult, SsrDiscontinuityDetails, SsrLifetime, SsrPhaseBiasQueryResult,
    SsrRawSignal, SsrSignalKey, SsrVtecQuery,
};

use crate::marshal::{debug_variant_snake, PyGnssSystem};
use crate::rtcm::PyRtcmSsrVtecEvaluation;
use crate::sbas_ssr::{PySsrSolution, PySsrSource};

/// The index of a signal as a stream transmits it.
///
/// RTCM SSR, IGS SSR and Galileo HAS each number the signals of a system in a table of their
/// own.
#[pyclass(module = "sidereon._sidereon", name = "SsrRawSignal", eq, hash, frozen)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PySsrRawSignal {
    pub(crate) inner: SsrRawSignal,
}

#[pymethods]
impl PySsrRawSignal {
    #[new]
    fn new(source: PySsrSource, system: PyGnssSystem, index: u8) -> Self {
        Self {
            inner: SsrRawSignal::new(source.into(), system.into(), index),
        }
    }

    #[getter]
    fn source(&self) -> PySsrSource {
        self.inner.source().into()
    }

    #[getter]
    fn system(&self) -> PyGnssSystem {
        self.inner.system().into()
    }

    #[getter]
    fn index(&self) -> u8 {
        self.inner.index()
    }

    /// The signal the table of `source` gives the index. Its `code` is `None` where the
    /// table leaves the index unassigned.
    #[getter]
    fn signal(&self) -> PySsrSignal {
        PySsrSignal {
            inner: self.inner.key(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "SsrRawSignal({:?}, index={})",
            self.inner.to_string(),
            self.inner.index()
        )
    }
}

/// The signal an SSR bias belongs to.
///
/// A physical signal has a `system` and a `code`, the band and tracking attribute of a
/// RINEX 3 observation code (`1C` in `C1C`). `code` is that or a whole observation code, in
/// the bands of RINEX 3.04. An index that the table of its source leaves unassigned names no
/// physical signal: `code` is `None` and `raw` holds the index.
#[pyclass(module = "sidereon._sidereon", name = "SsrSignal", eq, hash, frozen)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PySsrSignal {
    pub(crate) inner: SsrSignalKey,
}

impl From<SsrSignalKey> for PySsrSignal {
    fn from(inner: SsrSignalKey) -> Self {
        Self { inner }
    }
}

fn no_signal_code(code: &str) -> PyErr {
    PyValueError::new_err(format!(
        "signal {code:?} is not a RINEX 3 band and attribute or observation code"
    ))
}

#[pymethods]
impl PySsrSignal {
    #[new]
    fn new(system: PyGnssSystem, code: &str) -> PyResult<Self> {
        let code = SignalCode::parse(code).ok_or_else(|| no_signal_code(code))?;
        Ok(Self {
            inner: GnssSignal::new(system.into(), code).into(),
        })
    }

    /// The signal of an observation code from a file of `rinex_version`. RINEX 3.02 writes
    /// BeiDou B1I as band 1, which later versions and this class write as band 2. A code of
    /// RINEX 2 has no tracking attribute and raises `ValueError`.
    #[staticmethod]
    fn from_rinex(system: PyGnssSystem, code: &str, rinex_version: f64) -> PyResult<Self> {
        let system = system.into();
        let code = SignalCode::from_rinex(system, code, rinex_version).ok_or_else(|| {
            PyValueError::new_err(format!(
                "{code:?} names no signal in a file of RINEX {rinex_version}"
            ))
        })?;
        Ok(Self {
            inner: GnssSignal::new(system, code).into(),
        })
    }

    /// The signal of an RTCM MSM signal id, `None` for an id the tables leave unassigned.
    #[staticmethod]
    fn from_msm_signal(system: PyGnssSystem, signal_id: u8) -> Option<Self> {
        let system = system.into();
        SignalCode::from_msm_signal(system, signal_id).map(|code| Self {
            inner: GnssSignal::new(system, code).into(),
        })
    }

    #[getter]
    fn system(&self) -> PyGnssSystem {
        self.inner.system().into()
    }

    #[getter]
    fn code(&self) -> Option<String> {
        self.inner
            .physical()
            .map(|signal| signal.code().to_string())
    }

    #[getter]
    fn raw(&self) -> Option<PySsrRawSignal> {
        match self.inner {
            SsrSignalKey::Physical(_) => None,
            SsrSignalKey::Unknown(inner) => Some(PySsrRawSignal { inner }),
        }
    }

    /// The carrier frequency in hertz. `None` for an unassigned index, for a band without a
    /// known carrier and for a GLONASS G1 or G2 signal without `glonass_channel`.
    #[pyo3(signature = (glonass_channel=None))]
    fn carrier_frequency_hz(&self, glonass_channel: Option<i8>) -> Option<f64> {
        self.inner.physical()?.carrier_frequency_hz(glonass_channel)
    }

    fn __repr__(&self) -> String {
        match self.inner {
            SsrSignalKey::Physical(signal) => format!("SsrSignal({:?})", signal.to_string()),
            SsrSignalKey::Unknown(raw) => format!("SsrSignal({:?})", raw.to_string()),
        }
    }
}

/// Whether an SSR store has a bias that applies at the time of a query.
#[pyclass(module = "sidereon._sidereon", name = "SsrBiasStatus", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_camel_case_types)]
pub enum PySsrBiasStatus {
    /// The bias applies.
    AVAILABLE,
    /// The store has none for the satellite and signal.
    MISSING,
    /// The stream says that it has none.
    UNAVAILABLE,
    /// The time is before that of the bias.
    NOT_YET_VALID,
    /// The bias is too old.
    EXPIRED,
    /// Galileo HAS says not to use the satellite.
    EXCLUDED,
    /// The phase bias does not continue the arc of the stated token: the ambiguities start
    /// anew.
    PHASE_DISCONTINUITY_NEEDS_RESET,
    /// The index names no signal in the table of its source.
    UNKNOWN_SIGNAL,
}

#[pymethods]
impl PySsrBiasStatus {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

fn bias_status(status: SsrBiasStatus) -> PyResult<PySsrBiasStatus> {
    Ok(match status {
        SsrBiasStatus::Available => PySsrBiasStatus::AVAILABLE,
        SsrBiasStatus::Missing => PySsrBiasStatus::MISSING,
        SsrBiasStatus::Unavailable => PySsrBiasStatus::UNAVAILABLE,
        SsrBiasStatus::NotYetValid => PySsrBiasStatus::NOT_YET_VALID,
        SsrBiasStatus::Expired => PySsrBiasStatus::EXPIRED,
        SsrBiasStatus::Excluded => PySsrBiasStatus::EXCLUDED,
        SsrBiasStatus::PhaseDiscontinuityNeedsReset => {
            PySsrBiasStatus::PHASE_DISCONTINUITY_NEEDS_RESET
        }
        SsrBiasStatus::UnknownSignal => PySsrBiasStatus::UNKNOWN_SIGNAL,
        SsrBiasStatus::InvalidEpoch => {
            return Err(PyValueError::new_err("t_j2000_s must be finite"))
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown status of a bias: {other:?}"
            )))
        }
    })
}

/// Why a phase bias continues an arc or does not.
///
/// `kind` is `initial_token_established`, `continuous`, `has_pdi_changed`,
/// `rtcm_discontinuity_counter_changed`, `solution_changed`, `stale_token`, `future_token`
/// or `mismatched_token`. The two changes of an indicator have `previous_indicator` and
/// `current_indicator`, and a changed solution `previous_solution` and `current_solution`.
#[pyclass(
    module = "sidereon._sidereon",
    name = "SsrDiscontinuityDetails",
    eq,
    frozen,
    get_all
)]
#[derive(Clone, PartialEq)]
pub struct PySsrDiscontinuityDetails {
    kind: String,
    previous_indicator: Option<u8>,
    current_indicator: Option<u8>,
    previous_solution: Option<PySsrSolution>,
    current_solution: Option<PySsrSolution>,
}

impl From<SsrDiscontinuityDetails> for PySsrDiscontinuityDetails {
    fn from(details: SsrDiscontinuityDetails) -> Self {
        let indicators = match details {
            SsrDiscontinuityDetails::HasPdiChanged { previous, current }
            | SsrDiscontinuityDetails::RtcmDiscontinuityCounterChanged { previous, current } => {
                Some((previous, current))
            }
            _ => None,
        };
        let solutions = match details {
            SsrDiscontinuityDetails::SolutionChanged { previous, current } => {
                Some((previous, current))
            }
            _ => None,
        };
        Self {
            kind: debug_variant_snake(&details),
            previous_indicator: indicators.map(|(previous, _)| previous),
            current_indicator: indicators.map(|(_, current)| current),
            previous_solution: solutions.map(|(previous, _)| previous.into()),
            current_solution: solutions.map(|(_, current)| current.into()),
        }
    }
}

#[pymethods]
impl PySsrDiscontinuityDetails {
    fn __repr__(&self) -> String {
        format!("SsrDiscontinuityDetails(kind={:?})", self.kind)
    }
}

/// The reason for the status of a bias.
///
/// `kind` is `available`, `no_record`, `transmitted_unavailable`, `conversion_unavailable`
/// (the bias is in cycles and its carrier frequency is not known), `epoch_before_reference`,
/// `epoch_expired`, `excluded_by_do_not_use`, `phase_discontinuity` or `unknown_signal`. The
/// other values are `None` for a kind they do not belong to.
#[pyclass(
    module = "sidereon._sidereon",
    name = "SsrBiasDetails",
    eq,
    frozen,
    get_all
)]
#[derive(Clone, PartialEq)]
pub struct PySsrBiasDetails {
    kind: String,
    ref_epoch_j2000_s: Option<f64>,
    expiry_epoch_j2000_s: Option<f64>,
    validity_interval_s: Option<f64>,
    discontinuity: Option<PySsrDiscontinuityDetails>,
    raw_signal: Option<PySsrRawSignal>,
}

impl From<SsrBiasResolutionDetails> for PySsrBiasDetails {
    fn from(details: SsrBiasResolutionDetails) -> Self {
        let mut out = Self {
            kind: debug_variant_snake(&details),
            ref_epoch_j2000_s: None,
            expiry_epoch_j2000_s: None,
            validity_interval_s: None,
            discontinuity: None,
            raw_signal: None,
        };
        match details {
            SsrBiasResolutionDetails::EpochBeforeReference {
                ref_epoch_j2000_s, ..
            } => out.ref_epoch_j2000_s = Some(ref_epoch_j2000_s),
            SsrBiasResolutionDetails::EpochExpired {
                expiry_epoch_j2000_s,
                ..
            } => out.expiry_epoch_j2000_s = Some(expiry_epoch_j2000_s),
            SsrBiasResolutionDetails::ExcludedByDoNotUse {
                ref_epoch_j2000_s,
                validity_interval_s,
            } => {
                out.ref_epoch_j2000_s = Some(ref_epoch_j2000_s);
                out.validity_interval_s = Some(validity_interval_s);
            }
            SsrBiasResolutionDetails::PhaseDiscontinuity(details) => {
                out.discontinuity = Some(details.into())
            }
            SsrBiasResolutionDetails::UnknownSignal(inner) => {
                out.raw_signal = Some(PySsrRawSignal { inner })
            }
            _ => {}
        }
        out
    }
}

#[pymethods]
impl PySsrBiasDetails {
    fn __repr__(&self) -> String {
        format!("SsrBiasDetails(kind={:?})", self.kind)
    }
}

/// The arc a phase bias belongs to.
///
/// Two tokens are equal when no discontinuity lies between their biases. State the token of
/// the arc in use in `SsrCorrectionStore.query_phase_bias` to learn whether a bias still
/// continues it.
#[pyclass(
    module = "sidereon._sidereon",
    name = "PhaseContinuityToken",
    eq,
    hash,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyPhaseContinuityToken {
    pub(crate) inner: PhaseContinuityToken,
}

#[pymethods]
impl PyPhaseContinuityToken {
    #[getter]
    fn satellite(&self) -> String {
        self.inner.satellite().to_string()
    }

    #[getter]
    fn signal(&self) -> PySsrSignal {
        self.inner.signal().into()
    }

    #[getter]
    fn source(&self) -> PySsrSource {
        self.inner.source().into()
    }

    #[getter]
    fn provider_id(&self) -> u16 {
        self.inner.provider_id()
    }

    #[getter]
    fn solution_id(&self) -> u8 {
        self.inner.solution_id()
    }

    /// The time at which the arc began, in seconds past J2000.
    #[getter]
    fn continuity_ref_epoch_j2000_s(&self) -> f64 {
        self.inner.continuity_ref_epoch_j2000_s()
    }

    /// The discontinuity counter of RTCM and IGS SSR, or the indicator of Galileo HAS.
    #[getter]
    fn raw_indicator(&self) -> u8 {
        self.inner.raw_indicator()
    }

    /// Counts the arcs of the satellite and signal in the store.
    #[getter]
    fn generation(&self) -> u32 {
        self.inner.generation()
    }

    fn __repr__(&self) -> String {
        format!(
            "PhaseContinuityToken(satellite={:?}, generation={})",
            self.satellite(),
            self.inner.generation()
        )
    }
}

/// `(update_interval_s, validity_interval_s)` of a bias.
fn intervals(lifetime: Option<SsrLifetime>) -> (Option<f64>, Option<f64>) {
    match lifetime {
        Some(SsrLifetime::RtcmUpdateInterval(seconds)) => (Some(seconds), None),
        Some(SsrLifetime::GalileoHasValidityInterval(seconds)) => (None, Some(seconds)),
        _ => (None, None),
    }
}

/// What an SSR store holds for the code bias of a signal at a time.
///
/// Apply `bias_m` only where `status` is `AVAILABLE`: a bias of an unknown signal keeps its
/// transmitted value. `source_signal` is the index the stream sent. `update_interval_s`
/// belongs to RTCM and IGS SSR and `validity_interval_s` to Galileo HAS.
#[pyclass(
    module = "sidereon._sidereon",
    name = "SsrCodeBiasQueryResult",
    eq,
    frozen,
    get_all
)]
#[derive(Clone, PartialEq)]
pub struct PySsrCodeBiasQueryResult {
    satellite: String,
    signal: PySsrSignal,
    source_signal: Option<PySsrRawSignal>,
    status: PySsrBiasStatus,
    bias_m: Option<f64>,
    solution: Option<PySsrSolution>,
    iod_ssr: Option<u8>,
    ref_epoch_j2000_s: Option<f64>,
    update_interval_s: Option<f64>,
    validity_interval_s: Option<f64>,
    details: PySsrBiasDetails,
}

impl PySsrCodeBiasQueryResult {
    pub(crate) fn from_core(result: SsrCodeBiasQueryResult) -> PyResult<Self> {
        let (update_interval_s, validity_interval_s) = intervals(result.lifetime);
        Ok(Self {
            satellite: result.sat.to_string(),
            signal: result.signal.into(),
            source_signal: result.source_signal.map(|inner| PySsrRawSignal { inner }),
            status: bias_status(result.status)?,
            bias_m: result.bias_m,
            solution: result.solution.map(Into::into),
            iod_ssr: result.iod_ssr,
            ref_epoch_j2000_s: result.ref_epoch_j2000_s,
            update_interval_s,
            validity_interval_s,
            details: result.details.into(),
        })
    }
}

#[pymethods]
impl PySsrCodeBiasQueryResult {
    fn __repr__(&self) -> String {
        format!(
            "SsrCodeBiasQueryResult(satellite={:?}, status={:?}, bias_m={:?})",
            self.satellite, self.status, self.bias_m
        )
    }
}

/// What an SSR store holds for the phase bias of a signal at a time.
///
/// It is as `SsrCodeBiasQueryResult`, with `bias_cycles` where the stream sends cycles,
/// `discontinuity_indicator` as transmitted, and the `continuity_token` of the arc.
/// `discontinuity` says how the bias relates to the stated token, or without one which break
/// came before the arc.
#[pyclass(
    module = "sidereon._sidereon",
    name = "SsrPhaseBiasQueryResult",
    eq,
    frozen,
    get_all
)]
#[derive(Clone, PartialEq)]
pub struct PySsrPhaseBiasQueryResult {
    satellite: String,
    signal: PySsrSignal,
    source_signal: Option<PySsrRawSignal>,
    status: PySsrBiasStatus,
    bias_m: Option<f64>,
    bias_cycles: Option<f64>,
    solution: Option<PySsrSolution>,
    iod_ssr: Option<u8>,
    ref_epoch_j2000_s: Option<f64>,
    update_interval_s: Option<f64>,
    validity_interval_s: Option<f64>,
    continuity_token: Option<PyPhaseContinuityToken>,
    discontinuity_indicator: Option<u8>,
    discontinuity: Option<PySsrDiscontinuityDetails>,
    details: PySsrBiasDetails,
}

impl PySsrPhaseBiasQueryResult {
    pub(crate) fn from_core(result: SsrPhaseBiasQueryResult) -> PyResult<Self> {
        let (update_interval_s, validity_interval_s) = intervals(result.lifetime);
        Ok(Self {
            satellite: result.sat.to_string(),
            signal: result.signal.into(),
            source_signal: result.source_signal.map(|inner| PySsrRawSignal { inner }),
            status: bias_status(result.status)?,
            bias_m: result.bias_m,
            bias_cycles: result.bias_cycles,
            solution: result.solution.map(Into::into),
            iod_ssr: result.iod_ssr,
            ref_epoch_j2000_s: result.ref_epoch_j2000_s,
            update_interval_s,
            validity_interval_s,
            continuity_token: result
                .continuity_token
                .map(|inner| PyPhaseContinuityToken { inner }),
            discontinuity_indicator: result
                .discontinuity_indicator
                .map(|indicator| indicator.raw_value()),
            discontinuity: result.discontinuity_details.map(Into::into),
            details: result.details.into(),
        })
    }
}

#[pymethods]
impl PySsrPhaseBiasQueryResult {
    fn __repr__(&self) -> String {
        format!(
            "SsrPhaseBiasQueryResult(satellite={:?}, status={:?}, bias_m={:?})",
            self.satellite, self.status, self.bias_m
        )
    }
}

/// Whether the ionosphere model of an SSR store was used at a time.
#[pyclass(module = "sidereon._sidereon", name = "SsrVtecStatus", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_camel_case_types)]
pub enum PySsrVtecStatus {
    /// The store has no model.
    NO_MODEL,
    /// The time is before that of the model.
    BEFORE_MODEL,
    /// The model is older than its maximum age.
    STALE,
    /// The model gave the delay.
    EVALUATED,
}

#[pymethods]
impl PySsrVtecStatus {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// The delay of the ionosphere model of an SSR store, or why there is none.
///
/// `age_s` is the time since the epoch of the model, negative before it, `max_age_s` the
/// limit a stale model is over, and `evaluation` the delay where `status` is `EVALUATED`.
#[pyclass(
    module = "sidereon._sidereon",
    name = "SsrVtecQueryResult",
    frozen,
    get_all
)]
#[derive(Clone)]
pub struct PySsrVtecQueryResult {
    status: PySsrVtecStatus,
    age_s: Option<f64>,
    max_age_s: Option<f64>,
    evaluation: Option<PyRtcmSsrVtecEvaluation>,
}

impl From<SsrVtecQuery> for PySsrVtecQueryResult {
    fn from(query: SsrVtecQuery) -> Self {
        let (status, age_s, max_age_s, evaluation) = match query {
            SsrVtecQuery::NoModel => (PySsrVtecStatus::NO_MODEL, None, None, None),
            SsrVtecQuery::BeforeModel {
                seconds_before_model,
            } => (
                PySsrVtecStatus::BEFORE_MODEL,
                Some(-seconds_before_model),
                None,
                None,
            ),
            SsrVtecQuery::Stale { age_s, max_age_s } => {
                (PySsrVtecStatus::STALE, Some(age_s), Some(max_age_s), None)
            }
            SsrVtecQuery::Evaluated { age_s, evaluation } => (
                PySsrVtecStatus::EVALUATED,
                Some(age_s),
                None,
                Some(evaluation.into()),
            ),
        };
        Self {
            status,
            age_s,
            max_age_s,
            evaluation,
        }
    }
}

#[pymethods]
impl PySsrVtecQueryResult {
    fn __repr__(&self) -> String {
        format!(
            "SsrVtecQueryResult(status={:?}, age_s={:?})",
            self.status, self.age_s
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySsrRawSignal>()?;
    m.add_class::<PySsrSignal>()?;
    m.add_class::<PySsrBiasStatus>()?;
    m.add_class::<PySsrDiscontinuityDetails>()?;
    m.add_class::<PySsrBiasDetails>()?;
    m.add_class::<PyPhaseContinuityToken>()?;
    m.add_class::<PySsrCodeBiasQueryResult>()?;
    m.add_class::<PySsrPhaseBiasQueryResult>()?;
    m.add_class::<PySsrVtecStatus>()?;
    m.add_class::<PySsrVtecQueryResult>()?;
    Ok(())
}
