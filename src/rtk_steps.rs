//! The steps before a baseline solve, each as a call of its own: cycle slips, code
//! smoothing, elevation mask, reference satellites and double differences.

use std::collections::BTreeMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::astro::time::ExactEpoch;
use sidereon_core::rtk::{
    apply_elevation_mask, baseline_reference_satellites, double_differences,
    double_differences_with_elevations, hatch_smooth_baseline_code_epochs,
    prepare_cycle_slip_baseline_epochs, prepare_dual_cycle_slip_baseline_epochs,
    BaselineReferenceEpoch, BaselineReferenceSelection, CycleSlipEpoch, CycleSlipObservation,
    CycleSlipSplitArc, DoubleDifference, DualCycleSlipEpoch, DualCycleSlipObservation,
    ElevationMaskEpoch, Observation, ReferenceReport, ReferenceSelection,
};
use sidereon_core::rtk_filter::{CycleSlipPolicy, RtkArcObservation, RtkDualFrequencyObservation};

use crate::exact_time::PyExactEpoch;
use crate::gil::detached_if;
use crate::rtk::{
    cycle_slip_policy_label, extract_cycle_slip_policy, reference_selection, PyCycleSlipSplitArc,
    PyRtkArcObservation, PyRtkDualCycleSlipConfig, PyRtkDualFrequencyObservation,
};
use crate::solve_error_detail::{
    rtk_code_smoothing_error, rtk_cycle_slip_error, rtk_double_difference_error,
};

/// A step over this many epochs takes about a millisecond.
const LONG_ARC: usize = 200;

fn check_epochs<T>(epochs: &[T]) -> PyResult<()> {
    if epochs.is_empty() {
        return Err(PyValueError::new_err("epochs must not be empty"));
    }
    Ok(())
}

/// The observations of base and rover at one epoch.
#[pyclass(module = "sidereon._sidereon", name = "RtkObservationEpoch", frozen)]
#[derive(Clone)]
pub struct PyRtkObservationEpoch {
    base: Vec<RtkArcObservation>,
    rover: Vec<RtkArcObservation>,
}

fn arc_observations(rows: &[RtkArcObservation]) -> Vec<PyRtkArcObservation> {
    rows.iter()
        .cloned()
        .map(|inner| PyRtkArcObservation { inner })
        .collect()
}

fn owned_observations(
    py: Python<'_>,
    rows: &[Py<PyRtkArcObservation>],
    name: &str,
) -> PyResult<Vec<RtkArcObservation>> {
    let rows: Vec<_> = rows
        .iter()
        .map(|row| row.borrow(py).inner.clone())
        .collect();
    let mut found = std::collections::BTreeSet::new();
    match rows.iter().find(|row| !found.insert(&row.satellite_id)) {
        Some(row) => Err(PyValueError::new_err(format!(
            "{name} has two observations of {}",
            row.satellite_id
        ))),
        None => Ok(rows),
    }
}

#[pymethods]
impl PyRtkObservationEpoch {
    /// Pair the observations of base and rover.
    ///
    /// Two observations of one satellite at one receiver raise `ValueError`.
    #[new]
    fn new(
        py: Python<'_>,
        base: Vec<Py<PyRtkArcObservation>>,
        rover: Vec<Py<PyRtkArcObservation>>,
    ) -> PyResult<Self> {
        Ok(Self {
            base: owned_observations(py, &base, "base")?,
            rover: owned_observations(py, &rover, "rover")?,
        })
    }

    /// Observations of the base.
    #[getter]
    fn base(&self) -> Vec<PyRtkArcObservation> {
        arc_observations(&self.base)
    }

    /// Observations of the rover.
    #[getter]
    fn rover(&self) -> Vec<PyRtkArcObservation> {
        arc_observations(&self.rover)
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkObservationEpoch(base={}, rover={})",
            self.base.len(),
            self.rover.len()
        )
    }
}

impl PyRtkObservationEpoch {
    fn to_core(&self) -> CycleSlipEpoch {
        let rows = |rows: &[RtkArcObservation]| {
            rows.iter()
                .cloned()
                .map(|row| CycleSlipObservation {
                    satellite_id: row.satellite_id,
                    ambiguity_id: row.ambiguity_id,
                    code_m: row.code_m,
                    phase_m: row.phase_m,
                    lli: row.lli,
                })
                .collect()
        };
        CycleSlipEpoch {
            base_observations: rows(&self.base),
            rover_observations: rows(&self.rover),
        }
    }
}

impl From<CycleSlipEpoch> for PyRtkObservationEpoch {
    fn from(epoch: CycleSlipEpoch) -> Self {
        let rows = |rows: Vec<CycleSlipObservation>| {
            rows.into_iter()
                .map(|row| RtkArcObservation {
                    satellite_id: row.satellite_id,
                    ambiguity_id: row.ambiguity_id,
                    code_m: row.code_m,
                    phase_m: row.phase_m,
                    lli: row.lli,
                })
                .collect()
        };
        Self {
            base: rows(epoch.base_observations),
            rover: rows(epoch.rover_observations),
        }
    }
}

fn core_epochs(py: Python<'_>, epochs: &[Py<PyRtkObservationEpoch>]) -> Vec<CycleSlipEpoch> {
    epochs
        .iter()
        .map(|epoch| epoch.borrow(py).to_core())
        .collect()
}

fn split_arcs(rows: &[CycleSlipSplitArc]) -> Vec<PyCycleSlipSplitArc> {
    rows.iter()
        .cloned()
        .map(|inner| PyCycleSlipSplitArc { inner })
        .collect()
}

/// The epochs of an arc after the handling of its cycle slips.
#[pyclass(
    module = "sidereon._sidereon",
    name = "RtkCycleSlipPreparation",
    frozen
)]
pub struct PyRtkCycleSlipPreparation {
    epochs: Vec<PyRtkObservationEpoch>,
    dropped_sats: Vec<String>,
    split_arcs: Vec<CycleSlipSplitArc>,
}

#[pymethods]
impl PyRtkCycleSlipPreparation {
    /// The epochs with their new ambiguity ids.
    #[getter]
    fn epochs(&self) -> Vec<PyRtkObservationEpoch> {
        self.epochs.clone()
    }

    /// Satellites left out by the policy `"drop_satellite"`.
    #[getter]
    fn dropped_sats(&self) -> Vec<String> {
        self.dropped_sats.clone()
    }

    /// Parts of arcs that the policy `"split_arc"` cut.
    #[getter]
    fn split_arcs(&self) -> Vec<PyCycleSlipSplitArc> {
        split_arcs(&self.split_arcs)
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkCycleSlipPreparation(epochs={}, dropped_sats={:?}, split_arcs={})",
            self.epochs.len(),
            self.dropped_sats,
            self.split_arcs.len()
        )
    }
}

/// Handle the cycle slips of base and rover on one frequency.
///
/// A slip is an observation whose `lli` has bit 0 set. `policy` is `"split_arc"`, which
/// starts a new ambiguity there, `"drop_satellite"`, which leaves the satellite out of
/// every epoch, or `"error"`, which raises `SolveError`. A satellite that comes back
/// after an epoch without it starts a new ambiguity under every policy.
#[pyfunction]
#[pyo3(
    signature = (epochs, policy=cycle_slip_policy_label(CycleSlipPolicy::default())),
    text_signature = "(epochs, policy='split_arc')"
)]
fn prepare_rtk_cycle_slips(
    py: Python<'_>,
    epochs: Vec<Py<PyRtkObservationEpoch>>,
    policy: &str,
) -> PyResult<PyRtkCycleSlipPreparation> {
    check_epochs(&epochs)?;
    let policy = extract_cycle_slip_policy(policy)?;
    let epochs = core_epochs(py, &epochs);
    let prepared = detached_if(epochs.len() >= LONG_ARC, || {
        prepare_cycle_slip_baseline_epochs(&epochs, policy)
    })
    .map_err(|error| rtk_cycle_slip_error(py, error))?;
    Ok(PyRtkCycleSlipPreparation {
        epochs: prepared.epochs.into_iter().map(Into::into).collect(),
        dropped_sats: prepared.dropped_sats,
        split_arcs: prepared.split_arcs,
    })
}

/// The observations of base and rover on two frequencies at one epoch.
#[pyclass(
    module = "sidereon._sidereon",
    name = "RtkDualFrequencyObservationEpoch",
    frozen
)]
#[derive(Clone)]
pub struct PyRtkDualFrequencyObservationEpoch {
    base: BTreeMap<String, RtkDualFrequencyObservation>,
    rover: BTreeMap<String, RtkDualFrequencyObservation>,
    epoch_sort_key: Option<String>,
    gap_time_s: Option<f64>,
    gap_epoch: Option<ExactEpoch>,
}

type DualObservations = BTreeMap<String, PyRtkDualFrequencyObservation>;

fn dual_observations(rows: &BTreeMap<String, RtkDualFrequencyObservation>) -> DualObservations {
    rows.iter()
        .map(|(satellite, row)| {
            let row = PyRtkDualFrequencyObservation { inner: row.clone() };
            (satellite.clone(), row)
        })
        .collect()
}

#[pymethods]
impl PyRtkDualFrequencyObservationEpoch {
    /// Pair the observations of base and rover, each a mapping of satellite to
    /// observation.
    ///
    /// `gap_time_s`, or `gap_epoch` where seconds in a float are too coarse, is the time
    /// from which gaps in the data are found; without one no gap is. The epochs of an arc
    /// are in order of `epoch_sort_key`, compared as text, or in the order given when none
    /// states one.
    #[new]
    #[pyo3(signature = (base, rover, epoch_sort_key=None, gap_time_s=None, gap_epoch=None))]
    fn new(
        base: DualObservations,
        rover: DualObservations,
        epoch_sort_key: Option<String>,
        gap_time_s: Option<f64>,
        gap_epoch: Option<&PyExactEpoch>,
    ) -> Self {
        let rows = |rows: DualObservations| {
            rows.into_iter()
                .map(|(satellite, row)| (satellite, row.inner))
                .collect()
        };
        Self {
            base: rows(base),
            rover: rows(rover),
            epoch_sort_key,
            gap_time_s,
            gap_epoch: gap_epoch.map(|epoch| epoch.inner),
        }
    }

    /// Observations of the base, by satellite.
    #[getter]
    fn base(&self) -> DualObservations {
        dual_observations(&self.base)
    }

    /// Observations of the rover, by satellite.
    #[getter]
    fn rover(&self) -> DualObservations {
        dual_observations(&self.rover)
    }

    #[getter]
    fn epoch_sort_key(&self) -> Option<String> {
        self.epoch_sort_key.clone()
    }

    #[getter]
    fn gap_time_s(&self) -> Option<f64> {
        self.gap_time_s
    }

    #[getter]
    fn gap_epoch(&self) -> Option<PyExactEpoch> {
        self.gap_epoch.map(|inner| PyExactEpoch { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkDualFrequencyObservationEpoch(base={}, rover={})",
            self.base.len(),
            self.rover.len()
        )
    }
}

impl PyRtkDualFrequencyObservationEpoch {
    fn to_core(&self, index: usize) -> DualCycleSlipEpoch {
        let rows = |rows: &BTreeMap<String, RtkDualFrequencyObservation>| {
            rows.iter()
                .map(|(satellite, row)| DualCycleSlipObservation {
                    satellite_id: satellite.clone(),
                    ambiguity_id: row.ambiguity_id.clone(),
                    p1_m: row.p1_m,
                    p2_m: row.p2_m,
                    phi1_cycles: row.phi1_cycles,
                    phi2_cycles: row.phi2_cycles,
                    f1_hz: row.f1_hz,
                    f2_hz: row.f2_hz,
                    lli1: row.lli1,
                    lli2: row.lli2,
                })
                .collect()
        };
        DualCycleSlipEpoch {
            epoch_sort_key: self
                .epoch_sort_key
                .clone()
                .unwrap_or_else(|| format!("{index:020}")),
            gap_time_s: self.gap_time_s,
            gap_epoch: self.gap_epoch,
            base_observations: rows(&self.base),
            rover_observations: rows(&self.rover),
        }
    }

    fn from_core(epoch: DualCycleSlipEpoch, keyed: bool) -> Self {
        let rows = |rows: Vec<DualCycleSlipObservation>| {
            rows.into_iter()
                .map(|row| {
                    let observation = RtkDualFrequencyObservation {
                        ambiguity_id: row.ambiguity_id,
                        p1_m: row.p1_m,
                        p2_m: row.p2_m,
                        phi1_cycles: row.phi1_cycles,
                        phi2_cycles: row.phi2_cycles,
                        f1_hz: row.f1_hz,
                        f2_hz: row.f2_hz,
                        lli1: row.lli1,
                        lli2: row.lli2,
                    };
                    (row.satellite_id, observation)
                })
                .collect()
        };
        Self {
            base: rows(epoch.base_observations),
            rover: rows(epoch.rover_observations),
            epoch_sort_key: keyed.then_some(epoch.epoch_sort_key),
            gap_time_s: epoch.gap_time_s,
            gap_epoch: epoch.gap_epoch,
        }
    }
}

/// The epochs of a dual-frequency arc after the handling of its cycle slips.
#[pyclass(
    module = "sidereon._sidereon",
    name = "RtkDualCycleSlipPreparation",
    frozen
)]
pub struct PyRtkDualCycleSlipPreparation {
    epochs: Vec<PyRtkDualFrequencyObservationEpoch>,
    dropped_sats: Vec<String>,
    split_arcs: Vec<CycleSlipSplitArc>,
}

#[pymethods]
impl PyRtkDualCycleSlipPreparation {
    /// The epochs with their new ambiguity ids.
    #[getter]
    fn epochs(&self) -> Vec<PyRtkDualFrequencyObservationEpoch> {
        self.epochs.clone()
    }

    /// Satellites left out by the policy `"drop_satellite"`.
    #[getter]
    fn dropped_sats(&self) -> Vec<String> {
        self.dropped_sats.clone()
    }

    /// Parts of arcs that the policy `"split_arc"` cut.
    #[getter]
    fn split_arcs(&self) -> Vec<PyCycleSlipSplitArc> {
        split_arcs(&self.split_arcs)
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkDualCycleSlipPreparation(epochs={}, dropped_sats={:?}, split_arcs={})",
            self.epochs.len(),
            self.dropped_sats,
            self.split_arcs.len()
        )
    }
}

/// Handle the cycle slips of base and rover on two frequencies.
///
/// Slips are found from the loss-of-lock indicators, from gaps in the data, and from
/// steps of the geometry-free and the Melbourne-Wubbena combination. `config` states the
/// policy and the thresholds. Epochs of which only some state an `epoch_sort_key` raise
/// `ValueError`.
#[pyfunction]
#[pyo3(signature = (epochs, config=None))]
fn prepare_dual_rtk_cycle_slips(
    py: Python<'_>,
    epochs: Vec<Py<PyRtkDualFrequencyObservationEpoch>>,
    config: Option<PyRtkDualCycleSlipConfig>,
) -> PyResult<PyRtkDualCycleSlipPreparation> {
    check_epochs(&epochs)?;
    let config = config.map(|config| config.inner).unwrap_or_default();
    let keyed = epochs
        .iter()
        .filter(|epoch| epoch.get().epoch_sort_key.is_some())
        .count();
    if keyed != 0 && keyed != epochs.len() {
        return Err(PyValueError::new_err(
            "epoch_sort_key is stated for some epochs only; state it for all or for none",
        ));
    }
    let epochs: Vec<_> = epochs
        .iter()
        .enumerate()
        .map(|(index, epoch)| epoch.get().to_core(index))
        .collect();
    let prepared = detached_if(epochs.len() >= LONG_ARC, || {
        prepare_dual_cycle_slip_baseline_epochs(&epochs, config.policy, config.options)
    })
    .map_err(|error| rtk_cycle_slip_error(py, error))?;
    Ok(PyRtkDualCycleSlipPreparation {
        epochs: prepared
            .epochs
            .into_iter()
            .map(|epoch| PyRtkDualFrequencyObservationEpoch::from_core(epoch, keyed != 0))
            .collect(),
        dropped_sats: prepared.dropped_sats,
        split_arcs: prepared.split_arcs,
    })
}

/// Smooth the code of base and rover with their carrier phase, by a Hatch filter of at
/// most `hatch_window_cap` epochs.
///
/// The filter of an ambiguity id starts again at an observation whose `lli` has bit 0 set.
/// Handle the slips first with `prepare_rtk_cycle_slips`.
#[pyfunction]
fn smooth_rtk_code(
    py: Python<'_>,
    epochs: Vec<Py<PyRtkObservationEpoch>>,
    hatch_window_cap: usize,
) -> PyResult<Vec<PyRtkObservationEpoch>> {
    check_epochs(&epochs)?;
    let epochs = core_epochs(py, &epochs);
    let smoothed = detached_if(epochs.len() >= LONG_ARC, || {
        hatch_smooth_baseline_code_epochs(&epochs, hatch_window_cap)
    })
    .map_err(|error| rtk_code_smoothing_error(py, error))?;
    Ok(smoothed.into_iter().map(Into::into).collect())
}

type SatellitePositions = BTreeMap<String, [f64; 3]>;

/// The satellites above an elevation mask at the base.
#[pyclass(module = "sidereon._sidereon", name = "RtkElevationMask", frozen)]
pub struct PyRtkElevationMask {
    kept_sats: Vec<Vec<String>>,
    masked_sats: Vec<String>,
}

#[pymethods]
impl PyRtkElevationMask {
    /// The satellites at or above the mask, for each epoch.
    #[getter]
    fn kept_sats(&self) -> Vec<Vec<String>> {
        self.kept_sats.clone()
    }

    /// The satellites below the mask at one epoch or more.
    #[getter]
    fn masked_sats(&self) -> Vec<String> {
        self.masked_sats.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkElevationMask(epochs={}, masked_sats={:?})",
            self.kept_sats.len(),
            self.masked_sats
        )
    }
}

/// Find the satellites at or above `elevation_mask_deg` at the base.
///
/// Each of `epochs` maps satellites to their earth-fixed positions in metres.
#[pyfunction]
fn apply_rtk_elevation_mask(
    py: Python<'_>,
    base_m: [f64; 3],
    epochs: Vec<SatellitePositions>,
    elevation_mask_deg: f64,
) -> PyResult<PyRtkElevationMask> {
    check_epochs(&epochs)?;
    let epochs: Vec<_> = epochs
        .into_iter()
        .map(|satellite_positions_m| ElevationMaskEpoch {
            satellite_positions_m,
        })
        .collect();
    let found = detached_if(epochs.len() >= LONG_ARC, || {
        apply_elevation_mask(base_m, &epochs, elevation_mask_deg)
    })
    .map_err(|error| rtk_double_difference_error(py, error))?;
    Ok(PyRtkElevationMask {
        kept_sats: found
            .epochs
            .into_iter()
            .map(|epoch| epoch.kept_satellite_ids)
            .collect(),
        masked_sats: found.masked_satellite_ids,
    })
}

/// Refuse a reference for a system that no satellite is of.
fn check_systems_used(
    stated: &BaselineReferenceSelection,
    used: &BTreeMap<String, String>,
) -> PyResult<()> {
    if let BaselineReferenceSelection::PerSystem(stated) = stated {
        if let Some(system) = stated.keys().find(|system| !used.contains_key(*system)) {
            return Err(PyValueError::new_err(format!(
                "reference_per_system states {system:?}, a system without satellites here"
            )));
        }
    }
    Ok(())
}

/// Select the reference satellite of each system, keyed by the letter of the system.
///
/// Each of `epochs` maps the satellites that both receivers observe to their earth-fixed
/// positions in metres. Without a stated reference, the satellite with the highest mean
/// elevation at the base is taken among those of all epochs of the system.
/// `reference_satellite` states the one of a single system and `reference_per_system`
/// those of each system; one that is not in every epoch raises `SolveError`.
#[pyfunction]
#[pyo3(signature = (base_m, epochs, reference_satellite=None, reference_per_system=None))]
fn rtk_reference_satellites(
    py: Python<'_>,
    base_m: [f64; 3],
    epochs: Vec<SatellitePositions>,
    reference_satellite: Option<String>,
    reference_per_system: Option<BTreeMap<String, String>>,
) -> PyResult<BTreeMap<String, String>> {
    check_epochs(&epochs)?;
    let selection = reference_selection(reference_satellite, reference_per_system)?;
    let epochs: Vec<_> = epochs
        .into_iter()
        .map(|satellite_positions_m| BaselineReferenceEpoch {
            available_satellite_ids: satellite_positions_m.keys().cloned().collect(),
            satellite_positions_m,
        })
        .collect();
    let found = detached_if(epochs.len() >= LONG_ARC, || {
        baseline_reference_satellites(base_m, &epochs, selection.clone())
    })
    .map_err(|error| rtk_double_difference_error(py, error))?;
    check_systems_used(&selection, &found)?;
    Ok(found)
}

/// One double difference: rover minus base, satellite minus reference satellite.
#[pyclass(
    module = "sidereon._sidereon",
    name = "RtkDoubleDifference",
    frozen,
    eq
)]
#[derive(Clone, PartialEq)]
pub struct PyRtkDoubleDifference {
    inner: DoubleDifference,
}

#[pymethods]
impl PyRtkDoubleDifference {
    #[getter]
    fn satellite_id(&self) -> &str {
        &self.inner.satellite_id
    }

    #[getter]
    fn reference_satellite_id(&self) -> &str {
        &self.inner.reference_satellite_id
    }

    /// Id of the ambiguity, which contains the ids of a split arc.
    #[getter]
    fn ambiguity_id(&self) -> &str {
        &self.inner.ambiguity_id
    }

    /// Code double difference, metres.
    #[getter]
    fn code_m(&self) -> f64 {
        self.inner.code_m
    }

    /// Carrier-phase double difference, metres.
    #[getter]
    fn phase_m(&self) -> f64 {
        self.inner.phase_m
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkDoubleDifference(satellite_id={:?}, reference_satellite_id={:?}, code_m={:.4}, phase_m={:.4})",
            self.inner.satellite_id,
            self.inner.reference_satellite_id,
            self.inner.code_m,
            self.inner.phase_m
        )
    }
}

/// The double differences of one epoch.
#[pyclass(module = "sidereon._sidereon", name = "RtkDoubleDifferences", frozen)]
pub struct PyRtkDoubleDifferences {
    references: BTreeMap<String, String>,
    rows: Vec<DoubleDifference>,
    dropped_sats: Vec<String>,
}

#[pymethods]
impl PyRtkDoubleDifferences {
    /// Reference satellite of each system, keyed by the letter of the system.
    #[getter]
    fn references(&self) -> BTreeMap<String, String> {
        self.references.clone()
    }

    /// One row for each satellite that is no reference.
    #[getter]
    fn rows(&self) -> Vec<PyRtkDoubleDifference> {
        self.rows
            .iter()
            .cloned()
            .map(|inner| PyRtkDoubleDifference { inner })
            .collect()
    }

    /// Satellites that only one of the receivers observes.
    #[getter]
    fn dropped_sats(&self) -> Vec<String> {
        self.dropped_sats.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "RtkDoubleDifferences(references={:?}, rows={}, dropped_sats={:?})",
            self.references,
            self.rows.len(),
            self.dropped_sats
        )
    }
}

/// Form the double differences of code and carrier phase of one epoch.
///
/// With `elevations_deg`, one elevation for each satellite that both receivers observe,
/// the highest satellite of a system is its reference. Without them it is the first by
/// name, which can be a low one. `reference_satellite` states the one of a single system
/// and `reference_per_system` those of each system; elevations beside a stated reference
/// raise `ValueError`. The `lli` of an observation is not read.
#[pyfunction]
#[pyo3(signature = (epoch, *, elevations_deg=None, reference_satellite=None, reference_per_system=None))]
fn rtk_double_differences(
    py: Python<'_>,
    epoch: &PyRtkObservationEpoch,
    elevations_deg: Option<BTreeMap<String, f64>>,
    reference_satellite: Option<String>,
    reference_per_system: Option<BTreeMap<String, String>>,
) -> PyResult<PyRtkDoubleDifferences> {
    let selection = reference_selection(reference_satellite, reference_per_system)?;
    if elevations_deg.is_some() && selection != BaselineReferenceSelection::Auto {
        return Err(PyValueError::new_err(
            "elevations_deg has no effect beside a stated reference satellite",
        ));
    }
    let rows = |rows: &[RtkArcObservation]| -> Vec<Observation> {
        rows.iter()
            .map(|row| Observation {
                satellite_id: row.satellite_id.clone(),
                ambiguity_id: row.ambiguity_id.clone(),
                code_m: row.code_m,
                phase_m: row.phase_m,
            })
            .collect()
    };
    let (base, rover) = (rows(&epoch.base), rows(&epoch.rover));
    let reference = match selection.clone() {
        BaselineReferenceSelection::Auto => ReferenceSelection::Auto,
        BaselineReferenceSelection::Satellite(sat) => ReferenceSelection::Satellite(sat),
        BaselineReferenceSelection::PerSystem(stated) => ReferenceSelection::PerSystem(stated),
    };
    let found = match &elevations_deg {
        Some(elevations) => {
            double_differences_with_elevations(&base, &rover, reference, elevations)
        }
        None => double_differences(&base, &rover, reference),
    }
    .map_err(|error| rtk_double_difference_error(py, error))?;
    let references = match found.reference_satellite_id {
        ReferenceReport::PerSystem(references) => references,
        ReferenceReport::Satellite(satellite) => {
            let system = satellite.chars().take(1).collect();
            BTreeMap::from([(system, satellite)])
        }
    };
    check_systems_used(&selection, &references)?;
    Ok(PyRtkDoubleDifferences {
        references,
        rows: found.double_differences,
        dropped_sats: found.dropped_sats,
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRtkObservationEpoch>()?;
    m.add_class::<PyRtkCycleSlipPreparation>()?;
    m.add_class::<PyRtkDualFrequencyObservationEpoch>()?;
    m.add_class::<PyRtkDualCycleSlipPreparation>()?;
    m.add_class::<PyRtkElevationMask>()?;
    m.add_class::<PyRtkDoubleDifference>()?;
    m.add_class::<PyRtkDoubleDifferences>()?;
    m.add_function(wrap_pyfunction!(prepare_rtk_cycle_slips, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_dual_rtk_cycle_slips, m)?)?;
    m.add_function(wrap_pyfunction!(smooth_rtk_code, m)?)?;
    m.add_function(wrap_pyfunction!(apply_rtk_elevation_mask, m)?)?;
    m.add_function(wrap_pyfunction!(rtk_reference_satellites, m)?)?;
    m.add_function(wrap_pyfunction!(rtk_double_differences, m)?)?;
    Ok(())
}
