//! ARAIM integrity bindings.

use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyModule};

use sidereon_core::araim::{
    araim as core_araim, araim_detailed as core_araim_detailed,
    araim_with_algorithm as core_araim_with_algorithm,
    enumerate_fault_modes as core_enumerate_fault_modes, AraimAlgorithm, AraimDetailedResult,
    AraimGeometry, AraimResult, AraimRow, ConstellationIsm, FaultHypothesis, FaultMode,
    FaultModeStatus, IntegrityAllocation, Ism, SatelliteIsm, SatelliteIsmModel,
};
use sidereon_core::geometry::LineOfSight;
use sidereon_core::{GnssSatelliteId, GnssSystem, Wgs84Geodetic};

use crate::events::PyWgs84Geodetic;
use crate::gil::{detached, PyErrExt};
use crate::marshal::{fixed_array_from_any, FinitePolicy, PyGnssSystem};
use crate::np_array;

pub(crate) fn to_araim_err(err: sidereon_core::araim::AraimError) -> PyErr {
    use sidereon_core::araim::AraimError as E;
    let kind = match err {
        E::UnsupportedConstellation(_) => "unsupported_constellation",
        E::InsufficientGeometry => "insufficient_geometry",
        E::UnmonitorableFaultMass => "unmonitorable_fault_mass",
        E::NumericalFailure => "numerical_failure",
        E::InvalidIsm => "invalid_ism",
        E::InvalidAllocation => "invalid_allocation",
        E::Ut1OutsideCoverage(_) => "ut1_outside_coverage",
    };
    let exception = PyValueError::new_err(err.to_string());
    Python::with_gil(|py| {
        let detail = PyDict::new(py);
        let _ = detail.set_item("family", "AraimError");
        let _ = detail.set_item("kind", kind);
        if let E::UnsupportedConstellation(system) = err {
            let _ = detail.set_item("system", PyGnssSystem::from(system));
        }
        let _ = exception.exception(py).setattr("detail", detail);
    });
    exception
}

fn parse_satellite(token: &str) -> PyResult<GnssSatelliteId> {
    token
        .parse()
        .map_err(|err| PyValueError::new_err(format!("invalid satellite_id {token:?}: {err}")))
}

fn satellite_tokens(ids: &[GnssSatelliteId]) -> Vec<String> {
    ids.iter().map(ToString::to_string).collect()
}

fn system_from_satellite(
    satellite_id: GnssSatelliteId,
    system: Option<PyGnssSystem>,
) -> GnssSystem {
    system.map(Into::into).unwrap_or(satellite_id.system)
}

/// One satellite row in an ARAIM geometry snapshot.
#[pyclass(module = "sidereon._sidereon", name = "AraimRow")]
#[derive(Clone)]
pub struct PyAraimRow {
    inner: AraimRow,
}

impl From<AraimRow> for PyAraimRow {
    fn from(inner: AraimRow) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyAraimRow {
    /// Build one ARAIM geometry row.
    ///
    /// `satellite_id` is a token such as `"G01"`. `line_of_sight_ecef` is a
    /// receiver-to-satellite ECEF unit vector with three components.
    /// `elevation_rad` is the receiver elevation angle in radians. `system`
    /// defaults to the constellation encoded in `satellite_id`.
    #[new]
    #[pyo3(signature = (satellite_id, line_of_sight_ecef, elevation_rad, system=None))]
    fn new(
        satellite_id: &str,
        line_of_sight_ecef: &Bound<'_, PyAny>,
        elevation_rad: f64,
        system: Option<PyGnssSystem>,
    ) -> PyResult<Self> {
        let id = parse_satellite(satellite_id)?;
        let los = fixed_array_from_any::<3>(
            "line_of_sight_ecef",
            line_of_sight_ecef,
            FinitePolicy::RequireFinite,
        )?;
        Ok(Self {
            inner: AraimRow {
                id,
                line_of_sight: LineOfSight::new(los[0], los[1], los[2]),
                system: system_from_satellite(id, system),
                elevation_rad,
            },
        })
    }

    /// Satellite token used for ISM lookup and satellite-fault modes.
    #[getter]
    fn satellite_id(&self) -> String {
        self.inner.id.to_string()
    }

    /// Receiver-to-satellite ECEF unit vector as a numpy `(3,)` array.
    #[getter]
    fn line_of_sight_ecef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(
            py,
            &[
                self.inner.line_of_sight.e_x,
                self.inner.line_of_sight.e_y,
                self.inner.line_of_sight.e_z,
            ],
        )
    }

    /// Constellation owning the signal and constellation-fault mode.
    #[getter]
    fn system(&self) -> PyGnssSystem {
        self.inner.system.into()
    }

    /// Elevation angle at the receiver, radians.
    #[getter]
    fn elevation_rad(&self) -> f64 {
        self.inner.elevation_rad
    }

    fn __repr__(&self) -> String {
        format!(
            "AraimRow(satellite_id={:?}, system={}, elevation_rad={})",
            self.inner.id.to_string(),
            self.inner.system.as_str(),
            self.inner.elevation_rad
        )
    }
}

/// A snapshot geometry and clock-column convention for ARAIM.
#[pyclass(module = "sidereon._sidereon", name = "AraimGeometry")]
#[derive(Clone)]
pub struct PyAraimGeometry {
    pub(crate) inner: AraimGeometry,
}

#[pymethods]
impl PyAraimGeometry {
    /// The UT1 departure a permissive UT1 policy accepted, `before_coverage` or `after_coverage`; `None` when every UT1 read was inside the table.
    #[getter]
    fn ut1_degraded(&self) -> Option<&'static str> {
        self.inner.ut1_degraded.map(crate::degrade_reason_label)
    }

    /// Build ARAIM geometry from rows, a receiver, and clock systems.
    ///
    /// `rows` are satellite line-of-sight rows. `receiver` is WGS84 geodetic in
    /// radians and metres. `clock_systems` gives receiver-clock columns in the
    /// same order as the solved state.
    #[new]
    fn new(
        py: Python<'_>,
        rows: Vec<Py<PyAraimRow>>,
        receiver: PyRef<'_, PyWgs84Geodetic>,
        clock_systems: Vec<PyGnssSystem>,
    ) -> PyResult<Self> {
        let rows = rows
            .iter()
            .map(|row| row.borrow(py).inner)
            .collect::<Vec<_>>();
        Ok(Self {
            inner: AraimGeometry {
                rows,
                receiver: Wgs84Geodetic::try_from(&*receiver)?,
                clock_systems: clock_systems.into_iter().map(Into::into).collect(),
                ut1_degraded: None,
            },
        })
    }

    /// Satellite rows, index-aligned through all gain matrices.
    #[getter]
    fn rows(&self) -> Vec<PyAraimRow> {
        self.inner.rows.iter().copied().map(Into::into).collect()
    }

    /// Receiver geodetic position for ENU rotation.
    #[getter]
    fn receiver(&self) -> PyWgs84Geodetic {
        PyWgs84Geodetic::from_core(self.inner.receiver)
    }

    /// Receiver-clock columns in the same order as the solved state.
    #[getter]
    fn clock_systems(&self) -> Vec<PyGnssSystem> {
        self.inner
            .clock_systems
            .iter()
            .copied()
            .map(Into::into)
            .collect()
    }

    fn __repr__(&self) -> String {
        format!("AraimGeometry(rows={})", self.inner.rows.len())
    }
}

/// Integrity and continuity risk allocation for one ARAIM solve.
#[pyclass(module = "sidereon._sidereon", name = "IntegrityAllocation")]
#[derive(Clone, Copy)]
pub struct PyIntegrityAllocation {
    inner: IntegrityAllocation,
}

#[pymethods]
impl PyIntegrityAllocation {
    /// Build an ARAIM integrity allocation.
    ///
    /// `phmi_total` must lie in `[1e-100, 1)`. `phmi_vert`, `phmi_hor`,
    /// `pfa_vert`, `pfa_hor`, `p_threshold_unmonitored`, and `p_emt` must be
    /// `0` where allowed (disabled axis, zero unmonitored or EMT threshold, or
    /// zero `pfa` when no fault modes are monitored) or in `[1e-100, 1)`.
    /// `phmi_vert + phmi_hor` must be positive and at most `phmi_total`,
    /// `p_threshold_unmonitored` must be strictly less than `phmi_total`, and
    /// a disabled axis (`phmi == 0`) must have `pfa == 0`. Values outside these
    /// limits are refused with `ValueError` (`detail["kind"] == "invalid_allocation"`).
    #[new]
    #[pyo3(signature = (
        phmi_total,
        phmi_vert,
        phmi_hor,
        pfa_vert,
        pfa_hor,
        p_threshold_unmonitored,
        max_fault_order,
        p_emt=IntegrityAllocation::lpv_200().p_emt,
    ), text_signature = "(phmi_total, phmi_vert, phmi_hor, pfa_vert, pfa_hor, p_threshold_unmonitored, max_fault_order, p_emt=1.0e-5)")]
    #[allow(clippy::too_many_arguments)]
    fn new(
        phmi_total: f64,
        phmi_vert: f64,
        phmi_hor: f64,
        pfa_vert: f64,
        pfa_hor: f64,
        p_threshold_unmonitored: f64,
        max_fault_order: usize,
        p_emt: f64,
    ) -> Self {
        Self {
            inner: IntegrityAllocation {
                phmi_total,
                phmi_vert,
                phmi_hor,
                pfa_vert,
                pfa_hor,
                p_threshold_unmonitored,
                p_emt,
                max_fault_order,
            },
        }
    }

    /// LPV-200 allocation from the public ARAIM reference material.
    #[staticmethod]
    fn lpv_200() -> Self {
        Self {
            inner: IntegrityAllocation::lpv_200(),
        }
    }

    /// Total probability of hazardous misleading information.
    #[getter]
    fn phmi_total(&self) -> f64 {
        self.inner.phmi_total
    }

    /// Vertical PHMI allocation.
    #[getter]
    fn phmi_vert(&self) -> f64 {
        self.inner.phmi_vert
    }

    /// Horizontal PHMI allocation.
    #[getter]
    fn phmi_hor(&self) -> f64 {
        self.inner.phmi_hor
    }

    /// Vertical false-alert allocation.
    #[getter]
    fn pfa_vert(&self) -> f64 {
        self.inner.pfa_vert
    }

    /// Horizontal false-alert allocation.
    #[getter]
    fn pfa_hor(&self) -> f64 {
        self.inner.pfa_hor
    }

    /// Maximum acceptable unmonitored fault probability mass.
    #[getter]
    fn p_threshold_unmonitored(&self) -> f64 {
        self.inner.p_threshold_unmonitored
    }

    /// Fault-prior threshold used for the effective monitor threshold.
    #[getter]
    fn p_emt(&self) -> f64 {
        self.inner.p_emt
    }

    /// Maximum enumerated satellite-fault order.
    #[getter]
    fn max_fault_order(&self) -> usize {
        self.inner.max_fault_order
    }

    fn __repr__(&self) -> String {
        format!(
            "IntegrityAllocation(phmi_total={}, max_fault_order={})",
            self.inner.phmi_total, self.inner.max_fault_order
        )
    }
}

/// Per-satellite integrity and accuracy model without an identity.
#[pyclass(module = "sidereon._sidereon", name = "SatelliteIsmModel")]
#[derive(Clone, Copy)]
pub struct PySatelliteIsmModel {
    inner: SatelliteIsmModel,
}

#[pymethods]
impl PySatelliteIsmModel {
    /// Build a per-satellite ISM model.
    ///
    /// Effective integrity and accuracy range sigmas must lie in `[1e-30, 1e30]`
    /// m (`sigma_ura_m <= 1e30` m, accuracy sigma no larger than integrity sigma),
    /// nominal biases `b_nom_m` in `[0, 1e30]` m, and `p_sat` equal to `0` or
    /// in `[1e-100, 1)`. Across a geometry the largest-to-smallest integrity
    /// and accuracy sigma ratios must each be at most `1e15`. Values outside
    /// these limits are refused with `ValueError` (`detail["kind"] == "invalid_ism"`).
    #[new]
    #[pyo3(signature = (
        sigma_ura_m,
        sigma_ure_m,
        b_nom_m,
        p_sat,
        effective_sigma_int_m=None,
        effective_sigma_acc_m=None
    ))]
    fn new(
        sigma_ura_m: f64,
        sigma_ure_m: f64,
        b_nom_m: f64,
        p_sat: f64,
        effective_sigma_int_m: Option<f64>,
        effective_sigma_acc_m: Option<f64>,
    ) -> Self {
        Self {
            inner: SatelliteIsmModel {
                sigma_ura_m,
                sigma_ure_m,
                effective_sigma_int_m,
                effective_sigma_acc_m,
                b_nom_m,
                p_sat,
            },
        }
    }

    /// Construct the ADD v3.0 Appendix A dual-frequency local-error model.
    ///
    /// Raises `ValueError` with the detail kind `"invalid_ism"` for `sigma_ura_m`, `sigma_ure_m`
    /// or `b_nom_m` outside [0, 1e30] m, a `p_sat` that is neither 0 nor in [1e-100, 1), and an
    /// elevation outside 5 to 90 degrees.
    #[staticmethod]
    fn add_v3_0(
        system: PyGnssSystem,
        elevation_rad: f64,
        sigma_ura_m: f64,
        sigma_ure_m: f64,
        b_nom_m: f64,
        p_sat: f64,
    ) -> PyResult<Self> {
        SatelliteIsmModel::add_v3_0(
            system.into(),
            elevation_rad,
            sigma_ura_m,
            sigma_ure_m,
            b_nom_m,
            p_sat,
        )
        .map(|inner| Self { inner })
        .map_err(to_araim_err)
    }

    /// Build a per-satellite ISM model with direct effective range sigmas.
    #[staticmethod]
    fn new_with_effective_sigmas(
        sigma_ura_m: f64,
        sigma_ure_m: f64,
        b_nom_m: f64,
        p_sat: f64,
        effective_sigma_int_m: f64,
        effective_sigma_acc_m: f64,
    ) -> Self {
        Self {
            inner: SatelliteIsmModel::new_with_effective_sigmas(
                sigma_ura_m,
                sigma_ure_m,
                b_nom_m,
                p_sat,
                effective_sigma_int_m,
                effective_sigma_acc_m,
            ),
        }
    }

    /// Integrity one-sigma SIS range error, metres.
    #[getter]
    fn sigma_ura_m(&self) -> f64 {
        self.inner.sigma_ura_m
    }

    /// Accuracy and continuity one-sigma SIS range error, metres.
    #[getter]
    fn sigma_ure_m(&self) -> f64 {
        self.inner.sigma_ure_m
    }

    /// Effective integrity one-sigma range error after local terms, metres.
    #[getter]
    fn effective_sigma_int_m(&self) -> Option<f64> {
        self.inner.effective_sigma_int_m
    }

    /// Effective accuracy one-sigma range error after local terms, metres.
    #[getter]
    fn effective_sigma_acc_m(&self) -> Option<f64> {
        self.inner.effective_sigma_acc_m
    }

    /// Nominal SIS bias bound, metres.
    #[getter]
    fn b_nom_m(&self) -> f64 {
        self.inner.b_nom_m
    }

    /// Prior probability for a satellite fault.
    #[getter]
    fn p_sat(&self) -> f64 {
        self.inner.p_sat
    }
}

/// Per-satellite ISM override.
#[pyclass(module = "sidereon._sidereon", name = "SatelliteIsm")]
#[derive(Clone, Copy)]
pub struct PySatelliteIsm {
    inner: SatelliteIsm,
}

#[pymethods]
impl PySatelliteIsm {
    /// Build a satellite-specific ISM model.
    #[new]
    #[pyo3(signature = (
        satellite_id,
        sigma_ura_m,
        sigma_ure_m,
        b_nom_m,
        p_sat,
        effective_sigma_int_m=None,
        effective_sigma_acc_m=None
    ))]
    fn new(
        satellite_id: &str,
        sigma_ura_m: f64,
        sigma_ure_m: f64,
        b_nom_m: f64,
        p_sat: f64,
        effective_sigma_int_m: Option<f64>,
        effective_sigma_acc_m: Option<f64>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: SatelliteIsm {
                id: parse_satellite(satellite_id)?,
                sigma_ura_m,
                sigma_ure_m,
                effective_sigma_int_m,
                effective_sigma_acc_m,
                b_nom_m,
                p_sat,
            },
        })
    }

    /// Build a satellite-specific ISM model with direct effective range sigmas.
    #[staticmethod]
    fn new_with_effective_sigmas(
        satellite_id: &str,
        sigma_ura_m: f64,
        sigma_ure_m: f64,
        b_nom_m: f64,
        p_sat: f64,
        effective_sigma_int_m: f64,
        effective_sigma_acc_m: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: SatelliteIsm::new_with_effective_sigmas(
                parse_satellite(satellite_id)?,
                sigma_ura_m,
                sigma_ure_m,
                b_nom_m,
                p_sat,
                effective_sigma_int_m,
                effective_sigma_acc_m,
            ),
        })
    }

    /// Satellite token for this override.
    #[getter]
    fn satellite_id(&self) -> String {
        self.inner.id.to_string()
    }

    /// Integrity one-sigma SIS range error, metres.
    #[getter]
    fn sigma_ura_m(&self) -> f64 {
        self.inner.sigma_ura_m
    }

    /// Accuracy and continuity one-sigma SIS range error, metres.
    #[getter]
    fn sigma_ure_m(&self) -> f64 {
        self.inner.sigma_ure_m
    }

    /// Effective integrity one-sigma range error after local terms, metres.
    #[getter]
    fn effective_sigma_int_m(&self) -> Option<f64> {
        self.inner.effective_sigma_int_m
    }

    /// Effective accuracy one-sigma range error after local terms, metres.
    #[getter]
    fn effective_sigma_acc_m(&self) -> Option<f64> {
        self.inner.effective_sigma_acc_m
    }

    /// Nominal SIS bias bound, metres.
    #[getter]
    fn b_nom_m(&self) -> f64 {
        self.inner.b_nom_m
    }

    /// Prior probability for a satellite fault.
    #[getter]
    fn p_sat(&self) -> f64 {
        self.inner.p_sat
    }
}

/// Per-constellation fault prior and default satellite model.
#[pyclass(module = "sidereon._sidereon", name = "ConstellationIsm")]
#[derive(Clone, Copy)]
pub struct PyConstellationIsm {
    inner: ConstellationIsm,
}

#[pymethods]
impl PyConstellationIsm {
    /// Build a per-constellation ISM model.
    #[new]
    fn new(system: PyGnssSystem, p_const: f64, default_sat: &PySatelliteIsmModel) -> Self {
        Self {
            inner: ConstellationIsm::new(system.into(), p_const, default_sat.inner),
        }
    }

    /// Constellation identity.
    #[getter]
    fn system(&self) -> PyGnssSystem {
        self.inner.system.into()
    }

    /// Prior probability for a constellation-wide fault.
    #[getter]
    fn p_const(&self) -> f64 {
        self.inner.p_const
    }

    /// Default satellite model for rows in this constellation.
    #[getter]
    fn default_sat(&self) -> PySatelliteIsmModel {
        PySatelliteIsmModel {
            inner: self.inner.default_sat,
        }
    }
}

/// Parsed integrity support message used by ARAIM.
#[pyclass(module = "sidereon._sidereon", name = "Ism")]
#[derive(Clone)]
pub struct PyIsm {
    pub(crate) inner: Ism,
}

#[pymethods]
impl PyIsm {
    /// Build an ISM from constellation defaults and satellite overrides.
    #[new]
    fn new(
        py: Python<'_>,
        constellations: Vec<Py<PyConstellationIsm>>,
        satellites: Vec<Py<PySatelliteIsm>>,
    ) -> Self {
        Self {
            inner: Ism::new(
                constellations
                    .iter()
                    .map(|item| item.borrow(py).inner)
                    .collect(),
                satellites
                    .iter()
                    .map(|item| item.borrow(py).inner)
                    .collect(),
            ),
        }
    }

    /// Per-constellation defaults and constellation-wide fault priors.
    #[getter]
    fn constellations(&self) -> Vec<PyConstellationIsm> {
        self.inner
            .constellations
            .iter()
            .copied()
            .map(|inner| PyConstellationIsm { inner })
            .collect()
    }

    /// Per-satellite overrides.
    #[getter]
    fn satellites(&self) -> Vec<PySatelliteIsm> {
        self.inner
            .satellites
            .iter()
            .copied()
            .map(|inner| PySatelliteIsm { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Ism(constellations={}, satellites={})",
            self.inner.constellations.len(),
            self.inner.satellites.len()
        )
    }
}

/// One ARAIM fault hypothesis.
#[pyclass(module = "sidereon._sidereon", name = "FaultHypothesis")]
#[derive(Clone)]
pub struct PyFaultHypothesis {
    inner: FaultHypothesis,
}

impl From<FaultHypothesis> for PyFaultHypothesis {
    fn from(inner: FaultHypothesis) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyFaultHypothesis {
    /// Satellites excluded by this hypothesis.
    #[getter]
    fn excluded(&self) -> Vec<String> {
        satellite_tokens(&self.inner.excluded)
    }

    /// Constellation excluded by this hypothesis, if any.
    #[getter]
    fn excluded_constellation(&self) -> Option<PyGnssSystem> {
        self.inner.excluded_constellation.map(Into::into)
    }

    /// Prior probability mass for this hypothesis.
    #[getter]
    fn prior(&self) -> f64 {
        self.inner.prior
    }
}

/// Per-hypothesis ARAIM monitor data.
#[pyclass(module = "sidereon._sidereon", name = "FaultMode")]
#[derive(Clone)]
pub struct PyFaultMode {
    inner: FaultMode,
}

impl From<FaultMode> for PyFaultMode {
    fn from(inner: FaultMode) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyFaultMode {
    /// Satellites excluded by this mode.
    #[getter]
    fn excluded(&self) -> Vec<String> {
        satellite_tokens(&self.inner.excluded)
    }

    /// Constellation excluded by this mode, if any.
    #[getter]
    fn excluded_constellation(&self) -> Option<PyGnssSystem> {
        self.inner.excluded_constellation.map(Into::into)
    }

    /// Fault prior probability for this mode.
    #[getter]
    fn prior(&self) -> f64 {
        self.inner.prior
    }

    /// Integrity sigma in local `[east, north, up]`, metres.
    #[getter]
    fn sigma_int_enu_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.sigma_int_enu_m)
    }

    /// Nominal bias bound in local `[east, north, up]`, metres.
    #[getter]
    fn bias_enu_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.bias_enu_m)
    }

    /// Separation monitor threshold in local `[east, north, up]`, metres.
    #[getter]
    fn threshold_enu_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.threshold_enu_m)
    }

    /// True when the remaining satellites give a position; see
    /// `FaultModeStatus.UNMONITORABLE`.
    #[getter]
    fn monitorable(&self) -> bool {
        self.inner.monitorable
    }
}

/// ARAIM protection-level result.
///
/// Every number is the exact result for the given doubles, rounded once; `araim`
/// states which way.
#[pyclass(module = "sidereon._sidereon", name = "AraimResult", eq)]
#[derive(Clone, PartialEq)]
pub struct PyAraimResult {
    inner: AraimResult,
}

impl From<AraimResult> for PyAraimResult {
    fn from(inner: AraimResult) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyAraimResult {
    /// Horizontal protection level, metres. `inf` when `phmi_hor` is zero or no level exists.
    #[getter]
    fn hpl_m(&self) -> f64 {
        self.inner.hpl_m
    }

    /// Vertical protection level, metres. `inf` when `phmi_vert` is zero or no level exists.
    #[getter]
    fn vpl_m(&self) -> f64 {
        self.inner.vpl_m
    }

    /// All-in-view horizontal accuracy sigma, metres.
    #[getter]
    fn sigma_acc_h_m(&self) -> f64 {
        self.inner.sigma_acc_h_m
    }

    /// All-in-view vertical accuracy sigma, metres.
    #[getter]
    fn sigma_acc_v_m(&self) -> f64 {
        self.inner.sigma_acc_v_m
    }

    /// Effective monitor threshold, metres.
    #[getter]
    fn emt_m(&self) -> f64 {
        self.inner.emt_m
    }

    /// Per-mode monitor data, including the fault-free mode first.
    #[getter]
    fn fault_modes(&self) -> Vec<PyFaultMode> {
        self.inner
            .fault_modes
            .iter()
            .cloned()
            .map(Into::into)
            .collect()
    }

    /// Fault probability that no monitored mode covers: modes that are not enumerated,
    /// unmonitorable, or removed in the second allocation pass.
    #[getter]
    fn p_unmonitored(&self) -> f64 {
        self.inner.p_unmonitored
    }

    /// True when ARAIM met the allocation and all PL roots converged.
    #[getter]
    fn available(&self) -> bool {
        self.inner.available
    }

    /// Alias for `available`, kept for compatibility.
    #[getter]
    fn availability(&self) -> bool {
        self.inner.availability
    }

    fn __repr__(&self) -> String {
        format!(
            "AraimResult(hpl_m={}, vpl_m={}, available={})",
            self.inner.hpl_m, self.inner.vpl_m, self.inner.available
        )
    }
}

/// Algorithm for an ARAIM MHSS snapshot.
#[pyclass(
    module = "sidereon._sidereon",
    name = "AraimAlgorithm",
    eq,
    eq_int,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum PyAraimAlgorithm {
    /// Two-pass EU-US Working Group C ARAIM ADD v3.1 MHSS with the caller's maximum fault order.
    CONSERVATIVE,
    /// First-pass EU-US Working Group C ARAIM ADD v3.1 / v3.0 equations with a Brent bracketed search.
    ADD_FIRST_PASS,
    /// Two-pass EU-US Working Group C ARAIM ADD v3.1 MHSS with fault order derived from event probabilities and the unmonitored-risk threshold.
    MAAST_AUTOMATIC,
}

#[pymethods]
impl PyAraimAlgorithm {
    /// Core default algorithm.
    #[staticmethod]
    fn default() -> PyResult<Self> {
        AraimAlgorithm::default().try_into()
    }

    /// Hash consistently with the integer value used in comparisons.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyAraimAlgorithm> for AraimAlgorithm {
    fn from(value: PyAraimAlgorithm) -> Self {
        match value {
            PyAraimAlgorithm::CONSERVATIVE => Self::Conservative,
            PyAraimAlgorithm::ADD_FIRST_PASS => Self::AddFirstPass,
            PyAraimAlgorithm::MAAST_AUTOMATIC => Self::MaastAutomatic,
        }
    }
}

impl TryFrom<AraimAlgorithm> for PyAraimAlgorithm {
    type Error = PyErr;

    fn try_from(value: AraimAlgorithm) -> PyResult<Self> {
        match value {
            AraimAlgorithm::Conservative => Ok(Self::CONSERVATIVE),
            AraimAlgorithm::AddFirstPass => Ok(Self::ADD_FIRST_PASS),
            AraimAlgorithm::MaastAutomatic => Ok(Self::MAAST_AUTOMATIC),
            _ => Err(PyValueError::new_err("unsupported AraimAlgorithm value")),
        }
    }
}

/// Disposition of an enumerated ARAIM fault mode.
#[pyclass(
    module = "sidereon._sidereon",
    name = "FaultModeStatus",
    eq,
    eq_int,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum PyFaultModeStatus {
    /// Retained in the final protection-level and monitor-threshold calculation.
    MONITORED,
    /// Excluded because the remaining satellites give no position: along some direction,
    /// the line-of-sight components of the satellites of each clock deviate from their
    /// mean by at most `2^-46` (root sum of squares), as for satellites at one elevation.
    UNMONITORABLE,
    /// Full-rank subset removed in the second allocation pass and moved to `p_unmonitored`.
    REMOVED_IN_ALLOCATION,
}

#[pymethods]
impl PyFaultModeStatus {
    /// Hash consistently with the integer value used in comparisons.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PyFaultModeStatus> for FaultModeStatus {
    fn from(value: PyFaultModeStatus) -> Self {
        match value {
            PyFaultModeStatus::MONITORED => Self::Monitored,
            PyFaultModeStatus::UNMONITORABLE => Self::Unmonitorable,
            PyFaultModeStatus::REMOVED_IN_ALLOCATION => Self::RemovedInAllocation,
        }
    }
}

impl TryFrom<FaultModeStatus> for PyFaultModeStatus {
    type Error = PyErr;

    fn try_from(value: FaultModeStatus) -> PyResult<Self> {
        match value {
            FaultModeStatus::Monitored => Ok(Self::MONITORED),
            FaultModeStatus::Unmonitorable => Ok(Self::UNMONITORABLE),
            FaultModeStatus::RemovedInAllocation => Ok(Self::REMOVED_IN_ALLOCATION),
            _ => Err(PyValueError::new_err("unsupported FaultModeStatus value")),
        }
    }
}

/// Detailed ARAIM result pairing `AraimResult` with per-mode status.
#[pyclass(
    module = "sidereon._sidereon",
    name = "AraimDetailedResult",
    eq,
    frozen
)]
#[derive(Clone, PartialEq)]
pub struct PyAraimDetailedResult {
    inner: AraimDetailedResult,
}

impl From<AraimDetailedResult> for PyAraimDetailedResult {
    fn from(inner: AraimDetailedResult) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyAraimDetailedResult {
    /// Protection-level result with every enumerated mode in enumeration order.
    #[getter]
    fn result(&self) -> PyAraimResult {
        self.inner.result.clone().into()
    }

    /// Per-mode disposition aligned by index with `result.fault_modes`.
    #[getter]
    fn mode_statuses(&self) -> PyResult<Vec<PyFaultModeStatus>> {
        self.inner
            .mode_statuses
            .iter()
            .copied()
            .map(TryInto::try_into)
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "AraimDetailedResult(hpl_m={}, vpl_m={}, modes={})",
            self.inner.result.hpl_m,
            self.inner.result.vpl_m,
            self.inner.mode_statuses.len()
        )
    }
}

/// Run the two-pass EU-US Working Group C ARAIM ADD v3.1 MHSS algorithm using
/// `allocation.max_fault_order` (`AraimAlgorithm.CONSERVATIVE`).
///
/// The results are exact for the given doubles and rounded once. `vpl_m` is the
/// smallest double at which the integrity equation holds, and `hpl_m` is the root of
/// the sum of squares of both horizontal levels, rounded up. The levels of
/// `AraimAlgorithm.ADD_FIRST_PASS` and all other numbers are rounded to the nearest
/// double. Results do not depend on the order of the satellites.
///
/// Time and memory grow with the number of fault modes: tens of microseconds for ten
/// satellites, about 1 s and 0.1 GB for 150,000 modes. Levels at the jump of a fault
/// mode and satellites placed symmetrically take up to about 50 ms with a few modes,
/// and line-of-sight components or nominal biases below `1e-120` but not zero up to
/// 0.5 s. A list of modes that no memory can be reserved for raises `ValueError` with
/// `detail["kind"] == "numerical_failure"`; a system that promises more memory than it
/// has can still end the process.
///
/// Effective integrity and accuracy range sigmas must lie in `[1e-30, 1e30]` m
/// (`sigma_ura_m <= 1e30` m, largest-to-smallest integrity and accuracy sigma
/// ratios across the geometry each at most `1e15`), nominal biases `b_nom_m`
/// in `[0, 1e30]` m, accuracy sigmas no larger than the integrity sigma of the same
/// satellite, and fault probabilities (`p_sat`, `p_const`) equal to `0`
/// or in `[1e-100, 1)` (otherwise `ValueError` with `detail["kind"] == "invalid_ism"`).
/// Integrity and continuity allocations must have `phmi_total` in `[1e-100, 1)`,
/// `phmi_vert + phmi_hor` positive and at most `phmi_total`,
/// `p_threshold_unmonitored < phmi_total`, and remaining probabilities equal to
/// `0` where allowed (disabled axis, zero unmonitored or EMT threshold, or zero
/// `pfa` when no fault modes are monitored) or in `[1e-100, 1)` (otherwise
/// `ValueError` with `detail["kind"] == "invalid_allocation"`).
#[pyfunction]
fn araim(
    geometry: &PyAraimGeometry,
    ism: &PyIsm,
    allocation: &PyIntegrityAllocation,
) -> PyResult<PyAraimResult> {
    detached(|| core_araim(&geometry.inner, &ism.inner, &allocation.inner))
        .map(Into::into)
        .map_err(to_araim_err)
}

/// Run the selected EU-US Working Group C ARAIM ADD v3.1 MHSS algorithm.
///
/// Accuracy, rounding, time and memory are those of [`araim`].
///
/// Enforces the same ISM range-error, sigma-ratio, bias, fault-probability,
/// and allocation limits as [`araim`], raising `ValueError` with structured
/// `AraimError` `detail` (`"invalid_ism"` or `"invalid_allocation"`).
#[pyfunction]
fn araim_with_algorithm(
    geometry: &PyAraimGeometry,
    ism: &PyIsm,
    allocation: &PyIntegrityAllocation,
    algorithm: PyAraimAlgorithm,
) -> PyResult<PyAraimResult> {
    detached(|| {
        core_araim_with_algorithm(
            &geometry.inner,
            &ism.inner,
            &allocation.inner,
            algorithm.into(),
        )
    })
    .map(Into::into)
    .map_err(to_araim_err)
}

/// Run the selected EU-US Working Group C ARAIM ADD v3.1 MHSS algorithm and
/// report per-mode disposition.
///
/// Accuracy, rounding, time and memory are those of [`araim`].
///
/// Enforces the same ISM range-error, sigma-ratio, bias, fault-probability,
/// and allocation limits as [`araim`], raising `ValueError` with structured
/// `AraimError` `detail` (`"invalid_ism"` or `"invalid_allocation"`).
#[pyfunction]
fn araim_detailed(
    geometry: &PyAraimGeometry,
    ism: &PyIsm,
    allocation: &PyIntegrityAllocation,
    algorithm: PyAraimAlgorithm,
) -> PyResult<PyAraimDetailedResult> {
    detached(|| {
        core_araim_detailed(
            &geometry.inner,
            &ism.inner,
            &allocation.inner,
            algorithm.into(),
        )
    })
    .map(Into::into)
    .map_err(to_araim_err)
}

/// Enumerate ARAIM fault modes in the order used by the MHSS solve.
///
/// The priors are exact for the given doubles, rounded to the nearest double. A list
/// that no memory can be reserved for raises `ValueError` with
/// `detail["kind"] == "numerical_failure"`; a system that promises more memory than it
/// has can still end the process.
///
/// Fault probabilities (`p_sat`, `p_const`) must be `0` or in `[1e-100, 1)`,
/// effective range sigmas (when supplied) in `[1e-30, 1e30]` m (`sigma_ura_m <= 1e30` m),
/// and nominal biases `b_nom_m` in `[0, 1e30]` m (otherwise `ValueError` with
/// `detail["kind"] == "invalid_ism"`). `allocation.p_threshold_unmonitored`
/// must be `0` or in `[1e-100, 1)` (otherwise `ValueError` with
/// `detail["kind"] == "invalid_allocation"`).
#[pyfunction]
fn enumerate_fault_modes(
    geometry: &PyAraimGeometry,
    ism: &PyIsm,
    allocation: &PyIntegrityAllocation,
) -> PyResult<Vec<PyFaultHypothesis>> {
    Ok(
        core_enumerate_fault_modes(&geometry.inner, &ism.inner, &allocation.inner)
            .map_err(to_araim_err)?
            .into_iter()
            .map(Into::into)
            .collect(),
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAraimRow>()?;
    m.add_class::<PyAraimGeometry>()?;
    m.add_class::<PyIntegrityAllocation>()?;
    m.add_class::<PySatelliteIsmModel>()?;
    m.add_class::<PySatelliteIsm>()?;
    m.add_class::<PyConstellationIsm>()?;
    m.add_class::<PyIsm>()?;
    m.add_class::<PyFaultHypothesis>()?;
    m.add_class::<PyFaultMode>()?;
    m.add_class::<PyAraimResult>()?;
    m.add_class::<PyAraimAlgorithm>()?;
    m.add_class::<PyFaultModeStatus>()?;
    m.add_class::<PyAraimDetailedResult>()?;
    m.add_function(wrap_pyfunction!(araim, m)?)?;
    m.add_function(wrap_pyfunction!(araim_with_algorithm, m)?)?;
    m.add_function(wrap_pyfunction!(araim_detailed, m)?)?;
    m.add_function(wrap_pyfunction!(enumerate_fault_modes, m)?)?;
    Ok(())
}
