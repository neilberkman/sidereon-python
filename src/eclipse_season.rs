//! Orbit eclipse seasons and GNSS yaw-turn seasons.

use std::cell::RefCell;

use pyo3::create_exception;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule};
use pyo3::IntoPyObjectExt;
use sidereon::astro::attitude::gnss::{AttitudeSample, AttitudeTrajectory};
use sidereon::eclipse_season::{
    constellation_seasons_parallel as core_constellation_seasons_parallel,
    constellation_seasons_serial as core_constellation_seasons_serial,
    eclipse_seasons as core_eclipse_seasons, gnss_turn_limits as core_gnss_turn_limits,
    gnss_turn_seasons as core_gnss_turn_seasons, season_geometry as core_season_geometry,
    yaw_rate_beta_limit_rad as core_yaw_rate_beta_limit_rad, BetaLimit, EclipseSeason,
    EclipseSeasonLimit, GnssTurnLimits, GnssTurnSeasons, SatelliteSeasons,
    SeasonError as CoreSeasonError, SeasonGeometry, SeasonOptions, SeasonSpan, ShadowPass,
    TurnLimit, YawTurnSeason,
};

use crate::events::PyEarthShadowModel;
use crate::gil::PyErrExt;
use crate::gnss_attitude::{
    OwnedAttitudeTrajectory, PyAttitudeMode, PyAttitudeSample, PyGnssAttitudeLaw,
    PyOrbitAttitudeTrajectory,
};
use crate::{binding_error, SolveError};

create_exception!(
    _sidereon,
    SeasonError,
    SolveError,
    "Raised when an eclipse-season or yaw-turn-season calculation fails. `detail` carries the structured core error payload."
);

fn season_error(err: CoreSeasonError) -> PyErr {
    let msg = err.to_string();
    let py_err = SeasonError::new_err(msg);
    match err {
        CoreSeasonError::InvalidInput { field, reason } => {
            binding_error(py_err, "invalid_input", |detail| {
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)
            })
        }
        CoreSeasonError::TrajectoryUnavailable { t_s } => {
            binding_error(py_err, "trajectory_unavailable", |detail| {
                detail.set_item("t_s", t_s)
            })
        }
        CoreSeasonError::DegenerateGeometry { t_s, reason } => {
            binding_error(py_err, "degenerate_geometry", |detail| {
                detail.set_item("t_s", t_s)?;
                detail.set_item("reason", reason)
            })
        }
        CoreSeasonError::OpenOrbit { t_s, eccentricity } => {
            binding_error(py_err, "open_orbit", |detail| {
                detail.set_item("t_s", t_s)?;
                detail.set_item("eccentricity", eccentricity)
            })
        }
        CoreSeasonError::Shadow { t_s, source } => binding_error(py_err, "shadow", |detail| {
            detail.set_item("t_s", t_s)?;
            detail.set_item("source", source.to_string())
        }),
        CoreSeasonError::Law(law_err) => binding_error(py_err, "law", |detail| {
            detail.set_item("law", law_err.to_string())
        }),
        CoreSeasonError::Finder(finder_err) => binding_error(py_err, "finder", |detail| {
            detail.set_item("finder", finder_err.to_string())
        }),
        _ => binding_error(py_err, "season_error", |_| Ok(())),
    }
}

/// Refuse a window that ends before it starts, for a whole constellation.
fn refuse_reversed_window(start_s: f64, end_s: f64) -> PyResult<()> {
    if end_s < start_s {
        return Err(season_error(CoreSeasonError::InvalidInput {
            field: "end_s",
            reason: "before start_s",
        }));
    }
    Ok(())
}

/// Criterion bounding an eclipse season.
#[pyclass(module = "sidereon._sidereon", name = "EclipseSeasonLimit", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyEclipseSeasonLimit {
    inner: EclipseSeasonLimit,
}

impl From<EclipseSeasonLimit> for PyEclipseSeasonLimit {
    fn from(inner: EclipseSeasonLimit) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyEclipseSeasonLimit {
    /// Osculating orbit reaches Earth's penumbra.
    #[classattr]
    #[allow(non_snake_case)]
    fn PENUMBRA() -> Self {
        Self {
            inner: EclipseSeasonLimit::Penumbra,
        }
    }

    /// Osculating orbit reaches Earth's umbra.
    #[classattr]
    #[allow(non_snake_case)]
    fn UMBRA() -> Self {
        Self {
            inner: EclipseSeasonLimit::Umbra,
        }
    }

    /// Season bounded by `|beta| < limit_rad` with `limit_rad` in `(0, pi / 2]`.
    #[staticmethod]
    #[pyo3(signature = (limit_rad))]
    fn beta(limit_rad: f64) -> Self {
        Self {
            inner: EclipseSeasonLimit::Beta { limit_rad },
        }
    }

    /// Lowercase variant kind (`"penumbra"`, `"umbra"`, or `"beta"`).
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            EclipseSeasonLimit::Penumbra => "penumbra",
            EclipseSeasonLimit::Umbra => "umbra",
            EclipseSeasonLimit::Beta { .. } => "beta",
            _ => "unknown",
        }
    }

    /// Beta angle limit in radians for `EclipseSeasonLimit.beta(...)`, otherwise `None`.
    #[getter]
    fn limit_rad(&self) -> Option<f64> {
        match self.inner {
            EclipseSeasonLimit::Beta { limit_rad } => Some(limit_rad),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        match self.inner {
            EclipseSeasonLimit::Penumbra => "EclipseSeasonLimit.PENUMBRA".to_string(),
            EclipseSeasonLimit::Umbra => "EclipseSeasonLimit.UMBRA".to_string(),
            EclipseSeasonLimit::Beta { limit_rad } => {
                format!("EclipseSeasonLimit.beta({limit_rad})")
            }
            _ => format!("{:?}", self.inner),
        }
    }
}

/// Configuration for eclipse-season and yaw-turn-season searches.
#[pyclass(module = "sidereon._sidereon", name = "SeasonOptions", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PySeasonOptions {
    inner: SeasonOptions,
}

impl From<SeasonOptions> for PySeasonOptions {
    fn from(inner: SeasonOptions) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySeasonOptions {
    #[new]
    #[pyo3(signature = (
        limit=None,
        earth=None,
        scan_step_s=None,
        time_tolerance_s=None,
        shadow_passes=None,
        gm_m3_s2=None
    ))]
    fn new(
        limit: Option<PyEclipseSeasonLimit>,
        earth: Option<PyEarthShadowModel>,
        scan_step_s: Option<f64>,
        time_tolerance_s: Option<f64>,
        shadow_passes: Option<bool>,
        gm_m3_s2: Option<f64>,
    ) -> Self {
        let mut inner = SeasonOptions::default();
        if let Some(value) = limit {
            inner = inner.with_limit(value.inner);
        }
        if let Some(value) = earth {
            inner = inner.with_earth(value.into());
        }
        if let Some(value) = scan_step_s {
            inner = inner.with_scan_step_s(value);
        }
        if let Some(value) = time_tolerance_s {
            inner = inner.with_time_tolerance_s(value);
        }
        if let Some(value) = shadow_passes {
            inner = inner.with_shadow_passes(value);
        }
        if let Some(value) = gm_m3_s2 {
            inner = inner.with_gm_m3_s2(value);
        }
        Self { inner }
    }

    #[pyo3(signature = (limit))]
    fn with_limit(&self, limit: PyEclipseSeasonLimit) -> Self {
        Self {
            inner: self.inner.with_limit(limit.inner),
        }
    }

    #[pyo3(signature = (earth))]
    fn with_earth(&self, earth: PyEarthShadowModel) -> Self {
        Self {
            inner: self.inner.with_earth(earth.into()),
        }
    }

    #[pyo3(signature = (scan_step_s))]
    fn with_scan_step_s(&self, scan_step_s: f64) -> Self {
        Self {
            inner: self.inner.with_scan_step_s(scan_step_s),
        }
    }

    #[pyo3(signature = (time_tolerance_s))]
    fn with_time_tolerance_s(&self, time_tolerance_s: f64) -> Self {
        Self {
            inner: self.inner.with_time_tolerance_s(time_tolerance_s),
        }
    }

    #[pyo3(signature = (shadow_passes))]
    fn with_shadow_passes(&self, shadow_passes: bool) -> Self {
        Self {
            inner: self.inner.with_shadow_passes(shadow_passes),
        }
    }

    #[pyo3(signature = (gm_m3_s2))]
    fn with_gm_m3_s2(&self, gm_m3_s2: f64) -> Self {
        Self {
            inner: self.inner.with_gm_m3_s2(gm_m3_s2),
        }
    }

    #[getter]
    fn limit(&self) -> PyEclipseSeasonLimit {
        self.inner.limit.into()
    }

    #[getter]
    fn earth(&self) -> PyEarthShadowModel {
        self.inner.earth.into()
    }

    #[getter]
    fn scan_step_s(&self) -> Option<f64> {
        self.inner.scan_step_s
    }

    #[getter]
    fn time_tolerance_s(&self) -> f64 {
        self.inner.time_tolerance_s
    }

    #[getter]
    fn shadow_passes(&self) -> bool {
        self.inner.shadow_passes
    }

    #[getter]
    fn gm_m3_s2(&self) -> f64 {
        self.inner.gm_m3_s2
    }

    fn __repr__(&self) -> String {
        format!(
            "SeasonOptions(limit={}, earth={:?}, scan_step_s={:?}, time_tolerance_s={}, shadow_passes={})",
            PyEclipseSeasonLimit::from(self.inner.limit).__repr__(),
            self.inner.earth,
            self.inner.scan_step_s,
            self.inner.time_tolerance_s,
            self.inner.shadow_passes
        )
    }
}

/// Time span during which `|beta|` remains within a season or yaw-turn threshold.
#[pyclass(module = "sidereon._sidereon", name = "SeasonSpan", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PySeasonSpan {
    inner: SeasonSpan,
}

impl From<SeasonSpan> for PySeasonSpan {
    fn from(inner: SeasonSpan) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySeasonSpan {
    #[getter]
    fn entry_s(&self) -> f64 {
        self.inner.entry_s
    }

    #[getter]
    fn exit_s(&self) -> f64 {
        self.inner.exit_s
    }

    #[getter]
    fn entry_in_window(&self) -> bool {
        self.inner.entry_in_window
    }

    #[getter]
    fn exit_in_window(&self) -> bool {
        self.inner.exit_in_window
    }

    #[getter]
    fn entry_beta_rad(&self) -> f64 {
        self.inner.entry_beta_rad
    }

    #[getter]
    fn exit_beta_rad(&self) -> f64 {
        self.inner.exit_beta_rad
    }

    #[getter]
    fn min_abs_beta_rad(&self) -> f64 {
        self.inner.min_abs_beta_rad
    }

    #[getter]
    fn min_abs_beta_epoch_s(&self) -> f64 {
        self.inner.min_abs_beta_epoch_s
    }

    /// Length of the span (`exit_s - entry_s`), in seconds.
    fn duration_s(&self) -> f64 {
        self.inner.duration_s()
    }

    fn __repr__(&self) -> String {
        format!(
            "SeasonSpan(entry_s={}, exit_s={}, min_abs_beta_rad={})",
            self.inner.entry_s, self.inner.exit_s, self.inner.min_abs_beta_rad
        )
    }
}

/// Single shadow crossing inside an eclipse season.
#[pyclass(module = "sidereon._sidereon", name = "ShadowPass", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyShadowPass {
    inner: ShadowPass,
}

impl From<ShadowPass> for PyShadowPass {
    fn from(inner: ShadowPass) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyShadowPass {
    #[getter]
    fn penumbra_entry_s(&self) -> f64 {
        self.inner.penumbra_entry_s
    }

    #[getter]
    fn penumbra_exit_s(&self) -> f64 {
        self.inner.penumbra_exit_s
    }

    #[getter]
    fn umbra_entry_s(&self) -> Option<f64> {
        self.inner.umbra_entry_s
    }

    #[getter]
    fn umbra_exit_s(&self) -> Option<f64> {
        self.inner.umbra_exit_s
    }

    #[getter]
    fn deepest_s(&self) -> f64 {
        self.inner.deepest_s
    }

    #[getter]
    fn beta_rad(&self) -> f64 {
        self.inner.beta_rad
    }

    #[getter]
    fn duration_s(&self) -> f64 {
        self.inner.duration_s
    }

    #[getter]
    fn umbra_duration_s(&self) -> f64 {
        self.inner.umbra_duration_s
    }

    fn __repr__(&self) -> String {
        format!(
            "ShadowPass(deepest_s={}, duration_s={}, umbra_duration_s={})",
            self.inner.deepest_s, self.inner.duration_s, self.inner.umbra_duration_s
        )
    }
}

/// An eclipse season and its per-revolution shadow crossings.
#[pyclass(module = "sidereon._sidereon", name = "EclipseSeason", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyEclipseSeason {
    inner: EclipseSeason,
}

impl From<EclipseSeason> for PyEclipseSeason {
    fn from(inner: EclipseSeason) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyEclipseSeason {
    #[getter]
    fn span(&self) -> PySeasonSpan {
        self.inner.span.into()
    }

    #[getter]
    fn passes(&self) -> Vec<PyShadowPass> {
        self.inner
            .passes
            .iter()
            .copied()
            .map(PyShadowPass::from)
            .collect()
    }

    /// Shadow crossing with the longest total shadow duration, if any.
    fn longest_pass(&self) -> Option<PyShadowPass> {
        self.inner.longest_pass().copied().map(PyShadowPass::from)
    }

    fn __repr__(&self) -> String {
        format!(
            "EclipseSeason(entry_s={}, exit_s={}, passes={})",
            self.inner.span.entry_s,
            self.inner.span.exit_s,
            self.inner.passes.len()
        )
    }
}

/// Instantaneous orbit, solar beta, and osculating shadow-clearance geometry.
#[pyclass(module = "sidereon._sidereon", name = "SeasonGeometry", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PySeasonGeometry {
    inner: SeasonGeometry,
}

impl From<SeasonGeometry> for PySeasonGeometry {
    fn from(inner: SeasonGeometry) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySeasonGeometry {
    #[getter]
    fn beta_rad(&self) -> f64 {
        self.inner.beta_rad
    }

    #[getter]
    fn penumbra_function_rad(&self) -> f64 {
        self.inner.penumbra_function_rad
    }

    #[getter]
    fn umbra_function_rad(&self) -> f64 {
        self.inner.umbra_function_rad
    }

    #[getter]
    fn penumbra_clearance_rad(&self) -> f64 {
        self.inner.penumbra_clearance_rad
    }

    #[getter]
    fn umbra_clearance_rad(&self) -> f64 {
        self.inner.umbra_clearance_rad
    }

    #[getter]
    fn eccentricity(&self) -> f64 {
        self.inner.eccentricity
    }

    #[getter]
    fn period_s(&self) -> f64 {
        self.inner.period_s
    }

    #[getter]
    fn noon_rate_rad_s(&self) -> Option<f64> {
        self.inner.noon_rate_rad_s
    }

    #[getter]
    fn midnight_rate_rad_s(&self) -> Option<f64> {
        self.inner.midnight_rate_rad_s
    }

    fn __repr__(&self) -> String {
        format!(
            "SeasonGeometry(beta_rad={}, penumbra_clearance_rad={}, period_s={})",
            self.inner.beta_rad, self.inner.penumbra_clearance_rad, self.inner.period_s
        )
    }
}

/// Beta limit below which a GNSS attitude law departs from nominal yaw steering.
#[pyclass(module = "sidereon._sidereon", name = "BetaLimit", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyBetaLimit {
    inner: BetaLimit,
}

impl From<BetaLimit> for PyBetaLimit {
    fn from(inner: BetaLimit) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBetaLimit {
    #[staticmethod]
    #[pyo3(signature = (limit_rad))]
    fn fixed(limit_rad: f64) -> Self {
        Self {
            inner: BetaLimit::Fixed { limit_rad },
        }
    }

    #[staticmethod]
    #[pyo3(signature = (yaw_rate_rad_s))]
    fn yaw_rate(yaw_rate_rad_s: f64) -> Self {
        Self {
            inner: BetaLimit::YawRate { yaw_rate_rad_s },
        }
    }

    #[staticmethod]
    #[pyo3(signature = (enter_rad, exit_rad))]
    fn hysteresis(enter_rad: f64, exit_rad: f64) -> Self {
        Self {
            inner: BetaLimit::Hysteresis {
                enter_rad,
                exit_rad,
            },
        }
    }

    /// Lowercase variant kind (`"fixed"`, `"yaw_rate"`, or `"hysteresis"`).
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            BetaLimit::Fixed { .. } => "fixed",
            BetaLimit::YawRate { .. } => "yaw_rate",
            BetaLimit::Hysteresis { .. } => "hysteresis",
            _ => "unknown",
        }
    }

    #[getter]
    fn limit_rad(&self) -> Option<f64> {
        match self.inner {
            BetaLimit::Fixed { limit_rad } => Some(limit_rad),
            _ => None,
        }
    }

    #[getter]
    fn yaw_rate_rad_s(&self) -> Option<f64> {
        match self.inner {
            BetaLimit::YawRate { yaw_rate_rad_s } => Some(yaw_rate_rad_s),
            _ => None,
        }
    }

    #[getter]
    fn enter_rad(&self) -> Option<f64> {
        match self.inner {
            BetaLimit::Hysteresis { enter_rad, .. } => Some(enter_rad),
            _ => None,
        }
    }

    #[getter]
    fn exit_rad(&self) -> Option<f64> {
        match self.inner {
            BetaLimit::Hysteresis { exit_rad, .. } => Some(exit_rad),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        match self.inner {
            BetaLimit::Fixed { limit_rad } => format!("BetaLimit.fixed({limit_rad})"),
            BetaLimit::YawRate { yaw_rate_rad_s } => {
                format!("BetaLimit.yaw_rate({yaw_rate_rad_s})")
            }
            BetaLimit::Hysteresis {
                enter_rad,
                exit_rad,
            } => format!("BetaLimit.hysteresis(enter_rad={enter_rad}, exit_rad={exit_rad})"),
            _ => format!("{:?}", self.inner),
        }
    }
}

/// Departure of a GNSS attitude law from nominal yaw steering and its beta limit.
#[pyclass(module = "sidereon._sidereon", name = "TurnLimit", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyTurnLimit {
    inner: TurnLimit,
}

impl From<TurnLimit> for PyTurnLimit {
    fn from(inner: TurnLimit) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyTurnLimit {
    #[getter]
    fn mode(&self) -> PyResult<PyAttitudeMode> {
        self.inner.mode.try_into()
    }

    #[getter]
    fn limit(&self) -> PyBetaLimit {
        self.inner.limit.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "TurnLimit(mode={:?}, limit={})",
            self.inner.mode,
            PyBetaLimit::from(self.inner.limit).__repr__()
        )
    }
}

/// Beta limits at which a GNSS attitude law departs from nominal yaw steering.
#[pyclass(module = "sidereon._sidereon", name = "GnssTurnLimits", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyGnssTurnLimits {
    inner: GnssTurnLimits,
}

impl From<GnssTurnLimits> for PyGnssTurnLimits {
    fn from(inner: GnssTurnLimits) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyGnssTurnLimits {
    #[getter]
    fn noon(&self) -> Option<PyTurnLimit> {
        self.inner.noon.map(PyTurnLimit::from)
    }

    #[getter]
    fn midnight(&self) -> Option<PyTurnLimit> {
        self.inner.midnight.map(PyTurnLimit::from)
    }

    #[getter]
    fn low_beta(&self) -> Option<PyTurnLimit> {
        self.inner.low_beta.map(PyTurnLimit::from)
    }

    fn __repr__(&self) -> String {
        format!(
            "GnssTurnLimits(noon={}, midnight={}, low_beta={})",
            self.inner.noon.is_some(),
            self.inner.midnight.is_some(),
            self.inner.low_beta.is_some()
        )
    }
}

/// Span in which a GNSS attitude law departs from nominal yaw steering.
#[pyclass(module = "sidereon._sidereon", name = "YawTurnSeason", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyYawTurnSeason {
    inner: YawTurnSeason,
}

impl From<YawTurnSeason> for PyYawTurnSeason {
    fn from(inner: YawTurnSeason) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyYawTurnSeason {
    #[getter]
    fn mode(&self) -> PyResult<PyAttitudeMode> {
        self.inner.mode.try_into()
    }

    #[getter]
    fn limit(&self) -> PyBetaLimit {
        self.inner.limit.into()
    }

    #[getter]
    fn span(&self) -> PySeasonSpan {
        self.inner.span.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "YawTurnSeason(mode={:?}, entry_s={}, exit_s={})",
            self.inner.mode, self.inner.span.entry_s, self.inner.span.exit_s
        )
    }
}

/// Yaw-turn seasons of a GNSS satellite grouped by regime.
#[pyclass(module = "sidereon._sidereon", name = "GnssTurnSeasons", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyGnssTurnSeasons {
    inner: GnssTurnSeasons,
}

impl From<GnssTurnSeasons> for PyGnssTurnSeasons {
    fn from(inner: GnssTurnSeasons) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyGnssTurnSeasons {
    #[getter]
    fn noon(&self) -> Vec<PyYawTurnSeason> {
        self.inner
            .noon
            .iter()
            .copied()
            .map(PyYawTurnSeason::from)
            .collect()
    }

    #[getter]
    fn midnight(&self) -> Vec<PyYawTurnSeason> {
        self.inner
            .midnight
            .iter()
            .copied()
            .map(PyYawTurnSeason::from)
            .collect()
    }

    #[getter]
    fn low_beta(&self) -> Vec<PyYawTurnSeason> {
        self.inner
            .low_beta
            .iter()
            .copied()
            .map(PyYawTurnSeason::from)
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "GnssTurnSeasons(noon={}, midnight={}, low_beta={})",
            self.inner.noon.len(),
            self.inner.midnight.len(),
            self.inner.low_beta.len()
        )
    }
}

/// Combined eclipse seasons and yaw-turn seasons of one satellite.
#[pyclass(module = "sidereon._sidereon", name = "SatelliteSeasons", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PySatelliteSeasons {
    inner: SatelliteSeasons,
}

impl From<SatelliteSeasons> for PySatelliteSeasons {
    fn from(inner: SatelliteSeasons) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySatelliteSeasons {
    #[getter]
    fn eclipse(&self) -> Vec<PyEclipseSeason> {
        self.inner
            .eclipse
            .iter()
            .cloned()
            .map(PyEclipseSeason::from)
            .collect()
    }

    #[getter]
    fn turns(&self) -> PyGnssTurnSeasons {
        self.inner.turns.clone().into()
    }

    fn __repr__(&self) -> String {
        format!(
            "SatelliteSeasons(eclipse={}, noon={}, midnight={}, low_beta={})",
            self.inner.eclipse.len(),
            self.inner.turns.noon.len(),
            self.inner.turns.midnight.len(),
            self.inner.turns.low_beta.len()
        )
    }
}

struct PyCallbackTrajectory<'py> {
    callback: Bound<'py, PyAny>,
    error: RefCell<Option<PyErr>>,
}

impl<'py> PyCallbackTrajectory<'py> {
    fn new(callback: Bound<'py, PyAny>) -> Self {
        Self {
            callback,
            error: RefCell::new(None),
        }
    }

    fn take_error(&self) -> Option<PyErr> {
        self.error.borrow_mut().take()
    }
}

impl AttitudeTrajectory for PyCallbackTrajectory<'_> {
    fn sample(&self, t_s: f64) -> Option<AttitudeSample> {
        if self.error.borrow().is_some() {
            return None;
        }
        match self.callback.call1((t_s,)) {
            Ok(result) => {
                if result.is_none() {
                    return None;
                }
                match result.extract::<PyAttitudeSample>() {
                    Ok(sample) => Some(sample.0),
                    Err(err) => {
                        *self.error.borrow_mut() = Some(err);
                        None
                    }
                }
            }
            Err(err) => {
                *self.error.borrow_mut() = Some(err);
                None
            }
        }
    }
}

struct BorrowedOwnedTrajectory<'a>(&'a OwnedAttitudeTrajectory);

impl AttitudeTrajectory for BorrowedOwnedTrajectory<'_> {
    fn sample(&self, t_s: f64) -> Option<AttitudeSample> {
        self.0.sample(t_s)
    }
}

struct SerialOrbitTrajectory<'a, 'py> {
    py: Python<'py>,
    traj: &'a PyOrbitAttitudeTrajectory,
}

impl AttitudeTrajectory for SerialOrbitTrajectory<'_, '_> {
    fn sample(&self, t_s: f64) -> Option<AttitudeSample> {
        self.traj
            .with_core(self.py, |core| Ok(core.sample(t_s)))
            .ok()
            .flatten()
    }
}

enum SerialTrajectory<'py> {
    Owned(Box<OwnedAttitudeTrajectory>),
    Orbit(PyRef<'py, PyOrbitAttitudeTrajectory>),
    Callback(PyCallbackTrajectory<'py>),
}

struct BorrowedSerialTrajectory<'a, 'py> {
    py: Python<'py>,
    item: &'a SerialTrajectory<'py>,
}

impl AttitudeTrajectory for BorrowedSerialTrajectory<'_, '_> {
    fn sample(&self, t_s: f64) -> Option<AttitudeSample> {
        match self.item {
            SerialTrajectory::Owned(owned) => owned.sample(t_s),
            SerialTrajectory::Orbit(traj) => traj
                .with_core(self.py, |core| Ok(core.sample(t_s)))
                .ok()
                .flatten(),
            SerialTrajectory::Callback(cb) => cb.sample(t_s),
        }
    }
}

fn outcome_list_to_py<'py>(
    py: Python<'py>,
    results: Vec<Result<SatelliteSeasons, CoreSeasonError>>,
) -> PyResult<Vec<Py<PyAny>>> {
    let mut out = Vec::with_capacity(results.len());
    for item in results {
        match item {
            Ok(seasons) => out.push(PySatelliteSeasons::from(seasons).into_py_any(py)?),
            Err(err) => {
                let py_err = season_error(err);
                out.push(py_err.exception(py).clone().into_any().unbind());
            }
        }
    }
    Ok(out)
}

/// Beta limit `atan(orbital_rate_rad_s / yaw_rate_rad_s)` in radians (Kouba 2009).
#[pyfunction]
#[pyo3(signature = (orbital_rate_rad_s, yaw_rate_rad_s))]
fn yaw_rate_beta_limit_rad(orbital_rate_rad_s: f64, yaw_rate_rad_s: f64) -> PyResult<f64> {
    core_yaw_rate_beta_limit_rad(orbital_rate_rad_s, yaw_rate_rad_s).map_err(season_error)
}

/// Beta limits at which `law` departs from nominal yaw steering.
#[pyfunction]
#[pyo3(signature = (law))]
fn gnss_turn_limits(law: &PyGnssAttitudeLaw) -> PyResult<PyGnssTurnLimits> {
    core_gnss_turn_limits(&law.0)
        .map(PyGnssTurnLimits::from)
        .map_err(season_error)
}

/// Instantaneous orbit, solar beta, and shadow-clearance geometry for one `AttitudeSample`.
#[pyfunction]
#[pyo3(signature = (sample, options=None))]
fn season_geometry(
    sample: &PyAttitudeSample,
    options: Option<&PySeasonOptions>,
) -> PyResult<PySeasonGeometry> {
    let opts = options.map(|o| o.inner).unwrap_or_default();
    core_season_geometry(&sample.0, &opts)
        .map(PySeasonGeometry::from)
        .map_err(season_error)
}

/// Find eclipse seasons (and optional shadow passes) of `trajectory` over `[start_s, end_s]`.
#[pyfunction]
#[pyo3(signature = (trajectory, start_s, end_s, options=None))]
fn eclipse_seasons(
    py: Python<'_>,
    trajectory: &Bound<'_, PyAny>,
    start_s: f64,
    end_s: f64,
    options: Option<&PySeasonOptions>,
) -> PyResult<Vec<PyEclipseSeason>> {
    let opts = options.map(|o| o.inner).unwrap_or_default();
    if let Ok(traj) = trajectory.extract::<PyRef<'_, PyOrbitAttitudeTrajectory>>() {
        if let Some(owned) = traj.snapshot(py)? {
            let seasons =
                crate::gil::release(py, || core_eclipse_seasons(&owned, start_s, end_s, &opts))
                    .map_err(season_error)?;
            return Ok(seasons.into_iter().map(PyEclipseSeason::from).collect());
        }
        return traj.with_core(py, |core_traj| {
            core_eclipse_seasons(&core_traj, start_s, end_s, &opts)
                .map(|seasons| seasons.into_iter().map(PyEclipseSeason::from).collect())
                .map_err(season_error)
        });
    }
    if trajectory.is_callable() {
        let cb = PyCallbackTrajectory::new(trajectory.clone());
        let result = core_eclipse_seasons(&cb, start_s, end_s, &opts);
        if let Some(err) = cb.take_error() {
            return Err(err);
        }
        return result
            .map(|seasons| seasons.into_iter().map(PyEclipseSeason::from).collect())
            .map_err(season_error);
    }
    Err(PyTypeError::new_err(
        "trajectory must be an OrbitAttitudeTrajectory or callable returning AttitudeSample | None",
    ))
}

/// Find yaw-turn seasons of a GNSS satellite under `law` over `[start_s, end_s]`.
#[pyfunction]
#[pyo3(signature = (law, trajectory, start_s, end_s, options=None))]
fn gnss_turn_seasons(
    py: Python<'_>,
    law: &PyGnssAttitudeLaw,
    trajectory: &Bound<'_, PyAny>,
    start_s: f64,
    end_s: f64,
    options: Option<&PySeasonOptions>,
) -> PyResult<PyGnssTurnSeasons> {
    let opts = options.map(|o| o.inner).unwrap_or_default();
    if let Ok(traj) = trajectory.extract::<PyRef<'_, PyOrbitAttitudeTrajectory>>() {
        if let Some(owned) = traj.snapshot(py)? {
            let law_core = law.0;
            let turns = crate::gil::release(py, || {
                core_gnss_turn_seasons(&law_core, &owned, start_s, end_s, &opts)
            })
            .map_err(season_error)?;
            return Ok(PyGnssTurnSeasons::from(turns));
        }
        return traj.with_core(py, |core_traj| {
            core_gnss_turn_seasons(&law.0, &core_traj, start_s, end_s, &opts)
                .map(PyGnssTurnSeasons::from)
                .map_err(season_error)
        });
    }
    if trajectory.is_callable() {
        let cb = PyCallbackTrajectory::new(trajectory.clone());
        let result = core_gnss_turn_seasons(&law.0, &cb, start_s, end_s, &opts);
        if let Some(err) = cb.take_error() {
            return Err(err);
        }
        return result.map(PyGnssTurnSeasons::from).map_err(season_error);
    }
    Err(PyTypeError::new_err(
        "trajectory must be an OrbitAttitudeTrajectory or callable returning AttitudeSample | None",
    ))
}

/// Compute eclipse and yaw-turn seasons for a constellation serially.
///
/// Each element of the returned list is a `SatelliteSeasons` on success or a
/// `SeasonError` instance if that satellite failed (one failure does not stop others).
/// A window that ends before it starts raises `SeasonError` for the whole call.
#[pyfunction]
#[pyo3(signature = (laws, trajectories, start_s, end_s, options=None))]
fn constellation_seasons_serial(
    py: Python<'_>,
    laws: Vec<Option<PyGnssAttitudeLaw>>,
    trajectories: Vec<Bound<'_, PyAny>>,
    start_s: f64,
    end_s: f64,
    options: Option<&PySeasonOptions>,
) -> PyResult<Vec<Py<PyAny>>> {
    if laws.len() != trajectories.len() {
        return Err(PyValueError::new_err(
            "laws and trajectories must have the same length",
        ));
    }
    refuse_reversed_window(start_s, end_s)?;
    let opts = options.map(|o| o.inner).unwrap_or_default();
    let core_laws: Vec<Option<sidereon::astro::attitude::gnss::GnssAttitudeLaw>> =
        laws.into_iter().map(|law| law.map(|l| l.0)).collect();
    let mut wrapped = Vec::with_capacity(trajectories.len());
    for traj in trajectories {
        if let Ok(orbit_traj) = traj.extract::<PyRef<'_, PyOrbitAttitudeTrajectory>>() {
            if let Some(owned) = orbit_traj.snapshot(py)? {
                wrapped.push(SerialTrajectory::Owned(Box::new(owned)));
            } else {
                wrapped.push(SerialTrajectory::Orbit(orbit_traj));
            }
        } else if traj.is_callable() {
            wrapped.push(SerialTrajectory::Callback(PyCallbackTrajectory::new(traj)));
        } else {
            return Err(PyTypeError::new_err(
                "each trajectory must be an OrbitAttitudeTrajectory or callable returning AttitudeSample | None",
            ));
        }
    }
    let results = core_constellation_seasons_serial(
        &core_laws,
        |index| BorrowedSerialTrajectory {
            py,
            item: &wrapped[index],
        },
        start_s,
        end_s,
        &opts,
    );
    for item in &wrapped {
        if let SerialTrajectory::Callback(cb) = item {
            if let Some(err) = cb.take_error() {
                return Err(err);
            }
        }
    }
    outcome_list_to_py(py, results)
}

/// Compute eclipse and yaw-turn seasons for a constellation in parallel with the GIL released.
///
/// Each element of the returned list is a `SatelliteSeasons` on success or a
/// `SeasonError` instance if that satellite failed (one failure does not stop others).
/// A window that ends before it starts raises `SeasonError` for the whole call.
#[pyfunction]
#[pyo3(signature = (laws, trajectories, start_s, end_s, options=None))]
fn constellation_seasons_parallel(
    py: Python<'_>,
    laws: Vec<Option<PyGnssAttitudeLaw>>,
    trajectories: Vec<PyRef<'_, PyOrbitAttitudeTrajectory>>,
    start_s: f64,
    end_s: f64,
    options: Option<&PySeasonOptions>,
) -> PyResult<Vec<Py<PyAny>>> {
    if laws.len() != trajectories.len() {
        return Err(PyValueError::new_err(
            "laws and trajectories must have the same length",
        ));
    }
    refuse_reversed_window(start_s, end_s)?;
    let opts = options.map(|o| o.inner).unwrap_or_default();
    let core_laws: Vec<Option<sidereon::astro::attitude::gnss::GnssAttitudeLaw>> =
        laws.into_iter().map(|law| law.map(|l| l.0)).collect();
    let mut owned = Vec::with_capacity(trajectories.len());
    let mut all_owned = true;
    for traj in &trajectories {
        match traj.snapshot(py)? {
            Some(item) => owned.push(item),
            None => {
                all_owned = false;
                break;
            }
        }
    }
    let results = if all_owned {
        crate::gil::release(py, || {
            core_constellation_seasons_parallel(
                &core_laws,
                |index| BorrowedOwnedTrajectory(&owned[index]),
                start_s,
                end_s,
                &opts,
            )
        })
    } else {
        for traj in &trajectories {
            traj.with_core(py, |_| Ok(()))?;
        }
        // Broadcast stores are guarded by Python borrow handles on the calling thread;
        // serial evaluation produces bit-identical results without crossing the GIL.
        core_constellation_seasons_serial(
            &core_laws,
            |index| SerialOrbitTrajectory {
                py,
                traj: &trajectories[index],
            },
            start_s,
            end_s,
            &opts,
        )
    };
    outcome_list_to_py(py, results)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let err_ty = py.get_type::<SeasonError>();
    err_ty.setattr("detail", py.None())?;
    m.add("SeasonError", err_ty)?;
    m.add_class::<PyEclipseSeasonLimit>()?;
    m.add_class::<PySeasonOptions>()?;
    m.add_class::<PySeasonSpan>()?;
    m.add_class::<PyShadowPass>()?;
    m.add_class::<PyEclipseSeason>()?;
    m.add_class::<PySeasonGeometry>()?;
    m.add_class::<PyBetaLimit>()?;
    m.add_class::<PyTurnLimit>()?;
    m.add_class::<PyGnssTurnLimits>()?;
    m.add_class::<PyYawTurnSeason>()?;
    m.add_class::<PyGnssTurnSeasons>()?;
    m.add_class::<PySatelliteSeasons>()?;
    m.add_function(wrap_pyfunction!(yaw_rate_beta_limit_rad, m)?)?;
    m.add_function(wrap_pyfunction!(gnss_turn_limits, m)?)?;
    m.add_function(wrap_pyfunction!(season_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse_seasons, m)?)?;
    m.add_function(wrap_pyfunction!(gnss_turn_seasons, m)?)?;
    m.add_function(wrap_pyfunction!(constellation_seasons_serial, m)?)?;
    m.add_function(wrap_pyfunction!(constellation_seasons_parallel, m)?)?;
    Ok(())
}
