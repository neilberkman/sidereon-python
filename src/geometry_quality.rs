//! Geometry observability diagnostics shared by positioning solution wrappers.

use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::geometry_quality::{
    classify as core_classify_geometry_quality, GeometryQuality as CoreGeometryQuality,
    GeometryQualityThresholds as CoreGeometryQualityThresholds, ObservabilityTier,
};

/// Observability and covariance-validation tier for an estimated geometry.
#[pyclass(module = "sidereon._sidereon", name = "ObservabilityTier", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum PyObservabilityTier {
    /// At least one solved parameter was not observable.
    RANK_DEFICIENT,
    /// The design was full rank but had no residual degrees of freedom.
    ZERO_REDUNDANCY,
    /// The design had residual degrees of freedom but exceeded a cutoff.
    WEAK,
    /// The design was full rank and within the configured cutoffs.
    NOMINAL,
}

impl From<ObservabilityTier> for PyObservabilityTier {
    fn from(tier: ObservabilityTier) -> Self {
        match tier {
            ObservabilityTier::RankDeficient => Self::RANK_DEFICIENT,
            ObservabilityTier::ZeroRedundancy => Self::ZERO_REDUNDANCY,
            ObservabilityTier::Weak => Self::WEAK,
            ObservabilityTier::Nominal => Self::NOMINAL,
        }
    }
}

#[pymethods]
impl PyObservabilityTier {
    /// Stable lowercase label for this tier.
    #[getter]
    fn label(&self) -> &'static str {
        match self {
            Self::RANK_DEFICIENT => "rank_deficient",
            Self::ZERO_REDUNDANCY => "zero_redundancy",
            Self::WEAK => "weak",
            Self::NOMINAL => "nominal",
        }
    }

    fn __repr__(&self) -> &'static str {
        match self {
            Self::RANK_DEFICIENT => "ObservabilityTier.RANK_DEFICIENT",
            Self::ZERO_REDUNDANCY => "ObservabilityTier.ZERO_REDUNDANCY",
            Self::WEAK => "ObservabilityTier.WEAK",
            Self::NOMINAL => "ObservabilityTier.NOMINAL",
        }
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// Configurable cutoffs for `classify_geometry_quality` / `GeometryQuality.classify`.
#[pyclass(
    module = "sidereon._sidereon",
    name = "GeometryQualityThresholds",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyGeometryQualityThresholds {
    pub(crate) inner: CoreGeometryQualityThresholds,
}

#[pymethods]
impl PyGeometryQualityThresholds {
    /// Build cutoffs for design condition number and GDOP.
    #[new]
    #[pyo3(signature = (cond_cutoff=sidereon_core::geometry_quality::GeometryQualityThresholds::default().cond_cutoff, gdop_cutoff=sidereon_core::geometry_quality::GeometryQualityThresholds::default().gdop_cutoff), text_signature = "(cond_cutoff=1.0e8, gdop_cutoff=10.0)")]
    fn new(cond_cutoff: f64, gdop_cutoff: f64) -> Self {
        Self {
            inner: CoreGeometryQualityThresholds {
                cond_cutoff,
                gdop_cutoff,
            },
        }
    }

    /// Maximum accepted singular-value condition number for a nominal solve.
    #[getter]
    fn cond_cutoff(&self) -> f64 {
        self.inner.cond_cutoff
    }

    /// Maximum accepted GDOP for a nominal solve.
    #[getter]
    fn gdop_cutoff(&self) -> f64 {
        self.inner.gdop_cutoff
    }

    fn __repr__(&self) -> String {
        format!(
            "GeometryQualityThresholds(cond_cutoff={}, gdop_cutoff={})",
            self.inner.cond_cutoff, self.inner.gdop_cutoff
        )
    }
}

/// Geometry observability and covariance-validation diagnostics.
///
/// `ZeroRedundancy` and `Weak` report the core solver's raw validation tier:
/// zero-redundancy bounds are unvalidated unless a propagated prior validates
/// them, and weak-geometry bounds are reported without clamping.
#[pyclass(module = "sidereon._sidereon", name = "GeometryQuality")]
#[derive(Clone, Copy)]
pub struct PyGeometryQuality {
    inner: CoreGeometryQuality,
}

impl From<CoreGeometryQuality> for PyGeometryQuality {
    fn from(inner: CoreGeometryQuality) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyGeometryQuality {
    /// Observability and validation tier.
    #[getter]
    fn tier(&self) -> PyObservabilityTier {
        self.inner.tier.into()
    }

    /// Observation redundancy, defined as `n_obs - n_params`.
    #[getter]
    fn redundancy(&self) -> i32 {
        self.inner.redundancy
    }

    /// Rank of the design matrix used by the solve.
    #[getter]
    fn rank(&self) -> usize {
        self.inner.rank
    }

    /// Singular-value condition number of the design matrix.
    #[getter]
    fn condition_number(&self) -> f64 {
        self.inner.condition_number
    }

    /// Geometric dilution of precision for the solved state.
    #[getter]
    fn gdop(&self) -> f64 {
        self.inner.gdop
    }

    /// Whether residual-based RAIM can test the solve.
    #[getter]
    fn raim_checkable(&self) -> bool {
        self.inner.raim_checkable
    }

    /// Whether residuals or a propagated prior validated the covariance bound.
    #[getter]
    fn covariance_validated(&self) -> bool {
        self.inner.covariance_validated
    }

    /// Classify geometry observability and covariance validation from scalar diagnostics.
    #[staticmethod]
    #[pyo3(signature = (
        rank,
        n_params,
        redundancy,
        condition_number,
        gdop,
        has_valid_prior=false,
        thresholds=None,
    ))]
    fn classify(
        rank: usize,
        n_params: usize,
        redundancy: i32,
        condition_number: f64,
        gdop: f64,
        has_valid_prior: bool,
        thresholds: Option<&PyGeometryQualityThresholds>,
    ) -> Self {
        let cutoffs = thresholds.map(|t| t.inner).unwrap_or_default();
        core_classify_geometry_quality(
            rank,
            n_params,
            redundancy,
            condition_number,
            gdop,
            has_valid_prior,
            cutoffs,
        )
        .into()
    }

    fn __repr__(&self) -> String {
        format!(
            "GeometryQuality(tier={}, redundancy={}, rank={}, gdop={})",
            self.tier().label(),
            self.inner.redundancy,
            self.inner.rank,
            self.inner.gdop
        )
    }
}

/// Classify geometry observability and covariance validation from scalar diagnostics.
#[pyfunction]
#[pyo3(signature = (
    rank,
    n_params,
    redundancy,
    condition_number,
    gdop,
    has_valid_prior=false,
    thresholds=None,
))]
fn classify_geometry_quality(
    rank: usize,
    n_params: usize,
    redundancy: i32,
    condition_number: f64,
    gdop: f64,
    has_valid_prior: bool,
    thresholds: Option<&PyGeometryQualityThresholds>,
) -> PyGeometryQuality {
    PyGeometryQuality::classify(
        rank,
        n_params,
        redundancy,
        condition_number,
        gdop,
        has_valid_prior,
        thresholds,
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyObservabilityTier>()?;
    m.add_class::<PyGeometryQualityThresholds>()?;
    m.add_class::<PyGeometryQuality>()?;
    m.add_function(wrap_pyfunction!(classify_geometry_quality, m)?)?;
    Ok(())
}
