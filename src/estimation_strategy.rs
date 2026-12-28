//! Named estimation strategies, the operation order they solve with and the solver of a
//! position solve.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::estimation::{
    AmbiguityIdPolicy, DifferencingMode, EstimateError, EstimateInput, EstimateOptions,
    EstimateOutput, EstimationRecipe, FrameRecipe, NormalRecipe, PartialResolution, RangeRecipe,
    ReferenceTarget, ResidualNormRecipe, ResolvedStrategy, SagnacRecipe, ScreenKind, SolverRecipe,
    StrategyId, Technique,
};

/// A class with one member per variant of an engine enum.
macro_rules! selector {
    (
        $(#[$class_doc:meta])*
        $class:ident $name:tt = $engine:ident {
            $($(#[$member_doc:meta])* $member:ident = $variant:ident,)+
        }
        $({ $($method:tt)* })?
    ) => {
        $(#[$class_doc])*
        #[pyclass(module = "sidereon._sidereon", name = $name, eq, eq_int, frozen)]
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        #[allow(non_camel_case_types)]
        pub enum $class {
            $($(#[$member_doc])* $member,)+
        }

        #[pymethods]
        impl $class {
            $($($method)*)?

            /// Hash as the integer that the member equals.
            fn __hash__(&self) -> isize {
                *self as isize
            }
        }

        impl From<$class> for $engine {
            fn from(value: $class) -> Self {
                match value {
                    $($class::$member => Self::$variant,)+
                }
            }
        }

        impl From<$engine> for $class {
            fn from(value: $engine) -> Self {
                match value {
                    $($engine::$variant => Self::$member,)+
                }
            }
        }
    };
}

selector! {
    /// What a strategy estimates.
    PyEstimationTechnique "EstimationTechnique" = Technique {
        /// A single-point position from pseudoranges.
        SPP = Spp,
        /// A baseline from double differences of code and phase.
        RTK = Rtk,
        /// A precise point position from ionosphere-free code and phase.
        PPP = Ppp,
    }
}

selector! {
    /// The reference that a strategy follows.
    PyReferenceTarget "ReferenceTarget" = ReferenceTarget {
        /// The position solve of `solve_spp`.
        SKYFIELD = Skyfield,
        /// The baseline solves, in the arithmetic of RTKLIB.
        RTKLIB = Rtklib,
        /// SciPy's least squares. No strategy has it; `SolverRecipe` names its solver.
        SCIPY = Scipy,
        /// The precise point positions.
        PPP_ORACLE = PppOracle,
        /// A position solve with the trust region of `SolverRecipe.OWNED_DETERMINISTIC_TRF`.
        OWNED_DETERMINISTIC = OwnedDeterministic,
    }
}

selector! {
    /// The linear solve and factorization of an estimation.
    ///
    /// As the `solver` of `solve_spp` it selects the trust region that solves each new
    /// selection: `NALGEBRA_TRF_LEGACY` with an LU factorization, `OWNED_DETERMINISTIC_TRF` with
    /// scalar operations in a fixed order, which give the same bits on every platform, and
    /// `SCIPY_HOST_LAPACK_REFERENCE` with the step of SciPy. The other members take SciPy's
    /// trust region with the step of MINPACK.
    PySolverRecipe "SolverRecipe" = SolverRecipe {
        NALGEBRA_TRF_LEGACY = NalgebraTrfLegacy,
        FLAT_GAUSSIAN_FIRST_TIE = FlatGaussianFirstTie,
        DENSE_GAUSSIAN_LAST_TIE = DenseGaussianLastTie,
        SCIPY_HOST_LAPACK_REFERENCE = ScipyHostLapackReference,
        OWNED_DETERMINISTIC_CHOLESKY = OwnedDeterministicCholesky,
        OWNED_DETERMINISTIC_TRF = OwnedDeterministicTrf,
    }
}

selector! {
    /// How a strategy places the transmission time and forms the range.
    PyRangeRecipe "RangeRecipe" = RangeRecipe {
        /// The transmission time from the measured pseudorange, as RTKLIB `satposs` places it.
        RTKLIB_SATPOSS_PSEUDORANGE = RtklibSatpossPseudorange,
        /// The geometric light time from the receiver's time tag in a fixed number of steps.
        SPP_MEASURED_PSEUDORANGE_FIXED_ITER = SppMeasuredPseudorangeFixedIter,
        /// As before, with the transmission time rounded to microseconds.
        OBSERVABLE_ROUNDED_MICROSECOND_FIXED_ITER = ObservableRoundedMicrosecondFixedIter,
        /// Satellite positions at transmission that the caller states, with the first-order
        /// Sagnac term.
        RTK_PROVIDED_TX_FIRST_ORDER_SAGNAC = RtkProvidedTxFirstOrderSagnac,
        /// The geometric light time iterated until it converges, with the rotation in closed form.
        CANONICAL_LIGHT_TIME_CLOSED_FORM_SAGNAC = CanonicalLightTimeClosedFormSagnac,
    }
}

selector! {
    /// How a strategy corrects the rotation of the earth during the flight of the signal.
    PySagnacRecipe "SagnacRecipe" = SagnacRecipe {
        /// The satellite position rotated about the z axis.
        CLOSED_FORM_Z_ROTATION = ClosedFormZRotation,
        /// The first-order term of RTKLIB `geodist` added to the range.
        RTKLIB_FIRST_ORDER_SCALAR = RtklibFirstOrderScalar,
        /// No correction.
        OFF = Off,
    }
}

selector! {
    /// The local frame of a strategy.
    PyFrameRecipe "FrameRecipe" = FrameRecipe {
        /// The geodetic position in three steps, scaled by the astronomical unit.
        SPP_SKYFIELD_AU_THREE_ITER = SppSkyfieldAuThreeIter,
        /// The east-north-up rotation of the dilution of precision.
        DOP_ENU_ROTATION = DopEnuRotation,
        /// The geodetic position on WGS 84 in closed form.
        CANONICAL_WGS84 = CanonicalWgs84,
    }
}

selector! {
    /// How a strategy forms and reduces the normal equations.
    PyNormalRecipe "NormalRecipe" = NormalRecipe {
        SPP_WEIGHTED_RESIDUAL_FINITE_DIFFERENCE = SppWeightedResidualFiniteDifference,
        RTK_DOUBLE_DIFFERENCE_BLOCK_FIRST_TIE = RtkDoubleDifferenceBlockFirstTie,
        PPP_DENSE_LAST_TIE = PppDenseLastTie,
        /// The square root of the information matrix.
        CANONICAL_SQUARE_ROOT = CanonicalSquareRoot,
    }
}

selector! {
    /// The test of the residuals that belongs to a technique.
    PyScreenKind "ScreenKind" = ScreenKind {
        /// The chi-square test of the weighted sum, with the exclusion of `qc_fde`.
        RAIM_CHI_SQUARE = RaimChiSquare,
        /// The worst normalized residual of a fixed baseline against a limit.
        RTK_FIXED_RESIDUAL_VALIDATION = RtkFixedResidualValidation,
        /// The worst residual of a float precise point position against a limit, left out
        /// while the fit improves.
        PPP_FLOAT_LEAVE_ONE_OUT = PppFloatLeaveOneOut,
    }
    {
        /// How the test normalizes single residuals, or `None` for a test of their sum.
        #[getter]
        fn residual_norm(&self) -> Option<PyResidualNormRecipe> {
            ScreenKind::from(*self).residual_norm().map(Into::into)
        }
    }
}

selector! {
    /// How a test of single residuals normalizes them.
    PyResidualNormRecipe "ResidualNormRecipe" = ResidualNormRecipe {
        /// The residual times the inverse sigma of its row.
        RTK_INVERSE_SIGMA_RESIDUAL = RtkInverseSigmaResidual,
        /// The magnitude of the residual times the square root of the inverse sigma.
        PPP_INVERSE_SIGMA_MAGNITUDE = PppInverseSigmaMagnitude,
    }
}

selector! {
    /// What the ambiguities of a strategy are differences of.
    PyDifferencingMode "DifferencingMode" = DifferencingMode {
        /// Double differences against one reference satellite per system.
        DOUBLE_DIFFERENCE_PER_SYSTEM_REFERENCE = DoubleDifferencePerSystemReference,
        /// One ambiguity per satellite.
        UNDIFFERENCED = Undifferenced,
    }
}

/// The operation order of a strategy, one choice for each stage.
#[pyclass(module = "sidereon._sidereon", name = "EstimationRecipe", frozen, eq)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyEstimationRecipe(EstimationRecipe);

#[pymethods]
impl PyEstimationRecipe {
    #[getter]
    fn range(&self) -> PyRangeRecipe {
        self.0.range.into()
    }

    #[getter]
    fn sagnac(&self) -> PySagnacRecipe {
        self.0.sagnac.into()
    }

    #[getter]
    fn frame(&self) -> PyFrameRecipe {
        self.0.frame.into()
    }

    #[getter]
    fn normal(&self) -> PyNormalRecipe {
        self.0.normal.into()
    }

    /// The solver of the RTK, PPP and trust-region solves. The reference position solve takes
    /// the least-squares steps of RTKLIB and does not read it.
    #[getter]
    fn solver(&self) -> PySolverRecipe {
        self.0.solver.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "EstimationRecipe(range={:?}, sagnac={:?}, frame={:?}, normal={:?}, solver={:?})",
            self.0.range, self.0.sagnac, self.0.frame, self.0.normal, self.0.solver
        )
    }
}

/// How the integers of a solve are formed and accepted.
///
/// A `ratio_threshold` of 0 switches the ratio test off, as in the solves. One between 0 and
/// 1, below 0 or not finite raises `ValueError`.
#[pyclass(module = "sidereon._sidereon", name = "AmbiguityIdPolicy", frozen, eq)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyAmbiguityIdPolicy(AmbiguityIdPolicy);

/// The thresholds that the solves accept.
fn check_ratio(ratio_threshold: f64) -> PyResult<f64> {
    if ratio_threshold.is_finite() && (ratio_threshold == 0.0 || ratio_threshold >= 1.0) {
        return Ok(ratio_threshold);
    }
    Err(PyValueError::new_err(format!(
        "ratio_threshold must be 0 for no ratio test, or finite and at least 1, \
         got {ratio_threshold}"
    )))
}

#[pymethods]
impl PyAmbiguityIdPolicy {
    /// The policy of a fixed static baseline: double differences, with subsets of at least
    /// `partial_min_ambiguities` where the whole set fails the ratio test.
    #[staticmethod]
    fn rtk_static(ratio_threshold: f64, partial_min_ambiguities: usize) -> PyResult<Self> {
        Ok(Self(AmbiguityIdPolicy::rtk_static(
            check_ratio(ratio_threshold)?,
            partial_min_ambiguities,
        )))
    }

    /// The policy of the sequential baseline filter: double differences, the whole set or
    /// none.
    #[staticmethod]
    fn rtk_sequential(ratio_threshold: f64) -> PyResult<Self> {
        Ok(Self(AmbiguityIdPolicy::rtk_sequential(check_ratio(
            ratio_threshold,
        )?)))
    }

    /// The policy of a fixed precise point position: one ambiguity per satellite, the whole
    /// set or none.
    #[staticmethod]
    fn ppp(ratio_threshold: f64) -> PyResult<Self> {
        Ok(Self(AmbiguityIdPolicy::ppp(check_ratio(ratio_threshold)?)))
    }

    #[getter]
    fn differencing(&self) -> PyDifferencingMode {
        self.0.differencing.into()
    }

    /// Whether the search leaves out systems whose ambiguities stay float.
    #[getter]
    fn float_only_gating(&self) -> bool {
        self.0.float_only_gating
    }

    /// The least number of ambiguities of a subset, or `None` where only the whole set
    /// counts.
    #[getter]
    fn partial_min_ambiguities(&self) -> Option<usize> {
        match self.0.partial {
            PartialResolution::Disabled => None,
            PartialResolution::Exhaustive { min_ambiguities } => Some(min_ambiguities),
        }
    }

    #[getter]
    fn ratio_threshold(&self) -> f64 {
        self.0.ratio_threshold
    }

    fn __repr__(&self) -> String {
        let partial = self
            .partial_min_ambiguities()
            .map_or_else(|| "None".to_owned(), |count| count.to_string());
        format!(
            "AmbiguityIdPolicy(differencing={:?}, partial_min_ambiguities={partial}, \
             ratio_threshold={:?})",
            self.0.differencing, self.0.ratio_threshold
        )
    }
}

/// A named way to solve, for the `strategy` of `solve_spp`, `solve_rtk_float`,
/// `solve_rtk_fixed`, `solve_ppp_float` and `solve_ppp_fixed`.
///
/// `reference(technique, target)` names the solve that follows `target`: `SKYFIELD` or
/// `OWNED_DETERMINISTIC` for `SPP`, `RTKLIB` for `RTK`, `PPP_ORACLE` for `PPP`. Another pair
/// raises `ValueError`. The first one of each technique is what its functions do without a
/// `strategy`. `canonical(technique)` names the solve with the converged light time, the
/// geodetic frame in closed form and square-root factorizations.
#[pyclass(module = "sidereon._sidereon", name = "EstimationStrategy", frozen, eq)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyEstimationStrategy(ResolvedStrategy);

impl PyEstimationStrategy {
    fn resolve(id: StrategyId) -> PyResult<Self> {
        ResolvedStrategy::resolve(id)
            .map(Self)
            .map_err(|error| match error {
                EstimateError::IncompatibleTarget { technique, target } => PyValueError::new_err(
                    format!("no strategy for {technique:?} follows {target:?}"),
                ),
                error => PyValueError::new_err(format!("{error:?}")),
            })
    }

    /// Solve `input` with this strategy.
    pub(crate) fn estimate(
        &self,
        input: EstimateInput<'_>,
    ) -> Result<EstimateOutput, EstimateError> {
        sidereon_core::estimation::estimate(input, EstimateOptions::new(self.0.id))
    }

    /// Refuse a strategy of another technique than `technique`.
    pub(crate) fn check_technique(&self, technique: PyEstimationTechnique) -> PyResult<()> {
        let technique = Technique::from(technique);
        if self.0.technique == technique {
            return Ok(());
        }
        Err(PyValueError::new_err(format!(
            "strategy is for {:?}, not for {technique:?}",
            self.0.technique
        )))
    }
}

#[pymethods]
impl PyEstimationStrategy {
    #[staticmethod]
    fn reference(technique: PyEstimationTechnique, target: PyReferenceTarget) -> PyResult<Self> {
        Self::resolve(StrategyId::Reference {
            technique: technique.into(),
            target: target.into(),
        })
    }

    #[staticmethod]
    fn canonical(technique: PyEstimationTechnique) -> PyResult<Self> {
        Self::resolve(StrategyId::Canonical {
            technique: technique.into(),
        })
    }

    #[getter]
    fn technique(&self) -> PyEstimationTechnique {
        self.0.technique.into()
    }

    /// The reference it follows, or `None` for a canonical strategy.
    #[getter]
    fn target(&self) -> Option<PyReferenceTarget> {
        match self.0.id {
            StrategyId::Reference { target, .. } => Some(target.into()),
            StrategyId::Canonical { .. } => None,
        }
    }

    /// The operation order the strategy solves with.
    #[getter]
    fn recipe(&self) -> PyEstimationRecipe {
        PyEstimationRecipe(self.0.recipe)
    }

    /// The tests of the residuals that belong to the technique.
    #[getter]
    fn screens(&self) -> Vec<PyScreenKind> {
        self.0.screens.iter().map(|&kind| kind.into()).collect()
    }

    /// How the strategy forms and accepts integers, or `None` for `SPP`, which has none.
    /// Only `RTK` reads `partial_min_ambiguities`.
    fn ambiguity_id_policy(
        &self,
        ratio_threshold: f64,
        partial_min_ambiguities: usize,
    ) -> PyResult<Option<PyAmbiguityIdPolicy>> {
        Ok(self
            .0
            .ambiguity_id_policy(check_ratio(ratio_threshold)?, partial_min_ambiguities)
            .map(PyAmbiguityIdPolicy))
    }

    fn __repr__(&self) -> String {
        match self.0.id {
            StrategyId::Reference { technique, target } => {
                format!("EstimationStrategy.reference({technique:?}, {target:?})")
            }
            StrategyId::Canonical { technique } => {
                format!("EstimationStrategy.canonical({technique:?})")
            }
        }
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEstimationTechnique>()?;
    m.add_class::<PyReferenceTarget>()?;
    m.add_class::<PySolverRecipe>()?;
    m.add_class::<PyRangeRecipe>()?;
    m.add_class::<PySagnacRecipe>()?;
    m.add_class::<PyFrameRecipe>()?;
    m.add_class::<PyNormalRecipe>()?;
    m.add_class::<PyScreenKind>()?;
    m.add_class::<PyResidualNormRecipe>()?;
    m.add_class::<PyDifferencingMode>()?;
    m.add_class::<PyEstimationRecipe>()?;
    m.add_class::<PyAmbiguityIdPolicy>()?;
    m.add_class::<PyEstimationStrategy>()?;
    Ok(())
}
