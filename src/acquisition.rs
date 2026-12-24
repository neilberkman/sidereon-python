//! Private bridge to the engine's decisions for fetching GNSS products.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use sidereon_core::acquisition::{
    catalog_source_action, is_retryable_product_status, product_request_target,
    resolve_product_redirect, summarize_catalog_sources, CenterAbsenceReason, CenterIssueOutcome,
    CommonIssueError, CommonIssuePlan, CommonIssueRequirement, CommonIssueStep,
    ProductRequestRefusal, ProductRequestTarget, ProductSourceAction, ProductSourceOutcome,
    ProductSourceSummary, DEFAULT_PRODUCT_REQUEST_ATTEMPTS, DEFAULT_PRODUCT_RETRY_WAIT,
    DEFAULT_PRODUCT_STALL_TIMEOUT, MAX_PRODUCT_REQUEST_ATTEMPTS,
};
use sidereon_core::data::{
    validate_exact_product_set, AnalysisCenter, ExactProductSetError, ProductDate, ProductDateTime,
    ProductIdentity, UltraIssue, PRODUCT_CACHE_LAYOUT_ROOT,
};

use crate::data_catalog::identity_json;
use crate::exact_cache::{identity, source};

fn value_error(error: impl ToString) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Checked URL, credential scope code and whether `http` was changed.
type Target = (String, &'static str, bool);

fn target(value: ProductRequestTarget) -> Target {
    (
        value.url,
        value.credentials.code(),
        value.upgraded_from_http,
    )
}

/// `ValueError(message, code)`; neither holds a part of the address.
fn refusal(error: ProductRequestRefusal) -> PyErr {
    PyValueError::new_err((error.to_string(), error.code()))
}

/// Check the first address of a product request.
#[pyfunction]
fn _product_request_target(distribution_source: &str, url: &str) -> PyResult<Target> {
    product_request_target(source(distribution_source)?, url)
        .map(target)
        .map_err(refusal)
}

/// Check the `Location` of a redirect.
#[pyfunction]
fn _resolve_product_redirect(
    distribution_source: &str,
    current: &str,
    location: &str,
    redirects_followed: u8,
) -> PyResult<Target> {
    resolve_product_redirect(
        source(distribution_source)?,
        current,
        location,
        redirects_followed,
    )
    .map(target)
    .map_err(refusal)
}

fn source_outcome(code: &str) -> PyResult<ProductSourceOutcome> {
    match code {
        "not_published" => Ok(ProductSourceOutcome::NotPublished),
        "offline_miss" => Ok(ProductSourceOutcome::OfflineMiss),
        "retired" => Ok(ProductSourceOutcome::Retired),
        "not_carried" => Ok(ProductSourceOutcome::NotCarried),
        "unavailable" => Ok(ProductSourceOutcome::Unavailable),
        "rejected" => Ok(ProductSourceOutcome::Rejected),
        _ => Err(value_error("unknown product source outcome")),
    }
}

/// Whether a catalog fetch asks its next source after this outcome.
#[pyfunction]
fn _catalog_source_continues(outcome: &str) -> PyResult<bool> {
    Ok(catalog_source_action(source_outcome(outcome)?) == ProductSourceAction::Continue)
}

/// Position of the attempt whose error ends the fetch, or `None` if the product
/// is absent.
#[pyfunction]
fn _catalog_failed_attempt(outcomes: Vec<String>) -> PyResult<Option<usize>> {
    let outcomes = outcomes
        .iter()
        .map(|code| source_outcome(code))
        .collect::<PyResult<Vec<_>>>()?;
    match summarize_catalog_sources(&outcomes) {
        Some(ProductSourceSummary::Absent) => Ok(None),
        Some(ProductSourceSummary::Failed { attempt }) => Ok(Some(attempt)),
        _ => Err(value_error("the source list is empty")),
    }
}

/// Whether an absence reason of a report says that the center failed.
#[pyfunction]
fn _center_absence_is_failure(code: &str) -> bool {
    [
        CenterAbsenceReason::NoCandidate,
        CenterAbsenceReason::CatalogUnavailable,
        CenterAbsenceReason::OfflineCacheMiss,
        CenterAbsenceReason::ProductNotPublished,
        CenterAbsenceReason::ChecksumMismatch,
        CenterAbsenceReason::HttpStatus,
        CenterAbsenceReason::Unclassified,
    ]
    .into_iter()
    .any(|reason| reason.code() == code && reason.is_failure())
}

type Date = (i32, u8, u8);

fn date(value: Date) -> PyResult<ProductDate> {
    ProductDate::new(value.0, value.1, value.2).map_err(value_error)
}

fn date_fields(value: ProductDate) -> Date {
    (value.year, value.month, value.day)
}

fn plan_error(error: CommonIssueError) -> PyErr {
    value_error(error)
}

/// Step kind, issue date and time, and the centers of the step.
type Step = (&'static str, Option<(Date, String)>, Vec<&'static str>);

/// Search for the newest issue that enough centers have. Every center whose
/// catalog entry lists issues takes part: the ultra-rapid ones and `wum_nrt`.
#[pyclass(name = "_CommonIssuePlan")]
struct PyCommonIssuePlan(CommonIssuePlan);

#[pymethods]
impl PyCommonIssuePlan {
    /// `at_least=None` asks for every center.
    #[new]
    fn new(
        centers: Vec<String>,
        target: (i32, u8, u8, u8, u8, u8),
        at_least: Option<usize>,
    ) -> PyResult<Self> {
        let centers = centers
            .iter()
            .map(|code| code.parse::<AnalysisCenter>().map_err(value_error))
            .collect::<PyResult<Vec<_>>>()?;
        let (year, month, day, hour, minute, second) = target;
        let target = ProductDateTime::new(date((year, month, day))?, hour, minute, second)
            .map_err(value_error)?;
        let requirement =
            at_least.map_or(CommonIssueRequirement::All, CommonIssueRequirement::AtLeast);
        CommonIssuePlan::new(&centers, target, requirement)
            .map(Self)
            .map_err(plan_error)
    }

    fn step(&self) -> PyResult<Step> {
        let fields = |issue: UltraIssue| Some((date_fields(issue.date), issue.issue));
        match self.0.step() {
            CommonIssueStep::Probe { center, issue } => {
                Ok(("probe", fields(issue), vec![center.code()]))
            }
            CommonIssueStep::Selected { issue, available } => Ok((
                "selected",
                fields(issue),
                available.into_iter().map(AnalysisCenter::code).collect(),
            )),
            CommonIssueStep::Exhausted => Ok(("exhausted", None, Vec::new())),
            _ => Err(value_error("unknown common issue step")),
        }
    }

    /// Record the answer to the current probe.
    fn record(&mut self, outcome: &str) -> PyResult<()> {
        let CommonIssueStep::Probe { center, issue } = self.0.step() else {
            return Err(plan_error(CommonIssueError::UnexpectedOutcome));
        };
        let outcome = match outcome {
            "available" => CenterIssueOutcome::Available,
            "absent" => CenterIssueOutcome::Absent,
            "failed" => CenterIssueOutcome::Failed,
            _ => return Err(value_error("unknown center issue outcome")),
        };
        self.0.record(center, &issue, outcome).map_err(plan_error)
    }
}

fn identities(values: &[String]) -> PyResult<Vec<ProductIdentity>> {
    values.iter().map(|value| identity(value)).collect()
}

fn identities_json(values: &[ProductIdentity]) -> PyResult<Vec<String>> {
    values.iter().map(identity_json).collect()
}

/// Message, missing and unexpected identities of a set that does not match.
type SetMismatch = (String, Vec<String>, Vec<String>);

/// Compare an available inventory with the expected product set.
#[pyfunction]
fn _exact_product_set_mismatch(
    expected: Vec<String>,
    available: Vec<String>,
) -> PyResult<Option<SetMismatch>> {
    let error = match validate_exact_product_set(&identities(&expected)?, &identities(&available)?)
    {
        Ok(()) => return Ok(None),
        Err(error) => error,
    };
    let (missing, unexpected) = match &error {
        ExactProductSetError::Mismatch {
            missing,
            unexpected,
            ..
        } => (identities_json(missing)?, identities_json(unexpected)?),
        _ => (Vec::new(), Vec::new()),
    };
    Ok(Some((error.to_string(), missing, unexpected)))
}

/// Stable path of an identity and source below the cache root.
#[pyfunction]
fn _product_cache_relpath(product: &str, distribution_source: &str) -> PyResult<String> {
    identity(product)?
        .cache_product_relpath(source(distribution_source)?)
        .map_err(value_error)
}

/// Other identities whose entry may hold the product, in the order to read.
#[pyfunction]
fn _product_cache_alternatives(product: &str) -> PyResult<Vec<String>> {
    identities_json(
        &identity(product)?
            .cache_lookup_alternatives()
            .map_err(value_error)?,
    )
}

/// Whether an entry with this provenance may serve the request.
#[pyfunction]
fn _product_served_by_cached(
    requested: &str,
    distribution_source: &str,
    entry_source: &str,
    entry_resolved: &str,
) -> PyResult<bool> {
    Ok(identity(requested)?.is_served_by_cached(
        source(distribution_source)?,
        source(entry_source)?,
        &identity(entry_resolved)?,
    ))
}

/// Whether a request that failed with this HTTP status is sent again.
#[pyfunction]
fn _is_retryable_product_status(status: u16) -> bool {
    is_retryable_product_status(status)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCommonIssuePlan>()?;
    m.add_function(wrap_pyfunction!(_product_request_target, m)?)?;
    m.add_function(wrap_pyfunction!(_resolve_product_redirect, m)?)?;
    m.add_function(wrap_pyfunction!(_catalog_source_continues, m)?)?;
    m.add_function(wrap_pyfunction!(_catalog_failed_attempt, m)?)?;
    m.add_function(wrap_pyfunction!(_center_absence_is_failure, m)?)?;
    m.add_function(wrap_pyfunction!(_exact_product_set_mismatch, m)?)?;
    m.add_function(wrap_pyfunction!(_product_cache_relpath, m)?)?;
    m.add_function(wrap_pyfunction!(_product_cache_alternatives, m)?)?;
    m.add_function(wrap_pyfunction!(_product_served_by_cached, m)?)?;
    m.add_function(wrap_pyfunction!(_is_retryable_product_status, m)?)?;
    m.add("_PRODUCT_CACHE_LAYOUT_ROOT", PRODUCT_CACHE_LAYOUT_ROOT)?;
    m.add(
        "_PRODUCT_REQUEST_ATTEMPTS",
        DEFAULT_PRODUCT_REQUEST_ATTEMPTS,
    )?;
    m.add(
        "_MAX_PRODUCT_REQUEST_ATTEMPTS",
        MAX_PRODUCT_REQUEST_ATTEMPTS,
    )?;
    m.add(
        "_PRODUCT_RETRY_WAIT_S",
        DEFAULT_PRODUCT_RETRY_WAIT.as_secs_f64(),
    )?;
    m.add(
        "_PRODUCT_STALL_TIMEOUT_S",
        DEFAULT_PRODUCT_STALL_TIMEOUT.as_secs_f64(),
    )?;
    Ok(())
}
