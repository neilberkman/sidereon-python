//! Private bridge to the engine's decisions for fetching GNSS products.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use sidereon_core::acquisition::{
    candidate_walk_step, catalog_source_action, is_retryable_product_status,
    product_request_target, resolve_product_redirect, summarize_catalog_sources,
    AcquisitionFailure, AcquisitionFailureKind, CandidateAttempt, CandidateWalkStep,
    CenterAbsenceReason, CenterIssueOutcome, CommonIssueError, CommonIssuePlan,
    CommonIssueRequirement, CommonIssueStep, ProductRequestRefusal, ProductRequestTarget,
    ProductSourceAction, ProductSourceOutcome, ProductSourceSummary, TransportFailureKind,
    DEFAULT_PRODUCT_REQUEST_ATTEMPTS, DEFAULT_PRODUCT_RETRY_WAIT, DEFAULT_PRODUCT_STALL_TIMEOUT,
    DEFAULT_PRODUCT_TOTAL_TIMEOUT, MAX_PRODUCT_REDIRECTS, MAX_PRODUCT_REQUEST_ATTEMPTS,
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
    ProductSourceOutcome::from_code(code)
        .ok_or_else(|| value_error("unknown product source outcome"))
}

fn failure_kind(code: &str) -> PyResult<AcquisitionFailureKind> {
    AcquisitionFailureKind::from_code(code).ok_or_else(|| value_error("unknown failure name"))
}

/// How a failure counts for the next source and the next candidate.
#[pyfunction]
fn _failure_outcome(
    code: &str,
    distribution_source: &str,
    status: Option<u16>,
    detail: Option<&str>,
    url: Option<&str>,
) -> PyResult<&'static str> {
    let failure = AcquisitionFailure::new(failure_kind(code)?, source(distribution_source)?)
        .with_status(status)
        .with_transport(detail.and_then(TransportFailureKind::from_code))
        .with_url(url);
    Ok(failure.outcome().code())
}

/// Name and detail of the failure that an HTTP status is, `None` for 200 to 299.
#[pyfunction]
fn _failure_from_status(
    status: i64,
    credentials_stated: bool,
) -> Option<(&'static str, Option<String>)> {
    let kind = match u16::try_from(status) {
        Ok(status) => AcquisitionFailureKind::from_status(status, credentials_stated)?,
        Err(_) => AcquisitionFailureKind::Transport,
    };
    let detail = (kind == AcquisitionFailureKind::Transport)
        .then(|| TransportFailureKind::InvalidStatus(status).code());
    Some((kind.code(), detail))
}

/// Whether the cause of a failure is on the caller's own host.
#[pyfunction]
fn _failure_is_own_host(code: &str) -> PyResult<bool> {
    Ok(failure_kind(code)?.is_own_host())
}

/// Whether a text is the detail of a transport failure.
#[pyfunction]
fn _is_transport_failure_detail(detail: &str) -> bool {
    TransportFailureKind::from_code(detail).is_some()
}

/// What a walk over candidates does next: `("ask", candidate, source)`,
/// `("stopped", attempt, None)` or `("exhausted", failure or None, None)`. An
/// attempt is candidate, source and outcome, `None` for a delivered product.
#[pyfunction]
fn _candidate_walk_step(
    candidates: usize,
    sources: usize,
    attempts: Vec<(usize, usize, Option<String>)>,
) -> PyResult<(&'static str, Option<usize>, Option<usize>)> {
    let attempts = attempts
        .iter()
        .map(|(candidate, source, outcome)| {
            Ok(match outcome {
                Some(code) => CandidateAttempt::failed(*candidate, *source, source_outcome(code)?),
                None => CandidateAttempt::delivered(*candidate, *source),
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    match candidate_walk_step(candidates, sources, &attempts).map_err(value_error)? {
        CandidateWalkStep::Ask { candidate, source } => Ok(("ask", Some(candidate), Some(source))),
        CandidateWalkStep::Stopped { attempt } => Ok(("stopped", Some(attempt), None)),
        CandidateWalkStep::Exhausted { failure } => Ok(("exhausted", failure, None)),
        _ => Err(value_error("unknown step of a walk")),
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
    CenterAbsenceReason::from_code(code).is_some_and(CenterAbsenceReason::is_failure)
}

/// Name of the absence that a failure is, `None` for one of the caller's own host.
#[pyfunction]
fn _center_absence_from_failure(code: &str) -> PyResult<Option<&'static str>> {
    Ok(CenterAbsenceReason::from_failure(failure_kind(code)?).map(CenterAbsenceReason::code))
}

/// Name of the failure that an absence is, `None` if no candidate was tried.
#[pyfunction]
fn _center_absence_failure(code: &str) -> PyResult<Option<&'static str>> {
    let reason = CenterAbsenceReason::from_code(code)
        .ok_or_else(|| value_error("unknown reason of an absent center"))?;
    Ok(reason.failure().map(AcquisitionFailureKind::code))
}

/// Every name of a failure, of an outcome and of an absence.
#[pyfunction]
fn _acquisition_codes() -> [Vec<&'static str>; 3] {
    let failures = AcquisitionFailureKind::ALL.iter().map(|kind| kind.code());
    let outcomes = ProductSourceOutcome::ALL.iter().map(|kind| kind.code());
    let absences = CenterAbsenceReason::ALL.iter().map(|kind| kind.code());
    [failures.collect(), outcomes.collect(), absences.collect()]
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
    m.add_function(wrap_pyfunction!(_failure_outcome, m)?)?;
    m.add_function(wrap_pyfunction!(_failure_from_status, m)?)?;
    m.add_function(wrap_pyfunction!(_failure_is_own_host, m)?)?;
    m.add_function(wrap_pyfunction!(_is_transport_failure_detail, m)?)?;
    m.add_function(wrap_pyfunction!(_candidate_walk_step, m)?)?;
    m.add_function(wrap_pyfunction!(_catalog_failed_attempt, m)?)?;
    m.add_function(wrap_pyfunction!(_center_absence_is_failure, m)?)?;
    m.add_function(wrap_pyfunction!(_center_absence_from_failure, m)?)?;
    m.add_function(wrap_pyfunction!(_center_absence_failure, m)?)?;
    m.add_function(wrap_pyfunction!(_acquisition_codes, m)?)?;
    m.add("_MAX_PRODUCT_REDIRECTS", MAX_PRODUCT_REDIRECTS)?;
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
    m.add(
        "_PRODUCT_TOTAL_TIMEOUT_S",
        DEFAULT_PRODUCT_TOTAL_TIMEOUT.as_secs_f64(),
    )?;
    Ok(())
}
