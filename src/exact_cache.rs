//! Thin PyO3 bridge to the shared exact-product cache implementation.

use pyo3::exceptions::{PyOSError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyModule};
use serde::Deserialize;
use sidereon_core::acquisition::DEFAULT_EXACT_CACHE_LOCK_TIMEOUT;
use sidereon_core::data::{
    DistributionSource, ProductCampaign, ProductDate, ProductFormat, ProductIdentity,
    ProductPublisher, ProductType, SolutionClass,
};
use sidereon_core::exact_cache::{
    build_commit_record, identity_sha256 as core_identity_sha256, prune_exact_cache,
    verify_commit_record, ExactCacheError, ExactCacheFlight, ExactCacheFlightRequest,
    ExactCacheFlightStep, ExactCacheGuard, ExactCacheOpen, ExactCacheOwner, ExactCachePruneAction,
    ExactCachePruneError, ExactCachePruneOptions, ExactCachePruneReason,
    ExactCacheSingleFlightOptions, ExactProductCache, EXACT_CACHE_CONTROL_DIRECTORY,
};
use std::path::PathBuf;
use std::time::{Duration, SystemTime};

use crate::gil::detached_if;

#[derive(Deserialize)]
struct IdentityInput {
    family: String,
    analysis_center: String,
    publisher: String,
    solution_class: String,
    campaign: String,
    filename_version: u8,
    date: String,
    issue: String,
    span: String,
    sample: String,
    official_filename: String,
    format: String,
    format_version: Option<String>,
    prediction_horizon_days: Option<u8>,
}

fn value_error(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

pyo3::create_exception!(
    _sidereon,
    _ExactCacheOwnershipLost,
    PyOSError,
    "Another process took over a single-flight cache miss."
);

fn cache_error(error: ExactCacheError) -> PyErr {
    match error {
        ExactCacheError::LockTimeout | ExactCacheError::SingleFlightTimeout => {
            PyTimeoutError::new_err(error.to_string())
        }
        ExactCacheError::SingleFlightOwnershipLost => {
            _ExactCacheOwnershipLost::new_err(error.to_string())
        }
        ExactCacheError::InvalidSingleFlightOptions => value_error(error),
        _ => PyOSError::new_err(error.to_string()),
    }
}

fn positive_duration(name: &str, seconds: f64) -> PyResult<Duration> {
    let duration = Duration::try_from_secs_f64(seconds)
        .map_err(|_| value_error(format!("{name} must be finite and positive")))?;
    if duration.is_zero() {
        return Err(value_error(format!("{name} must be finite and positive")));
    }
    Ok(duration)
}

pub(crate) fn source(value: &str) -> PyResult<DistributionSource> {
    match value {
        "direct" => Ok(DistributionSource::Direct),
        "nasa_cddis" => Ok(DistributionSource::NasaCddis),
        "local_file" => Ok(DistributionSource::LocalFile),
        "in_memory" => Ok(DistributionSource::InMemory),
        _ => Err(value_error("unknown distribution source")),
    }
}

pub(crate) fn identity(json: &str) -> PyResult<ProductIdentity> {
    let value: IdentityInput = serde_json::from_str(json).map_err(value_error)?;
    let mut date_parts = value.date.split('-');
    let year = date_parts
        .next()
        .ok_or_else(|| value_error("invalid identity date"))?
        .parse::<i32>()
        .map_err(value_error)?;
    let month = date_parts
        .next()
        .ok_or_else(|| value_error("invalid identity date"))?
        .parse::<u8>()
        .map_err(value_error)?;
    let day = date_parts
        .next()
        .ok_or_else(|| value_error("invalid identity date"))?
        .parse::<u8>()
        .map_err(value_error)?;
    if date_parts.next().is_some() {
        return Err(value_error("invalid identity date"));
    }
    let identity = ProductIdentity {
        family: ProductType::from_code(&value.family)
            .ok_or_else(|| value_error("unknown product family"))?,
        analysis_center: value.analysis_center.parse().map_err(value_error)?,
        publisher: match value.publisher.as_str() {
            "IGS" => ProductPublisher::Igs,
            "COD" => ProductPublisher::Code,
            "ESA" => ProductPublisher::Esa,
            "GFZ" => ProductPublisher::Gfz,
            "WUM" => ProductPublisher::Whu,
            _ => return Err(value_error("unknown product publisher")),
        },
        solution: match value.solution_class.as_str() {
            "final" => SolutionClass::Final,
            "rapid" => SolutionClass::Rapid,
            "ultra_rapid" => SolutionClass::UltraRapid,
            "predicted" => SolutionClass::Predicted,
            "broadcast" => SolutionClass::Broadcast,
            "near_real_time" => SolutionClass::NearRealTime,
            _ => return Err(value_error("unknown solution class")),
        },
        campaign: match value.campaign.as_str() {
            "OPS" => ProductCampaign::Operational,
            "MGN" => ProductCampaign::MultiGnss,
            "MGX" => ProductCampaign::MultiGnssExperiment,
            "BRD" => ProductCampaign::Broadcast,
            _ => return Err(value_error("unknown product campaign")),
        },
        version: value.filename_version,
        date: ProductDate::new(year, month, day).map_err(value_error)?,
        issue: if value.issue.is_empty() {
            None
        } else {
            Some(value.issue)
        },
        span: value.span,
        sample: value.sample,
        official_filename: value.official_filename,
        format: match value.format.as_str() {
            "SP3" => ProductFormat::Sp3,
            "IONEX" => ProductFormat::Ionex,
            "RINEX_CLK" => ProductFormat::RinexClock,
            "RINEX_NAV" => ProductFormat::RinexNavigation,
            _ => return Err(value_error("unknown product format")),
        },
        format_version: value.format_version,
        prediction_horizon_days: value.prediction_horizon_days,
    };
    identity.validate().map_err(value_error)?;
    Ok(identity)
}

/// Lock-owning native cache transaction used by the Python acquisition layer.
#[pyclass(name = "_ExactProductCache")]
struct PyExactProductCache {
    cache: ExactProductCache,
    guard: Option<ExactCacheGuard>,
}

/// Native single-flight ownership retained until publish or close.
#[pyclass(name = "_ExactCacheOwner")]
struct PyExactCacheOwner {
    owner: Option<ExactCacheOwner>,
}

type CacheRead<'py> = (
    String,
    String,
    String,
    String,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
);

fn entry_to_python<'py>(
    py: Python<'py>,
    entry: sidereon_core::exact_cache::CommittedExactCacheEntry,
) -> CacheRead<'py> {
    (
        entry.product_path.to_string_lossy().into_owned(),
        entry.archive_path.to_string_lossy().into_owned(),
        entry.provenance_path.to_string_lossy().into_owned(),
        entry.entry_id,
        PyBytes::new(py, &entry.product),
        PyBytes::new(py, &entry.archive),
        PyBytes::new(py, &entry.provenance),
    )
}

#[pyfunction]
fn data_exact_cache_read<'py>(
    py: Python<'py>,
    stable_path: String,
    identity_json: &str,
    distribution_source: &str,
) -> PyResult<Option<CacheRead<'py>>> {
    ExactProductCache::new(
        stable_path,
        identity(identity_json)?,
        source(distribution_source)?,
    )
    .map_err(cache_error)?
    .read()
    .map(|entry| entry.map(|entry| entry_to_python(py, entry)))
    .map_err(cache_error)
}

fn single_flight_options(
    (poll_interval_s, heartbeat_interval_s, liveness_timeout_s, wait_timeout_s): (
        f64,
        f64,
        f64,
        f64,
    ),
) -> PyResult<ExactCacheSingleFlightOptions> {
    let mut options = ExactCacheSingleFlightOptions::default();
    options.poll_interval = positive_duration("poll_interval_s", poll_interval_s)?;
    options.heartbeat_interval = positive_duration("heartbeat_interval_s", heartbeat_interval_s)?;
    options.liveness_timeout = positive_duration("liveness_timeout_s", liveness_timeout_s)?;
    options.wait_timeout = age("wait_timeout_s", wait_timeout_s)?;
    Ok(options)
}

#[pyfunction]
fn data_exact_cache_open_single_flight<'py>(
    py: Python<'py>,
    stable_path: String,
    identity_json: &str,
    distribution_source: &str,
    timing_s: (f64, f64, f64, f64),
) -> PyResult<(Option<CacheRead<'py>>, Option<Py<PyExactCacheOwner>>)> {
    let options = single_flight_options(timing_s)?;
    let cache = ExactProductCache::new(
        stable_path,
        identity(identity_json)?,
        source(distribution_source)?,
    )
    .map_err(cache_error)?;
    match crate::gil::release(py, || cache.open_single_flight(options)).map_err(cache_error)? {
        ExactCacheOpen::Hit(entry) => Ok((Some(entry_to_python(py, entry)), None)),
        ExactCacheOpen::Owner(owner) => Ok((
            None,
            Some(Py::new(py, PyExactCacheOwner { owner: Some(owner) })?),
        )),
    }
}

/// The entry of a hit, the owner of a miss, or the seconds to wait.
type FlightStep<'py> = (
    Option<CacheRead<'py>>,
    Option<Py<PyExactCacheOwner>>,
    Option<f64>,
);

/// Single-flight open that the caller drives by polling.
#[pyclass(module = "sidereon._sidereon", name = "_ExactCacheFlight")]
struct PyExactCacheFlight(ExactCacheFlight);

#[pymethods]
impl PyExactCacheFlight {
    #[new]
    fn new(
        stable_path: String,
        identity_json: &str,
        distribution_source: &str,
        timing_s: (f64, f64, f64, f64),
        replace_entry: Option<String>,
        replace_unreadable: bool,
    ) -> PyResult<Self> {
        let mut request = ExactCacheFlightRequest::default();
        request.replace_entry = replace_entry;
        request.replace_unreadable = replace_unreadable;
        ExactProductCache::new(
            stable_path,
            identity(identity_json)?,
            source(distribution_source)?,
        )
        .map_err(cache_error)?
        .begin_single_flight(single_flight_options(timing_s)?, request)
        .map(Self)
        .map_err(|error| match error {
            ExactCacheError::InvalidEntryId => value_error(error),
            error => cache_error(error),
        })
    }

    fn poll<'py>(&mut self, py: Python<'py>) -> PyResult<FlightStep<'py>> {
        match crate::gil::release(py, || self.0.poll()).map_err(cache_error)? {
            ExactCacheFlightStep::Hit(entry) => Ok((Some(entry_to_python(py, entry)), None, None)),
            ExactCacheFlightStep::Owner(owner) => Ok((
                None,
                Some(Py::new(py, PyExactCacheOwner { owner: Some(owner) })?),
                None,
            )),
            ExactCacheFlightStep::Wait(delay) => Ok((None, None, Some(delay.as_secs_f64()))),
            _ => Err(PyOSError::new_err("unknown exact-cache single-flight step")),
        }
    }
}

const fn prune_reason(reason: ExactCachePruneReason) -> &'static str {
    match reason {
        ExactCachePruneReason::Age => "age",
        ExactCachePruneReason::TotalSize => "total_size",
        ExactCachePruneReason::Abandoned => "abandoned",
        _ => "unknown",
    }
}

const fn prune_action(action: ExactCachePruneAction) -> &'static str {
    match action {
        ExactCachePruneAction::Retired => "retired",
        ExactCachePruneAction::Removed => "removed",
        ExactCachePruneAction::SkippedLocked => "skipped_locked",
        ExactCachePruneAction::SkippedInFlight => "skipped_in_flight",
        ExactCachePruneAction::SkippedChanged => "skipped_changed",
        ExactCachePruneAction::Failed => "failed",
        _ => "unknown",
    }
}

type PruneItem = (
    String,
    String,
    u64,
    Option<SystemTime>,
    &'static str,
    &'static str,
    Option<String>,
);

/// Entries seen and the bytes before, after, retired, removed, over the limit and
/// uncommitted; the items; the untouched paths.
type PruneReport = ([u64; 7], Vec<PruneItem>, Vec<(String, String)>);

fn age(name: &str, seconds: f64) -> PyResult<Duration> {
    Duration::try_from_secs_f64(seconds)
        .map_err(|_| value_error(format!("{name} must be finite and non-negative")))
}

#[pyfunction]
fn data_exact_cache_prune(
    py: Python<'_>,
    cache_root: PathBuf,
    max_age_s: Option<f64>,
    max_total_bytes: Option<u64>,
    path_grace_s: f64,
    dry_run: bool,
) -> PyResult<PruneReport> {
    let mut options = ExactCachePruneOptions::default();
    options.max_age = max_age_s
        .map(|seconds| age("max_age_s", seconds))
        .transpose()?;
    options.max_total_bytes = max_total_bytes;
    options.path_grace = age("path_grace_s", path_grace_s)?;
    options.dry_run = dry_run;
    let report =
        crate::gil::release(py, || prune_exact_cache(&cache_root, &options)).map_err(|error| {
            match error {
                ExactCachePruneError::NoLimit => value_error(error),
                error => PyOSError::new_err(error.to_string()),
            }
        })?;
    Ok((
        [
            report.entries_seen,
            report.bytes_before,
            report.bytes_after,
            report.bytes_retired,
            report.bytes_removed,
            report.bytes_over_limit,
            report.bytes_uncommitted,
        ],
        report
            .items
            .into_iter()
            .map(|item| {
                (
                    item.relative_path,
                    item.source,
                    item.bytes,
                    item.committed_at,
                    prune_reason(item.reason),
                    prune_action(item.action),
                    item.detail,
                )
            })
            .collect(),
        report
            .untouched
            .into_iter()
            .map(|path| (path.relative_path, path.detail))
            .collect(),
    ))
}

#[pyfunction]
fn _exact_cache_identity_sha256(identity_json: &str) -> PyResult<String> {
    core_identity_sha256(&identity(identity_json)?).map_err(cache_error)
}

/// Bytes whose digest takes about a millisecond.
const LONG_DIGEST_BYTES: usize = 300_000;

#[pyfunction]
fn _exact_cache_build_commit_record<'py>(
    py: Python<'py>,
    identity_json: &str,
    distribution_source: &str,
    entry_id: &str,
    product: &[u8],
    archive: &[u8],
    provenance: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let identity = identity(identity_json)?;
    let source = source(distribution_source)?;
    let long = product.len() + archive.len() + provenance.len() > LONG_DIGEST_BYTES;
    detached_if(long, || {
        build_commit_record(&identity, source, entry_id, product, archive, provenance)
    })
    .map(|record| PyBytes::new(py, &record))
    .map_err(value_error)
}

/// Entry, identity digest and source, and digest and length of product, archive and
/// provenance.
type Commit = (String, String, String, [(String, u64); 3]);

#[pyfunction]
fn _exact_cache_verify_commit_record(
    identity_json: &str,
    distribution_source: &str,
    marker: &[u8],
    product: &[u8],
    archive: &[u8],
    provenance: &[u8],
) -> PyResult<Commit> {
    let identity = identity(identity_json)?;
    let source = source(distribution_source)?;
    let long = product.len() + archive.len() + provenance.len() > LONG_DIGEST_BYTES;
    let commit = detached_if(long, || {
        verify_commit_record(&identity, source, marker, product, archive, provenance)
    })
    .map_err(cache_error)?;
    let digests = commit.digests;
    Ok((
        commit.entry_id,
        digests.identity_sha256,
        digests.distribution_source,
        [
            (digests.product_sha256, digests.product_byte_length),
            (digests.archive_sha256, digests.archive_byte_length),
            (digests.provenance_sha256, digests.provenance_byte_length),
        ],
    ))
}

#[pyfunction]
fn data_validate_product_identity(identity_json: &str) -> PyResult<()> {
    identity(identity_json).map(|_| ())
}

#[pymethods]
impl PyExactProductCache {
    #[new]
    fn new(
        py: Python<'_>,
        stable_path: String,
        identity_json: &str,
        distribution_source: &str,
        timeout_s: f64,
    ) -> PyResult<Self> {
        let timeout = Duration::try_from_secs_f64(timeout_s)
            .map_err(|_| value_error("cache lock timeout must be finite and non-negative"))?;
        let cache = ExactProductCache::new(
            stable_path,
            identity(identity_json)?,
            source(distribution_source)?,
        )
        .map_err(cache_error)?;
        let guard = crate::gil::release(py, || cache.lock(timeout)).map_err(cache_error)?;
        Ok(Self {
            cache,
            guard: Some(guard),
        })
    }

    fn read<'py>(&self, py: Python<'py>) -> PyResult<Option<CacheRead<'py>>> {
        self.require_open()?;
        self.cache
            .read()
            .map(|entry| entry.map(|entry| entry_to_python(py, entry)))
            .map_err(cache_error)
    }

    fn publish<'py>(
        &self,
        py: Python<'py>,
        product: &[u8],
        archive: &[u8],
        provenance: &[u8],
    ) -> PyResult<CacheRead<'py>> {
        let guard = self.require_open()?;
        let entry = self
            .cache
            .publish(guard, product, archive, provenance)
            .map_err(cache_error)?;
        Ok(entry_to_python(py, entry))
    }

    fn cleanup_abandoned(&self) -> PyResult<()> {
        let guard = self.require_open()?;
        self.cache.cleanup_abandoned(guard).map_err(cache_error)
    }

    fn close(&mut self) {
        self.guard.take();
    }
}

#[pymethods]
impl PyExactCacheOwner {
    fn heartbeat(&self, py: Python<'_>) -> PyResult<()> {
        let owner = self.require_open()?;
        crate::gil::release(py, || owner.heartbeat()).map_err(cache_error)
    }

    fn publish<'py>(
        &mut self,
        py: Python<'py>,
        product: &[u8],
        archive: &[u8],
        provenance: &[u8],
    ) -> PyResult<CacheRead<'py>> {
        let owner = self
            .owner
            .take()
            .ok_or_else(|| PyOSError::new_err("exact-cache single-flight owner is closed"))?;
        let entry = crate::gil::release(py, || owner.publish(product, archive, provenance))
            .map_err(cache_error)?;
        Ok(entry_to_python(py, entry))
    }

    fn close(&mut self) {
        self.owner.take();
    }
}

impl PyExactProductCache {
    fn require_open(&self) -> PyResult<&ExactCacheGuard> {
        self.guard
            .as_ref()
            .ok_or_else(|| PyOSError::new_err("exact-product cache lock is closed"))
    }
}

impl PyExactCacheOwner {
    fn require_open(&self) -> PyResult<&ExactCacheOwner> {
        self.owner
            .as_ref()
            .ok_or_else(|| PyOSError::new_err("exact-cache single-flight owner is closed"))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "_ExactCacheOwnershipLost",
        m.py().get_type::<_ExactCacheOwnershipLost>(),
    )?;
    m.add_class::<PyExactProductCache>()?;
    m.add_class::<PyExactCacheOwner>()?;
    m.add_class::<PyExactCacheFlight>()?;
    m.add_function(wrap_pyfunction!(data_exact_cache_prune, m)?)?;
    m.add_function(wrap_pyfunction!(data_exact_cache_read, m)?)?;
    m.add_function(wrap_pyfunction!(data_exact_cache_open_single_flight, m)?)?;
    m.add_function(wrap_pyfunction!(data_validate_product_identity, m)?)?;
    m.add_function(wrap_pyfunction!(_exact_cache_identity_sha256, m)?)?;
    m.add_function(wrap_pyfunction!(_exact_cache_build_commit_record, m)?)?;
    m.add_function(wrap_pyfunction!(_exact_cache_verify_commit_record, m)?)?;
    m.add(
        "_EXACT_CACHE_CONTROL_DIRECTORY",
        EXACT_CACHE_CONTROL_DIRECTORY,
    )?;
    m.add(
        "_EXACT_CACHE_LOCK_TIMEOUT_S",
        DEFAULT_EXACT_CACHE_LOCK_TIMEOUT.as_secs_f64(),
    )?;
    m.add(
        "_EXACT_CACHE_PATH_GRACE_S",
        ExactCachePruneOptions::default().path_grace.as_secs_f64(),
    )?;
    let timing = ExactCacheSingleFlightOptions::default();
    m.add(
        "_EXACT_CACHE_SINGLE_FLIGHT_TIMING_S",
        (
            timing.poll_interval.as_secs_f64(),
            timing.heartbeat_interval.as_secs_f64(),
            timing.liveness_timeout.as_secs_f64(),
            timing.wait_timeout.as_secs_f64(),
        ),
    )?;
    Ok(())
}
