"""Process and crash-boundary tests for the exact-product cache."""

import datetime as dt
import gzip
import hashlib
import inspect
import json
import multiprocessing
import os
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import sidereon._exact_cache as exact_cache
import sidereon.data as data
import sidereon.distribution as distribution
import sidereon.exact_cache as public_exact_cache
from test_distribution import _client, _gzip_response, _sp3_bytes, _sp3_request


def test_public_exact_cache_surface_round_trips_authenticated_bytes(tmp_path):
    golden_identity = distribution.identity(data.mgex_sp3("cod", dt.date(2026, 7, 12)))
    assert golden_identity.key == "cod-final-a91258c21fa4860c34ce"

    request = _sp3_request(distribution.Distribution.in_memory(_sp3_bytes()))
    stable = tmp_path / request.identity.key / request.identity.official_filename
    with public_exact_cache.entry_lock(
        stable,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
    ) as cache:
        assert cache.committed_files() is None
        published = cache.publish(b"validated product", b"archive", b"provenance")
        assert published.product_bytes == b"validated product"
        assert published.archive_bytes == b"archive"
        assert published.provenance_bytes == b"provenance"

    read = public_exact_cache.read(
        stable,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
    )
    assert read is not None
    assert read.entry_id == published.entry_id
    assert read.product_bytes == b"validated product"
    assert read.archive_bytes == b"archive"
    assert read.provenance_bytes == b"provenance"


def test_single_flight_hit_returns_committed_entry_without_fetch(tmp_path):
    request = _sp3_request(distribution.Distribution.in_memory(_sp3_bytes()))
    stable = tmp_path / request.identity.key / request.identity.official_filename
    with public_exact_cache.entry_lock(
        stable,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
    ) as cache:
        committed = cache.publish(b"product", b"archive", b"provenance")

    fetch_calls = 0

    def fetch_if_owner(opened):
        nonlocal fetch_calls
        if isinstance(opened, public_exact_cache.ExactCacheOwner):
            fetch_calls += 1

    with public_exact_cache.open_single_flight(
        stable,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
    ) as opened:
        fetch_if_owner(opened)
        assert isinstance(opened, public_exact_cache.CacheFiles)
        assert opened.entry_id == committed.entry_id
        assert opened.product_bytes == b"product"
    assert fetch_calls == 0


def test_single_flight_owner_publishes_then_next_open_is_a_hit(tmp_path):
    request = _sp3_request(distribution.Distribution.in_memory(_sp3_bytes()))
    stable = tmp_path / request.identity.key / request.identity.official_filename
    with public_exact_cache.open_single_flight(
        stable,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
    ) as opened:
        assert isinstance(opened, public_exact_cache.ExactCacheOwner)
        opened.heartbeat()
        published = opened.publish(b"product", b"archive", b"provenance")

    with public_exact_cache.open_single_flight(
        stable,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
    ) as reopened:
        assert isinstance(reopened, public_exact_cache.CacheFiles)
        assert reopened.entry_id == published.entry_id
        assert reopened.product_bytes == b"product"


def test_lost_single_flight_ownership_is_typed(tmp_path):
    request = _sp3_request(distribution.Distribution.in_memory(_sp3_bytes()))
    stable = tmp_path / request.identity.key / request.identity.official_filename
    with public_exact_cache.open_single_flight(
        stable,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
    ) as owner:
        assert isinstance(owner, public_exact_cache.ExactCacheOwner)
        shutil.rmtree(tmp_path / request.identity.key)
        with pytest.raises(public_exact_cache.CacheOwnershipLost) as beat:
            owner.heartbeat()
        with pytest.raises(public_exact_cache.CacheOwnershipLost) as published:
            owner.publish(b"product", b"archive", b"provenance")
    for lost in (beat.value, published.value):
        assert isinstance(lost, OSError)
        assert distribution.describe_failure(lost).type == "cache_write_failure"


def test_single_flight_live_owner_wait_timeout_is_typed(tmp_path):
    request = _sp3_request(distribution.Distribution.in_memory(_sp3_bytes()))
    stable = tmp_path / request.identity.key / request.identity.official_filename
    owner_options = public_exact_cache.SingleFlightOptions(
        poll_interval_s=0.005,
        heartbeat_interval_s=0.02,
        liveness_timeout_s=0.2,
        wait_timeout_s=1.0,
    )
    waiter_options = public_exact_cache.SingleFlightOptions(
        poll_interval_s=0.005,
        heartbeat_interval_s=0.02,
        liveness_timeout_s=0.2,
        wait_timeout_s=0.03,
    )
    with public_exact_cache.open_single_flight(
        stable,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
        owner_options,
    ) as owner:
        assert isinstance(owner, public_exact_cache.ExactCacheOwner)
        with pytest.raises(public_exact_cache.CacheSingleFlightTimeout):
            with public_exact_cache.open_single_flight(
                stable,
                request.identity,
                distribution.DistributionSource.IN_MEMORY,
                waiter_options,
            ):
                pytest.fail("a waiter must not become owner while the first is live")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"poll_interval_s": 0.0},
        {"heartbeat_interval_s": -1.0},
        {"liveness_timeout_s": float("nan")},
        {"wait_timeout_s": float("inf")},
        {"heartbeat_interval_s": 1.0, "liveness_timeout_s": 1.0},
    ],
)
def test_single_flight_options_reject_invalid_durations(kwargs):
    with pytest.raises(ValueError):
        public_exact_cache.SingleFlightOptions(**kwargs)


def _process_acquire(source_kind, source_path, cache_dir, ready, start, results):
    if source_kind == "local_file":
        source = distribution.Distribution.local_file(source_path)
    else:
        source = distribution.Distribution.in_memory(_sp3_bytes())
    request = _sp3_request(source)
    ready.put(True)
    start.wait()
    try:
        acquired = distribution.acquire(request, cache_dir=cache_dir)
        results.put(
            (
                "ok",
                acquired.provenance.cache_hit,
                acquired.provenance.distribution_source.value,
                acquired.provenance.sha256,
                acquired.path,
            )
        )
    except BaseException as error:  # pragma: no cover - returned to parent
        results.put(("error", repr(error)))


def _process_crash_commit(path, content, archive, provenance, step):
    os.environ["SIDEREON_TEST_EXACT_CACHE_FAILPOINT"] = step
    distribution._commit_cache(Path(path), content, archive, provenance)


def _process_hold_lock(path, ready, release):
    stable = Path(path)
    request = _sp3_request(distribution.Distribution.in_memory(_sp3_bytes()))
    with exact_cache.entry_lock(
        stable,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
        5.0,
    ):
        orphan = stable.parent / exact_cache.CONTROL_DIRECTORY / "entries" / ("f" * 32)
        orphan.mkdir(parents=True)
        ready.put(str(orphan))
        release.wait()


def _spawn_context():
    return multiprocessing.get_context("spawn")


def _start_racing_acquisitions(tmp_path, source_kinds):
    context = _spawn_context()
    ready = context.Queue()
    start = context.Event()
    results = context.Queue()
    source_path = tmp_path / "source.SP3.gz"
    source_path.write_bytes(gzip.compress(_sp3_bytes(), mtime=0))
    processes = [
        context.Process(
            target=_process_acquire,
            args=(
                kind,
                str(source_path),
                str(tmp_path / "cache"),
                ready,
                start,
                results,
            ),
        )
        for kind in source_kinds
    ]
    for process in processes:
        process.start()
    for _ in processes:
        assert ready.get(timeout=10) is True
    start.set()
    outcomes = [results.get(timeout=20) for _ in processes]
    for process in processes:
        process.join(20)
        assert process.exitcode == 0
    assert all(outcome[0] == "ok" for outcome in outcomes), outcomes
    return outcomes


def _alternate_candidate(first):
    content = _sp3_bytes().replace(b"EOF", b"/* alternate acquisition\nEOF")
    archive = gzip.compress(content, mtime=0)
    resolved = distribution._validate_product(
        first.provenance.requested_identity, content
    )
    provenance = replace(
        first.provenance,
        resolved_identity=resolved,
        retrieved_at="2030-01-01T00:00:00+00:00",
        byte_length=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        etag="alternate",
        cache_hit=False,
        archive_byte_length=len(archive),
        archive_sha256=hashlib.sha256(archive).hexdigest(),
    )
    return content, archive, provenance


def test_two_os_processes_racing_same_source_acquire_once(tmp_path):
    outcomes = _start_racing_acquisitions(tmp_path, ["local_file", "local_file"])
    assert sorted(outcome[1] for outcome in outcomes) == [False, True]
    assert len({outcome[3] for outcome in outcomes}) == 1
    assert len({outcome[4] for outcome in outcomes}) == 1


def test_two_os_processes_using_allowed_distributors_keep_source_identity(tmp_path):
    outcomes = _start_racing_acquisitions(tmp_path, ["local_file", "in_memory"])
    assert not any(outcome[1] for outcome in outcomes)
    assert {outcome[2] for outcome in outcomes} == {"local_file", "in_memory"}
    assert len({outcome[3] for outcome in outcomes}) == 1
    assert len({outcome[4] for outcome in outcomes}) == 2


@pytest.mark.parametrize(
    "step",
    [
        "after_payload",
        "after_archive",
        "after_metadata",
        "after_entry_sync",
        "after_marker_write",
        "after_marker_rename",
        "after_commit_sync",
    ],
)
def test_process_death_at_every_commit_boundary_keeps_old_or_new_entry(tmp_path, step):
    cache_dir = tmp_path / step
    request = _sp3_request(distribution.Distribution.in_memory(_sp3_bytes()))
    first = distribution.acquire(request, cache_dir=cache_dir)
    stable = distribution._cache_path(
        cache_dir, request.identity, distribution.DistributionSource.IN_MEMORY
    )
    old_digest = first.provenance.sha256
    content, archive, provenance = _alternate_candidate(first)

    context = _spawn_context()
    process = context.Process(
        target=_process_crash_commit,
        args=(str(stable), content, archive, provenance, step),
    )
    process.start()
    process.join(20)
    assert process.exitcode == 86

    accepted = distribution._load_cached(
        stable,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
        (),
        None,
    )
    assert accepted is not None
    assert accepted.provenance.sha256 in {old_digest, provenance.sha256}
    assert Path(accepted.path).read_bytes() in {_sp3_bytes(), content}
    assert hashlib.sha256(Path(accepted.path).read_bytes()).hexdigest() == (
        accepted.provenance.sha256
    )


def test_existing_entry_is_readable_until_refresh_commit_marker_moves(tmp_path):
    request = _sp3_request(distribution.Distribution.in_memory(_sp3_bytes()))
    first = distribution.acquire(request, cache_dir=tmp_path)
    stable = distribution._cache_path(
        tmp_path, request.identity, distribution.DistributionSource.IN_MEMORY
    )
    content, archive, provenance = _alternate_candidate(first)
    staged = stable.parent / exact_cache.CONTROL_DIRECTORY / "entries" / ("e" * 32)
    staged.mkdir(parents=True)
    (staged / stable.name).write_bytes(content)
    (staged / f"{stable.name}.archive").write_bytes(archive)
    (staged / f"{stable.name}.provenance.json").write_text(
        json.dumps(provenance.to_dict())
    )
    during = distribution._load_cached(
        stable,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
        (),
        None,
    )
    assert during is not None
    assert during.provenance.sha256 == first.provenance.sha256
    distribution._commit_cache(stable, content, archive, provenance)
    after = distribution._load_cached(
        stable,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
        (),
        None,
    )
    assert after is not None
    assert after.provenance.sha256 == provenance.sha256


def test_mismatched_and_corrupt_committed_payloads_are_rejected(tmp_path):
    request = _sp3_request(distribution.Distribution.in_memory(_sp3_bytes()))
    acquired = distribution.acquire(request, cache_dir=tmp_path)
    stable = distribution._cache_path(
        tmp_path, request.identity, distribution.DistributionSource.IN_MEMORY
    )
    files = exact_cache.committed_files(
        stable, request.identity, distribution.DistributionSource.IN_MEMORY
    )
    assert files is not None
    original = files.product.read_bytes()
    files.product.write_bytes(b"mismatched payload")
    with pytest.raises(distribution.CacheReadFailure):
        distribution._load_cached(
            stable,
            request.identity,
            distribution.DistributionSource.IN_MEMORY,
            (),
            None,
        )
    files.product.write_bytes(original + b"corrupt")
    with pytest.raises(distribution.CacheReadFailure):
        distribution._load_cached(
            stable,
            request.identity,
            distribution.DistributionSource.IN_MEMORY,
            (),
            None,
        )
    assert (
        acquired.provenance.sha256
        != hashlib.sha256(files.product.read_bytes()).hexdigest()
    )


def test_reader_parses_the_provenance_bytes_bound_by_the_commit(tmp_path, monkeypatch):
    request = _sp3_request(distribution.Distribution.in_memory(_sp3_bytes()))
    distribution.acquire(request, cache_dir=tmp_path)
    stable = distribution._cache_path(
        tmp_path, request.identity, distribution.DistributionSource.IN_MEMORY
    )
    files = exact_cache.committed_files(
        stable, request.identity, distribution.DistributionSource.IN_MEMORY
    )
    assert files is not None
    real_read_bytes = Path.read_bytes
    provenance_reads = 0

    def controlled_read(path):
        nonlocal provenance_reads
        if path == files.provenance:
            provenance_reads += 1
            if provenance_reads > 1:
                return b'{"unbound":"replacement"}'
        return real_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", controlled_read)
    accepted = distribution._load_cached(
        stable,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
        (),
        None,
    )
    assert accepted is not None
    assert provenance_reads == 0


def test_legacy_verified_triple_is_migrated_to_one_committed_entry(tmp_path):
    request = _sp3_request(distribution.Distribution.in_memory(_sp3_bytes()))
    acquired = distribution.acquire(request, cache_dir=tmp_path / "source")
    stable = distribution._cache_path(
        tmp_path, request.identity, distribution.DistributionSource.IN_MEMORY
    )
    stable.parent.mkdir(parents=True)
    Path(stable).write_bytes(Path(acquired.path).read_bytes())
    Path(f"{stable}.archive").write_bytes(Path(f"{acquired.path}.archive").read_bytes())
    Path(f"{stable}.provenance.json").write_text(
        json.dumps(acquired.provenance.to_dict())
    )
    migrated = distribution.acquire(request, cache_dir=tmp_path)
    assert migrated.provenance.cache_hit
    assert (
        exact_cache.committed_files(
            stable, request.identity, distribution.DistributionSource.IN_MEMORY
        )
        is not None
    )
    assert Path(migrated.path).parent.name != stable.parent.name


def test_failed_legacy_migration_is_terminal_before_transport(tmp_path, monkeypatch):
    with _client(_gzip_response) as client:
        acquired = distribution.acquire(
            _sp3_request(), cache_dir=tmp_path / "source", http_client=client
        )
    request = _sp3_request()
    stable = distribution._cache_path(
        tmp_path / "target",
        request.identity,
        distribution.DistributionSource.NASA_CDDIS,
    )
    stable.parent.mkdir(parents=True)
    stable.write_bytes(Path(acquired.path).read_bytes())
    Path(f"{stable}.archive").write_bytes(Path(f"{acquired.path}.archive").read_bytes())
    Path(f"{stable}.provenance.json").write_bytes(
        Path(f"{acquired.path}.provenance.json").read_bytes()
    )
    calls = 0

    def handler(http_request):
        nonlocal calls
        calls += 1
        return _gzip_response(http_request)

    def fail_publish(*_args):
        raise OSError("read-only cache")

    monkeypatch.setattr(exact_cache.ExactCache, "publish", fail_publish)
    with _client(handler) as client, pytest.raises(distribution.CacheWriteFailure):
        distribution.acquire(request, cache_dir=tmp_path / "target", http_client=client)
    assert calls == 0


def test_abandoned_cleanup_waits_for_live_writer_lock(tmp_path):
    request = _sp3_request(distribution.Distribution.in_memory(_sp3_bytes()))
    stable = distribution._cache_path(
        tmp_path, request.identity, distribution.DistributionSource.IN_MEMORY
    )
    context = _spawn_context()
    ready = context.Queue()
    release = context.Event()
    process = context.Process(
        target=_process_hold_lock, args=(str(stable), ready, release)
    )
    process.start()
    orphan = Path(ready.get(timeout=10))
    assert orphan.is_dir()
    with pytest.raises(exact_cache.CacheLockTimeout):
        with exact_cache.entry_lock(
            stable,
            request.identity,
            distribution.DistributionSource.IN_MEMORY,
            0.05,
        ) as cache:
            cache.cleanup_abandoned()
    assert orphan.is_dir()
    fallback_source = tmp_path / "fallback.SP3"
    fallback_source.write_bytes(_sp3_bytes())
    two_sources = _sp3_request(
        distribution.Distribution.in_memory(_sp3_bytes()),
        distribution.Distribution.local_file(fallback_source),
    )
    with pytest.raises(distribution.CacheWriteFailure):
        distribution.acquire(
            two_sources,
            cache_dir=tmp_path,
            cache_lock_timeout_s=0.05,
        )
    release.set()
    process.join(10)
    assert process.exitcode == 0
    with exact_cache.entry_lock(
        stable,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
        1.0,
    ) as cache:
        cache.cleanup_abandoned()
    assert not orphan.exists()


def _published(tmp_path, name="cache"):
    request = _sp3_request(distribution.Distribution.in_memory(_sp3_bytes()))
    source = distribution.DistributionSource.IN_MEMORY
    path = distribution.cache_path(request.identity, source, tmp_path / name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with public_exact_cache.entry_lock(path, request.identity, source) as cache:
        files = cache.publish(b"product", b"archive", b"provenance")
    return path, request.identity, source, files


def test_a_polled_flight_never_waits(tmp_path):
    request = _sp3_request(distribution.Distribution.in_memory(_sp3_bytes()))
    entry = (
        tmp_path / request.identity.key / request.identity.official_filename,
        request.identity,
        distribution.DistributionSource.IN_MEMORY,
    )
    owner = public_exact_cache.ExactCacheFlight(*entry).poll()
    assert isinstance(owner, public_exact_cache.ExactCacheOwner)
    waiting = public_exact_cache.ExactCacheFlight(*entry)
    wait_s = waiting.poll()
    assert isinstance(wait_s, float) and 0.0 < wait_s <= 5.0
    once = public_exact_cache.SingleFlightOptions(wait_timeout_s=0)
    with pytest.raises(ValueError, match="wait_timeout_s must be finite and not neg"):
        public_exact_cache.SingleFlightOptions(wait_timeout_s=-1)
    with pytest.raises(public_exact_cache.CacheSingleFlightTimeout):
        public_exact_cache.ExactCacheFlight(*entry, once).poll()
    published = owner.publish(b"product", b"archive", b"provenance")
    owner.close()
    hit = waiting.poll()
    assert isinstance(hit, public_exact_cache.CacheFiles)
    assert hit.entry_id == published.entry_id
    assert hit.product_bytes == b"product"

    replacing = public_exact_cache.ExactCacheFlight(
        *entry, replace_entry=published.entry_id
    ).poll()
    assert isinstance(replacing, public_exact_cache.ExactCacheOwner)
    second = replacing.publish(b"product 2", b"archive", b"provenance")
    replacing.close()
    hit = public_exact_cache.ExactCacheFlight(
        *entry, replace_entry=published.entry_id
    ).poll()
    assert hit.entry_id == second.entry_id


def test_a_polled_flight_replaces_an_unreadable_entry_on_request(tmp_path):
    path, identity, source, files = _published(tmp_path)
    files.product.write_bytes(b"changed")
    with pytest.raises((ValueError, OSError)):
        public_exact_cache.ExactCacheFlight(path, identity, source).poll()
    owner = public_exact_cache.ExactCacheFlight(
        path, identity, source, replace_unreadable=True
    ).poll()
    assert isinstance(owner, public_exact_cache.ExactCacheOwner)
    owner.close()


def test_a_blocking_single_flight_needs_a_wait(tmp_path):
    path, identity, source, _files = _published(tmp_path)
    options = public_exact_cache.SingleFlightOptions(wait_timeout_s=0)
    with pytest.raises(ValueError):
        with public_exact_cache.open_single_flight(path, identity, source, options):
            pytest.fail("the option belongs to the polled flight")


def test_prune_retires_and_then_deletes(tmp_path):
    root = tmp_path / "cache"
    path, identity, source, files = _published(tmp_path)
    with pytest.raises(ValueError):
        public_exact_cache.prune(root)
    dry = public_exact_cache.prune(root, max_total_bytes=0, dry_run=True)
    assert dry.dry_run and dry.entries_seen == 1
    assert public_exact_cache.read(path, identity, source) is not None

    kept = public_exact_cache.prune(root, max_age_s=3600.0)
    assert kept.items == () and kept.bytes_after == kept.bytes_before > 0

    retired = public_exact_cache.prune(root, max_total_bytes=0)
    (item,) = retired.items
    assert (item.reason, item.action) == ("total_size", "retired")
    assert item.source == source.value
    assert item.committed_at.tzinfo is not None
    assert retired.bytes_retired == item.bytes == dry.items[0].bytes
    assert retired.bytes_after == 0
    # New opens miss, and the path of the earlier hit stays valid for the grace.
    assert public_exact_cache.read(path, identity, source) is None
    assert files.product.read_bytes() == b"product"

    removed = public_exact_cache.prune(root, max_total_bytes=0, path_grace_s=0)
    assert removed.bytes_removed > 0
    assert not files.product.exists()


def test_the_lock_waits_as_long_as_a_download_may_take():
    assert public_exact_cache.LOCK_TIMEOUT_S == 1800.0
    for function, name in (
        (distribution.acquire, "cache_lock_timeout_s"),
        (public_exact_cache.entry_lock, "timeout_s"),
        (public_exact_cache.ExactProductCache, "timeout_s"),
    ):
        parameters = inspect.signature(function).parameters
        assert parameters[name].default == 1800.0
