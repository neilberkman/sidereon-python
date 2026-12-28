# Public GNSS distribution sources

Sidereon treats a GNSS product and the place used to obtain it as separate
public concepts. An exact request fixes the publisher, analysis-center product
line, solution class, issue, cadence, coverage date, official filename, and
format. Selecting another distributor never changes those fields.

The exact-acquisition API is available from `sidereon.distribution` and is
also lazily re-exported by `sidereon.data`.

```python
from datetime import date
import os

from sidereon import data

product = data.mgex_sp3("cod", date(2026, 6, 25))
request = data.request(
    product,
    [
        data.Distribution.nasa_cddis(),
        data.Distribution.direct(),
    ],
)

result = data.acquire(
    request,
    earthdata_auth=data.EarthdataAuth.bearer(os.environ["EARTHDATA_TOKEN"]),
)
print(result.path)
print(result.provenance.distribution_source)
print(result.provenance.sha256)
```

Only the listed distributors are attempted, in order. A 404 from CDDIS may
therefore lead to the direct archive in this example, but both attempts use the
same `ProductIdentity`. Sidereon does not change center, tier, issue, cadence,
date, product family, or official filename. Earlier public failures are retained
in `result.provenance.attempts`.

`data.fetch`, `data.fetch_ionex`, `data.fetch_merged_sp3` and
`data.fetch_merged_sp3_file` take the same list as `distributors`, together with
`earthdata_auth`. Each source stands in it once. Without the list they ask only the
direct archive:

```python
product, report = data.fetch_merged_sp3(
    target,
    ["igs_ult", "esa_ult", "gfz_ult"],
    common_issue="all",
    on_center_error="record",
    distributors=[
        data.DistributionSource.DIRECT,
        data.DistributionSource.NASA_CDDIS,
    ],
    earthdata_auth=data.EarthdataAuth.from_netrc(),
)
```

- `common_issue` merges one issue only: the newest that all centers with separate
  issues have (`"all"`), or that at least the given number of them have. These are
  the ultra-rapid centers and `wum_nrt` with its hourly issues. Without it each
  center contributes its own newest issue. A center without the selected issue is
  listed in `report.absent`; it does not contribute an older one. `NoCommonIssue`
  is raised when no issue is found.
- `on_center_error="record"` lists a center that failed for another reason than
  an absent product in `report.absent`, with `failed` true, and goes on with the
  other centers. The default `"stop"` ends the call with that error. A cache that
  cannot be locked, read or written ends the call in both cases, because it says
  nothing about a center.
- A center without a naming convention in the catalog for the date, such as `wum_nrt`
  in June 2024, is not asked for. It is listed with the reason `catalog_unavailable`,
  for both values of `on_center_error`.
- An absent center states in `source` where the failure in `reason` happened. It is
  `None` if `reason` is not a failure: `no_candidate`, `catalog_unavailable`,
  `offline_cache_miss` and `product_not_published`. `attempts` has every attempt at the
  center in its order, for all candidates and all issues asked for, so it says which
  sources were asked. `NoProducts` and `NoCommonIssue` have the same entries in
  `reasons`.
- `url` of an absent center is the address of the attempt that `reason` speaks of, or
  else that of the catalog at the same source. A source that does not carry the
  product, such as CDDIS for `wum_nrt` or the direct archive for `igs` before
  2022-11-27, has no address for it: the reason is `unsupported_distribution`, with
  and without network access, and `url` is `None`.
- The report names for each contributor the source that served it and the
  attempts before it.

A center can have several candidates, such as the issues of an ultra-rapid center
from the newest to the oldest. The walk over them:

- The sources are asked for a candidate in their order. If an archive answers
  that it does not have the candidate and no source gives it, the walk goes on
  to the next candidate, also if another source failed. An older product is then
  returned, and the failure stands in the attempts of the report.
- A source that failed with its login or was unavailable (timeout, no
  connection, HTTP status 408, 429 or 5xx) is not asked again in the walk of
  this center. No entry says so for the later candidates. For them the source
  counts as failed.
- The walk of another center does not ask the host of an unavailable source
  again either. It takes the product from the cache, or else has the failure of
  that host as its own attempt. It logs in again after a failed login.
- If no archive answers that it does not have the candidate, the walk ends. This
  includes the failure of an only source and a candidate that no source carries.
  Without network access the walk goes on if the cache lacks the candidate and
  no source failed.
- A rejected attempt is a wrong checksum or content, a refused redirect, a final
  refusal of an FTP server, or any other HTTP status except 410. If an earlier
  source answered that it does not have the candidate, or its cache lacks it
  without network access, the walk goes on to the next candidate and asks both
  sources there. Otherwise it ends at once, and this failure is its result.
- A cache that cannot be read or written ends the fetch. So does a damaged entry,
  with and without network access.
- Otherwise, if no candidate gives a product, the result is the first failure.
  The product is absent only if no source failed.

`outcome` of an attempt names what it was for the walk:

| `outcome` | The attempt |
| --- | --- |
| `not_published` | The archive does not have the product. |
| `offline_miss` | The cache lacks it, without network access. |
| `retired` | HTTP status 410. |
| `not_carried` | The source has no address for the product. |
| `unavailable` | The source could not be used at this time. |
| `login_failed` | The login at CDDIS failed. |
| `rejected` | A wrong checksum or content, a refusal, any other failure. |
| `cache_failed` | The own cache cannot be read or written, or an entry is damaged. |

A login fails with HTTP status 401 or 403 at CDDIS, with credentials that are
missing or cannot be read, or with a web page from the login host in the place of
the product. An archive that takes no credentials has no login: 401 or 403 there
ends the walk. `data.fetch` and `data.acquire` ask for one exact product and do
not walk; there a failed login ends the fetch.

In the search for a common issue there is one walk for each center. A center that
lacks an issue stays in the search, also if one of its sources failed. If the
selected issue is one it lacks, it is absent with that failure as the reason. A
center that never has the selected issue, such as `cod_ult` for any other than `0000`,
is `no_candidate`. `NoCommonIssue` names every center with separate issues; one that
has every issue it was asked for, or was asked for none, is `no_candidate` too.

`data.fetch_ionex` walks in the same way over the days. It has no report, so it
warns with a `UserWarning` when it returns a later candidate than the one at which
a source failed.

`data.describe_failure(error)` names the failure an exception stands for in the
words of the reports: `type`, `detail`, `url` and `http_status`.

For a workflow that requires several exact products, declare the complete set
before acquisition and gate dependent processing on the resolved identities:

```python
expected = [request_a.identity, request_b.identity]
available = [
    result_a.provenance.resolved_identity,
    result_b.provenance.resolved_identity,
]
data.validate_exact_product_set(expected, available)
```

The gate rejects empty declarations, duplicates, missing products, undeclared
products, and same-filename identities with different prediction metadata. It
returns only by completing successfully; otherwise it raises
`ExactProductSetError`. A format version may be stated on one side only: a
request without a version accepts the version found in the validated bytes.

For SP3 observed/predicted timing, use `sp3.prediction_summary()`. It reads the
record flags in the product; issue times and catalog fields are not substitutes
for that metadata.

Exact SP3 content can be validated independently of acquisition:

```python
from pathlib import Path

import sidereon

exact = sidereon.ExactSp3Request.from_identity(request.identity)
sp3, coverage = sidereon.parse_exact_sp3(Path(result.path).read_bytes(), exact)
assert coverage in {
    sidereon.ExactSp3Coverage.HALF_OPEN,
    sidereon.ExactSp3Coverage.INCLUSIVE,
}
```

The exact gate requires a finite, positive, supported requested cadence; a
matching finite header cadence; matching line-1 and line-2 start metadata; a
complete SP3 header and terminal `EOF`; a declared epoch count equal to the
parsed count; the expected producer agency; and a strictly regular parsed epoch
grid. For a one-day five-minute request, both 288 half-open epochs through 23:55
and 289 inclusive epochs through the next midnight are valid. A 287-epoch,
longer, irregular, cadence-mismatched, or metadata-inconsistent product raises
`ExactSp3ValidationError`. Parsed `Sp3` values expose
`declared_epoch_count` and `declared_start_j2000_s` for audit use.

## Sources and caller input

The supported source descriptors are:

- `Distribution.direct()` for the cataloged analysis-center or IGS URL;
- `Distribution.nasa_cddis()` for the official CDDIS HTTPS archive;
- `Distribution.local_file(path, compression="auto")`;
- `Distribution.in_memory(content, compression="auto")`.

SP3 CDDIS paths use the GNSS-products GPS-week directory. Current long-name
IONEX paths use `ionex/<year>/<day-of-year>`. Both retain the exact official
filename. CDDIS packages current long-name products with gzip. IGS combined
final SP3 before GPS week 2238 uses the official `igs<week><day>.sp3.Z` name and
Unix-compress packaging; Python accepts `compression="unix_compress"` and
detects the `.Z` magic bytes in `compression="auto"` input. Unix-compress
decoding validates terminal code completeness and padding before product
parsing, so a structurally partial archive fails decompression.

Gzip decoding follows the RFC 1952 member-sequence model: each member must have
a complete header, DEFLATE stream, CRC32, ISIZE, and end marker. Valid
concatenated members are decoded under one cumulative output cap. Arbitrary
bytes before, between, or after members, plus an incomplete or corrupt member
at any position, fail before product parsing or cache publication.

IGS combined final SP3 begins at GPS week 0730. Before week 2238, Sidereon
derives the verified short filename and CDDIS location; at week 2238 it switches
to `IGS0OPSFIN_<epoch>_01D_15M_ORB.SP3.gz`. Current direct BKG locations use the
long filename. The reviewed BKG listings did not establish one uniform legacy
direct layout, so a historical direct request is rejected instead of guessed.
IGS broadcast navigation retains its existing `BRDC00WRD` catalog behavior.
Use `data.product_solution_class("igs", "sp3")` for `"final"` and
`data.product_solution_class("igs", "nav")` for `"broadcast"`; classification
is intentionally product-aware rather than inferred from the center alone.

`data.supported_samples(center, content, date, issue)` returns only sampling
tokens evidenced for that exact catalog line. It captures the GFZ rapid date
boundary and the issue-level ESA/GFZ ultra-rapid transitions; constructors
enforce the same set before deriving a filename, URL, identity, or cache key.
Omitting `issue` for an issue-based query selects its `0000` publication, while
constructing the product still requires the issue explicitly.

`data.sp3_content_start_convention(center, date, issue)` exposes the core
catalog's relationship between an SP3 filename epoch and the product's first
content epoch. It returns `FILENAME_EPOCH` for aligned products and
`FILENAME_EPOCH_MINUS_ONE_DAY` for the historical GFZ ultra-rapid convention;
each enum value also provides `content_start_offset_s`. The issue is validated
against the selected center's published issue schedule.

CODE product families are routed independently through AIUB's HTTPS service:

```text
SP3 and clock:    https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/<year>/...
final IONEX:      https://www.aiub.unibe.ch/download/CODE/<year>/...
rapid IONEX:      https://www.aiub.unibe.ch/download/CODE/...
predicted IONEX:  https://www.aiub.unibe.ch/download/CODE/IONO/PRD/...
```

The predicted maps carry one filename token per prediction lead:
`COD0OPSP0D` for the one-day line (`cod_prd1`, the map produced on its own
date) and `COD0OPSP1D` for the two-day line (`cod_prd2`, the map produced the
day before). The earlier `CODE/IONO/P1/<year>/COD0OPSPRD_*` and
`CODE/IONO/P2/<year>/COD0OPSPRD_*` trees received their last issue on
2026-09-21 and are no longer served; for the dates both layouts carried, the
`PRD` objects decompress to the same bytes. Publication status attributes only
the archived `CODE/IONO/PRD/` objects to a line, not the rolling copies CODE
keeps at `CODE/`.

The current `cod` catalog line is not applied to dates before GPS week 2238;
those legacy CODE products use different names and directories that are not yet
modeled by this API.

Other long-name SP3 families are likewise bounded by their verified public
archive eras: ESA final starts on 2014-01-05, GFZ rapid on 2020-05-13, ESA
ultra-rapid on 2022-10-04, and GFZ ultra-rapid on 2020-10-06. IGS ultra-rapid
is modeled only from GPS week 2238. ESA ultra-rapid defaults to `15M` through
the 2025-02-02 0600 issue and `05M` from the 1200 issue; the date-only query
uses the start-of-day (`0000`) convention. GFZ ultra-rapid defaults to `15M`
through 2021-05-15 and `05M` from 2021-05-16.

Ultra-rapid acquisition enumerates only dated cadence/span variants evidenced
for the exact center, date, and issue. The GFZ 2021-05-15 `0000` issue is the
only cataloged two-candidate overlap. AIUB's separately documented
`COD0OPSULT.SP3` is a moving two-day snapshot, not an exact alias for CODE's
dated `01D_05M` product, so it is not a fallback candidate. A missing CODE dated
object is reported as absent rather than assigned bytes from that snapshot.

CDDIS distribution is rejected for every pre-week-2238 long-name SP3 or IONEX
identity. The one supported historical CDDIS SP3 exception is the IGS
combined-final family, whose exact identity uses the documented legacy short
name and `.Z` packaging; it is not a long-name alias.

CDDIS support is exact-product specific, not publisher-wide. Sidereon does not
map ESA's `ESA0MGNFIN` final SP3 identity to CDDIS in any era: the official ESA
archive serves that line directly, while the public CDDIS evidence reviewed for
this release does not establish an exact `ESA0MGNFIN` object. Current long-name
IONEX identities use CDDIS's documented
`ionex/<year>/<day-of-year>/<official-filename>.gz` layout; historical long-name
identities are not projected backward across the week-2238 transition.

NASA documents CDDIS HTTPS access and Earthdata Login at:

- <https://www.earthdata.nasa.gov/centers/cddis-daac/archive-access>
- <https://urs.earthdata.nasa.gov/documentation/for_users/data_access/curl_and_wget>
- <https://urs.earthdata.nasa.gov/documentation/for_users/data_access/python_user_token_script>

The product paths and long filenames follow NASA's GNSS product pages and the
IGS long-product-filename guidelines:

- <https://www.earthdata.nasa.gov/data/space-geodesy-techniques/gnss/precise-orbits-product>
- <https://www.earthdata.nasa.gov/data/space-geodesy-techniques/gnss/atmospheric-products>
- <https://files.igs.org/pub/resource/guidelines/Guidelines_for_Long_Product_Filenames_in_the_IGS.pdf>

## Earthdata credentials

Credentials are always caller supplied. A bearer token can be passed with
`EarthdataAuth.bearer(token)`. The value is excluded from object repr, errors,
source-attempt records, and provenance. Authorization headers are sent only to
the allowed CDDIS and Earthdata Login hosts.

Earthdata's documented netrc mechanism is also supported:

```text
machine urs.earthdata.nasa.gov login EARTHDATA_USERNAME password EARTHDATA_PASSWORD
```

```python
result = data.acquire(
    request,
    earthdata_auth=data.EarthdataAuth.from_netrc(),
)
```

One login serves a whole call of a fetch: the cookies of the CDDIS-to-URS redirect
flow are kept in memory for all its centers, candidates and retries until the call
ends. When CDDIS redirects to the login host again, the fetch logs in again. After a
failed login the cookies are dropped. An `http_client` of the caller keeps its own
cookies instead, also after the call. Redirect targets are restricted to the
documented NASA hosts, and a plain-HTTP redirect of that flow is followed as HTTPS.
A direct analysis-center
request may be redirected within its host. A credential goes only to the host it
belongs to. A request follows at most eight redirects. Query
strings, user information, cookies, bearer tokens, and passwords are removed
from recorded URLs.

## Provenance

`AcquisitionProvenance` records:

- requested and parsed/resolved identity;
- publisher, distributor, and official filename;
- sanitized original and final public URLs;
- UTC retrieval time, byte counts, SHA-256 hashes, compression, ETag, and
  Last-Modified when present;
- cache-hit versus network retrieval;
- each failed explicitly allowed source attempted before success.

The decompressed standard product and exact downloaded archive bytes are kept
separately. The provenance sidecar contains no credentials.

### Merged SP3 provenance

`data.fetch_merged_sp3` acquires every successful candidate through this same
exact path. Each `report.contributors` entry carries an `artifact_identity`
with the requested and parsed identities, distributor, official filename,
decompressed and archive hashes and lengths, and compression. Its separate
`acquisition_facts` contains the sanitized URLs, retrieval time, cache status,
HTTP metadata, and prior failed attempts.

The report's `stable_input_identity` is computed by the Rust core from the
complete artifact identities and effective `Sp3MergeOptions`. It is unchanged
by cache hits, retrieval timestamps, mapping order, or mean/median contributor
enumeration. Precedence contributor order is input priority and remains
identity-bearing. Changing an artifact, resolved identity, contributor set, or
merge policy changes the identity. `input_identity_schema_version` identifies
the canonical encoding. Calling `data.sp3_merge_input_identity` directly returns
the stable ID together with the canonical contributor order and, for precedence
merges, the distinct ordered priority contributors. Two-value unpacking remains
available for callers that only need `(schema_version, stable_id)`.
An incomplete or inconsistent artifact record is rejected rather than hashed.
The JSON-safe `merge_policy` records every effective option. When precedence
combining is selected, `precedence_artifact_sha256` records the ordered artifact
priority; mean and median policies leave that list empty.

```python
merged, report = data.fetch_merged_sp3(day, ["cod", "esa"])
persisted_report_json = json.dumps(report.to_dict(), sort_keys=True)

try:
    path, same_report = data.fetch_merged_sp3_file(
        day, ["cod", "esa"], "merged.sp3", return_report=True
    )
except sidereon.Sp3WriteError as error:
    # Nothing was written: the merged product holds a value SP3 text cannot
    # state, named by the typed detail.
    print(error.detail.kind, error.detail.satellite, error.detail.epoch_index)

assert data.verify_merge_report(json.loads(persisted_report_json))
```

The merge path preserves grid-in/grid-out for record values derived from
on-grid inputs, including means between column values. The file helpers write
those merged products directly. Other products can still hold higher-precision
values than the record columns; the strict writer names those with
`Sp3WriteError`, while the explicit rounding writer reports its SI changes.

`report.to_dict()` writes schema 6 of the merge report. Version 4.11.0 and older
refuse it. Schema 6 states the `outcome` of every attempt, of contributors and absent
centers, and `data.verify_merge_report` checks that it is the one of the failure.
Schema 5 states the `source` and the `attempts` of an absent center.
`data.verify_merge_report` checks that its reason follows from its attempts: a
rejected attempt that ends the walk is the last one and the reason, otherwise the
first failure is the reason. In schema 5 every rejected attempt ends the walk.
Without either, the attempts at the last candidate say it: the product is not published, not in the cache, or no source carries it.
The attempts do not name their candidate, and the report does not name the
listed sources, so the walk itself is not repeated. Schema 4 gives the reason of
an absent center the name that the failure has in an attempt, for example
`authentication_failed` or `transport_failure`, or `no_candidate` or
`catalog_unavailable`. A failure without a name of its own is
`unclassified_failure` in both places. `transport_failure` states in `detail`
why: `timeout`, `connection`, `ftp_perm` (a final refusal of an FTP server),
`other`, or `http_<number>` for an answer that is no HTTP status. The absence
states the address and the HTTP status of the attempt that decided. Since schema 5 it
has a filename without an address exactly if the source does not carry the product
(`unsupported_distribution`). Schema 3
reports have `unclassified` or `http_status` for most of these and no `detail`
for a transport failure.

A merge keeps a satellite whose orbit is missing but whose clock reached a
consensus as a clock-only record; its agreement cell has `position_members` 0
and `None` position metrics, and an epoch with no multi-source position
consensus has `None` position spread. The report also records what the merge did
not write (dropped input epochs, omitted epochs, withheld arc cells, clock
omissions) and the continuity and provenance records the merge options asked
for, with those options in the merge policy. `data.verify_merge_report` also
reads records of schema 4, of schema 3, of schema 2, written before those
fields, and of schema 1, written while every merge cell carried an orbit, by the
rules they were written under: there such an epoch holds a 0.0 spread. See
`docs/sp3.md`.

Persisted-report verification is exact-schema and non-coercive at every nested
level. It rechecks contributor filename, catalog pattern, center, date, and issue
against the authenticated artifact identity; contributors and absent centers
must exactly partition `requested_centers`; count and metric domains must be
internally consistent. Unknown authorization, cookie, secret, or local-path
fields are rejected. Moving latest-product snapshots are not assigned an exact
dated identity and are excluded from candidate acquisition and report
verification.

The default file-helper return remains the written path for compatibility.
Neither `report.to_dict()` nor the stable identity includes credentials,
cookies, authorization headers, cache directories, or temporary paths.

## Cache behavior

`distribution.cache_path(identity, source, cache_dir)` returns the path that
names the entry of an identity, and `distribution.cache_layout_root(cache_dir)`
the folder of the current layout. The path names an entry for
`sidereon.exact_cache.read`; the product itself is at `result.path`.

The cache key includes source plus all exact identity fields. When a request
does not state a format version, a verified entry stored with a stated version
serves it, and the other way round when the stored bytes have the stated
version. Of several such entries the newest version is read first. Products from
different publishers, solution classes, issues, dates, cadences, or families
cannot collide. A cache hit is accepted only after checking the decompressed
and archive hashes, lengths, stored identity, provenance, and a fresh SP3 or
IONEX parse with coverage-start and cadence checks.

Each accepted entry is one immutable transaction containing the decompressed
product, original archive, and provenance. A SHA-256-bound commit record names
that transaction. The commit record is replaced atomically only after all three
files and their directories have been synchronized. Readers follow only the
commit record and then repeat the content-hash, length, identity, source,
caller-checksum, and parsed-product checks.

On Linux and macOS, acquisition delegates to the shared Rust transaction
implementation. Concurrent processes and threads use its per-entry advisory
lock across cache validation, acquisition, and commit, so a waiter rechecks and
reuses the completed entry instead of downloading it again.
`cache_lock_timeout_s` bounds the wait (30 minutes by default); a timeout is a
terminal `CacheWriteFailure` and does not authorize trying another source. The
operating system releases the lock if its owner exits or is killed. A later lock
owner may remove uncommitted transaction directories without guessing whether
a writer is still alive.

Publication relies on same-filesystem atomic `rename`/`replace`, `fsync` of each
file, and `fsync` of the entry, entries, and commit-record directories. A process
death or power loss at a publication boundary therefore leaves the previous
complete commit or no acceptable commit. Valid cache triples from the
0.29.0-0.29.2 layout are fully revalidated and migrated without a remote
request. The legacy files are then ignored. `result.path` retains the official
filename inside the immutable transaction directory.

These crash and cross-process guarantees are for local filesystems on Linux and
macOS. Filesystems that do not honor POSIX advisory locks, atomic same-directory
rename, or directory synchronization are outside the guarantee. Existing
verified entries are returned without a remote request, including during a
remote outage.

Low-level consumers can use `sidereon.exact_cache.ExactProductCache`,
`entry_lock`, and `read` directly. Those calls authenticate bytes and identity;
the caller remains responsible for transport and product-format validation.

A store that is not a directory takes the same record: `build_commit_record`
makes the record of an entry from the product, archive and provenance bytes, and
`verify_commit_record` checks that a record binds them to an identity and a
source.

## A client of the caller

`sidereon.acquisition` has the decisions of a download without its connections,
for a program that sends the requests itself:

```python
import sidereon.acquisition as steps
from sidereon.distribution import DistributionSource

source = DistributionSource.DIRECT
target = steps.request_target(source, product.archive_url())
# Send the request to target.url with the credentials that target.credentials
# names, and check each redirect with steps.redirect_target.
failed = steps.failure_from_status(status, credentials_stated=False)
if failed is not None:
    kind, detail = failed
    outcome = steps.failure_outcome(kind, source, status=status, detail=detail)
```

`candidate_walk_step` takes the outcomes so far and names the next candidate and
source, `catalog_source_continues` and `deciding_catalog_attempt` do this for one
exact product, and `CommonIssuePlan` searches the newest issue that several
centers have. `sidereon.data.ultra_issue_candidates`, `ultra_sp3_candidates` and
`gim_date_candidates` list what to try.

## Typed failures

Exact acquisition distinguishes authentication required, authentication
failed, authorization denied, not published (404), retired endpoint (410),
redirect policy, malformed URL, timeout/connection/HTTP transport, HTML or
invalid content, content-length mismatch, gzip/Unix-compress failure, caller
checksum, product parse/semantic validation, and cache read/write failures.

An ordinary 404/not-published response or retired endpoint may advance to the
next explicitly allowed distributor for the same exact identity. An exhausted
timeout, connection, 408, 429, or server failure may try another distributor,
but is preserved if no source succeeds. Malformed data, parsing, checksum,
cadence, span, identity, authentication/authorization, redirect-policy, cache,
and caller-configuration failures are terminal and do not authorize fallback.
No official source reviewed here documented a moving-alias race that justified
a validation-error exception, so none is implemented.

`timeout_s` (30 seconds by default) limits the time without data, and
`total_timeout_s` (15 minutes by default, `None` for no limit) the whole
download of one address, over HTTP and FTP: all attempts with their redirects
and waits. A download that takes longer fails as a timeout and is not repeated,
and no attempt starts when the wait before it would last to the end of that time.
A slow archive can take more than two minutes for one file of a few megabytes.
Two steps end by their own limits and can pass this one: the lookup of the host
name, by that of the system, and the attempts to connect, by `timeout_s` for each
address of the host. An `http_client` of the caller that already has a connection
to the host is ended only once a whole response header has arrived.

Retries are bounded and limited to connection/timeouts, 408, 429, and server
errors. NASA publishes no universal numeric CDDIS request limit; callers should
keep concurrency modest, honor service responses, and use a verified local
cache. NASA's public data-use guidance is at
<https://www.earthdata.nasa.gov/engage/open-data-services-software/data-use-policy>.

## Evidence for the 0.33 catalog and validation changes

All sources in this table were accessed on 2026-07-20.

| Change | Official public evidence | Accessed |
|---|---|---|
| A gzip file is a sequence of members; each member carries its own CRC32 and ISIZE trailer. Python acquisition accepts only a complete, valid sequence under the caller's cumulative output limit. | [RFC 1952](https://www.rfc-editor.org/rfc/rfc1952) | 2026-07-21 |
| IGS combined final orbits begin at GPS week 0730. | [1994 IGS Annual Report](https://files.igs.org/pub/resource/pubs/94an_repta.pdf) | 2026-07-20 |
| IGS final SP3 changes from the short `.sp3.Z` convention to the long `.SP3.gz` convention at GPS week 2238. | [IGS transition guideline](https://files.igs.org/pub/resource/guidelines/Guideline_for_the_transition_of_the_IGS_products_to_IGS20_and_long_filenames_v2.0.pdf), [IGSMAIL-8256](https://lists.igs.org/pipermail/igsmail/2022/008252.html), [week 2237 CDDIS object](https://cddis.nasa.gov/archive/gnss/products/2237/igs22370.sp3.Z), [week 2238 CDDIS object](https://cddis.nasa.gov/archive/gnss/products/2238/IGS0OPSFIN_20223310000_01D_15M_ORB.SP3.gz) | 2026-07-20 |
| CDDIS's documented legacy orbit convention and the IGS week-2238 transition support one modeled pre-transition mapping: the IGS combined-final short name with `.Z`. Other centers' pre-transition long names are not projected into CDDIS. | [NASA precise-orbit convention](https://www.earthdata.nasa.gov/data/space-geodesy-techniques/gnss/precise-orbits-product), [IGS transition guideline](https://files.igs.org/pub/resource/guidelines/Guideline_for_the_transition_of_the_IGS_products_to_IGS20_and_long_filenames_v2.0.pdf), [week 2237 legacy object](https://cddis.nasa.gov/archive/gnss/products/2237/igs22370.sp3.Z), [week 2238 long-name object](https://cddis.nasa.gov/archive/gnss/products/2238/IGS0OPSFIN_20223310000_01D_15M_ORB.SP3.gz) | 2026-07-20 |
| ESA publishes the `ESA0MGNFIN` final-SP3 line from its official archive; the reviewed public CDDIS convention does not establish an exact CDDIS mapping for that identity, so Sidereon rejects the distributor instead of substituting another ESA line. | [ESA week-2320 listing](https://navigation-office.esa.int/products/gnss-products/2320/), [ESA final-SP3 object](https://navigation-office.esa.int/products/gnss-products/2320/ESA0MGNFIN_20241760000_01D_05M_ORB.SP3.gz), [NASA precise-orbit convention](https://www.earthdata.nasa.gov/data/space-geodesy-techniques/gnss/precise-orbits-product) | 2026-07-20 |
| BKG's current path is `IGS/products/<week>`, while transition-era listings do not establish one universal historical direct path. | [BKG week 2238](https://igs.bkg.bund.de/root_ftp/IGS/products/2238/), [BKG legacy week 2235](https://igs.bkg.bund.de/root_ftp/IGS/products/orbits/2235/), [BKG week 2236](https://igs.bkg.bund.de/root_ftp/IGS/products/2236/) | 2026-07-20 |
| SP3 declares start/count on line 1 and start/cadence metadata on line 2; its mandatory records and terminal `EOF` are integrity inputs. | [SP3-d specification](https://files.igs.org/pub/data/format/sp3d.pdf) | 2026-07-20 |
| AIUB's current CODE families use product-specific `CODE_MGEX/CODE/<year>`, `CODE/<year>`, `CODE`, and predicted IONEX tier directories. | [AIUB product documentation](https://www.aiub.unibe.ch/download/AIUB_AFTP.TXT), [MGEX 2026 listing](https://code.aiub.unibe.ch/s3_script/aiub_s3_bucket_listing.php?path=CODE_MGEX%2FCODE%2F2026), [CODE 2026 listing](https://code.aiub.unibe.ch/s3_script/aiub_s3_bucket_listing.php?path=CODE%2F2026), [P1 listing](https://code.aiub.unibe.ch/s3_script/aiub_s3_bucket_listing.php?path=CODE%2FIONO%2FP1%2F2026), [P2 listing](https://code.aiub.unibe.ch/s3_script/aiub_s3_bucket_listing.php?path=CODE%2FIONO%2FP2%2F2026) | 2026-07-20 |
| GFZ rapid SP3 used `15M` through 2021 day 137 and `05M` from day 138. | [GFZ week 2158 listing](https://isdc-data.gfz.de/gnss/products/rapid/w2158/) | 2026-07-20 |
| ESA's MGEX final-SP3 and clock archive begins on 2014-01-05. | [preceding week 1773](https://navigation-office.esa.int/products/gnss-products/1773/), [first week 1774 listing](https://navigation-office.esa.int/products/gnss-products/1774/), [first SP3 object](https://navigation-office.esa.int/products/gnss-products/1774/ESA0MGNFIN_20140050000_01D_05M_ORB.SP3.gz), [first clock object](https://navigation-office.esa.int/products/gnss-products/1774/ESA0MGNFIN_20140050000_01D_30S_CLK.CLK.gz) | 2026-07-20 |
| GFZ's rapid-SP3 and clock listing begins on 2020-05-13. | [GFZ week-2105 listing](https://isdc-data.gfz.de/gnss/products/rapid/w2105/), [first rapid SP3 object](https://isdc-data.gfz.de/gnss/products/rapid/w2105/GFZ0OPSRAP_20201340000_01D_15M_ORB.SP3.gz), [first rapid clock object](https://isdc-data.gfz.de/gnss/products/rapid/w2105/GFZ0OPSRAP_20201340000_01D_30S_CLK.CLK.gz) | 2026-07-20 |
| IGS operational ultra-rapid long names start with GPS week 2238. | [IGS transition guideline](https://files.igs.org/pub/resource/guidelines/Guideline_for_the_transition_of_the_IGS_products_to_IGS20_and_long_filenames_v2.0.pdf), [BKG week-2238 listing](https://igs.bkg.bund.de/root_ftp/IGS/products/2238/), [first long-name ultra SP3 object](https://igs.bkg.bund.de/root_ftp/IGS/products/2238/IGS0OPSULT_20223310000_02D_15M_ORB.SP3.gz) | 2026-07-20 |
| ESA's operational ultra-rapid SP3 line begins on 2022-10-04. | [preceding week 2229](https://navigation-office.esa.int/products/gnss-products/2229/), [week-2230 listing](https://navigation-office.esa.int/products/gnss-products/2230/), [first ultra SP3 object](https://navigation-office.esa.int/products/gnss-products/2230/ESA0OPSULT_20222770000_02D_15M_ORB.SP3.gz) | 2026-07-20 |
| GFZ's operational ultra-rapid SP3 listing begins on 2020-10-06. | [GFZ week-2126 listing](https://isdc-data.gfz.de/gnss/products/ultra/w2126/), [first ultra SP3 object](https://isdc-data.gfz.de/gnss/products/ultra/w2126/GFZ0OPSULT_20202800000_02D_15M_ORB.SP3.gz) | 2026-07-20 |
| ESA ultra-rapid SP3 changes from `15M` at the 2025-02-02 0600 issue to `05M` at 1200. | [ESA week-2352 listing](https://navigation-office.esa.int/products/gnss-products/2352/), [0600 15M object](https://navigation-office.esa.int/products/gnss-products/2352/ESA0OPSULT_20250330600_02D_15M_ORB.SP3.gz), [1200 05M object](https://navigation-office.esa.int/products/gnss-products/2352/ESA0OPSULT_20250331200_02D_05M_ORB.SP3.gz) | 2026-07-20 |
| GFZ ultra-rapid SP3 defaults to `15M` through 2021-05-15 and `05M` from 2021-05-16; one 0000 `05M` object overlaps the otherwise-`15M` final day. | [GFZ week-2157 listing](https://isdc-data.gfz.de/gnss/products/ultra/w2157/), [last 15M issue](https://isdc-data.gfz.de/gnss/products/ultra/w2157/GFZ0OPSULT_20211352100_02D_15M_ORB.SP3.gz), [overlapping 05M object](https://isdc-data.gfz.de/gnss/products/ultra/w2157/GFZ0OPSULT_20211350000_02D_05M_ORB.SP3.gz), [GFZ week-2158 listing](https://isdc-data.gfz.de/gnss/products/ultra/w2158/), [first next-day 05M object](https://isdc-data.gfz.de/gnss/products/ultra/w2158/GFZ0OPSULT_20211360000_02D_05M_ORB.SP3.gz) | 2026-07-20 |
| CDDIS IONEX filenames transitioned from historical short names toward long names beginning at week 2238, with center-specific timing. Sidereon therefore does not derive a pre-transition CDDIS URL for a caller's long-name IONEX identity. | [IGS ionospheric products](https://igs.org/products/#ionosphere), [NASA Earthdata support clarification](https://forum.earthdata.nasa.gov/viewtopic.php?t=4779) | 2026-07-20 |
| CDDIS HTTPS access uses Earthdata Login and keeps product archive paths distinct from product identity. | [NASA CDDIS archive access](https://www.earthdata.nasa.gov/centers/cddis-daac/archive-access), [NASA precise-orbit product](https://www.earthdata.nasa.gov/data/space-geodesy-techniques/gnss/precise-orbits-product) | 2026-07-20 |

Compatibility assessment: the Python additions are source-compatible. Catalog
derivation is deliberately stricter for unsupported historical CODE dates and
dates before the verified SP3-family publication floors, known center/product
mismatches now fail before HTTP, and integrity failures no longer fall through
to another distributor. Those observable corrections plus the additive
exact-SP3 API put these changes in the `0.33` minor line. Python `0.33.1`
aligns with the core source-package compliance patch on that line.

## Adding another distributor

A new distributor supplies transport URL and compression metadata for an
existing `ProductIdentity`. It must not rewrite the identity. Its transport
must apply the same redirect, size, content, decompression, parse, provenance,
and atomic-cache requirements before returning bytes.

The legacy `data.fetch(product)` API is unchanged and continues to use the
cataloged direct archive and legacy cache location. Callers migrate only when
they want explicit distributor selection and returned provenance.
