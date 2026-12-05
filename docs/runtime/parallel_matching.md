# Parallel matching with cores and halos

Ordinary execution assigns a logical SQL partition to one matcher. A bounded
pattern can use more workers by dividing an ordered partition into virtual
partitions. Each work unit has a disjoint **core**, where matches may start,
and a right **halo**, whose rows may only complete core-owned matches.

Planning chooses this route before input is read. It does not sample execution
or switch a running matcher between ordinary and parallel paths.

<a id="halo-eligibility"></a>

## Which queries can use halos?

Core-and-halo execution requires all of these facts:

- the pattern consumes at least one row and has a finite maximum length;
- the pattern has no anchor;
- no symbol requires Deferred or Hybrid evaluation;
- no static symbol requires demanded or volatile predicate evaluation;
- Incremental predicates are infallible and non-volatile, and every managed
  aggregate passes the infallibility checks (`can_skip_candidate_evaluation`);
- no predicate reads the global `MATCH_NUMBER`;
- skip is `TO NEXT ROW`, or `PAST LAST ROW` with a proof that matches cannot
  overlap;
- neither static classification (`PackedNavigation`) nor matcher-owned physical
  offsets (`offset_columns`) read physical neighbors directly inside the
  matcher;
- output navigation offsets are zero (`navigation_offsets().is_zero()`); and
- output does not request unmatched rows.

For all-static programs, the planner binds `PackedNavigation` / `offset_columns`
before Halo qualification, so absorbed `PREV` or `NEXT` selects ordinary
matching with the original SQL partition boundaries rather than Halo chunking.
Stateful programs instead check Halo qualification first; when Halo is chosen,
SQL `LAG`/`LEAD` windows stay upstream of `HaloChunkExec` rather than binding
matcher-owned `offset_columns`. Because Halo chunks have virtual boundaries and
duplicate halo rows across adjacent chunks, they cannot safely supply arbitrary
physical neighbors or re-run demanded/volatile static predicates. Upstream scans
and sorts feeding the ordinary matcher can still run in parallel.

Direct counts and selected endpoints are local to each winner. Ordinary value
aggregates consume selected rows above the matcher.

An ineligible query keeps ordinary matching, as does disabling the diagnostic
Halo route.

### Proving non-overlap for `PAST LAST ROW`

A one-row maximum match cannot suppress another start. For longer patterns,
planning examines eligible static programs' compiled automata and proven DEFINE
disjointness, after any construction-time statistics absence pruning. It first
checks whether every possible first-row symbol is disjoint from every symbol
consumable later. If so, no interior row can begin a successful match.

When that quick check is inconclusive, planning follows two copies of the
automaton: an earlier attempt has already consumed at least one row, and a later
attempt begins inside it. Both must consume the same shared rows. A pair of
symbol transitions is possible unless the DEFINE facts prove them disjoint.
If every paired path dies before either attempt can finish, successful matches
cannot overlap. `PAST LAST ROW` therefore skips only unsuccessful starts, and
each Halo worker can retain the original skip mode without knowing the preceding
chunk's skip cursor.

For example, `PATTERN (A B{1,3})` with `A AS value = 0` and
`B AS value > 0` satisfies the proof. So does `A (B | C)` when both B and C
are disjoint from A; B and C need not be disjoint from each other. The paired
check also proves `A A B` when A and B are disjoint: its interior A starts an
attempt, but the following B cannot supply that attempt's second A. Nullable
suffixes, exclusions, and branch preference retain their ordinary semantics.
An excluded row still consumes input and participates in the proof.

This is a sufficient proof, not a complete decision procedure. Reaching acceptance
on either side keeps ordinary matching, including when one possible match is
contained in the other or ends later. The analysis considers paths that runtime
branch preference might discard, treats unknown predicate relationships as
possible overlap, and stops with no proof when its fixed planning budget runs
out. It retains only a Boolean result, with no per-row proof work.

`A? B` does not pass: B can begin a match and can also occur inside an A B match.
Neither do `A B A`, `(A B | B)`, or `A{2,3} B`, even with disjoint A/B predicates.
All the other eligibility checks still apply: in particular, unbounded patterns
such as `A B+` cannot use a finite right halo even when the predicates satisfy
non-overlap.

The proof uses the prepared program and predicate relationships. SQL NULL does
not make a DEFINE true, so nullable predicates are safe when they cannot both be
true. Runtime absence-pruned variants retain the planning-time Halo decision;
they do not recompute non-overlap or requalify the route. Unknown facts keep
ordinary matching; users need not rewrite their SQL or select a different skip
mode.

<a id="core-and-halo-ownership"></a>

## Each start belongs to one core

The configured core target defaults to 65,536 rows. Planning raises it to the
maximum match length when needed. Each work unit then contains:

- one disjoint core of that many candidate-start rows, except for a shorter
  final core; and
- at most `maximum match rows - 1` following halo rows.

Every possible candidate start belongs to exactly one core. Halo rows cannot
start matches, so overlapping input does not duplicate semantic output. For a
keyed query, neither a core nor its halo crosses a SQL partition boundary.

![For a two-row pattern, three chunks own starts in rows 1–2, 3–4 and 5–6. Completion-only halos duplicate rows 3 and 5, allowing the match at rows 2–3 to finish in chunk 0.](../diagrams/halo-ownership.svg)

This example uses `COLD WARM`, `TO NEXT ROW`, and a two-row core target within
one SQL partition. A duplicated row supplies context to the preceding chunk;
only its owning core can start a match there.

The default and override are defined by
`match_recognize.scheduler.parallel_no_partition_min_rows_per_task` in
[`config.rs`](../../match-recognize/src/config.rs). Queries with a direct
`LIMIT` whose `skip + fetch` fits within `core_rows` skip Halo so pushed-down
`fetch` can terminate ordinary streaming matching early. Chunk extent and
ownership checks are implemented by
[`HaloChunkExec`](../../match-recognize/src/execution/physical/halo.rs).

## Unpartitioned input

For a query without `PARTITION BY`, planning selects ordinary matching for one
worker, or when exact statistics for bounded input show at most one core of
possible match starts. This count uses the physically compiled pattern's
minimum length; a final tail shorter than that length cannot start a match.
Missing or inexact counts preserve the eligible Halo route with multiple
workers.

Ordinary matching defers a new candidate when the readable input is shorter
than the pattern's minimum length. It retains the candidate start and resumes
there when more input arrives. Pattern length relative to the session batch
size therefore does not require a separate Halo exception.

Halo-eligible programs exclude anchors and deferred history operations, so they
never require `LogicalPartitionBoundaryOnly`
[retention](streaming.md#partition-retention). The profitability gates choose
an execution route before reading rows and do not change match semantics.

<a id="keyed-input-profitability"></a>

## Keyed input

A keyed query needs bounded input ordered by every partition key and the SQL
row ordering. For non-raw-float column partition keys, `HaloChunkExec` and
`HaloFinalizeExec` run in parallel keyed mode (`Distribution::KeyPartitioned`),
omitting the synthetic `__mr_halo_group_id` column and identifying chunks
directly by `(partition_by..., __mr_halo_chunk_id)`. Because each physical
partition owns complete logical keys, chunk IDs are collision-free across
partitions and distributed workers, and multi-partition pre-sorted inputs are
eligible without coalescing to one partition. Programmatic raw-float partition
keys continue to use the single-partition `__mr_halo_group_id` path.

Planning uses row-count and distinct-count statistics to avoid splitting input
whose existing keys already provide enough parallel work. These values are
cost hints. They do not identify partition boundaries or affect correctness.
The chunker discovers actual key changes from the ordered rows. Missing or
unsuitable statistics keep the ordinary keyed route. The
[keyed strategy tests](../../match-recognize-testing-e2e/tests/e2e/execution_strategy_confidence.rs)
exercise this decision with exact and inexact statistics.

Halo duplicates context and adds scheduling and ordered merging. Larger cores
spread those costs across more matching work. A small input can gain little
even when it qualifies.

## Physical plan

Read the parallel plan upward from its ordered input. `HaloChunkExec` forms
the work units, and a hash exchange distributes them to ordinary matchers.
When output needs global match numbers, unpartitioned and raw-float keyed plans
use an order-preserving merge (`SortPreservingMergeExec`) before
single-partition `HaloFinalizeExec`; parallel keyed plans repartition matched
rows by `PARTITION BY` keys with order preserved so `HaloFinalizeExec` renumbers
`MATCH_NUMBER()` per key in parallel without coalescing to one partition. When a
one-row aggregate needs the number only to distinguish groups, the planner
groups by SQL partition keys, the chunk identifier and the chunk-local match
number. Because parallel keyed `HaloChunkExec` omits the synthetic group
identifier and hashes directly on `(partition_by..., __mr_halo_chunk_id)`, the
matcher preserves its hash partitioning and the downstream aggregate can run in
a single stage without a second shuffle. The outer projection drops the
private identifiers. Reading the number in a
measure, filter, sort key or final projection still requires global numbering.
Consumers obtain any required ordering or distribution through DataFusion's
ordinary physical requirements.

Unpartitioned (and raw-float keyed) plans coalesce chunks through
`SortPreservingMergeExec`:

```text
HaloFinalizeExec: renumber_match_number=true
  SortPreservingMergeExec: [__mr_halo_chunk_id@1 ASC NULLS LAST]
    MatchRecognizeBufferExec: capacity=268435456, memory=headroom-bounded
      MatchRecognizePatternExec: pattern=[COLD WARM], defines=[COLD: Static, WARM: Static], ...
        RepartitionExec: partitioning=Hash([__mr_halo_chunk_id@2], 2), maintains_sort_order=true
          HaloChunkExec: core_rows=2, halo_rows=1
            SortExec: expr=[seq@0 ASC NULLS LAST]
```

Parallel keyed plans keep both chunking and finalization hash-partitioned per
key without coalescing to one partition:

```text
HaloFinalizeExec: renumber_match_number=true, parallel_keyed=true
  RepartitionExec: partitioning=Hash([k@0], 4), preserve_order=true, sort_exprs=k@0 ASC NULLS LAST, __mr_halo_chunk_id@1 ASC NULLS LAST, __mr_match_number@2 ASC NULLS LAST
    MatchRecognizePatternExec: pattern=[COLD WARM], defines=[COLD: Static, WARM: Static], ...
      RepartitionExec: partitioning=Hash([k@0, __mr_halo_chunk_id@3], 4), preserve_order=true, sort_exprs=k@0 ASC NULLS LAST, __mr_halo_chunk_id@3 ASC NULLS LAST, seq@1 ASC NULLS LAST
        HaloChunkExec: core_rows=8192, halo_rows=1, parallel_keyed=true
          RepartitionExec: partitioning=Hash([k@0], 4), preserve_order=true, sort_exprs=k@0 ASC NULLS LAST, seq@1 ASC NULLS LAST
```

In the unpartitioned plan, the exchange hashes the private chunk identifier,
while `SortPreservingMergeExec` orders the completed chunks by that same
identifier. In the parallel keyed plan, the first exchange spreads `(key, chunk)`
work units across workers, and the second order-preserving exchange routes each
key's completed chunks back to one `HaloFinalizeExec` lane in chunk order.

The matcher receives the same executable program as ordinary execution, plus
the core boundary that limits candidate starts. DataFusion schedules the
exchange, backpressure, spill, and any required ordered merge.

`HaloFinalizeExec` removes the private identifiers. It also shifts chunk-local
match numbers by the completed match count of earlier chunks in the same SQL
partition. Numbering restarts at the next logical partition. The finalizer can
emit restored chunks without waiting for later chunks.

Producer-local coalescing targets the larger of the core size and the session
batch size. Before requesting more input, a producer publishes any committed
partial output. Dense output can still form full batches, while sparse output
need not wait for that producer's entire input to finish. Partial batches try
to release unused coalescing capacity in exclusively owned buffers before
publication. When present, the ordered merge
can still delay the first visible batch while waiting for every producer and
assembling its own output batch. Smaller batches can also pause producers
earlier behind the merge, so throughput and first-result latency remain
separate measurements.

The runtime reserves DataFusion memory for buffered chunks, private keys, and
output batches before publication. The chunker shares one reservation per input
batch with its queued slices and charges each slice for its own allocations.
For keyed input, the chunker compares boundary keys and releases its reference
to the previous batch before admitting the next one.
Producer coalescers admit Arrow's reported retained size after each native
operation and release the charge as output leaves them. Admission follows native
allocation, so temporary kernel allocations can exceed that retained-size charge.
Shared buffers may be counted conservatively.
Failure drops private work rather than exposing a partially prepared chunk; rows
already committed and published may precede a later input error.

## Implementation

- Eligibility and retention policy:
  [`physical/exec.rs`](../../match-recognize/src/execution/physical/exec.rs)
- Static non-overlap proof:
  [`matching/graph/non_overlap.rs`](../../match-recognize/src/execution/matching/graph/non_overlap.rs)
- Cost gate and pipeline construction:
  [`physical/planner.rs`](../../match-recognize/src/execution/physical/planner.rs)
- Chunking, private ordering, and numbering finalization:
  [`physical/halo.rs`](../../match-recognize/src/execution/physical/halo.rs)
