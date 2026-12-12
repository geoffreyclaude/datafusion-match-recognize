# Streaming ordered input

DataFusion supplies Arrow batches, but `MATCH_RECOGNIZE` operates on ordered SQL
partitions. A batch may split one partition or contain several. The runtime
therefore discovers logical boundaries independently of batch boundaries and
keeps earlier rows while pending work can still read them.

At the logical partition boundary, a suffix shorter than the pattern's minimum
match length cannot start a new match. The runtime skips those starts only when
it can safely bypass candidate evaluation. A fallible DEFINE on those rows can
still be evaluated and raise its SQL error. An incomplete open tail stays
pending for more input. An already active scan continues normally, because its
earlier rows may already satisfy part of the pattern.

All DEFINE modes run through `match_aware_stream` and its `AwareEngine`.
This page covers that stream path. [Parallel matching](parallel_matching.md)
describes how eligible bounded patterns split one logical partition into
overlapping work units.

<a id="partition-retention"></a>

## Logical partitions and retention

`PartitionedBuffer` evaluates the planned partition expressions and groups
consecutive rows by SQL key equality. Null keys remain in the same logical
partition across batch boundaries. Changing the Arrow batch size therefore
does not change matching semantics.

With [hash-grouped ordering](../../hash-grouped-order/README.md), the input
producer supplies explicit logical partition ranges. A range can continue
into the next batch. The stream retains candidate state and physical offsets
across those batches using the same partition boundary rules. Whole-partition
pruning can skip an impossible group before sorting. Within each surviving
group, every row remains available for matching, ordering and navigation.

An absorbed `PREV` or `NEXT` reads the ordered row in its SQL partition.
A supported constant default such as `NEXT(status, 1, 'down')` fills only
positions beyond that partition. A target in another Arrow batch still belongs
to the partition and contributes its actual value, including NULL. Offset zero
reads the current row. An unsupported default keeps the DataFusion window.

Planning chooses one retention policy before execution:

| Policy | When rows may run |
| --- | --- |
| Threshold-safe | Complete partitions and a proven-safe prefix of the open front partition may run. |
| Logical-partition boundary | Only complete logical partitions may run. End of input completes the final partition. |

End anchors and deferred history operations require the logical boundary.
On bounded input, other programs can process safe prefixes, including `A+`,
`A*`, `A{n,}` and ordered alternatives. A paused candidate owns its path and
continuation state, and its retained-input floor keeps any
rows that its continuation still needs. Runtime pruning cannot weaken the
planned policy.

The buffer selects a **physical head**—the next processable half-open range—and
attaches its logical partition descriptors, predicate inputs, end fact,
generation, and memory reservations. See [Driver actions](#driver-protocol) for
how a prepared head runs to completion before the next head is selected.

Controlled stream tests supply input a batch at a time, including Pending
boundaries. They check retention separately from an upstream sort or window.

## Unbounded inputs

Ordered unbounded input requires threshold-safe retention, output without
`ALL ROWS PER MATCH WITH UNMATCHED ROWS`, and bounded candidate storage—either a
finite maximum match length or an eligible `ONE ROW PER MATCH` pattern
with `SKIP PAST LAST ROW` and bounded replay lag. For eligible programs, the
physical matcher propagates its input's emission and boundedness properties, and
a pushed `LIMIT` promotes incremental unbounded output to `Bounded`. The
ordinary pipeline—or unpartitioned Halo for finite-length patterns (keyed Halo
requires bounded input)—can then run when the surrounding plan can stream.
Replay-free streaming requires flat (non-nested) Arrow types for partition keys
and retained `FIRST`/`LAST` measure values so surviving rows can detach cleanly
from evicted batches. Unrelated nested columns in the input schema do not block
eligibility, so adding or removing a nested `PARTITION BY` key or retained
`FIRST`/`LAST` measure can change whether an unbounded query plans.

For stateful patterns, a Lane scan with proven capacity can release rows through
its current winner. This requires `DEFINE` to use at least one aggregate and
keep its state entirely in local registers. The output must also be summarizable
across batches. With `SKIP PAST LAST ROW`, any later winner ends farther ahead.
The matcher keeps an unfinished extension for possible retries.
For example, in `(A B)+`, a failed `B` can make the preceding `A` the next start.

To guarantee bounded memory on an endless stream, every reachable cycle in
that scan must visit an accepting state. Both `(A B)+` and `B A{4,}` qualify
with suitable predicates such as `A AS MAX(A.qty) - MIN(A.qty) <= 40`.
Stateful `A+ B` can wait arbitrarily long for its first `B`, so retries may
need the entire prefix. Static patterns have separate proofs for skipping
failed starts. Even with bounded memory, a greedy match can delay output
until the run ends.

Boundary-only programs, `ALL ROWS PER MATCH WITH UNMATCHED ROWS`, and unbounded
patterns that lack bounded streaming storage (such as
`ALL ROWS PER MATCH` repeats or overlapping alternations without a bounded
replay lag) report that they require infinite memory over an unbounded source. A
partition key may stay constant forever, so boundary-only retention,
unmatched-row tracking, or an unprunable live candidate may retain prior rows
indefinitely. DataFusion therefore rejects these plans even with `PARTITION BY`.
This includes end anchors, deferred history operations, and general `A+`, `A*`,
and `A{n,}` queries that cannot drop evicted history. A finite pattern such as
`A{1,9}`—or an eligible bounded-lag static pattern such as `A+ B` under
`ONE ROW PER MATCH`—can qualify if it is threshold-safe.

An unpartitioned boundary-only program also reports final emission because it
needs the end of input. A top-level `ORDER BY` over unbounded output is rejected
because its sort requires the input to end.

The first row of a changed key closes the previous partition even below the
batch threshold or the pattern's minimum match length. Selection compares its
cached input key with the suspended partition's canonical key, including NULL
equality. Equal keys keep the tail open. Completed partitions can share an output
batch while another closed partition is already available in the same retained
input head. The stream publishes the completed prefix before a new open tail
waits for more input, and materializes output before retiring its input head.
Unmatched rows retain partition-boundary flushing so they precede later
partitions. Input windows, live greedy candidates and
downstream coalescing or [measure aggregation](output.md#one-row-summary-admission)
can still delay output.

Unmatched finalization stops at the completed partition's absolute end. An open tail keeps its unfinalized rows available until the corresponding
partition or safe-prefix work can complete.

<a id="ranges-and-frontiers"></a>

## New input and readable history

A resumed candidate may need rows before the physical head. The driver exposes
a **compute extent** that contains retained context followed by the new head:

```text
retained history       new physical head       buffered future
[6, 8)                 [8, 12)                 [12, 15)
|---------------- compute extent [6, 12) -----|
```

During a synchronous scan, the start guard, candidate scanner and output
encoder borrow one view of these rows. Extending a key or reading the next
physical head builds a new view. A suspended match keeps its absolute positions
and resumes within the new readable bounds.

The ranges have distinct meanings:

| Range | Meaning |
| --- | --- |
| Physical extent | Newly processable rows. Selection advances the physical frontier. |
| Compute extent | Rows visible to matching. It includes required earlier context but excludes the future tail. |
| Buffered future | Accepted input that is not yet safe to match. |
| Retained-input floor | Earliest committed row still reachable by any live compute or output consumer. |

Coordinates stored across calls are absolute and zero-based, so they remain
valid when old batches are released. Each half-open range includes its start
and excludes its end. A compute extent must contain the complete saved frontiers
and required lookbehind. Missing context is an error; the matcher never clamps
a saved coordinate or resumes with less history.

Rows needed by live candidates, history, lookbehind, and unpublished output
remain retained. On bounded sources, long live matches that cannot evict history
can retain increasing amounts of input until they finish. For example, `A+ B`
under `ALL ROWS PER MATCH` keeps its candidate's earlier rows reachable while it
waits for `B`. With an endless source, that retention could grow indefinitely,
which is why such patterns are rejected (whereas an eligible `ONE ROW PER MATCH`
static pattern with bounded replay lag can fold and evict completed prefix
rows). Matcher-owned history does not spill; the [resource guide](resources.md)
describes memory admission and failures.

![Arrow batch boundaries differ from SQL partition boundaries. A separate prefix-processing example reads retained rows 6–7 plus head rows 8–11, excludes buffered future rows 12–14, and advances its committed frontier to 12 while its retained-input floor is 6.](../diagrams/streaming-ranges.svg)

The upper panel illustrates two sensors (`a1` is alpha row 1, `b1` is beta row
1) across batch boundaries, retaining an unfinished run across batches. The
lower panel shows a separate prefixable example with schematic widths. Reading
retained context adds no new committed progress, and having future rows buffered
does not make them readable by the current head.

Base strategy and workload suites vary segmentation around both accepting
and live paths. `A B` over memberships `A, B, A, B` must select the same pairs
for every split. `A+ B` over `A, AB, A, B` must retain the preferred four-row
path even when a shorter acceptance occurs before the next batch arrives.

<a id="driver-protocol"></a>

## Driver actions

One DataFusion `RecordBatchStream` drives all DEFINE modes.
The stream decides when to poll upstream or wake; the driver decides when a
prepared head runs, commits, prunes, and exposes output, closing input exactly
once at upstream end-of-stream.

Every prepared physical head follows one four-stage lifecycle:

1. **Select.** The engine requests a physical head with its open partition key.
   Selecting a head fixes its absolute extent, partition descriptors, finality,
   and generation once. A changed key closes short partitions even below the
   processing threshold; equal keys (including `NULL` keys) keep the tail open.
   Prepared input views borrow the head and clip Boolean reads to each logical
   partition (while output validation and navigation keep absolute storage
   coordinates and explicit partition bounds); a continuation needing earlier
   rows uses retained-history replay instead. If complete-partition absence
   pruning produces `Never` (and the pattern is not nullable), the driver
   finalizes the closed prefix and retires the partition without attaching
   scanners.
2. **Process / yield.** The driver completes the active prepared head before
   selecting another, keeping its readable rows, generation, and finality fixed
   across yields and output backpressure. Each committed batch can be returned
   while the head and its cursors remain owned by the driver. Completed Lane
   scans reuse one accounted workspace
   within the head while live scans and output transactions retain exclusive
   ownership. A voluntary work-budget yield saves the next step, wakes the task,
   and returns `Poll::Pending`. A yield inside a history check retains the
   candidate and its unfinished predicate evaluation.
3. **Handle input boundary.** Later input is polled only when the current work
   reaches an input boundary, after publishing any committed output; an input
   wait returns `Poll::Pending` and relies on upstream to wake the stream.
   *Navigation-lookahead exception:* any absorbed forward physical offset
   (`NEXT`, including `PackedNavigation`) holds the selected head pending before
   head preparation while admitting additional lookahead rows from upstream
   without changing its selected extent.
4. **Commit / retire / prune.** Once the head finishes, the driver clears its
   borrowed head views, computes one retained-input floor from unpublished
   output, matched/unmatched row tracking, and live or suspended scans, freezes
   that floor, and releases complete history batches ending at or before it
   before admitting the next head.

| Event | Stream behavior |
| --- | --- |
| Completed output | Return one committed batch. |
| Input boundary | Publish committed output before polling upstream for the next head or lookahead. |
| Work-budget yield | Save progress, wake the task, and return `Poll::Pending`. |
| Completion | Flush any coalesced tail and fuse the stream. |

Input, prepared heads, retained history, and output are admitted to the
DataFusion memory pool before publication; a failed admission leaves the old
state intact.

<a id="deferred-handoff"></a>

## Resuming a candidate history check

A Deferred predicate, or a Hybrid predicate whose local guard cannot decide,
checks its proposed symbol against the candidate's classified path. The
[transition loop](../../match-recognize/src/execution/matching/row_loop/scan/transition.rs)
keeps the proposed successor private while the
[history evaluator](../../match-recognize/src/execution/deferred/runtime.rs)
traces the path, gathers rows, updates the accumulators and evaluates the
predicate. A yield saves the unfinished step. Later polls continue that check
before advancing to another transition.

The continuation binds to the same logical partition and retained input
floor across physical heads. Gathering uses the labels in the candidate path.
Following-row navigation stays within the logical partition, including when
its end falls inside a physical batch. Closed partitions can finish their
selected and unmatched output while a later open tail awaits more input.

A TRUE result commits the transition. A failed predicate releases the proposed
edge. A query error or cancellation drops private history work with its
reservations. A fresh candidate starts with a fresh path arena and history
binding. [Matching](matching.md#deferred-reconciliation) describes the
transition boundary. The [stream tests](../../match-recognize/src/execution/tests/)
exercise partition changes, NULL keys, retained input and yields.

<a id="publication"></a>

## Making output visible

Selected output stays private while the matcher gathers rows, computes
summaries, validates arrays, admits memory, and cleans up candidate state. A
failure in that work publishes no prefix.

Preparation and progress commit precede publication. The driver pauses an
active head at output boundaries so backpressure bounds the pending batch queue,
including unmatched gaps. Retirement and history pruning follow completion of
the head. A later failure does not retract batches already returned downstream.

## Implementation

- [Unified stream lifecycle](../../match-recognize/src/execution/stream/stateful_stream.rs)
- [Partition buffering](../../match-recognize/src/execution/storage/buffer/)
- [Retained history](../../match-recognize/src/execution/storage/history_buffer.rs)
- [Output accumulation](../../match-recognize/src/execution/storage/output/)
