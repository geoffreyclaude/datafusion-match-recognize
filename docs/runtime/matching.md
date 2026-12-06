# Matching candidate paths

For one candidate start, a row pattern can leave several histories possible.
A row may satisfy several symbols, a repetition may continue or exit, and a
repetition may leave a competing shorter acceptance. The matcher keeps those
possibilities until ordered-NFA precedence can select one result.

<a id="candidate-scan"></a>

## Candidates and threads

A **candidate start** is one possible beginning in a logical partition. A
**thread** is one active path through the NFA for that start, not an
operating-system thread. All DEFINE modes use one `ExecutableMatchProgram` and the same candidate pipeline:
`ClosedDirectDriver`, Lane, or General.

```text
candidate start
      |
      +---- viable path 1 ----+
      +---- viable path 2 ----+----> one selected match
      +---- viable path 3 ----+
```

Each thread carries graph position, selected-row history, and match start,
plus the DEFINE state required by the program. Equivalent successors retain
the preferred path. Candidates with stateful DEFINEs also compare the state
that can affect future evaluation; hashes alone never prove equality.

Infallible input-only predicates supply prepared Boolean memberships or packed
words from the shared classification adapter. Local and history predicates run
against the same candidate transitions. All routes share acceptance, skip,
output, and resumable execution contracts.

A row satisfying no symbol remains an input row: it affects adjacency,
offsets, possible starts, and unmatched output. Overlapping memberships remain
possible. Demanded predicates evaluate the original expression only on reached transitions.

<a id="resume-state"></a>

## Pausing and resuming a candidate

One continuation stores the active strategy, threads, paths, current
best match, provider binding, and exact resume point.
Starting a search installs one continuation. Resuming uses that same value
and never reselects its strategy or state representation.

The continuation keeps four important absolute coordinates:

| Coordinate | Meaning |
| --- | --- |
| Search origin | First start admitted by this search; each thread preserves its own candidate start. |
| Next unread row | First position the scan has not processed. |
| Replay start | Next candidate start when this candidate finds no match. |
| Retained-input floor | Earliest input still reachable by this scan or its lookbehind. |

Rebinding to a new compute extent is legal only at a completed-row boundary.
The new extent must contain the saved unread position and retention floor. The
matcher validates identities and ranges before publishing the new provider.

The resume frame records the next unfinished unit—moving from symbol reads and
start admission through acceptance, consuming transitions, and row
finalization—and saves nested cursors before yielding so resumption never
repeats an edge, history check, or publication.

<a id="transition-order"></a>

## Accepting a transition

A consuming transition copies the candidate header and extends its
selected path for a true Boolean membership. After checked preparation succeeds,
the transition adds the successor to the next frontier. Row finalization swaps
the frontiers once the consuming transitions finish.

The boundary after the final physical row admits zero-width end-anchor (`$`)
acceptance for a consuming candidate that has reached that boundary. A named
symbol never consumes past the final row, a candidate's zero-row source cannot
survive into later rows and consume from a different start, and no separate
empty match is attempted past the final physical row. See
[Partition-End Output](output.md#partition-end-terminal-row).

## Selection and skip

Reaching an accepting state creates a possible match. It does not close
selection while a live path or unfinished row can still produce a higher-priority
result.

General and Lane scans maintain PikeVM threads in lexical priority order.
Earlier alternatives outrank later alternatives. Greedy repetition prefers
continuing; reluctant repetition prefers leaving when the rest can succeed.
Depth-first closures place acceptance among consuming outcomes. Successors are
appended in encounter order to one next-row frontier; equivalent later arrivals
are discarded without replacing earlier slots. Deferred-history fingerprints
only filter peers: a resumable exact history check verifies hash matches.

An accepting outcome replaces the incumbent and cuts off the remaining row.
Already-emitted higher-priority continuations stay live; the accepting thread
itself survives only when it has a preferred continuation. This preserves a
shorter incumbent while a preferred longer match remains possible. Anchors use
the partition position, evaluating acceptance after the last consumed row.
At an open head, unresolved `$` paths remain live ahead of the incumbent until
physical continuation or virtual EOF resolves them.

After precedence closes, the selected path determines the next start:

| Skip form | Next start for a nonempty match |
| --- | --- |
| `TO NEXT ROW` | One row after the selected start. |
| `PAST LAST ROW` | One row after the selected end. |
| `TO FIRST symbol` | The first selected occurrence of that symbol. |
| `TO LAST symbol` | The last selected occurrence of that symbol. |

An empty match advances one position. Output, the match number, and the next
candidate cursor become visible in one commit after output preparation and
candidate cleanup succeed.

## Candidate state and transition effects

Each common candidate header identifies graph position, selected path, and
match start. A stateful candidate's optional payload owns registers,
navigation, candidate-local DataFusion accumulators, and equivalence history.
Candidates merge only when both common future-observable facts and optional
payloads are exactly equivalent; hashes filter comparisons but never prove
equality.

A consuming transition prepares its successor, applies aggregate/navigation
updates, evaluates the condition, then publishes acceptance (`COUNT(A.*) >= 3`
therefore includes the current `A` row). Reusing a Boolean verdict never skips
the state update. Rejection or error releases a fork or restores a moved source.
See [match state](match_state.md) for the exact update order and rollback rules.

A continuation retains its selected evaluator/state layout, provider binding,
pending transition, exact cursor, and current winner across yields and input
waits. Resumption does not apply an update, predicate, comparison, or
publication twice.

<a id="deferred-reconciliation"></a>

## Checking history before committing a transition

The General matcher links a proposed symbol to its accepted prefix in the
path arena. A `Deferred` check evaluates that proposed path; a `Hybrid` guard
starts the same check when its local values leave the answer unknown.

Until the predicate returns `TRUE`, the transition owns its proposed edge and
updated successor privately. A cooperative yield preserves the exact check,
successor, and source. On `TRUE` the matcher commits the transition under
ordinary precedence; on `FALSE` or SQL `NULL` it rolls back the proposed edge
and releases the fork or restores its source, leaving other alternatives
eligible. The [streaming contract](streaming.md#deferred-handoff) describes how
the candidate retains input and in-progress evaluation.

<a id="candidate-lifecycle"></a>

## Completing a candidate

A yield or open physical tail retains the complete candidate. A selected match,
failed candidate start, cancellation, or error crosses the terminal boundary
once.

Terminal cleanup releases candidate paths and retained scan ownership before the
next cursor or selected output becomes public. Reusable capacity and monotonic
IDs may remain with the matcher. A cleanup error cannot replace the primary
error, and a failed candidate is never exposed for retry.

<a id="strategy-dispatch"></a>

## Execution strategies

`ClosedDirectDriver` handles direct scans across closed segments and windowed
spans (including multi-batch and open partitions), while `LaneRunner` handles
streaming continuations, unresolved forks, and cycle scans in bounded lanes.
`disable_compact_paths` forces arena-backed path storage and disables direct-linear
scan loops, including `ClosedDirectDriver`, while leaving ordinary Lane scans enabled.
`disable_replay_free_advance` disables replay-free frontier advancement and
cross-head input pruning on eligible open Lane scans, retaining the full live
candidate span instead.

Physical construction selects a scan strategy before the candidate begins.
Pauses resume that strategy's saved continuation; an optimistic Lane capacity
miss discards the unpublished attempt and restarts General at the same input
row. All strategies share the same match precedence, skip calculation, output
plan, numbering, and cleanup boundaries.

| Strategy | Use | Fallback |
| --- | --- | --- |
| Direct linear scan | Eligible Lane programs over prepared membership or typed candidate state. | Unresolved forks, demanded predicates, or higher-priority empty alternatives replay on Lane or General NFA. |
| Lane scan | Admitted graph and compressed-path program in fixed bounded storage without the general path arena (static or register/navigation-backed stateful). | Unsupported graphs/state select General at plan time; optimistic capacity misses replay the start on General and stay on General for that partition. |
| General NFA | Handles every valid executable program that does not pass a specialization gate. | — (complete fallback). |

For direct linear scans, compiled edges track immediate-acceptance priority and
reuse self-loop endpoints within a partition; output needing only contiguous
spans, per-symbol counts, or first/last endpoints avoids allocating classifier
history (`output.compact_matches` counts winners published from compact
histories). See [`collection/direct.rs`](../../match-recognize/src/execution/matching/collection/direct.rs).

Uncapped, unanchored single-step terminal repeats with memoryless static
predicates also reuse closed suffixes inside this driver. Entry and every
accepting target must have identical ordered continuation lists, so overlapping
symbols choose the same first enabled branch independently of the match start.
The driver discovers the run once, then peels requested symbol counts and
endpoints in amortized O((1 + requested symbols) × run length) work. Captures
keep their existing memory reservation. Completed-run and peel-search cursors
survive yields and output flushes; input retention includes an unfinished peel.
Open batches and discovery yields hand the unpublished start to resumable Lane.
Transcript-dependent output and `SKIP PAST LAST ROW` keep ordinary execution.

<a id="start-guards"></a>

### Rejecting impossible starts

`StaticStartWindow` collects necessary symbol conditions before opening a
candidate (up to two mandatory rows). Static
membership requires SQL `TRUE`;
a stateful leading `AND` guard rules out its edge only on `FALSE`. Compilation
stops at any missing necessary condition, residual predicate, or fallible update
so a later mismatch never hides an earlier error. Non-nullable anchored shapes
retain a depth-1 start guard (disabled by initial empty acceptance), and
prepared Boolean columns scan 64-row bitmap chunks to skip rejected starts in
bulk. See [`start_guard.rs`](../../match-recognize/src/execution/matching/graph/start_guard.rs).

### Skipping impossible candidate starts

For bounded-prefix patterns such as `A{1,4} C`, if the first possible `C` is at
row 100, the first possible start is row 96; a closed partition can likewise
discard starts beyond its last possible `C` (while open input keeps the last
four possible starts). The scanner reads packed membership in bounded blocks,
samples before jumping on long batches, and skips cutoff scans below 128 rows.
Pending errors, demanded predicates with observable effects, empty matches,
unmatched-row output, and Halo scans retain ordinary start search.

### Static candidate boundaries

Static inputs use the same candidate continuation as stateful inputs. Mandatory
leading `^` restricts candidate admission to the partition's first row. A proved
trailing-symbol guard rejects a closed partition when its final row cannot end
a match.

Packed anchor windows and start guards skip only starts proved impossible.
A failed candidate resumes the shared skip/search loop; a live candidate retains
its selected history and absolute start across physical input heads.

<a id="compact-paths"></a>

### Compact paths and repetition preference

For a single repeated symbol or one variable symbol between fixed prefix and
suffix runs (or a fixed-width single-symbol repetition body), General NFA can
reconstruct labels from start/end endpoints by preferring longer matches.
Variable reluctant repetitions and nested variable-width choices (such as
`(A{2,3})+`) need ordered decisions and retain full path history; fixed counts
like `A{2}?` remain eligible. Lane's compressed edge histories and
[Halo execution](parallel_matching.md) preserve ordered decisions independently
and are not disabled by reluctance.

<a id="lane-scan"></a>

### Lane admission and compressed paths

A **lane** represents one live path in fixed storage. Lane admission checks that
the graph, compressed edge history, and precedence have an exact encoding
(unsupported programs select General NFA without rejecting the query):

- **Graph rules:** Excludes interior/arbitrary anchors and predicated epsilon
  edges. Lane admits non-nullable patterns with a mandatory leading `^`,
  including static `^ … $` over a closed partition. Static nullable roots qualify
  when every consuming choice precedes empty acceptance. The direct driver
  publishes a physical empty match when no static transition can start; other
  starts without a consuming winner use General to resolve the empty match. Other end-anchored
  shapes use General. Empty winners can publish through the compact output
  encoder without allocating a selected path.
  Possessive repetition requires proof that ordinary ordered edges preserve the
  suppressed exits.
- **Compressed history:** Records graph edge IDs as runs of `(cycle word, phase,
  first row, step count)` so repeated cycles extend step counts instead of
  allocating per-row nodes while preserving branch priority and classifiers for
  output reconstruction. Acyclic chains of simple cycles have
  structural bounds; branching static cyclic regions can try a bounded literal
  edge history under [optimistic capacity admission](#optimistic-capacity-admission).
- **Predicate and state admission:** Requires every predicate to decide locally (`Static` or
  eligible `Typed`, excluding `Deferred` and lookahead DEFINEs) and all state to
  fit the validated register/navigation layout. A proved
  [`FIRST` candidate-start projection](match_state.md#candidate-start-projection)
  qualifies without owned aggregate state. `LaneScanState` reuses its reserved
  banks across candidate resets while the executable program stays unchanged.

See [`lane_scan/compiler.rs`](../../match-recognize/src/execution/matching/row_loop/lane_scan/compiler.rs)
and [`graph.rs`](../../match-recognize/src/execution/matching/row_loop/lane_scan/graph.rs).

<a id="lane-capacity"></a>

### Lane capacity and preparation budgets

Graph analysis bounds compressed path runs and proved static frontier width;
optimistic static and stateful Lane choose bounded storage within the scan
budget and check demand at runtime (symbol tables must fit a 64-bit mask, and
all size calculations use checked arithmetic).

Lane enforces separate preparation budgets for encoded-program bytes and
scan-resource bytes—each capped at twice the source payload floor (dense
automaton tables plus executable symbol entries). Exceeding either budget (or
overflowing their sum in stateful compilation) selects General NFA before any
candidate state is allocated. Retaining Lane allocations at runtime still uses
DataFusion [memory admission](resources.md#memory-admission).

<a id="continuous-lane"></a>

### Continuous matching within one batch

With eligible summaries and a bounded register and history layout,
`ClosedDirectDriver` uses `DirectLinearCursor` to resolve consecutive
single-batch candidates across closed segments and windowed spans (including
multi-batch and open partitions). It retains at most one continuing path and
a lower-priority accepting incumbent until the preferred path finishes or fails.
Compiled states store eligible symbol masks, edge ranges, and atomic work bounds.
Static self-loops scan equal packed membership words within the batch and work
budget. History follows output demand: extent alone, symbol endpoints and counts,
or classifier runs with optional captures. Named slice reductions use the
symbol's count when checking their publication budget. Named `SKIP TO FIRST/LAST`
targets also use captures; they do not independently require classifier runs.
Static symbols whose only payload is LAST overwrites can also coalesce a self-loop:
only the final row updates navigation, including its NULL status, while compressed
history still accounts for every row. FIRST, PREV, buffers, register updates, and
dynamic predicates continue to observe individual rows. Navigation stores and
direct predicate reads use frame offsets resolved at binding time.

For pure-static graphs of at most 64 states, an ambiguous candidate first runs a
bounded bitset reachability probe. Rejection needs no Lane frontier; possible
winners still use ordered Lane for precedence and history. At a closed batch tail,
proven required-symbol membership can bound the last possible candidate start.
This tail proof runs only when skipping candidate evaluation preserves errors.

A yield returns the unpublished start for replay with cooperative work accounted.

Within a single batch, ambiguous forks can run inline via multi-lane resolution.
Unresolved forks, unsupported reads or publications, short open tails, and
candidates reaching a non-EOF batch boundary hand the unpublished start to
`LaneRunner` (open partitions enter `LaneRunner` directly when direct scanning
is ineligible/bypassed or resuming a live continuation). Its
`DirectScan::Running` path advances single-lane candidates, and its ordinary
lane frontier handles forks. Lane continuations retain candidate state across
yields and batch boundaries under the existing memory reservation. Published
matches remain committed. See [scan metrics](../explain.md#interpret-work-counts).

<a id="static-start-search"></a>

Pure static failures that traverse at least the graph's state-and-edge work
threshold can share a start search. It retains the earliest start at each graph
state, yields cooperatively, and falls back to candidate scanning if the memory
pool declines its scratch allocation. On open input it returns the earliest
still-live start; the ordinary scanner continues to decide preference and output.
For closed end-anchored searches, an interior-reachability proof can also skip
starts before the contiguous trailing suffix of the pattern's static alphabet.

<a id="optimistic-capacity-admission"></a>

### Optimistic capacity admission

Distinct aggregate payloads or branching cyclic histories can keep several
lanes at the same graph state. Instead of computing worst-case counts, the
compiler reserves fixed storage within the source-relative budget (using the
static frontier bound when payloadless, or a single lane when each state has at
most one continuing successor). A greedy single-lane candidate with a unique
eligible edge—or an ordered choice whose first accepting edge outranks all
siblings—updates registers in place while preserving original values on
predicate rejection.

If a candidate exceeds its Lane frontier or history capacity, the matcher
discards the unpublished attempt, releases Lane storage, and restarts General at
the same absolute row using retained input (preserving completed work and
cancellation accounting). Subsequent starts in that logical partition stay on
General across batch boundaries; the next logical partition may try Lane again.
SQL evaluation errors, cancellation, and memory-pool failures propagate
normally.

## Implementation

- [Unified executable binding](../../match-recognize/src/execution/matching/program/mod.rs)
- [Partition candidate continuation](../../match-recognize/src/execution/matching/partition_scan.rs)
- [Common candidates](../../match-recognize/src/execution/matching/row_loop/types/active_thread.rs)
- [Graph and specialized strategy proofs](../../match-recognize/src/execution/matching/graph/)
- [Ordered thread equivalence](../../match-recognize/src/execution/matching/state_set.rs)
- [Unified stream and publication](../../match-recognize/src/execution/stream/stateful_stream.rs)
