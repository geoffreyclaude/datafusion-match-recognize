# Reading plans and metrics

Use `EXPLAIN` to inspect planning choices and `EXPLAIN ANALYZE` to execute that
plan and observe its work. Read the matcher together with neighboring sorts,
windows, projections, and output aggregates. Their work can dominate a query.

From the repository root:

```bash
cargo mt explain -e default -q path/to/query.sql
cargo mt explain -a -e default -q path/to/query.sql
```

For stateful queries, see [how to read evaluator and state choices](#read-evaluator-and-state-choices).

For one DataFusion or Substrait query, `--format pgjson -o plan.json` saves a
native physical-plan JSON document. With `-a`, `--analyze-level summary` and
`--analyze-categories rows` select native metric groups. See the
[CLI options](../match-recognize-devtools/src/cli/README.md#explain-formats-and-metrics)
for formats, filters and engine restrictions.

## Read the physical matcher

The logical `MatchRecognize` node describes the query. Find
`MatchRecognizePatternExec` for executable choices. For example, the quickstart
query produces:

```text
ProjectionExec: expr=[ticker@0 as ticker, __mr_count_summary_0@2 as start_ts, ...]
  MatchRecognizePatternExec: pattern=[DOWN++ UP+], input_mode=HashGrouped,
    defines=[DOWN: Static, UP: Static], static_input=PackedNavigation,
    selected_summaries=[__mr_count_summary_0=FIRST(DOWN.ts):DirectEdge, ...]
    output={passthrough_columns=[ticker], metadata=[__mr_match_number], native_one_row=[...]}
    HashGroupedOrderExec: partition=[ticker@0], order=[ts@1 ASC NULLS LAST], emit=partition_key_order, input=unsorted
```

The quickstart matcher reads the previous price directly from the ordered
input and prepares packed `DOWN` and `UP` membership. It reads the selected
`FIRST` and `LAST` values at the winning endpoints.

| Field | Meaning |
| --- | --- |
| `normalized_pattern` | `[never]` proves no match is possible; `[epsilon]` accepts without consuming a row. Ordinary patterns omit it. |
| `synthetic_filter=[...]` | Suppresses synthetic output rows (`omit_empty` or `omit_unmatched`) when an outer predicate or planner rewrite eliminates them. |
| `defines=[name: Static, ...]` | Each complete predicate depends only on the input. Only SQL TRUE accepts a symbol. |
| `static_input=PackedComparisons` | The matcher prepares memberships or leading local guards from supported comparisons after ordering. Boolean bindings cover residual cases. |
| `static_input=PackedNavigation` | The matcher binds row expressions and eligible PREV/NEXT values over the ordered partition. This also applies to the static symbols of a mixed DEFINE program. |
| `lane_scan=[generic:<reason>]` | A Lane preparation check declined; another strategy handles the query. |
| `selected_summaries=[...]` | Matcher-owned path counts (`DirectCount`), input and match-metadata endpoints (`DirectEdge`), typed input reductions (`DirectSliceAgg`) and reductions with a matching DEFINE register (`DirectRegister`). |
| `fetch=<N>` | Pushed-down per-partition `LIMIT` bound; matching stops early once `<N>` output rows are emitted (omitted when unbounded). |

All queries share matcher metrics and output summaries. Stateful plans
can also show register writers, state tiers, managed DEFINE aggregates, and
candidate history evaluation.

`selected_summaries` appears only when at least one summary is displayed. Its
absence can mean an empty summary list: `ONE ROW PER MATCH` still preserves
cardinality when every visible summary is pruned. See [output](runtime/output.md).

`StreamingMatchWindowExec` above the matcher evaluates admitted causal running
and bounded-lookahead `NEXT` `ALL ROWS PER MATCH` measures directly over
contiguous matches, without another hash exchange or sort. Other measures retain
`WindowAggExec` or `BoundedWindowAggExec`. Undecorated running `COUNT(*)` and
counts of non-NULL literals can use the match sequence directly. See
[output](runtime/output.md) for admission, navigation buffer rows, and output
filtering.

Lane admission describes the initial scanner. An unpublished attempt can
replay on General when it exceeds [Lane capacity](runtime/matching.md#lane-capacity).
For eligible stateful queries, the [continuous loop](runtime/matching.md#continuous-lane)
can finish multiple attempts within one physical batch. Use execution metrics
to see which routes ran.

DataFusion prints alternations without spaces around `|`; golden expectations
follow the actual display.

`MatchRecognizeBufferExec: capacity=268435456, memory=headroom-bounded`
identifies optional producer buffering before an ordered merge. Its
`max_mem_used` and `max_queued` metrics report peak buffered memory and queued
batch counts; see the
[resource reference](runtime/resources.md#ordered-output-buffering) for
admission, pool scaling, and headroom thresholds.

## Read evaluator and state choices

For a stateful query (for example, `PATTERN (COLD+ WARM+)` where `WARM`
checks `temperature >= 20`, `COUNT(WARM.*) <= 3`, and
`temperature >= FIRST(COLD.temperature) + 5`), `MatchRecognizePatternExec`
displays the evaluator route, aggregate storage, and register writers together:

```text
MatchRecognizePatternExec: pattern=[COLD++ WARM+], input_mode=HashGrouped,
  defines=[COLD: Static, WARM: Incremental{vm:direct-expr} [...] +DirectPredicateExpr +static_predicate:and(...)],
  static_input=PackedComparisons,
  aggregates=[__mr_managed_agg_0=count(Int64(1))@WARM:Registers[Compact],
              __mr_managed_agg_1=first_value(readings.temperature)@COLD:Registers[Compact]],
  register_writers=[WARM[Inc r0]]
```

Read the three parts of the matcher node together:

- `defines` selects Static evaluation for `COLD` and a Typed predicate for `WARM`.
- `aggregates` assigns `Registers` storage to `COUNT` and `FIRST`.
- `register_writers` shows the count increment for `WARM`; `FIRST` reads the
  retained candidate-start row.

| Field | Meaning |
| --- | --- |
| `deferred_evaluator=[stateful]` | At least one condition can synchronously check candidate history. `Hybrid` identifies a history condition with a local guard. |
| `physical_offsets=[...]` | Lists eligible `PREV` or `NEXT` bindings that read ordered rows inside the matcher, including any non-null boundary default. |
| `defines=[...]` | Each symbol's information mode. `Incremental{vm:direct-expr}` identifies a selected typed predicate; `Incremental{vm:fallback:<reason>}` explains a selected Physical evaluator. `+static_predicate:and(...)` or `+static_predicate:or(...)` notes an extracted static guard evaluated over input rows. |
| `aggregates=[...]` | The backend and state tier of each managed aggregate. |
| `register_writers=[...]` | Lists register and navigation updates by symbol. A value update shows its paired count register and any row-validity condition. |

Mode, evaluator, and aggregate backend are independent choices. A typed
predicate using Accumulator state, or no managed state, may have no
`register_writers`.

For an Incremental symbol, `vm:direct-expr` and `+DirectPredicateExpr`
identify the bound expression that reads the proposed row and candidate state.
A local condition outside its supported operations or sources uses a DataFusion
physical expression and carries a `vm:fallback:<reason>` annotation. Hybrid
conditions whose inputs all become local can be promoted to Incremental.
EXPLAIN uses the outcome already recorded by planning.

| Fallback category | Reasons | Meaning |
| --- | --- | --- |
| Expression or type limits | `function`, `cast`, `source-domain`, `numeric-types`, `type-resolution` | The predicate uses an unsupported function/cast signature, or a value/numeric type combination outside the typed evaluator. |
| Compiler or budget limits | `expression-budget`, `program-budget`, `stack-budget`, `emission`, `binding` | The expression exceeds node, operation, or live-operand budgets, or cannot bind/emit directly against available row and candidate-state sources. |

Invalid physical expression bindings fail planning.

The [state/evaluator matrix](diagrams/independent-vm-choices.svg)
shows how Physical and Typed evaluation combine with Accumulator and Registers
state. The presence of one choice does not imply the other.

## Interpret work counts

Read the metrics on `MatchRecognizePatternExec` after the query completes.
In an `ALL ROWS PER MATCH` query, three input rows can form one match and
produce three matcher output rows. A downstream `COUNT(*)` can then return
one row. Compare counts on the same operator before attributing a change in
latency to the matcher.

| Metric | What it measures |
| --- | --- |
| `input_rows`, `input_batches` | Rows and nonempty batches accepted by the matcher stream. |
| `replay_batches`, `replay_prepared_rows`, `replay_floor_advances` | Physical heads that replayed already-read rows from history (including EOF passes), already-read overlap rows re-prepared from history (`origin - start`, excluding new rows `end - origin`), and replay-floor advances past the default restart or post-accept cursor. |
| `matches_emitted`, `output_rows` | Selected matches that emit at least one row, and rows the matcher returns to its parent. |
| `output_rows_skew` | DataFusion's imbalance in output rows across execution partitions. A single partition reports 0%. |
| `elapsed_compute` | Time spent in matcher stream polls, including input admission, matching and output. The matcher stream excludes time spent polling the upstream operator and time suspended between polls. |
| `poll_time_max` | Wall time of the longest matcher stream poll across partitions. Includes synchronous work done while polling the input. Use it to investigate delayed scheduling of other queries. |
| `route.scan.generic`, `route.scan.specialized` | Admissions to the General or specialized scanners, including runtime replay. A scanner can serve several starts. |
| `route.scan.bound_input` | Collection drives that read an eligible Lane row from bound Arrow columns. One drive can serve many candidates and rows. |
| `route.scan.continuous` | Unambiguous stateful candidate starts resolved within the current Arrow batch by the continuous loop. Single-batch forks are resolved inline via multi-lane execution without incrementing `route.scan.continuous`; cross-batch candidates, the lookahead tail, evaluation fallbacks, and capacity misses hand off to ordinary Lane (or General on a Lane capacity miss) with no repeated-fork partition latch. |
| `route.scan.direct_linear` | Stateful candidates that processed at least one row directly in their sole active lane. This includes rejected transitions. Later rows can still require ordinary Lane execution. |
| `route.path.compact`, `route.path.ordinary` | Admissions to the named path representation. |
| `route.evaluator.static` | Selection of static membership evaluation. Matchers can read prepared Boolean columns or packed membership. An upstream projection has its own compute time when it prepares DEFINE columns. |
| `static_absence_pruned_partitions` | Static partitions that installed a simpler program after checking which symbols occurred. Includes cached programs reused for another partition. |
| `output.compact_matches`, `output.materializations` | Selected matches published from compressed Lane histories, and completed NFA path reconstructions during commit attempts. |
| `output.winning_register_values` | Stateful measure values read from the elected Lane during selected output preparation. Includes SQL NULLs. |

Use the route counts to identify which scanners and representations execution
selected. Stateful plans also report reachable evaluator backends
(`route.evaluator.direct_expr`, `route.evaluator.accumulator`,
`route.evaluator.deferred`, `route.evaluator.fallback`), selected General-NFA
state tiers (`route.tier.compact`, `route.tier.standard`,
`route.tier.accumulator` — incremented only on `route.scan.generic` admissions
and `0` when all candidates stay on Lane), and `deferred_requests` for candidate
history checks started; see
[evaluator and state choices](#read-evaluator-and-state-choices). A packed
input plan can store errors from supported checked expressions for replay on a
reached transition. The plan label describes the binding. The query still
observes errors only on the rows and symbols it needs.

## Ordering the matcher input

A `HashGroupedOrderExec` below the matcher gathers each SQL partition and
orders its rows by the pattern's `ORDER BY`. Partitioned windows in the
matcher's input subtree (such as CTE `LAG` or `ROW_NUMBER` feeding a matcher)
can also replace their `SortExec` with `HashGroupedOrderExec` using
`emit=partition_key_order`. The matcher shows
`input_mode=HashGrouped` or `input_mode=HashGroupedLinear` when it consumes
the explicit partition ranges. Read `emit=partition_key_order` when a consumer
needs the groups in key order and `emit=unordered` when it can consume them
in any order. The rows within each group have the same ordering in both cases.
`input=linear` means the incoming order already satisfies the within-group keys.

A `payload_columns=M/N` field shows that the grouped operator reads M
raw input columns and exposes an N-column schema to the matcher. With
`static_input=PackedComparisons`, the matcher can classify the raw ordered
payload after grouping.

A `prune=[...]` field identifies a whole-partition presence check.
`hash_groups_pruned_pre_sort` and `hash_rows_pruned_pre_sort` count groups and
rows discarded before sorting because a match requires an absent symbol.
When `prune` includes `any_of`, one occurrence of any symbol in that mask
satisfies the corresponding clause. A group lacking every alternative can be
discarded even if all its other required symbols occur.
Every row of each surviving group reaches the matcher, including rows where
all required predicates are false or NULL.

Inside the matcher, required symbol clauses can also narrow the range of
[candidate starts](runtime/matching.md#skipping-impossible-candidate-starts)
in a surviving group, while the pre-sort counters count whole groups and their
rows. To compare candidate searches with optional pattern optimization
disabled, set `match_recognize.diagnostics.disable_pattern_optimizer` to
`true`.

For a comparison, set `match_recognize.diagnostics.disable_pre_sort_partition_pruning`
to `true` to keep grouping and turn off its presence check, or set
`match_recognize.diagnostics.disable_hash_grouped_ordering` to `true` to
bypass the [ordering operator](../hash-grouped-order/README.md) and use the
original input plan.

## Parallel splitting and memory

`HaloChunkExec: core_rows=..., halo_rows=...` identifies a Halo plan; keyed
plans without raw float grouping append `, parallel_keyed=true` to both
`HaloChunkExec` and `HaloFinalizeExec` when chunks and global match numbers run
in parallel per partition key. When the output needs global match numbers, the
plan adds `HaloFinalizeExec` to renumber `MATCH_NUMBER` across chunks within
each SQL partition.

| Metric | Counted value |
| --- | --- |
| `halo_chunks` | Core-and-halo work units produced. |
| `halo_core_rows` | Rows owned by disjoint cores, where matches may start. |
| `halo_duplicated_rows` | Following rows copied into halos to finish core-owned matches. |

See [parallel matching](runtime/parallel_matching.md) for admission. No single
`peak_mem_used` counter covers every child reservation. Inspect pool accounting
using the limits described in [resources](runtime/resources.md).

## Find the definitions

[Physical display](../match-recognize/src/execution/physical/exec/display.rs)
owns plan text. [Metric definitions](../match-recognize/src/execution/metrics.rs)
list common counters. Run `cargo sqltest explain` for display behavior and
`cargo test -p match-recognize-testing-e2e --test e2e execution_strategy_confidence::`
for strategy choices. [Troubleshooting](troubleshooting.md) connects unexpected
values to focused investigations.
