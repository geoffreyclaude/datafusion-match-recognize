# From SQL to result rows

A row-pattern query first becomes a DataFusion plan. The matcher then reads
ordered batches, selects matches, and produces rows for the next operator.
Planning decides what work is needed before execution creates any live match
state.

![SQL adaptation, programmatic input and Substrait import converge on a bound request, followed by logical planning and physical construction. The immutable program is shared by execution streams that each keep private mutable state.](diagrams/query-lifecycle.svg)

The upper arrows show preparation; the lower arrows show executions sharing
the resulting program. Each stream keeps its own input buffers, candidate
state and pending output. These boxes describe responsibilities rather than
physical operators or a required number of workers.

Consider the [getting-started query](getting_started.md). Its pattern is
`DOWN+ UP+`: falling prices followed by rising prices, with one result row per
match. The following stages show how the extension runs that query.

## Resolve names

The SQL adapter reads the clauses and binds input expressions, column references,
and cast types. It distinguishes an input column such as `price` from
`DOWN.price`, which refers to prices assigned to the pattern symbol `DOWN`.

The adapter produces a `BoundMatchSpec`, a request that no longer needs the SQL
parser. The Substrait importer produces the same kind of request. Structured
scalar and aggregate calls retain their names; shared lowering resolves them
through the planning context. Both adapters use the same semantic planner, so
importing a query does not select a second implementation of its meaning.

## Describe the required result

The planner checks how the clauses fit together and builds a logical
`MatchRecognize` node. For this query, the node records ticker grouping,
timestamp ordering, the two symbol conditions, the pattern, and the requested
summary fields.

Shared normalization first applies the existing safe current-row, navigation,
and aggregate folds. Requirement analysis then checks whether each DEFINE is
independent of candidate assignments and evolving state. Static conditions
have Boolean input bindings. Logical planning can use input windows for
`PREV` and `NEXT`. Physical planning can replace eligible projections and
windows with packed membership computed from the ordered rows.

SQL, programmatic planning, low-level node construction, and executable
Substrait import apply the same DEFINE admission rules.

```mermaid
flowchart LR
    request[Bound request] --> normalize[Safe normalization]
    normalize --> requirements{Residual DEFINE needs}
    requirements -->|Input only| static[Static memberships]
    requirements -->|Candidate state| aware[Stateful predicates]
    static --> common[Shared pattern and output contracts]
    aware --> common
```

Output planning preserves the requested number of rows as well as their
columns. Even a projection that discards every summary value must still receive
one row per selected match. [Planning](planning/README.md) explains these
transformations and the evidence required for optimizations.

## Build an executable matcher

Physical planning converts expressions into executable form and declares the
input distribution and ordering DataFusion must provide. It compiles
`DOWN+ UP+` into an ordered nondeterministic finite automaton, or NFA. The graph
records both the possible symbol sequences and their preference order.

Construction checks that the graph, input bindings, and output fields
agree. All queries use the unified match-aware matcher. A residual candidate dependency
adds either a bound predicate over the current row and candidate state or a
synchronous history check.
`MatchRecognizePatternExec` holds the immutable program and each execution
stream keeps its own mutable matching state.

[Pattern compilation](planning/patterns.md) explains the graph.
[Static preparation](runtime/predicates.md) explains Boolean inputs. The
[predicate subsystem](runtime/predicates.md) adds candidate-local
evaluators and state.

## Read and match rows

DataFusion supplies Arrow batches in the required order. An eligible keyed
sort can become `HashGroupedOrderExec`, which orders rows within each key and
passes the partition boundaries to the matcher. One SQL partition can span
several batches. The matcher retains earlier rows while a live candidate,
navigation call, or pending output needs them.

At a possible start position, more than one path can remain viable. For
example, a greedy repetition may have to give up its last row so the rest of
the pattern can match. The row loop maintains those alternatives in SQL
precedence order. An acceptance retires lower-priority work while preferred
continuations remain live.

Matching preserves its progress across batch boundaries and cooperative yields.
Conditions that inspect earlier matched rows can resume their history checks.
[Runtime execution](runtime/README.md) · [Candidate history](runtime/streaming.md#deferred-handoff)

## Produce output and continue

After selecting a match, the engine computes summaries directly where supported
or emits selected rows for downstream DataFusion aggregation.

`AFTER MATCH SKIP` determines where the next search starts. It does not change
which candidate won the current match. [Output](runtime/output.md) explains
summary calculation, empty matches, and publication to the next operator.

## See the stages in one plan

For the nine-row quickstart query with one target execution partition,
`EXPLAIN` shows the operator tree from bottom to top:

```text
ProjectionExec: expr=[ticker@0 as ticker, __mr_count_summary_0@2 as start_ts, ...]
  MatchRecognizePatternExec: pattern=[DOWN++ UP+], input_mode=HashGrouped,
    defines=[DOWN: Static, UP: Static], static_input=PackedNavigation,
    selected_summaries=[__mr_count_summary_0=FIRST(DOWN.ts):DirectEdge, ...]
    output={passthrough_columns=[ticker], metadata=[__mr_match_number], native_one_row=[...]}
    HashGroupedOrderExec: partition=[ticker@0], order=[ts@1 ASC NULLS LAST], emit=partition_key_order, input=unsorted
      ProjectionExec: ...
        DataSourceExec: partitions=1, partition_sizes=[1]
```

1. **Order the input.** `HashGroupedOrderExec` groups rows by ticker, sorts
   each ticker by timestamp, and emits the groups in ticker order.
2. **Classify and match.** `PackedNavigation` reads `PREV(price)` in the matcher
   and packs `DOWN` and `UP` membership for each row. Disjoint `DOWN` and `UP`
   conditions allow the possessive `DOWN++` form.
3. **Publish summaries.** `DirectEdge` reads the requested `FIRST` and `LAST`
   timestamps and prices at selected symbol endpoints. The final projection
   names the eight result columns.

For queries whose `DEFINE` conditions depend on candidate state, see
[reading evaluator and state choices](explain.md#read-evaluator-and-state-choices)
and [predicate evaluation](runtime/predicates.md).

## Find the code

Applications depend on the single `datafusion-match-recognize` crate (with
`datafusion-hash-grouped-order` published as a reusable physical operator).
Inside `match-recognize/src/`, internal modules separate source adaptation,
planning, NFA compilation, and mutable execution so that the runtime does not
depend on SQL parser types. The unified candidate scans live in
`match-recognize/src/execution/matching/`. Synchronous candidate history
evaluation lives in `match-recognize/src/execution/deferred/`.

| Work | Starting point |
| --- | --- |
| Install the extension and its optimizer rules | [Crate root](../match-recognize/README.md) |
| Adapt and bind SQL | [SQL](../match-recognize/src/sql/README.md) |
| Import or export a source request | [Substrait](../match-recognize/src/substrait/README.md) |
| Serialize physical plans for distributed execution | [Proto codecs](../match-recognize/src/proto/mod.rs), [hash-grouped-order proto](../hash-grouped-order/src/proto.rs) |
| Build logical and physical programs | [Planning](../match-recognize/src/planning/README.md) |
| Simplify patterns and compile the NFA | [NFA](../match-recognize/src/nfa/README.md) |
| Order Arrow rows within partition keys | [Hash-grouped order](../hash-grouped-order/README.md) |
| Compile and validate stateful DEFINE predicates | [Predicate compiler](../match-recognize/src/planning/predicate/) |
| Stream, match, buffer, and emit rows | [Execution](../match-recognize/src/execution/README.md) |
| Implement SQL functions | [Functions](../match-recognize/src/functions/README.md) |
| Share semantic and executable types | [Core](../match-recognize/src/core/README.md) |

The test-utils, testing-e2e, and devtools crates provide test files, end-to-end
tests, and contributor commands. [Troubleshooting](troubleshooting.md) starts
from a symptom when the responsible crate or module is not yet clear.
