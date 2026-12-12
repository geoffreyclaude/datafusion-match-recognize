# Evaluate a workload for production

Evaluate the extension with the queries, data, and operating limits that the
application will use. Repository tests establish useful baselines, but they do
not establish that an arbitrary deployment is correct, fast enough, or safely
bounded.

## Record the build and assumptions

Pin the extension and DataFusion revisions under test. Record Rust and Cargo
features, matcher configuration, DataFusion batch and partition settings, input
schemas, and ordering assumptions. Repeat the evaluation whenever one of those
inputs changes.

The [integration guide](integration.md) gives the compatible dependency shape.
Deploy the revision that was evaluated rather than a moving branch.

## Establish expected results

Build a small reviewed corpus from the application's real query shapes. Include
nulls, duplicate ordering keys, numeric boundary values, the smallest and
largest expected partitions, empty and one-row matches, overlapping matches,
and every skip mode the workload uses.

Compare complete results with a trusted implementation or an independent
calculation of the business rule. Check match boundaries, values, nulls,
classifiers, match numbers, and output order. A matching row count is not enough.
The [SQL reference](sql/reference.md) identifies defaults and unsupported forms
that can change a translated query.

## Inspect plans before timings

Use `EXPLAIN` to verify input ordering, partitioning, and the selected matching
route. Use `EXPLAIN ANALYZE` only when execution and runtime observations are
intended. The [plan-reading guide](explain.md) describes matcher-specific plan
fields, while [troubleshooting](troubleshooting.md) covers unexpected planning
or results.

Benchmark representative data volumes, partition-size distributions,
concurrency, and query mixes. Measure end-to-end latency and memory use rather
than only the matcher loop. Include warm and cold behavior when both affect the
application. Set an acceptable range in advance and collect enough samples to
separate a persistent change from ordinary machine noise.

## Bound memory and execution

Test the largest logical partition, not only the total input size. Matcher-owned
state and retained input do not spill to disk. A failed reservation therefore
fails the query even when surrounding DataFusion operators can spill.

The matcher waits for a logical partition boundary when the pattern has an end
anchor. On bounded sources, other programs can process safe prefixes, including
`A+`, `A*`, `A{n,}` and ordered alternatives. Optional Deferred history adds its
own [boundary and owner requirements](runtime/streaming.md#deferred-handoff).

Unbounded sources require threshold-safe retention, output without
`ALL ROWS PER MATCH WITH UNMATCHED ROWS`, bounded candidate storage—either a
finite maximum match length or an eligible replay-free
`ONE ROW PER MATCH` / `SKIP PAST LAST ROW` pattern over flat (non-nested)
partition-key and retained `FIRST`/`LAST` types with bounded replay lag—and a
surrounding plan that can stream (see
[unbounded inputs](runtime/streaming.md#unbounded-inputs)). Boundary-only
programs, `ALL ROWS PER MATCH WITH UNMATCHED ROWS`, and unbounded patterns
without bounded streaming storage are rejected even with `PARTITION BY`: a key
may never change, or an unprunable candidate or unmatched-row state may retain
prior rows indefinitely.

Retained input includes rows needed by live candidates, history, and
unpublished output. On bounded sources, an unprunable long live match such as
`A+ B` under `ALL ROWS PER MATCH` or with stateful predicates can retain
increasing amounts of input while waiting for `B`, whereas eligible replay-free
`ONE ROW PER MATCH` forms fold and evict completed prefix rows. Use a bounded
DataFusion memory pool and realistic worst-case partitions and match lengths.

The first row of a new partition closes the previous one even below the batch
threshold. Closed output can be released before more input arrives. Measure first-batch latency as well as throughput;
the [streaming guide](runtime/streaming.md#unbounded-inputs) explains readiness
and the input or downstream work that can still delay output.

`match_recognize.limits.execution_deadline_millis` limits matcher and
retained-input storage work. It is not a whole-query timeout: upstream sorting
and other operators remain outside it, and checks occur at cooperative work
boundaries. Keep application-level cancellation or a query timeout for the
complete operation. The [runtime resource guide](runtime/resources.md) explains
retention, cancellation, deadlines, and spill boundaries in detail.

The repository's streaming CSV example combines a 64 MiB DataFusion pool with
a 30-second Tokio timeout and checks results as batches arrive:

```bash
cargo run -p datafusion-match-recognize --example temperature_alerts_csv
```

Run the command from the repository root. Its source is
[`temperature_alerts_csv.rs`](../match-recognize/examples/temperature_alerts_csv.rs).
The timeout drops the stream to request cancellation; it cannot preempt a
non-yielding native operation. The DataFusion pool bounds tracked allocations,
not process RSS. An application adapting the loop needs `futures = "0.3"` and
Tokio's `time` feature.

## Exercise failure paths

Test cancellation, deadlines, memory pressure, malformed input, and downstream
consumer failure when they are part of the deployment risk. Confirm that the
application reports an error and does not publish partial results as a
successful query. Repeat these checks after dependency, configuration, schema,
or query changes.

## What repository checks establish

The project maintains the following evidence. It is not an independent audit or
a guarantee for another workload.

| Check | Evidence |
| --- | --- |
| [Quickstart](../match-recognize/examples/quickstart.rs) | Runs a complete application and asserts every result value. |
| External adopter smoke | Compiles and runs that application outside the workspace with equivalent dependencies. |
| [Walkthrough](../match-recognize-testing-e2e/test_files/execution/synthetic/smoke/tutorial_walkthroughs.slt), [static recipe](../match-recognize-testing-e2e/test_files/execution/synthetic/smoke/examples_recipes.slt), and [stateful recipe/porting](../match-recognize-testing-e2e/test_files/execution/synthetic/smoke/examples_recipes__match_aware.slt) test files | Check documented queries against their complete expected results. |
| Execution and source test files | Check expected rows, errors, source adaptation, and representative plan shapes. |
| Compatibility suites | Compare shared query results and round-trip supported Substrait plans. |

Focused unit and integration tests, randomized queries, benchmarks,
documentation builds, license checks, and CI add evidence for their covered
surfaces. No suite covers every ordering rule, data distribution, resource
limit, extension combination, or failure mode. Application-specific evaluation
remains necessary.

Report a defect with the pinned build, minimal input and query, expected result,
and `EXPLAIN` output through the repository's
[bug report form](https://github.com/datafusion-contrib/datafusion-match-recognize/issues/new?template=bug_report.yml).
