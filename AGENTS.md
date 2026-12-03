# Agent guide

This repository implements SQL `MATCH_RECOGNIZE` for Apache DataFusion.
Run commands from the workspace root. Before editing, check `git status --short`
and preserve unrelated worktree changes in place.

For a coding task, find the owning crate or module below, read its directory
README, and look for an existing test that exercises the behavior.
[CONTRIBUTING.md](CONTRIBUTING.md) covers setup, design defaults and PR expectations.

## Project and code map

The [crate map](docs/query_lifecycle.md#find-the-code) follows a query from SQL
through planning and execution.

| Task | Useful starting points |
| --- | --- |
| SQL behavior, parsing, Static DEFINEs, input windows | [SQL reference](docs/sql/reference.md), [planning](docs/planning/README.md) |
| Program construction, pattern order, pruning, scan strategies | [patterns and compilation](docs/planning/patterns.md), [matching strategies](docs/runtime/matching.md#strategy-dispatch) |
| Candidate state, direct and Physical predicates, synchronous history checks | [predicates](docs/runtime/predicates.md), [match state](docs/runtime/match_state.md) |
| Buffering, output, Halo, memory, concurrency | [runtime map](docs/runtime/README.md) |
| Slow queries, route selection, benchmarks | [plans and metrics](docs/explain.md), [benchmarking guide](docs/workflows/benchmarking.md) |
| Dependencies, public API, registration, packaging | [integration](docs/integration.md), [`datafusion-match-recognize`](match-recognize/README.md), [publication](docs/workflows/publication_checklist.md) |
| Programmatic planning and Substrait | [programmatic planning](match-recognize/src/planning/README.md#build-a-plan-without-match_recognize-sql), [Substrait reference](docs/substrait/README.md) |
| Physical-plan protobuf codecs and distributed execution | [distributed integration](docs/integration.md#run-with-a-distributed-planner), [`match-recognize` proto](match-recognize/src/proto/mod.rs), [`hash-grouped-order` proto](hash-grouped-order/src/proto.rs) |
| Tests and developer commands | [CLI reference](match-recognize-devtools/src/cli/README.md), [SQL test files](match-recognize-testing-e2e/test_files/README.md) |
| Documentation and diagrams | [diagram guide](docs/diagrams/README.md) |

Use the [documentation index](docs/README.md) for other topics and
[troubleshooting](docs/troubleshooting.md) when the owning component is unclear.

## Domain invariants and pitfalls

- `MATCH_RECOGNIZE` follows the table reference and precedes `WHERE`.
- Read aggregate state and symbol evaluation separately in plans. `Registers`
  and `Accumulator` name aggregate backends. `Incremental` names a local
  symbol evaluation route.
- Physical planning must prune structural impossibilities even when optional
  pruning is disabled.
- Alternation order matters. Pruning a subset branch is safe only when it appears
  after the superset branch.
- DataFusion renders alternations as `A|B`. Match the emitted plan when checking
  `.slt` expectations.

## Build, test, and golden commands

Use release `cargo mt` for `bench`, `explain`, `fuzz`, and `run` (debug
`cargo mtd` for quick tool iteration or `bench --list`). Use `cargo sqltest`
for SQL logic tests and golden expectations. Run
`ci/scripts/fuzz_differential.sh` with release `matchtool`.

Choose the smallest check that can distinguish the intended behavior from a
plausible regression. Use `.slt` for SQL-visible rows or errors, EXPLAIN or
route tests for planner choices, and controlled Rust tests for state lifetimes.

| Changed area | Focused check |
| --- | --- |
| Pattern syntax / NFA compilation | `cargo test -p datafusion-match-recognize --lib core::` / `cargo test -p datafusion-match-recognize --lib nfa::` |
| SQL snapshots / results / EXPLAIN | `cargo sqltest .srt` / `cargo sqltest execution` / `cargo sqltest explain` |
| Metadata and navigation | `cargo sqltest execution/synthetic/clause/metadata_navigation` / `cargo test -p match-recognize-testing-e2e --test e2e navigation_confidence::` |
| Evaluator and aggregate-backend selection | `cargo test -p match-recognize-testing-e2e --test e2e route_confidence:: temporal_route_confidence:: fixed_binary_route_confidence:: aggregate_tier_confidence::` |
| Streaming / strategy selection | `cargo test -p datafusion-match-recognize --lib execution::` / `cargo test -p match-recognize-testing-e2e --test e2e execution_strategy_confidence::` |
| Realistic workloads, skew, memory, concurrency | `cargo test -p match-recognize-testing-e2e --test e2e upstream_count_ordering:: workload_regressions::` |
| Changes spanning direct predicates and register state | `cargo test -p datafusion-match-recognize --all-features` |
| Cross-engine compatibility (Trino / DuckDB) | `cargo sqltest --trino compatibility benchmarks` / `cargo sqltest --duckdb compatibility benchmarks` |
| Physical-plan protobuf codecs / distributed E2E | `cargo test -p datafusion-hash-grouped-order --features proto --test proto_roundtrip` / `cargo test -p datafusion-match-recognize --features proto --test proto_roundtrip` / `cargo test -p match-recognize-testing-e2e --test e2e distributed_e2e::` |
| Markdown and local links | `lychee '**/*.md'` |

Use `cargo sqltest <path>` on one file or the narrowest directory under
`match-recognize-testing-e2e/test_files/`. For intentional expectation updates,
use `cargo sqltest --complete <path>` (`sqltests` enforces narrow explicit-path
preflight, runner selection, and include-closure validation), review the
generated diff including shared includes, and recheck without `--complete`.

See the [validation table](CONTRIBUTING.md#validate-the-change) for Markdown,
workspace compilation, and broader local CI checks. For performance changes,
compare plans and work counts alongside latency; follow the
[benchmarking guide](docs/workflows/benchmarking.md).

## Working on a change

Keep designs simple (KISS): reuse existing chunk boundaries, resumable cursors,
and Arrow/DataFusion primitives; keep memory accounting at standard
`MemoryReservation` (`try_grow` / `shrink` / `free`) granularity; and never
trade away streaming, SQL error timing, cooperative yielding, or memory-limit
safety for speed. Follow [design defaults](CONTRIBUTING.md#design-defaults) and
[review principles](CONTRIBUTING.md#review-changes), and explain departures
when they affect compatibility or maintenance. Add a mandatory workflow step
only when the task calls for a policy change.

Keep subtle correctness requirements beside the code and update affected
documentation (README, Rustdoc, comments) with the change. Use only public
standards, official vendor documentation, current code, and repository tests as
sources; keep private licensed SQL specification material out of public
documentation, generated docs, code comments, and commit messages.

Before handing off, review the diff for scope and report the checks actually run
and any important behavior still unverified.
