# Integrate with a DataFusion application

Add the extension to an existing Rust application after the checked repository
example runs. The application must use the same DataFusion source and revision
as the extension; matching version numbers from different Cargo sources still
produce incompatible Rust types.

## Pin compatible dependencies

The current checkout depends on the official Apache DataFusion `56.0.0` release
from crates.io (using registry Arrow `60.2.0`, accessed through
`datafusion::arrow`).

DataFusion `56.0.0` validates sort pushdown against the matcher's input and output
ordering requirements, so compatible sorts can be shared. It also preserves
required sorts over generated match values and above parallel merges.
[Sort pushdown #26118](https://github.com/apache/datafusion/pull/26118) ·
[Fetched merge ordering #27331](https://github.com/apache/datafusion/pull/27331) ·
[Matcher contract](planning/README.md#matcher-sort-pushdown)

Add the published extension from crates.io alongside the matching DataFusion
release:

```toml
[dependencies]
datafusion = { version = "56.0.0", default-features = false }
datafusion-match-recognize = "0.56.1"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

Commit the application's `Cargo.lock` and use `--locked` for reproducible builds.
When updating dependencies, check for duplicate DataFusion or Arrow core types:

```bash
cargo tree --locked -i datafusion
cargo tree --locked -i arrow-array
cargo tree --locked -d
```

Arrow `Union` data is unsupported, including nested and encoded forms, pending
[upstream issue #11598](https://github.com/apache/arrow-rs/issues/11598).
The [SQL reference](sql/reference.md#arrow-union-data) defines this restriction
for all planning entry points. Ordinary SQL `UNION` remains available.

To develop against a local checkout or test an unreleased Git revision, replace
the `datafusion-match-recognize` entry and read the documentation from that same
revision:

```toml
# Local checkout
datafusion-match-recognize = { path = "../datafusion-match-recognize/match-recognize" }

# Or a specific Git commit
datafusion-match-recognize = { git = "https://github.com/datafusion-contrib/datafusion-match-recognize", rev = "<commit-sha>" }
```

The repository [status table](../README.md#status) records the current DataFusion
and Rust baselines and package availability.

## Choose SQL and plan exchange features

`datafusion-match-recognize` enables `sql` by default, which adds DataFusion
SQL support and the relation planner for `MATCH_RECOGNIZE`. Disable default
features when your application constructs plans without SQL, and include
`features = ["sql"]` if it also accepts SQL text.

Enable `proto` to serialize and deserialize `MATCH_RECOGNIZE` and
`HashGroupedOrderExec` physical plans via DataFusion's `ProtoDecoderRegistry`
(for example with a distributed planner). Like `datafusion-proto`, the codecs
follow a **trusted-encoder** model for internal coordinator-to-worker plan
transport rather than an adversarial untrusted-input boundary. They use
pure-Rust `prost` envelopes over DataFusion's protobuf types (with crate-private
JSON IR specs for complex matcher state) and do not require `protoc`, extra
crates beyond DataFusion's own dependencies, or SQL parser dependencies.

Enable `substrait` independently to exchange plans using the package's
Substrait extension. Its pinned upstream dependency enables DataFusion SQL
transitively, while the crate's relation planner still requires `sql`.
With both `sql` and `substrait` disabled, the dependency graph has no SQL parser.
[Cargo features](../match-recognize/README.md#cargo-features)

## Install the extension once

Create the builder that your application needs, then pass it to
`new_match_recognize_context`:

```rust
use datafusion::execution::SessionStateBuilder;
use datafusion_match_recognize::new_match_recognize_context;

let builder = SessionStateBuilder::new().with_default_features();
let ctx = new_match_recognize_context(builder)?;
```

The installer builds a new `SessionContext`; it does not modify an existing
context in place. Use the returned context for table registration, planning,
and execution. It preserves the supplied configuration and other builder
fields, but it does not add DataFusion's default features itself.

Install the extension once while constructing the session. Repeated
installation replaces its named functions but adds duplicate optimizer rules
and, when SQL support is enabled, duplicate relation planners.

The complete checked application remains
[`quickstart.rs`](../match-recognize/examples/quickstart.rs). The
[`new_match_recognize_context` installer Rustdoc](../match-recognize/src/lib.rs)
is the authority for registration order, replaced function names, and errors.

## Preserve existing session state

Choose the builder constructor that matches the state your application already
has:

| Existing value | Builder |
| --- | --- |
| `SessionConfig` | `SessionStateBuilder::new().with_default_features().with_config(config)` |
| `SessionState` | `SessionStateBuilder::new_from_existing(state)` |
| `SessionContext` | `SessionStateBuilder::new_from_existing(ctx.state())` |

Insert `MatchRecognizeConfig::default()` into `SessionConfig` before creating
the builder when the application needs custom matcher options or SQL
`SET match_recognize.*` commands. Defaults require no explicit configuration.

The convenience installer replaces a query planner already configured on the
builder. Applications with a custom planner must compose the physical extension
planner and use the preserving installation path. The compiled
`advanced::query_planner_with_extensions` example in
[`match-recognize/src/lib.rs`](../match-recognize/src/lib.rs) shows the complete
sequence. The advanced hooks are unstable, must each be called once, and do not
roll back earlier registrations when a later registration fails.

The normal installer and `advanced::configure_builder` append the extension's
physical optimizer rule. When preserving a custom query planner, also append
`advanced::physical_optimizer_rule()` with the builder's
`with_physical_optimizer_rule` method, as in that example.

## Run with a distributed planner

Enable the optional `proto` feature (`features = ["sql", "proto"]`, or
`features = ["proto"]` without SQL) to exchange physical plans across workers
using DataFusion's `ProtoDecoderRegistry`:

- **Coordinator setup:** call `advanced::configure_builder(builder)` *before*
  attaching any outer query-planner wrapper (such as `datafusion-distributed`'s
  `.with_distributed_planner()`), because `configure_builder` replaces the
  builder's query planner. Propagate `MatchRecognizeConfig` as a session
  `ConfigExtension` if your runtime forwards extensions to workers, build the
  state, call `advanced::register_state(&mut state)?` (which also registers all
  `MATCH_RECOGNIZE` and `HashGroupedOrderExec` protobuf decoders), construct
  the `SessionContext`, and call `advanced::register_optimizer_rules(&ctx)`.
- **Worker setup:** on execution-only workers that decode and execute physical
  plans without parsing SQL, restore any propagated `MatchRecognizeConfig` on
  the builder, build `SessionState`, and call
  `advanced::register_worker_state(&mut state)?`. It preserves any already
  installed `MatchRecognizeConfig` (inserting defaults only when absent),
  registers all protobuf decoders, and registers the extension's scalar,
  window, and aggregate functions. If workers enforce stricter local
  `limits.*` caps than coordinators, re-apply those caps after restoring
  coordinator headers.
- **Custom decoder registration:** callers managing `SessionConfig` directly
  can register only the protobuf decoders via `proto::register_session_proto`
  or `proto::register_proto` in
  [`match-recognize/src/proto/mod.rs`](../match-recognize/src/proto/mod.rs).
- **Single-partition and unshuffled leaf guard (`datafusion-distributed`):**
  when a leaf scan has 1 partition (for example, a single Parquet file with
  multiple row groups), DataFusion's local `EnforceDistribution` omits
  `CoalescePartitionsExec` / `RepartitionExec(Hash)` beneath operators that
  require `SinglePartition` (unpartitioned `MatchRecognizePatternExec`,
  `HaloChunkExec`, `HaloFinalizeExec`) or `KeyPartitioned`. Likewise, when
  `LimitPushdown` absorbs a global `LIMIT` into a 1-partition operator
  (`fetch().is_some()`), no outer `GlobalLimitExec` or
  `CoalescePartitionsExec(fetch)` remains to cap rows across tasks. Pin such
  stages to one task with a `DesiredTaskCountHandler` (carving out broadcast
  build children — `BroadcastExec`, `NetworkBroadcastExec`, or a fetch-free
  `CoalescePartitionsExec` directly wrapping one — so broadcast joins keep
  multi-task parallelism and remain compatible with multi-task probe stages):

  ```rust
  use datafusion::physical_expr::Partitioning;
  use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
  use datafusion::physical_plan::{Distribution, ExecutionPlan, ExecutionPlanProperties};
  use datafusion_distributed::{
      BroadcastExec, DesiredTaskCountEvent, DesiredTaskCountEventResponse,
      NetworkBroadcastExec,
  };

  fn is_broadcast_child(child: &dyn ExecutionPlan) -> bool {
      if child.is::<BroadcastExec>() || child.is::<NetworkBroadcastExec>() {
          return true;
      }
      child
          .downcast_ref::<CoalescePartitionsExec>()
          .is_some_and(|coalesce| {
              coalesce.fetch().is_none()
                  && (coalesce.input().is::<BroadcastExec>()
                      || coalesce.input().is::<NetworkBroadcastExec>())
          })
  }

  fn distribution_task_count_guard(
      ev: DesiredTaskCountEvent<'_>,
  ) -> Option<datafusion::error::Result<DesiredTaskCountEventResponse>> {
      let reqs = ev.plan.input_distribution_requirements();
      let needs_single_task = reqs
          .per_child_distributions()
          .zip(ev.plan.children())
          .any(|(dist, child)| match dist {
              Distribution::SinglePartition => !is_broadcast_child(child.as_ref()),
              Distribution::KeyPartitioned(_) => {
                  !matches!(child.output_partitioning(), Partitioning::Hash(_, _))
              }
              Distribution::UnspecifiedDistribution => false,
              #[allow(deprecated)]
              Distribution::HashPartitioned(_) => {
                  !matches!(child.output_partitioning(), Partitioning::Hash(_, _))
              }
          });
      let absorbs_global_limit = ev.plan.fetch().is_some()
          && ev.plan.output_partitioning().partition_count() <= 1;
      (needs_single_task || absorbs_global_limit)
          .then(|| Ok(DesiredTaskCountEventResponse::exactly_one()))
  }
  ```

  Attach it on the coordinator builder via
  `.with_distributed_desired_task_count_handler(distribution_task_count_guard)`.

### Upstream `datafusion-distributed` follow-ups

This extension keeps distributed task sizing out of `match-recognize` (no
duplicated cluster-size config knob and no consumer-side `unbounded()` fan-out
hack). With the correctness guard above, all `MATCH_RECOGNIZE` and Halo queries
produce exact single-node results on `datafusion-distributed` `6.0.0`, while
leaving the following small upstream `datafusion-distributed` improvements to
remove the guard and unlock full multi-worker Halo sizing natively:

1. **Enforce `ExecutionPlan::input_distribution_requirements()` and absorbed
   `fetch()` in `inject_network_boundaries` (correctness — removes the guard).**
   - *Current gap:* `inject_network_boundaries` checks concrete built-in nodes
     (`CoalescePartitionsExec`, `SortPreservingMergeExec`, specific join modes)
     rather than DataFusion's generic distribution and fetch traits. When a
     single-file multi-row-group Parquet scan has 1 local partition, DataFusion
     omits local shuffles/coalesces beneath `SinglePartition` or
     `KeyPartitioned` operators and lets `LimitPushdown` absorb a global
     `LIMIT` into a 1-partition `MatchRecognizePatternExec`; `datafusion-distributed`
     then scales that leaf stage across multiple workers without shuffling or
     capping rows across tasks.
   - *Upstream change:* Constrain any node requiring `Distribution::SinglePartition`
     (excluding broadcast build children: `BroadcastExec`, `NetworkBroadcastExec`,
     or a fetch-free `CoalescePartitionsExec` directly wrapping one), requiring
     `KeyPartitioned`/`HashPartitioned` over a non-`Hash` child, or reporting
     `fetch().is_some()` with `output_partitioning().partition_count() <= 1` to
     `TaskCountAnnotation::exact(1, inherited_soft)`. This removes
     `distribution_task_count_guard` for all DataFusion extension operators.

2. **Preserve `TaskCountAnnotation::exact(1, soft)` across `NetworkShuffleExec`
   and expose cluster/stats context on `DesiredTaskCountEvent` (proportional
   unpartitioned Halo fan-out).**
   - *Current gap:* `CardinalityBasedNetworkBoundaryBuilder` clamps
     `producer_soft_count = tc.soft.min(input_stage.tasks as f64)`. When a
     single-task producer such as unpartitioned `HaloChunkExec` feeds a
     `RepartitionExec(Hash)` shuffle, `input_stage.tasks == 1` collapses
     `producer_soft_count` to `<= 1.0` even if the producer supplied a higher
     `soft` estimate. As a result, `prepare_network_boundaries` elides the
     1-to-1 shuffle and runs unpartitioned Halo on one worker (correct, using
     that worker's local `target_partitions` cores, but not fanned out across
     workers). Working around this by returning `unbounded()` on the consumer
     stage over-allocates idle tasks on large clusters when only a few chunks
     exist, and `DesiredTaskCountEvent` currently exposes only `&SessionConfig`
     (neither `max_tasks` nor a `StatisticsRegistry`).
   - *Upstream change:* Do not clamp `tc.soft` down to `input_stage.tasks` when
     propagating a `TaskCountAnnotation::exact(1, soft)` through
     `NetworkShuffleExec` (matching `TaskCountAnnotation::exact`'s documented
     purpose for `soft`), and pass `max_tasks` (plus optional statistics
     context) on `DesiredTaskCountEvent`. A chunking producer can then request
     proportional downstream tasks (`estimated_chunks / target_partitions`).

3. **Interior-node post-task-count rewrite hook or cluster-parallelism
   visibility before local planning (adaptive Halo `core_rows` sizing without
   a duplicate config knob).**
   - *Current gap:* `MatchRecognizeQueryPlanner` runs before
     `DistributedQueryPlanner` and has no dependency on `datafusion-distributed`,
     so it cannot observe `WorkerResolver::get_urls()` or
     `DistributedConfig::max_tasks_per_stage`. Meanwhile,
     `ScaleUpLeafNodeHandler` fires only on leaf nodes
     (`plan.children().is_empty()`). Because local planning only sees local
     `target_partitions`, Halo uses `parallel_no_partition_min_rows_per_task`
     directly instead of shrinking `core_rows` for larger clusters (and
     multi-file pre-sorted inputs with `file_count > target_partitions` drop
     `output_ordering` during local file-group packing before distributed
     splitting).
   - *Upstream change:* Provide either a stage/interior-node rewrite hook once
     the stage's resolved task count (or downstream consumer task count) is
     known, or expose effective cluster parallelism to inner planners so
     operators like `HaloChunkExec` can size `core_rows` from actual worker
     slots rather than a stale user-configured knob.

4. **Extensible operator complexity hook for `dynamic_task_count` (accurate
   CPU-weighted sizing for stateful matching).**
   - *Current gap:* In static mode, leaf task counts depend solely on compressed
     file bytes (`file_scan_config_bytes_per_partition`, default 16 MiB), which
     packs millions of narrow rows into one partition for CPU-heavy NFA
     matching. In dynamic mode (`dynamic_task_count = true`), `complexity_cpu`
     and `complexity_memory` dispatch over a closed list of built-in DataFusion
     operators and fall back to `Linear(AllOutputColumns)` for extension nodes,
     under-estimating selective `MatchRecognizePatternExec` stages (for
     example, 1M input rows producing 20 output rows).
   - *Upstream change:* Add a custom operator complexity/cost handler following
     `datafusion-distributed`'s existing `EventHandlerChain` pattern so
     extension operators can report input-proportional CPU and memory cost.

## Diagnose integration failures

Use the symptom to choose the first check:

| Symptom | Check |
| --- | --- |
| Cargo reports incompatible DataFusion types | Run `cargo tree -i datafusion` and confirm a single DataFusion `56` crates.io release is in use. |
| Cargo reports incompatible Arrow arrays or schemas | Run `cargo tree -i arrow-array` and `cargo tree -d`; use compatible registry versions without duplicate Arrow core types. |
| Planning rejects an Arrow Union type | Use input and expression types without Arrow `Union`, including nested or encoded Union values. See the [type restriction](sql/reference.md#arrow-union-data) and [upstream issue #11598](https://github.com/apache/arrow-rs/issues/11598). |
| Parsing stops at `MATCH_RECOGNIZE` | Place the clause after a named table, view, or CTE, before `WHERE`. A parenthesized derived-table input does not parse. Use the `generic`, `oracle`, or `snowflake` dialect. |
| Planning reports `Unsupported ast node ... in create_relation` | Confirm that the crate's `sql` feature is enabled and its relation planner is installed in the context used for the query. |
| Physical planning does not recognize the match node | Run the query on the returned context; custom planners must include the extension planner. |
| Results change with partitions or batches | Give every partition a deterministic match order by adding stable `ORDER BY` tie-breakers. |
| Host functions change or planner rules repeat | Review name collisions and confirm that installation happens once. |

Inspect a configured query through the same context:

```rust
let explain_sql = format!("EXPLAIN {query}");
ctx.sql(&explain_sql).await?.show().await?;
```

A planned query contains `MatchRecognizePatternExec` in its physical plan.
`EXPLAIN ANALYZE` executes the query and adds runtime observations. The
[plan-reading guide](explain.md) explains the matcher-specific plan, and the
[troubleshooting guide](troubleshooting.md) connects failures to the relevant
stage.
