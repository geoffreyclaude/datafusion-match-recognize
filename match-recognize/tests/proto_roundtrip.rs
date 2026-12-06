// Licensed under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.
//
// This product includes software developed at Datadog (https://www.datadoghq.com/) Copyright 2025-Present Datadog, Inc.

#![cfg(all(feature = "proto", feature = "sql"))]

use std::sync::Arc;

use datafusion::arrow::array::{Array, Float64Array, Int64Array, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::common::config::ConfigOptions;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, internal_err};
use datafusion::datasource::MemTable;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::{SessionStateBuilder, TaskContext};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_optimizer::ensure_requirements::EnsureRequirements;
use datafusion::physical_optimizer::sanity_checker::check_plan_tree_sanity;
use datafusion::physical_plan::execution_plan::{
    ChildrenPropertiesMode, ReplaceChildrenOptions, reset_plan_states,
};
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
use datafusion::physical_plan::windows::{BoundedWindowAggExec, WindowAggExec};
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, Partitioning, collect, displayable,
    execute_stream,
};
use datafusion::prelude::{SessionConfig, SessionContext, col};
use datafusion_match_recognize::{
    MatchRecognizeConfig, advanced, new_match_recognize_context,
};
use datafusion_proto::bytes::{
    physical_plan_from_bytes_with_proto_converter,
    physical_plan_to_bytes_with_proto_converter,
};
use datafusion_proto::physical_plan::{
    DeduplicatingProtoConverter, DefaultPhysicalExtensionCodec,
    DefaultPhysicalProtoConverter, PhysicalProtoConverterExtension,
};
use futures::StreamExt;

fn build_sql_ctx(
    mr_config: MatchRecognizeConfig,
    target_partitions: usize,
) -> Result<SessionContext> {
    let mut config = SessionConfig::new().with_target_partitions(target_partitions);
    config.options_mut().extensions.insert(mr_config);
    new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(config),
    )
}

fn build_worker_task_ctx(
    mr_config: MatchRecognizeConfig,
    target_partitions: usize,
) -> Result<Arc<TaskContext>> {
    let mut config = SessionConfig::new().with_target_partitions(target_partitions);
    config.options_mut().extensions.insert(mr_config);
    let mut state = SessionStateBuilder::new()
        .with_default_features()
        .with_config(config)
        .build();
    advanced::register_worker_state(&mut state)?;
    Ok(state.task_ctx())
}

fn register_tables(ctx: &SessionContext, series_rows: usize) -> Result<()> {
    // 1. events: 4 partitions * 2 keys * 8 rows (multi-partition operators engage).
    let events_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, true),
        Field::new("tag", DataType::Utf8, true),
    ]));
    let template = [
        (1, Some(10), Some("start")),
        (2, Some(25), Some("up_err")),
        (3, Some(40), Some("peak")),
        (4, Some(30), Some("down_warn")),
        (5, Some(15), Some("dip")),
        (6, Some(35), Some("rise_err")),
        (7, Some(50), Some("top")),
        (8, None, None),
    ];
    let event_parts = (0..4_i64)
        .map(|part| {
            let rows: Vec<_> = (0..2_i64)
                .flat_map(|off| {
                    let k = part * 2 + off + 1;
                    template
                        .into_iter()
                        .map(move |(ts, v, tag)| (k, ts, v.map(|v| v + k), tag))
                })
                .collect();
            Ok(vec![RecordBatch::try_new(
                Arc::clone(&events_schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))),
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1))),
                    Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.2))),
                    Arc::new(StringArray::from_iter(rows.iter().map(|r| r.3))),
                ],
            )?])
        })
        .collect::<Result<Vec<_>>>()?;
    ctx.register_table(
        "events",
        Arc::new(MemTable::try_new(events_schema, event_parts)?),
    )?;

    // 2. series + sorted_series (for unpartitioned/keyed Halo).
    let series_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let vals: Vec<i64> = (0..series_rows).map(|i| [5, 20, 30, 2][i % 4]).collect();
    let series_batch = RecordBatch::try_new(
        Arc::clone(&series_schema),
        vec![
            Arc::new(Int64Array::from_iter_values(1..=series_rows as i64)),
            Arc::new(Int64Array::from(vals)),
        ],
    )?;
    ctx.register_table(
        "series",
        Arc::new(MemTable::try_new(
            Arc::clone(&series_schema),
            vec![vec![series_batch.clone()]],
        )?),
    )?;
    ctx.register_table(
        "sorted_series",
        Arc::new(
            MemTable::try_new(series_schema, vec![vec![series_batch]])?
                .with_sort_order(vec![vec![col("ts").sort(true, false)]]),
        ),
    )?;

    // 3. float_events: -0.0/+0.0, two distinct NaN payloads, NULL.
    let float_schema = Arc::new(Schema::new(vec![
        Field::new("fk", DataType::Float64, true),
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let nan1 = f64::from_bits(0x7ff8_0000_0000_0001);
    let nan2 = f64::from_bits(0xfff8_0000_0000_0002);
    let float_batch = RecordBatch::try_new(
        Arc::clone(&float_schema),
        vec![
            Arc::new(Float64Array::from(vec![
                Some(-0.0),
                Some(0.0),
                Some(-0.0),
                Some(nan1),
                Some(nan2),
                Some(nan1),
                None,
                None,
                None,
                Some(1.5),
                Some(1.5),
            ])),
            Arc::new(Int64Array::from(vec![1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2])),
            Arc::new(Int64Array::from(vec![
                10, 20, 30, 10, 25, 35, 5, 15, 25, 10, 40,
            ])),
        ],
    )?;
    ctx.register_table(
        "float_events",
        Arc::new(MemTable::try_new(float_schema, vec![vec![float_batch]])?),
    )?;
    Ok(())
}

fn round_trip_with(
    plan: Arc<dyn ExecutionPlan>,
    ctx: &TaskContext,
    converter: &dyn PhysicalProtoConverterExtension,
) -> Result<Arc<dyn ExecutionPlan>> {
    let codec = DefaultPhysicalExtensionCodec {};
    let bytes = physical_plan_to_bytes_with_proto_converter(plan, &codec, converter)?;
    physical_plan_from_bytes_with_proto_converter(&bytes, ctx, &codec, converter)
}

fn normalize_batches(batches: &[RecordBatch], sort_rows: bool) -> Result<Vec<String>> {
    let mut lines: Vec<String> = pretty_format_batches(batches)?
        .to_string()
        .lines()
        .map(ToString::to_string)
        .collect();
    if sort_rows && lines.len() > 4 {
        let end = lines.len() - 1;
        lines[3..end].sort();
    }
    Ok(lines)
}

fn is_filtered_window_wrapper(node: &dyn ExecutionPlan) -> bool {
    matches!(node.name(), "BoundedWindowAggExec" | "WindowAggExec")
        && !node.is::<BoundedWindowAggExec>()
        && !node.is::<WindowAggExec>()
}

fn is_custom_operator(node: &dyn ExecutionPlan) -> bool {
    matches!(
        node.name(),
        "MatchRecognizePatternExec"
            | "HashGroupedOrderExec"
            | "StreamingMatchWindowExec"
            | "HaloChunkExec"
            | "HaloFinalizeExec"
            | "MatchRecognizeBufferExec"
    ) || is_filtered_window_wrapper(node)
}

fn partitioning_signature(p: &Partitioning) -> String {
    match p {
        Partitioning::RoundRobinBatch(n) => format!("RoundRobin({n})"),
        Partitioning::Hash(exprs, n) => {
            let keys: Vec<_> = exprs.iter().map(ToString::to_string).collect();
            format!("Hash([{}], {n})", keys.join(", "))
        }
        Partitioning::UnknownPartitioning(n) => format!("Unknown({n})"),
        Partitioning::Range(r) => format!("Range({})", r.partition_count()),
    }
}

fn assert_tree_property_parity(
    orig: &Arc<dyn ExecutionPlan>,
    decoded: &Arc<dyn ExecutionPlan>,
    context: &str,
) {
    assert_eq!(orig.name(), decoded.name(), "{context}: operator name");
    let tag = format!("{context}/{}", orig.name());
    assert_eq!(orig.schema(), decoded.schema(), "{tag}: schema");
    assert_eq!(orig.fetch(), decoded.fetch(), "{tag}: fetch");
    assert_eq!(
        orig.boundedness(),
        decoded.boundedness(),
        "{tag}: boundedness"
    );
    assert_eq!(
        orig.pipeline_behavior(),
        decoded.pipeline_behavior(),
        "{tag}: emission_type"
    );
    assert_eq!(
        partitioning_signature(orig.output_partitioning()),
        partitioning_signature(decoded.output_partitioning()),
        "{tag}: output_partitioning"
    );
    let fmt_ord = |ord: Option<&datafusion::physical_expr::LexOrdering>| {
        ord.map(|lex| lex.iter().map(ToString::to_string).collect::<Vec<_>>())
    };
    assert_eq!(
        fmt_ord(orig.output_ordering()),
        fmt_ord(decoded.output_ordering()),
        "{tag}: output_ordering"
    );
    let fmt_dist = |p: &Arc<dyn ExecutionPlan>| {
        p.input_distribution_requirements()
            .into_per_child()
            .into_iter()
            .map(|d| format!("{d}"))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        fmt_dist(orig),
        fmt_dist(decoded),
        "{tag}: required_input_distribution"
    );
    let fmt_req_ord = |p: &Arc<dyn ExecutionPlan>| {
        p.required_input_ordering()
            .into_iter()
            .map(|o| o.map(|r| format!("{r:?}")))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        fmt_req_ord(orig),
        fmt_req_ord(decoded),
        "{tag}: required_input_ordering"
    );
    assert_eq!(
        orig.maintains_input_order(),
        decoded.maintains_input_order(),
        "{tag}: maintains_input_order"
    );
    assert_eq!(
        orig.benefits_from_input_partitioning(),
        decoded.benefits_from_input_partitioning(),
        "{tag}: benefits_from_input_partitioning"
    );
    assert_eq!(
        std::mem::discriminant(&orig.cardinality_effect()),
        std::mem::discriminant(&decoded.cardinality_effect()),
        "{tag}: cardinality_effect"
    );
    assert_eq!(
        orig.limit_behavior(),
        decoded.limit_behavior(),
        "{tag}: limit_behavior"
    );
    let orig_children = orig.children();
    let dec_children = decoded.children();
    assert_eq!(
        orig_children.len(),
        dec_children.len(),
        "{tag}: children.len()"
    );
    for (oc, dc) in orig_children.into_iter().zip(dec_children) {
        assert_tree_property_parity(oc, dc, context);
    }
}

fn build_tracked_worker_ctx(
    base: &TaskContext,
) -> Result<(Arc<TaskContext>, Arc<GreedyMemoryPool>)> {
    let pool = Arc::new(GreedyMemoryPool::new(256 * 1024 * 1024));
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::clone(&pool) as Arc<dyn MemoryPool>)
        .build_arc()?;
    let mut state = SessionStateBuilder::new()
        .with_default_features()
        .with_config(base.session_config().clone())
        .with_runtime_env(runtime)
        .build();
    advanced::register_worker_state(&mut state)?;
    Ok((state.task_ctx(), pool))
}

async fn assert_pool_drained(pool: &GreedyMemoryPool, context: &str) {
    // Allow background tasks spawned by RepartitionExec/CoalescePartitionsExec to
    // observe dropped receivers before checking final reservation accounting.
    for _ in 0..32 {
        if pool.reserved() == 0 {
            return;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(
        pool.reserved(),
        0,
        "{context}: MemoryPool leaked {} bytes",
        pool.reserved()
    );
}

async fn assert_plan_invariants(
    plan: &Arc<dyn ExecutionPlan>,
    worker_ctx: &Arc<TaskContext>,
    expected_batches: &[RecordBatch],
    expected: &[String],
    sort_rows: bool,
    sql: &str,
) -> Result<()> {
    // 1. Child/requirements arity, with_new_children round-trip & wrong-arity Err, SanityCheckPlan.
    let stats_ctx = StatisticsContext::new();
    plan.apply(|node| {
        let children: Vec<_> = node.children().into_iter().cloned().collect();
        let n = children.len();
        let name = node.name();
        assert_eq!(
            node.input_distribution_requirements()
                .into_per_child()
                .len(),
            n,
            "{name}: input_distribution_requirements arity\n{sql}"
        );
        assert_eq!(
            node.required_input_ordering().len(),
            n,
            "{name}: required_input_ordering arity\n{sql}"
        );
        assert_eq!(
            node.maintains_input_order().len(),
            n,
            "{name}: maintains_input_order arity\n{sql}"
        );
        assert_eq!(
            node.benefits_from_input_partitioning().len(),
            n,
            "{name}: benefits_from_input_partitioning arity\n{sql}"
        );
        let recompute = ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
        let rebuilt = Arc::clone(node).replace_children(children.clone(), recompute)?;
        assert_eq!(rebuilt.schema(), node.schema(), "{name}: rebuilt schema");
        assert_eq!(
            rebuilt.output_partitioning().partition_count(),
            node.output_partitioning().partition_count(),
            "{name}: rebuilt partition_count"
        );
        if is_custom_operator(node.as_ref()) {
            if Arc::clone(node).replace_children(vec![], recompute).is_ok() {
                return internal_err!(
                    "{name} accepted 0 children (expected {n}) for:\n{sql}"
                );
            }
            if n == 1 {
                let extra = vec![Arc::clone(&children[0]), Arc::clone(&children[0])];
                if Arc::clone(node).replace_children(extra, recompute).is_ok() {
                    return internal_err!(
                        "{name} accepted 2 children (expected 1) for:\n{sql}"
                    );
                }
            }
        }

        // 3. Global & per-partition statistics width; with_fetch(0/1/None) & OOB execute.
        let expected_cols = node.schema().fields().len();
        let global = stats_ctx.compute_arc(node, &StatisticsArgs::new())?;
        assert_eq!(
            global.column_statistics.len(),
            expected_cols,
            "{name}: global statistics width"
        );
        let n_parts = node.output_partitioning().partition_count();
        for p in 0..n_parts {
            let part = stats_ctx
                .compute_arc(node, &StatisticsArgs::new().with_partition(Some(p)))?;
            assert_eq!(
                part.column_statistics.len(),
                expected_cols,
                "{name}: partition {p} statistics width"
            );
        }
        if is_custom_operator(node.as_ref())
            && let Some(zero) = node.with_fetch(Some(0))
        {
            assert_eq!(zero.fetch(), Some(0), "{name}: fetch=Some(0)");
            let z_stats = stats_ctx.compute_arc(&zero, &StatisticsArgs::new())?;
            assert_eq!(
                z_stats.num_rows,
                Precision::Exact(0),
                "{name}: fetch=0 num_rows must be Exact(0)"
            );
            assert_eq!(
                z_stats.total_byte_size,
                Precision::Exact(0),
                "{name}: fetch=0 total_byte_size must be Exact(0)"
            );
            assert_eq!(
                z_stats.column_statistics.len(),
                expected_cols,
                "{name}: fetch=0 stats width"
            );
            let z_parts = zero.output_partitioning().partition_count();
            assert!(
                zero.execute(z_parts, Arc::clone(worker_ctx)).is_err(),
                "{name}: fetch=0 must reject OOB partition {z_parts}"
            );
            let one = zero.with_fetch(Some(1)).expect("with_fetch(Some(1))");
            assert_eq!(one.fetch(), Some(1), "{name}: fetch=Some(1)");
            let cleared = one.with_fetch(None).expect("with_fetch(None)");
            assert_eq!(cleared.fetch(), None, "{name}: fetch=None");
            let baseline = node.with_fetch(None).expect("baseline with_fetch(None)");
            assert_eq!(
                cleared.boundedness(),
                baseline.boundedness(),
                "{name}: 0 -> 1 -> None boundedness restoration"
            );
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let default_cfg = ConfigOptions::default();
    check_plan_tree_sanity(plan, &default_cfg.optimizer)?;

    // 2. Re-running EnsureRequirements (target_partitions = 4) preserves sanity & row multiset
    //    (root SortPreservingMergeExec may be dropped without OutputRequirementExec, so compare sorted rows).
    let mut cfg4 = ConfigOptions::default();
    cfg4.execution.target_partitions = 4;
    let reopt = EnsureRequirements::new()
        .optimize(reset_plan_states(Arc::clone(plan))?, &cfg4)?;
    check_plan_tree_sanity(&reopt, &cfg4.optimizer)?;
    let reopt_actual =
        normalize_batches(&collect(reopt, Arc::clone(worker_ctx)).await?, true)?;
    let expected_sorted = normalize_batches(expected_batches, true)?;
    assert_eq!(
        reopt_actual, expected_sorted,
        "EnsureRequirements(tp=4) output mismatch:\n{sql}"
    );

    // 5. Tracked MemoryPool reserved() == 0 after full drain and after early mid-stream drop.
    let (mem_ctx, pool) = build_tracked_worker_ctx(worker_ctx.as_ref())?;
    let drained =
        collect(reset_plan_states(Arc::clone(plan))?, Arc::clone(&mem_ctx)).await?;
    assert_eq!(
        normalize_batches(&drained, sort_rows)?,
        expected,
        "tracked-pool output mismatch:\n{sql}"
    );
    assert_pool_drained(&pool, &format!("full drain:\n{sql}")).await;

    let mut stream = execute_stream(reset_plan_states(Arc::clone(plan))?, mem_ctx)?;
    let _ = stream.next().await;
    drop(stream);
    assert_pool_drained(&pool, &format!("mid-stream drop:\n{sql}")).await;
    Ok(())
}

async fn assert_sql_round_trip(
    ctx: &SessionContext,
    worker_ctx: &Arc<TaskContext>,
    sql: &str,
    expected_plan_substrings: &[&str],
    sort_rows: bool,
) -> Result<()> {
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let plan_display = displayable(plan.as_ref()).indent(true).to_string();
    for needle in expected_plan_substrings {
        assert!(
            plan_display.contains(needle),
            "plan missing '{needle}' for:\n{sql}\n\nPlan:\n{plan_display}"
        );
    }

    let expected_batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
    let expected = normalize_batches(&expected_batches, sort_rows)?;
    assert_plan_invariants(
        &plan,
        worker_ctx,
        &expected_batches,
        &expected,
        sort_rows,
        sql,
    )
    .await?;

    let converters: [(&str, &dyn PhysicalProtoConverterExtension); 2] = [
        ("Default", &DefaultPhysicalProtoConverter {}),
        ("Deduplicating", &DeduplicatingProtoConverter {}),
    ];
    for (name, converter) in converters {
        let decoded = round_trip_with(Arc::clone(&plan), worker_ctx.as_ref(), converter)?;
        // 4. Full proto encode->decode property parity + invariants + execution parity.
        assert_tree_property_parity(&plan, &decoded, &format!("{name}:\n{sql}"));
        assert_plan_invariants(
            &decoded,
            worker_ctx,
            &expected_batches,
            &expected,
            sort_rows,
            &format!("{name} decoded:\n{sql}"),
        )
        .await?;
        let decoded_display = displayable(decoded.as_ref()).indent(true).to_string();
        for needle in expected_plan_substrings {
            assert!(
                decoded_display.contains(needle),
                "{name} decoded plan missing '{needle}':\n{decoded_display}"
            );
        }
        let actual = normalize_batches(
            &collect(decoded, Arc::clone(worker_ctx)).await?,
            sort_rows,
        )?;
        assert_eq!(
            actual, expected,
            "{name} output mismatch:\n{sql}\n\n{plan_display}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn core_operators_and_sql_modes_round_trip() -> Result<()> {
    let mr = MatchRecognizeConfig::default();
    let ctx = build_sql_ctx(mr.clone(), 4)?;
    let worker_ctx = build_worker_task_ctx(mr, 4)?;
    register_tables(&ctx, 40)?;

    let mr_exec: &[&str] = &["MatchRecognizePatternExec"];
    let mr_hgo: &[&str] = &["MatchRecognizePatternExec", "HashGroupedOrderExec"];
    let mr_win: &[&str] = &["MatchRecognizePatternExec", "StreamingMatchWindowExec"];
    let mr_bw: &[&str] = &["BoundedWindowAggExec:"];
    let mr_prune: &[&str] = &[
        "MatchRecognizePatternExec",
        "HashGroupedOrderExec",
        "prune=[packed_comparisons=",
    ];

    let cases: &[(&str, &str, &[&str], bool)] = &[
        // DEFINE tiers: Static, Incremental VM, Physical/Hybrid, Deferred (lookahead + ordered/distinct agg)
        (
            "static_defines",
            "SELECT k, mn, cnt, first_ts, last_val FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS cnt, FIRST(ts) AS first_ts, LAST(val) AS last_val
                 ONE ROW PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val >= 25
             ) ORDER BY k, mn",
            mr_hgo,
            false,
        ),
        (
            "incremental_vm",
            "SELECT k, mn, s_val, first_v, last_v FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, SUM(val) AS s_val, FIRST(val) AS first_v, LAST(val) AS last_v
                 ONE ROW PER MATCH PATTERN (A B+ C)
                 DEFINE B AS val > PREV(val) AND SUM(val) < 200, C AS val < LAST(B.val) AND val > FIRST(A.val)
             ) ORDER BY k, mn",
            mr_exec,
            false,
        ),
        (
            "physical_fallback_hybrid",
            "SELECT k, mn, last_tag, cnt FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, LAST(tag) AS last_tag, COUNT(*) AS cnt
                 ONE ROW PER MATCH PATTERN (A B+)
                 DEFINE A AS tag LIKE '%start%' OR char_length(coalesce(tag, '')) = 3,
                        B AS (val > PREV(val) AND tag LIKE '%err%') OR (val >= 30 AND NOT (tag LIKE '%warn%'))
             ) ORDER BY k, mn",
            mr_exec,
            false,
        ),
        (
            "deferred_next_distinct_ordered_agg",
            "SELECT k, mn, cnt, max_v FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS cnt, MAX(val) AS max_v
                 ONE ROW PER MATCH PATTERN (A B+ C)
                 DEFINE A AS val < NEXT(val),
                        B AS COUNT(DISTINCT tag) >= 1 AND array_length(ARRAY_AGG(val ORDER BY ts DESC)) >= 1,
                        C AS val < PREV(val)
             ) ORDER BY k, mn",
            mr_exec,
            false,
        ),
        // Output modes, measures, SKIP modes, reluctant quantifiers, PERMUTE
        (
            "one_row_summaries_skip_last",
            "SELECT k, mn, cls_last, min_v, max_v, avg_v, prev_v, next_v, tags_arr FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, LAST(CLASSIFIER()) AS cls_last, MIN(val) AS min_v,
                          MAX(val) AS max_v, AVG(val) AS avg_v, PREV(val, 1) AS prev_v,
                          NEXT(val, 1) AS next_v, ARRAY_AGG(tag ORDER BY ts) AS tags_arr
                 ONE ROW PER MATCH AFTER MATCH SKIP TO LAST B PATTERN (A B+?)
                 DEFINE A AS val < 25, B AS val > PREV(val)
             ) ORDER BY k, mn",
            mr_exec,
            false,
        ),
        (
            "all_rows_show_empty",
            "SELECT k, ts, mn, cls, val FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls
                 ALL ROWS PER MATCH SHOW EMPTY MATCHES AFTER MATCH SKIP PAST LAST ROW
                 PATTERN (A? B?) DEFINE A AS val < 25, B AS val >= 25
             ) ORDER BY k, ts, mn NULLS FIRST",
            mr_exec,
            false,
        ),
        (
            "all_rows_omit_empty",
            "SELECT k, ts, mn, cls, val FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls
                 ALL ROWS PER MATCH OMIT EMPTY MATCHES AFTER MATCH SKIP TO NEXT ROW
                 PATTERN (A? B?) DEFINE A AS val < 25, B AS val >= 25
             ) ORDER BY k, ts, mn NULLS FIRST",
            mr_exec,
            false,
        ),
        (
            "all_rows_with_unmatched_where",
            "SELECT k, ts, mn, cls, val FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls
                 ALL ROWS PER MATCH WITH UNMATCHED ROWS AFTER MATCH SKIP TO FIRST B
                 PATTERN (A B+) DEFINE A AS val < 25, B AS val >= 25
             ) WHERE cls IS NULL OR cls = 'B' ORDER BY k, ts, mn NULLS FIRST",
            mr_exec,
            false,
        ),
        (
            "permute_bounded_quantifier",
            "SELECT k, mn, cnt FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS cnt
                 ONE ROW PER MATCH PATTERN (PERMUTE(A, B) C{1,2}?)
                 DEFINE A AS val < 25, B AS val >= 25 AND val < 40, C AS val >= 30
             ) ORDER BY k, mn",
            mr_exec,
            false,
        ),
        // StreamingMatchWindowExec (causal + lookahead + unmatched symbol-filtered)
        (
            "streaming_window_causal_next",
            "SELECT k, ts, mn, cls, run_sum, run_cnt, first_v, next_v FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls, SUM(val) AS run_sum,
                          COUNT(*) AS run_cnt, FIRST(val) AS first_v, NEXT(val, 1) AS next_v
                 ALL ROWS PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val > PREV(val)
             ) ORDER BY k, ts",
            mr_win,
            false,
        ),
        (
            "streaming_window_unmatched",
            "SELECT k, ts, mn, cls, run_b_sum FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls, SUM(B.val) AS run_b_sum
                 ALL ROWS PER MATCH WITH UNMATCHED ROWS PATTERN (A B+)
                 DEFINE A AS val < 25, B AS val > PREV(val)
             ) ORDER BY k, ts",
            mr_win,
            false,
        ),
        // FilteredWindowAggExec fallback (preserves AggregateExpr FILTER clauses)
        (
            "fallback_window_count_distinct_symbol",
            "SELECT k, ts, mn, rcd_b FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, COUNT(DISTINCT B.val) AS rcd_b
                 ALL ROWS PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val >= 25
             ) ORDER BY k, ts",
            mr_bw,
            false,
        ),
        (
            "fallback_window_mixed_array_agg_symbol",
            "SELECT k, ts, mn, cnt_b, tags_b FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, COUNT(B.*) AS cnt_b, ARRAY_AGG(B.tag) AS tags_b
                 ALL ROWS PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val >= 25
             ) ORDER BY k, ts",
            mr_bw,
            false,
        ),
        (
            "fallback_window_unmatched_count_distinct",
            "SELECT k, ts, mn, rcd FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, COUNT(DISTINCT val) AS rcd
                 ALL ROWS PER MATCH WITH UNMATCHED ROWS PATTERN (A B)
                 DEFINE A AS val < 25, B AS val >= 25
             ) ORDER BY k, ts",
            mr_bw,
            false,
        ),
        (
            "fallback_window_final_filtered_agg",
            "SELECT k, ts, __mr_match_number,
                    SUM(val) FILTER (WHERE cls = 'B') OVER (
                        PARTITION BY k, __mr_match_number ORDER BY ts
                        ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
                    ) AS f_sum_b,
                    COUNT(DISTINCT val) FILTER (WHERE cls = 'B') OVER (
                        PARTITION BY k, __mr_match_number ORDER BY ts
                        ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
                    ) AS f_cd_b
             FROM (
                 SELECT k, ts, val, cls, mn AS __mr_match_number FROM events MATCH_RECOGNIZE (
                     PARTITION BY k ORDER BY ts
                     MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls
                     ALL ROWS PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val >= 25
                 )
             ) ORDER BY k, ts",
            &[" WindowAggExec:"],
            false,
        ),
        // Narrowed payload + RestoreFilter + offset columns + ClassifiedPartitionFilter<false>/<true>
        (
            "narrowed_payload_offset_cols",
            "WITH src AS (SELECT k, ts, val, tag, 'prod' AS c_env FROM events)
             SELECT k, mn, c_env, first_val, last_val FROM src MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, FIRST(c_env) AS c_env, FIRST(val) AS first_val, LAST(val) AS last_val
                 ONE ROW PER MATCH PATTERN (A B C)
                 DEFINE A AS val < 20 AND c_env = 'prod', B AS val >= 25 AND val > PREV(val),
                        C AS (val >= 40 AND val < NEXT(val)) OR val > 40
             ) ORDER BY k, mn",
            mr_hgo,
            false,
        ),
        (
            "classified_filter_conjunction",
            "WITH src AS (SELECT k, ts, val, 'static_const' AS c_tag FROM events)
             SELECT k, mn, last_val FROM src MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, LAST(val) AS last_val
                 ONE ROW PER MATCH PATTERN (A B)
                 DEFINE A AS val < 15 AND c_tag = 'static_const', B AS val > 45
             ) ORDER BY k, mn",
            mr_prune,
            false,
        ),
        (
            "classified_filter_alternation",
            "WITH src AS (SELECT k, ts, val, 'static_const' AS c_tag FROM events)
             SELECT k, mn, last_val FROM src MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, LAST(val) AS last_val
                 ONE ROW PER MATCH PATTERN ((A | B) C)
                 DEFINE A AS val < 15 AND c_tag = 'static_const', B AS val = 25, C AS val > 40
             ) ORDER BY k, mn",
            mr_prune,
            false,
        ),
        // MatchRecognizeBufferExec
        (
            "merge_buffer",
            "SELECT k, ts, mn FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn
                 ALL ROWS PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val >= 25
             ) ORDER BY k, ts",
            &["MatchRecognizeBufferExec", "MatchRecognizePatternExec"],
            false,
        ),
        // NormalizedPattern::Never, Epsilon, and Float PARTITION BY
        (
            "never_one_row",
            "SELECT k, mn FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS false, B AS val > 0
             )",
            mr_exec,
            true,
        ),
        (
            "never_with_unmatched",
            "SELECT k, ts, mn, cls FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls
                 ALL ROWS PER MATCH WITH UNMATCHED ROWS PATTERN (A B) DEFINE A AS false, B AS val > 0
             ) ORDER BY k, ts",
            mr_exec,
            false,
        ),
        (
            "epsilon_show_empty",
            "SELECT k, ts, mn, cls FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls
                 ALL ROWS PER MATCH SHOW EMPTY MATCHES PATTERN (A?) DEFINE A AS false
             ) ORDER BY k, ts, mn",
            mr_exec,
            false,
        ),
        (
            "float_partition_by",
            "SELECT fk, mn, cnt, sum_v FROM float_events MATCH_RECOGNIZE (
                 PARTITION BY fk ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS cnt, SUM(val) AS sum_v
                 ONE ROW PER MATCH PATTERN (A+) DEFINE A AS val > 0
             )",
            &[
                "MatchRecognizePatternExec",
                "HashGroupedOrderExec",
                "__mr_partition_float_key",
            ],
            true,
        ),
    ];

    for (label, sql, needles, sort_rows) in cases {
        assert_sql_round_trip(&ctx, &worker_ctx, sql, needles, *sort_rows)
            .await
            .map_err(|e| {
                datafusion::common::DataFusionError::Execution(format!("{label}: {e}"))
            })?;
    }
    Ok(())
}

#[tokio::test]
async fn coalesce_not_in_and_like_direct_predicate_round_trip() -> Result<()> {
    let mr = MatchRecognizeConfig::default();
    let ctx = build_sql_ctx(mr.clone(), 4)?;
    let worker_ctx = build_worker_task_ctx(mr, 4)?;
    register_tables(&ctx, 40)?;

    // 1. PR #16: COALESCE / NOT IN / boolean COALESCE navigation absorption into
    //    PackedNavigation (StaticFormula + multi-symbol CSE nullable SymbolResult)
    //    without leaving WindowAggExec upstream.
    for (label, sql) in [
        (
            "coalesce_not_in_navigation",
            "SELECT k, mn, first_ts, last_ts FROM events MATCH_RECOGNIZE (
                PARTITION BY k ORDER BY ts
                MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(ts) AS last_ts
                ONE ROW PER MATCH PATTERN (A B)
                DEFINE
                    A AS val >= 2 * PREV(val),
                    B AS COALESCE(NEXT(tag, 1), 'none') NOT IN ('start', 'dip', 'top', 'x')
            ) ORDER BY k, mn",
        ),
        (
            "coalesce_bool_and_multi_symbol_cse",
            "SELECT k, mn, first_ts FROM events MATCH_RECOGNIZE (
                PARTITION BY k ORDER BY ts
                MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts
                ONE ROW PER MATCH PATTERN (A B)
                DEFINE
                    A AS COALESCE(NEXT(tag, 1), 'peak') = 'peak',
                    B AS COALESCE(NEXT(tag, 1) = 'down_warn', true)
            ) ORDER BY k, mn",
        ),
    ] {
        let nav_plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let nav_display = displayable(nav_plan.as_ref()).indent(true).to_string();
        assert!(
            nav_display.contains("static_input=PackedNavigation")
                && !nav_display.contains("WindowAggExec"),
            "{label} must absorb into PackedNavigation:\n{nav_display}"
        );
        assert!(
            collect(nav_plan, ctx.task_ctx())
                .await?
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>()
                > 0,
            "{label} expected non-empty matches"
        );
        assert_sql_round_trip(
            &ctx,
            &worker_ctx,
            sql,
            &["MatchRecognizePatternExec", "static_input=PackedNavigation"],
            false,
        )
        .await?;
    }

    // 2. PR #16: Primitive COALESCE inside arithmetic navigation expression lowers
    //    through expression_rule into StaticRule::Expr(OffsetExpression).
    let coalesce_expr_sql = "
        SELECT k, mn, first_ts FROM events MATCH_RECOGNIZE (
            PARTITION BY k ORDER BY ts
            MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts
            ONE ROW PER MATCH PATTERN (A)
            DEFINE A AS COALESCE(NEXT(val, 1), 0) * 2 > val
        ) ORDER BY k, mn";
    let expr_plan = ctx
        .sql(coalesce_expr_sql)
        .await?
        .create_physical_plan()
        .await?;
    let expr_display = displayable(expr_plan.as_ref()).indent(true).to_string();
    assert!(
        expr_display.contains("static_input=PackedNavigation")
            && !expr_display.contains("WindowAggExec"),
        "COALESCE arithmetic expression must absorb into PackedNavigation:\n{expr_display}"
    );
    assert!(
        collect(expr_plan, ctx.task_ctx())
            .await?
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>()
            > 0,
        "expected non-empty matches for COALESCE arithmetic query"
    );
    assert_sql_round_trip(
        &ctx,
        &worker_ctx,
        coalesce_expr_sql,
        &["MatchRecognizePatternExec", "static_input=PackedNavigation"],
        false,
    )
    .await?;

    // 3. PR #16: Leading AND guard 3VL parity across proto round-trip:
    //    non-null COALESCE fallback yields FALSE on NULL (short-circuits 1/0),
    //    whereas NULL fallback yields UNKNOWN (must still evaluate 1/0).
    let guard_schema = Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("y", DataType::Int64, true),
        Field::new("z", DataType::Int64, false),
    ]));
    let guard_batch = RecordBatch::try_new(
        Arc::clone(&guard_schema),
        vec![
            Arc::new(Int64Array::from(vec![1_i64])),
            Arc::new(Int64Array::from(vec![None])),
            Arc::new(Int64Array::from(vec![0_i64])),
        ],
    )?;
    ctx.register_table(
        "guard_events",
        Arc::new(MemTable::try_new(guard_schema, vec![vec![guard_batch]])?),
    )?;

    let non_null_guard_sql = "
        SELECT seq FROM guard_events MATCH_RECOGNIZE (
            ORDER BY seq
            MEASURES FIRST(A.seq) AS seq
            ONE ROW PER MATCH PATTERN (A)
            DEFINE A AS COALESCE(y, 0) = 10 AND (1 / z > 0 OR COUNT(A.y) > 0)
        )";
    assert_sql_round_trip(
        &ctx,
        &worker_ctx,
        non_null_guard_sql,
        &[
            "MatchRecognizePatternExec",
            "static_input=PackedComparisons",
        ],
        false,
    )
    .await?;

    let null_guard_sql = "
        SELECT seq FROM guard_events MATCH_RECOGNIZE (
            ORDER BY seq
            MEASURES FIRST(A.seq) AS seq
            ONE ROW PER MATCH PATTERN (A)
            DEFINE A AS COALESCE(y, CAST(NULL AS BIGINT)) = 10 AND (1 / z > 0 OR COUNT(A.y) > 0)
        )";
    let null_guard_plan = ctx
        .sql(null_guard_sql)
        .await?
        .create_physical_plan()
        .await?;
    let null_guard_display = displayable(null_guard_plan.as_ref())
        .indent(true)
        .to_string();
    assert!(
        null_guard_display.contains("static_input=PackedComparisons"),
        "expected PackedComparisons for NULL-default guard:\n{null_guard_display}"
    );
    let orig_err = collect(Arc::clone(&null_guard_plan), ctx.task_ctx())
        .await
        .expect_err("UNKNOWN COALESCE guard must evaluate fallible RHS");
    assert!(
        orig_err
            .to_string()
            .to_lowercase()
            .contains("divide by zero"),
        "unexpected error: {orig_err}"
    );
    let converters: [(&str, &dyn PhysicalProtoConverterExtension); 2] = [
        ("Default", &DefaultPhysicalProtoConverter {}),
        ("Deduplicating", &DeduplicatingProtoConverter {}),
    ];
    for (name, converter) in converters {
        let decoded = round_trip_with(
            Arc::clone(&null_guard_plan),
            worker_ctx.as_ref(),
            converter,
        )?;
        assert_tree_property_parity(&null_guard_plan, &decoded, name);
        let err = collect(decoded, Arc::clone(&worker_ctx))
            .await
            .expect_err("decoded UNKNOWN COALESCE guard must evaluate fallible RHS");
        assert!(
            err.to_string().to_lowercase().contains("divide by zero"),
            "{name} unexpected error: {err}"
        );
    }

    // 4. PR #17: Match-aware LIKE / NOT LIKE / ILIKE / NOT ILIKE compiled to
    //    DirectPredicatePlan (VmBinaryOp::Like and VmBinaryOp::ILike).
    let like_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("tag", DataType::Utf8, true),
        Field::new("pat", DataType::Utf8, true),
        Field::new("ipat", DataType::Utf8, true),
    ]));
    let like_batch = RecordBatch::try_new(
        Arc::clone(&like_schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 1, 1, 1, 2, 2, 2, 2])),
            Arc::new(Int64Array::from(vec![1, 2, 3, 4, 1, 2, 3, 4])),
            Arc::new(StringArray::from(vec![
                Some("seed_1"),
                Some("a_b_café"),
                Some("a_b_skip"),
                None,
                Some("seed_2"),
                Some("OK_item"),
                Some("bad_item"),
                Some("ok_next"),
            ])),
            Arc::new(StringArray::from(vec![
                Some("a\\_b%"),
                Some("x"),
                Some("x"),
                None,
                Some("%item"),
                Some("x"),
                Some("x"),
                Some("x"),
            ])),
            Arc::new(StringArray::from(vec![
                Some("%CAFÉ%"),
                Some("x"),
                Some("x"),
                None,
                Some("ok_%"),
                Some("x"),
                Some("x"),
                Some("x"),
            ])),
        ],
    )?;
    ctx.register_table(
        "like_events",
        Arc::new(MemTable::try_new(like_schema, vec![vec![like_batch]])?),
    )?;

    let like_sql = "
        SELECT k, mn, first_ts, last_tag FROM like_events MATCH_RECOGNIZE (
            PARTITION BY k ORDER BY ts
            MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(tag) AS last_tag
            ONE ROW PER MATCH PATTERN (A B+)
            DEFINE
                A AS tag LIKE 'seed_%',
                B AS tag LIKE FIRST(A.pat)
                     AND tag ILIKE FIRST(A.ipat)
                     AND tag NOT LIKE '%skip%'
                     AND tag NOT ILIKE 'BAD%'
                     AND COUNT(A.ts) > 0
        ) ORDER BY k, mn";
    let like_plan = ctx.sql(like_sql).await?.create_physical_plan().await?;
    let like_display = displayable(like_plan.as_ref()).indent(true).to_string();
    assert!(
        like_display.contains("B: Incremental")
            && like_display.contains("+DirectPredicateExpr"),
        "expected LIKE/ILIKE match-aware DEFINE to use DirectPredicateExpr:\n{like_display}"
    );
    let like_rows: usize = collect(like_plan, ctx.task_ctx())
        .await?
        .iter()
        .map(RecordBatch::num_rows)
        .sum();
    assert_eq!(
        like_rows, 2,
        "expected both UTF-8 and ASCII LIKE/ILIKE matches"
    );
    assert_sql_round_trip(
        &ctx,
        &worker_ctx,
        like_sql,
        &[
            "MatchRecognizePatternExec",
            "B: Incremental",
            "+DirectPredicateExpr",
        ],
        false,
    )
    .await?;
    Ok(())
}

#[tokio::test]
async fn halo_and_config_variants_round_trip() -> Result<()> {
    // 1. HaloChunkExec + HaloFinalizeExec (unpartitioned with/without MATCH_NUMBER, keyed).
    let mut halo_mr = MatchRecognizeConfig::default();
    halo_mr.scheduler.parallel_no_partition_min_rows_per_task = 4;
    let halo_ctx = build_sql_ctx(halo_mr.clone(), 4)?;
    let halo_worker = build_worker_task_ctx(halo_mr, 4)?;
    register_tables(&halo_ctx, 40)?;

    for (sql, needles) in [
        (
            "SELECT mn, first_ts, last_val FROM series MATCH_RECOGNIZE (
                 ORDER BY ts MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(val) AS last_val
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) ORDER BY mn",
            &[
                "HaloChunkExec",
                "HaloFinalizeExec: renumber_match_number=true",
                "MatchRecognizePatternExec",
            ][..],
        ),
        (
            "SELECT first_ts, last_val FROM series MATCH_RECOGNIZE (
                 ORDER BY ts MEASURES FIRST(ts) AS first_ts, LAST(val) AS last_val
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) ORDER BY first_ts",
            &["HaloChunkExec", "MatchRecognizePatternExec"][..],
        ),
        (
            "WITH keyed_sorted AS (SELECT 1 AS k, ts, val FROM sorted_series)
             SELECT k, mn, first_ts, last_val FROM keyed_sorted MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(val) AS last_val
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) ORDER BY k, mn",
            &[
                "HaloChunkExec",
                "parallel_keyed=true",
                "HaloFinalizeExec: renumber_match_number=true, parallel_keyed=true",
                "MatchRecognizePatternExec",
            ][..],
        ),
    ] {
        assert_sql_round_trip(&halo_ctx, &halo_worker, sql, needles, false).await?;
    }

    // 2. Forced full-deferred evaluation (`disable_managed_aggregates = true`).
    let mut deferred_mr = MatchRecognizeConfig::default();
    deferred_mr.diagnostics.disable_managed_aggregates = true;
    let deferred_ctx = build_sql_ctx(deferred_mr.clone(), 4)?;
    let deferred_worker = build_worker_task_ctx(deferred_mr, 4)?;
    register_tables(&deferred_ctx, 16)?;
    assert_sql_round_trip(
        &deferred_ctx,
        &deferred_worker,
        "SELECT k, mn, s_val FROM events MATCH_RECOGNIZE (
             PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn, SUM(val) AS s_val
             ONE ROW PER MATCH PATTERN (A B+) DEFINE B AS val > PREV(val) AND SUM(val) < 180
         ) ORDER BY k, mn",
        &["MatchRecognizePatternExec"],
        false,
    )
    .await
}

#[tokio::test]
async fn decoder_registration_and_worker_limits() -> Result<()> {
    let ctx = build_sql_ctx(MatchRecognizeConfig::default(), 2)?;
    register_tables(&ctx, 16)?;

    // 1. Decoding without register_proto fails cleanly naming an operator or crate.
    let plan = ctx
        .sql(
            "SELECT k, mn FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 25, B AS val >= 25
             )",
        )
        .await?
        .create_physical_plan()
        .await?;
    let err = round_trip_with(
        plan,
        &TaskContext::default(),
        &DefaultPhysicalProtoConverter {},
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("MatchRecognizePatternExec")
            || err.contains("HashGroupedOrderExec")
            || err.contains("datafusion-match-recognize")
            || err.contains("datafusion-hash-grouped-order"),
        "unexpected missing-decoder error: {err}"
    );

    // 2. register_worker_state preserves an existing config and inserts defaults when absent.
    let mut custom_mr = MatchRecognizeConfig::default();
    custom_mr.limits.cancellation_poll_interval = 42;
    let mut cfg = SessionConfig::new();
    cfg.options_mut().extensions.insert(custom_mr);
    let mut custom_state = SessionStateBuilder::new()
        .with_default_features()
        .with_config(cfg)
        .build();
    advanced::register_worker_state(&mut custom_state)?;
    assert_eq!(
        custom_state
            .config()
            .options()
            .extensions
            .get::<MatchRecognizeConfig>()
            .unwrap()
            .limits
            .cancellation_poll_interval,
        42
    );

    let mut default_state = SessionStateBuilder::new().with_default_features().build();
    assert!(
        default_state
            .config()
            .options()
            .extensions
            .get::<MatchRecognizeConfig>()
            .is_none()
    );
    advanced::register_worker_state(&mut default_state)?;
    assert_eq!(
        default_state
            .config()
            .options()
            .extensions
            .get::<MatchRecognizeConfig>()
            .unwrap()
            .limits
            .cancellation_poll_interval,
        MatchRecognizeConfig::default()
            .limits
            .cancellation_poll_interval
    );

    // 3. Tight worker NFA state limit clamps generous coordinator wire limits.
    let mut coord_mr = MatchRecognizeConfig::default();
    coord_mr.limits.pattern_max_nfa_states = 4096;
    let coord_ctx = build_sql_ctx(coord_mr, 2)?;
    register_tables(&coord_ctx, 16)?;
    let big_plan = coord_ctx
        .sql(
            "SELECT k, mn FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn
                 ONE ROW PER MATCH PATTERN (A{1,20} B{1,20})
                 DEFINE A AS val < 25, B AS val >= 25
             )",
        )
        .await?
        .create_physical_plan()
        .await?;
    let mut tight_mr = MatchRecognizeConfig::default();
    tight_mr.limits.pattern_max_nfa_states = 8;
    let tight_worker = build_worker_task_ctx(tight_mr, 2)?;
    let err = round_trip_with(
        big_plan,
        tight_worker.as_ref(),
        &DefaultPhysicalProtoConverter {},
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("state limit") || err.contains("NFA") || err.contains("limit"),
        "expected worker NFA limit error, got: {err}"
    );
    Ok(())
}

fn contains_filtered_window_wrapper(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let mut found = false;
    let _ = plan.apply(|node| {
        if is_filtered_window_wrapper(node.as_ref()) {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

#[tokio::test]
async fn filtered_window_reversed_order_and_ignore_nulls_round_trip() -> Result<()> {
    let mr = MatchRecognizeConfig::default();
    let ctx = build_sql_ctx(mr.clone(), 1)?;
    let worker_ctx = build_worker_task_ctx(mr, 1)?;
    register_tables(&ctx, 20)?;

    // Register a table with explicit NULL gaps inside matches to exercise IGNORE NULLS.
    let null_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, true),
        Field::new("tag", DataType::Utf8, false),
    ]));
    let null_batch = RecordBatch::try_new(
        Arc::clone(&null_schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6, 7, 8])),
            Arc::new(Int64Array::from(vec![
                Some(10),
                None,
                Some(30),
                None,
                Some(50),
                None,
                Some(70),
                Some(80),
            ])),
            Arc::new(StringArray::from(vec![
                "a", "b", "b", "a", "b", "b", "a", "b",
            ])),
        ],
    )?;
    ctx.register_table(
        "null_series",
        Arc::new(
            MemTable::try_new(null_schema, vec![vec![null_batch]])?
                .with_sort_order(vec![vec![col("ts").sort(true, false)]]),
        ),
    )?;

    // 1. Reversed input order with LAG/LEAD (StandardWindowExpr) + FILTER aggregate:
    //    `sorted_series` produces `__mr_match_number ASC`, while the outer window orders
    //    by `__mr_match_number DESC`. `FilteredWindowAggExec` must NOT reverse the
    //    `StandardWindowExpr` (which would hide `WindowUDFExpr.is_reversed` and flip
    //    `LAG` into `LEAD` across proto round-trip).
    let reversed_lag_lead_sql = "SELECT __mr_match_number, first_ts,
                LAG(first_ts, 1) OVER (ORDER BY __mr_match_number DESC) AS lag_ts,
                LEAD(first_ts, 1) OVER (ORDER BY __mr_match_number DESC) AS lead_ts,
                SUM(first_ts) FILTER (WHERE first_ts > 5) OVER (
                    ORDER BY __mr_match_number DESC
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS filt_sum
         FROM (
             SELECT mn AS __mr_match_number, first_ts FROM sorted_series MATCH_RECOGNIZE (
                 ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             )
         ) ORDER BY __mr_match_number DESC";
    let lag_plan = ctx
        .sql(reversed_lag_lead_sql)
        .await?
        .create_physical_plan()
        .await?;
    let lag_display = displayable(lag_plan.as_ref()).indent(true).to_string();
    assert!(
        contains_filtered_window_wrapper(&lag_plan),
        "expected FilteredWindowAggExec:\n{lag_display}"
    );
    assert!(
        lag_display.lines().any(|line| {
            line.contains("BoundedWindowAggExec:")
                && line
                    .contains("frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW")
        }) && lag_display.contains("SortExec: expr=[__mr_match_number@0 DESC]"),
        "expected unreversed DESC window + SortExec for StandardWindowExpr:\n{lag_display}"
    );
    assert_sql_round_trip(&ctx, &worker_ctx, reversed_lag_lead_sql, &[], false).await?;
    // Sanity check that LAG and LEAD produced distinct non-trivial results.
    let lag_batches = collect(lag_plan, ctx.task_ctx()).await?;
    let lag_col: Vec<Option<i64>> = lag_batches
        .iter()
        .flat_map(|b| {
            let a = b.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
            (0..a.len()).map(|i| (!a.is_null(i)).then(|| a.value(i)))
        })
        .collect();
    let lead_col: Vec<Option<i64>> = lag_batches
        .iter()
        .flat_map(|b| {
            let a = b.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
            (0..a.len()).map(|i| (!a.is_null(i)).then(|| a.value(i)))
        })
        .collect();
    assert!(lag_col.len() >= 3);
    assert_ne!(lag_col, lead_col, "LAG and LEAD must differ");
    assert_eq!(lag_col[0], None, "first DESC row has NULL LAG");
    assert!(lead_col[0].is_some(), "first DESC row has non-NULL LEAD");

    // 2. Reversed input order with a pure reversible aggregate (`ARRAY_AGG` + `FILTER`):
    //    `get_best_fitting_window` reverses the aggregate in place (`agg.is_reversed() == true`)
    //    and `ProtoWindowEntry.is_reversed` must restore it via `AggregateExprBuilder::with_reversed`.
    let reversed_agg_sql = "SELECT __mr_match_number, first_ts,
                ARRAY_AGG(first_ts) FILTER (WHERE first_ts > 0) OVER (
                    ORDER BY __mr_match_number DESC
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS rev_arr
         FROM (
             SELECT mn AS __mr_match_number, first_ts FROM sorted_series MATCH_RECOGNIZE (
                 ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             )
         ) ORDER BY __mr_match_number DESC";
    let agg_plan = ctx
        .sql(reversed_agg_sql)
        .await?
        .create_physical_plan()
        .await?;
    let agg_display = displayable(agg_plan.as_ref()).indent(true).to_string();
    assert!(
        contains_filtered_window_wrapper(&agg_plan),
        "expected FilteredWindowAggExec:\n{agg_display}"
    );
    assert!(
        agg_display.lines().any(|line| {
            line.contains("WindowAggExec:")
                && line.contains(
                    "start_bound: CurrentRow, end_bound: Following(UInt64(NULL))",
                )
        }),
        "expected get_best_fitting_window to reverse aggregate-only window frame:\n{agg_display}"
    );
    assert_sql_round_trip(&ctx, &worker_ctx, reversed_agg_sql, &[], false).await?;

    // 3. `StandardWindowExpr` with `IGNORE NULLS` alongside a `FILTER` window expr:
    //    verify execution parity across single and double proto round-trips and that
    //    `IGNORE NULLS` actually differs from `RESPECT NULLS`.
    let ignore_nulls_sql = "SELECT __mr_match_number, ts, val,
                LAG(val, 1) IGNORE NULLS OVER (ORDER BY __mr_match_number, ts) AS lag_ign,
                FIRST_VALUE(val) IGNORE NULLS OVER (
                    ORDER BY __mr_match_number, ts
                    ROWS BETWEEN 1 PRECEDING AND CURRENT ROW
                ) AS fv_ign,
                SUM(val) FILTER (WHERE tag = 'b') OVER (
                    ORDER BY __mr_match_number, ts
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS filt_sum
         FROM (
             SELECT mn AS __mr_match_number, ts, val, tag FROM null_series MATCH_RECOGNIZE (
                 ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn
                 ALL ROWS PER MATCH PATTERN (A B+) DEFINE A AS tag = 'a', B AS tag = 'b'
             )
         ) ORDER BY __mr_match_number, ts";
    let respect_nulls_sql = ignore_nulls_sql.replace("IGNORE NULLS", "RESPECT NULLS");
    let ign_plan = ctx
        .sql(ignore_nulls_sql)
        .await?
        .create_physical_plan()
        .await?;
    assert!(
        contains_filtered_window_wrapper(&ign_plan),
        "expected FilteredWindowAggExec:\n{}",
        displayable(ign_plan.as_ref()).indent(true)
    );
    assert_sql_round_trip(&ctx, &worker_ctx, ignore_nulls_sql, &[], false).await?;
    // Verify a second encode->decode cycle also preserves `ignore_nulls` on the wrapper.
    let decoded_once = round_trip_with(
        Arc::clone(&ign_plan),
        worker_ctx.as_ref(),
        &DefaultPhysicalProtoConverter {},
    )?;
    let decoded_twice = round_trip_with(
        decoded_once,
        worker_ctx.as_ref(),
        &DefaultPhysicalProtoConverter {},
    )?;
    let ign_expected =
        normalize_batches(&collect(ign_plan, ctx.task_ctx()).await?, false)?;
    let ign_twice = normalize_batches(
        &collect(decoded_twice, Arc::clone(&worker_ctx)).await?,
        false,
    )?;
    assert_eq!(
        ign_twice, ign_expected,
        "double round-trip lost ignore_nulls"
    );

    let respect_plan = ctx
        .sql(&respect_nulls_sql)
        .await?
        .create_physical_plan()
        .await?;
    let respect_out =
        normalize_batches(&collect(respect_plan, ctx.task_ctx()).await?, false)?;
    assert_ne!(
        ign_expected, respect_out,
        "test fixture must distinguish IGNORE NULLS from RESPECT NULLS"
    );
    Ok(())
}

#[tokio::test]
async fn fetch_pushdown_round_trip() -> Result<()> {
    use datafusion::common::tree_node::{Transformed, TreeNode};

    let ctx = build_sql_ctx(MatchRecognizeConfig::default(), 1)?;
    let worker = build_worker_task_ctx(MatchRecognizeConfig::default(), 1)?;
    register_tables(&ctx, 40)?;

    let base = "SELECT mn, first_ts, last_val FROM sorted_series MATCH_RECOGNIZE (
                    ORDER BY ts MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(val) AS last_val
                    ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
                )";
    assert_sql_round_trip(
        &ctx,
        &worker,
        &format!("{base} LIMIT 5"),
        &["MatchRecognizePatternExec", ", fetch=5"],
        false,
    )
    .await?;

    // Exercise fetch=0 directly (SQL `LIMIT 0` folds to EmptyExec before physical planning).
    let mut found = false;
    let fetch0 = ctx
        .sql(base)
        .await?
        .create_physical_plan()
        .await?
        .transform_up(|node| {
            if node.name() == "MatchRecognizePatternExec" {
                found = true;
                return Ok(Transformed::yes(node.with_fetch(Some(0)).unwrap()));
            }
            Ok(Transformed::no(node))
        })?
        .data;
    assert!(
        found
            && displayable(fetch0.as_ref())
                .indent(true)
                .to_string()
                .contains(", fetch=0")
    );
    for converter in [
        &DefaultPhysicalProtoConverter {} as &dyn PhysicalProtoConverterExtension,
        &DeduplicatingProtoConverter {},
    ] {
        let decoded = round_trip_with(Arc::clone(&fetch0), worker.as_ref(), converter)?;
        assert!(
            displayable(decoded.as_ref())
                .indent(true)
                .to_string()
                .contains(", fetch=0")
        );
        let rows: usize = collect(decoded, Arc::clone(&worker))
            .await?
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(rows, 0);
    }

    // Verify a valid 1-partition keyed `MatchRecognizePatternExec` with `fetch = Some(...)`
    // and `single_partition_fetch = false` (e.g. a 1-partition worker stage under an outer
    // `GlobalLimitExec` / `NetworkCoalesceExec(fetch)`) preserves `KeyPartitioned` across
    // proto round-trip instead of mutating to `SinglePartition`.
    let ctx4 = build_sql_ctx(MatchRecognizeConfig::default(), 4)?;
    let worker4 = build_worker_task_ctx(MatchRecognizeConfig::default(), 4)?;
    register_tables(&ctx4, 40)?;
    let keyed_limit_sql = "SELECT k, mn, last_val FROM events MATCH_RECOGNIZE (
                               PARTITION BY k ORDER BY ts
                               MEASURES MATCH_NUMBER() AS mn, LAST(val) AS last_val
                               ONE ROW PER MATCH PATTERN (A B+)
                               DEFINE A AS val < 25, B AS val >= 25
                           ) LIMIT 5";
    let multi_plan = ctx4
        .sql(keyed_limit_sql)
        .await?
        .create_physical_plan()
        .await?;
    let mut found_mr_subtree: Option<Arc<dyn ExecutionPlan>> = None;
    multi_plan.apply(|node| {
        if node.name() == "MatchRecognizePatternExec" {
            found_mr_subtree = Some(Arc::clone(node));
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let multi_mr = found_mr_subtree.expect("expected MatchRecognizePatternExec");
    assert_eq!(multi_mr.fetch(), Some(5));
    assert!(multi_mr.output_partitioning().partition_count() > 1);
    assert!(matches!(
        multi_mr
            .input_distribution_requirements()
            .into_per_child()
            .as_slice(),
        [datafusion::physical_plan::Distribution::KeyPartitioned(_)]
    ));
    // Collapse any Hash RepartitionExec below `multi_mr` to 1 partition while keeping
    // `single_partition_fetch = false` on `MatchRecognizePatternExec`.
    let one_part_mr = multi_mr
        .transform_up(|node| {
            if let Some(repart) = node
                .downcast_ref::<datafusion::physical_plan::repartition::RepartitionExec>(
            ) && let Partitioning::Hash(keys, n) = repart.partitioning()
                && *n > 1
            {
                let child = Arc::clone(repart.children()[0]);
                let one_hash = Arc::new(
                    datafusion::physical_plan::repartition::RepartitionExec::try_new(
                        child,
                        Partitioning::Hash(keys.clone(), 1),
                    )?,
                );
                return Ok(Transformed::yes(one_hash));
            }
            Ok(Transformed::no(node))
        })?
        .data;
    assert_eq!(one_part_mr.output_partitioning().partition_count(), 1);
    assert_eq!(one_part_mr.fetch(), Some(5));
    assert!(matches!(
        one_part_mr
            .input_distribution_requirements()
            .into_per_child()
            .as_slice(),
        [datafusion::physical_plan::Distribution::KeyPartitioned(_)]
    ));
    check_plan_tree_sanity(&one_part_mr, &ConfigOptions::default().optimizer)?;
    for (name, converter) in [
        (
            "Default",
            &DefaultPhysicalProtoConverter {} as &dyn PhysicalProtoConverterExtension,
        ),
        ("Deduplicating", &DeduplicatingProtoConverter {}),
    ] {
        let decoded =
            round_trip_with(Arc::clone(&one_part_mr), worker4.as_ref(), converter)?;
        assert_tree_property_parity(
            &one_part_mr,
            &decoded,
            &format!("{name} 1p fetch single_partition_fetch=false"),
        );
        assert_eq!(decoded.output_partitioning().partition_count(), 1);
        assert_eq!(decoded.fetch(), Some(5));
        assert!(
            matches!(
                decoded
                    .input_distribution_requirements()
                    .into_per_child()
                    .as_slice(),
                [datafusion::physical_plan::Distribution::KeyPartitioned(_)]
            ),
            "{name}: 1p MatchRecognizePatternExec with single_partition_fetch=false must preserve KeyPartitioned"
        );
    }

    // Conversely, a 1-partition keyed matcher that absorbed a global LIMIT directly
    // (`single_partition_fetch = true`) must preserve `SinglePartition` across round-trip.
    let keyed_1p_limit_sql = "WITH keyed AS (SELECT 1 AS k, ts, val FROM sorted_series)
         SELECT k, mn, first_ts FROM keyed MATCH_RECOGNIZE (
             PARTITION BY k ORDER BY ts
             MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts
             ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
         ) LIMIT 5";
    let keyed_1p_plan = ctx
        .sql(keyed_1p_limit_sql)
        .await?
        .create_physical_plan()
        .await?;
    let mut keyed_1p_mr: Option<Arc<dyn ExecutionPlan>> = None;
    keyed_1p_plan.apply(|node| {
        if node.name() == "MatchRecognizePatternExec" {
            keyed_1p_mr = Some(Arc::clone(node));
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let keyed_1p_mr = keyed_1p_mr.expect("expected 1p keyed MatchRecognizePatternExec");
    assert_eq!(keyed_1p_mr.output_partitioning().partition_count(), 1);
    assert_eq!(keyed_1p_mr.fetch(), Some(5));
    assert!(matches!(
        keyed_1p_mr
            .input_distribution_requirements()
            .into_per_child()
            .as_slice(),
        [datafusion::physical_plan::Distribution::SinglePartition]
    ));
    assert_sql_round_trip(
        &ctx,
        &worker,
        keyed_1p_limit_sql,
        &["MatchRecognizePatternExec", ", fetch=5"],
        false,
    )
    .await?;
    Ok(())
}

#[tokio::test]
async fn parallel_keyed_halo_round_trip() -> Result<()> {
    use datafusion::common::Statistics;
    use datafusion::common::stats::{ColumnStatistics, Precision};
    use datafusion::physical_plan::operator_statistics::{
        ClosureStatisticsProvider, StatisticsRegistry, StatisticsResult,
    };

    let mut mr = MatchRecognizeConfig::default();
    mr.scheduler.parallel_no_partition_min_rows_per_task = 8;
    let mut cfg = SessionConfig::new().with_target_partitions(16);
    cfg.options_mut().extensions.insert(mr.clone());
    let provider = ClosureStatisticsProvider::with_matches(
        |plan| plan.children().is_empty() && plan.schema().index_of("ts").is_ok(),
        |plan, _| {
            let mut stats = Statistics::new_unknown(plan.schema().as_ref());
            stats.num_rows = Precision::Exact(512);
            for (key, ndv, nulls) in [("k", 2, 0), ("k1", 1, 32), ("k2", 1, 32)] {
                if let Ok(idx) = plan.schema().index_of(key) {
                    stats.column_statistics[idx] = ColumnStatistics::new_unknown()
                        .with_null_count(Precision::Exact(nulls))
                        .with_distinct_count(Precision::Exact(ndv));
                }
            }
            Ok(StatisticsResult::Computed(stats.into()))
        },
    );
    let mut registry = StatisticsRegistry::new();
    registry.register(Arc::new(provider));
    let ctx = new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(cfg)
            .with_statistics_registry(registry),
    )?;
    let worker = build_worker_task_ctx(mr, 16)?;

    // 1. Single-key 4-partition pre-sorted table (`skewed_t`).
    let s1 = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let parts1 = (0..4_i64)
        .map(|p| {
            let rows: Vec<_> = (1..=2_i64)
                .flat_map(|k| {
                    (0..32_i64).map(move |j| {
                        let ts = p * 32 + j + 1;
                        (k, ts, if ts % 2 == 0 { 5 } else { 20 + k })
                    })
                })
                .collect();
            Ok(vec![RecordBatch::try_new(
                Arc::clone(&s1),
                vec![
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))),
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1))),
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.2))),
                ],
            )?])
        })
        .collect::<Result<Vec<_>>>()?;
    ctx.register_table(
        "skewed_t",
        Arc::new(MemTable::try_new(s1, parts1)?.with_sort_order(vec![vec![
            col("k").sort(true, false),
            col("ts").sort(true, false),
        ]])),
    )?;

    // 2. Composite nullable-key 4-partition pre-sorted table (`skewed_2d`, mixed ASC NULLS FIRST / DESC NULLS LAST).
    let s2 = Arc::new(Schema::new(vec![
        Field::new("k1", DataType::Int64, true),
        Field::new("k2", DataType::Utf8, true),
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let keys2 = [(None, Some("b")), (Some(1), Some("a")), (Some(1), None)];
    let parts2 = (0..4_i64)
        .map(|p| {
            let rows: Vec<_> = keys2
                .into_iter()
                .flat_map(|(k1, k2)| {
                    (0..24_i64).map(move |j| {
                        let ts = p * 24 + j + 1;
                        (k1, k2, ts, if ts % 2 == 0 { 5 } else { 25 })
                    })
                })
                .collect();
            Ok(vec![RecordBatch::try_new(
                Arc::clone(&s2),
                vec![
                    Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.0))),
                    Arc::new(StringArray::from_iter(rows.iter().map(|r| r.1))),
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.2))),
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.3))),
                ],
            )?])
        })
        .collect::<Result<Vec<_>>>()?;
    ctx.register_table(
        "skewed_2d",
        Arc::new(MemTable::try_new(s2, parts2)?.with_sort_order(vec![vec![
            col("k1").sort(true, true),
            col("k2").sort(false, false),
            col("ts").sort(true, false),
        ]])),
    )?;

    let fin_needles: &[&str] = &[
        "HaloChunkExec:",
        "parallel_keyed=true",
        "HaloFinalizeExec: renumber_match_number=true, parallel_keyed=true",
        "MatchRecognizePatternExec",
    ];
    for (label, sql, needles) in [
        (
            "keyed_match_number",
            "SELECT k, mn, first_ts, last_val FROM skewed_t MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(val) AS last_val
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) ORDER BY k, mn",
            fin_needles,
        ),
        (
            "keyed_private_chunk_agg",
            "SELECT k, first_ts, vals FROM skewed_t MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES FIRST(ts) AS first_ts, ARRAY_AGG(val ORDER BY ts) AS vals
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) ORDER BY k, first_ts",
            &[
                "HaloChunkExec:",
                "parallel_keyed=true",
                "AggregateExec: mode=Single",
                "MatchRecognizePatternExec",
            ][..],
        ),
        (
            "keyed_omitted_key",
            "SELECT mn, first_ts, last_val FROM skewed_t MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(val) AS last_val
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) ORDER BY first_ts, mn, last_val",
            fin_needles,
        ),
        (
            "composite_nullable_keys",
            "SELECT k2, mn, first_ts FROM skewed_2d MATCH_RECOGNIZE (
                 PARTITION BY k1, k2 ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) ORDER BY k2 NULLS LAST, first_ts, mn",
            fin_needles,
        ),
        (
            "composite_all_rows_skip_next",
            "SELECT k1, k2, mn, ts, val FROM skewed_2d MATCH_RECOGNIZE (
                 PARTITION BY k1, k2 ORDER BY ts MEASURES MATCH_NUMBER() AS mn
                 ALL ROWS PER MATCH AFTER MATCH SKIP TO NEXT ROW PATTERN (A B)
                 DEFINE A AS val < 10, B AS val >= 20
             ) ORDER BY k1 NULLS FIRST, k2 DESC NULLS LAST, mn, ts",
            fin_needles,
        ),
    ] {
        assert_sql_round_trip(&ctx, &worker, sql, needles, false)
            .await
            .map_err(|e| {
                datafusion::common::DataFusionError::Execution(format!("{label}: {e}"))
            })?;
    }
    Ok(())
}

#[tokio::test]
async fn replay_free_policy_and_float_partition_round_trip() -> Result<()> {
    use datafusion::arrow::array::ArrayRef;
    fn i64a(it: impl IntoIterator<Item = i64>) -> ArrayRef {
        Arc::new(Int64Array::from_iter_values(it))
    }
    let mut bs = Vec::with_capacity(3);
    for b in 0..3usize {
        let r = b * 8192..(b + 1) * 8192;
        let f: ArrayRef = Arc::new(Float64Array::from_iter_values(
            r.clone().map(|i| if i == 0 { -0.0 } else { 0.0 }),
        ));
        let t = i64a(r.clone().map(|i| i as i64));
        let v = i64a(r.map(|i| i64::from(i != 20000) + i64::from(i == 24575)));
        let c = [("kf", f), ("ts", t), ("v", v)];
        bs.push(RecordBatch::try_from_iter(c)?);
    }
    let coord = build_sql_ctx(MatchRecognizeConfig::default(), 1)?;
    let ord = vec![vec![col("ts").sort(true, false)]];
    let tbl = MemTable::try_new(bs[0].schema(), vec![bs])?.with_sort_order(ord);
    coord.register_table("stream_f", Arc::new(tbl))?;
    let conv = DefaultPhysicalProtoConverter {};
    for (lbl, part) in [("unpart", ""), ("float_part", "PARTITION BY kf ")] {
        let sql = format!(
            "SELECT cnt FROM stream_f MATCH_RECOGNIZE ({part}ORDER BY ts \
             MEASURES COUNT(*) AS cnt ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW \
             PATTERN (A+ B) DEFINE A AS v = 1, B AS v = 2)"
        );
        let plan = coord.sql(&sql).await?.create_physical_plan().await?;
        for off in [false, true] {
            let mut mr = MatchRecognizeConfig::default();
            mr.diagnostics.disable_replay_free_advance = off;
            let w = build_worker_task_ctx(mr, 1)?;
            let dec = round_trip_with(Arc::clone(&plan), w.as_ref(), &conv)?;
            assert_tree_property_parity(&plan, &dec, lbl);
            let out = collect(Arc::clone(&dec), w).await?;
            assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
            let mut reps = 0;
            let _ = dec.apply(|n| {
                if let Some(m) = n.metrics() {
                    reps += m.sum_by_name("replay_batches").map_or(0, |v| v.as_usize());
                }
                Ok(TreeNodeRecursion::Continue)
            });
            assert_eq!(reps > 0, off, "{lbl} off={off}");
        }
    }
    Ok(())
}
