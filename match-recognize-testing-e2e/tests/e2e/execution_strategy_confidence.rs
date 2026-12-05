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

use crate::support::strategy as support;

mod stateful;
use datafusion::physical_plan::display::DisplayableExecutionPlan;
use datafusion::physical_planner::DefaultPhysicalPlanner;
use support::confidence::run_query_lines;
use support::*;

#[tokio::test(flavor = "multi_thread")]
async fn halo_without_match_numbers_preserves_rows_summaries_and_outer_ordering()
-> TestResult<()> {
    use support::confidence::run_query_with_plan;

    // Odd-sized cores split even/odd pairs: (2, 3), (8, 9), etc. need Halo rows.
    for disabled in [false, true] {
        let context =
            setup_unpartitioned_halo_context(33, 4, 3, Precision::Exact(33), disabled)
                .await?;
        let source = "FROM unpartitioned_halo_events MATCH_RECOGNIZE (
            ORDER BY ord
            MEASURES 1 AS unused
            PATTERN (A B) DEFINE A AS ord % 2 = 0, B AS ord % 2 = 1
        )";
        let (rows, plan) = run_query_with_plan(
            &context,
            &format!("SELECT COUNT(*) {source}"),
            "Halo cardinality without output columns",
        )
        .await?;
        assert_eq!(rows, ["16"]);
        let plan = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(true)
            .to_string();
        assert_eq!(plan.contains("HaloChunkExec:"), !disabled, "{plan}");
        assert!(!plan.contains("HaloFinalizeExec:"), "{plan}");

        for (query, expected, ordinary_aggregate) in [
            (
                "SELECT ord, value, cls, seq_no
                 FROM unpartitioned_halo_events MATCH_RECOGNIZE (
                     ORDER BY ord
                     MEASURES CLASSIFIER() AS cls, MATCH_SEQUENCE_NUMBER() AS seq_no
                     ALL ROWS PER MATCH
                     PATTERN (A B) DEFINE A AS ord % 2 = 0, B AS ord % 2 = 1
                 ) ORDER BY ord DESC",
                (0..32)
                    .rev()
                    .map(|ord| {
                        format!(
                            "{ord} {} {} {}",
                            ord + 1,
                            if ord % 2 == 0 { "A" } else { "B" },
                            ord % 2 + 1
                        )
                    })
                    .collect::<Vec<_>>(),
                false,
            ),
            (
                "SELECT start_ord, end_ord, match_rows, total
                 FROM unpartitioned_halo_events MATCH_RECOGNIZE (
                     ORDER BY ord
                     MEASURES FIRST(A.ord) AS start_ord, LAST(B.ord) AS end_ord,
                         COUNT(*) AS match_rows, SUM(DISTINCT value) AS total
                     ONE ROW PER MATCH
                     PATTERN (A B) DEFINE A AS ord % 2 = 0, B AS ord % 2 = 1
                 ) ORDER BY start_ord DESC",
                (0..16)
                    .rev()
                    .map(|number| {
                        let start = number * 2;
                        format!("{start} {} 2 {}", start + 1, start * 2 + 3)
                    })
                    .collect(),
                true,
            ),
        ] {
            let (rows, plan) =
                run_query_with_plan(&context, query, "unordered Halo output").await?;
            assert_eq!(rows, expected, "disabled={disabled}: {query}");
            let plan = datafusion::physical_plan::displayable(plan.as_ref())
                .indent(true)
                .to_string();
            assert_eq!(plan.contains("HaloChunkExec:"), !disabled, "{plan}");
            assert!(!plan.contains("HaloFinalizeExec:"), "{plan}");
            assert_eq!(
                plan.contains("AggregateExec:"),
                ordinary_aggregate,
                "{plan}"
            );
            if ordinary_aggregate {
                // No public MATCH_NUMBER: private_groups adds the chunk key to
                // the per-match aggregate, keeping chunk-local ordinals distinct.
                assert_eq!(
                    plan.lines().any(|line| line.contains("AggregateExec:")
                        && line.contains("__mr_halo_chunk_id")),
                    !disabled,
                    "{plan}"
                );
            }
            if !disabled {
                assert!(
                    plan.contains("HaloChunkExec: core_rows=3, halo_rows=1"),
                    "{plan}"
                );
            }
            assert!(
                !plan
                    .lines()
                    .any(|line| line.contains("SortPreservingMergeExec:")
                        && line.contains("__mr_halo_chunk_id")),
                "{plan}"
            );
        }

        let (rows, plan) = run_query_with_plan(
            &context,
            "SELECT n, s FROM unpartitioned_halo_events MATCH_RECOGNIZE (
                ORDER BY ord MEASURES MATCH_NUMBER() AS n, SUM(DISTINCT B.value) AS s
                ONE ROW PER MATCH PATTERN (A B)
                DEFINE A AS ord % 2 = 0, B AS ord % 2 = 1
            ) ORDER BY n",
            "public match number through ordinary aggregation",
        )
        .await?;
        assert_eq!(
            rows,
            (1..=16)
                .map(|n| format!("{n} {}", 2 * n))
                .collect::<Vec<_>>()
        );
        let plan = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(true)
            .to_string();
        assert!(plan.contains("AggregateExec:"), "{plan}");
        assert_eq!(plan.contains("HaloFinalizeExec:"), !disabled, "{plan}");

        {
            let (rows, plan) = run_query_with_plan(
                &context,
                "SELECT start_ord, end_ord
                 FROM unpartitioned_halo_events MATCH_RECOGNIZE (
                     ORDER BY ord
                     MEASURES FIRST(A.ord) AS start_ord, LAST(B.ord) AS end_ord
                     ONE ROW PER MATCH
                     AFTER MATCH SKIP TO NEXT ROW
                     PATTERN (A B) DEFINE A AS TRUE, B AS value > FIRST(A.value)
                 ) ORDER BY start_ord",
                "Halo with bounded Incremental state",
            )
            .await?;
            assert_eq!(
                rows,
                (0..32)
                    .map(|start| format!("{start} {}", start + 1))
                    .collect::<Vec<_>>()
            );
            let plan = datafusion::physical_plan::displayable(plan.as_ref())
                .indent(true)
                .to_string();
            assert_eq!(plan.contains("HaloChunkExec:"), !disabled, "{plan}");
            assert!(plan.contains("Incremental"), "{plan}");
            assert!(!plan.contains("HaloFinalizeExec:"), "{plan}");
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn past_last_halo_preserves_complete_test_case_rows_across_cores_and_batches()
-> TestResult<()> {
    use match_recognize_test_utils::engines::test_cases::{
        SqlTestCommandHeader, parse_test_case_file,
    };
    use support::confidence::{run_query_with_plan, run_statement};

    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "test_files/execution/synthetic/support/runtime_boundaries_parallelism/runtime_boundaries_parallelism__past_last.slt",
    );
    let test_case = parse_test_case_file(&path)?;
    for batch_size in [1, 7, 8192] {
        for disabled in [false, true] {
            let mut config = MatchRecognizeConfig::default();
            config.diagnostics.disable_parallel_no_partition = disabled;
            let context = ConfidenceContextBuilder::new(batch_size, 4, config)
                .build()
                .await?;
            for command in &test_case.unowned_commands {
                run_statement(&context, &command.sql, "past-last Halo setup").await?;
            }
            for case in &test_case.cases {
                let label =
                    format!("{}: batch={batch_size}, disabled={disabled}", case.case_id);
                for command in &case.commands {
                    match command.header {
                        SqlTestCommandHeader::Statement { ok: true, .. } => {
                            run_statement(&context, &command.sql, &label).await?;
                        }
                        SqlTestCommandHeader::Query { .. } => {
                            let expected = test_case.lines[command.sql_range.end + 1..]
                                .iter()
                                .take_while(|line| !line.is_empty())
                                .cloned()
                                .collect::<Vec<_>>();
                            let (rows, plan) =
                                run_query_with_plan(&context, &command.sql, &label)
                                    .await?;
                            assert_eq!(rows, expected, "{label}");
                            let plan =
                                datafusion::physical_plan::displayable(plan.as_ref())
                                    .indent(true)
                                    .to_string();
                            for node in ["HaloChunkExec:", "HaloFinalizeExec:"] {
                                assert_eq!(
                                    plan.contains(node),
                                    !disabled,
                                    "{label}: {node}\n{plan}"
                                );
                            }
                        }
                        _ => panic!("unexpected command in {}", case.case_id),
                    }
                }
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn past_last_halo_keeps_unproved_and_overlapping_starts_on_the_ordinary_route()
-> TestResult<()> {
    use support::confidence::{run_query_with_plan, run_statement};

    let mut config = MatchRecognizeConfig::default();
    config.scheduler.parallel_no_partition_min_rows_per_task = 4;
    let context = ConfidenceContextBuilder::new(2, 4, config).build().await?;
    run_statement(
        &context,
        "CREATE TABLE halo_rejection_events AS
         SELECT i AS ord,
                CASE WHEN i BETWEEN 3 AND 5 THEN 0 WHEN i = 6 THEN 1 ELSE i % 3 END AS value
         FROM generate_series(0, 20) t(i)",
        "past-last rejection input",
    )
    .await?;
    for (name, pattern, definitions) in [
        (
            "overlapping guards",
            "A B",
            "A AS value >= 0, B AS value > 0",
        ),
        ("default TRUE", "A B", "A AS value = 0"),
        (
            "unknown relation",
            "A B",
            "A AS ord % 2 = 0, B AS value = 1",
        ),
        (
            "interior start",
            "A{1,2} B",
            "A AS value = 0, B AS value = 1",
        ),
        (
            "variable repeated prefix",
            "A{2,3} B",
            "A AS value = 0, B AS value = 1",
        ),
        (
            "overlapping suffix and prefix",
            "A B A",
            "A AS ord % 2 = 0, B AS ord % 2 = 1",
        ),
        (
            "contained alternative",
            "A B | B",
            "A AS value = 0, B AS value = 1",
        ),
        ("nullable prefix", "A? B", "A AS value = 0, B AS value = 1"),
        ("nullable pattern", "A?", "A AS value = 0"),
        (
            "unbounded pattern",
            "A B+",
            "A AS value = 0, B AS value = 1",
        ),
        (
            "permuted starts",
            "PERMUTE(A, B)",
            "A AS value = 0, B AS value = 1",
        ),
    ] {
        let query = format!(
            "SELECT ord, value, match_no, cls, seq_no
             FROM halo_rejection_events MATCH_RECOGNIZE (
                 ORDER BY ord
                 MEASURES MATCH_NUMBER() AS match_no, CLASSIFIER() AS cls,
                     MATCH_SEQUENCE_NUMBER() AS seq_no
                 ALL ROWS PER MATCH
                 PATTERN ({pattern}) DEFINE {definitions}
             ) ORDER BY match_no, seq_no"
        );
        let (rows, plan) = run_query_with_plan(&context, &query, name).await?;
        let plan = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(true)
            .to_string();
        assert_no_halo(&plan, name);
        if name == "variable repeated prefix" {
            assert_eq!(
                rows,
                ["3 0 1 A 1", "4 0 1 A 2", "5 0 1 A 3", "6 1 1 B 4"],
                "{name}"
            );
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn past_last_halo_resets_numbers_at_nullable_keys_and_preserves_boundary_rows()
-> TestResult<()> {
    use support::confidence::run_query_with_plan;

    let query = "
SELECT device, ts, value, match_no, cls, seq_no
FROM keyed_halo_events MATCH_RECOGNIZE (
    PARTITION BY device ORDER BY ts
    MEASURES MATCH_NUMBER() AS match_no, CLASSIFIER() AS cls,
        MATCH_SEQUENCE_NUMBER() AS seq_no
    ALL ROWS PER MATCH
    PATTERN (A B) DEFINE A AS value = 3, B AS value = 4
)
ORDER BY device NULLS FIRST, match_no, seq_no";
    let mut expected = Vec::new();
    let mut expected_without_numbers = Vec::new();
    for device in ["NULL", "20"] {
        for (number, start) in [3, 11, 19, 27].into_iter().enumerate() {
            expected.push(format!("{device} {start} 3 {} A 1", number + 1));
            expected.push(format!("{device} {} 4 {} B 2", start + 1, number + 1));
            expected_without_numbers.push(format!("{device} {start} 3 A 1"));
            expected_without_numbers.push(format!("{device} {} 4 B 2", start + 1));
        }
    }
    for disabled in [false, true] {
        let context = setup_keyed_halo_context(
            disabled,
            Some(KeyedHaloStatisticsHint {
                rows: 105,
                distinct_keys: 3,
                distinct_shards: Precision::Absent,
            }),
            &["device", "ts"],
            1,
            false,
        )
        .await?;
        context
            .sql("SET datafusion.execution.target_partitions = '8'")
            .await?
            .collect()
            .await?;
        let (rows, plan) =
            run_query_with_plan(&context, query, "keyed past-last Halo").await?;
        assert_eq!(rows, expected, "disabled={disabled}");
        let plan = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(true)
            .to_string();
        assert_eq!(plan.contains("HaloChunkExec:"), !disabled, "{plan}");
        assert_eq!(plan.contains("HaloFinalizeExec:"), !disabled, "{plan}");

        for (query, expected) in [
            (
                "SELECT device, ts, value, cls, seq_no
                 FROM keyed_halo_events MATCH_RECOGNIZE (
                     PARTITION BY device ORDER BY ts
                     MEASURES CLASSIFIER() AS cls, MATCH_SEQUENCE_NUMBER() AS seq_no
                     ALL ROWS PER MATCH
                     PATTERN (A B) DEFINE A AS value = 3, B AS value = 4
                 ) ORDER BY device NULLS FIRST, ts",
                expected_without_numbers.clone(),
            ),
            (
                "SELECT device, COUNT(*), SUM(value)
                 FROM keyed_halo_events MATCH_RECOGNIZE (
                     PARTITION BY device ORDER BY ts
                     ALL ROWS PER MATCH
                     PATTERN (A B) DEFINE A AS value = 3, B AS value = 4
                 ) GROUP BY device ORDER BY device NULLS FIRST",
                vec!["NULL 8 28".into(), "20 8 28".into()],
            ),
        ] {
            let (rows, plan) =
                run_query_with_plan(&context, query, "keyed Halo without numbering")
                    .await?;
            assert_eq!(rows, expected, "disabled={disabled}");
            let plan = datafusion::physical_plan::displayable(plan.as_ref())
                .indent(true)
                .to_string();
            assert_eq!(plan.contains("HaloChunkExec:"), !disabled, "{plan}");
            assert!(!plan.contains("HaloFinalizeExec:"), "{plan}");
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn disjoint_bounded_tail_preserves_compressed_lane_route() -> TestResult<()> {
    use support::confidence::{
        match_recognize_line, matcher_metric, run_query_with_plan,
    };

    const QUERY: &str = "
SELECT match_no, start_ord, end_ord, c_rows, tail_rows
FROM strategy_possessive_lane_events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(C.ord) AS start_ord,
        LAST(ord) AS end_ord,
        COUNT(C.*) AS c_rows,
        COUNT(*) - COUNT(C.*) AS tail_rows
    ONE ROW PER MATCH
    PATTERN (C+ (A|B){1,2})
    DEFINE C AS band = 5, A AS band = 8, B AS band = 1
)
ORDER BY match_no";

    for batch_size in [1, 8192] {
        let ctx = setup_context(batch_size, 1, StrategyConfig::Default).await?;
        let (rows, plan) =
            run_query_with_plan(&ctx, QUERY, "disjoint bounded tail").await?;
        assert_eq!(
            rows,
            [
                "1 2 5 2 2",
                "2 6 8 1 2",
                "3 10 12 1 2",
                "4 13 15 1 2",
                "5 16 19 2 2",
                "6 20 22 2 1",
            ],
            "batch_size={batch_size}"
        );
        let analyzed = DisplayableExecutionPlan::with_metrics(plan.as_ref())
            .indent(true)
            .to_string();
        let matcher = match_recognize_line(&analyzed);
        assert!(
            matcher.contains("pattern=[C++ (A|B){1,2}]"),
            "the unbounded prefix must promote while the bounded tail stays greedy\n{analyzed}"
        );
        // The unbounded prefix needs fixed compressed cycle storage. A
        // finite tail must not add controls that force per-row arena paths.
        for metric in ["route.scan.specialized", "route.path.compact"] {
            assert!(matcher_metric(plan.as_ref(), metric) > 0, "{analyzed}");
        }
        for metric in ["route.scan.generic", "route.path.ordinary"] {
            assert_eq!(matcher_metric(plan.as_ref(), metric), 0, "{analyzed}");
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn nullable_body_repetition_before_disjoint_suffix_keeps_valid_matches()
-> TestResult<()> {
    use support::confidence::{match_recognize_line, run_query_with_plan};

    const QUERY: &str = "
WITH events(part, ord, tag) AS (
    VALUES
        (1, 1, 1),
        (1, 2, 3),
        (2, 1, 2),
        (2, 2, 3),
        (3, 1, 3),
        (4, 1, 1),
        (4, 2, 2),
        (4, 3, 1),
        (4, 4, 3)
)
SELECT part, match_no, start_ord, end_ord, a_cnt, b_cnt
FROM events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(ord) AS start_ord,
        LAST(ord) AS end_ord,
        COUNT(A.*) AS a_cnt,
        COUNT(B.*) AS b_cnt
    ONE ROW PER MATCH
    PATTERN ((A? B?)+ C)
    DEFINE A AS tag = 1, B AS tag = 2, C AS tag = 3
)
ORDER BY part, match_no";

    for batch_size in [1, 8192] {
        let ctx =
            ConfidenceContextBuilder::new(batch_size, 1, MatchRecognizeConfig::default())
                .build()
                .await?;
        let (rows, plan) =
            run_query_with_plan(&ctx, QUERY, "nullable body before disjoint suffix")
                .await?;
        assert_eq!(
            rows,
            ["1 1 1 2 1 0", "2 1 1 2 0 1", "3 1 1 1 0 0", "4 1 1 4 2 1",],
            "batch_size={batch_size}"
        );
        let analyzed = DisplayableExecutionPlan::with_metrics(plan.as_ref())
            .indent(true)
            .to_string();
        let matcher = match_recognize_line(&analyzed);
        assert!(
            matcher.contains("pattern=[(A? B?)+ C]") && !matcher.contains("++"),
            "nullable repetition body must not promote to possessive\n{analyzed}"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn optimistic_static_lane_fallback_survives_heads_and_resets_at_next_key()
-> TestResult<()> {
    use support::confidence::{matcher_metric, run_query_with_plan, run_statement};

    let context = ConfidenceContextBuilder::new(7, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    run_statement(
        &context,
        "SET datafusion.execution.coalesce_batches = false",
        "keep the small input batches",
    )
    .await?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("part", DataType::Int64, false),
        Field::new("ord", DataType::Int64, false),
        Field::new("tag", DataType::Int64, false),
    ]));
    // Two histories exceed the speculative slab in one key. Only the first
    // may retry; the short match under the next key must start on Lane again.
    let mut long_match = vec![0_i64];
    long_match.extend([1, 2].repeat(128));
    long_match.push(3);
    let match_rows = long_match.len();
    // Nonstarters span physical heads before/between matches and across the
    // logical-key boundary; the batched start guard must stop at that boundary.
    let gap = 10;
    let mut tags = vec![4; gap];
    tags.extend_from_slice(&long_match);
    tags.extend(std::iter::repeat_n(4, gap));
    let second_start = tags.len();
    tags.extend_from_slice(&long_match);
    tags.extend(std::iter::repeat_n(4, gap));
    let first_key_rows = tags.len();
    tags.extend(std::iter::repeat_n(4, gap));
    tags.extend([0, 1, 2, 3]);
    let second_key_rows = gap + 4;
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(
                std::iter::repeat_n(1, first_key_rows)
                    .chain(std::iter::repeat_n(2, second_key_rows)),
            )),
            Arc::new(Int64Array::from_iter_values(
                (0..first_key_rows as i64).chain(0..second_key_rows as i64),
            )),
            Arc::new(Int64Array::from(tags)),
        ],
    )?;
    let batches = (0..batch.num_rows())
        .step_by(7)
        .map(|offset| batch.slice(offset, 7.min(batch.num_rows() - offset)))
        .collect();
    let table = MemTable::try_new(schema, vec![batches])?.with_sort_order(vec![vec![
        col("part").sort(true, false),
        col("ord").sort(true, false),
    ]]);
    context.register_table("lane_retry_events", Arc::new(table))?;
    let (rows, plan) = run_query_with_plan(
        &context,
        "SELECT part, match_no, first_ord, last_ord, match_rows
         FROM lane_retry_events MATCH_RECOGNIZE (
             PARTITION BY part ORDER BY ord
             MEASURES MATCH_NUMBER() AS match_no, FIRST(A.ord) AS first_ord,
                 LAST(D.ord) AS last_ord, COUNT(*) AS match_rows
             ONE ROW PER MATCH
             PATTERN (A (B+ C)+ D)
             DEFINE A AS tag = 0, B AS tag = 1, C AS tag = 2, D AS tag = 3
         ) ORDER BY part, match_no",
        "sticky static Lane fallback",
    )
    .await?;
    assert_eq!(
        rows,
        [
            format!("1 1 {gap} {} {match_rows}", gap + match_rows - 1),
            format!(
                "1 2 {second_start} {} {match_rows}",
                second_start + match_rows - 1
            ),
            format!("2 1 {gap} {} 4", gap + 3),
        ]
    );
    assert_eq!(matcher_metric(plan.as_ref(), "route.scan.specialized"), 2);
    assert!(matcher_metric(plan.as_ref(), "route.scan.generic") > 0);
    assert!(matcher_metric(plan.as_ref(), "input_batches") > 1);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn mandatory_anchor_wrappers_prune_before_physical_compilation() -> TestResult<()> {
    use support::confidence::{
        match_recognize_line, matcher_metric, run_query_with_plan,
    };

    for disable_pruning in [false, true] {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_pattern_optimizer = disable_pruning;
        config.diagnostics.disable_statistics_absence_pruning = disable_pruning;
        let ctx = setup_with_config(2, 1, config).await?;
        for (pattern, definitions, impossible) in [
            ("A (^)", "A AS true", true),
            ("($) A", "A AS true", true),
            ("A (^|^)", "A AS true", true),
            ("A (B? ^)", "A AS true, B AS true", true),
            ("(^ A){2}", "A AS true", true),
            ("A{200000} (^)", "A AS true", true),
            ("A (^)?", "A AS true", false),
            ("A (^ B{200000})?", "A AS true, B AS true", false),
        ] {
            let query = format!(
                "SELECT COUNT(*) FROM strategy_partitioned_runs MATCH_RECOGNIZE (
                     PARTITION BY part ORDER BY ord
                     PATTERN ({pattern}) DEFINE {definitions})"
            );
            let label = format!("{pattern}, disable_pruning={disable_pruning}");
            let (rows, plan) = run_query_with_plan(&ctx, &query, &label).await?;
            assert_eq!(rows, [if impossible { "0" } else { "18" }], "{label}");
            let analyzed = DisplayableExecutionPlan::with_metrics(plan.as_ref())
                .indent(true)
                .to_string();
            let matcher = match_recognize_line(&analyzed);
            assert_eq!(
                matcher.contains("normalized_pattern=[never]"),
                impossible,
                "{label}\n{analyzed}"
            );
            if impossible {
                assert_eq!(
                    matcher_metric(plan.as_ref(), "matches_emitted"),
                    0,
                    "{label}\n{analyzed}"
                );
            }
        }
        let rows = run_query_lines(
            &ctx,
            "SELECT COUNT(*) FROM strategy_partitioned_runs MATCH_RECOGNIZE (
                 PARTITION BY part ORDER BY ord
                 PATTERN (A? (^ B | C))
                 DEFINE A AS ord = 2, B AS ord = 1, C AS false)",
            "start-anchored arm after a nullable prefix",
        )
        .await?;
        assert_eq!(rows, ["2"], "disable_pruning={disable_pruning}");
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn partition_key_limit_does_not_truncate_matcher_input() -> TestResult<()> {
    use support::confidence::run_query_with_plan;

    for target_partitions in [1, 4] {
        let ctx = setup_context(8192, target_partitions, StrategyConfig::Default).await?;
        for (query, expected_rows, child_fetch) in [
            (PARTITION_KEY_LIMIT_QUERY, &["1", "1", "1"][..], None),
            (EXPLICIT_CHILD_LIMIT_QUERY, &["1", "1"][..], Some("fetch=4")),
        ] {
            let (rows, plan) = run_query_with_plan(&ctx, query, query).await?;
            assert_eq!(
                rows,
                sorted_rows(expected_rows),
                "{target_partitions} target partitions\n{query}"
            );
            let display = datafusion::physical_plan::displayable(plan.as_ref())
                .indent(true)
                .to_string();
            let (above_matcher, matcher_and_input) = display
                .split_once("MatchRecognizePatternExec:")
                .expect("physical plan should include a MatchRecognizePatternExec");
            let (matcher_line, matcher_input) = matcher_and_input
                .split_once('\n')
                .unwrap_or((matcher_and_input, ""));
            assert!(
                above_matcher.contains("fetch=3") || matcher_line.contains("fetch=3"),
                "outer LIMIT should remain above or on the matcher with {target_partitions} target partitions\n{display}"
            );
            let expected_input = match child_fetch {
                Some(fetch) => {
                    matcher_input.contains(fetch) && !matcher_input.contains("fetch=3")
                }
                None => !matcher_input.contains("fetch="),
            };
            assert!(
                expected_input,
                "expected child fetch {child_fetch:?} with {target_partitions} target partitions\n{display}"
            );
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn repeated_physical_optimization_keeps_fetch_above_matcher() -> TestResult<()> {
    use datafusion::physical_plan::ExecutionPlanProperties;

    let ctx = setup_context(8192, 4, StrategyConfig::Default).await?;
    let plan = ctx
        .sql(PARTITION_KEY_LIMIT_QUERY)
        .await?
        .create_physical_plan()
        .await?;
    let initial_partitions = plan.output_partitioning().partition_count();
    let state = ctx.state();
    let plan = DefaultPhysicalPlanner::default().optimize_physical_plan(
        plan,
        &state,
        |_, _| {},
    )?;
    let display = format!(
        "{}",
        datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
    );
    let (_, matcher_and_input) = display
        .split_once("MatchRecognizePatternExec:")
        .expect("reoptimized plan should retain its matcher");
    let (_, matcher_input) = matcher_and_input
        .split_once('\n')
        .unwrap_or((matcher_and_input, ""));
    assert!(
        !matcher_input.contains("fetch="),
        "reoptimization must not recreate an input fetch\n{display}"
    );
    assert_eq!(
        plan.output_partitioning().partition_count(),
        initial_partitions,
        "reoptimization must not fan out a fetched matcher\n{display}"
    );

    let output = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;
    assert_eq!(
        output.iter().map(|batch| batch.num_rows()).sum::<usize>(),
        3
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn bounded_no_partition_plan_uses_halo_topology_unless_disabled() -> TestResult<()>
{
    let case = strategy_cases()
        .iter()
        .find(|case| case.name == "no_partition_bounded_overlap")
        .expect("bounded no-partition strategy case should exist");

    let halo_ctx =
        setup_context(2, 4, StrategyConfig::ParallelThresholdConfigured).await?;
    let halo_explain =
        explain_text(&halo_ctx, case.query, "halo topology enabled").await?;
    assert_halo_plan_topology(&halo_explain, 2);

    let disabled_ctx =
        setup_context(2, 4, StrategyConfig::DisableParallelNoPartition).await?;
    let disabled_explain =
        explain_text(&disabled_ctx, case.query, "halo topology disabled").await?;
    assert_eq!(
        disabled_explain
            .matches("MatchRecognizePatternExec:")
            .count(),
        1,
        "disabled halo plan should retain one ordinary matcher\n{disabled_explain}"
    );
    for unexpected in ["HaloFinalizeExec:", "HaloChunkExec:", "__mr_halo_chunk_id"] {
        assert!(
            !disabled_explain.contains(unexpected),
            "disabled halo plan unexpectedly contained {unexpected}\n{disabled_explain}"
        );
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn unpartitioned_halo_requires_multiple_workers_and_useful_cores() -> TestResult<()>
{
    for (match_rows, configured_core) in [(2, 4), (4, 2)] {
        // The planner raises undersized cores to the maximum match length.
        let core_rows = configured_core.max(match_rows);
        for rows in [
            0,
            match_rows - 1,
            match_rows,
            core_rows + match_rows - 1,
            core_rows + match_rows,
            13,
        ] {
            for workers in [1, 4] {
                let query =
                    unpartitioned_halo_query(&format!("A{{{match_rows}}}"), "value >= 0");
                let label = format!(
                    "rows={rows}, match_rows={match_rows}, core={configured_core}, workers={workers}"
                );
                let automatic = setup_unpartitioned_halo_context(
                    rows,
                    workers,
                    configured_core,
                    Precision::Exact(rows),
                    false,
                )
                .await?;
                let (actual, plan) =
                    collect_halo_rows_with_plan(&automatic, &query).await?;
                let plan = datafusion::physical_plan::displayable(plan.as_ref())
                    .indent(true)
                    .to_string();
                let useful_starts = rows.saturating_sub(match_rows - 1);
                if workers > 1 && useful_starts > core_rows {
                    assert_eq!(
                        plan.matches("HaloChunkExec:").count(),
                        1,
                        "{label}\n{plan}"
                    );
                    let chunk = plan
                        .lines()
                        .find(|line| line.contains("HaloChunkExec:"))
                        .expect("checked for one HaloChunkExec");
                    assert!(
                        chunk
                            .contains(&format!("HaloChunkExec: core_rows={core_rows}, ")),
                        "{label}\n{plan}"
                    );
                } else {
                    assert_no_halo(&plan, &label);
                }
                let ordinary = setup_unpartitioned_halo_context(
                    rows,
                    workers,
                    configured_core,
                    Precision::Exact(rows),
                    true,
                )
                .await?;
                let expected = (0..useful_starts)
                    .map(|start| {
                        (
                            (start + 1) as i64,
                            start as i64,
                            (start + match_rows - 1) as i64,
                        )
                    })
                    .collect::<Vec<_>>();
                assert_eq!(actual, expected, "automatic {label}");
                assert_eq!(
                    collect_halo_rows(&ordinary, &query).await?,
                    expected,
                    "ordinary {label}"
                );
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn unpartitioned_halo_gates_patterns_longer_than_the_session_batch()
-> TestResult<()> {
    for match_rows in [4, 5] {
        for rows in [match_rows + 3, match_rows + 16] {
            let query =
                unpartitioned_halo_query(&format!("A{{{match_rows}}}"), "value >= 0");
            let expected = (0..rows - match_rows + 1)
                .map(|start| {
                    (
                        (start + 1) as i64,
                        start as i64,
                        (start + match_rows - 1) as i64,
                    )
                })
                .collect::<Vec<_>>();
            for workers in [1, 4] {
                let label = format!(
                    "rows={rows}, match_rows={match_rows}, batch=4, workers={workers}"
                );
                let automatic = setup_unpartitioned_halo_context(
                    rows,
                    workers,
                    16,
                    Precision::Exact(rows),
                    false,
                )
                .await?;
                let (actual, plan) =
                    collect_halo_rows_with_plan(&automatic, &query).await?;
                let plan = datafusion::physical_plan::displayable(plan.as_ref())
                    .indent(true)
                    .to_string();
                if workers > 1 && rows - match_rows + 1 > 16 {
                    assert_eq!(
                        plan.matches("HaloChunkExec:").count(),
                        1,
                        "{label}\n{plan}"
                    );
                    let ordinary = setup_unpartitioned_halo_context(
                        rows,
                        workers,
                        16,
                        Precision::Exact(rows),
                        true,
                    )
                    .await?;
                    assert_eq!(
                        collect_halo_rows(&ordinary, &query).await?,
                        expected,
                        "ordinary {label}"
                    );
                } else {
                    assert_no_halo(&plan, &label);
                }
                assert_eq!(actual, expected, "automatic {label}");
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn unpartitioned_halo_keeps_unknown_and_inexact_counts() -> TestResult<()> {
    let query = unpartitioned_halo_query("A{2}", "value >= 0");
    let expected = (0i64..10)
        .map(|start| (start + 1, start, start + 1))
        .collect::<Vec<_>>();
    for statistics in [Precision::Absent, Precision::Inexact(1)] {
        for workers in [1, 4] {
            let label = format!("statistics={statistics:?}, workers={workers}");
            let automatic =
                setup_unpartitioned_halo_context(11, workers, 16, statistics, false)
                    .await?;
            let (actual, plan) = collect_halo_rows_with_plan(&automatic, &query).await?;
            let plan = datafusion::physical_plan::displayable(plan.as_ref())
                .indent(true)
                .to_string();
            if workers > 1 {
                assert_eq!(plan.matches("HaloChunkExec:").count(), 1, "{label}\n{plan}");
                let ordinary =
                    setup_unpartitioned_halo_context(11, workers, 16, statistics, true)
                        .await?;
                assert_eq!(
                    collect_halo_rows(&ordinary, &query).await?,
                    expected,
                    "ordinary {label}"
                );
            } else {
                assert_no_halo(&plan, &label);
            }
            assert_eq!(actual, expected, "automatic {label}");
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn halo_prefers_acceptance_before_a_later_alternation_branch() -> TestResult<()> {
    let rows = 33;
    let query = "
SELECT match_no, start_ord, end_ord
FROM unpartitioned_halo_events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no,
        FIRST(ord) AS start_ord, LAST(ord) AS end_ord
    ONE ROW PER MATCH
    AFTER MATCH SKIP TO NEXT ROW
    PATTERN (A (B? | C))
    DEFINE A AS ord % 2 = 1, B AS value < 0, C AS ord % 2 = 0
)
ORDER BY match_no";
    let halo =
        setup_unpartitioned_halo_context(rows, 4, 4, Precision::Exact(rows), false)
            .await?;
    let ordinary =
        setup_unpartitioned_halo_context(rows, 4, 4, Precision::Exact(rows), true)
            .await?;
    let halo_plan = explain_text(&halo, query, "Halo nullable branch preference").await?;
    assert_halo_plan_topology(&halo_plan, 1);
    let ordinary_plan =
        explain_text(&ordinary, query, "ordinary nullable branch preference").await?;
    assert_no_halo(&ordinary_plan, "ordinary nullable branch preference");

    // B never qualifies, so its earlier optional branch accepts immediately
    // after A. The later C branch must lose, including when A is at the final
    // position of a four-row core and C comes from the duplicated Halo suffix.
    let expected = (1..rows as i64)
        .step_by(2)
        .enumerate()
        .map(|(number, start)| (number as i64 + 1, start, start))
        .collect::<Vec<_>>();
    let halo_rows = collect_halo_rows(&halo, query).await?;
    let ordinary_rows = collect_halo_rows(&ordinary, query).await?;
    assert_eq!(halo_rows, expected, "Halo must select only the A row");
    assert_eq!(
        ordinary_rows, expected,
        "ordinary execution must select only the A row"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn unpartitioned_halo_rejects_zero_core_before_profitability_checks()
-> TestResult<()> {
    let query = unpartitioned_halo_query("A{2}", "value >= 0");
    for workers in [1, 4] {
        let context =
            setup_unpartitioned_halo_context(2, workers, 0, Precision::Exact(2), false)
                .await?;
        let error = context
            .sql(&query)
            .await?
            .create_physical_plan()
            .await
            .expect_err("an eligible unpartitioned query must reject a zero core");
        assert!(
            error.to_string().contains(
                "parallel_no_partition_min_rows_per_task must be greater than zero"
            ),
            "workers={workers}: {error}"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn keyed_halo_treats_inexact_statistics_only_as_routing_hints() -> TestResult<()> {
    check_keyed_halo_inexact_statistics(
        &keyed_halo_query(false, "value >= 0"),
        &keyed_halo_query(true, "value >= 0"),
        |composite| keyed_halo_expected_rows(composite, |_, _| true),
    )
    .await
}

#[tokio::test(flavor = "multi_thread")]
async fn keyed_halo_gate_keeps_ineligible_inputs_on_the_ordinary_route() -> TestResult<()>
{
    check_keyed_halo_ineligible_inputs(
        &keyed_halo_query(false, "value >= 0"),
        &keyed_halo_query(true, "value >= 0"),
    )
    .await
}

#[tokio::test(flavor = "multi_thread")]
async fn execution_strategy_outputs_match_literals_across_variants() -> TestResult<()> {
    for variant in execution_variants() {
        let ctx = setup_context(
            variant.batch_size,
            variant.target_partitions,
            variant.config,
        )
        .await?;
        for case in strategy_cases() {
            let label = format!("{} {}", case.name, variant.name);
            let rows = run_query_lines(&ctx, case.query, &label).await?;
            assert_eq!(rows, case.expected_rows, "{label}");
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn terminal_suffix_reuse_preserves_skip_output_and_navigation_contracts()
-> TestResult<()> {
    use support::confidence::{matcher_metric, run_query_with_plan};

    for batch_size in [1, 8192] {
        let direct = setup_context(batch_size, 1, StrategyConfig::Default).await?;
        let general = setup_context(batch_size, 1, StrategyConfig::NoCompact).await?;
        for overlap in [false, true] {
            let b = if overlap {
                "tag IN ('A', 'B')"
            } else {
                "tag = 'B'"
            };
            for skip in ["TO NEXT ROW", "PAST LAST ROW"] {
                for (rows, measures) in [
                    (
                        "ONE ROW PER MATCH",
                        "MATCH_NUMBER() AS n, FIRST(ord) AS f, LAST(ord) AS l, COUNT(*) AS c, COUNT(A.*) AS a, COUNT(B.*) AS b, FIRST(A.qty) AS af, LAST(A.qty) AS al, FIRST(B.qty) AS bf, LAST(B.qty) AS bl",
                    ),
                    (
                        "ONE ROW PER MATCH",
                        "MATCH_NUMBER() AS n, SUM(qty) AS s, SUM(A.qty) AS a, FIRST(A.qty, 1) AS f, LAST(B.qty, 1) AS l, PREV(FIRST(qty)) AS p, NEXT(LAST(qty)) AS x, COUNT(A.*) + COUNT(B.*) AS u",
                    ),
                    (
                        "ALL ROWS PER MATCH SHOW EMPTY MATCHES",
                        "MATCH_NUMBER() AS n, CLASSIFIER() AS cls, COUNT(*) AS c, SUM(qty) AS s, FIRST(A.qty) AS f, LAST(B.qty) AS l, PREV(qty) AS p, NEXT(qty) AS x",
                    ),
                    (
                        "ALL ROWS PER MATCH OMIT EMPTY MATCHES",
                        "MATCH_NUMBER() AS n, COUNT(*) AS c",
                    ),
                    (
                        "ALL ROWS PER MATCH WITH UNMATCHED ROWS",
                        "MATCH_NUMBER() AS n, CLASSIFIER() AS cls, COUNT(*) AS c",
                    ),
                    (
                        "ALL ROWS PER MATCH WITH UNMATCHED ROWS",
                        "MATCH_NUMBER() AS n, COUNT(*) AS c",
                    ),
                ] {
                    let query = format!(
                        "SELECT * FROM strategy_partitioned_runs MATCH_RECOGNIZE (
                        PARTITION BY part ORDER BY ord MEASURES {measures} {rows}
                        AFTER MATCH SKIP {skip} PATTERN ((A|B)+)
                        DEFINE A AS tag = 'A', B AS {b})"
                    );
                    let expected =
                        run_query_lines_sorted(&general, &query, "general suffix oracle")
                            .await
                            .unwrap_or_else(|error| panic!("{query}: {error}"));
                    let actual =
                        run_query_lines_sorted(&direct, &query, "suffix measures")
                            .await?;
                    assert_eq!(actual, expected, "batch_size={batch_size}: {query}");
                }
            }
        }
        // SUBSET remains unsupported by the SQL adapter (see SQL reference).
        for ctx in [&direct, &general] {
            let error = ctx.sql("SELECT * FROM strategy_partitioned_runs MATCH_RECOGNIZE (
                ORDER BY ord PATTERN ((A|B)+) SUBSET U = (A,B) DEFINE A AS TRUE, B AS TRUE)")
                .await.expect_err("SUBSET must retain its parser error");
            assert!(
                error
                    .to_string()
                    .contains("Expected: DEFINE, found: SUBSET")
            );
        }
        // Evaluation-mode keywords are likewise unsupported; ONE ROW summaries
        // and ALL ROWS running measures above exercise the implemented modes.
        for modifier in ["RUNNING", "FINAL"] {
            let query = format!(
                "SELECT * FROM strategy_partitioned_runs MATCH_RECOGNIZE (
                ORDER BY ord MEASURES {modifier} LAST(qty) AS v ONE ROW PER MATCH
                PATTERN (A+) DEFINE A AS TRUE)"
            );
            for ctx in [&direct, &general] {
                let error = ctx.sql(&query).await.expect_err("unsupported modifier");
                assert!(error.to_string().contains("Expected: PATTERN, found: ("));
            }
        }
        // Named skips advance into a suffix, then reject a non-advancing or absent
        // variable exactly as the ordinary execution path does.
        for skip in ["TO FIRST B", "TO LAST B", "TO FIRST C", "TO LAST C"] {
            let query = format!(
                "SELECT * FROM strategy_partitioned_runs MATCH_RECOGNIZE (
                PARTITION BY part ORDER BY ord MEASURES COUNT(*) AS n ONE ROW PER MATCH
                AFTER MATCH SKIP {skip} PATTERN ((A|B|C)+)
                DEFINE A AS tag = 'A', B AS tag = 'B', C AS FALSE)"
            );
            let expected = general
                .sql(&query)
                .await?
                .collect()
                .await
                .unwrap_err()
                .to_string();
            let actual = direct
                .sql(&query)
                .await?
                .collect()
                .await
                .unwrap_err()
                .to_string();
            assert_eq!(actual, expected, "batch_size={batch_size}, skip={skip}");
        }
        // The terminating row demands a fallible predicate before any winner
        // can be selected. Reuse must not turn this into a successful prefix.
        let query = "SELECT * FROM strategy_partitioned_runs MATCH_RECOGNIZE (
            PARTITION BY part ORDER BY ord MEASURES COUNT(*) AS n ONE ROW PER MATCH
            AFTER MATCH SKIP TO NEXT ROW PATTERN (A+)
            DEFINE A AS 10 / (qty - 4) <> 0)";
        let expected = general
            .sql(query)
            .await?
            .collect()
            .await
            .unwrap_err()
            .to_string();
        let actual = direct
            .sql(query)
            .await?
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(actual, expected);

        if batch_size == 8192 {
            let query = "SELECT part, n, a, b FROM strategy_partitioned_runs MATCH_RECOGNIZE (
                PARTITION BY part ORDER BY ord MEASURES COUNT(*) AS n, COUNT(A.*) AS a, COUNT(B.*) AS b
                ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW PATTERN ((A|B)+)
                DEFINE A AS tag = 'A', B AS tag IN ('A', 'B'))";
            let (_, plan) =
                run_query_with_plan(&direct, query, "overlapping suffix route").await?;
            assert!(matcher_metric(plan.as_ref(), "route.scan.specialized") > 0);
            assert_eq!(matcher_metric(plan.as_ref(), "route.scan.generic"), 0);
        }
    }
    Ok(())
}
