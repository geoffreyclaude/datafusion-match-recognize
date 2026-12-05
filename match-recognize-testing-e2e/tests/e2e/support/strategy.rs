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

#![allow(dead_code)]
pub(crate) use datafusion::arrow::array::{Array, ArrayRef, Int64Array};
pub(crate) use datafusion::arrow::datatypes::{DataType, Field, Schema};
pub(crate) use datafusion::arrow::record_batch::RecordBatch;
pub(crate) use datafusion::common::stats::Precision;
pub(crate) use datafusion::common::{ColumnStatistics, Statistics};
pub(crate) use datafusion::datasource::MemTable;
pub(crate) use datafusion::datasource::memory::MemorySourceConfig;
pub(crate) use datafusion::datasource::source::DataSourceExec;
pub(crate) use datafusion::execution::SessionStateBuilder;
use datafusion::physical_plan::ExecutionPlan;
pub(crate) use datafusion::physical_plan::operator_statistics::{
    ClosureStatisticsProvider, ExtendedStatistics, StatisticsRegistry, StatisticsResult,
};
pub(crate) use datafusion::prelude::{SessionConfig, SessionContext, col};
pub(crate) use datafusion_match_recognize::{
    MatchRecognizeConfig, new_match_recognize_context,
};
pub(crate) use std::collections::HashMap;
pub(crate) use std::sync::Arc;

pub(crate) use super::confidence;

pub(crate) use confidence::{
    ConfidenceContextBuilder, ConfidenceTableSetup, TestResult, explain_text,
    run_query_lines_sorted, sorted_rows,
};

pub(crate) const CREATE_PARTITIONED_RUNS_TABLE: &str = "
CREATE TABLE strategy_partitioned_runs (
    part INT,
    ord INT,
    tag VARCHAR,
    qty INT
)";

pub(crate) const INSERT_PARTITIONED_RUNS: &str = "
INSERT INTO strategy_partitioned_runs VALUES
    (1, 1, 'A', 1),
    (1, 2, 'A', 2),
    (1, 3, 'A', 3),
    (1, 4, 'X', 4),
    (1, 5, 'A', 5),
    (1, 6, 'A', 6),
    (1, 7, 'B', 7),
    (1, 8, 'C', 8),
    (1, 9, 'A', 9),
    (1, 10, 'A', 10),
    (1, 11, 'A', 11),
    (2, 1, 'X', 20),
    (2, 2, 'A', 21),
    (2, 3, 'A', 22),
    (2, 4, 'X', 23),
    (2, 5, 'A', 24),
    (2, 6, 'A', 25),
    (2, 7, 'A', 26)
";

pub(crate) const CREATE_PARTITIONED_SEQUENCE_TABLE: &str = "
CREATE TABLE strategy_partitioned_sequences (
    part INT,
    ord INT,
    tag VARCHAR,
    qty INT
)";

pub(crate) const INSERT_PARTITIONED_SEQUENCES: &str = "
INSERT INTO strategy_partitioned_sequences VALUES
    (1, 1, 'A', 10),
    (1, 2, 'B', 20),
    (1, 3, 'B', 21),
    (1, 4, 'C', 30),
    (1, 5, 'A', 11),
    (1, 6, 'B', 22),
    (1, 7, 'C', 31),
    (1, 8, 'X', 50),
    (1, 9, 'A', 12),
    (1, 10, 'B', 23),
    (1, 11, 'C', 32),
    (2, 1, 'A', 40),
    (2, 2, 'B', 41),
    (2, 3, 'C', 42),
    (2, 4, 'A', 43),
    (2, 5, 'X', 44),
    (2, 6, 'B', 45),
    (2, 7, 'C', 46)
";

pub(crate) const CREATE_POSSESSIVE_LANE_TABLE: &str = "
CREATE TABLE strategy_possessive_lane_events (
    ord INT NOT NULL,
    band INT NOT NULL,
    qty INT
)";

pub(crate) const INSERT_POSSESSIVE_LANE_EVENTS: &str = "
INSERT INTO strategy_possessive_lane_events VALUES
    (1, 8, 5),
    (2, 5, 1),
    (3, 5, 2),
    (4, 1, 5),
    (5, 8, 9),
    (6, 5, 3),
    (7, 1, 8),
    (8, 1, 9),
    (9, 8, 4),
    (10, 5, NULL),
    (11, 1, 4),
    (12, 8, 7),
    (13, 5, 1),
    (14, 1, NULL),
    (15, 8, 3),
    (16, 5, 10),
    (17, 5, 11),
    (18, 1, 4),
    (19, 8, 6),
    (20, 5, 1),
    (21, 5, 6),
    (22, 8, 0)
";

pub(crate) const CREATE_NO_PARTITION_TABLE: &str = "
CREATE TABLE strategy_no_partition_events (
    ord INT,
    tag VARCHAR,
    qty INT
)";

pub(crate) const INSERT_NO_PARTITION_EVENTS: &str = "
INSERT INTO strategy_no_partition_events VALUES
    (1, 'A', 1),
    (2, 'A', 2),
    (3, 'A', 3),
    (4, 'X', 4),
    (5, 'A', 5),
    (6, 'A', 6),
    (7, 'X', 7),
    (8, 'A', 8),
    (9, 'A', 9),
    (10, 'A', 10),
    (11, 'A', 11),
    (12, 'X', 12),
    (13, 'B', 13),
    (14, 'A', 14),
    (15, 'A', 15),
    (16, 'C', 16)
";

pub(crate) const PARTITION_KEY_LIMIT_QUERY: &str = "
SELECT part
FROM strategy_partitioned_runs
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    ONE ROW PER MATCH
    AFTER MATCH SKIP PAST LAST ROW
    PATTERN (A{2})
    DEFINE A AS TRUE
)
ORDER BY part
LIMIT 3";

pub(crate) const EXPLICIT_CHILD_LIMIT_QUERY: &str = "
WITH limited_runs AS (
    SELECT part, ord
    FROM strategy_partitioned_runs
    ORDER BY part, ord
    LIMIT 4
)
SELECT part
FROM limited_runs
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    ONE ROW PER MATCH
    AFTER MATCH SKIP PAST LAST ROW
    PATTERN (A{2})
    DEFINE A AS TRUE
)
ORDER BY part
LIMIT 3";

pub(crate) const KEYED_HALO_SOURCE_TAG: &str = "match_recognize_keyed_halo_confidence";
pub(crate) const UNPARTITIONED_HALO_SOURCE_TAG: &str =
    "match_recognize_unpartitioned_halo_confidence";

#[derive(Clone, Copy)]
pub(crate) struct KeyedHaloStatisticsHint {
    pub(crate) rows: usize,
    pub(crate) distinct_keys: usize,
    pub(crate) distinct_shards: Precision<usize>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StrategyConfig {
    Default,
    NoCompact,
    ParallelThresholdConfigured,
    DisableParallelNoPartition,
}

#[derive(Clone, Copy)]
pub(crate) struct StrategyCase {
    pub(crate) name: &'static str,
    pub(crate) query: &'static str,
    pub(crate) expected_rows: &'static [&'static str],
}

#[derive(Clone, Copy)]
pub(crate) struct ExecutionVariant {
    pub(crate) name: &'static str,
    pub(crate) batch_size: usize,
    pub(crate) target_partitions: usize,
    pub(crate) config: StrategyConfig,
}

pub(crate) fn strategy_cases() -> &'static [StrategyCase] {
    &[
        StrategyCase {
            name: "partitioned_a_plus",
            query: "
SELECT part, match_no, start_ord, end_ord, a_rows, a_qty
FROM strategy_partitioned_runs
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        LAST(A.ord) AS end_ord,
        COUNT(A.*) AS a_rows,
        CAST(COALESCE(SUM(A.qty), 0) AS BIGINT) AS a_qty
    ONE ROW PER MATCH
    PATTERN (A+)
    DEFINE
        A AS tag = 'A'
)
ORDER BY part, match_no",
            expected_rows: &[
                "1 1 1 3 3 6",
                "1 2 5 6 2 11",
                "1 3 9 11 3 30",
                "2 1 2 3 2 43",
                "2 2 5 7 3 75",
            ],
        },
        StrategyCase {
            name: "partitioned_sequence_cross_batch",
            query: "
SELECT part, match_no, start_ord, first_b_ord, end_ord, b_rows, b_qty
FROM strategy_partitioned_sequences
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        FIRST(B.ord) AS first_b_ord,
        FIRST(C.ord) AS end_ord,
        COUNT(B.*) AS b_rows,
        CAST(COALESCE(SUM(B.qty), 0) AS BIGINT) AS b_qty
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS tag = 'A',
        B AS tag = 'B',
        C AS tag = 'C'
)
ORDER BY part, match_no",
            expected_rows: &[
                "1 1 1 2 4 2 41",
                "1 2 5 6 7 1 22",
                "1 3 9 10 11 1 23",
                "2 1 1 2 3 1 41",
            ],
        },
        StrategyCase {
            name: "no_partition_segment_runs",
            query: "
SELECT match_no, start_ord, end_ord, a_rows, a_qty
FROM strategy_no_partition_events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        LAST(A.ord) AS end_ord,
        COUNT(A.*) AS a_rows,
        CAST(COALESCE(SUM(A.qty), 0) AS BIGINT) AS a_qty
    ONE ROW PER MATCH
    PATTERN (A+)
    DEFINE
        A AS tag = 'A'
)
ORDER BY match_no",
            expected_rows: &["1 1 3 3 6", "2 5 6 2 11", "3 8 11 4 38", "4 14 15 2 29"],
        },
        StrategyCase {
            name: "no_partition_bounded_overlap",
            query: "
SELECT match_no, start_ord, end_ord, a_rows
FROM strategy_no_partition_events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        LAST(A.ord) AS end_ord,
        COUNT(A.*) AS a_rows
    ONE ROW PER MATCH
    AFTER MATCH SKIP TO NEXT ROW
    PATTERN (A{2,3})
    DEFINE
        A AS tag = 'A'
)
ORDER BY match_no",
            expected_rows: &[
                "1 1 3 3",
                "2 2 3 2",
                "3 5 6 2",
                "4 8 10 3",
                "5 9 11 3",
                "6 10 11 2",
                "7 14 15 2",
            ],
        },
    ]
}

pub(crate) fn execution_variants() -> &'static [ExecutionVariant] {
    &[
        ExecutionVariant {
            name: "batch_8192_partitions_4_default",
            batch_size: 8192,
            target_partitions: 4,
            config: StrategyConfig::Default,
        },
        ExecutionVariant {
            name: "batch_1_partitions_1_default",
            batch_size: 1,
            target_partitions: 1,
            config: StrategyConfig::Default,
        },
        ExecutionVariant {
            name: "batch_2_partitions_4_default",
            batch_size: 2,
            target_partitions: 4,
            config: StrategyConfig::Default,
        },
        ExecutionVariant {
            name: "batch_2_partitions_4_no_compact",
            batch_size: 2,
            target_partitions: 4,
            config: StrategyConfig::NoCompact,
        },
        ExecutionVariant {
            name: "batch_2_partitions_4_parallel_threshold_configured",
            batch_size: 2,
            target_partitions: 4,
            config: StrategyConfig::ParallelThresholdConfigured,
        },
        ExecutionVariant {
            name: "batch_2_partitions_4_disable_parallel",
            batch_size: 2,
            target_partitions: 4,
            config: StrategyConfig::DisableParallelNoPartition,
        },
    ]
}

pub(crate) async fn setup_context(
    batch_size: usize,
    target_partitions: usize,
    strategy_config: StrategyConfig,
) -> TestResult<SessionContext> {
    setup_with_config(
        batch_size,
        target_partitions,
        strategy_config.match_recognize_config(batch_size),
    )
    .await
}

pub(crate) async fn setup_with_config(
    batch_size: usize,
    target_partitions: usize,
    config: MatchRecognizeConfig,
) -> TestResult<SessionContext> {
    ConfidenceContextBuilder::new(batch_size, target_partitions, config)
        .with_table(ConfidenceTableSetup::new(
            "partitioned runs",
            CREATE_PARTITIONED_RUNS_TABLE,
            INSERT_PARTITIONED_RUNS,
        ))
        .with_table(ConfidenceTableSetup::new(
            "partitioned sequences",
            CREATE_PARTITIONED_SEQUENCE_TABLE,
            INSERT_PARTITIONED_SEQUENCES,
        ))
        .with_table(ConfidenceTableSetup::new(
            "possessive lane events",
            CREATE_POSSESSIVE_LANE_TABLE,
            INSERT_POSSESSIVE_LANE_EVENTS,
        ))
        .with_table(ConfidenceTableSetup::new(
            "no-partition events",
            CREATE_NO_PARTITION_TABLE,
            INSERT_NO_PARTITION_EVENTS,
        ))
        .build()
        .await
}

pub(crate) fn keyed_halo_query(composite: bool, predicate: &str) -> String {
    let keys = if composite { "device, shard" } else { "device" };
    format!(
        "
SELECT {keys}, match_no, start_ts, end_ts, match_rows
FROM keyed_halo_events
MATCH_RECOGNIZE (
    PARTITION BY {keys}
    ORDER BY ts
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(ts) AS start_ts,
        LAST(ts) AS end_ts,
        COUNT(*) AS match_rows
    ONE ROW PER MATCH
    AFTER MATCH SKIP TO NEXT ROW
    PATTERN (A{{4}})
    DEFINE
        A AS {predicate}
)"
    )
}

pub(crate) fn unpartitioned_halo_query(pattern: &str, predicate: &str) -> String {
    format!(
        "SELECT match_no, start_ord, end_ord
         FROM unpartitioned_halo_events
         MATCH_RECOGNIZE (
             ORDER BY ord
             MEASURES MATCH_NUMBER() AS match_no,
                 FIRST(A.ord) AS start_ord, LAST(A.ord) AS end_ord
             ONE ROW PER MATCH
             AFTER MATCH SKIP TO NEXT ROW
             PATTERN ({pattern})
             DEFINE A AS {predicate}
         )"
    )
}

pub(crate) async fn setup_unpartitioned_halo_context(
    rows: usize,
    workers: usize,
    core_rows: usize,
    row_count: Precision<usize>,
    disable_halo: bool,
) -> TestResult<SessionContext> {
    let mut match_recognize = MatchRecognizeConfig::default();
    match_recognize.diagnostics.disable_parallel_no_partition = disable_halo;
    match_recognize
        .scheduler
        .parallel_no_partition_min_rows_per_task = core_rows;
    let mut config = SessionConfig::new()
        .with_batch_size(4)
        .with_target_partitions(workers)
        .with_repartition_file_scans(false);
    config.options_mut().extensions.insert(match_recognize);
    let provider = ClosureStatisticsProvider::with_matches(
        |plan| {
            plan.downcast_ref::<DataSourceExec>().is_some_and(|source| {
                source
                    .data_source()
                    .downcast_ref::<MemorySourceConfig>()
                    .is_some()
                    && plan
                        .schema()
                        .metadata()
                        .contains_key(UNPARTITIONED_HALO_SOURCE_TAG)
            })
        },
        move |plan, _| {
            let mut statistics = Statistics::new_unknown(plan.schema().as_ref());
            statistics.num_rows = row_count;
            Ok(StatisticsResult::Computed(ExtendedStatistics::new(
                statistics,
            )))
        },
    );
    let mut registry = StatisticsRegistry::new();
    registry.register(Arc::new(provider));
    let context = new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(config)
            .with_statistics_registry(registry),
    )?;
    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("ord", DataType::Int64, false),
            Field::new("value", DataType::Int64, false),
        ],
        HashMap::from([(
            UNPARTITIONED_HALO_SOURCE_TAG.to_string(),
            "true".to_string(),
        )]),
    ));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(
                (0..rows).map(|row| row as i64),
            )) as ArrayRef,
            Arc::new(Int64Array::from_iter_values(
                (0..rows).map(|row| (row + 1) as i64),
            )),
        ],
    )?;
    let table = MemTable::try_new(schema, vec![vec![batch]])?
        .with_sort_order(vec![vec![col("ord").sort(true, false)]]);
    context.register_table("unpartitioned_halo_events", Arc::new(table))?;
    Ok(context)
}

pub(crate) async fn collect_halo_rows(
    context: &SessionContext,
    query: &str,
) -> TestResult<Vec<(i64, i64, i64)>> {
    let (rows, _) = collect_halo_rows_with_plan(context, query).await?;
    Ok(rows)
}

pub(crate) async fn collect_halo_rows_with_plan(
    context: &SessionContext,
    query: &str,
) -> TestResult<(Vec<(i64, i64, i64)>, Arc<dyn ExecutionPlan>)> {
    let dataframe = context.sql(query).await?;
    assert_eq!(dataframe.schema().fields().len(), 3);
    for field in dataframe.schema().fields() {
        assert_eq!(field.data_type(), &DataType::Int64);
    }
    let (batches, plan) = confidence::collect_dataframe_with_plan(dataframe).await?;
    let mut rows = Vec::new();
    for batch in batches {
        let columns = batch
            .columns()
            .iter()
            .map(|column| {
                let array = column
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("match output must remain Int64");
                assert_eq!(array.null_count(), 0);
                array
            })
            .collect::<Vec<_>>();
        for row in 0..batch.num_rows() {
            rows.push((
                columns[0].value(row),
                columns[1].value(row),
                columns[2].value(row),
            ));
        }
    }
    Ok((rows, plan))
}

pub(crate) async fn setup_keyed_halo_context(
    disable_halo: bool,
    statistics: Option<KeyedHaloStatisticsHint>,
    ordering: &[&str],
    source_partitions: usize,
    order_only_layout: bool,
) -> TestResult<SessionContext> {
    let mut match_recognize = MatchRecognizeConfig::default();
    match_recognize.diagnostics.disable_parallel_no_partition = disable_halo;
    match_recognize
        .scheduler
        .parallel_no_partition_min_rows_per_task = 4;
    let mut config = SessionConfig::new()
        .with_batch_size(7)
        .with_target_partitions(16);
    config.options_mut().extensions.insert(match_recognize);
    let mut state = SessionStateBuilder::new()
        .with_default_features()
        .with_config(config);
    if let Some(statistics) = statistics {
        state =
            state.with_statistics_registry(keyed_halo_statistics_registry(statistics));
    }
    let context = new_match_recognize_context(state)?;
    let batch = keyed_halo_batch(order_only_layout)?;
    let schema = batch.schema();
    let partitions = match source_partitions {
        1 => vec![vec![batch]],
        2 => vec![vec![batch.slice(0, 70)], vec![batch.slice(70, 35)]],
        _ => panic!("keyed Halo confidence source supports one or two partitions"),
    };
    let table = MemTable::try_new(schema, partitions)?;
    let table = if ordering.is_empty() {
        table
    } else {
        table.with_sort_order(vec![
            ordering
                .iter()
                .map(|column| col(*column).sort(true, false))
                .collect(),
        ])
    };
    context.register_table("keyed_halo_events", Arc::new(table))?;
    Ok(context)
}

pub(crate) fn keyed_halo_batch(order_only_layout: bool) -> TestResult<RecordBatch> {
    const ROWS_PER_GROUP: usize = 35;
    const VALUE_CYCLE: usize = 8;

    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("device", DataType::Int64, true),
            Field::new("shard", DataType::Int64, true),
            Field::new("ts", DataType::Int64, false),
            Field::new("value", DataType::Int64, false),
        ],
        HashMap::from([(KEYED_HALO_SOURCE_TAG.to_string(), "true".to_string())]),
    ));
    let mut devices = Vec::with_capacity(ROWS_PER_GROUP * 3);
    let mut shards = Vec::with_capacity(ROWS_PER_GROUP * 3);
    let mut times = Vec::with_capacity(ROWS_PER_GROUP * 3);
    let mut values = Vec::with_capacity(ROWS_PER_GROUP * 3);
    let mut push_row = |device: Option<i64>, row: usize| {
        devices.push(device);
        shards.push((row < ROWS_PER_GROUP / 2).then_some(7));
        times.push(row as i64);
        values.push(if device == Some(10) {
            (ROWS_PER_GROUP - row) as i64
        } else {
            (row % VALUE_CYCLE) as i64
        });
    };
    if order_only_layout {
        for row in 0..ROWS_PER_GROUP {
            for device in [Some(10), Some(20), None] {
                push_row(device, row);
            }
        }
    } else {
        for device in [Some(10), Some(20), None] {
            for row in 0..ROWS_PER_GROUP {
                push_row(device, row);
            }
        }
    }
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(devices)) as ArrayRef,
            Arc::new(Int64Array::from(shards)),
            Arc::new(Int64Array::from(times)),
            Arc::new(Int64Array::from(values)),
        ],
    )?)
}

pub(crate) fn keyed_halo_statistics_registry(
    hint: KeyedHaloStatisticsHint,
) -> StatisticsRegistry {
    let provider = ClosureStatisticsProvider::with_matches(
        |plan| {
            plan.downcast_ref::<DataSourceExec>().is_some_and(|source| {
                source
                    .data_source()
                    .downcast_ref::<MemorySourceConfig>()
                    .is_some()
                    && plan
                        .schema()
                        .metadata()
                        .get(KEYED_HALO_SOURCE_TAG)
                        .is_some_and(|value| value == "true")
            })
        },
        move |plan, _| {
            let mut statistics = Statistics::new_unknown(plan.schema().as_ref());
            statistics.num_rows = Precision::Inexact(hint.rows);
            if let Ok(index) = plan.schema().index_of("device") {
                statistics.column_statistics[index] = ColumnStatistics {
                    null_count: Precision::Inexact(35),
                    distinct_count: Precision::Inexact(hint.distinct_keys),
                    ..ColumnStatistics::new_unknown()
                };
            }
            if let Ok(index) = plan.schema().index_of("shard") {
                statistics.column_statistics[index].distinct_count = hint.distinct_shards;
            }
            Ok(StatisticsResult::Computed(ExtendedStatistics::new(
                statistics,
            )))
        },
    );
    let mut registry = StatisticsRegistry::new();
    registry.register(Arc::new(provider));
    registry
}

pub(crate) fn keyed_halo_expected_rows(
    composite: bool,
    accept: impl Fn(&str, usize) -> bool,
) -> Vec<String> {
    const ROWS_PER_GROUP: usize = 35;
    const MATCH_ROWS: usize = 4;

    let mut rows = Vec::new();
    for device in ["10", "20", "NULL"] {
        let groups = if composite {
            vec![
                ("7 ", 0..ROWS_PER_GROUP / 2),
                ("NULL ", ROWS_PER_GROUP / 2..ROWS_PER_GROUP),
            ]
        } else {
            vec![("", 0..ROWS_PER_GROUP)]
        };
        for (shard, range) in groups {
            let mut match_number = 0;
            for start in range.start..range.end - MATCH_ROWS + 1 {
                if !accept(device, start) {
                    continue;
                }
                match_number += 1;
                rows.push(format!(
                    "{device} {shard}{match_number} {start} {} {MATCH_ROWS}",
                    start + MATCH_ROWS - 1
                ));
            }
        }
    }
    rows.sort();
    rows
}

impl StrategyConfig {
    fn match_recognize_config(self, batch_size: usize) -> MatchRecognizeConfig {
        let mut config = MatchRecognizeConfig::default();
        match self {
            Self::Default => {}
            Self::NoCompact => {
                config.diagnostics.disable_compact_paths = true;
            }
            Self::ParallelThresholdConfigured => {
                config.scheduler.parallel_no_partition_min_rows_per_task = batch_size * 2;
            }
            Self::DisableParallelNoPartition => {
                config.diagnostics.disable_parallel_no_partition = true;
                config.scheduler.parallel_no_partition_min_rows_per_task = batch_size * 2;
            }
        }
        config
    }
}

pub(crate) fn assert_halo_plan_topology(explain: &str, halo_rows: usize) {
    let expected_chain = [
        (
            "HaloFinalizeExec:",
            &["renumber_match_number=true"] as &[&str],
        ),
        (
            "SortPreservingMergeExec:",
            &["__mr_halo_chunk_id"] as &[&str],
        ),
        (
            "MatchRecognizeBufferExec:",
            &["memory=headroom-bounded"] as &[&str],
        ),
        ("MatchRecognizePatternExec:", &[] as &[&str]),
        (
            "RepartitionExec:",
            &[
                "partitioning=Hash([__mr_halo_chunk_id@",
                "], 4)",
                "maintains_sort_order=true",
            ] as &[&str],
        ),
        ("HaloChunkExec:", &[] as &[&str]),
    ];
    let lines = explain.lines().collect::<Vec<_>>();
    let halo_finalize_lines = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| line.contains("HaloFinalizeExec:"))
        .collect::<Vec<_>>();
    assert_eq!(
        halo_finalize_lines.len(),
        1,
        "expected exactly one HaloFinalizeExec in halo plan, found {}\n{explain}",
        halo_finalize_lines.len()
    );
    let first_line_index = halo_finalize_lines[0].0;
    let first_depth = numbered_plan_depth(halo_finalize_lines[0].1, explain);

    for (offset, (operator, required_fragments)) in expected_chain.into_iter().enumerate()
    {
        let line = lines.get(first_line_index + offset).unwrap_or_else(|| {
            panic!("halo plan ended before expected {operator}\n{explain}")
        });
        assert!(
            line.contains(operator),
            "expected {operator} as halo pipeline node {offset}, got {line:?}\n{explain}"
        );
        for fragment in required_fragments {
            assert!(
                line.contains(fragment),
                "{operator} did not contain {fragment:?}\n{explain}"
            );
        }
        assert_eq!(
            numbered_plan_depth(line, explain),
            first_depth + offset,
            "{operator} was not nested at the expected halo pipeline depth\n{explain}"
        );
        if operator == "HaloChunkExec:" {
            assert!(
                line.trim_end().ends_with(&format!(
                    "HaloChunkExec: core_rows=4, halo_rows={halo_rows}"
                )),
                "unexpected HaloChunkExec widths\n{explain}"
            );
        }
    }
}

pub(crate) fn assert_no_halo(explain: &str, case_name: &str) {
    for unexpected in ["HaloFinalizeExec:", "HaloChunkExec:", "__mr_halo_chunk_id"] {
        assert!(
            !explain.contains(unexpected),
            "{case_name} unexpectedly contained {unexpected}\n{explain}"
        );
    }
}

pub(crate) fn numbered_plan_depth(line: &str, explain: &str) -> usize {
    let (_, tree_line) = line.split_once(')').unwrap_or_else(|| {
        panic!("physical plan line was not numbered: {line:?}\n{explain}")
    });
    let hyphens = tree_line.bytes().take_while(|byte| *byte == b'-').count();
    assert_eq!(
        hyphens % 2,
        0,
        "physical plan line had an invalid tree prefix: {line:?}\n{explain}"
    );
    hyphens / 2
}

pub(crate) async fn check_keyed_halo_inexact_statistics(
    query: &str,
    composite_query: &str,
    expected_rows: fn(bool) -> Vec<String>,
) -> TestResult<()> {
    let statistics = Some(KeyedHaloStatisticsHint {
        rows: 128,
        distinct_keys: 1,
        distinct_shards: Precision::Inexact(1),
    });
    let reversed = composite_query
        .replace("PARTITION BY device, shard", "PARTITION BY shard, device");
    for (query, ordering, composite, source_partitions) in [
        (query, &["device", "ts"][..], false, 1),
        (query, &["device", "ts"][..], false, 2),
        (composite_query, &["device", "shard", "ts"][..], true, 1),
        (reversed.as_str(), &["device", "shard", "ts"][..], true, 1),
    ] {
        let automatic = setup_keyed_halo_context(
            false,
            statistics,
            ordering,
            source_partitions,
            false,
        )
        .await?;
        let automatic_rows = run_query_lines_sorted(
            &automatic,
            query,
            "automatic keyed halo with inexact statistics",
        )
        .await?;
        let automatic_explain = explain_text(
            &automatic,
            query,
            "automatic keyed halo with inexact statistics",
        )
        .await?;
        assert_eq!(
            automatic_explain.matches("HaloChunkExec:").count(),
            1,
            "inexact source hints should admit the keyed halo route\n{automatic_explain}"
        );
        assert!(
            automatic_explain.contains("parallel_keyed=true"),
            "keyed halo should use the parallel keyed route\n{automatic_explain}"
        );
        assert!(
            !automatic_explain.contains("SortExec:")
                && !automatic_explain.contains("HashGroupedOrderExec:"),
            "the keyed source ordering should avoid a physical sort\n{automatic_explain}"
        );

        let ordinary = setup_keyed_halo_context(
            true,
            statistics,
            ordering,
            source_partitions,
            false,
        )
        .await?;
        let ordinary_rows = run_query_lines_sorted(
            &ordinary,
            query,
            "ordinary keyed control with inexact statistics",
        )
        .await?;
        let ordinary_explain = explain_text(
            &ordinary,
            query,
            "ordinary keyed control with inexact statistics",
        )
        .await?;
        assert_no_halo(
            &ordinary_explain,
            "ordinary keyed control with inexact statistics",
        );

        if query == reversed {
            let mut exchanges = ordinary_explain
                .lines()
                .filter(|line| line.contains("RepartitionExec: partitioning=Hash("));
            assert!(
                exchanges
                    .next()
                    .is_some_and(|line| line.contains("Hash([shard@1, device@0]"))
                    && exchanges.next().is_none(),
                "keep the original composite hash distribution\n{ordinary_explain}"
            );
        }

        let expected = expected_rows(composite);
        assert_eq!(automatic_rows, ordinary_rows, "{query}");
        assert_eq!(automatic_rows, expected, "{query}");
    }

    Ok(())
}

pub(crate) async fn check_keyed_halo_ineligible_inputs(
    query: &str,
    composite_query: &str,
) -> TestResult<()> {
    let profitable = Some(KeyedHaloStatisticsHint {
        rows: 128,
        distinct_keys: 1,
        distinct_shards: Precision::Absent,
    });
    let many_keys = Some(KeyedHaloStatisticsHint {
        rows: 128,
        distinct_keys: 8,
        distinct_shards: Precision::Absent,
    });
    let zero_core =
        setup_keyed_halo_context(false, profitable, &["device", "ts"], 1, false).await?;
    zero_core
        .sql(
            "SET match_recognize.scheduler.parallel_no_partition_min_rows_per_task = '0'",
        )
        .await?
        .collect()
        .await?;
    let limited_parallelism = setup_keyed_halo_context(
        false,
        Some(KeyedHaloStatisticsHint {
            rows: 128,
            distinct_keys: 1,
            distinct_shards: Precision::Inexact(1),
        }),
        &["device", "shard", "ts"],
        1,
        false,
    )
    .await?;
    limited_parallelism
        .sql("SET datafusion.execution.target_partitions = '8'")
        .await?
        .collect()
        .await?;
    let cases = [
        ("zero core size", zero_core, query),
        (
            "insufficient composite parallelism",
            limited_parallelism,
            composite_query,
        ),
        (
            "unknown key statistics",
            setup_keyed_halo_context(false, None, &["device", "ts"], 1, false).await?,
            query,
        ),
        (
            "many estimated keys",
            setup_keyed_halo_context(false, many_keys, &["device", "ts"], 1, false)
                .await?,
            query,
        ),
        (
            "missing ORDER BY suffix",
            setup_keyed_halo_context(false, profitable, &["device"], 1, false).await?,
            query,
        ),
        (
            "missing partition-key prefix",
            setup_keyed_halo_context(false, profitable, &["ts"], 1, true).await?,
            query,
        ),
        (
            "unknown second-key statistics",
            setup_keyed_halo_context(
                false,
                profitable,
                &["device", "shard", "ts"],
                1,
                false,
            )
            .await?,
            composite_query,
        ),
    ];

    for (name, context, query) in cases {
        let explain = explain_text(&context, query, name).await?;
        assert!(
            explain.contains("MatchRecognizePatternExec:"),
            "{name} did not retain an ordinary matcher\n{explain}"
        );
        assert_no_halo(&explain, name);
    }

    for (name, distinct_shards, ordering) in [
        (
            "composite product exceeds limit",
            2,
            &["device", "shard", "ts"][..],
        ),
        (
            "extreme distinct count",
            usize::MAX,
            &["device", "shard", "ts"][..],
        ),
        ("missing second key in ordering", 1, &["device", "ts"][..]),
        (
            "missing composite ORDER BY suffix",
            1,
            &["device", "shard"][..],
        ),
    ] {
        let statistics = Some(KeyedHaloStatisticsHint {
            rows: 128,
            distinct_keys: 1,
            distinct_shards: Precision::Inexact(distinct_shards),
        });
        let context =
            setup_keyed_halo_context(false, statistics, ordering, 1, false).await?;
        let explain = explain_text(&context, composite_query, name).await?;
        assert_no_halo(&explain, name);
    }

    Ok(())
}
