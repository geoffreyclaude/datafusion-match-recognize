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

//! Physical binding and evaluator contracts.

use super::*;
use crate::execution::physical::exec::MatchRecognizePatternExec;
use crate::planning::SymbolRelationships;
use crate::planning::logical::{
    LogicalMatchOutput, LogicalMatchProgramInput, LogicalSymbolInput, MatchRecognize,
};

use datafusion::arrow::datatypes::DataType;
use datafusion::logical_expr::{
    LogicalPlanBuilder, WindowFrameBound, WindowFunctionDefinition, col, lit,
};
use datafusion::physical_plan::Distribution;

use crate::core::{
    AfterMatchSkip, MatchMetadataColumn, MatchRecognizeOutputSpec, NavigationOffsets,
    Pattern, RowsPerMatch, StaticPredicateKind, Symbol, SymbolEvalMode,
};
use crate::planning::logical::{ExtractionKind, StaticExtractionInput};
use datafusion::physical_expr::expressions::Column;
use datafusion::prelude::SessionContext;

fn logical_extension(node: MatchRecognize) -> LogicalPlan {
    LogicalPlan::Extension(Extension {
        node: Arc::new(node),
    })
}

#[tokio::test]
async fn semantic_fields_lower_to_structured_physical_contract() -> Result<()> {
    let input = LogicalPlanBuilder::values(
        // A's prepared membership is true only on row 1. Rows 3/4 would
        // form an extra match if the planner substituted its diagnostic
        // value > 0 for the actual column5. B's prepared AND is TRUE even
        // on row 2, where that guard's diagnostic value > 0 is false.
        [
            (1_i64, 1_i64, 1_i64, 4_i64, true),
            (1, 2, -2, 4, false),
            (1, 3, 3, 4, false),
            (1, 4, 4, 4, false),
            (1, 5, 5, 4, false),
        ]
        .into_iter()
        .map(|(part, ord, value, scalar, accept)| {
            vec![lit(part), lit(ord), lit(value), lit(scalar), lit(accept)]
        })
        .collect(),
    )?
    .project(vec![
        col("column1").alias("part"),
        col("column2").alias("ord"),
        col("column3").alias("value"),
        lit(true).alias("__mr_static_predicate_and_0"),
        col("column4").alias("__mr_static_scalar_0"),
        Expr::IsTrue(Box::new(col("column5"))).alias("__mr_symbol_a"),
    ])?
    .build()?;

    let pattern = Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Named("A".to_string())),
        Pattern::Symbol(Symbol::Named("B".to_string())),
    ]);
    let output_spec = MatchRecognizeOutputSpec::with_validated_navigation_offsets(
        vec![2],
        vec![MatchMetadataColumn::MatchNumber],
        vec!["B".to_string()],
        NavigationOffsets::try_from_raw(1, 2).unwrap(),
    );

    let logical_plan = logical_extension(MatchRecognize::try_new(
        input,
        LogicalMatchProgramInput {
            partition_by: vec![col("part")],
            order_by: vec![col("ord").sort(true, false)],
            after_skip: AfterMatchSkip::PastLastRow,
            pattern,
            symbols: vec![
                LogicalSymbolInput::static_("A", col("value").gt(lit(0_i64))),
                LogicalSymbolInput::deferred(
                    "B",
                    col(MatchMetadataColumn::MatchNumber.as_ref())
                        .gt(lit(0_u64))
                        .and(col("__mr_static_scalar_0").eq(lit(4_i64))),
                ),
            ],
            match_aware: crate::planning::ExecutableMatchProgramInput::new(
                vec![
                    StaticExtractionInput::new(
                        col("value").gt(lit(0_i64)),
                        ExtractionKind::BooleanAnd,
                        vec!["B".to_string()],
                    ),
                    StaticExtractionInput::new(
                        col("value"),
                        ExtractionKind::Scalar,
                        vec!["B".to_string()],
                    ),
                ],
                vec![],
            ),
            output: LogicalMatchOutput::rows(RowsPerMatch::OneRow, output_spec),
            symbol_relationships: SymbolRelationships::default(),
        },
    )?);

    let ctx = SessionContext::new();
    let physical_plan = MatchRecognizeQueryPlanner::new()
        .create_physical_plan(&logical_plan, &ctx.state())
        .await?;
    let pattern_exec = physical_plan
        .downcast_ref::<MatchRecognizePatternExec>()
        .expect("MATCH_RECOGNIZE should lower to its physical operator");

    let physical_children = pattern_exec.children();
    let physical_input_schema = physical_children[0].schema();
    let aliases = physical_input_schema
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        aliases,
        ["part", "ord", "value", "__mr_static_scalar_0", "column5"]
    );

    let program = pattern_exec.program().as_ref();
    assert_eq!(
        program.symbol_eval_modes(),
        vec![
            SymbolEvalMode::Static,
            SymbolEvalMode::Static,
            SymbolEvalMode::Deferred,
        ]
    );
    assert!(program.has_deferred_evaluator_factory());
    assert_eq!(
        program.output_plan().classifier_bitset_symbol_ids()[0].index(),
        2
    );

    let working = &program.virtual_input.as_ref().unwrap().working_schema;
    assert_eq!(
        &working.fields()[..aliases.len()],
        &physical_input_schema.fields()[..]
    );
    let [and_guard] = program.static_extractions() else {
        panic!("only the leading AND extraction is a Boolean short circuit");
    };
    assert_eq!(
        (and_guard.kind, and_guard.symbol_id.index()),
        (StaticPredicateKind::BooleanAnd, 2)
    );
    let and_slot = and_guard.column.index();
    assert_eq!(
        working.field(and_slot).name(),
        "__mr_static_predicate_and_0"
    );
    let [a] = program.base_variant().active_symbol_columns().columns() else {
        panic!("A is the only column-backed pattern symbol");
    };
    assert_eq!(a.id.index(), 1);
    assert_eq!(working.field(a.column.index()).name(), "__mr_symbol_a");
    for slot in [and_slot, a.column.index()] {
        assert!(slot >= aliases.len());
        assert!(
            program
                .classification
                .as_ref()
                .unwrap()
                .predicates
                .iter()
                .any(|p| p.output == slot)
        );
    }

    let distribution = pattern_exec
        .input_distribution_requirements()
        .into_per_child();
    let [Distribution::KeyPartitioned(keys)] = distribution.as_slice() else {
        panic!("PARTITION BY should require hash distribution");
    };
    let partition = keys[0].downcast_ref::<Column>().unwrap();
    assert_eq!((partition.name(), partition.index()), ("part", 0));
    let ordering = pattern_exec.required_input_ordering();
    let ordering = ordering[0].as_ref().unwrap().first();
    assert_eq!(ordering.len(), 2);
    assert_eq!(
        ordering[0].expr.downcast_ref::<Column>().unwrap().index(),
        0
    );
    assert_eq!(
        ordering[1].expr.downcast_ref::<Column>().unwrap().index(),
        1
    );
    assert!(!ordering[1].options.unwrap().descending);

    let output =
        datafusion::physical_plan::collect(physical_plan, ctx.task_ctx()).await?;
    let rows = output
        .iter()
        .flat_map(|batch| {
            (0..batch.num_rows()).map(move |row| {
                batch
                    .columns()
                    .iter()
                    .map(|column| {
                        datafusion::common::ScalarValue::try_from_array(column, row)
                    })
                    .collect::<Result<Vec<_>>>()
            })
        })
        .collect::<Result<Vec<_>>>()?;
    // The two requested NEXT rows carry match number 1 and neither is B.
    // Row 5 is outside that match's context. A spurious second match at
    // rows 3/4 would publish number 2, classify row 4 as B and include row 5.
    let expected =
        [(1, false), (-2, true), (3, false), (4, false)].map(|(value, is_b)| {
            vec![
                datafusion::common::ScalarValue::Int64(Some(value)),
                datafusion::common::ScalarValue::Int64(Some(1)),
                datafusion::common::ScalarValue::Boolean(Some(is_b)),
            ]
        });
    assert_eq!(rows, expected);

    Ok(())
}

#[tokio::test]
async fn fixed_prefix_sharing_is_static_only_and_preserves_branch_preference()
-> Result<()> {
    use crate::core::EmptyMatchesMode;
    use datafusion::arrow::util::display::array_value_to_string;
    use datafusion::prelude::SessionConfig;

    let ctx = SessionContext::new_with_config(
        SessionConfig::new()
            .with_target_partitions(1)
            .with_batch_size(2),
    );
    for short_first in [false, true] {
        let a = Pattern::Symbol(Symbol::Named("A".into()));
        let ab =
            Pattern::Concat(vec![a.clone(), Pattern::Symbol(Symbol::Named("B".into()))]);
        let pattern = Pattern::Alternation(if short_first {
            vec![a, ab]
        } else {
            vec![ab, a]
        });
        for match_aware in [false, true] {
            let input = LogicalPlanBuilder::values(
                (1_i64..=3).map(|row| vec![lit(row)]).collect(),
            )?
            .project(vec![
                col("column1").alias("seq"),
                lit(true).alias("__mr_symbol_a"),
                lit(true).alias("__mr_symbol_b"),
            ])?
            .build()?;
            let first = if match_aware {
                LogicalSymbolInput::deferred(
                    "A",
                    col(MatchMetadataColumn::MatchNumber.as_ref()).gt(lit(0_i64)),
                )
            } else {
                LogicalSymbolInput::static_("A", lit(true))
            };
            let logical = logical_extension(MatchRecognize::try_new(
                input,
                LogicalMatchProgramInput {
                    partition_by: vec![],
                    order_by: vec![col("seq").sort(true, false)],
                    after_skip: AfterMatchSkip::PastLastRow,
                    pattern: pattern.clone(),
                    symbols: vec![first, LogicalSymbolInput::static_("B", lit(true))],
                    match_aware: None,
                    output: LogicalMatchOutput::rows(
                        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
                        MatchRecognizeOutputSpec::new(
                            vec![0],
                            vec![
                                MatchMetadataColumn::Classifier,
                                MatchMetadataColumn::MatchNumber,
                            ],
                            vec![],
                        ),
                    ),
                    symbol_relationships: SymbolRelationships::default(),
                },
            )?);
            let physical = MatchRecognizeQueryPlanner::new()
                .create_physical_plan(&logical, &ctx.state())
                .await?;
            let matcher = physical
                .downcast_ref::<MatchRecognizePatternExec>()
                .unwrap();
            let graph = matcher.program().compiled_automaton();
            let a = graph
                .symbols_iter()
                .find(|(_, name)| *name == "A")
                .unwrap()
                .0;
            let prefix_sources = graph
                .nfa()
                .states()
                .filter(|state| !state.transitions(a).is_empty())
                .count();
            assert_eq!(prefix_sources, if match_aware { 2 } else { 1 });
            let batches =
                datafusion::physical_plan::collect(physical, ctx.task_ctx()).await?;
            let rows = batches
                .iter()
                .flat_map(|batch| {
                    (0..batch.num_rows()).map(move |row| {
                        batch
                            .columns()
                            .iter()
                            .map(|column| {
                                array_value_to_string(column.as_ref(), row).unwrap()
                            })
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                })
                .collect::<Vec<_>>();
            let expected = if short_first {
                ["1 A 1", "2 A 2", "3 A 3"]
            } else {
                ["1 A 1", "2 B 1", "3 A 2"]
            };
            assert_eq!(
                rows, expected,
                "short_first={short_first}, match_aware={match_aware}"
            );
        }
    }
    Ok(())
}

fn single_symbol_window_matcher(
    rows: &[&[i64]],
    value_cols: &[&str],
    pattern: Pattern,
    symbol_pred: Expr,
    empty_mode: EmptyMatchesMode,
    nav_offsets: (usize, usize),
) -> Result<LogicalPlan> {
    let values = rows
        .iter()
        .map(|row| row.iter().copied().map(lit).collect())
        .collect();
    let mut rename = Vec::with_capacity(value_cols.len() + 1);
    rename.push(col("column1").alias("seq"));
    for (idx, name) in value_cols.iter().enumerate() {
        rename.push(col(format!("column{}", idx + 2)).alias(*name));
    }
    let mut with_symbol = Vec::with_capacity(value_cols.len() + 2);
    with_symbol.push(col("seq"));
    for name in value_cols {
        with_symbol.push(col(*name));
    }
    with_symbol.push(symbol_pred.clone().alias("__mr_symbol_a"));
    let input = LogicalPlanBuilder::values(values)?
        .project(rename)?
        .project(with_symbol)?
        .build()?;
    let passthrough = (1..=value_cols.len()).collect();
    Ok(logical_extension(MatchRecognize::try_new(
        input,
        LogicalMatchProgramInput {
            partition_by: vec![],
            order_by: vec![col("seq").sort(true, false)],
            after_skip: AfterMatchSkip::PastLastRow,
            pattern,
            symbols: vec![LogicalSymbolInput::static_("A", symbol_pred)],
            match_aware: None,
            output: LogicalMatchOutput::rows(
                RowsPerMatch::AllRows(empty_mode),
                MatchRecognizeOutputSpec::with_validated_navigation_offsets(
                    passthrough,
                    vec![
                        MatchMetadataColumn::Classifier,
                        MatchMetadataColumn::MatchNumber,
                        MatchMetadataColumn::MatchSequenceNumber,
                    ],
                    vec![],
                    NavigationOffsets::try_from_raw(nav_offsets.0, nav_offsets.1)
                        .unwrap(),
                ),
            ),
            symbol_relationships: SymbolRelationships::default(),
        },
    )?))
}

fn match_window_expr(
    fun: WindowFunctionDefinition,
    args: Vec<Expr>,
    end_bound: WindowFrameBound,
    filter: Option<Expr>,
    alias: &str,
) -> Expr {
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::{
        WindowFrame, WindowFrameUnits,
        expr::{WindowFunction, WindowFunctionParams},
    };

    Expr::WindowFunction(Box::new(WindowFunction {
        fun,
        params: WindowFunctionParams {
            args,
            partition_by: vec![col(MatchMetadataColumn::MatchNumber.as_ref())],
            order_by: vec![
                col(MatchMetadataColumn::MatchSequenceNumber.as_ref()).sort(true, false),
            ],
            window_frame: WindowFrame::new_bounds(
                WindowFrameUnits::Rows,
                WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
                end_bound,
            ),
            filter: filter.map(Box::new),
            distinct: false,
            null_treatment: None,
        },
    }))
    .alias(alias)
}

fn assert_int64_columns(
    batch: &datafusion::arrow::record_batch::RecordBatch,
    expected: &[(&str, &[Option<i64>])],
) {
    use datafusion::arrow::array::Int64Array;

    if let Some((_, first)) = expected.first() {
        assert_eq!(batch.num_rows(), first.len());
    }
    for &(name, values) in expected {
        let actual: Vec<Option<i64>> = batch
            .column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .iter()
            .collect();
        assert_eq!(actual.as_slice(), values, "{name}");
    }
}

#[tokio::test]
async fn stacked_windows_preserve_column_reordering_projection() -> Result<()> {
    use datafusion::functions_aggregate::sum::sum_udaf;

    let matcher = single_symbol_window_matcher(
        &[&[1, 10, 20]],
        &["a", "b"],
        Pattern::Symbol(Symbol::Named("A".into())),
        lit(true),
        EmptyMatchesMode::Show,
        (0, 0),
    )?;
    let running_sum = |column: &str, alias: &str| {
        match_window_expr(
            WindowFunctionDefinition::AggregateUDF(sum_udaf()),
            vec![col(column)],
            WindowFrameBound::CurrentRow,
            Some(col(MatchMetadataColumn::Classifier.as_ref()).is_not_null()),
            alias,
        )
    };

    // Reorder `b` ahead of `a` between MatchRecognize and the inner Window.
    let outer_window = LogicalPlanBuilder::from(matcher)
        .project(vec![
            col("b"),
            col("a"),
            col(MatchMetadataColumn::Classifier.as_ref()),
            col(MatchMetadataColumn::MatchNumber.as_ref()),
            col(MatchMetadataColumn::MatchSequenceNumber.as_ref()),
        ])?
        .window(vec![running_sum("a", "sum_a")])?
        .window(vec![running_sum("b", "sum_b")])?
        .build()?;

    let ctx = SessionContext::new();
    // create_physical_plan invokes running_window::wrap for both windows.
    let physical = MatchRecognizeQueryPlanner::new()
        .create_physical_plan(&outer_window, &ctx.state())
        .await?;
    let plan = datafusion::physical_plan::displayable(physical.as_ref())
        .indent(true)
        .to_string();
    assert_eq!(
        plan.matches("StreamingMatchWindowExec:").count(),
        2,
        "{plan}"
    );
    assert!(!plan.contains("WindowAggExec"), "{plan}");
    let schema = physical.schema();
    let fields: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(&fields[..2], &["b", "a"]);
    let batches = datafusion::physical_plan::collect(physical, ctx.task_ctx()).await?;
    let batch = datafusion::arrow::compute::concat_batches(&schema, &batches)?;
    assert_int64_columns(
        &batch,
        &[
            ("b", &[Some(20)]),
            ("a", &[Some(10)]),
            ("sum_a", &[Some(10)]),
            ("sum_b", &[Some(20)]),
        ],
    );
    Ok(())
}

#[tokio::test]
async fn navigation_windows_preserve_subsetting_projection_under_outer_window()
-> Result<()> {
    use crate::core::MIN_VALID_MATCH_SEQUENCE_NUMBER;
    use crate::functions::udwf::mr_prev_udwf;
    use datafusion::common::ScalarValue;
    use datafusion::functions_aggregate::sum::sum_udaf;
    use datafusion::prelude::SessionConfig;

    let matcher = single_symbol_window_matcher(
        &[&[1, 10, 20], &[2, 30, 40]],
        &["a", "b"],
        Pattern::Symbol(Symbol::Named("A".into())),
        lit(true),
        EmptyMatchesMode::Show,
        (1, 0),
    )?;
    let prev_a = match_window_expr(
        WindowFunctionDefinition::WindowUDF(mr_prev_udwf()),
        vec![col("a"), lit(1_i64), lit(ScalarValue::Int64(None))],
        WindowFrameBound::CurrentRow,
        None,
        "prev_a",
    );
    let running_sum = match_window_expr(
        WindowFunctionDefinition::AggregateUDF(sum_udaf()),
        vec![col("a")],
        WindowFrameBound::CurrentRow,
        Some(col(MatchMetadataColumn::Classifier.as_ref()).is_not_null()),
        "sum_a",
    );

    // Subset out `b` between MatchRecognize and the navigation Window.
    let outer_window = LogicalPlanBuilder::from(matcher)
        .project(vec![
            col("a"),
            col(MatchMetadataColumn::Classifier.as_ref()),
            col(MatchMetadataColumn::MatchNumber.as_ref()),
            col(MatchMetadataColumn::MatchSequenceNumber.as_ref()),
        ])?
        .window(vec![prev_a])?
        .filter(
            col(MatchMetadataColumn::MatchSequenceNumber.as_ref())
                .gt_eq(lit(MIN_VALID_MATCH_SEQUENCE_NUMBER)),
        )?
        .window(vec![running_sum])?
        .build()?;

    let ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
    let physical = MatchRecognizeQueryPlanner::new()
        .create_physical_plan(&outer_window, &ctx.state())
        .await?;
    let plan = datafusion::physical_plan::displayable(physical.as_ref())
        .indent(true)
        .to_string();
    assert_eq!(
        plan.matches("StreamingMatchWindowExec:").count(),
        2,
        "{plan}"
    );
    assert!(!plan.contains("WindowAggExec"), "{plan}");
    let outer = plan.find("StreamingMatchWindowExec:").unwrap();
    let inner = plan.rfind("StreamingMatchWindowExec:").unwrap();
    let filter = plan.find("FilterExec:").expect("navigation buffer filter");
    assert!(
        outer < filter && filter < inner,
        "filter must remain between windows:\n{plan}"
    );
    let schema = physical.schema();
    assert!(schema.column_with_name("b").is_none());
    let batches = datafusion::physical_plan::collect(physical, ctx.task_ctx()).await?;
    let batch = datafusion::arrow::compute::concat_batches(&schema, &batches)?;
    assert_int64_columns(
        &batch,
        &[
            ("a", &[Some(10), Some(30)]),
            ("prev_a", &[None, Some(10)]),
            ("sum_a", &[Some(10), Some(30)]),
        ],
    );
    Ok(())
}

#[tokio::test]
async fn navigation_windows_preserve_reordering_projection() -> Result<()> {
    use crate::core::MIN_VALID_MATCH_SEQUENCE_NUMBER;
    use crate::functions::udwf::mr_prev_udwf;
    use datafusion::common::ScalarValue;
    use datafusion::prelude::SessionConfig;

    let matcher = single_symbol_window_matcher(
        &[&[1, 10, 20], &[2, 30, 40]],
        &["a", "b"],
        Pattern::Symbol(Symbol::Named("A".into())),
        lit(true),
        EmptyMatchesMode::Show,
        (1, 0),
    )?;
    let prev_a = match_window_expr(
        WindowFunctionDefinition::WindowUDF(mr_prev_udwf()),
        vec![col("a"), lit(1_i64), lit(ScalarValue::Int64(None))],
        WindowFrameBound::CurrentRow,
        None,
        "prev_a",
    );

    // Reorder `b` ahead of `a` between MatchRecognize and the navigation Window.
    let filtered = LogicalPlanBuilder::from(matcher)
        .project(vec![
            col("b"),
            col("a"),
            col(MatchMetadataColumn::Classifier.as_ref()),
            col(MatchMetadataColumn::MatchNumber.as_ref()),
            col(MatchMetadataColumn::MatchSequenceNumber.as_ref()),
        ])?
        .window(vec![prev_a])?
        .filter(
            col(MatchMetadataColumn::MatchSequenceNumber.as_ref())
                .gt_eq(lit(MIN_VALID_MATCH_SEQUENCE_NUMBER)),
        )?
        .build()?;

    let ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
    let physical = MatchRecognizeQueryPlanner::new()
        .create_physical_plan(&filtered, &ctx.state())
        .await?;
    let plan = datafusion::physical_plan::displayable(physical.as_ref())
        .indent(true)
        .to_string();
    assert_eq!(
        plan.matches("StreamingMatchWindowExec:").count(),
        1,
        "{plan}"
    );
    assert!(
        plan.find("FilterExec:").expect("navigation buffer filter")
            < plan.find("StreamingMatchWindowExec:").unwrap(),
        "navigation buffer filter must remain above the window:\n{plan}"
    );
    assert!(!plan.contains("WindowAggExec"), "{plan}");
    let schema = physical.schema();
    let fields: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(&fields[..2], &["b", "a"]);
    let batches = datafusion::physical_plan::collect(physical, ctx.task_ctx()).await?;
    let batch = datafusion::arrow::compute::concat_batches(&schema, &batches)?;
    assert_int64_columns(
        &batch,
        &[
            ("b", &[Some(20), Some(40)]),
            ("a", &[Some(10), Some(30)]),
            ("prev_a", &[None, Some(10)]),
        ],
    );
    Ok(())
}

#[tokio::test]
async fn navigation_window_retains_unmasked_prev_under_programmatic_with_unmatched()
-> Result<()> {
    use crate::core::MIN_VALID_MATCH_SEQUENCE_NUMBER;
    use crate::functions::udwf::mr_prev_udwf;
    use datafusion::common::ScalarValue;

    let matcher = single_symbol_window_matcher(
        &[&[1, 10], &[2, 20]],
        &["a"],
        Pattern::Symbol(Symbol::Named("A".into())),
        lit(false),
        EmptyMatchesMode::WithUnmatched,
        (1, 0),
    )?;
    let prev_a = match_window_expr(
        WindowFunctionDefinition::WindowUDF(mr_prev_udwf()),
        vec![col("a"), lit(1_i64), lit(ScalarValue::Int64(None))],
        WindowFrameBound::CurrentRow,
        None,
        "prev_a",
    );

    let seq = col(MatchMetadataColumn::MatchSequenceNumber.as_ref());
    let filtered = LogicalPlanBuilder::from(matcher)
        .window(vec![prev_a])?
        .filter(
            seq.clone()
                .is_null()
                .or(seq.gt_eq(lit(MIN_VALID_MATCH_SEQUENCE_NUMBER))),
        )?
        .build()?;

    let ctx = SessionContext::new();
    let physical = MatchRecognizeQueryPlanner::new()
        .create_physical_plan(&filtered, &ctx.state())
        .await?;
    let plan = datafusion::physical_plan::displayable(physical.as_ref())
        .indent(true)
        .to_string();
    assert!(
        plan.contains("WindowAggExec") && !plan.contains("StreamingMatchWindowExec"),
        "unmasked mr_prev with unmatched rows must keep DataFusion's window:\n{plan}"
    );
    assert!(
        plan.find("FilterExec:").expect("navigation buffer filter")
            < plan.find("WindowAggExec").unwrap(),
        "navigation buffer filter must remain above the window:\n{plan}"
    );
    let batches = datafusion::physical_plan::collect(physical, ctx.task_ctx()).await?;
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
    Ok(())
}

#[tokio::test]
async fn navigation_windows_retain_unfiltered_aggregates_and_edges_with_prev_buffer_rows()
-> Result<()> {
    use crate::core::MIN_VALID_MATCH_SEQUENCE_NUMBER;
    use crate::functions::udwf::{mr_first_udwf, mr_last_udwf};
    use datafusion::functions_aggregate::sum::sum_udaf;

    let matcher = single_symbol_window_matcher(
        &[&[1, 100], &[2, 20]],
        &["v"],
        Pattern::Symbol(Symbol::Named("A".into())),
        col("seq").eq(lit(2_i64)),
        EmptyMatchesMode::Omit,
        (1, 0),
    )?;
    let make_window = |fun: WindowFunctionDefinition, name: &str| {
        match_window_expr(
            fun,
            vec![col("v")],
            WindowFrameBound::CurrentRow,
            None,
            name,
        )
    };
    let sum_v = make_window(WindowFunctionDefinition::AggregateUDF(sum_udaf()), "sum_v");
    let first_v = make_window(
        WindowFunctionDefinition::WindowUDF(mr_first_udwf()),
        "first_v",
    );
    let last_v = make_window(
        WindowFunctionDefinition::WindowUDF(mr_last_udwf()),
        "last_v",
    );
    let buffer_filter = col(MatchMetadataColumn::MatchSequenceNumber.as_ref())
        .gt_eq(lit(MIN_VALID_MATCH_SEQUENCE_NUMBER));

    let combined = LogicalPlanBuilder::from(matcher)
        .window(vec![sum_v, first_v, last_v])?
        .filter(buffer_filter)?
        .build()?;
    let ctx = SessionContext::new();
    let physical = MatchRecognizeQueryPlanner::new()
        .create_physical_plan(&combined, &ctx.state())
        .await?;
    let batches =
        datafusion::physical_plan::collect(Arc::clone(&physical), ctx.task_ctx()).await?;
    let batch = datafusion::arrow::compute::concat_batches(&physical.schema(), &batches)?;
    assert_int64_columns(
        &batch,
        &[
            ("sum_v", &[Some(120)]),
            ("first_v", &[Some(100)]),
            ("last_v", &[Some(20)]),
        ],
    );
    Ok(())
}

#[tokio::test]
async fn navigation_windows_retain_unmasked_shift_under_programmatic_show_empty()
-> Result<()> {
    use crate::core::{
        MAX_VALID_MATCH_SEQUENCE_NUMBER, MIN_VALID_MATCH_SEQUENCE_NUMBER,
        RepetitionQuantifier,
    };
    use crate::functions::udwf::{mr_next_udwf, mr_prev_udwf};
    use datafusion::arrow::array::Int64Array;
    use datafusion::common::ScalarValue;

    let pattern = Pattern::Repetition(
        Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
        RepetitionQuantifier::ZeroOrMore,
    );
    let seq = col(MatchMetadataColumn::MatchSequenceNumber.as_ref());
    let ctx = SessionContext::new();
    // Empty matches carry no navigation anchor and emit no halo rows, so
    // programmatic PREV and NEXT shifts both evaluate to NULL for every empty
    // match while keeping the FilterExec -> window pipeline intact.
    let expected = vec![(1, None), (2, None), (3, None)];
    let cases = [
        (
            "prev_v",
            1usize,
            0usize,
            mr_prev_udwf(),
            WindowFrameBound::CurrentRow,
            seq.clone().gt_eq(lit(MIN_VALID_MATCH_SEQUENCE_NUMBER)),
        ),
        (
            "next_v",
            0usize,
            1usize,
            mr_next_udwf(),
            WindowFrameBound::Following(ScalarValue::UInt64(Some(1))),
            seq.lt_eq(lit(MAX_VALID_MATCH_SEQUENCE_NUMBER)),
        ),
    ];

    for (col_name, prev_off, next_off, udwf, end_bound, buffer_filter) in cases {
        let matcher = single_symbol_window_matcher(
            &[&[1, 10], &[2, 20], &[3, 30]],
            &["v"],
            pattern.clone(),
            lit(false),
            EmptyMatchesMode::Show,
            (prev_off, next_off),
        )?;
        let shift_expr = match_window_expr(
            WindowFunctionDefinition::WindowUDF(udwf),
            vec![col("v"), lit(1_i64), lit(ScalarValue::Int64(None))],
            end_bound,
            None,
            col_name,
        );
        let filtered = LogicalPlanBuilder::from(matcher)
            .window(vec![shift_expr])?
            .filter(buffer_filter)?
            .build()?;

        let physical = MatchRecognizeQueryPlanner::new()
            .create_physical_plan(&filtered, &ctx.state())
            .await?;
        let plan = datafusion::physical_plan::displayable(physical.as_ref())
            .indent(true)
            .to_string();
        assert!(
            plan.contains("FilterExec:")
                && (plan.contains("StreamingMatchWindowExec:")
                    || plan.contains("WindowAggExec:")),
            "programmatic navigation pipeline must remain intact:\n{plan}"
        );
        let batches =
            datafusion::physical_plan::collect(Arc::clone(&physical), ctx.task_ctx())
                .await?;
        let batch =
            datafusion::arrow::compute::concat_batches(&physical.schema(), &batches)?;
        let match_numbers = batch
            .column_by_name(MatchMetadataColumn::MatchNumber.as_ref())
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let shifted = batch
            .column_by_name(col_name)
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let mut actual: Vec<(i64, Option<i64>)> = match_numbers
            .iter()
            .map(Option::unwrap)
            .zip(shifted.iter())
            .collect();
        actual.sort_by_key(|(match_number, _)| *match_number);
        assert_eq!(actual, expected, "unexpected {col_name} values");
    }
    Ok(())
}

#[tokio::test]
async fn statistical_absence_pruning_preserves_fallible_and_volatile_match_aware_defines()
-> Result<()> {
    use crate::core::NormalizedPattern;
    use datafusion::arrow::array::{BooleanArray, Int64Array, StringArray};
    use datafusion::common::stats::{ColumnStatistics, Precision};
    use datafusion::common::{ScalarValue, Statistics};
    use datafusion::execution::SessionStateBuilder;
    use datafusion::logical_expr::{
        ColumnarValue, Operator, Volatility, binary_expr, create_udf,
    };
    use datafusion::physical_plan::operator_statistics::{
        ClosureStatisticsProvider, StatisticsRegistry, StatisticsResult,
    };
    use datafusion::prelude::SessionConfig;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Exact source statistics prove static symbol B (`x > 100`) cannot match
    // on any row while keeping the input non-empty (`x in [0, 10]`).
    let provider = ClosureStatisticsProvider::with_matches(
        |plan| {
            plan.schema()
                .fields()
                .iter()
                .map(|field| field.name().as_str())
                .eq(["seq", "x", "denom"])
        },
        |plan, _| {
            let exact = |value| Precision::Exact(ScalarValue::Int64(Some(value)));
            let mut statistics = Statistics::new_unknown(plan.schema().as_ref());
            statistics.num_rows = Precision::Exact(2);
            statistics.column_statistics[1] = ColumnStatistics::new_unknown()
                .with_min_value(exact(0))
                .with_max_value(exact(10))
                .with_null_count(Precision::Exact(0));
            Ok(StatisticsResult::Computed(statistics.into()))
        },
    );
    let mut registry = StatisticsRegistry::new();
    registry.register(Arc::new(provider));
    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_config(SessionConfig::new().with_target_partitions(1))
        .with_statistics_registry(registry)
        .build();
    let ctx = SessionContext::new_with_state(state);

    let build_logical = |pattern: Pattern,
                         symbols: Vec<LogicalSymbolInput>,
                         extra_symbol_cols: Vec<Expr>|
     -> Result<LogicalPlan> {
        let mut projection = vec![col("seq"), col("x"), col("denom")];
        projection.extend(extra_symbol_cols);
        let input = LogicalPlanBuilder::values(vec![
            vec![lit(1_i64), lit(5_i64), lit(0_i64)],
            vec![lit(2_i64), lit(8_i64), lit(1_i64)],
        ])?
        .project(vec![
            col("column1").alias("seq"),
            col("column2").alias("x"),
            col("column3").alias("denom"),
        ])?
        .project(projection)?
        .build()?;
        Ok(logical_extension(MatchRecognize::try_new(
            input,
            LogicalMatchProgramInput {
                partition_by: vec![],
                order_by: vec![col("seq").sort(true, false)],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern,
                symbols,
                match_aware: None,
                output: LogicalMatchOutput::rows(
                    RowsPerMatch::AllRows(EmptyMatchesMode::Show),
                    MatchRecognizeOutputSpec::new(
                        vec![0],
                        vec![MatchMetadataColumn::Classifier],
                        vec![],
                    ),
                ),
                symbol_relationships: SymbolRelationships::default(),
            },
        )?))
    };

    let sym = |name: &str| Pattern::Symbol(Symbol::Named(name.into()));
    let pat_ab = Pattern::Concat(vec![sym("A"), sym("B")]);
    let pat_ab_or_c = Pattern::Alternation(vec![pat_ab.clone(), sym("C")]);
    let pat_a_start = Pattern::Concat(vec![sym("A"), Pattern::Symbol(Symbol::Start)]);

    let b_expr = || col("x").gt(lit(100_i64));
    let b_col = || b_expr().alias("__mr_symbol_b");
    let c_col = || lit(true).alias("__mr_symbol_c");
    let fallible_a = || {
        LogicalSymbolInput::incremental(
            "A",
            binary_expr(lit(1_i64), Operator::Divide, col("denom")).gt(lit(0_i64)),
        )
    };
    let safe_a = || LogicalSymbolInput::incremental("A", col("x").gt(lit(0_i64)));

    // Fallible DEFINE A with absent B: must NOT prune B via exact statistics
    // for either `PATTERN (A B)` or `PATTERN (A B | C)`, and executing must
    // surface the division-by-zero error instead of collapsing to Never or C.
    for (label, pattern, symbols, cols) in [
        (
            "fallible A B",
            pat_ab.clone(),
            vec![fallible_a(), LogicalSymbolInput::static_("B", b_expr())],
            vec![b_col()],
        ),
        (
            "fallible A B | C",
            pat_ab_or_c.clone(),
            vec![
                fallible_a(),
                LogicalSymbolInput::static_("B", b_expr()),
                LogicalSymbolInput::static_("C", lit(true)),
            ],
            vec![b_col(), c_col()],
        ),
    ] {
        let logical = build_logical(pattern.clone(), symbols, cols)?;
        let physical = MatchRecognizeQueryPlanner::new()
            .create_physical_plan(&logical, &ctx.state())
            .await?;
        let matcher = physical
            .downcast_ref::<MatchRecognizePatternExec>()
            .expect("expected MatchRecognizePatternExec");
        assert_eq!(
            matcher.program().normalized_pattern(),
            &NormalizedPattern::Ast(pattern),
            "{label}: statistical absence must not prune B when A is fallible"
        );
        let err = datafusion::physical_plan::collect(physical, ctx.task_ctx())
            .await
            .expect_err("fallible DEFINE A must fail at runtime");
        assert!(
            err.to_string().to_lowercase().contains("divide by zero"),
            "{label}: expected divide by zero, got {err}"
        );
    }

    // Volatile DEFINE A with absent B: must NOT collapse `PATTERN (A B)` to
    // Never, and executing must still invoke the volatile UDF on candidate rows.
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&calls);
    let volatile_udf = create_udf(
        "observed_absence_probe",
        vec![DataType::Int64],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(move |args: &[ColumnarValue]| {
            let rows = match &args[0] {
                ColumnarValue::Array(array) => array.len(),
                ColumnarValue::Scalar(_) => 1,
            };
            observed.fetch_add(rows, Ordering::Relaxed);
            Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(vec![
                true;
                rows
            ]))))
        }),
    );
    let volatile_logical = build_logical(
        pat_ab.clone(),
        vec![
            LogicalSymbolInput::incremental("A", volatile_udf.call(vec![col("x")])),
            LogicalSymbolInput::static_("B", b_expr()),
        ],
        vec![b_col()],
    )?;
    let volatile_physical = MatchRecognizeQueryPlanner::new()
        .create_physical_plan(&volatile_logical, &ctx.state())
        .await?;
    let volatile_matcher = volatile_physical
        .downcast_ref::<MatchRecognizePatternExec>()
        .expect("expected MatchRecognizePatternExec");
    assert_eq!(
        volatile_matcher.program().normalized_pattern(),
        &NormalizedPattern::Ast(pat_ab.clone()),
        "statistical absence must not prune B when A is volatile"
    );
    let batches =
        datafusion::physical_plan::collect(volatile_physical, ctx.task_ctx()).await?;
    let volatile_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(volatile_rows, 0);
    assert_eq!(
        calls.load(Ordering::Relaxed),
        2,
        "volatile DEFINE A must still execute on both rows"
    );

    // Structural impossibilities must STILL prune to Never even when
    // statistical absence pruning is disabled by a fallible DEFINE.
    let structural_logical = build_logical(pat_a_start, vec![fallible_a()], vec![])?;
    let structural_physical = MatchRecognizeQueryPlanner::new()
        .create_physical_plan(&structural_logical, &ctx.state())
        .await?;
    let structural_matcher = structural_physical
        .downcast_ref::<MatchRecognizePatternExec>()
        .expect("expected MatchRecognizePatternExec");
    assert_eq!(
        structural_matcher.program().normalized_pattern(),
        &NormalizedPattern::Never,
        "structural impossibility A ^ must still collapse to Never"
    );

    // Safe match-aware DEFINE A (`can_skip_candidate_evaluation == true`):
    // exact statistics still prune B, collapsing `A B` to Never and `A B | C` to C.
    let safe_ab = build_logical(
        pat_ab,
        vec![safe_a(), LogicalSymbolInput::static_("B", b_expr())],
        vec![b_col()],
    )?;
    let safe_ab_physical = MatchRecognizeQueryPlanner::new()
        .create_physical_plan(&safe_ab, &ctx.state())
        .await?;
    let safe_ab_matcher = safe_ab_physical
        .downcast_ref::<MatchRecognizePatternExec>()
        .expect("expected MatchRecognizePatternExec");
    assert_eq!(
        safe_ab_matcher.program().normalized_pattern(),
        &NormalizedPattern::Never,
        "safe match-aware program must still prune absent B in A B"
    );
    let safe_ab_batches =
        datafusion::physical_plan::collect(safe_ab_physical, ctx.task_ctx()).await?;
    assert_eq!(
        safe_ab_batches.iter().map(|b| b.num_rows()).sum::<usize>(),
        0
    );

    let safe_ab_or_c = build_logical(
        pat_ab_or_c,
        vec![
            safe_a(),
            LogicalSymbolInput::static_("B", b_expr()),
            LogicalSymbolInput::static_("C", lit(true)),
        ],
        vec![b_col(), c_col()],
    )?;
    let safe_ab_or_c_physical = MatchRecognizeQueryPlanner::new()
        .create_physical_plan(&safe_ab_or_c, &ctx.state())
        .await?;
    let safe_ab_or_c_matcher = safe_ab_or_c_physical
        .downcast_ref::<MatchRecognizePatternExec>()
        .expect("expected MatchRecognizePatternExec");
    assert_eq!(
        safe_ab_or_c_matcher.program().normalized_pattern(),
        &NormalizedPattern::Ast(sym("C")),
        "safe match-aware program must still prune absent B in A B | C"
    );
    let safe_batches = datafusion::physical_plan::collect(
        Arc::clone(&safe_ab_or_c_physical),
        ctx.task_ctx(),
    )
    .await?;
    let batch = datafusion::arrow::compute::concat_batches(
        &safe_ab_or_c_physical.schema(),
        &safe_batches,
    )?;
    let seqs = batch
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .iter()
        .collect::<Vec<_>>();
    let labels = batch
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .collect::<Vec<_>>();
    assert_eq!(seqs, vec![Some(1), Some(2)]);
    assert_eq!(labels, vec![Some("C"), Some("C")]);
    Ok(())
}

#[tokio::test]
async fn physical_fallback_match_number_predicate_rejects_halo_and_preserves_global_matches()
-> Result<()> {
    use crate::config::MatchRecognizeConfig;
    use crate::core::{
        MatchRecognizeDefinition, MatchRecognizeMeasure, MatchRecognizeNullOrdering,
        MatchRecognizeOutputContract, MatchRecognizeSortDirection,
        MatchRecognizeSortExpr,
    };
    use crate::execution::matching::{
        ExecutableIncrementalEvaluator, ExecutableSymbolEvaluator,
    };
    use crate::planning::{
        BoundMatchExpr, BoundMatchSpec, DefaultMatchRecognizePlanningContext,
        MatchMetadataFunction, MatchNavigation, MatchRecognizePlanningCapabilities,
        plan_match_recognize_node_from_source_with_capabilities,
    };
    use datafusion::arrow::array::Int64Array;
    use datafusion::common::{Column as LogicalColumn, ScalarValue};
    use datafusion::logical_expr::Operator;
    use datafusion::prelude::SessionConfig;

    let mut config = SessionConfig::new().with_target_partitions(4);
    let mut mr_cfg = MatchRecognizeConfig::default();
    mr_cfg.scheduler.parallel_no_partition_min_rows_per_task = 2;
    config.options_mut().extensions.insert(mr_cfg);
    let ctx = SessionContext::new_with_config(config);

    let seq_col = || BoundMatchExpr::InputColumn(LogicalColumn::from_name("seq"));
    let build_logical = |a_predicate: BoundMatchExpr| -> Result<LogicalPlan> {
        let input =
            LogicalPlanBuilder::values((1_i64..=8).map(|seq| vec![lit(seq)]).collect())?
                .project(vec![col("column1").alias("seq")])?
                .build()?;
        let spec = BoundMatchSpec {
            partition_by: vec![],
            order_by: vec![MatchRecognizeSortExpr {
                expr: seq_col(),
                direction: MatchRecognizeSortDirection::Asc,
                null_ordering: MatchRecognizeNullOrdering::Last,
            }],
            source_rows_per_match: RowsPerMatch::OneRow,
            after_match_skip: AfterMatchSkip::ToNextRow,
            pattern: Pattern::Concat(vec![
                Pattern::Symbol(Symbol::Named("A".into())),
                Pattern::Symbol(Symbol::Named("B".into())),
            ]),
            symbols: vec!["A".into(), "B".into()],
            definitions: vec![
                MatchRecognizeDefinition {
                    symbol: "A".into(),
                    predicate: a_predicate,
                },
                MatchRecognizeDefinition {
                    symbol: "B".into(),
                    predicate: BoundMatchExpr::Literal(ScalarValue::Boolean(Some(true))),
                },
            ],
            measures: vec![
                MatchRecognizeMeasure {
                    name: Some("match_no".into()),
                    expression: BoundMatchExpr::Metadata(
                        MatchMetadataFunction::MatchNumber,
                    ),
                },
                MatchRecognizeMeasure {
                    name: Some("start_seq".into()),
                    expression: BoundMatchExpr::Navigation(MatchNavigation::First {
                        expr: Box::new(seq_col()),
                        offset: None,
                    }),
                },
            ],
            output: MatchRecognizeOutputContract::Derived,
        };
        let mut planning_ctx = DefaultMatchRecognizePlanningContext::new();
        plan_match_recognize_node_from_source_with_capabilities(
            &mut planning_ctx,
            input,
            spec,
            MatchRecognizePlanningCapabilities::default(),
        )
    };

    let collect_pairs = |plan: Arc<dyn ExecutionPlan>| {
        let task_ctx = ctx.task_ctx();
        async move {
            let batches =
                datafusion::physical_plan::collect(Arc::clone(&plan), task_ctx).await?;
            let batch =
                datafusion::arrow::compute::concat_batches(&plan.schema(), &batches)?;
            let seqs = batch
                .column_by_name("seq")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let match_numbers = batch
                .column_by_name(MatchMetadataColumn::MatchNumber.as_ref())
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            Ok::<_, DataFusionError>(
                seqs.iter()
                    .zip(match_numbers.iter())
                    .map(|(seq, num)| (seq.unwrap(), num.unwrap()))
                    .collect::<Vec<_>>(),
            )
        }
    };

    // Control: the same parallel-eligible 8-row shape without MATCH_NUMBER()
    // enters Halo and produces all 7 overlapping matches across chunks.
    let control_pred = BoundMatchExpr::Binary {
        left: Box::new(seq_col()),
        op: Operator::Gt,
        right: Box::new(BoundMatchExpr::Literal(ScalarValue::Int64(Some(0)))),
    };
    let control_plan = MatchRecognizeQueryPlanner::new()
        .create_physical_plan(&build_logical(control_pred)?, &ctx.state())
        .await?;
    assert_eq!(
        control_plan.name(),
        "HaloFinalizeExec",
        "control query should qualify for parallel Halo execution"
    );
    let expected_control: Vec<(i64, i64)> =
        (1_i64..=7).flat_map(|m| [(m, m), (m + 1, m)]).collect();
    assert_eq!(collect_pairs(control_plan).await?, expected_control);

    // Physical-fallback MATCH_NUMBER() predicates must reject Halo and return
    // exact global match rows (never duplicating MATCH_NUMBER() = 1 per chunk).
    let match_num = || BoundMatchExpr::Metadata(MatchMetadataFunction::MatchNumber);
    let cast_eq_one = BoundMatchExpr::Binary {
        left: Box::new(BoundMatchExpr::Cast {
            expr: Box::new(match_num()),
            data_type: DataType::Utf8,
        }),
        op: Operator::Eq,
        right: Box::new(BoundMatchExpr::Literal(ScalarValue::Utf8(Some("1".into())))),
    };
    let bitwise_odd_or_five = BoundMatchExpr::Binary {
        left: Box::new(BoundMatchExpr::Binary {
            left: Box::new(BoundMatchExpr::Binary {
                left: Box::new(match_num()),
                op: Operator::BitwiseAnd,
                right: Box::new(BoundMatchExpr::Literal(ScalarValue::Int64(Some(1)))),
            }),
            op: Operator::Eq,
            right: Box::new(BoundMatchExpr::Literal(ScalarValue::Int64(Some(1)))),
        }),
        op: Operator::Or,
        right: Box::new(BoundMatchExpr::Binary {
            left: Box::new(seq_col()),
            op: Operator::Eq,
            right: Box::new(BoundMatchExpr::Literal(ScalarValue::Int64(Some(5)))),
        }),
    };

    for (label, predicate, expected_rows) in [
        (
            "CAST(MATCH_NUMBER() AS VARCHAR) = '1'",
            cast_eq_one,
            vec![(1, 1), (2, 1)],
        ),
        (
            "(MATCH_NUMBER() & 1) = 1 OR seq = 5",
            bitwise_odd_or_five,
            vec![(1, 1), (2, 1), (5, 2), (6, 2), (6, 3), (7, 3)],
        ),
    ] {
        let physical = MatchRecognizeQueryPlanner::new()
            .create_physical_plan(&build_logical(predicate)?, &ctx.state())
            .await?;
        let matcher = physical
            .downcast_ref::<MatchRecognizePatternExec>()
            .unwrap_or_else(|| {
                panic!(
                    "{label}: expected direct MatchRecognizePatternExec without Halo, got {}",
                    physical.name()
                )
            });
        let program = matcher.program().as_ref();
        assert!(
            matches!(
                program.user_symbol_programs().next().unwrap().evaluator(),
                ExecutableSymbolEvaluator::Incremental(
                    ExecutableIncrementalEvaluator::Physical { .. }
                )
            ),
            "{label}: predicate must exercise Physical fallback"
        );
        assert!(
            program.has_global_match_number_predicate(),
            "{label}: expected has_global_match_number_predicate = true"
        );
        assert!(
            !program.stream_requirements().independent_candidate_starts,
            "{label}: expected independent_candidate_starts = false"
        );
        assert!(
            matcher.policy().parallel_qualification().is_none(),
            "{label}: HaloQualification must reject physical MATCH_NUMBER() predicate"
        );
        assert_eq!(
            collect_pairs(physical).await?,
            expected_rows,
            "{label}: unexpected match rows"
        );
    }

    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn case_nullability_widening_binds_row_values_and_static_extractions() -> Result<()>
{
    use datafusion::arrow::util::display::array_value_to_string;
    use datafusion::execution::SessionStateBuilder;

    let ctx = crate::new_match_recognize_context(
        SessionStateBuilder::new().with_default_features(),
    )?;
    for (sql, expected) in [
        // The projected CASE is a passthrough RowValue at predicate binding.
        (
            "WITH src AS (
            SELECT id, CASE WHEN y = x THEN x ELSE 0 END AS v
            FROM (VALUES (1, CAST(NULL AS BIGINT), 1), (2, 10, 10)) AS t(id, x, y)
          ) SELECT id FROM src MATCH_RECOGNIZE (
            ORDER BY id ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS v >= SUM(A.v)
          ) ORDER BY id",
            vec!["1", "2"],
        ),
        // The inline CASE becomes a StaticExtraction matcher input slot.
        (
            "WITH src AS (
            SELECT * FROM (VALUES (1, CAST(NULL AS BIGINT), 1), (2, 10, 10)) AS t(id, x, y)
          ) SELECT id FROM src MATCH_RECOGNIZE (
            ORDER BY id ALL ROWS PER MATCH PATTERN (A+)
            DEFINE A AS (CASE WHEN y = x THEN x ELSE 0 END) >= SUM(A.y)
          ) ORDER BY id",
            vec!["2"],
        ),
    ] {
        let batches = ctx.sql(sql).await?.collect().await?;
        let actual = batches
            .iter()
            .flat_map(|batch| {
                (0..batch.num_rows())
                    .map(move |row| array_value_to_string(batch.column(0), row).unwrap())
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, expected, "{sql}");
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn non_static_disjointness_does_not_promote_possessive_over_fallible_define()
-> Result<()> {
    use crate::core::{NormalizedPattern, RepetitionQuantifier};
    use datafusion::arrow::array::{ArrayRef, Int64Array};
    use datafusion::arrow::datatypes::{Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::execution::SessionStateBuilder;
    use datafusion::prelude::SessionConfig;

    let ctx = crate::new_match_recognize_context(
        SessionStateBuilder::new()
            .with_config(SessionConfig::new().with_target_partitions(1))
            .with_default_features(),
    )?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("x", DataType::Int64, false),
        Field::new("z", DataType::Int64, false),
    ]));
    ctx.register_batch(
        "t_fail",
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(Int64Array::from(vec![1, 1])) as ArrayRef,
                Arc::new(Int64Array::from(vec![1, 0])) as ArrayRef,
            ],
        )?,
    )?;
    ctx.register_batch(
        "t_ok",
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
                Arc::new(Int64Array::from(vec![1, 1, -1])) as ArrayRef,
                Arc::new(Int64Array::from(vec![1, 0, 1])) as ArrayRef,
            ],
        )?,
    )?;

    let find_quantifier =
        |plan: &Arc<dyn ExecutionPlan>| -> Result<RepetitionQuantifier> {
            let mut found = None;
            plan.apply(|node| {
                if let Some(matcher) = node.downcast_ref::<MatchRecognizePatternExec>() {
                    found = Some(match matcher.program().normalized_pattern() {
                        NormalizedPattern::Ast(Pattern::Concat(parts)) => {
                            match parts.as_slice() {
                                [Pattern::Repetition(_, q), Pattern::Symbol(_)] => {
                                    q.clone()
                                }
                                other => panic!("unexpected pattern parts: {other:?}"),
                            }
                        }
                        other => panic!("unexpected normalized pattern: {other:?}"),
                    });
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
            Ok(found.expect("expected MatchRecognizePatternExec in physical plan"))
        };

    // A and B share `x > 0` as BooleanAnd and are disjoint only via non-static
    // MATCH_SEQUENCE_NUMBER(); must NOT promote `A+ B` to possessive `A++ B`
    // and must surface B's `1 / 0` error on row 2.
    let fail_plan = ctx
        .sql(
            "SELECT seq FROM t_fail MATCH_RECOGNIZE (
                ORDER BY seq
                ALL ROWS PER MATCH
                PATTERN (A+ B)
                DEFINE
                    A AS x > 0 AND MATCH_SEQUENCE_NUMBER() <= 2,
                    B AS x > 0 AND 1 / z > 0 AND MATCH_SEQUENCE_NUMBER() > 2
            )",
        )
        .await?
        .create_physical_plan()
        .await?;
    assert_eq!(
        find_quantifier(&fail_plan)?,
        RepetitionQuantifier::OneOrMore,
        "non-static disjointness must not promote A+ B to possessive over fallible B"
    );
    let err = datafusion::physical_plan::collect(fail_plan, ctx.task_ctx())
        .await
        .expect_err("evaluating B on row 2 must raise divide by zero");
    assert!(
        err.to_string().to_lowercase().contains("divide by zero"),
        "{err}"
    );

    // Positive control: disjoint materialized BooleanAnd guards (`x > 0` vs
    // `x < 0`) still promote `A+ B` to possessive `A++ B` even when B is fallible.
    let ok_plan = ctx
        .sql(
            "SELECT seq FROM t_ok MATCH_RECOGNIZE (
                ORDER BY seq
                ALL ROWS PER MATCH
                PATTERN (A+ B)
                DEFINE
                    A AS x > 0 AND MATCH_SEQUENCE_NUMBER() <= 2,
                    B AS x < 0 AND 1 / z > 0 AND MATCH_SEQUENCE_NUMBER() > 2
            )",
        )
        .await?
        .create_physical_plan()
        .await?;
    assert_eq!(
        find_quantifier(&ok_plan)?,
        RepetitionQuantifier::OneOrMorePossessive,
        "disjoint materialized BooleanAnd guards should retain possessive promotion"
    );
    let batches =
        datafusion::physical_plan::collect(Arc::clone(&ok_plan), ctx.task_ctx()).await?;
    let batch = datafusion::arrow::compute::concat_batches(&ok_plan.schema(), &batches)?;
    assert_int64_columns(&batch, &[("seq", &[Some(1), Some(2), Some(3)])]);
    Ok(())
}

#[tokio::test]
async fn private_groups_rejects_selected_summaries_and_shadowed_partition_keys()
-> Result<()> {
    use crate::core::{
        MatchRecognizeDefinition, MatchRecognizeMeasure, MatchRecognizeNullOrdering,
        MatchRecognizeOutputContract, MatchRecognizeSortDirection,
        MatchRecognizeSortExpr,
    };
    use crate::planning::{
        BoundMatchAggregateCall, BoundMatchExpr, BoundMatchSpec,
        DefaultMatchRecognizePlanningContext, MatchMetadataFunction,
        MatchRecognizePlanningCapabilities, plan_match_recognize_from_source,
        plan_match_recognize_node_from_source_with_capabilities,
    };
    use datafusion::arrow::array::{ArrayRef, Int64Array};
    use datafusion::arrow::datatypes::{Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::common::stats::{ColumnStatistics, Precision};
    use datafusion::common::{Column as LogicalColumn, ScalarValue, Statistics};
    use datafusion::datasource::MemTable;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::functions_aggregate::count::count_udaf;
    use datafusion::logical_expr::expr::AggregateFunction;
    use datafusion::physical_plan::operator_statistics::{
        ClosureStatisticsProvider, StatisticsRegistry, StatisticsResult,
    };
    use datafusion::prelude::SessionConfig;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
    ]));
    let ks: Vec<i64> = (0..32).map(|i| if i < 16 { 1 } else { 2 }).collect();
    let seqs: Vec<i64> = (0..32).map(|i| (i % 16) + 1).collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(ks)) as ArrayRef,
            Arc::new(Int64Array::from(seqs)) as ArrayRef,
        ],
    )?;

    let make_ctx = |target_partitions: usize| -> Result<SessionContext> {
        let provider = ClosureStatisticsProvider::with_matches(
            |plan| plan.children().is_empty() && plan.schema().index_of("k").is_ok(),
            |plan, _| {
                let mut statistics = Statistics::new_unknown(plan.schema().as_ref());
                statistics.num_rows = Precision::Exact(32);
                if let Ok(index) = plan.schema().index_of("k") {
                    statistics.column_statistics[index] = ColumnStatistics::new_unknown()
                        .with_null_count(Precision::Exact(0))
                        .with_distinct_count(Precision::Exact(2));
                }
                Ok(StatisticsResult::Computed(statistics.into()))
            },
        );
        let mut registry = StatisticsRegistry::new();
        registry.register(Arc::new(provider));
        let mut config = SessionConfig::new().with_target_partitions(target_partitions);
        let mut mr_cfg = MatchRecognizeConfig::default();
        mr_cfg.scheduler.parallel_no_partition_min_rows_per_task = 2;
        config.options_mut().extensions.insert(mr_cfg);
        let ctx = crate::new_match_recognize_context(
            SessionStateBuilder::new()
                .with_default_features()
                .with_config(config)
                .with_statistics_registry(registry),
        )?;
        let table = MemTable::try_new(Arc::clone(&schema), vec![vec![batch.clone()]])?
            .with_sort_order(vec![vec![
                col("k").sort(true, false),
                col("seq").sort(true, false),
            ]]);
        ctx.register_table("t", Arc::new(table))?;
        Ok(ctx)
    };

    let build_spec = || BoundMatchSpec {
        partition_by: vec![BoundMatchExpr::InputColumn(LogicalColumn::from_name("k"))],
        order_by: vec![MatchRecognizeSortExpr {
            expr: BoundMatchExpr::InputColumn(LogicalColumn::from_name("seq")),
            direction: MatchRecognizeSortDirection::Asc,
            null_ordering: MatchRecognizeNullOrdering::Last,
        }],
        source_rows_per_match: RowsPerMatch::OneRow,
        after_match_skip: AfterMatchSkip::ToNextRow,
        pattern: Pattern::Concat(vec![
            Pattern::Symbol(Symbol::Named("A".into())),
            Pattern::Symbol(Symbol::Named("B".into())),
        ]),
        symbols: vec!["A".into(), "B".into()],
        definitions: vec![
            MatchRecognizeDefinition {
                symbol: "A".into(),
                predicate: BoundMatchExpr::Literal(ScalarValue::Boolean(Some(true))),
            },
            MatchRecognizeDefinition {
                symbol: "B".into(),
                predicate: BoundMatchExpr::Literal(ScalarValue::Boolean(Some(true))),
            },
        ],
        measures: vec![
            MatchRecognizeMeasure {
                name: Some("m".into()),
                expression: BoundMatchExpr::Aggregate(BoundMatchAggregateCall {
                    name: "count".into(),
                    args: vec![BoundMatchExpr::Literal(ScalarValue::Int64(Some(1)))],
                    distinct: false,
                    filter: None,
                    order_by: vec![],
                    null_treatment: None,
                    wildcard_symbol: None,
                }),
            },
            MatchRecognizeMeasure {
                name: Some("mn".into()),
                expression: BoundMatchExpr::Metadata(MatchMetadataFunction::MatchNumber),
            },
        ],
        output: MatchRecognizeOutputContract::Derived,
    };

    let mn_col = || col(MatchMetadataColumn::MatchNumber.as_ref());
    let count_star = || {
        Expr::AggregateFunction(AggregateFunction::new_udf(
            count_udaf(),
            vec![lit(1_i64)],
            false,
            None,
            vec![],
            None,
        ))
        .alias("cnt")
    };
    let build_outer = |mr_node: LogicalPlan, k_expr: Expr| -> Result<LogicalPlan> {
        LogicalPlanBuilder::from(mr_node)
            .project(vec![k_expr, mn_col()])?
            .aggregate(vec![col("k"), mn_col()], vec![count_star()])?
            .project(vec![col("k"), col("cnt")])?
            .build()
    };

    let build_summary_node = |ctx: &SessionContext| {
        let ctx = ctx.clone();
        let spec = build_spec();
        async move {
            let input =
                LogicalPlanBuilder::from(ctx.table("t").await?.into_unoptimized_plan())
                    .project(vec![col("k").alias("k"), col("seq")])?
                    .build()?;
            let mut planning_ctx = DefaultMatchRecognizePlanningContext::new();
            let mr_plan =
                plan_match_recognize_from_source(&mut planning_ctx, input, spec)?;
            let LogicalPlan::Projection(mr_proj) = mr_plan else {
                panic!("expected projection over SelectedSummaries MatchRecognize");
            };
            let LogicalPlan::Extension(ext) = mr_proj.input.as_ref() else {
                panic!("expected MatchRecognize extension node");
            };
            let mr = ext
                .node
                .as_any()
                .downcast_ref::<MatchRecognize>()
                .expect("expected MatchRecognize node");
            assert!(mr.program().output().finalizes_selected_summaries());
            assert_eq!(mr.program().rows_per_match(), &RowsPerMatch::OneRow);
            assert_eq!(mr.program().partition_by(), &[col("k")]);
            let summary_col =
                mr.program().output().selected_match_summaries()[0].column_name();
            Ok::<_, DataFusionError>((mr_proj.input.as_ref().clone(), summary_col))
        }
    };

    let collect_pairs = |ctx: &SessionContext, plan: Arc<dyn ExecutionPlan>| {
        let task_ctx = ctx.task_ctx();
        async move {
            let batches =
                datafusion::physical_plan::collect(Arc::clone(&plan), task_ctx).await?;
            let batch =
                datafusion::arrow::compute::concat_batches(&plan.schema(), &batches)?;
            let ks = batch
                .column_by_name("k")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let cnts = batch
                .column_by_name("cnt")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let mut pairs: Vec<(i64, i64)> = ks
                .iter()
                .zip(cnts.iter())
                .map(|(k, cnt)| (k.unwrap(), cnt.unwrap()))
                .collect();
            pairs.sort_unstable();
            Ok::<_, DataFusionError>(pairs)
        }
    };

    let single_ctx = make_ctx(1)?;
    let (single_mr, single_summary) = build_summary_node(&single_ctx).await?;
    let single_outer = build_outer(single_mr, col(&single_summary).alias("k"))?;
    let single_physical = single_ctx
        .state()
        .create_physical_plan(&single_outer)
        .await?;
    let expected = collect_pairs(&single_ctx, single_physical).await?;
    assert_eq!(expected, vec![(2, 2); 15]);

    let parallel_ctx = make_ctx(4)?;
    let (parallel_mr, parallel_summary) = build_summary_node(&parallel_ctx).await?;
    let parallel_outer =
        build_outer(parallel_mr.clone(), col(&parallel_summary).alias("k"))?;
    let LogicalPlan::Projection(shadowed_summary_proj) = &parallel_outer else {
        panic!("expected outer projection");
    };
    assert!(
        private_groups::project(shadowed_summary_proj)?.is_none(),
        "outer GROUP BY over SelectedSummaries with shadowed k must not rewrite"
    );

    // SelectedSummaries must also be rejected even when `k` is not shadowed.
    let unshadowed_summary = build_outer(parallel_mr, col("k"))?;
    let LogicalPlan::Projection(unshadowed_summary_proj) = &unshadowed_summary else {
        panic!("expected outer projection");
    };
    assert!(
        private_groups::project(unshadowed_summary_proj)?.is_none(),
        "SelectedSummaries ONE ROW node must never be rewritten by private_groups"
    );

    let parallel_physical = parallel_ctx
        .state()
        .create_physical_plan(&parallel_outer)
        .await?;
    let plan_str = datafusion::physical_plan::displayable(parallel_physical.as_ref())
        .indent(true)
        .to_string();
    assert!(plan_str.contains("HaloChunkExec:"), "{plan_str}");
    assert!(plan_str.contains("HaloFinalizeExec:"), "{plan_str}");
    assert!(
        !plan_str.lines().any(|line| {
            line.contains("AggregateExec:") && line.contains("__mr_halo_chunk_id")
        }),
        "{plan_str}"
    );
    let actual = collect_pairs(&parallel_ctx, parallel_physical).await?;
    assert_eq!(actual, expected);

    // An AllRows(Show) ONE ROW node with an intervening projection shadowing `k`
    // must also be rejected, while an unmodified passthrough still qualifies.
    let row_input =
        LogicalPlanBuilder::from(parallel_ctx.table("t").await?.into_unoptimized_plan())
            .project(vec![col("k").alias("k"), col("seq")])?
            .build()?;
    let mut row_planning_ctx = DefaultMatchRecognizePlanningContext::new();
    let row_mr = plan_match_recognize_node_from_source_with_capabilities(
        &mut row_planning_ctx,
        row_input,
        build_spec(),
        MatchRecognizePlanningCapabilities::default(),
    )?;
    let shadowed_rows = build_outer(row_mr.clone(), lit(2_i64).alias("k"))?;
    let LogicalPlan::Projection(shadowed_rows_proj) = &shadowed_rows else {
        panic!("expected outer projection");
    };
    assert!(
        private_groups::project(shadowed_rows_proj)?.is_none(),
        "intervening projection shadowing partition key k must block private_groups"
    );
    let passthrough_rows = build_outer(row_mr, col("k"))?;
    let LogicalPlan::Projection(passthrough_rows_proj) = &passthrough_rows else {
        panic!("expected outer projection");
    };
    assert!(
        private_groups::project(passthrough_rows_proj)?.is_some(),
        "AllRows(Show) ONE ROW node with unmodified k should still qualify"
    );

    Ok(())
}

#[test]
fn running_window_wrap_cow_borrows_when_no_match_window_present() -> Result<()> {
    let plain = LogicalPlanBuilder::values(vec![vec![lit(1_i64)]])?
        .project(vec![col("column1").alias("x")])?
        .build()?;
    let wrapped = super::super::running_window::wrap_cow(Cow::Borrowed(&plain))?;
    assert!(matches!(wrapped, Cow::Borrowed(_)));

    // Plain non-MATCH_RECOGNIZE queries whose columns happen to be named
    // `__mr_match_number` must not be wrapped in `MatchWindow`.
    let plain_with_mn =
        LogicalPlanBuilder::values(vec![vec![lit(1_i64), lit(1_i64), lit(10_i64)]])?
            .project(vec![
                col("column1").alias(MatchMetadataColumn::MatchNumber.as_ref()),
                col("column2").alias(MatchMetadataColumn::MatchSequenceNumber.as_ref()),
                col("column3").alias("a"),
            ])?
            .window(vec![match_window_expr(
                WindowFunctionDefinition::AggregateUDF(
                    datafusion::functions_aggregate::sum::sum_udaf(),
                ),
                vec![col("a")],
                WindowFrameBound::CurrentRow,
                None,
                "sum_a",
            )])?
            .build()?;
    let wrapped_plain_mn =
        super::super::running_window::wrap_cow(Cow::Borrowed(&plain_with_mn))?;
    assert!(matches!(wrapped_plain_mn, Cow::Borrowed(_)));

    let matcher = single_symbol_window_matcher(
        &[&[1, 10]],
        &["a"],
        Pattern::Symbol(Symbol::Named("A".into())),
        lit(true),
        EmptyMatchesMode::Show,
        (0, 0),
    )?;
    let sum_a = match_window_expr(
        WindowFunctionDefinition::AggregateUDF(
            datafusion::functions_aggregate::sum::sum_udaf(),
        ),
        vec![col("a")],
        WindowFrameBound::CurrentRow,
        Some(col(MatchMetadataColumn::Classifier.as_ref()).is_not_null()),
        "sum_a",
    );
    let windowed = LogicalPlanBuilder::from(matcher.clone())
        .window(vec![sum_a.clone()])?
        .build()?;
    let wrapped_window =
        super::super::running_window::wrap_cow(Cow::Borrowed(&windowed))?;
    assert!(matches!(wrapped_window, Cow::Owned(_)));

    // Windows above `PhysicalMatchOutput` (inserted by `finalize_match_output` /
    // `attach_limit_bounds` before `wrap_cow`) must also be wrapped in `MatchWindow`.
    let LogicalPlan::Extension(ext) = matcher else {
        panic!("expected MatchRecognize extension");
    };
    let mr = ext
        .node
        .as_any()
        .downcast_ref::<MatchRecognize>()
        .expect("MatchRecognize node")
        .clone();
    let wrapped_mr = LogicalPlan::Extension(Extension {
        node: Arc::new(private_groups::PhysicalMatchOutput::try_new(mr)?),
    });
    let windowed_wrapped = LogicalPlanBuilder::from(wrapped_mr)
        .window(vec![sum_a])?
        .build()?;
    let wrapped_pmo =
        super::super::running_window::wrap_cow(Cow::Borrowed(&windowed_wrapped))?;
    assert!(matches!(wrapped_pmo, Cow::Owned(_)));
    assert!(wrapped_pmo.exists(|node| {
        Ok(matches!(
            node,
            LogicalPlan::Extension(ext)
                if ext.node.as_any().is::<super::super::running_window::MatchWindow>()
        ))
    })?);
    Ok(())
}

#[tokio::test]
async fn grouped_selected_summaries_over_nested_materialized_ctes() -> Result<()> {
    use datafusion::functions_aggregate::sum::sum_udaf;
    use datafusion::logical_expr::{
        MaterializedCte, MaterializedCteId, MaterializedCtePlan, MaterializedCteScan,
        expr::AggregateFunction,
    };
    use datafusion::prelude::SessionConfig;

    let scan = |id, name, schema| {
        LogicalPlan::MaterializedCte(MaterializedCtePlan::Scan(MaterializedCteScan::new(
            id, name, schema,
        )))
    };
    let cte = |id, name, body, cont| -> Result<LogicalPlan> {
        Ok(LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(
            MaterializedCte::try_new(id, name, Arc::new(body), Arc::new(cont))?,
        )))
    };

    let (outer_id, inner_id) = (MaterializedCteId::next(), MaterializedCteId::next());
    let outer_body = LogicalPlanBuilder::values(
        [(1_i64, 10_i64), (2, 20), (3, 30), (4, 40)]
            .map(|(s, v)| vec![lit(s), lit(v)])
            .into(),
    )?
    .project(vec![
        col("column1").alias("seq"),
        col("column2").alias("val"),
    ])?
    .build()?;
    let inner_body = scan(outer_id, "outer_cte", Arc::clone(outer_body.schema()));
    let matcher_input = LogicalPlanBuilder::from(scan(
        inner_id,
        "inner_cte",
        Arc::clone(inner_body.schema()),
    ))
    .project(vec![
        col("seq"),
        col("val"),
        lit(true).alias("__mr_symbol_a"),
    ])?
    .build()?;

    let visible = MatchRecognizeOutputSpec::new(
        vec![0],
        vec![MatchMetadataColumn::MatchNumber],
        vec![],
    );
    let private = MatchRecognizeOutputSpec::new(
        vec![1],
        vec![MatchMetadataColumn::Classifier],
        vec![],
    );
    let agg = AggregateFunction::new_udf(
        sum_udaf(),
        vec![col("val") + lit(1_i64)],
        false,
        Some(Box::new(is_matched_expr())),
        vec![],
        None,
    );
    let (_, field) = Expr::AggregateFunction(agg.clone())
        .to_field(private.build_df_schema(matcher_input.schema())?.as_ref())?;
    let summary = LogicalSelectedMatchSummary::new(MatchSummaryField::new(0, field), agg);
    let summary_col = summary.column_name();
    let a = Pattern::Symbol(Symbol::Named("A".into()));
    let matcher = MatchRecognize::try_new(
        matcher_input,
        LogicalMatchProgramInput {
            partition_by: vec![],
            order_by: vec![col("seq").sort(true, false)],
            after_skip: AfterMatchSkip::PastLastRow,
            pattern: Pattern::Concat(vec![a.clone(), a]),
            symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
            match_aware: None,
            output: LogicalMatchOutput::selected_summaries(
                visible,
                private,
                vec![summary],
            ),
            symbol_relationships: SymbolRelationships::default(),
        },
    )?;
    assert!(matcher.grouped_output_plan()?.is_some());

    let inner = cte(
        inner_id,
        "inner_cte",
        inner_body,
        logical_extension(matcher),
    )?;
    let plan = LogicalPlanBuilder::from(cte(outer_id, "outer_cte", outer_body, inner)?)
        .sort(vec![col("seq").sort(true, false)])?
        .build()?;

    for target_partitions in [1, 2] {
        let ctx = SessionContext::new_with_config(
            SessionConfig::new().with_target_partitions(target_partitions),
        );
        let physical = MatchRecognizeQueryPlanner::new()
            .create_physical_plan(&plan, &ctx.state())
            .await?;
        let plan_str = datafusion::physical_plan::displayable(physical.as_ref())
            .indent(true)
            .to_string();
        assert!(
            plan_str.contains("MaterializedCteExec: name=outer_cte")
                && plan_str.contains("MaterializedCteExec: name=inner_cte")
                && plan_str.contains("MaterializedCteScanExec: name=inner_cte")
                && plan_str.contains("AggregateExec:"),
            "{plan_str}"
        );
        let batches =
            datafusion::physical_plan::collect(Arc::clone(&physical), ctx.task_ctx())
                .await?;
        let batch =
            datafusion::arrow::compute::concat_batches(&physical.schema(), &batches)?;
        assert_int64_columns(
            &batch,
            &[
                ("seq", &[Some(1), Some(3)]),
                (
                    MatchMetadataColumn::MatchNumber.as_ref(),
                    &[Some(1), Some(2)],
                ),
                (&summary_col, &[Some(32), Some(72)]),
            ],
        );
    }
    Ok(())
}

#[cfg(feature = "sql")]
fn plan_display(plan: &dyn ExecutionPlan) -> String {
    datafusion::physical_plan::displayable(plan)
        .indent(true)
        .to_string()
}

/// Compact, human-readable operator route summary for inline transcript tests
/// (projects only routing-significant operators so tests stay resilient to
/// incidental DataFusion EXPLAIN formatting changes).
#[cfg(feature = "sql")]
fn plan_route_summary(plan: &dyn ExecutionPlan) -> String {
    fn field_val<'a>(line: &'a str, key: &str) -> Option<&'a str> {
        let rest = line.split_once(key)?.1;
        Some(rest.split([',', ']', ' ']).next().unwrap_or(rest))
    }
    fn strip_col_indices(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        let mut chars = s.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '@' && chars.peek().is_some_and(char::is_ascii_digit) {
                while chars.peek().is_some_and(char::is_ascii_digit) {
                    chars.next();
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    let mut nodes = Vec::new();
    for raw in plan_display(plan).lines() {
        let line = raw.trim();
        let summary = if line.starts_with("HaloChunkExec:") {
            let core = field_val(line, "core_rows=").unwrap_or("?");
            let pk = if line.contains("parallel_keyed=true") {
                ", parallel_keyed"
            } else {
                ""
            };
            Some(format!("HaloChunk(core={core}{pk})"))
        } else if line.starts_with("HaloFinalizeExec:") {
            let ren = field_val(line, "renumber_match_number=").unwrap_or("?");
            let pk = if line.contains("parallel_keyed=true") {
                ", parallel_keyed"
            } else {
                ""
            };
            Some(format!("HaloFinalize(renumber={ren}{pk})"))
        } else if line.starts_with("MatchRecognizePatternExec:") {
            let mut tags = Vec::new();
            if line.contains("static_input=PackedComparisons") {
                tags.push("PackedComparisons".to_string());
            }
            if let Some(fetch) = field_val(line, "fetch=") {
                tags.push(format!("fetch={fetch}"));
            }
            Some(if tags.is_empty() {
                "Matcher".into()
            } else {
                format!("Matcher({})", tags.join(", "))
            })
        } else if line.starts_with("RepartitionExec:") {
            let part = line
                .split_once("partitioning=")
                .map(|(_, r)| r.split(", input_partitions=").next().unwrap_or(r))
                .unwrap_or("?");
            let ins = field_val(line, "input_partitions=").unwrap_or("?");
            let po = if line.contains("preserve_order=true") {
                ", preserve_order"
            } else {
                ""
            };
            Some(format!(
                "Repartition({}, in={ins}{po})",
                strip_col_indices(part)
            ))
        } else if line.starts_with("AggregateExec:") {
            Some(format!("Agg({})", field_val(line, "mode=").unwrap_or("?")))
        } else if line.starts_with("HashGroupedOrderExec:") {
            Some(format!(
                "HGO(emit={})",
                field_val(line, "emit=").unwrap_or("?")
            ))
        } else if line.starts_with("BoundedWindowAggExec:") {
            Some("BoundedWindow".into())
        } else if line.starts_with("SortExec:") {
            Some("Sort".into())
        } else if line.starts_with("CoalescePartitionsExec:") {
            Some("Coalesce".into())
        } else if line.starts_with("EmptyExec") {
            Some("Empty".into())
        } else {
            None
        };
        if let Some(s) = summary {
            nodes.push(s);
        }
    }
    nodes.join(" -> ")
}

#[cfg(feature = "sql")]
fn k_ts_val_schema() -> datafusion::arrow::datatypes::SchemaRef {
    use datafusion::arrow::datatypes::{Field, Schema};
    Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]))
}

#[cfg(feature = "sql")]
fn k_ts_val_batch(
    rows: impl IntoIterator<Item = (i64, i64, i64)>,
) -> Result<datafusion::arrow::record_batch::RecordBatch> {
    use datafusion::arrow::array::{ArrayRef, Int64Array};
    use datafusion::arrow::record_batch::RecordBatch;
    let (mut ks, mut tss, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for (k, ts, val) in rows {
        ks.push(k);
        tss.push(ts);
        vals.push(val);
    }
    Ok(RecordBatch::try_new(
        k_ts_val_schema(),
        vec![
            Arc::new(Int64Array::from(ks)) as ArrayRef,
            Arc::new(Int64Array::from(tss)) as ArrayRef,
            Arc::new(Int64Array::from(vals)) as ArrayRef,
        ],
    )?)
}

#[cfg(feature = "sql")]
fn stats_halo_ctx(
    partitions: Vec<Vec<datafusion::arrow::record_batch::RecordBatch>>,
    sort_order: Vec<datafusion::logical_expr::SortExpr>,
    total_rows: usize,
    distinct_k: Option<usize>,
    target_partitions: usize,
    batch_size: usize,
    configure: impl FnOnce(&mut MatchRecognizeConfig),
) -> Result<SessionContext> {
    use datafusion::common::Statistics;
    use datafusion::common::stats::{ColumnStatistics, Precision};
    use datafusion::datasource::MemTable;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::physical_plan::operator_statistics::{
        ClosureStatisticsProvider, StatisticsRegistry, StatisticsResult,
    };
    use datafusion::prelude::SessionConfig;

    let provider = ClosureStatisticsProvider::with_matches(
        |plan| plan.children().is_empty() && plan.schema().index_of("ts").is_ok(),
        move |plan, _| {
            let mut stats = Statistics::new_unknown(plan.schema().as_ref());
            stats.num_rows = Precision::Exact(total_rows);
            if let (Some(ndv), Ok(idx)) = (distinct_k, plan.schema().index_of("k")) {
                stats.column_statistics[idx] = ColumnStatistics::new_unknown()
                    .with_null_count(Precision::Exact(0))
                    .with_distinct_count(Precision::Exact(ndv));
            }
            Ok(StatisticsResult::Computed(stats.into()))
        },
    );
    let mut registry = StatisticsRegistry::new();
    registry.register(Arc::new(provider));
    let mut cfg = SessionConfig::new()
        .with_target_partitions(target_partitions)
        .with_batch_size(batch_size);
    let mut mr = MatchRecognizeConfig::default();
    configure(&mut mr);
    cfg.options_mut().extensions.insert(mr);
    let ctx = crate::new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(cfg)
            .with_statistics_registry(registry),
    )?;
    let mut table = MemTable::try_new(k_ts_val_schema(), partitions)?;
    if !sort_order.is_empty() {
        table = table.with_sort_order(vec![sort_order]);
    }
    ctx.register_table("t", Arc::new(table))?;
    Ok(ctx)
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn limit_bounds_skip_halo_when_within_core_rows() -> Result<()> {
    let batch = k_ts_val_batch((1..=2_i64).flat_map(|k| {
        (1..=512_i64).map(move |ts| (k, ts, if ts % 2 == 1 { 5 } else { 25 }))
    }))?;
    let sort = vec![col("k").sort(true, false), col("ts").sort(true, false)];
    let ctx = stats_halo_ctx(vec![vec![batch]], sort, 1024, Some(2), 4, 32, |mr| {
        mr.scheduler.parallel_no_partition_min_rows_per_task = 64
    })?;

    let limit_base = "SELECT k, mn, first_ts FROM t MATCH_RECOGNIZE (
                          PARTITION BY k ORDER BY ts
                          MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts
                          ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
                      )";
    let mut transcript = Vec::new();
    for (scenario, suffix) in [
        (
            "small LIMIT skips Halo (LIMIT 5 OFFSET 3)",
            "LIMIT 5 OFFSET 3",
        ),
        ("large LIMIT keeps Halo (LIMIT 200)", "LIMIT 200"),
        (
            "ordered LIMIT keeps Halo (ORDER BY first_ts DESC LIMIT 5)",
            "ORDER BY first_ts DESC LIMIT 5",
        ),
        (
            "zero-row LIMIT skips Halo (LIMIT 0 OFFSET 100000)",
            "LIMIT 0 OFFSET 100000",
        ),
    ] {
        let plan = ctx
            .sql(&format!("{limit_base} {suffix}"))
            .await?
            .create_physical_plan()
            .await?;
        transcript.push(format!(
            "{scenario} => {}",
            plan_route_summary(plan.as_ref())
        ));
    }
    assert_eq!(
        transcript.join("\n"),
        "\
small LIMIT skips Halo (LIMIT 5 OFFSET 3) => Coalesce -> Matcher(PackedComparisons, fetch=8) -> Repartition(Hash([k], 4), in=1)
large LIMIT keeps Halo (LIMIT 200) => Coalesce -> HaloFinalize(renumber=true, parallel_keyed) -> Repartition(Hash([k], 4), in=4, preserve_order) -> Matcher(PackedComparisons) -> Repartition(Hash([k, __mr_halo_chunk_id], 4), in=1) -> HaloChunk(core=64, parallel_keyed)
ordered LIMIT keeps Halo (ORDER BY first_ts DESC LIMIT 5) => Sort -> HaloFinalize(renumber=true, parallel_keyed) -> Repartition(Hash([k], 4), in=4, preserve_order) -> Matcher(PackedComparisons) -> Repartition(Hash([k, __mr_halo_chunk_id], 4), in=1) -> HaloChunk(core=64, parallel_keyed)
zero-row LIMIT skips Halo (LIMIT 0 OFFSET 100000) => Empty"
    );
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn limit_pushdown_into_match_recognize_stops_early_and_preserves_grouped_order()
-> Result<()> {
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::common::stats::Precision;
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::datasource::MemTable;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::prelude::SessionConfig;

    // 16 batches * 32 rows = 512 rows in 1 partition so early LIMIT stop visibly bounds input_rows.
    let mut seq = 1_i64;
    let batches: Vec<_> = (0..16_i64)
        .map(|b| {
            k_ts_val_batch((0..32_i64).map(|i| {
                let ts = seq;
                seq += 1;
                ((b % 4) + 1, ts, if i % 2 == 0 { 5 } else { 25 })
            }))
        })
        .collect::<Result<_>>()?;

    let ctx = crate::new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(
                SessionConfig::new()
                    .with_target_partitions(1)
                    .with_batch_size(32),
            ),
    )?;
    ctx.register_table(
        "ordered_t",
        Arc::new(
            MemTable::try_new(k_ts_val_schema(), vec![batches.clone()])?
                .with_sort_order(vec![vec![col("ts").sort(true, false)]]),
        ),
    )?;
    ctx.register_table(
        "unordered_t",
        Arc::new(MemTable::try_new(k_ts_val_schema(), vec![batches])?),
    )?;

    let find_matcher = |plan: &Arc<dyn ExecutionPlan>| -> Result<Arc<dyn ExecutionPlan>> {
        let mut found = None;
        plan.apply(|node| {
            if node.downcast_ref::<MatchRecognizePatternExec>().is_some() {
                found = Some(Arc::clone(node));
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(found.expect("expected MatchRecognizePatternExec"))
    };

    // 1. LIMIT 3 stops early (input_rows <= 128 << 512) and clamps statistics <= 3.
    let limit_plan = ctx
        .sql(
            "SELECT mn, last_val FROM ordered_t MATCH_RECOGNIZE (
                 ORDER BY ts MEASURES MATCH_NUMBER() AS mn, LAST(val) AS last_val
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) LIMIT 3",
        )
        .await?
        .create_physical_plan()
        .await?;
    assert!(plan_display(limit_plan.as_ref()).contains(", fetch=3"));
    let matcher = find_matcher(&limit_plan)?;
    assert_eq!(matcher.fetch(), Some(3));
    assert!(
        input_statistics(matcher.as_ref(), &ctx.state())
            .unwrap()
            .num_rows
            .get_value()
            .is_some_and(|&n| n <= 3)
    );
    let out = datafusion::physical_plan::collect(Arc::clone(&limit_plan), ctx.task_ctx())
        .await?;
    assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
    let metrics = matcher.metrics().unwrap();
    assert_eq!(metrics.output_rows(), Some(3));
    let input_rows = metrics
        .sum_by_name("input_rows")
        .map(|v| v.as_usize())
        .unwrap_or(0);
    assert!(
        (1..=128).contains(&input_rows),
        "expected early stop, got input_rows={input_rows}"
    );

    // 2. with_fetch(Some(0)) emits 0 rows without polling input and clears stats.
    let zero = matcher.with_fetch(Some(0)).unwrap();
    assert!(plan_display(zero.as_ref()).contains(", fetch=0"));
    let zero_stats = input_statistics(zero.as_ref(), &ctx.state()).unwrap();
    assert_eq!(zero_stats.num_rows, Precision::Exact(0));
    assert_eq!(zero_stats.total_byte_size, Precision::Exact(0));
    assert!(zero_stats.column_statistics.iter().all(|c| {
        c.null_count == Precision::Exact(0)
            && c.distinct_count == Precision::Exact(0)
            && c.min_value == Precision::Absent
            && c.max_value == Precision::Absent
    }));
    let zout =
        datafusion::physical_plan::collect(Arc::clone(&zero), ctx.task_ctx()).await?;
    assert_eq!(zout.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
    assert_eq!(
        zero.metrics()
            .and_then(|m| m.sum_by_name("input_rows"))
            .map(|v| v.as_usize())
            .unwrap_or(0),
        0
    );

    // 3. LIMIT 5 OFFSET 3 pushes fetch=8 and emits rows 4..=8.
    let offset_plan = ctx
        .sql(
            "SELECT mn FROM ordered_t MATCH_RECOGNIZE (
                 ORDER BY ts MEASURES MATCH_NUMBER() AS mn
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) LIMIT 5 OFFSET 3",
        )
        .await?
        .create_physical_plan()
        .await?;
    assert_eq!(find_matcher(&offset_plan)?.fetch(), Some(8));
    let ob = datafusion::arrow::compute::concat_batches(
        &offset_plan.schema(),
        &datafusion::physical_plan::collect(Arc::clone(&offset_plan), ctx.task_ctx())
            .await?,
    )?;
    assert_int64_columns(
        &ob,
        &[("mn", &[Some(4), Some(5), Some(6), Some(7), Some(8)])],
    );

    // 4. Keyed 1-partition LIMIT 5 keeps HashGroupedOrderExec at emit=partition_key_order
    // and stays 1 partition when re-optimized under target_partitions=4.
    let keyed_plan = ctx
        .sql(
            "SELECT k, mn FROM unordered_t MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) LIMIT 5",
        )
        .await?
        .create_physical_plan()
        .await?;
    let keyed_str = plan_display(keyed_plan.as_ref());
    assert!(
        keyed_str.contains("HashGroupedOrderExec:")
            && keyed_str.contains("emit=partition_key_order")
            && keyed_str.contains(", fetch=5"),
        "{keyed_str}"
    );
    let kb = datafusion::arrow::compute::concat_batches(
        &keyed_plan.schema(),
        &datafusion::physical_plan::collect(Arc::clone(&keyed_plan), ctx.task_ctx())
            .await?,
    )?;
    assert_int64_columns(
        &kb,
        &[
            ("k", &[Some(1); 5]),
            ("mn", &[Some(1), Some(2), Some(3), Some(4), Some(5)]),
        ],
    );
    let reopt_ctx = crate::new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(SessionConfig::new().with_target_partitions(4)),
    )?;
    let reopt = DefaultPhysicalPlanner::default().optimize_physical_plan(
        keyed_plan,
        &reopt_ctx.state(),
        |_, _| {},
    )?;
    assert_eq!(reopt.output_partitioning().partition_count(), 1);
    assert_eq!(
        datafusion::physical_plan::collect(reopt, reopt_ctx.task_ctx())
            .await?
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        5
    );

    // 5. Multi-partition fetch stats: whole=Inexact(fetch*4), per-partition=Inexact(fetch), fetch=0=Exact(0).
    let multi_ctx = crate::new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(SessionConfig::new().with_target_partitions(4)),
    )?;
    let multi_parts: Vec<_> = (0..4_i64)
        .map(|p| {
            Ok(vec![k_ts_val_batch(
                (1..=32_i64).map(|ts| (p + 1, ts, if ts % 2 == 1 { 5 } else { 25 })),
            )?])
        })
        .collect::<Result<_>>()?;
    multi_ctx.register_table(
        "multi_t",
        Arc::new(MemTable::try_new(k_ts_val_schema(), multi_parts)?),
    )?;
    let multi_plan = multi_ctx
        .sql(
            "SELECT k, mn FROM multi_t MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) LIMIT 5",
        )
        .await?
        .create_physical_plan()
        .await?;
    assert!(plan_display(multi_plan.as_ref()).contains("emit=unordered"));
    let mm = find_matcher(&multi_plan)?;
    assert_eq!(
        (mm.output_partitioning().partition_count(), mm.fetch()),
        (4, Some(5))
    );
    let sctx = StatisticsContext::new();
    assert_eq!(
        sctx.compute(mm.as_ref(), &StatisticsArgs::new())?.num_rows,
        Precision::Inexact(20)
    );
    assert_eq!(
        sctx.compute(mm.as_ref(), &StatisticsArgs::new().with_partition(Some(0)))?
            .num_rows,
        Precision::Inexact(5)
    );
    let zm = mm.with_fetch(Some(0)).unwrap();
    assert_eq!(
        sctx.compute(zm.as_ref(), &StatisticsArgs::new())?.num_rows,
        Precision::Exact(0)
    );
    assert_eq!(
        datafusion::physical_plan::collect(Arc::clone(&zm), multi_ctx.task_ctx())
            .await?
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        0
    );
    assert_eq!(zm.metrics().unwrap().output_rows(), Some(0));

    // 6. Absorbed LIMIT on a streaming (unbounded) input upgrades boundedness to Bounded
    // so pipeline-breaking outer aggregates/sorts plan and execute cleanly, while
    // with_fetch(None) restores Unbounded.
    #[derive(Debug)]
    struct InfiniteMatches {
        schema: datafusion::arrow::datatypes::SchemaRef,
        batch: RecordBatch,
    }
    impl datafusion::physical_plan::streaming::PartitionStream for InfiniteMatches {
        fn schema(&self) -> &datafusion::arrow::datatypes::SchemaRef {
            &self.schema
        }
        fn execute(
            &self,
            _ctx: Arc<datafusion::execution::TaskContext>,
        ) -> datafusion::physical_plan::SendableRecordBatchStream {
            use futures::StreamExt;
            let batch = self.batch.clone();
            Box::pin(
                datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
                    Arc::clone(&self.schema),
                    futures::stream::once(async move { Ok(batch) })
                        .chain(futures::stream::pending()),
                ),
            )
        }
    }
    let stream_batch =
        k_ts_val_batch((1..=32_i64).map(|ts| (1, ts, if ts % 2 == 1 { 5 } else { 25 })))?;
    let stream_table = datafusion::catalog::streaming::StreamingTable::try_new(
        k_ts_val_schema(),
        vec![Arc::new(InfiniteMatches {
            schema: k_ts_val_schema(),
            batch: stream_batch,
        })],
    )?
    .with_infinite_table(true)
    .with_sort_order(vec![col("ts").sort(true, false)]);
    ctx.register_table("stream_t", Arc::new(stream_table))?;
    let stream_agg_plan = ctx
        .sql(
            "SELECT COUNT(*) AS n FROM (
                 SELECT mn FROM stream_t MATCH_RECOGNIZE (
                     ORDER BY ts MEASURES MATCH_NUMBER() AS mn
                     ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
                 ) LIMIT 5
             )",
        )
        .await?
        .create_physical_plan()
        .await?;
    let stream_matcher = find_matcher(&stream_agg_plan)?;
    assert_eq!(stream_matcher.fetch(), Some(5));
    assert_eq!(stream_matcher.boundedness(), Boundedness::Bounded);
    assert!(matches!(
        stream_matcher.with_fetch(None).unwrap().boundedness(),
        Boundedness::Unbounded { .. }
    ));
    let stream_out = datafusion::arrow::compute::concat_batches(
        &stream_agg_plan.schema(),
        &datafusion::physical_plan::collect(stream_agg_plan, ctx.task_ctx()).await?,
    )?;
    assert_int64_columns(&stream_out, &[("n", &[Some(5)])]);

    // 7. OOB partition execute rejection on fetch == Some(0) (both 1p and 4p plans).
    assert!(
        zero.execute(1, ctx.task_ctx()).is_err(),
        "1p fetch=0 must reject OOB partition 1"
    );
    assert!(
        zm.execute(4, multi_ctx.task_ctx()).is_err(),
        "4p fetch=0 must reject OOB partition 4"
    );

    // 8. Chained with_fetch(Some(0)).with_fetch(Some(1)) on an unbounded matcher
    //    with `requires_infinite_memory: true` (PATTERN (A B+)) must NOT retain
    //    stale Boundedness::Bounded.
    let bounded_plus_plan = ctx
        .sql(
            "SELECT mn FROM ordered_t MATCH_RECOGNIZE (
                 ORDER BY ts MEASURES MATCH_NUMBER() AS mn
                 ONE ROW PER MATCH PATTERN (A B+) DEFINE A AS val < 10, B AS val >= 20
             )",
        )
        .await?
        .create_physical_plan()
        .await?;
    let bounded_plus_matcher = find_matcher(&bounded_plus_plan)?;
    let child_schema = bounded_plus_matcher.children()[0].schema();
    let empty_stream_batch = RecordBatch::new_empty(Arc::clone(&child_schema));
    let streaming_child: Arc<dyn ExecutionPlan> = Arc::new(
        datafusion::physical_plan::streaming::StreamingTableExec::try_new(
            Arc::clone(&child_schema),
            vec![Arc::new(InfiniteMatches {
                schema: child_schema,
                batch: empty_stream_batch,
            })],
            None,
            None,
            true,
            None,
        )?,
    );
    let inf_matcher = bounded_plus_matcher.replace_children(
        vec![streaming_child],
        datafusion::physical_plan::execution_plan::ReplaceChildrenOptions::new(
            datafusion::physical_plan::execution_plan::ChildrenPropertiesMode::Recompute,
        ),
    )?;
    assert_eq!(
        inf_matcher.boundedness(),
        Boundedness::Unbounded {
            requires_infinite_memory: true
        }
    );
    let inf_zero = inf_matcher.with_fetch(Some(0)).unwrap();
    assert_eq!(inf_zero.boundedness(), Boundedness::Bounded);
    let inf_one = inf_zero.with_fetch(Some(1)).unwrap();
    assert_eq!(
        inf_one.boundedness(),
        Boundedness::Unbounded {
            requires_infinite_memory: true
        }
    );

    // 9. Absorbed 1-partition keyed LIMIT 1 must stay SinglePartition when
    //    EnsureRequirements re-runs with target_partitions = 4 (no limit multiplication).
    let tp1_cfg = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(2);
    let tp1_ctx = crate::new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(tp1_cfg),
    )?;
    let keyed_batch = k_ts_val_batch(
        (1..=8_i64).flat_map(|k| [(k, 1, 5), (k, 2, 25), (k, 3, 5), (k, 4, 25)]),
    )?;
    tp1_ctx.register_table(
        "keyed_tp1",
        Arc::new(MemTable::try_new(
            k_ts_val_schema(),
            vec![vec![keyed_batch]],
        )?),
    )?;
    let lim1_plan = tp1_ctx
        .sql(
            "SELECT k, mn FROM keyed_tp1 MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) LIMIT 1",
        )
        .await?
        .create_physical_plan()
        .await?;
    let lim1_matcher = find_matcher(&lim1_plan)?;
    assert_eq!(lim1_matcher.fetch(), Some(1));
    assert_eq!(lim1_matcher.output_partitioning().partition_count(), 1);
    let mut cfg4 = tp1_ctx.state().config_options().as_ref().clone();
    cfg4.execution.target_partitions = 4;
    let reopt = datafusion::physical_optimizer::PhysicalOptimizerRule::optimize(
        &datafusion::physical_optimizer::ensure_requirements::EnsureRequirements::new(),
        Arc::clone(&lim1_plan),
        &cfg4,
    )?;
    datafusion::physical_optimizer::sanity_checker::check_plan_tree_sanity(
        &reopt,
        &cfg4.optimizer,
    )?;
    let reopt_matcher = find_matcher(&reopt)?;
    assert_eq!(
        reopt_matcher.output_partitioning().partition_count(),
        1,
        "1p absorbed LIMIT 1 fanned out under EnsureRequirements(tp=4):\n{}",
        plan_display(reopt.as_ref())
    );
    let reopt_rows: usize = datafusion::physical_plan::collect(reopt, tp1_ctx.task_ctx())
        .await?
        .iter()
        .map(RecordBatch::num_rows)
        .sum();
    assert_eq!(reopt_rows, 1);
    Ok(())
}

#[tokio::test]
async fn attach_limit_bounds_preserves_grouped_output_plan() -> Result<()> {
    use crate::core::MatchSummaryField;
    use crate::planning::logical::{
        LogicalMatchOutput, LogicalMatchProgramInput, LogicalSelectedMatchSummary,
        LogicalSymbolInput, MatchRecognize,
    };
    use datafusion::functions_aggregate::sum::sum_udaf;
    use datafusion::logical_expr::expr::AggregateFunction;
    use datafusion::prelude::SessionConfig;

    let base_input = LogicalPlanBuilder::values(
        [(1_i64, 10_i64), (2, 20), (3, 30), (4, 40)]
            .map(|(s, v)| vec![lit(s), lit(v)])
            .into(),
    )?
    .project(vec![
        col("column1").alias("seq"),
        col("column2").alias("val"),
    ])?
    .build()?;
    let matcher_input = LogicalPlanBuilder::from(base_input)
        .project(vec![
            col("seq"),
            col("val"),
            lit(true).alias("__mr_symbol_a"),
        ])?
        .build()?;
    let visible = MatchRecognizeOutputSpec::new(
        vec![0],
        vec![MatchMetadataColumn::MatchNumber],
        vec![],
    );
    let private = MatchRecognizeOutputSpec::new(
        vec![1],
        vec![MatchMetadataColumn::Classifier],
        vec![],
    );
    let agg = AggregateFunction::new_udf(
        sum_udaf(),
        vec![col("val") + lit(1_i64)],
        false,
        Some(Box::new(is_matched_expr())),
        vec![],
        None,
    );
    let (_, field) = Expr::AggregateFunction(agg.clone())
        .to_field(private.build_df_schema(matcher_input.schema())?.as_ref())?;
    let summary = LogicalSelectedMatchSummary::new(MatchSummaryField::new(0, field), agg);
    let a = Pattern::Symbol(Symbol::Named("A".into()));
    let matcher = MatchRecognize::try_new(
        matcher_input,
        LogicalMatchProgramInput {
            partition_by: vec![],
            order_by: vec![col("seq").sort(true, false)],
            after_skip: AfterMatchSkip::PastLastRow,
            pattern: Pattern::Concat(vec![a.clone(), a]),
            symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
            match_aware: None,
            output: LogicalMatchOutput::selected_summaries(
                visible,
                private,
                vec![summary],
            ),
            symbol_relationships: SymbolRelationships::default(),
        },
    )?;
    assert!(matcher.grouped_output_plan()?.is_some());

    let limited = LogicalPlanBuilder::from(logical_extension(matcher))
        .limit(0, Some(1))?
        .build()?;
    let ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(2));
    let physical = MatchRecognizeQueryPlanner::new()
        .create_physical_plan(&limited, &ctx.state())
        .await?;
    let total_rows: usize = datafusion::physical_plan::collect(physical, ctx.task_ctx())
        .await?
        .iter()
        .map(|b| b.num_rows())
        .sum();
    assert_eq!(total_rows, 1);
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn keyed_private_chunk_halo_preserves_hash_partitioning_for_single_stage_aggregate()
-> Result<()> {
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::physical_plan::Partitioning;

    let batch = k_ts_val_batch((1..=2_i64).flat_map(|k| {
        (1..=128_i64).map(move |ts| (k, ts, if ts % 2 == 1 { 5 } else { 20 + k }))
    }))?;
    let sort = vec![col("k").sort(true, false), col("ts").sort(true, false)];
    let make_ctx = |disable_halo: bool| {
        stats_halo_ctx(
            vec![vec![batch.clone()]],
            sort.clone(),
            256,
            Some(2),
            4,
            8192,
            |mr| {
                mr.scheduler.parallel_no_partition_min_rows_per_task = 8;
                mr.diagnostics.disable_parallel_no_partition = disable_halo;
            },
        )
    };

    let sql = "SELECT k, first_ts, vals FROM t MATCH_RECOGNIZE (
                   PARTITION BY k ORDER BY ts
                   MEASURES FIRST(ts) AS first_ts, ARRAY_AGG(val ORDER BY ts) AS vals
                   ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
               ) ORDER BY k, first_ts";
    let halo_ctx = make_ctx(false)?;
    let halo_plan = halo_ctx.sql(sql).await?.create_physical_plan().await?;
    assert_eq!(
        plan_route_summary(halo_plan.as_ref()),
        "Sort -> Agg(SinglePartitioned) -> Matcher(PackedComparisons) -> Repartition(Hash([k, __mr_halo_chunk_id], 4), in=1) -> HaloChunk(core=8, parallel_keyed)"
    );
    let mut saw_hash_matcher = false;
    halo_plan.apply(|node| {
        if let Some(m) = node.downcast_ref::<MatchRecognizePatternExec>()
            && let Partitioning::Hash(exprs, 4) = m.properties().output_partitioning()
        {
            assert_eq!(exprs.len(), 2);
            saw_hash_matcher = true;
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    assert!(saw_hash_matcher, "expected Hash([k, chunk_id], 4)");

    let expected =
        pretty_format_batches(&make_ctx(true)?.sql(sql).await?.collect().await?)?
            .to_string();
    let actual = pretty_format_batches(
        &datafusion::physical_plan::collect(halo_plan, halo_ctx.task_ctx()).await?,
    )?
    .to_string();
    assert_eq!(actual, expected);
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn parallel_keyed_halo_lifts_single_partition_gate_for_low_ndv_presorted_input()
-> Result<()> {
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::datasource::MemTable;

    let make_parts = |key_order: [i64; 2]| -> Result<Vec<Vec<_>>> {
        (0..4_i64)
            .map(|p| {
                Ok(vec![k_ts_val_batch(key_order.into_iter().flat_map(
                    move |k| {
                        (0..32_i64).map(move |j| {
                            let ts = p * 32 + j + 1;
                            (k, ts, if ts % 2 == 0 { 5 } else { 20 + k })
                        })
                    },
                ))?])
            })
            .collect()
    };
    let parts = make_parts([1, 2])?;
    let sort_asc = vec![col("k").sort(true, false), col("ts").sort(true, false)];
    let make_ctx = |ndv: usize, disable_halo: bool| {
        stats_halo_ctx(
            parts.clone(),
            sort_asc.clone(),
            256,
            Some(ndv),
            4,
            8192,
            |mr| {
                mr.scheduler.parallel_no_partition_min_rows_per_task = 8;
                mr.diagnostics.disable_parallel_no_partition = disable_halo;
            },
        )
    };

    // 1. Low NDV (2 < 4) on 4-partition pre-sorted input: projected & omitted key both stream
    // with zero CoalescePartitionsExec, zero SortExec, zero HashGroupedOrderExec, zero group ID.
    let low_ndv = make_ctx(2, false)?;
    let baseline = make_ctx(2, true)?;
    let projected_sql = "SELECT k, mn, first_ts, last_val FROM t MATCH_RECOGNIZE (
                             PARTITION BY k ORDER BY ts
                             MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(val) AS last_val
                             ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
                         ) ORDER BY k, mn";
    let omitted_sql = "SELECT mn, first_ts, last_val FROM t MATCH_RECOGNIZE (
                           PARTITION BY k ORDER BY ts
                           MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(val) AS last_val
                           ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
                       ) ORDER BY first_ts, mn, last_val";
    let mut transcript = Vec::new();
    for (label, sql) in [
        ("low-NDV projected key", projected_sql),
        ("low-NDV omitted key", omitted_sql),
    ] {
        let plan = low_ndv.sql(sql).await?.create_physical_plan().await?;
        transcript.push(format!("{label} => {}", plan_route_summary(plan.as_ref())));
        let actual = pretty_format_batches(
            &datafusion::physical_plan::collect(plan, low_ndv.task_ctx()).await?,
        )?
        .to_string();
        let expected = pretty_format_batches(&baseline.sql(sql).await?.collect().await?)?
            .to_string();
        assert_eq!(actual, expected, "{label} parity mismatch");
    }

    // 2. High NDV (16 >= 4) stays on ordinary route.
    let high_plan = make_ctx(16, false)?
        .sql(projected_sql)
        .await?
        .create_physical_plan()
        .await?;
    transcript.push(format!(
        "high-NDV ordinary route => {}",
        plan_route_summary(high_plan.as_ref())
    ));

    // 3. DESC NULLS FIRST pre-sorted keys also stay sort-free inside Halo with exact parity.
    let desc_table: Arc<dyn datafusion::datasource::TableProvider> = Arc::new(
        MemTable::try_new(k_ts_val_schema(), make_parts([2, 1])?)?.with_sort_order(vec![
            vec![col("k").sort(false, true), col("ts").sort(true, false)],
        ]),
    );
    low_ndv.register_table("skewed_desc", Arc::clone(&desc_table))?;
    baseline.register_table("skewed_desc", desc_table)?;
    let desc_sql = "SELECT k, mn, first_ts FROM skewed_desc MATCH_RECOGNIZE (
                        PARTITION BY k ORDER BY ts
                        MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts
                        ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
                    ) ORDER BY k, mn";
    let desc_plan = low_ndv.sql(desc_sql).await?.create_physical_plan().await?;
    transcript.push(format!(
        "DESC NULLS FIRST presorted => {}",
        plan_route_summary(desc_plan.as_ref())
    ));
    assert_eq!(
        transcript.join("\n"),
        "\
low-NDV projected key => HaloFinalize(renumber=true, parallel_keyed) -> Repartition(Hash([k], 4), in=4, preserve_order) -> Matcher(PackedComparisons) -> Repartition(Hash([k, __mr_halo_chunk_id], 4), in=4, preserve_order) -> HaloChunk(core=8, parallel_keyed) -> Repartition(Hash([k], 4), in=4, preserve_order)
low-NDV omitted key => Sort -> HaloFinalize(renumber=true, parallel_keyed) -> Repartition(Hash([k], 4), in=4, preserve_order) -> Matcher(PackedComparisons) -> Repartition(Hash([k, __mr_halo_chunk_id], 4), in=4, preserve_order) -> HaloChunk(core=8, parallel_keyed) -> Repartition(Hash([k], 4), in=4, preserve_order)
high-NDV ordinary route => Matcher(PackedComparisons) -> HGO(emit=partition_key_order) -> Repartition(Hash([k], 4), in=4)
DESC NULLS FIRST presorted => Sort -> HaloFinalize(renumber=true, parallel_keyed) -> Repartition(Hash([k], 4), in=4, preserve_order) -> Matcher(PackedComparisons) -> Repartition(Hash([k, __mr_halo_chunk_id], 4), in=4, preserve_order) -> HaloChunk(core=8, parallel_keyed) -> Repartition(Hash([k], 4), in=4, preserve_order)"
    );
    assert_eq!(
        pretty_format_batches(
            &datafusion::physical_plan::collect(desc_plan, low_ndv.task_ctx()).await?
        )?
        .to_string(),
        pretty_format_batches(&baseline.sql(desc_sql).await?.collect().await?)?
            .to_string()
    );
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn parallel_keyed_halo_deduplicates_duplicate_partition_keys() -> Result<()> {
    use datafusion::arrow::array::Int64Array;
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};

    let parts: Vec<_> = (0..4_i64)
        .map(|p| {
            Ok(vec![k_ts_val_batch((1..=2_i64).flat_map(move |k| {
                (0..32_i64).map(move |j| {
                    let ts = p * 32 + j + 1;
                    (k, ts, [5, 15, 25][(ts as usize) % 3])
                })
            }))?])
        })
        .collect::<Result<_>>()?;
    let sort = vec![col("k").sort(true, false), col("ts").sort(true, false)];
    let make_ctx = |disable_halo: bool| {
        stats_halo_ctx(parts.clone(), sort.clone(), 256, Some(2), 4, 16, |mr| {
            mr.diagnostics.disable_parallel_no_partition = disable_halo;
            mr.scheduler.parallel_no_partition_min_rows_per_task = 8;
        })
    };
    let (base_ctx, halo_ctx) = (make_ctx(true)?, make_ctx(false)?);

    let mut transcript = Vec::new();

    // 1. Duplicate PARTITION BY k, k WITHOUT ORDER BY: exact matched (k, ts) rows + dense mns.
    let sql_no_order = "SELECT k, ts, mn FROM t MATCH_RECOGNIZE (
                            PARTITION BY k, k MEASURES MATCH_NUMBER() AS mn
                            ALL ROWS PER MATCH PATTERN (A) DEFINE A AS val < 10
                        ) ORDER BY k, ts";
    let no_ord_plan = halo_ctx
        .sql(sql_no_order)
        .await?
        .create_physical_plan()
        .await?;
    transcript.push(format!(
        "duplicate PARTITION BY (no ORDER BY) => {}",
        plan_route_summary(no_ord_plan.as_ref())
    ));
    let extract = |batches: &[RecordBatch]| {
        let mut rows = Vec::new();
        let mut by_k = std::collections::BTreeMap::<i64, Vec<i64>>::new();
        for b in batches {
            let c = |i| b.column(i).as_any().downcast_ref::<Int64Array>().unwrap();
            let (ks, tss, mns) = (c(0), c(1), c(2));
            for r in 0..b.num_rows() {
                rows.push((ks.value(r), tss.value(r)));
                by_k.entry(ks.value(r)).or_default().push(mns.value(r));
            }
        }
        for v in by_k.values_mut() {
            v.sort_unstable();
        }
        (rows, by_k)
    };
    assert_eq!(
        extract(
            &datafusion::physical_plan::collect(no_ord_plan, halo_ctx.task_ctx()).await?
        ),
        extract(&base_ctx.sql(sql_no_order).await?.collect().await?)
    );

    // 2. Duplicate PARTITION BY k, k WITH ORDER BY ts: HaloChunkExec advertises [k, chunk_id, ts]
    // and stays streaming with zero SortExec inside Halo.
    let sql_with_order = "SELECT k, ts, mn, first_ts FROM t MATCH_RECOGNIZE (
                              PARTITION BY k, k ORDER BY ts
                              MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts
                              ALL ROWS PER MATCH PATTERN (A B C)
                              DEFINE A AS val < 10, B AS val >= 10 AND val < 20, C AS val >= 20
                          ) ORDER BY k, ts, mn";
    let with_ord_plan = halo_ctx
        .sql(sql_with_order)
        .await?
        .create_physical_plan()
        .await?;
    let mut chunk_ord = None;
    with_ord_plan.apply(|node| {
        if node.name() == "HaloChunkExec" {
            chunk_ord = Some(
                node.properties()
                    .output_ordering()
                    .unwrap()
                    .iter()
                    .map(|se| se.expr.to_string())
                    .collect::<Vec<_>>(),
            );
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let names = chunk_ord.expect("HaloChunkExec");
    assert!(
        names.len() == 3
            && names[0].starts_with("k@")
            && names[1].starts_with("__mr_halo_chunk_id@")
            && names[2].starts_with("ts@"),
        "unexpected ordering {names:?}"
    );
    transcript.push(format!(
        "duplicate PARTITION BY (ORDER BY ts) => {}",
        plan_route_summary(with_ord_plan.as_ref())
    ));
    assert_eq!(
        pretty_format_batches(
            &datafusion::physical_plan::collect(with_ord_plan, halo_ctx.task_ctx())
                .await?
        )?
        .to_string(),
        pretty_format_batches(&base_ctx.sql(sql_with_order).await?.collect().await?)?
            .to_string()
    );

    // 3. PREV(val) (BoundedWindowAggExec below HaloChunkExec) + ORDER BY k, mn stays fully
    // streaming with zero SortExec and zero HashGroupedOrderExec.
    let sql_prev = "SELECT k, mn, first_ts, last_val FROM t MATCH_RECOGNIZE (
                        PARTITION BY k ORDER BY ts
                        MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(val) AS last_val
                        ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW PATTERN (A B)
                        DEFINE A AS val < 20,
                               B AS CAST(val AS DOUBLE) > PREV(CAST(val AS DOUBLE), 1, 0.0) AND AVG(B.val) > 0
                    ) ORDER BY k, mn";
    let prev_plan = halo_ctx.sql(sql_prev).await?.create_physical_plan().await?;
    transcript.push(format!(
        "PREV window + ORDER BY k, mn => {}",
        plan_route_summary(prev_plan.as_ref())
    ));
    assert_eq!(
        transcript.join("\n"),
        "\
duplicate PARTITION BY (no ORDER BY) => Sort -> HaloFinalize(renumber=true, parallel_keyed) -> Repartition(Hash([k], 4), in=4, preserve_order) -> Matcher(PackedComparisons) -> Repartition(Hash([k, __mr_halo_chunk_id], 4), in=4, preserve_order) -> HaloChunk(core=8, parallel_keyed) -> Repartition(Hash([k], 4), in=4, preserve_order)
duplicate PARTITION BY (ORDER BY ts) => Sort -> Sort -> HaloFinalize(renumber=true, parallel_keyed) -> Repartition(Hash([k], 4), in=4, preserve_order) -> Matcher(PackedComparisons) -> Repartition(Hash([k, __mr_halo_chunk_id], 4), in=4, preserve_order) -> HaloChunk(core=8, parallel_keyed) -> Repartition(Hash([k], 4), in=4, preserve_order)
PREV window + ORDER BY k, mn => HaloFinalize(renumber=true, parallel_keyed) -> Repartition(Hash([k], 4), in=4, preserve_order) -> Matcher(PackedComparisons) -> Repartition(Hash([k, __mr_halo_chunk_id], 4), in=4, preserve_order) -> HaloChunk(core=8, parallel_keyed) -> BoundedWindow -> Repartition(Hash([k], 4), in=4, preserve_order)"
    );
    assert_eq!(
        pretty_format_batches(
            &datafusion::physical_plan::collect(prev_plan, halo_ctx.task_ctx()).await?
        )?
        .to_string(),
        pretty_format_batches(&base_ctx.sql(sql_prev).await?.collect().await?)?
            .to_string()
    );
    Ok(())
}
