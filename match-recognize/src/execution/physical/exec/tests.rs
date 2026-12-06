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

//! Shared physical operator tests, always using genuine static test_cases.

use super::{
    BoundMatchPlan, ChildrenPropertiesMode, MatchPlanDisplay, MatchPlanLayout,
    MatchRecognizePatternExec, PartitionRetention, PatternPreparationInput,
    PlannedRuntimePolicy, ReplaceChildrenOptions, prepare_pattern,
};
use crate::core::{
    EmptyMatchesMode, MatchMetadataColumn, MatchRecognizeOutputSpec, MatchSummaryField,
    NavigationOffsets, NormalizedPattern, Pattern, RepetitionQuantifier, RowsPerMatch,
    Symbol, SymbolId,
};
use crate::execution::matching::static_test_program;
use crate::execution::matching::{
    ExecutableDirectCountSummary, ExecutableMatchProgram, ExecutableOutputPlan,
    ResolvedAfterMatchSkip, ResolvedBoolColumn, SymbolColumn,
};
use crate::nfa::PatternCompileLimits;
use datafusion::arrow::{
    array::{BooleanArray, Int32Array},
    compute::SortOptions,
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use datafusion::common::stats::Precision::{Absent, Exact, Inexact};
use datafusion::common::{Result, tree_node::TreeNodeRecursion};
use datafusion::datasource::{memory::MemorySourceConfig, source::DataSourceExec};
use datafusion::physical_expr::{PhysicalExpr, expressions::Column};
use datafusion::physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::{
    ColumnStatistics, ExecutionPlan, empty::EmptyExec, execution_plan::Statistics,
    statistics::StatisticsArgs,
};
use datafusion::prelude::SessionConfig;
use datafusion::scalar::ScalarValue;
use futures::TryStreamExt;
use std::{collections::HashMap, num::NonZeroUsize, sync::Arc};

mod closed_partition_batching_tests;
mod empty_match_properties_tests;
mod static_input_tests;
mod synthetic_row_filter_tests;

pub(super) fn test_input_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int32, true),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
    ]))
}

pub(super) struct TestPlanSpec {
    pub(super) input: Arc<dyn ExecutionPlan>,
    pub(super) pattern: Pattern,
    pub(super) output_spec: MatchRecognizeOutputSpec,
    pub(super) partition_by: Vec<Arc<dyn PhysicalExpr>>,
    pub(super) order_by: Option<LexOrdering>,
    pub(super) pattern_compile_limits: PatternCompileLimits,
    pub(super) rows_per_match: RowsPerMatch,
    pub(super) after_match_skip: ResolvedAfterMatchSkip,
    pub(super) selected_match_summary: Option<Vec<ExecutableDirectCountSummary>>,
}

impl TestPlanSpec {
    pub(super) fn new(input: Arc<dyn ExecutionPlan>) -> Self {
        Self {
            input,
            pattern: Pattern::Symbol(Symbol::Named("A".to_string())),
            output_spec: MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
            partition_by: vec![],
            order_by: None,
            pattern_compile_limits: PatternCompileLimits::default(),
            rows_per_match: RowsPerMatch::OneRow,
            after_match_skip: ResolvedAfterMatchSkip::PastLastRow,
            selected_match_summary: None,
        }
    }
}

pub(super) struct PreparedTestPlan {
    pub(super) spec: TestPlanSpec,
    pub(super) pattern: super::construction::PreparedPattern,
    pub(super) symbols: Vec<String>,
    pub(super) output: Arc<ExecutableOutputPlan>,
}
pub(super) fn prepare_test_plan(mut spec: TestPlanSpec) -> Result<PreparedTestPlan> {
    let input_schema = spec.input.schema();
    let mut symbols = vec!["A".to_string()];
    if input_schema.index_of("__mr_symbol_b").is_ok() {
        symbols.push("B".to_string());
    }
    let symbol_status = HashMap::new();
    let pattern = prepare_pattern(PatternPreparationInput {
        pattern: &spec.pattern,
        symbols: &symbols,
        disjoint_symbols: &[],
        implies_symbols: &[],
        symbol_status: &symbol_status,
        pattern_compile_limits: spec.pattern_compile_limits,
    })?;
    let output = match spec.selected_match_summary.take() {
        None => ExecutableOutputPlan::try_rows(
            input_schema.as_ref(),
            spec.output_spec.clone(),
            Arc::from([]),
            spec.rows_per_match.clone(),
            pattern.compiled_automaton.as_ref(),
        )?,
        Some(summaries) => ExecutableOutputPlan::try_direct_counts(
            input_schema.as_ref(),
            spec.output_spec.clone(),
            Arc::from([]),
            summaries,
            pattern.compiled_automaton.as_ref(),
        )?,
    };
    Ok(PreparedTestPlan {
        spec,
        pattern,
        symbols,
        output,
    })
}
pub(super) fn assemble_test_exec(
    prepared: PreparedTestPlan,
    program: ExecutableMatchProgram,
    display: MatchPlanDisplay,
) -> Result<MatchRecognizePatternExec> {
    let program = Arc::new(program);
    let layout = MatchPlanLayout::try_new(
        prepared.spec.input,
        prepared.spec.partition_by,
        prepared.spec.order_by,
        program.as_ref(),
    )?;
    let bound = BoundMatchPlan::from_checked_parts(layout, program, display);
    let policy = PlannedRuntimePolicy::new(
        &bound,
        prepared.spec.pattern_compile_limits,
        false,
        false,
        false,
    );
    Ok(MatchRecognizePatternExec::new(bound, policy))
}
fn build_test_exec(spec: TestPlanSpec) -> Result<MatchRecognizePatternExec> {
    let prepared = prepare_test_plan(spec)?;
    let schema = prepared.spec.input.schema();
    let total = prepared.symbols.len() + 1;
    let mut columns = Vec::with_capacity(prepared.symbols.len());
    for (i, s) in prepared.symbols.iter().enumerate() {
        let idx = schema.index_of(&format!("__mr_symbol_{}", s.to_ascii_lowercase()))?;
        let column = ResolvedBoolColumn::new_validated(idx);
        columns.push(SymbolColumn {
            id: SymbolId::try_new(i + 1, total).unwrap(),
            column,
        });
    }
    let program = static_test_program(
        schema,
        prepared.pattern.normalized_pattern.clone(),
        Arc::clone(&prepared.pattern.compiled_automaton),
        columns,
        prepared.spec.after_match_skip.clone(),
        Arc::clone(&prepared.output),
        Default::default(),
    )?;
    let display = MatchPlanDisplay::static_(
        prepared.pattern.display_pattern.clone(),
        prepared.symbols.clone(),
    );
    assemble_test_exec(prepared, program, display)
}

#[test]
fn statistics_withhold_input_sizes_when_matches_can_repeat_rows() -> Result<()> {
    let input = Arc::new(Statistics {
        num_rows: Exact(10),
        total_byte_size: Exact(128),
        column_statistics: vec![
            ColumnStatistics::new_unknown()
                .with_null_count(Exact(2))
                .with_max_value(Exact(ScalarValue::Int32(Some(3))))
                .with_byte_size(Exact(64))
                .with_sum_value(Exact(ScalarValue::Int64(Some(12)))),
            ColumnStatistics::new_unknown(),
        ],
    });
    let all = RowsPerMatch::AllRows(EmptyMatchesMode::Omit);
    for (mode, skip, repeated, direct_counts, can_repeat_rows) in [
        (
            all.clone(),
            ResolvedAfterMatchSkip::ToNextRow,
            true,
            false,
            true,
        ),
        (
            all.clone(),
            ResolvedAfterMatchSkip::PastLastRow,
            true,
            false,
            false,
        ),
        (all, ResolvedAfterMatchSkip::ToNextRow, false, false, false),
        (
            RowsPerMatch::OneRow,
            ResolvedAfterMatchSkip::ToNextRow,
            true,
            false,
            true,
        ),
        (
            RowsPerMatch::OneRow,
            ResolvedAfterMatchSkip::ToNextRow,
            true,
            true,
            false,
        ),
    ] {
        let mut spec = TestPlanSpec::new(Arc::new(EmptyExec::new(test_input_schema())));
        spec.output_spec = MatchRecognizeOutputSpec::new(
            vec![0],
            vec![MatchMetadataColumn::MatchNumber],
            vec![],
        );
        spec.rows_per_match = mode;
        spec.after_match_skip = skip;
        if repeated {
            spec.pattern = Pattern::Repetition(
                Box::new(spec.pattern),
                RepetitionQuantifier::OneOrMore,
            );
        }
        if direct_counts {
            spec.selected_match_summary = Some(vec![ExecutableDirectCountSummary::new(
                MatchSummaryField::new(
                    0,
                    Arc::new(Field::new("count", DataType::Int64, false)),
                ),
                None,
            )]);
        }
        let plan = build_test_exec(spec)?;
        let actual = plan.statistics_from_inputs(
            std::slice::from_ref(&input),
            &StatisticsArgs::new(),
        )?;
        let column = &actual.column_statistics[0];
        assert_eq!(column.max_value, Inexact(ScalarValue::Int32(Some(3))));
        if can_repeat_rows {
            assert_eq!((actual.num_rows, actual.total_byte_size), (Absent, Absent));
            assert_eq!((column.null_count, column.byte_size), (Absent, Absent));
            assert_eq!(column.sum_value, Absent);
        } else {
            assert_eq!(
                (actual.num_rows, actual.total_byte_size),
                (Inexact(10), Inexact(128))
            );
            assert_eq!(
                (column.null_count, column.byte_size),
                (Inexact(2), Inexact(64))
            );
            assert_eq!(column.sum_value, Inexact(ScalarValue::Int64(Some(12))));
        }
        assert_eq!(actual.column_statistics[1], ColumnStatistics::new_unknown());
    }
    Ok(())
}

#[test]
fn base_stream_policy_is_derived_from_layout_and_program() -> Result<()> {
    struct Case {
        name: &'static str,
        pattern: Pattern,
        partitioned: bool,
        skip: ResolvedAfterMatchSkip,
        rows_per_match: RowsPerMatch,
        max_prev_offset: usize,
        max_next_offset: usize,
        expected_retention: PartitionRetention,
        expected_parallel_max: Option<usize>,
    }

    let a = || Pattern::Symbol(Symbol::Named("A".to_owned()));
    let baseline = || Case {
        name: "ordinary no-partition plan",
        pattern: a(),
        partitioned: false,
        skip: ResolvedAfterMatchSkip::PastLastRow,
        rows_per_match: RowsPerMatch::OneRow,
        max_prev_offset: 0,
        max_next_offset: 0,
        expected_retention: PartitionRetention::ThresholdSafe,
        expected_parallel_max: Some(1),
    };
    let cases = [
        baseline(),
        Case {
            name: "partitioned plan",
            partitioned: true,
            ..baseline()
        },
        Case {
            name: "end anchor",
            pattern: Pattern::Concat(vec![a(), Pattern::Symbol(Symbol::End)]),
            expected_retention: PartitionRetention::LogicalPartitionBoundaryOnly,
            expected_parallel_max: None,
            ..baseline()
        },
        Case {
            name: "bounded alternation",
            pattern: Pattern::Alternation(vec![a(), Pattern::Concat(vec![a(), a()])]),
            skip: ResolvedAfterMatchSkip::ToNextRow,
            expected_parallel_max: Some(2),
            ..baseline()
        },
        Case {
            name: "unbounded quantifier",
            pattern: Pattern::Repetition(Box::new(a()), RepetitionQuantifier::OneOrMore),
            expected_parallel_max: None,
            ..baseline()
        },
        Case {
            name: "empty-capable pattern",
            pattern: Pattern::Repetition(Box::new(a()), RepetitionQuantifier::AtMostOne),
            expected_parallel_max: None,
            ..baseline()
        },
        Case {
            name: "PREV navigation output",
            max_prev_offset: 1,
            expected_parallel_max: None,
            ..baseline()
        },
        Case {
            name: "NEXT navigation output",
            max_next_offset: 1,
            expected_parallel_max: None,
            ..baseline()
        },
        Case {
            name: "multi-row past-last skip",
            pattern: Pattern::Concat(vec![a(), a()]),
            expected_parallel_max: None,
            ..baseline()
        },
        Case {
            name: "targeted skip",
            skip: ResolvedAfterMatchSkip::ToFirst {
                symbol_id: SymbolId::try_new(1, 2).unwrap(),
                name: "A".to_owned(),
            },
            expected_parallel_max: None,
            ..baseline()
        },
        Case {
            name: "all rows show output",
            pattern: Pattern::Repetition(
                Box::new(a()),
                RepetitionQuantifier::Range(2, 3),
            ),
            skip: ResolvedAfterMatchSkip::ToNextRow,
            rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Show),
            expected_parallel_max: Some(3),
            ..baseline()
        },
        Case {
            name: "unmatched output",
            rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched),
            expected_parallel_max: None,
            ..baseline()
        },
    ];

    for case in cases {
        let schema = test_input_schema();
        let input = Arc::new(EmptyExec::new(schema)) as Arc<dyn ExecutionPlan>;
        let mut spec = TestPlanSpec::new(input);
        spec.pattern = case.pattern;
        spec.partition_by = case
            .partitioned
            .then(|| Arc::new(Column::new("x", 0)) as Arc<dyn PhysicalExpr>)
            .into_iter()
            .collect();
        spec.after_match_skip = case.skip;
        spec.rows_per_match = case.rows_per_match;
        spec.output_spec = MatchRecognizeOutputSpec::with_validated_navigation_offsets(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            NavigationOffsets::try_from_raw(case.max_prev_offset, case.max_next_offset)
                .unwrap(),
        );

        let exec = build_test_exec(spec)?;
        let policy = exec.policy();
        assert_eq!(
            policy.retention(),
            case.expected_retention,
            "{} retention",
            case.name
        );
        let qualification = policy.parallel_qualification();
        assert_eq!(
            qualification.map(|qualified| qualified.max_match_len()),
            case.expected_parallel_max,
            "{} halo qualification",
            case.name
        );
    }

    Ok(())
}

#[test]
fn halo_qualification_rejects_static_program_with_on_demand_predicates() -> Result<()> {
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::expressions::{BinaryExpr, Literal};

    let schema = test_input_schema();
    let input = Arc::new(EmptyExec::new(Arc::clone(&schema))) as Arc<dyn ExecutionPlan>;
    let prepared = prepare_test_plan(TestPlanSpec::new(input))?;
    let symbol = SymbolId::try_new(1, 2).unwrap();
    let columns = vec![SymbolColumn {
        id: symbol,
        column: ResolvedBoolColumn::new_validated(schema.index_of("__mr_symbol_a")?),
    }];
    let mut program = static_test_program(
        Arc::clone(&schema),
        prepared.pattern.normalized_pattern.clone(),
        Arc::clone(&prepared.pattern.compiled_automaton),
        columns,
        prepared.spec.after_match_skip.clone(),
        Arc::clone(&prepared.output),
        Default::default(),
    )?;
    assert!(program.classification.is_none());
    assert!(super::HaloQualification::for_program(&program).is_some());

    let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("x", 0)),
        Operator::Eq,
        Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
    ));
    let mut demanded = crate::execution::matching::test_executable_input(
        Arc::clone(&schema),
        prepared.pattern.normalized_pattern.clone(),
        Arc::clone(&prepared.pattern.compiled_automaton),
        vec![],
        prepared.spec.after_match_skip.clone(),
    );
    demanded.output = Arc::clone(&prepared.output);
    demanded.symbols.symbol_programs =
        crate::execution::matching::test_symbol_programs_for_automaton(
            &prepared.pattern.compiled_automaton,
            &[(symbol, predicate)],
            0,
        );
    program = ExecutableMatchProgram::try_new(demanded)?;
    assert!(!program.can_skip_candidate_evaluation);

    let display = MatchPlanDisplay::static_(
        prepared.pattern.display_pattern.clone(),
        prepared.symbols.clone(),
    );
    let exec = assemble_test_exec(prepared, program, display)?;
    assert!(exec.policy().parallel_qualification().is_none());
    Ok(())
}

#[test]
fn apply_expressions_reports_runtime_roots_but_not_ordering_properties() -> Result<()> {
    let schema = test_input_schema();
    let input = Arc::new(EmptyExec::new(Arc::clone(&schema))) as Arc<dyn ExecutionPlan>;
    let partition: Arc<dyn PhysicalExpr> = Arc::new(Column::new("x", 0));
    let layout_ordering: Arc<dyn PhysicalExpr> =
        Arc::new(Column::new("__mr_symbol_a", 1));
    let mut spec = TestPlanSpec::new(input);
    spec.partition_by = vec![Arc::clone(&partition)];
    spec.order_by = LexOrdering::new([PhysicalSortExpr {
        expr: Arc::clone(&layout_ordering),
        options: SortOptions::default(),
    }]);
    spec.output_spec = MatchRecognizeOutputSpec::new(vec![], vec![], vec![]);
    let exec = build_test_exec(spec)?;

    let mut roots = Vec::new();
    let recursion = exec.apply_expressions(&mut |expr| {
        roots.push(Arc::clone(expr));
        Ok(TreeNodeRecursion::Continue)
    })?;

    assert_eq!(recursion, TreeNodeRecursion::Continue);
    assert_eq!(roots.len(), 1);
    assert!(Arc::ptr_eq(&roots[0], &partition));
    assert!(
        roots
            .iter()
            .all(|root| !Arc::ptr_eq(root, &layout_ordering))
    );
    Ok(())
}

#[test]
fn direct_count_admission_has_valid_control_and_isolated_field_or_symbol_failures() {
    let input: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(test_input_schema()));
    for (kind, nullable, symbol, expected_error) in [
        (DataType::Int64, false, None, None),
        (DataType::Int64, true, None, Some("non-null Int64")),
        (DataType::Utf8, false, None, Some("non-null Int64")),
        (
            DataType::Int64,
            false,
            Some(SymbolId::try_new(2, 3).unwrap()),
            Some("invalid symbol ID"),
        ),
    ] {
        let mut spec = TestPlanSpec::new(Arc::clone(&input));
        let field =
            MatchSummaryField::new(0, Arc::new(Field::new("count", kind, nullable)));
        spec.selected_match_summary =
            Some(vec![ExecutableDirectCountSummary::new(field, symbol)]);
        let result = build_test_exec(spec);
        match expected_error {
            None => {
                result.expect("valid direct count");
            }
            Some(expected) => {
                let error = result.expect_err(expected);
                assert!(error.to_string().contains(expected), "{error}");
            }
        }
    }
}

#[tokio::test]
async fn physical_construction_prunes_impossible_patterns_and_emits_no_matches()
-> Result<()> {
    let schema = test_input_schema();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![42])),
            Arc::new(BooleanArray::from(vec![true])),
        ],
    )?;
    let source = MemorySourceConfig::try_new(&[vec![batch]], schema, None)?;
    let mut spec = TestPlanSpec::new(DataSourceExec::from_data_source(source));
    // prepare_test_plan supplies no DEFINE-status facts: optional status-based
    // pruning has nothing to do, but structural impossibility must still vanish.
    spec.pattern = Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Named("A".into())),
        Pattern::Symbol(Symbol::Start),
    ]);
    let exec = build_test_exec(spec)?;
    assert_eq!(
        exec.program().normalized_pattern(),
        &NormalizedPattern::Never
    );
    let output: Vec<RecordBatch> = exec
        .execute(0, Arc::new(datafusion::execution::TaskContext::default()))?
        .try_collect()
        .await?;
    assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
    Ok(())
}

#[test]
fn replacing_children_preserves_program_and_recomputes_or_keeps_actual_properties()
-> Result<()> {
    use datafusion::physical_plan::sorts::sort::SortExec;
    let schema = test_input_schema();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![3, 1, 2])),
            Arc::new(BooleanArray::from(vec![true; 3])),
        ],
    )?;
    let source = MemorySourceConfig::try_new(&[vec![batch]], schema, None)?;
    let input: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(source);
    let mut spec = TestPlanSpec::new(Arc::clone(&input));
    spec.partition_by = vec![
        Arc::new(Column::new("x", 0)),
        Arc::new(Column::new("__mr_symbol_a", 1)),
    ];
    spec.output_spec = MatchRecognizeOutputSpec::new(vec![1, 0, 0], vec![], vec![]);
    spec.pattern_compile_limits = PatternCompileLimits {
        max_nfa_states: 123,
        ..Default::default()
    };
    let exec = Arc::new(build_test_exec(spec)?);
    let output_x = PhysicalSortExpr::new_default(Arc::new(Column::new("x", 1)));
    assert!(
        !exec
            .properties()
            .equivalence_properties()
            .ordering_satisfy([output_x.clone()])?
    );
    let sorted: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(
        LexOrdering::new([PhysicalSortExpr::new_default(Arc::new(Column::new("x", 0)))])
            .unwrap(),
        input,
    ));
    for (mode, ordered, expected_ordered_indices) in [
        (ChildrenPropertiesMode::Keep, false, vec![]),
        (ChildrenPropertiesMode::Recompute, true, vec![0]),
    ] {
        let replacement = exec.clone().replace_children(
            vec![Arc::clone(&sorted)],
            ReplaceChildrenOptions::new(mode),
        )?;
        let rebuilt = replacement
            .downcast_ref::<MatchRecognizePatternExec>()
            .unwrap();
        assert!(Arc::ptr_eq(exec.program(), rebuilt.program()));
        assert!(Arc::ptr_eq(rebuilt.children()[0], &sorted));
        assert_eq!(rebuilt.policy().pattern_compile_limits.max_nfa_states, 123);
        assert_eq!(
            rebuilt
                .properties()
                .equivalence_properties()
                .ordering_satisfy([output_x.clone()])?,
            ordered
        );
        assert_eq!(
            rebuilt.bound.layout.ordered_partition_by_indices,
            expected_ordered_indices
        );
        if matches!(mode, ChildrenPropertiesMode::Keep) {
            assert!(Arc::ptr_eq(exec.properties(), rebuilt.properties()));
        }
    }
    let error = exec
        .replace_children(
            vec![],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
        .unwrap_err();
    assert!(
        error.to_string().contains("expected 1 child, got 0"),
        "{error}"
    );
    Ok(())
}

#[test]
fn replace_children_rejects_changed_prepared_boolean_bindings() -> Result<()> {
    let input = Arc::new(EmptyExec::new(test_input_schema())) as Arc<dyn ExecutionPlan>;
    let exec = Arc::new(build_test_exec(TestPlanSpec::new(input))?);
    let invalid_schemas = [
        (
            "missing Boolean slot",
            Schema::new(vec![Field::new("x", DataType::Int32, true)]),
        ),
        (
            "wrong Boolean slot type",
            Schema::new(vec![
                Field::new("x", DataType::Int32, true),
                Field::new("__mr_symbol_a", DataType::Int32, false),
            ]),
        ),
        (
            "moved Boolean slot",
            Schema::new(vec![
                Field::new("__mr_symbol_a", DataType::Boolean, false),
                Field::new("x", DataType::Int32, true),
            ]),
        ),
    ];
    for (case, schema) in invalid_schemas {
        let modes = if case == "missing Boolean slot" {
            vec![
                ChildrenPropertiesMode::Keep,
                ChildrenPropertiesMode::Recompute,
            ]
        } else {
            vec![ChildrenPropertiesMode::Recompute]
        };
        for mode in modes {
            let replacement = Arc::new(EmptyExec::new(Arc::new(schema.clone())))
                as Arc<dyn ExecutionPlan>;
            let result = Arc::clone(&exec)
                .replace_children(vec![replacement], ReplaceChildrenOptions::new(mode));
            let error = result.expect_err(case);
            assert!(
                error.to_string().contains(
                    "replacement child schema must equal the prepared input schema"
                ),
                "{case}, {mode:?}: {error}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn static_runtime_registers_only_shared_metric_catalogue() -> Result<()> {
    let schema = test_input_schema();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(BooleanArray::from(vec![true, true])),
        ],
    )?;
    let source = MemorySourceConfig::try_new(&[vec![batch]], schema, None)?;
    let exec =
        build_test_exec(TestPlanSpec::new(DataSourceExec::from_data_source(source)))?;
    let batches: Vec<RecordBatch> = exec
        .execute(0, Arc::new(datafusion::execution::TaskContext::default()))?
        .try_collect()
        .await?;
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);

    let expected = datafusion::physical_plan::metrics::ExecutionPlanMetricsSet::new();
    let _shared = crate::execution::metrics::PatternMetrics::new(&expected, 0);
    let names = |metrics: datafusion::physical_plan::metrics::MetricsSet| {
        let mut names = metrics
            .iter()
            .map(|metric| metric.value().name().to_owned())
            .collect::<Vec<_>>();
        names.sort();
        names
    };
    let observed = exec.metrics().unwrap();
    // Aggregating an untouched DataFusion Time can add a nanosecond.
    assert!(
        observed.iter().any(|metric| {
            metric.value().name() == "elapsed_compute" && metric.value().as_usize() > 0
        }),
        "static execution did not record elapsed_compute"
    );
    assert!(observed.iter().any(|metric| {
        metric.value().name() == "route.evaluator.static" && metric.value().as_usize() > 0
    }));
    let observed_names = names(observed);
    // This independent interface assertion guards against static execution
    // accidentally registering stateful row-loop metrics in the shared catalogue.
    for prefix in [
        "typed_",
        "transition_state_",
        "vm_register_",
        "route.tier.",
        "deferred_",
        "history.",
        "scalar_arena.",
        "route.scan.direct_linear",
        "route.scan.bound_input",
        "route.scan.continuous",
        "output.winning_register_values",
        "route.evaluator.accumulator",
        "route.evaluator.deferred",
        "route.evaluator.direct_expr",
        "route.evaluator.fallback",
    ] {
        assert!(
            !observed_names.iter().any(|name| name.starts_with(prefix)),
            "static execution registered {prefix}: {observed_names:?}"
        );
    }
    assert_eq!(
        observed_names,
        names(expected.clone_inner().with_output_rows_skew())
    );
    Ok(())
}

#[tokio::test]
async fn static_compute_timing_excludes_upstream_polls_and_suspension() -> Result<()> {
    use crate::execution::common::scheduling::SliceControl;
    use crate::execution::stream::stateful_stream::match_aware_stream;
    use crate::nfa_executor::ExecutePatternInput;
    use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use futures::{FutureExt, StreamExt};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    let schema = test_input_schema();
    let exec = build_test_exec(TestPlanSpec::new(Arc::new(EmptyExec::new(Arc::clone(
        &schema,
    )))))?;
    let mut batch = Some(RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(BooleanArray::from(vec![true])),
        ],
    )?);
    let released = Arc::new(AtomicBool::new(false));
    let input_released = Arc::clone(&released);
    let input_polled = Arc::new(AtomicBool::new(false));
    let observed_input_poll = Arc::clone(&input_polled);
    let upstream_nanos = Arc::new(AtomicUsize::new(0));
    let observed_upstream_nanos = Arc::clone(&upstream_nanos);
    let mut first_poll = true;
    let input = futures::stream::poll_fn(move |_cx| {
        let started = Instant::now();
        if first_poll {
            first_poll = false;
            // Deliberately expensive upstream polling is not matcher compute.
            std::thread::sleep(Duration::from_millis(25));
            observed_input_poll.store(true, Ordering::Relaxed);
        }
        let result = if input_released.load(Ordering::Relaxed) {
            std::task::Poll::Ready(batch.take().map(Ok))
        } else {
            std::task::Poll::Pending
        };
        observed_upstream_nanos
            .fetch_add(started.elapsed().as_nanos() as usize, Ordering::Relaxed);
        result
    });
    let metrics = ExecutionPlanMetricsSet::new();
    let mut stream = match_aware_stream(
        ExecutePatternInput {
            input: crate::execution::stream::MatchInput::Ordered(Box::pin(
                RecordBatchStreamAdapter::new(schema, input),
            )),
            program: Arc::clone(exec.program()),
            partition_by_sort_keys: vec![],
            retention: PartitionRetention::ThresholdSafe,
            replay_free_pruning: false,
            candidate_start_core_rows: None,
            output_batch_size: None,
            flush_threshold: 1024,
            fetch: None,
            config: Default::default(),
            metrics_set: metrics.clone(),
            task_context: Arc::new(datafusion::execution::TaskContext::default()),
            partition: 0,
        },
        SliceControl::default(),
    )?;
    let raw_compute = || {
        metrics
            .clone_inner()
            .iter()
            .find_map(|metric| {
                (metric.value().name() == "elapsed_compute")
                    .then(|| metric.value().as_usize())
            })
            .unwrap()
    };
    let mut observed_stream = futures::stream::poll_fn(|cx| {
        let compute_before = raw_compute();
        let upstream_before = upstream_nanos.load(Ordering::Relaxed);
        let started = Instant::now();
        let result = stream.poll_next_unpin(cx);
        let elapsed = started.elapsed().as_nanos() as usize;
        let upstream = upstream_nanos.load(Ordering::Relaxed) - upstream_before;
        // Compare nested intervals, so descheduling during active work is valid.
        // Native Time records at least one nanosecond, even after subtraction.
        assert!(
            raw_compute() - compute_before <= elapsed.saturating_sub(upstream).max(1),
            "poll compute includes upstream or suspended time"
        );
        result
    });
    for _ in 0..16 {
        assert!(observed_stream.next().now_or_never().is_none());
        if input_polled.load(Ordering::Relaxed) {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(
        input_polled.load(Ordering::Relaxed),
        "upstream poll was not reached"
    );
    let active = raw_compute();
    assert!(active > 0);
    tokio::time::sleep(Duration::from_millis(25)).await;
    assert_eq!(
        raw_compute(),
        active,
        "suspended time was recorded as compute"
    );
    // No executor is waiting on the input: explicitly poll again after release.
    released.store(true, Ordering::Relaxed);
    let batches: Vec<RecordBatch> = observed_stream.try_collect().await?;
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let completed = raw_compute();
    assert!(completed >= active);
    Ok(())
}

#[tokio::test]
async fn halo_without_match_numbers_keeps_parallel_output_and_zero_column_rows()
-> Result<()> {
    use datafusion::arrow::array::{Int64Array, StringArray};
    use datafusion::physical_plan::{ExecutionPlanProperties, collect};

    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("x", DataType::Int32, true)
                .with_metadata(HashMap::from([("units".into(), "events".into())])),
            Field::new("__mr_symbol_a", DataType::Boolean, false),
        ],
        HashMap::from([("source".into(), "halo projection".into())]),
    ));
    for (include_fields, native_one_row) in [(false, false), (true, false), (false, true)]
    {
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from_iter_values(0..11)),
                Arc::new(BooleanArray::from(vec![true; 11])),
            ],
        )?;
        let source =
            MemorySourceConfig::try_new(&[vec![batch]], Arc::clone(&schema), None)?;
        let mut spec = TestPlanSpec::new(DataSourceExec::from_data_source(source));
        spec.rows_per_match = if native_one_row {
            spec.selected_match_summary = Some(vec![]);
            RowsPerMatch::OneRow
        } else {
            RowsPerMatch::AllRows(EmptyMatchesMode::Show)
        };
        if include_fields {
            spec.output_spec = MatchRecognizeOutputSpec::new(
                vec![0],
                vec![
                    MatchMetadataColumn::Classifier,
                    MatchMetadataColumn::MatchSequenceNumber,
                ],
                vec![],
            );
        }
        let exec = build_test_exec(spec)?;
        let expected_schema = Arc::clone(exec.program().output_schema());
        let qualification = exec.policy.parallel_qualification().unwrap();
        let plan = exec.into_halo_pipeline(
            NonZeroUsize::new(4).unwrap(),
            2,
            qualification,
            false,
        )?;
        let matcher = plan.downcast_ref::<MatchRecognizePatternExec>().unwrap();
        assert_eq!(
            matcher.program().input_schema,
            matcher.bound.layout.input.schema()
        );
        assert_eq!(plan.output_partitioning().partition_count(), 2);
        assert_eq!(plan.schema(), expected_schema);
        let output = collect(
            plan,
            Arc::new(datafusion::execution::TaskContext::default()),
        )
        .await?;
        assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), 11);
        let mut values = Vec::new();
        for batch in output {
            assert_eq!(batch.schema(), expected_schema);
            if include_fields {
                values.extend(
                    batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .unwrap()
                        .iter(),
                );
                let classifiers = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                let sequences = batch
                    .column(2)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                assert!(classifiers.iter().all(|value| value == Some("A")));
                assert!(sequences.iter().all(|value| value == Some(1)));
            } else {
                assert_eq!(batch.num_columns(), 0);
            }
        }
        if include_fields {
            values.sort_unstable();
            assert_eq!(values, (0..11).map(Some).collect::<Vec<_>>());
        }
    }
    Ok(())
}

#[tokio::test]
async fn halo_output_batches_keep_core_target_and_flush_input_tails() -> Result<()> {
    let schema = test_input_schema();
    let values = vec![1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3];
    let batches = vec![RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(values.clone())),
            Arc::new(BooleanArray::from(vec![true; values.len()])),
        ],
    )?];
    let key = Arc::new(Column::new("x", 0)) as Arc<dyn PhysicalExpr>;
    let source = MemorySourceConfig::try_new(&[batches], schema, None)?
        .try_with_sort_information(vec![
            LexOrdering::new([PhysicalSortExpr::new_default(Arc::clone(&key))]).unwrap(),
        ])?;
    let mut spec = TestPlanSpec::new(DataSourceExec::from_data_source(source));
    spec.partition_by = vec![key];
    spec.output_spec = MatchRecognizeOutputSpec::new(vec![0], vec![], vec![]);
    let mut exec = build_test_exec(spec)?
        .with_candidate_start_core_rows(NonZeroUsize::new(4).unwrap());
    exec.policy = exec.policy.for_halo();
    let expected_values = values.into_iter().map(Some).collect::<Vec<_>>();

    // The source splits at the session batch size; producer coalescing
    // still targets max(core rows, session batch size).
    for (batch_size, expected_sizes) in
        [(2, vec![4, 4, 3]), (7, vec![4, 4, 3]), (16, vec![8, 3])]
    {
        let context = datafusion::execution::TaskContext::default()
            .with_session_config(SessionConfig::new().with_batch_size(batch_size));
        let output: Vec<RecordBatch> =
            exec.execute(0, Arc::new(context))?.try_collect().await?;
        assert_eq!(
            output.iter().map(RecordBatch::num_rows).collect::<Vec<_>>(),
            expected_sizes
        );
        let actual = output
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .iter()
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, expected_values);
    }
    Ok(())
}

#[tokio::test]
async fn infallible_never_relaxes_ordering_drains_errors_and_preserves_unmatched()
-> Result<()> {
    use datafusion::common::DataFusionError;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::expressions::{BinaryExpr, Literal};
    use datafusion::physical_plan::Distribution;
    use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use futures::stream;

    let schema = test_input_schema();
    let batch1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![3, 1])),
            Arc::new(BooleanArray::from(vec![true, true])),
        ],
    )?;
    let batch2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![2, 4])),
            Arc::new(BooleanArray::from(vec![true, true])),
        ],
    )?;
    let source = MemorySourceConfig::try_new(
        &[vec![batch1.clone(), batch2.clone()]],
        Arc::clone(&schema),
        None,
    )?;
    let input: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(source);
    let impossible = Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Named("A".into())),
        Pattern::Symbol(Symbol::Start),
    ]);

    // 1. Infallible Never without WithUnmatched relaxes ordering/distribution
    //    and drains all input batches while emitting zero rows.
    let mut spec = TestPlanSpec::new(Arc::clone(&input));
    spec.pattern = impossible.clone();
    spec.order_by = Some(
        LexOrdering::new([PhysicalSortExpr::new_default(Arc::new(Column::new("x", 0)))])
            .unwrap(),
    );
    spec.output_spec = MatchRecognizeOutputSpec::new(vec![0], vec![], vec![]);
    let exec = build_test_exec(spec)?;
    assert_eq!(
        exec.program().normalized_pattern(),
        &NormalizedPattern::Never
    );
    assert_eq!(exec.required_input_ordering(), vec![None]);
    assert!(matches!(
        exec.input_distribution_requirements()
            .into_per_child()
            .as_slice(),
        [Distribution::UnspecifiedDistribution]
    ));
    assert_eq!(exec.maintains_input_order(), vec![false]);
    assert_eq!(exec.benefits_from_input_partitioning(), vec![false]);
    assert!(exec.properties().output_ordering().is_none());
    let out: Vec<RecordBatch> = exec
        .execute(0, Arc::new(datafusion::execution::TaskContext::default()))?
        .try_collect()
        .await?;
    assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
    let metrics = exec.metrics().unwrap();
    assert_eq!(metrics.sum_by_name("input_batches").unwrap().as_usize(), 2);
    assert_eq!(metrics.sum_by_name("input_rows").unwrap().as_usize(), 4);

    // 1b. Invalid cancellation configuration still fails on infallible Never.
    let mut bad_cfg = SessionConfig::new();
    let mut mr_cfg = crate::config::MatchRecognizeConfig::default();
    mr_cfg.limits.cancellation_poll_interval = 0;
    bad_cfg.options_mut().extensions.insert(mr_cfg);
    let bad_ctx = Arc::new(
        datafusion::execution::TaskContext::default().with_session_config(bad_cfg),
    );
    let cfg_err = match exec.execute(0, bad_ctx) {
        Ok(_) => panic!("cancellation_poll_interval=0 must fail"),
        Err(err) => err,
    };
    assert!(
        matches!(cfg_err, DataFusionError::Configuration(_)),
        "{cfg_err}"
    );

    // 2. Non-column ORDER BY expression keeps ordering requirement conservatively.
    let mut expr_spec = TestPlanSpec::new(Arc::clone(&input));
    expr_spec.pattern = impossible.clone();
    let computed_order = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("x", 0)),
        Operator::Plus,
        Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
    )) as Arc<dyn PhysicalExpr>;
    expr_spec.order_by =
        Some(LexOrdering::new([PhysicalSortExpr::new_default(computed_order)]).unwrap());
    let expr_exec = build_test_exec(expr_spec)?;
    assert!(expr_exec.required_input_ordering()[0].is_some());

    // 3. WithUnmatched keeps ordering and streams every input row as unmatched.
    let mut unmatched_spec = TestPlanSpec::new(Arc::clone(&input));
    unmatched_spec.pattern = impossible.clone();
    unmatched_spec.rows_per_match =
        RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched);
    unmatched_spec.order_by = Some(
        LexOrdering::new([PhysicalSortExpr::new_default(Arc::new(Column::new("x", 0)))])
            .unwrap(),
    );
    unmatched_spec.output_spec = MatchRecognizeOutputSpec::new(vec![0], vec![], vec![]);
    let unmatched_exec = build_test_exec(unmatched_spec)?;
    assert!(unmatched_exec.required_input_ordering()[0].is_some());
    let ctx = Arc::new(
        datafusion::execution::TaskContext::default()
            .with_session_config(SessionConfig::new().with_batch_size(2)),
    );
    let unmatched_out: Vec<RecordBatch> =
        unmatched_exec.execute(0, ctx)?.try_collect().await?;
    let actual_rows: Vec<i32> = unmatched_out
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(actual_rows, vec![3, 1, 2, 4]);

    // 4. Upstream error propagation and 0-row input_batches metrics are preserved by drain_empty_stream.
    let empty_batch = RecordBatch::new_empty(Arc::clone(&schema));
    let drain_metrics_set = ExecutionPlanMetricsSet::new();
    let failing = Box::pin(RecordBatchStreamAdapter::new(
        Arc::clone(&schema),
        stream::iter(vec![
            Ok(empty_batch),
            Ok(batch1),
            Err(DataFusionError::Execution("synthetic upstream boom".into())),
        ]),
    ));
    let drain = crate::execution::stream::drain_empty_stream(
        crate::execution::stream::MatchInput::Ordered(failing),
        Arc::clone(&schema),
        Arc::clone(exec.program().output_schema()),
        crate::execution::metrics::PatternMetrics::new(&drain_metrics_set, 0),
        crate::execution::common::scheduling::SliceControl::default(),
        crate::execution::common::work::WorkGovernor::default(),
    )
    .scheduled(None);
    let err = drain.try_collect::<Vec<_>>().await.unwrap_err();
    assert!(err.to_string().contains("synthetic upstream boom"), "{err}");
    let drained_metrics = drain_metrics_set.clone_inner();
    assert_eq!(
        drained_metrics
            .sum_by_name("input_batches")
            .unwrap()
            .as_usize(),
        1,
        "empty batches must not increment input_batches"
    );
    Ok(())
}

// Put an unused metadata slot before the keys so compacting the prepared input
// must permute ordinals and exercise PhysicalMatchBinder::bind again.
async fn never_with_compact_input(
    prev_define: bool,
    raw_float_groups: bool,
) -> Result<MatchRecognizePatternExec> {
    use crate::core::{AfterMatchSkip, symbol_col_name};
    use crate::execution::physical::planner::bind::PhysicalMatchBinder;
    use crate::planning::SymbolRelationships;
    use crate::planning::logical::{
        LogicalMatchOutput, LogicalMatchProgramInput, LogicalSymbolInput, MatchRecognize,
    };
    use datafusion::datasource::MemTable;
    use datafusion::functions_window::lead_lag::lag_udwf;
    use datafusion::logical_expr::{
        Expr, LogicalPlanBuilder, UserDefinedLogicalNodeCore, WindowFrame,
        WindowFrameBound, WindowFrameUnits, col, expr::WindowFunction,
        expr::WindowFunctionDefinition, lit,
    };
    use datafusion::physical_planner::DefaultPhysicalPlanner;
    use datafusion::prelude::SessionContext;

    let ctx = SessionContext::new();
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Float64, false),
        Field::new("ord", DataType::Int32, false),
        Field::new(symbol_col_name("A"), DataType::Boolean, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(datafusion::arrow::array::Float64Array::from(vec![
                -0.0, 0.0, 1.0,
            ])),
            Arc::new(Int32Array::from(vec![1, 2, 1])),
            Arc::new(BooleanArray::from(vec![true; 3])),
        ],
    )?;
    ctx.register_table("t", Arc::new(MemTable::try_new(schema, vec![vec![batch]])?))?;
    let mut input =
        LogicalPlanBuilder::from(ctx.table("t").await?.into_unoptimized_plan())
            .sort(vec![
                col("x").sort(true, false),
                col("ord").sort(true, false),
            ])?
            .build()?;
    let predicate = if prev_define {
        let mut prev = WindowFunction::new(
            WindowFunctionDefinition::WindowUDF(lag_udwf()),
            vec![col("ord")],
        );
        prev.params.partition_by = vec![col("x")];
        prev.params.order_by = vec![col("ord").sort(true, false)];
        prev.params.window_frame = WindowFrame::new_bounds(
            WindowFrameUnits::Rows,
            WindowFrameBound::Preceding(ScalarValue::UInt64(Some(1))),
            WindowFrameBound::CurrentRow,
        );
        input = LogicalPlanBuilder::from(input)
            .window(vec![
                Expr::WindowFunction(Box::new(prev)).alias("__mr_expr_0"),
            ])?
            .build()?;
        col("__mr_expr_0").gt(lit(0_i32))
    } else {
        lit(true)
    };
    let mut projected = vec![
        lit(ScalarValue::Int64(None)).alias("__mr_match_number"),
        col("x"),
        col("ord"),
        col(symbol_col_name("A")),
    ];
    if prev_define {
        projected.push(col("__mr_expr_0"));
    }
    let prepared_input = LogicalPlanBuilder::from(input.clone())
        .project(projected)?
        .build()?;
    let mr = MatchRecognize::try_new(
        input,
        LogicalMatchProgramInput {
            partition_by: vec![col("x")],
            order_by: vec![col("ord").sort(true, false)],
            after_skip: AfterMatchSkip::PastLastRow,
            pattern: Pattern::Concat(vec![
                Pattern::Symbol(Symbol::Named("A".into())),
                Pattern::Symbol(Symbol::Start),
            ]),
            symbols: vec![if prev_define {
                LogicalSymbolInput::incremental("A", predicate)
            } else {
                LogicalSymbolInput::static_("A", predicate)
            }],
            match_aware: None,
            output: LogicalMatchOutput::rows(
                RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
                MatchRecognizeOutputSpec::new(vec![0, 1], vec![], vec![]),
            ),
            symbol_relationships: SymbolRelationships::default(),
        },
    )?;
    // Generated metadata slots belong to prepared input, not the public source
    // schema checked by try_new. Rebuilding also remaps the output ordinals.
    let mr = mr.with_exprs_and_inputs(mr.expressions(), vec![prepared_input.clone()])?;
    let state = ctx.state();
    let physical = state.create_physical_plan(&prepared_input).await?;
    let planner = DefaultPhysicalPlanner::default();
    let planning_ctx = Default::default();
    let config = crate::config::MatchRecognizeConfig::default();
    let mut binder = PhysicalMatchBinder::new(&planner, &state, &planning_ctx, &config);
    let bound = binder.bind(&mr, &[physical])?;
    assert!(bound.program.is_infallible_never());
    assert!(bound.layout.bypass_never_ordering);
    let policy = PlannedRuntimePolicy::new(
        &bound,
        PatternCompileLimits::default(),
        false,
        false,
        raw_float_groups,
    );
    let exec = MatchRecognizePatternExec::new(bound, policy)
        .with_raw_float_groups(raw_float_groups);
    assert_eq!(exec.bound.layout.bypass_never_ordering, !raw_float_groups);
    let exec = exec.with_match_aware_input(&mr, true, &mut binder)?;
    assert!(exec.program().virtual_input.is_some());
    assert_eq!(
        exec.bound.layout.partition_by[0]
            .downcast_ref::<Column>()
            .unwrap()
            .index(),
        0,
        "compaction must rebind the partition key from ordinal 1 to 0"
    );
    Ok(exec)
}

#[tokio::test]
async fn never_ordering_bypass_is_cleared_after_binding_prev_input() -> Result<()> {
    use datafusion::physical_expr::Distribution;

    let exec = never_with_compact_input(true, false).await?;
    assert!(!exec.program().is_infallible_never());
    assert!(exec.program().offset_columns.is_some());
    assert!(!exec.bound.layout.bypass_never_ordering);
    assert!(exec.required_input_ordering()[0].is_some());
    assert!(matches!(
        exec.input_distribution_requirements()
            .into_per_child()
            .as_slice(),
        [Distribution::KeyPartitioned(_)]
    ));
    Ok(())
}

#[tokio::test]
async fn raw_float_ordering_survives_compact_rebinding() -> Result<()> {
    for prev_define in [false, true] {
        let exec = never_with_compact_input(prev_define, true).await?;
        assert!(exec.raw_float_groups);
        assert_eq!(exec.program().is_infallible_never(), !prev_define);
        assert!(!exec.bound.layout.bypass_never_ordering);
        assert!(exec.required_input_ordering()[0].is_some());
        assert_eq!(exec.maintains_input_order(), vec![true]);
        assert!(exec.properties().output_ordering().is_some());
    }
    Ok(())
}

#[tokio::test]
async fn raw_float_groups_gates_off_replay_free_pruning_locally_and_in_proto()
-> Result<()> {
    use datafusion::arrow::array::{ArrayRef, AsArray, Float64Array};
    use datafusion::arrow::datatypes::Int64Type;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::physical_plan::collect;

    let mut bs = Vec::new();
    for (g, kv) in [-0.0_f64, 0.0_f64].into_iter().enumerate() {
        for b in 0..4usize {
            let (base, last) = ((b * 4 + g * 100) as i32, b == 3);
            let kf: ArrayRef = Arc::new(Float64Array::from(vec![kv; 4]));
            let ord: ArrayRef = Arc::new(Int32Array::from_iter_values(base..base + 4));
            let a: ArrayRef = Arc::new(BooleanArray::from(vec![true, true, true, !last]));
            let s: ArrayRef =
                Arc::new(BooleanArray::from(vec![false, false, false, last]));
            let cs = [
                ("kf", kf),
                ("ord", ord),
                ("__mr_symbol_a", a),
                ("__mr_symbol_b", s),
            ];
            bs.push(RecordBatch::try_from_iter(cs)?);
        }
    }
    let kf_c: Arc<dyn PhysicalExpr> = Arc::new(Column::new("kf", 0));
    let ord_c: Arc<dyn PhysicalExpr> = Arc::new(Column::new("ord", 1));
    let sort = LexOrdering::new([
        PhysicalSortExpr::new_default(Arc::clone(&kf_c)),
        PhysicalSortExpr::new_default(Arc::clone(&ord_c)),
    ])
    .unwrap();
    let sc = bs[0].schema();
    let src = MemorySourceConfig::try_new(&[bs], sc, None)?
        .try_with_sort_information(vec![sort])?;
    let mut spec = TestPlanSpec::new(DataSourceExec::from_data_source(src));
    spec.partition_by = vec![kf_c];
    spec.order_by = LexOrdering::new([PhysicalSortExpr::new_default(ord_c)]);
    let a = Pattern::Symbol(Symbol::Named("A".into()));
    let pat = Pattern::Concat(vec![
        Pattern::Repetition(Box::new(a), RepetitionQuantifier::OneOrMore),
        Pattern::Symbol(Symbol::Named("B".into())),
    ]);
    spec.pattern = pat.clone();
    let f =
        MatchSummaryField::new(0, Arc::new(Field::new("cnt", DataType::Int64, false)));
    spec.selected_match_summary = Some(vec![ExecutableDirectCountSummary::new(f, None)]);
    let mut ok = build_test_exec(spec)?;
    let (sy, st) = (vec!["A".into(), "B".into()], vec!["Static".into(); 2]);
    ok.bound.display = MatchPlanDisplay::new(pat, sy, st, ok.bound.program.as_ref());
    let halo = MatchRecognizePatternExec::new(ok.bound.clone(), ok.policy)
        .with_candidate_start_core_rows(NonZeroUsize::new(4).unwrap());
    let lim = PatternCompileLimits::default();
    let pol_raw = PlannedRuntimePolicy::new(&ok.bound, lim, false, false, true);
    assert!(ok.policy.replay_free_pruning && !halo.policy.replay_free_pruning);
    assert!(!pol_raw.replay_free_pruning);

    let chk = |out: &[RecordBatch], p: &Arc<dyn ExecutionPlan>| {
        let mut got = Vec::new();
        for b in out {
            got.extend_from_slice(b.column(0).as_primitive::<Int64Type>().values());
        }
        let r = p.metrics().and_then(|m| m.sum_by_name("replay_batches"));
        assert!(got == vec![16, 16] && r.is_some_and(|v| v.as_usize() > 0));
    };
    let cfg = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(4);
    let exec: Arc<dyn ExecutionPlan> = Arc::new(
        MatchRecognizePatternExec::new(ok.bound, pol_raw).with_raw_float_groups(true),
    );
    let ws = SessionStateBuilder::new()
        .with_default_features()
        .with_config(cfg)
        .build();
    chk(&collect(Arc::clone(&exec), ws.task_ctx()).await?, &exec);

    #[cfg(feature = "proto")]
    {
        use datafusion_proto::bytes::{
            physical_plan_from_bytes_with_extension_codec as dec_plan,
            physical_plan_to_bytes_with_extension_codec as enc_plan,
        };
        use datafusion_proto::physical_plan::DefaultPhysicalExtensionCodec;
        let mut ws = ws;
        crate::advanced::register_worker_state(&mut ws)?;
        let codec = DefaultPhysicalExtensionCodec {};
        let dec = dec_plan(&enc_plan(exec, &codec)?, ws.task_ctx().as_ref(), &codec)?;
        let d_exec = dec.downcast_ref::<MatchRecognizePatternExec>().unwrap();
        assert!(d_exec.raw_float_groups && !d_exec.policy.replay_free_pruning);
        chk(&collect(Arc::clone(&dec), ws.task_ctx()).await?, &dec);
    }
    Ok(())
}
