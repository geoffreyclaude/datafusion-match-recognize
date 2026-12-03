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

//! Tests for pattern matching navigation logic.

use crate::core::vm::NavigationSource;
use datafusion::arrow::array::{Array, BooleanArray, Int64Array};
use datafusion::arrow::record_batch::RecordBatch;
use std::sync::Arc;

fn make_batch(ids: &[i64], symbols: &[(&str, Vec<bool>)]) -> RecordBatch {
    use datafusion::arrow::datatypes::{DataType, Field, Schema};

    let mut fields = vec![Field::new("id", DataType::Int64, true)];
    let mut columns: Vec<Arc<dyn Array>> = vec![Arc::new(Int64Array::from(ids.to_vec()))];

    for (name, vals) in symbols {
        fields.push(Field::new(*name, DataType::Boolean, true));
        columns.push(Arc::new(BooleanArray::from(vals.clone())));
    }

    let schema = Arc::new(Schema::new(fields));
    RecordBatch::try_new(schema, columns).unwrap()
}

mod navigation_tests {
    use super::*;

    use crate::config::MatchRecognizeConfig;
    use crate::core::vm::{
        AggregateLayout, AggregateValueSource, NavSlotInfo, NavigationLayout,
        NavigationLocation, NavigationValueDomain, RegisterLayout, RegisterWriter,
        SlotInfo,
    };
    use crate::core::{
        AbsoluteRow, AggregateId, EmptyMatchesMode, MatchMetadataColumn,
        NormalizedPattern, Pattern, RowsPerMatch, StaticPredicateKind, Symbol, SymbolId,
        managed_aggregate_col_name,
    };
    use crate::execution::matching::program::contracts::{
        AggregateProgram, ResolvedStaticExtraction,
    };
    use crate::execution::matching::row_loop::aggregate_engine::{
        AggregateEngine, AggregateEngineState,
    };
    use crate::execution::matching::row_loop::predicate_decision::{
        PredicateCacheProbe, TransitionDecision,
    };
    use crate::execution::matching::tests::i64_values;
    use crate::execution::matching::{
        CollectionTestDriver, ResolvedBoolColumn, ResolvedInputColumn,
        add_count_register_at, test_output_program, test_symbol_programs_for_automaton,
        test_symbol_programs_with_vm_for_automaton,
    };
    use crate::nfa::CompiledAutomaton;
    use crate::planning::AccumulatorInputMode;
    use crate::planning::ManagedAggregateBackend;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::ScalarValue;
    use datafusion::functions_aggregate::first_last::{
        first_value_udaf, last_value_udaf,
    };
    use datafusion::logical_expr::{AggregateUDF, Operator};
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::aggregate::{
        AggregateExprBuilder, AggregateFunctionExpr,
    };
    use datafusion::physical_plan::expressions::{BinaryExpr, Column, Literal};

    fn run_matcher_simple(driver: &mut CollectionTestDriver) -> RecordBatch {
        driver
            .step(crate::config::YieldPolicy::Disabled, None)
            .unwrap();
        driver.flush_output(driver.end_row, true, None).unwrap();
        driver.concat_output()
    }

    #[track_caller]
    fn assert_forced_yield(
        driver: &mut CollectionTestDriver,
        before_step: impl FnOnce(&mut CollectionTestDriver),
    ) {
        driver
            .scratch
            .as_mut()
            .unwrap()
            .scan_state
            .governor
            .set_work_since_yield_for_test(8191);
        before_step(driver);
        assert_eq!(
            driver
                .step(crate::config::YieldPolicy::from_test_budget(8191), None,)
                .unwrap(),
            crate::execution::common::progress::ComputeStep::Yield
        );
    }

    struct ManagedNavigationSpec {
        batch: RecordBatch,
        schema: Arc<Schema>,
        id_col: Arc<Column>,
        managed_col: Arc<Column>,
    }

    fn managed_navigation_test_helper(ids: &[i64]) -> ManagedNavigationSpec {
        let managed_col_name = managed_aggregate_col_name(0);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("__mr_symbol_a", DataType::Boolean, true),
            Field::new(&managed_col_name, DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids.to_vec())),
                Arc::new(BooleanArray::from(vec![true; ids.len()])),
                Arc::new(Int64Array::new_null(ids.len())),
            ],
        )
        .unwrap();

        ManagedNavigationSpec {
            batch,
            schema,
            id_col: Arc::new(Column::new("id", 0)),
            managed_col: Arc::new(Column::new(&managed_col_name, 2)),
        }
    }

    fn one_or_more_a_pattern() -> (NormalizedPattern, Arc<CompiledAutomaton>) {
        let pattern = NormalizedPattern::Ast(Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
            crate::core::RepetitionQuantifier::AtLeast(1),
        ));
        let automaton =
            Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()]).unwrap());
        (pattern, automaton)
    }

    fn managed_value_expr(
        udf: Arc<AggregateUDF>,
        id_col: Arc<Column>,
        schema: Arc<Schema>,
        alias: &str,
    ) -> Arc<AggregateFunctionExpr> {
        Arc::new(
            AggregateExprBuilder::new(udf, vec![id_col])
                .schema(schema)
                .alias(alias)
                .build()
                .unwrap(),
        )
    }

    fn managed_navigation_driver(
        batch: RecordBatch,
        managed_aggregate: Arc<AggregateFunctionExpr>,
        predicate: Arc<dyn PhysicalExpr>,
        input_mode: AccumulatorInputMode,
        backend: ManagedAggregateBackend,
    ) -> CollectionTestDriver {
        let schema = batch.schema();
        let (normalized_pattern, compiled) = one_or_more_a_pattern();
        let runtime_a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let local_predicates = [(runtime_a, predicate)];
        let symbol_programs = if backend == ManagedAggregateBackend::Registers {
            let prev_slot = NavSlotInfo {
                symbol_idx: Some(0),
                nav_slot: 0,
                value_idx: 0,
                domain: NavigationValueDomain::Primitive,
            };
            let navigation_layout = NavigationLayout {
                num_nav_slots: 1,
                last_slots: vec![prev_slot],
                prev_slots: vec![prev_slot],
                ..Default::default()
            };
            test_symbol_programs_with_vm_for_automaton(
                compiled.as_ref(),
                &local_predicates,
                &[],
                vec![vec![]],
                RegisterLayout::builder(
                    0,
                    vec![AggregateLayout {
                        value_source: AggregateValueSource::Navigation(
                            NavigationSource {
                                location: NavigationLocation::Prev(0),
                                domain: NavigationValueDomain::Primitive,
                                default_value: None,
                            },
                        ),
                        ..AggregateLayout::default()
                    }],
                )
                .navigation_inputs(
                    vec!["id".to_string()],
                    vec![],
                    Some(navigation_layout),
                )
                .try_build()
                .expect("managed PREV navigation layout must validate"),
            )
        } else {
            test_symbol_programs_for_automaton(compiled.as_ref(), &local_predicates, 1)
        };
        let function_display = managed_aggregate.name().to_owned();
        let aggregate_program = AggregateProgram::try_new(
            AggregateId::try_new(0, 1).unwrap(),
            managed_aggregate,
            function_display,
            backend,
            input_mode,
            false,
            ResolvedInputColumn::new_validated(2),
            Some(runtime_a),
            &schema,
        )
        .unwrap();

        let output_spec = test_output_program(
            &batch,
            compiled.as_ref(),
            vec![MatchMetadataColumn::MatchNumber],
            RowsPerMatch::OneRow,
        );
        let flush_threshold = batch.num_rows() + 1;
        CollectionTestDriver::try_new(
            batch,
            normalized_pattern,
            compiled,
            &MatchRecognizeConfig::default(),
            flush_threshold,
            output_spec,
            move |input| {
                input.aggregate_programs = vec![aggregate_program];
                input.symbols.symbol_programs = symbol_programs;
            },
        )
        .unwrap()
    }

    fn first_value_threshold_predicate(
        id_col: Arc<Column>,
        managed_col: Arc<Column>,
    ) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(
            id_col,
            Operator::Gt,
            Arc::new(BinaryExpr::new(
                managed_col,
                Operator::Minus,
                Arc::new(Literal::new(ScalarValue::Int64(Some(5)))),
            )),
        ))
    }

    fn increasing_prev_predicate(
        id_col: Arc<Column>,
        managed_col: Arc<Column>,
    ) -> Arc<dyn PhysicalExpr> {
        let is_null = Arc::new(datafusion::physical_expr::expressions::IsNullExpr::new(
            managed_col.clone(),
        ));
        let gt_prev =
            Arc::new(BinaryExpr::new(id_col.clone(), Operator::Gt, managed_col));
        let or_expr = Arc::new(BinaryExpr::new(is_null, Operator::Or, gt_prev));
        let id_gt_5 = Arc::new(BinaryExpr::new(
            id_col,
            Operator::Gt,
            Arc::new(Literal::new(ScalarValue::Int64(Some(5)))),
        ));
        Arc::new(BinaryExpr::new(id_gt_5, Operator::And, or_expr))
    }

    fn cached_or_state_driver(mixed_backend: bool) -> CollectionTestDriver {
        let first_column_name = managed_aggregate_col_name(0);
        let fields = vec![
            Field::new("id", DataType::Int64, false),
            Field::new("__mr_symbol_a", DataType::Boolean, false),
            Field::new("__mr_static_or", DataType::Boolean, false),
            Field::new(&first_column_name, DataType::Int64, true),
        ];
        let columns: Vec<Arc<dyn Array>> = vec![
            Arc::new(Int64Array::from(vec![10, 20])),
            Arc::new(BooleanArray::from(vec![true, true])),
            Arc::new(BooleanArray::from(vec![true, false])),
            Arc::new(Int64Array::from(vec![None, None])),
        ];
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
        let (batch, count) = if mixed_backend {
            let (batch, program, name) = add_count_register_at(batch, None, 1, 2);
            (batch, Some((program, name)))
        } else {
            (batch, None)
        };
        let schema = batch.schema();
        let first_expression = managed_value_expr(
            first_value_udaf(),
            Arc::new(Column::new("id", 0)),
            Arc::clone(&schema),
            "first",
        );
        let aggregate_count = if mixed_backend { 2 } else { 1 };
        let first_display = first_expression.name().to_owned();
        let first_program = AggregateProgram::try_new(
            AggregateId::try_new(0, aggregate_count).unwrap(),
            first_expression,
            first_display,
            ManagedAggregateBackend::Accumulator,
            AccumulatorInputMode::Batch,
            false,
            ResolvedInputColumn::new_validated(3),
            None,
            &schema,
        )
        .unwrap();
        let mut aggregate_programs = vec![first_program];

        let (normalized_pattern, compiled) = one_or_more_a_pattern();
        let rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Omit);
        let runtime_a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new(&first_column_name, 3)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Int64(Some(10)))),
        ));
        let symbol_programs = if let Some((count_program, count_column_name)) = count {
            aggregate_programs.push(count_program);
            let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                predicate,
                Operator::And,
                Arc::new(BinaryExpr::new(
                    Arc::new(Column::new(&count_column_name, 4)),
                    Operator::Eq,
                    Arc::new(Literal::new(ScalarValue::Int64(Some(2)))),
                )),
            ));
            test_symbol_programs_with_vm_for_automaton(
                compiled.as_ref(),
                &[(runtime_a, predicate)],
                &[],
                vec![vec![RegisterWriter::Count {
                    aggregate: 1,
                    input: None,
                }]],
                RegisterLayout::builder(
                    1,
                    vec![
                        AggregateLayout::default(),
                        AggregateLayout {
                            slot: Some(SlotInfo::int64(0)),
                            value_source: AggregateValueSource::Register { slot: 0 },
                            ..AggregateLayout::default()
                        },
                    ],
                )
                .try_build()
                .expect("cached-or-state register layout must validate"),
            )
        } else {
            test_symbol_programs_for_automaton(
                compiled.as_ref(),
                &[(runtime_a, predicate)],
                aggregate_programs.len(),
            )
        };
        let output_spec = test_output_program(
            &batch,
            compiled.as_ref(),
            vec![],
            rows_per_match.clone(),
        );
        let flush_threshold = batch.num_rows() + 1;
        CollectionTestDriver::try_new(
            batch,
            normalized_pattern,
            compiled,
            &MatchRecognizeConfig::default(),
            flush_threshold,
            output_spec,
            move |input| {
                input.aggregate_programs = aggregate_programs;
                input.symbols.symbol_programs = symbol_programs;
                input.symbols.static_extractions = vec![ResolvedStaticExtraction {
                    symbol_id: runtime_a,
                    column: ResolvedBoolColumn::new_validated(2),
                    kind: StaticPredicateKind::BooleanOr,
                    expr_display: "cached OR aggregate-state regression".into(),
                }];
                input.set_rows_per_match(rows_per_match);
            },
        )
        .unwrap()
    }

    fn branched_resume_driver(backend: ManagedAggregateBackend) -> CollectionTestDriver {
        let managed_column_name = managed_aggregate_col_name(0);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("__mr_symbol_a", DataType::Boolean, false),
            Field::new("__mr_symbol_b", DataType::Boolean, false),
            Field::new("__mr_symbol_c", DataType::Boolean, false),
            Field::new(&managed_column_name, DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![10, 20])) as Arc<dyn Array>,
                Arc::new(BooleanArray::from(vec![true, false])),
                Arc::new(BooleanArray::from(vec![false, true])),
                Arc::new(BooleanArray::from(vec![false, false])),
                Arc::new(Int64Array::from(vec![None, None])),
            ],
        )
        .unwrap();

        let symbol = |name: &str| Pattern::Symbol(Symbol::Named(name.to_string()));
        let normalized_pattern = NormalizedPattern::Ast(Pattern::Alternation(vec![
            Pattern::Concat(vec![symbol("A"), symbol("B")]),
            Pattern::Concat(vec![symbol("A"), symbol("C")]),
        ]));
        let compiled = Arc::new(
            CompiledAutomaton::compile(
                &normalized_pattern,
                &["A".into(), "B".into(), "C".into()],
            )
            .unwrap(),
        );
        let runtime_a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let id_column = Arc::new(Column::new("id", 0));
        let udf = match backend {
            ManagedAggregateBackend::Accumulator => first_value_udaf(),
            ManagedAggregateBackend::Registers => {
                datafusion::functions_aggregate::sum::sum_udaf()
            }
        };
        let aggregate_expression =
            managed_value_expr(udf, id_column, Arc::clone(&schema), "resume");
        let function_display = aggregate_expression.name().to_owned();
        let aggregate_program = AggregateProgram::try_new(
            AggregateId::try_new(0, 1).unwrap(),
            aggregate_expression,
            function_display,
            backend,
            AccumulatorInputMode::Batch,
            false,
            ResolvedInputColumn::new_validated(4),
            (backend == ManagedAggregateBackend::Registers).then_some(runtime_a),
            &schema,
        )
        .unwrap();
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new(&managed_column_name, 4)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Int64(Some(10)))),
        ));
        let local_predicates = [(runtime_a, predicate)];
        let symbol_programs = if backend == ManagedAggregateBackend::Registers {
            test_symbol_programs_with_vm_for_automaton(
                compiled.as_ref(),
                &local_predicates,
                &[],
                vec![
                    vec![RegisterWriter::Accumulate {
                        aggregate: 0,
                        input: 0,
                        nullable: true,
                    }],
                    Vec::new(),
                    Vec::new(),
                ],
                RegisterLayout::builder(
                    2,
                    vec![AggregateLayout {
                        slot: Some(SlotInfo::int64(0)),
                        value_source: AggregateValueSource::Register { slot: 0 },
                        nonnull_count_slot: Some(1),
                    }],
                )
                .row_inputs(vec!["id".into()], vec![false])
                .try_build()
                .expect("branched-resume register layout must validate"),
            )
        } else {
            test_symbol_programs_for_automaton(compiled.as_ref(), &local_predicates, 1)
        };
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_pattern_optimizer = true;
        let output_spec =
            test_output_program(&batch, compiled.as_ref(), vec![], RowsPerMatch::OneRow);
        let flush_threshold = batch.num_rows() + 1;
        CollectionTestDriver::try_new(
            batch,
            normalized_pattern,
            compiled,
            &config,
            flush_threshold,
            output_spec,
            move |input| {
                input.aggregate_programs = vec![aggregate_program];
                input.symbols.symbol_programs = symbol_programs;
            },
        )
        .unwrap()
    }

    #[test]
    fn bound_accumulator_scope_updates_on_a_and_stays_unchanged_across_b_transitions() {
        use crate::execution::matching::add_count_accumulator;
        let pattern = NormalizedPattern::Ast(Pattern::Concat(
            ["A", "B", "B"]
                .map(|name| Pattern::Symbol(Symbol::Named(name.into())))
                .to_vec(),
        ));
        let compiled = Arc::new(
            CompiledAutomaton::compile(&pattern, &["A".into(), "B".into()]).unwrap(),
        );
        let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let b = SymbolId::try_new(2, compiled.num_symbols()).unwrap();
        let base = make_batch(
            &[10, 20, 30],
            &[
                ("__mr_symbol_a", vec![true, false, false]),
                ("__mr_symbol_b", vec![false, true, true]),
            ],
        );
        let (batch, aggregate, name) = add_count_accumulator(base, a);
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new(&name, 3)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
        ));
        let programs =
            test_symbol_programs_for_automaton(&compiled, &[(b, predicate)], 1);
        let output = test_output_program(
            &batch,
            &compiled,
            vec![MatchMetadataColumn::MatchNumber],
            RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
        );
        let mut driver = CollectionTestDriver::try_new(
            batch,
            pattern,
            compiled,
            &MatchRecognizeConfig::default(),
            4,
            output,
            move |input| {
                input.aggregate_programs = vec![aggregate];
                input.symbols.symbol_programs = programs;
                input.set_rows_per_match(RowsPerMatch::AllRows(EmptyMatchesMode::Omit));
            },
        )
        .unwrap();
        let out = run_matcher_simple(&mut driver);
        assert_eq!(i64_values(&out, "id"), [10, 20, 30]);
        assert_eq!(
            i64_values(&out, MatchMetadataColumn::MatchNumber.as_ref()),
            [1, 1, 1]
        );
    }

    #[test]
    fn test_navigation_evaluation_first() {
        let test_case = managed_navigation_test_helper(&[10, 12, 14, 1, 20]);
        let first_id_expr = managed_value_expr(
            first_value_udaf(),
            test_case.id_col.clone(),
            test_case.schema.clone(),
            "first",
        );
        let predicate = first_value_threshold_predicate(
            test_case.id_col.clone(),
            test_case.managed_col.clone(),
        );
        let mut driver = managed_navigation_driver(
            test_case.batch,
            first_id_expr,
            predicate,
            AccumulatorInputMode::Batch,
            ManagedAggregateBackend::Accumulator,
        );

        let result = run_matcher_simple(&mut driver);
        assert_eq!(i64_values(&result, "id"), vec![10, 12, 14, 1, 20]);
        // FIRST stays 10 until the rejected row 1 starts a new match.
        assert_eq!(
            i64_values(&result, MatchMetadataColumn::MatchNumber.as_ref()),
            [1, 1, 1, 2, 2]
        );
    }

    #[test]
    fn test_navigation_evaluation_prev() {
        let test_case = managed_navigation_test_helper(&[10, 12, 9, 1, 20]);
        let prev_id_expr = managed_value_expr(
            last_value_udaf(),
            test_case.id_col.clone(),
            test_case.schema.clone(),
            "prev",
        );
        let predicate = increasing_prev_predicate(
            test_case.id_col.clone(),
            test_case.managed_col.clone(),
        );
        let mut driver = managed_navigation_driver(
            test_case.batch,
            prev_id_expr,
            predicate,
            AccumulatorInputMode::PreviousValue,
            ManagedAggregateBackend::Registers,
        );

        let result = run_matcher_simple(&mut driver);
        assert_eq!(i64_values(&result, "id"), vec![10, 12, 9, 20]);
        // The descending 9 rejects against PREV=12 and restarts with NULL PREV;
        // row 1 is rejected independently by the static id > 5 condition.
        assert_eq!(
            i64_values(&result, MatchMetadataColumn::MatchNumber.as_ref()),
            [1, 1, 2, 3]
        );
    }

    #[test]
    fn cached_or_accept_updates_unqualified_accumulator_state() {
        let mut driver = cached_or_state_driver(false);

        let result = run_matcher_simple(&mut driver);

        // Row 1 is accepted by the static OR term. Row 2 can satisfy
        // FIRST(id) = 10 only if that shortcut still updated the accumulator.
        assert_eq!(i64_values(&result, "id"), vec![10, 20]);
    }

    #[test]
    fn cached_or_accept_keeps_mixed_register_and_accumulator_state_aligned() {
        let mut driver = cached_or_state_driver(true);

        let result = run_matcher_simple(&mut driver);

        // The second row requires both COUNT=2 and FIRST=10, so skipping either
        // backend's update on the static OR shortcut breaks the match.
        assert_eq!(i64_values(&result, "id"), vec![10, 20]);
    }

    #[test]
    fn same_row_resume_reuses_column_argument_container_and_define_cache() {
        let mut driver = branched_resume_driver(ManagedAggregateBackend::Accumulator);
        assert_forced_yield(&mut driver, |_| {});
        assert_forced_yield(&mut driver, |driver| driver.assert_bound_head());
        let yielded = driver.scratch.as_ref().unwrap();
        assert_eq!(yielded.scan_state.current_row, 0);
        assert!(yielded.scan_state.resume.is_transitions());
        let counters = &yielded.aggregation.debug_counters;
        assert_eq!(
            (
                counters.row_preparations,
                counters.row_resumptions,
                counters.define_cache_misses,
                counters.define_cache_hits,
            ),
            (1, 1, 1, 0)
        );
        let cache_generation = yielded.aggregation.define_cache_state.define_cache_gen;
        let prepared_arguments = &yielded.aggregation.scratch.pre_evaluated_aggs[0];
        let prepared_argument = Arc::clone(&prepared_arguments[0]);
        let prepared_values = prepared_argument
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(prepared_values.value(0), 10);

        let mut observed_cache_hit = false;
        for _ in 0..8 {
            assert_forced_yield(&mut driver, |driver| driver.assert_bound_head());
            if driver
                .scratch
                .as_ref()
                .unwrap()
                .aggregation
                .debug_counters
                .define_cache_hits
                == 1
            {
                observed_cache_hit = true;
                break;
            }
        }
        assert!(
            observed_cache_hit,
            "resume never reached the cached predicate"
        );
        let resumed = driver.scratch.as_ref().unwrap();
        assert_eq!(resumed.scan_state.current_row, 0);
        let counters = &resumed.aggregation.debug_counters;
        assert_eq!(
            (
                counters.row_preparations,
                counters.define_cache_misses,
                counters.define_cache_hits,
            ),
            (1, 1, 1)
        );
        assert!(counters.row_resumptions >= 1);
        assert_eq!(
            resumed.aggregation.define_cache_state.define_cache_gen,
            cache_generation
        );
        assert!(Arc::ptr_eq(
            &prepared_argument,
            &resumed.aggregation.scratch.pre_evaluated_aggs[0][0]
        ));
        driver.assert_bound_head();
        let out = run_matcher_simple(&mut driver);
        assert_eq!(i64_values(&out, "id"), [10, 20]);
    }

    #[test]
    fn define_cache_round_trip_requires_matching_keys_and_reusable_misses() {
        use PredicateCacheProbe::{Disabled, Hit, Miss};
        use TransitionDecision::{AcceptFinal, Reject};
        let driver = branched_resume_driver(ManagedAggregateBackend::Accumulator);
        let mut state = AggregateEngineState::default();
        state.define_cache_state.initialize_define_cache(4);
        let mut engine = AggregateEngine::new(
            &driver.matcher,
            driver.matcher.program.base_variant(),
            &driver.collection,
            &driver.matcher.program.aggregate_hot_tables().columns,
            &mut state,
            7,
            0,
            0,
            1,
        );
        let symbol = SymbolId::try_new(1, 4).unwrap();
        let other = SymbolId::try_new(2, 4).unwrap();
        let first = AbsoluteRow::new(11);
        let second = AbsoluteRow::new(12);
        engine.cache_result(symbol, first, false, AcceptFinal);
        assert_eq!(engine.check_cache(symbol, first, false), Some(AcceptFinal));
        assert_eq!(engine.check_cache(symbol, first, true), None);
        assert_eq!(engine.check_cache(other, first, false), None);
        assert_eq!(engine.check_cache(symbol, second, false), None);
        engine.define_cache_gen = 8;
        assert_eq!(engine.check_cache(symbol, first, false), None);
        engine.define_cache_gen = 7;
        engine.cache_result(symbol, second, true, Reject);
        assert_eq!(engine.check_cache(symbol, second, true), Some(Reject));
        assert_eq!(engine.check_cache(symbol, first, true), None);

        // Exercise actual population, rather than mirroring should_store().
        for (probe, stored, evaluations) in [
            (Miss, true, 1),
            (Disabled, false, 1),
            (Hit(AcceptFinal), false, 0),
        ] {
            engine.state.define_cache_state.invalidate_define_cache();
            let mut calls = 0;
            let decision = engine
                .finish_transition_decision(symbol, first, false, probe, false, |_| {
                    calls += 1;
                    Ok(AcceptFinal)
                })
                .unwrap();
            assert_eq!(decision, AcceptFinal);
            assert_eq!(calls, evaluations);
            assert_eq!(
                engine.check_cache(symbol, first, false),
                stored.then_some(AcceptFinal)
            );
            if stored {
                let probe = Hit(engine.check_cache(symbol, first, false).unwrap());
                assert_eq!(
                    engine
                        .finish_transition_decision(
                            symbol,
                            first,
                            false,
                            probe,
                            false,
                            |_| panic!("cache hit must skip predicate evaluation"),
                        )
                        .unwrap(),
                    AcceptFinal
                );
            }
        }

        // Generation reuse after wrap must not resurrect an old generation-1 hit.
        engine.define_cache_gen = 1;
        engine.cache_result(symbol, second, false, AcceptFinal);
        engine.state.define_cache_state.define_cache_gen = u32::MAX;
        engine.define_cache_gen = engine.state.define_cache_state.proposed_generation();
        assert_eq!(engine.define_cache_gen, 1);
        assert_eq!(engine.check_cache(symbol, second, false), None);
    }

    #[test]
    fn same_row_resume_preserves_register_state_and_generation() {
        let mut driver = branched_resume_driver(ManagedAggregateBackend::Registers);
        assert_forced_yield(&mut driver, |_| {});
        let yielded = driver.scratch.as_ref().unwrap();
        assert_eq!(yielded.scan_state.current_row, 0);
        let cache_generation = yielded.aggregation.define_cache_state.define_cache_gen;
        // Resume the same transition without repeating row preparation.
        assert_forced_yield(&mut driver, |driver| driver.assert_bound_head());
        let resumed = driver.scratch.as_ref().unwrap();
        assert_eq!(resumed.scan_state.current_row, 0);
        let engine = &resumed.aggregation;
        assert_eq!(engine.debug_counters.row_preparations, 1);
        assert!(engine.debug_counters.row_resumptions >= 1);
        assert_eq!(engine.define_cache_state.define_cache_gen, cache_generation);
        driver.assert_bound_head();
        let out = run_matcher_simple(&mut driver);
        assert_eq!(i64_values(&out, "id"), [10, 20]);
    }
}
