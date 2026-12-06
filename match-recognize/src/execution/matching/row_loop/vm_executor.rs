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

//! Applies bound aggregate and navigation writers during state transitions.
//!
//! A generic transition executes accumulation, checks that work boundary,
//! executes navigation, and performs the final work check before its caller
//! evaluates the predicate. One counter spans both families and charges only
//! visited guards, updates and non-null counts. Both families read bound batch
//! columns, falling back to typed Arrow reads when a column is unbound.

use super::aggregate_engine::AggregateEngine;
use super::types::ActiveThread;
use crate::core::vm::{compare_i128, wrapping_add_i128_to_registers};
use crate::execution::common::progress::CoarseWorkCounter;
use crate::execution::matching::program::validated_vm::RegisterId;
use crate::execution::matching::{ExecutableUserSymbolProgram, PatternMatcher};
use datafusion::arrow::array::{ArrayRef, AsArray};
use datafusion::arrow::datatypes::Decimal128Type;
use datafusion::common::Result;
use std::cmp::Ordering;

mod accumulation;
mod navigation;

pub(super) use accumulation::{apply_direct_updates, execute_vm_accumulation};
use navigation::execute_vm_navigation_stores;
pub(super) use navigation::execute_vm_navigation_stores_into;

/// Execute the closed aggregate-state programs for one symbol transition.
///
/// Accumulation completes and reports its tail before navigation can mutate
/// state. Navigation completes and reports its tail before this function
/// returns to predicate evaluation. An operation error stays primary over a
/// reporting error at the same boundary.
pub(super) fn execute_transition_vm_ops<Report>(
    agg_engine: &mut AggregateEngine<'_, '_>,
    matcher: &PatternMatcher,
    memory: &datafusion::execution::memory_pool::MemoryReservation,
    next_state: &mut ActiveThread,
    symbol_program: &ExecutableUserSymbolProgram,
    report_completed_work: &mut Report,
) -> Result<()>
where
    Report: FnMut(usize) -> Result<()>,
{
    let accumulation = symbol_program.accumulation_program();
    let navigation = symbol_program.navigation_program();
    if accumulation.ops().is_empty() && navigation.ops().is_empty() {
        return Ok(());
    }
    let current_row = agg_engine.current_row;
    let sym_id = symbol_program.id();

    log::trace!(
        target: "datafusion_match_recognize::execution::matching::vm",
        event = "execute_transition_vm_ops",
        current_row,
        symbol_id:% = sym_id;
        "row {current_row}: executing aggregate-state VM programs for symbol {sym_id}"
    );

    let mut work = CoarseWorkCounter::new();
    // Guard register detachment so navigation-only transitions preserve shared
    // copy-on-write spilled register frames without charging extra memory.
    if !accumulation.ops().is_empty() {
        let registers = next_state.try_registers_mut()?;
        let accumulation_result = execute_vm_accumulation(
            agg_engine,
            registers,
            accumulation,
            &mut work,
            report_completed_work,
        );
        work.flush_result(accumulation_result, report_completed_work)?;
    }

    let navigation_result = execute_vm_navigation_stores(
        agg_engine,
        matcher,
        memory,
        next_state,
        sym_id,
        navigation.ops(),
        &mut work,
        report_completed_work,
    );
    work.finish_result(navigation_result, report_completed_work)
}

impl<'a, 'state> AggregateEngine<'a, 'state> {
    #[inline]
    pub(super) fn extract_decimal128_words(array: &ArrayRef, idx: usize) -> (u64, u64) {
        if array.is_null(idx) {
            return (0, 0);
        }
        let raw = array.as_primitive::<Decimal128Type>().value(idx) as u128;
        (raw as u64, (raw >> 64) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::execute_transition_vm_ops;
    use crate::config::{CancellationPolicy, MatchRecognizeConfig, YieldPolicy};
    use crate::core::vm::NavigationSource;
    use crate::core::vm::{
        AggregateLayout, AggregateValueSource, NavSlotInfo, NavigationLayout,
        NavigationLocation, NavigationValueDomain, RegisterLayout, RegisterWriter,
        SlotInfo, VmTier,
    };
    use crate::core::{
        AbsoluteRow, NormalizedPattern, Pattern, Symbol, SymbolEvalMode, SymbolId,
    };
    use crate::execution::common::progress::ComputeStep;
    use crate::execution::identity::{ExecutionPartitionId, MatchPartitionId};
    use crate::execution::matching::program::contracts::SymbolProgramTable;
    use crate::execution::matching::row_loop::aggregate_engine::{
        AggregateEngine, AggregateEngineState,
    };
    use crate::execution::matching::row_loop::scan::{
        RowLoopSession, ScanRange, ScanSource,
    };
    use crate::execution::matching::row_loop::state::{ScanContext, WorkGovernor};
    use crate::execution::matching::row_loop::types::ActiveNFAState;
    use crate::execution::matching::row_loop::types::ActiveThread;
    use crate::execution::matching::row_loop::types::NavigationReadView;
    use crate::execution::matching::static_test_support::CountingBoolExpr;
    use crate::execution::matching::symbol_columns::MultiBatchBoolColumns;
    use crate::execution::matching::{
        ExecutableAggregateStateProgram, PatternMatcher, add_count_register,
        add_count_register_at, add_nav_register_at, build_test_matcher,
        predicate_test_helper, test_symbol_programs_with_vm_for_automaton,
        test_user_symbol_program,
    };
    use crate::execution::storage::collection::BatchCollection;
    use crate::nfa::CompiledAutomaton;
    use crate::planning::predicate::{
        DirectPredicatePlan, VmPredicateInputColumn, VmPredicateInputRole, VmScalarType,
        VmType,
    };
    use datafusion::arrow::array::{ArrayRef, BooleanArray, Int64Array};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::{col, lit};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    const ACCUMULATION_VISITS: usize = 64 + 3;

    fn count(input: Option<usize>) -> RegisterWriter {
        RegisterWriter::Count {
            aggregate: 0,
            input,
        }
    }

    fn count_layout() -> AggregateLayout {
        AggregateLayout {
            slot: Some(SlotInfo::int64(0)),
            value_source: AggregateValueSource::Register { slot: 0 },
            ..AggregateLayout::default()
        }
    }

    fn test_navigation_layout() -> NavigationLayout {
        NavigationLayout {
            num_nav_slots: 1,
            last_slots: vec![NavSlotInfo {
                symbol_idx: Some(0),
                nav_slot: 0,
                value_idx: 0,
                domain: NavigationValueDomain::Primitive,
            }],
            ..Default::default()
        }
    }

    struct LongVmHarness {
        schema: Arc<Schema>,
        batch: RecordBatch,
        compiled: Arc<CompiledAutomaton>,
        matcher: PatternMatcher,
    }

    fn long_vm_harness(
        predicate: Option<Arc<dyn datafusion::physical_expr::PhysicalExpr>>,
        optional: bool,
    ) -> LongVmHarness {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("value", DataType::Int64, false),
            Field::new("__mr_symbol_a", DataType::Boolean, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![None])) as ArrayRef,
                Arc::new(Int64Array::from(vec![41])) as ArrayRef,
                Arc::new(BooleanArray::from(vec![true])) as ArrayRef,
            ],
        )
        .unwrap();
        let mut pattern = Pattern::Symbol(Symbol::Named("A".into()));
        if optional {
            pattern = Pattern::Repetition(
                Box::new(pattern),
                crate::core::RepetitionQuantifier::AtMostOne,
            );
        }
        let normalized_pattern = NormalizedPattern::Ast(pattern);
        let compiled = Arc::new(
            CompiledAutomaton::compile(&normalized_pattern, &["A".into()]).unwrap(),
        );
        // Each NULL guard costs one visit. The final present input also increments COUNT.
        let mut writers = vec![count(Some(0)); ACCUMULATION_VISITS - 2];
        writers.push(count(Some(1)));
        let row_inputs = vec!["id".into(), "value".into()];
        let navigation_inputs = vec!["value".into()];
        let navigation_layout = Some(test_navigation_layout());
        let runtime_a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let (batch, aggregate, _) = add_count_register(batch, runtime_a);
        let schema = batch.schema();
        let predicate = predicate.unwrap_or_else(|| {
            Arc::new(datafusion::physical_expr::expressions::Literal::new(
                ScalarValue::Boolean(Some(true)),
            ))
        });
        let symbol_programs = test_symbol_programs_with_vm_for_automaton(
            compiled.as_ref(),
            &[(runtime_a, predicate)],
            &[],
            vec![writers],
            RegisterLayout::builder(1, vec![count_layout()])
                .row_inputs(row_inputs, vec![false, false])
                .navigation_inputs(navigation_inputs, vec![], navigation_layout)
                .try_build()
                .unwrap(),
        );
        let matcher = build_test_matcher(
            Arc::clone(&schema),
            normalized_pattern,
            Arc::clone(&compiled),
            &MatchRecognizeConfig::default(),
            move |program| {
                program.symbols.symbol_programs = symbol_programs;
                program.aggregate_programs = vec![aggregate];
            },
        )
        .unwrap();
        LongVmHarness {
            schema,
            batch,
            compiled,
            matcher,
        }
    }

    fn bind_test_aggregate_state(
        writers: Vec<RegisterWriter>,
        has_navigation: bool,
    ) -> ExecutableAggregateStateProgram {
        use crate::execution::matching::program::validated_vm::bind_test_update_program;

        let navigation_layout = has_navigation.then(test_navigation_layout);
        let nav_column_names =
            has_navigation.then(|| "value".into()).into_iter().collect();
        let layout = RegisterLayout::builder(1, vec![count_layout()])
            .row_inputs(vec!["id".into(), "value".into()], vec![false, false])
            .navigation_inputs(nav_column_names, vec![], navigation_layout)
            .vm_tier(VmTier::Standard)
            .try_build()
            .unwrap();
        bind_test_update_program(&writers, &layout).unwrap()
    }

    fn managed_register_predicate_test_helper(
        pattern: Pattern,
        values: ArrayRef,
        function: Arc<datafusion::logical_expr::AggregateUDF>,
        layout: RegisterLayout,
        update_ops: Vec<RegisterWriter>,
        predicate_plan: DirectPredicatePlan,
    ) -> LongVmHarness {
        use crate::core::{AggregateId, managed_aggregate_col_name};
        use crate::execution::matching::ResolvedInputColumn;
        use crate::execution::matching::program::contracts::AggregateProgram;
        use crate::planning::{AccumulatorInputMode, ManagedAggregateBackend};
        let rows = values.len();
        let base_schema = Arc::new(Schema::new(vec![
            Field::new("id", values.data_type().clone(), false),
            Field::new("__mr_symbol_a", DataType::Boolean, false),
        ]));
        let name = managed_aggregate_col_name(0);
        let expression = Arc::new(
            datafusion::physical_expr::aggregate::AggregateExprBuilder::new(
                Arc::clone(&function),
                vec![
                    Arc::new(datafusion::physical_expr::expressions::Column::new("id", 0))
                        as Arc<dyn datafusion::physical_expr::PhysicalExpr>,
                ],
            )
            .schema(Arc::clone(&base_schema))
            .alias(&name)
            .build()
            .unwrap(),
        );
        let output_type = expression.field().data_type().clone();
        let mut fields = base_schema.fields().to_vec();
        fields.push(Arc::new(Field::new(&name, output_type.clone(), true)));
        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                values,
                Arc::new(BooleanArray::from(vec![true; rows])),
                ScalarValue::try_from(&output_type)
                    .unwrap()
                    .to_array_of_size(rows)
                    .unwrap(),
            ],
        )
        .unwrap();
        let normalized_pattern = NormalizedPattern::Ast(pattern);
        let compiled = Arc::new(
            CompiledAutomaton::compile(&normalized_pattern, &["A".into()]).unwrap(),
        );
        let symbol = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let counts_every_row = function.name() == "count";
        let function_display = format!("{}(id)", function.name());
        let aggregate = AggregateProgram::try_new(
            AggregateId::try_new(0, 1).unwrap(),
            expression,
            function_display,
            ManagedAggregateBackend::Registers,
            AccumulatorInputMode::Batch,
            counts_every_row,
            ResolvedInputColumn::new_validated(2),
            Some(symbol),
            &schema,
        )
        .unwrap();
        let source_expr = Arc::new(datafusion::physical_expr::expressions::Literal::new(
            ScalarValue::Boolean(Some(true)),
        ));
        let program = test_user_symbol_program(
            symbol,
            SymbolEvalMode::Incremental,
            Some(source_expr),
            None,
            update_ops,
            Some(predicate_plan),
        );
        let programs = SymbolProgramTable::try_new(vec![program], layout).unwrap();
        let matcher = build_test_matcher(
            Arc::clone(&schema),
            normalized_pattern,
            Arc::clone(&compiled),
            &MatchRecognizeConfig::default(),
            move |input| {
                input.aggregate_programs = vec![aggregate];
                input.symbols.symbol_programs = programs;
            },
        )
        .unwrap();
        LongVmHarness {
            schema,
            batch,
            compiled,
            matcher,
        }
    }

    fn fresh_state_predicate_test_helper() -> LongVmHarness {
        let predicate_plan = predicate_test_helper::compile(
            col("__mr_managed_agg_0")
                .eq(lit(1_i64))
                .and(col("__mr_managed_agg_1").eq(lit(41_i64))),
            &[VmScalarType::Int64, VmScalarType::Int64],
            vec![],
        );
        let navigation_layout = NavigationLayout {
            num_nav_slots: 1,
            last_slots: vec![NavSlotInfo {
                symbol_idx: Some(0),
                nav_slot: 0,
                value_idx: 0,
                domain: NavigationValueDomain::Primitive,
            }],
            ..Default::default()
        };
        let layout = RegisterLayout::builder(
            1,
            vec![
                AggregateLayout {
                    slot: Some(SlotInfo::int64(0)),
                    value_source: AggregateValueSource::Register { slot: 0 },
                    ..AggregateLayout::default()
                },
                AggregateLayout {
                    value_source: AggregateValueSource::Navigation(NavigationSource {
                        location: NavigationLocation::Last(0),
                        domain: NavigationValueDomain::Primitive,
                        default_value: None,
                    }),
                    ..AggregateLayout::default()
                },
            ],
        )
        .navigation_inputs(vec!["id".into()], vec![], Some(navigation_layout))
        .vm_tier(VmTier::Standard)
        .try_build()
        .unwrap();
        let base_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("__mr_symbol_a", DataType::Boolean, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&base_schema),
            vec![
                Arc::new(Int64Array::from(vec![41])),
                Arc::new(BooleanArray::from(vec![true])),
            ],
        )
        .unwrap();
        let normalized_pattern =
            NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
        let compiled = Arc::new(
            CompiledAutomaton::compile(&normalized_pattern, &["A".into()]).unwrap(),
        );
        let symbol = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let (batch, count_agg, _) = add_count_register_at(batch, Some(symbol), 0, 2);
        let (batch, last_agg, _) = add_nav_register_at(
            batch,
            "id",
            datafusion::functions_aggregate::first_last::last_value_udaf(),
            Some(symbol),
            1,
            2,
        );
        let schema = batch.schema();
        let source_expr = Arc::new(datafusion::physical_expr::expressions::Literal::new(
            ScalarValue::Boolean(Some(true)),
        ));
        let program = test_user_symbol_program(
            symbol,
            SymbolEvalMode::Incremental,
            Some(source_expr),
            None,
            vec![count(None)],
            Some(predicate_plan),
        );
        let programs = SymbolProgramTable::try_new(vec![program], layout).unwrap();
        let matcher = build_test_matcher(
            Arc::clone(&schema),
            normalized_pattern,
            Arc::clone(&compiled),
            &MatchRecognizeConfig::default(),
            move |input| {
                input.aggregate_programs = vec![count_agg, last_agg];
                input.symbols.symbol_programs = programs;
            },
        )
        .unwrap();
        LongVmHarness {
            schema,
            batch,
            compiled,
            matcher,
        }
    }

    fn single_row_engine<'a, 'state>(
        matcher: &'a PatternMatcher,
        input: &'a BatchCollection,
        state: &'state mut AggregateEngineState,
    ) -> AggregateEngine<'a, 'state> {
        AggregateEngine::new(
            matcher,
            matcher.program.base_variant(),
            input,
            &matcher.program.aggregate_hot_tables().columns,
            state,
            0,
            0,
            0,
            1,
        )
    }

    #[test]
    fn unsigned_dispatch_charges_only_visited_operations() {
        use crate::execution::matching::row_loop::direct_predicate::{
            BoundPredicate, evaluate_bound_predicate,
        };
        use crate::execution::matching::row_loop::row_data::ResolvedRowBindings;
        let LongVmHarness {
            schema,
            batch,
            matcher,
            ..
        } = fresh_state_predicate_test_helper();
        let input = BatchCollection::try_new(vec![batch], Arc::clone(&schema)).unwrap();
        let mut state = AggregateEngineState::default();
        let engine = single_row_engine(&matcher, &input, &mut state);
        let source_plan = predicate_test_helper::compile(
            (lit(7_u64) + lit(3_u64)).gt(lit(9_u64)),
            &[],
            vec![],
        );
        let predicate_plan = BoundPredicate::bind_direct_predicate(
            &schema,
            &RegisterLayout::default(),
            &[],
            &ResolvedRowBindings::default(),
            &source_plan,
        )
        .unwrap();
        let evaluation = evaluate_bound_predicate(
            &engine,
            &[0; 16],
            NavigationReadView::Empty,
            &predicate_plan,
        );
        assert_eq!(
            evaluation.result.unwrap(),
            crate::planning::predicate::VmTriBool::True
        );
        assert_eq!(evaluation.stats.visited_ops, 6);
    }

    #[test]
    fn arrow_row_preparation_preserves_navigation_and_global_decimal_indices() {
        use crate::execution::matching::program::contracts::SymbolProgramTable;
        use crate::execution::matching::row_loop::direct_predicate::evaluate_bound_predicate;
        use crate::execution::matching::{
            ExecutableIncrementalEvaluator, ExecutableSymbolEvaluator,
        };
        use crate::planning::predicate::VmTriBool;
        use datafusion::arrow::array::{Decimal128Array, Float32Array};
        let payload = 0x7fa1_2345_u32;
        let coefficient = (1_i128 << 76) + 42;
        let float_words = [
            Some(u64::from(payload)),
            None,
            Some(u64::from((-13.25_f32).to_bits())),
        ];
        let decimal_values = [None, Some(coefficient), Some(-coefficient)];
        let batch = RecordBatch::try_from_iter([
            (
                "float",
                Arc::new(Float32Array::from(vec![
                    Some(f32::from_bits(payload)),
                    None,
                    Some(-13.25_f32),
                ])) as ArrayRef,
            ),
            (
                "integer",
                Arc::new(Int64Array::from(vec![99; 3])) as ArrayRef,
            ),
            (
                "boolean",
                Arc::new(BooleanArray::from(vec![false; 3])) as ArrayRef,
            ),
            (
                "decimal",
                Arc::new(
                    Decimal128Array::from(decimal_values.to_vec())
                        .with_precision_and_scale(30, 2)
                        .unwrap(),
                ) as ArrayRef,
            ),
            (
                "__mr_symbol_a",
                Arc::new(BooleanArray::from(vec![true; 3])) as ArrayRef,
            ),
        ])
        .unwrap();
        let schema = batch.schema();
        let input = BatchCollection::try_new(vec![batch], Arc::clone(&schema)).unwrap();
        let pattern = NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
        let compiled =
            Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()]).unwrap());
        let symbol = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let navigation = NavigationLayout {
            num_nav_slots: 4,
            last_slots: vec![
                NavSlotInfo {
                    symbol_idx: Some(0),
                    nav_slot: 0,
                    value_idx: 0,
                    domain: NavigationValueDomain::Primitive,
                },
                NavSlotInfo {
                    symbol_idx: Some(0),
                    nav_slot: 2,
                    value_idx: 0,
                    domain: NavigationValueDomain::Decimal128,
                },
            ],
            ..Default::default()
        };
        let layout = RegisterLayout::builder(0, vec![])
            .row_inputs(
                vec![
                    "float".into(),
                    "integer".into(),
                    "boolean".into(),
                    "decimal".into(),
                ],
                vec![false; 4],
            )
            .navigation_inputs(
                vec!["float".into()],
                vec!["decimal".into()],
                Some(navigation),
            )
            .try_build()
            .unwrap();
        let decimal_ty = VmType::nullable(VmScalarType::Decimal128 {
            precision: 30,
            scale: 2,
        });
        let source_plan = predicate_test_helper::compile(
            col("decimal").gt(lit(ScalarValue::Decimal128(Some(0), 30, 2))),
            &[],
            vec![VmPredicateInputColumn::new(
                "decimal".into(),
                Some(decimal_ty),
                VmPredicateInputRole::RowValue,
            )],
        );
        let predicate = Arc::new(datafusion::physical_expr::expressions::Literal::new(
            ScalarValue::Boolean(Some(true)),
        )) as Arc<dyn datafusion::physical_expr::PhysicalExpr>;
        let programs = SymbolProgramTable::try_new(
            vec![test_user_symbol_program(
                symbol,
                SymbolEvalMode::Incremental,
                Some(predicate),
                None,
                vec![],
                Some(source_plan),
            )],
            layout,
        )
        .unwrap();
        let matcher = build_test_matcher(
            Arc::clone(&schema),
            pattern,
            compiled,
            &MatchRecognizeConfig::default(),
            move |program| program.symbols.symbol_programs = programs,
        )
        .unwrap();
        let program = matcher.symbol_programs()[symbol.index()].user().unwrap();
        let ExecutableSymbolEvaluator::Incremental(
            ExecutableIncrementalEvaluator::Direct { predicate, .. },
        ) = program.evaluator()
        else {
            panic!("row predicate must remain typed");
        };
        for bound in 0..3 {
            let mut input = BatchCollection::try_new(
                vec![input.batch(0).clone()],
                input.batch(0).schema(),
            )
            .unwrap();
            let memory = crate::execution::common::memory::new_unbounded_state_memory();
            let columns = if bound == 1 {
                vec![0]
            } else {
                matcher.bound_input_slots()
            };
            if bound != 0 {
                while !input
                    .bind_input_chunk(0, &columns, &memory, &mut |_| Ok(()))
                    .unwrap()
                {}
            }
            let mut state = AggregateEngineState::default();
            let mut engine = single_row_engine(&matcher, &input, &mut state);
            let arena = crate::execution::common::memory::new_unbounded_state_memory();
            let mut candidate = source_state(&matcher, &arena);
            for (row, expected_predicate) in
                [VmTriBool::Unknown, VmTriBool::True, VmTriBool::False]
                    .into_iter()
                    .enumerate()
            {
                engine
                    .update_row(row, 3, row as u32 + 1, &mut |_| Ok(()))
                    .unwrap();
                engine.bound_row = input.bound_row(0, row);
                execute_transition_vm_ops(
                    &mut engine,
                    &matcher,
                    &arena,
                    &mut candidate,
                    program,
                    &mut |_| Ok(()),
                )
                .unwrap();
                let layout = source_layout(&matcher);
                let stored = candidate.nav(&layout);
                assert_eq!(!matches!(stored.primitive(crate::execution::matching::row_loop::types::NavigationLookup::Last { nav_slot: 0 }), crate::execution::matching::row_loop::types::NavigationDatum::Value(_)), float_words[row].is_none());
                assert_eq!(!matches!(stored.decimal128(crate::execution::matching::row_loop::types::NavigationLookup::Last { nav_slot: 2 }), crate::execution::matching::row_loop::types::NavigationDatum::Value(_)), decimal_values[row].is_none());
                if let Some(word) = float_words[row] {
                    assert_eq!(last_word(stored, 0), word);
                }
                if let Some(value) = decimal_values[row] {
                    let words = (value as u64, (value >> 64) as u64);
                    assert_eq!(stored.decimal128(crate::execution::matching::row_loop::types::NavigationLookup::Last { nav_slot: 2 }), crate::execution::matching::row_loop::types::NavigationDatum::Value(words));
                    assert_eq!(engine.input_decimal(3).unwrap(), words);
                }
                let evaluated = evaluate_bound_predicate(
                    &engine,
                    candidate.registers(),
                    stored,
                    predicate,
                );
                assert_eq!(
                    evaluated.result.unwrap(),
                    expected_predicate,
                    "row{row}, bound={bound}"
                );
            }
            drop(candidate);
        }
    }

    fn last_word(view: NavigationReadView<'_>, nav_slot: usize) -> u64 {
        match view.primitive(
            crate::execution::matching::row_loop::types::NavigationLookup::Last {
                nav_slot,
            },
        ) {
            crate::execution::matching::row_loop::types::NavigationDatum::Value(word) => {
                word
            }
            _ => 0,
        }
    }

    fn source_layout(
        matcher: &PatternMatcher,
    ) -> Arc<crate::execution::matching::row_loop::types::PackedNavigationLayout> {
        let packed = matcher.program.vm_program().packed_navigation_layout();
        if packed.frame_words() == 0 {
            Arc::new(crate::execution::matching::row_loop::types::PackedNavigationLayout::try_new(&test_navigation_layout()).unwrap())
        } else {
            Arc::clone(packed)
        }
    }

    fn source_state(
        matcher: &PatternMatcher,
        memory: &datafusion::execution::memory_pool::MemoryReservation,
    ) -> ActiveThread {
        let mut state = ActiveThread::new(
            ActiveNFAState {
                state_id: matcher.automaton().nfa().start_state(),
                path: None,
                match_start_row: AbsoluteRow::ZERO,

                registers: matcher.runtime_vm_layout().initial_inline_registers(),
                deferred_history_fingerprint: 0,
            },
            None,
            None,
            None,
            None,
        );
        state
            .nav_mut(&source_layout(matcher), memory)
            .unwrap()
            .apply_update(
                crate::core::vm::NavigationUpdate {
                    kind: crate::core::vm::NavigationKind::Last,
                    storage_idx: 0,
                    value_idx: 0,
                    first_offset: 0,
                    domain: NavigationValueDomain::Primitive,
                },
                [7, 0],
                false,
            )
            .unwrap();
        state
    }

    fn assert_source_navigation(state: &ActiveThread, matcher: &PatternMatcher) {
        assert_eq!(last_word(state.nav(&source_layout(matcher)), 0), 7);
    }

    fn scan_session<'a, 'ctx>(
        test_case: &'a LongVmHarness,
        provider: &'a MultiBatchBoolColumns,
        input: &'a BatchCollection,
        ctx: &'ctx mut ScanContext,
    ) -> RowLoopSession<'a, 'ctx> {
        RowLoopSession {
            program: test_case.matcher.program.base_variant().as_ref(),
            source: ScanSource {
                provider,
                input_buffer: input,
            },
            range: ScanRange {
                row_idx: 0,
                total_rows: 1,
                candidate_end_row: 1,
                read_end_row: 1,
                global_row_offset: 0,
                absolute_partition_start: 0,
                has_virtual_row: false,
            },
            ctx,
            yield_policy: YieldPolicy::Disabled,
        }
    }

    fn scan_context(test_case: &LongVmHarness) -> ScanContext {
        let mut ctx = ScanContext::new(
            test_case.compiled.nfa().state_count(),
            test_case.compiled.num_symbols(),
            1,
        );
        ctx.partition.logical = Some(
            crate::execution::matching::row_loop::state::LogicalPartitionBinding {
                partition_id: MatchPartitionId::new(0),

                key: crate::execution::matching::shared_empty_partition_key().into(),
            },
        );
        ctx.bind_execution_identity(
            ExecutionPartitionId::new(0),
            test_case.matcher.program_id(),
        )
        .unwrap();
        ctx.install_active_variant(
            crate::execution::matching::row_loop::continuation::ActiveVariant::base(
                test_case.matcher.program.base_variant(),
            ),
        )
        .unwrap();
        ctx
    }

    #[allow(clippy::type_complexity)]
    fn candidate_signature(
        ctx: &ScanContext,
    ) -> (
        &'static str,
        Option<(
            u32,
            crate::nfa::AutomatonStateId,
            AbsoluteRow,
            AbsoluteRow,
            AbsoluteRow,
        )>,
    ) {
        (
            ctx.scan_state.resume.name(),
            ctx.scan_state.incumbent.map(|candidate| {
                (
                    candidate.best_match.path_end,
                    candidate.best_match.state_id,
                    candidate.best_match.row,
                    candidate.best_match.match_start_row,
                    candidate.end_row,
                )
            }),
        )
    }

    #[test]
    fn long_vm_update_program_reports_visited_ops_and_retries_disposable_successor() {
        let LongVmHarness {
            schema,
            batch,
            compiled,
            matcher,
        } = long_vm_harness(None, false);
        let input = BatchCollection::try_new(vec![batch], Arc::clone(&schema)).unwrap();
        let sym_id = SymbolId::try_new(1, compiled.id_to_symbol().len()).unwrap();
        let symbol_program = matcher.symbol_programs()[sym_id.index()].user().unwrap();
        let mut engine_state = AggregateEngineState::default();
        let mut engine = single_row_engine(&matcher, &input, &mut engine_state);
        engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();

        let pool: Arc<dyn datafusion::execution::memory_pool::MemoryPool> = Arc::new(
            datafusion::execution::memory_pool::GreedyMemoryPool::new(4096),
        );
        let memory =
            datafusion::execution::memory_pool::MemoryConsumer::new("VM cancellation")
                .register(&pool);
        let mut active = source_state(&matcher, &memory);
        let source_bytes = pool.reserved();
        assert!(source_bytes > 0);
        let mut baseline = active.clone_fork();
        let mut baseline_reports = Vec::new();
        execute_transition_vm_ops(
            &mut engine,
            &matcher,
            &memory,
            &mut baseline,
            symbol_program,
            &mut |units| {
                baseline_reports.push(units);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(baseline_reports, [64, 3, 1]);
        assert_eq!(last_word(baseline.nav(&source_layout(&matcher)), 0), 41_u64);
        let baseline_registers = baseline.inner.registers;
        assert_eq!(baseline_registers[0], 1);
        drop(baseline);
        assert_eq!(pool.reserved(), source_bytes);

        assert_source_navigation(&active, &matcher);

        let abort = AtomicBool::new(true);
        let mut accumulation_governor = WorkGovernor::default();
        accumulation_governor
            .bind_cancellation_policy(
                CancellationPolicy::try_from_configured(64, 0).unwrap(),
            )
            .unwrap();
        let mut accumulation_attempt = active.clone_fork();
        let mut accumulation_reports = Vec::new();
        let error = execute_transition_vm_ops(
            &mut engine,
            &matcher,
            &memory,
            &mut accumulation_attempt,
            symbol_program,
            &mut |units| {
                accumulation_reports.push(units);
                accumulation_governor
                    .record_completed(units, || abort.load(Ordering::SeqCst))
            },
        )
        .expect_err("the first accumulation batch must observe cancellation");
        assert!(error.to_string().contains("cancelled"), "{error}");
        assert_eq!(accumulation_reports, [64]);

        assert_eq!(
            accumulation_attempt.navigation_words().as_ptr(),
            active.navigation_words().as_ptr()
        );
        drop(accumulation_attempt);
        assert_eq!(pool.reserved(), source_bytes);

        assert_source_navigation(&active, &matcher);

        abort.store(false, Ordering::SeqCst);
        let mut retry = active.clone_fork();
        let mut retry_reports = Vec::new();
        execute_transition_vm_ops(
            &mut engine,
            &matcher,
            &memory,
            &mut retry,
            symbol_program,
            &mut |units| {
                retry_reports.push(units);
                accumulation_governor
                    .record_completed(units, || abort.load(Ordering::SeqCst))
            },
        )
        .unwrap();
        assert_eq!(retry_reports, [64, 3, 1]);
        assert_eq!(retry.inner.registers, baseline_registers);
        assert_eq!(last_word(retry.nav(&source_layout(&matcher)), 0), 41_u64);
        assert_eq!(accumulation_governor.progress_epoch_for_observation(), 132);
        assert_source_navigation(&active, &matcher);
        drop(retry);
        assert_eq!(pool.reserved(), source_bytes);
        drop(active);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn nullable_sum_checks_work_between_its_value_and_nonnull_count() {
        use super::{CoarseWorkCounter, execute_vm_accumulation};
        use crate::execution::matching::program::validated_vm::bind_test_update_program;
        use datafusion::common::DataFusionError;

        let test_case = long_vm_harness(None, false);
        let input =
            BatchCollection::try_new(vec![test_case.batch], test_case.schema).unwrap();
        let mut engine_state = AggregateEngineState::default();
        let mut engine = single_row_engine(&test_case.matcher, &input, &mut engine_state);
        engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();

        let layout = RegisterLayout::builder(
            3,
            vec![
                count_layout(),
                AggregateLayout {
                    slot: Some(SlotInfo::int64(1)),
                    value_source: AggregateValueSource::Register { slot: 1 },
                    nonnull_count_slot: Some(2),
                },
            ],
        )
        .row_inputs(vec!["id".into(), "value".into()], vec![false, false])
        .try_build()
        .unwrap();
        // The 64th completed visit is the SUM update. Its count must still be
        // untouched if the governor stops the disposable successor there.
        let mut writers = vec![count(Some(0)); 62];
        writers.push(RegisterWriter::Accumulate {
            aggregate: 1,
            input: 1,
            nullable: true,
        });
        let program = bind_test_update_program(&writers, &layout).unwrap();
        for stop in [true, false] {
            let mut regs = [0; 3];
            let mut work = CoarseWorkCounter::new();
            let mut reports = Vec::new();
            let mut report = |units| {
                reports.push(units);
                if stop {
                    Err(DataFusionError::Execution("stop after value".into()))
                } else {
                    Ok(())
                }
            };
            let updated = execute_vm_accumulation(
                &mut engine,
                &mut regs,
                &program.accumulation,
                &mut work,
                &mut report,
            );
            let result = work.finish_result(updated, &mut report);
            if stop {
                assert!(result.unwrap_err().to_string().contains("stop after value"));
                assert_eq!(reports, [64]);
                assert_eq!(regs, [0, 41, 0]);
            } else {
                result.unwrap();
                assert_eq!(reports, [64, 1]);
                assert_eq!(regs, [0, 41, 1]);
            }
        }
    }

    #[test]
    fn present_vm_families_execute_once_without_phantom_work() {
        let LongVmHarness {
            schema,
            batch,
            compiled,
            matcher,
        } = long_vm_harness(None, false);
        let input = BatchCollection::try_new(vec![batch], Arc::clone(&schema)).unwrap();
        let symbol = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let base_symbol_program =
            matcher.symbol_programs()[symbol.index()].user().unwrap();
        let mut engine_state = AggregateEngineState::default();
        let mut engine = single_row_engine(&matcher, &input, &mut engine_state);
        engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();

        for (label, writers, navigation, expected_register, expected_navigation) in [
            ("accumulation", vec![count(None)], false, 1, 7),
            ("navigation", vec![], true, 0, 41),
        ] {
            let mut symbol_program = base_symbol_program.clone();
            symbol_program.aggregate_state =
                bind_test_aggregate_state(writers, navigation);

            let memory = crate::execution::common::memory::new_unbounded_state_memory();
            let mut state = source_state(&matcher, &memory);
            let mut reports = Vec::new();
            execute_transition_vm_ops(
                &mut engine,
                &matcher,
                &memory,
                &mut state,
                &symbol_program,
                &mut |units| {
                    reports.push(units);
                    Ok(())
                },
            )
            .unwrap();

            assert_eq!(reports, [1], "{label}");
            assert_eq!(state.inner.registers[0], expected_register, "{label}");
            assert_eq!(
                last_word(state.nav(&source_layout(&matcher)), 0),
                expected_navigation,
                "{label}"
            );
            drop(state);
        }
    }

    #[test]
    fn nullable_writers_charge_their_own_guard_and_leave_navigation_independent() {
        let LongVmHarness {
            schema,
            batch,
            compiled,
            matcher,
        } = long_vm_harness(None, false);
        let input = BatchCollection::try_new(vec![batch], Arc::clone(&schema)).unwrap();
        let symbol = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let base_symbol_program =
            matcher.symbol_programs()[symbol.index()].user().unwrap();
        let mut engine_state = AggregateEngineState::default();
        let mut engine = single_row_engine(&matcher, &input, &mut engine_state);
        engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();

        for (label, writers, expected_reports, expected_register) in [
            (
                "null then unconditional",
                vec![count(Some(0)), count(None)],
                vec![2, 1],
                1,
            ),
            (
                "null then present",
                vec![count(Some(0)), count(Some(1))],
                vec![3, 1],
                1,
            ),
            ("only null", vec![count(Some(0))], vec![1, 1], 0),
        ] {
            let mut symbol_program = base_symbol_program.clone();
            symbol_program.aggregate_state = bind_test_aggregate_state(writers, true);
            let memory = crate::execution::common::memory::new_unbounded_state_memory();
            let mut state = source_state(&matcher, &memory);
            let mut reports = Vec::new();
            execute_transition_vm_ops(
                &mut engine,
                &matcher,
                &memory,
                &mut state,
                &symbol_program,
                &mut |units| {
                    reports.push(units);
                    Ok(())
                },
            )
            .unwrap();

            assert_eq!(reports, expected_reports, "{label}");
            assert_eq!(state.inner.registers[0], expected_register, "{label}");
            assert_eq!(
                last_word(state.nav(&source_layout(&matcher)), 0),
                41,
                "{label}"
            );
            drop(state);
        }
    }

    #[test]
    fn family_boundaries_stop_later_work_and_keep_operation_errors_primary() {
        let LongVmHarness {
            schema,
            batch,
            compiled,
            matcher,
        } = long_vm_harness(None, false);
        let input = BatchCollection::try_new(vec![batch], Arc::clone(&schema)).unwrap();
        let symbol = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let mut symbol_program = matcher.symbol_programs()[symbol.index()]
            .user()
            .unwrap()
            .clone();
        symbol_program.aggregate_state =
            bind_test_aggregate_state(vec![count(None)], true);
        let mut engine_state = AggregateEngineState::default();
        let mut engine = single_row_engine(&matcher, &input, &mut engine_state);
        engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();
        let memory = crate::execution::common::memory::new_unbounded_state_memory();

        for (stop_after, expected_navigation) in [(1, 7), (2, 41)] {
            let mut state = source_state(&matcher, &memory);
            let mut reports = Vec::new();
            let error = execute_transition_vm_ops(
                &mut engine,
                &matcher,
                &memory,
                &mut state,
                &symbol_program,
                &mut |units| {
                    reports.push(units);
                    if reports.len() == stop_after {
                        Err(datafusion::common::DataFusionError::Execution(
                            "VM family boundary failure".into(),
                        ))
                    } else {
                        Ok(())
                    }
                },
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("VM family boundary failure"),
                "{error}"
            );
            assert_eq!(reports, vec![1; stop_after]);
            assert_eq!(state.inner.registers[0], 1);
            assert_eq!(
                last_word(state.nav(&source_layout(&matcher)), 0),
                expected_navigation
            );
            drop(state);
        }

        let mut invalid_navigation = source_state(&matcher, &memory);
        let _shared = invalid_navigation.clone_fork();
        let denied_pool: Arc<dyn datafusion::execution::memory_pool::MemoryPool> =
            Arc::new(datafusion::execution::memory_pool::GreedyMemoryPool::new(0));
        let denied_memory =
            datafusion::execution::memory_pool::MemoryConsumer::new("denied navigation")
                .register(&denied_pool);
        invalid_navigation.navigation = None;
        let mut arbitration_reports = 0usize;
        let error = execute_transition_vm_ops(
            &mut engine,
            &matcher,
            &denied_memory,
            &mut invalid_navigation,
            &symbol_program,
            &mut |_| {
                arbitration_reports += 1;
                if arbitration_reports == 2 {
                    Err(datafusion::common::DataFusionError::Execution(
                        "same-boundary accounting failure".into(),
                    ))
                } else {
                    Ok(())
                }
            },
        )
        .expect_err("pool denial must fail the navigation store op");
        assert_eq!(arbitration_reports, 2);
        assert!(
            !error
                .to_string()
                .contains("same-boundary accounting failure")
        );
        assert!(matches!(
            error,
            datafusion::common::DataFusionError::ResourcesExhausted(_)
        ));
    }

    #[test]
    fn continuous_payload_updates_registers_and_packed_navigation_before_define() {
        check_continuous_payload::<true>();
        check_continuous_payload::<false>();
    }

    fn check_continuous_payload<const NO_NULLS: bool>() {
        use crate::execution::common::memory::new_unbounded_state_memory;
        use crate::execution::matching::row_loop::lane_scan::direct_payload::{
            DirectRow, direct_payload_work, evaluate_direct_payload,
        };
        let test_case = fresh_state_predicate_test_helper();
        let matcher = &test_case.matcher;
        let variant = matcher.program.base_variant();
        let lane = variant.lane_scan_program().expect("register and LAST lane");
        let symbol = variant.symbol_programs()[1].user().unwrap();
        assert!(direct_payload_work(symbol).is_some());
        let mut input =
            BatchCollection::try_new(vec![test_case.batch], test_case.schema).unwrap();
        let slots = matcher.bound_input_slots();
        let memory = new_unbounded_state_memory();
        assert!(
            input
                .bind_input_chunk(0, &slots, &memory, &mut |_| Ok(()))
                .unwrap()
        );
        let row = DirectRow {
            current: input.bound_row(0, 0),
            candidate_start: None,
            sequence: 1,
            match_number: 1,
        };
        let mut regs = [0; 1];
        let mut nav = [0; 2];
        assert_eq!(
            evaluate_direct_payload::<NO_NULLS>(
                lane, symbol, row, false, &mut regs, &mut nav
            )
            .unwrap(),
            Some(true)
        );
        assert_eq!(regs[0], 1);
        // `evaluate_direct_payload` applies state updates into the caller's scratch
        // buffers before checking DEFINE, so a rejected tentative edge still advances
        // scratch and the cursor must discard it rather than mutating the source frame.
        let mut scratch = (regs, nav);
        assert_eq!(
            evaluate_direct_payload::<NO_NULLS>(
                lane,
                symbol,
                row,
                false,
                &mut scratch.0,
                &mut scratch.1
            )
            .unwrap(),
            Some(false)
        );
        assert_eq!(scratch.0[0], 2);
        assert_eq!(
            evaluate_direct_payload::<NO_NULLS>(
                lane, symbol, row, true, &mut regs, &mut nav
            )
            .unwrap(),
            Some(true)
        );
        assert_eq!(regs[0], 2);
    }

    #[test]
    fn actual_matcher_predicate_observes_fresh_register_and_navigation_updates() {
        let test_case = fresh_state_predicate_test_helper();
        let input = BatchCollection::try_new(
            vec![test_case.batch.clone()],
            Arc::clone(&test_case.schema),
        )
        .unwrap();
        let provider = MultiBatchBoolColumns::with_offsets(
            vec![
                vec![BooleanArray::from(vec![false])],
                vec![BooleanArray::from(vec![true])],
            ],
            vec![],
            vec![],
            vec![1],
            vec![0],
        );
        let mut context = scan_context(&test_case);
        let step = test_case
            .matcher
            .start_candidate_scan(scan_session(
                &test_case,
                &provider,
                &input,
                &mut context,
            ))
            .unwrap();
        assert_eq!(step, ComputeStep::Complete);
        // The real typed DEFINE requires COUNT(A)=1 AND LAST(A.id)=41;
        // either stale source value rejects the only candidate.
        let winner = context
            .scan_state
            .incumbent
            .expect("updated values must accept A");
        assert_eq!(
            (winner.best_match.match_start_row, winner.best_match.row),
            (AbsoluteRow::ZERO, AbsoluteRow::new(1))
        );
        assert_eq!(context.scan_state.current_row, 1);
    }

    #[test]
    fn actual_decimal_avg_transition_skips_overflow_behind_runtime_false_guard() {
        use crate::core::RepetitionQuantifier;
        use crate::core::vm::{AggregateKind, SlotValueType};
        use crate::execution::matching::row_loop::direct_predicate::{
            BoundPredicate, VmError, evaluate_bound_predicate,
        };
        use datafusion::arrow::array::Decimal128Array;
        for (coefficient, decimal, overflow) in [
            (9 * 10_i128.pow(33), true, true),
            (-9 * 10_i128.pow(33), true, true),
            (7, true, false),
            (41, false, false),
        ] {
            let (values, function, slot, source, update_ops, scalar, literal) = if decimal
            {
                (
                    Arc::new(
                        Decimal128Array::from(vec![coefficient; 2])
                            .with_precision_and_scale(34, 0)
                            .unwrap(),
                    ) as ArrayRef,
                    datafusion::functions_aggregate::average::avg_udaf(),
                    SlotInfo::with_kind(
                        0,
                        SlotValueType::Decimal128,
                        0,
                        AggregateKind::Avg,
                    ),
                    AggregateValueSource::AvgDecimal128 {
                        sum_slot: 0,
                        count_slot: 2,
                        scale_factor: 10_000,
                    },
                    vec![RegisterWriter::Accumulate {
                        aggregate: 0,
                        input: 0,
                        nullable: false,
                    }],
                    VmScalarType::Decimal128 {
                        precision: 38,
                        scale: 4,
                    },
                    ScalarValue::Decimal128(Some(0), 38, 4),
                )
            } else {
                (
                    Arc::new(Int64Array::from(vec![41; 2])) as ArrayRef,
                    datafusion::functions_aggregate::count::count_udaf(),
                    SlotInfo::int64(0),
                    AggregateValueSource::Register { slot: 0 },
                    vec![count(None)],
                    VmScalarType::Int64,
                    ScalarValue::Int64(Some(0)),
                )
            };
            let layout = RegisterLayout::builder(
                if decimal { 3 } else { 1 },
                vec![AggregateLayout {
                    slot: Some(slot),
                    value_source: source,
                    ..Default::default()
                }],
            )
            .row_inputs(
                if decimal { vec!["id".into()] } else { vec![] },
                if decimal { vec![false] } else { vec![] },
            )
            .vm_tier(VmTier::Standard)
            .try_build()
            .unwrap();
            // The first row accepts. On row two the runtime guard rejects
            // without reading AVG, so its checked sum*10^4 overflow is never
            // materialized. The legal (34,0) inputs infer (38,4); their average
            // itself is representable. Demanded reads must still fail below.
            let predicate_plan = predicate_test_helper::compile(
                col("__mr_match_sequence_number")
                    .lt(lit(2_i64))
                    .and(col("__mr_managed_agg_0").not_eq(lit(literal))),
                &[scalar],
                vec![],
            );
            let test_case = managed_register_predicate_test_helper(
                Pattern::Repetition(
                    Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
                    RepetitionQuantifier::OneOrMore,
                ),
                values,
                function,
                layout.clone(),
                update_ops,
                predicate_plan,
            );
            if decimal {
                let symbol = test_case.matcher.program.base_variant().symbol_programs()
                    [1]
                .user()
                .unwrap();
                assert!(
                    super::super::lane_scan::direct_payload::direct_payload_work(symbol)
                        .is_some(),
                    "demand-driven Decimal AVG can use the direct payload"
                );
            }
            assert_eq!(
                test_case.schema.field(2).data_type(),
                &if decimal {
                    DataType::Decimal128(38, 4)
                } else {
                    DataType::Int64
                }
            );
            let input = BatchCollection::try_new(
                vec![test_case.batch.clone()],
                Arc::clone(&test_case.schema),
            )
            .unwrap();
            if overflow || !decimal {
                // Retain an earlier AND skip when the dispatcher returns an
                // error. Both numeric domains now use the same stack.
                let demanded = if decimal {
                    col("__mr_managed_agg_0")
                } else {
                    lit(ScalarValue::DurationNanosecond(Some(i64::MAX)))
                        + lit(ScalarValue::DurationNanosecond(Some(1)))
                };
                let source_plan = predicate_test_helper::compile(
                    lit(0_i64).is_null().and(lit(true)).or(demanded.is_null()),
                    &[scalar],
                    vec![],
                );
                let probe = BoundPredicate::bind_direct_predicate(
                    &test_case.schema,
                    &layout,
                    test_case.matcher.bound_state_cells(),
                    test_case.matcher.row_bindings(),
                    &source_plan,
                )
                .unwrap();

                let mut registers = [0; 16];
                if decimal {
                    // The checked two-row AVG state overflows only when read.
                    let sum = 2 * coefficient;
                    registers[..3].copy_from_slice(&[sum as u64, (sum >> 64) as u64, 2]);
                }
                let mut state = AggregateEngineState::default();
                let engine = single_row_engine(&test_case.matcher, &input, &mut state);
                let evaluation = evaluate_bound_predicate(
                    &engine,
                    &registers,
                    NavigationReadView::Empty,
                    &probe,
                );
                let error = evaluation.result.expect_err("the later work must fail");
                if decimal {
                    assert!(
                        error
                            .to_string()
                            .contains("Decimal128 overflow while materializing VM AVG"),
                        "{error}"
                    );
                } else {
                    assert!(matches!(error, VmError::Overflow), "{error}");
                }
                // Both Boolean guards are visited before the demanded failing read/arithmetic.
                assert_eq!(evaluation.stats.visited_ops, if decimal { 5 } else { 7 });
                assert_eq!(evaluation.stats.and_short_circuits, 1);
                assert_eq!(evaluation.stats.or_short_circuits, 0);
            }
            let provider = MultiBatchBoolColumns::with_offsets(
                vec![
                    vec![BooleanArray::from(vec![false; 2])],
                    vec![BooleanArray::from(vec![true; 2])],
                ],
                vec![],
                vec![],
                vec![2],
                vec![0],
            );
            let mut context = scan_context(&test_case);
            let mut session = scan_session(&test_case, &provider, &input, &mut context);
            session.range.total_rows = 2;
            session.range.read_end_row = 2;
            let result = test_case.matcher.start_candidate_scan(session);
            assert_eq!(result.unwrap(), ComputeStep::Complete);
            let winner = context
                .scan_state
                .incumbent
                .expect("row one must accept, row two must reject without reading AVG");
            assert_eq!(
                (winner.best_match.match_start_row, winner.best_match.row),
                (AbsoluteRow::ZERO, AbsoluteRow::new(1))
            );
        }
    }

    #[test]
    fn navigation_pass_cancellation_discards_successor_and_suppresses_predicate() {
        let predicate_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let predicate: Arc<dyn datafusion::physical_expr::PhysicalExpr> = Arc::new(
            CountingBoolExpr::returning(Arc::clone(&predicate_calls), true),
        );
        let mut test_case = long_vm_harness(Some(predicate), true);
        let abort = Arc::new(AtomicBool::new(false));
        test_case.matcher = test_case.matcher.with_abort_signal(Arc::clone(&abort));
        let input = BatchCollection::try_new(
            vec![test_case.batch.clone()],
            Arc::clone(&test_case.schema),
        )
        .unwrap();
        let provider = MultiBatchBoolColumns::with_offsets(
            vec![
                vec![BooleanArray::from(vec![false])],
                vec![BooleanArray::from(vec![true])],
            ],
            vec![],
            vec![],
            vec![1],
            vec![0],
        );
        let mut ctx = scan_context(&test_case);
        ctx.scan_state
            .governor
            .bind_cancellation_policy(
                CancellationPolicy::try_from_configured(1_000_000, 0).unwrap(),
            )
            .unwrap();
        let mut first = scan_session(&test_case, &provider, &input, &mut ctx);
        first.yield_policy = YieldPolicy::from_test_budget(1);
        let step = test_case.matcher.start_candidate_scan(first).unwrap();
        assert_eq!(step, ComputeStep::Yield);
        assert!(ctx.scan_state.resume.is_transitions());
        assert_eq!(predicate_calls.load(Ordering::SeqCst), 0);
        let source_words = {
            let Some(buffers) = &ctx.thread_store.buffers else {
                panic!("long VM test_case must select the standard tier");
            };
            assert_eq!(buffers.active.len(), 1);
            buffers.active[0].navigation_words().to_vec()
        };
        assert_eq!(ctx.thread_store.navigation_frame_count(), 0);
        // A? retains the source's empty-path acceptance and forks its A successor.

        ctx.scan_state
            .governor
            .set_work_until_cancel_poll_for_test(ACCUMULATION_VISITS + 1);
        let before_cancel_epoch =
            ctx.scan_state.governor.progress_epoch_for_observation();
        abort.store(true, Ordering::SeqCst);
        let error = test_case
            .matcher
            .resume_candidate_scan(scan_session(&test_case, &provider, &input, &mut ctx))
            .expect_err("navigation work must observe cancellation");
        assert!(error.to_string().contains("cancelled"), "{error}");
        assert_eq!(
            ctx.scan_state.governor.progress_epoch_for_observation()
                - before_cancel_epoch,
            (ACCUMULATION_VISITS + 1) as u64
        );
        assert_eq!(predicate_calls.load(Ordering::SeqCst), 0);
        assert!(ctx.scan_state.resume.is_transitions());
        assert_eq!(ctx.thread_store.navigation_frame_count(), 0);
        let Some(buffers) = &ctx.thread_store.buffers else {
            panic!("long VM test_case must retain the standard tier");
        };
        assert_eq!(buffers.active.len(), 1);
        assert_eq!(buffers.active[0].navigation_words(), source_words);

        abort.store(false, Ordering::SeqCst);
        let retry_step = test_case
            .matcher
            .resume_candidate_scan(scan_session(&test_case, &provider, &input, &mut ctx))
            .unwrap();
        assert_eq!(predicate_calls.load(Ordering::SeqCst), 1);

        // Reuse the immutable program/provider with a genuinely fresh context.
        predicate_calls.store(0, Ordering::SeqCst);
        let mut baseline_ctx = scan_context(&test_case);
        baseline_ctx
            .scan_state
            .governor
            .bind_cancellation_policy(
                CancellationPolicy::try_from_configured(1_000_000, 0).unwrap(),
            )
            .unwrap();
        let baseline_step = test_case
            .matcher
            .start_candidate_scan(scan_session(
                &test_case,
                &provider,
                &input,
                &mut baseline_ctx,
            ))
            .unwrap();

        assert_eq!(retry_step, baseline_step);
        assert_eq!(
            candidate_signature(&ctx),
            candidate_signature(&baseline_ctx)
        );
        assert_eq!(predicate_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn repeated_first_navigation_stores_preserve_shared_frame_without_cow() {
        use datafusion::arrow::array::Decimal128Array;

        let batch = RecordBatch::try_from_iter([
            (
                "value",
                Arc::new(Int64Array::from(vec![Some(10), Some(20)])) as ArrayRef,
            ),
            (
                "null_val",
                Arc::new(Int64Array::from(vec![None, Some(30)])) as ArrayRef,
            ),
            (
                "decimal",
                Arc::new(
                    Decimal128Array::from(vec![Some(100), Some(200)])
                        .with_precision_and_scale(18, 2)
                        .unwrap(),
                ) as ArrayRef,
            ),
            (
                "__mr_symbol_a",
                Arc::new(BooleanArray::from(vec![true, true])) as ArrayRef,
            ),
        ])
        .unwrap();
        let schema = batch.schema();
        let input = BatchCollection::try_new(vec![batch], Arc::clone(&schema)).unwrap();
        let pattern = NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
        let compiled =
            Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()]).unwrap());
        let symbol = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let navigation = NavigationLayout {
            num_nav_slots: 4,
            first_slots: vec![
                NavSlotInfo {
                    symbol_idx: Some(0),
                    nav_slot: 0,
                    value_idx: 0,
                    domain: NavigationValueDomain::Primitive,
                },
                NavSlotInfo {
                    symbol_idx: Some(0),
                    nav_slot: 1,
                    value_idx: 1,
                    domain: NavigationValueDomain::Primitive,
                },
                NavSlotInfo {
                    symbol_idx: Some(0),
                    nav_slot: 2,
                    value_idx: 0,
                    domain: NavigationValueDomain::Decimal128,
                },
            ],
            ..Default::default()
        };
        let layout = RegisterLayout::builder(0, vec![])
            .navigation_inputs(
                vec!["value".into(), "null_val".into()],
                vec!["decimal".into()],
                Some(navigation),
            )
            .try_build()
            .unwrap();
        let predicate = Arc::new(datafusion::physical_expr::expressions::Literal::new(
            ScalarValue::Boolean(Some(true)),
        )) as Arc<dyn datafusion::physical_expr::PhysicalExpr>;
        let programs = SymbolProgramTable::try_new(
            vec![test_user_symbol_program(
                symbol,
                SymbolEvalMode::Incremental,
                Some(predicate),
                None,
                vec![],
                None,
            )],
            layout,
        )
        .unwrap();
        let matcher = build_test_matcher(
            Arc::clone(&schema),
            pattern,
            compiled,
            &MatchRecognizeConfig::default(),
            move |program| program.symbols.symbol_programs = programs,
        )
        .unwrap();
        let program = matcher.symbol_programs()[symbol.index()].user().unwrap();
        let mut engine_state = AggregateEngineState::default();
        let mut engine = single_row_engine(&matcher, &input, &mut engine_state);
        let arena = crate::execution::common::memory::new_unbounded_state_memory();
        let mut parent = ActiveThread {
            navigation: None,
            register_spill: None,
            accumulators: None,
            inner: ActiveNFAState {
                state_id: matcher.automaton().nfa().start_state(),
                path: None,
                match_start_row: AbsoluteRow::ZERO,

                registers: matcher.runtime_vm_layout().initial_inline_registers(),
                deferred_history_fingerprint: 0,
            },
            position_tracking: None,
            labeled_position_tracking: None,
            primitive_values: None,
            is_consumed: false,
        };

        engine.update_row(0, 2, 1, &mut |_| Ok(())).unwrap();
        execute_transition_vm_ops(
            &mut engine,
            &matcher,
            &arena,
            &mut parent,
            program,
            &mut |_| Ok(()),
        )
        .unwrap();
        let initial_words = parent.navigation_words().as_ptr();

        let mut child = parent.clone_fork();
        assert_eq!(child.navigation_words().as_ptr(), initial_words);

        engine.update_row(1, 2, 2, &mut |_| Ok(())).unwrap();
        execute_transition_vm_ops(
            &mut engine,
            &matcher,
            &arena,
            &mut child,
            program,
            &mut |_| Ok(()),
        )
        .unwrap();

        assert_eq!(child.navigation_words().as_ptr(), initial_words);
        assert_eq!(parent.navigation_words().as_ptr(), initial_words);

        let stored = parent.nav(matcher.program.vm_program().packed_navigation_layout());
        assert_eq!(
            stored.primitive(
                crate::execution::matching::row_loop::types::NavigationLookup::First {
                    nav_slot: 0
                }
            ),
            crate::execution::matching::row_loop::types::NavigationDatum::Value(10)
        );
        assert!(stored.is_first_set(1));
        assert_eq!(
            stored.primitive(
                crate::execution::matching::row_loop::types::NavigationLookup::First {
                    nav_slot: 1
                }
            ),
            crate::execution::matching::row_loop::types::NavigationDatum::Null
        );
        assert_eq!(
            stored.decimal128(
                crate::execution::matching::row_loop::types::NavigationLookup::First {
                    nav_slot: 2
                }
            ),
            crate::execution::matching::row_loop::types::NavigationDatum::Value((100, 0))
        );

        let mut lazy = ActiveThread {
            navigation: None,
            register_spill: None,
            accumulators: None,
            inner: ActiveNFAState {
                state_id: matcher.automaton().nfa().start_state(),
                path: None,
                match_start_row: AbsoluteRow::ZERO,

                registers: matcher.runtime_vm_layout().initial_inline_registers(),
                deferred_history_fingerprint: 0,
            },
            position_tracking: None,
            labeled_position_tracking: None,
            primitive_values: None,
            is_consumed: false,
        };
        execute_transition_vm_ops(
            &mut engine,
            &matcher,
            &arena,
            &mut lazy,
            program,
            &mut |_| Ok(()),
        )
        .unwrap();
        assert!(!lazy.navigation_words().is_empty());

        drop(parent);
        drop(child);
    }

    #[test]
    fn navigation_only_transition_preserves_shared_register_spill_without_cow() {
        use crate::core::vm::MAX_INLINE_REGISTERS;
        use crate::execution::matching::row_loop::types::{
            AccountedCowSlice, SharedRegisterFrame,
        };
        use datafusion::common::DataFusionError;
        use datafusion::execution::memory_pool::{
            GreedyMemoryPool, MemoryConsumer, MemoryPool,
        };

        let LongVmHarness {
            schema,
            batch,
            compiled,
            matcher,
        } = long_vm_harness(None, false);
        let input = BatchCollection::try_new(vec![batch], schema).unwrap();
        let symbol = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let base_symbol_program =
            matcher.symbol_programs()[symbol.index()].user().unwrap();
        let mut nav_only_program = base_symbol_program.clone();
        nav_only_program.aggregate_state = bind_test_aggregate_state(vec![], true);
        assert!(nav_only_program.accumulation_program().ops().is_empty());
        assert!(!nav_only_program.navigation_program().ops().is_empty());

        let mut engine_state = AggregateEngineState::default();
        let mut engine = single_row_engine(&matcher, &input, &mut engine_state);
        engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();

        let nav_layout = source_layout(&matcher);
        let nav_bytes = nav_layout.frame_words() * size_of::<u64>();
        let spill_words = MAX_INLINE_REGISTERS + 4;
        let spill_bytes = spill_words * size_of::<u64>();
        assert!(2 * nav_bytes < spill_bytes);

        // Capacity fits the spilled register frame plus two navigation frames
        // (original and fork), leaving no headroom to detach `register_spill`.
        let pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(spill_bytes + 2 * nav_bytes));
        let memory =
            MemoryConsumer::new("navigation-only spilled registers").register(&pool);

        let initial_registers: Vec<u64> = (1..=spill_words as u64).collect();
        let spill = SharedRegisterFrame(
            AccountedCowSlice::try_from_slice(&initial_registers, &memory).unwrap(),
        );
        let mut original =
            source_state(&matcher, &memory).with_register_spill(Some(spill));
        assert_eq!(pool.reserved(), spill_bytes + nav_bytes);

        let mut fork = original.clone_fork();
        assert!(std::ptr::eq(
            fork.registers().as_ptr(),
            original.registers().as_ptr()
        ));
        assert!(std::ptr::eq(
            fork.navigation_words().as_ptr(),
            original.navigation_words().as_ptr()
        ));
        assert_eq!(pool.reserved(), spill_bytes + nav_bytes);

        // First navigation-only transition detaches only navigation and fills the pool.
        let mut reports = Vec::new();
        execute_transition_vm_ops(
            &mut engine,
            &matcher,
            &memory,
            &mut fork,
            &nav_only_program,
            &mut |units| {
                reports.push(units);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(reports, [1]);
        assert!(std::ptr::eq(
            fork.registers().as_ptr(),
            original.registers().as_ptr()
        ));
        assert_eq!(fork.registers(), initial_registers.as_slice());
        assert!(!std::ptr::eq(
            fork.navigation_words().as_ptr(),
            original.navigation_words().as_ptr()
        ));
        assert_source_navigation(&original, &matcher);
        assert_eq!(last_word(fork.nav(&nav_layout), 0), 41);
        assert_eq!(pool.reserved(), spill_bytes + 2 * nav_bytes);

        // With the pool completely full and `register_spill` still shared, another
        // navigation-only transition succeeds and charges zero extra memory.
        reports.clear();
        execute_transition_vm_ops(
            &mut engine,
            &matcher,
            &memory,
            &mut fork,
            &nav_only_program,
            &mut |units| {
                reports.push(units);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(reports, [1]);
        assert!(std::ptr::eq(
            fork.registers().as_ptr(),
            original.registers().as_ptr()
        ));
        assert_eq!(last_word(fork.nav(&nav_layout), 0), 41);
        assert_eq!(pool.reserved(), spill_bytes + 2 * nav_bytes);

        // An accumulation transition on the same full pool must still attempt COW
        // detachment and surface `ResourcesExhausted` without mutating state.
        let mut accum_program = base_symbol_program.clone();
        accum_program.aggregate_state =
            bind_test_aggregate_state(vec![count(None)], false);
        let err = execute_transition_vm_ops(
            &mut engine,
            &matcher,
            &memory,
            &mut fork,
            &accum_program,
            &mut |_| Ok(()),
        )
        .expect_err("accumulation on a shared spill frame must respect full pool");
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "{err}"
        );
        assert!(std::ptr::eq(
            fork.registers().as_ptr(),
            original.registers().as_ptr()
        ));
        assert_eq!(pool.reserved(), spill_bytes + 2 * nav_bytes);

        drop(fork);
        assert_eq!(pool.reserved(), spill_bytes + nav_bytes);
        drop(original);
        assert_eq!(pool.reserved(), 0);
    }
}
