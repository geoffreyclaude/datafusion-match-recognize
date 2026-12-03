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

//! Tests that input batch boundaries do not change matching results.
//!
//! The public stream may process an open SQL partition in several buffered heads.
//! These tests run the production matcher stream with explicit split points
//! and compare its results with an unsplit partition. They test resumption
//! without calling the row loop directly.

use crate::core::vm::NavigationSource;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::Context;

use datafusion::arrow::array::Int64Array;
use datafusion::arrow::datatypes::{DataType, Field, Schema, UInt32Type};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::Result;
use datafusion::functions_aggregate::count::count_udaf;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::aggregate::AggregateExprBuilder;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, IsNullExpr, Literal};
use datafusion::scalar::ScalarValue;
use futures::task::noop_waker_ref;

use crate::config::MatchRecognizeConfig;
use crate::core::vm::{
    AggregateLayout, AggregateValueSource, NavigationLayout, NavigationLocation,
    NavigationValueDomain, PrevBufferInfo, RegisterLayout, RegisterWriter, SlotInfo,
};
use crate::core::{
    AfterMatchSkip, AggregateId, EmptyMatchesMode, MatchMetadataColumn,
    MatchRecognizeOutputSpec, Pattern, RepetitionQuantifier, RowsPerMatch, Symbol,
    SymbolId, managed_aggregate_col_name,
};
use crate::execution::matching::CountingBoolExpr;
use crate::execution::matching::ResolvedInputColumn;
use crate::execution::matching::program::contracts::AggregateProgram;
use crate::execution::matching::{
    RowOutputHarness, test_symbol_programs_with_vm_for_automaton,
};
use crate::planning::AccumulatorInputMode;
use crate::planning::ManagedAggregateBackend;

use super::physical_segmentation_helper::*;

fn assert_actual_path_route(outcome: &ScheduleOutcome, expected: PathStorageRoute) {
    assert_eq!(outcome.route.path_storage, expected, "outcome={outcome:#?}");
    match expected {
        PathStorageRoute::Compact => {
            assert!(
                outcome.metrics.route_path_compact > 0,
                "compact path route was not observed: {outcome:#?}"
            );
            assert_eq!(
                outcome.metrics.route_path_ordinary, 0,
                "compact test_case unexpectedly used ordinary paths: {outcome:#?}"
            );
        }
        PathStorageRoute::ArenaForced | PathStorageRoute::ArenaRequired => {
            assert!(
                outcome.metrics.route_path_ordinary > 0,
                "ordinary path route was not observed: {outcome:#?}"
            );
            assert_eq!(
                outcome.metrics.route_path_compact, 0,
                "ordinary test_case unexpectedly used compact paths: {outcome:#?}"
            );
        }
    }
}

fn concat(names: &[&str]) -> Pattern {
    Pattern::Concat(names.iter().map(|name| named(name)).collect())
}

#[test]
fn closed_partitions_batch_within_one_match_aware_head() -> Result<()> {
    const ROWS_PER_PARTITION: u32 = 2;
    const ROWS: u32 = 31 * ROWS_PER_PARTITION;

    // The last key closes all matching partitions before EOF. Its row never
    // matches, so the final drain should add no output.
    let mut test_case = PhysicalSegmentationHarness::new(
        named("A"),
        &["A"],
        &[(0..=ROWS).map(|row| row < ROWS).collect()],
    )
    .with_partition_values((0..=ROWS).map(|row| row / ROWS_PER_PARTITION).collect())
    .with_yield_budget(1);
    test_case.config = MatchRecognizeConfig::default();
    test_case.output_flush_threshold = 16;
    test_case.output = RowOutputHarness::new(
        MatchRecognizeOutputSpec::new(
            vec![0, 1],
            vec![MatchMetadataColumn::MatchNumber],
            vec![],
        ),
        Arc::from([]),
        RowsPerMatch::OneRow,
    );
    let outcome = test_case.run_observing_input_waits(
        &PhysicalHeadSchedule::threshold_emit_all(vec![]),
        &mut |_, batches| {
            assert_eq!(
                batches
                    .iter()
                    .map(RecordBatch::num_rows)
                    .collect::<Vec<_>>(),
                [16, 16, 16, 14]
            );
            Ok(())
        },
    )?;
    let expected = (0..ROWS)
        .map(|row| {
            vec![
                ScalarValue::UInt32(Some(row / ROWS_PER_PARTITION)),
                ScalarValue::UInt32(Some(row + 1)),
                ScalarValue::Int64(Some(i64::from(row % ROWS_PER_PARTITION + 1))),
            ]
        })
        .collect::<Vec<_>>();
    assert_eq!(outcome.rows, expected);
    assert!(outcome.poll_facts.saw_resumable_pending);
    Ok(())
}

#[test]
fn nested_dictionary_partition_keys_survive_batch_and_head_boundaries() -> Result<()> {
    use datafusion::arrow::array::{
        Array, ArrayRef, DictionaryArray, Int32Array, ListArray, StringArray,
    };
    use datafusion::arrow::buffer::OffsetBuffer;
    use datafusion::arrow::datatypes::Int32Type;

    let dictionary = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![None, Some(0), Some(0)]),
        Arc::new(StringArray::from(vec![None::<&str>])),
    )?;
    let values: ArrayRef = Arc::new(ListArray::try_new(
        Arc::new(Field::new("item", dictionary.data_type().clone(), true)),
        OffsetBuffer::new(vec![0, 1, 2, 3].into()),
        Arc::new(dictionary),
        None,
    )?);
    let mut test_case =
        PhysicalSegmentationHarness::new(named("A"), &["A"], &[vec![true; 3]]);
    let mut fields = test_case.schema.fields().to_vec();
    fields[0] = Arc::new(Field::new("partition", values.data_type().clone(), false));
    test_case.schema = Arc::new(Schema::new(fields));
    let mut columns = test_case.input.columns().to_vec();
    columns[0] = values;
    test_case.input = RecordBatch::try_new(Arc::clone(&test_case.schema), columns)?;

    let oracle = test_case.run_oracle()?;
    assert_eq!(oracle.match_numbers(), vec![1, 2, 3]);
    let expected = oracle.rows;
    for budget in [0, 1] {
        test_case.yield_policy = crate::config::YieldPolicy::from_test_budget(budget);
        for schedule in [
            PhysicalHeadSchedule::threshold_emit_all(vec![2]),
            PhysicalHeadSchedule::final_only_batches(vec![2]),
        ] {
            assert_eq!(
                test_case.run(&schedule)?.rows,
                expected,
                "{budget}: {schedule:?}"
            );
        }
    }
    Ok(())
}

fn incremental_prev_case() -> PhysicalSegmentationHarness {
    const FIRST_SCORE: i64 = 10;
    let mut test_case = PhysicalSegmentationHarness::new(
        repeated("A", RepetitionQuantifier::OneOrMore),
        &["A"],
        &[vec![true; 4]],
    )
    .with_max_prev_offset(3);
    let managed_column_name = managed_aggregate_col_name(0);
    let mut fields = test_case.schema.fields().to_vec();
    fields.push(Arc::new(Field::new("score", DataType::Int64, false)));
    fields.push(Arc::new(Field::new(
        &managed_column_name,
        DataType::Int64,
        true,
    )));
    test_case.schema = Arc::new(Schema::new(fields));
    let schema = &test_case.schema;
    let mut columns = test_case.input.columns().to_vec();
    columns.push(Arc::new(Int64Array::from(vec![FIRST_SCORE, 20, 30, 40])));
    columns.push(Arc::new(Int64Array::from(vec![
        None;
        test_case.input.num_rows()
    ])));
    test_case.input = RecordBatch::try_new(Arc::clone(schema), columns).unwrap();

    let runtime_a = SymbolId::try_new(1, test_case.automaton.num_symbols()).unwrap();
    let managed_index = schema.index_of(&managed_column_name).unwrap();
    let physical_prev = Arc::new(
        AggregateExprBuilder::new(
            crate::functions::udaf::mr_prev_udaf(),
            vec![
                Arc::new(Column::new("score", schema.index_of("score").unwrap())),
                Arc::new(Literal::new(ScalarValue::Int64(Some(3)))),
                Arc::new(Literal::new(ScalarValue::Int64(None))),
                Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
                Arc::new(Column::new(
                    "__mr_symbol_a",
                    schema.index_of("__mr_symbol_a").unwrap(),
                )),
            ],
        )
        .schema(Arc::clone(schema))
        .alias("prev_3")
        .build()
        .unwrap(),
    );
    let aggregate_program = AggregateProgram::try_new(
        AggregateId::try_new(0, 1).unwrap(),
        physical_prev,
        "prev(score, 3)",
        ManagedAggregateBackend::Registers,
        AccumulatorInputMode::PreviousValue,
        false,
        ResolvedInputColumn::new_validated(managed_index),
        Some(runtime_a),
        schema,
    )
    .unwrap();

    let navigation_layout = NavigationLayout {
        num_prev_buffers: 1,
        prev_buffer_slots: vec![PrevBufferInfo {
            symbol_idx: Some(0),
            depth: 3,
            buffer_idx: 0,
            value_idx: 0,
            domain: NavigationValueDomain::Primitive,
        }],
        ..Default::default()
    };
    let nav_columns = vec!["score".to_owned()];
    let row_id = Arc::new(Column::new("row_id", schema.index_of("row_id").unwrap()));
    let prev = Arc::new(Column::new(&managed_column_name, managed_index));
    let before_depth = Arc::new(BinaryExpr::new(
        row_id.clone(),
        Operator::LtEq,
        Arc::new(Literal::new(ScalarValue::UInt32(Some(3)))),
    ));
    let near_start_null = Arc::new(BinaryExpr::new(
        before_depth,
        Operator::And,
        Arc::new(IsNullExpr::new(prev.clone())),
    ));
    let after_depth = Arc::new(BinaryExpr::new(
        row_id,
        Operator::Gt,
        Arc::new(Literal::new(ScalarValue::UInt32(Some(3)))),
    ));
    let resumed_history = Arc::new(BinaryExpr::new(
        prev,
        Operator::Eq,
        Arc::new(Literal::new(ScalarValue::Int64(Some(FIRST_SCORE)))),
    ));
    let predicate = Arc::new(BinaryExpr::new(
        near_start_null,
        Operator::Or,
        Arc::new(BinaryExpr::new(after_depth, Operator::And, resumed_history)),
    )) as Arc<dyn PhysicalExpr>;
    let symbol_programs = test_symbol_programs_with_vm_for_automaton(
        test_case.automaton.as_ref(),
        &[(runtime_a, predicate)],
        &[],
        vec![vec![]],
        RegisterLayout::builder(
            0,
            vec![AggregateLayout {
                value_source: AggregateValueSource::Navigation(NavigationSource {
                    location: NavigationLocation::PrevBuffer { index: 0, depth: 3 },
                    domain: NavigationValueDomain::Primitive,
                    default_value: None,
                }),
                ..AggregateLayout::default()
            }],
        )
        .navigation_inputs(nav_columns, vec![], Some(navigation_layout))
        .try_build()
        .expect("physical segmentation PREV layout must validate"),
    );

    test_case.aggregate_programs.push(aggregate_program);
    test_case.symbol_programs = Some(symbol_programs);
    test_case
}

fn with_managed_counts(
    mut test_case: PhysicalSegmentationHarness,
    backend: ManagedAggregateBackend,
    counted_symbols: &[&str],
    predicate_symbol: &str,
    predicate: impl FnOnce(&[Arc<dyn PhysicalExpr>]) -> Arc<dyn PhysicalExpr>,
) -> Result<PhysicalSegmentationHarness> {
    let first_count = test_case.schema.fields().len();
    let mut fields = test_case.schema.fields().to_vec();
    let mut columns = test_case.input.columns().to_vec();
    for index in 0..counted_symbols.len() {
        fields.push(Arc::new(Field::new(
            managed_aggregate_col_name(index),
            DataType::Int64,
            true,
        )));
        columns.push(Arc::new(Int64Array::from(vec![
            None;
            test_case.input.num_rows()
        ])));
    }
    test_case.schema = Arc::new(Schema::new(fields));
    test_case.input = RecordBatch::try_new(Arc::clone(&test_case.schema), columns)?;
    let symbol_id = |name| {
        test_case
            .automaton
            .symbols_iter()
            .find(|(_, symbol)| *symbol == name)
            .unwrap()
            .0
    };
    let mut updates = vec![Vec::new(); test_case.automaton.num_symbols() - 1];
    let mut layout = Vec::new();
    let mut count_columns = Vec::new();
    for (index, name) in counted_symbols.iter().enumerate() {
        let id = symbol_id(*name);
        let column_name = managed_aggregate_col_name(index);
        let expression = Arc::new(
            AggregateExprBuilder::new(
                count_udaf(),
                vec![Arc::new(Column::new("row_id", 1))],
            )
            .schema(Arc::clone(&test_case.schema))
            .alias(&column_name)
            .build()?,
        );
        test_case.aggregate_programs.push(AggregateProgram::try_new(
            AggregateId::try_new(index, counted_symbols.len()).unwrap(),
            expression,
            "count(row_id)",
            backend,
            AccumulatorInputMode::Batch,
            true,
            ResolvedInputColumn::new_validated(first_count + index),
            Some(id),
            test_case.schema.as_ref(),
        )?);
        layout.push(if backend == ManagedAggregateBackend::Registers {
            updates[id.index() - 1].push(RegisterWriter::Count {
                aggregate: index,
                input: None,
            });
            AggregateLayout {
                slot: Some(SlotInfo::int64(index)),
                value_source: AggregateValueSource::Register { slot: index },
                ..Default::default()
            }
        } else {
            AggregateLayout::default()
        });
        count_columns.push(Arc::new(Column::new(&column_name, first_count + index))
            as Arc<dyn PhysicalExpr>);
    }
    test_case.symbol_programs = Some(test_symbol_programs_with_vm_for_automaton(
        test_case.automaton.as_ref(),
        &[(symbol_id(predicate_symbol), predicate(&count_columns))],
        &[],
        updates,
        RegisterLayout::builder(
            if backend == ManagedAggregateBackend::Registers {
                counted_symbols.len()
            } else {
                0
            },
            layout,
        )
        .try_build()
        .expect("managed COUNT test_case layout must validate"),
    ));
    Ok(test_case.with_forced_generic_scan())
}

fn assert_count_backend(outcome: &ScheduleOutcome, backend: ManagedAggregateBackend) {
    assert_eq!(outcome.route.predicate, PredicateRoute::Incremental);
    assert!(outcome.metrics.route_scan_generic > 0, "{outcome:#?}");
    assert_eq!(outcome.metrics.route_scan_specialized, 0);
    assert!(
        outcome.metrics.route_evaluator_fallback > 0,
        "backend={backend:?}, {outcome:#?}"
    );
    assert_eq!(outcome.metrics.deferred_requests, 0);
    match backend {
        ManagedAggregateBackend::Registers => {
            assert_eq!(outcome.metrics.route_evaluator_accumulator, 0);
        }
        ManagedAggregateBackend::Accumulator => {
            assert!(
                outcome.metrics.route_evaluator_accumulator > 0,
                "backend={backend:?}, {outcome:#?}"
            );
        }
    }
}

fn count_at_most(count: &Arc<dyn PhysicalExpr>, limit: i64) -> Arc<dyn PhysicalExpr> {
    Arc::new(BinaryExpr::new(
        Arc::clone(count),
        Operator::LtEq,
        Arc::new(Literal::new(ScalarValue::Int64(Some(limit)))),
    ))
}

fn a_match_rows(matches: &[(u32, u32)], symbols: &[&str]) -> Vec<Vec<ScalarValue>> {
    matches
        .iter()
        .enumerate()
        .flat_map(|(index, &(start, len))| {
            (0..len).map(move |offset| {
                classified_row(
                    start + offset,
                    "A",
                    index as i64 + 1,
                    i64::from(offset) + 1,
                    symbols,
                )
            })
        })
        .collect()
}

#[test]
fn nullable_matches_finish_once_per_logical_partition() -> Result<()> {
    for (anchored, mode, budget, splits, empty_final) in [
        (false, EmptyMatchesMode::Show, 0, vec![2], false),
        (false, EmptyMatchesMode::Show, 1, vec![1, 2, 3], true),
        (false, EmptyMatchesMode::Omit, 0, vec![2], true),
        (false, EmptyMatchesMode::Omit, 1, vec![1, 2, 3], false),
        (true, EmptyMatchesMode::Show, 0, vec![2], true),
        (true, EmptyMatchesMode::Show, 1, vec![1, 2, 3], false),
        (true, EmptyMatchesMode::Omit, 0, vec![2], false),
        (true, EmptyMatchesMode::Omit, 1, vec![1, 2, 3], true),
    ] {
        let repeat = repeated(
            "A",
            if anchored {
                RepetitionQuantifier::ZeroOrMore
            } else {
                RepetitionQuantifier::AtMostOne
            },
        );
        let pattern = if anchored {
            Pattern::Concat(vec![repeat, Pattern::Symbol(Symbol::End)])
        } else {
            repeat
        };
        let mut test_case = PhysicalSegmentationHarness::new_with_options(
            pattern.clone(),
            &["A"],
            &[vec![true; 4]],
            (AfterMatchSkip::PastLastRow, None),
            RowsPerMatch::AllRows(mode.clone()),
            &[],
        )
        .with_partition_values(vec![1, 1, 2, 2])
        .with_yield_budget(budget);
        test_case.output.spec = MatchRecognizeOutputSpec::new(
            vec![0, 1],
            MatchMetadataColumn::public_output().to_vec(),
            vec!["A".into()],
        );
        let expected = (1..=2)
            .flat_map(|part| {
                (0..2)
                    .map(|offset| {
                        let mut row = classified_row(
                            (part - 1) * 2 + offset + 1,
                            "A",
                            if anchored { 1 } else { i64::from(offset + 1) },
                            if anchored { i64::from(offset + 1) } else { 1 },
                            &["A"],
                        );
                        row.insert(0, ScalarValue::UInt32(Some(part)));
                        row
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let schedule = PhysicalHeadSchedule::threshold_emit_all(splits);
        let actual = if empty_final {
            test_case.run_with_empty_final_head(&schedule)?
        } else {
            test_case.run(&schedule)?
        };
        assert_eq!(
            actual.rows, expected,
            "anchored={anchored},mode={mode:?},budget={budget},empty_final={empty_final}"
        );
    }
    Ok(())
}

#[test]
fn unbounded_patterns_preserve_literal_results_at_exposing_splits() -> Result<()> {
    let symbols = &["A", "B", "C"];
    let plus = || repeated("A", RepetitionQuantifier::OneOrMore);
    let empty = |id, number| {
        let mut row = vec![
            ScalarValue::UInt32(id),
            ScalarValue::Utf8(None),
            ScalarValue::Int64(Some(number)),
            ScalarValue::Int64(Some(1)),
            ScalarValue::Boolean(Some(false)),
        ];
        row.extend(std::iter::repeat_n(ScalarValue::Boolean(Some(false)), 3));
        row
    };
    let mut star_rows = a_match_rows(&[(1, 2)], symbols);
    star_rows.push(empty(Some(3), 2));
    star_rows.push(classified_row(4, "A", 3, 1, symbols));
    for (pattern, input, splits, expected) in [
        (
            plus(),
            vec!["A", "AB", "A", "B", "A"],
            vec![2],
            a_match_rows(&[(1, 3), (5, 1)], symbols),
        ),
        (
            repeated("A", RepetitionQuantifier::ZeroOrMore),
            vec!["A", "A", "", "A"],
            vec![2, 3],
            star_rows,
        ),
        (
            repeated("A", RepetitionQuantifier::AtLeast(2)),
            vec!["A", "A", "B", "A", "A"],
            vec![1, 4],
            a_match_rows(&[(1, 2), (4, 2)], symbols),
        ),
        (
            Pattern::Concat(vec![plus(), named("B")]),
            vec!["A", "AB", "A", "B", "B"],
            vec![2],
            vec![
                classified_row(1, "A", 1, 1, symbols),
                classified_row(2, "A", 1, 2, symbols),
                classified_row(3, "A", 1, 3, symbols),
                classified_row(4, "B", 1, 4, symbols),
            ],
        ),
        (
            Pattern::Concat(vec![
                Pattern::Repetition(
                    Box::new(Pattern::Alternation(vec![named("A"), named("B")])),
                    RepetitionQuantifier::OneOrMore,
                ),
                named("C"),
            ]),
            vec!["AB", "A", "BC", "C", ""],
            vec![3],
            vec![
                classified_row(1, "A", 1, 1, symbols),
                classified_row(2, "A", 1, 2, symbols),
                classified_row(3, "B", 1, 3, symbols),
                classified_row(4, "C", 1, 4, symbols),
            ],
        ),
        (
            Pattern::Alternation(vec![named("A"), plus()]),
            vec!["A", "A", "B", "A"],
            vec![1],
            a_match_rows(&[(1, 1), (2, 1), (4, 1)], symbols),
        ),
        (
            Pattern::Alternation(vec![plus(), named("A")]),
            vec!["A", "A", "B", "A"],
            vec![1],
            a_match_rows(&[(1, 2), (4, 1)], symbols),
        ),
    ] {
        let test_case = PhysicalSegmentationHarness::new(
            pattern,
            symbols,
            &static_columns(symbols, &input),
        )
        .with_yield_budget(1);
        let actual = test_case.run_with_empty_final_head(
            &PhysicalHeadSchedule::threshold_emit_all(splits),
        )?;
        assert_eq!(
            actual.rows, expected,
            "pattern={:?}",
            test_case.normalized_pattern
        );
        assert_eq!(actual.route.predicate, PredicateRoute::StaticBooleanColumns);
    }
    Ok(())
}

#[test]
fn omitted_physical_empty_match_keeps_numbering_across_a_head() -> Result<()> {
    let test_case = PhysicalSegmentationHarness::new_with_options(
        repeated("A", RepetitionQuantifier::ZeroOrMore),
        &["A"],
        &[vec![true, true, false, true]],
        (AfterMatchSkip::PastLastRow, None),
        RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
        &[],
    )
    .with_yield_budget(1);
    let actual = test_case.run_with_empty_final_head(
        &PhysicalHeadSchedule::threshold_emit_all(vec![2, 3]),
    )?;
    assert_eq!(
        actual.rows,
        vec![
            classified_row(1, "A", 1, 1, &["A"]),
            classified_row(2, "A", 1, 2, &["A"]),
            classified_row(4, "A", 3, 1, &["A"])
        ]
    );
    Ok(())
}

#[test]
fn unbounded_managed_counts_resume_and_reset_at_selected_boundaries() -> Result<()> {
    use ManagedAggregateBackend::{Accumulator, Registers};
    for (backend, short_branch, skip, splits, matches, empty_final) in [
        (
            Registers,
            false,
            AfterMatchSkip::PastLastRow,
            vec![2, 4],
            vec![(1, 3), (4, 2)],
            true,
        ),
        (
            Accumulator,
            false,
            AfterMatchSkip::ToNextRow,
            vec![1, 3],
            vec![(1, 3), (2, 3), (3, 3), (4, 2), (5, 1)],
            false,
        ),
        (
            Registers,
            true,
            AfterMatchSkip::PastLastRow,
            vec![1],
            vec![(1, 3), (4, 2)],
            false,
        ),
        (
            Accumulator,
            true,
            AfterMatchSkip::PastLastRow,
            vec![3],
            vec![(1, 3), (4, 2)],
            false,
        ),
    ] {
        let plus = repeated("A", RepetitionQuantifier::OneOrMore);
        let pattern = if short_branch {
            Pattern::Alternation(vec![plus, named("A")])
        } else {
            plus
        };
        let test_case = PhysicalSegmentationHarness::new_with_options(
            pattern,
            &["A"],
            &[vec![true; 5]],
            (skip, None),
            // This driver exposes selected path rows before outer one-row reduction.
            RowsPerMatch::AllRows(EmptyMatchesMode::Show),
            &[],
        )
        .with_yield_budget(1);
        let test_case = with_managed_counts(test_case, backend, &["A"], "A", |counts| {
            count_at_most(&counts[0], 3)
        })?;
        let schedule = PhysicalHeadSchedule::threshold_emit_all(splits);
        let actual = if empty_final {
            test_case.run_with_empty_final_head(&schedule)?
        } else {
            test_case.run(&schedule)?
        };
        assert_eq!(
            actual.rows,
            a_match_rows(&matches, &["A"]),
            "backend={backend:?}, short_branch={short_branch}"
        );
        assert_count_backend(&actual, backend);
        assert!(actual.poll_facts.saw_resumable_pending);
    }
    Ok(())
}

#[test]
fn bounded_managed_alternation_resumes_incumbents_and_restarts() -> Result<()> {
    use ManagedAggregateBackend::{Accumulator, Registers};
    for (long_first, limit, next_row, backend, splits, matches) in [
        (true, 4, false, Registers, vec![2], vec![(1, 4), (5, 2)]),
        (
            true,
            4,
            true,
            Accumulator,
            vec![3],
            vec![(1, 4), (2, 4), (3, 4), (4, 2), (5, 2)],
        ),
        (
            true,
            3,
            false,
            Accumulator,
            vec![3],
            vec![(1, 2), (3, 2), (5, 2)],
        ),
        (
            true,
            3,
            true,
            Registers,
            vec![3, 5],
            vec![(1, 2), (2, 2), (3, 2), (4, 2), (5, 2)],
        ),
        (
            false,
            4,
            false,
            Registers,
            vec![2],
            vec![(1, 2), (3, 2), (5, 2)],
        ),
        (
            false,
            4,
            true,
            Accumulator,
            vec![3, 5],
            vec![(1, 2), (2, 2), (3, 2), (4, 2), (5, 2)],
        ),
    ] {
        let branches = if long_first {
            vec![concat(&["A", "A", "A", "A"]), concat(&["A", "A"])]
        } else {
            vec![concat(&["A", "A"]), concat(&["A", "A", "A", "A"])]
        };
        let test_case = PhysicalSegmentationHarness::new_with_skip(
            Pattern::Alternation(branches),
            &["A"],
            &[vec![true; 6]],
            (
                if next_row {
                    AfterMatchSkip::ToNextRow
                } else {
                    AfterMatchSkip::PastLastRow
                },
                None,
            ),
        )
        .with_yield_budget(1);
        let test_case = with_managed_counts(test_case, backend, &["A"], "A", |counts| {
            count_at_most(&counts[0], limit)
        })?;
        let actual = test_case.run_with_empty_final_head(
            &PhysicalHeadSchedule::threshold_emit_all(splits),
        )?;
        assert_eq!(
            actual.rows,
            a_match_rows(&matches, &["A"]),
            "long_first={long_first}, limit={limit}, next_row={next_row}, backend={backend:?}"
        );
        assert_count_backend(&actual, backend);
        assert_eq!(actual.metrics.matches_emitted, matches.len());
        assert!(actual.poll_facts.saw_resumable_pending);
    }
    Ok(())
}

#[test]
fn bounded_managed_alternation_keeps_qualified_branch_histories() -> Result<()> {
    let expected = vec![
        classified_row(1, "B", 1, 1, &["A", "B", "C"]),
        classified_row(2, "A", 1, 2, &["A", "B", "C"]),
        classified_row(3, "C", 1, 3, &["A", "B", "C"]),
    ];
    for long_first in [false, true] {
        for backend in [
            ManagedAggregateBackend::Registers,
            ManagedAggregateBackend::Accumulator,
        ] {
            {
                let branches = if long_first {
                    vec![concat(&["A", "A", "A", "C"]), concat(&["B", "A", "C"])]
                } else {
                    vec![concat(&["B", "A", "C"]), concat(&["A", "A", "A", "C"])]
                };
                let test_case = PhysicalSegmentationHarness::new(
                    Pattern::Alternation(branches),
                    &["A", "B", "C"],
                    &static_columns(&["A", "B", "C"], &["AB", "A", "AC", "C"]),
                )
                .with_yield_budget(1);
                let test_case = with_managed_counts(
                    test_case,
                    backend,
                    &["A", "B"],
                    "C",
                    |counts| {
                        let one: Arc<dyn PhysicalExpr> =
                            Arc::new(Literal::new(ScalarValue::Int64(Some(1))));
                        let a_one = Arc::new(BinaryExpr::new(
                            counts[0].clone(),
                            Operator::Eq,
                            one.clone(),
                        ));
                        let b_one = Arc::new(BinaryExpr::new(
                            counts[1].clone(),
                            Operator::Eq,
                            one,
                        ));
                        Arc::new(BinaryExpr::new(
                            Arc::new(Column::new("__mr_symbol_c", 4)),
                            Operator::And,
                            Arc::new(BinaryExpr::new(a_one, Operator::And, b_one)),
                        ))
                    },
                )?;
                // The B-A-C incumbent accepts at row 3; the competing
                // A-A-A-C path must retain its own counts and reject at row 4.
                {
                    let schedule = PhysicalHeadSchedule::threshold_emit_all(vec![2, 3]);
                    let actual = test_case.run(&schedule)?;
                    assert_eq!(
                        actual.rows, expected,
                        "long_first={long_first}, backend={backend:?}, {actual:#?}"
                    );
                    assert_count_backend(&actual, backend);
                    assert_eq!(actual.metrics.matches_emitted, 1);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn bounded_managed_alternation_resets_at_partition_boundary() -> Result<()> {
    let expected = [
        (1, 1, 1),
        (2, 1, 2),
        (2, 2, 1),
        (3, 2, 2),
        (4, 1, 1),
        (5, 1, 2),
        (5, 2, 1),
        (6, 2, 2),
    ]
    .into_iter()
    .map(|(row, match_no, sequence)| classified_row(row, "A", match_no, sequence, &["A"]))
    .collect::<Vec<_>>();
    for backend in [
        ManagedAggregateBackend::Registers,
        ManagedAggregateBackend::Accumulator,
    ] {
        {
            let test_case = PhysicalSegmentationHarness::new_with_skip(
                Pattern::Alternation(vec![
                    concat(&["A", "A", "A", "A"]),
                    concat(&["A", "A"]),
                ]),
                &["A"],
                &[vec![true; 6]],
                (AfterMatchSkip::ToNextRow, None),
            )
            .with_partition_values(vec![1, 1, 1, 2, 2, 2])
            .with_yield_budget(1);
            let test_case =
                with_managed_counts(test_case, backend, &["A"], "A", |counts| {
                    count_at_most(&counts[0], 3)
                })?;
            // Head 2 leaves a two-row incumbent and the preferred four-row
            // branch live in key 1. The new key must close that branch, retain
            // overlapping old-key output, and start its own count and numbering.
            {
                let schedule = PhysicalHeadSchedule::threshold_emit_all(vec![2, 3, 5]);
                let actual = test_case.run_with_empty_final_head(&schedule)?;
                assert_eq!(actual.rows, expected, "backend={backend:?}, {actual:#?}");
                assert_count_backend(&actual, backend);
                assert_eq!(actual.metrics.matches_emitted, 4);

                assert!(actual.poll_facts.saw_resumable_pending);
            }
        }
    }
    Ok(())
}

fn with_lane_program(
    mut test_case: PhysicalSegmentationHarness,
) -> PhysicalSegmentationHarness {
    test_case.symbol_programs = Some(test_symbol_programs_with_vm_for_automaton(
        test_case.automaton.as_ref(),
        &[],
        &[],
        vec![Vec::new(); test_case.automaton.num_symbols().saturating_sub(1)],
        RegisterLayout::empty_compact(test_case.aggregate_programs.len()),
    ));
    test_case
}

#[test]
fn overlapping_static_symbols_match_generic_across_short_inputs() -> Result<()> {
    let repeat = |pattern, quantifier| Pattern::Repetition(Box::new(pattern), quantifier);
    let patterns = [
        Pattern::Concat(vec![
            Pattern::Alternation(vec![named("A"), concat(&["A", "B"])]),
            repeat(named("B"), RepetitionQuantifier::ZeroOrMore),
        ]),
        Pattern::Concat(vec![
            repeat(named("A"), RepetitionQuantifier::OneOrMore),
            named("B"),
        ]),
        Pattern::Concat(vec![
            Pattern::Alternation(vec![
                Pattern::Exclude(Symbol::Named("A".into())),
                named("B"),
            ]),
            repeat(named("A"), RepetitionQuantifier::AtMostOne),
        ]),
    ];
    for pattern in patterns {
        let mut specialized_scans = 0;
        // Each row can satisfy neither symbol, either symbol, or both.
        for bits in 0..64 {
            let values = (0..2)
                .map(|symbol| {
                    (0..3)
                        .map(|row| bits & (1 << (2 * row + symbol)) != 0)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            for skip in [AfterMatchSkip::PastLastRow, AfterMatchSkip::ToNextRow] {
                let mut test_case =
                    with_lane_program(PhysicalSegmentationHarness::new_with_skip(
                        pattern.clone(),
                        &["A", "B"],
                        &values,
                        (skip.clone(), None),
                    ));
                test_case.force_generic_scan = true;
                test_case.yield_policy = crate::config::YieldPolicy::Disabled;
                let expected = test_case.run_oracle()?.rows;
                test_case.force_generic_scan = false;
                let actual = test_case.run_oracle()?;
                assert_eq!(
                    actual.rows, expected,
                    "{pattern:?},bits={bits},skip={skip:?}"
                );
                specialized_scans += actual.metrics.route_scan_specialized;
                // Keep all64overlap assignments;exercise physical/yield boundaries
                // on three distinct assignments instead of multiplying every axis.
                if [0b111111, 0b100101, 0b110110].contains(&bits) {
                    test_case.yield_policy =
                        crate::config::YieldPolicy::from_test_budget(1);
                    let actual = test_case
                        .run(&PhysicalHeadSchedule::threshold_emit_all(vec![1, 2]))?;
                    assert_eq!(
                        actual.rows, expected,
                        "split {pattern:?},bits={bits},skip={skip:?}"
                    );
                    specialized_scans += actual.metrics.route_scan_specialized;
                }
            }
        }
        assert!(
            specialized_scans > 0,
            "each eligible pattern must actually execute Lane:{pattern:?}"
        );
    }
    Ok(())
}

#[test]
fn static_routes_preserve_literal_paths_at_selected_boundaries() -> Result<()> {
    for (pattern, symbols, input, expected) in [
        (
            concat(&["A", "B"]),
            vec!["A", "B"],
            vec!["A", "B", "A", "B"],
            vec![
                (1, "A", 1, 1),
                (2, "B", 1, 2),
                (3, "A", 2, 1),
                (4, "B", 2, 2),
            ],
        ),
        (
            repeated("A", RepetitionQuantifier::OneOrMore),
            vec!["A"],
            vec!["A"; 4],
            vec![
                (1, "A", 1, 1),
                (2, "A", 1, 2),
                (3, "A", 1, 3),
                (4, "A", 1, 4),
            ],
        ),
    ] {
        let test_case = || {
            PhysicalSegmentationHarness::new(
                pattern.clone(),
                &symbols,
                &static_columns(&symbols, &input),
            )
        };
        let expected = expected
            .into_iter()
            .map(|(id, symbol, number, sequence)| {
                classified_row(id, symbol, number, sequence, &symbols)
            })
            .collect::<Vec<_>>();
        // A+ has a compact representation;literal AB requires the arena.
        let compact_eligible = symbols.len() == 1;
        for compact in [false, true] {
            if compact && !compact_eligible {
                continue;
            }
            let base = if compact {
                test_case().with_compact_paths()
            } else {
                test_case()
            };
            let outcome =
                base.run(&PhysicalHeadSchedule::threshold_emit_all(vec![1, 3]))?;
            assert_eq!(outcome.rows, expected);
            assert_actual_path_route(
                &outcome,
                if compact {
                    PathStorageRoute::Compact
                } else if compact_eligible {
                    PathStorageRoute::ArenaForced
                } else {
                    PathStorageRoute::ArenaRequired
                },
            );
        }
        for generic in [false, true] {
            let mut base = with_lane_program(test_case()).with_yield_budget(1);
            base.force_generic_scan = generic;
            let outcome =
                base.run(&PhysicalHeadSchedule::threshold_emit_all(vec![1, 3]))?;
            assert_eq!(outcome.rows, expected);
            assert_eq!(outcome.metrics.route_scan_specialized > 0, !generic);
            assert_eq!(outcome.metrics.route_scan_generic > 0, generic);
            assert!(outcome.poll_facts.saw_resumable_pending);
        }
        let final_only =
            test_case().run(&PhysicalHeadSchedule::final_only_batches(vec![1, 2, 3]))?;
        assert_eq!(final_only.rows, expected);
        assert_eq!(final_only.route.flush, HeadFlushPolicy::FinalOnly);
    }
    Ok(())
}

#[test]
fn incomplete_tail_waits_before_starting_candidates() -> Result<()> {
    for (num_rows, splits, expected_transitions, generic, budget) in [
        (6, vec![], 12, false, 0),
        (6, vec![], 12, true, 1),
        (10, vec![6], 28, false, 1),
        (10, vec![6], 28, true, 0),
    ] {
        let expected_rows = (0..num_rows - 3)
            .flat_map(|start| {
                (0..4).map(move |offset| {
                    classified_row(
                        (start + offset + 1) as u32,
                        "A",
                        (start + 1) as i64,
                        (offset + 1) as i64,
                        &["A"],
                    )
                })
            })
            .collect::<Vec<_>>();
        let mut test_case =
            with_lane_program(PhysicalSegmentationHarness::new_with_skip(
                concat(&["A", "A", "A", "A"]),
                &["A"],
                &[vec![true; num_rows]],
                (AfterMatchSkip::ToNextRow, None),
            ))
            .with_yield_budget(budget);
        test_case.force_generic_scan = generic;
        let schedule = PhysicalHeadSchedule::threshold_emit_all(splits.clone());
        // The last batch is processed while its partition is open.
        // EOF then closes it without supplying another physical row.
        let outcome = test_case.run_with_empty_final_head(&schedule)?;
        let label = format!("rows={num_rows}, generic={generic}, budget={budget}");
        assert_eq!(outcome.rows, expected_rows, "{label}");
        assert_eq!(
            outcome.metrics.accepted_edges, expected_transitions,
            "an impossible open tail must not consume transitions: {label}"
        );
        assert_eq!(outcome.metrics.route_scan_generic > 0, generic, "{label}");
        assert_eq!(
            outcome.metrics.route_scan_specialized > 0,
            !generic,
            "{label}"
        );
    }
    Ok(())
}

#[test]
fn incomplete_tail_preserves_unmatched_rows_in_short_keyed_partition() -> Result<()> {
    let mut expected_rows = (0..3)
        .flat_map(|start| {
            (0..4).map(move |offset| {
                classified_row(
                    start + offset + 1,
                    "A",
                    (start + 1) as i64,
                    (offset + 1) as i64,
                    &["A"],
                )
            })
        })
        .collect::<Vec<_>>();
    expected_rows.extend([7, 8].map(|id| {
        vec![
            ScalarValue::UInt32(Some(id)),
            ScalarValue::Utf8(None),
            ScalarValue::Int64(None),
            ScalarValue::Int64(None),
            ScalarValue::Boolean(Some(false)),
            ScalarValue::Boolean(Some(false)),
        ]
    }));
    for (generic, budget, splits) in [
        (false, 0, vec![]),
        (true, 0, vec![]),
        (false, 1, vec![6]),
        (true, 1, vec![6]),
    ] {
        let mut test_case =
            with_lane_program(PhysicalSegmentationHarness::new_with_options(
                concat(&["A", "A", "A", "A"]),
                &["A"],
                &[vec![true; 8]],
                (AfterMatchSkip::ToNextRow, None),
                RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched),
                &[],
            ))
            .with_partition_values(vec![1, 1, 1, 1, 1, 1, 2, 2])
            .with_yield_budget(budget);
        test_case.force_generic_scan = generic;
        let schedule = PhysicalHeadSchedule::threshold_emit_all(splits);
        let outcome = test_case.run_with_empty_final_head(&schedule)?;
        assert_eq!(
            outcome.rows, expected_rows,
            "{generic}, {budget}, {schedule:?}"
        );
        assert_eq!(outcome.metrics.accepted_edges, 12);
    }
    Ok(())
}

fn classified_matches(
    matches: &[Vec<(u32, &str)>],
    symbols: &[&str],
) -> Vec<Vec<ScalarValue>> {
    matches
        .iter()
        .enumerate()
        .flat_map(|(number, path)| {
            path.iter()
                .enumerate()
                .map(move |(sequence, &(id, symbol))| {
                    classified_row(
                        id,
                        symbol,
                        (number + 1) as i64,
                        (sequence + 1) as i64,
                        symbols,
                    )
                })
        })
        .collect()
}

#[test]
fn retained_head_replay_and_precedence_preserve_literal_paths() -> Result<()> {
    struct Case {
        name: &'static str,
        pattern: Pattern,
        symbols: Vec<&'static str>,
        input: Vec<&'static str>,
        skip: AfterMatchSkip,
        splits: Vec<usize>,
        matches: Vec<Vec<(u32, &'static str)>>,
    }
    let long_before_short =
        || Pattern::Alternation(vec![concat(&["A", "B", "C", "D"]), concat(&["A", "B"])]);
    let cases = vec![
        Case {
            name: "saved past-last cursor",
            pattern: Pattern::Alternation(vec![
                concat(&["A", "B", "C"]),
                concat(&["A", "B"]),
            ]),
            symbols: vec!["A", "B", "C"],
            input: vec!["A", "B", "A", "B"],
            skip: AfterMatchSkip::PastLastRow,
            splits: vec![2],
            matches: vec![vec![(1, "A"), (2, "B")], vec![(3, "A"), (4, "B")]],
        },
        Case {
            name: "past-last old-head restart",
            pattern: long_before_short(),
            symbols: vec!["A", "B", "C", "D"],
            input: vec!["A", "B", "AC", "B"],
            skip: AfterMatchSkip::PastLastRow,
            splits: vec![3],
            matches: vec![vec![(1, "A"), (2, "B")], vec![(3, "A"), (4, "B")]],
        },
        Case {
            name: "next-row old-head restart",
            pattern: long_before_short(),
            symbols: vec!["A", "B", "C", "D"],
            input: vec!["A", "AB", "BC", ""],
            skip: AfterMatchSkip::ToNextRow,
            splits: vec![3],
            matches: vec![vec![(1, "A"), (2, "B")], vec![(2, "A"), (3, "B")]],
        },
        Case {
            name: "next-row higher-precedence continuation",
            pattern: long_before_short(),
            symbols: vec!["A", "B", "C", "D"],
            input: vec!["A", "B", "C", "D"],
            skip: AfterMatchSkip::ToNextRow,
            splits: vec![3],
            matches: vec![vec![(1, "A"), (2, "B"), (3, "C"), (4, "D")]],
        },
        Case {
            name: "failed live continuation restart",
            pattern: concat(&["A", "B", "C"]),
            symbols: vec!["A", "B", "C"],
            input: vec!["A", "AB", "B", "C"],
            skip: AfterMatchSkip::PastLastRow,
            splits: vec![2],
            matches: vec![vec![(2, "A"), (3, "B"), (4, "C")]],
        },
        Case {
            name: "pending winner through nonaccepting head",
            pattern: long_before_short(),
            symbols: vec!["A", "B", "C", "D"],
            input: vec!["A", "B", "C", "D"],
            skip: AfterMatchSkip::PastLastRow,
            splits: vec![2, 3],
            matches: vec![vec![(1, "A"), (2, "B"), (3, "C"), (4, "D")]],
        },
        Case {
            name: "higher-priority completion",
            pattern: Pattern::Alternation(vec![concat(&["A", "B", "C"]), named("A")]),
            symbols: vec!["A", "B", "C"],
            input: vec!["A", "B", "C"],
            skip: AfterMatchSkip::PastLastRow,
            splits: vec![2],
            matches: vec![vec![(1, "A"), (2, "B"), (3, "C")]],
        },
        Case {
            name: "greedy incumbent at then before head",
            pattern: Pattern::Concat(vec![
                repeated("A", RepetitionQuantifier::OneOrMore),
                named("B"),
            ]),
            symbols: vec!["A", "B"],
            input: vec!["A", "AB", "A", "B"],
            skip: AfterMatchSkip::PastLastRow,
            splits: vec![2, 3],
            matches: vec![vec![(1, "A"), (2, "A"), (3, "A"), (4, "B")]],
        },
        Case {
            name: "lower-priority branch pruned",
            pattern: Pattern::Alternation(vec![
                repeated("A", RepetitionQuantifier::OneOrMore),
                concat(&["A", "B"]),
            ]),
            symbols: vec!["A", "B"],
            input: vec!["A", "B"],
            skip: AfterMatchSkip::PastLastRow,
            splits: vec![1],
            matches: vec![vec![(1, "A")]],
        },
        Case {
            name: "next-row A+ B{3} threshold restart",
            pattern: Pattern::Concat(vec![
                repeated("A", RepetitionQuantifier::OneOrMore),
                repeated("B", RepetitionQuantifier::Exactly(3)),
            ]),
            symbols: vec!["A", "B"],
            input: vec!["A", "AB", "B", "B", "B"],
            skip: AfterMatchSkip::ToNextRow,
            splits: vec![2],
            matches: vec![
                vec![(1, "A"), (2, "A"), (3, "B"), (4, "B"), (5, "B")],
                vec![(2, "A"), (3, "B"), (4, "B"), (5, "B")],
            ],
        },
    ];
    for case in cases {
        let expected = classified_matches(&case.matches, &case.symbols);
        let test_case = PhysicalSegmentationHarness::new_with_skip(
            case.pattern,
            &case.symbols,
            &static_columns(&case.symbols, &case.input),
            (case.skip, None),
        )
        .with_yield_budget(1);
        let outcome =
            test_case.run(&PhysicalHeadSchedule::threshold_emit_all(case.splits))?;
        assert_eq!(outcome.rows, expected, "{}", case.name);
        assert_ne!(outcome.route.path_storage, PathStorageRoute::Compact);
        assert_actual_path_route(&outcome, outcome.route.path_storage);
    }
    Ok(())
}

#[test]
fn prev_history_survives_failed_replay_and_live_cross_head_resume() -> Result<()> {
    // SQL provenance for the precomputed symbol columns:
    // A: row=1 OR (row=2 AND PREV(score, 1, -1)=10 AND PREV(score, 8, -1)=-1)
    // B: row IN (2, 3)
    // C: row=4 AND PREV(score, 3, -1)=10
    let test_case = PhysicalSegmentationHarness::new(
        concat(&["A", "B", "C"]),
        &["A", "B", "C"],
        &static_columns(&["A", "B", "C"], &["A", "AB", "B", "C"]),
    )
    .with_max_prev_offset(8);
    let oracle = test_case.run_oracle()?;
    let replayed =
        test_case.run(&PhysicalHeadSchedule::threshold_emit_all(vec![2, 3]))?;

    // Row 1 is retained as PREV context; rows 2..=4 are the selected match.
    assert_eq!(oracle.row_ids(), vec![1, 2, 3, 4]);
    assert_eq!(oracle.rows[0][1], ScalarValue::Utf8(None));
    assert_eq!(oracle.rows[0][3], ScalarValue::Int64(Some(-1)));
    assert_eq!(replayed.rows, oracle.rows);
    assert_eq!(replayed.match_numbers(), vec![1, 1, 1, 1]);
    assert_eq!(replayed.metrics.input_batches, 3);
    Ok(())
}

#[test]
fn empty_batches_preserve_incremental_history_and_deferred_resume() -> Result<()> {
    let symbol = SymbolId::try_new(1, 2).unwrap();
    let deferred = PhysicalSegmentationHarness::new_with_options(
        repeated("A", RepetitionQuantifier::OneOrMore),
        &["A"],
        &[vec![true; 4]],
        (AfterMatchSkip::PastLastRow, None),
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        &[symbol],
    )
    .with_deferred(symbol, true);
    let expected = (1..=4)
        .map(|row| classified_row(row, "A", 1, i64::from(row), &["A"]))
        .collect::<Vec<_>>();
    // Each row is followed by an empty batch. Unlike a session batch-size
    // setting, these ranges are pushed directly into the production driver.
    let schedule = PhysicalHeadSchedule::threshold_emit_all(vec![0, 1, 1, 2, 2, 3, 3, 4]);
    for (test_case, route) in [
        (incremental_prev_case(), PredicateRoute::Incremental),
        (deferred, PredicateRoute::Deferred),
    ] {
        let test_case = test_case.with_yield_budget(1);
        let oracle = test_case.run_oracle()?;
        assert_eq!(oracle.rows, expected);
        let mut deliveries = 0;
        let actual = test_case.run_observing_input_waits(&schedule, &mut |next, _| {
            deliveries = next;
            Ok(())
        })?;
        assert_eq!(deliveries, 9, "every empty and nonempty head was submitted");
        assert_eq!(actual.rows, expected, "{route:?}");
        assert_eq!(actual.route.predicate, route);
        assert_eq!(actual.metrics.input_batches, 4);
        assert_eq!(
            actual.metrics.deferred_requests > 0,
            route == PredicateRoute::Deferred
        );
    }
    Ok(())
}

#[test]
fn incremental_define_prev_resumes_across_every_physical_split() -> Result<()> {
    let expected = (1..=4)
        .map(|row| classified_row(row, "A", 1, i64::from(row), &["A"]))
        .collect::<Vec<_>>();
    // The first three rows require NULL PREV(3). Row 4 requires row 1's score.
    // Check literal output across every split of this four-row dependency.
    for budget in [0, 1] {
        let test_case = incremental_prev_case().with_yield_budget(budget);
        for schedule in PhysicalHeadSchedule::every_split_schedule(4) {
            for empty_final in [false, true] {
                let actual = if empty_final {
                    test_case.run_with_empty_final_head(&schedule)?
                } else {
                    test_case.run(&schedule)?
                };
                assert_eq!(
                    actual.rows, expected,
                    "budget={budget}, empty_final={empty_final}, {schedule:?}"
                );
                assert_eq!(actual.route.predicate, PredicateRoute::Incremental);
                assert_eq!(actual.metrics.deferred_requests, 0);
            }
        }
    }
    Ok(())
}

fn symbol_skip_ab_replay_case(
    input: &[&str],
    skip: AfterMatchSkip,
    deferred_symbols: &[SymbolId],
) -> PhysicalSegmentationHarness {
    let symbols = ["A", "B", "C"];
    let symbol_b = SymbolId::try_new(2, symbols.len() + 1).unwrap();
    PhysicalSegmentationHarness::new_with_options(
        Pattern::Alternation(vec![concat(&["A", "B", "C"]), concat(&["A", "B"])]),
        &symbols,
        &static_columns(&symbols, input),
        (skip, Some(symbol_b)),
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        deferred_symbols,
    )
    .with_yield_budget(1)
}

#[test]
fn symbol_skip_replay_preserves_pending_winner_paths() -> Result<()> {
    let test_case = symbol_skip_ab_replay_case(
        &["A", "AB", "B"],
        AfterMatchSkip::ToFirst("B".into()),
        &[],
    );
    let expected = classified_matches(
        &[vec![(1, "A"), (2, "B")], vec![(2, "A"), (3, "B")]],
        &["A", "B", "C"],
    );
    let actual = test_case.run(&PhysicalHeadSchedule::threshold_emit_all(vec![2]))?;
    assert_eq!(actual.rows, expected);
    Ok(())
}

#[test]
fn symbol_skip_replay_preserves_paths_after_an_empty_final_head() -> Result<()> {
    let symbols = ["A", "B", "C", "D"];
    let symbol_b = SymbolId::try_new(2, symbols.len() + 1).unwrap();
    let test_case = PhysicalSegmentationHarness::new_with_options(
        Pattern::Alternation(vec![
            concat(&["A", "B", "D", "C"]),
            concat(&["A", "B", "D"]),
            concat(&["A", "B"]),
        ]),
        &symbols,
        &static_columns(&symbols, &["A", "AB", "BD"]),
        (AfterMatchSkip::ToFirst("B".into()), Some(symbol_b)),
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        &[],
    )
    .with_yield_budget(1);
    let expected = classified_matches(
        &[vec![(1, "A"), (2, "B"), (3, "D")], vec![(2, "A"), (3, "B")]],
        &symbols,
    );
    let actual = test_case
        .run_with_empty_final_head(&PhysicalHeadSchedule::threshold_emit_all(vec![]))?;
    assert_eq!(actual.rows, expected);
    Ok(())
}

#[test]
fn symbol_skip_replay_resumes_to_last_b_after_deferred_verdicts() -> Result<()> {
    let symbols = ["A", "B", "C"];
    let symbol_b = SymbolId::try_new(2, symbols.len() + 1).unwrap();
    // Both B rows of the first winner can start another match. Restarting
    // at the first B would also emit an extra match across rows 2..=4.
    let test_case = PhysicalSegmentationHarness::new_with_options(
        Pattern::Alternation(vec![
            concat(&["A", "B", "B", "C"]),
            concat(&["A", "B", "B"]),
        ]),
        &symbols,
        &static_columns(&symbols, &["A", "AB", "AB", "B", "B"]),
        (AfterMatchSkip::ToLast("B".into()), Some(symbol_b)),
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        &[symbol_b],
    )
    .with_yield_budget(1)
    .with_deferred(symbol_b, true);
    let expected = classified_matches(
        &[
            vec![(1, "A"), (2, "B"), (3, "B")],
            vec![(3, "A"), (4, "B"), (5, "B")],
        ],
        &symbols,
    );
    let actual = test_case.run(&PhysicalHeadSchedule::threshold_emit_all(vec![3]))?;
    assert_eq!(actual.rows, expected);
    assert_eq!(actual.route.predicate, PredicateRoute::Deferred);
    assert!(actual.metrics.deferred_requests >= 2);
    assert!(actual.poll_facts.saw_resumable_pending);
    Ok(())
}

#[test]
fn symbol_skip_replay_resets_match_numbers_in_a_future_partition() -> Result<()> {
    let symbols = ["A", "B", "C"];
    let mut test_case = with_lane_program(
        symbol_skip_ab_replay_case(
            &["A", "AB", "B", "A", "B"],
            AfterMatchSkip::ToFirst("B".into()),
            &[],
        )
        .with_partition_values(vec![1, 1, 1, 2, 2]),
    );
    // Each logical partition owns its own match-number sequence.
    let mut expected = classified_matches(
        &[vec![(1, "A"), (2, "B")], vec![(2, "A"), (3, "B")]],
        &symbols,
    );
    expected.extend(classified_matches(&[vec![(4, "A"), (5, "B")]], &symbols));
    let schedule = PhysicalHeadSchedule::threshold_emit_all(vec![2]);
    let actual = test_case.run_with_empty_final_head(&schedule)?;
    assert_eq!(actual.rows, expected);
    assert!(actual.metrics.route_scan_specialized > 0);
    assert_eq!(actual.metrics.route_scan_generic, 0);
    assert!(actual.poll_facts.saw_resumable_pending);

    test_case.force_generic_scan = true;
    let general = test_case.run_with_empty_final_head(&schedule)?;
    assert_eq!(general.rows, expected);
    assert_eq!(general.metrics.route_scan_specialized, 0);
    assert!(general.metrics.route_scan_generic > 0);
    Ok(())
}

#[test]
fn deferred_challenger_replaces_or_rejects_across_physical_split() -> Result<()> {
    let cases = [
        (
            "accepted challenger replaces incumbent",
            true,
            vec![
                classified_row(1, "A", 1, 1, &["A", "B"]),
                classified_row(2, "B", 1, 2, &["A", "B"]),
            ],
        ),
        (
            "rejected challenger preserves incumbent",
            false,
            vec![classified_row(1, "A", 1, 1, &["A", "B"])],
        ),
    ];

    for (label, accepted, expected_rows) in cases {
        let test_case = PhysicalSegmentationHarness::new_with_options(
            Pattern::Alternation(vec![concat(&["A", "B"]), named("A")]),
            &["A", "B"],
            &static_columns(&["A", "B"], &["A", "B"]),
            (AfterMatchSkip::PastLastRow, None),
            RowsPerMatch::AllRows(EmptyMatchesMode::Show),
            &[SymbolId::try_new(2, 3).unwrap()],
        )
        .with_deferred(SymbolId::try_new(2, 3).unwrap(), accepted)
        .with_forced_generic_scan();
        let outcome = test_case
            .with_yield_budget(1)
            .run(&PhysicalHeadSchedule::threshold_emit_all(vec![1]))?;
        assert_eq!(outcome.rows, expected_rows, "{label}");
        assert_eq!(outcome.route.predicate, PredicateRoute::Deferred);
        assert!(outcome.metrics.deferred_requests > 0);
    }
    Ok(())
}

#[test]
fn closed_deferred_prefix_finishes_before_the_open_tail_needs_input() -> Result<()> {
    let symbols = ["A", "B", "C"];
    let c = SymbolId::try_new(3, 4).unwrap();
    let test_case = PhysicalSegmentationHarness::new_with_options(
        Pattern::Alternation(vec![
            Pattern::Concat(vec![
                repeated("A", RepetitionQuantifier::OneOrMore),
                named("B"),
            ]),
            concat(&["A", "C"]),
        ]),
        &symbols,
        &static_columns(&symbols, &["", "A", "A", "A", "A", "A", "", "A", "B"]),
        (AfterMatchSkip::PastLastRow, None),
        RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched),
        &[c],
    )
    .with_partition_values(vec![1, 1, 1, 1, 1, 2, 2, 2, 2])
    .with_deferred(c, true)
    .with_forced_generic_scan();
    let mut oracle = test_case.run_oracle()?;
    let expected = vec![
        vec![
            ScalarValue::UInt32(Some(1)),
            ScalarValue::Utf8(None),
            ScalarValue::Int64(None),
            ScalarValue::Int64(None),
            ScalarValue::Boolean(Some(false)),
            ScalarValue::Boolean(Some(false)),
            ScalarValue::Boolean(Some(false)),
            ScalarValue::Boolean(Some(false)),
        ],
        classified_row(2, "A", 1, 1, &symbols),
        classified_row(3, "C", 1, 2, &symbols),
        classified_row(4, "A", 2, 1, &symbols),
        classified_row(5, "C", 2, 2, &symbols),
        classified_row(6, "A", 1, 1, &symbols),
        classified_row(7, "C", 1, 2, &symbols),
        classified_row(8, "A", 2, 1, &symbols),
        classified_row(9, "B", 2, 2, &symbols),
    ];
    let row_id = |row: &Vec<ScalarValue>| match &row[0] {
        ScalarValue::UInt32(Some(id)) => *id,
        other => panic!("expected a physical row id, got {other:?}"),
    };
    oracle.rows.sort_by_key(row_id);
    assert_eq!(oracle.rows, expected);
    let mut outcome = test_case.run_observing_input_waits(
        &PhysicalHeadSchedule::threshold_emit_all(vec![5, 8]),
        &mut |batches_submitted, output| {
            if batches_submitted == 2 {
                // The closed key must publish its unmatched row before
                // the open tail receives its B row.
                let mut rows = primitive_values::<UInt32Type>(output, 0);
                rows.sort_unstable();
                assert_eq!(rows, (1..=7).map(Some).collect::<Vec<_>>());
            }
            Ok(())
        },
    )?;
    outcome.rows.sort_by_key(row_id);
    assert_eq!(outcome.rows, expected);
    assert_eq!(outcome.route.predicate, PredicateRoute::Deferred);
    assert_eq!(outcome.route.flush, HeadFlushPolicy::ThresholdEmitAll);
    assert!(outcome.metrics.deferred_requests > 1);
    Ok(())
}

#[test]
fn rejected_history_predicates_do_not_publish_matches_in_either_partition() -> Result<()>
{
    let deferred_b = SymbolId::try_new(1, 2).unwrap();
    let test_case = PhysicalSegmentationHarness::new_with_options(
        named("B"),
        &["B"],
        &[vec![true, true]],
        (AfterMatchSkip::PastLastRow, None),
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        &[deferred_b],
    )
    .with_partition_values(vec![20, 10])
    .with_deferred(deferred_b, false);

    let outcome = test_case.run_oracle()?;

    assert_eq!(outcome.metrics.deferred_requests, 2);
    assert!(outcome.rows.is_empty());
    Ok(())
}

#[test]
fn ordered_partitions_keep_match_numbers_and_classifiers_during_history_yields()
-> Result<()> {
    for prefix in [false, true] {
        let (pattern, symbols, input, partitions, deferred_slot, requests, expected) =
            if prefix {
                (
                    Pattern::Concat(vec![
                        named("A"),
                        repeated("B", RepetitionQuantifier::OneOrMore),
                    ]),
                    vec!["A", "B"],
                    vec!["A", "B", "B", "A", "B"],
                    vec![1, 1, 1, 2, 2],
                    2,
                    3,
                    vec![
                        (1, "A", 1),
                        (2, "B", 2),
                        (3, "B", 3),
                        (4, "A", 1),
                        (5, "B", 2),
                    ],
                )
            } else {
                (
                    repeated("B", RepetitionQuantifier::OneOrMore),
                    vec!["B"],
                    vec!["B"; 7],
                    vec![1, 1, 1, 2, 2, 3, 3],
                    1,
                    7,
                    vec![
                        (1, "B", 1),
                        (2, "B", 2),
                        (3, "B", 3),
                        (4, "B", 1),
                        (5, "B", 2),
                        (6, "B", 1),
                        (7, "B", 2),
                    ],
                )
            };
        let deferred = SymbolId::try_new(deferred_slot, symbols.len() + 1).unwrap();
        let mut test_case = PhysicalSegmentationHarness::new_with_options(
            pattern,
            &symbols,
            &static_columns(&symbols, &input),
            (AfterMatchSkip::PastLastRow, None),
            RowsPerMatch::AllRows(EmptyMatchesMode::Show),
            &[deferred],
        )
        .with_partition_values(partitions)
        .with_deferred(deferred, true);
        let expected = expected
            .into_iter()
            .map(|(id, symbol, sequence)| {
                classified_row(id, symbol, 1, sequence, &symbols)
            })
            .collect::<Vec<_>>();
        for budget in [0, 1] {
            test_case.yield_policy = crate::config::YieldPolicy::from_test_budget(budget);
            let outcome = test_case.run_oracle()?;
            assert_eq!(outcome.rows, expected, "prefix={prefix},budget={budget}");
            assert_eq!(outcome.metrics.deferred_requests, requests);
            if budget == 1 {
                assert!(outcome.poll_facts.saw_resumable_pending);
            }
        }
    }
    Ok(())
}

#[test]
fn wide_history_alternation_preserves_first_passing_branch_across_yields() -> Result<()> {
    const PREFIX_BRANCHES: usize =
        crate::execution::common::progress::COARSE_WORK_BATCH_SIZE + 1;
    let names = (0..PREFIX_BRANCHES + 1)
        .map(|index| format!("B{index}"))
        .collect::<Vec<_>>();
    let symbols = names.iter().map(String::as_str).collect::<Vec<_>>();
    let values = vec![vec![true]; symbols.len()];
    let deferred = (1..=symbols.len())
        .map(|index| SymbolId::try_new(index, symbols.len() + 1).unwrap())
        .collect::<Vec<_>>();
    for first_batch_passes in [true, false] {
        let mut test_case = PhysicalSegmentationHarness::new_with_options(
            Pattern::Alternation(symbols.iter().map(|name| named(name)).collect()),
            &symbols,
            &values,
            (AfterMatchSkip::PastLastRow, None),
            RowsPerMatch::AllRows(EmptyMatchesMode::Show),
            &deferred,
        );
        for (index, &symbol_id) in deferred.iter().enumerate() {
            test_case = test_case
                .with_deferred(symbol_id, first_batch_passes || index >= PREFIX_BRANCHES);
        }
        for budget in [0, 1] {
            test_case.yield_policy = crate::config::YieldPolicy::from_test_budget(budget);
            let outcome = test_case.run_oracle()?;
            assert!(outcome.metrics.deferred_requests > 0);
            let winner = if first_batch_passes {
                symbols[0]
            } else {
                symbols[PREFIX_BRANCHES]
            };
            assert_eq!(
                outcome.rows,
                vec![classified_row(1, winner, 1, 1, &symbols)]
            );
        }
    }
    Ok(())
}

#[test]
fn deferred_evaluator_error_is_terminal_and_not_retried() -> Result<()> {
    let deferred_b = SymbolId::try_new(1, 2).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let predicate: Arc<dyn PhysicalExpr> =
        Arc::new(CountingBoolExpr::failing(Arc::clone(&calls)));
    let mut test_case = PhysicalSegmentationHarness::new_with_options(
        named("B"),
        &["B"],
        &[vec![true]],
        (AfterMatchSkip::PastLastRow, None),
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        &[deferred_b],
    );
    test_case.deferred_results.push((deferred_b, predicate));

    let (error, mut driver) = test_case.run_until_error()?;

    assert!(
        error
            .to_string()
            .contains("counting physical expression failure"),
        "{error}"
    );

    let mut cx = Context::from_waker(noop_waker_ref());
    for _ in 0..2 {
        assert!(matches!(
            driver.as_mut().poll_next(&mut cx),
            std::task::Poll::Ready(None)
        ));
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    Ok(())
}
