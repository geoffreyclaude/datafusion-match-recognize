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

use super::*;
use crate::config::YieldPolicy;
use crate::execution::common::work::WorkGovernor;
use crate::execution::matching::{
    ExecutableReduction, SelectedReductionOp as Op, WinningValue,
};
use datafusion::arrow::array::AsArray;
use datafusion::arrow::datatypes::Int64Type;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};

fn int64_reduction(
    id: usize,
    name: impl Into<String>,
    symbol: Option<SymbolId>,
    op: Op,
    managed_aggregate: Option<usize>,
) -> ExecutableDirectCountSummary {
    ExecutableDirectCountSummary::new_reduction(
        MatchSummaryField::new(
            id,
            Arc::new(Field::new(name, DataType::Int64, op != Op::Count)),
        ),
        symbol,
        ExecutableReduction {
            op,
            input_column: 0,
            input_type: DataType::Int64,
            output_type: DataType::Int64,
            managed_aggregate,
        },
    )
}

fn direct_summary_plan(
    f: &NamedAccumulatorHarness,
    summaries: Vec<ExecutableDirectCountSummary>,
) -> Result<Arc<ExecutableOutputPlan>> {
    ExecutableOutputPlan::try_direct_counts(
        &f.schema,
        MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        Arc::from([]),
        summaries,
        &f.compiled,
    )
}

fn mixed_plan(
    f: &NamedAccumulatorHarness,
    width: usize,
) -> Result<Arc<ExecutableOutputPlan>> {
    let a = SymbolId::try_new(1, 3).unwrap();
    let b = SymbolId::try_new(2, 3).unwrap();
    let summaries = (0..width)
        .map(|i| {
            let field = |nullable| {
                MatchSummaryField::new(
                    i,
                    Arc::new(Field::new("v", DataType::Int64, nullable)),
                )
            };
            let (op, symbol) = match i % 6 {
                0 => (Op::Sum, Some(a)),
                1 => (Op::Count, Some(b)),
                2 => (Op::Sum, None),
                3 => (Op::Max, Some(b)),
                4 => {
                    return ExecutableDirectCountSummary::new_edge(
                        field(true),
                        Some(a),
                        0,
                        true,
                    );
                }
                _ => return ExecutableDirectCountSummary::new(field(false), None),
            };
            int64_reduction(i, "v", symbol, op, None)
        })
        .collect();
    direct_summary_plan(f, summaries)
}

#[test]
fn selected_reduction_wide_cycle_matches_checked_history_and_empty() -> Result<()> {
    const ROWS: usize = 140;
    const WIDTH: usize = COARSE_WORK_BATCH_SIZE + 3;
    let (mut f, scan) = compact_cycle_harness(ROWS, 0);
    let values = (0..ROWS)
        .map(|i| (i % 9 != 4).then_some(i as i64))
        .collect::<Vec<_>>();
    (f.schema, f.batches) = single_column_input(
        Field::new("v", DataType::Int64, true),
        Arc::new(Int64Array::from(values.clone())),
    );
    let all = f.batches.batch(0).clone();
    let split = 71;
    f.batches = BatchCollection::try_new(
        vec![
            all.slice(0, 29),
            all.slice(29, split - 29),
            all.slice(split, ROWS - split),
        ],
        f.schema.clone(),
    )?;
    let tail =
        BatchCollection::try_new(vec![all.slice(split, ROWS - split)], f.schema.clone())?;
    let mut history = SharedHistoryBuffer::new(
        f.schema.clone(),
        crate::execution::common::memory::new_unbounded_state_memory().new_empty(),
    );
    history.append(all.slice(0, 29))?;
    history.append(all.slice(29, split - 29))?;
    let plan = mixed_plan(&f, WIDTH)?;
    let selected = scan.selected_runs()?.unwrap();
    assert!(
        selected
            .history()?
            .runs
            .iter()
            .any(|run| run.steps().as_u64() > 2)
    );
    let steps = scan.materialize_selected()?;
    let a_sum = values.iter().step_by(2).flatten().sum::<i64>();
    let b_values = values
        .iter()
        .skip(1)
        .step_by(2)
        .flatten()
        .copied()
        .collect::<Vec<_>>();
    let expected = [
        Some(a_sum),
        Some(b_values.len() as i64),
        Some(values.iter().flatten().sum()),
        b_values.iter().max().copied(),
        values[ROWS - 2],
        Some(ROWS as i64),
    ];
    let empty = [None, Some(0), None, None, None, Some(0)];
    for compact in [true, false] {
        let mut acc = MatchAccumulator::try_new_unbounded(            f.compiled.clone(),
            8,
            plan.clone(),
        )?;
        let mut published = PendingOutput::default();
        if compact {
            let mut staged = PendingOutput::default();
            let mut progress = acc.begin_compact_match(1, &selected, &f.emission_context(0..ROWS, 0, &mut staged), &mut |_| Ok(()))?;
            let mut governor = WorkGovernor::default();
            let mut suspensions = 0;
            let prepared = loop {
                if let Some(done) = progress.advance(
                    &mut acc,
                    &selected,
                    f.emission_context(0..ROWS, 0, &mut staged),
                    &mut governor,
                    YieldPolicy::from_test_budget(1),
                    || false,
                )? {
                    break done;
                }
                assert!(published.is_empty());
                assert_eq!(acc.matches_emitted, 0);
                suspensions += 1;
            };
            assert!(suspensions > WIDTH);
            acc.prepare_match_publication(&staged, &mut published)?;
            acc.publish_prepared_match(prepared, &mut staged, &mut published);
        } else {
            // The checked path starts in retained history and ends in the current head.
            acc.record_test_match(
                1,
                &steps,
                MatchEmissionContext {
                    partition: 0..ROWS,
                    global_offset: split,
                    batches: &tail,
                    history: Some(&history),
                    pending_output: &mut published,
                },
            )?;
        }
        acc.record_test_match(
            2,
            &[path_step(0, Sym::Empty)],
            f.emission_context(0..ROWS, 0, &mut published),
        )?;
        assert!(published.is_empty());
        let batch = acc.flush_collection(&f.batches, 0, None, false)?.unwrap();
        assert_eq!(batch.num_rows(), 2);
        for (i, col) in batch.columns().iter().enumerate() {
            assert_eq!(
                col.as_primitive::<Int64Type>().iter().collect::<Vec<_>>(),
                [expected[i % 6], empty[i % 6]],
                "compact={compact} column={i}"
            );
        }
    }
    Ok(())
}

#[test]
fn selected_reduction_cancellation_and_denial_release_private_winner() -> Result<()> {
    const LIMIT: usize = 512 * 1024;
    let (f, scan) = compact_cycle_harness(6, 0);
    let plan = mixed_plan(&f, COARSE_WORK_BATCH_SIZE + 1)?;
    let selected = scan.selected_runs()?.unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(LIMIT));
    let memory = MemoryConsumer::new("typed winner").register(&pool);
    for deny in [true, false] {
        let mut staged = PendingOutput::new(memory.new_empty());
        let mut published = PendingOutput::new(memory.new_empty());
        let mut acc = MatchAccumulator::try_new(
            f.compiled.clone(),
            1,
            plan.clone(),
            memory.new_empty(),
            memory.new_empty(),
        )?;
        let block = memory.new_empty();
        if deny {
            block.try_grow(LIMIT - pool.reserved())?;
        }
        let mut progress = acc.begin_compact_match(1, &selected, &f.emission_context(0..6, 0, &mut staged), &mut |_| Ok(()))?;
        let mut governor = WorkGovernor::default();
        let result = loop {
            let result = progress.advance(
                &mut acc,
                &selected,
                f.emission_context(0..6, 0, &mut staged),
                &mut governor,
                YieldPolicy::from_test_budget(1),
                || false,
            );
            if !matches!(result, Ok(None)) {
                break result;
            }
        };
        if deny {
            assert!(matches!(
                result,
                Err(DataFusionError::ResourcesExhausted(_))
            ));
            assert!(staged.is_empty());
        } else {
            assert!(result?.is_some());
            assert_eq!(staged.len(), 1);
            acc.cancel_next_match_publication();
            assert!(
                acc.prepare_match_publication(&staged, &mut published)
                    .is_err()
            );
        }
        assert!(published.is_empty());
        assert_eq!(acc.matches_emitted, 0);
        drop(staged);
        drop(published);
        drop(acc);
        drop(block);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn selected_reduction_retries_a_partially_prepared_flush() -> Result<()> {
    const LIMIT: usize = 32 * 1024;
    let (f, scan) = compact_cycle_harness(6, 0);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(LIMIT));
    let memory = MemoryConsumer::new("typed flush").register(&pool);
    let mut acc = MatchAccumulator::try_new(
        f.compiled.clone(),
        8,
        mixed_plan(&f, 3)?,
        memory.new_empty(),
        memory.new_empty(),
    )?;
    let path = scan.materialize_selected()?;
    let mut published = PendingOutput::new(memory.new_empty());
    acc.record_test_match(1, &path, f.emission_context(0..6, 0, &mut published))?;
    assert!(published.is_empty());
    let blocker = memory.new_empty();
    // Leave room for exactly the first array to adopt its already-admitted buffer.
    let first_header =
        size_of::<datafusion::arrow::array::Float64Array>() + 2 * size_of::<usize>();
    blocker.try_grow(LIMIT - pool.reserved() - first_header)?;
    assert!(matches!(
        acc.flush_collection(&f.batches, 0, None, false),
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    assert_eq!(pool.reserved(), LIMIT);
    drop(blocker);
    let batch = acc.flush_collection(&f.batches, 0, None, false)?.unwrap();
    for (array, expected) in batch.columns().iter().zip([6, 3, 15]) {
        assert_eq!(
            array.as_primitive::<Int64Type>().iter().collect::<Vec<_>>(),
            [Some(expected)]
        );
    }
    drop(acc);
    drop(published);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn selected_reductions_resume_after_admission_denial_and_publication_cancellation() -> Result<()> {
    const LIMIT: usize = 65536;
    let (mut test_case, scan) = compact_cycle_harness(6, 0);
    (test_case.schema, test_case.batches) = single_column_input(
        Field::new("v", DataType::Int64, true),
        Arc::new(Int64Array::from(vec![
            Some(1),
            None,
            Some(3),
            Some(8),
            None,
            Some(5),
        ])),
    );
    let selected = scan.selected_runs()?.unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(LIMIT));
    let reservation = MemoryConsumer::new("atomic reduction admission").register(&pool);
    let mut acc = MatchAccumulator::try_new(
        test_case.compiled.clone(),
        2,
        mixed_plan(&test_case, 6)?,
        reservation.new_empty(),
        reservation.new_empty(),
    )?;
    let mut staged = PendingOutput::default();
    let mut published = PendingOutput::default();
    let head = test_case.batches.batch(0);
    test_case.batches = BatchCollection::try_new(
        vec![head.slice(0, 2), head.slice(2, 4)], test_case.schema.clone(),
    )?;
    let mut progress = acc.begin_compact_match(1, &selected,
        &test_case.emission_context(0..6, 0, &mut staged), &mut |_| Ok(()))?;
    // One column can reserve; a later column denies admission. Resume the same
    // private transaction after relieving pressure without repeating reductions.
    reservation.try_grow(LIMIT - pool.reserved() - size_of::<i64>())?;
    let prepare = |acc: &mut MatchAccumulator, progress: &mut _, staged: &mut PendingOutput| {
        loop {
            if let Some(done) = acc.prepare_compact_match_chunk(
                progress, &selected, test_case.emission_context(0..6, 0, staged),
                &mut |_| Ok(()),
            )? { break Ok::<_, DataFusionError>(done); }
        }
    };
    assert!(matches!(prepare(&mut acc, &mut progress, &mut staged),
        Err(DataFusionError::ResourcesExhausted(_))));
    assert_eq!((acc.output.len(), acc.matches_emitted), (0, 0));
    reservation.free();
    let prepared = prepare(&mut acc, &mut progress, &mut staged)?;
    acc.cancel_next_match_publication();
    assert!(acc.prepare_match_publication(&staged, &mut published).unwrap_err()
        .to_string().contains("cancelled"));
    assert!(published.is_empty());
    assert_eq!(acc.matches_emitted, 0);
    acc.prepare_match_publication(&staged, &mut published)?;
    acc.publish_prepared_match(prepared, &mut staged, &mut published);
    let batch = acc
        .flush_collection(&test_case.batches, 0, None, false)?
        .unwrap();
    assert_eq!(batch.num_rows(), 1);
    let actual = batch
        .columns()
        .iter()
        .map(|c| c.as_primitive::<Int64Type>().iter().next().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(actual, [Some(4), Some(2), Some(17), Some(8), None, Some(6)]);
    drop(batch);
    drop(acc);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn slice_reductions_use_bounded_resumable_work() -> Result<()> {
    for rows in [
        COARSE_WORK_BATCH_SIZE - 6,
        COARSE_WORK_BATCH_SIZE - 4,
        COARSE_WORK_BATCH_SIZE,
        2 * COARSE_WORK_BATCH_SIZE + 2,
    ] {
        let (mut test_case, scan) = compact_cycle_harness(rows, 0);
        (test_case.schema, test_case.batches) = single_column_input(
            Field::new("v", DataType::Int64, true),
            Arc::new(Int64Array::from(vec![1; rows])),
        );
        let plan = direct_summary_plan(
            &test_case,
            vec![int64_reduction(0, "sum", None, Op::Sum, None)],
        )?;
        let mut acc = MatchAccumulator::try_new_unbounded(            test_case.compiled.clone(),
            8,
            plan,
        )?;
        let selected = scan.selected_runs()?.unwrap();
        let mut governor = WorkGovernor::default();
        let result = acc.try_publish_direct_winner(
            1,
            &selected,
            0..rows,
            0,
            &test_case.batches,
            &mut governor,
            || false,
            |_, _| None,
        )?;
        let expected_inline = rows <= COARSE_WORK_BATCH_SIZE - 6;
        assert_eq!(result, expected_inline);
        if !result {
            assert_eq!(governor.progress_epoch_for_observation(), 0);
            let mut staged = PendingOutput::default();
            let mut progress = acc.begin_compact_match(1, &selected,
                &test_case.emission_context(0..rows, 0, &mut staged), &mut |_| Ok(()))?;
            let mut chunks = 0;
            loop {
                chunks += 1;
                let mut work = 0;
                let prepared = acc.prepare_compact_match_chunk(&mut progress, &selected,
                    test_case.emission_context(0..rows, 0, &mut staged),
                    &mut |units| { work += units; Ok(()) })?;
                // A source lookup adds one unit to the bounded input slice.
                assert!(work <= COARSE_WORK_BATCH_SIZE + 1);
                if let Some(done) = prepared {
                    acc.commit_prepared_match(done);
                    break;
                }
            }
            assert!(chunks > rows.div_ceil(COARSE_WORK_BATCH_SIZE));
        }
        let batch = acc.flush_collection(&test_case.batches, 0, None, false)?.unwrap();
        assert_eq!(batch.column(0).as_primitive::<Int64Type>().iter().next(),
            Some(Some(rows as i64)));

    }
    Ok(())
}

#[test]
fn named_facts_after_a_register_resume_from_runs() -> Result<()>
{
    let (f, scan) = compact_cycle_harness(6, 0);
    let selected = scan.selected_runs()?.unwrap();
    let a = Some(SymbolId::try_new(1, 3).unwrap());
    assert!(selected.symbol_facts(a).is_none());
    for width in [2, COARSE_WORK_BATCH_SIZE] {
        let summaries = std::iter::once(int64_reduction(0, "n", None, Op::Sum, Some(0)))
            .chain((1..width).map(|i| {
                ExecutableDirectCountSummary::new(
                    MatchSummaryField::new(
                        i,
                        Arc::new(Field::new("n", DataType::Int64, false)),
                    ),
                    a,
                )
            }))
            .collect();
        let plan = direct_summary_plan(&f, summaries)?;
        let mut acc = MatchAccumulator::try_new_unbounded(            f.compiled.clone(),
            8,
            plan,
        )?;
        let mut reads = 0;
        let mut staged = PendingOutput::default();
        let mut progress = acc.begin_compact_match(
            1, &selected, &f.emission_context(0..6, 0, &mut staged),
            &mut |_| Ok(()),
        )?;
        let mut chunks = 0;
        let done = loop {
            chunks += 1;
            if let Some(done) = acc.prepare_compact_match_chunk_with_registers(
                &mut progress, &selected, f.emission_context(0..6, 0, &mut staged),
                &mut |_, _| {
                    reads += 1;
                    Some(WinningValue::Int64(Some(17)))
                },
                &mut |_| Ok(()),
            )? {
                break done;
            }
        };
        if width == COARSE_WORK_BATCH_SIZE {
            assert!(chunks >= 3);
        }
        assert_eq!(reads, 1);
        assert!(staged.is_empty());
        acc.commit_prepared_match(done);
        let result = acc.flush_collection(&f.batches, 0, None, false)?.unwrap();
        assert_eq!(result.column(0).as_primitive::<Int64Type>().iter().next(), Some(Some(17)));
        for column in &result.columns()[1..] {
            assert_eq!(column.as_primitive::<Int64Type>().iter().next(), Some(Some(3)));
        }

    }
    Ok(())
}

#[test]
fn register_winner_retries_after_a_missing_value_or_late_denial() -> Result<()> {
    const LIMIT: usize = 65_536;
    let (mut f, scan) = compact_cycle_harness(6, 0);
    (f.schema, f.batches) = single_column_input(
        Field::new("v", DataType::Int64, true),
        Arc::new(Int64Array::from(vec![1; 6])),
    );
    let count = ExecutableDirectCountSummary::new(
        MatchSummaryField::new(1, Arc::new(Field::new("n", DataType::Int64, false))),
        None,
    );
    let plan = direct_summary_plan(
        &f,
        vec![
            int64_reduction(0, "sum", None, Op::Sum, Some(0)),
            count,
            int64_reduction(2, "sum", None, Op::Sum, Some(2)),
        ],
    )?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(LIMIT));
    let block = MemoryConsumer::new("atomic registers").register(&pool);
    let mut acc = MatchAccumulator::try_new(
        f.compiled.clone(),
        8,
        plan,
        block.new_empty(),
        block.new_empty(),
    )?;
    let selected = scan.selected_runs()?.unwrap();
    let mut staged = PendingOutput::default();
    let mut published = PendingOutput::default();
    for (id, missing) in [(1, true), (2, false)] {
        let mut progress = acc.begin_compact_match(id, &selected,
            &f.emission_context(0..6, 0, &mut staged), &mut |_| Ok(()))?;
        let mut reads = 0;
        let mut prepare = |acc: &mut MatchAccumulator, progress: &mut _, staged: &mut PendingOutput| {
            loop {
                if let Some(done) = acc.prepare_compact_match_chunk_with_registers(
                    progress, &selected, f.emission_context(0..6, 0, staged),
                    &mut |id, _| {
                        reads += 1;
                        (id == 0 || !missing).then_some(WinningValue::Int64((id == 0).then_some(17)))
                    }, &mut |_| Ok(()),
                )? { break Ok::<_, DataFusionError>(done); }
            }
        };
        if id == 1 {
            block.try_grow(LIMIT - pool.reserved() - size_of::<i64>())?;
            assert!(matches!(prepare(&mut acc, &mut progress, &mut staged),
                Err(DataFusionError::ResourcesExhausted(_))));
            block.free();
            assert_eq!((acc.matches_emitted, acc.output.len()), (0, 0));
        }
        let done = prepare(&mut acc, &mut progress, &mut staged)?;
        assert_eq!(reads, 2, "each register is read once across suspension and retry");
        acc.cancel_next_match_publication();
        assert!(acc.prepare_match_publication(&staged, &mut published).is_err());
        assert_eq!(acc.matches_emitted, id as usize - 1);
        acc.prepare_match_publication(&staged, &mut published)?;
        acc.publish_prepared_match(done, &mut staged, &mut published);
    }
    let result = acc.flush_collection(&f.batches, 0, None, false)?.unwrap();
    let values: Vec<_> = result
        .columns()
        .iter()
        .map(|a| a.as_primitive::<Int64Type>().iter().collect::<Vec<_>>())
        .collect();
    assert_eq!(
        values,
        [[Some(17), Some(17)], [Some(6), Some(6)], [Some(6), None]]
    );
    drop(acc);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn wide_contiguous_and_named_reductions_preserve_results() -> Result<()> {
    use crate::execution::matching::row_loop::lane_scan::{ClassifierDemand, SymbolCaptures};

    // Eight slice reductions, four edges and one count share preparation.
    for rows in [2usize, 10, 26, 28] {
        let (mut f, scan) = compact_cycle_harness(rows, 0);
        (f.schema, f.batches) = single_column_input(
            Field::new("v", DataType::Int64, true),
            Arc::new(Int64Array::from_iter_values((1..=rows).map(|value| value as i64))),
        );
        let mut summaries = Vec::with_capacity(13);
        for i in 0..8 {
            summaries.push(int64_reduction(i, format!("s{i}"), None, Op::Sum, None));
        }
        for i in 8..12 {
            summaries.push(ExecutableDirectCountSummary::new_edge(
                MatchSummaryField::new(
                    i,
                    Arc::new(Field::new(format!("e{i}"), DataType::Int64, true)),
                ),
                None,
                0,
                i % 2 == 1,
            ));
        }
        summaries.push(ExecutableDirectCountSummary::new(
            MatchSummaryField::new(12, Arc::new(Field::new("n", DataType::Int64, false))),
            None,
        ));
        let plan = direct_summary_plan(&f, summaries)?;
        let mut acc = MatchAccumulator::try_new_unbounded(            f.compiled.clone(),
            8,
            plan,
        )?;
        assert_eq!(acc.compact_demand(), ClassifierDemand::Symbols(0));
        let selected = scan.selected_runs()?.unwrap();
        let mut governor = WorkGovernor::default();
        let published = acc.try_publish_direct_winner(
            1,
            &selected,
            0..rows,
            0,
            &f.batches,
            &mut governor,
            || false,
            |_, _| None,
        )?;
        let expected_inline = 8 * rows <= COARSE_WORK_BATCH_SIZE - (4 + 2 * 13);
        assert_eq!(published, expected_inline);
        if !published {
            assert_eq!(governor.progress_epoch_for_observation(), 0);
            let mut staged = PendingOutput::default();
            let done = prepare_compact_test(&mut acc, 1, &selected,
                f.emission_context(0..rows, 0, &mut staged), &mut |_, _| None)?;
            acc.commit_prepared_match(done);
        }
        let out = acc.flush_collection(&f.batches, 0, None, false)?.unwrap();
        assert_eq!(out.num_rows(), 1);
        for column in &out.columns()[..8] {
            assert_eq!(column.as_primitive::<Int64Type>().iter().collect::<Vec<_>>(), [Some((rows * (rows + 1) / 2) as i64)]);
        }
        for (index, column) in out.columns()[8..12].iter().enumerate() {
            let expected = if index % 2 == 1 { rows as i64 } else { 1 };
            assert_eq!(column.as_primitive::<Int64Type>().iter().collect::<Vec<_>>(), [Some(expected)]);
        }
        assert_eq!(out.column(12).as_primitive::<Int64Type>().value(0), rows as i64);

    }

    // Verify AllWithCaptures demand is requested for named DirectSliceAgg + edge schemas,
    // and that non-contiguous captures (A B A) still publish accurately via runs fallback.
    let a = SymbolId::try_new(1, 3).unwrap();
    let (mut f, scan) = compact_cycle_harness(6, 0);
    (f.schema, f.batches) = single_column_input(
        Field::new("v", DataType::Int64, true),
        Arc::new(Int64Array::from(vec![10_i64, 20, 30, 40, 50, 60])),
    );
    let plan = direct_summary_plan(
        &f,
        vec![
            int64_reduction(0, "sum_a", Some(a), Op::Sum, None),
            ExecutableDirectCountSummary::new_edge(
                MatchSummaryField::new(
                    1,
                    Arc::new(Field::new("first_a", DataType::Int64, true)),
                ),
                Some(a),
                0,
                false,
            ),
        ],
    )?;
    let mut acc = MatchAccumulator::try_new_unbounded(        f.compiled.clone(),
        8,
        plan,
    )?;
    assert_eq!(
        acc.compact_demand(),
        ClassifierDemand::AllWithCaptures(a.packed_membership_bit().unwrap())
    );
    // A named DirectRegister needs runs only if it can fall back to input.
    let reg_plan = ExecutableOutputPlan::try_direct_counts(
        f.schema.as_ref(),
        MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        Arc::from([]),
        vec![ExecutableDirectCountSummary::new_reduction(
            MatchSummaryField::new(0, Arc::new(Field::new("sum_a", DataType::Int64, true))),
            Some(a),
            ExecutableReduction {
                op: crate::execution::matching::SelectedReductionOp::Sum,
                input_column: 0,
                input_type: DataType::Int64,
                output_type: DataType::Int64,
                managed_aggregate: Some(0),
            },
        )],
        f.compiled.as_ref(),
    )?;
    let reg_acc = MatchAccumulator::try_new_unbounded(f.compiled.clone(), 8, reg_plan)?;
    assert_eq!(
        reg_acc.compact_demand_for_registers(|id, _| id == 0),
        ClassifierDemand::Symbols(0)
    );
    assert_eq!(
        reg_acc.compact_demand_for_registers(|_, _| false),
        ClassifierDemand::All
    );
    let base_selected = scan.selected_runs()?.unwrap();
    let mut cap_mem =
        crate::execution::common::memory::new_unbounded_state_memory().new_empty();
    let mut captures =
        SymbolCaptures::try_new(a.packed_membership_bit().unwrap(), &mut cap_mem)?;
    // Cycle has A at rows 0, 2, 4 (non-contiguous: last - first + 1 = 5 != count 3).
    for r in [0_u64, 2, 4] {
        captures.observe(a.packed_membership_bit().unwrap(), AbsoluteRow::new(r), AbsoluteRow::new(r), 1, false, true);
    }
    let selected = base_selected.with_captures(&captures);
    let mut staged = PendingOutput::default();
    let done = prepare_compact_test(&mut acc, 1, &selected,
        f.emission_context(0..6, 0, &mut staged), &mut |_, _| None)?;
    acc.commit_prepared_match(done);
    let out = acc.flush_collection(&f.batches, 0, None, false)?.unwrap();
    // Rows 0, 2, 4 have values 10, 30, 50 -> sum = 90, first = 10.
    assert_eq!(out.column(0).as_primitive::<Int64Type>().value(0), 90);
    assert_eq!(out.column(1).as_primitive::<Int64Type>().value(0), 10);
    Ok(())
}

#[test]
fn offset_edges_resume_inside_long_cycle_words_and_check_cancellation() -> Result<()> {
    use crate::config::CancellationPolicy;
    use crate::execution::matching::ExecutableEdge;
    use crate::execution::storage::accumulator::reduction::CompactReductions;

    let period = 3 * COARSE_WORK_BATCH_SIZE + 1;
    let mut cycle = vec!["A"; period];
    cycle[period - 1] = "B";
    let rows = 6 * period;
    let (f, scan) = compact_cycle_harness_with_cycle(rows, 0, &cycle);
    let selected = scan.selected_runs()?.unwrap();
    assert!(selected.history()?.runs.iter().enumerate().any(|(i, _)| {
        selected.history().unwrap().edge_and_period(i, 0).unwrap().1
            > COARSE_WORK_BATCH_SIZE as u64
    }));
    let b = SymbolId::try_new(2, 3).unwrap();
    let summaries = [false, true]
        .into_iter()
        .enumerate()
        .map(|(i, last)| {
            ExecutableDirectCountSummary::new_edge_spec(
                MatchSummaryField::new(
                    i,
                    Arc::new(Field::new("v", DataType::Int64, true)),
                ),
                Some(b),
                ExecutableEdge {
                    input_column: 0,
                    last,
                    logical_offset: 1,
                    physical_shift: 0,
                    default_value: None,
                },
            )
        })
        .collect::<Vec<_>>();
    let plan = direct_summary_plan(&f, summaries.clone())?;
    for cancel in [false, true] {
        let mut acc = MatchAccumulator::try_new_unbounded(            f.compiled.clone(),
            8,
            plan.clone(),
        )?;
        let mut governor = WorkGovernor::default();
        governor
            .bind_cancellation_policy(CancellationPolicy::try_from_configured(1, 0)?)?;
        assert!(!acc.try_publish_direct_winner(
            1,
            &selected,
            0..rows,
            0,
            &f.batches,
            &mut governor,
            || false,
            |_, _| None
        )?);
        let mut state = CompactReductions::default();
        let mut scratch = vec![0; summaries.len()];
        let mut chunks = 0;
        let result = loop {
            let result = state.advance::<false>(
                &mut acc.output,
                &summaries,
                &mut scratch,
                &selected,
                &f.batches,
                0,
                None,
                &mut |_, _| None,
                &mut |units| {
                    assert!(
                        units <= COARSE_WORK_BATCH_SIZE,
                        "unbounded cycle work: {units}"
                    );
                    governor.record_completed(units, || cancel && chunks > 0)
                },
            );
            chunks += 1;
            match result {
                Ok((true, _)) => break Ok(()),
                Ok((false, units)) => {
                    assert!(units > 0);
                    assert!(governor.take_yield_if_due(YieldPolicy::from_test_budget(1)));
                    assert!(chunks < 32, "offset scan must terminate");
                }
                Err(error) => break Err(error),
            }
        };
        if cancel {
            assert!(result.unwrap_err().to_string().contains("cancelled"));
            assert_eq!(chunks, 2);
        } else {
            result?;
            assert!(chunks > 2);
            assert_eq!(scratch, vec![(2 * period) as u64, (5 * period) as u64]);
            // Exercise publication and materialization of FIRST(B.id, 1) / LAST(B.id, 1).
            let mut staged = PendingOutput::default();
            let done = prepare_compact_test(
                &mut acc,
                1,
                &selected,
                f.emission_context(0..rows, 0, &mut staged),
                &mut |_, _| None,
            )?;
            acc.commit_prepared_match(done);
            let output = acc.flush_collection(&f.batches, 0, None, false)?.unwrap();
            assert_eq!(
                output.column(0).as_primitive::<Int64Type>().value(0),
                (2 * period - 1) as i64
            );
            assert_eq!(
                output.column(1).as_primitive::<Int64Type>().value(0),
                (5 * period - 1) as i64
            );
        }
    }
    Ok(())
}
