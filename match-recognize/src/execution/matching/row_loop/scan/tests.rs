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

mod candidate_start_test;
mod priority_tests;

use super::{RowLoopSession, ScanRange, ScanSource};
use crate::config::{CancellationPolicy, MatchRecognizeConfig, YieldPolicy};
use crate::core::vm::{RegisterLayout, VmTier};
use crate::core::{
    AbsoluteRow, AggregateId, NormalizedPattern, Pattern, Symbol, SymbolEvalMode,
    SymbolId, managed_aggregate_col_name,
};
use crate::execution::common::memory::{
    new_unbounded_state_memory, try_reserve_accounted,
};
use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
use crate::execution::common::progress::ComputeStep;
use crate::execution::identity::{ExecutionPartitionId, MatchPartitionId};
use crate::execution::matching::ResolvedInputColumn;
use crate::execution::matching::predicate_test_helper;
use crate::execution::matching::program::contracts::{
    AggregateProgram, SymbolProgramTable, UserSymbolProgram,
};
use crate::execution::matching::row_loop::aggregate_engine::{
    AggregateEngine, AggregateEngineState,
};
use crate::execution::matching::row_loop::state::{
    ActiveContainerGeneration, ActiveTier, ScanContext,
};
use crate::execution::matching::row_loop::thread_store::ThreadBuffers;
use crate::execution::matching::row_loop::types::{AccumulatorSet, SharedAccumulatorSet};
use crate::execution::matching::state_set::overflow_keys;
use crate::execution::matching::static_test_support::CountingBoolExpr;
use crate::execution::matching::symbol_columns::MultiBatchBoolColumns;
use crate::execution::matching::{
    build_test_matcher, test_symbol_programs_for_automaton,
    test_symbol_programs_with_vm_for_automaton,
};
use crate::execution::storage::collection::BatchCollection;
use crate::nfa::{AutomatonStateId, CompiledAutomaton};
use crate::planning::{AccumulatorInputMode, ManagedAggregateBackend};
use datafusion::arrow::array::{Array, ArrayRef, BooleanArray, Int64Array};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::DataFusionError;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::aggregate::AggregateExprBuilder;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const WIDE_AGGREGATE_PROGRAMS: usize = 2 * COARSE_WORK_BATCH_SIZE + 5;
const WIDE_AGGREGATE_COLUMNS: usize = WIDE_AGGREGATE_PROGRAMS + 1;
const WIDE_PREPARATION_CANCELLATION_INTERVAL: usize = COARSE_WORK_BATCH_SIZE;

struct WideAggregateHarness {
    schema: Arc<Schema>,
    compiled: Arc<CompiledAutomaton>,
    matcher: crate::execution::matching::PatternMatcher,
    batch: RecordBatch,
    calls: Arc<AtomicUsize>,
    abort: Arc<AtomicBool>,
    predicate_calls: Arc<AtomicUsize>,
}

fn wide_aggregate_harness(
    failing_argument: Option<usize>,
    optional: bool,
) -> WideAggregateHarness {
    let mut pattern = Pattern::Symbol(Symbol::Named("A".into()));
    if optional {
        pattern = Pattern::Repetition(
            Box::new(pattern),
            crate::core::RepetitionQuantifier::AtMostOne,
        );
    }
    let normalized_pattern = NormalizedPattern::Ast(pattern);
    let compiled =
        Arc::new(CompiledAutomaton::compile(&normalized_pattern, &["A".into()]).unwrap());
    let count_udaf = datafusion::functions_aggregate::count::count_udaf();
    let mut fields = vec![Field::new("__mr_symbol_a", DataType::Boolean, false)];
    fields.extend(
        (0..WIDE_AGGREGATE_PROGRAMS)
            .map(|id| Field::new(managed_aggregate_col_name(id), DataType::Int64, true)),
    );
    let schema = Arc::new(Schema::new(fields));
    let mut columns = vec![Arc::new(BooleanArray::from(vec![true])) as ArrayRef];
    columns.extend(
        (0..WIDE_AGGREGATE_PROGRAMS)
            .map(|_| Arc::new(Int64Array::from(vec![None])) as ArrayRef),
    );
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let abort = Arc::new(AtomicBool::new(false));
    let predicate_calls = Arc::new(AtomicUsize::new(0));
    let programs = (0..WIDE_AGGREGATE_PROGRAMS)
        .map(|id| {
            let expression = if failing_argument == Some(id) {
                CountingBoolExpr::failing(Arc::clone(&calls))
            } else {
                CountingBoolExpr::returning(Arc::clone(&calls), true)
            };
            let input: Arc<dyn PhysicalExpr> = Arc::new(expression);
            let column_name = managed_aggregate_col_name(id);
            let expression = Arc::new(
                AggregateExprBuilder::new(Arc::clone(&count_udaf), vec![input])
                    .schema(Arc::clone(&schema))
                    .alias(&column_name)
                    .build()
                    .unwrap(),
            );
            let function_display = expression.name().to_owned();
            AggregateProgram::try_new(
                AggregateId::try_new(id, WIDE_AGGREGATE_PROGRAMS).unwrap(),
                expression,
                function_display,
                ManagedAggregateBackend::Accumulator,
                AccumulatorInputMode::Batch,
                true,
                ResolvedInputColumn::new_validated(id + 1),
                SymbolId::try_new(1, 2),
                schema.as_ref(),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let predicate: Arc<dyn PhysicalExpr> = Arc::new(CountingBoolExpr::returning(
        Arc::clone(&predicate_calls),
        true,
    ));
    let runtime_a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let symbol_programs = test_symbol_programs_for_automaton(
        compiled.as_ref(),
        &[(runtime_a, predicate)],
        programs.len(),
    );
    let matcher = build_test_matcher(
        Arc::clone(&schema),
        normalized_pattern,
        Arc::clone(&compiled),
        &MatchRecognizeConfig::default(),
        move |input| {
            input.aggregate_programs = programs;
            input.symbols.symbol_programs = symbol_programs;
        },
    )
    .unwrap()
    .with_abort_signal(Arc::clone(&abort));
    WideAggregateHarness {
        schema,
        compiled,
        matcher,
        batch,
        calls,
        abort,
        predicate_calls,
    }
}

#[allow(clippy::type_complexity)]
fn candidate_signature(
    ctx: &ScanContext,
) -> (
    &'static str,
    Option<(u32, AutomatonStateId, AbsoluteRow, AbsoluteRow, AbsoluteRow)>,
) {
    let incumbent = ctx.scan_state.incumbent.map(|candidate| {
        (
            candidate.best_match.path_end,
            candidate.best_match.state_id,
            candidate.best_match.row,
            candidate.best_match.match_start_row,
            candidate.end_row,
        )
    });
    (ctx.scan_state.resume.name(), incumbent)
}

const STAGED_MARKER: u64 = 0x0051_a6ed;
const OVERFLOW_MARKER: u64 = 0x000f_10ed;

#[derive(Debug, Clone, PartialEq, Eq)]
struct FinalizationTierSnapshot {
    logical_state: String,
    active_len: usize,
    staged_len: usize,
    active_markers: Vec<u64>,
    active_storage: (usize, usize),
    staged_storage: (usize, usize),
    tier_memory_bytes: usize,
    overflow_chain: Vec<usize>,
    overflow_reset_work: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FinalizationSnapshot {
    current_row: usize,
    phase: &'static str,
    next_state_generation: u32,
    primary_slots: Vec<usize>,
    generation_flags: Vec<u32>,
    active_generation: ActiveContainerGeneration,
    tier: FinalizationTierSnapshot,
    incumbent: String,
}

impl FinalizationSnapshot {
    fn without_allocation_identity(mut self) -> Self {
        self.tier.active_storage.0 = 0;
        self.tier.staged_storage.0 = 0;
        self
    }
}

fn tier_finalization_snapshot(
    buffers: &ThreadBuffers,
    overflow_state_id: usize,
) -> FinalizationTierSnapshot {
    let overflow_chain = buffers
        .next_active
        .iter()
        .find(|state| {
            state.state_id().index() == overflow_state_id
                && state.registers()[0] == OVERFLOW_MARKER
        })
        .into_iter()
        .flat_map(|state| {
            buffers
                .overflow_index
                .candidates(overflow_keys(state, true, false))
        })
        .collect();
    FinalizationTierSnapshot {
        logical_state: format!(
            "{:?}|{:?}|{:?}",
            buffers.active, buffers.next_active, buffers.next_primary_slot
        ),
        active_len: buffers.active.len(),
        staged_len: buffers.next_active.len(),
        active_markers: buffers
            .active
            .iter()
            .map(|state| state.registers()[0])
            .collect(),
        active_storage: (buffers.active.as_ptr() as usize, buffers.active.capacity()),
        staged_storage: (
            buffers.next_active.as_ptr() as usize,
            buffers.next_active.capacity(),
        ),
        tier_memory_bytes: buffers.memory.size(),
        overflow_chain,
        overflow_reset_work: buffers.overflow_index.reset_work_units(),
    }
}

fn finalization_snapshot(
    ctx: &ScanContext,
    overflow_state_id: usize,
) -> FinalizationSnapshot {
    let tier = match &ctx.thread_store.buffers {
        Some(buffers) => tier_finalization_snapshot(buffers, overflow_state_id),
        _ => panic!("row-finalization test_case requires Compact or Standard"),
    };
    FinalizationSnapshot {
        current_row: ctx.scan_state.current_row,
        phase: ctx.scan_state.resume.name(),
        next_state_generation: ctx.thread_store.cur_gen,
        primary_slots: ctx
            .thread_store
            .buffers
            .as_ref()
            .unwrap()
            .next_primary_slot
            .clone(),
        generation_flags: ctx.thread_store.next_gen_flags.clone(),
        active_generation: ctx.thread_store.active_generation,
        tier,
        incumbent: format!("{:?}", ctx.scan_state.incumbent),
    }
}

fn expected_finalization_work(snapshot: &FinalizationSnapshot) -> usize {
    snapshot.tier.active_len + snapshot.tier.overflow_reset_work + 1
}

fn inject_valid_overflow(buffers: &mut ThreadBuffers, staged_idx: usize) -> usize {
    let state_id = buffers.next_active[staged_idx].state_id().index();
    try_reserve_accounted(
        &mut buffers.next_active,
        &buffers.memory,
        1,
        "test overflow",
    )
    .unwrap();
    let staged = &mut buffers.next_active[staged_idx];
    staged.registers_mut()[0] = STAGED_MARKER;
    let mut overflow = staged.clone_fork();
    overflow.registers_mut()[0] = OVERFLOW_MARKER;
    let overflow_idx = buffers.next_active.len();
    let keys = overflow_keys(&overflow, true, false);
    buffers.overflow_index.try_reserve_append(keys).unwrap();
    buffers.next_active.push(overflow);
    buffers.overflow_index.append_reserved(keys, overflow_idx);
    state_id
}

fn inject_row_finalization_overflow(ctx: &mut ScanContext) -> usize {
    let staged_idx = 0;
    match &mut ctx.thread_store.buffers {
        Some(buffers) => inject_valid_overflow(buffers, staged_idx),
        _ => panic!("row-finalization test_case requires Compact or Standard"),
    }
}

fn active_accumulator_values(
    ctx: &mut ScanContext,
) -> Vec<Option<datafusion::scalar::ScalarValue>> {
    let Some(buffers) = &mut ctx.thread_store.buffers else {
        panic!("wide managed test_case must use the accumulator tier");
    };
    assert_eq!(buffers.active.len(), 1);
    let state = &mut buffers.active[0];
    let position_histories = state.position_tracking().unwrap();
    assert!(position_histories.iter().all(|history| history.is_empty()));
    assert!(state.labeled_position_tracking().is_none());
    let mut accumulators = state
        .take_accumulators()
        .expect("active managed state must own its accumulator set");
    let values = accumulators
        .iter_mut()
        .map(|accumulator| {
            accumulator
                .as_mut()
                .map(|accumulator| accumulator.evaluate().unwrap())
        })
        .collect();
    state.put_accumulators(Some(accumulators));
    values
}

fn fresh_managed_accumulators(
    matcher: &crate::execution::matching::PatternMatcher,
) -> Vec<Option<Box<dyn datafusion::logical_expr::Accumulator>>> {
    matcher
        .program
        .aggregate_hot_tables()
        .factories
        .iter()
        .map(|factory| Some(factory.create_accumulator().unwrap()))
        .collect()
}

fn bool_test_provider(values: BooleanArray) -> MultiBatchBoolColumns {
    let rows = values.len();
    MultiBatchBoolColumns::with_offsets(
        vec![vec![BooleanArray::from(vec![false; rows])], vec![values]],
        vec![],
        vec![],
        vec![rows],
        vec![0],
    )
}

fn single_bool_test_data(
    schema: &Arc<Schema>,
) -> (BatchCollection, MultiBatchBoolColumns) {
    let values = BooleanArray::from(vec![true]);
    let batch =
        RecordBatch::try_new(Arc::clone(schema), vec![Arc::new(values.clone())]).unwrap();
    let input = BatchCollection::try_new(vec![batch], Arc::clone(schema)).unwrap();
    (input, bool_test_provider(values))
}

fn named_test_helper(
    with_navigation: bool,
) -> (
    Arc<CompiledAutomaton>,
    crate::execution::matching::PatternMatcher,
    BatchCollection,
    MultiBatchBoolColumns,
) {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "__mr_symbol_a",
        DataType::Boolean,
        false,
    )]));
    let normalized_pattern =
        NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
    let compiled =
        Arc::new(CompiledAutomaton::compile(&normalized_pattern, &["A".into()]).unwrap());
    use crate::core::vm::{NavSlotInfo, NavigationLayout, NavigationValueDomain};
    let layout = if with_navigation {
        RegisterLayout::builder(0, vec![])
            .navigation_inputs(
                vec![],
                vec![],
                Some(NavigationLayout {
                    num_nav_slots: 1,
                    last_slots: vec![NavSlotInfo {
                        symbol_idx: Some(0),
                        nav_slot: 0,
                        value_idx: 0,
                        domain: NavigationValueDomain::Classifier,
                    }],
                    ..Default::default()
                }),
            )
            .try_build()
            .unwrap()
    } else {
        RegisterLayout::default()
    };
    let programs = test_symbol_programs_with_vm_for_automaton(
        &compiled,
        &[],
        &[],
        vec![vec![]],
        layout,
    );
    let config = MatchRecognizeConfig::default();
    let matcher = build_test_matcher(
        Arc::clone(&schema),
        normalized_pattern,
        Arc::clone(&compiled),
        &config,
        move |input| input.symbols.symbol_programs = programs,
    )
    .unwrap();
    let (input, provider) = single_bool_test_data(&schema);
    (compiled, matcher, input, provider)
}

#[test]
fn failed_first_row_reuses_accounted_seed_capacity_for_the_next_candidate() {
    use crate::execution::matching::row_loop::thread_store::ThreadStore;
    use crate::execution::matching::row_loop::types::ActiveThread;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    let (compiled, mut matcher, input, _) = named_test_helper(false);
    matcher.force_generic_scan_for_test(true);
    let values = BooleanArray::from(vec![false; 2]);
    let batch =
        RecordBatch::try_new(Arc::clone(input.schema()), vec![Arc::new(values.clone())])
            .unwrap();
    let input =
        BatchCollection::try_new(vec![batch], Arc::clone(input.schema())).unwrap();
    let provider = bool_test_provider(values);
    let mut ctx = initialized_scan_context(&matcher);
    ctx.partition.partition_end_row = 2;

    // Isolate the thread buffers in an exactly sized pool; unrelated scan
    // scratch retains the context's own reservation.
    let n_states = compiled.nfa().state_count();
    let limit = size_of::<ActiveThread>() + n_states * size_of::<usize>();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
    let memory = Arc::new(MemoryConsumer::new("candidate-seed-test").register(&pool));
    let mut store = ThreadStore::try_new_with_state_memory(0, memory).unwrap();
    store
        .select_tier(matcher.resolve_active_tier(), n_states)
        .unwrap();
    ctx.thread_store.buffers = store.buffers.take();

    for row_idx in 0..2 {
        let mut session = test_session(&matcher, &provider, &input, &mut ctx);
        session.range.row_idx = row_idx;
        session.range.total_rows = 2;
        session.range.read_end_row = 2;
        assert_eq!(
            matcher.start_candidate_scan(session).unwrap(),
            ComputeStep::Complete
        );
        assert_eq!(ctx.scan_state.current_row, row_idx + 1);
        assert!(ctx.scan_state.incumbent.is_none());
        let buffers = ctx.thread_store.buffers.as_ref().unwrap();
        assert!(buffers.active.is_empty() && buffers.next_active.is_empty());
        assert_eq!(buffers.active.capacity(), 1);
        assert_eq!(buffers.next_active.capacity(), 0);
        let allocated = (buffers.active.capacity() + buffers.next_active.capacity())
            * size_of::<ActiveThread>()
            + buffers.next_primary_slot.capacity() * size_of::<usize>();
        assert_eq!(allocated, buffers.memory.size());
        assert_eq!(pool.reserved(), buffers.memory.size());
        assert_eq!(pool.reserved(), limit);
        ctx.discard_candidate_scan();
    }

    // Even if the seed slot is stranded in next_active, initialization must
    // enforce the pool limit before publishing a new seed.
    let buffers = ctx.thread_store.buffers.as_mut().unwrap();
    std::mem::swap(&mut buffers.active, &mut buffers.next_active);
    let error = matcher
        .initialize_partition_start_state(&mut test_session(
            &matcher, &provider, &input, &mut ctx,
        ))
        .unwrap_err();
    assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
    let buffers = ctx.thread_store.buffers.as_ref().unwrap();
    assert!(buffers.active.is_empty());
    assert_eq!(buffers.active.capacity(), 0);
    assert_eq!(pool.reserved(), buffers.memory.size());
    assert_eq!(pool.reserved(), limit);
    ctx.discard_candidate_scan();
    assert_eq!(
        ctx.thread_store.buffers.as_ref().unwrap().active.capacity(),
        1
    );
    drop(ctx);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn final_edge_move_commits_active_cursor_before_normal_governor_yield() {
    let (_, matcher, input, provider) = named_test_helper(true);
    let metrics_set = datafusion::physical_plan::metrics::ExecutionPlanMetricsSet::new();
    let metrics =
        crate::execution::metrics::PatternMetrics::new_stateful(&metrics_set, 0);
    let mut matcher = matcher.with_metrics(&metrics);
    matcher.force_generic_scan_for_test(true);

    let mut yielded = initialized_scan_context(&matcher);
    let mut first = test_session(&matcher, &provider, &input, &mut yielded);
    first.yield_policy = YieldPolicy::from_test_budget(1);
    assert_eq!(
        matcher.start_candidate_scan(first).unwrap(),
        ComputeStep::Yield
    );
    // Seed a live navigation frame on the source before its terminal edge.
    // The successor takes ownership of this frame and must release it when
    // acceptance retains only a path receipt.
    let memory = new_unbounded_state_memory();
    let layout = matcher.program.vm_program().packed_navigation_layout();
    let source = &mut yielded.thread_store.buffers.as_mut().unwrap().active[0];
    assert!(!source.is_consumed());
    source.nav_mut(layout, &memory).unwrap();
    assert!(!source.navigation_words().is_empty());
    assert!(yielded.thread_store.navigation_frame_count() > 0);
    assert!(yielded.scan_state.incumbent.is_none());
    let mut resumes = 0;
    while yielded
        .scan_state
        .resume
        .transition()
        .is_some_and(|frame| frame.loops().active_idx == 0)
    {
        if let Some(buffers) = &yielded.thread_store.buffers
            && let Some(pending) = buffers.pending_transition.as_ref()
        {
            assert!(buffers.active[pending.active_idx].is_consumed());
            assert!(
                yielded
                    .scan_state
                    .resume
                    .transition()
                    .unwrap()
                    .loops()
                    .active_identity()
                    .is_some()
            );
        }
        let mut session = test_session(&matcher, &provider, &input, &mut yielded);
        session.yield_policy = YieldPolicy::from_test_budget(1);
        assert_eq!(
            matcher.resume_candidate_scan(session).unwrap(),
            ComputeStep::Yield
        );
        resumes += 1;
        assert!(resumes < 32);
    }
    let loops = yielded.scan_state.resume.transition().unwrap().loops();
    assert_eq!(loops.active_idx, 1);
    assert!(loops.is_clean_unbound_active_cursor());
    // A terminal winner owns its path receipt, so its navigation is released.
    assert_eq!(yielded.thread_store.navigation_frame_count(), 0);

    loop {
        let mut session = test_session(&matcher, &provider, &input, &mut yielded);
        session.yield_policy = YieldPolicy::from_test_budget(1);
        match matcher.resume_candidate_scan(session).unwrap() {
            ComputeStep::Yield => resumes += 1,
            ComputeStep::Complete => break,
        }
        assert!(resumes < 32, "budget-one scan must keep making progress");
    }

    let mut baseline = initialized_scan_context(&matcher);
    assert_eq!(
        matcher
            .start_candidate_scan(test_session(
                &matcher,
                &provider,
                &input,
                &mut baseline,
            ))
            .unwrap(),
        ComputeStep::Complete
    );

    assert_eq!(
        candidate_signature(&yielded),
        candidate_signature(&baseline)
    );

    yielded.discard_candidate_scan();
    baseline.discard_candidate_scan();
    assert_eq!(yielded.thread_store.navigation_frame_count(), 0);
    assert_eq!(baseline.thread_store.navigation_frame_count(), 0);
}

#[test]
fn pending_consumed_history_verification_resumes_or_discards_without_repeating_the_edge()
{
    use crate::execution::matching::row_loop::scan::transition::TransitionDisposition;
    // The shared A successor must suspend while verifying identical deferred
    // histories from two ordered branches, before a reachable B predicate.
    let rows = 66;
    let branch =
        Pattern::Concat(vec![Pattern::Symbol(Symbol::Named("A".into())); rows - 1]);
    let pattern = NormalizedPattern::Ast(Pattern::Concat(vec![
        Pattern::Alternation(vec![branch.clone(), branch]),
        Pattern::Symbol(Symbol::Named("A".into())),
        Pattern::Symbol(Symbol::Named("B".into())),
    ]));
    let compiled = Arc::new(
        CompiledAutomaton::compile(&pattern, &["A".into(), "B".into()]).unwrap(),
    );
    assert!(compiled.has_alternations());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "__mr_symbol_a",
        DataType::Boolean,
        false,
    )]));
    let metrics_set = datafusion::physical_plan::metrics::ExecutionPlanMetricsSet::new();
    let metrics =
        crate::execution::metrics::PatternMetrics::new_stateful(&metrics_set, 0);
    let mut matcher = build_test_matcher(
        Arc::clone(&schema),
        pattern,
        Arc::clone(&compiled),
        &MatchRecognizeConfig::default(),
        |input| {
            input.symbols.symbol_programs = test_symbol_programs_with_vm_for_automaton(
                &compiled,
                &[],
                &[SymbolId::try_new(2, compiled.num_symbols()).unwrap()],
                vec![vec![], vec![]],
                RegisterLayout::empty_compact(0),
            );
        },
    )
    .unwrap()
    .with_metrics(&metrics);
    matcher.force_generic_scan_for_test(true);
    let values = BooleanArray::from(vec![true; rows + 1]);
    let input = BatchCollection::try_new(
        vec![
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(values.clone())])
                .unwrap(),
        ],
        schema,
    )
    .unwrap();
    let provider = MultiBatchBoolColumns::with_offsets(
        vec![
            vec![BooleanArray::from(vec![false; rows + 1])],
            vec![values],
            vec![BooleanArray::from(vec![false; rows + 1])],
        ],
        vec![],
        vec![],
        vec![rows + 1],
        vec![0],
    );
    let drive = |ctx: &mut ScanContext, start: bool, policy: YieldPolicy| {
        let mut session = test_session(&matcher, &provider, &input, ctx);
        session.range.row_idx = 1;
        session.range.total_rows = rows + 1;
        session.range.read_end_row = rows + 1;
        session.yield_policy = policy;
        if start {
            matcher.start_candidate_scan(session)
        } else {
            matcher.resume_candidate_scan(session)
        }
    };
    for discard in [false, true] {
        let initial_edges = metrics.accepted_edges.value();
        let mut ctx = initialized_scan_context(&matcher);
        let mut found = false;
        for poll in 0..4096 {
            let step =
                drive(&mut ctx, poll == 0, YieldPolicy::from_test_budget(1)).unwrap();
            if let Some(buffers) = &ctx.thread_store.buffers
                && let Some(pending) = &buffers.pending_transition
                && pending.source.path.is_some()
                && pending.completion.disposition == TransitionDisposition::ConsumeSource
            {
                assert_eq!(step, ComputeStep::Yield);
                let loops = ctx.scan_state.resume.transition().unwrap().loops();
                assert_eq!(loops.active_idx, pending.active_idx);
                assert!(loops.active_identity().is_some());
                assert!(buffers.active[pending.active_idx].is_consumed());
                assert!(buffers.active[pending.active_idx].path().is_none());
                assert!(
                    pending.active_idx > 0,
                    "real second active state must own the consumed history check"
                );
                assert_eq!(
                    ctx.thread_store.min_match_start_row_for_tier(),
                    Some(AbsoluteRow::new(1))
                );
                assert!(pending.candidate.as_ref().unwrap().path().is_some());
                found = true;
                break;
            }
            assert_eq!(
                step,
                ComputeStep::Yield,
                "must reach a suspended consumed comparison"
            );
        }
        assert!(found);
        if !discard {
            let mut complete = false;
            for _ in 0..4096 {
                match drive(&mut ctx, false, YieldPolicy::from_test_budget(1)).unwrap() {
                    ComputeStep::Yield => {}
                    ComputeStep::Complete => {
                        complete = true;
                        break;
                    }
                }
            }
            assert!(complete);
            let resumed_edges = metrics.accepted_edges.value();
            let mut baseline = initialized_scan_context(&matcher);
            assert_eq!(
                drive(&mut baseline, true, YieldPolicy::Disabled).unwrap(),
                ComputeStep::Complete
            );
            assert_eq!(candidate_signature(&ctx), candidate_signature(&baseline));
            assert_eq!(
                metrics.accepted_edges.value() - resumed_edges,
                resumed_edges - initial_edges
            );
            baseline.discard_candidate_scan();
        }
        ctx.discard_candidate_scan();
        assert_eq!(ctx.thread_store.navigation_frame_count(), 0);
        assert!(!ctx.thread_store.has_in_flight_states_for_tier());
    }
}

fn test_session<'a, 'ctx>(
    matcher: &'a crate::execution::matching::PatternMatcher,
    provider: &'a MultiBatchBoolColumns,
    input: &'a BatchCollection,
    ctx: &'ctx mut ScanContext,
) -> RowLoopSession<'a, 'ctx> {
    RowLoopSession {
        program: matcher.program.base_variant().as_ref(),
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

fn bind_test_identity(
    ctx: &mut ScanContext,
    matcher: &crate::execution::matching::PatternMatcher,
) {
    ctx.partition.logical = Some(
        crate::execution::matching::row_loop::state::LogicalPartitionBinding {
            partition_id: MatchPartitionId::new(0),

            key: crate::execution::matching::shared_empty_partition_key().into(),
        },
    );
    ctx.bind_execution_identity(ExecutionPartitionId::new(0), matcher.program_id())
        .unwrap();
}

fn activate_test_program(
    ctx: &mut ScanContext,
    matcher: &crate::execution::matching::PatternMatcher,
) {
    ctx.install_active_variant(
        crate::execution::matching::row_loop::continuation::ActiveVariant::base(
            matcher.program.base_variant(),
        ),
    )
    .expect("test active variant generation should allocate");
}

fn initialized_scan_context(
    matcher: &crate::execution::matching::PatternMatcher,
) -> ScanContext {
    let compiled = matcher.program.base_variant().automaton();
    let mut context =
        ScanContext::new(compiled.nfa().state_count(), compiled.num_symbols(), 1);
    bind_test_identity(&mut context, matcher);
    activate_test_program(&mut context, matcher);
    context
}

#[test]
fn candidate_entry_points_enforce_slot_lifecycle_and_clean_failed_start() {
    let (compiled, matcher, input, provider) = named_test_helper(false);
    let mut ctx =
        ScanContext::new(compiled.nfa().state_count(), compiled.num_symbols(), 1);
    bind_test_identity(&mut ctx, &matcher);

    let error = matcher
        .start_candidate_scan(test_session(&matcher, &provider, &input, &mut ctx))
        .expect_err("publishing a continuation without a program must fail");
    assert!(error.to_string().contains("active executable variant"));
    assert!(!ctx.has_live_continuation() && !ctx.has_active_states());

    candidate_start_test::verify_failed_start_is_lazy();

    activate_test_program(&mut ctx, &matcher);
    matcher
        .start_candidate_scan(test_session(&matcher, &provider, &input, &mut ctx))
        .unwrap();
    assert!(ctx.has_live_continuation());

    let error = matcher
        .start_candidate_scan(test_session(&matcher, &provider, &input, &mut ctx))
        .expect_err("a second start cannot replace a live candidate");
    assert!(error.to_string().contains("another candidate is live"));
}

#[test]
fn direct_predicate_work_scan_cancellation_is_atomic_and_retryable() {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "__mr_symbol_a",
        DataType::Boolean,
        false,
    )]));
    let normalized_pattern =
        NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
    let compiled =
        Arc::new(CompiledAutomaton::compile(&normalized_pattern, &["A".into()]).unwrap());
    // A full tree with 256 leaves and one NOT reaches both the 512 source-node
    // ceiling and the 768-operation budget. Every AND has a true left operand.
    let mut leaves = vec![datafusion::logical_expr::lit(true); 256];
    leaves[0] = datafusion::logical_expr::Expr::Not(Box::new(
        datafusion::logical_expr::lit(false),
    ));
    while leaves.len() > 1 {
        leaves = leaves
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[left, right]| left.clone().and(right.clone()))
            .collect();
    }
    let plan = predicate_test_helper::compile(leaves.pop().unwrap(), &[], vec![]);
    let max_work = crate::planning::predicate::PredicateProgramLimits::MAX.max_operations;
    let predicate_calls = Arc::new(AtomicUsize::new(0));
    let predicate: Arc<dyn PhysicalExpr> = Arc::new(CountingBoolExpr::returning(
        Arc::clone(&predicate_calls),
        true,
    ));
    let abort = Arc::new(AtomicBool::new(false));
    let metrics_set = datafusion::physical_plan::metrics::ExecutionPlanMetricsSet::new();
    let metrics =
        crate::execution::metrics::PatternMetrics::new_stateful(&metrics_set, 0);
    let runtime_a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let symbol_programs = SymbolProgramTable::try_new(
        vec![
            UserSymbolProgram::try_new(
                runtime_a,
                SymbolEvalMode::Incremental,
                Some(predicate),
                None,
                Vec::new(),
                Some(plan),
            )
            .unwrap(),
        ],
        RegisterLayout::empty_compact(0),
    )
    .unwrap();
    let matcher = build_test_matcher(
        Arc::clone(&schema),
        normalized_pattern,
        Arc::clone(&compiled),
        &MatchRecognizeConfig::default(),
        move |input| {
            input.symbols.symbol_programs = symbol_programs;
        },
    )
    .unwrap()
    .with_metrics(&metrics)
    .with_abort_signal(Arc::clone(&abort));

    let (input, provider) = single_bool_test_data(&schema);
    let mut ctx = initialized_scan_context(&matcher);
    ctx.scan_state
        .governor
        .bind_cancellation_policy(
            CancellationPolicy::try_from_configured(1_000_000, 0).unwrap(),
        )
        .unwrap();
    let mut first = test_session(&matcher, &provider, &input, &mut ctx);
    first.yield_policy = YieldPolicy::from_test_budget(1);
    assert_eq!(
        matcher.start_candidate_scan(first).unwrap(),
        ComputeStep::Yield
    );
    let before = candidate_signature(&ctx);
    let live_navigation = ctx.thread_store.navigation_frame_count();
    let before_epoch = ctx.scan_state.governor.progress_epoch_for_observation();
    ctx.scan_state
        .governor
        .set_work_until_cancel_poll_for_test(max_work);
    abort.store(true, Ordering::SeqCst);

    let error = matcher
        .resume_candidate_scan(test_session(&matcher, &provider, &input, &mut ctx))
        .expect_err("the completed maximum-work predicate must observe cancellation");
    assert!(error.to_string().contains("cancelled"), "{error}");
    assert_eq!(
        ctx.scan_state.governor.progress_epoch_for_observation() - before_epoch,
        max_work as u64
    );
    assert_eq!(candidate_signature(&ctx), before);
    assert_eq!(ctx.thread_store.navigation_frame_count(), live_navigation);
    assert!(ctx.has_live_continuation());
    assert!(ctx.has_active_states());
    assert_eq!(predicate_calls.load(Ordering::SeqCst), 0);

    abort.store(false, Ordering::SeqCst);
    let retry = matcher
        .resume_candidate_scan(test_session(&matcher, &provider, &input, &mut ctx))
        .unwrap();
    let retry_signature = candidate_signature(&ctx);

    let mut baseline = initialized_scan_context(&matcher);
    baseline
        .scan_state
        .governor
        .bind_cancellation_policy(
            CancellationPolicy::try_from_configured(1_000_000, 0).unwrap(),
        )
        .unwrap();
    let baseline_step = matcher
        .start_candidate_scan(test_session(&matcher, &provider, &input, &mut baseline))
        .unwrap();

    assert_eq!(retry, baseline_step);
    assert_eq!(retry_signature, candidate_signature(&baseline));
    assert_eq!(predicate_calls.load(Ordering::SeqCst), 0);
}

struct RowFinalizationHarness {
    compiled: Arc<CompiledAutomaton>,
    matcher: crate::execution::matching::PatternMatcher,
    input: BatchCollection,
    provider: MultiBatchBoolColumns,
    abort: Arc<AtomicBool>,
}

impl RowFinalizationHarness {
    fn new(vm_tier: VmTier) -> Self {
        let abort = Arc::new(AtomicBool::new(false));
        let schema = Arc::new(Schema::new(vec![
            Field::new("__mr_symbol_a", DataType::Boolean, false),
            Field::new("__mr_symbol_b", DataType::Boolean, false),
        ]));
        let normalized_pattern = NormalizedPattern::Ast(Pattern::Concat(vec![
            Pattern::Symbol(Symbol::Named("A".into())),
            Pattern::Symbol(Symbol::Named("B".into())),
        ]));
        let compiled = Arc::new(
            CompiledAutomaton::compile(&normalized_pattern, &["A".into(), "B".into()])
                .unwrap(),
        );
        let symbol_programs = test_symbol_programs_with_vm_for_automaton(
            compiled.as_ref(),
            &[],
            &[],
            vec![Vec::new(), Vec::new()],
            RegisterLayout::builder(0, vec![])
                .vm_tier(vm_tier)
                .try_build()
                .unwrap(),
        );
        let mut matcher = build_test_matcher(
            Arc::clone(&schema),
            normalized_pattern,
            Arc::clone(&compiled),
            &MatchRecognizeConfig::default(),
            move |input| {
                input.symbols.symbol_programs = symbol_programs;
            },
        )
        .unwrap()
        .with_abort_signal(Arc::clone(&abort));
        matcher.force_generic_scan_for_test(true);
        let a = BooleanArray::from(vec![true]);
        let b = BooleanArray::from(vec![false]);
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(a.clone()), Arc::new(b.clone())],
        )
        .unwrap();
        let input = BatchCollection::try_new(vec![batch], Arc::clone(&schema)).unwrap();
        let provider = MultiBatchBoolColumns::with_offsets(
            vec![vec![BooleanArray::from(vec![false])], vec![a], vec![b]],
            vec![],
            vec![],
            vec![1],
            vec![0],
        );
        Self {
            compiled,
            matcher,
            input,
            provider,
            abort,
        }
    }

    fn session<'a, 'ctx>(
        &'a self,
        ctx: &'ctx mut ScanContext,
    ) -> RowLoopSession<'a, 'ctx> {
        test_session(&self.matcher, &self.provider, &self.input, ctx)
    }

    fn resume(&self, ctx: &mut ScanContext) -> datafusion::common::Result<ComputeStep> {
        self.matcher.resume_candidate_scan(self.session(ctx))
    }

    fn paused_context(&self) -> (ScanContext, usize) {
        let mut ctx = ScanContext::new(
            self.compiled.nfa().state_count(),
            self.compiled.num_symbols(),
            1,
        );
        bind_test_identity(&mut ctx, &self.matcher);
        activate_test_program(&mut ctx, &self.matcher);
        ctx.scan_state
            .governor
            .bind_cancellation_policy(
                CancellationPolicy::try_from_configured(1_000_000, 0).unwrap(),
            )
            .unwrap();
        let mut first = self.session(&mut ctx);
        first.yield_policy = YieldPolicy::from_test_budget(1);
        assert_eq!(
            self.matcher.start_candidate_scan(first).unwrap(),
            ComputeStep::Yield,
        );
        while ctx
            .thread_store
            .buffers
            .as_ref()
            .unwrap()
            .next_active
            .is_empty()
        {
            let mut next = self.session(&mut ctx);
            next.yield_policy = YieldPolicy::from_test_budget(1);
            assert_eq!(
                self.matcher.resume_candidate_scan(next).unwrap(),
                ComputeStep::Yield,
            );
        }
        assert!(ctx.scan_state.resume.is_transitions());
        // Traversal is complete; keep the transition frame for atomic publication.
        let active_len = ctx.thread_store.buffers.as_ref().unwrap().active.len();
        ctx.scan_state
            .resume
            .transition_mut()
            .unwrap()
            .loops_mut()
            .active_idx = active_len;
        let overflow_state_id = inject_row_finalization_overflow(&mut ctx);
        (ctx, overflow_state_id)
    }

    fn resume_to_after(
        &self,
        ctx: &mut ScanContext,
        overflow_state_id: usize,
    ) -> (u64, FinalizationSnapshot) {
        let epoch = ctx.scan_state.governor.progress_epoch_for_observation();
        let mut session = self.session(ctx);
        session.yield_policy = YieldPolicy::from_test_budget(1);
        assert_eq!(
            self.matcher.resume_candidate_scan(session).unwrap(),
            ComputeStep::Yield
        );
        (
            ctx.scan_state.governor.progress_epoch_for_observation() - epoch,
            finalization_snapshot(ctx, overflow_state_id),
        )
    }
}

#[test]
fn row_finalization_atomic_publication_cancels_and_retries_exactly() {
    for vm_tier in [VmTier::Compact, VmTier::Standard] {
        let test_case = RowFinalizationHarness::new(vm_tier);
        let (mut ctx, overflow_state_id) = test_case.paused_context();
        let before = finalization_snapshot(&ctx, overflow_state_id);
        assert_eq!((before.tier.active_len, before.tier.staged_len,), (1, 2));
        assert!(before.tier.overflow_reset_work >= 1);
        assert_eq!(before.tier.overflow_chain, [1]);
        assert!(ctx.scan_state.incumbent.is_none());
        let publication_work = expected_finalization_work(&before);
        assert!(publication_work > 0);
        let before_generation = ctx.thread_store.active_generation.get();
        test_case.abort.store(true, Ordering::SeqCst);
        for cancel_after in [1, publication_work - 1, publication_work] {
            let before_epoch = ctx.scan_state.governor.progress_epoch_for_observation();
            ctx.scan_state
                .governor
                .set_work_until_cancel_poll_for_test(cancel_after);
            let error = test_case
                .resume(&mut ctx)
                .expect_err("atomic-publication accounting must cancel");
            assert!(error.to_string().contains("cancelled"), "{error}");
            assert_eq!(
                ctx.scan_state.governor.progress_epoch_for_observation() - before_epoch,
                publication_work as u64
            );
            assert_eq!(finalization_snapshot(&ctx, overflow_state_id), before);
        }

        test_case.abort.store(false, Ordering::SeqCst);
        let (retry_work, published) =
            test_case.resume_to_after(&mut ctx, overflow_state_id);
        assert_eq!(
            retry_work, publication_work as u64,
            "the completed row must be charged before the post-publication yield"
        );
        assert_eq!(ctx.scan_state.current_row, 1);
        assert_eq!(published.tier.active_storage, before.tier.staged_storage);
        assert_eq!(published.tier.staged_storage, before.tier.active_storage);
        assert_eq!(
            published.tier.tier_memory_bytes,
            before.tier.tier_memory_bytes
        );
        assert_eq!(
            ctx.thread_store.active_generation.get(),
            before_generation + 1
        );
        assert_eq!(
            published.tier.active_markers,
            [STAGED_MARKER, OVERFLOW_MARKER],
            "successors must preserve exact emission order"
        );
        assert_eq!(
            (
                published.tier.active_len,
                published.tier.staged_len,
                published.tier.overflow_reset_work,
            ),
            (2, 0, 0)
        );
        assert!(published.tier.overflow_chain.is_empty());
        assert_eq!(published.tier.staged_len, 0);
        assert!(ctx.scan_state.incumbent.is_none());
        let retry_logical = published.without_allocation_identity();

        let (mut baseline, baseline_overflow_state) = test_case.paused_context();
        assert_eq!(baseline_overflow_state, overflow_state_id);
        let baseline_before = finalization_snapshot(&baseline, baseline_overflow_state);
        let baseline_publication_work = expected_finalization_work(&baseline_before);
        let (baseline_work, baseline_after) =
            test_case.resume_to_after(&mut baseline, baseline_overflow_state);
        assert_eq!(baseline_work, baseline_publication_work as u64);
        assert_eq!(baseline_after.without_allocation_identity(), retry_logical);
    }
}

#[test]
fn resume_uses_the_thread_tier_owned_by_the_continuation() {
    let (compiled, matcher, input, provider) = named_test_helper(false);
    let mut ctx = initialized_scan_context(&matcher);
    assert_eq!(matcher.resolve_active_tier(), ActiveTier::Standard);
    ctx.thread_store
        .select_tier(ActiveTier::Compact, compiled.nfa().state_count())
        .unwrap();
    let initial = matcher
        .initial_active_thread(
            matcher.program.base_variant(),
            compiled.nfa().start_state(),
            AbsoluteRow::ZERO,
            ctx.thread_store.state_memory(),
        )
        .unwrap();
    let Some(buffers) = &mut ctx.thread_store.buffers else {
        unreachable!("the test selected the compact thread tier")
    };
    buffers.active.push(initial);
    ctx.thread_store.active_generation = ctx.thread_store.active_generation.next();
    ctx.begin_continuation(
        AbsoluteRow::ZERO,
        AbsoluteRow::ZERO,
        AbsoluteRow::new(1),
        0,
        false,
        false,
    )
    .unwrap();

    matcher
        .resume_candidate_scan(test_session(&matcher, &provider, &input, &mut ctx))
        .unwrap();

    assert_eq!(ctx.thread_store.selected_tier(), Some(ActiveTier::Compact));
}

fn evaluate_wide_arguments(
    engine: &mut AggregateEngine<'_, '_>,
    report: &mut dyn FnMut(usize) -> datafusion::common::Result<()>,
) -> datafusion::common::Result<()> {
    use crate::execution::common::progress::CoarseWorkCounter;
    use crate::execution::matching::row_loop::provider::ValueProvider;

    let programs = engine.matcher.program.aggregate_programs();
    let mut provider = ValueProvider::Row {
        arguments: &mut engine.state.scratch.pre_evaluated_aggs,
        argument_memory: &engine.state.argument_memory,
        programs,
        cached_batch: &mut engine.cached_batch,
        input: engine.input_buffer,
        location: engine.cached_batch_location.unwrap(),
        symbol_id: None,
        symbol_name_arrays: &[],
    };
    let mut work = CoarseWorkCounter::new();
    let result = programs.iter().try_for_each(|program| {
        provider
            .evaluate_args(program.id(), &mut work, report)
            .map(|_| ())
    });
    work.finish_result(result, report)
}

#[test]
fn wide_aggregate_arguments_reuse_slots_and_preserve_primary_error() {
    let WideAggregateHarness {
        schema,
        matcher,
        batch,
        calls,
        ..
    } = wide_aggregate_harness(None, false);
    let input = BatchCollection::try_new(vec![batch], Arc::clone(&schema)).unwrap();
    let mut state = AggregateEngineState::default();
    let mut engine = AggregateEngine::new(
        &matcher,
        matcher.program.base_variant(),
        &input,
        &matcher.program.aggregate_hot_tables().columns,
        &mut state,
        0,
        0,
        0,
        1,
    );
    let mut reports = Vec::new();
    engine
        .update_row(0, 1, 0, &mut |units| {
            reports.push(units);
            Ok(())
        })
        .unwrap();

    assert_eq!(reports, [64, 64, 5]);
    assert!(engine.cached_batch.is_none());
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    reports.clear();
    evaluate_wide_arguments(&mut engine, &mut |units| {
        reports.push(units);
        Ok(())
    })
    .unwrap();
    assert_eq!(reports, [WIDE_AGGREGATE_COLUMNS, 64, 64, 5]);
    assert!(engine.cached_batch.is_some());
    assert_eq!(calls.load(Ordering::SeqCst), WIDE_AGGREGATE_PROGRAMS);
    evaluate_wide_arguments(&mut engine, &mut |_| {
        panic!("cached arguments should require no new work")
    })
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), WIDE_AGGREGATE_PROGRAMS);
    let argument_containers = engine
        .state
        .scratch
        .pre_evaluated_aggs
        .iter()
        .map(|arguments| (arguments.as_ptr(), arguments.capacity()))
        .collect::<Vec<_>>();
    engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();
    assert!(engine.cached_batch.is_none());
    evaluate_wide_arguments(&mut engine, &mut |_| Ok(())).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), WIDE_AGGREGATE_PROGRAMS * 2);
    assert_eq!(
        engine
            .state
            .scratch
            .pre_evaluated_aggs
            .iter()
            .map(|arguments| (arguments.as_ptr(), arguments.capacity()))
            .collect::<Vec<_>>(),
        argument_containers
    );
    drop(engine);

    let WideAggregateHarness {
        schema,
        matcher,
        batch,
        calls,
        ..
    } = wide_aggregate_harness(Some(63), false);
    let input = BatchCollection::try_new(vec![batch], Arc::clone(&schema)).unwrap();
    let mut state = AggregateEngineState::default();
    let mut engine = AggregateEngine::new(
        &matcher,
        matcher.program.base_variant(),
        &input,
        &matcher.program.aggregate_hot_tables().columns,
        &mut state,
        0,
        0,
        0,
        1,
    );
    engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();
    let mut reports = Vec::new();
    let error = evaluate_wide_arguments(&mut engine, &mut |units| {
        reports.push(units);
        Err(DataFusionError::Internal(
            "injected accounting cancellation".into(),
        ))
    })
    .expect_err("the first argument reader must charge the batch slice");
    assert!(
        error
            .to_string()
            .contains("injected accounting cancellation")
    );
    assert_eq!(reports, [WIDE_AGGREGATE_COLUMNS]);
    assert!(engine.cached_batch.is_none());
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    reports.clear();
    let error = evaluate_wide_arguments(&mut engine, &mut |units| {
        reports.push(units);
        if units == WIDE_AGGREGATE_COLUMNS {
            return Ok(());
        }
        Err(DataFusionError::Internal(
            "injected accounting cancellation".into(),
        ))
    })
    .expect_err("the 64th opaque expression call must fail");

    assert!(
        error
            .to_string()
            .contains("counting physical expression failure"),
        "{error}"
    );
    assert_eq!(reports, [WIDE_AGGREGATE_COLUMNS, 64]);
    assert_eq!(calls.load(Ordering::SeqCst), 64);
    assert!(engine.state.scratch.pre_evaluated_aggs[63].is_empty());
}

#[test]
fn wide_shared_accumulator_clone_reports_and_retries_without_debt() {
    let WideAggregateHarness { matcher, .. } = wide_aggregate_harness(None, false);
    let values = Arc::new(Int64Array::from(vec![7])) as ArrayRef;
    let mut accumulators = fresh_managed_accumulators(&matcher);
    for accumulator in accumulators.iter_mut().flatten() {
        accumulator.update_batch(&[Arc::clone(&values)]).unwrap();
    }
    let accumulators =
        AccumulatorSet::try_new(accumulators, &new_unbounded_state_memory()).unwrap();
    let source = SharedAccumulatorSet::Owned(accumulators);
    let (source, cancelled_source) = source.fork();
    let abort = AtomicBool::new(true);
    let mut governor =
        crate::execution::matching::row_loop::state::WorkGovernor::default();
    governor
        .bind_cancellation_policy(
            CancellationPolicy::try_from_configured(COARSE_WORK_BATCH_SIZE, 0).unwrap(),
        )
        .unwrap();
    let mut cancelled_reports = Vec::new();
    let error = cancelled_source
        .into_owned(
            &matcher.program.aggregate_hot_tables().factories,
            &mut |units| {
                cancelled_reports.push(units);
                governor.record_completed(units, || abort.load(Ordering::SeqCst))
            },
        )
        .expect_err("the first shared clone batch must observe cancellation");
    assert!(error.to_string().contains("cancelled"), "{error}");
    // The work report fails after taking the tenth accumulator's state.
    // Its two creates, conversion and two merges must finish restoration.
    assert_eq!(cancelled_reports, [COARSE_WORK_BATCH_SIZE, 5]);

    abort.store(false, Ordering::SeqCst);
    let mut retry_reports = Vec::new();
    let (source, retry_source) = source.fork();
    let mut retry = retry_source
        .into_owned(
            &matcher.program.aggregate_hot_tables().factories,
            &mut |units| {
                retry_reports.push(units);
                governor.record_completed(units, || abort.load(Ordering::SeqCst))
            },
        )
        .unwrap();
    let (tail, chunks) = retry_reports.split_last().unwrap();
    assert!(chunks.iter().all(|&units| units == COARSE_WORK_BATCH_SIZE));
    assert_eq!(*tail, 35);
    assert_eq!(
        governor.progress_epoch_for_observation(),
        (COARSE_WORK_BATCH_SIZE + 5 + WIDE_AGGREGATE_PROGRAMS * 7) as u64
    );
    assert_eq!(retry.len(), WIDE_AGGREGATE_PROGRAMS);
    assert!(retry.iter_mut().all(|accumulator| {
        accumulator
            .as_mut()
            .unwrap()
            .evaluate()
            .is_ok_and(|value| value == datafusion::scalar::ScalarValue::Int64(Some(1)))
    }));

    for accumulator in retry.iter_mut().flatten() {
        accumulator.update_batch(&[Arc::clone(&values)]).unwrap();
        assert_eq!(
            accumulator.evaluate().unwrap(),
            datafusion::scalar::ScalarValue::Int64(Some(2))
        );
    }

    let mut source_owned = source
        .into_owned(
            &matcher.program.aggregate_hot_tables().factories,
            &mut |_| Ok(()),
        )
        .unwrap();
    assert_eq!(source_owned.len(), WIDE_AGGREGATE_PROGRAMS);
    assert!(
        source_owned.iter_mut().all(|accumulator| {
            accumulator.as_mut().unwrap().evaluate().is_ok_and(|value| {
                value == datafusion::scalar::ScalarValue::Int64(Some(1))
            })
        }),
        "failed shared cloning must leave the source state unchanged"
    );
}

#[test]
fn cancelled_wide_row_preparation_retries_before_frame_publication() {
    let WideAggregateHarness {
        schema,
        matcher,
        batch,
        calls,
        abort,
        predicate_calls,
        ..
    } = wide_aggregate_harness(None, false);
    let input = BatchCollection::try_new(vec![batch], Arc::clone(&schema)).unwrap();
    let provider = bool_test_provider(BooleanArray::from(vec![true]));
    let mut ctx = initialized_scan_context(&matcher);
    ctx.scan_state
        .governor
        .bind_cancellation_policy(
            CancellationPolicy::try_from_configured(
                WIDE_PREPARATION_CANCELLATION_INTERVAL,
                0,
            )
            .unwrap(),
        )
        .unwrap();

    abort.store(true, Ordering::SeqCst);
    let error = matcher
        .start_candidate_scan(test_session(&matcher, &provider, &input, &mut ctx))
        .expect_err("the first argument-slot batch must observe cancellation");
    assert!(error.to_string().contains("cancelled"), "{error}");
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(predicate_calls.load(Ordering::SeqCst), 0);
    assert!(
        ctx.scan_state.resume.is_start_row(),
        "transition cursors must not publish before row preparation succeeds"
    );
    assert!(ctx.scan_state.incumbent.is_none());
    assert!(ctx.has_live_continuation());
    assert!(ctx.has_active_states());
    assert_eq!(ctx.aggregation.define_cache_state.define_cache_gen, 0);
    assert_eq!(ctx.aggregation.debug_counters.row_preparations, 1);
    assert_eq!(
        ctx.scan_state.governor.progress_epoch_for_observation(),
        (WIDE_PREPARATION_CANCELLATION_INTERVAL + 1) as u64,
        "cancellation must fire at the first completed unit beyond the configured interval"
    );
    let prepared = &ctx.aggregation.scratch.pre_evaluated_aggs;
    assert_eq!(prepared.len(), COARSE_WORK_BATCH_SIZE);
    assert!(prepared.iter().all(Vec::is_empty));

    abort.store(false, Ordering::SeqCst);
    let retry_step = matcher
        .resume_candidate_scan(test_session(&matcher, &provider, &input, &mut ctx))
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), WIDE_AGGREGATE_PROGRAMS);
    assert_eq!(predicate_calls.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.aggregation.debug_counters.row_preparations, 2);
    let scratch = &ctx.aggregation.scratch;
    assert_eq!(scratch.pre_evaluated_aggs.len(), WIDE_AGGREGATE_PROGRAMS);
    for arguments in &scratch.pre_evaluated_aggs {
        assert_eq!(arguments.len(), 1);
        let array = arguments[0]
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        assert_eq!(array.len(), 1);
        assert!(!array.is_null(0) && array.value(0));
    }
    assert_eq!(
        scratch.scratch_agg_results,
        vec![datafusion::scalar::ScalarValue::Int64(Some(1)); WIDE_AGGREGATE_PROGRAMS]
    );

    calls.store(0, Ordering::SeqCst);
    predicate_calls.store(0, Ordering::SeqCst);
    let mut baseline_ctx = initialized_scan_context(&matcher);
    baseline_ctx
        .scan_state
        .governor
        .bind_cancellation_policy(
            CancellationPolicy::try_from_configured(
                WIDE_PREPARATION_CANCELLATION_INTERVAL,
                0,
            )
            .unwrap(),
        )
        .unwrap();
    let baseline_step = matcher
        .start_candidate_scan(test_session(
            &matcher,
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
    assert_eq!(
        ctx.aggregation.scratch.scratch_agg_results,
        baseline_ctx.aggregation.scratch.scratch_agg_results
    );
    assert_eq!(calls.load(Ordering::SeqCst), WIDE_AGGREGATE_PROGRAMS);
}

fn assert_cancelled_forked_successor(
    cancel_after: usize,
    expected_partial_results: usize,
    expected_predicate_calls: usize,
) {
    let WideAggregateHarness {
        schema,
        matcher,
        batch,
        calls,
        abort,
        predicate_calls,
        ..
    } = wide_aggregate_harness(None, true);
    let input = BatchCollection::try_new(vec![batch], Arc::clone(&schema)).unwrap();
    let provider = bool_test_provider(BooleanArray::from(vec![true]));
    let mut ctx = initialized_scan_context(&matcher);
    ctx.scan_state
        .governor
        .bind_cancellation_policy(
            CancellationPolicy::try_from_configured(1_000_000, 0).unwrap(),
        )
        .unwrap();
    let mut first = test_session(&matcher, &provider, &input, &mut ctx);
    first.yield_policy = YieldPolicy::from_test_budget(1);
    let step = matcher.start_candidate_scan(first).unwrap();
    assert_eq!(step, ComputeStep::Yield);
    assert!(ctx.scan_state.resume.is_transitions());
    assert_eq!(predicate_calls.load(Ordering::SeqCst), 0);
    assert_eq!(ctx.thread_store.navigation_frame_count(), 0);
    assert_eq!(
        active_accumulator_values(&mut ctx),
        vec![None; WIDE_AGGREGATE_PROGRAMS]
    );
    assert!(ctx.aggregation.scratch.scratch_agg_results.is_empty());
    // A? retains the source's empty-path acceptance and forks its A successor.

    ctx.scan_state
        .governor
        .set_work_until_cancel_poll_for_test(cancel_after);
    let before_cancel_epoch = ctx.scan_state.governor.progress_epoch_for_observation();
    abort.store(true, Ordering::SeqCst);
    let error = matcher
        .resume_candidate_scan(test_session(&matcher, &provider, &input, &mut ctx))
        .expect_err("managed successor work must observe cancellation");
    assert!(error.to_string().contains("cancelled"), "{error}");
    let completed_work =
        ctx.scan_state.governor.progress_epoch_for_observation() - before_cancel_epoch;
    assert!(completed_work >= cancel_after as u64);
    assert!(completed_work < (cancel_after + COARSE_WORK_BATCH_SIZE) as u64);
    let actual_predicate_calls = predicate_calls.load(Ordering::SeqCst);
    assert_eq!(actual_predicate_calls, expected_predicate_calls);
    assert!(ctx.scan_state.resume.is_transitions());
    assert!(ctx.has_active_states());
    assert_eq!(ctx.thread_store.navigation_frame_count(), 0);
    assert_eq!(
        active_accumulator_values(&mut ctx),
        vec![None; WIDE_AGGREGATE_PROGRAMS]
    );
    assert_eq!(
        ctx.aggregation.scratch.scratch_agg_results.len(),
        expected_partial_results
    );

    abort.store(false, Ordering::SeqCst);
    let retry_step = matcher
        .resume_candidate_scan(test_session(&matcher, &provider, &input, &mut ctx))
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), WIDE_AGGREGATE_PROGRAMS);
    let actual_predicate_calls = predicate_calls.load(Ordering::SeqCst);
    assert_eq!(actual_predicate_calls, expected_predicate_calls + 1);
    assert_eq!(
        ctx.aggregation.scratch.scratch_agg_results,
        vec![datafusion::scalar::ScalarValue::Int64(Some(1)); WIDE_AGGREGATE_PROGRAMS]
    );

    predicate_calls.store(0, Ordering::SeqCst);
    let mut baseline_ctx = initialized_scan_context(&matcher);
    baseline_ctx
        .scan_state
        .governor
        .bind_cancellation_policy(
            CancellationPolicy::try_from_configured(1_000_000, 0).unwrap(),
        )
        .unwrap();
    let baseline_step = matcher
        .start_candidate_scan(test_session(
            &matcher,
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
    assert_eq!(
        ctx.aggregation.scratch.scratch_agg_results,
        baseline_ctx.aggregation.scratch.scratch_agg_results
    );
    assert_eq!(predicate_calls.load(Ordering::SeqCst), 1);
    assert!(
        ctx.thread_store.position_history_bytes() > 0,
        "real accepted-row history must be pool-accounted"
    );
    ctx.discard_candidate_scan();
    assert_eq!(ctx.thread_store.position_history_bytes(), 0);
}

#[test]
fn short_candidate_history_reservation_is_independent_of_start_row() {
    const LATE_START: usize = 64;
    let WideAggregateHarness {
        schema,
        matcher,
        batch,
        ..
    } = wide_aggregate_harness(None, true);
    let input = BatchCollection::try_new(vec![batch; LATE_START + 1], schema).unwrap();
    let provider = bool_test_provider(BooleanArray::from(vec![true; LATE_START + 1]));

    let [early, late] = [0, LATE_START].map(|start| {
        let read_end = start + 1;
        let provider =
            MultiBatchBoolColumns::for_range(provider.backing(), 0, read_end).unwrap();
        let drive = |ctx: &mut ScanContext, resume: bool| {
            let row = if resume {
                ctx.scan_state.current_row
            } else {
                start
            };
            let mut session = test_session(&matcher, &provider, &input, ctx);
            session.range.row_idx = row;
            session.range.total_rows = read_end + 1;
            session.range.read_end_row = read_end;
            session.range.has_virtual_row = true;
            session.yield_policy = if resume {
                YieldPolicy::Disabled
            } else {
                YieldPolicy::from_test_budget(1)
            };
            if resume {
                matcher.resume_candidate_scan(session)
            } else {
                matcher.start_candidate_scan(session)
            }
        };

        let mut ctx = initialized_scan_context(&matcher);
        assert_eq!(drive(&mut ctx, false).unwrap(), ComputeStep::Yield);
        assert_eq!(drive(&mut ctx, true).unwrap(), ComputeStep::Complete);
        assert!(ctx.scan_state.incumbent.is_some());
        ctx.thread_store.position_history_bytes()
    });

    assert!(early > 0);
    assert_eq!(late, early);
}

#[test]
fn cancelled_forked_managed_and_history_work_retries_exactly() {
    let managed_work_per_aggregate = 4;
    let transfer_clone_work = WIDE_AGGREGATE_PROGRAMS;
    // The first accumulator is constructed before argument evaluation
    // materializes the one-row batch on resumption.
    let resumed_batch_work = 1 + WIDE_AGGREGATE_COLUMNS;
    assert_cancelled_forked_successor(
        transfer_clone_work + resumed_batch_work + COARSE_WORK_BATCH_SIZE,
        (COARSE_WORK_BATCH_SIZE + 1) / managed_work_per_aggregate,
        0,
    );
    // After accumulator updates, physical fallback clones each column,
    // materializes each aggregate scalar, validates three times per column,
    // and evaluates the predicate. No separate cast or hydration pass remains.
    let managed_work = WIDE_AGGREGATE_PROGRAMS * managed_work_per_aggregate;
    let physical_work = 4 * WIDE_AGGREGATE_COLUMNS + WIDE_AGGREGATE_PROGRAMS + 1;
    let history_validation_cancel_after = transfer_clone_work
        + WIDE_AGGREGATE_COLUMNS
        + managed_work
        + physical_work
        + COARSE_WORK_BATCH_SIZE;
    assert_cancelled_forked_successor(
        history_validation_cancel_after,
        WIDE_AGGREGATE_PROGRAMS,
        1,
    );
}
