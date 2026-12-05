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

use super::AggregateEngine;
use crate::core::AbsoluteRow;
use crate::core::AggregateId;
use crate::core::AggregateValue;
use crate::core::PositionOffset;
use crate::core::SymbolId;
use crate::execution::common::coordinates::absolute_row_from_usize;
use crate::execution::common::progress::CoarseWorkBatch;
use crate::execution::matching::ExecutableIncrementalEvaluator;
use crate::execution::matching::ExecutableSymbolEvaluator;
use crate::execution::matching::ExecutableUserSymbolProgram;
use crate::execution::matching::program::contracts::PhysicalHybridGuardExpr;
use crate::execution::matching::row_loop::direct_predicate::BoundPredicate;
use crate::execution::matching::row_loop::direct_predicate::VmError;
use crate::execution::matching::row_loop::direct_predicate::evaluate_bound_predicate;
use crate::execution::matching::row_loop::predicate_decision::PredicateCacheProbe;
use crate::execution::matching::row_loop::predicate_decision::TransitionDecision;
use crate::execution::matching::row_loop::provider::ValueProvider;
use crate::execution::matching::row_loop::types::ActiveThread;
use crate::execution::matching::row_loop::types::NavigationReadView;
use crate::execution::matching::row_loop::types::PrimitiveValueSet;
use crate::execution::matching::row_loop::vm_scratch::CandidateInput;
use crate::execution::matching::row_loop::vm_scratch::hydrate_fallback_aggregates;
use crate::planning::predicate::VmTriBool;
use datafusion::common::DataFusionError;
use datafusion::common::Result;
use datafusion::execution::memory_pool::MemoryReservation;

fn update_tracked_positions(
    next_state: &mut ActiveThread,
    aggregates: impl Iterator<Item = Option<AggregateId>> + Clone,
    position: PositionOffset,
    sym_id: SymbolId,
    report: &mut impl FnMut(usize) -> Result<()>,
) -> Result<()> {
    let position_tracking = &mut next_state.position_tracking;
    let labeled_tracking = &mut next_state.labeled_position_tracking;
    let labeled_symbol_id = labeled_tracking.as_ref().map(|_| {
        u16::try_from(sym_id.index()).expect(
            "compiled NFA user symbol ID must fit the labeled-position u16 domain",
        )
    });

    fn visit(
        mut aggregates: impl Iterator<Item = Option<AggregateId>>,
        report: &mut impl FnMut(usize) -> Result<()>,
        mut action: impl FnMut(AggregateId) -> Result<()>,
    ) -> Result<()> {
        let mut work = CoarseWorkBatch::new(report);
        let result = aggregates.try_for_each(|id| {
            let result = id.map_or(Ok(()), &mut action);
            result.and(work.complete_one())
        });
        work.finish_result(result)
    }
    // Validate the entire set before detaching either shared history.
    visit(aggregates.clone(), report, |id| {
        if let Some(positions) = position_tracking.as_ref() {
            positions.validate_append(id, position)?;
        }
        if let Some(positions) = labeled_tracking.as_ref() {
            positions.validate_append(id, position)?;
        }
        Ok(())
    })
    .and_then(|()| {
        visit(aggregates, report, |id| {
            if let Some(positions) = position_tracking.as_mut() {
                positions.try_append(id, position)?;
            }
            if let (Some(positions), Some(symbol_id)) =
                (labeled_tracking.as_mut(), labeled_symbol_id)
            {
                positions.try_append(id, position, symbol_id)?;
            }
            Ok(())
        })
    })
}

fn account_predicate_result<Report>(
    result: std::result::Result<VmTriBool, VmError>,
    visited_ops: usize,
    report_completed_work: &mut Report,
) -> Result<std::result::Result<VmTriBool, VmError>>
where
    Report: FnMut(usize) -> Result<()>,
{
    let accounting = report_completed_work(visited_ops);
    match result {
        Err(code) => {
            let _ = accounting;
            Ok(Err(code))
        }
        Ok(result) => {
            accounting?;
            Ok(Ok(result))
        }
    }
}

pub(crate) fn checked_position_offset(
    match_start: AbsoluteRow,
    global_row: AbsoluteRow,
) -> Result<PositionOffset> {
    let distance = global_row.checked_offset_from(match_start).ok_or_else(|| {
        DataFusionError::Internal(format!(
            "MATCH_RECOGNIZE aggregate-history row {global_row} precedes match start {match_start}"
        ))
    })?;
    PositionOffset::try_new(distance.as_u64()).ok_or_else(|| {
        DataFusionError::ResourcesExhausted(format!(
            "MATCH_RECOGNIZE match-relative aggregate-history offset {} exceeds u32",
            distance.as_u64()
        ))
    })
}

#[inline]
fn merge_primitive_values(
    existing: Option<PrimitiveValueSet>,
    scratch_values: &[AggregateValue],
    memory: &MemoryReservation,
) -> Result<Option<PrimitiveValueSet>> {
    if scratch_values.is_empty() {
        return Ok(None);
    }
    if let Some(mut values) = existing
        && values.len() == scratch_values.len()
    {
        values.try_update_from(scratch_values)?;
        return Ok(Some(values));
    }
    Ok(Some(PrimitiveValueSet::try_from_slice(
        scratch_values,
        memory,
    )?))
}

impl<'a, 'state> AggregateEngine<'a, 'state> {
    #[allow(
        clippy::too_many_arguments,
        reason = "keeping state borrows explicit avoids aliasing during transition evaluation"
    )]
    pub fn evaluate_transition<Report>(
        &mut self,
        next_state: &mut ActiveThread,
        match_start_row: AbsoluteRow,
        sym_id: SymbolId,
        symbol_program: &ExecutableUserSymbolProgram,
        partition_len: usize,
        excluded: bool,
        or_pass: bool,
        cache_probe: PredicateCacheProbe,
        report_completed_work: &mut Report,
    ) -> Result<TransitionDecision>
    where
        Report: FnMut(usize) -> Result<()>,
    {
        // Cached rejection needs no state updates. Cached acceptance replaces
        // only predicate evaluation: accumulators must still consume this row.
        if cache_probe.cached_decision() == Some(TransitionDecision::Reject) {
            return Ok(TransitionDecision::Reject);
        }
        if self
            .matcher
            .aggregate_backend_set()
            .requires_accumulator_state()
        {
            self.run_standard_aggregate_updates(
                next_state,
                sym_id,
                partition_len,
                report_completed_work,
            )?;
        }
        let decision = self.finish_transition_decision(
            sym_id,
            match_start_row,
            excluded,
            cache_probe,
            or_pass,
            |engine| {
                engine.evaluate_symbol_evaluator(
                    next_state,
                    symbol_program.evaluator(),
                    sym_id,
                    partition_len,
                    report_completed_work,
                )
            },
        )?;
        if decision != TransitionDecision::Reject {
            self.record_accepted_row(
                next_state,
                sym_id,
                partition_len,
                report_completed_work,
            )?;
        }
        Ok(decision)
    }

    pub(crate) fn candidate_input(&self) -> CandidateInput<'a> {
        CandidateInput::new(
            self.input_buffer,
            self.state.evaluation.current_match_start_row,
            self.global_row_offset,
        )
    }

    /// Update all accumulator-backed aggregates for this transition.
    pub(crate) fn run_standard_aggregate_updates<Report>(
        &mut self,
        next_state: &mut ActiveThread,
        sym_id: SymbolId,
        partition_len: usize,
        report_completed_work: &mut Report,
    ) -> Result<()>
    where
        Report: FnMut(usize) -> Result<()>,
    {
        let Some(location) = self
            .cached_batch_location
            .filter(|_| self.current_row < partition_len)
        else {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE accumulator update reached virtual or unbound row {}",
                self.current_row
            );
        };
        self.state.scratch.scratch_agg_results.clear();
        self.state.scratch.scratch_agg_results_primitive.clear();

        let mut provider = ValueProvider::Row {
            arguments: &mut self.state.scratch.pre_evaluated_aggs,
            argument_memory: &self.state.argument_memory,
            programs: self.matcher.program.aggregate_programs(),
            cached_batch: &mut self.cached_batch,
            input: self.input_buffer,
            location,
            symbol_id: Some(sym_id),
            symbol_name_arrays: self.matcher.program.symbol_name_arrays(),
        };

        let mut empty_accs = [];
        let mut accs_owned = next_state.take_accumulators_exclusive(
            &self.matcher.program.aggregate_hot_tables().factories,
            report_completed_work,
        )?;
        let accs_mut = match accs_owned.as_mut() {
            Some(accs) => accs.as_mut(),
            None => &mut empty_accs,
        };

        let update_result = self
            .matcher
            .program
            .aggregate_hot_tables()
            .evaluator
            .update_aggregates(
                &mut provider,
                accs_mut,
                &self.matcher.program.aggregate_hot_tables().factories,
                sym_id,
                &mut self.state.scratch.scratch_agg_results,
                &mut self.state.scratch.scratch_agg_results_primitive,
                report_completed_work,
            );
        let result = update_result.and_then(|()| {
            accs_owned
                .as_ref()
                .map_or(Ok(()), |accumulators| accumulators.try_reconcile_memory())
        });

        // update_aggregates already casts every result through
        // append_accumulator_result and reports its work before returning.
        next_state.put_accumulators(accs_owned);
        result
    }

    pub(crate) fn evaluate_direct_predicate<Report>(
        &mut self,
        registers: &[u64],
        nav_state: NavigationReadView<'_>,
        symbol_id: SymbolId,
        predicate: &BoundPredicate,
        report: &mut Report,
    ) -> Result<TransitionDecision>
    where
        Report: FnMut(usize) -> Result<()>,
    {
        let registers_only = self.matcher.aggregate_backend_set().is_registers_only();
        log::debug!(
            "try_evaluate_vm: ROW={} sym_id={} registers_only={}",
            self.current_row,
            symbol_id,
            registers_only
        );

        (|| {
            // Managed leaves load VM state on demand. Accumulator and mixed
            // plans already populated their scratch slots during standard updates.
            let evaluation =
                evaluate_bound_predicate(self, registers, nav_state, predicate);

            match account_predicate_result(
                evaluation.result,
                evaluation.stats.visited_ops,
                report,
            )? {
                Ok(VmTriBool::True) => Ok(TransitionDecision::AcceptFinal),
                Ok(VmTriBool::False | VmTriBool::Unknown) => {
                    Ok(TransitionDecision::Reject)
                }
                Err(VmError::Overflow) => {
                    // Replay the bound expression when a physical row is bound to
                    // preserve Arrow's exact overflow error on either scan route.
                    if let Some(expr) = self.variant.symbol_programs()[symbol_id.index()]
                        .user()
                        .and_then(|user| user.evaluator().source_expr())
                        .cloned()
                        && (self.cached_batch.is_some()
                            || self.cached_batch_location.is_some())
                    {
                        if registers_only {
                            hydrate_fallback_aggregates(
                                self.matcher.bound_state_cells(),
                                registers,
                                nav_state,
                                Some(self.candidate_input()),
                                self.matcher.automaton().id_to_symbol(),
                                &mut self.state.scratch.scratch_agg_results,
                                report,
                            )?;
                        }
                        // Direct predicates run on a consuming transition's current row.
                        self.evaluate_physical_expr(
                            &expr,
                            self.current_row.saturating_add(1),
                            report,
                        )?;
                    }
                    Err(VmError::Overflow.into_datafusion())
                }
                Err(error) => Err(error.into_datafusion()),
            }
        })()
        .map_err(|error| {
            let symbol = self
                .matcher
                .automaton()
                .id_to_symbol()
                .get(symbol_id.index())
                .and_then(Option::as_deref)
                .unwrap_or("<unknown>");
            error.context(format!("MATCH_RECOGNIZE DEFINE {symbol:?}"))
        })
    }

    pub(crate) fn evaluate_symbol_evaluator<Report>(
        &mut self,
        next_state: &mut ActiveThread,
        evaluator: &ExecutableSymbolEvaluator,
        sym_id: SymbolId,
        partition_len: usize,
        report_completed_work: &mut Report,
    ) -> Result<TransitionDecision>
    where
        Report: FnMut(usize) -> Result<()>,
    {
        if let Some(classification) = &self.matcher.program.classification
            && let Ok((batch, row)) = self.input_row()
            && let Some(accepted) = classification.cached_demand(batch, row, sym_id)
        {
            report_completed_work(1)?;
            return Ok(if accepted {
                TransitionDecision::AcceptFinal
            } else {
                TransitionDecision::Reject
            });
        }
        match evaluator {
            ExecutableSymbolEvaluator::Static => Ok(TransitionDecision::AcceptFinal),
            ExecutableSymbolEvaluator::Incremental(
                ExecutableIncrementalEvaluator::Direct { predicate, .. },
            ) => {
                let state = &*next_state;
                let nav = state
                    .nav(self.matcher.program.vm_program().packed_navigation_layout());
                self.evaluate_direct_predicate(
                    state.registers(),
                    nav,
                    sym_id,
                    predicate,
                    report_completed_work,
                )
            }
            ExecutableSymbolEvaluator::History(None) => {
                Ok(TransitionDecision::CheckHistory)
            }
            ExecutableSymbolEvaluator::Incremental(
                ExecutableIncrementalEvaluator::Physical { expr },
            ) => (|| {
                if self.matcher.aggregate_backend_set().is_registers_only() {
                    self.hydrate_physical_scratch(next_state, report_completed_work)?;
                }
                let outcome = self.evaluate_physical_expr(
                    expr,
                    partition_len,
                    report_completed_work,
                )?;
                Ok(if outcome == Some(true) {
                    TransitionDecision::AcceptFinal
                } else {
                    TransitionDecision::Reject
                })
            })()
            .map_err(|error: DataFusionError| {
                let symbol = self.matcher.automaton().id_to_symbol()[sym_id.index()]
                    .as_deref()
                    .unwrap_or("<unknown>");
                error.context(format!("MATCH_RECOGNIZE DEFINE {symbol:?}"))
            }),
            ExecutableSymbolEvaluator::History(Some(guard)) => self
                .evaluate_hybrid_guard(
                    next_state,
                    &guard.expression,
                    partition_len,
                    report_completed_work,
                ),
        }
    }

    /// Hydrate VM-owned scratch cells before evaluating a physical expression or
    /// Hybrid guard in a register-only program.
    fn hydrate_physical_scratch(
        &mut self,
        state: &ActiveThread,
        report: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        debug_assert!(
            self.matcher.aggregate_backend_set().is_registers_only(),
            "physical scratch hydration only runs for register-only programs"
        );
        let nav = state.nav(self.matcher.program.vm_program().packed_navigation_layout());
        let input = self.candidate_input();
        hydrate_fallback_aggregates(
            self.matcher.bound_state_cells(),
            state.registers(),
            nav,
            Some(input),
            self.matcher.automaton().id_to_symbol(),
            &mut self.state.scratch.scratch_agg_results,
            report,
        )
    }

    fn evaluate_hybrid_guard<Report>(
        &mut self,
        next_state: &mut ActiveThread,
        guard: &PhysicalHybridGuardExpr,
        partition_len: usize,
        report: &mut Report,
    ) -> Result<TransitionDecision>
    where
        Report: FnMut(usize) -> Result<()>,
    {
        // Register-backed Hybrid guards need scalar scratch values for
        // their bound physical-expression leaves.
        if self.matcher.aggregate_backend_set().is_registers_only() {
            self.hydrate_physical_scratch(next_state, report)?;
        }
        let tri_state = self.evaluate_physical_guard(guard, partition_len, report)?;
        Ok(match tri_state {
            Some(true) => TransitionDecision::AcceptFinal,
            Some(false) => TransitionDecision::Reject,
            None => TransitionDecision::CheckHistory,
        })
    }

    /// Record the accepted row in transition state used for thread equivalence.
    ///
    /// Unqualified aggregates receive every accepted row; qualified aggregates
    /// receive the row only when `sym_id` is their symbol. Classifier-dependent
    /// tracking also records `sym_id` with the match-relative position.
    #[inline]
    fn record_accepted_row(
        &mut self,
        next_state: &mut ActiveThread,
        sym_id: SymbolId,
        partition_len: usize,
        report_completed_work: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        if !self.variant.requires_position_offset() {
            return Ok(());
        }

        let global_row = absolute_row_from_usize(
            self.current_global_row_idx(partition_len)?,
            "aggregate-history row",
        )?;
        let position = checked_position_offset(next_state.match_start_row(), global_row)?;
        if next_state.position_tracking().is_none() {
            return Ok(());
        }
        update_tracked_positions(
            next_state,
            self.matcher
                .program
                .aggregate_programs()
                .iter()
                .map(|aggregate| aggregate.updates_on(sym_id).then_some(aggregate.id())),
            position,
            sym_id,
            report_completed_work,
        )?;
        if self
            .matcher
            .aggregate_backend_set()
            .requires_accumulator_state()
        {
            next_state.primitive_values = merge_primitive_values(
                next_state.primitive_values.take(),
                &self.state.scratch.scratch_agg_results_primitive,
                &self.state.primitive_memory,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AggregateEngine, TransitionDecision, checked_position_offset,
        merge_primitive_values,
    };
    use crate::core::vm::{
        AggregateLayout, AggregateValueSource, RegisterLayout, RegisterWriter, SlotInfo,
        VmTier,
    };
    use crate::core::{
        AbsoluteRow, AggregateValue, NormalizedPattern, Pattern, RepetitionQuantifier,
        Symbol, SymbolId,
    };
    use crate::execution::common::memory::new_unbounded_state_memory;
    use crate::execution::matching::row_loop::aggregate_engine::AggregateEngineState;
    use crate::execution::matching::row_loop::types::{ActiveNFAState, ActiveThread};
    use crate::execution::matching::{
        build_test_matcher, test_symbol_programs_with_vm_for_automaton,
    };
    use crate::execution::storage::collection::BatchCollection;
    use datafusion::arrow::array::{ArrayRef, BooleanArray, RecordBatch, UInt32Array};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;

    #[test]
    fn cancellation_during_append_restores_both_histories_on_the_fork() {
        use super::{AggregateId, PositionOffset};
        use crate::core::{AggregationPositions, LabeledAggregationPositions};
        use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
        use crate::execution::matching::row_loop::types::{
            LabeledPositionTrackingSet, PositionTrackingSet,
        };
        use crate::execution::test_support::test_automaton_state_id;

        let count = COARSE_WORK_BATCH_SIZE + 1;
        let mut source = ActiveThread::new(
            ActiveNFAState {
                state_id: test_automaton_state_id(0),
                path: None,
                match_start_row: AbsoluteRow::ZERO,

                registers: [0; 16],
                deferred_history_fingerprint: 0,
            },
            None,
            Some(PositionTrackingSet::new(
                (0..count).map(|_| AggregationPositions::new()).collect(),
            )),
            Some(LabeledPositionTrackingSet::new(
                (0..count)
                    .map(|_| LabeledAggregationPositions::new())
                    .collect(),
            )),
            None,
        );
        let mut fork = source.clone_fork();
        let mut reports = Vec::new();
        let position = PositionOffset::try_new(0).unwrap();
        let error = super::update_tracked_positions(
            &mut fork,
            (0..count).map(|i| Some(AggregateId::try_new(i, count).unwrap())),
            position,
            SymbolId::try_new(1, 2).unwrap(),
            &mut |units| {
                reports.push(units);
                if reports.len() == 3 {
                    return Err(datafusion::common::DataFusionError::Execution(
                        "cancelled".into(),
                    ));
                }
                Ok(())
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("cancelled"));
        assert_eq!(reports, [COARSE_WORK_BATCH_SIZE, 1, COARSE_WORK_BATCH_SIZE]);
        for (state, appended) in [(&source, 0), (&fork, COARSE_WORK_BATCH_SIZE)] {
            for (i, (plain, labeled)) in state
                .position_tracking()
                .unwrap()
                .iter()
                .zip(state.labeled_position_tracking().unwrap().iter())
                .enumerate()
            {
                if i < appended {
                    assert_eq!(plain.as_slice(), &[position]);
                    assert_eq!(labeled.as_slice(), &[(position, 1)]);
                } else {
                    assert!(plain.as_slice().is_empty());
                    assert!(labeled.as_slice().is_empty());
                }
            }
        }
    }

    #[test]
    fn actual_transition_records_history_only_for_final_or_deferred_acceptance() {
        use crate::config::MatchRecognizeConfig;
        use crate::core::PositionOffset;
        use crate::execution::matching::row_loop::predicate_decision::PredicateCacheProbe;
        use crate::execution::matching::row_loop::types::AccumulatorSet;
        use crate::execution::matching::{
            add_count_accumulator, test_symbol_programs_for_automaton,
        };
        use crate::nfa::CompiledAutomaton;
        use datafusion::physical_expr::PhysicalExpr;
        use datafusion::scalar::ScalarValue;
        let pattern = NormalizedPattern::Ast(Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
            RepetitionQuantifier::AtMostOne,
        ));
        let compiled =
            Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()]).unwrap());
        let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        for expected in [
            TransitionDecision::AcceptFinal,
            TransitionDecision::CheckHistory,
            TransitionDecision::Reject,
        ] {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::UInt32, false),
                Field::new("__mr_symbol_a", DataType::Boolean, false),
            ]));
            let base = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt32Array::from(vec![7])) as ArrayRef,
                    Arc::new(BooleanArray::from(vec![true])),
                ],
            )
            .unwrap();
            let (batch, aggregate, _) = add_count_accumulator(base, a);
            let predicate: Arc<dyn PhysicalExpr> =
                Arc::new(datafusion::physical_expr::expressions::Literal::new(
                    ScalarValue::Boolean(Some(expected != TransitionDecision::Reject)),
                ));
            let programs = if expected == TransitionDecision::CheckHistory {
                test_symbol_programs_with_vm_for_automaton(
                    &compiled,
                    &[],
                    &[a],
                    vec![vec![]],
                    RegisterLayout::builder(0, vec![AggregateLayout::default()])
                        .try_build()
                        .unwrap(),
                )
            } else {
                test_symbol_programs_for_automaton(&compiled, &[(a, predicate)], 1)
            };
            let matcher = build_test_matcher(
                batch.schema(),
                pattern.clone(),
                Arc::clone(&compiled),
                &MatchRecognizeConfig::default(),
                move |input| {
                    input.aggregate_programs = vec![aggregate];
                    input.symbols.symbol_programs = programs;
                },
            )
            .unwrap();
            let variant = matcher.program.base_variant();
            assert!(
                variant.empty_position_tracking().is_some(),
                "test_case must require real aggregate history"
            );
            let input =
                BatchCollection::try_new(vec![batch.clone()], batch.schema()).unwrap();
            let mut engine_state = AggregateEngineState::default();
            let mut engine = AggregateEngine::new(
                &matcher,
                variant,
                &input,
                &matcher.program.aggregate_hot_tables().columns,
                &mut engine_state,
                0,
                0,
                0,
                1,
            );
            engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();

            let mut state = ActiveThread::new(
                ActiveNFAState {
                    state_id: compiled.nfa().start_state(),
                    path: None,
                    match_start_row: AbsoluteRow::ZERO,

                    registers: matcher.runtime_vm_layout().initial_inline_registers(),
                    deferred_history_fingerprint: 0,
                },
                Some(
                    AccumulatorSet::try_new(vec![None], &new_unbounded_state_memory())
                        .unwrap(),
                ),
                variant.empty_position_tracking().cloned(),
                variant.empty_labeled_tracking().cloned(),
                None,
            );
            let decision = engine
                .evaluate_transition(
                    &mut state,
                    AbsoluteRow::ZERO,
                    a,
                    matcher.symbol_programs()[a.index()].user().unwrap(),
                    1,
                    false,
                    false,
                    PredicateCacheProbe::Disabled,
                    &mut |_| Ok(()),
                )
                .unwrap();
            assert_eq!(decision, expected);
            let accepted = expected != TransitionDecision::Reject;
            assert_eq!(
                state
                    .position_tracking()
                    .unwrap()
                    .iter()
                    .map(|history| history.as_slice().to_vec())
                    .collect::<Vec<_>>(),
                vec![if accepted {
                    vec![PositionOffset::try_new(0).unwrap()]
                } else {
                    vec![]
                }]
            );
            assert_eq!(
                state
                    .primitive_values()
                    .map(|values| values.iter().cloned().collect::<Vec<_>>()),
                accepted.then(|| vec![AggregateValue::Int64(1)])
            );
        }
    }

    #[test]
    fn registers_only_tracked_transitions_skip_primitive_snapshots() {
        use crate::config::MatchRecognizeConfig;
        use crate::core::PositionOffset;
        use crate::execution::matching::add_count_register_at;
        use crate::execution::matching::row_loop::predicate_decision::PredicateCacheProbe;
        use crate::execution::matching::state_set::overflow_keys;
        use crate::execution::matching::static_test_support::CountingBoolExpr;
        use crate::nfa::CompiledAutomaton;
        use datafusion::execution::memory_pool::{
            GreedyMemoryPool, MemoryConsumer, MemoryPool,
        };
        use datafusion::logical_expr::Operator;
        use datafusion::physical_expr::PhysicalExpr;
        use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
        use datafusion::scalar::ScalarValue;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let pattern = NormalizedPattern::Ast(Pattern::Repetition(
            Box::new(Pattern::Alternation(vec![
                Pattern::Symbol(Symbol::Named("A".into())),
                Pattern::Symbol(Symbol::Named("B".into())),
                Pattern::Symbol(Symbol::Named("C".into())),
            ])),
            RepetitionQuantifier::OneOrMore,
        ));
        let compiled = Arc::new(
            CompiledAutomaton::compile(&pattern, &["A".into(), "B".into(), "C".into()])
                .unwrap(),
        );
        let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let b = SymbolId::try_new(2, compiled.num_symbols()).unwrap();
        let c = SymbolId::try_new(3, compiled.num_symbols()).unwrap();

        let base_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt32, false),
            Field::new("__mr_symbol_a", DataType::Boolean, false),
            Field::new("__mr_symbol_b", DataType::Boolean, false),
            Field::new("__mr_symbol_c", DataType::Boolean, false),
        ]));
        let base = RecordBatch::try_new(
            base_schema,
            vec![
                Arc::new(UInt32Array::from(vec![7])) as ArrayRef,
                Arc::new(BooleanArray::from(vec![true])),
                Arc::new(BooleanArray::from(vec![true])),
                Arc::new(BooleanArray::from(vec![true])),
            ],
        )
        .unwrap();
        let (batch, agg_a, agg_a_col) = add_count_register_at(base, Some(a), 0, 2);
        let (batch, agg_b, _) = add_count_register_at(batch, Some(b), 1, 2);
        let schema = batch.schema();
        let agg_a_idx = schema.index_of(&agg_a_col).unwrap();

        let compact_pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new(&agg_a_col, agg_a_idx)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
        ));
        let opaque_calls = Arc::new(AtomicUsize::new(0));
        let opaque_reject: Arc<dyn PhysicalExpr> = Arc::new(CountingBoolExpr::returning(
            Arc::clone(&opaque_calls),
            false,
        ));
        let layout = RegisterLayout::builder(
            2,
            vec![
                AggregateLayout {
                    slot: Some(SlotInfo::int64(0)),
                    value_source: AggregateValueSource::Register { slot: 0 },
                    ..AggregateLayout::default()
                },
                AggregateLayout {
                    slot: Some(SlotInfo::int64(1)),
                    value_source: AggregateValueSource::Register { slot: 1 },
                    ..AggregateLayout::default()
                },
            ],
        )
        .vm_tier(VmTier::Standard)
        .try_build()
        .unwrap();
        let programs = test_symbol_programs_with_vm_for_automaton(
            &compiled,
            &[(a, compact_pred), (b, opaque_reject)],
            &[],
            vec![
                vec![RegisterWriter::Count {
                    aggregate: 0,
                    input: None,
                }],
                vec![RegisterWriter::Count {
                    aggregate: 1,
                    input: None,
                }],
                vec![],
            ],
            layout,
        );
        let matcher = build_test_matcher(
            Arc::clone(&schema),
            pattern,
            Arc::clone(&compiled),
            &MatchRecognizeConfig::default(),
            move |input| {
                input.aggregate_programs = vec![agg_a, agg_b];
                input.symbols.symbol_programs = programs;
            },
        )
        .unwrap();
        let variant = matcher.program.base_variant();
        assert!(matcher.aggregate_backend_set().is_registers_only());
        assert!(!matcher.aggregate_backend_set().requires_accumulator_state());
        assert!(variant.empty_position_tracking().is_some());
        let input = BatchCollection::try_new(vec![batch], schema).unwrap();
        let primitive_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
        let mut engine_state = AggregateEngineState {
            primitive_memory: MemoryConsumer::new("registers-only-primitives")
                .register(&primitive_pool),
            ..Default::default()
        };
        let mut engine = AggregateEngine::new(
            &matcher,
            variant,
            &input,
            &matcher.program.aggregate_hot_tables().columns,
            &mut engine_state,
            0,
            0,
            0,
            1,
        );
        engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();

        let make_state = |reg0: u64, reg1: u64| {
            let mut registers = matcher.runtime_vm_layout().initial_inline_registers();
            registers[0] = reg0;
            registers[1] = reg1;
            ActiveThread {
                navigation: None,
                register_spill: None,
                accumulators: None,
                inner: ActiveNFAState {
                    state_id: compiled.nfa().start_state(),
                    path: None,
                    match_start_row: AbsoluteRow::ZERO,

                    registers,
                    deferred_history_fingerprint: 0,
                },
                position_tracking: variant.empty_position_tracking().cloned(),
                labeled_position_tracking: variant.empty_labeled_tracking().cloned(),
                primitive_values: None,
                is_consumed: false,
            }
        };

        // A rejected Physical predicate hydrates only scalar scratch.
        let mut rejected_b = make_state(99, 77);
        assert_eq!(
            engine
                .evaluate_transition(
                    &mut rejected_b,
                    AbsoluteRow::ZERO,
                    b,
                    matcher.symbol_programs()[b.index()].user().unwrap(),
                    1,
                    false,
                    false,
                    PredicateCacheProbe::Disabled,
                    &mut |_| Ok(()),
                )
                .unwrap(),
            TransitionDecision::Reject
        );
        assert_eq!(opaque_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            engine.state.scratch.scratch_agg_results,
            [ScalarValue::Int64(Some(99)), ScalarValue::Int64(Some(77))]
        );

        assert!(
            engine
                .state
                .scratch
                .scratch_agg_results_primitive
                .is_empty()
        );

        // Subsequent Static acceptance must not snapshot scratch or charge memory.
        let mut state_c = make_state(1, 5);
        assert_eq!(
            engine
                .evaluate_transition(
                    &mut state_c,
                    AbsoluteRow::ZERO,
                    c,
                    matcher.symbol_programs()[c.index()].user().unwrap(),
                    1,
                    false,
                    false,
                    PredicateCacheProbe::Disabled,
                    &mut |_| Ok(()),
                )
                .unwrap(),
            TransitionDecision::AcceptFinal
        );
        assert!(state_c.primitive_values().is_none());
        assert_eq!(primitive_pool.reserved(), 0);

        // Physical evaluation hydrates the current candidate without retaining primitives.
        engine.state.scratch.scratch_agg_results.clear();
        let mut state_a = make_state(1, 5);
        assert_eq!(
            engine
                .evaluate_transition(
                    &mut state_a,
                    AbsoluteRow::ZERO,
                    a,
                    matcher.symbol_programs()[a.index()].user().unwrap(),
                    1,
                    false,
                    false,
                    PredicateCacheProbe::Disabled,
                    &mut |_| Ok(()),
                )
                .unwrap(),
            TransitionDecision::AcceptFinal
        );
        assert!(
            engine
                .state
                .scratch
                .scratch_agg_results_primitive
                .is_empty()
        );
        assert_eq!(
            engine.state.scratch.scratch_agg_results,
            [ScalarValue::Int64(Some(1)), ScalarValue::Int64(Some(5))]
        );
        assert_eq!(
            state_a
                .position_tracking()
                .unwrap()
                .iter()
                .map(|history| history.as_slice().to_vec())
                .collect::<Vec<_>>(),
            vec![vec![PositionOffset::try_new(0).unwrap()], vec![]]
        );
        assert!(state_a.primitive_values().is_none());
        assert_eq!(primitive_pool.reserved(), 0);

        // Equal registers + nav remain equivalent across different evaluator paths.
        let supports_values = matcher.program.state_supports_value_equivalence(false);
        assert!(supports_values);
        let keys_a = overflow_keys(&state_a, supports_values, false);
        let keys_c = overflow_keys(&state_c, supports_values, false);
        assert!(keys_a.values.is_some());
        assert_eq!(keys_a.values, keys_c.values);
        assert!(
            state_a
                .try_thread_equivalent(&state_c, supports_values, &mut |_| Ok(()))
                .unwrap()
        );
    }

    #[test]
    fn direct_predicate_work_runtime_error_precedes_boundary_cancellation() {
        let mut reports = 0;
        let mut report = |units| {
            reports += 1;
            assert_eq!(units, 65);
            datafusion::common::internal_err!("cancelled at predicate boundary")
        };

        let code = super::account_predicate_result(
            Err(super::VmError::Overflow),
            65,
            &mut report,
        )
        .unwrap()
        .expect_err("the evaluator error must remain primary");
        assert!(matches!(code, super::VmError::Overflow));
        assert_eq!(reports, 1);
    }

    #[test]
    fn register_decimal_average_is_loaded_only_after_the_boolean_guard() {
        use crate::config::MatchRecognizeConfig;
        use crate::core::vm::{AggregateKind, SlotValueType};
        use crate::core::{AggregateId, SymbolEvalMode};
        use crate::execution::matching::program::contracts::SymbolProgramTable;
        use crate::execution::matching::row_loop::types::NavigationReadView;
        use crate::execution::matching::{
            AggregateProgram, ResolvedInputColumn, predicate_test_helper,
            test_user_symbol_program,
        };
        use crate::nfa::CompiledAutomaton;
        use crate::planning::predicate::VmScalarType;
        use crate::planning::{AccumulatorInputMode, ManagedAggregateBackend};
        use datafusion::arrow::array::Decimal128Array;
        use datafusion::functions_aggregate::average::avg_udaf;
        use datafusion::logical_expr::{col, lit};
        use datafusion::physical_expr::aggregate::AggregateExprBuilder;
        use datafusion::physical_expr::expressions::{Column, Literal};
        use datafusion::scalar::ScalarValue;

        for guard in [false, true] {
            let pattern =
                NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
            let compiled =
                Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()]).unwrap());
            let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
            let schema = Arc::new(Schema::new(vec![
                Field::new("d", DataType::Decimal128(34, 0), true),
                Field::new("__mr_symbol_a", DataType::Boolean, false),
                Field::new("__mr_managed_agg_0", DataType::Decimal128(38, 4), true),
            ]));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(
                        Decimal128Array::from(vec![Some(1)])
                            .with_precision_and_scale(34, 0)
                            .unwrap(),
                    ),
                    Arc::new(BooleanArray::from(vec![true])),
                    Arc::new(
                        Decimal128Array::from(vec![None])
                            .with_precision_and_scale(38, 4)
                            .unwrap(),
                    ),
                ],
            )
            .unwrap();
            let aggregate = AggregateProgram::try_new(
                AggregateId::try_new(0, 1).unwrap(),
                Arc::new(
                    AggregateExprBuilder::new(
                        avg_udaf(),
                        vec![Arc::new(Column::new("d", 0))],
                    )
                    .schema(Arc::clone(&schema))
                    .alias("__mr_managed_agg_0")
                    .build()
                    .unwrap(),
                ),
                "avg(d)",
                ManagedAggregateBackend::Registers,
                AccumulatorInputMode::Batch,
                false,
                ResolvedInputColumn::new_validated(2),
                Some(a),
                &schema,
            )
            .unwrap();
            let layout = RegisterLayout::builder(
                3,
                vec![AggregateLayout {
                    slot: Some(SlotInfo::with_kind(
                        0,
                        SlotValueType::Decimal128,
                        0,
                        AggregateKind::Avg,
                    )),
                    value_source: AggregateValueSource::AvgDecimal128 {
                        sum_slot: 0,
                        count_slot: 2,
                        scale_factor: 10_000,
                    },
                    nonnull_count_slot: None,
                }],
            )
            .try_build()
            .unwrap();
            // Compile without SQL constant folding so the AVG leaf remains in the program.
            let plan = predicate_test_helper::compile(
                lit(guard).and(
                    col("__mr_managed_agg_0").gt(lit(ScalarValue::Decimal128(
                        Some(0),
                        38,
                        4,
                    ))),
                ),
                &[VmScalarType::Decimal128 {
                    precision: 38,
                    scale: 4,
                }],
                vec![],
            );
            let programs = SymbolProgramTable::try_new(
                vec![test_user_symbol_program(
                    a,
                    SymbolEvalMode::Incremental,
                    Some(Arc::new(Literal::new(ScalarValue::Boolean(Some(true))))),
                    None,
                    vec![],
                    Some(plan),
                )],
                layout,
            )
            .unwrap();
            let matcher = build_test_matcher(
                Arc::clone(&schema),
                pattern,
                compiled,
                &MatchRecognizeConfig::default(),
                move |input| {
                    input.aggregate_programs = vec![aggregate];
                    input.symbols.symbol_programs = programs;
                },
            )
            .unwrap();
            assert!(matcher.aggregate_backend_set().is_registers_only());
            let input = BatchCollection::try_new(vec![batch], schema).unwrap();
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
            let mut registers = matcher.runtime_vm_layout().initial_registers();
            // A valid running sum whose materialization overflows before division.
            let sum = 10_i128.pow(37);
            registers[0] = sum as u64;
            registers[1] = (sum >> 64) as u64;
            registers[2] = 10_000;
            let evaluator = matcher.symbol_programs()[a.index()]
                .user()
                .unwrap()
                .evaluator();
            let super::ExecutableSymbolEvaluator::Incremental(
                super::ExecutableIncrementalEvaluator::Direct { predicate, .. },
            ) = evaluator
            else {
                panic!("expected direct predicate");
            };
            let result = engine.evaluate_direct_predicate(
                &registers,
                NavigationReadView::Empty,
                a,
                predicate,
                &mut |_| Ok(()),
            );
            if guard {
                assert!(
                    result
                        .unwrap_err()
                        .to_string()
                        .contains("Decimal128 overflow while materializing VM AVG")
                );
            } else {
                assert_eq!(result.unwrap(), TransitionDecision::Reject);
            }
            assert!(engine.state.scratch.scratch_agg_results.is_empty());
        }
    }

    #[test]
    fn accumulator_direct_predicate_skips_vm_scratch_hydration() {
        use super::{
            ExecutableIncrementalEvaluator, ExecutableSymbolEvaluator, NavigationReadView,
        };
        use crate::config::MatchRecognizeConfig;
        use crate::core::SymbolEvalMode;
        use crate::execution::matching::program::contracts::SymbolProgramTable;
        use crate::execution::matching::{
            add_count_accumulator, predicate_test_helper, test_user_symbol_program,
        };
        use crate::nfa::CompiledAutomaton;
        use crate::planning::predicate::VmScalarType;
        use datafusion::logical_expr::{col, lit};
        use datafusion::physical_expr::PhysicalExpr;
        use datafusion::scalar::ScalarValue;

        let pattern = NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
        let compiled =
            Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()]).unwrap());
        let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt32, false),
            Field::new("__mr_symbol_a", DataType::Boolean, false),
        ]));
        let base = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt32Array::from(vec![7])) as ArrayRef,
                Arc::new(BooleanArray::from(vec![true])),
            ],
        )
        .unwrap();
        let (batch, aggregate, _) = add_count_accumulator(base, a);
        let direct_plan = predicate_test_helper::compile(
            col("__mr_managed_agg_0").eq(lit(1_i64)),
            &[VmScalarType::Int64],
            vec![],
        );
        let source_expr: Arc<dyn PhysicalExpr> =
            Arc::new(datafusion::physical_expr::expressions::Literal::new(
                ScalarValue::Boolean(Some(true)),
            ));
        let layout = RegisterLayout::builder(0, vec![AggregateLayout::default()])
            .vm_tier(VmTier::Standard)
            .try_build()
            .unwrap();
        let programs = SymbolProgramTable::try_new(
            vec![test_user_symbol_program(
                a,
                SymbolEvalMode::Incremental,
                Some(source_expr),
                None,
                vec![],
                Some(direct_plan),
            )],
            layout,
        )
        .unwrap();
        let batch_schema = batch.schema();
        let matcher = build_test_matcher(
            Arc::clone(&batch_schema),
            pattern,
            compiled,
            &MatchRecognizeConfig::default(),
            move |input| {
                input.aggregate_programs = vec![aggregate];
                input.symbols.symbol_programs = programs;
            },
        )
        .unwrap();
        assert!(matcher.aggregate_backend_set().requires_accumulator_state());
        assert!(!matcher.aggregate_backend_set().is_registers_only());
        let evaluator = matcher.symbol_programs()[a.index()]
            .user()
            .unwrap()
            .evaluator();
        let ExecutableSymbolEvaluator::Incremental(
            ExecutableIncrementalEvaluator::Direct { predicate, .. },
        ) = evaluator
        else {
            panic!("expected direct predicate");
        };

        let input = BatchCollection::try_new(vec![batch], batch_schema).unwrap();
        let mut engine_state = AggregateEngineState::default();
        let mut engine = AggregateEngine::new(
            &matcher,
            matcher.program.base_variant(),
            &input,
            &matcher.program.aggregate_hot_tables().columns,
            &mut engine_state,
            0,
            0,
            0,
            1,
        );
        engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();
        let registers = matcher.runtime_vm_layout().initial_registers();

        for (count, expected) in [
            (1_i64, TransitionDecision::AcceptFinal),
            (2_i64, TransitionDecision::Reject),
        ] {
            engine.state.scratch.scratch_agg_results =
                vec![ScalarValue::Int64(Some(count))];
            engine.state.scratch.scratch_agg_results_primitive.clear();
            let mut reports = Vec::new();
            let decision = engine
                .evaluate_direct_predicate(
                    &registers,
                    NavigationReadView::Empty,
                    a,
                    predicate,
                    &mut |units| {
                        reports.push(units);
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(decision, expected);
            assert_eq!(reports, [4]);
            assert!(
                engine
                    .state
                    .scratch
                    .scratch_agg_results_primitive
                    .is_empty()
            );
        }
    }

    #[cfg(target_pointer_width = "64")]
    fn offset_case(
        with_alternation: bool,
    ) -> (
        crate::execution::matching::PatternMatcher,
        BatchCollection,
        SymbolId,
    ) {
        use crate::execution::matching::{add_count_register, deterministic_test_config};

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt32, false),
            Field::new("__mr_symbol_a", DataType::Boolean, false),
            Field::new("__mr_symbol_b", DataType::Boolean, false),
        ]));
        let base = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(UInt32Array::from(vec![0])) as ArrayRef,
                Arc::new(BooleanArray::from(vec![true])) as ArrayRef,
                Arc::new(BooleanArray::from(vec![false])) as ArrayRef,
            ],
        )
        .unwrap();
        let repeated = if with_alternation {
            Pattern::Alternation(vec![
                Pattern::Symbol(Symbol::Named("A".into())),
                Pattern::Symbol(Symbol::Named("B".into())),
            ])
        } else {
            Pattern::Symbol(Symbol::Named("A".into()))
        };
        let normalized = NormalizedPattern::Ast(Pattern::Repetition(
            Box::new(repeated),
            RepetitionQuantifier::OneOrMore,
        ));
        let automaton = Arc::new(
            crate::nfa::CompiledAutomaton::compile(
                &normalized,
                &["A".into(), "B".into()],
            )
            .unwrap(),
        );
        let symbol_id = SymbolId::try_new(1, automaton.num_symbols()).unwrap();
        let (batch, aggregate_program, _) = add_count_register(base, symbol_id);
        let layout = RegisterLayout::builder(
            1,
            vec![AggregateLayout {
                slot: Some(SlotInfo::int64(0)),
                value_source: AggregateValueSource::Register { slot: 0 },
                ..AggregateLayout::default()
            }],
        )
        .vm_tier(VmTier::Compact)
        .try_build()
        .unwrap();
        let symbol_programs = test_symbol_programs_with_vm_for_automaton(
            automaton.as_ref(),
            &[],
            &[],
            vec![
                vec![RegisterWriter::Count {
                    aggregate: 0,
                    input: None,
                }],
                vec![],
            ],
            layout,
        );
        let matcher = build_test_matcher(
            batch.schema(),
            normalized,
            automaton,
            &deterministic_test_config(),
            move |input| {
                input.symbols.symbol_programs = symbol_programs;
                input.aggregate_programs = vec![aggregate_program];
            },
        )
        .unwrap();
        let collection =
            BatchCollection::try_new(vec![batch.clone()], batch.schema()).unwrap();
        (matcher, collection, symbol_id)
    }

    #[cfg(target_pointer_width = "64")]
    fn compact_state(match_start_row: AbsoluteRow) -> ActiveThread {
        ActiveThread {
            navigation: None,
            register_spill: None,
            accumulators: None,
            inner: ActiveNFAState {
                state_id: crate::execution::test_support::test_automaton_state_id(0),
                path: None,
                match_start_row,

                registers: [0; 16],
                deferred_history_fingerprint: 0,
            },
            position_tracking: None,
            labeled_position_tracking: None,
            primitive_values: None,
            is_consumed: false,
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn offset_only_checks_relative_domain_without_history_storage() {
        let (matcher, collection, sym_id) = offset_case(true);
        let variant = matcher.program.base_variant();
        assert!(variant.requires_position_offset());
        assert!(variant.empty_position_tracking().is_none());
        assert!(variant.empty_labeled_tracking().is_none());
        let mut state = AggregateEngineState::default();
        let overlong = u32::MAX as usize + 1;
        let mut engine = AggregateEngine::new(
            &matcher,
            variant,
            &collection,
            &matcher.program.aggregate_hot_tables().columns,
            &mut state,
            0,
            0,
            overlong,
            1,
        );
        let mut next = compact_state(AbsoluteRow::ZERO);
        let error = engine
            .record_accepted_row(&mut next, sym_id, 1, &mut |_| Ok(()))
            .unwrap_err();
        assert!(matches!(
            error,
            datafusion::common::DataFusionError::ResourcesExhausted(_)
        ));

        let late_origin = u32::MAX as usize + 10_000;
        engine.global_row_offset = late_origin;
        next.inner.match_start_row = AbsoluteRow::new(late_origin as u64);
        engine
            .record_accepted_row(&mut next, sym_id, 1, &mut |_| Ok(()))
            .unwrap();

        let (tracking_free, collection, sym_id) = offset_case(false);
        let variant = tracking_free.program.base_variant();
        assert!(!variant.requires_position_offset());
        assert!(variant.empty_position_tracking().is_none());
        assert!(variant.empty_labeled_tracking().is_none());
        let mut state = AggregateEngineState::default();
        let mut engine = AggregateEngine::new(
            &tracking_free,
            variant,
            &collection,
            &[],
            &mut state,
            0,
            0,
            overlong,
            1,
        );
        let mut next = compact_state(AbsoluteRow::ZERO);
        engine
            .record_accepted_row(&mut next, sym_id, 1, &mut |_| Ok(()))
            .unwrap();
    }

    #[test]
    fn position_offsets_use_relative_coordinates_and_reject_reversed_rows() {
        let late = u64::from(u32::MAX) + 10_000;
        for (start, row, expected) in [(late, late + 7, Some(7)), (10, 9, None)] {
            let result =
                checked_position_offset(AbsoluteRow::new(start), AbsoluteRow::new(row));
            if let Some(expected) = expected {
                assert_eq!(result.unwrap().as_u32(), expected);
            } else {
                assert!(matches!(
                    result.unwrap_err(),
                    datafusion::common::DataFusionError::Internal(_)
                ));
            }
        }
    }

    #[test]
    fn primitive_snapshot_lifecycle_creates_resizes_replaces_and_invalidates_values() {
        let memory = new_unbounded_state_memory();
        let mut values = None;
        for expected in [
            vec![AggregateValue::Int64(3)],
            vec![AggregateValue::Int64(1), AggregateValue::Int64(2)],
            vec![AggregateValue::Int64(8), AggregateValue::Int64(9)],
        ] {
            values = merge_primitive_values(values, &expected, &memory).unwrap();
            assert_eq!(values.as_ref().unwrap().as_slice(), expected);
        }
        assert!(
            merge_primitive_values(values, &[], &memory)
                .unwrap()
                .is_none()
        );
    }
}
