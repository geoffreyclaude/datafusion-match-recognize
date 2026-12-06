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

//! Outer row-scanning loop that drives the pattern matcher.

mod driver;
pub(crate) mod transition;

use self::driver::ScanLoopDriver;
use super::policies::{AnchorPolicy, CheckAnchors, IgnoreAnchors};
use super::state::{ActiveTier, ScanContext};
use crate::core::AbsoluteRow;
use crate::execution::common::coordinates::absolute_row_from_usize;
use crate::execution::common::progress::ComputeStep;
use crate::execution::matching::PatternMatcher;
use crate::execution::matching::row_loop::compiled_program::ExecutablePatternVariant;
use crate::execution::matching::row_loop::types::ActiveNFAState;
use crate::execution::matching::symbol_columns::MultiBatchBoolColumns;
use crate::execution::storage::collection::BatchCollection;
use crate::nfa::AutomatonStateId;
use datafusion::common::{DataFusionError, Result};

/// Data sources for the scan.
pub(crate) struct ScanSource<'a> {
    pub(crate) provider: &'a MultiBatchBoolColumns,
    pub(crate) input_buffer: &'a BatchCollection,
}

/// Provider-local `row_idx` and physical-plus-optional-virtual `total_rows` bound.
#[derive(Clone, Copy)]
pub(crate) struct ScanRange {
    pub(crate) row_idx: usize,
    pub(crate) total_rows: usize,
    /// Absolute exclusive end of rows eligible to start new matches (may be
    /// smaller than `read_end_row` for Halo chunks with a right-tail).
    pub(crate) candidate_end_row: usize,
    /// Absolute exclusive end of rows the scan may read while extending an
    /// in-range match start.
    pub(crate) read_end_row: usize,
    pub(crate) global_row_offset: usize,
    pub(crate) absolute_partition_start: usize,
    pub(crate) has_virtual_row: bool,
}

/// Consolidated session data for a single row-loop invocation.
pub(crate) struct RowLoopSession<'a, 'ctx> {
    pub(crate) program: &'a ExecutablePatternVariant,
    pub(crate) source: ScanSource<'a>,
    pub(crate) range: ScanRange,
    pub(crate) ctx: &'ctx mut ScanContext,
    pub(crate) yield_policy: crate::config::YieldPolicy,
}

#[derive(Clone, Copy)]
pub(super) struct ScanCoordinates {
    pub(super) provider_origin: usize,
    pub(super) partition_len: usize,
    pub(super) work_len: usize,
    pub(super) match_start: AbsoluteRow,
    pub(super) provider_origin_abs: AbsoluteRow,
    pub(super) provider_end: AbsoluteRow,
}

impl RowLoopSession<'_, '_> {
    pub(super) fn coordinates(&self) -> Result<ScanCoordinates> {
        let provider_origin = self
            .ctx
            .partition
            .partition_start_row
            .checked_add(self.range.global_row_offset)
            .ok_or_else(|| {
                DataFusionError::ResourcesExhausted(
                    "MATCH_RECOGNIZE provider origin exceeds usize".into(),
                )
            })?;
        let partition_len = self.range.read_end_row.checked_sub(provider_origin).ok_or_else(
            || {
                DataFusionError::Internal(format!(
                    "MATCH_RECOGNIZE read end {} precedes provider origin {provider_origin}",
                    self.range.read_end_row
                ))
            },
        )?;
        let work_len = partition_len.checked_add(usize::from(self.range.has_virtual_row)).ok_or_else(|| {
            DataFusionError::ResourcesExhausted(format!(
                "MATCH_RECOGNIZE scan extent cannot represent {partition_len} physical rows plus a virtual end in usize"
            ))
        })?;
        let match_start =
            self.range
                .row_idx
                .checked_add(provider_origin)
                .ok_or_else(|| {
                    DataFusionError::ResourcesExhausted(
                        "MATCH_RECOGNIZE match start exceeds usize".into(),
                    )
                })?;
        Ok(ScanCoordinates {
            provider_origin,
            partition_len,
            work_len,
            match_start: absolute_row_from_usize(match_start, "match start")?,
            provider_origin_abs: absolute_row_from_usize(
                provider_origin,
                "provider origin",
            )?,
            provider_end: absolute_row_from_usize(
                self.range.read_end_row,
                "provider end",
            )?,
        })
    }
}

type ScanOutcome = Result<ComputeStep>;

#[derive(Clone, Copy)]
enum CandidateScanEntry {
    Start,
    Resume,
}

impl PatternMatcher {
    pub(crate) fn start_candidate_scan<'a, 'ctx>(
        &self,
        session: RowLoopSession<'a, 'ctx>,
    ) -> ScanOutcome {
        session.ctx.prepare_next_start()?;
        self.scan_candidate(session, CandidateScanEntry::Start)
    }

    pub(crate) fn resume_candidate_scan<'a, 'ctx>(
        &self,
        session: RowLoopSession<'a, 'ctx>,
    ) -> ScanOutcome {
        if !session.ctx.has_live_continuation() {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE cannot resume an idle candidate scan"
            );
        }
        if session.ctx.lane_continuation_is_live() {
            let program =
                session
                    .program
                    .enabled_lane_scan_program(self)
                    .ok_or_else(|| {
                        DataFusionError::Internal(
                            "MATCH_RECOGNIZE live lane continuation became ineligible"
                                .into(),
                        )
                    })?;
            let variant = session.program;
            let mut lane = super::lane_scan::LaneCollection::new();
            let result = super::lane_scan::resume_candidate_scan(
                self, program, session, &mut lane,
            );
            lane.record_routes(self, variant);
            return result;
        }
        self.scan_candidate(session, CandidateScanEntry::Resume)
    }

    fn scan_candidate<'a, 'ctx>(
        &self,
        session: RowLoopSession<'a, 'ctx>,
        entry: CandidateScanEntry,
    ) -> ScanOutcome {
        if session.program.automaton().has_anchors() {
            let provider_origin = session
                .ctx
                .partition
                .partition_start_row
                .checked_add(session.range.global_row_offset)
                .ok_or_else(|| {
                    DataFusionError::ResourcesExhausted(
                        "MATCH_RECOGNIZE anchor provider origin cannot be represented as usize"
                            .to_string(),
                    )
                })?;
            let virt_row = session
                .range
                .row_idx
                .checked_add(provider_origin)
                .ok_or_else(|| {
                    DataFusionError::ResourcesExhausted(
                        "MATCH_RECOGNIZE anchor row cannot be represented as usize"
                            .to_string(),
                    )
                })?;
            let total_virt_rows = session
                .range
                .total_rows
                .checked_add(provider_origin)
                .ok_or_else(|| {
                DataFusionError::ResourcesExhausted(
                    "MATCH_RECOGNIZE anchor input end cannot be represented as usize"
                        .to_string(),
                )
            })?;
            let anchor_policy = CheckAnchors {
                virt_row,
                total_virt_rows,
                absolute_partition_start: session.range.absolute_partition_start,
                has_virtual_end: session.range.has_virtual_row,
            };
            self.scan_candidate_impl(session, entry, anchor_policy)
        } else {
            self.scan_candidate_impl(session, entry, IgnoreAnchors)
        }
    }

    fn scan_candidate_impl<'a, 'ctx, AP: AnchorPolicy>(
        &'a self,
        mut session: RowLoopSession<'a, 'ctx>,
        entry: CandidateScanEntry,
        anchor_policy: AP,
    ) -> ScanOutcome {
        if matches!(entry, CandidateScanEntry::Start) {
            let active_tier = self.resolve_active_tier();
            session.ctx.thread_store.select_tier(
                active_tier,
                session.program.automaton().nfa().state_count(),
            )?;
            if let Some(metrics) = &self.services.metrics {
                metrics.route_scan_generic.add(1);
                let tier = match active_tier {
                    ActiveTier::Compact => &metrics.route_tier_compact,
                    ActiveTier::Standard => &metrics.route_tier_standard,
                    ActiveTier::Accumulator => &metrics.route_tier_accumulator,
                };
                tier.add(1);
                let path = if session.program.path_representation().uses_compact_paths() {
                    &metrics.route_path_compact
                } else {
                    &metrics.route_path_ordinary
                };
                path.add(1);
                session
                    .program
                    .symbol_execution_plan()
                    .record_evaluator_routes(
                        metrics,
                        !self.aggregate_backend_set().supports_lifted_state(),
                        1,
                    );
            }
        }
        session.ctx.ensure_capacity(
            session.program.automaton().nfa().state_count(),
            session.program.automaton().id_to_symbol().len(),
        )?;

        if matches!(entry, CandidateScanEntry::Start)
            && let Err(error) = self.initialize_partition_start_state(&mut session)
        {
            session.ctx.discard_candidate_scan();
            return Err(error);
        }

        self.run_scan_driver_for_active_tier(session, anchor_policy)
    }

    #[inline]
    fn resolve_active_tier(&self) -> ActiveTier {
        // Preserve backend route reporting and navigation initialization.
        if !self.aggregate_backend_set().supports_lifted_state() {
            return ActiveTier::Accumulator;
        }
        use crate::core::vm::VmTier;
        match self.runtime_vm_layout().tier() {
            VmTier::Compact => ActiveTier::Compact,
            VmTier::Standard => ActiveTier::Standard,
        }
    }

    fn initial_active_thread(
        &self,
        variant: &ExecutablePatternVariant,
        start_state: AutomatonStateId,
        match_start: AbsoluteRow,
        state_memory: &datafusion::execution::memory_pool::MemoryReservation,
    ) -> Result<super::types::ActiveThread> {
        let layout = self.runtime_vm_layout();
        let register_spill = if layout.needs_register_spill() {
            Some(super::types::SharedRegisterFrame(
                super::types::AccountedCowSlice::try_from_slice(
                    layout.initial_registers_slice(),
                    state_memory,
                )?,
            ))
        } else {
            None
        };
        Ok(super::types::ActiveThread::new(
            ActiveNFAState {
                state_id: start_state,
                path: None,
                match_start_row: match_start,
                registers: layout.initial_inline_registers(),
                deferred_history_fingerprint: 0,
            },
            None,
            variant.empty_position_tracking().cloned(),
            variant.empty_labeled_tracking().cloned(),
            None,
        )
        .with_register_spill(register_spill))
    }

    fn initialize_partition_start_state<'a, 'ctx>(
        &self,
        session: &mut RowLoopSession<'a, 'ctx>,
    ) -> Result<()> {
        let coordinates = session.coordinates()?;
        let match_start = coordinates.match_start;
        let start_state = session.program.automaton().nfa().start_state();
        session.ctx.scan_state.reset(session.range.row_idx);
        let next_generation = session.ctx.thread_store.active_generation.next();

        let factories = &self.program.aggregate_hot_tables().factories;
        let initial_accumulators = if session.ctx.thread_store.selected_tier()
            == Some(ActiveTier::Accumulator)
            && !factories.is_empty()
        {
            Some(super::types::AccumulatorSet::try_new(
                std::iter::repeat_with(|| None)
                    .take(factories.len())
                    .collect(),
                session.ctx.thread_store.state_memory(),
            )?)
        } else {
            None
        };

        let mut state = self.initial_active_thread(
            session.program,
            start_state,
            match_start,
            session.ctx.thread_store.state_memory(),
        )?;
        state.put_accumulators(initial_accumulators);
        let buffers = session.ctx.thread_store.buffers.as_mut().ok_or_else(|| {
            datafusion::common::internal_datafusion_err!(
                "MATCH_RECOGNIZE thread buffers were not selected before initialization"
            )
        })?;
        debug_assert!(
            buffers.active.is_empty(),
            "fresh scan retained active states"
        );
        crate::execution::common::memory::try_reserve_accounted(
            &mut buffers.active,
            &buffers.memory,
            1,
            "active",
        )?;
        buffers.active.push(state);
        session.ctx.thread_store.active_generation = next_generation;

        debug_assert!(
            session.ctx.thread_store.node_arena.is_empty(),
            "fresh scan retained path nodes"
        );
        session.ctx.symbols.pre_checks.fill(true);
        session.ctx.symbols.or_passes.fill(false);
        session
            .ctx
            .begin_continuation(
                match_start,
                coordinates.provider_origin_abs,
                coordinates.provider_end,
                self.program.config().max_prev_offset,
                session.range.has_virtual_row,
                false,
            )
            .map(|_| ())
    }

    /// Run the shared scan driver using the selected thread buffers.
    fn run_scan_driver_for_active_tier<'a, 'ctx, AP: AnchorPolicy>(
        &'a self,
        mut session: RowLoopSession<'a, 'ctx>,
        mut anchor_policy: AP,
    ) -> ScanOutcome {
        // The driver borrows the whole selected tier and the common scan context
        // independently. Return the tier, including every lease, on every outcome.
        let mut buffers = session.ctx.thread_store.buffers.take();
        let outcome = match buffers.as_mut() {
            Some(buffers) => {
                ScanLoopDriver::new(self, &mut session, buffers, &mut anchor_policy)
                    .step()
            }
            None => datafusion::common::internal_err!(
                "MATCH_RECOGNIZE scan has no active thread tier"
            ),
        };
        session.ctx.thread_store.buffers = buffers;
        outcome
    }
}

#[cfg(test)]
mod tests;
