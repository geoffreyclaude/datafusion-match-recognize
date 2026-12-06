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

//! Pool-accounted candidate banks, DEFINE values, and compressed lane histories.

use super::LaneState;
use super::ir::LaneScanProgram;
use super::path::LanePathCursor;
use super::path::LanePathRun;
use super::shadow_frontier::ShadowFrontier;
use crate::core::AbsoluteRow;
use crate::core::PhysicalRowCount;
use crate::core::SymbolId;
use crate::execution::matching::ExecutableDirectCountSummary;
use crate::execution::matching::graph::fallible_vec::filled;
use crate::execution::matching::path::compact_path_node;
use crate::execution::matching::row_loop::compiled_program::ExecutablePatternVariant;
use crate::execution::matching::selection::AcceptingCandidate;
use crate::execution::matching::selection::BestMatch;
use crate::execution::storage::ReductionCarry;
use crate::execution::storage::history_buffer::SharedHistoryBuffer;
use crate::nfa::{AutomatonStateId, CompiledAutomaton};
use datafusion::common::DataFusionError;
use datafusion::common::Result;
use datafusion::execution::memory_pool::MemoryReservation;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DirectScan {
    Ready,
    Running,
    Disabled,
}

/// Per-row safe next-start floor tracking for static Lane scans (used on
/// candidate failure, and under `SKIP PAST LAST ROW` after an early incumbent).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum LaneReplayFloorMode {
    #[default]
    Disabled,
    MandatoryStartAnchor,
    GreedyPrefix {
        prefix_mask: u64,
        prefix_intact: bool,
    },
    Shadow,
}

#[cfg(test)]
mod tests;

/// A recoverable storage limit, distinct from allocation and query errors.
#[derive(Debug)]
pub(crate) struct LaneCapacityMiss {
    detail: &'static str,
}

impl std::fmt::Display for LaneCapacityMiss {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "MATCH_RECOGNIZE {}", self.detail)
    }
}

impl std::error::Error for LaneCapacityMiss {}

pub(crate) fn is_lane_capacity_miss(error: &DataFusionError) -> bool {
    matches!(error, DataFusionError::External(error) if error.is::<LaneCapacityMiss>())
}

fn capacity_error(detail: &'static str) -> DataFusionError {
    DataFusionError::External(Box::new(LaneCapacityMiss { detail }))
}

/// Borrowed pre-folded reduction carries for the elected incumbent lane.
#[derive(Clone, Copy)]
pub(crate) struct PreFoldedReductions<'a>(AbsoluteRow, &'a [usize], &'a [ReductionCarry]);

impl PreFoldedReductions<'_> {
    pub(crate) fn get(&self, idx: usize) -> Option<(AbsoluteRow, ReductionCarry)> {
        self.1.binary_search(&idx).ok().map(|p| (self.0, self.2[p]))
    }
}

/// Lazily allocated per-lane reduction carries populated only on batch eviction.
struct LaneReductionCarries {
    summary_indices: Box<[usize]>,
    folded_through: Box<[AbsoluteRow]>,
    carries: Box<[ReductionCarry]>,
    // Declared last so boxed slices drop before releasing the reservation.
    memory: MemoryReservation,
}

impl LaneReductionCarries {
    fn try_new(
        slots: usize,
        start: AbsoluteRow,
        summaries: &[ExecutableDirectCountSummary],
        mem: &MemoryReservation,
    ) -> Result<Option<Self>> {
        let (mut indices, mut init) = (Vec::new(), Vec::new());
        for (i, s) in summaries.iter().enumerate() {
            if let Some(spec) = s.reduction().filter(|r| r.managed_aggregate.is_none()) {
                indices.push(i);
                init.push(ReductionCarry::initial(spec)?);
            }
        }
        let w = indices.len();
        if w == 0 {
            return Ok(None);
        }
        let total = slots.checked_mul(w).ok_or_else(|| exhausted("carries"))?;
        let bytes = w
            .checked_mul(size_of::<usize>())
            .and_then(|b| b.checked_add(slots.checked_mul(size_of::<AbsoluteRow>())?))
            .and_then(|b| b.checked_add(total.checked_mul(size_of::<ReductionCarry>())?))
            .ok_or_else(|| exhausted("carry bytes"))?;
        let memory = mem.new_empty();
        memory.try_resize(bytes)?;
        let folded_through = filled(slots, start, "carry cursors")?.into_boxed_slice();
        let mut carries = filled(total, init[0], "carries")?;
        for c in carries.chunks_exact_mut(w) {
            c.copy_from_slice(&init);
        }
        Ok(Some(Self {
            summary_indices: indices.into_boxed_slice(),
            folded_through,
            carries: carries.into_boxed_slice(),
            memory,
        }))
    }

    fn copy_slot(&mut self, src: usize, dst: usize) {
        let w = self.summary_indices.len();
        self.folded_through[dst] = self.folded_through[src];
        self.carries.copy_within(src * w..(src + 1) * w, dst * w);
    }

    fn slot_view(&self, slot: usize) -> PreFoldedReductions<'_> {
        let w = self.summary_indices.len();
        let cs = &self.carries[slot * w..(slot + 1) * w];
        PreFoldedReductions(self.folded_through[slot], &self.summary_indices, cs)
    }

    fn fold_slot(
        &mut self,
        slot: usize,
        program: &LaneScanProgram,
        runs: &[LanePathRun],
        target_end: AbsoluteRow,
        summaries: &[ExecutableDirectCountSummary],
        history: &SharedHistoryBuffer,
    ) -> Result<()> {
        let (from, target) = (self.folded_through[slot].as_u64(), target_end.as_u64());
        if from >= target {
            return Ok(());
        }
        debug_assert!(target <= usize::MAX as u64);
        let w = self.summary_indices.len();
        let carries = &mut self.carries[slot * w..(slot + 1) * w];
        let mut fold_slice = |batch_idx, sym: Option<SymbolId>, off, len| -> Result<()> {
            let batch = history.batch(batch_idx);
            for (&i, c) in self.summary_indices.iter().zip(&mut *carries) {
                let s = &summaries[i];
                if s.symbol_id().is_none_or(|id| sym == Some(id)) {
                    let col = batch.column(s.input_column().expect("reduction"));
                    c.update(s, col, off, len, &self.memory)?;
                }
            }
            Ok(())
        };
        if program.capacity.path_runs_per_lane == 0 {
            let (mut at, hi) = (from as usize, target as usize);
            while at < hi {
                let (b, loc) = history.locate(at)?;
                let n = (hi - at).min(history.batch(b).num_rows() - loc);
                fold_slice(b, None, loc, n)?;
                at += n;
            }
        } else {
            for run in runs {
                let rs = run.first_row().as_u64();
                let re = rs + run.steps().as_u64();
                if re <= from || rs >= target {
                    continue;
                }
                let (lo, hi) = (from.max(rs), target.min(re));
                let (edge0, period) = run.edge_and_period(program, lo - rs)?;
                let (mut at, hi_u) = (lo as usize, hi as usize);
                while at < hi_u {
                    let (b, loc) = history.locate(at)?;
                    let n = (hi_u - at).min(history.batch(b).num_rows() - loc);
                    if period == 1 {
                        fold_slice(b, Some(edge0.symbol_id), loc, n)?;
                    } else {
                        for o in 0..n {
                            let rel = (at + o) as u64 - rs;
                            let sym = run.edge_and_period(program, rel)?.0.symbol_id;
                            fold_slice(b, Some(sym), loc + o, 1)?;
                        }
                    }
                    at += n;
                }
            }
        }
        self.folded_through[slot] = target_end;
        Ok(())
    }
}

/// Pool-accounted state for one candidate scan.
///
/// Successors are staged in the inactive bank and cannot become active until
/// `finish_row`.
pub(crate) struct LaneScanState {
    pub(crate) program: Arc<LaneScanProgram>,
    pub(super) direct: DirectScan,
    registers: Box<[u64]>,
    navigation: Box<[u64]>,
    register_words: usize,
    navigation_words: usize,
    pub(crate) lanes: Box<[LaneState]>,
    pub(crate) histories: Box<[LanePathRun]>,
    reduction_carries: Option<LaneReductionCarries>,
    shadow: Option<ShadowFrontier>,
    memory: MemoryReservation,
    // An idle lane still owns encoded tables after active_variant/cache eviction.
    runtime_memory: Option<Arc<MemoryReservation>>,
    pub(crate) candidate_start: Option<AbsoluteRow>,
    active_bank: usize,
    staging_slot: usize,
    incumbent_slot: usize,
    pub(crate) active_len: usize,
    pub(crate) next_len: usize,
    pub(crate) incumbent: Option<AcceptingCandidate>,
    replay_floor_mode: LaneReplayFloorMode,
    replay_floor: Option<AbsoluteRow>,
}

#[derive(Clone, Copy)]
pub(crate) struct LaneView<'a> {
    pub(crate) state: LaneState,
    pub(crate) registers: &'a [u64],
    pub(crate) navigation: &'a [u64],
    pub(crate) history: &'a [LanePathRun],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LaneSuccessorAction {
    Discard,
    Append,
}

#[derive(Clone, Copy)]
pub(crate) struct LanePublication {
    action: LaneSuccessorAction,
    incumbent: Option<AcceptingCandidate>,
    pub(crate) row_complete: bool,
    pub(crate) work: usize,
}

fn invalid() -> DataFusionError {
    DataFusionError::Internal("MATCH_RECOGNIZE invalid lane continuation".into())
}

fn exhausted(message: &'static str) -> DataFusionError {
    DataFusionError::ResourcesExhausted(format!("MATCH_RECOGNIZE {message}"))
}

impl LaneScanState {
    pub(crate) fn is_for(&self, program: &Arc<LaneScanProgram>) -> bool {
        Arc::ptr_eq(&self.program, program)
    }
    /// Runtime-pruned programs must retain their shared lease for the entire
    /// lane lifetime. Plan-owned base programs have no runtime reservation.
    pub(crate) fn retain_variant_memory(&mut self, variant: &ExecutablePatternVariant) {
        debug_assert!(
            variant
                .lane_scan_program()
                .is_some_and(|program| self.is_for(program))
        );
        if self.runtime_memory.is_none() {
            self.runtime_memory = variant.runtime_memory();
        }
    }
    pub(crate) fn discard_candidate(&mut self) {
        self.candidate_start = None;
        self.active_len = 0;
        self.next_len = 0;
        self.incumbent = None;
        self.reduction_carries = None;
        self.replay_floor_mode = LaneReplayFloorMode::Disabled;
        self.replay_floor = None;
    }
    pub(crate) const fn candidate_is_live(&self) -> bool {
        self.candidate_start.is_some()
    }
    pub(crate) const fn is_at_row_boundary(&self) -> bool {
        self.next_len == 0
    }
    pub(crate) const fn selection_is_open(&self) -> bool {
        self.active_len != 0 || self.next_len != 0
    }
    pub(crate) fn scratch_registers_mut(&mut self) -> &mut [u64] {
        let slot = self.scratch_slot();
        let words = self.register_words;
        &mut self.registers[slot * words..(slot + 1) * words]
    }
    pub(crate) fn scratch_navigation_mut(&mut self) -> &mut [u64] {
        let slot = self.scratch_slot();
        let words = self.navigation_words;
        &mut self.navigation[slot * words..(slot + 1) * words]
    }
    pub(crate) fn scratch_payload_mut(&mut self) -> (&mut [u64], &mut [u64]) {
        let slot = self.scratch_slot();
        let reg_words = self.register_words;
        let nav_words = self.navigation_words;
        (
            &mut self.registers[slot * reg_words..(slot + 1) * reg_words],
            &mut self.navigation[slot * nav_words..(slot + 1) * nav_words],
        )
    }
    /// Continue a direct prefix at its fork row without replaying earlier rows.
    pub(crate) fn seed_from_direct(
        &mut self,
        match_start: AbsoluteRow,
        state_id: AutomatonStateId,
        runs: &[LanePathRun],
        registers: &[u64],
        navigation: &[u64],
    ) -> Option<usize> {
        if runs.len() > self.program.capacity.path_runs_per_lane {
            return None;
        }
        let history_runs = u32::try_from(runs.len()).ok()?;
        self.reset_candidate(match_start);
        self.lanes[0] = LaneState {
            state_id,
            history_runs,
        };
        if !runs.is_empty() {
            let dst = self.history_range(0).start;
            self.histories[dst..dst + runs.len()].copy_from_slice(runs);
        }
        self.direct = DirectScan::Disabled;
        let reg_words = self.register_words;
        if reg_words != 0 {
            self.registers[..reg_words].copy_from_slice(&registers[..reg_words]);
        }
        let nav_words = self.navigation_words;
        if nav_words != 0 {
            self.navigation[..nav_words].copy_from_slice(&navigation[..nav_words]);
        }
        Some(runs.len() + reg_words + nav_words)
    }

    fn copy_payload(&mut self, source: usize, destination: usize) {
        if self.register_words != 0 {
            self.registers.copy_within(
                source * self.register_words..(source + 1) * self.register_words,
                destination * self.register_words,
            );
        }
        if self.navigation_words != 0 {
            self.navigation.copy_within(
                source * self.navigation_words..(source + 1) * self.navigation_words,
                destination * self.navigation_words,
            );
        }
    }
    fn payload_copy_work(&self) -> usize {
        self.register_words + self.navigation_words
    }

    pub(crate) fn try_new(
        program: Arc<LaneScanProgram>,
        state_memory: &MemoryReservation,
    ) -> Result<Self> {
        let capacity = program.capacity;
        let (
            lane_slots,
            register_slots,
            navigation_slots,
            history_slots,
            scan_resource_bytes,
        ) = super::compiler::resource_layout_with_navigation(
            capacity.live_lanes,
            capacity.path_runs_per_lane,
            program.register_words,
            program.navigation_words,
        )
        .ok_or_else(|| exhausted("lane storage layout exceeds capacity"))?;
        debug_assert_eq!(scan_resource_bytes, capacity.scan_resource_bytes);
        let memory = state_memory.new_empty();
        memory
            .try_resize(scan_resource_bytes)
            .map_err(|error| {
                DataFusionError::ResourcesExhausted(format!(
                    "MATCH_RECOGNIZE lane scan could not reserve {scan_resource_bytes} bytes: {error}"
                ))
            })?;
        let lanes = filled(
            lane_slots,
            LaneState {
                state_id: program.transitions.start_state(),
                history_runs: 0,
            },
            "lane slots",
        )?
        .into_boxed_slice();
        let registers = filled(register_slots, 0, "lane registers")?.into_boxed_slice();
        let navigation =
            filled(navigation_slots, 0, "lane navigation")?.into_boxed_slice();
        let histories = filled(history_slots, LanePathRun::EMPTY, "lane history slots")?
            .into_boxed_slice();
        Ok(Self {
            register_words: program.register_words,
            navigation_words: program.navigation_words,
            program,
            lanes,
            direct: DirectScan::Disabled,
            registers,
            navigation,
            histories,
            reduction_carries: None,
            shadow: None,
            memory,
            runtime_memory: None,
            candidate_start: None,
            active_bank: 0,
            staging_slot: lane_slots - 2,
            incumbent_slot: lane_slots - 1,
            active_len: 0,
            next_len: 0,
            incumbent: None,
            replay_floor_mode: LaneReplayFloorMode::Disabled,
            replay_floor: None,
        })
    }

    fn reset_candidate(&mut self, match_start: AbsoluteRow) {
        self.candidate_start = Some(match_start);
        self.active_bank = 0;
        self.active_len = 1;
        self.next_len = 0;
        self.incumbent = None;
        self.incumbent_slot = self.lanes.len() - 1;
        self.reduction_carries = None;
        self.replay_floor_mode = LaneReplayFloorMode::Disabled;
        self.replay_floor = None;
    }

    pub(crate) fn start_candidate(&mut self, match_start: AbsoluteRow) -> usize {
        self.reset_candidate(match_start);
        self.lanes[0] = LaneState {
            state_id: self.program.transitions.start_state(),
            history_runs: 0,
        };
        self.direct = if self.program.direct_linear {
            DirectScan::Ready
        } else {
            DirectScan::Disabled
        };
        self.registers[..self.register_words]
            .copy_from_slice(&self.program.initial_registers[..self.register_words]);
        self.navigation[..self.navigation_words].fill(0);
        self.payload_copy_work()
    }

    #[inline]
    pub(crate) fn set_replay_floor_mode(&mut self, mode: LaneReplayFloorMode) {
        self.replay_floor_mode = mode;
    }

    pub(crate) fn enable_shadow_replay_floor(&mut self, start: usize) -> Result<()> {
        let p = &self.program;
        if self.shadow.is_none() {
            let sf =
                ShadowFrontier::try_new(p.sim_dom.len(), p.shadow_masks, &self.memory)?;
            self.shadow = Some(sf);
        }
        self.shadow.as_mut().expect("shadow").reset(start);
        self.replay_floor_mode = LaneReplayFloorMode::Shadow;
        Ok(())
    }

    pub(crate) fn record_consumed_row_for_replay_floor(
        &mut self,
        compiled: &CompiledAutomaton,
        row: usize,
        eligible: Option<u64>,
        bounds: (usize, bool),
    ) -> Result<usize> {
        let mut work = 0usize;
        let next = || row.checked_add(1).ok_or_else(|| exhausted("replay floor"));
        let floor = match (&mut self.replay_floor_mode, eligible) {
            (LaneReplayFloorMode::MandatoryStartAnchor, Some(_)) => Some(next()?),
            (
                LaneReplayFloorMode::GreedyPrefix {
                    prefix_mask,
                    prefix_intact,
                },
                Some(m),
            ) if *prefix_intact => {
                *prefix_intact = m & *prefix_mask != 0;
                Some(next()?)
            }
            (LaneReplayFloorMode::Shadow, None) => {
                let frontier = self.shadow.as_mut().ok_or_else(invalid)?;
                Some(frontier.flush_eof(row, bounds.0, false))
            }
            (LaneReplayFloorMode::Shadow, Some(mask)) => {
                let base = self.active_bank * self.program.capacity.live_lanes;
                let primary_states = (base..base + self.active_len)
                    .fold(0u64, |m, i| m | (1u64 << self.lanes[i].state_id.index()));
                let primary_accepted = self
                    .incumbent
                    .is_some_and(|i| i.end_row.as_u64() == row as u64);
                let frontier = self.shadow.as_mut().ok_or_else(invalid)?;
                let (live_floor, step_work) = frontier.step(
                    compiled,
                    &self.program.sim_dom,
                    row,
                    mask,
                    (primary_states, primary_accepted),
                    bounds,
                )?;
                work = step_work;
                Some(live_floor)
            }
            _ => None,
        };
        if let Some(f) = floor.map(|n| AbsoluteRow::new(n as u64)) {
            self.replay_floor = Some(self.replay_floor.map_or(f, |c| c.max(f)));
        }
        Ok(work)
    }

    #[inline]
    pub(crate) const fn replay_floor(&self) -> Option<AbsoluteRow> {
        self.replay_floor
    }

    pub(crate) const fn candidate_start(&self) -> Option<AbsoluteRow> {
        self.candidate_start
    }

    pub(crate) const fn incumbent(&self) -> Option<AcceptingCandidate> {
        self.incumbent
    }

    /// Freeze the same winning history for either driver's output. Their
    /// acceptance boundary may differ from the final consumed input row.
    pub(crate) fn selected_runs(&self) -> Result<super::CompactSelection<'_>> {
        let winner = self.incumbent.ok_or_else(|| {
            datafusion::common::internal_datafusion_err!(
                "selected Lane lost its incumbent"
            )
        })?;
        let mut sel = if self.program.capacity.path_runs_per_lane == 0 {
            super::CompactSelection::from_extent(
                winner.best_match.match_start_row,
                winner.end_row,
                winner.best_match.row,
            )?
        } else {
            super::CompactSelection::try_new(
                &self.program,
                self.view(self.incumbent_slot).history,
                winner.best_match.match_start_row,
                winner.end_row,
                winner.best_match.row,
            )?
        };
        sel.pre_folded = self
            .reduction_carries
            .as_ref()
            .map(|c| c.slot_view(self.incumbent_slot));
        Ok(sel)
    }

    /// Fold live-lane and incumbent reductions over expiring rows `< evict_end`
    /// and collect sorted, deduplicated rows `< evict_end` needed by pinned output.
    pub(crate) fn prepare_eviction(
        &mut self,
        summaries: &[ExecutableDirectCountSummary],
        history: &SharedHistoryBuffer,
        evict_end: usize,
        need_pinned: bool,
    ) -> Result<Vec<usize>> {
        let Some(start) = self.candidate_start else {
            return Ok(Vec::new());
        };
        if self.reduction_carries.is_none() {
            let n = self.lanes.len();
            self.reduction_carries =
                LaneReductionCarries::try_new(n, start, summaries, &self.memory)?;
        }
        let evict_u64 = evict_end as u64;
        let mut rows = Vec::new();
        if need_pinned {
            for r in [Some(start), self.incumbent.map(|i| i.end_row)]
                .into_iter()
                .flatten()
            {
                if r.as_u64() < evict_u64 {
                    rows.push(r.as_u64() as usize);
                }
            }
        }
        let base = self.active_bank * self.program.capacity.live_lanes;
        let stride = self.program.capacity.path_runs_per_lane;
        let evict_abs = AbsoluteRow::new(evict_u64);
        for slot in (base..base + self.active_len)
            .chain(self.incumbent.map(|_| self.incumbent_slot))
        {
            let len = self.lanes[slot].history_runs as usize;
            let runs = &self.histories[slot * stride..slot * stride + len];
            if let Some(c) = self.reduction_carries.as_mut() {
                let end = match (stride, slot == self.incumbent_slot) {
                    (0, true) => self
                        .incumbent
                        .map_or(start, |i| AbsoluteRow::new(i.end_row.as_u64() + 1)),
                    (0, false) => evict_abs,
                    _ => runs.last().map_or(start, |l| {
                        AbsoluteRow::new(l.first_row().as_u64() + l.steps().as_u64())
                    }),
                };
                c.fold_slot(
                    slot,
                    &self.program,
                    runs,
                    end.min(evict_abs),
                    summaries,
                    history,
                )?;
            }
            if need_pinned {
                for s in summaries {
                    if let (Some(e), Some(sym)) = (s.edge(), s.symbol_id())
                        && let Some(r) =
                            symbol_edge_row(&self.program, runs, sym, e.last)?
                        && r < evict_u64
                    {
                        rows.push(r as usize);
                    }
                }
            }
        }
        rows.sort_unstable();
        rows.dedup();
        Ok(rows)
    }

    pub(crate) fn incumbent_path(
        &self,
    ) -> Option<(LanePathCursor<'_>, PhysicalRowCount)> {
        let incumbent = self.incumbent?;
        let lane = self.incumbent_view()?;
        let steps = incumbent
            .end_row
            .checked_offset_from(incumbent.best_match.match_start_row)?
            .checked_add(PhysicalRowCount::new(1))?;
        Some((LanePathCursor::new(&self.program, lane.history), steps))
    }

    pub(crate) const fn successor_len(&self) -> usize {
        self.next_len
    }

    pub(crate) const fn active_len(&self) -> usize {
        self.active_len
    }

    fn view(&self, slot: usize) -> LaneView<'_> {
        let state = self.lanes[slot];
        LaneView {
            state,
            registers: &self.registers
                [slot * self.register_words..(slot + 1) * self.register_words],
            navigation: &self.navigation
                [slot * self.navigation_words..(slot + 1) * self.navigation_words],
            history: self.history(slot, state),
        }
    }

    #[cfg(test)]
    pub(crate) fn active(&self, index: usize) -> Option<LaneView<'_>> {
        (index < self.active_len).then(|| self.view(self.active_slot(index)))
    }

    pub(crate) fn active_state(&self, index: usize) -> Option<LaneState> {
        (index < self.active_len).then(|| self.lanes[self.active_slot(index)])
    }

    pub(crate) fn scratch(&self) -> LaneView<'_> {
        self.view(self.scratch_slot())
    }

    pub(crate) fn successor(&self, index: usize) -> Option<LaneView<'_>> {
        (index < self.next_len).then(|| self.view(self.successor_slot(index)))
    }

    pub(crate) fn successor_state(&self, index: usize) -> Option<LaneState> {
        (index < self.next_len).then(|| self.lanes[self.successor_slot(index)])
    }

    pub(crate) fn incumbent_view(&self) -> Option<LaneView<'_>> {
        self.incumbent.map(|_| self.view(self.incumbent_slot))
    }

    /// Stage successors sequentially from the front of the inactive bank in
    /// exact SQL:2016 emission order. A free tail slot holds a provisional
    /// successor until publication without disturbing already-staged lanes.
    pub(crate) fn prepare_transition(
        &mut self,
        source_index: usize,
        stage_in_next: bool,
    ) -> Result<usize> {
        self.staging_slot =
            if stage_in_next && self.next_len < self.program.capacity.live_lanes {
                self.successor_base() + self.next_len
            } else {
                self.lanes.len() - 2
            };
        let source = self.active_slot(source_index);
        let work = self.slot_copy_work(source)?;
        self.copy_slot(source, self.scratch_slot());
        Ok(work)
    }

    /// The only feasible edge owns the last reader of the active payload. The
    /// previous bank becomes an empty successor bank with this slot reserved
    /// as unpublished scratch. Rejection drops it at the row boundary. The
    /// incumbent always has its own slot, including when a predicate fails.
    pub(crate) fn take_single_active(&mut self) {
        debug_assert_eq!((self.active_len, self.next_len), (1, 0));
        self.staging_slot = self.active_slot(0);
        self.active_bank ^= 1;
        self.active_len = 0;
        debug_assert_eq!(self.staging_slot, self.successor_base());
    }

    /// Bind the sole active registers and navigation directly. An ordered
    /// sibling can reject after updating them, so it gets a private payload.
    pub(crate) fn bind_direct_payload(&mut self, speculative: bool) -> usize {
        debug_assert_eq!((self.active_len, self.next_len), (1, 0));
        let active = self.active_slot(0);
        if speculative {
            self.staging_slot = self.lanes.len() - 2;
            self.copy_payload(active, self.staging_slot);
            self.payload_copy_work()
        } else {
            self.staging_slot = active;
            0
        }
    }

    /// Every accepted prefix belongs to the same ordered path. A new winner
    /// can extend the previous winner's last run and append fresh runs. The
    /// resolved earlier runs already occupy the incumbent's slab.
    pub(crate) fn advance_direct_edge(
        &mut self,
        edge_id: usize,
        row: AbsoluteRow,
        governor: &mut crate::execution::common::work::WorkGovernor,
        is_aborted: impl FnOnce() -> bool,
    ) -> Result<()> {
        let active = self.active_slot(0);
        let edge = self.program.transitions.sealed_edge(edge_id);
        let winner = self.program.closure_accepting[edge.next_state_id.index()];
        let next_range = self.program.transitions.sealed_range(edge.next_state_id);
        // A reluctant self-acceptance outranks every remaining continuation.
        let terminal = next_range.is_empty()
            || (winner.is_some()
                && self
                    .program
                    .transitions
                    .sealed_edge(next_range.start)
                    .after_accept);
        let reserve = self.incumbent_slot;
        let copy_winner = winner.is_some() && !terminal;
        let first = if copy_winner && self.incumbent.is_some() {
            (self.lanes[reserve].history_runs as usize).saturating_sub(1)
        } else {
            0
        };
        let mut work = 1;
        if self.staging_slot != active {
            work += self.payload_copy_work();
        }
        if copy_winner {
            // The next edge extends the last run or starts exactly one new run.
            work += self.lanes[active].history_runs as usize + 1 - first
                + self.payload_copy_work();
        }
        governor.record_completed(work, is_aborted)?;
        self.advance_slot(active, edge.source_state_id, edge_id, row)?;
        if self.staging_slot != active {
            self.copy_payload(self.staging_slot, active);
        }
        if let Some(state) = winner {
            let lane = self.lanes[active];
            let receipt = self.acceptance_receipt(
                lane,
                state,
                row.checked_add(PhysicalRowCount::new(1))
                    .ok_or_else(invalid)?,
                row,
            )?;
            if terminal {
                // No successors can reuse this bank. Publication borrows the
                // elected slot until start_candidate initializes the next scan.
                debug_assert_eq!(self.next_len, 0);
                self.incumbent_slot = active;
            } else {
                let end = lane.history_runs as usize;
                let from = self.history_range(active).start;
                let to = self.history_range(reserve).start;
                self.histories
                    .copy_within(from + first..from + end, to + first);
                self.copy_payload(active, reserve);
                if let Some(carries) = &mut self.reduction_carries {
                    carries.copy_slot(active, reserve);
                }
                self.lanes[reserve] = lane;
            }
            self.incumbent = Some(receipt);
        }
        if terminal {
            self.finish_row();
        }
        Ok(())
    }

    pub(crate) fn apply_scratch_transition(
        &mut self,
        source_state_id: AutomatonStateId,
        edge_id: usize,
        row: AbsoluteRow,
    ) -> Result<()> {
        self.advance_slot(self.scratch_slot(), source_state_id, edge_id, row)
    }

    /// A proved sole continuation keeps its active payload and primary slot.
    pub(crate) fn advance_single_active(
        &mut self,
        source: AutomatonStateId,
        edge_id: usize,
        row: AbsoluteRow,
    ) -> Result<()> {
        debug_assert_eq!((self.active_len, self.next_len), (1, 0));
        self.advance_slot(self.active_slot(0), source, edge_id, row)
    }

    fn advance_slot(
        &mut self,
        slot: usize,
        source_state_id: AutomatonStateId,
        edge_id: usize,
        row: AbsoluteRow,
    ) -> Result<()> {
        row.checked_offset_from(self.candidate_start.ok_or_else(invalid)?)
            .and_then(|steps| steps.as_u64().checked_add(1))
            .ok_or_else(|| exhausted("lane history exceeds u64"))?;
        let mut lane = self.lanes[slot];
        let edge = self.program.transitions.sealed_edge(edge_id);
        if self.program.capacity.path_runs_per_lane == 0 {
            self.lanes[slot].state_id = edge.next_state_id;
            return Ok(());
        }
        let runs = lane.history_runs as usize;
        let range = self.history_range(slot);
        let cycle = self
            .program
            .cycle_position(source_state_id)
            .filter(|(id, phase)| {
                let len = self.program.cycles[*id as usize].len() as u32;
                // Compiler-owned cycles are nonempty and phase is below len.
                let next_phase = if *phase == len - 1 { 0 } else { *phase + 1 };
                self.program.cycle_position(edge.next_state_id) == Some((*id, next_phase))
            });
        let append = if let Some((cycle_id, phase)) = cycle {
            if runs != 0
                && self.histories[range.start + runs - 1].try_extend_cycle(
                    &self.program,
                    edge_id,
                    row,
                    PhysicalRowCount::new(1),
                )?
            {
                None
            } else {
                Some(LanePathRun::cycle(cycle_id, phase, row))
            }
        } else if self.program.optimistic_history {
            let step = PhysicalRowCount::new(1);
            if runs > 0
                && self.histories[range.start + runs - 1]
                    .extend_repeated_edge(edge_id, row, step)?
            {
                None
            } else {
                Some(LanePathRun::repeated_edge(edge_id, row, step))
            }
        } else {
            Some(LanePathRun::edge(edge_id, row))
        };
        if let Some(run) = append {
            if runs >= self.program.capacity.path_runs_per_lane {
                return Err(capacity_error("lane history exceeds its storage capacity"));
            }
            // Extension checks continuity within a cycle; a new run must
            // join the preceding run or begin at the candidate's origin.
            let expected = if runs == 0 {
                self.candidate_start.ok_or_else(invalid)?
            } else {
                let last = self.histories[range.start + runs - 1];
                last.first_row()
                    .checked_add(last.steps())
                    .ok_or_else(|| exhausted("lane history row exceeds u64"))?
            };
            if row != expected {
                return Err(invalid());
            }
            self.histories[range.start + runs] = run;
            lane.history_runs += 1;
        }
        lane.state_id = edge.next_state_id;
        self.lanes[slot] = lane;
        Ok(())
    }

    pub(crate) fn plan_publication(
        &self,
        action: LaneSuccessorAction,
        acceptance: Option<(AutomatonStateId, AbsoluteRow)>,
        end_row: AbsoluteRow,
    ) -> Result<LanePublication> {
        if action == LaneSuccessorAction::Append
            && self.next_len >= self.program.capacity.live_lanes
        {
            return Err(capacity_error(
                "lane successor exceeds its storage capacity",
            ));
        }
        let scratch = self.lanes[self.scratch_slot()];
        let incumbent = acceptance
            .map(|(state_id, row)| {
                self.acceptance_receipt(scratch, state_id, row, end_row)
            })
            .transpose()?;
        let successor_copy = match action {
            LaneSuccessorAction::Discard => false,
            LaneSuccessorAction::Append => {
                self.scratch_slot() != self.successor_base() + self.next_len
            }
        };
        let copies = usize::from(successor_copy) + usize::from(incumbent.is_some());
        let copy_width = self.slot_copy_work(self.scratch_slot())?;
        let work = copies
            .checked_mul(copy_width)
            .and_then(|work| work.checked_add(1))
            .ok_or_else(|| exhausted("lane publication work exceeds usize"))?;
        Ok(LanePublication {
            action,
            incumbent,
            row_complete: acceptance.is_some(),
            work,
        })
    }

    pub(crate) fn publish_scratch(&mut self, publication: LanePublication) {
        if publication.action == LaneSuccessorAction::Append {
            let destination = self.successor_slot(self.next_len);
            self.next_len += 1;
            if destination != self.scratch_slot() {
                self.copy_slot(self.scratch_slot(), destination);
            }
        }
        if let Some(incumbent) = publication.incumbent {
            self.copy_slot(self.scratch_slot(), self.incumbent_slot);
            self.incumbent = Some(incumbent);
        }
    }

    pub(crate) fn finish_row(&mut self) {
        self.active_bank ^= 1;
        self.active_len = self.next_len;
        self.next_len = 0;
    }

    fn acceptance_receipt(
        &self,
        lane: LaneState,
        state_id: AutomatonStateId,
        position: AbsoluteRow,
        end_row: AbsoluteRow,
    ) -> Result<AcceptingCandidate> {
        let match_start = self.candidate_start.ok_or_else(invalid)?;
        end_row
            .checked_offset_from(match_start)
            .ok_or_else(|| exhausted("lane path end precedes its start"))?;
        let closure = self.program.closure_accepting[lane.state_id.index()];
        if closure != Some(state_id)
            || end_row.checked_add(PhysicalRowCount::new(1)) != Some(position)
        {
            return Err(invalid());
        }
        Ok(AcceptingCandidate {
            best_match: BestMatch {
                path_end: compact_path_node(),
                state_id,
                row: position,
                match_start_row: match_start,
            },
            end_row,
        })
    }

    fn active_slot(&self, index: usize) -> usize {
        self.active_bank * self.program.capacity.live_lanes + index
    }

    fn successor_slot(&self, index: usize) -> usize {
        self.successor_base() + index
    }

    fn successor_base(&self) -> usize {
        (self.active_bank ^ 1) * self.program.capacity.live_lanes
    }

    pub(crate) fn scratch_slot(&self) -> usize {
        self.staging_slot
    }

    pub(crate) fn history_range(&self, slot: usize) -> std::ops::Range<usize> {
        let start = slot * self.program.capacity.path_runs_per_lane;
        start..start + self.program.capacity.path_runs_per_lane
    }

    fn slot_copy_work(&self, slot: usize) -> Result<usize> {
        (self.lanes[slot].history_runs as usize)
            .checked_add(self.payload_copy_work())
            .and_then(|width| width.checked_add(1))
            .ok_or_else(|| exhausted("lane slot copy work exceeds usize"))
    }

    fn history(&self, slot: usize, lane: LaneState) -> &[LanePathRun] {
        let range = self.history_range(slot);
        &self.histories[range.start..range.start + lane.history_runs as usize]
    }

    fn copy_slot(&mut self, source: usize, destination: usize) {
        let lane = self.lanes[source];
        let history = self.history_range(source);
        let runs = lane.history_runs as usize;
        self.copy_payload(source, destination);
        if let Some(carries) = &mut self.reduction_carries {
            carries.copy_slot(source, destination);
        }
        if runs != 0 {
            self.histories.copy_within(
                history.start..history.start + runs,
                self.history_range(destination).start,
            );
        }
        self.lanes[destination] = lane;
    }
}

fn symbol_edge_row(
    program: &LaneScanProgram,
    runs: &[LanePathRun],
    sym: SymbolId,
    last: bool,
) -> Result<Option<u64>> {
    for i in 0..runs.len() {
        let run = runs[if last { runs.len() - 1 - i } else { i }];
        let steps = run.steps().as_u64();
        if steps == 0 {
            continue;
        }
        for step in 0..run.edge_and_period(program, 0)?.1.min(steps) {
            let off = if last { steps - 1 - step } else { step };
            if run.edge_and_period(program, off)?.0.symbol_id == sym {
                return Ok(Some(run.first_row().as_u64() + off));
            }
        }
    }
    Ok(None)
}
