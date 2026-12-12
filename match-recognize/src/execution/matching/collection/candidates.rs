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

//! Match-aware policy for scanning and resolving a candidate over a retained input head.

use super::*;
use crate::core::SymbolId;

use crate::execution::matching::row_loop::scan::{ScanRange, ScanSource};
use crate::execution::matching::symbols::BoolColumnProvider;

use super::boundary::*;
use crate::execution::matching::row_loop::lane_scan::start_search::{
    StaticSearchStep, StaticStartSearch, graph_work_threshold,
};

pub(super) enum ScanWinner {
    Lane(AcceptingCandidate),
    Nfa(AcceptingCandidate),
}

enum Step {
    Selected(ScanWinner),
    Failed(usize),
    Stop(ComputeStep),
}

pub(super) fn checked_provider_row(
    absolute_row: usize,
    provider_origin: usize,
    context: &str,
) -> Result<usize> {
    absolute_row.checked_sub(provider_origin).ok_or_else(|| {
        DataFusionError::Internal(format!(
            "MATCH_RECOGNIZE {context} row {absolute_row} precedes provider origin {provider_origin}"
        ))
    })
}

impl<'a, 'matcher> MatchAwareCandidates<'a, 'matcher> {
    #[inline]
    pub(super) fn variant(&self) -> &Arc<ExecutablePatternVariant> {
        self.setup
            .variant
            .resolve(self.matcher.program.base_variant())
    }

    #[inline]
    pub(super) fn take_yield_if_due_hot(&mut self) -> bool {
        self.scan_ctx
            .scan_state
            .governor
            .take_yield_if_due_hot(self.yield_policy)
    }

    pub(super) fn replay_free_pruning_active(&self) -> bool {
        if !self.matcher.program.config().replay_free_pruning {
            return false;
        }
        let variant = self.variant();
        variant.automaton().min_match_rows() > 0
            && variant
                .lane_scan_program()
                .is_some_and(|program| program.exact_capacity)
    }

    fn promote_local_lane(&mut self) -> Result<()> {
        let replay_free_pruning = self.replay_free_pruning_active();
        if self.scan_ctx.promote_local_lane_continuation(
            absolute_row_from_usize(self.setup.provider_origin, "lane provider origin")?,
            absolute_row_from_usize(self.read_end_row, "lane provider end")?,
            self.matcher.program.config().max_prev_offset,
            self.setup.final_flush,
            replay_free_pruning,
        )? {
            self.metrics.replay_floor_advances.add(1);
        }
        Ok(())
    }

    fn checkpoint_live_continuation(&mut self) -> Result<()> {
        let replay_free_pruning = self.replay_free_pruning_active();
        if self.scan_ctx.checkpoint_continuation(replay_free_pruning)? {
            self.metrics.replay_floor_advances.add(1);
        }
        Ok(())
    }

    /// Terminate candidate ownership without replacing the primary error.
    fn fail_candidate_scan<T>(&mut self, primary_error: DataFusionError) -> Result<T> {
        if !self.candidate_cleanup_finalized {
            self.scan_ctx.discard_candidate_scan();
            self.candidate_cleanup_finalized = true;
        }
        // Direct suffixes may be parked between ordinary candidate transactions.
        self.scan_ctx.direct_suffix = None;
        self.scan_ctx.static_start_search = None;
        self.scan_ctx.collection.poison();
        Err(primary_error)
    }

    fn begin_candidate_transaction(&mut self) {
        self.candidate_cleanup_finalized = false;
    }

    pub(super) fn finish_candidate_and_advance(&mut self, next_row: usize) -> Result<()> {
        // Share failed starts inside the candidate window, while allowing their
        // continuations to read the Halo or anchor-trimmed tail.
        let scan_end = self
            .setup
            .provider_origin
            .saturating_add(self.scan_ctx.scan_state.current_row);
        let static_failure_handoff = matches!(
            self.skip_direct,
            SkipDirect::StaticFailure(row) if row == self.row_idx
        );
        // Seed `StaticStartSearch` from `next_row` (never a hardcoded
        // `self.row_idx + 1` that would undo a replay-floor jump), and skip
        // creating a search when the safe next-start floor already reached or
        // passed the scanned extent or a mandatory `^` ends further starts.
        if next_row < self.end_row
            && self.scan_ctx.static_start_search.is_none()
            && self.min_match_rows > 0
            && self.matcher.program.can_skip_candidate_evaluation()
            && !self
                .variant()
                .automaton()
                .has_mandatory_start_anchor_prefix()
            && let Some(program) = self.variant().lane_scan_program()
            && program.payload_symbols == 0
            && let Some(threshold) = graph_work_threshold(program)
            && (static_failure_handoff
                || (next_row < scan_end
                    && scan_end.saturating_sub(self.row_idx) >= threshold))
        {
            self.scan_ctx.static_start_search = StaticStartSearch::try_new(
                self.variant(),
                next_row,
                self.end_row,
                self.read_end_row,
                self.setup.final_flush,
                &self.scan_ctx.lane_state_memory,
            )?;
        }
        if matches!(self.skip_direct, SkipDirect::StaticFailure(_)) {
            self.skip_direct = SkipDirect::None;
        }
        self.scan_ctx.discard_candidate_scan();
        self.candidate_cleanup_finalized = true;
        self.row_idx = next_row;
        Ok(())
    }

    fn resolve_completed_candidate(&mut self) -> Result<Step> {
        let physical_input_end = self
            .scan_ctx
            .partition
            .global_row_offset
            .checked_add(self.setup.input_buffer.num_rows())
            .ok_or_else(|| {
                DataFusionError::ResourcesExhausted(
                    "MATCH_RECOGNIZE absolute input end exceeds usize".to_string(),
                )
            })?;
        let candidate_end = PhysicalEndExclusive::new(absolute_row_from_usize(
            self.end_row,
            "candidate-start range end",
        )?);
        let readable_end = PhysicalEndExclusive::new(absolute_row_from_usize(
            self.read_end_row,
            "readable input end",
        )?);
        let physical_backing_end = PhysicalEndExclusive::new(absolute_row_from_usize(
            physical_input_end,
            "physical backing end",
        )?);
        let at_physical_head_end =
            resolve_physical_head(candidate_end, readable_end, physical_backing_end)?;
        let lane = self.scan_ctx.lane_candidate_is_live();
        let incumbent = if lane {
            if self.scan_ctx.scan_state.incumbent.is_some() {
                return internal_err!(
                    "MATCH_RECOGNIZE lane continuation also retained a generic incumbent"
                );
            }
            self.scan_ctx
                .lane_scan_state()
                .ok_or_else(|| {
                    datafusion::common::internal_datafusion_err!(
                        "MATCH_RECOGNIZE live lane continuation has no lane state"
                    )
                })?
                .incumbent()
        } else {
            self.scan_ctx.scan_state.incumbent
        };
        let unmatched_retention_floor = self
            .out
            .min_unfinalized_presence_row()?
            .map(|row| absolute_row_from_usize(row, "unmatched retention floor"))
            .transpose()?;
        let boundary = resolve_boundary(
            self.setup.final_flush,
            at_physical_head_end,
            self.scan_ctx.selection_is_open(),
            incumbent.map(|candidate| candidate.end_row),
            readable_end,
            self.out.max_next_offset(),
        )?;
        validate_unmatched_retention(
            self.matcher.program.rows_per_match(),
            unmatched_retention_floor,
        )?;
        let frontiers = self.scan_ctx.scan_frontiers(self.matcher.program.config().max_prev_offset)?.ok_or_else(|| {
            datafusion::common::internal_datafusion_err!("MATCH_RECOGNIZE invalid scan boundary facts (reject.missing_frontiers)")
        })?;
        log::trace!(target: "datafusion_match_recognize::execution::matching::collection",
            event = "scan_boundary", row_idx = self.row_idx, boundary:?,
            skip:? = self.matcher.program.after_match_skip(),
            next_unread = frontiers.next_unread_abs().as_u64(),
            replay_start = frontiers.replay_start_abs().as_u64(),
            scan_min_retained = frontiers.min_retained_input_abs().as_u64(),
            output_min_unfinalized:? = unmatched_retention_floor;
            "candidate at {}: {:?}", self.row_idx, boundary);
        match boundary {
            Boundary::NeedPrecedence | Boundary::NeedNext => {
                self.scan_ctx.cursor = NextMatchCursor {
                    row_idx: self.row_idx,
                };
                Ok(Step::Stop(ComputeStep::Complete))
            }
            Boundary::NoMatch => Ok(Step::Failed(absolute_row_to_usize(
                frontiers.replay_start_abs(),
                "candidate replay start",
            )?)),
            Boundary::Commit => {
                let candidate = incumbent.expect("commit requires an incumbent");
                Ok(Step::Selected(if lane {
                    ScanWinner::Lane(candidate)
                } else {
                    self.scan_ctx.scan_state.incumbent = None;
                    ScanWinner::Nfa(candidate)
                }))
            }
        }
    }

    pub(super) fn run(mut self) -> Result<(ComputeStep, bool)> {
        let result = self.drive();
        if self.setup.variant.is_base()
            && let Some(batched) = self.batched_base_routes.as_deref_mut()
        {
            self.lane.merge_into(batched);
        } else {
            self.lane.record_routes(
                self.matcher,
                self.setup
                    .variant
                    .resolve(self.matcher.program.base_variant()),
            );
        }
        let step = result.or_else(|error| self.fail_candidate_scan(error))?;
        Ok((step, self.inline_only))
    }

    fn drive(&mut self) -> Result<ComputeStep> {
        if let Some(transaction) = self.scan_ctx.selected_output.take() {
            let cursor = self.resume_selected_output(transaction)?;
            let Some(cursor) = cursor else {
                return Ok(ComputeStep::Yield);
            };
            self.row_idx = cursor.row_idx;
            if self.stop_on_output
                && self.pending_output.len() > self.pending_output_at_start
            {
                return self.yield_progress(ComputeStep::Yield);
            }
        }
        if self.end_row.saturating_sub(self.setup.provider_origin) >= 128
            && let Some(head) = self.anchor_head
            && let Some(plan) = self.matcher.program.packed_anchors.clone()
            && !self.out.requires_partition_output_flush()
            && self.setup.variant.is_base()
        {
            self.inline_only = false;
            return self.drive_anchor_windows(&plan, head);
        }
        self.drive_window()
    }

    pub(super) fn drive_window(&mut self) -> Result<ComputeStep> {
        let variant = self.variant();
        let lane_program = variant.enabled_lane_scan_program(self.matcher);
        // DirectLinear resolves in-batch stateful matches. Lane rescans an
        // unfinished prefix once at handoff, then resumes across batches.
        // Static replay-free scans need Lane's per-row floor tracking
        // unless a bound or disjoint exit suffices.
        let supports_direct = lane_program.is_some_and(|program| {
            program.supports_direct_loop()
                && !program.requires_partition_end()
                && (self.setup.final_flush
                    || !self.replay_free_pruning_active()
                    || variant.automaton().max_match_rows().is_some()
                    || !self.matcher.program.is_purely_static_skippable()
                    || program.direct_open_head_exit_mask != 0)
        });
        self.inline_only &= !self.matcher.program.config().compact_paths_disabled
            && self.min_match_rows != 0
            && supports_direct;

        loop {
            let step = self.scan_candidate(supports_direct)?;
            match step {
                Step::Stop(output) => return Ok(output),
                Step::Selected(winner) => {
                    let Some(cursor) = self.emit_selected_output(winner)? else {
                        return Ok(ComputeStep::Yield);
                    };
                    self.row_idx = cursor.row_idx;
                }
                Step::Failed(next) => {
                    self.finish_candidate_and_advance(next)?;
                }
            }
            if self.take_yield_if_due_hot() {
                return self.yield_progress(ComputeStep::Yield);
            }
        }
    }

    fn scan_candidate(&mut self, supports_direct: bool) -> Result<Step> {
        if self.stop_on_output && self.pending_output.len() > self.pending_output_at_start
        {
            return Ok(Step::Stop(self.yield_progress(ComputeStep::Yield)?));
        }
        if let SkipDirect::StaticFailure(row) = self.skip_direct
            && row == self.row_idx
        {
            return Ok(Step::Failed(row + 1));
        }
        if let Some(mut search) = self.scan_ctx.static_start_search.take() {
            match search.advance(
                &self.setup.provider,
                self.setup.provider_origin,
                self.end_row,
                self.matcher.program.packed_lane_column.map(|column| {
                    (
                        self.setup.input_buffer,
                        self.scan_ctx.partition.global_row_offset,
                        column,
                    )
                }),
                &mut self.scan_ctx.scan_state.governor,
                self.yield_policy,
                || self.matcher.is_aborted(),
            )? {
                StaticSearchStep::Yield => {
                    self.scan_ctx.static_start_search = Some(search);
                    return Ok(Step::Stop(self.yield_progress(ComputeStep::Yield)?));
                }
                StaticSearchStep::Found(start) => self.row_idx = start.min(self.end_row),
                StaticSearchStep::Exhausted => self.row_idx = self.end_row,
            }
        }
        let in_progress = self.scan_ctx.has_live_continuation();
        if !in_progress && self.row_idx >= self.end_row {
            return Ok(Step::Stop(self.finish_window()?));
        }
        if !in_progress && supports_direct {
            match self.skip_direct {
                SkipDirect::AtRow(row) if row == self.row_idx => {
                    self.skip_direct = SkipDirect::None;
                }
                SkipDirect::Until(end) if self.row_idx < end => {}
                _ => {
                    self.skip_direct = SkipDirect::None;
                    match self.drive_direct_window()? {
                        direct::DirectStop::Window => {
                            return Ok(Step::Stop(self.finish_window()?));
                        }
                        direct::DirectStop::Yield => {
                            return Ok(Step::Stop(
                                self.yield_progress(ComputeStep::Yield)?,
                            ));
                        }
                        direct::DirectStop::Handoff => {}
                    }
                }
            }
        }
        if let SkipDirect::StaticFailure(row) = self.skip_direct
            && row == self.row_idx
        {
            return Ok(Step::Failed(row + 1));
        }
        if !in_progress {
            self.begin_candidate_transaction();
        }
        if self.matcher.is_aborted() {
            return internal_err!("MATCH_RECOGNIZE execution cancelled");
        }
        self.scan_ordered(in_progress)
    }

    pub(super) fn candidate_is_idle(&self) -> bool {
        self.scan_ctx.static_start_search.is_none()
            && !self.scan_ctx.has_live_continuation()
            && !self.scan_ctx.lane_candidate_is_live()
            && self.scan_ctx.scan_state.incumbent.is_none()
            && !self.scan_ctx.selection_is_open()
    }

    fn scan_ordered(&mut self, scan_in_progress: bool) -> Result<Step> {
        log::trace!(
            target: "datafusion_match_recognize::execution::matching::collection",
            event = "outer_loop_iteration",
            row_idx = self.row_idx,
            end_row = self.end_row,
            scan_in_progress;
            "row_idx={}, end_row={}, scan_in_progress={}",
            self.row_idx,
            self.end_row,
            scan_in_progress
        );

        if self.matcher.program.can_skip_candidate_evaluation()
            && self.variant().is_never()
        {
            self.row_idx = self.end_row;
            return Ok(Step::Stop(self.finish_window()?));
        }
        if !scan_in_progress
            && self.setup.final_flush
            && self.matcher.program.can_skip_candidate_evaluation()
        {
            let variant = self
                .setup
                .variant
                .resolve(self.matcher.program.base_variant());
            if let Some(symbols) = variant.final_symbols()
                && !crate::execution::matching::graph::end_guard::can_finish(
                    symbols,
                    &self.setup.provider,
                    self.setup.provider_origin,
                    self.read_end_row,
                    &mut |units| {
                        self.scan_ctx
                            .scan_state
                            .governor
                            .record_completed(units, || self.matcher.is_aborted())
                    },
                )?
            {
                self.row_idx = self.end_row;
                return Ok(Step::Stop(self.finish_window()?));
            }
        }
        if self.stop_if_past_start_anchor() {
            return Ok(Step::Stop(self.finish_window()?));
        }

        if self.stop_if_insufficient_remaining_rows() {
            return Ok(Step::Stop(self.finish_window()?));
        }

        // Skip rows that cannot start a match.
        if !self.scan_ctx.has_live_continuation() {
            let before = self.row_idx;
            if self.fast_forward_to_trailing_suffix()? {
                return Ok(Step::Stop(self.yield_progress(ComputeStep::Yield)?));
            }
            self.fast_forward_to_bounded_end_anchor_window();
            let should_yield = self.fast_forward_to_potential_start()?;
            if self.row_idx != before {
                log::trace!(
                    target: "datafusion_match_recognize::execution::matching::collection",
                    event = "start_row_fast_forwarded",
                    from_row = before,
                    to_row = self.row_idx;
                    "fast-forwarded from {} to {}",
                    before,
                    self.row_idx
                );
            }
            if should_yield {
                return Ok(Step::Stop(self.yield_progress(ComputeStep::Yield)?));
            }
            if self.row_idx >= self.end_row
                || (self.row_idx != before && self.stop_if_past_start_anchor())
            {
                return Ok(Step::Stop(self.finish_window()?));
            }
            if self.stop_if_insufficient_remaining_rows() {
                return Ok(Step::Stop(self.finish_window()?));
            }
        }

        if !scan_in_progress && !self.stage_ordered_unmatched_prefix()? {
            return Ok(Step::Stop(self.yield_progress(ComputeStep::Yield)?));
        }
        // Ordinary Lane and General can call out to native work. Keep
        // their eager partition checkpoint, including after a direct handoff.
        self.inline_only = false;
        if self.run_scan(scan_in_progress)? == ComputeStep::Yield {
            return Ok(Step::Stop(self.yield_progress(ComputeStep::Yield)?));
        }
        let local_lane = self.scan_ctx.lane_candidate_is_live()
            && !self.scan_ctx.has_live_continuation();
        if local_lane && !self.scan_ctx.selection_is_open() {
            let lane_state = self.scan_ctx.lane_scan_state();
            match lane_state.and_then(|state| state.incumbent()) {
                None => {
                    let min_next = self.row_idx.checked_add(1).ok_or_else(|| {
                        DataFusionError::ResourcesExhausted(
                            "MATCH_RECOGNIZE candidate start exceeds usize".into(),
                        )
                    })?;
                    let next = match lane_state.and_then(|state| state.replay_floor()) {
                        Some(floor) => {
                            let floor =
                                absolute_row_to_usize(floor, "lane replay floor")?;
                            if floor > min_next {
                                self.metrics.replay_floor_advances.add(1);
                            }
                            floor.max(min_next)
                        }
                        None => min_next,
                    };
                    return Ok(Step::Failed(next));
                }
                Some(candidate) if self.out.max_next_offset().is_zero() => {
                    return Ok(Step::Selected(ScanWinner::Lane(candidate)));
                }
                Some(_) => {}
            }
        }
        if local_lane {
            self.promote_local_lane()?;
        } else {
            self.checkpoint_live_continuation()?;
        }
        self.resolve_completed_candidate()
    }

    /// A PAST LAST ROW winner (consuming or empty) cannot cover rows before the
    /// next candidate. Publish that prefix before its winner to preserve input order.
    fn stage_ordered_unmatched_prefix(&mut self) -> Result<bool> {
        if !matches!(
            self.matcher.program.after_match_skip(),
            crate::execution::matching::ResolvedAfterMatchSkip::PastLastRow
        ) || !self.out.requires_partition_output_flush()
            || !self.out.max_next_offset().is_zero()
        {
            return Ok(true);
        }
        let global_offset = self.scan_ctx.partition.global_row_offset;
        loop {
            let governor = &mut self.scan_ctx.scan_state.governor;
            let matcher = &*self.matcher;
            let mut completed =
                |units| governor.record_completed(units, || matcher.is_aborted());
            let finished = if self.out.len() < self.out.output_batch_size() {
                self.out
                    .append_unmatched_prefix_chunk(self.row_idx, &mut completed)?
            } else {
                false
            };
            if self.out.len() >= self.out.output_batch_size() {
                if let Some(batch) = self.out.flush_collection_with_work(
                    self.setup.input_buffer,
                    global_offset,
                    self.setup.history_buffer,
                    &mut completed,
                )? {
                    self.pending_output.push_back(batch)?;
                }
                return Ok(false);
            }
            if finished {
                return Ok(true);
            }
            if self
                .scan_ctx
                .scan_state
                .governor
                .take_yield_if_due(self.yield_policy)
            {
                return Ok(false);
            }
        }
    }

    pub(super) fn finish_window(&mut self) -> Result<ComputeStep> {
        self.scan_ctx.static_start_search = None;
        if !self.candidate_is_idle() {
            return internal_err!(
                "MATCH_RECOGNIZE candidate state escaped the outer loop (reject.candidate_state_escaped_outer_loop)"
            );
        }

        self.yield_progress(ComputeStep::Complete)
    }

    pub(super) fn has_active_start(&self) -> bool {
        self.scan_ctx.has_live_continuation()
            || self.scan_ctx.scan_state.incumbent.is_some()
            || self.scan_ctx.has_active_states()
    }

    fn stop_if_past_start_anchor(&mut self) -> bool {
        if self.has_active_start()
            || !self
                .variant()
                .automaton()
                .has_mandatory_start_anchor_prefix()
            || self.row_idx <= self.scan_ctx.partition.absolute_partition_start
        {
            return false;
        }

        self.row_idx = self.end_row;
        true
    }

    fn can_seed_short_open_tail_into_lane(&self) -> bool {
        !self.setup.final_flush
            && self.replay_free_pruning_active()
            // Stateful scans cannot retire an incomplete prefix. Preserve
            // demand timing for fallible predicates until more rows arrive.
            && self.matcher.program.is_purely_static_skippable()
            && !self.matcher.program.config().replay_free_advance_disabled
            && self.row_idx < self.end_row
            && self.row_idx < self.read_end_row
            && !self.scan_ctx.partition.lane_disabled
            && self
                .variant()
                .enabled_lane_scan_program(self.matcher)
                .is_some_and(|p| !p.requires_partition_end())
    }

    fn stop_if_insufficient_remaining_rows(&mut self) -> bool {
        let min_rows = self.min_match_rows;
        if min_rows == 0 || self.read_end_row.saturating_sub(self.row_idx) >= min_rows {
            return false;
        }

        if self.has_active_start() {
            return false;
        }

        // Seed an eligible short open tail into LaneRunner so its replay floor
        // advances past the head instead of parking these rows for replay.
        if self.can_seed_short_open_tail_into_lane() {
            return false;
        }

        // An open tail may complete after more input arrives. Keep its next
        // start for replay instead of opening a scan that cannot finish yet.
        // On a closed partition, skipping short tails is safe only when candidate
        // evaluation cannot raise SQL errors or invoke volatile functions.
        if self.setup.final_flush {
            if !self.matcher.program.can_skip_candidate_evaluation() {
                return false;
            }
            self.row_idx = self.end_row;
        }
        true
    }

    fn fast_forward_to_trailing_suffix(&mut self) -> Result<bool> {
        let automaton = self.variant().automaton();
        let at_partition_start =
            self.row_idx == self.scan_ctx.partition.absolute_partition_start;
        // The suffix alphabet is proved in PhysicalInterior, which omits
        // consuming branches gated by ^ at the physical partition start.
        let start_differs_from_interior = automaton.has_anchors()
            && automaton.anchor_dispatch_closure(
                crate::nfa::AnchorEnvironment::PhysicalStart,
                automaton.nfa().start_state(),
            ) != automaton.anchor_dispatch_closure(
                crate::nfa::AnchorEnvironment::PhysicalInterior,
                automaton.nfa().start_state(),
            );
        if self.has_active_start() || !self.setup.final_flush
            || !self.matcher.program.can_skip_candidate_evaluation()
            || (at_partition_start && (!self.anchored_at_end || start_differs_from_interior))
            // A globally start-anchored root is not represented by the interior proof.
            || automaton.has_mandatory_start_anchor_prefix()
        {
            return Ok(false);
        }
        let Some(mask) = self.variant().end_anchored_alphabet_mask else {
            return Ok(false);
        };
        if let Some(start) = self.scan_ctx.suffix_start {
            self.row_idx = self.row_idx.max(start.min(self.end_row));
            return Ok(false);
        }
        let mut at = self.scan_ctx.suffix_cursor.unwrap_or(self.read_end_row);
        while at > self.row_idx {
            let mut matches = false;
            let mut units = 1;
            if let Some(column) = self.matcher.program.packed_lane_column {
                use datafusion::arrow::{array::AsArray, datatypes::UInt64Type};
                let (batch, local) = self
                    .setup
                    .input_buffer
                    .locate(at - 1 - self.scan_ctx.partition.global_row_offset);
                matches = self
                    .setup
                    .input_buffer
                    .batch(batch)
                    .column(column)
                    .as_primitive::<UInt64Type>()
                    .value(local)
                    & (mask << 1)
                    != 0;
            } else {
                let location = self
                    .setup
                    .provider
                    .locate(at - 1 - self.setup.provider_origin)
                    .ok_or_else(|| {
                        datafusion::common::internal_datafusion_err!(
                            "suffix provider omitted row"
                        )
                    })?;
                let mut remaining = mask;
                while remaining != 0 {
                    let id = SymbolId::try_new(
                        remaining.trailing_zeros() as usize + 1,
                        self.variant().automaton().num_symbols(),
                    )
                    .expect("compiled suffix symbol");
                    remaining &= remaining - 1;
                    units += 1;
                    let plan = self.variant().symbol_execution_plan();
                    if plan.eager_bitmap & (1u64 << id.index()) != 0
                        || (plan.physical_symbols().iter().any(|s| s.id == id)
                            && self.setup.provider.get_bool_with_loc(id, location))
                    {
                        matches = true;
                        break;
                    }
                }
            }
            self.scan_ctx
                .scan_state
                .governor
                .record_completed(units, || self.matcher.is_aborted())?;
            if !matches {
                break;
            }
            at -= 1;
            self.scan_ctx.suffix_cursor = Some(at);
            if self.take_yield_if_due_hot() {
                return Ok(true);
            }
        }
        self.scan_ctx.suffix_start = Some(at);
        self.scan_ctx.suffix_cursor = None;
        self.row_idx = self.row_idx.max(at.min(self.end_row));
        Ok(false)
    }

    fn fast_forward_to_bounded_end_anchor_window(&mut self) {
        if self.has_active_start()
            || !self.matcher.program.can_skip_candidate_evaluation()
            || !self.setup.final_flush
            || self.read_end_row != self.end_row
            || !self.anchored_at_end
        {
            return;
        }

        let Some(max_rows) = self.max_match_rows else {
            return;
        };

        if max_rows == 0 {
            return;
        }

        self.row_idx = self.row_idx.max(self.end_row.saturating_sub(max_rows));
    }

    pub(super) fn fast_forward_to_potential_start(&mut self) -> Result<bool> {
        let variant = self
            .setup
            .variant
            .resolve(self.matcher.program.base_variant());
        #[cfg(test)]
        if self.matcher.generic_scan_forced_by_control()
            && !self
                .matcher
                .symbol_programs()
                .iter()
                .filter_map(crate::execution::matching::ExecutableSymbolProgram::user)
                .all(|s| s.evaluator().mode() == crate::core::SymbolEvalMode::Static)
        {
            return Ok(false);
        }
        let start_plan = variant.start_symbol_plan();
        if start_plan.enabled_conditions().is_none() {
            return Ok(false);
        }
        // A mandatory start anchor gives the guard only one eligible row.
        let guard_end_row = if variant.automaton().has_mandatory_start_anchor_prefix() {
            self.end_row.min(
                self.scan_ctx
                    .partition
                    .absolute_partition_start
                    .saturating_add(1),
            )
        } else {
            self.end_row
        };

        let governor = &mut self.scan_ctx.scan_state.governor;

        while self.row_idx < guard_end_row {
            let row = checked_provider_row(
                self.row_idx,
                self.setup.provider_origin,
                "candidate start",
            )?;
            let next = self.starts.next(
                row,
                &self.setup.provider,
                start_plan,
                &mut |units| {
                    governor.record_completed(units, || self.matcher.is_aborted())
                },
            )?;
            if next == row {
                break;
            }
            let skipped = (next - row).min(guard_end_row - self.row_idx);
            // The word proves which starts fail. Publish the cursor at each
            // original safe point so a small remaining budget can suspend here.
            for _ in 0..skipped {
                governor.record_completed(1, || self.matcher.is_aborted())?;
                self.row_idx += 1;
                if self.row_idx < self.end_row
                    && governor.take_yield_if_due_hot(self.yield_policy)
                {
                    return Ok(true);
                }
            }
        }

        Ok(false)
    }

    fn run_scan(&mut self, scan_in_progress: bool) -> Result<ComputeStep> {
        let variant = self
            .setup
            .variant
            .resolve(self.matcher.program.base_variant());
        let lane_program = (!self.scan_ctx.partition.lane_disabled)
            .then(|| variant.enabled_lane_scan_program(self.matcher))
            .flatten()
            // End-anchored Lane accepts on the last physical row. An open head
            // retains General's virtual-boundary continuation instead.
            .filter(|p| !p.requires_partition_end() || self.setup.final_flush);
        let program = variant.as_ref();
        let provider_origin = self.setup.provider_origin;
        let provider_row = if scan_in_progress {
            self.scan_ctx.scan_state.current_row
        } else {
            checked_provider_row(self.row_idx, provider_origin, "candidate scan")?
        };
        let lane_in_progress = self.scan_ctx.lane_continuation_is_live();
        let session = RowLoopSession {
            program,
            source: ScanSource {
                provider: &self.setup.provider,
                input_buffer: self.setup.input_buffer,
            },
            range: ScanRange {
                row_idx: provider_row,
                candidate_end_row: self.end_row,
                read_end_row: self.read_end_row,
                global_row_offset: self.scan_ctx.partition.global_row_offset,
                absolute_partition_start: self
                    .scan_ctx
                    .partition
                    .absolute_partition_start,
                has_virtual_row: self.setup.final_flush,
            },
            ctx: self.scan_ctx,
            yield_policy: self.yield_policy,
        };
        #[cfg(test)]
        if !scan_in_progress {
            self.metrics.candidate_starts.add(1);
        }
        match (scan_in_progress, lane_program) {
            (true, Some(program)) if lane_in_progress => {
                lane_scan::resume_candidate_scan(
                    self.matcher,
                    program,
                    session,
                    &mut self.lane,
                )
            }
            (false, Some(program)) => lane_scan::start_local_candidate_scan(
                self.matcher,
                program,
                session,
                &mut self.lane,
            ),
            (true, _) => self.matcher.resume_candidate_scan(session),
            (false, None) => self.matcher.start_candidate_scan(session),
        }
    }

    pub(super) fn yield_progress(
        &mut self,
        progress: ComputeStep,
    ) -> Result<ComputeStep> {
        if self.scan_ctx.lane_candidate_is_live()
            && !self.scan_ctx.has_live_continuation()
        {
            self.promote_local_lane()?;
        } else if self.scan_ctx.has_live_continuation() {
            self.checkpoint_live_continuation()?;
        } else {
            let row = checked_provider_row(
                self.row_idx,
                self.setup.provider_origin,
                "yield checkpoint",
            )?;
            self.scan_ctx.scan_state.reset(row);
        }
        self.scan_ctx.cursor = NextMatchCursor {
            row_idx: self.row_idx,
        };
        Ok(progress)
    }
}

#[cfg(test)]
mod tests {
    use super::super::direct::regressions::{candidates, fixture};
    use super::*;
    use crate::config::YieldPolicy;
    use crate::core::{Pattern, RepetitionQuantifier, Symbol};
    use crate::execution::classification::PackedAnchors;
    use crate::execution::matching::CollectionTestDriver;
    use crate::execution::matching::program::contracts::ExecutableMatchProgramInput;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    fn ab_pattern() -> Pattern {
        Pattern::Concat(vec![
            Pattern::Repetition(
                Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
                RepetitionQuantifier::OneOrMore,
            ),
            Pattern::Symbol(Symbol::Named("B".into())),
        ])
    }

    fn ab_fixture(a: Vec<bool>, b: Vec<bool>) -> Result<CollectionTestDriver> {
        ab_pattern_fixture(a, b, ab_pattern(), |_| {})
    }

    fn ab_batch(
        a: Vec<bool>,
        b: Vec<bool>,
    ) -> Result<datafusion::arrow::record_batch::RecordBatch> {
        use datafusion::arrow::array::{
            ArrayRef, BooleanArray, UInt32Array, UInt64Array,
        };
        use datafusion::arrow::record_batch::RecordBatch;
        let rows = a.len();
        let packed = UInt64Array::from_iter_values(
            a.iter()
                .zip(&b)
                .map(|(&a, &b)| (u64::from(a) << 1) | (u64::from(b) << 2)),
        );
        Ok(RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(UInt32Array::from_iter_values(0..rows as u32)) as ArrayRef,
            ),
            ("__mr_symbol_a", Arc::new(BooleanArray::from(a)) as ArrayRef),
            ("__mr_symbol_b", Arc::new(BooleanArray::from(b)) as ArrayRef),
            ("packed", Arc::new(packed) as ArrayRef),
        ])?)
    }

    fn ab_pattern_fixture(
        a: Vec<bool>,
        b: Vec<bool>,
        pattern: Pattern,
        configure: impl FnOnce(&mut ExecutableMatchProgramInput),
    ) -> Result<CollectionTestDriver> {
        use crate::core::vm::RegisterLayout;
        use crate::core::{NormalizedPattern, RowsPerMatch};
        use crate::execution::matching::{
            test_output_program, test_symbol_programs_with_vm_for_automaton,
        };
        let rows = a.len();
        let batch = ab_batch(a, b)?;
        let pattern = NormalizedPattern::Ast(pattern);
        let compiled = Arc::new(crate::nfa::CompiledAutomaton::compile(
            &pattern,
            &["A".into(), "B".into()],
        )?);
        let programs = test_symbol_programs_with_vm_for_automaton(
            &compiled,
            &[],
            &[],
            vec![vec![], vec![]],
            RegisterLayout::empty_compact(0),
        );
        let output = test_output_program(&batch, &compiled, vec![], RowsPerMatch::OneRow);
        let mut config = crate::config::MatchRecognizeConfig::default();
        config.diagnostics.disable_pattern_optimizer = true;
        let mut driver = CollectionTestDriver::try_new(
            batch,
            pattern,
            compiled,
            &config,
            rows,
            output,
            |input| {
                input.symbols.symbol_programs = programs;
                input.set_rows_per_match(RowsPerMatch::OneRow);
                configure(input);
            },
        )?;
        driver.matcher.program.packed_lane_column = Some(3);
        let slots = driver.matcher.bound_input_slots();
        let memory = crate::execution::common::memory::new_unbounded_state_memory();
        while !driver
            .collection
            .bind_input_chunk(0, &slots, &memory, &mut |_| Ok(()))?
        {}
        Ok(driver)
    }

    fn new_search(
        scan: &MatchAwareCandidates<'_, '_>,
        start: usize,
        start_end: usize,
        end: usize,
        final_input: bool,
    ) -> Result<Option<StaticStartSearch>> {
        StaticStartSearch::try_new(
            scan.variant(),
            start,
            start_end,
            end,
            final_input,
            &scan.scan_ctx.lane_state_memory,
        )
    }

    fn advance_search(
        search: &mut StaticStartSearch,
        scan: &mut MatchAwareCandidates<'_, '_>,
        start_end: usize,
        packed_col: Option<usize>,
        budget: Option<usize>,
        aborted: bool,
    ) -> Result<StaticSearchStep> {
        let policy = budget.map_or(YieldPolicy::Disabled, YieldPolicy::from_test_budget);
        search.advance(
            &scan.setup.provider,
            0,
            start_end,
            packed_col.map(|col| (scan.setup.input_buffer, 0, col)),
            &mut scan.scan_ctx.scan_state.governor,
            policy,
            || aborted,
        )
    }

    fn scan_work(ctx: &ScanContext) -> u64 {
        ctx.scan_state.governor.progress_epoch_for_observation()
    }

    #[test]
    fn trailing_suffix_preserves_start_only_branches() -> Result<()> {
        let a = Pattern::Symbol(Symbol::Named("A".into()));
        let b = Pattern::Symbol(Symbol::Named("B".into()));
        let start = Pattern::Symbol(Symbol::Start);
        let end = Pattern::Symbol(Symbol::End);
        let plus = |p| Pattern::Repetition(Box::new(p), RepetitionQuantifier::OneOrMore);
        let patterns = [
            Pattern::Alternation(vec![
                Pattern::Concat(vec![start.clone(), a.clone(), end.clone()]),
                Pattern::Concat(vec![start.clone(), b.clone(), end.clone()]),
            ]),
            Pattern::Concat(vec![
                Pattern::Repetition(
                    Box::new(Pattern::Concat(vec![start.clone(), a.clone()])),
                    RepetitionQuantifier::AtMostOne,
                ),
                plus(b.clone()),
                end.clone(),
            ]),
            Pattern::Alternation(vec![
                Pattern::Concat(vec![start, plus(a), end.clone()]),
                Pattern::Concat(vec![plus(b.clone()), end.clone()]),
            ]),
            Pattern::Concat(vec![plus(b), end]),
        ];
        for (index, pattern) in patterns.into_iter().enumerate() {
            for packed in [false, true] {
                for (a, b) in [
                    (vec![true], vec![false]),
                    (vec![false], vec![true]),
                    (vec![true, true], vec![false, false]),
                    (vec![true, false], vec![false, true]),
                    (vec![true, true], vec![true, false]),
                    (vec![false; 4], vec![false, false, true, true]),
                    (
                        vec![true, true, false, false],
                        vec![false, false, true, true],
                    ),
                ] {
                    let rows = a.len();
                    // Exercise B-only fast-forward on both C, C, B, B and A, A, B, B.
                    if index == 3 && rows != 4 {
                        continue;
                    }
                    let mut driver = ab_pattern_fixture(a, b, pattern.clone(), |_| {})?;
                    if !packed {
                        driver.matcher.program.packed_lane_column = None;
                    }
                    let mut scan = candidates(&mut driver);
                    scan.anchored_at_end = scan.variant().automaton().anchored_at_end();
                    assert!(scan.anchored_at_end);
                    assert!(
                        !scan
                            .variant()
                            .automaton()
                            .has_mandatory_start_anchor_prefix()
                    );
                    // A is reachable only through ^, so interior starts can
                    // consume only B (including in ^ A+ $ | B+ $).
                    assert_eq!(
                        scan.variant().end_anchored_alphabet_mask,
                        Some(if index == 0 { 0 } else { 1 << 1 }),
                        "{pattern}, packed={packed}"
                    );
                    assert!(!scan.fast_forward_to_trailing_suffix()?);
                    if index < 3 {
                        assert_eq!(scan.row_idx, 0, "{pattern}, packed={packed}");
                        assert_eq!(scan.scan_ctx.suffix_start, None);
                        assert_eq!(scan.scan_ctx.suffix_cursor, None);
                        // After the physical start has failed, the interior proof
                        // can still skip C, C or A, A despite A being true.
                        if rows == 4 {
                            scan.row_idx = 1;
                            assert!(!scan.fast_forward_to_trailing_suffix()?);
                            let expected = if index == 0 { rows } else { 2 };
                            assert_eq!(scan.row_idx, expected);
                            assert_eq!(scan.scan_ctx.suffix_start, Some(expected));
                        }
                    } else {
                        assert_eq!(scan.row_idx, 2);
                        assert_eq!(scan.scan_ctx.suffix_start, Some(2));
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "sql")]
    #[tokio::test]
    async fn trailing_suffix_start_branches_sql_results() -> Result<()> {
        use datafusion::arrow::array::AsArray;
        use datafusion::arrow::datatypes::Int64Type;
        use datafusion::execution::SessionStateBuilder;
        use datafusion::prelude::SessionConfig;

        for disable_optimizer in [false, true] {
            let mut matching = crate::config::MatchRecognizeConfig::default();
            matching.diagnostics.disable_pattern_optimizer = disable_optimizer;
            let mut config = SessionConfig::new().with_target_partitions(1);
            config.options_mut().extensions.insert(matching);
            let ctx = crate::new_match_recognize_context(
                SessionStateBuilder::new()
                    .with_default_features()
                    .with_config(config),
            )?;
            for (pattern, values, expected) in [
                ("(^ A $) | (^ B $)", "(0, true, false)", vec![0]),
                ("(^ A $) | (^ B $)", "(0, false, true)", vec![0]),
                (
                    "(^ A $) | (^ B $)",
                    "(0, true, false), (1, false, true)",
                    vec![],
                ),
                (
                    "(^ A)? B+ $",
                    "(0, true, false), (1, false, true)",
                    vec![0, 1],
                ),
                (
                    "(^ A)? B+ $",
                    "(0, false, false), (1, false, false), (2, false, true), (3, false, true)",
                    vec![2, 3],
                ),
                (
                    "(^ A+ $) | (B+ $)",
                    "(0, true, true), (1, true, false)",
                    vec![0, 1],
                ),
                (
                    "(^ A+ $) | (B+ $)",
                    "(0, false, false), (1, false, false), (2, false, true), (3, false, true)",
                    vec![2, 3],
                ),
                (
                    "B+ $",
                    "(0, false, false), (1, false, false), (2, false, true), (3, false, true)",
                    vec![2, 3],
                ),
            ] {
                let definitions = if pattern == "B+ $" {
                    "B AS is_b"
                } else {
                    "A AS is_a, B AS is_b"
                };
                let sql = format!(
                    "WITH input(id, is_a, is_b) AS (VALUES {values})
                     SELECT id FROM input MATCH_RECOGNIZE (
                         ORDER BY id ALL ROWS PER MATCH
                         PATTERN ({pattern}) DEFINE {definitions}
                     ) ORDER BY id"
                );
                let batches = ctx.sql(&sql).await?.collect().await?;
                let actual = batches
                    .iter()
                    .flat_map(|batch| {
                        batch
                            .column(0)
                            .as_primitive::<Int64Type>()
                            .values()
                            .iter()
                            .copied()
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    actual, expected,
                    "optimizer disabled={disable_optimizer}: {sql}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn static_search_bounds_starts_but_reads_continuations_in_closed_and_open_windows()
    -> Result<()> {
        const START_END: usize = 128;
        const END: usize = 4096;
        // Long equal words establish a packed fixed frontier on both sides of
        // the injection boundary. A hole kills every core start in the last case.
        for packed in [false, true] {
            for final_input in [false, true] {
                for (accepts, dies) in [(true, false), (false, false), (true, true)] {
                    let mut a = vec![true; END];
                    if dies {
                        a[START_END - 1] = false;
                    }
                    let mut b = vec![false; END];
                    b[END - 1] = accepts;
                    let mut driver = ab_fixture(a, b)?;
                    let mut scan = candidates(&mut driver);
                    let mut search =
                        new_search(&scan, 0, START_END, END, final_input)?.unwrap();
                    let before = scan_work(scan.scan_ctx);
                    let mut yields = 0;
                    let result = loop {
                        let col = packed.then_some(3);
                        match advance_search(
                            &mut search,
                            &mut scan,
                            START_END,
                            col,
                            Some(7),
                            false,
                        )? {
                            StaticSearchStep::Yield => yields += 1,
                            done => break done,
                        }
                        assert!(yields < END * 32, "search must make progress");
                    };
                    let expected = if dies || (final_input && !accepts) {
                        StaticSearchStep::Exhausted
                    } else {
                        StaticSearchStep::Found(0)
                    };
                    assert_eq!(
                        result, expected,
                        "packed={packed}, closed={final_input}, accepts={accepts}, dies={dies}"
                    );
                    assert!(yields > 0);
                    if dies {
                        assert!(
                            scan_work(scan.scan_ctx) - before < (START_END * 32) as u64,
                            "dead core starts must exhaust before reading the matching tail"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn static_search_checks_bounds_and_suspended_start_window() -> Result<()> {
        let mut driver = ab_fixture(vec![true; 256], vec![false; 256])?;
        let mut scan = candidates(&mut driver);
        for (start, start_end, end) in [(2, 1, 256), (0, 257, 256)] {
            assert!(new_search(&scan, start, start_end, end, true).is_err());
        }
        let mut search = new_search(&scan, 64, 64, 256, false)?.unwrap();
        assert_eq!(
            advance_search(&mut search, &mut scan, 64, None, None, false)?,
            StaticSearchStep::Exhausted
        );
        let mut search = new_search(&scan, 0, 64, 256, false)?.unwrap();
        assert_eq!(
            advance_search(&mut search, &mut scan, 64, None, Some(1), false)?,
            StaticSearchStep::Yield
        );
        let err =
            advance_search(&mut search, &mut scan, 65, None, None, false).unwrap_err();
        assert!(
            err.to_string()
                .contains("input window changed across suspension")
        );
        Ok(())
    }

    #[test]
    fn anchor_trimmed_failed_run_shares_starts_with_linear_work() -> Result<()> {
        // B occurs after a hole, so the long A+ prefix cannot reach it. A later
        // short A B is the only match. The last B trims eligible starts.
        // With replay-free advance disabled, StaticStartSearch binds to the
        // cutoff's smaller start window; with it enabled, GreedyPrefix jumps
        // past the failed A+ run without allocating StaticStartSearch.
        for disable_replay_free in [true, false] {
            for rows in [2048, 8192] {
                let mut a = vec![true; rows];
                a[rows - 4] = false;
                a[rows - 2..].fill(false);
                let mut b = vec![false; rows];
                b[rows - 2] = true;
                let mut driver = ab_fixture(a, b)?;
                driver.matcher.program.config.replay_free_advance_disabled =
                    disable_replay_free;
                let plan = PackedAnchors {
                    column: 3,
                    clauses: driver
                        .matcher
                        .program
                        .base_variant()
                        .automaton()
                        .required_anchors()
                        .iter()
                        .map(|c| crate::nfa::RequiredAnchor {
                            mask: c.mask << 1,
                            ..*c
                        })
                        .collect(),
                    start_mask: 2,
                    bounded_jump: false,
                };
                driver.matcher.program.packed_anchors = Some(Arc::new(plan));
                let mut searched = false;
                let mut completed = false;
                for _ in 0..rows * 32 {
                    let step = driver.step(YieldPolicy::from_test_budget(7), None)?;
                    let mut scan = candidates(&mut driver);
                    if let Some(mut search) = scan.scan_ctx.static_start_search.take() {
                        // The search must be bound to the cutoff's smaller start
                        // window, not the restored outer end_row.
                        let err = advance_search(
                            &mut search,
                            &mut scan,
                            rows,
                            None,
                            None,
                            false,
                        )
                        .unwrap_err();
                        assert!(
                            err.to_string()
                                .contains("input window changed across suspension")
                        );
                        scan.scan_ctx.static_start_search = Some(search);
                        searched = true;
                    }
                    if step == ComputeStep::Complete {
                        completed = true;
                        break;
                    }
                }
                assert!(completed);
                assert_eq!(searched, disable_replay_free);
                if !disable_replay_free {
                    assert!(driver.metrics.replay_floor_advances.value() > 0);
                }
                let scan = driver.scratch.as_ref().unwrap();
                assert_eq!(scan.partition.next_match_number, 2);
                assert!(
                    scan_work(scan) < (rows * 128) as u64,
                    "failed starts must share the long prefix"
                );
                driver.flush_output(rows, true, None)?;
                let output = driver.concat_output();
                use datafusion::arrow::array::AsArray;
                use datafusion::arrow::datatypes::UInt32Type;
                assert_eq!(
                    output
                        .column(0)
                        .as_primitive::<UInt32Type>()
                        .values()
                        .as_ref(),
                    &[rows as u32 - 3, rows as u32 - 2]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn static_search_propagates_abort_with_and_without_packed_input() -> Result<()> {
        use crate::config::CancellationPolicy;
        for packed in [false, true] {
            let mut driver = fixture(256, 1024)?;
            let mut scan = candidates(&mut driver);
            let mut search =
                new_search(&scan, 0, 256, 256, true)?.expect("static search admitted");
            scan.scan_ctx.scan_state.governor.bind_cancellation_policy(
                CancellationPolicy::try_from_configured(1, 0)?,
            )?;
            let err = advance_search(
                &mut search,
                &mut scan,
                256,
                packed.then_some(2),
                None,
                true,
            )
            .unwrap_err();
            assert!(err.to_string().contains("cancelled"), "{err}");
        }
        Ok(())
    }

    #[test]
    fn static_search_stays_inside_candidate_window_and_retires_at_end() -> Result<()> {
        // A Halo core and an anchor sub-window both have fewer eligible starts
        // than readable rows. Every window may install the bounded shared search.
        for end in [64, 128, 256] {
            let mut driver = fixture(256, 1024)?;
            let mut scan = candidates(&mut driver);
            scan.end_row = end;
            scan.skip_direct = SkipDirect::StaticFailure(0);
            scan.finish_candidate_and_advance(1)?;
            assert!(scan.scan_ctx.static_start_search.is_some());
            assert!(!scan.candidate_is_idle());
            scan.row_idx = end;
            assert_eq!(scan.finish_window()?, ComputeStep::Complete);
            assert!(scan.candidate_is_idle());
            scan.row_idx = end - 1;
            scan.skip_direct = SkipDirect::StaticFailure(end - 1);
            scan.finish_candidate_and_advance(end)?;
            assert!(scan.scan_ctx.static_start_search.is_none());
        }
        Ok(())
    }

    #[test]
    fn stale_static_failure_does_not_skip_a_later_candidate() -> Result<()> {
        for direct in [false, true] {
            let mut driver = fixture(256, 1024)?;
            let mut scan = candidates(&mut driver);
            scan.row_idx = 1;
            scan.skip_direct = SkipDirect::StaticFailure(0);
            assert!(!matches!(scan.scan_candidate(direct)?, Step::Failed(_)));
            assert!(scan.row_idx >= 1);
        }
        Ok(())
    }

    #[test]
    fn static_search_memory_retires_on_terminal_error_and_window_completion() -> Result<()>
    {
        for terminal_error in [false, true] {
            let mut driver = fixture(256, 1024)?;
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
            let mut scan = candidates(&mut driver);
            scan.scan_ctx.lane_state_memory =
                Arc::new(MemoryConsumer::new("static search").register(&pool));
            scan.skip_direct = SkipDirect::StaticFailure(0);
            scan.finish_candidate_and_advance(1)?;
            assert!(scan.scan_ctx.static_start_search.is_some());
            assert!(pool.reserved() > 0);
            if terminal_error {
                let error = scan
                    .fail_candidate_scan::<()>(DataFusionError::Execution(
                        "primary failure".into(),
                    ))
                    .unwrap_err();
                assert!(error.to_string().contains("primary failure"));
            } else {
                scan.row_idx = scan.end_row;
                scan.finish_window()?;
            }
            assert!(scan.candidate_is_idle());
            assert_eq!(pool.reserved(), 0, "release before ScanContext drop");
        }
        Ok(())
    }

    #[test]
    fn resumed_output_stops_before_entering_anchor_windows() -> Result<()> {
        let mut resume_work = None;
        for anchored in [false, true] {
            let mut driver = fixture(256, 1)?;
            driver.matcher.program.packed_anchors = Some(Arc::new(PackedAnchors {
                column: 2,
                clauses: Default::default(),
                start_mask: 2,
                bounded_jump: true,
            }));
            let mut scan = candidates(&mut driver);
            let Step::Selected(winner) = scan.scan_candidate(false)? else {
                panic!("expected selected A+ winner");
            };
            scan.yield_policy = YieldPolicy::from_test_budget(1);
            assert!(scan.emit_selected_output(winner)?.is_none());
            assert!(scan.scan_ctx.selected_output.is_some());
            scan.yield_policy = YieldPolicy::Disabled;
            scan.stop_on_output = true;
            scan.anchor_head = anchored
                .then_some((MatchPartitionId::new(0), CollectionHeadGeneration::new(0)));
            let before = scan_work(scan.scan_ctx);
            assert_eq!(scan.drive()?, ComputeStep::Yield);
            assert!(scan.scan_ctx.selected_output.is_none());
            assert_eq!(scan.pending_output.len(), 1);
            assert_eq!(scan.row_idx, 1);
            assert_eq!(scan.scan_ctx.partition.next_match_number, 2);
            let work = scan_work(scan.scan_ctx) - before;
            if let Some(expected) = resume_work {
                assert_eq!(work, expected, "no anchor probes after output resumes");
            }
            resume_work = Some(work);
        }
        Ok(())
    }

    #[test]
    fn replay_free_open_head_keeps_disjoint_in_batch_matches_on_direct_linear()
    -> Result<()> {
        use crate::core::{MatchRecognizeOutputSpec, MatchSummaryField};
        use crate::execution::matching::{
            ExecutableDirectCountSummary, ExecutableOutputPlan,
        };
        use crate::planning::SymbolRelationships;
        use datafusion::arrow::datatypes::{DataType, Field};

        let mask = |n, f: fn(usize) -> bool| (0..n).map(f).collect::<Vec<_>>();
        let rep_a = mask(510, |i| i % 3 != 2);
        let mut tail_a = vec![true, true, true, false];
        tail_a.extend_from_slice(&rep_a);
        let mut tail_b = vec![false, false, false, true];
        tail_b.resize(tail_a.len(), false);

        // 1. B8-shape: disjoint matches ending at batch boundary stay on DirectLinear.
        // 2. B7a-shape: disjoint matches + trailing A+ hand off once with advanced floor.
        // 3. B1a-shape: all-A open head hands off immediately with zero replay.
        // 4. Ambiguous A+ B skips DirectLinear on open heads.
        // 5. Short 1-row A tail (< min_match_rows = 2) advances retention past batch end.
        // 6. Exit-free head/tail with repeated [A, A, neither] runs keep linear work.
        let cases = [
            (
                "b8",
                mask(64, |i| i % 4 != 3),
                mask(64, |i| i % 4 == 3),
                true,
            ),
            (
                "b7a",
                mask(80, |i| i >= 64 || i % 8 != 7),
                mask(80, |i| i < 64 && i % 8 == 7),
                true,
            ),
            ("b1a", vec![true; 64], vec![false; 64], true),
            ("ambiguous", vec![true; 64], mask(64, |i| i % 4 == 3), false),
            (
                "short_tail",
                mask(65, |i| i % 4 != 3),
                mask(65, |i| i % 4 == 3),
                true,
            ),
            ("exit_free_head", rep_a, vec![false; 510], true),
            ("exit_free_tail", tail_a, tail_b, true),
        ];
        let mut transcript = Vec::new();
        let run_case = |name: &str,
                        a: Vec<bool>,
                        b: Vec<bool>,
                        pattern: Pattern,
                        disjoint: bool,
                        min_rows: usize|
         -> Result<String> {
            let len = a.len();
            let mut driver = ab_pattern_fixture(a, b, pattern, |input| {
                if disjoint {
                    input.symbols.relationships = SymbolRelationships {
                        disjoint: vec![("A".into(), "B".into())],
                        implies: vec![],
                    };
                }
                input.output = ExecutableOutputPlan::try_direct_counts(
                    input.input_schema.as_ref(),
                    MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
                    Arc::from([]),
                    vec![ExecutableDirectCountSummary::new(
                        MatchSummaryField::new(
                            0,
                            Arc::new(Field::new("cnt", DataType::Int64, false)),
                        ),
                        None,
                    )],
                    input.symbols.automaton.as_ref(),
                )
                .unwrap();
            })?;
            driver.accumulator = MatchAccumulator::try_new_unbounded(
                driver.matcher.automaton_arc(),
                1024,
                Arc::clone(driver.matcher.program.prepared.output_plan()),
            )?;
            driver.matcher.program.config.replay_free_pruning = true;
            driver.enable_matcher_metrics();
            let base = driver.matcher.program.base_variant();
            assert_eq!(
                base.lane_scan_program().unwrap().direct_open_head_exit_mask != 0,
                disjoint,
                "{name}"
            );
            driver
                .scratch
                .as_mut()
                .unwrap()
                .install_active_variant(ActiveVariant::base(base));
            let mut scan = candidates(&mut driver);
            scan.setup.final_flush = false;
            scan.min_match_rows = min_rows;
            assert_eq!(scan.run()?.0, ComputeStep::Complete, "{name}");

            let scratch = driver.scratch.as_ref().unwrap();
            let direct = driver.metrics.route_scan_continuous.value();
            let starts = driver.metrics.candidate_starts.value();
            Ok(if disjoint || name == "bounded_ab2" {
                let work = scan_work(scratch);
                assert!(work <= (len as u64) * 32, "{name}: quadratic work {work}");
                let extra = match name {
                    "b8" => format!(" cursor={}", scratch.cursor.row_idx),
                    "b7a" | "short_tail" => {
                        format!(" retained={}", scratch.min_retained_input_row(0)?)
                    }
                    "b1a" => format!(
                        " floor_adv={}",
                        driver.metrics.replay_floor_advances.value() > 0
                    ),
                    "bounded_ab2" => format!(" matches={}", driver.accumulator.len()),
                    _ => String::new(),
                };
                let live = scratch.has_live_continuation();
                format!("{name}: direct={direct} starts={starts} live={live}{extra}")
            } else {
                format!("{name}: direct={direct} starts_gt_0={}", starts > 0)
            })
        };
        for (name, a, b, disjoint) in cases {
            transcript.push(run_case(name, a, b, ab_pattern(), disjoint, 2)?);
        }
        // Non-disjoint bounded `A B{2}` (`max_match_rows = 3`) has no exit mask,
        // yet resolves all in-batch starts up to `batch_end - 2` directly.
        let bounded = Pattern::Concat(vec![
            Pattern::Symbol(Symbol::Named("A".into())),
            Pattern::Repetition(
                Box::new(Pattern::Symbol(Symbol::Named("B".into()))),
                RepetitionQuantifier::Exactly(2),
            ),
        ]);
        transcript.push(run_case(
            "bounded_ab2",
            (0..32).map(|i| i % 3 == 0).collect(),
            vec![true; 32],
            bounded,
            false,
            3,
        )?);
        assert_eq!(
            transcript.join("\n"),
            "\
b8: direct=16 starts=0 live=false cursor=64
b7a: direct=8 starts=1 live=true retained=80
b1a: direct=0 starts=1 live=true floor_adv=true
ambiguous: direct=0 starts_gt_0=true
short_tail: direct=16 starts=1 live=true retained=65
exit_free_head: direct=0 starts=170 live=false
exit_free_tail: direct=1 starts=170 live=false
bounded_ab2: direct=10 starts=1 live=true matches=10"
        );
        Ok(())
    }
}
