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

//! Mutable state required to pause and resume one partition scan.

use super::*;
use crate::config::YieldPolicy;
use crate::core::PhysicalEndExclusive;
use crate::core::PhysicalExtent;
use crate::core::PhysicalRowCount;
use crate::execution::common::coordinates::absolute_row_from_usize;
use crate::execution::common::coordinates::absolute_row_to_usize;
#[cfg(test)]
use crate::execution::matching::PartitionKey;
use crate::execution::matching::PatternMatcher;
use crate::execution::matching::pattern_optimization::PrunedPatternPreparation;
use crate::execution::matching::row_loop::compiled_program::ExecutablePatternVariant;
use crate::execution::matching::row_loop::continuation::ScanContinuation;
use crate::execution::matching::row_loop::continuation::ScanFrontiers;
use crate::execution::matching::row_loop::continuation::ScanResources;
use crate::execution::matching::row_loop::continuation::absolute_provider_row;
use crate::execution::matching::row_loop::continuation::lookbehind_floor;
use crate::execution::matching::row_loop::lane_scan::LaneScanState;
use crate::execution::matching::symbol_columns::MultiBatchBoolColumns;
use crate::execution::matching::symbol_columns::MultiBatchBoolColumnsBacking;
use datafusion::common::DataFusionError;
use datafusion::common::Result;
use datafusion::execution::memory_pool::MemoryReservation;
use std::ops::Deref;
use std::ops::DerefMut;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CollectionIdentity {
    execution_partition_id: ExecutionPartitionId,
    match_partition_id: MatchPartitionId,
    program_id: MatchProgramId,
}

/// Which fixed-capacity active-state layout this scan uses.
///
/// An enum ensures that exactly one layout is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActiveTier {
    Compact,
    Standard,
    Accumulator,
}

pub(crate) struct ScanContext {
    pub(crate) partition: PartitionContext,
    /// Progress across candidate start rows in `process_rows_collection`.
    pub(crate) cursor:
        crate::execution::matching::row_loop::continuation::NextMatchCursor,
    pub(crate) suffix_cursor: Option<usize>,
    pub(crate) suffix_start: Option<usize>,
    pub(crate) static_start_search:
        Option<super::super::lane_scan::start_search::StaticStartSearch>,
    // The scan owns one stable resource set across candidate starts and yields.
    resources: ScanResources,
    continuation: Option<ScanContinuation>,
    _stable_resource_memory: MemoryReservation,
    next_active_program_generation: ActiveProgramGeneration,
    active_program_generation: Option<ActiveProgramGeneration>,
    pub(crate) collection: CollectionLifecycle,
    #[cfg(test)]
    pub(crate) candidate_discard_count: usize,
}

impl Deref for ScanContext {
    type Target = ScanResources;

    fn deref(&self) -> &Self::Target {
        &self.resources
    }
}

impl DerefMut for ScanContext {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.resources
    }
}

impl ScanContext {
    #[cfg(test)]
    pub(crate) fn new(
        n_states: usize,
        n_symbols: usize,
        initial_match_number: u64,
    ) -> Self {
        Self::try_new(n_states, n_symbols, initial_match_number)
            .expect("test scan context should allocate")
    }

    #[cfg(test)]
    pub(crate) fn new_with_state_memory(
        n_states: usize,
        n_symbols: usize,
        initial_match_number: u64,
        state_memory: Arc<MemoryReservation>,
    ) -> Self {
        Self::try_new_with_state_memory(
            n_states,
            n_symbols,
            initial_match_number,
            state_memory,
        )
        .expect("test scan context should allocate")
    }

    pub(crate) fn required_partition_identity(
        &self,
        identity_owner: &'static str,
    ) -> Result<CollectionIdentity> {
        let execution = self.partition.execution.ok_or_else(|| {
            DataFusionError::Internal(format!(
                "{identity_owner} has no execution partition identity"
            ))
        })?;
        let logical = self.partition.logical()?;
        Ok(CollectionIdentity {
            execution_partition_id: execution.execution_partition_id,
            match_partition_id: logical.partition_id,
            program_id: execution.program_id,
        })
    }

    pub(crate) fn validate_logical_partition(
        &self,
        supplied: MatchPartitionId,
    ) -> Result<()> {
        let expected = self.partition.logical()?.partition_id;
        if expected != supplied {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE collection partition mismatch: expected {expected}, supplied {supplied}"
            );
        }
        Ok(())
    }

    pub(crate) fn validate_collection_start(
        &self,
        supplied_id: MatchPartitionId,
    ) -> Result<()> {
        self.collection.validate_start(self, supplied_id)
    }

    pub(crate) fn validate_collection_resume(
        &self,
        supplied_id: MatchPartitionId,
        window: CollectionWindow,
    ) -> Result<Option<Arc<MultiBatchBoolColumnsBacking>>> {
        self.collection.validate_resume(self, supplied_id, window)
    }

    #[cfg(test)]
    pub(crate) fn publish_collection_binding(
        &mut self,
        head_generation: CollectionHeadGeneration,
        provider_origin: usize,
        provider_end: usize,
        has_virtual_end: bool,
    ) -> Result<()> {
        let total_rows = provider_end.checked_sub(provider_origin).ok_or_else(|| {
            DataFusionError::Internal(format!(
                "MATCH_RECOGNIZE provider end {provider_end} precedes origin {provider_origin}"
            ))
        })?;
        let binding = self.prepare_collection_binding(
            CollectionWindow {
                head_generation,
                provider_origin,
                provider_end,
                has_virtual_end,
                backing_start: 0,
                candidate_end_row: total_rows,
            },
            Arc::new(MultiBatchBoolColumnsBacking::empty_for_test(total_rows)),
        )?;
        self.collection.commit_binding(binding);
        Ok(())
    }

    pub(crate) fn install_active_variant(
        &mut self,
        variant: super::super::continuation::ActiveVariant,
    ) -> Result<ActiveProgramGeneration> {
        let generation = self.next_active_program_generation;
        self.next_active_program_generation = ActiveProgramGeneration::new(
            generation.get().checked_add(1).ok_or_else(|| {
                DataFusionError::ResourcesExhausted(format!(
                    "MATCH_RECOGNIZE active variant generation space exhausted at generation {generation}"
                ))
            })?,
        );
        self.retain_lane_variant_memory();
        self.active_variant = Some(variant);
        self.active_program_generation = Some(generation);
        Ok(generation)
    }

    pub(crate) fn resources_mut(&mut self) -> &mut ScanResources {
        &mut self.resources
    }

    fn provider_extent(origin: AbsoluteRow, end: AbsoluteRow) -> Result<PhysicalExtent> {
        PhysicalExtent::try_new(origin, PhysicalEndExclusive::new(end)).ok_or_else(|| {
            DataFusionError::Internal(format!(
                "MATCH_RECOGNIZE provider end {end} precedes origin {origin}"
            ))
        })
    }

    fn lookbehind_count(max_prev_offset: usize) -> Result<PhysicalRowCount> {
        u64::try_from(max_prev_offset)
            .map(PhysicalRowCount::new)
            .map_err(|_| {
                DataFusionError::ResourcesExhausted(
                    "MATCH_RECOGNIZE PREV offset is too large to represent as a physical row count"
                        .to_string(),
                )
            })
    }

    /// Derive the independent absolute boundaries for the current live scan.
    /// An outer next-start cursor by itself is deliberately not a continuation.
    pub(crate) fn scan_frontiers(
        &self,
        max_prev_offset: usize,
    ) -> Result<Option<ScanFrontiers>> {
        let Some(continuation) = self.continuation.as_ref() else {
            return Ok(None);
        };
        let requested = Self::lookbehind_count(max_prev_offset)?;
        if continuation.required_lookbehind() != requested {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE continuation PREV requirement changed from {} to {}",
                continuation.required_lookbehind(),
                requested
            );
        }
        Ok(Some(continuation.frontiers()))
    }

    pub(crate) fn has_live_continuation(&self) -> bool {
        self.continuation.is_some()
    }

    #[cfg(test)]
    pub(crate) fn continuation_provider(&self) -> Option<PhysicalExtent> {
        self.continuation
            .as_ref()
            .map(ScanContinuation::bound_provider)
    }

    pub(crate) fn bind_continuation_head(
        &mut self,
        provider_origin: usize,
        provider_end: usize,
        has_virtual_end: bool,
    ) -> Result<usize> {
        let expected_owner = self.required_partition_identity("resumed continuation")?;
        let partition_start = absolute_row_from_usize(
            self.partition.absolute_partition_start,
            "partition start",
        )?;
        let provider_origin =
            absolute_row_from_usize(provider_origin, "provider origin")?;
        let provider_end = absolute_row_from_usize(provider_end, "provider end")?;
        let provider = Self::provider_extent(provider_origin, provider_end)?;
        let partition_key = &self.partition.logical()?.key;
        self.continuation
            .as_mut()
            .ok_or_else(|| {
                DataFusionError::Internal(
                    "MATCH_RECOGNIZE cannot bind a head to an idle scan".into(),
                )
            })?
            .bind_head(
                &mut self.resources,
                expected_owner,
                partition_key,
                partition_start,
                provider,
                has_virtual_end,
            )
    }

    fn build_frontiers(
        &self,
        partition_start: AbsoluteRow,
        candidate_start: AbsoluteRow,
        next_unread: AbsoluteRow,
        required_lookbehind: PhysicalRowCount,
        replay_free_pruning: bool,
    ) -> Result<ScanFrontiers> {
        let lane = self.lane_scan.as_ref().filter(|l| l.candidate_is_live());
        let replay_floor = lane.and_then(LaneScanState::replay_floor);
        let retention_floor_abs = match (lane, replay_floor) {
            (Some(lane), Some(floor))
                if replay_free_pruning && lane.program.exact_capacity =>
            {
                Some(lane.incumbent().map_or(floor, |inc| {
                    floor.max(
                        inc.end_row
                            .checked_add(PhysicalRowCount::new(1))
                            .unwrap_or(floor),
                    )
                }))
            }
            _ => None,
        };
        ScanFrontiers::try_new_with_replay_floor(
            partition_start,
            candidate_start,
            next_unread,
            replay_floor.unwrap_or(candidate_start),
            retention_floor_abs,
            required_lookbehind,
        )
    }

    /// Refresh stored boundaries and return whether either the replay start or
    /// physical retention floor advanced past its previous checkpoint.
    pub(crate) fn checkpoint_continuation(
        &mut self,
        replay_free_pruning: bool,
    ) -> Result<bool> {
        let Some(continuation) = self.continuation.as_ref() else {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE cannot checkpoint an idle candidate"
            );
        };
        let partition_start = absolute_row_from_usize(
            self.partition.absolute_partition_start,
            "partition start",
        )?;
        let prev = continuation.frontiers();
        let next_unread = absolute_provider_row(
            continuation.bound_provider().start(),
            self.scan_state.current_row,
        )?;
        let frontiers = self.build_frontiers(
            partition_start,
            prev.candidate_start_abs(),
            next_unread,
            continuation.required_lookbehind(),
            replay_free_pruning,
        )?;
        let advanced = frontiers.replay_start_abs() > prev.replay_start_abs()
            || frontiers.min_retained_input_abs() > prev.min_retained_input_abs();
        self.continuation
            .as_mut()
            .expect("continuation was validated before checkpoint")
            .checkpoint(frontiers)?;
        Ok(advanced)
    }

    /// Returns true if there are any active NFA states in the current tier.
    pub(crate) fn has_active_states(&self) -> bool {
        self.thread_store.has_active_states_for_tier()
    }

    /// Whether unresolved scan work can still change the selected match.
    pub(crate) fn selection_is_open(&self) -> bool {
        self.lane_scan
            .as_ref()
            .is_some_and(|lane| lane.candidate_is_live() && lane.selection_is_open())
            || self.thread_store.has_in_flight_states_for_tier()
            || !self.scan_state.resume.is_start_row()
    }

    /// Earliest physical input row this context may still address.
    pub(crate) fn min_retained_input_row(&self, max_prev_offset: usize) -> Result<usize> {
        if let Some(selected) = &self.selected_output {
            return selected.retained_input_row(max_prev_offset);
        }
        if let Some(frontiers) = self.scan_frontiers(max_prev_offset)? {
            return absolute_row_to_usize(
                frontiers.min_retained_input_abs(),
                "minimum retained input row",
            );
        }
        if self.lane_candidate_is_live() {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE local lane reached an external retention boundary"
            );
        }

        let partition_start = absolute_row_from_usize(
            self.partition.absolute_partition_start,
            "partition start",
        )?;
        // A yielded peel may still need rows before the committed skip cursor.
        let next_start = self
            .direct_suffix
            .as_ref()
            .and_then(|(_, cursor)| cursor.suffix_run)
            .map_or(self.cursor.row_idx, |(peel, _, _)| {
                peel.min(self.cursor.row_idx)
            });
        let next_start = absolute_row_from_usize(next_start, "next candidate start")?;
        if next_start < partition_start {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE next candidate start {} precedes partition start {}",
                next_start,
                partition_start
            );
        }
        let retained = lookbehind_floor(
            next_start,
            Self::lookbehind_count(max_prev_offset)?,
            partition_start,
        );
        absolute_row_to_usize(retained, "minimum retained input row")
    }

    #[cfg(test)]
    pub(crate) fn try_new(
        n_states: usize,
        n_symbols: usize,
        initial_match_number: u64,
    ) -> Result<Self> {
        Self::try_new_with_state_memory(
            n_states,
            n_symbols,
            initial_match_number,
            crate::execution::common::memory::new_unbounded_state_memory(),
        )
    }

    pub(crate) fn try_new_with_state_memory(
        n_states: usize,
        n_symbols: usize,
        initial_match_number: u64,
        state_memory: Arc<MemoryReservation>,
    ) -> Result<Self> {
        let stable_resource_memory = state_memory.new_empty();
        stable_resource_memory.try_grow(size_of::<ScanResources>())?;
        let resources = ScanResources::try_new(n_states, n_symbols, state_memory)?;
        Ok(Self {
            partition: PartitionContext::new(initial_match_number),
            cursor: Default::default(),
            suffix_cursor: None,
            suffix_start: None,
            static_start_search: None,
            resources,
            continuation: None,
            _stable_resource_memory: stable_resource_memory,
            next_active_program_generation: ActiveProgramGeneration::new(1),
            active_program_generation: None,
            collection: CollectionLifecycle::new(),
            #[cfg(test)]
            candidate_discard_count: 0,
        })
    }

    /// Bind this scratch context to the immutable physical execution identity.
    #[cfg(test)]
    pub(crate) fn bind_execution_identity(
        &mut self,
        execution_partition_id: ExecutionPartitionId,
        program_id: MatchProgramId,
    ) -> Result<()> {
        self.validate_execution_identity(execution_partition_id, program_id)?;
        self.commit_execution_identity(execution_partition_id, program_id);
        Ok(())
    }

    pub(crate) fn validate_execution_identity(
        &self,
        execution_partition_id: ExecutionPartitionId,
        program_id: MatchProgramId,
    ) -> Result<()> {
        if let Some(existing) = self.partition.execution
            && existing.execution_partition_id != execution_partition_id
        {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE scan context execution partition changed from {} to {}",
                existing.execution_partition_id,
                execution_partition_id
            );
        }
        if let Some(existing) = self.partition.execution
            && existing.program_id != program_id
        {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE scan context program changed from {} to {}",
                existing.program_id,
                program_id
            );
        }
        Ok(())
    }

    pub(crate) fn commit_execution_identity(
        &mut self,
        execution_partition_id: ExecutionPartitionId,
        program_id: MatchProgramId,
    ) {
        self.partition.execution = Some(ExecutionBinding {
            execution_partition_id,
            program_id,
        });
    }

    #[cfg(test)]
    pub(crate) fn continuation_partition_key_for_test(&self) -> Option<&PartitionKey> {
        self.continuation
            .as_ref()
            .and_then(|continuation| continuation.partition_key_arc_for_validation())
    }

    /// Bind a fresh candidate scan to the current logical partition, returning
    /// whether the replay-start or retention frontier advanced beyond the
    /// unpruned default.
    pub(crate) fn begin_continuation(
        &mut self,
        candidate_start: AbsoluteRow,
        provider_origin: AbsoluteRow,
        provider_end: AbsoluteRow,
        max_prev_offset: usize,
        has_virtual_end: bool,
        replay_free_pruning: bool,
    ) -> Result<bool> {
        let partition_start = absolute_row_from_usize(
            self.partition.absolute_partition_start,
            "partition start",
        )?;
        let required_lookbehind = Self::lookbehind_count(max_prev_offset)?;
        let next_unread = if self.lane_candidate_is_live() {
            absolute_provider_row(provider_origin, self.scan_state.current_row)?
        } else {
            candidate_start
        };
        let frontiers = self.build_frontiers(
            partition_start,
            candidate_start,
            next_unread,
            required_lookbehind,
            replay_free_pruning,
        )?;
        let default_retained =
            lookbehind_floor(candidate_start, required_lookbehind, partition_start);
        let advanced = frontiers.replay_start_abs().as_u64()
            > candidate_start.as_u64().saturating_add(1)
            || frontiers.min_retained_input_abs() > default_retained;
        let owner_id = self.required_partition_identity("candidate continuation")?;
        let partition_key = self.partition.logical()?.key.clone();
        let provider = Self::provider_extent(provider_origin, provider_end)?;
        if self.continuation.is_some() {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE candidate continuation already exists"
            );
        }
        self.continuation = Some(ScanContinuation::try_new(
            &self.resources,
            owner_id,
            partition_key,
            partition_start,
            frontiers,
            required_lookbehind,
            provider,
            has_virtual_end,
        )?);
        Ok(advanced)
    }

    pub(crate) fn lane_continuation_is_live(&self) -> bool {
        self.has_live_continuation() && self.lane_candidate_is_live()
    }

    pub(crate) fn lane_candidate_is_live(&self) -> bool {
        self.lane_scan
            .as_ref()
            .is_some_and(LaneScanState::candidate_is_live)
    }

    pub(crate) fn lane_scan_state(&self) -> Option<&LaneScanState> {
        self.lane_scan.as_ref()
    }

    pub(crate) fn promote_local_lane_continuation(
        &mut self,
        provider_origin: AbsoluteRow,
        provider_end: AbsoluteRow,
        max_prev_offset: usize,
        has_virtual_end: bool,
        replay_free_pruning: bool,
    ) -> Result<bool> {
        let candidate_start = self
            .lane_scan
            .as_ref()
            .and_then(LaneScanState::candidate_start)
            .filter(|_| !self.has_live_continuation())
            .ok_or_else(|| {
                DataFusionError::Internal(
                    "MATCH_RECOGNIZE cannot promote an idle local lane".into(),
                )
            })?;
        self.begin_continuation(
            candidate_start,
            provider_origin,
            provider_end,
            max_prev_offset,
            has_virtual_end,
            replay_free_pruning,
        )
    }

    /// Ensure that internal buffers have enough capacity for the given number of states and symbols.
    pub(crate) fn ensure_capacity(
        &mut self,
        n_states: usize,
        n_symbols: usize,
    ) -> Result<()> {
        self.thread_store.ensure_capacity(n_states)?;
        self.symbols.ensure_capacity(n_symbols)?;
        Ok(())
    }

    /// Discard one candidate scan's logical and owned state while retaining
    /// partition identity, the active executable variant, counters, and capacity.
    pub(crate) fn discard_candidate_scan(&mut self) {
        #[cfg(test)]
        {
            self.candidate_discard_count += 1;
        }
        let current_row = self.scan_state.current_row;
        self.selected_output = None;
        self.direct_suffix = None;

        self.candidate_history = None;
        self.scan_state.reset(current_row);
        self.aggregation.reset();
        if let Some(lane) = self
            .lane_scan
            .as_mut()
            .filter(|lane| lane.candidate_is_live())
        {
            // Lane owns its frontier and history. Its predecessor has already
            // released any General scratch; keep the sealed banks for the next start.
            lane.discard_candidate();
        } else {
            self.traversal.reset();
            self.symbols.reset();
            self.thread_store.discard_scan();
        }
        self.continuation = None;
    }

    pub(crate) fn prepare_next_start(&mut self) -> Result<()> {
        if self.has_live_continuation()
            || self.lane_candidate_is_live()
            || self.selected_output.is_some()
        {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE cannot prepare a new start while another candidate is live"
            );
        }
        if self.scan_state.incumbent.is_some() || self.selection_is_open() {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE cannot prepare a new start with residual candidate state"
            );
        }
        self.candidate_history = None;
        Ok(())
    }

    /// Prepare a fresh collection run for the already bound logical partition.
    pub(crate) fn prepare_collection_start(&mut self, absolute_start: usize) {
        self.discard_candidate_scan();
        self.scan_state.reset(0);
        self.partition.absolute_partition_start = absolute_start;
        self.static_start_search = None;
        self.suffix_cursor = None;
        self.suffix_start = None;

        self.cursor = Default::default();
        self.collection.clear();
        self.retain_lane_variant_memory();
        self.active_variant = None;
        self.active_program_generation = None;
    }

    /// Clear logical state before reusing this allocation for another partition.
    pub(crate) fn reset_for_partition(
        &mut self,
        absolute_start: usize,
        initial_match_number: u64,
    ) {
        self.prepare_collection_start(absolute_start);
        self.traversal.reset_partition_generation();
        self.symbols.reset_partition_generation();
        self.aggregation.reset_partition_generation();
        self.partition
            .reset_for_partition(absolute_start, initial_match_number);
    }
}

#[cfg(test)]
mod collection_operation_tests {
    use super::*;

    const PARTITION: MatchPartitionId = MatchPartitionId::new(10);
    const HEAD: CollectionHeadGeneration = CollectionHeadGeneration::new(4);

    fn window(
        head_generation: CollectionHeadGeneration,
        provider_origin: usize,
        provider_end: usize,
        has_virtual_end: bool,
    ) -> CollectionWindow {
        CollectionWindow {
            head_generation,
            provider_origin,
            provider_end,
            has_virtual_end,
            backing_start: 0,
            candidate_end_row: provider_end - provider_origin,
        }
    }

    fn context() -> ScanContext {
        let mut context = ScanContext::new(2, 2, 1);
        context
            .bind_execution_identity(ExecutionPartitionId::new(3), MatchProgramId::new(5))
            .unwrap();
        context.partition.logical = Some(LogicalPartitionBinding {
            partition_id: PARTITION,

            key: crate::execution::matching::shared_empty_partition_key().into(),
        });
        context
    }

    fn bound_context() -> ScanContext {
        let mut context = context();
        context.active_program_generation = Some(ActiveProgramGeneration::new(2));
        context
            .publish_collection_binding(HEAD, 100, 120, false)
            .unwrap();
        context.cursor.row_idx = 110;
        context
    }

    #[test]
    fn invalid_newer_head_binding_preserves_published_provider_and_head() {
        let context = bound_context();
        let backing = context.collection.provider_backing().unwrap();
        assert!(
            context
                .prepare_collection_binding(
                    CollectionWindow {
                        backing_start: 1,
                        ..window(CollectionHeadGeneration::new(5), 100, 120, false)
                    },
                    Arc::clone(&backing),
                )
                .is_err()
        );
        assert_eq!(context.collection.head_generation(), Some(HEAD));
        assert!(Arc::ptr_eq(
            &context.collection.provider_backing().unwrap(),
            &backing,
        ));
    }

    #[test]
    fn collection_poison_survives_clear_and_partition_reset() {
        let mut context = bound_context();
        context.collection.poison();
        context.collection.clear();
        assert!(!context.collection.is_preparing());
        assert!(context.collection.bound_partition_id().is_none());
        assert!(context.collection.provider_backing().is_none());
        context.reset_for_partition(200, 1);
        assert!(context.collection.is_poisoned());
        assert!(context.collection.validate_not_poisoned("Start").is_err());
    }

    #[test]
    fn collection_operations_reject_wrong_lifecycle_and_composite_identity() {
        fn assert_send<T: Send>() {}
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send::<ScanContext>();
        assert_send_sync::<MultiBatchBoolColumnsBacking>();
        context().validate_collection_start(PARTITION).unwrap();
        for (bound, supplied, expected) in [
            (false, PARTITION, "expected <none>"),
            (true, MatchPartitionId::new(12), "expected 10"),
        ] {
            let context = if bound { bound_context() } else { context() };
            let error = context
                .validate_collection_resume(supplied, window(HEAD, 100, 120, false))
                .unwrap_err();
            assert!(
                error.to_string().contains(expected)
                    && error
                        .to_string()
                        .contains(&format!("supplied {}", supplied.get())),
                "{error}"
            );
        }
        for (mutate, expected) in [
            (
                (|context: &mut ScanContext| {
                    context
                        .partition
                        .execution
                        .as_mut()
                        .unwrap()
                        .execution_partition_id = ExecutionPartitionId::new(4)
                }) as fn(&mut ScanContext),
                vec![
                    "identity mismatch",
                    "execution_partition_id: ExecutionPartitionId(3)",
                    "execution_partition_id: ExecutionPartitionId(4)",
                ],
            ),
            (
                (|context: &mut ScanContext| {
                    context.active_program_generation =
                        Some(ActiveProgramGeneration::new(9))
                }) as fn(&mut ScanContext),
                vec!["expected 2", "supplied 9"],
            ),
        ] {
            let mut context = bound_context();
            mutate(&mut context);
            let error = context
                .validate_collection_resume(PARTITION, window(HEAD, 100, 120, false))
                .unwrap_err();
            assert!(
                expected
                    .iter()
                    .all(|fragment| error.to_string().contains(fragment)),
                "{error}"
            );
        }
        let mut residual = context();
        residual.cursor.row_idx = 1;
        let error = residual.validate_collection_start(PARTITION).unwrap_err();
        assert!(
            error.to_string().contains("residual collection state"),
            "{error}"
        );
        let error = bound_context()
            .validate_collection_start(MatchPartitionId::new(12))
            .unwrap_err();
        assert!(
            error.to_string().contains("expected 10")
                && error.to_string().contains("supplied 12"),
            "{error}"
        );
    }

    #[test]
    fn resume_validates_head_generation_extent_and_idle_cursor() {
        let bound = bound_context();
        let stale = CollectionHeadGeneration::new(3);
        let error = bound
            .validate_collection_resume(PARTITION, window(stale, 100, 120, false))
            .expect_err("a stale head generation must fail");
        let message = error.to_string();
        assert!(message.contains("expected at least 4"), "{message}");
        assert!(message.contains("supplied 3"), "{message}");

        assert!(
            bound
                .validate_collection_resume(PARTITION, window(HEAD, 100, 120, false))
                .unwrap()
                .is_some()
        );
        for (origin, end, finality) in
            [(101, 120, false), (100, 121, false), (100, 120, true)]
        {
            let error = bound
                .validate_collection_resume(
                    PARTITION,
                    window(HEAD, origin, end, finality),
                )
                .expect_err("one head generation cannot change provider extent/finality");
            assert!(error.to_string().contains("collection head 4 changed"));
        }

        assert!(
            bound
                .validate_collection_resume(
                    PARTITION,
                    window(CollectionHeadGeneration::new(5), 108, 130, false)
                )
                .expect("a reachable newer head may advance its provider origin")
                .is_none()
        );

        assert!(
            bound
                .validate_collection_resume(
                    PARTITION,
                    window(CollectionHeadGeneration::new(5), 100, 130, false)
                )
                .unwrap()
                .is_none()
        );

        let error = bound
            .validate_collection_resume(
                PARTITION,
                window(CollectionHeadGeneration::new(5), 100, 109, false),
            )
            .expect_err("a newer head cannot strand the idle cursor");
        assert!(error.to_string().contains("cursor 110"), "{error}");

        let mut past_provider_end = bound_context();
        past_provider_end.cursor.row_idx = 121;
        let error = past_provider_end
            .validate_collection_resume(
                PARTITION,
                window(CollectionHeadGeneration::new(5), 100, 120, true),
            )
            .expect_err("an idle cursor cannot advance past provider_end");
        assert!(error.to_string().contains("cursor 121"), "{error}");
    }
}

pub(crate) struct CollectionLifecycle {
    phase: CollectionPhase,
    poisoned: bool,
}

enum CollectionPhase {
    Idle,
    Preparing(PendingCollectionSetup),
    Bound(CollectionBinding),
}

/// A head may be resumed only with the same physical slice and candidate-start limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CollectionWindow {
    pub(crate) head_generation: CollectionHeadGeneration,
    pub(crate) provider_origin: usize,
    pub(crate) provider_end: usize,
    pub(crate) has_virtual_end: bool,
    pub(crate) backing_start: usize,
    pub(crate) candidate_end_row: usize,
}

#[derive(Debug, Clone)]
struct CollectionBinding {
    identity: CollectionIdentity,
    active_program_generation: ActiveProgramGeneration,
    window: CollectionWindow,
    provider_backing: Arc<MultiBatchBoolColumnsBacking>,
}

pub(crate) struct PreparedCollectionBinding(CollectionBinding);

impl CollectionBinding {
    fn validate_backing(&self) -> Result<()> {
        let expected_rows = self
            .window
            .provider_end
            .checked_sub(self.window.provider_origin)
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "MATCH_RECOGNIZE provider end {} precedes origin {}",
                    self.window.provider_end, self.window.provider_origin
                ))
            })?;
        if self
            .window
            .backing_start
            .checked_add(expected_rows)
            .is_none_or(|end| end > self.provider_backing.num_rows())
        {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE collection provider backing has {} rows for extent [{}, {})",
                self.provider_backing.num_rows(),
                self.window.provider_origin,
                self.window.provider_end
            );
        }
        Ok(())
    }
}

pub(crate) struct PendingCollectionSetup {
    pub(crate) identity: CollectionIdentity,
    pub(crate) window: CollectionWindow,
    pub(crate) backing: Arc<MultiBatchBoolColumnsBacking>,
    pub(crate) preparation: PrunedPatternPreparation,
}

impl CollectionLifecycle {
    pub(super) fn new() -> Self {
        Self {
            phase: CollectionPhase::Idle,
            poisoned: false,
        }
    }

    pub(crate) fn validate_not_poisoned(&self, operation: &str) -> Result<()> {
        if self.poisoned {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE collection {operation} rejected a terminally poisoned selected-match transaction"
            );
        }
        Ok(())
    }

    pub(crate) fn validate_pending_setup(
        &self,
        scan: &ScanContext,
        window: CollectionWindow,
        backing: &Arc<MultiBatchBoolColumnsBacking>,
    ) -> Result<()> {
        if let CollectionPhase::Preparing(pending) = &self.phase
            && (pending.window != window
                || !Arc::ptr_eq(&pending.backing, backing)
                || pending.identity
                    != scan.required_partition_identity("pattern preparation")?)
        {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE pattern preparation resumed with a changed collection"
            );
        }
        Ok(())
    }

    pub(crate) fn is_idle(&self) -> bool {
        matches!(self.phase, CollectionPhase::Idle)
    }

    pub(crate) fn is_preparing(&self) -> bool {
        matches!(self.phase, CollectionPhase::Preparing(_))
    }

    pub(crate) fn pending_backing(&self) -> Option<Arc<MultiBatchBoolColumnsBacking>> {
        if let CollectionPhase::Preparing(pending) = &self.phase {
            Some(Arc::clone(&pending.backing))
        } else {
            None
        }
    }

    pub(crate) fn begin_setup(&mut self, pending: PendingCollectionSetup) {
        debug_assert!(
            matches!(self.phase, CollectionPhase::Idle),
            "collection setup starts from idle"
        );
        self.phase = CollectionPhase::Preparing(pending);
    }

    /// Only a cooperative yield retains private preparation. Success or failure
    /// drops it before the caller can publish a new executable binding.
    fn advance_setup(
        &mut self,
        matcher: &mut PatternMatcher,
        provider: &MultiBatchBoolColumns,
        governor: &mut WorkGovernor,
        yield_policy: YieldPolicy,
    ) -> Result<Option<Arc<ExecutablePatternVariant>>> {
        let CollectionPhase::Preparing(mut pending) =
            std::mem::replace(&mut self.phase, CollectionPhase::Idle)
        else {
            unreachable!("collection setup must be preparing before it can advance");
        };
        loop {
            pending.preparation = pending.preparation.advance(
                matcher,
                provider,
                &mut |units, matcher| {
                    governor.record_completed(units, || matcher.is_aborted())
                },
            )?;
            if let PrunedPatternPreparation::Ready(variant) = pending.preparation {
                return Ok(Some(variant));
            }
            if governor.take_yield_if_due(yield_policy) {
                self.phase = CollectionPhase::Preparing(pending);
                return Ok(None);
            }
        }
    }

    pub(super) fn validate_start(
        &self,
        scan: &ScanContext,
        supplied_id: MatchPartitionId,
    ) -> Result<()> {
        if let CollectionPhase::Bound(expected) = &self.phase {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE collection Start found existing continuation: expected {}, supplied {}",
                expected.identity.match_partition_id,
                supplied_id
            );
        }
        if scan.has_live_continuation()
            || scan.lane_candidate_is_live()
            || scan.selected_output.is_some()
            || scan.scan_state.incumbent.is_some()
            || scan.selection_is_open()
            || scan.cursor != Default::default()
            || scan.active_variant.is_some()
            || scan.active_program_generation.is_some()
            || self.is_preparing()
        {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE collection Start {} found residual collection state",
                supplied_id
            );
        }
        scan.required_partition_identity("collection continuation")?;
        Ok(())
    }

    pub(super) fn validate_resume(
        &self,
        scan: &ScanContext,
        supplied_id: MatchPartitionId,
        window: CollectionWindow,
    ) -> Result<Option<Arc<MultiBatchBoolColumnsBacking>>> {
        let CollectionWindow {
            head_generation: supplied_head_generation,
            provider_origin,
            provider_end,
            ..
        } = window;
        let CollectionPhase::Bound(expected) = &self.phase else {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE collection Resume has no continuation: expected <none>, supplied {supplied_id}"
            );
        };
        if supplied_id != expected.identity.match_partition_id {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE collection partition mismatch: expected {}, supplied {}",
                expected.identity.match_partition_id,
                supplied_id
            );
        }

        let supplied_identity =
            scan.required_partition_identity("collection continuation")?;
        if supplied_identity != expected.identity {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE collection identity mismatch: expected {:?}, supplied {:?}",
                expected.identity,
                supplied_identity
            );
        }
        let supplied_program_generation =
            scan.active_program_generation.ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "MATCH_RECOGNIZE collection variant generation mismatch: expected {}, supplied <none>",
                    expected.active_program_generation
                ))
            })?;
        if supplied_program_generation != expected.active_program_generation {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE collection variant generation mismatch: expected {}, supplied {}",
                expected.active_program_generation,
                supplied_program_generation
            );
        }
        if scan.selected_output.is_some()
            && supplied_head_generation != expected.window.head_generation
        {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE candidate completion must finish on collection head {}, supplied {}",
                expected.window.head_generation,
                supplied_head_generation
            );
        }
        if supplied_head_generation < expected.window.head_generation {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE stale collection head generation: expected at least {}, supplied {}",
                expected.window.head_generation,
                supplied_head_generation
            );
        }
        if supplied_head_generation == expected.window.head_generation
            && window != expected.window
        {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE collection head {} changed: expected {:?}, supplied {:?}",
                expected.window.head_generation,
                expected.window,
                window
            );
        }
        if !scan.has_live_continuation()
            && (scan.cursor.row_idx < provider_origin
                || scan.cursor.row_idx > provider_end)
        {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE collection cursor {} is outside resumed provider [{}, {}]",
                scan.cursor.row_idx,
                provider_origin,
                provider_end
            );
        }
        Ok(
            (supplied_head_generation == expected.window.head_generation)
                .then(|| Arc::clone(&expected.provider_backing)),
        )
    }

    pub(crate) fn commit_binding(&mut self, binding: PreparedCollectionBinding) {
        debug_assert!(
            !self.is_preparing(),
            "private compilation must finish before publishing a collection binding"
        );
        self.phase = CollectionPhase::Bound(binding.0);
    }

    #[cfg(test)]
    pub(crate) fn bound_partition_id(&self) -> Option<MatchPartitionId> {
        match &self.phase {
            CollectionPhase::Idle => None,
            CollectionPhase::Preparing(pending) => {
                Some(pending.identity.match_partition_id)
            }
            CollectionPhase::Bound(binding) => Some(binding.identity.match_partition_id),
        }
    }

    #[cfg(test)]
    pub(crate) fn head_generation(&self) -> Option<CollectionHeadGeneration> {
        match &self.phase {
            CollectionPhase::Idle => None,
            CollectionPhase::Preparing(pending) => Some(pending.window.head_generation),
            CollectionPhase::Bound(binding) => Some(binding.window.head_generation),
        }
    }

    #[cfg(test)]
    pub(crate) fn provider_backing(&self) -> Option<Arc<MultiBatchBoolColumnsBacking>> {
        if let CollectionPhase::Bound(binding) = &self.phase {
            Some(Arc::clone(&binding.provider_backing))
        } else {
            None
        }
    }

    /// Release the collection state while preserving terminal poison.
    pub(crate) fn clear(&mut self) {
        self.phase = CollectionPhase::Idle;
    }

    pub(crate) fn poison(&mut self) {
        self.poisoned = true;
    }

    #[cfg(test)]
    pub(crate) const fn is_poisoned(&self) -> bool {
        self.poisoned
    }
}

impl ScanContext {
    pub(crate) fn prepare_collection_binding(
        &self,
        window: CollectionWindow,
        provider_backing: Arc<MultiBatchBoolColumnsBacking>,
    ) -> Result<PreparedCollectionBinding> {
        let identity = self.required_partition_identity("collection continuation")?;
        let active_program_generation =
            self.active_program_generation.ok_or_else(|| {
                DataFusionError::Internal(
                    "MATCH_RECOGNIZE collection has no active variant generation"
                        .to_string(),
                )
            })?;
        let binding = CollectionBinding {
            identity,
            active_program_generation,
            window,
            provider_backing,
        };
        binding.validate_backing()?;
        Ok(PreparedCollectionBinding(binding))
    }

    pub(crate) fn advance_collection_setup(
        &mut self,
        matcher: &mut PatternMatcher,
        provider: &MultiBatchBoolColumns,
        yield_policy: YieldPolicy,
    ) -> Result<Option<Arc<ExecutablePatternVariant>>> {
        self.collection.advance_setup(
            matcher,
            provider,
            &mut self.resources.scan_state.governor,
            yield_policy,
        )
    }
}
