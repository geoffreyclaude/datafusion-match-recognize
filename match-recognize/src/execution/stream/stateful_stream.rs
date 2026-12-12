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

//! Match-aware replay and candidate processing for a selected input head.

use std::num::NonZeroUsize;
use std::sync::Arc;

use datafusion::common::{Result, internal_err};
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryReservation,
};

use crate::execution::common::progress::ComputeStep;
use crate::execution::common::scheduling::SliceControl;
use crate::execution::common::work::WorkGovernor;
use crate::execution::identity::ExecutionPartitionId;
use crate::execution::matching::partition_scan::PreparedPartitions;
use crate::execution::matching::partition_scan::{ComputeRuntime, PartitionScan};
use crate::execution::matching::{ExecutableMatchProgram, PatternMatcher};
use crate::execution::metrics::PatternMetrics;
use crate::execution::physical::PartitionRetention;
use crate::execution::storage::PendingOutput;
use crate::execution::storage::buffer::{
    PartitionedBuffer, PhysicalHeadEnd, RawPhysicalHead, RetiringHead,
};
use crate::execution::storage::collection::{BatchCollection, PreparingReplayCollection};
use crate::execution::storage::history_buffer::SharedHistoryBuffer;
use crate::execution::stream::ordered_input::OrderedInput;
use crate::execution::stream::output_coalescing::OutputCoalescer;
use crate::execution::stream::{EngineStep, PhysicalInput, SelectedHead};
use crate::execution::stream::{MatchRecognizeStream, matcher_stream};
use crate::nfa_executor::ExecutePatternInput;

#[cfg(test)]
use crate::execution::tests::engine_lifecycle::{Observer, Phase};

fn retained_input_schema(
    transport: &datafusion::arrow::datatypes::SchemaRef,
    program: &ExecutableMatchProgram,
    retention: PartitionRetention,
    replay_free_pruning: bool,
) -> datafusion::arrow::datatypes::SchemaRef {
    let eligible = !replay_free_pruning
        && retention == PartitionRetention::ThresholdSafe
        && program.offset_columns.is_none()
        && program
            .classification
            .as_ref()
            .is_some_and(|c| c.demanded.is_empty() && !c.needs_neighbors());
    program
        .virtual_input
        .as_ref()
        .filter(|m| {
            eligible && m.working_schema.fields().len() > transport.fields().len()
        })
        .map_or_else(|| Arc::clone(transport), |m| Arc::clone(&m.working_schema))
}

pub(crate) fn match_aware_stream(
    input: ExecutePatternInput,
    slice: SliceControl,
) -> Result<
    MatchRecognizeStream<
        impl futures::Stream<Item = Result<datafusion::arrow::record_batch::RecordBatch>>
        + Send,
    >,
> {
    let base_match_number = input.base_match_number()?;
    let ExecutePatternInput {
        input,
        program,
        partition_by_sort_keys: sort_keys,
        retention: partition_retention,
        replay_free_pruning,
        candidate_start_core_rows,
        output_batch_size,
        flush_threshold,
        fetch: _,
        config,
        metrics_set,
        task_context,
        partition,
    } = input;
    let program = program.as_ref();
    let metrics = if program
        .user_symbol_programs()
        .all(|s| s.evaluator().mode() == crate::core::SymbolEvalMode::Static)
    {
        PatternMetrics::new(&metrics_set, partition)
    } else {
        PatternMetrics::new_stateful(&metrics_set, partition)
    };
    let infinite_memory_pool = matches!(
        task_context.runtime_env().memory_pool.memory_limit(),
        MemoryLimit::Infinite
    );
    let pattern_matcher = PatternMatcher::from_executable(program, &config)
        .with_metrics(&metrics)
        .with_execution_partition_id(ExecutionPartitionId::new(partition))
        .with_replay_free_pruning(replay_free_pruning)
        .with_infinite_memory_pool(infinite_memory_pool);
    let schema = Arc::clone(program.output_schema());
    let state_memory = Arc::new(
        MemoryConsumer::new(format!("MatchRowLoopState[{partition}]"))
            .register(&task_context.runtime_env().memory_pool),
    );

    let transport_schema = input.schema();
    let retained_schema = retained_input_schema(
        &transport_schema,
        program,
        partition_retention,
        replay_free_pruning,
    );
    let buffer = match partition_retention {
        PartitionRetention::ThresholdSafe => {
            PartitionedBuffer::new(retained_schema, sort_keys, flush_threshold)
        }
        PartitionRetention::LogicalPartitionBoundaryOnly => {
            PartitionedBuffer::new_at_logical_partition_boundaries(
                retained_schema,
                sort_keys,
            )
        }
    };
    let output_coalescer =
        OutputCoalescer::try_new_optional(&schema, output_batch_size, &state_memory)?;
    let stream_metrics = metrics.clone();
    let mut driver = AwareEngine::try_new(
        buffer,
        pattern_matcher,
        program,
        Arc::clone(&task_context),
        partition,
        metrics,
        flush_threshold,
        slice.clone(),
        base_match_number,
        candidate_start_core_rows,
        state_memory,
    )?;
    driver.input.input_schema = transport_schema;
    if replay_free_pruning {
        driver.enable_replay_free_pruning();
    }
    Ok(matcher_stream(
        driver,
        output_coalescer,
        slice,
        schema,
        stream_metrics,
        input,
        // Production output thresholds equal the session batch size. Internal
        // tests may lower only the output threshold to exercise emission; that
        // must not multiply retained input slices and their backing charges.
        task_context.session_config().batch_size(),
    ))
}

mod offset_input;
pub(in crate::execution) struct AwareEngine {
    bound_slots: Vec<usize>,
    offsets: Option<Arc<crate::execution::classification::OffsetColumns>>,
    pending_head: Option<SelectedHead>,
    active: Option<ActiveHead>,
    #[cfg(test)]
    pub(in crate::execution) observe: Option<Observer>,
    pub(super) input: PhysicalInput,
    scan: PartitionScan,
    matcher: PatternMatcher,
    metrics: PatternMetrics,
    output: PendingOutput,
    finished: bool,
}

/// Retain the exact head and scan cursors across output backpressure.
struct ActiveHead {
    collection: BatchCollection,
    partitions: PreparedPartitions,
    memory: MemoryReservation,
    start: usize,
    origin: usize,
    end: usize,
    head_end: PhysicalHeadEnd,
}

impl AwareEngine {
    #[allow(
        clippy::too_many_arguments,
        reason = "one-time stream construction transfers independently owned runtime services and output policy"
    )]
    pub(in crate::execution) fn try_new(
        buffer: PartitionedBuffer,
        pattern_matcher: PatternMatcher,
        program: &ExecutableMatchProgram,
        task_context: Arc<TaskContext>,
        partition: usize,
        metrics: PatternMetrics,
        flush_threshold: usize,
        slice: SliceControl,
        base_match_number: u64,
        candidate_start_core_rows: Option<NonZeroUsize>,
        state_memory: Arc<MemoryReservation>,
    ) -> Result<Self> {
        let history_schema = buffer.schema();
        let automaton = pattern_matcher.automaton_arc();
        let cancellation_policy = crate::config::CancellationPolicy::try_from_configured(
            pattern_matcher.program.config().cancellation_poll_interval,
            pattern_matcher.program.config().execution_deadline_millis,
        )?;
        let mut storage_work_governor = WorkGovernor::default();
        storage_work_governor.bind_cancellation_policy(cancellation_policy)?;

        let pending_output = PendingOutput::new(state_memory.new_empty());
        let scan = PartitionScan::try_new(
            Arc::clone(program.output_plan()),
            flush_threshold,
            slice.current_policy(),
            automaton,
            base_match_number,
            buffer.has_partition_by(),
            candidate_start_core_rows,
            ExecutionPartitionId::new(partition),
            state_memory,
        )?;

        let reservation = MemoryConsumer::new(format!("MatchHistoryBuffer[{partition}]"))
            .register(&task_context.runtime_env().memory_pool);

        let working_schema = program
            .virtual_input
            .as_ref()
            .map(|mapping| Arc::clone(&mapping.working_schema))
            .filter(|schema| schema.fields().len() > history_schema.fields().len());
        let history = SharedHistoryBuffer::new(history_schema, reservation);
        let prepared_head_memory =
            MemoryConsumer::new(format!("MatchPreparedPhysicalHead[{partition}]"))
                .register(&task_context.runtime_env().memory_pool);
        #[cfg(test)]
        let abort = pattern_matcher.services.abort_signal.clone();
        #[cfg(not(test))]
        let abort = None;
        let mut input = PhysicalInput::new(
            OrderedInput { buffer, history },
            storage_work_governor,
            slice,
            prepared_head_memory,
            abort,
        );
        let offsets = program.offset_columns.clone().or_else(|| {
            // Compact layouts with only classified fields still prepare a working head.
            working_schema.as_ref().map(|_| Arc::default())
        });
        input.working_schema = working_schema;
        input.classification = program.classification.clone();
        Ok(Self {
            #[cfg(test)]
            observe: None,
            bound_slots: pattern_matcher.bound_input_slots(),
            offsets,
            pending_head: None,
            active: None,
            input,
            scan,
            matcher: pattern_matcher,
            metrics,
            output: pending_output,
            finished: false,
        })
    }

    pub(in crate::execution) fn enable_replay_free_pruning(&mut self) {
        self.scan.enable_replay_free_pruning();
    }

    pub(super) async fn advance(&mut self) -> Result<EngineStep> {
        if let Some(batch) = self.output.pop_front() {
            return Ok(EngineStep::Emit(batch));
        }
        if self.finished {
            return Ok(EngineStep::Done);
        }
        if let Some(head) = self.pending_head.take() {
            if !self.offsets_ready(&head)? {
                self.pending_head = Some(head);
                return Ok(EngineStep::NeedInput);
            }
            self.install_head(Some(head)).await?;
            if let Some(batch) = self.output.pop_front() {
                return Ok(EngineStep::Emit(batch));
            }
            if self.finished {
                return Ok(EngineStep::Done);
            }
        }
        if self.active.is_some() {
            self.advance_head().await?;
            if let Some(batch) = self.output.pop_front() {
                return Ok(EngineStep::Emit(batch));
            }
            if self.finished {
                return Ok(EngineStep::Done);
            }
        }
        self.input.slice.yield_if_expired().await;
        Ok(EngineStep::Select(self.scan.open_tail_key()?))
    }

    pub(super) async fn install_head(
        &mut self,
        selected: Option<SelectedHead>,
    ) -> Result<()> {
        if let Some(head) = selected.as_ref()
            && !self.offsets_ready(head)?
        {
            self.pending_head = selected;
            return Ok(());
        }
        // Locals drop in reverse binding order, including at suspended awaits.
        // Keep the lease alive until all raw/replayed data owners have dropped.
        let SelectedHead {
            mut memory,
            mut raw,
            origin,
            end,
        } = selected.unwrap_or_else(|| SelectedHead {
            raw: RawPhysicalHead::empty_input_end(self.input.ordered.buffer.schema()),
            origin: self.input.selected_end,
            end: self.input.selected_end,
            memory: self.input.memory.new_empty(),
        });
        let head_end = raw.end();
        let prev = self.matcher.program.config().max_prev_offset;
        let start = self
            .scan
            .min_replay_input_row(prev)?
            .map_or(origin, |floor| floor.min(origin));
        if start < origin {
            self.metrics.replay_batches.add(1);
            self.metrics.replay_prepared_rows.add(origin - start);
            #[cfg(test)]
            self.observe_head(Phase::RawRetirement, start, origin, end, head_end);
            let mut retiring = raw.into_retirement(memory);
            self.input
                .chunks(|_, work| Ok(retiring.advance_chunk(work)?.then_some(())))
                .await?;
            memory = retiring.into_memory();
            memory.try_resize(0)?;
            self.input.slice.yield_if_expired().await;
            #[cfg(test)]
            self.observe_head(Phase::Replay, start, origin, end, head_end);
            let mut replay = PreparingReplayCollection::try_new(
                &self.input.ordered.history,
                start,
                end,
                self.input.ordered.buffer.schema(),
                memory,
            )?;
            self.input
                .chunks(|ordered, work| {
                    Ok(replay.advance_chunk(&ordered.history, work)?.then_some(()))
                })
                .await?;
            // Declare the lease first: tuple return order puts it last.
            let reservation;
            let rows;
            let keys;
            (rows, keys, reservation) = replay.into_parts();
            self.input.slice.yield_if_expired().await;
            #[cfg(test)]
            self.observe_head(Phase::ReplayKeys, start, origin, end, head_end);
            let open_tail = self.scan.open_tail_key()?;
            (raw, memory) = PartitionedBuffer::prepare_replay_keys(
                rows,
                keys,
                open_tail,
                head_end,
                reservation,
                &mut self.input.governor,
                &self.input.slice,
                || self.matcher.is_aborted(),
            )
            .await?;
            self.input.slice.yield_if_expired().await;
        }
        let (mut collection, head) = raw.into_parts();
        if end.checked_sub(start) != Some(collection.num_rows())
            || (end == origin && head_end != PhysicalHeadEnd::InputEnd)
        {
            return internal_err!("MATCH_RECOGNIZE physical head extent is inconsistent");
        }
        if let Some(offsets) = &self.offsets {
            (collection, memory) = offset_input::prepare(
                &mut self.input,
                offsets,
                collection,
                &head,
                start,
                memory,
            )
            .await?;
        }
        if !self.bound_slots.is_empty() {
            let mut batch = 0;
            self.input
                .chunks(|_, work| {
                    if batch == collection.num_batches() {
                        return Ok(Some(()));
                    }
                    if collection.bind_input_chunk(
                        batch,
                        &self.bound_slots,
                        &memory,
                        work,
                    )? {
                        batch += 1;
                    }
                    Ok(None)
                })
                .await?;
        }
        #[cfg(test)]
        self.observe_head(Phase::Preparing, start, origin, end, head_end);
        let partitions = self
            .scan
            .prepare(
                head,
                &collection,
                &self.matcher,
                &mut self.input.governor,
                &self.input.slice,
                &memory,
            )
            .await?;
        self.active = Some(ActiveHead {
            collection,
            partitions,
            memory,
            start,
            origin,
            end,
            head_end,
        });
        Ok(())
    }

    async fn advance_head(&mut self) -> Result<()> {
        // Bind `memory` first so `collection` and `partitions` drop before
        // `memory` releases its reservation on error or cancellation.
        let ActiveHead {
            memory,
            collection,
            partitions,
            start,
            origin,
            end,
            head_end,
        } = self.active.take().expect("active head");
        let prev = self.matcher.program.config().max_prev_offset;
        let mut bound = self.scan.resume(partitions, &collection, start);
        self.input.slice.yield_if_expired().await;
        loop {
            #[cfg(test)]
            if let Some(observer) = &self.observe {
                observer.record(
                    Phase::Scan,
                    (start, origin, end, head_end),
                    bound.scan,
                    &self.matcher,
                    &self.input,
                    &self.output,
                );
            }
            bound
                .scan
                .set_yield_policy(self.input.slice.current_policy());
            if bound.advance(ComputeRuntime {
                pattern_matcher: &mut self.matcher,
                history_buffer: Some(&self.input.ordered.history),
                metrics: &self.metrics,
                pending_output: &mut self.output,
            })? == ComputeStep::Complete
            {
                break;
            }
            if !self.output.is_empty() {
                self.active = Some(ActiveHead {
                    partitions: bound.partitions,
                    collection,
                    memory,
                    start,
                    origin,
                    end,
                    head_end,
                });
                return Ok(());
            }
            self.input.slice.yield_once().await;
        }
        drop(bound);
        self.matcher.services.selected_output_buffer = None;
        self.input.slice.yield_if_expired().await;
        #[cfg(test)]
        self.observe_head(Phase::Retirement, start, origin, end, head_end);
        let mut retired = RetiringHead::new(collection, memory);
        self.input
            .chunks(|_, work| Ok(retired.advance_chunk(work)?.then_some(())))
            .await?;
        drop(retired);
        self.input.slice.yield_if_expired().await;
        if self.scan.replay_free_pruning {
            let scan_floor = self
                .scan
                .min_scan_retained_input_row(prev)?
                .map_or(end, |r| r.min(end));
            let scan_floor = self
                .offset_retention_floor(scan_floor, end, head_end.ends_partition())?
                .min(self.input.selected_end);
            self.prepare_history_eviction(scan_floor, end).await?;
        }
        let floor = self
            .scan
            .min_retained_input_row(prev)?
            .map_or(end, |row| row.min(end));
        #[cfg(test)]
        self.observe_head(Phase::Prune, start, origin, end, head_end);
        let floor = self.offset_retention_floor(floor, end, head_end.ends_partition())?;
        self.input.prune(floor).await?;
        self.finished = head_end == PhysicalHeadEnd::InputEnd;
        Ok(())
    }

    /// Flush buffered matches referencing expiring batches, fold live lane
    /// reductions and gather pinned coordinates in bounded cooperative chunks,
    /// and sync detached pins before `SharedHistoryBuffer::prune` runs.
    async fn prepare_history_eviction(
        &mut self,
        scan_floor: usize,
        end: usize,
    ) -> Result<()> {
        if self.scan.selection_is_open() {
            return Ok(());
        }
        let Some(evict_end) = self.input.ordered.history.evict_end(scan_floor) else {
            if self.scan.min_buffered_row().is_none()
                && !self.scan.has_live_lane_candidate()
            {
                self.input.ordered.history.sync_pinned_rows(&[], &[])?;
            }
            return Ok(());
        };
        if self.scan.min_buffered_row().is_some_and(|r| r < evict_end) {
            self.scan.flush_evicting_output(
                &self.input.ordered.history,
                end,
                &self.matcher,
                &self.metrics,
                &mut self.output,
            )?;
            self.input.slice.yield_if_expired().await;
        }
        if !self.scan.has_live_lane_candidate() {
            self.input.ordered.history.sync_pinned_rows(&[], &[])?;
            return Ok(());
        }
        let cols = self.scan.pinned_input_columns();
        let Some(mut prep) = self.scan.begin_lane_eviction_prep(
            self.matcher.bound_state_cells(),
            evict_end,
            !cols.is_empty(),
        )?
        else {
            self.input.ordered.history.sync_pinned_rows(&[], &[])?;
            return Ok(());
        };
        let scan = &mut self.scan;
        #[cfg(test)]
        let fold_chunks = &self.metrics.eviction_fold_chunks;
        #[cfg(test)]
        let pin_lookup_chunks = &self.metrics.eviction_pin_lookup_chunks;
        self.input
            .chunks(|ordered, work| {
                #[cfg(test)]
                let was_gathering = prep.is_gathering_pins();
                let done =
                    scan.advance_lane_eviction_chunk(&mut prep, &ordered.history, work)?;
                #[cfg(test)]
                {
                    fold_chunks.add(1);
                    if was_gathering || prep.is_gathering_pins() {
                        pin_lookup_chunks.add(1);
                    }
                }
                Ok(done.then_some(()))
            })
            .await?;
        let rows = prep.into_pinned_rows();
        self.input.slice.yield_if_expired().await;
        if let Some(mut pin_prep) = self
            .input
            .ordered
            .history
            .begin_sync_pinned_rows(&rows, &cols)?
        {
            #[cfg(test)]
            let pin_sizing_chunks = &self.metrics.eviction_pin_sizing_chunks;
            #[cfg(test)]
            let pin_copy_chunks = &self.metrics.eviction_pin_copy_chunks;
            self.input
                .chunks(|ordered, work| {
                    #[cfg(test)]
                    let was_admitted = pin_prep.is_admitted();
                    let done = ordered
                        .history
                        .advance_sync_pinned_chunk(&mut pin_prep, work)?;
                    #[cfg(test)]
                    if was_admitted {
                        pin_copy_chunks.add(1);
                    } else {
                        pin_sizing_chunks.add(1);
                    }
                    Ok(done.then_some(()))
                })
                .await?;
            self.input.slice.yield_if_expired().await;
            self.input
                .ordered
                .history
                .finish_sync_pinned_rows(pin_prep)?;
        }
        Ok(())
    }
}

#[cfg(test)]
impl AwareEngine {
    fn observe_head(
        &self,
        phase: Phase,
        start: usize,
        origin: usize,
        end: usize,
        boundary: PhysicalHeadEnd,
    ) {
        let Some(observer) = &self.observe else {
            return;
        };
        observer.record(
            phase,
            (start, origin, end, boundary),
            &self.scan,
            &self.matcher,
            &self.input,
            &self.output,
        );
    }
}

#[cfg(test)]
mod static_tests;
