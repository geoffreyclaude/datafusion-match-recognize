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

//! Physical core-plus-halo partitioning for bounded matches.

use crate::execution::storage::buffer::same_partition_rows;
use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use datafusion::arrow::array::{Array, ArrayRef, Int64Array, UInt64Array};
use datafusion::arrow::compute::{SortColumn, SortOptions};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::record_batch::{RecordBatch, RecordBatchOptions};
use datafusion::common::stats::{ColumnStatistics, Precision};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::utils::evaluate_partition_ranges;
use datafusion::common::utils::memory::RecordBatchMemoryTracker;
use datafusion::common::{DataFusionError, Result, Statistics, internal_err};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::{RecordBatchStream, TaskContext};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_expr_common::sort_expr::{
    LexOrdering, OrderingRequirements, PhysicalSortExpr,
};
use datafusion::physical_plan::execution_plan::{
    CardinalityEffect, ChildrenPropertiesMode, PlanProperties, ReplaceChildrenOptions,
};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
};
use datafusion::physical_plan::statistics::{ChildStats, StatisticsArgs};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties,
    InputDistributionRequirements, Partitioning, SendableRecordBatchStream,
};
use futures::stream::{Stream, StreamExt};
use parking_lot::Mutex;

pub(super) const HALO_CHUNK_ID: &str = "__mr_halo_chunk_id";
pub(super) const HALO_GROUP_ID: &str = "__mr_halo_group_id";

const MAX_CHILD_POLLS_PER_POLL: usize = 64;

/// Expose the chunk as a private grouping dimension, after the original output.
/// Without Halo the whole logical partition shares a single chunk.
pub(super) fn project_group_chunk(
    input: Arc<dyn ExecutionPlan>,
    chunk: Option<usize>,
) -> Result<Arc<dyn ExecutionPlan>> {
    use datafusion::physical_expr::expressions::Literal;
    use datafusion::physical_plan::projection::ProjectionExec;
    let schema = input.schema();
    let mut columns = schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(i, _)| Some(*i) != chunk)
        .map(|(i, f)| {
            (
                Arc::new(Column::new(f.name(), i)) as Arc<dyn PhysicalExpr>,
                f.name().clone(),
            )
        })
        .collect::<Vec<_>>();
    let chunk_expr: Arc<dyn PhysicalExpr> = match chunk {
        Some(index) => Arc::new(Column::new(HALO_CHUNK_ID, index)),
        None => Arc::new(Literal::new(datafusion::common::ScalarValue::UInt64(None))),
    };
    columns.push((chunk_expr, HALO_CHUNK_ID.to_owned()));
    Ok(Arc::new(ProjectionExec::try_new(columns, input)?))
}

fn private_schema(input: &SchemaRef, keyed: bool) -> SchemaRef {
    let mut fields = input.fields().to_vec();
    if keyed {
        fields.push(Arc::new(Field::new(HALO_GROUP_ID, DataType::UInt64, false)));
    }
    fields.push(Arc::new(Field::new(HALO_CHUNK_ID, DataType::UInt64, false)));
    Arc::new(Schema::new_with_metadata(fields, input.metadata().clone()))
}

fn ascending(expr: Arc<dyn PhysicalExpr>) -> PhysicalSortExpr {
    PhysicalSortExpr {
        expr,
        options: SortOptions::new(false, false),
    }
}

/// Splits one ordered input into virtual partitions with disjoint cores and up
/// to `max_match_rows - 1` following rows of right halo.
///
/// The operator tags each row with a private chunk key. Downstream matching
/// must restrict candidate starts to the core; halo rows only complete bounded
/// matches that start there.
#[derive(Debug)]
pub(crate) struct HaloChunkExec {
    input: Arc<dyn ExecutionPlan>,
    required_input_ordering: Option<LexOrdering>,
    row_ordering: Option<LexOrdering>,
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    schema: SchemaRef,
    core_rows: usize,
    halo_rows: usize,
    metrics: ExecutionPlanMetricsSet,
    cache: Arc<PlanProperties>,
}

impl HaloChunkExec {
    pub(crate) fn try_new(
        input: Arc<dyn ExecutionPlan>,
        required_input_ordering: Option<LexOrdering>,
        row_ordering: Option<LexOrdering>,
        partition_by: Vec<Arc<dyn PhysicalExpr>>,
        core_rows: usize,
        max_match_rows: usize,
    ) -> Result<Self> {
        if core_rows == 0 || max_match_rows == 0 {
            return internal_err!(
                "MATCH_RECOGNIZE halo partition sizes must be positive"
            );
        }
        core_rows.checked_add(max_match_rows - 1).ok_or_else(|| {
            DataFusionError::ResourcesExhausted(
                "MATCH_RECOGNIZE halo partition extent exceeds usize".to_string(),
            )
        })?;

        let input_schema = input.schema();
        for expr in &partition_by {
            expr.data_type(input_schema.as_ref())?;
        }
        for sort_expr in required_input_ordering
            .iter()
            .flat_map(|ordering| ordering.iter())
            .chain(row_ordering.iter().flat_map(|ordering| ordering.iter()))
        {
            sort_expr.expr.data_type(input_schema.as_ref())?;
        }

        let keyed = !partition_by.is_empty();
        let schema = private_schema(&input.schema(), keyed);
        let private_index = input.schema().fields().len();
        let chunk_index = private_index + usize::from(keyed);
        let mut output_sort_exprs = Vec::with_capacity(
            2 + row_ordering.as_ref().map_or(0, |ordering| ordering.len()),
        );
        if keyed {
            output_sort_exprs.push(ascending(Arc::new(Column::new(
                HALO_GROUP_ID,
                private_index,
            ))));
        }
        output_sort_exprs
            .push(ascending(Arc::new(Column::new(HALO_CHUNK_ID, chunk_index))));
        if let Some(ordering) = &row_ordering {
            output_sort_exprs.extend(ordering.iter().cloned());
        }
        let output_ordering = LexOrdering::new(output_sort_exprs)
            .expect("the private chunk key makes halo ordering nonempty");
        let equivalence = EquivalenceProperties::new_with_orderings(
            Arc::clone(&schema),
            [output_ordering.clone()],
        );
        let cache = Arc::new(PlanProperties::new(
            equivalence,
            Partitioning::UnknownPartitioning(1),
            input.pipeline_behavior(),
            input.boundedness(),
        ));
        Ok(Self {
            input,
            required_input_ordering,
            row_ordering,
            partition_by,
            schema,
            core_rows,
            halo_rows: max_match_rows - 1,
            metrics: ExecutionPlanMetricsSet::new(),
            cache,
        })
    }

    pub(super) fn chunk_column_index(&self) -> usize {
        self.schema.fields().len() - 1
    }

    pub(super) fn group_column_index(&self) -> Option<usize> {
        (!self.partition_by.is_empty()).then(|| self.schema.fields().len() - 2)
    }

    pub(super) fn schema_without_chunk(&self) -> SchemaRef {
        let fields = self.schema.fields()[..self.schema.fields().len() - 1].to_vec();
        Arc::new(Schema::new_with_metadata(
            fields,
            self.schema.metadata().clone(),
        ))
    }

    #[cfg(feature = "proto")]
    pub(crate) fn required_input_ordering_ref(&self) -> Option<&LexOrdering> {
        self.required_input_ordering.as_ref()
    }

    #[cfg(feature = "proto")]
    pub(crate) fn row_ordering(&self) -> Option<&LexOrdering> {
        self.row_ordering.as_ref()
    }

    #[cfg(feature = "proto")]
    pub(crate) fn partition_by(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.partition_by
    }

    #[cfg(feature = "proto")]
    pub(crate) const fn core_rows(&self) -> usize {
        self.core_rows
    }

    #[cfg(feature = "proto")]
    pub(crate) const fn max_match_rows(&self) -> usize {
        self.halo_rows + 1
    }
}

impl DisplayAs for HaloChunkExec {
    fn fmt_as(
        &self,
        _t: DisplayFormatType,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        write!(
            f,
            "HaloChunkExec: core_rows={}, halo_rows={}",
            self.core_rows, self.halo_rows
        )
    }
}

impl ExecutionPlan for HaloChunkExec {
    fn name(&self) -> &'static str {
        "HaloChunkExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        let partition_by = self.partition_by.iter();
        let ordering = self
            .required_input_ordering
            .iter()
            .flat_map(|ordering| ordering.iter().map(|sort_expr| &sort_expr.expr));
        let row_ordering = self
            .row_ordering
            .iter()
            .flat_map(|ordering| ordering.iter().map(|sort_expr| &sort_expr.expr));
        datafusion::physical_plan::apply_expression_roots(
            partition_by.chain(ordering).chain(row_ordering),
            f,
        )
    }

    fn replace_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return internal_err!(
                "HaloChunkExec expected one child, got {}",
                children.len()
            );
        }
        Ok(Arc::new(Self::try_new(
            children.swap_remove(0),
            self.required_input_ordering.clone(),
            self.row_ordering.clone(),
            self.partition_by.clone(),
            self.core_rows,
            self.halo_rows + 1,
        )?))
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        InputDistributionRequirements::new(vec![
            datafusion::physical_plan::Distribution::SinglePartition,
        ])
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        vec![
            self.required_input_ordering
                .clone()
                .map(OrderingRequirements::from),
        ]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        if self.halo_rows == 0 {
            CardinalityEffect::Equal
        } else {
            CardinalityEffect::GreaterEqual
        }
    }

    fn child_stats_requests(&self, _partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(None)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        let [child] = input_stats else {
            return internal_err!(
                "HaloChunkExec expected statistics for 1 child, got {}",
                input_stats.len()
            );
        };
        let duplicated_possible = self.halo_rows > 0
            && !matches!(child.num_rows, Precision::Exact(rows) if rows <= self.core_rows);
        let num_rows = match child.num_rows {
            Precision::Exact(rows) if !duplicated_possible => Precision::Exact(rows),
            Precision::Exact(rows) | Precision::Inexact(rows) => {
                let extra_chunks = rows.saturating_sub(1) / self.core_rows;
                Precision::Inexact(
                    rows.saturating_add(extra_chunks.saturating_mul(self.halo_rows)),
                )
            }
            Precision::Absent => Precision::Absent,
        };
        let input_cols = self.input.schema().fields().len();
        let mut column_statistics = if child.column_statistics.len() == input_cols {
            child
                .column_statistics
                .iter()
                .map(|col| {
                    if duplicated_possible {
                        ColumnStatistics {
                            null_count: if matches!(col.null_count, Precision::Exact(0)) {
                                Precision::Exact(0)
                            } else {
                                Precision::Absent
                            },
                            max_value: col.max_value.clone(),
                            min_value: col.min_value.clone(),
                            distinct_count: col.distinct_count,
                            ..ColumnStatistics::new_unknown()
                        }
                    } else {
                        col.clone()
                    }
                })
                .collect()
        } else {
            vec![ColumnStatistics::new_unknown(); input_cols]
        };
        let private_cols = 1 + usize::from(!self.partition_by.is_empty());
        column_statistics.resize_with(
            column_statistics.len() + private_cols,
            ColumnStatistics::new_unknown,
        );
        Ok(Arc::new(Statistics {
            num_rows,
            total_byte_size: Precision::Absent,
            column_statistics,
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!(
                "HaloChunkExec has one output partition, requested {partition}"
            );
        }
        let baseline = BaselineMetrics::new(&self.metrics, partition);
        let memory = MemoryConsumer::new(format!("MatchHaloChunk[{partition}]"))
            .register(&context.runtime_env().memory_pool);
        let input_memory = HaloInputMemory::shared(&memory);
        Ok(Box::pin(HaloChunkStream {
            input: self.input.execute(0, context)?,
            output_schema: Arc::clone(&self.schema),
            partition_by: self.partition_by.clone(),
            core_rows: self.core_rows,
            halo_rows: self.halo_rows,
            buffered: VecDeque::new(),
            buffered_rows: 0,
            pending: VecDeque::new(),
            output_group: None,
            next_chunk: 0,
            last_input: None,
            input_complete: false,
            input_memory,
            memory,
            baseline,
            chunks: MetricBuilder::new(&self.metrics).counter("halo_chunks", partition),
            owned_rows: MetricBuilder::new(&self.metrics)
                .counter("halo_core_rows", partition),
            duplicated_rows: MetricBuilder::new(&self.metrics)
                .counter("halo_duplicated_rows", partition),
        }))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto::protobuf::PhysicalPlanNode>> {
        crate::proto::halo::encode_halo_chunk_exec(self, ctx).map(Some)
    }
}

struct HaloInputMemory {
    arrays: RecordBatchMemoryTracker,
    reservation: MemoryReservation,
}

impl HaloInputMemory {
    fn shared(memory: &MemoryReservation) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self {
            arrays: RecordBatchMemoryTracker::new(),
            reservation: memory.new_empty(),
        }))
    }
}

fn count_input_arrays(
    tracker: &mut RecordBatchMemoryTracker,
    batch: &RecordBatch,
    partition_keys: &[ArrayRef],
) {
    tracker.count_batch_with_array_overhead(batch);
    for key in partition_keys {
        tracker.count_array(key.as_ref());
    }
}

struct BufferedBatchOwner {
    batch: RecordBatch,
    partition_keys: Vec<ArrayRef>,
    input_memory: Arc<Mutex<HaloInputMemory>>,
}

impl Drop for BufferedBatchOwner {
    fn drop(&mut self) {
        // Buffered runs, pending output, and the last key can all retain this
        // owner. Release its arrays only after the last reference is gone.
        let mut memory = self.input_memory.lock();
        let mut released = memory.arrays.uncount_batch_with_array_overhead(&self.batch);
        for key in &self.partition_keys {
            released += memory.arrays.uncount_array(key.as_ref());
        }
        if released != 0 {
            memory.reservation.shrink(released);
        }
    }
}

struct BufferedBatch {
    owner: Arc<BufferedBatchOwner>,
    offset: usize,
    rows: usize,
    group: u64,
}

struct PendingBatch {
    batch: RecordBatch,
    /// Keeps aliased input buffers covered by their original reservation.
    _input_owner: Arc<BufferedBatchOwner>,
    _reservation: MemoryReservation,
}

struct HaloChunkStream {
    input: SendableRecordBatchStream,
    output_schema: SchemaRef,
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    core_rows: usize,
    halo_rows: usize,
    buffered: VecDeque<BufferedBatch>,
    buffered_rows: usize,
    pending: VecDeque<PendingBatch>,
    output_group: Option<u64>,
    next_chunk: usize,
    last_input: Option<(Arc<BufferedBatchOwner>, u64)>,
    input_complete: bool,
    input_memory: Arc<Mutex<HaloInputMemory>>,
    /// Reservation template used to allocate per-batch output reservations.
    memory: MemoryReservation,
    baseline: BaselineMetrics,
    chunks: Count,
    owned_rows: Count,
    duplicated_rows: Count,
}

impl HaloChunkStream {
    fn can_prepare(&self) -> Result<bool> {
        let Some(front) = self.buffered.front() else {
            return Ok(false);
        };
        if self.input_complete
            || self
                .buffered
                .back()
                .is_some_and(|back| back.group != front.group)
        {
            return Ok(true);
        }
        let complete_extent =
            self.core_rows.checked_add(self.halo_rows).ok_or_else(|| {
                DataFusionError::ResourcesExhausted(
                    "MATCH_RECOGNIZE halo partition extent exceeds usize".to_string(),
                )
            })?;
        Ok(self.buffered_rows >= complete_extent)
    }

    fn push_input(&mut self, batch: RecordBatch) -> Result<()> {
        debug_assert!(self.pending.is_empty(), "pending output is drained first");
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let buffered_rows = self
            .buffered_rows
            .checked_add(batch.num_rows())
            .ok_or_else(|| {
                DataFusionError::ResourcesExhausted(
                    "MATCH_RECOGNIZE halo buffered-row count exceeds usize".to_string(),
                )
            })?;
        let partition_keys =
            datafusion::physical_expr_common::utils::evaluate_expressions_to_arrays(
                &self.partition_by,
                &batch,
            )?;
        let group_count_overflow = || {
            DataFusionError::ResourcesExhausted(
                "MATCH_RECOGNIZE halo group count exceeds UInt64".to_string(),
            )
        };
        let first_group = if let Some((previous, group)) = &self.last_input {
            let previous_row = previous.batch.num_rows() - 1;
            let mut same_partition =
                previous.partition_keys.len() == partition_keys.len();
            if same_partition {
                for (left, right) in previous.partition_keys.iter().zip(&partition_keys) {
                    if !same_partition_rows(left, previous_row, right, 0)? {
                        same_partition = false;
                        break;
                    }
                }
            }
            if same_partition {
                *group
            } else {
                group.checked_add(1).ok_or_else(group_count_overflow)?
            }
        } else {
            0
        };
        // The boundary comparison is complete. Buffered runs still retain
        // their owners, but a fully emitted batch can release its charge.
        self.last_input = None;
        let sort_columns = partition_keys
            .iter()
            .map(|values| SortColumn {
                values: Arc::clone(values),
                options: None,
            })
            .collect::<Vec<_>>();
        let ranges = evaluate_partition_ranges(batch.num_rows(), &sort_columns)?;
        // Validate all group IDs before admitting the batch to the queue.
        let last_group = u64::try_from(ranges.len().saturating_sub(1))
            .ok()
            .and_then(|additional_groups| first_group.checked_add(additional_groups))
            .ok_or_else(group_count_overflow)?;

        let mut input_memory = self.input_memory.lock();
        count_input_arrays(&mut input_memory.arrays, &batch, &partition_keys);
        let retained_bytes = input_memory.arrays.memory_usage();
        if let Err(error) = input_memory.reservation.try_resize(retained_bytes) {
            // Uncounting a rejected alias could leave its larger capacity in
            // the tracker until the last live alias drops. Rebuild using only
            // the accepted owners and release any excess reservation.
            let arrays = self.recount_input_arrays();
            // Those owners were covered before attempting admission, so the
            // rebuilt accounting can only release bytes.
            let released = input_memory.reservation.size() - arrays.memory_usage();
            input_memory.arrays = arrays;
            if released != 0 {
                input_memory.reservation.shrink(released);
            }
            return Err(error);
        }
        drop(input_memory);

        let owner = Arc::new(BufferedBatchOwner {
            batch,
            partition_keys,
            input_memory: Arc::clone(&self.input_memory),
        });
        self.buffered.reserve(ranges.len());
        for (range, group) in ranges.into_iter().zip(first_group..=last_group) {
            self.buffered.push_back(BufferedBatch {
                owner: Arc::clone(&owner),
                offset: range.start,
                rows: range.len(),
                group,
            });
        }
        self.last_input = (!self.partition_by.is_empty()).then_some((owner, last_group));
        self.buffered_rows = buffered_rows;
        Ok(())
    }

    fn recount_input_arrays(&self) -> RecordBatchMemoryTracker {
        let mut arrays = RecordBatchMemoryTracker::new();
        let mut previous = None;
        // Pending output is drained and the previous key reference is cleared
        // before admission. Runs from each accepted batch are contiguous.
        for buffered in &self.buffered {
            let owner = &buffered.owner;
            if previous.is_none_or(|previous| !Arc::ptr_eq(previous, owner)) {
                count_input_arrays(&mut arrays, &owner.batch, &owner.partition_keys);
                previous = Some(owner);
            }
        }
        arrays
    }

    fn prepare_chunk(&mut self) -> Result<()> {
        let group_id = self
            .buffered
            .front()
            .expect("chunk preparation requires buffered rows")
            .group;
        let extent = self.core_rows.checked_add(self.halo_rows).ok_or_else(|| {
            DataFusionError::ResourcesExhausted(
                "MATCH_RECOGNIZE halo partition extent exceeds usize".to_string(),
            )
        })?;
        let mut read_rows = 0usize;
        let mut contributing_runs = 0usize;
        for buffered in self
            .buffered
            .iter()
            .take_while(|buffered| buffered.group == group_id)
        {
            contributing_runs += 1;
            read_rows = read_rows
                .checked_add(buffered.rows)
                .ok_or_else(input_memory_overflow)?
                .min(extent);
            if read_rows == extent {
                break;
            }
        }
        if self.output_group != Some(group_id) {
            if self.output_group.is_some_and(|current| group_id <= current) {
                return internal_err!(
                    "MATCH_RECOGNIZE halo groups are not strictly ordered"
                );
            }
            self.output_group = Some(group_id);
            self.next_chunk = 0;
        }
        let core_rows = self.core_rows.min(read_rows);
        let chunk_id = u64::try_from(self.next_chunk).map_err(|_| {
            DataFusionError::ResourcesExhausted(
                "MATCH_RECOGNIZE halo chunk index exceeds UInt64".to_string(),
            )
        })?;
        let next_chunk = self.next_chunk.checked_add(1).ok_or_else(|| {
            DataFusionError::ResourcesExhausted(
                "MATCH_RECOGNIZE halo chunk count exceeds usize".to_string(),
            )
        })?;
        let mut remaining = read_rows;
        self.pending.reserve(contributing_runs);
        let keyed = !self.partition_by.is_empty();
        let id_bytes_per_row = (1 + usize::from(keyed)) * size_of::<u64>();
        let column_count = self.output_schema.fields().len();
        for buffered in self.buffered.iter().take(contributing_runs) {
            let take = remaining.min(buffered.rows);
            let id_bytes = take
                .checked_mul(id_bytes_per_row)
                .ok_or_else(input_memory_overflow)?;
            let batch_reservation = self.memory.new_empty();
            batch_reservation.try_grow(id_bytes)?;
            let mut columns = Vec::with_capacity(column_count);
            columns.extend(
                buffered
                    .owner
                    .batch
                    .columns()
                    .iter()
                    .map(|col| col.slice(buffered.offset, take)),
            );
            if keyed {
                columns
                    .push(Arc::new(UInt64Array::from_value(group_id, take)) as ArrayRef);
            }
            columns.push(Arc::new(UInt64Array::from_value(chunk_id, take)) as ArrayRef);
            let batch = RecordBatch::try_new(Arc::clone(&self.output_schema), columns)?;
            self.pending.push_back(PendingBatch {
                batch,
                _input_owner: Arc::clone(&buffered.owner),
                _reservation: batch_reservation,
            });
            remaining -= take;
        }
        if remaining != 0 {
            return internal_err!(
                "MATCH_RECOGNIZE halo chunk preparation lost {remaining} rows"
            );
        }

        self.consume_core(core_rows);
        self.next_chunk = next_chunk;
        self.chunks.add(1);
        self.owned_rows.add(core_rows);
        self.duplicated_rows.add(read_rows - core_rows);
        Ok(())
    }

    fn consume_core(&mut self, mut rows: usize) {
        self.buffered_rows -= rows;
        while rows != 0 {
            let front_rows = self
                .buffered
                .front()
                .expect("positive buffered row count has a batch")
                .rows;
            if rows >= front_rows {
                rows -= front_rows;
                drop(self.buffered.pop_front().expect("front was inspected"));
            } else {
                let front = self.buffered.front_mut().expect("front was inspected");
                front.offset += rows;
                front.rows -= rows;
                rows = 0;
            }
        }
    }

    fn finish(&mut self) {
        self.input_complete = true;
        self.buffered = VecDeque::new();
        self.buffered_rows = 0;
        self.pending = VecDeque::new();
        self.last_input = None;
    }

    fn poll_next_inner(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<RecordBatch>>> {
        let mut child_polls = 0;
        loop {
            if let Some(pending) = self.pending.pop_front() {
                return Poll::Ready(Some(Ok(pending.batch)));
            }
            match self.can_prepare() {
                Ok(true) => {
                    let elapsed_compute = self.baseline.elapsed_compute().clone();
                    let result = {
                        let _timer = elapsed_compute.timer();
                        self.prepare_chunk()
                    };
                    if let Err(error) = result {
                        self.finish();
                        return Poll::Ready(Some(Err(error)));
                    }
                    continue;
                }
                Ok(false) => {}
                Err(error) => {
                    self.finish();
                    return Poll::Ready(Some(Err(error)));
                }
            }
            if self.input_complete {
                self.finish();
                return Poll::Ready(None);
            }
            if child_polls >= MAX_CHILD_POLLS_PER_POLL {
                cx.waker().wake_by_ref();
                return Poll::Pending;
            }
            match self.input.poll_next_unpin(cx) {
                Poll::Ready(Some(Ok(batch))) => {
                    child_polls += 1;
                    if let Err(error) = self.push_input(batch) {
                        self.finish();
                        return Poll::Ready(Some(Err(error)));
                    }
                }
                Poll::Ready(Some(Err(error))) => {
                    self.finish();
                    return Poll::Ready(Some(Err(error)));
                }
                Poll::Ready(None) => {
                    self.last_input = None;
                    self.input_complete = true;
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

fn input_memory_overflow() -> DataFusionError {
    DataFusionError::ResourcesExhausted(
        "MATCH_RECOGNIZE halo input memory exceeds usize".to_string(),
    )
}

impl Stream for HaloChunkStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let poll = self.poll_next_inner(cx);
        self.baseline.record_poll(poll)
    }
}

impl RecordBatchStream for HaloChunkStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.output_schema)
    }
}

/// Removes private Halo keys after ordered merge and, when `MATCH_NUMBER` is
/// present, offsets chunk-local numbers within each logical partition.
#[derive(Debug)]
pub(crate) struct HaloFinalizeExec {
    input: Arc<dyn ExecutionPlan>,
    schema: SchemaRef,
    group_column: Option<usize>,
    chunk_column: usize,
    match_number_column: Option<usize>,
    input_ordering: LexOrdering,
    metrics: ExecutionPlanMetricsSet,
    cache: Arc<PlanProperties>,
}

impl HaloFinalizeExec {
    pub(crate) fn try_new(
        input: Arc<dyn ExecutionPlan>,
        schema: SchemaRef,
        group_column: Option<usize>,
        chunk_column: usize,
        match_number_column: Option<usize>,
    ) -> Result<Self> {
        let input_schema = input.schema();
        let private_columns = 1 + usize::from(group_column.is_some());
        if input_schema.fields().len() != schema.fields().len() + private_columns
            || group_column.is_some_and(|index| index >= input_schema.fields().len())
            || chunk_column >= input_schema.fields().len()
            || group_column == Some(chunk_column)
            || match_number_column.is_some_and(|index| {
                index >= input_schema.fields().len()
                    || index == chunk_column
                    || Some(index) == group_column
            })
        {
            return internal_err!(
                "MATCH_RECOGNIZE halo finalizer schema is inconsistent"
            );
        }
        let mut ordering = Vec::with_capacity(private_columns);
        let mut drop_columns = Vec::with_capacity(private_columns);
        if let Some(group_column) = group_column {
            ordering.push(ascending(Arc::new(Column::new(
                HALO_GROUP_ID,
                group_column,
            ))));
            drop_columns.push(group_column);
        }
        ordering.push(ascending(Arc::new(Column::new(
            HALO_CHUNK_ID,
            chunk_column,
        ))));
        drop_columns.push(chunk_column);
        drop_columns.sort_unstable();
        validate_finalize_column_types(
            input_schema.as_ref(),
            schema.as_ref(),
            group_column,
            chunk_column,
            match_number_column,
            &drop_columns,
        )?;
        let cache = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            Partitioning::UnknownPartitioning(1),
            input.pipeline_behavior(),
            input.boundedness(),
        ));
        let input_ordering = LexOrdering::new(ordering)
            .expect("halo finalizer key makes the ordering nonempty");
        Ok(Self {
            input,
            schema,
            group_column,
            chunk_column,
            match_number_column,
            input_ordering,
            metrics: ExecutionPlanMetricsSet::new(),
            cache,
        })
    }

    #[cfg(feature = "proto")]
    pub(crate) const fn group_column(&self) -> Option<usize> {
        self.group_column
    }

    #[cfg(feature = "proto")]
    pub(crate) const fn chunk_column(&self) -> usize {
        self.chunk_column
    }

    #[cfg(feature = "proto")]
    pub(crate) const fn match_number_column(&self) -> Option<usize> {
        self.match_number_column
    }
}

impl DisplayAs for HaloFinalizeExec {
    fn fmt_as(
        &self,
        _t: DisplayFormatType,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        write!(
            f,
            "HaloFinalizeExec: renumber_match_number={}",
            self.match_number_column.is_some()
        )
    }
}

impl ExecutionPlan for HaloFinalizeExec {
    fn name(&self) -> &'static str {
        "HaloFinalizeExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        datafusion::physical_plan::apply_expression_roots(
            self.input_ordering.iter().map(|sort_expr| &sort_expr.expr),
            f,
        )
    }

    fn replace_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return internal_err!(
                "HaloFinalizeExec expected one child, got {}",
                children.len()
            );
        }
        Ok(Arc::new(Self::try_new(
            children.swap_remove(0),
            Arc::clone(&self.schema),
            self.group_column,
            self.chunk_column,
            self.match_number_column,
        )?))
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        InputDistributionRequirements::new(vec![
            datafusion::physical_plan::Distribution::SinglePartition,
        ])
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        vec![Some(OrderingRequirements::from(
            self.input_ordering.clone(),
        ))]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }

    fn child_stats_requests(&self, _partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(None)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        let [child] = input_stats else {
            return internal_err!(
                "HaloFinalizeExec expected statistics for 1 child, got {}",
                input_stats.len()
            );
        };
        let column_statistics =
            if child.column_statistics.len() == self.input.schema().fields().len() {
                let mut cols = child.column_statistics.clone();
                if let Some(mn_col) = self.match_number_column {
                    let null_count = cols[mn_col].null_count;
                    cols[mn_col] = ColumnStatistics {
                        null_count,
                        ..ColumnStatistics::new_unknown()
                    };
                }
                if let Some(group_column) = self.group_column {
                    let high = group_column.max(self.chunk_column);
                    let low = group_column.min(self.chunk_column);
                    cols.remove(high);
                    cols.remove(low);
                } else {
                    cols.remove(self.chunk_column);
                }
                cols
            } else {
                vec![ColumnStatistics::new_unknown(); self.schema.fields().len()]
            };
        Ok(Arc::new(Statistics {
            num_rows: child.num_rows,
            total_byte_size: Precision::Absent,
            column_statistics,
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!(
                "HaloFinalizeExec has one output partition, requested {partition}"
            );
        }
        Ok(Box::pin(HaloFinalizeStream {
            input: self.input.execute(0, context)?,
            schema: Arc::clone(&self.schema),
            group_column: self.group_column,
            chunk_column: self.chunk_column,
            match_number_column: self.match_number_column,
            current_group: None,
            current_chunk: None,
            completed_match_count: 0,
            current_chunk_match_count: 0,
            baseline: BaselineMetrics::new(&self.metrics, partition),
        }))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto::protobuf::PhysicalPlanNode>> {
        crate::proto::halo::encode_halo_finalize_exec(self, ctx).map(Some)
    }
}

struct HaloFinalizeStream {
    input: SendableRecordBatchStream,
    schema: SchemaRef,
    group_column: Option<usize>,
    chunk_column: usize,
    match_number_column: Option<usize>,
    current_group: Option<u64>,
    current_chunk: Option<u64>,
    completed_match_count: u64,
    current_chunk_match_count: u64,
    baseline: BaselineMetrics,
}

impl HaloFinalizeStream {
    fn finalize_batch(&mut self, batch: RecordBatch) -> Result<RecordBatch> {
        let num_rows = batch.num_rows();
        let groups = self
            .group_column
            .map(|group_column| {
                batch
                    .column(group_column)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .ok_or_else(|| {
                        DataFusionError::Internal(
                            "MATCH_RECOGNIZE halo group output is not UInt64".to_string(),
                        )
                    })
            })
            .transpose()?;
        let chunks = batch
            .column(self.chunk_column)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                DataFusionError::Internal(
                    "MATCH_RECOGNIZE halo chunk output is not UInt64".to_string(),
                )
            })?;
        if groups.is_some_and(|groups| groups.null_count() != 0)
            || chunks.null_count() != 0
        {
            return internal_err!(
                "MATCH_RECOGNIZE halo group or chunk output contains nulls"
            );
        }

        let mut columns = batch.columns().to_vec();
        let local = self
            .match_number_column
            .map(|match_number_column| {
                batch
                    .column(match_number_column)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| {
                        DataFusionError::Internal(
                            "MATCH_RECOGNIZE halo MATCH_NUMBER output is not Int64"
                                .to_string(),
                        )
                    })
            })
            .transpose()?;
        if let Some(local) = local {
            let mut global = Vec::new();
            global.try_reserve(num_rows).map_err(|error| {
                DataFusionError::ResourcesExhausted(format!(
                    "MATCH_RECOGNIZE halo match-number allocation failed: {error}"
                ))
            })?;
            for row in 0..num_rows {
                let group = groups.map_or(0, |groups| groups.value(row));
                let chunk = chunks.value(row);
                if self.current_group != Some(group) {
                    if self.current_group.is_some_and(|current| group <= current) {
                        return internal_err!(
                            "MATCH_RECOGNIZE halo groups are not strictly ordered"
                        );
                    }
                    self.current_group = Some(group);
                    self.current_chunk = None;
                    self.completed_match_count = 0;
                    self.current_chunk_match_count = 0;
                }
                if self.current_chunk != Some(chunk) {
                    if self.current_chunk.is_some_and(|current| chunk <= current) {
                        return internal_err!(
                            "MATCH_RECOGNIZE halo chunks are not strictly ordered"
                        );
                    }
                    self.completed_match_count = self
                        .completed_match_count
                        .checked_add(self.current_chunk_match_count)
                        .ok_or_else(|| {
                            DataFusionError::ResourcesExhausted(
                                "MATCH_RECOGNIZE halo match count exceeds UInt64"
                                    .to_string(),
                            )
                        })?;
                    self.current_chunk = Some(chunk);
                    self.current_chunk_match_count = 0;
                }
                if local.is_null(row) || local.value(row) <= 0 {
                    return internal_err!(
                        "MATCH_RECOGNIZE halo local MATCH_NUMBER is null or non-positive"
                    );
                }
                let local_number = local.value(row).cast_unsigned();
                self.current_chunk_match_count =
                    self.current_chunk_match_count.max(local_number);
                let global_number = self
                    .completed_match_count
                    .checked_add(local_number)
                    .and_then(|value| i64::try_from(value).ok())
                    .ok_or_else(|| {
                        DataFusionError::ResourcesExhausted(
                            "MATCH_RECOGNIZE halo MATCH_NUMBER exceeds Int64".to_string(),
                        )
                    })?;
                global.push(global_number);
            }
            let match_number_column = self
                .match_number_column
                .expect("local MATCH_NUMBER has an output column");
            columns[match_number_column] = Arc::new(Int64Array::from(global));
        }
        if let Some(group_column) = self.group_column {
            let high = group_column.max(self.chunk_column);
            let low = group_column.min(self.chunk_column);
            columns.remove(high);
            columns.remove(low);
        } else {
            columns.remove(self.chunk_column);
        }
        Ok(RecordBatch::try_new_with_options(
            Arc::clone(&self.schema),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(num_rows)),
        )?)
    }
}

fn validate_finalize_column_types(
    input_schema: &Schema,
    output_schema: &Schema,
    group_column: Option<usize>,
    chunk_column: usize,
    match_number_column: Option<usize>,
    drop_columns: &[usize],
) -> Result<()> {
    if group_column
        .is_some_and(|idx| input_schema.field(idx).data_type() != &DataType::UInt64)
        || input_schema.field(chunk_column).data_type() != &DataType::UInt64
        || match_number_column
            .is_some_and(|idx| input_schema.field(idx).data_type() != &DataType::Int64)
    {
        return internal_err!(
            "MATCH_RECOGNIZE halo finalizer metadata column types are inconsistent"
        );
    }
    let mut out_idx = 0;
    for (in_idx, in_field) in input_schema.fields().iter().enumerate() {
        if drop_columns.binary_search(&in_idx).is_ok() {
            continue;
        }
        let Some(out_field) = output_schema.fields().get(out_idx) else {
            return internal_err!(
                "MATCH_RECOGNIZE halo finalizer schema is inconsistent"
            );
        };
        if in_field.data_type() != out_field.data_type() {
            return internal_err!(
                "MATCH_RECOGNIZE halo finalizer output column {out_idx} type {} does not match input column {in_idx} type {}",
                out_field.data_type(),
                in_field.data_type()
            );
        }
        out_idx += 1;
    }
    Ok(())
}

impl Stream for HaloFinalizeStream {
    type Item = Result<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let poll = match self.input.poll_next_unpin(cx) {
            Poll::Ready(Some(Ok(batch))) => {
                let elapsed_compute = self.baseline.elapsed_compute().clone();
                let result = {
                    let _timer = elapsed_compute.timer();
                    self.finalize_batch(batch)
                };
                Poll::Ready(Some(result))
            }
            other => other,
        };
        self.baseline.record_poll(poll)
    }
}

impl RecordBatchStream for HaloFinalizeStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::Int64Array;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryPool, UnboundedMemoryPool,
    };
    use datafusion::physical_plan::memory::MemoryStream;
    use futures::TryStreamExt;
    use std::collections::BTreeMap;

    #[test]
    fn halo_preserves_child_pipeline_behavior() -> Result<()> {
        use datafusion::physical_plan::empty::EmptyExec;
        use datafusion::physical_plan::execution_plan::EmissionType;
        use datafusion::physical_plan::sorts::sort::SortExec;

        let schema =
            Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let input: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&schema)));
        let ordering =
            LexOrdering::new([ascending(Arc::new(Column::new("id", 0)))]).unwrap();
        let sorted: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new(ordering, Arc::clone(&input)));
        for (child, expected) in [
            (input, EmissionType::Incremental),
            (sorted, EmissionType::Final),
        ] {
            assert_eq!(child.pipeline_behavior(), expected);
            let chunk: Arc<dyn ExecutionPlan> =
                Arc::new(HaloChunkExec::try_new(child, None, None, vec![], 1, 1)?);
            assert_eq!(chunk.pipeline_behavior(), expected);
            let finalized: Arc<dyn ExecutionPlan> = Arc::new(HaloFinalizeExec::try_new(
                chunk,
                Arc::clone(&schema),
                None,
                1,
                None,
            )?);
            assert_eq!(finalized.pipeline_behavior(), expected);
        }
        Ok(())
    }

    fn values_batch(schema: &SchemaRef, values: &[i64]) -> RecordBatch {
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![Arc::new(Int64Array::from(values.to_vec()))],
        )
        .unwrap()
    }

    fn test_memory() -> (MemoryReservation, Arc<UnboundedMemoryPool>) {
        let pool = Arc::new(UnboundedMemoryPool::default());
        let memory = MemoryConsumer::new("halo-test")
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        (memory, pool)
    }

    fn test_chunk_stream(
        input_schema: SchemaRef,
        input_batches: Vec<RecordBatch>,
        core_rows: usize,
        halo_rows: usize,
        memory: MemoryReservation,
    ) -> Result<HaloChunkStream> {
        test_chunk_stream_with_keys(
            input_schema,
            input_batches,
            vec![],
            core_rows,
            halo_rows,
            memory,
        )
    }

    fn test_chunk_stream_with_keys(
        input_schema: SchemaRef,
        input_batches: Vec<RecordBatch>,
        partition_by: Vec<Arc<dyn PhysicalExpr>>,
        core_rows: usize,
        halo_rows: usize,
        memory: MemoryReservation,
    ) -> Result<HaloChunkStream> {
        let output_schema = private_schema(&input_schema, !partition_by.is_empty());
        let metrics = ExecutionPlanMetricsSet::new();
        let input_memory = HaloInputMemory::shared(&memory);
        Ok(HaloChunkStream {
            input: Box::pin(MemoryStream::try_new(
                input_batches,
                Arc::clone(&input_schema),
                None,
            )?),
            output_schema,
            partition_by,
            core_rows,
            halo_rows,
            buffered: VecDeque::new(),
            buffered_rows: 0,
            pending: VecDeque::new(),
            output_group: None,
            next_chunk: 0,
            last_input: None,
            input_complete: false,
            input_memory,
            memory,
            baseline: BaselineMetrics::new(&metrics, 0),
            chunks: MetricBuilder::new(&metrics).counter("chunks", 0),
            owned_rows: MetricBuilder::new(&metrics).counter("owned", 0),
            duplicated_rows: MetricBuilder::new(&metrics).counter("duplicated", 0),
        })
    }

    #[test]
    fn empty_batches_yield_and_preserve_output_chunks() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::task::{Wake, Waker};

        struct WakeCount(AtomicUsize);
        impl Wake for WakeCount {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));
        let data = vec![
            values_batch(&schema, &[1, 2]),
            values_batch(&schema, &[3, 4]),
        ];
        let mut padded = vec![
            RecordBatch::new_empty(Arc::clone(&schema));
            MAX_CHILD_POLLS_PER_POLL + 2
        ];
        padded.extend_from_slice(&data);
        let (memory, _) = test_memory();
        let mut baseline =
            test_chunk_stream(Arc::clone(&schema), data, 2, 1, memory.new_empty())?;
        let mut stream = test_chunk_stream(schema, padded, 2, 1, memory)?;

        let wakes = Arc::new(WakeCount(AtomicUsize::new(0)));
        let waker = Waker::from(Arc::clone(&wakes));
        let mut cx = Context::from_waker(&waker);
        assert!(stream.poll_next_unpin(&mut cx).is_pending());
        assert!(wakes.0.load(Ordering::Relaxed) > 0);

        loop {
            let Poll::Ready(expected) = baseline.poll_next_unpin(&mut cx) else {
                panic!("short baseline input should be ready");
            };
            let Poll::Ready(actual) = stream.poll_next_unpin(&mut cx) else {
                panic!("remaining input should fit in one poll budget");
            };
            let expected = expected.transpose()?;
            assert_eq!(actual.transpose()?, expected);
            if expected.is_none() {
                return Ok(());
            }
        }
    }

    #[tokio::test]
    async fn chunks_misaligned_batches_with_exactly_one_owned_core() -> Result<()> {
        let input_schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));
        let input_batches = vec![
            values_batch(&input_schema, &[0, 1, 2]),
            values_batch(&input_schema, &[3, 4]),
            values_batch(&input_schema, &[5, 6, 7]),
        ];
        let (memory, pool) = test_memory();
        let stream = test_chunk_stream(input_schema, input_batches, 3, 2, memory)?;
        let batches = stream.try_collect::<Vec<_>>().await?;
        assert_eq!(pool.reserved(), 0);
        let mut chunks = vec![Vec::new(), Vec::new(), Vec::new()];
        for batch in batches {
            let values = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let chunk_ids = batch
                .column(1)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            for row in 0..batch.num_rows() {
                chunks[chunk_ids.value(row) as usize].push(values.value(row));
            }
        }
        assert_eq!(
            chunks,
            vec![vec![0, 1, 2, 3, 4], vec![3, 4, 5, 6, 7], vec![6, 7]]
        );
        Ok(())
    }

    fn keyed_batch(
        schema: &SchemaRef,
        keys: &[Option<i64>],
        values: &[i64],
    ) -> RecordBatch {
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(Int64Array::from(keys.to_vec())),
                Arc::new(Int64Array::from(values.to_vec())),
            ],
        )
        .unwrap()
    }

    #[tokio::test]
    async fn keyed_chunks_clip_halo_across_batches_and_nullable_groups() -> Result<()> {
        const CORE_ROWS: usize = 2;
        let input_schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, true),
            Field::new("value", DataType::Int64, false),
        ]));
        let input_batches = vec![
            keyed_batch(&input_schema, &[Some(1), Some(1), Some(1)], &[0, 1, 2]),
            keyed_batch(&input_schema, &[], &[]),
            keyed_batch(&input_schema, &[Some(1), None, None], &[3, 10, 11]),
            keyed_batch(
                &input_schema,
                &[None, Some(2), Some(2), Some(2)],
                &[12, 20, 21, 22],
            ),
        ];
        let partition_by = vec![Arc::new(Column::new("key", 0)) as Arc<dyn PhysicalExpr>];
        let (memory, pool) = test_memory();
        let stream = test_chunk_stream_with_keys(
            input_schema,
            input_batches,
            partition_by,
            CORE_ROWS,
            1,
            memory,
        )?;
        let batches = stream.try_collect::<Vec<_>>().await?;
        assert_eq!(pool.reserved(), 0);

        let mut chunks = BTreeMap::<(u64, Option<i64>, u64), Vec<i64>>::new();
        for batch in batches {
            let keys = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let values = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let groups = batch
                .column(2)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            let chunk_ids = batch
                .column(3)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            for row in 0..batch.num_rows() {
                let key = (!keys.is_null(row)).then(|| keys.value(row));
                chunks
                    .entry((groups.value(row), key, chunk_ids.value(row)))
                    .or_default()
                    .push(values.value(row));
            }
        }
        let transcript = chunks
            .iter()
            .map(|((group, key, chunk), rows)| {
                let key = key.map_or_else(|| "NULL".to_string(), |key| key.to_string());
                let (core, halo) = rows.split_at(rows.len().min(CORE_ROWS));
                format!(
                    "group {group} key={key} chunk {chunk}: core={core:?} halo={halo:?}"
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(
            transcript,
            "group 0 key=1 chunk 0: core=[0, 1] halo=[2]\n\
             group 0 key=1 chunk 1: core=[2, 3] halo=[]\n\
             group 1 key=NULL chunk 0: core=[10, 11] halo=[12]\n\
             group 1 key=NULL chunk 1: core=[12] halo=[]\n\
             group 2 key=2 chunk 0: core=[20, 21] halo=[22]\n\
             group 2 key=2 chunk 1: core=[22] halo=[]"
        );
        let owned = chunks
            .values()
            .flat_map(|rows| rows.iter().take(CORE_ROWS))
            .copied()
            .collect::<Vec<_>>();
        assert_eq!(
            owned,
            vec![0, 1, 2, 3, 10, 11, 12, 20, 21, 22],
            "each physical row belongs to exactly one two-row core"
        );
        Ok(())
    }

    #[tokio::test]
    async fn queued_batches_release_memory_on_abort_and_drop() -> Result<()> {
        let input_schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));

        for abort in [false, true] {
            let (memory, pool) = test_memory();
            let mut stream =
                test_chunk_stream(Arc::clone(&input_schema), vec![], 2, 2, memory)?;
            stream.push_input(values_batch(&input_schema, &[0, 1]))?;
            stream.push_input(values_batch(&input_schema, &[2, 3]))?;
            stream.prepare_chunk()?;

            assert_eq!(stream.memory.size(), 0);
            assert!(!stream.buffered.is_empty());
            assert_eq!(stream.pending.len(), 2);
            let reserved_with_pending = pool.reserved();
            assert!(reserved_with_pending > 0);

            if abort {
                stream.finish();
                assert!(stream.buffered.is_empty());
                assert!(stream.pending.is_empty());
            } else {
                let _emitted = stream
                    .try_next()
                    .await?
                    .expect("prepared halo output must be emitted");
                assert_eq!(stream.pending.len(), 1);
                assert!(pool.reserved() < reserved_with_pending);
                drop(stream);
            }
            assert_eq!(pool.reserved(), 0);
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::used_underscore_binding,
        reason = "This lifecycle test observes fields whose production purpose is to retain owners and memory leases"
    )]
    fn keyed_pending_slices_share_one_charged_input_owner() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, false),
            Field::new("value", DataType::Int64, false),
        ]));
        // Four logical groups suffice; spare native payload capacity makes even
        // one duplicate payload admission distinguishable from output metadata.
        let mut values = Vec::with_capacity(4096);
        values.extend([10, 20, 30, 40]);
        let values: ArrayRef = Arc::new(Int64Array::from(values));
        let source = Arc::downgrade(&values);
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![0, 1, 2, 3])), values],
        )?;
        let payload = batch.get_array_memory_size();
        let (memory, pool) = test_memory();
        let mut stream = test_chunk_stream_with_keys(
            schema,
            vec![],
            vec![Arc::new(Column::new("key", 0))],
            2,
            1,
            memory,
        )?;
        stream.push_input(batch)?;
        stream.input_complete = true;
        stream.last_input = None;
        while !stream.buffered.is_empty() {
            stream.prepare_chunk()?;
        }
        assert_eq!(stream.pending.len(), 4);
        let owner = &stream.pending.front().unwrap()._input_owner;
        let owner_weak = Arc::downgrade(owner);
        let owner_bytes = stream.input_memory.lock().reservation.size();
        assert!((payload..2 * payload).contains(&owner_bytes));
        assert!(
            stream
                .pending
                .iter()
                .all(|pending| Arc::ptr_eq(&pending._input_owner, owner))
        );
        let metadata = stream
            .pending
            .iter()
            .map(|pending| pending._reservation.size())
            .sum::<usize>();
        assert!(
            metadata < payload,
            "all pending metadata must cost less than one aliased payload"
        );
        let before = pool.reserved();
        let first = stream.pending.pop_front().unwrap();
        let first_bytes = first._reservation.size();
        drop(first);
        assert_eq!(pool.reserved(), before - first_bytes);
        assert!(source.upgrade().is_some());
        while stream.pending.len() > 1 {
            drop(stream.pending.pop_front());
        }
        let before = pool.reserved();
        let last = stream.pending.pop_front().unwrap();
        let last_bytes = last._reservation.size();
        drop(last);
        assert!(source.upgrade().is_none());
        assert!(owner_weak.upgrade().is_none());
        assert_eq!(pool.reserved(), before - last_bytes - owner_bytes);
        stream.finish();
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn unkeyed_halo_admits_shared_input_once_until_publication() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));
        let mut values = Vec::with_capacity(4096);
        values.extend([10, 20, 30]);
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(values))],
        )?;
        let payload = batch.get_array_memory_size();
        // A second charge for the buffer would exceed the pool's headroom.
        const HEADROOM: usize = 4096;
        assert!(payload > HEADROOM);
        let pool = Arc::new(GreedyMemoryPool::new(payload + HEADROOM));
        let memory = MemoryConsumer::new("bounded-halo-slice")
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let mut stream = test_chunk_stream(schema, vec![], 2, 1, memory)?;
        stream.push_input(batch.slice(0, 2))?;
        let first_owner = Arc::downgrade(&stream.buffered.front().unwrap().owner);
        assert!(!stream.can_prepare()?);
        stream.push_input(batch.slice(2, 1))?;
        let last_owner = Arc::downgrade(&stream.buffered.back().unwrap().owner);
        drop(batch);

        let first = stream.try_next().await?.unwrap();
        assert_eq!(first.num_rows(), 2);
        assert!(first_owner.upgrade().is_none());
        assert!(last_owner.upgrade().is_some());
        assert!(pool.reserved() >= payload);
        drop(first);

        let halo = stream.try_next().await?.unwrap();
        assert_eq!(halo.num_rows(), 1);
        drop(halo);
        stream.input_complete = true;
        stream.prepare_chunk()?;
        assert!(stream.buffered.is_empty());
        assert!(last_owner.upgrade().is_some());
        assert!(pool.reserved() >= payload);

        let last = stream.try_next().await?.unwrap();
        assert_eq!(last.num_rows(), 1);
        assert!(last_owner.upgrade().is_none());
        assert!(stream.try_next().await?.is_none());
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn keyed_halo_releases_published_input_before_next_admission() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, false),
            Field::new("value", DataType::Int64, false),
        ]));
        let input_batches = [(1, [10, 11]), (1, [20, 21]), (2, [30, 31])]
            .into_iter()
            .map(|(key, rows)| {
                let mut values = Vec::with_capacity(4096);
                values.extend(rows);
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(vec![key; rows.len()])),
                        Arc::new(Int64Array::from(values)),
                    ],
                )
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        // Allow for chunk bookkeeping while leaving room for only one payload.
        const HEADROOM: usize = 4096;
        let payload = input_batches[0].get_array_memory_size();
        assert!(payload > HEADROOM);
        let pool = Arc::new(GreedyMemoryPool::new(payload + HEADROOM));
        let memory = MemoryConsumer::new("bounded-keyed-halo")
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let stream = test_chunk_stream_with_keys(
            schema,
            input_batches,
            vec![Arc::new(Column::new("key", 0))],
            2,
            0,
            memory,
        )?;
        let batches = stream.try_collect::<Vec<_>>().await?;
        let expected = [([10, 11], 0, 0), ([20, 21], 0, 1), ([30, 31], 1, 0)];
        assert_eq!(batches.len(), expected.len());
        for (batch, (values, group, chunk)) in batches.iter().zip(expected) {
            let column = |index: usize| batch.column(index).as_any();
            let rows = column(1).downcast_ref::<Int64Array>().unwrap();
            let groups = column(2).downcast_ref::<UInt64Array>().unwrap();
            let chunks = column(3).downcast_ref::<UInt64Array>().unwrap();
            assert_eq!(rows.values().as_ref(), &values);
            assert_eq!(groups.values().as_ref(), &[group; 2]);
            assert_eq!(chunks.values().as_ref(), &[chunk; 2]);
        }
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn denied_halo_output_discards_partial_chunk_and_releases_memory() -> Result<()>
    {
        const ROWS: usize = 4096;
        const LIMIT: usize = 128 * 1024;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));
        let pool = Arc::new(GreedyMemoryPool::new(LIMIT));
        let memory = MemoryConsumer::new("bounded-halo-output")
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let blocker = memory.new_empty();
        let mut stream =
            test_chunk_stream(Arc::clone(&schema), vec![], ROWS + 1, 0, memory)?;
        stream.push_input(values_batch(&schema, &[0]))?;
        stream.push_input(values_batch(&schema, &vec![1; ROWS]))?;
        // Allow the first piece. The second piece's ID buffer alone exceeds the
        // remaining headroom.
        blocker.try_grow(LIMIT - pool.reserved() - 4096)?;
        let error = stream.try_next().await.unwrap_err();
        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        assert!(stream.pending.is_empty());
        assert_eq!(pool.reserved(), blocker.size());
        assert!(stream.try_next().await?.is_none());
        drop(blocker);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[test]
    fn failed_halo_admission_does_not_publish_the_batch() -> Result<()> {
        let input_schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));
        let mut values = Vec::with_capacity(4096);
        values.extend([0, 1, 2, 3]);
        let batch = RecordBatch::try_new(
            Arc::clone(&input_schema),
            vec![Arc::new(Int64Array::from(values))],
        )?;
        let pool = Arc::new(GreedyMemoryPool::new(4096));
        let memory = MemoryConsumer::new("bounded-halo-test")
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let mut stream =
            test_chunk_stream(Arc::clone(&input_schema), vec![], 2, 1, memory)?;

        stream.push_input(values_batch(&input_schema, &[10]))?;
        let reserved = pool.reserved();
        let error = stream
            .push_input(batch)
            .expect_err("bounded memory must reject the batch before publication");

        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(stream.buffered.len(), 1);
        assert_eq!(stream.buffered_rows, 1);
        let input_memory = stream.input_memory.lock();
        assert_eq!(
            input_memory.arrays.memory_usage(),
            input_memory.reservation.size()
        );
        drop(input_memory);
        assert_eq!(stream.memory.size(), 0);
        assert_eq!(pool.reserved(), reserved);
        stream.finish();
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    fn finalizer(
        input: Vec<RecordBatch>,
        schema: SchemaRef,
        group: Option<usize>,
        chunk: usize,
        number: Option<usize>,
    ) -> Result<HaloFinalizeStream> {
        let input_schema = input[0].schema();
        let metrics = ExecutionPlanMetricsSet::new();
        Ok(HaloFinalizeStream {
            input: Box::pin(MemoryStream::try_new(input, input_schema, None)?),
            schema,
            group_column: group,
            chunk_column: chunk,
            match_number_column: number,
            current_group: None,
            current_chunk: None,
            completed_match_count: 0,
            current_chunk_match_count: 0,
            baseline: BaselineMetrics::new(&metrics, 0),
        })
    }

    #[tokio::test]
    async fn finalizer_preserves_payload_and_numbers_across_chunk_and_group_boundaries()
    -> Result<()> {
        let output = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int64, false),
            Field::new("__mr_match_number", DataType::Int64, false),
        ]));
        for keyed in [false, true] {
            let (values, groups, chunks, local, expected, split) = if keyed {
                (
                    vec![10, 11, 20, 21, 30, 31, 32],
                    vec![0, 0, 0, 0, 1, 1, 1],
                    vec![0, 0, 2, 2, 0, 0, 1],
                    vec![1, 2, 1, 2, 1, 1, 1],
                    vec![1, 2, 3, 4, 1, 1, 2],
                    3,
                )
            } else {
                (
                    vec![10, 11, 12, 20, 21, 22],
                    vec![],
                    vec![0, 0, 0, 2, 2, 2],
                    vec![1, 1, 2, 1, 2, 2],
                    vec![1, 1, 2, 3, 4, 4],
                    4,
                )
            };
            let mut fields = vec![Field::new("value", DataType::Int64, false)];
            let mut columns: Vec<ArrayRef> =
                vec![Arc::new(Int64Array::from(values.clone()))];
            if keyed {
                fields.push(Field::new(HALO_GROUP_ID, DataType::UInt64, false));
                columns.push(Arc::new(UInt64Array::from(groups)));
            }
            fields.push(Field::new(HALO_CHUNK_ID, DataType::UInt64, false));
            fields.push(Field::new("__mr_match_number", DataType::Int64, false));
            columns.push(Arc::new(UInt64Array::from(chunks)));
            columns.push(Arc::new(Int64Array::from(local)));
            let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)?;
            // Both cases resume inside chunk 2 with two matches carried from chunk 0.
            let input = vec![
                batch.slice(0, split),
                batch.slice(split, batch.num_rows() - split),
            ];
            let stream = finalizer(
                input,
                Arc::clone(&output),
                keyed.then_some(1),
                1 + usize::from(keyed),
                Some(2 + usize::from(keyed)),
            )?;
            let batches = stream.try_collect::<Vec<_>>().await?;
            let mut actual = Vec::new();
            for batch in batches {
                assert_eq!(batch.schema(), output);
                let payload = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let numbers = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                actual.extend(
                    payload
                        .values()
                        .iter()
                        .copied()
                        .zip(numbers.values().iter().copied()),
                );
            }
            assert_eq!(actual, values.into_iter().zip(expected).collect::<Vec<_>>());
        }
        Ok(())
    }

    #[tokio::test]
    async fn finalizer_preserves_rows_without_visible_columns() -> Result<()> {
        let input_schema = Arc::new(Schema::new(vec![Field::new(
            HALO_CHUNK_ID,
            DataType::UInt64,
            false,
        )]));
        let input = vec![RecordBatch::try_new(
            Arc::clone(&input_schema),
            vec![Arc::new(UInt64Array::from(vec![0, 0, 1]))],
        )?];
        let stream = finalizer(input, Arc::new(Schema::empty()), None, 0, None)?;
        let batches = stream.try_collect::<Vec<_>>().await?;
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_columns(), 0);
        assert_eq!(batches[0].num_rows(), 3);
        Ok(())
    }

    #[test]
    fn halo_chunk_and_finalize_statistics_and_cardinality_contracts() -> Result<()> {
        use datafusion::common::ScalarValue;
        use datafusion::datasource::memory::MemorySourceConfig;
        use datafusion::datasource::source::DataSourceExec;
        use datafusion::physical_plan::empty::EmptyExec;
        use datafusion::physical_plan::statistics::StatisticsContext;

        let schema = Arc::new(Schema::new(vec![
            Field::new("p", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let p_col = || vec![Arc::new(Column::new("p", 0)) as Arc<dyn PhysicalExpr>];
        let chunk = HaloChunkExec::try_new(
            Arc::new(EmptyExec::new(Arc::clone(&schema))),
            None,
            None,
            p_col(),
            10,
            4,
        )?;
        assert!(matches!(
            chunk.cardinality_effect(),
            CardinalityEffect::GreaterEqual
        ));
        assert_eq!(chunk.child_stats_requests(None), vec![ChildStats::At(None)]);
        assert_eq!(
            chunk.child_stats_requests(Some(0)),
            vec![ChildStats::At(None)]
        );
        let no_halo = HaloChunkExec::try_new(
            Arc::new(EmptyExec::new(Arc::clone(&schema))),
            None,
            None,
            p_col(),
            10,
            1,
        )?;
        assert!(matches!(
            no_halo.cardinality_effect(),
            CardinalityEffect::Equal
        ));

        let args = StatisticsArgs::default();
        let no_nulls = ColumnStatistics {
            null_count: Precision::Exact(0),
            min_value: Precision::Exact(ScalarValue::Int64(Some(1))),
            max_value: Precision::Exact(ScalarValue::Int64(Some(25))),
            distinct_count: Precision::Exact(5),
            ..ColumnStatistics::new_unknown()
        };
        let with_nulls = ColumnStatistics {
            null_count: Precision::Exact(2),
            ..no_nulls.clone()
        };
        let stats = chunk.statistics_from_inputs(
            &[Arc::new(Statistics {
                num_rows: Precision::Exact(25),
                total_byte_size: Precision::Exact(400),
                column_statistics: vec![no_nulls.clone(), with_nulls],
            })],
            &args,
        )?;
        // 25 rows with core_rows=10 -> 2 boundaries * halo_rows(3) = 6 extra rows
        assert_eq!(stats.num_rows, Precision::Inexact(31));
        assert_eq!(stats.total_byte_size, Precision::Absent);
        assert_eq!(stats.column_statistics.len(), 4);
        assert_eq!(stats.column_statistics[0].null_count, Precision::Exact(0));
        assert_eq!(stats.column_statistics[1].null_count, Precision::Absent);
        assert_eq!(stats.column_statistics[0].min_value, no_nulls.min_value);
        assert_eq!(stats.column_statistics[0].max_value, no_nulls.max_value);
        assert_eq!(
            stats.column_statistics[2..],
            [
                ColumnStatistics::new_unknown(),
                ColumnStatistics::new_unknown()
            ]
        );

        let zero = chunk.statistics_from_inputs(
            &[Arc::new(
                Statistics::new_unknown(&schema).with_num_rows(Precision::Exact(0)),
            )],
            &args,
        )?;
        assert_eq!(zero.num_rows, Precision::Exact(0));

        // Single-partition HaloChunkExec over a 4-partition child aggregates whole-child stats.
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1; 10])),
                Arc::new(Int64Array::from_iter_values(1..=10)),
            ],
        )?;
        let multi = HaloChunkExec::try_new(
            DataSourceExec::from_data_source(MemorySourceConfig::try_new(
                &vec![vec![batch]; 4],
                Arc::clone(&schema),
                None,
            )?),
            None,
            None,
            p_col(),
            10,
            4,
        )?;
        let sctx = StatisticsContext::new();
        let all = sctx.compute(&multi, &StatisticsArgs::new())?;
        let p0 = sctx.compute(&multi, &StatisticsArgs::new().with_partition(Some(0)))?;
        assert_eq!(p0.num_rows, Precision::Inexact(49));
        assert_eq!(all.num_rows, Precision::Inexact(49));

        // HaloFinalizeExec strips group + chunk columns and clears renumbered MATCH_NUMBER bounds.
        let fin_in = Arc::new(Schema::new(vec![
            Field::new("v", DataType::Int64, false),
            Field::new(HALO_GROUP_ID, DataType::UInt64, false),
            Field::new(HALO_CHUNK_ID, DataType::UInt64, false),
            Field::new("__mr_match_number", DataType::Int64, false),
        ]));
        let fin_out = Arc::new(Schema::new(vec![
            Field::new("v", DataType::Int64, false),
            Field::new("__mr_match_number", DataType::Int64, false),
        ]));
        let fin = HaloFinalizeExec::try_new(
            Arc::new(EmptyExec::new(fin_in)),
            fin_out,
            Some(1),
            2,
            Some(3),
        )?;
        assert!(matches!(fin.cardinality_effect(), CardinalityEffect::Equal));
        assert_eq!(
            fin.child_stats_requests(Some(0)),
            vec![ChildStats::At(None)]
        );
        let fin_stats = fin.statistics_from_inputs(
            &[Arc::new(Statistics {
                num_rows: Precision::Exact(12),
                total_byte_size: Precision::Exact(384),
                column_statistics: vec![
                    no_nulls.clone(),
                    ColumnStatistics::new_unknown(),
                    ColumnStatistics::new_unknown(),
                    no_nulls.clone(),
                ],
            })],
            &args,
        )?;
        assert_eq!(fin_stats.num_rows, Precision::Exact(12));
        assert_eq!(fin_stats.total_byte_size, Precision::Absent);
        assert_eq!(fin_stats.column_statistics.len(), 2);
        assert_eq!(fin_stats.column_statistics[0].max_value, no_nulls.max_value);
        assert_eq!(
            fin_stats.column_statistics[1].null_count,
            Precision::Exact(0)
        );
        assert_eq!(
            (
                &fin_stats.column_statistics[1].min_value,
                &fin_stats.column_statistics[1].max_value,
                &fin_stats.column_statistics[1].distinct_count,
            ),
            (&Precision::Absent, &Precision::Absent, &Precision::Absent)
        );
        Ok(())
    }
}
