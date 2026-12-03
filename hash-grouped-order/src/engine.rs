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

//! Two-pass contiguous CSR hash-grouping and per-partition ordering engine.

mod csr;
mod emit;
mod group_key;
mod prepare;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::time::Instant;

use crate::config::{CooperativeBudget, GroupEmitOrder, InputOrderHint};
use crate::filter::PartitionMaskExtractor;
use crate::gather::ScratchReservation;
use crate::memory::RecordBatchMemoryCounter;
use crate::metrics::HashGroupedOrderMetrics;
use crate::sort_partition::{PartitionSorter, RowRef};
use crate::stream::maybe_yield;
use csr::CsrStorage;
use datafusion::arrow::array::ArrayRef;
use datafusion::arrow::buffer::Buffer;
use datafusion::arrow::compute::SortOptions;
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result, internal_err};
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;
use datafusion::physical_plan::aggregates::group_values::{
    GroupValues, new_group_values,
};
use datafusion::physical_plan::aggregates::order::GroupClustering;
use group_key::{normalize_group_key_array, normalize_group_key_type};

/// Half-open row range `[start, end)` belonging to one logical partition within
/// a [`GroupedBatch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartitionRange {
    /// Inclusive start row index within `GroupedBatch::batch`.
    pub start: usize,
    /// Exclusive end row index within `GroupedBatch::batch`.
    pub end: usize,
    /// Whether `end` concludes this logical partition. When a partition spans
    /// multiple output batches, only the final chunk reports `is_complete = true`.
    pub is_complete: bool,
}

/// One coalesced output [`RecordBatch`] accompanied by exact logical partition
/// boundaries so downstream consumers (such as `MATCH_RECOGNIZE`) can iterate
/// isolated partitions without re-evaluating or comparing `PARTITION BY` keys.
#[derive(Debug, Clone)]
pub struct GroupedBatch {
    /// Output batch with rows grouped by `partition_by` and ordered by `order_by`
    /// within each partition slice.
    pub batch: RecordBatch,
    /// Non-empty, contiguous, non-overlapping partition slices covering
    /// `0..batch.num_rows()`.
    pub partition_ranges: Vec<PartitionRange>,
}

/// Original rows crossing from the in-memory operator into its spill writer.
/// Drop the rows before releasing their shared Arrow backing.
pub(crate) struct BufferedSpillInput {
    pub(crate) batches: Vec<RecordBatch>,
    pub(crate) memory: MemoryReservation,
}

/// Outcome of attempting to ingest one [`RecordBatch`] into the in-memory engine.
pub(crate) enum IngestOutcome {
    /// Batch was accepted within the active [`MemoryReservation`].
    Accepted,
    /// The memory budget denied this batch. The caller spills the buffered
    /// data and rejected batch, then drops the in-memory engine.
    NeedsSpill { batch: RecordBatch },
    /// The batch was appended to `self.batches`, then post-intern metadata
    /// exceeded the memory budget; the caller should spill `self.take_spill_input()`
    /// immediately.
    NeedsSpillAfterAccept,
}

/// In-memory two-pass CSR grouping, whole-partition pruning, and L1 per-partition
/// sorting engine for one memory-resident run (either the entire input partition
/// or one reloaded radix spill bucket).
pub(crate) struct InMemoryGroupedEngine {
    input_schema: SchemaRef,
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    partition_sort_options: Vec<SortOptions>,
    order_by: Vec<PhysicalSortExpr>,
    order_expr_is_column: Vec<bool>,
    emit_order: GroupEmitOrder,
    input_order_hint: InputOrderHint,
    filter: Option<Arc<dyn PartitionMaskExtractor>>,
    /// Per-column flag: true iff a grouped consumer declared this column unread
    /// and its Arrow type supports O(1) schema-valid placeholder synthesis.
    skip_gather: Option<Vec<bool>>,
    /// Per-column flag: true iff this input column is referenced by `partition_by`.
    partition_col_indices: Vec<bool>,
    /// When running under `MemoryLimit::Infinite`, share referenced
    /// `Utf8View`/`BinaryView` backing buffers zero-copy during Pass 3 gather
    /// instead of deep-copying out-of-line string payloads.
    share_byte_views: bool,
    /// Reusable 16-byte-aligned zero buffer shared by omitted non-nullable columns.
    zero_buf: Option<Buffer>,
    /// Row count for which `zero_buf` was sized; tiny tail batches skip sharing it.
    zero_buf_rows: usize,
    /// Precomputed Pass 3 gather plans for `Utf8View`/`BinaryView` columns.
    byte_view_plans: Option<Vec<Option<crate::gather::ByteViewColumnPlan>>>,
    bucket_plan: Option<crate::gather::BatchBucketPlan>,
    metrics: HashGroupedOrderMetrics,

    /// DataFusion native `GroupValues` table (typed primitive/bytes/multi-col/rows
    /// with exact SQL `-0.0` / `NaN` / `NULL` grouping semantics).
    group_values: Option<Box<dyn GroupValues>>,
    /// Retained input batches.
    batches: Vec<RecordBatch>,
    /// Pre-evaluated `order_by` columns per batch (`order_columns[batch_idx][col_idx]`).
    order_columns: Vec<Vec<ArrayRef>>,
    /// Whether any ingested batch has at least one `NULL` in any `order_by` column.
    any_order_nulls: bool,
    /// Per-column bitmask of `ORDER BY` columns (indices `0..8`) that have seen a `NULL`.
    order_col_null_mask: u8,
    /// Total rows ingested in this run.
    total_rows: usize,
    /// Flat `4 B/row` group assignment written during Pass 1, dropped after Pass 2.
    row_group_ids: Vec<u32>,
    /// Reusable scratch for `GroupValues::intern`.
    intern_scratch: Vec<usize>,
    /// Row count per logical group (`0` marks a pruned/dead group after pruning).
    group_counts: Vec<u32>,
    /// Accumulated 64-bit presence mask per group (only populated when `filter.is_some()`).
    group_masks: Vec<u64>,

    /// Pass 2 CSR prefix-sum offsets (`len = num_groups + 1`).
    csr_offsets: Vec<usize>,
    /// Flat contiguous surviving row references (or pre-keyed `(K, RowRef)` entries).
    csr: CsrStorage,

    /// Surviving group IDs in emission order.
    emit_groups: Vec<u32>,
    /// Index of the next group to emit from `emit_groups`.
    next_emit_pos: usize,
    /// Exclusive end of groups whose sort and sort metrics have been handled.
    /// A gather retry can leave prepared groups ahead of the emission cursor.
    prepared_emit_until: usize,
    /// Active cursor `(csr_cursor, csr_end)` when streaming a split partition.
    active_large_group: Option<(usize, usize)>,

    /// Reusable L1-cache per-partition sorter.
    sorter: Option<PartitionSorter>,
    /// Reusable compact row buffer for Pass 3 coalesced gathers.
    gather_rows: Vec<RowRef>,

    /// Raw input bytes transferred to the spill writer.
    retained_batch_bytes: usize,
    retained_buffers: RecordBatchMemoryCounter,
    /// Per-batch ordering vector storage and computed arrays released before the spill writer runs.
    retained_order_bytes: usize,
    /// Active DataFusion memory reservation for this run.
    reservation: MemoryReservation,
}

impl InMemoryGroupedEngine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_new(
        input_schema: SchemaRef,
        partition_by: Vec<Arc<dyn PhysicalExpr>>,
        partition_sort_options: Vec<SortOptions>,
        order_by: Vec<PhysicalSortExpr>,
        emit_order: GroupEmitOrder,
        input_order_hint: InputOrderHint,
        filter: Option<Arc<dyn PartitionMaskExtractor>>,
        needed_columns: Option<Vec<bool>>,
        metrics: HashGroupedOrderMetrics,
        reservation: MemoryReservation,
    ) -> Result<Self> {
        if partition_by.is_empty() {
            return internal_err!(
                "InMemoryGroupedEngine requires at least one PARTITION BY expression"
            );
        }
        if partition_by.len() != partition_sort_options.len() {
            return internal_err!(
                "partition_by length {} != partition_sort_options length {}",
                partition_by.len(),
                partition_sort_options.len()
            );
        }

        let fields = partition_by
            .iter()
            .enumerate()
            .map(|(idx, expr)| {
                let raw_dt = expr.data_type(&input_schema)?;
                let dt = normalize_group_key_type(&raw_dt)?;
                // Decoding can expose nulls stored in dictionary values.
                let nullable = expr.nullable(&input_schema)?
                    || matches!(raw_dt, DataType::Dictionary(_, _));
                Ok(Field::new(format!("pk_{idx}"), dt, nullable))
            })
            .collect::<Result<Vec<_>>>()?;
        let key_schema = Arc::new(Schema::new(fields));
        let group_values = new_group_values(key_schema, &GroupClustering::None)?;
        let sorter = PartitionSorter::try_new(&order_by, &input_schema)?;
        let order_expr_is_column = order_by
            .iter()
            .map(|se| se.expr.downcast_ref::<Column>().is_some())
            .collect();

        let width = input_schema.fields().len();
        let mut partition_col_indices = vec![false; width];
        for expr in &partition_by {
            for col in collect_columns(expr) {
                if let Some(slot) = partition_col_indices.get_mut(col.index()) {
                    *slot = true;
                }
            }
        }
        let skip_gather = needed_columns
            .filter(|needed| needed.len() == width)
            .and_then(|needed| {
                let flags: Vec<bool> = needed
                    .into_iter()
                    .zip(input_schema.fields().iter())
                    .map(|(need, field)| !need && crate::gather::can_omit_column(field))
                    .collect();
                flags.iter().any(|&skip| skip).then_some(flags)
            });

        Ok(Self {
            input_schema,
            partition_by,
            partition_sort_options,
            order_by,
            order_expr_is_column,
            emit_order,
            input_order_hint,
            filter,
            skip_gather,
            partition_col_indices,
            share_byte_views: false,
            zero_buf: None,
            zero_buf_rows: 0,
            byte_view_plans: None,
            bucket_plan: None,
            metrics,
            group_values: Some(group_values),
            batches: Vec::new(),
            order_columns: Vec::new(),
            any_order_nulls: false,
            order_col_null_mask: 0,
            total_rows: 0,
            row_group_ids: Vec::new(),
            intern_scratch: Vec::new(),
            group_counts: Vec::new(),
            group_masks: Vec::new(),
            csr_offsets: Vec::new(),
            csr: CsrStorage::Rows(Vec::new()),
            emit_groups: Vec::new(),
            next_emit_pos: 0,
            prepared_emit_until: 0,
            active_large_group: None,
            sorter: Some(sorter),
            gather_rows: Vec::new(),
            retained_batch_bytes: 0,
            retained_order_bytes: 0,
            retained_buffers: RecordBatchMemoryCounter::new(),
            reservation,
        })
    }

    pub(crate) fn with_share_byte_views(mut self, share_byte_views: bool) -> Self {
        self.share_byte_views = share_byte_views;
        self
    }

    pub(crate) fn num_groups(&self) -> usize {
        self.group_counts.len()
    }

    /// Fraction of ingested rows belonging to the single largest group (`0.0` if empty).
    pub(crate) async fn max_group_row_fraction(
        &mut self,
        budget: CooperativeBudget,
        clock: &mut Instant,
    ) -> f64 {
        if self.total_rows == 0 {
            return 0.0;
        }
        let mut largest = 0;
        for counts in self.group_counts.chunks(budget.rows_per_quantum) {
            largest = largest.max(counts.iter().copied().max().unwrap_or(0));
            maybe_yield(budget, clock).await;
        }
        f64::from(largest) / self.total_rows as f64
    }

    /// Hand the spill writer both the original rows and their still-live lease.
    /// Derived ordering columns can share buffers with those rows.
    pub(crate) fn take_spill_input(&mut self) -> Result<BufferedSpillInput> {
        if self.retained_batch_bytes > self.reservation.size() {
            return internal_err!("HashGroupedOrder spill input lost its reservation");
        }
        let batches = std::mem::take(&mut self.batches);
        let memory = self.reservation.split(self.retained_batch_bytes);
        self.clear_metadata_and_release();
        Ok(BufferedSpillInput { batches, memory })
    }

    /// Pass 1: ingest one incoming [`RecordBatch`].
    ///
    /// Evaluates `partition_by` and `order_by` expressions once per batch (so any
    /// fallible `ORDER BY` expression raises its error even for partitions that
    /// are later pruned by `filter`).
    pub(crate) fn ingest_batch(&mut self, batch: RecordBatch) -> Result<IngestOutcome> {
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            return Ok(IngestOutcome::Accepted);
        }
        if self.batches.len() >= u32::MAX as usize || num_rows > u32::MAX as usize {
            return internal_err!(
                "HashGroupedOrder batch count or batch row count exceeded u32 capacity"
            );
        }

        let ingest_time = self.metrics.ingest_time.clone();
        let _timer = ingest_time.timer();

        // Keys are bound at construction and are shared with the spill path.
        let mut part_eval = ScratchReservation::new(&self.reservation);
        let mut order_eval = ScratchReservation::new(&self.reservation);
        let evaluated = (|| {
            let mut parts = evaluate_exprs(&self.partition_by, &batch, &mut part_eval)?;
            // GroupValues retains all distinct keys across batches. Its private
            // keys must not inherit a per-batch dictionary index limit. Float
            // expressions have already canonicalized their dictionary values.
            for array in &mut parts {
                let values = normalize_group_key_array(array)?;
                if !Arc::ptr_eq(array, &values) {
                    part_eval.try_grow(values.get_array_memory_size())?;
                    *array = values;
                }
            }
            let orders = evaluate_exprs(
                self.order_by.iter().map(|se| &se.expr),
                &batch,
                &mut order_eval,
            )?;
            Ok::<_, DataFusionError>((parts, orders))
        })();
        let (part_arrays, ord_arrays) = match evaluated {
            Ok(arrays) => arrays,
            Err(err) if is_resources_exhausted(&err) => {
                return Ok(IngestOutcome::NeedsSpill { batch });
            }
            Err(err) => return Err(err),
        };
        // Evaluate even when sorting is unnecessary, preserving SQL error timing.
        let (ord_arrays, order_eval) = if self.input_order_hint == InputOrderHint::Linear
            || self.order_by.is_empty()
        {
            drop(ord_arrays);
            drop(order_eval);
            (None, None)
        } else {
            (Some(ord_arrays), Some(order_eval))
        };

        let batch_bytes = self
            .retained_buffers
            .count_batch_with_array_overhead(&batch);
        let mut extra_ord_bytes = ord_arrays
            .as_ref()
            .map_or(0, |arrays| arrays.capacity() * size_of::<ArrayRef>());
        if let Some(ord_arrays) = &ord_arrays
            && self.order_expr_is_column.contains(&false)
        {
            // Deduplicate shared buffers within this evaluation. Keep the persistent
            // counter raw-input-only so a later input sharing an ordering buffer
            // still receives its full spill lease.
            let mut counter = RecordBatchMemoryCounter::new();
            counter.count_batch(&batch);
            for (array, is_column) in ord_arrays.iter().zip(&self.order_expr_is_column) {
                if !is_column {
                    extra_ord_bytes +=
                        counter.count_array(array.as_ref()) + size_of_val(array.as_ref());
                }
            }
        }

        // Spare row ID slots are already covered by the current reservation.
        let spare_ids = self.row_group_ids.capacity() - self.row_group_ids.len();
        // Grow geometrically, admitting the new vector slots before allocation.
        let order_slots = if ord_arrays.is_some()
            && self.order_columns.len() == self.order_columns.capacity()
        {
            self.order_columns.capacity().max(4)
        } else {
            0
        };
        // `extra_ord_bytes` replaces `order_eval` for retained `ord_arrays`.
        let projected_total = self.current_accounted_bytes()
            + part_eval.size()
            + batch_bytes
            + extra_ord_bytes
            + order_slots * size_of::<Vec<ArrayRef>>()
            + num_rows.saturating_sub(spare_ids) * size_of::<u32>();
        if let Err(err) = self.reservation.try_resize(projected_total) {
            if is_resources_exhausted(&err) {
                return Ok(IngestOutcome::NeedsSpill { batch });
            }
            return Err(err);
        }
        if let Some(mut order_eval) = order_eval {
            order_eval.disarm();
        }

        // Intern partition keys into dense group IDs.
        let gv = self.group_values.as_mut().ok_or_else(|| {
            DataFusionError::Internal(
                "HashGroupedOrder ingest_batch called after finalization".to_string(),
            )
        })?;
        self.intern_scratch.clear();
        gv.intern(&part_arrays, &mut self.intern_scratch)?;
        let num_groups = gv.len();
        if num_groups > u32::MAX as usize {
            return internal_err!(
                "HashGroupedOrder distinct group count exceeded u32 capacity"
            );
        }

        if self.group_counts.len() < num_groups {
            self.group_counts.resize(num_groups, 0);
        }

        self.row_group_ids.reserve(num_rows);
        for &gid in &self.intern_scratch {
            let gid_u32 = gid as u32;
            self.row_group_ids.push(gid_u32);
            self.group_counts[gid] =
                self.group_counts[gid].checked_add(1).ok_or_else(|| {
                    DataFusionError::Internal(
                        "HashGroupedOrder single partition exceeded u32::MAX rows"
                            .to_string(),
                    )
                })?;
        }

        if let Some(filter) = &self.filter
            && filter.required_mask() != 0
        {
            if self.group_masks.len() < num_groups {
                self.group_masks.resize(num_groups, 0);
            }
            filter.accumulate_batch(
                &batch,
                &self.intern_scratch,
                &mut self.group_masks,
            )?;
        }

        self.batches.push(batch);
        if let Some(ord_arrays) = ord_arrays {
            for (i, arr) in ord_arrays.iter().enumerate() {
                if arr.null_count() > 0 {
                    self.any_order_nulls = true;
                    if i < 8 {
                        self.order_col_null_mask |= 1u8 << i;
                    }
                }
            }
            self.order_columns.reserve_exact(order_slots);
            self.order_columns.push(ord_arrays);
        }
        self.total_rows += num_rows;
        self.retained_batch_bytes += batch_bytes;
        self.retained_order_bytes += extra_ord_bytes;

        // Temporary partition arrays and evaluation peaks are no longer live.
        drop(part_arrays);
        drop(part_eval);
        // Account for actual GroupValues + vector growth.
        let actual_bytes = self.current_accounted_bytes();
        if let Err(err) = self.reservation.try_resize(actual_bytes) {
            if is_resources_exhausted(&err) {
                return Ok(IngestOutcome::NeedsSpillAfterAccept);
            }
            return Err(err);
        }

        Ok(IngestOutcome::Accepted)
    }

    #[inline]
    fn current_accounted_bytes(&self) -> usize {
        let gv_bytes = self.group_values.as_ref().map_or(0, |gv| gv.size());
        let zero_buf_bytes = self.zero_buf.as_ref().map_or(0, Buffer::capacity);
        let byte_view_plan_bytes = self.byte_view_plans.as_ref().map_or(0, |plans| {
            crate::gather::byte_view_plans_allocated_bytes(plans)
        });
        self.retained_batch_bytes
            + self.retained_order_bytes
            + self.order_columns.capacity() * size_of::<Vec<ArrayRef>>()
            + gv_bytes
            + zero_buf_bytes
            + byte_view_plan_bytes
            + self
                .bucket_plan
                .as_ref()
                .map_or(0, crate::gather::BatchBucketPlan::allocated_bytes)
            + self.row_group_ids.capacity() * size_of::<u32>()
            + self.intern_scratch.capacity() * size_of::<usize>()
            + self.group_counts.capacity() * size_of::<u32>()
            + self.group_masks.capacity() * size_of::<u64>()
            + self.csr_offsets.capacity() * size_of::<usize>()
            + self.csr.allocated_bytes()
            + self.emit_groups.capacity() * size_of::<u32>()
            + self.gather_rows.capacity() * size_of::<RowRef>()
            + self
                .sorter
                .as_ref()
                .map_or(0, PartitionSorter::scratch_allocated_bytes)
    }

    pub(crate) fn clear_metadata_and_release(&mut self) {
        self.group_values = None;
        self.sorter = None;
        self.batches = Vec::new();
        self.order_columns = Vec::new();
        self.order_col_null_mask = 0;
        self.row_group_ids = Vec::new();
        self.intern_scratch = Vec::new();
        self.group_counts = Vec::new();
        self.group_masks = Vec::new();
        self.csr_offsets = Vec::new();
        self.csr = CsrStorage::Rows(Vec::new());
        self.emit_groups = Vec::new();
        self.gather_rows = Vec::new();
        self.zero_buf = None;
        self.zero_buf_rows = 0;
        self.byte_view_plans = None;
        self.bucket_plan = None;
        self.active_large_group = None;
        self.retained_batch_bytes = 0;
        self.retained_order_bytes = 0;
        self.retained_buffers = RecordBatchMemoryCounter::new();
        self.reservation.free();
    }
}

pub(crate) fn evaluate_exprs<'a>(
    exprs: impl IntoIterator<Item = &'a Arc<dyn PhysicalExpr>>,
    batch: &RecordBatch,
    scratch: &mut ScratchReservation<'_>,
) -> Result<Vec<ArrayRef>> {
    let iter = exprs.into_iter();
    let num_rows = batch.num_rows();
    // Reserve exact column count: `Result::from_iter` resets `size_hint` to 0,
    // which would over-allocate 4 slots per retained batch for narrow order keys.
    let mut arrays = Vec::with_capacity(iter.size_hint().0);
    for expr in iter {
        let array = expr.evaluate(batch)?.into_array(num_rows)?;
        // Bare columns share the already-accounted input buffers.
        if !expr.is::<Column>() {
            scratch.try_grow(array.get_array_memory_size())?;
        }
        arrays.push(array);
    }
    Ok(arrays)
}

#[inline]
pub(crate) fn is_resources_exhausted(err: &DataFusionError) -> bool {
    matches!(err, DataFusionError::ResourcesExhausted(_))
}
