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

//! Pluggable, NFA-agnostic whole-partition presence pruning hooks.
//!
//! Consumers such as `MATCH_RECOGNIZE` (using `required_symbols_mask`) or SQL
//! semi-join / `HAVING` pushdowns can attach a [`PartitionMaskExtractor`] so
//! logical partitions missing any required bit are dropped *before* CSR scatter,
//! per-partition `ORDER BY` sorting, and column gathering.
//!
//! Pruning operates strictly at **whole-partition granularity**: every row of a
//! surviving partition is preserved intact (never dropping individual rows inside
//! a surviving partition).

use std::fmt::Debug;

use datafusion::arrow::array::{Array, BooleanArray, UInt64Array};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{Result, internal_err, plan_err};

/// Accumulates a 64-bit presence bitmask per logical partition during Pass 1
/// hash-grouping. A partition survives if and only if
/// `(present_mask[group_id] & required_mask()) == required_mask()`.
pub trait PartitionMaskExtractor: Debug + Send + Sync {
    /// Bitmask of bits that MUST all be set in a partition's OR-accumulated mask
    /// for that partition to survive.
    fn required_mask(&self) -> u64;

    /// OR each row's bitmask into `group_masks[group_ids[row]]`.
    ///
    /// Callers guarantee `group_ids.len() == batch.num_rows()` and every
    /// `gid` in `group_ids` satisfies `gid < group_masks.len()`.
    fn accumulate_batch(
        &self,
        batch: &RecordBatch,
        group_ids: &[usize],
        group_masks: &mut [u64],
    ) -> Result<()>;

    /// Concise summary rendered in `EXPLAIN` output.
    fn display_summary(&self) -> String;

    /// Input schema column indices read by this extractor.
    fn referenced_columns(&self) -> Vec<usize>;

    /// Minimum row count required for a logical partition to survive (`1` = no lower bound).
    fn min_partition_rows(&self) -> usize {
        1
    }

    /// Optional maximum row count allowed for a logical partition to survive (`None` = unbounded).
    fn max_partition_rows(&self) -> Option<usize> {
        None
    }

    /// Serialize this extractor as a named extension payload for protobuf
    /// transport.
    ///
    /// Built-in extractors in this crate implement this automatically. External
    /// extractors should implement
    /// [`crate::proto::ExtensionPartitionMaskExtractorFromProto`] and return
    /// `Ok(Some(crate::proto::extension_partition_mask_extractor::<Self>(payload)))`.
    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        _ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<crate::proto::EncodedPartitionMaskExtractor>> {
        Ok(None)
    }
}

/// Whole-partition presence filter driven by up to 64 Boolean columns on the
/// input [`RecordBatch`].
///
/// Uses Arrow's bit-sliced [`BooleanBuffer::set_indices`](datafusion::arrow::buffer::BooleanBuffer::set_indices) (`tzcnt` word scans)
/// so sparse required predicates touch `group_masks` only on `TRUE` rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BooleanColumnsMaskFilter {
    /// Pairs of `(input_column_index, single_bit_mask)` for required predicates.
    column_bits: Vec<(usize, u64)>,
    required_mask: u64,
}

impl BooleanColumnsMaskFilter {
    /// Build a filter requiring that every column index in `required_columns`
    /// evaluates to `TRUE` on at least one row of a logical partition.
    ///
    /// Duplicate column indices are deduplicated automatically.
    pub fn try_new(required_columns: impl IntoIterator<Item = usize>) -> Result<Self> {
        let mut column_bits = Vec::new();
        let mut required_mask = 0_u64;
        for col_idx in required_columns {
            if column_bits.iter().any(|&(existing, _)| existing == col_idx) {
                continue;
            }
            let bit_index = column_bits.len();
            if bit_index >= 64 {
                return plan_err!(
                    "BooleanColumnsMaskFilter supports at most 64 distinct required Boolean columns"
                );
            }
            let bit = 1_u64 << bit_index;
            column_bits.push((col_idx, bit));
            required_mask |= bit;
        }
        if required_mask == 0 {
            return plan_err!(
                "BooleanColumnsMaskFilter requires at least one Boolean column"
            );
        }
        Ok(Self {
            column_bits,
            required_mask,
        })
    }

    /// Return the `(column_index, bit)` mapping used by this filter.
    pub fn column_bits(&self) -> &[(usize, u64)] {
        &self.column_bits
    }
}

impl PartitionMaskExtractor for BooleanColumnsMaskFilter {
    fn required_mask(&self) -> u64 {
        self.required_mask
    }

    fn accumulate_batch(
        &self,
        batch: &RecordBatch,
        group_ids: &[usize],
        group_masks: &mut [u64],
    ) -> Result<()> {
        if group_ids.len() != batch.num_rows() {
            return internal_err!(
                "BooleanColumnsMaskFilter group_ids length {} != batch rows {}",
                group_ids.len(),
                batch.num_rows()
            );
        }
        for &(col_idx, bit) in &self.column_bits {
            let Some(col) = batch.columns().get(col_idx) else {
                return internal_err!(
                    "BooleanColumnsMaskFilter column index {col_idx} out of bounds for schema width {}",
                    batch.num_columns()
                );
            };
            let Some(bools) = col.as_any().downcast_ref::<BooleanArray>() else {
                return internal_err!(
                    "BooleanColumnsMaskFilter column index {col_idx} expected BooleanArray, got {}",
                    col.data_type()
                );
            };
            if bools.true_count() == 0 {
                continue;
            }
            match bools.nulls() {
                None => {
                    for row in bools.values().set_indices() {
                        group_masks[group_ids[row]] |= bit;
                    }
                }
                Some(nulls) => {
                    let valid_true = bools.values() & nulls.inner();
                    for row in valid_true.set_indices() {
                        group_masks[group_ids[row]] |= bit;
                    }
                }
            }
        }
        Ok(())
    }

    fn display_summary(&self) -> String {
        let cols = self
            .column_bits
            .iter()
            .map(|(col, _)| format!("#{col}"))
            .collect::<Vec<_>>()
            .join(",");
        format!("required_bool_cols=[{cols}]")
    }

    fn referenced_columns(&self) -> Vec<usize> {
        self.column_bits.iter().map(|&(col, _)| col).collect()
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        _ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<crate::proto::EncodedPartitionMaskExtractor>> {
        Ok(Some(crate::proto::encode_boolean_columns_filter(self)?))
    }
}

/// Whole-partition presence filter reading a pre-packed `UInt64Array` bitmask
/// column where each row already carries its active predicate bits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedMaskColumnFilter {
    mask_column_index: usize,
    required_mask: u64,
}

impl PackedMaskColumnFilter {
    /// Build a filter requiring every bit in `required_mask` to appear at least
    /// once across the non-null values of `UInt64` column `mask_column_index`.
    pub fn try_new(mask_column_index: usize, required_mask: u64) -> Result<Self> {
        if required_mask == 0 {
            return plan_err!("PackedMaskColumnFilter requires a non-zero required_mask");
        }
        Ok(Self {
            mask_column_index,
            required_mask,
        })
    }

    #[cfg(feature = "proto")]
    pub(crate) fn mask_column_index(&self) -> usize {
        self.mask_column_index
    }
}

impl PartitionMaskExtractor for PackedMaskColumnFilter {
    fn required_mask(&self) -> u64 {
        self.required_mask
    }

    fn accumulate_batch(
        &self,
        batch: &RecordBatch,
        group_ids: &[usize],
        group_masks: &mut [u64],
    ) -> Result<()> {
        if group_ids.len() != batch.num_rows() {
            return internal_err!(
                "PackedMaskColumnFilter group_ids length {} != batch rows {}",
                group_ids.len(),
                batch.num_rows()
            );
        }
        let Some(col) = batch.columns().get(self.mask_column_index) else {
            return internal_err!(
                "PackedMaskColumnFilter column index {} out of bounds for schema width {}",
                self.mask_column_index,
                batch.num_columns()
            );
        };
        let Some(masks) = col.as_any().downcast_ref::<UInt64Array>() else {
            return internal_err!(
                "PackedMaskColumnFilter column index {} expected UInt64Array, got {}",
                self.mask_column_index,
                col.data_type()
            );
        };
        let values = masks.values();
        let req = self.required_mask;
        match masks.nulls() {
            None => {
                for (&gid, &row_mask) in group_ids.iter().zip(values.iter()) {
                    let relevant = row_mask & req;
                    if relevant != 0 {
                        group_masks[gid] |= relevant;
                    }
                }
            }
            Some(nulls) => {
                for (row, &gid) in group_ids.iter().enumerate() {
                    if nulls.is_valid(row) {
                        let relevant = values[row] & req;
                        if relevant != 0 {
                            group_masks[gid] |= relevant;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn display_summary(&self) -> String {
        format!(
            "packed_mask_col=#{}, mask=0x{:x}",
            self.mask_column_index, self.required_mask
        )
    }

    fn referenced_columns(&self) -> Vec<usize> {
        vec![self.mask_column_index]
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        _ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<crate::proto::EncodedPartitionMaskExtractor>> {
        Ok(Some(crate::proto::encode_packed_mask_filter(self)?))
    }
}

/// Whole-partition filter combining optional row-presence bitmask requirements
/// with whole-partition row-count bounds `[min_rows, max_rows]`.
#[derive(Debug)]
pub struct BoundedPartitionFilter {
    inner: Option<std::sync::Arc<dyn PartitionMaskExtractor>>,
    min_rows: usize,
    max_rows: Option<usize>,
}

impl BoundedPartitionFilter {
    /// Wrap an optional presence filter with `[min_rows, max_rows]` partition
    /// length bounds. Returns `inner` directly when no length bound constrains
    /// non-empty partitions (`min_rows <= 1 && max_rows.is_none()`).
    pub fn wrap(
        inner: Option<std::sync::Arc<dyn PartitionMaskExtractor>>,
        min_rows: usize,
        max_rows: Option<usize>,
    ) -> Option<std::sync::Arc<dyn PartitionMaskExtractor>> {
        let min_rows = min_rows.max(1);
        if min_rows <= 1 && max_rows.is_none() {
            return inner;
        }
        Some(std::sync::Arc::new(Self {
            inner,
            min_rows,
            max_rows,
        }))
    }

    #[cfg(feature = "proto")]
    pub(crate) fn inner(&self) -> Option<&std::sync::Arc<dyn PartitionMaskExtractor>> {
        self.inner.as_ref()
    }

    #[cfg(feature = "proto")]
    pub(crate) fn own_min_rows(&self) -> usize {
        self.min_rows
    }

    #[cfg(feature = "proto")]
    pub(crate) fn own_max_rows(&self) -> Option<usize> {
        self.max_rows
    }
}

impl PartitionMaskExtractor for BoundedPartitionFilter {
    fn required_mask(&self) -> u64 {
        self.inner.as_ref().map_or(0, |f| f.required_mask())
    }

    fn accumulate_batch(
        &self,
        batch: &RecordBatch,
        group_ids: &[usize],
        group_masks: &mut [u64],
    ) -> Result<()> {
        if let Some(inner) = &self.inner {
            inner.accumulate_batch(batch, group_ids, group_masks)?;
        }
        Ok(())
    }

    fn display_summary(&self) -> String {
        let bounds = match (self.min_rows > 1, self.max_rows) {
            (true, Some(max)) => format!("rows={}..={max}", self.min_rows),
            (true, None) => format!("rows>={}", self.min_rows),
            (false, Some(max)) => format!("rows<={max}"),
            (false, None) => String::new(),
        };
        match (&self.inner, bounds.is_empty()) {
            (Some(inner), true) => inner.display_summary(),
            (Some(inner), false) => format!("{}, {bounds}", inner.display_summary()),
            (None, _) => bounds,
        }
    }

    fn referenced_columns(&self) -> Vec<usize> {
        self.inner
            .as_ref()
            .map_or_else(Vec::new, |f| f.referenced_columns())
    }

    fn min_partition_rows(&self) -> usize {
        self.inner
            .as_ref()
            .map_or(self.min_rows, |f| f.min_partition_rows().max(self.min_rows))
    }

    fn max_partition_rows(&self) -> Option<usize> {
        match (
            self.inner.as_ref().and_then(|f| f.max_partition_rows()),
            self.max_rows,
        ) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<crate::proto::EncodedPartitionMaskExtractor>> {
        Ok(Some(crate::proto::encode_bounded_filter(self, ctx)?))
    }
}
