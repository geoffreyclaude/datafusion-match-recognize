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

//! Pre-sort presence for comparisons over raw, unordered input columns.
use super::StaticClassification;
use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
use crate::nfa::RequiredAnchor;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::Result;
use datafusion_hash_grouped_order::PartitionMaskExtractor;
use std::sync::Arc;

#[derive(Debug)]
pub(crate) struct ClassifiedPartitionFilter<const ANY: bool> {
    classifier: Arc<StaticClassification>,
    required: u64,
    alternatives: u64,
}

#[cfg(feature = "proto")]
impl<const ANY: bool> ClassifiedPartitionFilter<ANY> {
    pub(crate) fn classifier(&self) -> &Arc<StaticClassification> {
        &self.classifier
    }

    pub(crate) const fn required(&self) -> u64 {
        self.required
    }

    pub(crate) const fn alternatives(&self) -> u64 {
        self.alternatives
    }

    pub(crate) fn from_proto_parts(
        classifier: Arc<StaticClassification>,
        required: u64,
        alternatives: u64,
    ) -> Self {
        Self {
            classifier,
            required,
            alternatives,
        }
    }
}

impl StaticClassification {
    pub(crate) fn partition_filter(
        self: &Arc<Self>,
        required: u64,
        anchors: &[RequiredAnchor],
    ) -> Option<Arc<dyn PartitionMaskExtractor>> {
        // Row-only expressions can coexist with thresholds and row-local
        // formulas: only infallible packed rules are evaluated before sorting.
        // A shifted or demanded DEFINE must preserve its partition and the
        // order in which errors are reached.
        if self
            .navigation
            .as_ref()
            .is_some_and(|n| n.previous != 0 || n.following != 0)
        {
            return None;
        }
        let formula_bits = self.navigation.as_ref().map_or(0, |n| n.formula_bits());
        let filterable = self.literal_bits | formula_bits;
        let required = required & filterable;
        let eligible = filterable & !required;
        if let Some(alternatives) =
            anchors.iter().map(|c| c.mask).find(|m| m & !eligible == 0)
        {
            return Some(Arc::new(ClassifiedPartitionFilter::<true> {
                classifier: Arc::clone(self),
                required: required | alternatives,
                alternatives,
            }));
        }
        (required != 0).then(|| {
            Arc::new(ClassifiedPartitionFilter::<false> {
                classifier: Arc::clone(self),
                required,
                alternatives: 0,
            }) as Arc<dyn PartitionMaskExtractor>
        })
    }
}

impl<const ANY: bool> PartitionMaskExtractor for ClassifiedPartitionFilter<ANY> {
    fn required_mask(&self) -> u64 {
        self.required
    }

    fn accumulate_batch(
        &self,
        batch: &RecordBatch,
        group_ids: &[usize],
        group_masks: &mut [u64],
    ) -> Result<()> {
        debug_assert_eq!(batch.num_rows(), group_ids.len());
        let run_literals = self.required & self.classifier.literal_bits != 0;
        let nav_formulas = self
            .classifier
            .navigation
            .as_ref()
            .filter(|n| self.required & n.formula_bits() != 0);
        let mut masks = [0_u64; COARSE_WORK_BATCH_SIZE];
        for (block, ids) in group_ids.chunks(COARSE_WORK_BATCH_SIZE).enumerate() {
            let start = block * COARSE_WORK_BATCH_SIZE;
            let masks = &mut masks[..ids.len()];
            masks.fill(0);
            if run_literals {
                self.classifier.classify(batch, start, masks)?;
            }
            if let Some(nav) = nav_formulas {
                nav.classify_formula_banks(batch, start, masks, self.required)?;
            }
            for (&group, &mask) in ids.iter().zip(masks.iter()) {
                // Any alternative satisfies the whole clause in the group's all-bits test.
                let mut present = mask & self.required;
                if ANY && present & self.alternatives != 0 {
                    present |= self.alternatives;
                }
                if present != 0 {
                    group_masks[group] |= present;
                }
            }
        }
        Ok(())
    }

    fn referenced_columns(&self) -> Vec<usize> {
        let mut cols = Vec::new();
        if self.required & self.classifier.literal_bits != 0 {
            cols.extend(self.classifier.columns.iter().map(|c| c.input));
        }
        if let Some(nav) = &self.classifier.navigation
            && self.required & nav.formula_bits() != 0
        {
            nav.formula_referenced_columns(self.required, &mut cols);
        }
        cols.sort_unstable();
        cols.dedup();
        cols
    }

    fn display_summary(&self) -> String {
        let mut summary = format!("packed_comparisons=0x{:x}", self.required);
        if ANY {
            summary.push_str(&format!(" (any_of=0x{:x})", self.alternatives));
        }
        summary
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<datafusion_hash_grouped_order::proto::EncodedPartitionMaskExtractor>>
    {
        crate::proto::classification::encode_classified_partition_filter(self, ctx)
            .map(Some)
    }
}
