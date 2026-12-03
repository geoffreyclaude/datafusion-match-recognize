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

//! Restore omitted uniform columns on completed group batches, leaving ranges intact.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use datafusion::arrow::{
    datatypes::{DataType, SchemaRef},
    record_batch::RecordBatch,
};
use datafusion::common::{Result, ScalarValue};
use datafusion::physical_expr::equivalence::AcrossPartitions;
use datafusion::physical_expr::expressions::{Column, Literal};
use datafusion::physical_expr::{
    PhysicalExpr,
    projection::{ProjectionExprs, Projector, update_expr},
};
use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};
use futures::Stream;

use super::HashGroupedOrderExec;
use crate::{
    GroupedBatch, GroupedBatchStream, PartitionMaskExtractor, SendableGroupedBatchStream,
};

#[derive(Debug)]
pub(crate) struct PayloadProjection {
    pub(crate) projector: Arc<Projector>,
    pub(crate) output_keys: Vec<Arc<dyn PhysicalExpr>>,
    pub(crate) output_order: Vec<PhysicalSortExpr>,
}

impl HashGroupedOrderExec {
    /// Group keys expressed against the output schema used by a range consumer.
    pub fn output_group_keys(&self) -> &[Arc<dyn PhysicalExpr>] {
        self.payload
            .as_ref()
            .map_or_else(|| self.partition_by(), |p| p.output_keys.as_slice())
    }

    /// Within-group row ordering expressed against the output schema.
    pub fn output_group_order(&self) -> &[PhysicalSortExpr] {
        self.payload
            .as_ref()
            .map_or_else(|| self.order_by(), |p| p.output_order.as_slice())
    }

    /// Bind a narrower projection of this input. The caller proves that
    /// `restore` contains only its original columns and their uniform literals.
    /// The output schema, partition ranges, and observable ordering are preserved.
    pub fn try_narrow_payload(
        &self,
        input: Arc<dyn ExecutionPlan>,
        retained: &[usize],
        restore: &ProjectionExprs,
    ) -> Result<Option<Self>> {
        let original = self.input.schema();
        if self.payload.is_some()
            || input.schema().as_ref() != &original.project(retained)?
            || retained.len() >= original.fields().len()
        {
            return Ok(None);
        }
        // Verify each descriptor against the original column or its proven
        // uniform value. A general projection can change rows or error timing.
        if restore.as_ref().len() != original.fields().len() {
            return Ok(None);
        }
        let constants = self.input.equivalence_properties().constants();
        let mut retained_iter = retained.iter().enumerate().peekable();
        for (idx, expr) in restore.iter().enumerate() {
            let valid = if let Some((pos, _)) =
                retained_iter.next_if(|(_, original_idx)| **original_idx == idx)
            {
                expr.expr
                    .downcast_ref::<Column>()
                    .is_some_and(|col| col.index() == pos)
            } else {
                let Some(literal) = expr.expr.downcast_ref::<Literal>() else {
                    return Ok(None);
                };
                let value = literal.value();
                ((value.is_null() && scalar_value_type_is_safe(&value.data_type()))
                    || matches!(value, ScalarValue::Boolean(_)))
                    && constants.iter().any(|key| {
                        key.expr.downcast_ref::<Column>().is_some_and(|col| col.index() == idx)
                            && matches!(&key.across_partitions, AcrossPartitions::Uniform(Some(v)) if v == value)
                    })
            };
            if !valid {
                return Ok(None);
            }
        }
        if retained_iter.next().is_some() {
            return Ok(None);
        }
        let kept = ProjectionExprs::from_indices(retained, &original);
        let projector = Arc::new(restore.make_projector(&input.schema())?);
        if projector.output_schema() != &original {
            return Ok(None);
        }
        let mut keys = Vec::with_capacity(self.partition_by.len());
        for key in &self.partition_by {
            let Some(expr) = update_expr(key, kept.as_ref(), false)? else {
                return Ok(None);
            };
            keys.push(expr);
        }
        let mut order = Vec::with_capacity(self.order_by.len());
        for key in &self.order_by {
            let Some(expr) = update_expr(&key.expr, kept.as_ref(), false)? else {
                return Ok(None);
            };
            order.push(PhysicalSortExpr::new(expr, key.options));
        }
        let mut filter = self.filter.clone();
        if let Some(inner) = &self.filter {
            let original_indices = inner.referenced_columns();
            let Some(indices) = original_indices
                .iter()
                .map(|i| retained.iter().position(|k| k == i))
                .collect::<Option<Vec<_>>>()
            else {
                // Constants needed by this filter stay in its actual input.
                return Ok(None);
            };
            if indices != original_indices {
                filter = Some(Arc::new(RestoreFilter {
                    inner: Arc::clone(inner),
                    projector: Arc::clone(&projector),
                    indices,
                }));
            }
        }
        let mut config = self.config.clone();
        if config.input_order_hint == crate::InputOrderHint::Linear
            && !input
                .equivalence_properties()
                .ordering_satisfy(order.iter().cloned())?
        {
            config.input_order_hint = crate::InputOrderHint::Unsorted;
        }
        let payload = PayloadProjection {
            projector,
            output_keys: self.partition_by.clone(),
            output_order: self.order_by.clone(),
        };
        let group = Self::from_bound_keys_with_payload(
            input,
            keys,
            self.partition_sort_options.clone(),
            order,
            config,
            filter,
            Some(payload),
        )?;
        Ok(Some(group))
    }
}

/// Restoration in both the filter and output stream is an unreserved projection.
/// Admit only NULL types with a small, fixed bound per row (at most Decimal256's
/// 32-byte values plus validity/offset buffers). Nested types and arbitrary-width
/// binary values can amplify a tiny scalar into an enormous allocation. They stay
/// in the engine's accounted input instead. Run-end encoded and union scalars also
/// cannot expand safely for every batch size, including zero rows.
fn scalar_value_type_is_safe(dt: &DataType) -> bool {
    match dt {
        DataType::Null
        | DataType::Boolean
        | DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView => true,
        DataType::FixedSizeBinary(width) => (0..=32).contains(width),
        _ => dt.is_primitive(),
    }
}

#[derive(Debug)]
pub(crate) struct RestoreFilter {
    pub(crate) inner: Arc<dyn PartitionMaskExtractor>,
    pub(crate) projector: Arc<Projector>,
    pub(crate) indices: Vec<usize>,
}

impl PartitionMaskExtractor for RestoreFilter {
    fn required_mask(&self) -> u64 {
        self.inner.required_mask()
    }
    fn min_partition_rows(&self) -> usize {
        self.inner.min_partition_rows()
    }
    fn max_partition_rows(&self) -> Option<usize> {
        self.inner.max_partition_rows()
    }
    fn referenced_columns(&self) -> Vec<usize> {
        self.indices.clone()
    }
    fn display_summary(&self) -> String {
        format!("projected({})", self.inner.display_summary())
    }
    fn accumulate_batch(
        &self,
        batch: &RecordBatch,
        group_ids: &[usize],
        masks: &mut [u64],
    ) -> Result<()> {
        self.inner.accumulate_batch(
            &self.projector.project_batch(batch)?,
            group_ids,
            masks,
        )
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<crate::proto::EncodedPartitionMaskExtractor>> {
        Ok(Some(crate::proto::encode_restore_filter(self, ctx)?))
    }
}

impl PayloadProjection {
    pub(super) fn restore_stream(
        &self,
        inner: SendableGroupedBatchStream,
    ) -> SendableGroupedBatchStream {
        Box::pin(RestoreStream {
            inner,
            projector: Arc::clone(&self.projector),
        })
    }
}

struct RestoreStream {
    inner: SendableGroupedBatchStream,
    projector: Arc<Projector>,
}

impl Stream for RestoreStream {
    type Item = Result<GroupedBatch>;
    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx).map(|item| {
            item.map(|item| {
                let mut group = item?;
                group.batch = self.projector.project_batch(&group.batch)?;
                Ok(group)
            })
        })
    }
}

impl GroupedBatchStream for RestoreStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(self.projector.output_schema())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{BooleanArray, Int32Array};
    use datafusion::arrow::datatypes::{Field, Schema, UnionFields, UnionMode};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::execution::TaskContext;
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::physical_expr::projection::ProjectionExpr;
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::physical_plan::projection::ProjectionExec;
    use futures::TryStreamExt;

    use crate::{BooleanColumnsMaskFilter, HashGroupedOrderConfig};

    #[tokio::test]
    async fn payload_bounds_literal_expansion_for_filter_and_stream() -> Result<()> {
        let rows = 8192;
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int32, false),
            Field::new("flag", DataType::Boolean, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![0; rows])),
                Arc::new(BooleanArray::from(vec![true; rows])),
            ],
        )?;
        let source: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
            MemorySourceConfig::try_new(&[vec![batch]], schema, None)?,
        );
        for filtered in [false, true] {
            for (width, accepted) in [(32, true), (1024 * 1024, false)] {
                let literal: Arc<dyn PhysicalExpr> =
                    Arc::new(Literal::new(ScalarValue::FixedSizeBinary(width, None)));
                let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new("key", 0));
                let flag: Arc<dyn PhysicalExpr> = Arc::new(Column::new("flag", 1));
                let input = Arc::new(ProjectionExec::try_new(
                    vec![
                        (Arc::clone(&literal), "nil".into()),
                        (Arc::clone(&key), "key".into()),
                        (Arc::clone(&flag), "flag".into()),
                    ],
                    Arc::clone(&source),
                )?);
                let mut group = HashGroupedOrderExec::try_new(
                    input,
                    vec![Arc::new(Column::new("key", 1))],
                    vec![],
                    HashGroupedOrderConfig {
                        target_batch_size: Some(rows),
                        ..Default::default()
                    },
                )?;
                if filtered {
                    group = group.with_partition_filter(Arc::new(
                        BooleanColumnsMaskFilter::try_new([2])?,
                    ))?;
                }
                let restore = ProjectionExprs::new([
                    ProjectionExpr::new(literal, "nil"),
                    ProjectionExpr::new(key, "key"),
                    ProjectionExpr::new(flag, "flag"),
                ]);
                let narrowed =
                    group.try_narrow_payload(Arc::clone(&source), &[1, 2], &restore)?;
                assert_eq!(narrowed.is_some(), accepted);
                // Refuse the potential 8 GiB expansion before either restoring
                // path can run; the small-width control exercises both paths.
                let Some(narrowed) = narrowed else {
                    continue;
                };
                if filtered {
                    assert_eq!(
                        narrowed.partition_filter().unwrap().referenced_columns(),
                        vec![1]
                    );
                }
                let pool: Arc<dyn MemoryPool> =
                    Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
                let runtime = RuntimeEnvBuilder::new()
                    .with_memory_pool(Arc::clone(&pool))
                    .build_arc()?;
                let context = Arc::new(TaskContext::default().with_runtime(runtime));
                let mut stream = narrowed.execute_grouped(0, context)?;
                let mut emitted = 0;
                while let Some(group) = stream.try_next().await? {
                    assert_eq!(
                        group.batch.column(0).null_count(),
                        group.batch.num_rows()
                    );
                    assert_eq!(group.batch.num_columns(), 3);
                    emitted += group.batch.num_rows();
                }
                assert_eq!(emitted, rows);
                drop(stream);
                assert_eq!(pool.reserved(), 0);
            }
        }
        Ok(())
    }

    #[test]
    fn payload_rejects_run_end_encoded_null_literal() -> Result<()> {
        let run_ends = Arc::new(Field::new("run_ends", DataType::Int16, false));
        let values = Arc::new(Field::new("values", DataType::Int32, true));
        let run_null = ScalarValue::RunEndEncoded(
            run_ends,
            values,
            Box::new(ScalarValue::Int32(None)),
        );
        assert!(run_null.is_null());
        for (value, accepted) in [(run_null, false), (ScalarValue::Int32(None), true)] {
            let source: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::new(
                Schema::new(vec![Field::new("key", DataType::Int32, false)]),
            )));
            let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new("key", 0));
            let literal: Arc<dyn PhysicalExpr> = Arc::new(Literal::new(value));
            let input: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
                vec![
                    (Arc::clone(&key), "key".to_string()),
                    (Arc::clone(&literal), "payload".to_string()),
                ],
                source,
            )?);
            let narrowed = Arc::new(ProjectionExec::try_new(
                vec![(Arc::clone(&key), "key".to_string())],
                Arc::clone(&input),
            )?);
            let group = HashGroupedOrderExec::try_new(
                input,
                vec![Arc::clone(&key)],
                vec![],
                Default::default(),
            )?;
            let restore = ProjectionExprs::new([
                ProjectionExpr::new(key, "key"),
                ProjectionExpr::new(literal, "payload"),
            ]);
            assert_eq!(
                group
                    .try_narrow_payload(narrowed, &[0], &restore)?
                    .is_some(),
                accepted,
            );
        }
        Ok(())
    }

    #[test]
    fn scalar_safety_checks_nested_children() -> Result<()> {
        let unsafe_types = [
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int16, false)),
                Arc::new(Field::new("values", DataType::Int32, true)),
            ),
            DataType::Union(
                UnionFields::try_new([0], [Field::new("value", DataType::Int32, true)])?,
                UnionMode::Sparse,
            ),
        ];
        for dt in unsafe_types {
            let field = Arc::new(Field::new("item", dt.clone(), true));
            for nested in [
                dt.clone(),
                DataType::List(Arc::clone(&field)),
                DataType::LargeList(Arc::clone(&field)),
                DataType::ListView(Arc::clone(&field)),
                DataType::LargeListView(Arc::clone(&field)),
                DataType::FixedSizeList(Arc::clone(&field), 1),
                DataType::Struct(vec![Arc::clone(&field)].into()),
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(
                            vec![
                                Field::new("key", DataType::Int32, false),
                                Field::new("value", dt.clone(), true),
                            ]
                            .into(),
                        ),
                        false,
                    )),
                    false,
                ),
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(dt)),
            ] {
                assert!(!scalar_value_type_is_safe(&nested), "{nested}");
            }
        }
        let field = Arc::new(Field::new("item", DataType::Int32, true));
        for dt in [
            DataType::List(Arc::clone(&field)),
            DataType::FixedSizeList(Arc::clone(&field), 1024 * 1024),
            DataType::Struct(vec![field].into()),
            DataType::FixedSizeBinary(33),
            DataType::FixedSizeBinary(1024 * 1024),
        ] {
            assert!(!scalar_value_type_is_safe(&dt), "{dt}");
        }
        assert!(scalar_value_type_is_safe(&DataType::Int32));
        assert!(scalar_value_type_is_safe(&DataType::FixedSizeBinary(32)));
        Ok(())
    }
}
