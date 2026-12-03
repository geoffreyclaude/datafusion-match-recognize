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

use std::sync::Arc;
use std::time::Duration;

use datafusion::arrow::array::{
    Array, BooleanArray, Float64Array, Int32Array, UInt64Array,
};
use datafusion::arrow::compute::SortOptions;
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result, ScalarValue, plan_err};
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::TaskContext;
use datafusion::execution::config::SessionConfig;
use datafusion::physical_expr::expressions::{Column, Literal};
use datafusion::physical_expr::projection::{ProjectionExpr, ProjectionExprs};
use datafusion::physical_expr::{Partitioning, PhysicalExpr};
use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::proto::{
    ExecutionPlanDecodeCtx, ExecutionPlanEncodeCtx, ProtoDecoderRegistry,
};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties, collect};
use datafusion_hash_grouped_order::proto::{
    EncodedPartitionMaskExtractor, ExtensionPartitionMaskExtractorFromProto,
    extension_partition_mask_extractor, partition_mask_extractor_names, register_proto,
    register_session_proto,
};
use datafusion_hash_grouped_order::{
    BooleanColumnsMaskFilter, BoundedPartitionFilter, CooperativeBudget, GroupEmitOrder,
    HashGroupedOrderConfig, HashGroupedOrderExec, InputOrderHint, PackedMaskColumnFilter,
    PartitionMaskExtractor, SpillConfig,
};
use datafusion_proto::bytes::{
    physical_plan_from_bytes_with_proto_converter,
    physical_plan_to_bytes_with_proto_converter,
};
use datafusion_proto::physical_plan::{
    DeduplicatingProtoConverter, DefaultPhysicalExtensionCodec,
    DefaultPhysicalProtoConverter, PhysicalProtoConverterExtension,
};

fn task_ctx_with_proto() -> Arc<TaskContext> {
    let mut config = SessionConfig::new();
    register_session_proto(&mut config).expect("register_session_proto");
    Arc::new(TaskContext::default().with_session_config(config))
}

fn col(name: &str, idx: usize) -> Arc<dyn PhysicalExpr> {
    Arc::new(Column::new(name, idx))
}

fn sort_asc(name: &str, idx: usize) -> PhysicalSortExpr {
    PhysicalSortExpr::new_default(col(name, idx))
}

fn mem_source(schema: SchemaRef, batch: RecordBatch) -> Result<Arc<dyn ExecutionPlan>> {
    Ok(DataSourceExec::from_data_source(
        MemorySourceConfig::try_new(&[vec![batch]], schema, None)?,
    ))
}

fn round_trip_with(
    plan: Arc<dyn ExecutionPlan>,
    ctx: &TaskContext,
    converter: &dyn PhysicalProtoConverterExtension,
) -> Result<Arc<dyn ExecutionPlan>> {
    let codec = DefaultPhysicalExtensionCodec {};
    let bytes = physical_plan_to_bytes_with_proto_converter(plan, &codec, converter)?;
    physical_plan_from_bytes_with_proto_converter(&bytes, ctx, &codec, converter)
}

fn round_trip_both(
    plan: &Arc<dyn ExecutionPlan>,
    ctx: &TaskContext,
) -> Result<[Arc<dyn ExecutionPlan>; 2]> {
    Ok([
        round_trip_with(Arc::clone(plan), ctx, &DefaultPhysicalProtoConverter {})?,
        round_trip_with(Arc::clone(plan), ctx, &DeduplicatingProtoConverter {})?,
    ])
}

/// Prepends a constant boolean column `c` before `source`'s columns, builds a
/// `HashGroupedOrderExec`, and narrows its payload back onto `source`.
fn narrow_with_const(
    source: Arc<dyn ExecutionPlan>,
    key_col: usize,
    order_col: usize,
    emit_order: GroupEmitOrder,
    filter: Option<Arc<dyn PartitionMaskExtractor>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = source.schema();
    let const_expr: Arc<dyn PhysicalExpr> =
        Arc::new(Literal::new(ScalarValue::Boolean(Some(true))));
    let mut wide_proj = vec![(Arc::clone(&const_expr), "c".into())];
    let mut restore_exprs = vec![ProjectionExpr::new(const_expr, "c")];
    for (idx, field) in schema.fields().iter().enumerate() {
        let col: Arc<dyn PhysicalExpr> = Arc::new(Column::new(field.name(), idx));
        wide_proj.push((Arc::clone(&col), field.name().clone()));
        restore_exprs.push(ProjectionExpr::new(col, field.name()));
    }
    let wide_input: Arc<dyn ExecutionPlan> =
        Arc::new(ProjectionExec::try_new(wide_proj, Arc::clone(&source))?);
    let mut hgo = HashGroupedOrderExec::try_new(
        wide_input,
        vec![col(schema.field(key_col).name(), key_col + 1)],
        vec![sort_asc(schema.field(order_col).name(), order_col + 1)],
        HashGroupedOrderConfig {
            emit_order,
            ..Default::default()
        },
    )?;
    if let Some(f) = filter {
        hgo = hgo.with_partition_filter(f)?;
    }
    let retained: Vec<usize> = (1..=schema.fields().len()).collect();
    let restore = ProjectionExprs::new(restore_exprs);
    Ok(Arc::new(
        hgo.try_narrow_payload(source, &retained, &restore)?
            .expect("narrowing should succeed"),
    ))
}

#[test]
fn hash_grouped_order_full_config_round_trip() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k1", DataType::Int32, false),
        Field::new("k2", DataType::Utf8, true),
        Field::new("ts", DataType::Int64, false),
    ]));
    let custom_config = HashGroupedOrderConfig {
        emit_order: GroupEmitOrder::PartitionKeyOrder,
        input_order_hint: InputOrderHint::Linear,
        target_batch_size: Some(2048),
        spill: SpillConfig {
            radix_buckets: 32,
            max_spill_depth: 5,
            spill_buffer_rows: 1024,
            heavy_hitter_fraction: 0.625,
        },
        cooperative: CooperativeBudget {
            rows_per_quantum: 512,
            poll_time_slice: Some(Duration::MAX),
            yield_every_quantum: true,
        },
    };
    let sort_options = vec![SortOptions::new(true, true), SortOptions::new(false, false)];
    let exec: Arc<dyn ExecutionPlan> =
        Arc::new(HashGroupedOrderExec::try_new_with_sort_options(
            Arc::new(EmptyExec::new(Arc::clone(&schema))),
            vec![col("k1", 0), col("k2", 1)],
            sort_options.clone(),
            vec![PhysicalSortExpr::new(
                col("ts", 2),
                SortOptions::new(true, false),
            )],
            custom_config.clone(),
            None,
        )?);

    let ctx = task_ctx_with_proto();
    for decoded in round_trip_both(&exec, &ctx)? {
        let dec = decoded.downcast_ref::<HashGroupedOrderExec>().unwrap();
        assert_eq!(dec.config(), &custom_config);
        assert_eq!(dec.partition_sort_options(), sort_options.as_slice());
        assert_eq!(dec.partition_by().len(), 2);
        assert_eq!(dec.order_by()[0].options, SortOptions::new(true, false));
        assert!(dec.partition_filter().is_none());
        assert_eq!(dec.schema(), exec.schema());
        assert_eq!(decoded.output_ordering(), exec.output_ordering());
    }

    // Also verify poll_time_slice: None and target_batch_size: None.
    let none_config = HashGroupedOrderConfig {
        cooperative: CooperativeBudget {
            poll_time_slice: None,
            ..Default::default()
        },
        ..Default::default()
    };
    let exec_none: Arc<dyn ExecutionPlan> = Arc::new(HashGroupedOrderExec::try_new(
        Arc::new(EmptyExec::new(schema)),
        vec![Arc::new(Column::new("k1", 0))],
        vec![],
        none_config.clone(),
    )?);
    for decoded in round_trip_both(&exec_none, &ctx)? {
        let dec = decoded.downcast_ref::<HashGroupedOrderExec>().unwrap();
        assert_eq!(dec.config(), &none_config);
    }
    Ok(())
}

#[tokio::test]
async fn canonical_float_key_round_trips_in_exec_and_repartition() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("fk", DataType::Float64, true),
        Field::new("ts", DataType::Int32, false),
    ]));
    // -0.0, +0.0, two distinct NaN bit patterns, and NULL test canonical grouping.
    let nan1 = f64::from_bits(0x7ff8_0000_0000_0001);
    let nan2 = f64::from_bits(0xfff8_0000_0000_0002);
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Float64Array::from(vec![
                Some(-0.0),
                Some(nan1),
                Some(0.0),
                Some(nan2),
                None,
                None,
            ])),
            Arc::new(Int32Array::from(vec![20, 40, 10, 30, 60, 50])),
        ],
    )?;
    let source = mem_source(schema, batch)?;
    let hgo = Arc::new(HashGroupedOrderExec::try_new(
        Arc::clone(&source),
        vec![col("fk", 0)],
        vec![sort_asc("ts", 1)],
        HashGroupedOrderConfig {
            emit_order: GroupEmitOrder::PartitionKeyOrder,
            ..Default::default()
        },
    )?);
    let canonical_key = Arc::clone(&hgo.partition_by()[0]);
    assert!(
        canonical_key
            .to_string()
            .starts_with("canonical_float_group(")
    );

    let ctx = task_ctx_with_proto();
    // Standalone CanonicalFloatKey inside RepartitionExec(Hash).
    let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
        Arc::clone(&source),
        Partitioning::Hash(vec![canonical_key], 4),
    )?);
    for decoded in round_trip_both(&repart, &ctx)? {
        match decoded.output_partitioning() {
            Partitioning::Hash(exprs, 4) => {
                assert_eq!(exprs.len(), 1);
                assert_eq!(exprs[0].to_string(), "canonical_float_group(fk@0)");
            }
            other => panic!("expected Hash(4), got {other:?}"),
        }
    }

    // HashGroupedOrderExec parity.
    let hgo_plan: Arc<dyn ExecutionPlan> = hgo;
    let expected = collect(Arc::clone(&hgo_plan), Arc::clone(&ctx)).await?;
    for decoded in round_trip_both(&hgo_plan, &ctx)? {
        assert_eq!(
            decoded
                .downcast_ref::<HashGroupedOrderExec>()
                .unwrap()
                .partition_by()[0]
                .to_string(),
            "canonical_float_group(fk@0)"
        );
        let actual = collect(decoded, Arc::clone(&ctx)).await?;
        assert_eq!(expected.len(), actual.len());
        for (exp, act) in expected.iter().zip(actual.iter()) {
            assert_eq!(exp.column(1), act.column(1));
        }
    }

    // Narrowed payload with CanonicalFloatKey.
    let narrowed =
        narrow_with_const(source, 0, 1, GroupEmitOrder::PartitionKeyOrder, None)?;
    for decoded in round_trip_both(&narrowed, &ctx)? {
        assert_eq!(decoded.output_ordering(), narrowed.output_ordering());
        assert_eq!(
            decoded
                .downcast_ref::<HashGroupedOrderExec>()
                .unwrap()
                .output_group_keys()[0]
                .to_string(),
            "canonical_float_group(fk@1)"
        );
    }
    Ok(())
}

#[tokio::test]
async fn built_in_filters_round_trip_with_execution_parity() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("ts", DataType::Int32, false),
        Field::new("flag_a", DataType::Boolean, true),
        Field::new("flag_b", DataType::Boolean, true),
        Field::new("mask", DataType::UInt64, true),
    ]));
    // k=1: 3 rows (both flags, mask 0x3); k=2: 2 rows (flag_a only, 0x1); k=3: 1 row (both, 0x3).
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 1, 2, 2, 3])),
            Arc::new(Int32Array::from(vec![30, 10, 20, 2, 1, 5])),
            Arc::new(BooleanArray::from(vec![
                Some(true),
                Some(false),
                None,
                Some(true),
                Some(false),
                Some(true),
            ])),
            Arc::new(BooleanArray::from(vec![
                Some(false),
                Some(true),
                Some(false),
                Some(false),
                None,
                Some(true),
            ])),
            Arc::new(UInt64Array::from(vec![
                Some(0x1),
                Some(0x2),
                None,
                Some(0x1),
                Some(0x1),
                Some(0x3),
            ])),
        ],
    )?;
    let source = mem_source(schema, batch)?;
    let bool_f = || Arc::new(BooleanColumnsMaskFilter::try_new([2, 3]).unwrap());
    let pack_f = || Arc::new(PackedMaskColumnFilter::try_new(4, 0x3).unwrap());
    let filters: Vec<Arc<dyn PartitionMaskExtractor>> = vec![
        bool_f(),
        pack_f(),
        BoundedPartitionFilter::wrap(None, 2, Some(2)).unwrap(),
        BoundedPartitionFilter::wrap(Some(bool_f()), 2, Some(4)).unwrap(),
        BoundedPartitionFilter::wrap(Some(pack_f()), 2, None).unwrap(),
    ];

    let format_entry =
        |plan: &Arc<dyn ExecutionPlan>, batches: &[RecordBatch]| -> String {
            let f = plan
                .downcast_ref::<HashGroupedOrderExec>()
                .unwrap()
                .partition_filter()
                .unwrap();
            let rows: Vec<String> = batches
                .iter()
                .flat_map(|b| {
                    let ks = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                    let ts = b.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
                    (0..b.num_rows())
                        .map(move |r| format!("({}, {})", ks.value(r), ts.value(r)))
                })
                .collect();
            format!(
                "{} | cols={:?} bounds=({}, {:?}) => [{}]",
                f.display_summary(),
                f.referenced_columns(),
                f.min_partition_rows(),
                f.max_partition_rows(),
                rows.join(", "),
            )
        };

    let ctx = task_ctx_with_proto();
    let mut transcript = Vec::new();
    for filter in filters {
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            HashGroupedOrderExec::try_new(
                Arc::clone(&source),
                vec![col("k", 0)],
                vec![sort_asc("ts", 1)],
                HashGroupedOrderConfig {
                    emit_order: GroupEmitOrder::PartitionKeyOrder,
                    ..Default::default()
                },
            )?
            .with_partition_filter(filter)?,
        );
        let expected = collect(Arc::clone(&plan), Arc::clone(&ctx)).await?;
        let orig_line = format_entry(&plan, &expected);
        for decoded in round_trip_both(&plan, &ctx)? {
            let actual = collect(Arc::clone(&decoded), Arc::clone(&ctx)).await?;
            assert_eq!(format_entry(&decoded, &actual), orig_line);
            assert_eq!(actual, expected);
        }
        transcript.push(orig_line);
    }
    assert_eq!(
        transcript.join("\n"),
        "\
required_bool_cols=[#2,#3] | cols=[2, 3] bounds=(1, None) => [(1, 10), (1, 20), (1, 30), (3, 5)]
packed_mask_col=#4, mask=0x3 | cols=[4] bounds=(1, None) => [(1, 10), (1, 20), (1, 30), (3, 5)]
rows=2..=2 | cols=[] bounds=(2, Some(2)) => [(2, 1), (2, 2)]
required_bool_cols=[#2,#3], rows=2..=4 | cols=[2, 3] bounds=(2, Some(4)) => [(1, 10), (1, 20), (1, 30)]
packed_mask_col=#4, mask=0x3, rows>=2 | cols=[4] bounds=(2, None) => [(1, 10), (1, 20), (1, 30)]"
    );
    Ok(())
}

#[tokio::test]
async fn narrowed_payload_projection_and_restore_filter_round_trip() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("ts", DataType::Int32, false),
        Field::new("flag", DataType::Boolean, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 2, 2])),
            Arc::new(Int32Array::from(vec![20, 10, 40, 30])),
            Arc::new(BooleanArray::from(vec![true, false, false, false])),
        ],
    )?;
    let source = mem_source(schema, batch)?;
    let plan = narrow_with_const(
        source,
        0,
        1,
        GroupEmitOrder::PartitionKeyOrder,
        Some(Arc::new(BooleanColumnsMaskFilter::try_new([3])?)),
    )?;

    let ctx = task_ctx_with_proto();
    let expected = collect(Arc::clone(&plan), Arc::clone(&ctx)).await?;
    assert_eq!(expected.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
    let collect_grouped = |hgo: &HashGroupedOrderExec| {
        let stream = hgo.execute_grouped(0, Arc::clone(&ctx));
        async move {
            let grouped: Vec<_> = futures::TryStreamExt::try_collect(stream?).await?;
            Ok::<_, DataFusionError>(
                grouped
                    .into_iter()
                    .map(|g| (g.batch, g.partition_ranges))
                    .collect::<Vec<_>>(),
            )
        }
    };
    let orig = plan.downcast_ref::<HashGroupedOrderExec>().unwrap();
    let expected_grouped = collect_grouped(orig).await?;

    for decoded in round_trip_both(&plan, &ctx)? {
        let dec = decoded.downcast_ref::<HashGroupedOrderExec>().unwrap();
        assert_eq!(dec.schema(), orig.schema());
        assert_eq!(dec.input().schema(), orig.input().schema());
        assert_eq!(decoded.output_ordering(), plan.output_ordering());
        assert_eq!(
            dec.output_group_keys()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            orig.output_group_keys()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
        );
        assert_eq!(dec.output_group_order(), orig.output_group_order());
        assert_eq!(
            dec.partition_filter().unwrap().referenced_columns(),
            vec![2]
        );
        assert_eq!(
            dec.partition_filter().unwrap().display_summary(),
            orig.partition_filter().unwrap().display_summary()
        );
        assert_eq!(
            expected,
            collect(Arc::clone(&decoded), Arc::clone(&ctx)).await?
        );
        assert_eq!(expected_grouped, collect_grouped(dec).await?);
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CustomEvenIntFilter {
    col_idx: usize,
    expected_col_name: String,
}

impl PartitionMaskExtractor for CustomEvenIntFilter {
    fn required_mask(&self) -> u64 {
        1
    }

    fn accumulate_batch(
        &self,
        batch: &RecordBatch,
        group_ids: &[usize],
        group_masks: &mut [u64],
    ) -> Result<()> {
        let arr = batch
            .column(self.col_idx)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        for (row, &gid) in group_ids.iter().enumerate() {
            if !arr.is_null(row) && arr.value(row) % 2 == 0 {
                group_masks[gid] |= 1;
            }
        }
        Ok(())
    }

    fn display_summary(&self) -> String {
        format!("custom_even(#{}:{})", self.col_idx, self.expected_col_name)
    }

    fn referenced_columns(&self) -> Vec<usize> {
        vec![self.col_idx]
    }

    fn try_to_proto(
        &self,
        _ctx: &ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<EncodedPartitionMaskExtractor>> {
        let mut payload = (self.col_idx as u64).to_le_bytes().to_vec();
        payload.extend_from_slice(self.expected_col_name.as_bytes());
        Ok(Some(extension_partition_mask_extractor::<Self>(payload)))
    }
}

impl ExtensionPartitionMaskExtractorFromProto for CustomEvenIntFilter {
    const NAME: &'static str = "test-crate.CustomEvenIntFilter";

    fn try_from_proto(
        payload: &[u8],
        input_schema: &Schema,
        _ctx: &ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn PartitionMaskExtractor>> {
        let col_idx = u64::from_le_bytes(payload[..8].try_into().unwrap()) as usize;
        let expected_col_name = std::str::from_utf8(&payload[8..])
            .map_err(|e| DataFusionError::Plan(e.to_string()))?
            .to_string();
        // Confirms `input_schema` is the restored schema when wrapped in RestoreFilter.
        let actual = input_schema
            .fields()
            .get(col_idx)
            .map(|f| f.name().as_str());
        if actual != Some(expected_col_name.as_str()) {
            return plan_err!(
                "schema mismatch at col {col_idx}: expected '{expected_col_name}', got {actual:?}"
            );
        }
        Ok(Arc::new(Self {
            col_idx,
            expected_col_name,
        }))
    }
}

#[derive(Debug)]
struct UnserializableFilter;

impl PartitionMaskExtractor for UnserializableFilter {
    fn required_mask(&self) -> u64 {
        1
    }
    fn accumulate_batch(
        &self,
        _: &RecordBatch,
        _: &[usize],
        _: &mut [u64],
    ) -> Result<()> {
        Ok(())
    }
    fn display_summary(&self) -> String {
        "unserializable".into()
    }
    fn referenced_columns(&self) -> Vec<usize> {
        vec![0]
    }
}

#[tokio::test]
async fn custom_partition_mask_extractor_registry_and_error_paths() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("val", DataType::Int32, false),
    ]));
    // k=1 has even val (2); k=2 has only odd vals (1, 3).
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 2, 2])),
            Arc::new(Int32Array::from(vec![5, 2, 1, 3])),
        ],
    )?;
    let source = mem_source(schema, batch)?;

    // Wrap custom filter in both RestoreFilter and BoundedPartitionFilter.
    let custom_filter = BoundedPartitionFilter::wrap(
        Some(Arc::new(CustomEvenIntFilter {
            col_idx: 2,
            expected_col_name: "val".into(),
        })),
        2,
        None,
    )
    .unwrap();
    let plan = narrow_with_const(
        Arc::clone(&source),
        0,
        1,
        GroupEmitOrder::Unordered,
        Some(custom_filter),
    )?;

    // 1. Unregistered custom extractor fails naming the extractor.
    let base_ctx = task_ctx_with_proto();
    let err = round_trip_with(
        Arc::clone(&plan),
        &base_ctx,
        &DefaultPhysicalProtoConverter {},
    )
    .unwrap_err();
    assert!(err.to_string().contains(CustomEvenIntFilter::NAME), "{err}");

    // 2. Registering (including idempotent re-registration) enables round-trip parity.
    let mut config = SessionConfig::new();
    config.update_extension(|reg: &mut ProtoDecoderRegistry| {
        register_proto(reg)?;
        CustomEvenIntFilter::register_proto(reg)?;
        CustomEvenIntFilter::register_proto(reg)?;
        Ok::<(), DataFusionError>(())
    })?;
    let reg = config.get_extension::<ProtoDecoderRegistry>().unwrap();
    let names: Vec<_> = partition_mask_extractor_names(reg.as_ref()).collect();
    assert_eq!(names, vec![CustomEvenIntFilter::NAME]);

    let custom_ctx = Arc::new(TaskContext::default().with_session_config(config));
    let expected = collect(Arc::clone(&plan), Arc::clone(&custom_ctx)).await?;
    assert_eq!(expected.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
    for decoded in round_trip_both(&plan, &custom_ctx)? {
        assert_eq!(decoded.output_ordering(), plan.output_ordering());
        assert_eq!(expected, collect(decoded, Arc::clone(&custom_ctx)).await?);
    }

    // 3. Narrowed payload over Hash-partitioned input preserves partitioning and ordering.
    let hashed: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
        Arc::clone(&source),
        Partitioning::Hash(vec![Arc::new(Column::new("k", 0))], 4),
    )?);
    let hashed_narrowed =
        narrow_with_const(hashed, 0, 1, GroupEmitOrder::PartitionKeyOrder, None)?;
    for decoded in round_trip_both(&hashed_narrowed, &base_ctx)? {
        assert_eq!(
            decoded.output_partitioning(),
            hashed_narrowed.output_partitioning()
        );
        assert_eq!(decoded.output_ordering(), hashed_narrowed.output_ordering());
    }

    // 4. Unserializable filter returns NotImplemented naming the filter.
    let unserializable: Arc<dyn ExecutionPlan> = Arc::new(
        HashGroupedOrderExec::try_new(
            source,
            vec![Arc::new(Column::new("k", 0))],
            vec![],
            HashGroupedOrderConfig::default(),
        )?
        .with_partition_filter(Arc::new(UnserializableFilter))?,
    );
    let err = physical_plan_to_bytes_with_proto_converter(
        unserializable,
        &DefaultPhysicalExtensionCodec {},
        &DefaultPhysicalProtoConverter {},
    )
    .unwrap_err();
    assert!(
        matches!(err, DataFusionError::NotImplemented(ref msg) if msg.contains("unserializable")),
        "{err}"
    );
    Ok(())
}
