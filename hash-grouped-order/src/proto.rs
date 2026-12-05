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

//! Protobuf serialization and [`ProtoDecoderRegistry`] integration for
//! [`HashGroupedOrderExec`], its internal float grouping expression, and
//! [`PartitionMaskExtractor`] extensions.
//!
//! # Trust model
//!
//! Like `datafusion-proto`, this codec is **trusted-encoder internal
//! coordinator-to-worker plan transport**, not an adversarial input boundary
//! for untrusted external bytes. Decoders enforce lightweight structural
//! invariants (required fields, `usize` conversions, normal operator/filter
//! constructors) and assume payloads were produced by a compatible trusted
//! planner/encoder. Do not re-add redundant semantic, type, or depth
//! re-validation passes on the decode path.
//!
//! Register decoders on a DataFusion session via:
//!
//! ```rust,no_run
//! use datafusion::prelude::SessionConfig;
//! use datafusion_hash_grouped_order::proto::register_proto;
//!
//! let mut config = SessionConfig::new();
//! config.update_extension(register_proto).unwrap();
//! ```

use std::sync::Arc;
use std::time::Duration;

use datafusion::arrow::datatypes::Schema;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::common::{
    Result, internal_err, not_impl_err, plan_datafusion_err, plan_err,
};
use datafusion::execution::config::SessionConfig;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::projection::{ProjectionExpr, ProjectionExprs};
use datafusion::physical_expr::proto::ExtensionExprFromProto;
use datafusion::physical_expr_common::sort_expr::{
    PhysicalSortExpr, sort_exprs_try_from_proto, sort_exprs_try_to_proto,
};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::proto::{
    ExecutionPlanDecodeCtx, ExecutionPlanEncodeCtx, ExtensionPlanFromProto,
    ProtoDecoderRegistry,
};
use datafusion_proto::protobuf::physical_plan_node::PhysicalPlanType;
use datafusion_proto::protobuf::{
    PhysicalExprNode, PhysicalPlanNode, PhysicalSortExprNode,
};
use prost::{Enumeration, Message, Oneof};

use crate::HashGroupedOrderExec;
use crate::config::{
    CooperativeBudget, GroupEmitOrder, HashGroupedOrderConfig, InputOrderHint,
    SpillConfig,
};
use crate::exec::{CanonicalFloatKey, PayloadProjection, RestoreFilter};
use crate::filter::{
    BooleanColumnsMaskFilter, BoundedPartitionFilter, PackedMaskColumnFilter,
    PartitionMaskExtractor,
};

/// Opaque protobuf payload produced by [`PartitionMaskExtractor::try_to_proto`].
///
/// External extractors construct this value with
/// [`extension_partition_mask_extractor`], which stamps
/// [`ExtensionPartitionMaskExtractorFromProto::NAME`] automatically so the wire
/// name and registry key cannot drift apart.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedPartitionMaskExtractor(ProtoPartitionMaskKind);

/// Wire name and protobuf decoder for an external [`PartitionMaskExtractor`].
///
/// Mirrors DataFusion's [`ExtensionPlanFromProto`] and [`ExtensionExprFromProto`],
/// storing decoders in the same session-scoped [`ProtoDecoderRegistry`] keyed by
/// `(TypeId::of::<dyn PartitionMaskExtractor>(), NAME)`.
pub trait ExtensionPartitionMaskExtractorFromProto:
    PartitionMaskExtractor + Sized + 'static
{
    /// Crate-namespaced wire name (e.g. `"my-crate.MyPartitionFilter"`).
    const NAME: &'static str;

    /// Rebuild this extractor from its serialized `payload` against the
    /// `input_schema` of batches passed to
    /// [`PartitionMaskExtractor::accumulate_batch`].
    fn try_from_proto(
        payload: &[u8],
        input_schema: &Schema,
        ctx: &ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn PartitionMaskExtractor>>;

    /// Register this extractor's decoder in `registry` under [`Self::NAME`].
    fn register_proto(registry: &mut ProtoDecoderRegistry) -> Result<()> {
        registry.register_decoder::<
            dyn PartitionMaskExtractor,
            Self,
            PartitionMaskExtractorDecoder,
        >(Self::NAME, Self::try_from_proto)
    }
}

type PartitionMaskExtractorDecoder = fn(
    &[u8],
    &Schema,
    &ExecutionPlanDecodeCtx<'_>,
) -> Result<Arc<dyn PartitionMaskExtractor>>;

/// Stamp `payload` with `T`'s [`ExtensionPartitionMaskExtractorFromProto::NAME`].
pub fn extension_partition_mask_extractor<T: ExtensionPartitionMaskExtractorFromProto>(
    payload: Vec<u8>,
) -> EncodedPartitionMaskExtractor {
    EncodedPartitionMaskExtractor(ProtoPartitionMaskKind::Extension(
        ProtoExtensionPartitionMaskExtractor {
            name: T::NAME.to_string(),
            payload,
        },
    ))
}

/// Every external [`PartitionMaskExtractor`] name registered in `registry`, in
/// arbitrary order.
pub fn partition_mask_extractor_names(
    registry: &ProtoDecoderRegistry,
) -> impl Iterator<Item = &str> {
    registry.names::<dyn PartitionMaskExtractor>()
}

/// Register all protobuf decoders owned by `datafusion-hash-grouped-order`
/// ([`HashGroupedOrderExec`] and its internal canonical float grouping key) in
/// `registry`.
///
/// Prefer calling this function (or [`register_session_proto`]) instead of
/// `HashGroupedOrderExec::register_proto` alone so float partition keys decode
/// cleanly as well.
///
/// Built-in [`PartitionMaskExtractor`] implementations in this crate
/// ([`BooleanColumnsMaskFilter`], [`PackedMaskColumnFilter`],
/// [`BoundedPartitionFilter`], and internal payload-restoration filters) decode
/// automatically without separate registration.
pub fn register_proto(registry: &mut ProtoDecoderRegistry) -> Result<()> {
    HashGroupedOrderExec::register_proto(registry)?;
    CanonicalFloatKey::register_proto(registry)?;
    Ok(())
}

/// Convenience wrapper adding [`register_proto`] to `config`'s
/// [`ProtoDecoderRegistry`] extension without overwriting decoders from other
/// crates.
pub fn register_session_proto(config: &mut SessionConfig) -> Result<()> {
    config.update_extension(register_proto)
}

#[derive(Clone, PartialEq, Message)]
struct ProtoHashGroupedOrderExec {
    /// Pairs each `partition_by` expression with its `partition_sort_options`.
    #[prost(message, repeated, tag = "1")]
    partition_by: Vec<PhysicalSortExprNode>,
    #[prost(message, repeated, tag = "2")]
    order_by: Vec<PhysicalSortExprNode>,
    #[prost(message, optional, tag = "3")]
    config: Option<ProtoHashGroupedOrderConfig>,
    #[prost(message, optional, tag = "4")]
    filter: Option<ProtoPartitionMaskExtractor>,
    #[prost(message, optional, tag = "5")]
    payload: Option<ProtoPayloadProjection>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Enumeration)]
#[repr(i32)]
enum ProtoGroupEmitOrder {
    Unordered = 0,
    PartitionKeyOrder = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Enumeration)]
#[repr(i32)]
enum ProtoInputOrderHint {
    Unsorted = 0,
    Linear = 1,
}

#[derive(Clone, PartialEq, Message)]
struct ProtoDuration {
    #[prost(uint64, tag = "1")]
    secs: u64,
    #[prost(uint32, tag = "2")]
    nanos: u32,
}

#[derive(Clone, PartialEq, Message)]
struct ProtoHashGroupedOrderConfig {
    #[prost(enumeration = "ProtoGroupEmitOrder", tag = "1")]
    emit_order: i32,
    #[prost(enumeration = "ProtoInputOrderHint", tag = "2")]
    input_order_hint: i32,
    #[prost(uint64, optional, tag = "3")]
    target_batch_size: Option<u64>,
    #[prost(uint64, tag = "4")]
    radix_buckets: u64,
    #[prost(uint64, tag = "5")]
    max_spill_depth: u64,
    #[prost(uint64, tag = "6")]
    spill_buffer_rows: u64,
    #[prost(double, tag = "7")]
    heavy_hitter_fraction: f64,
    #[prost(uint64, tag = "8")]
    rows_per_quantum: u64,
    #[prost(message, optional, tag = "9")]
    poll_time_slice: Option<ProtoDuration>,
    #[prost(bool, tag = "10")]
    yield_every_quantum: bool,
}

#[derive(Clone, PartialEq, Message)]
struct ProtoProjectionExpr {
    #[prost(message, optional, tag = "1")]
    expr: Option<PhysicalExprNode>,
    #[prost(string, tag = "2")]
    alias: String,
}

#[derive(Clone, PartialEq, Message)]
struct ProtoPayloadProjection {
    #[prost(message, repeated, tag = "1")]
    exprs: Vec<ProtoProjectionExpr>,
}

#[derive(Clone, PartialEq, Message)]
struct ProtoPartitionMaskExtractor {
    #[prost(oneof = "ProtoPartitionMaskKind", tags = "1, 2, 3, 4, 5")]
    kind: Option<ProtoPartitionMaskKind>,
}

#[derive(Clone, PartialEq, Oneof)]
enum ProtoPartitionMaskKind {
    #[prost(message, tag = "1")]
    BooleanColumns(ProtoBooleanColumnsMaskFilter),
    #[prost(message, tag = "2")]
    PackedMask(ProtoPackedMaskColumnFilter),
    #[prost(message, tag = "3")]
    Bounded(Box<ProtoBoundedPartitionFilter>),
    #[prost(message, tag = "4")]
    Restore(Box<ProtoRestoreFilter>),
    #[prost(message, tag = "5")]
    Extension(ProtoExtensionPartitionMaskExtractor),
}

#[derive(Clone, PartialEq, Message)]
struct ProtoExtensionPartitionMaskExtractor {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(bytes = "vec", tag = "2")]
    payload: Vec<u8>,
}

#[derive(Clone, PartialEq, Message)]
struct ProtoBooleanColumnsMaskFilter {
    #[prost(uint64, repeated, tag = "1")]
    required_columns: Vec<u64>,
}

#[derive(Clone, PartialEq, Message)]
struct ProtoPackedMaskColumnFilter {
    #[prost(uint64, tag = "1")]
    mask_column_index: u64,
    #[prost(uint64, tag = "2")]
    required_mask: u64,
}

#[derive(Clone, PartialEq, Message)]
struct ProtoBoundedPartitionFilter {
    #[prost(message, optional, tag = "1")]
    inner: Option<ProtoPartitionMaskExtractor>,
    #[prost(uint64, tag = "2")]
    min_rows: u64,
    #[prost(uint64, optional, tag = "3")]
    max_rows: Option<u64>,
}

#[derive(Clone, PartialEq, Message)]
struct ProtoRestoreFilter {
    #[prost(message, optional, tag = "1")]
    inner: Option<ProtoPartitionMaskExtractor>,
    #[prost(message, repeated, tag = "2")]
    exprs: Vec<ProtoProjectionExpr>,
}

fn required<T>(opt: Option<T>, field: &str) -> Result<T> {
    opt.ok_or_else(|| plan_datafusion_err!("Missing required field '{field}'"))
}

fn decode_msg<M: Message + Default>(bytes: &[u8], name: &str) -> Result<M> {
    M::decode(bytes).map_err(|e| plan_datafusion_err!("Failed to decode {name}: {e}"))
}

fn usize_to_u64(value: usize, field: &str) -> Result<u64> {
    u64::try_from(value)
        .map_err(|_| plan_datafusion_err!("HashGroupedOrderExec {field} exceeds u64"))
}

fn u64_to_usize(value: u64, field: &str) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| plan_datafusion_err!("HashGroupedOrderExec {field} exceeds usize"))
}

fn encode_config(config: &HashGroupedOrderConfig) -> Result<ProtoHashGroupedOrderConfig> {
    let HashGroupedOrderConfig {
        emit_order,
        input_order_hint,
        target_batch_size,
        spill:
            SpillConfig {
                radix_buckets,
                max_spill_depth,
                spill_buffer_rows,
                heavy_hitter_fraction,
            },
        cooperative:
            CooperativeBudget {
                rows_per_quantum,
                poll_time_slice,
                yield_every_quantum,
            },
    } = *config;

    let emit_order = match emit_order {
        GroupEmitOrder::Unordered => ProtoGroupEmitOrder::Unordered,
        GroupEmitOrder::PartitionKeyOrder => ProtoGroupEmitOrder::PartitionKeyOrder,
    } as i32;
    let input_order_hint = match input_order_hint {
        InputOrderHint::Unsorted => ProtoInputOrderHint::Unsorted,
        InputOrderHint::Linear => ProtoInputOrderHint::Linear,
    } as i32;
    let poll_time_slice = poll_time_slice.map(|d| ProtoDuration {
        secs: d.as_secs(),
        nanos: d.subsec_nanos(),
    });

    Ok(ProtoHashGroupedOrderConfig {
        emit_order,
        input_order_hint,
        target_batch_size: target_batch_size
            .map(|size| usize_to_u64(size, "target_batch_size"))
            .transpose()?,
        radix_buckets: usize_to_u64(radix_buckets, "spill.radix_buckets")?,
        max_spill_depth: usize_to_u64(max_spill_depth, "spill.max_spill_depth")?,
        spill_buffer_rows: usize_to_u64(spill_buffer_rows, "spill.spill_buffer_rows")?,
        heavy_hitter_fraction,
        rows_per_quantum: usize_to_u64(rows_per_quantum, "cooperative.rows_per_quantum")?,
        poll_time_slice,
        yield_every_quantum,
    })
}

fn decode_config(proto: ProtoHashGroupedOrderConfig) -> Result<HashGroupedOrderConfig> {
    let emit_order = match ProtoGroupEmitOrder::try_from(proto.emit_order) {
        Ok(ProtoGroupEmitOrder::Unordered) => GroupEmitOrder::Unordered,
        Ok(ProtoGroupEmitOrder::PartitionKeyOrder) => GroupEmitOrder::PartitionKeyOrder,
        Err(_) => {
            return plan_err!(
                "Unknown HashGroupedOrderConfig emit_order variant: {}",
                proto.emit_order
            );
        }
    };
    let input_order_hint = match ProtoInputOrderHint::try_from(proto.input_order_hint) {
        Ok(ProtoInputOrderHint::Unsorted) => InputOrderHint::Unsorted,
        Ok(ProtoInputOrderHint::Linear) => InputOrderHint::Linear,
        Err(_) => {
            return plan_err!(
                "Unknown HashGroupedOrderConfig input_order_hint variant: {}",
                proto.input_order_hint
            );
        }
    };

    let poll_time_slice = proto
        .poll_time_slice
        .map(|d| {
            if d.nanos >= 1_000_000_000 {
                return plan_err!(
                    "HashGroupedOrderConfig poll_time_slice subsec_nanos {} >= 1_000_000_000",
                    d.nanos
                );
            }
            Ok(Duration::new(d.secs, d.nanos))
        })
        .transpose()?;

    let config = HashGroupedOrderConfig {
        emit_order,
        input_order_hint,
        target_batch_size: proto
            .target_batch_size
            .map(|size| u64_to_usize(size, "target_batch_size"))
            .transpose()?,
        spill: SpillConfig {
            radix_buckets: u64_to_usize(proto.radix_buckets, "spill.radix_buckets")?,
            max_spill_depth: u64_to_usize(
                proto.max_spill_depth,
                "spill.max_spill_depth",
            )?,
            spill_buffer_rows: u64_to_usize(
                proto.spill_buffer_rows,
                "spill.spill_buffer_rows",
            )?,
            heavy_hitter_fraction: proto.heavy_hitter_fraction,
        },
        cooperative: CooperativeBudget {
            rows_per_quantum: u64_to_usize(
                proto.rows_per_quantum,
                "cooperative.rows_per_quantum",
            )?,
            poll_time_slice,
            yield_every_quantum: proto.yield_every_quantum,
        },
    };
    config.validate()?;
    Ok(config)
}

fn encode_projection_exprs(
    exprs: &ProjectionExprs,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<Vec<ProtoProjectionExpr>> {
    exprs
        .iter()
        .map(|proj| {
            Ok(ProtoProjectionExpr {
                expr: Some(ctx.encode_expr(&proj.expr)?),
                alias: proj.alias.clone(),
            })
        })
        .collect()
}

fn decode_projection_exprs(
    nodes: &[ProtoProjectionExpr],
    input_schema: &Schema,
    ctx: &ExecutionPlanDecodeCtx<'_>,
) -> Result<ProjectionExprs> {
    let exprs = nodes
        .iter()
        .map(|node| {
            let expr = ctx.decode_required_expr(
                node.expr.as_ref(),
                input_schema,
                "HashGroupedOrderExec.ProjectionExpr",
                "expr",
            )?;
            Ok(ProjectionExpr::new(expr, node.alias.clone()))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(ProjectionExprs::new(exprs))
}

fn encode_partition_filter(
    filter: &dyn PartitionMaskExtractor,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<ProtoPartitionMaskExtractor> {
    let Some(encoded) = filter.try_to_proto(ctx)? else {
        return not_impl_err!(
            "PartitionMaskExtractor '{}' does not implement protobuf serialization",
            filter.display_summary()
        );
    };
    Ok(ProtoPartitionMaskExtractor {
        kind: Some(encoded.0),
    })
}

fn decode_partition_filter(
    proto: ProtoPartitionMaskExtractor,
    input_schema: &Schema,
    ctx: &ExecutionPlanDecodeCtx<'_>,
) -> Result<Arc<dyn PartitionMaskExtractor>> {
    match required(proto.kind, "PartitionMaskExtractor.kind")? {
        ProtoPartitionMaskKind::BooleanColumns(msg) => {
            let cols = msg
                .required_columns
                .into_iter()
                .map(|col| u64_to_usize(col, "BooleanColumnsMaskFilter.required_columns"))
                .collect::<Result<Vec<_>>>()?;
            Ok(Arc::new(BooleanColumnsMaskFilter::try_new(cols)?))
        }
        ProtoPartitionMaskKind::PackedMask(msg) => {
            let col = u64_to_usize(
                msg.mask_column_index,
                "PackedMaskColumnFilter.mask_column_index",
            )?;
            Ok(Arc::new(PackedMaskColumnFilter::try_new(
                col,
                msg.required_mask,
            )?))
        }
        ProtoPartitionMaskKind::Bounded(msg) => {
            let min_rows = u64_to_usize(msg.min_rows, "BoundedPartitionFilter.min_rows")?;
            let max_rows = msg
                .max_rows
                .map(|max| u64_to_usize(max, "BoundedPartitionFilter.max_rows"))
                .transpose()?;
            let inner = msg
                .inner
                .map(|inner| decode_partition_filter(inner, input_schema, ctx))
                .transpose()?;
            BoundedPartitionFilter::wrap(inner, min_rows, max_rows).ok_or_else(|| {
                plan_datafusion_err!(
                    "BoundedPartitionFilter payload has neither inner filter nor row-count bounds"
                )
            })
        }
        ProtoPartitionMaskKind::Restore(msg) => {
            let projection = decode_projection_exprs(&msg.exprs, input_schema, ctx)?;
            let projector = Arc::new(projection.make_projector(input_schema)?);
            let inner_proto = required(msg.inner, "RestoreFilter.inner")?;
            let restored_schema = projector.output_schema();
            let inner =
                decode_partition_filter(inner_proto, restored_schema.as_ref(), ctx)?;
            let restored_exprs = projector.projection().as_ref();
            let indices = inner
                .referenced_columns()
                .into_iter()
                .map(|orig_col| {
                    restored_exprs
                        .get(orig_col)
                        .and_then(|proj| proj.expr.downcast_ref::<Column>())
                        .map(Column::index)
                        .ok_or_else(|| {
                            plan_datafusion_err!(
                                "RestoreFilter inner column {orig_col} does not map to a retained input column"
                            )
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Arc::new(RestoreFilter {
                inner,
                projector,
                indices,
            }))
        }
        ProtoPartitionMaskKind::Extension(ext) => {
            let registry = ctx
                .task_ctx()
                .session_config()
                .get_extension::<ProtoDecoderRegistry>()
                .ok_or_else(|| {
                    plan_datafusion_err!(
                        "No ProtoDecoderRegistry registered on SessionConfig while decoding PartitionMaskExtractor '{}'",
                        ext.name
                    )
                })?;
            let decoder = registry
                .decoder::<dyn PartitionMaskExtractor, PartitionMaskExtractorDecoder>(
                    &ext.name,
                )
                .ok_or_else(|| {
                    plan_datafusion_err!(
                        "No PartitionMaskExtractor decoder registered for '{}' in ProtoDecoderRegistry",
                        ext.name
                    )
                })?;
            decoder(&ext.payload, input_schema, ctx)
        }
    }
}

pub(crate) fn encode_boolean_columns_filter(
    filter: &BooleanColumnsMaskFilter,
) -> Result<EncodedPartitionMaskExtractor> {
    let required_columns = filter
        .column_bits()
        .iter()
        .map(|&(col, _)| usize_to_u64(col, "BooleanColumnsMaskFilter.required_columns"))
        .collect::<Result<Vec<_>>>()?;
    Ok(EncodedPartitionMaskExtractor(
        ProtoPartitionMaskKind::BooleanColumns(ProtoBooleanColumnsMaskFilter {
            required_columns,
        }),
    ))
}

pub(crate) fn encode_packed_mask_filter(
    filter: &PackedMaskColumnFilter,
) -> Result<EncodedPartitionMaskExtractor> {
    let msg = ProtoPackedMaskColumnFilter {
        mask_column_index: usize_to_u64(
            filter.mask_column_index(),
            "PackedMaskColumnFilter.mask_column_index",
        )?,
        required_mask: filter.required_mask(),
    };
    Ok(EncodedPartitionMaskExtractor(
        ProtoPartitionMaskKind::PackedMask(msg),
    ))
}

pub(crate) fn encode_bounded_filter(
    filter: &BoundedPartitionFilter,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<EncodedPartitionMaskExtractor> {
    let msg = ProtoBoundedPartitionFilter {
        inner: filter
            .inner()
            .map(|inner| encode_partition_filter(inner.as_ref(), ctx))
            .transpose()?,
        min_rows: usize_to_u64(filter.own_min_rows(), "BoundedPartitionFilter.min_rows")?,
        max_rows: filter
            .own_max_rows()
            .map(|max| usize_to_u64(max, "BoundedPartitionFilter.max_rows"))
            .transpose()?,
    };
    Ok(EncodedPartitionMaskExtractor(
        ProtoPartitionMaskKind::Bounded(Box::new(msg)),
    ))
}

pub(crate) fn encode_restore_filter(
    filter: &RestoreFilter,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<EncodedPartitionMaskExtractor> {
    let RestoreFilter {
        inner,
        projector,
        // Derived from `inner.referenced_columns()` and `projector` on decode.
        indices: _,
    } = filter;
    let msg = ProtoRestoreFilter {
        inner: Some(encode_partition_filter(inner.as_ref(), ctx)?),
        exprs: encode_projection_exprs(projector.projection(), ctx)?,
    };
    Ok(EncodedPartitionMaskExtractor(
        ProtoPartitionMaskKind::Restore(Box::new(msg)),
    ))
}

pub(crate) fn encode_hash_grouped_order_exec(
    exec: &HashGroupedOrderExec,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<PhysicalPlanNode> {
    let partition_sort_exprs: Vec<PhysicalSortExpr> = exec
        .partition_by()
        .iter()
        .zip(exec.partition_sort_options())
        .map(|(expr, &opts)| PhysicalSortExpr::new(Arc::clone(expr), opts))
        .collect();
    let partition_by =
        sort_exprs_try_to_proto(partition_sort_exprs.iter(), &ctx.expr_ctx())?;
    let payload = exec
        .payload()
        .map(
            |PayloadProjection {
                 projector,
                 output_keys: _,
                 output_order: _,
             }| {
                Ok::<_, datafusion::common::DataFusionError>(ProtoPayloadProjection {
                    exprs: encode_projection_exprs(projector.projection(), ctx)?,
                })
            },
        )
        .transpose()?;

    let message = ProtoHashGroupedOrderExec {
        partition_by,
        order_by: sort_exprs_try_to_proto(exec.order_by().iter(), &ctx.expr_ctx())?,
        config: Some(encode_config(exec.config())?),
        filter: exec
            .partition_filter()
            .map(|f| encode_partition_filter(f.as_ref(), ctx))
            .transpose()?,
        payload,
    };
    ctx.extension_node::<HashGroupedOrderExec>(message.encode_to_vec(), exec.children())
}

fn remap_input_expr_to_output(
    expr: &Arc<dyn PhysicalExpr>,
    retained: &[usize],
    projection: &ProjectionExprs,
) -> Result<Arc<dyn PhysicalExpr>> {
    let out_exprs = projection.as_ref();
    Arc::clone(expr)
        .transform_down(|node| {
            let Some(col) = node.downcast_ref::<Column>() else {
                return Ok(Transformed::no(node));
            };
            let &out_idx = retained.get(col.index()).ok_or_else(|| {
                plan_datafusion_err!(
                    "HashGroupedOrderExec payload column index {} out of bounds for input schema width {}",
                    col.index(),
                    retained.len()
                )
            })?;
            let out_name = &out_exprs[out_idx].alias;
            Ok(Transformed::yes(
                Arc::new(Column::new(out_name, out_idx)) as Arc<dyn PhysicalExpr>,
            ))
        })
        .data()
}

impl ExtensionPlanFromProto for HashGroupedOrderExec {
    const NAME: &'static str = "datafusion-hash-grouped-order.HashGroupedOrderExec";

    fn try_from_proto(
        node: &PhysicalPlanNode,
        ctx: &ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let Some(PhysicalPlanType::Extension(extension)) = &node.physical_plan_type
        else {
            return internal_err!(
                "HashGroupedOrderExec expected Extension plan node, got {:?}",
                node.physical_plan_type
            );
        };
        let [input_node] = extension.inputs.as_slice() else {
            return plan_err!(
                "HashGroupedOrderExec expected 1 child plan, got {}",
                extension.inputs.len()
            );
        };
        let proto: ProtoHashGroupedOrderExec =
            decode_msg(&extension.node, "HashGroupedOrderExec")?;
        let input = ctx.decode_child(input_node)?;
        let input_schema = input.schema();
        let expr_ctx = ctx.expr_ctx(input_schema.as_ref());

        let (partition_by, partition_sort_options): (Vec<_>, Vec<_>) =
            sort_exprs_try_from_proto(&proto.partition_by, &expr_ctx)?
                .into_iter()
                .map(|se| (se.expr, se.options))
                .unzip();
        let order_by = sort_exprs_try_from_proto(&proto.order_by, &expr_ctx)?;
        let config =
            decode_config(required(proto.config, "HashGroupedOrderExec.config")?)?;
        let filter = proto
            .filter
            .map(|f| decode_partition_filter(f, input_schema.as_ref(), ctx))
            .transpose()?;

        let payload = proto
            .payload
            .map(|ProtoPayloadProjection { exprs }| {
                let projection =
                    decode_projection_exprs(&exprs, input_schema.as_ref(), ctx)?;
                let mut retained = vec![usize::MAX; input_schema.fields().len()];
                for (out_idx, proj) in projection.iter().enumerate() {
                    if let Some(col) = proj.expr.downcast_ref::<Column>()
                        && let Some(slot) = retained.get_mut(col.index())
                    {
                        *slot = out_idx;
                    }
                }
                if retained.contains(&usize::MAX) {
                    return plan_err!(
                        "HashGroupedOrderExec restore projection does not retain all input columns"
                    );
                }
                let projector =
                    Arc::new(projection.make_projector(input_schema.as_ref())?);
                let output_keys = partition_by
                    .iter()
                    .map(|in_key| {
                        remap_input_expr_to_output(in_key, &retained, &projection)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let output_order = order_by
                    .iter()
                    .map(|in_se| {
                        Ok(PhysicalSortExpr::new(
                            remap_input_expr_to_output(
                                &in_se.expr,
                                &retained,
                                &projection,
                            )?,
                            in_se.options,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok::<_, datafusion::common::DataFusionError>(PayloadProjection {
                    projector,
                    output_keys,
                    output_order,
                })
            })
            .transpose()?;

        let exec = HashGroupedOrderExec::from_bound_keys_with_payload(
            input,
            partition_by,
            partition_sort_options,
            order_by,
            config,
            filter,
            payload,
        )?;

        Ok(Arc::new(exec))
    }
}
