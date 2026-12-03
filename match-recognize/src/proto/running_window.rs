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

//! Protobuf codecs for [`StreamingMatchWindowExec`] and [`FilteredWindowAggExec`].

use std::sync::Arc;

use datafusion::arrow::datatypes::Schema;
use datafusion::common::{
    Result, internal_datafusion_err, internal_err, not_impl_err, plan_datafusion_err,
    plan_err,
};
use datafusion::logical_expr::{WindowFrame, WindowFunctionDefinition};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::aggregate::AggregateExprBuilder;
use datafusion::physical_expr::window::SlidingAggregateWindowExpr;
use datafusion::physical_expr_common::sort_expr::{
    sort_exprs_try_from_proto, sort_exprs_try_to_proto,
};
use datafusion::physical_plan::proto::{
    ExecutionPlanDecodeCtx, ExecutionPlanEncodeCtx, ExtensionPlanFromProto,
};
use datafusion::physical_plan::windows::{
    BoundedWindowAggExec, PlainAggregateWindowExpr, StandardWindowExpr, WindowAggExec,
    WindowExpr, WindowUDFExpr, create_window_expr, schema_add_window_field,
};
use datafusion::physical_plan::{ExecutionPlan, InputOrderMode};
use datafusion_proto::protobuf::{
    self, PhysicalExprNode, PhysicalPlanNode, PhysicalWindowExprNode,
    physical_window_expr_node,
};
use prost::{Enumeration, Message};

use crate::execution::physical::running_window::{
    FilteredWindowAggExec, Measure, StreamingMatchWindowExec,
};
use crate::proto::{
    decode_exprs, decode_indices, decode_unary_extension, encode_indices, required,
    u64_to_usize, usize_to_u64,
};

/// Wire entry for one window expression carrying an optional aggregate `FILTER`
/// predicate.
///
/// Upstream DataFusion `56.0.0`'s `PhysicalWindowExprNode` does not carry
/// `filter` (<https://github.com/apache/datafusion/issues/27206>, fixed on
/// `main` in <https://github.com/apache/datafusion/pull/27207>, `branch-56`
/// backport planned). Because even failing closed on `56.0.0` requires
/// [`FilteredWindowAggExec`], reusing this shared window-expression codec keeps
/// distributed `ALL ROWS PER MATCH` fallback windows working until the minimum
/// DataFusion dependency moves to a fixed release (`56.1+` or `57+`).
#[derive(Clone, PartialEq, Message)]
struct ProtoWindowEntry {
    #[prost(message, optional, tag = "1")]
    expr: Option<PhysicalWindowExprNode>,
    #[prost(message, optional, tag = "2")]
    filter: Option<PhysicalExprNode>,
    #[prost(bool, tag = "3")]
    is_reversed: bool,
    #[prost(bool, tag = "4")]
    ignore_nulls: bool,
}

#[derive(Clone, PartialEq, Message)]
struct ProtoStreamingMatchWindowExec {
    #[prost(message, repeated, tag = "1")]
    entries: Vec<ProtoWindowEntry>,
    #[prost(uint64, repeated, tag = "2")]
    keys: Vec<u64>,
    #[prost(uint64, tag = "3")]
    mn: u64,
    #[prost(uint64, tag = "4")]
    seq: u64,
    #[prost(bool, tag = "5")]
    unmatched: bool,
    #[prost(bool, tag = "6")]
    unordered_grouped: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Enumeration)]
#[repr(i32)]
enum ProtoInputOrderMode {
    Linear = 0,
    PartiallySorted = 1,
    Sorted = 2,
}

#[derive(Clone, PartialEq, Message)]
struct ProtoFilteredWindowAggExec {
    #[prost(message, repeated, tag = "1")]
    entries: Vec<ProtoWindowEntry>,
    #[prost(bool, tag = "2")]
    is_bounded: bool,
    #[prost(enumeration = "ProtoInputOrderMode", tag = "3")]
    input_order_mode: i32,
    #[prost(uint64, repeated, tag = "4")]
    partially_sorted_indices: Vec<u64>,
    #[prost(bool, tag = "5")]
    can_repartition: bool,
}

pub(crate) fn encode_streaming_window_exec(
    exec: &StreamingMatchWindowExec,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<PhysicalPlanNode> {
    let entries = exec
        .exprs()
        .iter()
        .zip(exec.measures())
        .map(|(expr, measure)| {
            // For PlainAggregateWindowExpr, `measure.mask` holds the SQL
            // aggregate FILTER; for StandardWindowExpr it is re-derived from
            // the window UDF's own arguments by `Measure::bind`.
            let filter = measure
                .mask
                .as_ref()
                .filter(|_| expr.as_any().is::<PlainAggregateWindowExpr>())
                .map(|f| ctx.encode_expr(f))
                .transpose()?;
            let (expr_proto, is_reversed) = encode_window_expr(expr, false, ctx)?;
            let ignore_nulls = expr_proto.ignore_nulls;
            Ok(ProtoWindowEntry {
                expr: Some(expr_proto),
                filter,
                is_reversed,
                ignore_nulls,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let msg = ProtoStreamingMatchWindowExec {
        entries,
        keys: encode_indices(exec.keys(), "StreamingMatchWindowExec.keys")?,
        mn: usize_to_u64(exec.mn(), "StreamingMatchWindowExec.mn")?,
        seq: usize_to_u64(exec.seq(), "StreamingMatchWindowExec.seq")?,
        unmatched: exec.unmatched(),
        unordered_grouped: exec.unordered_grouped(),
    };
    ctx.extension_node::<StreamingMatchWindowExec>(msg.encode_to_vec(), exec.children())
}

impl ExtensionPlanFromProto for StreamingMatchWindowExec {
    const NAME: &'static str = "datafusion-match-recognize.StreamingMatchWindowExec";

    fn try_from_proto(
        node: &PhysicalPlanNode,
        ctx: &ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (msg, input) = decode_unary_extension::<ProtoStreamingMatchWindowExec>(
            node,
            ctx,
            "StreamingMatchWindowExec",
        )?;
        let input_schema = input.schema();

        let mut exprs = Vec::with_capacity(msg.entries.len());
        let mut measures = Vec::with_capacity(msg.entries.len());
        for entry in msg.entries {
            if entry.is_reversed || entry.ignore_nulls {
                return plan_err!(
                    "StreamingMatchWindowExec does not support reversed or IGNORE NULLS window expressions"
                );
            }
            let expr_proto =
                required(entry.expr.as_ref(), "StreamingMatchWindowExec.entry.expr")?;
            let filter = entry
                .filter
                .as_ref()
                .map(|f| ctx.decode_expr(f, input_schema.as_ref()))
                .transpose()?;
            let expr = decode_window_expr(
                expr_proto,
                ctx,
                input_schema.as_ref(),
                filter.clone(),
                false,
                false,
            )?;
            let measure =
                Measure::bind(&expr, input_schema.as_ref(), filter)?.ok_or_else(|| {
                    plan_datafusion_err!(
                        "Decoded window expression '{}' is not admissible in StreamingMatchWindowExec",
                        expr.name()
                    )
                })?;
            exprs.push(expr);
            measures.push(measure);
        }

        let keys = decode_indices(msg.keys, "StreamingMatchWindowExec.keys")?;
        let mn = u64_to_usize(msg.mn, "StreamingMatchWindowExec.mn")?;
        let seq = u64_to_usize(msg.seq, "StreamingMatchWindowExec.seq")?;
        Ok(Arc::new(StreamingMatchWindowExec::new_with_flags(
            input,
            exprs,
            measures,
            keys,
            mn,
            seq,
            msg.unmatched,
            msg.unordered_grouped,
        )?))
    }
}

pub(crate) fn encode_filtered_window_exec(
    exec: &FilteredWindowAggExec,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<PhysicalPlanNode> {
    let inner = exec.inner();
    let can_repartition = inner
        .benefits_from_input_partitioning()
        .first()
        .copied()
        .unwrap_or(false);
    let (exprs, is_bounded, input_order_mode, partially_sorted_indices) = if let Some(
        bounded,
    ) =
        inner.downcast_ref::<BoundedWindowAggExec>()
    {
        let (mode, indices) = match &bounded.input_order_mode {
            InputOrderMode::Linear => (ProtoInputOrderMode::Linear as i32, Vec::new()),
            InputOrderMode::PartiallySorted(idxs) => (
                ProtoInputOrderMode::PartiallySorted as i32,
                encode_indices(
                    idxs.iter(),
                    "FilteredWindowAggExec.partially_sorted_indices",
                )?,
            ),
            InputOrderMode::Sorted => (ProtoInputOrderMode::Sorted as i32, Vec::new()),
        };
        (bounded.window_expr(), true, mode, indices)
    } else if let Some(unbounded) = inner.downcast_ref::<WindowAggExec>() {
        (
            unbounded.window_expr(),
            false,
            ProtoInputOrderMode::Sorted as i32,
            Vec::new(),
        )
    } else {
        return internal_err!(
            "FilteredWindowAggExec expected BoundedWindowAggExec or WindowAggExec inner plan, got {}",
            inner.name()
        );
    };
    if exprs.len() != exec.filters().len() || exprs.len() != exec.ignore_nulls().len() {
        return internal_err!(
            "FilteredWindowAggExec metadata length mismatch: {} exprs, {} filters, {} ignore_nulls",
            exprs.len(),
            exec.filters().len(),
            exec.ignore_nulls().len()
        );
    }
    let entries = exprs
        .iter()
        .zip(exec.filters())
        .zip(exec.ignore_nulls())
        .map(|((expr, filter), &ignore_nulls)| {
            let (expr_proto, is_reversed) = encode_window_expr(expr, ignore_nulls, ctx)?;
            let effective_ignore_nulls = expr_proto.ignore_nulls || ignore_nulls;
            Ok(ProtoWindowEntry {
                expr: Some(expr_proto),
                filter: filter.as_ref().map(|f| ctx.encode_expr(f)).transpose()?,
                is_reversed,
                ignore_nulls: effective_ignore_nulls,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let msg = ProtoFilteredWindowAggExec {
        entries,
        is_bounded,
        input_order_mode,
        partially_sorted_indices,
        can_repartition,
    };
    ctx.extension_node::<FilteredWindowAggExec>(msg.encode_to_vec(), exec.children())
}

impl ExtensionPlanFromProto for FilteredWindowAggExec {
    const NAME: &'static str = "datafusion-match-recognize.FilteredWindowAggExec";

    fn try_from_proto(
        node: &PhysicalPlanNode,
        ctx: &ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (msg, input) = decode_unary_extension::<ProtoFilteredWindowAggExec>(
            node,
            ctx,
            "FilteredWindowAggExec",
        )?;
        let input_schema = input.schema();
        let mut exprs = Vec::with_capacity(msg.entries.len());
        let mut filters = Vec::with_capacity(msg.entries.len());
        let mut ignore_nulls = Vec::with_capacity(msg.entries.len());
        for entry in msg.entries {
            let expr_proto =
                required(entry.expr.as_ref(), "FilteredWindowAggExec.entry.expr")?;
            let filter = entry
                .filter
                .as_ref()
                .map(|f| ctx.decode_expr(f, input_schema.as_ref()))
                .transpose()?;
            let entry_ignore_nulls = entry.ignore_nulls || expr_proto.ignore_nulls;
            let expr = decode_window_expr(
                expr_proto,
                ctx,
                input_schema.as_ref(),
                filter.clone(),
                entry_ignore_nulls,
                entry.is_reversed,
            )?;
            exprs.push(expr);
            filters.push(filter);
            ignore_nulls.push(entry_ignore_nulls);
        }
        let inner: Arc<dyn ExecutionPlan> = if msg.is_bounded {
            let order_mode = match ProtoInputOrderMode::try_from(msg.input_order_mode) {
                Ok(ProtoInputOrderMode::Linear) => InputOrderMode::Linear,
                Ok(ProtoInputOrderMode::PartiallySorted) => {
                    InputOrderMode::PartiallySorted(decode_indices(
                        msg.partially_sorted_indices,
                        "FilteredWindowAggExec.partially_sorted_indices",
                    )?)
                }
                Ok(ProtoInputOrderMode::Sorted) => InputOrderMode::Sorted,
                Err(_) => {
                    return plan_err!(
                        "Unknown FilteredWindowAggExec input_order_mode variant: {}",
                        msg.input_order_mode
                    );
                }
            };
            Arc::new(BoundedWindowAggExec::try_new(
                exprs,
                input,
                order_mode,
                msg.can_repartition,
            )?)
        } else {
            Arc::new(WindowAggExec::try_new(exprs, input, msg.can_repartition)?)
        };
        Ok(Arc::new(FilteredWindowAggExec::new(
            inner,
            filters,
            ignore_nulls,
        )))
    }
}

fn encode_window_expr(
    window_expr: &Arc<dyn WindowExpr>,
    ignore_nulls_override: bool,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<(PhysicalWindowExprNode, bool)> {
    let expr = window_expr.as_any();
    let mut args = window_expr.expressions().to_vec();
    let (window_function, fun_definition, ignore_nulls, distinct, is_reversed) =
        if let Some(plain) = expr.downcast_ref::<PlainAggregateWindowExpr>() {
            let agg = plain.get_aggregate_expr();
            (
                physical_window_expr_node::WindowFunction::UserDefinedAggrFunction(
                    agg.fun().name().to_string(),
                ),
                ctx.encode_udaf(agg.fun())?,
                agg.ignore_nulls() || ignore_nulls_override,
                agg.is_distinct(),
                agg.is_reversed(),
            )
        } else if let Some(sliding) = expr.downcast_ref::<SlidingAggregateWindowExpr>() {
            let agg = sliding.get_aggregate_expr();
            (
                physical_window_expr_node::WindowFunction::UserDefinedAggrFunction(
                    agg.fun().name().to_string(),
                ),
                ctx.encode_udaf(agg.fun())?,
                agg.ignore_nulls() || ignore_nulls_override,
                agg.is_distinct(),
                agg.is_reversed(),
            )
        } else if let Some(standard) = expr.downcast_ref::<StandardWindowExpr>() {
            let Some(window_udf) = standard
                .get_standard_func_expr()
                .as_any()
                .downcast_ref::<WindowUDFExpr>()
            else {
                return not_impl_err!(
                    "User-defined window function not supported in proto: {window_expr:?}"
                );
            };
            args = window_udf.args().to_vec();
            (
                physical_window_expr_node::WindowFunction::UserDefinedWindowFunction(
                    window_udf.fun().name().to_string(),
                ),
                ctx.encode_udwf(window_udf.fun().as_ref())?,
                ignore_nulls_override,
                false,
                false,
            )
        } else {
            return not_impl_err!("WindowExpr not supported in proto: {window_expr:?}");
        };

    Ok((
        PhysicalWindowExprNode {
            args: ctx.encode_expressions(&args)?,
            partition_by: ctx.encode_expressions(window_expr.partition_by())?,
            order_by: sort_exprs_try_to_proto(window_expr.order_by(), &ctx.expr_ctx())?,
            window_frame: Some(
                protobuf::WindowFrame::try_from(window_expr.get_window_frame().as_ref())
                    .map_err(|err| internal_datafusion_err!("{err}"))?,
            ),
            window_function: Some(window_function),
            name: window_expr.name().to_string(),
            fun_definition,
            ignore_nulls,
            distinct,
        },
        is_reversed,
    ))
}

fn decode_window_expr(
    proto: &PhysicalWindowExprNode,
    ctx: &ExecutionPlanDecodeCtx<'_>,
    input_schema: &Schema,
    filter: Option<Arc<dyn PhysicalExpr>>,
    ignore_nulls: bool,
    is_reversed: bool,
) -> Result<Arc<dyn WindowExpr>> {
    let args = decode_exprs(&proto.args, input_schema, ctx)?;
    let partition_by = decode_exprs(&proto.partition_by, input_schema, ctx)?;
    let order_by =
        sort_exprs_try_from_proto(&proto.order_by, &ctx.expr_ctx(input_schema))?;
    let window_frame = WindowFrame::try_from(
        required(
            proto.window_frame.as_ref(),
            "PhysicalWindowExprNode.window_frame",
        )?
        .clone(),
    )
    .map_err(|err| plan_datafusion_err!("{err}"))?;
    let function = match proto.window_function.as_ref() {
        Some(physical_window_expr_node::WindowFunction::UserDefinedAggrFunction(
            name,
        )) => WindowFunctionDefinition::AggregateUDF(
            ctx.decode_udaf(name, proto.fun_definition.as_deref())?,
        ),
        Some(physical_window_expr_node::WindowFunction::UserDefinedWindowFunction(
            name,
        )) => WindowFunctionDefinition::WindowUDF(
            ctx.decode_udwf(name, proto.fun_definition.as_deref())?,
        ),
        None => {
            return internal_err!("Missing required field 'window_function' in protobuf");
        }
    };

    let name = proto.name.clone();
    let extended_schema = schema_add_window_field(&args, input_schema, &function, &name)?;
    let window_frame = Arc::new(window_frame);
    match function {
        WindowFunctionDefinition::AggregateUDF(fun) => {
            let aggregate = AggregateExprBuilder::new(fun, args)
                .schema(extended_schema)
                .alias(name)
                .with_ignore_nulls(ignore_nulls)
                .with_distinct(proto.distinct)
                .with_reversed(is_reversed)
                .build()
                .map(Arc::new)?;
            if window_frame.is_ever_expanding() {
                Ok(Arc::new(PlainAggregateWindowExpr::new(
                    aggregate,
                    &partition_by,
                    &order_by,
                    window_frame,
                    filter,
                )))
            } else {
                Ok(Arc::new(SlidingAggregateWindowExpr::new(
                    aggregate,
                    &partition_by,
                    &order_by,
                    window_frame,
                    filter,
                )))
            }
        }
        WindowFunctionDefinition::WindowUDF(_) => {
            if is_reversed {
                return not_impl_err!(
                    "Reversed WindowUDFExpr '{name}' cannot be reconstructed in DataFusion 56"
                );
            }
            create_window_expr(
                &function,
                name,
                &args,
                &partition_by,
                &order_by,
                window_frame,
                extended_schema,
                ignore_nulls,
                proto.distinct,
                filter,
            )
        }
    }
}
