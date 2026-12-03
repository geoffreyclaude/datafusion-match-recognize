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
//! `MATCH_RECOGNIZE` physical operators and partition mask extractors.
//!
//! Register decoders on a DataFusion session via:
//!
//! ```rust,no_run
//! use datafusion::prelude::SessionConfig;
//! use datafusion_match_recognize::proto::register_proto;
//!
//! let mut config = SessionConfig::new();
//! config.update_extension(register_proto).unwrap();
//! ```
//!
//! Distributed worker nodes that execute serialized plans also need
//! `MATCH_RECOGNIZE`'s scalar, window, and aggregate functions registered; use
//! [`crate::advanced::register_worker_state`] to install config defaults,
//! protobuf decoders, and functions in one call.
//!
//! # Trust model
//!
//! Like `datafusion-proto`, these codecs are **trusted-encoder internal
//! coordinator-to-worker plan transport**, not an adversarial input boundary
//! for untrusted external bytes. Decoders enforce lightweight structural
//! invariants (`format_version`, required fields, table index bounds, `usize`
//! conversions, normal operator constructors, and worker-side
//! `PatternCompileLimits` clamping) and assume payloads were produced by a
//! compatible trusted planner/encoder. Do not re-add redundant semantic,
//! Arrow-type, DAG, or depth re-validation passes on the decode path.
//!
//! Complex internal compiler IR payloads (`MatchRecognizePatternExec` and
//! `ClassifiedPartitionFilter`) use a versioned `prost` side-table envelope
//! (`ProtoTableEnvelope`): DataFusion physical expressions, sort keys,
//! aggregates, scalars, Arrow schemas, and fields travel in native DataFusion
//! protobuf tables, and the crate-private JSON IR spec references them by `u32`
//! handle.

pub(crate) mod buffer;
pub(crate) mod classification;
pub(crate) mod halo;
pub(crate) mod pattern_exec;
pub(crate) mod program;
pub(crate) mod running_window;

use std::sync::Arc;

use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::common::{
    Result, internal_datafusion_err, internal_err, plan_datafusion_err, plan_err,
};
use datafusion::execution::config::SessionConfig;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::aggregate::{AggregateExprBuilder, AggregateFunctionExpr};
use datafusion::physical_expr_common::sort_expr::{
    PhysicalSortExpr, sort_exprs_try_from_proto, sort_exprs_try_to_proto,
};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::proto::{
    ExecutionPlanDecodeCtx, ExecutionPlanEncodeCtx, ExtensionPlanFromProto,
    ProtoDecoderRegistry,
};
use datafusion_hash_grouped_order::proto::ExtensionPartitionMaskExtractorFromProto;
use datafusion_proto::protobuf as protobuf_common;
use datafusion_proto::protobuf::physical_plan_node::PhysicalPlanType;
use datafusion_proto::protobuf::{
    PhysicalAggregateExprNode, PhysicalExprNode, PhysicalPlanNode, PhysicalSortExprNode,
    physical_aggregate_expr_node,
};
use prost::Message;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::execution::classification::ClassifiedPartitionFilter;
use crate::execution::physical::MatchRecognizePatternExec;
use crate::execution::physical::halo::{HaloChunkExec, HaloFinalizeExec};
use crate::execution::physical::running_window::{
    FilteredWindowAggExec, StreamingMatchWindowExec,
};
use crate::optimizer::MatchRecognizeBufferExec;

/// Format version stamped on [`ProtoTableEnvelope`] payloads.
pub(super) const SPEC_FORMAT_VERSION: u32 = 1;

/// Register all protobuf decoders owned by `datafusion-match-recognize` and
/// `datafusion-hash-grouped-order` in `registry`.
///
/// This registers decoders for:
/// - `MatchRecognizePatternExec`
/// - `MatchRecognizeBufferExec`
/// - `HaloChunkExec` and `HaloFinalizeExec`
/// - `StreamingMatchWindowExec` and `FilteredWindowAggExec` (temporary DataFusion
///   `56.0.0` workaround for <https://github.com/apache/datafusion/issues/27206>,
///   fixed upstream in <https://github.com/apache/datafusion/pull/27207>;
///   removable once requiring a fixed DataFusion release such as `56.1+` or `57+`)
/// - Internal packed `PartitionMaskExtractor` filters
/// - `HashGroupedOrderExec` and its internal canonical float grouping key
pub fn register_proto(registry: &mut ProtoDecoderRegistry) -> Result<()> {
    datafusion_hash_grouped_order::proto::register_proto(registry)?;
    MatchRecognizeBufferExec::register_proto(registry)?;
    HaloChunkExec::register_proto(registry)?;
    HaloFinalizeExec::register_proto(registry)?;
    StreamingMatchWindowExec::register_proto(registry)?;
    FilteredWindowAggExec::register_proto(registry)?;
    MatchRecognizePatternExec::register_proto(registry)?;
    ClassifiedPartitionFilter::<true>::register_proto(registry)?;
    ClassifiedPartitionFilter::<false>::register_proto(registry)?;
    Ok(())
}

/// Convenience wrapper adding [`register_proto`] to `config`'s
/// [`ProtoDecoderRegistry`] extension without overwriting decoders from other
/// crates.
pub fn register_session_proto(config: &mut SessionConfig) -> Result<()> {
    config.update_extension(register_proto)
}

/// `serde` adapters storing Arrow/DataFusion value types in [`ProtoTableEnvelope`]'s
/// native protobuf side-tables (`scalars`, `schemas`, `fields`) and emitting
/// `u32` table indices inside the JSON spec (preserving exact Arrow types,
/// `Decimal128`/`Decimal256`, `-0.0`, `NaN`, dictionaries, and nested types).
pub(crate) mod serde_proto {
    use std::cell::RefCell;
    use std::sync::Arc;

    use datafusion::arrow::datatypes::{Field, Schema};
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::Operator;
    use datafusion_proto::protobuf as pb;
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de, ser};

    #[derive(Default)]
    pub(super) struct ValueTables {
        pub(super) scalars: Vec<pb::ScalarValue>,
        pub(super) schemas: Vec<pb::Schema>,
        pub(super) fields: Vec<pb::Field>,
    }

    thread_local! {
        static ACTIVE_TABLES: RefCell<Option<ValueTables>> = const { RefCell::new(None) };
    }

    pub(super) struct ScopedValueTables {
        prev: Option<ValueTables>,
        active: bool,
    }

    impl ScopedValueTables {
        pub(super) fn enter(tables: ValueTables) -> Self {
            let prev = ACTIVE_TABLES.with(|cell| cell.borrow_mut().replace(tables));
            Self { prev, active: true }
        }

        pub(super) fn exit(mut self) -> ValueTables {
            self.active = false;
            ACTIVE_TABLES
                .with(|cell| std::mem::replace(&mut *cell.borrow_mut(), self.prev.take()))
                .expect("active proto value tables")
        }
    }

    impl Drop for ScopedValueTables {
        fn drop(&mut self) {
            if self.active {
                ACTIVE_TABLES.with(|cell| *cell.borrow_mut() = self.prev.take());
            }
        }
    }

    fn push_value<'a, T: ?Sized, M>(
        v: &'a T,
        select: fn(&mut ValueTables) -> &mut Vec<M>,
        kind: &str,
    ) -> Result<u32, String>
    where
        M: TryFrom<&'a T>,
        M::Error: std::fmt::Display,
    {
        let msg = M::try_from(v).map_err(|e| e.to_string())?;
        ACTIVE_TABLES.with(|cell| {
            let mut guard = cell.borrow_mut();
            let tables = guard.as_mut().ok_or_else(|| {
                format!(
                    "MATCH_RECOGNIZE proto {kind} serialized outside ProtoTableEnvelope"
                )
            })?;
            let vec = select(tables);
            let idx = u32::try_from(vec.len())
                .map_err(|_| format!("MATCH_RECOGNIZE proto {kind} table overflow"))?;
            vec.push(msg);
            Ok(idx)
        })
    }

    fn get_value<T, M>(
        idx: u32,
        select: fn(&ValueTables) -> &[M],
        kind: &str,
    ) -> Result<T, String>
    where
        T: for<'a> TryFrom<&'a M>,
        for<'a> <T as TryFrom<&'a M>>::Error: std::fmt::Display,
    {
        ACTIVE_TABLES.with(|cell| {
            let guard = cell.borrow();
            let tables = guard.as_ref().ok_or_else(|| {
                format!(
                    "MATCH_RECOGNIZE proto {kind} deserialized outside ProtoTableEnvelope"
                )
            })?;
            let slice = select(tables);
            let msg = slice.get(idx as usize).ok_or_else(|| {
                format!(
                    "MATCH_RECOGNIZE proto {kind} ref {idx} out of bounds for table len {}",
                    slice.len()
                )
            })?;
            T::try_from(msg).map_err(|e| e.to_string())
        })
    }

    pub(crate) trait TableValue: Sized {
        fn ser_table<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error>;
        fn de_table<'de, D: Deserializer<'de>>(d: D) -> Result<Self, D::Error>;
    }

    pub(crate) fn serialize<T: TableValue, S: Serializer>(
        v: &T,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        v.ser_table(s)
    }

    pub(crate) fn deserialize<'de, T: TableValue, D: Deserializer<'de>>(
        d: D,
    ) -> Result<T, D::Error> {
        T::de_table(d)
    }

    struct SerWrap<'a, T: TableValue>(&'a T);
    impl<T: TableValue> Serialize for SerWrap<'_, T> {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            self.0.ser_table(s)
        }
    }

    struct DeWrap<T: TableValue>(T);
    impl<'de, T: TableValue> Deserialize<'de> for DeWrap<T> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            T::de_table(d).map(Self)
        }
    }

    impl TableValue for ScalarValue {
        fn ser_table<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            push_value::<Self, pb::ScalarValue>(self, |t| &mut t.scalars, "scalar")
                .map_err(ser::Error::custom)?
                .serialize(s)
        }

        fn de_table<'de, D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            get_value::<Self, pb::ScalarValue>(
                u32::deserialize(d)?,
                |t| &t.scalars,
                "scalar",
            )
            .map_err(de::Error::custom)
        }
    }

    impl TableValue for Schema {
        fn ser_table<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            push_value::<Self, pb::Schema>(self, |t| &mut t.schemas, "schema")
                .map_err(ser::Error::custom)?
                .serialize(s)
        }

        fn de_table<'de, D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            get_value::<Self, pb::Schema>(u32::deserialize(d)?, |t| &t.schemas, "schema")
                .map_err(de::Error::custom)
        }
    }

    impl TableValue for Field {
        fn ser_table<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            push_value::<Self, pb::Field>(self, |t| &mut t.fields, "field")
                .map_err(ser::Error::custom)?
                .serialize(s)
        }

        fn de_table<'de, D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            get_value::<Self, pb::Field>(u32::deserialize(d)?, |t| &t.fields, "field")
                .map_err(de::Error::custom)
        }
    }

    impl<T: TableValue> TableValue for Arc<T> {
        fn ser_table<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            (**self).ser_table(s)
        }

        fn de_table<'de, D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            T::de_table(d).map(Arc::new)
        }
    }

    impl<T: TableValue> TableValue for Option<T> {
        fn ser_table<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            self.as_ref().map(SerWrap).serialize(s)
        }

        fn de_table<'de, D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            Option::<DeWrap<T>>::deserialize(d).map(|opt| opt.map(|w| w.0))
        }
    }

    impl<T: TableValue> TableValue for Vec<T> {
        fn ser_table<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            s.collect_seq(self.iter().map(SerWrap))
        }

        fn de_table<'de, D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            Vec::<DeWrap<T>>::deserialize(d)
                .map(|vec| vec.into_iter().map(|w| w.0).collect())
        }
    }

    pub(crate) mod cmp_op {
        use super::*;

        #[derive(Serialize, Deserialize)]
        enum WireCmpOp {
            Eq,
            NotEq,
            Lt,
            LtEq,
            Gt,
            GtEq,
            IsDistinctFrom,
            IsNotDistinctFrom,
        }

        pub(crate) fn serialize<S: Serializer>(
            op: &Operator,
            s: S,
        ) -> Result<S::Ok, S::Error> {
            let wire = match *op {
                Operator::Eq => WireCmpOp::Eq,
                Operator::NotEq => WireCmpOp::NotEq,
                Operator::Lt => WireCmpOp::Lt,
                Operator::LtEq => WireCmpOp::LtEq,
                Operator::Gt => WireCmpOp::Gt,
                Operator::GtEq => WireCmpOp::GtEq,
                Operator::IsDistinctFrom => WireCmpOp::IsDistinctFrom,
                Operator::IsNotDistinctFrom => WireCmpOp::IsNotDistinctFrom,
                other => {
                    return Err(ser::Error::custom(format!(
                        "Unsupported comparison operator '{other}' in MATCH_RECOGNIZE classification proto"
                    )));
                }
            };
            wire.serialize(s)
        }

        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            d: D,
        ) -> Result<Operator, D::Error> {
            Ok(match WireCmpOp::deserialize(d)? {
                WireCmpOp::Eq => Operator::Eq,
                WireCmpOp::NotEq => Operator::NotEq,
                WireCmpOp::Lt => Operator::Lt,
                WireCmpOp::LtEq => Operator::LtEq,
                WireCmpOp::Gt => Operator::Gt,
                WireCmpOp::GtEq => Operator::GtEq,
                WireCmpOp::IsDistinctFrom => Operator::IsDistinctFrom,
                WireCmpOp::IsNotDistinctFrom => Operator::IsNotDistinctFrom,
            })
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct ExprRef(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SortExprRef(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct AggregateRef(pub(super) u32);

/// Wire representation of a DataFusion [`AggregateFunctionExpr`], preserving
/// its alias, UDAF definition, arguments, ordering, flags, and human display.
#[derive(Clone, PartialEq, Message)]
pub(super) struct ProtoAggregateExpr {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(message, optional, tag = "2")]
    aggregate: Option<PhysicalAggregateExprNode>,
}

/// Versioned outer `prost` envelope holding native DataFusion protobuf
/// side-tables (`PhysicalExpr`, `PhysicalSortExpr`, `AggregateFunctionExpr`,
/// `ScalarValue`, `Schema`, `Field`) plus a crate-private JSON IR payload
/// (`spec`) referencing those tables by `u32` index.
#[derive(Clone, PartialEq, Message)]
pub(super) struct ProtoTableEnvelope {
    #[prost(uint32, tag = "1")]
    pub(super) format_version: u32,
    #[prost(message, repeated, tag = "2")]
    pub(super) exprs: Vec<PhysicalExprNode>,
    #[prost(message, repeated, tag = "3")]
    pub(super) sort_exprs: Vec<PhysicalSortExprNode>,
    #[prost(message, repeated, tag = "4")]
    pub(super) aggregates: Vec<ProtoAggregateExpr>,
    #[prost(bytes = "vec", tag = "5")]
    pub(super) spec: Vec<u8>,
    #[prost(message, repeated, tag = "6")]
    pub(super) scalars: Vec<protobuf_common::ScalarValue>,
    #[prost(message, repeated, tag = "7")]
    pub(super) schemas: Vec<protobuf_common::Schema>,
    #[prost(message, repeated, tag = "8")]
    pub(super) fields: Vec<protobuf_common::Field>,
}

fn push_table_item<T>(table: &mut Vec<T>, item: T, kind: &str) -> Result<u32> {
    let idx = u32::try_from(table.len()).map_err(|_| {
        plan_datafusion_err!("MATCH_RECOGNIZE proto {kind} table overflow")
    })?;
    table.push(item);
    Ok(idx)
}

fn get_table_item<'a, T>(
    table: &'a [T],
    idx: u32,
    kind: &str,
    field: &str,
) -> Result<&'a T> {
    table.get(idx as usize).ok_or_else(|| {
        plan_datafusion_err!(
            "MATCH_RECOGNIZE proto {field} {kind} ref {idx} out of bounds for table len {}",
            table.len()
        )
    })
}

pub(super) struct EncodeTables<'a> {
    ctx: &'a ExecutionPlanEncodeCtx<'a>,
    env: ProtoTableEnvelope,
}

impl<'a> EncodeTables<'a> {
    pub(super) fn new(ctx: &'a ExecutionPlanEncodeCtx<'a>) -> Self {
        Self {
            ctx,
            env: ProtoTableEnvelope {
                format_version: SPEC_FORMAT_VERSION,
                ..ProtoTableEnvelope::default()
            },
        }
    }

    pub(super) fn push_expr(&mut self, expr: &Arc<dyn PhysicalExpr>) -> Result<ExprRef> {
        let encoded = self.ctx.encode_expr(expr)?;
        Ok(ExprRef(push_table_item(
            &mut self.env.exprs,
            encoded,
            "expr",
        )?))
    }

    pub(super) fn push_exprs<'b>(
        &mut self,
        exprs: impl IntoIterator<Item = &'b Arc<dyn PhysicalExpr>>,
    ) -> Result<Vec<ExprRef>> {
        exprs.into_iter().map(|e| self.push_expr(e)).collect()
    }

    pub(super) fn push_sort_exprs<'b>(
        &mut self,
        exprs: impl IntoIterator<Item = &'b PhysicalSortExpr>,
    ) -> Result<Vec<SortExprRef>> {
        let encoded = sort_exprs_try_to_proto(exprs, &self.ctx.expr_ctx())?;
        encoded
            .into_iter()
            .map(|item| {
                Ok(SortExprRef(push_table_item(
                    &mut self.env.sort_exprs,
                    item,
                    "sort_expr",
                )?))
            })
            .collect()
    }

    pub(super) fn push_aggregate(
        &mut self,
        agg: &Arc<AggregateFunctionExpr>,
    ) -> Result<AggregateRef> {
        let encoded = encode_aggregate_expr(agg, self.ctx)?;
        Ok(AggregateRef(push_table_item(
            &mut self.env.aggregates,
            encoded,
            "aggregate",
        )?))
    }

    pub(super) fn finish<T: Serialize>(mut self, spec: &T) -> Result<Vec<u8>> {
        let scope =
            serde_proto::ScopedValueTables::enter(serde_proto::ValueTables::default());
        let json = serde_json::to_vec(spec).map_err(|err| {
            internal_datafusion_err!("Failed to serialize MATCH_RECOGNIZE spec: {err}")
        })?;
        let values = scope.exit();
        self.env.spec = json;
        self.env.scalars = values.scalars;
        self.env.schemas = values.schemas;
        self.env.fields = values.fields;
        Ok(self.env.encode_to_vec())
    }
}

pub(super) struct DecodeTables<'a> {
    ctx: &'a ExecutionPlanDecodeCtx<'a>,
    env: ProtoTableEnvelope,
}

impl<'a> DecodeTables<'a> {
    pub(super) fn from_envelope<T: DeserializeOwned>(
        mut env: ProtoTableEnvelope,
        ctx: &'a ExecutionPlanDecodeCtx<'a>,
        name: &str,
    ) -> Result<(T, Self)> {
        if env.format_version != SPEC_FORMAT_VERSION {
            return plan_err!(
                "Unsupported {name} proto format_version {} (expected {SPEC_FORMAT_VERSION})",
                env.format_version
            );
        }
        let scope = serde_proto::ScopedValueTables::enter(serde_proto::ValueTables {
            scalars: std::mem::take(&mut env.scalars),
            schemas: std::mem::take(&mut env.schemas),
            fields: std::mem::take(&mut env.fields),
        });
        let spec: T = serde_json::from_slice(&env.spec).map_err(|err| {
            plan_datafusion_err!("Failed to decode {name} spec JSON: {err}")
        })?;
        let _ = scope.exit();
        Ok((spec, Self { ctx, env }))
    }

    pub(super) fn decode_bytes<T: DeserializeOwned>(
        payload: &[u8],
        ctx: &'a ExecutionPlanDecodeCtx<'a>,
        name: &str,
    ) -> Result<(T, Self)> {
        let env = ProtoTableEnvelope::decode(payload).map_err(|err| {
            plan_datafusion_err!("Failed to decode {name} protobuf: {err}")
        })?;
        Self::from_envelope(env, ctx, name)
    }

    pub(super) fn expr(
        &self,
        id: ExprRef,
        schema: &Schema,
        field: &str,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let node = get_table_item(&self.env.exprs, id.0, "expr", field)?;
        self.ctx.decode_expr(node, schema)
    }

    pub(super) fn sort_exprs(
        &self,
        ids: &[SortExprRef],
        schema: &Schema,
        field: &str,
    ) -> Result<Vec<PhysicalSortExpr>> {
        let nodes = ids
            .iter()
            .map(|id| {
                get_table_item(&self.env.sort_exprs, id.0, "sort_expr", field).cloned()
            })
            .collect::<Result<Vec<_>>>()?;
        sort_exprs_try_from_proto(&nodes, &self.ctx.expr_ctx(schema))
    }

    pub(super) fn aggregate(
        &self,
        id: AggregateRef,
        schema: &SchemaRef,
        field: &str,
    ) -> Result<Arc<AggregateFunctionExpr>> {
        let proto = get_table_item(&self.env.aggregates, id.0, "aggregate", field)?;
        decode_aggregate_expr(proto, schema, self.ctx, field)
    }
}

pub(super) fn required<T>(opt: Option<T>, field: &str) -> Result<T> {
    opt.ok_or_else(|| {
        plan_datafusion_err!("MATCH_RECOGNIZE proto missing required field '{field}'")
    })
}

pub(super) fn decode_unary_extension<M: Message + Default>(
    node: &PhysicalPlanNode,
    ctx: &ExecutionPlanDecodeCtx<'_>,
    name: &str,
) -> Result<(M, Arc<dyn ExecutionPlan>)> {
    let Some(PhysicalPlanType::Extension(extension)) = &node.physical_plan_type else {
        return internal_err!(
            "{name} expected Extension plan node, got {:?}",
            node.physical_plan_type
        );
    };
    let [input_node] = extension.inputs.as_slice() else {
        return plan_err!(
            "{name} expected 1 child plan, got {}",
            extension.inputs.len()
        );
    };
    let msg = M::decode(extension.node.as_slice())
        .map_err(|err| plan_datafusion_err!("Failed to decode {name} protobuf: {err}"))?;
    let input = ctx.decode_child(input_node)?;
    Ok((msg, input))
}

pub(super) fn usize_to_u64(value: usize, field: &str) -> Result<u64> {
    u64::try_from(value)
        .map_err(|_| plan_datafusion_err!("MATCH_RECOGNIZE proto {field} exceeds u64"))
}

pub(super) fn u64_to_usize(value: u64, field: &str) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| plan_datafusion_err!("MATCH_RECOGNIZE proto {field} exceeds usize"))
}

pub(super) fn decode_exprs(
    nodes: &[PhysicalExprNode],
    input_schema: &Schema,
    ctx: &ExecutionPlanDecodeCtx<'_>,
) -> Result<Vec<Arc<dyn PhysicalExpr>>> {
    nodes
        .iter()
        .map(|expr| ctx.decode_expr(expr, input_schema))
        .collect()
}

pub(super) fn encode_indices<'a>(
    values: impl IntoIterator<Item = &'a usize>,
    field: &str,
) -> Result<Vec<u64>> {
    values
        .into_iter()
        .map(|&v| usize_to_u64(v, field))
        .collect()
}

pub(super) fn decode_indices(values: Vec<u64>, field: &str) -> Result<Vec<usize>> {
    values.into_iter().map(|v| u64_to_usize(v, field)).collect()
}

pub(super) fn encode_schema(schema: &Schema) -> Result<protobuf_common::Schema> {
    Ok(schema.try_into()?)
}

pub(super) fn decode_schema(
    proto: Option<&protobuf_common::Schema>,
    field: &str,
) -> Result<SchemaRef> {
    Ok(Arc::new(required(proto, field)?.try_into()?))
}

fn encode_aggregate_expr(
    aggr_expr: &Arc<AggregateFunctionExpr>,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<ProtoAggregateExpr> {
    let expr = ctx.encode_expressions(aggr_expr.expressions().iter())?;
    let ordering_req = sort_exprs_try_to_proto(aggr_expr.order_bys(), &ctx.expr_ctx())?;
    Ok(ProtoAggregateExpr {
        name: aggr_expr.name().to_string(),
        aggregate: Some(PhysicalAggregateExprNode {
            aggregate_function: Some(
                physical_aggregate_expr_node::AggregateFunction::UserDefinedAggrFunction(
                    aggr_expr.fun().name().to_string(),
                ),
            ),
            expr,
            ordering_req,
            distinct: aggr_expr.is_distinct(),
            ignore_nulls: aggr_expr.ignore_nulls(),
            fun_definition: ctx.encode_udaf(aggr_expr.fun())?,
            human_display: aggr_expr.human_display().unwrap_or_default().to_string(),
            is_reversed: aggr_expr.is_reversed(),
        }),
    })
}

fn decode_aggregate_expr(
    proto: &ProtoAggregateExpr,
    input_schema: &SchemaRef,
    ctx: &ExecutionPlanDecodeCtx<'_>,
    field: &str,
) -> Result<Arc<AggregateFunctionExpr>> {
    let aggregate = required(proto.aggregate.as_ref(), field)?;
    let args = decode_exprs(&aggregate.expr, input_schema.as_ref(), ctx)?;
    let order_by = sort_exprs_try_from_proto(
        &aggregate.ordering_req,
        &ctx.expr_ctx(input_schema.as_ref()),
    )?;
    let Some(physical_aggregate_expr_node::AggregateFunction::UserDefinedAggrFunction(
        udaf_name,
    )) = aggregate.aggregate_function.as_ref()
    else {
        return internal_err!(
            "MATCH_RECOGNIZE proto '{field}' missing aggregate_function"
        );
    };
    let udaf = ctx.decode_udaf(udaf_name, aggregate.fun_definition.as_deref())?;
    let mut builder = AggregateExprBuilder::new(udaf, args)
        .schema(Arc::clone(input_schema))
        .alias(&proto.name)
        .with_ignore_nulls(aggregate.ignore_nulls)
        .with_distinct(aggregate.distinct)
        .order_by(order_by)
        .with_reversed(aggregate.is_reversed);
    if !aggregate.human_display.is_empty() {
        builder = builder.human_display(&aggregate.human_display);
    }
    builder.build().map(Arc::new)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion::common::ScalarValue;
    use serde::{Deserialize, Serialize};

    use super::serde_proto::{self, ScopedValueTables, ValueTables};

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Sample {
        #[serde(with = "serde_proto")]
        scalar: ScalarValue,
        #[serde(with = "serde_proto")]
        schema: SchemaRef,
        #[serde(with = "serde_proto")]
        field: Arc<Field>,
    }

    #[test]
    fn scoped_value_tables_round_trip_and_reject_oob_or_unscoped() {
        let field = Arc::new(Field::new("x", DataType::Float64, true));
        let sample = Sample {
            scalar: ScalarValue::Float64(Some(-0.0)),
            schema: Arc::new(Schema::new(vec![Arc::clone(&field)])),
            field,
        };
        assert!(serde_json::to_vec(&sample).is_err());

        let scope = ScopedValueTables::enter(ValueTables::default());
        let json = serde_json::to_vec(&sample).unwrap();
        let tables = scope.exit();
        assert_eq!(
            (
                tables.scalars.len(),
                tables.schemas.len(),
                tables.fields.len()
            ),
            (1, 1, 1)
        );
        assert_eq!(
            std::str::from_utf8(&json).unwrap(),
            r#"{"scalar":0,"schema":0,"field":0}"#
        );

        let decode_scope = ScopedValueTables::enter(tables);
        let decoded: Sample = serde_json::from_slice(&json).unwrap();
        let _ = decode_scope.exit();
        assert_eq!(decoded, sample);

        let bad_scope = ScopedValueTables::enter(ValueTables::default());
        let err = serde_json::from_slice::<Sample>(&json).unwrap_err();
        assert!(err.to_string().contains("out of bounds"), "{err}");
        drop(bad_scope);
        // Scope cleaned up after drop/error: unscoped decode still fails cleanly.
        assert!(serde_json::from_slice::<Sample>(&json).is_err());
    }
}
