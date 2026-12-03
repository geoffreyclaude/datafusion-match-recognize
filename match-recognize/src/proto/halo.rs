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

//! Protobuf codecs for [`HaloChunkExec`] and [`HaloFinalizeExec`].

use std::sync::Arc;

use datafusion::arrow::compute::SortOptions;
use datafusion::common::{Result, plan_err};
use datafusion::physical_expr_common::sort_expr::{
    optional_ordering_try_from_proto, optional_ordering_try_to_proto,
};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::proto::{
    ExecutionPlanDecodeCtx, ExecutionPlanEncodeCtx, ExtensionPlanFromProto,
};
use datafusion_proto::protobuf as protobuf_common;
use datafusion_proto::protobuf::{
    PhysicalExprNode, PhysicalPlanNode, PhysicalSortExprNode,
};
use prost::Message;

use crate::execution::physical::halo::{
    HaloChunkExec, HaloFinalizeExec, HaloFinalizeKeyMode,
};
use crate::proto::{
    decode_exprs, decode_indices, decode_schema, decode_unary_extension, encode_indices,
    encode_schema, u64_to_usize, usize_to_u64,
};

#[derive(Clone, PartialEq, Message)]
struct ProtoHaloChunkExec {
    #[prost(message, repeated, tag = "1")]
    required_input_ordering: Vec<PhysicalSortExprNode>,
    #[prost(message, repeated, tag = "2")]
    row_ordering: Vec<PhysicalSortExprNode>,
    #[prost(message, repeated, tag = "3")]
    partition_by: Vec<PhysicalExprNode>,
    #[prost(uint64, tag = "4")]
    core_rows: u64,
    #[prost(uint64, tag = "5")]
    max_match_rows: u64,
    #[prost(bool, tag = "6")]
    parallel_keyed: bool,
}

#[derive(Clone, PartialEq, Message)]
struct ProtoPartitionSortKey {
    #[prost(uint64, tag = "1")]
    column: u64,
    #[prost(bool, tag = "2")]
    descending: bool,
    #[prost(bool, tag = "3")]
    nulls_first: bool,
}

#[derive(Clone, PartialEq, Message)]
struct ProtoHaloFinalizeExec {
    #[prost(message, optional, tag = "1")]
    schema: Option<protobuf_common::Schema>,
    #[prost(uint64, optional, tag = "2")]
    group_column: Option<u64>,
    #[prost(uint64, tag = "3")]
    chunk_column: u64,
    #[prost(uint64, optional, tag = "4")]
    match_number_column: Option<u64>,
    #[prost(message, repeated, tag = "5")]
    partition_by_sort_keys: Vec<ProtoPartitionSortKey>,
    #[prost(uint64, repeated, tag = "6")]
    drop_columns: Vec<u64>,
}

pub(crate) fn encode_halo_chunk_exec(
    exec: &HaloChunkExec,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<PhysicalPlanNode> {
    let expr_ctx = ctx.expr_ctx();
    let msg = ProtoHaloChunkExec {
        required_input_ordering: optional_ordering_try_to_proto(
            exec.required_input_ordering_ref(),
            &expr_ctx,
        )?,
        row_ordering: optional_ordering_try_to_proto(exec.row_ordering(), &expr_ctx)?,
        partition_by: ctx.encode_expressions(exec.partition_by())?,
        core_rows: usize_to_u64(exec.core_rows(), "HaloChunkExec.core_rows")?,
        max_match_rows: usize_to_u64(
            exec.max_match_rows(),
            "HaloChunkExec.max_match_rows",
        )?,
        parallel_keyed: exec.parallel_keyed(),
    };
    ctx.extension_node::<HaloChunkExec>(msg.encode_to_vec(), exec.children())
}

impl ExtensionPlanFromProto for HaloChunkExec {
    const NAME: &'static str = "datafusion-match-recognize.HaloChunkExec";

    fn try_from_proto(
        node: &PhysicalPlanNode,
        ctx: &ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (msg, input) =
            decode_unary_extension::<ProtoHaloChunkExec>(node, ctx, "HaloChunkExec")?;
        let input_schema = input.schema();
        let expr_ctx = ctx.expr_ctx(input_schema.as_ref());
        let required_input_ordering =
            optional_ordering_try_from_proto(&msg.required_input_ordering, &expr_ctx)?;
        let row_ordering =
            optional_ordering_try_from_proto(&msg.row_ordering, &expr_ctx)?;
        let partition_by = decode_exprs(&msg.partition_by, input_schema.as_ref(), ctx)?;
        Ok(Arc::new(HaloChunkExec::try_new(
            input,
            required_input_ordering,
            row_ordering,
            partition_by,
            u64_to_usize(msg.core_rows, "HaloChunkExec.core_rows")?,
            u64_to_usize(msg.max_match_rows, "HaloChunkExec.max_match_rows")?,
            msg.parallel_keyed,
        )?))
    }
}

pub(crate) fn encode_halo_finalize_exec(
    exec: &HaloFinalizeExec,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<PhysicalPlanNode> {
    let (group_column, partition_by_sort_keys, drop_columns) = match exec.key_mode() {
        HaloFinalizeKeyMode::SinglePartition { group_column } => (
            group_column
                .map(|c| usize_to_u64(c, "HaloFinalizeExec.group_column"))
                .transpose()?,
            Vec::new(),
            Vec::new(),
        ),
        HaloFinalizeKeyMode::ParallelKeyed {
            partition_by_sort_keys,
        } => (
            None,
            partition_by_sort_keys
                .iter()
                .map(|&(column, opt)| {
                    Ok(ProtoPartitionSortKey {
                        column: usize_to_u64(
                            column,
                            "HaloFinalizeExec.partition_by_sort_keys",
                        )?,
                        descending: opt.descending,
                        nulls_first: opt.nulls_first,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            encode_indices(exec.drop_columns(), "HaloFinalizeExec.drop_columns")?,
        ),
    };
    let msg = ProtoHaloFinalizeExec {
        schema: Some(encode_schema(exec.schema().as_ref())?),
        group_column,
        chunk_column: usize_to_u64(exec.chunk_column(), "HaloFinalizeExec.chunk_column")?,
        match_number_column: exec
            .match_number_column()
            .map(|c| usize_to_u64(c, "HaloFinalizeExec.match_number_column"))
            .transpose()?,
        partition_by_sort_keys,
        drop_columns,
    };
    ctx.extension_node::<HaloFinalizeExec>(msg.encode_to_vec(), exec.children())
}

impl ExtensionPlanFromProto for HaloFinalizeExec {
    const NAME: &'static str = "datafusion-match-recognize.HaloFinalizeExec";

    fn try_from_proto(
        node: &PhysicalPlanNode,
        ctx: &ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (msg, input) = decode_unary_extension::<ProtoHaloFinalizeExec>(
            node,
            ctx,
            "HaloFinalizeExec",
        )?;
        let schema = decode_schema(msg.schema.as_ref(), "HaloFinalizeExec.schema")?;
        let chunk_column =
            u64_to_usize(msg.chunk_column, "HaloFinalizeExec.chunk_column")?;
        let match_number_column = msg
            .match_number_column
            .map(|c| u64_to_usize(c, "HaloFinalizeExec.match_number_column"))
            .transpose()?;
        if msg.partition_by_sort_keys.is_empty() {
            if !msg.drop_columns.is_empty() {
                return plan_err!(
                    "HaloFinalizeExec single-partition payload must not set drop_columns"
                );
            }
            return Ok(Arc::new(HaloFinalizeExec::try_new(
                input,
                schema,
                msg.group_column
                    .map(|c| u64_to_usize(c, "HaloFinalizeExec.group_column"))
                    .transpose()?,
                chunk_column,
                match_number_column,
            )?));
        }
        if msg.group_column.is_some() {
            return plan_err!(
                "HaloFinalizeExec parallel-keyed payload must not set group_column"
            );
        }
        let partition_by_sort_keys = msg
            .partition_by_sort_keys
            .iter()
            .map(|key| {
                Ok((
                    u64_to_usize(key.column, "HaloFinalizeExec.partition_by_sort_keys")?,
                    SortOptions {
                        descending: key.descending,
                        nulls_first: key.nulls_first,
                    },
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let drop_columns =
            decode_indices(msg.drop_columns, "HaloFinalizeExec.drop_columns")?;
        Ok(Arc::new(HaloFinalizeExec::try_new_parallel_keyed(
            input,
            schema,
            partition_by_sort_keys,
            chunk_column,
            match_number_column,
            drop_columns,
        )?))
    }
}
