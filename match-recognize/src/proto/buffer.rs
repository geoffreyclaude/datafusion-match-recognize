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

//! Protobuf codec for [`MatchRecognizeBufferExec`].

use std::sync::Arc;

use datafusion::common::Result;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::proto::{
    ExecutionPlanDecodeCtx, ExecutionPlanEncodeCtx, ExtensionPlanFromProto,
};
use datafusion_proto::protobuf::PhysicalPlanNode;
use prost::Message;

use crate::optimizer::MatchRecognizeBufferExec;
use crate::proto::decode_unary_extension;

#[derive(Clone, PartialEq, Message)]
struct ProtoMatchRecognizeBufferExec {}

pub(crate) fn encode_buffer_exec(
    exec: &MatchRecognizeBufferExec,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<PhysicalPlanNode> {
    ctx.extension_node::<MatchRecognizeBufferExec>(
        ProtoMatchRecognizeBufferExec {}.encode_to_vec(),
        exec.children(),
    )
}

impl ExtensionPlanFromProto for MatchRecognizeBufferExec {
    const NAME: &'static str = "datafusion-match-recognize.MatchRecognizeBufferExec";

    fn try_from_proto(
        node: &PhysicalPlanNode,
        ctx: &ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (_, input) = decode_unary_extension::<ProtoMatchRecognizeBufferExec>(
            node,
            ctx,
            "MatchRecognizeBufferExec",
        )?;
        Ok(Arc::new(MatchRecognizeBufferExec::new(input)))
    }
}
