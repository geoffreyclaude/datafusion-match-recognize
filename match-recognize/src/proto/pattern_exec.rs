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

//! Protobuf codec for [`MatchRecognizePatternExec`].

use std::num::NonZeroUsize;
use std::sync::Arc;

use datafusion::common::Result;
use datafusion::physical_expr_common::sort_expr::LexOrdering;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::proto::{
    ExecutionPlanDecodeCtx, ExecutionPlanEncodeCtx, ExtensionPlanFromProto,
};
use datafusion_proto::protobuf::PhysicalPlanNode;
use serde::{Deserialize, Serialize};

use crate::config::MatchRecognizeConfig;
use crate::execution::physical::MatchRecognizePatternExec;
use crate::execution::physical::exec::{
    BoundMatchPlan, MatchPlanDisplay, MatchPlanLayout, PlannedRuntimePolicy,
};
use crate::nfa::PatternCompileLimits;
use crate::proto::program::{
    WireExecutableMatchProgram, WirePattern, declared_symbols, decode_pattern,
    decode_program, encode_pattern, encode_program,
};
use crate::proto::{
    DecodeTables, EncodeTables, ExprRef, ProtoTableEnvelope, SortExprRef,
    decode_unary_extension,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireMatchPlanDisplay {
    pattern: WirePattern,
    symbol_execution_paths: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireMatchRecognizePatternExec {
    partition_by: Vec<ExprRef>,
    order_by: Vec<SortExprRef>,
    bypass_never_ordering: bool,
    program: WireExecutableMatchProgram,
    display: WireMatchPlanDisplay,
    pattern_compile_limits: PatternCompileLimits,
    compact_paths_disabled: bool,
    raw_float_groups: bool,
    candidate_start_core_rows: Option<NonZeroUsize>,
    fetch: Option<usize>,
    single_partition_fetch: bool,
}

fn clamp_limits(
    wire: PatternCompileLimits,
    worker: PatternCompileLimits,
) -> PatternCompileLimits {
    PatternCompileLimits {
        max_permute_branches: wire.max_permute_branches.min(worker.max_permute_branches),
        max_nfa_states: wire.max_nfa_states.min(worker.max_nfa_states),
        max_epsilon_closure_entries: wire
            .max_epsilon_closure_entries
            .min(worker.max_epsilon_closure_entries),
        max_dense_transition_cells: wire
            .max_dense_transition_cells
            .min(worker.max_dense_transition_cells),
    }
}

pub(crate) fn encode_pattern_exec(
    bound: &BoundMatchPlan,
    policy: PlannedRuntimePolicy,
    raw_float_groups: bool,
    candidate_start_core_rows: Option<NonZeroUsize>,
    fetch: Option<usize>,
    single_partition_fetch: bool,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<PhysicalPlanNode> {
    let layout = bound.layout();
    let display = bound.display();
    let mut tables = EncodeTables::new(ctx);
    let partition_by = tables.push_exprs(&layout.partition_by)?;
    let order_by = match &layout.order_by {
        Some(ordering) => tables.push_sort_exprs(ordering.iter())?,
        None => Vec::new(),
    };
    let program = encode_program(bound.program().as_ref(), &mut tables)?;
    let wire = WireMatchRecognizePatternExec {
        partition_by,
        order_by,
        bypass_never_ordering: layout.bypass_never_ordering,
        program,
        display: WireMatchPlanDisplay {
            pattern: encode_pattern(display.pattern()),
            symbol_execution_paths: display.symbol_execution_paths().to_vec(),
        },
        pattern_compile_limits: policy.pattern_compile_limits(),
        compact_paths_disabled: policy.compact_paths_disabled(),
        raw_float_groups,
        candidate_start_core_rows,
        fetch,
        single_partition_fetch,
    };
    ctx.extension_node::<MatchRecognizePatternExec>(
        tables.finish(&wire)?,
        vec![&layout.input],
    )
}

impl ExtensionPlanFromProto for MatchRecognizePatternExec {
    const NAME: &'static str = "datafusion-match-recognize.MatchRecognizePatternExec";

    fn try_from_proto(
        node: &PhysicalPlanNode,
        ctx: &ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (env, input) = decode_unary_extension::<ProtoTableEnvelope>(
            node,
            ctx,
            "MatchRecognizePatternExec",
        )?;
        let (wire, tables) = DecodeTables::from_envelope::<WireMatchRecognizePatternExec>(
            env,
            ctx,
            "MatchRecognizePatternExec",
        )?;
        let child_schema = input.schema();
        let worker_config = ctx
            .task_ctx()
            .session_config()
            .options()
            .extensions
            .get::<MatchRecognizeConfig>()
            .cloned()
            .unwrap_or_default();
        let limits = clamp_limits(
            wire.pattern_compile_limits,
            worker_config.limits.pattern_compile_limits(),
        );
        let program = Arc::new(decode_program(wire.program, limits, &tables)?);

        let partition_by = wire
            .partition_by
            .into_iter()
            .map(|id| {
                tables.expr(
                    id,
                    child_schema.as_ref(),
                    "MatchRecognizePatternExec.partition_by",
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let order_by = LexOrdering::new(tables.sort_exprs(
            &wire.order_by,
            child_schema.as_ref(),
            "MatchRecognizePatternExec.order_by",
        )?);
        let layout = MatchPlanLayout::try_new_with_bypass(
            input,
            partition_by,
            order_by,
            program.as_ref(),
            wire.bypass_never_ordering,
        )?;

        let symbols = declared_symbols(program.compiled_automaton())?;
        let display = MatchPlanDisplay::new(
            decode_pattern(wire.display.pattern),
            symbols,
            wire.display.symbol_execution_paths,
            program.as_ref(),
        );

        let bound = BoundMatchPlan::from_checked_parts(layout, program, display);
        let mut policy = PlannedRuntimePolicy::new(
            &bound,
            limits,
            wire.compact_paths_disabled,
            worker_config.diagnostics.disable_replay_free_advance,
            wire.raw_float_groups,
        );
        if wire.candidate_start_core_rows.is_some() {
            policy = policy.for_halo();
        }
        if wire.single_partition_fetch && wire.fetch.is_none() {
            return datafusion::common::plan_err!(
                "MatchRecognizePatternExec cannot set single_partition_fetch without fetch"
            );
        }
        Ok(Arc::new(MatchRecognizePatternExec::from_proto_parts(
            bound,
            policy,
            wire.raw_float_groups,
            wire.candidate_start_core_rows,
            wire.fetch,
            wire.single_partition_fetch,
        )))
    }
}
