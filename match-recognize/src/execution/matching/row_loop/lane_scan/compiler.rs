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

use std::alloc::Layout;
use std::mem::size_of_val;
use std::num::NonZeroU16;
use std::sync::Arc;

use crate::core::vm::{MAX_INLINE_REGISTERS, MAX_REGISTERS, NavigationLayout, VmTier};
use crate::execution::matching::program::validated_vm::ExecutableEvaluatorKernel;
use crate::execution::matching::program::validated_vm::RuntimeVmLayout;
#[cfg(test)]
use crate::execution::matching::row_loop::compiled_program::executable_programs_are_dense;
use crate::execution::matching::row_loop::lane_scan::LaneBoundaryAnchors;
use crate::execution::matching::row_loop::ordered_transitions::OrderedTransitionTable;
use crate::execution::matching::row_loop::types::PackedNavigationLayout;
use crate::execution::matching::{
    ExecutableSymbolEvaluator::Static, ExecutableSymbolProgram,
};
use crate::nfa::CompiledAutomaton;
use crate::planning::{ManagedAggregateBackendSet, SymbolRelationships};
use datafusion::common::Result;

use super::graph::{GraphLayout, analyze_graph};
use super::ir::{
    DirectEdge, DirectStateMeta, DirectSuffixReuse, LaneCapacity, LaneRejection,
    LaneScanProgram, LaneState, StaticProbeRemap,
};
use super::path::LanePathRun;
use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
use crate::execution::matching::graph::fallible_vec::{filled, reserved};
use crate::execution::matching::graph::replay_lag::{
    ReplayLagAnalysis, analyze_replay_lag,
};

#[derive(Clone, Copy)]
pub(crate) struct LaneSessionFacts {
    initial_registers: [u64; MAX_REGISTERS],
    register_words: usize,
    tier: VmTier,
    state_complete: bool,
    pub(in crate::execution::matching::row_loop) can_retire_ordered_siblings: bool,
    pub(in crate::execution::matching::row_loop) allow_direct_linear: bool,
    pub(in crate::execution::matching::row_loop) greedy_prefix_mask: u64,
    pub(in crate::execution::matching::row_loop) extent_only_output: bool,
    pub(in crate::execution::matching::row_loop) allow_optional_probe_remap: bool,
    has_lookahead_defines: bool,
}

impl LaneSessionFacts {
    pub(crate) fn new(
        layout: &RuntimeVmLayout,
        aggregate_backends: ManagedAggregateBackendSet,
        has_position_tracking: bool,
        has_labeled_position_tracking: bool,
        has_lookahead_defines: bool,
    ) -> Self {
        Self {
            initial_registers: layout.initial_registers(),
            register_words: layout.register_slot_count(),
            tier: layout.tier(),
            state_complete: aggregate_backends.supports_lifted_state()
                && !has_position_tracking
                && !has_labeled_position_tracking,
            can_retire_ordered_siblings: false,
            allow_direct_linear: true,
            greedy_prefix_mask: 0,
            extent_only_output: false,
            allow_optional_probe_remap: true,
            has_lookahead_defines,
        }
    }

    #[cfg(test)]
    pub(crate) const fn static_test() -> Self {
        Self {
            initial_registers: [0; MAX_REGISTERS],
            register_words: 0,
            tier: VmTier::Compact,
            can_retire_ordered_siblings: false,
            allow_direct_linear: true,
            greedy_prefix_mask: 0,
            extent_only_output: false,
            allow_optional_probe_remap: true,
            state_complete: true,
            has_lookahead_defines: false,
        }
    }
}

pub(crate) type LaneCompileOutcome =
    std::result::Result<Arc<LaneScanProgram>, LaneRejection>;

macro_rules! bounded {
    ($value:expr) => {
        match $value {
            Some(value) => value,
            None => return Ok(Err(LaneRejection::Capacity)),
        }
    };
}

fn add_layout<T>(total: &mut usize, count: usize) -> Option<()> {
    let bytes = Layout::array::<T>(count).ok()?.size();
    *total = total.checked_add(bytes)?;
    Some(())
}

pub(super) fn resource_layout_with_navigation(
    live_lanes: usize,
    runs_per_lane: usize,
    register_words: usize,
    navigation_words: usize,
) -> Option<(usize, usize, usize, usize, usize)> {
    // Active and successor generations plus one private sibling scratch lane
    // and one retained incumbent lane. Registers, navigation frames, and
    // histories use the same fixed slot count with their own strides.
    let lane_slots = live_lanes.checked_mul(2)?.checked_add(2)?;
    let register_slots = lane_slots.checked_mul(register_words)?;
    let navigation_slots = lane_slots.checked_mul(navigation_words)?;
    let history_slots = lane_slots.checked_mul(runs_per_lane)?;
    let mut retained = 0usize;
    add_layout::<LaneState>(&mut retained, lane_slots)?;
    add_layout::<u64>(&mut retained, register_slots)?;
    add_layout::<u64>(&mut retained, navigation_slots)?;
    add_layout::<LanePathRun>(&mut retained, history_slots)?;
    Some((
        lane_slots,
        register_slots,
        navigation_slots,
        history_slots,
        retained,
    ))
}

fn source_payload_floor_bytes(
    compiled: &CompiledAutomaton,
    programs: &[ExecutableSymbolProgram],
) -> Option<usize> {
    // Count only dense source tables that bound the lane encoding. Spare
    // capacity and expression allocations do not contribute to this limit.
    size_of_val(programs).checked_add(compiled.nfa().source_payload_floor_bytes())
}

pub(crate) fn control_rejection_with_navigation(
    compiled: &CompiledAutomaton,
    programs: &[ExecutableSymbolProgram],
    facts: LaneSessionFacts,
    navigation_layout: Option<&NavigationLayout>,
    relationships: &SymbolRelationships,
) -> std::result::Result<LaneBoundaryAnchors, LaneRejection> {
    let all_static = programs
        .iter()
        .filter_map(ExecutableSymbolProgram::user)
        .all(|p| matches!(p.evaluator(), Static));
    let boundary_anchors =
        match crate::execution::matching::graph::reachability::admission_with_anchors(
            compiled,
            relationships,
            all_static,
        ) {
            Ok(anchors) if !anchors.requires_partition_end() || all_static => anchors,
            Ok(_) => return Err(LaneRejection::Graph),
            Err(reason) => return Err(reason.into()),
        };
    if facts.has_lookahead_defines {
        return Err(LaneRejection::Evaluator);
    }
    let mut has_navigation = false;
    for program in programs.iter().filter_map(ExecutableSymbolProgram::user) {
        let evaluator = program.evaluator();
        if !matches!(
            evaluator.kernel(),
            ExecutableEvaluatorKernel::Static | ExecutableEvaluatorKernel::Typed
        ) || evaluator.may_read_history()
        {
            return Err(LaneRejection::Evaluator);
        }
        has_navigation |= !program.navigation_program().ops().is_empty();
    }
    let layout_matches = match (has_navigation, navigation_layout) {
        (false, None) => facts.tier == VmTier::Compact,
        (false, Some(layout)) => {
            !layout.has_navigation() && facts.tier == VmTier::Compact
        }
        (true, Some(layout)) => layout.has_navigation() && facts.tier == layout.vm_tier(),
        (true, None) => false,
    };
    if !layout_matches {
        return Err(LaneRejection::State);
    }
    if !facts.state_complete {
        return Err(LaneRejection::State);
    }
    Ok(boundary_anchors)
}

#[cfg(test)]
pub(crate) fn try_compile(
    compiled: &CompiledAutomaton,
    programs: &[ExecutableSymbolProgram],
    transitions: Arc<OrderedTransitionTable>,
    facts: LaneSessionFacts,
) -> Result<LaneCompileOutcome> {
    if !executable_programs_are_dense(programs, compiled.num_symbols()) {
        return datafusion::common::internal_err!(
            "MATCH_RECOGNIZE lane evaluator table diverges from dense symbol identity"
        );
    }
    let boundary_anchors = match control_rejection_with_navigation(
        compiled,
        programs,
        facts,
        None,
        &SymbolRelationships::default(),
    ) {
        Ok(anchors) => anchors,
        Err(reason) => return Ok(Err(reason)),
    };
    build_admitted_lane(
        compiled,
        programs,
        transitions,
        facts,
        None,
        boundary_anchors,
        &SymbolRelationships::default(),
    )
}

/// Build from the same dense symbol table and layout that passed Lane control
/// admission. The caller checks admission before building ordered transitions.
pub(in crate::execution::matching::row_loop) fn build_admitted_lane(
    compiled: &CompiledAutomaton,
    programs: &[ExecutableSymbolProgram],
    transitions: Arc<OrderedTransitionTable>,
    facts: LaneSessionFacts,
    navigation_layout: Option<&NavigationLayout>,
    boundary_anchors: LaneBoundaryAnchors,
    relationships: &SymbolRelationships,
) -> Result<LaneCompileOutcome> {
    let packed_navigation_layout = navigation_layout
        .filter(|layout| layout.has_navigation())
        .map(PackedNavigationLayout::try_new)
        .transpose()?
        .map(Arc::new);
    let navigation_words = packed_navigation_layout
        .as_deref()
        .map_or(0, PackedNavigationLayout::frame_words);
    let source_payload_floor_bytes =
        bounded!(source_payload_floor_bytes(compiled, programs));
    let source_relative_limit_bytes = bounded!(source_payload_floor_bytes.checked_mul(2));
    let all_static = programs
        .iter()
        .filter_map(ExecutableSymbolProgram::user)
        .all(|p| matches!(p.evaluator(), Static));
    let (graph, optimistic_history) = match analyze_graph(compiled, &transitions)? {
        Ok(graph) => (graph, false),
        Err(LaneRejection::Graph) if facts.can_retire_ordered_siblings || all_static => {
            let n = compiled.nfa().state_count();
            let extent_only = facts.extent_only_output
                && all_static
                && facts.register_words == 0
                && navigation_words == 0;
            let (static_live_lanes, can_fork, path_runs_per_lane) = if extent_only {
                let nfa = compiled.nfa();
                let live = (0..n)
                    .filter(|&i| {
                        !transitions
                            .sealed_range(nfa.state_id(i).unwrap())
                            .is_empty()
                    })
                    .count()
                    .max(1);
                (live, live > 1, 0)
            } else {
                // Static predicates are safe to replay. Stateful predicates need
                // the terminal-choice proof before speculative history is allowed.
                let (slots, _, _, _, fixed) = bounded!(resource_layout_with_navigation(
                    1,
                    0,
                    facts.register_words,
                    navigation_words,
                ));
                let remaining = bounded!(source_relative_limit_bytes.checked_sub(fixed));
                let runs = (remaining
                    / bounded!(slots.checked_mul(size_of::<LanePathRun>())))
                .min(compiled.max_match_rows().unwrap_or(usize::MAX))
                .min(u32::MAX as usize);
                if runs == 0 {
                    return Ok(Err(LaneRejection::Capacity));
                }
                (1, false, runs)
            };
            let cycle_positions = filled(n, u64::MAX, "ordered Lane cycle positions")?;
            (
                GraphLayout {
                    cycle_positions,
                    cycle_words: Vec::new(),
                    static_live_lanes,
                    can_fork,
                    path_runs_per_lane,
                },
                !extent_only,
            )
        }
        Err(reason) => return Ok(Err(reason)),
    };
    if transitions.edge_count() > u32::MAX as usize {
        return Ok(Err(LaneRejection::Capacity));
    }
    let mut encoded_program_bytes = bounded!(LaneScanProgram::encoded_size_bytes(
        &transitions,
        boundary_anchors,
        compiled.nfa().state_count(),
        &graph.cycle_positions,
        &graph.cycle_words,
    ));
    if let Some(layout) = packed_navigation_layout.as_deref() {
        encoded_program_bytes = bounded!(
            encoded_program_bytes
                .checked_add(2 * size_of::<usize>())
                .and_then(|bytes| bytes.checked_add(size_of::<PackedNavigationLayout>()))
                .and_then(|bytes| bytes.checked_add(layout.retained_bytes()?))
        );
    }
    // Payload-distinct frontiers are data-dependent. Reserve the largest fixed
    // bank that fits the existing source-relative budget; a capacity miss
    // restarts the uncommitted candidate on General instead of rejecting Lane
    // from a combinatorial worst-case bound.
    let (_, _, _, _, scratch_bytes) = bounded!(resource_layout_with_navigation(
        0,
        graph.path_runs_per_lane,
        facts.register_words,
        navigation_words,
    ));
    let mut live_lanes = bounded!(
        source_relative_limit_bytes
            .checked_sub(scratch_bytes)
            .map(|available| available / scratch_bytes)
            .filter(|&lanes| lanes != 0)
    );
    if !graph.can_fork {
        // Without a continuing fork, one lane suffices regardless of DEFINE payload.
        live_lanes = 1;
    } else if facts.register_words == 0 && navigation_words == 0 {
        // Empty payloads merge at each graph state, so the static frontier bound applies.
        live_lanes = live_lanes.min(graph.static_live_lanes);
    }
    let (_, _, _, _, scan_resource_bytes) = bounded!(resource_layout_with_navigation(
        live_lanes,
        graph.path_runs_per_lane,
        facts.register_words,
        navigation_words,
    ));
    if encoded_program_bytes > source_relative_limit_bytes
        || scan_resource_bytes > source_relative_limit_bytes
        || encoded_program_bytes
            .checked_add(scan_resource_bytes)
            .is_none()
    {
        return Ok(Err(LaneRejection::Capacity));
    }
    let exact_capacity = !optimistic_history
        && (!graph.can_fork
            || (facts.register_words == 0
                && navigation_words == 0
                && live_lanes >= graph.static_live_lanes));
    let capacity = LaneCapacity {
        live_lanes,
        path_runs_per_lane: graph.path_runs_per_lane,
        encoded_program_bytes,
        source_payload_floor_bytes,
        scan_resource_bytes,
    };
    let mut payload_symbols = 0;
    let mut idempotent_last_symbols = 0;
    // Lane admission already excludes accumulator state. A native predicate
    // with zero register words is just as valid as one with register writers.
    let mut direct_payload_work = Some(0usize);
    let mut symbol_payload_work = [0u8; 64];
    for program in programs.iter().filter_map(ExecutableSymbolProgram::user) {
        let idx = program.id().index();
        let bit = 1u64 << idx;
        let evaluator = program.evaluator();
        // LAST overwrites both the value and validity, including a trailing NULL.
        // FIRST/PREV and accumulation observe intermediate rows and cannot coalesce.
        if matches!(program.evaluator(), Static)
            && program.static_predicate_and_columns().is_empty()
            && program.static_predicate_or_columns().is_empty()
            && program.accumulation_program().ops().is_empty()
            && !program.navigation_program().ops().is_empty()
            && program
                .navigation_program()
                .ops()
                .iter()
                .all(|op| op.kind == crate::core::vm::NavigationKind::Last)
        {
            idempotent_last_symbols |= bit;
        }
        if evaluator.kernel() != ExecutableEvaluatorKernel::Static
            || !program.accumulation_program().ops().is_empty()
            || !program.navigation_program().ops().is_empty()
        {
            payload_symbols |= bit;
            let work = super::direct_payload::direct_payload_work(program);
            if let Some(cost) = work {
                // Oversized payloads must stay above the direct-loop work limit.
                symbol_payload_work[idx] = u8::try_from(cost).unwrap_or(u8::MAX);
            }
            direct_payload_work =
                direct_payload_work.and_then(|max| work.map(|cost| cost.max(max)));
        }
    }
    let closure_accepting = match boundary_anchors.accept_environment() {
        None => Arc::clone(compiled.unconditional_first_accepting_state()),
        Some(env) => {
            let state_count = compiled.nfa().state_count();
            let mut accepting = reserved(state_count, "boundary lane closure accepting")?;
            for index in 0..state_count {
                let state_id =
                    compiled.nfa().state_id(index).expect("sealed NFA state id");
                accepting.push(compiled.anchor_first_accepting_state(env, state_id));
            }
            Arc::from(accepting)
        }
    };
    let mut lane = LaneScanProgram {
        transitions,
        closure_accepting,
        boundary_anchors,
        cycle_positions: graph.cycle_positions.into_boxed_slice(),
        cycles: graph.cycle_words.into_boxed_slice(),
        capacity,
        optimistic_history,
        exact_capacity,
        greedy_prefix_mask: facts.greedy_prefix_mask,
        direct_open_head_exit_mask: 0,
        greedy_prefix_covers_continuations: false,
        sim_dom: Box::new([]),
        shadow_masks: Default::default(),
        bounded_replay_lag: None,

        initial_registers: facts.initial_registers,
        register_words: facts.register_words,
        navigation_layout: packed_navigation_layout,
        navigation_words,
        payload_symbols,
        idempotent_last_symbols,
        direct_payload_work: direct_payload_work
            .map_or(0, |n| u8::try_from(n).unwrap_or(u8::MAX)),
        direct_linear: facts.allow_direct_linear && direct_payload_work.is_some(),
        suffix_reuse: None,
        state_meta: Box::new([]),
        direct_edges: Box::new([]),
        static_probe_remap: None,
    };
    // Seal existing direct metadata first so optional simulation tables never
    // displace the direct loop near the source-relative capacity limit.
    lane.seal_direct_states_with_work(
        compiled,
        source_relative_limit_bytes,
        Some(&symbol_payload_work),
    )?;
    lane.direct_open_head_exit_mask =
        compute_direct_open_head_exit_mask(&lane, compiled, relationships);
    if exact_capacity
        && compiled.min_match_rows() > 0
        && !boundary_anchors.requires_partition_end()
    {
        if all_static {
            let replay_lag = analyze_replay_lag(
                compiled,
                relationships,
                facts.greedy_prefix_mask,
                true,
            )?;
            lane.attach_replay_lag(replay_lag, source_relative_limit_bytes);
        } else if lane.cycles.iter().all(|cycle| {
            cycle.iter().any(|&id| {
                let edge = lane.transitions.sealed_edge(id as usize);
                lane.closure_accepting[edge.next_state_id.index()].is_some()
            })
        }) {
            // Exact stateful Lane records every reachable cycle as a simple
            // cycle. If each visits an accepting state, a path cannot revisit
            // any state without advancing the winner, even across batches.
            lane.bounded_replay_lag = Some(lane.closure_accepting.len());
        }
    }
    if facts.allow_optional_probe_remap {
        lane.seal_static_probe_remap(compiled, source_relative_limit_bytes)?;
    }
    Ok(Ok(Arc::new(lane)))
}

/// Bitmask of terminal accepting symbols for disjoint static `P{m,} T`-shape
/// programs where the direct loop can resolve completed in-batch matches on an
/// open head and hand off any unfinished tail at the last terminating symbol.
fn compute_direct_open_head_exit_mask(
    lane: &LaneScanProgram,
    compiled: &CompiledAutomaton,
    relationships: &SymbolRelationships,
) -> u64 {
    if !lane.supports_direct_loop()
        || !lane.exact_capacity
        || lane.payload_symbols != 0
        || lane.requires_partition_start()
        || lane.requires_partition_end()
        || lane.greedy_prefix_mask == 0
        || lane.capacity.live_lanes != 1
        || compiled.min_match_rows() == 0
        || compiled.num_symbols() > u64::BITS as usize
    {
        return 0;
    }
    let mut disjoint = [0u64; 64];
    let sym_idx = |name: &str| -> Option<usize> {
        compiled
            .symbols_iter()
            .find(|(_, s)| s.eq_ignore_ascii_case(name))
            .map(|(id, _)| id.index())
            .filter(|&i| i < u64::BITS as usize)
    };
    for (left, right) in &relationships.disjoint {
        if let (Some(a), Some(b)) = (sym_idx(left), sym_idx(right)) {
            disjoint[a] |= 1u64 << b;
            disjoint[b] |= 1u64 << a;
        }
    }
    let mut exit_mask = 0u64;
    let mut cont_mask = 0u64;
    for meta in &lane.state_meta {
        let len = usize::from(meta.len);
        if len >= COARSE_WORK_BATCH_SIZE {
            return 0;
        }
        let edges = &lane.direct_edges[meta.start as usize..meta.start as usize + len];
        for (i, edge) in edges.iter().enumerate() {
            if edge.flags & DirectEdge::AFTER_ACCEPT != 0 {
                return 0;
            }
            let bit = 1u64 << edge.symbol;
            let accepting = edge.flags & DirectEdge::ACCEPTING != 0;
            let continuing = edge.flags & DirectEdge::CONTINUING != 0;
            if accepting {
                if continuing {
                    return 0;
                }
                exit_mask |= bit;
            }
            if continuing {
                cont_mask |= bit;
            }
            for other in &edges[i + 1..] {
                if disjoint[usize::from(edge.symbol)] & (1u64 << other.symbol) == 0 {
                    return 0;
                }
            }
        }
    }
    if exit_mask == 0 || cont_mask == 0 {
        return 0;
    }
    let mut rem = exit_mask;
    while rem != 0 {
        let sym = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        if cont_mask & !disjoint[sym] != 0 {
            return 0;
        }
    }
    exit_mask
}

impl LaneScanProgram {
    /// Attach optional replay-lag analysis after direct metadata is sealed,
    /// keeping `sim_dom` only when it fits within the remaining encoded limit.
    pub(super) fn attach_replay_lag(
        &mut self,
        mut replay_lag: ReplayLagAnalysis,
        limit: usize,
    ) {
        if !replay_lag.sim_dom.is_empty() {
            let mut with_sim = self.capacity.encoded_program_bytes;
            if add_layout::<u64>(&mut with_sim, replay_lag.sim_dom.len()).is_some()
                && with_sim <= limit
                && with_sim
                    .checked_add(self.capacity.scan_resource_bytes)
                    .is_some()
            {
                self.capacity.encoded_program_bytes = with_sim;
            } else {
                replay_lag.sim_dom = Box::new([]);
                replay_lag.masks = Default::default();
                replay_lag.bounded_replay_lag = None;
            }
        }
        self.greedy_prefix_covers_continuations =
            replay_lag.greedy_prefix_covers_continuations;
        self.sim_dom = replay_lag.sim_dom;
        self.shadow_masks = replay_lag.masks;
        self.bounded_replay_lag = replay_lag.bounded_replay_lag;
    }

    /// Ordinary Lane remains available when the optional tables exceed its encoded limit.
    #[cfg(test)]
    pub(super) fn seal_direct_states(
        &mut self,
        compiled: &CompiledAutomaton,
        limit: usize,
    ) -> Result<()> {
        self.seal_direct_states_with_work(compiled, limit, None)
    }

    fn seal_direct_states_with_work(
        &mut self,
        compiled: &CompiledAutomaton,
        limit: usize,
        symbol_payload_work: Option<&[u8; 64]>,
    ) -> Result<()> {
        let states = compiled.nfa().state_count();
        let edges = self.transitions.edge_count();
        let mut bytes = self.capacity.encoded_program_bytes;
        if states > usize::from(u16::MAX)
            || !self.direct_linear
            || self.register_words > MAX_INLINE_REGISTERS
            || self.navigation_words > MAX_INLINE_REGISTERS
            || usize::from(self.direct_payload_work) >= COARSE_WORK_BATCH_SIZE
            || add_layout::<DirectStateMeta>(&mut bytes, states).is_none()
            || add_layout::<DirectEdge>(&mut bytes, edges).is_none()
            || bytes > limit
        {
            return Ok(());
        }
        let mut state_meta = reserved(states, "direct state metadata")?;
        let mut direct_edges = reserved(edges, "direct edge flags")?;
        let accepting = &self.closure_accepting;
        for i in 0..states {
            let id = compiled.nfa().state_id(i).expect("sealed state");
            let outgoing = self.transitions.sealed_edges_for_state(id);
            let start = direct_edges.len();
            let mut symbols = 0;
            let mut payloads = 0;
            let mut payload_work_sum = 0usize;
            for edge in outgoing {
                let sym = edge.symbol_id.index();
                let bit = 1u64 << sym;
                symbols |= bit;
                let payload = self.payload_symbols & bit != 0;
                let edge_work = if payload {
                    payloads += 1;
                    let w = symbol_payload_work
                        .and_then(|table| table.get(sym).copied())
                        .filter(|&w| w != 0)
                        .unwrap_or(self.direct_payload_work);
                    payload_work_sum += usize::from(w);
                    w
                } else {
                    0
                };
                let next = edge.next_state_id;
                let next_range = self.transitions.sealed_range(next);
                let terminal = next_range.is_empty()
                    || (accepting[next.index()].is_some()
                        && self.transitions.sealed_edge(next_range.start).after_accept);
                let flags = (u8::from(payload) * DirectEdge::PAYLOAD)
                    | (u8::from(accepting[next.index()].is_some())
                        * DirectEdge::ACCEPTING)
                    | (u8::from(!terminal) * DirectEdge::CONTINUING)
                    | (u8::from(edge.after_accept) * DirectEdge::AFTER_ACCEPT)
                    | (u8::from(self.idempotent_last_symbols & bit != 0)
                        * DirectEdge::IDEMPOTENT_LAST_ONLY);
                direct_edges.push(DirectEdge {
                    next_state: u16::try_from(next.index())
                        .expect("direct state count checked"),
                    symbol: sym as u8,
                    flags,
                    work: edge_work,
                });
            }
            let len = outgoing.len().min(COARSE_WORK_BATCH_SIZE);
            let max_work = if len == COARSE_WORK_BATCH_SIZE {
                1
            } else {
                self.direct_row_bound_with_work(len, len, payloads, payload_work_sum)
                    .min(COARSE_WORK_BATCH_SIZE + 1)
            };
            state_meta.push(DirectStateMeta {
                start: start as u32,
                symbols,
                len: len as u16,
                max_work: max_work as u16,
            });
        }
        let root = state_meta[compiled.nfa().start_state().index()];
        // Saturated widths always hand off. At a narrower fork a subset of
        // enabled siblings can still fit even if the whole fork exceeds the budget.
        if usize::from(root.len) >= COARSE_WORK_BATCH_SIZE
            || (root.len == 1 && usize::from(root.max_work) > COARSE_WORK_BATCH_SIZE)
        {
            return Ok(());
        }
        // No cap: a capped winner's shorter suffix could extend beyond its end.
        // One accepting loop class makes the first enabled symbol independent
        // of the start, including overlaps. No payload or anchor may observe it.
        let entry = self
            .transitions
            .sealed_edges_for_state(compiled.nfa().start_state());
        if self.payload_symbols == 0
            && !compiled.has_anchors()
            && compiled.min_match_rows() == 1
            && compiled.max_match_rows().is_none()
            && !entry.is_empty()
            // Thompson alternatives have separate targets. Identical ordered
            // lists, including destination IDs, close the proof under every step.
            && entry.iter().all(|edge| {
                let repeated =
                    self.transitions.sealed_edges_for_state(edge.next_state_id);
                accepting[edge.next_state_id.index()].is_some()
                    && entry.len() == repeated.len()
                    && entry.iter().zip(repeated).all(|(a, b)| {
                        a.next_state_id == b.next_state_id
                            && a.symbol_id == b.symbol_id
                            && a.excluded == b.excluded
                            && !a.after_accept
                            && !b.after_accept
                    })
            })
        {
            self.suffix_reuse = Some(DirectSuffixReuse {
                body_mask: root.symbols,
                start: root.start,
                len: NonZeroU16::new(root.len).expect("non-empty suffix reuse root"),
            });
        }
        self.capacity.encoded_program_bytes = bytes;
        self.state_meta = state_meta.into_boxed_slice();
        self.direct_edges = direct_edges.into_boxed_slice();
        Ok(())
    }

    /// Assign dense bit positions (`0..64`) to reachable continuing states when
    /// raw NFA state count exceeds 64. Runs after baseline Lane and direct
    /// tables are committed so budget overflow declines only this table.
    pub(super) fn seal_static_probe_remap(
        &mut self,
        compiled: &CompiledAutomaton,
        limit: usize,
    ) -> Result<()> {
        let states = self.state_meta.len();
        if !self.supports_direct_loop()
            || self.payload_symbols != 0
            || self.requires_partition_end()
            || compiled.min_match_rows() == 0
            || states <= 64
        {
            return Ok(());
        }
        let start = compiled.nfa().start_state().index();
        if self.state_meta[start].len == 0 {
            return Ok(());
        }
        let Some(mut base_bytes) = self
            .capacity
            .encoded_program_bytes
            .checked_add(size_of::<StaticProbeRemap>())
        else {
            return Ok(());
        };
        if add_layout::<u8>(&mut base_bytes, states).is_none() || base_bytes > limit {
            return Ok(());
        }
        let mut raw_to_dense = filled(states, u8::MAX, "static probe dense state map")?;
        let mut dense_to_raw = [0u16; 64];
        raw_to_dense[start] = 0;
        dense_to_raw[0] = u16::try_from(start).expect("direct state count checked");
        let mut count = 1usize;
        let mut cursor = 0usize;
        while cursor < count {
            let raw = usize::from(dense_to_raw[cursor]);
            cursor += 1;
            let meta = self.state_meta[raw];
            let len = usize::from(meta.len);
            if len >= COARSE_WORK_BATCH_SIZE {
                // Saturated states always hand off to Lane in the reject probe
                // without inspecting their outgoing edge list.
                continue;
            }
            let edge_start = meta.start as usize;
            for edge in &self.direct_edges[edge_start..edge_start + len] {
                if edge.flags & DirectEdge::CONTINUING == 0 {
                    continue;
                }
                let next = usize::from(edge.next_state);
                if raw_to_dense[next] != u8::MAX {
                    continue;
                }
                if count == 64 {
                    return Ok(());
                }
                raw_to_dense[next] = count as u8;
                dense_to_raw[count] = edge.next_state;
                count += 1;
            }
        }
        let mut bytes = base_bytes;
        if add_layout::<u16>(&mut bytes, count).is_none()
            || bytes > limit
            || bytes
                .checked_add(self.capacity.scan_resource_bytes)
                .is_none()
        {
            return Ok(());
        }
        let mut reverse = reserved(count, "static probe reverse state map")?;
        reverse.extend_from_slice(&dense_to_raw[..count]);
        self.capacity.encoded_program_bytes = bytes;
        self.static_probe_remap = Some(Box::new(StaticProbeRemap {
            raw_to_dense: raw_to_dense.into_boxed_slice(),
            dense_to_raw: reverse.into_boxed_slice(),
        }));
        Ok(())
    }
}
