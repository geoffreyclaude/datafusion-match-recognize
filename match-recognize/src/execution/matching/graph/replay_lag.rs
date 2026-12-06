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

//! Simulation dominance and bounded replay-lag analysis for static Lane scans.

use std::collections::HashMap;

use crate::nfa::{AnchorEnvironment as Env, CompiledAutomaton};
use crate::planning::SymbolRelationships;
use datafusion::common::{DataFusionError::ResourcesExhausted as Oom, Result};

use super::fallible_vec::{filled, reserved};

const MAX_STATES: usize = u64::BITS as usize;
const MAX_PRODUCT_PAIRS: usize = 256;
const MAX_PRODUCT_WORK: usize = 4_096;

/// Precomputed state bitmasks shared with `ShadowFrontier`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ShadowMasks {
    pub(crate) start: u8,
    pub(crate) acc_int: u64,
    pub(crate) acc_end: u64,
    pub(crate) live: u64,
}

/// Static simulation dominance and replay-lag bound for a Lane automaton.
#[derive(Debug, Default)]
pub(crate) struct ReplayLagAnalysis {
    pub(crate) sim_dom: Box<[u64]>,
    pub(crate) masks: ShadowMasks,
    pub(crate) bounded_replay_lag: Option<usize>,
    pub(crate) greedy_prefix_covers_continuations: bool,
}

struct PairGraph<'a> {
    edges: &'a [Vec<(u8, u8)>],
    masks: ShadowMasks,
    accept_syms: &'a [u64; MAX_STATES],
    implies: &'a [u64; MAX_STATES],
    disjoint: &'a [u64; MAX_STATES],
    sim_dom: &'a [u64],
    memo: HashMap<(u8, u8), usize>,
    max_pairs: usize,
    work_left: usize,
}

impl PairGraph<'_> {
    /// Longest undominated vertex path reachable in one step from `(primary, shadow)`.
    fn dfs(&mut self, primary: u8, shadow: u8) -> Option<usize> {
        let accept_int = self.masks.acc_int;
        let live = self.masks.live;
        let primary_accepts = self.accept_syms[primary as usize];
        let mut best = 0usize;
        for &(p_sym, p_next) in &self.edges[primary as usize] {
            self.work_left = self.work_left.checked_sub(1)?;
            let p_bit = 1u64 << p_next;
            if accept_int & p_bit != 0 || self.edges[p_next as usize].is_empty() {
                continue;
            }
            let p_disjoint = self.disjoint[p_sym as usize];
            let p_implies = self.implies[p_sym as usize];
            for &(s_sym, s_next) in &self.edges[shadow as usize] {
                self.work_left = self.work_left.checked_sub(1)?;
                let s_bit = 1u64 << s_next;
                if p_disjoint & (1 << s_sym) != 0
                    || (self.implies[s_sym as usize] | p_implies) & primary_accepts != 0
                {
                    continue;
                }
                if accept_int & s_bit != 0 {
                    return None;
                }
                if live & s_bit == 0 || self.sim_dom[s_next as usize] & p_bit != 0 {
                    continue;
                }
                let depth = match self.memo.get(&(p_next, s_next)) {
                    Some(&0) => return None,
                    Some(&cached) => cached,
                    None if self.memo.len() == self.max_pairs => return None,
                    None => {
                        self.memo.insert((p_next, s_next), 0);
                        let depth = self.dfs(p_next, s_next)? + 1;
                        self.memo.insert((p_next, s_next), depth);
                        depth
                    }
                };
                best = best.max(depth);
            }
        }
        Some(best)
    }
}

/// Compute `PhysicalInterior` simulation dominance and a conservative replay-lag bound.
pub(crate) fn analyze_replay_lag(
    compiled: &CompiledAutomaton,
    relationships: &SymbolRelationships,
    greedy_mask: u64,
    exact_capacity: bool,
    all_static: bool,
    budgets: Option<(usize, usize)>,
) -> Result<ReplayLagAnalysis> {
    let nfa = compiled.nfa();
    let state_count = nfa.state_count();
    let symbol_count = compiled.num_symbols();
    let has_possessive = nfa
        .states()
        .any(|s| !s.possessive_transition_controls().is_empty());
    if !all_static
        || !(1..=MAX_STATES).contains(&state_count)
        || symbol_count > MAX_STATES
        || (has_possessive
            && !super::reachability::possessive_controls_are_redundant(
                compiled,
                relationships,
            ))
    {
        return Ok(ReplayLagAnalysis::default());
    }
    let start = nfa.start_state().index();
    let env = compiled.has_anchors().then_some(Env::PhysicalInterior);
    let unconditional = compiled.unconditional_first_accepting_state();
    let (mut accept_int, mut accept_end) = (0u64, 0u64);
    let mut edges: Vec<Vec<(u8, u8)>> = reserved(state_count, "replay-lag edges")?;
    for state_idx in 0..state_count {
        let state_id = nfa.state_id(state_idx).expect("sealed state");
        let int_acc = env.map_or(unconditional[state_idx], |e| {
            compiled.anchor_first_accepting_state(e, state_id)
        });
        accept_int |= u64::from(int_acc.is_some()) << state_idx;
        let end_acc = compiled.has_end_anchor()
            && compiled
                .anchor_first_accepting_state(Env::VirtualEnd, state_id)
                .is_some();
        accept_end |= u64::from(end_acc) << state_idx;
        let accept_rank = compiled.accepting_preference_rank(state_id, env);
        let dispatch = env.map_or_else(
            || nfa.state(state_id).unconditional_dispatch(),
            |e| compiled.anchor_dispatch_closure(e, state_id),
        );
        let mut state_edges = Vec::new();
        for (idx, &disp_id) in dispatch.iter().enumerate() {
            if accept_rank.is_some_and(|rank| {
                compiled.dispatch_preference_rank(state_id, env, idx) > rank
            }) {
                continue;
            }
            for (sym, targets) in nfa.state(disp_id).transition_rows() {
                let sym = sym.index() as u8;
                state_edges
                    .try_reserve(targets.len())
                    .map_err(|e| Oom(e.to_string()))?;
                state_edges.extend(targets.iter().map(|&tgt| (sym, tgt.index() as u8)));
            }
        }
        edges.push(state_edges);
    }
    let (mut reach, mut live) = (1u64 << start, accept_int | accept_end);
    let mut accept_syms = [0u64; MAX_STATES];
    loop {
        let prev = (reach, live);
        for (src, state_edges) in edges.iter().enumerate() {
            for &(sym, tgt) in state_edges {
                reach |= u64::from(reach & (1 << src) != 0) << tgt;
                accept_syms[src] |= u64::from(accept_int & (1 << tgt) != 0) << sym;
                live |= u64::from(live & (1 << tgt) != 0) << src;
            }
        }
        if (reach, live) == prev {
            break;
        }
    }
    let (mut implies, mut disjoint) = ([0u64; MAX_STATES], [0u64; MAX_STATES]);
    (1..symbol_count).for_each(|sym| implies[sym] = 1u64 << sym);
    let find_sym = |name: &str| {
        compiled
            .symbols_iter()
            .find(|(_, sym_name)| sym_name.eq_ignore_ascii_case(name))
            .map(|(id, _)| id.index())
    };
    for (lhs, rhs) in &relationships.implies {
        if let (Some(lhs), Some(rhs)) = (find_sym(lhs), find_sym(rhs)) {
            implies[lhs] |= 1u64 << rhs;
        }
    }
    for mid in 1..symbol_count {
        let mid_mask = implies[mid];
        for mask in &mut implies[1..symbol_count] {
            if *mask & (1 << mid) != 0 {
                *mask |= mid_mask;
            }
        }
    }
    for (lhs, rhs) in &relationships.disjoint {
        if let (Some(lhs), Some(rhs)) = (find_sym(lhs), find_sym(rhs)) {
            let implied_by = |target: usize| {
                (1..symbol_count).fold(0u64, |m, i| {
                    m | u64::from(implies[i] & (1u64 << target) != 0) << i
                })
            };
            let (lhs_sub, rhs_sub) = (implied_by(lhs), implied_by(rhs));
            for (offset, mask) in disjoint[1..symbol_count].iter_mut().enumerate() {
                let bit = 1u64 << (offset + 1);
                let other = if lhs_sub & bit != 0 { rhs_sub } else { 0 }
                    | if rhs_sub & bit != 0 { lhs_sub } else { 0 };
                *mask |= other & !bit;
            }
        }
    }
    let all_states = u64::MAX >> (MAX_STATES - state_count);
    let mut dom = filled(state_count, all_states, "sim dom")?;
    for (state, mask) in dom.iter_mut().enumerate() {
        if accept_int & (1 << state) != 0 {
            *mask = accept_int;
        } else if accept_end & (1 << state) != 0 {
            *mask = accept_int | accept_end;
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for q in 0..state_count {
            let mut candidates = if accept_int & (1 << q) != 0 {
                0
            } else {
                dom[q] & !accept_int & !(1 << q)
            };
            while candidates != 0 {
                let p = candidates.trailing_zeros() as usize;
                candidates &= candidates - 1;
                let simulates = edges[q].iter().all(|&(q_sym, q_next)| {
                    live & (1 << q_next) == 0
                        || edges[p].iter().any(|&(p_sym, p_next)| {
                            implies[q_sym as usize] & (1 << p_sym) != 0
                                && dom[q_next as usize] & (1 << p_next) != 0
                        })
                });
                if !simulates {
                    dom[q] &= !(1 << p);
                    changed = true;
                }
            }
        }
    }
    let sim_dom = dom.into_boxed_slice();
    let masks = ShadowMasks {
        start: start as u8,
        acc_int: accept_int,
        acc_end: accept_end,
        live,
    };
    let prefix_implies = |continuations_only: bool| {
        greedy_mask != 0
            && (0..state_count)
                .filter(|&src| reach & (1 << src) != 0)
                .all(|src| {
                    edges[src].iter().all(|&(sym, tgt)| {
                        (continuations_only && edges[tgt as usize].is_empty())
                            || implies[sym as usize] & greedy_mask != 0
                    })
                })
    };
    let (max_pairs, work_left) = budgets.unwrap_or((MAX_PRODUCT_PAIRS, MAX_PRODUCT_WORK));
    let eligible =
        exact_capacity && compiled.min_match_rows() > 0 && !compiled.has_end_anchor();
    let bounded_replay_lag = match () {
        _ if !eligible => None,
        _ if compiled.has_mandatory_start_anchor_prefix() => Some(0),
        _ if compiled.has_anchors() => None,
        _ if prefix_implies(false) => Some(0),
        _ if accept_int & (1 << start) != 0 => None,
        _ => {
            let mut memo = HashMap::new();
            memo.try_reserve(max_pairs)
                .map_err(|e| Oom(e.to_string()))?;
            let mut graph = PairGraph {
                edges: &edges,
                masks,
                accept_syms: &accept_syms,
                implies: &implies,
                disjoint: &disjoint,
                sim_dom: &sim_dom,
                memo,
                max_pairs,
                work_left,
            };
            (0..state_count as u8)
                .filter(|&p| reach & (1 << p) != 0)
                .try_fold(0usize, |best, p| Some(best.max(graph.dfs(p, start as u8)?)))
        }
    };
    Ok(ReplayLagAnalysis {
        sim_dom,
        masks,
        bounded_replay_lag,
        greedy_prefix_covers_continuations: !compiled.has_anchors()
            && prefix_implies(true),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        NormalizedPattern, Pattern as P, RepetitionQuantifier as Q, Symbol,
    };
    use crate::execution::matching::row_loop::compiled_program::greedy_prefix_mask;

    #[test]
    fn bounded_replay_lag_positive_negative_and_budgets() {
        let sym = |n: &str| P::Symbol(Symbol::Named(n.into()));
        let pl = |p: P| P::Repetition(Box::new(p), Q::OneOrMore);
        let rel = |d: &[(&str, &str)], i: &[(&str, &str)]| SymbolRelationships {
            disjoint: d.iter().map(|(x, y)| ((*x).into(), (*y).into())).collect(),
            implies: i.iter().map(|(x, y)| ((*x).into(), (*y).into())).collect(),
        };
        let lag_b = |pat: P, d: &[(&str, &str)], i: &[(&str, &str)], b| {
            let norm = NormalizedPattern::Ast(pat.clone());
            let names: Vec<String> = pat.symbol_names().into_iter().collect();
            let c = CompiledAutomaton::compile(&norm, &names).unwrap();
            let gm = greedy_prefix_mask(&norm, &c);
            analyze_replay_lag(&c, &rel(d, i), gm, true, true, b).unwrap()
        };
        let lag = |pat: P, d, i| lag_b(pat, d, i, None);
        let (a, b, c, d) = (sym("A"), sym("B"), sym("C"), sym("D"));
        let (ab, abc) = (&[("A", "B")][..], &[("A", "B"), ("A", "C"), ("B", "C")][..]);
        let ia = &[("B", "A"), ("C", "A")][..];
        let ap_b = P::Concat(vec![pl(a.clone()), b.clone()]);
        let ap_c = P::Concat(vec![pl(a.clone()), c.clone()]);
        let ac = P::Concat(vec![a.clone(), c.clone()]);
        let a_b = P::Concat(vec![a.clone(), b.clone()]);
        let a_bp_c = P::Concat(vec![a.clone(), pl(b.clone()), c.clone()]);
        let anc = P::Concat(vec![P::Symbol(Symbol::Start), pl(a.clone()), b.clone()]);
        let ap_bp_c = P::Concat(vec![pl(a.clone()), pl(b.clone()), c.clone()]);
        for (pat, dj, im, exp) in [
            (ap_b.clone(), ab, &[][..], Some(0)),
            (a_bp_c.clone(), &[], &[], Some(0)),
            (anc, &[], &[], Some(0)),
            (ap_bp_c.clone(), &[], ia, Some(0)),
            (
                P::Alternation(vec![ap_b.clone(), ac.clone()]),
                abc,
                &[],
                Some(1),
            ),
            (pl(ap_b.clone()), ab, &[], Some(0)),
        ] {
            assert_eq!(lag(pat.clone(), dj, im).bounded_replay_lag, exp, "{pat:?}");
        }
        let ov = lag(a_bp_c, &[], &[]);
        assert!(
            ov.sim_dom
                .iter()
                .enumerate()
                .any(|(q, &m)| m & !(1 << q) != 0)
        );
        let perm = P::Permute(vec![Symbol::Named("A".into()), Symbol::Named("B".into())]);
        let bb_c = P::Concat(vec![pl(P::Concat(vec![b.clone(), b])), c.clone()]);
        let nest = P::Concat(vec![pl(P::Concat(vec![pl(a_b.clone()), c.clone()])), d]);
        for (pat, dj, im) in [
            (
                P::Alternation(vec![ap_b.clone(), ap_c.clone()]),
                &[][..],
                ia,
            ),
            (P::Alternation(vec![a_b, ap_c]), &[], ia),
            (P::Concat(vec![pl(perm), c]), abc, &[]),
            (nest, &[], &[]),
            (P::Concat(vec![pl(a), bb_c]), &[], &[]),
            (ap_bp_c, &[], &[]),
        ] {
            assert_eq!(lag(pat.clone(), dj, im).bounded_replay_lag, None, "{pat:?}");
        }
        let alt = P::Alternation(vec![ap_b, ac]);
        for (b, exp) in [((256, 4096), Some(1)), ((0, 4096), None), ((256, 1), None)] {
            assert_eq!(
                lag_b(alt.clone(), abc, &[], Some(b)).bounded_replay_lag,
                exp
            );
        }
    }
}
