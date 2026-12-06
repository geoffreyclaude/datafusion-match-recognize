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

//! Online per-row shadow frontier for static Lane scans under `SKIP PAST LAST ROW`.

use datafusion::common::{DataFusionError::ResourcesExhausted as Oom, Result};
use datafusion::execution::memory_pool::MemoryReservation;

use crate::execution::matching::graph::fallible_vec::filled;
use crate::execution::matching::graph::replay_lag::ShadowMasks;
use crate::nfa::{AnchorEnvironment::PhysicalInterior, CompiledAutomaton};

/// Pool-accounted shadow state tracking undominated later starts.
pub(crate) struct ShadowFrontier {
    horizon: usize,
    earliest: Box<[usize]>,
    next_earliest: Box<[usize]>,
    active: u64,
    next_active: u64,
    best_accepted: Option<usize>,
    masks: ShadowMasks,
    // Declared last so boxed slices drop before releasing the reservation.
    _memory: MemoryReservation,
}

impl ShadowFrontier {
    pub(crate) fn try_new(
        state_count: usize,
        masks: ShadowMasks,
        memory: &MemoryReservation,
    ) -> Result<Self> {
        if !(1..=64).contains(&state_count) {
            return datafusion::common::internal_err!("shadow frontier needs 1..=64");
        }
        let reservation = memory.new_empty();
        reservation.try_resize(state_count * 2 * size_of::<usize>())?;
        Ok(Self {
            horizon: 0,
            earliest: filled(state_count, 0, "shadow starts")?.into_boxed_slice(),
            next_earliest: filled(state_count, 0, "shadow next starts")?
                .into_boxed_slice(),
            active: 0,
            next_active: 0,
            best_accepted: None,
            masks,
            _memory: reservation,
        })
    }

    #[inline]
    pub(crate) fn reset(&mut self, start: usize) {
        self.horizon = start;
        self.active = 0;
        self.next_active = 0;
        self.best_accepted = None;
    }

    #[inline]
    fn record_accept(&mut self, start: usize) {
        self.best_accepted = Some(self.best_accepted.map_or(start, |b| b.min(start)));
    }

    fn expand(
        &mut self,
        compiled: &CompiledAutomaton,
        sim_dom: &[u64],
        state: usize,
        start: usize,
        (eligible, primary_states, accept_mask): (u64, u64, u64),
    ) -> usize {
        let nfa = compiled.nfa();
        let state_id = nfa.state_id(state).expect("sealed");
        let dispatch = if compiled.has_anchors() {
            compiled.anchor_dispatch_closure(PhysicalInterior, state_id)
        } else {
            nfa.state(state_id).unconditional_dispatch()
        };
        let mut work = 0usize;
        for &disp_id in dispatch {
            let disp_state = nfa.state(disp_id);
            work += 1;
            if eligible & disp_state.transition_bitmap() == 0 {
                continue;
            }
            for (sym, targets) in disp_state.transition_rows() {
                if eligible & (1 << sym.index()) == 0 {
                    continue;
                }
                for &next in targets {
                    let target = next.index();
                    let bit = 1u64 << target;
                    if accept_mask & bit != 0 {
                        self.record_accept(start);
                    } else if sim_dom[target] & primary_states == 0
                        && self.masks.live & bit != 0
                    {
                        let slot = &mut self.next_earliest[target];
                        *slot = if self.next_active & bit == 0 {
                            self.next_active |= bit;
                            start
                        } else {
                            (*slot).min(start)
                        };
                    }
                }
            }
        }
        work
    }

    fn live_floor(&self, upper: usize) -> usize {
        let mut floor = self.best_accepted.map_or(upper, |b| upper.min(b));
        let mut active = self.active;
        while active != 0 {
            floor = floor.min(self.earliest[active.trailing_zeros() as usize]);
            active &= active - 1;
        }
        floor.max(self.horizon.saturating_add(1))
    }

    /// Advance by one physical row after the primary ordered executor steps it.
    pub(crate) fn step(
        &mut self,
        compiled: &CompiledAutomaton,
        sim_dom: &[u64],
        row: usize,
        eligible: u64,
        (primary_states, primary_accepted): (u64, bool),
        (candidate_end, at_end): (usize, bool),
    ) -> Result<(usize, usize)> {
        let next_row = row.checked_add(1).ok_or_else(|| Oom("shadow row".into()))?;
        if primary_accepted {
            self.reset(row);
            return Ok((next_row, 1));
        }
        self.next_active = 0;
        let accept_mask =
            self.masks.acc_int | if at_end { self.masks.acc_end } else { 0 };
        let row_masks = (eligible, primary_states, accept_mask);
        let (mut work, mut active) = (1usize, self.active);
        while active != 0 {
            let state = active.trailing_zeros() as usize;
            active &= active - 1;
            let start = self.earliest[state];
            work += 1;
            if !self.best_accepted.is_some_and(|best| best <= start) {
                work += self.expand(compiled, sim_dom, state, start, row_masks);
            }
        }
        if row > self.horizon && row < candidate_end && self.best_accepted.is_none() {
            work += 1;
            let start_state = self.masks.start as usize;
            if accept_mask & (1 << start_state) != 0 {
                self.best_accepted = Some(row);
            } else {
                work += self.expand(compiled, sim_dom, start_state, row, row_masks);
            }
        }
        std::mem::swap(&mut self.earliest, &mut self.next_earliest);
        (self.active, self.next_active) = (self.next_active, 0);
        Ok((self.live_floor(next_row.min(candidate_end)), work))
    }

    /// Flush virtual end-of-partition acceptance on a zero-row final head.
    pub(crate) fn flush_eof(
        &mut self,
        end_row: usize,
        candidate_end: usize,
        primary_accepted: bool,
    ) -> usize {
        if primary_accepted {
            self.reset(end_row.saturating_sub(1));
            return end_row;
        }
        let mut hits = self.active & self.masks.acc_end;
        while hits != 0 {
            self.record_accept(self.earliest[hits.trailing_zeros() as usize]);
            hits &= hits - 1;
        }
        (self.active, self.next_active) = (0, 0);
        self.live_floor(end_row.min(candidate_end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        NormalizedPattern, Pattern as P, RepetitionQuantifier as Q, Symbol,
    };
    use crate::execution::common::memory::new_unbounded_state_memory;
    use crate::execution::matching::graph::replay_lag::analyze_replay_lag;
    use crate::planning::SymbolRelationships;

    #[test]
    fn shadow_reset_halo_guard_sticky_accept_and_eof_flush() {
        let sym = |n: &str| P::Symbol(Symbol::Named(n.into()));
        let mk = |pat: P, d: &[(&str, &str)]| {
            let names: Vec<String> = pat.symbol_names().into_iter().collect();
            let c =
                CompiledAutomaton::compile(&NormalizedPattern::Ast(pat), &names).unwrap();
            let rel = SymbolRelationships {
                disjoint: d.iter().map(|(x, y)| ((*x).into(), (*y).into())).collect(),
                implies: vec![],
            };
            let a = analyze_replay_lag(&c, &rel, 0, true, true, None).unwrap();
            let m = new_unbounded_state_memory();
            let sf = ShadowFrontier::try_new(a.sim_dom.len(), a.masks, &m).unwrap();
            (c, a.sim_dom, sf)
        };
        let bit = |c: &CompiledAutomaton, n: &str| {
            let i = c
                .symbols_iter()
                .find(|(_, s)| s.eq_ignore_ascii_case(n))
                .unwrap()
                .0;
            1u64 << i.index()
        };
        let ap = P::Repetition(Box::new(sym("A")), Q::OneOrMore);
        let pat = P::Alternation(vec![
            P::Concat(vec![ap, sym("B")]),
            P::Concat(vec![sym("A"), sym("C")]),
            sym("D"),
        ]);
        let (c, dom, mut sf) = mk(pat, &[("A", "B"), ("A", "C"), ("B", "C")]);
        let (ba, bd) = (bit(&c, "A"), bit(&c, "D"));
        let go = |sf: &mut ShadowFrontier, c: &_, d: &[_], r, m, a, ce| {
            sf.step(c, d, r, m, (0, a), (ce, false)).unwrap().0
        };
        sf.reset(0);
        for (r, m, acc, exp) in [
            (0, ba, false, 1),
            (1, ba, false, 1),
            (2, ba, true, 3),
            (3, bd, false, 3),
            (4, ba, false, 3),
        ] {
            assert_eq!(go(&mut sf, &c, &dom, r, m, acc, 4), exp);
        }
        assert_eq!(sf.best_accepted, Some(3));
        sf.reset(0);
        assert_eq!(go(&mut sf, &c, &dom, 0, ba, false, 2), 1);
        assert_eq!(go(&mut sf, &c, &dom, 2, bd, false, 2), 2);
        assert_eq!((sf.best_accepted, sf.flush_eof(3, 2, false)), (None, 2));
        sf.reset(0);
        assert_eq!(go(&mut sf, &c, &dom, 2, ba, true, 2), 3);
        assert_eq!(go(&mut sf, &c, &dom, 3, bd, false, 2), 3);

        let epat = P::Concat(vec![sym("A"), sym("B"), P::Symbol(Symbol::End)]);
        let (ec, edom, mut esf) = mk(epat, &[("A", "B")]);
        let (ea, eb) = (bit(&ec, "A"), bit(&ec, "B"));
        esf.reset(0);
        for (r, m) in [(0, ea), (1, ea), (2, eb)] {
            assert_eq!(go(&mut esf, &ec, &edom, r, m, false, 3), 1);
        }
        assert_eq!(esf.flush_eof(3, 3, false), 1);
        assert_eq!((esf.active, esf.best_accepted), (0, Some(1)));
    }
}
