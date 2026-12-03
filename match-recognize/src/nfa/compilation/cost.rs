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

//! Estimates NFA size and rejects compilation that exceeds configured limits.

use std::collections::HashMap;
use std::fmt;

use crate::core::{Pattern, RepetitionQuantifier, Symbol};
use datafusion::common::{DataFusionError, Result};

pub(crate) const METRIC_PERMUTE_BRANCHES: &str = "permute branches";
pub(crate) const METRIC_NFA_STATES: &str = "NFA states";
pub(crate) const METRIC_DENSE_TRANSITION_CELLS: &str = "dense transition cells";
pub(crate) const METRIC_EPSILON_CLOSURE_ENTRIES: &str = "epsilon closure entries";

/// User-configurable limits for MATCH_RECOGNIZE NFA compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    feature = "proto",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct PatternCompileLimits {
    /// Maximum deduplicated branches that a `PERMUTE(...)` pattern may expand into.
    pub max_permute_branches: usize,
    /// Maximum number of states in the compiled NFA.
    pub max_nfa_states: usize,
    /// Maximum conservatively accounted entries across epsilon closure tables.
    pub max_epsilon_closure_entries: usize,
    /// Maximum transition-table entries (`states × symbol IDs`) allocated during finalization.
    pub max_dense_transition_cells: usize,
}

impl Default for PatternCompileLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl PatternCompileLimits {
    /// Conservative defaults for public pattern compilation.
    pub const DEFAULT: Self = Self {
        max_permute_branches: 5_040,
        max_nfa_states: 250_000,
        max_epsilon_closure_entries: 3_000_000,
        max_dense_transition_cells: 4_000_000,
    };
}

pub(crate) fn compile_cost_error(
    metric: &str,
    actual: impl fmt::Display,
    limit: usize,
    pattern: &str,
) -> DataFusionError {
    DataFusionError::Plan(format!(
        "MATCH_RECOGNIZE pattern compile cost exceeds limit: {metric} {actual} > {limit} for pattern {pattern}"
    ))
}

pub(crate) fn compile_cost_err<T>(
    metric: &str,
    actual: impl fmt::Display,
    limit: usize,
    pattern: &str,
) -> Result<T> {
    Err(compile_cost_error(metric, actual, limit, pattern))
}

pub(crate) fn validate_pattern_compile_cost(
    pattern: &Pattern,
    resolved_symbol_count: usize,
    limits: PatternCompileLimits,
) -> Result<()> {
    let pattern_display = pattern.to_string();
    let max_permute_branches =
        max_permute_branch_count(pattern, &pattern_display, limits)?;
    if max_permute_branches > limits.max_permute_branches {
        return compile_cost_err(
            METRIC_PERMUTE_BRANCHES,
            max_permute_branches,
            limits.max_permute_branches,
            &pattern_display,
        );
    }

    let states = checked_add(
        estimate_fragment(pattern, &pattern_display, limits)?,
        1,
        METRIC_NFA_STATES,
        limits.max_nfa_states,
        &pattern_display,
    )?;
    if states > limits.max_nfa_states {
        return compile_cost_err(
            METRIC_NFA_STATES,
            states,
            limits.max_nfa_states,
            &pattern_display,
        );
    }

    validate_dense_transition_cells(
        states,
        resolved_symbol_count,
        limits,
        &pattern_display,
    )?;
    Ok(())
}

pub(crate) fn validate_dense_transition_cells(
    state_count: usize,
    resolved_symbol_count: usize,
    limits: PatternCompileLimits,
    pattern_display: &str,
) -> Result<usize> {
    let cells = checked_mul(
        state_count,
        resolved_symbol_count,
        METRIC_DENSE_TRANSITION_CELLS,
        limits.max_dense_transition_cells,
        pattern_display,
    )?;
    if cells > limits.max_dense_transition_cells {
        return compile_cost_err(
            METRIC_DENSE_TRANSITION_CELLS,
            cells,
            limits.max_dense_transition_cells,
            pattern_display,
        );
    }
    Ok(cells)
}

pub(crate) fn validate_permutation_branch_count(
    symbols: &[Symbol],
    limits: PatternCompileLimits,
    pattern: &str,
) -> Result<usize> {
    let branch_count = permutation_branch_count(symbols, pattern, limits)?;
    if branch_count > limits.max_permute_branches {
        return compile_cost_err(
            METRIC_PERMUTE_BRANCHES,
            branch_count,
            limits.max_permute_branches,
            pattern,
        );
    }
    Ok(branch_count)
}

fn permutation_branch_count(
    symbols: &[Symbol],
    pattern: &str,
    limits: PatternCompileLimits,
) -> Result<usize> {
    let (branches, _) = permutation_counts(symbols, pattern, limits)?;
    Ok(branches)
}

fn permutation_counts<'a>(
    symbols: &'a [Symbol],
    pattern: &str,
    limits: PatternCompileLimits,
) -> Result<(usize, HashMap<&'a Symbol, usize>)> {
    let mut result = 1usize;
    let mut counts: HashMap<&Symbol, usize> = HashMap::new();

    for (idx, symbol) in symbols.iter().enumerate() {
        let total = idx + 1;
        let count = counts.entry(symbol).or_insert(0);
        *count = checked_add(
            *count,
            1,
            METRIC_PERMUTE_BRANCHES,
            limits.max_permute_branches,
            pattern,
        )?;

        let mut numerator = total;
        let mut denominator = *count;
        let divisor = gcd(numerator, denominator);
        numerator /= divisor;
        denominator /= divisor;

        let divisor = gcd(result, denominator);
        result /= divisor;
        denominator /= divisor;

        if denominator != 1 {
            return compile_cost_err(
                METRIC_PERMUTE_BRANCHES,
                "overflow",
                limits.max_permute_branches,
                pattern,
            );
        }

        result = checked_mul(
            result,
            numerator,
            METRIC_PERMUTE_BRANCHES,
            limits.max_permute_branches,
            pattern,
        )?;
    }

    Ok((result, counts))
}

fn max_permute_branch_count(
    pattern: &Pattern,
    pattern_display: &str,
    limits: PatternCompileLimits,
) -> Result<usize> {
    match pattern {
        Pattern::Symbol(_) | Pattern::Exclude(_) => Ok(0),
        Pattern::Permute(symbols) => {
            permutation_branch_count(symbols, pattern_display, limits)
        }
        Pattern::Concat(patterns) | Pattern::Alternation(patterns) => patterns
            .iter()
            .map(|pattern| max_permute_branch_count(pattern, pattern_display, limits))
            .try_fold(0usize, |max_seen, count| Ok(max_seen.max(count?))),
        Pattern::Group(inner) | Pattern::Repetition(inner, _) => {
            max_permute_branch_count(inner, pattern_display, limits)
        }
    }
}

fn estimate_fragment(
    pattern: &Pattern,
    pattern_display: &str,
    limits: PatternCompileLimits,
) -> Result<usize> {
    match pattern {
        Pattern::Symbol(_) | Pattern::Exclude(_) => Ok(2),
        Pattern::Permute(symbols) => estimate_permute(symbols, pattern_display, limits),
        Pattern::Concat(patterns) => estimate_concat(patterns, pattern_display, limits),
        Pattern::Alternation(patterns) => {
            estimate_alternation(patterns, pattern_display, limits)
        }
        Pattern::Group(inner) => estimate_fragment(inner, pattern_display, limits),
        Pattern::Repetition(inner, quantifier) => {
            estimate_repetition(inner, quantifier, pattern_display, limits)
        }
    }
}

fn estimate_concat(
    patterns: &[Pattern],
    pattern_display: &str,
    limits: PatternCompileLimits,
) -> Result<usize> {
    if patterns.is_empty() {
        return Ok(1);
    }

    let mut states = 0;
    for pattern in patterns {
        states = checked_add(
            states,
            estimate_fragment(pattern, pattern_display, limits)?,
            METRIC_NFA_STATES,
            limits.max_nfa_states,
            pattern_display,
        )?;
    }
    Ok(states)
}

fn estimate_alternation(
    patterns: &[Pattern],
    pattern_display: &str,
    limits: PatternCompileLimits,
) -> Result<usize> {
    let mut states = 2;
    for pattern in patterns {
        states = checked_add(
            states,
            estimate_fragment(pattern, pattern_display, limits)?,
            METRIC_NFA_STATES,
            limits.max_nfa_states,
            pattern_display,
        )?;
    }
    Ok(states)
}

fn estimate_permute(
    symbols: &[Symbol],
    pattern_display: &str,
    limits: PatternCompileLimits,
) -> Result<usize> {
    let (_, counts) = permutation_counts(symbols, pattern_display, limits)?;
    let add_states = |lhs, rhs| {
        checked_add(
            lhs,
            rhs,
            METRIC_NFA_STATES,
            limits.max_nfa_states,
            pattern_display,
        )
    };
    let multiply_states = |lhs, rhs| {
        checked_mul(
            lhs,
            rhs,
            METRIC_NFA_STATES,
            limits.max_nfa_states,
            pattern_display,
        )
    };
    if counts.len() <= 1 {
        // The lowering builds a run of one symbol kind as a flat concatenation.
        return multiply_states(symbols.len(), 2);
    }

    // Index each vector of remaining symbol counts by mixed-radix digits.
    // Distinct prefixes with the same remaining counts have equal subtree costs.
    let mut digits = Vec::with_capacity(counts.len());
    let mut configurations = 1;
    for count in counts.into_values() {
        let radix = add_states(count, 1)?;
        digits.push((configurations, radix));
        configurations = multiply_states(configurations, radix)?;
    }

    // With at least two symbol kinds, the number of configurations is at most
    // twice the ordering count. This holds for distinct symbols, and adding
    // copies of one kind grows the product no faster than the multinomial.
    // Each complete ordering has its own last symbol edge, which adds two states.
    if configurations > limits.max_nfa_states {
        return compile_cost_err(
            METRIC_NFA_STATES,
            format_args!("at least {configurations}"),
            limits.max_nfa_states,
            pattern_display,
        );
    }
    let mut subtree_states = Vec::new();
    subtree_states.try_reserve_exact(configurations).map_err(|error| {
        DataFusionError::ResourcesExhausted(format!(
            "MATCH_RECOGNIZE PERMUTE state estimate could not allocate {configurations} entries: {error}"
        ))
    })?;
    subtree_states.resize(configurations, 0);

    for index in 1..configurations {
        let mut states = 0;
        let mut active_kinds = 0;
        for &(stride, radix) in &digits {
            if !(index / stride).is_multiple_of(radix) {
                active_kinds += 1;
                // A branch consumes one symbol and then follows its suffix.
                states =
                    add_states(states, add_states(2, subtree_states[index - stride])?)?;
            }
        }
        // Only a choice creates the alternation's entry and exit states.
        subtree_states[index] = add_states(states, 2 * usize::from(active_kinds > 1))?;
    }
    Ok(subtree_states[configurations - 1])
}

fn estimate_repetition(
    inner: &Pattern,
    quantifier: &RepetitionQuantifier,
    pattern_display: &str,
    limits: PatternCompileLimits,
) -> Result<usize> {
    let bounds = quantifier.bounds();
    let min = bounds.min as usize;
    let max = bounds.max.map(|max| max as usize);

    if min == 0 && max == Some(0) {
        return Ok(1);
    }

    let inner_states = estimate_fragment(inner, pattern_display, limits)?;
    let copies = match max {
        Some(max_bound) => max_bound.max(min),
        None => min.max(1),
    };
    let extra_states =
        usize::from(min == 0) + usize::from(max.is_none_or(|max_bound| max_bound > min));
    let body_states = checked_mul(
        inner_states,
        copies,
        METRIC_NFA_STATES,
        limits.max_nfa_states,
        pattern_display,
    )?;
    checked_add(
        body_states,
        extra_states,
        METRIC_NFA_STATES,
        limits.max_nfa_states,
        pattern_display,
    )
}

fn checked_add(
    lhs: usize,
    rhs: usize,
    metric: &str,
    limit: usize,
    pattern: &str,
) -> Result<usize> {
    lhs.checked_add(rhs)
        .ok_or_else(|| compile_cost_error(metric, "overflow", limit, pattern))
}

fn checked_mul(
    lhs: usize,
    rhs: usize,
    metric: &str,
    limit: usize,
    pattern: &str,
) -> Result<usize> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| compile_cost_error(metric, "overflow", limit, pattern))
}

fn gcd(mut lhs: usize, mut rhs: usize) -> usize {
    while rhs != 0 {
        let next = lhs % rhs;
        lhs = rhs;
        rhs = next;
    }
    lhs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(name: &str) -> Symbol {
        Symbol::Named(name.to_string())
    }

    #[test]
    fn permutation_count_deduplicates_without_raw_factorial_overflow() {
        let pattern = "PERMUTE(A repeated)";
        let symbols = (0..64).map(|_| named("A")).collect::<Vec<_>>();
        assert_eq!(
            permutation_branch_count(&symbols, pattern, PatternCompileLimits::default())
                .unwrap(),
            1
        );
    }

    #[test]
    fn permutation_count_handles_non_contiguous_duplicates() {
        let symbols = vec![named("A"), named("B"), named("A")];
        assert_eq!(
            permutation_branch_count(
                &symbols,
                "PERMUTE(A,B,A)",
                PatternCompileLimits::default()
            )
            .unwrap(),
            3
        );
    }
}
