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

use crate::core::{NormalizedPattern, Pattern, RepetitionQuantifier, Symbol};
use crate::nfa::pattern_optimizer::optimizer::PatternFacts;
use crate::nfa::pattern_optimizer::{PatternOptimizer, SymbolStatus};
use std::collections::HashMap;

fn status_map(true_syms: &[&str], false_syms: &[&str]) -> HashMap<String, SymbolStatus> {
    let mut map = HashMap::new();
    for s in true_syms {
        map.insert(s.to_string(), SymbolStatus::True);
    }
    for s in false_syms {
        map.insert(s.to_string(), SymbolStatus::False);
    }
    map
}

fn sym(name: &str) -> Pattern {
    Pattern::Symbol(Symbol::Named(name.to_string()))
}

fn rep(pattern: Pattern, quantifier: RepetitionQuantifier) -> Pattern {
    Pattern::Repetition(Box::new(pattern), quantifier)
}

fn rep_sym(name: &str, quantifier: RepetitionQuantifier) -> Pattern {
    rep(sym(name), quantifier)
}

fn concat(parts: Vec<Pattern>) -> Pattern {
    Pattern::Concat(parts)
}

fn alt(parts: Vec<Pattern>) -> Pattern {
    Pattern::Alternation(parts)
}

fn disjoint_pairs(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(left, right)| ((*left).to_string(), (*right).to_string()))
        .collect()
}

fn optimize_with_disjoint(
    pattern: &Pattern,
    pairs: &[(&str, &str)],
) -> NormalizedPattern {
    let map = HashMap::new();
    let disjoint = disjoint_pairs(pairs);
    PatternOptimizer::new(&map)
        .with_disjoint_symbols(&disjoint)
        .optimize(pattern)
}

enum Outcome {
    Failure,
    Empty,
    Preserved,
    Pattern(Pattern),
}

impl Outcome {
    fn into_expected(self, pattern: &Pattern) -> NormalizedPattern {
        match self {
            Outcome::Failure => NormalizedPattern::Never,
            Outcome::Empty => NormalizedPattern::Epsilon,
            Outcome::Preserved => NormalizedPattern::Ast(pattern.clone()),
            Outcome::Pattern(pattern) => NormalizedPattern::Ast(pattern),
        }
    }
}

#[test]
fn primitive_optimizer_outcome_matrix() {
    type Case = (
        &'static str,
        Pattern,
        &'static [&'static str],
        &'static [&'static str],
        bool,
        Outcome,
    );
    let cases: Vec<Case> = vec![
        (
            "false symbol",
            sym("A"),
            &[],
            &["A"],
            true,
            Outcome::Failure,
        ),
        (
            "false symbol retained",
            sym("A"),
            &[],
            &["A"],
            false,
            Outcome::Preserved,
        ),
        (
            "true symbol",
            sym("B"),
            &["B"],
            &[],
            false,
            Outcome::Preserved,
        ),
        (
            "unknown symbol",
            sym("C"),
            &[],
            &[],
            false,
            Outcome::Preserved,
        ),
        (
            "false concat",
            concat(vec![sym("A"), sym("B")]),
            &[],
            &["A"],
            true,
            Outcome::Failure,
        ),
        (
            "true concat",
            concat(vec![sym("B"), sym("C")]),
            &["B", "C"],
            &[],
            false,
            Outcome::Preserved,
        ),
        (
            "pruned alternation",
            alt(vec![sym("A"), sym("C")]),
            &[],
            &["A"],
            true,
            Outcome::Pattern(sym("C")),
        ),
        (
            "true alternation",
            alt(vec![sym("A"), sym("B")]),
            &["B"],
            &[],
            false,
            Outcome::Preserved,
        ),
        (
            "failed alternation",
            alt(vec![sym("A"), sym("B")]),
            &[],
            &["A", "B"],
            true,
            Outcome::Failure,
        ),
        (
            "failed zero or more",
            rep_sym("A", RepetitionQuantifier::ZeroOrMore),
            &[],
            &["A"],
            true,
            Outcome::Empty,
        ),
        (
            "failed one or more",
            rep_sym("A", RepetitionQuantifier::OneOrMore),
            &[],
            &["A"],
            true,
            Outcome::Failure,
        ),
        (
            "true repetition",
            rep_sym("B", RepetitionQuantifier::OneOrMore),
            &["B"],
            &[],
            false,
            Outcome::Preserved,
        ),
        (
            "failed group",
            Pattern::Group(Box::new(sym("A"))),
            &[],
            &["A"],
            true,
            Outcome::Failure,
        ),
        (
            "true group",
            Pattern::Group(Box::new(sym("B"))),
            &["B"],
            &[],
            false,
            Outcome::Pattern(sym("B")),
        ),
        (
            "failed exclude",
            Pattern::Exclude(Symbol::Named("A".into())),
            &[],
            &["A"],
            true,
            Outcome::Failure,
        ),
        (
            "true exclude",
            Pattern::Exclude(Symbol::Named("B".into())),
            &["B"],
            &[],
            false,
            Outcome::Preserved,
        ),
        (
            "failed permute",
            Pattern::Permute(vec![Symbol::Named("A".into()), Symbol::Named("B".into())]),
            &[],
            &["A"],
            true,
            Outcome::Failure,
        ),
        (
            "case-insensitive false permute",
            Pattern::Permute(vec![
                Symbol::Named("Alpha".into()),
                Symbol::Named("beta".into()),
            ]),
            &[],
            &["ALPHA"],
            true,
            Outcome::Failure,
        ),
        (
            "case-insensitive false permute retained",
            Pattern::Permute(vec![
                Symbol::Named("Alpha".into()),
                Symbol::Named("beta".into()),
            ]),
            &[],
            &["ALPHA"],
            false,
            Outcome::Preserved,
        ),
        (
            "case-insensitive true permute",
            Pattern::Permute(vec![
                Symbol::Named("Alpha".into()),
                Symbol::Named("beta".into()),
            ]),
            &["ALPHA", "BETA"],
            &[],
            false,
            Outcome::Preserved,
        ),
        (
            "empty permute without pruning",
            Pattern::Permute(vec![]),
            &[],
            &[],
            false,
            Outcome::Preserved,
        ),
        (
            "empty permute with pruning",
            Pattern::Permute(vec![]),
            &[],
            &[],
            true,
            Outcome::Preserved,
        ),
    ];

    for (label, pattern, true_syms, false_syms, pruning, outcome) in cases {
        let expected = outcome.into_expected(&pattern);
        let map = status_map(true_syms, false_syms);
        assert_eq!(
            PatternOptimizer::new(&map)
                .with_allow_pruning(pruning)
                .optimize(&pattern),
            expected,
            "{label}"
        );
    }
}

#[test]
fn empty_alternation_pruning_matrix() {
    type Case = (
        &'static str,
        Pattern,
        &'static [&'static str],
        &'static [&'static str],
        bool,
        Outcome,
    );
    let cases: Vec<Case> = vec![
        (
            "empty alternation without pruning",
            Pattern::Alternation(vec![]),
            &[],
            &[],
            false,
            Outcome::Preserved,
        ),
        (
            "empty alternation with pruning",
            Pattern::Alternation(vec![]),
            &[],
            &[],
            true,
            Outcome::Preserved,
        ),
        (
            "optional empty alternation without pruning",
            rep(
                Pattern::Alternation(vec![]),
                RepetitionQuantifier::AtMostOne,
            ),
            &[],
            &[],
            false,
            Outcome::Preserved,
        ),
        (
            "optional empty alternation with pruning",
            rep(
                Pattern::Alternation(vec![]),
                RepetitionQuantifier::AtMostOne,
            ),
            &[],
            &[],
            true,
            Outcome::Preserved,
        ),
        (
            "nested empty alternation with pruning",
            alt(vec![Pattern::Alternation(vec![])]),
            &[],
            &[],
            true,
            Outcome::Pattern(Pattern::Alternation(vec![])),
        ),
        (
            "pruned sibling preserves nested empty alternation",
            alt(vec![sym("A"), Pattern::Alternation(vec![])]),
            &[],
            &["A"],
            true,
            Outcome::Pattern(Pattern::Alternation(vec![])),
        ),
    ];

    for (label, pattern, true_syms, false_syms, pruning, outcome) in cases {
        let expected = outcome.into_expected(&pattern);
        let map = status_map(true_syms, false_syms);
        assert_eq!(
            PatternOptimizer::new(&map)
                .with_allow_pruning(pruning)
                .optimize(&pattern),
            expected,
            "{label}"
        );
    }
}

#[test]
fn public_normalization_has_literal_outcome_contracts() {
    let map = status_map(&["B"], &["A", "C"]);
    let opt = PatternOptimizer::new(&map).with_allow_pruning(true);
    for (pattern, expected) in [
        (sym("A"), NormalizedPattern::Never),
        (sym("B"), NormalizedPattern::Ast(sym("B"))),
        (
            rep_sym("C", RepetitionQuantifier::ZeroOrMore),
            NormalizedPattern::Epsilon,
        ),
    ] {
        assert_eq!(opt.optimize(&pattern), expected);
    }
}

#[test]
fn leaf_facts_have_literal_leading_and_empty_contracts() {
    let facts = PatternFacts::default();
    for (pattern, leading, empty, excluded) in [
        (sym("A"), vec!["A"], false, false),
        (
            Pattern::Exclude(Symbol::Named("B".into())),
            vec!["B"],
            false,
            true,
        ),
        (start(), vec![], true, false),
        (end(), vec![], true, false),
        (Pattern::Exclude(Symbol::Start), vec![], true, true),
        (Pattern::Exclude(Symbol::End), vec![], true, true),
        (
            Pattern::Permute(vec![
                Symbol::Named("C".into()),
                Symbol::Start,
                Symbol::Named("D".into()),
            ]),
            vec!["C", "D"],
            false,
            false,
        ),
    ] {
        let fact = facts.fact(&pattern);
        assert_eq!(fact.leading_symbols, leading, "{pattern}");
        assert_eq!(fact.structural_info.can_match_empty(), empty, "{pattern}");
        assert_eq!(fact.structural_info.has_exclusions(), excluded, "{pattern}");
    }
}

#[test]
fn test_always_true_alternation_keeps_later_length_fallbacks() {
    // The one-row C branch matches every row, but the longer C B branch can be
    // required when a trailing end anchor forces the repeated alternation to
    // consume more rows.
    let pattern = Pattern::Concat(vec![
        sym("E"),
        Pattern::Repetition(
            Box::new(Pattern::Alternation(vec![
                sym("C"),
                Pattern::Concat(vec![sym("C"), sym("B")]),
            ])),
            RepetitionQuantifier::Range(1, 2),
        ),
        Pattern::Symbol(Symbol::End),
    ]);
    let map = status_map(&["B", "C"], &[]);
    let opt = PatternOptimizer::new(&map);

    let result = opt.optimize(&pattern);

    assert_eq!(result, NormalizedPattern::Ast(pattern));
}

#[test]
fn nested_group_pruning_checks_the_complete_result() {
    use RepetitionQuantifier::OneOrMore;
    let pattern = rep(
        concat(vec![
            Pattern::Group(Box::new(alt(vec![sym("A"), sym("B")]))),
            sym("C"),
        ]),
        OneOrMore,
    );
    let map = status_map(&["B"], &["A"]);
    assert_eq!(
        PatternOptimizer::new(&map)
            .with_allow_pruning(true)
            .optimize(&pattern),
        NormalizedPattern::Ast(rep(concat(vec![sym("B"), sym("C")]), OneOrMore))
    );
}

// -------------------------------------------------------------------------
// Possessive Promotion Tests
// -------------------------------------------------------------------------

#[test]
fn q13_promotion_survives_temporary_batch_failure() {
    use RepetitionQuantifier::{OneOrMore, OneOrMorePossessive};
    let ambiguous = rep(alt(vec![sym("AMBIG_A"), sym("AMBIG_B")]), OneOrMore);
    let pattern = concat(vec![rep_sym("START", OneOrMore), ambiguous.clone()]);
    let expected = NormalizedPattern::Ast(concat(vec![
        rep_sym("START", OneOrMorePossessive),
        ambiguous,
    ]));
    let disjoint = disjoint_pairs(&[("START", "AMBIG_A"), ("START", "AMBIG_B")]);
    for map in [
        HashMap::new(),
        status_map(&["START"], &["AMBIG_A", "AMBIG_B"]),
    ] {
        // Batch-local false statistics cannot remove the ambiguous continuation.
        assert_eq!(
            PatternOptimizer::new(&map)
                .with_disjoint_symbols(&disjoint)
                .with_allow_pruning(false)
                .optimize(&pattern),
            expected
        );
    }
}

#[test]
fn mandatory_anchor_constraints_cross_pattern_wrappers() {
    use RepetitionQuantifier::{AtLeast, AtMostOne, Exactly, OneOrMore, ZeroOrMore};

    let group = |pattern| Pattern::Group(Box::new(pattern));
    let cases = [
        (
            "grouped start",
            concat(vec![sym("A"), group(start())]),
            true,
        ),
        ("grouped end", concat(vec![group(end()), sym("A")]), true),
        (
            "mandatory alternative starts",
            concat(vec![sym("A"), alt(vec![start(), group(start())])]),
            true,
        ),
        (
            "nullable group prefix before mandatory start",
            concat(vec![
                sym("A"),
                group(concat(vec![rep_sym("B", AtMostOne), start()])),
            ]),
            true,
        ),
        (
            "impossible arm cannot bypass mandatory start",
            concat(vec![
                sym("A"),
                alt(vec![start(), concat(vec![sym("B"), start()])]),
            ]),
            true,
        ),
        (
            "excluded start",
            concat(vec![sym("A"), Pattern::Exclude(Symbol::Start)]),
            true,
        ),
        (
            "excluded end",
            concat(vec![Pattern::Exclude(Symbol::End), sym("A")]),
            true,
        ),
        (
            "grouped excluded start",
            concat(vec![sym("A"), group(Pattern::Exclude(Symbol::Start))]),
            true,
        ),
        (
            "required repeated anchor after input",
            concat(vec![sym("A"), rep(start(), AtLeast(1))]),
            true,
        ),
        (
            "two required nonempty start-anchored bodies",
            rep(concat(vec![start(), sym("A")]), Exactly(2)),
            true,
        ),
        (
            "two required nonempty end-anchored bodies",
            rep(concat(vec![sym("A"), end()]), AtLeast(2)),
            true,
        ),
        (
            "required permuted start after input",
            concat(vec![
                sym("A"),
                Pattern::Permute(vec![Symbol::Start, Symbol::Named("B".into())]),
            ]),
            true,
        ),
        (
            "required permuted end before input",
            concat(vec![
                Pattern::Permute(vec![Symbol::Named("B".into()), Symbol::End]),
                sym("A"),
            ]),
            true,
        ),
        (
            "optional start bypass",
            concat(vec![sym("A"), rep(start(), AtMostOne)]),
            false,
        ),
        (
            "optional end bypass",
            concat(vec![rep(end(), AtMostOne), sym("A")]),
            false,
        ),
        (
            "unanchored alternative bypass",
            concat(vec![sym("A"), alt(vec![start(), sym("B")])]),
            false,
        ),
        (
            "empty alternative bypass",
            concat(vec![sym("A"), group(alt(vec![start(), concat(vec![])]))]),
            false,
        ),
        (
            "optional nonempty anchored body bypass",
            concat(vec![
                sym("A"),
                rep(concat(vec![start(), sym("B")]), ZeroOrMore),
            ]),
            false,
        ),
        (
            "repeated empty start anchors",
            rep(start(), Exactly(3)),
            false,
        ),
        ("repeated empty end anchors", rep(end(), AtLeast(2)), false),
        (
            "nullable anchored repetitions can share their start",
            rep(concat(vec![start(), rep_sym("A", AtMostOne)]), Exactly(2)),
            false,
        ),
        (
            "nullable anchored repetitions can share their end",
            rep(concat(vec![rep_sym("A", AtMostOne), end()]), Exactly(2)),
            false,
        ),
        (
            "one required nonempty anchored copy",
            rep(concat(vec![start(), sym("A")]), OneOrMore),
            false,
        ),
        (
            "anchors may be permuted to valid boundaries",
            Pattern::Permute(vec![Symbol::Start, Symbol::Named("A".into()), Symbol::End]),
            false,
        ),
    ];
    for pruning in [false, true] {
        for (label, pattern, impossible) in &cases {
            let map = HashMap::new();
            let normalized = PatternOptimizer::new(&map)
                .with_allow_pruning(pruning)
                .optimize(pattern);
            assert_eq!(
                normalized == NormalizedPattern::Never,
                *impossible,
                "{label}, pruning={pruning}: {normalized:?}"
            );
        }
    }
}

#[test]
fn child_pruning_rechecks_newly_mandatory_anchor_constraints() {
    let map = status_map(&[], &["B"]);
    for pattern in [
        concat(vec![sym("A"), alt(vec![start(), sym("B")])]),
        rep(
            alt(vec![concat(vec![start(), sym("A")]), sym("B")]),
            RepetitionQuantifier::Exactly(2),
        ),
    ] {
        for pruning in [false, true] {
            assert_eq!(
                PatternOptimizer::new(&map)
                    .with_allow_pruning(pruning)
                    .optimize(&pattern)
                    == NormalizedPattern::Never,
                pruning,
                "only complete-scope status pruning removes the unanchored bypass: {pattern}"
            );
        }
    }
}

#[test]
fn impossible_grouped_anchor_normalizes_before_nfa_compile_limits()
-> datafusion::common::Result<()> {
    use crate::nfa::{CompiledAutomaton, PatternCompileLimits};

    let pattern = concat(vec![
        rep_sym("A", RepetitionQuantifier::Exactly(200_000)),
        Pattern::Group(Box::new(start())),
    ]);
    for pruning in [false, true] {
        let map = HashMap::new();
        let normalized = PatternOptimizer::new(&map)
            .with_allow_pruning(pruning)
            .optimize(&pattern);
        assert_eq!(normalized, NormalizedPattern::Never);
        let compiled = CompiledAutomaton::compile_with_limits(
            &normalized,
            &["A".into()],
            PatternCompileLimits {
                max_nfa_states: 1,
                ..Default::default()
            },
        )?;
        assert_eq!(compiled.nfa().state_count(), 1);
        assert!(
            !compiled
                .nfa()
                .state(compiled.nfa().start_state())
                .is_accepting()
        );
    }
    Ok(())
}

#[test]
fn required_prefix_prunes_start_anchored_arms_before_compile_limits()
-> datafusion::common::Result<()> {
    use crate::nfa::{CompiledAutomaton, PatternCompileLimits};
    use RepetitionQuantifier::{AtMostOne, Exactly};

    let wide_arm = concat(vec![start(), rep_sym("B", Exactly(200_000))]);
    let symbols = ["A".into(), "B".into(), "C".into(), "D".into()];
    let cases = [
        (
            concat(vec![sym("A"), rep(wide_arm.clone(), AtMostOne)]),
            NormalizedPattern::Ast(sym("A")),
        ),
        (
            concat(vec![
                sym("A"),
                alt(vec![sym("D"), wide_arm.clone(), sym("C")]),
            ]),
            NormalizedPattern::Ast(concat(vec![sym("A"), alt(vec![sym("D"), sym("C")])])),
        ),
        (
            concat(vec![sym("A"), rep(alt(vec![wide_arm, start()]), AtMostOne)]),
            NormalizedPattern::Ast(sym("A")),
        ),
    ];
    let status = HashMap::new();
    for pruning in [false, true] {
        let optimizer = PatternOptimizer::new(&status).with_allow_pruning(pruning);
        for (pattern, expected) in &cases {
            let normalized = optimizer.optimize(pattern);
            assert_eq!(&normalized, expected);
            CompiledAutomaton::compile_with_limits(
                &normalized,
                &symbols,
                PatternCompileLimits {
                    max_nfa_states: 32,
                    ..Default::default()
                },
            )?;
        }
    }
    Ok(())
}

#[test]
fn retain_start_anchor_when_an_optional_prefix_can_affect_evaluation() {
    use RepetitionQuantifier::AtMostOne;

    let cases = [
        // The prefix can be empty, so the anchored arm can match.
        concat(vec![
            rep_sym("A", AtMostOne),
            alt(vec![concat(vec![start(), sym("B")]), sym("C")]),
        ]),
        // D can evaluate its DEFINE before reaching the impossible anchor.
        concat(vec![
            sym("A"),
            alt(vec![
                concat(vec![rep_sym("D", AtMostOne), start(), sym("B")]),
                sym("C"),
            ]),
        ]),
    ];
    let status = HashMap::new();
    for pruning in [false, true] {
        let optimizer = PatternOptimizer::new(&status).with_allow_pruning(pruning);
        for pattern in &cases {
            assert_eq!(
                optimizer.optimize(pattern),
                NormalizedPattern::Ast(pattern.clone())
            );
        }
    }
}

#[test]
fn disjoint_grouped_alternatives_allow_possessive_promotion() {
    let alternatives = alt(vec![
        concat(vec![sym("B"), sym("C")]),
        concat(vec![sym("D"), sym("E")]),
    ]);
    let pattern = concat(vec![
        rep_sym("A", RepetitionQuantifier::OneOrMore),
        Pattern::Group(Box::new(alternatives.clone())),
    ]);
    assert_eq!(
        optimize_with_disjoint(&pattern, &[("A", "B"), ("A", "D")]),
        NormalizedPattern::Ast(concat(vec![
            rep_sym("A", RepetitionQuantifier::OneOrMorePossessive),
            alternatives,
        ])),
    );
}

#[test]
fn possessive_promotion_respects_outer_followers() {
    use RepetitionQuantifier::{OneOrMore, OneOrMorePossessive};
    let choice = alt(vec![sym("A"), sym("B")]);
    let grouped = |body| Pattern::Group(Box::new(body));
    for (label, pattern, expected) in [
        (
            "terminal disjoint alternatives",
            rep(choice.clone(), OneOrMore),
            rep(choice.clone(), OneOrMorePossessive),
        ),
        (
            "overlapping outer follower",
            concat(vec![rep(choice.clone(), OneOrMore), sym("B")]),
            concat(vec![rep(choice.clone(), OneOrMore), sym("B")]),
        ),
        (
            "group retains the overlapping follower",
            concat(vec![grouped(rep(choice.clone(), OneOrMore)), sym("B")]),
            concat(vec![rep(choice, OneOrMore), sym("B")]),
        ),
        (
            "group propagates a disjoint follower",
            concat(vec![grouped(rep_sym("A", OneOrMore)), sym("B")]),
            concat(vec![rep_sym("A", OneOrMorePossessive), sym("B")]),
        ),
    ] {
        assert_eq!(
            optimize_with_disjoint(&pattern, &[("A", "B")]),
            NormalizedPattern::Ast(expected),
            "{label}"
        );
    }
}

#[test]
fn nullable_suffix_preserves_exits_from_partial_iterations() {
    use RepetitionQuantifier::{AtMostOne, OneOrMore};
    let ab = concat(vec![sym("A"), sym("B")]);
    let a_end = concat(vec![sym("A"), end()]);
    for pattern in [
        rep(alt(vec![ab.clone(), sym("C")]), OneOrMore),
        concat(vec![rep(ab, OneOrMore), rep_sym("C", AtMostOne)]),
        rep(a_end.clone(), OneOrMore),
        concat(vec![rep(a_end, OneOrMore), rep_sym("C", AtMostOne)]),
        rep(
            alt(vec![sym("A"), concat(vec![sym("B"), end()])]),
            OneOrMore,
        ),
    ] {
        assert_eq!(
            optimize_with_disjoint(&pattern, &[("A", "C"), ("A", "B")]),
            NormalizedPattern::Ast(pattern.clone()),
            "{pattern}"
        );
    }
}

#[test]
fn nullable_inner_repetitions_never_promote_to_possessive() {
    use RepetitionQuantifier::{
        AtLeast, AtMostOne, OneOrMore, OneOrMorePossessive, ZeroOrMore,
    };

    let nullable_concat = concat(vec![rep_sym("A", AtMostOne), rep_sym("B", AtMostOne)]);
    let nullable_alt = alt(vec![rep_sym("A", AtMostOne), sym("B")]);
    let disjoint = [("A", "B"), ("A", "C"), ("B", "C")];

    for pattern in [
        concat(vec![rep(nullable_concat.clone(), OneOrMore), sym("C")]),
        concat(vec![rep(nullable_concat.clone(), ZeroOrMore), sym("C")]),
        concat(vec![rep(nullable_concat.clone(), AtLeast(2)), sym("C")]),
        concat(vec![rep(nullable_alt, OneOrMore), sym("C")]),
    ] {
        assert_eq!(
            optimize_with_disjoint(&pattern, &disjoint),
            NormalizedPattern::Ast(pattern.clone()),
            "{pattern}"
        );
    }

    // Nested optional around a nullable body simplifies to `*`, never `*+`.
    let nested_nullable = concat(vec![
        rep(rep(nullable_concat.clone(), AtMostOne), OneOrMore),
        sym("C"),
    ]);
    assert_eq!(
        optimize_with_disjoint(&nested_nullable, &disjoint),
        NormalizedPattern::Ast(concat(vec![rep(nullable_concat, ZeroOrMore), sym("C")]))
    );

    // Non-nullable bodies with optional tails still promote before a disjoint suffix.
    let non_nullable = concat(vec![sym("A"), rep_sym("B", AtMostOne)]);
    assert_eq!(
        optimize_with_disjoint(
            &concat(vec![rep(non_nullable.clone(), OneOrMore), sym("C")]),
            &disjoint,
        ),
        NormalizedPattern::Ast(concat(vec![
            rep(non_nullable, OneOrMorePossessive),
            sym("C"),
        ]))
    );
}

#[test]
fn test_repetition_inner_tail_uses_outer_following_symbols() {
    // (A (B | C)+)+ B: the inner (B | C)+ can be followed by either another
    // iteration's A or by the outer trailing B. The trailing B overlaps the
    // inner alternation, so the inner repetition must remain greedy.
    let repeated = concat(vec![
        sym("A"),
        rep(
            alt(vec![sym("B"), sym("C")]),
            RepetitionQuantifier::OneOrMore,
        ),
    ]);
    let pattern = concat(vec![
        rep(repeated.clone(), RepetitionQuantifier::OneOrMore),
        sym("B"),
    ]);
    assert_eq!(
        optimize_with_disjoint(&pattern, &[("A", "B"), ("A", "C"), ("B", "C")]),
        NormalizedPattern::Ast(concat(vec![
            rep(repeated, RepetitionQuantifier::OneOrMorePossessive),
            sym("B"),
        ])),
    );
}

// -------------------------------------------------------------------------
// Repetition Possessive Promotion Boundaries
// -------------------------------------------------------------------------

#[test]
fn finite_repetitions_keep_their_preference() {
    use RepetitionQuantifier::*;

    for quantifier in [AtMostOne, Exactly(2), AtMost(5), Range(0, 5), Range(2, 5)] {
        for quantifier in [quantifier.clone(), quantifier.reluctant_variant().unwrap()] {
            for inner in [sym("A"), alt(vec![sym("A"), sym("B")])] {
                let pattern = concat(vec![rep(inner, quantifier.clone()), sym("C")]);
                assert_eq!(
                    optimize_with_disjoint(
                        &pattern,
                        &[("A", "B"), ("A", "C"), ("B", "C")]
                    ),
                    NormalizedPattern::Ast(pattern.clone()),
                    "{pattern}"
                );
            }
        }
    }

    let pattern = concat(vec![
        rep_sym("A", Range(2, 3)),
        rep_sym("B", Range(1, 4)),
        sym("C"),
    ]);
    assert_eq!(
        optimize_with_disjoint(&pattern, &[("A", "B"), ("B", "C")]),
        NormalizedPattern::Ast(pattern)
    );
}

#[test]
fn disjoint_unbounded_repetitions_still_promote() {
    use RepetitionQuantifier::*;

    for (quantifier, expected) in [
        (ZeroOrMore, ZeroOrMorePossessive),
        (OneOrMore, OneOrMorePossessive),
        (AtLeast(2), AtLeastPossessive(2)),
    ] {
        let pattern = concat(vec![rep_sym("A", quantifier), sym("B")]);
        assert_eq!(
            optimize_with_disjoint(&pattern, &[("A", "B")]),
            NormalizedPattern::Ast(concat(vec![rep_sym("A", expected), sym("B")]))
        );
    }
}

// -------------------------------------------------------------------------
// Anchor Optimization Tests
// -------------------------------------------------------------------------

fn start() -> Pattern {
    Pattern::Symbol(Symbol::Start)
}

fn end() -> Pattern {
    Pattern::Symbol(Symbol::End)
}

#[test]
fn anchor_simplification_matrix() {
    type Case = (&'static str, Pattern, bool, Outcome);

    // This prefix saturates structural row-count analysis. Its positive extent
    // must not wrap to zero before the trailing start anchor is checked.
    let huge_prefix = rep(
        rep(
            rep_sym("A", RepetitionQuantifier::Exactly(u32::MAX)),
            RepetitionQuantifier::Exactly(u32::MAX),
        ),
        RepetitionQuantifier::Exactly(u32::MAX),
    );
    let cases: Vec<Case> = vec![
        (
            "start after symbol",
            concat(vec![sym("A"), start(), sym("B")]),
            true,
            Outcome::Failure,
        ),
        (
            "start after saturated prefix",
            concat(vec![huge_prefix, sym("B"), start()]),
            false,
            Outcome::Failure,
        ),
        (
            "start after optional",
            concat(vec![
                rep_sym("A", RepetitionQuantifier::AtMostOne),
                start(),
                sym("B"),
            ]),
            true,
            Outcome::Preserved,
        ),
        (
            "end before required",
            concat(vec![sym("A"), end(), sym("B")]),
            true,
            Outcome::Failure,
        ),
        (
            "end before optional",
            concat(vec![
                sym("A"),
                end(),
                rep_sym("B", RepetitionQuantifier::AtMostOne),
            ]),
            true,
            Outcome::Preserved,
        ),
        (
            "structural failure without pruning",
            concat(vec![sym("A"), start(), sym("B")]),
            false,
            Outcome::Failure,
        ),
        (
            "one impossible alternative",
            alt(vec![concat(vec![sym("A"), start(), sym("B")]), sym("C")]),
            true,
            Outcome::Pattern(sym("C")),
        ),
        (
            "multiple redundant anchors",
            concat(vec![
                start(),
                start(),
                start(),
                sym("A"),
                end(),
                end(),
                end(),
            ]),
            false,
            Outcome::Pattern(concat(vec![start(), sym("A"), end()])),
        ),
    ];
    for (label, pattern, pruning, outcome) in cases {
        let expected = outcome.into_expected(&pattern);
        let map = HashMap::new();
        assert_eq!(
            PatternOptimizer::new(&map)
                .with_allow_pruning(pruning)
                .optimize(&pattern),
            expected,
            "{label}"
        );
    }

    let impossible = concat(vec![sym("A"), end(), sym("B")]);
    for (quantifier, expected) in [
        (RepetitionQuantifier::ZeroOrMore, NormalizedPattern::Epsilon),
        (RepetitionQuantifier::OneOrMore, NormalizedPattern::Never),
    ] {
        let map = HashMap::new();
        assert_eq!(
            PatternOptimizer::new(&map)
                .with_allow_pruning(true)
                .optimize(&rep(impossible.clone(), quantifier)),
            expected
        );
    }
}

#[test]
fn anchor_normalization_preserves_alternative_order() {
    let pattern = alt(vec![
        concat(vec![start(), start(), sym("A")]),
        concat(vec![sym("B"), end(), end()]),
    ]);
    let map = HashMap::new();
    assert_eq!(
        PatternOptimizer::new(&map).optimize(&pattern),
        NormalizedPattern::Ast(alt(vec![
            concat(vec![start(), sym("A")]),
            concat(vec![sym("B"), end()]),
        ]))
    );
}

#[test]
fn ordered_implication_pruning_preserves_complete_patterns() {
    use RepetitionQuantifier::OneOrMore;
    let map = HashMap::new();
    let cases = [
        (
            "retain independent branch",
            rep(alt(vec![sym("B"), sym("A"), sym("C")]), OneOrMore),
            vec![("A", "B")],
            rep(alt(vec![sym("B"), sym("C")]), OneOrMore),
        ),
        (
            "earlier subset keeps preference",
            rep(alt(vec![sym("SMALL"), sym("MEDIUM")]), OneOrMore),
            vec![("SMALL", "MEDIUM")],
            rep(alt(vec![sym("SMALL"), sym("MEDIUM")]), OneOrMore),
        ),
        (
            "later subset is redundant",
            rep(alt(vec![sym("MEDIUM"), sym("SMALL")]), OneOrMore),
            vec![("SMALL", "MEDIUM")],
            rep_sym("MEDIUM", OneOrMore),
        ),
        (
            "case-insensitive implication",
            alt(vec![sym("MEDIUM"), sym("small")]),
            vec![("SMALL", "MEDIUM")],
            sym("MEDIUM"),
        ),
        (
            "equivalent symbols retain the first",
            rep(alt(vec![sym("A"), sym("B")]), OneOrMore),
            vec![("A", "B"), ("B", "A")],
            rep_sym("A", OneOrMore),
        ),
    ];
    for (label, pattern, implies, expected) in cases {
        let implies = implies
            .into_iter()
            .map(|(subset, superset)| (subset.to_string(), superset.to_string()))
            .collect::<Vec<_>>();
        assert_eq!(
            PatternOptimizer::new(&map)
                .with_implies_symbols(&implies)
                .optimize(&pattern),
            NormalizedPattern::Ast(expected),
            "{label}"
        );
    }
}

// -------------------------------------------------------------------------
// Leading Symbol Caching Tests
// -------------------------------------------------------------------------

#[test]
fn chained_promotion_preserves_the_terminal_repetition() {
    use RepetitionQuantifier::{OneOrMore, OneOrMorePossessive};
    let pattern = concat(vec![
        rep_sym("A", OneOrMore),
        rep_sym("B", OneOrMore),
        rep_sym("C", OneOrMore),
    ]);
    assert_eq!(
        optimize_with_disjoint(&pattern, &[("A", "B"), ("B", "C")]),
        NormalizedPattern::Ast(concat(vec![
            rep_sym("A", OneOrMorePossessive),
            rep_sym("B", OneOrMorePossessive),
            rep_sym("C", OneOrMore),
        ]))
    );
}

// -------------------------------------------------------------------------
// Optional Prefix Lookahead Tests (Multi-Step Possessive Promotion)
// -------------------------------------------------------------------------

#[test]
fn test_possessive_promotion_through_optional_prefix_cases() {
    struct Case {
        label: &'static str,
        pattern: Pattern,
        disjoint: Vec<(String, String)>,
        expected: Vec<(usize, RepetitionQuantifier)>,
    }

    let cases = vec![
        Case {
            label: "A+ B? C promotes when A is disjoint from B and C",
            pattern: concat(vec![
                rep_sym("A", RepetitionQuantifier::OneOrMore),
                rep_sym("B", RepetitionQuantifier::AtMostOne),
                sym("C"),
            ]),
            disjoint: disjoint_pairs(&[("A", "B"), ("A", "C")]),
            expected: vec![(0, RepetitionQuantifier::OneOrMorePossessive)],
        },
        Case {
            label: "A+ B* C promotes through zero-or-more",
            pattern: concat(vec![
                rep_sym("A", RepetitionQuantifier::OneOrMore),
                rep_sym("B", RepetitionQuantifier::ZeroOrMore),
                sym("C"),
            ]),
            disjoint: disjoint_pairs(&[("A", "B"), ("A", "C")]),
            expected: vec![(0, RepetitionQuantifier::OneOrMorePossessive)],
        },
        Case {
            label: "A+ B? C? D promotes through multiple optionals",
            pattern: concat(vec![
                rep_sym("A", RepetitionQuantifier::OneOrMore),
                rep_sym("B", RepetitionQuantifier::AtMostOne),
                rep_sym("C", RepetitionQuantifier::AtMostOne),
                sym("D"),
            ]),
            disjoint: disjoint_pairs(&[("A", "B"), ("A", "C"), ("A", "D")]),
            expected: vec![(0, RepetitionQuantifier::OneOrMorePossessive)],
        },
        Case {
            label: "missing required-element disjointness keeps A+ greedy",
            pattern: concat(vec![
                rep_sym("A", RepetitionQuantifier::OneOrMore),
                rep_sym("B", RepetitionQuantifier::AtMostOne),
                sym("C"),
            ]),
            disjoint: disjoint_pairs(&[("A", "B")]),
            expected: vec![(0, RepetitionQuantifier::OneOrMore)],
        },
        Case {
            label: "missing optional-element disjointness keeps A+ greedy",
            pattern: concat(vec![
                rep_sym("A", RepetitionQuantifier::OneOrMore),
                rep_sym("B", RepetitionQuantifier::AtMostOne),
                sym("C"),
            ]),
            disjoint: disjoint_pairs(&[("A", "C")]),
            expected: vec![(0, RepetitionQuantifier::OneOrMore)],
        },
        Case {
            label: "required C stops lookahead before non-disjoint D",
            pattern: concat(vec![
                rep_sym("A", RepetitionQuantifier::OneOrMore),
                rep_sym("B", RepetitionQuantifier::AtMostOne),
                sym("C"),
                sym("D"),
            ]),
            disjoint: disjoint_pairs(&[("A", "B"), ("A", "C")]),
            expected: vec![(0, RepetitionQuantifier::OneOrMorePossessive)],
        },
        Case {
            label: "bounded repetition stays greedy through optional prefix",
            pattern: concat(vec![
                rep_sym("A", RepetitionQuantifier::Range(2, 5)),
                rep_sym("B", RepetitionQuantifier::AtMostOne),
                sym("C"),
            ]),
            disjoint: disjoint_pairs(&[("A", "B"), ("A", "C")]),
            expected: vec![],
        },
        Case {
            label: "chained A+ and C+ both promote through optionals",
            pattern: concat(vec![
                rep_sym("A", RepetitionQuantifier::OneOrMore),
                rep_sym("B", RepetitionQuantifier::AtMostOne),
                rep_sym("C", RepetitionQuantifier::OneOrMore),
                sym("D"),
            ]),
            disjoint: disjoint_pairs(&[("A", "B"), ("A", "C"), ("C", "D")]),
            expected: vec![
                (0, RepetitionQuantifier::OneOrMorePossessive),
                (2, RepetitionQuantifier::OneOrMorePossessive),
            ],
        },
    ];

    for case in cases {
        let map = HashMap::new();
        let result = PatternOptimizer::new(&map)
            .with_disjoint_symbols(&case.disjoint)
            .optimize(&case.pattern);

        let Pattern::Concat(mut expected) = case.pattern else {
            unreachable!()
        };
        for (index, quantifier) in case.expected {
            let Pattern::Repetition(inner, _) = &expected[index] else {
                unreachable!()
            };
            expected[index] = Pattern::Repetition(inner.clone(), quantifier);
        }
        assert_eq!(
            result,
            NormalizedPattern::Ast(Pattern::Concat(expected)),
            "{}",
            case.label
        );
    }
}

#[test]
fn test_leading_symbols_through_optional_prefix() {
    // Cached leading-symbol facts traverse optional prefixes.
    let map = HashMap::new();
    let opt = PatternOptimizer::new(&map);

    // A? B C - leading symbols should be [A, B]
    let pattern = Pattern::Concat(vec![
        Pattern::Repetition(Box::new(sym("A")), RepetitionQuantifier::AtMostOne),
        sym("B"),
        sym("C"),
    ]);
    let symbols = opt.pattern_facts.fact(&pattern).leading_symbols;
    assert!(symbols.contains(&"A".to_string()));
    assert!(symbols.contains(&"B".to_string()));
    assert!(!symbols.contains(&"C".to_string())); // B is required, so C is not a leading symbol

    // A* B* C - leading symbols should be [A, B, C]
    let pattern = Pattern::Concat(vec![
        Pattern::Repetition(Box::new(sym("A")), RepetitionQuantifier::ZeroOrMore),
        Pattern::Repetition(Box::new(sym("B")), RepetitionQuantifier::ZeroOrMore),
        sym("C"),
    ]);
    let symbols = opt.pattern_facts.fact(&pattern).leading_symbols;
    assert!(symbols.contains(&"A".to_string()));
    assert!(symbols.contains(&"B".to_string()));
    assert!(symbols.contains(&"C".to_string()));
}

#[test]
fn cached_nullability_composes_through_concat_and_alternation() {
    let statuses = HashMap::new();
    let optimizer = PatternOptimizer::new(&statuses);
    for (pattern, expected) in [
        (
            concat(vec![
                rep_sym("A", RepetitionQuantifier::AtMostOne),
                rep_sym("B", RepetitionQuantifier::ZeroOrMore),
            ]),
            true,
        ),
        (
            concat(vec![
                rep_sym("A", RepetitionQuantifier::AtMostOne),
                sym("B"),
            ]),
            false,
        ),
        (
            alt(vec![
                sym("A"),
                rep_sym("B", RepetitionQuantifier::AtMostOne),
            ]),
            true,
        ),
        (alt(vec![sym("A"), sym("B")]), false),
    ] {
        assert_eq!(
            optimizer
                .pattern_facts
                .fact(&pattern)
                .structural_info
                .can_match_empty(),
            expected,
            "{pattern}"
        );
    }
}

#[test]
fn temporary_facts_follow_same_slot_value_changes() {
    let facts = PatternFacts::default();
    let mut slot = sym("X");
    let address = std::ptr::from_ref(&slot);
    assert_eq!(facts.fact(&slot).leading_symbols, ["X"]);

    slot = sym("Z");
    assert_eq!(std::ptr::from_ref(&slot), address);
    assert_eq!(facts.fact(&slot).leading_symbols, ["Z"]);
}

#[test]
fn source_facts_follow_mutation_between_optimize_calls() {
    use RepetitionQuantifier::{OneOrMore, OneOrMorePossessive};
    let map = HashMap::new();
    let disjoint = disjoint_pairs(&[("A", "B")]);
    let opt = PatternOptimizer::new(&map).with_disjoint_symbols(&disjoint);
    let mut pattern = concat(vec![rep_sym("A", OneOrMore), sym("B")]);
    assert_eq!(
        opt.optimize(&pattern),
        NormalizedPattern::Ast(concat(vec![rep_sym("A", OneOrMorePossessive), sym("B")]))
    );
    let Pattern::Concat(parts) = &mut pattern else {
        unreachable!()
    };
    parts[1] = sym("A");
    assert_eq!(
        opt.optimize(&pattern),
        NormalizedPattern::Ast(rep_sym("A", RepetitionQuantifier::AtLeast(2)))
    );
}

#[test]
fn optional_alternative_promotion_requires_every_leading_symbol_disjoint() {
    let follower = alt(vec![
        concat(vec![
            rep_sym("A", RepetitionQuantifier::AtMostOne),
            sym("B"),
        ]),
        sym("C"),
    ]);
    for (missing, expected_quantifier) in [
        (None, RepetitionQuantifier::OneOrMorePossessive),
        (Some("A"), RepetitionQuantifier::OneOrMore),
        (Some("B"), RepetitionQuantifier::OneOrMore),
        (Some("C"), RepetitionQuantifier::OneOrMore),
    ] {
        let disjoint = ["A", "B", "C"]
            .into_iter()
            .filter(|name| Some(*name) != missing)
            .map(|name| ("X", name))
            .collect::<Vec<_>>();
        let pattern = concat(vec![
            rep_sym("X", RepetitionQuantifier::OneOrMore),
            follower.clone(),
        ]);
        let expected = concat(vec![rep_sym("X", expected_quantifier), follower.clone()]);
        assert_eq!(
            optimize_with_disjoint(&pattern, &disjoint),
            NormalizedPattern::Ast(expected),
            "missing {missing:?}"
        );
    }
}

#[test]
fn alternation_reducing_to_epsilon_simplifies_outer_repetitions_and_alternations() {
    use RepetitionQuantifier::{AtMostOne, OneOrMore};

    let map = status_map(&[], &["A", "B", "D"]);
    let pattern = alt(vec![
        rep_sym("D", AtMostOne),
        rep(alt(vec![rep_sym("A", AtMostOne), sym("B")]), OneOrMore),
    ]);
    assert_eq!(
        PatternOptimizer::new(&map)
            .with_allow_pruning(true)
            .optimize(&pattern),
        NormalizedPattern::Epsilon
    );
}

#[test]
fn implied_adjacent_repetition_simplifies_and_preserves_user_possessive() {
    use RepetitionQuantifier::{
        AtLeast, Exactly, OneOrMore, OneOrMorePossessive, Range, RangePossessive,
    };
    let (e, z) = (HashMap::new(), status_map(&[], &["Z"]));
    let ba = [("B".into(), "A".into()), ("C".into(), "A".into())];
    let bc = [("B".into(), "C".into())];
    let ch = [("B".into(), "A".into()), ("C".into(), "B".into())];
    let chk = |p: Pattern, st, imp: &[(String, String)], dj: &[(String, String)], x| {
        let mut o = PatternOptimizer::new(st).with_allow_pruning(!st.is_empty());
        if !imp.is_empty() {
            o = o.with_implies_symbols(imp);
        }
        if !dj.is_empty() {
            o = o.with_disjoint_symbols(dj);
        }
        assert_eq!(o.optimize(&p), NormalizedPattern::Ast(x), "{p:?}");
    };
    let s = |a, b, c| concat(vec![a, b, c]);
    let g = |p| Pattern::Group(Box::new(p));
    let (ap, bp) = (rep_sym("A", OneOrMore), rep_sym("B", OneOrMore));
    let bpos = rep_sym("B", OneOrMorePossessive);
    let brp = rep_sym("B", RangePossessive(1, 3));
    let abc = s(ap.clone(), bp.clone(), sym("C"));
    let opt = s(ap.clone(), sym("B"), sym("C"));
    let pos = s(ap.clone(), bpos.clone(), sym("C"));
    let a2 = rep_sym("A", AtLeast(2));
    let bnd = s(rep_sym("A", Range(1, 3)), bp.clone(), sym("C"));
    let alt_z = Pattern::Alternation(vec![bpos.clone(), sym("Z")]);
    let (r_p, r_e) = (rep_sym("B", Range(2, 5)), rep_sym("B", Exactly(2)));
    let gp = s(ap.clone(), g(bpos), sym("C"));
    let grp = s(ap.clone(), g(brp.clone()), sym("C"));
    let r_case = s(a2.clone(), r_p, sym("C"));
    let r_exp = s(a2, r_e, sym("C"));
    chk(abc.clone(), &e, &ba, &[], opt.clone());
    chk(abc.clone(), &e, &ba, &bc, opt.clone());
    chk(r_case, &e, &ba, &[], r_exp);
    chk(pos.clone(), &e, &ba, &[], pos.clone());
    chk(gp, &e, &ba, &[], pos.clone());
    chk(grp, &e, &ba, &[], s(ap.clone(), brp, sym("C")));
    chk(s(ap.clone(), alt_z, sym("C")), &z, &ba, &[], pos);
    chk(abc.clone(), &e, &[], &[], abc);
    chk(bnd.clone(), &e, &ba, &[], bnd);
    chk(s(ap, bp, rep_sym("C", OneOrMore)), &e, &ch, &[], opt);
}
