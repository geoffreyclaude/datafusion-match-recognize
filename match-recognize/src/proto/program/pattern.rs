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

//! Wire codec for [`Pattern`], [`NormalizedPattern`], and [`RepetitionQuantifier`].
//!
//! Kept as private wire enums so enabling `feature = "proto"` does not expose
//! `serde` trait implementations on the crate's public `planning` pattern types.

use datafusion::common::{Result, plan_datafusion_err};
use serde::{Deserialize, Serialize};

use crate::core::{NormalizedPattern, Pattern, RepetitionQuantifier, Symbol};
use crate::nfa::CompiledAutomaton;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::proto) enum WireSymbol {
    Named(String),
    Start,
    End,
}

macro_rules! wire_quantifier {
    (
        unit: [$($u:ident),+ $(,)?],
        one: [$($o:ident),+ $(,)?],
        range: [$($r:ident),+ $(,)?]
    ) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
        pub(in crate::proto) enum WireQuantifier {
            $($u,)+
            $($o(u32),)+
            $($r(u32, u32),)+
        }

        fn encode_quantifier(q: &RepetitionQuantifier) -> WireQuantifier {
            match *q {
                $(RepetitionQuantifier::$u => WireQuantifier::$u,)+
                $(RepetitionQuantifier::$o(n) => WireQuantifier::$o(n),)+
                $(RepetitionQuantifier::$r(a, b) => WireQuantifier::$r(a, b),)+
            }
        }

        fn decode_quantifier(wire: WireQuantifier) -> RepetitionQuantifier {
            match wire {
                $(WireQuantifier::$u => RepetitionQuantifier::$u,)+
                $(WireQuantifier::$o(n) => RepetitionQuantifier::$o(n),)+
                $(WireQuantifier::$r(min, max) => RepetitionQuantifier::$r(min, max),)+
            }
        }
    };
}

wire_quantifier! {
    unit: [
        ZeroOrMore, OneOrMore, AtMostOne,
        ZeroOrMoreReluctant, OneOrMoreReluctant, AtMostOneReluctant,
        ZeroOrMorePossessive, OneOrMorePossessive, AtMostOnePossessive
    ],
    one: [
        Exactly, AtLeast, AtMost,
        ExactlyReluctant, AtLeastReluctant, AtMostReluctant,
        ExactlyPossessive, AtLeastPossessive, AtMostPossessive
    ],
    range: [Range, RangeReluctant, RangePossessive]
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::proto) enum WirePattern {
    Symbol(WireSymbol),
    Exclude(WireSymbol),
    Permute(Vec<WireSymbol>),
    Concat(Vec<WirePattern>),
    Group(Box<WirePattern>),
    Alternation(Vec<WirePattern>),
    Repetition(Box<WirePattern>, WireQuantifier),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum WireNormalizedPattern {
    Never,
    Epsilon,
    Ast(WirePattern),
}

pub(in crate::proto) fn declared_symbols(
    automaton: &CompiledAutomaton,
) -> Result<Vec<String>> {
    automaton
        .id_to_symbol()
        .iter()
        .skip(1)
        .map(|slot| {
            slot.clone().ok_or_else(|| {
                plan_datafusion_err!(
                    "CompiledAutomaton has empty symbol name after slot 0"
                )
            })
        })
        .collect()
}

fn encode_symbol(symbol: &Symbol) -> WireSymbol {
    match symbol {
        Symbol::Named(name) => WireSymbol::Named(name.clone()),
        Symbol::Start => WireSymbol::Start,
        Symbol::End => WireSymbol::End,
    }
}

fn decode_symbol(wire: WireSymbol) -> Symbol {
    match wire {
        WireSymbol::Named(name) => Symbol::Named(name),
        WireSymbol::Start => Symbol::Start,
        WireSymbol::End => Symbol::End,
    }
}

pub(in crate::proto) fn encode_pattern(pattern: &Pattern) -> WirePattern {
    match pattern {
        Pattern::Symbol(s) => WirePattern::Symbol(encode_symbol(s)),
        Pattern::Exclude(s) => WirePattern::Exclude(encode_symbol(s)),
        Pattern::Permute(list) => {
            WirePattern::Permute(list.iter().map(encode_symbol).collect())
        }
        Pattern::Concat(list) => {
            WirePattern::Concat(list.iter().map(encode_pattern).collect())
        }
        Pattern::Group(inner) => WirePattern::Group(Box::new(encode_pattern(inner))),
        Pattern::Alternation(list) => {
            WirePattern::Alternation(list.iter().map(encode_pattern).collect())
        }
        Pattern::Repetition(inner, q) => {
            WirePattern::Repetition(Box::new(encode_pattern(inner)), encode_quantifier(q))
        }
    }
}

pub(in crate::proto) fn decode_pattern(wire: WirePattern) -> Pattern {
    match wire {
        WirePattern::Symbol(s) => Pattern::Symbol(decode_symbol(s)),
        WirePattern::Exclude(s) => Pattern::Exclude(decode_symbol(s)),
        WirePattern::Permute(list) => {
            Pattern::Permute(list.into_iter().map(decode_symbol).collect())
        }
        WirePattern::Concat(list) => {
            Pattern::Concat(list.into_iter().map(decode_pattern).collect())
        }
        WirePattern::Group(inner) => Pattern::Group(Box::new(decode_pattern(*inner))),
        WirePattern::Alternation(list) => {
            Pattern::Alternation(list.into_iter().map(decode_pattern).collect())
        }
        WirePattern::Repetition(inner, q) => {
            Pattern::Repetition(Box::new(decode_pattern(*inner)), decode_quantifier(q))
        }
    }
}

pub(super) fn encode_normalized_pattern(
    pattern: &NormalizedPattern,
) -> WireNormalizedPattern {
    match pattern {
        NormalizedPattern::Never => WireNormalizedPattern::Never,
        NormalizedPattern::Epsilon => WireNormalizedPattern::Epsilon,
        NormalizedPattern::Ast(ast) => WireNormalizedPattern::Ast(encode_pattern(ast)),
    }
}

pub(super) fn decode_normalized_pattern(
    wire: WireNormalizedPattern,
) -> NormalizedPattern {
    match wire {
        WireNormalizedPattern::Never => NormalizedPattern::Never,
        WireNormalizedPattern::Epsilon => NormalizedPattern::Epsilon,
        WireNormalizedPattern::Ast(ast) => NormalizedPattern::Ast(decode_pattern(ast)),
    }
}
