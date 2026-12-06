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

//! Lane compilation and control admission.

use super::*;
use crate::core::RepetitionQuantifier::{
    AtMostOne, OneOrMore, OneOrMorePossessive, ZeroOrMoreReluctant,
};
use crate::core::vm::NavigationSource;
use crate::core::vm::VmTier;
use crate::execution::matching::row_loop::compiled_program::SymbolExecutionPlan;
use crate::execution::matching::row_loop::lane_scan::{
    LaneCompileOutcome, LaneRejection, LaneScanState, LaneSessionFacts, try_compile,
};
use crate::execution::matching::row_loop::ordered_transitions::OrderedTransitionTable;
use crate::execution::matching::{ResolvedBoolColumn, SymbolColumn};

fn compile_lane(compiled: &CompiledAutomaton) -> LaneCompileOutcome {
    let programs = test_executable_symbol_programs_for_static(compiled, &[], false);
    let encounter = (1..compiled.num_symbols())
        .map(|id| SymbolId::try_new(id, compiled.num_symbols()).unwrap())
        .collect::<Vec<_>>();
    let transitions =
        Arc::new(OrderedTransitionTable::try_new(compiled, &encounter).unwrap());
    try_compile(
        compiled,
        &programs,
        transitions,
        LaneSessionFacts::static_test(),
    )
    .unwrap()
}

#[test]
fn packed_direct_scan_hands_off_saturated_non_root_fork() {
    use crate::config::YieldPolicy;
    use datafusion::arrow::array::UInt64Array;

    // X (A B | D B{1} | ... | D B{63} | A C): the winning A edge is
    // beyond the 64-edge direct metadata limit, while the first A edge loses.
    let mut branches = vec![concat(vec![sym("A"), sym("B")])];
    branches.extend((1..=63).map(|count| {
        concat(vec![
            sym("D"),
            rep(sym("B"), RepetitionQuantifier::Exactly(count)),
        ])
    }));
    branches.push(concat(vec![sym("A"), sym("C")]));
    let pattern = concat(vec![sym("X"), alt(branches)]);
    let compiled = compile_test_pattern(pattern.clone(), &["X", "A", "B", "C", "D"]);
    let batch = make_batch(
        &[1, 2, 3],
        &[
            ("X", vec![true, false, false]),
            ("A", vec![false, true, false]),
            ("B", vec![false; 3]),
            ("C", vec![false, false, true]),
            ("D", vec![false; 3]),
        ],
    );
    let packed_column = batch.num_columns();
    let mut fields = batch.schema().fields().to_vec();
    fields.push(Arc::new(Field::new("packed", DataType::UInt64, false)));
    let mut columns = batch.columns().to_vec();
    columns.push(Arc::new(UInt64Array::from(vec![1u64 << 1, 1 << 2, 1 << 4])));
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();

    let run = |disable_compact_paths| {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_pattern_optimizer = true;
        config.diagnostics.disable_compact_paths = disable_compact_paths;
        let rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
        let output = metadata_output(&batch, &compiled, rows_per_match.clone());
        let programs = compact_symbol_programs(&compiled);
        let mut matcher = build_test_matcher(
            batch.schema(),
            NormalizedPattern::Ast(pattern.clone()),
            Arc::clone(&compiled),
            &config,
            |input| {
                input.symbols.symbol_programs = programs;
                input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
                input.set_rows_per_match(rows_per_match);
            },
        )
        .unwrap();
        matcher.program.packed_lane_column = Some(packed_column);
        let lane = matcher.program.base_variant().lane_scan_program().unwrap();
        assert!(lane.supports_direct_loop());
        let root_edges = lane
            .transitions
            .sealed_edges_for_state(compiled.nfa().start_state());
        assert_eq!(root_edges.len(), 1);
        let fork = lane
            .transitions
            .sealed_edges_for_state(root_edges[0].next_state_id);
        assert_eq!(fork.len(), 65);
        assert_eq!(fork[0].symbol_id, fork[64].symbol_id);

        let mut driver =
            CollectionTestDriver::try_new_with_matcher(batch.clone(), 4, output, matcher)
                .unwrap();
        assert!(driver.accumulator.can_append_direct_winner());
        while matches!(
            driver.step(YieldPolicy::Disabled, None).unwrap(),
            MrComputeStep::Yield
        ) {}
        driver.flush_output(3, true, None).unwrap();
        driver.concat_output()
    };

    let baseline = run(true);
    assert_match_rows(&baseline, &[1, 2, 3], &[1, 1, 1], &[1, 2, 3], None);
    assert_eq!(
        output_array::<StringArray>(&baseline, MatchMetadataColumn::Classifier.as_ref()),
        &StringArray::from(vec!["X", "A", "C"])
    );
    assert_eq!(run(false), baseline);
}

#[test]
fn suffix_reuse_requires_an_uncapped_memoryless_accepting_self_loop() {
    for (pattern, expected) in [
        (rep(sym("A"), OneOrMore), true),
        (rep(sym("A"), OneOrMorePossessive), true),
        (
            rep(alt(vec![sym("A"), sym("B"), sym("C"), sym("D")]), OneOrMore),
            true,
        ),
        (
            rep(alt(vec![sym("A"), sym("B")]), OneOrMorePossessive),
            true,
        ),
        (
            rep(
                alt(vec![sym("A"), Pattern::Exclude(Symbol::Named("B".into()))]),
                OneOrMore,
            ),
            true,
        ),
        (rep(sym("A"), RepetitionQuantifier::Range(1, 5)), false),
        (rep(sym("A"), RepetitionQuantifier::AtLeast(2)), false),
        (
            rep(sym("A"), RepetitionQuantifier::OneOrMoreReluctant),
            false,
        ),
        (rep(sym("A"), RepetitionQuantifier::ZeroOrMore), false),
        (rep(concat(vec![sym("A"), sym("B")]), OneOrMore), false),
        (
            rep(concat(vec![sym("A"), sym("B")]), OneOrMorePossessive),
            false,
        ),
        (concat(vec![sym("A"), rep(sym("B"), OneOrMore)]), false),
        (concat(vec![rep(sym("A"), OneOrMore), sym("B")]), false),
        (
            concat(vec![
                Pattern::Symbol(Symbol::Start),
                rep(sym("A"), OneOrMore),
            ]),
            false,
        ),
        (
            concat(vec![rep(sym("A"), OneOrMore), Pattern::Symbol(Symbol::End)]),
            false,
        ),
        (
            concat(vec![
                Pattern::Symbol(Symbol::Start),
                rep(sym("A"), OneOrMorePossessive),
                sym("B"),
            ]),
            false,
        ),
    ] {
        let compiled = compile_test_pattern(pattern.clone(), &["A", "B", "C", "D"]);
        let lane = compile_lane(&compiled);
        assert_eq!(
            lane.as_ref().is_ok_and(|p| p.suffix_reuse.is_some()),
            expected,
            "{pattern:?}: {lane:?}"
        );
    }
}

#[test]
fn lane_matches_general_with_overlapping_physical_and_eager_publishers() {
    use datafusion::physical_expr::expressions::Literal;
    use datafusion::scalar::ScalarValue;

    let batch = make_batch(
        &[1, 2],
        &[("A", vec![true, false]), ("B", vec![true, true])],
    );
    for labels in [["A", "B"], ["B", "A"]] {
        let pattern = alt(vec![sym(labels[0]), sym(labels[1])]);
        let compiled = compile_test_pattern(pattern.clone(), &["A", "B"]);
        let columns = test_symbol_columns(&compiled, &[], &batch.schema(), &[]).unwrap();
        let mut input = test_executable_input(
            batch.schema(),
            NormalizedPattern::Ast(pattern),
            Arc::clone(&compiled),
            columns,
            ResolvedAfterMatchSkip::PastLastRow,
        );
        let mut programs = Vec::with_capacity(2);
        for (id, _) in compiled.symbols_iter() {
            let local: Arc<dyn PhysicalExpr> =
                Arc::new(Literal::new(ScalarValue::Boolean(Some(true))));
            let direct = predicate_test_helper::compile(
                datafusion::logical_expr::lit(true),
                &[],
                vec![],
            );
            programs.push(test_user_symbol_program(
                id,
                SymbolEvalMode::Incremental,
                Some(local),
                None,
                vec![],
                Some(direct),
            ));
        }
        let (_, layout) = compact_symbol_programs(&compiled).into_parts();
        input.symbols.symbol_programs =
            SymbolProgramTable::try_new(programs, layout).unwrap();
        let executable = ExecutableMatchProgram::try_new(input).unwrap();
        let variant = executable.base_variant();
        assert!(variant.lane_scan_program().is_some());
        let plan = variant.symbol_execution_plan();
        assert_eq!(plan.eager_incremental_ids().len(), 2);
        assert_eq!(plan.physical_symbols().len(), 2);
        let run = |generic| {
            let mut matcher = PatternMatcher::from_executable(
                &executable,
                &MatchRecognizeConfig::default(),
            );
            matcher.force_generic_scan_for_test(generic);
            run_matcher_to_batch(&mut matcher, &batch)
        };
        let general = run(true);
        assert_eq!(run(false), general);
        let classifier = MatchMetadataColumn::Classifier.as_ref();
        assert_eq!(
            output_array::<StringArray>(&general, classifier),
            &StringArray::from(vec![labels[0]; 2]),
        );
    }
}

#[test]
fn lane_graph_and_path_admission_rejects_unsupported_shapes() {
    let batch = make_batch(&[1], &[("A", vec![true]), ("B", vec![false])]);
    for end_anchored in [false, true] {
        let mut parts = vec![Pattern::Symbol(Symbol::Start), sym("A")];
        if end_anchored {
            parts.push(Pattern::Symbol(Symbol::End));
        }
        let pattern = concat(parts);
        let compiled = compile_test_pattern(pattern.clone(), &["A", "B"]);
        let programs = compact_symbol_programs(&compiled);
        let matcher = build_test_matcher(
            batch.schema(),
            NormalizedPattern::Ast(pattern),
            compiled,
            &MatchRecognizeConfig::default(),
            move |input| input.symbols.symbol_programs = programs,
        )
        .unwrap();
        let admitted = matcher
            .program
            .base_variant()
            .lane_scan_program()
            .expect("static partition-boundary anchors must be admitted to Lane");
        assert!(admitted.requires_partition_start());
        assert_eq!(admitted.requires_partition_end(), end_anchored);
    }

    for (pattern, expected) in [
        (
            concat(vec![sym("A"), Pattern::Symbol(Symbol::End)]),
            LaneRejection::Graph,
        ),
        (
            concat(vec![sym("A"), Pattern::Symbol(Symbol::Start), sym("B")]),
            LaneRejection::Graph,
        ),
        (rep(sym("A"), ZeroOrMoreReluctant), LaneRejection::Path),
    ] {
        let compiled = compile_test_pattern(pattern.clone(), &["A", "B"]);
        let programs = compact_symbol_programs(&compiled);
        let matcher = build_test_matcher(
            batch.schema(),
            NormalizedPattern::Ast(pattern.clone()),
            compiled,
            &MatchRecognizeConfig::default(),
            move |input| input.symbols.symbol_programs = programs,
        )
        .unwrap();
        assert_eq!(
            matcher.program.base_variant().lane_outcome().rejection(),
            Some(expected),
            "{pattern:?}"
        );
    }
}

#[test]
fn lane_possessive_admission_requires_disjoint_consuming_exits() {
    let pattern = |exit| concat(vec![sym("A"), rep(sym("B"), OneOrMorePossessive), exit]);
    let disjoint = |pairs: &[(&str, &str)]| SymbolRelationships {
        disjoint: pairs
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect(),
        ..Default::default()
    };
    let start = || Pattern::Symbol(Symbol::Start);
    let anc_bc = concat(vec![start(), rep(sym("B"), OneOrMorePossessive), sym("C")]);
    let anc_alt = concat(vec![
        rep(sym("B"), RepetitionQuantifier::ZeroOrMorePossessive),
        alt(vec![concat(vec![start(), sym("B")]), sym("C")]),
    ]);
    for (pattern, relationships, admitted) in [
        // An end anchor supplies no consuming or unconditionally accepting exit.
        (
            concat(vec![
                rep(sym("B"), OneOrMorePossessive),
                Pattern::Symbol(Symbol::End),
            ]),
            disjoint(&[]),
            false,
        ),
        (rep(sym("B"), OneOrMorePossessive), disjoint(&[]), true),
        (
            rep(concat(vec![sym("B"), sym("D")]), OneOrMorePossessive),
            disjoint(&[]),
            false,
        ),
        (anc_bc.clone(), disjoint(&[("B", "C")]), true),
        (anc_bc, disjoint(&[]), false),
        (anc_alt, disjoint(&[("B", "C")]), false),
        (pattern(sym("C")), disjoint(&[("B", "C")]), true),
        (pattern(sym("C")), disjoint(&[]), false),
        (pattern(sym("B")), disjoint(&[("B", "C")]), false),
        (
            pattern(rep(sym("C"), AtMostOne)),
            disjoint(&[("B", "C")]),
            true,
        ),
        (pattern(rep(sym("C"), AtMostOne)), disjoint(&[]), false),
        (
            concat(vec![
                sym("A"),
                rep(concat(vec![sym("B"), sym("D")]), OneOrMorePossessive),
                rep(sym("C"), AtMostOne),
            ]),
            disjoint(&[("B", "C")]),
            false,
        ),
        (
            pattern(alt(vec![sym("C"), sym("D")])),
            disjoint(&[("B", "C")]),
            false,
        ),
        (
            pattern(alt(vec![sym("C"), sym("D")])),
            disjoint(&[("C", "B"), ("B", "D")]),
            true,
        ),
    ] {
        let compiled = compile_test_pattern(pattern.clone(), &["A", "B", "C", "D"]);
        let batch = make_batch(
            &[0],
            &[
                ("A", vec![true]),
                ("B", vec![false]),
                ("C", vec![false]),
                ("D", vec![false]),
            ],
        );
        let columns =
            test_symbol_columns(&compiled, &[], batch.schema().as_ref(), &[]).unwrap();
        let mut input = test_executable_input(
            batch.schema(),
            NormalizedPattern::Ast(pattern.clone()),
            Arc::clone(&compiled),
            columns,
            ResolvedAfterMatchSkip::ToNextRow,
        );
        input.symbols.symbol_programs = compact_symbol_programs(&compiled);
        input.symbols.relationships = relationships;
        let program = ExecutableMatchProgram::try_new(input).unwrap();
        assert_eq!(
            program.explain_lane_rejection(),
            if admitted {
                None
            } else {
                Some(LaneRejection::Graph)
            },
            "{pattern:?}"
        );
    }
}

#[test]
fn explain_lane_rejection_uses_the_complete_base_outcome() {
    let repeated_choice = rep(alt(vec![sym("A"), sym("B")]), OneOrMore);
    let batch = make_batch(&[1], &[("A", vec![true]), ("B", vec![true])]);
    // A terminal choice can retire lower-ranked siblings. A required suffix
    // uses optimistic static history and falls back on capacity, while a
    // partial partition-end anchor still requires General.
    for (pattern, expected) in [
        (repeated_choice.clone(), None),
        (concat(vec![repeated_choice.clone(), sym("A")]), None),
        (
            concat(vec![
                Pattern::Symbol(Symbol::Start),
                repeated_choice,
                alt(vec![Pattern::Symbol(Symbol::End), sym("B")]),
            ]),
            Some(LaneRejection::Graph),
        ),
    ] {
        let normalized = NormalizedPattern::Ast(pattern.clone());
        let automaton = compile_test_pattern(pattern, &["A", "B"]);
        let symbol_columns =
            test_symbol_columns(&automaton, &[], batch.schema().as_ref(), &[]).unwrap();
        let mut input = test_executable_input(
            batch.schema(),
            normalized,
            Arc::clone(&automaton),
            symbol_columns,
            ResolvedAfterMatchSkip::PastLastRow,
        );
        input.symbols.symbol_programs = compact_symbol_programs(&automaton);
        let executable = ExecutableMatchProgram::try_new(input).unwrap();
        let matcher =
            PatternMatcher::from_executable(&executable, &deterministic_test_config());
        assert_eq!(executable.explain_lane_rejection(), expected);
        assert_eq!(
            matcher.program.base_variant().lane_outcome().rejection(),
            expected
        );
    }
}

#[test]
fn lane_admission_uses_real_evaluator_and_state_capabilities() {
    let batch = make_batch(&[1, 2], &[("A", vec![true, true])]);
    let pattern = rep(sym("A"), OneOrMore);
    let compiled = compile_test_pattern(pattern.clone(), &["A"]);
    let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let (batch, count, _) = add_count_register(batch, a);
    let typed = || {
        predicate_test_helper::compile(datafusion::logical_expr::lit(true), &[], vec![])
    };
    let match_number = predicate_test_helper::compile(
        datafusion::logical_expr::col("__mr_match_number").is_not_null(),
        &[],
        vec![],
    );
    for (mode, predicate, lookahead, tier, rejection) in [
        (SymbolEvalMode::Static, None, false, VmTier::Compact, None),
        (
            SymbolEvalMode::Incremental,
            Some(typed()),
            false,
            VmTier::Compact,
            None,
        ),
        (
            SymbolEvalMode::Incremental,
            None,
            false,
            VmTier::Compact,
            Some(LaneRejection::Evaluator),
        ),
        (
            SymbolEvalMode::Deferred,
            None,
            false,
            VmTier::Compact,
            Some(LaneRejection::Evaluator),
        ),
        (
            SymbolEvalMode::Static,
            None,
            true,
            VmTier::Compact,
            Some(LaneRejection::Evaluator),
        ),
        (
            SymbolEvalMode::Static,
            None,
            false,
            VmTier::Standard,
            Some(LaneRejection::State),
        ),
        (
            SymbolEvalMode::Incremental,
            Some(match_number),
            false,
            VmTier::Compact,
            None,
        ),
    ] {
        let local = (mode == SymbolEvalMode::Incremental).then(|| {
            Arc::new(datafusion::physical_expr::expressions::Literal::new(
                datafusion::scalar::ScalarValue::Boolean(Some(true)),
            )) as Arc<dyn PhysicalExpr>
        });
        let programs = SymbolProgramTable::try_new(
            vec![test_user_symbol_program(
                a,
                mode,
                local,
                None,
                vec![RegisterWriter::Count {
                    aggregate: 0,
                    input: None,
                }],
                predicate,
            )],
            RegisterLayout::builder(
                1,
                vec![AggregateLayout {
                    slot: Some(SlotInfo::int64(0)),
                    value_source: AggregateValueSource::Register { slot: 0 },
                    ..Default::default()
                }],
            )
            .vm_tier(tier)
            .try_build()
            .unwrap(),
        )
        .unwrap();
        let mut matcher = build_test_matcher(
            batch.schema(),
            NormalizedPattern::Ast(pattern.clone()),
            Arc::clone(&compiled),
            &MatchRecognizeConfig::default(),
            |input| {
                input.symbols.symbol_programs = programs;
                input.aggregate_programs = vec![count.clone()];
                if lookahead {
                    input.max_define_lookahead_rows = crate::core::NavigationOffset::ONE;
                    input.has_deferred_history_operations = true;
                }
            },
        )
        .unwrap();
        assert_eq!(
            matcher.program.base_variant().lane_outcome().rejection(),
            rejection,
            "{mode:?}/{tier:?}/lookahead={lookahead}"
        );
        if rejection.is_none() {
            assert!(
                matcher
                    .program
                    .base_variant()
                    .lane_scan_program()
                    .unwrap()
                    .suffix_reuse
                    .is_none()
            );
            assert_eq!(
                matcher
                    .program
                    .base_variant()
                    .lane_scan_program()
                    .unwrap()
                    .capacity
                    .live_lanes,
                1,
                "stateful repetition has no continuing fork"
            );
        }
        if mode != SymbolEvalMode::Deferred && !lookahead {
            assert_eq!(
                u32_values(&run_matcher_to_batch(&mut matcher, &batch), "id"),
                [1, 2]
            );
        }
    }
}

#[test]
fn lane_history_bounds_cover_linear_ambiguous_and_serial_cycles() {
    for (pattern, runs) in [
        (concat(vec![sym("A"), sym("B"), sym("C"), sym("D")]), 4),
        (
            concat(vec![
                sym("A"),
                rep(sym("B"), RepetitionQuantifier::Range(0, 12)),
                sym("C"),
            ]),
            14,
        ),
        (
            concat(vec![
                rep(
                    permute_pattern(&["A", "B", "C"]),
                    RepetitionQuantifier::Exactly(2),
                ),
                sym("D"),
            ]),
            7,
        ),
        (
            concat(vec![
                alt(vec![sym("A"), concat(vec![sym("B"), sym("C")])]),
                sym("D"),
                sym("E"),
            ]),
            4,
        ),
        (concat(vec![rep(sym("A"), OneOrMore), sym("B")]), 3),
        (
            concat(vec![rep(sym("A"), OneOrMore), rep(sym("B"), OneOrMore)]),
            4,
        ),
    ] {
        let source = compile_test_pattern(pattern.clone(), &["A", "B", "C", "D", "E"]);
        let program = compile_lane(&source).unwrap();
        assert!(program.capacity.live_lanes > 0);
        assert_eq!(program.capacity.path_runs_per_lane, runs, "{pattern:?}");
    }
}

#[test]
fn lane_capacity_and_retained_resources_are_checked_at_admission() {
    let names = (0..64).map(|id| format!("S{id}")).collect::<Vec<_>>();
    let symbols = names.iter().map(String::as_str).collect::<Vec<_>>();
    assert!(compile_lane(&compile_test_pattern(sym("S0"), &symbols[..63])).is_ok());

    let chain = |stages| {
        compile_test_pattern(
            concat((0..stages).map(|_| alt(vec![sym("A"), sym("B")])).collect()),
            &["A", "B"],
        )
    };
    assert_eq!(
        compile_lane(&chain(1)).unwrap().capacity.live_lanes,
        1,
        "empty-payload alternatives need only the static graph frontier"
    );
    assert!(
        compile_lane(&chain(usize::BITS as usize)).is_ok(),
        "branch multiplicity alone must not reject Lane admission"
    );

    let capacity_source = compile_test_pattern(sym("S0"), &symbols);
    let capacity_programs =
        test_executable_symbol_programs_for_static(&capacity_source, &[], false).into();
    let capacity_columns = (1..capacity_source.num_symbols())
        .map(|index| SymbolColumn {
            id: SymbolId::try_new(index, capacity_source.num_symbols()).unwrap(),
            column: ResolvedBoolColumn::new_validated(index - 1),
        })
        .collect::<Vec<_>>();
    let (_, lane_outcome) = SymbolExecutionPlan::try_new_with_lane_facts(
        &capacity_source,
        &capacity_columns,
        capacity_programs,
        LaneSessionFacts::static_test(),
        None,
    )
    .unwrap();
    assert_eq!(lane_outcome.rejection(), Some(LaneRejection::Capacity));

    let relabeled = compile_test_pattern(
        concat(vec![alt(vec![sym("B"), sym("A")]), sym("C")]),
        &["B", "A", "C"],
    );
    let program = compile_lane(&relabeled).unwrap();
    let capacity = program.capacity;
    let scan_bytes = capacity.scan_resource_bytes;
    assert!(capacity.live_lanes > 0);
    assert!(capacity.path_runs_per_lane > 0);
    assert!(scan_bytes > 0);
    let encoded_limit = capacity.source_payload_floor_bytes * 2;
    assert!(capacity.encoded_program_bytes <= encoded_limit);
    assert!(scan_bytes <= encoded_limit);

    let below_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(scan_bytes - 1));
    let below_memory =
        Arc::new(MemoryConsumer::new("lane-boundary").register(&below_pool));
    assert!(matches!(
        LaneScanState::try_new(Arc::clone(&program), &below_memory),
        Err(datafusion::common::DataFusionError::ResourcesExhausted(_))
    ));
    assert_eq!(below_pool.reserved(), 0);

    for limit in [scan_bytes, scan_bytes + 1] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let memory = Arc::new(MemoryConsumer::new("lane-boundary").register(&pool));
        let state = LaneScanState::try_new(Arc::clone(&program), &memory).unwrap();
        assert_eq!(pool.reserved(), scan_bytes, "limit {limit}");
        drop(state);
        assert_eq!(pool.reserved(), 0, "limit {limit}");
    }
}

fn counted_serial_cycle_driver(rows: usize, overlap: bool) -> CollectionTestDriver {
    use crate::core::vm::{
        NavSlotInfo, NavigationLayout, NavigationLocation, NavigationValueDomain,
    };
    use crate::execution::matching::add_nav_register_at;
    use crate::planning::predicate::{
        VmPredicateInputColumn, VmPredicateInputRole, VmScalarType, VmType,
    };
    use datafusion::functions_aggregate::first_last::{
        first_value_udaf, last_value_udaf,
    };
    use datafusion::logical_expr::col;

    // Keep a lower-priority AB incumbent while C delays acceptance of the
    // preferred serial cycles, so their distinct count states must coexist.
    let pattern = alt(vec![
        concat(vec![
            rep(sym("A"), OneOrMore),
            rep(sym("B"), OneOrMore),
            sym("C"),
        ]),
        concat(vec![sym("A"), sym("B")]),
    ]);
    let compiled = compile_test_pattern(pattern.clone(), &["A", "B", "C"]);
    let id = |index| SymbolId::try_new(index, compiled.num_symbols()).unwrap();
    let batch = make_batch(
        &(0..rows as u32).collect::<Vec<_>>(),
        &[
            (
                "A",
                (0..rows).map(|row| overlap || row < rows / 2).collect(),
            ),
            (
                "B",
                (0..rows).map(|row| overlap || row >= rows / 2).collect(),
            ),
            ("C", (0..rows).map(|row| row + 1 == rows).collect()),
        ],
    );
    let mut fields = batch.schema().fields().to_vec();
    fields.push(Arc::new(Field::new("amount", DataType::Int64, true)));
    let mut columns = batch.columns().to_vec();
    columns.push(Arc::new(Int64Array::from(
        (0..rows)
            .map(|row| {
                (row % 5 != 0).then_some(if row % 2 == 0 {
                    -(row as i64)
                } else {
                    row as i64
                })
            })
            .collect::<Vec<_>>(),
    )));
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    let (batch, count_a, name_a) = add_count_register_at(batch, Some(id(1)), 0, 4);
    let (batch, count_b, name_b) = add_count_register_at(batch, Some(id(2)), 1, 4);
    let (batch, first_amount, name_first) =
        add_nav_register_at(batch, "amount", first_value_udaf(), Some(id(1)), 2, 4);
    let (batch, last_amount, name_last) =
        add_nav_register_at(batch, "amount", last_value_udaf(), Some(id(1)), 3, 4);
    let column = |name: &str| {
        Arc::new(datafusion::physical_expr::expressions::Column::new(
            name,
            batch.schema().index_of(name).unwrap(),
        )) as Arc<dyn PhysicalExpr>
    };
    let predicate = Arc::new(datafusion::physical_plan::expressions::BinaryExpr::new(
        column("__mr_symbol_b"),
        datafusion::logical_expr::Operator::And,
        Arc::new(datafusion::physical_plan::expressions::BinaryExpr::new(
            column(&name_b),
            datafusion::logical_expr::Operator::LtEq,
            column(&name_a),
        )),
    )) as Arc<dyn PhysicalExpr>;
    // FIRST can be a captured SQL NULL, including before LAST moves to a later batch.
    let source_plan = predicate_test_helper::compile(
        col("__mr_symbol_b")
            .and(col(&name_b).lt_eq(col(&name_a)))
            .and(
                col(&name_first)
                    .is_null()
                    .or(col(&name_first).lt_eq(col(&name_last))),
            ),
        &[VmScalarType::Int64; 4],
        vec![VmPredicateInputColumn::new(
            "__mr_symbol_b".into(),
            Some(VmType::non_null(VmScalarType::Bool)),
            VmPredicateInputRole::RowValue,
        )],
    );
    let programs = SymbolProgramTable::try_new(
        vec![
            test_user_symbol_program(
                id(1),
                SymbolEvalMode::Static,
                None,
                None,
                vec![RegisterWriter::Count {
                    aggregate: 0,
                    input: None,
                }],
                None,
            ),
            test_user_symbol_program(
                id(2),
                SymbolEvalMode::Incremental,
                Some(predicate),
                None,
                vec![RegisterWriter::Count {
                    aggregate: 1,
                    input: None,
                }],
                Some(source_plan),
            ),
            test_user_symbol_program(
                id(3),
                SymbolEvalMode::Static,
                None,
                None,
                vec![],
                None,
            ),
        ],
        RegisterLayout::builder(
            2,
            vec![
                AggregateLayout {
                    slot: Some(SlotInfo::int64(0)),
                    value_source: AggregateValueSource::Register { slot: 0 },
                    ..Default::default()
                },
                AggregateLayout {
                    slot: Some(SlotInfo::int64(1)),
                    value_source: AggregateValueSource::Register { slot: 1 },
                    ..Default::default()
                },
                AggregateLayout {
                    value_source: AggregateValueSource::Navigation(NavigationSource {
                        location: NavigationLocation::First(0),
                        domain: NavigationValueDomain::Primitive,
                        default_value: None,
                    }),
                    ..Default::default()
                },
                AggregateLayout {
                    value_source: AggregateValueSource::Navigation(NavigationSource {
                        location: NavigationLocation::Last(1),
                        domain: NavigationValueDomain::Primitive,
                        default_value: None,
                    }),
                    ..Default::default()
                },
            ],
        )
        .navigation_inputs(
            vec!["amount".into()],
            vec![],
            Some(NavigationLayout {
                num_nav_slots: 2,
                first_slots: vec![NavSlotInfo {
                    symbol_idx: Some(0),
                    nav_slot: 0,
                    value_idx: 0,
                    domain: NavigationValueDomain::Primitive,
                }],
                last_slots: vec![NavSlotInfo {
                    symbol_idx: Some(0),
                    nav_slot: 1,
                    value_idx: 0,
                    domain: NavigationValueDomain::Primitive,
                }],
                ..Default::default()
            }),
        )
        .try_build()
        .unwrap(),
    )
    .unwrap();
    let rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
    let output = metadata_output(&batch, &compiled, rows_per_match.clone());
    let mut config = deterministic_test_config();
    config.diagnostics.disable_pattern_optimizer = true;
    config.diagnostics.disable_compact_paths = true;
    let mut driver = CollectionTestDriver::try_new(
        batch,
        NormalizedPattern::Ast(pattern),
        compiled,
        &config,
        rows * rows + 1,
        output,
        move |input| {
            input.symbols.symbol_programs = programs;
            input.aggregate_programs = vec![count_a, count_b, first_amount, last_amount];
            input.after_match_skip = ResolvedAfterMatchSkip::ToNextRow;
            input.set_rows_per_match(rows_per_match);
        },
    )
    .unwrap();
    driver.enable_matcher_metrics();
    driver
}

#[test]
fn serial_cycles_restart_restores_nullable_navigation_and_the_same_start() {
    use crate::execution::identity::CollectionHeadGeneration;
    use crate::execution::storage::collection::BatchCollection;

    let probe = counted_serial_cycle_driver(2, true);
    let capacity = probe
        .matcher
        .program
        .base_variant()
        .lane_scan_program()
        .expect("serial simple cycles must admit bounded Lane execution")
        .capacity
        .live_lanes;
    // NULL FIRST keeps the first candidate's entire count frontier alive;
    // signed later values make navigation affect subsequent selected paths.
    let rows = 2 * capacity + 6;
    let run = |force_generic, budget, chunked| {
        let mut driver = counted_serial_cycle_driver(rows, true);
        driver.matcher.force_generic_scan_for_test(force_generic);
        driver.global_offset = 100;
        let full = driver.collection.batch(0).clone();
        let ends = if chunked {
            vec![2, rows - 2, rows]
        } else {
            vec![rows]
        };
        let mut yields = 0;
        let mut lane_before_last_head = None;
        let mut batches = Vec::new();
        let mut previous_end = 0;
        for end in ends {
            batches.push(full.slice(previous_end, end - previous_end));
            previous_end = end;
            driver
                .replace_collection(
                    BatchCollection::try_new(batches.clone(), full.schema()).unwrap(),
                )
                .unwrap();
            driver.end_row = end;
            driver.final_flush = end == rows;
            yields += finish_local_collection(&mut driver, budget, 100_000);
            if end != rows {
                let context = driver.scratch.as_ref().unwrap();
                assert!(context.has_live_continuation());
                if !force_generic {
                    if end == 2 {
                        assert!(
                            context.lane_scan_state().unwrap().incumbent().is_some(),
                            "the prefix must accept privately before the later overflow"
                        );
                    } else {
                        assert!(context.partition.lane_disabled);
                        lane_before_last_head =
                            Some(driver.metrics.route_scan_specialized.value());
                    }
                }
                driver.assert_bound_head();
                driver.head_generation =
                    CollectionHeadGeneration::new(driver.head_generation.get() + 1);
            }
        }
        if let Some(before) = lane_before_last_head {
            assert_eq!(
                driver.metrics.route_scan_specialized.value(),
                before,
                "an appended head must not reopen Lane after the capacity miss"
            );
        }
        driver.flush_output(rows, true, None).unwrap();
        assert_eq!(
            driver.metrics.route_evaluator_fallback.value(),
            0,
            "the forced General oracle must evaluate the navigation predicate too"
        );
        let context = driver.scratch.as_mut().unwrap();
        if !force_generic {
            assert!(context.partition.lane_disabled);
            assert!(
                context.lane_scan_state().is_none(),
                "fallback releases the Lane lease"
            );
            context.prepare_collection_start(100);
            assert!(
                context.partition.lane_disabled,
                "a new head is not a new partition"
            );
            context.reset_for_partition(100, 1);
            assert!(!context.partition.lane_disabled);
        }
        (
            driver.concat_output(),
            yields,
            driver.metrics.route_scan_specialized.value(),
            driver.metrics.route_scan_generic.value(),
        )
    };
    let expected = run(true, 0, false).0;
    for (budget, chunked) in [(0, false), (1, false), (1, true)] {
        let (actual, yields, lane, generic) = run(false, budget, chunked);
        assert_eq!(actual, expected, "budget={budget}, chunked={chunked}");
        if budget == 0 {
            assert_eq!(
                lane, 1,
                "the first capacity miss disables later Lane starts"
            );
        } else {
            // This counter observes scan invocations, including yielded resumes.
            assert!(lane > 0);
        }
        assert!(generic > 1, "all later overlapping starts run on General");
        assert_eq!(yields > 0, budget != 0);
    }
    let mut disjoint = counted_serial_cycle_driver(rows, false);
    finish_local_collection(&mut disjoint, 1, 100_000);
    assert!(disjoint.metrics.route_scan_specialized.value() > 0);
    assert_eq!(disjoint.metrics.route_scan_generic.value(), 0);
}

#[test]
fn oversized_direct_payload_saturates_and_rejects_direct_loop() {
    use datafusion::logical_expr::{col, lit};
    let batch = make_batch(&[1], &[("A", vec![true])]);
    let pattern = rep(sym("A"), OneOrMore);
    let compiled = compile_test_pattern(pattern.clone(), &["A"]);
    let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    // Each addition contributes a literal and an operation. This stays within
    // PredicateProgramLimits::MAX while exceeding the compact work field.
    let expression =
        (0..130).fold(col("__mr_managed_agg_0"), |expr, _| expr + lit(1_i64));
    let predicate = predicate_test_helper::compile(
        expression.gt(lit(0_i64)),
        &[VmScalarType::Int64],
        vec![],
    );
    let (batch, count, _) = add_count_register(batch, a);
    let programs = SymbolProgramTable::try_new(
        vec![test_user_symbol_program(
            a,
            SymbolEvalMode::Incremental,
            Some(Arc::new(
                datafusion::physical_expr::expressions::Literal::new(
                    datafusion::common::ScalarValue::Boolean(Some(true)),
                ),
            )),
            None,
            vec![RegisterWriter::Count {
                aggregate: 0,
                input: None,
            }],
            Some(predicate),
        )],
        RegisterLayout::builder(
            1,
            vec![AggregateLayout {
                slot: Some(SlotInfo::int64(0)),
                value_source: AggregateValueSource::Register { slot: 0 },
                ..Default::default()
            }],
        )
        .vm_tier(VmTier::Compact)
        .try_build()
        .unwrap(),
    )
    .unwrap();
    let matcher = build_test_matcher(
        batch.schema(),
        NormalizedPattern::Ast(pattern),
        compiled,
        &MatchRecognizeConfig::default(),
        |input| {
            input.symbols.symbol_programs = programs;
            input.aggregate_programs = vec![count];
        },
    )
    .unwrap();
    let lane = matcher.program.base_variant().lane_scan_program().unwrap();
    assert_eq!(lane.direct_payload_work, u8::MAX);
    assert!(
        !lane.supports_direct_loop(),
        "oversized work must remain on ordinary Lane"
    );
}

#[test]
fn static_ambiguous_reachability_matches_general_across_all_batch_splits() {
    use crate::config::YieldPolicy;
    use crate::execution::storage::collection::BatchCollection;
    use datafusion::arrow::array::UInt64Array;
    for pattern in [
        concat(vec![
            rep(sym("A"), OneOrMore),
            rep(sym("B"), OneOrMore),
            sym("C"),
        ]),
        concat(vec![
            rep(sym("A"), RepetitionQuantifier::OneOrMoreReluctant),
            sym("B"),
        ]),
        concat(vec![
            rep(alt(vec![sym("A"), sym("B")]), OneOrMore),
            sym("C"),
        ]),
    ] {
        for words in [vec![6, 6, 6, 0, 6, 6, 8, 0], vec![6; 8]] {
            let compiled = compile_test_pattern(pattern.clone(), &["A", "B", "C"]);
            let batch = make_batch(
                &(0..8).collect::<Vec<_>>(),
                &[
                    ("A", words.iter().map(|w| w & 2 != 0).collect()),
                    ("B", words.iter().map(|w| w & 4 != 0).collect()),
                    ("C", words.iter().map(|w| w & 8 != 0).collect()),
                ],
            );
            let packed_column = batch.num_columns();
            let mut fields = batch.schema().fields().to_vec();
            fields.push(Arc::new(Field::new("packed", DataType::UInt64, false)));
            let mut columns = batch.columns().to_vec();
            columns.push(Arc::new(UInt64Array::from(words.clone())));
            let batch =
                RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
            let run = |generic, packed, chunk, budget, core| {
                let mut config = deterministic_test_config();
                config.diagnostics.disable_pattern_optimizer = true;
                let rows = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
                let output = metadata_output(&batch, &compiled, rows.clone());
                let programs = compact_symbol_programs(&compiled);
                let mut matcher = build_test_matcher(
                    batch.schema(),
                    NormalizedPattern::Ast(pattern.clone()),
                    Arc::clone(&compiled),
                    &config,
                    |input| {
                        input.symbols.symbol_programs = programs;
                        input.set_rows_per_match(rows);
                    },
                )
                .unwrap();
                matcher.force_generic_scan_for_test(generic);
                if packed {
                    matcher.program.packed_lane_column = Some(packed_column);
                }
                let mut driver = CollectionTestDriver::try_new_with_matcher(
                    batch.clone(),
                    100,
                    output,
                    matcher,
                )
                .unwrap();
                let batches = (0..8)
                    .step_by(chunk)
                    .map(|i| batch.slice(i, chunk.min(8 - i)))
                    .collect();
                driver
                    .replace_collection(
                        BatchCollection::try_new(batches, batch.schema()).unwrap(),
                    )
                    .unwrap();
                driver.candidate_end_row = core;
                let mut done = false;
                for _ in 0..10000 {
                    if driver
                        .step(YieldPolicy::from_test_budget(budget), None)
                        .unwrap()
                        == MrComputeStep::Complete
                    {
                        done = true;
                        break;
                    }
                }
                assert!(done, "resumable candidate must progress");
                driver.flush_output(8, true, None).unwrap();
                (!driver.pending_output.is_empty()).then(|| driver.concat_output())
            };
            for core in [None, Some(5)] {
                let expected = run(true, false, 8, 0, core);
                for chunk in 1..=8 {
                    for packed in [false, true] {
                        for budget in [0, 1, 7] {
                            assert_eq!(
                                run(false, packed, chunk, budget, core),
                                expected,
                                "pattern={pattern:?}, words={words:?}, chunk={chunk}, packed={packed}, budget={budget}, core={core:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn last_only_navigation_compiles_and_preserves_coalesced_summaries_and_nulls() {
    use crate::config::YieldPolicy;
    use crate::core::MatchSummaryField;
    use crate::core::vm::{
        NavSlotInfo, NavigationKind, NavigationLayout, NavigationLocation,
        NavigationValueDomain, PrevBufferInfo,
    };
    use crate::execution::matching::ExecutableOutputPlan;
    use crate::execution::matching::add_nav_register_at;
    use crate::execution::matching::output_plan::{
        ExecutableDirectCountSummary, ExecutableReduction, SelectedReductionOp,
    };
    use crate::execution::matching::row_loop::lane_scan::{
        DirectLinearCursor,
        direct_payload::{DirectRow, evaluate_direct_payload},
    };
    use crate::execution::matching::row_loop::types::{
        NavigationDatum, NavigationLookup, NavigationReadView,
    };
    use crate::execution::storage::accumulator::MatchAccumulator;
    use crate::planning::predicate::{
        VmPredicateInputColumn, VmPredicateInputRole, VmType,
    };
    use datafusion::arrow::array::UInt64Array;
    use datafusion::functions_aggregate::first_last::last_value_udaf;
    use datafusion::logical_expr::{Operator, col};
    use datafusion::physical_expr::expressions::{BinaryExpr, Column, IsNullExpr};
    let pattern = concat(vec![
        rep(sym("BUY"), OneOrMore),
        sym("RET"),
        sym("CHECK"),
        rep(sym("BUY"), OneOrMore),
        rep(concat(vec![sym("RET"), sym("CHECK")]), AtMostOne),
    ]);
    let compiled = compile_test_pattern(pattern.clone(), &["BUY", "RET", "CHECK"]);
    let buy = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let ret = SymbolId::try_new(2, compiled.num_symbols()).unwrap();
    let check = SymbolId::try_new(3, compiled.num_symbols()).unwrap();
    let batch = RecordBatch::try_from_iter([
        (
            "amount",
            Arc::new(Int64Array::from(vec![
                Some(10),
                Some(15),
                Some(20),
                Some(1),
                Some(20),
                Some(25),
                Some(30),
                None,
                Some(1),
                None,
            ])) as ArrayRef,
        ),
        (
            "__mr_symbol_buy",
            Arc::new(BooleanArray::from(vec![
                true, true, true, false, false, true, true, true, false, false,
            ])),
        ),
        (
            "__mr_symbol_ret",
            Arc::new(BooleanArray::from(vec![
                false, false, false, true, false, false, false, false, true, false,
            ])),
        ),
        (
            "__mr_symbol_check",
            Arc::new(BooleanArray::from(vec![
                false, false, false, false, true, false, false, false, false, true,
            ])),
        ),
        (
            "packed",
            Arc::new(UInt64Array::from(vec![2, 2, 2, 4, 8, 2, 2, 2, 4, 8])),
        ),
    ])
    .unwrap();
    let (batch, last_amount, last_name) =
        add_nav_register_at(batch, "amount", last_value_udaf(), Some(buy), 0, 1);
    // Keep RET static so BUY's self-loop remains eligible for packed coalescing.
    // CHECK then reads its retained LAST: 20 after the first three-row run,
    // SQL NULL after the second. A missed store loses a match or its optional RET.
    let column = |name: &str| {
        Arc::new(Column::new(name, batch.schema().index_of(name).unwrap()))
            as Arc<dyn PhysicalExpr>
    };
    let binary =
        |lhs, op, rhs| Arc::new(BinaryExpr::new(lhs, op, rhs)) as Arc<dyn PhysicalExpr>;
    let check_predicate = binary(
        column("__mr_symbol_check"),
        Operator::And,
        binary(
            binary(column(&last_name), Operator::Eq, column("amount")),
            Operator::Or,
            binary(
                Arc::new(IsNullExpr::new(column(&last_name))),
                Operator::And,
                Arc::new(IsNullExpr::new(column("amount"))),
            ),
        ),
    );
    let check_plan = predicate_test_helper::compile(
        col("__mr_symbol_check").and(
            col(&last_name)
                .eq(col("amount"))
                .or(col(&last_name).is_null().and(col("amount").is_null())),
        ),
        &[VmScalarType::Int64],
        vec![
            VmPredicateInputColumn::new(
                "__mr_symbol_check".into(),
                Some(VmType::non_null(VmScalarType::Bool)),
                VmPredicateInputRole::RowValue,
            ),
            VmPredicateInputColumn::new(
                "amount".into(),
                Some(VmType::nullable(VmScalarType::Int64)),
                VmPredicateInputRole::RowValue,
            ),
        ],
    );
    let field = |i, name| {
        MatchSummaryField::new(i, Arc::new(Field::new(name, DataType::Int64, true)))
    };
    let output = ExecutableOutputPlan::try_direct_counts(
        &batch.schema(),
        MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        Arc::from([]),
        vec![
            ExecutableDirectCountSummary::new_edge(
                field(0, "first"),
                Some(buy),
                0,
                false,
            ),
            ExecutableDirectCountSummary::new_edge(field(1, "last"), Some(buy), 0, true),
            ExecutableDirectCountSummary::new(
                MatchSummaryField::new(
                    2,
                    Arc::new(Field::new("count", DataType::Int64, false)),
                ),
                Some(buy),
            ),
            ExecutableDirectCountSummary::new_reduction(
                field(3, "sum"),
                Some(buy),
                ExecutableReduction {
                    op: SelectedReductionOp::Sum,
                    input_column: 0,
                    input_type: DataType::Int64,
                    output_type: DataType::Int64,
                    managed_aggregate: None,
                },
            ),
            ExecutableDirectCountSummary::new(
                MatchSummaryField::new(
                    4,
                    Arc::new(Field::new("ret_count", DataType::Int64, false)),
                ),
                Some(ret),
            ),
        ],
        &compiled,
    )
    .unwrap();
    for kind in [
        NavigationKind::Last,
        NavigationKind::First,
        NavigationKind::Prev,
        NavigationKind::PrevBuffer,
    ] {
        let slot = NavSlotInfo {
            symbol_idx: Some(0),
            nav_slot: 0,
            value_idx: 0,
            domain: NavigationValueDomain::Primitive,
        };
        let mut navigation = NavigationLayout {
            num_nav_slots: 1,
            ..Default::default()
        };
        match kind {
            NavigationKind::Last => navigation.last_slots.push(slot),
            NavigationKind::First => navigation.first_slots.push(slot),
            NavigationKind::Prev => {
                navigation.last_slots.push(slot);
                navigation.prev_slots.push(slot);
            }
            NavigationKind::PrevBuffer => {
                navigation.num_nav_slots = 0;
                navigation.num_prev_buffers = 1;
                navigation.prev_buffer_slots.push(PrevBufferInfo {
                    symbol_idx: Some(0),
                    depth: 3,
                    buffer_idx: 0,
                    value_idx: 0,
                    domain: NavigationValueDomain::Primitive,
                });
            }
        }
        let make_driver = || {
            let aggregates = if kind == NavigationKind::Last {
                vec![AggregateLayout {
                    value_source: AggregateValueSource::Navigation(NavigationSource {
                        location: NavigationLocation::Last(0),
                        domain: NavigationValueDomain::Primitive,
                        default_value: None,
                    }),
                    ..AggregateLayout::default()
                }]
            } else {
                vec![]
            };
            let layout = RegisterLayout::builder(0, aggregates)
                .navigation_inputs(
                    vec!["amount".into()],
                    vec![],
                    Some(navigation.clone()),
                )
                .try_build()
                .unwrap();
            let programs = SymbolProgramTable::try_new(
                vec![buy, ret, check]
                    .into_iter()
                    .map(|id| {
                        if kind == NavigationKind::Last && id == check {
                            return test_user_symbol_program(
                                id,
                                SymbolEvalMode::Incremental,
                                Some(Arc::clone(&check_predicate)),
                                None,
                                vec![],
                                Some(check_plan.clone()),
                            );
                        }
                        test_user_symbol_program(
                            id,
                            SymbolEvalMode::Static,
                            None,
                            None,
                            vec![],
                            None,
                        )
                    })
                    .collect(),
                layout,
            )
            .unwrap();
            let mut config = MatchRecognizeConfig::default();
            config.diagnostics.disable_pattern_optimizer = true;
            let mut matcher = build_test_matcher(
                batch.schema(),
                NormalizedPattern::Ast(pattern.clone()),
                Arc::clone(&compiled),
                &config,
                |input| {
                    input.symbols.symbol_programs = programs;
                    if kind == NavigationKind::Last {
                        input.aggregate_programs = vec![last_amount.clone()];
                    }
                    input.output = Arc::clone(&output);
                },
            )
            .unwrap();
            matcher.program.packed_lane_column = Some(4);
            let program = matcher.program.base_variant().lane_scan_program().unwrap();
            let cursor =
                DirectLinearCursor::new(program, compiled.nfa().start_state(), 0)
                    .unwrap();
            assert_eq!(
                cursor.can_step_static_packed(program, 0),
                kind == NavigationKind::Last,
                "{kind:?} must not be mistaken for idempotent LAST"
            );
            let harness = RowOutputHarness::new(
                MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
                Arc::from([]),
                RowsPerMatch::OneRow,
            );
            let mut driver = CollectionTestDriver::try_new_with_matcher(
                batch.clone(),
                32,
                harness,
                matcher,
            )
            .unwrap();
            driver.enable_matcher_metrics();
            driver.accumulator = MatchAccumulator::try_new_unbounded(
                Arc::clone(&compiled),
                32,
                Arc::clone(&output),
            )
            .unwrap();
            let memory = crate::execution::common::memory::new_unbounded_state_memory();
            let slots = driver.matcher.bound_input_slots();
            while !driver
                .collection
                .bind_input_chunk(0, &slots, &memory, &mut |_| Ok(()))
                .unwrap()
            {}
            driver
        };
        if kind == NavigationKind::Last {
            let driver = make_driver();
            let matcher = &driver.matcher;
            let program = matcher.program.base_variant().lane_scan_program().unwrap();
            let layout = matcher.program.vm_program().packed_navigation_layout();
            let mut nav = vec![0; layout.frame_words()];
            let user = matcher.program.base_variant().symbol_programs()[buy.index()]
                .user()
                .unwrap();
            for row in [0, 7] {
                assert_eq!(
                    evaluate_direct_payload::<false>(
                        program,
                        user,
                        DirectRow {
                            current: driver
                                .collection
                                .bound_batch(0)
                                .and_then(|b| b.row(row)),
                            candidate_start: None,
                            sequence: row as i64 + 1,
                            match_number: 1
                        },
                        false,
                        &mut [],
                        &mut nav
                    )
                    .unwrap(),
                    Some(true)
                );
            }
            assert_eq!(
                NavigationReadView::Packed(layout.view(&nav).unwrap())
                    .primitive(NavigationLookup::Last { nav_slot: 0 }),
                NavigationDatum::Null
            );
        }
        let mut expected = None;
        for generic in [true, false] {
            for budget in [0, 1] {
                let mut driver = make_driver();
                driver.matcher.force_generic_scan_for_test(generic);
                let mut done = false;
                for _ in 0..10000 {
                    if driver
                        .step(YieldPolicy::from_test_budget(budget), None)
                        .unwrap()
                        == MrComputeStep::Complete
                    {
                        done = true;
                        break;
                    }
                }
                assert!(done);
                if generic {
                    assert!(driver.metrics.route_scan_generic.value() > 0);
                } else if budget == 0 {
                    assert!(driver.metrics.route_scan_direct_linear.value() > 0);
                    assert!(driver.metrics.route_scan_continuous.value() > 0);
                }
                driver.flush_output(batch.num_rows(), true, None).unwrap();
                let actual = driver.concat_output();
                assert_eq!(actual.num_rows(), 1);
                assert_eq!(
                    actual
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .value(0),
                    10
                );
                assert!(actual.column(1).is_null(0));
                assert_eq!(
                    actual
                        .column(2)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .value(0),
                    6
                );
                assert_eq!(
                    actual
                        .column(3)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .value(0),
                    100
                );
                assert_eq!(array_at::<Int64Array>(&actual, 4).value(0), 2);
                if let Some(expected) = &expected {
                    assert_eq!(&actual, expected);
                } else {
                    expected = Some(actual);
                }
            }
        }
    }
}
