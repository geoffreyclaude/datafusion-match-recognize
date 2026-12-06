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

//! Shared test builders for constructing executable match programs and symbol tables.

use std::sync::Arc;

use crate::config::MatchRecognizeConfig;
use crate::core::{
    AfterMatchSkip, MatchRecognizeOutputSpec, NavigationOffset, NormalizedPattern,
    RowsPerMatch, SymbolEvalMode, SymbolId,
};
use crate::execution::matching::bindings::{
    ResolvedAfterMatchSkip, ResolvedBoolColumn, SymbolColumn,
};
use crate::execution::matching::output_plan::ExecutableOutputPlan;
use crate::execution::matching::program;
use crate::execution::matching::program::ExecutableMatchProgram;
use crate::execution::matching::program::contracts::{
    ExecutableMatchProgramInput, ExecutableSymbolProgramInput, PhysicalHybridGuardExpr,
    ResolvedStaticExtraction, SymbolProgram, SymbolProgramTable, UserSymbolProgram,
};
use crate::execution::matching::symbol_program::{
    DefineCachePolicy, ExecutableAggregateStateProgram, ExecutableSymbolEvaluator,
    ExecutableSymbolProgram, ExecutableUserSymbolProgram,
};
use crate::nfa::CompiledAutomaton;
use crate::planning::SymbolRelationships;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::Result;
use datafusion::physical_plan::PhysicalExpr;

pub(crate) fn deterministic_test_config() -> MatchRecognizeConfig {
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_compact_paths = true;
    config.diagnostics.disable_pattern_optimizer = true;
    config
}

pub(crate) fn build_test_task_context(
    task_id: &str,
    session_id: &str,
) -> Arc<datafusion::execution::TaskContext> {
    let runtime = Arc::new(
        datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .build()
            .unwrap(),
    );
    Arc::new(datafusion::execution::TaskContext::new(
        Some(task_id.to_owned()),
        session_id.to_owned(),
        datafusion::execution::config::SessionConfig::new(),
        Default::default(),
        Default::default(),
        Default::default(),
        Default::default(),
        runtime,
    ))
}

pub(crate) fn test_executable_input(
    input_schema: SchemaRef,
    normalized_pattern: NormalizedPattern,
    automaton: Arc<CompiledAutomaton>,
    symbol_columns: Vec<SymbolColumn>,
    after_match_skip: ResolvedAfterMatchSkip,
) -> ExecutableMatchProgramInput {
    let output_spec = MatchRecognizeOutputSpec::new(vec![], vec![], vec![]);
    let symbol_programs = test_symbol_programs_for_automaton(automaton.as_ref(), &[], 0);
    let output = ExecutableOutputPlan::try_rows(
        input_schema.as_ref(),
        output_spec,
        Arc::from([]),
        RowsPerMatch::OneRow,
        automaton.as_ref(),
    )
    .expect("default test output must be valid");
    ExecutableMatchProgramInput {
        input_schema: Arc::clone(&input_schema),
        normalized_pattern,
        max_define_lookahead_rows: NavigationOffset::ZERO,
        has_deferred_history_operations: false,
        symbols: ExecutableSymbolProgramInput {
            automaton,
            relationships: SymbolRelationships::default(),
            symbol_columns,
            static_extractions: vec![],
            vm_static_inputs: Default::default(),
            symbol_programs,
        },
        aggregate_programs: vec![],
        output,
        after_match_skip,
        deferred_evaluator_factory: None,
    }
}

/// Test-only prepared pattern with its execution-owned source and skip policy.
pub(crate) struct TestCompiledAutomaton {
    normalized_pattern: NormalizedPattern,
    automaton: Arc<CompiledAutomaton>,
    after_match_skip: ResolvedAfterMatchSkip,
}

impl TestCompiledAutomaton {
    pub(crate) fn try_new(
        normalized_pattern: NormalizedPattern,
        automaton: Arc<CompiledAutomaton>,
        after_match_skip: AfterMatchSkip,
        target: Option<SymbolId>,
    ) -> Result<Self> {
        let after_match_skip =
            ResolvedAfterMatchSkip::try_new(&after_match_skip, target)?;
        Ok(Self {
            normalized_pattern,
            automaton,
            after_match_skip,
        })
    }

    pub(crate) fn into_parts(
        self,
    ) -> (
        NormalizedPattern,
        Arc<CompiledAutomaton>,
        ResolvedAfterMatchSkip,
    ) {
        (
            self.normalized_pattern,
            self.automaton,
            self.after_match_skip,
        )
    }
}

pub(crate) fn build_test_executable(
    input_schema: SchemaRef,
    normalized_pattern: NormalizedPattern,
    automaton: Arc<CompiledAutomaton>,
    configure: impl FnOnce(&mut ExecutableMatchProgramInput),
) -> Result<ExecutableMatchProgram> {
    let mut input = test_executable_input(
        input_schema,
        normalized_pattern,
        automaton,
        vec![],
        ResolvedAfterMatchSkip::PastLastRow,
    );
    configure(&mut input);
    seal_test_executable(input)
}

pub(crate) fn seal_test_executable(
    mut input: ExecutableMatchProgramInput,
) -> Result<ExecutableMatchProgram> {
    let incremental = input.symbols.symbol_programs.test_local_predicate_ids();
    let match_aware = input
        .symbols
        .symbol_programs
        .deferred_symbol_ids()
        .collect::<Vec<_>>();
    input.symbols.symbol_columns = test_symbol_columns(
        input.symbols.automaton.as_ref(),
        &match_aware,
        input.input_schema.as_ref(),
        &incremental,
    )?;
    ExecutableMatchProgram::try_new(input)
}

pub(crate) fn test_symbol_programs_for_automaton(
    automaton: &CompiledAutomaton,
    local_predicates: &[(SymbolId, Arc<dyn PhysicalExpr>)],
    aggregate_count: usize,
) -> SymbolProgramTable {
    use crate::core::vm::{AggregateLayout, RegisterLayout, VmTier};

    test_symbol_programs_with_vm_for_automaton(
        automaton,
        local_predicates,
        &[],
        vec![Vec::new(); automaton.num_symbols().saturating_sub(1)],
        RegisterLayout::builder(0, vec![AggregateLayout::default(); aggregate_count])
            .vm_tier(VmTier::Standard)
            .try_build()
            .unwrap(),
    )
}

pub(crate) fn test_user_symbol_program(
    id: SymbolId,
    mode: SymbolEvalMode,
    local_predicate: Option<Arc<dyn PhysicalExpr>>,
    hybrid_guard: Option<PhysicalHybridGuardExpr>,
    update_ops: Vec<crate::core::vm::RegisterWriter>,
    predicate: Option<crate::planning::predicate::DirectPredicatePlan>,
) -> UserSymbolProgram {
    UserSymbolProgram::try_new(
        id,
        mode,
        local_predicate,
        hybrid_guard,
        update_ops,
        predicate,
    )
    .unwrap()
}

pub(crate) fn test_executable_symbol_programs_for_static(
    automaton: &CompiledAutomaton,
    static_predicates: &[ResolvedStaticExtraction],
    has_symbol_qualified_aggregates: bool,
) -> Vec<ExecutableSymbolProgram> {
    let (source_programs, _) =
        test_symbol_programs_for_automaton(automaton, &[], 0).into_parts();
    let mut static_prechecks =
        program::build::build_static_prechecks(source_programs.len(), static_predicates);
    source_programs
        .into_iter()
        .enumerate()
        .map(|(dense_index, source)| match source {
            SymbolProgram::Empty => ExecutableSymbolProgram::Empty,
            SymbolProgram::User(source) => {
                let id = source.id();
                ExecutableSymbolProgram::User(ExecutableUserSymbolProgram {
                    id,
                    evaluator: ExecutableSymbolEvaluator::Static,
                    define_cache: DefineCachePolicy::for_match_start_reuse(
                        !has_symbol_qualified_aggregates,
                    ),
                    aggregate_state: ExecutableAggregateStateProgram::default(),
                    static_prechecks: std::mem::take(&mut static_prechecks[dense_index]),
                })
            }
        })
        .collect()
}

pub(crate) fn test_symbol_programs_with_vm_for_automaton(
    automaton: &CompiledAutomaton,
    local_predicates: &[(SymbolId, Arc<dyn PhysicalExpr>)],
    match_aware_symbols: &[SymbolId],
    register_writers: Vec<Vec<crate::core::vm::RegisterWriter>>,
    register_layout: crate::core::vm::RegisterLayout,
) -> SymbolProgramTable {
    let user_symbol_count = automaton.id_to_symbol().len().saturating_sub(1);
    assert_eq!(register_writers.len(), user_symbol_count);
    let mut predicates = vec![None; user_symbol_count];
    for (symbol_id, predicate) in local_predicates {
        let user_index = symbol_id
            .index()
            .checked_sub(1)
            .filter(|index| *index < predicates.len())
            .expect("test local symbol must be a dense user slot");
        assert!(
            predicates[user_index]
                .replace(Arc::clone(predicate))
                .is_none()
        );
    }
    let programs = predicates
        .into_iter()
        .zip(register_writers)
        .enumerate()
        .map(|(user_index, (local_predicate, register_writers))| {
            let dense_index = user_index + 1;
            let id = SymbolId::try_new(dense_index, automaton.num_symbols()).unwrap();
            let match_aware = match_aware_symbols.contains(&id);
            let mode = match (local_predicate.is_some(), match_aware) {
                (false, false) => SymbolEvalMode::Static,
                (true, false) => SymbolEvalMode::Incremental,
                (false, true) => SymbolEvalMode::Deferred,
                (true, true) => SymbolEvalMode::Hybrid,
            };
            let hybrid_guard = matches!(mode, SymbolEvalMode::Hybrid)
                .then_some(PhysicalHybridGuardExpr::Unknown);
            UserSymbolProgram::try_new(
                id,
                mode,
                local_predicate,
                hybrid_guard,
                register_writers,
                None,
            )
            .unwrap()
        })
        .collect();
    SymbolProgramTable::try_new(programs, register_layout)
        .expect("test symbol program table should align with the compiled automaton")
}

pub(crate) fn test_symbol_columns(
    automaton: &CompiledAutomaton,
    match_aware_symbols: &[SymbolId],
    schema: &datafusion::arrow::datatypes::Schema,
    incremental_symbols: &[SymbolId],
) -> Result<Vec<SymbolColumn>> {
    automaton
        .symbols_iter()
        .filter(|(id, _)| {
            !incremental_symbols.contains(id) && !match_aware_symbols.contains(id)
        })
        .map(|(id, name)| {
            let column = schema.index_of(&crate::core::symbol_col_name(name))?;
            Ok(SymbolColumn {
                id,
                column: ResolvedBoolColumn::new_validated(column),
            })
        })
        .collect()
}

/// Build an all-static program through the same sealed representation as SQL.
pub(crate) fn static_test_program(
    schema: SchemaRef,
    pattern: NormalizedPattern,
    automaton: Arc<CompiledAutomaton>,
    columns: Vec<SymbolColumn>,
    skip: ResolvedAfterMatchSkip,
    output: Arc<ExecutableOutputPlan>,
    relationships: SymbolRelationships,
) -> Result<ExecutableMatchProgram> {
    let mut input = test_executable_input(schema, pattern, automaton, columns, skip);
    input.symbols.symbol_programs = test_symbol_programs_with_vm_for_automaton(
        &input.symbols.automaton,
        &[],
        &[],
        vec![Vec::new(); input.symbols.automaton.num_symbols().saturating_sub(1)],
        crate::core::vm::RegisterLayout::builder(0, vec![])
            .vm_tier(crate::core::vm::VmTier::Compact)
            .try_build()
            .unwrap(),
    );
    input.output = output;
    input.symbols.relationships = relationships;
    ExecutableMatchProgram::try_new(input)
}

use crate::execution::matching::ScanContext;
use crate::execution::matching::path::PathStep;
/// Own a winner produced by the unified Lane runner while output tests inspect it.
pub(crate) struct SelectedLane(
    crate::execution::matching::row_loop::lane_scan::LaneScanState,
);
impl SelectedLane {
    pub(crate) fn path_cursor(
        &self,
    ) -> crate::execution::matching::row_loop::lane_scan::path::LanePathCursor<'_> {
        self.0.incumbent_path().expect("selected candidate").0
    }

    pub(crate) fn selected_runs(
        &self,
    ) -> Result<
        Option<crate::execution::matching::row_loop::lane_scan::CompactSelection<'_>>,
    > {
        self.0
            .incumbent()
            .map(|_| self.0.selected_runs())
            .transpose()
    }
    pub(crate) fn materialize_selected(&self) -> Result<Vec<PathStep>> {
        let (mut cursor, _) = self.0.incumbent_path().expect("selected candidate");
        let mut steps = Vec::new();
        while let Some(step) = cursor.try_next()? {
            steps.push(step);
        }
        Ok(steps)
    }
}

pub(crate) fn scan_test_lane(
    program: &ExecutableMatchProgram,
    batches: &crate::execution::storage::collection::BatchCollection,
    origin: usize,
) -> SelectedLane {
    use crate::execution::matching::row_loop::{
        lane_scan::{LaneCollection, start_local_candidate_scan},
        scan::{RowLoopSession, ScanRange, ScanSource},
    };
    let rows = batches.num_rows();
    let matcher = crate::execution::matching::PatternMatcher::from_executable(
        program,
        &MatchRecognizeConfig::default(),
    );
    let variant = program.base_variant();
    let lane = variant.lane_scan_program().expect("cycle must select Lane");
    let backing = matcher.physical_bool_columns_for_test(batches).unwrap();
    let provider =
        crate::execution::matching::symbol_columns::MultiBatchBoolColumns::from_backing(
            backing,
        );
    let mut context =
        ScanContext::try_new(program.compiled_automaton().nfa().state_count(), 3, 1)
            .unwrap();
    let step = start_local_candidate_scan(
        &matcher,
        lane,
        RowLoopSession {
            program: variant,
            source: ScanSource {
                provider: &provider,
                input_buffer: batches,
            },
            range: ScanRange {
                row_idx: 0,
                total_rows: rows,
                candidate_end_row: origin + rows,
                read_end_row: origin + rows,
                global_row_offset: origin,
                absolute_partition_start: origin,
                has_virtual_row: false,
            },
            ctx: &mut context,
            yield_policy: crate::config::YieldPolicy::Disabled,
        },
        &mut LaneCollection::new(),
    )
    .unwrap();
    assert!(matches!(
        step,
        crate::execution::common::progress::ComputeStep::Complete
    ));
    let scan = SelectedLane(context.resources_mut().lane_scan.take().expect("Lane ran"));
    assert!(
        scan.selected_runs().unwrap().is_some(),
        "cycle must have a selected Lane history"
    );

    scan
}
