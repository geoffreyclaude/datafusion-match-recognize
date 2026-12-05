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

//! Wire codec for [`ExecutableMatchProgram`] and its sub-structures.

mod deferred;
mod output;
mod pattern;
mod predicate;

use std::sync::Arc;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::{DataFusionError, Result, plan_datafusion_err, plan_err};
use datafusion_hash_grouped_order::BooleanColumnsMaskFilter;
use serde::{Deserialize, Serialize};

pub(super) use pattern::{WirePattern, declared_symbols, decode_pattern, encode_pattern};

use deferred::{
    WireDeferredEvaluatorFactory, decode_deferred_factory, encode_deferred_factory,
};
use output::{
    WireAfterMatchSkip, WireExecutableOutputPlan, decode_after_match_skip,
    decode_output_plan, encode_after_match_skip, encode_output_plan,
};
use pattern::{
    WireNormalizedPattern, decode_normalized_pattern, encode_normalized_pattern,
};
use predicate::{WireHybridGuardExpr, decode_hybrid_guard, encode_hybrid_guard};

use crate::core::vm::{
    AggregateLayout, NavigationLayout, RegisterLayout, RegisterWriter, VmTier,
};
use crate::core::{
    AggregateId, NavigationOffset, StaticPredicateKind, SymbolEvalMode, SymbolId,
};
use crate::execution::classification::{OffsetColumns, PackedAnchors};
use crate::execution::deferred::DeferredHistoryProjection;
use crate::execution::matching::program::contracts::{
    AggregateProgram, ExecutableMatchProgramInput, ExecutableSymbolProgramInput,
    ResolvedStaticExtraction, ResolvedVmStaticInputs, ScalarColumnBinding, SymbolProgram,
    SymbolProgramTable, UserSymbolProgram,
};
use crate::execution::matching::{
    ExecutableMatchProgram, ResolvedBoolColumn, ResolvedInputColumn, SymbolColumn,
};
use crate::execution::physical::virtual_input::VirtualInputMapping;
use crate::nfa::{CompiledAutomaton, PatternCompileLimits};
use crate::planning::predicate::DirectPredicatePlan;
use crate::planning::{
    AccumulatorInputMode, ManagedAggregateBackend, SymbolRelationships,
};
use crate::proto::classification::{
    WireMatchAwareClassification, decode_match_aware_classification,
    encode_match_aware_classification,
};
use crate::proto::{AggregateRef, DecodeTables, EncodeTables, ExprRef, serde_proto};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireRegisterLayout {
    num_slots: usize,
    aggregates: Vec<AggregateLayout>,
    row_input_names: Vec<String>,
    row_input_as_float: Vec<bool>,
    nav_column_names: Vec<String>,
    nav_d128_column_names: Vec<String>,
    navigation_layout: Option<NavigationLayout>,
    vm_tier: VmTier,
}

impl From<&RegisterLayout> for WireRegisterLayout {
    fn from(layout: &RegisterLayout) -> Self {
        Self {
            num_slots: layout.num_slots(),
            aggregates: layout.aggregates().to_vec(),
            row_input_names: layout.row_input_names().to_vec(),
            row_input_as_float: layout.row_input_as_float().to_vec(),
            nav_column_names: layout.nav_column_names().to_vec(),
            nav_d128_column_names: layout.nav_d128_column_names().to_vec(),
            navigation_layout: layout.navigation_layout().cloned(),
            vm_tier: layout.vm_tier(),
        }
    }
}

impl TryFrom<WireRegisterLayout> for RegisterLayout {
    type Error = DataFusionError;

    fn try_from(wire: WireRegisterLayout) -> Result<Self> {
        RegisterLayout::builder(wire.num_slots, wire.aggregates)
            .row_inputs(wire.row_input_names, wire.row_input_as_float)
            .navigation_inputs(
                wire.nav_column_names,
                wire.nav_d128_column_names,
                wire.navigation_layout,
            )
            .vm_tier(wire.vm_tier)
            .try_build()
            .map_err(|err| plan_datafusion_err!("Invalid RegisterLayout in proto: {err}"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireStaticExtraction {
    symbol_index: usize,
    column: usize,
    kind: StaticPredicateKind,
    expr_display: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireVmStaticInputs {
    predicates: Vec<usize>,
    scalars: Vec<Option<usize>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireUserSymbolProgram {
    symbol_index: usize,
    mode: SymbolEvalMode,
    deferred_history: DeferredHistoryProjection,
    local_predicate: Option<ExprRef>,
    hybrid_guard: Option<WireHybridGuardExpr>,
    register_writers: Vec<RegisterWriter>,
    selected_predicate: Option<DirectPredicatePlan>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireSymbolProgramTable {
    programs: Vec<WireUserSymbolProgram>,
    register_layout: WireRegisterLayout,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireAggregateProgram {
    aggregate_index: usize,
    expression: AggregateRef,
    function_display: String,
    backend: ManagedAggregateBackend,
    accumulator_input_mode: AccumulatorInputMode,
    counts_every_row: bool,
    column: usize,
    symbol_index: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum WirePreSortFilter {
    FromClassification,
    BooleanColumns(Vec<usize>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WireExecutableMatchProgram {
    #[serde(with = "serde_proto")]
    input_schema: SchemaRef,
    declared_symbols: Vec<String>,
    normalized_pattern: WireNormalizedPattern,
    max_define_lookahead_rows: u64,
    has_deferred_history_operations: bool,
    relationships: SymbolRelationships,
    symbol_columns: Vec<(usize, usize)>,
    static_extractions: Vec<WireStaticExtraction>,
    vm_static_inputs: WireVmStaticInputs,
    symbol_programs: WireSymbolProgramTable,
    aggregate_programs: Vec<WireAggregateProgram>,
    output: WireExecutableOutputPlan,
    after_match_skip: WireAfterMatchSkip,
    deferred_evaluator_factory: Option<WireDeferredEvaluatorFactory>,
    virtual_input: Option<VirtualInputMapping>,
    offset_columns: Option<OffsetColumns>,
    classification: Option<WireMatchAwareClassification>,
    pre_sort_filter: Option<WirePreSortFilter>,
    can_skip_candidate_evaluation: bool,
}

fn decode_symbol_id(idx: usize, num_symbols: usize, field: &str) -> Result<SymbolId> {
    SymbolId::try_new(idx, num_symbols).ok_or_else(|| {
        plan_datafusion_err!(
            "MATCH_RECOGNIZE proto {field} symbol index {idx} out of bounds for {num_symbols} symbols"
        )
    })
}

pub(super) fn encode_program(
    program: &ExecutableMatchProgram,
    tables: &mut EncodeTables<'_>,
) -> Result<WireExecutableMatchProgram> {
    let source_symbol_programs = program.symbol_programs();
    let prepared = program.prepared();
    let declared_symbols = declared_symbols(program.compiled_automaton())?;

    let symbol_columns = prepared
        .symbol_table
        .columns()
        .iter()
        .map(|&SymbolColumn { id, column }| (id.index(), column.index()))
        .collect();

    let static_extractions = program
        .static_extractions()
        .iter()
        .map(
            |ResolvedStaticExtraction {
                 symbol_id,
                 column,
                 kind,
                 expr_display,
             }| WireStaticExtraction {
                symbol_index: symbol_id.index(),
                column: column.index(),
                kind: *kind,
                expr_display: expr_display.clone(),
            },
        )
        .collect();

    let row_bindings = prepared.vm_program.row_bindings();
    let vm_static_inputs = WireVmStaticInputs {
        predicates: row_bindings
            .static_predicate_columns
            .iter()
            .map(|col| col.index())
            .collect(),
        scalars: row_bindings
            .static_scalar_columns
            .iter()
            .map(|binding| binding.map(|b| b.column.index()))
            .collect(),
    };

    let user_programs = source_symbol_programs
        .slots()
        .iter()
        .skip(1)
        .map(|slot| {
            let SymbolProgram::User(user) = slot else {
                return plan_err!("SymbolProgramTable has Empty slot after index 0");
            };
            Ok(WireUserSymbolProgram {
                symbol_index: user.id().index(),
                mode: user.mode(),
                deferred_history: user.deferred_history().clone(),
                local_predicate: user
                    .local_predicate()
                    .map(|expr| tables.push_expr(expr))
                    .transpose()?,
                hybrid_guard: user
                    .hybrid_guard()
                    .map(|guard| encode_hybrid_guard(guard, tables))
                    .transpose()?,
                register_writers: user.register_writers().to_vec(),
                selected_predicate: user.selected_predicate().cloned(),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let symbol_programs = WireSymbolProgramTable {
        programs: user_programs,
        register_layout: source_symbol_programs.register_layout().into(),
    };

    let aggregate_programs = program
        .aggregate_programs()
        .iter()
        .map(|agg| {
            Ok(WireAggregateProgram {
                aggregate_index: agg.id().index(),
                expression: tables.push_aggregate(agg.expression())?,
                function_display: agg.function_display().to_string(),
                backend: agg.backend(),
                accumulator_input_mode: agg.accumulator_input_mode(),
                counts_every_row: agg.counts_every_row(),
                column: agg.column().index(),
                symbol_index: agg.symbol_id().map(SymbolId::index),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let pre_sort_filter = match &program.pre_sort_filter {
        None => None,
        Some(_) if program.classification.is_some() => {
            Some(WirePreSortFilter::FromClassification)
        }
        Some(filter) => Some(WirePreSortFilter::BooleanColumns(
            filter.referenced_columns(),
        )),
    };

    Ok(WireExecutableMatchProgram {
        input_schema: Arc::clone(&program.input_schema),
        declared_symbols,
        normalized_pattern: encode_normalized_pattern(program.normalized_pattern()),
        max_define_lookahead_rows: prepared.max_define_lookahead_rows.as_u64(),
        has_deferred_history_operations: prepared.has_deferred_history_operations,
        relationships: prepared.relationships.clone(),
        symbol_columns,
        static_extractions,
        vm_static_inputs,
        symbol_programs,
        aggregate_programs,
        output: encode_output_plan(program.output_plan().as_ref()),
        after_match_skip: encode_after_match_skip(program.after_match_skip()),
        deferred_evaluator_factory: program
            .deferred_evaluator_factory()
            .map(|f| encode_deferred_factory(f.as_ref(), tables))
            .transpose()?,
        virtual_input: program.virtual_input.as_deref().cloned(),
        offset_columns: program.offset_columns.as_deref().cloned(),
        classification: program
            .classification
            .as_ref()
            .map(|c| encode_match_aware_classification(c.as_ref(), tables))
            .transpose()?,
        pre_sort_filter,
        can_skip_candidate_evaluation: program.can_skip_candidate_evaluation,
    })
}

pub(super) fn decode_program(
    wire: WireExecutableMatchProgram,
    limits: PatternCompileLimits,
    tables: &DecodeTables<'_>,
) -> Result<ExecutableMatchProgram> {
    let input_schema = wire.input_schema;
    let normalized_pattern = decode_normalized_pattern(wire.normalized_pattern);
    let automaton = Arc::new(CompiledAutomaton::compile_with_limits(
        &normalized_pattern,
        &wire.declared_symbols,
        limits,
    )?);
    let num_symbols = automaton.num_symbols();

    let max_define_lookahead_rows = NavigationOffset::try_from_u64(
        wire.max_define_lookahead_rows,
    )
    .ok_or_else(|| {
        plan_datafusion_err!(
            "ExecutableMatchProgram.max_define_lookahead_rows {} exceeds limit",
            wire.max_define_lookahead_rows
        )
    })?;

    let schema_width = input_schema.fields().len();
    let check_col = |idx: usize, field: &str| -> Result<usize> {
        if idx >= schema_width {
            return plan_err!(
                "MATCH_RECOGNIZE proto {field} column index {idx} out of bounds for schema width {schema_width}"
            );
        }
        Ok(idx)
    };

    let symbol_columns = wire
        .symbol_columns
        .into_iter()
        .map(|(symbol_index, col)| {
            Ok(SymbolColumn {
                id: decode_symbol_id(symbol_index, num_symbols, "SymbolColumn.id")?,
                column: ResolvedBoolColumn::new_validated(check_col(
                    col,
                    "SymbolColumn.column",
                )?),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let static_extractions = wire
        .static_extractions
        .into_iter()
        .map(|ext| {
            Ok(ResolvedStaticExtraction {
                symbol_id: decode_symbol_id(
                    ext.symbol_index,
                    num_symbols,
                    "StaticExtraction.symbol_id",
                )?,
                column: ResolvedBoolColumn::new_validated(check_col(
                    ext.column,
                    "StaticExtraction.column",
                )?),
                kind: ext.kind,
                expr_display: ext.expr_display,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let register_layout = RegisterLayout::try_from(wire.symbol_programs.register_layout)?;
    let user_programs = wire
        .symbol_programs
        .programs
        .into_iter()
        .map(|up| {
            let id =
                decode_symbol_id(up.symbol_index, num_symbols, "UserSymbolProgram.id")?;
            let local_predicate = up
                .local_predicate
                .map(|id| {
                    tables.expr(
                        id,
                        input_schema.as_ref(),
                        "UserSymbolProgram.local_predicate",
                    )
                })
                .transpose()?;
            let hybrid_guard = up
                .hybrid_guard
                .map(|g| decode_hybrid_guard(g, input_schema.as_ref(), tables))
                .transpose()?;
            Ok(UserSymbolProgram::try_new(
                id,
                up.mode,
                local_predicate,
                hybrid_guard,
                up.register_writers,
                up.selected_predicate,
            )?
            .with_deferred_history(up.deferred_history))
        })
        .collect::<Result<Vec<_>>>()?;
    let symbol_programs = SymbolProgramTable::try_new(user_programs, register_layout)?;

    let (required_predicates, required_scalars) =
        symbol_programs.required_static_input_prefixes();
    let static_preds = wire
        .vm_static_inputs
        .predicates
        .into_iter()
        .map(|col| {
            Ok(ResolvedBoolColumn::new_validated(check_col(
                col,
                "VmStaticInputs.predicates",
            )?))
        })
        .collect::<Result<Vec<_>>>()?;
    let static_scalars = wire
        .vm_static_inputs
        .scalars
        .into_iter()
        .map(|entry| {
            entry
                .map(|idx| {
                    check_col(idx, "VmStaticInputs.scalars")?;
                    let col = ResolvedInputColumn::new_validated(idx);
                    let data_type = input_schema.field(idx).data_type();
                    ScalarColumnBinding::try_from_data_type(col, data_type).ok_or_else(
                        || {
                            plan_datafusion_err!(
                                "VmStaticInputs scalar column {idx} has unsupported type {data_type}"
                            )
                        },
                    )
                })
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let vm_static_inputs = ResolvedVmStaticInputs::try_new_for_selected_predicates(
        static_preds,
        static_scalars,
        required_predicates,
        required_scalars,
    )?;

    let aggregate_count = wire.aggregate_programs.len();
    let aggregate_programs = wire
        .aggregate_programs
        .into_iter()
        .map(|agg| {
            let id =
                AggregateId::try_new(agg.aggregate_index, aggregate_count).ok_or_else(
                    || {
                        plan_datafusion_err!(
                            "AggregateProgram index {} out of bounds for {aggregate_count} aggregates",
                            agg.aggregate_index
                        )
                    },
                )?;
            AggregateProgram::try_new(
                id,
                tables.aggregate(
                    agg.expression,
                    &input_schema,
                    "AggregateProgram.expression",
                )?,
                agg.function_display,
                agg.backend,
                agg.accumulator_input_mode,
                agg.counts_every_row,
                ResolvedInputColumn::new_validated(check_col(
                    agg.column,
                    "AggregateProgram.column",
                )?),
                agg.symbol_index
                    .map(|i| {
                        decode_symbol_id(i, num_symbols, "AggregateProgram.symbol_id")
                    })
                    .transpose()?,
                input_schema.as_ref(),
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let output = decode_output_plan(wire.output, input_schema.as_ref(), &automaton)?;
    let after_match_skip = decode_after_match_skip(wire.after_match_skip, &automaton)?;
    let deferred_evaluator_factory = wire
        .deferred_evaluator_factory
        .map(|f| decode_deferred_factory(f, &automaton, tables).map(Arc::new))
        .transpose()?;

    let mut program = ExecutableMatchProgram::try_new(ExecutableMatchProgramInput {
        input_schema,
        normalized_pattern,
        max_define_lookahead_rows,
        has_deferred_history_operations: wire.has_deferred_history_operations,
        symbols: ExecutableSymbolProgramInput {
            automaton,
            relationships: wire.relationships,
            symbol_columns,
            static_extractions,
            vm_static_inputs,
            symbol_programs,
        },
        aggregate_programs,
        output,
        after_match_skip,
        deferred_evaluator_factory,
    })?;

    program.can_skip_candidate_evaluation = wire.can_skip_candidate_evaluation;
    program.non_overlapping_starts &= program.can_skip_candidate_evaluation;
    program.virtual_input = wire.virtual_input.map(Arc::new);
    program.offset_columns = wire.offset_columns.map(Arc::new);
    program.classification = wire
        .classification
        .map(|c| decode_match_aware_classification(c, num_symbols, tables).map(Arc::new))
        .transpose()?;
    if program.can_skip_candidate_evaluation {
        program.packed_anchors = program
            .classification
            .as_ref()
            .and_then(|c| PackedAnchors::bind(c, program.base_variant().automaton()))
            .map(Arc::new);
    }
    program.pre_sort_filter = match wire.pre_sort_filter {
        None => None,
        Some(WirePreSortFilter::FromClassification) => {
            let classification = program.classification.as_ref().ok_or_else(|| {
                plan_datafusion_err!(
                    "PreSortFilter::FromClassification requires a decoded MatchAwareClassification"
                )
            })?;
            classification
                .partition_filter(program.base_variant().automaton().required_anchors())
        }
        Some(WirePreSortFilter::BooleanColumns(cols)) => {
            Some(Arc::new(BooleanColumnsMaskFilter::try_new(cols)?))
        }
    };

    Ok(program)
}
