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

//! Bind matcher predicates, input slots, and selected-match summaries.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::config::MatchRecognizeConfig;
use crate::core::{
    MatchMetadataColumn, MatchRecognizeOutputSpec, NavigationOffset, StaticPredicateKind,
    SymbolEvalMode, SymbolId, classifier_bits_col_name,
};
use crate::execution::common::expression::{
    plan_predicate_expr, validate_predicate_type,
};
use crate::execution::deferred::DeferredEvaluatorFactory;
use crate::execution::matching::ExecutableMatchProgram;
use crate::execution::matching::program::contracts::{
    AggregateProgram, ExecutableMatchProgramInput, ExecutableSymbolProgramInput,
    PhysicalHybridGuardExpr, ResolvedStaticExtraction, ResolvedVmStaticInputs,
    ScalarColumnBinding, SymbolProgramTable, UserSymbolProgram,
};
use crate::execution::matching::{
    ExecutableDirectCountSummary, ExecutableEdge, ExecutableOutputPlan,
    ExecutableReduction, ResolvedAfterMatchSkip, ResolvedBoolColumn, ResolvedInputColumn,
    SelectedReductionOp, SymbolColumn,
};
use crate::execution::physical::exec::{
    BoundMatchPlan, MatchPlanDisplay, MatchPlanLayout, PatternPreparationInput,
    prepare_pattern, runtime_symbol_ids, validate_compiled_symbol_alignment,
};
use crate::execution::physical::statistical_absence::exact_static_symbol_absence;
use crate::planning::logical::{
    InternalSlotOwner, InternalSlotRequirement, LogicalMatchOutput, LogicalMatchProgram,
    LogicalSelectedMatchSummary, LogicalSymbol, LogicalSymbolId, LogicalSymbolPredicate,
    MatchRecognize,
};
use crate::planning::{
    DeferredHistorySlotOwner, DeferredProgramSpec, LogicalHybridGuardExpr,
    MatchCompilerOptions, NamedExpr, RoutedAggregate, RoutedMatchProgram,
    SymbolRelationships, compile_match_program,
};
use datafusion::arrow::compute::SortOptions;
use datafusion::arrow::datatypes::{DataType, Schema};
use datafusion::catalog::Session;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{DFSchema, DFSchemaRef, DataFusionError, Result};
use datafusion::common::{internal_err, plan_err};
use datafusion::logical_expr::{
    Expr, LogicalPlan, Operator, physical_planning_context::PhysicalPlanningContext,
};
use datafusion::physical_expr::aggregate::AggregateExprBuilder;
use datafusion::physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::{ExecutionPlan, PhysicalExpr};
use datafusion::physical_planner::PhysicalPlanner;

struct PhysicalPredicateBinder<'a> {
    planner: &'a dyn PhysicalPlanner,
    schema: &'a DFSchema,
    state: &'a dyn Session,
    planning_ctx: &'a PhysicalPlanningContext,
    symbol_id: LogicalSymbolId,
}

impl PhysicalPredicateBinder<'_> {
    fn bind(&self, expr: &Expr) -> Result<Arc<dyn PhysicalExpr>> {
        let physical = plan_predicate_expr(
            expr.clone(),
            self.schema,
            self.symbol_id,
            self.planner,
            self.state,
            self.planning_ctx,
        )?;
        validate_predicate_type(
            physical.as_ref(),
            self.schema.as_arrow(),
            self.symbol_id,
        )?;
        Ok(physical)
    }

    fn bind_guard(
        &self,
        guard: &LogicalHybridGuardExpr,
    ) -> Result<PhysicalHybridGuardExpr> {
        match guard {
            LogicalHybridGuardExpr::Local(expr) => {
                Ok(PhysicalHybridGuardExpr::Local(self.bind(expr)?))
            }
            LogicalHybridGuardExpr::Unknown => Ok(PhysicalHybridGuardExpr::Unknown),
            LogicalHybridGuardExpr::And(left, right) => Ok(PhysicalHybridGuardExpr::And(
                Box::new(self.bind_guard(left)?),
                Box::new(self.bind_guard(right)?),
            )),
            LogicalHybridGuardExpr::Or(left, right) => Ok(PhysicalHybridGuardExpr::Or(
                Box::new(self.bind_guard(left)?),
                Box::new(self.bind_guard(right)?),
            )),
            LogicalHybridGuardExpr::Not(inner) => Ok(PhysicalHybridGuardExpr::Not(
                Box::new(self.bind_guard(inner)?),
            )),
        }
    }
}

pub(crate) struct MatcherInputBindings {
    runtime_symbols: Vec<SymbolId>,
    static_symbols: Vec<SymbolColumn>,
    managed: Vec<ResolvedInputColumn>,
    static_extractions: Vec<ResolvedInputColumn>,
}

impl MatcherInputBindings {
    pub(crate) fn bind(mr: &MatchRecognize, schema: &Schema) -> Result<Self> {
        let program = mr.program();
        let runtime_symbols = runtime_symbol_ids(program.symbols().len())?;
        let mut fields = HashMap::with_capacity(schema.fields().len());
        for (index, field) in schema.fields().iter().enumerate() {
            fields
                .entry(field.name().as_str())
                .and_modify(|slot| *slot = None)
                .or_insert(Some(index));
        }
        let mut static_symbols = Vec::new();
        let mut managed = Vec::with_capacity(program.managed_aggregates().len());
        let mut extractions = Vec::with_capacity(program.static_extractions().len());
        for requirement in program.matcher_input_slots() {
            let owner = requirement.owner();
            let Some(name) = program.internal_slot_name(owner) else {
                return internal_err!(
                    "MATCH_RECOGNIZE matcher input slot {owner:?} has no name"
                );
            };
            let index = match fields.get(name.as_str()) {
                Some(Some(index)) => *index,
                Some(None) => {
                    return plan_err!(
                        "MATCH_RECOGNIZE matcher input slot {owner:?} ('{name}') is ambiguous"
                    );
                }
                None => {
                    return plan_err!(
                        "MATCH_RECOGNIZE matcher input slot {owner:?} ('{name}') was declared but is missing from the physical input"
                    );
                }
            };
            let field = schema.field(index);
            validate_slot_type(requirement, &name, field.data_type())?;
            validate_slot_nullability(requirement, &name, field.is_nullable())?;
            let column = ResolvedInputColumn::new_validated(index);
            match owner {
                InternalSlotOwner::SymbolResult(id) => {
                    if program.symbols()[id.index()]
                        .predicate()
                        .static_expr()
                        .is_some()
                        && program.symbols()[id.index()].demanded_expr().is_none()
                    {
                        static_symbols.push(SymbolColumn {
                            id: runtime_symbols[id.index()],
                            column: ResolvedBoolColumn::new_validated(index),
                        });
                    }
                }
                InternalSlotOwner::ManagedAggregate(_) => managed.push(column),
                InternalSlotOwner::StaticExtraction(_) => extractions.push(column),
            }
        }
        Ok(Self {
            runtime_symbols,
            static_symbols,
            managed,
            static_extractions: extractions,
        })
    }

    fn runtime_symbol(&self, id: LogicalSymbolId) -> SymbolId {
        self.runtime_symbols[id.index()]
    }

    fn bind_after_match_skip(
        &self,
        program: &LogicalMatchProgram,
    ) -> Result<ResolvedAfterMatchSkip> {
        ResolvedAfterMatchSkip::try_new(
            program.after_skip(),
            program
                .after_skip_target()
                .map(|id| self.runtime_symbol(id)),
        )
    }
}

fn validate_slot_type(
    requirement: &InternalSlotRequirement,
    name: &str,
    data_type: &DataType,
) -> Result<()> {
    let owner = requirement.owner();
    if data_type != requirement.data_type() {
        return plan_err!(
            "MATCH_RECOGNIZE matcher input slot {owner:?} ('{name}') has type {data_type}, expected {}",
            requirement.data_type()
        );
    }
    Ok(())
}

fn validate_slot_nullability(
    requirement: &InternalSlotRequirement,
    name: &str,
    nullable: bool,
) -> Result<()> {
    let owner = requirement.owner();
    // Physical expressions may refine or conservatively widen logical
    // nullability. Managed slots must still accept runtime NULL aggregate values.
    if matches!(owner, InternalSlotOwner::ManagedAggregate(_))
        && nullable != requirement.nullable()
    {
        return plan_err!(
            "MATCH_RECOGNIZE matcher input slot {owner:?} ('{name}') has nullable={nullable}, expected {}",
            requirement.nullable()
        );
    }
    Ok(())
}

fn build_aggregate_programs(
    planner: &dyn PhysicalPlanner,
    routed_aggregates: &[RoutedAggregate],
    bindings: &MatcherInputBindings,
    logical_schema: &DFSchema,
    input_schema: &Schema,
    session_state: &dyn Session,
    planning_ctx: &PhysicalPlanningContext,
) -> Result<Vec<AggregateProgram>> {
    let mut aggregate_programs = Vec::with_capacity(routed_aggregates.len());

    for routed in routed_aggregates {
        let agg = routed.logical();
        let func = agg.func();
        let physical_args = func
            .params
            .args
            .iter()
            .map(|expr| {
                planner.create_physical_expr(
                    expr,
                    logical_schema,
                    session_state,
                    planning_ctx,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let physical_order_bys = func
            .params
            .order_by
            .iter()
            .map(|sort_expr| {
                let physical_expr = planner.create_physical_expr(
                    &sort_expr.expr,
                    logical_schema,
                    session_state,
                    planning_ctx,
                )?;
                Ok(PhysicalSortExpr {
                    expr: physical_expr,
                    options: SortOptions {
                        descending: !sort_expr.asc,
                        nulls_first: sort_expr.nulls_first,
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let ignore_nulls = matches!(
            func.params.null_treatment,
            Some(datafusion::logical_expr::expr::NullTreatment::IgnoreNulls)
        );

        let agg_expr = AggregateExprBuilder::new(func.func.clone(), physical_args)
            .schema(Arc::new(input_schema.clone()))
            .alias(agg.column_name())
            .order_by(physical_order_bys)
            .with_ignore_nulls(ignore_nulls)
            .with_distinct(func.params.distinct)
            .build()
            .map(Arc::new)?;

        // Like Deferred, managed accumulators consume rows in matcher arrival
        // order and cannot satisfy an aggregate's presorted-input requirement.
        if agg_expr.order_sensitivity().hard_requires() {
            return plan_err!(
                "MATCH_RECOGNIZE managed aggregate '{}' cannot apply ORDER BY \
                 because its accumulator requires presorted input",
                agg_expr.fun().name()
            );
        }

        aggregate_programs.push(AggregateProgram::try_new(
            routed.id(),
            agg_expr,
            Expr::AggregateFunction(func.clone()).to_string(),
            routed.backend(),
            routed.accumulator_input_mode(),
            routed.counts_every_row(),
            bindings.managed[routed.id().index()],
            routed.owner().map(|owner| bindings.runtime_symbol(owner)),
            input_schema,
        )?);
    }

    Ok(aggregate_programs)
}

fn build_symbol_programs(
    planner: &dyn PhysicalPlanner,
    routed: &RoutedMatchProgram,
    bindings: &MatcherInputBindings,
    logical_schema: &DFSchema,
    session_state: &dyn Session,
    planning_ctx: &PhysicalPlanningContext,
) -> Result<SymbolProgramTable> {
    let history_dependencies = routed
        .deferred()
        .map(DeferredProgramSpec::predicate_history_dependencies)
        .transpose()?
        .unwrap_or_else(|| vec![vec![]; routed.symbols().len()]);
    let programs = routed
        .symbols()
        .iter()
        .map(|symbol| {
            // Inspect specifications only: volatile operations must stay dormant
            // until their symbol is demanded, but already distinguish candidates.
            let has_volatile_operations = routed.deferred().is_some_and(|deferred| {
                deferred.predicates()[symbol.id().index()]
                    .as_ref()
                    .is_some_and(|predicate| {
                        predicate.expr().is_volatile()
                            || predicate.operation_indices().iter().any(|&index| {
                                deferred.operations()[index].expr().is_volatile()
                            })
                    })
            });
            let mut history = crate::execution::deferred::DeferredHistoryProjection {
                has_volatile_operations,
                ..Default::default()
            };
            for owner in &history_dependencies[symbol.id().index()] {
                match owner {
                    DeferredHistorySlotOwner::Classifier(symbol) => {
                        history
                            .symbols
                            .insert(bindings.runtime_symbol(*symbol).index());
                    }
                    DeferredHistorySlotOwner::Metadata(
                        MatchMetadataColumn::Classifier,
                    ) => history.all_labels = true,
                    DeferredHistorySlotOwner::Metadata(MatchMetadataColumn::Excluded) => {
                        history.exclusions = true
                    }
                    _ => {}
                }
            }
            let binder = PhysicalPredicateBinder {
                planner,
                schema: logical_schema,
                state: session_state,
                planning_ctx,
                symbol_id: symbol.id(),
            };
            let local_predicate = symbol
                .evaluator()
                .local_predicate()
                .map(|predicate| binder.bind(predicate))
                .transpose()?;
            let hybrid_guard = symbol
                .evaluator()
                .hybrid_guard()
                .map(|guard| binder.bind_guard(guard))
                .transpose()?;
            let predicate = match symbol.predicate_outcome() {
                crate::planning::RoutedPredicate::Direct(plan) => Some(plan.clone()),
                _ => None,
            };
            Ok(UserSymbolProgram::try_new(
                bindings.runtime_symbol(symbol.id()),
                symbol.mode(),
                local_predicate,
                hybrid_guard,
                symbol.register_writers().to_vec(),
                predicate,
            )?
            .with_deferred_history(history))
        })
        .collect::<Result<_>>()?;
    SymbolProgramTable::try_new(programs, routed.register_layout().clone())
}

fn build_static_extractions(
    mr: &MatchRecognize,
    bindings: &MatcherInputBindings,
    schema: &Schema,
    symbol_programs: &SymbolProgramTable,
) -> Result<(Vec<ResolvedStaticExtraction>, ResolvedVmStaticInputs)> {
    let mut resolved = Vec::new();
    let mut predicates = Vec::new();
    let mut scalars = Vec::new();
    let (required_predicates, required_scalars) =
        symbol_programs.required_static_input_prefixes();
    let mut predicate_ordinal = 0;
    let mut scalar_ordinal = 0;
    for extraction in mr.program().static_extractions() {
        let input = bindings.static_extractions[extraction.id().index()];
        let kind = match extraction.kind() {
            crate::planning::logical::ExtractionKind::BooleanAnd => {
                StaticPredicateKind::BooleanAnd
            }
            crate::planning::logical::ExtractionKind::BooleanOr => {
                StaticPredicateKind::BooleanOr
            }
            crate::planning::logical::ExtractionKind::Scalar => {
                if scalar_ordinal < required_scalars {
                    // Physical-only scalars still own an ordinal. Only a predicate
                    // that reads this slot needs a supported column binding.
                    scalars.push(ScalarColumnBinding::try_from_data_type(
                        input,
                        schema.field(input.index()).data_type(),
                    ));
                }
                scalar_ordinal += 1;
                continue;
            }
        };
        let column = ResolvedBoolColumn::new_validated(input.index());
        if predicate_ordinal < required_predicates {
            predicates.push(column);
        }
        predicate_ordinal += 1;
        let expr_display = extraction.expr().clone().unalias().to_string();
        for &logical_id in extraction.symbols() {
            resolved.push(ResolvedStaticExtraction {
                symbol_id: bindings.runtime_symbol(logical_id),
                column,
                kind,
                expr_display: expr_display.clone(),
            });
        }
    }
    Ok((
        resolved,
        ResolvedVmStaticInputs::try_new_for_selected_predicates(
            predicates,
            scalars,
            required_predicates,
            required_scalars,
        )?,
    ))
}

fn normalized_symbol_pair(lhs: &str, rhs: &str) -> (String, String) {
    let lhs = lhs.to_ascii_lowercase();
    let rhs = rhs.to_ascii_lowercase();
    if lhs <= rhs { (lhs, rhs) } else { (rhs, lhs) }
}

fn unwrap_static_membership(expr: Expr) -> Expr {
    match expr {
        Expr::IsTrue(inner) => *inner,
        Expr::BinaryExpr(binary)
            if binary.op == Operator::IsNotDistinctFrom
                && matches!(
                    binary.right.as_ref(),
                    Expr::Literal(
                        datafusion::common::ScalarValue::Boolean(Some(true)),
                        _
                    )
                ) =>
        {
            *binary.left
        }
        other => other,
    }
}

/// Resolve materialized guard expressions through stacked `LogicalPlan::Projection`
/// layers so column-pruned or CSE-split projections still validate against their
/// underlying input schema.
fn compose_projection_guards(
    mut base: &LogicalPlan,
    mut guards: Vec<NamedExpr>,
) -> (&DFSchemaRef, Vec<NamedExpr>) {
    const MAX_LAYERS: usize = 4;
    for _ in 0..MAX_LAYERS {
        let LogicalPlan::Projection(child) = base else {
            break;
        };
        let child_schema = &child.schema;
        let mut next = Vec::with_capacity(guards.len());
        let mut ok = true;
        for guard in &guards {
            let rewritten = guard.expr.clone().transform_up(|node| {
                let Expr::Column(column) = &node else {
                    return Ok(Transformed::no(node));
                };
                let Some(index) = child_schema.maybe_index_of_column(column) else {
                    return plan_err!("column missing from child projection");
                };
                let replacement = child.expr[index].clone().unalias();
                if replacement.is_volatile() {
                    return plan_err!("skip volatile projection inlining");
                }
                Ok(Transformed::yes(replacement))
            });
            match rewritten {
                Ok(transformed) => next.push(NamedExpr {
                    name: guard.name.clone(),
                    expr: transformed.data,
                }),
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            break;
        }
        guards = next;
        base = child.input.as_ref();
    }
    (base.schema(), guards)
}

/// Retain only symbol relationships that cannot suppress candidate errors or
/// volatile calls.
///
/// When candidate evaluation cannot be skipped globally, implication proofs are
/// dropped and disjoint pairs survive only when both sides are precomputed
/// static symbols or when their precomputed static / materialized `BooleanAnd`
/// guard expressions themselves prove disjointness.
fn physical_symbol_relationships(
    mr: &MatchRecognize,
    bindings: &MatcherInputBindings,
    physical_schema: &Schema,
    static_extractions: &[ResolvedStaticExtraction],
    can_skip: bool,
    options: &ConfigOptions,
) -> SymbolRelationships {
    let source = mr.program().symbol_relationships();
    if can_skip {
        return source.clone();
    }
    if source.disjoint.is_empty() {
        return SymbolRelationships::default();
    }
    let find_symbol = |name: &str| {
        mr.program()
            .symbols()
            .iter()
            .find(|symbol| symbol.name().eq_ignore_ascii_case(name))
    };
    let is_precomputed_static = |symbol: &LogicalSymbol| {
        matches!(symbol.predicate(), LogicalSymbolPredicate::Static { .. })
            && symbol.demanded_expr().is_none()
    };

    let mut symbols_needing_proof = HashSet::new();
    for (lhs, rhs) in &source.disjoint {
        let (Some(lhs_sym), Some(rhs_sym)) = (find_symbol(lhs), find_symbol(rhs)) else {
            continue;
        };
        if !(is_precomputed_static(lhs_sym) && is_precomputed_static(rhs_sym)) {
            symbols_needing_proof.insert(lhs_sym.id());
            symbols_needing_proof.insert(rhs_sym.id());
        }
    }

    let proved_disjoint: HashSet<(String, String)> = if symbols_needing_proof.len() >= 2 {
        let projection = match mr.input() {
            LogicalPlan::Projection(projection) => Some(projection),
            _ => None,
        };
        // `bindings` and `static_extractions` index the compact physical input
        // schema (which strips placeholder metadata columns), so map back to
        // the logical `Projection` expression by unique field name.
        let projection_expr = |projection: &datafusion::logical_expr::Projection,
                               physical_index: usize|
         -> Option<Expr> {
            let name = physical_schema.fields().get(physical_index)?.name();
            let mut found = None;
            for (idx, field) in projection.schema.fields().iter().enumerate() {
                if field.name() == name {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(idx);
                }
            }
            projection
                .expr
                .get(found?)
                .map(|expr| expr.clone().unalias())
        };
        let guard_expr = |symbol: &LogicalSymbol| -> Option<Expr> {
            let runtime_id = bindings.runtime_symbol(symbol.id());
            match symbol.predicate() {
                LogicalSymbolPredicate::Static { expr } => {
                    if symbol.demanded_expr().is_some() {
                        return None;
                    }
                    if let Some(projection) = projection {
                        let slot = bindings
                            .static_symbols
                            .iter()
                            .find(|column| column.id == runtime_id)?;
                        projection_expr(projection, slot.column.index())
                    } else {
                        Some(expr.clone())
                    }
                }
                LogicalSymbolPredicate::MatchAware(_) => {
                    if let Some(projection) = projection {
                        static_extractions
                            .iter()
                            .filter(|extraction| {
                                extraction.symbol_id == runtime_id
                                    && extraction.kind == StaticPredicateKind::BooleanAnd
                            })
                            .map(|extraction| {
                                projection_expr(projection, extraction.column.index())
                            })
                            .collect::<Option<Vec<_>>>()?
                            .into_iter()
                            .reduce(Expr::and)
                    } else {
                        let has_resolved = static_extractions.iter().any(|extraction| {
                            extraction.symbol_id == runtime_id
                                && extraction.kind == StaticPredicateKind::BooleanAnd
                        });
                        if !has_resolved {
                            return None;
                        }
                        mr.program()
                            .static_extractions()
                            .iter()
                            .filter(|extraction| {
                                extraction.kind()
                                    == crate::planning::logical::ExtractionKind::BooleanAnd
                                    && extraction.symbols().contains(&symbol.id())
                            })
                            .map(|extraction| extraction.expr().clone())
                            .reduce(Expr::and)
                    }
                }
            }
        };
        let guards: Vec<NamedExpr> = mr
            .program()
            .symbols()
            .iter()
            .filter(|symbol| symbols_needing_proof.contains(&symbol.id()))
            .filter_map(|symbol| {
                Some(NamedExpr {
                    name: symbol.name().to_owned(),
                    expr: guard_expr(symbol)?,
                })
            })
            .collect();
        if guards.len() >= 2 {
            let (schema, mut guards) = if let Some(projection) = projection {
                compose_projection_guards(projection.input.as_ref(), guards)
            } else {
                (mr.input().schema(), guards)
            };
            for guard in &mut guards {
                if find_symbol(&guard.name).is_some_and(is_precomputed_static) {
                    guard.expr = unwrap_static_membership(guard.expr.clone());
                }
            }
            crate::planning::symbol_relationships::analyze_all_symbol_relationships(
                &guards, schema, options,
            )
            .disjoint
            .into_iter()
            .map(|(a, b)| normalized_symbol_pair(&a, &b))
            .collect()
        } else {
            HashSet::new()
        }
    } else {
        HashSet::new()
    };

    SymbolRelationships {
        disjoint: source
            .disjoint
            .iter()
            .filter(|(lhs, rhs)| {
                let (Some(lhs_sym), Some(rhs_sym)) = (find_symbol(lhs), find_symbol(rhs))
                else {
                    return false;
                };
                (is_precomputed_static(lhs_sym) && is_precomputed_static(rhs_sym))
                    || proved_disjoint.contains(&normalized_symbol_pair(lhs, rhs))
            })
            .cloned()
            .collect(),
        implies: Vec::new(),
    }
}

/// Shared planning context for the logical program and its compact physical input.
/// Statistics refer to the original child; derived fields are only computed at runtime.
pub(in crate::execution) struct PhysicalMatchBinder<'a> {
    planner: &'a dyn PhysicalPlanner,
    session_state: &'a dyn Session,
    planning_ctx: &'a PhysicalPlanningContext,
    config: &'a MatchRecognizeConfig,
    pattern: Option<crate::execution::physical::exec::PreparedPattern>,
    relationships: Option<SymbolRelationships>,
}

impl<'a> PhysicalMatchBinder<'a> {
    pub(in crate::execution) fn new(
        planner: &'a dyn PhysicalPlanner,
        session_state: &'a dyn Session,
        planning_ctx: &'a PhysicalPlanningContext,
        config: &'a MatchRecognizeConfig,
    ) -> Self {
        Self {
            planner,
            session_state,
            planning_ctx,
            config,
            pattern: None,
            relationships: None,
        }
    }

    pub(in crate::execution) fn bind(
        &mut self,
        mr: &MatchRecognize,
        physical_inputs: &[Arc<dyn ExecutionPlan>],
    ) -> Result<BoundMatchPlan> {
        let planner = self.planner;
        let session_state = self.session_state;
        let planning_ctx = self.planning_ctx;
        let config = self.config;
        let routed = compile_match_program(
            mr.program(),
            mr.input().schema().as_ref(),
            MatchCompilerOptions::new(
                config.diagnostics.disable_register_aggregate_backend,
            ),
        )?;
        let [input_with_symbols] = physical_inputs else {
            return internal_err!(
                "MATCH_RECOGNIZE physical planning requires exactly one input, got {}",
                physical_inputs.len()
            );
        };
        let partition_by =
            MatchPlanLayout::bind_partition_by(planner, mr, session_state, planning_ctx)?;
        let order_by = LexOrdering::new(MatchPlanLayout::bind_order_by(
            planner,
            mr,
            session_state,
            planning_ctx,
        )?);
        let physical_schema = input_with_symbols.schema();
        let bindings = MatcherInputBindings::bind(mr, &physical_schema)?;
        let logical_schema = mr.input().schema().as_ref();
        let symbols = mr
            .program()
            .symbol_names()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let aggregate_programs = build_aggregate_programs(
            planner,
            routed.aggregates(),
            &bindings,
            logical_schema,
            &physical_schema,
            session_state,
            planning_ctx,
        )?;
        let symbol_programs = build_symbol_programs(
            planner,
            &routed,
            &bindings,
            logical_schema,
            session_state,
            planning_ctx,
        )?;
        let (static_extractions, vm_static_inputs) =
            build_static_extractions(mr, &bindings, &physical_schema, &symbol_programs)?;
        let max_define_lookahead_rows = routed.deferred().map_or(
            NavigationOffset::ZERO,
            DeferredProgramSpec::max_lookahead_rows,
        );
        let has_deferred_history_operations = routed
            .deferred()
            .is_some_and(DeferredProgramSpec::has_history_operations);
        let can_skip = mr.program().can_skip_candidate_evaluation(logical_schema);
        // Reuse the original physical relationships whenever `self.pattern` is
        // already cached (for example during `virtual_input::compact` rebinding,
        // where `mr.input()` is replaced by a schema-only `EmptyRelation`).
        let relationships = if let Some(relationships) = &self.relationships {
            relationships.clone()
        } else {
            let computed = physical_symbol_relationships(
                mr,
                &bindings,
                &physical_schema,
                &static_extractions,
                can_skip,
                session_state.config_options(),
            );
            self.relationships.insert(computed).clone()
        };
        let prepared_pattern = if let Some(pattern) = &self.pattern {
            pattern
        } else {
            let symbol_status =
                if can_skip && !config.diagnostics.disable_statistics_absence_pruning {
                    exact_static_symbol_absence(
                        mr.program(),
                        logical_schema,
                        input_with_symbols,
                        session_state.statistics_registry(),
                    )
                } else {
                    HashMap::new()
                };
            // Row-predicate implication cannot erase a label used by a later DEFINE
            // or skip a symbol whose candidate evaluation cannot be discarded.
            let implies_symbols = if can_skip
                && routed
                    .symbols()
                    .iter()
                    .all(|symbol| symbol.mode() == SymbolEvalMode::Static)
            {
                relationships.implies.as_slice()
            } else {
                &[]
            };
            let factored = (can_skip
                && routed
                    .symbols()
                    .iter()
                    .all(|s| s.mode() == SymbolEvalMode::Static))
            .then(|| {
                match crate::nfa::PatternOptimizer::new(&HashMap::new())
                    .optimize(mr.program().pattern())
                {
                    crate::core::NormalizedPattern::Ast(pattern) => {
                        super::super::fixed_prefixes::factor(
                            pattern,
                            &relationships.disjoint,
                        )
                    }
                    _ => mr.program().pattern().clone(),
                }
            });
            let fresh = prepare_pattern(PatternPreparationInput {
                pattern: factored.as_ref().unwrap_or(mr.program().pattern()),
                symbols: &symbols,
                disjoint_symbols: &relationships.disjoint,
                implies_symbols,
                symbol_status: &symbol_status,
                pattern_compile_limits: config.limits.pattern_compile_limits(),
            })?;
            self.pattern.insert(fresh)
        };
        validate_compiled_symbol_alignment(
            mr.program(),
            &bindings.runtime_symbols,
            &prepared_pattern.compiled_automaton,
        )?;
        let deferred_evaluator_factory = match routed.deferred() {
            Some(spec) => Some(Arc::new(DeferredEvaluatorFactory::try_from_spec(
                spec,
                planner,
                session_state,
                planning_ctx,
                &input_with_symbols.schema(),
                &bindings.runtime_symbols,
                prepared_pattern.compiled_automaton.id_to_symbol(),
            )?)),
            None => None,
        };
        let output = build_executable_output_plan(
            mr,
            &bindings.runtime_symbols,
            input_with_symbols.schema().as_ref(),
            prepared_pattern.compiled_automaton.as_ref(),
            |summary| {
                routed.aggregates().iter().find_map(|aggregate| {
                    let managed = aggregate.logical();
                    let symbol = managed
                        .symbol()
                        .map(|id| mr.program().symbols()[id.index()].name());
                    (aggregate.backend()
                        == crate::planning::ManagedAggregateBackend::Registers
                        && summary.matches_managed_reduction(managed.func(), symbol, mr))
                    .then_some(managed.id().index())
                })
            },
        )?;

        let after_match_skip = bindings.bind_after_match_skip(mr.program())?;
        let symbol_execution_paths = routed
            .symbols()
            .iter()
            .map(|symbol| {
                let mut path = symbol.mode().to_string();
                if let Some(tag) = symbol_programs.predicate_route_tag(
                    bindings.runtime_symbol(symbol.id()),
                    symbol.predicate_outcome(),
                ) {
                    path.push('{');
                    path.push_str(tag);
                    path.push('}');
                }
                path
            })
            .collect();
        let input_schema = input_with_symbols.schema();
        let display_pattern = prepared_pattern.display_pattern.clone();
        let normalized_pattern = prepared_pattern.normalized_pattern.clone();
        let compiled_automaton = Arc::clone(&prepared_pattern.compiled_automaton);
        let symbol_columns = bindings.static_symbols;
        let required = compiled_automaton.required_symbols_mask();
        let can_prune = required != 0 && can_skip;
        let pre_sort_filter = if can_prune {
            let necessary = |id: SymbolId| {
                required & 1_u64.checked_shl((id.index() - 1) as u32).unwrap_or(0) != 0
            };
            let static_columns = symbol_columns
                .iter()
                .filter(|s| necessary(s.id))
                .map(|s| s.column.index());
            // A successful required symbol implies every leading AND precheck.
            // OR prechecks only prove success and cannot prove absence.
            let conjuncts = static_extractions
                .iter()
                .filter(|s| {
                    s.kind == StaticPredicateKind::BooleanAnd && necessary(s.symbol_id)
                })
                .map(|s| s.column.index());
            datafusion_hash_grouped_order::BooleanColumnsMaskFilter::try_new(
                static_columns.chain(conjuncts),
            )
            .ok()
            .map(|filter| {
                Arc::new(filter)
                    as Arc<dyn datafusion_hash_grouped_order::PartitionMaskExtractor>
            })
        } else {
            None
        };
        let mut matcher = ExecutableMatchProgram::try_new(ExecutableMatchProgramInput {
            input_schema,
            normalized_pattern,
            max_define_lookahead_rows,
            has_deferred_history_operations,
            symbols: ExecutableSymbolProgramInput {
                automaton: compiled_automaton,
                relationships,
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
        matcher.can_skip_candidate_evaluation = can_skip;
        matcher.pre_sort_filter = pre_sort_filter;
        let display = MatchPlanDisplay::new(
            display_pattern,
            symbols,
            symbol_execution_paths,
            &matcher,
        );
        let program = Arc::new(matcher);
        let layout = MatchPlanLayout::try_new(
            Arc::clone(input_with_symbols),
            partition_by,
            order_by,
            program.as_ref(),
        )?;
        Ok(BoundMatchPlan::from_checked_parts(layout, program, display))
    }
}

fn bind_classifier_ids_for_spec(
    spec: &MatchRecognizeOutputSpec,
    program: &LogicalMatchProgram,
    runtime_symbols: &[SymbolId],
) -> Result<Arc<[SymbolId]>> {
    spec.classifier_bitset_symbols()
        .iter()
        .map(|name| {
            program
                .symbols()
                .iter()
                .find(|symbol| symbol.name() == name)
                .map(|symbol| runtime_symbols[symbol.id().index()])
                .ok_or_else(|| {
                    DataFusionError::Internal(format!(
                        "MATCH_RECOGNIZE output row stream references unknown symbol '{name}'"
                    ))
                })
        })
        .collect::<Result<Vec<_>>>()
        .map(Arc::from)
}

fn build_executable_output_plan(
    mr: &MatchRecognize,
    runtime_symbols: &[SymbolId],
    physical_input_schema: &Schema,
    automaton: &crate::nfa::CompiledAutomaton,
    winning_register: impl Fn(&LogicalSelectedMatchSummary) -> Option<usize>,
) -> Result<Arc<ExecutableOutputPlan>> {
    let output = mr.program().output();
    let classifier_ids =
        bind_classifier_ids_for_spec(output.spec(), mr.program(), runtime_symbols)?;
    match output {
        LogicalMatchOutput::Rows {
            rows_per_match,
            spec,
        } => ExecutableOutputPlan::try_rows(
            physical_input_schema,
            spec.clone(),
            classifier_ids,
            rows_per_match.clone(),
            automaton,
        ),
        LogicalMatchOutput::SelectedSummaries {
            spec,
            input_spec,
            summaries,
        } => {
            let logical_row_schema = input_spec.build_df_schema(mr.input().schema())?;
            let unprepared_float_keys = mr.bound_source().is_none()
                && mr.program().has_float_partition_keys(mr.input().schema())?;
            let direct = summaries
                .iter()
                .map(|summary| {
                    let path = summary.selected_path_summary();
                    let reduction = summary.selected_reduction(&logical_row_schema);
                    let classifier = match (path.as_ref(), reduction.as_ref()) {
                        (Some(path), _) => path.classifier,
                        (_, Some(reduction)) => reduction.classifier,
                        _ => return None,
                    };
                    let symbol_id = match classifier {
                        None => None,
                        Some(name) => {
                            Some(mr.program().symbols().iter().find_map(|symbol| {
                                (classifier_bits_col_name(symbol.name()) == name)
                                    .then(|| runtime_symbols[symbol.id().index()])
                            })?)
                        }
                    };
                    let field = summary.field().clone();
                    let input_index = |column| {
                        if unprepared_float_keys {
                            return None;
                        }
                        let index = logical_row_schema.maybe_index_of_column(column)?;
                        input_spec.passthrough_input_indices().get(index).copied()
                    };
                    if let Some(reduction) = reduction {
                        let index = input_index(reduction.column)?;
                        let input_field = physical_input_schema.fields().get(index)?;
                        let managed_aggregate = winning_register(summary);
                        // Reuse a count already computed by DEFINE. Otherwise a
                        // required primitive needs only the winner's symbol count.
                        if reduction.op == SelectedReductionOp::Count
                            && managed_aggregate.is_none()
                            && !input_field.is_nullable()
                            && reduction.op.accepts(
                                input_field.data_type(),
                                field.arrow_field().data_type(),
                            )
                        {
                            return Some(ExecutableDirectCountSummary::new(
                                field, symbol_id,
                            ));
                        }
                        let reduction = ExecutableReduction {
                            op: reduction.op,
                            input_column: index,
                            input_type: input_field.data_type().clone(),
                            output_type: field.arrow_field().data_type().clone(),
                            managed_aggregate,
                        };
                        Some(ExecutableDirectCountSummary::new_reduction(
                            field, symbol_id, reduction,
                        ))
                    } else {
                        let path = path?;
                        if let Some(endpoint) = path.metadata {
                            Some(ExecutableDirectCountSummary::new_metadata(
                                field, symbol_id, endpoint,
                            ))
                        } else if let Some(edge) = path.edge {
                            Some(ExecutableDirectCountSummary::new_edge_spec(
                                field,
                                symbol_id,
                                ExecutableEdge {
                                    input_column: input_index(edge.column)?,
                                    last: edge.last,
                                    logical_offset: edge.logical_offset,
                                    physical_shift: edge.physical_shift,
                                    default_value: edge.default_value,
                                },
                            ))
                        } else {
                            Some(ExecutableDirectCountSummary::new(field, symbol_id))
                        }
                    }
                })
                .collect::<Option<Vec<_>>>();
            let summaries = direct.ok_or_else(|| {
                datafusion::common::internal_datafusion_err!(
                    "MATCH_RECOGNIZE aggregate summary reached the native endpoint binder"
                )
            })?;
            ExecutableOutputPlan::try_direct_counts(
                physical_input_schema,
                spec.clone(),
                classifier_ids,
                summaries,
                automaton,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{AfterMatchSkip, AggregateId, Pattern, RowsPerMatch, Symbol};
    use crate::planning::logical::{
        ExtractionKind, LogicalManagedAggregate, LogicalMatchProgramInput,
        LogicalSymbolInput, StaticExtractionInput,
    };
    use crate::planning::{AccumulatorInputMode, ManagedAggregateBackend};
    use datafusion::arrow::array::{Array, Int64Array};
    use datafusion::arrow::datatypes::Field;
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::{
        col, expr::AggregateFunction, expr::NullTreatment, lit,
    };
    use datafusion::physical_planner::DefaultPhysicalPlanner;
    use datafusion::prelude::SessionContext;

    #[test]
    fn slot_nullability_can_change_except_for_managed_aggregates() -> Result<()> {
        let predicate = col("x").gt(lit(0_i64));
        let program = LogicalMatchProgram::try_new(LogicalMatchProgramInput {
            partition_by: vec![],
            order_by: vec![],
            after_skip: AfterMatchSkip::PastLastRow,
            pattern: Pattern::Symbol(Symbol::Named("A".into())),
            symbols: vec![LogicalSymbolInput::static_("A", predicate.clone())],
            match_aware: crate::planning::ExecutableMatchProgramInput::new(
                vec![StaticExtractionInput::new(
                    predicate,
                    ExtractionKind::BooleanAnd,
                    vec!["A".into()],
                )],
                vec![],
            ),
            output: LogicalMatchOutput::rows(
                RowsPerMatch::OneRow,
                MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
            ),
            symbol_relationships: SymbolRelationships::default(),
        })?;
        for owner in [
            InternalSlotOwner::SymbolResult(program.symbols()[0].id()),
            InternalSlotOwner::StaticExtraction(program.static_extractions()[0].id()),
            InternalSlotOwner::ManagedAggregate(AggregateId::try_new(0, 1).unwrap()),
        ] {
            for logical_nullable in [false, true] {
                let requirement = InternalSlotRequirement::new(
                    owner,
                    DataType::Boolean,
                    logical_nullable,
                );
                for physical_nullable in [false, true] {
                    let result = validate_slot_nullability(
                        &requirement,
                        "slot",
                        physical_nullable,
                    );
                    let guarded = matches!(owner, InternalSlotOwner::ManagedAggregate(_));
                    assert_eq!(
                        result.is_err(),
                        guarded && logical_nullable != physical_nullable,
                        "{owner:?}: logical={logical_nullable}, physical={physical_nullable}",
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn aggregate_program_uses_physical_input_nullability() -> Result<()> {
        let list_type =
            DataType::List(Arc::new(Field::new_list_field(DataType::Int64, true)));
        let aggregate_field = Field::new("aggregate", list_type, true);
        // Physical projection widened the input. ARRAY_AGG must see that change
        // when deciding whether IGNORE NULLS needs to filter its input.
        let logical_schema = DFSchema::try_from(Schema::new(vec![
            Field::new("x", DataType::Int64, false),
            aggregate_field.clone(),
        ]))?;
        let input_schema = Schema::new(vec![
            Field::new("x", DataType::Int64, true),
            aggregate_field,
        ]);
        let function = AggregateFunction::new_udf(
            datafusion::functions_aggregate::array_agg::array_agg_udaf(),
            vec![col("x")],
            false,
            None,
            vec![],
            Some(NullTreatment::IgnoreNulls),
        );
        let routed = RoutedAggregate::new(
            LogicalManagedAggregate::for_test(0, function, None),
            ManagedAggregateBackend::Accumulator,
            AccumulatorInputMode::Batch,
            false,
        );
        let bindings = MatcherInputBindings {
            runtime_symbols: vec![],
            static_symbols: vec![],
            managed: vec![ResolvedInputColumn::new_validated(1)],
            static_extractions: vec![],
        };
        let programs = build_aggregate_programs(
            &DefaultPhysicalPlanner::default(),
            &[routed],
            &bindings,
            &logical_schema,
            &input_schema,
            &SessionContext::new().state(),
            &PhysicalPlanningContext::default(),
        )?;
        let mut accumulator = programs[0].expression().create_accumulator()?;
        accumulator.update_batch(&[Arc::new(Int64Array::from(vec![
            Some(1),
            None,
            Some(2),
        ]))])?;
        let ScalarValue::List(result) = accumulator.evaluate()? else {
            panic!("ARRAY_AGG must produce a list");
        };
        let expected = Int64Array::from(vec![1, 2]);
        assert_eq!(result.value(0).as_ref(), &expected as &dyn Array);
        Ok(())
    }

    #[test]
    fn physical_symbol_relationships_requires_precomputed_guard_disjointness_when_not_skippable()
    -> Result<()> {
        use crate::core::{static_predicate_and_col_name, symbol_col_name};
        use datafusion::logical_expr::LogicalPlanBuilder;

        let input = LogicalPlanBuilder::values(vec![vec![lit(1_i64), lit(1_i64)]])?
            .project(vec![
                col("column1").alias("x"),
                col("column2").alias("z"),
                col("column2").alias("unused_pad"),
                col("column1")
                    .gt(lit(0_i64))
                    .alias(static_predicate_and_col_name(0)),
                col("column1")
                    .lt(lit(0_i64))
                    .alias(static_predicate_and_col_name(1)),
                col("column1").gt(lit(0_i64)).alias(symbol_col_name("S1")),
                col("column1").lt(lit(0_i64)).alias(symbol_col_name("S2")),
                lit(true).alias(symbol_col_name("D")),
            ])?
            .build()?;
        let sym = |name: &str| Pattern::Symbol(Symbol::Named(name.into()));
        let mr = MatchRecognize::try_new(
            input,
            LogicalMatchProgramInput {
                partition_by: vec![],
                order_by: vec![],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern: Pattern::Concat(vec![
                    sym("A"),
                    sym("B"),
                    sym("C"),
                    sym("S1"),
                    sym("S2"),
                    sym("D"),
                ]),
                symbols: vec![
                    LogicalSymbolInput::incremental(
                        "A",
                        col(static_predicate_and_col_name(0)),
                    ),
                    LogicalSymbolInput::incremental(
                        "B",
                        col(static_predicate_and_col_name(0)),
                    ),
                    LogicalSymbolInput::incremental(
                        "C",
                        col(static_predicate_and_col_name(1)),
                    ),
                    LogicalSymbolInput::static_("S1", col("x").gt(lit(0_i64))),
                    LogicalSymbolInput::static_("S2", col("x").lt(lit(0_i64))),
                    LogicalSymbolInput::demanded("D", col("x").lt(lit(0_i64))),
                ],
                match_aware: crate::planning::ExecutableMatchProgramInput::new(
                    vec![
                        StaticExtractionInput::new(
                            col("x").gt(lit(0_i64)),
                            ExtractionKind::BooleanAnd,
                            vec!["A".into(), "B".into()],
                        ),
                        StaticExtractionInput::new(
                            col("x").lt(lit(0_i64)),
                            ExtractionKind::BooleanAnd,
                            vec!["C".into()],
                        ),
                    ],
                    vec![],
                ),
                output: LogicalMatchOutput::rows(
                    RowsPerMatch::OneRow,
                    MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
                ),
                symbol_relationships: SymbolRelationships {
                    disjoint: vec![
                        ("A".into(), "B".into()),
                        ("A".into(), "C".into()),
                        ("S1".into(), "C".into()),
                        ("S1".into(), "B".into()),
                        ("S1".into(), "S2".into()),
                        ("S1".into(), "D".into()),
                    ],
                    implies: vec![("A".into(), "S1".into())],
                },
            },
        )?;
        // Mirror compact physical input by stripping an unused column so
        // physical and logical projection indices differ.
        let compact_fields: Vec<_> = mr
            .input()
            .schema()
            .as_arrow()
            .fields()
            .iter()
            .filter(|field| field.name() != "unused_pad")
            .cloned()
            .collect();
        let physical_schema = Schema::new(compact_fields);
        let bindings = MatcherInputBindings::bind(&mr, &physical_schema)?;
        let mut resolved = Vec::new();
        for extraction in mr.program().static_extractions() {
            let column = ResolvedBoolColumn::new_validated(
                bindings.static_extractions[extraction.id().index()].index(),
            );
            for &logical_id in extraction.symbols() {
                resolved.push(ResolvedStaticExtraction {
                    symbol_id: bindings.runtime_symbol(logical_id),
                    column,
                    kind: StaticPredicateKind::BooleanAnd,
                    expr_display: extraction.expr().to_string(),
                });
            }
        }

        let options = ConfigOptions::default();
        let restricted = physical_symbol_relationships(
            &mr,
            &bindings,
            &physical_schema,
            &resolved,
            false,
            &options,
        );
        assert!(restricted.implies.is_empty());
        assert_eq!(
            restricted.disjoint,
            vec![
                ("A".into(), "C".into()),
                ("S1".into(), "C".into()),
                ("S1".into(), "S2".into()),
            ]
        );

        let full = physical_symbol_relationships(
            &mr,
            &bindings,
            &physical_schema,
            &resolved,
            true,
            &options,
        );
        assert_eq!(&full, mr.program().symbol_relationships());
        Ok(())
    }
}
