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

//! Converts `MatchRecognize` logical nodes into physical operators.
//!
//! Other logical nodes are passed to DataFusion's default physical planner.

use crate::config::MatchRecognizeConfig;
use crate::execution::physical::exec::{MatchRecognizePatternExec, PlannedRuntimePolicy};
use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{Column, DataFusionError, Result};
use datafusion::execution::context::QueryPlanner;
use datafusion::logical_expr::{
    Aggregate, Expr, ExprSchemable, Extension, FetchType, Limit, LogicalPlan, Projection,
    SkipType, UserDefinedLogicalNodeCore, col, expr::physical_name,
    physical_planning_context::PhysicalPlanningContext,
};
use datafusion::physical_expr::aggregate::LoweredAggregateBuilder;
use datafusion::physical_expr::expressions::Column as PhysicalColumn;
use datafusion::physical_expr::projection::ProjectionExpr;
use datafusion::physical_plan::aggregates::{
    AggregateExec, AggregateMode, PhysicalGroupBy,
};
use datafusion::physical_plan::execution_plan::Boundedness;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};
use datafusion::physical_planner::{
    DefaultPhysicalPlanner, ExtensionPlanner, PhysicalPlanner,
};
use std::num::NonZeroUsize;

use crate::core::{
    EmptyMatchesMode, MatchMetadataColumn, MatchRecognizeOutputSpec, MatchSummaryField,
    RowsPerMatch,
};
use crate::planning::logical::{
    LogicalMatchOutput, LogicalSelectedMatchSummary, MatchRecognize, is_matched_expr,
    selected_row_filter_expr, valid_match_row_expr,
};
use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

pub(in crate::execution) mod bind;
use bind::PhysicalMatchBinder;

/// Query planner that recognizes `MatchRecognize` logical nodes.
///
/// This planner intercepts MATCH_RECOGNIZE nodes and converts them to
/// `MatchRecognizePatternExec` physical plans. All other nodes
/// are delegated to the default physical planner.
///
/// # Integration
///
/// Applications should integrate through the public `datafusion-match-recognize`
/// API crate. Installing only `MatchRecognizeQueryPlanner` omits function,
/// source-adapter and logical-optimizer registration. Use
/// `new_match_recognize_context()` for the complete installation.
pub struct MatchRecognizeQueryPlanner {
    /// Default planner, configured with the extension planner below.
    default_planner: DefaultPhysicalPlanner,
}

impl fmt::Debug for MatchRecognizeQueryPlanner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MatchRecognizeQueryPlanner").finish()
    }
}

impl MatchRecognizeQueryPlanner {
    /// Create a new MatchRecognizeQueryPlanner.
    pub fn new() -> Self {
        Self::with_extension_planners(Vec::new())
    }

    /// Create a planner that keeps the supplied physical extension planners.
    ///
    /// The supplied planners retain their order and are tried before the
    /// `MATCH_RECOGNIZE` extension planner.
    pub fn with_extension_planners(
        mut extension_planners: Vec<Arc<dyn ExtensionPlanner + Send + Sync>>,
    ) -> Self {
        extension_planners.push(match_recognize_extension_planner());
        let default_planner =
            DefaultPhysicalPlanner::with_extension_planners(extension_planners);

        Self { default_planner }
    }
}

impl Default for MatchRecognizeQueryPlanner {
    fn default() -> Self {
        Self::new()
    }
}

/// Handles physical construction of `MatchRecognize` extension nodes.
#[derive(Debug)]
struct MatchRecognizeExtensionPlanner;

/// Return the physical extension planner for `MATCH_RECOGNIZE` logical nodes.
///
/// The crate root exposes this through its manual integration API so a host
/// can add it to a query planner that already handles other extension nodes.
/// The host must also install this crate's functions and optimizer rules.
pub fn match_recognize_extension_planner() -> Arc<dyn ExtensionPlanner + Send + Sync> {
    Arc::new(MatchRecognizeExtensionPlanner)
}

#[async_trait]
impl ExtensionPlanner for MatchRecognizeExtensionPlanner {
    async fn plan_extension(
        &self,
        planner: &dyn PhysicalPlanner,
        node: &dyn datafusion::logical_expr::UserDefinedLogicalNode,
        _logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        session_state: &dyn Session,
        planning_ctx: &PhysicalPlanningContext,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        if let Some(window) = node
            .as_any()
            .downcast_ref::<super::running_window::MatchWindow>()
        {
            return super::running_window::plan(
                window,
                Arc::clone(&physical_inputs[0]),
                planner,
                session_state,
                planning_ctx,
            )
            .map(Some);
        }
        if let Some(matcher) = node.as_any().downcast_ref::<MatchRecognize>()
            && let Some(grouped) = matcher.grouped_output_plan()?
        {
            return plan_grouped_output(
                planner,
                &grouped,
                physical_inputs,
                session_state,
                planning_ctx,
            )
            .map(Some);
        }
        plan_match_recognize_extension(
            planner,
            node,
            physical_inputs,
            session_state,
            planning_ctx,
        )
    }
}

/// Directly plan the fallback `Projection(Aggregate(Projection*(rows)))`
/// subtree emitted by [`MatchRecognize::grouped_output_plan`] without
/// invoking `PhysicalPlanner::create_physical_plan` recursively.
///
/// Running a nested `create_physical_plan` would run physical optimizers
/// (including materialized-CTE scan binding) on a partial subtree before outer
/// CTEs or `LIMIT`s exist, and would drop `planning_ctx`.
fn plan_grouped_output(
    planner: &dyn PhysicalPlanner,
    plan: &LogicalPlan,
    physical_inputs: &[Arc<dyn ExecutionPlan>],
    session_state: &dyn Session,
    planning_ctx: &PhysicalPlanningContext,
) -> Result<Arc<dyn ExecutionPlan>> {
    match plan {
        LogicalPlan::Extension(ext) => plan_match_recognize_extension(
            planner,
            ext.node.as_ref(),
            physical_inputs,
            session_state,
            planning_ctx,
        )?
        .ok_or_else(|| {
            DataFusionError::Internal(
                "unexpected Extension node in grouped MATCH_RECOGNIZE output".into(),
            )
        }),
        LogicalPlan::Projection(projection) => {
            let input_exec = plan_grouped_output(
                planner,
                projection.input.as_ref(),
                physical_inputs,
                session_state,
                planning_ctx,
            )?;
            plan_grouped_projection(
                planner,
                projection,
                input_exec,
                session_state,
                planning_ctx,
            )
        }
        LogicalPlan::Aggregate(aggregate) => {
            let input_exec = plan_grouped_output(
                planner,
                aggregate.input.as_ref(),
                physical_inputs,
                session_state,
                planning_ctx,
            )?;
            plan_grouped_aggregate(
                planner,
                aggregate,
                input_exec,
                session_state,
                planning_ctx,
            )
        }
        other => Err(DataFusionError::Internal(format!(
            "unexpected logical node in grouped MATCH_RECOGNIZE output: {}",
            other.display()
        ))),
    }
}

fn plan_grouped_projection(
    planner: &dyn PhysicalPlanner,
    projection: &Projection,
    input_exec: Arc<dyn ExecutionPlan>,
    session_state: &dyn Session,
    planning_ctx: &PhysicalPlanningContext,
) -> Result<Arc<dyn ExecutionPlan>> {
    let input_logical_schema = projection.input.schema();
    let input_physical_schema = input_exec.schema();
    let proj_exprs = projection
        .expr
        .iter()
        .map(|e| {
            let alias = if let Expr::Column(column) = e
                && let Ok(idx) = input_logical_schema.index_of_column(column)
            {
                input_physical_schema.field(idx).name().to_string()
            } else {
                physical_name(e)?
            };
            let expr = planner.create_physical_expr(
                e,
                input_logical_schema,
                session_state,
                planning_ctx,
            )?;
            Ok(ProjectionExpr { expr, alias })
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(Arc::new(ProjectionExec::try_new_with_schema_metadata(
        proj_exprs,
        input_exec,
        projection.schema.as_arrow(),
    )?))
}

fn plan_grouped_aggregate(
    planner: &dyn PhysicalPlanner,
    aggregate: &Aggregate,
    input_exec: Arc<dyn ExecutionPlan>,
    session_state: &dyn Session,
    planning_ctx: &PhysicalPlanningContext,
) -> Result<Arc<dyn ExecutionPlan>> {
    let logical_input_schema = aggregate.input.schema();
    let physical_input_schema = input_exec.schema();
    let groups = PhysicalGroupBy::new_single(
        aggregate
            .group_expr
            .iter()
            .map(|e| {
                Ok((
                    planner.create_physical_expr(
                        e,
                        logical_input_schema,
                        session_state,
                        planning_ctx,
                    )?,
                    physical_name(e)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?,
    );

    let execution_props = session_state.execution_props();
    let mut aggregates = Vec::with_capacity(aggregate.aggr_expr.len());
    let mut filters = Vec::with_capacity(aggregate.aggr_expr.len());
    for e in &aggregate.aggr_expr {
        let lowered = LoweredAggregateBuilder::new(
            e,
            logical_input_schema,
            physical_input_schema.as_ref(),
            execution_props,
            planning_ctx,
        )
        .build()?;
        aggregates.push(lowered.aggregate);
        filters.push(lowered.filter);
    }

    let next_partition_mode = if !groups.is_empty()
        && session_state.config().target_partitions() > 1
        && session_state.config().repartition_aggregations()
    {
        AggregateMode::FinalPartitioned
    } else {
        AggregateMode::Final
    };
    let initial_aggr = Arc::new(AggregateExec::try_new(
        AggregateMode::Partial,
        groups,
        aggregates,
        filters.clone(),
        input_exec,
        Arc::clone(&physical_input_schema),
    )?);
    let updated_aggregates = initial_aggr.aggr_expr().to_vec();
    let final_grouping_set = initial_aggr.group_expr().as_final();

    Ok(Arc::new(AggregateExec::try_new(
        next_partition_mode,
        final_grouping_set,
        updated_aggregates,
        filters,
        initial_aggr,
        physical_input_schema,
    )?))
}

impl fmt::Display for MatchRecognizeQueryPlanner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MatchRecognizeQueryPlanner")
    }
}

struct AggregateCseInput<'a> {
    matcher: &'a MatchRecognize,
    cse: Option<(&'a datafusion::common::DFSchema, Vec<Expr>)>,
}

/// Strip an optional DataFusion CSE projection sitting between a ONE ROW
/// `Aggregate` and `MatchRecognize` when it only forwards matcher columns and
/// standard selected-row filter subexpressions (`selected_row_filter_expr`,
/// `valid_match_row_expr`, or `is_matched_expr`).
fn unwrap_aggregate_cse_input(input: &LogicalPlan) -> Option<AggregateCseInput<'_>> {
    match input {
        LogicalPlan::Extension(extension) => {
            let matcher = extension.node.as_any().downcast_ref::<MatchRecognize>()?;
            Some(AggregateCseInput { matcher, cse: None })
        }
        LogicalPlan::Projection(cse) => {
            let LogicalPlan::Extension(extension) = cse.input.as_ref() else {
                return None;
            };
            let matcher = extension.node.as_any().downcast_ref::<MatchRecognize>()?;
            let is_matched = is_matched_expr();
            let valid_row = valid_match_row_expr();
            let selected_row = selected_row_filter_expr();
            let mut subst = Vec::with_capacity(cse.expr.len());
            for expr in &cse.expr {
                match expr {
                    Expr::Column(c) => {
                        matcher.schema().maybe_index_of_column(c)?;
                        subst.push(Expr::Column(c.clone()));
                    }
                    Expr::Alias(alias) if alias.relation.is_none() => {
                        let inner = alias.expr.as_ref();
                        if let Expr::Column(c) = inner {
                            matcher.schema().maybe_index_of_column(c)?;
                            subst.push(Expr::Column(c.clone()));
                        } else if inner == &selected_row
                            || inner == &valid_row
                            || inner == &is_matched
                        {
                            subst.push(inner.clone());
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
            Some(AggregateCseInput {
                matcher,
                cse: Some((cse.schema.as_ref(), subst)),
            })
        }
        _ => None,
    }
}

fn inline_cse_expr(
    expr: &Expr,
    cse: Option<(&datafusion::common::DFSchema, &[Expr])>,
) -> Result<Option<Expr>> {
    let Some((cse_schema, subst)) = cse else {
        return Ok(Some(expr.clone()));
    };
    let mut valid = true;
    let rewritten = expr
        .clone()
        .transform_up(|node| {
            let Expr::Column(ref c) = node else {
                return Ok(Transformed::no(node));
            };
            let Some(idx) = cse_schema.maybe_index_of_column(c) else {
                valid = false;
                return Ok(Transformed::no(node));
            };
            Ok(Transformed::yes(subst[idx].clone()))
        })?
        .data;
    Ok(valid.then_some(rewritten))
}

/// Recognize the general ONE ROW finalizer after DataFusion's logical optimizer
/// has pruned unused measures. When all surviving aggregates (including zero)
/// qualify for native direct-summary finalization, fold the `Aggregate` directly
/// into `LogicalMatchOutput::SelectedSummaries` so execution skips per-match
/// row materialization and downstream grouping.
fn fold_one_row_aggregate(plan: &LogicalPlan) -> Result<Option<LogicalPlan>> {
    let LogicalPlan::Projection(projection) = plan else {
        return Ok(None);
    };
    let LogicalPlan::Aggregate(group) = projection.input.as_ref() else {
        return Ok(None);
    };
    let Some(AggregateCseInput { matcher, cse }) =
        unwrap_aggregate_cse_input(group.input.as_ref())
    else {
        return Ok(None);
    };
    let cse_ref = cse.as_ref().map(|(s, v)| (*s, v.as_slice()));
    let Some(bound_source) = matcher.bound_source() else {
        return Ok(None);
    };
    let program = matcher.program();
    let mut group_exprs = Vec::with_capacity(group.group_expr.len());
    for g in &group.group_expr {
        let Some(inlined) = inline_cse_expr(g, cse_ref)? else {
            return Ok(None);
        };
        group_exprs.push(inlined);
    }
    let Some((match_number, keys)) = group_exprs.split_last() else {
        return Ok(None);
    };
    if !matches!(
        bound_source
            .canonical_spec()
            .as_spec()
            .source_rows_per_match,
        RowsPerMatch::OneRow
    ) || program.rows_per_match() != &RowsPerMatch::AllRows(EmptyMatchesMode::Show)
        || keys != program.partition_by()
        || match_number != &col(MatchMetadataColumn::MatchNumber.as_ref())
    {
        return Ok(None);
    }
    // Visible partition columns must retain their grouping representation,
    // including signed zero in nested floating keys.
    if !projection.expr.is_empty()
        && program.has_float_partition_keys(matcher.input().schema())?
    {
        return Ok(None);
    }

    let private_schema = matcher.schema();
    let input_spec = program.output_spec();
    let input_schema = matcher.input().schema();
    let mut summaries = Vec::with_capacity(group.aggr_expr.len());
    let mut summary_names = Vec::with_capacity(group.aggr_expr.len());

    for (aggr_idx, aggr_expr) in group.aggr_expr.iter().enumerate() {
        let inner = match aggr_expr {
            Expr::Alias(alias) => alias.expr.as_ref(),
            other => other,
        };
        let Some(inlined_inner) = inline_cse_expr(inner, cse_ref)? else {
            return Ok(None);
        };
        let Expr::AggregateFunction(aggregate) = inlined_inner else {
            return Ok(None);
        };
        let (_, inferred_field) = Expr::AggregateFunction(aggregate.clone())
            .to_field(private_schema.as_ref())?;
        let group_field = group.schema.field(group.group_expr.len() + aggr_idx);
        if inferred_field.data_type() != group_field.data_type()
            || inferred_field.is_nullable() != group_field.is_nullable()
            || inferred_field.metadata() != group_field.metadata()
        {
            return Ok(None);
        }
        let field = MatchSummaryField::new(aggr_idx, inferred_field);
        let summary = LogicalSelectedMatchSummary::new(field, aggregate);
        if !summary.qualifies_for_direct(
            program,
            input_spec,
            private_schema.as_ref(),
            input_schema.as_ref(),
            true,
        ) {
            return Ok(None);
        }
        let name = summary.column_name();
        if input_schema.has_column_with_unqualified_name(&name)
            || private_schema.has_column_with_unqualified_name(&name)
        {
            return Ok(None);
        }
        summary_names.push(name);
        summaries.push(summary);
    }

    let mut visible_columns = Vec::new();
    let mut needs_match_number = false;
    let mut rewritten_exprs = Vec::with_capacity(projection.expr.len());

    for (proj_idx, expr) in projection.expr.iter().enumerate() {
        let has_subquery = expr.exists(|node| {
            Ok(matches!(
                node,
                Expr::OuterReferenceColumn(..)
                    | Expr::ScalarSubquery(_)
                    | Expr::SetComparison(_)
                    | Expr::Exists(_)
                    | Expr::InSubquery(_)
            ))
        })?;
        if has_subquery {
            return Ok(None);
        }

        let mut valid = true;
        let rewritten = expr
            .clone()
            .transform_up(|node| {
                let Expr::Column(ref column) = node else {
                    return Ok(Transformed::no(node));
                };
                let Some(col_idx) = group.schema.maybe_index_of_column(column) else {
                    valid = false;
                    return Ok(Transformed::no(node));
                };
                if col_idx < keys.len() {
                    let Expr::Column(key_col) = &keys[col_idx] else {
                        valid = false;
                        return Ok(Transformed::no(node));
                    };
                    let Some(input_idx) = input_schema.maybe_index_of_column(key_col)
                    else {
                        valid = false;
                        return Ok(Transformed::no(node));
                    };
                    visible_columns.push(input_idx);
                    let (qual, field) = input_schema.qualified_field(input_idx);
                    let resolved = Column::new(qual.cloned(), field.name());
                    if resolved != *column {
                        return Ok(Transformed::yes(Expr::Column(resolved)));
                    }
                    Ok(Transformed::no(node))
                } else if col_idx == keys.len() {
                    needs_match_number = true;
                    let mn = col(MatchMetadataColumn::MatchNumber.as_ref());
                    if node != mn {
                        return Ok(Transformed::yes(mn));
                    }
                    Ok(Transformed::no(node))
                } else {
                    let aggr_idx = col_idx - group.group_expr.len();
                    Ok(Transformed::yes(col(&summary_names[aggr_idx])))
                }
            })?
            .data;
        if !valid {
            return Ok(None);
        }
        let (orig_qual, orig_field) = projection.schema.qualified_field(proj_idx);
        let rewritten = if rewritten.qualified_name()
            != (orig_qual.cloned(), orig_field.name().clone())
        {
            rewritten.alias_qualified(orig_qual.cloned(), orig_field.name())
        } else {
            rewritten
        };
        rewritten_exprs.push(rewritten);
    }

    visible_columns.sort_unstable();
    visible_columns.dedup();
    let visible_metadata = if needs_match_number {
        vec![MatchMetadataColumn::MatchNumber]
    } else {
        vec![]
    };
    let visible = MatchRecognizeOutputSpec::with_validated_navigation_offsets(
        visible_columns,
        visible_metadata,
        vec![],
        input_spec.navigation_offsets(),
    );
    let private_spec = if summaries.is_empty() {
        MatchRecognizeOutputSpec::with_validated_navigation_offsets(
            vec![],
            vec![],
            vec![],
            input_spec.navigation_offsets(),
        )
    } else {
        input_spec.clone()
    };
    let rebuilt_matcher = matcher.rebuild_with_output(
        LogicalMatchOutput::selected_summaries(visible, private_spec, summaries),
    )?;
    for (proj_idx, expr) in rewritten_exprs.iter().enumerate() {
        let Ok((actual_qual, actual_field)) =
            expr.to_field(rebuilt_matcher.schema().as_ref())
        else {
            return Ok(None);
        };
        let (expected_qual, expected_field) = projection.schema.qualified_field(proj_idx);
        if actual_qual.as_ref() != expected_qual
            || actual_field.name() != expected_field.name()
            || actual_field.data_type() != expected_field.data_type()
            || actual_field.is_nullable() != expected_field.is_nullable()
            || actual_field.metadata() != expected_field.metadata()
        {
            return Ok(None);
        }
    }
    let mut projection = projection.clone();
    // Retain the parent's aliases, column order, and schema metadata.
    projection.expr = rewritten_exprs;
    projection.input = Arc::new(LogicalPlan::Extension(Extension {
        node: Arc::new(rebuilt_matcher),
    }));
    Ok(Some(LogicalPlan::Projection(projection)))
}

fn finalize_match_output(
    plan: &LogicalPlan,
    parallel: bool,
) -> Result<Cow<'_, LogicalPlan>> {
    if !plan.exists(|node| {
        Ok(match node {
            LogicalPlan::Projection(p) => matches!(
                p.input.as_ref(),
                LogicalPlan::Aggregate(g)
                    if g.group_expr.last()
                        == Some(&col(MatchMetadataColumn::MatchNumber.as_ref()))
            ),
            _ => false,
        })
    })? {
        return Ok(Cow::Borrowed(plan));
    }

    let rewritten = plan.clone().transform_up(|node| {
        if let Some(folded) = fold_one_row_aggregate(&node)? {
            return Ok(Transformed::yes(folded));
        }
        if parallel
            && let LogicalPlan::Projection(p) = &node
            && let Some(grouped) = private_groups::project(p)?
        {
            return Ok(Transformed::yes(grouped));
        }
        Ok(Transformed::no(node))
    })?;
    Ok(Cow::Owned(rewritten.data))
}

fn input_statistics(
    input: &dyn ExecutionPlan,
    session: &dyn Session,
) -> Option<Arc<datafusion::common::Statistics>> {
    let context = session
        .statistics_registry()
        .cloned()
        .map(StatisticsContext::new_with_registry)
        .unwrap_or_default();
    context.compute(input, &StatisticsArgs::new()).ok()
}

fn propagate_limit_bound(limit: &Limit, outer: Option<usize>) -> Result<Option<usize>> {
    let SkipType::Literal(skip) = limit.get_skip_type()? else {
        return Ok(None);
    };
    match limit.get_fetch_type()? {
        FetchType::Literal(Some(fetch)) => {
            let effective_fetch = outer.map_or(fetch, |o| o.min(fetch));
            if effective_fetch == 0 {
                Ok(Some(0))
            } else {
                Ok(Some(skip.saturating_add(effective_fetch)))
            }
        }
        FetchType::Literal(None) => {
            Ok(outer.map(|o| if o == 0 { 0 } else { skip.saturating_add(o) }))
        }
        FetchType::UnsupportedExpr => Ok(None),
    }
}

/// Propagate an exact `skip + fetch` bound from a `LogicalPlan::Limit` through
/// strictly 1-to-1 passthrough operators (`Projection`, `SubqueryAlias`) to an
/// underlying `MatchRecognize` node so physical planning can skip Halo chunking
/// when the query needs at most `core_rows` output rows.
fn attach_limit_bounds(plan: Cow<'_, LogicalPlan>) -> Result<Cow<'_, LogicalPlan>> {
    if !plan.exists(|node| Ok(matches!(node, LogicalPlan::Limit(_))))? {
        return Ok(plan);
    }
    fn walk(plan: LogicalPlan, outer_bound: Option<usize>) -> Result<LogicalPlan> {
        use private_groups::PhysicalMatchOutput;
        match plan {
            LogicalPlan::Limit(mut limit) => {
                let inner_bound = propagate_limit_bound(&limit, outer_bound)?;
                let input = Arc::unwrap_or_clone(limit.input);
                limit.input = Arc::new(walk(input, inner_bound)?);
                Ok(LogicalPlan::Limit(limit))
            }
            LogicalPlan::Projection(mut proj) => {
                let input = Arc::unwrap_or_clone(proj.input);
                proj.input = Arc::new(walk(input, outer_bound)?);
                Ok(LogicalPlan::Projection(proj))
            }
            LogicalPlan::SubqueryAlias(mut alias) => {
                let input = Arc::unwrap_or_clone(alias.input);
                alias.input = Arc::new(walk(input, outer_bound)?);
                Ok(LogicalPlan::SubqueryAlias(alias))
            }
            LogicalPlan::Extension(ext) if outer_bound.is_some() => {
                let bound = outer_bound.unwrap();
                if let Some(mr) = ext.node.as_any().downcast_ref::<MatchRecognize>()
                    && mr.grouped_output_plan()?.is_none()
                {
                    let input = walk(mr.input().clone(), None)?;
                    let mr = mr.with_exprs_and_inputs(mr.expressions(), vec![input])?;
                    return Ok(LogicalPlan::Extension(Extension {
                        node: Arc::new(PhysicalMatchOutput::with_limit_bound(mr, bound)),
                    }));
                }
                LogicalPlan::Extension(ext)
                    .map_children(|child| Ok(Transformed::yes(walk(child, None)?)))
                    .map(|t| t.data)
            }
            other => other
                .map_children(|child| Ok(Transformed::yes(walk(child, None)?)))
                .map(|t| t.data),
        }
    }
    Ok(Cow::Owned(walk(plan.into_owned(), None)?))
}

#[async_trait]
impl QueryPlanner for MatchRecognizeQueryPlanner {
    async fn create_physical_plan(
        &self,
        logical_plan: &LogicalPlan,
        session_state: &dyn Session,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // Specialize only the physical plan. The retained source and logical
        // plan remain available for Substrait export with their original measures.
        let config = session_state.config_options();
        let parallel = config.execution.target_partitions > 1
            && !config
                .extensions
                .get::<MatchRecognizeConfig>()
                .is_some_and(|mr| mr.diagnostics.disable_parallel_no_partition);
        let plan = finalize_match_output(logical_plan, parallel)?;
        let plan = attach_limit_bounds(plan)?;
        let plan = super::running_window::wrap_cow(plan)?;
        self.default_planner
            .create_physical_plan(plan.as_ref(), session_state)
            .await
    }
}

pub(crate) fn plan_match_recognize_extension(
    planner: &dyn PhysicalPlanner,
    node: &dyn datafusion::logical_expr::UserDefinedLogicalNode,
    physical_inputs: &[Arc<dyn ExecutionPlan>],
    session_state: &dyn Session,
    planning_ctx: &PhysicalPlanningContext,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    use private_groups::PhysicalMatchOutput;
    let (mr, private_chunk, limit_bound) =
        if let Some(inline) = node.as_any().downcast_ref::<PhysicalMatchOutput>() {
            (&inline.matcher, inline.private_chunk, inline.limit_bound)
        } else if let Some(mr) = node.as_any().downcast_ref::<MatchRecognize>() {
            (mr, false, None)
        } else {
            return Ok(None);
        };
    let mr_config = session_state
        .config_options()
        .extensions
        .get::<MatchRecognizeConfig>()
        .cloned()
        .unwrap_or_default();
    let mut binder =
        PhysicalMatchBinder::new(planner, session_state, planning_ctx, &mr_config);
    let bound = binder.bind(mr, physical_inputs)?;
    let raw_float_groups = mr.bound_source().is_none()
        && mr.program().has_float_partition_keys(mr.input().schema())?;
    let policy = PlannedRuntimePolicy::new(
        &bound,
        mr_config.limits.pattern_compile_limits(),
        mr_config.diagnostics.disable_compact_paths,
        mr_config.diagnostics.disable_replay_free_advance,
        raw_float_groups,
    );
    let halo_bound = bound.clone();
    let pattern_exec = MatchRecognizePatternExec::new(bound, policy)
        .with_raw_float_groups(raw_float_groups);
    // Static navigation belongs to the ordered input adapter. Bind it before
    // Halo qualification so neighbor requirements cannot be hidden upstream.
    // Stateful programs with upstream windows (for example localized
    // cross-symbol NEXT) check Halo first so windows stay before chunking.
    let static_input = pattern_exec
        .program()
        .user_symbol_programs()
        .all(|s| s.evaluator().mode() == crate::core::SymbolEvalMode::Static);
    let pattern_exec = if static_input {
        pattern_exec.with_match_aware_input(mr, true, &mut binder)?
    } else {
        pattern_exec
    };
    let policy = pattern_exec.policy();
    let unpartitioned = pattern_exec.partition_keys().is_empty();
    if !mr_config.diagnostics.disable_parallel_no_partition
        && let Some(qualification) = policy.parallel_qualification()
        && (unpartitioned
            || mr_config.scheduler.parallel_no_partition_min_rows_per_task > 0)
    {
        let configured_core_rows = NonZeroUsize::new(mr_config.scheduler.parallel_no_partition_min_rows_per_task)
            .ok_or_else(|| DataFusionError::Configuration(
                "match_recognize.scheduler.parallel_no_partition_min_rows_per_task must be greater than zero for physical halo execution".into()))?;
        let workers = session_state
            .config_options()
            .execution
            .target_partitions
            .max(1);
        let core_rows = NonZeroUsize::new(
            configured_core_rows
                .get()
                .max(qualification.max_match_len()),
        )
        .expect("positive halo extent");
        // Skip Halo when a direct `LIMIT` needs at most `core_rows` output rows:
        // `HaloChunkExec` buffers `core_rows + halo_rows` per partition before
        // emitting chunk 0, whereas ordinary streaming matching stops early via
        // pushed-down `fetch`.
        let bounded_by_limit = limit_bound.is_some_and(|bound| bound <= core_rows.get());
        let profitable = !bounded_by_limit
            && if unpartitioned {
                unpartitioned_halo_is_profitable(
                    &pattern_exec,
                    core_rows,
                    workers,
                    session_state,
                )
            } else {
                keyed_halo_is_profitable(&pattern_exec, core_rows, workers, session_state)
            };
        if profitable {
            // Halo appends private grouping columns to its transport schema.
            // Keep derived slots in that schema, and leave SQL windows before
            // chunking, instead of reusing the compact ordinary-input mapping.
            let pattern_exec = MatchRecognizePatternExec::new(halo_bound, policy)
                .with_raw_float_groups(raw_float_groups)
                .with_match_aware_input(mr, false, &mut binder)?;
            return Ok(Some(pattern_exec.into_halo_pipeline(
                core_rows,
                workers,
                qualification,
                private_chunk,
            )?));
        }
    }
    let pattern_exec = if static_input {
        pattern_exec
    } else {
        pattern_exec.with_match_aware_input(mr, true, &mut binder)?
    };
    let matcher: Arc<dyn ExecutionPlan> = Arc::new(pattern_exec);
    Ok(Some(if private_chunk {
        super::halo::project_group_chunk(matcher, None)?
    } else {
        matcher
    }))
}

/// Avoid exchange and merge when ordinary prefix processing is safe and there
/// is no useful matching work to distribute. Unknown counts keep Halo enabled.
fn unpartitioned_halo_is_profitable(
    matcher: &MatchRecognizePatternExec,
    core_rows: NonZeroUsize,
    workers: usize,
    session: &dyn Session,
) -> bool {
    if workers < 2 {
        return false;
    }
    let input = Arc::clone(matcher.children()[0]);
    if input.boundedness() != Boundedness::Bounded {
        return true;
    }
    let Some(statistics) = input_statistics(input.as_ref(), session) else {
        return true;
    };
    let datafusion::common::stats::Precision::Exact(rows) = statistics.num_rows else {
        return true;
    };
    // Qualification excludes empty matches. Use the physically pruned program
    // so a final chunk shorter than its minimum match contributes no starts.
    let min_rows = matcher.program().compiled_automaton().min_match_rows();
    let useful_starts = rows.saturating_sub(min_rows - 1);
    useful_starts > core_rows.get()
}

/// Split only clearly under-parallelized, already ordered keyed input. Statistics
/// are cost hints, not a proof of group sizes or a condition of correct execution.
///
/// Note for distributed multi-file scans: local `DataSourceExec` only preserves
/// `output_ordering` when each file group is individually ordered (non-overlapping
/// file sort ranges or `target_partitions >= file_count`). If overlapping files
/// are packed into fewer local groups before distributed splitting, `output_ordering`
/// is absent here and execution stays on the ordinary route.
fn keyed_halo_is_profitable(
    matcher: &MatchRecognizePatternExec,
    core_rows: NonZeroUsize,
    workers: usize,
    session: &dyn Session,
) -> bool {
    let keys = matcher.partition_keys();
    let input = Arc::clone(matcher.children()[0]);
    if keys.is_empty()
        || workers < 2
        || (matcher.raw_float_groups()
            && input.output_partitioning().partition_count() != 1)
        || input.boundedness() != Boundedness::Bounded
        || !matcher
            .partition_by_sort_keys()
            .is_ok_and(|ordered| ordered.len() == keys.len())
    {
        return false;
    }
    // The first alternative requires all keys before ORDER BY. An ordering only
    // within each group is insufficient for a chunker reading one continuous stream.
    let requirements = matcher.required_input_ordering();
    let Some(requirement) = &requirements[0] else {
        return false;
    };
    if !input
        .equivalence_properties()
        .ordering_satisfy_requirement(requirement.first().iter().cloned())
        .unwrap_or(false)
    {
        return false;
    }
    let Some(statistics) = input_statistics(input.as_ref(), session) else {
        return false;
    };
    let Some(rows) = statistics.num_rows.get_value().copied() else {
        return false;
    };
    // Require two full chunks per worker to amortize exchange and merging.
    if rows / core_rows.get() / workers < 2 {
        return false;
    }
    let unique_keys = super::dedup_exprs(&keys);
    // Composite keys need more parallel headroom to justify chunking and merging.
    let max_groups = workers / if unique_keys.len() == 1 { 2 } else { 4 };
    // Exact column counts bound the combinations without assuming independence.
    // Inexact counts remain cost hints, not a bound on actual groups.
    let schema = input.schema();
    let mut groups = 1;
    for key in &unique_keys {
        let Some(column) = key.downcast_ref::<PhysicalColumn>() else {
            return false;
        };
        let Some(key_stats) = statistics.column_statistics.get(column.index()) else {
            return false;
        };
        let Some(distinct) = key_stats.distinct_count.get_value().copied() else {
            return false;
        };
        let may_have_nulls = schema.field(column.index()).is_nullable()
            && !matches!(
                key_stats.null_count,
                datafusion::common::stats::Precision::Exact(0)
            );
        let column_groups = distinct.saturating_add(usize::from(may_have_nulls));
        // Reject before multiplying so even extreme estimates cannot overflow.
        if column_groups == 0 || column_groups > max_groups / groups {
            return false;
        }
        groups *= column_groups;
    }
    true
}

/// Returns `true` when `node` is a `MatchRecognize` logical node or one of its
/// physical-planning wrappers (`PhysicalMatchOutput`).
pub(super) fn is_match_recognize_logical_node(
    node: &dyn datafusion::logical_expr::UserDefinedLogicalNode,
) -> bool {
    let any = node.as_any();
    any.is::<MatchRecognize>() || any.is::<private_groups::PhysicalMatchOutput>()
}

#[cfg(test)]
mod tests;

mod private_groups;
