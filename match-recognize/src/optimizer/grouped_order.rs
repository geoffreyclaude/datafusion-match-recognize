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

//! Preserve every observable ordering while replacing the sort of a keyed matcher.

use std::sync::Arc;

use super::rewrite_is_valid;
use crate::config::MatchRecognizeConfig;
use crate::execution::physical::{
    halo::HaloFinalizeExec, is_halo_exec, is_match_recognize_exec,
    match_recognize_grouped_order_rule, running_window::StreamingMatchWindowExec,
};
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{Result, config::ConfigOptions};
use datafusion::physical_expr::aggregate::AggregateFunctionExpr;
use datafusion::physical_expr::expressions::{Column, Literal};
use datafusion::physical_expr::projection::update_expr;
use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr, physical_exprs_equal};
use datafusion::physical_optimizer::sanity_checker::check_input_requirements;
#[cfg(all(test, feature = "sql"))]
use datafusion::physical_optimizer::sanity_checker::input_requirements_hold;
use datafusion::physical_plan::aggregates::{
    AggregateExec, AggregateMode, GroupClusteringMode,
};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::execution_plan::{
    ChildrenPropertiesMode, ReplaceChildrenOptions, replace_children_if_necessary,
};
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::windows::BoundedWindowAggExec;
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, LimitBehavior, Partitioning,
};
use datafusion_hash_grouped_order::{GroupEmitOrder, HashGroupedOrderRule};

/// Collapse a redundant `1 -> RoundRobinBatch(N) -> [Filter/Projection]+ ->
/// Hash/Coalesce -> [SortExec]` round-trip between a 1-partition matcher or
/// streaming window and an outer `StreamingMatchWindowExec` or ordered
/// `AggregateExec`.
///
/// Bottom-up `EnforceDistribution` can speculatively fan out a 1-partition
/// matcher stream when upstream row statistics are `Inexact`/`Absent` or when
/// `repartition_aggregations` splits a single-partition `ONE ROW PER MATCH`
/// aggregate, forcing downstream operators to re-hash and re-sort what was
/// already grouped and ordered on 1 partition.
pub(super) fn collapse_roundrobin_window_roundtrip(
    plan: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let original = Arc::clone(&plan);
    let transformed = plan.transform_up(|node| {
        if node.is::<StreamingMatchWindowExec>() {
            let Some(rebuilt_input) = try_peel_roundtrip(node.children()[0])? else {
                return Ok(Transformed::no(node));
            };
            let rebuilt = node.replace_children(
                vec![rebuilt_input],
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )?;
            return Ok(Transformed::yes(rebuilt));
        }
        if let Some(final_agg) = node.downcast_ref::<AggregateExec>()
            && let Some(rebuilt) = try_collapse_aggregate_roundtrip(final_agg)?
        {
            return Ok(Transformed::yes(rebuilt));
        }
        Ok(Transformed::no(node))
    })?;
    if transformed.transformed && rewrite_is_valid(&original, &transformed.data) {
        Ok(transformed.data)
    } else {
        Ok(original)
    }
}

/// Restore streaming `RepartitionExec(Hash(...), preserve_order=true)` under
/// Halo pipeline stages (`HaloChunkExec`, Halo-mode `MatchRecognizePatternExec`,
/// and `HaloFinalizeExec`) and elide any downstream `SortExec` made redundant
/// once `HaloFinalizeExec` preserves `(partition_by..., MATCH_NUMBER())` order.
///
/// DataFusion's `EnforceSorting` strips `preserve_order` on multi-partition
/// hash shuffles and inserts a blocking `SortExec(preserve_partitioning=true)`
/// above them when `prefer_existing_sort` is false (the default for bounded
/// inputs). Replacing `SortExec -> RepartitionExec(Hash(...))` with an
/// order-preserving hash repartition whenever the child stream already
/// satisfies every intervening operator's ordering requirement keeps all Halo
/// stages streaming without sorting.
pub(super) fn preserve_halo_repartition_order(
    plan: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let original = Arc::clone(&plan);
    let transformed = plan.transform_up(|node| {
        // Once `HaloFinalizeExec` receives order-preserving input (including
        // `MATCH_NUMBER()`), an outer `SortExec` whose ordering is already
        // satisfied by the finalized stream becomes redundant.
        if let Some(sort) = node.downcast_ref::<SortExec>()
            && sort.fetch().is_none()
            && (sort.preserve_partitioning()
                || sort.input().output_partitioning().partition_count() == 1)
            && sort
                .input()
                .equivalence_properties()
                .ordering_satisfy(sort.expr().clone())?
            && sort.input().exists(|n| Ok(n.is::<HaloFinalizeExec>()))?
        {
            return Ok(Transformed::yes(Arc::clone(sort.input())));
        }
        if !is_halo_exec(node.as_ref()) {
            return Ok(Transformed::no(node));
        }
        // Peel order-preserving unary passthroughs (e.g. `ProjectionExec` and
        // `BoundedWindowAggExec` for `PREV`/`NEXT` navigation) sitting between
        // `HaloChunkExec` and the enforced `SortExec -> RepartitionExec(Hash)`.
        let mut wrappers = Vec::new();
        let mut cur = node.children()[0];
        while cur.is::<ProjectionExec>() || cur.is::<BoundedWindowAggExec>() {
            wrappers.push(Arc::clone(cur));
            cur = cur.children()[0];
        }
        let Some(sort) = cur.downcast_ref::<SortExec>() else {
            return Ok(Transformed::no(node));
        };
        if sort.fetch().is_some() {
            return Ok(Transformed::no(node));
        }
        let Some(repart) = sort.input().downcast_ref::<RepartitionExec>() else {
            return Ok(Transformed::no(node));
        };
        if !matches!(repart.partitioning(), Partitioning::Hash(_, _))
            || repart.preserve_order()
            || (!sort.preserve_partitioning()
                && repart.partitioning().partition_count() != 1)
        {
            return Ok(Transformed::no(node));
        }
        let child = repart.input();
        if child.output_ordering().is_none()
            || child.output_partitioning().partition_count() <= 1
        {
            return Ok(Transformed::no(node));
        }
        let mut rebuilt_child: Arc<dyn ExecutionPlan> = Arc::new(
            RepartitionExec::try_new(Arc::clone(child), repart.partitioning().clone())?
                .with_preserve_order(),
        );
        for wrapper in wrappers.into_iter().rev() {
            rebuilt_child = wrapper.replace_children(
                vec![rebuilt_child],
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )?;
            if check_input_requirements(&rebuilt_child).is_err() {
                return Ok(Transformed::no(node));
            }
        }
        // Validate against the rebuilt Halo operator's own input requirements
        // rather than `sort.expr()`: `EnforceSorting` defaults unconstrained
        // PARTITION BY keys to `ASC NULLS LAST`, which would falsely reject
        // `DESC` or `NULLS FIRST` inputs.
        let rebuilt = Arc::clone(&node).replace_children(
            vec![rebuilt_child],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?;
        if check_input_requirements(&rebuilt).is_err() {
            return Ok(Transformed::no(node));
        }
        Ok(Transformed::yes(rebuilt))
    })?;
    if transformed.transformed && rewrite_is_valid(&original, &transformed.data) {
        Ok(transformed.data)
    } else {
        Ok(original)
    }
}

fn peel_sort_and_gather(
    input: &Arc<dyn ExecutionPlan>,
) -> Option<(Option<&SortExec>, &Arc<dyn ExecutionPlan>)> {
    let (sort, after_sort) = match input.downcast_ref::<SortExec>() {
        Some(sort) if sort.fetch().is_none() => (Some(sort), sort.input()),
        Some(_) => return None,
        None => (None, input),
    };
    let after_gather = if let Some(repart) = after_sort.downcast_ref::<RepartitionExec>()
        && matches!(
            repart.partitioning(),
            Partitioning::Hash(_, _) | Partitioning::Range(_)
        ) {
        repart.input()
    } else if let Some(coalesce) = after_sort.downcast_ref::<CoalescePartitionsExec>()
        && coalesce.fetch().is_none()
    {
        coalesce.input()
    } else {
        return None;
    };
    Some((sort, after_gather))
}

fn aggr_expr_compatible(
    partial: &Arc<AggregateFunctionExpr>,
    final_agg: &Arc<AggregateFunctionExpr>,
) -> bool {
    let base_equal = partial.eq(final_agg)
        || (partial.order_sensitivity().is_beneficial()
            && final_agg.order_sensitivity().is_beneficial()
            && matches!(
                (
                    Arc::clone(partial).with_beneficial_ordering(false),
                    Arc::clone(final_agg).with_beneficial_ordering(false),
                ),
                (Ok(Some(lhs)), Ok(Some(rhs))) if lhs == rhs
            ));
    base_equal
        && partial.is_distinct() == final_agg.is_distinct()
        && partial.ignore_nulls() == final_agg.ignore_nulls()
        && partial.is_reversed() == final_agg.is_reversed()
        && partial.order_bys() == final_agg.order_bys()
}

fn partial_final_compatible(partial: &AggregateExec, final_agg: &AggregateExec) -> bool {
    let partial_group = partial.group_expr();
    let final_group = final_agg.group_expr();
    physical_exprs_equal(&partial_group.output_exprs(), &final_group.input_exprs())
        && partial_group.groups() == final_group.groups()
        && partial_group.null_expr().len() == final_group.null_expr().len()
        && partial_group
            .null_expr()
            .iter()
            .zip(final_group.null_expr().iter())
            .all(|((lhs_expr, lhs_name), (rhs_expr, rhs_name))| {
                lhs_expr.eq(rhs_expr) && lhs_name == rhs_name
            })
        && partial.aggr_expr().len() == final_agg.aggr_expr().len()
        && partial
            .aggr_expr()
            .iter()
            .zip(final_agg.aggr_expr().iter())
            .all(|(lhs, rhs)| aggr_expr_compatible(lhs, rhs))
        && partial.filter_expr().len() == final_agg.filter_expr().len()
        && partial
            .filter_expr()
            .iter()
            .zip(final_agg.filter_expr().iter())
            .all(|(lhs, rhs)| match (lhs, rhs) {
                (Some(l), Some(r)) => l.eq(r),
                (None, None) => true,
                _ => false,
            })
}

fn try_collapse_aggregate_roundtrip(
    final_agg: &AggregateExec,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    if !matches!(
        final_agg.mode(),
        AggregateMode::Final | AggregateMode::FinalPartitioned
    ) || final_agg.limit_options().is_some()
    {
        return Ok(None);
    }
    let Some((_, after_gather)) = peel_sort_and_gather(final_agg.input()) else {
        return Ok(None);
    };
    let Some(partial) = after_gather.downcast_ref::<AggregateExec>() else {
        return Ok(None);
    };
    if partial.mode() != &AggregateMode::Partial
        || partial.limit_options().is_some()
        || !partial_final_compatible(partial, final_agg)
    {
        return Ok(None);
    }
    let Some(rebuilt_input) = try_peel_roundrobin_prefix(partial.input(), false)? else {
        return Ok(None);
    };
    let input_schema = rebuilt_input.schema();
    let single = AggregateExec::try_new(
        AggregateMode::Single,
        partial.group_expr().clone(),
        partial.aggr_expr().to_vec(),
        partial.filter_expr().to_vec(),
        rebuilt_input,
        input_schema,
    )?;
    if single.group_clustering_mode() != &GroupClusteringMode::Full
        || single.schema() != final_agg.schema()
    {
        return Ok(None);
    }
    // GroupClusteringMode::Full holds for any direction or null order on the
    // group keys. Preserve any ordering exposed by `final_agg` so an outer
    // LIMIT/OFFSET or key-dropping projection never observes reordered groups.
    if let Some(ordering) = final_agg.properties().output_ordering()
        && !single
            .properties()
            .equivalence_properties()
            .ordering_satisfy(ordering.clone())?
    {
        return Ok(None);
    }
    Ok(Some(Arc::new(single)))
}

fn try_peel_roundrobin_prefix(
    input: &Arc<dyn ExecutionPlan>,
    require_chain: bool,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let mut chain: Vec<Arc<dyn ExecutionPlan>> = Vec::new();
    let mut cursor = input;
    loop {
        if let Some(proj) = cursor.downcast_ref::<ProjectionExec>() {
            chain.push(Arc::clone(cursor));
            cursor = proj.input();
        } else if let Some(filter) = cursor.downcast_ref::<FilterExec>()
            && filter.fetch().is_none()
        {
            chain.push(Arc::clone(cursor));
            cursor = filter.input();
        } else {
            break;
        }
    }
    if require_chain && chain.is_empty() {
        return Ok(None);
    }
    let Some(rr) = cursor.downcast_ref::<RepartitionExec>() else {
        return Ok(None);
    };
    if !matches!(rr.partitioning(), Partitioning::RoundRobinBatch(_)) {
        return Ok(None);
    }
    let base = rr.input();
    if base.output_partitioning().partition_count() != 1
        || !(is_match_recognize_exec(base.as_ref())
            || base.is::<StreamingMatchWindowExec>())
    {
        return Ok(None);
    }
    let mut rebuilt = Arc::clone(base);
    for op in chain.into_iter().rev() {
        rebuilt = op.replace_children(
            vec![rebuilt],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?;
    }
    Ok(Some(rebuilt))
}

fn try_peel_roundtrip(
    input: &Arc<dyn ExecutionPlan>,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some((sort, after_gather)) = peel_sort_and_gather(input) else {
        return Ok(None);
    };
    let Some(rebuilt) = try_peel_roundrobin_prefix(after_gather, true)? else {
        return Ok(None);
    };
    // Partition contiguity alone does not preserve the direction/null order
    // observed by a projection or LIMIT above the window. The rebuilt stream
    // has one partition, so it also preserves a non-partition-preserving sort's
    // global ordering contract.
    if let Some(sort) = sort
        && !rebuilt
            .equivalence_properties()
            .ordering_satisfy(sort.expr().clone())?
    {
        return Ok(None);
    }
    Ok(Some(rebuilt))
}

pub(super) fn optimize(
    plan: Arc<dyn ExecutionPlan>,
    config: &ConfigOptions,
) -> Result<Arc<dyn ExecutionPlan>> {
    let settings = config.extensions.get::<MatchRecognizeConfig>();
    if settings.is_some_and(|mr| mr.diagnostics.disable_hash_grouped_ordering) {
        return Ok(plan);
    }
    let prune = !settings.is_some_and(|mr| {
        mr.diagnostics.disable_pre_sort_partition_pruning
            || mr.diagnostics.disable_pattern_optimizer
    });
    let ordered =
        match_recognize_grouped_order_rule(GroupEmitOrder::PartitionKeyOrder, prune);
    let unordered = match_recognize_grouped_order_rule(GroupEmitOrder::Unordered, prune);
    let window = HashGroupedOrderRule::default();
    // EnsureRequirements may have eliminated the SQL result's final ORDER BY
    // using this very matcher. Preserve any ordering still exposed at the root.
    let keep = plan.output_ordering().is_some();
    rewrite(plan, keep, true, false, &ordered, &unordered, &window)
}

fn rewrite(
    plan: Arc<dyn ExecutionPlan>,
    keep: bool,
    root_chain: bool,
    in_matcher_input: bool,
    ordered: &HashGroupedOrderRule,
    unordered: &HashGroupedOrderRule,
    window: &HashGroupedOrderRule,
) -> Result<Arc<dyn ExecutionPlan>> {
    let children = plan.children();
    if children.is_empty() {
        return Ok(plan);
    }
    let is_matcher = is_match_recognize_exec(plan.as_ref());
    let child_in_matcher_input = in_matcher_input || is_matcher;
    let required = plan.required_input_ordering();
    let preserved = plan.maintains_input_order();
    // Only single-partition limits observe a deterministic key order; multi-partition
    // per-partition `fetch` beneath an unordered CoalescePartitionsExec must not force
    // an upfront O(G log G) key sort in HashGroupedOrderExec.
    let observes_limit = plan.output_partitioning().partition_count() <= 1
        && (plan.fetch().is_some()
            || matches!(
                plan.limit_behavior(),
                LimitBehavior::Limit { skip, fetch } if skip > 0 || fetch.is_some()
            ));
    let union_ordered = plan.is::<UnionExec>() && plan.output_ordering().is_some();
    let replacements = children
        .into_iter()
        .enumerate()
        .map(|(i, child)| {
            // Every ordering demanded directly by a window, merge or grouped
            // aggregate survives. StreamingMatchWindowExec only needs contiguous
            // within-partition `(mn, seq)` order (which `Unordered` grouped
            // output preserves), so it does not by itself force cross-partition
            // `PartitionKeyOrder` when its input reaches the matcher solely
            // through the transparent chain accepted by
            // `input_uses_unordered_grouped_matcher`. Intervening exchanges
            // (such as an order-preserving RepartitionExec) keep
            // `required_input_ordering` intact, so preserve that requirement. A
            // projection/filter may carry an ancestor's ordering through several
            // levels without declaring its own, and a root projection may
            // project away an enforced ORDER BY key.
            let child_preserves = preserved[i] || union_ordered;
            let child_root_chain = root_chain && child_preserves;
            let suppress_window_requirement = plan.is::<StreamingMatchWindowExec>()
                && reaches_matcher_transparently(child.as_ref());
            let own_required = !suppress_window_requirement && required[i].is_some();
            let observe = own_required
                || ((keep || observes_limit) && child_preserves)
                || (child_root_chain && child.output_ordering().is_some());
            rewrite(
                Arc::clone(child),
                observe,
                child_root_chain,
                child_in_matcher_input,
                ordered,
                unordered,
                window,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let plan = replace_children_if_necessary(plan, replacements)?;
    if let Some(smw) = plan.downcast_ref::<StreamingMatchWindowExec>()
        && smw.input_uses_unordered_grouped_matcher()
    {
        return Ok(smw.with_unordered_grouped()?);
    }
    if is_matcher {
        let rule = if keep || observes_limit {
            ordered
        } else {
            unordered
        };
        if let Some(projected) = through_alias_projection(&plan)? {
            let rewritten = rule.rewrite_node(projected)?;
            if rewritten.transformed {
                return Ok(rewritten.data);
            }
        }
        return Ok(rule.rewrite_node(plan)?.data);
    }
    // Upstream partitioned windows feeding MATCH_RECOGNIZE often share its sort
    // boundary (e.g. CTE LAG/ROW_NUMBER before matching). Rewriting their sort
    // with PartitionKeyOrder preserves full EquivalenceProperties while replacing
    // O(N log N) multi-key sorting with hash-grouped per-partition sorting.
    if in_matcher_input {
        return Ok(window.rewrite_node(plan)?.data);
    }
    Ok(plan)
}

/// Whether `plan` reaches `MatchRecognizePatternExec` solely through the
/// transparent operator chain accepted by
/// `StreamingMatchWindowExec::input_uses_unordered_grouped_matcher`.
fn reaches_matcher_transparently(plan: &dyn ExecutionPlan) -> bool {
    if is_match_recognize_exec(plan) {
        return true;
    }
    if plan.is::<ProjectionExec>()
        || plan.is::<FilterExec>()
        || plan.is::<StreamingMatchWindowExec>()
    {
        return plan
            .children()
            .first()
            .is_some_and(|child| reaches_matcher_transparently(child.as_ref()));
    }
    false
}

/// VALUES, CTEs and subqueries can rename or reorder columns immediately
/// after the enforced sort. Carry those aliases to the grouping input while
/// retaining the original tree if no rewrite applies.
fn through_alias_projection(
    plan: &Arc<dyn ExecutionPlan>,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let input = plan.children()[0];
    let Some(projection) = input.downcast_ref::<ProjectionExec>() else {
        return Ok(None);
    };
    let Some(sort) = projection.input().downcast_ref::<SortExec>() else {
        return Ok(None);
    };
    if sort.fetch().is_some()
        || !sort.preserve_partitioning()
            && sort.input().output_partitioning().partition_count() > 1
        || projection.expr().iter().any(|p| {
            p.expr.downcast_ref::<Column>().is_none()
                && p.expr.downcast_ref::<Literal>().is_none()
        })
    {
        return Ok(None);
    }
    let mut keys = Vec::with_capacity(sort.expr().len());
    for key in sort.expr() {
        let Some(expr) = update_expr(&key.expr, projection.expr(), false)? else {
            return Ok(None);
        };
        keys.push(PhysicalSortExpr::new(expr, key.options));
    }
    let Some(ordering) = LexOrdering::new(keys) else {
        return Ok(None);
    };
    let projected =
        replace_children_if_necessary(Arc::clone(input), vec![Arc::clone(sort.input())])?;
    let new_sort = SortExec::new(ordering, projected)
        .with_preserve_partitioning(sort.preserve_partitioning());
    replace_children_if_necessary(Arc::clone(plan), vec![Arc::new(new_sort)]).map(Some)
}

#[cfg(all(test, feature = "sql"))]
mod tests;
