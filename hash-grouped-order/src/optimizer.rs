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

//! Standalone [`PhysicalOptimizerRule`] replacing full `SortExec(p..., seq...)`
//! beneath partitioned operators (`WindowAggExec`, `BoundedWindowAggExec`, and
//! pluggable custom consumers such as `MatchRecognizeExec`) with
//! [`HashGroupedOrderExec`].
//!
//! By default, the rule registers [`WindowAggConsumer`], which rewrites
//! partitioned window operators using [`GroupEmitOrder::PartitionKeyOrder`]
//! (`O(G log G)` sort of only the `G` distinct partition keys rather than
//! `O(N log N)` across all `N` rows), preserving `[partition_by..., order_by...]`
//! `EquivalenceProperties` and passing DataFusion's `check_plan_tree_sanity`
//! natively—including on both `Partitioning::Hash` and `Partitioning::Range`
//! inputs.
//!
//! External operators that do not require cross-partition key order (such as
//! `MATCH_RECOGNIZE`) can plug in a [`GroupedOrderConsumer`] via
//! [`HashGroupedOrderRule::with_consumer`], opting into
//! [`GroupEmitOrder::Unordered`], attaching a [`PartitionMaskExtractor`] for
//! whole-partition presence pruning, and switching themselves into grouped-input
//! mode (`execute_grouped()`) inside [`GroupedOrderConsumer::rewrite_consumer`]
//! so DataFusion's `check_plan_tree_sanity` passes with zero global sort.

use std::fmt::Debug;
use std::sync::Arc;

use datafusion::common::Result;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::Transformed;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::execution_plan::replace_children_if_necessary;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::windows::{BoundedWindowAggExec, WindowAggExec};
use datafusion::physical_plan::{
    ChildSatisfactionOptions, ChildrenPropertiesMode, ExecutionPlan,
    ExecutionPlanProperties, LimitBehavior, ReplaceChildrenOptions,
};

use crate::config::{GroupEmitOrder, HashGroupedOrderConfig, InputOrderHint};
use crate::exec::HashGroupedOrderExec;
use crate::filter::PartitionMaskExtractor;

/// Grouping, emission-order, and pruning requirements reported by a
/// [`GroupedOrderConsumer`] for one matched physical operator.
#[derive(Debug, Clone)]
pub struct GroupedOrderTarget {
    /// Logical partition key expressions (`PARTITION BY`).
    pub partition_by: Vec<Arc<dyn PhysicalExpr>>,
    /// Cross-partition emission order required by the consumer.
    ///
    /// Use [`GroupEmitOrder::PartitionKeyOrder`] when the consumer still
    /// declares `[partition_by..., order_by...]` in `required_input_ordering()`,
    /// or [`GroupEmitOrder::Unordered`] when
    /// [`GroupedOrderConsumer::rewrite_consumer`] switches the consumer into
    /// grouped-input mode (clearing its cross-partition ordering requirement).
    pub emit_order: GroupEmitOrder,
    /// Optional whole-partition presence pruning filter evaluated during the
    /// hash-grouping pass before per-partition sorting.
    pub partition_filter: Option<Arc<dyn PartitionMaskExtractor>>,
}

/// Pluggable consumer matcher allowing external DataFusion operators (such as
/// `MatchRecognizeExec`) to opt into [`HashGroupedOrderRule`] without coupling
/// `datafusion-hash-grouped-order` to those crates.
pub trait GroupedOrderConsumer: Debug + Send + Sync {
    /// Inspect `node` and, if it can consume hash-grouped per-partition ordered
    /// input, return its [`GroupedOrderTarget`].
    fn match_consumer(&self, node: &dyn ExecutionPlan) -> Option<GroupedOrderTarget>;

    /// Whether floating partition keys already fold signed zero, as required
    /// by GroupValues. Other distinctions, including NaN payloads, are retained.
    fn partition_zeros_normalized(&self) -> bool {
        false
    }

    /// Replace `node`'s single child with `replacement`.
    ///
    /// The default implementation calls [`ExecutionPlan::replace_children`] with
    /// [`ChildrenPropertiesMode::Recompute`]. Consumers opting into
    /// [`GroupEmitOrder::Unordered`] should override this method to adopt
    /// `replacement` as a grouped input (`execute_grouped()`) and clear their
    /// cross-partition `required_input_ordering()` so DataFusion's
    /// `check_plan_tree_sanity` succeeds.
    fn rewrite_consumer(
        &self,
        node: Arc<dyn ExecutionPlan>,
        replacement: Arc<HashGroupedOrderExec>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let child: Arc<dyn ExecutionPlan> = replacement;
        node.replace_children(
            vec![child],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }
}

/// Built-in [`GroupedOrderConsumer`] matching DataFusion's partitioned
/// [`WindowAggExec`] and [`BoundedWindowAggExec`] operators.
#[derive(Debug, Default, Clone, Copy)]
pub struct WindowAggConsumer;

impl GroupedOrderConsumer for WindowAggConsumer {
    fn match_consumer(&self, node: &dyn ExecutionPlan) -> Option<GroupedOrderTarget> {
        let partition_by = window_partition_by(node)?;
        Some(GroupedOrderTarget {
            partition_by,
            emit_order: GroupEmitOrder::PartitionKeyOrder,
            partition_filter: None,
        })
    }
}

/// Physical optimizer rule that replaces `SortExec([partition_by..., order_by...])`
/// directly beneath registered partitioned consumers (by default,
/// [`WindowAggConsumer`]) with [`HashGroupedOrderExec`].
#[derive(Debug, Clone)]
pub struct HashGroupedOrderRule {
    config: HashGroupedOrderConfig,
    consumers: Vec<Arc<dyn GroupedOrderConsumer>>,
}

impl Default for HashGroupedOrderRule {
    fn default() -> Self {
        Self::new(HashGroupedOrderConfig {
            emit_order: GroupEmitOrder::PartitionKeyOrder,
            ..Default::default()
        })
    }
}

impl HashGroupedOrderRule {
    /// Create a rule with custom [`HashGroupedOrderConfig`] and the built-in
    /// [`WindowAggConsumer`].
    pub fn new(config: HashGroupedOrderConfig) -> Self {
        Self {
            config,
            consumers: vec![Arc::new(WindowAggConsumer)],
        }
    }

    /// Create a rule with only the explicitly provided consumers (omitting the
    /// built-in window consumer unless included).
    pub fn with_consumers(
        config: HashGroupedOrderConfig,
        consumers: Vec<Arc<dyn GroupedOrderConsumer>>,
    ) -> Self {
        Self { config, consumers }
    }

    /// Append an additional [`GroupedOrderConsumer`] (e.g., a `MATCH_RECOGNIZE`
    /// adapter) checked alongside existing consumers.
    pub fn with_consumer(mut self, consumer: Arc<dyn GroupedOrderConsumer>) -> Self {
        self.consumers.push(consumer);
        self
    }

    /// Rewrite this consumer only. A caller with ancestor ordering requirements
    /// can select the emission order separately for each edge in its plan.
    pub fn rewrite_node(
        &self,
        node: Arc<dyn ExecutionPlan>,
    ) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
        self.rewrite_node_with_order(node, false)
    }

    fn optimize_node(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        keep: bool,
        root_chain: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let children = plan.children();
        if children.is_empty() {
            return Ok(plan);
        }
        let required = plan.required_input_ordering();
        let preserved = plan.maintains_input_order();
        // Only single-partition limits observe a deterministic key order; multi-partition
        // per-partition `fetch` beneath an unordered coalesce stays unordered unless an
        // ordered ancestor sets `keep`.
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
                let child_preserves = preserved[i] || union_ordered;
                let child_root_chain = root_chain && child_preserves;
                let observe = required[i].is_some()
                    || ((keep || observes_limit) && child_preserves)
                    || (child_root_chain && child.output_ordering().is_some());
                self.optimize_node(Arc::clone(child), observe, child_root_chain)
            })
            .collect::<Result<Vec<_>>>()?;
        let plan = replace_children_if_necessary(plan, replacements)?;
        Ok(self
            .rewrite_node_with_order(plan, keep || observes_limit)?
            .data)
    }

    fn rewrite_node_with_order(
        &self,
        node: Arc<dyn ExecutionPlan>,
        keep: bool,
    ) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
        let Some((consumer, target)) = self
            .consumers
            .iter()
            .find_map(|c| c.match_consumer(node.as_ref()).map(|t| (c, t)))
        else {
            return Ok(Transformed::no(node));
        };
        if keep && target.emit_order == GroupEmitOrder::Unordered {
            return Ok(Transformed::no(node));
        }
        let partition_by = target.partition_by;
        if partition_by.is_empty() || node.children().len() != 1 {
            return Ok(Transformed::no(node));
        }
        let child = Arc::clone(node.children()[0]);
        let Some(sort_exec) = child.downcast_ref::<SortExec>() else {
            return Ok(Transformed::no(node));
        };
        // Do not replace a TopK fetch sort or a multi-partition coalescing
        // sort that changes output partition count.
        if sort_exec.fetch().is_some()
            // Spilled groups may evaluate their keys again during replay.
            || sort_exec.expr().iter().any(|key| is_volatile(&key.expr))
            || (!sort_exec.preserve_partitioning()
                && sort_exec.input().output_partitioning().partition_count() > 1)
        {
            return Ok(Transformed::no(node));
        }

        let sort_input = Arc::clone(sort_exec.input());
        // HashGroupedOrderExec buffers until EOF and advertises Bounded, which
        // would hide an unbounded input from DataFusion's PipelineChecker.
        if sort_input.boundedness().is_unbounded() {
            return Ok(Transformed::no(node));
        }
        // Already sorted input can stream directly into the original consumer.
        if sort_input
            .equivalence_properties()
            .ordering_satisfy(sort_exec.expr().iter().cloned())?
        {
            return Ok(Transformed::no(node));
        }
        if !consumer.partition_zeros_normalized() {
            for key in &partition_by {
                if datafusion::common::float_semantics::has_float_leaf(
                    &key.data_type(&sort_input.schema())?,
                ) {
                    return Ok(Transformed::no(node));
                }
            }
        }
        // Match the leading prefix of `sort_exec.expr()` against `partition_by`
        // (in any permutation).
        let sort_exprs = sort_exec.expr();
        if sort_exprs.len() < partition_by.len() {
            return Ok(Transformed::no(node));
        }

        let mut matched_part_exprs: Vec<Arc<dyn PhysicalExpr>> =
            Vec::with_capacity(partition_by.len());
        let mut matched_part_opts = Vec::with_capacity(partition_by.len());
        for se in sort_exprs.iter().take(partition_by.len()) {
            if partition_by.iter().any(|p| p.eq(&se.expr))
                && !matched_part_exprs.iter().any(|p| p.eq(&se.expr))
            {
                matched_part_exprs.push(Arc::clone(&se.expr));
                matched_part_opts.push(se.options);
            } else {
                return Ok(Transformed::no(node));
            }
        }

        let order_by: Vec<PhysicalSortExpr> = sort_exprs
            .iter()
            .skip(partition_by.len())
            .cloned()
            .collect();

        // Detect InputOrderHint::Linear when sort_input already satisfies order_by!
        let input_order_hint = if !order_by.is_empty()
            && sort_input
                .equivalence_properties()
                .ordering_satisfy(order_by.iter().cloned())?
        {
            InputOrderHint::Linear
        } else {
            InputOrderHint::Unsorted
        };

        let mut cfg = self.config.clone();
        cfg.emit_order = target.emit_order;
        cfg.input_order_hint = input_order_hint;

        let replacement = Arc::new(HashGroupedOrderExec::from_bound_keys(
            sort_input,
            matched_part_exprs,
            matched_part_opts,
            order_by,
            cfg,
            target.partition_filter,
        )?);

        // The producer declares the sort prefix's key order, which can differ
        // from PARTITION BY. Check the actual edge as DataFusion's sanity rule
        // does before replacing the existing distribution-preserving sort.
        if !replacement
            .input_distribution_requirements()
            .child_satisfaction(
                0,
                replacement.input().as_ref(),
                ChildSatisfactionOptions::new().with_allow_subset(true),
            )?
            .is_satisfied()
        {
            return Ok(Transformed::no(node));
        }

        let rewritten = consumer.rewrite_consumer(node, replacement)?;
        Ok(Transformed::yes(rewritten))
    }
}

impl PhysicalOptimizerRule for HashGroupedOrderRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let keep = plan.output_ordering().is_some();
        self.optimize_node(plan, keep, true)
    }

    fn name(&self) -> &str {
        "hash_grouped_order"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

fn window_partition_by(plan: &dyn ExecutionPlan) -> Option<Vec<Arc<dyn PhysicalExpr>>> {
    if let Some(w) = plan.downcast_ref::<BoundedWindowAggExec>() {
        return Some(w.window_expr().first()?.partition_by().to_vec());
    }
    if let Some(w) = plan.downcast_ref::<WindowAggExec>() {
        return Some(w.window_expr().first()?.partition_by().to_vec());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{ArrayRef, Int32Array};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::physical_plan::streaming::StreamingTableExec;
    use datafusion::physical_plan::test::TestPartitionStream;
    use datafusion::prelude::SessionContext;

    #[test]
    fn unordered_rewrite_respects_observed_ordering() -> Result<()> {
        use datafusion::physical_expr::expressions::Column;
        use datafusion::physical_expr_common::sort_expr::LexOrdering;
        use datafusion::physical_plan::aggregates::{
            AggregateExec, AggregateMode, PhysicalGroupBy,
        };
        use datafusion::physical_plan::buffer::BufferExec;
        use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
        use datafusion::physical_plan::limit::GlobalLimitExec;
        use datafusion::physical_plan::projection::ProjectionExec;

        #[derive(Debug)]
        struct UnorderedConsumer;

        impl GroupedOrderConsumer for UnorderedConsumer {
            fn match_consumer(
                &self,
                node: &dyn ExecutionPlan,
            ) -> Option<GroupedOrderTarget> {
                node.is::<BufferExec>().then(|| GroupedOrderTarget {
                    partition_by: vec![Arc::new(Column::new("p", 0))],
                    emit_order: GroupEmitOrder::Unordered,
                    partition_filter: None,
                })
            }
        }

        let batch = RecordBatch::try_from_iter([
            ("p", Arc::new(Int32Array::from(vec![2, 1])) as ArrayRef),
            ("seq", Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef),
        ])?;
        let schema = batch.schema();
        let source = Arc::new(TestPartitionStream::new_with_batches(vec![batch]));
        let input: Arc<dyn ExecutionPlan> = Arc::new(StreamingTableExec::try_new(
            Arc::clone(&schema),
            vec![source],
            None,
            [],
            false,
            None,
        )?);
        let p_ordering = LexOrdering::new([PhysicalSortExpr::new_default(Arc::new(
            Column::new("p", 0),
        ))])
        .unwrap();
        let p_seq_ordering = LexOrdering::new([
            PhysicalSortExpr::new_default(Arc::new(Column::new("p", 0))),
            PhysicalSortExpr::new_default(Arc::new(Column::new("seq", 1))),
        ])
        .unwrap();
        let sort = Arc::new(SortExec::new(p_ordering.clone(), Arc::clone(&input)));
        let consumer: Arc<dyn ExecutionPlan> = Arc::new(BufferExec::new(sort, 1024));
        let rule = HashGroupedOrderRule::with_consumers(
            Default::default(),
            vec![Arc::new(UnorderedConsumer)],
        );

        // Root projections preserve ordering both when the sort key remains
        // visible ("p") and when it is projected away post-OutputRequirements
        // ("seq").
        for (name, index, root_ordered) in [("p", 0, true), ("seq", 1, false)] {
            let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new(name, index));
            let plan: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
                vec![(column, name.to_string())],
                Arc::clone(&consumer),
            )?);
            assert_eq!(plan.output_ordering().is_some(), root_ordered);
            let optimized = rule.optimize(plan, &ConfigOptions::default())?;
            let consumer_input = optimized.children()[0].children()[0];
            assert!(consumer_input.is::<SortExec>());
            assert!(!consumer_input.is::<HashGroupedOrderExec>());
        }

        // Order-breaking AggregateExec allows Unordered rewrite.
        let agg: Arc<dyn ExecutionPlan> = Arc::new(AggregateExec::try_new(
            AggregateMode::Single,
            PhysicalGroupBy::new_single(vec![(
                Arc::new(Column::new("seq", 1)),
                "seq".to_string(),
            )]),
            vec![],
            vec![],
            Arc::clone(&consumer),
            Arc::clone(&schema),
        )?);
        assert_eq!(agg.maintains_input_order(), vec![false]);
        let optimized_agg = rule.optimize(agg, &ConfigOptions::default())?;
        assert!(optimized_agg.children()[0].children()[0].is::<HashGroupedOrderExec>());

        // OFFSET without LIMIT observes input ordering even beneath an
        // order-breaking ancestor; a zero-skip/no-fetch limit does not.
        for (skip, expected_sort) in [(1, true), (0, false)] {
            let limit: Arc<dyn ExecutionPlan> =
                Arc::new(GlobalLimitExec::new(Arc::clone(&consumer), skip, None));
            assert!(limit.fetch().is_none());
            let plan: Arc<dyn ExecutionPlan> =
                Arc::new(CoalescePartitionsExec::new(limit));
            let optimized = rule.optimize(plan, &ConfigOptions::default())?;
            let consumer_input = optimized.children()[0].children()[0].children()[0];
            assert_eq!(consumer_input.is::<SortExec>(), expected_sort);
            assert_eq!(consumer_input.is::<HashGroupedOrderExec>(), !expected_sort);
        }

        // Asymmetric UnionExec: child 0 has stricter ordering [p, seq] than the
        // union meet [p], so maintains_input_order() is [false, true], yet
        // child 0 still contributes to the union's observed ordering.
        let strict_consumer: Arc<dyn ExecutionPlan> = Arc::new(BufferExec::new(
            Arc::new(SortExec::new(p_seq_ordering, Arc::clone(&input))),
            1024,
        ));
        let narrow_sibling: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new(p_ordering, Arc::clone(&input)));
        let union = UnionExec::try_new(vec![strict_consumer, narrow_sibling])?;
        assert!(union.output_ordering().is_some());
        assert_eq!(union.maintains_input_order(), vec![false, true]);
        let optimized_union =
            rule.optimize(Arc::clone(&union), &ConfigOptions::default())?;
        assert!(optimized_union.children()[0].children()[0].is::<SortExec>());
        let unordered_union: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(union));
        let optimized_unordered_union =
            rule.optimize(unordered_union, &ConfigOptions::default())?;
        assert!(
            optimized_unordered_union.children()[0].children()[0].children()[0]
                .is::<HashGroupedOrderExec>()
        );
        Ok(())
    }

    #[tokio::test]
    async fn window_sort_requires_bounded_input_for_rewrite() -> Result<()> {
        let ctx = SessionContext::new();
        let batch = RecordBatch::try_from_iter([
            ("p", Arc::new(Int32Array::from(vec![2, 1])) as ArrayRef),
            ("seq", Arc::new(Int32Array::from(vec![2, 1])) as ArrayRef),
        ])?;
        ctx.register_batch("ticks", batch)?;
        let mut window = ctx
            .sql("SELECT ROW_NUMBER() OVER (PARTITION BY p ORDER BY seq) FROM ticks")
            .await?
            .create_physical_plan()
            .await?;
        while window_partition_by(window.as_ref()).is_none() {
            window = Arc::clone(window.children()[0]);
        }
        let sort = window.children()[0]
            .downcast_ref::<SortExec>()
            .expect("window sort");
        let schema = sort.input().schema();
        let source = Arc::new(TestPartitionStream::new_with_batches(vec![
            RecordBatch::new_empty(Arc::clone(&schema)),
        ]));
        for infinite in [false, true] {
            let input = StreamingTableExec::try_new(
                Arc::clone(&schema),
                vec![source.clone()],
                None,
                [],
                infinite,
                None,
            )?;
            let sorted = SortExec::new(sort.expr().clone(), Arc::new(input));
            let plan = replace_children_if_necessary(
                Arc::clone(&window),
                vec![Arc::new(sorted)],
            )?;
            let result = HashGroupedOrderRule::default().rewrite_node(plan)?;
            assert_eq!(result.transformed, !infinite);
            assert_eq!(result.data.children()[0].is::<SortExec>(), infinite);
        }
        Ok(())
    }
}
