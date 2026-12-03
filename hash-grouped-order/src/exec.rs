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

//! Standalone Apache DataFusion [`ExecutionPlan`]: [`HashGroupedOrderExec`].

use std::fmt::{self, Formatter};
use std::sync::Arc;

use datafusion::arrow::compute::SortOptions;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{Result, internal_err, plan_err};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{Partitioning, PhysicalExpr};
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_expr_common::sort_expr::{
    LexOrdering, LexRequirement, OrderingRequirements, PhysicalSortExpr,
    PhysicalSortRequirement,
};
use datafusion::physical_plan::execution_plan::{
    Boundedness, CardinalityEffect, EmissionType, PlanProperties, Statistics,
};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::statistics::{ChildStats, StatisticsArgs};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, Distribution, ExecutionPlan,
    ExecutionPlanProperties, InputDistributionRequirements, ReplaceChildrenOptions,
    apply_expression_roots,
};
use futures::TryStreamExt;

use crate::config::{GroupEmitOrder, HashGroupedOrderConfig, InputOrderHint};
use crate::filter::PartitionMaskExtractor;
use crate::metrics::HashGroupedOrderMetrics;
use crate::stream::{HashGroupedOrderStream, SendableGroupedBatchStream};

mod float_key;
mod payload;
#[cfg(feature = "proto")]
pub(crate) use float_key::CanonicalFloatKey;
pub(crate) use payload::PayloadProjection;
#[cfg(feature = "proto")]
pub(crate) use payload::RestoreFilter;

/// DataFusion physical operator that groups rows by `partition_by` via hashing
/// and orders each surviving logical partition independently by `order_by` in
/// L1 cache, avoiding a full `O(N log N)` global `SortExec(partition_by, order_by)`.
///
/// # Range-Partitioned Input Support
///
/// [`Self::input_distribution_requirements`] declares
/// [`Distribution::KeyPartitioned`] (never the deprecated `HashPartitioned`), so
/// DataFusion's `EnforceDistribution` natively accepts both `Partitioning::Hash`
/// and `Partitioning::Range` inputs (including subset key partitioning and
/// key-preserving single-column range transforms) without injecting a redundant
/// `RepartitionExec`. Because each physical partition is processed independently,
/// `output_partitioning()` preserves `Partitioning::Range` intact downstream,
/// and default partition key sort options automatically align with an incoming
/// `Partitioning::Range`'s ordering when [`GroupEmitOrder::PartitionKeyOrder`]
/// is used.
///
/// # Protobuf Registration
///
/// With the `proto` feature enabled, register decoders via
/// `crate::proto::register_proto` or `crate::proto::register_session_proto`
/// rather than calling `ExtensionPlanFromProto::register_proto` on
/// [`HashGroupedOrderExec`] alone, so the internal canonical float grouping key
/// expression decoder is registered alongside the operator.
#[derive(Debug, Clone)]
pub struct HashGroupedOrderExec {
    input: Arc<dyn ExecutionPlan>,
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    partition_sort_options: Vec<SortOptions>,
    order_by: Vec<PhysicalSortExpr>,
    config: HashGroupedOrderConfig,
    filter: Option<Arc<dyn PartitionMaskExtractor>>,
    payload: Option<Arc<PayloadProjection>>,
    metrics_set: ExecutionPlanMetricsSet,
    cache: Arc<PlanProperties>,
}

impl HashGroupedOrderExec {
    /// Create a new [`HashGroupedOrderExec`].
    ///
    /// `partition_by` must be non-empty (empty `PARTITION BY` has only a single
    /// logical partition and should use `SortExec` directly).
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        partition_by: Vec<Arc<dyn PhysicalExpr>>,
        order_by: Vec<PhysicalSortExpr>,
        config: HashGroupedOrderConfig,
    ) -> Result<Self> {
        let partition_sort_options =
            default_partition_sort_options(&input, &partition_by);
        Self::try_new_with_sort_options(
            input,
            partition_by,
            partition_sort_options,
            order_by,
            config,
            None,
        )
    }

    /// Construct with explicit partition key [`SortOptions`] (used when
    /// [`GroupEmitOrder::PartitionKeyOrder`] must match a specific downstream
    /// `SortOptions` such as `DESC` or `NULLS FIRST`) and optional pruning filter.
    pub fn try_new_with_sort_options(
        input: Arc<dyn ExecutionPlan>,
        partition_by: Vec<Arc<dyn PhysicalExpr>>,
        partition_sort_options: Vec<SortOptions>,
        order_by: Vec<PhysicalSortExpr>,
        config: HashGroupedOrderConfig,
        filter: Option<Arc<dyn PartitionMaskExtractor>>,
    ) -> Result<Self> {
        // Standalone groups fold all NaN payloads. Exposing that operation as a
        // physical expression makes distribution, advertised ordering and the
        // external spill sort agree, while gathered columns retain their bits.
        let keys = partition_by
            .into_iter()
            .map(|key| float_key::for_standalone(key, &input.schema()))
            .collect::<Result<_>>()?;
        Self::from_bound_keys(
            input,
            keys,
            partition_sort_options,
            order_by,
            config,
            filter,
        )
    }

    fn require_bounded(input: &Arc<dyn ExecutionPlan>) -> Result<()> {
        if !matches!(input.boundedness(), Boundedness::Bounded) {
            return plan_err!("HashGroupedOrderExec requires bounded input");
        }
        Ok(())
    }

    fn check_filter_columns(
        input: &Arc<dyn ExecutionPlan>,
        filter: &dyn PartitionMaskExtractor,
    ) -> Result<()> {
        let width = input.schema().fields().len();
        for col in filter.referenced_columns() {
            if col >= width {
                return plan_err!(
                    "HashGroupedOrderExec PartitionMaskExtractor references column {col} out of bounds for schema width {width}"
                );
            }
        }
        Ok(())
    }

    pub(crate) fn from_bound_keys(
        input: Arc<dyn ExecutionPlan>,
        partition_by: Vec<Arc<dyn PhysicalExpr>>,
        partition_sort_options: Vec<SortOptions>,
        order_by: Vec<PhysicalSortExpr>,
        config: HashGroupedOrderConfig,
        filter: Option<Arc<dyn PartitionMaskExtractor>>,
    ) -> Result<Self> {
        Self::from_bound_keys_with_payload(
            input,
            partition_by,
            partition_sort_options,
            order_by,
            config,
            filter,
            None,
        )
    }

    pub(crate) fn from_bound_keys_with_payload(
        input: Arc<dyn ExecutionPlan>,
        partition_by: Vec<Arc<dyn PhysicalExpr>>,
        partition_sort_options: Vec<SortOptions>,
        order_by: Vec<PhysicalSortExpr>,
        config: HashGroupedOrderConfig,
        filter: Option<Arc<dyn PartitionMaskExtractor>>,
        payload: Option<PayloadProjection>,
    ) -> Result<Self> {
        Self::require_bounded(&input)?;
        if partition_by.is_empty() {
            return plan_err!(
                "HashGroupedOrderExec requires at least one PARTITION BY expression"
            );
        }
        let input_schema = input.schema();
        for expr in &partition_by {
            expr.data_type(input_schema.as_ref())?;
        }
        for se in &order_by {
            se.expr.data_type(input_schema.as_ref())?;
        }
        if partition_by.iter().any(is_volatile) {
            return plan_err!(
                "HashGroupedOrderExec does not support volatile PARTITION BY expressions"
            );
        }
        // Spill replay re-evaluates ordering expressions from the raw input.
        if order_by.iter().any(|se| is_volatile(&se.expr)) {
            return plan_err!(
                "HashGroupedOrderExec does not support volatile ORDER BY expressions"
            );
        }
        if partition_by.len() != partition_sort_options.len() {
            return plan_err!(
                "HashGroupedOrderExec partition_by length {} != partition_sort_options length {}",
                partition_by.len(),
                partition_sort_options.len()
            );
        }
        config.validate()?;
        if let Some(f) = &filter {
            Self::check_filter_columns(&input, f.as_ref())?;
        }
        let payload = payload.map(Arc::new);
        let cache = Arc::new(Self::compute_properties(
            &input,
            &partition_by,
            &partition_sort_options,
            &order_by,
            &config,
            payload.as_deref(),
        )?);
        Ok(Self {
            input,
            partition_by,
            partition_sort_options,
            order_by,
            config,
            filter,
            payload,
            metrics_set: ExecutionPlanMetricsSet::new(),
            cache,
        })
    }

    /// Attach a pluggable whole-partition presence pruning filter.
    pub fn with_partition_filter(
        mut self,
        filter: Arc<dyn PartitionMaskExtractor>,
    ) -> Result<Self> {
        Self::check_filter_columns(&self.input, filter.as_ref())?;
        self.filter = Some(filter);
        Ok(self)
    }

    /// Override [`GroupEmitOrder`] and recompute [`PlanProperties`].
    pub fn with_emit_order(mut self, emit_order: GroupEmitOrder) -> Result<Self> {
        self.config.emit_order = emit_order;
        self.cache = Arc::new(Self::compute_properties(
            &self.input,
            &self.partition_by,
            &self.partition_sort_options,
            &self.order_by,
            &self.config,
            self.payload.as_deref(),
        )?);
        Ok(self)
    }

    /// Override [`InputOrderHint`]; output [`PlanProperties`] are unchanged.
    pub fn with_input_order_hint(mut self, hint: InputOrderHint) -> Result<Self> {
        self.config.input_order_hint = hint;
        Ok(self)
    }

    /// Child execution plan.
    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    /// Partition key expressions.
    pub fn partition_by(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.partition_by
    }

    /// Partition key sort options (used when [`GroupEmitOrder::PartitionKeyOrder`]
    /// is enabled).
    pub fn partition_sort_options(&self) -> &[SortOptions] {
        &self.partition_sort_options
    }

    /// Intra-partition ordering expressions.
    pub fn order_by(&self) -> &[PhysicalSortExpr] {
        &self.order_by
    }

    /// Active operator configuration.
    pub fn config(&self) -> &HashGroupedOrderConfig {
        &self.config
    }

    /// Optional whole-partition presence filter.
    pub fn partition_filter(&self) -> Option<&Arc<dyn PartitionMaskExtractor>> {
        self.filter.as_ref()
    }

    #[cfg(feature = "proto")]
    pub(crate) fn payload(&self) -> Option<&PayloadProjection> {
        self.payload.as_deref()
    }

    /// Execute one physical partition and yield [`crate::GroupedBatch`] items
    /// carrying explicit [`crate::PartitionRange`] boundaries so downstream
    /// operators (such as `MATCH_RECOGNIZE`) avoid re-scanning `PARTITION BY` keys.
    pub fn execute_grouped(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableGroupedBatchStream> {
        self.execute_grouped_with_needed_columns(partition, context, None)
    }

    /// Like [`Self::execute_grouped`], allowing a grouped-range consumer to
    /// declare which output columns it actually reads (`needed[col] == true`).
    ///
    /// Columns marked `false` that are not needed for an open cross-batch
    /// partition continuation may be filled with O(1) schema-valid placeholder
    /// arrays instead of being randomly gathered across retained batches.
    pub fn execute_grouped_with_needed_columns(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
        needed_columns: Option<Vec<bool>>,
    ) -> Result<SendableGroupedBatchStream> {
        let needed_columns = if self.payload.is_some() {
            None
        } else {
            if let Some(ref cols) = needed_columns
                && cols.len() != self.input.schema().fields().len()
            {
                return internal_err!(
                    "HashGroupedOrderExec needed_columns length {} != input schema width {}",
                    cols.len(),
                    self.input.schema().fields().len()
                );
            }
            needed_columns
        };
        let input_stream = self.input.execute(partition, Arc::clone(&context))?;
        let metrics = HashGroupedOrderMetrics::new(&self.metrics_set, partition);
        let stream = HashGroupedOrderStream::new(
            input_stream,
            self.partition_by.clone(),
            self.partition_sort_options.clone(),
            self.order_by.clone(),
            self.config.clone(),
            self.filter.clone(),
            needed_columns,
            metrics,
            context,
            partition,
        );
        match &self.payload {
            Some(payload) => Ok(payload.restore_stream(Box::pin(stream))),
            None => Ok(Box::pin(stream)),
        }
    }

    fn compute_properties(
        input: &Arc<dyn ExecutionPlan>,
        partition_by: &[Arc<dyn PhysicalExpr>],
        partition_sort_options: &[SortOptions],
        order_by: &[PhysicalSortExpr],
        config: &HashGroupedOrderConfig,
        payload: Option<&PayloadProjection>,
    ) -> Result<PlanProperties> {
        let mut eq_properties = input.equivalence_properties().clone();
        match config.emit_order {
            GroupEmitOrder::Unordered => {
                // Distinct partitions leave in arbitrary hash order; clear
                // inherited cross-partition orderings while keeping constants
                // and functional equivalence classes intact.
                eq_properties.clear_orderings();
            }
            GroupEmitOrder::PartitionKeyOrder => {
                let mut full_sort =
                    Vec::with_capacity(partition_by.len() + order_by.len());
                for (expr, &options) in partition_by.iter().zip(partition_sort_options) {
                    full_sort.push(PhysicalSortExpr::new(Arc::clone(expr), options));
                }
                for se in order_by {
                    if !full_sort.iter().any(|existing| existing.expr.eq(&se.expr)) {
                        full_sort.push(se.clone());
                    }
                }
                if let Some(ordering) = LexOrdering::new(full_sort) {
                    eq_properties.reorder(ordering)?;
                }
            }
        }

        // Preserve input partitioning (including Partitioning::Hash AND
        // Partitioning::Range!) since rows never cross physical partitions.
        let partitioning = if let Some(payload) = payload {
            let mapping = payload
                .projector
                .projection()
                .projection_mapping(&input.schema())?;
            let partitioning = input
                .output_partitioning()
                .project(&mapping, &eq_properties);
            eq_properties = eq_properties
                .project(&mapping, Arc::clone(payload.projector.output_schema()));
            partitioning
        } else {
            input.output_partitioning().clone()
        };
        Ok(PlanProperties::new(
            eq_properties,
            partitioning,
            EmissionType::Final,
            Boundedness::Bounded,
        ))
    }
}

/// Align default partition key [`SortOptions`] with an incoming
/// [`Partitioning::Range`] when its expressions match `partition_by`, preserving
/// cross-partition range monotonicity under [`GroupEmitOrder::PartitionKeyOrder`].
fn default_partition_sort_options(
    input: &Arc<dyn ExecutionPlan>,
    partition_by: &[Arc<dyn PhysicalExpr>],
) -> Vec<SortOptions> {
    if let Partitioning::Range(range) = input.output_partitioning() {
        let range_ordering = range.ordering();
        return partition_by
            .iter()
            .map(|expr| {
                range_ordering
                    .iter()
                    .find(|se| se.expr.eq(expr))
                    .map(|se| se.options)
                    .unwrap_or_default()
            })
            .collect();
    }
    vec![SortOptions::default(); partition_by.len()]
}

impl DisplayAs for HashGroupedOrderExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
        let part_exprs: Vec<String> =
            self.partition_by.iter().map(|e| format!("{e}")).collect();
        let ord_exprs: Vec<String> =
            self.order_by.iter().map(|e| format!("{e}")).collect();
        let emit_label = match self.config.emit_order {
            GroupEmitOrder::Unordered => "unordered",
            GroupEmitOrder::PartitionKeyOrder => "partition_key_order",
        };
        let input_label = match self.config.input_order_hint {
            InputOrderHint::Unsorted => "unsorted",
            InputOrderHint::Linear => "linear",
        };
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "HashGroupedOrderExec: partition=[{}], order=[{}], emit={emit_label}, input={input_label}",
                    part_exprs.join(", "),
                    ord_exprs.join(", "),
                )?;
                if let Some(filter) = &self.filter {
                    write!(f, ", prune=[{}]", filter.display_summary())?;
                }
            }
            DisplayFormatType::TreeRender => {
                writeln!(f, "partition=[{}]", part_exprs.join(", "))?;
                writeln!(f, "order=[{}]", ord_exprs.join(", "))?;
                writeln!(f, "emit={emit_label}")?;
                writeln!(f, "input={input_label}")?;
                if let Some(filter) = &self.filter {
                    writeln!(f, "prune=[{}]", filter.display_summary())?;
                }
            }
        }
        if self.payload.is_some() {
            write!(
                f,
                ", payload_columns={}/{}",
                self.input.schema().fields().len(),
                self.schema().fields().len()
            )?;
        }
        Ok(())
    }
}

impl ExecutionPlan for HashGroupedOrderExec {
    fn name(&self) -> &'static str {
        "HashGroupedOrderExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        // KeyPartitioned natively accepts both Partitioning::Hash and
        // Partitioning::Range with exact, equivalent, or strict subset keys.
        InputDistributionRequirements::new(vec![Distribution::KeyPartitioned(
            self.partition_by.clone(),
        )])
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        match self.config.input_order_hint {
            InputOrderHint::Unsorted => vec![None],
            InputOrderHint::Linear => {
                let reqs: Vec<PhysicalSortRequirement> = self
                    .order_by
                    .iter()
                    .map(|se| {
                        PhysicalSortRequirement::new(
                            Arc::clone(&se.expr),
                            Some(se.options),
                        )
                    })
                    .collect();
                vec![LexRequirement::new(reqs).map(OrderingRequirements::new)]
            }
        }
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false]
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        if self.filter.is_some() {
            CardinalityEffect::LowerEqual
        } else {
            CardinalityEffect::Equal
        }
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        let ord_exprs = self.order_by.iter().map(|se| &se.expr);
        let restored = self.payload.iter().flat_map(|payload| {
            payload.projector.projection().iter().map(|col| &col.expr)
        });
        apply_expression_roots(
            self.partition_by.iter().chain(ord_exprs).chain(restored),
            f,
        )
    }

    fn replace_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
        options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return internal_err!(
                "HashGroupedOrderExec expected 1 child, got {}",
                children.len()
            );
        }
        let input = children.swap_remove(0);
        Self::require_bounded(&input)?;
        if input.schema() != self.input.schema() {
            return internal_err!(
                "HashGroupedOrderExec replacement must preserve the bound input schema"
            );
        }
        let mut config = self.config.clone();
        if config.input_order_hint == InputOrderHint::Linear
            && !input
                .equivalence_properties()
                .ordering_satisfy(self.order_by.iter().cloned())?
        {
            config.input_order_hint = InputOrderHint::Unsorted;
        }
        let cache = match options.children_properties {
            ChildrenPropertiesMode::Keep => Arc::clone(&self.cache),
            ChildrenPropertiesMode::Recompute => Arc::new(Self::compute_properties(
                &input,
                &self.partition_by,
                &self.partition_sort_options,
                &self.order_by,
                &config,
                self.payload.as_deref(),
            )?),
        };
        Ok(Arc::new(Self {
            input,
            partition_by: self.partition_by.clone(),
            partition_sort_options: self.partition_sort_options.clone(),
            order_by: self.order_by.clone(),
            config,
            filter: self.filter.clone(),
            payload: self.payload.clone(),
            metrics_set: ExecutionPlanMetricsSet::new(),
            cache,
        }))
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let grouped = self.execute_grouped(partition, context)?;
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            grouped.schema(),
            grouped.map_ok(|item| item.batch),
        )))
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        let [child] = input_stats else {
            return internal_err!(
                "HashGroupedOrderExec expected statistics for 1 child, got {}",
                input_stats.len()
            );
        };
        if self.filter.is_none() && self.payload.is_none() {
            return Ok(Arc::clone(child));
        }
        let mut stats = child.as_ref().clone();
        if self.filter.is_some() {
            stats = stats.to_inexact();
        }
        if let Some(payload) = &self.payload {
            stats = payload
                .projector
                .projection()
                .project_statistics_with_input_schema(
                    stats,
                    self.input().schema().as_ref(),
                    &self.schema(),
                )?;
        }
        Ok(Arc::new(stats))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics_set.clone_inner())
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto::protobuf::PhysicalPlanNode>> {
        // Destructure exhaustively so adding a field to HashGroupedOrderExec
        // requires either serializing it or explicitly marking it derived.
        let Self {
            input: _,
            partition_by: _,
            partition_sort_options: _,
            order_by: _,
            config: _,
            filter: _,
            payload: _,
            // Runtime metrics are fresh per execution instance.
            metrics_set: _,
            // Derived plan properties are recomputed on decode.
            cache: _,
        } = self;
        crate::proto::encode_hash_grouped_order_exec(self, ctx).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::DataFusionError;
    use datafusion::functions::core::file_row_index;
    use datafusion::physical_expr::ScalarFunctionExpr;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_plan::empty::EmptyExec;

    #[test]
    fn rejects_unbounded_input_on_construction_and_replacement() -> Result<()> {
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::physical_plan::streaming::StreamingTableExec;
        use datafusion::physical_plan::test::TestPartitionStream;

        let schema = Arc::new(Schema::new(vec![Field::new("p", DataType::Int32, false)]));
        let source = TestPartitionStream::new_with_batches(vec![RecordBatch::new_empty(
            Arc::clone(&schema),
        )]);
        let unbounded: Arc<dyn ExecutionPlan> = Arc::new(StreamingTableExec::try_new(
            Arc::clone(&schema),
            vec![Arc::new(source)],
            None,
            [],
            true,
            None,
        )?);
        let build = |input| {
            HashGroupedOrderExec::try_new(
                input,
                vec![Arc::new(Column::new("p", 0))],
                vec![],
                HashGroupedOrderConfig::default(),
            )
        };
        let bounded = Arc::new(build(Arc::new(EmptyExec::new(schema)))?);
        let mut errors = vec![build(Arc::clone(&unbounded)).unwrap_err()];
        for mode in [
            ChildrenPropertiesMode::Keep,
            ChildrenPropertiesMode::Recompute,
        ] {
            errors.push(
                Arc::clone(&bounded)
                    .replace_children(
                        vec![Arc::clone(&unbounded)],
                        ReplaceChildrenOptions::new(mode),
                    )
                    .unwrap_err(),
            );
        }
        for error in errors {
            assert!(matches!(
                error,
                DataFusionError::Plan(msg) if msg.contains("bounded input")
            ));
        }
        Ok(())
    }

    #[test]
    fn rejects_volatile_partition_and_order_keys() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("p", DataType::Int32, false)]));
        let key: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::try_new(
            file_row_index(),
            vec![],
            &schema,
            Arc::default(),
        )?);
        let err = HashGroupedOrderExec::try_new(
            Arc::new(EmptyExec::new(Arc::clone(&schema))),
            vec![Arc::clone(&key)],
            vec![],
            HashGroupedOrderConfig::default(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            DataFusionError::Plan(msg) if msg.contains("volatile PARTITION BY")
        ));
        let err = HashGroupedOrderExec::try_new(
            Arc::new(EmptyExec::new(schema)),
            vec![Arc::new(Column::new("p", 0))],
            vec![PhysicalSortExpr::new_default(key)],
            HashGroupedOrderConfig::default(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            DataFusionError::Plan(msg) if msg.contains("volatile ORDER BY")
        ));
        Ok(())
    }

    #[test]
    fn cardinality_effect_reflects_filter_presence() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("p", DataType::Int32, false)]));
        let base = HashGroupedOrderExec::try_new(
            Arc::new(EmptyExec::new(schema)),
            vec![Arc::new(Column::new("p", 0))],
            vec![],
            HashGroupedOrderConfig::default(),
        )?;
        assert!(matches!(
            base.cardinality_effect(),
            CardinalityEffect::Equal
        ));

        let filtered = base.with_partition_filter(
            crate::filter::BoundedPartitionFilter::wrap(None, 2, None).unwrap(),
        )?;
        assert!(matches!(
            filtered.cardinality_effect(),
            CardinalityEffect::LowerEqual
        ));
        Ok(())
    }
}
