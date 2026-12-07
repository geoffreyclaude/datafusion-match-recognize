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

//! Causal and bounded-lookahead windows over the matcher's contiguous
//! selected-row stream.
//!
//! Only the current match survives a batch boundary. Navigation keeps row
//! indices within a batch and materializes just its bounded carry afterwards;
//! bounded `NEXT(..., k)` windows retain at most `k` compacted tail rows.

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use crate::execution::common::decimal::DecimalAverager;
use datafusion::arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, BooleanArray, BooleanBufferBuilder,
    ByteView, Decimal128Array, FixedSizeListArray, Float64Array, GenericByteViewArray,
    GenericStringBuilder, Int32Array, Int64Array, LargeListArray, LargeStringArray,
    ListArray, MAX_INLINE_VIEW_LEN, MapArray, OffsetSizeTrait, PrimitiveArray,
    StringArray, StringViewArray, StringViewBuilder, StructArray, UInt64Array,
    new_null_array,
};
use datafusion::arrow::buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use datafusion::arrow::compute::{cast, concat, concat_batches, take};
use datafusion::arrow::datatypes::{
    ByteViewType, DataType, Decimal128Type, Schema, SchemaRef,
};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{
    Result, ScalarValue, exec_err, internal_datafusion_err, tree_node::TreeNodeRecursion,
};
use datafusion::execution::{
    TaskContext,
    memory_pool::{MemoryConsumer, MemoryReservation},
};
use datafusion::logical_expr::ColumnarValue;
use datafusion::physical_expr::window::WindowExpr;
use datafusion::physical_expr::{
    Distribution, LexRequirement, OrderingRequirements, PhysicalExpr,
    PhysicalSortRequirement, expressions::Column, projection::ProjectionMapping,
};
use datafusion::physical_plan::execution_plan::CardinalityEffect;
use datafusion::physical_plan::metrics::{
    BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet, RecordOutput,
};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
#[cfg(feature = "proto")]
use datafusion::physical_plan::{
    ChildrenPropertiesMode, InputDistributionRequirements, ReplaceChildrenOptions,
};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
    SendableRecordBatchStream,
};
use futures::StreamExt;

use crate::functions::navigation_common::LogicalAnchor;

mod admission;
pub(crate) use admission::{MatchWindow, plan, wrap_cow};

/// Maximum physical shift or logical `LAST` offset admitted to streaming windows.
/// Bounds the navigation scalar carry and the `NEXT` tail lookahead buffer.
const MAX_STREAMING_SHIFT_OFFSET: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Operation {
    Count,
    Sum,
    Avg,
    Min,
    Max,
    First(usize),
    Last(usize),
    ShiftPrev {
        anchor: Option<LogicalAnchor>,
        offset: usize,
    },
    ShiftNext {
        anchor: Option<LogicalAnchor>,
        offset: usize,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct Measure {
    op: Operation,
    value: Arc<dyn PhysicalExpr>,
    pub(crate) mask: Option<Arc<dyn PhysicalExpr>>,
    output: DataType,
    default_value: Option<ScalarValue>,
}

/// Linear running measures on already contiguous matches; never groups or sorts.
#[derive(Debug)]
pub(crate) struct StreamingMatchWindowExec {
    input: Arc<dyn ExecutionPlan>,
    exprs: Vec<Arc<dyn WindowExpr>>,
    measures: Vec<Measure>,
    keys: Vec<usize>,
    mn: usize,
    seq: usize,
    unmatched: bool,
    unordered_grouped: bool,
    metrics: ExecutionPlanMetricsSet,
    cache: Arc<PlanProperties>,
}

impl StreamingMatchWindowExec {
    #[cfg(test)]
    pub(crate) fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    #[cfg(test)]
    pub(crate) fn window_expr(&self) -> &[Arc<dyn WindowExpr>] {
        &self.exprs
    }

    pub(crate) fn with_unordered_grouped(&self) -> Result<Arc<Self>> {
        Self::new_with_flags(
            Arc::clone(&self.input),
            self.exprs.clone(),
            self.measures.clone(),
            self.keys.clone(),
            self.mn,
            self.seq,
            self.unmatched,
            true,
        )
        .map(Arc::new)
    }

    pub(crate) fn input_uses_unordered_grouped_matcher(&self) -> bool {
        fn walk(plan: &dyn ExecutionPlan) -> bool {
            if let Some(m) = plan
                .downcast_ref::<crate::execution::physical::MatchRecognizePatternExec>()
            {
                return m.uses_unordered_grouped_input();
            }
            if plan.is::<datafusion::physical_plan::projection::ProjectionExec>()
                || plan.is::<datafusion::physical_plan::filter::FilterExec>()
                || plan.is::<StreamingMatchWindowExec>()
            {
                return plan.children().first().is_some_and(|c| walk(c.as_ref()));
            }
            false
        }
        walk(self.input.as_ref())
    }

    fn new(
        input: Arc<dyn ExecutionPlan>,
        exprs: Vec<Arc<dyn WindowExpr>>,
        measures: Vec<Measure>,
        keys: Vec<usize>,
        mn: usize,
        seq: usize,
        unmatched: bool,
    ) -> Result<Self> {
        Self::new_with_flags(input, exprs, measures, keys, mn, seq, unmatched, false)
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn new_with_flags(
        input: Arc<dyn ExecutionPlan>,
        exprs: Vec<Arc<dyn WindowExpr>>,
        measures: Vec<Measure>,
        keys: Vec<usize>,
        mn: usize,
        seq: usize,
        unmatched: bool,
        unordered_grouped: bool,
    ) -> Result<Self> {
        let mut fields = input.schema().fields().to_vec();
        fields.extend(
            exprs
                .iter()
                .map(|e| e.field())
                .collect::<Result<Vec<_>>>()?,
        );
        let schema = Arc::new(Schema::new_with_metadata(
            fields,
            input.schema().metadata().clone(),
        ));
        let mapping = ProjectionMapping::from_indices(
            &(0..input.schema().fields().len()).collect::<Vec<_>>(),
            &input.schema(),
        )?;
        let eq = input.equivalence_properties().project(&mapping, schema);
        let cache = input.properties().as_ref().clone().with_eq_properties(eq);
        Ok(Self {
            input,
            exprs,
            measures,
            keys,
            mn,
            seq,
            unmatched,
            unordered_grouped,
            metrics: ExecutionPlanMetricsSet::new(),
            cache: Arc::new(cache),
        })
    }

    #[cfg(feature = "proto")]
    pub(crate) fn exprs(&self) -> &[Arc<dyn WindowExpr>] {
        &self.exprs
    }

    #[cfg(feature = "proto")]
    pub(crate) fn measures(&self) -> &[Measure] {
        &self.measures
    }

    #[cfg(feature = "proto")]
    pub(crate) fn keys(&self) -> &[usize] {
        &self.keys
    }

    #[cfg(feature = "proto")]
    pub(crate) fn mn(&self) -> usize {
        self.mn
    }

    #[cfg(feature = "proto")]
    pub(crate) fn seq(&self) -> usize {
        self.seq
    }

    #[cfg(feature = "proto")]
    pub(crate) fn unmatched(&self) -> bool {
        self.unmatched
    }

    #[cfg(feature = "proto")]
    pub(crate) fn unordered_grouped(&self) -> bool {
        self.unordered_grouped
    }
}

impl DisplayAs for StreamingMatchWindowExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "StreamingMatchWindowExec: exprs=[{}]",
            self.exprs
                .iter()
                .map(|e| e.name())
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

impl ExecutionPlan for StreamingMatchWindowExec {
    fn name(&self) -> &str {
        "StreamingMatchWindowExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        datafusion::physical_plan::apply_expression_roots(
            self.measures
                .iter()
                .flat_map(|m| std::iter::once(&m.value).chain(m.mask.iter()))
                .chain(self.exprs.iter().flat_map(|e| {
                    e.partition_by()
                        .iter()
                        .chain(e.order_by().iter().map(|s| &s.expr))
                })),
            f,
        )
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn required_input_distribution(&self) -> Vec<Distribution> {
        // Mirror `required_input_ordering()`: `MatchRecognizePatternExec`
        // already enforces partition locality and `admission.rs` ensures no
        // repartitionable operator sits between it and this window under
        // `WITH UNMATCHED ROWS`. Requiring `KeyPartitioned` without an input
        // ordering would let `EnforceDistribution` / `EnsureRequirements`
        // insert an unordered `RepartitionExec` below this node and scramble
        // match contiguity.
        if self.unmatched || self.unordered_grouped {
            return vec![Distribution::UnspecifiedDistribution];
        }
        vec![if self.keys.is_empty() {
            Distribution::SinglePartition
        } else {
            let schema = self.input.schema();
            let exprs = self
                .keys
                .iter()
                .map(|&idx| {
                    Arc::new(Column::new(schema.field(idx).name(), idx))
                        as Arc<dyn PhysicalExpr>
                })
                .collect();
            Distribution::KeyPartitioned(exprs)
        }]
    }
    fn child_stats_requests(
        &self,
        partition: Option<usize>,
    ) -> Vec<datafusion::physical_plan::statistics::ChildStats> {
        vec![datafusion::physical_plan::statistics::ChildStats::At(
            partition,
        )]
    }
    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<datafusion::common::Statistics>],
        _args: &datafusion::physical_plan::statistics::StatisticsArgs,
    ) -> Result<Arc<datafusion::common::Statistics>> {
        let [input_stats] = input_stats else {
            return datafusion::common::internal_err!(
                "StreamingMatchWindowExec expected statistics for 1 child, got {}",
                input_stats.len()
            );
        };
        let mut stats = input_stats.as_ref().clone();
        let extra = self.exprs.len();
        stats
            .column_statistics
            .resize_with(stats.column_statistics.len() + extra, Default::default);
        stats.total_byte_size = datafusion::common::stats::Precision::Absent;
        Ok(Arc::new(stats))
    }
    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        // When `HashGroupedOrderExec(emit=unordered)` feeds the matcher, global
        // cross-partition order is intentionally cleared while contiguous
        // within-partition `(mn, seq)` order is preserved by the grouped stream.
        // For `WITH UNMATCHED ROWS`, `mn` is NULL on unmatched rows so the
        // matcher does not advertise `(mn, seq)` ordering.
        if self.unordered_grouped || self.unmatched {
            return vec![None];
        }
        let schema = self.input.schema();
        let make_col = |idx: usize| -> Arc<dyn PhysicalExpr> {
            Arc::new(Column::new(schema.field(idx).name(), idx))
        };
        let asc_nulls_last = datafusion::arrow::compute::SortOptions {
            descending: false,
            nulls_first: false,
        };
        let tail = [
            PhysicalSortRequirement::new(make_col(self.mn), Some(asc_nulls_last)),
            PhysicalSortRequirement::new(make_col(self.seq), Some(asc_nulls_last)),
        ];
        if self.keys.is_empty() {
            let req = LexRequirement::new(tail).expect("non-empty tail");
            return vec![Some(OrderingRequirements::from(req))];
        }
        // Accept any partition-key permutation (matching `WindowAggExec` /
        // `MatchRecognizePatternExec`) for up to 3 keys so pre-sorted inputs
        // never pay an unnecessary sort, while preventing `EnforceDistribution`
        // from inserting unordered `RoundRobinBatch` + `CoalescePartitionsExec`
        // between a matcher/filter and this streaming window.
        let key_reqs: Vec<PhysicalSortRequirement> = self
            .keys
            .iter()
            .map(|&idx| PhysicalSortRequirement::new(make_col(idx), None))
            .collect();
        if key_reqs.len() <= 3 {
            let mut alts = Vec::new();
            let mut indices: Vec<usize> = (0..key_reqs.len()).collect();
            fn permute(
                start: usize,
                indices: &mut [usize],
                key_reqs: &[PhysicalSortRequirement],
                tail: &[PhysicalSortRequirement; 2],
                out: &mut Vec<LexRequirement>,
            ) {
                if start == indices.len() {
                    let mut req = Vec::with_capacity(indices.len() + 2);
                    for &i in indices.iter() {
                        req.push(key_reqs[i].clone());
                    }
                    req.extend(tail.iter().cloned());
                    if let Some(lex) = LexRequirement::new(req) {
                        out.push(lex);
                    }
                    return;
                }
                for i in start..indices.len() {
                    indices.swap(start, i);
                    permute(start + 1, indices, key_reqs, tail, out);
                    indices.swap(start, i);
                }
            }
            permute(0, &mut indices, &key_reqs, &tail, &mut alts);
            vec![OrderingRequirements::new_alternatives(alts, false)]
        } else {
            let mut req = key_reqs;
            req.extend(tail);
            let lex = LexRequirement::new(req).expect("non-empty req");
            vec![Some(OrderingRequirements::from(lex))]
        }
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }
    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [child] = children.as_slice() else {
            return datafusion::common::internal_err!(
                "StreamingMatchWindowExec requires exactly one child, got {}",
                children.len()
            );
        };
        Ok(Arc::new(Self::new_with_flags(
            Arc::clone(child),
            self.exprs.clone(),
            self.measures.clone(),
            self.keys.clone(),
            self.mn,
            self.seq,
            self.unmatched,
            self.unordered_grouped,
        )?))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, Arc::clone(&context))?;
        let input_schema = self.input.schema();
        let schema = self.schema();
        let max_lookahead = self
            .measures
            .iter()
            .map(|m| match m.op {
                Operation::ShiftNext { offset, .. } => offset,
                _ => 0,
            })
            .max()
            .unwrap_or(0);
        let state = RunningState {
            measures: self.measures.clone(),
            states: self.measures.iter().map(|_| Carry::default()).collect(),
            keys: self.keys.clone(),
            mn: self.mn,
            seq: self.seq,
            previous: None,
            pending: None,
            max_lookahead,
            input_schema,
            reservation: MemoryConsumer::new("StreamingMatchWindowExec")
                .register(context.memory_pool()),
        };
        let baseline = BaselineMetrics::new(&self.metrics, partition);
        let output_schema = Arc::clone(&schema);
        let stream = futures::stream::try_unfold(
            (input, state, output_schema, baseline, false),
            |(mut input, mut state, output_schema, baseline, done)| async move {
                if done {
                    baseline.done();
                    return Ok(None);
                }
                loop {
                    match input.next().await {
                        Some(Ok(incoming)) => {
                            let out =
                                {
                                    let _timer = baseline.elapsed_compute().timer();
                                    if state.max_lookahead == 0 {
                                        Some(state.batch(
                                            incoming,
                                            Arc::clone(&output_schema),
                                        )?)
                                    } else if incoming.num_rows() == 0 {
                                        Some(RecordBatch::new_empty(Arc::clone(
                                            &output_schema,
                                        )))
                                    } else {
                                        state.push_with_lookahead(
                                            incoming,
                                            Arc::clone(&output_schema),
                                        )?
                                    }
                                };
                            if let Some(out) = out {
                                let out = out.record_output(&baseline);
                                return Ok(Some((
                                    out,
                                    (input, state, output_schema, baseline, false),
                                )));
                            }
                        }
                        Some(Err(err)) => {
                            baseline.done();
                            return Err(err);
                        }
                        None => {
                            let flushed = {
                                let _timer = baseline.elapsed_compute().timer();
                                state.flush_pending(Arc::clone(&output_schema))?
                            };
                            state.clear_carry();
                            state.reservation.free();
                            if let Some(out) = flushed {
                                let out = out.record_output(&baseline);
                                return Ok(Some((
                                    out,
                                    (input, state, output_schema, baseline, true),
                                )));
                            }
                            baseline.done();
                            return Ok(None);
                        }
                    }
                }
            },
        );
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto::protobuf::PhysicalPlanNode>> {
        crate::proto::running_window::encode_streaming_window_exec(self, ctx).map(Some)
    }
}

/// Transparent wrapper around DataFusion's `BoundedWindowAggExec` or
/// `WindowAggExec` carrying aggregate `FILTER` predicates so protobuf
/// serialization preserves them.
///
/// Temporary workaround for upstream Apache DataFusion `56.0.0` issue
/// <https://github.com/apache/datafusion/issues/27206> (fixed on `main` in
/// <https://github.com/apache/datafusion/pull/27207>, with a non-breaking
/// `branch-56` backport planned): `PhysicalWindowExprNode` in
/// `datafusion-proto-models` lacks a `filter` field and
/// `datafusion_physical_plan::windows::proto::decode_physical_window_expr`
/// hardcodes `filter = None`, silently dropping symbol, unmatched, and
/// buffer-row filters on fallback window plans during distributed execution.
///
/// Rationale over failing closed (`NotImplemented`): because
/// `PlainAggregateWindowExpr`'s `filter` field is private in DataFusion
/// `56.0.0` and `WindowAggExec` / `BoundedWindowAggExec::try_to_proto` are
/// foreign impls, even rejecting serialization safely requires this
/// transparent wrapper. Reusing `StreamingMatchWindowExec`'s existing
/// window-expression codec keeps all distributed `ALL ROWS PER MATCH` queries
/// working on `56.0.0` for minimal extra code.
///
/// Remove this wrapper and its proto codec once bumping the minimum DataFusion
/// dependency to a release containing the `#27206` fix (`56.1+` or `57+`).
#[cfg(feature = "proto")]
#[derive(Debug)]
pub(crate) struct FilteredWindowAggExec {
    inner: Arc<dyn ExecutionPlan>,
    filters: Vec<Option<Arc<dyn PhysicalExpr>>>,
    /// Per-expression `IGNORE NULLS` flag captured from the logical
    /// `WindowFunction.params.null_treatment` because DataFusion `56.0.0`'s
    /// `WindowUDFExpr.ignore_nulls` field is private.
    ignore_nulls: Vec<bool>,
}

#[cfg(feature = "proto")]
impl FilteredWindowAggExec {
    pub(crate) fn new(
        inner: Arc<dyn ExecutionPlan>,
        filters: Vec<Option<Arc<dyn PhysicalExpr>>>,
        ignore_nulls: Vec<bool>,
    ) -> Self {
        debug_assert_eq!(filters.len(), ignore_nulls.len());
        Self {
            inner,
            filters,
            ignore_nulls,
        }
    }

    pub(crate) fn inner(&self) -> &Arc<dyn ExecutionPlan> {
        &self.inner
    }

    pub(crate) fn filters(&self) -> &[Option<Arc<dyn PhysicalExpr>>] {
        &self.filters
    }

    pub(crate) fn ignore_nulls(&self) -> &[bool] {
        &self.ignore_nulls
    }
}

#[cfg(feature = "proto")]
impl DisplayAs for FilteredWindowAggExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt_as(t, f)
    }
}

#[cfg(feature = "proto")]
impl ExecutionPlan for FilteredWindowAggExec {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.inner.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.inner.children()
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        if self.inner.apply_expressions(f)? == TreeNodeRecursion::Stop {
            return Ok(TreeNodeRecursion::Stop);
        }
        for filter in self.filters.iter().flatten() {
            if f(filter)? == TreeNodeRecursion::Stop {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        self.inner.input_distribution_requirements()
    }

    #[allow(deprecated)]
    fn required_input_distribution(&self) -> Vec<Distribution> {
        self.inner.required_input_distribution()
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        self.inner.required_input_ordering()
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        self.inner.maintains_input_order()
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        self.inner.benefits_from_input_partitioning()
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        self.inner.cardinality_effect()
    }

    fn limit_behavior(&self) -> datafusion::physical_plan::LimitBehavior {
        self.inner.limit_behavior()
    }

    fn fetch(&self) -> Option<usize> {
        self.inner.fetch()
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        self.inner.with_fetch(limit).map(|inner| {
            Arc::new(Self {
                inner,
                filters: self.filters.clone(),
                ignore_nulls: self.ignore_nulls.clone(),
            }) as Arc<dyn ExecutionPlan>
        })
    }

    fn child_stats_requests(
        &self,
        partition: Option<usize>,
    ) -> Vec<datafusion::physical_plan::statistics::ChildStats> {
        self.inner.child_stats_requests(partition)
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<datafusion::common::Statistics>],
        args: &datafusion::physical_plan::statistics::StatisticsArgs,
    ) -> Result<Arc<datafusion::common::Statistics>> {
        self.inner.statistics_from_inputs(input_stats, args)
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let inner = Arc::clone(&self.inner).replace_children(children, options)?;
        Ok(Arc::new(Self {
            inner,
            filters: self.filters.clone(),
            ignore_nulls: self.ignore_nulls.clone(),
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

    #[allow(deprecated)]
    fn with_new_children_and_same_properties(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Keep),
        )
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.inner.execute(partition, context)
    }

    fn metrics(&self) -> Option<MetricsSet> {
        self.inner.metrics()
    }

    fn try_to_proto(
        &self,
        ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto::protobuf::PhysicalPlanNode>> {
        crate::proto::running_window::encode_filtered_window_exec(self, ctx).map(Some)
    }
}

#[derive(Default)]
struct Carry {
    value: Option<ScalarValue>,
    count: u64,
    history: VecDeque<ScalarValue>,
    prev_window: VecDeque<ScalarValue>,
    shift_history: VecDeque<Option<ScalarValue>>,
}

impl Carry {
    fn retained_bytes(&self) -> usize {
        self.value.as_ref().map_or(0, ScalarValue::size)
            + ScalarValue::size_of_vec_deque(&self.history)
            + ScalarValue::size_of_vec_deque(&self.prev_window)
            + self.shift_history.capacity() * size_of::<Option<ScalarValue>>()
            + self
                .shift_history
                .iter()
                .flatten()
                .map(|value| value.size() - size_of::<ScalarValue>())
                .sum::<usize>()
    }
}

struct RunningState {
    measures: Vec<Measure>,
    states: Vec<Carry>,
    keys: Vec<usize>,
    mn: usize,
    seq: usize,
    previous: Option<(i64, i64, Vec<ScalarValue>)>,
    pending: Option<RecordBatch>,
    max_lookahead: usize,
    input_schema: SchemaRef,
    reservation: MemoryReservation,
}

impl RunningState {
    fn clear_carry(&mut self) {
        self.states.clear();
        self.previous = None;
        self.pending = None;
    }

    fn retained_bytes(&self) -> usize {
        self.states.iter().map(Carry::retained_bytes).sum::<usize>()
            + self
                .previous
                .as_ref()
                .map_or(0, |(_, _, k)| ScalarValue::size_of_vec(k))
            + self
                .pending
                .as_ref()
                .map_or(0, RecordBatch::get_array_memory_size)
    }

    fn batch(&mut self, batch: RecordBatch, schema: SchemaRef) -> Result<RecordBatch> {
        let rows = batch.num_rows();
        if rows == 0 {
            return Ok(RecordBatch::new_empty(schema));
        }
        let out = self.process_chunk(&batch, rows, schema)?;
        self.reservation.try_resize(self.retained_bytes())?;
        Ok(out)
    }

    fn push_with_lookahead(
        &mut self,
        incoming: RecordBatch,
        schema: SchemaRef,
    ) -> Result<Option<RecordBatch>> {
        let combined = match self.pending.take() {
            Some(prev) if prev.num_rows() > 0 => {
                let combined = concat_batches(&self.input_schema, [&prev, &incoming])?;
                self.reservation
                    .try_grow(combined.get_array_memory_size())?;
                combined
            }
            _ => incoming,
        };
        let total = combined.num_rows();
        if total <= self.max_lookahead {
            let compacted = compact_batch(&combined)?;
            self.pending = Some(compacted);
            drop(combined);
            self.reservation.try_resize(self.retained_bytes())?;
            return Ok(None);
        }
        let emit_len = total - self.max_lookahead;
        let out = self.process_chunk(&combined, emit_len, schema)?;
        let tail = combined.slice(emit_len, self.max_lookahead);
        self.pending = Some(compact_batch(&tail)?);
        drop(tail);
        drop(combined);
        self.reservation.try_resize(self.retained_bytes())?;
        Ok(Some(out))
    }

    fn flush_pending(&mut self, schema: SchemaRef) -> Result<Option<RecordBatch>> {
        let Some(tail) = self.pending.take() else {
            return Ok(None);
        };
        let rows = tail.num_rows();
        if rows == 0 {
            return Ok(None);
        }
        let out = self.process_chunk(&tail, rows, schema)?;
        self.reservation.try_resize(self.retained_bytes())?;
        Ok(Some(out))
    }

    fn process_chunk(
        &mut self,
        combined: &RecordBatch,
        emit_len: usize,
        schema: SchemaRef,
    ) -> Result<RecordBatch> {
        let total = combined.num_rows();
        let mn = combined
            .column(self.mn)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let seq = combined
            .column(self.seq)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let mut reset = Vec::with_capacity(total);
        for row in 0..total {
            let previous = if row == 0 {
                self.previous.as_ref().map(|(m, s, _)| (*m, *s))
            } else if mn.is_valid(row - 1) {
                Some((mn.value(row - 1), seq.value(row - 1)))
            } else {
                None
            };
            let mut new = mn.is_null(row)
                || previous
                    .is_none_or(|(m, s)| m != mn.value(row) || seq.value(row) <= s);
            // Match numbers normally distinguish boundaries by themselves. Keys
            // are consulted only when both metadata counters could continue.
            if !new {
                for (key, &column) in self.keys.iter().enumerate() {
                    let col = combined.column(column);
                    let differs = if row > 0 {
                        if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
                            a.is_null(row) != a.is_null(row - 1)
                                || (a.is_valid(row) && a.value(row) != a.value(row - 1))
                        } else if let Some(a) = col.as_any().downcast_ref::<Int32Array>()
                        {
                            a.is_null(row) != a.is_null(row - 1)
                                || (a.is_valid(row) && a.value(row) != a.value(row - 1))
                        } else {
                            ScalarValue::try_from_array(col, row)?
                                != ScalarValue::try_from_array(col, row - 1)?
                        }
                    } else {
                        ScalarValue::try_from_array(col, 0)?
                            != self.previous.as_ref().unwrap().2[key]
                    };
                    if differs {
                        new = true;
                        break;
                    }
                }
            }
            reset.push(new);
        }
        let last_emitted = emit_len - 1;
        self.previous = None;
        if !mn.is_null(last_emitted) {
            self.previous = Some((
                mn.value(last_emitted),
                seq.value(last_emitted),
                self.keys
                    .iter()
                    .map(|&k| compact_scalar(combined.column(k), last_emitted))
                    .collect::<Result<_>>()?,
            ));
        }
        // Account for compacted keys and carry at batch boundaries. Kernel
        // allocations are measured after materialization, without forecasting
        // Arrow's take/concat/gc buffer layouts.
        self.reservation.try_resize(self.retained_bytes())?;
        let match_end = if self.max_lookahead > 0 {
            let mut next_r = total;
            let mut ends = vec![0usize; total];
            for i in (0..total).rev() {
                ends[i] = next_r;
                if reset[i] {
                    next_r = i;
                }
            }
            ends
        } else {
            Vec::new()
        };
        let emit_batch = if emit_len == total {
            combined.clone()
        } else {
            combined.slice(0, emit_len)
        };
        // The output holds the passthrough columns as well as each built measure.
        self.reservation
            .try_grow(emit_batch.get_array_memory_size())?;
        let mut columns = emit_batch.columns().to_vec();
        for (measure, state) in self.measures.iter().zip(&mut self.states) {
            let previous_carry_bytes = state.retained_bytes();
            let mask = measure
                .mask
                .as_ref()
                .map(|m| m.evaluate(&emit_batch)?.into_array(emit_len))
                .transpose()?;
            let mask = mask
                .as_ref()
                .map(|m| m.as_any().downcast_ref::<BooleanArray>().unwrap());
            let selected = |row| {
                !mn.is_null(row) && mask.is_none_or(|m| m.is_valid(row) && m.value(row))
            };
            let output = match measure.op {
                Operation::First(offset) | Operation::Last(offset) => {
                    let values = navigation_values(
                        measure.value.evaluate(&emit_batch)?,
                        &self.reservation,
                    )?;
                    navigation(
                        measure.op,
                        offset,
                        state,
                        &values,
                        &reset[..emit_len],
                        selected,
                        &self.reservation,
                    )?
                }
                Operation::ShiftPrev { anchor, offset } => {
                    let values = navigation_values(
                        measure.value.evaluate(&emit_batch)?,
                        &self.reservation,
                    )?;
                    shift(
                        ShiftDirection::Prev,
                        anchor,
                        offset,
                        measure,
                        state,
                        &values,
                        &reset[..emit_len],
                        selected,
                        &self.reservation,
                    )?
                }
                Operation::ShiftNext { anchor, offset } => {
                    let values = navigation_values(
                        measure.value.evaluate(combined)?,
                        &self.reservation,
                    )?;
                    shift(
                        ShiftDirection::Next(&match_end),
                        anchor,
                        offset,
                        measure,
                        state,
                        &values,
                        &reset[..emit_len],
                        selected,
                        &self.reservation,
                    )?
                }
                Operation::Count => {
                    let values = measure.value.evaluate(&emit_batch)?;
                    let nulls = match &values {
                        ColumnarValue::Array(array) => array.logical_nulls(),
                        ColumnarValue::Scalar(_) => None,
                    };
                    count(state, &reset[..emit_len], |row| {
                        selected(row)
                            && match &values {
                                ColumnarValue::Scalar(scalar) => !scalar.is_null(),
                                ColumnarValue::Array(_) => {
                                    nulls.as_ref().is_none_or(|n| n.is_valid(row))
                                }
                            }
                    })
                }
                _ => {
                    let values =
                        measure.value.evaluate(&emit_batch)?.into_array(emit_len)?;
                    numeric(measure, state, &values, &reset[..emit_len], selected)?
                }
            };
            self.reservation.shrink(previous_carry_bytes);
            self.reservation
                .try_grow(state.retained_bytes() + output.get_array_memory_size())?;
            columns.push(output);
        }
        Ok(RecordBatch::try_new(schema, columns)?)
    }
}

// Navigation broadcasts a one-row input over the logical rows in `reset`.
// Materialize just that one row, avoiding a repeated input payload.
fn navigation_values(
    values: ColumnarValue,
    reservation: &MemoryReservation,
) -> Result<ArrayRef> {
    match values {
        ColumnarValue::Array(values) => Ok(values),
        ColumnarValue::Scalar(scalar) => {
            let array = scalar.to_array_of_size(1)?;
            reservation.try_grow(array.get_array_memory_size())?;
            Ok(array)
        }
    }
}

fn navigation(
    op: Operation,
    offset: usize,
    state: &mut Carry,
    values: &ArrayRef,
    reset: &[bool],
    selected: impl Fn(usize) -> bool,
    reservation: &MemoryReservation,
) -> Result<ArrayRef> {
    let first = matches!(op, Operation::First(_));
    // A new match cannot use the previous batch's carry. Avoid materializing
    // that dead payload into the output array (especially view backing buffers).
    let carry = if reset.first().copied().unwrap_or(false) {
        Vec::new()
    } else if first {
        state.value.iter().cloned().collect::<Vec<_>>()
    } else {
        state.history.iter().cloned().collect()
    };
    let prefix = carry.len();
    let mut history: VecDeque<usize> = (0..prefix).collect();
    let mut indices = Vec::with_capacity(reset.len());
    for (row, &new) in reset.iter().enumerate() {
        let index = prefix + if values.len() == 1 { 0 } else { row };
        if new {
            history.clear();
            state.count = 0;
        }
        if selected(row) {
            if first {
                if state.count == offset as u64 {
                    history.push_back(index);
                }
                state.count = state.count.saturating_add(1);
            } else {
                if history.len() > offset {
                    history.pop_front();
                }
                history.push_back(index);
            }
        }
        indices.push(if first || history.len() > offset {
            history.front().copied()
        } else {
            None
        });
    }
    state.value = None;
    state.history.clear();
    if first {
        state.value = history
            .front()
            .map(|&i| carry_scalar(&carry, values, i))
            .transpose()?;
    } else {
        for i in history {
            state.history.push_back(carry_scalar(&carry, values, i)?);
        }
    }
    take_with_carry(carry, values, &indices, None, reservation)
}

fn normalize_shift_values(values: &ArrayRef, output: &DataType) -> Result<ArrayRef> {
    if values.data_type() == output {
        Ok(Arc::clone(values))
    } else if values.data_type().is_null() {
        Ok(new_null_array(output, values.len()))
    } else {
        Ok(cast(values, output)?)
    }
}

#[derive(Clone, Copy)]
enum ShiftDirection<'a> {
    Prev,
    Next(&'a [usize]),
}

#[expect(clippy::too_many_arguments)]
fn shift(
    direction: ShiftDirection<'_>,
    anchor: Option<LogicalAnchor>,
    offset: usize,
    measure: &Measure,
    state: &mut Carry,
    values: &ArrayRef,
    reset: &[bool],
    selected: impl Fn(usize) -> bool,
    reservation: &MemoryReservation,
) -> Result<ArrayRef> {
    let values = normalize_shift_values(values, &measure.output)?;
    let default_val = measure
        .default_value
        .as_ref()
        .expect("shift measure requires resolved default_value");
    let is_prev = matches!(direction, ShiftDirection::Prev);

    // Indices address compact carry scalars followed by the current values.
    // For `Next`, match_end bounds `row + offset` within the combined input,
    // including lookahead, without carrying unresolved future anchors across
    // batches. A one-row scalar input broadcasts over these logical positions.
    let mut carry: Vec<ScalarValue> = Vec::new();
    let mut window = VecDeque::new();
    let mut first_target: Option<usize> = None;
    let mut anchors: VecDeque<Option<usize>> = VecDeque::new();
    if !reset.first().copied().unwrap_or(false) {
        if is_prev {
            carry.extend(state.prev_window.iter().cloned());
            window.extend(0..carry.len());
        }
        match anchor {
            Some(LogicalAnchor::First(_)) => {
                if let Some(v) = &state.value {
                    let idx = carry.len();
                    carry.push(v.clone());
                    first_target = Some(idx);
                }
            }
            Some(LogicalAnchor::Last(_)) => {
                for opt_v in &state.shift_history {
                    if let Some(v) = opt_v {
                        let idx = carry.len();
                        carry.push(v.clone());
                        anchors.push_back(Some(idx));
                    } else {
                        anchors.push_back(None);
                    }
                }
            }
            None => {}
        }
    }

    let data_base = carry.len();
    let mut indices = Vec::with_capacity(reset.len());
    let mut needs_default = false;
    for (row, &new) in reset.iter().enumerate() {
        if new {
            window.clear();
            anchors.clear();
            first_target = None;
            state.count = 0;
        }
        // A scalar supplies one physical row for every logical input row.
        let value_index = |row| data_base + if values.len() == 1 { 0 } else { row };
        let cur = value_index(row);
        let target_at_row = if offset == 0 {
            Some(cur)
        } else {
            match direction {
                ShiftDirection::Prev => {
                    if window.len() == offset {
                        window.front().copied()
                    } else {
                        None
                    }
                }
                ShiftDirection::Next(match_end) => row
                    .checked_add(offset)
                    .filter(|&target| target < match_end[row])
                    .map(value_index),
            }
        };
        let emit = match anchor {
            None => selected(row).then_some(target_at_row).flatten(),
            Some(LogicalAnchor::First(lo)) => {
                if selected(row) {
                    if state.count == lo as u64 {
                        first_target = target_at_row;
                    }
                    state.count = state.count.saturating_add(1);
                }
                first_target
            }
            Some(LogicalAnchor::Last(lo)) => {
                if selected(row) {
                    if anchors.len() > lo {
                        anchors.pop_front();
                    }
                    anchors.push_back(target_at_row);
                }
                if anchors.len() > lo {
                    anchors.front().copied().flatten()
                } else {
                    None
                }
            }
        };
        needs_default |= emit.is_none();
        indices.push(emit);
        if is_prev && offset > 0 {
            if window.len() == offset {
                window.pop_front();
            }
            window.push_back(cur);
        }
    }

    if is_prev {
        state.prev_window.clear();
        for idx in window {
            state
                .prev_window
                .push_back(carry_scalar(&carry, &values, idx)?);
        }
    }
    state.value = None;
    state.shift_history.clear();
    match anchor {
        Some(LogicalAnchor::First(_)) => {
            state.value = first_target
                .map(|idx| carry_scalar(&carry, &values, idx))
                .transpose()?;
        }
        Some(LogicalAnchor::Last(_)) => {
            for opt_idx in anchors {
                state.shift_history.push_back(
                    opt_idx
                        .map(|idx| carry_scalar(&carry, &values, idx))
                        .transpose()?,
                );
            }
        }
        None => {}
    }

    take_with_carry(
        carry,
        &values,
        &indices,
        needs_default.then_some(default_val),
        reservation,
    )
}

// Carry entries were extracted with `compact_scalar`, so cloning one cannot
// retain an earlier batch's backing buffers.
fn carry_scalar(
    carry: &[ScalarValue],
    values: &ArrayRef,
    idx: usize,
) -> Result<ScalarValue> {
    if idx < carry.len() {
        Ok(carry[idx].clone())
    } else {
        compact_scalar(values, idx - carry.len())
    }
}

fn take_with_carry(
    carry: Vec<ScalarValue>,
    values: &ArrayRef,
    indices: &[Option<usize>],
    default_val: Option<&ScalarValue>,
    reservation: &MemoryReservation,
) -> Result<ArrayRef> {
    let prefix = carry.len();
    let (mut uses_carry, mut uses_values, mut has_none) = (false, false, false);
    for &opt in indices {
        match opt {
            Some(i) if i < prefix => uses_carry = true,
            Some(_) => uses_values = true,
            None => has_none = true,
        }
    }
    let default_val = default_val.filter(|v| has_none && !v.is_null());
    if !uses_carry && !uses_values {
        return match default_val {
            Some(v) => v.to_array_of_size(indices.len()),
            None => Ok(new_null_array(values.data_type(), indices.len())),
        };
    }
    // Unreferenced carry or values must not enter a view array's retained buffer list.
    let (carry, shift) = if uses_carry {
        (carry, 0)
    } else {
        (Vec::new(), prefix)
    };
    let default_idx = default_val
        .map(|_| (carry.len() + if uses_values { values.len() } else { 0 }) as u64);
    let idx = UInt64Array::from_iter(
        indices
            .iter()
            .map(|&opt| opt.map(|i| (i - shift) as u64).or(default_idx)),
    );
    let mut arrays = Vec::with_capacity(3);
    if !carry.is_empty() {
        let array = ScalarValue::iter_to_array(carry)?;
        reservation.try_grow(array.get_array_memory_size())?;
        arrays.push(array);
    }
    if uses_values {
        arrays.push(Arc::clone(values));
    }
    if let Some(default_val) = default_val {
        let array = default_val.to_array_of_size(1)?;
        reservation.try_grow(array.get_array_memory_size())?;
        arrays.push(array);
    }
    if arrays.len() == 1 {
        return Ok(take(arrays[0].as_ref(), &idx, None)?);
    }
    let data = concat(&arrays.iter().map(|a| a.as_ref()).collect::<Vec<_>>())?;
    Ok(take(data.as_ref(), &idx, None)?)
}

/// Retained keys, navigation values, and lookahead tails must support compact
/// scalar extraction and `take` without keeping unreferenced payloads.
fn supports_streaming_compaction(dt: &DataType) -> bool {
    match dt {
        DataType::Dictionary(_, _)
        | DataType::ListView(_)
        | DataType::LargeListView(_)
        | DataType::Union(_, _)
        | DataType::RunEndEncoded(_, _) => false,
        DataType::Struct(fields) => fields
            .iter()
            .all(|f| supports_streaming_compaction(f.data_type())),
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => supports_streaming_compaction(f.data_type()),
        _ => true,
    }
}

/// Packing target per compacted byte-view data block (matches Arrow's
/// `GenericByteViewArray::gc` `i32::MAX` block limit). Individual valid views
/// exceeding this target still receive a dedicated block at offset 0.
const MAX_BYTE_VIEW_BLOCK_SIZE: usize = i32::MAX as usize;

/// Returns `true` when `dt` is a byte-view type or a nested container that may
/// hold one. Subtrees without byte views are already detached by Arrow `take`
/// and can be reused zero-copy.
fn contains_byte_view(dt: &DataType) -> bool {
    match dt {
        DataType::Utf8View | DataType::BinaryView => true,
        DataType::Struct(fields) => {
            fields.iter().any(|f| contains_byte_view(f.data_type()))
        }
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => contains_byte_view(f.data_type()),
        _ => false,
    }
}

/// Effective logical validity carried from ancestor containers into children.
/// `AllNull` avoids allocating an expanded bitmap when a parent row (such as a
/// 1-row boundary key or an all-null fixed-size list) masks every child slot.
enum ValidMask {
    AllValid,
    AllNull,
    Bitmap(NullBuffer),
}

impl ValidMask {
    fn combine(parent: &Self, own: Option<&NullBuffer>, len: usize) -> Self {
        if len == 0 {
            return Self::AllValid;
        }
        if matches!(parent, Self::AllNull)
            || own.is_some_and(|nulls| nulls.null_count() == len)
        {
            return Self::AllNull;
        }
        let own = own.filter(|nulls| nulls.null_count() > 0);
        match (parent, own) {
            (Self::AllValid, None) => Self::AllValid,
            (Self::AllValid, Some(n)) => Self::Bitmap(n.clone()),
            (Self::Bitmap(p), None) => Self::Bitmap(p.clone()),
            (Self::Bitmap(p), Some(n)) => {
                let merged = NullBuffer::new(p.inner() & n.inner());
                if merged.null_count() == len {
                    Self::AllNull
                } else {
                    Self::Bitmap(merged)
                }
            }
            (Self::AllNull, _) => unreachable!(),
        }
    }

    fn is_valid(&self, index: usize) -> bool {
        match self {
            Self::AllValid => true,
            Self::AllNull => false,
            Self::Bitmap(nulls) => nulls.is_valid(index),
        }
    }
}

/// Maps parent list/map logical validity and live offset bounds onto the child
/// values array so elements hidden behind NULL rows or outside sliced offsets
/// are treated as masked.
fn list_child_mask<O: OffsetSizeTrait>(
    offsets: &OffsetBuffer<O>,
    child_len: usize,
    effective: &ValidMask,
) -> ValidMask {
    if child_len == 0 {
        return ValidMask::AllValid;
    }
    if matches!(effective, ValidMask::AllNull) {
        return ValidMask::AllNull;
    }
    let slice = offsets.as_ref();
    let len = slice.len() - 1;
    let first = slice[0].as_usize();
    let last = slice[len].as_usize();
    if matches!(effective, ValidMask::AllValid) && first == 0 && last == child_len {
        return ValidMask::AllValid;
    }
    let has_hidden_elements = first > 0
        || last < child_len
        || (0..len).any(|i| {
            !effective.is_valid(i) && slice[i + 1].as_usize() > slice[i].as_usize()
        });
    if !has_hidden_elements {
        return ValidMask::AllValid;
    }
    let mut builder = BooleanBufferBuilder::new(child_len);
    if first > 0 {
        builder.append_n(first, false);
    }
    for i in 0..len {
        let count = slice[i + 1].as_usize() - slice[i].as_usize();
        if count > 0 {
            builder.append_n(count, effective.is_valid(i));
        }
    }
    if last < child_len {
        builder.append_n(child_len - last, false);
    }
    let nulls = NullBuffer::new(builder.finish());
    if nulls.null_count() == child_len {
        ValidMask::AllNull
    } else if nulls.null_count() == 0 {
        ValidMask::AllValid
    } else {
        ValidMask::Bitmap(nulls)
    }
}

/// Compacts a byte-view leaf while zeroing descriptors masked by `mask` or
/// `array.nulls()` and copying only live non-inline payloads. Preserves
/// `array.nulls()` unchanged so non-nullable child fields remain valid under
/// Arrow's `ArrayData::validate_full()`.
fn compact_byte_view_with_max_block_size<T: ByteViewType>(
    array: &GenericByteViewArray<T>,
    array_ref: &ArrayRef,
    mask: &ValidMask,
    max_block_size: usize,
) -> Result<ArrayRef> {
    let len = array.len();
    let effective = ValidMask::combine(mask, array.nulls(), len);
    if len == 0 {
        return if array.data_buffers().is_empty() {
            Ok(Arc::clone(array_ref))
        } else {
            Ok(Arc::new(GenericByteViewArray::<T>::try_new(
                ScalarBuffer::from(Vec::<u128>::new()),
                vec![],
                array.nulls().cloned(),
            )?))
        };
    }
    if matches!(effective, ValidMask::AllValid) && array.data_buffers().is_empty() {
        return Ok(Arc::clone(array_ref));
    }
    if matches!(effective, ValidMask::AllNull) {
        if array.data_buffers().is_empty() && array.views().iter().all(|&v| v == 0) {
            return Ok(Arc::clone(array_ref));
        }
        return Ok(Arc::new(GenericByteViewArray::<T>::try_new(
            ScalarBuffer::from(vec![0u128; len]),
            vec![],
            array.nulls().cloned(),
        )?));
    }

    let views = array.views();
    let src_buffers = array.data_buffers();
    let mut block_sizes: Vec<usize> = Vec::new();
    let mut current_block: usize = 0;

    for (i, &raw) in views.iter().enumerate() {
        if !effective.is_valid(i) {
            continue;
        }
        let view_len = raw as u32 as usize;
        if view_len <= MAX_INLINE_VIEW_LEN as usize {
            continue;
        }
        if view_len > max_block_size {
            if current_block > 0 {
                block_sizes.push(current_block);
                current_block = 0;
            }
            block_sizes.push(view_len);
        } else if current_block > 0 && view_len > max_block_size - current_block {
            block_sizes.push(current_block);
            current_block = view_len;
        } else {
            current_block += view_len;
        }
    }
    if current_block > 0 {
        block_sizes.push(current_block);
    }

    if block_sizes.is_empty() {
        let out_views = if matches!(effective, ValidMask::AllValid) {
            views.clone()
        } else {
            ScalarBuffer::from(
                views
                    .iter()
                    .enumerate()
                    .map(|(i, &raw)| if effective.is_valid(i) { raw } else { 0 })
                    .collect::<Vec<_>>(),
            )
        };
        return Ok(Arc::new(GenericByteViewArray::<T>::try_new(
            out_views,
            vec![],
            array.nulls().cloned(),
        )?));
    }

    let mut out_views = Vec::with_capacity(len);
    let mut out_buffers = Vec::with_capacity(block_sizes.len());
    let mut block_idx = 0usize;
    let mut current_buf = Vec::with_capacity(block_sizes[0]);

    for (i, &raw) in views.iter().enumerate() {
        if !effective.is_valid(i) {
            out_views.push(0);
            continue;
        }
        let view_len = raw as u32 as usize;
        if view_len <= MAX_INLINE_VIEW_LEN as usize {
            out_views.push(raw);
            continue;
        }
        let mut bv = ByteView::from(raw);
        let src_buf = src_buffers.get(bv.buffer_index as usize).ok_or_else(|| {
            internal_datafusion_err!("byte view buffer index out of bounds")
        })?;
        let start = bv.offset as usize;
        let end = start
            .checked_add(view_len)
            .ok_or_else(|| internal_datafusion_err!("byte view slice overflow"))?;
        let slice = src_buf
            .get(start..end)
            .ok_or_else(|| internal_datafusion_err!("byte view slice out of bounds"))?;

        if current_buf.len() == block_sizes[block_idx] {
            out_buffers.push(Buffer::from_vec(current_buf));
            block_idx += 1;
            current_buf = Vec::with_capacity(block_sizes[block_idx]);
        }
        let new_offset = u32::try_from(current_buf.len())
            .map_err(|_| internal_datafusion_err!("byte view offset exceeds u32::MAX"))?;
        let new_buffer_index = u32::try_from(block_idx).map_err(|_| {
            internal_datafusion_err!("byte view buffer count exceeds u32::MAX")
        })?;
        current_buf.extend_from_slice(slice);
        bv.buffer_index = new_buffer_index;
        bv.offset = new_offset;
        out_views.push(bv.as_u128());
    }
    debug_assert_eq!(current_buf.len(), block_sizes[block_idx]);
    debug_assert_eq!(block_idx + 1, block_sizes.len());
    out_buffers.push(Buffer::from_vec(current_buf));

    Ok(Arc::new(GenericByteViewArray::<T>::try_new(
        ScalarBuffer::from(out_views),
        out_buffers,
        array.nulls().cloned(),
    )?))
}

// `take` copies nested offsets and fixed-width buffers, but byte views still
// share their old backing buffers. Compact byte-view leaves recursively while
// carrying ancestor validity so masked payloads are dropped and non-view
// sibling subtrees stay zero-copy.
pub(super) fn compact_array(array: &ArrayRef) -> Result<ArrayRef> {
    compact_array_with_mask(array, &ValidMask::AllValid)
}

fn compact_array_with_mask(array: &ArrayRef, mask: &ValidMask) -> Result<ArrayRef> {
    if !contains_byte_view(array.data_type()) {
        return Ok(Arc::clone(array));
    }
    Ok(match array.data_type() {
        DataType::Utf8View => compact_byte_view_with_max_block_size(
            array.as_string_view(),
            array,
            mask,
            MAX_BYTE_VIEW_BLOCK_SIZE,
        )?,
        DataType::BinaryView => compact_byte_view_with_max_block_size(
            array.as_binary_view(),
            array,
            mask,
            MAX_BYTE_VIEW_BLOCK_SIZE,
        )?,
        DataType::Struct(fields) => {
            let a = array.as_struct();
            let effective = ValidMask::combine(mask, a.nulls(), a.len());
            Arc::new(StructArray::try_new_with_length(
                fields.clone(),
                a.columns()
                    .iter()
                    .map(|col| compact_array_with_mask(col, &effective))
                    .collect::<Result<_>>()?,
                a.nulls().cloned(),
                a.len(),
            )?)
        }
        DataType::List(field) => {
            let a = array.as_list::<i32>();
            let effective = ValidMask::combine(mask, a.nulls(), a.len());
            let child_mask = list_child_mask(a.offsets(), a.values().len(), &effective);
            Arc::new(ListArray::try_new(
                Arc::clone(field),
                a.offsets().clone(),
                compact_array_with_mask(a.values(), &child_mask)?,
                a.nulls().cloned(),
            )?)
        }
        DataType::LargeList(field) => {
            let a = array.as_list::<i64>();
            let effective = ValidMask::combine(mask, a.nulls(), a.len());
            let child_mask = list_child_mask(a.offsets(), a.values().len(), &effective);
            Arc::new(LargeListArray::try_new(
                Arc::clone(field),
                a.offsets().clone(),
                compact_array_with_mask(a.values(), &child_mask)?,
                a.nulls().cloned(),
            )?)
        }
        DataType::FixedSizeList(field, size) => {
            let a = array.as_fixed_size_list();
            let effective = ValidMask::combine(mask, a.nulls(), a.len());
            let child_mask = match &effective {
                ValidMask::AllValid => ValidMask::AllValid,
                ValidMask::AllNull => ValidMask::AllNull,
                ValidMask::Bitmap(_) if *size <= 0 => ValidMask::AllValid,
                ValidMask::Bitmap(nulls) => {
                    ValidMask::Bitmap(nulls.try_expand(*size as usize).map_err(|e| {
                        internal_datafusion_err!(
                            "fixed-size list null mask expansion failed: {e}"
                        )
                    })?)
                }
            };
            Arc::new(FixedSizeListArray::try_new_with_length(
                Arc::clone(field),
                *size,
                compact_array_with_mask(a.values(), &child_mask)?,
                a.nulls().cloned(),
                a.len(),
            )?)
        }
        DataType::Map(field, ordered) => {
            let a = array.as_map();
            let effective = ValidMask::combine(mask, a.nulls(), a.len());
            let child_mask = list_child_mask(a.offsets(), a.entries().len(), &effective);
            let entries = compact_array_with_mask(
                &(Arc::new(a.entries().clone()) as ArrayRef),
                &child_mask,
            )?;
            Arc::new(MapArray::try_new(
                Arc::clone(field),
                a.offsets().clone(),
                entries.as_struct().clone(),
                a.nulls().cloned(),
                *ordered,
            )?)
        }
        _ => Arc::clone(array),
    })
}

fn compact_batch(batch: &RecordBatch) -> Result<RecordBatch> {
    let rows = batch.num_rows();
    if rows == 0 {
        return Ok(RecordBatch::new_empty(batch.schema()));
    }
    let idx = UInt64Array::from_iter_values(0..rows as u64);
    let cols = batch
        .columns()
        .iter()
        .map(|col| compact_array(&take(col.as_ref(), &idx, None)?))
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new(batch.schema(), cols)?)
}

fn count(
    state: &mut Carry,
    reset: &[bool],
    selected: impl Fn(usize) -> bool,
) -> ArrayRef {
    let mut out = Vec::with_capacity(reset.len());
    for (row, &new) in reset.iter().enumerate() {
        if new {
            state.count = 0;
        }
        if selected(row) {
            state.count += 1;
        }
        out.push(state.count as i64);
    }
    Arc::new(Int64Array::from(out))
}

fn numeric(
    measure: &Measure,
    state: &mut Carry,
    values: &ArrayRef,
    reset: &[bool],
    selected: impl Fn(usize) -> bool,
) -> Result<ArrayRef> {
    let average = if let (
        Operation::Avg,
        DataType::Decimal128(p, s),
        DataType::Decimal128(_, input_scale),
    ) = (measure.op, &measure.output, values.data_type())
    {
        Some(DecimalAverager::<Decimal128Type>::try_new(
            *input_scale,
            *p,
            *s,
        )?)
    } else {
        None
    };
    let values = if average.is_none() && values.data_type() != &measure.output {
        cast(values, &measure.output)?
    } else {
        Arc::clone(values)
    };
    if matches!(measure.op, Operation::Sum | Operation::Avg)
        && let Some(arr) = values.as_any().downcast_ref::<Float64Array>()
    {
        let mut sum = match state.value {
            Some(ScalarValue::Float64(v)) => v,
            _ => None,
        };
        let mut out = Vec::with_capacity(arr.len());
        for (row, &new) in reset.iter().enumerate() {
            if new {
                sum = None;
                state.count = 0;
            }
            if selected(row) && arr.is_valid(row) {
                let v = arr.value(row);
                state.count += 1;
                sum = Some(match sum {
                    None => 0.0 + v,
                    // Keep the accumulated NaN, as the native running SUM
                    // does. Hardware addition can otherwise select the newer
                    // operand's payload when both operands are NaNs.
                    Some(old) if old.is_nan() => old,
                    Some(old) => old + v,
                });
            }
            out.push(match (measure.op, sum) {
                (Operation::Avg, Some(s)) => Some(s / state.count as f64),
                (_, s) => s,
            });
        }
        state.value = sum.map(|v| ScalarValue::Float64(Some(v)));
        return Ok(Arc::new(Float64Array::from(out)));
    }
    if measure.op == Operation::Sum
        && let Some(arr) = values.as_any().downcast_ref::<Int64Array>()
    {
        let mut sum = match state.value {
            Some(ScalarValue::Int64(v)) => v,
            _ => None,
        };
        let mut out = Vec::with_capacity(arr.len());
        for (row, &new) in reset.iter().enumerate() {
            if new {
                sum = None;
                state.count = 0;
            }
            if selected(row) && arr.is_valid(row) {
                let v = arr.value(row);
                state.count += 1;
                sum = Some(sum.map_or(v, |old| old.wrapping_add(v)));
            }
            out.push(sum);
        }
        state.value = sum.map(|v| ScalarValue::Int64(Some(v)));
        return Ok(Arc::new(Int64Array::from(out)));
    }
    if (measure.op == Operation::Sum || average.is_some())
        && let (Some(arr), DataType::Decimal128(out_p, out_s)) = (
            values.as_any().downcast_ref::<Decimal128Array>(),
            &measure.output,
        )
    {
        let mut sum = match state.value {
            Some(ScalarValue::Decimal128(v, _, _)) => v,
            _ => None,
        };
        let mut out = Vec::with_capacity(arr.len());
        for (row, &new) in reset.iter().enumerate() {
            if new {
                sum = None;
                state.count = 0;
            }
            if selected(row) && arr.is_valid(row) {
                let v = arr.value(row);
                state.count += 1;
                sum = Some(match (sum, &average) {
                    (None, _) => v,
                    // Match DataFusion's native SumAccumulator<Decimal128Type>:
                    // wrapping addition without precision-value validation.
                    (Some(old), None) => old.wrapping_add(v),
                    (Some(old), Some(_)) => {
                        let Some(next) = old.checked_add(v) else {
                            return exec_err!("Arithmetic Overflow in AvgAccumulator");
                        };
                        next
                    }
                });
            }
            out.push(match (&average, sum) {
                (Some(avg), Some(v)) => Some(avg.avg(v, state.count as i128)?),
                (_, s) => s,
            });
        }
        state.value =
            sum.map(|v| ScalarValue::Decimal128(Some(v), arr.precision(), arr.scale()));
        return Ok(Arc::new(
            Decimal128Array::from(out).with_precision_and_scale(*out_p, *out_s)?,
        ));
    }
    if matches!(measure.op, Operation::Min | Operation::Max) {
        let is_min = measure.op == Operation::Min;
        if let Some(arr) = running_min_max_fast(
            &values,
            &measure.output,
            is_min,
            state,
            reset,
            &selected,
        )? {
            return Ok(arr);
        }
    }
    datafusion::common::internal_err!(
        "unsupported streaming numeric measure {:?} for {}",
        measure.op,
        measure.output
    )
}

fn running_min_max_fast(
    values: &ArrayRef,
    output_type: &DataType,
    is_min: bool,
    state: &mut Carry,
    reset: &[bool],
    selected: &impl Fn(usize) -> bool,
) -> Result<Option<ArrayRef>> {
    use datafusion::arrow::datatypes::{
        Date32Type, Date64Type, DurationMicrosecondType, DurationMillisecondType,
        DurationNanosecondType, DurationSecondType, Float32Type, Float64Type, Int8Type,
        Int16Type, Int32Type, Int64Type, Time32MillisecondType, Time32SecondType,
        Time64MicrosecondType, Time64NanosecondType, TimeUnit, TimestampMicrosecondType,
        TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType,
        UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    };
    use std::cmp::Ordering;
    let ord_cmp = |a: Ordering| {
        if is_min {
            a == Ordering::Less
        } else {
            a == Ordering::Greater
        }
    };

    macro_rules! prim_min_max {
        ($ty:ty, $variant:ident) => {
            primitive_min_max::<$ty>(
                values,
                output_type,
                state,
                reset,
                selected,
                |v| match v {
                    ScalarValue::$variant(x) => x,
                    _ => None,
                },
                |x| ScalarValue::$variant(Some(x)),
                |a, b| ord_cmp(a.cmp(&b)),
            )?
        };
        (float $ty:ty, $variant:ident) => {
            primitive_min_max::<$ty>(
                values,
                output_type,
                state,
                reset,
                selected,
                |v| match v {
                    ScalarValue::$variant(x) => x,
                    _ => None,
                },
                |x| ScalarValue::$variant(Some(x)),
                |a, b| ord_cmp(a.total_cmp(&b)),
            )?
        };
        (ts $ty:ty, $variant:ident, $tz:expr) => {{
            let tz = $tz.clone();
            primitive_min_max::<$ty>(
                values,
                output_type,
                state,
                reset,
                selected,
                |v| match v {
                    ScalarValue::$variant(x, _) => x,
                    _ => None,
                },
                move |x| ScalarValue::$variant(Some(x), tz.clone()),
                |a, b| ord_cmp(a.cmp(&b)),
            )?
        }};
    }

    macro_rules! str_min_max {
        (@push bytes $b:ident) => {
            |val, n| -> Result<()> {
                match val {
                    Some(s) => $b.append_value_n(s, n),
                    None => $b.append_nulls(n),
                }
                Ok(())
            }
        };
        (@push view $b:ident) => {
            |val, n| -> Result<()> {
                match val {
                    Some(s) => $b.try_append_value_n(s, n)?,
                    None => {
                        for _ in 0..n {
                            $b.append_null();
                        }
                    }
                }
                Ok(())
            }
        };
        ($kind:ident $arr_ty:ty, $variant:ident, $builder:expr) => {{
            let Some(arr) = values.as_any().downcast_ref::<$arr_ty>() else {
                return Ok(None);
            };
            let carried = match state.value.take() {
                Some(ScalarValue::$variant(v)) => v,
                _ => None,
            };
            let mut builder = $builder(arr.len());
            let next_carry = string_min_max_loop(
                arr.len(),
                |row| arr.is_valid(row).then(|| arr.value(row)),
                carried,
                is_min,
                &mut state.count,
                reset,
                selected,
                str_min_max!(@push $kind builder),
            )?;
            state.value = next_carry.map(|s| ScalarValue::$variant(Some(s)));
            Arc::new(builder.finish())
        }};
    }

    let array: ArrayRef = match output_type {
        DataType::Boolean => {
            let Some(arr) = values.as_any().downcast_ref::<BooleanArray>() else {
                return Ok(None);
            };
            let mut best = match state.value.take() {
                Some(ScalarValue::Boolean(v)) => v,
                _ => None,
            };
            let mut out = Vec::with_capacity(arr.len());
            for (row, &new) in reset.iter().enumerate() {
                if new {
                    best = None;
                    state.count = 0;
                }
                if selected(row) && arr.is_valid(row) {
                    let v = arr.value(row);
                    state.count += 1;
                    best =
                        Some(best.map_or(v, |old| {
                            if is_min { old.min(v) } else { old.max(v) }
                        }));
                }
                out.push(best);
            }
            state.value = best.map(|v| ScalarValue::Boolean(Some(v)));
            Arc::new(BooleanArray::from(out))
        }
        DataType::Int8 => prim_min_max!(Int8Type, Int8),
        DataType::Int16 => prim_min_max!(Int16Type, Int16),
        DataType::Int32 => prim_min_max!(Int32Type, Int32),
        DataType::Int64 => prim_min_max!(Int64Type, Int64),
        DataType::UInt8 => prim_min_max!(UInt8Type, UInt8),
        DataType::UInt16 => prim_min_max!(UInt16Type, UInt16),
        DataType::UInt32 => prim_min_max!(UInt32Type, UInt32),
        DataType::UInt64 => prim_min_max!(UInt64Type, UInt64),
        DataType::Float32 => prim_min_max!(float Float32Type, Float32),
        DataType::Float64 => prim_min_max!(float Float64Type, Float64),
        DataType::Decimal128(p, s) => {
            let (p, s) = (*p, *s);
            primitive_min_max::<Decimal128Type>(
                values,
                output_type,
                state,
                reset,
                selected,
                |v| match v {
                    ScalarValue::Decimal128(x, _, _) => x,
                    _ => None,
                },
                move |x| ScalarValue::Decimal128(Some(x), p, s),
                |a, b| ord_cmp(a.cmp(&b)),
            )?
        }
        DataType::Date32 => prim_min_max!(Date32Type, Date32),
        DataType::Date64 => prim_min_max!(Date64Type, Date64),
        DataType::Time32(TimeUnit::Second) => {
            prim_min_max!(Time32SecondType, Time32Second)
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            prim_min_max!(Time32MillisecondType, Time32Millisecond)
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            prim_min_max!(Time64MicrosecondType, Time64Microsecond)
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            prim_min_max!(Time64NanosecondType, Time64Nanosecond)
        }
        DataType::Timestamp(TimeUnit::Second, tz) => {
            prim_min_max!(ts TimestampSecondType, TimestampSecond, tz)
        }
        DataType::Timestamp(TimeUnit::Millisecond, tz) => {
            prim_min_max!(ts TimestampMillisecondType, TimestampMillisecond, tz)
        }
        DataType::Timestamp(TimeUnit::Microsecond, tz) => {
            prim_min_max!(ts TimestampMicrosecondType, TimestampMicrosecond, tz)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => {
            prim_min_max!(ts TimestampNanosecondType, TimestampNanosecond, tz)
        }
        DataType::Duration(TimeUnit::Second) => {
            prim_min_max!(DurationSecondType, DurationSecond)
        }
        DataType::Duration(TimeUnit::Millisecond) => {
            prim_min_max!(DurationMillisecondType, DurationMillisecond)
        }
        DataType::Duration(TimeUnit::Microsecond) => {
            prim_min_max!(DurationMicrosecondType, DurationMicrosecond)
        }
        DataType::Duration(TimeUnit::Nanosecond) => {
            prim_min_max!(DurationNanosecondType, DurationNanosecond)
        }
        DataType::Utf8 => str_min_max!(bytes StringArray, Utf8, |n| {
            GenericStringBuilder::<i32>::with_capacity(n, 0)
        }),
        DataType::LargeUtf8 => str_min_max!(bytes LargeStringArray, LargeUtf8, |n| {
            GenericStringBuilder::<i64>::with_capacity(n, 0)
        }),
        DataType::Utf8View => {
            str_min_max!(view StringViewArray, Utf8View, StringViewBuilder::with_capacity)
        }
        _ => return Ok(None),
    };
    Ok(Some(array))
}

#[expect(clippy::too_many_arguments)]
fn primitive_min_max<T: ArrowPrimitiveType>(
    values: &ArrayRef,
    output_type: &DataType,
    state: &mut Carry,
    reset: &[bool],
    selected: &impl Fn(usize) -> bool,
    extract: impl FnOnce(ScalarValue) -> Option<T::Native>,
    wrap: impl FnOnce(T::Native) -> ScalarValue,
    is_better: impl Fn(T::Native, T::Native) -> bool,
) -> Result<ArrayRef> {
    let arr = values
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .expect("running_window primitive min/max array matches output type");
    let mut best = state.value.take().and_then(extract);
    let mut out = Vec::with_capacity(arr.len());
    for (row, &new) in reset.iter().enumerate() {
        if new {
            best = None;
            state.count = 0;
        }
        if selected(row) && arr.is_valid(row) {
            let v = arr.value(row);
            state.count += 1;
            best = Some(match best {
                None => v,
                Some(old) if is_better(v, old) => v,
                Some(old) => old,
            });
        }
        out.push(best);
    }
    state.value = best.map(wrap);
    Ok(Arc::new(
        PrimitiveArray::<T>::from_iter(out).with_data_type(output_type.clone()),
    ))
}

#[expect(clippy::too_many_arguments)]
fn string_min_max_loop<'a>(
    len: usize,
    value_at: impl Fn(usize) -> Option<&'a str>,
    carried: Option<String>,
    is_min: bool,
    count: &mut u64,
    reset: &[bool],
    selected: &impl Fn(usize) -> bool,
    mut push_run: impl FnMut(Option<&str>, usize) -> Result<()>,
) -> Result<Option<String>> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Best {
        None,
        Carried,
        Batch(usize),
    }

    let resolve = |b: Best| match b {
        Best::None => None,
        Best::Carried => carried.as_deref(),
        Best::Batch(idx) => value_at(idx),
    };

    let mut best = if carried.is_some() {
        Best::Carried
    } else {
        Best::None
    };
    let mut run_best = Best::None;
    let mut run_len = 0usize;
    for (row, &new) in reset.iter().enumerate().take(len) {
        if new {
            best = Best::None;
            *count = 0;
        }
        if selected(row)
            && let Some(v) = value_at(row)
        {
            *count += 1;
            if resolve(best).is_none_or(|old| if is_min { v < old } else { v > old }) {
                best = Best::Batch(row);
            }
        }
        if run_len == 0 {
            run_best = best;
            run_len = 1;
        } else if best == run_best || (new && resolve(best) == resolve(run_best)) {
            run_best = best;
            run_len += 1;
        } else {
            push_run(resolve(run_best), run_len)?;
            run_best = best;
            run_len = 1;
        }
    }
    if run_len > 0 {
        push_run(resolve(run_best), run_len)?;
    }
    Ok(match best {
        Best::None => None,
        Best::Carried => carried,
        Best::Batch(idx) => value_at(idx).map(str::to_owned),
    })
}

// Nested ScalarValue variants can retain their source buffers. Compact the
// selected row before retaining it across batches, including nested children.
fn compact_scalar(array: &ArrayRef, row: usize) -> Result<ScalarValue> {
    let compact = take(array.as_ref(), &UInt64Array::from(vec![row as u64]), None)?;
    ScalarValue::try_from_array(&compact_array(&compact)?, 0)
}

#[cfg(test)]
mod tests;
