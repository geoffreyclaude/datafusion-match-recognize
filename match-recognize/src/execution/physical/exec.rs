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

//! DataFusion physical operator for `MATCH_RECOGNIZE`.
//!
//! [`MatchRecognizePatternExec`] stores the prepared matcher program and starts
//! one output stream per input partition. `construction` prepares its child
//! layout, while `display` formats `EXPLAIN` output, including bound VM
//! instructions.
//!
//! Matching can discard or repeat input rows, so its cardinality effect is
//! unknown. Cardinality-sensitive reductions must remain above the matcher.

use datafusion::common::stats::Precision;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{Result, exec_err, internal_err};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_plan::ColumnStatistics;
use datafusion::physical_plan::PhysicalExpr;
use datafusion::physical_plan::execution_plan::{
    Boundedness, ChildrenPropertiesMode, EmissionType, PlanProperties,
    ReplaceChildrenOptions, Statistics,
};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::statistics::{ChildStats, StatisticsArgs};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties,
    InputDistributionRequirements, SendableRecordBatchStream, apply_expression_roots,
};
use datafusion_hash_grouped_order::{
    BoundedPartitionFilter, GroupEmitOrder, GroupedOrderConsumer, GroupedOrderTarget,
    HashGroupedOrderExec, HashGroupedOrderRule, PartitionMaskExtractor,
};

use std::num::NonZeroUsize;
use std::sync::Arc;

use crate::config::MatchRecognizeConfig;
use crate::execution::physical::halo::{
    HALO_CHUNK_ID, HALO_GROUP_ID, HaloChunkExec, HaloFinalizeExec,
};
use crate::execution::physical::properties::{
    calc_requirements, compute_boundedness, get_partition_by_sort_exprs,
};

use crate::core::{EmptyMatchesMode, RowsPerMatch};
use crate::execution::matching::{
    ExecutableMatchProgram, ExecutableOutputFinalizer, ResolvedAfterMatchSkip,
};
use crate::nfa::PatternCompileLimits;
use crate::nfa_executor::{ExecutePatternInput, execute_pattern};
use datafusion::physical_expr_common::sort_expr::{
    LexOrdering, OrderingRequirements, PhysicalSortExpr,
};

mod construction;
mod display;
mod synthetic_row_filter;

pub use synthetic_row_filter::try_absorb_synthetic_row_filter;

pub(crate) use construction::PreparedPattern;
pub(crate) use construction::{
    MatchPlanLayout, PatternPreparationInput, prepare_pattern, runtime_symbol_ids,
    validate_compiled_symbol_alignment,
};
pub(crate) use display::MatchPlanDisplay;
use display::format_exec_display;

/// How long the partitioned stream must retain an open logical partition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PartitionRetention {
    /// Threshold flushing is safe for this pattern and evaluator program.
    ThresholdSafe,
    /// Flush only after the logical partition boundary is known.
    LogicalPartitionBoundaryOnly,
}

/// Records that a query passed the core-and-halo checks and stores its finite
/// maximum match length.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct HaloQualification {
    max_match_len: NonZeroUsize,
}

impl HaloQualification {
    fn for_program(program: &ExecutableMatchProgram) -> Option<Self> {
        let automaton = program.compiled_automaton();
        let requirements = program.stream_requirements();
        // Halo duplicates rows and changes physical neighbor boundaries.
        if !program.can_skip_candidate_evaluation
            || program.offset_columns.is_some()
            || program
                .classification
                .as_ref()
                .is_some_and(|c| c.needs_neighbors())
            || automaton.has_anchors()
            || !requirements.independent_candidate_starts
            || requirements.needs_complete_partition
            || automaton.min_match_rows() == 0
        {
            return None;
        }

        let max_match_len = NonZeroUsize::new(automaton.max_match_rows()?)?;
        let independent_skip = match program.after_match_skip() {
            ResolvedAfterMatchSkip::ToNextRow => true,
            ResolvedAfterMatchSkip::PastLastRow => {
                max_match_len.get() == 1 || program.non_overlapping_starts
            }
            _ => false,
        };
        if !independent_skip || !program.output_spec().navigation_offsets().is_zero() {
            return None;
        }

        match program.rows_per_match() {
            RowsPerMatch::OneRow
            | RowsPerMatch::AllRows(EmptyMatchesMode::Show | EmptyMatchesMode::Omit) => {
                Some(Self { max_match_len })
            }
            RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched) => None,
        }
    }

    pub(crate) const fn max_match_len(self) -> usize {
        self.max_match_len.get()
    }
}

impl PartitionRetention {
    pub(crate) fn for_program(program: &ExecutableMatchProgram) -> Self {
        if program.compiled_automaton().has_end_anchor()
            || program.stream_requirements().needs_complete_partition
        {
            Self::LogicalPartitionBoundaryOnly
        } else {
            Self::ThresholdSafe
        }
    }
}

/// Planning decisions applied to each execution of the physical operator.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlannedRuntimePolicy {
    pattern_compile_limits: PatternCompileLimits,
    compact_paths_disabled: bool,
    replay_free_disabled: bool,
    retention: PartitionRetention,
    parallel_qualification: Option<HaloQualification>,
    replay_free_pruning: bool,
    bounded_streaming_memory: bool,
}

fn supports_pruned_output(bound: &BoundMatchPlan) -> bool {
    use crate::execution::common::compaction::supports_flat_compaction;
    use crate::execution::matching::SelectedValue;

    let program = bound.program.as_ref();
    let output = program.output_plan();
    let ExecutableOutputFinalizer::DirectCounts { summaries } = output.finalizer() else {
        return false;
    };
    let stream = output.stream();
    let input_schema = bound.layout.input.schema();
    let supports_col = |i: usize| {
        input_schema
            .fields()
            .get(i)
            .is_some_and(|f| supports_flat_compaction(f.data_type()))
    };
    matches!(program.rows_per_match(), RowsPerMatch::OneRow)
        && !stream.emits_navigation_buffer_rows()
        && stream.navigation_offsets().is_zero()
        && !stream.has_classifier()
        && !stream.has_sequence_number()
        && !stream.has_excluded()
        && stream.classifier_bitset_symbol_ids().is_empty()
        && program
            .output_spec()
            .passthrough_input_indices()
            .iter()
            .all(|&i| supports_col(i))
        && summaries.iter().all(|s| match s.value() {
            SelectedValue::Count | SelectedValue::Metadata(_) => true,
            SelectedValue::Edge(e) => {
                e.logical_offset == 0
                    && e.physical_shift == 0
                    && supports_col(e.input_column)
            }
            SelectedValue::Reduction(r) => r.input_column < input_schema.fields().len(),
        })
        && bound.layout.partition_by.iter().all(|e| {
            e.data_type(input_schema.as_ref())
                .is_ok_and(|dt| supports_flat_compaction(&dt))
        })
}

impl PlannedRuntimePolicy {
    pub(crate) fn new(
        bound: &BoundMatchPlan,
        pattern_compile_limits: PatternCompileLimits,
        compact_paths_disabled: bool,
        replay_free_disabled: bool,
    ) -> Self {
        let program = bound.program.as_ref();
        let retention = PartitionRetention::for_program(program);
        let lane = program.base_variant().lane_scan_program();
        // Exact capacity rules out forks only with a nonempty frame.
        // Even overflow recovery must be local, so exclude row coordinates.
        let vm = program.vm_program();
        let local_registers = vm.aggregate_backend_set().is_registers_only()
            && vm
                .bound_state_cells()
                .iter()
                .all(|cell| cell.source().is_register_state_local())
            && vm
                .navigation_layout()
                .is_none_or(|layout| !layout.has_navigation());
        let replay_free_pruning = !replay_free_disabled
            && !compact_paths_disabled
            && retention == PartitionRetention::ThresholdSafe
            && matches!(
                program.after_match_skip(),
                ResolvedAfterMatchSkip::PastLastRow
            )
            && program.compiled_automaton().min_match_rows() > 0
            && lane.is_some_and(|lane| {
                lane.exact_capacity
                    && !lane.requires_partition_end()
                    && (local_registers
                        || program.is_mandatory_start_anchor_prunable()
                        || (program.is_purely_static_skippable()
                            && (lane.greedy_prefix_mask != 0
                                || !lane.sim_dom.is_empty())))
            })
            && supports_pruned_output(bound);
        let bounded_streaming_memory = replay_free_pruning
            && lane.is_some_and(|lane| lane.bounded_replay_lag.is_some());
        Self {
            pattern_compile_limits,
            compact_paths_disabled,
            replay_free_disabled,
            retention,
            parallel_qualification: HaloQualification::for_program(program),
            replay_free_pruning,
            bounded_streaming_memory,
        }
    }

    pub(crate) const fn retention(self) -> PartitionRetention {
        self.retention
    }

    #[cfg(all(test, feature = "sql"))]
    pub(in crate::execution) const fn replay_free_pruning(self) -> bool {
        self.replay_free_pruning
    }

    pub(crate) const fn bounded_streaming_memory(self) -> bool {
        self.bounded_streaming_memory
    }

    pub(crate) const fn parallel_qualification(self) -> Option<HaloQualification> {
        self.parallel_qualification
    }

    #[cfg(feature = "proto")]
    pub(crate) const fn pattern_compile_limits(self) -> PatternCompileLimits {
        self.pattern_compile_limits
    }

    #[cfg(feature = "proto")]
    pub(crate) const fn compact_paths_disabled(self) -> bool {
        self.compact_paths_disabled
    }

    #[cfg(feature = "proto")]
    pub(crate) const fn replay_free_disabled(self) -> bool {
        self.replay_free_disabled
    }

    pub(in crate::execution) fn apply(
        self,
        mut config: MatchRecognizeConfig,
    ) -> MatchRecognizeConfig {
        config.diagnostics.disable_compact_paths = !self.replay_free_pruning
            && (config.diagnostics.disable_compact_paths || self.compact_paths_disabled);
        // Freeze the plan-owned replay-free switch rather than OR-ing with a
        // later session override so execution always matches the planned policy.
        config.diagnostics.disable_replay_free_advance = self.replay_free_disabled;
        config.limits.pattern_max_permute_branches = config
            .limits
            .pattern_max_permute_branches
            .min(self.pattern_compile_limits.max_permute_branches);
        config.limits.pattern_max_nfa_states = config
            .limits
            .pattern_max_nfa_states
            .min(self.pattern_compile_limits.max_nfa_states);
        config.limits.pattern_max_epsilon_closure_entries = config
            .limits
            .pattern_max_epsilon_closure_entries
            .min(self.pattern_compile_limits.max_epsilon_closure_entries);
        config.limits.pattern_max_dense_transition_cells = config
            .limits
            .pattern_max_dense_transition_cells
            .min(self.pattern_compile_limits.max_dense_transition_cells);
        config
    }

    pub(crate) fn for_halo(self) -> Self {
        Self {
            retention: PartitionRetention::LogicalPartitionBoundaryOnly,
            parallel_qualification: None,
            replay_free_pruning: false,
            bounded_streaming_memory: false,
            ..self
        }
    }
}

/// Input layout, executable program, and display data for the physical operator.
#[derive(Clone, Debug)]
pub(crate) struct BoundMatchPlan {
    layout: MatchPlanLayout,
    program: Arc<ExecutableMatchProgram>,
    display: MatchPlanDisplay,
}

impl BoundMatchPlan {
    pub(crate) fn from_checked_parts(
        layout: MatchPlanLayout,
        program: Arc<ExecutableMatchProgram>,
        display: MatchPlanDisplay,
    ) -> Self {
        Self {
            layout,
            program,
            display,
        }
    }

    #[cfg(feature = "proto")]
    pub(crate) fn layout(&self) -> &MatchPlanLayout {
        &self.layout
    }

    #[cfg(feature = "proto")]
    pub(crate) fn program(&self) -> &Arc<ExecutableMatchProgram> {
        &self.program
    }

    #[cfg(feature = "proto")]
    pub(crate) fn display(&self) -> &MatchPlanDisplay {
        &self.display
    }
}

/// DataFusion physical operator that finds row-pattern matches.
///
/// It runs the NFA matcher, applies `DEFINE` predicates and `AFTER MATCH SKIP`,
/// and materializes the planned row or summary output, including requested
/// match metadata.
#[derive(Debug)]
pub struct MatchRecognizePatternExec {
    /// Input layout, executable program, and display data.
    bound: BoundMatchPlan,
    /// Planning decisions applied to each runtime session configuration.
    policy: PlannedRuntimePolicy,
    /// Rows where a match may start within each physical halo partition.
    candidate_start_core_rows: Option<NonZeroUsize>,
    /// Optional per-partition row limit pushed down by `LimitPushdown`.
    pub(super) fetch: Option<usize>,
    /// True when `fetch` was absorbed from a global `LIMIT` on a 1-partition
    /// matcher, pinning `input_distribution_requirements` to `SinglePartition`
    /// even if a child operator fans out during `EnsureRequirements`.
    single_partition_fetch: bool,
    /// Baseline metrics shared by partition-local streams.
    metrics: ExecutionPlanMetricsSet,
}

impl MatchRecognizePatternExec {
    fn input_needs_exchange_or_ordering(&self) -> Result<bool> {
        let input = &self.bound.layout.input;
        if input.boundedness() != Boundedness::Bounded {
            return Ok(false);
        }
        let dist_ok = self
            .input_distribution_requirements()
            .child_satisfaction(
                0,
                input.as_ref(),
                datafusion::physical_plan::ChildSatisfactionOptions::new()
                    .with_allow_subset(true),
            )?
            .is_satisfied();
        if !dist_ok {
            return Ok(true);
        }
        let Some(req) = self.required_input_ordering().into_iter().next().flatten()
        else {
            return Ok(false);
        };
        Ok(!input
            .equivalence_properties()
            .ordering_satisfy_requirement(req.into_single())?)
    }

    pub(super) fn with_match_aware_input(
        mut self,
        mr: &crate::planning::logical::MatchRecognize,
        allow_windows: bool,
        binder: &mut crate::execution::physical::planner::bind::PhysicalMatchBinder<'_>,
    ) -> Result<Self> {
        use crate::execution::physical::{classification, virtual_input};
        let prefer_narrow_booleans =
            allow_windows && self.input_needs_exchange_or_ordering()?;
        let aware = self.bound.program.as_ref();
        let layout = &self.bound.layout;
        let order = layout.order_by.as_deref().unwrap_or_default();
        let bound = classification::bind_post_order_input(
            &layout.input,
            aware,
            mr,
            &layout.partition_by,
            order,
            allow_windows,
            prefer_narrow_booleans,
        )?;
        let had_classification = bound.is_some();
        let mut bound = bound.unwrap_or_else(|| classification::BoundInput {
            input: layout.input.clone(),
            classification: None,
            offsets: None,
            rules: Vec::new(),
            unused_window_columns: std::collections::HashSet::new(),
        });
        let compact = if allow_windows {
            virtual_input::compact(mr, aware, &mut bound, &layout.partition_by, order)?
        } else {
            None
        };
        if !had_classification && compact.is_none() {
            return Ok(self);
        }
        let mapping = if let Some(compact) = compact {
            if let Some((logical, full)) = compact.rebound {
                // A fresh binding must not restore bypass after halo planning
                // required ordered, partitioned input.
                let bypass = self.bound.layout.bypass_never_ordering;
                self.bound = binder.bind(&logical, &[full])?;
                self.bound.layout = self
                    .bound
                    .layout
                    .rebuild_with_bypass(bypass, self.bound.program.as_ref())?;
            }
            bound.input = compact.input;
            Some(Arc::new(compact.mapping))
        } else {
            None
        };
        let program = Arc::make_mut(&mut self.bound.program);
        let aware = &mut *program;
        aware.virtual_input = mapping;
        // Absorbed Boolean fields or offset columns become placeholders after
        // this point. Rebuild the filter from classifier inputs instead of
        // retaining stale slots. When neither classification nor offsets ran
        // (e.g. compaction only stripped fallback scratch), keep the filter
        // bound against the real transport Boolean columns.
        if bound.classification.is_some() || bound.offsets.is_some() {
            aware.pre_sort_filter = None;
        }
        if let Some(classification) = bound.classification {
            if aware.can_skip_candidate_evaluation {
                if bound.offsets.is_none() {
                    aware.pre_sort_filter = classification.partition_filter(
                        aware.base_variant().automaton().required_anchors(),
                    );
                }
                aware.packed_anchors =
                    crate::execution::classification::PackedAnchors::bind(
                        &classification,
                        aware.base_variant().automaton(),
                    )
                    .map(Arc::new);
            }
            aware.classification = Some(Arc::new(classification));
        }
        aware.offset_columns = bound.offsets.map(Arc::new);
        self.bound.layout = self.bound.layout.rebuild_with_input(bound.input, program)?;
        self.refresh_policy();
        Ok(self)
    }

    fn refresh_policy(&mut self) {
        let refreshed = PlannedRuntimePolicy::new(
            &self.bound,
            self.policy.pattern_compile_limits,
            self.policy.compact_paths_disabled,
            self.policy.replay_free_disabled,
        );
        self.policy = if self.candidate_start_core_rows.is_some() {
            refreshed.for_halo()
        } else {
            refreshed
        };
        sync_cache_for_policy_and_fetch(&mut self.bound, self.policy, self.fetch);
    }

    fn rebuild_with_child(
        &self,
        input: Arc<dyn ExecutionPlan>,
        properties_mode: ChildrenPropertiesMode,
    ) -> Result<Self> {
        // The executable program holds checked physical column indices. A
        // property rebuild does not rebind those indices, including prepared
        // Boolean DEFINE slots, output columns, and partition/order keys.
        if input.schema() != self.bound.layout.input.schema() {
            return internal_err!(
                "MATCH_RECOGNIZE replacement child schema must equal the prepared input schema"
            );
        }
        let layout = match properties_mode {
            ChildrenPropertiesMode::Keep
                if self.grouped_input().is_none()
                    && input.downcast_ref::<HashGroupedOrderExec>().is_none() =>
            {
                MatchPlanLayout {
                    input,
                    ..self.bound.layout.clone()
                }
            }
            _ => self
                .bound
                .layout
                .rebuild_with_input(input, self.program().as_ref())?,
        };
        let mut bound = BoundMatchPlan::from_checked_parts(
            layout,
            Arc::clone(self.program()),
            self.bound.display.clone(),
        );
        sync_cache_for_policy_and_fetch(&mut bound, self.policy, self.fetch);
        Ok(Self {
            bound,
            policy: self.policy,
            candidate_start_core_rows: self.candidate_start_core_rows,
            fetch: self.fetch,
            single_partition_fetch: self.single_partition_fetch,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// Construct the operator from records already checked by physical planning.
    pub(super) fn new(mut bound: BoundMatchPlan, policy: PlannedRuntimePolicy) -> Self {
        sync_cache_for_policy_and_fetch(&mut bound, policy, None);
        Self {
            bound,
            policy,
            candidate_start_core_rows: None,
            fetch: None,
            single_partition_fetch: false,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    #[cfg(feature = "proto")]
    pub(crate) fn from_proto_parts(
        mut bound: BoundMatchPlan,
        policy: PlannedRuntimePolicy,
        candidate_start_core_rows: Option<NonZeroUsize>,
        fetch: Option<usize>,
        single_partition_fetch: bool,
    ) -> Self {
        sync_cache_for_policy_and_fetch(&mut bound, policy, fetch);
        let single_partition_fetch = fetch.is_some() && single_partition_fetch;
        Self {
            bound,
            policy,
            candidate_start_core_rows,
            fetch,
            single_partition_fetch,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    #[cfg(feature = "proto")]
    pub(crate) fn encode_to_proto(
        &self,
        ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<datafusion_proto::protobuf::PhysicalPlanNode> {
        let Self {
            bound,
            policy,
            candidate_start_core_rows,
            fetch,
            single_partition_fetch,
            metrics: _,
        } = self;
        crate::proto::pattern_exec::encode_pattern_exec(
            bound,
            *policy,
            *candidate_start_core_rows,
            *fetch,
            *single_partition_fetch,
            ctx,
        )
    }

    pub(crate) fn with_candidate_start_core_rows(
        mut self,
        core_rows: NonZeroUsize,
    ) -> Self {
        self.candidate_start_core_rows = Some(core_rows);
        self.policy = self.policy.for_halo();
        if self.bound.layout.bypass_never_ordering {
            self.bound.layout = self
                .bound
                .layout
                .rebuild_with_bypass(false, self.program().as_ref())
                .expect("recomputing layout for halo core rows");
        }
        sync_cache_for_policy_and_fetch(&mut self.bound, self.policy, self.fetch);
        self
    }

    pub(crate) fn into_halo_pipeline(
        self,
        core_rows: NonZeroUsize,
        output_partitions: usize,
        qualification: HaloQualification,
        private_chunk: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if output_partitions == 0 {
            return internal_err!(
                "MATCH_RECOGNIZE halo pipeline requires an output partition"
            );
        }

        let original_program = Arc::clone(self.program());
        let needs_match_numbers = original_program
            .output_plan()
            .match_number_column()
            .is_some();
        let original_ordering = self.bound.layout.order_by.clone();
        // Deduplicate repeated PARTITION BY keys (valid in SQL under ALL ROWS PER MATCH)
        // so chunk ordering, hash partitioning, and parallel finalization match
        // `LexOrdering::new`'s deduplicated key prefix.
        let partition_by = super::dedup_exprs(&self.bound.layout.partition_by);
        let keyed = !partition_by.is_empty();
        let mut partition_by_sort_keys = Vec::new();
        if keyed {
            for sort_expr in self.partition_by_sort_keys()? {
                if !partition_by_sort_keys
                    .iter()
                    .any(|existing: &PhysicalSortExpr| existing.expr.eq(&sort_expr.expr))
                {
                    partition_by_sort_keys.push(sort_expr);
                }
            }
        }
        let required_input_ordering = if keyed {
            LexOrdering::new(
                partition_by_sort_keys
                    .iter()
                    .chain(original_ordering.iter().flatten())
                    .cloned(),
            )
        } else {
            original_ordering.clone()
        };
        // For keyed Halo with column partition keys, omit the synthetic
        // HALO_GROUP_ID and key chunks directly by `[partition_by..., HALO_CHUNK_ID]`.
        // This keeps chunk IDs collision-free across multiple partitions/workers
        // (`parallel_keyed = true`), preserves Hash partitioning for single-stage
        // private_chunk aggregates, and lets HaloFinalizeExec renumber
        // MATCH_NUMBER() in parallel by key.
        let parallel_keyed = keyed
            && partition_by
                .iter()
                .all(|expr| expr.downcast_ref::<Column>().is_some())
            && partition_by_sort_keys.len() == partition_by.len()
            && partition_by_sort_keys
                .iter()
                .all(|sort| sort.expr.downcast_ref::<Column>().is_some());
        let halo = HaloChunkExec::try_new(
            Arc::clone(&self.bound.layout.input),
            required_input_ordering,
            original_ordering.clone(),
            partition_by.clone(),
            core_rows.get(),
            qualification.max_match_len(),
            parallel_keyed,
        )?;
        let group_input_index = halo.group_column_index();
        let chunk_input_index = halo.chunk_column_index();
        let halo: Arc<dyn ExecutionPlan> = Arc::new(halo);
        let group_input_expr = group_input_index.map(|index| {
            Arc::new(Column::new(HALO_GROUP_ID, index)) as Arc<dyn PhysicalExpr>
        });
        let chunk_input_expr = Arc::new(Column::new(HALO_CHUNK_ID, chunk_input_index))
            as Arc<dyn PhysicalExpr>;
        let mut private_input_exprs = if parallel_keyed {
            let mut exprs = Vec::with_capacity(partition_by.len() + 1);
            exprs.extend(partition_by.iter().cloned());
            exprs
        } else {
            let mut exprs =
                Vec::with_capacity(1 + usize::from(group_input_expr.is_some()));
            if let Some(group_input_expr) = &group_input_expr {
                exprs.push(Arc::clone(group_input_expr));
            }
            exprs
        };
        private_input_exprs.push(Arc::clone(&chunk_input_expr));
        let repartition = RepartitionExec::try_new(
            halo,
            datafusion::physical_plan::Partitioning::Hash(
                private_input_exprs.clone(),
                output_partitions,
            ),
        )?
        .with_preserve_order();
        let repartition: Arc<dyn ExecutionPlan> = Arc::new(repartition);
        struct ParallelFinalizePlan {
            partition_by_sort_keys: Vec<(usize, datafusion::arrow::compute::SortOptions)>,
            chunk_output_index: usize,
            drop_columns: Vec<usize>,
        }
        let mut parallel_finalize_plan: Option<ParallelFinalizePlan> = None;
        let halo_program = Arc::new(if private_chunk {
            original_program
                .with_appended_passthroughs(&repartition.schema(), &[chunk_input_index])?
        } else if needs_match_numbers && parallel_keyed {
            let orig_passthrough =
                original_program.output_spec().passthrough_input_indices();
            let mut extra_input_indices = Vec::new();
            let mut finalize_sort_keys = Vec::with_capacity(partition_by_sort_keys.len());
            let mut drop_columns = Vec::new();
            for sort_expr in &partition_by_sort_keys {
                let col = sort_expr
                    .expr
                    .downcast_ref::<Column>()
                    .expect("parallel keyed halo checked column partition keys");
                let output_index = if let Some(pos) =
                    orig_passthrough.iter().position(|&idx| idx == col.index())
                {
                    pos
                } else {
                    let out_idx = orig_passthrough.len() + extra_input_indices.len();
                    extra_input_indices.push(col.index());
                    drop_columns.push(out_idx);
                    out_idx
                };
                finalize_sort_keys.push((output_index, sort_expr.options));
            }
            let chunk_output_index = orig_passthrough.len() + extra_input_indices.len();
            extra_input_indices.push(chunk_input_index);
            drop_columns.push(chunk_output_index);
            parallel_finalize_plan = Some(ParallelFinalizePlan {
                partition_by_sort_keys: finalize_sort_keys,
                chunk_output_index,
                drop_columns,
            });
            original_program
                .with_appended_passthroughs(&repartition.schema(), &extra_input_indices)?
        } else if needs_match_numbers {
            match group_input_index {
                Some(group_input_index) => original_program.with_appended_passthroughs(
                    &repartition.schema(),
                    &[group_input_index, chunk_input_index],
                )?,
                None => original_program.with_appended_passthroughs(
                    &repartition.schema(),
                    &[chunk_input_index],
                )?,
            }
        } else {
            // Private keys still partition input and bound core-owned starts.
            // Only global match-number finalization needs them in output.
            // Keeping the original output also lets pruned summaries retain
            // just cardinality instead of gathering discarded chunk IDs.
            original_program.with_extended_input_schema(&repartition.schema())?
        });
        let layout = MatchPlanLayout::try_new(
            repartition,
            private_input_exprs,
            original_ordering,
            halo_program.as_ref(),
        )?;
        let match_number_column = halo_program
            .output_plan()
            .match_number_column()
            .map(|column| column.index());
        let matcher = MatchRecognizePatternExec::new(
            BoundMatchPlan::from_checked_parts(
                layout,
                halo_program,
                self.bound.display.clone(),
            ),
            self.policy.for_halo(),
        )
        .with_candidate_start_core_rows(core_rows);
        let matcher: Arc<dyn ExecutionPlan> = Arc::new(matcher);
        if private_chunk {
            let chunk = original_program
                .output_spec()
                .passthrough_input_indices()
                .len();
            return super::halo::project_group_chunk(matcher, Some(chunk));
        }
        if match_number_column.is_none() {
            return Ok(matcher);
        }
        let original_schema = Arc::clone(original_program.output_schema());
        if let Some(ParallelFinalizePlan {
            partition_by_sort_keys,
            chunk_output_index,
            drop_columns,
        }) = parallel_finalize_plan
        {
            let matcher_schema = matcher.schema();
            let key_output_exprs = partition_by_sort_keys
                .iter()
                .map(|&(idx, _)| {
                    Arc::new(Column::new(matcher_schema.field(idx).name(), idx))
                        as Arc<dyn PhysicalExpr>
                })
                .collect::<Vec<_>>();
            let repartition_by_key: Arc<dyn ExecutionPlan> = Arc::new(
                RepartitionExec::try_new(
                    matcher,
                    datafusion::physical_plan::Partitioning::Hash(
                        key_output_exprs,
                        output_partitions,
                    ),
                )?
                .with_preserve_order(),
            );
            let finalized = HaloFinalizeExec::try_new_parallel_keyed(
                repartition_by_key,
                original_schema,
                partition_by_sort_keys,
                chunk_output_index,
                match_number_column,
                drop_columns,
            )?;
            return Ok(Arc::new(finalized));
        }
        let first_hidden_output_index = original_program
            .output_spec()
            .passthrough_input_indices()
            .len();
        let group_output_index = keyed.then_some(first_hidden_output_index);
        let chunk_output_index = first_hidden_output_index + usize::from(keyed);
        let mut merge_ordering = Vec::with_capacity(1 + usize::from(keyed));
        if let Some(group_output_index) = group_output_index {
            merge_ordering.push(PhysicalSortExpr {
                expr: Arc::new(Column::new(HALO_GROUP_ID, group_output_index)),
                options: datafusion::arrow::compute::SortOptions::new(false, false),
            });
        }
        merge_ordering.push(PhysicalSortExpr {
            expr: Arc::new(Column::new(HALO_CHUNK_ID, chunk_output_index)),
            options: datafusion::arrow::compute::SortOptions::new(false, false),
        });
        let chunk_output_ordering = LexOrdering::new(merge_ordering)
            .expect("halo merge key makes the ordering nonempty");
        let merged: Arc<dyn ExecutionPlan> =
            Arc::new(SortPreservingMergeExec::new(chunk_output_ordering, matcher));
        let finalized = HaloFinalizeExec::try_new(
            merged,
            original_schema,
            group_output_index,
            chunk_output_index,
            match_number_column,
        )?;
        Ok(Arc::new(finalized))
    }

    pub(crate) fn program(&self) -> &Arc<ExecutableMatchProgram> {
        &self.bound.program
    }

    pub(crate) fn is_halo(&self) -> bool {
        self.candidate_start_core_rows.is_some()
    }

    pub(in crate::execution) const fn policy(&self) -> PlannedRuntimePolicy {
        self.policy
    }

    /// Return the partition key expressions and options in boundary-encoding order.
    /// A grouped producer supplies these even when different keys leave in hash order.
    pub fn partition_by_sort_keys(&self) -> Result<Vec<PhysicalSortExpr>> {
        if let Some(group) = self.grouped_input() {
            return Ok(group
                .output_group_keys()
                .iter()
                .zip(group.partition_sort_options())
                .map(|(expr, options)| PhysicalSortExpr::new(Arc::clone(expr), *options))
                .collect());
        }
        if self.can_bypass_ordering_for_never() {
            return Ok(vec![]);
        }
        if self.bound.layout.ordered_partition_by_indices.len()
            != self.bound.layout.partition_by.len()
        {
            return exec_err!(
                "MATCH_RECOGNIZE requires ordered input covering every PARTITION BY key"
            );
        }
        get_partition_by_sort_exprs(
            &self.bound.layout.input,
            &self.bound.layout.partition_by,
            &self.bound.layout.ordered_partition_by_indices,
        )
    }

    /// Return the expressions DataFusion uses to repartition the input.
    pub fn partition_keys(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        self.bound.layout.partition_by.clone()
    }

    /// When the pattern is statically impossible (`NormalizedPattern::Never`),
    /// no unmatched rows are emitted, no matcher-side navigation/on-demand
    /// predicates can fail, and every `PARTITION BY`/`ORDER BY` key is a plain
    /// infallible column reference, the matcher emits zero rows regardless of
    /// input order or partitioning while still draining its child stream so
    /// upstream I/O and SQL errors surface normally.
    fn can_bypass_ordering_for_never(&self) -> bool {
        self.bound.layout.bypass_never_ordering
            && self.candidate_start_core_rows.is_none()
    }
}

impl DisplayAs for MatchRecognizePatternExec {
    fn fmt_as(
        &self,
        _t: DisplayFormatType,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        format_exec_display(self, f)
    }
}

impl ExecutionPlan for MatchRecognizePatternExec {
    fn name(&self) -> &'static str {
        Self::static_name()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.bound.layout.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.bound.layout.input]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        let program_roots = self.program().physical_expr_roots();
        let layout_roots = self.bound.layout.partition_by.iter();
        apply_expression_roots(layout_roots.chain(program_roots.iter()), f)
    }

    fn replace_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
        options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return internal_err!(
                "MatchRecognizePatternExec expected 1 child, got {}",
                children.len()
            );
        }

        let input = children.swap_remove(0);
        Ok(Arc::new(
            self.rebuild_with_child(input, options.children_properties)?,
        ))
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

    fn fetch(&self) -> Option<usize> {
        self.fetch
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        let mut bound = self.bound.clone();
        sync_cache_for_policy_and_fetch(&mut bound, self.policy, limit);
        let single_partition_fetch = limit.is_some()
            && (self.single_partition_fetch
                || self.properties().output_partitioning().partition_count() == 1);
        Some(Arc::new(Self {
            bound,
            policy: self.policy,
            candidate_start_core_rows: self.candidate_start_core_rows,
            fetch: limit,
            single_partition_fetch,
            metrics: ExecutionPlanMetricsSet::new(),
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        log::debug!("Executing MatchRecognizePatternExec for partition {partition}");
        let partition_count = self.properties().output_partitioning().partition_count();
        if partition >= partition_count {
            return internal_err!(
                "MatchRecognizePatternExec invalid partition {partition} (expected < {partition_count})"
            );
        }
        if self.fetch == Some(0) {
            datafusion::physical_plan::metrics::BaselineMetrics::new(
                &self.metrics,
                partition,
            )
            .done();
            return Ok(Box::pin(
                datafusion::physical_plan::EmptyRecordBatchStream::new(self.schema()),
            ));
        }
        let base_flush = context.session_config().batch_size().max(1);
        let flush_threshold = self
            .fetch
            .map_or(base_flush, |limit| base_flush.min(limit).max(1));

        // Read session settings when registered; otherwise use the defaults.
        let mr_config = context
            .session_config()
            .options()
            .extensions
            .get::<MatchRecognizeConfig>()
            .cloned()
            .unwrap_or_default();
        let mr_config = self.policy.apply(mr_config);

        use crate::execution::stream::MatchInput;
        let input_stream = match self.grouped_input() {
            Some(grouped) => {
                let needed = Some(
                    self.program()
                        .referenced_input_columns(grouped.schema().fields().len()),
                );
                MatchInput::Grouped(grouped.execute_grouped_with_needed_columns(
                    partition,
                    Arc::clone(&context),
                    needed,
                )?)
            }
            None => MatchInput::Ordered(
                self.bound
                    .layout
                    .input
                    .execute(partition, Arc::clone(&context))?,
            ),
        };

        // Small cores need session-sized batches; large cores must not shrink
        // their output batches and stall workers behind the ordered merge.
        // When `fetch` is set, clamp coalescing to `fetch` so we flush and stop early.
        let output_batch_size = self.candidate_start_core_rows.and_then(|core| {
            let target = core.get().max(flush_threshold);
            let target = self.fetch.map_or(target, |limit| target.min(limit).max(1));
            NonZeroUsize::new(target)
        });

        execute_pattern(ExecutePatternInput {
            input: input_stream,
            program: Arc::clone(&self.bound.program),
            partition_by_sort_keys: self.partition_by_sort_keys()?,
            retention: self.policy.retention(),
            replay_free_pruning: self.policy.replay_free_pruning,
            candidate_start_core_rows: self.candidate_start_core_rows,
            output_batch_size,
            flush_threshold,
            fetch: self.fetch,
            config: mr_config,
            metrics_set: self.metrics.clone(),
            task_context: context,
            partition,
        })
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        let [input_stats] = input_stats else {
            return internal_err!(
                "MatchRecognizePatternExec expected statistics for 1 child, got {}",
                input_stats.len()
            );
        };
        let n_partitions = self.properties().output_partitioning().partition_count();
        if self.fetch == Some(0)
            || (self.fetch.is_some() && args.partition().is_none() && n_partitions == 0)
        {
            let mut empty = Statistics::new_unknown(&self.schema());
            empty.num_rows = Precision::Exact(0);
            empty.total_byte_size = Precision::Exact(0);
            for col in &mut empty.column_statistics {
                col.null_count = Precision::Exact(0);
                col.distinct_count = Precision::Exact(0);
                col.byte_size = Precision::Exact(0);
            }
            return Ok(Arc::new(empty));
        }
        let stats = compute_partition_statistics(input_stats.as_ref(), self.program());
        let Some(fetch) = self.fetch else {
            return Ok(Arc::new(stats));
        };
        // `self.fetch` stops each output partition independently, matching
        // DataFusion's per-partition fetch statistics contract.
        let stats = if args.partition().is_some() || n_partitions <= 1 {
            stats.with_fetch(Some(fetch), 0, 1)?
        } else {
            stats
                .with_fetch(Some(fetch.saturating_mul(n_partitions)), 0, 1)?
                .to_inexact()
        };
        Ok(Arc::new(stats))
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        // The direct group stream guarantees contiguous keys and within-key order.
        // Its producer owns any upstream ordering required by the Linear mode.
        if self.grouped_input().is_some() || self.can_bypass_ordering_for_never() {
            return vec![None];
        }
        // Require every partition key before the within-partition ordering.
        let partition_bys = &self.bound.layout.partition_by;
        let order_keys: &[PhysicalSortExpr] = match &self.bound.layout.order_by {
            Some(v) => &v[..],
            None => &[],
        };

        let requirement = if self.bound.layout.ordered_partition_by_indices.len()
            < partition_bys.len()
        {
            calc_requirements(partition_bys, order_keys)
        } else {
            let reordered: Vec<_> = self
                .bound
                .layout
                .ordered_partition_by_indices
                .iter()
                .map(|idx| Arc::clone(&partition_bys[*idx]))
                .collect();
            calc_requirements(&reordered, order_keys)
        };

        vec![requirement]
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        if self.can_bypass_ordering_for_never() {
            return InputDistributionRequirements::new(vec![
                datafusion::physical_plan::Distribution::UnspecifiedDistribution,
            ]);
        }
        // Once a global LIMIT is absorbed into `self.fetch` on a 1-partition
        // matcher, pin the input to `SinglePartition` so re-running
        // `EnsureRequirements` cannot fan out a keyed `HashGroupedOrderExec`
        // below to N partitions and multiply the enforced limit by N. Keep
        // `KeyPartitioned` for multi-partition matchers (where `GlobalLimitExec`
        // sits above `CoalescePartitionsExec`) and 0-partition hash plans.
        if self.single_partition_fetch
            && self.properties().output_partitioning().partition_count() > 0
        {
            return InputDistributionRequirements::new(vec![
                datafusion::physical_plan::Distribution::SinglePartition,
            ]);
        }
        let keys = self.partition_keys();

        let distribution = if keys.is_empty() {
            datafusion::physical_plan::Distribution::SinglePartition
        } else {
            datafusion::physical_plan::Distribution::KeyPartitioned(keys)
        };

        InputDistributionRequirements::new(vec![distribution])
    }

    /// Report whether output preserves row order within each physical partition.
    ///
    /// Order is preserved only if:
    /// - `AFTER MATCH SKIP` is `PastLastRow`, so matches do not overlap;
    /// - PREV/NEXT output offsets are zero, so no navigation context can reorder rows; and
    /// - the rows-per-match mode does not emit unordered unmatched rows.
    ///
    /// Navigation context invalidates inherited input ordering, while valid
    /// match-number/sequence orderings remain available in the plan properties.
    /// DataFusion supplies sorting when a consumer requires it.
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![self.bound.layout.maintains_input_order]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        // Once a global LIMIT is absorbed into `self.fetch` on a 1-partition
        // matcher, re-running `EnsureRequirements` must not fan out its input
        // to N partitions (which would multiply the enforced limit by N).
        vec![!self.can_bypass_ordering_for_never() && self.fetch.is_none()]
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner().with_output_rows_skew())
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        ctx: &datafusion::physical_plan::proto::ExecutionPlanEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto::protobuf::PhysicalPlanNode>> {
        self.encode_to_proto(ctx).map(Some)
    }
}

fn sync_cache_for_policy_and_fetch(
    bound: &mut BoundMatchPlan,
    policy: PlannedRuntimePolicy,
    fetch: Option<usize>,
) {
    let program = bound.program.as_ref();
    let bounded_storage = program.compiled_automaton().max_match_rows().is_some()
        || policy.bounded_streaming_memory();
    // Use program retention rather than `policy.retention()`: Halo sets
    // `LogicalPartitionBoundaryOnly` only to flush per fixed-size chunk, and
    // `for_halo()` already clears `bounded_streaming_memory` for unbounded patterns.
    let boundedness = compute_boundedness(
        bound.layout.input.boundedness(),
        PartitionRetention::for_program(program),
        bounded_storage,
        program.rows_per_match(),
    );
    if bound.layout.cache.boundedness != boundedness {
        let updated =
            PlanProperties::clone(&bound.layout.cache).with_boundedness(boundedness);
        bound.layout.cache = Arc::new(updated);
    }
    adjust_cache_for_fetch(&mut bound.layout, fetch);
}

fn adjust_cache_for_fetch(layout: &mut MatchPlanLayout, fetch: Option<usize>) {
    let Some(limit) = fetch else {
        return;
    };
    let should_bound = limit == 0
        || (matches!(
            layout.cache.boundedness,
            Boundedness::Unbounded {
                requires_infinite_memory: false
            }
        ) && matches!(
            layout.cache.emission_type,
            EmissionType::Incremental | EmissionType::Both
        ));
    if should_bound && layout.cache.boundedness != Boundedness::Bounded {
        let updated =
            PlanProperties::clone(&layout.cache).with_boundedness(Boundedness::Bounded);
        layout.cache = Arc::new(updated);
    }
}

/// Project child statistics onto the columns emitted by `MATCH_RECOGNIZE`.
///
/// Projects input statistics to the output schema and adds unknown statistics
/// for generated columns (metadata, classifier bitsets, and summaries).
fn compute_partition_statistics(
    input_stats: &Statistics,
    program: &ExecutableMatchProgram,
) -> Statistics {
    let output_spec = program.output_spec();
    // Row finalizers, including non-native ONE ROW summaries, can emit the
    // same consuming rows after a restart.
    let overlaps = matches!(
        program.output_plan().finalizer(),
        ExecutableOutputFinalizer::Rows
    ) && !matches!(
        program.after_match_skip(),
        ResolvedAfterMatchSkip::PastLastRow
    ) && program
        .compiled_automaton()
        .max_match_rows()
        .is_none_or(|max_rows| max_rows > 1);
    // The output stream can also repeat rows as PREV/NEXT context for each
    // match. Native summaries and inline running PREV/NEXT keep context private.
    let can_repeat_rows = overlaps
        || program
            .output_plan()
            .stream()
            .emits_navigation_buffer_rows();

    // Keep statistics for selected passthrough columns in output order.
    let mut column_statistics: Vec<ColumnStatistics> = Vec::new();
    for &input_idx in output_spec.passthrough_input_indices() {
        let mut column = input_stats
            .column_statistics
            .get(input_idx)
            .cloned()
            .unwrap_or_else(ColumnStatistics::new_unknown);
        if can_repeat_rows {
            column.null_count = Precision::Absent;
            column.sum_value = Precision::Absent;
            column.byte_size = Precision::Absent;
        }
        column_statistics.push(column);
    }

    // Generated metadata columns have no useful child statistics.
    for _ in output_spec.metadata_columns() {
        column_statistics.push(ColumnStatistics::new_unknown());
    }

    // Classifier bitsets are also generated by this operator.
    for _ in output_spec.classifier_bitset_symbols() {
        column_statistics.push(ColumnStatistics::new_unknown());
    }

    for _ in 0..program.output_plan().summary_count() {
        column_statistics.push(ColumnStatistics::new_unknown());
    }

    let (num_rows, total_byte_size) = if can_repeat_rows {
        (Precision::Absent, Precision::Absent)
    } else {
        (input_stats.num_rows, input_stats.total_byte_size)
    };
    Statistics {
        num_rows,
        total_byte_size,
        column_statistics,
    }
    .to_inexact()
}

impl MatchRecognizePatternExec {
    /// Return row-local evidence that can rule out every match in a partition.
    /// A surviving partition still feeds all its rows to the matcher.
    pub fn pre_sort_partition_filter(&self) -> Option<Arc<dyn PartitionMaskExtractor>> {
        let program = self.program().as_ref();
        let automaton = program.compiled_automaton();
        let min_rows = automaton.min_match_rows();
        if self.candidate_start_core_rows.is_some()
            || self.bound.layout.partition_by.is_empty()
            || min_rows == 0
            || program.rows_per_match()
                == &RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched)
        {
            return None;
        }
        // Only whole-partition anchored patterns (`^ ... $`) impose an upper
        // bound on partition length.
        let max_rows = (automaton.has_mandatory_start_anchor_prefix()
            && automaton.anchored_at_end())
        .then(|| automaton.max_match_rows())
        .flatten();
        if !program.can_skip_candidate_evaluation
            || program.offset_columns.is_some()
            || program
                .classification
                .as_ref()
                .is_some_and(|c| c.needs_neighbors())
        {
            return None;
        }
        BoundedPartitionFilter::wrap(program.pre_sort_filter.clone(), min_rows, max_rows)
    }
}

/// Construct a grouping rule restricted to SQL row-pattern matching.
/// The caller chooses whether ancestors need cross-key order for this input.
pub fn match_recognize_grouped_order_rule(
    emit_order: GroupEmitOrder,
    prune_partitions: bool,
) -> HashGroupedOrderRule {
    HashGroupedOrderRule::with_consumers(
        Default::default(),
        vec![Arc::new(MatcherConsumer {
            emit_order,
            prune_partitions,
        })],
    )
}

#[derive(Debug)]
struct MatcherConsumer {
    emit_order: GroupEmitOrder,
    prune_partitions: bool,
}

impl GroupedOrderConsumer for MatcherConsumer {
    fn partition_zeros_normalized(&self) -> bool {
        // SQL partition keys normalize floating-point zeros and NaNs before grouping.
        true
    }

    fn match_consumer(&self, node: &dyn ExecutionPlan) -> Option<GroupedOrderTarget> {
        let matcher = node.downcast_ref::<MatchRecognizePatternExec>()?;
        let layout = &matcher.bound.layout;
        let sort = layout.input.downcast_ref::<SortExec>()?;
        // Halo core selection is in physical chunk coordinates. Its logical
        // partition key is not a certificate for grouping complete SQL partitions.
        if matcher.candidate_start_core_rows.is_some()
            || !within_key_order(
                layout.partition_by.as_slice(),
                layout.order_by.as_ref(),
                sort.expr().get(layout.partition_by.len()..)?,
            )
        {
            return None;
        }
        Some(GroupedOrderTarget {
            partition_by: layout.partition_by.clone(),
            emit_order: self.emit_order,
            partition_filter: self
                .prune_partitions
                .then(|| matcher.pre_sort_partition_filter())
                .flatten(),
        })
    }
}

/// A stronger suffix can break ties, but the requested order must come first.
/// Partition keys in ORDER BY are constant inside their own logical group.
fn within_key_order(
    keys: &[Arc<dyn PhysicalExpr>],
    required: Option<&LexOrdering>,
    actual: &[PhysicalSortExpr],
) -> bool {
    let is_key = |sort: &PhysicalSortExpr| keys.iter().any(|key| key.eq(&sort.expr));
    let mut available = actual.iter().filter(|sort| !is_key(sort));
    required
        .into_iter()
        .flat_map(|ordering| ordering.iter())
        .filter(|sort| !is_key(sort))
        .all(|wanted| available.next() == Some(wanted))
}

fn compatible_group(
    group: &HashGroupedOrderExec,
    keys: &[Arc<dyn PhysicalExpr>],
    order: Option<&LexOrdering>,
) -> bool {
    // A replacement child may share the schema and have entirely different
    // grouping semantics. Require the same key set in either permutation.
    keys.len() == group.output_group_keys().len()
        && group
            .output_group_keys()
            .iter()
            .all(|key| keys.iter().any(|k| k.eq(key)))
        && keys
            .iter()
            .all(|key| group.output_group_keys().iter().any(|k| k.eq(key)))
        && within_key_order(keys, order, group.output_group_order())
}

impl MatchRecognizePatternExec {
    fn grouped_input(&self) -> Option<&HashGroupedOrderExec> {
        if self.bound.layout.grouped_input && self.candidate_start_core_rows.is_none() {
            self.bound
                .layout
                .input
                .downcast_ref::<HashGroupedOrderExec>()
        } else {
            None
        }
    }

    pub(crate) fn uses_unordered_grouped_input(&self) -> bool {
        self.grouped_input()
            .is_some_and(|group| group.properties().output_ordering().is_none())
    }
}

#[cfg(test)]
mod stateful_tests;
#[cfg(test)]
mod tests;
