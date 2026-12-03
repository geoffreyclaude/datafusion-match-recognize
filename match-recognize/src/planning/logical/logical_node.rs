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

use super::program::{
    LogicalMatchOutput, LogicalMatchProgram, LogicalMatchProgramInput,
    LogicalSymbolPredicate, effective_deferred_columns_for_program,
};
use super::{
    ExecutableMatchProgramInput, LogicalManagedAggregate, LogicalSymbolId,
    LogicalSymbolInput, ManagedAggregateInput, utils,
};
#[cfg(any(test, feature = "internal-bench"))]
use crate::core::classifier_bits_col_name;
use crate::core::{
    EmptyMatchesMode, MatchMetadataColumn, MatchRecognizeOutputSpec, MatchSummaryField,
    RowsPerMatch,
};
use crate::planning::bound_expr_lowering::{LoweredSourceMatch, lower_bound_match_spec};
use crate::planning::define::{MatchRecognizeRequirements, requirements_for_lowered};
use crate::planning::hybrid_guard::build_logical_hybrid_guard;
use crate::planning::logical::utils::{
    ExprBindings, build_match_aware_schema, extend_required_indices_from_exprs,
};
use crate::planning::logical::{
    ExtractionKind, sequence_sort_expr, valid_match_row_expr,
};
use crate::planning::measures::{aggregate_selected_rows, one_row_group_exprs};
use crate::planning::source::{
    BoundMatchSpec, CanonicalBoundMatchSpec, MatchRecognizePlanningCapabilities,
    canonicalize_bound_match_spec,
};
use crate::planning::{MatchRecognizePlanningContext, NamedExpr};
use datafusion::arrow::array::BinaryViewBuilder;
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::common::float_semantics::has_float_leaf;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::common::{Column, DFSchema, DFSchemaRef, Result, plan_err};
use datafusion::logical_expr::Extension;
use datafusion::logical_expr::expr::Cast;
use datafusion::logical_expr::{
    ColumnarValue, Expr, ExprFunctionExt, ExprSchemable, LogicalPlan, Projection,
    ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility, col, lit,
};
use std::cmp::Ordering;
use std::collections::{BTreeSet, HashSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, LazyLock};

/// DataFusion's logical-plan node for matching patterns in ordered rows.
#[derive(Clone, Debug)]
pub struct MatchRecognize {
    input: Arc<LogicalPlan>,
    schema: DFSchemaRef,
    program: Arc<LogicalMatchProgram>,

    /// Validated source request retained so an exporter can reproduce it exactly.
    ///
    /// Source lowering retains this request for later export. Optimizers and
    /// tests may construct a node without it when they do not need to recover
    /// the source request.
    bound_source: Option<Arc<BoundMatchSource>>,

    /// Original prepared input expressions, shared across optimizer rebuilds.
    /// The match program references their columns; export still needs to prove
    /// that a rewritten input computes the same values for those columns.
    prepared_exprs: Arc<[NamedExpr]>,
}

/// The validated input, request, and enabled features needed to rebuild a
/// source-level `MATCH_RECOGNIZE` operation.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundMatchSource {
    input: Arc<LogicalPlan>,
    spec: CanonicalBoundMatchSpec,
    capabilities: MatchRecognizePlanningCapabilities,
    requirements: MatchRecognizeRequirements,
}

impl BoundMatchSource {
    /// Validate and normalize a source request using its actual function context.
    pub fn try_new(
        context: &mut dyn MatchRecognizePlanningContext,
        input: LogicalPlan,
        spec: BoundMatchSpec,
        capabilities: MatchRecognizePlanningCapabilities,
    ) -> Result<Self> {
        Ok(Self::try_new_and_lower(context, input, spec, capabilities)?.0)
    }

    pub(crate) fn try_new_and_lower(
        context: &mut dyn MatchRecognizePlanningContext,
        input: LogicalPlan,
        spec: BoundMatchSpec,
        capabilities: MatchRecognizePlanningCapabilities,
    ) -> Result<(Self, LoweredSourceMatch)> {
        let spec = canonicalize_bound_match_spec(input.schema(), spec, capabilities)?;
        let lowered = lower_bound_match_spec(context, &input, &spec)?;
        let requirements = requirements_for_lowered(&lowered.spec);
        Ok((
            Self {
                input: Arc::new(input),
                spec,
                capabilities,
                requirements,
            },
            lowered,
        ))
    }

    /// Return the source-level input associated with this request.
    pub fn input(&self) -> &LogicalPlan {
        self.input.as_ref()
    }

    /// Return the canonical request retained for lowering and source export.
    pub fn canonical_spec(&self) -> &CanonicalBoundMatchSpec {
        &self.spec
    }

    /// Return the source features checked during canonicalization.
    #[cfg(test)]
    pub const fn capabilities(&self) -> MatchRecognizePlanningCapabilities {
        self.capabilities
    }

    /// Normalized DEFINE requirements of the retained source before runtime pruning.
    pub fn requirements(&self) -> &MatchRecognizeRequirements {
        &self.requirements
    }
}

impl PartialEq for MatchRecognize {
    fn eq(&self, other: &Self) -> bool {
        self.input == other.input
            && self.schema == other.schema
            && self.program == other.program
            && self.prepared_exprs == other.prepared_exprs
    }
}

impl Eq for MatchRecognize {}

impl Hash for MatchRecognize {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.input.hash(state);
        self.schema.hash(state);
        self.program.hash(state);
        self.prepared_exprs.hash(state);
    }
}

// Logical ordering ignores the bound source request.
impl PartialOrd for MatchRecognize {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        macro_rules! cmp_value {
            ($left:expr, $right:expr) => {
                match $left.partial_cmp($right) {
                    Some(Ordering::Equal) => {}
                    cmp => return cmp,
                }
            };
        }

        cmp_value!(self.input, &other.input);
        cmp_value!(self.program.partition_by(), other.program.partition_by());
        cmp_value!(self.program.order_by(), other.program.order_by());
        cmp_value!(self.program.after_skip(), other.program.after_skip());
        cmp_value!(
            self.program.rows_per_match(),
            other.program.rows_per_match()
        );
        cmp_value!(self.program.pattern(), other.program.pattern());

        self.eq(other).then_some(Ordering::Equal)
    }
}

fn fmt_list(f: &mut fmt::Formatter, label: &str, list: &[String]) -> fmt::Result {
    if !list.is_empty() {
        write!(f, " {}=[{}]", label, list.join(", "))?;
    }
    Ok(())
}

impl fmt::Display for MatchRecognize {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "MatchRecognize:")?;
        let partition_strs: Vec<String> = self
            .program
            .partition_by()
            .iter()
            .map(|e| e.to_string())
            .collect();
        fmt_list(f, "partition_by", &partition_strs)?;

        let order_strs: Vec<String> = self
            .program
            .order_by()
            .iter()
            .map(|e| e.to_string())
            .collect();
        fmt_list(f, "order_by", &order_strs)?;

        write!(f, " after_skip=[{}]", self.program.after_skip())?;
        write!(f, " pattern=[{}]", self.program.pattern())?;

        if !self.program.symbols().is_empty() {
            let names = self.program.symbol_names().collect::<Vec<_>>();
            write!(f, " symbols=[{}]", names.join(","))?;
        }

        write!(f, " rows_per_match=[{}]", self.program.rows_per_match())?;

        let define_strs: Vec<String> = self
            .program
            .static_defines()
            .map(|ne| format!("{}: {}", ne.name, ne.expr.clone().unalias_nested().data))
            .collect();
        fmt_list(f, "defines", &define_strs)?;

        format_candidate_defines(&self.program, f)?;

        if !self.program.selected_match_summaries().is_empty() {
            let summaries = self
                .program
                .selected_match_summaries()
                .iter()
                .map(|summary| {
                    let display_expr =
                        Expr::AggregateFunction(summary.aggregate().clone())
                            .unalias_nested()
                            .data;
                    format!("{}: {}", summary.column_name(), display_expr)
                })
                .collect::<Vec<_>>();
            fmt_list(f, "selected_summaries", &summaries)?;
        }

        if !self.program.output().is_empty() {
            write!(
                f,
                " {}",
                self.program
                    .output()
                    .display_with_df_schema(self.input.schema())
            )?;
        }
        Ok(())
    }
}

impl MatchRecognize {
    /// Create a checked low-level node from a fully assembled match program.
    ///
    /// `program.output` selects either ordinary matcher rows with an explicit
    /// rows-per-match mode or matcher-owned selected summaries. Every selected
    /// summary pairs its stable typed field with the exact aggregate evaluated
    /// over its private row selection.
    ///
    /// Source adapters and ordinary programmatic builders should use
    /// [`crate::planning::plan_match_recognize_from_source`] instead. That complete-plan
    /// entry point retains the bound source and adds final output planning.
    /// Caller-supplied patterns accept greedy and reluctant quantifiers;
    /// possessive variants are reserved for proven internal optimizations.
    /// Program structure and static predicate dependencies are checked before
    /// resolving static predicate types against the input schema.
    #[cfg(any(test, feature = "internal-bench"))]
    #[doc(hidden)]
    pub fn try_new(
        input: LogicalPlan,
        program: LogicalMatchProgramInput,
    ) -> Result<Self> {
        validate_programmatic_input(input.schema(), &program)?;
        Self::try_new_inner(Arc::new(input), program, None)
    }

    pub(crate) fn try_new_with_source(
        input: LogicalPlan,
        program: LogicalMatchProgramInput,
        bound_source: Arc<BoundMatchSource>,
    ) -> Result<Self> {
        let expected = &bound_source.canonical_spec().as_spec().symbols;
        let actual = program
            .symbols
            .iter()
            .map(|symbol| symbol.name.as_str())
            .collect::<Vec<_>>();
        if actual.as_slice() != expected.as_slice() {
            return datafusion::common::plan_err!(
                "MATCH_RECOGNIZE logical symbol order differs from canonical source order"
            );
        }
        Self::try_new_inner(Arc::new(input), program, Some(bound_source))
    }

    fn try_new_inner(
        input: Arc<LogicalPlan>,
        program: LogicalMatchProgramInput,
        bound_source: Option<Arc<BoundMatchSource>>,
    ) -> Result<Self> {
        let mut program = LogicalMatchProgram::try_new(program)?;
        for symbol in &mut program.symbols {
            if let LogicalSymbolPredicate::Static { expr } = &mut symbol.predicate {
                match expr.get_type(input.schema())? {
                    DataType::Boolean => {}
                    DataType::Null => {
                        let inner = std::mem::replace(expr, lit(true));
                        *expr = Expr::Cast(Cast::new(Box::new(inner), DataType::Boolean));
                    }
                    data_type => {
                        return datafusion::common::plan_err!(
                            "MATCH_RECOGNIZE static predicate for symbol '{}' must be Boolean, got {data_type}",
                            symbol.name
                        );
                    }
                }
            }
        }
        Self::from_program(input, program, bound_source, Arc::default())
    }

    fn from_program(
        input: Arc<LogicalPlan>,
        program: LogicalMatchProgram,
        bound_source: Option<Arc<BoundMatchSource>>,
        prepared_exprs: Arc<[NamedExpr]>,
    ) -> Result<Self> {
        crate::planning::type_validation::validate_schema(input.schema())?;
        validate_rebuilt_matcher_exprs(input.schema(), &program)?;
        for symbol in program.symbols() {
            if let Some(expr) = symbol.predicate().static_expr() {
                crate::planning::type_validation::validate_retained_expr(
                    expr,
                    input.schema(),
                )?;
            }
        }
        validate_candidate_types(&program, input.schema())?;
        let program = program.with_pruned_selected_summary_input(input.schema())?;
        validate_selected_match_summaries(input.schema(), &program)?;
        let program = Arc::new(program.with_matcher_input_slots(input.schema())?);
        let schema = program.output().build_df_schema(input.schema())?;
        crate::planning::type_validation::validate_schema(&schema)?;
        Ok(Self {
            input,
            schema,
            program,
            bound_source,
            prepared_exprs,
        })
    }

    /// Rebuild the logical node from replacement input and expressions.
    pub(crate) fn rebuild_with(
        &self,
        input: Arc<LogicalPlan>,
        exprs: Vec<Expr>,
        output: LogicalMatchOutput,
    ) -> Result<Self> {
        if input.schema() == self.input.schema()
            && &output == self.program.output()
            && exprs == self.expr_adapter().expressions()
        {
            let mut rebuilt = self.clone();
            rebuilt.input = input;
            return Ok(rebuilt);
        }
        let program = self.expr_adapter().rebuild(exprs, output)?;
        Self::from_program(
            input,
            program,
            self.bound_source.clone(),
            Arc::clone(&self.prepared_exprs),
        )
    }

    /// Rebuild the logical node while only changing its complete output
    /// contract.
    pub(crate) fn rebuild_with_output(&self, output: LogicalMatchOutput) -> Result<Self> {
        self.rebuild_with(
            Arc::clone(&self.input),
            self.expr_adapter().expressions(),
            output,
        )
    }

    fn expr_adapter(&self) -> MatchRecognizeExprAdapter<'_> {
        MatchRecognizeExprAdapter::new(self)
    }

    /// Prune the complete output contract to columns referenced by a parent
    /// projection.
    pub(crate) fn pruned_output_for_projection_exprs(
        &self,
        projection_exprs: &[Expr],
    ) -> Option<LogicalMatchOutput> {
        let required_indices =
            utils::required_output_indices(&self.schema, projection_exprs);
        self.program.output().prune(&required_indices)
    }

    /// Return the child logical plan.
    pub fn input(&self) -> &LogicalPlan {
        self.input.as_ref()
    }

    /// Return the node's derived output schema.
    pub fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    /// Return the checked logical match program.
    pub(crate) fn program(&self) -> &LogicalMatchProgram {
        &self.program
    }

    /// Return source provenance when this node came from a source adapter.
    pub(crate) fn bound_source(&self) -> Option<&BoundMatchSource> {
        self.bound_source.as_deref()
    }

    pub(crate) fn with_prepared_exprs(mut self, expressions: Vec<NamedExpr>) -> Self {
        self.prepared_exprs = expressions.into();
        self
    }

    /// Return the original defining expression of a prepared input column.
    /// Source exporters use it to reject changes hidden by projection merging.
    #[cfg(feature = "substrait")]
    pub(crate) fn prepared_expr(&self, name: &str) -> Option<&Expr> {
        self.prepared_exprs
            .iter()
            .find(|expression| expression.name == name)
            .map(|expression| &expression.expr)
    }

    /// Return the source form of a retained prepared input expression.
    ///
    /// Export rebases window keys to their source expressions.
    #[cfg(feature = "substrait")]
    pub(crate) fn prepared_source_expr(&self, name: &str) -> Option<&Expr> {
        self.prepared_expr(name).map(|expr| {
            crate::planning::phases::prepared_key_source(expr).unwrap_or(expr)
        })
    }
}

#[cfg(any(test, feature = "internal-bench"))]
fn validate_programmatic_input(
    schema: &DFSchema,
    program: &LogicalMatchProgramInput,
) -> Result<()> {
    crate::planning::source::validate_source_pattern_quantifiers(&program.pattern)?;
    for field in schema.fields() {
        let name = field.name();
        let is_metadata = MatchMetadataColumn::all()
            .into_iter()
            .any(|column| column.as_ref() == name);
        let is_classifier = program
            .symbols
            .iter()
            .any(|symbol| classifier_bits_col_name(&symbol.name) == *name);
        let is_summary = program
            .output
            .summary_fields()
            .any(|summary| summary.column_name() == *name);
        if is_metadata || is_classifier || is_summary {
            return datafusion::common::plan_err!(
                "MATCH_RECOGNIZE programmatic input field '{name}' collides with a generated MATCH_RECOGNIZE column"
            );
        }
    }
    Ok(())
}

fn validate_rebuilt_matcher_exprs(
    input_schema: &DFSchema,
    program: &LogicalMatchProgram,
) -> Result<()> {
    for expr in program.partition_by() {
        expr.get_type(input_schema)?;
        crate::planning::type_validation::validate_expr(expr, input_schema)?;
    }
    for sort in program.order_by() {
        sort.expr.get_type(input_schema)?;
        crate::planning::type_validation::validate_expr(&sort.expr, input_schema)?;
    }
    Ok(())
}

fn validate_selected_match_summaries(
    input_schema: &DFSchema,
    program: &LogicalMatchProgram,
) -> Result<()> {
    let Some(input_spec) = program.selected_match_summary_input_spec() else {
        return Ok(());
    };
    let summary_input_schema = input_spec.build_df_schema(input_schema)?;
    for summary in program.selected_match_summaries() {
        let expr = Expr::AggregateFunction(summary.aggregate().clone());
        crate::planning::type_validation::validate_expr(&expr, &summary_input_schema)?;
        let (_, inferred) = expr.to_field(summary_input_schema.as_ref())?;
        let inferred = MatchSummaryField::new(summary.output_id(), inferred);
        if &inferred != summary.field() {
            return datafusion::common::plan_err!(
                "MATCH_RECOGNIZE selected summary {} has output field {:?}, but its aggregate infers {:?}",
                summary.output_id(),
                summary.field().arrow_field(),
                inferred.arrow_field()
            );
        }
    }
    Ok(())
}

fn validate_candidate_types(
    program: &LogicalMatchProgram,
    input_schema: &DFSchemaRef,
) -> Result<()> {
    let schema = build_match_aware_schema(
        input_schema,
        &program.symbol_names().map(str::to_owned).collect(),
    )?;
    for symbol in program.symbols() {
        for expr in [
            symbol.predicate().local_expr(),
            symbol.predicate().deferred_expr(),
        ]
        .into_iter()
        .flatten()
        {
            crate::planning::type_validation::validate_expr(expr, &schema)?;
        }
    }
    for extraction in program.static_extractions() {
        crate::planning::type_validation::validate_retained_expr(
            extraction.expr(),
            &schema,
        )?;
    }
    for aggregate in program.managed_aggregates() {
        crate::planning::type_validation::validate_retained_expr(
            &Expr::AggregateFunction(aggregate.func().clone()),
            &schema,
        )?;
    }
    Ok(())
}

fn format_candidate_defines(
    program: &LogicalMatchProgram,
    f: &mut fmt::Formatter,
) -> fmt::Result {
    let static_extraction_strs: Vec<String> = program
        .static_extractions()
        .iter()
        .map(|extraction| {
            let kind_str = match extraction.kind() {
                ExtractionKind::BooleanAnd => "and_bool",
                ExtractionKind::BooleanOr => "or_bool",
                ExtractionKind::Scalar => "scalar",
            };
            format!(
                "{} ({}): {}",
                extraction.column_name(),
                kind_str,
                extraction.expr().clone().unalias_nested().data
            )
        })
        .collect();
    fmt_list(f, "static_extractions", &static_extraction_strs)?;

    let inc_define_strs: Vec<String> = program
        .symbols()
        .iter()
        .filter_map(|symbol| {
            let expr = symbol.predicate().local_expr()?;
            Some(format!(
                "{}: {}",
                symbol.name(),
                expr.clone().unalias_nested().data
            ))
        })
        .collect();
    fmt_list(f, "incremental_defines", &inc_define_strs)?;

    let agg_strs: Vec<String> = program
        .managed_aggregates()
        .iter()
        .map(|agg| {
            let display_expr = Expr::AggregateFunction(agg.func().clone())
                .unalias_nested()
                .data;
            format!("{}: {}", agg.column_name(), display_expr)
        })
        .collect();
    fmt_list(f, "managed_aggregates", &agg_strs)?;

    Ok(())
}

fn extend_required_inputs(
    program: &LogicalMatchProgram,
    input_schema: &DFSchemaRef,
    required_input_indices: &mut HashSet<usize>,
) {
    extend_required_indices_from_exprs(
        required_input_indices,
        input_schema,
        program.symbols().iter().flat_map(|symbol| {
            let predicate = symbol.predicate();
            predicate
                .local_expr()
                .into_iter()
                .chain(predicate.deferred_expr())
        }),
    );
    for agg in program.managed_aggregates() {
        extend_required_indices_from_exprs(
            required_input_indices,
            input_schema,
            agg.func().params.args.iter(),
        );
        extend_required_indices_from_exprs(
            required_input_indices,
            input_schema,
            agg.func().params.order_by.iter().map(|sort| &sort.expr),
        );
    }
}

impl datafusion::logical_expr::UserDefinedLogicalNodeCore for MatchRecognize {
    fn name(&self) -> &str {
        "MatchRecognize"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![self.input()]
    }

    fn schema(&self) -> &DFSchemaRef {
        self.schema()
    }

    fn expressions(&self) -> Vec<Expr> {
        // Precomputed static `defines` and `static_extractions` are excluded —
        // the child Projection consumes their column references to compute
        // __mr_symbol_* columns, allowing OptimizeProjections to prune dead
        // columns. Demanded static defines are included because the matcher
        // evaluates them directly and relies on SimplifyExpressions.
        self.expr_adapter().expressions()
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self}")
    }

    fn prevent_predicate_push_down_columns(&self) -> HashSet<String> {
        let input_schema = self.input().schema();
        let partition_fields = self
            .program()
            .partition_by()
            .iter()
            .filter_map(|expr| match expr {
                Expr::Column(column) => input_schema
                    .qualified_field_with_name(column.relation.as_ref(), &column.name)
                    .ok()
                    .map(|(qualifier, field)| (qualifier, field.name())),
                _ => None,
            })
            .collect::<HashSet<_>>();
        let passthrough = self.program().output_spec().passthrough_input_indices();

        let mut protected = self
            .schema()
            .fields()
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                passthrough.get(*index).is_none_or(|&input_index| {
                    let (qualifier, field) = input_schema.qualified_field(input_index);
                    !partition_fields.contains(&(qualifier, field.name()))
                })
            })
            .map(|(_, field)| field.name().clone())
            .collect::<HashSet<_>>();

        // DataFusion checks only the name and moves the original predicate.
        // A bare reference can bind differently when the child also has a
        // hidden field of the same name.
        let mut input_names = HashSet::new();
        for field in input_schema.fields() {
            if !input_names.insert(field.name()) {
                protected.insert(field.name().clone());
            }
        }
        protected
    }

    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        if inputs.len() != 1 {
            return datafusion::common::plan_err!(
                "MatchRecognize expects 1 input, got {}",
                inputs.len()
            );
        }

        let new_child_schema = inputs[0].schema();
        let new_output = self
            .program()
            .output()
            .remap(self.input().schema(), new_child_schema);

        // Non-demanded static defines and static extractions stay outside the
        // rewrite adapter (their child Projection owns their expressions).
        self.rebuild_with(Arc::new(inputs[0].clone()), exprs, new_output)
    }

    fn necessary_children_exprs(
        &self,
        output_columns: &[usize],
    ) -> Option<Vec<Vec<usize>>> {
        let program = self.program();
        let input_schema = self.input().schema();
        let passthrough_input_indices = program.output_spec().passthrough_input_indices();
        let num_passthrough = passthrough_input_indices.len();

        let mut required_input_indices = HashSet::new();

        for &output_idx in output_columns {
            if output_idx < num_passthrough {
                let input_idx = passthrough_input_indices[output_idx];
                required_input_indices.insert(input_idx);
            }
        }

        for expr in program.partition_by() {
            extend_required_indices_from_exprs(
                &mut required_input_indices,
                input_schema,
                std::iter::once(expr),
            );
        }

        for sort_expr in program.order_by() {
            extend_required_indices_from_exprs(
                &mut required_input_indices,
                input_schema,
                std::iter::once(&sort_expr.expr),
            );
        }

        // Demanded static predicates read the raw leaves in the matcher; their
        // child membership fields are placeholders and cannot keep those inputs live.
        extend_required_indices_from_exprs(
            &mut required_input_indices,
            input_schema,
            program
                .symbols()
                .iter()
                .filter_map(crate::planning::logical::LogicalSymbol::demanded_expr),
        );

        // Keep every declared schema-edge slot. Static expressions themselves
        // stay outside DataFusion's rewrite list because the child Projection
        // owns their raw dependencies.
        utils::extend_required_indices_from_names(
            &mut required_input_indices,
            input_schema,
            program.matcher_input_slots().iter().map(|slot| {
                program
                    .internal_slot_name(slot.owner())
                    .expect("validated internal slot belongs to its program")
            }),
        );

        extend_required_inputs(program, input_schema, &mut required_input_indices);

        // Selected summaries consume the already-pruned private ordinary matcher
        // stream, so its passthrough indices already capture every raw child
        // column they depend on (including qualifier-disambiguated duplicate
        // column names).
        if let Some(input_spec) = program.selected_match_summary_input_spec() {
            required_input_indices
                .extend(input_spec.passthrough_input_indices().iter().copied());
        }

        let mut main_input_result: Vec<usize> =
            required_input_indices.into_iter().collect();
        main_input_result.sort_unstable();
        Some(vec![main_input_result])
    }
}

impl MatchRecognize {
    /// Expand an explicitly requested one-row boundary whose measures require
    /// DataFusion aggregation. The boundary exposes the first selected row and
    /// stable summary fields, including after a caller prunes or reorders them.
    pub(crate) fn grouped_output_plan(&self) -> Result<Option<LogicalPlan>> {
        let program = self.program();
        let LogicalMatchOutput::SelectedSummaries {
            spec,
            input_spec,
            summaries,
        } = program.output()
        else {
            return Ok(None);
        };
        let input = self.input().schema();
        let private = input_spec.build_df_schema(input)?;
        let raw_float_key =
            self.bound_source().is_none() && program.has_float_partition_keys(input)?;
        if summaries.iter().all(|summary| {
            summary.qualifies_for_direct(
                program,
                input_spec,
                private.as_ref(),
                input.as_ref(),
                !raw_float_key,
            )
        }) {
            return Ok(None);
        }
        // The private aggregate inputs and the visible representative can have
        // independent projections. Include the grouping and sequence columns
        // even when neither is exposed at the old boundary.
        let mut columns = input_spec
            .passthrough_input_indices()
            .iter()
            .chain(spec.passthrough_input_indices())
            .copied()
            .collect::<BTreeSet<_>>();
        for key in program.partition_by() {
            for column in key.column_refs() {
                columns.insert(input.index_of_column(column)?);
            }
        }
        let mut metadata = MatchMetadataColumn::public_output().to_vec();
        for column in spec.metadata_columns() {
            if !metadata.contains(column) {
                metadata.push(*column);
            }
        }
        let classifiers = spec
            .classifier_bitset_symbols()
            .iter()
            .chain(input_spec.classifier_bitset_symbols())
            .cloned()
            .collect::<BTreeSet<_>>();
        let row_spec = MatchRecognizeOutputSpec::with_validated_navigation_offsets(
            columns.into_iter().collect(),
            metadata,
            classifiers.into_iter().collect(),
            spec.navigation_offsets(),
        );
        let rows = self.rebuild_with_output(LogicalMatchOutput::rows(
            RowsPerMatch::AllRows(EmptyMatchesMode::Show),
            row_spec,
        ))?;
        let rows = LogicalPlan::Extension(Extension {
            node: Arc::new(rows),
        });
        let mut bindings = ExprBindings::new(
            rows.schema(),
            self.schema().fields().iter().map(|f| f.name().as_str()),
        );
        let mut keys = one_row_group_exprs(program.partition_by());
        for key in &mut keys {
            *key = qualify_columns(key.clone(), rows.schema())?;
        }
        if raw_float_key {
            // Without SQL's prepared key, the matcher uses Arrow total-order
            // equality. DataFusion GROUP BY normalizes signed zeros and NaNs.
            for key in &mut keys {
                if has_float_leaf(&key.get_type(rows.schema())?) {
                    *key = RAW_GROUP_KEY.call(vec![key.clone()]);
                }
            }
        }
        let mut groups = Vec::with_capacity(keys.len());
        for key in keys {
            let before = bindings.binding_count();
            let bound = bindings.bind(key);
            if bindings.binding_count() > before {
                groups.push(bound);
            }
        }
        let group_count = bindings.binding_count();
        let visible = spec.build_df_schema(input)?;
        let mut outputs = Vec::with_capacity(self.schema().fields().len());
        for column in visible.columns() {
            let value = Expr::Column(column.clone());
            if value == col(MatchMetadataColumn::MatchNumber.as_ref()) {
                outputs.push(value);
            } else {
                let first =
                    datafusion::functions_aggregate::first_last::first_value_udaf()
                        .call(vec![value])
                        .order_by(vec![sequence_sort_expr()])
                        .filter(valid_match_row_expr())
                        .build()?;
                outputs.push(
                    Expr::Column(bindings.register_occurrence(first))
                        .alias_qualified(column.relation, column.name),
                );
            }
        }
        for summary in summaries {
            let aggregate = qualify_columns(
                Expr::AggregateFunction(summary.aggregate().clone()),
                &private,
            )?;
            outputs.push(
                Expr::Column(bindings.register_occurrence(aggregate))
                    .alias(summary.column_name()),
            );
        }
        let aggregates = bindings.aliased_expressions_from(group_count).collect();
        let grouped = aggregate_selected_rows(rows, groups, aggregates)?;
        Ok(Some(LogicalPlan::Projection(
            Projection::try_new_with_schema(
                outputs,
                Arc::new(grouped),
                Arc::clone(self.schema()),
            )?,
        )))
    }
}

/// Qualify column references against the schema in which they were validated so
/// widening the row stream cannot make them ambiguous.
fn qualify_columns(expr: Expr, schema: &DFSchema) -> Result<Expr> {
    expr.transform_up(|node| {
        if let Expr::Column(ref column) = node
            && let Some(index) = schema.maybe_index_of_column(column)
        {
            let (qualifier, field) = schema.qualified_field(index);
            let resolved = Column::new(qualifier.cloned(), field.name());
            if resolved != *column {
                return Ok(Transformed::yes(Expr::Column(resolved)));
            }
        }
        Ok(Transformed::no(node))
    })
    .data()
}

// Used only for source-less programmatic nodes, which cannot be exported to Substrait.
#[derive(Debug, PartialEq, Eq, Hash)]
struct RawGroupKey;

static RAW_GROUP_KEY: LazyLock<Arc<ScalarUDF>> =
    LazyLock::new(|| Arc::new(ScalarUDF::new_from_impl(RawGroupKey)));
static RAW_KEY_SIGNATURE: LazyLock<Signature> =
    LazyLock::new(|| Signature::any(1, Volatility::Immutable));

pub(crate) fn raw_group_key_udf() -> Arc<ScalarUDF> {
    Arc::clone(&RAW_GROUP_KEY)
}

impl ScalarUDFImpl for RawGroupKey {
    fn name(&self) -> &str {
        "__mr_raw_group_key"
    }
    fn signature(&self) -> &Signature {
        &RAW_KEY_SIGNATURE
    }
    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        if arg_types.len() != 1 {
            return datafusion::common::internal_err!(
                "__mr_raw_group_key expects 1 argument, got {}",
                arg_types.len()
            );
        }
        Ok(DataType::BinaryView)
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [arg] = args.args.as_slice() else {
            return datafusion::common::internal_err!(
                "__mr_raw_group_key expects 1 argument, got {}",
                args.args.len()
            );
        };
        let array = arg.clone().into_array(args.number_rows)?;
        let encoder = RowConverter::new(vec![SortField::new(array.data_type().clone())])?;
        let rows = encoder.convert_columns(&[array])?;
        let mut keys = BinaryViewBuilder::with_capacity(rows.num_rows());
        for row in rows.iter() {
            keys.try_append_value(row.as_ref())?;
        }
        Ok(ColumnarValue::Array(Arc::new(keys.finish())))
    }
}

enum RewriteSlot<'a> {
    Partition(usize, &'a Expr),
    Order(usize, &'a Expr),
    Demanded(LogicalSymbolId, &'a Expr),
    Local(LogicalSymbolId, &'a Expr),
    Deferred(LogicalSymbolId, &'a Expr),
    Managed(&'a LogicalManagedAggregate),
}
impl RewriteSlot<'_> {
    fn expression(&self) -> Expr {
        match self {
            Self::Partition(_, expr)
            | Self::Order(_, expr)
            | Self::Demanded(_, expr)
            | Self::Local(_, expr)
            | Self::Deferred(_, expr) => (*expr).clone(),
            Self::Managed(aggregate) => Expr::AggregateFunction(aggregate.func().clone())
                .alias(aggregate.column_name()),
        }
    }
}
struct MatchRecognizeExprAdapter<'a>(&'a MatchRecognize);
impl<'a> MatchRecognizeExprAdapter<'a> {
    const fn new(node: &'a MatchRecognize) -> Self {
        Self(node)
    }
    fn slots(&self) -> Vec<RewriteSlot<'a>> {
        let program = self.0.program();
        let mut slots = Vec::new();
        slots.extend(
            program
                .partition_by()
                .iter()
                .enumerate()
                .map(|(index, expr)| RewriteSlot::Partition(index, expr)),
        );
        slots.extend(
            program
                .order_by()
                .iter()
                .enumerate()
                .map(|(index, order)| RewriteSlot::Order(index, &order.expr)),
        );
        for symbol in program.symbols() {
            if let Some(expr) = symbol.demanded_expr() {
                slots.push(RewriteSlot::Demanded(symbol.id(), expr));
            }
        }
        for symbol in program.symbols() {
            if let Some(expr) = symbol.predicate().local_expr() {
                slots.push(RewriteSlot::Local(symbol.id(), expr));
            }
        }
        for symbol in program.symbols() {
            if let Some(expr) = symbol.predicate().deferred_expr() {
                slots.push(RewriteSlot::Deferred(symbol.id(), expr));
            }
        }
        slots.extend(
            program
                .managed_aggregates()
                .iter()
                .map(RewriteSlot::Managed),
        );
        slots
    }
    pub(crate) fn expressions(&self) -> Vec<Expr> {
        self.slots().iter().map(RewriteSlot::expression).collect()
    }
    pub(crate) fn rebuild(
        &self,
        exprs: Vec<Expr>,
        output: LogicalMatchOutput,
    ) -> Result<LogicalMatchProgram> {
        let slots = self.slots();
        let expected = slots.len();
        if exprs.len() != expected {
            return plan_err!(
                "MatchRecognize expects {expected} expressions, got {}",
                exprs.len()
            );
        }
        let program = self.0.program();
        let mut partition_by = program.partition_by().to_vec();
        let mut order_by = program.order_by().to_vec();
        let mut demanded = vec![None; program.symbols().len()];
        let mut local = vec![None; program.symbols().len()];
        let mut deferred = vec![None; program.symbols().len()];
        let mut aggregates = program
            .managed_aggregates()
            .iter()
            .map(|aggregate| aggregate.to_input(program.symbols()))
            .collect::<Vec<_>>();
        for (slot, expr) in slots.into_iter().zip(exprs) {
            match slot {
                RewriteSlot::Partition(index, _) => partition_by[index] = expr,
                RewriteSlot::Order(index, _) => order_by[index].expr = expr,
                RewriteSlot::Demanded(id, _) => demanded[id.index()] = Some(expr),
                RewriteSlot::Local(id, _) => local[id.index()] = Some(expr),
                RewriteSlot::Deferred(id, _) => deferred[id.index()] = Some(expr),
                RewriteSlot::Managed(old) => {
                    rewrite_managed_aggregate(
                        old,
                        expr,
                        &mut aggregates[old.id().index()],
                    )?;
                }
            }
        }
        let symbols = program
            .symbols()
            .iter()
            .map(|symbol| match symbol.predicate() {
                LogicalSymbolPredicate::Static { .. }
                    if symbol.demanded_expr().is_some() =>
                {
                    LogicalSymbolInput::demanded(
                        symbol.name(),
                        demanded[symbol.id().index()]
                            .take()
                            .expect("complete demanded rewrite slot"),
                    )
                }
                LogicalSymbolPredicate::Static { expr } => {
                    LogicalSymbolInput::static_(symbol.name(), expr.clone())
                }
                LogicalSymbolPredicate::MatchAware(_) => {
                    let id = symbol.id();
                    let local = local[id.index()].take();
                    if let Some(history) = deferred[id.index()].take() {
                        // Simplification can remove every Deferred dependency from a
                        // Hybrid local guard. Keep the history predicate in that case.
                        let local = local.filter(|expr| {
                            let columns =
                                effective_deferred_columns_for_program(program, id);
                            build_logical_hybrid_guard(expr, &columns).contains_unknown()
                        });
                        LogicalSymbolInput::history(symbol.name(), history, local)
                    } else {
                        LogicalSymbolInput::incremental(
                            symbol.name(),
                            local.expect("complete local rewrite slot"),
                        )
                    }
                }
            })
            .collect();
        LogicalMatchProgram::try_new(LogicalMatchProgramInput {
            partition_by,
            order_by,
            after_skip: program.after_skip().clone(),
            pattern: program.pattern().clone(),
            symbols,
            match_aware: ExecutableMatchProgramInput::new(
                program
                    .static_extractions()
                    .iter()
                    .map(|extraction| extraction.to_input(program.symbols()))
                    .collect(),
                aggregates,
            ),
            output,
            symbol_relationships: program.symbol_relationships().clone(),
        })
    }
}

fn rewrite_managed_aggregate(
    old: &LogicalManagedAggregate,
    expr: Expr,
    aggregate: &mut ManagedAggregateInput,
) -> Result<()> {
    let id = old.id().index();
    let expected_name = old.column_name();
    let Expr::Alias(alias) = expr else {
        return plan_err!(
            "MatchRecognize managed aggregate {id} requires the {expected_name} aggregate slot"
        );
    };
    let Expr::AggregateFunction(func) = *alias.expr else {
        return plan_err!(
            "MatchRecognize managed aggregate {id} requires an aggregate expression"
        );
    };
    if alias.relation.is_some() || alias.name != expected_name || alias.metadata.is_some()
    {
        return plan_err!(
            "MatchRecognize managed aggregate {id} requires the {expected_name} aggregate slot"
        );
    }
    aggregate.replace_func(func);
    Ok(())
}

#[cfg(test)]
mod stateful_define_tests;

#[cfg(test)]
mod logical_node_udf_core_tests {
    use super::MatchRecognize;
    use crate::core::{
        AfterMatchSkip, EmptyMatchesMode, MatchRecognizeOutputSpec, Pattern,
        RowsPerMatch, Symbol, symbol_col_name,
    };
    use crate::planning::logical::{
        LogicalMatchOutput, LogicalMatchProgramInput, LogicalSymbolInput,
    };
    use datafusion::arrow::datatypes::{DataType, Field, Metadata};
    use datafusion::common::{DFSchema, Result, TableReference};
    use datafusion::logical_expr::{
        Expr, Extension, Filter, LogicalPlan, LogicalPlanBuilder,
        UserDefinedLogicalNodeCore, Values, col, lit,
    };
    use datafusion::optimizer::push_down_filter::PushDownFilter;
    use datafusion::optimizer::{Optimizer, OptimizerContext};
    use std::sync::Arc;

    fn qualified_passthrough_node(partition_by: Vec<Expr>) -> Result<MatchRecognize> {
        let left = TableReference::bare("lhs");
        let right = TableReference::bare("rhs");
        let price = Arc::new(Field::new("price", DataType::Int64, false));
        let symbol = symbol_col_name("A");
        let schema = Arc::new(DFSchema::new_with_metadata(
            vec![
                (Some(left.clone()), Arc::clone(&price)),
                (Some(right), price),
                (
                    None,
                    Arc::new(Field::new(&symbol, DataType::Boolean, false)),
                ),
                (
                    Some(left),
                    Arc::new(Field::new("market", DataType::Int64, false)),
                ),
            ],
            Metadata::new(),
        )?);
        let input = LogicalPlan::Values(Values {
            values: vec![
                vec![lit(1_i64), lit(0_i64), lit(true), lit(1_i64)],
                vec![lit(1_i64), lit(1_i64), lit(true), lit(1_i64)],
            ],
            schema,
        });
        let a = Pattern::Symbol(Symbol::Named("A".into()));
        MatchRecognize::try_new(
            input,
            LogicalMatchProgramInput {
                partition_by,
                order_by: vec![],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern: Pattern::Concat(vec![a.clone(), a]),
                symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
                match_aware: None,
                output: LogicalMatchOutput::rows(
                    RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
                    MatchRecognizeOutputSpec::new(vec![0, 1, 3], vec![], vec![]),
                ),
                symbol_relationships: Default::default(),
            },
        )
    }

    #[test]
    fn child_projection_keeps_only_the_surviving_qualified_passthrough() -> Result<()> {
        let node = qualified_passthrough_node(vec![])?;
        assert_eq!(node.necessary_children_exprs(&[1]), Some(vec![vec![1, 2]]));
        let child = LogicalPlanBuilder::from(node.input().clone())
            .project([col("rhs.price"), col(symbol_col_name("A"))])?
            .build()?;
        let projected = node.with_exprs_and_inputs(node.expressions(), vec![child])?;
        assert_eq!(
            projected
                .program()
                .output_spec()
                .passthrough_input_indices(),
            [0]
        );
        assert_eq!(projected.schema().fields().len(), 1);
        assert_eq!(
            projected.schema().qualified_field(0).0,
            Some(&TableReference::bare("rhs"))
        );
        Ok(())
    }

    #[test]
    fn predicate_pushdown_checks_every_qualified_output_with_the_same_name() -> Result<()>
    {
        let optimizer = Optimizer::with_rules(vec![Arc::new(PushDownFilter::new())]);
        let context = OptimizerContext::new();
        let node = qualified_passthrough_node(vec![col("lhs.price"), col("lhs.market")])?;
        let rhs_price = col("rhs.price").eq(lit(1_i64));
        let market = col("lhs.market").eq(lit(1_i64));
        let plan = LogicalPlanBuilder::from(LogicalPlan::Extension(Extension {
            node: Arc::new(node),
        }))
        .filter(rhs_price.clone().and(market.clone()))?
        .build()?;

        // Filtering rhs.price before matching would leave too few rows for A A.
        let retained = optimizer.optimize(plan, &context, |_, _| {})?;
        let LogicalPlan::Filter(filter) = retained else {
            panic!("rhs.price filter must stay above MATCH_RECOGNIZE");
        };
        assert_eq!(filter.predicate, rhs_price);
        let LogicalPlan::Extension(extension) = filter.input.as_ref() else {
            panic!("expected MATCH_RECOGNIZE under the retained filter");
        };
        let LogicalPlan::Filter(pushed) = extension.node.inputs()[0] else {
            panic!("expected the distinct partition key's filter on the child");
        };
        assert_eq!(pushed.predicate, market);

        let projected = qualified_passthrough_node(vec![col("rhs.price")])?
            .rebuild_with_output(LogicalMatchOutput::rows(
                RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
                MatchRecognizeOutputSpec::new(vec![1], vec![], vec![]),
            ))?;
        let bare_price = Filter::try_new(
            col("price").eq(lit(1_i64)),
            Arc::new(LogicalPlan::Extension(Extension {
                node: Arc::new(projected),
            })),
        )?;
        let retained =
            optimizer.optimize(LogicalPlan::Filter(bare_price), &context, |_, _| {})?;
        assert!(matches!(retained, LogicalPlan::Filter(_)));
        Ok(())
    }
}

#[cfg(test)]
mod grouped_output_tests {
    use super::*;
    use crate::core::{AfterMatchSkip, MatchSummaryField, Pattern, Symbol};
    use crate::planning::expressions::test_support::prepare_symbol_fields;
    use crate::planning::logical::{
        LogicalMatchProgramInput, LogicalSelectedMatchSummary, LogicalSymbolInput,
    };
    use crate::planning::symbol_relationships::SymbolRelationships;
    use datafusion::functions_aggregate::sum::sum;
    use datafusion::logical_expr::{LogicalPlanBuilder, lit};
    use std::collections::HashSet;

    #[test]
    fn grouped_output_qualifies_summary_columns_when_widening_row_schema() -> Result<()> {
        let left = LogicalPlanBuilder::empty(false)
            .project([lit(1_i64).alias("v")])?
            .alias("left")?
            .build()?;
        let right = LogicalPlanBuilder::empty(false)
            .project([lit(2_i64).alias("v")])?
            .alias("right")?
            .build()?;
        let input = prepare_symbol_fields(
            LogicalPlanBuilder::from(left).cross_join(right)?.build()?,
            ["A".to_string()],
        )?;
        let input_spec = MatchRecognizeOutputSpec::new(vec![0], vec![], vec![]);
        let visible_spec = MatchRecognizeOutputSpec::new(vec![1], vec![], vec![]);
        let private = input_spec.build_df_schema(input.schema())?;
        let Expr::AggregateFunction(aggregate) = sum(col("v")) else {
            unreachable!()
        };
        let (_, field) =
            Expr::AggregateFunction(aggregate.clone()).to_field(private.as_ref())?;
        let program = LogicalMatchProgramInput {
            partition_by: vec![col("right.v")],
            order_by: vec![],
            after_skip: AfterMatchSkip::PastLastRow,
            pattern: Pattern::Symbol(Symbol::Named("A".to_string())),
            symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
            match_aware: None,
            output: LogicalMatchOutput::selected_summaries(
                visible_spec,
                input_spec,
                vec![LogicalSelectedMatchSummary::new(
                    MatchSummaryField::new(0, field),
                    aggregate,
                )],
            ),
            symbol_relationships: SymbolRelationships::default(),
        };
        let node = MatchRecognize::try_new(input, program)?;
        let grouped = node
            .grouped_output_plan()?
            .expect("plain sum requires DataFusion grouped output");
        assert_eq!(grouped.schema(), node.schema());
        let LogicalPlan::Projection(projection) = &grouped else {
            panic!("expected outer projection, got {grouped:?}");
        };
        let LogicalPlan::Aggregate(aggregate) = projection.input.as_ref() else {
            panic!("expected grouped aggregate, got {:?}", projection.input);
        };
        let summary_expr = aggregate
            .aggr_expr
            .last()
            .expect("summary aggregate should be present");
        let expected_col = Column::new(Some("left"), "v");
        assert_eq!(summary_expr.column_refs(), HashSet::from([&expected_col]));
        Ok(())
    }

    #[test]
    fn grouped_output_deduplicates_duplicate_partition_by_keys() -> Result<()> {
        let input = prepare_symbol_fields(
            LogicalPlanBuilder::empty(false)
                .project([lit(1_i64).alias("p"), lit(2_i64).alias("value")])?
                .alias("t")?
                .build()?,
            ["A".to_string()],
        )?;
        let input_spec = MatchRecognizeOutputSpec::new(vec![1], vec![], vec![]);
        let visible_spec = MatchRecognizeOutputSpec::new(vec![0], vec![], vec![]);
        let private = input_spec.build_df_schema(input.schema())?;
        let Expr::AggregateFunction(aggregate) = sum(col("t.value")) else {
            unreachable!()
        };
        let (_, field) =
            Expr::AggregateFunction(aggregate.clone()).to_field(private.as_ref())?;
        let program = LogicalMatchProgramInput {
            partition_by: vec![
                col("t.p"),
                col("p"),
                col("t.p") + lit(1_i64),
                col("p") + lit(1_i64),
            ],
            order_by: vec![],
            after_skip: AfterMatchSkip::PastLastRow,
            pattern: Pattern::Symbol(Symbol::Named("A".to_string())),
            symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
            match_aware: None,
            output: LogicalMatchOutput::selected_summaries(
                visible_spec,
                input_spec,
                vec![LogicalSelectedMatchSummary::new(
                    MatchSummaryField::new(0, field),
                    aggregate,
                )],
            ),
            symbol_relationships: SymbolRelationships::default(),
        };
        let node = MatchRecognize::try_new(input, program)?;
        let grouped = node
            .grouped_output_plan()?
            .expect("plain sum requires DataFusion grouped output");
        assert_eq!(grouped.schema(), node.schema());
        let LogicalPlan::Projection(projection) = &grouped else {
            panic!("expected outer projection, got {grouped:?}");
        };
        let LogicalPlan::Aggregate(aggregate) = projection.input.as_ref() else {
            panic!("expected grouped aggregate, got {:?}", projection.input);
        };
        assert_eq!(aggregate.group_expr.len(), 3);
        Ok(())
    }

    #[test]
    fn grouped_output_expands_uncoerced_null_shift_summary_with_non_null_default()
    -> Result<()> {
        use crate::core::NavigationOffsets;
        use crate::functions::udaf::{mr_next_udaf, mr_prev_udaf};
        use crate::planning::logical::is_matched_expr;
        use datafusion::common::ScalarValue;
        use datafusion::logical_expr::expr::AggregateFunction;

        let input = prepare_symbol_fields(
            LogicalPlanBuilder::empty(false)
                .project([
                    lit(ScalarValue::Null).alias("null_col"),
                    lit(10_i64).alias("int_col"),
                ])?
                .alias("t")?
                .build()?,
            ["A".to_string()],
        )?;
        let nav =
            NavigationOffsets::try_from_raw(1, 1).expect("valid navigation offsets");
        let input_spec = MatchRecognizeOutputSpec::new(
            vec![0, 1],
            vec![
                MatchMetadataColumn::Classifier,
                MatchMetadataColumn::MatchSequenceNumber,
            ],
            vec![],
        )
        .with_navigation_offsets(nav);
        let visible_spec = MatchRecognizeOutputSpec::new(vec![], vec![], vec![])
            .with_navigation_offsets(nav);
        let private = input_spec.build_df_schema(input.schema())?;

        for func in [mr_prev_udaf(), mr_next_udaf()] {
            // Uncoerced DataType::Null column with non-null Int64 default:
            // NavigationAgg infers Int64, so direct edge gathering cannot read
            // the Null input column and grouped_output_plan must expand.
            let uncoerced = AggregateFunction::new_udf(
                Arc::clone(&func),
                vec![
                    col("t.null_col"),
                    lit(1_u64),
                    lit(42_i64),
                    is_matched_expr(),
                    is_matched_expr(),
                ],
                false,
                None,
                vec![sequence_sort_expr()],
                None,
            );
            let (_, inferred) =
                Expr::AggregateFunction(uncoerced.clone()).to_field(private.as_ref())?;
            assert_eq!(inferred.data_type(), &DataType::Int64);
            let summary = LogicalSelectedMatchSummary::new(
                MatchSummaryField::new(0, inferred),
                uncoerced,
            );
            assert!(summary.selected_path_summary().is_some());
            let program = LogicalMatchProgramInput {
                partition_by: vec![],
                order_by: vec![],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern: Pattern::Symbol(Symbol::Named("A".to_string())),
                symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
                match_aware: None,
                output: LogicalMatchOutput::selected_summaries(
                    visible_spec.clone(),
                    input_spec.clone(),
                    vec![summary],
                ),
                symbol_relationships: SymbolRelationships::default(),
            };
            let node = MatchRecognize::try_new(input.clone(), program)?;
            let grouped = node.grouped_output_plan()?.expect(
                "uncoerced Null column with Int64 default must expand to grouped output",
            );
            assert_eq!(grouped.schema(), node.schema());
            let LogicalPlan::Projection(projection) = &grouped else {
                panic!("expected outer projection, got {grouped:?}");
            };
            assert!(matches!(
                projection.input.as_ref(),
                LogicalPlan::Aggregate(_)
            ));

            // Matching Int64 column with Int64 default remains on the direct path.
            let compatible = AggregateFunction::new_udf(
                func,
                vec![
                    col("t.int_col"),
                    lit(1_u64),
                    lit(42_i64),
                    is_matched_expr(),
                    is_matched_expr(),
                ],
                false,
                None,
                vec![sequence_sort_expr()],
                None,
            );
            let (_, field) =
                Expr::AggregateFunction(compatible.clone()).to_field(private.as_ref())?;
            let program = LogicalMatchProgramInput {
                partition_by: vec![],
                order_by: vec![],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern: Pattern::Symbol(Symbol::Named("A".to_string())),
                symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
                match_aware: None,
                output: LogicalMatchOutput::selected_summaries(
                    visible_spec.clone(),
                    input_spec.clone(),
                    vec![LogicalSelectedMatchSummary::new(
                        MatchSummaryField::new(0, field),
                        compatible,
                    )],
                ),
                symbol_relationships: SymbolRelationships::default(),
            };
            let node = MatchRecognize::try_new(input.clone(), program)?;
            assert!(
                node.grouped_output_plan()?.is_none(),
                "matching Int64 shift summary should stay on the direct path"
            );
        }
        Ok(())
    }

    #[test]
    fn qualifies_for_direct_checks_edge_field_metadata_and_nullability() -> Result<()> {
        use crate::core::NavigationOffsets;
        use crate::functions::udaf::mr_prev_udaf;
        use crate::planning::logical::is_matched_expr;
        use datafusion::arrow::datatypes::Field;
        use datafusion::logical_expr::expr::AggregateFunction;
        use std::collections::HashMap;

        let input = prepare_symbol_fields(
            LogicalPlanBuilder::empty(false)
                .project([lit(10_i64).alias("int_col")])?
                .alias("t")?
                .build()?,
            ["A".to_string()],
        )?;
        let nav =
            NavigationOffsets::try_from_raw(1, 0).expect("valid navigation offsets");
        let input_spec = MatchRecognizeOutputSpec::new(
            vec![0],
            vec![
                MatchMetadataColumn::Classifier,
                MatchMetadataColumn::MatchSequenceNumber,
            ],
            vec![],
        )
        .with_navigation_offsets(nav);
        let visible_spec = MatchRecognizeOutputSpec::new(vec![], vec![], vec![])
            .with_navigation_offsets(nav);
        let private = input_spec.build_df_schema(input.schema())?;
        let aggregate = AggregateFunction::new_udf(
            mr_prev_udaf(),
            vec![
                col("t.int_col"),
                lit(1_u64),
                lit(42_i64),
                is_matched_expr(),
                is_matched_expr(),
            ],
            false,
            None,
            vec![sequence_sort_expr()],
            None,
        );
        let (_, inferred) =
            Expr::AggregateFunction(aggregate.clone()).to_field(private.as_ref())?;
        let node = MatchRecognize::try_new(
            input.clone(),
            LogicalMatchProgramInput {
                partition_by: vec![],
                order_by: vec![],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern: Pattern::Symbol(Symbol::Named("A".to_string())),
                symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
                match_aware: None,
                output: LogicalMatchOutput::selected_summaries(
                    visible_spec,
                    input_spec.clone(),
                    vec![LogicalSelectedMatchSummary::new(
                        MatchSummaryField::new(0, inferred),
                        aggregate.clone(),
                    )],
                ),
                symbol_relationships: SymbolRelationships::default(),
            },
        )?;

        let mismatched_metadata = LogicalSelectedMatchSummary::new(
            MatchSummaryField::new(
                0,
                Arc::new(
                    Field::new("s", DataType::Int64, true)
                        .with_metadata(HashMap::from([("k".into(), "v".into())])),
                ),
            ),
            aggregate.clone(),
        );
        assert!(!mismatched_metadata.qualifies_for_direct(
            node.program(),
            &input_spec,
            private.as_ref(),
            input.schema().as_ref(),
            true,
        ));

        let non_nullable = LogicalSelectedMatchSummary::new(
            MatchSummaryField::new(0, Arc::new(Field::new("s", DataType::Int64, false))),
            aggregate,
        );
        assert!(!non_nullable.qualifies_for_direct(
            node.program(),
            &input_spec,
            private.as_ref(),
            input.schema().as_ref(),
            true,
        ));
        Ok(())
    }

    #[test]
    fn raw_group_key_rejects_wrong_arity_without_panicking() {
        use datafusion::arrow::datatypes::Field;
        use datafusion::common::ScalarValue;
        use datafusion::common::config::ConfigOptions;

        let f64_field = Arc::new(Field::new("a", DataType::Float64, true));
        let arg = ColumnarValue::Scalar(ScalarValue::Float64(Some(1.0)));
        for count in [0, 2] {
            let types = vec![DataType::Float64; count];
            assert!(RAW_GROUP_KEY.return_type(&types).is_err());
            assert!(
                RAW_GROUP_KEY
                    .invoke_with_args(ScalarFunctionArgs {
                        args: vec![arg.clone(); count],
                        arg_fields: vec![Arc::clone(&f64_field); count],
                        number_rows: 1,
                        return_field: Arc::new(Field::new(
                            "out",
                            DataType::BinaryView,
                            true,
                        )),
                        config_options: Arc::new(ConfigOptions::default()),
                    })
                    .is_err()
            );
        }
    }
}
