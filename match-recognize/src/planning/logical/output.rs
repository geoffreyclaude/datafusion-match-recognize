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

//! Selected-match output contracts; independent of DEFINE evaluation.

mod reduction;
use super::utils;
use crate::core::{
    MAX_VALID_MATCH_SEQUENCE_NUMBER, MIN_VALID_MATCH_SEQUENCE_NUMBER,
    MatchMetadataColumn, MatchRecognizeOutputSpec, MatchSummaryField,
    OutputSpecWithDFSchema, RowsPerMatch, classifier_bits_col_name,
    is_reserved_internal_column_name,
};
use crate::functions::navigation_common::nullable_navigation_data_type;
use crate::functions::udaf::{
    mr_first_offset_udaf, mr_last_offset_udaf, mr_next_udaf, mr_prev_udaf,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{Column, DFSchema, DFSchemaRef, Result, ScalarValue};
use datafusion::logical_expr::{
    BinaryExpr, Expr, Operator, SortExpr, col, expr::AggregateFunction, lit,
};
pub use reduction::SelectedReductionOp;
use std::collections::BTreeSet;
use std::sync::Arc;

/// Canonical within-match ordering, including navigation context rows.
pub(crate) fn sequence_sort_expr() -> SortExpr {
    SortExpr::new(
        col(MatchMetadataColumn::MatchSequenceNumber.as_ref()),
        true,
        false,
    )
}

/// Rows assigned to a pattern symbol have a classifier.
pub(crate) fn is_matched_expr() -> Expr {
    col(MatchMetadataColumn::Classifier.as_ref()).is_not_null()
}

/// Keep selected and empty rows while excluding PREV/NEXT context.
pub(crate) fn valid_match_row_expr() -> Expr {
    col(MatchMetadataColumn::MatchSequenceNumber.as_ref())
        .gt_eq(lit(MIN_VALID_MATCH_SEQUENCE_NUMBER))
        .and(
            col(MatchMetadataColumn::MatchSequenceNumber.as_ref())
                .lt_eq(lit(MAX_VALID_MATCH_SEQUENCE_NUMBER)),
        )
}

/// Keep symbol-assigned rows, excluding empty markers and navigation context.
pub(crate) fn selected_row_filter_expr() -> Expr {
    valid_match_row_expr().and(is_matched_expr())
}

pub(crate) fn is_internal_sequence_ordering(sort: &SortExpr) -> bool {
    sort.asc
        && !sort.nulls_first
        && matches!(
            &sort.expr,
            Expr::Column(column)
                if column.relation.is_none()
                    && column.name == MatchMetadataColumn::MatchSequenceNumber.as_ref()
        )
}

fn edge_direction(aggregate: &AggregateFunction) -> Option<bool> {
    let params = &aggregate.params;
    if params.args.len() != 1
        || params.distinct
        || params.null_treatment.is_some()
        || !matches!(params.order_by.as_slice(), [sort] if is_internal_sequence_ordering(sort))
    {
        return None;
    }
    let function = aggregate.func.as_ref();
    if function
        == datafusion::functions_aggregate::first_last::first_value_udaf().as_ref()
    {
        Some(false)
    } else if function
        == datafusion::functions_aggregate::first_last::last_value_udaf().as_ref()
    {
        Some(true)
    } else {
        None
    }
}

fn classifier_column(expr: &Expr) -> Option<&str> {
    let Expr::Column(column) = expr else {
        return None;
    };
    (column.relation.is_none()
        && column
            .name
            .strip_prefix("__mr_classifier_")
            .is_some_and(|name| !name.is_empty()))
    .then_some(column.name.as_str())
}

pub(crate) fn assigned_classifier(filter: &Expr) -> Option<Option<&str>> {
    if filter == &is_matched_expr() {
        Some(None)
    } else {
        classifier_column(filter).map(Some)
    }
}

fn explicit_edge_classifier(filter: &Expr) -> Option<Option<&str>> {
    let selected = selected_row_filter_expr();
    if filter == &selected {
        return Some(None);
    }
    if let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::And,
        right,
    }) = filter
        && left.as_ref() == &selected
    {
        return classifier_column(right).map(Some);
    }
    None
}

/// Matcher metadata read at the first or last selected occurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "proto", derive(serde::Serialize, serde::Deserialize))]
pub enum MetadataEndpoint {
    /// Name of the assigned symbol. An empty match has no classifier.
    Classifier { last: bool },
    /// One-based position, including the empty marker only when its filter allows it.
    Sequence { last: bool, include_empty: bool },
}

impl MetadataEndpoint {
    /// Whether the aggregate selects the last eligible row.
    pub const fn last(self) -> bool {
        match self {
            Self::Classifier { last } | Self::Sequence { last, .. } => last,
        }
    }

    /// The matcher-owned column read by this endpoint.
    pub const fn column(self) -> MatchMetadataColumn {
        match self {
            Self::Classifier { .. } => MatchMetadataColumn::Classifier,
            Self::Sequence { .. } => MatchMetadataColumn::MatchSequenceNumber,
        }
    }
}

/// Maximum logical offset accepted by native `DirectEdge` navigation summaries.
pub const MAX_DIRECT_EDGE_OFFSET: usize = 256;

/// Selected-match input edge specification for `FIRST`/`LAST` and `PREV`/`NEXT`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedEdge<'a> {
    /// Input column gathered from the target row.
    pub column: &'a Column,
    /// True for `LAST` (or plain `PREV`/`NEXT` anchored at the last occurrence),
    /// false for `FIRST`.
    pub last: bool,
    /// Zero-based logical offset within the selected symbol occurrences.
    pub logical_offset: usize,
    /// Signed physical row shift (`-k` for `PREV`, `+k` for `NEXT`, `0` for `FIRST`/`LAST`).
    pub physical_shift: i64,
    /// Non-null literal default cast to the output field type, or `None` for SQL `NULL`.
    pub default_value: Option<ScalarValue>,
}

/// Facts a count or navigation aggregate needs from the selected match path.
#[derive(Clone, Debug)]
pub struct SelectedPathSummary<'a> {
    /// Generated classifier column, or all assigned rows when absent.
    pub classifier: Option<&'a str>,
    /// Input edge gathered directly from the selected match or its shifted neighbor.
    pub edge: Option<SelectedEdge<'a>>,
    /// Assigned-row metadata computed from the winning path instead of the input.
    pub metadata: Option<MetadataEndpoint>,
}

fn parse_logical_offset_expr(expr: &Expr) -> Option<usize> {
    let Expr::Literal(scalar, _) = expr else {
        return None;
    };
    let offset = match scalar {
        ScalarValue::Int8(Some(v)) if *v >= 0 => usize::try_from(*v).ok()?,
        ScalarValue::Int16(Some(v)) if *v >= 0 => usize::try_from(*v).ok()?,
        ScalarValue::Int32(Some(v)) if *v >= 0 => usize::try_from(*v).ok()?,
        ScalarValue::Int64(Some(v)) if *v >= 0 => usize::try_from(*v).ok()?,
        ScalarValue::UInt8(Some(v)) => usize::from(*v),
        ScalarValue::UInt16(Some(v)) => usize::from(*v),
        ScalarValue::UInt32(Some(v)) => usize::try_from(*v).ok()?,
        ScalarValue::UInt64(Some(v)) => usize::try_from(*v).ok()?,
        _ => return None,
    };
    (offset <= MAX_DIRECT_EDGE_OFFSET).then_some(offset)
}

fn parse_shift_offset_expr(expr: &Expr) -> Option<i64> {
    let Expr::Literal(scalar, _) = expr else {
        return None;
    };
    match scalar {
        ScalarValue::Null
        | ScalarValue::Int8(None)
        | ScalarValue::Int16(None)
        | ScalarValue::Int32(None)
        | ScalarValue::Int64(None)
        | ScalarValue::UInt8(None)
        | ScalarValue::UInt16(None)
        | ScalarValue::UInt32(None)
        | ScalarValue::UInt64(None) => Some(1),
        ScalarValue::Int8(Some(v)) if *v >= 0 => Some(i64::from(*v)),
        ScalarValue::Int16(Some(v)) if *v >= 0 => Some(i64::from(*v)),
        ScalarValue::Int32(Some(v)) if *v >= 0 => Some(i64::from(*v)),
        ScalarValue::Int64(Some(v)) if *v >= 0 => Some(*v),
        ScalarValue::UInt8(Some(v)) => Some(i64::from(*v)),
        ScalarValue::UInt16(Some(v)) => Some(i64::from(*v)),
        ScalarValue::UInt32(Some(v)) => Some(i64::from(*v)),
        ScalarValue::UInt64(Some(v)) => i64::try_from(*v).ok(),
        _ => None,
    }
}

fn eval_const_literal(expr: &Expr) -> Option<ScalarValue> {
    match expr {
        Expr::Literal(val, _) => Some(val.clone()),
        Expr::Negative(inner) => eval_const_literal(inner)?.arithmetic_negate().ok(),
        Expr::Cast(cast) => {
            let inner = eval_const_literal(&cast.expr)?;
            let target = cast.field.data_type();
            if inner.is_null() {
                ScalarValue::try_from(target).ok()
            } else {
                inner.cast_to(target).ok()
            }
        }
        _ => None,
    }
}

/// Extract a literal navigation default and cast it to `target_type`.
/// Returns `None` if the default is non-literal or cannot be cast to `target_type`,
/// `Some(None)` for SQL `NULL`, or `Some(Some(val))` for a concrete non-null default.
fn extract_literal_default(
    expr: &Expr,
    target_type: &DataType,
) -> Option<Option<ScalarValue>> {
    let val = eval_const_literal(expr)?;
    if val.is_null() {
        return Some(None);
    }
    let cast = if val.data_type() == *target_type {
        val
    } else {
        val.cast_to(target_type).ok()?
    };
    if cast.is_null() {
        Some(None)
    } else {
        Some(Some(cast))
    }
}

fn offset_edge_direction(aggregate: &AggregateFunction) -> Option<bool> {
    let params = &aggregate.params;
    if params.args.len() != 2
        || params.distinct
        || params.null_treatment.is_some()
        || !matches!(params.order_by.as_slice(), [sort] if is_internal_sequence_ordering(sort))
    {
        return None;
    }
    let function = aggregate.func.as_ref();
    if function == mr_first_offset_udaf().as_ref() {
        Some(false)
    } else if function == mr_last_offset_udaf().as_ref() {
        Some(true)
    } else {
        None
    }
}

fn direct_shift_summary<'a>(
    aggregate: &'a AggregateFunction,
    target_type: &DataType,
) -> Option<SelectedPathSummary<'a>> {
    let params = &aggregate.params;
    if params.filter.is_some()
        || !matches!(params.order_by.as_slice(), [sort] if is_internal_sequence_ordering(sort))
        || !(params.args.len() == 5 || params.args.len() == 7)
    {
        return None;
    }
    let function = aggregate.func.as_ref();
    let is_prev = if function == mr_prev_udaf().as_ref() {
        true
    } else if function == mr_next_udaf().as_ref() {
        false
    } else {
        return None;
    };
    let Expr::Column(column) = &params.args[0] else {
        return None;
    };
    if is_reserved_internal_column_name(&column.name) {
        return None;
    }
    if params.args[3] != is_matched_expr() {
        return None;
    }
    let offset = parse_shift_offset_expr(&params.args[1])?;
    let physical_shift = if is_prev {
        offset.checked_neg()?
    } else {
        offset
    };
    let default_value = extract_literal_default(&params.args[2], target_type)?;
    let mask = &params.args[4];
    let classifier =
        assigned_classifier(mask).or_else(|| explicit_edge_classifier(mask))?;
    let (last, logical_offset) = if params.args.len() == 7 {
        let Expr::Literal(ScalarValue::Boolean(Some(is_first)), _) = &params.args[5]
        else {
            return None;
        };
        let lo = parse_logical_offset_expr(&params.args[6])?;
        (!is_first, lo)
    } else {
        (true, 0)
    };
    Some(SelectedPathSummary {
        classifier,
        edge: Some(SelectedEdge {
            column,
            last,
            logical_offset,
            physical_shift,
            default_value,
        }),
        metadata: None,
    })
}

fn direct_summary<'a>(
    aggregate: &'a AggregateFunction,
    target_type: &DataType,
) -> Option<SelectedPathSummary<'a>> {
    let params = &aggregate.params;
    if params.distinct || params.null_treatment.is_some() {
        return None;
    }
    let Some(filter) = params.filter.as_deref() else {
        return direct_shift_summary(aggregate, target_type);
    };
    let simple_classifier = || assigned_classifier(filter);
    let count = datafusion::functions_aggregate::count::count_udaf();
    if Arc::ptr_eq(aggregate.func.inner(), count.inner())
        && params.order_by.is_empty()
        && matches!(
            params.args.as_slice(),
            [Expr::Literal(ScalarValue::Int64(Some(1)), None)]
        )
    {
        return Some(SelectedPathSummary {
            classifier: simple_classifier()?,
            edge: None,
            metadata: None,
        });
    }

    if let Some(is_last) = offset_edge_direction(aggregate) {
        let [Expr::Column(column), lo_expr] = params.args.as_slice() else {
            return None;
        };
        if is_reserved_internal_column_name(&column.name) {
            return None;
        }
        let logical_offset = parse_logical_offset_expr(lo_expr)?;
        let classifier = explicit_edge_classifier(filter).or_else(|| {
            (is_last && logical_offset == 0)
                .then(simple_classifier)
                .flatten()
        })?;
        return Some(SelectedPathSummary {
            classifier,
            edge: Some(SelectedEdge {
                column,
                last: is_last,
                logical_offset,
                physical_shift: 0,
                default_value: None,
            }),
            metadata: None,
        });
    }

    let is_last = edge_direction(aggregate)?;
    let [Expr::Column(column)] = params.args.as_slice() else {
        return None;
    };
    if is_reserved_internal_column_name(&column.name) {
        if column.relation.is_some() {
            return None;
        }
        // The bare scalar admits the empty marker. Explicit FIRST/LAST and
        // symbol-qualified filters select assigned rows only.
        let include_empty = filter == &valid_match_row_expr();
        let classifier = if include_empty {
            None
        } else {
            explicit_edge_classifier(filter)?
        };
        let metadata = match column.name.parse().ok()? {
            MatchMetadataColumn::Classifier => {
                MetadataEndpoint::Classifier { last: is_last }
            }
            MatchMetadataColumn::MatchSequenceNumber => MetadataEndpoint::Sequence {
                last: is_last,
                include_empty,
            },
            _ => return None,
        };
        return Some(SelectedPathSummary {
            classifier,
            edge: None,
            metadata: Some(metadata),
        });
    }
    // A bare ONE ROW column lowers to LAST_VALUE with the classifier filter alone.
    let classifier = explicit_edge_classifier(filter)
        .or_else(|| is_last.then(simple_classifier).flatten())?;
    Some(SelectedPathSummary {
        classifier,
        edge: Some(SelectedEdge {
            column,
            last: is_last,
            logical_offset: 0,
            physical_shift: 0,
            default_value: None,
        }),
        metadata: None,
    })
}

/// One aggregate leaf and its stable typed matcher output.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LogicalSelectedMatchSummary {
    field: MatchSummaryField,
    aggregate: AggregateFunction,
}

impl LogicalSelectedMatchSummary {
    /// Pair one typed matcher output with its exact summary aggregate.
    pub fn new(field: MatchSummaryField, aggregate: AggregateFunction) -> Self {
        Self { field, aggregate }
    }

    /// Return the stable output identity retained across projection pruning.
    pub const fn output_id(&self) -> usize {
        self.field.output_id()
    }

    /// Return the exact DataFusion aggregate, including all decorators.
    pub fn aggregate(&self) -> &AggregateFunction {
        &self.aggregate
    }

    /// Recognize the exact row-count or input endpoint needed from a selected path.
    pub fn selected_path_summary(&self) -> Option<SelectedPathSummary<'_>> {
        direct_summary(&self.aggregate, self.field.arrow_field().data_type())
    }

    /// Return whether this summary can be finalized directly by the matcher
    /// without expanding to DataFusion grouped aggregation.
    ///
    /// `allow_input_columns` is `false` when unprepared floating-point
    /// partition keys prevent direct input column gathering.
    pub fn qualifies_for_direct(
        &self,
        program: &super::LogicalMatchProgram,
        input_spec: &MatchRecognizeOutputSpec,
        private_schema: &DFSchema,
        input_schema: &DFSchema,
        allow_input_columns: bool,
    ) -> bool {
        let passthrough = input_spec.passthrough_input_indices();
        let arrow_field = self.field.arrow_field();
        let symbol_exists = |name: &str| {
            program
                .symbols()
                .iter()
                .any(|s| classifier_bits_col_name(s.name()) == name)
        };
        if let Some(path) = self.selected_path_summary() {
            if path.classifier.is_some_and(|name| !symbol_exists(name)) {
                return false;
            }
            if let Some(endpoint) = path.metadata {
                return input_spec.metadata_columns().contains(&endpoint.column())
                    && arrow_field.data_type() == &endpoint.column().data_type()
                    && arrow_field.is_nullable();
            }
            if let Some(edge) = path.edge {
                if !allow_input_columns || edge.logical_offset > MAX_DIRECT_EDGE_OFFSET {
                    return false;
                }
                let nav = input_spec.navigation_offsets();
                let shift_ok = if edge.physical_shift < 0 {
                    edge.physical_shift.unsigned_abs() <= nav.previous().as_u64()
                } else {
                    (edge.physical_shift as u64) <= nav.next().as_u64()
                };
                if !shift_ok {
                    return false;
                }
                if let Some(default) = &edge.default_value
                    && (default.is_null()
                        || default.data_type() != *arrow_field.data_type())
                {
                    return false;
                }
                let Some(idx) = private_schema.maybe_index_of_column(edge.column) else {
                    return false;
                };
                let Some(&input_idx) = passthrough.get(idx) else {
                    return false;
                };
                return input_schema.fields().get(input_idx).is_some_and(|input| {
                    nullable_navigation_data_type(input.data_type())
                        == *arrow_field.data_type()
                        && input.metadata() == arrow_field.metadata()
                        && arrow_field.is_nullable()
                });
            }
            return arrow_field.data_type() == &DataType::Int64
                && !arrow_field.is_nullable();
        }
        let Some(reduction) = self.selected_reduction(private_schema) else {
            return false;
        };
        if !allow_input_columns
            || reduction
                .classifier
                .is_some_and(|name| !symbol_exists(name))
        {
            return false;
        }
        let Some(idx) = private_schema.maybe_index_of_column(reduction.column) else {
            return false;
        };
        let Some(&input_idx) = passthrough.get(idx) else {
            return false;
        };
        input_schema
            .fields()
            .get(input_idx)
            .is_some_and(|f| f.data_type() == private_schema.field(idx).data_type())
    }

    /// Return the stable matcher-boundary column name.
    pub fn column_name(&self) -> String {
        self.field.column_name()
    }

    /// Return the typed matcher-boundary output field.
    pub fn field(&self) -> &MatchSummaryField {
        &self.field
    }
}

/// Matcher output mode and all data owned by that mode.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LogicalMatchOutput {
    /// Ordinary matcher rows.
    Rows {
        /// Exact rows-per-match behavior.
        rows_per_match: RowsPerMatch,
        /// Visible row-stream selection.
        spec: MatchRecognizeOutputSpec,
    },
    /// Matcher-owned selected-match summaries. This variant always means one
    /// row per selected match, even when every visible summary is pruned.
    SelectedSummaries {
        /// Visible row-stream selection emitted before the summary fields.
        spec: MatchRecognizeOutputSpec,
        /// Private selected-row stream consumed by the aggregates.
        input_spec: MatchRecognizeOutputSpec,
        /// Exact summary outputs in stable output order.
        summaries: Vec<LogicalSelectedMatchSummary>,
    },
}

static SELECTED_SUMMARY_ROWS_PER_MATCH: RowsPerMatch = RowsPerMatch::OneRow;

impl LogicalMatchOutput {
    /// Describe ordinary matcher rows.
    pub fn rows(rows_per_match: RowsPerMatch, spec: MatchRecognizeOutputSpec) -> Self {
        Self::Rows {
            rows_per_match,
            spec,
        }
    }

    /// Describe matcher-owned selected-match summaries.
    pub fn selected_summaries(
        spec: MatchRecognizeOutputSpec,
        input_spec: MatchRecognizeOutputSpec,
        summaries: Vec<LogicalSelectedMatchSummary>,
    ) -> Self {
        Self::SelectedSummaries {
            spec,
            input_spec,
            summaries,
        }
    }

    /// Return the visible row-stream selection shared by both output modes.
    pub fn spec(&self) -> &MatchRecognizeOutputSpec {
        match self {
            Self::Rows { spec, .. } => spec,
            Self::SelectedSummaries { spec, .. } => spec,
        }
    }

    /// Return the row cardinality implied by this output mode.
    pub fn rows_per_match(&self) -> &RowsPerMatch {
        match self {
            Self::Rows { rows_per_match, .. } => rows_per_match,
            Self::SelectedSummaries { .. } => &SELECTED_SUMMARY_ROWS_PER_MATCH,
        }
    }

    /// Return whether the matcher finalizes selected-match summaries itself.
    pub const fn finalizes_selected_summaries(&self) -> bool {
        matches!(self, Self::SelectedSummaries { .. })
    }

    /// Return exact selected-match aggregates in stable output order.
    pub fn selected_match_summaries(&self) -> &[LogicalSelectedMatchSummary] {
        match self {
            Self::Rows { .. } => &[],
            Self::SelectedSummaries { summaries, .. } => summaries,
        }
    }

    /// Iterate over matcher-native output fields in stable output order.
    pub fn summary_fields(&self) -> impl ExactSizeIterator<Item = &MatchSummaryField> {
        self.selected_match_summaries()
            .iter()
            .map(LogicalSelectedMatchSummary::field)
    }

    /// Return the private ordinary row stream consumed by selected summaries.
    pub fn selected_match_summary_input_spec(&self) -> Option<&MatchRecognizeOutputSpec> {
        match self {
            Self::Rows { .. } => None,
            Self::SelectedSummaries { input_spec, .. } => Some(input_spec),
        }
    }

    /// Build the exact logical output schema for this mode.
    pub fn build_df_schema(&self, input: &DFSchema) -> Result<DFSchemaRef> {
        self.spec()
            .build_df_schema_with_summaries(input, self.summary_fields())
    }

    /// Format the exact logical output contract against its child schema.
    pub fn display_with_df_schema<'a>(
        &'a self,
        schema: &'a DFSchemaRef,
    ) -> OutputSpecWithDFSchema<'a> {
        let display = OutputSpecWithDFSchema::new(self.spec(), schema);
        match self {
            Self::Rows { .. } => display,
            Self::SelectedSummaries { .. } => {
                display.with_summary_fields(self.summary_fields())
            }
        }
    }

    /// Return whether this mode emits neither columns nor an intrinsic
    /// selected-summary row.
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Rows { spec, .. } if spec.is_empty())
    }

    pub(crate) fn remap(
        &self,
        old_input_schema: &DFSchemaRef,
        new_input_schema: &DFSchemaRef,
    ) -> Self {
        match self {
            Self::Rows {
                rows_per_match,
                spec,
            } => Self::Rows {
                rows_per_match: rows_per_match.clone(),
                spec: utils::remap_output_spec(spec, old_input_schema, new_input_schema),
            },
            Self::SelectedSummaries {
                spec,
                input_spec,
                summaries,
            } => Self::SelectedSummaries {
                spec: utils::remap_output_spec(spec, old_input_schema, new_input_schema),
                input_spec: utils::remap_output_spec(
                    input_spec,
                    old_input_schema,
                    new_input_schema,
                ),
                summaries: summaries.clone(),
            },
        }
    }

    pub(crate) fn prune(&self, required_indices: &[usize]) -> Option<Self> {
        let pruned = utils::prune_output_spec(
            self.spec(),
            self.selected_match_summaries().len(),
            required_indices,
        )?;
        Some(match self {
            Self::Rows { rows_per_match, .. } => Self::Rows {
                rows_per_match: rows_per_match.clone(),
                spec: pruned.spec,
            },
            Self::SelectedSummaries {
                input_spec,
                summaries,
                ..
            } => Self::SelectedSummaries {
                spec: pruned.spec,
                input_spec: input_spec.clone(),
                summaries: pruned
                    .summary_positions
                    .into_iter()
                    .map(|position| summaries[position].clone())
                    .collect(),
            },
        })
    }

    pub(crate) fn prune_selected_summary_input(
        &mut self,
        input_schema: &DFSchema,
    ) -> Result<()> {
        let Self::SelectedSummaries {
            input_spec,
            summaries,
            ..
        } = self
        else {
            return Ok(());
        };
        let full = &*input_spec;
        let full_schema = full.build_df_schema(input_schema)?;
        let mut required = BTreeSet::new();
        for summary in summaries {
            let params = &summary.aggregate.params;
            for expr in params
                .args
                .iter()
                .chain(params.filter.as_deref())
                .chain(params.order_by.iter().map(|ordering| &ordering.expr))
            {
                for column in expr.column_refs() {
                    required.insert(full_schema.index_of_column(column)?);
                }
            }
        }
        let required = required.into_iter().collect::<Vec<_>>();
        let pruned_input_spec = utils::prune_output_spec(full, 0, &required)
            .map_or_else(|| full.clone(), |pruned| pruned.spec);
        *input_spec = pruned_input_spec;
        Ok(())
    }
}
