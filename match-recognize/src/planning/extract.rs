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

//! Managed-aggregate extraction for DEFINE planning.
//!
//! This pass rewrites eligible aggregate expressions into
//! `__mr_managed_agg_*` placeholder columns while preserving partial
//! extraction. Shared helpers recognize navigation calls, check for
//! scalar-only expressions, and remove internal ordering and symbol filters
//! when the rewrite requires it.

use crate::core::{MatchMetadataColumn, managed_aggregate_col_name};
use crate::planning::define::StaticAnalysis;
use crate::planning::logical::valid_match_row_expr;
use crate::planning::navigation_names::NavigationFunctionFamily;
use crate::planning::semantic_metadata::{
    is_managed_classifier_navigation_window, is_sole_internal_sequence_ordering,
    is_structural_match_partition_column, window_references_semantic_metadata,
};
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{Result, ScalarValue};
use datafusion::logical_expr::expr::AggregateFunction;
use datafusion::logical_expr::utils::expr_to_columns;
use datafusion::logical_expr::{
    Expr, SortExpr, Volatility, WindowFunctionDefinition, expr,
};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

/// Result of managed aggregate extraction from a DEFINE predicate.
#[derive(Debug, Clone)]
pub struct ManagedAggregateExtraction {
    /// Rewritten expression where extracted aggregates are replaced with
    /// `__mr_managed_agg_*` placeholder columns.
    pub rewritten_expr: Expr,
    /// Managed aggregates extracted from the expression.
    pub managed_aggregates: Vec<ManagedAggregate>,
    /// True when expression parts remain that require Deferred evaluation.
    pub has_deferred_dependent_subexpr: bool,
}

fn managed_window_target(
    fun: &WindowFunctionDefinition,
    args: &[Expr],
    symbol: Option<&str>,
) -> Option<(Arc<datafusion::logical_expr::AggregateUDF>, Vec<Expr>)> {
    use crate::functions::{udaf, udwf};
    use datafusion::logical_expr::lit;

    let expected_mask = || {
        symbol
            .map(crate::planning::bound_expr_lowering::classifier_mask_expr)
            .unwrap_or_else(valid_match_row_expr)
    };
    let matches_mask = |expr: &Expr| {
        expr == &expected_mask()
            || (symbol.is_none()
                && (expr == &crate::planning::logical::is_matched_expr()
                    || matches!(
                        expr,
                        Expr::Literal(ScalarValue::Boolean(Some(true)), _,)
                    )))
    };

    match fun {
        WindowFunctionDefinition::WindowUDF(udf)
            if udf.as_ref() == udwf::mr_first_udwf().as_ref()
                || udf.as_ref() == udwf::mr_last_udwf().as_ref() =>
        {
            let family = NavigationFunctionFamily::from_window_udf(udf.as_ref())?;
            match args {
                [value] => Some((family.internal_udaf(), vec![value.clone()])),
                [value, mask] if mask == &expected_mask() => {
                    Some((family.internal_udaf(), vec![value.clone()]))
                }
                [value, Expr::Literal(offset, _), mask] if mask == &expected_mask() => {
                    let offset =
                        crate::planning::bound_expr_lowering::literal_nonnegative_u64(
                            offset,
                        )?;
                    if offset == 0 {
                        Some((family.internal_udaf(), vec![value.clone()]))
                    } else {
                        Some((family.offset_udaf(), vec![value.clone(), lit(offset)]))
                    }
                }
                _ => None,
            }
        }
        WindowFunctionDefinition::WindowUDF(_) => None,
        WindowFunctionDefinition::AggregateUDF(udf)
            if udf.as_ref() == udaf::mr_first_offset_udaf().as_ref()
                || udf.as_ref() == udaf::mr_last_offset_udaf().as_ref() =>
        {
            let family = NavigationFunctionFamily::from_aggregate_udf(udf.as_ref())?;
            let [value, Expr::Literal(offset, _)] = args else {
                return None;
            };
            let offset =
                crate::planning::bound_expr_lowering::literal_nonnegative_u64(offset)?;
            if offset == 0 {
                Some((family.internal_udaf(), vec![value.clone()]))
            } else {
                Some((udf.clone(), vec![value.clone(), lit(offset)]))
            }
        }
        // NEXT remains non-causal until source planning rewrites it to LEAD + PREV(0).
        WindowFunctionDefinition::AggregateUDF(udf)
            if udf.as_ref() == udaf::mr_next_udaf().as_ref() =>
        {
            None
        }
        WindowFunctionDefinition::AggregateUDF(udf)
            if udf.as_ref() == udaf::mr_prev_udaf().as_ref() =>
        {
            let [
                _,
                Expr::Literal(offset, _),
                _,
                is_matched,
                mask,
                logical_offset @ ..,
            ] = args
            else {
                return None;
            };
            let offset =
                crate::planning::bound_expr_lowering::literal_nonnegative_u64(offset)?;
            let is_matched_ok = *is_matched
                == crate::planning::logical::is_matched_expr()
                || *is_matched == valid_match_row_expr()
                || matches!(
                    is_matched,
                    Expr::Literal(ScalarValue::Boolean(Some(true)), _)
                );
            if !is_matched_ok || !matches_mask(mask) {
                return None;
            }
            match logical_offset {
                // Scoped physical offsets must see every candidate row on Deferred
                // until source planning materializes the shift as LAG + PREV(0).
                [] if symbol.is_none() || offset == 0 => {}
                [
                    Expr::Literal(ScalarValue::Boolean(Some(_)), _),
                    Expr::Literal(logical_offset, _),
                ] if offset == 0
                    && crate::planning::bound_expr_lowering::literal_nonnegative_u64(
                        logical_offset,
                    )
                    .is_some() => {}
                _ => return None,
            }
            Some((udf.clone(), args.to_vec()))
        }
        WindowFunctionDefinition::AggregateUDF(udf) => Some((udf.clone(), args.to_vec())),
    }
}

/// The runtime already restricts updates to accepted rows and the optional
/// symbol. Other FILTER conditions must remain on the Deferred operation.
fn is_runtime_membership_filter(
    filter: Option<&Expr>,
    classifier_symbols: &BTreeMap<String, String>,
) -> bool {
    match filter {
        None | Some(Expr::Literal(ScalarValue::Boolean(Some(true)), _)) => true,
        Some(Expr::Column(column)) => {
            column.relation.is_none() && classifier_symbols.contains_key(&column.name)
        }
        _ => false,
    }
}

pub(super) fn matching_managed_aggregate_id(
    aggregates: &[ManagedAggregate],
    candidate: &ManagedAggregate,
) -> Option<usize> {
    // Each volatile call owns its state, including calls with volatile arguments.
    if candidate.func.func.signature().volatility == Volatility::Volatile
        || Expr::AggregateFunction(candidate.func.clone()).is_volatile()
    {
        return None;
    }
    aggregates
        .iter()
        .find(|existing| {
            Arc::ptr_eq(&existing.func.func, &candidate.func.func)
                && existing.func.params == candidate.func.params
                && existing.symbol == candidate.symbol
        })
        .map(|existing| existing.id)
}

pub(super) fn contains_match_scoped_call(
    expr: &Expr,
    analysis: StaticAnalysis<'_>,
) -> Result<bool> {
    expr.exists(|node| {
        Ok(match node {
            Expr::AggregateFunction(_) => true,
            Expr::WindowFunction(window) => {
                crate::planning::define::is_match_scoped_window(window, analysis)
            }
            _ => false,
        })
    })
}

/// Extract managed aggregates from an expression, preserving partial extraction.
pub(super) fn extract_managed_aggregates(
    expr: Expr,
    start_id: &mut usize,
    classifier_symbols: &BTreeMap<String, String>,
    analysis: StaticAnalysis<'_>,
    match_partition_by: &[Expr],
) -> Result<ManagedAggregateExtraction> {
    log::debug!("extract_managed_aggregates: checking expr: {expr:?}");
    let mut aggregates = Vec::new();

    let rewritten = expr.transform_up(|e| match e {
        Expr::WindowFunction(wf) => {
            let func_name = wf.fun.name();

            let supported_name = is_ordinary_aggregate_name(func_name)
                || match &wf.fun {
                    WindowFunctionDefinition::AggregateUDF(udaf) => {
                        NavigationFunctionFamily::from_aggregate_udf(udaf).is_some()
                    }
                    WindowFunctionDefinition::WindowUDF(udwf) => {
                        NavigationFunctionFamily::from_window_udf(udwf).is_some()
                    }
                };
            let scalar_inputs = are_args_scalar(&wf.params.args, &aggregates)
                && are_sort_exprs_scalar(&wf.params.order_by, &aggregates)
                && wf
                    .params
                    .filter
                    .as_deref()
                    .is_none_or(|filter| is_expr_scalar(filter, &aggregates));
            let semantic_metadata = window_references_semantic_metadata(&wf);

            if supported_name
                && scalar_inputs
                && is_runtime_membership_filter(
                    wf.params.filter.as_deref(),
                    classifier_symbols,
                )
                && (!semantic_metadata || is_managed_classifier_navigation_window(&wf))
                && is_causal_frame(&wf.params.window_frame)
            {
                let symbol = find_symbol_in_filter_or_args(
                    wf.params.filter.as_deref(),
                    &wf.params.args,
                    classifier_symbols,
                );

                if is_match_scoped_partition_by(
                    &wf.params.partition_by,
                    match_partition_by,
                ) && let Some((udaf, args)) =
                    managed_window_target(&wf.fun, &wf.params.args, symbol.as_deref())
                {
                    let managed = ManagedAggregate {
                        id: *start_id,
                        func: AggregateFunction {
                            func: udaf,
                            params: expr::AggregateFunctionParams {
                                args,
                                distinct: wf.params.distinct,
                                filter: None,
                                // Preserve user aggregate decorators, but drop the
                                // MATCH_RECOGNIZE-internal runtime sequence columns.
                                order_by: strip_internal_match_ordering(
                                    &wf.params.order_by,
                                ),
                                null_treatment: wf.params.null_treatment,
                            },
                        },
                        symbol,
                    };
                    let column_name = if let Some(id) =
                        matching_managed_aggregate_id(&aggregates, &managed)
                    {
                        managed_aggregate_col_name(id)
                    } else {
                        *start_id += 1;
                        let column_name = managed.column_name();
                        aggregates.push(managed);
                        column_name
                    };
                    return Ok(Transformed::yes(Expr::Column(
                        datafusion::common::Column::from_name(column_name),
                    )));
                }
            }
            Ok(Transformed::no(Expr::WindowFunction(wf)))
        }
        _ => Ok(Transformed::no(e)),
    })?;

    let has_match_aware_remaining =
        contains_match_scoped_call(&rewritten.data, analysis)?;

    Ok(ManagedAggregateExtraction {
        rewritten_expr: rewritten.data,
        managed_aggregates: aggregates,
        has_deferred_dependent_subexpr: has_match_aware_remaining,
    })
}

/// Shared family names; callers retain their own identity and NULL policies.
pub(crate) fn is_ordinary_aggregate_name(func_name: &str) -> bool {
    matches!(
        func_name.to_ascii_lowercase().as_str(),
        "count"
            | "sum"
            | "avg"
            | "mean"
            | "min"
            | "max"
            | "bit_and"
            | "bit_or"
            | "bit_xor"
            | "bool_and"
            | "bool_or"
            | "stddev"
            | "stddev_samp"
            | "stddev_pop"
            | "var"
            | "var_samp"
            | "var_pop"
            | "covar"
            | "covar_samp"
            | "covar_pop"
            | "covariance"
            | "covariance_samp"
            | "covariance_pop"
            | "corr"
            | "correlation"
            | "regr_slope"
            | "regr_intercept"
            | "regr_r2"
            | "regr_avgx"
            | "regr_avgy"
            | "regr_count"
            | "regr_sxx"
            | "regr_syy"
            | "regr_sxy"
    )
}

pub(super) fn is_expr_scalar(expr: &Expr, managed: &[ManagedAggregate]) -> bool {
    !expr
        .exists(|node| {
            if matches!(
                node,
                Expr::AggregateFunction(_)
                    | Expr::WindowFunction(_)
                    | Expr::ScalarSubquery(_)
                    | Expr::Exists(_)
                    | Expr::InSubquery(_)
                    | Expr::SetComparison(_)
            ) {
                return Ok(true);
            }
            if let Expr::Column(c) = node
                && managed
                    .iter()
                    .any(|aggregate| c.name == aggregate.column_name())
            {
                return Ok(true);
            }
            Ok(false)
        })
        .unwrap_or(true)
}

pub(super) fn are_args_scalar(args: &[Expr], managed: &[ManagedAggregate]) -> bool {
    args.iter().all(|arg| is_expr_scalar(arg, managed))
}

pub(super) fn are_sort_exprs_scalar(
    order_by: &[SortExpr],
    managed: &[ManagedAggregate],
) -> bool {
    order_by
        .iter()
        .all(|sort| is_expr_scalar(&sort.expr, managed))
}

/// Return whether a window partitions strictly by match scope (optionally
/// prefixed by the `MATCH_RECOGNIZE` partition keys, which are constant within
/// a match).
pub(super) fn is_match_scoped_partition_by(
    partition_by: &[Expr],
    match_partition_by: &[Expr],
) -> bool {
    let Some((last, prefix)) = partition_by.split_last() else {
        return false;
    };
    is_structural_match_partition_column(last)
        && (prefix.is_empty() || prefix == match_partition_by)
}

pub(super) fn is_causal_frame(frame: &datafusion::logical_expr::WindowFrame) -> bool {
    use datafusion::logical_expr::{WindowFrameBound, WindowFrameUnits};
    matches!(
        frame.units,
        WindowFrameUnits::Rows | WindowFrameUnits::Range
    ) && matches!(
        frame.start_bound,
        WindowFrameBound::Preceding(ScalarValue::UInt64(None))
    ) && matches!(frame.end_bound, WindowFrameBound::CurrentRow)
}

/// Remove MATCH_RECOGNIZE-internal ordering columns from an aggregate ORDER BY list.
///
/// Rewritten DEFINE window expressions without a user-authored `ORDER BY` carry
/// the sole synthetic sequence ordering
/// `ORDER BY __mr_match_sequence_number ASC NULLS LAST`. Strip that sole
/// synthetic ordering (and any matcher-internal `__mr_path_id` keys), while
/// preserving user/data-column ordering decorators and never deleting
/// `__mr_match_sequence_number` from a multi-key or non-canonical ordering.
pub(super) fn strip_internal_match_ordering(order_by: &[SortExpr]) -> Vec<SortExpr> {
    if is_sole_internal_sequence_ordering(order_by) {
        return Vec::new();
    }
    order_by
        .iter()
        .filter(|sort_expr| !references_path_id_column(&sort_expr.expr))
        .cloned()
        .collect()
}

fn references_path_id_column(expr: &Expr) -> bool {
    let mut columns = HashSet::new();
    let _ = expr_to_columns(expr, &mut columns);
    columns
        .iter()
        .any(|c| c.name == MatchMetadataColumn::PathId.as_ref())
}

fn find_symbol_in_expr(
    expr: &Expr,
    classifier_symbols: &BTreeMap<String, String>,
) -> Option<String> {
    let mut columns = HashSet::new();
    let _ = expr_to_columns(expr, &mut columns);
    let mut symbol = None;
    for column in columns {
        let Some(candidate) = classifier_symbols.get(&column.name) else {
            continue;
        };
        if symbol.is_some_and(|current| current != candidate) {
            return None;
        }
        symbol = Some(candidate);
    }
    symbol.cloned()
}

pub(super) fn find_symbol_in_filter_or_args(
    filter: Option<&Expr>,
    args: &[Expr],
    classifier_symbols: &BTreeMap<String, String>,
) -> Option<String> {
    filter
        .and_then(|expr| find_symbol_in_expr(expr, classifier_symbols))
        .or_else(|| {
            args.iter()
                .find_map(|expr| find_symbol_in_expr(expr, classifier_symbols))
        })
}

/// Runtime backend selected for a managed aggregate.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Copy)]
#[cfg_attr(feature = "proto", derive(serde::Serialize, serde::Deserialize))]
pub enum ManagedAggregateBackend {
    /// Local managed-accumulator execution using `Box<dyn Accumulator>`.
    /// This is separate from Deferred predicate evaluation; the accumulator is
    /// still updated in the local row loop.
    Accumulator,
    /// VM-owned state or a proved candidate-input projection, without an accumulator.
    Registers,
}

/// Aggregate backends present in one executable match program.
///
/// The empty case is explicit so callers do not have to choose between
/// conflicting interpretations of `Iterator::all` on an empty aggregate set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManagedAggregateBackendSet {
    /// The program contains no managed aggregates.
    Empty,
    /// Every managed aggregate stores its state in registers.
    RegistersOnly,
    /// At least one managed aggregate uses a local DataFusion accumulator.
    HasAccumulator,
}

impl ManagedAggregateBackendSet {
    /// Derive the aggregate backend set once from planned backends.
    pub fn from_backends(
        backends: impl IntoIterator<Item = ManagedAggregateBackend>,
    ) -> Self {
        let mut saw_aggregate = false;
        for backend in backends {
            saw_aggregate = true;
            if backend == ManagedAggregateBackend::Accumulator {
                return Self::HasAccumulator;
            }
        }
        if saw_aggregate {
            Self::RegistersOnly
        } else {
            Self::Empty
        }
    }

    /// Whether aggregate state is entirely register-backed and non-empty.
    pub const fn is_registers_only(self) -> bool {
        matches!(self, Self::RegistersOnly)
    }

    /// Whether the row loop must allocate and update local accumulators.
    pub const fn requires_accumulator_state(self) -> bool {
        matches!(self, Self::HasAccumulator)
    }

    /// Whether active matches can use the fixed-size state layout that stores
    /// aggregate state entirely in VM registers.
    pub const fn supports_lifted_state(self) -> bool {
        !matches!(self, Self::HasAccumulator)
    }
}

/// The function and pattern variable for an incrementally updated aggregate.
/// Physical planning selects its runtime backend later.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ManagedAggregate {
    /// Unique identifier for this aggregate within the MATCH_RECOGNIZE node.
    pub(crate) id: usize,
    /// The aggregate function.
    pub(crate) func: AggregateFunction,
    /// Pattern symbol controlling updates.
    ///
    /// When present, the aggregate updates only when this symbol is matched.
    /// Without a symbol, it updates on every matched row.
    pub(crate) symbol: Option<String>,
}

/// Whether a call has no DISTINCT, FILTER, ORDER BY, or null-treatment options.
/// Argument count and aggregate identity are checked separately by each caller.
pub(crate) fn is_plain_aggregate(func: &AggregateFunction) -> bool {
    !func.params.distinct
        && func.params.filter.is_none()
        && func.params.order_by.is_empty()
        && func.params.null_treatment.is_none()
}

impl ManagedAggregate {
    pub(crate) fn column_name(&self) -> String {
        managed_aggregate_col_name(self.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::MatchMetadataColumn;
    use crate::planning::expressions::test_support::with_same_name_custom_aggregate;
    use datafusion::arrow::datatypes::DataType;
    use datafusion::common::ScalarValue;
    use datafusion::functions_aggregate::count::count_udaf;
    use datafusion::logical_expr::expr::{
        NullTreatment, WindowFunction, WindowFunctionDefinition, WindowFunctionParams,
    };
    use datafusion::logical_expr::{
        AggregateUDF, SortExpr, WindowFrame, WindowFrameBound, WindowFrameUnits, col,
    };

    fn make_count_window_expr(
        distinct: bool,
        order_by: Vec<SortExpr>,
        null_treatment: Option<NullTreatment>,
    ) -> Expr {
        Expr::WindowFunction(Box::new(WindowFunction {
            fun: WindowFunctionDefinition::AggregateUDF(count_udaf()),
            params: WindowFunctionParams {
                args: vec![col("x")],
                partition_by: vec![col("__mr_match_number")],
                order_by,
                window_frame: WindowFrame::new_bounds(
                    WindowFrameUnits::Rows,
                    WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
                    WindowFrameBound::CurrentRow,
                ),
                filter: Some(Box::new(col("__mr_classifier_a"))),
                null_treatment,
                distinct,
            },
        }))
    }

    #[test]
    fn managed_windows_require_explicit_match_navigation_lowering() {
        use crate::functions::udwf;
        use datafusion::functions_window::nth_value::{
            first_value_udwf, last_value_udwf,
        };

        for udf in [
            first_value_udwf(),
            last_value_udwf(),
            udwf::mr_prev_udwf(),
            udwf::mr_next_udwf(),
        ] {
            assert!(
                managed_window_target(
                    &WindowFunctionDefinition::WindowUDF(udf),
                    &[col("x")],
                    None,
                )
                .is_none()
            );
        }
        for udf in [udwf::mr_first_udwf(), udwf::mr_last_udwf()] {
            assert!(
                managed_window_target(
                    &WindowFunctionDefinition::WindowUDF(udf),
                    &[col("x")],
                    None,
                )
                .is_some()
            );
        }
    }

    fn match_window(aggregate: Expr) -> Expr {
        let Expr::AggregateFunction(aggregate) = aggregate else {
            panic!("expected aggregate expression");
        };
        Expr::WindowFunction(Box::new(WindowFunction {
            fun: WindowFunctionDefinition::AggregateUDF(aggregate.func),
            params: WindowFunctionParams {
                args: aggregate.params.args,
                partition_by: vec![col("__mr_match_number")],
                order_by: aggregate.params.order_by,
                window_frame: WindowFrame::new_bounds(
                    WindowFrameUnits::Rows,
                    WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
                    WindowFrameBound::CurrentRow,
                ),
                filter: aggregate.params.filter,
                null_treatment: aggregate.params.null_treatment,
                distinct: aggregate.params.distinct,
            },
        }))
    }

    fn int_lit(value: i64) -> Expr {
        Expr::Literal(ScalarValue::Int64(Some(value)), None)
    }

    fn bool_lit(value: bool) -> Expr {
        Expr::Literal(ScalarValue::Boolean(Some(value)), None)
    }

    fn extract_with_partition_by(
        expr: Expr,
        next_id: &mut usize,
        match_partition_by: &[Expr],
    ) -> Result<ManagedAggregateExtraction> {
        let symbols = BTreeMap::from([("__mr_classifier_a".to_owned(), "A".to_owned())]);
        let classifiers = symbols.keys().cloned().collect();
        extract_managed_aggregates(
            expr,
            next_id,
            &symbols,
            StaticAnalysis::new(&classifiers),
            match_partition_by,
        )
    }

    fn extract(expr: Expr, next_id: &mut usize) -> Result<ManagedAggregateExtraction> {
        extract_with_partition_by(expr, next_id, &[])
    }

    #[test]
    fn managed_extraction_preserves_scalar_wrappers() {
        let product = Expr::Cast(expr::Cast::new(Box::new(col("x")), DataType::Int64))
            * Expr::Cast(expr::Cast::new(Box::new(int_lit(0)), DataType::Int64));
        let wrappers: [fn(Expr) -> Expr; 7] = [
            |value| value.lt(int_lit(0)),
            |value| value.gt_eq(int_lit(0)),
            |value| value.lt_eq(int_lit(0)),
            |value| value.gt_eq(Expr::Literal(ScalarValue::Int64(None), None)),
            Expr::is_null,
            Expr::is_not_null,
            |value| value.clone().is_null().or(value.gt_eq(int_lit(0))),
        ];
        for aggregate in [
            make_count_window_expr(false, vec![], None),
            match_window(datafusion::functions_aggregate::sum::sum(product)),
        ] {
            for wrap in wrappers {
                let mut next_id = 0;
                let extraction = extract(wrap(aggregate.clone()), &mut next_id).unwrap();
                let [managed] = extraction.managed_aggregates.as_slice() else {
                    panic!("one managed aggregate");
                };
                assert_eq!((managed.id, next_id), (0, 1));
                assert_eq!(extraction.rewritten_expr, wrap(col("__mr_managed_agg_0")));
                let Expr::WindowFunction(window) = &aggregate else {
                    unreachable!();
                };
                assert_eq!(managed.func.params.args, window.params.args);
                assert!(!extraction.has_deferred_dependent_subexpr);
            }
        }
    }

    #[test]
    fn extract_managed_aggregate_reuses_duplicate_managed_aggregate() {
        let agg = match_window(datafusion::functions_aggregate::sum::sum(col("x")));
        let expr = agg.clone().gt(int_lit(10)).or(agg.lt(int_lit(20)));
        let mut next_id = 0;

        let extraction = extract(expr, &mut next_id).expect("extract succeeds");

        assert_eq!(extraction.managed_aggregates.len(), 1);
        assert_eq!(next_id, 1);
        assert_eq!(
            extraction.rewritten_expr,
            col("__mr_managed_agg_0")
                .gt(int_lit(10))
                .or(col("__mr_managed_agg_0").lt(int_lit(20)))
        );
        assert!(!are_args_scalar(
            &[col(extraction.managed_aggregates[0].column_name())],
            &extraction.managed_aggregates,
        ));
        assert!(are_args_scalar(
            &[col("__mr_managed_agg_fake")],
            &extraction.managed_aggregates,
        ));
    }

    #[test]
    fn distinct_equal_udafs_in_one_define_keep_separate_columns() {
        let custom = || {
            with_same_name_custom_aggregate(
                make_count_window_expr(false, vec![], None),
                "count",
            )
        };
        let left = custom();
        let right = custom();
        assert_eq!(left, right);
        let mut next_id = 0;
        let extracted = extract(left.lt(right), &mut next_id).unwrap();
        assert_eq!(extracted.managed_aggregates.len(), 2);
        assert_eq!(
            extracted.rewritten_expr,
            col("__mr_managed_agg_0").lt(col("__mr_managed_agg_1"))
        );
    }

    #[test]
    fn same_name_custom_navigation_stays_deferred_without_rewriting_args() {
        for name in ["prev", "mr_prev"] {
            let window = with_same_name_custom_aggregate(
                make_count_window_expr(false, vec![], None),
                name,
            );
            let mut next_id = 0;

            let extraction =
                extract(window.clone(), &mut next_id).expect("extract succeeds");

            assert!(
                extraction.managed_aggregates.is_empty(),
                "custom aggregate `{name}` must not match built-in navigation"
            );
            assert!(extraction.has_deferred_dependent_subexpr);
            assert_eq!(extraction.rewritten_expr, window);
            assert_eq!(next_id, 0);
        }
    }

    #[test]
    fn only_package_edge_windows_drop_their_routing_mask() {
        let args = vec![col("x"), col("__mr_classifier_a")];
        let package =
            WindowFunctionDefinition::WindowUDF(crate::functions::udwf::mr_first_udwf());

        let native = WindowFunctionDefinition::AggregateUDF(
            datafusion::functions_aggregate::first_last::first_value_udaf(),
        );
        for (function, args, symbol, expected) in [
            (&package, args.clone(), Some("A"), Some(vec![col("x")])),
            (&package, vec![col("x")], None, Some(vec![col("x")])),
            (
                &package,
                vec![col("x"), valid_match_row_expr()],
                None,
                Some(vec![col("x")]),
            ),
            (&package, vec![col("x"), col("arbitrary")], None, None),
            (
                &package,
                vec![col("x"), col("__mr_classifier_b")],
                Some("A"),
                None,
            ),
            (&native, args.clone(), Some("A"), Some(args)),
        ] {
            assert_eq!(
                managed_window_target(function, &args, symbol).map(|(_, a)| a),
                expected
            );
        }
    }

    #[test]
    fn native_edge_aggregate_keeps_its_arguments_for_validation() {
        let Expr::WindowFunction(mut window) =
            make_count_window_expr(false, vec![], None)
        else {
            unreachable!();
        };
        window.fun = WindowFunctionDefinition::AggregateUDF(
            datafusion::functions_aggregate::first_last::first_value_udaf(),
        );
        window.params.args = vec![col("x"), int_lit(1)];
        window.params.filter = None;
        let mut next_id = 0;

        let extraction = extract(Expr::WindowFunction(window), &mut next_id)
            .expect("extraction preserves invalid arity for native validation");

        assert_eq!(extraction.managed_aggregates.len(), 1);
        assert_eq!(
            extraction.managed_aggregates[0].func.params.args,
            vec![col("x"), int_lit(1)]
        );
    }

    #[test]
    fn extract_managed_window_keeps_every_metadata_argument_deferred() {
        for metadata in [
            MatchMetadataColumn::Classifier,
            MatchMetadataColumn::MatchNumber,
            MatchMetadataColumn::MatchSequenceNumber,
            MatchMetadataColumn::Excluded,
        ] {
            let mut expr = make_count_window_expr(false, vec![], None);
            let Expr::WindowFunction(window) = &mut expr else {
                panic!("expected window expression");
            };
            window.params.args = vec![col(metadata.as_ref())];
            let mut next_id = 0;

            let extraction =
                extract(expr.clone(), &mut next_id).expect("extract succeeds");

            assert_eq!(extraction.rewritten_expr, expr, "{metadata:?}");
            assert!(extraction.managed_aggregates.is_empty(), "{metadata:?}");
            assert!(extraction.has_deferred_dependent_subexpr, "{metadata:?}");
            assert_eq!(next_id, 0);
        }

        // Decorators are semantic dependencies too, even when COUNT's argument is
        // an ordinary input.
        for (filter, decorator) in [
            (true, col(MatchMetadataColumn::Excluded.as_ref())),
            (
                true,
                col(MatchMetadataColumn::MatchNumber.as_ref()).gt(int_lit(0)),
            ),
            (false, col(MatchMetadataColumn::Excluded.as_ref())),
            (false, col(MatchMetadataColumn::MatchNumber.as_ref())),
        ] {
            let mut expr = make_count_window_expr(false, vec![], None);
            let Expr::WindowFunction(window) = &mut expr else {
                unreachable!()
            };
            if filter {
                window.params.filter = Some(Box::new(decorator));
            } else {
                window.params.order_by = vec![SortExpr::new(decorator, true, false)];
            }
            let mut next_id = 0;
            let extraction = extract(expr.clone(), &mut next_id).unwrap();
            assert_eq!(extraction.rewritten_expr, expr);
            assert!(extraction.managed_aggregates.is_empty());
            assert!(extraction.has_deferred_dependent_subexpr);
            assert_eq!(next_id, 0);
        }
    }

    #[test]
    fn partial_extraction_keeps_classifier_window_deferred() {
        let local = make_count_window_expr(false, vec![], None);
        let mut deferred = make_count_window_expr(false, vec![], None);
        let Expr::WindowFunction(window) = &mut deferred else {
            panic!("expected window expression");
        };
        window.params.args = vec![col(MatchMetadataColumn::Classifier.as_ref())];
        let expr = local.gt(int_lit(0)).and(deferred.gt(int_lit(0)));
        let mut next_id = 0;

        let extraction = extract(expr, &mut next_id).expect("extract succeeds");

        assert_eq!(extraction.managed_aggregates.len(), 1);
        assert!(extraction.has_deferred_dependent_subexpr);
        assert_eq!(next_id, 1);
    }

    #[test]
    fn extract_managed_window_aggregate_partitioned_by_path_id() {
        let mut expr = make_count_window_expr(false, vec![], None);
        let Expr::WindowFunction(window) = &mut expr else {
            panic!("expected window expression");
        };
        window.params.partition_by = vec![col("__mr_path_id")];
        window.params.filter = Some(Box::new(bool_lit(true)));
        let mut next_id = 0;

        let extraction = extract(expr, &mut next_id).expect("extract succeeds");

        assert_eq!(extraction.managed_aggregates.len(), 1);
        assert_eq!(extraction.managed_aggregates[0].symbol, None);
        assert_eq!(extraction.managed_aggregates[0].func.params.filter, None);
        assert_eq!(
            extraction.managed_aggregates[0].func.params.args,
            [col("x")]
        );
        assert_eq!(extraction.rewritten_expr, col("__mr_managed_agg_0"));
    }

    #[test]
    fn within_predicate_managed_sharing_preserves_volatile_occurrences() {
        use datafusion::functions_aggregate::min_max::max;
        use datafusion::logical_expr::{AccumulatorFactoryFunction, create_udaf};

        let accumulator: AccumulatorFactoryFunction =
            Arc::new(|args| count_udaf().accumulator(args));
        // Keep a recognized family name while making the aggregate itself
        // volatile; argument volatility is an independent identity boundary.
        let volatile_function = Arc::new(create_udaf(
            "max",
            vec![DataType::Int32],
            Arc::new(DataType::Int64),
            Volatility::Volatile,
            accumulator,
            Arc::new(vec![DataType::Int64]),
        ));
        let volatile_window = {
            let Expr::WindowFunction(mut window) =
                make_count_window_expr(false, vec![], None)
            else {
                unreachable!();
            };
            window.fun = WindowFunctionDefinition::AggregateUDF(volatile_function);
            Expr::WindowFunction(window)
        };
        for (kind, expression, expected) in [
            ("ordinary", match_window(max(col("x"))), 1),
            (
                "volatile argument",
                match_window(max(datafusion::functions::math::random().call(vec![]))),
                2,
            ),
            ("volatile aggregate", volatile_window, 2),
        ] {
            let mut next_id = 0;
            let extracted =
                extract(expression.clone().lt(expression), &mut next_id).unwrap();
            assert_eq!(extracted.managed_aggregates.len(), expected, "{kind}");
            assert_eq!(next_id, expected);
            assert_eq!(
                extracted
                    .managed_aggregates
                    .iter()
                    .map(|aggregate| aggregate.id)
                    .collect::<Vec<_>>(),
                (0..expected).collect::<Vec<_>>()
            );
            assert_eq!(
                extracted.rewritten_expr,
                col("__mr_managed_agg_0")
                    .lt(col(format!("__mr_managed_agg_{}", expected - 1)))
            );
            assert!(!extracted.has_deferred_dependent_subexpr);
        }
    }

    #[test]
    fn managed_extraction_preserves_exact_window_decorators() {
        let user_order = vec![SortExpr::new(col("x"), false, true)];
        let internal_order = vec![SortExpr::new(
            col("__mr_match_sequence_number"),
            true,
            false,
        )];
        for (expression, distinct, expected_order, treatment) in [
            (
                make_count_window_expr(true, vec![], None),
                true,
                vec![],
                None,
            ),
            (
                make_count_window_expr(
                    false,
                    user_order.clone(),
                    Some(NullTreatment::IgnoreNulls),
                ),
                false,
                user_order,
                Some(NullTreatment::IgnoreNulls),
            ),
            (
                make_count_window_expr(false, vec![], None),
                false,
                vec![],
                None,
            ),
            (
                make_count_window_expr(false, internal_order, None),
                false,
                vec![],
                None,
            ),
        ] {
            let mut next_id = 0;
            let extraction = extract(expression, &mut next_id).unwrap();
            let [aggregate] = extraction.managed_aggregates.as_slice() else {
                panic!("one managed aggregate")
            };
            assert_eq!((aggregate.id, next_id), (0, 1));
            assert_eq!(aggregate.symbol.as_deref(), Some("A"));
            assert_eq!(aggregate.func.func.as_ref(), count_udaf().as_ref());
            assert_eq!(
                aggregate.func.params,
                expr::AggregateFunctionParams {
                    args: vec![col("x")],
                    distinct,
                    filter: None,
                    order_by: expected_order,
                    null_treatment: treatment,
                }
            );
            assert_eq!(extraction.rewritten_expr, col("__mr_managed_agg_0"));
            assert!(!extraction.has_deferred_dependent_subexpr);
        }
    }

    #[test]
    fn remaining_user_filters_keep_window_calls_deferred() {
        let volatile = datafusion::functions::math::random()
            .call(vec![])
            .gt(int_lit(0));
        for filter in [
            bool_lit(false),
            col("x").gt(int_lit(0)),
            col("__mr_classifier_a").and(col("x").gt(int_lit(0))),
            Expr::Column(datafusion::common::Column::new(
                Some("t"),
                "__mr_classifier_a",
            )),
            col("__mr_classifier_unknown"),
            volatile,
        ] {
            let mut expression = make_count_window_expr(false, vec![], None);
            let Expr::WindowFunction(call) = &mut expression else {
                unreachable!();
            };
            call.params.filter = Some(Box::new(filter.clone()));
            let mut next_id = 0;
            let extracted = extract(expression.clone(), &mut next_id).unwrap();
            assert!(extracted.managed_aggregates.is_empty(), "filter={filter}");
            assert_eq!(extracted.rewritten_expr, expression);
            assert!(extracted.has_deferred_dependent_subexpr);
            assert_eq!(next_id, 0);
        }
    }

    #[test]
    fn canonical_first_last_argument_masks_keep_navigation_managed() {
        use crate::functions::udwf::{mr_first_udwf, mr_last_udwf};

        for function in [mr_first_udwf(), mr_last_udwf()] {
            for symbol in [None, Some("A")] {
                let mask = symbol
                    .map(crate::planning::bound_expr_lowering::classifier_mask_expr)
                    .unwrap_or_else(valid_match_row_expr);
                let Expr::WindowFunction(mut call) =
                    make_count_window_expr(false, vec![], None)
                else {
                    unreachable!();
                };
                call.fun = WindowFunctionDefinition::WindowUDF(function.clone());
                call.params.args = vec![col("x"), mask];
                call.params.filter = None;
                let mut next_id = 0;
                let extracted =
                    extract(Expr::WindowFunction(call), &mut next_id).unwrap();
                let [aggregate] = extracted.managed_aggregates.as_slice() else {
                    panic!("canonical {} mask should stay managed", function.name());
                };
                assert_eq!(aggregate.symbol.as_deref(), symbol);
                assert_eq!(aggregate.func.params.args, [col("x")]);
                assert!(!extracted.has_deferred_dependent_subexpr);
            }
        }
    }

    #[test]
    fn extract_managed_window_validates_partition_keys_even_with_symbol_filter() {
        let match_partition_by = vec![col("k")];

        for accepted_partition in [
            vec![col("k"), col(MatchMetadataColumn::MatchNumber.as_ref())],
            vec![col(MatchMetadataColumn::MatchNumber.as_ref())],
            vec![col(MatchMetadataColumn::PathId.as_ref())],
        ] {
            let mut expr = make_count_window_expr(false, vec![], None);
            let Expr::WindowFunction(window) = &mut expr else {
                unreachable!();
            };
            window.params.partition_by = accepted_partition.clone();
            let mut next_id = 0;
            let extracted =
                extract_with_partition_by(expr, &mut next_id, &match_partition_by)
                    .expect("extract succeeds");
            assert_eq!(
                extracted.managed_aggregates.len(),
                1,
                "accepted partition {accepted_partition:?}"
            );
            assert_eq!(extracted.managed_aggregates[0].symbol.as_deref(), Some("A"));
            assert!(!extracted.has_deferred_dependent_subexpr);
            assert_eq!(next_id, 1);
        }

        for rejected_partition in [
            vec![],
            vec![col(MatchMetadataColumn::MatchSequenceNumber.as_ref())],
            vec![col(MatchMetadataColumn::Classifier.as_ref())],
            vec![col(MatchMetadataColumn::Excluded.as_ref())],
            vec![col("__mr_classifier_a")],
            vec![col(MatchMetadataColumn::MatchNumber.as_ref()) + int_lit(1)],
            vec![col("extra")],
            vec![col("extra"), col(MatchMetadataColumn::MatchNumber.as_ref())],
            vec![
                col("k"),
                col("extra"),
                col(MatchMetadataColumn::MatchNumber.as_ref()),
            ],
            vec![col(MatchMetadataColumn::MatchNumber.as_ref()), col("extra")],
        ] {
            let mut expr = make_count_window_expr(false, vec![], None);
            let Expr::WindowFunction(window) = &mut expr else {
                unreachable!();
            };
            window.params.partition_by = rejected_partition.clone();
            let mut next_id = 0;
            let extracted = extract_with_partition_by(
                expr.clone(),
                &mut next_id,
                &match_partition_by,
            )
            .expect("extract succeeds");
            assert!(
                extracted.managed_aggregates.is_empty(),
                "rejected partition {rejected_partition:?}"
            );
            assert_eq!(extracted.rewritten_expr, expr);
            assert!(
                extracted.has_deferred_dependent_subexpr,
                "rejected partition {rejected_partition:?}"
            );
            assert_eq!(next_id, 0);
        }
    }

    #[test]
    fn multi_key_sequence_ordering_stays_deferred_for_values_and_classifier_navigation() {
        let first_value = datafusion::functions_aggregate::first_last::first_value_udaf();
        let seq_asc = SortExpr::new(
            col(MatchMetadataColumn::MatchSequenceNumber.as_ref()),
            true,
            false,
        );
        let x_desc = SortExpr::new(col("x"), false, true);
        let sole_internal = vec![seq_asc.clone()];
        let multi_key = vec![seq_asc, x_desc];
        let classifier = col(MatchMetadataColumn::Classifier.as_ref());

        let make_window = |arg: Expr, order_by: Vec<SortExpr>| {
            let Expr::WindowFunction(mut window) =
                make_count_window_expr(false, order_by, None)
            else {
                unreachable!()
            };
            window.fun = WindowFunctionDefinition::AggregateUDF(first_value.clone());
            window.params.args = vec![arg];
            Expr::WindowFunction(window)
        };

        for arg in [col("x"), classifier] {
            let expr = make_window(arg.clone(), multi_key.clone());
            let mut next_id = 0;
            let extracted = extract(expr.clone(), &mut next_id).unwrap();
            assert!(
                extracted.managed_aggregates.is_empty(),
                "multi-key sequence ordering must stay deferred: {expr}"
            );
            assert_eq!(extracted.rewritten_expr, expr);
            assert!(extracted.has_deferred_dependent_subexpr);
            assert_eq!(next_id, 0);

            let expr = make_window(arg, sole_internal.clone());
            let mut next_id = 0;
            let extracted = extract(expr.clone(), &mut next_id).unwrap();
            let [managed] = extracted.managed_aggregates.as_slice() else {
                panic!("sole internal sequence ordering should remain managed: {expr}");
            };
            assert!(managed.func.params.order_by.is_empty());
            assert!(!extracted.has_deferred_dependent_subexpr);
            assert_eq!(next_id, 1);
        }
    }

    #[test]
    fn non_scalar_order_by_keeps_window_calls_unextracted() {
        use crate::functions::udwf::mr_first_udwf;
        use datafusion::functions_aggregate::first_last::first_value_udaf;
        use datafusion::functions_aggregate::sum::sum_udaf;
        use datafusion::functions_window::lead_lag::lag_udwf;
        use datafusion::logical_expr::lit;

        let static_lag = lag_udwf().call(vec![col("y"), lit(1_u64), lit(0_i64)]);
        let Expr::WindowFunction(mut first_window) =
            make_count_window_expr(false, vec![], None)
        else {
            unreachable!();
        };
        first_window.fun = WindowFunctionDefinition::WindowUDF(mr_first_udwf());
        first_window.params.args = vec![col("y"), valid_match_row_expr()];
        first_window.params.filter = None;
        let match_scoped_first_window = Expr::WindowFunction(first_window);

        let make_window = |udaf: Arc<AggregateUDF>, order_by: Vec<SortExpr>| {
            let Expr::WindowFunction(mut window) =
                make_count_window_expr(false, order_by, None)
            else {
                unreachable!();
            };
            window.fun = WindowFunctionDefinition::AggregateUDF(udaf);
            window.params.filter = None;
            Expr::WindowFunction(window)
        };

        for udaf in [sum_udaf(), first_value_udaf()] {
            // Static navigation (LAG) inside ORDER BY stays unextracted.
            let static_order = vec![SortExpr::new(static_lag.clone(), false, true)];
            let expr = make_window(udaf.clone(), static_order);
            let mut next_id = 0;
            let extracted = extract(expr.clone(), &mut next_id).unwrap();
            assert!(
                extracted.managed_aggregates.is_empty(),
                "static navigation in ORDER BY must not extract outer call: {expr}"
            );
            assert_eq!(extracted.rewritten_expr, expr);
            assert!(extracted.has_deferred_dependent_subexpr);
            assert_eq!(next_id, 0);

            // Match-scoped navigation (FIRST) inside ORDER BY must not allow
            // the outer call to extract against a managed placeholder column.
            let expr = make_window(
                udaf,
                vec![SortExpr::new(
                    match_scoped_first_window.clone() + col("z"),
                    false,
                    true,
                )],
            );
            let mut next_id = 0;
            let extracted = extract(expr.clone(), &mut next_id).unwrap();
            assert!(
                extracted.has_deferred_dependent_subexpr,
                "outer call must remain deferred: {expr}"
            );
            assert!(
                matches!(extracted.rewritten_expr, Expr::WindowFunction(_)),
                "outer call must stay unextracted, got {:?}",
                extracted.rewritten_expr
            );
            assert_eq!(
                extracted.managed_aggregates.len(),
                1,
                "only inner FIRST may partially extract: {expr}"
            );
            assert_eq!(next_id, 1);
        }
    }

    #[test]
    fn logical_offset_edges_and_zero_shift_compound_navigation_extract_as_managed() {
        use crate::functions::{udaf, udwf};
        use datafusion::logical_expr::lit;

        let make_window = |fun: WindowFunctionDefinition, args: Vec<Expr>| {
            let Expr::WindowFunction(mut window) =
                make_count_window_expr(false, vec![], None)
            else {
                unreachable!()
            };
            window.fun = fun;
            window.params.args = args;
            window.params.filter = None;
            Expr::WindowFunction(window)
        };

        for expr in [
            make_window(
                WindowFunctionDefinition::WindowUDF(udwf::mr_first_udwf()),
                vec![col("x"), lit(1_u64), valid_match_row_expr()],
            ),
            make_window(
                WindowFunctionDefinition::WindowUDF(udwf::mr_last_udwf()),
                vec![col("x"), lit(2_u64), valid_match_row_expr()],
            ),
            make_window(
                WindowFunctionDefinition::AggregateUDF(udaf::mr_first_offset_udaf()),
                vec![col("x"), lit(1_u64)],
            ),
            make_window(
                WindowFunctionDefinition::AggregateUDF(udaf::mr_last_offset_udaf()),
                vec![col("x"), lit(1_u64)],
            ),
            make_window(
                WindowFunctionDefinition::AggregateUDF(udaf::mr_prev_udaf()),
                vec![
                    col("x"),
                    lit(0_u64),
                    lit(-1_i64),
                    valid_match_row_expr(),
                    valid_match_row_expr(),
                    lit(true),
                    lit(1_u64),
                ],
            ),
        ] {
            let mut next_id = 0;
            let extracted = extract(expr.clone(), &mut next_id).unwrap();
            assert_eq!(
                extracted.managed_aggregates.len(),
                1,
                "causal logical-offset / compound navigation should extract: {expr}"
            );
            assert!(!extracted.has_deferred_dependent_subexpr);
            assert_eq!(next_id, 1);
        }

        // Unmaterialized physical offset (> 0) or SUBSET mask must stay deferred.
        for expr in [
            make_window(
                WindowFunctionDefinition::AggregateUDF(udaf::mr_prev_udaf()),
                vec![
                    col("x"),
                    lit(1_u64),
                    lit(-1_i64),
                    valid_match_row_expr(),
                    valid_match_row_expr(),
                    lit(true),
                    lit(1_u64),
                ],
            ),
            make_window(
                WindowFunctionDefinition::AggregateUDF(udaf::mr_prev_udaf()),
                vec![
                    col("x"),
                    lit(0_u64),
                    lit(-1_i64),
                    valid_match_row_expr(),
                    col("__mr_classifier_a").or(col("__mr_classifier_b")),
                    lit(true),
                    lit(1_u64),
                ],
            ),
        ] {
            let mut next_id = 0;
            let extracted = extract(expr.clone(), &mut next_id).unwrap();
            assert!(
                extracted.managed_aggregates.is_empty(),
                "non-causal or subset compound navigation must stay deferred: {expr}"
            );
            assert_eq!(extracted.rewritten_expr, expr);
            assert!(extracted.has_deferred_dependent_subexpr);
            assert_eq!(next_id, 0);
        }
    }
}

#[cfg(test)]
mod helpers_tests {
    use datafusion::logical_expr::col;

    use super::*;

    #[test]
    fn strip_internal_match_ordering_only_drops_sole_sequence_key_or_path_id() {
        let seq_asc = SortExpr::new(
            col(MatchMetadataColumn::MatchSequenceNumber.as_ref()),
            true,
            false,
        );
        let path_asc =
            SortExpr::new(col(MatchMetadataColumn::PathId.as_ref()), true, false);
        let x_desc = SortExpr::new(col("x"), false, true);

        assert!(strip_internal_match_ordering(std::slice::from_ref(&seq_asc)).is_empty());
        assert_eq!(
            strip_internal_match_ordering(&[seq_asc.clone(), x_desc.clone()]),
            vec![seq_asc, x_desc.clone()]
        );
        assert_eq!(
            strip_internal_match_ordering(&[path_asc, x_desc.clone()]),
            vec![x_desc]
        );
    }
}

#[cfg(test)]
mod aggregate_backend_set_tests {
    use super::{ManagedAggregateBackend, ManagedAggregateBackendSet};

    #[test]
    fn aggregate_backend_sets_keep_empty_register_and_accumulator_policies() {
        use ManagedAggregateBackend::{Accumulator, Registers};
        use ManagedAggregateBackendSet as Set;
        for (backends, expected, flags) in [
            (vec![], Set::Empty, (false, true, false)),
            (vec![Registers], Set::RegistersOnly, (true, true, false)),
            (vec![Accumulator], Set::HasAccumulator, (false, false, true)),
            (
                vec![Registers, Accumulator],
                Set::HasAccumulator,
                (false, false, true),
            ),
        ] {
            let actual = Set::from_backends(backends);
            assert_eq!(actual, expected);
            assert_eq!(
                (
                    actual.is_registers_only(),
                    actual.supports_lifted_state(),
                    actual.requires_accumulator_state()
                ),
                flags
            );
        }
    }
}
