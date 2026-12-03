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

//! Bind match-scoped windows before distribution and sorting are enforced.
use std::borrow::Cow;

use super::*;
use crate::core::{EmptyMatchesMode, MatchMetadataColumn, RowsPerMatch};
use crate::execution::physical::MatchRecognizePatternExec;
use crate::execution::physical::planner::is_match_recognize_logical_node;
use crate::functions::navigation_common::{
    LogicalAnchor, extract_bool_from_exprs, extract_default_from_exprs,
    extract_logical_offset_from_exprs, extract_offset_from_exprs,
    resolve_navigation_default,
};
use datafusion::catalog::Session;
use datafusion::common::{
    DFSchemaRef,
    tree_node::{Transformed, TreeNode},
};
#[cfg(feature = "proto")]
use datafusion::logical_expr::ReversedUDWF;
use datafusion::logical_expr::{
    Expr, Extension, LogicalPlan, UserDefinedLogicalNodeCore, Window,
    physical_planning_context::PhysicalPlanningContext,
};
use datafusion::logical_expr::{Operator, WindowFrameBound, WindowFrameUnits};
use datafusion::physical_expr::expressions::{BinaryExpr, IsNotNullExpr};
use datafusion::physical_expr::expressions::{CastExpr, Literal};
use datafusion::physical_expr::window::{PlainAggregateWindowExpr, StandardWindowExpr};
use datafusion::physical_plan::execution_plan::InputOrderMode;
use datafusion::physical_plan::windows::WindowUDFExpr;
#[cfg(feature = "proto")]
use datafusion::physical_plan::windows::{get_best_fitting_window, get_window_mode};
use datafusion::physical_plan::{
    filter::FilterExec,
    projection::ProjectionExec,
    windows::{BoundedWindowAggExec, WindowAggExec},
};
use datafusion::physical_planner::{PhysicalPlanner, create_window_expr};

type WindowPlanParts<'a> = (&'a [Arc<dyn WindowExpr>], &'a Arc<dyn ExecutionPlan>);

fn windows(plan: &dyn ExecutionPlan) -> Option<WindowPlanParts<'_>> {
    #[cfg(feature = "proto")]
    if let Some(f) = plan.downcast_ref::<FilteredWindowAggExec>() {
        return windows(f.inner().as_ref());
    }
    if let Some(w) = plan.downcast_ref::<BoundedWindowAggExec>() {
        Some((w.window_expr(), w.input()))
    } else {
        plan.downcast_ref::<WindowAggExec>()
            .map(|w| (w.window_expr(), w.input()))
    }
}

fn transparent(plan: &dyn ExecutionPlan) -> bool {
    plan.is::<ProjectionExec>()
        || plan.is::<FilterExec>()
        || plan.is::<StreamingMatchWindowExec>()
}

fn strip_aliases(mut expr: &Expr) -> &Expr {
    while let Expr::Alias(a) = expr {
        expr = a.expr.as_ref();
    }
    expr
}

/// Returns true when any operator between `plan` and the underlying
/// `MatchRecognizePatternExec` benefits from round-robin input repartitioning.
fn has_repartitionable_between(plan: &dyn ExecutionPlan) -> bool {
    if plan.is::<MatchRecognizePatternExec>() {
        return false;
    }
    if plan
        .benefits_from_input_partitioning()
        .first()
        .copied()
        .unwrap_or(false)
    {
        return true;
    }
    plan.children()
        .first()
        .is_some_and(|child| has_repartitionable_between(child.as_ref()))
}

/// Follow only order-preserving paths. Existing general windows form a boundary:
/// their own ordering must stay in place, and their partitions must contain a
/// complete match. Their appended values cannot masquerade as matcher metadata.
pub(super) fn matcher(plan: &dyn ExecutionPlan) -> Option<&MatchRecognizePatternExec> {
    if let Some(m) = plan.downcast_ref::<MatchRecognizePatternExec>() {
        return Some(m);
    }
    if transparent(plan) {
        return matcher(plan.children()[0].as_ref());
    }
    if let Some((exprs, input)) = windows(plan) {
        let child = input.as_ref();
        let m = matcher(child)?;
        if exprs.iter().all(|e| valid_keys(e, child, m).is_some()) {
            return Some(m);
        }
    }
    None
}

fn origin(
    expr: &Arc<dyn PhysicalExpr>,
    plan: &dyn ExecutionPlan,
) -> Option<Arc<dyn PhysicalExpr>> {
    if plan.is::<MatchRecognizePatternExec>() {
        return Some(Arc::clone(expr));
    }
    if !(transparent(plan) || windows(plan).is_some()) {
        return None;
    }
    let child = plan.children()[0].as_ref();
    if let Some(c) = expr.downcast_ref::<Column>() {
        let mapped = if let Some(p) = plan.downcast_ref::<ProjectionExec>() {
            Arc::clone(&p.expr().get(c.index())?.expr)
        } else {
            let idx = if let Some(f) = plan.downcast_ref::<FilterExec>() {
                f.projection()
                    .as_ref()
                    .map_or(Some(c.index()), |p| p.get(c.index()).copied())?
            } else {
                c.index()
            };
            if idx >= child.schema().fields().len() {
                return None;
            }
            Arc::new(Column::new(child.schema().field(idx).name(), idx))
                as Arc<dyn PhysicalExpr>
        };
        origin(&mapped, child)
    } else {
        let children = expr
            .children()
            .iter()
            .map(|e| origin(e, plan))
            .collect::<Option<Vec<_>>>()?;
        Arc::clone(expr).with_new_children(children).ok()
    }
}

fn metadata_index(
    m: &MatchRecognizePatternExec,
    metadata: MatchMetadataColumn,
) -> Option<usize> {
    let spec = m.program().output_spec();
    Some(
        spec.passthrough_input_indices().len()
            + spec
                .metadata_columns()
                .iter()
                .position(|c| *c == metadata)?,
    )
}

fn column_origin(
    expr: &Arc<dyn PhysicalExpr>,
    plan: &dyn ExecutionPlan,
) -> Option<usize> {
    origin(expr, plan)?
        .downcast_ref::<Column>()
        .map(Column::index)
}

fn valid_keys(
    expr: &Arc<dyn WindowExpr>,
    input: &dyn ExecutionPlan,
    m: &MatchRecognizePatternExec,
) -> Option<(Vec<usize>, usize, usize)> {
    let mn = metadata_index(m, MatchMetadataColumn::MatchNumber)?;
    let seq = metadata_index(m, MatchMetadataColumn::MatchSequenceNumber)?;
    let mut expected = m
        .partition_keys()
        .iter()
        .map(|e| {
            let idx = e.downcast_ref::<Column>()?.index();
            m.program()
                .output_spec()
                .passthrough_input_indices()
                .iter()
                .position(|&i| i == idx)
        })
        .collect::<Option<Vec<_>>>()?;
    expected.push(mn);
    expected.sort_unstable();
    let mut actual = Vec::new();
    let mut keys = Vec::new();
    let mut mn_input = None;
    for e in expr.partition_by() {
        if !supports_streaming_compaction(&e.data_type(input.schema().as_ref()).ok()?) {
            return None;
        }
        let idx = e.downcast_ref::<Column>()?.index();
        let origin = column_origin(e, input)?;
        actual.push(origin);
        if origin == mn {
            mn_input = Some(idx);
        } else {
            keys.push(idx);
        }
    }
    actual.sort_unstable();
    if actual != expected {
        return None;
    }
    let [order] = expr.order_by() else {
        return None;
    };
    if order.options.descending
        || order.options.nulls_first
        || column_origin(&order.expr, input)? != seq
    {
        return None;
    }
    let seq_input = order.expr.downcast_ref::<Column>()?.index();
    Some((keys, mn_input?, seq_input))
}

fn rejects_unmatched(
    expr: &Arc<dyn PhysicalExpr>,
    m: &MatchRecognizePatternExec,
) -> bool {
    let spec = m.program().output_spec();
    if let Some(c) = expr.downcast_ref::<Column>() {
        let start =
            spec.passthrough_input_indices().len() + spec.metadata_columns().len();
        return (start..start + spec.classifier_bitset_symbols().len())
            .contains(&c.index());
    }
    if let Some(test) = expr.downcast_ref::<IsNotNullExpr>() {
        return test.arg().downcast_ref::<Column>().is_some_and(|c| {
            Some(c.index()) == metadata_index(m, MatchMetadataColumn::Classifier)
        });
    }
    if let Some(b) = expr.downcast_ref::<BinaryExpr>() {
        return match b.op() {
            Operator::And => {
                rejects_unmatched(b.left(), m) || rejects_unmatched(b.right(), m)
            }
            Operator::Or => {
                rejects_unmatched(b.left(), m) && rejects_unmatched(b.right(), m)
            }
            _ => false,
        };
    }
    expr.downcast_ref::<Literal>()
        .is_some_and(|l| matches!(l.value(), ScalarValue::Boolean(None | Some(false))))
}

/// A physical-planning-only wrapper. Logical optimization and Substrait retain
/// the ordinary Window; its filter remains accessible while binding the stream.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct MatchWindow(Window);

impl PartialOrd for MatchWindow {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        (self == other).then_some(std::cmp::Ordering::Equal)
    }
}

impl UserDefinedLogicalNodeCore for MatchWindow {
    fn name(&self) -> &str {
        "MatchWindow"
    }
    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.0.input]
    }
    fn schema(&self) -> &DFSchemaRef {
        &self.0.schema
    }
    fn expressions(&self) -> Vec<Expr> {
        self.0.window_expr.clone()
    }
    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", LogicalPlan::Window(self.0.clone()).display())
    }
    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        mut inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        Ok(Self(Window::try_new(exprs, Arc::new(inputs.remove(0)))?))
    }
}

fn window_uses_match_number(window: &Window) -> bool {
    window.window_expr.iter().any(|expr| {
        expr.exists(|expr| {
            Ok(matches!(
                expr,
                Expr::Column(c)
                    if c.name == MatchMetadataColumn::MatchNumber.as_ref()
            ))
        })
        .unwrap_or(false)
    })
}

fn subtree_contains_match_recognize(plan: &LogicalPlan) -> Result<bool> {
    plan.exists(|node| {
        Ok(matches!(
            node,
            LogicalPlan::Extension(ext)
                if is_match_recognize_logical_node(ext.node.as_ref())
        ))
    })
}

fn should_wrap_window(window: &Window) -> Result<bool> {
    Ok(window_uses_match_number(window)
        && subtree_contains_match_recognize(&window.input)?)
}

pub(crate) fn wrap(plan: LogicalPlan) -> Result<LogicalPlan> {
    Ok(plan
        .transform_up(|plan| {
            let LogicalPlan::Window(window) = &plan else {
                return Ok(Transformed::no(plan));
            };
            if should_wrap_window(window)? {
                Ok(Transformed::yes(LogicalPlan::Extension(Extension {
                    node: Arc::new(MatchWindow(window.clone())),
                })))
            } else {
                Ok(Transformed::no(plan))
            }
        })?
        .data)
}

pub(crate) fn wrap_cow(plan: Cow<'_, LogicalPlan>) -> Result<Cow<'_, LogicalPlan>> {
    let has_match_window = plan.exists(|node| match node {
        LogicalPlan::Window(window) => should_wrap_window(window),
        _ => Ok(false),
    })?;
    if !has_match_window {
        return Ok(plan);
    }
    Ok(Cow::Owned(wrap(plan.into_owned())?))
}

pub(crate) fn plan(
    window: &MatchWindow,
    input: Arc<dyn ExecutionPlan>,
    planner: &dyn PhysicalPlanner,
    session: &dyn Session,
    context: &PhysicalPlanningContext,
) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = window.0.input.schema();
    let exprs = window
        .0
        .window_expr
        .iter()
        .map(|e| create_window_expr(e, schema, session.execution_props(), context))
        .collect::<Result<Vec<_>>>()?;
    let compile_filter = |logical: &Expr| -> Result<Option<Arc<dyn PhysicalExpr>>> {
        match strip_aliases(logical) {
            Expr::WindowFunction(w) => w
                .params
                .filter
                .as_ref()
                .map(|f| planner.create_physical_expr(f, schema, session, context))
                .transpose(),
            _ => Ok(None),
        }
    };
    let bind = || -> Result<Option<StreamingMatchWindowExec>> {
        let Some(m) = matcher(input.as_ref()) else {
            return Ok(None);
        };
        let Some(first) = exprs.first() else {
            return Ok(None);
        };
        let Some((keys, mn, seq)) = valid_keys(first, input.as_ref(), m) else {
            return Ok(None);
        };
        let unmatched = m.program().rows_per_match()
            == &RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched);
        if unmatched && has_repartitionable_between(input.as_ref()) {
            // `WITH UNMATCHED ROWS` does not expose `(mn, seq)` ordering; an
            // intervening `FilterExec` or `ProjectionExec` could be wrapped in
            // unordered `RoundRobinBatch` + `CoalescePartitionsExec` by
            // `EnforceDistribution`, splitting matches across partitions.
            return Ok(None);
        }
        let mut measures = Vec::with_capacity(exprs.len());
        for (expr, logical) in exprs.iter().zip(&window.0.window_expr) {
            if valid_keys(expr, input.as_ref(), m) != Some((keys.clone(), mn, seq)) {
                return Ok(None);
            }
            let Expr::WindowFunction(w) = strip_aliases(logical) else {
                return Ok(None);
            };
            if w.params.distinct
                || w.params.null_treatment.is_some_and(|n| {
                    n != datafusion::logical_expr::expr::NullTreatment::RespectNulls
                })
            {
                return Ok(None);
            }
            let filter = compile_filter(logical)?;
            let Some(measure) = Measure::bind(expr, input.schema().as_ref(), filter)?
            else {
                return Ok(None);
            };
            if unmatched
                && !measure
                    .mask
                    .as_ref()
                    .and_then(|mask| origin(mask, input.as_ref()))
                    .is_some_and(|mask| rejects_unmatched(&mask, m))
            {
                return Ok(None);
            }
            measures.push(measure);
        }
        // The lookahead tail includes every passthrough column.
        if measures
            .iter()
            .any(|m| matches!(m.op, Operation::ShiftNext { offset, .. } if offset > 0))
            && !input
                .schema()
                .fields()
                .iter()
                .all(|f| supports_streaming_compaction(f.data_type()))
        {
            return Ok(None);
        }
        Ok(Some(StreamingMatchWindowExec::new(
            Arc::clone(&input),
            exprs.clone(),
            measures,
            keys,
            mn,
            seq,
            unmatched,
        )?))
    };
    if let Some(plan) = bind()? {
        return Ok(Arc::new(plan));
    }
    let can_repartition = session.config_options().execution.target_partitions > 1
        && session.config_options().optimizer.repartition_windows;
    #[cfg(feature = "proto")]
    let has_filter = window.0.window_expr.iter().any(|logical| {
        matches!(strip_aliases(logical), Expr::WindowFunction(w) if w.params.filter.is_some())
    });
    #[cfg(feature = "proto")]
    if has_filter {
        let filters = window
            .0
            .window_expr
            .iter()
            .map(compile_filter)
            .collect::<Result<Vec<_>>>()?;
        let ignore_nulls = window
            .0
            .window_expr
            .iter()
            .map(|logical| {
                matches!(
                    strip_aliases(logical),
                    Expr::WindowFunction(w)
                        if w.params.null_treatment
                            == Some(datafusion::logical_expr::expr::NullTreatment::IgnoreNulls)
                )
            })
            .collect::<Vec<_>>();
        // `FilteredWindowAggExec` hides the wrapped window from DataFusion's
        // `EnforceDistribution`/`EnforceSorting` `get_best_fitting_window`
        // pass, so select the fitting `InputOrderMode` (and any order reversal)
        // before wrapping to keep `proto` vs non-`proto` streaming parity.
        //
        // Skip `get_best_fitting_window` reversal when any `StandardWindowExpr`
        // would flip its private `WindowUDFExpr.is_reversed` flag, because
        // DataFusion `56.0.0` exposes no way to inspect or restore that flag
        // across protobuf serialization.
        let partition_keys = if can_repartition {
            exprs
                .iter()
                .map(|e| e.partition_by())
                .min_by_key(|keys| keys.len())
                .unwrap_or(&[])
        } else {
            &[]
        };
        let would_reverse = match exprs.first() {
            Some(first) => {
                get_window_mode(first.partition_by(), first.order_by(), &input)?
                    .is_some_and(|(should_reverse, _)| should_reverse)
            }
            None => false,
        };
        let has_reversing_standard = would_reverse
            && exprs.iter().any(|e| {
                e.as_any()
                    .downcast_ref::<StandardWindowExpr>()
                    .is_some_and(|s| {
                        s.get_standard_func_expr()
                            .as_any()
                            .downcast_ref::<WindowUDFExpr>()
                            .is_none_or(|udf| {
                                !matches!(
                                    udf.fun().reverse_expr(),
                                    ReversedUDWF::Identical
                                )
                            })
                    })
            });
        let best = if has_reversing_standard {
            None
        } else {
            get_best_fitting_window(&exprs, &input, partition_keys, None)?
        };
        let inner = match best {
            Some(best) => best,
            None if exprs.iter().all(|e| e.uses_bounded_memory()) => {
                Arc::new(BoundedWindowAggExec::try_new(
                    exprs,
                    input,
                    InputOrderMode::Sorted,
                    can_repartition,
                )?)
            }
            None => Arc::new(WindowAggExec::try_new(exprs, input, can_repartition)?),
        };
        return Ok(Arc::new(FilteredWindowAggExec::new(
            inner,
            filters,
            ignore_nulls,
        )));
    }
    if exprs.iter().all(|e| e.uses_bounded_memory()) {
        Ok(Arc::new(BoundedWindowAggExec::try_new(
            exprs,
            input,
            InputOrderMode::Sorted,
            can_repartition,
        )?))
    } else {
        Ok(Arc::new(WindowAggExec::try_new(
            exprs,
            input,
            can_repartition,
        )?))
    }
}

impl Measure {
    pub(crate) fn bind(
        expr: &Arc<dyn WindowExpr>,
        schema: &Schema,
        filter: Option<Arc<dyn PhysicalExpr>>,
    ) -> Result<Option<Self>> {
        let frame = expr.get_window_frame();
        if frame.units != WindowFrameUnits::Rows
            || !matches!(&frame.start_bound, WindowFrameBound::Preceding(v) if v.is_null())
        {
            return Ok(None);
        }
        let frame_following = match &frame.end_bound {
            WindowFrameBound::CurrentRow => Some(0usize),
            WindowFrameBound::Following(v) if !v.is_null() => {
                v.cast_to(&DataType::UInt64).ok().and_then(|s| match s {
                    ScalarValue::UInt64(Some(n)) => usize::try_from(n).ok(),
                    _ => None,
                })
            }
            _ => None,
        };
        let Some(frame_following) = frame_following else {
            return Ok(None);
        };
        let args = expr.expressions();
        let Some(value) = args.first() else {
            return Ok(None);
        };
        // Keep evaluation timing unchanged: arbitrary expressions belong in a
        // child projection. The only inline casts admitted here are infallible
        // numeric widening introduced by aggregate coercion.
        let direct = value.is::<Column>() || value.is::<Literal>();
        let widening = value.downcast_ref::<CastExpr>().is_some_and(|cast| {
            cast.expr().is::<Column>()
                && matches!(
                    (cast.expr().data_type(schema).ok(), cast.cast_type()),
                    (Some(DataType::Int32), DataType::Int64 | DataType::Float64)
                        | (Some(DataType::Int64 | DataType::Float32), DataType::Float64)
                )
        });
        if !direct && !widening {
            return Ok(None);
        }
        let output = expr.field()?.data_type().clone();
        let (op, mask, default_value) =
            if let Some(a) = expr.as_any().downcast_ref::<PlainAggregateWindowExpr>() {
                if frame_following != 0 {
                    return Ok(None);
                }
                let agg = a.get_aggregate_expr();
                if agg.is_distinct()
                    || agg.ignore_nulls()
                    || !agg.order_bys().is_empty()
                    || args.len() != 1
                {
                    return Ok(None);
                }
                // Compare registered implementations, not user-replaceable names.
                use datafusion::functions_aggregate::{
                    average, count, first_last, min_max, sum,
                };
                let fun = agg.fun();
                let op = if fun == count::count_udaf().as_ref() {
                    Operation::Count
                } else if fun == sum::sum_udaf().as_ref() {
                    Operation::Sum
                } else if fun == average::avg_udaf().as_ref() {
                    Operation::Avg
                } else if fun == min_max::min_udaf().as_ref() {
                    Operation::Min
                } else if fun == min_max::max_udaf().as_ref() {
                    Operation::Max
                } else if fun == first_last::first_value_udaf().as_ref() {
                    Operation::First(0)
                } else if fun == first_last::last_value_udaf().as_ref() {
                    Operation::Last(0)
                } else {
                    return Ok(None);
                };
                (op, filter, None)
            } else if let Some(s) = expr.as_any().downcast_ref::<StandardWindowExpr>() {
                if filter.is_some() {
                    return Ok(None);
                }
                let Some(udf) = s
                    .get_standard_func_expr()
                    .as_any()
                    .downcast_ref::<WindowUDFExpr>()
                else {
                    return Ok(None);
                };
                use crate::functions::udwf::{
                    mr_first_udwf, mr_last_udwf, mr_next_udwf, mr_prev_udwf,
                };
                use datafusion::functions_window::nth_value::{
                    first_value_udwf, last_value_udwf,
                };
                let fun = udf.fun();
                let is_prev = fun == &mr_prev_udwf();
                let is_next = fun == &mr_next_udwf();
                if is_prev || is_next {
                    let (mask, anchor) = match args.len() {
                        3 => (None, None),
                        4 => (Some(Arc::clone(&args[3])), Some(LogicalAnchor::Last(0))),
                        6 => {
                            let Ok(is_first) = extract_bool_from_exprs(&args, 3) else {
                                return Ok(None);
                            };
                            let Some(lo) = streaming_logical_offset(&args, 4, is_first)
                            else {
                                return Ok(None);
                            };
                            let anchor = if is_first {
                                LogicalAnchor::First(lo)
                            } else {
                                LogicalAnchor::Last(lo)
                            };
                            (Some(Arc::clone(&args[5])), Some(anchor))
                        }
                        _ => return Ok(None),
                    };
                    let Ok(offset) = extract_offset_from_exprs(&args, 1) else {
                        return Ok(None);
                    };
                    if offset > MAX_STREAMING_SHIFT_OFFSET {
                        return Ok(None);
                    }
                    if is_prev && frame_following != 0 {
                        return Ok(None);
                    }
                    if is_next && frame_following < offset {
                        return Ok(None);
                    }
                    let Ok(raw_default) = extract_default_from_exprs(&args, 2) else {
                        return Ok(None);
                    };
                    // Resolve the default now; if casting would fail at runtime,
                    // decline admission so WindowAggExec preserves exact error timing
                    // on empty vs non-empty inputs.
                    let Some(default_value) =
                        resolve_navigation_default(&raw_default, &output).ok()
                    else {
                        return Ok(None);
                    };
                    let op = if is_prev {
                        Operation::ShiftPrev { anchor, offset }
                    } else {
                        Operation::ShiftNext { anchor, offset }
                    };
                    (op, mask, Some(default_value))
                } else {
                    if frame_following != 0 {
                        return Ok(None);
                    }
                    let builtin_first = fun == &first_value_udwf();
                    let builtin_last = fun == &last_value_udwf();
                    let first = fun == &mr_first_udwf() || builtin_first;
                    if (!first && fun != &mr_last_udwf() && !builtin_last)
                        || ((builtin_first || builtin_last) && args.len() != 1)
                    {
                        return Ok(None);
                    }
                    let offset = if args.len() == 3 {
                        let Some(n) = streaming_logical_offset(&args, 1, first) else {
                            return Ok(None);
                        };
                        n
                    } else {
                        0
                    };
                    if !(1..=3).contains(&args.len()) {
                        return Ok(None);
                    }
                    (
                        if first {
                            Operation::First(offset)
                        } else {
                            Operation::Last(offset)
                        },
                        (args.len() > 1).then(|| Arc::clone(args.last().unwrap())),
                        None,
                    )
                }
            } else {
                return Ok(None);
            };
        if mask.as_ref().is_some_and(|m| !simple_mask(m)) {
            return Ok(None);
        }
        let input = value.data_type(schema)?;
        let supported = match op {
            Operation::Count => true,
            Operation::First(_)
            | Operation::Last(_)
            | Operation::ShiftPrev { .. }
            | Operation::ShiftNext { .. } => {
                supports_streaming_compaction(&input)
                    && supports_streaming_compaction(&output)
            }
            Operation::Avg => matches!(
                input,
                DataType::Int32
                    | DataType::Int64
                    | DataType::Float32
                    | DataType::Float64
                    | DataType::Decimal128(1..=25, _)
            ),
            Operation::Sum => matches!(
                input,
                DataType::Int32
                    | DataType::Int64
                    | DataType::Float64
                    | DataType::Decimal128(_, _)
            ),
            Operation::Min | Operation::Max => {
                input == output
                    && matches!(
                        input,
                        DataType::Boolean
                            | DataType::Int8
                            | DataType::Int16
                            | DataType::Int32
                            | DataType::Int64
                            | DataType::UInt8
                            | DataType::UInt16
                            | DataType::UInt32
                            | DataType::UInt64
                            | DataType::Float32
                            | DataType::Float64
                            | DataType::Decimal128(_, _)
                            | DataType::Date32
                            | DataType::Date64
                            | DataType::Time32(_)
                            | DataType::Time64(_)
                            | DataType::Timestamp(_, _)
                            | DataType::Duration(_)
                            | DataType::Utf8
                            | DataType::LargeUtf8
                            | DataType::Utf8View
                    )
            }
        };
        if !supported
            || mask
                .as_ref()
                .is_some_and(|m| m.data_type(schema).ok() != Some(DataType::Boolean))
        {
            return Ok(None);
        }
        Ok(Some(Self {
            op,
            value: Arc::clone(value),
            mask,
            output,
            default_value,
        }))
    }
}

/// Strict logical offset admission for `FIRST`/`LAST` and anchored shifts.
pub(super) fn streaming_logical_offset(
    args: &[Arc<dyn PhysicalExpr>],
    idx: usize,
    is_first: bool,
) -> Option<usize> {
    let offset = extract_logical_offset_from_exprs(args, idx).ok()?;
    (offset != usize::MAX && (is_first || offset <= MAX_STREAMING_SHIFT_OFFSET))
        .then_some(offset)
}

/// Do not move fallible or volatile FILTER evaluation across batch boundaries.
fn simple_mask(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.is::<Column>()
        || expr.is::<Literal>()
        || expr
            .downcast_ref::<IsNotNullExpr>()
            .is_some_and(|e| e.arg().is::<Column>())
        || expr.downcast_ref::<BinaryExpr>().is_some_and(|e| {
            if matches!(e.op(), Operator::And | Operator::Or) {
                return simple_mask(e.left()) && simple_mask(e.right());
            }
            // Unqualified FIRST/LAST also mask out navigation buffer rows.
            matches!(e.op(), Operator::GtEq | Operator::LtEq)
                && e.left().downcast_ref::<Column>().is_some_and(|column| {
                    column.name() == MatchMetadataColumn::MatchSequenceNumber.as_ref()
                })
                && e.right().downcast_ref::<Literal>().is_some_and(|literal| {
                    matches!(literal.value(), ScalarValue::Int64(_))
                })
        })
}
