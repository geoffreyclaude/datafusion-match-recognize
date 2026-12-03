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

//! Projection pushdown for `MATCH_RECOGNIZE`.
//!
//! This rule removes unused columns from `MATCH_RECOGNIZE` output. It runs after
//! DataFusion's built-in `OptimizeProjections` rule, which has already optimized
//! all nodes except extension nodes.
//!
//! The rule is specific to the current `Projection -> MatchRecognize` rewrite path.

use std::sync::Arc;

use datafusion::common::Result;
use datafusion::common::tree_node::Transformed;
use datafusion::logical_expr::{Extension, Limit, LogicalPlan, Projection};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};

use crate::planning::logical::MatchRecognize;

/// Removes unused output columns from `MATCH_RECOGNIZE` nodes.
///
/// This rule runs after DataFusion's built-in OptimizeProjections and handles
/// the special column remapping logic required by MATCH_RECOGNIZE nodes.
#[derive(Default, Debug)]
pub struct MatchRecognizeProjectionPushdown {}

impl MatchRecognizeProjectionPushdown {
    pub fn new() -> Self {
        Self {}
    }
}

impl OptimizerRule for MatchRecognizeProjectionPushdown {
    fn name(&self) -> &str {
        "match_recognize_projection_pushdown"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        // Handle a Projection directly above MatchRecognize, or separated only
        // by transparent Limit nodes (which DataFusion's `PushDownLimit` pushes
        // beneath Projection). At this point DataFusion has collected the
        // ancestors' column requirements in that projection, and Limit preserves
        // the exact child schema without referencing any input columns.
        //
        // Other operator arrangements, such as WindowAggr -> MR or Aggregate ->
        // MR, may still have ancestors that need additional columns.
        if let LogicalPlan::Projection(proj) = &plan {
            let mut limits = Vec::new();
            let mut cursor = proj.input.as_ref();
            while let LogicalPlan::Limit(limit) = cursor {
                limits.push(limit);
                cursor = limit.input.as_ref();
            }
            let LogicalPlan::Extension(ext) = cursor else {
                return Ok(Transformed::no(plan));
            };
            let Some(mr) = ext.node.as_any().downcast_ref::<MatchRecognize>() else {
                return Ok(Transformed::no(plan));
            };
            log::debug!(
                target: "datafusion_match_recognize::optimizer",
                event = "projection_pushdown";
                "optimizing Projection over semantic MATCH_RECOGNIZE node"
            );
            return optimize_projection_over_match_recognize(proj, &limits, mr);
        }

        Ok(Transformed::no(plan))
    }
}

/// Push a projection's unused columns into `MatchRecognize` output.
///
/// DataFusion's `OptimizeProjections` rule may add a projection above
/// `MatchRecognize` to remove unused columns, and `PushDownLimit` may place
/// `Limit` nodes between them. This function applies the same selection
/// directly to the validated output description while preserving intervening
/// `Limit` nodes intact.
///
/// The outer projection still owns expression evaluation and output order
/// after unused matcher fields are removed.
fn optimize_projection_over_match_recognize(
    proj: &Projection,
    limits: &[&Limit],
    match_recognize: &MatchRecognize,
) -> Result<Transformed<LogicalPlan>> {
    let Some(optimized_output) =
        match_recognize.pruned_output_for_projection_exprs(&proj.expr)
    else {
        return Ok(Transformed::no(LogicalPlan::Projection(proj.clone())));
    };

    let optimized_mr = match_recognize.rebuild_with_output(optimized_output)?;

    let mut child = Arc::new(LogicalPlan::Extension(Extension {
        node: Arc::new(optimized_mr),
    }));
    for &limit in limits.iter().rev() {
        let mut rebuilt = limit.clone();
        rebuilt.input = child;
        child = Arc::new(LogicalPlan::Limit(rebuilt));
    }

    let optimized_plan = LogicalPlan::Projection(Projection::try_new_with_schema(
        proj.expr.clone(),
        child,
        Arc::clone(&proj.schema),
    )?);

    Ok(Transformed::yes(optimized_plan))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::core::{
        AfterMatchSkip, MatchMetadataColumn, MatchRecognizeOutputSpec, Pattern,
        RowsPerMatch, Symbol, SymbolEvalMode, classifier_bits_col_name,
    };
    use crate::planning::logical::{
        LogicalMatchOutput, LogicalMatchProgramInput, LogicalSymbolInput, MatchRecognize,
    };
    use datafusion::common::Result;
    use datafusion::logical_expr::{
        Extension, LogicalPlan, LogicalPlanBuilder, col, lit,
    };

    use super::optimize_projection_over_match_recognize;

    #[test]
    fn projection_pushdown_preserves_qualified_column_and_cast_schema() -> Result<()> {
        use crate::core::symbol_col_name;
        use datafusion::arrow::datatypes::DataType;
        use datafusion::common::TableReference;
        use datafusion::logical_expr::{Projection, cast};
        use datafusion::optimizer::{OptimizerContext, OptimizerRule};

        use super::MatchRecognizeProjectionPushdown;

        let input = LogicalPlanBuilder::empty(false)
            .project(vec![
                lit(1_i32).alias("seq"),
                lit(true).alias(symbol_col_name("A")),
            ])?
            .alias("t")?
            .build()?;
        let mr = MatchRecognize::try_new(
            input,
            LogicalMatchProgramInput {
                partition_by: vec![col("t.seq")],
                order_by: vec![],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern: Pattern::Symbol(Symbol::Named("A".into())),
                symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
                match_aware: None,
                output: LogicalMatchOutput::rows(
                    RowsPerMatch::OneRow,
                    MatchRecognizeOutputSpec::new(
                        vec![0],
                        vec![MatchMetadataColumn::MatchNumber],
                        vec![],
                    ),
                ),
                symbol_relationships: Default::default(),
            },
        )?;
        assert_eq!(mr.schema().fields().len(), 2);
        let projection = Projection::try_new(
            vec![col("t.seq"), cast(col("t.seq"), DataType::Int64)],
            Arc::new(LogicalPlan::Extension(Extension { node: Arc::new(mr) })),
        )?;
        let schema = Arc::clone(&projection.schema);
        assert_eq!(
            schema.qualified_field(0).0,
            Some(&TableReference::bare("t"))
        );
        assert_eq!(schema.field(0).name(), "seq");
        assert!(schema.qualified_field(1).0.is_none());
        assert_eq!(schema.field(1).name(), "t.seq");

        let optimized = MatchRecognizeProjectionPushdown::new().rewrite(
            LogicalPlan::Projection(projection),
            &OptimizerContext::new(),
        )?;
        assert!(optimized.transformed);
        let LogicalPlan::Projection(projection) = optimized.data else {
            panic!("expected optimized projection");
        };
        assert_eq!(projection.schema, schema);
        assert_eq!(projection.input.schema().fields().len(), 1);
        assert_eq!(
            projection.input.schema().qualified_field(0),
            schema.qualified_field(0)
        );
        Ok(())
    }

    #[test]
    fn projection_pushdown_preserves_static_defines_on_rebuild() -> Result<()> {
        assert_rebuild_preserves_symbols(
            LogicalSymbolInput::static_("A", lit(true)),
            false,
        )?;
        Ok(())
    }

    #[test]
    fn projection_pruning_preserves_a_scalar_subquery_outer_dependency() -> Result<()> {
        use datafusion::arrow::datatypes::DataType;
        use datafusion::common::Column;
        use datafusion::logical_expr::expr_fn::{out_ref_col, scalar_subquery};

        let input = LogicalPlanBuilder::empty(false)
            .project(vec![lit(true).alias(crate::core::symbol_col_name("A"))])?
            .build()?;
        let mr = match_recognize_with_symbols(
            input,
            vec![LogicalSymbolInput::static_("A", lit(true))],
        )?;
        let outer = Column::from_name("__mr_match_number");
        assert!(mr.schema().maybe_index_of_column(&outer).is_some());
        let subquery = Arc::new(
            LogicalPlanBuilder::empty(true)
                .project(vec![lit(1_i64).alias("probe")])?
                .filter(col("probe").gt(out_ref_col(DataType::Int64, outer.clone())))?
                .build()?,
        );
        let plan = LogicalPlanBuilder::from(LogicalPlan::Extension(Extension {
            node: Arc::new(mr.clone()),
        }))
        .project(vec![scalar_subquery(subquery).alias("value")])?
        .build()?;
        let LogicalPlan::Projection(projection) = plan else {
            unreachable!()
        };
        let optimized =
            optimize_projection_over_match_recognize(&projection, &[], &mr)?.data;
        let LogicalPlan::Projection(projection) = optimized else {
            unreachable!()
        };
        assert_eq!(projection.input.schema().fields().len(), 1);
        assert!(
            projection
                .input
                .schema()
                .maybe_index_of_column(&outer)
                .is_some()
        );
        Ok(())
    }

    #[test]
    fn projection_pushdown_preserves_hybrid_defines_on_rebuild() -> Result<()> {
        let optimized = assert_rebuild_preserves_symbols(
            LogicalSymbolInput::hybrid(
                "A",
                col(classifier_bits_col_name("A")),
                lit(true),
            ),
            true,
        )?;
        assert_eq!(
            optimized.program().symbols()[0].predicate().mode(),
            SymbolEvalMode::Hybrid
        );
        Ok(())
    }

    #[test]
    fn projection_pushdown_looks_through_limit_nodes() -> Result<()> {
        use datafusion::optimizer::{OptimizerContext, OptimizerRule};

        use super::MatchRecognizeProjectionPushdown;

        let input = LogicalPlanBuilder::empty(false)
            .project(vec![lit(true).alias(crate::core::symbol_col_name("A"))])?
            .build()?;
        let mr = match_recognize_with_symbols(
            input,
            vec![LogicalSymbolInput::static_("A", lit(true))],
        )?;
        assert_eq!(mr.schema().fields().len(), 2);
        // Simulate `PushDownLimit` rewriting `Limit -> Projection -> MR` into
        // `Projection -> Limit -> MR`.
        let plan = LogicalPlanBuilder::from(LogicalPlan::Extension(Extension {
            node: Arc::new(mr),
        }))
        .limit(1, Some(5))?
        .project(vec![col("__mr_match_number")])?
        .build()?;
        let optimized = MatchRecognizeProjectionPushdown::new()
            .rewrite(plan, &OptimizerContext::new())?;
        assert!(optimized.transformed);
        let LogicalPlan::Projection(proj) = optimized.data else {
            panic!("expected projection plan");
        };
        let LogicalPlan::Limit(limit) = proj.input.as_ref() else {
            panic!("expected intervening Limit node to remain intact");
        };
        let LogicalPlan::Extension(ext) = limit.input.as_ref() else {
            panic!("expected MatchRecognize under Limit");
        };
        assert_eq!(ext.node.schema().fields().len(), 1);
        assert_eq!(limit.input.schema().fields().len(), 1);
        Ok(())
    }

    fn assert_rebuild_preserves_symbols(
        symbol: LogicalSymbolInput,
        requires_match_aware: bool,
    ) -> Result<MatchRecognize> {
        let input = LogicalPlanBuilder::empty(false)
            .project(vec![lit(true).alias(crate::core::symbol_col_name("A"))])?
            .build()?;
        let mr = match_recognize_with_symbols(input, vec![symbol])?;
        let (transformed, optimized) = optimize_match_number_projection(&mr)?;
        assert!(transformed);
        assert_eq!(optimized.program().symbols(), mr.program().symbols());
        assert_eq!(
            optimized.program().requires_match_aware_defines(),
            requires_match_aware
        );
        assert_eq!(optimized.schema().fields().len(), 1);
        Ok(optimized)
    }

    pub(super) fn match_recognize_with_symbols(
        input: LogicalPlan,
        symbols: Vec<LogicalSymbolInput>,
    ) -> Result<MatchRecognize> {
        let output_spec = MatchRecognizeOutputSpec::new(
            vec![],
            vec![
                MatchMetadataColumn::MatchNumber,
                MatchMetadataColumn::MatchSequenceNumber,
            ],
            vec![],
        );
        MatchRecognize::try_new(
            input,
            LogicalMatchProgramInput {
                partition_by: vec![],
                order_by: vec![],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern: Pattern::Symbol(Symbol::Named("A".to_string())),
                symbols,
                match_aware: None,
                output: LogicalMatchOutput::rows(RowsPerMatch::OneRow, output_spec),
                symbol_relationships: Default::default(),
            },
        )
    }

    pub(super) fn optimize_match_number_projection(
        mr: &MatchRecognize,
    ) -> Result<(bool, MatchRecognize)> {
        let plan = LogicalPlanBuilder::from(LogicalPlan::Extension(Extension {
            node: Arc::new(mr.clone()),
        }))
        .project(vec![col("__mr_match_number")])?
        .build()?;

        let LogicalPlan::Projection(proj) = plan else {
            panic!("expected projection plan");
        };
        let transformed = optimize_projection_over_match_recognize(&proj, &[], mr)?;

        let LogicalPlan::Projection(optimized_proj) = transformed.data else {
            panic!("expected optimized projection");
        };
        let LogicalPlan::Extension(ext) = optimized_proj.input.as_ref() else {
            panic!("expected optimized projection input to be extension");
        };
        let optimized_mr = ext
            .node
            .as_any()
            .downcast_ref::<MatchRecognize>()
            .expect("expected MatchRecognize extension node");
        Ok((transformed.transformed, optimized_mr.clone()))
    }
}
