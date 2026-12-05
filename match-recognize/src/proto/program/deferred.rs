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

//! Wire codec for [`DeferredEvaluatorFactory`].

use std::sync::Arc;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::{DataFusionError, Result, plan_datafusion_err};
use datafusion::physical_expr::aggregate::LoweredAggregate;
use serde::{Deserialize, Serialize};

use super::decode_symbol_id;
use super::output::WireMatchMetadataColumn;
use crate::core::NavigationOffset;
use crate::execution::deferred::{
    DeferredAggregateOperation, DeferredEvaluatorFactory, DeferredMetadataColumnOwner,
    DeferredSchemaColumnPlan, DeferredSymbolPredicateProgram,
    normalize_deferred_aggregate_ordering,
};
use crate::nfa::CompiledAutomaton;
use crate::proto::{
    AggregateRef, DecodeTables, EncodeTables, ExprRef, SortExprRef, serde_proto,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum WireDeferredMetadataOwner {
    Metadata(WireMatchMetadataColumn),
    Classifier(usize),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireDeferredSchemaColumnPlan {
    #[serde(with = "serde_proto")]
    schema: SchemaRef,
    input_ordinals: Vec<usize>,
    metadata: Vec<(usize, WireDeferredMetadataOwner)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireDeferredAggregateOperation {
    aggregate: AggregateRef,
    filter: Option<ExprRef>,
    order_bys: Vec<SortExprRef>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireDeferredSymbolPredicate {
    operation_indices: Vec<usize>,
    extra_ordinals: Vec<usize>,
    #[serde(with = "serde_proto")]
    predicate_schema: SchemaRef,
    max_lookahead_rows: u64,
    predicate: Option<ExprRef>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WireDeferredEvaluatorFactory {
    history: WireDeferredSchemaColumnPlan,
    operations: Vec<WireDeferredAggregateOperation>,
    predicates: Vec<Option<WireDeferredSymbolPredicate>>,
}

pub(super) fn encode_deferred_factory(
    factory: &DeferredEvaluatorFactory,
    tables: &mut EncodeTables<'_>,
) -> Result<WireDeferredEvaluatorFactory> {
    let DeferredSchemaColumnPlan {
        schema,
        input_ordinals,
        metadata,
    } = factory.history();
    let history = WireDeferredSchemaColumnPlan {
        schema: Arc::clone(schema),
        input_ordinals: input_ordinals.clone(),
        metadata: metadata
            .iter()
            .map(|&(schema_index, owner)| {
                let wire_owner = match owner {
                    DeferredMetadataColumnOwner::Metadata(col) => {
                        WireDeferredMetadataOwner::Metadata(col.into())
                    }
                    DeferredMetadataColumnOwner::Classifier(sym) => {
                        WireDeferredMetadataOwner::Classifier(sym.index())
                    }
                };
                (schema_index, wire_owner)
            })
            .collect(),
    };
    let operations = factory
        .operations()
        .map(|op| {
            let LoweredAggregate {
                aggregate,
                filter,
                order_bys,
            } = &op.lowered;
            Ok(WireDeferredAggregateOperation {
                aggregate: tables.push_aggregate(aggregate)?,
                filter: filter.as_ref().map(|f| tables.push_expr(f)).transpose()?,
                order_bys: tables.push_sort_exprs(order_bys)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let predicates = factory
        .predicates()
        .iter()
        .map(|slot| {
            slot.as_ref()
                .map(
                    |DeferredSymbolPredicateProgram {
                         operation_indices,
                         extra_ordinals,
                         predicate_schema,
                         max_lookahead_rows,
                         // Recomputed by `BoundHistoryProgram::bind` on decode.
                         save_history_inputs: _,
                         predicate,
                     }| {
                        Ok::<_, DataFusionError>(WireDeferredSymbolPredicate {
                            operation_indices: operation_indices.clone(),
                            extra_ordinals: extra_ordinals.clone(),
                            predicate_schema: Arc::clone(predicate_schema),
                            max_lookahead_rows: max_lookahead_rows.as_u64(),
                            predicate: predicate
                                .as_ref()
                                .map(|expr| tables.push_expr(expr))
                                .transpose()?,
                        })
                    },
                )
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(WireDeferredEvaluatorFactory {
        history,
        operations,
        predicates,
    })
}

pub(super) fn decode_deferred_factory(
    wire: WireDeferredEvaluatorFactory,
    automaton: &CompiledAutomaton,
    tables: &DecodeTables<'_>,
) -> Result<DeferredEvaluatorFactory> {
    let num_symbols = automaton.num_symbols();
    let history_schema = wire.history.schema;
    let metadata: Arc<[(usize, DeferredMetadataColumnOwner)]> = wire
        .history
        .metadata
        .into_iter()
        .map(|(schema_index, owner)| {
            let owner = match owner {
                WireDeferredMetadataOwner::Metadata(col) => {
                    DeferredMetadataColumnOwner::Metadata(col.into())
                }
                WireDeferredMetadataOwner::Classifier(idx) => {
                    DeferredMetadataColumnOwner::Classifier(decode_symbol_id(
                        idx,
                        num_symbols,
                        "DeferredMetadataOwner.classifier",
                    )?)
                }
            };
            Ok((schema_index, owner))
        })
        .collect::<Result<Vec<_>>>()?
        .into();
    let history = DeferredSchemaColumnPlan {
        schema: Arc::clone(&history_schema),
        input_ordinals: wire.history.input_ordinals,
        metadata,
    };

    let operations = wire
        .operations
        .into_iter()
        .map(|op| {
            let aggregate = normalize_deferred_aggregate_ordering(tables.aggregate(
                op.aggregate,
                &history_schema,
                "DeferredAggregateOperation.aggregate",
            )?)?;
            let filter = op
                .filter
                .map(|id| {
                    tables.expr(
                        id,
                        history_schema.as_ref(),
                        "DeferredAggregateOperation.filter",
                    )
                })
                .transpose()?;
            let order_bys = tables.sort_exprs(
                &op.order_bys,
                history_schema.as_ref(),
                "DeferredAggregateOperation.order_bys",
            )?;
            Ok(DeferredAggregateOperation::new(LoweredAggregate {
                aggregate,
                filter,
                order_bys,
            }))
        })
        .collect::<Result<Vec<_>>>()?;

    let predicates = wire
        .predicates
        .into_iter()
        .map(|slot| {
            slot.map(|p| {
                let predicate_schema = p.predicate_schema;
                let max_lookahead_rows = NavigationOffset::try_from_u64(
                    p.max_lookahead_rows,
                )
                .ok_or_else(|| {
                    plan_datafusion_err!(
                        "DeferredSymbolPredicate.max_lookahead_rows {} exceeds limit",
                        p.max_lookahead_rows
                    )
                })?;
                let predicate = p
                    .predicate
                    .map(|id| {
                        tables.expr(
                            id,
                            predicate_schema.as_ref(),
                            "DeferredSymbolPredicate.predicate",
                        )
                    })
                    .transpose()?;
                Ok::<_, DataFusionError>(DeferredSymbolPredicateProgram {
                    operation_indices: p.operation_indices,
                    extra_ordinals: p.extra_ordinals,
                    predicate_schema,
                    max_lookahead_rows,
                    // Recomputed by `BoundHistoryProgram::bind` inside `from_proto_parts`.
                    save_history_inputs: false,
                    predicate,
                })
            })
            .transpose()
        })
        .collect::<Result<Vec<_>>>()?;

    DeferredEvaluatorFactory::from_proto_parts(
        history,
        operations,
        predicates,
        automaton.id_to_symbol(),
    )
}
