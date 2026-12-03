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

//! Wire codecs for packed static classification and
//! [`ClassifiedPartitionFilter`].

use std::sync::Arc;

use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::common::{Result, plan_datafusion_err};
use datafusion::physical_plan::proto::{ExecutionPlanDecodeCtx, ExecutionPlanEncodeCtx};
use datafusion_hash_grouped_order::PartitionMaskExtractor;
use datafusion_hash_grouped_order::proto::{
    EncodedPartitionMaskExtractor, ExtensionPartitionMaskExtractorFromProto,
    extension_partition_mask_extractor,
};
use serde::{Deserialize, Serialize};

use crate::core::SymbolId;
use crate::execution::classification::{
    ClassifiedPartitionFilter, ClassifiedPredicate, ColumnPredicate, DemandedPredicate,
    MatchAwareClassification, Neighbor, OffsetExpression, StaticAtom,
    StaticClassification, StaticFormula, StaticRule,
};
use crate::proto::{DecodeTables, EncodeTables, ExprRef, serde_proto};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireOffsetExpression {
    predicate: ExprRef,
    inputs: Vec<Neighbor>,
    #[serde(with = "serde_proto")]
    schema: SchemaRef,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum WireStaticRule {
    Atom(StaticAtom),
    ColumnFormula(usize, ColumnPredicate),
    Formula(StaticFormula),
    Expr(WireOffsetExpression),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireStaticClassification {
    rules: Vec<(u64, WireStaticRule)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireDemandedPredicate {
    classifier: WireStaticClassification,
    symbol_index: usize,
    output: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WireMatchAwareClassification {
    demanded: Vec<WireDemandedPredicate>,
    offsets_only_demanded: bool,
    classifier: WireStaticClassification,
    predicates: Vec<ClassifiedPredicate>,
    eager: u64,
    lane_column: Option<usize>,
    required: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireClassifiedPartitionFilter {
    classifier: WireStaticClassification,
    required: u64,
    alternatives: u64,
}

fn encode_static_rule(
    rule: &StaticRule,
    tables: &mut EncodeTables<'_>,
) -> Result<WireStaticRule> {
    Ok(match rule {
        StaticRule::Constant(v) => WireStaticRule::Atom(StaticAtom::Constant(*v)),
        StaticRule::Literal(c, op, lit) => {
            WireStaticRule::Atom(StaticAtom::Literal(*c, *op, lit.clone()))
        }
        StaticRule::NeighborLiteral(n, op, lit) => {
            WireStaticRule::Atom(StaticAtom::NeighborLiteral(n.clone(), *op, lit.clone()))
        }
        StaticRule::Compare(c, op, n) => {
            WireStaticRule::Atom(StaticAtom::Compare(*c, *op, n.clone()))
        }
        StaticRule::IsNull(n, neg) => {
            WireStaticRule::Atom(StaticAtom::IsNull(n.clone(), *neg))
        }
        StaticRule::ColumnFormula(col, pred) => {
            WireStaticRule::ColumnFormula(*col, pred.clone())
        }
        StaticRule::Formula(f) => WireStaticRule::Formula(f.clone()),
        StaticRule::Expr(e) => WireStaticRule::Expr(WireOffsetExpression {
            predicate: tables.push_expr(e.predicate())?,
            inputs: e.inputs().to_vec(),
            schema: Arc::clone(e.schema()),
        }),
    })
}

fn decode_static_rule(
    wire: WireStaticRule,
    tables: &DecodeTables<'_>,
) -> Result<StaticRule> {
    Ok(match wire {
        WireStaticRule::Atom(atom) => match atom {
            StaticAtom::Constant(v) => StaticRule::Constant(v),
            StaticAtom::Literal(c, op, lit) => StaticRule::Literal(c, op, lit),
            StaticAtom::NeighborLiteral(n, op, lit) => {
                StaticRule::NeighborLiteral(n, op, lit)
            }
            StaticAtom::Compare(c, op, n) => StaticRule::Compare(c, op, n),
            StaticAtom::IsNull(n, neg) => StaticRule::IsNull(n, neg),
        },
        WireStaticRule::ColumnFormula(col, pred) => StaticRule::ColumnFormula(col, pred),
        WireStaticRule::Formula(f) => StaticRule::Formula(f),
        WireStaticRule::Expr(e) => {
            let predicate = tables.expr(
                e.predicate,
                e.schema.as_ref(),
                "OffsetExpression.predicate",
            )?;
            StaticRule::Expr(
                OffsetExpression::try_new(predicate, e.inputs, e.schema).ok_or_else(
                    || {
                        plan_datafusion_err!(
                            "Failed to reconstruct decoded OffsetExpression"
                        )
                    },
                )?,
            )
        }
    })
}

fn encode_static_classification(
    classifier: &StaticClassification,
    tables: &mut EncodeTables<'_>,
) -> Result<WireStaticClassification> {
    let rules = classifier
        .source_rules()
        .iter()
        .map(|(bit, rule)| Ok((*bit, encode_static_rule(rule, tables)?)))
        .collect::<Result<Vec<_>>>()?;
    Ok(WireStaticClassification { rules })
}

fn decode_static_classification(
    wire: WireStaticClassification,
    tables: &DecodeTables<'_>,
) -> Result<Arc<StaticClassification>> {
    let indexed = wire
        .rules
        .into_iter()
        .map(|(bit, wire_rule)| Ok((bit, decode_static_rule(wire_rule, tables)?)))
        .collect::<Result<Vec<_>>>()?;
    StaticClassification::from_indexed_rules(indexed)
        .map(Arc::new)
        .ok_or_else(|| {
            plan_datafusion_err!(
                "Failed to reconstruct StaticClassification from decoded rules"
            )
        })
}

pub(super) fn encode_match_aware_classification(
    classification: &MatchAwareClassification,
    tables: &mut EncodeTables<'_>,
) -> Result<WireMatchAwareClassification> {
    let MatchAwareClassification {
        demanded,
        offsets_only_demanded,
        classifier,
        predicates,
        eager,
        lane_column,
        required,
    } = classification;
    let demanded = demanded
        .iter()
        .map(|d| {
            Ok(WireDemandedPredicate {
                classifier: encode_static_classification(d.classifier.as_ref(), tables)?,
                symbol_index: d.symbol.index(),
                output: d.output,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(WireMatchAwareClassification {
        demanded,
        offsets_only_demanded: *offsets_only_demanded,
        classifier: encode_static_classification(classifier.as_ref(), tables)?,
        predicates: predicates.clone(),
        eager: *eager,
        lane_column: *lane_column,
        required: *required,
    })
}

pub(super) fn decode_match_aware_classification(
    wire: WireMatchAwareClassification,
    num_symbols: usize,
    tables: &DecodeTables<'_>,
) -> Result<MatchAwareClassification> {
    let demanded = wire
        .demanded
        .into_iter()
        .map(|d| {
            let symbol = SymbolId::try_new(d.symbol_index, num_symbols).ok_or_else(|| {
                plan_datafusion_err!(
                    "DemandedPredicate symbol index {} out of bounds for {num_symbols} symbols",
                    d.symbol_index
                )
            })?;
            Ok(DemandedPredicate {
                classifier: decode_static_classification(d.classifier, tables)?,
                symbol,
                output: d.output,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let classifier = decode_static_classification(wire.classifier, tables)?;
    Ok(MatchAwareClassification {
        demanded,
        offsets_only_demanded: wire.offsets_only_demanded,
        classifier,
        predicates: wire.predicates,
        eager: wire.eager,
        lane_column: wire.lane_column,
        required: wire.required,
    })
}

pub(crate) fn encode_classified_partition_filter<const ANY: bool>(
    filter: &ClassifiedPartitionFilter<ANY>,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<EncodedPartitionMaskExtractor> {
    let mut tables = EncodeTables::new(ctx);
    let wire = WireClassifiedPartitionFilter {
        classifier: encode_static_classification(filter.classifier(), &mut tables)?,
        required: filter.required(),
        alternatives: filter.alternatives(),
    };
    let payload = tables.finish(&wire)?;
    Ok(if ANY {
        extension_partition_mask_extractor::<ClassifiedPartitionFilter<true>>(payload)
    } else {
        extension_partition_mask_extractor::<ClassifiedPartitionFilter<false>>(payload)
    })
}

fn decode_classified_partition_filter<const ANY: bool>(
    payload: &[u8],
    _input_schema: &Schema,
    ctx: &ExecutionPlanDecodeCtx<'_>,
) -> Result<Arc<dyn PartitionMaskExtractor>> {
    let (wire, tables) = DecodeTables::decode_bytes::<WireClassifiedPartitionFilter>(
        payload,
        ctx,
        "ClassifiedPartitionFilter",
    )?;
    let classifier = decode_static_classification(wire.classifier, &tables)?;
    let filter = ClassifiedPartitionFilter::<ANY>::from_proto_parts(
        classifier,
        wire.required,
        wire.alternatives,
    );
    Ok(Arc::new(filter))
}

impl ExtensionPartitionMaskExtractorFromProto for ClassifiedPartitionFilter<true> {
    const NAME: &'static str = "datafusion-match-recognize.ClassifiedPartitionFilterAny";

    fn try_from_proto(
        payload: &[u8],
        input_schema: &Schema,
        ctx: &ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn PartitionMaskExtractor>> {
        decode_classified_partition_filter::<true>(payload, input_schema, ctx)
    }
}

impl ExtensionPartitionMaskExtractorFromProto for ClassifiedPartitionFilter<false> {
    const NAME: &'static str = "datafusion-match-recognize.ClassifiedPartitionFilterAll";

    fn try_from_proto(
        payload: &[u8],
        input_schema: &Schema,
        ctx: &ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn PartitionMaskExtractor>> {
        decode_classified_partition_filter::<false>(payload, input_schema, ctx)
    }
}
