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

//! Wire codec for [`ExecutableOutputPlan`] and [`ResolvedAfterMatchSkip`].

use std::sync::Arc;

use datafusion::arrow::datatypes::{Field, Schema};
use datafusion::common::{Result, plan_datafusion_err};
use serde::{Deserialize, Serialize};

use super::decode_symbol_id;
use crate::core::{
    EmptyMatchesMode, MatchMetadataColumn, MatchRecognizeOutputSpec, MatchSummaryField,
    NavigationOffset, NavigationOffsets, RowsPerMatch, SymbolId,
};
use crate::execution::matching::{
    ExecutableDirectCountSummary, ExecutableEdge, ExecutableOutputFinalizer,
    ExecutableOutputPlan, ExecutableReduction, ResolvedAfterMatchSkip,
    SelectedReductionOp, SelectedValue,
};
use crate::nfa::CompiledAutomaton;
use crate::planning::logical::MetadataEndpoint;
use crate::proto::serde_proto;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum WireMatchMetadataColumn {
    Classifier,
    MatchNumber,
    MatchSequenceNumber,
    Excluded,
    PathId,
}

impl From<MatchMetadataColumn> for WireMatchMetadataColumn {
    fn from(col: MatchMetadataColumn) -> Self {
        match col {
            MatchMetadataColumn::Classifier => Self::Classifier,
            MatchMetadataColumn::MatchNumber => Self::MatchNumber,
            MatchMetadataColumn::MatchSequenceNumber => Self::MatchSequenceNumber,
            MatchMetadataColumn::Excluded => Self::Excluded,
            MatchMetadataColumn::PathId => Self::PathId,
        }
    }
}

impl From<WireMatchMetadataColumn> for MatchMetadataColumn {
    fn from(wire: WireMatchMetadataColumn) -> Self {
        match wire {
            WireMatchMetadataColumn::Classifier => Self::Classifier,
            WireMatchMetadataColumn::MatchNumber => Self::MatchNumber,
            WireMatchMetadataColumn::MatchSequenceNumber => Self::MatchSequenceNumber,
            WireMatchMetadataColumn::Excluded => Self::Excluded,
            WireMatchMetadataColumn::PathId => Self::PathId,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum WireRowsPerMatch {
    OneRow,
    AllRowsShow,
    AllRowsOmit,
    AllRowsWithUnmatched,
}

impl From<&RowsPerMatch> for WireRowsPerMatch {
    fn from(rows: &RowsPerMatch) -> Self {
        match rows {
            RowsPerMatch::OneRow => Self::OneRow,
            RowsPerMatch::AllRows(EmptyMatchesMode::Show) => Self::AllRowsShow,
            RowsPerMatch::AllRows(EmptyMatchesMode::Omit) => Self::AllRowsOmit,
            RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched) => {
                Self::AllRowsWithUnmatched
            }
        }
    }
}

impl From<WireRowsPerMatch> for RowsPerMatch {
    fn from(wire: WireRowsPerMatch) -> Self {
        match wire {
            WireRowsPerMatch::OneRow => Self::OneRow,
            WireRowsPerMatch::AllRowsShow => Self::AllRows(EmptyMatchesMode::Show),
            WireRowsPerMatch::AllRowsOmit => Self::AllRows(EmptyMatchesMode::Omit),
            WireRowsPerMatch::AllRowsWithUnmatched => {
                Self::AllRows(EmptyMatchesMode::WithUnmatched)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireOutputSpec {
    passthrough_input_indices: Vec<usize>,
    metadata_columns: Vec<WireMatchMetadataColumn>,
    classifier_bitset_symbols: Vec<String>,
    nav_previous: u64,
    nav_next: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireExecutableReduction {
    op: SelectedReductionOp,
    input_column: usize,
    managed_aggregate: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum WireSummaryValue {
    Count,
    Edge(ExecutableEdge),
    Reduction(WireExecutableReduction),
    Metadata(MetadataEndpoint),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireDirectCountSummary {
    output_id: usize,
    #[serde(with = "serde_proto")]
    arrow_field: Arc<Field>,
    symbol_index: Option<usize>,
    value: WireSummaryValue,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum WireOutputFinalizer {
    Rows,
    DirectCounts(Vec<WireDirectCountSummary>),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WireExecutableOutputPlan {
    spec: WireOutputSpec,
    rows_per_match: WireRowsPerMatch,
    original_rows_per_match: WireRowsPerMatch,
    finalizer: WireOutputFinalizer,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum WireAfterMatchSkip {
    PastLastRow,
    ToNextRow,
    ToFirst { symbol_index: usize, name: String },
    ToLast { symbol_index: usize, name: String },
}

pub(super) fn encode_output_plan(
    output: &ExecutableOutputPlan,
) -> WireExecutableOutputPlan {
    let spec = output.spec();
    let wire_spec = WireOutputSpec {
        passthrough_input_indices: spec.passthrough_input_indices().to_vec(),
        metadata_columns: spec
            .metadata_columns()
            .iter()
            .copied()
            .map(Into::into)
            .collect(),
        classifier_bitset_symbols: spec.classifier_bitset_symbols().to_vec(),
        nav_previous: spec.navigation_offsets().previous().as_u64(),
        nav_next: spec.navigation_offsets().next().as_u64(),
    };
    let finalizer = match output.finalizer() {
        ExecutableOutputFinalizer::Rows => WireOutputFinalizer::Rows,
        ExecutableOutputFinalizer::DirectCounts { summaries } => {
            WireOutputFinalizer::DirectCounts(
                summaries
                    .iter()
                    .map(|summary| {
                        let value = match summary.value() {
                            SelectedValue::Count => WireSummaryValue::Count,
                            SelectedValue::Edge(edge) => {
                                WireSummaryValue::Edge(edge.clone())
                            }
                            SelectedValue::Reduction(ExecutableReduction {
                                op,
                                input_column,
                                // Reconstructed from input_schema and arrow_field on decode.
                                input_type: _,
                                output_type: _,
                                managed_aggregate,
                            }) => WireSummaryValue::Reduction(WireExecutableReduction {
                                op: *op,
                                input_column: *input_column,
                                managed_aggregate: *managed_aggregate,
                            }),
                            SelectedValue::Metadata(endpoint) => {
                                WireSummaryValue::Metadata(*endpoint)
                            }
                        };
                        WireDirectCountSummary {
                            output_id: summary.field().output_id(),
                            arrow_field: summary.field().arrow_field(),
                            symbol_index: summary.symbol_id().map(SymbolId::index),
                            value,
                        }
                    })
                    .collect(),
            )
        }
    };
    WireExecutableOutputPlan {
        spec: wire_spec,
        rows_per_match: output.rows_per_match().into(),
        original_rows_per_match: output.stream().original_rows_per_match().into(),
        finalizer,
    }
}

pub(super) fn decode_output_plan(
    wire: WireExecutableOutputPlan,
    input_schema: &Schema,
    automaton: &CompiledAutomaton,
) -> Result<Arc<ExecutableOutputPlan>> {
    let nav_prev =
        NavigationOffset::try_from_u64(wire.spec.nav_previous).ok_or_else(|| {
            plan_datafusion_err!(
                "OutputSpec.nav_previous {} exceeds MAX_NAVIGATION_OFFSET",
                wire.spec.nav_previous
            )
        })?;
    let nav_next =
        NavigationOffset::try_from_u64(wire.spec.nav_next).ok_or_else(|| {
            plan_datafusion_err!(
                "OutputSpec.nav_next {} exceeds MAX_NAVIGATION_OFFSET",
                wire.spec.nav_next
            )
        })?;
    let spec = MatchRecognizeOutputSpec::with_validated_navigation_offsets(
        wire.spec.passthrough_input_indices,
        wire.spec
            .metadata_columns
            .into_iter()
            .map(Into::into)
            .collect(),
        wire.spec.classifier_bitset_symbols,
        NavigationOffsets::new(nav_prev, nav_next),
    );
    let num_symbols = automaton.num_symbols();
    let classifier_ids: Arc<[SymbolId]> = spec
        .classifier_bitset_symbols()
        .iter()
        .map(|name| {
            automaton
                .symbols_iter()
                .find_map(|(id, sym)| (sym == name.as_str()).then_some(id))
                .ok_or_else(|| {
                    plan_datafusion_err!(
                        "OutputSpec classifier bitset symbol '{name}' not found in compiled automaton"
                    )
                })
        })
        .collect::<Result<Vec<_>>>()?
        .into();
    let rows_per_match: RowsPerMatch = wire.rows_per_match.into();
    let original_rows_per_match: RowsPerMatch = wire.original_rows_per_match.into();

    match wire.finalizer {
        WireOutputFinalizer::Rows => {
            let mut output = ExecutableOutputPlan::try_rows(
                input_schema,
                spec,
                classifier_ids,
                original_rows_per_match.clone(),
                automaton,
            )?;
            if rows_per_match != original_rows_per_match {
                output = output.with_synthetic_row_filter(rows_per_match)?;
            }
            Ok(output)
        }
        WireOutputFinalizer::DirectCounts(list) => {
            let summaries = list
                .into_iter()
                .map(|summary| {
                    let field =
                        MatchSummaryField::new(summary.output_id, summary.arrow_field);
                    let symbol_id = summary
                        .symbol_index
                        .map(|idx| {
                            decode_symbol_id(
                                idx,
                                num_symbols,
                                "DirectCountSummary.symbol_id",
                            )
                        })
                        .transpose()?;
                    match summary.value {
                        WireSummaryValue::Count => {
                            Ok(ExecutableDirectCountSummary::new(field, symbol_id))
                        }
                        WireSummaryValue::Edge(edge) => Ok(
                            ExecutableDirectCountSummary::new_edge_spec(
                                field, symbol_id, edge,
                            ),
                        ),
                        WireSummaryValue::Reduction(red) => {
                            let input_field = input_schema
                                .fields()
                                .get(red.input_column)
                                .ok_or_else(|| {
                                    plan_datafusion_err!(
                                        "ExecutableReduction.input_column {} out of bounds for schema width {}",
                                        red.input_column,
                                        input_schema.fields().len()
                                    )
                                })?;
                            let reduction = ExecutableReduction {
                                op: red.op,
                                input_column: red.input_column,
                                input_type: input_field.data_type().clone(),
                                output_type: field.arrow_field().data_type().clone(),
                                managed_aggregate: red.managed_aggregate,
                            };
                            Ok(ExecutableDirectCountSummary::new_reduction(
                                field, symbol_id, reduction,
                            ))
                        }
                        WireSummaryValue::Metadata(endpoint) => Ok(
                            ExecutableDirectCountSummary::new_metadata(
                                field, symbol_id, endpoint,
                            ),
                        ),
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            ExecutableOutputPlan::try_direct_counts(
                input_schema,
                spec,
                classifier_ids,
                summaries,
                automaton,
            )
        }
    }
}

pub(super) fn encode_after_match_skip(
    skip: &ResolvedAfterMatchSkip,
) -> WireAfterMatchSkip {
    match skip {
        ResolvedAfterMatchSkip::PastLastRow => WireAfterMatchSkip::PastLastRow,
        ResolvedAfterMatchSkip::ToNextRow => WireAfterMatchSkip::ToNextRow,
        ResolvedAfterMatchSkip::ToFirst { symbol_id, name } => {
            WireAfterMatchSkip::ToFirst {
                symbol_index: symbol_id.index(),
                name: name.clone(),
            }
        }
        ResolvedAfterMatchSkip::ToLast { symbol_id, name } => {
            WireAfterMatchSkip::ToLast {
                symbol_index: symbol_id.index(),
                name: name.clone(),
            }
        }
    }
}

pub(super) fn decode_after_match_skip(
    wire: WireAfterMatchSkip,
    automaton: &CompiledAutomaton,
) -> Result<ResolvedAfterMatchSkip> {
    let num_symbols = automaton.num_symbols();
    match wire {
        WireAfterMatchSkip::PastLastRow => Ok(ResolvedAfterMatchSkip::PastLastRow),
        WireAfterMatchSkip::ToNextRow => Ok(ResolvedAfterMatchSkip::ToNextRow),
        WireAfterMatchSkip::ToFirst { symbol_index, name } => {
            Ok(ResolvedAfterMatchSkip::ToFirst {
                symbol_id: decode_symbol_id(
                    symbol_index,
                    num_symbols,
                    "AfterMatchSkip::ToFirst.symbol_id",
                )?,
                name,
            })
        }
        WireAfterMatchSkip::ToLast { symbol_index, name } => {
            Ok(ResolvedAfterMatchSkip::ToLast {
                symbol_id: decode_symbol_id(
                    symbol_index,
                    num_symbols,
                    "AfterMatchSkip::ToLast.symbol_id",
                )?,
                name,
            })
        }
    }
}
