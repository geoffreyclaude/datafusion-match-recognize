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

//! Physical expressions and bounded, synchronous per-candidate history checks.

mod compiler;
mod history;
mod runtime;

pub(crate) use compiler::DeferredEvaluatorFactory;
#[cfg(any(test, feature = "proto"))]
pub(crate) use compiler::{
    DeferredAggregateOperation, DeferredMetadataColumnOwner, DeferredSchemaColumnPlan,
};
#[cfg(test)]
pub(crate) use compiler::{DeferredPredicateProgram, HistorySource};
#[cfg(feature = "proto")]
pub(crate) use compiler::{
    DeferredSymbolPredicateProgram, normalize_deferred_aggregate_ordering,
};
pub(crate) use history::DeferredHistoryProjection;
pub(crate) use runtime::CandidateHistory;
