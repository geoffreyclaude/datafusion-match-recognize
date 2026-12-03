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

//! Consolidated end-to-end Rust integration test binary.
//!
//! All standard-harness E2E suites compile into this single target so shared
//! `support/` helpers compile once and DataFusion links once. Filter individual
//! suites by module prefix, e.g.
//! `cargo test -p match-recognize-testing-e2e --test e2e route_confidence::`.

mod support {
    pub(crate) mod confidence;
    pub(crate) mod navigation;
    pub(crate) mod optimizer;
    pub(crate) mod output;
    pub(crate) mod precedence_oracle;
    pub(crate) mod strategy;
    pub(crate) mod workload;
}

mod aggregate_tier_confidence;
mod deferred_differential;
mod distributed_e2e;
mod execution_strategy_confidence;
mod fixed_binary_route_confidence;
mod grouped_input_pruning;
mod navigation_confidence;
mod optimizer_source_confidence;
mod output_semantics_confidence;
mod plan_properties;
mod precedence_differential;
mod precedence_routes;
mod reluctant_quantifiers;
mod route_confidence;
mod selected_summary_filters;
mod static_defines;
mod temporal_route_confidence;
mod union_type_confidence;
mod upstream_count_ordering;
mod walkthrough_match_state;
mod walkthrough_selection;
mod walkthrough_static_optimizations;
mod workload_regressions;
