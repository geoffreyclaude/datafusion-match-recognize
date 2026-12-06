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

//! Pattern graph traversal independent of DEFINE evaluator state.

pub(crate) mod fallible_vec;
pub(crate) mod non_overlap;
pub(crate) mod ordered_transitions;
pub(crate) mod policies;
pub(crate) mod reachability;
pub(crate) mod replay_lag;

pub(crate) mod path_nodes;

pub(crate) mod start_guard;

pub(crate) mod end_guard;
