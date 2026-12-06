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

//! Buffered input, collection views, retained history, and output
//! accumulation for the streaming runtime.

pub mod accumulator;
pub(crate) mod bound_columns;
pub mod buffer;
pub mod collection;
pub mod history_buffer;
mod output;
pub(crate) use datafusion_hash_grouped_order::gather::{
    canonical_interleave_type, contains_run_end_encoded, retype_gather_data,
};
pub(crate) use output::{PendingOutput, ReductionCarry};
mod row_presence;
