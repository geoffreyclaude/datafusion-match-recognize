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

//! Standalone hash-grouped per-partition ordering engine and DataFusion
//! [`ExecutionPlan`](datafusion::physical_plan::ExecutionPlan).
//!
//! Designed with zero dependency on `datafusion-match-recognize` so it can be
//! consumed cleanly by `MATCH_RECOGNIZE` and proposed directly
//! upstream to Apache DataFusion (`datafusion-physical-plan`).
//!
//! # Quick start
//!
//! Register [`HashGroupedOrderRule`] on a DataFusion session to replace global
//! `SortExec` operators beneath partitioned window functions with
//! [`HashGroupedOrderExec`]:
//!
//! ```rust,no_run
//! use std::sync::Arc;
//! use datafusion::execution::SessionStateBuilder;
//! use datafusion::prelude::SessionContext;
//! use datafusion_hash_grouped_order::HashGroupedOrderRule;
//!
//! let state = SessionStateBuilder::new()
//!     .with_default_features()
//!     .with_physical_optimizer_rule(Arc::new(HashGroupedOrderRule::default()))
//!     .build();
//! let ctx = SessionContext::new_with_state(state);
//! # let _ = ctx;
//! ```

pub mod config;
pub mod engine;
pub mod exec;
pub mod filter;
#[doc(hidden)]
pub mod gather;
pub mod metrics;
pub mod optimizer;
#[cfg(feature = "proto")]
pub mod proto;
pub mod sort_partition;
mod spill;
pub mod stream;

pub use config::{
    CooperativeBudget, GroupEmitOrder, HashGroupedOrderConfig, InputOrderHint,
    SpillConfig,
};
pub use engine::{GroupedBatch, PartitionRange};
pub use exec::HashGroupedOrderExec;
pub use filter::{
    BooleanColumnsMaskFilter, BoundedPartitionFilter, PackedMaskColumnFilter,
    PartitionMaskExtractor,
};
pub use metrics::HashGroupedOrderMetrics;
pub use optimizer::{
    GroupedOrderConsumer, GroupedOrderTarget, HashGroupedOrderRule, WindowAggConsumer,
};
pub use sort_partition::{PartitionSorter, RowRef, SortOutcome};
pub use stream::{
    GroupedBatchStream, HashGroupedOrderStream, SendableGroupedBatchStream,
};
