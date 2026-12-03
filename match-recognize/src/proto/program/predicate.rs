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

//! Wire codec for [`PhysicalHybridGuardExpr`].
//!
//! Under the trusted-encoder model (`proto/mod.rs`), `DirectPredicatePlan`
//! deserializes directly via `serde` without re-validating planner invariants.

use datafusion::arrow::datatypes::Schema;
use datafusion::common::Result;
use serde::{Deserialize, Serialize};

use crate::execution::matching::program::contracts::PhysicalHybridGuardExpr;
use crate::proto::{DecodeTables, EncodeTables, ExprRef};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum WireHybridGuardExpr {
    Local(ExprRef),
    Unknown,
    And(Box<WireHybridGuardExpr>, Box<WireHybridGuardExpr>),
    Or(Box<WireHybridGuardExpr>, Box<WireHybridGuardExpr>),
    Not(Box<WireHybridGuardExpr>),
}

pub(super) fn encode_hybrid_guard(
    guard: &PhysicalHybridGuardExpr,
    tables: &mut EncodeTables<'_>,
) -> Result<WireHybridGuardExpr> {
    Ok(match guard {
        PhysicalHybridGuardExpr::Local(expr) => {
            WireHybridGuardExpr::Local(tables.push_expr(expr)?)
        }
        PhysicalHybridGuardExpr::Unknown => WireHybridGuardExpr::Unknown,
        PhysicalHybridGuardExpr::And(left, right) => WireHybridGuardExpr::And(
            Box::new(encode_hybrid_guard(left, tables)?),
            Box::new(encode_hybrid_guard(right, tables)?),
        ),
        PhysicalHybridGuardExpr::Or(left, right) => WireHybridGuardExpr::Or(
            Box::new(encode_hybrid_guard(left, tables)?),
            Box::new(encode_hybrid_guard(right, tables)?),
        ),
        PhysicalHybridGuardExpr::Not(inner) => {
            WireHybridGuardExpr::Not(Box::new(encode_hybrid_guard(inner, tables)?))
        }
    })
}

pub(super) fn decode_hybrid_guard(
    wire: WireHybridGuardExpr,
    input_schema: &Schema,
    tables: &DecodeTables<'_>,
) -> Result<PhysicalHybridGuardExpr> {
    Ok(match wire {
        WireHybridGuardExpr::Local(id) => PhysicalHybridGuardExpr::Local(tables.expr(
            id,
            input_schema,
            "PhysicalHybridGuardExpr::Local",
        )?),
        WireHybridGuardExpr::Unknown => PhysicalHybridGuardExpr::Unknown,
        WireHybridGuardExpr::And(left, right) => PhysicalHybridGuardExpr::And(
            Box::new(decode_hybrid_guard(*left, input_schema, tables)?),
            Box::new(decode_hybrid_guard(*right, input_schema, tables)?),
        ),
        WireHybridGuardExpr::Or(left, right) => PhysicalHybridGuardExpr::Or(
            Box::new(decode_hybrid_guard(*left, input_schema, tables)?),
            Box::new(decode_hybrid_guard(*right, input_schema, tables)?),
        ),
        WireHybridGuardExpr::Not(inner) => PhysicalHybridGuardExpr::Not(Box::new(
            decode_hybrid_guard(*inner, input_schema, tables)?,
        )),
    })
}
