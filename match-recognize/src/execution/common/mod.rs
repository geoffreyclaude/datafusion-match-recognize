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

//! Helpers used by more than one runtime component.
//!
//! Buffer management remains in `storage`, asynchronous polling in `stream`,
//! NFA execution in `matching`, and partition scheduling in `processor`.

pub(crate) mod compaction;
pub(crate) mod coordinates;
pub(crate) mod decimal;
pub(crate) mod expression;
pub(crate) mod memory;
pub(crate) mod nulls;
pub(crate) mod progress;
pub(crate) mod scheduling;
pub(crate) mod work;
