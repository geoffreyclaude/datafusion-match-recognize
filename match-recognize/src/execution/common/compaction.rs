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

//! Recursive array compaction for detaching retained streaming keys and values
//! from large upstream Arrow batch buffers.

use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, FixedSizeListArray, GenericListArray, MapArray,
    OffsetSizeTrait, StructArray, UInt64Array,
};
use datafusion::arrow::compute::take;
use datafusion::arrow::datatypes::DataType;
use datafusion::common::Result;

/// Retained keys, navigation values, and lookahead tails must support compact
/// `take` + recursive byte-view collection without keeping unreferenced payloads.
pub(crate) fn supports_streaming_compaction(dt: &DataType) -> bool {
    match dt {
        DataType::Dictionary(_, _)
        | DataType::ListView(_)
        | DataType::LargeListView(_)
        | DataType::Union(_, _)
        | DataType::RunEndEncoded(_, _) => false,
        DataType::Struct(fields) => fields
            .iter()
            .all(|f| supports_streaming_compaction(f.data_type())),
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => supports_streaming_compaction(f.data_type()),
        _ => true,
    }
}

/// Collect byte-view buffers recursively so retained arrays do not pin old
/// backing buffers after `take`.
pub(crate) fn compact_array(array: &ArrayRef) -> Result<ArrayRef> {
    Ok(match array.data_type() {
        DataType::Utf8View => Arc::new(array.as_string_view().gc()),
        DataType::BinaryView => Arc::new(array.as_binary_view().gc()),
        DataType::Struct(fields) => {
            let a = array.as_struct();
            Arc::new(StructArray::try_new_with_length(
                fields.clone(),
                a.columns()
                    .iter()
                    .map(compact_array)
                    .collect::<Result<_>>()?,
                a.nulls().cloned(),
                a.len(),
            )?)
        }
        DataType::List(field) => compact_list::<i32>(field, array)?,
        DataType::LargeList(field) => compact_list::<i64>(field, array)?,
        DataType::FixedSizeList(field, size) => {
            let a = array.as_fixed_size_list();
            Arc::new(FixedSizeListArray::try_new_with_length(
                Arc::clone(field),
                *size,
                compact_array(a.values())?,
                a.nulls().cloned(),
                a.len(),
            )?)
        }
        DataType::Map(field, ordered) => {
            let a = array.as_map();
            let entries = compact_array(&(Arc::new(a.entries().clone()) as ArrayRef))?;
            Arc::new(MapArray::try_new(
                Arc::clone(field),
                a.offsets().clone(),
                entries.as_struct().clone(),
                a.nulls().cloned(),
                *ordered,
            )?)
        }
        _ => Arc::clone(array),
    })
}

fn compact_list<O: OffsetSizeTrait>(
    field: &datafusion::arrow::datatypes::FieldRef,
    array: &ArrayRef,
) -> Result<ArrayRef> {
    let a = array.as_list::<O>();
    Ok(Arc::new(GenericListArray::<O>::try_new(
        Arc::clone(field),
        a.offsets().clone(),
        compact_array(a.values())?,
        a.nulls().cloned(),
    )?))
}

/// Extract a single row into a detached 1-row array whose buffers do not pin
/// the source batch (including nested `Utf8View`/`BinaryView` leaves).
pub(crate) fn compact_single_row_array(array: &ArrayRef, row: usize) -> Result<ArrayRef> {
    let idx = UInt64Array::from_value(row as u64, 1);
    let taken = take(array.as_ref(), &idx, None)?;
    compact_array(&taken)
}
