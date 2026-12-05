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

//! Explicit grouping keys used by the standalone constructor and its spill sort.

use std::fmt::{self, Display, Formatter};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, ArrowNativeTypeOp, AsArray, make_array};
use datafusion::arrow::datatypes::{
    ArrowPrimitiveType, DataType, FieldRef, Float16Type, Float32Type, Float64Type, Schema,
};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::float_semantics::{FloatSemantics, has_float_leaf};
use datafusion::common::{Result, ScalarValue};
use datafusion::logical_expr::ColumnarValue;
use datafusion::physical_expr::PhysicalExpr;

#[derive(Debug, Eq)]
pub(crate) struct CanonicalFloatKey(Arc<dyn PhysicalExpr>);

impl PartialEq for CanonicalFloatKey {
    fn eq(&self, other: &Self) -> bool {
        self.0.eq(&other.0)
    }
}
impl Hash for CanonicalFloatKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state)
    }
}
impl Display for CanonicalFloatKey {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "canonical_float_group({})", self.0)
    }
}

pub(super) fn for_standalone(
    key: Arc<dyn PhysicalExpr>,
    schema: &Schema,
) -> Result<Arc<dyn PhysicalExpr>> {
    Ok(
        if has_float_leaf(&key.data_type(schema)?) && !key.is::<CanonicalFloatKey>() {
            Arc::new(CanonicalFloatKey(key))
        } else {
            key
        },
    )
}

impl PhysicalExpr for CanonicalFloatKey {
    fn return_field(&self, schema: &Schema) -> Result<FieldRef> {
        self.0.return_field(schema)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        Ok(match self.0.evaluate(batch)? {
            ColumnarValue::Array(values) => ColumnarValue::Array(canonicalize(&values)),
            ColumnarValue::Scalar(value) => ColumnarValue::Scalar(
                ScalarValue::try_from_array(&canonicalize(&value.to_array()?), 0)?,
            ),
        })
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.0]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let [arg]: [_; 1] = children.try_into().map_err(|_| {
            datafusion::common::internal_datafusion_err!(
                "canonical_float_group requires one child"
            )
        })?;
        Ok(Arc::new(Self(arg)))
    }

    fn fmt_sql(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "canonical_float_group(")?;
        self.0.fmt_sql(f)?;
        write!(f, ")")
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        ctx: &datafusion::physical_expr::proto::PhysicalExprEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto::protobuf::PhysicalExprNode>> {
        Ok(Some(
            datafusion::physical_expr::proto::extension_expr_node::<Self>(
                ctx,
                Vec::new(),
                self.children(),
            )?,
        ))
    }
}

#[cfg(feature = "proto")]
impl datafusion::physical_expr::proto::ExtensionExprFromProto for CanonicalFloatKey {
    const NAME: &'static str = "datafusion-hash-grouped-order.CanonicalFloatKey";

    fn try_from_proto(
        node: &datafusion_proto::protobuf::PhysicalExprNode,
        ctx: &datafusion::physical_expr::proto::PhysicalExprDecodeCtx<'_>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let Some(datafusion_proto::protobuf::physical_expr_node::ExprType::Extension(
            extension,
        )) = &node.expr_type
        else {
            return datafusion::common::internal_err!(
                "CanonicalFloatKey expected Extension expression node, got {:?}",
                node.expr_type
            );
        };
        let [child_node] = extension.inputs.as_slice() else {
            return datafusion::common::plan_err!(
                "CanonicalFloatKey expected 1 child expression, got {}",
                extension.inputs.len()
            );
        };
        let child = ctx.decode(child_node)?;
        Ok(Arc::new(Self(child)))
    }
}

fn canonicalize(array: &ArrayRef) -> ArrayRef {
    type Half = <Float16Type as ArrowPrimitiveType>::Native;
    match array.data_type() {
        DataType::Float16 => primitive::<Float16Type>(array, |v| {
            if v.is_nan() { Half::NAN } else { v.normalize() }
        }),
        DataType::Float32 => primitive::<Float32Type>(array, |v| {
            if v.is_nan() { f32::NAN } else { v.normalize() }
        }),
        DataType::Float64 => primitive::<Float64Type>(array, |v| {
            if v.is_nan() { f64::NAN } else { v.normalize() }
        }),
        dt if has_float_leaf(dt) => {
            let data = array.to_data();
            let children: Vec<_> = data
                .child_data()
                .iter()
                .map(|c| canonicalize(&make_array(c.clone())).to_data())
                .collect();
            if children
                .iter()
                .zip(data.child_data())
                .all(|(a, b)| a.ptr_eq(b))
            {
                return Arc::clone(array);
            }
            make_array(
                data.into_builder()
                    .child_data(children)
                    .build()
                    .expect("canonical float values preserve the Arrow layout"),
            )
        }
        _ => Arc::clone(array),
    }
}

fn primitive<T: ArrowPrimitiveType>(
    array: &ArrayRef,
    normalize: impl Fn(T::Native) -> T::Native + Copy,
) -> ArrayRef
where
    T::Native: ArrowNativeTypeOp,
{
    let values = array.as_primitive::<T>();
    if values.values().iter().any(|&v| v.is_ne(normalize(v))) {
        Arc::new(values.unary::<_, T>(normalize))
    } else {
        Arc::clone(array)
    }
}
