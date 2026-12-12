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

//! A selected winner accumulates into one nullable primitive carry per measure.
//! Finished Arrow arrays adopt the admitted output vectors at flush.

use std::cmp::Ordering;

use super::*;
use crate::execution::common::decimal::DecimalAverager;
use crate::execution::matching::{
    ExecutableReduction, SelectedReductionOp as Op, WinningValue,
};
use crate::execution::storage::bound_columns::decode_decimal128_to_f64_bits;
use datafusion::arrow::array::{AsArray, Float64Array, PrimitiveArray};
use datafusion::arrow::buffer::{BooleanBuffer, Buffer, NullBuffer};
use datafusion::arrow::datatypes::{
    ArrowNativeTypeOp, ArrowPrimitiveType, DataType, Decimal128Type, FieldRef,
    Float32Type, Float64Type, Int32Type, Int64Type, Schema,
};
#[cfg(test)]
use datafusion::common::ScalarValue;
use datafusion::logical_expr::{EmitTo, function::AccumulatorArgs};

struct PrimitiveValues<T: ArrowPrimitiveType> {
    values: Vec<T::Native>,
    validity: Vec<u8>,
    memory: MemoryReservation,
}

impl<T: ArrowPrimitiveType> PrimitiveValues<T> {
    fn new(memory: &MemoryReservation) -> Self {
        Self {
            values: Vec::new(),
            validity: Vec::new(),
            memory: memory.new_empty(),
        }
    }

    fn release(&mut self) {
        self.values = Vec::new();
        self.validity = Vec::new();
        self.memory.free();
    }

    fn take_array(&mut self, dtype: &DataType) -> ArrayRef {
        let values = std::mem::take(&mut self.values);
        let nulls = (!self.validity.is_empty()).then(|| {
            NullBuffer::new(BooleanBuffer::new(
                Buffer::from_vec(std::mem::take(&mut self.validity)),
                0,
                values.len(),
            ))
        });
        Arc::new(
            PrimitiveArray::<T>::new(values.into(), nulls).with_data_type(dtype.clone()),
        )
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn reserve_result(&mut self, is_null: bool) -> Result<()> {
        if self.values.len() == self.values.capacity() {
            try_reserve_accounted(
                &mut self.values,
                &self.memory,
                1,
                "primitive summary values",
            )?;
        }
        if is_null || !self.validity.is_empty() {
            self.reserve_validity(self.values.len() + 1)?;
        }
        Ok(())
    }

    fn push_reserved(&mut self, carry: Option<T::Native>) {
        let i = self.values.len();
        debug_assert!(i < self.values.capacity());
        if carry.is_none() {
            self.validity[i / 8] &= !(1 << (i % 8));
        }
        self.values.push(carry.unwrap_or(T::Native::ZERO));
    }

    fn reserve_validity(&mut self, upto: usize) -> Result<()> {
        let needed = upto.div_ceil(8);
        if self.validity.len() < needed {
            let additional = needed - self.validity.len();
            try_reserve_accounted(
                &mut self.validity,
                &self.memory,
                additional,
                "primitive summary validity",
            )?;
            self.validity.resize(needed, u8::MAX);
        }
        Ok(())
    }
}

/// Primitive reduction carry shared by `ReductionColumn` and prune-boundary
/// folding so both execute the same accumulation code.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ReductionCarry {
    value: WinningValue,
    non_null: u64,
}

impl ReductionCarry {
    pub(crate) fn initial(spec: &ExecutableReduction) -> Result<Self> {
        let value = match spec.output_type {
            DataType::Int32 => WinningValue::Int32(None),
            DataType::Int64 => WinningValue::Int64((spec.op == Op::Count).then_some(0)),
            DataType::Float64 => WinningValue::Float64(None),
            DataType::Decimal128(..) => WinningValue::Decimal128(None),
            ref other => {
                return internal_err!("unsupported selected reduction output {other}");
            }
        };
        Ok(Self { value, non_null: 0 })
    }

    fn reset(&mut self, op: Op) {
        self.value = match self.value {
            WinningValue::Int32(_) => WinningValue::Int32(None),
            WinningValue::Int64(_) => WinningValue::Int64((op == Op::Count).then_some(0)),
            WinningValue::Float64(_) => WinningValue::Float64(None),
            WinningValue::Decimal128(_) => WinningValue::Decimal128(None),
        };
        self.non_null = 0;
    }

    pub(crate) fn update(
        &mut self,
        field: &ExecutableDirectCountSummary,
        source: &ArrayRef,
        first: usize,
        rows: usize,
        memory: &MemoryReservation,
    ) -> Result<()> {
        self.update_span::<false>(field, source, first, rows, u64::MAX, memory)
    }

    pub(crate) fn update_masked(
        &mut self,
        field: &ExecutableDirectCountSummary,
        source: &ArrayRef,
        first: usize,
        rows: usize,
        mask: u64,
        memory: &MemoryReservation,
    ) -> Result<()> {
        if rows == 0 || mask == 0 {
            return Ok(());
        }
        if rows > u64::BITS as usize {
            return internal_err!("masked reduction span exceeds 64 rows");
        }
        let valid_bits = if rows == u64::BITS as usize {
            u64::MAX
        } else {
            (1u64 << rows) - 1
        };
        self.update_span::<true>(field, source, first, rows, mask & valid_bits, memory)
    }

    fn update_span<const MASKED: bool>(
        &mut self,
        field: &ExecutableDirectCountSummary,
        source: &ArrayRef,
        first: usize,
        rows: usize,
        mask: u64,
        memory: &MemoryReservation,
    ) -> Result<()> {
        let spec = field.reduction().expect("bound reduction");
        if source.data_type() != &spec.input_type
            || first.checked_add(rows).is_none_or(|end| end > source.len())
        {
            return internal_err!("invalid selected reduction span");
        }
        let range = first..first + rows;
        let op = spec.op;
        macro_rules! fold_p {
            ($c:expr, $out:ty, $in:ty, $f:expr) => {{
                let accepted = if MASKED {
                    fold_masked::<$out, $in>(
                        $c,
                        op,
                        source.as_primitive::<$in>(),
                        first,
                        mask,
                        $f,
                    )
                } else {
                    fold::<$out, $in>($c, op, source.as_primitive::<$in>(), range, $f)
                };
                if op == Op::Avg {
                    self.non_null += accepted;
                }
            }};
        }
        match (op, &mut self.value, source.data_type()) {
            (Op::Count, WinningValue::Int64(carry), _) => {
                // Admitted columns have physical validity. Count bits without copying.
                let valid = if MASKED {
                    count_valid_masked(source.nulls(), first, mask)
                } else {
                    source.nulls().map_or(rows, |n| {
                        n.inner()
                            .inner()
                            .count_set_bits_offset(n.offset() + first, rows)
                    })
                };
                *carry = Some(carry.unwrap_or(0).checked_add(valid as i64).ok_or_else(
                    || {
                        DataFusionError::ResourcesExhausted(
                            "selected COUNT exceeds Int64".into(),
                        )
                    },
                )?);
            }
            (Op::Count, _, _) => {
                return internal_err!("incompatible selected reduction types");
            }
            (Op::Sum | Op::Min | Op::Max, WinningValue::Int64(c), DataType::Int32) => {
                fold_p!(c, Int64Type, Int32Type, i64::from);
            }
            (Op::Sum | Op::Min | Op::Max, WinningValue::Int64(c), DataType::Int64) => {
                fold_p!(c, Int64Type, Int64Type, |v| v);
            }
            (Op::Min | Op::Max, WinningValue::Int32(c), DataType::Int32) => {
                fold_p!(c, Int32Type, Int32Type, |v| v);
            }
            // Fast finite-only path for exact integer and Decimal128 sources:
            // converted values are strictly finite and bounded well below
            // f64::MAX, so IEEE addition cannot synthesize NaN or +/-inf.
            (_, WinningValue::Float64(c), DataType::Int32) => {
                fold_p!(c, Float64Type, Int32Type, f64::from);
            }
            (_, WinningValue::Float64(c), DataType::Int64) => {
                fold_p!(c, Float64Type, Int64Type, |v| v as f64);
            }
            (_, WinningValue::Float64(c), DataType::Decimal128(_, s)) => {
                fold_p!(c, Float64Type, Decimal128Type, |v| {
                    f64::from_bits(decode_decimal128_to_f64_bits(v, *s))
                });
            }
            (Op::Min | Op::Max, WinningValue::Float64(c), DataType::Float64) => {
                fold_p!(c, Float64Type, Float64Type, |v| v);
            }
            (Op::Min | Op::Max, WinningValue::Float64(c), DataType::Float32) => {
                fold_p!(c, Float64Type, Float32Type, f64::from);
            }
            (
                Op::Avg | Op::Sum,
                WinningValue::Float64(out_carry),
                DataType::Float64 | DataType::Float32,
            ) => {
                // Denial while evaluating a non-finite pair leaves the whole
                // input span available for a retry at the same cursor.
                let mut carry = *out_carry;
                let mut accepted = 0;
                let mut add = |value: f64| -> Result<()> {
                    let previous = carry.unwrap_or(0.0);
                    let sum = previous + value;
                    // A single NaN supplies the only payload. Equal payloads
                    // also agree after IEEE quieting. With infinity and finite
                    // values the host add produces the ordinary signed infinity.
                    let ambiguous = sum.is_nan()
                        && ((previous.is_nan()
                            && value.is_nan()
                            && (previous.to_bits() | (1 << 51))
                                != (value.to_bits() | (1 << 51)))
                            || (previous.is_infinite() && value.is_infinite()));
                    carry = Some(if ambiguous {
                        exceptional_float_add(
                            op,
                            previous,
                            value,
                            field.field().arrow_field(),
                            memory,
                        )?
                    } else {
                        sum
                    });
                    accepted += 1;
                    Ok(())
                };
                match source.data_type() {
                    DataType::Float64 => {
                        let array = source.as_primitive::<Float64Type>();
                        if MASKED {
                            visit_valid_masked(array, first, mask, &mut add)?;
                        } else {
                            visit_valid(array, range, &mut add)?;
                        }
                    }
                    DataType::Float32 => {
                        let array = source.as_primitive::<Float32Type>();
                        if MASKED {
                            visit_valid_masked(array, first, mask, |v| {
                                add(f64::from(v))
                            })?;
                        } else {
                            visit_valid(array, range, |v| add(f64::from(v)))?;
                        }
                    }
                    _ => unreachable!("matched Float64 or Float32 source"),
                }
                *out_carry = carry;
                if op == Op::Avg {
                    self.non_null += accepted;
                }
            }
            (_, WinningValue::Float64(_), _) => {
                return internal_err!("invalid selected Float64 reduction source");
            }
            (_, WinningValue::Decimal128(c), DataType::Decimal128(..)) => {
                fold_p!(c, Decimal128Type, Decimal128Type, |v| v);
            }
            _ => return internal_err!("incompatible selected reduction types"),
        }
        Ok(())
    }
}

pub(super) struct ReductionColumns {
    pub(super) slots: Vec<Option<ReductionColumn>>,
}

impl ReductionColumns {
    pub(super) fn new(
        summaries: &[ExecutableDirectCountSummary],
        memory: &mut MemoryReservation,
    ) -> Result<Option<Self>> {
        if !summaries.iter().any(|s| s.reduction().is_some()) {
            return Ok(None);
        }
        let mut slots = Vec::new();
        try_reserve_accounted(
            &mut slots,
            memory,
            summaries.len(),
            "selected reduction columns",
        )?;
        Ok(Some(Self { slots }))
    }
}

enum PrimitiveResult {
    Int32(PrimitiveValues<Int32Type>),
    Int64(PrimitiveValues<Int64Type>),
    Float64(PrimitiveValues<Float64Type>),
    Decimal128(PrimitiveValues<Decimal128Type>),
}

macro_rules! primitive {
    ($value:expr, $col:ident, $body:expr) => {
        match $value {
            PrimitiveResult::Int32($col) => $body,
            PrimitiveResult::Int64($col) => $body,
            PrimitiveResult::Float64($col) => $body,
            PrimitiveResult::Decimal128($col) => $body,
        }
    };
}

pub(super) struct ReductionColumn {
    result: PrimitiveResult,
    carry: ReductionCarry,
    finalized: bool,
}

impl ReductionColumn {
    pub(super) fn new(
        spec: &ExecutableReduction,
        memory: &MemoryReservation,
    ) -> Result<Self> {
        use PrimitiveResult as P;
        use WinningValue as W;
        let carry = ReductionCarry::initial(spec)?;
        let result = match carry.value {
            W::Int32(_) => P::Int32(PrimitiveValues::new(memory)),
            W::Int64(_) => P::Int64(PrimitiveValues::new(memory)),
            W::Float64(_) => P::Float64(PrimitiveValues::new(memory)),
            W::Decimal128(_) => P::Decimal128(PrimitiveValues::new(memory)),
        };
        Ok(Self {
            result,
            carry,
            finalized: false,
        })
    }

    fn reset(&mut self, op: Op) {
        self.carry.reset(op);
        self.finalized = false;
    }

    fn seed(&mut self, carry: ReductionCarry) -> Result<()> {
        if self.finalized
            || std::mem::discriminant(&self.carry.value)
                != std::mem::discriminant(&carry.value)
        {
            return internal_err!("invalid pre-folded selected reduction carry");
        }
        self.carry = carry;
        Ok(())
    }

    fn update(
        &mut self,
        field: &ExecutableDirectCountSummary,
        source: &ArrayRef,
        first: usize,
        rows: usize,
        memory: &MemoryReservation,
    ) -> Result<()> {
        if self.finalized {
            return internal_err!("invalid selected reduction span");
        }
        self.carry.update(field, source, first, rows, memory)
    }

    fn set(&mut self, spec: &ExecutableReduction, value: WinningValue) -> Result<()> {
        if std::mem::discriminant(&self.carry.value) != std::mem::discriminant(&value)
            || matches!(value, WinningValue::Int64(None)) && spec.op == Op::Count
        {
            return internal_err!("invalid forwarded selected aggregate");
        }
        self.carry.value = value;
        self.finalized = true;
        Ok(())
    }

    pub(super) fn reserve(&mut self, spec: &ExecutableReduction) -> Result<()> {
        if !self.finalized && spec.op == Op::Avg && self.carry.non_null != 0 {
            match (&mut self.carry.value, &spec.input_type, &spec.output_type) {
                (WinningValue::Float64(carry), _, _) => {
                    *carry = carry.map(|sum| sum / self.carry.non_null as f64)
                }
                (
                    WinningValue::Decimal128(carry),
                    DataType::Decimal128(_, scale),
                    DataType::Decimal128(p, s),
                ) => {
                    let avg = DecimalAverager::<Decimal128Type>::try_new(*scale, *p, *s)?;
                    *carry = carry
                        .map(|sum| avg.avg(sum, i128::from(self.carry.non_null)))
                        .transpose()?;
                }
                _ => return internal_err!("invalid selected AVG result"),
            }
        }
        // Keep the finalized carry through a capacity denial and retry.
        self.finalized = true;
        let is_null = matches!(
            self.carry.value,
            WinningValue::Int32(None)
                | WinningValue::Int64(None)
                | WinningValue::Float64(None)
                | WinningValue::Decimal128(None)
        );
        primitive!(&mut self.result, col, col.reserve_result(is_null))
    }

    pub(super) fn append_reserved(&mut self, op: Op) {
        use PrimitiveResult as P;
        use WinningValue as W;
        debug_assert!(self.finalized);
        match (&mut self.result, self.carry.value) {
            (P::Int32(col), W::Int32(v)) => col.push_reserved(v),
            (P::Int64(col), W::Int64(v)) => col.push_reserved(v),
            (P::Float64(col), W::Float64(v)) => col.push_reserved(v),
            (P::Decimal128(col), W::Decimal128(v)) => col.push_reserved(v),
            _ => unreachable!("reduction carry matches column type"),
        }
        self.reset(op);
    }

    pub(super) fn len(&self) -> usize {
        primitive!(&self.result, col, col.len())
    }

    pub(super) fn prepare_array(
        &mut self,
        dtype: &DataType,
        memory: &MemoryReservation,
    ) -> Result<ArrayRef> {
        // The existing value and validity leases cover the adopted vectors until
        // the complete batch has been validated. All primitive headers have
        // the same layout regardless of their native value width.
        memory.try_grow(size_of::<Float64Array>() + 2 * size_of::<usize>())?;
        Ok(primitive!(&mut self.result, col, col.take_array(dtype)))
    }

    pub(super) fn release(&mut self) {
        primitive!(&mut self.result, col, col.release());
    }
}

fn visit_valid<T: ArrowPrimitiveType>(
    input: &PrimitiveArray<T>,
    range: std::ops::Range<usize>,
    mut f: impl FnMut(T::Native) -> Result<()>,
) -> Result<()> {
    let values = &input.values()[range.clone()];
    match input.nulls() {
        None => {
            for v in values {
                f(*v)?;
            }
        }
        Some(nulls) => {
            for (offset, v) in values.iter().enumerate() {
                if nulls.is_valid(range.start + offset) {
                    f(*v)?;
                }
            }
        }
    }
    Ok(())
}

fn fold<T: ArrowPrimitiveType, I: ArrowPrimitiveType>(
    out_carry: &mut Option<T::Native>,
    op: Op,
    input: &PrimitiveArray<I>,
    range: std::ops::Range<usize>,
    convert: impl Fn(I::Native) -> T::Native,
) -> u64 {
    let values = &input.values()[range.clone()];
    if values.is_empty() {
        return 0;
    }
    match (op, input.nulls()) {
        (Op::Sum | Op::Avg, None) => {
            let mut acc = out_carry.unwrap_or(T::Native::ZERO);
            for &raw in values {
                acc = acc.add_wrapping(convert(raw));
            }
            *out_carry = Some(acc);
            values.len() as u64
        }
        (Op::Sum | Op::Avg, Some(nulls)) => {
            let mut acc = out_carry.unwrap_or(T::Native::ZERO);
            let mut count = 0u64;
            for (offset, &raw) in values.iter().enumerate() {
                if nulls.is_valid(range.start + offset) {
                    acc = acc.add_wrapping(convert(raw));
                    count += 1;
                }
            }
            if count != 0 {
                *out_carry = Some(acc);
            }
            count
        }
        (Op::Min | Op::Max, None) => {
            let ordering = if op == Op::Min {
                Ordering::Less
            } else {
                Ordering::Greater
            };
            let mut acc = out_carry.unwrap_or_else(|| convert(values[0]));
            for &raw in values {
                let v = convert(raw);
                if v.compare(acc) == ordering {
                    acc = v;
                }
            }
            *out_carry = Some(acc);
            0
        }
        (Op::Min | Op::Max, Some(nulls)) => {
            let ordering = if op == Op::Min {
                Ordering::Less
            } else {
                Ordering::Greater
            };
            let mut carry = *out_carry;
            for (offset, &raw) in values.iter().enumerate() {
                if nulls.is_valid(range.start + offset) {
                    let v = convert(raw);
                    carry = Some(match carry {
                        Some(prior) if v.compare(prior) != ordering => prior,
                        _ => v,
                    });
                }
            }
            *out_carry = carry;
            0
        }
        (Op::Count, _) => unreachable!("fold only handles Sum, Avg, Min, and Max"),
    }
}

fn count_valid_masked(nulls: Option<&NullBuffer>, first: usize, mut mask: u64) -> usize {
    let Some(nulls) = nulls else {
        return mask.count_ones() as usize;
    };
    let mut valid = 0usize;
    while mask != 0 {
        let offset = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        valid += usize::from(nulls.is_valid(first + offset));
    }
    valid
}

fn visit_valid_masked<T: ArrowPrimitiveType>(
    input: &PrimitiveArray<T>,
    first: usize,
    mut mask: u64,
    mut f: impl FnMut(T::Native) -> Result<()>,
) -> Result<()> {
    let values = input.values();
    let nulls = input.nulls();
    while mask != 0 {
        let offset = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let idx = first + offset;
        if nulls.is_none_or(|n| n.is_valid(idx)) {
            f(values[idx])?;
        }
    }
    Ok(())
}

fn fold_masked<T: ArrowPrimitiveType, I: ArrowPrimitiveType>(
    out_carry: &mut Option<T::Native>,
    op: Op,
    input: &PrimitiveArray<I>,
    first: usize,
    mask: u64,
    convert: impl Fn(I::Native) -> T::Native,
) -> u64 {
    match op {
        Op::Sum | Op::Avg => {
            let mut acc = out_carry.unwrap_or(T::Native::ZERO);
            let mut count = 0u64;
            let _ = visit_valid_masked(input, first, mask, |raw| {
                acc = acc.add_wrapping(convert(raw));
                count += 1;
                Ok(())
            });
            if count != 0 {
                *out_carry = Some(acc);
            }
            count
        }
        Op::Min | Op::Max => {
            let ordering = if op == Op::Min {
                Ordering::Less
            } else {
                Ordering::Greater
            };
            let mut carry = *out_carry;
            let _ = visit_valid_masked(input, first, mask, |raw| {
                let v = convert(raw);
                carry = Some(match carry {
                    Some(prior) if v.compare(prior) != ordering => prior,
                    _ => v,
                });
                Ok(())
            });
            *out_carry = carry;
            0
        }
        Op::Count => unreachable!("fold_masked only handles Sum, Avg, Min, and Max"),
    }
}

// LLVM can choose which input NaN payload an add returns. Evaluate the
// exceptional pair with the installed grouped operator's own addition.
// Only two Float64 values and one group are ever live here.
#[cold]
fn exceptional_float_add(
    op: Op,
    previous: f64,
    value: f64,
    field: FieldRef,
    memory: &MemoryReservation,
) -> Result<f64> {
    use datafusion::functions_aggregate::{average::avg_udaf, sum::sum_udaf};
    let scratch = memory.new_empty();
    // One accumulator object and its single-group state, two input scalars,
    // two state arrays (count and sum for AVG), their bitmaps and Arc headers.
    scratch.try_grow(2048)?;
    let udf = if op == Op::Avg {
        avg_udaf()
    } else {
        sum_udaf()
    };
    let mut acc = udf.create_groups_accumulator(AccumulatorArgs {
        return_field: Arc::clone(&field),
        schema: &Schema::empty(),
        ignore_nulls: false,
        order_bys: &[],
        is_reversed: false,
        name: "selected",
        is_distinct: false,
        exprs: &[],
        expr_fields: std::slice::from_ref(&field),
    })?;
    let pair: ArrayRef = Arc::new(Float64Array::from(vec![previous, value]));
    acc.update_batch(&[pair], &[0, 0], None, 1)?;
    let sums = if op == Op::Avg {
        acc.state(EmitTo::All)?.pop().expect("AVG sum state")
    } else {
        acc.evaluate(EmitTo::All)?
    };
    Ok(sums.as_primitive::<Float64Type>().value(0))
}

impl SummaryOutputStorage {
    fn reduction_mut(
        &mut self,
        index: usize,
    ) -> Result<(&ExecutableDirectCountSummary, &mut ReductionColumn)> {
        if let Self::DirectCounts {
            summaries,
            reductions: Some(reductions),
            ..
        } = self
            && let Some(slot) = reductions.slots.get_mut(index).and_then(Option::as_mut)
        {
            return Ok((&summaries[index], slot));
        }
        internal_err!("selected output {index} is not a bound reduction")
    }
}

impl OutputBatchBuilder {
    pub(in crate::execution::storage) fn update_reduction(
        &mut self,
        index: usize,
        source: &ArrayRef,
        first: usize,
        rows: usize,
    ) -> Result<()> {
        let (summary, slot) = self.summary_output.reduction_mut(index)?;
        slot.update(summary, source, first, rows, &self.memory)
    }

    pub(in crate::execution::storage) fn reset_reductions(&mut self) {
        if let SummaryOutputStorage::DirectCounts {
            summaries,
            reductions: Some(reductions),
            ..
        } = &mut self.summary_output
        {
            for (slot, summary) in reductions.slots.iter_mut().zip(summaries.iter()) {
                if let Some(slot) = slot {
                    slot.reset(summary.reduction().expect("bound reduction").op);
                }
            }
        }
    }

    pub(in crate::execution::storage) fn seed_reduction(
        &mut self,
        index: usize,
        carry: ReductionCarry,
    ) -> Result<()> {
        let (_, slot) = self.summary_output.reduction_mut(index)?;
        slot.seed(carry)
    }

    pub(in crate::execution::storage) fn set_reduction(
        &mut self,
        index: usize,
        value: WinningValue,
    ) -> Result<()> {
        let (summary, slot) = self.summary_output.reduction_mut(index)?;
        slot.set(summary.reduction().expect("bound reduction"), value)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[test]
fn selected_decimal_float64_reductions_match_arrow_cast_bits() -> Result<()> {
    use crate::core::MatchSummaryField;
    use crate::execution::common::memory::new_unbounded_state_memory;
    use datafusion::arrow::array::Decimal128Array;
    use datafusion::arrow::compute::cast;
    use datafusion::arrow::datatypes::Field;

    for scale in [2, -5, -23, 23, 25] {
        for magnitude in [
            17_i128,
            (1_i128 << 53) + 1,
            (1_i128 << 53) + 3,
            12_345_678_901_234_567_890_123_456_789_012_345_678,
        ] {
            for raw in [magnitude, -magnitude] {
                for nullable in [false, true] {
                    let values = if nullable {
                        vec![None, Some(raw), None]
                    } else {
                        vec![Some(raw)]
                    };
                    let source: ArrayRef = Arc::new(
                        Decimal128Array::from(values)
                            .with_precision_and_scale(38, scale)?,
                    );
                    let casted = cast(&source, &DataType::Float64)?;
                    let expected = casted
                        .as_primitive::<Float64Type>()
                        .value(usize::from(nullable))
                        .to_bits();
                    for op in [Op::Sum, Op::Avg, Op::Min, Op::Max] {
                        let summary = ExecutableDirectCountSummary::new_reduction(
                            MatchSummaryField::new(
                                0,
                                Arc::new(Field::new("v", DataType::Float64, true)),
                            ),
                            None,
                            ExecutableReduction {
                                op,
                                input_column: 0,
                                input_type: source.data_type().clone(),
                                output_type: DataType::Float64,
                                managed_aggregate: None,
                            },
                        );
                        let spec = summary.reduction().unwrap();
                        let memory = new_unbounded_state_memory();
                        let mut column = ReductionColumn::new(spec, &memory)?;
                        // NULL-only spans must not disturb the single converted value.
                        for row in 0..source.len() {
                            column.update(&summary, &source, row, 1, &memory)?;
                        }
                        column.reserve(spec)?;
                        let WinningValue::Float64(result) = column.carry.value else {
                            panic!("expected Float64 reduction");
                        };
                        assert_eq!(
                            result.unwrap().to_bits(),
                            expected,
                            "{op:?}, raw={raw}, scale={scale}, nullable={nullable}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
