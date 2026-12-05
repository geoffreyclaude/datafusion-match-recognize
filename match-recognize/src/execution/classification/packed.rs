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

//! Packed membership for infallible comparisons over ordered Arrow values.

mod partition_filter;
#[cfg(feature = "proto")]
pub(crate) use partition_filter::ClassifiedPartitionFilter;

use super::navigation::{
    StaticAtom, StaticFormula, StaticNavigation, StaticRule, is_strict_comparison,
};
#[cfg(test)]
use crate::execution::matching::SymbolColumn;
use datafusion::arrow::array::{
    Array, ArrayAccessor, ArrayRef, AsArray, PrimitiveArray, make_comparator,
};
use datafusion::arrow::datatypes::{ArrowPrimitiveType, DataType, Decimal128Type};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::float_semantics::normalize_float;
use datafusion::common::{Result, ScalarValue};
use datafusion::logical_expr::Operator;
#[cfg(test)]
use std::ops::Range;
use std::{cmp::Ordering, collections::BTreeMap};

#[derive(Debug)]
pub(crate) struct StaticClassification {
    columns: Vec<ColumnThresholds>,
    literal_bits: u64,
    /// Bound once so preparing packed chunks need not recount formula nodes.
    pub(crate) work_per_row: usize,
    pub(crate) navigation: Option<StaticNavigation>,
    #[cfg(feature = "proto")]
    source_rules: Vec<(u64, StaticRule)>,
}

/// Each input has a mask below its first threshold, and two masks per
/// distinct threshold (exactly equal, and between this and the next).
#[derive(Debug)]
pub(super) struct ColumnThresholds {
    input: usize,
    search: ThresholdSearch,
}

impl ColumnThresholds {
    pub(super) const fn input_column(&self) -> usize {
        self.input
    }
}

impl StaticClassification {
    pub(crate) fn mark_referenced_input_columns(&self, needed: &mut [bool]) {
        for col in &self.columns {
            if let Some(slot) = needed.get_mut(col.input) {
                *slot = true;
            }
        }
        if let Some(nav) = &self.navigation {
            nav.mark_referenced_input_columns(needed);
        }
    }
}

#[derive(Debug)]
enum ThresholdSearch {
    // The first key is i64::MIN, so every key indexes an interval.
    Primitive(Vec<(i64, u64)>),
    // The first key is i128::MIN, so every key indexes an interval.
    Decimal128(Vec<(i128, u64)>),
    Arrow {
        literals: ArrayRef,
        ordered: OrderedMasks,
    },
}

#[inline]
pub(super) fn uint64_key(value: u64) -> i64 {
    (value ^ (1_u64 << 63)) as i64
}

// Map DataFusion's normalized IEEE total order monotonically to signed
// integers. Negative floats reverse the magnitude bits, just as f64::total_cmp
// does. NaN sign and payload are preserved.
#[inline]
pub(super) fn float_key(value: f64) -> i64 {
    let bits = normalize_float(value).to_bits() as i64;
    if bits < 0 { bits ^ i64::MAX } else { bits }
}

#[inline]
pub(super) fn float32_key(value: f32) -> i64 {
    let bits = normalize_float(value).to_bits() as i32;
    i64::from(if bits < 0 { bits ^ i32::MAX } else { bits })
}

/// Each sorted literal has a mask for equality and one for the open interval above it.
#[derive(Debug)]
struct OrderedMasks {
    entries: Vec<(usize, u64, u64)>,
    below: u64,
}

impl OrderedMasks {
    fn lookup(&self, mut compare_input_to_literal: impl FnMut(usize) -> Ordering) -> u64 {
        let mut entries = self.entries.as_slice();
        let mut below = self.below;
        while !entries.is_empty() {
            let mid = entries.len() / 2;
            let (literal, equal, above) = entries[mid];
            match compare_input_to_literal(literal) {
                Ordering::Equal => return equal,
                Ordering::Less => entries = &entries[..mid],
                Ordering::Greater => {
                    below = above;
                    entries = &entries[mid + 1..];
                }
            }
        }
        below
    }

    fn primitive_intervals<K: Copy + Ord>(
        &self,
        minimum: K,
        successor: impl Fn(K) -> Option<K>,
        key: impl Fn(usize) -> K,
    ) -> Vec<(K, u64)> {
        let mut starts = BTreeMap::from([(minimum, self.below)]);
        for &(literal, equal, above) in &self.entries {
            let key = key(literal);
            starts.insert(key, equal);
            if let Some(next) = successor(key) {
                starts.insert(next, above);
            }
        }
        let mut intervals = Vec::with_capacity(starts.len());
        for (key, mask) in starts {
            if intervals.last().is_none_or(|&(_, prev)| prev != mask) {
                intervals.push((key, mask));
            }
        }
        intervals
    }
}

#[inline(always)]
fn or_each<T: ArrowPrimitiveType>(
    values: &PrimitiveArray<T>,
    start: usize,
    out: &mut [u64],
    bits: impl Fn(T::Native) -> u64,
) {
    let source = &values.values()[start..start + out.len()];
    if let Some(valid) = values.nulls() {
        for (i, (&v, mask)) in source.iter().zip(out).enumerate() {
            if valid.is_valid(start + i) {
                *mask |= bits(v);
            }
        }
    } else {
        for (&v, mask) in source.iter().zip(out) {
            *mask |= bits(v);
        }
    }
}

fn classify_primitive<T: ArrowPrimitiveType, K: Copy + Ord>(
    values: &PrimitiveArray<T>,
    start: usize,
    out: &mut [u64],
    intervals: &[(K, u64)],
    key: impl Fn(T::Native) -> K,
) {
    match intervals {
        [(_, b0)] => {
            if *b0 != 0 {
                let b0 = *b0;
                or_each(values, start, out, |_| b0);
            }
            return;
        }
        [(_, b0), (c1, b1)] => {
            let (b0, c1, b1) = (*b0, *c1, *b1);
            or_each(values, start, out, |v| if key(v) >= c1 { b1 } else { b0 });
            return;
        }
        [(_, b0), (c1, b1), (c2, b2)] => {
            let (b0, c1, b1, c2, b2) = (*b0, *c1, *b1, *c2, *b2);
            or_each(values, start, out, |v| {
                let k = key(v);
                if k < c1 {
                    b0
                } else if k < c2 {
                    b1
                } else {
                    b2
                }
            });
            return;
        }
        [(_, b0), (c1, b1), (c2, b2), (c3, b3)] => {
            let (b0, c1, b1, c2, b2, c3, b3) = (*b0, *c1, *b1, *c2, *b2, *c3, *b3);
            or_each(values, start, out, |v| {
                let k = key(v);
                let lo = if k < c1 { b0 } else { b1 };
                let hi = if k < c3 { b2 } else { b3 };
                if k < c2 { lo } else { hi }
            });
            return;
        }
        _ => {}
    }
    let source = &values.values()[start..start + out.len()];
    // The first interval starts at the minimum key. Each later cutoff reached by
    // this key advances its interval index by exactly one.
    let changes = &intervals[1..];
    let index_for = |value| {
        let key = key(value);
        changes.partition_point(|&(cut, _)| cut <= key)
    };
    let mut row = 0;
    let mut previous_short = false;
    // Within a stable interval every valid input contributes the same bits,
    // even when the actual values differ. Give diverse slices back to the
    // scalar lookup after two short runs. One isolated outlier can separate
    // two long runs. No per-row cache check remains on the scalar tail.
    while source.len() - row >= 8 {
        let index = index_for(source[row]);
        let (lower, bits) = intervals[index];
        let upper = intervals.get(index + 1).map(|&(next, _)| next);
        let count = 1 + source[row + 1..]
            .iter()
            .take_while(|&&value| {
                let k = key(value);
                lower <= k && upper.is_none_or(|end| k < end)
            })
            .count();
        or_each(values, start + row, &mut out[row..row + count], |_| bits);
        row += count;
        let short = count < 4;
        if previous_short && short {
            break;
        }
        previous_short = short;
    }
    or_each(values, start + row, &mut out[row..], |v| {
        intervals[index_for(v)].1
    });
}

/// String and string-view arrays expose the same lexicographic SQL ordering.
/// A run of equal labels in this work slice needs only one threshold lookup.
fn classify_strings<'a, A: ArrayAccessor<Item = &'a str>>(
    values: A,
    literals: A,
    start: usize,
    out: &mut [u64],
    ordered: &OrderedMasks,
) {
    let mut previous = None;
    for (row, mask) in out.iter_mut().enumerate() {
        let i = start + row;
        if values.is_null(i) {
            continue;
        }
        let value = values.value(i);
        let bits = match previous {
            Some((last, bits)) if last == value => bits,
            _ => {
                let bits = ordered.lookup(|pivot| value.cmp(literals.value(pivot)));
                previous = Some((value, bits));
                bits
            }
        };
        *mask |= bits;
    }
}

// Both interval construction and lookup must use the same ordered key for each type.
macro_rules! dispatch_primitive {
    ($data_type:expr, $apply:ident, $($other:pat => $fallback:expr),+ $(,)?) => {{
        use datafusion::arrow::datatypes::{
            DataType, Date32Type, Date64Type, DurationMicrosecondType,
            DurationMillisecondType, DurationNanosecondType, DurationSecondType,
            Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type,
            Time32MillisecondType, Time32SecondType, Time64MicrosecondType,
            Time64NanosecondType, TimeUnit, TimestampMicrosecondType,
            TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType,
            UInt8Type, UInt16Type, UInt32Type, UInt64Type,
        };
        use $crate::execution::classification::packed::{
            float_key, float32_key, uint64_key,
        };
        match $data_type {
            DataType::Int8 => $apply!(Int8Type, i64::from),
            DataType::Int16 => $apply!(Int16Type, i64::from),
            DataType::Int32 => $apply!(Int32Type, i64::from),
            DataType::Int64 => $apply!(Int64Type, |v| v),
            DataType::UInt8 => $apply!(UInt8Type, i64::from),
            DataType::UInt16 => $apply!(UInt16Type, i64::from),
            DataType::UInt32 => $apply!(UInt32Type, i64::from),
            DataType::UInt64 => $apply!(UInt64Type, uint64_key),
            DataType::Float32 => $apply!(Float32Type, float32_key),
            DataType::Float64 => $apply!(Float64Type, float_key),
            DataType::Date32 => $apply!(Date32Type, i64::from),
            DataType::Date64 => $apply!(Date64Type, |v| v),
            DataType::Time32(TimeUnit::Second) => $apply!(Time32SecondType, i64::from),
            DataType::Time32(TimeUnit::Millisecond) => {
                $apply!(Time32MillisecondType, i64::from)
            }
            DataType::Time64(TimeUnit::Microsecond) => {
                $apply!(Time64MicrosecondType, |v| v)
            }
            DataType::Time64(TimeUnit::Nanosecond) => {
                $apply!(Time64NanosecondType, |v| v)
            }
            DataType::Timestamp(TimeUnit::Second, _) => {
                $apply!(TimestampSecondType, |v| v)
            }
            DataType::Timestamp(TimeUnit::Millisecond, _) => {
                $apply!(TimestampMillisecondType, |v| v)
            }
            DataType::Timestamp(TimeUnit::Microsecond, _) => {
                $apply!(TimestampMicrosecondType, |v| v)
            }
            DataType::Timestamp(TimeUnit::Nanosecond, _) => {
                $apply!(TimestampNanosecondType, |v| v)
            }
            DataType::Duration(TimeUnit::Second) => {
                $apply!(DurationSecondType, |v| v)
            }
            DataType::Duration(TimeUnit::Millisecond) => {
                $apply!(DurationMillisecondType, |v| v)
            }
            DataType::Duration(TimeUnit::Microsecond) => {
                $apply!(DurationMicrosecondType, |v| v)
            }
            DataType::Duration(TimeUnit::Nanosecond) => {
                $apply!(DurationNanosecondType, |v| v)
            }
            $($other => $fallback,)+
        }
    }};
}
pub(super) use dispatch_primitive;

/// Positive Boolean formula (`AND`/`OR`) over strict non-NULL literal
/// comparisons targeting a single input column.
///
/// Every leaf is a strict comparison against a non-NULL literal of the same
/// column, so a SQL NULL input makes every leaf NULL (UNKNOWN) and the whole
/// formula NULL (membership bit `0`), matching `ColumnThresholds`'s NULL path.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "proto", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum ColumnPredicate {
    Compare(
        #[cfg_attr(feature = "proto", serde(with = "crate::proto::serde_proto::cmp_op"))]
        Operator,
        #[cfg_attr(feature = "proto", serde(with = "crate::proto::serde_proto"))]
        ScalarValue,
    ),
    And(Box<ColumnPredicate>, Box<ColumnPredicate>),
    Or(Box<ColumnPredicate>, Box<ColumnPredicate>),
}

#[derive(Clone, Copy)]
enum ThresholdRegion {
    Below,
    Equal(usize),
    Above(usize),
}

impl ColumnPredicate {
    pub(super) fn is_supported(&self) -> bool {
        match self {
            Self::Compare(op, lit) => StaticClassification::supports_comparison(*op, lit),
            Self::And(l, r) | Self::Or(l, r) => l.is_supported() && r.is_supported(),
        }
    }

    pub(super) fn leaf_count(&self) -> usize {
        match self {
            Self::Compare(..) => 1,
            Self::And(l, r) | Self::Or(l, r) => l.leaf_count() + r.leaf_count(),
        }
    }

    pub(super) fn is_homogeneous(&self) -> bool {
        fn check(pred: &ColumnPredicate, disjunction: bool) -> bool {
            match (pred, disjunction) {
                (ColumnPredicate::Compare(..), _) => true,
                (ColumnPredicate::And(l, r), false)
                | (ColumnPredicate::Or(l, r), true) => {
                    check(l, disjunction) && check(r, disjunction)
                }
                _ => false,
            }
        }
        check(self, matches!(self, Self::Or(..)))
    }

    pub(super) fn into_static_formula(self, input: usize) -> StaticFormula {
        match self {
            Self::Compare(op, lit) => {
                StaticFormula::Atom(StaticAtom::Literal(input, op, lit))
            }
            Self::And(l, r) => StaticFormula::And(
                Box::new(l.into_static_formula(input)),
                Box::new(r.into_static_formula(input)),
            ),
            Self::Or(l, r) => StaticFormula::Or(
                Box::new(l.into_static_formula(input)),
                Box::new(r.into_static_formula(input)),
            ),
        }
    }

    fn collect_literals(&self, out: &mut Vec<ScalarValue>) {
        match self {
            Self::Compare(_, lit) => out.push(lit.clone().normalize()),
            Self::And(l, r) | Self::Or(l, r) => {
                l.collect_literals(out);
                r.collect_literals(out);
            }
        }
    }

    fn eval_at(
        &self,
        leaf_pivots: &[usize],
        leaf_idx: &mut usize,
        region: ThresholdRegion,
    ) -> bool {
        match self {
            Self::Compare(op, _) => {
                let pivot = leaf_pivots[*leaf_idx];
                *leaf_idx += 1;
                let ord = match region {
                    ThresholdRegion::Below => Ordering::Less,
                    ThresholdRegion::Equal(p) => p.cmp(&pivot),
                    ThresholdRegion::Above(p) => {
                        if p < pivot {
                            Ordering::Less
                        } else {
                            Ordering::Greater
                        }
                    }
                };
                match op {
                    Operator::Lt => ord.is_lt(),
                    Operator::LtEq => ord.is_le(),
                    Operator::Eq => ord.is_eq(),
                    Operator::NotEq => ord.is_ne(),
                    Operator::Gt => ord.is_gt(),
                    Operator::GtEq => ord.is_ge(),
                    _ => false,
                }
            }
            Self::And(l, r) => {
                // Always traverse both children so `leaf_idx` advances in lockstep.
                let lhs = l.eval_at(leaf_pivots, leaf_idx, region);
                let rhs = r.eval_at(leaf_pivots, leaf_idx, region);
                lhs && rhs
            }
            Self::Or(l, r) => {
                let lhs = l.eval_at(leaf_pivots, leaf_idx, region);
                let rhs = r.eval_at(leaf_pivots, leaf_idx, region);
                lhs || rhs
            }
        }
    }
}

impl ColumnThresholds {
    pub(super) fn new(
        input: usize,
        rules: Vec<(ScalarValue, Operator, u64)>,
    ) -> Option<Self> {
        let predicates = rules
            .into_iter()
            .map(|(lit, op, bit)| (ColumnPredicate::Compare(op, lit), bit))
            .collect();
        Self::from_predicates(input, predicates)
    }

    pub(super) fn from_predicates(
        input: usize,
        rules: Vec<(ColumnPredicate, u64)>,
    ) -> Option<Self> {
        let mut all_literals = Vec::new();
        for (pred, _) in &rules {
            pred.collect_literals(&mut all_literals);
        }
        if all_literals.is_empty() {
            return None;
        }
        // Deduplicate identical normalized literals before building the Arrow
        // array so narrow dictionary-keyed types (e.g. Dictionary(Int8, Utf8))
        // do not exceed their key range on repeated conjunct thresholds.
        let mut unique_literals = Vec::with_capacity(all_literals.len());
        let mut unique_index =
            std::collections::HashMap::with_capacity(all_literals.len());
        let mut leaf_unique = Vec::with_capacity(all_literals.len());
        for lit in all_literals {
            let idx = *unique_index.entry(lit.clone()).or_insert_with(|| {
                let next = unique_literals.len();
                unique_literals.push(lit);
                next
            });
            leaf_unique.push(idx);
        }
        let literals = ScalarValue::iter_to_array(unique_literals).ok()?;
        let cmp =
            make_comparator(literals.as_ref(), literals.as_ref(), Default::default())
                .ok()?;
        let mut sorted: Vec<_> = (0..literals.len()).collect();
        sorted.sort_unstable_by(|&a, &b| cmp(a, b));
        sorted.dedup_by(|a, b| cmp(*a, *b).is_eq());
        let unique_pivots: Vec<usize> = (0..literals.len())
            .map(|i| sorted.binary_search_by(|&pivot| cmp(pivot, i)).ok())
            .collect::<Option<Vec<_>>>()?;
        let leaf_pivots: Vec<usize> =
            leaf_unique.into_iter().map(|u| unique_pivots[u]).collect();

        let eval_region = |region: ThresholdRegion| -> u64 {
            let mut mask = 0_u64;
            let mut leaf_idx = 0;
            for (pred, bit) in &rules {
                if pred.eval_at(&leaf_pivots, &mut leaf_idx, region) {
                    mask |= bit;
                }
            }
            debug_assert_eq!(leaf_idx, leaf_pivots.len());
            mask
        };

        let below = eval_region(ThresholdRegion::Below);
        let mut entries = Vec::with_capacity(sorted.len());
        for (p, &pivot) in sorted.iter().enumerate() {
            let equal = eval_region(ThresholdRegion::Equal(p));
            let above = eval_region(ThresholdRegion::Above(p));
            entries.push((pivot, equal, above));
        }
        let ordered = OrderedMasks { entries, below };
        macro_rules! prim_i64 {
            ($ty:ty, $to_key:expr) => {{
                let values = literals.as_primitive::<$ty>();
                ThresholdSearch::Primitive(ordered.primitive_intervals(
                    i64::MIN,
                    |key| key.checked_add(1),
                    |i| $to_key(values.value(i)),
                ))
            }};
        }
        let search = dispatch_primitive!(
            literals.data_type(),
            prim_i64,
            DataType::Decimal128(_, _) => {
                let values = literals.as_primitive::<Decimal128Type>();
                ThresholdSearch::Decimal128(ordered.primitive_intervals(
                    i128::MIN,
                    |key| key.checked_add(1),
                    |i| values.value(i),
                ))
            },
            _ => ThresholdSearch::Arrow { literals, ordered },
        );
        Some(Self { input, search })
    }

    pub(super) fn classify(
        &self,
        batch: &RecordBatch,
        start: usize,
        out: &mut [u64],
    ) -> Result<()> {
        self.classify_array(batch.column(self.input), start, out)
    }

    pub(super) fn classify_array(
        &self,
        input: &ArrayRef,
        start: usize,
        out: &mut [u64],
    ) -> Result<()> {
        let (literals, ordered) = match &self.search {
            ThresholdSearch::Primitive(intervals) => {
                macro_rules! classify {
                    ($ty:ty, $key:expr) => {
                        classify_primitive(
                            input.as_primitive::<$ty>(),
                            start,
                            out,
                            intervals,
                            $key,
                        )
                    };
                }
                dispatch_primitive!(
                    input.data_type(),
                    classify,
                    _ => unreachable!("unsupported primitive threshold type"),
                );
                return Ok(());
            }
            ThresholdSearch::Decimal128(intervals) => {
                classify_primitive(
                    input.as_primitive::<Decimal128Type>(),
                    start,
                    out,
                    intervals,
                    |x| x,
                );
                return Ok(());
            }
            ThresholdSearch::Arrow { literals, ordered } => (literals, ordered),
        };
        match (input.data_type(), literals.data_type()) {
            (DataType::Utf8, DataType::Utf8) => {
                classify_strings(
                    input.as_string::<i32>(),
                    literals.as_string::<i32>(),
                    start,
                    out,
                    ordered,
                );
                return Ok(());
            }
            (DataType::Utf8View, DataType::Utf8View) => {
                classify_strings(
                    input.as_string_view(),
                    literals.as_string_view(),
                    start,
                    out,
                    ordered,
                );
                return Ok(());
            }
            _ => {}
        }
        // Slicing before inspecting logical validity bounds even nullable
        // dictionary-key work to this governor slice.
        let values = input.slice(start, out.len());
        let valid = values.logical_nulls();
        let cmp =
            make_comparator(values.as_ref(), literals.as_ref(), Default::default())?;
        for (row, mask) in out.iter_mut().enumerate() {
            if valid.as_ref().is_some_and(|v| v.is_null(row)) {
                continue;
            }
            *mask |= ordered.lookup(|pivot| cmp(row, pivot));
        }
        Ok(())
    }

    /// Evaluate the compiled thresholds once against a single scalar value
    /// (used at compile time to precompute the out-of-partition default mask).
    pub(super) fn eval_scalar(&self, value: &ScalarValue) -> Result<u64> {
        if value.is_null() {
            return Ok(0);
        }
        let array = value.to_array_of_size(1)?;
        let mut mask = [0_u64];
        self.classify_array(&array, 0, &mut mask)?;
        Ok(mask[0])
    }
}

impl StaticClassification {
    #[cfg(test)]
    pub(crate) fn try_new(
        first_symbol_column: usize,
        symbols: &[SymbolColumn],
        rules: &[(usize, Operator, ScalarValue)],
    ) -> Option<Self> {
        Self::from_rules(
            first_symbol_column,
            symbols,
            rules
                .iter()
                .map(|(i, op, lit)| StaticRule::Literal(*i, *op, lit.clone())),
        )
    }

    #[cfg(test)]
    pub(crate) fn from_rules(
        first_symbol_column: usize,
        symbols: &[SymbolColumn],
        rules: impl ExactSizeIterator<Item = StaticRule>,
    ) -> Option<Self> {
        if symbols.len() != rules.len() || !(1..=64).contains(&symbols.len()) {
            return None;
        }
        let last = symbols.iter().map(|s| s.column.index()).max()?;
        let mut symbol_slots =
            vec![0; last.checked_sub(first_symbol_column)?.checked_add(1)?];
        for symbol in symbols {
            let slot = symbol_slots
                .get_mut(symbol.column.index().checked_sub(first_symbol_column)?)?;
            if *slot != 0 || !(1..=64).contains(&symbol.id.index()) {
                return None;
            }
            *slot = symbol.id.index();
        }
        Self::indexed_rules(symbols.iter().map(|s| 1 << (s.id.index() - 1)).zip(rules))
    }

    #[cfg(feature = "proto")]
    pub(crate) fn source_rules(&self) -> &[(u64, StaticRule)] {
        &self.source_rules
    }

    #[cfg(feature = "proto")]
    pub(crate) fn from_indexed_rules(rules: Vec<(u64, StaticRule)>) -> Option<Self> {
        Self::indexed_rules(rules.into_iter())
    }

    fn indexed_rules(rules: impl Iterator<Item = (u64, StaticRule)>) -> Option<Self> {
        let mut groups = BTreeMap::new();
        let mut navigation = StaticNavigation::default();
        #[cfg(feature = "proto")]
        let mut source_rules = Vec::new();
        for (bit, rule) in rules {
            #[cfg(feature = "proto")]
            source_rules.push((bit, rule.clone()));
            match rule {
                StaticRule::Literal(input, op, lit) => {
                    Self::supports_comparison(op, &lit).then_some(())?;
                    groups
                        .entry(input)
                        .or_insert_with(Vec::new)
                        .push((ColumnPredicate::Compare(op, lit), bit));
                }
                StaticRule::ColumnFormula(input, pred) => {
                    pred.is_supported().then_some(())?;
                    groups
                        .entry(input)
                        .or_insert_with(Vec::new)
                        .push((pred, bit));
                }
                rule => navigation.add(rule, bit)?,
            }
        }
        let (columns, literal_bits) = navigation.finalize(groups)?;
        let work_per_row =
            (columns.len() + navigation.group_count() + navigation.formula_work()).max(1);
        Some(Self {
            columns,
            literal_bits,
            work_per_row,
            navigation: (!navigation.is_empty()).then_some(navigation),
            #[cfg(feature = "proto")]
            source_rules,
        })
    }

    pub(in crate::execution) fn supports_comparison(
        op: Operator,
        lit: &ScalarValue,
    ) -> bool {
        !lit.is_null() && is_strict_comparison(op)
    }

    /// One independent bit per checked predicate. A match-aware symbol may own
    /// multiple conjuncts or share a conjunct with another symbol.
    pub(crate) fn for_predicates(rules: Vec<StaticRule>) -> Option<Self> {
        if !(1..=64).contains(&rules.len()) {
            return None;
        }
        Self::indexed_rules(
            rules
                .into_iter()
                .enumerate()
                .map(|(i, rule)| (1 << i, rule)),
        )
    }

    pub(crate) fn classify(
        &self,
        batch: &RecordBatch,
        start: usize,
        out: &mut [u64],
    ) -> Result<()> {
        for column in &self.columns {
            column.classify(batch, start, out)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn column_count(&self) -> usize {
        (self.columns.len() + self.navigation.as_ref().map_or(0, |nav| nav.group_count()))
            .max(1)
    }

    #[cfg(test)]
    pub(crate) fn append(
        &self,
        batch: &RecordBatch,
        range: Range<usize>,
        rows: &mut Vec<u64>,
    ) -> Result<()> {
        let start = rows.len();
        rows.resize(
            start + range.len(),
            self.navigation.as_ref().map_or(0, |nav| nav.always),
        );
        self.classify(batch, range.start, &mut rows[start..])
            .inspect_err(|_| rows.truncate(start))
    }
}

#[cfg(test)]
mod tests {
    use super::super::navigation::{
        NavigationInput, Neighbor, StaticAtom, StaticFormula,
    };
    use super::*;
    use crate::execution::storage::history_buffer::SharedHistoryBuffer;
    use datafusion::arrow::array::{Decimal128Array, Float64Array, Int64Array};
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };
    use std::cell::Cell;
    use std::sync::Arc;

    #[test]
    fn shifted_formulas_share_literal_columns_across_batches_and_partition_edges()
    -> Result<()> {
        let qty = |n| ScalarValue::Decimal128(Some(n), 5, 0);
        let previous = Neighbor {
            column: 1,
            shift: -1,
            default: None,
        };
        let high = StaticAtom::Literal(0, Operator::GtEq, qty(42));
        let rising = StaticAtom::Compare(1, Operator::Gt, previous);
        let classifier = StaticClassification::for_predicates(vec![
            StaticRule::Literal(0, Operator::LtEq, qty(20)),
            StaticRule::Formula(StaticFormula::And(
                Box::new(StaticFormula::Atom(high)),
                Box::new(StaticFormula::Atom(rising)),
            )),
            StaticRule::Constant(true),
            StaticRule::Literal(0, Operator::GtEq, qty(42)),
        ])
        .unwrap();
        assert!(classifier.columns.is_empty());
        assert_eq!(classifier.column_count(), 2);

        let batch = RecordBatch::try_from_iter([
            (
                "qty",
                Arc::new(
                    Decimal128Array::from(vec![
                        Some(20),
                        Some(21),
                        Some(41),
                        Some(42),
                        Some(43),
                        None,
                        Some(19),
                        Some(42),
                        Some(42),
                    ])
                    .with_precision_and_scale(5, 0)?,
                ) as ArrayRef,
            ),
            (
                "price",
                Arc::new(Int64Array::from(vec![
                    Some(115),
                    Some(125),
                    Some(105),
                    Some(109),
                    Some(500),
                    Some(530),
                    None,
                    Some(100),
                    Some(105),
                ])),
            ),
        ])?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let memory = MemoryConsumer::new("shared-thresholds").register(&pool);
        let mut history = SharedHistoryBuffer::new(batch.schema(), memory.new_empty());
        let batches = [batch.slice(0, 3), batch.slice(3, 6)];
        for b in &batches {
            history.append(b.clone())?;
        }
        let input = NavigationInput {
            origin: 0,
            ranges: &[0..4, 4..9],
            first_start: 0,
            last_end: 9,
        };
        let mut masks = Vec::new();
        let nav = classifier.navigation.as_ref().unwrap();
        for b in &batches {
            let start = masks.len();
            classifier.append(b, 0..b.num_rows(), &mut masks)?;
            nav.classify(&history, input, (start, b), 0, &mut masks[start..], &memory)?;
        }
        // The first 42 sees its predecessor across batches. The 43 starts a new partition.
        assert_eq!(masks, [5, 4, 4, 14, 12, 4, 5, 12, 14]);
        Ok(())
    }

    #[test]
    fn row_local_and_full_formula_banks_keep_standalone_thresholds() -> Result<()> {
        for (shift, literals) in [(0, 1), (-1, 63)] {
            let neighbor = Neighbor {
                column: 1,
                shift,
                default: None,
            };
            let formula = (0..literals).fold(
                StaticFormula::Atom(StaticAtom::Compare(1, Operator::Gt, neighbor)),
                |acc, n| {
                    StaticFormula::Or(
                        Box::new(acc),
                        Box::new(StaticFormula::Atom(StaticAtom::Literal(
                            0,
                            Operator::Eq,
                            ScalarValue::Int64(Some(n)),
                        ))),
                    )
                },
            );
            let classifier = Arc::new(
                StaticClassification::for_predicates(vec![
                    StaticRule::Literal(0, Operator::LtEq, ScalarValue::Int64(Some(20))),
                    StaticRule::Formula(formula),
                ])
                .unwrap(),
            );
            assert_eq!(classifier.columns.len(), 1);
            assert_eq!(classifier.column_count(), 3);
            assert_eq!(classifier.literal_bits, 1);
            let filter = classifier.partition_filter(1, &[]);
            if shift == 0 {
                let filter = filter.unwrap();
                let batch = RecordBatch::try_from_iter([(
                    "qty",
                    Arc::new(Int64Array::from(vec![20, 21])) as ArrayRef,
                )])?;
                let mut groups = [0, 0];
                filter.accumulate_batch(&batch, &[0, 1], &mut groups)?;
                assert_eq!(groups, [1, 0]);
            } else {
                assert!(filter.is_none());
            }
        }
        Ok(())
    }

    #[test]
    fn pre_sort_filter_keeps_thresholds_when_row_only_rules_share_the_classifier()
    -> Result<()> {
        use super::super::navigation::Neighbor;

        let build = |shift| {
            Arc::new(
                StaticClassification::indexed_rules(
                    [
                        (
                            1,
                            StaticRule::Literal(
                                0,
                                Operator::Gt,
                                ScalarValue::Int64(Some(2)),
                            ),
                        ),
                        (2, StaticRule::Constant(true)),
                        (
                            4,
                            StaticRule::IsNull(
                                Neighbor {
                                    column: 0,
                                    shift,
                                    default: None,
                                },
                                true,
                            ),
                        ),
                    ]
                    .into_iter(),
                )
                .unwrap(),
            )
        };
        let local = build(0);
        let filter = local.partition_filter(7, &[]).unwrap();
        assert_eq!(filter.required_mask(), 1);
        let batch = RecordBatch::try_from_iter([(
            "v",
            Arc::new(Int64Array::from(vec![1, 3, 2])) as ArrayRef,
        )])?;
        let mut groups = [0, 0];
        filter.accumulate_batch(&batch, &[0, 0, 1], &mut groups)?;
        assert_eq!(groups, [1, 0]);
        // Both literal alternatives may satisfy one group bit. An unknown
        // (nonliteral) alternative prevents this early presence proof.
        let mut clauses = [crate::nfa::RequiredAnchor {
            mask: 1 | 8,
            min_before: 0,
            max_before: None,
        }];
        let literals = Arc::new(
            StaticClassification::indexed_rules(
                [
                    (
                        1,
                        StaticRule::Literal(0, Operator::Lt, ScalarValue::Int64(Some(2))),
                    ),
                    (
                        8,
                        StaticRule::Literal(0, Operator::Gt, ScalarValue::Int64(Some(2))),
                    ),
                    (
                        2,
                        StaticRule::Literal(0, Operator::Gt, ScalarValue::Int64(Some(0))),
                    ),
                ]
                .into_iter(),
            )
            .unwrap(),
        );
        let filter = literals.partition_filter(2, &clauses).unwrap();
        let mut groups = [0; 3];
        filter.accumulate_batch(&batch, &[0, 1, 2], &mut groups)?;
        assert_eq!(groups, [filter.required_mask(), filter.required_mask(), 2]);
        assert!(local.partition_filter(0, &clauses).is_none());
        clauses[0].mask = 1 | 2;
        assert!(local.partition_filter(0, &clauses).is_none());
        assert!(local.partition_filter(6, &[]).is_none());
        assert!(build(1).partition_filter(7, &[]).is_none());
        Ok(())
    }

    #[test]
    fn pre_sort_filter_evaluates_row_local_formula_banks() -> Result<()> {
        let buy = StaticFormula::And(
            Box::new(StaticFormula::Atom(StaticAtom::Literal(
                0,
                Operator::Eq,
                ScalarValue::Int64(Some(0)),
            ))),
            Box::new(StaticFormula::Atom(StaticAtom::Literal(
                1,
                Operator::Gt,
                ScalarValue::Float64(Some(100.0)),
            ))),
        );
        let classifier = Arc::new(
            StaticClassification::for_predicates(vec![
                StaticRule::Formula(buy),
                StaticRule::Literal(0, Operator::Eq, ScalarValue::Int64(Some(1))),
            ])
            .unwrap(),
        );
        // Bit 1 is BUY (formula bank), bit 2 is RET (standalone literal).
        let filter = classifier.partition_filter(0b11, &[]).unwrap();
        assert_eq!(filter.required_mask(), 0b11);
        assert_eq!(filter.referenced_columns(), vec![0, 1]);
        let batch = RecordBatch::try_from_iter([
            (
                "is_ret",
                Arc::new(Int64Array::from(vec![0, 1, 0, 1])) as ArrayRef,
            ),
            (
                "amt",
                Arc::new(Float64Array::from(vec![150.0, 20.0, 50.0, 200.0])) as ArrayRef,
            ),
        ])?;
        let mut groups = [0, 0];
        // Group 0 has BUY (150.0) + RET -> 0b11.
        // Group 1 has small sale (50.0) + RET -> 0b10 (lacks BUY).
        filter.accumulate_batch(&batch, &[0, 0, 1, 1], &mut groups)?;
        assert_eq!(groups, [0b11, 0b10]);
        Ok(())
    }

    #[test]
    fn stable_numeric_intervals_preserve_sliced_nulls_and_existing_masks() {
        let lo = i64::MIN;
        let hi = i64::MAX;
        let intervals = [(lo, 1), (-5, 2), (2, 4), (hi, 8)];
        let raw = [
            lo,
            hi,
            -6,
            -17,
            -99,
            lo,
            -6,
            -14,
            -8,
            -5,
            7,
            190,
            2,
            hi - 1,
            7,
            hi,
        ];
        let values = Int64Array::from_iter(
            raw.into_iter()
                .cycle()
                .take(67)
                .enumerate()
                .map(|(i, value)| (i % 11 != 5).then_some(value)),
        );
        let mut masks = [16; 64];
        classify_primitive(&values, 2, &mut masks, &intervals, |x| x);
        for (row, mask) in masks.into_iter().enumerate() {
            let i = row + 2;
            let bits = if values.is_null(i) {
                0
            } else {
                match values.value(i) {
                    i64::MIN..=-6 => 1,
                    -5..=1 => 2,
                    i64::MAX => 8,
                    _ => 4,
                }
            };
            assert_eq!(mask, 16 | bits);
        }
    }

    #[test]
    fn alternating_numeric_intervals_return_to_scalar_search() {
        let values = Int64Array::from_iter_values(
            (0..64).map(|i| if i % 2 == 0 { -12 } else { 18 }),
        );
        // 2-interval direct path evaluates every key exactly once with zero probes.
        let two_intervals = [(i64::MIN, 1), (0, 2)];
        let keys = Cell::new(0);
        let mut masks = [0; 64];
        classify_primitive(&values, 0, &mut masks, &two_intervals, |x| {
            keys.set(keys.get() + 1);
            x
        });
        for (i, bits) in masks.into_iter().enumerate() {
            assert_eq!(bits, if i % 2 == 0 { 1 } else { 2 });
        }
        assert_eq!(keys.get(), values.len());

        // >=5 intervals use run detection and return to scalar search after two
        // failed interval probes.
        let five_intervals = [(i64::MIN, 1), (-10, 2), (0, 4), (10, 8), (20, 16)];
        let keys = Cell::new(0);
        let mut masks = [0; 64];
        classify_primitive(&values, 0, &mut masks, &five_intervals, |x| {
            keys.set(keys.get() + 1);
            x
        });
        for (i, bits) in masks.into_iter().enumerate() {
            assert_eq!(bits, if i % 2 == 0 { 1 } else { 8 });
        }
        assert_eq!(keys.get(), values.len() + 2);
    }

    #[test]
    fn small_interval_fast_paths_match_binary_search_across_int64_and_decimal128() {
        use datafusion::arrow::array::Decimal128Array;

        let i64_samples = [
            Some(i64::MIN),
            Some(-11),
            Some(-10),
            Some(-9),
            None,
            Some(-1),
            Some(0),
            Some(1),
            Some(9),
            Some(10),
            Some(11),
            Some(i64::MAX),
        ];
        let i64_arr = Int64Array::from(i64_samples.to_vec());
        let i64_cases: [&[(i64, u64)]; 5] = [
            &[(i64::MIN, 1)],
            &[(i64::MIN, 1), (0, 2)],
            &[(i64::MIN, 1), (-10, 2), (10, 4)],
            &[(i64::MIN, 1), (-10, 2), (0, 4), (10, 8)],
            &[(i64::MIN, 1), (-10, 2), (0, 4), (10, 8), (11, 16)],
        ];
        for intervals in i64_cases {
            let mut out = vec![32_u64; i64_samples.len()];
            classify_primitive(&i64_arr, 0, &mut out, intervals, |x| x);
            for (sample, &mask) in i64_samples.iter().zip(&out) {
                let expected = sample.map_or(0, |v| {
                    let idx = intervals[1..].partition_point(|&(cut, _)| cut <= v);
                    intervals[idx].1
                });
                assert_eq!(
                    mask,
                    32 | expected,
                    "i64 sample={sample:?} intervals={intervals:?}"
                );
            }
        }

        let i128_samples = [
            Some(i128::MIN),
            Some(-101),
            Some(-100),
            Some(-99),
            None,
            Some(-1),
            Some(0),
            Some(1),
            Some(99),
            Some(100),
            Some(101),
            Some(i128::MAX),
        ];
        let d128_arr = Decimal128Array::from(i128_samples.to_vec());
        let i128_cases: [&[(i128, u64)]; 5] = [
            &[(i128::MIN, 1)],
            &[(i128::MIN, 1), (0, 2)],
            &[(i128::MIN, 1), (-100, 2), (100, 4)],
            &[(i128::MIN, 1), (-100, 2), (0, 4), (100, 8)],
            &[(i128::MIN, 1), (-100, 2), (0, 4), (100, 8), (101, 16)],
        ];
        for intervals in i128_cases {
            let mut out = vec![64_u64; i128_samples.len()];
            classify_primitive(&d128_arr, 0, &mut out, intervals, |x| x);
            for (sample, &mask) in i128_samples.iter().zip(&out) {
                let expected = sample.map_or(0, |v| {
                    let idx = intervals[1..].partition_point(|&(cut, _)| cut <= v);
                    intervals[idx].1
                });
                assert_eq!(
                    mask,
                    64 | expected,
                    "i128 sample={sample:?} intervals={intervals:?}"
                );
            }
        }
    }

    #[test]
    fn floating_runs_use_normalized_order_at_every_crossing() {
        let cut = f64::from_bits(0x7ff8_0000_0000_0002);
        // Five intervals bypass the specialized scalar branches and exercise
        // run scanning across finite, infinite, and normalized NaN boundaries.
        let intervals = [
            (i64::MIN, 1),
            (float_key(-1.0), 2),
            (float_key(0.0), 4),
            (float_key(f64::INFINITY), 8),
            (float_key(cut), 16),
        ];
        let raw = [
            -0.0,
            0.0,
            1.0,
            f64::INFINITY,
            -2.0,
            -1.0,
            f64::NEG_INFINITY,
            f64::from_bits(0xfff8_0000_0000_0001),
            f64::from_bits(0x7ff8_0000_0000_0001),
            cut,
            f64::from_bits(0x7ff8_0000_0000_0010),
        ];
        let values = Float64Array::from_iter(
            raw.iter()
                .flat_map(|&v| std::iter::repeat_n(Some(v), 8))
                .enumerate()
                // Keep NULL payloads in the initial zero run so they do not
                // trigger the short-run fallback before later crossings.
                .map(|(i, v)| if i < 2 { None } else { v })
                .chain([None]),
        );
        let mut masks = vec![32; values.len()];
        classify_primitive(&values, 0, &mut masks, &intervals, float_key);
        for (value, bits) in values.iter().zip(masks) {
            let expected = value.map_or(0, |v| {
                let value = normalize_float(v);
                if value.total_cmp(&-1.0).is_lt() {
                    1
                } else if value.total_cmp(&0.0).is_lt() {
                    2
                } else if value.total_cmp(&f64::INFINITY).is_lt() {
                    4
                } else if value.total_cmp(&cut).is_lt() {
                    8
                } else {
                    16
                }
            });
            assert_eq!(bits, 32 | expected);
        }
    }

    #[test]
    fn mixed_formula_and_offset_expression_includes_formula_node_work() {
        use super::super::navigation::OffsetExpression;
        use datafusion::arrow::datatypes::{Field, Schema};
        use datafusion::physical_expr::PhysicalExpr;
        use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};

        let atom = |op, value| {
            Box::new(StaticFormula::Atom(StaticAtom::Literal(
                0,
                op,
                ScalarValue::Int64(Some(value)),
            )))
        };
        // (v >= 0 AND v = 1) OR v < 0 lowers to a 5-node formula tree.
        let formula = StaticFormula::Or(
            Box::new(StaticFormula::And(
                atom(Operator::GtEq, 0),
                atom(Operator::Eq, 1),
            )),
            atom(Operator::Lt, 0),
        );
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("v", 0)),
            Operator::Gt,
            Arc::new(Literal::new(ScalarValue::Int64(Some(5)))),
        ));
        let inputs = vec![Neighbor {
            column: 0,
            shift: 0,
            default: None,
        }];
        let expr = OffsetExpression::try_new(
            Arc::clone(&predicate),
            inputs.clone(),
            Arc::clone(&schema),
        )
        .unwrap();
        let classifier = StaticClassification::for_predicates(vec![
            StaticRule::Formula(formula),
            StaticRule::Expr(expr),
        ])
        .unwrap();
        let nav = classifier.navigation.as_ref().unwrap();
        let formula_work = nav.formula_work();
        assert_eq!(formula_work, 5);
        assert_eq!(
            classifier.work_per_row,
            classifier.column_count() + formula_work
        );
        assert!(classifier.work_per_row > classifier.column_count());

        // Without formula banks, work_per_row matches column_count().
        let offset_only = StaticClassification::for_predicates(vec![StaticRule::Expr(
            OffsetExpression::try_new(predicate, inputs, schema).unwrap(),
        )])
        .unwrap();
        assert_eq!(offset_only.navigation.as_ref().unwrap().formula_work(), 0);
        assert_eq!(offset_only.work_per_row, offset_only.column_count());
    }

    #[test]
    fn column_formula_ranges_and_disjunctions_match_direct_evaluation() -> Result<()> {
        let i64_cmp = |op, v| ColumnPredicate::Compare(op, ScalarValue::Int64(Some(v)));
        let range = ColumnPredicate::And(
            Box::new(i64_cmp(Operator::GtEq, 16)),
            Box::new(i64_cmp(Operator::LtEq, 42)),
        );
        let disjoint = ColumnPredicate::Or(
            Box::new(i64_cmp(Operator::Lt, 0)),
            Box::new(i64_cmp(Operator::Gt, 100)),
        );
        let impossible = ColumnPredicate::And(
            Box::new(i64_cmp(Operator::Gt, 20)),
            Box::new(i64_cmp(Operator::Lt, 10)),
        );
        let tautology = ColumnPredicate::Or(
            Box::new(i64_cmp(Operator::Eq, 5)),
            Box::new(i64_cmp(Operator::NotEq, 5)),
        );
        let classifier = Arc::new(
            StaticClassification::for_predicates(vec![
                StaticRule::ColumnFormula(0, range),
                StaticRule::Literal(0, Operator::GtEq, ScalarValue::Int64(Some(25))),
                StaticRule::Literal(0, Operator::LtEq, ScalarValue::Int64(Some(24))),
                StaticRule::ColumnFormula(0, disjoint),
                StaticRule::ColumnFormula(0, impossible),
                StaticRule::ColumnFormula(0, tautology),
            ])
            .unwrap(),
        );
        assert_eq!(classifier.columns.len(), 1);
        assert!(classifier.navigation.is_none());
        assert_eq!(classifier.literal_bits, 0b11_1111);

        let samples = [
            Some(i64::MIN),
            Some(-1),
            Some(0),
            Some(5),
            Some(15),
            Some(16),
            Some(24),
            Some(25),
            Some(42),
            Some(43),
            Some(100),
            Some(101),
            Some(i64::MAX),
            None,
        ];
        let batch = RecordBatch::try_from_iter([(
            "qty",
            Arc::new(Int64Array::from(samples.to_vec())) as ArrayRef,
        )])?;
        let mut masks = Vec::new();
        classifier.append(&batch, 0..samples.len(), &mut masks)?;
        for (sample, &mask) in samples.iter().zip(&masks) {
            let expected = sample.map_or(0, |v| {
                u64::from((16..=42).contains(&v))
                    | (u64::from(v >= 25) << 1)
                    | (u64::from(v <= 24) << 2)
                    | (u64::from(!(0..=100).contains(&v)) << 3)
                    | (1 << 5)
            });
            assert_eq!(mask, expected, "sample={sample:?}");
        }

        // Pre-sort partition filter sees ColumnFormula bits identically to atomic literals.
        let filter = classifier.partition_filter(0b111, &[]).unwrap();
        assert_eq!(filter.required_mask(), 0b111);
        let group_batch = RecordBatch::try_from_iter([(
            "qty",
            Arc::new(Int64Array::from(vec![Some(10), Some(30), Some(50), None]))
                as ArrayRef,
        )])?;
        let mut groups = [0_u64; 2];
        filter.accumulate_batch(&group_batch, &[0, 0, 1, 1], &mut groups)?;
        // Group 0 has 10 (bit 2) and 30 (bits 0, 1) -> satisfies 0b111.
        // Group 1 has 50 (bit 1 only) and NULL -> missing bits 0 and 2.
        assert_eq!(groups, [0b111, 0b010]);

        // Decimal128 range conjunction (C47 shape) compiles into one 3-interval search.
        let dec = |v| ScalarValue::Decimal128(Some(v), 15, 2);
        let dec_range = ColumnPredicate::And(
            Box::new(ColumnPredicate::Compare(Operator::GtEq, dec(10_000_000))),
            Box::new(ColumnPredicate::Compare(Operator::Lt, dec(25_000_000))),
        );
        let dec_cls = StaticClassification::for_predicates(vec![
            StaticRule::Literal(0, Operator::Lt, dec(10_000_000)),
            StaticRule::ColumnFormula(0, dec_range),
            StaticRule::Literal(0, Operator::GtEq, dec(25_000_000)),
        ])
        .unwrap();
        assert_eq!(dec_cls.columns.len(), 1);
        assert!(dec_cls.navigation.is_none());
        let dec_samples = [
            Some(9_999_999_i128),
            Some(10_000_000),
            Some(24_999_999),
            Some(25_000_000),
            None,
        ];
        let dec_batch = RecordBatch::try_from_iter([(
            "price",
            Arc::new(
                Decimal128Array::from(dec_samples.to_vec())
                    .with_precision_and_scale(15, 2)?,
            ) as ArrayRef,
        )])?;
        let mut dec_masks = Vec::new();
        dec_cls.append(&dec_batch, 0..dec_samples.len(), &mut dec_masks)?;
        assert_eq!(dec_masks, [0b001, 0b010, 0b010, 0b100, 0]);

        // Float64 range preserves normalized -0.0 and total-order NaN/Inf/NULL.
        let f_cmp = |op, v| ColumnPredicate::Compare(op, ScalarValue::Float64(Some(v)));
        let f_cls = StaticClassification::for_predicates(vec![
            StaticRule::ColumnFormula(
                0,
                ColumnPredicate::And(
                    Box::new(f_cmp(Operator::GtEq, 0.0)),
                    Box::new(f_cmp(Operator::LtEq, 1.0)),
                ),
            ),
            StaticRule::Literal(0, Operator::Gt, ScalarValue::Float64(Some(1.0))),
        ])
        .unwrap();
        let f_samples = [
            Some(f64::NEG_INFINITY),
            Some(-0.0),
            Some(0.0),
            Some(0.5),
            Some(1.0),
            Some(f64::INFINITY),
            Some(f64::NAN),
            None,
        ];
        let f_batch = RecordBatch::try_from_iter([(
            "v",
            Arc::new(Float64Array::from(f_samples.to_vec())) as ArrayRef,
        )])?;
        let mut f_masks = Vec::new();
        f_cls.append(&f_batch, 0..f_samples.len(), &mut f_masks)?;
        assert_eq!(f_masks, [0, 1, 1, 1, 1, 2, 2, 0]);

        // Shifted FormulaBank + large (>32 leaf) non-homogeneous ColumnFormula must
        // keep standalone ColumnThresholds instead of failing classification.
        let mut big_or = i64_cmp(Operator::Eq, 1);
        for v in 2..=32 {
            big_or =
                ColumnPredicate::Or(Box::new(big_or), Box::new(i64_cmp(Operator::Eq, v)));
        }
        let big_mixed =
            ColumnPredicate::And(Box::new(big_or), Box::new(i64_cmp(Operator::Lt, 100)));
        assert_eq!(big_mixed.leaf_count(), 33);
        assert!(!big_mixed.is_homogeneous());
        let shifted = StaticRule::Formula(StaticFormula::And(
            Box::new(StaticFormula::Atom(StaticAtom::Literal(
                0,
                Operator::Gt,
                ScalarValue::Int64(Some(0)),
            ))),
            Box::new(StaticFormula::Atom(StaticAtom::Compare(
                1,
                Operator::Gt,
                Neighbor {
                    column: 1,
                    shift: -1,
                    default: None,
                },
            ))),
        ));
        let mixed_cls = StaticClassification::for_predicates(vec![
            shifted,
            StaticRule::ColumnFormula(0, big_mixed),
        ])
        .expect(
            "large non-homogeneous ColumnFormula should fall back to ColumnThresholds",
        );
        assert_eq!(mixed_cls.columns.len(), 1);
        let check_batch = RecordBatch::try_from_iter([
            (
                "k",
                Arc::new(Int64Array::from(vec![Some(1), Some(32), Some(33), None]))
                    as ArrayRef,
            ),
            (
                "p",
                Arc::new(Int64Array::from(vec![Some(1), Some(2), Some(3), Some(4)]))
                    as ArrayRef,
            ),
        ])?;
        let mut check_masks = Vec::new();
        mixed_cls.append(&check_batch, 0..4, &mut check_masks)?;
        assert_eq!(check_masks, [2, 2, 0, 0]);
        Ok(())
    }
}
