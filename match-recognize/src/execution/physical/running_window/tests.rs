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

use super::*;
use datafusion::arrow::array::{BinaryViewArray, StringArray, StringViewArray};
use datafusion::arrow::buffer::{NullBuffer, OffsetBuffer};
use datafusion::arrow::datatypes::Field;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

#[test]
fn boundaries_and_navigation_survive_every_batch_split() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("mn", DataType::Int64, true),
        Field::new("seq", DataType::Int64, false),
        Field::new("part", DataType::Int64, false),
        Field::new("value", DataType::Int64, true),
        Field::new("mask", DataType::Boolean, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                None,
                None,
                Some(2),
                Some(2),
                Some(2),
            ])),
            Arc::new(Int64Array::from(vec![1, 2, 3, 1, 2, 0, 0, 1, 2, 3])),
            Arc::new(Int64Array::from(vec![1, 1, 1, 2, 3, 3, 3, 3, 3, 3])),
            Arc::new(Int64Array::from(vec![
                Some(10),
                None,
                Some(30),
                Some(40),
                Some(50),
                Some(60),
                Some(70),
                Some(80),
                Some(90),
                Some(100),
            ])),
            Arc::new(BooleanArray::from(vec![
                true, true, true, true, true, true, true, false, true, true,
            ])),
        ],
    )?;
    let operations = [
        Operation::Count,
        Operation::Sum,
        Operation::First(1),
        Operation::Last(1),
    ];
    let expected = [
        vec![
            Some(1),
            Some(1),
            Some(2),
            Some(1),
            Some(1),
            Some(0),
            Some(0),
            Some(0),
            Some(1),
            Some(2),
        ],
        vec![
            Some(10),
            Some(10),
            Some(40),
            Some(40),
            Some(50),
            None,
            None,
            None,
            Some(90),
            Some(190),
        ],
        vec![
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(100),
        ],
        vec![
            None,
            Some(10),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(90),
        ],
    ];
    let mut fields = schema.fields().to_vec();
    fields.extend(
        (0..4).map(|i| Arc::new(Field::new(format!("result{i}"), DataType::Int64, true))),
    );
    let output = Arc::new(Schema::new(fields));
    for size in 1..=batch.num_rows() {
        let mut state = RunningState {
            measures: operations
                .iter()
                .map(|&op| Measure {
                    op,
                    value: Arc::new(Column::new("value", 3)),
                    mask: Some(Arc::new(Column::new("mask", 4))),
                    output: DataType::Int64,
                    default_value: None,
                })
                .collect(),
            states: operations.iter().map(|_| Carry::default()).collect(),
            keys: vec![2],
            mn: 0,
            seq: 1,
            previous: None,
            pending: None,
            max_lookahead: 0,
            input_schema: Arc::clone(&schema),
            reservation: MemoryConsumer::new("test")
                .register(TaskContext::default().memory_pool()),
        };
        let mut actual = vec![vec![]; 4];
        for start in (0..batch.num_rows()).step_by(size) {
            let result = state.batch(
                batch.slice(start, size.min(batch.num_rows() - start)),
                Arc::clone(&output),
            )?;
            for (i, values) in actual.iter_mut().enumerate() {
                let array = result
                    .column(5 + i)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                values.extend(array.iter());
            }
        }
        assert_eq!(actual, expected, "batch_size={size}");
    }
    Ok(())
}

#[test]
fn wrapping_numeric_and_total_order() -> Result<()> {
    use datafusion::arrow::array::{Decimal128Array, Float64Array};
    let measure = |op, output| Measure {
        op,
        value: Arc::new(Column::new("x", 0)),
        mask: None,
        output,
        default_value: None,
    };
    let values: ArrayRef = Arc::new(Int64Array::from(vec![i64::MAX, 1]));
    let wrapped = numeric(
        &measure(Operation::Sum, DataType::Int64),
        &mut Carry::default(),
        &values,
        &[true, false],
        |_| true,
    )?;
    assert_eq!(
        ScalarValue::try_from_array(&wrapped, 1)?,
        ScalarValue::Int64(Some(i64::MIN))
    );
    let values: ArrayRef =
        Arc::new(Decimal128Array::from(vec![999, 1]).with_precision_and_scale(3, 1)?);
    let result = numeric(
        &measure(Operation::Sum, DataType::Decimal128(3, 1)),
        &mut Carry::default(),
        &values,
        &[true, false],
        |_| true,
    )?;
    assert_eq!(
        ScalarValue::try_from_array(&result, 1)?,
        ScalarValue::Decimal128(Some(1000), 3, 1)
    );
    let values: ArrayRef =
        Arc::new(Decimal128Array::from(vec![10, 21]).with_precision_and_scale(3, 1)?);
    let result = numeric(
        &measure(Operation::Avg, DataType::Decimal128(7, 5)),
        &mut Carry::default(),
        &values,
        &[true, false],
        |_| true,
    )?;
    assert_eq!(
        ScalarValue::try_from_array(&result, 1)?,
        ScalarValue::Decimal128(Some(155000), 7, 5)
    );
    let mut carry = Carry::default();
    let first_avg = numeric(
        &measure(Operation::Avg, DataType::Decimal128(7, 5)),
        &mut carry,
        &values.slice(0, 1),
        &[true],
        |_| true,
    )?;
    assert_eq!(
        ScalarValue::try_from_array(&first_avg, 0)?,
        ScalarValue::Decimal128(Some(100000), 7, 5)
    );
    assert_eq!(carry.value, Some(ScalarValue::Decimal128(Some(10), 3, 1)));
    let next_avg = numeric(
        &measure(Operation::Avg, DataType::Decimal128(7, 5)),
        &mut carry,
        &values.slice(1, 1),
        &[false],
        |_| true,
    )?;
    assert_eq!(
        ScalarValue::try_from_array(&next_avg, 0)?,
        ScalarValue::Decimal128(Some(155000), 7, 5)
    );
    let overflow: ArrayRef = Arc::new(
        Decimal128Array::from(vec![9 * 10_i128.pow(37), 9 * 10_i128.pow(37)])
            .with_precision_and_scale(38, 0)?,
    );
    let err = numeric(
        &measure(Operation::Avg, DataType::Decimal128(38, 0)),
        &mut Carry::default(),
        &overflow,
        &[true, false],
        |_| true,
    )
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("Arithmetic Overflow in AvgAccumulator"),
        "{err}"
    );
    for op in [Operation::Sum, Operation::Avg] {
        let values: ArrayRef = Arc::new(Float64Array::from(vec![-0.0]));
        let result = numeric(
            &measure(op, DataType::Float64),
            &mut Carry::default(),
            &values,
            &[true],
            |_| true,
        )?;
        assert_eq!(
            result
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .value(0)
                .to_bits(),
            0.0f64.to_bits()
        );
    }
    let values: ArrayRef = Arc::new(Float64Array::from(vec![0.0, -0.0, f64::NAN]));
    let min = numeric(
        &measure(Operation::Min, DataType::Float64),
        &mut Carry::default(),
        &values,
        &[true, false, false],
        |_| true,
    )?;
    assert_eq!(
        min.as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(2)
            .to_bits(),
        (-0.0f64).to_bits()
    );
    let max = numeric(
        &measure(Operation::Max, DataType::Float64),
        &mut Carry::default(),
        &values,
        &[true, false, false],
        |_| true,
    )?;
    assert!(
        max.as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(2)
            .is_nan()
    );
    Ok(())
}

#[test]
fn navigation_carries_nested_values_and_repeats_payload() -> Result<()> {
    use datafusion::arrow::array::{ListArray, StringArray};
    use datafusion::arrow::datatypes::Int32Type;
    let reservation =
        MemoryConsumer::new("navigation").register(TaskContext::default().memory_pool());
    let mut state = Carry::default();
    let first: ArrayRef =
        Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>([Some(
            vec![Some(1), None],
        )]));
    navigation(
        Operation::First(0),
        0,
        &mut state,
        &first,
        &[true],
        |_| true,
        &reservation,
    )?;
    let second: ArrayRef =
        Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>([Some(
            vec![Some(3)],
        )]));
    let result = navigation(
        Operation::First(0),
        0,
        &mut state,
        &second,
        &[false],
        |_| true,
        &reservation,
    )?;
    assert_eq!(result.as_ref(), first.as_ref());
    let value = "x".repeat(200);
    let values: ArrayRef = Arc::new(StringArray::from(vec![value.as_str(); 20]));
    let result = navigation(
        Operation::First(0),
        0,
        &mut Carry::default(),
        &values,
        &[false; 20],
        |_| true,
        &reservation,
    )?;
    assert_eq!(result.as_ref(), values.as_ref());
    Ok(())
}

#[test]
fn shift_prev_and_next_survive_every_batch_split_and_preserve_sql_nulls() -> Result<()> {
    // Two matches in part 1 (len 6 and len 4, including pre/post nav buffer rows
    // with negative/high seq), an unmatched NULL-mn row, and a 3-row match in part 2.
    // Includes SQL NULL data values alongside non-null default (-99) to ensure
    // in-bounds SQL NULL stays NULL while out-of-bounds / no-anchor yields -99.
    let schema = Arc::new(Schema::new(vec![
        Field::new("mn", DataType::Int64, true),
        Field::new("seq", DataType::Int64, false),
        Field::new("part", DataType::Int64, false),
        Field::new("value", DataType::Int64, true),
        Field::new("mask", DataType::Boolean, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(2),
                Some(2),
                Some(2),
                Some(2),
                None,
                Some(1),
                Some(1),
                Some(1),
            ])),
            Arc::new(Int64Array::from(vec![
                -1, 0, 1, 2, 3, 100, -1, 0, 1, 100, 0, 0, 1, 2,
            ])),
            Arc::new(Int64Array::from(vec![
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2,
            ])),
            Arc::new(Int64Array::from(vec![
                Some(5),
                None,
                Some(20),
                Some(30),
                None,
                Some(50),
                Some(60),
                Some(70),
                None,
                Some(90),
                Some(999),
                Some(100),
                Some(110),
                Some(120),
            ])),
            Arc::new(BooleanArray::from(vec![
                false, true, false, true, true, false, false, true, true, false, false,
                true, true, false,
            ])),
        ],
    )?;
    let default_val = ScalarValue::Int64(Some(-99));
    let specs: Vec<(Operation, bool)> = vec![
        // (op, has_mask)
        (
            Operation::ShiftPrev {
                anchor: Some(LogicalAnchor::First(1)),
                offset: 1,
            },
            true,
        ),
        (
            Operation::ShiftPrev {
                anchor: Some(LogicalAnchor::Last(1)),
                offset: 2,
            },
            true,
        ),
        (
            Operation::ShiftNext {
                anchor: Some(LogicalAnchor::First(1)),
                offset: 1,
            },
            true,
        ),
        (
            Operation::ShiftNext {
                anchor: Some(LogicalAnchor::Last(1)),
                offset: 2,
            },
            true,
        ),
        (
            Operation::ShiftPrev {
                anchor: None,
                offset: 1,
            },
            false,
        ),
        (
            Operation::ShiftNext {
                anchor: None,
                offset: 2,
            },
            false,
        ),
        (
            Operation::ShiftNext {
                anchor: Some(LogicalAnchor::Last(0)),
                offset: 0,
            },
            true,
        ),
    ];

    let mut fields = schema.fields().to_vec();
    fields.extend(
        (0..specs.len())
            .map(|i| Arc::new(Field::new(format!("r{i}"), DataType::Int64, true))),
    );
    let output_schema = Arc::new(Schema::new(fields));

    let run_with_batch_size = |batch_size: usize| -> Result<Vec<Vec<Option<i64>>>> {
        let measures: Vec<Measure> = specs
            .iter()
            .map(|&(op, has_mask)| Measure {
                op,
                value: Arc::new(Column::new("value", 3)),
                mask: has_mask.then(|| Arc::new(Column::new("mask", 4)) as _),
                output: DataType::Int64,
                default_value: Some(default_val.clone()),
            })
            .collect();
        let max_lookahead = measures
            .iter()
            .map(|m| match m.op {
                Operation::ShiftNext { offset, .. } => offset,
                _ => 0,
            })
            .max()
            .unwrap_or(0);
        let mut state = RunningState {
            measures,
            states: specs.iter().map(|_| Carry::default()).collect(),
            keys: vec![2],
            mn: 0,
            seq: 1,
            previous: None,
            pending: None,
            max_lookahead,
            input_schema: Arc::clone(&schema),
            reservation: MemoryConsumer::new("test-shift")
                .register(TaskContext::default().memory_pool()),
        };
        let mut out_cols = vec![Vec::new(); specs.len()];
        let mut push_batch = |res: RecordBatch| {
            for (i, dst) in out_cols.iter_mut().enumerate() {
                let arr = res
                    .column(5 + i)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                dst.extend(arr.iter());
            }
        };
        for start in (0..batch.num_rows()).step_by(batch_size) {
            let chunk = batch.slice(start, batch_size.min(batch.num_rows() - start));
            if let Some(res) =
                state.push_with_lookahead(chunk, Arc::clone(&output_schema))?
            {
                push_batch(res);
            }
        }
        if let Some(res) = state.flush_pending(Arc::clone(&output_schema))? {
            push_batch(res);
        }
        Ok(out_cols)
    };

    // Baseline: full single batch.
    let baseline = run_with_batch_size(batch.num_rows())?;
    // Spot-check key SQL NULL vs default semantics on Match 1 (rows 0..6):
    // mask=[F, T(1), F, T(3), T(4), F], value=[5, NULL, 20, 30, NULL, 50]
    // spec 0: PREV(FIRST(1), 1, -99): 2nd match is row 3 -> target row 2 (20)
    assert_eq!(
        &baseline[0][0..6],
        &[
            Some(-99),
            Some(-99),
            Some(-99),
            Some(20),
            Some(20),
            Some(20)
        ]
    );
    // spec 1: PREV(LAST(1), 2, -99):
    //   row 3: 2nd-last match is row 1 -> 1-2 OOB -> -99
    //   row 4: 2nd-last match is row 3 -> 3-2 = row 1 -> SQL NULL (NOT -99!)
    assert_eq!(
        &baseline[1][0..6],
        &[Some(-99), Some(-99), Some(-99), Some(-99), None, None]
    );
    // spec 2: NEXT(FIRST(1), 1, -99): 2nd match is row 3 -> target row 4 -> SQL NULL!
    assert_eq!(
        &baseline[2][0..6],
        &[Some(-99), Some(-99), Some(-99), None, None, None]
    );
    // spec 3: NEXT(LAST(1), 2, -99):
    //   row 3: 2nd-last match is row 1 -> 1+2 = row 3 (30)
    //   row 4: 2nd-last match is row 3 -> 3+2 = row 5 (50)
    assert_eq!(
        &baseline[3][0..6],
        &[
            Some(-99),
            Some(-99),
            Some(-99),
            Some(30),
            Some(50),
            Some(50)
        ]
    );
    // spec 4: unmasked PREV(1, -99): row 2 -> row 1 (SQL NULL!), row 0 -> -99
    assert_eq!(
        &baseline[4][0..6],
        &[Some(-99), Some(5), None, Some(20), Some(30), None]
    );
    // spec 5: unmasked NEXT(2, -99): row 4,5 -> OOB (-99); row 2 -> row 4 (SQL NULL!)
    assert_eq!(
        &baseline[5][0..6],
        &[Some(20), Some(30), None, Some(50), Some(-99), Some(-99)]
    );

    // Every single batch split size 1..=N must produce bit-identical results!
    for size in 1..batch.num_rows() {
        let actual = run_with_batch_size(size)?;
        assert_eq!(actual, baseline, "shift mismatch at batch_size={size}");
    }
    Ok(())
}

#[test]
fn shift_handles_null_typed_input_and_repeated_string_defaults() -> Result<()> {
    use datafusion::arrow::array::NullArray;

    let reservation =
        MemoryConsumer::new("shift-null").register(TaskContext::default().memory_pool());
    let measure = Measure {
        op: Operation::ShiftPrev {
            anchor: Some(LogicalAnchor::First(0)),
            offset: 1,
        },
        value: Arc::new(Column::new("n", 0)),
        mask: None,
        output: DataType::Int64,
        default_value: Some(ScalarValue::Int64(Some(42))),
    };
    let null_values: ArrayRef = Arc::new(NullArray::new(3));
    let out = shift(
        ShiftDirection::Prev,
        Some(LogicalAnchor::First(0)),
        1,
        &measure,
        &mut Carry::default(),
        &null_values,
        &[true, false, false],
        |row| row == 1,
        &reservation,
    )?;
    let out = out.as_any().downcast_ref::<Int64Array>().unwrap();
    // Row 0: no anchor yet -> default 42; row 1: first match -> target row 0 (SQL NULL);
    // row 2: retains SQL NULL from row 0.
    assert_eq!(out, &Int64Array::from(vec![Some(42), None, None]));

    let next = shift(
        ShiftDirection::Next(&[3; 3]),
        Some(LogicalAnchor::First(0)),
        1,
        &measure,
        &mut Carry::default(),
        &null_values,
        &[true, false, false],
        |row| row == 1,
        &reservation,
    )?;
    assert_eq!(
        next.as_primitive::<datafusion::arrow::datatypes::Int64Type>(),
        &Int64Array::from(vec![Some(42), None, None])
    );

    // A missing anchor repeats the resolved string default.
    let big_default = "d".repeat(200);
    let str_measure = Measure {
        op: Operation::ShiftNext {
            anchor: Some(LogicalAnchor::Last(0)),
            offset: 1,
        },
        value: Arc::new(Column::new("s", 0)),
        mask: None,
        output: DataType::Utf8View,
        default_value: Some(ScalarValue::Utf8View(Some(big_default.clone()))),
    };
    let str_values: ArrayRef = Arc::new(StringViewArray::from(vec!["a"; 20]));
    let match_end = vec![20usize; 20];
    let result = shift(
        ShiftDirection::Next(&match_end),
        Some(LogicalAnchor::Last(0)),
        1,
        &str_measure,
        &mut Carry::default(),
        &str_values,
        &[false; 20],
        |_| false,
        &reservation,
    )?;
    assert_eq!(
        result.as_string_view(),
        &StringViewArray::from(vec![big_default.as_str(); 20])
    );
    Ok(())
}

fn lookahead_batch(values: ArrayRef, start: i64) -> Result<RecordBatch> {
    let len = values.len();
    RecordBatch::try_from_iter(vec![
        ("mn", Arc::new(Int64Array::from(vec![1; len])) as ArrayRef),
        (
            "seq",
            Arc::new(Int64Array::from_iter_values(start..start + len as i64)),
        ),
        ("value", values),
    ])
    .map_err(Into::into)
}

fn lookahead_state(
    schema: SchemaRef,
    offset: usize,
    pool: &Arc<dyn MemoryPool>,
) -> (RunningState, SchemaRef) {
    let mut fields = schema.fields().to_vec();
    fields.push(Arc::new(Field::new("next", DataType::Int64, true)));
    let output = Arc::new(Schema::new(fields));
    (
        RunningState {
            measures: vec![Measure {
                op: Operation::ShiftNext {
                    anchor: None,
                    offset,
                },
                value: Arc::new(Column::new("seq", 1)),
                mask: None,
                output: DataType::Int64,
                default_value: Some(ScalarValue::Int64(None)),
            }],
            states: vec![Carry::default()],
            keys: vec![],
            mn: 0,
            seq: 1,
            previous: None,
            pending: None,
            max_lookahead: offset,
            input_schema: schema,
            reservation: MemoryConsumer::new("lookahead-test").register(pool),
        },
        output,
    )
}

#[test]
fn nested_view_lookahead_retains_only_the_tail() -> Result<()> {
    for list in [false, true] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
        let field = Arc::new(Field::new("item", DataType::Utf8View, true));
        let make_batch = |batch: i64| -> Result<RecordBatch> {
            let large = "x".repeat(32 * 1024);
            let tail = format!("small retained value from batch {batch}");
            let values: ArrayRef =
                Arc::new(StringViewArray::from(vec![large.as_str(), &tail]));
            let nested: ArrayRef = if list {
                Arc::new(ListArray::new(
                    Arc::clone(&field),
                    OffsetBuffer::new(vec![0, 1, 2].into()),
                    values,
                    None,
                ))
            } else {
                Arc::new(StructArray::new(
                    vec![Arc::clone(&field)].into(),
                    vec![values],
                    None,
                ))
            };
            lookahead_batch(nested, batch * 2)
        };
        let (mut state, output) = lookahead_state(make_batch(0)?.schema(), 1, &pool);
        for batch in 0..128 {
            let incoming = make_batch(batch)?;
            let expected = incoming.slice(1, 1);
            let out = state
                .push_with_lookahead(incoming, Arc::clone(&output))?
                .unwrap();
            assert_eq!(out.num_rows(), if batch == 0 { 1 } else { 2 });
            assert_eq!(state.pending.as_ref().unwrap(), &expected);
            assert!(state.retained_bytes() < 4096, "batch {batch}, list={list}");
            assert_eq!(pool.reserved(), state.retained_bytes());
        }
        assert_eq!(state.flush_pending(output)?.unwrap().num_rows(), 1);
    }
    Ok(())
}

#[test]
fn unused_shift_default_is_neither_materialized_nor_retained() -> Result<()> {
    for next in [false, true] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024));
        let reservation = MemoryConsumer::new("unused-default").register(&pool);
        // A compact fixture makes the retained-memory bound independent of
        // Arrow's initial builder capacity.
        let values: ArrayRef = Arc::new(
            StringViewArray::from(vec![
                Some("a value long enough to have a backing buffer"),
                None,
            ])
            .gc(),
        );
        let measure = Measure {
            op: if next {
                Operation::ShiftNext {
                    anchor: None,
                    offset: 0,
                }
            } else {
                Operation::ShiftPrev {
                    anchor: None,
                    offset: 0,
                }
            },
            value: Arc::new(Column::new("value", 0)),
            mask: None,
            output: DataType::Utf8View,
            default_value: Some(ScalarValue::Utf8View(Some("d".repeat(1024 * 1024)))),
        };
        let mut carry = Carry::default();
        let out = shift(
            if next {
                ShiftDirection::Next(&[2, 2])
            } else {
                ShiftDirection::Prev
            },
            None,
            0,
            &measure,
            &mut carry,
            &values,
            &[true, false],
            |_| true,
            &reservation,
        )?;
        assert_eq!(out.as_ref(), values.as_ref());
        assert!(out.get_array_memory_size() < 4096);
        assert_eq!(out.as_string_view().data_buffers().len(), 1);
        assert_eq!(
            out.as_string_view().data_buffers()[0].as_ptr(),
            values.as_string_view().data_buffers()[0].as_ptr()
        );
    }
    Ok(())
}

#[test]
fn compaction_preserves_nested_layout_and_compacts_binary_views() -> Result<()> {
    let big = "b".repeat(64 * 1024);
    let values: ArrayRef = Arc::new(BinaryViewArray::from_iter_values([
        big.as_bytes(),
        b"small binary view payload",
        b"another binary view payload",
    ]));
    let field = Arc::new(Field::new("item", DataType::BinaryView, true));
    let offsets = OffsetBuffer::new(vec![0, 1, 2, 3].into());
    let nulls = Some(NullBuffer::from(vec![true, false, true]));
    let entries = StructArray::new(
        vec![
            Arc::new(Field::new("key", DataType::Int64, false)),
            Arc::clone(&field),
        ]
        .into(),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::clone(&values),
        ],
        None,
    );
    let map_field = Arc::new(Field::new("entries", entries.data_type().clone(), false));
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(StructArray::new(
            vec![Arc::clone(&field)].into(),
            vec![Arc::clone(&values)],
            nulls.clone(),
        )),
        Arc::new(ListArray::new(
            Arc::clone(&field),
            offsets.clone(),
            Arc::clone(&values),
            nulls.clone(),
        )),
        Arc::new(LargeListArray::new(
            Arc::clone(&field),
            OffsetBuffer::new(vec![0, 1, 2, 3].into()),
            Arc::clone(&values),
            nulls.clone(),
        )),
        Arc::new(FixedSizeListArray::new(
            Arc::clone(&field),
            1,
            Arc::clone(&values),
            nulls.clone(),
        )),
        Arc::new(MapArray::new(map_field, offsets, entries, nulls, true)),
    ];
    for array in arrays {
        assert!(supports_streaming_compaction(array.data_type()));
        let tail = array.slice(1, 2);
        let batch = RecordBatch::try_from_iter(vec![("nested", Arc::clone(&tail))])?;
        let compacted = compact_batch(&batch)?;
        assert_eq!(compacted.column(0).as_ref(), tail.as_ref());
        assert_eq!(compacted.schema(), batch.schema());
        assert!(
            compacted.get_array_memory_size() < 4096,
            "{}",
            array.data_type()
        );
        let scalar = compact_scalar(&array, 2)?;
        assert!(scalar.size() < 4096);
    }
    Ok(())
}

#[test]
fn compaction_admission_rejects_exotic_containers_recursively() {
    use datafusion::arrow::datatypes::{UnionFields, UnionMode};
    let item = Arc::new(Field::new("item", DataType::Utf8View, true));
    let exotic = [
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8View)),
        DataType::ListView(Arc::clone(&item)),
        DataType::LargeListView(Arc::clone(&item)),
        DataType::Union(
            UnionFields::try_new(vec![0], vec![Arc::clone(&item)]).unwrap(),
            UnionMode::Dense,
        ),
        DataType::RunEndEncoded(
            Arc::new(Field::new("ends", DataType::Int32, false)),
            item,
        ),
    ];
    for dt in exotic {
        assert!(!supports_streaming_compaction(&dt));
        let f = Arc::new(Field::new("nested", dt, true));
        for nested in [
            DataType::Struct(vec![Arc::clone(&f)].into()),
            DataType::List(Arc::clone(&f)),
            DataType::LargeList(Arc::clone(&f)),
            DataType::FixedSizeList(Arc::clone(&f), 1),
            DataType::Map(f, false),
        ] {
            assert!(!supports_streaming_compaction(&nested));
        }
    }
}

#[test]
fn sliced_string_tail_retains_only_referenced_payload() -> Result<()> {
    let big = "x".repeat(1024 * 1024);
    let values: ArrayRef = Arc::new(StringArray::from(vec![big.as_str(), "tail"]));
    for dt in [
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Binary,
        DataType::LargeBinary,
    ] {
        let values = cast(&values, &dt)?;
        let tail = values.slice(1, 1);
        let batch = lookahead_batch(tail, 0)?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
        let (mut state, output) = lookahead_state(batch.schema(), 1, &pool);
        assert!(state.push_with_lookahead(batch, output)?.is_none());
        assert!(pool.reserved() < 4096);
        assert_eq!(pool.reserved(), state.retained_bytes());
        drop(state);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

fn shift_exec(batches: Vec<RecordBatch>, next: bool) -> Result<StreamingMatchWindowExec> {
    use datafusion::datasource::{memory::MemorySourceConfig, source::DataSourceExec};
    use datafusion::logical_expr::{
        WindowFrame, WindowFrameBound, WindowFrameUnits, WindowFunctionDefinition,
    };
    use datafusion::physical_expr::expressions::Literal;
    let schema = batches[0].schema();
    let value: Arc<dyn PhysicalExpr> = Arc::new(Column::new("seq", 1));
    let expr = datafusion::physical_plan::windows::create_window_expr(
        &WindowFunctionDefinition::WindowUDF(if next {
            crate::functions::udwf::mr_next_udwf()
        } else {
            crate::functions::udwf::mr_prev_udwf()
        }),
        "next".into(),
        &[
            Arc::clone(&value),
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
            Arc::new(Literal::new(ScalarValue::Int64(None))),
        ],
        &[],
        &[],
        Arc::new(WindowFrame::new_bounds(
            WindowFrameUnits::Rows,
            WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
            if next {
                WindowFrameBound::Following(ScalarValue::UInt64(Some(1)))
            } else {
                WindowFrameBound::CurrentRow
            },
        )),
        Arc::clone(&schema),
        false,
        false,
        None,
    )?;
    let input = DataSourceExec::from_data_source(MemorySourceConfig::try_new(
        &[batches],
        schema,
        None,
    )?);
    StreamingMatchWindowExec::new(
        input,
        vec![expr],
        vec![Measure {
            op: if next {
                Operation::ShiftNext {
                    anchor: None,
                    offset: 1,
                }
            } else {
                Operation::ShiftPrev {
                    anchor: None,
                    offset: 1,
                }
            },
            value,
            mask: None,
            output: DataType::Int64,
            default_value: Some(ScalarValue::Int64(None)),
        }],
        vec![],
        0,
        1,
        false,
    )
}

#[tokio::test]
async fn eof_releases_carry_before_returning_the_flushed_batch() -> Result<()> {
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    for next in [false, true] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool))
            .build_arc()?;
        let context = Arc::new(TaskContext::default().with_runtime(runtime));
        let batch = lookahead_batch(Arc::new(Int64Array::from(vec![10, 20])), 0)?;
        let exec = shift_exec(vec![batch], next)?;
        let mut stream = exec.execute(0, context)?;
        assert_eq!(
            stream.next().await.unwrap()?.num_rows(),
            if next { 1 } else { 2 }
        );
        assert!(pool.reserved() > 0);
        if next {
            let final_batch = stream.next().await.unwrap()?;
            assert_eq!(final_batch.num_rows(), 1);
            assert!(final_batch.column(3).is_null(0));
        } else {
            assert!(stream.next().await.is_none());
        }
        // Keep the stream alive after observing upstream EOF, including when
        // NEXT returns its flushed batch without another downstream EOF poll.
        assert_eq!(pool.reserved(), 0, "next={next}");
        drop(stream);
    }
    Ok(())
}

#[test]
fn statistics_context_propagates_exact_child_rows() -> Result<()> {
    use datafusion::common::stats::Precision;
    use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
    let batch = lookahead_batch(Arc::new(Int64Array::from(vec![10, 20, 30])), 0)?;
    let exec = shift_exec(vec![batch], true)?;
    let context = StatisticsContext::new();
    for partition in [None, Some(0)] {
        let stats =
            context.compute(&exec, &StatisticsArgs::new().with_partition(partition))?;
        assert_eq!(stats.num_rows, Precision::Exact(3));
        assert_eq!(stats.column_statistics.len(), exec.schema().fields().len());
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn lookahead_declines_dictionary_passthrough_but_zero_offset_streams() -> Result<()>
{
    use datafusion::arrow::array::DictionaryArray;
    use datafusion::arrow::datatypes::Int32Type;
    use datafusion::common::tree_node::TreeNode;
    use datafusion::execution::SessionStateBuilder;
    let context = crate::new_match_recognize_context(
        SessionStateBuilder::new().with_default_features(),
    )?;
    let dictionary: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![0, 0, 0]),
        Arc::new(StringViewArray::from(vec!["shared dictionary value"])),
    )?);
    context.register_batch("input", lookahead_batch(dictionary, 0)?)?;
    for offset in [0, 1] {
        let df = context
            .sql(&format!(
                "SELECT value, n FROM input MATCH_RECOGNIZE (
                ORDER BY seq MEASURES NEXT(seq, {offset}) AS n
                ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS true)"
            ))
            .await?;
        let plan = df.create_physical_plan().await?;
        assert_eq!(
            plan.exists(|p| Ok(p.is::<StreamingMatchWindowExec>()))?,
            offset == 0,
            "{}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(false)
        );
        let result = datafusion::physical_plan::collect(plan, context.task_ctx()).await?;
        assert_eq!(result.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
    }
    Ok(())
}

#[test]
fn clear_carry_drops_all_retained_state_before_freeing_reservation() -> Result<()> {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
    let batch = lookahead_batch(Arc::new(Int64Array::from(vec![1, 2])), 0)?;
    let (mut state, output) = lookahead_state(batch.schema(), 1, &pool);
    state.push_with_lookahead(batch, output)?;
    state.states[0].value = Some(ScalarValue::Utf8(Some("carry".repeat(100))));
    assert!(state.previous.is_some());
    assert!(state.pending.is_some());
    state.clear_carry();
    assert!(state.states.is_empty());
    assert!(state.previous.is_none());
    assert!(state.pending.is_none());
    assert_eq!(state.retained_bytes(), 0);
    state.reservation.free();
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn errors_release_reservations_while_the_stream_is_still_alive() -> Result<()> {
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    for next in [false, true] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool))
            .build_arc()?;
        let context = Arc::new(TaskContext::default().with_runtime(runtime));
        let small = lookahead_batch(Arc::new(StringArray::from(vec!["a", "b"])), 0)?;
        let big = "x".repeat(1024 * 1024);
        let large = lookahead_batch(Arc::new(StringArray::from(vec![big.as_str()])), 2)?;
        let exec = shift_exec(vec![small, large], next)?;
        let mut stream = exec.execute(0, context)?;
        stream.next().await.unwrap()?;
        assert!(pool.reserved() > 0);
        let err = stream.next().await.unwrap().unwrap_err();
        assert!(
            matches!(
                err,
                datafusion::common::DataFusionError::ResourcesExhausted(_)
            ),
            "{err}"
        );
        assert_eq!(pool.reserved(), 0, "next={next}");
        assert!(stream.next().await.is_none(), "errors must fuse the stream");
        drop(stream);
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn show_empty_matches_preserves_hash_partitioning_for_streaming_window()
-> Result<()> {
    use datafusion::common::tree_node::TreeNode;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::physical_plan::repartition::RepartitionExec;
    use datafusion::physical_plan::sorts::sort::SortExec;
    use datafusion::prelude::SessionConfig;

    let config = SessionConfig::new().with_target_partitions(4);
    let context = crate::new_match_recognize_context(
        SessionStateBuilder::new()
            .with_config(config)
            .with_default_features(),
    )?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("seq", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![2, 1, 2, 1])),
            Arc::new(Int32Array::from(vec![2, 1, 1, 2])),
            Arc::new(Int32Array::from(vec![10, 10, 5, 10])),
        ],
    )?;
    context.register_batch("t", batch)?;

    let collect_rows = |batches: &[RecordBatch]| {
        let mut out = Vec::new();
        for batch in batches {
            let ks = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let seqs = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let mns = batch
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let cnts = batch
                .column(3)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for row in 0..batch.num_rows() {
                out.push((
                    (!ks.is_null(row)).then(|| ks.value(row)),
                    (!seqs.is_null(row)).then(|| seqs.value(row)),
                    (!mns.is_null(row)).then(|| mns.value(row)),
                    (!cnts.is_null(row)).then(|| cnts.value(row)),
                ));
            }
        }
        out
    };

    for (filter_clause, expected) in [
        (
            "WHERE seq IS NOT NULL",
            vec![
                (Some(1), Some(1), Some(1), Some(1)),
                (Some(1), Some(2), Some(1), Some(2)),
                (Some(2), Some(1), Some(1), Some(0)),
                (Some(2), Some(2), Some(2), Some(1)),
            ],
        ),
        (
            "",
            vec![
                (Some(1), Some(1), Some(1), Some(1)),
                (Some(1), Some(2), Some(1), Some(2)),
                (Some(2), Some(1), Some(1), Some(0)),
                (Some(2), Some(2), Some(2), Some(1)),
            ],
        ),
    ] {
        let df = context
            .sql(&format!(
                "SELECT k, seq, mn, a_cnt
                 FROM t
                 MATCH_RECOGNIZE (
                   PARTITION BY k
                   ORDER BY seq
                   MEASURES MATCH_NUMBER() AS mn, COUNT(A.k) AS a_cnt
                   ALL ROWS PER MATCH SHOW EMPTY MATCHES
                   PATTERN (A* B?)
                   DEFINE A AS v >= 10, B AS v < 10
                 )
                 {filter_clause}
                 ORDER BY k, mn, seq NULLS LAST"
            ))
            .await?;
        let plan = df.create_physical_plan().await?;
        let mut found_window = false;
        plan.apply(|node| {
            if let Some(window) = node.downcast_ref::<StreamingMatchWindowExec>() {
                found_window = true;
                // StreamingMatchWindowExec must sit directly on the matcher without
                // a redundant RepartitionExec or SortExec in between.
                assert!(
                    !window.input().is::<SortExec>()
                        && !window.input().is::<RepartitionExec>(),
                    "redundant shuffle/sort below StreamingMatchWindowExec ({filter_clause}):\n{}",
                    datafusion::physical_plan::displayable(plan.as_ref()).indent(false)
                );
                assert!(
                    crate::execution::physical::is_match_recognize_exec(
                        window.input().as_ref()
                    ),
                    "expected MatchRecognizePatternExec directly below StreamingMatchWindowExec ({filter_clause}):\n{}",
                    datafusion::physical_plan::displayable(plan.as_ref()).indent(false)
                );
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        assert!(
            found_window,
            "expected StreamingMatchWindowExec in plan ({filter_clause}):\n{}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(false)
        );
        let batches =
            datafusion::physical_plan::collect(plan, context.task_ctx()).await?;
        assert_eq!(collect_rows(&batches), expected, "filter={filter_clause:?}");
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn unsupported_retained_types_use_general_windows_without_lookahead() -> Result<()>
{
    use datafusion::arrow::array::{DictionaryArray, ListViewArray};
    use datafusion::arrow::datatypes::Int32Type;
    use datafusion::common::tree_node::TreeNode;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::physical_plan::windows::{BoundedWindowAggExec, WindowAggExec};

    let dictionary: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![0, 1, 0]),
        Arc::new(StringArray::from(vec!["a", "b"])),
    )?);
    let nested: ArrayRef = Arc::new(StructArray::new(
        vec![Arc::new(Field::new(
            "nested",
            dictionary.data_type().clone(),
            false,
        ))]
        .into(),
        vec![Arc::clone(&dictionary)],
        None,
    ));
    let list_view: ArrayRef = Arc::new(ListViewArray::try_new(
        Arc::new(Field::new("item", DataType::Int64, false)),
        vec![0, 1, 0].into(),
        vec![1, 1, 1].into(),
        Arc::new(Int64Array::from(vec![10, 20])),
        None,
    )?);
    for values in [dictionary, nested, list_view] {
        let context = crate::new_match_recognize_context(
            SessionStateBuilder::new().with_default_features(),
        )?;
        let data_type = values.data_type().clone();
        context.register_batch("input", lookahead_batch(values, 0)?)?;
        for (partition, measure) in [
            ("PARTITION BY value", "LAST(A.seq)"),
            ("", "FIRST(A.value)"),
            ("", "LAST(A.value)"),
            ("", "PREV(A.value, 1)"),
            ("", "NEXT(A.value, 0)"),
        ] {
            let plan = context
                .sql(&format!(
                    "SELECT n FROM input MATCH_RECOGNIZE (
                    {partition} ORDER BY seq MEASURES {measure} AS n
                    ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS true)"
                ))
                .await?
                .create_physical_plan()
                .await?;
            let display = datafusion::physical_plan::displayable(plan.as_ref());
            assert!(
                !plan.exists(|p| Ok(p.is::<StreamingMatchWindowExec>()))?,
                "{data_type}, {partition}, {measure}: {}",
                display.indent(false)
            );
            assert!(
                plan.exists(|p| Ok(
                    p.is::<WindowAggExec>() || p.is::<BoundedWindowAggExec>()
                ))?,
                "expected general window: {}",
                display.indent(false)
            );
        }
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn oversized_logical_last_offsets_use_general_windows() -> Result<()> {
    use datafusion::common::tree_node::TreeNode;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::physical_plan::windows::{BoundedWindowAggExec, WindowAggExec};

    let context = crate::new_match_recognize_context(
        SessionStateBuilder::new().with_default_features(),
    )?;
    context.register_batch(
        "input",
        lookahead_batch(Arc::new(Int64Array::from(vec![10, 20, 30])), 0)?,
    )?;
    for offset in [MAX_STREAMING_SHIFT_OFFSET, 100_000] {
        for measure in [
            format!("LAST(A.seq, {offset})"),
            format!("PREV(LAST(A.seq, {offset}), 1)"),
            format!("NEXT(LAST(A.seq, {offset}), 1)"),
        ] {
            let plan = context
                .sql(&format!(
                    "SELECT n FROM input MATCH_RECOGNIZE (
                    ORDER BY seq MEASURES {measure} AS n
                    ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS true)"
                ))
                .await?
                .create_physical_plan()
                .await?;
            let streaming = offset <= MAX_STREAMING_SHIFT_OFFSET;
            assert_eq!(
                plan.exists(|p| Ok(p.is::<StreamingMatchWindowExec>()))?,
                streaming,
                "{measure}: {}",
                datafusion::physical_plan::displayable(plan.as_ref()).indent(false)
            );
            if !streaming {
                assert!(plan.exists(|p| Ok(
                    p.is::<WindowAggExec>() || p.is::<BoundedWindowAggExec>()
                ))?);
            }
            let batches =
                datafusion::physical_plan::collect(plan, context.task_ctx()).await?;
            assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
            assert!(
                batches
                    .iter()
                    .all(|b| b.column(0).null_count() == b.num_rows())
            );
        }
    }
    Ok(())
}

#[test]
fn navigation_reset_discards_dead_view_carry() -> Result<()> {
    let reservation = MemoryConsumer::new("reset navigation")
        .register(TaskContext::default().memory_pool());
    for op in [Operation::First(0), Operation::Last(0)] {
        let old = ScalarValue::Utf8View(Some("x".repeat(1024 * 1024)));
        let mut state = Carry {
            value: Some(old.clone()),
            history: VecDeque::from([old]),
            count: 1,
            ..Default::default()
        };
        let values: ArrayRef = Arc::new(
            StringViewArray::from(vec![
                "first value in new match",
                "second value in new match",
            ])
            .gc(),
        );
        let result = navigation(
            op,
            0,
            &mut state,
            &values,
            &[true, false],
            |_| true,
            &reservation,
        )?;
        assert!(result.get_array_memory_size() < 4096);
        assert_eq!(result.as_string_view().value(0), "first value in new match");
        assert_eq!(
            result.as_string_view().value(1),
            if matches!(op, Operation::First(_)) {
                "first value in new match"
            } else {
                "second value in new match"
            }
        );
    }
    Ok(())
}

#[test]
fn shift_reset_discards_dead_view_carry() -> Result<()> {
    for binary in [false, true] {
        let (old, values): (ScalarValue, ArrayRef) = if binary {
            (
                ScalarValue::BinaryView(Some(vec![b'x'; 1024 * 1024])),
                Arc::new(
                    BinaryViewArray::from_iter_values([
                        b"first value in new match".as_slice(),
                        b"second value in new match".as_slice(),
                    ])
                    .gc(),
                ),
            )
        } else {
            (
                ScalarValue::Utf8View(Some("x".repeat(1024 * 1024))),
                Arc::new(
                    StringViewArray::from(vec![
                        "first value in new match",
                        "second value in new match",
                    ])
                    .gc(),
                ),
            )
        };
        let default = ScalarValue::try_from(values.data_type())?;
        for next in [false, true] {
            for anchor in [
                None,
                Some(LogicalAnchor::First(0)),
                Some(LogicalAnchor::Last(0)),
            ] {
                let pool: Arc<dyn MemoryPool> =
                    Arc::new(GreedyMemoryPool::new(16 * 1024));
                let reservation = MemoryConsumer::new("reset shift").register(&pool);
                let mut state = Carry {
                    value: Some(old.clone()),
                    shift_history: VecDeque::from([Some(old.clone())]),
                    prev_window: VecDeque::from([old.clone()]),
                    count: 1,
                    ..Default::default()
                };
                let measure = Measure {
                    op: if next {
                        Operation::ShiftNext { anchor, offset: 1 }
                    } else {
                        Operation::ShiftPrev { anchor, offset: 1 }
                    },
                    value: Arc::new(Column::new("value", 0)),
                    mask: None,
                    output: values.data_type().clone(),
                    default_value: Some(default.clone()),
                };
                let result = shift(
                    if next {
                        ShiftDirection::Next(&[2, 2])
                    } else {
                        ShiftDirection::Prev
                    },
                    anchor,
                    1,
                    &measure,
                    &mut state,
                    &values,
                    &[true, false],
                    |_| true,
                    &reservation,
                )?;
                assert!(result.get_array_memory_size() < 4096);
                let expected = if next {
                    [
                        Some(1),
                        matches!(anchor, Some(LogicalAnchor::First(_))).then_some(1),
                    ]
                } else {
                    [
                        None,
                        (!matches!(anchor, Some(LogicalAnchor::First(_)))).then_some(0),
                    ]
                };
                for (row, index) in expected.into_iter().enumerate() {
                    let expected = index
                        .map(|i| ScalarValue::try_from_array(&values, i))
                        .transpose()?
                        .unwrap_or_else(|| default.clone());
                    assert_eq!(ScalarValue::try_from_array(&result, row)?, expected);
                }
            }
        }
        // Carry can also become unused after anchor replacement or a later reset.
        // Rebase only populated indices when discarding that prefix.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024));
        let reservation = MemoryConsumer::new("unused shift carry").register(&pool);
        let result = take_with_carry(
            vec![old],
            &values,
            &[Some(1), None, Some(2)],
            Some(&default),
            &reservation,
        )?;
        assert!(result.get_array_memory_size() < 4096);
        assert_eq!(
            ScalarValue::try_from_array(&result, 0)?,
            ScalarValue::try_from_array(&values, 0)?
        );
        assert!(result.is_null(1));
        assert_eq!(
            ScalarValue::try_from_array(&result, 2)?,
            ScalarValue::try_from_array(&values, 1)?
        );

        // Unreferenced `values` batches must not enter output view buffer lists
        // (carry-only FIRST continuation, all-null, and all-default paths).
        let (small_carry, large_values) = if binary {
            (
                ScalarValue::BinaryView(Some(b"carry_view_payload_1234".to_vec())),
                Arc::new(BinaryViewArray::from_iter_values([vec![b'v'; 128 * 1024]]))
                    as ArrayRef,
            )
        } else {
            (
                ScalarValue::Utf8View(Some("carry_view_payload_1234".into())),
                Arc::new(StringViewArray::from(vec!["v".repeat(128 * 1024)])) as ArrayRef,
            )
        };
        let large_buffers = if binary {
            large_values.as_binary_view().data_buffers()
        } else {
            large_values.as_string_view().data_buffers()
        };
        assert!(!large_buffers.is_empty());
        let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 * 1024));
        let tight_res = MemoryConsumer::new("unused values").register(&tight_pool);
        for (indices, default_opt, expected) in [
            (&[Some(0), Some(0)][..], None, Some(small_carry.clone())),
            (&[None, None][..], None, None),
            (
                &[None, None][..],
                Some(&small_carry),
                Some(small_carry.clone()),
            ),
        ] {
            let out = take_with_carry(
                vec![small_carry.clone()],
                &large_values,
                indices,
                default_opt,
                &tight_res,
            )?;
            assert!(out.get_array_memory_size() < 32 * 1024);
            let out_buffers = if binary {
                out.as_binary_view().data_buffers()
            } else {
                out.as_string_view().data_buffers()
            };
            assert!(
                out_buffers.iter().all(|out_buf| {
                    large_buffers.iter().all(|large_buf| {
                        !std::ptr::eq(out_buf.as_ptr(), large_buf.as_ptr())
                    })
                }),
                "unreferenced values buffer leaked into output"
            );
            for row in 0..indices.len() {
                match &expected {
                    Some(exp) => {
                        assert_eq!(ScalarValue::try_from_array(&out, row)?, *exp)
                    }
                    None => assert!(out.is_null(row)),
                }
            }
            tight_res.free();
        }
    }
    Ok(())
}

#[test]
fn navigation_reuses_compact_nested_carry_prefix() -> Result<()> {
    use datafusion::arrow::datatypes::Int32Type;
    let reservation = MemoryConsumer::new("carry prefix")
        .register(TaskContext::default().memory_pool());
    let values: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>([
        Some(vec![Some(10)]),
        Some(vec![Some(20)]),
    ]));
    for (op, offset) in [(Operation::First(0), 0), (Operation::Last(1), 1)] {
        let mut state = Carry::default();
        navigation(
            op,
            offset,
            &mut state,
            &values,
            &[true, false],
            |_| true,
            &reservation,
        )?;
        let before: Vec<_> = state
            .value
            .iter()
            .chain(state.history.iter())
            .cloned()
            .collect();
        // Neither row selects a new anchor; both outputs come from carry.
        let result = navigation(
            op,
            offset,
            &mut state,
            &values,
            &[false, false],
            |_| false,
            &reservation,
        )?;
        assert_eq!(
            result.as_ref(),
            concat(&[values.slice(0, 1).as_ref(), values.slice(0, 1).as_ref()])?.as_ref()
        );
        let after: Vec<_> = state.value.iter().chain(state.history.iter()).collect();
        assert_eq!(before.len(), after.len());
        for (before, after) in before.iter().zip(after) {
            let (ScalarValue::List(before), ScalarValue::List(after)) = (before, after)
            else {
                panic!("expected compact list carry");
            };
            assert!(
                Arc::ptr_eq(before, after),
                "carry must not be compacted again"
            );
        }
    }
    Ok(())
}

#[test]
fn compacted_partition_key_reservation_is_refunded_on_drop() -> Result<()> {
    let text = "x".repeat(64 * 1024);
    let one = StringViewArray::from(vec![text.as_str()]);
    let views = take(&one, &UInt64Array::from(vec![0; 64]), None)?;
    let item_field = Arc::new(Field::new("item", DataType::Utf8View, true));
    let key: ArrayRef = Arc::new(ListArray::new(
        item_field,
        OffsetBuffer::new(vec![0, 64].into()),
        views,
        None,
    ));
    let schema = Arc::new(Schema::new(vec![
        Field::new("mn", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
        Field::new("key", key.data_type().clone(), false),
        Field::new("val", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1])) as ArrayRef,
            Arc::new(Int64Array::from(vec![1])) as ArrayRef,
            Arc::clone(&key),
            Arc::new(Int64Array::from(vec![10])) as ArrayRef,
        ],
    )?;
    let mut out_fields = schema.fields().to_vec();
    out_fields.push(Arc::new(Field::new("cnt", DataType::Int64, true)));
    let output = Arc::new(Schema::new(out_fields));

    let make_state = |pool: &Arc<dyn MemoryPool>| RunningState {
        measures: vec![Measure {
            op: Operation::Count,
            value: Arc::new(Column::new("val", 3)),
            mask: None,
            output: DataType::Int64,
            default_value: None,
        }],
        states: vec![Carry::default()],
        keys: vec![2],
        mn: 0,
        seq: 1,
        previous: None,
        pending: None,
        max_lookahead: 0,
        input_schema: Arc::clone(&schema),
        reservation: MemoryConsumer::new("partition-key-test").register(pool),
    };

    let large_pool: Arc<dyn MemoryPool> =
        Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
    let mut state = make_state(&large_pool);
    let out = state.batch(batch, output)?;
    assert_eq!(out.num_rows(), 1);
    assert!(state.previous.is_some());
    assert_eq!(large_pool.reserved(), state.retained_bytes());
    drop(state);
    assert_eq!(large_pool.reserved(), 0);
    Ok(())
}

// Exercise chunk processing and retained reservation cleanup.
fn single_measure_state(
    schema: SchemaRef,
    measure: Measure,
    pool: &Arc<dyn MemoryPool>,
) -> (RunningState, SchemaRef) {
    let mut fields = schema.fields().to_vec();
    fields.push(Arc::new(Field::new("result", measure.output.clone(), true)));
    let output = Arc::new(Schema::new(fields));
    let max_lookahead = match measure.op {
        Operation::ShiftNext { offset, .. } => offset,
        _ => 0,
    };
    (
        RunningState {
            measures: vec![measure],
            states: vec![Carry::default()],
            keys: vec![],
            mn: 0,
            seq: 1,
            previous: None,
            pending: None,
            max_lookahead,
            input_schema: schema,
            reservation: MemoryConsumer::new("single-measure-test").register(pool),
        },
        output,
    )
}

#[test]
fn first_repeated_views_share_payload() -> Result<()> {
    const ROWS: usize = 8192;
    let text = "x".repeat(64 * 1024);
    for binary in [false, true] {
        let one: ArrayRef = if binary {
            Arc::new(BinaryViewArray::from_iter_values([text.as_bytes()]))
        } else {
            Arc::new(StringViewArray::from(vec![text.as_str()]))
        };
        let field = Arc::new(Field::new("item", one.data_type().clone(), false));
        let nested = [
            Arc::clone(&one),
            Arc::new(StructArray::new(
                vec![Arc::clone(&field)].into(),
                vec![Arc::clone(&one)],
                None,
            )) as ArrayRef,
            Arc::new(ListArray::new(
                field,
                OffsetBuffer::new(vec![0, 1].into()),
                one,
                None,
            )) as ArrayRef,
        ];
        for one in nested {
            let values = take(one.as_ref(), &UInt64Array::from(vec![0; ROWS]), None)?;
            let batch = lookahead_batch(Arc::clone(&values), 0)?;
            let pool: Arc<dyn MemoryPool> =
                Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
            let (mut state, output) = single_measure_state(
                batch.schema(),
                Measure {
                    op: Operation::First(0),
                    value: Arc::new(Column::new("value", 2)),
                    mask: None,
                    output: values.data_type().clone(),
                    default_value: None,
                },
                &pool,
            );
            let result = state.batch(batch, output)?;
            assert_eq!(result.num_rows(), ROWS);
            // Every output is exactly the original 64 KiB value, also when nested.
            assert_eq!(result.column(3).as_ref(), values.as_ref());
            assert!(result.column(3).get_array_memory_size() < 1024 * 1024);
            assert_eq!(pool.reserved(), state.retained_bytes());
            drop(state);
            assert_eq!(pool.reserved(), 0);
        }
    }
    Ok(())
}

#[test]
fn min_max_repeated_views_share_payload() -> Result<()> {
    const ROWS: usize = 8192;
    let text = "x".repeat(64 * 1024);
    let one: ArrayRef = Arc::new(StringViewArray::from(vec![text.as_str()]));
    let values = take(one.as_ref(), &UInt64Array::from(vec![0; ROWS]), None)?;
    let first_batch = lookahead_batch(Arc::clone(&values), 0)?;
    let next_batch = lookahead_batch(Arc::clone(&values), ROWS as i64)?;
    for op in [Operation::Min, Operation::Max] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
        let (mut state, output) = single_measure_state(
            first_batch.schema(),
            Measure {
                op,
                value: Arc::new(Column::new("value", 2)),
                mask: None,
                output: DataType::Utf8View,
                default_value: None,
            },
            &pool,
        );
        for batch in [&first_batch, &next_batch] {
            let result = state.batch(batch.clone(), Arc::clone(&output))?;
            assert_eq!(result.num_rows(), ROWS);
            assert_eq!(result.column(3).as_ref(), values.as_ref());
            assert!(result.column(3).get_array_memory_size() < 1024 * 1024);
            assert_eq!(result.column(3).as_string_view().data_buffers().len(), 1);
            assert_eq!(pool.reserved(), state.retained_bytes());
        }
        drop(state);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn literal_navigation_broadcasts_one_row_across_batches() -> Result<()> {
    use datafusion::physical_expr::expressions::Literal;

    const ROWS: usize = 8;
    let literal = ScalarValue::Utf8(Some("x".repeat(64 * 1024)));
    let batch = lookahead_batch(Arc::new(Int64Array::from(vec![0; ROWS])), 0)?
        .project(&[0, 1])?;
    for op in [
        Operation::First(0),
        Operation::Last(1),
        Operation::ShiftPrev {
            anchor: None,
            offset: 2,
        },
        Operation::ShiftNext {
            anchor: None,
            offset: 2,
        },
    ] {
        let measure = Measure {
            op,
            value: Arc::new(Literal::new(literal.clone())),
            mask: None,
            output: DataType::Utf8,
            default_value: Some(ScalarValue::Utf8(None)),
        };
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
        // The admitted input is only one physical row, regardless of match size.
        let reservation = MemoryConsumer::new("literal-input").register(&pool);
        let input =
            navigation_values(ColumnarValue::Scalar(literal.clone()), &reservation)?;
        assert_eq!(input.len(), 1);
        assert!(input.get_array_memory_size() < 128 * 1024);
        drop(input);
        drop(reservation);

        // Check broadcast indexing and carry across batches, including NEXT's
        // lookahead and end-of-match defaults.
        let (mut state, output) = single_measure_state(batch.schema(), measure, &pool);
        let mut results = Vec::new();
        for start in [0, 4] {
            let incoming = batch.slice(start, 4);
            if state.max_lookahead == 0 {
                results.push(state.batch(incoming, Arc::clone(&output))?);
            } else if let Some(out) =
                state.push_with_lookahead(incoming, Arc::clone(&output))?
            {
                results.push(out);
            }
        }
        if let Some(out) = state.flush_pending(output)? {
            results.push(out);
        }
        let actual = concat(
            &results
                .iter()
                .map(|b| b.column(2).as_ref())
                .collect::<Vec<_>>(),
        )?;
        assert_eq!(actual.len(), 8);
        for row in 0..8 {
            let is_null = match op {
                Operation::First(_) => false,
                Operation::Last(_) => row == 0,
                Operation::ShiftPrev { .. } => row < 2,
                Operation::ShiftNext { .. } => row >= 6,
                _ => unreachable!(),
            };
            assert_eq!(
                ScalarValue::try_from_array(&actual, row)?,
                if is_null {
                    ScalarValue::Utf8(None)
                } else {
                    literal.clone()
                },
                "{op:?}, row={row}"
            );
        }
        drop(state);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn count_large_literal_never_expands_payload() -> Result<()> {
    use datafusion::physical_expr::expressions::Literal;

    const ROWS: usize = 8192;
    let batch = lookahead_batch(Arc::new(Int64Array::from(vec![0; ROWS])), 0)?
        .project(&[0, 1])?;
    for literal in [
        ScalarValue::Utf8(Some("x".repeat(64 * 1024))),
        ScalarValue::Utf8(None),
    ] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(3 * 1024 * 1024));
        let (mut state, output) = single_measure_state(
            batch.schema(),
            Measure {
                op: Operation::Count,
                value: Arc::new(Literal::new(literal.clone())),
                mask: None,
                output: DataType::Int64,
                default_value: None,
            },
            &pool,
        );
        for start in [0, ROWS / 2] {
            let result =
                state.batch(batch.slice(start, ROWS / 2), Arc::clone(&output))?;
            let counts = result
                .column(2)
                .as_primitive::<datafusion::arrow::datatypes::Int64Type>();
            for row in 0..counts.len() {
                assert_eq!(
                    counts.value(row),
                    if literal.is_null() {
                        0
                    } else {
                        (start + row + 1) as i64
                    }
                );
            }
            assert!(pool.reserved() < 4096);
        }
        drop(state);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn decimal_sum_matches_native_window_within_and_across_batches() -> Result<()> {
    use datafusion::functions_aggregate::sum::sum_udaf;
    use datafusion::logical_expr::{WindowFrame, WindowFrameBound, WindowFrameUnits};
    use datafusion::physical_expr::PhysicalSortExpr;
    use datafusion::physical_expr::aggregate::AggregateExprBuilder;
    use datafusion::physical_expr::window::PlainAggregateWindowExpr;

    for values in [
        vec![10_i128.pow(38) - 1, 1],
        vec![9 * 10_i128.pow(37), 9 * 10_i128.pow(37)],
    ] {
        let expected = vec![values[0], values[0].wrapping_add(values[1])];
        let values: ArrayRef =
            Arc::new(Decimal128Array::from(values).with_precision_and_scale(38, 0)?);
        let batch = lookahead_batch(Arc::clone(&values), 0)?;
        let value: Arc<dyn PhysicalExpr> = Arc::new(Column::new("value", 2));
        let aggregate = AggregateExprBuilder::new(sum_udaf(), vec![Arc::clone(&value)])
            .schema(batch.schema())
            .alias("sum")
            .build()?;
        let native = PlainAggregateWindowExpr::new(
            Arc::new(aggregate),
            &[],
            &[PhysicalSortExpr {
                expr: Arc::new(Column::new("seq", 1)),
                options: datafusion::arrow::compute::SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            }],
            Arc::new(WindowFrame::new_bounds(
                WindowFrameUnits::Rows,
                WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
                WindowFrameBound::CurrentRow,
            )),
            None,
        );
        let native_result = native.evaluate(&batch)?;
        let expected: ArrayRef =
            Arc::new(Decimal128Array::from(expected).with_precision_and_scale(38, 0)?);
        assert_eq!(native_result.as_ref(), expected.as_ref());
        let measure = Measure {
            op: Operation::Sum,
            value,
            mask: None,
            output: DataType::Decimal128(38, 0),
            default_value: None,
        };
        for size in [1, 2] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
            let (mut state, output) =
                single_measure_state(batch.schema(), measure.clone(), &pool);
            let mut results = Vec::new();
            for start in (0..2).step_by(size) {
                results.push(state.batch(batch.slice(start, size), Arc::clone(&output))?);
            }
            let result = concat(
                &results
                    .iter()
                    .map(|b| b.column(3).as_ref())
                    .collect::<Vec<_>>(),
            )?;
            assert_eq!(result.as_ref(), native_result.as_ref(), "batch size={size}");
            drop(state);
            assert_eq!(pool.reserved(), 0);
        }
    }
    Ok(())
}

#[test]
#[allow(deprecated)]
fn unmatched_distribution_and_child_arity_validation() -> Result<()> {
    use datafusion::common::{
        DataFusionError, config::ConfigOptions, tree_node::TreeNode,
    };
    use datafusion::datasource::{memory::MemorySourceConfig, source::DataSourceExec};
    use datafusion::physical_optimizer::{
        PhysicalOptimizerRule, ensure_requirements::EnsureRequirements,
    };
    use datafusion::physical_plan::repartition::RepartitionExec;

    let batch = lookahead_batch(Arc::new(Int64Array::from(vec![10, 20])), 0)?;
    let base = shift_exec(vec![batch.clone()], false)?;
    let input: Arc<dyn ExecutionPlan> =
        DataSourceExec::from_data_source(MemorySourceConfig::try_new(
            &[vec![batch.clone()], vec![batch]],
            base.input().schema(),
            None,
        )?);
    let make_window = |unmatched| {
        StreamingMatchWindowExec::new(
            Arc::clone(&input),
            base.window_expr().to_vec(),
            base.measures.clone(),
            vec![2],
            0,
            1,
            unmatched,
        )
    };
    let keyed = make_window(false)?;
    assert!(matches!(
        keyed.required_input_distribution().as_slice(),
        [Distribution::KeyPartitioned(_)]
    ));
    let unordered = keyed.with_unordered_grouped()?;
    assert!(matches!(
        unordered.required_input_distribution().as_slice(),
        [Distribution::UnspecifiedDistribution]
    ));

    let unmatched: Arc<dyn ExecutionPlan> = Arc::new(make_window(true)?);
    assert!(matches!(
        unmatched.required_input_distribution().as_slice(),
        [Distribution::UnspecifiedDistribution]
    ));
    assert_eq!(unmatched.benefits_from_input_partitioning(), vec![false]);

    let mut cfg = ConfigOptions::default();
    cfg.execution.target_partitions = 2;
    let optimized = EnsureRequirements::new().optimize(Arc::clone(&unmatched), &cfg)?;
    assert!(!optimized.exists(|p| Ok(p.is::<RepartitionExec>()))?);

    for children in [vec![], vec![Arc::clone(&input), Arc::clone(&input)]] {
        let err = Arc::clone(&unmatched)
            .with_new_children(children)
            .unwrap_err();
        assert!(matches!(err, DataFusionError::Internal(_)), "{err}");
    }
    Ok(())
}

#[test]
fn last_continuation_discards_superseded_view_carry_and_keeps_needed_carry() -> Result<()>
{
    let values: ArrayRef = Arc::new(
        StringViewArray::from(vec![
            "current batch first value",
            "current batch second value",
        ])
        .gc(),
    );
    let prev_payload = "x".repeat(1024 * 1024);
    let prev_values: ArrayRef =
        Arc::new(StringViewArray::from(vec![prev_payload.as_str()]).gc());
    let run_last = |state: &mut Carry,
                    vals: &ArrayRef,
                    reset: &[bool],
                    sel: fn(usize) -> bool,
                    res: &MemoryReservation| {
        navigation(Operation::Last(0), 0, state, vals, reset, sel, res)
    };

    // Row 0 replaces LAST(0)'s carry: the 1 MiB carry must neither materialize
    // against the tight pool nor retain its backing buffer in the output.
    let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024));
    let tight_res = MemoryConsumer::new("last-unused-carry").register(&tight_pool);
    let mut state = Carry::default();
    run_last(&mut state, &prev_values, &[true], |_| true, &tight_res)?;
    let out = run_last(&mut state, &values, &[false, false], |_| true, &tight_res)?;
    let out_view = out.as_string_view();
    assert!(out.get_array_memory_size() < 4096);
    assert_eq!(out_view.data_buffers().len(), 1);
    assert_eq!(
        out_view.data_buffers()[0].as_ptr(),
        values.as_string_view().data_buffers()[0].as_ptr()
    );
    assert_ne!(
        out_view.data_buffers()[0].as_ptr(),
        prev_values.as_string_view().data_buffers()[0].as_ptr()
    );
    assert_eq!(
        (out_view.value(0), out_view.value(1)),
        ("current batch first value", "current batch second value")
    );
    assert_eq!(tight_pool.reserved(), 0);

    // Row 0 unselected: carry must still be materialized and emitted.
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let reservation = MemoryConsumer::new("last-used-carry").register(&pool);
    let kept_carry = "carried value from previous batch";
    let mut state = Carry {
        history: VecDeque::from([ScalarValue::Utf8View(Some(kept_carry.into()))]),
        ..Default::default()
    };
    let out = run_last(
        &mut state,
        &values,
        &[false, false],
        |r| r == 1,
        &reservation,
    )?;
    let out_view = out.as_string_view();
    assert_eq!(
        (out_view.value(0), out_view.value(1)),
        (kept_carry, "current batch second value")
    );
    assert!(pool.reserved() > 0);
    drop(reservation);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn admission_rejects_non_integer_offsets_and_uncompactable_shift_output() -> Result<()> {
    use crate::functions::udwf::{
        mr_first_udwf, mr_last_udwf, mr_next_udwf, mr_prev_udwf,
    };
    use datafusion::logical_expr::{
        WindowFrame, WindowFrameBound as Bound, WindowFrameUnits,
        WindowFunctionDefinition::WindowUDF,
    };
    use datafusion::physical_expr::expressions::Literal;
    use datafusion::physical_plan::windows::create_window_expr;

    let schema = Arc::new(Schema::new(vec![
        Field::new("v", DataType::Int64, true),
        Field::new("n", DataType::Null, true),
        Field::new("m", DataType::Boolean, false),
    ]));
    let frame = Arc::new(WindowFrame::new_bounds(
        WindowFrameUnits::Rows,
        Bound::Preceding(ScalarValue::UInt64(None)),
        Bound::CurrentRow,
    ));
    let col = |name, i| Arc::new(Column::new(name, i)) as Arc<dyn PhysicalExpr>;
    let lit = |s| Arc::new(Literal::new(s)) as Arc<dyn PhysicalExpr>;
    let bind = |u, args: &[Arc<dyn PhysicalExpr>]| -> Result<Option<Measure>> {
        let e = create_window_expr(
            &WindowUDF(u),
            "w".into(),
            args,
            &[],
            &[],
            Arc::clone(&frame),
            Arc::clone(&schema),
            false,
            false,
            None,
        )?;
        Measure::bind(&e, &schema, None)
    };
    let (v, n, m) = (col("v", 0), col("n", 1), col("m", 2));
    for bad in [
        ScalarValue::Float64(Some(1.5)),
        ScalarValue::Utf8(Some("1".into())),
    ] {
        let args = [Arc::clone(&v), lit(bad), Arc::clone(&m)];
        for (u, first) in [(mr_first_udwf(), true), (mr_last_udwf(), false)] {
            assert_eq!(admission::streaming_logical_offset(&args, 1, first), None);
            assert!(bind(u, &args).is_err());
        }
    }
    assert!(bind(mr_first_udwf(), &[v, lit(ScalarValue::Int64(Some(1))), m])?.is_some());
    let dict = ScalarValue::Dictionary(
        Box::new(DataType::Int32),
        Box::new(ScalarValue::Utf8(Some("d".into()))),
    );
    for (u, off) in [(mr_prev_udwf(), 1), (mr_next_udwf(), 0)] {
        let o = lit(ScalarValue::Int64(Some(off)));
        let d = [Arc::clone(&n), Arc::clone(&o), lit(dict.clone())];
        let s = [Arc::clone(&n), o, lit(ScalarValue::Utf8(Some("d".into())))];
        assert!(bind(Arc::clone(&u), &d)?.is_none());
        assert!(bind(u, &s)?.is_some());
    }
    Ok(())
}

#[test]
fn streaming_min_max_supports_temporal_string_float32_and_boolean_across_batches()
-> Result<()> {
    use datafusion::arrow::array::{
        Date32Array, Float32Array, StringArray, StringViewArray,
        TimestampMicrosecondArray,
    };

    let cases: Vec<(&str, Operation, ArrayRef, ArrayRef)> = vec![
        (
            "date32_min",
            Operation::Min,
            Arc::new(Date32Array::from(vec![
                Some(20),
                None,
                Some(10),
                Some(15),
                Some(5),
            ])),
            Arc::new(Date32Array::from(vec![
                Some(20),
                Some(20),
                Some(10),
                Some(15),
                Some(5),
            ])),
        ),
        (
            "date32_max",
            Operation::Max,
            Arc::new(Date32Array::from(vec![
                Some(10),
                None,
                Some(20),
                Some(15),
                Some(5),
            ])),
            Arc::new(Date32Array::from(vec![
                Some(10),
                Some(10),
                Some(20),
                Some(15),
                Some(15),
            ])),
        ),
        (
            "ts_us_tz_max",
            Operation::Max,
            Arc::new(
                TimestampMicrosecondArray::from(vec![
                    Some(100),
                    Some(300),
                    Some(200),
                    None,
                    Some(50),
                ])
                .with_timezone("UTC"),
            ),
            Arc::new(
                TimestampMicrosecondArray::from(vec![
                    Some(100),
                    Some(300),
                    Some(300),
                    None,
                    Some(50),
                ])
                .with_timezone("UTC"),
            ),
        ),
        (
            "utf8_min",
            Operation::Min,
            Arc::new(StringArray::from(vec![
                Some("charlie"),
                Some("alpha"),
                Some("bravo"),
                None,
                Some("delta"),
            ])),
            Arc::new(StringArray::from(vec![
                Some("charlie"),
                Some("alpha"),
                Some("alpha"),
                None,
                Some("delta"),
            ])),
        ),
        (
            "utf8view_max",
            Operation::Max,
            Arc::new(StringViewArray::from(vec![
                Some("a_very_long_string_exceeding_inline_12"),
                Some("z_very_long_string_exceeding_inline_12"),
                Some("m_very_long_string_exceeding_inline_12"),
                Some("b_short"),
                Some("c_short"),
            ])),
            Arc::new(StringViewArray::from(vec![
                Some("a_very_long_string_exceeding_inline_12"),
                Some("z_very_long_string_exceeding_inline_12"),
                Some("z_very_long_string_exceeding_inline_12"),
                Some("b_short"),
                Some("c_short"),
            ])),
        ),
        (
            "bool_min",
            Operation::Min,
            Arc::new(BooleanArray::from(vec![
                Some(true),
                None,
                Some(false),
                Some(true),
                Some(true),
            ])),
            Arc::new(BooleanArray::from(vec![
                Some(true),
                Some(true),
                Some(false),
                Some(true),
                Some(true),
            ])),
        ),
        (
            "bool_max",
            Operation::Max,
            Arc::new(BooleanArray::from(vec![
                Some(false),
                None,
                Some(true),
                None,
                Some(false),
            ])),
            Arc::new(BooleanArray::from(vec![
                Some(false),
                Some(false),
                Some(true),
                None,
                Some(false),
            ])),
        ),
    ];

    for (label, op, values, expected) in cases {
        let data_type = values.data_type().clone();
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("mn", DataType::Int64, false),
                Field::new("seq", DataType::Int64, false),
                Field::new("v", data_type.clone(), true),
            ])),
            vec![
                // Two matches: rows 0..3 (mn=1) and rows 3..5 (mn=2).
                Arc::new(Int64Array::from(vec![1, 1, 1, 2, 2])),
                Arc::new(Int64Array::from(vec![1, 2, 3, 1, 2])),
                values,
            ],
        )?;
        let measure = Measure {
            op,
            value: Arc::new(Column::new("v", 2)),
            mask: None,
            output: data_type,
            default_value: None,
        };
        for chunk in [1, 2, 5] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
            let (mut state, output_schema) =
                single_measure_state(batch.schema(), measure.clone(), &pool);
            let mut parts = Vec::new();
            let mut start = 0;
            while start < batch.num_rows() {
                let len = chunk.min(batch.num_rows() - start);
                parts.push(
                    state.batch(batch.slice(start, len), Arc::clone(&output_schema))?,
                );
                start += len;
            }
            let actual = concat(
                &parts
                    .iter()
                    .map(|b| b.column(3).as_ref())
                    .collect::<Vec<_>>(),
            )?;
            assert_eq!(actual.as_ref(), expected.as_ref(), "{label} chunk={chunk}");
            drop(state);
            assert_eq!(pool.reserved(), 0, "{label} chunk={chunk} leaked memory");
        }
    }

    // Float32 total_cmp order: -0.0 < +0.0 < NaN.
    let f32_vals: ArrayRef =
        Arc::new(Float32Array::from(vec![0.0f32, -0.0f32, f32::NAN]));
    let f32_min = numeric(
        &Measure {
            op: Operation::Min,
            value: Arc::new(Column::new("v", 0)),
            mask: None,
            output: DataType::Float32,
            default_value: None,
        },
        &mut Carry::default(),
        &f32_vals,
        &[true, false, false],
        |_| true,
    )?;
    assert_eq!(
        f32_min
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap()
            .value(2)
            .to_bits(),
        (-0.0f32).to_bits()
    );
    let f32_max = numeric(
        &Measure {
            op: Operation::Max,
            value: Arc::new(Column::new("v", 0)),
            mask: None,
            output: DataType::Float32,
            default_value: None,
        },
        &mut Carry::default(),
        &f32_vals,
        &[true, false, false],
        |_| true,
    )?;
    assert!(
        f32_max
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap()
            .value(2)
            .is_nan()
    );
    Ok(())
}

#[tokio::test]
async fn streaming_match_window_reports_baseline_metrics_and_cardinality() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("mn", DataType::Int64, true),
        Field::new("seq", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![Some(1), Some(1), Some(2)])),
            Arc::new(Int64Array::from(vec![10, 20, 30])),
        ],
    )?;

    for lookahead in [false, true] {
        let exec = shift_exec(vec![batch.clone()], lookahead)?;
        assert!(matches!(
            exec.cardinality_effect(),
            CardinalityEffect::Equal
        ));
        let ctx = Arc::new(TaskContext::default());
        let stream = exec.execute(0, ctx)?;
        let out: Vec<RecordBatch> = futures::TryStreamExt::try_collect(stream).await?;
        let total_rows: usize = out.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 3);

        let metrics = exec
            .metrics()
            .expect("StreamingMatchWindowExec must expose baseline metrics");
        assert_eq!(metrics.output_rows(), Some(3));
        assert!(
            metrics.elapsed_compute().is_some_and(|ns| ns > 0),
            "expected positive elapsed_compute, got {:?}",
            metrics.elapsed_compute()
        );
    }
    Ok(())
}

#[cfg(all(feature = "sql", feature = "proto"))]
#[tokio::test]
async fn filtered_window_agg_respects_boundary_and_forwards_plan_contracts() -> Result<()>
{
    use datafusion::arrow::array::Int64Array;
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::datasource::MemTable;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::functions_aggregate::count::count_udaf;
    use datafusion::logical_expr::{WindowFrame, WindowFunctionDefinition};
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;
    use datafusion::physical_plan::execution_plan::InputOrderMode;
    use datafusion::physical_plan::windows::{
        BoundedWindowAggExec, create_window_expr, schema_add_window_field,
    };
    use datafusion::prelude::SessionConfig;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 1, 1])),
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(Int64Array::from(vec![10, 30, 20])),
        ],
    )?;
    let ctx = crate::new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(SessionConfig::new().with_target_partitions(1)),
    )?;
    ctx.register_table("t", Arc::new(MemTable::try_new(schema, vec![vec![batch]])?))?;

    let plan = ctx
        .sql(
            "SELECT k, ts, val, mn FROM t MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn
                 ALL ROWS PER MATCH WITH UNMATCHED ROWS PATTERN (A B)
                 DEFINE A AS val < 20, B AS val >= 20
             )",
        )
        .await?
        .create_physical_plan()
        .await?;
    let mut matcher_exec = None;
    plan.apply(|node| {
        if node.name() == "MatchRecognizePatternExec" {
            matcher_exec = Some(Arc::clone(node));
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let matcher_exec = matcher_exec.expect("MatchRecognizePatternExec");
    let m_schema = matcher_exec.schema();
    let val_idx = m_schema.index_of("val")?;
    let val_col: Arc<dyn PhysicalExpr> = Arc::new(Column::new("val", val_idx));
    let fun = WindowFunctionDefinition::AggregateUDF(count_udaf());
    let extended =
        schema_add_window_field(&[Arc::clone(&val_col)], &m_schema, &fun, "cnt")?;
    let win_expr = create_window_expr(
        &fun,
        "cnt".to_string(),
        &[Arc::clone(&val_col)],
        &[],
        &[PhysicalSortExpr::new_default(val_col).desc()],
        Arc::new(WindowFrame::new(Some(false))),
        extended,
        false,
        false,
        None,
    )?;
    let inner: Arc<dyn ExecutionPlan> = Arc::new(BoundedWindowAggExec::try_new(
        vec![win_expr],
        Arc::clone(&matcher_exec),
        InputOrderMode::Sorted,
        false,
    )?);
    let filtered = Arc::new(FilteredWindowAggExec::new(
        Arc::clone(&inner),
        vec![None],
        vec![false],
    ));

    // A general FilteredWindowAggExec with non-matching ordering must act as a boundary.
    assert!(admission::matcher(filtered.as_ref()).is_none());

    // Distribution and property-preserving child replacement must forward to `inner`.
    #[allow(deprecated)]
    {
        assert_eq!(
            format!("{:?}", filtered.required_input_distribution()),
            format!("{:?}", inner.required_input_distribution())
        );
        let kept = Arc::clone(&filtered)
            .with_new_children_and_same_properties(vec![Arc::clone(&matcher_exec)])?;
        assert!(Arc::ptr_eq(kept.properties(), filtered.properties()));
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn unbounded_filtered_window_keeps_streaming_parity() -> Result<()> {
    use datafusion::arrow::array::Int64Array;
    use datafusion::catalog::streaming::StreamingTable;
    use datafusion::common::tree_node::TreeNode;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::logical_expr::col;
    use datafusion::physical_plan::sorts::sort::SortExec;
    use datafusion::physical_plan::streaming::PartitionStream;
    use datafusion::prelude::SessionConfig;

    #[derive(Debug)]
    struct InfiniteRowStream {
        schema: SchemaRef,
        batch: RecordBatch,
    }

    impl PartitionStream for InfiniteRowStream {
        fn schema(&self) -> &SchemaRef {
            &self.schema
        }

        fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
            let batch = self.batch.clone();
            let stream = futures::stream::iter(vec![Ok(batch.clone()), Ok(batch)]);
            Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&self.schema),
                stream,
            ))
        }
    }

    let ctx = crate::new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(SessionConfig::new().with_target_partitions(1)),
    )?;

    // 1. Plain non-MATCH_RECOGNIZE unbounded stream with a column named
    //    `__mr_match_number` must not be wrapped by `MatchWindow`.
    let plain_schema = Arc::new(Schema::new(vec![
        Field::new("__mr_match_number", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let plain_batch = RecordBatch::try_new(
        Arc::clone(&plain_schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 1, 2, 2])),
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            Arc::new(Int64Array::from(vec![10, 20, 30, 40])),
        ],
    )?;
    let plain_table = StreamingTable::try_new(
        Arc::clone(&plain_schema),
        vec![Arc::new(InfiniteRowStream {
            schema: plain_schema,
            batch: plain_batch,
        })],
    )?
    .with_infinite_table(true)
    .with_sort_order(vec![
        col("__mr_match_number").sort(true, false),
        col("ts").sort(true, false),
    ]);
    ctx.register_table("plain_stream", Arc::new(plain_table))?;

    let plain_plan = ctx
        .sql(
            "SELECT __mr_match_number, ts,
                    SUM(val) FILTER (WHERE val > 10) OVER (
                        PARTITION BY __mr_match_number ORDER BY ts
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS s
             FROM plain_stream LIMIT 4",
        )
        .await?
        .create_physical_plan()
        .await?;
    assert!(
        !plain_plan.exists(|n| Ok(n.is::<SortExec>()))?,
        "plain unbounded stream regressed to SortExec:\n{}",
        datafusion::physical_plan::displayable(plain_plan.as_ref()).indent(true)
    );
    let plain_rows: usize = ctx
        .sql(
            "SELECT __mr_match_number, ts,
                    SUM(val) FILTER (WHERE val > 10) OVER (
                        PARTITION BY __mr_match_number ORDER BY ts
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS s
             FROM plain_stream LIMIT 4",
        )
        .await?
        .collect()
        .await?
        .iter()
        .map(RecordBatch::num_rows)
        .sum();
    assert_eq!(plain_rows, 4);

    // 2. Unbounded MATCH_RECOGNIZE stream with an outer filtered fallback window
    //    referencing `__mr_match_number` (wrapped in `FilteredWindowAggExec`
    //    under `proto`) must choose a fitting `InputOrderMode` without `SortExec`.
    let mr_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let mr_batch = RecordBatch::try_new(
        Arc::clone(&mr_schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            Arc::new(Int64Array::from(vec![10, 30, 10, 40])),
        ],
    )?;
    let mr_table = StreamingTable::try_new(
        Arc::clone(&mr_schema),
        vec![Arc::new(InfiniteRowStream {
            schema: mr_schema,
            batch: mr_batch,
        })],
    )?
    .with_infinite_table(true)
    .with_sort_order(vec![col("ts").sort(true, false)]);
    ctx.register_table("mr_stream", Arc::new(mr_table))?;

    let mr_sql = "SELECT ts, __mr_match_number,
                         SUM(val) FILTER (WHERE val > 10) OVER (
                             PARTITION BY val, __mr_match_number ORDER BY ts
                             ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                         ) AS s
                  FROM (
                      SELECT ts, val, mn AS __mr_match_number FROM mr_stream MATCH_RECOGNIZE (
                          ORDER BY ts
                          MEASURES MATCH_NUMBER() AS mn
                          ALL ROWS PER MATCH
                          PATTERN (A B)
                          DEFINE A AS val < 20, B AS val >= 20
                      )
                  ) LIMIT 4";
    let mr_plan = ctx.sql(mr_sql).await?.create_physical_plan().await?;
    assert!(
        !mr_plan.exists(|n| Ok(n.is::<SortExec>()))?,
        "unbounded MATCH_RECOGNIZE filtered window regressed to SortExec:\n{}",
        datafusion::physical_plan::displayable(mr_plan.as_ref()).indent(true)
    );
    #[cfg(feature = "proto")]
    assert!(
        mr_plan.exists(|n| Ok(n.is::<FilteredWindowAggExec>()))?,
        "expected FilteredWindowAggExec in proto plan:\n{}",
        datafusion::physical_plan::displayable(mr_plan.as_ref()).indent(true)
    );
    let mr_rows: usize = ctx
        .sql(mr_sql)
        .await?
        .collect()
        .await?
        .iter()
        .map(RecordBatch::num_rows)
        .sum();
    assert_eq!(mr_rows, 4);
    Ok(())
}

#[test]
fn compact_array_reuses_non_view_sibling_buffers_zero_copy() -> Result<()> {
    let huge = "h".repeat(1024 * 1024);
    let live = "live_view_value_over_12_bytes";
    let views: ArrayRef = Arc::new(StringViewArray::from(vec![huge.as_str(), live]));
    let ints_values: ArrayRef = Arc::new(Int32Array::from_iter_values(0..131_072));
    let ints: ArrayRef = Arc::new(ListArray::try_new(
        Arc::new(Field::new_list_field(DataType::Int32, false)),
        OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 65_536, 131_072])),
        ints_values,
        None,
    )?);
    let struct_arr: ArrayRef = Arc::new(StructArray::try_new(
        vec![
            Field::new("view", DataType::Utf8View, true),
            Field::new(
                "ints",
                DataType::List(Arc::new(Field::new_list_field(DataType::Int32, false))),
                false,
            ),
        ]
        .into(),
        vec![views, ints],
        None,
    )?);

    let taken = take(struct_arr.as_ref(), &UInt64Array::from(vec![1]), None)?;
    let compacted = compact_array(&taken)?;
    compacted.to_data().validate_full()?;

    let taken_struct = taken.as_struct();
    let out_struct = compacted.as_struct();
    assert!(
        Arc::ptr_eq(out_struct.column(1), taken_struct.column(1)),
        "expected non-view List<Int32> sibling to be reused zero-copy"
    );
    let out_view = out_struct.column(0).as_string_view();
    assert_eq!(out_view.value(0), live);
    assert_eq!(
        out_view
            .data_buffers()
            .iter()
            .map(Buffer::len)
            .sum::<usize>(),
        live.len()
    );
    Ok(())
}

#[test]
fn compact_array_drops_hidden_byte_views_in_null_leaves_and_nested_containers()
-> Result<()> {
    let hidden = "x".repeat(4 * 1024 * 1024);
    let live = "live_string_over_12_bytes";
    let total_payload_bytes = |arr: &ArrayRef| -> usize {
        match arr.data_type() {
            DataType::Utf8View => arr
                .as_string_view()
                .data_buffers()
                .iter()
                .map(Buffer::len)
                .sum(),
            DataType::BinaryView => arr
                .as_binary_view()
                .data_buffers()
                .iter()
                .map(Buffer::len)
                .sum(),
            _ => unreachable!(),
        }
    };

    // 1. NULL Utf8View and BinaryView rows whose descriptors still point at a 4 MiB payload.
    let base_str = StringViewArray::from(vec![hidden.as_str()]);
    let null_str: ArrayRef = Arc::new(StringViewArray::try_new(
        base_str.views().clone(),
        base_str.data_buffers().to_vec(),
        Some(NullBuffer::from(vec![false])),
    )?);
    let compacted_str = compact_array(&null_str)?;
    compacted_str.to_data().validate_full()?;
    assert!(compacted_str.is_null(0));
    assert_eq!(total_payload_bytes(&compacted_str), 0);
    assert_eq!(compacted_str.as_string_view().views()[0], 0);

    let base_bin = BinaryViewArray::from(vec![hidden.as_bytes()]);
    let null_bin: ArrayRef = Arc::new(BinaryViewArray::try_new(
        base_bin.views().clone(),
        base_bin.data_buffers().to_vec(),
        Some(NullBuffer::from(vec![false])),
    )?);
    let compacted_bin = compact_array(&null_bin)?;
    compacted_bin.to_data().validate_full()?;
    assert!(compacted_bin.is_null(0));
    assert_eq!(total_payload_bytes(&compacted_bin), 0);
    assert_eq!(compacted_bin.as_binary_view().views()[0], 0);

    // 2. NULL outer Struct wrapping a physically valid 4 MiB Utf8View plus a valid sibling row.
    let struct_views: ArrayRef =
        Arc::new(StringViewArray::from(vec![hidden.as_str(), live]));
    let outer_struct: ArrayRef = Arc::new(StructArray::try_new(
        vec![Field::new("s", DataType::Utf8View, false)].into(),
        vec![struct_views],
        Some(NullBuffer::from(vec![false, true])),
    )?);
    let compacted_struct = compact_array(&outer_struct)?;
    compacted_struct.to_data().validate_full()?;
    assert!(compacted_struct.is_null(0));
    assert!(compacted_struct.is_valid(1));
    let child_view = compacted_struct.as_struct().column(0);
    assert_eq!(child_view.as_string_view().value(1), live);
    assert_eq!(total_payload_bytes(child_view), live.len());
    assert!(compacted_struct.get_array_memory_size() < 4096);

    let taken_null_row = take(outer_struct.as_ref(), &UInt64Array::from(vec![0]), None)?;
    let compacted_null_row = compact_array(&taken_null_row)?;
    compacted_null_row.to_data().validate_full()?;
    assert!(compacted_null_row.is_null(0));
    assert_eq!(
        total_payload_bytes(compacted_null_row.as_struct().column(0)),
        0
    );
    assert!(compacted_null_row.get_array_memory_size() < 4096);

    // 3. NULL outer Struct wrapping List<Utf8View>, LargeList<Utf8View>,
    //    FixedSizeList<Utf8View, 2>, and Map<Utf8View, Utf8View>.
    let item_field = Arc::new(Field::new_list_field(DataType::Utf8View, false));
    let list_child: ArrayRef =
        Arc::new(StringViewArray::from(vec![hidden.as_str(), live]));
    let list_arr: ArrayRef = Arc::new(ListArray::try_new(
        Arc::clone(&item_field),
        OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 1, 2])),
        Arc::clone(&list_child),
        None,
    )?);
    let large_list_arr: ArrayRef = Arc::new(LargeListArray::try_new(
        Arc::clone(&item_field),
        OffsetBuffer::new(ScalarBuffer::from(vec![0i64, 1, 2])),
        list_child,
        None,
    )?);
    let fsl_values: ArrayRef = Arc::new(StringViewArray::from(vec![
        hidden.as_str(),
        hidden.as_str(),
        live,
        "inline",
    ]));
    let fsl_arr: ArrayRef = Arc::new(FixedSizeListArray::try_new(
        Arc::clone(&item_field),
        2,
        fsl_values,
        None,
    )?);
    let map_entries_fields: datafusion::arrow::datatypes::Fields = vec![
        Field::new("keys", DataType::Utf8View, false),
        Field::new("values", DataType::Utf8View, true),
    ]
    .into();
    let map_entries = StructArray::try_new(
        map_entries_fields.clone(),
        vec![
            Arc::new(StringViewArray::from(vec![hidden.as_str(), live])) as ArrayRef,
            Arc::new(StringViewArray::from(vec![hidden.as_str(), live])) as ArrayRef,
        ],
        None,
    )?;
    let map_field = Arc::new(Field::new(
        "entries",
        DataType::Struct(map_entries_fields),
        false,
    ));
    let map_arr: ArrayRef = Arc::new(MapArray::try_new(
        map_field,
        OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 1, 2])),
        map_entries,
        None,
        false,
    )?);

    for nested in [list_arr, large_list_arr, fsl_arr, map_arr] {
        let wrapped: ArrayRef = Arc::new(StructArray::try_new(
            vec![Field::new("c", nested.data_type().clone(), false)].into(),
            vec![nested],
            Some(NullBuffer::from(vec![false, true])),
        )?);
        let compacted = compact_array(&wrapped)?;
        compacted.to_data().validate_full()?;
        assert!(compacted.is_null(0));
        assert!(compacted.is_valid(1));
        assert!(
            compacted.get_array_memory_size() < 8192,
            "hidden payload survived compaction for {}: {} B",
            wrapped.data_type(),
            compacted.get_array_memory_size()
        );
        // Taking only the NULL row must drop every payload byte.
        let null_only = take(wrapped.as_ref(), &UInt64Array::from(vec![0]), None)?;
        let compacted_null_only = compact_array(&null_only)?;
        compacted_null_only.to_data().validate_full()?;
        assert!(compacted_null_only.is_null(0));
        assert!(compacted_null_only.get_array_memory_size() < 4096);
    }

    // Sliced List<Utf8View> with 4 MiB payload outside the live slice bounds.
    let sliced_list_src: ArrayRef = Arc::new(ListArray::try_new(
        Arc::clone(&item_field),
        OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 1, 2, 3])),
        Arc::new(StringViewArray::from(vec![
            hidden.as_str(),
            live,
            hidden.as_str(),
        ])),
        None,
    )?);
    let sliced_list = sliced_list_src.slice(1, 1);
    let compacted_sliced = compact_array(&sliced_list)?;
    compacted_sliced.to_data().validate_full()?;
    assert_eq!(
        total_payload_bytes(compacted_sliced.as_list::<i32>().values()),
        live.len()
    );
    assert_eq!(
        compacted_sliced
            .as_list::<i32>()
            .value(0)
            .as_string_view()
            .value(0),
        live
    );

    // Standalone NULL List<Utf8View> (non-empty offset range under NULL row) and
    // standalone NULL FixedSizeList<Utf8View, 2> drop hidden payloads too.
    let null_list: ArrayRef = Arc::new(ListArray::try_new(
        Arc::clone(&item_field),
        OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 1, 2])),
        Arc::new(StringViewArray::from(vec![hidden.as_str(), live])),
        Some(NullBuffer::from(vec![false, true])),
    )?);
    let compacted_null_list = compact_array(&null_list)?;
    compacted_null_list.to_data().validate_full()?;
    assert!(compacted_null_list.is_null(0));
    assert_eq!(
        total_payload_bytes(compacted_null_list.as_list::<i32>().values()),
        live.len()
    );

    let null_fsl: ArrayRef = Arc::new(FixedSizeListArray::try_new(
        Arc::clone(&item_field),
        2,
        Arc::new(StringViewArray::from(vec![
            hidden.as_str(),
            hidden.as_str(),
            live,
            "inline",
        ])),
        Some(NullBuffer::from(vec![false, true])),
    )?);
    let compacted_null_fsl = compact_array(&null_fsl)?;
    compacted_null_fsl.to_data().validate_full()?;
    assert!(compacted_null_fsl.is_null(0));
    assert_eq!(
        total_payload_bytes(compacted_null_fsl.as_fixed_size_list().values()),
        live.len()
    );

    // 4. NULL outer Struct -> (NULL | valid) inner Struct -> non-nullable Utf8View child
    //    (plus a non-nullable Null sibling when the inner Struct is also NULL).
    for include_null_sibling in [true, false] {
        let (inner_fields, inner_cols, inner_nulls) = if include_null_sibling {
            (
                vec![
                    Field::new("leaf", DataType::Utf8View, false),
                    Field::new("n", DataType::Null, false),
                ],
                vec![
                    Arc::new(StringViewArray::from(vec![hidden.as_str()])) as ArrayRef,
                    new_null_array(&DataType::Null, 1),
                ],
                Some(NullBuffer::from(vec![false])),
            )
        } else {
            (
                vec![Field::new("leaf", DataType::Utf8View, false)],
                vec![Arc::new(StringViewArray::from(vec![hidden.as_str()])) as ArrayRef],
                None,
            )
        };
        let inner: ArrayRef = Arc::new(StructArray::try_new(
            inner_fields.into(),
            inner_cols,
            inner_nulls,
        )?);
        let nested_struct: ArrayRef = Arc::new(StructArray::try_new(
            vec![Field::new("inner", inner.data_type().clone(), true)].into(),
            vec![inner],
            Some(NullBuffer::from(vec![false])),
        )?);
        let compacted = compact_array(&nested_struct)?;
        compacted.to_data().validate_full()?;
        assert!(compacted.is_null(0));
        let leaf = compacted.as_struct().column(0).as_struct().column(0);
        assert_eq!(total_payload_bytes(leaf), 0);
        assert!(leaf.nulls().is_none());
    }
    Ok(())
}

#[test]
fn compact_byte_view_splits_blocks_and_handles_oversized_views() -> Result<()> {
    let masked_big = "m".repeat(100);
    let v20 = "a".repeat(20);
    let v18 = "b".repeat(18);
    let v60 = "c".repeat(60);
    let v25 = "d".repeat(25);
    let base = StringViewArray::from(vec![
        masked_big.as_str(),
        v20.as_str(),
        "hi",
        v18.as_str(),
        v60.as_str(),
        masked_big.as_str(),
        v25.as_str(),
    ]);
    // Row 0 is physically NULL; row 5 is masked by an ancestor bitmap.
    let arr: ArrayRef = Arc::new(StringViewArray::try_new(
        base.views().clone(),
        base.data_buffers().to_vec(),
        Some(NullBuffer::from(vec![
            false, true, true, true, true, true, true,
        ])),
    )?);
    let ancestor = ValidMask::Bitmap(NullBuffer::from(vec![
        true, true, true, true, true, false, true,
    ]));

    let out =
        compact_byte_view_with_max_block_size(arr.as_string_view(), &arr, &ancestor, 40)?;
    out.to_data().validate_full()?;
    let view = out.as_string_view();
    let block_lens: Vec<usize> = view.data_buffers().iter().map(Buffer::len).collect();
    assert_eq!(block_lens, vec![38, 60, 25]);
    assert!(view.is_null(0));
    assert_eq!(view.views()[0], 0);
    assert_eq!(view.value(1), v20);
    assert_eq!(view.value(2), "hi");
    assert_eq!(view.value(3), v18);
    assert_eq!(view.value(4), v60);
    assert!(view.is_valid(5));
    assert_eq!(view.views()[5], 0);
    assert_eq!(view.value(6), v25);
    Ok(())
}
