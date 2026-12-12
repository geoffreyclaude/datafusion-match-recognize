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

#![cfg(feature = "sql")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;
use std::task::Poll;

use datafusion::arrow::buffer::{Buffer, NullBuffer, OffsetBuffer};
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::arrow::{array::*, datatypes::*};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{DataFusionError, Result};
use datafusion::datasource::MemTable;
use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryPool, MemoryReservation,
};
use datafusion::execution::{SessionStateBuilder, runtime_env::RuntimeEnvBuilder};
use datafusion::physical_plan::{ExecutionPlan, collect, execute_stream};
use datafusion::prelude::{SessionConfig, SessionContext, col};
use datafusion_match_recognize::{MatchRecognizeConfig, new_match_recognize_context};
use futures::StreamExt;

const LARGE_ALLOC_THRESHOLD: usize = 1 << 20;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static LARGE_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
    static PEAK_LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
    static FILL_BASE_LIVE: Cell<isize> = const { Cell::new(0) };
    static FILL_PEAK_DELTA: Cell<isize> = const { Cell::new(0) };
    static TRACK_FILL_DELTA: Cell<bool> = const { Cell::new(false) };
}

struct CountingSystemAlloc;

#[global_allocator]
static GLOBAL_ALLOC: CountingSystemAlloc = CountingSystemAlloc;

fn record_live(live: isize) {
    LIVE_BYTES.set(live);
    if live > PEAK_LIVE_BYTES.get() {
        PEAK_LIVE_BYTES.set(live);
    }
    if TRACK_FILL_DELTA.get() {
        let delta = live.saturating_sub(FILL_BASE_LIVE.get());
        if delta > FILL_PEAK_DELTA.get() {
            FILL_PEAK_DELTA.set(delta);
        }
    }
}

fn on_alloc(size: usize) {
    if TRACK_ALLOCS.get() {
        if size >= LARGE_ALLOC_THRESHOLD {
            LARGE_ALLOC_COUNT.set(LARGE_ALLOC_COUNT.get() + 1);
        }
        record_live(LIVE_BYTES.get().saturating_add(size as isize));
    }
}

fn on_dealloc(size: usize) {
    if TRACK_ALLOCS.get() {
        LIVE_BYTES.set(LIVE_BYTES.get().saturating_sub(size as isize));
    }
}

unsafe impl GlobalAlloc for CountingSystemAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        on_alloc(l.size());
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        on_dealloc(l.size());
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        on_alloc(l.size());
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if TRACK_ALLOCS.get() {
            if n >= LARGE_ALLOC_THRESHOLD {
                LARGE_ALLOC_COUNT.set(LARGE_ALLOC_COUNT.get() + 1);
            }
            record_live(
                LIVE_BYTES
                    .get()
                    .saturating_add(n as isize - l.size() as isize),
            );
        }
        unsafe { System.realloc(p, l, n) }
    }
}

struct LargeAllocGuard;
impl LargeAllocGuard {
    fn start() -> Self {
        LARGE_ALLOC_COUNT.set(0);
        LIVE_BYTES.set(0);
        PEAK_LIVE_BYTES.set(0);
        FILL_BASE_LIVE.set(0);
        FILL_PEAK_DELTA.set(0);
        TRACK_FILL_DELTA.set(false);
        TRACK_ALLOCS.set(true);
        Self
    }
    fn count(&self) -> usize {
        LARGE_ALLOC_COUNT.get()
    }
    fn peak_live(&self) -> usize {
        PEAK_LIVE_BYTES.get().max(0) as usize
    }
    fn fill_peak_delta(&self) -> usize {
        FILL_PEAK_DELTA.get().max(0) as usize
    }
}
impl Drop for LargeAllocGuard {
    fn drop(&mut self) {
        TRACK_FILL_DELTA.set(false);
        TRACK_ALLOCS.set(false);
    }
}

#[derive(Debug)]
struct SpyPool {
    inner: GreedyMemoryPool,
    watch_threshold: usize,
    last_grant: std::sync::atomic::AtomicUsize,
    last_denied: std::sync::atomic::AtomicUsize,
}

impl SpyPool {
    fn new(cap: usize, watch_threshold: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: GreedyMemoryPool::new(cap),
            watch_threshold,
            last_grant: std::sync::atomic::AtomicUsize::new(0),
            last_denied: std::sync::atomic::AtomicUsize::new(0),
        })
    }
}

impl std::fmt::Display for SpyPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SpyPool({})", self.inner)
    }
}

impl MemoryPool for SpyPool {
    fn name(&self) -> &str {
        "SpyPool"
    }
    fn grow(&self, r: &MemoryReservation, additional: usize) {
        self.inner.grow(r, additional);
    }
    fn shrink(&self, r: &MemoryReservation, shrink: usize) {
        TRACK_FILL_DELTA.set(false);
        self.inner.shrink(r, shrink);
    }
    fn try_grow(&self, r: &MemoryReservation, additional: usize) -> Result<()> {
        if TRACK_FILL_DELTA.get() {
            TRACK_FILL_DELTA.set(false);
        }
        match self.inner.try_grow(r, additional) {
            Ok(()) => {
                if self.watch_threshold > 0 && additional >= self.watch_threshold {
                    self.last_grant
                        .store(additional, std::sync::atomic::Ordering::Relaxed);
                    FILL_BASE_LIVE.set(LIVE_BYTES.get());
                    FILL_PEAK_DELTA.set(0);
                    TRACK_FILL_DELTA.set(true);
                }
                Ok(())
            }
            Err(e) => {
                self.last_denied
                    .store(additional, std::sync::atomic::Ordering::Relaxed);
                Err(e)
            }
        }
    }
    fn reserved(&self) -> usize {
        self.inner.reserved()
    }
    fn memory_limit(&self) -> datafusion::execution::memory_pool::MemoryLimit {
        self.inner.memory_limit()
    }
}

type Replay = (usize, usize, usize); // (batches, prepared_rows, floor_advances)

fn i64s(it: impl IntoIterator<Item = i64>) -> ArrayRef {
    Arc::new(Int64Array::from_iter_values(it))
}

fn flat_sv(vals: &[&str], pad: Option<&str>) -> ArrayRef {
    let mut sv = StringViewBuilder::new();
    for &s in vals.iter().chain(pad.iter()) {
        sv.append_value(s);
    }
    Arc::new(sv.finish().slice(0, vals.len()))
}

fn null_view_4mib(fill: char) -> Result<ArrayRef> {
    let mut b = StringViewBuilder::new();
    b.append_value(fill.to_string().repeat(4 << 20));
    let v = b.finish();
    Ok(Arc::new(StringViewArray::try_new(
        v.views().clone(),
        v.data_buffers().to_vec(),
        Some(NullBuffer::new_null(1)),
    )?))
}

fn null_utf8_4mib(fill: char) -> Result<ArrayRef> {
    let p = fill.to_string().repeat(4 << 20);
    let off = OffsetBuffer::new(vec![0i32, p.len() as i32].into());
    Ok(Arc::new(StringArray::try_new(
        off,
        Buffer::from(p.as_bytes()),
        Some(NullBuffer::new_null(1)),
    )?))
}

fn mk_1row(col_name: &str, n: i64, arr: &ArrayRef) -> Result<Vec<RecordBatch>> {
    (0..n)
        .map(|i| {
            let v = if i + 1 == n { 2 } else { 1 };
            Ok(RecordBatch::try_from_iter([
                (col_name, Arc::clone(arr)),
                ("ts", i64s([i])),
                ("v", i64s([v])),
            ])?)
        })
        .collect()
}

fn non_flat_arrays() -> Result<Vec<(&'static str, ArrayRef)>> {
    let it = Arc::new(Field::new("item", DataType::Int64, false));
    let off = OffsetBuffer::new(vec![0i32, 1].into());
    let f = |n, dt, nu| Field::new(n, dt, nu);
    let n1 = Some(NullBuffer::new_null(1));
    let inner: ArrayRef = Arc::new(StructArray::try_new(
        Fields::from(vec![f("x", DataType::Null, false)]),
        vec![Arc::new(NullArray::new(1)) as ArrayRef],
        n1.clone(),
    )?);
    let nested_null: ArrayRef = Arc::new(StructArray::try_new(
        Fields::from(vec![f("inner", inner.data_type().clone(), false)]),
        vec![inner],
        n1,
    )?);
    nested_null.to_data().validate_full()?;
    let list = ListArray::try_new(it, off, i64s([7]), None)?;
    Ok(vec![
        ("List", Arc::new(list)),
        ("Struct->Struct->Null", nested_null),
    ])
}

fn wide_flat_sv_batches(
    num_cols: usize,
    rows: i64,
) -> Result<(Vec<RecordBatch>, Vec<String>)> {
    let payload = b"twenty-byte-payload!";
    let shared: ArrayRef = Arc::new(StringViewArray::try_new(
        vec![make_view(payload, 0, 0)].into(),
        vec![Buffer::from(payload.as_slice())],
        None,
    )?);
    let names: Vec<String> = (0..num_cols).map(|i| format!("k{i}")).collect();
    let mut fields: Vec<Field> = names
        .iter()
        .map(|n| Field::new(n, DataType::Utf8View, false))
        .collect();
    fields.push(Field::new("ts", DataType::Int64, false));
    fields.push(Field::new("v", DataType::Int64, false));
    let schema = Arc::new(Schema::new(fields));
    let batches = (0..rows)
        .map(|i| {
            let mut cols = Vec::with_capacity(num_cols + 2);
            for _ in 0..num_cols {
                cols.push(Arc::clone(&shared));
            }
            cols.push(i64s([i]));
            cols.push(i64s([1 + i64::from(i + 1 == rows)]));
            Ok(RecordBatch::try_new(Arc::clone(&schema), cols)?)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((batches, names))
}

fn ctx_with_mr_pool(
    mr: MatchRecognizeConfig,
    batch_size: usize,
    pool: Option<Arc<dyn MemoryPool>>,
) -> Result<SessionContext> {
    let mut cfg = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(if batch_size == 0 { 256 } else { batch_size });
    cfg.options_mut().extensions.insert(mr);
    let mut st = SessionStateBuilder::new()
        .with_default_features()
        .with_config(cfg);
    if let Some(p) = pool {
        let rt = RuntimeEnvBuilder::new().with_memory_pool(p).build_arc()?;
        st = st.with_runtime_env(rt);
    }
    new_match_recognize_context(st)
}

fn ctx_with_mr(
    mr: MatchRecognizeConfig,
    batch_size: usize,
    cap: usize,
) -> Result<(SessionContext, Option<Arc<dyn MemoryPool>>)> {
    let pool =
        (cap > 0).then(|| Arc::new(GreedyMemoryPool::new(cap)) as Arc<dyn MemoryPool>);
    let ctx = ctx_with_mr_pool(mr, batch_size, pool.clone())?;
    Ok((ctx, pool))
}

fn register_t(ctx: &SessionContext, bs: &[RecordBatch], sort: &[&str]) -> Result<()> {
    let mut t = MemTable::try_new(bs[0].schema(), vec![bs.to_vec()])?;
    if !sort.is_empty() {
        t = t.with_sort_order(vec![
            sort.iter().map(|c| col(*c).sort(true, false)).collect(),
        ]);
    }
    ctx.register_table("t", Arc::new(t))?;
    Ok(())
}

fn ctx_with_pool(
    off: bool,
    bs: &[RecordBatch],
    sort: &[&str],
    pool: Option<Arc<dyn MemoryPool>>,
) -> Result<SessionContext> {
    let mut mr = MatchRecognizeConfig::default();
    mr.diagnostics.disable_replay_free_advance = off;
    let ctx = ctx_with_mr_pool(mr, bs[0].num_rows(), pool)?;
    register_t(&ctx, bs, sort)?;
    Ok(ctx)
}

fn ctx_opts(
    off: bool,
    bs: &[RecordBatch],
    sort: &[&str],
    cap: usize,
    yield_us: Option<usize>,
) -> Result<(SessionContext, Option<Arc<dyn MemoryPool>>)> {
    let mut mr = MatchRecognizeConfig::default();
    mr.diagnostics.disable_replay_free_advance = off;
    if let Some(us) = yield_us {
        mr.limits.yield_slice_micros = us;
    }
    let (ctx, pool) = ctx_with_mr(mr, bs[0].num_rows(), cap)?;
    register_t(&ctx, bs, sort)?;
    Ok((ctx, pool))
}

fn ctx_for(
    off: bool,
    bs: &[RecordBatch],
    sort: &[&str],
    cap: usize,
) -> Result<(SessionContext, Option<Arc<dyn MemoryPool>>)> {
    ctx_opts(off, bs, sort, cap, None)
}

fn fmt_batches(bs: &[RecordBatch]) -> String {
    pretty_format_batches(bs).unwrap().to_string()
}

fn metrics(plan: &Arc<dyn ExecutionPlan>) -> Replay {
    let mut r = (0, 0, 0);
    let _ = plan.apply(|n| {
        if let Some(m) = n.metrics() {
            let g = |k| m.sum_by_name(k).map_or(0, |v| v.as_usize());
            r.0 += g("replay_batches");
            r.1 += g("replay_prepared_rows");
            r.2 += g("replay_floor_advances");
        }
        Ok(TreeNodeRecursion::Continue)
    });
    r
}

fn scan_routes(plan: &Arc<dyn ExecutionPlan>) -> (usize, usize) {
    let m = find_mr(plan).metrics().expect("matcher metrics");
    let g = |k| m.sum_by_name(k).map_or(0, |v| v.as_usize());
    (g("route.scan.specialized"), g("route.scan.generic"))
}

fn replay_tag(m: Replay) -> String {
    let fl = if m.2 > 0 { ">0" } else { "0" };
    format!("replay={}/{} floor={fl}", m.0, m.1)
}

fn err_tag<T>(res: &Result<T>) -> &'static str {
    match res {
        Ok(_) => "ok",
        Err(DataFusionError::ResourcesExhausted(_)) => "ResourcesExhausted",
        Err(_) => "other_err",
    }
}

fn rows_i64(res: &[RecordBatch]) -> Vec<Vec<i64>> {
    res.iter()
        .flat_map(|b| {
            let cs: Vec<_> = (0..b.num_columns())
                .map(|c| b.column(c).as_primitive::<Int64Type>())
                .collect();
            (0..b.num_rows()).map(move |i| cs.iter().map(|c| c.value(i)).collect())
        })
        .collect()
}

async fn run_raw(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
    off: bool,
) -> Result<(Vec<RecordBatch>, Replay)> {
    run_raw_opts(bs, sort, sql, cap, off, None).await
}

async fn run_raw_with_routes(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
    off: bool,
    yield_us: Option<usize>,
) -> Result<(Vec<RecordBatch>, Replay, (usize, usize))> {
    let (ctx, pool) = ctx_opts(off, bs, sort, cap, yield_us)?;
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let res = collect(plan.clone(), ctx.task_ctx()).await;
    let (m, routes) = (metrics(&plan), scan_routes(&plan));
    drop(plan);
    if let Some(p) = &pool {
        assert_eq!(p.reserved(), 0, "pool leaked bytes");
    }
    Ok((res?, m, routes))
}

async fn run_raw_opts(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
    off: bool,
    yield_us: Option<usize>,
) -> Result<(Vec<RecordBatch>, Replay)> {
    let (res, m, _) = run_raw_with_routes(bs, sort, sql, cap, off, yield_us).await?;
    Ok((res, m))
}

async fn run(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
    off: bool,
) -> Result<(Vec<Vec<i64>>, Replay)> {
    let (res, m) = run_raw(bs, sort, sql, cap, off).await?;
    Ok((rows_i64(&res), m))
}

async fn run_guarded(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
) -> Result<(Result<Vec<RecordBatch>>, Replay, usize, usize)> {
    let (ctx, pool) = ctx_for(false, bs, sort, cap)?;
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let g = LargeAllocGuard::start();
    let res = collect(plan.clone(), ctx.task_ctx()).await;
    let la = g.count();
    drop(g);
    let m = metrics(&plan);
    drop(plan);
    Ok((res, m, la, pool.map_or(0, |p| p.reserved())))
}

async fn run_spied(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
    watch_threshold: usize,
) -> Result<(
    Result<Vec<RecordBatch>>,
    Replay,
    usize,
    usize,
    usize,
    usize,
    usize,
)> {
    let spy = SpyPool::new(cap, watch_threshold);
    let ctx = ctx_with_pool(false, bs, sort, Some(spy.clone()))?;
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let g = LargeAllocGuard::start();
    let res = collect(plan.clone(), ctx.task_ctx()).await;
    let (peak, fill_delta) = (g.peak_live(), g.fill_peak_delta());
    drop(g);
    let m = metrics(&plan);
    drop(plan);
    let grant = spy.last_grant.load(std::sync::atomic::Ordering::Relaxed);
    let denied = spy.last_denied.load(std::sync::atomic::Ordering::Relaxed);
    Ok((res, m, peak, fill_delta, grant, denied, spy.reserved()))
}

async fn poll_once_and_cancel(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
) -> Result<usize> {
    let (ctx, pool) = ctx_for(false, bs, sort, cap)?;
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let mut s = execute_stream(plan.clone(), ctx.task_ctx())?;
    let _ = futures::future::poll_fn(|cx| Poll::Ready(s.poll_next_unpin(cx))).await;
    drop((s, plan));
    Ok(pool.unwrap().reserved())
}

fn mk3(rs: impl IntoIterator<Item = (i64, i64)>, ch: usize) -> Result<Vec<RecordBatch>> {
    let v: Vec<_> = rs.into_iter().collect();
    v.chunks(ch)
        .enumerate()
        .map(|(b, c)| {
            Ok(RecordBatch::try_from_iter([
                ("ts", i64s((b * ch..b * ch + c.len()).map(|i| i as i64))),
                ("v", i64s(c.iter().map(|x| x.0))),
                ("flag", i64s(c.iter().map(|x| x.1))),
            ])?)
        })
        .collect()
}

fn sql_mr(part: &str, sel: &str, msr: &str, pat: &str, def: &str) -> String {
    format!(
        "SELECT {sel} FROM t MATCH_RECOGNIZE ({part}ORDER BY ts MEASURES {msr} \
         ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN ({pat}) DEFINE {def})"
    )
}

const RANGE_DEF: &str = "A AS v IS NOT NULL AND MAX(A.v) - MIN(A.v) <= 40";

#[tokio::test]
async fn stateful_eviction_keeps_partition_key_register_and_sum() -> Result<()> {
    let sql = sql_mr(
        "PARTITION BY flag ",
        "flag, peak, total",
        "MAX(A.v) AS peak, SUM(A.v) AS total",
        "A+",
        RANGE_DEF,
    );
    // Both maxima are in the first evicted batch of their partition.
    let bs = mk3(
        (0..2).flat_map(|key| {
            (0..65_536).map(move |i| (key + 1 + 40 * i64::from(i == 0), key))
        }),
        256,
    )?;
    let (ctx, _) = ctx_for(false, &bs, &["flag", "ts"], 512 * 1024)?;
    let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
    let rows = collect(plan.clone(), ctx.task_ctx()).await?;
    assert_eq!(rows_i64(&rows), [[0, 41, 65_576], [1, 42, 131_112]]);
    assert!(metrics(&plan).2 > 2);
    let m = find_mr(&plan).metrics().unwrap();
    assert_eq!(
        m.sum_by_name("output.winning_register_values")
            .unwrap()
            .as_usize(),
        2
    );
    Ok(())
}

#[tokio::test]
async fn stateful_eviction_preserves_float_managed_sum_across_nan() -> Result<()> {
    // Partition 0 puts +inf in its first evicted batch and -inf at its final
    // retained row so producing NaN requires both the pre-folded carry and the
    // retained suffix; partition 1 is finite and forwards from the register.
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("flag", DataType::Int64, false),
        Field::new("price", DataType::Float64, false),
    ]));
    let batches: Vec<_> = (0..2_i64)
        .flat_map(|key| {
            let schema = schema.clone();
            (0..256_i64).map(move |b| {
                let start = key * 65_536 + b * 256;
                let ts = i64s(start..start + 256);
                let flag = i64s(std::iter::repeat_n(key, 256));
                let price = Arc::new(Float64Array::from_iter_values((0..256).map(|j| {
                    if key == 0 && b == 0 && j == 0 {
                        f64::INFINITY
                    } else if key == 0 && b == 255 && j == 255 {
                        f64::NEG_INFINITY
                    } else {
                        1.0
                    }
                }))) as ArrayRef;
                RecordBatch::try_new(schema.clone(), vec![ts, flag, price]).unwrap()
            })
        })
        .collect();
    let sql = sql_mr(
        "PARTITION BY flag ",
        "flag, total",
        "SUM(A.price) AS total",
        "A+",
        "A AS SUM(A.price) IS NOT NULL",
    );
    let (ctx, _) = ctx_for(false, &batches, &["flag", "ts"], 512 * 1024)?;
    let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
    let rows = collect(plan.clone(), ctx.task_ctx()).await?;
    let mut got: Vec<(i64, f64)> = rows
        .iter()
        .flat_map(|b| {
            let f = b.column(0).as_primitive::<Int64Type>();
            let t = b.column(1).as_primitive::<Float64Type>();
            (0..b.num_rows()).map(move |i| (f.value(i), t.value(i)))
        })
        .collect();
    got.sort_by_key(|&(k, _)| k);
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].0, 0);
    assert!(got[0].1.is_nan(), "expected NaN, got {}", got[0].1);
    assert_eq!(got[1], (1, 65_536.0));
    assert!(metrics(&plan).2 > 2);
    let m = find_mr(&plan).metrics().unwrap();
    assert_eq!(
        m.sum_by_name("output.winning_register_values")
            .unwrap()
            .as_usize(),
        1
    );
    Ok(())
}

#[tokio::test]
async fn short_open_tail_waits_before_evaluating_fallible_define() -> Result<()> {
    let sql = "WITH input AS (SELECT ts, v / flag AS x FROM t)
        SELECT cnt FROM input MATCH_RECOGNIZE (
        ORDER BY ts MEASURES COUNT(*) AS cnt ONE ROW PER MATCH
        PATTERN (A{2,}) DEFINE A AS ABS(MIN(A.x)) > 0)";
    // The first row would overflow ABS. Demand the second batch first,
    // since one row cannot complete this match.
    for (flag, expected) in [(0, "Divide by zero"), (1, "overflow on abs")] {
        let bs = mk3([(i64::MIN, 1), (1, flag)], 1)?;
        let err = run(&bs, &["ts"], sql, 0, false).await.unwrap_err();
        assert!(
            err.to_string().contains(expected),
            "expected {expected}, got {err}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn stateful_lane_releases_accepted_prefix_and_retries_failed_rows() -> Result<()> {
    let sql = sql_mr(
        "",
        "cnt, width, f, l",
        "COUNT(*) AS cnt, MAX(A.v) - MIN(A.v) AS width, FIRST(A.ts) AS f, LAST(A.ts) AS l",
        "A{4,}",
        RANGE_DEF,
    );
    let bs = mk3((0..131_072).map(|i| (i % 41, 0)), 256)?;
    let (rows, (_, replayed, advances)) =
        run(&bs, &["ts"], &sql, 512 * 1024, false).await?;
    assert_eq!(rows, [[131_072, 40, 0, 131_071]]);
    assert_eq!(replayed, 0);
    assert!(advances > 0);
    assert_eq!(
        poll_once_and_cancel(&bs, &["ts"], &sql, 512 * 1024).await?,
        0
    );

    // The first attempt fails before four rows. Retry at 39, then reuse the
    // failed extension at 80 as the first row of the next accepted run.
    for ch in [1, 3, 10] {
        let values = [0, 39, 40, 41, 79, 80, 119, 119, 119, 119];
        let bs = mk3(values.map(|v| (v, 0)), ch)?;
        let (rows, _) = run(&bs, &["ts"], &sql, 0, false).await?;
        assert_eq!(rows, [[4, 40, 1, 4], [5, 39, 5, 9]], "batch size {ch}");
    }

    // B fails on the first row of a batch. Retry the preceding A, then
    // start the next match at the failed B. The last A has no partner.
    let pairs = sql_mr(
        "",
        "cnt, nb, f, l",
        "COUNT(*) AS cnt, COUNT(B.*) AS nb, FIRST(A.ts) AS f, LAST(B.ts) AS l",
        "(A B)+",
        &format!("{RANGE_DEF}, B AS flag = 0"),
    );
    let bs = mk3((0..131_072).map(|i| (i % 41, i64::from(i == 65_535))), 255)?;
    let (rows, (_, replayed, _)) = run(&bs, &["ts"], &pairs, 512 * 1024, false).await?;
    assert_eq!(
        rows,
        [
            [65_534, 32_767, 0, 65_533],
            [65_536, 32_768, 65_535, 131_070]
        ]
    );
    // At most the unfinished half of a pair crosses each batch boundary.
    assert!(replayed <= bs.len(), "replayed {replayed} rows");
    Ok(())
}

#[tokio::test]
async fn bounded_memory_and_zero_replay_on_static_lane_patterns() -> Result<()> {
    const N: usize = 512 * 256;
    const POOL: usize = 512 * 1024;
    let m3 = "MATCH_NUMBER() AS mn, COUNT(*) AS ca, COUNT(A.*) AS cb";
    let m4 = "MATCH_NUMBER() AS mn, COUNT(*) AS ca, COUNT(A.*) AS cb, COUNT(B.*) AS cc";
    let d_ab = "A AS v = 1, B AS v = 2";
    let ab = sql_mr("", "mn, ca, cb", m3, "A+ B", d_ab);
    let ov = sql_mr("", "mn, ca, cb", m3, "A+ B", "A AS v >= 1, B AS v = 2");
    let anc = sql_mr("", "mn, ca, cb", m3, "^ (A+ B | A)", d_ab);
    let imp = sql_mr(
        "",
        "mn, ca, cb, cc",
        m4,
        "A+ B+ C",
        "A AS v >= 50, B AS v >= 100 AND v <= 250, C AS v >= 180 AND flag = 1",
    );
    let abs = mk3((0..N).map(|_| (1, 0)), 256)?;
    let late = mk3((0..N).map(|i| (1 + i64::from(i + 1 == N), 0)), 256)?;
    let per = mk3(
        (0..N).map(|i| (1 + i64::from((i + 1) % 32768 == 0), 0)),
        256,
    )?;
    let ov_bs = mk3(
        (0..N).map(|i| (if i == 1 { 2 } else { i64::from(i + 1 != N) }, 0)),
        256,
    )?;
    let anc_bs = mk3((0..N).map(|i| (i64::from(i + 1 != N), 0)), 256)?;
    let imp_bs = mk3(
        (0..N).map(|i| {
            let e = i + 1 == N;
            (
                if e {
                    200
                } else {
                    75 + 75 * i64::from(i % 2 == 0)
                },
                i64::from(e),
            )
        }),
        256,
    )?;
    let mut tr = Vec::new();
    for (lbl, sql, bs) in [
        ("disjoint_absent", &ab, &abs),
        ("disjoint_late", &ab, &late),
        ("disjoint_periodic", &ab, &per),
        ("overlap_post_accept", &ov, &ov_bs),
        ("mandatory_start_anchor", &anc, &anc_bs),
        ("adjacent_implies", &imp, &imp_bs),
    ] {
        let (rows, m) = run(bs, &["ts"], sql, POOL, false).await?;
        tr.push(format!("{lbl} => rows={rows:?} {}", replay_tag(m)));
    }
    let oom = err_tag(&run(&abs, &["ts"], &ab, POOL, true).await);
    let res = poll_once_and_cancel(&abs, &["ts"], &ab, POOL).await?;
    tr.push(format!("disabled_control => err={oom}"));
    tr.push(format!("early_cancel => post_reserved={res}"));
    assert_eq!(
        tr.join("\n"),
        "\
disjoint_absent => rows=[] replay=0/0 floor=>0
disjoint_late => rows=[[1, 131072, 131071]] replay=0/0 floor=>0
disjoint_periodic => rows=[[1, 32768, 32767], [2, 32768, 32767], [3, 32768, 32767], [4, 32768, 32767]] replay=0/0 floor=>0
overlap_post_accept => rows=[[1, 2, 1]] replay=0/0 floor=>0
mandatory_start_anchor => rows=[[1, 1, 1]] replay=0/0 floor=>0
adjacent_implies => rows=[[1, 131072, 131070, 1]] replay=0/0 floor=>0
disabled_control => err=ResourcesExhausted
early_cancel => post_reserved=0"
    );
    Ok(())
}

#[tokio::test]
async fn open_key_compaction_admission_and_layout_gates() -> Result<()> {
    {
        let probe = LargeAllocGuard::start();
        let buf = std::hint::black_box(Vec::<u8>::with_capacity(2 << 20));
        assert!(probe.count() >= 1);
        drop(buf);
    }
    let mk_sv = |rs: &[(&str, i64, i64)], pad: Option<&str>| -> Result<RecordBatch> {
        let ks = flat_sv(&rs.iter().map(|r| r.0).collect::<Vec<_>>(), pad);
        let ts = i64s(rs.iter().map(|r| r.1));
        let vs = i64s(rs.iter().map(|r| r.2));
        Ok(RecordBatch::try_from_iter([
            ("ks", ks),
            ("ts", ts),
            ("v", vs),
        ])?)
    };
    let d_ab = "A AS v = 1, B AS v = 2";
    let base_sql = sql_mr(
        "PARTITION BY ks ",
        "mn, cnt",
        "MATCH_NUMBER() AS mn, COUNT(*) AS cnt",
        "A+ B",
        d_ab,
    );
    let ord_sql = format!("{base_sql} ORDER BY cnt, mn");
    let key_sql = sql_mr(
        "PARTITION BY s ",
        "cnt",
        "COUNT(*) AS cnt",
        "A+ C",
        "A AS v = 1, C AS v = 2",
    );
    let gated_sql = sql_mr("PARTITION BY k ", "cnt", "COUNT(*) AS cnt", "A+ B", d_ab);
    let mut tr = Vec::new();

    // Small-slice tight pool (>16 MiB flat Utf8View buffers in 2 MiB) vs disabled OOM.
    let (pad, key) = ("Z".repeat(256 * 1024), "compact-flat-key-29-bytes!!!!");
    let big: Vec<_> = (0..64usize)
        .map(|b| {
            let r: Vec<_> = (b * 32..(b + 1) * 32)
                .map(|i| (key, i as i64, 1 + i64::from(i + 1 == 2048)))
                .collect();
            mk_sv(&r, Some(&pad))
        })
        .collect::<Result<_>>()?;
    let (rows, m) = run(&big, &["ks", "ts"], &base_sql, 2 << 20, false).await?;
    let oom = err_tag(&run(&big, &["ks", "ts"], &base_sql, 2 << 20, true).await);
    tr.push(format!(
        "small_slice@2mib => rows={rows:?} {} off={oom}",
        replay_tag(m)
    ));

    let mut mix_rows = Vec::new();
    let p2: &[i64] = &[1, 1, 1, 1, 1, 1, 1, 2, 1, 2];
    for (k, vs) in [("p1", &[1, 2][..]), ("p2", p2), ("p3", &[1, 2])] {
        mix_rows.extend(vs.iter().enumerate().map(|(i, &v)| (k, i as i64, v)));
    }
    let mix: Vec<_> = mix_rows
        .chunks(4)
        .map(|c| mk_sv(c, None))
        .collect::<Result<_>>()?;
    for (lbl, sort) in [("multi_sorted", &["ks", "ts"][..]), ("multi_unsorted", &[])] {
        let (rows, m) = run(&mix, sort, &ord_sql, 0, false).await?;
        tr.push(format!("{lbl} => rows={rows:?} replay={}/{}", m.0, m.1));
    }

    // 4 MiB key pre-admission (6 MiB deny / 14 MiB pass) + NULL compact keys at 6 MiB.
    let wk = "K".repeat(4 << 20);
    let wide_bs = mk_1row(
        "s",
        8,
        &(Arc::new(StringArray::from(vec![wk.as_str()])) as ArrayRef),
    )?;
    let (den, _, la, res) =
        run_guarded(&wide_bs, &["s", "ts"], &key_sql, 6 << 20).await?;
    tr.push(format!(
        "key_4mib@6mib => err={} large_allocs={la} post_reserved={res}",
        err_tag(&den)
    ));
    let (rows, m) = run(&wide_bs, &["s", "ts"], &key_sql, 14 << 20, false).await?;
    tr.push(format!("key_4mib@14mib => rows={rows:?} {}", replay_tag(m)));
    for (lbl, arr) in [
        ("null_utf8view_4mib@6mib", null_view_4mib('N')?),
        ("null_utf8_4mib@6mib", null_utf8_4mib('N')?),
    ] {
        let (out, m, la, res) =
            run_guarded(&mk_1row("s", 8, &arr)?, &["s", "ts"], &key_sql, 6 << 20).await?;
        let r = rows_i64(&out?);
        tr.push(format!(
            "{lbl} => rows={r:?} {} large_allocs={la} post_reserved={res}",
            replay_tag(m)
        ));
    }

    // 1,024 flat Utf8View partition keys under 449,000 B pool deny before fill (low live heap)
    // and succeed cleanly under 12 MiB with additional_live_heap <= fill_grant.
    let (wide_keys_bs, wide_key_names) = wide_flat_sv_batches(1024, 8)?;
    let mut wide_sort: Vec<&str> = wide_key_names.iter().map(String::as_str).collect();
    wide_sort.push("ts");
    let wide_key_sql = sql_mr(
        &format!("PARTITION BY {} ", wide_key_names.join(", ")),
        "cnt",
        "COUNT(*) AS cnt",
        "^ A+ C",
        "A AS v = 1, C AS v = 2",
    );
    let (w_den, _, w_peak_deny, _, _, w_denied_req, w_res) =
        run_spied(&wide_keys_bs, &wide_sort, &wide_key_sql, 449_000, 500_000).await?;
    let (w_ok, w_m, w_peak_ok, w_fill_delta, w_grant, _, w_ok_res) =
        run_spied(&wide_keys_bs, &wide_sort, &wide_key_sql, 12 << 20, 500_000).await?;
    let w_rows = rows_i64(&w_ok?);
    assert!(
        w_denied_req >= 500_000 && w_peak_deny + 250_000 < w_peak_ok,
        "1024 flat keys should deny before fill: denied_req={w_denied_req} deny_peak={w_peak_deny} ok_peak={w_peak_ok}"
    );
    assert!(
        w_grant >= 500_000 && w_fill_delta <= w_grant,
        "1024 flat key fill heap delta must stay within fill grant: fill_delta={w_fill_delta} fill_grant={w_grant}"
    );
    tr.push(format!(
        "wide_keys_1024@449k => err={} pre_fill_denied={} post_reserved={w_res}",
        err_tag(&w_den),
        w_denied_req >= 500_000 && w_peak_deny + 250_000 < w_peak_ok
    ));
    tr.push(format!(
        "wide_keys_1024@12mib => rows={w_rows:?} fill_within_grant={} {} post_reserved={w_ok_res}",
        w_fill_delta <= w_grant,
        replay_tag(w_m)
    ));

    // Nested & non-flat partition keys stay gated onto the buffered path with exact parity.
    for (lbl, arr) in non_flat_arrays()? {
        let bs = mk_1row("k", 4, &arr)?;
        let (on, m) = run(&bs, &["k", "ts"], &gated_sql, 0, false).await?;
        let (off, _) = run(&bs, &["k", "ts"], &gated_sql, 0, true).await?;
        let path = if m.0 > 0 { "buffered" } else { "pruned" };
        tr.push(format!(
            "gate/{lbl} => rows={on:?} parity={} path={path}",
            on == off
        ));
    }
    assert_eq!(
        tr.join("\n"),
        "\
small_slice@2mib => rows=[[1, 2048]] replay=0/0 floor=>0 off=ResourcesExhausted
multi_sorted => rows=[[1, 2], [1, 2], [2, 2], [1, 8]] replay=0/0
multi_unsorted => rows=[[1, 2], [1, 2], [2, 2], [1, 8]] replay=0/0
key_4mib@6mib => err=ResourcesExhausted large_allocs=0 post_reserved=0
key_4mib@14mib => rows=[[8]] replay=0/0 floor=>0
null_utf8view_4mib@6mib => rows=[[8]] replay=0/0 floor=>0 large_allocs=0 post_reserved=0
null_utf8_4mib@6mib => rows=[[8]] replay=0/0 floor=>0 large_allocs=0 post_reserved=0
wide_keys_1024@449k => err=ResourcesExhausted pre_fill_denied=true post_reserved=0
wide_keys_1024@12mib => rows=[[8]] fill_within_grant=true replay=0/0 floor=>0 post_reserved=0
gate/List => rows=[[4]] parity=true path=buffered
gate/Struct->Struct->Null => rows=[[4]] parity=true path=buffered"
    );
    Ok(())
}

#[tokio::test]
async fn negative_controls_cached_freeze_and_open_head_zero_replay() -> Result<()> {
    let v0 = |vs: &[i64]| vs.iter().map(|&v| (v, 0)).collect::<Vec<_>>();
    let m_sc = "FIRST(ts) AS f, COUNT(*) AS ca, COUNT(A.*) AS cb";
    let fc = |p, d| sql_mr("", "f, cnt", "FIRST(ts) AS f, COUNT(*) AS cnt", p, d);
    let ov_alt = fc(
        "A B+ C | A | B D",
        "A AS (v%2)=1, B AS ((v/2)%2)=1, C AS ((v/4)%2)=1, D AS ((v/8)%2)=1",
    );
    let cnt_q = |op| {
        sql_mr(
            "",
            "f, ca, cb",
            m_sc,
            "A+ B",
            &format!("A AS v = 1, B AS flag = 1 AND COUNT(A.ts) {op} 2"),
        )
    };
    let mut tr = Vec::new();
    for (lbl, rs, ch, sql) in [
        (
            "count_le_2",
            vec![(1, 0), (1, 0), (1, 0), (2, 1)],
            2,
            cnt_q("<="),
        ),
        (
            "count_ge_2",
            vec![(1, 0), (1, 0), (1, 0), (2, 1)],
            2,
            cnt_q(">="),
        ),
        (
            "nested_rep",
            v0(&[1, 2, 2, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4]),
            3,
            fc(
                "A+ ((B B)+ C)",
                "A AS v=1 OR v=3, B AS v=2 OR v=3, C AS v=4",
            ),
        ),
        ("overlap_alt_1", v0(&[1, 2, 2, 8]), 2, ov_alt.clone()),
        ("overlap_alt_2", v0(&[1, 2, 3, 8]), 2, ov_alt.clone()),
        ("overlap_alt_3", v0(&[1, 3, 2, 8]), 2, ov_alt),
        (
            "bounded_rep",
            v0(&[2, 3, 2, 3, 2, 2, 2, 2, 2, 3, 2, 3, 4]),
            2,
            fc(
                "(BIG_O | (MID_O+ SMALL_O)){2,3} VIP_O",
                "BIG_O AS v=1, MID_O AS v=2, SMALL_O AS v=3, VIP_O AS v=4",
            ),
        ),
    ] {
        let bs = mk3(rs, ch)?;
        let (on, _) = run(&bs, &["ts"], &sql, 0, false).await?;
        let (off, _) = run(&bs, &["ts"], &sql, 0, true).await?;
        tr.push(format!("{lbl} => rows={on:?} parity={}", on == off));
    }

    // Cached physical plan freezes `disable_replay_free_advance` against opposing TaskContext.
    let fbs = mk3((0..256).map(|_| (1, 0)), 16)?;
    let fs = sql_mr(
        "",
        "cnt",
        "COUNT(*) AS cnt",
        "A+ B",
        "A AS v = 1, B AS v = 2",
    );
    for plan_off in [false, true] {
        let plan = ctx_for(plan_off, &fbs, &["ts"], 0)?
            .0
            .sql(&fs)
            .await?
            .create_physical_plan()
            .await?;
        let out = collect(
            plan.clone(),
            ctx_for(!plan_off, &fbs, &["ts"], 0)?.0.task_ctx(),
        )
        .await?;
        let m = metrics(&plan);
        let mode = if m.0 > 0 { "buffered" } else { "pruned" };
        let fl = if m.2 > 0 { ">0" } else { "0" };
        let nr: usize = out.iter().map(RecordBatch::num_rows).sum();
        tr.push(format!(
            "freeze/off={plan_off} => rows={nr} mode={mode} re_prepared={} floor={fl}",
            m.1
        ));
    }

    // Direct open-head controls + short-tail zero-replay matrix.
    let m2 = "MATCH_NUMBER() AS mn, COUNT(*) AS cnt";
    let sql_dj = sql_mr("", "mn, cnt", m2, "A+ B", "A AS v = 1, B AS v = 2");
    let sql_lim = format!("{sql_dj} LIMIT 10");
    let sql_amb = sql_mr("", "mn, cnt", m2, "A+ B", "A AS v >= 1, B AS v = 2");

    let b8 = mk3((0..1024).map(|i| (1 + i64::from((i + 1) % 4 == 0), 0)), 64)?;
    let b7 = mk3(
        (0..4096).map(|i| (1 + i64::from(i < 1000 && (i + 1) % 100 == 0), 0)),
        256,
    )?;
    let amb = mk3(
        (0..1024).map(|i| (if i == 150 || i == 700 { 2 } else { 1 }, 0)),
        64,
    )?;
    let alt = mk3((0..128).map(|i| (1 + (i % 2) as i64, 0)), 1)?;
    for (lbl, bs, sql, cap) in [
        ("in_batch_boundary", &b8, &sql_dj, 256 * 1024),
        ("split_limit_10", &b7, &sql_lim, 256 * 1024),
        ("ambiguous_ab", &amb, &sql_amb, 256 * 1024),
        ("short_tail_128x1", &alt, &sql_dj, 256 * 1024),
    ] {
        let (on_bs, m_on, (specialized, generic)) =
            run_raw_with_routes(bs, &["ts"], sql, cap, false, None).await?;
        let on = rows_i64(&on_bs);
        let (off, m_off) = run(bs, &["ts"], sql, 0, true).await?;
        let detail = match lbl {
            "in_batch_boundary" => {
                // Static execution registers `route.scan.{specialized,generic}`
                // (stateful-only `route.scan.{direct_linear,continuous}` stay
                // unregistered); DirectLinear vs LaneRunner is verified in
                // `candidates` unit tests.
                format!("matches={} scan={specialized}/{generic}", on.len())
            }
            "ambiguous_ab" => format!("rows={on:?}"),
            "short_tail_128x1" => {
                format!("matches={} off_re_prepared={}", on.len(), m_off.1)
            }
            _ => format!("matches={}", on.len()),
        };
        tr.push(format!(
            "{lbl} => {detail} parity={} {}",
            on == off,
            replay_tag(m_on)
        ));
    }

    assert_eq!(
        tr.join("\n"),
        "\
count_le_2 => rows=[[1, 3, 2]] parity=true
count_ge_2 => rows=[[0, 4, 3]] parity=true
nested_rep => rows=[[3, 14]] parity=true
overlap_alt_1 => rows=[[0, 1], [2, 2]] parity=true
overlap_alt_2 => rows=[[0, 1], [2, 1]] parity=true
overlap_alt_3 => rows=[[0, 1], [1, 1], [2, 2]] parity=true
bounded_rep => rows=[[2, 11]] parity=true
freeze/off=false => rows=0 mode=pruned re_prepared=0 floor=>0
freeze/off=true => rows=0 mode=buffered re_prepared=2176 floor=0
in_batch_boundary => matches=256 scan=256/0 parity=true replay=0/0 floor=0
split_limit_10 => matches=10 parity=true replay=0/0 floor=>0
ambiguous_ab => rows=[[1, 701]] parity=true replay=0/0 floor=>0
short_tail_128x1 => matches=64 off_re_prepared=64 parity=true replay=0/0 floor=>0"
    );
    Ok(())
}

async fn bounded_parity_line(
    lbl: &str,
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
    oom: bool,
) -> Result<(Vec<RecordBatch>, String)> {
    let (got, m) = run_raw(bs, sort, sql, cap, false).await?;
    let (exp, _) = run_raw(bs, sort, sql, 0, true).await?;
    let par = fmt_batches(&got) == fmt_batches(&exp);
    let dis = if oom {
        format!(
            " disabled={}",
            err_tag(&run_raw(bs, sort, sql, cap, true).await)
        )
    } else {
        String::new()
    };
    Ok((got, format!("{lbl} => parity={par} {}{dis}", replay_tag(m))))
}

#[tokio::test]
async fn pinned_rows_passthrough_edges_defaults_and_incumbent_gc() -> Result<()> {
    // 64 batches x 256 KiB flat Utf8View buffers (>16 MiB) fit in 2 MiB; disabled OOMs.
    let (pad, key) = ("Z".repeat(256 * 1024), "projected-flat-key-28-bytes!");
    let sc = Arc::new(Schema::new(vec![
        Field::new("ks", DataType::Utf8View, false),
        Field::new("ps", DataType::Utf8View, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("tag", DataType::Int64, false),
        Field::new("val", DataType::Int64, true),
    ]));
    let mk = |f: &dyn Fn(usize) -> (&'static str, i64, Option<i64>)| -> Result<Vec<RecordBatch>> {
        (0..64usize)
            .map(|b| {
                let r: Vec<_> = (b * 32..(b + 1) * 32).map(|i| (i, f(i))).collect();
                let ps: Vec<_> = r.iter().map(|x| x.1.0).collect();
                let val: ArrayRef = Arc::new(Int64Array::from_iter(r.iter().map(|x| x.1.2)));
                Ok(RecordBatch::try_new(
                    sc.clone(),
                    vec![
                        flat_sv(&[key; 32], Some(&pad)),
                        flat_sv(&ps, Some(&pad)),
                        i64s(r.iter().map(|x| x.0 as i64)),
                        i64s(r.iter().map(|x| x.1.1)),
                        val,
                    ],
                )?)
            })
            .collect()
    };

    // 3 matches across evicted batches: B absent (-7), B=NULL (NULL), B=-7 (-7).
    let bs = mk(&|i| match i {
        0 => ("m1-start-payload-inline-24!!", 1, Some(10)),
        638 => ("m1-a-last", 1, None),
        639 => ("m1-end-payload-long-24-byte!", 3, Some(30)),
        640 => ("m2-start-payload-inline-24!!", 1, Some(20)),
        1278 => ("m2-b-null", 2, None),
        1279 => ("m2-end", 3, Some(40)),
        1280 => ("m3-start-payload-inline-24!!", 1, Some(30)),
        2046 => ("m3-b-neg7", 2, Some(-7)),
        2047 => ("m3-end-payload-long-24-byte!", 3, Some(50)),
        _ => ("mid", 1, Some(i as i64)),
    })?;
    let msr = "FIRST(A.val) AS fa, LAST(A.val) AS la, FIRST(val) AS f0, LAST(val) AS l0, \
               PREV(FIRST(B.val), 0, -7) AS fd, FIRST(ps) AS fp, LAST(ps) AS lp, \
               MATCH_NUMBER() AS mn, COUNT(*) AS cnt";
    let sql = sql_mr(
        "PARTITION BY ks ",
        "ks,fa,la,f0,l0,fd,fp,lp,mn,cnt",
        msr,
        "A+ B? C",
        "A AS tag=1, B AS tag=2, C AS tag=3",
    );
    let mut tr = Vec::new();
    let (got, line) = bounded_parity_line(
        "edges_and_defaults",
        &bs,
        &["ks", "ts"],
        &sql,
        2 << 20,
        true,
    )
    .await?;
    let fd: Vec<_> = got
        .iter()
        .flat_map(|b| b.column(5).as_primitive::<Int64Type>().iter())
        .map(|v| v.map_or_else(|| "NULL".into(), |n| n.to_string()))
        .collect();
    tr.push(format!("{line} fd=[{}]", fd.join(", ")));
    let cancel_res = poll_once_and_cancel(&bs, &["ks", "ts"], &sql, 2 << 20).await?;
    tr.push(format!("edges_cancel => post_reserved={cancel_res}"));

    let im = "FIRST(val) AS f0, LAST(val) AS l0, FIRST(ps) AS fp, LAST(ps) AS lp, COUNT(*) AS cnt";
    let isql = sql_mr(
        "PARTITION BY ks ",
        "ks,f0,l0,fp,lp,cnt",
        im,
        "^ (A+ C | A)",
        "A AS tag=1, C AS tag=3",
    );
    for (lbl, has_c) in [("incumbent_wins", false), ("incumbent_gc", true)] {
        let ibs = mk(&|i| {
            let p = if i == 0 {
                "inc-start-long-payload-24!!"
            } else {
                "later-payload-long-24-byte!"
            };
            (p, if has_c && i == 2047 { 3 } else { 1 }, Some(i as i64))
        })?;
        tr.push(
            bounded_parity_line(lbl, &ibs, &["ks", "ts"], &isql, 2 << 20, false)
                .await?
                .1,
        );
    }

    let tail_bs = mk(&|i| {
        (
            "tail",
            if i < 16 && i % 4 == 3 { 3 } else { 1 },
            Some(i as i64),
        )
    })?;
    let tail_sql = sql_mr(
        "PARTITION BY ks ",
        "ks,f0,l0,cnt",
        "FIRST(ts) AS f0, LAST(ts) AS l0, COUNT(*) AS cnt",
        "A+ C",
        "A AS tag=1, C AS tag=3",
    );
    tr.push(
        bounded_parity_line(
            "early_flush_tail",
            &tail_bs,
            &["ks", "ts"],
            &tail_sql,
            2 << 20,
            true,
        )
        .await?
        .1,
    );

    assert_eq!(
        tr.join("\n"),
        "\
edges_and_defaults => parity=true replay=0/0 floor=>0 disabled=ResourcesExhausted fd=[-7, NULL, -7]
edges_cancel => post_reserved=0
incumbent_wins => parity=true replay=0/0 floor=>0
incumbent_gc => parity=true replay=0/0 floor=>0
early_flush_tail => parity=true replay=0/0 floor=>0 disabled=ResourcesExhausted"
    );
    Ok(())
}

#[tokio::test]
async fn direct_slice_agg_folding_and_error_timing() -> Result<()> {
    const N: usize = 256 * 256;
    const BIG_DEC: i128 = 90_000_000_000_000_000_000_000_000_000_000_000_000;
    let bs: Vec<_> = (0..256usize)
        .map(|b| {
            let r = b * 256..(b + 1) * 256;
            let i32c = Int32Array::from_iter(
                r.clone()
                    .map(|i| (i % 5 != 0).then_some((i % 97) as i32 - 40)),
            );
            let i64c = Int64Array::from_iter(
                r.clone()
                    .map(|i| (i % 7 != 0).then_some((i as i64 % 1000) - 500)),
            );
            let f64c = Float64Array::from_iter(
                r.clone()
                    .map(|i| (i % 3 != 0).then_some((i % 41) as f64 * 0.25)),
            );
            let dec = Decimal128Array::from_iter(r.clone().map(|i| match i {
                0 | 20000 => Some(BIG_DEC),
                65534 => Some(-BIG_DEC),
                _ => None,
            }))
            .with_precision_and_scale(38, 0)?;
            Ok(RecordBatch::try_from_iter([
                ("ts", i64s(r.clone().map(|i| i as i64))),
                ("v", i64s(r.map(|i| 1 + i64::from(i + 1 == N)))),
                ("i32c", Arc::new(i32c) as ArrayRef),
                ("i64c", Arc::new(i64c)),
                ("f64c", Arc::new(f64c)),
                ("dec", Arc::new(dec)),
            ])?)
        })
        .collect::<Result<_>>()?;
    let msr = "SUM(A.i32c) AS s32, AVG(A.i32c) AS a32, MIN(A.i32c) AS mn32, MAX(A.i32c) AS mx32, \
               COUNT(A.i32c) AS c32, SUM(i64c) AS s64, AVG(i64c) AS a64, MIN(i64c) AS mn64, \
               MAX(i64c) AS mx64, COUNT(i64c) AS c64, SUM(A.f64c) AS sf, AVG(A.f64c) AS af, \
               MIN(A.f64c) AS mnf, MAX(A.f64c) AS mxf, COUNT(A.f64c) AS cf, \
               SUM(A.dec) AS sd, MIN(A.dec) AS mnd, MAX(A.dec) AS mxd, COUNT(A.dec) AS cd";
    let sql = sql_mr(
        "",
        "s32,a32,mn32,mx32,c32,s64,a64,mn64,mx64,c64,sf,af,mnf,mxf,cf,sd,mnd,mxd,cd",
        msr,
        "A+ B",
        "A AS v = 1, B AS v = 2",
    );
    let mut tr = Vec::new();
    let (got, line) = bounded_parity_line(
        "slice_aggs_and_dec128",
        &bs,
        &["ts"],
        &sql,
        768 * 1024,
        true,
    )
    .await?;
    let sd_ok = got[0].column(15).as_primitive::<Decimal128Type>().value(0) == BIG_DEC;
    tr.push(format!("{line} dec_wrap_ok={sd_ok}"));

    // Float64 NaN/+Inf/-Inf + `^ (A B)+ C` folding across physically evicted 4 MiB payload (1 MiB pool).
    let fv = [
        Some(1.5),
        Some(f64::INFINITY),
        None,
        Some(f64::NEG_INFINITY),
        Some(f64::NAN),
        Some(2.0),
    ];
    let pad_b = vec![0xABu8; 256 * 1024];
    let cyc_bs: Vec<_> = (0..16usize)
        .map(|b| {
            let r = b * 4..(b + 1) * 4;
            let xs: ArrayRef =
                Arc::new(Float64Array::from_iter(r.clone().map(|i| fv[i % fv.len()])));
            let pad: ArrayRef = Arc::new(BinaryArray::from_iter_values(
                (0..4).map(|i| if i == 2 { pad_b.as_slice() } else { b"" }),
            ));
            Ok(RecordBatch::try_from_iter([
                ("ts", i64s(r.clone().map(|i| i as i64))),
                (
                    "v",
                    i64s(
                        r.clone()
                            .map(|i| if i == 62 { 3 } else { 1 + (i as i64 % 2) }),
                    ),
                ),
                ("x", xs),
                ("n", i64s(r.map(|i| i as i64))),
                ("pad", pad),
            ])?)
        })
        .collect::<Result<_>>()?;
    let cyc_sql = sql_mr(
        "",
        "sx,ax,mnx,mxx,sa,sb,pl",
        "SUM(x) AS sx, AVG(x) AS ax, MIN(x) AS mnx, MAX(x) AS mxx, SUM(A.n) AS sa, SUM(B.n) AS sb, OCTET_LENGTH(LAST(C.pad)) AS pl",
        "^ (A B)+ C",
        "A AS v=1, B AS v=2, C AS v=3",
    );
    let (cg, cm) = run_raw(&cyc_bs, &["ts"], &cyc_sql, 1 << 20, false).await?;
    let cyc_oom = err_tag(&run_raw(&cyc_bs, &["ts"], &cyc_sql, 1 << 20, true).await);
    let (ce, _) = run_raw(&cyc_bs, &["ts"], &cyc_sql, 0, true).await?;
    let f64_at = |b: &[RecordBatch], c: usize| {
        b[0].column(c).as_primitive::<Float64Type>().value(0)
    };
    let i64_at =
        |b: &[RecordBatch], c: usize| b[0].column(c).as_primitive::<Int64Type>().value(0);
    let ftag = |v: f64| {
        if v.is_nan() {
            "NaN"
        } else if v.to_bits() == f64::NEG_INFINITY.to_bits() {
            "-inf"
        } else {
            "other"
        }
    };
    let bits_eq = (0..4).all(|c| f64_at(&cg, c).to_bits() == f64_at(&ce, c).to_bits());
    let (nw_g, nw_e) = (
        cg.iter().map(RecordBatch::num_rows).sum::<usize>(),
        ce.iter().map(RecordBatch::num_rows).sum::<usize>(),
    );
    let pl = cg[0].column(6).as_primitive::<Int32Type>().value(0);
    tr.push(format!(
        "f64_nan_inf_evict => winners={nw_g}/{nw_e} {} disabled={cyc_oom} sa={}/{} sb={}/{} pl={pl} f64=({},{},{},{}) bits_eq={bits_eq}",
        replay_tag(cm), i64_at(&cg, 4), i64_at(&ce, 4), i64_at(&cg, 5), i64_at(&ce, 5),
        ftag(f64_at(&cg, 0)), ftag(f64_at(&cg, 1)), ftag(f64_at(&cg, 2)), ftag(f64_at(&cg, 3)),
    ));

    // Deferred Decimal128 AVG finalization error timing: 13-digit payload in Decimal128(10,0).
    let dsql = sql_mr("", "ad", "AVG(A.d) AS ad", "A+ B", "A AS v = 1, B AS v = 2");
    for (lbl, matches) in [("dec_avg_rejected", false), ("dec_avg_winner", true)] {
        let dbs: Vec<_> = (0..16usize)
            .map(|b| {
                let r = b * 16..(b + 1) * 16;
                let d: ArrayRef = Arc::new(
                    Decimal128Array::from(vec![Some(2_000_000_000_000_i128); 16])
                        .with_precision_and_scale(10, 0)?,
                );
                Ok(RecordBatch::try_from_iter([
                    ("ts", i64s(r.clone().map(|i| i as i64))),
                    ("v", i64s(r.map(|i| 1 + i64::from(matches && i == 255)))),
                    ("d", d),
                ])?)
            })
            .collect::<Result<_>>()?;
        let (en, di) = (
            run_raw(&dbs, &["ts"], &dsql, 0, false).await,
            run_raw(&dbs, &["ts"], &dsql, 0, true).await,
        );
        if matches {
            let needle = "Arithmetic Overflow in AvgAccumulator";
            tr.push(format!(
                "{lbl} => on_overflow={} off_overflow={}",
                en.unwrap_err().to_string().contains(needle),
                di.unwrap_err().to_string().contains(needle)
            ));
        } else {
            let ((re, dm), (rd, _)) = (en?, di?);
            let (ne, nd) = (
                re.iter().map(RecordBatch::num_rows).sum::<usize>(),
                rd.iter().map(RecordBatch::num_rows).sum::<usize>(),
            );
            tr.push(format!("{lbl} => rows={ne}/{nd} {}", replay_tag(dm)));
        }
    }

    assert_eq!(
        tr.join("\n"),
        "\
slice_aggs_and_dec128 => parity=true replay=0/0 floor=>0 disabled=ResourcesExhausted dec_wrap_ok=true
f64_nan_inf_evict => winners=1/1 replay=0/0 floor=>0 disabled=ResourcesExhausted sa=930/930 sb=961/961 pl=262144 f64=(NaN,NaN,-inf,NaN) bits_eq=true
dec_avg_rejected => rows=0/0 replay=0/0 floor=>0
dec_avg_winner => on_overflow=true off_overflow=true"
    );
    Ok(())
}

#[tokio::test]
async fn pinned_admission_wide_measures_and_negative_gates() -> Result<()> {
    let pin_sql = sql_mr(
        "",
        "fs, cnt",
        "FIRST(s) AS fs, COUNT(*) AS cnt",
        "^ A+ C",
        "A AS v = 1, C AS v = 2",
    );
    let mut tr = Vec::new();

    // 1. Pinned 4 MiB payload (10 MiB deny / 14 MiB pass) and NULL Utf8View (6 MiB).
    let big = "P".repeat(4 << 20);
    let pin_4m: Vec<_> = (0..12usize)
        .map(|b| {
            let r = b * 4..(b + 1) * 4;
            let s: ArrayRef = Arc::new(StringArray::from_iter_values(
                r.clone().map(|i| if i == 0 { big.as_str() } else { "x" }),
            ));
            Ok(RecordBatch::try_from_iter([
                ("s", s),
                ("ts", i64s(r.clone().map(|i| i as i64))),
                ("v", i64s(r.map(|i| if i == 47 { 2 } else { 1 }))),
            ])?)
        })
        .collect::<Result<_>>()?;
    let (den, _, la, res) = run_guarded(&pin_4m, &["ts"], &pin_sql, 10 << 20).await?;
    tr.push(format!(
        "pin_4mib@10mib => err={} large_allocs={la} post_reserved={res}",
        err_tag(&den)
    ));
    let (got, m) = run_raw(&pin_4m, &["ts"], &pin_sql, 14 << 20, false).await?;
    let nr: usize = got.iter().map(RecordBatch::num_rows).sum();
    let len = got[0].column(0).as_string::<i32>().value(0).len();
    let cnt = got[0].column(1).as_primitive::<Int64Type>().value(0);
    tr.push(format!(
        "pin_4mib@14mib => rows={nr} len={len} cnt={cnt} {}",
        replay_tag(m)
    ));

    let null_bs = mk_1row("s", 8, &null_view_4mib('P')?)?;
    let (out, m, la, res) = run_guarded(&null_bs, &["ts"], &pin_sql, 6 << 20).await?;
    let out = out?;
    let cnt = out[0].column(1).as_primitive::<Int64Type>().value(0);
    tr.push(format!(
        "pin_null_view@6mib => rows={} null={} cnt={cnt} {} large_allocs={la} post_reserved={res}",
        out.len(),
        out[0].column(0).is_null(0),
        replay_tag(m)
    ));

    // 2. 2,048 flat FIRST(A.k) measures under 770,000 B pool deny before fill
    //    (low live heap delta, reserved == 0) and succeed at 12 MiB within fill grant.
    let (wide_pin_bs, wide_pin_names) = wide_flat_sv_batches(2048, 8)?;
    let sel_cols = (0..wide_pin_names.len())
        .map(|i| format!("f{i}"))
        .chain(std::iter::once("cnt".to_string()))
        .collect::<Vec<_>>()
        .join(", ");
    let msr_cols = wide_pin_names
        .iter()
        .enumerate()
        .map(|(i, n)| format!("FIRST(A.{n}) AS f{i}"))
        .chain(std::iter::once("COUNT(*) AS cnt".to_string()))
        .collect::<Vec<_>>()
        .join(", ");
    let wide_pin_sql =
        sql_mr("", &sel_cols, &msr_cols, "^ A+ C", "A AS v = 1, C AS v = 2");
    let (wp_den, _, wp_peak_deny, _, _, wp_denied_req, wp_res) =
        run_spied(&wide_pin_bs, &["ts"], &wide_pin_sql, 770_000, 1_000_000).await?;
    let (wp_ok, wp_m, wp_peak_ok, wp_fill_delta, wp_grant, _, wp_ok_res) =
        run_spied(&wide_pin_bs, &["ts"], &wide_pin_sql, 12 << 20, 1_000_000).await?;
    let wp_out = wp_ok?;
    let wp_cnt = wp_out[0]
        .column(wide_pin_names.len())
        .as_primitive::<Int64Type>()
        .value(0);
    assert!(
        wp_denied_req >= 1_000_000 && wp_peak_deny + 500_000 < wp_peak_ok,
        "2048 flat FIRST measures should deny before fill: denied_req={wp_denied_req} deny_peak={wp_peak_deny} ok_peak={wp_peak_ok}"
    );
    assert!(
        wp_grant >= 1_000_000 && wp_fill_delta <= wp_grant,
        "2048 flat FIRST fill heap delta must stay within fill grant: fill_delta={wp_fill_delta} fill_grant={wp_grant}"
    );
    tr.push(format!(
        "wide_pin_2048@770k => err={} pre_fill_denied={} post_reserved={wp_res}",
        err_tag(&wp_den),
        wp_denied_req >= 1_000_000 && wp_peak_deny + 500_000 < wp_peak_ok
    ));
    tr.push(format!(
        "wide_pin_2048@12mib => cnt={wp_cnt} fill_within_grant={} {} post_reserved={wp_ok_res}",
        wp_fill_delta <= wp_grant,
        replay_tag(wp_m)
    ));

    // 3. Unsupported query gates + nested/non-flat pinned FIRST(A.s) negative controls.
    let it = Arc::new(Field::new("item", DataType::Int64, false));
    let lv_bs: Vec<_> = (0..8i64)
        .map(|b| {
            let lv: ArrayRef = Arc::new(ListViewArray::try_new(
                it.clone(),
                vec![0; 8].into(),
                vec![1; 8].into(),
                i64s([7]),
                None,
            )?);
            Ok(RecordBatch::try_from_iter([
                ("lv", lv),
                ("ts", i64s(b * 8..b * 8 + 8)),
                ("v", i64s((0..8).map(|j| 1 + i64::from(b == 7 && j == 7)))),
            ])?)
        })
        .collect::<Result<_>>()?;
    let all_rows = "SELECT ts, mn FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES MATCH_NUMBER() AS mn \
                    ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN (A+ B) DEFINE A AS v = 1, B AS v = 2)";
    let mk_q = |p, s, m| sql_mr(p, s, m, "A+ B", "A AS v = 1, B AS v = 2");
    for (lbl, sort, sql) in [
        ("gate/all_rows", &["ts"][..], all_rows.to_string()),
        (
            "gate/lv_edge",
            &["ts"],
            mk_q("", "fl,cnt", "FIRST(lv) AS fl, COUNT(*) AS cnt"),
        ),
        (
            "gate/lv_pass",
            &["lv", "ts"],
            mk_q("PARTITION BY lv ", "lv,cnt", "COUNT(*) AS cnt"),
        ),
        (
            "gate/logical_offset",
            &["ts"],
            mk_q("", "fa,cnt", "FIRST(A.v, 1) AS fa, COUNT(*) AS cnt"),
        ),
        (
            "gate/physical_shift",
            &["ts"],
            mk_q("", "pa,cnt", "PREV(LAST(A.v), 1) AS pa, COUNT(*) AS cnt"),
        ),
    ] {
        let ((g, m), (e, _)) = (
            run_raw(&lv_bs, sort, &sql, 0, false).await?,
            run_raw(&lv_bs, sort, &sql, 0, true).await?,
        );
        let path = if m.0 > 0 { "buffered" } else { "pruned" };
        tr.push(format!(
            "{lbl} => parity={} path={path}",
            fmt_batches(&g) == fmt_batches(&e)
        ));
    }
    let edge_sql = sql_mr(
        "",
        "cnt, x IS NULL AS is_null",
        "COUNT(*) AS cnt, FIRST(A.s) AS x",
        "^ A+ C",
        "A AS v = 1, C AS v = 2",
    );
    for (lbl, arr) in non_flat_arrays()? {
        let bs = mk_1row("s", 4, &arr)?;
        let ((g, m), (e, _)) = (
            run_raw(&bs, &["ts"], &edge_sql, 0, false).await?,
            run_raw(&bs, &["ts"], &edge_sql, 0, true).await?,
        );
        let (cnt, nu, path) = (
            g[0].column(0).as_primitive::<Int64Type>().value(0),
            g[0].column(1).as_boolean().value(0),
            if m.0 > 0 { "buffered" } else { "pruned" },
        );
        tr.push(format!(
            "pin_gate/{lbl} => cnt={cnt} is_null={nu} parity={} path={path}",
            fmt_batches(&g) == fmt_batches(&e)
        ));
    }

    assert_eq!(
        tr.join("\n"),
        "\
pin_4mib@10mib => err=ResourcesExhausted large_allocs=0 post_reserved=0
pin_4mib@14mib => rows=1 len=4194304 cnt=48 replay=0/0 floor=>0
pin_null_view@6mib => rows=1 null=true cnt=8 replay=0/0 floor=>0 large_allocs=0 post_reserved=0
wide_pin_2048@770k => err=ResourcesExhausted pre_fill_denied=true post_reserved=0
wide_pin_2048@12mib => cnt=8 fill_within_grant=true replay=0/0 floor=>0 post_reserved=0
gate/all_rows => parity=true path=buffered
gate/lv_edge => parity=true path=buffered
gate/lv_pass => parity=true path=buffered
gate/logical_offset => parity=true path=buffered
gate/physical_shift => parity=true path=buffered
pin_gate/List => cnt=4 is_null=false parity=true path=buffered
pin_gate/Struct->Struct->Null => cnt=4 is_null=true parity=true path=buffered"
    );
    Ok(())
}

#[tokio::test]
async fn shadow_frontier_bounded_memory_compact_disabled_and_witnesses() -> Result<()> {
    const N: usize = 512 * 256;
    const POOL: usize = 512 * 1024;
    let q = |p, d| sql_mr("", "f, cnt", "FIRST(ts) AS f, COUNT(*) AS cnt", p, d);

    let ov_q = q("A B+ C", "A AS v >= 1, B AS v >= 1 AND v <= 2, C AS v = 3");
    let ov_bs = mk3((0..N).map(|i| (if i + 1 == N { 3 } else { 1 }, 0)), 256)?;
    let rep_q = q("(A+ B)+", "A AS v = 1, B AS v = 2");
    let rbs = mk3(
        (0..N).map(|i| (if i + 1 == N { 0 } else { 1 + (i % 2) as i64 }, 0)),
        256,
    )?;
    let lag_q = q("(A+ B) | (A C)", "A AS v = 1, B AS v = 2, C AS v = 3");
    let ni_q = q(
        "A+ B+ C",
        "A AS v = 1 OR v = 4, B AS v = 2 OR v = 4, C AS v = 3",
    );
    let tbs = mk3(
        (0..N).map(|i| (2 - i64::from(i < N / 2) + i64::from(i + 1 == N), 0)),
        256,
    )?;

    let mut tr = Vec::new();
    for (lbl, sql, bs, max_rep) in [
        ("ov_abc", &ov_q, &ov_bs, 0usize),
        ("ab_rep", &rep_q, &rbs, 0),
        ("lag1", &lag_q, &ov_bs, 512),
        ("no_imp", &ni_q, &tbs, 0),
    ] {
        let (rows, m) = run(bs, &["ts"], sql, POOL, false).await?;
        let (ref_r, _) = run(bs, &["ts"], sql, 0, true).await?;
        let oom = err_tag(&run(bs, &["ts"], sql, POOL, true).await);
        let ok = m.1 <= max_rep && (max_rep > 0 || m.0 == 0) && m.2 > 0;
        tr.push(format!(
            "{lbl} => rows={rows:?} parity={} bound_ok={ok} disabled={oom}",
            rows == ref_r
        ));
    }

    // Shadow drop while replay floor has advanced with live memory -> reserved drains to 0.
    let (ctx, p) = ctx_opts(false, &ov_bs, &["ts"], POOL, Some(1))?;
    let p = p.unwrap();
    let plan = ctx.sql(&ov_q).await?.create_physical_plan().await?;
    let mut st = execute_stream(plan.clone(), ctx.task_ctx())?;
    let mut floor_advanced_with_live_memory = false;
    for _ in 0..100_000 {
        match futures::future::poll_fn(|cx| Poll::Ready(st.poll_next_unpin(cx))).await {
            Poll::Pending if metrics(&plan).2 > 0 && p.reserved() > 0 => {
                floor_advanced_with_live_memory = true;
                break;
            }
            Poll::Pending => {}
            other => {
                panic!("expected Shadow floor advancement with live memory: {other:?}")
            }
        }
    }
    drop((st, plan));
    tr.push(format!(
        "shadow_cancel => floor_advanced_with_live_memory={floor_advanced_with_live_memory} post_reserved={}",
        p.reserved()
    ));

    let mut lag_ch = Vec::new();
    for ch in [1, 2, 3] {
        let s = mk3([(1, 0), (1, 0), (3, 0)], ch)?;
        lag_ch.push(format!(
            "ch{ch}={:?}",
            run(&s, &["ts"], &lag_q, 0, false).await?.0
        ));
    }
    tr.push(format!("lag1_chunks => {}", lag_ch.join(" ")));

    // Compact-disabled cyclic / extent-only patterns.
    let ap_z = |vals: &str, skip: &str| {
        format!(
            "WITH src(i, k, v) AS (VALUES {vals}) SELECT total FROM src MATCH_RECOGNIZE (\
             ORDER BY i MEASURES SUM(v) AS total ONE ROW PER MATCH {skip} PATTERN ((A | P)+ Z) \
             DEFINE A AS strpos(k, 'A') > 0, P AS strpos(k, 'P') > 0, Z AS k = 'Z')"
        )
    };
    let mv = "(0, 'AP', 10), (1, 'A', 5), (2, 'P', 7), (3, 'Z', 20), (4, 'P', 3), (5, 'AP', 4), (6, 'Z', 11), (7, 'A', 99)";
    let cyc = "WITH src(i, k, v) AS (VALUES (0, 'A', 1), (1, 'A', 2), (2, 'B', 3), (3, 'A', 4), (4, 'B', 5), (5, 'X', 99)) \
               SELECT total FROM src MATCH_RECOGNIZE (ORDER BY i MEASURES SUM(v) AS total ONE ROW PER MATCH \
               PATTERN ((A+ B)+) DEFINE A AS k = 'A', B AS k = 'B')";
    for (lbl, sql, cap) in [
        (
            "compact_off/ap_z_repro",
            ap_z("(0, 'AP', 10), (1, 'Z', 20)", ""),
            64 << 20,
        ),
        (
            "compact_off/ap_z_past_last",
            ap_z(mv, "AFTER MATCH SKIP PAST LAST ROW"),
            0,
        ),
        (
            "compact_off/ap_z_to_next",
            ap_z(mv, "AFTER MATCH SKIP TO NEXT ROW"),
            0,
        ),
        ("compact_off/nested_cycle_ab", cyc.to_string(), 0),
    ] {
        let mut res = Vec::new();
        for dis in [false, true] {
            let mut mr = MatchRecognizeConfig::default();
            mr.diagnostics.disable_compact_paths = dis;
            let (ctx, pool) = ctx_with_mr(mr, 2, cap)?;
            let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
            let bs = collect(plan.clone(), ctx.task_ctx()).await?;
            drop(plan);
            if let Some(p) = &pool {
                assert_eq!(p.reserved(), 0, "{lbl}: pool leaked");
            }
            res.push(rows_i64(&bs));
        }
        tr.push(format!(
            "{lbl} => rows={:?} parity={}",
            res[0],
            res[0] == res[1]
        ));
    }

    // Adversarial Shadow soundness witnesses (priority cutoff, incumbent replacement, sub-window, CLASSIFIER).
    let bits = |ns: &[&str]| {
        ns.iter()
            .enumerate()
            .map(|(i, n)| format!("{n} AS (v / {}) % 2 = 1", 1i64 << i))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let (a, b, c, d, e, f, abc) = (1, 2, 4, 8, 16, 32, 7);
    let (d3, d5, d6, dx) = (
        bits(&["A", "B", "C"]),
        bits(&["A", "B", "C", "D", "E"]),
        bits(&["A", "B", "C", "D", "E", "F"]),
        bits(&["X", "U", "C", "T"]),
    );
    let dj = "A AS v=1, B AS v=2, C AS v=3";
    let (s1x, s1t) = (
        [a, a | b, a, a | c, a, a, a, a, a, a, 0],
        [a, a | b, a, a | c, a, a, a, a, a, a, abc],
    );
    let (s2x, s2t) = (
        [a, a, a | b, a, a, a, a, a, a, 0],
        [a, a, a | b, a, a, a, a, a, a, abc],
    );
    for (lbl, pat, def, vs) in [
        (
            "witness/cut_e",
            "A B+ C | D E F",
            d6.as_str(),
            &[a, b | d, b | e, f][..],
        ),
        (
            "witness/no_coal",
            "X U C | X U U C | X U+ T | U C",
            dx.as_str(),
            &[1, 2, 2, 2, 4],
        ),
        (
            "witness/cutoff",
            "(A B+ C) | A | (A B+)",
            d3.as_str(),
            &[a, a | b, a | b, 0],
        ),
        ("witness/sticky", "A B* C | B", dj, &[1, 2, 2, 2, 0]),
        ("witness/ap_x", "(A+ B) | (A+ C)", d3.as_str(), &s1x),
        ("witness/ap_t", "(A+ B) | (A+ C)", d3.as_str(), &s1t),
        ("witness/ab_x", "(A B) | (A+ C)", d3.as_str(), &s2x),
        ("witness/ab_t", "(A B) | (A+ C)", d3.as_str(), &s2t),
    ] {
        let sql = q(pat, def);
        let (mut r0, mut ok) = (None, true);
        for ch in [1, 2, 3, 5] {
            let bs = mk3(vs.iter().map(|&v| (v, 0)), ch)?;
            let on =
                rows_i64(&run_raw_opts(&bs, &["ts"], &sql, 0, false, Some(1)).await?.0);
            let off =
                rows_i64(&run_raw_opts(&bs, &["ts"], &sql, 0, true, Some(1)).await?.0);
            ok &= on == off && r0.as_ref().is_none_or(|r| r == &on);
            r0 = Some(on);
        }
        tr.push(format!(
            "{lbl} => rows={:?} chunks_1_2_3_5_parity={ok}",
            r0.unwrap()
        ));
    }

    let mut jv = vec![a; 512];
    (jv[10], jv[11], jv[12]) = (a | b, b | c, e);
    let jbs = mk3(jv.into_iter().map(|v| (v, 0)), 256)?;
    let jq = q("(A B C+ D) | (A B E)", &d5);
    let ((jon, _), (joff, _)) = (
        run(&jbs, &["ts"], &jq, 0, false).await?,
        run(&jbs, &["ts"], &jq, 0, true).await?,
    );
    tr.push(format!(
        "witness/sub_window_jump => rows={jon:?} parity={}",
        jon == joff
    ));

    let cbs = mk3([1, 2, 1, 1, 2, 0, 1, 2].into_iter().map(|v| (v, 0)), 4)?;
    let cq = sql_mr(
        "",
        "fc, lc, cnt",
        "FIRST(CLASSIFIER()) AS fc, LAST(CLASSIFIER()) AS lc, COUNT(*) AS cnt",
        "(A+ B)+",
        "A AS v=1, B AS v=2",
    );
    let ((con, _), (coff, _)) = (
        run_raw(&cbs, &["ts"], &cq, 0, false).await?,
        run_raw(&cbs, &["ts"], &cq, 0, true).await?,
    );
    let cls: Vec<_> = con
        .iter()
        .flat_map(|b| {
            let (fc, lc, cnt) = (
                b.column(0).as_string::<i32>(),
                b.column(1).as_string::<i32>(),
                b.column(2).as_primitive::<Int64Type>(),
            );
            (0..b.num_rows()).map(move |i| {
                format!("({},{},{})", fc.value(i), lc.value(i), cnt.value(i))
            })
        })
        .collect();
    tr.push(format!(
        "witness/unqual_classifier => rows=[{}] parity={}",
        cls.join(", "),
        fmt_batches(&con) == fmt_batches(&coff)
    ));

    assert_eq!(
        tr.join("\n"),
        "\
ov_abc => rows=[[0, 131072]] parity=true bound_ok=true disabled=ResourcesExhausted
ab_rep => rows=[[0, 131070]] parity=true bound_ok=true disabled=ResourcesExhausted
lag1 => rows=[[131070, 2]] parity=true bound_ok=true disabled=ResourcesExhausted
no_imp => rows=[[0, 131072]] parity=true bound_ok=true disabled=ResourcesExhausted
shadow_cancel => floor_advanced_with_live_memory=true post_reserved=0
lag1_chunks => ch1=[[1, 2]] ch2=[[1, 2]] ch3=[[1, 2]]
compact_off/ap_z_repro => rows=[[30]] parity=true
compact_off/ap_z_past_last => rows=[[42], [18]] parity=true
compact_off/ap_z_to_next => rows=[[42], [32], [27], [18], [15]] parity=true
compact_off/nested_cycle_ab => rows=[[15]] parity=true
witness/cut_e => rows=[[1, 3]] chunks_1_2_3_5_parity=true
witness/no_coal => rows=[[3, 2]] chunks_1_2_3_5_parity=true
witness/cutoff => rows=[[0, 1], [1, 1], [2, 1]] chunks_1_2_3_5_parity=true
witness/sticky => rows=[[1, 1], [2, 1], [3, 1]] chunks_1_2_3_5_parity=true
witness/ap_x => rows=[[0, 2], [2, 2]] chunks_1_2_3_5_parity=true
witness/ap_t => rows=[[0, 11]] chunks_1_2_3_5_parity=true
witness/ab_x => rows=[[1, 2]] chunks_1_2_3_5_parity=true
witness/ab_t => rows=[[0, 10]] chunks_1_2_3_5_parity=true
witness/sub_window_jump => rows=[[10, 3]] parity=true
witness/unqual_classifier => rows=[(A,B,5), (A,B,2)] parity=true"
    );
    Ok(())
}

fn find_mr(plan: &Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    let mut found = None;
    let _ = plan.apply(|n| {
        if n.name() == "MatchRecognizePatternExec" {
            found = Some(n.clone());
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found.expect("MatchRecognizePatternExec")
}

fn stream_ctx(
    sc: &SchemaRef,
    ps: Arc<dyn datafusion::physical_plan::streaming::PartitionStream>,
    sort: &[&str],
    cap: usize,
    off: bool,
) -> Result<(SessionContext, Option<Arc<dyn MemoryPool>>)> {
    let mut mr = MatchRecognizeConfig::default();
    mr.diagnostics.disable_replay_free_advance = off;
    let (ctx, pool) = ctx_with_mr(mr, 256, cap)?;
    let ord = sort.iter().map(|c| col(*c).sort(true, false)).collect();
    let tbl =
        datafusion::catalog::streaming::StreamingTable::try_new(sc.clone(), vec![ps])?
            .with_infinite_table(true)
            .with_sort_order(ord);
    ctx.register_table("t", Arc::new(tbl))?;
    Ok((ctx, pool))
}

fn bound_tag(b: datafusion::physical_plan::execution_plan::Boundedness) -> &'static str {
    use datafusion::physical_plan::execution_plan::Boundedness as B;
    match b {
        B::Bounded => "Bounded",
        B::Unbounded {
            requires_infinite_memory: false,
        } => "Unbounded(finite)",
        B::Unbounded {
            requires_infinite_memory: true,
        } => "Unbounded(infinite)",
    }
}

#[tokio::test]
async fn plan_properties_boundedness_halo_and_streaming_limit_early_stop() -> Result<()> {
    use datafusion::physical_plan::{
        ExecutionPlanProperties,
        execution_plan::{ChildrenPropertiesMode, ReplaceChildrenOptions},
        stream::RecordBatchStreamAdapter,
        streaming::{PartitionStream, StreamingTableExec as Ste},
        test::TestPartitionStream as Tps,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    let lv: ArrayRef = Arc::new(ListViewArray::try_new(
        Arc::new(Field::new("item", DataType::Int64, false)),
        vec![0].into(),
        vec![1].into(),
        i64s([7]),
        None,
    )?);
    let seed = RecordBatch::try_from_iter([
        ("k", i64s([1])),
        ("ts", i64s([1])),
        ("v", i64s([1])),
        ("flag", i64s([1])),
        ("lv", lv),
        ("s", Arc::new(StringArray::from(vec!["a"]))),
        ("price", Arc::new(Float64Array::from(vec![1.0]))),
        (
            "d",
            Arc::new(Decimal128Array::from(vec![100]).with_precision_and_scale(12, 2)?),
        ),
    ])?;
    let sc = seed.schema();
    let ps = |s: &SchemaRef| {
        Arc::new(Tps::new_with_batches(vec![RecordBatch::new_empty(
            s.clone(),
        )]))
    };
    let (ab, abc) = (
        "A AS v = 1, B AS v = 2",
        "A AS v = 1, B AS v = 2, C AS v = 3",
    );
    let imp = "A AS v >= 50, B AS v >= 100 AND v <= 250, C AS v >= 180 AND flag = 1";
    let ov = "A AS v >= 1, B AS v >= 1 AND v <= 2, C AS v = 3";
    let ia = "A AS v >= 1, B AS v >= 2 AND v <= 5, C AS v >= 4 AND v <= 6";
    let o4 = "A AS v >= 1, B AS v >= 2, C AS v >= 3, D AS v >= 4";
    let nst = "A AS v = 1 OR v = 3, B AS v = 2 OR v = 3, C AS v = 4";
    let ni = "A AS v = 1 OR v = 4, B AS v = 2 OR v = 4, C AS v = 3";
    let range_ab = format!("{RANGE_DEF}, B AS v = 2");
    let range_price = "A AS MAX(A.price) - MIN(A.price) <= 40.0";
    let q = |p, d| sql_mr("", "cnt", "COUNT(*) AS cnt", p, d);

    let ab_part = sql_mr(
        "PARTITION BY k ",
        "k,f,l,s,a,mn,mx",
        "FIRST(ts) AS f, LAST(ts) AS l, SUM(v) AS s, AVG(v) AS a, MIN(v) AS mn, MAX(v) AS mx",
        "A+ B",
        ab,
    );
    let mut tr = Vec::new();
    for (lbl, sort, sql) in [
        ("ab", &["ts"][..], q("A+ B", ab)),
        ("ab_part", &["k", "ts"], ab_part),
        ("anc", &["ts"], q("^ A+ B", ab)),
        ("ov_abc", &["ts"], q("A B+ C", ov)),
        ("imp_abc", &["ts"], q("A+ B+ C", imp)),
        ("lag1", &["ts"], q("(A+ B) | (A C)", abc)),
        ("rep_ab", &["ts"], q("(A+ B)+", ab)),
        ("stateful", &["ts"], q("A{4,}", RANGE_DEF)),
        ("stateful_pair", &["ts"], q("(A B)+", &range_ab)),
        ("stateful_prefix", &["ts"], q("B A+", &range_ab)),
        (
            "float_measure",
            &["ts"],
            sql_mr("", "peak", "MAX(A.price) AS peak", "A+", range_price),
        ),
        (
            "decimal_measure",
            &["ts"],
            sql_mr(
                "",
                "total",
                "SUM(A.d) AS total",
                "A+",
                "A AS SUM(A.d) <= 40",
            ),
        ),
    ] {
        let ctx = stream_ctx(&sc, ps(&sc), sort, 0, false)?.0;
        let mr = find_mr(&ctx.sql(&sql).await?.create_physical_plan().await?);
        let lim = find_mr(
            &ctx.sql(&format!("SELECT COUNT(*) FROM ({sql} LIMIT 5)"))
                .await?
                .create_physical_plan()
                .await?,
        );
        tr.push(format!(
            "finite/{lbl} => base={} fetch5={} limit=({:?},{})",
            bound_tag(mr.boundedness()),
            bound_tag(mr.with_fetch(Some(5)).unwrap().boundedness()),
            lim.fetch(),
            bound_tag(lim.boundedness())
        ));
    }

    let all_r = "SELECT ts, mn FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES MATCH_NUMBER() AS mn \
                 ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN (A+ B) DEFINE A AS v = 1, B AS v = 2)";
    let lv_e = sql_mr("", "fl,cnt", "FIRST(lv) AS fl, COUNT(*) AS cnt", "A+ B", ab);
    let lv_p = sql_mr("PARTITION BY lv ", "lv,cnt", "COUNT(*) AS cnt", "A+ B", ab);
    let seeds = [seed];
    for (lbl, off, sort, sql) in [
        ("alt1", false, &["ts"][..], q("(A+ B) | (A+ C)", ia)),
        ("alt2", false, &["ts"], q("(A B) | (A+ C)", ia)),
        ("perm", false, &["ts"], q("(PERMUTE(A, B))+ C", abc)),
        ("nest4", false, &["ts"], q("((A B)+ C)+ D", o4)),
        ("nest3", false, &["ts"], q("A+ ((B B)+ C)", nst)),
        ("noimp", false, &["ts"], q("A+ B+ C", ni)),
        ("all_rows", false, &["ts"], all_r.to_string()),
        ("lv_e", false, &["ts"], lv_e),
        ("lv_p", false, &["lv", "ts"], lv_p),
        ("off", true, &["ts"], q("A+ B", ab)),
        ("stateful_off", true, &["ts"], q("A{4,}", RANGE_DEF)),
        (
            "stateful_overlap",
            false,
            &["ts"],
            q("A{4,}", RANGE_DEF).replace("PAST LAST ROW", "TO NEXT ROW"),
        ),
        ("stateful_suffix", false, &["ts"], q("A{4,} B", &range_ab)),
        (
            "start_read",
            false,
            &["ts"],
            q("A+", "A AS MAX(A.v) - FIRST(v) <= 40"),
        ),
        (
            "navigation",
            false,
            &["ts"],
            q("A+", "A AS LAST(A.v, 1) IS NULL OR v >= LAST(A.v, 1)"),
        ),
        (
            "retained_row",
            false,
            &["ts"],
            q("A+", "A AS MAX(A.s) <= 'z'"),
        ),
    ] {
        let ic = stream_ctx(&sc, ps(&sc), sort, 0, off)?.0;
        let lim_err = ic
            .sql(&format!("{sql} LIMIT 5"))
            .await?
            .create_physical_plan()
            .await
            .is_err();
        let bc = ctx_for(off, &seeds, sort, 0)?.0;
        let mr = find_mr(&bc.sql(&sql).await?.create_physical_plan().await?);
        let cs = mr.children()[0].schema();
        let leaf: Arc<dyn ExecutionPlan> = Arc::new(Ste::try_new(
            cs.clone(),
            vec![ps(&cs)],
            None,
            [],
            true,
            None,
        )?);
        let imr = mr.replace_children(
            vec![leaf],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?;
        tr.push(format!(
            "infinite/{lbl} => limit_err={lim_err} base={} fetch5={}",
            bound_tag(imr.boundedness()),
            bound_tag(imr.with_fetch(Some(5)).unwrap().boundedness())
        ));
    }

    // Halo boundedness & exclusion on 2-partition infinite stream.
    let mut hcfg = SessionConfig::new().with_target_partitions(2);
    let mut hmr = MatchRecognizeConfig::default();
    hmr.scheduler.parallel_no_partition_min_rows_per_task = 4;
    hcfg.options_mut().extensions.insert(hmr);
    let hctx = new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(hcfg),
    )?;
    let htbl = datafusion::catalog::streaming::StreamingTable::try_new(
        sc.clone(),
        vec![ps(&sc)],
    )?
    .with_infinite_table(true)
    .with_sort_order(vec![col("ts").sort(true, false)]);
    hctx.register_table("t", Arc::new(htbl))?;
    for (lbl, pat) in [("fixed_ab", "A B"), ("unbounded_ap_b", "A+ B")] {
        let hp = hctx.sql(&q(pat, ab)).await?.create_physical_plan().await?;
        tr.push(format!(
            "halo/{lbl} => halo={} bound={}",
            hp.exists(|n| Ok(n.name() == "HaloChunkExec"))?,
            bound_tag(find_mr(&hp).boundedness())
        ));
    }

    // Unbounded LIMIT 10 early stop + zero-match pending/cancel under 512 KiB pool.
    const CH: usize = 256;
    const MATCH_LEN: usize = 32 * CH;
    const LIMIT: usize = 10;
    const BATCHES_B: usize = 512;
    type Gate = Arc<std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>>;
    struct Gen(
        SchemaRef,
        Option<usize>,
        Arc<AtomicUsize>,
        Option<(usize, Gate)>,
    );
    impl std::fmt::Debug for Gen {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Gen")
        }
    }
    impl PartitionStream for Gen {
        fn schema(&self) -> &SchemaRef {
            &self.0
        }
        fn execute(
            &self,
            _: Arc<datafusion::execution::TaskContext>,
        ) -> datafusion::physical_plan::SendableRecordBatchStream {
            let (sc, me, prod, stop, mut b) =
                (self.0.clone(), self.1, self.2.clone(), self.3.clone(), 0);
            let s = futures::stream::poll_fn(move |_| {
                if let Some((lim, tx)) = &stop
                    && b >= *lim
                {
                    if let Some(d) = tx.lock().unwrap().take() {
                        let _ = d.send(());
                    }
                    return Poll::Pending;
                }
                let r = b * CH..(b + 1) * CH;
                b += 1;
                prod.fetch_add(1, Ordering::Relaxed);
                let v = i64s(
                    r.clone()
                        .map(|i| 1 + i64::from(me.is_some_and(|m| (i + 1) % m == 0))),
                );
                Poll::Ready(Some(Ok(RecordBatch::try_new(
                    sc.clone(),
                    vec![i64s(r.map(|i| i as i64)), v],
                )
                .unwrap())))
            });
            Box::pin(RecordBatchStreamAdapter::new(self.0.clone(), s))
        }
    }

    let gsc = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let lsql = format!(
        "{} LIMIT {LIMIT}",
        sql_mr(
            "",
            "mn, cnt, f, l",
            "MATCH_NUMBER() AS mn, COUNT(*) AS cnt, FIRST(ts) AS f, LAST(ts) AS l",
            "A+ B",
            ab
        )
    );
    let pa = Arc::new(AtomicUsize::new(0));
    let (ca, pool_a) = stream_ctx(
        &gsc,
        Arc::new(Gen(gsc.clone(), Some(MATCH_LEN), pa.clone(), None)),
        &["ts"],
        512 * 1024,
        false,
    )?;
    let plan_a = ca.sql(&lsql).await?.create_physical_plan().await?;
    let mr_a = find_mr(&plan_a);
    let (fa, ba) = (mr_a.fetch(), bound_tag(mr_a.boundedness()));
    let out_a = rows_i64(&collect(plan_a.clone(), ca.task_ctx()).await?);
    let m_a = metrics(&plan_a);
    drop(plan_a);
    let exp_a: Vec<_> = (0..LIMIT)
        .map(|k| {
            let f = (k * MATCH_LEN) as i64;
            vec![k as i64 + 1, MATCH_LEN as i64, f, f + MATCH_LEN as i64 - 1]
        })
        .collect();
    tr.push(format!(
        "stream/limit_10 => fetch={fa:?} bound={ba} rows_ok={} prod<=324={} {} post_reserved={}",
        out_a == exp_a,
        pa.load(Ordering::Relaxed) <= 324,
        replay_tag(m_a),
        pool_a.unwrap().reserved()
    ));

    let pb = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = tokio::sync::oneshot::channel();
    let stop = Some((BATCHES_B, Arc::new(std::sync::Mutex::new(Some(tx)))));
    let (cb, pool_b) = stream_ctx(
        &gsc,
        Arc::new(Gen(gsc.clone(), None, pb.clone(), stop)),
        &["ts"],
        512 * 1024,
        false,
    )?;
    let plan_b = cb.sql(&lsql).await?.create_physical_plan().await?;
    let mut st_b = execute_stream(plan_b.clone(), cb.task_ctx())?;
    tokio::select! {
        item = st_b.next() => panic!("expected 0 matches, got {item:?}"),
        _ = rx => {}
    }
    let m_b = metrics(&plan_b);
    drop((st_b, plan_b));
    tr.push(format!(
        "stream/zero_match_cancel => prod={} {} post_reserved={}",
        pb.load(Ordering::Relaxed),
        replay_tag(m_b),
        pool_b.unwrap().reserved()
    ));

    assert_eq!(
        tr.join("\n"),
        "\
finite/ab => base=Unbounded(finite) fetch5=Bounded limit=(Some(5),Bounded)
finite/ab_part => base=Unbounded(finite) fetch5=Bounded limit=(Some(5),Bounded)
finite/anc => base=Unbounded(finite) fetch5=Bounded limit=(Some(5),Bounded)
finite/ov_abc => base=Unbounded(finite) fetch5=Bounded limit=(Some(5),Bounded)
finite/imp_abc => base=Unbounded(finite) fetch5=Bounded limit=(Some(5),Bounded)
finite/lag1 => base=Unbounded(finite) fetch5=Bounded limit=(Some(5),Bounded)
finite/rep_ab => base=Unbounded(finite) fetch5=Bounded limit=(Some(5),Bounded)
finite/stateful => base=Unbounded(finite) fetch5=Bounded limit=(Some(5),Bounded)
finite/stateful_pair => base=Unbounded(finite) fetch5=Bounded limit=(Some(5),Bounded)
finite/stateful_prefix => base=Unbounded(finite) fetch5=Bounded limit=(Some(5),Bounded)
finite/float_measure => base=Unbounded(finite) fetch5=Bounded limit=(Some(5),Bounded)
finite/decimal_measure => base=Unbounded(finite) fetch5=Bounded limit=(Some(5),Bounded)
infinite/alt1 => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/alt2 => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/perm => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/nest4 => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/nest3 => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/noimp => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/all_rows => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/lv_e => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/lv_p => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/off => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/stateful_off => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/stateful_overlap => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/stateful_suffix => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/start_read => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/navigation => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
infinite/retained_row => limit_err=true base=Unbounded(infinite) fetch5=Unbounded(infinite)
halo/fixed_ab => halo=true bound=Unbounded(finite)
halo/unbounded_ap_b => halo=false bound=Unbounded(finite)
stream/limit_10 => fetch=Some(10) bound=Bounded rows_ok=true prod<=324=true replay=0/0 floor=>0 post_reserved=0
stream/zero_match_cancel => prod=512 replay=0/0 floor=>0 post_reserved=0"
    );
    Ok(())
}
