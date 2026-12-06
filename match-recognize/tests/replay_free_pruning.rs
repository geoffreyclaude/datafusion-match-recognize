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

use std::sync::Arc;

use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::arrow::{array::*, datatypes::*};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{DataFusionError, Result};
use datafusion::datasource::MemTable;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::{SessionStateBuilder, runtime_env::RuntimeEnvBuilder};
use datafusion::physical_plan::{ExecutionPlan, collect, execute_stream};
use datafusion::prelude::{SessionConfig, SessionContext, col};
use datafusion_match_recognize::{MatchRecognizeConfig, new_match_recognize_context};
use futures::StreamExt;

type Replay = (usize, usize, usize); // (batches, prepared_rows, floor_advances)

fn i64s(it: impl IntoIterator<Item = i64>) -> ArrayRef {
    Arc::new(Int64Array::from_iter_values(it))
}

fn ctx_for(
    off: bool,
    bs: &[RecordBatch],
    sort: &[&str],
    cap: usize,
) -> Result<(SessionContext, Option<Arc<dyn MemoryPool>>)> {
    ctx_opts(off, bs, sort, cap, None)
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
    let mut cfg = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(bs[0].num_rows());
    cfg.options_mut().extensions.insert(mr);
    let mut st = SessionStateBuilder::new()
        .with_default_features()
        .with_config(cfg);
    let pool =
        (cap > 0).then(|| Arc::new(GreedyMemoryPool::new(cap)) as Arc<dyn MemoryPool>);
    if let Some(p) = &pool {
        let rt = RuntimeEnvBuilder::new()
            .with_memory_pool(p.clone())
            .build_arc()?;
        st = st.with_runtime_env(rt);
    }
    let ctx = new_match_recognize_context(st)?;
    let mut t = MemTable::try_new(bs[0].schema(), vec![bs.to_vec()])?;
    if !sort.is_empty() {
        let ord = sort.iter().map(|c| col(*c).sort(true, false)).collect();
        t = t.with_sort_order(vec![ord]);
    }
    ctx.register_table("t", Arc::new(t))?;
    Ok((ctx, pool))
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

async fn run_raw(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
    off: bool,
) -> Result<(Vec<RecordBatch>, Replay)> {
    run_raw_opts(bs, sort, sql, cap, off, None).await
}

async fn run_raw_opts(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
    off: bool,
    yield_micros: Option<usize>,
) -> Result<(Vec<RecordBatch>, Replay)> {
    let (ctx, pool) = ctx_opts(off, bs, sort, cap, yield_micros)?;
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let res = collect(plan.clone(), ctx.task_ctx()).await;
    let m = metrics(&plan);
    drop(plan);
    if let Some(p) = &pool {
        assert_eq!(p.reserved(), 0, "pool leaked bytes");
    }
    Ok((res?, m))
}

fn rows_i64(res: &[RecordBatch]) -> Vec<Vec<i64>> {
    let mut rows = Vec::new();
    for b in res {
        let cs: Vec<_> = (0..b.num_columns())
            .map(|c| b.column(c).as_primitive::<Int64Type>())
            .collect();
        rows.extend((0..b.num_rows()).map(|i| cs.iter().map(|c| c.value(i)).collect()));
    }
    rows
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

fn fmt_batches(bs: &[RecordBatch]) -> String {
    pretty_format_batches(bs).unwrap().to_string()
}

fn struct_sv(vals: &[&str], pad: Option<&str>) -> Result<ArrayRef> {
    let mut sv = StringViewBuilder::new();
    for &s in vals.iter().chain(pad.iter()) {
        sv.append_value(s);
    }
    let a: ArrayRef = Arc::new(sv.finish().slice(0, vals.len()));
    let sf = Fields::from(vec![Field::new("s", DataType::Utf8View, false)]);
    Ok(Arc::new(StructArray::try_new(sf, vec![a], None)?))
}

fn mk3(rs: impl IntoIterator<Item = (i64, i64)>, ch: usize) -> Result<Vec<RecordBatch>> {
    let v: Vec<_> = rs.into_iter().collect();
    let mut out = Vec::with_capacity(v.len().div_ceil(ch));
    for (b, c) in v.chunks(ch).enumerate() {
        let ts = i64s((b * ch..b * ch + c.len()).map(|i| i as i64));
        let v0 = i64s(c.iter().map(|x| x.0));
        let v1 = i64s(c.iter().map(|x| x.1));
        let cols = [("ts", ts), ("v", v0), ("flag", v1)];
        out.push(RecordBatch::try_from_iter(cols)?);
    }
    Ok(out)
}

fn sql_mr(part: &str, sel: &str, msr: &str, pat: &str, def: &str) -> String {
    format!(
        "SELECT {sel} FROM t MATCH_RECOGNIZE ({part}ORDER BY ts MEASURES {msr} \
         ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN ({pat}) DEFINE {def})"
    )
}

#[tokio::test]
async fn bounded_memory_and_zero_replay_on_static_lane_patterns() -> Result<()> {
    const N: usize = 512 * 256; // 512 batches x 256 rows = 131,072 rows
    const POOL: usize = 512 * 1024;
    let m3 = "MATCH_NUMBER() AS mn, COUNT(*) AS ca, COUNT(A.*) AS cb";
    let m4 = "MATCH_NUMBER() AS mn, COUNT(*) AS ca, COUNT(A.*) AS cb, COUNT(B.*) AS cc";
    let d_ab = "A AS v = 1, B AS v = 2";
    let d_imp = "A AS v >= 50, B AS v >= 100 AND v <= 250, C AS v >= 180 AND flag = 1";
    let ab = sql_mr("", "mn, ca, cb", m3, "A+ B", d_ab);
    let ov = sql_mr("", "mn, ca, cb", m3, "A+ B", "A AS v >= 1, B AS v = 2");
    let anc = sql_mr("", "mn, ca, cb", m3, "^ (A+ B | A)", d_ab);
    let imp_sql = sql_mr("", "mn, ca, cb, cc", m4, "A+ B+ C", d_imp);
    async fn chk(l: &str, s: &str, bs: &[RecordBatch], exp: Vec<Vec<i64>>) -> Result<()> {
        let (rows, m) = run(bs, &["ts"], s, POOL, false).await?;
        assert!(rows == exp && m.0 == 0 && m.1 == 0 && m.2 > 0, "{l}: {m:?}");
        Ok(())
    }
    let abs = mk3((0..N).map(|_| (1, 0)), 256)?;
    chk("disjoint_absent", &ab, &abs, vec![]).await?;
    // Calibrated disabled control OOMs under the same ceiling; early cancel drains to 0.
    let oom = run(&abs, &["ts"], &ab, POOL, true).await;
    assert!(matches!(oom, Err(DataFusionError::ResourcesExhausted(_))));
    let (ctx, p) = ctx_for(false, &abs, &["ts"], POOL)?;
    let plan = ctx.sql(&ab).await?.create_physical_plan().await?;
    let mut s = execute_stream(plan.clone(), ctx.task_ctx())?;
    let _ = futures::future::poll_fn(|cx| std::task::Poll::Ready(s.poll_next_unpin(cx)))
        .await;
    drop((s, plan));
    assert_eq!(p.unwrap().reserved(), 0);
    let ni = N as i64;
    let late = mk3((0..N).map(|i| (1 + i64::from(i + 1 == N), 0)), 256)?;
    chk("disjoint_late", &ab, &late, vec![vec![1, ni, ni - 1]]).await?;
    let p_f = |i| (1 + i64::from((i + 1) % 32768 == 0), 0);
    let p_exp = (1..=4).map(|m| vec![m, 32768, 32767]).collect();
    chk("disjoint_periodic", &ab, &mk3((0..N).map(p_f), 256)?, p_exp).await?;
    let ov_f = |i| (if i == 1 { 2 } else { i64::from(i + 1 != N) }, 0);
    let ov_bs = mk3((0..N).map(ov_f), 256)?;
    chk("overlap_post_accept", &ov, &ov_bs, vec![vec![1, 2, 1]]).await?;
    let anc_bs = mk3((0..N).map(|i| (i64::from(i + 1 != N), 0)), 256)?;
    chk("mandatory_start_anchor", &anc, &anc_bs, vec![vec![1, 1, 1]]).await?;
    let imp_f = |i| {
        let e = i + 1 == N;
        let v = if e {
            200
        } else {
            75 + 75 * i64::from(i % 2 == 0)
        };
        (v, i64::from(e))
    };
    let imp_bs = mk3((0..N).map(imp_f), 256)?;
    chk(
        "adjacent_implies",
        &imp_sql,
        &imp_bs,
        vec![vec![1, ni, ni - 2, 1]],
    )
    .await?;
    Ok(())
}

#[tokio::test]
async fn partition_key_compaction_and_unsupported_layout_gate() -> Result<()> {
    let m2 = "MATCH_NUMBER() AS mn, COUNT(*) AS cnt";
    let d_ab = "A AS v = 1, B AS v = 2";
    let mk = |rows: &[(&str, i64, i64)], pad: Option<&str>| -> Result<RecordBatch> {
        let ks = struct_sv(&rows.iter().map(|r| r.0).collect::<Vec<_>>(), pad)?;
        let ts = i64s(rows.iter().map(|r| r.1));
        let vs = i64s(rows.iter().map(|r| r.2));
        let c = [("ks", ks), ("ts", ts), ("v", vs)];
        Ok(RecordBatch::try_from_iter(c)?)
    };
    // 64 batches x 256 KiB Struct<Utf8View> buffers (>16 MiB) fit in 2 MiB; disabled OOMs.
    let (pad, key) = ("Z".repeat(256 * 1024), "compact-nested-key-29-bytes!!");
    let mut big = Vec::with_capacity(64);
    for b in 0..64usize {
        let r: Vec<_> = (b * 32..(b + 1) * 32)
            .map(|i| (key, i as i64, 1 + i64::from(i + 1 == 2048)))
            .collect();
        big.push(mk(&r, Some(&pad))?);
    }
    let base_sql = sql_mr("PARTITION BY ks ", "mn, cnt", m2, "A+ B", d_ab);
    let (rows, m) = run(&big, &["ks", "ts"], &base_sql, 2 << 20, false).await?;
    assert!(
        rows == vec![vec![1, 2048]] && m.0 == 0 && m.1 == 0 && m.2 > 0,
        "{m:?}"
    );
    let oom = run(&big, &["ks", "ts"], &base_sql, 2 << 20, true).await;
    assert!(matches!(oom, Err(DataFusionError::ResourcesExhausted(_))));
    let mut mix_rows = Vec::new();
    let p2: &[i64] = &[1, 1, 1, 1, 1, 1, 1, 2, 1, 2];
    for (k, vs) in [("p1", &[1, 2][..]), ("p2", p2), ("p3", &[1, 2])] {
        mix_rows.extend(vs.iter().enumerate().map(|(i, &v)| (k, i as i64, v)));
    }
    let mix: Vec<_> = mix_rows
        .chunks(4)
        .map(|c| mk(c, None))
        .collect::<Result<_>>()?;
    let ord_sql = format!("{base_sql} ORDER BY cnt, mn");
    let exp = vec![vec![1, 2], vec![1, 2], vec![2, 2], vec![1, 8]];
    for sort in [&["ks", "ts"][..], &[][..]] {
        let (rows, m) = run(&mix, sort, &ord_sql, 0, false).await?;
        assert!(rows == exp && (m.0, m.1) == (0, 0), "{sort:?}: {m:?}");
    }
    // Unsupported exotic key (`ListView`) cleanly gates off pruning.
    let it = Arc::new(Field::new("item", DataType::Int64, false));
    let mut lv_bs = Vec::with_capacity(8);
    for b in 0..8i64 {
        let (o, s) = (vec![0; 8].into(), vec![1; 8].into());
        let lv = Arc::new(ListViewArray::try_new(it.clone(), o, s, i64s([7]), None)?);
        let ts = i64s(b * 8..b * 8 + 8);
        let c: [(&str, ArrayRef); 3] = [("k", lv), ("ts", ts), ("v", i64s([1; 8]))];
        lv_bs.push(RecordBatch::try_from_iter(c)?);
    }
    let lv_sql = sql_mr("PARTITION BY k ", "mn, cnt", m2, "A+ B", d_ab);
    let (rows, m) = run(&lv_bs, &["k", "ts"], &lv_sql, 0, false).await?;
    assert!(rows.is_empty() && m.0 > 0, "ListView must gate off: {m:?}");
    Ok(())
}

#[tokio::test]
async fn negative_controls_and_cached_plan_freeze() -> Result<()> {
    async fn eq_both(
        rs: &[(i64, i64)],
        ch: usize,
        s: &str,
        exp: &[&[i64]],
    ) -> Result<()> {
        let bs = mk3(rs.iter().copied(), ch)?;
        let exp: Vec<Vec<i64>> = exp.iter().map(|r| r.to_vec()).collect();
        for off in [false, true] {
            assert_eq!(run(&bs, &["ts"], s, 0, off).await?.0, exp, "off={off}");
        }
        Ok(())
    }
    let v0 = |vs: &[i64]| vs.iter().map(|&v| (v, 0)).collect::<Vec<_>>();
    let m_sc = "FIRST(ts) AS f, COUNT(*) AS ca, COUNT(A.*) AS cb";
    let fc = |p, d| sql_mr("", "f, cnt", "FIRST(ts) AS f, COUNT(*) AS cnt", p, d);
    for (op, exp) in [("<=", &[&[1, 3, 2][..]][..]), (">=", &[&[0, 4, 3][..]][..])] {
        let def = format!("A AS v = 1, B AS flag = 1 AND COUNT(A.ts) {op} 2");
        let s = sql_mr("", "f, ca, cb", m_sc, "A+ B", &def);
        eq_both(&[(1, 0), (1, 0), (1, 0), (2, 1)], 2, &s, exp).await?;
    }
    let nested_rep = v0(&[1, 2, 2, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4]);
    let nested_rep_def = "A AS v=1 OR v=3, B AS v=2 OR v=3, C AS v=4";
    eq_both(
        &nested_rep,
        3,
        &fc("A+ ((B B)+ C)", nested_rep_def),
        &[&[3, 14]],
    )
    .await?;
    let overlap_alt_def =
        "A AS (v%2)=1, B AS ((v/2)%2)=1, C AS ((v/4)%2)=1, D AS ((v/8)%2)=1";
    let overlap_alt = fc("A B+ C | A | B D", overlap_alt_def);
    eq_both(&v0(&[1, 2, 2, 8]), 2, &overlap_alt, &[&[0, 1], &[2, 2]]).await?;
    eq_both(&v0(&[1, 2, 3, 8]), 2, &overlap_alt, &[&[0, 1], &[2, 1]]).await?;
    eq_both(
        &v0(&[1, 3, 2, 8]),
        2,
        &overlap_alt,
        &[&[0, 1], &[1, 1], &[2, 2]],
    )
    .await?;
    let bounded_rep = v0(&[2, 3, 2, 3, 2, 2, 2, 2, 2, 3, 2, 3, 4]);
    let bounded_rep_def = "BIG_O AS v=1, MID_O AS v=2, SMALL_O AS v=3, VIP_O AS v=4";
    let bounded_rep_sql = fc("(BIG_O | (MID_O+ SMALL_O)){2,3} VIP_O", bounded_rep_def);
    eq_both(&bounded_rep, 2, &bounded_rep_sql, &[&[2, 11]]).await?;
    // Cached physical plan freezes `disable_replay_free_advance` against opposing TaskContext.
    let bs = mk3((0..256).map(|_| (1, 0)), 16)?;
    let d = "A AS v = 1, B AS v = 2";
    let s = sql_mr("", "cnt", "COUNT(*) AS cnt", "A+ B", d);
    for plan_off in [false, true] {
        let p_ctx = ctx_for(plan_off, &bs, &["ts"], 0)?.0;
        let plan = p_ctx.sql(&s).await?.create_physical_plan().await?;
        let e_ctx = ctx_for(!plan_off, &bs, &["ts"], 0)?.0;
        let out = collect(plan.clone(), e_ctx.task_ctx()).await?;
        assert!(out.iter().all(|b| b.num_rows() == 0));
        let m = metrics(&plan);
        assert!(
            (m.0 > 0) == plan_off && (plan_off || (m.1 == 0 && m.2 > 0)),
            "{m:?}"
        );
    }
    Ok(())
}

async fn check_bounded_parity(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
    expect_oom: bool,
) -> Result<Vec<RecordBatch>> {
    let (got, m) = run_raw(bs, sort, sql, cap, false).await?;
    let (exp, _) = run_raw(bs, sort, sql, 0, true).await?;
    assert_eq!(fmt_batches(&got), fmt_batches(&exp));
    assert!(m.0 == 0 && m.1 == 0 && m.2 > 0, "{m:?}");
    if expect_oom {
        let oom = run_raw(bs, sort, sql, cap, true).await;
        assert!(matches!(oom, Err(DataFusionError::ResourcesExhausted(_))));
    }
    Ok(got)
}

#[tokio::test]
async fn pinned_rows_passthrough_edges_defaults_and_incumbent_gc() -> Result<()> {
    // 64 batches x 256 KiB Struct<Utf8View> buffers (>16 MiB) fit in 2 MiB; disabled OOMs.
    let (pad, key) = ("Z".repeat(256 * 1024), "projected-nested-key-28-byt!");
    let mk = |f: &dyn Fn(usize) -> (&'static str, i64, Option<i64>)| -> Result<Vec<RecordBatch>> {
        let kt = struct_sv(&[key], None)?.data_type().clone();
        let sc = Arc::new(Schema::new(vec![
            Field::new("ks", kt.clone(), false),
            Field::new("ps", kt, false),
            Field::new("ts", DataType::Int64, false),
            Field::new("tag", DataType::Int64, false),
            Field::new("val", DataType::Int64, true),
        ]));
        (0..64usize)
            .map(|b| {
                let r: Vec<_> = (b * 32..(b + 1) * 32).map(|i| (i, f(i))).collect();
                let ps_v: Vec<_> = r.iter().map(|x| x.1.0).collect();
                let val: ArrayRef =
                    Arc::new(Int64Array::from_iter(r.iter().map(|x| x.1.2)));
                let cols = vec![
                    struct_sv(&[key; 32], Some(&pad))?,
                    struct_sv(&ps_v, Some(&pad))?,
                    i64s(r.iter().map(|x| x.0 as i64)),
                    i64s(r.iter().map(|x| x.1.1)),
                    val,
                ];
                Ok(RecordBatch::try_new(sc.clone(), cols)?)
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
    let got = check_bounded_parity(&bs, &["ks", "ts"], &sql, 2 << 20, true).await?;
    let fd: Vec<_> = got
        .iter()
        .flat_map(|b| b.column(5).as_primitive::<Int64Type>().iter())
        .collect();
    assert_eq!(fd, vec![Some(-7), None, Some(-7)]);
    let (ctx, p) = ctx_for(false, &bs, &["ks", "ts"], 2 << 20)?;
    let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
    let mut s = execute_stream(plan.clone(), ctx.task_ctx())?;
    let _ = futures::future::poll_fn(|cx| std::task::Poll::Ready(s.poll_next_unpin(cx)))
        .await;
    drop((s, plan));
    assert_eq!(p.unwrap().reserved(), 0);
    // Incumbent pinned at row 0: wins when no C arrives, superseded & GC'd when C arrives.
    let im = "FIRST(val) AS f0, LAST(val) AS l0, FIRST(ps) AS fp, LAST(ps) AS lp, COUNT(*) AS cnt";
    let isql = sql_mr(
        "PARTITION BY ks ",
        "ks,f0,l0,fp,lp,cnt",
        im,
        "^ (A+ C | A)",
        "A AS tag=1, C AS tag=3",
    );
    for has_c in [false, true] {
        let ibs = mk(&|i| {
            let p = if i == 0 {
                "inc-start-long-payload-24!!"
            } else {
                "later-payload-long-24-byte!"
            };
            (p, if has_c && i == 2047 { 3 } else { 1 }, Some(i as i64))
        })?;
        check_bounded_parity(&ibs, &["ks", "ts"], &isql, 2 << 20, false).await?;
    }
    // 4 short buffered matches followed by a long non-matching tail: early flush keeps memory bounded.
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
    check_bounded_parity(&tail_bs, &["ks", "ts"], &tail_sql, 2 << 20, true).await?;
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
            // Canceling wrapping Decimal128(38,0) sum: 9e37 + 9e37 - 9e37 -> 9e37.
            let dec = Decimal128Array::from_iter(r.clone().map(|i| match i {
                0 | 20000 => Some(BIG_DEC),
                65534 => Some(-BIG_DEC),
                _ => None,
            }))
            .with_precision_and_scale(38, 0)?;
            let cols: [(&str, ArrayRef); 6] = [
                ("ts", i64s(r.clone().map(|i| i as i64))),
                ("v", i64s(r.map(|i| 1 + i64::from(i + 1 == N)))),
                ("i32c", Arc::new(i32c)),
                ("i64c", Arc::new(i64c)),
                ("f64c", Arc::new(f64c)),
                ("dec", Arc::new(dec)),
            ];
            Ok(RecordBatch::try_from_iter(cols)?)
        })
        .collect::<Result<_>>()?;
    let msr = "SUM(A.i32c) AS s32, AVG(A.i32c) AS a32, MIN(A.i32c) AS mn32, MAX(A.i32c) AS mx32, \
               COUNT(A.i32c) AS c32, SUM(i64c) AS s64, AVG(i64c) AS a64, MIN(i64c) AS mn64, \
               MAX(i64c) AS mx64, COUNT(i64c) AS c64, SUM(A.f64c) AS sf, AVG(A.f64c) AS af, \
               MIN(A.f64c) AS mnf, MAX(A.f64c) AS mxf, COUNT(A.f64c) AS cf, \
               SUM(A.dec) AS sd, MIN(A.dec) AS mnd, MAX(A.dec) AS mxd, COUNT(A.dec) AS cd";
    let sel =
        "s32,a32,mn32,mx32,c32,s64,a64,mn64,mx64,c64,sf,af,mnf,mxf,cf,sd,mnd,mxd,cd";
    let sql = sql_mr("", sel, msr, "A+ B", "A AS v = 1, B AS v = 2");
    let got = check_bounded_parity(&bs, &["ts"], &sql, 768 * 1024, true).await?;
    assert_eq!(
        got[0].column(15).as_primitive::<Decimal128Type>().value(0),
        BIG_DEC
    );
    // Float64 NaN/+Inf/-Inf + multi-symbol cycle `(A B)+ C` folding across evicted batches.
    let fv = [
        Some(1.5),
        Some(f64::INFINITY),
        None,
        Some(f64::NEG_INFINITY),
        Some(f64::NAN),
        Some(2.0),
    ];
    let cyc_bs: Vec<_> = (0..16usize)
        .map(|b| {
            let r = b * 4..(b + 1) * 4;
            let vs = i64s(
                r.clone()
                    .map(|i| if i == 63 { 3 } else { 1 + (i as i64 % 2) }),
            );
            let xs = Float64Array::from_iter(r.clone().map(|i| fv[i % fv.len()]));
            let cols: [(&str, ArrayRef); 4] = [
                ("ts", i64s(r.clone().map(|i| i as i64))),
                ("v", vs),
                ("x", Arc::new(xs)),
                ("n", i64s(r.map(|i| i as i64))),
            ];
            Ok(RecordBatch::try_from_iter(cols)?)
        })
        .collect::<Result<_>>()?;
    let cm_s = "SUM(x) AS sx, AVG(x) AS ax, MIN(x) AS mnx, MAX(x) AS mxx, SUM(A.n) AS sa, SUM(B.n) AS sb";
    let cyc_sql = sql_mr(
        "",
        "sx,ax,mnx,mxx,sa,sb",
        cm_s,
        "^ (A B)+ C",
        "A AS v=1, B AS v=2, C AS v=3",
    );
    let (cg, cm) = run_raw(&cyc_bs, &["ts"], &cyc_sql, 0, false).await?;
    let (ce, _) = run_raw(&cyc_bs, &["ts"], &cyc_sql, 0, true).await?;
    assert!(fmt_batches(&cg) == fmt_batches(&ce) && (cm.0, cm.1) == (0, 0));
    // Decimal128 AVG error timing: failing candidate across evicted batches must not overflow.
    let dsql = sql_mr("", "ad", "AVG(A.d) AS ad", "A+ B", "A AS v = 1, B AS v = 2");
    for matches in [false, true] {
        let dbs: Vec<_> = (0..16usize)
            .map(|b| {
                let r = b * 16..(b + 1) * 16;
                let d = Decimal128Array::from(vec![Some(2_000_000_000_000_i128); 16])
                    .with_precision_and_scale(10, 0)?;
                let cols: [(&str, ArrayRef); 3] = [
                    ("ts", i64s(r.clone().map(|i| i as i64))),
                    ("v", i64s(r.map(|i| 1 + i64::from(matches && i == 255)))),
                    ("d", Arc::new(d)),
                ];
                Ok(RecordBatch::try_from_iter(cols)?)
            })
            .collect::<Result<_>>()?;
        let (en, di) = (
            run_raw(&dbs, &["ts"], &dsql, 0, false).await,
            run_raw(&dbs, &["ts"], &dsql, 0, true).await,
        );
        if matches {
            assert!(en.is_err() && di.is_err());
        } else {
            let (rows, dm) = en?;
            assert!(rows.iter().all(|b| b.num_rows() == 0) && dm.0 == 0 && dm.2 > 0);
            assert!(di?.0.iter().all(|b| b.num_rows() == 0));
        }
    }
    Ok(())
}

#[tokio::test]
async fn negative_gates_keep_unsupported_queries_off_pruning() -> Result<()> {
    let it = Arc::new(Field::new("item", DataType::Int64, false));
    let lv_bs: Vec<_> = (0..8i64)
        .map(|b| {
            let (o, s) = (vec![0; 8].into(), vec![1; 8].into());
            let lv: ArrayRef =
                Arc::new(ListViewArray::try_new(it.clone(), o, s, i64s([7]), None)?);
            let cols = [
                ("lv", lv),
                ("ts", i64s(b * 8..b * 8 + 8)),
                ("v", i64s((0..8).map(|j| 1 + i64::from(b == 7 && j == 7)))),
            ];
            Ok(RecordBatch::try_from_iter(cols)?)
        })
        .collect::<Result<_>>()?;
    let all_rows = "SELECT ts, mn FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES MATCH_NUMBER() AS mn \
                    ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN (A+ B) DEFINE A AS v = 1, B AS v = 2)";
    let mk_q = |p, s, m| sql_mr(p, s, m, "A+ B", "A AS v = 1, B AS v = 2");
    let cases = [
        ("all_rows", &["ts"][..], all_rows.to_string()),
        (
            "lv_edge",
            &["ts"][..],
            mk_q("", "fl,cnt", "FIRST(lv) AS fl, COUNT(*) AS cnt"),
        ),
        (
            "lv_pass",
            &["lv", "ts"][..],
            mk_q("PARTITION BY lv ", "lv,cnt", "COUNT(*) AS cnt"),
        ),
        (
            "logical_offset",
            &["ts"][..],
            mk_q("", "fa,cnt", "FIRST(A.v, 1) AS fa, COUNT(*) AS cnt"),
        ),
        (
            "physical_shift",
            &["ts"][..],
            mk_q("", "pa,cnt", "PREV(LAST(A.v), 1) AS pa, COUNT(*) AS cnt"),
        ),
    ];
    for (label, sort, sql) in cases {
        let (g, m) = run_raw(&lv_bs, sort, &sql, 0, false).await?;
        let (e, _) = run_raw(&lv_bs, sort, &sql, 0, true).await?;
        assert_eq!(fmt_batches(&g), fmt_batches(&e), "{label}");
        assert!(m.0 > 0, "{label} must stay gated off: {m:?}");
    }
    Ok(())
}

#[tokio::test]
async fn shadow_frontier_bounded_memory_and_replay_on_general_patterns() -> Result<()> {
    const N: usize = 512 * 256;
    const POOL: usize = 512 * 1024;
    let ni = N as i64;
    let q = |p, d| sql_mr("", "f, cnt", "FIRST(ts) AS f, COUNT(*) AS cnt", p, d);
    async fn chk(
        l: &str,
        s: &str,
        bs: &[RecordBatch],
        e: &[i64],
        mr: usize,
    ) -> Result<()> {
        let (rows, m) = run(bs, &["ts"], s, POOL, false).await?;
        assert!(
            rows == [e] && m.1 <= mr && (mr > 0 || m.0 == 0) && m.2 > 0,
            "{l}: {rows:?} {m:?}"
        );
        assert_eq!(rows, run(bs, &["ts"], s, 0, true).await?.0, "{l}");
        assert!(matches!(
            run(bs, &["ts"], s, POOL, true).await,
            Err(DataFusionError::ResourcesExhausted(_))
        ));
        Ok(())
    }
    let ov_q = q("A B+ C", "A AS v >= 1, B AS v >= 1 AND v <= 2, C AS v = 3");
    let ov_bs = mk3((0..N).map(|i| (if i + 1 == N { 3 } else { 1 }, 0)), 256)?;
    chk("ov_abc", &ov_q, &ov_bs, &[0, ni], 0).await?;
    let (ctx, p) = ctx_for(false, &ov_bs, &["ts"], POOL)?;
    let plan = ctx.sql(&ov_q).await?.create_physical_plan().await?;
    let mut st = execute_stream(plan.clone(), ctx.task_ctx())?;
    let _ = futures::future::poll_fn(|cx| std::task::Poll::Ready(st.poll_next_unpin(cx)))
        .await;
    drop((st, plan));
    assert_eq!(p.unwrap().reserved(), 0);

    let rbs = mk3(
        (0..N).map(|i| (if i + 1 == N { 0 } else { 1 + (i % 2) as i64 }, 0)),
        256,
    )?;
    let rep_q = q("(A+ B)+", "A AS v = 1, B AS v = 2");
    chk("ab_rep", &rep_q, &rbs, &[0, ni - 2], 0).await?;

    let lag_q = q("(A+ B) | (A C)", "A AS v = 1, B AS v = 2, C AS v = 3");
    chk("lag1", &lag_q, &ov_bs, &[ni - 2, 2], 512).await?;
    for ch in [1, 2, 3] {
        let s = mk3([(1, 0), (1, 0), (3, 0)], ch)?;
        assert_eq!(run(&s, &["ts"], &lag_q, 0, false).await?.0, [[1, 2]]);
    }

    let ni_q = q(
        "A+ B+ C",
        "A AS v = 1 OR v = 4, B AS v = 2 OR v = 4, C AS v = 3",
    );
    let tbs = mk3(
        (0..N).map(|i| (2 - i64::from(i < N / 2) + i64::from(i + 1 == N), 0)),
        256,
    )?;
    chk("no_imp", &ni_q, &tbs, &[0, ni], 0).await
}

#[tokio::test]
async fn shadow_frontier_adversarial_soundness_witnesses() -> Result<()> {
    let bits = |ns: &[&str]| {
        ns.iter()
            .enumerate()
            .map(|(i, n)| format!("{n} AS (v / {}) % 2 = 1", 1i64 << i))
            .collect::<Vec<_>>()
            .join(", ")
    };
    async fn chk(
        l: &str,
        p: &str,
        d: &str,
        vs: &[i64],
        exp: &[(i64, i64)],
    ) -> Result<()> {
        let sql = sql_mr("", "f, cnt", "FIRST(ts) AS f, COUNT(*) AS cnt", p, d);
        let exp: Vec<Vec<i64>> = exp.iter().map(|&(f, c)| vec![f, c]).collect();
        for ch in [1, 2, 3, 5] {
            let bs = mk3(vs.iter().map(|&v| (v, 0)), ch)?;
            let a =
                rows_i64(&run_raw_opts(&bs, &["ts"], &sql, 0, false, Some(1)).await?.0);
            let b =
                rows_i64(&run_raw_opts(&bs, &["ts"], &sql, 0, true, Some(1)).await?.0);
            assert!(a == b && a == exp, "{l} ch={ch}: got={a:?} ref={b:?}");
        }
        Ok(())
    }
    let (a, b, c, d, e, f, abc) = (1, 2, 4, 8, 16, 32, 7);
    let (d3, d6, dx) = (
        bits(&["A", "B", "C"]),
        bits(&["A", "B", "C", "D", "E", "F"]),
        bits(&["X", "U", "C", "T"]),
    );
    let s1x = [a, a | b, a, a | c, a, a, a, a, a, a, 0];
    let s1t = [a, a | b, a, a | c, a, a, a, a, a, a, abc];
    let s2x = [a, a, a | b, a, a, a, a, a, a, 0];
    let s2t = [a, a, a | b, a, a, a, a, a, a, abc];
    let (w1, w2, w3, w4) = (
        [a, b | d, b | e, f],
        [1, 2, 2, 2, 4],
        [a, a | b, a | b, 0],
        [1, 2, 2, 2, 0],
    );
    let dj = "A AS v=1, B AS v=2, C AS v=3";
    let (e3, e4) = (&[(0, 1), (1, 1), (2, 1)][..], &[(1, 1), (2, 1), (3, 1)][..]);
    let p2 = "X U C | X U U C | X U+ T | U C";
    chk("cut_e", "A B+ C | D E F", &d6, &w1, &[(1, 3)]).await?;
    chk("no_coal", p2, &dx, &w2, &[(3, 2)]).await?;
    chk("cutoff", "(A B+ C) | A | (A B+)", &d3, &w3, e3).await?;
    chk("sticky", "A B* C | B", dj, &w4, e4).await?;
    chk("ap_x", "(A+ B) | (A+ C)", &d3, &s1x, &[(0, 2), (2, 2)]).await?;
    chk("ap_t", "(A+ B) | (A+ C)", &d3, &s1t, &[(0, 11)]).await?;
    chk("ab_x", "(A B) | (A+ C)", &d3, &s2x, &[(1, 2)]).await?;
    chk("ab_t", "(A B) | (A+ C)", &d3, &s2t, &[(0, 10)]).await?;
    // Bounded-jump sub-window (`candidate_end < read_end_row`): match starts at row 10.
    let mut jv = vec![a; 512];
    (jv[10], jv[11], jv[12]) = (a | b, b | c, e);
    let jbs = mk3(jv.into_iter().map(|v| (v, 0)), 256)?;
    let d5 = bits(&["A", "B", "C", "D", "E"]);
    let jq = sql_mr(
        "",
        "f, cnt",
        "FIRST(ts) AS f, COUNT(*) AS cnt",
        "(A B C+ D) | (A B E)",
        &d5,
    );
    assert_eq!(run(&jbs, &["ts"], &jq, 0, false).await?.0, [[10, 3]]);
    assert_eq!(run(&jbs, &["ts"], &jq, 0, true).await?.0, [[10, 3]]);
    // Unqualified FIRST/LAST(CLASSIFIER()) on `(A+ B)+` keeps symbol runs.
    let cbs = mk3([1, 2, 1, 1, 2, 0, 1, 2].into_iter().map(|v| (v, 0)), 4)?;
    let cm = "FIRST(CLASSIFIER()) AS fc, LAST(CLASSIFIER()) AS lc, COUNT(*) AS cnt";
    let cq = sql_mr("", "fc, lc, cnt", cm, "(A+ B)+", "A AS v=1, B AS v=2");
    let g = fmt_batches(&run_raw(&cbs, &["ts"], &cq, 0, false).await?.0);
    assert_eq!(
        g,
        fmt_batches(&run_raw(&cbs, &["ts"], &cq, 0, true).await?.0)
    );
    Ok(())
}
