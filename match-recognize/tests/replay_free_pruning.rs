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
    let mut mr = MatchRecognizeConfig::default();
    mr.diagnostics.disable_replay_free_advance = off;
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

async fn run(
    bs: &[RecordBatch],
    sort: &[&str],
    sql: &str,
    cap: usize,
    off: bool,
) -> Result<(Vec<Vec<i64>>, Replay)> {
    let (ctx, pool) = ctx_for(off, bs, sort, cap)?;
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let res = collect(plan.clone(), ctx.task_ctx()).await;
    let m = metrics(&plan);
    drop(plan);
    if let Some(p) = &pool {
        assert_eq!(p.reserved(), 0, "pool leaked bytes");
    }
    let mut rows = Vec::new();
    for b in res? {
        let cs: Vec<_> = (0..b.num_columns())
            .map(|c| b.column(c).as_primitive::<Int64Type>())
            .collect();
        rows.extend((0..b.num_rows()).map(|i| cs.iter().map(|c| c.value(i)).collect()));
    }
    Ok((rows, m))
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
        let mut sv = StringViewBuilder::new();
        for s in rows.iter().map(|r| r.0).chain(pad) {
            sv.append_value(s);
        }
        let sv_a: ArrayRef = Arc::new(sv.finish().slice(0, rows.len()));
        let sf = Fields::from(vec![Field::new("s", DataType::Utf8View, false)]);
        let ks: ArrayRef = Arc::new(StructArray::try_new(sf, vec![sv_a], None)?);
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
