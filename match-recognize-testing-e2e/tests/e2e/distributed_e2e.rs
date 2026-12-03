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

//! In-process multi-worker `datafusion-distributed` end-to-end differential tests.
//!
//! Spawns 4 isolated in-memory gRPC workers connected over `tokio::io::duplex`
//! channels (zero TCP ports) and compares single-node `MATCH_RECOGNIZE` execution
//! against 4-worker distributed execution across operator modes, shuffle strategies,
//! dynamic task counts, config-header propagation, worker disk spilling, `LIMIT`
//! cancellation, and distributed `EXPLAIN ANALYZE`.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::array::{Float64Array, Int64Array, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::common::DataFusionError;
use datafusion::error::Result;
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion::execution::memory_pool::FairSpillPool;
use datafusion::execution::runtime_env::{RuntimeEnv, RuntimeEnvBuilder};
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::parquet::file::properties::WriterProperties;
use datafusion::physical_expr::Partitioning;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::operator_statistics::StatisticsRegistry;
use datafusion::physical_plan::{
    Distribution, ExecutionPlan, ExecutionPlanProperties, collect,
};
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use datafusion_distributed::{
    BroadcastExec, ChannelResolver, DesiredTaskCountEvent, DesiredTaskCountEventResponse,
    DistributedExt, NetworkBroadcastExec, SessionStateBuilderExt, Worker, WorkerChannel,
    WorkerQueryContext, WorkerResolver, display_plan_ascii, grpc,
};
use datafusion_match_recognize::{
    MatchRecognizeConfig, advanced, new_match_recognize_context,
};
use futures::TryStreamExt;
use hyper_util::rt::TokioIo;
use tempfile::TempDir;
use tokio::io::DuplexStream;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::transport::{Endpoint, Server};
use url::Url;

const NUM_WORKERS: usize = 4;

#[derive(Clone)]
struct InMemoryChannelResolver {
    channels: Arc<HashMap<Url, grpc::BoxCloneSyncChannel>>,
}

#[async_trait]
impl ChannelResolver for InMemoryChannelResolver {
    async fn get_worker_client_for_url(
        &self,
        url: &Url,
    ) -> Result<Box<dyn WorkerChannel>, DataFusionError> {
        let channel = self.channels.get(url).ok_or_else(|| {
            DataFusionError::Execution(format!("Unknown in-memory worker URL: {url}"))
        })?;
        Ok(grpc::create_worker_client(channel.clone()))
    }
}

#[derive(Clone)]
struct InMemoryWorkerResolver {
    urls: Vec<Url>,
}

impl WorkerResolver for InMemoryWorkerResolver {
    fn get_urls(&self) -> Result<Vec<Url>, DataFusionError> {
        Ok(self.urls.clone())
    }
}

struct DistributedCluster {
    urls: Vec<Url>,
    channels: InMemoryChannelResolver,
    handles: Vec<JoinHandle<()>>,
    _spill_dirs: Vec<TempDir>,
}

impl DistributedCluster {
    fn new(worker_memory_limit_bytes: Option<usize>) -> Result<Self> {
        let mut urls = Vec::with_capacity(NUM_WORKERS);
        let mut channel_map = HashMap::with_capacity(NUM_WORKERS);
        let mut receivers = Vec::with_capacity(NUM_WORKERS);
        let mut spill_dirs = Vec::with_capacity(NUM_WORKERS);
        let mut runtime_envs: Vec<Option<Arc<RuntimeEnv>>> =
            Vec::with_capacity(NUM_WORKERS);

        for i in 0..NUM_WORKERS {
            let url = Url::parse(&format!("http://worker-{i}:50051"))
                .expect("valid synthetic worker URL");
            let (tx, rx) = mpsc::unbounded_channel::<std::io::Result<DuplexStream>>();
            let channel = Endpoint::from_shared(url.to_string())
                .expect("valid tonic endpoint")
                .connect_with_connector_lazy(tower::service_fn(move |_| {
                    let tx = tx.clone();
                    async move {
                        let (client, server) = tokio::io::duplex(2 * 1024 * 1024);
                        tx.send(Ok(server)).map_err(|err| {
                            std::io::Error::new(
                                std::io::ErrorKind::BrokenPipe,
                                err.to_string(),
                            )
                        })?;
                        Ok::<_, std::io::Error>(TokioIo::new(client))
                    }
                }));
            channel_map.insert(url.clone(), grpc::BoxCloneSyncChannel::new(channel));
            urls.push(url);
            receivers.push(rx);

            if let Some(limit_bytes) = worker_memory_limit_bytes {
                let dir = TempDir::new().map_err(|e| {
                    DataFusionError::Execution(format!("create spill tempdir: {e}"))
                })?;
                let disk_manager = DiskManagerBuilder::default().with_mode(
                    DiskManagerMode::Directories(vec![dir.path().to_path_buf()]),
                );
                let env = Arc::new(
                    RuntimeEnvBuilder::new()
                        .with_memory_pool(Arc::new(FairSpillPool::new(limit_bytes)))
                        .with_disk_manager_builder(disk_manager)
                        .build()?,
                );
                spill_dirs.push(dir);
                runtime_envs.push(Some(env));
            } else {
                runtime_envs.push(None);
            }
        }

        let channels = InMemoryChannelResolver {
            channels: Arc::new(channel_map),
        };
        let mut handles = Vec::with_capacity(NUM_WORKERS);
        for (rx, runtime_env) in receivers.into_iter().zip(runtime_envs) {
            let resolver = channels.clone();
            let worker = Worker::from_session_builder(move |ctx: WorkerQueryContext| {
                let resolver = resolver.clone();
                let runtime_env = runtime_env.clone();
                async move {
                    let mut builder = ctx
                        .builder
                        .with_distributed_channel_resolver(resolver)
                        .with_distributed_option_extension_from_headers::<MatchRecognizeConfig>(
                            &ctx.headers,
                        )?;
                    if let Some(env) = runtime_env {
                        builder = builder.with_runtime_env(env);
                    }
                    let mut state = builder.build();
                    if let Some(limit_bytes) = worker_memory_limit_bytes {
                        let reservation = (limit_bytes / 8).clamp(64 * 1024, 256 * 1024);
                        *state.config_mut() = state
                            .config()
                            .clone()
                            .with_batch_size(64)
                            .with_sort_spill_reservation_bytes(reservation)
                            .with_sort_in_place_threshold_bytes(32 * 1024);
                    }
                    advanced::register_worker_state(&mut state)?;
                    Ok(state)
                }
            });
            let incoming = UnboundedReceiverStream::new(rx);
            handles.push(tokio::spawn(async move {
                let _ = Server::builder()
                    .add_service(worker.into_worker_server())
                    .serve_with_incoming(incoming)
                    .await;
            }));
        }

        Ok(Self {
            urls,
            channels,
            handles,
            _spill_dirs: spill_dirs,
        })
    }

    fn worker_resolver(&self) -> InMemoryWorkerResolver {
        InMemoryWorkerResolver {
            urls: self.urls.clone(),
        }
    }

    fn channel_resolver(&self) -> InMemoryChannelResolver {
        self.channels.clone()
    }
}

impl Drop for DistributedCluster {
    fn drop(&mut self) {
        for handle in &self.handles {
            handle.abort();
        }
    }
}

#[derive(Clone)]
struct DistOptions {
    mr_config: MatchRecognizeConfig,
    target_partitions: usize,
    two_step_threshold: usize,
    dynamic_task_count: bool,
    batch_size: Option<usize>,
    statistics_registry: Option<StatisticsRegistry>,
}

impl Default for DistOptions {
    fn default() -> Self {
        Self {
            mr_config: MatchRecognizeConfig::default(),
            target_partitions: 2,
            two_step_threshold: 50,
            dynamic_task_count: false,
            batch_size: None,
            statistics_registry: None,
        }
    }
}

fn build_single_node_ctx(mr_config: MatchRecognizeConfig) -> Result<SessionContext> {
    let mut cfg = SessionConfig::new().with_target_partitions(4);
    cfg.options_mut().extensions.insert(mr_config);
    new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(cfg),
    )
}

fn is_broadcast_child(child: &dyn ExecutionPlan) -> bool {
    if child.is::<BroadcastExec>() || child.is::<NetworkBroadcastExec>() {
        return true;
    }
    child
        .downcast_ref::<CoalescePartitionsExec>()
        .is_some_and(|coalesce| {
            coalesce.fetch().is_none()
                && (coalesce.input().is::<BroadcastExec>()
                    || coalesce.input().is::<NetworkBroadcastExec>())
        })
}

/// Pin stages containing `SinglePartition` operators (except broadcast-join
/// build children), unshuffled `KeyPartitioned` operators (where DataFusion
/// omitted a local shuffle because the leaf scan has 1 partition), or
/// 1-partition operators with an absorbed global `LIMIT` (`fetch().is_some()`)
/// to a single task so `datafusion-distributed` does not split rows or multiply
/// limits across workers.
fn distribution_task_count_guard(
    ev: DesiredTaskCountEvent<'_>,
) -> Option<Result<DesiredTaskCountEventResponse>> {
    let reqs = ev.plan.input_distribution_requirements();
    let needs_single_task =
        reqs.per_child_distributions()
            .zip(ev.plan.children())
            .any(|(dist, child)| match dist {
                Distribution::SinglePartition => !is_broadcast_child(child.as_ref()),
                Distribution::KeyPartitioned(_) => {
                    !matches!(child.output_partitioning(), Partitioning::Hash(_, _))
                }
                Distribution::UnspecifiedDistribution => false,
                #[allow(deprecated)]
                Distribution::HashPartitioned(_) => {
                    !matches!(child.output_partitioning(), Partitioning::Hash(_, _))
                }
            });
    let absorbs_global_limit =
        ev.plan.fetch().is_some() && ev.plan.output_partitioning().partition_count() <= 1;
    (needs_single_task || absorbs_global_limit)
        .then(|| Ok(DesiredTaskCountEventResponse::exactly_one()))
}

fn build_distributed_ctx(
    cluster: &DistributedCluster,
    opts: &DistOptions,
) -> Result<SessionContext> {
    let mut cfg = SessionConfig::new().with_target_partitions(opts.target_partitions);
    if let Some(batch_size) = opts.batch_size {
        cfg = cfg.with_batch_size(batch_size);
    }
    let mut base_builder = SessionStateBuilder::new()
        .with_default_features()
        .with_config(cfg);
    if let Some(registry) = opts.statistics_registry.clone() {
        base_builder = base_builder.with_statistics_registry(registry);
    }
    // Install MATCH_RECOGNIZE components BEFORE `.with_distributed_planner()`
    // so the distributed query planner wraps `MatchRecognizeQueryPlanner`.
    let mut builder = advanced::configure_builder(base_builder)
        .with_distributed_worker_resolver(cluster.worker_resolver())
        .with_distributed_channel_resolver(cluster.channel_resolver())
        .with_distributed_planner()
        .with_distributed_desired_task_count_handler(distribution_task_count_guard)
        .with_distributed_option_extension(opts.mr_config.clone())
        .with_distributed_metrics_collection(true)?
        .with_distributed_file_scan_config_bytes_per_partition(1)?
        .with_distributed_two_step_shuffle_fanout_threshold(opts.two_step_threshold)?;
    if opts.dynamic_task_count {
        builder = builder
            .with_distributed_dynamic_task_count(true)?
            .with_distributed_dynamic_bytes_per_partition(1)?;
    }
    let mut state = builder.build();
    advanced::register_state(&mut state)?;
    let ctx = SessionContext::new_with_state(state);
    advanced::register_optimizer_rules(&ctx);
    Ok(ctx)
}

fn write_parquet_shards(
    dir: &Path,
    schema: &SchemaRef,
    shards: Vec<RecordBatch>,
) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|e| {
        DataFusionError::Execution(format!("mkdir {}: {e}", dir.display()))
    })?;
    for (idx, batch) in shards.into_iter().enumerate() {
        let path = dir.join(format!("part-{idx:02}.parquet"));
        let file = File::create(&path).map_err(|e| {
            DataFusionError::Execution(format!("create {}: {e}", path.display()))
        })?;
        let mut writer = ArrowWriter::try_new(file, Arc::clone(schema), None)?;
        writer.write(&batch)?;
        writer.close()?;
    }
    Ok(())
}

struct ParquetFixtures {
    _dir: TempDir,
    events_dir: PathBuf,
    float_events_dir: PathBuf,
    series_dir: PathBuf,
    skewed_sorted_dir: PathBuf,
}

impl ParquetFixtures {
    fn create() -> Result<Self> {
        let dir = TempDir::new()
            .map_err(|e| DataFusionError::Execution(format!("create tempdir: {e}")))?;

        // 1. events: 16 keys * 8 rows interleaved across 4 Parquet files.
        let events_dir = dir.path().join("events");
        let events_schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("ts", DataType::Int64, false),
            Field::new("val", DataType::Int64, true),
            Field::new("tag", DataType::Utf8, true),
        ]));
        let template = [
            (1, Some(10), Some("start")),
            (2, Some(25), Some("up_err")),
            (3, Some(40), Some("peak")),
            (4, Some(30), Some("down_warn")),
            (5, Some(15), Some("dip")),
            (6, Some(35), Some("rise_err")),
            (7, Some(50), Some("top")),
            (8, None, None),
        ];
        type EventRow = (i64, i64, Option<i64>, Option<&'static str>);
        let mut shard_rows: [Vec<EventRow>; 4] = Default::default();
        for k in 1..=16_i64 {
            for (step, (ts, val, tag)) in template.into_iter().enumerate() {
                shard_rows[((k as usize) + step) % 4].push((
                    k,
                    ts,
                    val.map(|v| v + k),
                    tag,
                ));
            }
        }
        let event_shards = shard_rows
            .into_iter()
            .map(|rows| {
                Ok(RecordBatch::try_new(
                    Arc::clone(&events_schema),
                    vec![
                        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))),
                        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1))),
                        Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.2))),
                        Arc::new(StringArray::from_iter(rows.iter().map(|r| r.3))),
                    ],
                )?)
            })
            .collect::<Result<Vec<_>>>()?;
        write_parquet_shards(&events_dir, &events_schema, event_shards)?;

        // 2. float_events: -0.0/+0.0 and distinct NaN payloads split across 4 files.
        let float_events_dir = dir.path().join("float_events");
        let float_schema = Arc::new(Schema::new(vec![
            Field::new("fk", DataType::Float64, true),
            Field::new("ts", DataType::Int64, false),
            Field::new("val", DataType::Int64, false),
        ]));
        let nan1 = f64::from_bits(0x7ff8_0000_0000_0001);
        let nan2 = f64::from_bits(0xfff8_0000_0000_0002);
        let float_shards = [
            vec![(Some(-0.0), 1, 10), (Some(nan1), 1, 100), (None, 1, 5)],
            vec![(Some(0.0), 2, 20), (Some(nan2), 2, 200), (None, 2, 15)],
            vec![(Some(-0.0), 3, 30), (Some(nan1), 3, 300), (Some(1.5), 1, 7)],
            vec![(Some(0.0), 4, 40), (Some(nan2), 4, 400), (Some(1.5), 2, 14)],
        ]
        .into_iter()
        .map(|rows| {
            Ok(RecordBatch::try_new(
                Arc::clone(&float_schema),
                vec![
                    Arc::new(Float64Array::from_iter(rows.iter().map(|r| r.0))),
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1))),
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.2))),
                ],
            )?)
        })
        .collect::<Result<Vec<_>>>()?;
        write_parquet_shards(&float_events_dir, &float_schema, float_shards)?;

        // 3. series: 64 rows across 4 Parquet shards for unpartitioned Halo.
        let series_dir = dir.path().join("series");
        let series_schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("val", DataType::Int64, false),
        ]));
        let series_shards = (0..4_i64)
            .map(|shard| {
                let tss: Vec<i64> = (0..16).map(|j| shard * 16 + j + 1).collect();
                let vals: Vec<i64> = tss
                    .iter()
                    .map(|&ts| [2, 5, 25, 35][(ts as usize) % 4])
                    .collect();
                Ok(RecordBatch::try_new(
                    Arc::clone(&series_schema),
                    vec![
                        Arc::new(Int64Array::from(tss)),
                        Arc::new(Int64Array::from(vals)),
                    ],
                )?)
            })
            .collect::<Result<Vec<_>>>()?;
        write_parquet_shards(&series_dir, &series_schema, series_shards)?;

        // 3b. skewed_sorted: 4 pre-sorted files with heavy-hitter skew (~78% hot (1,10),
        // ~22% cold (2,20), 1024 total rows) in (k1 ASC, k2 ASC, ts ASC) order.
        let skewed_sorted_dir = dir.path().join("skewed_sorted");
        let skewed_schema = Arc::new(Schema::new(vec![
            Field::new("k1", DataType::Int64, false),
            Field::new("k2", DataType::Int64, false),
            Field::new("ts", DataType::Int64, false),
            Field::new("val", DataType::Int64, false),
        ]));
        let skewed_shards = (0..4_i64)
            .map(|shard| {
                let rows: Vec<_> = (0..200_i64)
                    .map(|j| {
                        let ts = shard * 200 + j + 1;
                        (1, 10, ts, if ts % 2 == 0 { 5 } else { 25 })
                    })
                    .chain((0..56_i64).map(|j| {
                        let ts = shard * 56 + j + 1;
                        (2, 20, ts, if ts % 2 == 0 { 5 } else { 30 })
                    }))
                    .collect();
                Ok(RecordBatch::try_new(
                    Arc::clone(&skewed_schema),
                    vec![
                        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))),
                        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1))),
                        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.2))),
                        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.3))),
                    ],
                )?)
            })
            .collect::<Result<Vec<_>>>()?;
        write_parquet_shards(&skewed_sorted_dir, &skewed_schema, skewed_shards)?;

        Ok(Self {
            _dir: dir,
            events_dir,
            float_events_dir,
            series_dir,
            skewed_sorted_dir,
        })
    }

    async fn register_all(&self, ctx: &SessionContext) -> Result<()> {
        for (name, path) in [
            ("events", &self.events_dir),
            ("float_events", &self.float_events_dir),
            ("series", &self.series_dir),
        ] {
            ctx.register_parquet(
                name,
                path.to_str().expect("utf8 path"),
                ParquetReadOptions::default(),
            )
            .await?;
        }
        ctx.register_parquet(
            "skewed_sorted",
            self.skewed_sorted_dir.to_str().expect("utf8 path"),
            ParquetReadOptions::default().file_sort_order(vec![
                vec![
                    datafusion::prelude::col("k1").sort(true, false),
                    datafusion::prelude::col("k2").sort(true, false),
                    datafusion::prelude::col("ts").sort(true, false),
                ],
                vec![
                    datafusion::prelude::col("k1").sort(true, false),
                    datafusion::prelude::col("ts").sort(true, false),
                ],
            ]),
        )
        .await?;
        Ok(())
    }
}

fn normalize_batches(batches: &[RecordBatch], sort_rows: bool) -> Result<Vec<String>> {
    let mut lines: Vec<String> = pretty_format_batches(batches)?
        .to_string()
        .lines()
        .map(ToString::to_string)
        .collect();
    if sort_rows && lines.len() > 4 {
        let end = lines.len() - 1;
        lines[3..end].sort();
    }
    Ok(lines)
}

async fn collect_sql(ctx: &SessionContext, sql: &str) -> Result<Vec<RecordBatch>> {
    ctx.sql(sql)
        .await?
        .execute_stream()
        .await?
        .try_collect()
        .await
}

async fn assert_distributed_parity(
    single_ctx: &SessionContext,
    dist_ctx: &SessionContext,
    sql: &str,
    expected_dist_plan_substrings: &[&str],
    sort_rows: bool,
) -> Result<String> {
    let dist_plan = dist_ctx.sql(sql).await?.create_physical_plan().await?;
    let dist_plan_ascii = display_plan_ascii(dist_plan.as_ref(), false);
    assert!(
        dist_plan_ascii.contains("NetworkShuffleExec")
            || dist_plan_ascii.contains("NetworkCoalesceExec"),
        "expected distributed multi-stage plan:\n{sql}\n\nPlan:\n{dist_plan_ascii}"
    );
    for needle in expected_dist_plan_substrings {
        assert!(
            dist_plan_ascii.contains(needle),
            "plan missing '{needle}' for:\n{sql}\n\nPlan:\n{dist_plan_ascii}"
        );
    }

    let expected = normalize_batches(&collect_sql(single_ctx, sql).await?, sort_rows)?;
    let actual =
        normalize_batches(&collect(dist_plan, dist_ctx.task_ctx()).await?, sort_rows)?;
    assert_eq!(
        actual, expected,
        "single-node vs distributed mismatch:\n{sql}\n\nPlan:\n{dist_plan_ascii}"
    );
    Ok(dist_plan_ascii)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn distributed_operators_windows_and_explain_analyze_match_single_node()
-> Result<()> {
    let fixtures = ParquetFixtures::create()?;
    let cluster = DistributedCluster::new(None)?;
    let single_ctx = build_single_node_ctx(MatchRecognizeConfig::default())?;
    let dist_ctx = build_distributed_ctx(&cluster, &DistOptions::default())?;
    fixtures.register_all(&single_ctx).await?;
    fixtures.register_all(&dist_ctx).await?;

    let net_mr: &[&str] = &["NetworkShuffleExec", "MatchRecognizePatternExec"];
    let net_win: &[&str] = &[
        "NetworkShuffleExec",
        "MatchRecognizePatternExec",
        "StreamingMatchWindowExec",
    ];
    let net_prune: &[&str] = &[
        "NetworkShuffleExec",
        "MatchRecognizePatternExec",
        "HashGroupedOrderExec",
        "prune=[packed_comparisons=",
    ];

    // One focused query per distinct distributed operator / shuffle boundary
    // (exhaustive wire-format variants live in `match-recognize/tests/proto_roundtrip.rs`).
    let cases: &[(&str, &str, &[&str], bool)] = &[
        // Static DEFINEs + HashGroupedOrderExec + narrowed payload + ClassifiedPartitionFilter pruning
        (
            "static_hgo_packed_prune",
            "WITH src AS (SELECT k, ts, val, 'const_env' AS c_env FROM events)
             SELECT k, mn, cnt, first_ts, last_val FROM src MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS cnt, FIRST(ts) AS first_ts, LAST(val) AS last_val
                 ONE ROW PER MATCH PATTERN (A B+)
                 DEFINE A AS val < 25 AND c_env = 'const_env', B AS val >= 25
             ) ORDER BY k, mn",
            net_prune,
            false,
        ),
        // Incremental VM + physical expr fallback + Deferred (NEXT + ordered/distinct agg)
        (
            "incremental_and_deferred",
            "SELECT k, mn, cnt, max_v, tags_arr FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS cnt, MAX(val) AS max_v, ARRAY_AGG(tag ORDER BY ts) AS tags_arr
                 ONE ROW PER MATCH PATTERN (A B+ C)
                 DEFINE A AS val < NEXT(val) AND (tag LIKE '%start%' OR char_length(coalesce(tag, '')) > 0),
                        B AS val > PREV(val) AND COUNT(DISTINCT tag) >= 1 AND array_length(ARRAY_AGG(val ORDER BY ts DESC)) >= 1,
                        C AS val < PREV(val)
             ) ORDER BY k, mn",
            net_mr,
            false,
        ),
        // StreamingMatchWindowExec (causal SUM/FIRST + lookahead NEXT + WITH UNMATCHED ROWS)
        (
            "streaming_window_causal_next",
            "SELECT k, ts, mn, cls, run_sum, first_v, next_v FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls, SUM(val) AS run_sum,
                          FIRST(val) AS first_v, NEXT(val, 1) AS next_v
                 ALL ROWS PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val > PREV(val)
             ) ORDER BY k, ts",
            net_win,
            false,
        ),
        (
            "streaming_window_unmatched",
            "SELECT k, ts, mn, cls, run_b_sum FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls, SUM(B.val) AS run_b_sum
                 ALL ROWS PER MATCH WITH UNMATCHED ROWS PATTERN (A B+)
                 DEFINE A AS val < 25, B AS val > PREV(val)
             ) ORDER BY k, ts",
            net_win,
            false,
        ),
        // Fallback FilteredWindowAggExec preserving AggregateExpr FILTER clauses across workers
        (
            "fallback_filtered_symbol_aggs",
            "SELECT k, ts, mn, rcd_b, cnt_b, tags_b FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, COUNT(DISTINCT B.val) AS rcd_b,
                          COUNT(B.*) AS cnt_b, ARRAY_AGG(B.tag) AS tags_b
                 ALL ROWS PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val >= 25
             ) ORDER BY k, ts",
            net_mr,
            false,
        ),
        (
            "fallback_filtered_unmatched",
            "SELECT k, ts, mn, rcd FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn, COUNT(DISTINCT val) AS rcd
                 ALL ROWS PER MATCH WITH UNMATCHED ROWS PATTERN (A B) DEFINE A AS val < 25, B AS val >= 25
             ) ORDER BY k, ts",
            net_mr,
            false,
        ),
        (
            "fallback_filtered_final_window_agg",
            "SELECT k, ts, __mr_match_number,
                    SUM(val) FILTER (WHERE cls = 'B') OVER (
                        PARTITION BY k, __mr_match_number ORDER BY ts
                        ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
                    ) AS f_sum_b,
                    COUNT(DISTINCT val) FILTER (WHERE cls = 'B') OVER (
                        PARTITION BY k, __mr_match_number ORDER BY ts
                        ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
                    ) AS f_cd_b
             FROM (
                 SELECT k, ts, val, cls, mn AS __mr_match_number FROM events MATCH_RECOGNIZE (
                     PARTITION BY k ORDER BY ts
                     MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls
                     ALL ROWS PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val >= 25
                 )
             ) ORDER BY k, ts",
            &["NetworkShuffleExec", "MatchRecognizePatternExec", " WindowAggExec:"],
            false,
        ),
        // Float PARTITION BY (-0.0/+0.0/distinct NaNs/NULL split across 4 files)
        (
            "float_partition_by",
            "SELECT fk, mn, cnt, sum_v FROM float_events MATCH_RECOGNIZE (
                 PARTITION BY fk ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS cnt, SUM(val) AS sum_v
                 ONE ROW PER MATCH PATTERN (A+) DEFINE A AS val > 0
             )",
            &[
                "NetworkShuffleExec",
                "MatchRecognizePatternExec",
                "HashGroupedOrderExec",
                "__mr_partition_float_key",
            ],
            true,
        ),
        // LIMIT early cancellation across distributed workers
        (
            "limit_early_cancel",
            "SELECT k, ts, mn, cls FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls
                 ALL ROWS PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val >= 25
             ) ORDER BY k, ts LIMIT 5",
            net_mr,
            false,
        ),
    ];

    for (label, sql, needles, sort_rows) in cases {
        assert_distributed_parity(&single_ctx, &dist_ctx, sql, needles, *sort_rows)
            .await
            .map_err(|e| DataFusionError::Execution(format!("{label}: {e}")))?;
    }

    // Distributed EXPLAIN ANALYZE metrics propagation.
    let analyze = pretty_format_batches(
        &collect_sql(
            &dist_ctx,
            "EXPLAIN ANALYZE SELECT k, ts, mn, run_sum FROM events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn, SUM(val) AS run_sum
                 ALL ROWS PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val > PREV(val)
             ) ORDER BY k, ts",
        )
        .await?,
    )?
    .to_string();
    for needle in [
        "Plan with Metrics",
        "NetworkShuffleExec",
        "HashGroupedOrderExec",
        "MatchRecognizePatternExec",
        "StreamingMatchWindowExec",
        "output_rows=",
    ] {
        assert!(
            analyze.contains(needle),
            "EXPLAIN ANALYZE missing '{needle}':\n{analyze}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn distributed_halo_buffer_and_shuffle_modes_match_single_node() -> Result<()> {
    let fixtures = ParquetFixtures::create()?;
    let cluster = DistributedCluster::new(None)?;

    // 1. Unpartitioned Halo + MatchRecognizeBufferExec.
    let mut mr = MatchRecognizeConfig::default();
    mr.scheduler.parallel_no_partition_min_rows_per_task = 4;
    let halo_single = build_single_node_ctx(mr.clone())?;
    let halo_dist = build_distributed_ctx(
        &cluster,
        &DistOptions {
            mr_config: mr,
            target_partitions: 4,
            ..Default::default()
        },
    )?;
    fixtures.register_all(&halo_single).await?;
    fixtures.register_all(&halo_dist).await?;

    assert_distributed_parity(
        &halo_single,
        &halo_dist,
        "SELECT mn, first_ts, last_val FROM series MATCH_RECOGNIZE (
             ORDER BY ts MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(val) AS last_val
             ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
         ) ORDER BY mn",
        &[
            "HaloChunkExec",
            "HaloFinalizeExec: renumber_match_number=true",
            "MatchRecognizePatternExec",
        ],
        false,
    )
    .await?;

    assert_distributed_parity(
        &halo_single,
        &halo_dist,
        "SELECT k, ts, mn FROM events MATCH_RECOGNIZE (
             PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn
             ALL ROWS PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val >= 25
         ) ORDER BY k, ts",
        &[
            "NetworkShuffleExec",
            "MatchRecognizeBufferExec",
            "MatchRecognizePatternExec",
        ],
        false,
    )
    .await?;

    // 2. SinglePhase, TwoPhase, and dynamic task count (AQE) shuffle modes.
    let single_ctx = build_single_node_ctx(MatchRecognizeConfig::default())?;
    fixtures.register_all(&single_ctx).await?;
    let sql = "SELECT k, mn, cnt, sum_v FROM events MATCH_RECOGNIZE (
                   PARTITION BY k ORDER BY ts
                   MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS cnt, SUM(val) AS sum_v
                   ONE ROW PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val > PREV(val)
               ) ORDER BY k, mn";
    for (label, two_step_threshold) in [("SinglePhase", usize::MAX), ("TwoPhase", 1)] {
        let dist_ctx = build_distributed_ctx(
            &cluster,
            &DistOptions {
                two_step_threshold,
                ..Default::default()
            },
        )?;
        fixtures.register_all(&dist_ctx).await?;
        assert_distributed_parity(
            &single_ctx,
            &dist_ctx,
            sql,
            &["NetworkShuffleExec", "MatchRecognizePatternExec"],
            false,
        )
        .await
        .map_err(|e| DataFusionError::Execution(format!("{label}: {e}")))?;
    }

    let aqe_ctx = build_distributed_ctx(
        &cluster,
        &DistOptions {
            dynamic_task_count: true,
            ..Default::default()
        },
    )?;
    fixtures.register_all(&aqe_ctx).await?;
    let aqe_plan = aqe_ctx.sql(sql).await?.create_physical_plan().await?;
    let aqe_ascii = display_plan_ascii(aqe_plan.as_ref(), false);
    assert!(aqe_ascii.contains("DistributedExec"), "{aqe_ascii}");
    assert_eq!(
        normalize_batches(&collect(aqe_plan, aqe_ctx.task_ctx()).await?, false)?,
        normalize_batches(&collect_sql(&single_ctx, sql).await?, false)?,
        "AQE mismatch"
    );
    let aqe_analyze = pretty_format_batches(
        &collect_sql(&aqe_ctx, &format!("EXPLAIN ANALYZE {sql}")).await?,
    )?
    .to_string();
    assert!(
        aqe_analyze.contains("NetworkShuffleExec")
            && aqe_analyze.contains("MatchRecognizePatternExec"),
        "{aqe_analyze}"
    );
    Ok(())
}

#[tokio::test]
async fn distributed_config_header_propagation_enforced_on_workers() -> Result<()> {
    let fixtures = ParquetFixtures::create()?;
    let cluster = DistributedCluster::new(None)?;
    let sql = "SELECT k, mn, cnt FROM events MATCH_RECOGNIZE (
                   PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS cnt
                   ONE ROW PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val >= 25
               ) ORDER BY k, mn";

    let ok_ctx = build_distributed_ctx(&cluster, &DistOptions::default())?;
    fixtures.register_all(&ok_ctx).await?;
    assert!(
        collect_sql(&ok_ctx, sql)
            .await?
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>()
            > 0
    );

    // Non-default execution-time config propagated via gRPC headers is validated on workers.
    let mut strict_mr = MatchRecognizeConfig::default();
    strict_mr.limits.cancellation_poll_interval = 0;
    let bad_ctx = build_distributed_ctx(
        &cluster,
        &DistOptions {
            mr_config: strict_mr,
            ..Default::default()
        },
    )?;
    fixtures.register_all(&bad_ctx).await?;
    let plan = bad_ctx.sql(sql).await?.create_physical_plan().await?;
    assert!(display_plan_ascii(plan.as_ref(), false).contains("NetworkShuffleExec"));
    let err = collect(plan, bad_ctx.task_ctx())
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("cancellation_poll_interval must be greater than 0"),
        "expected propagated worker config error, got: {err}"
    );
    Ok(())
}

#[tokio::test]
async fn distributed_worker_memory_spill_matches_single_node() -> Result<()> {
    // 640 keys * 32 rows with 256-byte payloads (~5.7 MiB) under 1 MiB worker FairSpillPool
    // forces HashGroupedOrderExec(emit=unordered) radix disk spilling on workers.
    let dir = TempDir::new()
        .map_err(|e| DataFusionError::Execution(format!("create tempdir: {e}")))?;
    let spill_dir = dir.path().join("spill_events");
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let pad = "x".repeat(256);
    let mut shards: [Vec<(i64, i64, i64, String)>; 4] = Default::default();
    for k in 0..640_i64 {
        for ts in 0..32_i64 {
            shards[((k + ts) % 4) as usize].push((
                k,
                ts,
                if ts % 2 == 0 { 10 } else { 30 + (k % 5) },
                format!("k={k:04}-ts={ts:02}-{pad}"),
            ));
        }
    }
    let batches = shards
        .into_iter()
        .map(|rows| {
            Ok(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))),
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1))),
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.2))),
                    Arc::new(StringArray::from_iter_values(
                        rows.iter().map(|r| r.3.as_str()),
                    )),
                ],
            )?)
        })
        .collect::<Result<Vec<_>>>()?;
    write_parquet_shards(&spill_dir, &schema, batches)?;

    let cluster = DistributedCluster::new(Some(1024 * 1024))?;
    let single_ctx = build_single_node_ctx(MatchRecognizeConfig::default())?;
    let dist_ctx = build_distributed_ctx(
        &cluster,
        &DistOptions {
            target_partitions: 2,
            batch_size: Some(64),
            ..Default::default()
        },
    )?;
    for ctx in [&single_ctx, &dist_ctx] {
        ctx.register_parquet(
            "spill_events",
            spill_dir.to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    }

    let sql = "WITH matched AS (
                   SELECT k, mn, cnt, first_payload, last_val FROM spill_events MATCH_RECOGNIZE (
                       PARTITION BY k ORDER BY ts
                       MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS cnt,
                                FIRST(payload) AS first_payload, LAST(val) AS last_val
                       ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 20, B AS val >= 20
                   )
               )
               SELECT COUNT(*) AS matches, SUM(cnt) AS total_rows,
                      MIN(first_payload) AS min_payload, MAX(first_payload) AS max_payload,
                      SUM(last_val) AS sum_val
               FROM matched";
    assert_distributed_parity(
        &single_ctx,
        &dist_ctx,
        sql,
        &[
            "NetworkShuffleExec",
            "HashGroupedOrderExec",
            "emit=unordered",
            "MatchRecognizePatternExec",
        ],
        true,
    )
    .await?;

    let analyze = pretty_format_batches(
        &collect_sql(&dist_ctx, &format!("EXPLAIN ANALYZE {sql}")).await?,
    )?
    .to_string();
    let hgo_spilled = analyze.lines().any(|line| {
        line.contains("HashGroupedOrderExec")
            && line.contains("spill_count=")
            && !line.contains("spill_count=0,")
            && !line.contains("spill_count=0]")
    });
    assert!(hgo_spilled, "expected non-zero spill_count:\n{analyze}");
    Ok(())
}

#[tokio::test]
async fn distributed_single_file_multi_row_group_preserves_single_partition_semantics()
-> Result<()> {
    // One Parquet file with 4 row groups of 250 rows: `distribution_task_count_guard`
    // must pin 1-partition matchers to 1 task instead of splitting row groups across workers.
    let dir = TempDir::new()
        .map_err(|e| DataFusionError::Execution(format!("create tempdir: {e}")))?;
    let path = dir.path().join("single_multi_rg.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values((0..1_000).map(|i| i % 5))),
            Arc::new(Int64Array::from_iter_values(0..1_000)),
            Arc::new(Int64Array::from_iter_values(
                (0..1_000).map(|i| if i % 2 == 0 { 10 } else { 20 }),
            )),
        ],
    )?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(250))
        .build();
    let file = File::create(&path)
        .map_err(|e| DataFusionError::Execution(format!("create parquet: {e}")))?;
    let mut writer = ArrowWriter::try_new(file, schema, Some(props))?;
    writer.write(&batch)?;
    writer.close()?;

    let cluster = DistributedCluster::new(None)?;
    let single_ctx = build_single_node_ctx(MatchRecognizeConfig::default())?;
    let dist_ctx = build_distributed_ctx(
        &cluster,
        &DistOptions {
            target_partitions: 4,
            ..Default::default()
        },
    )?;
    let path_str = path.to_string_lossy().to_string();
    for ctx in [&single_ctx, &dist_ctx] {
        ctx.register_parquet("rg_events", &path_str, ParquetReadOptions::default())
            .await?;
    }

    for (label, sql) in [
        (
            "unpart_group_by",
            "SELECT mn % 7 AS bucket, COUNT(*) AS cnt, SUM(start_ts) AS sum_ts
             FROM (SELECT mn, start_ts FROM rg_events MATCH_RECOGNIZE (
                 ORDER BY ts MEASURES MATCH_NUMBER() AS mn, FIRST(A.ts) AS start_ts
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val = 10, B AS val = 20
             )) GROUP BY mn % 7 ORDER BY bucket",
        ),
        (
            "keyed_group_by",
            "SELECT k, COUNT(*) AS matches, MAX(mn) AS max_mn, SUM(a_ts) AS sum_ts
             FROM (SELECT k, mn, a_ts FROM rg_events MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts MEASURES MATCH_NUMBER() AS mn, FIRST(A.ts) AS a_ts
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val = 10, B AS val = 20
             )) GROUP BY k ORDER BY k",
        ),
    ] {
        assert_eq!(
            normalize_batches(&collect_sql(&dist_ctx, sql).await?, false)?,
            normalize_batches(&collect_sql(&single_ctx, sql).await?, false)?,
            "single_file_4rg_{label} mismatch"
        );
    }

    // 3. Unpartitioned Halo over the same 1-file 4-RG sorted file: guard pins
    // single-partition HaloChunkExec to 1 task instead of splitting row groups.
    let mut no_halo = MatchRecognizeConfig::default();
    no_halo.diagnostics.disable_parallel_no_partition = true;
    let halo_single = build_single_node_ctx(no_halo)?;
    let mut dist_halo_mr = MatchRecognizeConfig::default();
    dist_halo_mr
        .scheduler
        .parallel_no_partition_min_rows_per_task = 64;
    let halo_dist = build_distributed_ctx(
        &cluster,
        &DistOptions {
            mr_config: dist_halo_mr,
            target_partitions: 4,
            batch_size: Some(16),
            ..Default::default()
        },
    )?;
    let sorted_opts = ParquetReadOptions::default()
        .file_sort_order(vec![vec![datafusion::prelude::col("ts").sort(true, false)]]);
    for ctx in [&halo_single, &halo_dist] {
        ctx.register_parquet("rg_sorted", &path_str, sorted_opts.clone())
            .await?;
    }
    let halo_sql = "SELECT mn, first_ts, last_val FROM rg_sorted MATCH_RECOGNIZE (
                        ORDER BY ts MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(val) AS last_val
                        ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val = 10, B AS val = 20
                    ) ORDER BY mn";
    let halo_plan = halo_dist
        .sql(halo_sql)
        .await?
        .create_physical_plan()
        .await?;
    let halo_ascii = display_plan_ascii(halo_plan.as_ref(), false);
    assert!(
        halo_ascii.contains("HaloChunkExec") && halo_ascii.contains("HaloFinalizeExec"),
        "expected Halo plan:\n{halo_ascii}"
    );
    assert_eq!(
        normalize_batches(&collect(halo_plan, halo_dist.task_ctx()).await?, false)?,
        normalize_batches(&collect_sql(&halo_single, halo_sql).await?, false)?,
        "single_file_4rg_unpart_halo mismatch"
    );
    Ok(())
}

#[tokio::test]
async fn distributed_limit_fetch_matches_single_node() -> Result<()> {
    let fixtures = ParquetFixtures::create()?;
    let cluster = DistributedCluster::new(None)?;

    // 1. LIMIT fetch pushdown across workers (LIMIT 5, LIMIT 3 OFFSET 2, LIMIT 0).
    let limit_single = build_single_node_ctx(MatchRecognizeConfig::default())?;
    let limit_dist = build_distributed_ctx(&cluster, &DistOptions::default())?;
    fixtures.register_all(&limit_single).await?;
    fixtures.register_all(&limit_dist).await?;
    let base_sql = "SELECT k, mn, last_val FROM events MATCH_RECOGNIZE (
                        PARTITION BY k ORDER BY ts
                        MEASURES MATCH_NUMBER() AS mn, LAST(val) AS last_val
                        ONE ROW PER MATCH PATTERN (A B+) DEFINE A AS val < 25, B AS val >= 25
                    )";
    let triples = |batches: &[RecordBatch]| -> Vec<(i64, i64, i64)> {
        batches
            .iter()
            .flat_map(|b| {
                let c = |i| b.column(i).as_any().downcast_ref::<Int64Array>().unwrap();
                let (ks, mns, vals) = (c(0), c(1), c(2));
                (0..b.num_rows()).map(move |r| (ks.value(r), mns.value(r), vals.value(r)))
            })
            .collect()
    };
    let valid_rows: std::collections::HashSet<_> =
        triples(&collect_sql(&limit_single, base_sql).await?)
            .into_iter()
            .collect();
    for (clause, fetch, expected_rows) in [("LIMIT 5", 5, 5), ("LIMIT 3 OFFSET 2", 5, 3)]
    {
        let sql = format!("{base_sql} {clause}");
        let plan = limit_dist.sql(&sql).await?.create_physical_plan().await?;
        let ascii = display_plan_ascii(plan.as_ref(), false);
        assert!(
            ascii.contains("MatchRecognizePatternExec:")
                && ascii.contains(&format!(", fetch={fetch}")),
            "expected fetch={fetch}:\n{ascii}"
        );
        let rows = triples(&collect(plan, limit_dist.task_ctx()).await?);
        assert_eq!(rows.len(), expected_rows);
        assert!(
            rows.iter().all(|r| valid_rows.contains(r)),
            "unexpected {rows:?}"
        );
    }
    assert_eq!(
        collect_sql(&limit_dist, &format!("{base_sql} LIMIT 0"))
            .await?
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        0
    );

    // 2. Non-head tp=1 absorbed LIMIT 5 stays pinned to 1 task instead of multiplying rows.
    let tp1_dist = build_distributed_ctx(
        &cluster,
        &DistOptions {
            target_partitions: 1,
            ..Default::default()
        },
    )?;
    fixtures.register_all(&tp1_dist).await?;
    let nh_batches = collect_sql(
        &tp1_dist,
        "WITH u AS (SELECT k, ts, val FROM events UNION ALL SELECT k + 100 AS k, ts, val FROM events),
              limited AS (
                  SELECT k, first_ts FROM u MATCH_RECOGNIZE (
                      PARTITION BY k ORDER BY ts MEASURES FIRST(ts) AS first_ts
                      ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 25, B AS val >= 25
                  ) LIMIT 5
              ),
              combined AS (SELECT k FROM limited UNION ALL SELECT k FROM events WHERE k = -999999)
         SELECT SUM(cnt) AS total_rows FROM (SELECT k, COUNT(*) AS cnt FROM combined GROUP BY k)",
    )
    .await?;
    let nh_total = nh_batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0);
    assert_eq!(
        nh_total, 5,
        "non-head tp=1 absorbed LIMIT 5 emitted {nh_total} rows"
    );
    Ok(())
}

#[tokio::test]
async fn distributed_broadcast_join_with_multi_task_probe_matches_single_node()
-> Result<()> {
    // `distribution_task_count_guard` must carve out broadcast build children
    // (`BroadcastExec` / `NetworkBroadcastExec` / fetch-free `CoalescePartitionsExec`
    // wrapping one) so broadcast joins stay multi-task and do not fail planning when
    // the probe side requires `Min(>1)` tasks (e.g. `UNION ALL`).
    let fixtures = ParquetFixtures::create()?;
    let dim_dir = fixtures._dir.path().join("dim_keys");
    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("label", DataType::Utf8, false),
    ]));
    let dim_batch = RecordBatch::try_new(
        Arc::clone(&dim_schema),
        vec![
            Arc::new(Int64Array::from_iter_values(1..=16_i64)),
            Arc::new(StringArray::from_iter_values(
                (1..=16_i64).map(|k| format!("grp-{k:02}")),
            )),
        ],
    )?;
    write_parquet_shards(&dim_dir, &dim_schema, vec![dim_batch])?;

    let cluster = DistributedCluster::new(None)?;
    let single_ctx = build_single_node_ctx(MatchRecognizeConfig::default())?;
    let dist_ctx = build_distributed_ctx(
        &cluster,
        &DistOptions {
            target_partitions: 2,
            ..Default::default()
        },
    )?;
    fixtures.register_all(&single_ctx).await?;
    fixtures.register_all(&dist_ctx).await?;
    let dim_path = dim_dir.to_str().expect("utf8 path");
    for ctx in [&single_ctx, &dist_ctx] {
        ctx.register_parquet("dim_keys", dim_path, ParquetReadOptions::default())
            .await?;
    }

    // 1. Direct broadcast join over a multi-task MATCH_RECOGNIZE probe side:
    //    verify the broadcast join stage stays multi-task (not collapsed to 1 task).
    let direct_sql = "WITH probe AS (
                          SELECT k, mn, cnt FROM events MATCH_RECOGNIZE (
                              PARTITION BY k ORDER BY ts
                              MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS cnt
                              ONE ROW PER MATCH PATTERN (A B+)
                              DEFINE A AS val < 25, B AS val >= 25
                          )
                      )
                      SELECT p.k, d.label, p.mn, p.cnt
                      FROM dim_keys d
                      INNER JOIN probe p ON d.k = p.k
                      ORDER BY p.k, p.mn";
    let direct_plan = assert_distributed_parity(
        &single_ctx,
        &dist_ctx,
        direct_sql,
        &[
            "NetworkBroadcastExec",
            "NetworkShuffleExec",
            "MatchRecognizePatternExec",
        ],
        false,
    )
    .await?;
    let broadcast_stage_multi_task = direct_plan.split("┌───── Stage ").any(|stage| {
        stage.contains("HashJoinExec: mode=CollectLeft")
            && stage.contains("NetworkBroadcastExec")
            && !stage.contains("tasks=1,")
    });
    assert!(
        broadcast_stage_multi_task,
        "expected multi-task broadcast join stage:\n{direct_plan}"
    );

    // 2. Broadcast join whose probe side is a `UNION ALL` (`ChildrenIsolatorUnionExec`)
    //    requiring `Min(2)` tasks: fails planning with `Exact task count 1 is below the
    //    required minimum 2` if `distribution_task_count_guard` forces `Exact(1)` on the
    //    broadcast join.
    let min_two_ctx = {
        let cfg = SessionConfig::new().with_target_partitions(2);
        let builder = advanced::configure_builder(
            SessionStateBuilder::new()
                .with_default_features()
                .with_config(cfg),
        )
        .with_distributed_worker_resolver(cluster.worker_resolver())
        .with_distributed_channel_resolver(cluster.channel_resolver())
        .with_distributed_planner()
        .with_distributed_desired_task_count_handler(distribution_task_count_guard)
        .with_distributed_desired_task_count_handler(|ev: DesiredTaskCountEvent<'_>| {
            (ev.plan.name() == "MatchRecognizePatternExec").then(|| {
                Ok(DesiredTaskCountEventResponse::min(
                    std::num::NonZeroUsize::new(2).unwrap(),
                    2.0,
                ))
            })
        })
        .with_distributed_option_extension(MatchRecognizeConfig::default())
        .with_distributed_metrics_collection(true)?
        .with_distributed_file_scan_config_bytes_per_partition(1)?;
        let mut state = builder.build();
        advanced::register_state(&mut state)?;
        let ctx = SessionContext::new_with_state(state);
        advanced::register_optimizer_rules(&ctx);
        ctx
    };
    fixtures.register_all(&min_two_ctx).await?;
    min_two_ctx
        .register_parquet("dim_keys", dim_path, ParquetReadOptions::default())
        .await?;

    let union_probe_sql = "WITH probe AS (
                               SELECT k, mn, cnt, 'mr' AS mode FROM events MATCH_RECOGNIZE (
                                   PARTITION BY k ORDER BY ts
                                   MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS cnt
                                   ONE ROW PER MATCH PATTERN (A B+)
                                   DEFINE A AS val < 25, B AS val >= 25
                               )
                               UNION ALL
                               SELECT k, CAST(0 AS BIGINT) AS mn, CAST(1 AS BIGINT) AS cnt, 'raw' AS mode
                               FROM events WHERE ts = 1
                           )
                           SELECT p.k, d.label, p.mode, p.mn, p.cnt
                           FROM dim_keys d
                           INNER JOIN probe p ON d.k = p.k
                           ORDER BY p.k, p.mode, p.mn";
    let union_plan = assert_distributed_parity(
        &single_ctx,
        &min_two_ctx,
        union_probe_sql,
        &[
            "NetworkBroadcastExec",
            "DistributedUnionExec",
            "MatchRecognizePatternExec",
        ],
        false,
    )
    .await?;
    let union_stage_multi_task = union_plan.split("┌───── Stage ").any(|stage| {
        stage.contains("HashJoinExec: mode=CollectLeft")
            && stage.contains("DistributedUnionExec")
            && !stage.contains("tasks=1,")
    });
    assert!(
        union_stage_multi_task,
        "expected multi-task broadcast join over DistributedUnionExec:\n{union_plan}"
    );
    Ok(())
}

#[tokio::test]
async fn distributed_parallel_keyed_halo_matches_single_node() -> Result<()> {
    use datafusion::arrow::array::StringViewArray;
    use datafusion::common::Statistics;
    use datafusion::common::stats::{ColumnStatistics, Precision};
    use datafusion::physical_plan::operator_statistics::{
        ClosureStatisticsProvider, StatisticsResult,
    };

    let fixtures = ParquetFixtures::create()?;
    let cluster = DistributedCluster::new(None)?;
    let extra_dir = TempDir::new()
        .map_err(|e| DataFusionError::Execution(format!("create tempdir: {e}")))?;

    // Extra fixture A: skewed_2d (4 files, composite nullable (k1, k2), 1024 rows).
    let skewed_2d_dir = extra_dir.path().join("skewed_2d");
    let s2 = Arc::new(Schema::new(vec![
        Field::new("k1", DataType::Int64, true),
        Field::new("k2", DataType::Utf8, true),
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let shards_2d = (0..4_i64)
        .map(|shard| {
            let mut rows = Vec::with_capacity(256);
            for (k1, k2, n) in [
                (None, Some("cold"), 32_i64),
                (Some(1), Some("hot"), 192),
                (Some(1), None, 32),
            ] {
                for j in 0..n {
                    let ts = shard * n + j + 1;
                    rows.push((k1, k2, ts, if ts % 2 == 0 { 5 } else { 25 }));
                }
            }
            Ok(RecordBatch::try_new(
                Arc::clone(&s2),
                vec![
                    Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.0))),
                    Arc::new(StringArray::from_iter(rows.iter().map(|r| r.1))),
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.2))),
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.3))),
                ],
            )?)
        })
        .collect::<Result<Vec<_>>>()?;
    write_parquet_shards(&skewed_2d_dir, &s2, shards_2d)?;

    // Extra fixture B: interleaved_utf8view (4 files, nullable Utf8View keys,
    // globally interleaved timestamps `j * 4 + shard + 1` across files, 1024 rows).
    let utf8v_dir = extra_dir.path().join("interleaved_utf8view");
    let s_uv = Arc::new(Schema::new(vec![
        Field::new("k_str", DataType::Utf8View, true),
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let shards_uv = (0..4_i64)
        .map(|shard| {
            let mut rows = Vec::with_capacity(256);
            for (key, n) in [
                (Some("hot_long_string_key_exceeding_inline_view"), 160_i64),
                (Some("cold_key"), 48),
                (None, 48),
            ] {
                for j in 0..n {
                    let ts = j * 4 + shard + 1;
                    rows.push((key, ts, if ts % 2 == 0 { 5 } else { 25 }));
                }
            }
            Ok(RecordBatch::try_new(
                Arc::clone(&s_uv),
                vec![
                    Arc::new(StringViewArray::from_iter(rows.iter().map(|r| r.0))),
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1))),
                    Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.2))),
                ],
            )?)
        })
        .collect::<Result<Vec<_>>>()?;
    write_parquet_shards(&utf8v_dir, &s_uv, shards_uv)?;

    // Unified low-NDV statistics provider covering skewed_sorted, skewed_2d, and interleaved_utf8view.
    let mut registry = StatisticsRegistry::new();
    registry.register(Arc::new(ClosureStatisticsProvider::with_matches(
        |plan| {
            plan.children().is_empty()
                && (plan.schema().index_of("k1").is_ok()
                    || plan.schema().index_of("k_str").is_ok())
        },
        |plan, _| {
            let mut stats = Statistics::new_unknown(plan.schema().as_ref());
            stats.num_rows = Precision::Exact(1024);
            for key in ["k1", "k2", "k_str"] {
                if let Ok(idx) = plan.schema().index_of(key) {
                    let is_nullable_k = plan.schema().field(idx).is_nullable();
                    let (ndv, nulls) = match (key, is_nullable_k) {
                        ("k_str", _) => (2, 192),
                        (_, true) => (1, 128),
                        _ => (2, 0),
                    };
                    stats.column_statistics[idx] = ColumnStatistics::new_unknown()
                        .with_null_count(Precision::Exact(nulls))
                        .with_distinct_count(Precision::Exact(ndv));
                }
            }
            Ok(StatisticsResult::Computed(stats.into()))
        },
    )));

    let mut single_mr = MatchRecognizeConfig::default();
    single_mr.diagnostics.disable_parallel_no_partition = true;
    let single_ctx = build_single_node_ctx(single_mr)?;
    let mut dist_mr = MatchRecognizeConfig::default();
    dist_mr.scheduler.parallel_no_partition_min_rows_per_task = 16;
    let dist_ctx = build_distributed_ctx(
        &cluster,
        &DistOptions {
            mr_config: dist_mr.clone(),
            target_partitions: 16,
            two_step_threshold: usize::MAX,
            batch_size: Some(16),
            statistics_registry: Some(registry.clone()),
            ..Default::default()
        },
    )?;
    let two_phase_ctx = build_distributed_ctx(
        &cluster,
        &DistOptions {
            mr_config: dist_mr,
            target_partitions: 16,
            two_step_threshold: 1,
            batch_size: Some(16),
            statistics_registry: Some(registry),
            ..Default::default()
        },
    )?;

    let opts_2d = ParquetReadOptions::default().file_sort_order(vec![vec![
        datafusion::prelude::col("k1").sort(true, true),
        datafusion::prelude::col("k2").sort(false, false),
        datafusion::prelude::col("ts").sort(true, false),
    ]]);
    let opts_uv = ParquetReadOptions::default().file_sort_order(vec![vec![
        datafusion::prelude::col("k_str").sort(true, false),
        datafusion::prelude::col("ts").sort(true, false),
    ]]);
    for ctx in [&single_ctx, &dist_ctx, &two_phase_ctx] {
        fixtures.register_all(ctx).await?;
        ctx.register_parquet(
            "skewed_2d",
            skewed_2d_dir.to_str().unwrap(),
            opts_2d.clone(),
        )
        .await?;
        ctx.register_parquet(
            "interleaved_utf8view",
            utf8v_dir.to_str().unwrap(),
            opts_uv.clone(),
        )
        .await?;
    }

    let distributed_route_summary = |ascii: &str| -> String {
        let mut nodes = Vec::new();
        for raw in ascii.lines() {
            let line = raw
                .trim()
                .trim_start_matches(['┌', '├', '└', '│', '─', ' ']);
            let tag = if line.contains("NetworkShuffleExec") {
                Some("NetworkShuffle")
            } else if line.contains("NetworkCoalesceExec") {
                Some("NetworkCoalesce")
            } else if line.starts_with("HaloChunkExec:") {
                if line.contains("parallel_keyed=true") {
                    Some("HaloChunk(pk)")
                } else {
                    Some("HaloChunk")
                }
            } else if line.starts_with("HaloFinalizeExec:") {
                if line.contains("parallel_keyed=true") {
                    Some("HaloFinalize(pk)")
                } else {
                    Some("HaloFinalize")
                }
            } else if line.starts_with("MatchRecognizePatternExec:") {
                Some("Matcher")
            } else if line.starts_with("AggregateExec: mode=Single") {
                Some("Agg(Single)")
            } else if line.starts_with("AggregateExec:") {
                Some("Agg")
            } else if line.starts_with("SortExec:") {
                Some("Sort")
            } else if line.starts_with("CoalescePartitionsExec:") {
                Some("Coalesce")
            } else {
                None
            };
            if let Some(t) = tag {
                nodes.push(t);
            }
        }
        nodes.join(" -> ")
    };

    let sql_single_key_mn = "SELECT k1, mn, first_ts, last_val FROM skewed_sorted MATCH_RECOGNIZE (
                                 PARTITION BY k1 ORDER BY ts
                                 MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(val) AS last_val
                                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
                             ) ORDER BY k1, mn";
    let cases: &[(&str, &SessionContext, &str)] = &[
        ("single-key + MATCH_NUMBER", &dist_ctx, sql_single_key_mn),
        ("single-key TwoPhase shuffle", &two_phase_ctx, sql_single_key_mn),
        (
            "single-key omitted key",
            &dist_ctx,
            "SELECT mn, first_ts, last_val FROM skewed_sorted MATCH_RECOGNIZE (
                 PARTITION BY k1 ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(val) AS last_val
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) ORDER BY first_ts, mn, last_val",
        ),
        (
            "single-key ARRAY_AGG (private chunk)",
            &dist_ctx,
            "SELECT k1, first_ts, vals FROM skewed_sorted MATCH_RECOGNIZE (
                 PARTITION BY k1 ORDER BY ts
                 MEASURES FIRST(ts) AS first_ts, ARRAY_AGG(val ORDER BY ts) AS vals
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) ORDER BY k1, first_ts",
        ),
        (
            "composite (k1, k2)",
            &dist_ctx,
            "SELECT k1, k2, mn, first_ts, last_val FROM skewed_sorted MATCH_RECOGNIZE (
                 PARTITION BY k1, k2 ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(val) AS last_val
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) ORDER BY k1, k2, mn",
        ),
        (
            "nullable composite (hidden k1)",
            &dist_ctx,
            "SELECT k2, mn, first_ts FROM skewed_2d MATCH_RECOGNIZE (
                 PARTITION BY k1, k2 ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) ORDER BY k2 NULLS LAST, first_ts, mn",
        ),
        (
            "nullable composite ALL ROWS SKIP TO NEXT",
            &dist_ctx,
            "SELECT k1, k2, mn, ts, val FROM skewed_2d MATCH_RECOGNIZE (
                 PARTITION BY k1, k2 ORDER BY ts MEASURES MATCH_NUMBER() AS mn
                 ALL ROWS PER MATCH AFTER MATCH SKIP TO NEXT ROW PATTERN (A B)
                 DEFINE A AS val < 10, B AS val >= 20
             ) ORDER BY k1 NULLS FIRST, k2 DESC NULLS LAST, mn, ts",
        ),
        (
            "interleaved Utf8View",
            &dist_ctx,
            "SELECT k_str, mn, first_ts, last_val FROM interleaved_utf8view MATCH_RECOGNIZE (
                 PARTITION BY k_str ORDER BY ts
                 MEASURES MATCH_NUMBER() AS mn, FIRST(ts) AS first_ts, LAST(val) AS last_val
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS val < 10, B AS val >= 20
             ) ORDER BY k_str NULLS LAST, mn",
        ),
    ];

    let mut route_transcript = Vec::new();
    for (label, dctx, sql) in cases {
        let ascii = assert_distributed_parity(&single_ctx, dctx, sql, &[], false)
            .await
            .map_err(|e| DataFusionError::Execution(format!("{label}: {e}")))?;
        assert!(!ascii.contains("__mr_halo_group_id"), "{label}:\n{ascii}");
        route_transcript
            .push(format!("{label} => {}", distributed_route_summary(&ascii)));
    }
    assert_eq!(
        route_transcript.join("\n"),
        "\
single-key + MATCH_NUMBER => NetworkCoalesce -> HaloFinalize(pk) -> NetworkShuffle -> Matcher -> NetworkShuffle -> HaloChunk(pk) -> NetworkShuffle
single-key TwoPhase shuffle => NetworkCoalesce -> HaloFinalize(pk) -> NetworkShuffle -> Matcher -> NetworkShuffle -> HaloChunk(pk) -> NetworkShuffle
single-key omitted key => NetworkCoalesce -> Sort -> HaloFinalize(pk) -> NetworkShuffle -> Matcher -> NetworkShuffle -> HaloChunk(pk) -> NetworkShuffle
single-key ARRAY_AGG (private chunk) => NetworkCoalesce -> Sort -> Agg(Single) -> Matcher -> NetworkShuffle -> HaloChunk(pk) -> NetworkShuffle
composite (k1, k2) => NetworkCoalesce -> HaloFinalize(pk) -> NetworkShuffle -> Matcher -> NetworkShuffle -> HaloChunk(pk) -> NetworkShuffle
nullable composite (hidden k1) => NetworkCoalesce -> Sort -> HaloFinalize(pk) -> NetworkShuffle -> Matcher -> NetworkShuffle -> HaloChunk(pk) -> NetworkShuffle
nullable composite ALL ROWS SKIP TO NEXT => NetworkCoalesce -> Sort -> HaloFinalize(pk) -> NetworkShuffle -> Matcher -> NetworkShuffle -> HaloChunk(pk) -> NetworkShuffle
interleaved Utf8View => NetworkCoalesce -> HaloFinalize(pk) -> NetworkShuffle -> Matcher -> NetworkShuffle -> HaloChunk(pk) -> NetworkShuffle"
    );
    Ok(())
}
