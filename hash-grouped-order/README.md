# `datafusion-hash-grouped-order`

[![CI][ci-badge]][ci-workflow]
[![Crates.io][crates-io-badge]][crates-io]
[![docs.rs][docs-rs-badge]][docs-rs]
[![License: Apache-2.0][license-badge]][license]

Per-partition hash-grouped ordering for [Apache DataFusion](https://datafusion.apache.org/).

Window functions like `OVER (PARTITION BY user_id ORDER BY ts)` only need rows
ordered *within* each partition, not globally sorted across all keys, yet
standard DataFusion plans insert a full `SortExec(user_id, ts)`. This crate
provides [`HashGroupedOrderExec`][exec-docs], which hash-groups by partition
key and sorts each partition independently, and [`HashGroupedOrderRule`][rule-docs],
a drop-in physical optimizer rule that rewrites partitioned window sorts
automatically.

> **Early preview — not ready for production.** APIs and internal execution
> behavior may change on the DataFusion `56` line. Production readiness is not
> expected before DataFusion `57`.

## Quick Start

Add `datafusion-hash-grouped-order` alongside the matching `datafusion` major version:

```toml
[dependencies]
datafusion = "56"
datafusion-hash-grouped-order = "0.56"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

Register [`HashGroupedOrderRule`][rule-docs] on your `SessionStateBuilder`:

```rust
use std::sync::Arc;

use datafusion::error::Result;
use datafusion::execution::SessionStateBuilder;
use datafusion::prelude::SessionContext;
use datafusion_hash_grouped_order::HashGroupedOrderRule;

#[tokio::main]
async fn main() -> Result<()> {
    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_physical_optimizer_rule(Arc::new(HashGroupedOrderRule::default()))
        .build();
    let ctx = SessionContext::new_with_state(state);

    ctx.sql(
        "CREATE TABLE events (user_id VARCHAR, ts BIGINT) AS VALUES
            ('u1', 20), ('u2', 10), ('u1', 10), ('u2', 30)",
    )
    .await?
    .collect()
    .await?;

    let query = "
        SELECT user_id, ts,
               ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY ts) AS rn
        FROM events
    ";

    ctx.sql(&format!("EXPLAIN {query}")).await?.show().await?;
    Ok(())
}
```

In the physical plan, `SortExec: expr=[user_id@0 ASC NULLS LAST, ts@1 ASC NULLS LAST]`
beneath `BoundedWindowAggExec` is replaced with:

```text
BoundedWindowAggExec: wdw=[row_number() PARTITION BY [events.user_id] ORDER BY [events.ts ASC NULLS LAST] ...], mode=[Sorted]
  HashGroupedOrderExec: partition=[user_id@0], order=[ts@1 ASC NULLS LAST], emit=partition_key_order, input=unsorted
    DataSourceExec: partitions=1, partition_sizes=[1]
```

## When It Helps

- **Many partitions:** replaces a single `O(N log N)` global sort across all
  keys with `O(N)` hash grouping followed by small, cache-friendly per-partition
  sorts.
- **Already-ordered inputs:** detects inputs already ordered by the `ORDER BY`
  columns and skips per-partition sorting.
- **Whole-partition pruning (custom operators):** attaches a
  [`PartitionMaskExtractor`][filter-docs] during hash grouping to drop
  partitions that cannot match before sorting or gathering output columns.
- **Bounded memory:** reserves memory through DataFusion's `MemoryPool`, spills
  hash-partitioned runs to disk under memory pressure, and yields cooperatively.

When a table has only a few very large partitions, per-partition sorting
approaches a global sort. Queries with `LIMIT` pushdown (`TopK` sorts) are left
untouched automatically.

## Key APIs

- [`HashGroupedOrderRule`][rule-docs]: rewrites `SortExec` beneath
  `WindowAggExec` and `BoundedWindowAggExec` by default (via
  [`WindowAggConsumer`][window-consumer-docs]). Call `.with_consumer(...)` to
  register custom [`GroupedOrderConsumer`][consumer-docs] operators.
- [`HashGroupedOrderExec`][exec-docs]: `ExecutionPlan` supporting both standard
  `execute()` and `execute_grouped()` (emitting
  [`GroupedBatch`][grouped-batch-docs] batches with explicit
  [`PartitionRange`][partition-range-docs] boundaries).
- [`GroupEmitOrder`][emit-order-docs]: emit partitions in `PartitionKeyOrder`
  (preserving `[partition_by..., order_by...]` ordering equivalence for window
  operators and `SortPreservingMergeExec`) or `Unordered` (skipping group-key
  sorting for consumers that don't need it).
- [`PartitionMaskExtractor`][filter-docs] & [`HashGroupedOrderConfig`][config-docs]:
  optional single-pass partition pruning
  ([`BooleanColumnsMaskFilter`][bool-filter-docs],
  [`PackedMaskColumnFilter`][packed-filter-docs]), spill settings, input-order
  hints, and cooperative yielding.
- Optional `proto` feature (`proto` module): trusted-encoder internal
  coordinator-to-worker protobuf serialization and decoding via DataFusion's
  `ProtoDecoderRegistry` (`register_proto` / `register_session_proto`) for
  `HashGroupedOrderExec`, canonical float keys, built-in
  `PartitionMaskExtractor` implementations, and external filter extensions
  (`ExtensionPartitionMaskExtractorFromProto`).

## DataFusion Compatibility

Pre-1.0 releases track DataFusion's major version (`0.<datafusion-major>.<patch>`):

| `datafusion-hash-grouped-order` | Apache DataFusion |
| --- | --- |
| `0.56.x` | `56.x` |

## License

Licensed under the Apache License, Version 2.0. See [LICENSE][license] and
[NOTICE][notice]. Maintained as a standalone crate in the
[`datafusion-match-recognize`][repo] repository.

[ci-badge]: https://github.com/datafusion-contrib/datafusion-match-recognize/actions/workflows/ci.yml/badge.svg
[ci-workflow]: https://github.com/datafusion-contrib/datafusion-match-recognize/actions/workflows/ci.yml
[crates-io-badge]: https://img.shields.io/crates/v/datafusion-hash-grouped-order.svg
[crates-io]: https://crates.io/crates/datafusion-hash-grouped-order
[docs-rs-badge]: https://img.shields.io/docsrs/datafusion-hash-grouped-order
[docs-rs]: https://docs.rs/datafusion-hash-grouped-order
[license-badge]: https://img.shields.io/crates/l/datafusion-hash-grouped-order.svg
[exec-docs]: https://docs.rs/datafusion-hash-grouped-order/latest/datafusion_hash_grouped_order/exec/struct.HashGroupedOrderExec.html
[rule-docs]: https://docs.rs/datafusion-hash-grouped-order/latest/datafusion_hash_grouped_order/optimizer/struct.HashGroupedOrderRule.html
[consumer-docs]: https://docs.rs/datafusion-hash-grouped-order/latest/datafusion_hash_grouped_order/optimizer/trait.GroupedOrderConsumer.html
[window-consumer-docs]: https://docs.rs/datafusion-hash-grouped-order/latest/datafusion_hash_grouped_order/optimizer/struct.WindowAggConsumer.html
[grouped-batch-docs]: https://docs.rs/datafusion-hash-grouped-order/latest/datafusion_hash_grouped_order/engine/struct.GroupedBatch.html
[partition-range-docs]: https://docs.rs/datafusion-hash-grouped-order/latest/datafusion_hash_grouped_order/engine/struct.PartitionRange.html
[emit-order-docs]: https://docs.rs/datafusion-hash-grouped-order/latest/datafusion_hash_grouped_order/config/enum.GroupEmitOrder.html
[filter-docs]: https://docs.rs/datafusion-hash-grouped-order/latest/datafusion_hash_grouped_order/filter/trait.PartitionMaskExtractor.html
[bool-filter-docs]: https://docs.rs/datafusion-hash-grouped-order/latest/datafusion_hash_grouped_order/filter/struct.BooleanColumnsMaskFilter.html
[packed-filter-docs]: https://docs.rs/datafusion-hash-grouped-order/latest/datafusion_hash_grouped-order/filter/struct.PackedMaskColumnFilter.html
[config-docs]: https://docs.rs/datafusion-hash-grouped-order/latest/datafusion_hash_grouped_order/config/struct.HashGroupedOrderConfig.html
[repo]: https://github.com/datafusion-contrib/datafusion-match-recognize
[license]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/hash-grouped-order/LICENSE
[notice]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/hash-grouped-order/NOTICE
