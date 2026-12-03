# DataFusion MATCH_RECOGNIZE documentation

`MATCH_RECOGNIZE` finds sequences of rows that satisfy a pattern. Start with
[a small query and its results](getting_started.md), then learn how
[ordering, conditions, and match selection](sql/README.md) work together.
The examples assume familiarity with SQL and DataFusion, not with the matcher.

## Use the extension

- [Application integration](integration.md) covers dependencies, registration,
  existing sessions, custom planners, and distributed physical-plan exchange
  (`proto`).
- [SQL recipes](sql/recipes.md) show patterns for different kinds of data.
- [SQL reference](sql/reference.md) lists supported features, defaults, and
  edge cases. [Porting queries](sql/porting.md) explains common translations.
- [Production evaluation](production_evaluation.md) walks through result,
  performance, and resource checks for an application workload.
- [Substrait interchange](substrait/README.md) describes importing and exporting
  query plans through the extension's format.

## Understand the implementation

[Follow a query](query_lifecycle.md) from SQL to output, with links to the
crates and modules that implement each stage. Read about [planning](planning/README.md) and
[pattern compilation](planning/patterns.md), or follow the rows through
[runtime execution](runtime/README.md). Conceptual illustrations live under
[`diagrams/`](diagrams/README.md).

[Plans and metrics](explain.md) explains what the engine reports.
[Troubleshooting](troubleshooting.md) connects symptoms to the relevant
checks and code.

## Work on the project

Start with [CONTRIBUTING.md](../CONTRIBUTING.md) for setup, focused validation,
and contribution expectations. The
[contributor CLI](../match-recognize-devtools/src/cli/README.md) covers tests
and benchmarks, and the [benchmarking guide](workflows/benchmarking.md) covers
performance measurements. Crate and module READMEs introduce their code, while
Rustdoc describes individual API contracts.

Maintainer references cover [publication](workflows/publication_checklist.md).
