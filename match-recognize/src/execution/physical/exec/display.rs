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

//! EXPLAIN/display helpers for `MatchRecognizePatternExec`.

use std::fmt::Formatter;

use datafusion::physical_plan::ExecutionPlan;

use crate::core::vm::VmTier;
use crate::core::{
    NormalizedPattern, OutputSpecWithArrowSchema, StaticPredicateKind, SymbolId,
};
use crate::execution::matching::program::contracts::ResolvedStaticExtraction;
use crate::execution::matching::{
    ExecutableIncrementalEvaluator, ExecutableMatchProgram, ExecutableOutputFinalizer,
    ExecutableSymbolEvaluator,
};
use crate::planning::ManagedAggregateBackend;

use super::MatchRecognizePatternExec;

/// Values retained for `EXPLAIN`; runtime uses the executable program instead.
#[derive(Clone, Debug)]
pub(crate) struct MatchPlanDisplay {
    pattern: crate::core::Pattern,
    symbols: Vec<String>,
    symbol_execution_paths: Vec<String>,
    vm_program: Option<String>,
}

impl MatchPlanDisplay {
    pub(crate) fn new(
        pattern: crate::core::Pattern,
        symbols: Vec<String>,
        symbol_execution_paths: Vec<String>,
        matcher: &ExecutableMatchProgram,
    ) -> Self {
        debug_assert_eq!(symbols.len(), symbol_execution_paths.len());
        let mut writers = Vec::new();
        for (symbol, program) in symbols.iter().zip(matcher.user_symbol_programs()) {
            let updates = program
                .accumulation_program()
                .ops()
                .iter()
                .map(ToString::to_string)
                .chain(
                    program
                        .navigation_program()
                        .ops()
                        .iter()
                        .map(ToString::to_string),
                )
                .collect::<Vec<_>>();
            if !updates.is_empty() {
                writers.push(format!("{symbol}[{}]", updates.join("; ")));
            }
        }
        let vm_program = (!writers.is_empty()).then(|| writers.join(", "));
        Self {
            pattern,
            symbols,
            symbol_execution_paths,
            vm_program,
        }
    }

    pub(crate) fn symbol_execution_paths(&self) -> &[String] {
        &self.symbol_execution_paths
    }

    pub(super) fn vm_program(&self) -> Option<&str> {
        self.vm_program.as_deref()
    }

    #[cfg(test)]
    pub(crate) fn static_(pattern: crate::core::Pattern, symbols: Vec<String>) -> Self {
        Self {
            pattern,
            symbols,
            symbol_execution_paths: Vec::new(),
            vm_program: None,
        }
    }

    pub(crate) fn pattern(&self) -> &crate::core::Pattern {
        &self.pattern
    }

    pub(super) fn symbols(&self) -> &[String] {
        &self.symbols
    }
}

pub(super) fn format_exec_display(
    exec: &MatchRecognizePatternExec,
    f: &mut Formatter<'_>,
) -> std::fmt::Result {
    write!(
        f,
        "{}: pattern=[{}]",
        MatchRecognizePatternExec::static_name(),
        exec.bound.display.pattern()
    )?;

    format_runtime_shape(exec, f)?;
    let stream = exec.program().output_plan().stream();
    use crate::core::{EmptyMatchesMode, RowsPerMatch};
    if stream.original_rows_per_match() != stream.rows_per_match() {
        if *stream.rows_per_match() == RowsPerMatch::AllRows(EmptyMatchesMode::Omit) {
            write!(f, ", synthetic_filter=[omit_empty]")?;
        } else {
            write!(f, ", synthetic_filter=[omit_unmatched]")?;
        }
    }
    if let Some(group) = exec.grouped_input() {
        let mode = match group.config().input_order_hint {
            datafusion_hash_grouped_order::InputOrderHint::Linear => "HashGroupedLinear",
            datafusion_hash_grouped_order::InputOrderHint::Unsorted => "HashGrouped",
        };
        write!(f, ", input_mode={mode}")?;
    }
    {
        let program = exec.program().as_ref();
        format_match_aware_defines(exec, program, f)?;
        if let Some(classification) = &program.classification {
            let kind = if classification.needs_neighbors() {
                "PackedNavigation"
            } else {
                "PackedComparisons"
            };
            write!(f, ", static_input={kind}")?;
        }
        format_aggregates(exec, program, f)?;
    }
    format_selected_summaries(exec, f)?;

    format_optional_vm_program(&exec.bound.display, f)?;

    format_output(exec, f)?;
    if let Some(fetch) = exec.fetch {
        write!(f, ", fetch={fetch}")?;
    }
    Ok(())
}

fn format_runtime_shape(
    exec: &MatchRecognizePatternExec,
    f: &mut Formatter<'_>,
) -> std::fmt::Result {
    match exec.program().normalized_pattern() {
        NormalizedPattern::Never => write!(f, ", normalized_pattern=[never]")?,
        NormalizedPattern::Epsilon => write!(f, ", normalized_pattern=[epsilon]")?,
        NormalizedPattern::Ast(_) => {}
    }

    format_optional_runtime_shape(exec, f)?;

    if let Some(reason) = exec.program().explain_lane_rejection() {
        write!(f, ", lane_scan=[generic:{reason}]")?;
    }

    Ok(())
}

fn format_selected_summaries(
    exec: &MatchRecognizePatternExec,
    f: &mut Formatter<'_>,
) -> std::fmt::Result {
    let output = exec.program().output_plan();
    let summaries = match output.finalizer() {
        ExecutableOutputFinalizer::Rows => return Ok(()),
        ExecutableOutputFinalizer::DirectCounts { summaries } => summaries
            .iter()
            .map(|summary| {
                let prefix = summary
                    .symbol_id()
                    .map(|id| {
                        exec.program()
                            .compiled_automaton()
                            .id_to_symbol()
                            .get(id.index())
                            .and_then(Option::as_deref)
                            .map(|name| format!("{name}."))
                            .unwrap_or_else(|| format!("sym#{id}."))
                    })
                    .unwrap_or_default();
                summary.format_selected_value(&prefix, &exec.bound.layout.input.schema())
            })
            .collect::<Vec<_>>(),
    };

    if summaries.is_empty() {
        Ok(())
    } else {
        write!(f, ", selected_summaries=[{}]", summaries.join(", "))
    }
}

fn format_output(
    exec: &MatchRecognizePatternExec,
    f: &mut Formatter<'_>,
) -> std::fmt::Result {
    let output = exec.program().output_plan();
    if !exec.program().output_spec().is_empty()
        || !matches!(output.finalizer(), ExecutableOutputFinalizer::Rows)
    {
        let input_schema = exec.bound.layout.input.schema();
        let display =
            OutputSpecWithArrowSchema::new(exec.program().output_spec(), &input_schema);
        let display = match output.finalizer() {
            ExecutableOutputFinalizer::Rows => display,
            ExecutableOutputFinalizer::DirectCounts { summaries } => display
                .with_summary_fields(summaries.iter().map(|summary| summary.field())),
        };
        write!(f, " {}", display,)?;
    }

    Ok(())
}

fn format_optional_vm_program(
    display: &MatchPlanDisplay,
    f: &mut Formatter<'_>,
) -> std::fmt::Result {
    if let Some(vm_program) = display.vm_program() {
        write!(f, ", register_writers=[{vm_program}]")?;
    }
    Ok(())
}

fn format_optional_runtime_shape(
    exec: &MatchRecognizePatternExec,
    f: &mut Formatter<'_>,
) -> std::fmt::Result {
    if exec.program().has_deferred_evaluator_factory() {
        write!(f, ", deferred_evaluator=[stateful]")?;
    }
    Ok(())
}

fn static_predicates_by_symbol(
    program: &ExecutableMatchProgram,
) -> Vec<Vec<&ResolvedStaticExtraction>> {
    let mut by_symbol = vec![Vec::new(); program.compiled_automaton().num_symbols()];
    for static_predicate in program.static_extractions() {
        if let Some(predicates) = by_symbol.get_mut(static_predicate.symbol_id.index()) {
            predicates.push(static_predicate);
        }
    }
    by_symbol
}

fn format_match_aware_defines(
    exec: &MatchRecognizePatternExec,
    executable: &ExecutableMatchProgram,
    f: &mut Formatter<'_>,
) -> std::fmt::Result {
    if exec.bound.display.symbols().is_empty() {
        return Ok(());
    }

    let static_predicates = static_predicates_by_symbol(executable);
    let input_schema = executable.virtual_input.as_ref().map_or_else(
        || exec.bound.layout.input.schema(),
        |map| map.fallback_schema.clone(),
    );
    let mut definitions = Vec::new();
    for ((name, mode), program) in exec
        .bound
        .display
        .symbols()
        .iter()
        .zip(exec.bound.display.symbol_execution_paths())
        .zip(executable.user_symbol_programs())
    {
        let mut definition = match program.incremental_define() {
            Some(expression) => format!("{name}: {mode} [{expression}]"),
            None => format!("{name}: {mode}"),
        };
        if let ExecutableSymbolEvaluator::Incremental(
            ExecutableIncrementalEvaluator::Direct { .. },
        ) = program.evaluator()
        {
            definition.push_str(" +DirectPredicateExpr");
        }
        if let Some(predicates) = static_predicates.get(program.id().index()) {
            append_static_predicates(&mut definition, predicates, &input_schema);
        }
        definitions.push(definition);
    }

    if !definitions.is_empty() {
        write!(f, ", defines=[{}]", definitions.join(", "))?;
    }
    if let Some(offsets) = &executable.offset_columns
        && !offsets.columns.is_empty()
    {
        write!(f, ", physical_offsets=[")?;
        for (i, (slot, source)) in offsets.columns.iter().enumerate() {
            if i != 0 {
                write!(f, ", ")?;
            }
            let direction = if source.shift < 0 { "PREV" } else { "NEXT" };
            write!(
                f,
                "{}={direction}({}, {}",
                input_schema.field(*slot).name(),
                input_schema.field(source.column).name(),
                source.shift.unsigned_abs()
            )?;
            if let Some(value) = &source.default {
                write!(f, ", {value}")?;
            }
            write!(f, ")")?;
        }
        write!(f, "]")?;
    }
    Ok(())
}

fn append_static_predicates(
    definition: &mut String,
    predicates: &[&ResolvedStaticExtraction],
    input_schema: &datafusion::arrow::datatypes::SchemaRef,
) {
    for predicate in predicates {
        let Some(field) = input_schema.fields().get(predicate.column.index()) else {
            continue;
        };
        let kind = match predicate.kind {
            StaticPredicateKind::BooleanAnd => "and",
            StaticPredicateKind::BooleanOr => "or",
        };
        definition.push_str(&format!(
            " +static_predicate:{kind}({}={})",
            field.name(),
            predicate.expr_display
        ));
    }
}

fn aggregate_symbol_suffix(
    program: &ExecutableMatchProgram,
    id: Option<SymbolId>,
) -> String {
    let Some(id) = id else {
        return String::new();
    };
    program
        .compiled_automaton()
        .id_to_symbol()
        .get(id.index())
        .and_then(Option::as_deref)
        // Symbol identity folds ASCII case and preserves non-ASCII spelling.
        .map(|name| format!("@{}", name.to_ascii_uppercase()))
        .unwrap_or_default()
}

fn aggregate_backend(
    program: &ExecutableMatchProgram,
    backend: ManagedAggregateBackend,
) -> &'static str {
    match backend {
        ManagedAggregateBackend::Accumulator => "Accumulator",
        ManagedAggregateBackend::Registers => match program.runtime_vm_layout().tier() {
            VmTier::Compact => "Registers[Compact]",
            VmTier::Standard => "Registers",
        },
    }
}

fn format_aggregates(
    exec: &MatchRecognizePatternExec,
    program: &ExecutableMatchProgram,
    f: &mut Formatter<'_>,
) -> std::fmt::Result {
    if program.aggregate_programs().is_empty() {
        return Ok(());
    }

    let input_schema = program.virtual_input.as_ref().map_or_else(
        || exec.bound.layout.input.schema(),
        |map| map.fallback_schema.clone(),
    );
    let aggregates = program
        .aggregate_programs()
        .iter()
        .map(|aggregate| {
            let column = input_schema.field(aggregate.column().index()).name();
            let expression = aggregate.function_display();
            let suffix = aggregate_symbol_suffix(program, aggregate.symbol_id());
            let backend = aggregate_backend(program, aggregate.backend());
            format!("{column}={expression}{suffix}:{backend}")
        })
        .collect::<Vec<_>>();
    write!(f, ", aggregates=[{}]", aggregates.join(", "))
}
