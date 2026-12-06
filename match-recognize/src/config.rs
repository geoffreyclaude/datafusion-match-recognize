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

//! Configuration options for MATCH_RECOGNIZE pattern matching.
//!
//! Session-scoped options can be set with SQL `SET` statements or through
//! `SessionConfig`.
//!
//! User resource limits, advanced scheduler settings, and diagnostic algorithm
//! overrides are separate records. SQL keys therefore make the distinction
//! explicit, for example `match_recognize.limits.pattern_max_nfa_states` and
//! `match_recognize.diagnostics.disable_pattern_optimizer`.

use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use crate::nfa::PatternCompileLimits;
use datafusion::common::{DataFusionError, config::ConfigExtension};

fn collect_config_entries<T: datafusion::common::config::ConfigField>(
    field: &T,
    key_prefix: &str,
) -> Vec<datafusion::common::config::ConfigEntry> {
    struct Visitor(Vec<datafusion::common::config::ConfigEntry>);

    impl datafusion::common::config::Visit for Visitor {
        fn some<V: std::fmt::Display>(
            &mut self,
            key: &str,
            value: V,
            description: &'static str,
        ) {
            self.0.push(datafusion::common::config::ConfigEntry {
                key: key.to_string(),
                value: Some(value.to_string()),
                description,
            });
        }

        fn none(&mut self, key: &str, description: &'static str) {
            self.0.push(datafusion::common::config::ConfigEntry {
                key: key.to_string(),
                value: None,
                description,
            });
        }
    }

    let mut visitor = Visitor(Vec::new());
    field.visit(&mut visitor, key_prefix, "");
    visitor.0
}

/// Defines a nested configuration namespace that preserves `#[non_exhaustive]`
/// and [`datafusion::common::config::ExtensionOptions`] while honoring
/// `key_prefix` during [`datafusion::common::config::ConfigField::visit`].
///
/// DataFusion's `extensions_options!` macro ignores `key_prefix` in `visit()`,
/// which drops section prefixes (such as `limits.` / `scheduler.` /
/// `diagnostics.`) from `MatchRecognizeConfig::entries()` and breaks
/// config-extension propagation (`entries()` -> `set()`).
macro_rules! nested_extension_options {
    (
        $(#[doc = $struct_d:tt])*
        $vis:vis struct $struct_name:ident {
            $(
                $(#[doc = $d:tt])*
                $field_vis:vis $field_name:ident : $field_type:ty, default = $default:expr
            )*$(,)*
        }
    ) => {
        $(#[doc = $struct_d])*
        #[derive(Debug, Clone)]
        #[non_exhaustive]
        $vis struct $struct_name {
            $(
                $(#[doc = $d])*
                $field_vis $field_name: $field_type,
            )*
        }

        impl Default for $struct_name {
            fn default() -> Self {
                Self {
                    $($field_name: $default),*
                }
            }
        }

        impl datafusion::common::config::ExtensionOptions for $struct_name {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }

            fn cloned(&self) -> Box<dyn datafusion::common::config::ExtensionOptions> {
                Box::new(self.clone())
            }

            fn set(&mut self, key: &str, value: &str) -> datafusion::common::Result<()> {
                datafusion::common::config::ConfigField::set(self, key, value)
            }

            fn entries(&self) -> Vec<datafusion::common::config::ConfigEntry> {
                collect_config_entries(self, "")
            }
        }

        impl datafusion::common::config::ConfigField for $struct_name {
            fn set(&mut self, key: &str, value: &str) -> datafusion::common::Result<()> {
                let (key, rem) = key.split_once('.').unwrap_or((key, ""));
                match key {
                    $(
                        stringify!($field_name) => {
                            datafusion::common::config::ConfigField::set(
                                &mut self.$field_name,
                                rem,
                                value,
                            )
                        }
                    )*
                    _ => datafusion::common::config_err!(
                        "Config value \"{}\" not found on {}",
                        key,
                        stringify!($struct_name)
                    ),
                }
            }

            fn visit<V: datafusion::common::config::Visit>(
                &self,
                v: &mut V,
                key_prefix: &str,
                _description: &'static str,
            ) {
                $(
                    let key = if key_prefix.is_empty() {
                        stringify!($field_name).to_string()
                    } else {
                        format!("{key_prefix}.{}", stringify!($field_name))
                    };
                    let desc = concat!($($d),*).trim();
                    datafusion::common::config::ConfigField::visit(
                        &self.$field_name,
                        v,
                        key.as_str(),
                        desc,
                    );
                )*
            }
        }
    };
}

/// Default maximum number of dynamic scalar/array pairs retained per scan.
pub const DEFAULT_SINGLE_ROW_ARRAY_CACHE_MAX_ENTRIES: usize = 256;
/// Default maximum live-entry bytes for dynamic scalar/array pairs per scan.
pub const DEFAULT_SINGLE_ROW_ARRAY_CACHE_MAX_BYTES: usize = 1024 * 1024;
/// Hard ceiling that bounds one cache eviction-planning pass.
pub(crate) const MAX_SINGLE_ROW_ARRAY_CACHE_ENTRIES: usize = 4096;
/// Hard ceiling for scan-local dynamic live-entry bytes.
pub(crate) const MAX_SINGLE_ROW_ARRAY_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// One active poll's shared scheduling deadline, copied into resumable work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum YieldPolicy {
    /// Disable voluntary time slicing. Cancellation remains independent.
    Disabled,
    Deadline(Instant),
    /// Deterministic safe-point selection for continuation tests only.
    #[cfg(test)]
    TestBudget(NonZeroUsize),
}

impl YieldPolicy {
    #[cfg(test)]
    pub(crate) const fn from_test_budget(budget: usize) -> Self {
        match NonZeroUsize::new(budget) {
            Some(budget) => Self::TestBudget(budget),
            None => Self::Disabled,
        }
    }

    pub(crate) fn is_expired(self) -> bool {
        match self {
            Self::Disabled => false,
            Self::Deadline(deadline) => Instant::now() >= deadline,
            #[cfg(test)]
            Self::TestBudget(_) => false,
        }
    }
}

/// Default completed-work countdown interval between cancellation probes.
pub const DEFAULT_CANCELLATION_POLL_INTERVAL: usize = 256;

/// Bound cancellation settings installed into one persistent row-loop scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CancellationPolicy {
    poll_interval: NonZeroUsize,
    deadline: Option<Duration>,
}

impl CancellationPolicy {
    /// Validate configured cancellation settings before a scan starts work.
    pub(crate) fn try_from_configured(
        poll_interval: usize,
        deadline_millis: usize,
    ) -> datafusion::common::Result<Self> {
        let poll_interval = NonZeroUsize::new(poll_interval).ok_or_else(|| {
            DataFusionError::Configuration("match_recognize.limits.cancellation_poll_interval must be greater than 0".into())
        })?;
        let millis = u64::try_from(deadline_millis).map_err(|_| {
            DataFusionError::Configuration("match_recognize.limits.execution_deadline_millis is too large to represent as a u64 number of milliseconds".into())
        })?;
        let deadline = (millis != 0).then(|| Duration::from_millis(millis));
        Ok(Self {
            poll_interval,
            deadline,
        })
    }

    pub(crate) const fn poll_interval(self) -> NonZeroUsize {
        self.poll_interval
    }

    pub(crate) const fn deadline(self) -> Option<Duration> {
        self.deadline
    }
}

/// Default multiplier for parallel_no_partition_min_rows_per_task.
/// The actual default is this value multiplied by batch_size.
pub const DEFAULT_PARALLEL_MIN_ROWS_MULTIPLIER: usize = 8;

/// Default batch size used when computing parallel_no_partition_min_rows_per_task.
pub const DEFAULT_BATCH_SIZE: usize = 8192;

nested_extension_options! {
    /// Stable resource and safety limits for pattern matching.
    pub struct MatchRecognizeLimits {
        /// Soft active-work slice in microseconds, shared by matching and its
        /// resumable preparation/output phases. Native calls stay atomic, so
        /// this is not a latency bound. Zero disables voluntary slices, not
        /// cancellation polling, the ready-input guard, or native scheduler cooperation.
        pub yield_slice_micros: usize, default = 1000
        /// Positive completed-work countdown interval for abort-signal and
        /// execution-deadline probes. Polling occurs at completed-work call
        /// boundaries, so one nonresumable charged batch may overshoot it. A
        /// zero value is rejected before a scan begins.
        pub cancellation_poll_interval: usize, default = DEFAULT_CANCELLATION_POLL_INTERVAL
        /// Optional elapsed execution deadline in milliseconds, applied
        /// independently to every row-loop scan governor and to the stream's
        /// storage governor.
        /// Zero disables the deadline; abort-signal polling remains enabled.
        pub execution_deadline_millis: usize, default = 0
        /// Maximum deduplicated `PERMUTE(...)` branches.
        pub pattern_max_permute_branches: usize, default = PatternCompileLimits::DEFAULT.max_permute_branches
        /// Maximum compiled NFA states.
        pub pattern_max_nfa_states: usize, default = PatternCompileLimits::DEFAULT.max_nfa_states
        /// Maximum retained epsilon-closure entries.
        pub pattern_max_epsilon_closure_entries: usize, default = PatternCompileLimits::DEFAULT.max_epsilon_closure_entries
        /// Maximum NFA transition-table entries (`states × symbol IDs`).
        pub pattern_max_dense_transition_cells: usize, default = PatternCompileLimits::DEFAULT.max_dense_transition_cells
        /// Maximum non-common entries retained by the scan-local one-row Arrow
        /// array cache. Zero disables dynamic retention; fixed null, Boolean,
        /// and small-integer slots remain available. Values above 4,096 are
        /// rejected before fallback evaluation begins.
        pub single_row_array_cache_max_entries: usize, default = DEFAULT_SINGLE_ROW_ARRAY_CACHE_MAX_ENTRIES
        /// Maximum conservative live-entry bytes in the dynamic one-row Arrow
        /// array cache. The memory pool also covers reusable LRU storage.
        /// Zero disables dynamic retention. Values above 64 MiB are rejected
        /// before fallback evaluation begins.
        pub single_row_array_cache_max_bytes: usize, default = DEFAULT_SINGLE_ROW_ARRAY_CACHE_MAX_BYTES
    }
}

impl MatchRecognizeLimits {
    pub(crate) fn active_slice_duration(
        &self,
    ) -> datafusion::common::Result<Option<Duration>> {
        let Some(micros) = NonZeroUsize::new(self.yield_slice_micros) else {
            return Ok(None);
        };
        let micros = u64::try_from(micros.get()).map_err(|_| {
            DataFusionError::Configuration(
                "match_recognize.limits.yield_slice_micros is too large to represent as a u64 number of microseconds".into(),
            )
        })?;
        Ok(Some(Duration::from_micros(micros)))
    }

    pub(crate) const fn pattern_compile_limits(&self) -> PatternCompileLimits {
        PatternCompileLimits {
            max_permute_branches: self.pattern_max_permute_branches,
            max_nfa_states: self.pattern_max_nfa_states,
            max_epsilon_closure_entries: self.pattern_max_epsilon_closure_entries,
            max_dense_transition_cells: self.pattern_max_dense_transition_cells,
        }
    }
}

nested_extension_options! {
    /// Advanced parallel scheduler settings.
    pub struct MatchRecognizeSchedulerConfig {
        /// Minimum core rows per parallel Halo task, with or without `PARTITION BY`.
        /// Zero keeps keyed queries on ordinary matching and is rejected for
        /// otherwise eligible queries without `PARTITION BY`.
        pub parallel_no_partition_min_rows_per_task: usize, default = DEFAULT_PARALLEL_MIN_ROWS_MULTIPLIER * DEFAULT_BATCH_SIZE
    }
}

nested_extension_options! {
    /// Unstable diagnostic overrides used by differential tests and debugging.
    ///
    /// These switches select implementation fallbacks; they are not durable
    /// application policy.
    pub struct MatchRecognizeDiagnostics {
        /// Disable runtime pruning of static symbols absent from a complete input
        /// window. Construction-time normalization remains enabled.
        pub disable_pattern_optimizer: bool, default = false
        /// Keep DataFusion's input sort when planning a partitioned matcher.
        pub disable_hash_grouped_ordering: bool, default = false
        /// Keep every logical partition when hash-grouped ordering is selected.
        pub disable_pre_sort_partition_pruning: bool, default = false
        /// Disable construction-time pruning of static symbols proven absent by
        /// exact overall input statistics. Structural normalization remains enabled.
        pub disable_statistics_absence_pruning: bool, default = false
        /// Force arena-backed path storage for patterns otherwise eligible for compact paths,
        /// and disable direct-linear scan loops.
        pub disable_compact_paths: bool, default = false
        /// Disable bounded core-and-halo parallel planning and use ordinary
        /// matching, distributing SQL partition keys across workers when present.
        pub disable_parallel_no_partition: bool, default = false
        /// Disable planning-time managed aggregate extraction and evaluate the
        /// complete match-aware `DEFINE` expression against the bounded history slice.
        pub disable_managed_aggregates: bool, default = false
        /// Disable register-backed managed aggregates.
        pub disable_register_aggregate_backend: bool, default = false
        /// Disable planning-time static subexpression extraction.
        ///
        /// The full `DEFINE` predicates remain on their normal evaluators, no
        /// generated `__mr_static_*` columns are projected, and runtime has no
        /// static extraction prechecks. Match-independent Window inputs are
        /// still planned and rebased normally.
        pub disable_static_extraction: bool, default = false
        /// Disable online replay-free floor advancement and streaming input
        /// pruning, retaining the full candidate prefix until match resolution.
        pub disable_replay_free_advance: bool, default = false
    }
}

nested_extension_options! {
    /// Session-scoped `MATCH_RECOGNIZE` configuration.
    ///
    /// Insert the configuration before creating the session-state builder:
    ///
    /// ```rust
    /// use datafusion::execution::SessionStateBuilder;
    /// use datafusion::prelude::SessionConfig;
    /// use datafusion_match_recognize::MatchRecognizeConfig;
    ///
    /// let mut session_config = SessionConfig::new();
    /// let mut match_config = MatchRecognizeConfig::default();
    /// match_config.limits.execution_deadline_millis = 30_000;
    /// session_config.options_mut().extensions.insert(match_config);
    ///
    /// let _builder = SessionStateBuilder::new()
    ///     .with_default_features()
    ///     .with_config(session_config);
    /// ```
    pub struct MatchRecognizeConfig {
        /// Stable resource and compiler limits.
        pub limits: MatchRecognizeLimits, default = MatchRecognizeLimits::default()
        /// Advanced scheduling settings.
        pub scheduler: MatchRecognizeSchedulerConfig, default = MatchRecognizeSchedulerConfig::default()
        /// Unstable diagnostic implementation overrides.
        pub diagnostics: MatchRecognizeDiagnostics, default = MatchRecognizeDiagnostics::default()
    }
}

impl ConfigExtension for MatchRecognizeConfig {
    const PREFIX: &'static str = "match_recognize";
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::common::config::{ConfigOptions, ExtensionOptions};

    #[test]
    fn public_defaults_bound_scheduling_and_compilation() {
        let config = MatchRecognizeConfig::default();
        assert_eq!(
            (
                config.diagnostics.disable_pattern_optimizer,
                config.diagnostics.disable_statistics_absence_pruning,
                config.diagnostics.disable_parallel_no_partition
            ),
            (false, false, false)
        );
        assert_eq!(
            config.scheduler.parallel_no_partition_min_rows_per_task,
            65_536
        );
        assert_eq!(config.limits.yield_slice_micros, 1000);
        assert_eq!(config.limits.cancellation_poll_interval, 256);
        assert_eq!(config.limits.execution_deadline_millis, 0);
        assert_eq!(
            (
                config.limits.pattern_max_permute_branches,
                config.limits.pattern_max_nfa_states,
                config.limits.pattern_max_epsilon_closure_entries,
                config.limits.pattern_max_dense_transition_cells,
                config.limits.single_row_array_cache_max_entries,
                config.limits.single_row_array_cache_max_bytes
            ),
            (5_040, 250_000, 3_000_000, 4_000_000, 256, 1_048_576)
        );
        assert_eq!(
            (
                config.diagnostics.disable_managed_aggregates,
                config.diagnostics.disable_register_aggregate_backend,
                config.diagnostics.disable_static_extraction,
                config.diagnostics.disable_replay_free_advance
            ),
            (false, false, false, false)
        );
    }

    #[test]
    fn config_advertises_limits_and_diagnostics_controls() {
        let mut options = ConfigOptions::default();
        options.extensions.insert(MatchRecognizeConfig::default());
        let entries = options.entries();
        for key in [
            "limits.cancellation_poll_interval",
            "limits.single_row_array_cache_max_entries",
            "limits.single_row_array_cache_max_bytes",
            "scheduler.parallel_no_partition_min_rows_per_task",
            "diagnostics.disable_compact_paths",
            "diagnostics.disable_managed_aggregates",
            "diagnostics.disable_register_aggregate_backend",
            "diagnostics.disable_static_extraction",
            "diagnostics.disable_replay_free_advance",
        ] {
            assert!(entries.iter().any(|entry| entry.key == key), "{key}");
        }
    }

    #[test]
    fn entries_round_trip_through_extension_set_and_config_options() {
        let mut source = MatchRecognizeConfig::default();
        source.limits.yield_slice_micros = 2_500;
        source.limits.cancellation_poll_interval = 64;
        source.limits.execution_deadline_millis = 5_000;
        source.limits.pattern_max_permute_branches = 128;
        source.limits.pattern_max_nfa_states = 10_000;
        source.limits.pattern_max_epsilon_closure_entries = 50_000;
        source.limits.pattern_max_dense_transition_cells = 100_000;
        source.limits.single_row_array_cache_max_entries = 32;
        source.limits.single_row_array_cache_max_bytes = 8_192;
        source.scheduler.parallel_no_partition_min_rows_per_task = 4_096;
        source.diagnostics.disable_pattern_optimizer = true;
        source.diagnostics.disable_hash_grouped_ordering = true;
        source.diagnostics.disable_pre_sort_partition_pruning = true;
        source.diagnostics.disable_statistics_absence_pruning = true;
        source.diagnostics.disable_compact_paths = true;
        source.diagnostics.disable_parallel_no_partition = true;
        source.diagnostics.disable_managed_aggregates = true;
        source.diagnostics.disable_register_aggregate_backend = true;
        source.diagnostics.disable_static_extraction = true;
        source.diagnostics.disable_replay_free_advance = true;

        let mut via_extension = MatchRecognizeConfig::default();
        let mut via_options = ConfigOptions::default();
        via_options
            .extensions
            .insert(MatchRecognizeConfig::default());

        let entries = source.entries();
        assert!(!entries.is_empty());
        for entry in &entries {
            let value = entry.value.as_deref().expect("all entries have values");
            via_extension.set(&entry.key, value).unwrap_or_else(|e| {
                panic!("extension set failed for {}: {e}", entry.key)
            });
            via_options
                .set(&format!("match_recognize.{}", entry.key), value)
                .unwrap_or_else(|e| {
                    panic!("ConfigOptions set failed for {}: {e}", entry.key)
                });
        }

        let via_options = via_options
            .extensions
            .get::<MatchRecognizeConfig>()
            .unwrap();
        for target in [&via_extension, via_options] {
            assert_eq!(target.entries(), entries);
        }

        // Verify ConfigField::visit honors a non-empty key_prefix on MatchRecognizeConfig.
        let prefixed = collect_config_entries(&source, "match_recognize");
        assert!(
            prefixed
                .iter()
                .any(|e| e.key == "match_recognize.limits.yield_slice_micros"),
            "{prefixed:?}"
        );

        // Nested sub-structs emit unprefixed leaf keys and reject invalid paths.
        let limit_entries = MatchRecognizeLimits::default().entries();
        assert!(
            limit_entries.iter().all(|e| !e.key.starts_with('.')),
            "{limit_entries:?}"
        );
        for bad_key in ["", "unknown", "limits", "limits.unknown"] {
            assert!(
                via_extension.set(bad_key, "1").is_err(),
                "expected error for invalid config key '{bad_key}'"
            );
        }
    }

    #[test]
    fn diagnostic_keys_bind_only_their_named_control() {
        for (leaf, expected) in [
            (
                "disable_pattern_optimizer",
                (true, false, false, false, false, false, false),
            ),
            (
                "disable_statistics_absence_pruning",
                (false, true, false, false, false, false, false),
            ),
            (
                "disable_parallel_no_partition",
                (false, false, true, false, false, false, false),
            ),
            (
                "disable_managed_aggregates",
                (false, false, false, true, false, false, false),
            ),
            (
                "disable_register_aggregate_backend",
                (false, false, false, false, true, false, false),
            ),
            (
                "disable_static_extraction",
                (false, false, false, false, false, true, false),
            ),
            (
                "disable_replay_free_advance",
                (false, false, false, false, false, false, true),
            ),
        ] {
            let mut options = ConfigOptions::default();
            options.extensions.insert(MatchRecognizeConfig::default());
            options
                .set(&format!("match_recognize.diagnostics.{leaf}"), "true")
                .unwrap();
            let config = options.extensions.get::<MatchRecognizeConfig>().unwrap();
            assert_eq!(
                (
                    config.diagnostics.disable_pattern_optimizer,
                    config.diagnostics.disable_statistics_absence_pruning,
                    config.diagnostics.disable_parallel_no_partition,
                    config.diagnostics.disable_managed_aggregates,
                    config.diagnostics.disable_register_aggregate_backend,
                    config.diagnostics.disable_static_extraction,
                    config.diagnostics.disable_replay_free_advance,
                ),
                expected,
                "{leaf}"
            );
        }
    }

    #[test]
    fn numeric_keys_bind_distinct_compilation_cancellation_and_cache_limits() {
        let mut options = ConfigOptions::default();
        options.extensions.insert(MatchRecognizeConfig::default());
        for (leaf, value) in [
            ("pattern_max_permute_branches", "12"),
            ("pattern_max_nfa_states", "34"),
            ("pattern_max_epsilon_closure_entries", "56"),
            ("pattern_max_dense_transition_cells", "78"),
            ("cancellation_poll_interval", "17"),
            ("execution_deadline_millis", "250"),
            ("single_row_array_cache_max_entries", "17"),
            ("single_row_array_cache_max_bytes", "4096"),
        ] {
            options
                .set(&format!("match_recognize.limits.{leaf}"), value)
                .unwrap();
        }
        let config = options.extensions.get::<MatchRecognizeConfig>().unwrap();
        assert_eq!(
            (
                config.limits.pattern_max_permute_branches,
                config.limits.pattern_max_nfa_states,
                config.limits.pattern_max_epsilon_closure_entries,
                config.limits.pattern_max_dense_transition_cells,
                config.limits.cancellation_poll_interval,
                config.limits.execution_deadline_millis,
                config.limits.single_row_array_cache_max_entries,
                config.limits.single_row_array_cache_max_bytes
            ),
            (12, 34, 56, 78, 17, 250, 17, 4096)
        );
    }

    #[test]
    fn yield_policy_observes_the_shared_deadline() {
        assert!(!YieldPolicy::Disabled.is_expired());
        assert!(YieldPolicy::Deadline(Instant::now()).is_expired());
        assert!(
            !YieldPolicy::Deadline(Instant::now() + Duration::from_secs(60)).is_expired()
        );
    }

    #[test]
    fn cancellation_policy_requires_a_nonzero_poll_interval() {
        let error = CancellationPolicy::try_from_configured(0, 0).unwrap_err();
        let DataFusionError::Configuration(message) = error else {
            panic!("expected a configuration error, got {error}");
        };
        assert_eq!(
            message,
            "match_recognize.limits.cancellation_poll_interval must be greater than 0"
        );

        let without_deadline = CancellationPolicy::try_from_configured(7, 0).unwrap();
        assert_eq!(without_deadline.poll_interval().get(), 7);
        assert_eq!(without_deadline.deadline(), None);

        let with_deadline = CancellationPolicy::try_from_configured(9, 25).unwrap();
        assert_eq!(with_deadline.poll_interval().get(), 9);
        assert_eq!(with_deadline.deadline(), Some(Duration::from_millis(25)));
    }
}
