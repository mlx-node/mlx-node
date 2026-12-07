//! Counter of the Metal pipelines and source libraries the process creates,
//! split by the creating thread's scope: a model thread's init closure is
//! loading, everything else is serving.
//!
//! A diagnostic: it replaces methods of the system Metal device class, so it
//! is installed only in tests (`test-hooks` builds included) and when `MLX_PIPELINE_COUNTER`
//! is set to a true value. Not installed, [`pipeline_stats`] is `null` and
//! nothing else changes.

use napi_derive::napi;

#[cfg(any(target_os = "macos", test))]
pub(crate) const SWITCH: &str = "MLX_PIPELINE_COUNTER";

/// Process-wide, cumulative pipeline creation totals.
#[napi(object, js_name = "PipelineStats")]
#[derive(Clone, Debug, PartialEq)]
pub struct PipelineStats {
    /// Pipelines and source libraries created inside a model load.
    pub created_loading: u32,
    /// Pipelines and source libraries created outside any model load.
    pub created_serving: u32,
    /// Milliseconds spent in the loading creations.
    pub loading_ms: f64,
    /// Milliseconds spent in the serving creations.
    pub serving_ms: f64,
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn enabled() -> bool {
    if cfg!(any(test, feature = "test-hooks")) {
        return true;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::inference_trace::env_flag_enabled(SWITCH))
}

/// Installs the counter once when [`enabled`]; whether it is installed.
#[cfg(target_os = "macos")]
pub fn install() -> bool {
    if !enabled() {
        return false;
    }
    match metal::pipeline_counter::install() {
        Ok(()) => true,
        Err(error) => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    target: "mlx_core::inference",
                    "pipeline counter not installed: {error}"
                );
            });
            false
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub fn install() -> bool {
    false
}

/// Creations on this thread count as loading until the guard drops.
#[cfg(all(target_os = "macos", not(feature = "test-hooks")))]
pub(crate) fn loading_scope() -> Option<metal::pipeline_counter::LoadingScope> {
    install().then(metal::pipeline_counter::loading_scope)
}

/// Creations on this thread count as loading until the guard drops.
#[cfg(all(target_os = "macos", feature = "test-hooks"))]
#[doc(hidden)]
pub fn loading_scope() -> Option<metal::pipeline_counter::LoadingScope> {
    install().then(metal::pipeline_counter::loading_scope)
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn loading_scope() -> Option<()> {
    None
}

pub fn read() -> Option<PipelineStats> {
    #[cfg(target_os = "macos")]
    {
        let stats = metal::pipeline_counter::stats()?;
        let count = |n: u64| u32::try_from(n).unwrap_or(u32::MAX);
        Some(PipelineStats {
            created_loading: count(stats.created_loading),
            created_serving: count(stats.created_serving),
            loading_ms: stats.loading_ms,
            serving_ms: stats.serving_ms,
        })
    }
    #[cfg(not(target_os = "macos"))]
    None
}

/// The names [`warn_serving`] warned about, for tests.
#[cfg(all(test, not(feature = "test-hooks")))]
pub(crate) static WARNED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
/// The names [`warn_serving`] warned about, for tests.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub static WARNED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The first warm-up of the process ran turns and nothing was counted:
/// the hooks are not on the path pipelines take, so the totals read `null`.
pub(crate) fn check_first_warmup(ran_turns: bool, created: u32) {
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        #[cfg(target_os = "macos")]
        if ran_turns && created == 0 && read().is_some() {
            tracing::warn!(
                target: "mlx_core::inference",
                "pipeline counter saw no creation in the first load warm-up; it reads null"
            );
            metal::pipeline_counter::declare_dead();
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (ran_turns, created);
    });
}

/// One warning per pipeline created while serving since the last call.
pub(crate) fn warn_serving() {
    #[cfg(target_os = "macos")]
    for created in metal::pipeline_counter::drain_serving() {
        #[cfg(any(test, feature = "test-hooks"))]
        WARNED
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(created.name.clone());
        tracing::warn!(
            target: "mlx_core::inference",
            event = "pipeline_created_while_serving",
            name = %created.name,
            ms = created.ms,
        );
    }
}

/// Pipeline creation totals of this process; `null` while the counter is
/// not installed (it is installed only with `MLX_PIPELINE_COUNTER=1`).
#[napi]
pub fn pipeline_stats() -> Option<PipelineStats> {
    install();
    read()
}
