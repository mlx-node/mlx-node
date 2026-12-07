//! Precision & fast-path governance for `qwen4_exp`.
//!
//! Centralizes the scattered `MLX_QWEN4_*` / `MLX_ENABLE_TF32` toggles into an
//! explicit, auditable bitmask ([`Plan`]) separating **lossy** numerical
//! approximations (`LOSSY_MASK`) from **lossless** 0-ULP structural fusions
//! (`LOSSLESS_MASK`).
//!
//! Backward compatibility: when `MLX_QWEN4_PLAN` is unset, [`Plan::from_env`]
//! maps every existing environment variable with identical default semantics.

use std::fmt;

/// Bitmask controlling precision approximations and structural fast paths in
/// `qwen4_exp`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Plan(u32);

impl Plan {
    // ------------------------------------------------------------------------
    // Lossy approximation bits (bits 0..7)
    // ------------------------------------------------------------------------

    /// TF32 tensor-core math (`MLX_ENABLE_TF32 != 0`).
    pub const TF32: u32 = 1 << 0;
    /// Per-64 symmetric INT8 activation quantization on Metal prefill `M > 64`
    /// (`MLX_QWEN4_INT8_ACT != 0`).
    pub const INT8_PREFILL_ACT: u32 = 1 << 1;
    /// Per-32 symmetric INT8 + BF16 scale compression of cached GDN recurrent
    /// prefix states (`MLX_QWEN4_PREFIX_STATE_FP32 != 1/true/yes`).
    pub const INT8_PREFIX_STATE: u32 = 1 << 2;
    /// CUDA Q8 prefill grouped/row INT8 activation quantization
    /// (`MLX_QWEN4_Q8_PREFILL_MODE not in {bf16, cublas, off, 0}`).
    pub const CUDA_INT8_Q8_PREFILL: u32 = 1 << 3;
    /// Apple10+ NAX cooperative-tensor accumulation
    /// (`MLX_QWEN4_FORCE_NON_NAX` unset / `0`).
    pub const NAX_ACCUM: u32 = 1 << 4;
    /// Metal NAX BM64 MoE prefill kernel (`MLX_QWEN4_MOE_BM64 != 0`).
    pub const MOE_BM64: u32 = 1 << 5;
    /// Wave A fused CUDA fast kernels (`MLX_QWEN4_CUDA_FAST != 0`).
    pub const CUDA_FAST: u32 = 1 << 6;

    /// Mask of every bit that may introduce non-zero ULP drift vs FP32/BF16
    /// reference math.
    pub const LOSSY_MASK: u32 = Self::TF32
        | Self::INT8_PREFILL_ACT
        | Self::INT8_PREFIX_STATE
        | Self::CUDA_INT8_Q8_PREFILL
        | Self::NAX_ACCUM
        | Self::MOE_BM64
        | Self::CUDA_FAST;

    // ------------------------------------------------------------------------
    // Lossless / structural fusion bits (bits 8..15)
    // ------------------------------------------------------------------------

    /// Single-dispatch fused `inject_norm` + `hc_down_inject` for Metal `M == 1`
    /// decode (0-ULP bit-identical; `MLX_QWEN4_FUSED_DECODE_HC != 0`).
    pub const FUSED_DECODE_HC: u32 = 1 << 8;
    /// Unified AOT Metal prefill MoE dispatch
    /// (`MLX_QWEN4_PREFILL_MOE_LEGACY not in {1, true, yes, on}`).
    pub const UNIFIED_PREFILL_MOE: u32 = 1 << 9;
    /// Tiled64 Q8_0 repacked weight layout (`MLX_QWEN4_TILED64 != 0`, read-only mirror).
    pub const TILED64: u32 = 1 << 10;

    /// Mask of structural fusions that preserve bit-exact arithmetic.
    pub const LOSSLESS_MASK: u32 =
        Self::FUSED_DECODE_HC | Self::UNIFIED_PREFILL_MOE | Self::TILED64;

    /// All bits recognized by [`Plan`].
    pub const ALL_MASK: u32 = Self::LOSSY_MASK | Self::LOSSLESS_MASK;

    /// Exact preset: zero lossy approximations (`is_exact() == true`), while
    /// retaining bit-identical structural fusions.
    pub const EXACT: Self = Self(Self::LOSSLESS_MASK);

    /// Strict reference preset: every approximation and optional fusion off.
    pub const STRICT_REFERENCE: Self = Self(0);

    /// Default production fast-path preset matching historical defaults when no
    /// env overrides are set.
    pub const DEFAULT_FAST: Self = Self(Self::ALL_MASK);

    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits & Self::ALL_MASK)
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn contains(self, mask: u32) -> bool {
        (self.0 & mask) == mask
    }

    #[inline]
    pub const fn with(self, mask: u32) -> Self {
        Self((self.0 | mask) & Self::ALL_MASK)
    }

    #[inline]
    pub const fn without(self, mask: u32) -> Self {
        Self(self.0 & !mask)
    }

    /// Returns `true` when zero lossy approximation bits are enabled.
    #[inline]
    pub const fn is_exact(self) -> bool {
        (self.0 & Self::LOSSY_MASK) == 0
    }

    /// Returns `true` when one or more lossy approximation bits are enabled.
    #[inline]
    pub const fn has_lossy(self) -> bool {
        !self.is_exact()
    }

    #[inline]
    pub const fn lossy_bits(self) -> u32 {
        self.0 & Self::LOSSY_MASK
    }

    #[inline]
    pub const fn allow_tf32(self) -> bool {
        self.contains(Self::TF32)
    }

    #[inline]
    pub const fn allow_int8_prefill(self) -> bool {
        self.contains(Self::INT8_PREFILL_ACT)
    }

    #[inline]
    pub const fn allow_int8_prefix_state(self) -> bool {
        self.contains(Self::INT8_PREFIX_STATE)
    }

    #[inline]
    pub const fn allow_cuda_int8_q8_prefill(self) -> bool {
        self.contains(Self::CUDA_INT8_Q8_PREFILL)
    }

    #[inline]
    pub const fn allow_nax_accum(self) -> bool {
        self.contains(Self::NAX_ACCUM)
    }

    #[inline]
    pub const fn allow_moe_bm64(self) -> bool {
        self.contains(Self::MOE_BM64)
    }

    #[inline]
    pub const fn allow_cuda_fast(self) -> bool {
        self.contains(Self::CUDA_FAST)
    }

    #[inline]
    pub const fn allow_fused_decode_hc(self) -> bool {
        self.contains(Self::FUSED_DECODE_HC)
    }

    #[inline]
    pub const fn allow_unified_prefill_moe(self) -> bool {
        self.contains(Self::UNIFIED_PREFILL_MOE)
    }

    #[inline]
    pub const fn allow_tiled64(self) -> bool {
        self.contains(Self::TILED64)
    }

    /// Names of enabled lossy flags in deterministic bit order.
    pub fn lossy_flags(self) -> Vec<&'static str> {
        const NAMES: &[(u32, &str)] = &[
            (Plan::TF32, "tf32"),
            (Plan::INT8_PREFILL_ACT, "int8_prefill_act"),
            (Plan::INT8_PREFIX_STATE, "int8_prefix_state"),
            (Plan::CUDA_INT8_Q8_PREFILL, "cuda_int8_q8_prefill"),
            (Plan::NAX_ACCUM, "nax_accum"),
            (Plan::MOE_BM64, "moe_bm64"),
            (Plan::CUDA_FAST, "cuda_fast"),
        ];
        NAMES
            .iter()
            .filter_map(|&(bit, name)| self.contains(bit).then_some(name))
            .collect()
    }

    /// Compact auditable summary string (e.g. `"exact"` or `"fast[tf32,...]"`).
    pub fn summary(self) -> String {
        if self == Self::STRICT_REFERENCE {
            return "strict_reference".to_string();
        }
        let lossy = self.lossy_flags();
        if lossy.is_empty() {
            return "exact".to_string();
        }
        format!("fast[{}]", lossy.join(","))
    }

    /// Resolve a [`Plan`] from an arbitrary key/value lookup function (pure,
    /// deterministic, unit-testable without mutating process environment).
    ///
    /// Precedence:
    /// 1. Individual `MLX_QWEN4_*` / `MLX_ENABLE_TF32` env vars are mapped onto
    ///    [`Plan::DEFAULT_FAST`].
    /// 2. If `MLX_QWEN4_PLAN` is non-empty, it selects a base preset
    ///    (`exact`, `strict`, `default`/`fast`, or comma-separated flag names
    ///    with optional `+flag`/`-flag` modifiers).
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let mut plan = Self::DEFAULT_FAST;

        if let Some(raw) = get("MLX_QWEN4_PLAN") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Self::parse_plan_spec(trimmed);
            }
        }

        if is_explicit_zero(get("MLX_ENABLE_TF32").as_deref()) {
            plan = plan.without(Self::TF32);
        }
        if is_falsy_opt(get("MLX_QWEN4_INT8_ACT").as_deref()) {
            plan = plan.without(Self::INT8_PREFILL_ACT);
        }
        if is_truthy_opt(get("MLX_QWEN4_PREFIX_STATE_FP32").as_deref()) {
            plan = plan.without(Self::INT8_PREFIX_STATE);
        }
        if let Some(mode) = get("MLX_QWEN4_Q8_PREFILL_MODE") {
            let lower = mode.trim().to_ascii_lowercase();
            if matches!(lower.as_str(), "bf16" | "cublas" | "off" | "0") {
                plan = plan.without(Self::CUDA_INT8_Q8_PREFILL);
            }
        }
        if is_non_zero_set(get("MLX_QWEN4_FORCE_NON_NAX").as_deref()) {
            plan = plan.without(Self::NAX_ACCUM);
        }
        if is_explicit_zero(get("MLX_QWEN4_MOE_BM64").as_deref()) {
            plan = plan.without(Self::MOE_BM64);
        }
        if is_explicit_zero(get("MLX_QWEN4_CUDA_FAST").as_deref()) {
            plan = plan.without(Self::CUDA_FAST);
        }
        if is_falsy_opt(get("MLX_QWEN4_FUSED_DECODE_HC").as_deref()) {
            plan = plan.without(Self::FUSED_DECODE_HC);
        }
        if is_truthy_on(get("MLX_QWEN4_PREFILL_MOE_LEGACY").as_deref()) {
            plan = plan.without(Self::UNIFIED_PREFILL_MOE);
        }
        if is_falsy_opt(get("MLX_QWEN4_TILED64").as_deref()) {
            plan = plan.without(Self::TILED64);
        }

        plan
    }

    fn parse_plan_spec(spec: &str) -> Self {
        let lower = spec.trim().to_ascii_lowercase();
        match lower.as_str() {
            "exact" => return Self::EXACT,
            "strict" | "strict_reference" | "reference" => return Self::STRICT_REFERENCE,
            "default" | "fast" | "default_fast" => return Self::DEFAULT_FAST,
            _ => {}
        }
        let mut plan = Self::STRICT_REFERENCE;
        let mut saw_base = false;
        for token in lower.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            match token {
                "exact" => {
                    plan = Self::EXACT;
                    saw_base = true;
                }
                "strict" | "strict_reference" | "reference" => {
                    plan = Self::STRICT_REFERENCE;
                    saw_base = true;
                }
                "default" | "fast" | "default_fast" => {
                    plan = Self::DEFAULT_FAST;
                    saw_base = true;
                }
                _ => {
                    let (neg, name) = if let Some(rest) = token.strip_prefix('-') {
                        if !saw_base {
                            plan = Self::DEFAULT_FAST;
                            saw_base = true;
                        }
                        (true, rest)
                    } else if let Some(rest) = token.strip_prefix('+') {
                        (false, rest)
                    } else {
                        (false, token)
                    };
                    if let Some(bit) = flag_bit_by_name(name) {
                        plan = if neg {
                            plan.without(bit)
                        } else {
                            plan.with(bit)
                        };
                    }
                }
            }
        }
        plan
    }

    /// Resolve a [`Plan`] from the current process environment.
    pub fn from_env() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Current active [`Plan`]:
    /// 1. Honors any active thread-local [`with_plan`] override (~2 ns TLS read).
    /// 2. Otherwise resolves from the process environment (cached once in a
    ///    `OnceLock` in non-test builds so hot dispatch paths pay zero `getenv`
    ///    calls after startup, while tests read env dynamically).
    /// 3. When `MLX_QWEN4_PLAN` is explicitly set in the environment, applies
    ///    its TF32 setting once per calling thread via MLX's `set_thread_tf32`
    ///    so generic MLX ops (e.g. FP32 matmul / sparse indexer) honor
    ///    `MLX_QWEN4_PLAN=exact` even without `MLX_ENABLE_TF32=0`.
    #[inline]
    pub fn current() -> Self {
        if let Some(plan) = PLAN_OVERRIDE.with(std::cell::Cell::get) {
            return plan;
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        let (plan, explicit) = {
            static CACHED: std::sync::OnceLock<(Plan, bool)> = std::sync::OnceLock::new();
            *CACHED.get_or_init(|| {
                let plan = Self::from_env();
                let explicit = env_plan_explicitly_set();
                sync_env_plan_to_cpp(plan, explicit);
                (plan, explicit)
            })
        };
        #[cfg(any(test, feature = "test-hooks"))]
        let (plan, explicit) = {
            let plan = Self::from_env();
            let explicit = env_plan_explicitly_set();
            sync_env_plan_to_cpp(plan, explicit);
            (plan, explicit)
        };
        sync_thread_tf32_from_env_plan(plan, explicit);
        plan
    }
}

impl Default for Plan {
    fn default() -> Self {
        Self::DEFAULT_FAST
    }
}

impl fmt::Debug for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Plan(0x{:04x}: {})", self.0, self.summary())
    }
}

impl fmt::Display for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.summary())
    }
}

fn flag_bit_by_name(name: &str) -> Option<u32> {
    match name {
        "tf32" => Some(Plan::TF32),
        "int8_prefill" | "int8_prefill_act" | "int8_act" => Some(Plan::INT8_PREFILL_ACT),
        "int8_prefix_state" | "prefix_state_int8" => Some(Plan::INT8_PREFIX_STATE),
        "cuda_int8_q8_prefill" | "q8_prefill_int8" => Some(Plan::CUDA_INT8_Q8_PREFILL),
        "nax" | "nax_accum" => Some(Plan::NAX_ACCUM),
        "moe_bm64" => Some(Plan::MOE_BM64),
        "cuda_fast" => Some(Plan::CUDA_FAST),
        "fused_decode_hc" => Some(Plan::FUSED_DECODE_HC),
        "unified_prefill_moe" => Some(Plan::UNIFIED_PREFILL_MOE),
        "tiled64" => Some(Plan::TILED64),
        _ => None,
    }
}

fn is_explicit_zero(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| v.trim() == "0")
}

fn is_falsy_opt(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let t = v.trim();
        t == "0"
            || t.eq_ignore_ascii_case("false")
            || t.eq_ignore_ascii_case("off")
            || t.eq_ignore_ascii_case("no")
    })
}

fn is_truthy_opt(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let t = v.trim();
        t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("yes")
    })
}

fn is_truthy_on(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let t = v.trim();
        t == "1"
            || t.eq_ignore_ascii_case("true")
            || t.eq_ignore_ascii_case("yes")
            || t.eq_ignore_ascii_case("on")
    })
}

fn is_non_zero_set(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let t = v.trim();
        !t.is_empty() && t != "0"
    })
}

fn env_plan_explicitly_set() -> bool {
    std::env::var_os("MLX_QWEN4_PLAN").is_some_and(|v| !v.to_string_lossy().trim().is_empty())
}

/// Push `MLX_QWEN4_PLAN` (when explicitly configured) into C++'s process-wide
/// default plan override so Metal C++ primitives honor `MLX_QWEN4_PLAN=exact`
/// even outside a thread-local [`with_plan`] scope. When `MLX_QWEN4_PLAN` is
/// unset, C++ stays at `-1` and reads legacy env vars directly.
fn sync_env_plan_to_cpp(plan: Plan, explicit: bool) {
    let bits = if explicit { plan.bits() as i32 } else { -1 };
    unsafe { mlx_sys::mlx_qwen4_set_default_plan(bits) };
}

/// Apply `MLX_QWEN4_PLAN`'s TF32 setting to the calling thread's MLX
/// `thread_tf32` flag so generic MLX ops (e.g. FP32 matmul / SDPA / sparse
/// indexer) observe `enable_tf32() == plan.allow_tf32()` even when
/// `MLX_ENABLE_TF32` is unset. When `MLX_QWEN4_PLAN` is unset, leaves MLX's
/// thread TF32 state untouched (preserving legacy `MLX_ENABLE_TF32` and any
/// explicit caller `set_thread_tf32(...)`).
#[inline]
fn sync_thread_tf32_from_env_plan(plan: Plan, explicit: bool) {
    if explicit {
        #[cfg(not(any(test, feature = "test-hooks")))]
        {
            if !THREAD_TF32_FROM_ENV_PLAN.with(std::cell::Cell::get) {
                crate::array::memory::set_thread_tf32(Some(plan.allow_tf32()));
                THREAD_TF32_FROM_ENV_PLAN.with(|c| c.set(true));
            }
        }
        #[cfg(any(test, feature = "test-hooks"))]
        {
            crate::array::memory::set_thread_tf32(Some(plan.allow_tf32()));
            THREAD_TF32_FROM_ENV_PLAN.with(|c| c.set(true));
        }
    } else if THREAD_TF32_FROM_ENV_PLAN.with(|c| c.replace(false)) {
        crate::array::memory::set_thread_tf32(None);
    }
}

thread_local! {
    static PLAN_OVERRIDE: std::cell::Cell<Option<Plan>> = const { std::cell::Cell::new(None) };
    static THREAD_TF32_FROM_ENV_PLAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Temporarily override [`Plan::current`] on the current thread — propagating
/// the exact bitmask into Rust dispatchers, C++ Metal/NAX/BM64/INT8 primitives
/// (captured at primitive construction time), and MLX's thread-local TF32 mode.
pub fn with_plan<R>(plan: Plan, f: impl FnOnce() -> R) -> R {
    struct Guard {
        prev_plan: Option<Plan>,
        prev_cpp_bits: i32,
        prev_tf32: Option<bool>,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            PLAN_OVERRIDE.with(|c| c.set(self.prev_plan));
            unsafe {
                mlx_sys::mlx_qwen4_set_thread_plan(self.prev_cpp_bits);
            }
            crate::array::memory::set_thread_tf32(self.prev_tf32);
        }
    }
    let prev_plan = PLAN_OVERRIDE.with(|c| c.replace(Some(plan)));
    let prev_cpp_bits = unsafe { mlx_sys::mlx_qwen4_set_thread_plan(plan.bits() as i32) };
    let prev_tf32 = crate::array::memory::thread_tf32_override();
    crate::array::memory::set_thread_tf32(Some(plan.allow_tf32()));
    let _guard = Guard {
        prev_plan,
        prev_cpp_bits,
        prev_tf32,
    };
    f()
}

/// Pure-CPU diagnostic query: true when C++ Metal primitives see NAX disabled
/// on the current thread (via [`with_plan`], `MLX_QWEN4_PLAN`, or
/// `MLX_QWEN4_FORCE_NON_NAX`). Does not initialize Metal.
pub fn cpp_nax_disabled() -> bool {
    unsafe { mlx_sys::mlx_qwen4_nax_disabled() }
}

/// Pure-CPU diagnostic query: C++ Metal NAX MoE BM64 policy on the current
/// thread (`0` = forced off, `1` = forced on, `-1` = auto heuristic).
pub fn cpp_moe_bm64_policy() -> i32 {
    unsafe { mlx_sys::mlx_qwen4_moe_bm64_policy() }
}

/// Pure-CPU diagnostic query: true when C++ Metal primitives see INT8 prefill
/// activation quantization explicitly disabled by the active [`Plan`].
pub fn cpp_int8_prefill_disabled() -> bool {
    unsafe { mlx_sys::mlx_qwen4_int8_prefill_disabled() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn lookup_map(pairs: &[(&str, &str)]) -> Plan {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        Plan::from_lookup(|k| map.get(k).cloned())
    }

    #[test]
    fn presets_and_lossy_classification() {
        assert!(Plan::EXACT.is_exact());
        assert_eq!(Plan::EXACT.lossy_bits(), 0);
        assert!(Plan::EXACT.lossy_flags().is_empty());
        assert_eq!(Plan::EXACT.summary(), "exact");
        assert!(Plan::EXACT.allow_fused_decode_hc());
        assert!(Plan::EXACT.allow_unified_prefill_moe());
        assert!(Plan::EXACT.allow_tiled64());

        assert!(Plan::STRICT_REFERENCE.is_exact());
        assert_eq!(Plan::STRICT_REFERENCE.bits(), 0);
        assert_eq!(Plan::STRICT_REFERENCE.summary(), "strict_reference");
        assert!(!Plan::STRICT_REFERENCE.allow_fused_decode_hc());

        assert!(!Plan::DEFAULT_FAST.is_exact());
        assert_eq!(Plan::DEFAULT_FAST.lossy_bits(), Plan::LOSSY_MASK);
        assert_eq!(Plan::DEFAULT_FAST.lossy_flags().len(), 7);
        assert!(Plan::DEFAULT_FAST.summary().starts_with("fast["));
    }

    #[test]
    fn env_mapping_preserves_legacy_toggles() {
        assert_eq!(lookup_map(&[]), Plan::DEFAULT_FAST);
        assert!(!lookup_map(&[("MLX_ENABLE_TF32", "0")]).allow_tf32());
        assert!(!lookup_map(&[("MLX_QWEN4_INT8_ACT", "0")]).allow_int8_prefill());
        assert!(!lookup_map(&[("MLX_QWEN4_PREFIX_STATE_FP32", "1")]).allow_int8_prefix_state());
        assert!(!lookup_map(&[("MLX_QWEN4_Q8_PREFILL_MODE", "bf16")]).allow_cuda_int8_q8_prefill());
        assert!(!lookup_map(&[("MLX_QWEN4_FORCE_NON_NAX", "1")]).allow_nax_accum());
        assert!(!lookup_map(&[("MLX_QWEN4_MOE_BM64", "0")]).allow_moe_bm64());
        assert!(!lookup_map(&[("MLX_QWEN4_CUDA_FAST", "0")]).allow_cuda_fast());
        assert!(!lookup_map(&[("MLX_QWEN4_FUSED_DECODE_HC", "0")]).allow_fused_decode_hc());
        assert!(!lookup_map(&[("MLX_QWEN4_PREFILL_MOE_LEGACY", "1")]).allow_unified_prefill_moe());
        assert!(!lookup_map(&[("MLX_QWEN4_TILED64", "0")]).allow_tiled64());

        // Turning off all lossy legacy env vars yields EXACT.
        let exact_via_legacy = lookup_map(&[
            ("MLX_ENABLE_TF32", "0"),
            ("MLX_QWEN4_INT8_ACT", "0"),
            ("MLX_QWEN4_PREFIX_STATE_FP32", "1"),
            ("MLX_QWEN4_Q8_PREFILL_MODE", "bf16"),
            ("MLX_QWEN4_FORCE_NON_NAX", "1"),
            ("MLX_QWEN4_MOE_BM64", "0"),
            ("MLX_QWEN4_CUDA_FAST", "0"),
        ]);
        assert_eq!(exact_via_legacy, Plan::EXACT);
        assert!(exact_via_legacy.is_exact());
    }

    #[test]
    fn unified_plan_override_and_scoped_with_plan() {
        assert_eq!(lookup_map(&[("MLX_QWEN4_PLAN", "exact")]), Plan::EXACT);
        assert_eq!(
            lookup_map(&[("MLX_QWEN4_PLAN", "strict")]),
            Plan::STRICT_REFERENCE
        );
        assert_eq!(
            lookup_map(&[("MLX_QWEN4_PLAN", "exact,+tf32,-fused_decode_hc")]),
            Plan::EXACT.with(Plan::TF32).without(Plan::FUSED_DECODE_HC)
        );
        assert_eq!(
            lookup_map(&[("MLX_QWEN4_PLAN", "-int8_prefill_act,-moe_bm64")]),
            Plan::DEFAULT_FAST
                .without(Plan::INT8_PREFILL_ACT)
                .without(Plan::MOE_BM64)
        );

        let observed = with_plan(Plan::EXACT, || {
            let inner = Plan::current();
            let nested = with_plan(Plan::STRICT_REFERENCE, Plan::current);
            (inner, nested, Plan::current())
        });
        assert_eq!(observed, (Plan::EXACT, Plan::STRICT_REFERENCE, Plan::EXACT));
    }

    #[test]
    fn with_plan_governs_nax_bm64_tf32_int8_and_cuda_fast_routes_pure_cpu() {
        use super::super::decoder::prefix_state_fp32_enabled;
        use super::super::weights::linear::{
            CudaQ8PrefillMode, cuda_q8_prefill_mode, should_bypass_sym_q8_nax_fallback,
        };
        use super::super::weights::residency::{metal_nax_active, metal_nax_active_for};
        use super::super::{cuda_qwen4_fast_enabled_for, tf32_enabled};

        // Plan::EXACT must genuinely turn off every lossy Rust and C++ route
        // predicate without touching the Metal/CUDA GPU.
        with_plan(Plan::EXACT, || {
            assert!(!tf32_enabled(), "Plan::EXACT must disable tf32_enabled");
            assert!(
                !crate::array::enable_tf32(),
                "Plan::EXACT must disable MLX env::enable_tf32() on the calling thread"
            );
            assert!(
                !cuda_qwen4_fast_enabled_for(true),
                "Plan::EXACT must disable cuda_qwen4_fast_enabled"
            );
            assert!(
                !metal_nax_active_for(true),
                "Plan::EXACT must disable metal_nax_active_for"
            );
            assert!(
                !metal_nax_active(),
                "Plan::EXACT must short-circuit metal_nax_active to false"
            );
            assert!(
                prefix_state_fp32_enabled(),
                "Plan::EXACT must force FP32 prefix state"
            );
            assert_eq!(
                cuda_q8_prefill_mode(),
                CudaQ8PrefillMode::Bf16,
                "Plan::EXACT must force BF16 CUDA Q8 prefill mode"
            );
            assert!(
                cpp_nax_disabled(),
                "Plan::EXACT must disable NAX in C++ Metal primitives"
            );
            assert_eq!(
                cpp_moe_bm64_policy(),
                0,
                "Plan::EXACT must force MoE BM64 off in C++ Metal primitives"
            );
            assert!(
                cpp_int8_prefill_disabled(),
                "Plan::EXACT must disable INT8 prefill act in C++ Metal primitives"
            );
            assert!(
                should_bypass_sym_q8_nax_fallback("affine", 8, 32, true, true),
                "Plan::EXACT must bypass symmetric Q8_0 Metal NAX fallback (q8_symmetric_128)"
            );
            assert!(
                should_bypass_sym_q8_nax_fallback("affine", 8, 32, false, false),
                "Plan::EXACT must bypass symmetric Q8_0 Metal NAX fallback (biases == None)"
            );
            assert!(
                !should_bypass_sym_q8_nax_fallback("affine", 8, 32, false, true),
                "General affine Q8_0 with explicit biases does not trigger symmetric NAX bypass"
            );
            assert!(
                !should_bypass_sym_q8_nax_fallback("q4k", 4, 32, true, true),
                "Non-affine modes do not trigger symmetric Q8_0 NAX bypass"
            );
        });

        // Plan::DEFAULT_FAST must re-enable the fast routes cleanly.
        with_plan(Plan::DEFAULT_FAST, || {
            assert!(tf32_enabled());
            assert!(crate::array::enable_tf32());
            assert!(cuda_qwen4_fast_enabled_for(true));
            assert!(!cuda_qwen4_fast_enabled_for(false));
            assert!(metal_nax_active_for(true));
            assert!(!metal_nax_active_for(false));
            assert!(!prefix_state_fp32_enabled());
            assert!(!cpp_nax_disabled());
            assert_eq!(cpp_moe_bm64_policy(), -1);
            assert!(!cpp_int8_prefill_disabled());
            assert!(!should_bypass_sym_q8_nax_fallback(
                "affine", 8, 32, true, true
            ));
            assert!(!should_bypass_sym_q8_nax_fallback(
                "affine", 8, 32, false, false
            ));
        });

        // Selective bit clearing: disable ONLY MOE_BM64 while keeping NAX_ACCUM on.
        with_plan(Plan::DEFAULT_FAST.without(Plan::MOE_BM64), || {
            assert!(metal_nax_active_for(true));
            assert!(!cpp_nax_disabled());
            assert_eq!(cpp_moe_bm64_policy(), 0);
        });

        // Unwind safety: panic inside with_plan(Plan::EXACT) must restore C++ and Rust state.
        let panicked = std::panic::catch_unwind(|| {
            with_plan(Plan::EXACT, || {
                assert!(cpp_nax_disabled());
                panic!("simulated failure inside with_plan");
            });
        });
        assert!(panicked.is_err());
        with_plan(Plan::DEFAULT_FAST, || {
            assert!(!cpp_nax_disabled());
            assert_eq!(cpp_moe_bm64_policy(), -1);
        });
    }

    #[test]
    fn env_plan_exact_disables_mlx_tf32_across_threads_without_mlx_enable_tf32() {
        // When invoked as the isolated child process, verify the real startup path:
        // `MLX_QWEN4_PLAN=exact` with `MLX_ENABLE_TF32` unset must flip MLX's actual
        // `mlx::core::env::enable_tf32()` to `false` on both the main thread and a
        // freshly spawned worker thread (simulating Qwen4's dedicated ModelThread),
        // and `with_plan(Plan::DEFAULT_FAST, ...)` must restore `false` on exit.
        if std::env::var_os("MLX_QWEN4_PRECISION_CHILD_CHECK").is_some() {
            assert_eq!(Plan::current(), Plan::EXACT);
            assert!(
                !crate::array::enable_tf32(),
                "MLX_QWEN4_PLAN=exact must disable mlx::core::env::enable_tf32() on main thread"
            );
            assert!(cpp_nax_disabled());
            assert_eq!(cpp_moe_bm64_policy(), 0);
            assert!(cpp_int8_prefill_disabled());

            // Verify a separate worker thread (like ModelThread) also observes TF32=false
            // on its first Plan::current() read, and preserves it across nested with_plan.
            std::thread::spawn(|| {
                assert_eq!(Plan::current(), Plan::EXACT);
                assert!(
                    !crate::array::enable_tf32(),
                    "MLX_QWEN4_PLAN=exact must disable mlx::core::env::enable_tf32() on worker thread"
                );
                with_plan(Plan::DEFAULT_FAST, || {
                    assert!(crate::array::enable_tf32());
                    assert!(!cpp_nax_disabled());
                });
                // Restored to Plan::EXACT's TF32=false after leaving with_plan!
                assert!(
                    !crate::array::enable_tf32(),
                    "leaving with_plan must restore MLX_QWEN4_PLAN=exact's TF32=false"
                );
                assert!(cpp_nax_disabled());
            })
            .join()
            .expect("worker thread panicked");
            return;
        }

        // Parent test: verify legacy behavior first on an isolated thread (when
        // MLX_QWEN4_PLAN is unset and caller explicitly sets thread TF32, with_plan
        // restores the caller's previous thread TF32 mode).
        std::thread::spawn(|| {
            crate::array::set_thread_tf32(Some(false));
            assert!(!crate::array::enable_tf32());
            with_plan(Plan::DEFAULT_FAST, || {
                assert!(crate::array::enable_tf32());
            });
            assert!(
                !crate::array::enable_tf32(),
                "with_plan must restore prior explicit thread_tf32(Some(false))"
            );
            crate::array::set_thread_tf32(None);
        })
        .join()
        .expect("restore check thread panicked");

        // Spawn a clean child running only this test with `MLX_QWEN4_PLAN=exact`
        // and `MLX_ENABLE_TF32` explicitly removed. Pure CPU, zero GPU calls.
        let exe = std::env::current_exe().expect("current_exe");
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "models::qwen4_exp::precision::tests::env_plan_exact_disables_mlx_tf32_across_threads_without_mlx_enable_tf32",
                "--nocapture",
            ])
            .env("MLX_QWEN4_PRECISION_CHILD_CHECK", "1")
            .env("MLX_QWEN4_PLAN", "exact")
            .env_remove("MLX_ENABLE_TF32")
            .output()
            .expect("spawn child test");
        assert!(
            output.status.success(),
            "child test failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
