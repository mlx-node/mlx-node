#pragma once

#include <cstdint>
#include <cstdlib>

namespace mlx::core::qwen4_precision {

// Bit positions must match `mlx_core::models::qwen4_exp::precision::Plan`.
constexpr uint32_t kBitTf32 = 1u << 0;
constexpr uint32_t kBitInt8PrefillAct = 1u << 1;
constexpr uint32_t kBitNaxAccum = 1u << 4;
constexpr uint32_t kBitMoeBm64 = 1u << 5;

// Thread-local Plan bitmask override (`-1` = unset / follow default/env).
// Set by Rust `precision::with_plan(...)` and captured at Primitive
// construction time on the calling thread so async Metal `eval_gpu` sees the
// exact Plan active when the op was encoded.
int32_t get_thread_plan_bits();
int32_t set_thread_plan_bits(int32_t bits);

// Process-wide default Plan bitmask synced from `MLX_QWEN4_PLAN` (`-1` = unset).
int32_t get_default_plan_bits();
void set_default_plan_bits(int32_t bits);

// Effective Plan override (`thread_local` wins over process default, else `-1`).
inline int32_t effective_plan_bits() {
  const int32_t tls = get_thread_plan_bits();
  if (tls >= 0) {
    return tls;
  }
  return get_default_plan_bits();
}

// True when Apple10+ NAX accumulation is disabled by Plan or legacy
// `MLX_QWEN4_FORCE_NON_NAX`.
inline bool nax_disabled() {
  const int32_t plan = effective_plan_bits();
  if (plan >= 0) {
    return (static_cast<uint32_t>(plan) & kBitNaxAccum) == 0u;
  }
  static const bool env_force_non_nax = [] {
    const char* v = std::getenv("MLX_QWEN4_FORCE_NON_NAX");
    return v && v[0] != '\0' && v[0] != '0';
  }();
  return env_force_non_nax;
}

// Metal NAX MoE BM64 policy:
//   -1 = auto heuristic
//    0 = forced off
//    1 = forced on
inline int moe_bm64_policy() {
  const int32_t plan = effective_plan_bits();
  if (plan >= 0) {
    return ((static_cast<uint32_t>(plan) & kBitMoeBm64) == 0u) ? 0 : -1;
  }
  const char* env = std::getenv("MLX_QWEN4_MOE_BM64");
  if (env && env[0] != '\0') {
    return env[0] != '0' ? 1 : 0;
  }
  return -1;
}

// True when Plan explicitly disables Metal INT8 prefill activation
// quantization (returns false when no Plan override is active so legacy
// `MLX_QWEN4_INT8_ACT` controls it).
inline bool int8_prefill_disabled_by_plan() {
  const int32_t plan = effective_plan_bits();
  return plan >= 0 && (static_cast<uint32_t>(plan) & kBitInt8PrefillAct) == 0u;
}

}  // namespace mlx::core::qwen4_precision
