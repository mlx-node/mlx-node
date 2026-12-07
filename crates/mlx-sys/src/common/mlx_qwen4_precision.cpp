#include "mlx_qwen4_precision.h"

#include <atomic>

namespace mlx::core::qwen4_precision {

namespace {
thread_local int32_t g_thread_plan_bits = -1;
std::atomic<int32_t> g_default_plan_bits{-1};
}  // namespace

int32_t get_thread_plan_bits() {
  return g_thread_plan_bits;
}

int32_t set_thread_plan_bits(int32_t bits) {
  const int32_t prev = g_thread_plan_bits;
  g_thread_plan_bits = bits < 0 ? -1 : bits;
  return prev;
}

int32_t get_default_plan_bits() {
  return g_default_plan_bits.load(std::memory_order_acquire);
}

void set_default_plan_bits(int32_t bits) {
  g_default_plan_bits.store(bits < 0 ? -1 : bits, std::memory_order_release);
}

}  // namespace mlx::core::qwen4_precision

extern "C" {

int32_t mlx_qwen4_set_thread_plan(int32_t bits) {
  return mlx::core::qwen4_precision::set_thread_plan_bits(bits);
}

void mlx_qwen4_set_default_plan(int32_t bits) {
  mlx::core::qwen4_precision::set_default_plan_bits(bits);
}

bool mlx_qwen4_nax_disabled() {
  return mlx::core::qwen4_precision::nax_disabled();
}

int32_t mlx_qwen4_moe_bm64_policy() {
  return static_cast<int32_t>(mlx::core::qwen4_precision::moe_bm64_policy());
}

bool mlx_qwen4_int8_prefill_disabled() {
  return mlx::core::qwen4_precision::int8_prefill_disabled_by_plan();
}

}  // extern "C"
