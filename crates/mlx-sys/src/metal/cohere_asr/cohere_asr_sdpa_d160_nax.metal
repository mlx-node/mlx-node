// AOT Metal bidirectional Steel-NAX FlashAttention for head_dim = 160
// (Cohere Transcribe 2.0 encoder self-attention on gen-17+ / M5 GPUs).
//
// Prebuilt into paged_attn.metallib by build.rs (no JIT) as a separate TU from
// cohere_asr_sdpa_d160.metal. Uses MLX's vendored `attention_nax` (never
// `attention_nax_dsplit`, which fails `static_assert(TDh % 2 == 0)` for BD=160).

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"

instantiate_kernel(
    "cohere_asr_steel_attn_nax_bfloat16_d160",
    attention_nax,
    bfloat,
    64,
    32,
    160,
    160,
    4,
    1,
    bfloat,
    float)

instantiate_kernel(
    "cohere_asr_steel_attn_nax_float16_d160",
    attention_nax,
    half,
    64,
    32,
    160,
    160,
    4,
    1,
    half,
    float)

instantiate_kernel(
    "cohere_asr_steel_attn_nax_float32_d160",
    attention_nax,
    float,
    64,
    32,
    160,
    160,
    4,
    1,
    float,
    float)
// clang-format on

#endif  // defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
