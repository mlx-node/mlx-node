// AOT Metal bidirectional Steel FlashAttention for head_dim = 160
// (Cohere Transcribe 2.0 encoder self-attention).
//
// Prebuilt into paged_attn.metallib by build.rs (no JIT).
// Uses MLX's vendored Steel attention kernel (non-NAX simdgroup_matrix path):
// - bfloat16 / float16: BQ=32, BK=16, BD=160, BV=160, WM=4, WN=1 (~18 KiB TG mem)
// - float32: BQ=32, BK=16, BD=160, BV=160, WM=4, WN=2 (~12.5 KiB TG mem,
//   q_in_registers=true; WN=1 would exceed 32 KiB TG memory)

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h"

instantiate_kernel(
    "cohere_asr_steel_attn_bfloat16_d160",
    attention,
    bfloat16_t,
    32,
    16,
    160,
    160,
    4,
    1,
    bfloat16_t,
    float)

instantiate_kernel(
    "cohere_asr_steel_attn_float16_d160",
    attention,
    half,
    32,
    16,
    160,
    160,
    4,
    1,
    half,
    float)

instantiate_kernel(
    "cohere_asr_steel_attn_float32_d160",
    attention,
    float,
    32,
    16,
    160,
    160,
    4,
    2,
    float,
    float)
// clang-format on
