#pragma once

// ggml K-quant and IQ formats, read-only. Each sub-block is affine
// (value = scale * code + bias), a 16-entry codebook, or (the grid formats
// IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S) a signed grid
// lookup, under a float16 super-block scale. `scales` holds the integer sub-block
// scales (int8, or interleaved uint8 (sc, m) pairs for q2k/q4k/q5k; the grid
// formats' per-unit companion bytes, uint8); `biases` holds the float16
// super-block d (and dmin for q2k/q4k/q5k) -- a scale, not a bias. The
// affine modes (A4G64 ..) are the exception: MLX's own bfloat16 scale and
// bias per group, read as stored.
//
// Per-mode traits (super_ratio, has_sub_min, kind, scale_shift,
// scale_bytes_per_group) are the single C++ description of a mode; the Metal
// side mirrors them per kernel instantiation (metal/kquant/kquant_mode.h) and
// the Rust side in quant_dispatch::kquant_mode_params.

#include "mlx/array.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"
#include "mlx/utils.h"

#include <optional>
#include <string>
#include <string_view>
#include <tuple>

namespace mlx::core::kquant {

enum class Mode {
  Q6K,
  Q4K,
  Q5K,
  Q3K,
  IQ4NL,
  IQ4XS,
  // ggml IQ3_S in its packed grid form (mode string "iq3s", bits 3).
  IQ3S,
  Q2K,
  IQ2XXS,
  IQ2XS,
  IQ2S,
  IQ3XXS,
  IQ1S,
  IQ1M,
  // The legacy IQ3_S import: every value expanded to a signed 8-bit code
  // (mode string "iq3s8", bits 8). Artifacts converted before the packed
  // form carry `mode: "iq3s", bits: 8`; resolve_mode maps them here, so
  // they keep loading. Nothing produces this form any more.
  IQ3S8,
  // MLX's affine quantization (`quantize(..., mode="affine")`) read through
  // the K-quant kernels: the same LSB-first codes, `.scales` the bfloat16
  // scale per group, `.biases` the bfloat16 bias per group. Metal kernels
  // exist for the Tiled64 layout only; row-major affine stays on MLX's own
  // route. "a<bits>g<group_size>": the two pairs `mlx convert` emits with
  // bfloat16 companions (Q4/g64 bodies, Q8/g64 routers and heads); the
  // kernels are parametric, so another pair is an enum value, a dispatch arm
  // and its instantiation lines away.
  A4G64,
  A8G64
};

// How a mode's codes turn into values. Mirrors KQ_LINEAR .. KQ_GRID_IQ1M in
// metal/kquant/kquant_mode.h (same values) and quant_dispatch::KQuantKind.
//   Linear    scale * code + bias on the packed integer code
//   Codebook  scale * table[code], the 16-entry IQ4_NL grid
//   Int8      scale * int8 (iq3s8: the grid value expanded to a byte)
//   Grid*     scale * signed grid magnitude, one kind per grid format since
//             they share no byte layout (metal/kquant/kquant_grid.h)
//   Affine    scale * code + bias with a bfloat16 scale and bias per group
enum class Kind : int {
  Linear = 0,
  Codebook = 1,
  Int8 = 2,
  GridIQ2XXS = 3,
  GridIQ2XS = 4,
  GridIQ2S = 5,
  GridIQ3XXS = 6,
  GridIQ1S = 7,
  GridIQ1M = 8,
  GridIQ3S = 9,
  Affine = 10
};

constexpr bool is_grid(Kind kind) {
  return kind >= Kind::GridIQ2XXS && kind <= Kind::GridIQ3S;
}

// In-memory layout of a 2-D K-quant weight and its companions.
//
//   RowMajor  .weight [N][K*bits/32], .scales [N][K/gs*pg], .biases
//             [N][K/(gs*sr)*pg]: the on-disk contract (gguf_kquant.rs).
//   Tiled64   the same bytes permuted so 64 consecutive rows interleave per
//             32-code unit (codes) and per 256-value super-block
//             (companions): .weight [N/64][K/32][64][bits] u32, .scales
//             [N/64][K/256][64][sr*pg], .biases [N/64][K/256][64][ps]
//             (pg = scale_bytes_per_group, ps = bias_entries_per_super_block;
//             IQ4_NL: sr = 1, so per 32-value block). A unit's bits are
//             unchanged; only unit addresses move, so a 64-column
//             threadgroup reads one contiguous 64*bits*4-byte run per step
//             instead of 64 rows K/2 bytes apart, and a row's super-block
//             scales stay one 16-byte load. The arrays keep
//             their 2-D shape; the layout rides on the mode string as the
//             "@t64" suffix (kTiledSuffix) so every consumer sees it. Only a
//             transposed matmul (x @ w.T) on a 2-D weight with N % 64 == 0
//             and K % 256 == 0 accepts it.
enum class Layout { RowMajor, Tiled64 };
constexpr int kTileRows = 64;
constexpr std::string_view kTiledSuffix = "@t64";

struct ModeLayout {
  Mode mode;
  Layout layout;
};

// The bare mode names only ("q4k"); a layout suffix is not a mode.
std::optional<Mode> parse_mode(std::string_view mode);
// The mode the caller's (mode, bits) pair names: `mode` itself, except that
// IQ3S with bits == 8 is the legacy expanded import IQ3S8 (the on-disk
// `mode: "iq3s", bits: 8` of artifacts converted before the packed form).
// Every entry point resolves through here before validating `bits`.
constexpr Mode resolve_mode(Mode mode, std::optional<int> bits) {
  return (mode == Mode::IQ3S && bits.has_value() && *bits == 8) ? Mode::IQ3S8
                                                                 : mode;
}
// "q4k" -> {Q4K, RowMajor}, "q4k@t64" -> {Q4K, Tiled64}.
std::optional<ModeLayout> parse_mode_layout(std::string_view mode);
const char *mode_name(Mode mode);
const char *layout_suffix(Layout layout);

// Groups one super-block spans; a super-block always covers
// group_size * super_ratio == 256 values (IQ4_NL: one 32-value block).
constexpr int super_ratio(Mode mode) {
  switch (mode) {
  case Mode::Q6K:
  case Mode::Q3K:
  case Mode::Q2K:
    return 16;
  case Mode::Q4K:
  case Mode::Q5K:
  case Mode::IQ4XS:
  case Mode::IQ3S:
  case Mode::IQ3S8:
  case Mode::IQ2XXS:
  case Mode::IQ2XS:
  case Mode::IQ2S:
  case Mode::IQ3XXS:
  case Mode::IQ1S:
  case Mode::IQ1M:
    return 8;
  case Mode::A4G64:
  case Mode::A8G64:
    return 4;
  case Mode::IQ4NL:
    return 1;
  }
  return 0;
}

// q2k/q4k/q5k interleave a minimum with every scale at both levels.
constexpr bool has_sub_min(Mode mode) {
  return mode == Mode::Q4K || mode == Mode::Q5K || mode == Mode::Q2K;
}

constexpr bool uses_iq4nl_grid(Mode mode) {
  return mode == Mode::IQ4NL || mode == Mode::IQ4XS;
}

// The MLX affine modes: Metal kernels in the Tiled64 layout only.
constexpr bool is_affine(Mode mode) {
  return mode == Mode::A4G64 || mode == Mode::A8G64;
}

constexpr Kind kind(Mode mode) {
  switch (mode) {
  case Mode::IQ4NL:
  case Mode::IQ4XS:
    return Kind::Codebook;
  case Mode::IQ3S8:
    return Kind::Int8;
  case Mode::A4G64:
  case Mode::A8G64:
    return Kind::Affine;
  case Mode::Q6K:
  case Mode::Q4K:
  case Mode::Q5K:
  case Mode::Q3K:
  case Mode::Q2K:
    return Kind::Linear;
  case Mode::IQ2XXS:
    return Kind::GridIQ2XXS;
  case Mode::IQ2XS:
    return Kind::GridIQ2XS;
  case Mode::IQ2S:
    return Kind::GridIQ2S;
  case Mode::IQ3XXS:
    return Kind::GridIQ3XXS;
  case Mode::IQ1S:
    return Kind::GridIQ1S;
  case Mode::IQ1M:
    return Kind::GridIQ1M;
  case Mode::IQ3S:
    return Kind::GridIQ3S;
  }
  return Kind::Linear;
}

constexpr bool is_grid(Mode mode) { return is_grid(kind(mode)); }

// Power-of-two exponent every decoded scale is multiplied by, in fp32 and
// exactly (scale *= 2^scale_shift): ggml's `d * (0.5 + sc) * 0.25` (IQ2_*),
// `* 0.5` (IQ3_XXS) and `d * (2 sc + 1) * (g +- 1/8)` (IQ1_*) become
// `d * (1 + 2 sc) * 2^shift` times an integer, bit for bit. 0 for every
// affine / codebook / int8 mode and for IQ3_S, whose ggml scale is
// `d * (1 + 2 sc)` as written.
constexpr int scale_shift(Mode mode) {
  switch (mode) {
  case Mode::IQ2XXS:
  case Mode::IQ2XS:
  case Mode::IQ2S:
  case Mode::IQ1S:
  case Mode::IQ1M:
    return -3;
  case Mode::IQ3XXS:
    return -2;
  default:
    return 0;
  }
}

// Bytes of `.scales` per group: an (sc, m) pair, one sub-scale, or the grid
// format's companion bytes (kquant_grid.h: IQ2_XXS / IQ3_XXS the sign-scale
// word, IQ2_XS the scale nibbles, IQ2_S qh + scales, IQ1_S the qh halfword,
// IQ1_M qh + scales, IQ3_S qh + the scale nibble). The per-super-block
// companion stride is super_ratio * scale_bytes_per_group.
constexpr int scale_bytes_per_group(Mode mode) {
  switch (mode) {
  case Mode::IQ2XXS:
  case Mode::IQ3XXS:
    return 4;
  case Mode::IQ2XS:
    return 1;
  case Mode::IQ2S:
  case Mode::IQ1S:
  case Mode::IQ3S:
    return 2;
  case Mode::IQ1M:
    return 3;
  default:
    // The affine modes: one bfloat16 scale.
    return (has_sub_min(mode) || is_affine(mode)) ? 2 : 1;
  }
}

// Entries of `.biases` per super-block: (d, dmin) or d alone; one bias per
// group for the affine modes.
constexpr int bias_entries_per_super_block(Mode mode) {
  return is_affine(mode) ? super_ratio(mode) : (has_sub_min(mode) ? 2 : 1);
}

// `.scales` dtype: the (sc, m) modes and the grid formats carry unsigned
// bytes, the symmetric K-quants and IQ4 / iq3s8 signed sub-scales, the
// affine modes bfloat16 scales.
inline Dtype scales_dtype(Mode mode) {
  if (is_affine(mode)) {
    return bfloat16;
  }
  return (has_sub_min(mode) || is_grid(mode)) ? uint8 : int8;
}

// `.biases` dtype: ggml's float16 d, or the affine modes' bfloat16 bias.
inline Dtype biases_dtype(Mode mode) {
  return is_affine(mode) ? bfloat16 : float16;
}

// For the grid formats `bits` is the unit's `.weight` word count (1 to 3),
// not a code width: every unit is 32 values whatever the index width.
constexpr int default_bits(Mode mode) {
  switch (mode) {
  case Mode::Q6K:
    return 6;
  case Mode::Q4K:
  case Mode::IQ4NL:
  case Mode::IQ4XS:
    return 4;
  case Mode::Q5K:
    return 5;
  case Mode::Q3K:
  case Mode::IQ3S:
    return 3;
  case Mode::Q2K:
  case Mode::IQ2XS:
  case Mode::IQ2S:
  case Mode::IQ3XXS:
    return 2;
  case Mode::IQ3S8:
  case Mode::A8G64:
    return 8;
  case Mode::A4G64:
    return 4;
  case Mode::IQ2XXS:
  case Mode::IQ1S:
  case Mode::IQ1M:
    return 1;
  }
  return 0;
}

constexpr int default_group_size(Mode mode) {
  if (is_affine(mode)) {
    return 64;
  }
  return (mode == Mode::Q6K || mode == Mode::Q3K || mode == Mode::Q2K) ? 16
                                                                       : 32;
}

// `lane_tiers`: x is 16, 24 or 32 rows, each block of 8 a lane that must get
// the bits an 8-row call gives it alone (lane_tier_available asks first; a
// shape the tier cannot hold throws at eval). Rows whose own 8-row call does
// not take the tier (x at a byte offset not divisible by 8) run that call per
// lane.
array quantized_matmul(const array &x, const array &w, const array &scales,
                       const std::optional<array> &biases, bool transpose,
                       std::optional<int> group_size, std::optional<int> bits,
                       Mode mode, StreamOrDevice s = {},
                       Layout layout = Layout::RowMajor,
                       bool lane_tiers = false);

array gather_qmm(const array &x, const array &w, const array &scales,
                 const std::optional<array> &biases,
                 std::optional<array> lhs_indices,
                 std::optional<array> rhs_indices, bool transpose,
                 std::optional<int> group_size, std::optional<int> bits,
                 Mode mode, bool sorted_indices, StreamOrDevice s = {});

// x [..B, 1, K] @ w[rhs_indices].T with rhs_indices [..B] ascending: the
// sorted-rhs kernel at every B and expert count, on one fixed tile, so a
// row's bits do not depend on how many rows or experts share the call.
array gather_qmm_sorted_rhs(const array &x, const array &w,
                            const array &scales,
                            const std::optional<array> &biases,
                            const array &rhs_indices,
                            std::optional<int> group_size,
                            std::optional<int> bits, Mode mode,
                            StreamOrDevice s = {},
                            bool allow_tf32 = false,
                            int max_y_tiles = 0,
                            int max_group = 0);

array dequantize(const array &w, const array &scales,
                 const std::optional<array> &biases,
                 std::optional<int> group_size, std::optional<int> bits,
                 Mode mode, std::optional<Dtype> dtype, StreamOrDevice s = {});

// Every kernel the Metal dispatcher can request from paged_attn.metallib.
// `nax` kernels are requested only when `metal::is_nax_available()`. Defined in
// Metal builds only.
struct KernelName {
  std::string name;
  bool nax;
};
std::vector<KernelName> metal_kernel_names();

// Whether a Tiled64 bfloat16 x @ w.T of (M, N, K) at `bits` per weight
// takes a tensor-op row tier (qmm_m8/m16/m32_nax_t64) on this device:
// M = 8..32, NAX available, and a grid that reaches the split rule's target
// (mlx_kquant_metal.cpp use_qmm_m8_nax). Defined in Metal builds only; for
// the route tests.
// `affine`: the affine contracts' rule (8..32-row tiers behind the grid
// rule); the K-quant modes take the 8-row tier at M = 8 only.
bool tiled_tensor_op_tier(int M, int N, int K, int bits, bool affine);

// The M from which a transposed x @ w.T of (K, N) leaves the matvec kernels
// for the GEMM on this device (MLX's qmv batch limit by GPU generation and
// shape, or MLX_QMM_SPLITK_MIN_M); 0 without Metal. For the route tests.
// Shared policy/workspace for independently formatted projection segments.
int tiled_projection_splits(int N, int K);
int kquant_tiled_splits(int N, int K, int cores);
bool tiled_projection_spread(const Stream& stream);
array tiled_projection_counters(const Stream& stream, int tiles);
int tiled_qmv_vector_limit(int K, int N);
// Whether a Tiled64 bfloat16 x @ w.T of (N, K) in `mode` takes the 8-row
// tensor-op tier at M = 8 on this device, so its 16/32-row tier gives each
// lane of 8 rows that call's bits. False without Metal or NAX.
bool lane_tier_available(Mode mode, int N, int K);

void prepared_sg8_matmul_eval(const std::vector<array>& inputs, array& out,
                              const Stream& stream);

// What the store of the Tiled64 tensor-op GEMM does with its operand `aux`:
//   Residual       (1): 2D `aux` (shaped as output) -> `aux + y`
//   Swiglu         (2): 2D `aux` (shaped as output) -> `sigmoid(aux) * aux * y`
//   Bias           (3): 1D `aux` (`[N]` bf16) -> `y + aux[n]` (M >= 65 p128)
//   BiasGeluApprox (4): 1D `aux` (`[N]` bf16) -> `gelu_approx(y + aux[n])` (M >= 65 p128)
enum class StoreEpilogue { Residual = 1, Swiglu = 2, Bias = 3, BiasGeluApprox = 4 };

// Whether a bfloat16 x @ w.T of (M, N, K) on a Tiled64 `mode` weight runs
// the plain KQuantMatmul on the tensor-op GEMM (qmm_t_nax_t64) on this
// device, and the mode has the epilogue kernels: the only shapes the
// epilogue op accepts, since it must give the plain GEMM's sums. Defined in
// Metal builds only.
bool store_epilogue_route(Mode mode, int M, int N, int K);

// x @ w.T on a Tiled64 weight with `epilogue` in the GEMM store, or nullopt
// when store_epilogue_route refuses the shapes, the dtypes are not bfloat16,
// or aux is not shaped as the output.
std::optional<array> quantized_matmul_epilogue(
    const array &x, const array &w, const array &scales, const array &biases,
    const array &aux, Mode mode, StoreEpilogue epilogue);

class KQuantMatmulEpilogue : public UnaryPrimitive {
public:
  KQuantMatmulEpilogue(Stream stream, int group_size, int bits, Mode mode,
                       StoreEpilogue epilogue)
      : UnaryPrimitive(stream), group_size_(group_size), bits_(bits),
        mode_(mode), epilogue_(epilogue) {}

  void eval_cpu(const std::vector<array> &inputs, array &out) override;
  void eval_gpu(const std::vector<array> &inputs, array &out) override;

  DEFINE_NAME(KQuantMatmulEpilogue)
  bool is_equivalent(const Primitive &other) const override;
  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override;

private:
  int group_size_;
  int bits_;
  Mode mode_;
  StoreEpilogue epilogue_;
};

// Fused Tiled64 Q6_K/Q5_K BF16 prefill GEMM + LoRA Up (`x @ w.T + h @ up^T`
// + optional 1D bias + optional GELU approx) via Metal 4 NAX `p128_bf16`
// (`M >= 18`, `N % 64 == 0`, `K % 256 == 0`, `R >= 16`). Returns nullopt when
// unavailable or off-contract.
std::optional<array> quantized_matmul_lora_epilogue(
    const array &x, const array &w, const array &scales, const array &biases,
    const std::optional<array> &bias, const array &lora_h, const array &lora_up,
    Mode mode, bool apply_gelu, StreamOrDevice s = {});

// Fused Tiled64 Q6_K/Q5_K BF16 prefill GEMM + optional LoRA Up + optional 1D
// bias + GELU approx with inline per-64 symmetric INT8 `(xq, x_sa)` emission
// matching `qwen4_tiled64_int8_quantize` bit-for-bit (`M >= 18`, `N % 64 == 0`,
// `K % 256 == 0`). When `emit_bf16` is true, also returns the BF16 output `y`
// in `std::get<0>`; otherwise `std::get<0>` is `std::nullopt`.
std::optional<std::tuple<std::optional<array>, array, array>>
quantized_matmul_gelu_i8out(
    const array &x, const array &w, const array &scales, const array &biases,
    const std::optional<array> &bias, const std::optional<array> &lora_h,
    const std::optional<array> &lora_up, Mode mode, bool emit_bf16,
    StreamOrDevice s = {});

class KQuantMatmulLoraEpilogue : public UnaryPrimitive {
public:
  KQuantMatmulLoraEpilogue(Stream stream, int group_size, int bits, Mode mode,
                           bool has_bias, bool apply_gelu)
      : UnaryPrimitive(stream), group_size_(group_size), bits_(bits),
        mode_(mode), has_bias_(has_bias), apply_gelu_(apply_gelu) {}

  void eval_cpu(const std::vector<array> &inputs, array &out) override;
  void eval_gpu(const std::vector<array> &inputs, array &out) override;

  DEFINE_NAME(KQuantMatmulLoraEpilogue)
  bool is_equivalent(const Primitive &other) const override;
  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override;

private:
  int group_size_;
  int bits_;
  Mode mode_;
  bool has_bias_;
  bool apply_gelu_;
};

class KQuantMatmulGeluI8Out : public Primitive {
public:
  KQuantMatmulGeluI8Out(Stream stream, int group_size, int bits, Mode mode,
                        bool has_bias, bool has_lora, bool emit_bf16)
      : Primitive(stream), group_size_(group_size), bits_(bits), mode_(mode),
        has_bias_(has_bias), has_lora_(has_lora), emit_bf16_(emit_bf16) {}

  void eval_cpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override;
  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override;

  DEFINE_NAME(KQuantMatmulGeluI8Out)
  bool is_equivalent(const Primitive &other) const override;
  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override;

private:
  int group_size_;
  int bits_;
  Mode mode_;
  bool has_bias_;
  bool has_lora_;
  bool emit_bf16_;
};

// Whether `mode` has Tiled64 INT8-activation NAX prefill kernels
// (`kquant_prefill_int8_nax.metal`).
constexpr bool is_int8_prefill_mode(Mode mode) {
  return mode == Mode::Q4K || mode == Mode::Q5K || mode == Mode::IQ4XS ||
         mode == Mode::IQ4NL || mode == Mode::IQ3S;
}

// Quantize a bfloat16 activation `[..., M, K]` (`K % 256 == 0`) per 64-element
// group to `(xq: int8 [M_pad, K], x_sa: float32 [K/64, M_pad],
// x_ysum: float32 [M_pad, U_pad])` with `M_pad = ((M + 31) / 32) * 32` and
// `U_pad = (((K / 32) + 15) / 16) * 16`, or nullopt when the INT8 prefill
// kernels are unavailable or operands are off-contract.
std::optional<std::tuple<array, array, array>>
quantize_prefill_int8(const array &x, StreamOrDevice s = {});

// Whether a Q4_K Tiled64 weight has been compacted into the lossless uniform
// sub-block representation (`biases` is float32 `[N, K/128]` holding pre-baked
// `float2(d*sc, -dmin*m)` per 256-elem super-block, and `scales` is a 1-byte
// uint8 sentinel `[1]`).
inline bool is_q4k_uniform(Mode mode, Layout layout, const array &biases) {
  return mode == Mode::Q4K && layout == Layout::Tiled64 &&
         biases.dtype() == float32;
}

// Whether Apple10+ Metal 4 NAX MatmulLaneQuads Q4_K kernels (including uniform
// `q4ku`) are supported on the active GPU device and present in
// `paged_attn.metallib`.
bool q4k_matrix_nax_supported();

// Whether Apple10+ Metal 4 NAX MatmulLaneQuads non-uniform UpWithGate SwiGLU
// decode kernels (`M = 1..32`, BF16) are supported for `mode` (`Mode::Q4K` or
// `Mode::IQ3S`) on the active GPU device and present in `paged_attn.metallib`.
bool matrix_nax_swiglu_supported(Mode mode);

// Supported modes for fused single-dispatch stacked `gate|up` SwiGLU 8-SG
// MatmulLaneQuads (`silu(gate) * up` directly into `[..., N_half]` BF16 from
// merged `[2 * N_half, K]` Tiled64 weights).
constexpr bool is_swiglu_stacked_mode(Mode mode) {
  return mode == Mode::Q4K || mode == Mode::IQ3S || mode == Mode::A4G64;
}

// Whether Apple10+ Metal 4 NAX MatmulLaneQuads stacked `gate|up` SwiGLU decode
// kernels (`M = 1..32`, BF16) are supported for `mode` (`Q4K`, `IQ3S`, `A4G64`)
// on the active GPU device and present in `paged_attn.metallib`.
bool matrix_nax_swiglu_stacked_supported(Mode mode);

// Fused stacked `gate|up` SwiGLU 8-SG MatmulLaneQuads matmul computing
// `silu(x @ W_gate.T) * (x @ W_up.T)` directly from merged `[2 * N_half, K]`
// Tiled64 weights into `[..., N_half]` BF16 (`N_half % 64 == 0`, `K % 256 == 0`).
// Returns nullopt when off-contract or unsupported.
std::optional<array> quantized_matmul_swiglu_stacked(
    const array &x, const array &w, const array &scales, const array &biases,
    Mode mode, bool lane_tiers = false, StreamOrDevice s = {});

class KQuantMatmulSwigluStacked : public UnaryPrimitive {
public:
  KQuantMatmulSwigluStacked(Stream stream, Mode mode, bool lane_tiers = false)
      : UnaryPrimitive(stream), mode_(mode), lane_tiers_(lane_tiers) {}

  void eval_cpu(const std::vector<array> &inputs, array &out) override;
  void eval_gpu(const std::vector<array> &inputs, array &out) override;

  DEFINE_NAME(KQuantMatmulSwigluStacked)
  bool is_equivalent(const Primitive &other) const override;
  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override;

private:
  Mode mode_;
  bool lane_tiers_;
};

// Supported `(mode_a, mode_b)` pairs for fused dual-quant 8-SG MatmulLaneQuads
// (`concat(x @ w_a.T, x @ w_b.T, axis=-1)` -> `[..., N_a + N_b]` BF16,
// `1 <= M <= 32`, `N_a % 64 == 0`, `N_b % 64 == 0`, `K % 256 == 0`).
constexpr bool is_dual_matrix_pair(Mode mode_a, Mode mode_b) {
  return (mode_a == Mode::Q5K && mode_b == Mode::IQ3S) ||
         (mode_a == Mode::Q5K && mode_b == Mode::Q4K) ||
         (mode_a == Mode::Q4K && mode_b == Mode::IQ3S) ||
         (mode_a == Mode::Q6K && mode_b == Mode::IQ3S);
}

// Fused dual-quant Tiled64 8-SG MatmulLaneQuads matmul computing
// `concat(x @ w_a.T, x @ w_b.T, axis=-1)` in one Metal 4 dispatch for
// `1 <= M <= 32` BF16 activations and supported `(mode_a, mode_b)` pairs.
// Returns nullopt when off-contract or unsupported.
std::optional<array> quantized_matmul_dual_matrix(
    const array &x,
    const array &w_a, const array &scales_a, const array &biases_a, Mode mode_a,
    const array &w_b, const array &scales_b, const array &biases_b, Mode mode_b,
    StreamOrDevice s = {});

class KQuantDualMatmulMatrix : public UnaryPrimitive {
public:
  KQuantDualMatmulMatrix(Stream stream, Mode mode_a, Mode mode_b)
      : UnaryPrimitive(stream), mode_a_(mode_a), mode_b_(mode_b) {}

  void eval_cpu(const std::vector<array> &inputs, array &out) override;
  void eval_gpu(const std::vector<array> &inputs, array &out) override;

  DEFINE_NAME(KQuantDualMatmulMatrix)
  bool is_equivalent(const Primitive &other) const override;
  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override;

private:
  Mode mode_a_;
  Mode mode_b_;
};

// `x @ w.T` on a Tiled64 Q4_K (general or uniform `q4ku`) weight producing
// FP32 output directly from the MatmulLaneQuads / uniform column accumulator
// (`M = 3..32` general, `M = 1..32` uniform; bfloat16 `x`). Returns nullopt
// when off-contract or unsupported.
std::optional<array> quantized_matmul_q4k_f32(
    const array &x, const array &w, const array &scales, const array &biases,
    StreamOrDevice s = {});

class KQuantMatmulQ4KF32 : public UnaryPrimitive {
public:
  explicit KQuantMatmulQ4KF32(Stream stream) : UnaryPrimitive(stream) {}

  void eval_cpu(const std::vector<array> &inputs, array &out) override;
  void eval_gpu(const std::vector<array> &inputs, array &out) override;

  DEFINE_NAME(KQuantMatmulQ4KF32)
  bool is_equivalent(const Primitive &other) const override;
  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override;
};

// Fused 2-stage Tiled64 Q4_K (general or uniform `q4ku`, `1 <= M <= 32`,
// `N % 64 == 0`, `K % 256 == 0`, bfloat16 `x`) GPU argmax with optional exact
// softcap (`softcap > 0 ? softcap * tanh(clamp(x / softcap, -20, 20)) : x`)
// returning `[M]` int32 without writing `[M, N]` logits to DRAM. Returns
// nullopt when off-contract or unsupported.
std::optional<array> quantized_matmul_q4k_argmax(
    const array &x, const array &w, const array &scales, const array &biases,
    float softcap = 0.0f, StreamOrDevice s = {});

// Option bitmask for `quantized_matmul_q4k_topk64` / `KQuantMatmulQ4KTopK64`:
//   - `kTopK64FlagSkipMass`: skip full-vocab online-softmax mass computation in
//     Stage 1 and Stage 2, writing deterministic zeros `{0, 0, 0}` to `outputs[2]`.
//   - `kTopK64FlagAscending`: emit `(out_ids, out_vals)` in ascending
//     `(val ASC, id DESC)` order (putting max / smallest-id tie at `top_k - 1`),
//     matching `desc.take(rev_idx, -1)` bit-for-bit without extra `take` ops.
constexpr uint32_t kTopK64FlagSkipMass = 1u << 0;
constexpr uint32_t kTopK64FlagAscending = 1u << 1;
constexpr uint32_t kTopK64ValidFlagsMask =
    kTopK64FlagSkipMass | kTopK64FlagAscending;

// Fused 2-stage zero-DRAM Tiled64 Q4_K (general or uniform `q4ku`,
// `1 <= M <= 32`, `N % 64 == 0`, `K % 256 == 0`, `1 <= valid_vocab <= N`,
// `1 <= top_k <= 64`, bfloat16 `x`) softcap + suppressed-token mask +
// optional full-vocab online-softmax mass + top-K returning
// `(top_ids [M, top_k] int32, top_vals [M, top_k] f32, row_masses [M, 3] uint32)`
// (`uint32`: bit-packed `(max_bits, sum_bits, admissible_count)`, or all zeros
// when `kTopK64FlagSkipMass` is set) in descending `(val DESC, id ASC)` order
// by default (or ascending `(val ASC, id DESC)` when `kTopK64FlagAscending` is
// set). `suppressed_token == UINT32_MAX` disables token suppression;
// `valid_vocab == 0` uses full `N`.
std::optional<std::tuple<array, array, array>> quantized_matmul_q4k_topk64(
    const array &x, const array &w, const array &scales, const array &biases,
    int valid_vocab, int top_k, float softcap, uint32_t suppressed_token,
    uint32_t flags = 0, StreamOrDevice s = {});

#ifdef MLX_NODE_CUDA_ENABLED
// Direct FP32-output Tiled64 Q4_K (standard or uniform) matmul on CUDA
// (`1 <= M <= 32`, `N % 64 == 0`, `K % 256 == 0`, bfloat16 `x`), using the
// exact same floating-point accumulation order as
// `quantized_matmul_q4k_argmax_cuda`.
std::optional<array> quantized_matmul_q4k_f32_cuda(
    const array &x, const array &w, const array &scales, const array &biases,
    StreamOrDevice s = {});

// Zero-DRAM 2-stage Tiled64 Q4_K (standard or uniform) softcapped argmax on
// CUDA (`1 <= M <= 32`, `N % 64 == 0`, `K % 256 == 0`, bfloat16 `x`).
std::optional<array> quantized_matmul_q4k_argmax_cuda(
    const array &x, const array &w, const array &scales, const array &biases,
    float softcap = 0.0f, StreamOrDevice s = {});
#endif

class KQuantMatmulQ4KArgmax : public UnaryPrimitive {
public:
  explicit KQuantMatmulQ4KArgmax(Stream stream, float softcap = 0.0f)
      : UnaryPrimitive(stream), softcap_(softcap) {}

  void eval_cpu(const std::vector<array> &inputs, array &out) override;
  void eval_gpu(const std::vector<array> &inputs, array &out) override;

  DEFINE_NAME(KQuantMatmulQ4KArgmax)
  bool is_equivalent(const Primitive &other) const override;
  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override;

private:
  float softcap_;
};

class KQuantMatmulQ4KTopK64 : public Primitive {
public:
  KQuantMatmulQ4KTopK64(Stream stream, int valid_vocab, int top_k,
                        float softcap, uint32_t suppressed_token,
                        uint32_t flags = 0)
      : Primitive(stream), valid_vocab_(valid_vocab), top_k_(top_k),
        softcap_(softcap), suppressed_token_(suppressed_token), flags_(flags) {}

  void eval_cpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override;
  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override;

  DEFINE_NAME(KQuantMatmulQ4KTopK64)
  bool is_equivalent(const Primitive &other) const override;
  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override;

private:
  int valid_vocab_;
  int top_k_;
  float softcap_;
  uint32_t suppressed_token_;
  uint32_t flags_;
};

// `x @ w.T` on a Tiled64 weight using pre-quantized `(xq, x_sa, x_ysum)` from
// `quantize_prefill_int8`, with `epilogue` in `{0 (none), 1 (residual),
// 2 (swiglu)}` and `aux` shaped as `out_shape` when `epilogue != 0`.
std::optional<array> quantized_matmul_int8(
    const array &xq, const array &x_sa, const array &x_ysum, const array &w,
    const array &scales, const array &biases, const std::optional<array> &aux,
    const Shape &orig_shape, Mode mode, int epilogue, StreamOrDevice s = {});

// Fused Q4_K / uniform Q4_KU INT8-activation prefill GEMM + SwiGLU (`silu(aux)
// * (x @ w.T)`) directly emitting `(out_xq [M_pad, N] int8,
// out_x_sa [N/64, M_pad] float32, out_x_ysum [M_pad, U_pad_out] float32)` for
// downstream `down_proj`, avoiding the `[M, N]` BF16 intermediate in DRAM.
std::optional<std::tuple<array, array, array>>
quantized_matmul_int8_swiglu_i8out(
    const array &xq, const array &x_sa, const array &x_ysum, const array &w,
    const array &scales, const array &biases, const array &aux,
    const Shape &orig_shape, Mode mode, StreamOrDevice s = {});

class KQuantMatmulInt8SwigluI8Out : public Primitive {
public:
  KQuantMatmulInt8SwigluI8Out(Stream stream, Mode mode, int M, int N)
      : Primitive(stream), mode_(mode), M_(M), N_(N) {}

  void eval_cpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override;
  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override;

  DEFINE_NAME(KQuantMatmulInt8SwigluI8Out)
  bool is_equivalent(const Primitive &other) const override;
  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override;

private:
  Mode mode_;
  int M_;
  int N_;
};

class KQuantQuantizePrefillInt8 : public Primitive {
public:
  explicit KQuantQuantizePrefillInt8(Stream stream) : Primitive(stream) {}

  void eval_cpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override;
  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override;

  DEFINE_NAME(KQuantQuantizePrefillInt8)
  bool is_equivalent(const Primitive &other) const override;
  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override;
};

class KQuantMatmulInt8 : public UnaryPrimitive {
public:
  KQuantMatmulInt8(Stream stream, int group_size, int bits, Mode mode,
                   int epilogue, Shape out_shape)
      : UnaryPrimitive(stream), group_size_(group_size), bits_(bits),
        mode_(mode), epilogue_(epilogue), out_shape_(std::move(out_shape)) {}

  void eval_cpu(const std::vector<array> &inputs, array &out) override;
  void eval_gpu(const std::vector<array> &inputs, array &out) override;

  DEFINE_NAME(KQuantMatmulInt8)
  bool is_equivalent(const Primitive &other) const override;
  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override;

private:
  int group_size_;
  int bits_;
  Mode mode_;
  int epilogue_;
  Shape out_shape_;
};

class KQuantMatmul : public UnaryPrimitive {
public:
  KQuantMatmul(Stream stream, int group_size, int bits, Mode mode,
               bool transpose, Layout layout = Layout::RowMajor,
               bool lane_tiers = false)
      : UnaryPrimitive(stream), group_size_(group_size), bits_(bits),
        mode_(mode), transpose_(transpose), layout_(layout),
        lane_tiers_(lane_tiers) {}

  void eval_cpu(const std::vector<array> &inputs, array &out) override;
  void eval_gpu(const std::vector<array> &inputs, array &out) override;

  DEFINE_NAME(KQuantMatmul)
  bool is_equivalent(const Primitive &other) const override;
  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override;

private:
  int group_size_;
  int bits_;
  Mode mode_;
  bool transpose_;
  Layout layout_;
  bool lane_tiers_;
};

class KQuantGatherQMM : public UnaryPrimitive {
public:
  KQuantGatherQMM(Stream stream, int group_size, int bits, Mode mode,
                  bool transpose, bool left_sorted, bool right_sorted,
                  bool rhs_any_rows = false, bool allow_tf32 = false,
                  int max_y_tiles = 0, int max_group = 0)
      : UnaryPrimitive(stream), group_size_(group_size), bits_(bits),
        mode_(mode), transpose_(transpose), left_sorted_(left_sorted),
        right_sorted_(right_sorted), rhs_any_rows_(rhs_any_rows),
        allow_tf32_(allow_tf32), max_y_tiles_(max_y_tiles),
        max_group_(max_group) {}

  void eval_cpu(const std::vector<array> &inputs, array &out) override;
  void eval_gpu(const std::vector<array> &inputs, array &out) override;

  DEFINE_NAME(KQuantGatherQMM)
  bool is_equivalent(const Primitive &other) const override;
  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override;

private:
  int group_size_;
  int bits_;
  Mode mode_;
  bool transpose_;
  bool left_sorted_;
  bool right_sorted_;
  bool rhs_any_rows_;
  bool allow_tf32_;
  int max_y_tiles_;
  int max_group_;
};

class KQuantDequantize : public UnaryPrimitive {
public:
  KQuantDequantize(Stream stream, int group_size, int bits, Mode mode)
      : UnaryPrimitive(stream), group_size_(group_size), bits_(bits),
        mode_(mode) {}

  void eval_cpu(const std::vector<array> &inputs, array &out) override;
  void eval_gpu(const std::vector<array> &inputs, array &out) override;

  DEFINE_NAME(KQuantDequantize)
  bool is_equivalent(const Primitive &other) const override;
  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override;

private:
  int group_size_;
  int bits_;
  Mode mode_;
};

} // namespace mlx::core::kquant
