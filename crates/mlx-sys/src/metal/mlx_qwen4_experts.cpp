#include "mlx_common.h"
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/allocator.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/jit/includes.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/primitives.h"
#include "metal/common/native_activations.h"
#include "metal/common/quantized.h"

extern "C" int mlx_gpu_architecture_gen();

namespace mlx::core::qwen4_moe {
bool available();
std::optional<array> grouped_routed_shared(const std::vector<array> &inputs);
} // namespace mlx::core::qwen4_moe

namespace mlx_node_internal {
std::optional<mlx::core::array> qwen4_hc_down_act_aot(
    const mlx::core::array &x, const mlx::core::array &w,
    const mlx::core::array &scales, const mlx::core::array &biases);

// A native sigmoid can choose a different exponential approximation from
// metal::precise::exp at a BF16 halfway point (for example -6.84375).
// Generate all 65536 BF16 results with the same compiled primitive used by
// sigmoid_mul, then reuse this immutable 128 KiB table in the fused kernels.
const array &qwen4_native_bf16_sigmoid_table() {
  static const array table = [] {
    std::vector<uint16_t> bits(65536);
    for (size_t i = 0; i < bits.size(); ++i)
      bits[i] = static_cast<uint16_t>(i);
    auto values = mlx::core::view(
        array(bits.data(), {65536}, mlx::core::uint16), mlx::core::bfloat16);
    // A lone sigmoid can remain a precompiled unary kernel. Include the
    // dynamic multiplier, as sigmoid_mul does, to use its fused JIT kernel.
    static auto fn = mlx::core::compile(
        [](const std::vector<array> &a) {
          return std::vector<array>{a[1] * mlx::core::sigmoid(a[0])};
        },
        true);
    auto result =
        fn({values, mlx::core::ones({65536}, mlx::core::bfloat16)})[0];
    mlx::core::eval({result});
    return result;
  }();
  return table;
}
} // namespace mlx_node_internal

namespace {
using mlx::core::metal::native_bf16_silu_table;
using mlx::core::quantized_preamble::qmv_header;

inline const array &native_bf16_sigmoid_table() {
  return mlx_node_internal::qwen4_native_bf16_sigmoid_table();
}

const std::string &expert_header() {
  static const std::string header = qmv_header() +
#include "metal/common/precise_sigmoid.metal.inc"
#include "metal/common/quantized_expert_decode.metal.inc"
      ;
  return header;
}

// All changing weights, slot mappings, scores and activations are inputs.
// Shapes specialize the two supported gate formats and two down formats.
std::vector<array> routed_experts(const std::vector<array> &a) {
  int tokens = a[0].shape(1), experts = a[3].shape(0) / 640;
  int gate_bits = a[3].shape(1) * 32 / 2560;
  int down_bits = a[9].shape(1) * 32 / 640;
  static auto gu = mlx::core::fast::metal_kernel(
      "qwen4_gate_up_decode", {"x", "ids", "wg", "sg", "bg", "wu", "su", "bu"},
      {"out"}, R"(
    quantized_expert_gate_up<T,BITS,2560,640,E,10>(x,ids,wg,sg,bg,wu,su,bu,out,
      threadgroup_position_in_grid.z,threadgroup_position_in_grid.y,
      simdgroup_index_in_threadgroup,thread_index_in_simdgroup);
  )",
      expert_header());
  auto hidden = gu({a[0], a[1], a[3], a[4], a[5], a[6], a[7], a[8]},
                   {{tokens * 10, 1, 640}}, {mlx::core::float32},
                   {32, 160, tokens * 10}, {32, 2, 1},
                   {{"T", mlx::core::bfloat16},
                    {"BITS", gate_bits},
                    {"E", experts}},
                   std::nullopt, false, mlx::core::Device::gpu)[0];
  static auto down = mlx::core::fast::metal_kernel(
      "qwen4_down_combine_decode",
      {"x", "ids", "scores", "w", "scales", "biases"}, {"out"}, R"(
    threadgroup P products[10*4];
    affine_expert_down_combine<T,P,BITS,2560,640,E,10,4,5>(x,ids,scores,w,scales,biases,out,products,
      threadgroup_position_in_grid.z,threadgroup_position_in_grid.y,
      simdgroup_index_in_threadgroup,thread_index_in_simdgroup);
  )",
      expert_header());
  auto result =
      down({hidden, a[1], a[2], a[9], a[10], a[11]}, {{1, tokens, 2560}},
           {a[2].dtype()}, {32, 640 * 5, tokens}, {32, 5, 1},
           {{"T", mlx::core::bfloat16},
            {"P", a[2].dtype()},
            {"BITS", down_bits},
            {"E", experts}},
           std::nullopt, false, mlx::core::Device::gpu)[0];
  return {result};
}

const std::string &shared_expert_header() {
  static const std::string header = expert_header() +
#include "metal/qwen4/shared_expert_decode.metal.inc"
      ;
  return header;
}

// Guarantees 4-byte buffer alignment for `constant` address-space bindings
// (`size < max_constant_array_size = 8`, e.g. BF16 `shared_gate` for R = 1..4)
// at `eval_gpu` time — catching BOTH evaluated and lazy odd-offset slices —
// with zero GPU dispatches / copies / mallocs on the aligned hot path.
class AlignConstant4 final : public mlx::core::UnaryPrimitive {
public:
  explicit AlignConstant4(mlx::core::Stream s) : UnaryPrimitive(s) {}

  DEFINE_NAME(AlignConstant4)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    return typeid(*this) == typeid(other);
  }

  void eval_cpu(const std::vector<array> &, array &) override {
    throw std::runtime_error("AlignConstant4 requires GPU");
  }

  void eval_gpu(const std::vector<array> &inputs, array &out) override {
    const auto &in = inputs[0];
    if (in.flags().row_contiguous && (in.offset() % 4) == 0) {
      out.copy_shared_buffer(in);
    } else {
      mlx::core::copy_gpu(in, out, mlx::core::CopyType::General, stream());
    }
  }
};

int routed_shared_down_max_sg_rows() {
  static const int max_rows = [] {
    if (const char *env = std::getenv("MLX_QWEN4_DOWN_MAX_SG_ROWS")) {
      const int forced = std::atoi(env);
      if (forced >= 1 && forced <= 4) {
        return forced;
      }
    }
    if (const char *v = std::getenv("MLX_QWEN4_FORCE_NON_NAX");
        v && v[0] != '\0' && v[0] != '0') {
      return 2;
    }
    // `qwen4_routed_shared_down` uses `6 * SG_ROWS` simdgroups per threadgroup.
    // Apple10+ (M5, arch >= 17) holds 24 simdgroups (768 threads) with full
    // register capacity; Apple7-9 (M1-M4, arch < 17) can cap this kernel at 640
    // threads/TG, so cap at 2 row chunks (12 SGs = 384 threads <= 512) for
    // guaranteed fit and higher multi-TG occupancy on M1-M4.
    return mlx_gpu_architecture_gen() >= 17 ? 4 : 2;
  }();
  return max_rows;
}

std::vector<array> routed_shared_experts(const std::vector<array> &a) {
  constexpr int RPS = 4;
  const int rows = a[0].shape(1);
  const int experts = a[3].shape(0) / 640;
  const int gate_bits = a[3].shape(1) * 32 / 2560;
  const int down_bits = a[9].shape(1) * 32 / 640;
  // Specialize `gu_sg_rows = min(rows, 4)` (at most 8 SGs = 256 threads/TG)
  // so R = 1, 2, 3, 4 never leave half their simdgroups idle (R >= 5 routes to
  // AOT Qwen4GroupedMoe on NAX and uses SG_ROWS = 4 on non-NAX fallback -> 0
  // new JIT pipelines for R = 5..16).
  const int gu_sg_rows = std::min(rows, 4);
  const int down_sg_rows = std::min(rows, routed_shared_down_max_sg_rows());
  const bool down_single_chunk = (rows == down_sg_rows);
  // Threadgroup z < 10 * R is the routed assignment row * 10 + slot; the
  // last z serves the shared expert. A threadgroup holds 2 * SG_ROWS
  // simdgroups, looping over runtime R when R > 4 so weights stay cached in
  // L1/L2 across all rows with zero per-R JIT for R >= 5.
  static auto gu = mlx::core::fast::metal_kernel(
      "qwen4_routed_shared_gu",
      {"x", "ids", "wg", "sg", "bg", "wu", "su", "bu", "swg", "ssg", "sbg",
       "swu", "ssu", "sbu", "sigmoid_table"},
      {"out"}, R"(
    const uint R = uint(x_shape[1]);
    const uint z = threadgroup_position_in_grid.z;
    const uint simd = simdgroup_index_in_threadgroup;
    if (z < 10 * R) {
      routed_gu_rows<T,BITS,2560,640,E,10,SG_ROWS>(x,ids,wg,sg,bg,wu,su,bu,out,
        R,z,threadgroup_position_in_grid.y,simd,thread_index_in_simdgroup);
    } else {
      const uint first = threadgroup_position_in_grid.y * 8 + (simd / SG_ROWS) * 4;
      for (uint row = simd % SG_ROWS; row < R; row += uint(SG_ROWS)) {
        q4_shared_gu<T>(x + size_t(row) * 2560,swg,ssg,sbg,swu,ssu,sbu,sigmoid_table,
          out + size_t(10 * R + row) * 640,
          first,thread_index_in_simdgroup);
      }
    }
  )",
      shared_expert_header());
  auto hidden =
      gu({a[0], a[1], a[3], a[4], a[5], a[6], a[7], a[8], a[12], a[13], a[14],
          a[15], a[16], a[17], a[22]},
         {{11 * rows, 1, 640}}, {mlx::core::float32},
         {32, 160 * gu_sg_rows, 10 * rows + 1}, {32, 2 * gu_sg_rows, 1},
         {{"T", mlx::core::bfloat16},
          {"BITS", gate_bits},
          {"E", experts},
          {"SG_ROWS", gu_sg_rows}},
         std::nullopt, false, mlx::core::Device::gpu)[0];
  // One threadgroup per RPS-column output tile serves every row in chunks of
  // `down_sg_rows` (at most 24 SGs = 768 threads on M5+, at most 12 SGs = 384
  // threads on M1-M4) so hot routed and shared expert weights stay cached
  // across all rows.
  // - For R = 1..4 (hot path): wrap `a[21]` in `AlignConstant4`, which shares
  //   the buffer with ZERO GPU dispatches when 4-byte aligned (100% of real
  //   inference) and copies only if a caller passes an odd-offset BF16 slice
  //   (lazy or evaluated) that would violate Metal's 4-byte `constant` binding
  //   alignment.
  // - For non-NAX fallback R = 5..7: pad `a[21]` to 8 elements so R = 5..16
  //   stays uniformly in `device` address space (zero extra pipeline at R=7->8).
  const array gate =
      (rows >= 5 && rows < 8)
          ? mlx::core::pad(a[21],
                           std::vector<std::pair<int, int>>{
                               {0, 0}, {0, 8 - rows}, {0, 0}},
                           array(0.0f, mlx::core::bfloat16))
          : (rows < 8
                 ? array(a[21].shape(), a[21].dtype(),
                         std::make_shared<AlignConstant4>(
                             mlx::core::to_stream(mlx::core::Device::gpu)),
                         {a[21]})
                 : a[21]);
  static auto down = mlx::core::fast::metal_kernel(
      "qwen4_routed_shared_down",
      {"x", "ids", "scores", "w", "scales", "biases", "sw", "ss", "sb", "gate",
       "sigmoid_table"},
      {"out"}, R"(
    const uint R = uint(ids_shape[0]) / 10u;
    threadgroup P products[10*RPS*SG_ROWS];
    threadgroup T shared_products[RPS*SG_ROWS];
    q4_down_combine_shared<T,P,BITS,2560,640,E,10,RPS,5,SG_ROWS,SINGLE_CHUNK>(
      x,ids,scores,w,scales,biases,sw,ss,sb,gate,sigmoid_table,out,products,shared_products,
      R,threadgroup_position_in_grid.y,simdgroup_index_in_threadgroup,thread_index_in_simdgroup);
  )",
      shared_expert_header());
  return down({hidden, a[1], a[2], a[9], a[10], a[11], a[18], a[19], a[20],
               gate, a[22]},
              {{1, rows, 2560}}, {mlx::core::bfloat16},
              {32, (2560 / RPS) * 6 * down_sg_rows, 1}, {32, 6 * down_sg_rows, 1},
              {{"T", mlx::core::bfloat16},
               {"P", a[2].dtype()},
               {"RPS", RPS},
               {"BITS", down_bits},
               {"E", experts},
               {"SG_ROWS", down_sg_rows},
               {"SINGLE_CHUNK", down_single_chunk}},
              std::nullopt, false, mlx::core::Device::gpu);
}

// 0..11 are the routed-expert inputs, 12..20 the shared banks, 21 the BF16
// shared gate and 22 the sigmoid table. One schedule serves both the
// single-row entry and the R-row entry.
const std::function<std::vector<array>(const std::vector<array> &)> &
routed_shared_default() {
  static auto compiled = mlx::core::compile(routed_shared_experts);
  return compiled;
}

bool routed_shared_admits(const std::vector<array> &a, int rows_max) {
  if (a.size() != 22 || a[0].ndim() != 3 || a[0].shape(0) != 1 ||
      a[0].shape(1) < 1 || a[0].shape(1) > rows_max || a[0].shape(2) != 2560 ||
      a[0].dtype() != mlx::core::bfloat16)
    return false;
  const int rows = a[0].shape(1);
  if (a[1].shape() != Shape{10 * rows} || a[1].dtype() != mlx::core::uint32 ||
      a[2].size() != 10 * rows ||
      (a[2].dtype() != mlx::core::bfloat16 &&
       a[2].dtype() != mlx::core::float32) ||
      a[21].shape() != Shape{1, rows, 1} ||
      a[21].dtype() != mlx::core::bfloat16 || a[3].ndim() != 2 ||
      a[3].shape(0) % 640 || a[9].ndim() != 2)
    return false;
  const int experts = a[3].shape(0) / 640, bits = a[3].shape(1) * 32 / 2560;
  if (experts < 1 || experts > 512 || (bits != 4 && bits != 5))
    return false;
  for (int base : {3, 6}) {
    if (a[base].shape() != Shape{experts * 640, 2560 * bits / 32} ||
        a[base].dtype() != mlx::core::uint32 ||
        a[base + 1].shape() != Shape{experts * 640, 160} ||
        a[base + 1].dtype() != mlx::core::uint8 ||
        a[base + 2].shape() != Shape{experts * 640, 20} ||
        a[base + 2].dtype() != mlx::core::float16)
      return false;
  }
  const int db = a[9].shape(1) * 32 / 640;
  if ((db != 5 && db != 8) ||
      a[9].shape() != Shape{experts * 2560, 640 * db / 32} ||
      a[9].dtype() != mlx::core::uint32 ||
      a[10].shape() != Shape{experts * 2560, 20} ||
      a[10].dtype() != mlx::core::float16 || a[11].shape() != a[10].shape() ||
      a[11].dtype() != mlx::core::float16)
    return false;
  for (int base : {12, 15, 18}) {
    const int n = base == 18 ? 2560 : 640, k = base == 18 ? 640 : 2560;
    if (a[base].shape() != Shape{n, k / 4} ||
        a[base].dtype() != mlx::core::uint32 ||
        a[base + 1].shape() != Shape{n, k / 32} ||
        a[base + 1].dtype() != mlx::core::float16 ||
        a[base + 2].shape() != a[base + 1].shape() ||
        a[base + 2].dtype() != mlx::core::float16)
      return false;
  }
  return true;
}

bool collect_arrays(mlx_array *const *inputs, size_t count,
                    std::vector<array> &a) {
  if (!inputs)
    return false;
  for (size_t i = 0; i < count; ++i) {
    if (!inputs[i])
      return false;
    a.push_back(*reinterpret_cast<array *>(inputs[i]));
  }
  return true;
}

// Shapes/dtypes specialize the graphs below; every mutable tensor is an
// input. One custom primitive per projection serves the single-row decode
// entry and the R-row entry; nothing caches a weight value or activation.
bool dense_decode_admits(const array &x, const array &w, const array &s,
                         const array &b) {
  const int k = x.shape(-1);
  return x.ndim() >= 2 && x.dtype() == mlx::core::bfloat16 && k >= 256 &&
         w.ndim() == 2 && w.dtype() == mlx::core::uint32 && k % 32 == 0 &&
         w.shape(0) >= 4 && w.shape(0) % 4 == 0 && w.shape(1) == k / 4 &&
         s.dtype() == mlx::core::float16 && b.dtype() == mlx::core::float16 &&
         s.shape() == Shape{w.shape(0), k / 32} && b.shape() == s.shape();
}

inline array zero_budget_alias(const array &arr) {
  array view(mlx::core::Shape{0}, arr.dtype(), nullptr, {});
  view.copy_shared_buffer(arr, mlx::core::Strides{1}, arr.flags(),
                          /*data_size=*/0, /*offset=*/0);
  return view;
}

class Qwen4DenseDecode final : public mlx::core::UnaryPrimitive {
public:
  explicit Qwen4DenseDecode(mlx::core::Stream s) : UnaryPrimitive(s) {}

  DEFINE_NAME(Qwen4DenseDecode)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override {
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }

  void eval_cpu(const std::vector<array> &, array &) override {
    throw std::runtime_error("Qwen4DenseDecode requires GPU");
  }

  void eval_gpu(const std::vector<array> &inputs, array &out) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    // Normalize all inputs to row-contiguous strictly BEFORE binding pipeline.
    std::vector<array> copies;
    auto check_input = [&copies, &s](const array &in) -> const array {
      if (in.flags().row_contiguous) {
        return in;
      }
      copies.push_back(array(in.shape(), in.dtype(), nullptr, {}));
      mlx::core::copy_gpu(in, copies.back(), mlx::core::CopyType::General, s);
      return copies.back();
    };
    const array bx = check_input(inputs[0]);
    const array bw = check_input(inputs[1]);
    const array bs = check_input(inputs[2]);
    const array bb = check_input(inputs[3]);

    out.set_data(mlx::core::allocator::malloc(out.nbytes()));

    const int k = bx.shape(-1);
    const int n = bw.shape(0);
    const int rows = static_cast<int>(bx.size() / static_cast<size_t>(k));
    const int tile = (rows == 1) ? 1 : 4;
    const int row_tiles = (rows + tile - 1) / tile;
    // Rows per simdgroup only schedule the work: every output keeps its lane
    // partials and K order, so the bits do not depend on it. Fixed by TILE and N
    // (never runtime rows), yielding at most two pipelines per (K, N).
    const int rps = (tile == 1 || n >= 8192) ? 4 : 2;
    const bool fast = (n % 8 == 0 && k % 512 == 0);

    const std::string kname = "qwen4_dense_decode_k" + std::to_string(k) +
        "_n" + std::to_string(n) + "_f" + (fast ? "1" : "0") +
        "_r" + std::to_string(rps) + "_t" + std::to_string(tile);

    thread_local const void *cached_dev = nullptr;
    thread_local std::unordered_map<std::string, MTL::ComputePipelineState *>
        pipe_cache;
    const void *cur_dev = static_cast<const void *>(d.mtl_device());
    if (cached_dev != cur_dev) {
      pipe_cache.clear();
      cached_dev = cur_dev;
    }
    MTL::ComputePipelineState *pipe = nullptr;
    if (auto it = pipe_cache.find(kname); it != pipe_cache.end()) {
      pipe = it->second;
    } else {
      auto *lib = d.get_library(kname, [&] {
        std::string src = mlx::core::metal::utils();
        src += qmv_header();
        src += "template <typename T, int K, int N, bool FAST, int RPS, int MIX, int TILE>\n"
               "[[kernel]] void " + kname + "(\n"
               "  const device bfloat16_t* x [[buffer(0)]],\n"
               "  const constant int* x_shape [[buffer(1)]],\n"
               "  const constant int& x_ndim [[buffer(2)]],\n"
               "  const device uint32_t* w [[buffer(3)]],\n"
               "  const device half* scales [[buffer(4)]],\n"
               "  const device half* biases [[buffer(5)]],\n"
               "  const device bfloat16_t* normed [[buffer(6)]],\n"
               "  const device bfloat16_t* sigmoid_table [[buffer(7)]],\n"
               "  device bfloat16_t* out [[buffer(8)]],\n"
               "  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
               "  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
               "  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {\n";
        src +=
#include "metal/qwen4/dense_decode.metal.inc"
            ;
        src += "\n}\n";
        const std::string targs = "<bfloat16_t, " + std::to_string(k) + ", " +
            std::to_string(n) + ", " + (fast ? "true" : "false") + ", " +
            std::to_string(rps) + ", 0, " + std::to_string(tile) + ">";
        src += "template [[host_name(\"" + kname + "\")]] [[kernel]] decltype(" +
            kname + targs + ") " + kname + targs + ";\n";
        return src;
      });
      pipe = d.get_kernel(kname, lib);
      pipe_cache.emplace(kname, pipe);
    }

    auto bind_weight = [&](const array &bound, const array &raw, int slot) {
      if (bound.buffer().ptr() == raw.buffer().ptr()) {
        enc.set_input_array(zero_budget_alias(bound), slot);
      } else {
        enc.set_input_array(bound, slot);
      }
    };

    const int x_ndim = bx.ndim();
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bx, 0);
    enc.set_vector_bytes(bx.shape(), static_cast<size_t>(x_ndim), 1);
    enc.set_bytes(x_ndim, 2);
    bind_weight(bw, inputs[1], 3);
    bind_weight(bs, inputs[2], 4);
    bind_weight(bb, inputs[3], 5);
    enc.set_input_array(zero_budget_alias(bx), 6);
    enc.set_input_array(zero_budget_alias(bx), 7);
    enc.set_output_array(out, 8);
    enc.dispatch_threads(
        MTL::Size(32, static_cast<size_t>(2 * ((n + 2 * rps - 1) / (2 * rps))),
                  static_cast<size_t>(row_tiles)),
        MTL::Size(32, 2, 1));
    enc.add_temporaries(std::move(copies));
  }
};

mlx_array *dense_decode_run(const array &x, const array &w, const array &s,
                            const array &b) {
  auto shape = x.shape();
  shape.back() = w.shape(0);
  auto out = array(
      std::move(shape),
      mlx::core::bfloat16,
      std::make_shared<Qwen4DenseDecode>(
          mlx::core::default_stream(mlx::core::Device::gpu)),
      {x, w, s, b});
  return reinterpret_cast<mlx_array *>(new array(std::move(out)));
}

bool mixer_act_admits(const array &x, const array &w, const array &s,
                      const array &b, int rows_max) {
  return x.ndim() == 3 && x.shape(0) == 1 && x.shape(1) >= 1 &&
         x.shape(1) <= rows_max && x.shape(2) == 10240 &&
         x.dtype() == mlx::core::bfloat16 && w.shape() == Shape{320, 2560} &&
         w.dtype() == mlx::core::uint32 && s.shape() == Shape{320, 320} &&
         s.dtype() == mlx::core::float16 && b.shape() == s.shape() &&
         b.dtype() == s.dtype();
}

const mlx::core::fast::CustomKernelFunction &mixer_act_kernel() {
  static auto kernel = mlx::core::fast::metal_kernel(
      "qwen4_decode_mixer_act",
      {"x", "w", "scales", "biases", "sigmoid_table"}, {"out"},
#include "metal/qwen4/mixer_act_decode.metal.inc"
      , qmv_header());
  return kernel;
}

// One threadgroup of eight simdgroups per (output row, TILE-row tile).
// Only two pipelines ever: TILE = 1 (R == 1) and TILE = 4 (R >= 2).
std::vector<array> mixer_act_dispatch(const std::vector<array> &a, bool sums) {
  const int rows = a[0].shape(1);
  const int tile = rows == 1 ? 1 : 4;
  const int row_tiles = (rows + tile - 1) / tile;
  return mixer_act_kernel()(
      {a[0], a[1], a[2], a[3], a[4]}, {{1, rows, 320}},
      {sums ? mlx::core::float32 : mlx::core::bfloat16},
      {32, 320 * 8, row_tiles}, {32, 8, 1},
      {{"T", mlx::core::bfloat16}, {"TILE", tile}, {"SUMS", sums}},
      std::nullopt, false, mlx::core::Device::gpu);
}

std::vector<array> mixer_act_graph(const std::vector<array> &a) {
  return mixer_act_dispatch(a, false);
}

mlx_array *mixer_act_run(const array &x, const array &w, const array &s,
                         const array &b) {
  static auto compiled = mlx::core::compile(mixer_act_graph);
  auto result = compiled({x, w, s, b, native_bf16_silu_table()});
  return reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
}

bool hyper_up_admits(const array &x, const array &w, const array &s,
                     const array &b, const array &n, int rows_max) {
  return x.ndim() == 3 && x.shape(0) == 1 && x.shape(1) >= 1 &&
         x.shape(1) <= rows_max && x.shape(2) == 320 &&
         x.dtype() == mlx::core::bfloat16 &&
         n.shape() == Shape{1, x.shape(1), 10240} && n.dtype() == x.dtype() &&
         w.shape() == Shape{10240, 80} && w.dtype() == mlx::core::uint32 &&
         s.shape() == Shape{10240, 10} && s.dtype() == mlx::core::float16 &&
         b.shape() == s.shape() && b.dtype() == s.dtype();
}

std::vector<array> hyper_up_graph(const std::vector<array> &in) {
  const auto &x = in[0], &w = in[1], &s = in[2], &b = in[3], &n = in[4];
  const int rows = x.shape(1);
  const int tile = rows == 1 ? 1 : 4;
  const int row_tiles = (rows + tile - 1) / tile;
  static auto kernel = mlx::core::fast::metal_kernel(
      "qwen4_hyper_up",
      {"x", "w", "scales", "biases", "normed", "sigmoid_table"}, {"out"},
#include "metal/qwen4/dense_decode.metal.inc"
      , qmv_header());
  return kernel({x, w, s, b, n, in[5]}, {{1, rows, 2560}}, {x.dtype()},
                {32, 2560, row_tiles}, {32, 2, 1},
                {{"T", x.dtype()},
                 {"K", 320},
                 {"N", 10240},
                 {"FAST", false},
                 {"RPS", 4},
                 {"MIX", 1},
                 {"TILE", tile}},
                std::nullopt, false, mlx::core::Device::gpu);
}

const std::function<std::vector<array>(const std::vector<array> &)> &
hyper_up_compiled() {
  static auto compiled = mlx::core::compile(hyper_up_graph);
  return compiled;
}

} // namespace
#endif

// Port of TrackFastKernels2.mixSource at mlxfast 8981cef5. The GGUF
// checkpoint keeps the four-stream mean outside its weights, so retain the
// final divide here. Use this build's native sigmoid table at BF16 boundaries.
extern "C" mlx_array *mlx_qwen4_prefill_hc_mix(mlx_array *up,
                                               mlx_array *normed) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!up || !normed)
      return nullptr;
    const auto &w = *reinterpret_cast<array *>(up);
    const auto &n = *reinterpret_cast<array *>(normed);
    if (w.ndim() != 3 || w.shape(0) != 1 || w.shape(1) <= 8 ||
        w.shape(1) > 1024 || w.shape(2) <= 0 || (w.shape(2) % 1024) != 0 ||
        w.dtype() != mlx::core::bfloat16 || n.shape() != w.shape() ||
        n.dtype() != w.dtype())
      return nullptr;
    static auto fn = mlx::core::compile([](const std::vector<array> &a) {
      const int h = a[0].shape(2) / 4;
      static auto kernel = mlx::core::fast::metal_kernel(
          "qwen4_prefill_hc_mix", {"w", "normed", "sigmoid_table"}, {"out"},
          R"(
        const uint d = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        if (d >= H) return;
        T acc = T(0);
        for (int s = 0; s < 4; ++s) {
          const uint i = row * (4 * H) + s * H + d;
          T sg = sigmoid_table[as_type<ushort>(w[i])];
          T p = sg * normed[i];
          acc = acc + p;
        }
        out[row * H + d] = acc / T(4);
      )");
      return kernel(a, {{1, a[0].shape(1), h}}, {a[0].dtype()},
                    {h, a[0].shape(1), 1}, {256, 1, 1},
                    {{"T", a[0].dtype()}, {"H", h}}, std::nullopt, false,
                    mlx::core::default_stream(mlx::core::Device::gpu));
    });
    auto result = fn({w, n, native_bf16_sigmoid_table()});
    return reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 prefill mixer combine: " << e.what() << std::endl;
  }
#endif
  return nullptr;
}

extern "C" mlx_array *mlx_qwen4_dense_decode(mlx_array *input,
                                             mlx_array *weight,
                                             mlx_array *scales,
                                             mlx_array *biases) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!input || !weight || !scales || !biases)
      return nullptr;
    const auto &x = *reinterpret_cast<array *>(input);
    const auto &w = *reinterpret_cast<array *>(weight);
    const auto &s = *reinterpret_cast<array *>(scales);
    const auto &b = *reinterpret_cast<array *>(biases);
    if (x.ndim() < 2 || x.size() != x.shape(-1) ||
        !dense_decode_admits(x, w, s, b))
      return nullptr;
    return dense_decode_run(x, w, s, b);
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 compact dense decode: " << e.what() << std::endl;
  }
#endif
  return nullptr;
}

// Up to sixteen activation rows share one weight stream; row j carries the bits
// of mlx_qwen4_dense_decode on row j alone.
extern "C" mlx_array *mlx_qwen4_dense_decode_rows(mlx_array *input,
                                                  mlx_array *weight,
                                                  mlx_array *scales,
                                                  mlx_array *biases) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!input || !weight || !scales || !biases)
      return nullptr;
    const auto &x = *reinterpret_cast<array *>(input);
    const auto &w = *reinterpret_cast<array *>(weight);
    const auto &s = *reinterpret_cast<array *>(scales);
    const auto &b = *reinterpret_cast<array *>(biases);
    if (x.ndim() != 3 || x.shape(0) != 1 || x.shape(1) < 1 || x.shape(1) > 16 ||
        !dense_decode_admits(x, w, s, b))
      return nullptr;
    return dense_decode_run(x, w, s, b);
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 row-batched dense decode: " << e.what() << std::endl;
  }
#endif
  return nullptr;
}

extern "C" mlx_array *mlx_qwen4_decode_mixer_act(mlx_array *input,
                                                 mlx_array *weight,
                                                 mlx_array *scales,
                                                 mlx_array *biases) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!input || !weight || !scales || !biases)
      return nullptr;
    const auto &x = *reinterpret_cast<array *>(input);
    const auto &w = *reinterpret_cast<array *>(weight);
    const auto &s = *reinterpret_cast<array *>(scales);
    const auto &b = *reinterpret_cast<array *>(biases);
    if (!mixer_act_admits(x, w, s, b, 1))
      return nullptr;
    if (auto aot = mlx_node_internal::qwen4_hc_down_act_aot(x, w, s, b)) {
      return reinterpret_cast<mlx_array *>(new array(std::move(*aot)));
    }
    return mixer_act_run(x, w, s, b);
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 reference decode mixer activation: " << e.what()
              << std::endl;
  }
#endif
  return nullptr;
}

extern "C" mlx_array *mlx_qwen4_decode_mixer_act_rows(mlx_array *input,
                                                      mlx_array *weight,
                                                      mlx_array *scales,
                                                      mlx_array *biases) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!input || !weight || !scales || !biases)
      return nullptr;
    const auto &x = *reinterpret_cast<array *>(input);
    const auto &w = *reinterpret_cast<array *>(weight);
    const auto &s = *reinterpret_cast<array *>(scales);
    const auto &b = *reinterpret_cast<array *>(biases);
    if (!mixer_act_admits(x, w, s, b, 16))
      return nullptr;
    if (auto aot = mlx_node_internal::qwen4_hc_down_act_aot(x, w, s, b)) {
      return reinterpret_cast<mlx_array *>(new array(std::move(*aot)));
    }
    return mixer_act_run(x, w, s, b);
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 row-batched mixer activation: " << e.what()
              << std::endl;
  }
#endif
  return nullptr;
}
// The F32 simd_sum behind every mixer output, from the split kernel or, with
// `split` false, from the shared dense kernel's one-simdgroup chain (RPS 1)
// over an exact F32 copy of x. Only bitwise tests call it.
extern "C" mlx_array *mlx_qwen4_mixer_sums(mlx_array *input, mlx_array *weight,
                                           mlx_array *scales,
                                           mlx_array *biases, bool split) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!input || !weight || !scales || !biases)
      return nullptr;
    const auto &x = *reinterpret_cast<array *>(input);
    const auto &w = *reinterpret_cast<array *>(weight);
    const auto &s = *reinterpret_cast<array *>(scales);
    const auto &b = *reinterpret_cast<array *>(biases);
    if (!mixer_act_admits(x, w, s, b, 16))
      return nullptr;
    if (split)
      return reinterpret_cast<mlx_array *>(new array(
          mixer_act_dispatch({x, w, s, b, native_bf16_silu_table()}, true)[0]));
    static auto chain = mlx::core::fast::metal_kernel(
        "qwen4_dense_decode",
        {"x", "w", "scales", "biases", "normed", "sigmoid_table"}, {"out"},
#include "metal/qwen4/dense_decode.metal.inc"
        , qmv_header());
    const auto xf = mlx::core::astype(x, mlx::core::float32);
    const int rows = x.shape(1);
    const int tile = rows == 1 ? 1 : 4;
    const int row_tiles = (rows + tile - 1) / tile;
    auto out = chain({xf, w, s, b, xf, xf}, {{1, rows, 320}},
                     {mlx::core::float32}, {32, 320, row_tiles}, {32, 2, 1},
                     {{"T", mlx::core::float32},
                      {"K", 10240},
                      {"N", 320},
                      {"FAST", true},
                      {"RPS", 1},
                      {"MIX", false},
                      {"TILE", tile}},
                     std::nullopt, false, mlx::core::Device::gpu);
    return reinterpret_cast<mlx_array *>(new array(std::move(out[0])));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 mixer sums: " << e.what() << std::endl;
  }
#endif
  return nullptr;
}

extern "C" mlx_array *mlx_qwen4_hyper_up(mlx_array *input, mlx_array *weight,
                                         mlx_array *scales, mlx_array *biases,
                                         mlx_array *normed) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!input || !weight || !scales || !biases || !normed)
      return nullptr;
    const auto &x = *reinterpret_cast<array *>(input);
    const auto &w = *reinterpret_cast<array *>(weight);
    const auto &s = *reinterpret_cast<array *>(scales);
    const auto &b = *reinterpret_cast<array *>(biases);
    const auto &n = *reinterpret_cast<array *>(normed);
    if (!hyper_up_admits(x, w, s, b, n, 1))
      return nullptr;
    auto result =
        hyper_up_compiled()({x, w, s, b, n, native_bf16_sigmoid_table()});
    return reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 hyper up: " << e.what() << std::endl;
  }
#endif
  return nullptr;
}

extern "C" mlx_array *mlx_qwen4_hyper_up_rows(mlx_array *input,
                                              mlx_array *weight,
                                              mlx_array *scales,
                                              mlx_array *biases,
                                              mlx_array *normed) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!input || !weight || !scales || !biases || !normed)
      return nullptr;
    const auto &x = *reinterpret_cast<array *>(input);
    const auto &w = *reinterpret_cast<array *>(weight);
    const auto &s = *reinterpret_cast<array *>(scales);
    const auto &b = *reinterpret_cast<array *>(biases);
    const auto &n = *reinterpret_cast<array *>(normed);
    if (!hyper_up_admits(x, w, s, b, n, 16))
      return nullptr;
    auto result =
        hyper_up_compiled()({x, w, s, b, n, native_bf16_sigmoid_table()});
    return reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 row-batched hyper up: " << e.what() << std::endl;
  }
#endif
  return nullptr;
}

extern "C" mlx_array *mlx_qwen4_routed_experts(mlx_array *x, mlx_array *ids,
                                               mlx_array *scores, mlx_array *wg,
                                               mlx_array *sg, mlx_array *bg,
                                               mlx_array *wu, mlx_array *su,
                                               mlx_array *bu, mlx_array *wd,
                                               mlx_array *sd, mlx_array *bd) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    std::vector<array> a;
    for (auto p : {x, ids, scores, wg, sg, bg, wu, su, bu, wd, sd, bd}) {
      if (!p)
        return nullptr;
      a.push_back(*reinterpret_cast<array *>(p));
    }
    if (a[0].ndim() != 3 || a[0].shape(0) != 1 || a[0].shape(1) < 1 ||
        a[0].shape(1) > 8 || a[0].shape(2) != 2560 ||
        a[0].dtype() != mlx::core::bfloat16 || a[1].ndim() != 1 ||
        a[1].size() != a[0].shape(1) * 10 ||
        a[1].dtype() != mlx::core::uint32 || a[2].size() != a[1].size() ||
        (a[2].dtype() != mlx::core::float32 &&
         a[2].dtype() != mlx::core::bfloat16))
      return nullptr;
    if (a[3].ndim() != 2 || a[3].shape(0) % 640)
      return nullptr;
    int experts = a[3].shape(0) / 640, bits = a[3].shape(1) * 32 / 2560;
    if (experts < 1 || experts > 512 || (bits != 4 && bits != 5))
      return nullptr;
    for (int base : {3, 6}) {
      if (a[base].shape() != Shape{experts * 640, 2560 * bits / 32} ||
          a[base].dtype() != mlx::core::uint32 ||
          a[base + 1].shape() != Shape{experts * 640, 160} ||
          a[base + 1].dtype() != mlx::core::uint8 ||
          a[base + 2].shape() != Shape{experts * 640, 20} ||
          a[base + 2].dtype() != mlx::core::float16)
        return nullptr;
    }
    if (a[9].ndim() != 2)
      return nullptr;
    int down_bits = a[9].shape(1) * 32 / 640;
    if ((down_bits != 5 && down_bits != 8) ||
        a[9].shape() != Shape{experts * 2560, 640 * down_bits / 32} ||
        a[9].dtype() != mlx::core::uint32 ||
        a[10].shape() != Shape{experts * 2560, 20} ||
        a[10].dtype() != mlx::core::float16 || a[11].shape() != a[10].shape() ||
        a[11].dtype() != mlx::core::float16)
      return nullptr;
    static auto fn = mlx::core::compile(routed_experts);
    return reinterpret_cast<mlx_array *>(new array(fn(a)[0]));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 routed experts: " << e.what() << std::endl;
  }
#endif
  return nullptr;
}

// 0..11 are the existing routed-expert inputs, 12..20 the shared banks,
// and 21 the BF16 shared gate. All arrays remain graph inputs on replay.
extern "C" mlx_array *mlx_qwen4_routed_shared_experts(mlx_array *const *inputs,
                                                      size_t count) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    std::vector<array> a;
    if (count != 22 || !collect_arrays(inputs, count, a))
      return nullptr;
    if (a[0].ndim() != 3 || a[0].shape(0) != 1 || a[0].shape(1) != 1)
      return nullptr;
    if (mlx::core::qwen4_moe::available()) {
      if (auto grouped = mlx::core::qwen4_moe::grouped_routed_shared(a)) {
        return reinterpret_cast<mlx_array *>(new array(std::move(*grouped)));
      }
    }
    if (!routed_shared_admits(a, 1))
      return nullptr;
    a.push_back(native_bf16_sigmoid_table());
    return reinterpret_cast<mlx_array *>(
        new array(routed_shared_default()(a)[0]));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 routed/shared experts: " << e.what() << std::endl;
  }
#endif
  return nullptr;
}

// Same inputs for up to thirty-two rows: x [1,R,H], ids [top_k*R], scores top_k*R,
// gate [1,R,1]. Routes M = 1..=32 directly through AOT `Qwen4GroupedMoe`
// (zero JIT CB-size splits on both NAX and non-NAX Apple GPUs), falling back to
// the legacy Flash-Next JIT kernel only if AOT declines.
extern "C" mlx_array *
mlx_qwen4_routed_shared_experts_rows(mlx_array *const *inputs, size_t count) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    std::vector<array> a;
    if (count != 22 || !collect_arrays(inputs, count, a))
      return nullptr;
    if (mlx::core::qwen4_moe::available()) {
      if (auto grouped = mlx::core::qwen4_moe::grouped_routed_shared(a)) {
        return reinterpret_cast<mlx_array *>(new array(std::move(*grouped)));
      }
    }
    if (!routed_shared_admits(a, 16))
      return nullptr;
    a.push_back(native_bf16_sigmoid_table());
    return reinterpret_cast<mlx_array *>(
        new array(routed_shared_default()(a)[0]));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 row-batched routed/shared experts: " << e.what()
              << std::endl;
  }
#endif
  return nullptr;
}
