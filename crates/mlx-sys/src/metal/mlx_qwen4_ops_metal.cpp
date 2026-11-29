#include "mlx_common.h"
#include "mlx_kquant.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#ifdef MLX_NODE_METAL_ENABLED
#include "metal/common/quantized.h"
#include "mlx/allocator.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/jit/includes.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx_paged_metallib.h"
#endif

namespace {

thread_local int qsa_failing_probes = 0;

#ifdef MLX_NODE_METAL_ENABLED
// A Flash Next page (Splash `QwenHybridLayout::kvLayout`, `SelectedBlocks`):
// K and V token-major, `[blocks, heads, block_size, dim]` (Splash
// `splash_kv_key_element`; `splash_kv_value_index` under `ValuesTokenMajor`),
// int8 with one f32 scale per (block, head, token) for each. The gathers
// return `bfloat16_t(float(q) * scale)` for int8, the bits of
// `dequantize_kv_rows`: an int8 page is defined over BF16 rows (Splash
// `splash_sparse_attention_tile` applies the scales inside attention).
bool token_major_page(const mlx::core::array &k, const mlx::core::array &v,
                      int heads, int dim, int block_size) {
  return k.ndim() == 4 && k.shape() == v.shape() && k.shape(1) == heads &&
         k.shape(2) == block_size && k.shape(3) == dim;
}

bool int8_page_scales_valid(const mlx::core::array &k,
                            const mlx::core::array &ks,
                            const mlx::core::array &vs, int dim) {
  return ks.dtype() == mlx::core::float32 &&
         vs.dtype() == mlx::core::float32 && ks.shape() == vs.shape() &&
         ks.size() * size_t(dim) == k.size();
}

// `load_vector` as upstream MLX computes it since ml-explore/mlx f8aaf49d4
// (#4516): the activation sum that folds the affine bias is accumulated in
// `U` (float), element by element for 8 bits and per group of eight for
// 5 bits, instead of adding the `T` (half) inputs together first. The
// vendored `kquant.h` keeps the older half-precision sum because the K-quant
// kernels and their goldens are built on it; this kernel must track MLX's
// own gather_qmv bit for bit, so it carries the current form.
static const char *kAffineLoadVectorFsum = R"(
template <typename T, typename U, int values_per_thread, int bits>
inline U load_vector_fsum(const device T* x, thread U* x_thread) {
  static_assert(bits == 5 || bits == 8, "affine expert GEMV supports 5 and 8 bits");
  U sum = 0;
  if (bits == 5) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]) + U(x[i + 4]) +
          U(x[i + 5]) + U(x[i + 6]) + U(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  return sum;
}
)";

// mlx-vlm's indexed sparse attention (qsa_kernel.py). `selected` rows are
// sorted block ids with -1 for unused picks; each row also attends its
// incomplete block up to `query_ends`. Q_LEN and the key length are runtime
// shapes so chunk length and context never select a new Metal library.
//
// The threadgroup is 32 SIMD groups of 32 lanes: lane j owns dims 8j..8j+7
// and SIMD group g walks keys g, g + 32, ...; a pipeline that cannot hold it
// cannot run the kernel.
constexpr int kQsaThreads = 1024;
constexpr int kQsaSimdWidth = 32;

bool qsa_inputs_valid(const array &q, const array &k, const array &v,
                      const array &sel, const array &ends, int block_size) {
  // One SIMD group per incomplete-block token, 32 per threadgroup.
  return block_size > 0 && block_size <= 33 && q.ndim() == 4 &&
         k.ndim() == 4 && k.shape() == v.shape() &&
         (q.dtype() == mlx::core::bfloat16 ||
          q.dtype() == mlx::core::float16) &&
         k.dtype() == q.dtype() && v.dtype() == q.dtype() &&
         k.shape(0) == q.shape(0) && k.shape(3) == q.shape(3) &&
         q.shape(3) % 32 == 0 && k.shape(1) > 0 &&
         q.shape(1) % k.shape(1) == 0 && sel.ndim() == 3 &&
         sel.dtype() == mlx::core::int32 && sel.shape(0) == q.shape(0) &&
         sel.shape(1) == q.shape(2) && sel.shape(2) > 0 && ends.ndim() == 2 &&
         ends.dtype() == mlx::core::int32 && ends.shape(0) == q.shape(0) &&
         ends.shape(1) == q.shape(2);
}

array qsa_kernel_output(const array &q, const array &k, const array &v,
                        const array &sel, const array &ends, float scale,
                        int block_size, int heads_per_group) {
  const int heads = q.shape(1), kv_heads = k.shape(1), topk = sel.shape(2);
  const int gqa = heads / kv_heads;
  const int head_groups = (gqa + heads_per_group - 1) / heads_per_group;
  static auto kernel = mlx::core::fast::metal_kernel(
      "qwen4_qsa_attention",
      {"queries", "keys", "values", "block_indices", "query_ends", "scale"},
      {"out"},
#include "metal/qwen4/qsa_attention.metal.inc"
  );
  return kernel(
      {q, k, v, sel, ends, array(scale, mlx::core::float32)}, {q.shape()},
      {q.dtype()},
      {kQsaThreads, int(q.shape(0)) * kv_heads * head_groups * int(q.shape(2)),
       1},
      {kQsaThreads, 1, 1},
      {{"T", q.dtype()},
       {"D_SIZE", int(q.shape(3))},
       {"NUM_Q_HEADS", heads},
       {"NUM_KV_HEADS", kv_heads},
       {"GQA_FACTOR", gqa},
       {"BLOCK_SIZE", block_size},
       {"TOPK_BLOCKS", topk},
       {"SELECTED_LENGTH", topk * block_size},
       {"HEADS", heads_per_group}},
      std::nullopt, false,
      mlx::core::default_stream(mlx::core::Device::gpu))[0];
}

// maxTotalThreadsPerThreadgroup of the exact pipeline CustomKernel::eval_gpu
// runs for `output` (same library key, so the compile is shared), built
// without evaluating anything; 0 when it cannot be built or its SIMD width
// is not 32. The key covers dtype, head dim, every template constant and the
// input address spaces, so one inspected pipeline serves every later call of
// a geometry.
int qsa_pipeline_threads(const array &output) {
  static std::mutex mutex;
  static std::unordered_map<std::string, int> cache;
  if (!output.has_primitive())
    return 0;
  auto *custom =
      dynamic_cast<mlx::core::fast::CustomKernel *>(&output.primitive());
  if (!custom)
    return 0;
  const auto state = custom->state();
  const auto &name = std::get<0>(state);
  const auto &source = std::get<1>(state);
  const auto source_hash = std::get<2>(state);
  const auto compile_options = std::get<11>(state);
  char key_suffix[48];
  std::snprintf(key_suffix, sizeof(key_suffix), "_%zx_%d", source_hash,
                compile_options);
  const std::string key = name + key_suffix;
  std::lock_guard<std::mutex> lock(mutex);
  if (auto found = cache.find(key); found != cache.end())
    return found->second;
  int threads = 0;
  try {
    if (qsa_failing_probes > 0) {
      --qsa_failing_probes;
      throw std::runtime_error("injected pipeline probe failure");
    }
    auto &device = mlx::core::metal::device(custom->stream().device);
    auto *library = device.get_library(
        key, mlx::core::fast::CompileOptions(compile_options),
        [&source] { return mlx::core::metal::utils() + source; });
    auto *pipeline = device.get_kernel(name, library);
    if (pipeline->threadExecutionWidth() == kQsaSimdWidth &&
        pipeline->staticThreadgroupMemoryLength() <=
            device.mtl_device()->maxThreadgroupMemoryLength())
      threads = int(pipeline->maxTotalThreadsPerThreadgroup());
  } catch (const std::exception &e) {
    // Not cached: a failed compile must not disable the kernel until restart.
    std::cerr << "Qwen4 sparse attention: pipeline " << key << ": "
              << e.what() << std::endl;
    return 0;
  }
  if (threads < kQsaThreads)
    std::cerr << "Qwen4 sparse attention: pipeline " << key << " holds "
              << threads << " threads per threadgroup, needs " << kQsaThreads
              << std::endl;
  cache.emplace(key, threads);
  return threads;
}

// Reference wide normalization schedule, retaining this GGUF's arithmetic.
mlx_array *qwen4_hyper_norm(mlx_array *x, mlx_array *w, double eps,
                            bool decode) {
  try {
    if (!x || !w || !std::isfinite(eps) || eps <= 0)
      return nullptr;
    const auto &input = *reinterpret_cast<array *>(x);
    const auto &weight = *reinterpret_cast<array *>(w);
    if (input.ndim() != 3 || input.shape(0) != 1 ||
        input.shape(1) < (decode ? 1 : 9) ||
        input.shape(1) > (decode ? 8 : 1024) || input.shape(2) != 10240 ||
        input.dtype() != mlx::core::bfloat16 || weight.size() != 10240 ||
        weight.dtype() != mlx::core::float32)
      return nullptr;
    static auto graph = [](const std::vector<array> &a) {
      static auto kernel = mlx::core::fast::metal_kernel(
          "qwen4_prefill_norm", {"residual", "scale", "eps"}, {"normed"},
#include "metal/common/group_rms_norm.metal.inc"
      );
      int rows = a[0].shape(1);
      // Reference singleton schedule: 640 threads (20 simdgroups). Wide
      // windows keep four simdgroups and the same 20 virtual partials.
      int sg = rows <= 8 ? 20 : 4;
      return kernel(
          a, {{1, rows, 10240}}, {mlx::core::bfloat16}, {32 * sg, 4, rows},
          {32 * sg, 1, 1},
          {{"InT", mlx::core::bfloat16}, {"H", 2560}, {"W", 10240}, {"SG", sg}},
          std::nullopt, false,
          mlx::core::default_stream(mlx::core::Device::gpu));
    };
    static auto compiled = mlx::core::compile(graph);
    auto result =
        compiled({input, reshape(weight, {10240}), array(float(eps))});
    return reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 reference prefill normalization: " << e.what()
              << std::endl;
  }
  return nullptr;
}

// Port of mlxfast TrackFastKernels2.gatedRMSSource (8981cef5). Retain our
// checkpoint's F32 norm scale and single BF16 rounding after normalization.
std::vector<array> qwen4_gdn_norm_port(const std::vector<array> &a) {
  static auto kernel = mlx::core::fast::metal_kernel(
      "qwen4_prefill_gdn_norm", {"y", "proj", "w", "eps"}, {"out"}, R"(
    constexpr int N_READS = 4;
    const uint lid = thread_position_in_threadgroup.x;
    const uint hv = thread_position_in_grid.y;
    const uint row = thread_position_in_grid.z;
    const uint base = (row * HV + hv) * 128;
    float thread_x[N_READS];
    float acc = 0.0f;
    for (int i = 0; i < N_READS; ++i) {
      thread_x[i] = float(T(y[base + lid * N_READS + i]));
      // The unfused source rounds square before the sum; prevent an FMA.
      volatile float squared = thread_x[i] * thread_x[i];
      acc = squared + acc;
    }
    acc = simd_sum(acc);
    const float denom = metal::precise::sqrt(acc / 128.0f + eps);
    for (int i = 0; i < N_READS; ++i) {
      const uint d = lid * N_READS + i;
      T n = T((thread_x[i] / denom) * w[d]);
      const float z = float(proj[base + d]);
      const auto s = 1 / (1 + metal::exp(metal::abs(z)));
      const float g = z < 0 ? s : 1 - s;
      out[base + d] = T(g * float(n));
    }
  )");
  return kernel(a, {a[0].shape()}, {mlx::core::bfloat16},
                {32, a[0].shape(2), a[0].shape(1)}, {32, 1, 1},
                {{"T", mlx::core::bfloat16}, {"HV", a[0].shape(2)}},
                std::nullopt, false,
                mlx::core::default_stream(mlx::core::Device::gpu));
}
// Shared router kernel source for singleton (MULTI_ROW=false) and prefill
// (MULTI_ROW=true) dispatch.
static const char *kQwen4RoutesSource =
#include "metal/qwen4/routes.metal.inc"
    ;
#endif

}  // namespace

namespace mlx_node_internal {

std::optional<mlx::core::array>
qwen4_gdn_norm_port_metal(const std::vector<mlx::core::array> &a) {
#ifdef MLX_NODE_METAL_ENABLED
  static auto port = mlx::core::compile(qwen4_gdn_norm_port);
  return port(a)[0];
#else
  (void)a;
  return std::nullopt;
#endif
}

}  // namespace mlx_node_internal

extern "C" {

// Singleton only: wider reductions use a different operation schedule.
bool mlx_qwen4_singleton_routes(mlx_array *logits, mlx_array **ids,
                                mlx_array **scores) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!logits || !ids || !scores)
      return false;
    const auto &x = *reinterpret_cast<array *>(logits);
    if (x.shape() != mlx::core::Shape{1, 1, 512} ||
        (x.dtype() != mlx::core::bfloat16 && x.dtype() != mlx::core::float32))
      return false;
    static auto graph = [](const std::vector<array> &in) {
        const auto &x = in[0];
        static auto kernel = mlx::core::fast::metal_kernel(
            "qwen4_singleton_routes", {"logits"}, {"ids", "scores"},
            kQwen4RoutesSource);
        return kernel({x}, {{1, 1, 10}, {1, 1, 10}},
                      {mlx::core::uint32, x.dtype()}, {128, 1, 1}, {128, 1, 1},
                      {{"T", x.dtype()}, {"MULTI_ROW", false}}, std::nullopt,
                      false,
                      mlx::core::default_stream(mlx::core::Device::gpu));
    };
    static auto compiled = mlx::core::compile(graph);
    auto result = compiled({x});
    auto i = std::make_unique<array>(std::move(result[0]));
    auto p = std::make_unique<array>(std::move(result[1]));
    *ids = reinterpret_cast<mlx_array *>(i.release());
    *scores = reinterpret_cast<mlx_array *>(p.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 singleton routing: " << e.what() << std::endl;
    return false;
  }
#else
  (void)logits;
  (void)ids;
  (void)scores;
  return false;
#endif
}

// TrackFastMoE.route: one independent threadgroup per row, from a single
// verify row up to a prefill window. Preserve this checkpoint's
// probability-first selection and normalization.
bool mlx_qwen4_prefill_routes(mlx_array *logits, mlx_array **ids,
                              mlx_array **scores) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!logits || !ids || !scores)
      return false;
    const auto &x = *reinterpret_cast<array *>(logits);
    if ((x.ndim() != 3 || x.shape(0) != 1 || x.shape(1) < 1 ||
         x.shape(1) > 1024 || x.shape(2) != 512) ||
        (x.dtype() != mlx::core::bfloat16 && x.dtype() != mlx::core::float32))
      return false;
    static auto graph = [](const std::vector<array> &in) {
        const auto &x = in[0];
        static auto kernel = mlx::core::fast::metal_kernel(
            "qwen4_prefill_routes", {"logits"}, {"ids", "scores"},
            kQwen4RoutesSource);
        int rows = x.shape(1);
        return kernel({x}, {{1, rows, 10}, {1, rows, 10}},
                      {mlx::core::uint32, x.dtype()}, {128, rows, 1}, {128, 1, 1},
                      {{"T", x.dtype()}, {"MULTI_ROW", true}}, std::nullopt,
                      false,
                      mlx::core::default_stream(mlx::core::Device::gpu));
    };
    static auto compiled = mlx::core::compile(graph);
    auto result = compiled({x});
    auto i = std::make_unique<array>(std::move(result[0]));
    auto p = std::make_unique<array>(std::move(result[1]));
    *ids = reinterpret_cast<mlx_array *>(i.release());
    *scores = reinterpret_cast<mlx_array *>(p.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 prefill routing: " << e.what() << std::endl;
    return false;
  }
#else
  (void)logits;
  (void)ids;
  (void)scores;
  return false;
#endif
}

// TrackFastPLE.convSource, adapted to the local F32 tap products and BF16
// boundary. Keep SiLU/residual in their existing graph to preserve rounding.
mlx_array *mlx_qwen4_prefill_ple_conv(mlx_array *full, mlx_array *weight) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!full || !weight)
      return nullptr;
    const auto &x = *reinterpret_cast<array *>(full);
    const auto &w = *reinterpret_cast<array *>(weight);
    if (x.ndim() != 2 || x.shape(0) < 18 || x.shape(0) > 1033 ||
        x.shape(1) != 10240 || x.dtype() != mlx::core::bfloat16 ||
        w.shape() != mlx::core::Shape{10240, 4} ||
        w.dtype() != mlx::core::float32)
      return nullptr;
    static auto graph = [](const std::vector<array> &a) {
      int rows = a[0].shape(0) - 9;
      static auto kernel = mlx::core::fast::metal_kernel(
          "qwen4_prefill_ple_conv", {"full", "weight"}, {"out"},
          R"(
          const uint c=thread_position_in_grid.x;
          const uint t=thread_position_in_grid.y;
          if(c>=10240) return;
          float acc=0.0f;
          for(int j=0;j<4;++j) {
            volatile float product=float(full[size_t(t+j*3)*10240+c])*weight[c*4+j];
            acc=product+acc;
          }
          out[size_t(t)*10240+c]=T(acc);
        )");
      return kernel(a, {{1, rows, 10240}}, {mlx::core::bfloat16},
                    {10240, rows, 1}, {256, 1, 1}, {{"T", mlx::core::bfloat16}},
                    std::nullopt, false,
                    mlx::core::default_stream(mlx::core::Device::gpu));
    };
    static auto compiled = mlx::core::compile(graph);
    auto out = compiled({x, w});
    return reinterpret_cast<mlx_array *>(new array(std::move(out[0])));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 reference PLE convolution: " << e.what() << std::endl;
  }
#else
  (void)full;
  (void)weight;
#endif
  return nullptr;
}

// Affine expert GEMV keeps the half precision scale/bias banks in place. The
// generic gather promotes entire banks when BF16 activations meet F16 scales.
// Promote only the small activation, and preserve MLX's per-row accumulation.
mlx_array *mlx_qwen4_affine_expert_gemv(mlx_array *x, mlx_array *ids,
                                        mlx_array *weight, mlx_array *scales,
                                        mlx_array *biases, int experts,
                                        int group, int bits) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!x || !ids || !weight || !scales || !biases || experts <= 0 ||
        group != 32 || (bits != 5 && bits != 8))
      return nullptr;
    auto input = *reinterpret_cast<array *>(x),
         selected = *reinterpret_cast<array *>(ids);
    auto w = *reinterpret_cast<array *>(weight),
         s = *reinterpret_cast<array *>(scales),
         b = *reinterpret_cast<array *>(biases);
    if (input.ndim() != 3 || input.shape(1) != 1 ||
        selected.dtype() != mlx::core::uint32 || w.ndim() != 2 ||
        w.shape(0) % experts || w.dtype() != mlx::core::uint32 ||
        s.ndim() != 2 || s.dtype() != mlx::core::float16 ||
        b.dtype() != s.dtype() || b.shape() != s.shape())
      return nullptr;
    int rows = input.shape(0), k = input.shape(2), n = w.shape(0) / experts;
    if (rows <= 0 || rows > 80 || selected.size() != rows || k <= 0 ||
        k % group || n <= 0 || w.shape(1) != k * bits / 32 ||
        s.shape(0) != w.shape(0) || s.shape(1) != k / group)
      return nullptr;
    auto compute_type = mlx::core::promote_types(input.dtype(), s.dtype());
    static auto kernel = mlx::core::fast::metal_kernel(
        "qwen4_affine_expert_gemv", {"x", "ids", "w", "scales", "biases"},
        {"out"}, R"(
      constexpr int VP = get_pack_factor<BITS,32>();
      constexpr int BP = get_bytes_per_pack<BITS,32>();
      constexpr int BLOCK = VP * 32;
      uint assignment = threadgroup_position_in_grid.z;
      uint expert = ids[assignment];
      uint lane = thread_index_in_simdgroup;
      uint first = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup * 2;
      float result[2] = {0,0};
      if (first >= N) return;
      if (expert < E) {
        for (int base = 0; base < K; base += BLOCK) {
          int col = base + lane * VP;
          if (col < K) {
            float values[VP];
            float sum = load_vector_fsum<C,float,VP,BITS>(x + size_t(assignment)*K + col,values);
            for (int r = 0; r < 2 && first+r < N; ++r) {
              size_t row = size_t(expert)*N + first+r;
              auto codes = (const device uint8_t*)w + row*(K*BP/VP) + col*BP/VP;
              size_t side = row*(K/GS) + col/GS;
              result[r] += qdot<float,VP,BITS,false>(codes,values,float(scales[side]),float(biases[side]),sum);
            }
          }
        }
      }
      for (int r = 0; r < 2 && first+r < N; ++r) {
        float value = simd_sum(result[r]);
        if (lane == 0) out[size_t(assignment)*N + first+r] = T(C(value));
      }
    )",
        std::string(mlx::core::quantized_preamble::gemm()) +
            mlx::core::quantized_preamble::quantized_utils() +
            mlx::core::quantized_preamble::kquant() + kAffineLoadVectorFsum);
    auto result = kernel(
        {astype(input, compute_type), selected, w, s, b}, {{rows, 1, n}},
        {input.dtype()}, {32, ((n + 3) / 4) * 2, rows}, {32, 2, 1},
        {{"C", compute_type},
         {"T", input.dtype()},
         {"K", k},
         {"N", n},
         {"E", experts},
         {"GS", group},
         {"BITS", bits}},
        std::nullopt, false, mlx::core::default_stream(mlx::core::Device::gpu));
    return reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 affine expert GEMV: " << e.what() << std::endl;
    return nullptr;
  }
#else
  (void)x;
  (void)ids;
  (void)weight;
  (void)scales;
  (void)biases;
  (void)experts;
  (void)group;
  (void)bits;
  return nullptr;
#endif
}

mlx_array *mlx_qwen4_expert_gemv(mlx_array *x, mlx_array *ids,
                                 mlx_array *weight, mlx_array *scales,
                                 mlx_array *biases, int experts, int group,
                                 int bits, const char *mode) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!x || !ids || !weight || !scales || !biases || !mode || experts <= 0)
      return nullptr;
    auto input = *reinterpret_cast<array *>(x),
         selected = *reinterpret_cast<array *>(ids);
    auto w = *reinterpret_cast<array *>(weight),
         s = *reinterpret_cast<array *>(scales),
         b = *reinterpret_cast<array *>(biases);
    auto quant = mlx::core::kquant::parse_mode(mode);
    if (!quant)
      return nullptr;
    // ("iq3s", bits 8) is the legacy expanded import (mlx_kquant.h).
    quant = mlx::core::kquant::resolve_mode(*quant, bits);
    int ratio = mlx::core::kquant::super_ratio(*quant);
    if ( input.ndim() != 3 || input.shape(1) != 1 ||
        selected.dtype() != mlx::core::uint32 || w.ndim() != 2 ||
        w.shape(0) % experts || b.dtype() != mlx::core::float16)
      return nullptr;
    int rows = input.shape(0), k = input.shape(2), n = w.shape(0) / experts;
    if (rows > 80 || selected.size() != rows || k % group || n <= 0)
      return nullptr;
    static auto kernel = [] {
      // Reuse the vendored MLX arithmetic. Only dimension arguments change
      // from constant-buffer references to values for template specialization.
      std::string header = std::string(mlx::core::quantized_preamble::gemm()) +
                           mlx::core::quantized_preamble::quantized_utils() +
                           mlx::core::quantized_preamble::kquant();
      for (const char *name : {"kquant_qmv_fast_impl", "kquant_qmv_impl"}) {
        auto start = header.find(std::string("METAL_FUNC void ") + name);
        auto end = header.find('{', start);
        auto signature = header.substr(start, end - start);
        for (size_t p = 0; (p = signature.find("const constant int&", p)) !=
                           std::string::npos;)
          signature.replace(p, std::string("const constant int&").size(),
                            "const int");
        header.replace(start, end - start, signature);
      }
      return mlx::core::fast::metal_kernel(
          "qwen4_expert_gemv", {"x", "ids", "w", "scales", "biases"}, {"out"},
          R"(
        uint row = threadgroup_position_in_grid.z;
        uint expert = ids[row];
        if (expert >= E) return;
        const device uint32_t* weights = w + size_t(expert) * WS;
        auto scale = KQScales<float,BITS,SR,HM,KIND,SHIFT>((const device uint8_t*)scales + size_t(expert)*SS,
          biases + size_t(expert)*BS);
        auto input = x + size_t(row)*K;
        auto output = out + size_t(row)*N;
        uint3 tile = uint3(0,threadgroup_position_in_grid.y,0);
        if (FAST) kquant_qmv_fast_impl<T,GS,BITS,SR,HM,KIND,SHIFT>(weights,scale,input,output,K,N,tile,simdgroup_index_in_threadgroup,thread_index_in_simdgroup);
        else kquant_qmv_impl<T,GS,BITS,SR,HM,KIND,SHIFT>(weights,scale,input,output,K,N,tile,simdgroup_index_in_threadgroup,thread_index_in_simdgroup);
      )",
          header);
    }();
    auto result = kernel(
        {input, selected, w, s, b}, {{rows, 1, n}}, {input.dtype()},
        {32, ((n + 7) / 8) * 2, rows}, {32, 2, 1},
        {{"T", input.dtype()},
         {"K", k},
         {"N", n},
         {"E", experts},
         {"GS", group},
         {"BITS", bits},
         {"SR", ratio},
         {"HM", mlx::core::kquant::has_sub_min(*quant)},
         {"KIND", static_cast<int>(mlx::core::kquant::kind(*quant))},
         {"SHIFT", mlx::core::kquant::scale_shift(*quant)},
         {"FAST", n % 8 == 0 && k % 512 == 0},
         {"WS", int(w.size() / experts)},
         {"SS", int(s.nbytes() / experts)},
         {"BS", int(b.size() / experts)}},
        std::nullopt, false, mlx::core::default_stream(mlx::core::Device::gpu));
    return reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 expert GEMV: " << e.what() << std::endl;
    return nullptr;
  }
#else
  (void)x;
  (void)ids;
  (void)weight;
  (void)scales;
  (void)biases;
  (void)experts;
  (void)group;
  (void)bits;
  (void)mode;
  return nullptr;
#endif
}

bool mlx_qwen4_gather_window(mlx_array *keys, mlx_array *values,
                             mlx_array *key_scales, mlx_array *value_scales,
                             mlx_array *table, mlx_array *tokens,
                             mlx_array *fresh_k, mlx_array *fresh_v, int base,
                             int block_size, mlx_array **out_k,
                             mlx_array **out_v) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!keys || !values || !key_scales || !value_scales || !table ||
        !tokens || !fresh_k || !fresh_v || !out_k || !out_v || base < 0 ||
        block_size <= 0)
      return false;
    auto k = *reinterpret_cast<array *>(keys),
         v = *reinterpret_cast<array *>(values);
    auto ks = *reinterpret_cast<array *>(key_scales),
         vs = *reinterpret_cast<array *>(value_scales);
    auto blocks = *reinterpret_cast<array *>(table),
         ids = *reinterpret_cast<array *>(tokens);
    auto fk = *reinterpret_cast<array *>(fresh_k),
         fv = *reinterpret_cast<array *>(fresh_v);
    if (fk.ndim() != 4 || fk.shape() != fv.shape() ||
        fk.dtype() != fv.dtype() || ids.ndim() != 1 ||
        ids.dtype() != mlx::core::int32 || blocks.dtype() != mlx::core::int32 ||
        k.dtype() != v.dtype() || fk.shape(0) != 1)
      return false;
    int heads = fk.shape(1), dim = fk.shape(3), count = ids.size();
    if (!token_major_page(k, v, heads, dim, block_size))
      return false;
    if (k.dtype() == mlx::core::int8) {
      if (!int8_page_scales_valid(k, ks, vs, dim))
        return false;
      // Sizes that change per row or decode step are runtime arguments.
      static auto q8 = mlx::core::fast::metal_kernel(
          "qwen4_gather_window_q8",
          {"keys", "values", "key_scales", "value_scales", "blocks", "ids", "fk",
           "fv", "base"},
          {"ko", "vo"},
          R"(
      const int N = ids_shape[0], FRESH = fk_shape[2], POOL = keys_shape[0];
      uint i = thread_position_in_grid.x;
      if (i >= H * N * D) return;
      uint d = i % D, t = (i / D) % N, h = i / (D * N);
      int token = ids[t];
      if (token < 0 || token >= base + FRESH) { ko[i] = 0; vo[i] = 0; return; }
      if (token >= base) {
        size_t src = (size_t(h) * FRESH + uint(token - base)) * D + d;
        ko[i] = fk[src]; vo[i] = fv[src];
      } else {
        int block = blocks[token / BS];
        if (block < 0 || block >= POOL) { ko[i] = 0; vo[i] = 0; return; }
        uint offset = token % BS;
        size_t si = (size_t(block) * H + h) * BS + offset;
        size_t ki = si * D + d;
        ko[i] = static_cast<T>(float(bfloat16_t(float(keys[ki]) * key_scales[si])));
        vo[i] = static_cast<T>(float(bfloat16_t(float(values[ki]) * value_scales[si])));
      }
    )");
      auto result = q8(
          {k, v, ks, vs, blocks, ids, fk, fv, array(base, mlx::core::int32)},
          {{1, heads, count, dim}, {1, heads, count, dim}},
          {fk.dtype(), fk.dtype()}, {heads * count * dim, 1, 1}, {256, 1, 1},
          {{"T", fk.dtype()},
           {"H", heads},
           {"D", dim},
           {"BS", block_size}},
          std::nullopt, false,
          mlx::core::default_stream(mlx::core::Device::gpu));
      *out_k = reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
      *out_v = reinterpret_cast<mlx_array *>(new array(std::move(result[1])));
      return true;
    }
    // Sizes that change per row or decode step are runtime arguments: each
    // distinct template tuple compiles a Metal library that is never evicted.
    static auto kernel = mlx::core::fast::metal_kernel(
        "qwen4_gather_window",
        {"keys", "values", "blocks", "ids", "fk", "fv", "base"}, {"ko", "vo"},
        R"(
      const int N = ids_shape[0], FRESH = fk_shape[2], POOL = keys_shape[0];
      uint i = thread_position_in_grid.x;
      if (i >= H * N * D) return;
      uint d = i % D, t = (i / D) % N, h = i / (D * N);
      int token = ids[t];
      if (token < 0 || token >= base + FRESH) { ko[i] = 0; vo[i] = 0; return; }
      if (token >= base) {
        size_t src = (size_t(h) * FRESH + uint(token - base)) * D + d;
        ko[i] = fk[src]; vo[i] = fv[src];
      } else {
        int block = blocks[token / BS];
        if (block < 0 || block >= POOL) { ko[i] = 0; vo[i] = 0; return; }
        uint offset = token % BS;
        size_t ki = ((size_t(block) * H + h) * BS + offset) * D + d;
        ko[i] = keys[ki]; vo[i] = values[ki];
      }
    )");
    auto result = kernel(
        {k, v, blocks, ids, fk, fv, array(base, mlx::core::int32)},
        {{1, heads, count, dim}, {1, heads, count, dim}},
        {fk.dtype(), fk.dtype()}, {heads * count * dim, 1, 1}, {256, 1, 1},
        {{"H", heads},
         {"D", dim},
         {"BS", block_size}},
        std::nullopt, false,
        mlx::core::default_stream(mlx::core::Device::gpu));
    *out_k = reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
    *out_v = reinterpret_cast<mlx_array *>(new array(std::move(result[1])));
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 paged window: " << e.what() << std::endl;
    return false;
  }
#else
  (void)keys;
  (void)values;
  (void)key_scales;
  (void)value_scales;
  (void)table;
  (void)tokens;
  (void)fresh_k;
  (void)fresh_v;
  (void)base;
  (void)block_size;
  (void)out_k;
  (void)out_v;
  return false;
#endif
}

// `heads_per_group` 0 runs the paired kernel when its pipeline holds the
// threadgroup and the single-head kernel otherwise; both write the same bits.
// 1 or 2 insists on that kernel. Returns how many heads each K/V row read of
// the dispatched kernel serves (1 or 2), 0 when the arrays do not fit the
// kernel or no pipeline can run it.
int mlx_qwen4_qsa_attention(mlx_array *queries, mlx_array *keys,
                            mlx_array *values, mlx_array *selected,
                            mlx_array *query_ends, float scale, int block_size,
                            int heads_per_group, mlx_array **out) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!queries || !keys || !values || !selected || !query_ends || !out ||
        !std::isfinite(scale) || heads_per_group < 0 || heads_per_group > 2)
      return 0;
    auto q = *reinterpret_cast<array *>(queries),
         k = *reinterpret_cast<array *>(keys),
         v = *reinterpret_cast<array *>(values);
    auto sel = *reinterpret_cast<array *>(selected),
         ends = *reinterpret_cast<array *>(query_ends);
    if (!qsa_inputs_valid(q, k, v, sel, ends, block_size))
      return 0;
    // Two heads share each K/V row read. Three or more spill the per-head
    // fp32 accumulators at 1024 threads per threadgroup and run slower
    // (M5 Max, D 256: 1.72 ms for 2 heads vs 2.0 / 2.75 / 3.4 ms for 1 / 3 / 4).
    const int gqa = int(q.shape(1) / k.shape(1));
    const int first = heads_per_group ? heads_per_group : std::min(2, gqa);
    const int last = heads_per_group ? heads_per_group : 1;
    for (int heads = first; heads >= last; --heads) {
      auto result =
          qsa_kernel_output(q, k, v, sel, ends, scale, block_size, heads);
      if (qsa_pipeline_threads(result) >= kQsaThreads) {
        *out = reinterpret_cast<mlx_array *>(new array(std::move(result)));
        return heads;
      }
    }
    std::cerr << "Qwen4 sparse attention: no pipeline holds " << kQsaThreads
              << " threads per threadgroup" << std::endl;
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 sparse attention: " << e.what() << std::endl;
    return 0;
  }
#else
  (void)queries;
  (void)keys;
  (void)values;
  (void)selected;
  (void)query_ends;
  (void)scale;
  (void)block_size;
  (void)heads_per_group;
  (void)out;
  return 0;
#endif
}

// maxTotalThreadsPerThreadgroup of the single-head (1) or paired (2) kernel's
// pipeline for these arrays; 0 when it cannot be built.
int mlx_qwen4_qsa_attention_pipeline_threads(
    mlx_array *queries, mlx_array *keys, mlx_array *values,
    mlx_array *selected, mlx_array *query_ends, int block_size,
    int heads_per_group) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!queries || !keys || !values || !selected || !query_ends ||
        heads_per_group < 1 || heads_per_group > 2)
      return 0;
    auto q = *reinterpret_cast<array *>(queries),
         k = *reinterpret_cast<array *>(keys),
         v = *reinterpret_cast<array *>(values);
    auto sel = *reinterpret_cast<array *>(selected),
         ends = *reinterpret_cast<array *>(query_ends);
    if (!qsa_inputs_valid(q, k, v, sel, ends, block_size))
      return 0;
    return qsa_pipeline_threads(qsa_kernel_output(q, k, v, sel, ends, 1.0f,
                                                  block_size, heads_per_group));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 sparse attention: " << e.what() << std::endl;
    return 0;
  }
#else
  (void)queries;
  (void)keys;
  (void)values;
  (void)selected;
  (void)query_ends;
  (void)block_size;
  (void)heads_per_group;
  return 0;
#endif
}

// TEST-ONLY: the calling thread's next `count` pipeline probes that miss the
// cache throw as a failed Metal compile would. Returns the count armed before.
int mlx_test_qwen4_qsa_fail_probes(int count) {
  const int armed = qsa_failing_probes;
  qsa_failing_probes = std::max(count, 0);
  return armed;
}

mlx_array *mlx_qwen4_prefill_norm(mlx_array *x, mlx_array *w, double eps) {
#ifdef MLX_NODE_METAL_ENABLED
  return qwen4_hyper_norm(x, w, eps, false);
#else
  (void)x;
  (void)w;
  (void)eps;
  return nullptr;
#endif
}

mlx_array *mlx_qwen4_decode_norm(mlx_array *x, mlx_array *w, double eps) {
#ifdef MLX_NODE_METAL_ENABLED
  return qwen4_hyper_norm(x, w, eps, true);
#else
  (void)x;
  (void)w;
  (void)eps;
  return nullptr;
#endif
}

bool mlx_qwen4_inject_norm(mlx_array *x, mlx_array *y, mlx_array *g,
                           mlx_array *w, double eps, mlx_array **stream,
                           mlx_array **normed) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!stream || !normed)
      return false;
    *stream = nullptr;
    *normed = nullptr;
    if (!x || !y || !g || !w || !std::isfinite(eps) || eps <= 0)
      return false;
    const auto &input = *reinterpret_cast<array *>(x);
    const auto &branch = *reinterpret_cast<array *>(y);
    const auto &gate = *reinterpret_cast<array *>(g);
    const auto &weight = *reinterpret_cast<array *>(w);
    if (input.ndim() != 3 || input.shape(0) != 1 || input.shape(1) < 1 ||
        input.shape(1) > 1024 || input.shape(2) != 10240 ||
        input.dtype() != mlx::core::bfloat16 ||
        branch.dtype() != input.dtype() || gate.dtype() != input.dtype() ||
        branch.shape() != Shape{1, input.shape(1), 2560} ||
        gate.shape() != Shape{1, input.shape(1), 4} || weight.size() != 10240 ||
        weight.dtype() != mlx::core::float32)
      return false;
    static auto graph = [](const std::vector<array> &a) {
      static auto kernel = mlx::core::fast::metal_kernel(
          "qwen4_inject_norm", {"residual", "branch", "inject", "scale", "eps"},
          {"stream", "normed"},
#include "metal/qwen4/inject_norm.metal.inc"
      );
      int rows = a[0].shape(1), sg = rows <= 8 ? 20 : 4;
      return kernel(a, {{1, rows, 10240}, {1, rows, 10240}},
                    {mlx::core::bfloat16, mlx::core::bfloat16},
                    {32 * sg, 4, rows}, {32 * sg, 1, 1},
                    {{"InT", mlx::core::bfloat16},
                     {"H", 2560},
                     {"W", 10240},
                     {"HC", 4},
                     {"SG", sg}},
                    std::nullopt, false,
                    mlx::core::default_stream(mlx::core::Device::gpu));
    };
    static auto compiled = mlx::core::compile(graph);
    auto result = compiled(
        {input, branch, gate, reshape(weight, {10240}), array(float(eps))});
    auto a = std::make_unique<array>(std::move(result[0]));
    auto b = std::make_unique<array>(std::move(result[1]));
    *stream = reinterpret_cast<mlx_array *>(a.release());
    *normed = reinterpret_cast<mlx_array *>(b.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 reference injection and normalization: " << e.what()
              << std::endl;
  }
#else
  (void)x;
  (void)y;
  (void)g;
  (void)w;
  (void)eps;
  (void)stream;
  (void)normed;
#endif
  return false;
}

// Stable bucket ordering inspired by mlxfast's TrackPrefillSort. Equal expert
// ids retain assignment order, and inverse is written during the scatter.
bool mlx_qwen4_route_sort(mlx_array *ids, int experts, mlx_array **order,
                          mlx_array **inverse, mlx_array **sorted_ids) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!ids || !order || !inverse || !sorted_ids || experts <= 0 ||
        experts > 1024)
      return false;
    auto input = *reinterpret_cast<array *>(ids);
    if (input.ndim() != 1 || input.dtype() != mlx::core::uint32 ||
        input.size() < 1 || input.size() > 65536)
      return false;
    const int rows = input.size(), blocks = (rows + 255) / 256;
    static auto count =
        mlx::core::fast::metal_kernel("qwen4_route_counts", {"ids"}, {"counts"},
#include "metal/common/route_counts.metal.inc"
        );
    static auto scatter =
        mlx::core::fast::metal_kernel("qwen4_route_scatter", {"ids", "counts"},
                                      {"order", "inverse", "sorted_ids"}, R"(
      threadgroup uint tile[256], prefix[E], scratch[E], earlier[E];
      const int R = ids_shape[0], NB = (R + 255) / 256;
      uint lane = thread_position_in_threadgroup.x, block = threadgroup_position_in_grid.x;
      uint row = block * 256 + lane;
      tile[lane] = row < R ? ids[row] : E;
      for (uint expert = lane; expert < E; expert += 256) {
        uint total = 0, before = 0;
        for (uint b = 0; b < NB; ++b) {
          uint n = counts[b * E + expert]; total += n; if (b < block) before += n;
        }
        prefix[expert] = total; earlier[expert] = before;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint stride = 1; stride < E; stride *= 2) {
        for (uint e = lane; e < E; e += 256) scratch[e] = prefix[e] + (e >= stride ? prefix[e - stride] : 0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < E; e += 256) prefix[e] = scratch[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (row >= R) return;
      uint expert = tile[lane];
      if (expert >= E) return; // ids are generated by the bounded router.
      uint rank = earlier[expert] + (expert > 0 ? prefix[expert - 1] : 0);
      for (uint j = 0; j < lane; ++j) rank += tile[j] == expert;
      order[rank] = row; inverse[row] = rank; sorted_ids[rank] = expert;
    )");
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto counts =
        count({input}, {{blocks * experts}}, {mlx::core::uint32},
              {blocks * 256, 1, 1}, {256, 1, 1},
              {{"E", experts},
               {"BALLOT", experts > 256 && experts <= 512}},
              std::nullopt, false, stream);
    auto result =
        scatter({input, counts[0]}, {{rows}, {rows}, {rows}},
                {mlx::core::uint32, mlx::core::uint32, mlx::core::uint32},
                {blocks * 256, 1, 1}, {256, 1, 1}, {{"E", experts}},
                std::nullopt, false, stream);
    *order = reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
    *inverse = reinterpret_cast<mlx_array *>(new array(std::move(result[1])));
    *sorted_ids =
        reinterpret_cast<mlx_array *>(new array(std::move(result[2])));
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 routing: " << e.what() << std::endl;
    return false;
  }
#else
  (void)ids;
  (void)experts;
  (void)order;
  (void)inverse;
  (void)sorted_ids;
  return false;
#endif
}

bool mlx_qwen4_gather_pages(mlx_array *keys, mlx_array *values,
                            mlx_array *key_scales, mlx_array *value_scales,
                            mlx_array *slots, int heads, int dim,
                            int block_size, mlx_array **out_keys,
                            mlx_array **out_values) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!keys || !values || !key_scales || !value_scales || !slots ||
        !out_keys || !out_values || heads <= 0 || dim <= 0 || block_size <= 0)
      return false;
    auto &k = *reinterpret_cast<array *>(keys);
    auto &v = *reinterpret_cast<array *>(values);
    auto &ks = *reinterpret_cast<array *>(key_scales);
    auto &vs = *reinterpret_cast<array *>(value_scales);
    auto &indices = *reinterpret_cast<array *>(slots);
    if (indices.ndim() != 1 || indices.dtype() != mlx::core::int32 ||
        k.dtype() != v.dtype() || !token_major_page(k, v, heads, dim, block_size))
      return false;
    const int count = indices.size();
    if (k.dtype() == mlx::core::int8) {
      if (!int8_page_scales_valid(k, ks, vs, dim))
        return false;
      static auto q8 = mlx::core::fast::metal_kernel(
          "qwen4_gather_pages_q8",
          {"keys", "values", "key_scales", "value_scales", "slots"},
          {"ko", "vo"}, R"(
      const uint TC = slots_shape[0];
      const uint j = thread_position_in_grid.x;
      if (j >= HC * TC * DC) return;
      const uint d = j % DC;
      const uint t = (j / DC) % TC;
      const uint h = j / (DC * TC);
      const uint slot = slots[t];
      const uint block = slot / BS, offset = slot % BS;
      const size_t si = (size_t(block) * HC + h) * BS + offset;
      const size_t ki = si * DC + d;
      ko[j] = bfloat16_t(float(keys[ki]) * key_scales[si]);
      vo[j] = bfloat16_t(float(values[ki]) * value_scales[si]);
    )");
      auto result = q8(
          {k, v, ks, vs, indices},
          {{1, heads, count, dim}, {1, heads, count, dim}},
          {mlx::core::bfloat16, mlx::core::bfloat16},
          {heads * count * dim, 1, 1}, {256, 1, 1},
          {{"HC", heads},
           {"DC", dim},
           {"BS", block_size}},
          std::nullopt, false,
          mlx::core::default_stream(mlx::core::Device::gpu));
      *out_keys = reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
      *out_values =
          reinterpret_cast<mlx_array *>(new array(std::move(result[1])));
      return true;
    }
    static auto kernel = mlx::core::fast::metal_kernel(
        "qwen4_gather_pages", {"keys", "values", "slots"}, {"ko", "vo"}, R"(
      const uint TC = slots_shape[0];
      const uint j = thread_position_in_grid.x;
      if (j >= HC * TC * DC) return;
      const uint d = j % DC;
      const uint t = (j / DC) % TC;
      const uint h = j / (DC * TC);
      const uint slot = slots[t];
      const uint block = slot / BS, offset = slot % BS;
      const size_t ki = ((size_t(block) * HC + h) * BS + offset) * DC + d;
      ko[j] = keys[ki]; vo[j] = values[ki];
    )");
    auto result = kernel(
        {k, v, indices}, {{1, heads, count, dim}, {1, heads, count, dim}},
        {k.dtype(), k.dtype()}, {heads * count * dim, 1, 1}, {256, 1, 1},
        {{"HC", heads},
         {"DC", dim},
         {"BS", block_size}},
        std::nullopt, false, mlx::core::default_stream(mlx::core::Device::gpu));
    *out_keys = reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
    *out_values =
        reinterpret_cast<mlx_array *>(new array(std::move(result[1])));
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 page gather: " << e.what() << std::endl;
    return false;
  }
#else
  (void)keys;
  (void)values;
  (void)key_scales;
  (void)value_scales;
  (void)slots;
  (void)heads;
  (void)dim;
  (void)block_size;
  (void)out_keys;
  (void)out_values;
  return false;
#endif
}

}  // extern "C"

namespace {

#ifdef MLX_NODE_METAL_ENABLED
struct PagedQsaParams {
  uint32_t total_rows;
  uint32_t num_q_heads;
  uint32_t num_kv_heads;
  uint32_t gqa_factor;
  uint32_t head_groups;
  uint32_t page_size;
  uint32_t pool_blocks;
  uint32_t max_pages;
  uint32_t block_size;
  uint32_t topk_blocks;
  float scale;
  uint32_t pad;
};
static_assert(sizeof(PagedQsaParams) == 48, "PagedQsaParams ABI");

inline array ensure_paged_qsa_contiguous(
    const array &input,
    mlx::core::Stream s,
    mlx::core::metal::CommandEncoder &enc) {
  if (input.flags().row_contiguous) {
    return input;
  }
  array copy(input.shape(), input.dtype(), nullptr, {});
  copy.set_data(mlx::core::allocator::malloc(copy.nbytes()));
  mlx::core::copy_gpu(
      input, copy,
      input.ndim() == 0 ? mlx::core::CopyType::Scalar
                        : mlx::core::CopyType::General,
      s);
  enc.add_temporary(copy);
  return copy;
}

MTL::ComputePipelineState *
get_cached_paged_qsa_pipe(mlx::core::metal::Device &d,
                          const std::string &name) {
  thread_local const void *cached_dev = nullptr;
  thread_local std::unordered_map<std::string, MTL::ComputePipelineState *>
      cache;
  const void *cur_dev = static_cast<const void *>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache.clear();
    cached_dev = cur_dev;
  }
  auto it = cache.find(name);
  if (it != cache.end()) {
    return it->second;
  }
  auto *pipe = mlx::core::fast::paged::get_prebuilt_kernel(
      d, "qwen4_paged_qsa", "paged_qsa", name);
  cache.emplace(name, pipe);
  return pipe;
}

std::string paged_qsa_kernel_name(int head_dim, bool is_int8,
                                  int heads_per_group) {
  return std::string("qwen4_paged_qsa_attn_d") + std::to_string(head_dim) +
         (is_int8 ? "_int8_h" : "_bf16_h") + std::to_string(heads_per_group);
}

inline void bind_paged_qsa_pool_plane(
    mlx::core::metal::CommandEncoder &enc,
    const array &plane,
    int idx,
    uint32_t pool_blocks,
    size_t active_blocks) {
  // Charge only the active-block upper bound reachable via `block_tables`
  // (`min(pool_blocks, num_lanes * max_pages)`) to MLX's command-buffer memory
  // budget instead of the entire KV pool (up to 3 GiB at long context).
  const bool bounded = active_blocks < pool_blocks &&
      plane.ndim() >= 2 &&
      plane.shape(0) == static_cast<int>(pool_blocks) &&
      plane.flags().row_contiguous &&
      plane.offset() == 0 &&
      plane.data_size() == plane.size() &&
      (plane.data_size() % pool_blocks) == 0;
  if (bounded) {
    const size_t units_per_block = plane.data_size() / pool_blocks;
    enc.set_input_array_with_budget(
        plane, idx, units_per_block * active_blocks);
  } else {
    enc.set_input_array(plane, idx);
  }
}

class Qwen4PagedQsaAttentionBatch final : public mlx::core::UnaryPrimitive {
public:
  Qwen4PagedQsaAttentionBatch(mlx::core::Stream s, float scale, int page_size,
                              int block_size, int heads_per_group, bool is_int8,
                              int head_dim)
      : UnaryPrimitive(s), scale_(scale), page_size_(page_size),
        block_size_(block_size), heads_per_group_(heads_per_group),
        is_int8_(is_int8), head_dim_(head_dim) {}

  DEFINE_NAME(Qwen4PagedQsaAttentionBatch)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto &o = static_cast<const Qwen4PagedQsaAttentionBatch &>(other);
    return scale_ == o.scale_ && page_size_ == o.page_size_ &&
           block_size_ == o.block_size_ &&
           heads_per_group_ == o.heads_per_group_ && is_int8_ == o.is_int8_ &&
           head_dim_ == o.head_dim_;
  }

  std::vector<Shape>
  output_shapes(const std::vector<array> &inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array> &, array &) override {
    throw std::runtime_error("Qwen4PagedQsaAttentionBatch requires Metal");
  }

  void eval_gpu(const std::vector<array> &inputs, array &out) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    // Normalize all 10 inputs BEFORE binding pipeline/buffers.
    std::vector<array> bound;
    bound.reserve(inputs.size());
    for (const auto &in : inputs) {
      bound.push_back(ensure_paged_qsa_contiguous(in, s, enc));
    }

    out.set_data(mlx::core::allocator::malloc(out.nbytes()));

    const uint32_t num_q_heads = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t total_rows = static_cast<uint32_t>(bound[0].shape(2));
    const uint32_t pool_blocks = static_cast<uint32_t>(bound[1].shape(0));
    const uint32_t num_kv_heads = static_cast<uint32_t>(bound[1].shape(1));
    const uint32_t gqa = num_q_heads / num_kv_heads;
    const uint32_t head_groups =
        (gqa + static_cast<uint32_t>(heads_per_group_) - 1u) /
        static_cast<uint32_t>(heads_per_group_);
    const uint32_t max_pages = static_cast<uint32_t>(bound[5].shape(1));
    const uint32_t topk_blocks = static_cast<uint32_t>(bound[8].shape(1));

    const PagedQsaParams params{
        total_rows,
        num_q_heads,
        num_kv_heads,
        gqa,
        head_groups,
        static_cast<uint32_t>(page_size_),
        pool_blocks,
        max_pages,
        static_cast<uint32_t>(block_size_),
        topk_blocks,
        scale_,
        0u,
    };

    const uint32_t num_lanes = static_cast<uint32_t>(bound[5].shape(0));
    const size_t active_blocks = std::min<size_t>(
        pool_blocks, size_t(num_lanes) * size_t(max_pages));
    const std::string kname =
        paged_qsa_kernel_name(head_dim_, is_int8_, heads_per_group_);
    auto *pipe = get_cached_paged_qsa_pipe(d, kname);
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    bind_paged_qsa_pool_plane(enc, bound[1], 1, pool_blocks, active_blocks);
    bind_paged_qsa_pool_plane(enc, bound[2], 2, pool_blocks, active_blocks);
    if (is_int8_) {
      bind_paged_qsa_pool_plane(enc, bound[3], 3, pool_blocks, active_blocks);
      bind_paged_qsa_pool_plane(enc, bound[4], 4, pool_blocks, active_blocks);
    } else {
      enc.set_input_array(bound[3], 3);
      enc.set_input_array(bound[4], 4);
    }
    for (int i = 5; i < 10; ++i) {
      enc.set_input_array(bound[i], i);
    }
    enc.set_output_array(out, 10);
    enc.set_bytes(params, 11);
    enc.dispatch_threadgroups(MTL::Size(total_rows, num_kv_heads, head_groups),
                              MTL::Size(kQsaThreads, 1u, 1u));
  }

private:
  float scale_;
  int page_size_;
  int block_size_;
  int heads_per_group_;
  bool is_int8_;
  int head_dim_;
};
#endif

} // namespace

extern "C" mlx_array *mlx_qwen4_paged_qsa_attention_batch(
    mlx_array *queries, mlx_array *k_pool, mlx_array *v_pool,
    mlx_array *k_scales, mlx_array *v_scales, mlx_array *block_tables,
    mlx_array *row_to_lane, mlx_array *query_ends, mlx_array *selected_blocks,
    mlx_array *dense_mode, float scale, int page_size, int block_size) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return nullptr;
    }
    if (!queries || !k_pool || !v_pool || !k_scales || !v_scales ||
        !block_tables || !row_to_lane || !query_ends || !selected_blocks ||
        !dense_mode || !std::isfinite(scale) || page_size <= 0 ||
        block_size <= 0) {
      return nullptr;
    }
    const auto &q = *reinterpret_cast<array *>(queries);
    const auto &kp = *reinterpret_cast<array *>(k_pool);
    const auto &vp = *reinterpret_cast<array *>(v_pool);
    const auto &ks_in = *reinterpret_cast<array *>(k_scales);
    const auto &vs_in = *reinterpret_cast<array *>(v_scales);
    const auto &bt = *reinterpret_cast<array *>(block_tables);
    const auto &r2l = *reinterpret_cast<array *>(row_to_lane);
    const auto &qends = *reinterpret_cast<array *>(query_ends);
    const auto &sel = *reinterpret_cast<array *>(selected_blocks);
    const auto &dense = *reinterpret_cast<array *>(dense_mode);

    if (q.ndim() != 4 || q.shape(0) != 1 || q.dtype() != mlx::core::bfloat16) {
      return nullptr;
    }
    const int num_q_heads = q.shape(1);
    const int total_rows = q.shape(2);
    const int head_dim = q.shape(3);
    if (total_rows < 1 || (head_dim != 128 && head_dim != 256)) {
      return nullptr;
    }
    if (kp.ndim() != 4 || kp.shape() != vp.shape() ||
        kp.dtype() != vp.dtype()) {
      return nullptr;
    }
    const int num_kv_heads = kp.shape(1);
    if (num_kv_heads <= 0 || num_q_heads % num_kv_heads != 0 ||
        !token_major_page(kp, vp, num_kv_heads, head_dim, page_size)) {
      return nullptr;
    }
    const bool is_int8 = (kp.dtype() == mlx::core::int8);
    if (!is_int8 && kp.dtype() != mlx::core::bfloat16) {
      return nullptr;
    }
    array ks = ks_in;
    array vs = vs_in;
    if (is_int8) {
      if (!int8_page_scales_valid(kp, ks, vs, head_dim)) {
        return nullptr;
      }
    } else {
      if (ks.size() == 0 || ks.dtype() != mlx::core::float32) {
        ks = array({1.0f}, mlx::core::float32);
      }
      if (vs.size() == 0 || vs.dtype() != mlx::core::float32) {
        vs = array({1.0f}, mlx::core::float32);
      }
    }
    if (bt.ndim() != 2 || bt.dtype() != mlx::core::int32 || bt.shape(0) < 1 ||
        bt.shape(1) < 1 || r2l.shape() != Shape{total_rows} ||
        r2l.dtype() != mlx::core::int32 ||
        qends.shape() != Shape{total_rows} ||
        qends.dtype() != mlx::core::int32 || sel.ndim() != 2 ||
        sel.shape(0) != total_rows || sel.shape(1) < 1 ||
        sel.dtype() != mlx::core::int32 ||
        dense.shape() != Shape{total_rows} ||
        dense.dtype() != mlx::core::int32) {
      return nullptr;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto &dev = mlx::core::metal::device(stream.device);
    const int gqa = num_q_heads / num_kv_heads;
    int chosen_heads = 0;
    for (int h = std::min(2, gqa); h >= 1; --h) {
      auto *pipe = get_cached_paged_qsa_pipe(
          dev, paged_qsa_kernel_name(head_dim, is_int8, h));
      if (pipe && pipe->threadExecutionWidth() == kQsaSimdWidth &&
          pipe->maxTotalThreadsPerThreadgroup() >= kQsaThreads) {
        chosen_heads = h;
        break;
      }
    }
    if (chosen_heads == 0) {
      return nullptr;
    }

    auto prim = std::make_shared<Qwen4PagedQsaAttentionBatch>(
        stream, scale, page_size, block_size, chosen_heads, is_int8, head_dim);
    std::vector<array> inputs{q,  kp,  vp,    std::move(ks), std::move(vs),
                              bt, r2l, qends, sel,           dense};
    array out(q.shape(), q.dtype(), prim, std::move(inputs));
    return reinterpret_cast<mlx_array *>(new array(std::move(out)));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 batched paged QSA attention: " << e.what() << std::endl;
    return nullptr;
  }
#else
  (void)queries;
  (void)k_pool;
  (void)v_pool;
  (void)k_scales;
  (void)v_scales;
  (void)block_tables;
  (void)row_to_lane;
  (void)query_ends;
  (void)selected_blocks;
  (void)dense_mode;
  (void)scale;
  (void)page_size;
  (void)block_size;
  return nullptr;
#endif
}
