#include <chrono>
#include <memory>

#include "mlx_common.h"
#include "mlx_sampling.h"

#ifdef MLX_NODE_METAL_ENABLED
namespace mlx::core::fast::paged {
void clear_inkling2_v2_scratch();
}
namespace mlx::core::inkling2_ops {
void clear_inkling2_ops_scratch();
}
namespace mlx::core::nemochonk_ops {
void clear_nemochonk_ops_scratch();
}
namespace mlx::core::dflash2_rows {
std::optional<array> metal_sample_ar_impl(
    const array& logits,
    const array* presence_bitmap,
    const array* pending_token,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    float presence_penalty,
    uint32_t suppressed_token_id,
    int sampler_mode);
}
#endif

#ifdef MLX_NODE_CUDA_ENABLED
#include "cuda/cuda_workspace_registry.h"
extern "C" void mlx_cuda_release_kv_staging() noexcept;
#endif

// Opaque handle for thread-local MLX PRNG key snapshots (`mlx_rng_state_*`).
struct mlx_rng_state;

extern "C" {

// Snapshot/restore the current thread's default MLX PRNG key
// (`KeySequence::default_()`). `KeySequence` holds a single ref-counted lazy
// `mlx::core::array key_` and uses implicitly-declared copy construction /
// assignment, so snapshotting and restoring perform zero GPU work and zero
// synchronization.
mlx_rng_state* mlx_rng_state_save() {
  try {
    auto* copy = new mlx::core::random::KeySequence(
        mlx::core::random::KeySequence::default_());
    return reinterpret_cast<mlx_rng_state*>(copy);
  } catch (const std::exception& e) {
    std::cerr << "mlx_rng_state_save error: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "mlx_rng_state_save unknown error" << std::endl;
    return nullptr;
  }
}

void mlx_rng_state_restore(mlx_rng_state* state) {
  if (state == nullptr) {
    return;
  }
  try {
    mlx::core::random::KeySequence::default_() =
        *reinterpret_cast<mlx::core::random::KeySequence*>(state);
  } catch (const std::exception& e) {
    std::cerr << "mlx_rng_state_restore error: " << e.what() << std::endl;
  } catch (...) {
    std::cerr << "mlx_rng_state_restore unknown error" << std::endl;
  }
}

void mlx_rng_state_delete(mlx_rng_state* state) {
  delete reinterpret_cast<mlx::core::random::KeySequence*>(state);
}

// Same clock as the [metal-command] stamps in mlx/backend/metal/device.cpp.
double mlx_steady_clock_now_s() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Synchronize with the default stream to ensure all operations complete
bool mlx_synchronize() {
  mlx_native_error_slot().clear();
  try {
    CudaGraphsEvalReadLock graphs_eval_lock;
    mlx_throw_test_native_failure();
    mlx::core::synchronize();
    return true;
  } catch (const std::exception& e) {
    std::cerr << "[MLX] Exception in synchronize: " << e.what() << std::endl;
    mlx_record_native_error("synchronize", e.what());
  } catch (...) {
    std::cerr << "[MLX] Unknown exception in synchronize" << std::endl;
    mlx_record_native_error("synchronize", "unknown exception");
  }
  return false;
}

// Clear the memory cache to prevent memory buildup
void mlx_clear_cache() {
  try {
#ifdef MLX_NODE_METAL_ENABLED
    mlx::core::fast::paged::clear_inkling2_v2_scratch();
    mlx::core::inkling2_ops::clear_inkling2_ops_scratch();
    mlx::core::nemochonk_ops::clear_nemochonk_ops_scratch();
#endif
#ifdef MLX_NODE_CUDA_ENABLED
    mlx_cuda_release_kv_staging();
#endif
    mlx::core::clear_cache();
  } catch (const std::exception& e) {
    std::cerr << "[MLX] Exception in clear_cache: " << e.what() << std::endl;
  } catch (...) {
    std::cerr << "[MLX] Unknown exception in clear_cache" << std::endl;
  }
}

// Trim the memory cache down to at most `target_bytes` by evicting
// least-recently-used cached buffers without synchronizing GPU streams or
// clearing external Metal/CUDA scratch arenas. Writes freed bytes through
// `out_freed_bytes` (which may be null). Returns 0 on success, -1 on caught
// exception.
int32_t mlx_trim_cache(uint64_t target_bytes, uint64_t* out_freed_bytes) {
  try {
    size_t freed = mlx::core::trim_cache(static_cast<size_t>(target_bytes));
    if (out_freed_bytes != nullptr) {
      *out_freed_bytes = static_cast<uint64_t>(freed);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[MLX] Exception in trim_cache: " << e.what() << std::endl;
    return -1;
  } catch (...) {
    std::cerr << "[MLX] Unknown exception in trim_cache" << std::endl;
    return -1;
  }
}

// Windows requires worker streams to be destroyed before thread teardown.
void mlx_clear_streams() {
  CudaGraphsEvalReadLock graphs_eval_lock;
#ifdef MLX_NODE_METAL_ENABLED
  mlx::core::fast::paged::clear_inkling2_v2_scratch();
  mlx::core::inkling2_ops::clear_inkling2_ops_scratch();
  mlx::core::nemochonk_ops::clear_nemochonk_ops_scratch();
#endif
  mlx::core::clear_streams();
#ifdef MLX_NODE_CUDA_ENABLED
  mlx_cuda_release_static_workspaces();
  mlx_cuda_release_kv_staging();
#endif
}

// Clear the compiler cache (traced computation graphs)
// This releases memory from compiled/traced functions
// Returns true on success, false on failure
bool mlx_compile_clear_cache() {
  try {
    mlx::core::detail::compile_clear_cache(mlx::core::detail::compile_cache());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "[MLX] Exception in compile_clear_cache: " << e.what() << std::endl;
    return false;
  } catch (...) {
    std::cerr << "[MLX] Unknown exception in compile_clear_cache" << std::endl;
    return false;
  }
}

// Temperatures in `[0, GREEDY_TEMPERATURE_EPS]` are treated as greedy (argmax)
// by every sampler below. This MUST match the Rust MTP accept gates in
// engine/params.rs / sampling.rs (`temperature <= 1e-6` == greedy): keeping the
// threshold identical makes the draft draw, target/bonus draw,
// sampling_distribution, the AR sampler, and the accept gates byte-consistent
// for tiny T (otherwise a tiny nonzero T would draw stochastically but accept
// greedily, or AR would diverge from MTP).
constexpr float GREEDY_TEMPERATURE_EPS = 1e-6f;

// ============================================================================
// Compiled sampling filters — each filter compiled separately (matches Python mlx-lm)
// ============================================================================
// Each filter produces a single Compiled primitive instead of ~30 individual ops.
// This reduces the eval tape by ~2,000 nodes per decode step.

// Top_k filter — NOT compiled because argpartition kth= requires concrete int.
// Applied inline with minimal ops. Less impactful since top_k is rarely used
// in typical sampling (temperature + top_p is the standard).
static array apply_top_k_filter(const array& logprobs, int k) {
  int vocab_size = logprobs.shape().back();
  if (k >= vocab_size) return logprobs;
  auto neg_logprobs = mlx::core::negative(logprobs);
  auto partitioned_indices = mlx::core::argpartition(neg_logprobs, k - 1, -1);
  auto shape = partitioned_indices.shape();
  mlx::core::Shape starts(shape.size(), 0);
  mlx::core::Shape ends(shape.begin(), shape.end());
  starts[starts.size() - 1] = k;
  auto mask_idx = mlx::core::slice(partitioned_indices, starts, ends);
  auto neg_inf = mlx::core::array(-std::numeric_limits<float>::infinity(), logprobs.dtype());
  return mlx::core::put_along_axis(logprobs, mask_idx, neg_inf, -1);
}

// Compiled top_p: one fused kernel (matches Python @mx.compile apply_top_p)
static auto& compiled_top_p_fn() {
  static auto fn = mlx::core::compile([](const std::vector<array>& inputs) {
    auto logprobs = inputs[0];
    auto top_p_arr = inputs[1];

    auto probs = mlx::core::exp(logprobs);
    auto sorted_indices = mlx::core::argsort(logprobs, -1);
    auto sorted_probs = mlx::core::take_along_axis(probs, sorted_indices, -1);
    auto cumulative_probs = mlx::core::cumsum(sorted_probs, -1);

    auto shape = sorted_indices.shape();
    int last_dim = shape[shape.size() - 1];
    auto arange_vals = mlx::core::arange(0, last_dim, sorted_indices.dtype());
    auto zeros = mlx::core::zeros_like(sorted_indices);
    auto inverse_indices = mlx::core::put_along_axis(zeros, sorted_indices, arange_vals, -1);
    cumulative_probs = mlx::core::take_along_axis(cumulative_probs, inverse_indices, -1);

    auto threshold = mlx::core::subtract(
        mlx::core::array(1.0f),
        mlx::core::subtract(top_p_arr, mlx::core::array(1e-7f)));
    auto mask = mlx::core::greater(cumulative_probs, threshold);
    auto neg_inf = mlx::core::array(-std::numeric_limits<float>::infinity(), logprobs.dtype());
    return std::vector<array>{mlx::core::where(mask, logprobs, neg_inf)};
  });
  return fn;
}

// MTPLX fast sparse top-p rule: after temperature scaling and top-k selection,
// keep a token while the cumulative probability mass before it is below top_p.
static auto& compiled_mtplx_top_p_fn() {
  static auto fn = mlx::core::compile([](const std::vector<array>& inputs) {
    auto logprobs = inputs[0];
    auto top_p_arr = inputs[1];

    auto probs = mlx::core::exp(logprobs);
    auto sorted_indices = mlx::core::argsort(mlx::core::negative(logprobs), -1);
    auto sorted_logprobs = mlx::core::take_along_axis(logprobs, sorted_indices, -1);
    auto sorted_probs = mlx::core::take_along_axis(probs, sorted_indices, -1);
    auto cumulative_before = mlx::core::subtract(
        mlx::core::cumsum(sorted_probs, -1),
        sorted_probs);
    auto keep_sorted = mlx::core::less(cumulative_before, top_p_arr);
    auto neg_inf = mlx::core::array(-std::numeric_limits<float>::infinity(), logprobs.dtype());
    auto selected_logprobs = mlx::core::where(keep_sorted, sorted_logprobs, neg_inf);

    auto shape = sorted_indices.shape();
    int last_dim = shape[shape.size() - 1];
    auto arange_vals = mlx::core::arange(0, last_dim, sorted_indices.dtype());
    auto zeros = mlx::core::zeros_like(sorted_indices);
    auto inverse_indices = mlx::core::put_along_axis(zeros, sorted_indices, arange_vals, -1);
    return std::vector<array>{mlx::core::take_along_axis(selected_logprobs, inverse_indices, -1)};
  });
  return fn;
}

// Compiled min_p: one fused kernel (matches Python @mx.compile apply_min_p)
static auto& compiled_min_p_fn() {
  static auto fn = mlx::core::compile([](const std::vector<array>& inputs) {
    auto logprobs = inputs[0];
    auto min_p_arr = inputs[1];

    auto sorted_indices = mlx::core::argsort(mlx::core::negative(logprobs), -1);
    auto sorted_logprobs = mlx::core::take_along_axis(logprobs, sorted_indices, -1);

    auto shape = sorted_logprobs.shape();
    mlx::core::Shape starts(shape.size(), 0);
    mlx::core::Shape ends(shape.begin(), shape.end());
    ends[ends.size() - 1] = 1;
    auto top_logprobs = mlx::core::slice(sorted_logprobs, starts, ends);

    auto log_min_p = mlx::core::log(min_p_arr);
    auto scaled_min_p = mlx::core::add(top_logprobs, log_min_p);
    auto tokens_to_remove = mlx::core::less(sorted_logprobs, scaled_min_p);

    // Keep at least 1 token
    mlx::core::Shape first_starts(shape.size(), 0);
    mlx::core::Shape first_ends(shape.begin(), shape.end());
    first_ends[first_ends.size() - 1] = 1;
    auto keep_first = mlx::core::zeros_like(mlx::core::slice(tokens_to_remove, first_starts, first_ends));
    // Force-keep the top token (sorted position 0). put_along_axis requires
    // indices.ndim == array.ndim, so the index array must match the logits'
    // rank: shape [batch..., 1] all-zeros (not a fixed 1-D [0], which throws
    // on 2-D [batch, vocab] logits). For 1-D logits this is byte-identical.
    auto keep_indices = mlx::core::zeros(keep_first.shape(), mlx::core::int32);
    tokens_to_remove = mlx::core::put_along_axis(tokens_to_remove, keep_indices, keep_first, -1);

    auto neg_inf = mlx::core::array(-std::numeric_limits<float>::infinity(), logprobs.dtype());
    auto selected_logprobs = mlx::core::where(tokens_to_remove, neg_inf, sorted_logprobs);

    int last_dim = shape[shape.size() - 1];
    auto zeros = mlx::core::zeros_like(sorted_indices);
    auto arange_vals = mlx::core::arange(0, last_dim, sorted_indices.dtype());
    auto inverse_indices = mlx::core::put_along_axis(zeros, sorted_indices, arange_vals, -1);
    return std::vector<array>{mlx::core::take_along_axis(selected_logprobs, inverse_indices, -1)};
  });
  return fn;
}

// Categorical sampling with temperature — NOT compiled.
//
// The C++ compile() API does not support random state management
// (inputs/outputs=mx.random.state is a Python-only feature).
// Compiling random::categorical would capture the random key at trace time
// and reuse it on every call, corrupting MLX's global random state.
static array categorical_with_temp(const array& logprobs, const array& inv_temp) {
  auto scaled = mlx::core::multiply(logprobs, inv_temp);
  return mlx_categorical(scaled, -1);
}

// ============================================================================
// Shared filter chain — the SINGLE source of truth for the distribution the
// compiled sampler draws from.
// ============================================================================
//
// `mlx_compiled_sample_full` (the categorical draw) and
// `mlx_compiled_sampling_distribution` (the normalized proposal/target
// density consumed by stochastic MTP acceptance) MUST sample from the exact
// same distribution. Factoring the filter chain here makes them impossible to
// drift: both call this helper, then either draw via `categorical_with_temp`
// or normalize via `softmax`.
//
// The returned pair is `(filtered_logits, inv_temp)`; the distribution the
// sampler draws from is `softmax(filtered_logits * inv_temp)` along the last
// axis (this is exactly what `random::categorical` evaluates after the
// `multiply` in `categorical_with_temp`).
//
// `needs_filters` mirrors the caller's fast-path gate. When false the caller
// short-circuits to the no-filter path (raw logits + 1/temperature); this
// helper is only invoked on the filtered path so the two callers stay
// byte-identical to their respective fast paths.
struct CompiledSamplerLogits {
  array filtered_logits;
  array inv_temp;
};

static CompiledSamplerLogits compiled_sampler_logits(
    const array& logits,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    int sampler_mode
) {
  // Default mode filters on raw model probabilities, then applies temperature
  // only for the final categorical draw. MTPLX parity mode filters on the
  // temperature-scaled distribution, matching its sparse MTP proposal path.
  //
  // Promote low-precision logits (bf16/f16) to float32 before computing
  // logprobs (`logits - logsumexp(logits)`): subtracting `logsumexp` in bf16
  // shifts exponents upward and crushes distinct logits into coarse 7-bit
  // mantissa bins, flipping top_k ordering and diverging from
  // `dflash2_rows.metal`, `sparse_distributions_from_logits`, and the
  // temperature_first / no-filter paths (which already promote via `1/T`).
  bool temperature_first = sampler_mode == 1;
  auto sampler_logits =
      (logits.dtype() == mlx::core::bfloat16 || logits.dtype() == mlx::core::float16)
          ? mlx::core::astype(logits, mlx::core::float32)
          : logits;
  if (temperature_first) {
    sampler_logits = mlx::core::multiply(sampler_logits, mlx::core::array(1.0f / temperature));
  }

  // Convert sampler logits to logprobs: logprobs = logits - logsumexp(logits)
  auto logsumexp = mlx::core::logsumexp(sampler_logits, std::vector<int>{-1}, true);
  auto logprobs = mlx::core::subtract(sampler_logits, logsumexp);

  // Apply filters (each compiled into minimal graph nodes). MTPLX parity uses
  // temperature-scaled top-k support plus its fast sparse top-p keep rule. The
  // default keeps the existing mlx-node top-k then top-p behavior.
  if (top_k > 0) {
    logprobs = apply_top_k_filter(logprobs, top_k);
  }
  if (top_p > 0.0f && top_p < 1.0f) {
    auto top_p_arr = mlx::core::array(top_p);
    // MTPLX parity uses its fast sparse top-p keep rule; default keeps the
    // existing mlx-node top-p behavior.
    logprobs = temperature_first
                   ? compiled_mtplx_top_p_fn()({logprobs, top_p_arr})[0]
                   : compiled_top_p_fn()({logprobs, top_p_arr})[0];
  }

  if (min_p > 0.0f) {
    logprobs = compiled_min_p_fn()({logprobs, mlx::core::array(min_p)})[0];
  }

  // In MTPLX parity mode `logprobs` is already temperature-scaled, so the
  // final scale is 1.0.
  auto inv_temp = mlx::core::array(temperature_first ? 1.0f : (1.0f / temperature));
  return CompiledSamplerLogits{std::move(logprobs), std::move(inv_temp)};
}

// ============================================================================
// Main compiled sampling function — uses compiled filters
// ============================================================================
mlx_array* mlx_compiled_sample_full(
    mlx_array* logits_handle,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    int sampler_mode
) {
  try {
  auto logits = *reinterpret_cast<array*>(logits_handle);

  // Fast path: tiny temperature means argmax (greedy). Treat the whole
  // [0, GREEDY_TEMPERATURE_EPS] band as greedy so the draft draw matches the
  // Rust accept gate (temperature <= 1e-6).
  if (temperature <= GREEDY_TEMPERATURE_EPS) {
    auto result = mlx::core::argmax(logits, -1);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  }

#ifdef MLX_NODE_METAL_ENABLED
  // Fused zero-sort Metal AR sampling (2-3 dispatches vs ~65 dispatches for
  // compiled top-k/top-p/min-p + categorical). Falls back seamlessly when
  // unsupported (sampler_mode != 0, float16, top_k > 256, rows > 64, CPU).
  if (sampler_mode == 0) {
    if (auto fused = mlx::core::dflash2_rows::metal_sample_ar_impl(
            logits,
            /*presence_bitmap=*/nullptr,
            /*pending_token=*/nullptr,
            temperature,
            top_k,
            top_p,
            min_p,
            /*presence_penalty=*/0.0f,
            /*suppressed_token_id=*/0xffffffffu,
            sampler_mode)) {
      return reinterpret_cast<mlx_array*>(new array(std::move(*fused)));
    }
  }
#endif

  bool needs_filters = (top_k > 0) || (top_p > 0.0f && top_p < 1.0f) || (min_p > 0.0f);

  // Fast path: no filters — categorical only
  if (!needs_filters) {
    auto inv_temp = mlx::core::array(1.0f / temperature);
    auto result = categorical_with_temp(logits, inv_temp);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  }

  auto sampler =
      compiled_sampler_logits(logits, temperature, top_k, top_p, min_p, sampler_mode);
  // Apply temperature and sample — uncompiled categorical.
  auto result = categorical_with_temp(sampler.filtered_logits, sampler.inv_temp);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    // A C++ exception here (e.g. an invalid sampler filter shape) must not
    // unwind across the Rust FFI boundary — that aborts the process. Return
    // null so the caller surfaces a recoverable Result error instead.
    std::cerr << "mlx_compiled_sample_full error: " << e.what() << std::endl;
    return nullptr;
  }
}

// ============================================================================
// Compiled sampling distribution — the normalized probability vector the
// compiled sampler draws from.
// ============================================================================
//
// Returns `softmax(filtered_logits * inv_temp)` over the last axis, i.e. the
// EXACT distribution `mlx_compiled_sample_full` samples its token from, using
// the SAME `sampler_mode` filter ordering. Stochastic MTP acceptance consumes
// this as the proposal density `q` (draft logits) and the target density `p`
// (verify logits) so the probability-ratio accept/reject and residual resample
// match the draw distribution by construction — preserving Leviathan-Chen
// exactness for arbitrary temperature/top_k/top_p/min_p and both parity modes.
//
// Filtered-out tokens (`-inf` logits) softmax to exactly 0, matching the
// categorical draw's support. The output dtype follows `softmax` on the input
// dtype; callers cast to f32 for the accept math.
//
// At temperature == 0 the sampler is argmax-only and accept/reject ignores the
// proposal density, so callers MUST NOT call this at T=0; this function still
// returns a defined one-hot argmax distribution (so a stray call is benign).
mlx_array* mlx_compiled_sampling_distribution(
    mlx_array* logits_handle,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    int sampler_mode
) {
  try {
  auto logits = *reinterpret_cast<array*>(logits_handle);

  // Tiny T (greedy): argmax-only sampler. Return a one-hot distribution so a
  // stray caller sees a defined, normalized vector (accept/reject ignores q/p
  // when greedy). The whole [0, GREEDY_TEMPERATURE_EPS] band is greedy to match
  // the Rust accept gate (temperature <= 1e-6).
  //
  // Build the one-hot in int32 index space (NOT the logits dtype): for bf16/f16
  // logits with a large vocab, integer token IDs (e.g. ~150k) are not exactly
  // representable, so a float `arange == idx` comparison could place the `1.0`
  // at the wrong position and shift `argmax(p_target)`. Comparing int32 indices
  // is exact; only the final 0/1 mask is cast to the logits dtype.
  if (temperature <= GREEDY_TEMPERATURE_EPS) {
    auto idx = mlx::core::argmax(logits, -1, true);
    int vocab = logits.shape().back();
    auto positions = mlx::core::arange(0, vocab, mlx::core::int32);
    auto one_hot = mlx::core::equal(positions, mlx::core::astype(idx, mlx::core::int32));
    auto result = mlx::core::astype(one_hot, logits.dtype());
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  }

  bool needs_filters = (top_k > 0) || (top_p > 0.0f && top_p < 1.0f) || (min_p > 0.0f);

  // Fast path: no filters — softmax(logits / temperature), matching the
  // no-filter `categorical_with_temp(logits, 1/temperature)` draw.
  if (!needs_filters) {
    auto scaled = mlx::core::multiply(logits, mlx::core::array(1.0f / temperature));
    auto result = mlx::core::softmax(scaled, std::vector<int>{-1}, true);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  }

  auto sampler =
      compiled_sampler_logits(logits, temperature, top_k, top_p, min_p, sampler_mode);
  // The categorical draw is over `softmax(filtered_logits * inv_temp)`; return
  // that normalized distribution instead of drawing from it. `precise=true`
  // softmax: the draw distribution is analytically softmax, and precise f32
  // probabilities matter for the `min(1, p/q)` accept ratio downstream.
  auto scaled = mlx::core::multiply(sampler.filtered_logits, sampler.inv_temp);
  auto result = mlx::core::softmax(scaled, std::vector<int>{-1}, true);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_compiled_sampling_distribution error: " << e.what() << std::endl;
    return nullptr;
  }
}

// ============================================================================
// Compiled Sampling with Logprobs
// ============================================================================
// Uses an inline compiled categorical sampler for the final sampling step.

void mlx_compiled_sample_and_logprobs(
    mlx_array* logits_handle,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    int sampler_mode,
    mlx_array** out_token,
    mlx_array** out_logprobs
) {
  try {
  auto logits = *reinterpret_cast<array*>(logits_handle);
  auto logits_f32 =
      (logits.dtype() == mlx::core::bfloat16 || logits.dtype() == mlx::core::float16)
          ? mlx::core::astype(logits, mlx::core::float32)
          : logits;

  // Compute logprobs once in float32 (matching `compiled_sampler_logits`) so
  // bf16/f16 logits do not lose mantissa precision on `logits - logsumexp`.
  auto logsumexp_val = mlx::core::logsumexp(logits_f32, std::vector<int>{-1}, true);
  auto logprobs = mlx::core::subtract(logits_f32, logsumexp_val);

  // Greedy fast path. Treat the whole [0, GREEDY_TEMPERATURE_EPS] band as
  // greedy so the AR sampler stays byte-identical with the MTP samplers and the
  // Rust accept gate (temperature <= 1e-6) at tiny T.
  if (temperature <= GREEDY_TEMPERATURE_EPS) {
    auto result = mlx::core::argmax(logits, -1);
    // Publish both out-handles only after BOTH allocations succeed: if the
    // second `new array` threw, the first would leak (the catch below nulls
    // the out-params). Holding them in unique_ptr until release() makes the
    // pair atomic — a throw frees the first via RAII.
    auto tok = std::make_unique<array>(std::move(result));
    auto lp = std::make_unique<array>(std::move(logprobs));
    *out_token = reinterpret_cast<mlx_array*>(tok.release());
    *out_logprobs = reinterpret_cast<mlx_array*>(lp.release());
    return;
  }

#ifdef MLX_NODE_METAL_ENABLED
  // Match `mlx_compiled_sample_full`'s fused Metal AR draw and RNG advancement
  // bit-for-bit while still returning the original float32 logprobs.
  if (sampler_mode == 0) {
    if (auto fused = mlx::core::dflash2_rows::metal_sample_ar_impl(
            logits,
            /*presence_bitmap=*/nullptr,
            /*pending_token=*/nullptr,
            temperature,
            top_k,
            top_p,
            min_p,
            /*presence_penalty=*/0.0f,
            /*suppressed_token_id=*/0xffffffffu,
            sampler_mode)) {
      auto tok = std::make_unique<array>(std::move(*fused));
      auto lp = std::make_unique<array>(std::move(logprobs));
      *out_token = reinterpret_cast<mlx_array*>(tok.release());
      *out_logprobs = reinterpret_cast<mlx_array*>(lp.release());
      return;
    }
  }
#endif

  // Keep random key acquisition outside compile(): C++ graph tracing does
  // not thread MLX's global random state through compiled inputs/outputs.
  bool needs_filters = (top_k > 0) || (top_p > 0.0f && top_p < 1.0f) || (min_p > 0.0f);
  if (!needs_filters) {
    auto temp_array = mlx::core::array(1.0f / temperature);
    auto result = categorical_with_temp(logprobs, temp_array);
    // Atomic publish (see greedy path): both unique_ptrs release only after
    // both allocations succeed, so a throw can't leak the token handle.
    auto tok = std::make_unique<array>(std::move(result));
    auto lp = std::make_unique<array>(std::move(logprobs));
    *out_token = reinterpret_cast<mlx_array*>(tok.release());
    *out_logprobs = reinterpret_cast<mlx_array*>(lp.release());
    return;
  }

  // Keep original for return
  auto original_logprobs = logprobs;

  bool temperature_first = sampler_mode == 1;
  auto sampler_logprobs = logprobs;
  if (temperature_first) {
    auto scaled_logits = mlx::core::multiply(logits, mlx::core::array(1.0f / temperature));
    auto scaled_logsumexp = mlx::core::logsumexp(scaled_logits, std::vector<int>{-1}, true);
    sampler_logprobs = mlx::core::subtract(scaled_logits, scaled_logsumexp);
  }

  // Apply filters. MTPLX parity uses temperature-scaled top-k support plus its
  // fast sparse top-p keep rule; default mode preserves the existing ordering.
  logprobs = sampler_logprobs;
  auto apply_top_p_inline = [&logprobs](float p) {
    if (p <= 0.0f || p >= 1.0f) return;
    auto probs = mlx::core::exp(logprobs);
    auto sorted_indices = mlx::core::argsort(logprobs, -1);
    auto sorted_probs = mlx::core::take_along_axis(probs, sorted_indices, -1);
    auto cumulative_probs = mlx::core::cumsum(sorted_probs, -1);
    auto shape = sorted_indices.shape();
    int last_dim = shape[shape.size() - 1];
    auto arange_vals = mlx::core::arange(0, last_dim, sorted_indices.dtype());
    auto zeros = mlx::core::zeros_like(sorted_indices);
    auto inverse_indices = mlx::core::put_along_axis(zeros, sorted_indices, arange_vals, -1);
    cumulative_probs = mlx::core::take_along_axis(cumulative_probs, inverse_indices, -1);
    // Subtract epsilon for numerical stability (consistent with Rust path)
    constexpr float EPSILON = 1e-7f;
    auto threshold = mlx::core::array((1.0f - p) - EPSILON);
    auto mask = mlx::core::greater(cumulative_probs, threshold);
    auto neg_inf = mlx::core::array(-std::numeric_limits<float>::infinity(), logprobs.dtype());
    logprobs = mlx::core::where(mask, logprobs, neg_inf);
  };
  auto apply_mtplx_top_p_inline = [&logprobs](float p) {
    if (p <= 0.0f || p >= 1.0f) return;
    logprobs = compiled_mtplx_top_p_fn()({logprobs, mlx::core::array(p)})[0];
  };

  if (top_k > 0) {
    logprobs = apply_top_k_filter(logprobs, top_k);
  }
  if (temperature_first) {
    apply_mtplx_top_p_inline(top_p);
  } else {
    apply_top_p_inline(top_p);
  }

  if (min_p > 0.0f) {
    auto sorted_indices = mlx::core::argsort(mlx::core::negative(logprobs), -1);
    auto sorted_logprobs = mlx::core::take_along_axis(logprobs, sorted_indices, -1);
    auto shape = sorted_logprobs.shape();
    mlx::core::Shape starts(shape.size(), 0);
    mlx::core::Shape ends(shape.begin(), shape.end());
    ends[ends.size() - 1] = 1;
    auto top_logprobs = mlx::core::slice(sorted_logprobs, starts, ends);
    auto log_min_p = mlx::core::array(std::log(min_p));
    auto scaled_min_p = mlx::core::add(top_logprobs, log_min_p);
    auto tokens_to_remove = mlx::core::less(sorted_logprobs, scaled_min_p);
    mlx::core::Shape first_starts(shape.size(), 0);
    mlx::core::Shape first_ends(shape.begin(), shape.end());
    first_ends[first_ends.size() - 1] = 1;
    auto keep_first = mlx::core::zeros_like(mlx::core::slice(tokens_to_remove, first_starts, first_ends));
    // Force-keep the top token (sorted position 0). put_along_axis requires
    // indices.ndim == array.ndim, so the index array must match the logits'
    // rank: shape [batch..., 1] all-zeros (not a fixed 1-D [0], which throws
    // on 2-D [batch, vocab] logits). For 1-D logits this is byte-identical.
    auto keep_indices = mlx::core::zeros(keep_first.shape(), mlx::core::int32);
    tokens_to_remove = mlx::core::put_along_axis(tokens_to_remove, keep_indices, keep_first, -1);
    auto neg_inf = mlx::core::array(-std::numeric_limits<float>::infinity(), logprobs.dtype());
    auto selected_logprobs = mlx::core::where(tokens_to_remove, neg_inf, sorted_logprobs);
    int last_dim = shape[shape.size() - 1];
    auto zeros = mlx::core::zeros_like(sorted_indices);
    auto arange_vals = mlx::core::arange(0, last_dim, sorted_indices.dtype());
    auto inverse_indices = mlx::core::put_along_axis(zeros, sorted_indices, arange_vals, -1);
    logprobs = mlx::core::take_along_axis(selected_logprobs, inverse_indices, -1);
  }

  auto temp_array = mlx::core::array(temperature_first ? 1.0f : (1.0f / temperature));
  auto result = categorical_with_temp(logprobs, temp_array);

  // Atomic publish (see greedy path): both unique_ptrs release only after
  // both allocations succeed, so a throw can't leak the token handle.
  auto tok = std::make_unique<array>(std::move(result));
  auto lp = std::make_unique<array>(std::move(original_logprobs));
  *out_token = reinterpret_cast<mlx_array*>(tok.release());
  *out_logprobs = reinterpret_cast<mlx_array*>(lp.release());
  } catch (const std::exception& e) {
    // Leave the out-handles null so the Rust caller's `from_handle` surfaces a
    // recoverable error rather than letting the exception abort the process.
    std::cerr << "mlx_compiled_sample_and_logprobs error: " << e.what() << std::endl;
    *out_token = nullptr;
    *out_logprobs = nullptr;
  }
}

// Stop gradient: detach tensor from computation graph
mlx_array* mlx_stop_gradient(mlx_array* a) {
    try {
        auto arr = reinterpret_cast<mlx::core::array*>(a);
        auto result = mlx::core::stop_gradient(*arr);
        return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(result)));
    } catch (const std::exception& e) {
        std::cerr << "mlx_stop_gradient error: " << e.what() << std::endl;
        return nullptr;
    }
}

}  // extern "C"
