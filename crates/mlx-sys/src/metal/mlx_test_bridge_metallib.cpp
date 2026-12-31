// TEST-ONLY hook: checks paged_attn.metallib against the segmented SDPA and
// mixed-affine kernels their dispatchers can request. No production caller.

#include <cstdint>
#include <cstring>
#include <iostream>

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/metal.h"
#include "mlx_affine_mixed_qmm.h"
#include "mlx_paged_dispatch.h"
#include "mlx_paged_metallib.h"
#include "mlx_segmented_sdpa.h"

#include <functional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace mlx::core::mixed_projection {
const std::vector<std::string>& kernel_names();
}
namespace mlx::core::inkling2_ops {
const std::vector<std::string>& kernel_names();
}
namespace mlx::core::inkling2_moe {
const std::vector<std::string>& kernel_names();
}
namespace mlx::core::qwen4_prefill {
const std::vector<std::string>& kernel_names();
}
namespace mlx::core::qwen4_tiled64 {
const std::vector<std::string>& kernel_names();
}
namespace mlx::core::qwen4_prefill_moe {
const std::vector<std::string>& kernel_names();
}
namespace mlx::core::qwen_image_ops {
const std::vector<std::string>& kernel_names();
}
#endif

// True on a Metal device of no Apple GPU family (a hosted VM GPU): its
// compiler rejects the tensor ops the paged prefill kernels are built on.
extern "C" bool mlx_test_gpu_lacks_apple_family() {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;
  try {
    if (!metal::is_available())
      return false;
    return !metal::device(Device::gpu).mtl_device()->supportsFamily(
        MTL::GPUFamilyApple7);
  } catch (const std::exception &) {
    return false;
  }
#else
  return false;
#endif
}

// `family` is "segmented_sdpa", "affine_mixed", "mixed_projection",
// "splash_moe", "paged_prefill", "inkling2", "qwen4", "dflash2_attention",
// or "qwen_image". `counts` receives
// {names the dispatcher can request, the family's functions in the library,
// pipelines built}. `report` receives "missing <name>" / "unexpected <name>"
// lines.
// `build_pipelines` also builds every pipeline the dispatcher can build (each
// function-constant specialization for segmented SDPA) through the
// dispatcher's own loader. False without Metal, for an unknown family, on
// error, or when `report` cannot hold the text.
extern "C" bool mlx_test_bridge_metallib_check(const char *family,
                                               bool build_pipelines,
                                               int64_t *counts, char *report,
                                               size_t len) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;
  try {
    if (!family || !counts || !report || len == 0 || !metal::is_available())
      return false;
    auto &d = metal::device(Device::gpu);

    std::string prefix;
    std::vector<std::string> names;
    std::function<int64_t()> build;
    if (std::strcmp(family, "segmented_sdpa") == 0) {
      prefix = "mlx_node_sdpa_segmented";
      names = segmented_sdpa::metal_kernel_names();
      build = [&d, &names] {
        int64_t built = 0;
        for (const auto &sp : segmented_sdpa::metal_kernel_specializations()) {
          segmented_sdpa::segmented_kernel(d, sp);
          ++built;
        }
        // These NAX-only experimental pipelines use separate complete names,
        // without the legacy function-constant specialization record. Cover
        // every FP32 partial shape and both bounded reducers explicitly.
        if (metal::is_nax_available()) {
          for (const auto &name : names) {
            const bool fp32 = name.size() >= 5 &&
                name.compare(name.size() - 5, 5, "_fp32") == 0;
            const bool reducer = name.rfind("mlx_node_sdpa_segmented_reduce_256_", 0) == 0;
            if (!fp32 && !reducer) continue;
            fast::paged::get_prebuilt_kernel(d, "segmented_sdpa", "NAX pipeline check", name);
            ++built;
          }
        }
        return built;
      };
    } else if (std::strcmp(family, "affine_mixed") == 0) {
      prefix = "mlx_node_affine_qmv_wide_mixed";
      for (int width : affine_mixed::qmv_wide_widths())
        names.push_back(affine_mixed::qmv_wide_kernel_name(width));
      build = [&d] {
        int64_t built = 0;
        for (int width : affine_mixed::qmv_wide_widths()) {
          affine_mixed::qmv_wide_kernel(d, width);
          ++built;
        }
        return built;
      };
    } else if (std::strcmp(family, "mixed_projection") == 0) {
      prefix = "mixed_projection_";
      names = mixed_projection::kernel_names();
      build = [&d, &names] {
        if (!metal::is_nax_available()) return int64_t(0);
        for (const auto& name : names)
          fast::paged::get_prebuilt_kernel(d, "mixed_projection", "m8", name);
        return int64_t(names.size());
      };
    } else if (std::strcmp(family, "splash_moe") == 0) {
      prefix = "splash_moe_";
      names = {"splash_moe_route", "splash_moe_group", "splash_moe_gather",
          "splash_moe_gate_up_8", "splash_moe_gate_up_32",
          "splash_moe_down_8", "splash_moe_down_32",
          "splash_moe_combine", "splash_moe_probe_scatter",
          "splash_moe_gather_sg8", "splash_moe_gate_up_sg8",
          "splash_moe_down_sg8", "splash_moe_sg8_pack_probe",
          "splash_moe_m1_gate_up", "splash_moe_m1_down_combine"};
      build = [&d, &names] {
        if (!metal::is_nax_available()) return int64_t(0);
        for (const auto& name : names)
          fast::paged::get_prebuilt_kernel(d, "splash_moe", "grouped", name);
        return int64_t(names.size());
      };
    } else if (std::strcmp(family, "paged_prefill") == 0) {
      prefix = "paged_prefill_attention_";
      names = fast::paged::paged_prefill_attention_kernel_names();
      build = [&d] {
        if (mlx_test_gpu_lacks_apple_family()) return int64_t(0);
        return fast::paged::build_paged_prefill_attention_pipelines(d);
      };
    } else if (std::strcmp(family, "inkling2") == 0) {
      prefix = "inkling2_";
      std::vector<std::string> all_inkling2_names;
      for (const auto& name : fast::paged::inkling2_paged_kernel_names()) {
        all_inkling2_names.push_back(name);
      }
      for (const auto& name : inkling2_ops::kernel_names()) {
        all_inkling2_names.push_back(name);
      }
      for (const auto& name : inkling2_moe::kernel_names()) {
        all_inkling2_names.push_back(name);
      }
      // Check all inkling2-prefixed kernels (prefill + fused ops + MoE);
      // paged_attention_inkling2_* are also built directly in `build`.
      for (const auto& name : all_inkling2_names) {
        if (name.rfind(prefix, 0) == 0) {
          names.push_back(name);
        }
      }
      build = [&d, all_inkling2_names = std::move(all_inkling2_names)] {
        const bool lacks = mlx_test_gpu_lacks_apple_family();
        const bool q8q_ok = fast::paged::paged_prefill_int8_queries_supported(d);
        const bool nax_ok = metal::is_nax_available();
        int64_t built = 0;
        for (const auto& name : all_inkling2_names) {
          if (lacks && name.rfind("inkling2_paged_prefill_", 0) == 0) continue;
          if (!q8q_ok && name.find("_q8q_") != std::string::npos) continue;
          const bool is_nax_only =
              name.find("_nax_") != std::string::npos ||
              name == "inkling2_bf16_linear_batched" ||
              name == "inkling2_bf16_lm_head_softcap_argmax_p1";
          if (!nax_ok && is_nax_only) continue;
          fast::paged::get_prebuilt_kernel(d, "inkling2", "inkling2", name);
          ++built;
        }
        return built;
      };
    } else if (std::strcmp(family, "qwen4") == 0) {
      prefix = "qwen4_";
      names = qwen4_prefill::kernel_names();
      {
        const auto& tiled64 = qwen4_tiled64::kernel_names();
        names.insert(names.end(), tiled64.begin(), tiled64.end());
        const auto& prefill_moe = qwen4_prefill_moe::kernel_names();
        names.insert(names.end(), prefill_moe.begin(), prefill_moe.end());
      }
      static const std::vector<std::string> qwen4_extra_names = {
          // gdn_verify_batch.metal (12)
          "qwen4_gdn_decode_batch",
          "qwen4_gdn_decode_batch_split",
          "qwen4_gdn_replay_settle",
          "qwen4_gdn_rms_gate",
          "qwen4_gdn_verify_batch_deferred",
          "qwen4_gdn_verify_batch_deferred_split",
          "qwen4_gdn_verify_batch_deferred_lanes",
          "qwen4_gdn_verify_batch_deferred_lanes_split",
          "qwen4_gdn_verify_tree_deferred",
          "qwen4_gdn_verify_tree_deferred_split",
          "qwen4_gdn_verify_tree_deferred_lanes",
          "qwen4_gdn_verify_tree_deferred_lanes_split",
          // paged_indexer.metal (25)
          "qwen4_paged_indexer_score_nax",
          "qwen4_paged_indexer_score_nax_m16",
          "qwen4_paged_indexer_score_nax_qres",
          "qwen4_paged_indexer_score_nax_m16_qres",
          "qwen4_paged_indexer_score_nax_m16_qres_v2",
          "qwen4_paged_indexer_score_simd",
          "qwen4_paged_indexer_score_nax_fp8",
          "qwen4_paged_indexer_score_nax_m16_fp8",
          "qwen4_paged_indexer_score_nax_qres_fp8",
          "qwen4_paged_indexer_score_nax_m16_qres_fp8",
          "qwen4_paged_indexer_score_nax_m16_qres_fp8_v2",
          "qwen4_paged_indexer_score_simd_fp8",
          "qwen4_paged_indexer_score_simd_resident",
          "qwen4_paged_indexer_score_simd_resident_fp8",
          "qwen4_paged_indexer_score_nax_resident",
          "qwen4_paged_indexer_score_nax_resident_fp8",
          "qwen4_paged_indexer_select_radix11",
          "qwen4_paged_indexer_select_radix11_scores",
          "qwen4_paged_indexer_select_radix11_part",
          "qwen4_paged_indexer_select_radix11_merge",
          "qwen4_paged_indexer_select_radix11_resident",
          "qwen4_paged_indexer_select_radix11_resident_part",
          "qwen4_paged_indexer_select_radix11_resident_merge",
          "qwen4_paged_indexer_bias_resident_scores",
          "qwen4_merge_sparse_tree_topk",
          // paged_qsa_attention.metal (30: 15 ungated + 15 gated)
          "qwen4_paged_qsa_attn_d128_bf16_h1",
          "qwen4_paged_qsa_attn_d128_bf16_h2",
          "qwen4_paged_qsa_attn_d128_int8_h1",
          "qwen4_paged_qsa_attn_d128_int8_h2",
          "qwen4_paged_qsa_attn_d256_bf16_h1",
          "qwen4_paged_qsa_attn_d256_bf16_h2",
          "qwen4_paged_qsa_attn_d256_int8_h1",
          "qwen4_paged_qsa_attn_d256_int8_h2",
          "qwen4_paged_qsa_attn_reduce",
          "qwen4_paged_qsa_attn_splitk_d128_h2_bf16",
          "qwen4_paged_qsa_attn_splitk_d128_h2_q8",
          "qwen4_paged_qsa_attn_splitk_h2_bf16",
          "qwen4_paged_qsa_attn_splitk_h2_q8",
          "qwen4_paged_qsa_attn_splitk_h4_bf16",
          "qwen4_paged_qsa_attn_splitk_h4_q8",
          "qwen4_paged_qsa_attn_d128_bf16_h1_gated",
          "qwen4_paged_qsa_attn_d128_bf16_h2_gated",
          "qwen4_paged_qsa_attn_d128_int8_h1_gated",
          "qwen4_paged_qsa_attn_d128_int8_h2_gated",
          "qwen4_paged_qsa_attn_d256_bf16_h1_gated",
          "qwen4_paged_qsa_attn_d256_bf16_h2_gated",
          "qwen4_paged_qsa_attn_d256_int8_h1_gated",
          "qwen4_paged_qsa_attn_d256_int8_h2_gated",
          "qwen4_paged_qsa_attn_reduce_gated",
          "qwen4_paged_qsa_attn_splitk_d128_h2_bf16_gated",
          "qwen4_paged_qsa_attn_splitk_d128_h2_q8_gated",
          "qwen4_paged_qsa_attn_splitk_h2_bf16_gated",
          "qwen4_paged_qsa_attn_splitk_h2_q8_gated",
          "qwen4_paged_qsa_attn_splitk_h4_bf16_gated",
          "qwen4_paged_qsa_attn_splitk_h4_q8_gated",
          // qwen4_decode_ops.metal (22)
          "qwen4_gdn_ab_proj_f32",
          "qwen4_hc_down_act_q8_splitk_nax",
          "qwen4_hc_down_act_q8_splitk_simd",
          "qwen4_hc_down_act_reduce",
          "qwen4_hc_down_inject_rowmajor",
          "qwen4_hc_down_inject_tiled64",
          "qwen4_hc_down_inject_tiled64_c4",
          "qwen4_hc_down_inject_tiled64_nax",
          "qwen4_hc_inject_scale_bf16",
          "qwen4_hc_prefill_prologue_bf16",
          "qwen4_inject_norm_bf16",
          "qwen4_inject_norm_hc_down_inject_rowmajor",
          "qwen4_inject_norm_hc_down_inject_tiled64",
          "qwen4_inject_norm_hc_down_inject_tiled64_c4",
          "qwen4_moe_route_select_e256",
          "qwen4_moe_route_select_e512",
          "qwen4_moe_router_proj_f32",
          "qwen4_moe_router_proj_f32_m16",
          "qwen4_moe_router_proj_f32_m24",
          "qwen4_small_dense_bf16_out_bf16",
          "qwen4_small_dense_bf16_out_f32",
          "qwen4_stream_mean_bf16",
          // qwen4_dense_nax.metal (6)
          "qwen4_q8_nax_m8",
          "qwen4_q8_nax_m16",
          "qwen4_q8_sym_nax_m8",
          "qwen4_q8_sym_nax_m16",
          "qwen4_q8_sym_nax_m24",
          "qwen4_q8_nax_split_reduce",
          // qwen4_lm_head.metal (8)
          "qwen4_lm_head_argmax_stage2",
          "qwen4_lm_head_q6k_t64_argmax_stage1_nax",
          "qwen4_lm_head_q6k_t64_argmax_stage1_simd",
          "qwen4_lm_head_q8_argmax_stage1_nax",
          "qwen4_lm_head_q8_argmax_stage1_nax_m8",
          "qwen4_lm_head_q8_argmax_stage1_nax_m24",
          "qwen4_lm_head_q8_argmax_stage1_nax_m32",
          "qwen4_lm_head_q8_argmax_stage1_simd",
          // qwen4_moe.metal (46)
          "qwen4_moe_group",
          "qwen4_moe_gather",
          "qwen4_moe_plan_m16_v2",
          "qwen4_moe_plan_m16_split_v2",
          "qwen4_moe_combine_bf16",
          "qwen4_moe_combine_f32",
          "qwen4_moe_col_gu_q4k",
          "qwen4_moe_col_gu_q5k",
          "qwen4_moe_col_dn_a5",
          "qwen4_moe_col_dn_a8",
          "qwen4_moe_col_gu_q4k_unified",
          "qwen4_moe_col_gu_q5k_unified",
          "qwen4_moe_col_gu_q6k_unified",
          "qwen4_moe_col_dn_a5_unified",
          "qwen4_moe_col_dn_a8_unified",
          "qwen4_moe_col_dn_q4k_v2_unified",
          "qwen4_moe_col_dn_q5k_v2_unified",
          "qwen4_moe_col_dn_q6k_v2_unified",
          "qwen4_moe_nax_gu_q4k",
          "qwen4_moe_nax_gu_q5k",
          "qwen4_moe_nax_dn_a5",
          "qwen4_moe_nax_dn_a8",
          "qwen4_moe_nax_gu_q4k_m8k1",
          "qwen4_moe_nax_gu_q5k_m8k1",
          "qwen4_moe_nax_gu_q4k_m8k2",
          "qwen4_moe_nax_gu_q5k_m8k2",
          "qwen4_moe_nax_gu_q4k_m16_unified",
          "qwen4_moe_nax_gu_q5k_m16_unified",
          "qwen4_moe_nax_gu_q6k_m16_unified",
          "qwen4_moe_nax_gu_q4k_m16_split",
          "qwen4_moe_nax_gu_q5k_m16_split",
          "qwen4_moe_nax_gu_q6k_m16_split",
          "qwen4_moe_nax_dn_a5_m8k1",
          "qwen4_moe_nax_dn_a8_m8k1",
          "qwen4_moe_nax_dn_a5_m8k2",
          "qwen4_moe_nax_dn_a8_m8k2",
          "qwen4_moe_nax_dn_a5_m16_unified",
          "qwen4_moe_nax_dn_a8_m16_unified",
          "qwen4_moe_nax_dn_q4k_m16_unified",
          "qwen4_moe_nax_dn_q5k_m16_unified",
          "qwen4_moe_nax_dn_q6k_m16_unified",
          "qwen4_moe_nax_dn_a5_m16_split",
          "qwen4_moe_nax_dn_a8_m16_split",
          "qwen4_moe_nax_dn_q4k_m16_split",
          "qwen4_moe_nax_dn_q5k_m16_split",
          "qwen4_moe_nax_dn_q6k_m16_split",
      };
      names.insert(names.end(), qwen4_extra_names.begin(), qwen4_extra_names.end());
      build = [&d, &names] {
        const bool lacks = mlx_test_gpu_lacks_apple_family();
        const bool nax_ok = metal::is_nax_available();
        const bool apple10 = d.get_architecture_gen() >= 17;
        int64_t built = 0;
        for (const auto& name : names) {
          const bool is_mpp_sparse_qsa =
              name == "qwen4_sparse_attn_q8_split_kv2_g12_d256" ||
              name == "qwen4_sparse_attn_bf16_split_kv2_g12_d256" ||
              name == "qwen4_sparse_attn_q8_indep_kv2_g8_d256" ||
              name == "qwen4_sparse_attn_bf16_indep_kv2_g8_d256" ||
              name == "qwen4_sparse_attn_q8_indep_kv2_g12_d256" ||
              name == "qwen4_sparse_attn_bf16_indep_kv2_g12_d256";
          if (lacks && is_mpp_sparse_qsa) continue;
          const bool is_nax_only =
              name.find("_nax") != std::string::npos ||
              name == "qwen4_prefill_int8_quantize" ||
              name == "qwen4_moe_plan_m16_v2" ||
              name == "qwen4_moe_plan_m16_split_v2" ||
              name == "qwen4_sparse_attn_q8_split_kv2_g8_d256" ||
              name == "qwen4_sparse_attn_bf16_split_kv2_g8_d256";
          if ((!nax_ok || !apple10) && is_nax_only) continue;
          fast::paged::get_prebuilt_kernel(d, "qwen4", "qwen4", name);
          ++built;
        }
        return built;
      };
    } else if (std::strcmp(family, "dflash2_attention") == 0) {
      prefix = "dflash2_attention_";
      names = {
          "dflash2_attention_split",
          "dflash2_attention_reduce",
          "dflash2_attention_split_batched",
          "dflash2_attention_reduce_batched",
          "dflash2_attention_split_r16",
          "dflash2_attention_reduce_r16",
          "dflash2_attention_split_batched_r16",
          "dflash2_attention_reduce_batched_r16",
      };
      build = [&d, &names] {
        if (!metal::is_nax_available()) return int64_t(0);
        for (const auto& name : names) {
          fast::paged::get_prebuilt_kernel(d, "dflash2_attention", "dflash2_attention", name);
        }
        return int64_t(names.size());
      };
    } else if (std::strcmp(family, "qwen_image") == 0) {
      prefix = "qwen_image_";
      names = qwen_image_ops::kernel_names();
      build = [&d, &names] {
        const bool nax_ok =
            metal::is_nax_available() && d.get_architecture_gen() >= 17;
        int64_t built = 0;
        for (const auto& name : names) {
          const bool is_nax_only = name.find("_nax_") != std::string::npos;
          if (!nax_ok && is_nax_only) continue;
          fast::paged::get_prebuilt_kernel(d, "qwen_image", "ops", name);
          ++built;
        }
        return built;
      };
    } else {
      return false;
    }

    auto *lib = fast::paged::get_paged_attn_library(d);
    std::set<std::string> in_library;
    NS::Array *functions = lib->functionNames();
    for (NS::UInteger i = 0; i < functions->count(); ++i) {
      std::string name = functions->object<NS::String>(i)->utf8String();
      if (name.rfind(prefix, 0) == 0)
        in_library.insert(std::move(name));
    }

    std::ostringstream out;
    std::set<std::string> known(names.begin(), names.end());
    for (const auto &name : names) {
      if (!in_library.count(name))
        out << "missing " << name << "\n";
    }
    for (const auto &name : in_library) {
      if (!known.count(name))
        out << "unexpected " << name << "\n";
    }
    std::string text = out.str();
    int64_t built = 0;
    if (build_pipelines && text.empty())
      built = build();

    counts[0] = static_cast<int64_t>(names.size());
    counts[1] = static_cast<int64_t>(in_library.size());
    counts[2] = built;
    if (text.size() + 1 > len)
      return false;
    std::memcpy(report, text.c_str(), text.size() + 1);
    return true;
  } catch (const std::exception &e) {
    std::cerr << "mlx_test_bridge_metallib_check: " << e.what() << std::endl;
    return false;
  }
#else
  (void)family;
  (void)build_pipelines;
  (void)counts;
  (void)report;
  (void)len;
  return false;
#endif
}

// The error a paged prefill pipeline request for function `name` throws,
// NUL-terminated into `report`. False without Metal, when the pipeline
// builds, or when `report` cannot hold the text.
extern "C" bool mlx_test_paged_prefill_pipeline_error(const char *name,
                                                      char *report,
                                                      size_t len) {
#ifdef MLX_NODE_METAL_ENABLED
  using namespace mlx::core;
  if (!name || !report || len == 0 || !metal::is_available())
    return false;
  try {
    fast::paged::paged_prefill_pipeline(metal::device(Device::gpu), name);
    return false;
  } catch (const std::exception &e) {
    const std::string text = e.what();
    if (text.size() + 1 > len)
      return false;
    std::memcpy(report, text.c_str(), text.size() + 1);
    return true;
  }
#else
  (void)name;
  (void)report;
  (void)len;
  return false;
#endif
}
