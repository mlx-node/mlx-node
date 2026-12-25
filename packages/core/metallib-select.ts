// Deterministic selection of the mlx.metallib produced by the mlx-sys build
// that the just-built native addon actually linked against.
//
// Background: cargo keeps one `mlx-sys-<hash>/out` dir per (target, profile,
// compiler-metadata) fingerprint, and stale hash dirs from earlier toolchains
// or earlier MLX submodule pins survive next to the current one (locally and
// in CI-restored cargo caches). A naive "first directory that contains
// mlx.metallib" scan can therefore pair a stale metallib with a fresh .node —
// the kernels then mismatch the compiled C++ and inference produces garbage
// without any error. Selection is bound to the build that just ran:
//
//   1. AUTHORITATIVE binding: MLX bakes the absolute path of its cmake
//      kernels output into the addon as the `METAL_PATH` compile definition
//      (`mlx/backend/metal/device.cpp` `default_mtllib_path`). That string
//      names the exact `mlx-sys-<hash>/out` dir the addon linked against, so
//      `extractBakedMetallibBinding` reads it out of the freshly built .node
//      and the copy step ships that exact file (with its `out/lib` install
//      copy required to be byte-identical when both exist) — no heuristics,
//      immune to newer same-pin dirs left by other cargo invocations
//      (different feature unification, clippy/test builds, rust-cache
//      restores) that a recency ranking could wrongly prefer.
//   2. Heuristic fallback (only when no METAL_PATH is baked, e.g. a
//      Metal-less addon): scan the tree the napi build used —
//      `<targetRoot>/<triple>/<profile>/build` (napi always passes
//      `--target`), with the plain `<targetRoot>/<profile>/build` layout as
//      a napi-less fallback — and pick the `mlx-sys-*` dir cargo touched
//      most recently (`invoked.timestamp` / build-script `output` /
//      metallib mtime).
//   3. Content gates run on the chosen metallib either way: minimum size +
//      expected kernel names (the NAX kernels included: every Metal build
//      carries them), plus a min-OS stamp check against the intended
//      deployment floor. Failures abort the build loudly instead
//      of shipping a broken pairing.
//
// Prebuilt MLX (crates/mlx-sys/build.rs "Prebuilt MLX"): when mlx-sys links
// a downloaded libmlx.a instead of building it, the baked METAL_PATH is the
// producer's sentinel `.../mlx-prebuilt/<release_tag>/kernels/mlx.metallib`,
// which names the release, not a local dir. The mlx-sys OUT_DIR is then read
// from the second path the bridge bakes, `<OUT_DIR>/paged_attn.metallib`
// (`MLX_NODE_PAGED_ATTN_METALLIB` in metal/mlx_paged_dispatch.cpp); build.rs puts
// both metallibs in `<OUT_DIR>/lib` in that mode (the prebuilt mlx.metallib
// as a hard link or copy), so no cache location is re-derived here.
//
// Stale dirs are deliberately NOT deleted: they are live cargo cache for
// other toolchains/branches, and deleting them forces a full MLX rebuild.
import { readdirSync, readFileSync, statSync, type Stats } from 'node:fs';
import { join, normalize } from 'node:path';

export interface MetallibCandidate {
  /** Cargo OUT_DIR, including when CMake installs in its mlx-cmake child. */
  outDir: string;
  /** The MLX install directory — also holds paged_attn.metallib. */
  libDir: string;
  metallibPath: string;
  size: number;
  metallibMtimeMs: number;
  /** Newest cargo activity observed for this build-script dir (ms). */
  rankMtimeMs: number;
}

/** `MACOS_DEPLOYMENT_TARGET_FLOOR` of `crates/mlx-sys/build.rs`. */
export const MACOS_DEPLOYMENT_FLOOR = '26.2';

/** Smallest healthy mlx.metallib observed is ~154 MB; anything far below is truncated. */
export const MIN_METALLIB_BYTES = 100 * 1024 * 1024;

/**
 * paged_attn.metallib holds the paged-attention kernels (~19.5 MB) and the
 * prebuilt bridge kernels (K-quant ~12 MB with NAX, segmented SDPA and mixed
 * affine ~70 KB); a healthy build is ~31.9 MB.
 * A 4 MiB floor keeps generous headroom for future kernel trimming while
 * still catching a truncated or interrupted write.
 */
export const MIN_PAGED_METALLIB_BYTES = 4 * 1024 * 1024;

/**
 * K-quant kernels metal/mlx_kquant_metal.cpp loads from paged_attn.metallib (it has
 * no JIT fallback): one base kernel per dtype, float32-partial `_f32` split-K
 * markers across all three per-dtype AIR units (`float`, `float16_t`, `bfloat16_t`)
 * and all three split-K forms (row-major, Tiled64, affine Tiled64), the
 * function-constant sorted gather, and the bfloat16-only sg8 pair. A metallib
 * without them builds fine and then throws on the first GGUF K-quant matmul (or
 * split-K prefill).
 */
export const KQUANT_KERNEL_MARKERS = [
  'q4k_qmv_fast_float_gs_32_b_4_batch_0',
  'q6k_qmm_t_float16_t_gs_16_b_6_alN_true_batch_0',
  'iq3s_dequantize_bfloat16_t_gs_32_b_3',
  'q4k_qmm_t_splitk_float_gs_32_b_4_alN_true_f32',
  'q4k_qmm_t_splitk_t64_float16_t_gs_32_b_4_alN_true_f32',
  'q4k_qmm_t_splitk_bfloat16_t_gs_32_b_4_alN_true_f32',
  'q4k_qmm_t_splitk_t64_bfloat16_t_gs_32_b_4_alN_true_f32',
  'a4g64_qmm_t_splitk_t64_bfloat16_t_gs_64_b_4_alN_true_f32',
  'q5k_gather_qmm_rhs_nt_bfloat16_t_gs_32_b_5_bm_16_bn_32_bk_32_wm_1_wn_2',
  'q4k_qmv_sg8_bfloat16_t_gs_32_b_4',
  'kquant_qmv_sg8_prep_bfloat16_t_gs_16',
] as const;

/**
 * GGUF repack kernels (common/mlx_gguf_repack.h kernel table), loaded from
 * paged_attn.metallib with no JIT fallback: every name of the table, which the
 * Rust test gguf_repack_metallib_names compares with this list both ways.
 */
export const GGUF_REPACK_KERNEL_MARKERS = [
  'mlx_node_gguf_repack_q4k',
  'mlx_node_gguf_repack_q4k_t64',
  'mlx_node_gguf_repack_q5k',
  'mlx_node_gguf_repack_q5k_t64',
  'mlx_node_gguf_repack_q6k',
  'mlx_node_gguf_repack_q6k_t64',
  'mlx_node_gguf_repack_iq4xs',
  'mlx_node_gguf_repack_iq4xs_t64',
  'mlx_node_gguf_repack_q3k',
  'mlx_node_gguf_repack_q3k_t64',
  'mlx_node_gguf_repack_iq4nl',
  'mlx_node_gguf_repack_iq4nl_t64',
  'mlx_node_gguf_repack_iq3s',
  'mlx_node_gguf_repack_iq3s_t64',
  'mlx_node_gguf_repack_q8_0',
  'mlx_node_gguf_repack_mxfp4',
  'mlx_node_gguf_repack_q4_0',
  'mlx_node_gguf_repack_q5_1',
  'mlx_node_gguf_repack_q8_0_bias',
  'mlx_node_gguf_repack_nvfp4',
] as const;

/**
 * Segmented SDPA (metal/mlx_segmented_sdpa.cpp), mixed BF16 x F32-sidecar affine
 * `qmv_wide` (metal/mlx_affine_mixed_qmm.cpp) and GGUF repack (metal/mlx_gguf_repack_metal.cpp)
 * kernels, also loaded from paged_attn.metallib with no JIT fallback: every one
 * the dispatchers can request.
 */
export const BRIDGE_KERNEL_MARKERS = [
  'mlx_node_sdpa_segmented_bf16_256',
  'mlx_node_sdpa_segmented_2pass_1_bf16_256',
  'mlx_node_sdpa_segmented_verify_2pass_1_bf16_256',
  'mlx_node_affine_qmv_wide_mixed_q8g32_nv2',
  'mlx_node_affine_qmv_wide_mixed_q8g32_nv3',
  'mlx_node_affine_qmv_wide_mixed_q8g32_nv4',
  'mlx_node_affine_qmv_wide_mixed_q8g32_nv5',
  'mlx_node_affine_qmv_wide_mixed_q8g32_nv6',
  'mlx_node_affine_qmv_wide_mixed_q8g32_nv7',
  'mlx_node_affine_qmv_wide_mixed_q8g32_nv8',
  'paged_attention_inkling2_ktm_hs128_ps0',
  'paged_attention_inkling2_ktm_hs128_ps512_sw2',
  'paged_attention_inkling2_bf16_hs128_bs16_ps0',
  'paged_attention_inkling2_bf16_hs128_bs32_ps0',
  'paged_attention_inkling2_bf16_hs128_bs16_ps512_sw2',
  'paged_attention_inkling2_bf16_hs128_bs32_ps512_sw2',
  'paged_attention_inkling2_v2_reduce_hs128_ps512_sw2',
  'inkling2_paged_prefill_q8_split_g3_d128_ktm',
  'inkling2_paged_prefill_q8q_split_g3_d128_ktm',
  'inkling2_paged_prefill_q8_split_g3_d128_ktm_swa',
  'inkling2_paged_prefill_q8q_split_g3_d128_ktm_swa',
  'inkling2_paged_prefill_bf16_split_g3_d128',
  'inkling2_paged_prefill_reduce_g3_d128',
  'inkling2_paged_prefill_q8_split_g3_d128_ktm_r16_swa',
  'inkling2_paged_prefill_q8q_split_g3_d128_ktm_r16_swa',
  'inkling2_paged_prefill_q8_direct_g3_d128_ktm_r21',
  'inkling2_paged_prefill_q8q_direct_g3_d128_ktm_r21',
  'inkling2_paged_prefill_q8_direct_g3_d128_ktm_r21_swa',
  'inkling2_paged_prefill_q8q_direct_g3_d128_ktm_r21_swa',
  'inkling2_gate_sink_bf16',
  'inkling2_gate_sink_f32',
  'inkling2_situ_bf16',
  'inkling2_situ_f32',
  'inkling2_loop_blend_rms_norm_bf16',
  'inkling2_loop_blend_rms_norm_f32',
  'inkling2_sconv_k4_bf16',
  'inkling2_sconv_k4_f32',
  'inkling2_qr_clip_bf16',
  'inkling2_qr_clip_f32',
  'inkling2_sconv_k4_kv_prep_bf16',
  'inkling2_sconv_k4_kv_prep_f32',
  'inkling2_sconv_k4_kv_prep_paged_bf16',
  'inkling2_commit_short_conv_tapes_bf16',
  'inkling2_block_attn_res_bf16_v2',
  'inkling2_block_attn_res_f32_v2',
  'inkling2_pair_rms_norm_f32',
  'inkling2_pair_rms_norm_bf16',
  'inkling2_sconv_k4_ragged_bf16',
  'inkling2_sconv_k4_ragged_f32',
  'inkling2_sconv_k4_ragged_block_attn_res_bf16',
  'inkling2_sconv_k4_ragged_block_attn_res_f32',
  'inkling2_moe_router_proj_f32',
  'inkling2_loop_ctrl_down_f32_v2',
  'inkling2_loop_ctrl_up_blend_f32',
  'inkling2_loop_ctrl_up_blend_norm_bf16',
  'inkling2_loop_ctrl_up_blend_norm_f32',
  'inkling2_loop_ctrl_up_blend_norm_split3_bf16',
  'inkling2_loop_ctrl_up_blend_norm_split3_f32',
  'inkling2_rms_norm_from_sq_bf16',
  'inkling2_rms_norm_from_sq_f32',
  'inkling2_moe_route_f32',
  'inkling2_moe_combine_bf16',
  'inkling2_moe_combine_f32',
  'inkling2_lm_head_softcap_f32',
  'inkling2_lm_head_softcap_argmax_stage1',
  'inkling2_lm_head_softcap_argmax_stage2',
  'inkling2_markov_gate_bf16',
  'inkling2_markov_fold_softcap_f32',
  'inkling2_markov_fold_softcap_argmax_stage1',
  'inkling2_bf16_linear_m1',
  'inkling2_bf16_linear_nax_m8',
  'inkling2_bf16_linear_batched',
  'inkling2_bf16_linear_simd',
  'inkling2_bf16_lm_head_softcap_argmax_p1',
  'inkling2_bf16_lm_head_softcap_argmax_simd_stage1',
  'inkling2_lm_head_q8_softcap_argmax_stage1',
  'inkling2_lm_head_q8_bf16',
  'inkling2_q8_sym_matmul_bf16',
  'inkling2_q8_sym_matmul_nax_m8_bf16',
  'inkling2_q8_sym_matmul_nax_m8_n32_bf16',
  'inkling2_q8_sym_matmul_nax_bf16',
  'inkling2_lm_head_q8_nax_softcap_argmax_p1',
  'inkling2_moe_m1_gate_up_situ_nvfp4',
  'inkling2_moe_m1_gate_up_situ_q8',
  'inkling2_moe_m1_gate_up_situ_mxfp8',
  'inkling2_moe_m1_gate_up_situ_q5k',
  'inkling2_moe_m1_down_combine_nvfp4',
  'inkling2_moe_m1_down_combine_sconv_nvfp4',
  'inkling2_moe_m1_down_combine_q8',
  'inkling2_moe_m1_down_combine_sconv_q8',
  'inkling2_moe_m1_down_combine_mxfp8',
  'inkling2_moe_m1_down_combine_sconv_mxfp8',
  'inkling2_moe_router_proj_f32_v2',
  'inkling2_moe_group',
  'inkling2_moe_route_group_small',
  'inkling2_moe_gather',
  'inkling2_moe_simd_gate_up_situ_nvfp4',
  'inkling2_moe_simd_gate_up_situ_q8',
  'inkling2_moe_simd_gate_up_situ_mxfp8',
  'inkling2_moe_simd_gate_up_situ_q5k',
  'inkling2_moe_simd_down_nvfp4',
  'inkling2_moe_simd_down_q8',
  'inkling2_moe_simd_down_mxfp8',
  'inkling2_moe_gate_up_situ_nax_nvfp4_8',
  'inkling2_moe_gate_up_situ_nax_nvfp4_32',
  'inkling2_moe_gate_up_situ_nax_q8_8',
  'inkling2_moe_gate_up_situ_nax_q8_32',
  'inkling2_moe_gate_up_situ_nax_sym_q8_32',
  'inkling2_moe_down_nax_nvfp4_8',
  'inkling2_moe_down_nax_nvfp4_32',
  'inkling2_moe_down_nax_q8_8',
  'inkling2_moe_down_nax_q8_32',
  'inkling2_moe_down_nax_sym_q8_32',
  'inkling2_moe_unified_nax_gate_up_situ_nvfp4_m16',
  'inkling2_moe_unified_nax_down_nvfp4_m16',
  'inkling2_moe_unified_nax_gate_up_situ_q8_m16',
  'inkling2_moe_unified_nax_down_q8_m16',
  'inkling2_moe_grouped_combine_bf16',
  'inkling2_moe_grouped_combine_sconv_bf16',
  'qwen4_ple_gate_bf16',
  'qwen4_ple_gate_conv_tree_strided_bf16',
  'qwen4_gdn_prefill_scan',
  'qwen4_sparse_attn_q8_split_kv2_g12_d256',
  'qwen4_qsa_qkv_prep_and_store_indexed',
  'qwen4_block_indexer_q_prep',
  'qwen4_block_indexer_k_pool_store',
  'qwen4_q8_prefill_int8_nax_bf16',
  'qwen4_repack_q8_to_tiled64',
  'qwen4_tiled64_q8_col_m1_bf16',
  'qwen4_tiled64_q8_mat_nax_bf16_m16',
  'qwen4_tiled64_q8_prefill_int8_nax_bf16',
  'qwen4_prefill_moe_route_group',
  'qwen4_prefill_moe_gu_nax_q4k',
  'qwen4_prefill_moe_dn_nax_a5',
  'qwen4_moe_nax_gu_q4k_m8k2',
  'qwen4_moe_nax_gu_q4k_m16_unified',
  'qwen4_moe_plan_m16_v2',
  'qwen4_moe_col_dn_q6k_v2_unified',
  'qwen4_q8_sym_nax_m8',
  'qwen4_q8_sym_nax_m24',
  'qwen4_paged_indexer_select_radix11',
  'qwen4_inject_norm_bf16',
  'qwen4_hc_down_act_q8_splitk_simd',
  'qwen4_hc_down_inject_rowmajor',
  'qwen4_hc_down_inject_tiled64',
  'qwen4_hc_inject_scale_bf16',
  'qwen4_gdn_ab_proj_f32',
  'qwen4_moe_router_proj_f32',
  'qwen4_moe_router_proj_f32_m24',
  'qwen4_stream_mean_bf16',
  'qwen4_lm_head_q8_argmax_stage1_simd',
  'qwen4_paged_qsa_attn_splitk_h2_q8',
  'qwen4_paged_qsa_attn_splitk_h2_q8_gated',
  'qwen4_paged_qsa_attn_reduce_gated',
  'qwen4_gdn_decode_batch',
  'qwen4_gdn_verify_tree_deferred',
  ...GGUF_REPACK_KERNEL_MARKERS,
] as const;

/** The K-quant NAX kernels. */
export const KQUANT_NAX_KERNEL_MARKERS = [
  'q4k_qmm_t_nax_bfloat16_t_gs_32_b_4_bm64_bn64_bk64_wm2_wn2_alN_true_batch_0',
  'q6k_qmm_t_nax_float_gs_16_b_6_bm64_bn64_bk64_wm2_wn2_alN_false_batch_1',
  'q4k_qmm_matrix_nax_t64_m8_bf16',
  'q4k_qmm_matrix_nax_t64_u_m8_bf16',
  'q4k_qmm_matrix_nax_t64_u_m8_swiglu_bf16',
  'q4k_qmm_matrix_nax_t64_u_col_m1_swiglu_bf16',
  'a4g64_qmm_matrix_nax_t64_m8_bf16',
  'a4g64_qmm_matrix_nax_t64_col_m1_bf16',
  'q4k_qmm_matrix_nax_t64_u_m16_argmax_p1',
  'q4k_qmm_matrix_nax_t64_u_argmax_p2',
  'q4k_qmm_t_nax_t64_i8_swiglu_i8out_bf16',
  'q4k_qmm_t_nax_t64_i8_u_swiglu_i8out_bf16',
] as const;

/**
 * Kernel names present in every healthy mlx.metallib from the vendored MLX
 * pin (d6e2c1c68). `sdpa_blocked_scale_copy` and `seq_gated_delta` are absent
 * from 053e43fe, `sdpa_split_reduce` (upstream #4723) is absent from 76276123a,
 * and `gemv_wide_float32_nv2_kl16`, `sdpa_vjp_reduce_add_float_float16_t`, and
 * the `_hgs_0` `affine_qmv_wide` symbol are absent from the previous pin
 * (58072fb83), so a stale metallib from any prior pin fails here.
 */
export const BASE_KERNEL_MARKERS = [
  'steel_attention',
  'sdpa_vector',
  'sdpa_blocked_scale_copy',
  'seq_gated_delta',
  'sdpa_split_reduce',
  'gemv_wide_float32_nv2_kl16',
  'sdpa_vjp_reduce_add_float_float16_t',
  'affine_qmv_wide_bfloat16_t_gs_64_b_4_hgs_0_nv_2_kl_8_batch_0',
] as const;

/**
 * NAX gen-17 kernel names of the current MLX pin (d6e2c1c68). Their absence
 * means a stale or NAX-less metallib was selected; `steel_attention_dsplit` is
 * absent from 053e43fe, `steel_gemm_thin_nax` (upstream #4654) from e091d6784,
 * `affine_qmv_nax` (upstream #4781) / `affine_qmm_t_int_nax` (upstream #4802)
 * from 76276123a, and `nvfp4_qmv_nax_bfloat16_t_gs_16_b_4_hgs_1_wk_8_bn_32`
 * from the previous pin (58072fb83).
 */
export const NAX_KERNEL_MARKERS = [
  'affine_qmv_wide',
  'steel_gemm_segmented_nax',
  'steel_attention_dsplit',
  'steel_gemm_thin_nax',
  'affine_qmv_nax',
  'affine_qmm_t_int_nax',
  'nvfp4_qmv_nax_bfloat16_t_gs_16_b_4_hgs_1_wk_8_bn_32',
] as const;

export function hostAppleTriple(arch: string = process.arch): string {
  return arch === 'arm64' ? 'aarch64-apple-darwin' : 'x86_64-apple-darwin';
}

/**
 * Cargo target-dir resolution for the fallback scan, mirroring cargo's own
 * precedence: `--target-dir` flag > `CARGO_TARGET_DIR` env >
 * `CARGO_BUILD_TARGET_DIR` env (the `build.target-dir` config form) > the
 * repo default. Empty env values behave like unset, matching cargo.
 */
export function resolveTargetRoot(opts: {
  /** `--target-dir` as parsed by the napi CLI (its flag is forwarded to cargo). */
  targetDir: string | undefined;
  env: Record<string, string | undefined>;
  defaultRoot: string;
}): string {
  const nonEmpty = (v: string | undefined): string | undefined => (v !== undefined && v !== '' ? v : undefined);
  return (
    nonEmpty(opts.targetDir) ??
    nonEmpty(opts.env['CARGO_TARGET_DIR']) ??
    nonEmpty(opts.env['CARGO_BUILD_TARGET_DIR']) ??
    opts.defaultRoot
  );
}

/** The exact mlx-sys build a native addon linked against, read from the addon itself. */
export interface MetallibBinding {
  /**
   * 'source': MLX was cmake-built by mlx-sys; `bakedPath` is the kernels
   * build-tree file. 'prebuilt': mlx-sys linked a downloaded MLX; `bakedPath`
   * is `<OUT_DIR>/lib/mlx.metallib`, the link/copy build.rs made of the
   * unpacked artifact (there is no second copy, so `installCopyPath` equals it).
   */
  kind: 'source' | 'prebuilt';
  /**
   * The mlx.metallib the addon's MLX was built with (path normalized). For
   * 'source' this is the METAL_PATH origin file and `installCopyPath` its
   * cmake-install duplicate.
   */
  bakedPath: string;
  /** `.../mlx-sys-<hash>/out` (`.../mlx-sys/<hash>/out` from cargo 1.100) — OUT_DIR of the bound mlx-sys build (origin of paged_attn.metallib). */
  outDir: string;
  /** `.../out/[mlx-cmake/]lib` — install dir holding both metallibs. */
  libDir: string;
  /** CMake install copy of `bakedPath`; same file as `bakedPath` for 'prebuilt'. */
  installCopyPath: string;
  /** `mlx-prebuilt-<mlx sha12>-<build key8>` for 'prebuilt'. */
  prebuiltTag?: string;
}

function isLowerHex(text: string): boolean {
  if (text.length === 0) return false;
  for (const ch of text) {
    if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return false;
  }
  return true;
}

/**
 * An absolute mlx-sys build-script OUT_DIR: `.../mlx-sys-<hash>/out` before
 * cargo 1.100, `.../mlx-sys/<hash>/out` from cargo 1.100 (its new build-dir
 * layout). Both stay valid: the workspace MSRV predates 1.100.
 */
function isMlxSysOutDir(dir: string): boolean {
  if (!dir.startsWith('/')) return false;
  const segments = dir.split('/');
  const n = segments.length;
  if (n < 4 || segments[n - 1] !== 'out') return false;
  const unit = segments[n - 2]!;
  if (unit.startsWith('mlx-sys-')) return isLowerHex(unit.slice('mlx-sys-'.length));
  return n >= 5 && segments[n - 3] === 'mlx-sys' && isLowerHex(unit);
}

function stripSuffix(text: string, suffix: string): string | undefined {
  return text.endsWith(suffix) ? text.slice(0, text.length - suffix.length) : undefined;
}

/**
 * MLX compiles `device.cpp` with `-DMETAL_PATH="<kernels build dir>/mlx.metallib"`
 * (see `mlx/backend/metal/CMakeLists.txt`), so every Metal-enabled addon carries
 * the absolute path of the kernels dir it linked against:
 * `<OUT_DIR>[/mlx-cmake]/build/mlx/backend/metal/kernels/mlx.metallib`. The
 * `kernels//` double slash comes from CMake joining a dir that already ends in
 * `/`; accept both forms.
 */
function parseSourceMetalPath(path: string): { outDir: string; cmakeChild: boolean } | undefined {
  let rest = stripSuffix(path, '/mlx.metallib');
  if (rest === undefined) return undefined;
  rest = stripSuffix(rest, '/') ?? rest;
  rest = stripSuffix(rest, '/build/mlx/backend/metal/kernels');
  if (rest === undefined) return undefined;
  if (isMlxSysOutDir(rest)) return { outDir: rest, cmakeChild: false };
  const outDir = stripSuffix(rest, '/mlx-cmake');
  return outDir !== undefined && isMlxSysOutDir(outDir) ? { outDir, cmakeChild: true } : undefined;
}

/**
 * METAL_PATH of a prebuilt libmlx.a: build.rs (`MLX_PREBUILT_EXPORT`) sets
 * `MLX_METAL_PATH` to `<producer OUT_DIR>/mlx-prebuilt/<release_tag>/kernels`
 * (it must be a real dir on the producer, MLX writes the metallib there), so
 * only the tail is meaningful; the prefix is the producer's machine.
 */
const PREBUILT_METAL_PATH_RE =
  /^(?:\/.*)?\/mlx-prebuilt\/(mlx-prebuilt-[0-9a-f]{12}-[0-9a-f]{8})\/kernels\/{1,2}mlx\.metallib$/;

/**
 * `MLX_NODE_PAGED_ATTN_METALLIB` baked by build.rs into the bridge
 * (metal/mlx_paged_dispatch.cpp): `<OUT_DIR>/paged_attn.metallib`, which names the
 * mlx-sys build even when the METAL_PATH is a prebuilt sentinel.
 */
function parsePagedOrigin(path: string): string | undefined {
  const outDir = stripSuffix(path, '/paged_attn.metallib');
  return outDir !== undefined && isMlxSysOutDir(outDir) ? outDir : undefined;
}

/** Longest plausible baked path; bounds the NUL-terminated-string expansion. */
const MAX_BAKED_PATH_BYTES = 4096;

/** Every NUL-terminated C string in `binary` containing `needle`, deduplicated. */
function bakedStringsContaining(binary: Buffer, needle: string): string[] {
  const bytes = Buffer.from(needle);
  const found = new Set<string>();
  let at = binary.indexOf(bytes);
  while (at !== -1) {
    // Expand the hit to its enclosing NUL-terminated C string (bounded: a
    // hit inside non-string data must not walk megabytes backwards).
    let start = at;
    const startFloor = Math.max(0, at - MAX_BAKED_PATH_BYTES);
    while (start > startFloor && binary[start - 1] !== 0) start--;
    let end = at + bytes.length;
    const endCap = Math.min(binary.length, end + MAX_BAKED_PATH_BYTES);
    while (end < endCap && binary[end] !== 0) end++;
    found.add(binary.subarray(start, end).toString('utf-8'));
    at = binary.indexOf(bytes, at + bytes.length);
  }
  return [...found];
}

/**
 * Extract the baked MLX binding from an addon binary. Returns undefined when
 * the binary carries no baked METAL_PATH (Metal not built in); throws when it
 * carries more than one distinct path — that would mean two different MLX
 * builds were linked and no single metallib can be authoritative — or when a
 * prebuilt sentinel comes without the bridge's paged_attn.metallib origin
 * (the only pointer to the mlx-sys OUT_DIR in that mode).
 *
 */
export function extractBakedMetallibBinding(addonBinary: Buffer): MetallibBinding | undefined {
  const metalPaths = bakedStringsContaining(addonBinary, 'mlx.metallib').filter(
    (s) => parseSourceMetalPath(s) !== undefined || PREBUILT_METAL_PATH_RE.test(s),
  );
  if (metalPaths.length === 0) return undefined;
  if (metalPaths.length > 1) {
    throw new Error(
      `[build.ts metallib gate] the addon bakes ${metalPaths.length} distinct METAL_PATH strings — ` +
        `cannot bind a single metallib to it:\n` +
        metalPaths.map((p) => `  ${p}`).join('\n'),
    );
  }
  const pagedOrigins = bakedStringsContaining(addonBinary, 'paged_attn.metallib')
    .map(parsePagedOrigin)
    .filter((s): s is string => s !== undefined);
  if (pagedOrigins.length > 1) {
    throw new Error(
      `[build.ts metallib gate] the addon bakes ${pagedOrigins.length} distinct paged_attn.metallib ` +
        `origins — cannot bind a single mlx-sys build to it:\n` +
        pagedOrigins.map((p) => `  ${p}`).join('\n'),
    );
  }
  const pagedOutDir = pagedOrigins[0];
  const metalPath = metalPaths[0]!;

  const sourceMatch = parseSourceMetalPath(metalPath);
  if (sourceMatch) {
    const outDir = sourceMatch.outDir;
    if (pagedOutDir !== undefined && pagedOutDir !== outDir) {
      throw new Error(
        `[build.ts metallib gate] the addon's METAL_PATH names the mlx-sys build ${outDir} but its ` +
          `paged_attn.metallib origin names ${pagedOutDir} — two different mlx-sys builds were linked.`,
      );
    }
    const libDir = join(outDir, sourceMatch.cmakeChild ? 'mlx-cmake' : '', 'lib');
    return {
      kind: 'source',
      // normalize() collapses the `kernels//mlx.metallib` double slash
      bakedPath: normalize(metalPath),
      outDir,
      libDir,
      installCopyPath: join(libDir, 'mlx.metallib'),
    };
  }

  const releaseTag = PREBUILT_METAL_PATH_RE.exec(metalPath)![1]!;
  if (pagedOutDir === undefined) {
    throw new Error(
      `[build.ts metallib gate] the addon links prebuilt MLX ${releaseTag} (METAL_PATH ${metalPath}) ` +
        `but bakes no paged_attn.metallib origin (MLX_NODE_PAGED_ATTN_METALLIB) in an mlx-sys OUT_DIR ` +
        `(.../build/mlx-sys-<hash>/out, or .../build/mlx-sys/<hash>/out from cargo 1.100), so the ` +
        `mlx-sys build that produced it cannot be identified. Re-run the native build.`,
    );
  }
  const libDir = join(pagedOutDir, 'lib');
  const metallibPath = join(libDir, 'mlx.metallib');
  return {
    kind: 'prebuilt',
    bakedPath: metallibPath,
    outDir: pagedOutDir,
    libDir,
    installCopyPath: metallibPath,
    prebuiltTag: releaseTag,
  };
}

export interface SelectedMetallib {
  /** `.../mlx-sys-<hash>/out` of the selected build. */
  outDir: string;
  libDir: string;
  metallibPath: string;
  /**
   * 'baked' = authoritative binding from the addon binary (MLX built by this
   * mlx-sys run); 'prebuilt' = authoritative binding to a downloaded MLX
   * release; 'scan' = heuristic fallback.
   */
  source: 'baked' | 'prebuilt' | 'scan';
}

/**
 * Only ENOENT/ENOTDIR mean "the artifact is not there". Anything else
 * (EACCES, EPERM, EISDIR, EIO, ...) means the artifact may well exist but
 * cannot be inspected — treating that as absence would silently skip the
 * byte-identity comparison (or, in the fallback scan, skip the current
 * candidate and select an older one). Every fs probe in this module routes
 * through this policy: absence continues, everything else fails loudly.
 */
function isAbsenceError(err: unknown): boolean {
  const code = (err as NodeJS.ErrnoException | null)?.code;
  return code === 'ENOENT' || code === 'ENOTDIR';
}

function statIfExists(path: string): Stats | undefined {
  try {
    return statSync(path);
  } catch (err) {
    if (isAbsenceError(err)) return undefined;
    throw new Error(`[build.ts metallib gate] cannot stat ${path}: ${(err as Error).message}`);
  }
}

function statSize(path: string): number | undefined {
  return statIfExists(path)?.size;
}

/**
 * Pick the metallib to ship with a freshly built addon. The baked METAL_PATH
 * inside the addon is authoritative: ship exactly the file the addon
 * references. Its `out/lib` cmake-install copy is accepted only when the
 * baked file is gone (e.g. a pruned build tree) — and when BOTH exist they
 * must be byte-identical, otherwise the install copy is stale and the build
 * fails loudly. The mtime-ranked directory scan runs only when the addon
 * carries no baked path at all; a bound build with no metallib left throws
 * instead of falling back — shipping a different build's metallib is exactly
 * the pairing hazard this exists to prevent.
 */
export function selectMetallib(opts: {
  addonBinary: Buffer;
  addonPath: string;
  targetRoot: string;
  triple: string;
  profile: string;
  /**
   * Publish/release mode (set from `MLX_METALLIB_STRICT` in CI). A
   * Metal-enabled darwin addon always bakes its METAL_PATH, so a missing
   * binding on a publish build means Metal was disabled or the addon is
   * broken — fail closed instead of scanning possibly-stale mlx-sys-* dirs
   * for a metallib that may not be this addon's kernels. Local dev leaves it
   * off and keeps the lenient scan.
   */
  strict?: boolean;
  warn?: (msg: string) => void;
}): SelectedMetallib {
  const warn = opts.warn ?? (() => {});
  const binding = extractBakedMetallibBinding(opts.addonBinary);
  if (binding?.kind === 'prebuilt') {
    // One file only: build.rs's link/copy of the release artifact next to
    // paged_attn.metallib in the mlx-sys OUT_DIR.
    if (statSize(binding.bakedPath) === undefined) {
      throw new Error(
        `[build.ts metallib gate] ${opts.addonPath} links prebuilt MLX ${binding.prebuiltTag} ` +
          `(mlx-sys build ${binding.outDir}), but ${binding.bakedPath} does not exist. That build ` +
          `dir was deleted or moved after linking; re-run the native build.`,
      );
    }
    return { outDir: binding.outDir, libDir: binding.libDir, metallibPath: binding.bakedPath, source: 'prebuilt' };
  }
  if (binding) {
    const bakedSize = statSize(binding.bakedPath);
    const installSize = statSize(binding.installCopyPath);
    if (bakedSize === undefined && installSize === undefined) {
      throw new Error(
        `[build.ts metallib gate] ${opts.addonPath} was linked against the mlx-sys build at ` +
          `${binding.outDir} (baked METAL_PATH: ${binding.bakedPath}), but neither that file nor ` +
          `its install copy ${binding.installCopyPath} exists. That build dir was deleted or ` +
          `moved after linking; re-run the native build so the addon and metallib come out of ` +
          `the same mlx-sys build.`,
      );
    }
    const selected = (metallibPath: string): SelectedMetallib => ({
      outDir: binding.outDir,
      libDir: binding.libDir,
      metallibPath,
      source: 'baked',
    });
    if (bakedSize !== undefined && installSize !== undefined) {
      const identical =
        bakedSize === installSize && readFileSync(binding.bakedPath).equals(readFileSync(binding.installCopyPath));
      if (!identical) {
        throw new Error(
          `[build.ts metallib gate] ${binding.bakedPath} (the file the addon references) and its ` +
            `install copy ${binding.installCopyPath} are not byte-identical — the install copy is ` +
            `stale or partially restored. Re-run the native build; if it persists, remove ` +
            `${binding.outDir} to force a clean MLX kernel build.`,
        );
      }
      return selected(binding.bakedPath);
    }
    if (bakedSize !== undefined) {
      warn(
        `${binding.installCopyPath} is missing; shipping the baked build-tree file ` + `${binding.bakedPath} directly.`,
      );
      return selected(binding.bakedPath);
    }
    warn(
      `${binding.bakedPath} is missing (build tree pruned?); shipping its cmake-install copy ` +
        `${binding.installCopyPath} from the same bound build dir.`,
    );
    return selected(binding.installCopyPath);
  }
  if (opts.strict) {
    throw new Error(
      `[build.ts metallib gate] no baked METAL_PATH in ${opts.addonPath} while MLX_METALLIB_STRICT ` +
        `is set (publish/release build). A Metal-enabled darwin addon always bakes the METAL_PATH ` +
        `of the mlx-sys build it linked against; its absence means Metal was disabled for this ` +
        `build (MLX_DISABLE_METAL) or the addon is broken. Refusing to scan stale mlx-sys-* dirs — ` +
        `a same-pin metallib from an unrelated build passes the size/marker gates yet may not be ` +
        `the kernels this addon links. Build with Metal enabled (never set MLX_DISABLE_METAL for a ` +
        `published artifact), or skip metallib packaging for a CPU-only build.`,
    );
  }
  warn(
    `No baked METAL_PATH found in ${opts.addonPath}; falling back to scanning ` +
      `${opts.targetRoot} for the most recent mlx-sys build.`,
  );
  const candidates = collectMetallibCandidates(opts.targetRoot, opts.triple, opts.profile);
  if (candidates.length === 0) {
    throw new Error(
      `mlx.metallib not found under ${join(opts.targetRoot, opts.triple, opts.profile, 'build')}/mlx-sys{-*,/*}/out/lib/ ` +
        `(nor the plain ${join(opts.targetRoot, opts.profile, 'build')} layout).`,
    );
  }
  const picked = candidates[0]!;
  if (candidates.length > 1) {
    warn(
      `Multiple mlx-sys metallib dirs found; using the most recently built one:\n` +
        candidates
          .map(
            (c, i) =>
              `  ${i === 0 ? '->' : '  '} ${c.metallibPath} (${c.size} bytes, ${new Date(c.rankMtimeMs).toISOString()})`,
          )
          .join('\n'),
    );
  }
  return { outDir: picked.outDir, libDir: picked.libDir, metallibPath: picked.metallibPath, source: 'scan' };
}

export interface SelectedPagedMetallib {
  path: string;
  contents: Buffer;
}

function readIfExists(path: string): Buffer | undefined {
  try {
    return readFileSync(path);
  } catch (err) {
    if (isAbsenceError(err)) return undefined;
    throw new Error(`[build.ts metallib gate] cannot read ${path}: ${(err as Error).message}`);
  }
}

/**
 * Resolve paged_attn.metallib inside the selected mlx-sys build dir, under
 * the same contract as the mlx.metallib binding: build.rs writes the origin
 * to the OUT_DIR root and copies it into `out/lib`, so when BOTH exist they
 * must be byte-identical (a mismatch means one of them is stale or
 * truncated — fail loudly, never silently prefer either); a single
 * surviving copy ships with a warning; neither existing throws.
 */
export function selectPagedMetallib(opts: {
  outDir: string;
  libDir: string;
  warn?: (msg: string) => void;
}): SelectedPagedMetallib {
  const warn = opts.warn ?? (() => {});
  const originPath = join(opts.outDir, 'paged_attn.metallib');
  const installCopyPath = join(opts.libDir, 'paged_attn.metallib');
  const origin = readIfExists(originPath);
  const installCopy = readIfExists(installCopyPath);
  if (origin === undefined && installCopy === undefined) {
    throw new Error(
      `paged_attn.metallib not found at ${originPath} nor at ${installCopyPath}. The paged-attention ` +
        `compile path (mlx_paged_dispatch.cpp) loads this metallib via dladdr ` +
        `at runtime; without it, the addon throws on first paged-attention use. ` +
        `Check that mlx-sys/build.rs ran compile_paged_attn_metallib successfully.`,
    );
  }
  if (origin !== undefined && installCopy !== undefined) {
    if (!origin.equals(installCopy)) {
      throw new Error(
        `[build.ts metallib gate] ${originPath} (the file build.rs produced) and its install copy ` +
          `${installCopyPath} are not byte-identical — one of them is stale or truncated. Re-run ` +
          `the native build; if it persists, remove ${opts.outDir} to force a clean build.`,
      );
    }
    return { path: originPath, contents: origin };
  }
  if (origin !== undefined) {
    warn(`${installCopyPath} is missing; shipping the build.rs origin ${originPath} directly.`);
    return { path: originPath, contents: origin };
  }
  warn(`${originPath} is missing; shipping its install copy ${installCopyPath} from the same build dir.`);
  return { path: installCopyPath, contents: installCopy! };
}

/**
 * Hard gate before paged_attn.metallib is copied anywhere, mirroring
 * `assertMetallibIntegrity`: a truncated file (size floor and
 * {@link assertMetallibComplete}), a non-metallib container or a
 * library without the K-quant kernels (NAX included) or the segmented SDPA /
 * mixed-affine kernels must fail the build loudly.
 */
export function assertPagedMetallibIntegrity(metallib: Buffer, opts: { path: string; minBytes?: number }): void {
  const minBytes = opts.minBytes ?? MIN_PAGED_METALLIB_BYTES;
  if (metallib.byteLength < minBytes) {
    throw new Error(
      `[build.ts metallib gate] ${opts.path} is ${metallib.byteLength} bytes, below the ` +
        `${minBytes}-byte floor of a healthy paged_attn.metallib (a healthy build is ` +
        `~31.9 MB) — the file is truncated or the build was interrupted. Re-run ` +
        `the native build; if it persists, remove the containing mlx-sys-*/out dir.`,
    );
  }
  if (metallib.toString('latin1', 0, 4) !== 'MTLB') {
    throw new Error(
      `[build.ts metallib gate] ${opts.path} does not start with the MTLB container magic — ` +
        `this is not a Metal library. Re-run the native build; if it persists, remove the ` +
        `containing mlx-sys-*/out dir.`,
    );
  }
  assertMetallibComplete(metallib, opts.path);
  const missing = [...KQUANT_KERNEL_MARKERS, ...KQUANT_NAX_KERNEL_MARKERS].filter(
    // Match exact NUL-delimited MTLB symbol names so versioned suffixes (e.g.
    // `_f32` split-K) or prefix collisions cannot be satisfied by substrings.
    (name) => !metallib.includes(`\0${name}\0`, 'latin1'),
  );
  if (missing.length > 0) {
    throw new Error(
      `[build.ts metallib gate] ${opts.path} is missing K-quant kernel(s) ${missing.join(', ')} — ` +
        `mlx_kquant_metal.cpp loads them from this library and has no JIT fallback. It was built ` +
        `by an older mlx-sys/build.rs. Re-run the native build; if it persists, remove the ` +
        `containing mlx-sys-*/out dir.`,
    );
  }
  const missingBridge = BRIDGE_KERNEL_MARKERS.filter(
    // Bridge symbols can be prefixes of longer kernel names (e.g.
    // `inkling2_moe_group` prefixes `inkling2_moe_grouped_combine_bf16`, and
    // base GGUF repack names prefix their `_t64` variants), so bare substring
    // checks hide a missing kernel. Metal function names in MTLB are exact
    // NUL-delimited strings.
    (name) => !metallib.includes(`\0${name}\0`, 'latin1'),
  );
  if (missingBridge.length > 0) {
    throw new Error(
      `[build.ts metallib gate] ${opts.path} is missing segmented SDPA / mixed-affine kernel(s) or ` +
        `GGUF repack kernel(s) ${missingBridge.join(', ')} — mlx_segmented_sdpa.cpp, ` +
        `mlx_affine_mixed_qmm.cpp and mlx_gguf_repack.cpp load ` +
        `them from this library and have no JIT fallback. It was built by an older ` +
        `mlx-sys/build.rs. Re-run the native build; if it persists, remove the containing ` +
        `mlx-sys-*/out dir.`,
    );
  }
}

/**
 * Function-name prefixes that only MLX's NAX kernel files instantiate
 * (`steel_gemm_fused_nax.metal`, `quantized_nax.metal`,
 * `steel_attention_nax.metal`). MLX compiles those files only under its NAX
 * condition, and no other MLX kernel file mentions `nax`.
 */
export const MLX_NAX_ONLY_MARKERS = [
  'steel_gemm_fused_nax_',
  'affine_qmm_t_nax_',
  'steel_attention_dsplit_',
  'affine_qmv_nax_',
  'affine_qmv_nax_bfloat16_t_gs_64_b_4_hgs_0_wk_8_bn_32',
] as const;

/**
 * A built mlx.metallib must carry MLX's NAX kernels: with the 26.2 deployment
 * floor every macOS Metal build compiles them, so their absence means MLX fell
 * back to MLX_METAL_NO_NAX (a deployment target or SDK below 26.2) and the
 * library would run without them on M5-class GPUs.
 */
export function assertMlxMetallibCarriesNax(metallib: Buffer, path: string): void {
  const fail = (why: string) =>
    new Error(
      `[metallib gate] ${path} ${why}. Re-run the native build; if it persists, remove the ` +
        `containing mlx-sys-*/out dir.`,
    );
  if (metallib.toString('latin1', 0, 4) !== 'MTLB') {
    throw fail('does not start with the MTLB container magic');
  }
  const missingBase = BASE_KERNEL_MARKERS.filter((name) => !metallib.includes(name));
  if (missingBase.length > 0) {
    throw fail(`is missing the base MLX kernel(s) ${missingBase.join(', ')}`);
  }
  const missingNax = MLX_NAX_ONLY_MARKERS.filter((name) => !metallib.includes(name));
  if (missingNax.length === MLX_NAX_ONLY_MARKERS.length) {
    throw fail(
      `has no NAX kernels (${MLX_NAX_ONLY_MARKERS.join(', ')}): MLX built it as MLX_METAL_NO_NAX, ` +
        `which happens only below a 26.2 deployment target or macOS SDK`,
    );
  }
  if (missingNax.length > 0) {
    throw fail(`is missing NAX kernel(s) ${missingNax.join(', ')}`);
  }
}

export function profileDirName(opts: { profile?: string | undefined; release?: boolean | undefined }): string {
  return opts.profile ?? (opts.release ? 'release' : 'debug');
}

/** Numeric dotted-version compare: negative if a < b, 0 if equal, positive if a > b. */
export function compareVersions(a: string, b: string): number {
  const pa = a.split('.').map((p) => Number.parseInt(p, 10) || 0);
  const pb = b.split('.').map((p) => Number.parseInt(p, 10) || 0);
  const len = Math.max(pa.length, pb.length);
  for (let i = 0; i < len; i++) {
    const diff = (pa[i] ?? 0) - (pb[i] ?? 0);
    if (diff !== 0) return diff;
  }
  return 0;
}

/**
 * Enumerate mlx-sys metallib output dirs for the build that just ran,
 * newest cargo activity first. The `<triple>` tree is authoritative (napi
 * always builds with `--target`); the plain `<profile>` tree is only used
 * when the triple tree has no candidates at all.
 */
export function collectMetallibCandidates(targetRoot: string, triple: string, profile: string): MetallibCandidate[] {
  const roots = [join(targetRoot, triple, profile, 'build'), join(targetRoot, profile, 'build')];
  for (const buildRoot of roots) {
    let entries: string[];
    try {
      entries = readdirSync(buildRoot);
    } catch (err) {
      // A missing tree just means the build used the other layout; anything
      // else (EACCES, ...) would silently hide the current candidates and
      // let an older readable one win — fail loudly instead.
      if (isAbsenceError(err)) continue;
      throw new Error(`[build.ts metallib gate] cannot list ${buildRoot}: ${(err as Error).message}`);
    }
    // `invoked.timestamp` is rewritten when cargo (re)runs the build
    // script; the metallib/`output` mtimes cover reused cached outputs.
    // Cargo 1.100 moved both into `run/` (`output` became `stdout`).
    const scriptDirs: { outDir: string; probes: string[] }[] = [];
    for (const dir of entries) {
      if (dir.startsWith('mlx-sys-')) {
        const scriptDir = join(buildRoot, dir);
        scriptDirs.push({
          outDir: join(scriptDir, 'out'),
          probes: [join(scriptDir, 'invoked.timestamp'), join(scriptDir, 'output')],
        });
      } else if (dir === 'mlx-sys') {
        const pkgDir = join(buildRoot, dir);
        let units: string[];
        try {
          units = readdirSync(pkgDir);
        } catch (err) {
          if (isAbsenceError(err)) continue;
          throw new Error(`[build.ts metallib gate] cannot list ${pkgDir}: ${(err as Error).message}`);
        }
        for (const unit of units) {
          const unitDir = join(pkgDir, unit);
          scriptDirs.push({
            outDir: join(unitDir, 'out'),
            probes: [join(unitDir, 'run', 'invoked.timestamp'), join(unitDir, 'run', 'stdout')],
          });
        }
      }
    }
    const candidates: MetallibCandidate[] = [];
    for (const { outDir, probes } of scriptDirs) {
      let scriptMtimeMs = 0;
      for (const probe of probes) {
        // Probe files are optional; when absent the mtimes we have rank the
        // dir. Unreadable probes throw — they would corrupt the ranking.
        const probeStat = statIfExists(probe);
        if (probeStat !== undefined) {
          scriptMtimeMs = Math.max(scriptMtimeMs, probeStat.mtimeMs);
        }
      }
      for (const libDir of [join(outDir, 'lib'), join(outDir, 'mlx-cmake', 'lib')]) {
        const metallibPath = join(libDir, 'mlx.metallib');
        // Dirs without a metallib are skipped; an uninspectable one throws
        // (via statIfExists) rather than being mistaken for absent.
        const metallibStat = statIfExists(metallibPath);
        if (metallibStat === undefined) continue;
        candidates.push({
          outDir,
          libDir,
          metallibPath,
          size: metallibStat.size,
          metallibMtimeMs: metallibStat.mtimeMs,
          rankMtimeMs: Math.max(scriptMtimeMs, metallibStat.mtimeMs),
        });
      }
    }
    if (candidates.length > 0) {
      // A reused OUT_DIR can contain both layouts after switching between
      // source and prebuilt builds. Its Cargo timestamps are identical, so
      // use the artifact's own timestamp to order these fallback candidates.
      return candidates.sort((a, b) => b.rankMtimeMs - a.rankMtimeMs || b.metallibMtimeMs - a.metallibMtimeMs);
    }
  }
  return [];
}

/**
 * Hard gate before the metallib is copied anywhere: a truncated file (size
 * floor and {@link assertMetallibComplete}) or a stale-pin kernel inventory
 * must fail the build loudly, not ship to npm.
 */
export function assertMetallibIntegrity(metallib: Buffer, opts: { path: string; minBytes?: number }): void {
  const minBytes = opts.minBytes ?? MIN_METALLIB_BYTES;
  if (metallib.byteLength < minBytes) {
    throw new Error(
      `[build.ts metallib gate] ${opts.path} is ${metallib.byteLength} bytes, below the ` +
        `${minBytes}-byte floor of a healthy mlx.metallib — the file is truncated or the ` +
        `build was interrupted. Re-run the native build; if it persists, remove the ` +
        `containing mlx-sys-*/out dir to force a clean MLX kernel build.`,
    );
  }
  assertMetallibComplete(metallib, opts.path);
  const missing = (markers: readonly string[]) => markers.filter((name) => !metallib.includes(name));
  const missingBase = missing(BASE_KERNEL_MARKERS);
  if (missingBase.length > 0) {
    throw new Error(
      `[build.ts metallib gate] ${opts.path} is missing expected kernel(s) ${missingBase.join(', ')} — ` +
        `this is not a healthy MLX kernel library for the vendored pin.`,
    );
  }
  const missingNax = missing(NAX_KERNEL_MARKERS);
  if (missingNax.length > 0) {
    throw new Error(
      `[build.ts metallib gate] ${opts.path} is missing NAX kernel(s) ${missingNax.join(', ')}. ` +
        `The metallib is stale — most likely from an out-of-date mlx-sys-*/out dir of a previous ` +
        `MLX pin. Re-run the native build; if it persists, remove the stale mlx-sys-* dirs under ` +
        `target/*/release/build/.`,
    );
  }
  assertMlxMetallibCarriesNax(metallib, opts.path);
}

/**
 * Read the min-OS stamp from a metallib's MTLB container header. The floor
 * gate only ENFORCES on a fully recognized layout; any deviation returns
 * undefined so a future container revision degrades to a warn+skip, never a
 * hard failure on a good build. Recognized layout — every field validated
 * against `xcrun metal -mmacosx-version-min=15.0/26.0/26.2` scratch builds
 * plus the shipped artifacts (min-OS cross-checked with
 * `xcrun air-vtool -show`):
 *
 *   offset  0: magic `MTLB`
 *   offset  4: u16 LE platform tag, 0x8001 on all macOS outputs
 *   offset  6: u16 LE container version major, 2 (minor at 8 varies with
 *              the tools — 8 for a 15.0 target, 9 for 26.x — not pinned)
 *   offset 10: u8 library type, 0x00 (executable)
 *   offset 11: u8 target-OS tag, 0x81 (macOS)
 *   offset 12: u16 LE min-OS major, offset 14: u8 min-OS minor,
 *              offset 15: u8 min-OS update/patch
 *              (`0f00 0000` / `1a00 0000` / `1a00 0200` / `1a00 0502`
 *              for 15.0 / 26.0 / 26.2 / 26.5.2)
 *
 * The minor and update are two separate bytes, NOT one u16 minor. Every
 * target used to validate this layout happened to have update == 0, where
 * the two readings coincide; a non-zero update (macOS 26.5.2 -> `0502`)
 * makes the u16 reading report minor 517. Cross-checked against
 * `xcrun air-vtool -show`, which prints PlatformMajor/Minor/Update.
 */
export function parseMetallibMinOs(metallib: Buffer): string | undefined {
  if (!isRecognizedMtlbHeader(metallib, 16)) return undefined;
  const major = metallib.readUInt16LE(12);
  const minor = metallib[14];
  const update = metallib[15];
  // macOS majors run 10 (Yosemite era) through the year-based 26+; anything
  // outside a generous bound means the offset no longer holds a version.
  if (major < 10 || major > 99) return undefined;
  return update === 0 ? `${major}.${minor}` : `${major}.${minor}.${update}`;
}

function isRecognizedMtlbHeader(metallib: Buffer, minBytes: number): boolean {
  return (
    metallib.byteLength >= minBytes &&
    metallib.toString('latin1', 0, 4) === 'MTLB' &&
    metallib.readUInt16LE(4) === 0x8001 &&
    metallib.readUInt16LE(6) === 2 &&
    metallib[10] === 0x00 &&
    metallib[11] === 0x81
  );
}

/**
 * The total file size the MTLB container header declares: u64 LE at offset
 * 16, in the layout {@link parseMetallibMinOs} recognizes. Validated equal to
 * the file size on the shipped mlx.metallib (205,904,480 B) and
 * paged_attn.metallib (31,863,042 B), the previous paged library, and small
 * `xcrun metallib` builds at 15.0 / 26.0 / 26.2 floors. Undefined for any
 * other layout.
 */
export function parseMetallibDeclaredSize(metallib: Buffer): number | undefined {
  if (!isRecognizedMtlbHeader(metallib, 24)) return undefined;
  const size = metallib.readBigUInt64LE(16);
  return size <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(size) : undefined;
}

/**
 * A metallib cut short after its function-name table still has the magic, a
 * size above any floor and every kernel name, and Metal rejects it as a
 * truncated module. The header's declared size must equal the file size; a
 * header layout this gate does not know fails closed.
 */
export function assertMetallibComplete(metallib: Buffer, path: string): void {
  const declared = parseMetallibDeclaredSize(metallib);
  if (declared === undefined) {
    throw new Error(
      `[metallib gate] ${path}: unrecognized MTLB header layout, so its completeness cannot be ` +
        `checked. The container format changed (new toolchain?); update ` +
        `parseMetallibDeclaredSize to recognize the new layout.`,
    );
  }
  if (declared !== metallib.byteLength) {
    throw new Error(
      `[metallib gate] ${path} is ${metallib.byteLength} bytes but its header declares ` +
        `${declared} — the file is truncated or was not fully written. Re-run the native ` +
        `build; if it persists, remove the containing mlx-sys-*/out dir.`,
    );
  }
}

/**
 * Deployment-floor gate: a metallib whose container min-OS stamp is ABOVE
 * the intended floor refuses to load on floor machines, and the kernel-name
 * inventory cannot tell floors apart. A stamp below the floor is harmless
 * (it loads on the floor and older). When the header layout is not
 * recognized the gate is best-effort: local dev warns and skips, but a
 * publish/release build (`strict`, from `MLX_METALLIB_STRICT`) fails closed —
 * shipping a metallib whose floor cannot be verified could publish a package
 * that fails to load on the floor OS.
 */
export function assertMetallibFloor(
  metallib: Buffer,
  opts: { path: string; deploymentFloor: string; strict?: boolean; warn?: (msg: string) => void },
): void {
  const stamped = parseMetallibMinOs(metallib);
  if (stamped === undefined) {
    if (opts.strict) {
      throw new Error(
        `[build.ts metallib gate] ${opts.path}: unrecognized MTLB header layout while ` +
          `MLX_METALLIB_STRICT is set (publish/release build) — the min-OS floor cannot be ` +
          `verified against ${opts.deploymentFloor}, and shipping an unverifiable metallib risks ` +
          `an artifact that fails to load on macOS ${opts.deploymentFloor}. The container header ` +
          `format changed (new toolchain?); update parseMetallibMinOs to recognize the new layout.`,
      );
    }
    opts.warn?.(
      `[build.ts metallib gate] ${opts.path}: unrecognized MTLB header layout; ` +
        `skipping the deployment-floor check (min-OS stamp not verifiable).`,
    );
    return;
  }
  if (compareVersions(stamped, opts.deploymentFloor) > 0) {
    throw new Error(
      `[build.ts metallib gate] ${opts.path} stamps min-OS ${stamped}, above the intended ` +
        `deployment floor ${opts.deploymentFloor} — it would fail to load on macOS ` +
        `${opts.deploymentFloor} hosts. It was linked under a different ` +
        `MACOSX_DEPLOYMENT_TARGET; re-run the native build with the intended floor ` +
        `(if it persists, purge the containing mlx-sys-*/out dir).`,
    );
  }
}

const MH_MAGIC_64 = 0xfeedfacf;
const MACH_HEADER_64_BYTES = 32;
const LC_BUILD_VERSION = 0x32;
const PLATFORM_MACOS = 1;

/**
 * The minimum macOS of a thin 64-bit little-endian Mach-O: the `minos` of its
 * one macOS `LC_BUILD_VERSION` (u32 at offset 12 of the command, nibbles
 * `xxxx.yy.zz`), the same field `otool -l` and dyld read. Undefined for any
 * other layout: another magic (a fat binary included), a load-command table
 * that overruns the header's `sizeofcmds` or the buffer, or zero or several
 * `LC_BUILD_VERSION` commands.
 */
export function parseMachOMinOs(binary: Buffer): string | undefined {
  if (binary.byteLength < MACH_HEADER_64_BYTES || binary.readUInt32LE(0) !== MH_MAGIC_64) return undefined;
  const ncmds = binary.readUInt32LE(16);
  const end = MACH_HEADER_64_BYTES + binary.readUInt32LE(20);
  if (end > binary.byteLength) return undefined;
  let minos: number | undefined;
  let offset = MACH_HEADER_64_BYTES;
  for (let i = 0; i < ncmds; i++) {
    if (offset + 8 > end) return undefined;
    const cmd = binary.readUInt32LE(offset);
    const cmdsize = binary.readUInt32LE(offset + 4);
    if (cmdsize < 8 || cmdsize % 8 !== 0 || offset + cmdsize > end) return undefined;
    if (cmd === LC_BUILD_VERSION) {
      if (minos !== undefined || cmdsize < 24 || binary.readUInt32LE(offset + 8) !== PLATFORM_MACOS) {
        return undefined;
      }
      minos = binary.readUInt32LE(offset + 12);
    }
    offset += cmdsize;
  }
  if (minos === undefined) return undefined;
  const major = minos >>> 16;
  const minor = (minos >>> 8) & 0xff;
  const update = minos & 0xff;
  return update === 0 ? `${major}.${minor}` : `${major}.${minor}.${update}`;
}

/**
 * MLX's own macOS 26.2 availability checks compile to "always true" at a 26.2
 * deployment target, so an addon whose `minos` is lower would load on macOS
 * 26.1 and older and take paths those systems do not have — and the desktop
 * packager would advertise that lower floor. A header this gate cannot read
 * fails closed.
 */
export function assertAddonMinOs(addon: Buffer, path: string): void {
  const minOs = parseMachOMinOs(addon);
  if (minOs === undefined) {
    throw new Error(
      `[native addon gate] ${path}: not a thin 64-bit Mach-O with one macOS LC_BUILD_VERSION, so its ` +
        `minimum macOS cannot be checked against ${MACOS_DEPLOYMENT_FLOOR}.`,
    );
  }
  if (compareVersions(minOs, MACOS_DEPLOYMENT_FLOOR) < 0) {
    throw new Error(
      `[native addon gate] ${path} has minos ${minOs}, below mlx-node's macOS floor ` +
        `${MACOS_DEPLOYMENT_FLOOR}. Rebuild with MACOSX_DEPLOYMENT_TARGET unset (.cargo/config.toml ` +
        `sets ${MACOS_DEPLOYMENT_FLOOR}) or at ${MACOS_DEPLOYMENT_FLOOR} or newer.`,
    );
  }
}
