//! The segmented SDPA, mixed-affine `qmv_wide`, Splash MoE and paged prefill
//! attention kernels run only from the prebuilt `paged_attn.metallib`; there
//! is no JIT fallback. These tests take every kernel name each dispatcher can
//! request (from the same tables and name builders it uses) and check the
//! loaded metallib both ways: every name is in it, and it holds no function
//! of the family the dispatcher cannot name. The pipeline tests build every
//! pipeline through the dispatcher's own loader, each segmented
//! function-constant specialization included.
//!
//!   cargo test -p mlx-core --release --test bridge_metallib_names
//!
//! The name-set checks and the 7-pipeline affine-mixed build are the every-PR
//! gate. The segmented SDPA build specializes ~1400 pipelines (Metal compiler
//! time: ~25 s on an M-series laptop, ~50 s on a hosted runner) and catches a
//! pin-bump defect class — a function present but refusing to load or
//! specialize on this OS — so it is `#[ignore]`d and runs in CI's
//! `model-test` lane (`.github/workflows/ci.yml`, the `qwen3_5-dense` leg):
//!
//!   cargo test -p mlx-core --test bridge_metallib_names -- --ignored

#![cfg(target_os = "macos")]

use std::ffi::{CStr, CString, c_char};

/// Tensor-op verify kernels: M in {8, 16, ..., 64} x tile sizes {32, 64},
/// in a BF16 and an int8 K/V form each.
const NAX_KERNELS: i64 = 8 * 2 * 2;
/// one_pass, 2pass_1, verify_2pass_1, verify_tile_2pass_1 (BF16); one_pass,
/// 2pass_1, verify_tile_2pass_1 (int8 K/V); and the tensor-op kernels (each
/// shape is its own function).
// Both BF16 and FP32 partial variants, plus their256-thread reducers.
const SEGMENTED_NAMES: i64 = 4 + 3 + 2 * NAX_KERNELS + 2;
/// Partition counts the vector-SDPA policy returns: 32, 64, 128, 256, 512, 1024.
const PARTITIONS: i64 = 6;
/// Tile sizes the tile planner returns: 16, 32.
const TILE_SIZES: i64 = 2;
/// Per K/V format: one_pass x causal {false, true}; 2pass_1 x causal x
/// partitions; verify tile x tile sizes. BF16 only: causal verify x
/// partitions x gqa 1..=32 x rows 2..=8. The tensor-op pipelines are built
/// only where the op exists.
const SEGMENTED_PIPELINES: i64 = 2 * (2 + 2 * PARTITIONS + TILE_SIZES) + PARTITIONS * 32 * 7;
/// qmv_wide tile widths 2..=8.
const AFFINE_MIXED_NAMES: i64 = 7;

struct Check {
    names: i64,
    in_library: i64,
    built: i64,
    report: String,
}

fn check(family: &str, build_pipelines: bool) -> Check {
    let family = CString::new(family).expect("family name");
    let mut counts = [0i64; 3];
    let mut report = vec![0 as c_char; 1 << 16];
    // SAFETY: `family` is NUL-terminated, `counts` has the 3 slots the hook
    // writes and `report` is a writable buffer of the length passed.
    let ok = unsafe {
        mlx_sys::mlx_test_bridge_metallib_check(
            family.as_ptr(),
            build_pipelines,
            counts.as_mut_ptr(),
            report.as_mut_ptr(),
            report.len(),
        )
    };
    assert!(
        ok,
        "mlx_test_bridge_metallib_check failed (no Metal device, a kernel did not load, or the metallib did not load)"
    );
    // SAFETY: the hook wrote a NUL-terminated string into `report`.
    let report = unsafe { CStr::from_ptr(report.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Check {
        names: counts[0],
        in_library: counts[1],
        built: counts[2],
        report,
    }
}

fn assert_names(family: &str, expected: i64) {
    let c = check(family, false);
    assert_eq!(c.names, expected, "{family} dispatcher kernel names");
    assert!(
        c.report.is_empty(),
        "paged_attn.metallib does not match the {family} dispatcher:\n{}",
        c.report
    );
    assert_eq!(c.in_library, expected, "{family} functions in the metallib");
}

#[test]
fn every_segmented_sdpa_kernel_is_in_the_metallib() {
    assert_names("segmented_sdpa", SEGMENTED_NAMES);
}

#[test]
fn every_affine_mixed_kernel_is_in_the_metallib() {
    assert_names("affine_mixed", AFFINE_MIXED_NAMES);
}

/// A function that is present but refuses to load or specialize on this OS
/// fails here, not mid-request. Pin-bump gate, not a per-PR one: see the
/// module docs.
#[test]
#[ignore = "builds every pipeline (~minutes); run in the model-e2e lane: cargo test -p mlx-core --test bridge_metallib_names -- --ignored"]
fn every_segmented_sdpa_specialization_builds_a_pipeline() {
    let c = check("segmented_sdpa", true);
    assert!(c.report.is_empty(), "{}", c.report);
    // SAFETY: nullary predicate that catches internally.
    let nax = unsafe { mlx_sys::mlx_metal_is_nax_available() };
    let expected = SEGMENTED_PIPELINES + if nax { 2 * NAX_KERNELS + 2 } else { 0 };
    assert_eq!(c.built, expected, "pipelines built (nax available: {nax})");
}

#[test]
fn every_affine_mixed_kernel_builds_a_pipeline() {
    let c = check("affine_mixed", true);
    assert!(c.report.is_empty(), "{}", c.report);
    assert_eq!(c.built, AFFINE_MIXED_NAMES, "pipelines built");
}

#[test]
fn every_splash_moe_kernel_is_in_the_metallib() {
    assert_names("splash_moe", 15);
}

#[test]
fn every_splash_moe_kernel_builds_a_pipeline() {
    let c = check("splash_moe", true);
    assert!(c.report.is_empty(), "{}", c.report);
    let nax = unsafe { mlx_sys::mlx_metal_is_nax_available() };
    assert_eq!(c.built, if nax { 15 } else { 0 });
}

/// Split (int8 pages with bf16 or INT8 queries, bf16 pages) and reduce
/// instances of the in-place paged prefill attention: groups {4, 6, 8, 16}
/// x head dims {128, 256}; the decode's query codes, one per head dim;
/// the keys-token-major page's q8 and q8q splits (group 6, D 256); and
/// the sliding-window ABI marker kernel (`paged_prefill_attention_swa_abi_v1`).
const PAGED_PREFILL_NAMES: i64 = 4 * 2 * 4 + 2 + 2 + 1;
/// The INT8-query (`q8q`) splits and the query codes among them, built only
/// on Apple10 and later.
const PAGED_PREFILL_Q8Q_NAMES: i64 = 4 * 2 + 2 + 1;

#[test]
fn every_paged_prefill_kernel_is_in_the_metallib() {
    assert_names("paged_prefill", PAGED_PREFILL_NAMES);
}

/// Every paged prefill pipeline builds on every Apple GPU family, the q8q
/// splits and the query codes on Apple10 and later (Splash: no Apple9 GPU scores INT8 queries).
/// A hosted VM GPU builds none and prefills through the varlen kernel.
#[test]
fn every_paged_prefill_kernel_builds_a_pipeline() {
    let c = check("paged_prefill", true);
    assert!(c.report.is_empty(), "{}", c.report);
    // SAFETY: nullary predicate that catches internally.
    let lacks = unsafe { mlx_sys::mlx_test_gpu_lacks_apple_family() };
    // SAFETY: nullary FFI query.
    let apple10 = unsafe { mlx_sys::mlx_gpu_architecture_gen() } >= 17;
    let expected = match (lacks, apple10) {
        (true, _) => 0,
        (false, true) => PAGED_PREFILL_NAMES,
        (false, false) => PAGED_PREFILL_NAMES - PAGED_PREFILL_Q8Q_NAMES,
    };
    assert_eq!(
        c.built, expected,
        "pipelines built (no Apple GPU family: {lacks}, Apple10: {apple10})"
    );
}

/// A paged prefill pipeline that does not build fails loudly with the
/// kernel and the device's Apple GPU family named (Splash
/// `DeviceCapabilities::validationMessage`).
/// Mutation F1: the loader rethrows the bare load error → red.
#[test]
fn a_paged_prefill_pipeline_failure_names_the_gpu_family() {
    let name = CString::new("paged_prefill_attention_q8_split_g5_d256").expect("name");
    let mut report = vec![0 as c_char; 1 << 12];
    // SAFETY: `name` is NUL-terminated and `report` is a writable buffer of
    // the length passed.
    let failed = unsafe {
        mlx_sys::mlx_test_paged_prefill_pipeline_error(
            name.as_ptr(),
            report.as_mut_ptr(),
            report.len(),
        )
    };
    assert!(
        failed,
        "a kernel outside the instance table built a pipeline"
    );
    // SAFETY: the hook wrote a NUL-terminated string into `report`.
    let text = unsafe { CStr::from_ptr(report.as_ptr()) }.to_string_lossy();
    assert!(
        text.contains("paged_prefill_attention_q8_split_g5_d256")
            && text.contains("Apple GPU family"),
        "{text}"
    );
}

/// 16 Inkling2 MPP prefill kernels (6 r8 + 6 r16 + 4 direct_r21, including 6 `_q8q_`) + 58 fused
/// elementwise/conv/AttnRes/LoopCtrl/MoE/softcap/markov/bf16-linear/q8-sym/kv-prep-paged/path-commit/tape-commit kernels
/// + 37 grouped/fused MoE kernels (`inkling2_*` prefix: NVFP4, Q8_0, MXFP8, and Q5_K).
const INKLING2_PREFIX_NAMES: i64 = 16 + 58 + 37;
/// Total Inkling2 pipelines built (including 13 `paged_attention_inkling2_*` decode kernels:
/// 4 KTM + 4 BF16 bs16 + 4 BF16 bs32 + 1 v2_reduce).
const INKLING2_TOTAL_PIPELINES: i64 = 13 + 16 + 58 + 37;
/// 14 NAX tensor-op MoE kernels (`inkling2_moe_*_nax_*`), 3 NAX BF16 linear/lm_head kernels
/// (`inkling2_bf16_linear_nax_m8`, `inkling2_bf16_linear_batched`,
/// `inkling2_bf16_lm_head_softcap_argmax_p1`), and 4 NAX Q8_0 linear/lm_head kernels
/// (`inkling2_q8_sym_matmul_nax_m8_bf16`, `inkling2_q8_sym_matmul_nax_m8_n32_bf16`,
/// `inkling2_q8_sym_matmul_nax_bf16`, `inkling2_lm_head_q8_nax_softcap_argmax_p1`),
/// built only when NAX (Apple10+) is available.
const INKLING2_NAX_ONLY_PIPELINES: i64 = 14 + 3 + 4;

#[test]
fn every_inkling2_kernel_is_in_the_metallib() {
    assert_names("inkling2", INKLING2_PREFIX_NAMES);
}

/// Verifies that every Inkling2 pipeline (including the 13
/// `paged_attention_inkling2_*` decode kernels) builds on this GPU. Kept in
/// the every-PR `rust-int` leg (~6s on hosted macOS runners) so Metal shader
/// changes fail before merge.
#[test]
fn every_inkling2_kernel_builds_a_pipeline() {
    let c = check("inkling2", true);
    assert!(c.report.is_empty(), "{}", c.report);
    let lacks = unsafe { mlx_sys::mlx_test_gpu_lacks_apple_family() };
    let apple10 = unsafe { mlx_sys::mlx_gpu_architecture_gen() } >= 17;
    let nax = unsafe { mlx_sys::mlx_metal_is_nax_available() };
    let expected_built = INKLING2_TOTAL_PIPELINES
        - if lacks { 16 } else { 0 }
        - if !lacks && !apple10 { 6 } else { 0 } // q8q (r8/r16/r21 x global/swa) only on Apple10+
        - if !nax { INKLING2_NAX_ONLY_PIPELINES } else { 0 };
    assert_eq!(
        c.built, expected_built,
        "inkling2 pipelines built (lacks={lacks}, apple10={apple10}, nax={nax})"
    );
}

/// 37 Qwen4 prefill kernels (4 PLE [incl. ckpt] + 7 GDN prefill [incl. WY NAX + 3 ckpt] + 22 sparse QSA/indexer (g12+g8+indep+varpage+k_pool_tail+k_pool_store_fp8_v1) + 4 dense INT8 NAX)
/// + 73 Qwen4 Tiled64 Q8_0 linear kernels (27 universal + 46 NAX, incl. 5 m24 + 11 bm64 with bias/bias_gelu/lora/swiglu/i8out epilogues)
/// + 26 Qwen4 unified MoE prefill kernels (6 universal + 20 NAX, incl. 10 bm64)
/// + 149 Qwen4 decode/verify/indexer(+fp8+m16_qres_v2+resident+2stage-resident+bias_resident_scores)/QSA(ungated+gated, incl. h4)/router(+m24)/dense-sym-NAX(+m8/m24)/LM-head(+3 m8/m24/m32)/MoE(+8 m16_split)/HC-prologue kernels (`qwen4_*` prefix).
const QWEN4_PREFIX_NAMES: i64 = 37 + 73 + 26 + 149;
/// 6 Apple7+ MPP sparse QSA kernels (`qwen4_sparse_attn_{q8,bf16}_split_kv2_g12_d256`,
/// `qwen4_sparse_attn_{q8,bf16}_indep_kv2_g8_d256`, `qwen4_sparse_attn_{q8,bf16}_indep_kv2_g12_d256`).
const QWEN4_MPP_SPARSE_QSA_PIPELINES: i64 = 6;
/// 129 Apple10+ NAX-only kernels: 2 GDN prefill WY NAX (`qwen4_gdn_prefill_wy_scan_nax`, `qwen4_gdn_prefill_wy_scan_nax_ckpt`), 2 G8 MPP
/// sparse QSA split kernels (`qwen4_sparse_attn_{q8,bf16}_split_kv2_g8_d256`), 4 dense INT8 NAX
/// (`qwen4_prefill_int8_quantize` + 3 `qwen4_q8_prefill_int8_nax_*`), 46 Tiled64 Q8_0 NAX
/// (`qwen4_tiled64_q8_mat_nax_*` incl. 5 m24 + `qwen4_tiled64_q8_prefill_int8_nax_*` incl. bias/bias_gelu/lora/swiglu/i8out), 20 MoE prefill NAX
/// (`qwen4_prefill_moe_{gu,dn}_nax_*` incl. `bm64`), 2 HC down/inject NAX
/// (`qwen4_hc_down_act_q8_splitk_nax`, `qwen4_hc_down_inject_tiled64_nax`), 12 paged indexer score NAX
/// (`qwen4_paged_indexer_score_nax{,_m16,_qres,_m16_qres,_m16_qres_v2}{,_fp8}` + `qwen4_paged_indexer_score_nax_resident{,_fp8}`), 5 LM head argmax stage1 NAX
/// (`qwen4_lm_head_q6k_t64_argmax_stage1_nax`, `qwen4_lm_head_q8_argmax_stage1_nax{,_m8,_m24,_m32}`), 6 dense Q8 NAX (`qwen4_q8_nax_*`, `qwen4_q8_sym_nax_{m8,m16,m24}`), 28 MoE NAX
/// (`qwen4_moe_nax_*` incl. 8 `m16_split`), and 2 MoE m16 planners (`qwen4_moe_plan_m16_v2`, `qwen4_moe_plan_m16_split_v2`).
const QWEN4_NAX_ONLY_PIPELINES: i64 = 2 + 2 + 4 + 46 + 20 + 2 + 12 + 5 + 6 + 28 + 2;

#[test]
fn every_qwen4_kernel_is_in_the_metallib() {
    assert_names("qwen4", QWEN4_PREFIX_NAMES);
}

/// Verifies that every Qwen4 pipeline builds on this GPU, gating Apple7+ MPP
/// sparse QSA split kernels and Apple10+ NAX-only kernels strictly by hardware
/// capability.
#[test]
fn every_qwen4_kernel_builds_a_pipeline() {
    let c = check("qwen4", true);
    assert!(c.report.is_empty(), "{}", c.report);
    let lacks = unsafe { mlx_sys::mlx_test_gpu_lacks_apple_family() };
    let apple10 = unsafe { mlx_sys::mlx_gpu_architecture_gen() } >= 17;
    let nax = unsafe { mlx_sys::mlx_metal_is_nax_available() };
    let expected_built = QWEN4_PREFIX_NAMES
        - if lacks {
            QWEN4_MPP_SPARSE_QSA_PIPELINES
        } else {
            0
        }
        - if !nax || !apple10 {
            QWEN4_NAX_ONLY_PIPELINES
        } else {
            0
        };
    assert_eq!(
        c.built, expected_built,
        "qwen4 pipelines built (lacks={lacks}, apple10={apple10}, nax={nax})"
    );
}

// 4 r8 kernels + 4 r16 kernels (`dflash2_attention_{split,reduce}{,_batched}{,_r16}`).
const DFLASH2_ATTENTION_NAMES: i64 = 8;

#[test]
fn every_dflash2_attention_kernel_is_in_the_metallib() {
    assert_names("dflash2_attention", DFLASH2_ATTENTION_NAMES);
}

#[test]
fn every_dflash2_attention_kernel_builds_a_pipeline() {
    let c = check("dflash2_attention", true);
    assert!(c.report.is_empty(), "{}", c.report);
    let nax = unsafe { mlx_sys::mlx_metal_is_nax_available() };
    assert_eq!(c.built, if nax { DFLASH2_ATTENTION_NAMES } else { 0 });
}

/// 49 universal Qwen-Image v1/v2.1 DiT + Qwen2.5-VL/Qwen3-VL (ViT + LM) + VAE + SIMD Q8_0 GEMM/GEMV kernels
/// (28 v1 + 21 v2.1: 5 scale-only LN-mod + 5 tanh-gated add+LN-mod + 3 QKV norm+RoPE + 1 BHSD->i8 + 3 LM QK-norm M-RoPE + 4 SIMD Q8_0 GEMM/GEMV)
/// + 12 Apple10+ NAX BF16 kernels (4 LoRA addmm + 1 INT8 LoRA down + 3 SDPA D={384,768,1152} + 4 VAE 3x3 conv2d/c144/upsample/small_out).
const QWEN_IMAGE_NAMES: i64 = 49 + 12;
const QWEN_IMAGE_NAX_ONLY_PIPELINES: i64 = 12;

#[test]
fn every_qwen_image_kernel_is_in_the_metallib() {
    assert_names("qwen_image", QWEN_IMAGE_NAMES);
}

#[test]
fn every_qwen_image_kernel_builds_a_pipeline() {
    let c = check("qwen_image", true);
    assert!(c.report.is_empty(), "{}", c.report);
    let apple10 = unsafe { mlx_sys::mlx_gpu_architecture_gen() } >= 17;
    let nax = unsafe { mlx_sys::mlx_metal_is_nax_available() };
    let expected = QWEN_IMAGE_NAMES
        - if !nax || !apple10 {
            QWEN_IMAGE_NAX_ONLY_PIPELINES
        } else {
            0
        };
    assert_eq!(
        c.built, expected,
        "qwen_image pipelines built (apple10={apple10}, nax={nax})"
    );
}
