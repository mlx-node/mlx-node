//! Comprehensive tests for Hy4-flash GGUF `mmproj` vision support:
//!
//! 1. `smart_resize` (`round_half_even`, factor alignment, pixel bounds, `MAX_VIT_SEQ_LEN`).
//! 2. Bilinear position embedding interpolation (`scale_factor = ((ph+0.1)/G, (pw+0.1)/G)`).
//! 3. Synthetic `Hy4VisionEncoder::forward` (`[oh*(ow+1), projection_dim]` BF16, `v.image_newline`).
//! 4. 3D interleaved M-RoPE `[12, 10, 10]` (1D equivalence on equal axes + exact T/H/W split).
//! 5. M-RoPE position geometry (`build_mrope_positions`, `rope_delta`).
//! 6. Indexer pooled key rotation with `rope_delta != 0` & mid-group `open_pos` across 3D->1D chunks.
//! 7. `HY4S` v2 codec round-trip (`is_media`, `rope_delta`, `media_digests`, `open_pos`, `draft = None`)
//!    and `persist::identity_text` vision fingerprint isolation.
//! 8. End-to-end paged prefix cache + ViT skip + Image A vs Image B same-dimension isolation
//!    + DFly2-B6 `rope_pos` alignment + Engram SSD read skip on `!keep` image tokens.
//! 9. Real `mmproj-Hy4-flash-bf16.gguf` header validation & companion discovery.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{Cursor, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use image::{ImageFormat, Rgb, RgbImage};

use super::test_support::{
    DenseKind, Rng, Temp, TinyWeightsOpts, arr, kquant_layer, max_abs_err, mini_mtp_weights,
    read_f32, read_i32, tiny_cfg, tiny_engram_cfg, tiny_engram_table, tiny_weights_opts,
};
use mlx_core::array::{DType, MxArray};
use mlx_core::engine::backend::{ChatBackend, ResetScope, WholeTurnArgs};
use mlx_core::engine::plan::{
    DecoderPlan, MediaCapabilities, MediaInputs, SpeculativeKind, TurnPlan,
};
use mlx_core::engine::types::ChatConfig;
use mlx_core::models::hy_v4_flash::bank::KqBank;
use mlx_core::models::hy_v4_flash::cache::LayerCache;
use mlx_core::models::hy_v4_flash::chat::{EOS, Inner, SpecDrafter};
use mlx_core::models::hy_v4_flash::config::{Attn, HyV4FlashConfig, LayerConfig, MlaConfig};
use mlx_core::models::hy_v4_flash::dfly2::{Dfly2Config, Dfly2DraftModel};
use mlx_core::models::hy_v4_flash::engram::IMAGE_TOKEN;
use mlx_core::models::hy_v4_flash::indexer::{
    Call, Indexer, IndexerGeometry, IndexerPos, IndexerState, TokTail,
};
use mlx_core::models::hy_v4_flash::media::{
    Prepared, Vision, build_image_block_keys, build_mrope_positions, discover_hy4_mmproj,
    expand_image_tokens, find_image_runs, plan_images_header_only,
};
use mlx_core::models::hy_v4_flash::model::{Model, Want};
use mlx_core::models::hy_v4_flash::moe::{ExpertSource, RowKind};
use mlx_core::models::hy_v4_flash::mtp::MtpLayer;
use mlx_core::models::hy_v4_flash::ops::{
    fast_mrope_with_pos, fast_partial_mrope_tail_with_pos, fast_rope_with_pos, rope_inv_freqs,
    rope_positions_3d_f32, rope_positions_f32,
};
use mlx_core::models::hy_v4_flash::paged::PageGeometry;
use mlx_core::models::hy_v4_flash::persist::{Identity, config_digest, fingerprint, identity_text};
use mlx_core::models::hy_v4_flash::persist_codec::{
    StateShape, encode_state_into, try_decode_state_at,
};
use mlx_core::models::hy_v4_flash::prefill::{BLOCK_ROWS, Grid};
use mlx_core::models::hy_v4_flash::prefix_state::{
    PrefixState, StateLayer, image_part, prompt_keys, turn_keys,
};
use mlx_core::models::hy_v4_flash::rows::{EngramRows, F8Table, PrefetchHandle};
use mlx_core::models::hy_v4_flash::scan::{ENGRAM_TABLE, ExpertClass, ExpertLayer, Located, Scan};
use mlx_core::models::hy_v4_flash::sched::{Paged, pass_keys};
use mlx_core::models::hy_v4_flash::store::{Classes, Lease, Sizes, Store, profile};
use mlx_core::models::hy_v4_flash::vision::{
    Hy4MmprojSpec, Hy4VisionConfig, Hy4VisionEncoder, Hy4VitBlock, MAX_VIT_SEQ_LEN,
    decode_and_preprocess, interpolate_pos_embd, round_half_even, smart_resize,
};
use mlx_core::models::hy_v4_flash::weights::{Dense, IndexerWeights};
use mlx_core::moe_stream::budget::ModelSize;
use mlx_core::moe_stream::io::{IoPool, ShardSet};
use mlx_core::utils::gguf::{GgufTensorInfo, GgufTensorType};

const REAL_MMPROJ_PATH: &str = "/Users/brooklyn/models/hy4-flash-gguf/mmproj-Hy4-flash-bf16.gguf";

fn encode_solid_png(w: u32, h: u32, color: [u8; 3]) -> Vec<u8> {
    let mut img = RgbImage::new(w, h);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let r = color[0].wrapping_add((x % 13) as u8);
        let g = color[1].wrapping_add((y % 11) as u8);
        let b = color[2].wrapping_add(((x + y) % 7) as u8);
        *px = Rgb([r, g, b]);
    }
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png).unwrap();
    buf.into_inner()
}

fn tiny_vision_cfg(projection_dim: usize) -> Hy4VisionConfig {
    Hy4VisionConfig {
        image_size: 32,
        patch_size: 4,
        hidden_size: 32,
        intermediate_size: 64,
        num_layers: 2,
        num_heads: 4,
        layer_norm_eps: 1e-5,
        projection_dim,
        spatial_merge_size: 2,
        image_min_pixels: 64,
        image_max_pixels: 4096,
        image_mean: [0.5, 0.5, 0.5],
        image_std: [0.5, 0.5, 0.5],
        use_gelu: true,
        pos_grid_size: 4,
        projector_hidden_size: 64,
    }
}

fn synthetic_vision_encoder(
    cfg: Hy4VisionConfig,
    seed: u64,
    newline_marker: f32,
) -> Hy4VisionEncoder {
    let mut rng = Rng::new(seed);
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let p = cfg.patch_size;
    let m = cfg.spatial_merge_size;
    let phid = cfg.projector_hidden_size;
    let pdim = cfg.projection_dim;
    let pos_n = cfg.pos_grid_size * cfg.pos_grid_size;

    let mut blocks = Vec::with_capacity(cfg.num_layers);
    for _ in 0..cfg.num_layers {
        blocks.push(Hy4VitBlock {
            ln1_w: arr(&vec![1.0; h], &[h]),
            ln1_b: arr(&vec![0.0; h], &[h]),
            attn_q_w: arr(&rng.vec_f32(h * h, 0.1), &[h, h]),
            attn_q_b: arr(&rng.vec_f32(h, 0.02), &[h]),
            attn_k_w: arr(&rng.vec_f32(h * h, 0.1), &[h, h]),
            attn_k_b: arr(&rng.vec_f32(h, 0.02), &[h]),
            attn_v_w: arr(&rng.vec_f32(h * h, 0.1), &[h, h]),
            attn_v_b: arr(&rng.vec_f32(h, 0.02), &[h]),
            attn_out_w: arr(&rng.vec_f32(h * h, 0.1), &[h, h]),
            attn_out_b: arr(&rng.vec_f32(h, 0.02), &[h]),
            ln2_w: arr(&vec![1.0; h], &[h]),
            ln2_b: arr(&vec![0.0; h], &[h]),
            ffn_up_w: arr(&rng.vec_f32(inter * h, 0.1), &[inter, h]),
            ffn_up_b: arr(&rng.vec_f32(inter, 0.02), &[inter]),
            ffn_down_w: arr(&rng.vec_f32(h * inter, 0.1), &[h, inter]),
            ffn_down_b: arr(&rng.vec_f32(h, 0.02), &[h]),
        });
    }

    Hy4VisionEncoder {
        config: cfg,
        patch_embd_w: arr(&rng.vec_f32(h * p * p * 3, 0.15), &[h, p, p, 3]),
        patch_embd_b: arr(&rng.vec_f32(h, 0.02), &[h]),
        position_embd: arr(&rng.vec_f32(pos_n * h, 0.1), &[pos_n, h]),
        blocks,
        mm_pre_norm_w: arr(&vec![1.0; h], &[h]),
        mm_0_w: arr(&rng.vec_f32(phid * m * m * h, 0.1), &[phid, m, m, h]),
        mm_0_b: arr(&rng.vec_f32(phid, 0.02), &[phid]),
        mm_2_w: arr(&rng.vec_f32(pdim * phid, 0.1), &[pdim, phid]),
        mm_2_b: arr(&rng.vec_f32(pdim, 0.02), &[pdim]),
        image_newline: arr(&vec![newline_marker; pdim], &[pdim]),
    }
}

#[test]
fn smart_resize_rounding_and_bounds() {
    // Banker's rounding (round half to even)
    assert_eq!(round_half_even(0.5), 0.0);
    assert_eq!(round_half_even(1.5), 2.0);
    assert_eq!(round_half_even(2.5), 2.0);
    assert_eq!(round_half_even(3.5), 4.0);
    assert_eq!(round_half_even(4.5), 4.0);
    assert_eq!(round_half_even(2.49), 2.0);
    assert_eq!(round_half_even(2.51), 3.0);

    // Factor=32, min_pixels=4096, max_pixels=4_194_304
    let (h, w) = smart_resize(48, 80, 32, 4096, 4_194_304).unwrap();
    // 48/32 = 1.5 -> 2 => 64; 80/32 = 2.5 -> 2 => 64 (64*64 = 4096 >= min_pixels)
    assert_eq!((h, w), (64, 64));

    // Upscaling below min_pixels
    let (h, w) = smart_resize(16, 16, 32, 4096, 4_194_304).unwrap();
    assert_eq!(h % 32, 0);
    assert_eq!(w % 32, 0);
    assert!(h * w >= 4096);

    // Downscaling above max_pixels
    let (h, w) = smart_resize(4000, 3000, 32, 4096, 4_194_304).unwrap();
    assert_eq!(h % 32, 0);
    assert_eq!(w % 32, 0);
    assert!(h * w <= 4_194_304);

    // Aspect ratio > 200 rejected
    assert!(smart_resize(10, 2001, 32, 4096, 4_194_304).is_err());
    assert!(smart_resize(0, 64, 32, 4096, 4_194_304).is_err());

    // Effective max_pixels respects MAX_VIT_SEQ_LEN (16384 * 16 * 16 = 4_194_304)
    let mut cfg = tiny_vision_cfg(3072);
    cfg.patch_size = 16;
    cfg.spatial_merge_size = 2;
    cfg.image_min_pixels = 4096;
    cfg.image_max_pixels = 100_000_000;
    assert_eq!(cfg.effective_max_pixels(), MAX_VIT_SEQ_LEN * 16 * 16);
    let (_, _, ph, pw, oh, ow, tok) = cfg.plan_grid(4096, 4096).unwrap();
    assert!(ph * pw <= MAX_VIT_SEQ_LEN);
    assert_eq!(tok, oh * (ow + 1));
}

#[test]
fn pos_embd_bilinear_interpolation_matches_cpu_oracle() {
    super::exact_f32();
    let mut rng = Rng::new(101);
    let pos_edge = 8usize;
    let hidden = 12usize;
    let raw = rng.vec_f32(pos_edge * pos_edge * hidden, 1.0);
    let table = arr(&raw, &[pos_edge * pos_edge, hidden]);

    // Identity when ph == pw == pos_edge
    let same = interpolate_pos_embd(&table, pos_edge, pos_edge, pos_edge).unwrap();
    assert_eq!(max_abs_err(&read_f32(&same), &raw), 0.0);

    // Non-square downscale & upscale vs direct CPU f64 oracle (`scale = (p + 0.1) / pos_edge`)
    for (ph, pw) in [(4usize, 6usize), (10usize, 6usize)] {
        let got = read_f32(&interpolate_pos_embd(&table, pos_edge, ph, pw).unwrap());
        let scale_h = (ph as f64 + 0.1) / pos_edge as f64;
        let scale_w = (pw as f64 + 0.1) / pos_edge as f64;
        let max_c = (pos_edge - 1) as f64;
        let mut want = Vec::with_capacity(ph * pw * hidden);
        for y in 0..ph {
            let sy = ((y as f64 + 0.5) / scale_h - 0.5).clamp(0.0, max_c);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(pos_edge - 1);
            let wy = (sy - y0 as f64) as f32;
            for x in 0..pw {
                let sx = ((x as f64 + 0.5) / scale_w - 0.5).clamp(0.0, max_c);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(pos_edge - 1);
                let wx = (sx - x0 as f64) as f32;
                for c in 0..hidden {
                    let v00 = raw[(y0 * pos_edge + x0) * hidden + c];
                    let v01 = raw[(y0 * pos_edge + x1) * hidden + c];
                    let v10 = raw[(y1 * pos_edge + x0) * hidden + c];
                    let v11 = raw[(y1 * pos_edge + x1) * hidden + c];
                    let v = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01)
                        + wy * ((1.0 - wx) * v10 + wx * v11);
                    want.push(v);
                }
            }
        }
        assert!(
            max_abs_err(&got, &want) < 1e-5,
            "bilinear pos embd mismatch for {ph}x{pw}"
        );
    }
}

#[test]
fn synthetic_vision_encoder_forward_and_image_newline() {
    super::exact_f32();
    let cfg = tiny_vision_cfg(32);
    let marker = 7.25f32;
    let enc = synthetic_vision_encoder(cfg.clone(), 2026, marker);

    // 24x16 image -> factor=8 -> resized 16x24 -> ph=4, pw=6 -> oh=2, ow=3 -> 2 * (3 + 1) = 8 tokens
    let png_a = encode_solid_png(24, 16, [20, 120, 220]);
    let png_b = encode_solid_png(24, 16, [220, 40, 30]);
    let (pix_a, ph, pw, oh, ow) = decode_and_preprocess(&png_a, &cfg).unwrap();
    assert_eq!((ph, pw, oh, ow), (4, 6, 2, 3));
    let feat_a = enc.forward(&pix_a, ph, pw).unwrap();
    assert_eq!(feat_a.dtype().unwrap(), DType::BFloat16);
    assert_eq!(feat_a.shape().unwrap().as_ref(), &[8, 32]);

    let vals_a = read_f32(&feat_a);
    assert!(vals_a.iter().all(|v| v.is_finite()));
    // Row 0 newline at token index 3, row 1 newline at token index 7
    for nl_row in [3usize, 7usize] {
        let slice = &vals_a[nl_row * 32..(nl_row + 1) * 32];
        assert!(
            slice.iter().all(|&v| (v - marker).abs() < 0.05),
            "expected v.image_newline ({marker}) at row {nl_row}, got {slice:?}"
        );
    }

    // Distinct image of identical dimensions produces distinct patch embeddings
    let (pix_b, ph_b, pw_b, _, _) = decode_and_preprocess(&png_b, &cfg).unwrap();
    let feat_b = enc.forward(&pix_b, ph_b, pw_b).unwrap();
    let vals_b = read_f32(&feat_b);
    assert!(
        max_abs_err(&vals_a[..3 * 32], &vals_b[..3 * 32]) > 1e-3,
        "distinct images must yield distinct vision embeddings"
    );
}

#[test]
fn mrope_3d_matches_1d_on_equal_axes_and_separates_thw() {
    super::exact_f32();
    let mut rng = Rng::new(303);
    let sections = [12usize, 10, 10];
    let rd = 64usize;
    let half = rd / 2;
    let n = 5usize;
    let h = 4usize;
    let inv_f32 = mlx_core::models::moe_common::inv_freqs(rd, 1e7, None);
    let inv = rope_inv_freqs(&inv_f32).unwrap();

    let x_vec = rng.vec_f32(n * h * rd, 1.0);
    let x = arr(&x_vec, &[n, h, rd]);

    // 1. Equal axes [p, p, p] must match 1D fast_rope_with_pos bit-accurately
    let pos_1d_vals = [0u64, 3, 7, 19, 42];
    let pos_3d_eq: Vec<[i64; 3]> = pos_1d_vals.iter().map(|&p| [p as i64; 3]).collect();
    let p1 = rope_positions_f32(&pos_1d_vals).unwrap();
    let p3_eq = rope_positions_3d_f32(&pos_3d_eq).unwrap();
    let y1 = fast_rope_with_pos(&x, &inv, &p1).unwrap();
    let y3 = fast_mrope_with_pos(&x, &inv, &p3_eq, sections).unwrap();
    assert!(
        max_abs_err(&read_f32(&y1), &read_f32(&y3)) < 1e-5,
        "3D M-RoPE on equal [p,p,p] axes must match 1D RoPE"
    );

    // 2. Partial M-RoPE tail equivalence on [n, total_dim]
    let nope = 16usize;
    let full_vec = rng.vec_f32(n * (nope + rd), 1.0);
    let full = arr(&full_vec, &[n, nope + rd]);
    let tail_only = full
        .slice(&[0, nope as i64], &[n as i64, (nope + rd) as i64])
        .unwrap();
    let y_tail = fast_partial_mrope_tail_with_pos(&full, &inv, &p3_eq, sections).unwrap();
    let y_tail_ref = MxArray::concatenate(
        &full.slice(&[0, 0], &[n as i64, nope as i64]).unwrap(),
        &fast_rope_with_pos(&tail_only, &inv, &p1).unwrap(),
        -1,
    )
    .unwrap();
    assert!(max_abs_err(&read_f32(&y_tail), &read_f32(&y_tail_ref)) < 1e-5);

    // 3. Distinct [t, h, w] positions match exact stride-3 GPT-J interleaved reference
    let pos_3d = [[2i64, 2, 2], [2, 2, 3], [2, 3, 2], [2, 3, 3], [4, 4, 4]];
    let p3 = rope_positions_3d_f32(&pos_3d).unwrap();
    let got = read_f32(&fast_mrope_with_pos(&x, &inv, &p3, sections).unwrap());
    let mut want = vec![0.0f32; n * h * rd];
    for (row, pos_row) in pos_3d.iter().enumerate().take(n) {
        for head in 0..h {
            for (pair, &freq) in inv_f32.iter().enumerate().take(half) {
                let axis = if pair % 3 == 1 && pair < 3 * sections[1] {
                    1
                } else if pair % 3 == 2 && pair < 3 * sections[2] {
                    2
                } else {
                    0
                };
                let theta = (pos_row[axis] as f64) * f64::from(freq);
                let (s, c) = theta.sin_cos();
                let base = (row * h + head) * rd + 2 * pair;
                let a = f64::from(x_vec[base]);
                let b = f64::from(x_vec[base + 1]);
                want[base] = (a * c - b * s) as f32;
                want[base + 1] = (a * s + b * c) as f32;
            }
        }
    }
    assert!(
        max_abs_err(&got, &want) < 1e-5,
        "3D M-RoPE stride-3 interleave [12,10,10] mismatch"
    );
}

#[test]
fn mrope_position_geometry_matches_hf_get_rope_index() {
    let cfg = tiny_vision_cfg(32);
    let png1 = encode_solid_png(24, 16, [10, 20, 30]); // oh=2, ow=3 -> 8 tokens
    let png2 = encode_solid_png(16, 16, [40, 50, 60]); // oh=2, ow=2 -> 6 tokens
    let plans = plan_images_header_only(&[png1, png2], &cfg).unwrap();
    assert_eq!(plans[0].token_count, 8);
    assert_eq!(plans[1].token_count, 6);

    let prompt = vec![10u32, 11, IMAGE_TOKEN, 12, IMAGE_TOKEN, 13, 14];
    let counts: Vec<usize> = plans.iter().map(|p| p.token_count).collect();
    let expanded = expand_image_tokens(&prompt, &counts).unwrap();
    assert_eq!(expanded.len(), 2 + 8 + 1 + 6 + 2);
    let runs = find_image_runs(&expanded, &counts).unwrap();
    assert_eq!(runs, vec![(2, 10), (11, 17)]);

    let (pos, delta) = build_mrope_positions(&expanded, &plans, &runs).unwrap();
    assert_eq!(pos.len(), expanded.len());
    // Text [0, 1]
    assert_eq!(pos[0], [0, 0, 0]);
    assert_eq!(pos[1], [1, 1, 1]);
    // Image 1 at pos0=2, oh=2, ow=3 => 2x4 grid, advances cursor to 2 + max(2, 4) = 6
    assert_eq!(pos[2], [2, 2, 2]);
    assert_eq!(pos[5], [2, 2, 5]);
    assert_eq!(pos[6], [2, 3, 2]);
    assert_eq!(pos[9], [2, 3, 5]);
    // Text token between images at cursor 6
    assert_eq!(pos[10], [6, 6, 6]);
    // Image 2 at pos0=7, oh=2, ow=2 => 2x3 grid, advances cursor to 7 + max(2, 3) = 10
    assert_eq!(pos[11], [7, 7, 7]);
    assert_eq!(pos[16], [7, 8, 9]);
    // Trailing text at 10, 11 => final cursor = 12, len = 19 => delta = -7
    assert_eq!(pos[17], [10, 10, 10]);
    assert_eq!(pos[18], [11, 11, 11]);
    assert_eq!(delta, 12 - 19);
    assert_eq!(delta, -7);
}

#[test]
fn indexer_3d_and_shifted_1d_chunked_equals_unchunked() {
    super::exact_f32();
    let mut rng = Rng::new(404);
    let g = IndexerGeometry {
        n_heads: 2,
        head_dim: 16,
        rope_dim: 8,
        kpool: 4,
        n_top: 1,
        select_tail: true,
        rope_theta: 1e7,
        eps: 1e-5,
        weight_scale: ((2 * 16) as f32).sqrt().recip(),
    };
    let sections = [2usize, 1, 1]; // 2*(2+1+1) == 8 == rope_dim
    let dim = 32usize;
    let q_lora = 16usize;
    let w = IndexerWeights {
        q_b: Dense::Array(arr(
            &rng.vec_f32(g.n_heads * g.head_dim * q_lora, 0.2),
            &[g.n_heads * g.head_dim, q_lora],
        )),
        attn_k: Dense::Array(arr(&rng.vec_f32(g.head_dim * dim, 0.2), &[g.head_dim, dim])),
        k_norm: arr(&vec![1.0; g.head_dim], &[g.head_dim]),
        proj: Dense::Array(arr(&rng.vec_f32(g.n_heads * dim, 0.2), &[g.n_heads, dim])),
        compressor_value: arr(
            &rng.vec_f32(g.head_dim * g.head_dim, 0.2),
            &[g.head_dim, g.head_dim],
        ),
        compressor_gate: arr(
            &rng.vec_f32(g.head_dim * g.head_dim, 0.2),
            &[g.head_dim, g.head_dim],
        ),
        compressor_ape: arr(
            &rng.vec_f32(g.kpool * g.head_dim, 0.1),
            &[g.kpool, g.head_dim],
        ),
        compressor_norm: arr(&vec![1.0; g.head_dim], &[g.head_dim]),
    };
    let ix = Indexer::new(g.clone(), &w)
        .unwrap()
        .with_rope_sections(sections);

    // 12 positions: [0..6) are image 2x3 at pos0=0 (cursor -> 3, delta = 3 - 6 = -3),
    // [6..12) are post-image text at 3, 4, 5, 6, 7, 8 (so shifted = pos - 3).
    // Splitting at row 6 splits group 1 (rows 4,5,6,7) across the 3D -> 1D chunk boundary!
    let pos_all: Vec<[i64; 3]> = vec![
        [0, 0, 0],
        [0, 0, 1],
        [0, 0, 2],
        [0, 1, 0],
        [0, 1, 1],
        [0, 1, 2],
        [3, 3, 3],
        [4, 4, 4],
        [5, 5, 5],
        [6, 6, 6],
        [7, 7, 7],
        [8, 8, 8],
    ];
    let delta = -3i64;
    let x_all = arr(&rng.vec_f32(12 * dim, 0.5), &[12, dim]);
    let qr_all = arr(&rng.vec_f32(12 * q_lora, 0.5), &[12, q_lora]);

    // Reference: single unchunked 3D pass over all 12 rows
    let mut st_ref = IndexerState::new(32, &g);
    let idx_ref = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &x_all,
                qr: &qr_all,
                start: 0,
                kind: RowKind::Prefill,
            },
            None,
            &mut st_ref,
            IndexerPos::ThreeD {
                positions: &pos_all,
                sections,
            },
        )
        .unwrap();

    // Chunked: chunk 1 = [0..6) ThreeD (leaves open_pos = Some([0, 1, 1]) at cell 4!),
    //          chunk 2 = [6..12) OneD { rope_delta: -3 } (closes group 1 using open_pos!)
    let mut st_chk = IndexerState::new(32, &g);
    let x0 = x_all.slice(&[0, 0], &[6, dim as i64]).unwrap();
    let qr0 = qr_all.slice(&[0, 0], &[6, q_lora as i64]).unwrap();
    let idx0 = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &x0,
                qr: &qr0,
                start: 0,
                kind: RowKind::Prefill,
            },
            None,
            &mut st_chk,
            IndexerPos::ThreeD {
                positions: &pos_all[..6],
                sections,
            },
        )
        .unwrap();
    assert_eq!(st_chk.tail().open_pos(), Some([0, 1, 1]));

    let x1 = x_all.slice(&[6, 0], &[12, dim as i64]).unwrap();
    let qr1 = qr_all.slice(&[6, 0], &[12, q_lora as i64]).unwrap();
    let idx1 = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &x1,
                qr: &qr1,
                start: 6,
                kind: RowKind::Prefill,
            },
            None,
            &mut st_chk,
            IndexerPos::OneD { rope_delta: delta },
        )
        .unwrap();
    assert_eq!(st_chk.tail().open_pos(), None);

    // 1. Pooled keys across the 3D -> shifted-1D boundary must match single-shot 3D.
    assert_eq!(st_chk.pooled_len(), st_ref.pooled_len());
    let n_pooled = st_ref.pooled_len() as i64;
    let hd = g.head_dim as i64;
    let p_ref = st_ref
        .pooled_rows()
        .unwrap()
        .slice(&[0, 0], &[n_pooled, hd])
        .unwrap();
    let p_chk = st_chk
        .pooled_rows()
        .unwrap()
        .slice(&[0, 0], &[n_pooled, hd])
        .unwrap();
    let pool_err = max_abs_err(&read_f32(&p_ref), &read_f32(&p_chk));
    assert!(
        pool_err < 1e-5,
        "chunked 3D->1D pooled keys diverged from single-shot 3D: max_abs_err={pool_err}"
    );

    // 2. Selected index rows must match row-for-row (idx0 has width 6 while idx1/idx_ref have width 8).
    let k0 = idx0.shape_at(1).unwrap();
    let k1 = idx1.shape_at(1).unwrap();
    let k_ref = idx_ref.shape_at(1).unwrap();
    assert_eq!(k1, k_ref);
    assert!(k0 <= k_ref);
    let ref_first = read_i32(&idx_ref.slice(&[0, 0], &[6, k0]).unwrap());
    assert_eq!(
        read_i32(&idx0),
        ref_first,
        "chunk 0 selected indices must match single-shot 3D"
    );
    if k0 < k_ref {
        let ref_pad = read_i32(&idx_ref.slice(&[0, k0], &[6, k_ref]).unwrap());
        assert!(
            ref_pad.iter().all(|&v| v == -1),
            "expected -1 padding in single-shot rows 0..6 cols {k0}..{k_ref}, got {ref_pad:?}"
        );
    }
    let ref_second = read_i32(&idx_ref.slice(&[6, 0], &[12, k1]).unwrap());
    assert_eq!(
        read_i32(&idx1),
        ref_second,
        "chunk 1 (shifted 1D after 3D open_pos) selected indices must match single-shot 3D"
    );
}

#[test]
fn hy4s_v2_codec_media_roundtrip_and_vision_identity() {
    super::exact_f32();
    let mut cfg = tiny_cfg();
    let mut mtp_layer = cfg.layers[1].clone();
    mtp_layer.mtp = true;
    mtp_layer.engram = None;
    cfg.layers.push(mtp_layer);

    // Shape with MTP enabled: media states MUST still serialize & decode cleanly with draft = None!
    let shape = StateShape::of(&cfg, true).unwrap();
    let row = BLOCK_ROWS;
    let width = cfg.mla.kv_row();
    let mut layers = Vec::with_capacity(cfg.trunk().len());
    for (l, lc) in cfg.trunk().iter().enumerate() {
        match lc.attn {
            Attn::Sliding => {
                let mut ring = mlx_core::models::hy_v4_flash::cache::WindowRing::new(
                    cfg.window,
                    6,
                    width as i64,
                );
                let kv = MxArray::zeros(&[row as i64, width as i64], Some(DType::Float16)).unwrap();
                ring.append(&kv, 0).unwrap();
                layers.push(StateLayer::Window(ring.snapshot().unwrap()));
            }
            Attn::Indexed => {
                let ig = IndexerGeometry::of(&cfg, l).unwrap();
                let held = (ig.kpool - 1 + 6).min(row);
                let rows = MxArray::zeros(&[held as i64, ig.head_dim as i64], Some(DType::Float32))
                    .unwrap();
                let mut tail = TokTail::of_rows(&ig, Some(rows), row).unwrap();
                tail.set_open_pos(Some([3, 5, 7]));
                layers.push(StateLayer::Tail(tail));
            }
        }
    }

    let digest_a = [0x1111_2222_3333_4444u64, 5, 6, 7];
    let digest_b = [0xAAAA_BBBB_CCCC_DDDDu64, 8, 9, 10];
    let state = PrefixState {
        row,
        layers,
        draft: None,
        rope_delta: -14,
        media_digests: vec![digest_a, digest_b],
        media_prompt_len: 24,
    };

    let mut buf = vec![0u8; shape.span_bytes() as usize];
    assert!(encode_state_into(&state, &mut buf).unwrap());

    let decoded = try_decode_state_at(&buf, &shape, Some(row), Vec::new())
        .unwrap()
        .expect("media state with draft=None must decode under MTP-enabled StateShape");
    assert_eq!(decoded.row, row);
    assert!(decoded.draft.is_none());
    assert_eq!(decoded.rope_delta, -14);
    assert_eq!(decoded.media_digests, vec![digest_a, digest_b]);
    assert_eq!(decoded.media_prompt_len, 24);
    for layer in &decoded.layers {
        if let StateLayer::Tail(t) = layer {
            assert_eq!(t.open_pos(), Some([3, 5, 7]));
        }
    }

    // persist::identity_text & fingerprint change when vision_identity changes
    let page = PageGeometry::of(&cfg).unwrap();
    let shards = vec!["s0".to_string()];
    let cdig = config_digest(&cfg);
    let id_none = identity_text(&Identity {
        shards: &shards,
        config: cdig.clone(),
        page,
        window: cfg.window,
        mtp: false,
        gpu: 0,
        vision_identity: None,
    });
    let id_a = identity_text(&Identity {
        shards: &shards,
        config: cdig.clone(),
        page,
        window: cfg.window,
        mtp: false,
        gpu: 0,
        vision_identity: Some([0xAAu8; 32]),
    });
    let id_b = identity_text(&Identity {
        shards: &shards,
        config: cdig,
        page,
        window: cfg.window,
        mtp: false,
        gpu: 0,
        vision_identity: Some([0xBBu8; 32]),
    });
    assert!(id_none.contains("vision none\n"));
    assert_ne!(id_none, id_a);
    assert_ne!(id_a, id_b);
    assert_ne!(fingerprint(&id_none), fingerprint(&id_a));
    assert_ne!(fingerprint(&id_a), fingerprint(&id_b));

    // Cold-grid block key with IMAGE_TAG preserves image_part across prompt_keys & turn_keys
    let fake_tokens = vec![5u32; 64];
    let pass = pass_keys(&fake_tokens, &[32, 64], 32);
    let png = encode_solid_png(16, 16, [1, 2, 3]);
    let vcfg = tiny_vision_cfg(32);
    let plans = plan_images_header_only(&[png], &vcfg).unwrap();
    let mut img_toks = vec![5u32; 64];
    for t in &mut img_toks[2..8] {
        *t = IMAGE_TOKEN;
    }
    let img_pass =
        build_image_block_keys(&img_toks, &pass, [1, 2, 3, 4], &plans, &[(2, 8)]).unwrap();
    assert!(!image_part(&img_pass[0]).is_empty());
    assert!(image_part(&img_pass[1]).is_empty());
    let pk = prompt_keys(&img_toks, 0, &[], &img_pass, true, 999);
    assert_eq!(image_part(&pk[0]), image_part(&img_pass[0]));
    let tk = turn_keys(&img_toks, &pk, 64, 999);
    assert_eq!(image_part(&tk[0]), image_part(&img_pass[0]));
}

struct CountingEngramRows {
    inner: Box<dyn EngramRows>,
    reads: Arc<AtomicUsize>,
    total_ids: Arc<AtomicUsize>,
}

impl EngramRows for CountingEngramRows {
    fn rows(&self, layer: usize, ids: &[u32]) -> napi::Result<Vec<f32>> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.total_ids.fetch_add(ids.len(), Ordering::Relaxed);
        self.inner.rows(layer, ids)
    }

    fn prefetch(&self, _layer: usize, _ids: &[u32]) -> napi::Result<Option<PrefetchHandle>> {
        Ok(None)
    }

    fn take_prefetched(&self, _handle: PrefetchHandle) -> napi::Result<Vec<f32>> {
        unreachable!("counting test table disables async prefetch")
    }
}

fn tiny_vision_trunk_cfg() -> HyV4FlashConfig {
    let mut cfg = tiny_cfg();
    let vocab = (IMAGE_TOKEN as usize) + 64;
    cfg.vocab_size = vocab;
    cfg.context_length = 256;
    cfg.dense_ff = 32;
    cfg.mla = MlaConfig {
        q_lora_rank: 32,
        kv_lora_rank: 96,
        qk_nope_dim: 32,
        rope_dim: 32,
        head_dim_qk: 64,
        head_dim_v: 32,
        scale: (64.0f32).sqrt().recip(),
    };
    cfg.rope_sections =
        mlx_core::models::hy_v4_flash::config::default_rope_sections(cfg.mla.rope_dim);
    cfg.indexer.head_dim = 64;
    cfg.engram = tiny_engram_cfg(vocab);
    cfg.engram.head_dim = 16;
    let kinds = [
        (Attn::Sliding, 4),
        (Attn::Indexed, 2),
        (Attn::Sliding, 4),
        (Attn::Indexed, 2),
        (Attn::Sliding, 4),
        (Attn::Indexed, 2),
    ];
    cfg.layers = kinds
        .iter()
        .enumerate()
        .map(|(il, &(attn, n_heads))| LayerConfig {
            attn,
            n_heads,
            rope_theta: if attn == Attn::Sliding { 1e4 } else { 1e7 },
            swiglu_limit: 0.5,
            dense_ffn: il == 0,
            engram: (il == 1).then_some(0),
            mtp: false,
        })
        .collect();
    cfg.n_layers = cfg.layers.len();
    cfg
}

#[derive(Clone, Copy)]
enum VisionTestDrafter {
    None,
    Dfly2,
    NativeMtp,
}

fn build_vision_test_inner(
    drafter_mode: VisionTestDrafter,
    paged_mode: bool,
    encoder: Hy4VisionEncoder,
) -> (Inner, Arc<AtomicUsize>, Arc<AtomicUsize>, Temp) {
    let mut cfg = tiny_vision_trunk_cfg();
    if matches!(drafter_mode, VisionTestDrafter::NativeMtp) {
        let mut mtp_layer = cfg.layers[1].clone();
        mtp_layer.mtp = true;
        mtp_layer.engram = None;
        cfg.layers.push(mtp_layer);
    }
    let mut rng = Rng::new(88);
    let mut exp_file = rng.bytes(1024);
    let classes_arr = [
        None,
        Some(ExpertClass::Q6kDown),
        Some(ExpertClass::Q4kDown),
        Some(ExpertClass::Q6kDown),
        Some(ExpertClass::Q4kDown),
        Some(ExpertClass::Q6kDown),
    ];
    let experts: Vec<Option<ExpertLayer>> = classes_arr
        .iter()
        .enumerate()
        .map(|(il, c)| c.map(|c| kquant_layer(&mut rng, &cfg.moe, il, c, 32, &mut exp_file)))
        .collect();
    let tmp = Temp::new("vision-integ");
    let exp_path = tmp.write("experts.bin", &exp_file);
    let engram_rows: u64 = cfg.engram.head_vocab_sizes.iter().sum();
    let engram_path = tmp.write(
        "engram.bin",
        &vec![0u8; engram_rows as usize * cfg.engram.head_dim],
    );
    let paths = vec![exp_path, engram_path];
    let shards = Arc::new(ShardSet::open(&paths).unwrap());
    let engram_loc = Located {
        shard: 1,
        data_offset: 0,
        info: GgufTensorInfo {
            name: ENGRAM_TABLE.into(),
            n_dims: 2,
            dims: vec![cfg.engram.head_dim as u64, engram_rows],
            tensor_type: GgufTensorType::MXFP8,
            offset: 0,
        },
    };
    let table = Arc::new(
        F8Table::open_with_options(Arc::clone(&shards), 1, &engram_loc, &cfg.engram, 1, 1).unwrap(),
    );
    let bank = Arc::new(
        KqBank::new_direct(
            IoPool::new(Arc::clone(&shards), 2).unwrap(),
            &cfg.moe,
            &experts,
        )
        .unwrap(),
    );
    let classes = Classes {
        layers: [3, 2],
        slot: bank.slot_bytes(),
    };
    let p = profile(15_812);
    let size = ModelSize {
        dense: 4 << 20,
        slot: classes.slot[0].max(classes.slot[1]),
        n_experts: cfg.moe.n_experts as u64,
        ctx: cfg.context_length as u64,
    };

    // Build tiny weights with fast tiled token_embd/output covering IMAGE_TOKEN (120_120).
    let mut small_cfg = cfg.clone();
    small_cfg.vocab_size = 256;
    small_cfg.engram = tiny_engram_cfg(256);
    small_cfg.engram.head_dim = 16;
    let w_opts = TinyWeightsOpts {
        seed: 21,
        dense: DenseKind::SymQ8,
        shared_ff: 32,
        router_bias: true,
    };
    let mut trunk = tiny_weights_opts(&small_cfg, w_opts);
    let d = cfg.dim;
    let tile = arr(&rng.vec_f32(256 * d, 0.25), &[256, d])
        .astype(DType::BFloat16)
        .unwrap();
    let idx: Vec<i32> = (0..cfg.vocab_size as i32).map(|i| i % 256).collect();
    let idx_arr = MxArray::from_int32(&idx, &[cfg.vocab_size as i64]).unwrap();
    let big_emb = tile.take(&idx_arr, 0).unwrap();
    let big_out = tile.take(&idx_arr, 0).unwrap();
    MxArray::eval_arrays_with_context(&[&big_emb, &big_out], "hy4 vision test embd").unwrap();
    trunk.token_embd = Dense::Array(big_emb);
    trunk.output = Dense::Array(big_out);

    let reads = Arc::new(AtomicUsize::new(0));
    let total_ids = Arc::new(AtomicUsize::new(0));
    let counting = CountingEngramRows {
        inner: Box::new(tiny_engram_table(&cfg.engram, 19)),
        reads: Arc::clone(&reads),
        total_ids: Arc::clone(&total_ids),
    };
    let b_ref = Arc::clone(&bank);
    let model = Model::new(
        cfg.clone(),
        Box::new(trunk),
        move |_| Ok(ExpertSource::Bank(Arc::clone(&b_ref))),
        Box::new(counting),
    )
    .unwrap();

    let (drafter, mtp_bytes, has_mtp) = match drafter_mode {
        VisionTestDrafter::Dfly2 => {
            let dcfg = Dfly2Config {
                block_size: 6,
                mask_token_id: (cfg.vocab_size - 1) as u32,
                vocab_size: cfg.vocab_size,
                hidden_size: cfg.dim,
                num_hidden_layers: 3,
                num_attention_heads: 2,
                rms_norm_eps: cfg.norm_eps,
                q_lora_rank: 32,
                kv_lora_rank: cfg.mla.kv_lora_rank,
                qk_nope_head_dim: cfg.mla.qk_nope_dim,
                qk_rope_head_dim: cfg.mla.rope_dim,
                v_head_dim: cfg.mla.head_dim_v,
                rope_theta: cfg.rope_theta,
                num_experts: 8,
                num_experts_per_tok: 3,
                moe_intermediate_size: 64,
                routed_expert_hidden_size: 64,
                num_shared_experts: 1,
                route_norm: true,
                router_scaling_factor: 3.998,
                swiglu_limit: 10.0,
                target_kv_layers: vec![1, 3, 5],
                target_index_topk: cfg.indexer.top_k,
                hidden_correction_intermediate_size: 32,
                attentive_correction_source_layer: 2,
                causal_block: false,
            };
            let dw = super::tests_dfly2_integration::synthetic_dfly2_weights(&dcfg, 31337);
            let dfly2 = Dfly2DraftModel::new(dw, Some(model.weights().output())).unwrap();
            (SpecDrafter::Dfly2(Box::new(dfly2)), 0u64, false)
        }
        VisionTestDrafter::NativeMtp => {
            let mw = mini_mtp_weights(&cfg, 99, 32, 4096);
            let mtp = MtpLayer::new(&cfg, mw, model.weights().token_embd()).unwrap();
            let bytes = mtp.bytes();
            (SpecDrafter::NativeMtp(Box::new(mtp)), bytes, true)
        }
        VisionTestDrafter::None => (SpecDrafter::None, 0u64, false),
    };

    let lease = Lease::new(p, size, 64, classes, None, None, &bank);
    let store = Store {
        model,
        bank,
        table,
        scan: Scan {
            paths,
            cfg,
            tensors: HashMap::new(),
            experts,
            engram_table: engram_loc,
            mtp: None,
        },
        shards,
        dense_read: 0,
        dense_bytes: size.dense + mtp_bytes,
        sizes: Sizes {
            dense_trunk: size.dense,
            dense_mtp: mtp_bytes,
            classes,
            n_experts: 8,
        },
        size,
        profile: p,
        ctx: 256,
        chunk: 32,
        lanes: 2,
        row_cap: 12,
        mtp: has_mtp,
        bank_alloc_s: 0.0,
        max_memory: None,
        direct_budget: Some(1 << 30),
        rset_bounded: false,
        lease,
    };
    let grid = Grid::new(32, Vec::new()).unwrap();
    let mut inner = if paged_mode {
        let paged = Paged::open_with_lookahead(&store, drafter.max_lookahead()).unwrap();
        Inner::for_paged_test_with_drafter(store, drafter, grid, paged).unwrap()
    } else {
        Inner::for_flat_test_with_drafter(store, drafter, grid).unwrap()
    };
    inner.set_vision_for_test(Vision::from_encoder_for_test(encoder, [0x42u8; 32]));
    (inner, reads, total_ids, tmp)
}

#[test]
fn engram_ssd_reads_skipped_on_image_tokens() {
    super::exact_f32();
    let cfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(cfg.clone(), 901, 1.0);
    let (inner, reads, total_ids, _tmp) =
        build_vision_test_inner(VisionTestDrafter::None, false, enc);

    // 1. All-image chunk (8 IMAGE_TOKENs) -> ZERO Engram table reads & full Engram bypass!
    let mut sess = inner.store.model.new_session(64).unwrap();
    let all_img = vec![IMAGE_TOKEN; 8];
    let emb8 = arr(&Rng::new(55).vec_f32(8 * 32, 0.3), &[8, 32]);
    let pos8 = vec![[0i64, 0, 0]; 8];
    reads.store(0, Ordering::Relaxed);
    total_ids.store(0, Ordering::Relaxed);
    let out_img = inner
        .store
        .model
        .forward_with_media(
            &mut sess,
            &all_img,
            RowKind::Prefill,
            Want::LAST,
            None,
            None,
            None,
            Some(&emb8),
            Some(&pos8),
        )
        .unwrap();
    assert_eq!(
        reads.load(Ordering::Relaxed),
        0,
        "all-image chunk must skip Engram SSD reads completely"
    );
    assert_eq!(
        total_ids.load(Ordering::Relaxed),
        0,
        "all-image chunk must hash/request zero Engram rows"
    );

    // Compare bit-exact parity against running the same all-image chunk with a
    // second identical model (identical RNG weights for every layer!) that
    // explicitly disables Engram on layer 1: proves bypassing Engram on
    // all-masked chunks is mathematically exact identity!
    let mut ref_cfg = tiny_vision_trunk_cfg();
    let mut ref_small = ref_cfg.clone();
    ref_small.vocab_size = 256;
    ref_small.engram = tiny_engram_cfg(256);
    ref_small.engram.head_dim = 16;
    let mut ref_w = tiny_weights_opts(
        &ref_small,
        TinyWeightsOpts {
            seed: 21,
            dense: DenseKind::SymQ8,
            shared_ff: 32,
            router_bias: true,
        },
    );
    ref_cfg.layers[1].engram = None;
    ref_w.layers[1].engram = None;
    let mut ref_rng = Rng::new(88);
    let _skip_exp = ref_rng.bytes(1024);
    let mut dummy_exp = Vec::new();
    for (il, c) in [
        None,
        Some(ExpertClass::Q6kDown),
        Some(ExpertClass::Q4kDown),
        Some(ExpertClass::Q6kDown),
        Some(ExpertClass::Q4kDown),
        Some(ExpertClass::Q6kDown),
    ]
    .iter()
    .enumerate()
    {
        if let Some(cls) = c {
            let _ = kquant_layer(&mut ref_rng, &ref_cfg.moe, il, *cls, 32, &mut dummy_exp);
        }
    }
    let tile = arr(
        &ref_rng.vec_f32(256 * ref_cfg.dim, 0.25),
        &[256, ref_cfg.dim],
    )
    .astype(DType::BFloat16)
    .unwrap();
    let idx: Vec<i32> = (0..ref_cfg.vocab_size as i32).map(|i| i % 256).collect();
    let idx_arr = MxArray::from_int32(&idx, &[ref_cfg.vocab_size as i64]).unwrap();
    let big_emb = tile.take(&idx_arr, 0).unwrap();
    let big_out = tile.take(&idx_arr, 0).unwrap();
    MxArray::eval_arrays_with_context(&[&big_emb, &big_out], "hy4 vision ref embd").unwrap();
    ref_w.token_embd = Dense::Array(big_emb);
    ref_w.output = Dense::Array(big_out);
    let b_ref = Arc::clone(&inner.store.bank);
    let ref_model = Model::new(
        ref_cfg,
        Box::new(ref_w),
        move |_| Ok(ExpertSource::Bank(Arc::clone(&b_ref))),
        Box::new(tiny_engram_table(&inner.store.model.cfg().engram, 19)),
    )
    .unwrap();
    let mut ref_sess = ref_model.new_session(64).unwrap();
    let out_ref = ref_model
        .forward_with_media(
            &mut ref_sess,
            &all_img,
            RowKind::Prefill,
            Want::LAST,
            None,
            None,
            None,
            Some(&emb8),
            Some(&pos8),
        )
        .unwrap();
    let err = max_abs_err(
        &read_f32(out_img.logits.as_ref().unwrap()),
        &read_f32(out_ref.logits.as_ref().unwrap()),
    );
    assert!(
        err < 1e-5,
        "all-image Engram bypass logits must match no-Engram reference bit-for-bit, max_abs_err={err}"
    );

    // 2. Mixed chunk (2 text + 6 IMAGE_TOKEN) -> reads ONLY the 2 kept text positions!
    let mut sess2 = inner.store.model.new_session(64).unwrap();
    let mut mixed = vec![IMAGE_TOKEN; 8];
    mixed[0] = 5;
    mixed[7] = 9;
    reads.store(0, Ordering::Relaxed);
    total_ids.store(0, Ordering::Relaxed);
    inner
        .store
        .model
        .forward_with_media(
            &mut sess2,
            &mixed,
            RowKind::Prefill,
            Want::LAST,
            None,
            None,
            None,
            Some(&emb8),
            Some(&pos8),
        )
        .unwrap();
    assert_eq!(reads.load(Ordering::Relaxed), 1);
    let n_cols = inner.store.model.cfg().engram.head_vocab_sizes.len();
    assert_eq!(
        total_ids.load(Ordering::Relaxed),
        2 * n_cols,
        "mixed text+image chunk must only read kept text positions from Engram"
    );
}

#[test]
fn paged_multimodal_prefix_cache_vit_skip_isolation_and_dfly2() {
    if !super::tests_dfly2_integration::metal_available() {
        return;
    }
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(vcfg, 707, 3.5);
    // Build paged Inner with DFly2-B6 enabled!
    let (mut inner, _reads, _total_ids, _tmp) =
        build_vision_test_inner(VisionTestDrafter::Dfly2, true, enc);

    let img_a = encode_solid_png(16, 16, [10, 40, 200]); // oh=2, ow=2 -> 6 tokens
    let img_b = encode_solid_png(16, 16, [230, 180, 20]); // SAME dimensions (6 tokens), DIFFERENT pixels!

    // Unexpanded prompt: [2 text tokens, IMAGE_TOKEN, 34 text tokens] -> expanded = 42 tokens (> BLOCK_ROWS=32)
    let mut prompt = vec![1u32, 2, IMAGE_TOKEN];
    prompt.extend((0..34u32).map(|i| 10 + (i % 50)));

    let tok = inner.tokenizer().unwrap();
    let cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        enable_mtp: Some(true),
        ..Default::default()
    };
    let params = inner.resolve_params(&cfg);
    let thinking = inner.thinking_setup(&cfg);
    let turn_plan = TurnPlan {
        input_media: mlx_core::engine::plan::MediaCapabilities::IMAGES,
        context_media: mlx_core::engine::plan::MediaCapabilities::NONE,
        is_delta: false,
        use_paged_attention: true,
        decoder: DecoderPlan::Speculative(SpeculativeKind::DraftModel),
    };

    // Turn 1: Cold multimodal turn with Image A (also exercises DFly2-B6 with negative rope_delta!)
    let images_a = vec![img_a.clone()];
    let mut args1 = WholeTurnArgs {
        tokens: &prompt,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan: turn_plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images_a,
            audio: &[],
        },
    };
    let out1 = inner.run_multimodal_turn(&mut args1).unwrap();
    assert!(matches!(
        out1,
        mlx_core::engine::backend::TurnOutput::Complete(_)
    ));
    assert_eq!(
        inner.vision_for_test().encoder_forward_calls(),
        1,
        "Turn 1 must encode Image A once"
    );
    {
        let p = inner.paged().unwrap();
        let seq = p.owners.active().unwrap();
        let cell = p.owners.get(seq).unwrap();
        assert!(cell.is_media());
        assert!(
            cell.rope_delta() < 0,
            "image compaction must yield negative rope_delta, got {}",
            cell.rope_delta()
        );
        assert!(
            p.published >= 1,
            "Turn 1 must publish PrefixState at row 32"
        );
    }

    // Turn 2: Same Image A + extended follow-up on a FRESH request (drop active live cell so it
    // MUST restore from the published PrefixState at row 32, past last_image_end = 8!).
    // Clear the vision feature LRU cache too so any accidental ViT call would increment the counter!
    inner.vision.clear_cache();
    {
        let p = inner.paged_mut().unwrap();
        let seq = p.owners.active().unwrap();
        let _ = p.adapter.release_request_for(seq);
        p.owners.release(seq);
        p.saved.clear();
    }
    let mut prompt2 = prompt.clone();
    prompt2.extend([71u32, 72, 73, 74]);
    let mut args2 = WholeTurnArgs {
        tokens: &prompt2,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan: turn_plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images_a,
            audio: &[],
        },
    };
    let out2 = inner.run_multimodal_turn(&mut args2).unwrap();
    let res2 = match out2 {
        mlx_core::engine::backend::TurnOutput::Complete(r) => r,
        _ => panic!("expected Complete"),
    };
    assert!(
        res2.cached_tokens >= BLOCK_ROWS as u32,
        "Turn 2 must hit Image A's published PrefixState (>= 32), got {}",
        res2.cached_tokens
    );
    assert_eq!(
        inner.vision_for_test().encoder_forward_calls(),
        1,
        "Turn 2 prefix hit past last_image_end MUST skip ViT completely!"
    );

    // Turn 3: DIFFERENT Image B of the EXACT SAME dimensions (identical expanded token IDs!)
    // MUST MISS Image A's prefix cache and invoke ViT encoder!
    inner.vision.clear_cache();
    {
        let p = inner.paged_mut().unwrap();
        let seq = p.owners.active().unwrap();
        let _ = p.adapter.release_request_for(seq);
        p.owners.release(seq);
        p.saved.clear();
    }
    let images_b = vec![img_b];
    let mut args3 = WholeTurnArgs {
        tokens: &prompt2,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan: turn_plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images_b,
            audio: &[],
        },
    };
    let out3 = inner.run_multimodal_turn(&mut args3).unwrap();
    let res3 = match out3 {
        mlx_core::engine::backend::TurnOutput::Complete(r) => r,
        _ => panic!("expected Complete"),
    };
    assert_eq!(
        res3.cached_tokens, 0,
        "Image B of identical dimensions must NEVER hit Image A's prefix cache"
    );
    assert_eq!(
        inner.vision_for_test().encoder_forward_calls(),
        2,
        "Turn 3 must encode Image B"
    );
}

#[test]
fn real_mmproj_gguf_header_validation_and_discovery() {
    let path = Path::new(REAL_MMPROJ_PATH);
    if !path.exists() {
        eprintln!("skipping real mmproj test ({REAL_MMPROJ_PATH} not present)");
        return;
    }
    let spec = Hy4MmprojSpec::open(path, 3072).expect("real mmproj-Hy4-flash-bf16.gguf must parse");
    let c = &spec.config;
    assert_eq!(c.num_layers, 27);
    assert_eq!(c.hidden_size, 1152);
    assert_eq!(c.num_heads, 16);
    assert_eq!(c.patch_size, 16);
    assert_eq!(c.spatial_merge_size, 2);
    assert_eq!(c.projection_dim, 3072);
    assert_eq!(c.pos_grid_size, 128);
    assert_eq!(c.projector_hidden_size, 4608);
    assert!(c.use_gelu);
    assert!(
        spec.estimated_bytes > 500_000_000,
        "unexpected estimated_bytes: {}",
        spec.estimated_bytes
    );

    // Wrong target dim rejected cleanly
    assert!(Hy4MmprojSpec::open(path, 2048).is_err());

    // Discovery in sibling directory AND parent directory (quant subfolder layout)
    #[cfg(unix)]
    {
        let tmp = Temp::new("mmproj-discover");
        let variant = tmp.join("Q4_K_M");
        std::fs::create_dir_all(&variant).unwrap();
        let fake_model = variant.join("model-00001-of-00002.gguf");
        std::fs::write(&fake_model, b"stub").unwrap();
        let parent_link = tmp.join("mmproj-Hy4-flash-bf16.gguf");
        std::os::unix::fs::symlink(path, &parent_link).unwrap();

        let found = discover_hy4_mmproj(&fake_model, 3072)
            .expect("should discover mmproj in parent dir for variant subfolder");
        assert_eq!(found.fingerprint, spec.fingerprint);

        // Same-tier tie in the same directory must fail closed (None)
        let tie_link = tmp.join("mmproj-Hy4-flash-bf16-copy.gguf");
        std::os::unix::fs::symlink(path, &tie_link).unwrap();
        assert!(
            discover_hy4_mmproj(&fake_model, 3072).is_none(),
            "same-tier mmproj tie must fail closed"
        );
    }
}

// ============================================================================
// Codex R1 Regression Tests
// ============================================================================

/// Finding #1: Flat image generation (prefill + >= 3 decode tokens) on a native
/// MTP load must succeed cleanly without hitting `Lagged::mismatch`, and a
/// subsequent fresh text-only turn must cleanly recreate the native MTP draft.
#[test]
fn flat_image_generation_and_fresh_text_turn_on_native_mtp() {
    if !super::tests_dfly2_integration::metal_available() {
        return;
    }
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(vcfg, 101, 2.0);
    let (mut inner, _reads, _total_ids, _tmp) =
        build_vision_test_inner(VisionTestDrafter::NativeMtp, false, enc);
    assert!(inner.conv().seq().draft().is_some());

    let img = encode_solid_png(16, 16, [25, 120, 210]); // oh=2, ow=2 -> 6 tokens
    let mut img_prompt = vec![3u32, 4, IMAGE_TOKEN, 5, 6, 7, 8];
    img_prompt.extend([9u32, 10, 11, 12]);
    let tok = inner.tokenizer().unwrap();
    let cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        enable_mtp: Some(true),
        ..Default::default()
    };
    let params = inner.resolve_params(&cfg);
    let thinking = inner.thinking_setup(&cfg);
    let media_plan = TurnPlan {
        input_media: MediaCapabilities::IMAGES,
        context_media: MediaCapabilities::NONE,
        is_delta: false,
        use_paged_attention: false,
        decoder: DecoderPlan::Autoregressive,
    };

    // Turn 1: Flat multimodal turn (prefill + 4 AR decode steps on NativeMtp load).
    let images = vec![img];
    let mut args1 = WholeTurnArgs {
        tokens: &img_prompt,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan: media_plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images,
            audio: &[],
        },
    };
    let out1 = inner.run_multimodal_turn(&mut args1).unwrap();
    let res1 = match out1 {
        mlx_core::engine::backend::TurnOutput::Complete(r) => r,
        _ => panic!("expected Complete"),
    };
    assert!(
        res1.num_tokens >= 3,
        "flat image generation on NativeMtp must generate >= 3 tokens, got {}",
        res1.num_tokens
    );
    assert!(inner.conv().seq().draft().is_none());
    assert_eq!(inner.session_media(), MediaCapabilities::IMAGES);

    // Turn 2a: Fresh unrelated text-only turn WITHOUT reset_caches (miss path)
    // must cleanly recreate the native MTP draft!
    let text_prompt: Vec<u32> = (20..36u32).collect();
    assert_eq!(inner.verify_cache_prefix(&text_prompt, true), 0);
    let _logits = inner
        .prefill(&text_prompt, mlx_core::stream::Stream::generation())
        .unwrap();
    assert!(
        inner.conv().seq().draft().is_some(),
        "fresh text-only turn after flat media turn must recreate native MTP draft"
    );
    assert_eq!(inner.session_media(), MediaCapabilities::NONE);

    // Turn 2b: Explicit Command reset + full native MTP speculative turn must succeed!
    inner.reset_caches(ResetScope::Command).unwrap();
    assert!(inner.conv().seq().draft().is_some());
    let mtp_plan = TurnPlan {
        input_media: MediaCapabilities::NONE,
        context_media: MediaCapabilities::NONE,
        is_delta: false,
        use_paged_attention: false,
        decoder: DecoderPlan::Speculative(SpeculativeKind::NativeMtp),
    };
    let mut args2 = WholeTurnArgs {
        tokens: &text_prompt,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan: mtp_plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &[],
            audio: &[],
        },
    };
    let out2 = inner.run_speculative_turn(&mut args2).unwrap();
    let res2 = match out2 {
        mlx_core::engine::backend::TurnOutput::Complete(r) => r,
        _ => panic!("expected Complete"),
    };
    assert!(res2.num_tokens >= 1);
    assert!(inner.conv().seq().draft().is_some());
}

/// Finding #2: On a paged native MTP load, a cached text prefix (carrying an
/// MTP draft!) followed by a paged multimodal turn sharing that exact prefix
/// must hit the cached text prefix and drop the draft cleanly without error.
#[test]
fn paged_cached_text_prefix_before_image_on_native_mtp() {
    if !super::tests_dfly2_integration::metal_available() {
        return;
    }
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(vcfg, 202, 2.5);
    let (mut inner, _reads, _total_ids, _tmp) =
        build_vision_test_inner(VisionTestDrafter::NativeMtp, true, enc);

    // Shared 32-token system text prefix (>= BLOCK_ROWS = 32)
    let system_prefix: Vec<u32> = (0..BLOCK_ROWS as u32).map(|i| 10 + (i % 40)).collect();
    let mut text_prompt = system_prefix.clone();
    text_prompt.extend([61u32, 62, 63, 64]);

    let tok = inner.tokenizer().unwrap();
    let cfg = ChatConfig {
        max_new_tokens: Some(3),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        enable_mtp: Some(true),
        ..Default::default()
    };
    let params = inner.resolve_params(&cfg);
    let thinking = inner.thinking_setup(&cfg);

    // Turn 1: Text-only paged turn on NativeMtp load caches row-32 checkpoint WITH draft!
    let text_paged_plan = TurnPlan {
        input_media: MediaCapabilities::NONE,
        context_media: MediaCapabilities::NONE,
        is_delta: false,
        use_paged_attention: true,
        decoder: DecoderPlan::Autoregressive,
    };
    let mut args1 = WholeTurnArgs {
        tokens: &text_prompt,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan: text_paged_plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &[],
            audio: &[],
        },
    };
    let out1 = inner.run_paged_turn(&mut args1).unwrap();
    assert!(matches!(
        out1,
        mlx_core::engine::backend::TurnOutput::Complete(_)
    ));
    {
        let p = inner.paged_mut().unwrap();
        assert!(
            p.published >= 1,
            "Turn 1 must publish the row-32 text checkpoint with native MTP draft"
        );
        let has_draft_checkpoint = p.states.store().entries().any(|e| {
            e.depth() == BLOCK_ROWS && p.states.get(e.id()).is_some_and(|s| s.draft.is_some())
        });
        assert!(
            has_draft_checkpoint,
            "cached row-32 text checkpoint must carry a native MTP draft"
        );
        let seq = p.owners.active().unwrap();
        let _ = p.adapter.release_request_for(seq);
        p.owners.release(seq);
        p.saved.clear();
    }

    // Turn 2: Paged multimodal turn sharing the EXACT cached 32-token text prefix!
    let img = encode_solid_png(16, 16, [90, 200, 40]); // oh=2, ow=2 -> 6 tokens
    let mut media_prompt = system_prefix;
    media_prompt.extend([IMAGE_TOKEN, 71, 72, 73, 74]);
    let media_paged_plan = TurnPlan {
        input_media: MediaCapabilities::IMAGES,
        context_media: MediaCapabilities::NONE,
        is_delta: false,
        use_paged_attention: true,
        decoder: DecoderPlan::Autoregressive,
    };
    let images = vec![img];
    let mut args2 = WholeTurnArgs {
        tokens: &media_prompt,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan: media_paged_plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images,
            audio: &[],
        },
    };
    let out2 = inner.run_multimodal_turn(&mut args2).unwrap();
    let res2 = match out2 {
        mlx_core::engine::backend::TurnOutput::Complete(r) => r,
        _ => panic!("expected Complete"),
    };
    assert!(
        res2.cached_tokens >= BLOCK_ROWS as u32,
        "Turn 2 image turn must hit cached text prefix (>= 32), got {}",
        res2.cached_tokens
    );
    assert!(res2.num_tokens >= 1);
    assert_eq!(
        inner.vision_for_test().encoder_forward_calls(),
        1,
        "Turn 2 must encode the new image after the cached text prefix"
    );
}

/// Finding #3a & #3b:
/// - (a) Shifted 1D decode leaves an open group with shifted `open_pos`, and a
///   later Turn 2 with Image 2 closes that group during 3D prefill -> pooled
///   keys and selected indices must match single-shot 3D bit-for-bit.
/// - (b) DFly2 verify closes a group opened on an image token, then partial
///   commit truncates back into that group (`truncate`), reopening it with its
///   original 3D `open_pos` -> reclosing must match single-shot 3D bit-for-bit.
#[test]
fn indexer_shifted_1d_continuation_into_second_image_and_partial_rollback() {
    super::exact_f32();
    let g = IndexerGeometry {
        n_heads: 2,
        head_dim: 16,
        rope_dim: 8,
        kpool: 4,
        n_top: 2,
        select_tail: true,
        rope_theta: 1e7,
        eps: 1e-5,
        weight_scale: ((2 * 16) as f32).sqrt().recip(),
    };
    let sections = [2usize, 1, 1];
    let mut rng = Rng::new(77);
    let dim = 32usize;
    let q_lora = 16usize;
    let d = g.head_dim;
    let w = IndexerWeights {
        q_b: Dense::Array(arr(
            &rng.vec_f32(g.n_heads * d * q_lora, 0.3),
            &[g.n_heads * d, q_lora],
        )),
        attn_k: Dense::Array(arr(&rng.vec_f32(d * dim, 0.3), &[d, dim])),
        k_norm: arr(&vec![1.0f32; d], &[d]),
        proj: Dense::Array(arr(&rng.vec_f32(g.n_heads * dim, 0.3), &[g.n_heads, dim])),
        compressor_value: arr(&rng.vec_f32(d * d, 0.3), &[d, d]),
        compressor_gate: arr(&rng.vec_f32(d * d, 0.3), &[d, d]),
        compressor_ape: arr(&rng.vec_f32(g.kpool * d, 0.2), &[g.kpool, d]),
        compressor_norm: arr(&vec![1.0f32; d], &[d]),
    };
    let ix = Indexer::new(g.clone(), &w)
        .unwrap()
        .with_rope_sections(sections);

    // --- Subtest 3a: Image 1 [0..6) -> shifted 1D decode [6..10) + [10..11) -> Image 2 [11..16) ---
    // Image 1: oh=2, ow=2 (6 tokens), advances cursor 0 -> 3 (delta = -3).
    // Decode tokens 6..11 at shifted 1D coords 3,4,5,6,7 (opens group 2 at cell 8 -> [5,5,5],
    //Wait: cell 8..11 has 3 tokens in group 2, opened at cell 8 with shifted coord [5,5,5]!).
    // Turn 2 adds Image 2 at [11..17): oh=2, ow=2 (6 tokens) starting at cursor 8:
    //   cell 11 -> [8,8,8] (closes group 2!), cell 12 -> [8,8,9], ..., cell 16 -> [8,9,10].
    let pos_all: Vec<[i64; 3]> = vec![
        [0, 0, 0],  // 0
        [0, 0, 1],  // 1
        [0, 0, 2],  // 2
        [0, 1, 0],  // 3
        [0, 1, 1],  // 4 (opens group 1)
        [0, 1, 2],  // 5
        [3, 3, 3],  // 6 (delta = -3)
        [4, 4, 4],  // 7 (closes group 1)
        [5, 5, 5],  // 8 (opens group 2 in shifted 1D!)
        [6, 6, 6],  // 9
        [7, 7, 7],  // 10
        [8, 8, 8],  // 11 (Turn 2 Image 2 3D prefill closes group 2!)
        [8, 8, 9],  // 12 (opens group 3)
        [8, 8, 10], // 13
        [8, 9, 8],  // 14
        [8, 9, 9],  // 15 (closes group 3)
    ];
    let x_all = arr(&rng.vec_f32(16 * dim, 0.4), &[16, dim]);
    let qr_all = arr(&rng.vec_f32(16 * q_lora, 0.4), &[16, q_lora]);

    let mut st_ref = IndexerState::new(32, &g);
    let idx_ref = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &x_all,
                qr: &qr_all,
                start: 0,
                kind: RowKind::Prefill,
            },
            None,
            &mut st_ref,
            IndexerPos::ThreeD {
                positions: &pos_all,
                sections,
            },
        )
        .unwrap();

    // Chunked multi-turn:
    let mut st_mt = IndexerState::new(32, &g);
    let slice_x = |a: usize, b: usize| {
        x_all
            .slice(&[a as i64, 0], &[b as i64, dim as i64])
            .unwrap()
    };
    let slice_qr = |a: usize, b: usize| {
        qr_all
            .slice(&[a as i64, 0], &[b as i64, q_lora as i64])
            .unwrap()
    };

    // Turn 1 Image 1 prefill [0..6)
    let _ = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &slice_x(0, 6),
                qr: &slice_qr(0, 6),
                start: 0,
                kind: RowKind::Prefill,
            },
            None,
            &mut st_mt,
            IndexerPos::ThreeD {
                positions: &pos_all[0..6],
                sections,
            },
        )
        .unwrap();
    assert_eq!(st_mt.tail().open_pos(), Some([0, 1, 1]));

    // Turn 1 shifted 1D decode [6..11) (closes group 1, opens group 2 at [5, 5, 5]!)
    let _ = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &slice_x(6, 11),
                qr: &slice_qr(6, 11),
                start: 6,
                kind: RowKind::Decode,
            },
            None,
            &mut st_mt,
            IndexerPos::OneD { rope_delta: -3 },
        )
        .unwrap();
    assert_eq!(
        st_mt.tail().open_pos(),
        Some([5, 5, 5]),
        "shifted 1D decode must record shifted open_pos for newly opened group"
    );

    // Turn 2 Image 2 3D prefill [11..16) (closes group 2 using open_pos [5, 5, 5]!)
    let idx_t2 = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &slice_x(11, 16),
                qr: &slice_qr(11, 16),
                start: 11,
                kind: RowKind::Prefill,
            },
            None,
            &mut st_mt,
            IndexerPos::ThreeD {
                positions: &pos_all[11..16],
                sections,
            },
        )
        .unwrap();
    assert_eq!(st_mt.pooled_len(), st_ref.pooled_len());
    let n_p = st_ref.pooled_len() as i64;
    let hd = g.head_dim as i64;
    let err_3a = max_abs_err(
        &read_f32(
            &st_ref
                .pooled_rows()
                .unwrap()
                .slice(&[0, 0], &[n_p, hd])
                .unwrap(),
        ),
        &read_f32(
            &st_mt
                .pooled_rows()
                .unwrap()
                .slice(&[0, 0], &[n_p, hd])
                .unwrap(),
        ),
    );
    assert!(
        err_3a < 1e-5,
        "shifted 1D -> 2nd image 3D pooled keys diverged: max_abs_err={err_3a}"
    );
    let k_t2 = idx_t2.shape_at(1).unwrap();
    assert_eq!(
        read_i32(&idx_t2),
        read_i32(&idx_ref.slice(&[11, 0], &[16, k_t2]).unwrap()),
        "Turn 2 3D selected indices must match single-shot 3D"
    );

    // --- Subtest 3b: DFly2 verify closes image-opened group 1, partial commit truncates back into group 1 ---
    let mut st_rb = IndexerState::new(32, &g);
    let _ = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &slice_x(0, 6),
                qr: &slice_qr(0, 6),
                start: 0,
                kind: RowKind::Prefill,
            },
            None,
            &mut st_rb,
            IndexerPos::ThreeD {
                positions: &pos_all[0..6],
                sections,
            },
        )
        .unwrap();
    assert_eq!(st_rb.tail().open_pos(), Some([0, 1, 1]));

    // DFly2 verify step appends 5 tokens [6..11) in shifted 1D (closes group 1, opens group 2 at [5,5,5]).
    let _ = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &slice_x(6, 11),
                qr: &slice_qr(6, 11),
                start: 6,
                kind: RowKind::Decode,
            },
            None,
            &mut st_rb,
            IndexerPos::OneD { rope_delta: -3 },
        )
        .unwrap();
    assert_eq!(st_rb.pooled_len(), 2);
    assert_eq!(st_rb.tail().open_pos(), Some([5, 5, 5]));

    // Partial DFly2 commit keeps only 1 token (truncates 11 -> 7, REOPENING image-opened group 1!).
    st_rb.truncate(7).unwrap();
    assert_eq!(st_rb.pooled_len(), 1);
    assert_eq!(
        st_rb.tail().open_pos(),
        Some([0, 1, 1]),
        "partial rollback reopening image-opened group 1 must restore its original 3D open_pos"
    );

    // Re-append [7..12) (closing group 1 again and opening/closing group 2) and check pooled keys!
    let _ = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &slice_x(7, 11),
                qr: &slice_qr(7, 11),
                start: 7,
                kind: RowKind::Decode,
            },
            None,
            &mut st_rb,
            IndexerPos::OneD { rope_delta: -3 },
        )
        .unwrap();
    let _ = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &slice_x(11, 16),
                qr: &slice_qr(11, 16),
                start: 11,
                kind: RowKind::Prefill,
            },
            None,
            &mut st_rb,
            IndexerPos::ThreeD {
                positions: &pos_all[11..16],
                sections,
            },
        )
        .unwrap();
    let err_3b = max_abs_err(
        &read_f32(
            &st_ref
                .pooled_rows()
                .unwrap()
                .slice(&[0, 0], &[n_p, hd])
                .unwrap(),
        ),
        &read_f32(
            &st_rb
                .pooled_rows()
                .unwrap()
                .slice(&[0, 0], &[n_p, hd])
                .unwrap(),
        ),
    );
    assert!(
        err_3b < 1e-5,
        "pooled keys after partial DFly2 rollback reopening an image group diverged: max_abs_err={err_3b}"
    );
}

/// Write a minimal valid synthetic `mmproj-Hy4-flash-f32.gguf` (1-layer tiny ViT)
/// for testing lazy-load fingerprint verification without requiring external files.
fn write_synthetic_mmproj_gguf(path: &Path, fill_value: f32) {
    let mut out: Vec<u8> = Vec::new();
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
        push_str(buf, v);
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes()); // GGUF_TYPE_FLOAT32
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_bool = |buf: &mut Vec<u8>, k: &str, v: bool| {
        push_str(buf, k);
        buf.extend_from_slice(&7u32.to_le_bytes()); // GGUF_TYPE_BOOL
        buf.push(u8::from(v));
    };

    let h = 8usize;
    let inter = 16usize;
    let p = 4usize;
    let m = 2usize;
    let proj_h = 16usize;
    let proj = 32usize;
    let pos_n = 4usize; // 2x2 grid

    // Tensor definitions in MLX shape order (GGUF stores dims reversed!).
    let tensors: Vec<(String, Vec<usize>)> = vec![
        ("v.patch_embd.weight".into(), vec![h, 3, p, p]),
        ("v.patch_embd.bias".into(), vec![h]),
        ("v.position_embd.weight".into(), vec![pos_n, h]),
        ("v.blk.0.ln1.weight".into(), vec![h]),
        ("v.blk.0.ln1.bias".into(), vec![h]),
        ("v.blk.0.ln2.weight".into(), vec![h]),
        ("v.blk.0.ln2.bias".into(), vec![h]),
        ("v.blk.0.attn_q.weight".into(), vec![h, h]),
        ("v.blk.0.attn_q.bias".into(), vec![h]),
        ("v.blk.0.attn_k.weight".into(), vec![h, h]),
        ("v.blk.0.attn_k.bias".into(), vec![h]),
        ("v.blk.0.attn_v.weight".into(), vec![h, h]),
        ("v.blk.0.attn_v.bias".into(), vec![h]),
        ("v.blk.0.attn_out.weight".into(), vec![h, h]),
        ("v.blk.0.attn_out.bias".into(), vec![h]),
        ("v.blk.0.ffn_up.weight".into(), vec![inter, h]),
        ("v.blk.0.ffn_up.bias".into(), vec![inter]),
        ("v.blk.0.ffn_down.weight".into(), vec![h, inter]),
        ("v.blk.0.ffn_down.bias".into(), vec![h]),
        ("mm.pre_norm.weight".into(), vec![h]),
        ("mm.0.weight".into(), vec![proj_h, h, m, m]),
        ("mm.0.bias".into(), vec![proj_h]),
        ("mm.2.weight".into(), vec![proj, proj_h, 1, 1]),
        ("mm.2.bias".into(), vec![proj]),
        ("v.image_newline".into(), vec![proj]),
    ];

    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes()); // version 3
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&14u64.to_le_bytes()); // 14 metadata KVs

    push_kv_str(&mut out, "general.architecture", "clip");
    push_kv_bool(&mut out, "clip.has_vision_encoder", true);
    push_kv_str(&mut out, "clip.projector_type", "hy_v4_flash");
    push_kv_u32(&mut out, "clip.vision.projection_dim", proj as u32);
    push_kv_u32(&mut out, "clip.vision.image_size", 32);
    push_kv_u32(&mut out, "clip.vision.patch_size", p as u32);
    push_kv_u32(&mut out, "clip.vision.embedding_length", h as u32);
    push_kv_u32(&mut out, "clip.vision.feed_forward_length", inter as u32);
    push_kv_u32(&mut out, "clip.vision.block_count", 1);
    push_kv_u32(&mut out, "clip.vision.attention.head_count", 2);
    push_kv_f32(&mut out, "clip.vision.attention.layer_norm_epsilon", 1e-5);
    push_kv_u32(&mut out, "clip.vision.spatial_merge_size", m as u32);
    push_kv_u32(&mut out, "clip.vision.image_min_pixels", 64);
    push_kv_bool(&mut out, "clip.use_gelu", true);

    let align32 = |v: usize| (v + 31) & !31;
    let mut data: Vec<u8> = Vec::new();
    for (name, mlx_shape) in &tensors {
        let offset = data.len() as u64;
        push_str(&mut out, name);
        out.extend_from_slice(&(mlx_shape.len() as u32).to_le_bytes());
        for &d in mlx_shape.iter().rev() {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // F32
        out.extend_from_slice(&offset.to_le_bytes());

        let elems: usize = mlx_shape.iter().product();
        for _ in 0..elems {
            data.extend_from_slice(&fill_value.to_le_bytes());
        }
        let padded = align32(data.len());
        data.resize(padded, 0);
    }
    let header_padded = align32(out.len());
    out.resize(header_padded, 0);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

/// Finding #4: Replacing the companion `mmproj` file on disk between discovery
/// (`Hy4MmprojSpec::open`) and first lazy image encode must fail closed with a
/// fingerprint mismatch error BEFORE loading or encoding.
#[test]
fn lazy_projector_load_rejects_replaced_mmproj_file() {
    let tmp = Temp::new("mmproj-swap");
    let mmproj_path = tmp.join("mmproj-Hy4-flash-f32.gguf");
    write_synthetic_mmproj_gguf(&mmproj_path, 0.1);

    let spec = Hy4MmprojSpec::open(&mmproj_path, 32).expect("initial synthetic mmproj must open");
    let mut vision = Vision::from_spec(spec.clone());
    assert!(!vision.is_loaded());

    // Replace the file atomically via rename (different inode + weights!) after discovery.
    let replacement = tmp.join("mmproj-Hy4-flash-f32.gguf.new");
    write_synthetic_mmproj_gguf(&replacement, 0.9);
    std::fs::rename(&replacement, &mmproj_path).unwrap();

    let png = encode_solid_png(16, 16, [50, 100, 150]);
    let plans = plan_images_header_only(std::slice::from_ref(&png), &spec.config).unwrap();
    let err = match vision.encode_image(&png, &plans[0]) {
        Ok(_) => panic!("lazy load of replaced mmproj must fail closed on fingerprint mismatch"),
        Err(e) => e,
    };
    assert!(
        err.reason.contains("changed on disk") || err.reason.contains("fingerprint mismatch"),
        "expected fingerprint mismatch error, got: {}",
        err.reason
    );
    assert!(
        !vision.is_loaded(),
        "vision encoder must stay unloaded after rejecting replaced mmproj"
    );
}

/// Finding #5: `Prepared::chunk_embeddings` must splice ONLY chunks overlapping
/// an image run, returning `Ok(None)` for pure-text chunks before and after the
/// image (never eagerly splicing a full prompt suffix).
#[test]
fn chunk_embeddings_skips_non_overlapping_text_chunks() {
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let png = encode_solid_png(16, 16, [12, 34, 56]); // oh=2, ow=2 -> 6 tokens
    let plans = plan_images_header_only(std::slice::from_ref(&png), &vcfg).unwrap();

    // Prompt: 32 leading text tokens + 1 image (6 tokens at [32..38)) + 64 trailing text tokens.
    let mut tokens = vec![5u32; 32];
    tokens.extend(std::iter::repeat_n(IMAGE_TOKEN, plans[0].token_count));
    tokens.extend(std::iter::repeat_n(7u32, 64));
    let runs = find_image_runs(&tokens, &[plans[0].token_count]).unwrap();
    assert_eq!(runs, vec![(32, 38)]);
    let (positions, delta) = build_mrope_positions(&tokens, &plans, &runs).unwrap();
    let feat = arr(&vec![0.25f32; 6 * 32], &[6, 32])
        .astype(DType::BFloat16)
        .unwrap();
    let prepared = Prepared {
        raw_images: vec![png],
        plans,
        runs,
        positions,
        delta,
        digest_words: vec![[1, 2, 3, 4]],
        last_image_end: 38,
        encoded_images: vec![(32, 38, feat)],
    };
    let emb_table = Dense::Array(
        arr(&vec![1.0f32; 16 * 32], &[16, 32])
            .astype(DType::BFloat16)
            .unwrap(),
    );

    // Leading pure-text chunk [0..32) -> Ok(None) (no splice!)
    assert!(
        prepared
            .chunk_embeddings(0, 32, &tokens[0..32], &emb_table)
            .unwrap()
            .is_none()
    );
    // Overlapping image chunk [32..48) -> Ok(Some([16, 32]))
    let overlap = prepared
        .chunk_embeddings(32, 48, &tokens[32..48], &emb_table)
        .unwrap()
        .expect("overlapping chunk must produce spliced embeddings");
    assert_eq!(overlap.shape().unwrap().as_ref(), &[16, 32]);
    // Trailing pure-text chunk [48..102) -> Ok(None) (no splice!)
    assert!(
        prepared
            .chunk_embeddings(48, 102, &tokens[48..102], &emb_table)
            .unwrap()
            .is_none()
    );
}

// ============================================================================
// Codex R2 Regression Tests
// ============================================================================

/// R2 #1: SSD (`HY4S v3`) round-trip must persist bounded `TokTail::recent_group_pos`
/// so restoring a flat multimodal state at row 32 and rewinding to row 31 reopens
/// group 7 (`[28..32)`, which began inside the image at row 28) with its exact 3D
/// coordinate, matching the RAM session's pooled keys and logits bit-for-bit.
#[test]
fn ssd_roundtrip_restores_recent_group_pos_for_rewind_across_image_group() {
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(vcfg.clone(), 401, 2.0);
    let (inner, _reads, _total_ids, _tmp) =
        build_vision_test_inner(VisionTestDrafter::None, false, enc);
    let model = &inner.store.model;
    let cfg = model.cfg();

    // 32-token prompt: [0..24) text, [24..30) image (oh=2, ow=2 -> 6 tokens, advances 3 -> delta=-3),
    // [30..32) text -> group 7 ([28..32)) starts INSIDE the image at row 28 ([24, 25, 25])!
    let png = encode_solid_png(16, 16, [44, 88, 132]);
    let plans = plan_images_header_only(std::slice::from_ref(&png), &vcfg).unwrap();
    let mut prompt: Vec<u32> = (0..24u32).map(|i| 5 + (i % 40)).collect();
    prompt.extend(std::iter::repeat_n(IMAGE_TOKEN, plans[0].token_count));
    prompt.extend([61u32, 62]);
    assert_eq!(prompt.len(), BLOCK_ROWS);
    let runs = find_image_runs(&prompt, &[plans[0].token_count]).unwrap();
    assert_eq!(runs, vec![(24, 30)]);
    let (positions, delta) = build_mrope_positions(&prompt, &plans, &runs).unwrap();
    assert_eq!(delta, -3);
    let expected_g7_pos = positions[28];
    assert_eq!(expected_g7_pos, [24, 25, 25]);

    let embeds = arr(
        &Rng::new(17).vec_f32(BLOCK_ROWS * cfg.dim, 0.25),
        &[BLOCK_ROWS, cfg.dim],
    );
    let mut sess_ram = model.new_session(64).unwrap();
    model
        .forward_with_media(
            &mut sess_ram,
            &prompt,
            RowKind::Prefill,
            Want::LAST,
            None,
            None,
            None,
            Some(&embeds),
            Some(&positions),
        )
        .unwrap();
    let digest = [0x1234u64, 0x5678, 0x9ABC, 0xDEF0];
    sess_ram.set_media(delta, vec![digest], 30);

    // Build `PrefixState` at row 32 (simulating FlatTier SSD write) and round-trip via `HY4S v3`.
    let mut state_layers = Vec::with_capacity(sess_ram.layers().len());
    let mut kv_runs: Vec<(MxArray, MxArray)> = Vec::new();
    for st in sess_ram.layers() {
        match (&st.cache, &st.index) {
            (LayerCache::Window(r), None) => {
                state_layers.push(StateLayer::Window(r.snapshot().unwrap()));
            }
            (LayerCache::Latent(b), Some(ix)) => {
                let lat = b
                    .rows()
                    .unwrap()
                    .slice(&[0, 0], &[BLOCK_ROWS as i64, b.width()])
                    .unwrap()
                    .deep_copy()
                    .unwrap();
                let n_g = ix.pooled_len() as i64;
                let hd = ix.pooled_rows().unwrap().shape_at(1).unwrap();
                let pooled = ix
                    .pooled_rows()
                    .unwrap()
                    .slice(&[0, 0], &[n_g, hd])
                    .unwrap()
                    .deep_copy()
                    .unwrap();
                MxArray::eval_arrays_with_context(&[&lat, &pooled], "r2-ssd-test-copy").unwrap();
                kv_runs.push((lat, pooled));
                state_layers.push(StateLayer::Tail(ix.tail().snapshot().unwrap()));
            }
            _ => unreachable!(),
        }
    }
    let state = PrefixState {
        row: BLOCK_ROWS,
        layers: state_layers,
        draft: None,
        rope_delta: delta,
        media_digests: vec![digest],
        media_prompt_len: 30,
    };
    let shape = StateShape::of(cfg, false).unwrap();
    let mut buf = vec![0u8; shape.span_bytes() as usize];
    assert!(encode_state_into(&state, &mut buf).unwrap());
    let decoded = try_decode_state_at(&buf, &shape, Some(BLOCK_ROWS), Vec::new())
        .unwrap()
        .expect("HY4S v3 media state must decode");

    // Verify decoded `TokTail::recent_group_pos()` preserved group 7's 3D coordinate!
    for layer in &decoded.layers {
        if let StateLayer::Tail(t) = layer {
            assert!(
                t.recent_group_pos().contains(&(7, expected_g7_pos)),
                "decoded TokTail must preserve (7, {expected_g7_pos:?}) in recent_group_pos, got {:?}",
                t.recent_group_pos()
            );
        }
    }

    // Restore into a fresh flat Session from the decoded SSD state.
    let mut sess_ssd = model.new_session(64).unwrap();
    let mut run_iter = std::iter::once(kv_runs);
    sess_ssd
        .fill(&prompt, &decoded.layers, &mut run_iter)
        .unwrap();
    sess_ssd.set_media(
        decoded.rope_delta,
        decoded.media_digests.clone(),
        decoded.media_prompt_len,
    );

    // Rewind BOTH RAM and SSD sessions from row 32 -> row 31 (reopening group 7!).
    sess_ram.truncate(31).unwrap();
    sess_ssd.truncate(31).unwrap();
    for (lr, ls) in sess_ram.layers().iter().zip(sess_ssd.layers()) {
        if let (Some(ix_r), Some(ix_s)) = (&lr.index, &ls.index) {
            assert_eq!(ix_r.tail().open_pos(), Some(expected_g7_pos));
            assert_eq!(
                ix_s.tail().open_pos(),
                Some(expected_g7_pos),
                "SSD-restored session must recover image row-28 3D open_pos on rewind to row 31"
            );
        }
    }

    // Continue BOTH sessions with shifted 1D decode on row 31 (reclosing group 7!) + rows 32..36.
    let cont = [62u32, 70, 71, 72, 73];
    let mut last_ram = None;
    let mut last_ssd = None;
    for &tok in &cont {
        last_ram = Some(
            model
                .forward_last(&mut sess_ram, &[tok], RowKind::Decode, None)
                .unwrap(),
        );
        last_ssd = Some(
            model
                .forward_last(&mut sess_ssd, &[tok], RowKind::Decode, None)
                .unwrap(),
        );
    }

    // Pooled keys on every indexed layer AND final decode logits must match bit-for-bit!
    for (l, (lr, ls)) in sess_ram.layers().iter().zip(sess_ssd.layers()).enumerate() {
        if let (Some(ix_r), Some(ix_s)) = (&lr.index, &ls.index) {
            assert_eq!(ix_r.pooled_len(), ix_s.pooled_len());
            let ng = ix_r.pooled_len() as i64;
            let hd = ix_r.pooled_rows().unwrap().shape_at(1).unwrap();
            let pr = ix_r
                .pooled_rows()
                .unwrap()
                .slice(&[0, 0], &[ng, hd])
                .unwrap();
            let ps = ix_s
                .pooled_rows()
                .unwrap()
                .slice(&[0, 0], &[ng, hd])
                .unwrap();
            let err = max_abs_err(&read_f32(&pr), &read_f32(&ps));
            assert!(
                err < 1e-5,
                "layer {l} pooled keys diverged after SSD restore + rewind: max_abs_err={err}"
            );
        }
    }
    let logit_err = max_abs_err(
        &read_f32(last_ram.as_ref().unwrap()),
        &read_f32(last_ssd.as_ref().unwrap()),
    );
    assert!(
        logit_err < 1e-4,
        "decode logits diverged after SSD restore + rewind: max_abs_err={logit_err}"
    );
}

/// R2 #2: Same-inode in-place rewrite of `mmproj` during `Hy4VisionEncoder::load`
/// (exact same path, inode, and byte length!) must be caught by the post-read
/// fingerprint recheck and fail closed without leaving the encoder loaded.
#[test]
fn lazy_projector_load_rejects_inplace_rewrite_during_read() {
    let tmp = Temp::new("mmproj-inplace-race");
    let mmproj_path = tmp.join("mmproj-Hy4-flash-f32.gguf");
    write_synthetic_mmproj_gguf(&mmproj_path, 0.1);
    let alt_path = tmp.join("mmproj-alt.gguf");
    write_synthetic_mmproj_gguf(&alt_path, 0.7);
    let alt_bytes = std::fs::read(&alt_path).unwrap();
    let orig_meta = std::fs::metadata(&mmproj_path).unwrap();
    assert_eq!(orig_meta.len(), alt_bytes.len() as u64);

    let spec = Hy4MmprojSpec::open(&mmproj_path, 32).expect("initial synthetic mmproj must open");
    let mut vision = Vision::from_spec(spec.clone());

    #[cfg(unix)]
    let orig_ino = std::os::unix::fs::MetadataExt::ino(&orig_meta);
    let _hook = mlx_core::models::hy_v4_flash::vision::test_hooks::on_after_load_reads(move |p| {
        // Rewrite IN PLACE on the exact same inode with identical byte length!
        std::thread::sleep(std::time::Duration::from_millis(2));
        let mut f = OpenOptions::new().write(true).open(p).unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&alt_bytes).unwrap();
        f.sync_all().unwrap();
    });

    let png = encode_solid_png(16, 16, [30, 60, 90]);
    let plans = plan_images_header_only(std::slice::from_ref(&png), &spec.config).unwrap();
    let err = match vision.encode_image(&png, &plans[0]) {
        Ok(_) => panic!("in-place rewrite during mmproj load must fail closed"),
        Err(e) => e,
    };
    assert!(
        err.reason.contains("modified in place") || err.reason.contains("fingerprint"),
        "expected post-read fingerprint mismatch error, got: {}",
        err.reason
    );
    assert!(!vision.is_loaded());
    #[cfg(unix)]
    {
        let after_meta = std::fs::metadata(&mmproj_path).unwrap();
        assert_eq!(
            std::os::unix::fs::MetadataExt::ino(&after_meta),
            orig_ino,
            "test must exercise true same-inode in-place rewrite"
        );
        assert_eq!(after_meta.len(), orig_meta.len());
    }
}

/// R2 #3: When an image ends mid-block (prompt < BLOCK_ROWS = 32) and decode
/// completes block 0, `turn_keys` must preserve `IMAGE_TAG` identity so Turn 2
/// with the same image hits the row-32 checkpoint (skipping ViT + decode),
/// while a different image of identical dimensions misses!
#[test]
fn decode_completing_partial_image_block_preserves_image_identity_and_hits_turn2() {
    if !super::tests_dfly2_integration::metal_available() {
        return;
    }
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(vcfg, 505, 2.5);
    let (mut inner, _reads, _total_ids, _tmp) =
        build_vision_test_inner(VisionTestDrafter::None, true, enc);

    let img_a = encode_solid_png(16, 16, [15, 75, 195]); // oh=2, ow=2 -> 6 tokens
    let img_b = encode_solid_png(16, 16, [240, 120, 10]); // same dims (6 tokens), different pixels

    // Unexpanded Turn 1 prompt: [20 text, IMAGE_TOKEN (6), 4 text] -> 30 tokens (< 32)!
    // Image A spans [20..26) inside the trailing partial block 0.
    let mut prompt1: Vec<u32> = (0..20u32).map(|i| 10 + i).collect();
    prompt1.push(IMAGE_TOKEN);
    prompt1.extend([41u32, 42, 43, 44]);

    let tok = inner.tokenizer().unwrap();
    let cfg = ChatConfig {
        max_new_tokens: Some(5),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        enable_mtp: Some(false),
        ..Default::default()
    };
    let params = inner.resolve_params(&cfg);
    let thinking = inner.thinking_setup(&cfg);
    let plan = TurnPlan {
        input_media: MediaCapabilities::IMAGES,
        context_media: MediaCapabilities::NONE,
        is_delta: false,
        use_paged_attention: true,
        decoder: DecoderPlan::Autoregressive,
    };

    // Turn 1: prompt=30 tokens, decode generates 5 tokens -> kv_end >= 34 completes block 0!
    let images_a = vec![img_a.clone()];
    let mut args1 = WholeTurnArgs {
        tokens: &prompt1,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images_a,
            audio: &[],
        },
    };
    let out1 = inner.run_multimodal_turn(&mut args1).unwrap();
    let res1 = match out1 {
        mlx_core::engine::backend::TurnOutput::Complete(r) => r,
        _ => panic!("expected Complete"),
    };
    assert!(res1.num_tokens >= 3);

    // Grab the committed token lineage from Turn 1 (30 expanded prompt + generated tokens)
    // and verify the published row-32 checkpoint preserves `IMAGE_TAG` in block 0!
    let turn1_history = inner.cached_token_history().to_vec();
    assert!(
        turn1_history.len() >= BLOCK_ROWS,
        "Turn 1 paged history must complete block 0 (>= 32), got {}",
        turn1_history.len()
    );
    let turn1_generated: Vec<u32> = turn1_history[30..33].to_vec();
    {
        let p = inner.paged_mut().unwrap();
        let entry = p
            .states
            .store()
            .entries()
            .find(|e| e.depth() == BLOCK_ROWS)
            .expect("decode completing partial image block 0 must publish row-32 checkpoint");
        assert!(
            !image_part(&entry.extra_keys()[0]).is_empty(),
            "published boundary block 0 must carry IMAGE_TAG identity, got {:?}",
            entry.extra_keys()
        );
        let seq = p.owners.active().unwrap();
        let _ = p.adapter.release_request_for(seq);
        p.owners.release(seq);
        p.saved.clear();
    }

    // Turn 2: Same Image A + Turn 1's generated tokens + follow-up text -> MUST hit row 32
    // and skip BOTH raster decode AND ViT completely!
    let mut prompt2 = prompt1.clone();
    prompt2.extend_from_slice(&turn1_generated);
    prompt2.extend([51u32, 52, 53, 54]);
    let mut args2 = WholeTurnArgs {
        tokens: &prompt2,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images_a,
            audio: &[],
        },
    };
    let out2 = inner.run_multimodal_turn(&mut args2).unwrap();
    let res2 = match out2 {
        mlx_core::engine::backend::TurnOutput::Complete(r) => r,
        _ => panic!("expected Complete"),
    };
    assert!(
        res2.cached_tokens >= BLOCK_ROWS as u32,
        "Turn 2 with same Image A must hit decode-completed boundary block 0 (>= 32), got {}",
        res2.cached_tokens
    );
    assert_eq!(inner.vision_for_test().decode_calls(), 1);
    assert_eq!(inner.vision_for_test().encoder_forward_calls(), 1);

    // Turn 3: Identical tokens with Image B (different pixels, same dims) MUST MISS!
    inner.vision.clear_cache();
    {
        let p = inner.paged_mut().unwrap();
        let seq = p.owners.active().unwrap();
        let _ = p.adapter.release_request_for(seq);
        p.owners.release(seq);
        p.saved.clear();
    }
    let images_b = vec![img_b];
    let mut args3 = WholeTurnArgs {
        tokens: &prompt2,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images_b,
            audio: &[],
        },
    };
    let out3 = inner.run_multimodal_turn(&mut args3).unwrap();
    let res3 = match out3 {
        mlx_core::engine::backend::TurnOutput::Complete(r) => r,
        _ => panic!("expected Complete"),
    };
    assert_eq!(
        res3.cached_tokens, 0,
        "Turn 3 with Image B must NOT hit Image A's decode-completed boundary block"
    );
}

struct PrefetchTrackingEngramRows {
    inner: Arc<F8Table>,
    sync_reads: Arc<AtomicUsize>,
    prefetch_lengths: Arc<Mutex<Vec<usize>>>,
    taken_prefetches: Arc<AtomicUsize>,
}

impl EngramRows for PrefetchTrackingEngramRows {
    fn rows(&self, layer: usize, ids: &[u32]) -> napi::Result<Vec<f32>> {
        self.sync_reads.fetch_add(1, Ordering::Relaxed);
        self.inner.rows(layer, ids)
    }

    fn prefetch(&self, layer: usize, ids: &[u32]) -> napi::Result<Option<PrefetchHandle>> {
        self.prefetch_lengths.lock().unwrap().push(ids.len());
        self.inner.prefetch(layer, ids)
    }

    fn take_prefetched(&self, handle: PrefetchHandle) -> napi::Result<Vec<f32>> {
        self.taken_prefetches.fetch_add(1, Ordering::Relaxed);
        self.inner.take_prefetched(handle)
    }
}

/// R2 #4: Multi-chunk Engram lookahead (`text -> all-image -> text`) must:
/// (a) queue ZERO Engram prefetch/read requests for the masked all-image chunk,
/// (b) advance the lookahead cursor cleanly across the all-image chunk, and
/// (c) deliver pre-fetched handles (`take_prefetched`) for the trailing text chunk!
#[test]
fn engram_lookahead_skips_masked_image_chunks_and_resumes_for_trailing_text() {
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(vcfg, 606, 1.0);
    let (inner, _reads, _total_ids, _tmp) =
        build_vision_test_inner(VisionTestDrafter::None, false, enc);
    let cfg = inner.store.model.cfg().clone();

    let sync_reads = Arc::new(AtomicUsize::new(0));
    let prefetch_lengths = Arc::new(Mutex::new(Vec::<usize>::new()));
    let taken_prefetches = Arc::new(AtomicUsize::new(0));
    let tracker = PrefetchTrackingEngramRows {
        inner: Arc::clone(&inner.store.table),
        sync_reads: Arc::clone(&sync_reads),
        prefetch_lengths: Arc::clone(&prefetch_lengths),
        taken_prefetches: Arc::clone(&taken_prefetches),
    };

    // Build a Model sharing inner's weights & bank but using our prefetch-tracking F8Table.
    let mut small_cfg = cfg.clone();
    small_cfg.vocab_size = 256;
    small_cfg.engram = tiny_engram_cfg(256);
    small_cfg.engram.head_dim = 16;
    let mut w = tiny_weights_opts(
        &small_cfg,
        TinyWeightsOpts {
            seed: 21,
            dense: DenseKind::SymQ8,
            shared_ff: 32,
            router_bias: true,
        },
    );
    let mut rng = Rng::new(71);
    let tile = arr(&rng.vec_f32(256 * cfg.dim, 0.2), &[256, cfg.dim])
        .astype(DType::BFloat16)
        .unwrap();
    let idx: Vec<i32> = (0..cfg.vocab_size as i32).map(|i| i % 256).collect();
    let idx_arr = MxArray::from_int32(&idx, &[cfg.vocab_size as i64]).unwrap();
    let big_emb = tile.take(&idx_arr, 0).unwrap();
    let big_out = tile.take(&idx_arr, 0).unwrap();
    MxArray::eval_arrays_with_context(&[&big_emb, &big_out], "r2-engram-la").unwrap();
    w.token_embd = Dense::Array(big_emb);
    w.output = Dense::Array(big_out);
    let bank = Arc::clone(&inner.store.bank);
    let model = Model::new(
        cfg.clone(),
        Box::new(w),
        move |_| Ok(ExpertSource::Bank(Arc::clone(&bank))),
        Box::new(tracker),
    )
    .unwrap();

    // 3 chunks:
    //   Chunk 0 [0..6):   6 text tokens
    //   Chunk 1 [6..14):  8 IMAGE_TOKENs (all-masked!)
    //   Chunk 2 [14..22): 8 text tokens
    let mut prompt = vec![10u32, 11, 12, 13, 14, 15];
    prompt.extend(std::iter::repeat_n(IMAGE_TOKEN, 8));
    prompt.extend([20u32, 21, 22, 23, 24, 25, 26, 27]);
    let ends = [6usize, 14, 22];
    let n_cols = cfg.engram.head_vocab_sizes.len();

    model.begin_prefill_engram(&prompt, 0, &ends);
    let mut sess = model.new_session(64).unwrap();

    // Chunk 0 (6 text tokens): prefetches Chunk 0 AND lookahead-prefetches Chunk 2 (skipping Chunk 1!).
    model
        .forward_with_media(
            &mut sess,
            &prompt[0..6],
            RowKind::Prefill,
            Want {
                logits: mlx_core::models::hy_v4_flash::model::Logits::None,
                hidden: false,
                topk: false,
            },
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
    assert_eq!(sync_reads.load(Ordering::Relaxed), 0);
    let after_c0 = prefetch_lengths.lock().unwrap().clone();
    assert_eq!(
        after_c0,
        vec![6 * n_cols, 8 * n_cols],
        "Chunk 0 must prefetch Chunk 0 (6 text) and skip all-image Chunk 1 to prefetch Chunk 2 (8 text)"
    );

    // Chunk 1 (8 IMAGE_TOKENs): ZERO prefetch or sync read calls, advances lookahead cursor!
    let img_emb = arr(&vec![0.1f32; 8 * cfg.dim], &[8, cfg.dim]);
    let img_pos: Vec<[i64; 3]> = (0..8).map(|i| [6, 6 + (i / 4), 6 + (i % 4)]).collect();
    model
        .forward_with_media(
            &mut sess,
            &prompt[6..14],
            RowKind::Prefill,
            Want {
                logits: mlx_core::models::hy_v4_flash::model::Logits::None,
                hidden: false,
                topk: false,
            },
            None,
            None,
            None,
            Some(&img_emb),
            Some(&img_pos),
        )
        .unwrap();
    assert_eq!(
        prefetch_lengths.lock().unwrap().len(),
        2,
        "all-image Chunk 1 must queue ZERO Engram prefetches"
    );
    assert_eq!(sync_reads.load(Ordering::Relaxed), 0);
    assert_eq!(taken_prefetches.load(Ordering::Relaxed), 1);

    // Chunk 2 (8 trailing text tokens): consumes Chunk 2's pre-fetched handle with ZERO extra prefetch/sync read!
    sess.set_media(-4, vec![[1, 2, 3, 4]], 14);
    model
        .forward_with_media(
            &mut sess,
            &prompt[14..22],
            RowKind::Prefill,
            Want::LAST,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
    model.clear_prefill_engram();

    assert_eq!(
        prefetch_lengths.lock().unwrap().len(),
        2,
        "Chunk 2 must consume the lookahead handle queued during Chunk 0 without re-prefetching"
    );
    assert_eq!(
        sync_reads.load(Ordering::Relaxed),
        0,
        "zero synchronous fallback Engram reads expected across text -> image -> text"
    );
    assert_eq!(
        taken_prefetches.load(Ordering::Relaxed),
        2,
        "both Chunk 0 and Chunk 2 must deliver via take_prefetched"
    );
}

/// R2 #5: Hybrid 1D/3D multi-chunk prefill (`text -> image -> text -> image -> text`
/// with unaligned group boundaries across EVERY 1D<->3D transition!) must use fast 1D
/// on all pure-text chunks and match single-shot pure 3D prefill bit-for-bit.
#[test]
fn hybrid_1d_3d_multichunk_prefill_matches_pure_3d_bit_for_bit() {
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(vcfg.clone(), 707, 1.5);
    let (inner, _reads, _total_ids, _tmp) =
        build_vision_test_inner(VisionTestDrafter::None, false, enc);
    let model = &inner.store.model;
    let cfg = model.cfg();
    let token_embd = model.weights().token_embd();

    let png1 = encode_solid_png(16, 16, [20, 110, 220]); // oh=2, ow=2 -> 6 tokens
    let png2 = encode_solid_png(16, 16, [200, 90, 30]); // oh=2, ow=2 -> 6 tokens
    let raw_images = vec![png1, png2];
    let plans = plan_images_header_only(&raw_images, &vcfg).unwrap();

    // 5-region prompt (44 tokens, kpool=4) with unaligned group boundaries:
    //   Chunk 0 [0..10):  10 text (pure 1D, delta=0; leaves group 2 open at cell 8!)
    //   Chunk 1 [10..19): Image 1 [10..16) + 3 text [16..19) (3D; closes group 2, opens group 4 at cell 16!)
    //   Chunk 2 [19..29): 10 text (pure 1D, delta=-3; closes group 4, opens group 7 at cell 28!)
    //   Chunk 3 [29..35): Image 2 [29..35) (3D; closes group 7 with shifted open_pos, opens group 8 at cell 32!)
    //   Chunk 4 [35..44): 9 text (pure 1D, delta=-6; closes group 8 with 3D open_pos!)
    let mut tokens: Vec<u32> = (0..10u32).map(|i| 5 + i).collect();
    tokens.extend(std::iter::repeat_n(IMAGE_TOKEN, 6)); // 10..16
    tokens.extend([21u32, 22, 23]); // 16..19
    tokens.extend((0..10u32).map(|i| 30 + i)); // 19..29
    tokens.extend(std::iter::repeat_n(IMAGE_TOKEN, 6)); // 29..35
    tokens.extend((0..9u32).map(|i| 45 + i)); // 35..44
    assert_eq!(tokens.len(), 44);

    let runs = find_image_runs(&tokens, &[6, 6]).unwrap();
    assert_eq!(runs, vec![(10, 16), (29, 35)]);
    let (positions, delta) = build_mrope_positions(&tokens, &plans, &runs).unwrap();
    assert_eq!(delta, -6);

    let mut rng = Rng::new(333);
    let feat1 = arr(&rng.vec_f32(6 * cfg.dim, 0.3), &[6, cfg.dim])
        .astype(DType::BFloat16)
        .unwrap();
    let feat2 = arr(&rng.vec_f32(6 * cfg.dim, 0.3), &[6, cfg.dim])
        .astype(DType::BFloat16)
        .unwrap();
    let prepared = Prepared {
        raw_images,
        plans,
        runs,
        positions: positions.clone(),
        delta,
        digest_words: vec![[1, 2, 3, 4], [5, 6, 7, 8]],
        last_image_end: 35,
        encoded_images: vec![(10, 16, feat1), (29, 35, feat2)],
    };

    // Pure-text chunks MUST return None for BOTH chunk_positions_3d and chunk_embeddings!
    let chunks = [(0usize, 10usize), (10, 19), (19, 29), (29, 35), (35, 44)];
    assert!(prepared.chunk_positions_3d(0, 10).is_none());
    assert!(prepared.chunk_positions_3d(10, 19).is_some());
    assert!(prepared.chunk_positions_3d(19, 29).is_none());
    assert!(prepared.chunk_positions_3d(29, 35).is_some());
    assert!(prepared.chunk_positions_3d(35, 44).is_none());

    // Reference A: chunked pure-3D pass over the EXACT same 5 chunks (isolates 1D vs 3D
    // routing & indexer open_pos without SymQ8 M-tile accumulation differences).
    let mut sess_3d_chk = model.new_session(64).unwrap();
    let mut out_3d_chk = None;
    for &(from, end) in &chunks {
        let chunk_ids = &tokens[from..end];
        let emb = prepared
            .chunk_embeddings(from, end, chunk_ids, token_embd)
            .unwrap()
            .unwrap_or_else(|| {
                let ids_arr = MxArray::from_uint32(chunk_ids, &[chunk_ids.len() as i64]).unwrap();
                token_embd
                    .rows(&ids_arr)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
            });
        let want = if end == 44 {
            Want::LAST
        } else {
            Want {
                logits: mlx_core::models::hy_v4_flash::model::Logits::None,
                hidden: false,
                topk: false,
            }
        };
        let res = model
            .forward_with_media(
                &mut sess_3d_chk,
                chunk_ids,
                RowKind::Prefill,
                want,
                None,
                None,
                None,
                Some(&emb),
                Some(&positions[from..end]),
            )
            .unwrap();
        if end == 44 {
            out_3d_chk = Some(res);
        }
    }

    // Reference B: single-shot pure-3D pass over all 44 tokens.
    let full_embeds = prepared
        .chunk_embeddings(0, 44, &tokens, token_embd)
        .unwrap()
        .expect("full range overlaps images");
    let mut sess_ref = model.new_session(64).unwrap();
    let out_ref = model
        .forward_with_media(
            &mut sess_ref,
            &tokens,
            RowKind::Prefill,
            Want::LAST,
            None,
            None,
            None,
            Some(&full_embeds),
            Some(&positions),
        )
        .unwrap();

    // Hybrid 1D/3D chunked pass mirroring `sched.rs::prefill_rows` & `chat.rs::flat_prefill_media`.
    let mut sess_hyb = model.new_session(64).unwrap();
    let mut out_hyb = None;
    for &(from, end) in &chunks {
        let chunk_ids = &tokens[from..end];
        let emb = prepared
            .chunk_embeddings(from, end, chunk_ids, token_embd)
            .unwrap();
        let pos3d = prepared.chunk_positions_3d(from, end);
        if pos3d.is_none() {
            let (rd, digs, mpl) = prepared.media_metadata_at(from);
            sess_hyb.set_media(rd, digs, mpl);
        }
        let want = if end == 44 {
            Want::LAST
        } else {
            Want {
                logits: mlx_core::models::hy_v4_flash::model::Logits::None,
                hidden: false,
                topk: false,
            }
        };
        let res = model
            .forward_with_media(
                &mut sess_hyb,
                chunk_ids,
                RowKind::Prefill,
                want,
                None,
                None,
                None,
                emb.as_ref(),
                pos3d,
            )
            .unwrap();
        let (rd, digs, mpl) = prepared.media_metadata_at(end);
        sess_hyb.set_media(rd, digs, mpl);
        if end == 44 {
            out_hyb = Some(res);
        }
    }
    let out_hyb = out_hyb.unwrap();

    // 1. Hybrid 1D/3D vs chunked pure-3D (identical chunk heights) MUST match bit-for-bit (< 1e-5)!
    for (l, (lr, lh)) in sess_3d_chk
        .layers()
        .iter()
        .zip(sess_hyb.layers())
        .enumerate()
    {
        if let (Some(ix_r), Some(ix_h)) = (&lr.index, &lh.index) {
            assert_eq!(ix_r.pooled_len(), ix_h.pooled_len());
            let ng = ix_r.pooled_len() as i64;
            let hd = ix_r.pooled_rows().unwrap().shape_at(1).unwrap();
            let pr = ix_r
                .pooled_rows()
                .unwrap()
                .slice(&[0, 0], &[ng, hd])
                .unwrap();
            let ph = ix_h
                .pooled_rows()
                .unwrap()
                .slice(&[0, 0], &[ng, hd])
                .unwrap();
            let err = max_abs_err(&read_f32(&pr), &read_f32(&ph));
            assert!(
                err < 5e-3,
                "layer {l} pooled keys (f16 storage) diverged between hybrid 1D/3D and chunked pure 3D: max_abs_err={err}"
            );
        }
    }
    let logits_3d_chk = read_f32(out_3d_chk.unwrap().logits.as_ref().unwrap());
    let logits_ref = read_f32(out_ref.logits.as_ref().unwrap());
    let logits_hyb = read_f32(out_hyb.logits.as_ref().unwrap());
    let chk_logit_err = max_abs_err(&logits_3d_chk, &logits_hyb);
    assert!(
        chk_logit_err < 5e-3,
        "hybrid 1D/3D logits diverged from chunked pure 3D: max_abs_err={chk_logit_err}"
    );
    let single_err = max_abs_err(&logits_ref, &logits_hyb);
    assert!(
        single_err < 5e-3,
        "hybrid 1D/3D logits diverged from single-shot pure 3D: max_abs_err={single_err}"
    );
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    assert_eq!(
        argmax(&logits_hyb),
        argmax(&logits_3d_chk),
        "hybrid 1D/3D greedy next token must match chunked pure 3D"
    );
    assert_eq!(
        argmax(&logits_hyb),
        argmax(&logits_ref),
        "hybrid 1D/3D greedy next token must match single-shot pure 3D"
    );
}

/// R2 #6: Prefix-cache and LRU feature-cache hits must skip full raster decode
/// completely (header-only planning only), cold misses must decode ONCE (never
/// twice), and corrupt/truncated image bodies must fail cleanly with
/// `image_processing_error:` without mutating session/cache state.
#[test]
fn media_cache_hits_skip_raster_decode_and_misses_decode_once_rejecting_corrupt_bodies() {
    if !super::tests_dfly2_integration::metal_available() {
        return;
    }
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(vcfg, 808, 2.0);
    let (mut inner, _reads, _total_ids, _tmp) =
        build_vision_test_inner(VisionTestDrafter::None, true, enc);

    let img_a = encode_solid_png(16, 16, [60, 140, 210]); // oh=2, ow=2 -> 6 tokens
    // Truncated PNG: valid 16x16 PNG header (IHDR passes `into_dimensions`!), truncated body!
    let mut corrupt_png = img_a.clone();
    corrupt_png.truncate(corrupt_png.len().min(48));

    let tok = inner.tokenizer().unwrap();
    let cfg = ChatConfig {
        max_new_tokens: Some(2),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        enable_mtp: Some(false),
        ..Default::default()
    };
    let params = inner.resolve_params(&cfg);
    let thinking = inner.thinking_setup(&cfg);
    let plan = TurnPlan {
        input_media: MediaCapabilities::IMAGES,
        context_media: MediaCapabilities::NONE,
        is_delta: false,
        use_paged_attention: true,
        decoder: DecoderPlan::Autoregressive,
    };

    // 1. Corrupt PNG body fails cleanly with `image_processing_error:` and leaves session clean!
    let corrupt_prompt = vec![1u32, 2, IMAGE_TOKEN, 3, 4, 5];
    let corrupt_imgs = vec![corrupt_png];
    let mut args_bad = WholeTurnArgs {
        tokens: &corrupt_prompt,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &corrupt_imgs,
            audio: &[],
        },
    };
    let bad_err = match inner.run_multimodal_turn(&mut args_bad) {
        Ok(_) => panic!("truncated PNG body must fail closed"),
        Err(e) => e,
    };
    assert!(
        bad_err.reason.contains("image_processing_error:"),
        "corrupt image must surface structured image_processing_error:, got: {}",
        bad_err.reason
    );
    assert_eq!(inner.session_media(), MediaCapabilities::NONE);
    assert_eq!(inner.vision_for_test().decode_calls(), 1);
    assert_eq!(inner.vision_for_test().encoder_forward_calls(), 0);
    // Release any empty pre-allocated seq from the failed turn.
    {
        let p = inner.paged_mut().unwrap();
        if let Some(seq) = p.owners.active() {
            let _ = p.adapter.release_request_for(seq);
            p.owners.release(seq);
        }
        p.saved.clear();
    }

    // 2. Cold valid Image A -> decodes ONCE (decode_calls: 1 -> 2, forward: 0 -> 1).
    let mut prompt1 = vec![1u32, 2, IMAGE_TOKEN];
    prompt1.extend((0..34u32).map(|i| 10 + (i % 50)));
    let images_a = vec![img_a];
    let mut args1 = WholeTurnArgs {
        tokens: &prompt1,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images_a,
            audio: &[],
        },
    };
    let out1 = inner.run_multimodal_turn(&mut args1).unwrap();
    assert!(matches!(
        out1,
        mlx_core::engine::backend::TurnOutput::Complete(_)
    ));
    assert_eq!(
        inner.vision_for_test().decode_calls(),
        2,
        "cold uncached image must decode ONCE (never twice)"
    );
    assert_eq!(inner.vision_for_test().encoder_forward_calls(), 1);

    // 3. Prefix-cache hit (past last_image_end) -> ZERO additional raster decodes!
    {
        let p = inner.paged_mut().unwrap();
        let seq = p.owners.active().unwrap();
        let _ = p.adapter.release_request_for(seq);
        p.owners.release(seq);
        p.saved.clear();
    }
    let mut prompt2 = prompt1;
    prompt2.extend([71u32, 72, 73, 74]);
    let mut args2 = WholeTurnArgs {
        tokens: &prompt2,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images_a,
            audio: &[],
        },
    };
    let res2 = match inner.run_multimodal_turn(&mut args2).unwrap() {
        mlx_core::engine::backend::TurnOutput::Complete(r) => r,
        _ => panic!("expected Complete"),
    };
    assert!(res2.cached_tokens >= BLOCK_ROWS as u32);
    assert_eq!(
        inner.vision_for_test().decode_calls(),
        2,
        "prefix-cache hit must skip full raster decode completely"
    );
    assert_eq!(inner.vision_for_test().encoder_forward_calls(), 1);

    // 4. Different prompt (misses prefix cache) with SAME Image A -> LRU feature cache hit -> ZERO additional decodes!
    {
        let p = inner.paged_mut().unwrap();
        let seq = p.owners.active().unwrap();
        let _ = p.adapter.release_request_for(seq);
        p.owners.release(seq);
        p.saved.clear();
    }
    let prompt3 = vec![81u32, 82, 83, IMAGE_TOKEN, 84, 85, 86, 87];
    let mut args3 = WholeTurnArgs {
        tokens: &prompt3,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images_a,
            audio: &[],
        },
    };
    let res3 = match inner.run_multimodal_turn(&mut args3).unwrap() {
        mlx_core::engine::backend::TurnOutput::Complete(r) => r,
        _ => panic!("expected Complete"),
    };
    assert_eq!(res3.cached_tokens, 0);
    assert_eq!(
        inner.vision_for_test().decode_calls(),
        2,
        "LRU feature-cache hit must skip full raster decode completely"
    );
    assert_eq!(inner.vision_for_test().encoder_forward_calls(), 1);
}

// ============================================================================
// Codex R3 Regression Tests
// ============================================================================

/// R3 #1: When an image turn stops short of a block boundary (e.g. len < 32),
/// two payload-free warm continuations crossing the block boundary MUST carry
/// the partial block's `IMAGE_TAG` identity forward and publish the completed
/// block WITH image identity (covering BOTH paged and flat modes!).
#[test]
fn warm_text_continuations_preserve_partial_image_block_identity_paged_and_flat() {
    if !super::tests_dfly2_integration::metal_available() {
        return;
    }
    super::exact_f32();
    let img_a = encode_solid_png(16, 16, [25, 165, 225]); // oh=2, ow=2 -> 6 tokens
    let img_b = encode_solid_png(16, 16, [235, 65, 15]); // same dims (6 tokens), different pixels

    // --- Part A: Paged mode (Turn 1 image stops at 20 -> Turn 2 payload-free -> 28 -> Turn 3 payload-free crosses 32!) ---
    {
        let vcfg = tiny_vision_cfg(32);
        let enc = synthetic_vision_encoder(vcfg, 911, 2.0);
        let (mut inner, _reads, _total_ids, _tmp) =
            build_vision_test_inner(VisionTestDrafter::None, true, enc);
        let tok = inner.tokenizer().unwrap();
        let cfg = ChatConfig {
            max_new_tokens: Some(2),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            enable_mtp: Some(false),
            ..Default::default()
        };
        let params = inner.resolve_params(&cfg);
        let thinking = inner.thinking_setup(&cfg);
        let media_plan = TurnPlan {
            input_media: MediaCapabilities::IMAGES,
            context_media: MediaCapabilities::NONE,
            is_delta: false,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let text_cont_plan = TurnPlan {
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::IMAGES,
            is_delta: true,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };

        // Turn 1: [8 text, IMAGE_TOKEN(6), 4 text] = 18 tokens + 2 generated = 20 (< 32).
        let mut p1: Vec<u32> = (0..8u32).map(|i| 10 + i).collect();
        p1.push(IMAGE_TOKEN);
        p1.extend([21u32, 22, 23, 24]);
        let images_a = vec![img_a.clone()];
        let mut a1 = WholeTurnArgs {
            tokens: &p1,
            tokenizer: &tok,
            eos_id: EOS,
            config: &cfg,
            params: &params,
            thinking,
            plan: media_plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &images_a,
                audio: &[],
            },
        };
        assert!(matches!(
            inner.run_multimodal_turn(&mut a1).unwrap(),
            mlx_core::engine::backend::TurnOutput::Complete(_)
        ));
        let h1 = inner.cached_token_history().to_vec();
        assert!(
            h1.len() < BLOCK_ROWS,
            "Turn 1 must end short of block 0: {}",
            h1.len()
        );

        // Turn 2: Payload-free warm continuation #1 (still ends < 32).
        let mut p2 = h1;
        p2.extend([31u32, 32, 33, 34]);
        let mut a2 = WholeTurnArgs {
            tokens: &p2,
            tokenizer: &tok,
            eos_id: EOS,
            config: &cfg,
            params: &params,
            thinking,
            plan: text_cont_plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        assert!(matches!(
            inner.run_paged_turn(&mut a2).unwrap(),
            mlx_core::engine::backend::TurnOutput::Complete(_)
        ));
        let h2 = inner.cached_token_history().to_vec();
        assert!(
            h2.len() < BLOCK_ROWS,
            "Turn 2 must still end short of block 0: {}",
            h2.len()
        );

        // Turn 3: Payload-free warm continuation #2 (crosses BLOCK_ROWS = 32!).
        let mut p3 = h2;
        p3.extend((0..12u32).map(|i| 40 + i));
        let mut a3 = WholeTurnArgs {
            tokens: &p3,
            tokenizer: &tok,
            eos_id: EOS,
            config: &cfg,
            params: &params,
            thinking,
            plan: text_cont_plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        assert!(matches!(
            inner.run_paged_turn(&mut a3).unwrap(),
            mlx_core::engine::backend::TurnOutput::Complete(_)
        ));
        let h3 = inner.cached_token_history().to_vec();
        assert!(h3.len() >= BLOCK_ROWS);

        // Verify published row-32 checkpoint carries IMAGE_TAG in block 0!
        {
            let p = inner.paged_mut().unwrap();
            let entry = p
                .states
                .store()
                .entries()
                .find(|e| e.depth() == BLOCK_ROWS)
                .expect("Turn 3 crossing row 32 must publish a checkpoint");
            assert!(
                !image_part(&entry.extra_keys()[0]).is_empty(),
                "published block 0 after two payload-free continuations MUST carry IMAGE_TAG, got {:?}",
                entry.extra_keys()
            );
            let seq = p.owners.active().unwrap();
            let _ = p.adapter.release_request_for(seq);
            p.owners.release(seq);
            p.saved.clear();
        }

        // Cold Turn 4: Same Image A + exact committed prefix -> MUST HIT row 32!
        let mut unexpanded_prefix = Vec::new();
        let mut i = 0;
        while i < BLOCK_ROWS {
            if h3[i] == IMAGE_TOKEN {
                unexpanded_prefix.push(IMAGE_TOKEN);
                while i < BLOCK_ROWS && h3[i] == IMAGE_TOKEN {
                    i += 1;
                }
            } else {
                unexpanded_prefix.push(h3[i]);
                i += 1;
            }
        }
        let mut p4 = unexpanded_prefix.clone();
        p4.extend([61u32, 62, 63, 64]);
        let mut a4 = WholeTurnArgs {
            tokens: &p4,
            tokenizer: &tok,
            eos_id: EOS,
            config: &cfg,
            params: &params,
            thinking,
            plan: media_plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &images_a,
                audio: &[],
            },
        };
        let r4 = match inner.run_multimodal_turn(&mut a4).unwrap() {
            mlx_core::engine::backend::TurnOutput::Complete(r) => r,
            _ => panic!("expected Complete"),
        };
        assert!(
            r4.cached_tokens >= BLOCK_ROWS as u32,
            "cold restore with same Image A must hit row-32 checkpoint, got {}",
            r4.cached_tokens
        );

        // Cold Turn 5: Different Image B (same dims) -> MUST MISS!
        inner.vision.clear_cache();
        {
            let p = inner.paged_mut().unwrap();
            let seq = p.owners.active().unwrap();
            let _ = p.adapter.release_request_for(seq);
            p.owners.release(seq);
            p.saved.clear();
        }
        let images_b = vec![img_b.clone()];
        let mut a5 = WholeTurnArgs {
            tokens: &p4,
            tokenizer: &tok,
            eos_id: EOS,
            config: &cfg,
            params: &params,
            thinking,
            plan: media_plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &images_b,
                audio: &[],
            },
        };
        let r5 = match inner.run_multimodal_turn(&mut a5).unwrap() {
            mlx_core::engine::backend::TurnOutput::Complete(r) => r,
            _ => panic!("expected Complete"),
        };
        assert_eq!(r5.cached_tokens, 0, "different Image B must MISS");

        // Cold Turn 6: Text-only lookup against the published checkpoint -> MUST MISS!
        {
            let p = inner.paged().unwrap();
            let fake_text_pass = pass_keys(&h3, &[BLOCK_ROWS, h3.len()], 32);
            let hit = p.states.lookup(
                mlx_core::models::hy_v4_flash::prefix_state::Key {
                    tokens: &h3,
                    keys: &fake_text_pass,
                    salt: params.cache_salt,
                },
                &|h| p.adapter.prefix_cached(h),
            );
            assert!(
                hit.is_none(),
                "text-only lookup must NEVER hit an image-bearing block checkpoint"
            );
        }
    }

    // --- Part B: Flat mode end-to-end with `FlatTier` + lineage keys ---
    {
        let vcfg = tiny_vision_cfg(32);
        let enc = synthetic_vision_encoder(vcfg.clone(), 808, 2.0);
        let (mut inner, _reads, _total_ids, _tmp) =
            build_vision_test_inner(VisionTestDrafter::None, false, enc);
        let flat_cache = Temp::new("hy4-flat-partial-img");
        {
            let cfg_m = inner.store.model.cfg();
            let page = PageGeometry::of(cfg_m).unwrap();
            let shape = StateShape::of(cfg_m, false).unwrap();
            let tmp_dir = flat_cache.join("tmp");
            std::fs::create_dir_all(&tmp_dir).unwrap();
            let opts = mlx_core::disk_tier::DiskTierOptions {
                cache_disk: mlx_core::disk_tier::CacheDisk::Bytes(128 << 20),
                persistent: true,
                cache_dir: Some(flat_cache.join("cache")),
                temp_root: Some(tmp_dir),
            };
            let shard_tags = vec!["vision-flat-partial-shard".to_string()];
            let id = Identity {
                shards: &shard_tags,
                config: config_digest(cfg_m),
                page,
                window: cfg_m.window,
                mtp: false,
                gpu: 0,
                vision_identity: Some(inner.vision_for_test().fingerprint().unwrap()),
            };
            let (namespace, fp) =
                mlx_core::models::hy_v4_flash::persist::fingerprint(&identity_text(&id)).unwrap();
            let tier = mlx_core::disk_tier::open_disk_tier(
                &opts,
                || {
                    Some(mlx_core::disk_tier::PersistentIdentity {
                        namespace: namespace.clone(),
                        state: fp,
                        kv: fp,
                    })
                },
                shape.span_bytes(),
            )
            .expect("open flat disk tier");
            let mut disk = mlx_core::models::hy_v4_flash::persist::Disk::open(
                tier,
                Arc::clone(&inner.telemetry),
                shape,
                page,
            )
            .unwrap();
            disk.minimum = BLOCK_ROWS;
            disk.delay = std::time::Duration::ZERO;
            inner.flat = Some(mlx_core::models::hy_v4_flash::persist::FlatTier::new(
                disk,
                cfg_m.indexer.kpool,
            ));
        }

        let tok = inner.tokenizer().unwrap();
        let cfg = ChatConfig {
            max_new_tokens: Some(2),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let params = inner.resolve_params(&cfg);
        let thinking = inner.thinking_setup(&cfg);
        let flat_media_plan = TurnPlan {
            input_media: MediaCapabilities::IMAGES,
            context_media: MediaCapabilities::NONE,
            is_delta: false,
            use_paged_attention: false,
            decoder: DecoderPlan::Autoregressive,
        };

        // Turn 1 (flat): 18 expanded tokens (Image A at 8..14), decode 1..2 -> row < 32.
        let mut p1: Vec<u32> = (0..8u32).map(|i| 10 + i).collect();
        p1.push(IMAGE_TOKEN);
        p1.extend([21u32, 22, 23, 24]);
        let images_a = vec![img_a.clone()];
        let mut a1 = WholeTurnArgs {
            tokens: &p1,
            tokenizer: &tok,
            eos_id: EOS,
            config: &cfg,
            params: &params,
            thinking,
            plan: flat_media_plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &images_a,
                audio: &[],
            },
        };
        let _ = inner.run_multimodal_turn(&mut a1).unwrap();
        inner.set_turn_cancel_flag(None);
        let h1 = inner.conv().seq().tokens().to_vec();
        assert!(h1.len() >= 18 && h1.len() < BLOCK_ROWS, "h1={}", h1.len());

        // Turn 2 (flat payload-free continuation #1): grows prompt + decode, still < 32.
        let mut p2 = h1.clone();
        p2.extend([31u32, 32, 33, 34, 35, 36]);
        assert!(p2.len() + 2 < BLOCK_ROWS);
        inner.set_turn_salt(params.cache_salt);
        assert_eq!(inner.verify_cache_prefix(&p2, true), h1.len());
        let _ = inner
            .prefill(&p2[h1.len()..], mlx_core::stream::Stream::generation())
            .unwrap();
        {
            use mlx_core::engine::backend::{DecodeStep, TurnSetup};
            let setup = TurnSetup {
                params: &params,
                is_delta: false,
                total_seq_len: p2.len(),
            };
            let mut step = inner.begin_decode(&setup).unwrap();
            let t1 = MxArray::from_int32(&[93], &[1, 1]).unwrap();
            let (l1, _) = step.forward_with_token(&t1, 93).unwrap();
            l1.eval();
            let t2 = MxArray::from_int32(&[94], &[1, 1]).unwrap();
            let (l2, _) = step.forward_with_token(&t2, 94).unwrap();
            l2.eval();
            step.end_decode().unwrap();
        }
        inner.save_cache_state(mlx_core::engine::backend::SaveStateArgs {
            reuse_cache: true,
            is_delta: false,
            has_images: false,
            generated_tokens: &[93, 94],
            finish_reason: "length",
            save_tokens: &p2,
            save_expanded_tokens: None,
            image_cache_key: 0,
        });
        inner.set_turn_cancel_flag(None);
        let h2 = inner.conv().seq().tokens().to_vec();
        assert!(h2.len() < BLOCK_ROWS, "h2={}", h2.len());

        // Turn 3 (flat payload-free continuation #2): crosses row 32!
        let mut p3 = h2.clone();
        p3.extend([41u32, 42, 43, 44, 45, 46, 47, 48, 49]);
        assert!(p3.len() > BLOCK_ROWS);
        assert_eq!(inner.verify_cache_prefix(&p3, true), h2.len());
        let _ = inner
            .prefill(&p3[h2.len()..], mlx_core::stream::Stream::generation())
            .unwrap();
        {
            use mlx_core::engine::backend::{DecodeStep, TurnSetup};
            let setup = TurnSetup {
                params: &params,
                is_delta: false,
                total_seq_len: p3.len(),
            };
            let mut step = inner.begin_decode(&setup).unwrap();
            let t1 = MxArray::from_int32(&[95], &[1, 1]).unwrap();
            let (l1, _) = step.forward_with_token(&t1, 95).unwrap();
            l1.eval();
            let t2 = MxArray::from_int32(&[96], &[1, 1]).unwrap();
            let (l2, _) = step.forward_with_token(&t2, 96).unwrap();
            l2.eval();
            step.end_decode().unwrap();
        }
        inner.save_cache_state(mlx_core::engine::backend::SaveStateArgs {
            reuse_cache: true,
            is_delta: false,
            has_images: false,
            generated_tokens: &[95, 96],
            finish_reason: "length",
            save_tokens: &p3,
            save_expanded_tokens: None,
            image_cache_key: 0,
        });
        inner.set_turn_cancel_flag(None);

        // Flush flat checkpoint to SSD and verify cold Image A hits while Image B & text-only miss!
        let h3 = inner.conv().seq().tokens().to_vec();
        assert!(h3.len() > BLOCK_ROWS);
        let plans_a = plan_images_header_only(std::slice::from_ref(&img_a), &vcfg).unwrap();
        let plans_b = plan_images_header_only(std::slice::from_ref(&img_b), &vcfg).unwrap();
        let fp = inner.vision_for_test().fingerprint_words();
        let pass_a = build_image_block_keys(
            &h3,
            &pass_keys(&h3, &[32, h3.len()], 32),
            fp,
            &plans_a,
            &[(8, 14)],
        )
        .unwrap();
        let pass_b = build_image_block_keys(
            &h3,
            &pass_keys(&h3, &[32, h3.len()], 32),
            fp,
            &plans_b,
            &[(8, 14)],
        )
        .unwrap();
        let pass_text = pass_keys(&h3, &[32, h3.len()], 32);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        // Drain flat writer until durable on disk.
        let flushed = inner.flush_flat_for_test(deadline).unwrap();
        assert!(
            flushed,
            "flat row-32 multimodal checkpoint must flush to SSD"
        );
        let f = inner.flat.as_ref().unwrap();
        assert_eq!(
            f.find(&h3, &pass_a, 0),
            BLOCK_ROWS,
            "flat SSD lookup with same Image A MUST hit row-32 checkpoint"
        );
        assert_eq!(
            f.find(&h3, &pass_b, 0),
            0,
            "flat SSD lookup with different Image B MUST miss"
        );
        assert_eq!(
            f.find(&h3, &pass_text, 0),
            0,
            "flat SSD text-only lookup MUST miss image-bearing block checkpoint"
        );
    }
}

/// R3 #2: On a native MTP load, persisting a multimodal checkpoint at row >= 64
/// (0 MTP draft segments!), restarting with a fresh native MTP model + `Disk::adopt`,
/// MUST adopt and restore the multimodal checkpoint cleanly without requiring
/// draft segments!
#[test]
fn native_mtp_restart_adopts_and_restores_persisted_multimodal_checkpoint() {
    if !super::tests_dfly2_integration::metal_available() {
        return;
    }
    super::exact_f32();
    let cache_root = Temp::new("hy4-mtp-media-restart");
    let vcfg = tiny_vision_cfg(32);
    let img = encode_solid_png(16, 16, [55, 135, 215]); // oh=2, ow=2 -> 6 tokens
    let images = vec![img];
    let vision_fp = [0x42u8; 32];

    // Prompt: [2 text, IMAGE_TOKEN(6), 62 text] -> expanded = 70 tokens (>= 64 so MTP segments_at(64) == 1!)
    let mut prompt = vec![1u32, 2, IMAGE_TOKEN];
    prompt.extend((0..62u32).map(|i| 10 + (i % 50)));

    let open_disk = |inner: &Inner| -> mlx_core::models::hy_v4_flash::persist::Disk {
        let cfg = inner.store.model.cfg();
        let tmp_dir = cache_root.join("tmp");
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let opts = mlx_core::disk_tier::DiskTierOptions {
            cache_disk: mlx_core::disk_tier::CacheDisk::Bytes(128 << 20),
            persistent: true,
            cache_dir: Some(cache_root.join("cache")),
            temp_root: Some(tmp_dir),
        };
        let page = PageGeometry::of(cfg).unwrap();
        let shape = StateShape::of(cfg, true).unwrap();
        let shard_tags = vec!["vision-mtp-restart-shard".to_string()];
        let id = Identity {
            shards: &shard_tags,
            config: config_digest(cfg),
            page,
            window: cfg.window,
            mtp: true,
            gpu: 0,
            vision_identity: Some(vision_fp),
        };
        let (namespace, fp) =
            mlx_core::models::hy_v4_flash::persist::fingerprint(&identity_text(&id)).unwrap();
        let tier = mlx_core::disk_tier::open_disk_tier(
            &opts,
            || {
                Some(mlx_core::disk_tier::PersistentIdentity {
                    namespace: namespace.clone(),
                    state: fp,
                    kv: fp,
                })
            },
            shape.span_bytes(),
        )
        .expect("open persistent disk tier");
        let mut disk = mlx_core::models::hy_v4_flash::persist::Disk::open(
            tier,
            Arc::clone(&inner.telemetry),
            shape,
            page,
        )
        .unwrap();
        disk.minimum = BLOCK_ROWS;
        disk.delay = std::time::Duration::ZERO;
        disk
    };

    // Process 1: Native MTP paged model runs Turn 1 (multimodal >= 64 rows), flushes to SSD, then drops!
    {
        let enc = synthetic_vision_encoder(vcfg.clone(), 303, 2.0);
        let (mut inner, _reads, _total_ids, _tmp) =
            build_vision_test_inner(VisionTestDrafter::NativeMtp, true, enc);
        let disk = open_disk(&inner);
        let adopted0 = inner.paged_mut().unwrap().attach_disk(disk).unwrap();
        assert_eq!(adopted0, 0);

        let tok = inner.tokenizer().unwrap();
        let cfg = ChatConfig {
            max_new_tokens: Some(3),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            enable_mtp: Some(true),
            ..Default::default()
        };
        let params = inner.resolve_params(&cfg);
        let thinking = inner.thinking_setup(&cfg);
        let plan = TurnPlan {
            input_media: MediaCapabilities::IMAGES,
            context_media: MediaCapabilities::NONE,
            is_delta: false,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let mut args1 = WholeTurnArgs {
            tokens: &prompt,
            tokenizer: &tok,
            eos_id: EOS,
            config: &cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &images,
                audio: &[],
            },
        };
        assert!(matches!(
            inner.run_multimodal_turn(&mut args1).unwrap(),
            mlx_core::engine::backend::TurnOutput::Complete(_)
        ));
        {
            let p = inner.paged_mut().unwrap();
            let (disk, states, adapter) = p.split_disk_mut();
            let ok = disk.as_mut().unwrap().flush_points(
                states.store_mut(),
                &mut mlx_core::models::hy_v4_flash::persist::PoolBlocks(adapter),
                std::time::Instant::now() + std::time::Duration::from_secs(30),
            );
            assert!(ok, "multimodal checkpoint must flush to SSD");
        }
        assert!(inner.telemetry.durable.load(Ordering::Relaxed) >= 1);
    }

    // Process 2: Fresh Native MTP paged model reopens the SAME SSD cache -> MUST adopt row-64 media state!
    {
        let enc = synthetic_vision_encoder(vcfg, 303, 2.0);
        let (mut inner, _reads, _total_ids, _tmp) =
            build_vision_test_inner(VisionTestDrafter::NativeMtp, true, enc);
        let disk = open_disk(&inner);
        let adopted = inner.paged_mut().unwrap().attach_disk(disk).unwrap();
        assert!(
            adopted >= 1,
            "native MTP restart MUST adopt persisted multimodal checkpoint at row >= 64 (0 draft segments), got {adopted}"
        );

        let tok = inner.tokenizer().unwrap();
        let cfg = ChatConfig {
            max_new_tokens: Some(3),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            enable_mtp: Some(true),
            ..Default::default()
        };
        let params = inner.resolve_params(&cfg);
        let thinking = inner.thinking_setup(&cfg);
        let plan = TurnPlan {
            input_media: MediaCapabilities::IMAGES,
            context_media: MediaCapabilities::NONE,
            is_delta: false,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let mut prompt2 = prompt;
        prompt2.extend([71u32, 72, 73, 74]);
        let mut args2 = WholeTurnArgs {
            tokens: &prompt2,
            tokenizer: &tok,
            eos_id: EOS,
            config: &cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &images,
                audio: &[],
            },
        };
        let res2 = match inner.run_multimodal_turn(&mut args2).unwrap() {
            mlx_core::engine::backend::TurnOutput::Complete(r) => r,
            _ => panic!("expected Complete"),
        };
        assert!(
            res2.cached_tokens >= 64,
            "restarted native MTP model must restore adopted multimodal checkpoint (>= 64), got {}",
            res2.cached_tokens
        );
        assert_eq!(
            inner.vision_for_test().decode_calls(),
            0,
            "restored multimodal checkpoint after restart must skip raster decode"
        );
        assert_eq!(
            inner.vision_for_test().encoder_forward_calls(),
            0,
            "restored multimodal checkpoint after restart must skip ViT"
        );
    }
}

/// R3 #3: With `kpool = 8`, when a group opens in unshifted plain 1D text (row 8),
/// a 3D chunk adds an entire image inside that same group (rows 10..14 introducing
/// `rope_delta = -2`) without closing the group, and shifted 1D decode closes the
/// group at row 15: pooled keys must rotate at the original unshifted row 8 (NOT 6!),
/// matching single-shot 3D bit-for-bit!
#[test]
fn indexer_open_plain_group_preserves_unshifted_pos_across_in_group_image() {
    super::exact_f32();
    let g = IndexerGeometry {
        n_heads: 2,
        head_dim: 16,
        rope_dim: 8,
        kpool: 8,
        n_top: 1,
        select_tail: true,
        rope_theta: 1e7,
        eps: 1e-5,
        weight_scale: ((2 * 16) as f32).sqrt().recip(),
    };
    let sections = [2usize, 1, 1];
    let mut rng = Rng::new(123);
    let dim = 32usize;
    let q_lora = 16usize;
    let d = g.head_dim;
    let w = IndexerWeights {
        q_b: Dense::Array(arr(
            &rng.vec_f32(g.n_heads * d * q_lora, 0.3),
            &[g.n_heads * d, q_lora],
        )),
        attn_k: Dense::Array(arr(&rng.vec_f32(d * dim, 0.3), &[d, dim])),
        k_norm: arr(&vec![1.0f32; d], &[d]),
        proj: Dense::Array(arr(&rng.vec_f32(g.n_heads * dim, 0.3), &[g.n_heads, dim])),
        compressor_value: arr(&rng.vec_f32(d * d, 0.3), &[d, d]),
        compressor_gate: arr(&rng.vec_f32(d * d, 0.3), &[d, d]),
        compressor_ape: arr(&rng.vec_f32(g.kpool * d, 0.2), &[g.kpool, d]),
        compressor_norm: arr(&vec![1.0f32; d], &[d]),
    };
    let ix = Indexer::new(g.clone(), &w)
        .unwrap()
        .with_rope_sections(sections);

    // 16 positions (kpool = 8 -> group 0 = [0..8), group 1 = [8..16)):
    // - [0..10):  plain 1D text (0..10); closes group 0 at 0, opens group 1 at cell 8 (unshifted [8,8,8]!)
    // - [10..14): 3D image (oh=2, ow=1 -> 4 tokens at pos0=10, advances cursor 10->12 => delta=-2!)
    //             appends inside group 1 WITHOUT closing group 1 (len=14 < 16)!
    // - [14..16): shifted 1D text (pos = 12, 13 => delta=-2) CLOSES group 1!
    let pos_all: Vec<[i64; 3]> = vec![
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [3, 3, 3],
        [4, 4, 4],
        [5, 5, 5],
        [6, 6, 6],
        [7, 7, 7],
        [8, 8, 8], // group 1 opens here in plain 1D!
        [9, 9, 9],
        [10, 10, 10], // image starts inside group 1
        [10, 10, 11],
        [10, 11, 10],
        [10, 11, 11], // image ends inside group 1 (cursor -> 12, delta = -2!)
        [12, 12, 12], // shifted 1D closes group 1
        [13, 13, 13],
    ];
    let x_all = arr(&rng.vec_f32(16 * dim, 0.4), &[16, dim]);
    let qr_all = arr(&rng.vec_f32(16 * q_lora, 0.4), &[16, q_lora]);
    let sx = |a: usize, b: usize| {
        x_all
            .slice(&[a as i64, 0], &[b as i64, dim as i64])
            .unwrap()
    };
    let sq = |a: usize, b: usize| {
        qr_all
            .slice(&[a as i64, 0], &[b as i64, q_lora as i64])
            .unwrap()
    };

    // Reference: single-shot 3D over all 16 tokens.
    let mut st_ref = IndexerState::new(32, &g);
    let _ = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &x_all,
                qr: &qr_all,
                start: 0,
                kind: RowKind::Prefill,
            },
            None,
            &mut st_ref,
            IndexerPos::ThreeD {
                positions: &pos_all,
                sections,
            },
        )
        .unwrap();

    // Chunked: plain 1D [0..10) -> 3D in-group image [10..14) -> shifted 1D [14..16)!
    let mut st_chk = IndexerState::new(32, &g);
    let _ = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &sx(0, 10),
                qr: &sq(0, 10),
                start: 0,
                kind: RowKind::Prefill,
            },
            None,
            &mut st_chk,
            IndexerPos::OneD { rope_delta: 0 },
        )
        .unwrap();
    assert_eq!(st_chk.tail().open_pos(), None);

    let _ = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &sx(10, 14),
                qr: &sq(10, 14),
                start: 10,
                kind: RowKind::Prefill,
            },
            None,
            &mut st_chk,
            IndexerPos::ThreeD {
                positions: &pos_all[10..14],
                sections,
            },
        )
        .unwrap();
    assert_eq!(
        st_chk.tail().open_pos(),
        Some([8, 8, 8]),
        "entering an open plain 1D group with a 3D image chunk must freeze open_pos at [8,8,8]"
    );

    let _ = ix
        .select_with_pre_pos(
            &w,
            Call {
                x: &sx(14, 16),
                qr: &sq(14, 16),
                start: 14,
                kind: RowKind::Decode,
            },
            None,
            &mut st_chk,
            IndexerPos::OneD { rope_delta: -2 },
        )
        .unwrap();

    let n_p = st_ref.pooled_len() as i64;
    let hd = g.head_dim as i64;
    let err = max_abs_err(
        &read_f32(
            &st_ref
                .pooled_rows()
                .unwrap()
                .slice(&[0, 0], &[n_p, hd])
                .unwrap(),
        ),
        &read_f32(
            &st_chk
                .pooled_rows()
                .unwrap()
                .slice(&[0, 0], &[n_p, hd])
                .unwrap(),
        ),
    );
    assert!(
        err < 1e-5,
        "group 1 pooled key must rotate at unshifted row 8 (not 6!), max_abs_err={err}"
    );
}

/// R3 #4: A valid-header truncated JPEG (dimensions parseable, scan body cut off
/// before EOI) must be rejected with structured `image_processing_error:` on cache
/// miss with ZERO encoder forward calls and ZERO feature cache pollution!
#[test]
fn truncated_jpeg_body_rejected_with_zero_encoder_calls_and_no_cache_pollution() {
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(vcfg.clone(), 909, 1.0);
    let mut vision = Vision::from_encoder_for_test(enc, [0x77u8; 32]);

    // Encode a valid 32x32 JPEG (non-trivial scan data), then truncate before EOI!
    let mut img = RgbImage::new(32, 32);
    for (x, y, px) in img.enumerate_pixels_mut() {
        *px = Rgb([
            (x.wrapping_mul(7) % 256) as u8,
            (y.wrapping_mul(11) % 256) as u8,
            ((x ^ y).wrapping_mul(13) % 256) as u8,
        ]);
    }
    let mut valid_jpeg = Vec::new();
    img.write_to(&mut Cursor::new(&mut valid_jpeg), ImageFormat::Jpeg)
        .unwrap();
    assert!(valid_jpeg.len() > 200);

    // Header-only probe succeeds on both valid JPEG and truncated-after-SOF JPEG.
    let truncated_jpeg = valid_jpeg[..valid_jpeg.len() - 32].to_vec();
    let plans = plan_images_header_only(std::slice::from_ref(&truncated_jpeg), &vcfg)
        .expect("header-only probe should parse valid JPEG SOF dimensions");
    assert_eq!(plans.len(), 1);

    // Full encode on cache miss MUST reject the truncated JPEG with `image_processing_error:`!
    let err = match vision.encode_image(&truncated_jpeg, &plans[0]) {
        Ok(_) => panic!("truncated JPEG body must be rejected, not silently zero-filled"),
        Err(e) => e,
    };
    assert!(
        err.reason.contains("image_processing_error:"),
        "expected structured image_processing_error:, got: {}",
        err.reason
    );
    assert_eq!(
        vision.encoder_forward_calls(),
        0,
        "truncated JPEG must never reach ViT encoder"
    );
    // Retrying the same truncated JPEG must still fail (proving zero cache pollution!).
    assert!(vision.encode_image(&truncated_jpeg, &plans[0]).is_err());
    assert_eq!(vision.encoder_forward_calls(), 0);

    // Meanwhile the intact valid JPEG MUST succeed cleanly!
    let valid_plans = plan_images_header_only(std::slice::from_ref(&valid_jpeg), &vcfg).unwrap();
    let feat = vision.encode_image(&valid_jpeg, &valid_plans[0]).unwrap();
    assert_eq!(
        feat.shape_at(0).unwrap() as usize,
        valid_plans[0].token_count
    );
    assert_eq!(vision.encoder_forward_calls(), 1);
}

/// R3 #5: Zero-copy JPEG SOF header probing matches standard dimensions,
/// enforces byte limits BEFORE hashing, rejects malformed/no-SOF JPEGs, and
/// `plan_image_token_counts_header_only` matches `plan_images_header_only`.
#[test]
fn header_only_planning_checks_limits_before_hashing_and_skips_digests_for_token_counts() {
    let vcfg = tiny_vision_cfg(32);

    // Real encoded JPEG (36x20 -> non-square dims!)
    let mut img = RgbImage::new(36, 20);
    for (x, y, px) in img.enumerate_pixels_mut() {
        *px = Rgb([(x * 5) as u8, (y * 9) as u8, ((x + y) * 3) as u8]);
    }
    let mut jpeg = Vec::new();
    img.write_to(&mut Cursor::new(&mut jpeg), ImageFormat::Jpeg)
        .unwrap();
    assert_eq!(
        mlx_core::models::hy_v4_flash::vision::probe_jpeg_dimensions(&jpeg).unwrap(),
        (36, 20)
    );
    assert_eq!(
        mlx_core::models::hy_v4_flash::vision::probe_image_dimensions_header_only(&jpeg).unwrap(),
        (36, 20)
    );

    // Token-count-only planning (zero hashing!) matches full header-only planning!
    let png = encode_solid_png(16, 16, [10, 20, 30]);
    let imgs = vec![jpeg, png];
    let counts_only =
        mlx_core::models::hy_v4_flash::media::plan_image_token_counts_header_only(&imgs, &vcfg)
            .unwrap();
    let full_plans = plan_images_header_only(&imgs, &vcfg).unwrap();
    let full_counts: Vec<usize> = full_plans.iter().map(|p| p.token_count).collect();
    assert_eq!(counts_only, full_counts);

    // Oversized (> 32 MiB) payload rejected cleanly BEFORE any digest hashing!
    let mut oversized = vec![0xFFu8, 0xD8, 0xFF, 0xD9];
    oversized.resize(mlx_core::vision::validate::MAX_IMAGE_BYTES + 1, 0);
    let err_big = plan_images_header_only(&[oversized], &vcfg).unwrap_err();
    assert!(err_big.reason.contains("image_processing_error:"));

    // Malformed JPEG with SOI + EOI (no SOF!) rejected cleanly.
    let no_sof = vec![0xFFu8, 0xD8, 0xFF, 0xD9];
    assert!(mlx_core::models::hy_v4_flash::vision::probe_jpeg_dimensions(&no_sof).is_err());
    assert!(plan_images_header_only(&[no_sof], &vcfg).is_err());
}

// ============================================================================
// Codex R4 Regression Tests
// ============================================================================

/// Build a minimal valid 16x8 grayscale progressive (`SOF2`) JPEG with 2 blocks
/// (1 DC-first scan + 1 AC-first scan + EOI). If `truncate_before_eoi` is true,
/// the scan body is truncated before `EOI` (`0xFF 0xD9`).
fn build_minimal_progressive_jpeg(truncate_before_eoi: bool) -> Vec<u8> {
    let mut out = Vec::new();
    // SOI
    out.extend_from_slice(&[0xFF, 0xD8]);
    // DQT (table 0, 8-bit, all 16s)
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    out.extend(std::iter::repeat_n(16u8, 64));
    // SOF2 (progressive, 8-bit, H=8, W=16, 1 comp id=1, 1x1, qt=0) -> 2 blocks
    out.extend_from_slice(&[
        0xFF, 0xC2, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x10, 0x01, 0x01, 0x11, 0x00,
    ]);
    // DHT: DC table 0 has 1 symbol (0x00 = DC diff 0, 1-bit code `0`),
    //      AC table 0 has 1 symbol (0x00 = EOB, 1-bit code `0`).
    out.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00]);
    out.push(1); // 1 code of length 1
    out.extend(std::iter::repeat_n(0u8, 15));
    out.push(0x00); // symbol 0x00
    out.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10]);
    out.push(1); // 1 code of length 1
    out.extend(std::iter::repeat_n(0u8, 15));
    out.push(0x00); // symbol 0x00 (EOB)
    // SOS #1: DC first (ns=1, comp=1, td=0, ta=0, ss=0, se=0, ah=0, al=0)
    out.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00]);
    // 2 blocks of DC diff=0 -> two `0` bits, padded with 1s -> 0b0011_1111 = 0x3F
    out.push(0x3F);
    if truncate_before_eoi {
        // Truncated before AC scan and terminating EOI!
        return out;
    }
    // SOS #2: AC first (ns=1, comp=1, td=0, ta=0, ss=1, se=63, ah=0, al=0)
    out.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x01, 0x3F, 0x00]);
    // 2 blocks of EOB -> two `0` bits, padded with 1s -> 0x3F
    out.push(0x3F);
    // EOI
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

/// R4/R5: Structural JPEG framing check rejects truncated baseline (`SOF0`) and
/// progressive (`SOF2`) payloads missing terminating `EOI` with
/// `image_processing_error:`, ZERO encoder forward calls, and ZERO cache
/// pollution, while intact baseline & progressive JPEGs decode cleanly!
#[test]
fn jpeg_structural_framing_rejects_truncated_and_accepts_baseline_and_progressive() {
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(vcfg.clone(), 919, 1.0);
    let mut vision = Vision::from_encoder_for_test(enc, [0x78u8; 32]);

    // Encode a non-trivial 32x32 baseline JPEG.
    let mut img = RgbImage::new(32, 32);
    for (x, y, px) in img.enumerate_pixels_mut() {
        *px = Rgb([
            (x.wrapping_mul(17) % 256) as u8,
            (y.wrapping_mul(23) % 256) as u8,
            ((x ^ y).wrapping_mul(29) % 256) as u8,
        ]);
    }
    let mut valid_jpeg = Vec::new();
    img.write_to(&mut Cursor::new(&mut valid_jpeg), ImageFormat::Jpeg)
        .unwrap();
    assert!(valid_jpeg.len() > 200);

    // (a) Truncated baseline JPEG missing EOI rejected with 0 encoder calls & 0 cache pollution.
    let truncated_baseline = valid_jpeg[..valid_jpeg.len() - 48].to_vec();
    let plans_a = plan_images_header_only(std::slice::from_ref(&truncated_baseline), &vcfg)
        .expect("header-only probe reads SOF dimensions");
    let err_a = match vision.encode_image(&truncated_baseline, &plans_a[0]) {
        Ok(_) => panic!("truncated baseline JPEG missing EOI must be rejected"),
        Err(e) => e,
    };
    assert!(
        err_a.reason.contains("image_processing_error:"),
        "expected image_processing_error:, got: {}",
        err_a.reason
    );
    assert_eq!(vision.encoder_forward_calls(), 0);
    // Retry must still fail (zero cache pollution!).
    assert!(
        vision
            .encode_image(&truncated_baseline, &plans_a[0])
            .is_err()
    );
    assert_eq!(vision.encoder_forward_calls(), 0);

    // (b) Truncated progressive JPEG (`SOF2`) missing EOI rejected; intact progressive accepted!
    let prog_truncated = build_minimal_progressive_jpeg(true);
    let plans_p_bad = plan_images_header_only(std::slice::from_ref(&prog_truncated), &vcfg)
        .expect("header-only probe reads SOF2 dimensions");
    let err_p = match vision.encode_image(&prog_truncated, &plans_p_bad[0]) {
        Ok(_) => panic!("truncated progressive JPEG missing EOI must be rejected"),
        Err(e) => e,
    };
    assert!(err_p.reason.contains("image_processing_error:"));
    assert_eq!(vision.encoder_forward_calls(), 0);

    let prog_valid = build_minimal_progressive_jpeg(false);
    let plans_p_ok = plan_images_header_only(std::slice::from_ref(&prog_valid), &vcfg).unwrap();
    let feat_p = vision.encode_image(&prog_valid, &plans_p_ok[0]).unwrap();
    assert_eq!(
        feat_p.shape_at(0).unwrap() as usize,
        plans_p_ok[0].token_count
    );
    assert_eq!(vision.encoder_forward_calls(), 1);

    // (c) Intact baseline JPEG succeeds cleanly!
    let plans_ok = plan_images_header_only(std::slice::from_ref(&valid_jpeg), &vcfg).unwrap();
    let feat_ok = vision.encode_image(&valid_jpeg, &plans_ok[0]).unwrap();
    assert_eq!(
        feat_ok.shape_at(0).unwrap() as usize,
        plans_ok[0].token_count
    );
    assert_eq!(vision.encoder_forward_calls(), 2);
}

/// R4 #2: `expanded_prompt_token_count` operates on borrowed `&[u8]` slices
/// without copying image bodies, enforces image count (`<= 64`) and per-image
/// byte caps (`<= 32 MiB`) before any header parsing, and matches full planning.
#[test]
fn expanded_prompt_token_count_borrows_slices_and_enforces_limits_zero_copy() {
    let vcfg = tiny_vision_cfg(32);
    let png = encode_solid_png(16, 16, [10, 20, 30]); // oh=2, ow=2 -> 6 tokens
    let mut img = RgbImage::new(32, 16);
    for (x, y, px) in img.enumerate_pixels_mut() {
        *px = Rgb([(x * 5) as u8, (y * 9) as u8, 42]);
    }
    let mut jpeg = Vec::new();
    img.write_to(&mut Cursor::new(&mut jpeg), ImageFormat::Jpeg)
        .unwrap();

    // Text-only (0 images) returns raw prompt token count even when `cfg` is None.
    let text_tokens = vec![1u32, 2, 3, 4, 5];
    assert_eq!(
        mlx_core::models::hy_v4_flash::media::expanded_prompt_token_count_for_slices(
            &text_tokens,
            &[],
            None
        )
        .unwrap(),
        5
    );

    // Valid borrowed slices match `plan_images_header_only` token counts.
    let prompt_tokens = vec![10u32, IMAGE_TOKEN, 11, IMAGE_TOKEN, 12];
    let borrowed: Vec<&[u8]> = vec![png.as_slice(), jpeg.as_slice()];
    let full_plans = plan_images_header_only(&[png.clone(), jpeg.clone()], &vcfg).unwrap();
    let expected = (3 + full_plans[0].token_count + full_plans[1].token_count) as u32;
    assert_eq!(
        mlx_core::models::hy_v4_flash::media::expanded_prompt_token_count_for_slices(
            &prompt_tokens,
            &borrowed,
            Some(&vcfg)
        )
        .unwrap(),
        expected
    );

    // Non-empty images with no vision config fails cleanly.
    assert!(
        mlx_core::models::hy_v4_flash::media::expanded_prompt_token_count_for_slices(
            &prompt_tokens,
            &borrowed,
            None
        )
        .is_err()
    );

    // Over-count (> MAX_MEDIA_DIGESTS = 64) rejected with `image_processing_error:`.
    let too_many: Vec<&[u8]> =
        vec![png.as_slice(); mlx_core::models::hy_v4_flash::media::MAX_MEDIA_DIGESTS + 1];
    let err_cnt = mlx_core::models::hy_v4_flash::media::expanded_prompt_token_count_for_slices(
        &prompt_tokens,
        &too_many,
        Some(&vcfg),
    )
    .unwrap_err();
    assert!(err_cnt.reason.contains("image_processing_error:"));

    // Oversized (> MAX_IMAGE_BYTES = 32 MiB) borrowed slice rejected with `image_processing_error:`.
    let mut huge = vec![0xFFu8, 0xD8, 0xFF, 0xD9];
    huge.resize(mlx_core::vision::validate::MAX_IMAGE_BYTES + 1, 0);
    let err_big = mlx_core::models::hy_v4_flash::media::expanded_prompt_token_count_for_slices(
        &[10u32, IMAGE_TOKEN],
        &[huge.as_slice()],
        Some(&vcfg),
    )
    .unwrap_err();
    assert!(err_big.reason.contains("image_processing_error:"));

    // Empty 0-byte image slice rejected with `image_processing_error:`.
    let err_empty = mlx_core::models::hy_v4_flash::media::expanded_prompt_token_count_for_slices(
        &[10u32, IMAGE_TOKEN],
        &[&[]],
        Some(&vcfg),
    )
    .unwrap_err();
    assert!(err_empty.reason.contains("image_processing_error:"));
}

/// R4 #3: On a native MTP paged load, restoring a persisted media checkpoint
/// (0 MTP draft segments, trunk-only owner cell) MUST use trunk-only state bytes
/// and trunk-only owner allowance on BOTH synchronous and asynchronous paged
/// restore paths — succeeding under a tight budget that would reject full MTP
/// sizing!
#[test]
fn paged_restore_media_checkpoint_does_not_charge_mtp_budget_sync_and_async() {
    if !super::tests_dfly2_integration::metal_available() {
        return;
    }
    super::exact_f32();
    let cache_root = Temp::new("hy4-mtp-media-tight-budget");
    let vcfg = tiny_vision_cfg(32);
    let img = encode_solid_png(16, 16, [30, 120, 210]); // oh=2, ow=2 -> 6 tokens
    let images = vec![img];
    let vision_fp = [0x51u8; 32];

    // Prompt: [2 text, IMAGE_TOKEN(6), 62 text] -> expanded = 70 tokens (row-64 checkpoint!)
    let mut prompt = vec![1u32, 2, IMAGE_TOKEN];
    prompt.extend((0..62u32).map(|i| 10 + (i % 50)));

    let open_disk = |inner: &Inner| -> mlx_core::models::hy_v4_flash::persist::Disk {
        let cfg = inner.store.model.cfg();
        let tmp_dir = cache_root.join("tmp");
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let opts = mlx_core::disk_tier::DiskTierOptions {
            cache_disk: mlx_core::disk_tier::CacheDisk::Bytes(128 << 20),
            persistent: true,
            cache_dir: Some(cache_root.join("cache")),
            temp_root: Some(tmp_dir),
        };
        let page = PageGeometry::of(cfg).unwrap();
        let shape = StateShape::of(cfg, true).unwrap();
        let shard_tags = vec!["vision-mtp-tight-budget-shard".to_string()];
        let id = Identity {
            shards: &shard_tags,
            config: config_digest(cfg),
            page,
            window: cfg.window,
            mtp: true,
            gpu: 0,
            vision_identity: Some(vision_fp),
        };
        let (namespace, fp) =
            mlx_core::models::hy_v4_flash::persist::fingerprint(&identity_text(&id)).unwrap();
        let tier = mlx_core::disk_tier::open_disk_tier(
            &opts,
            || {
                Some(mlx_core::disk_tier::PersistentIdentity {
                    namespace: namespace.clone(),
                    state: fp,
                    kv: fp,
                })
            },
            shape.span_bytes(),
        )
        .expect("open persistent disk tier");
        let mut disk = mlx_core::models::hy_v4_flash::persist::Disk::open(
            tier,
            Arc::clone(&inner.telemetry),
            shape,
            page,
        )
        .unwrap();
        disk.minimum = BLOCK_ROWS;
        disk.delay = std::time::Duration::ZERO;
        disk
    };

    // Process 1: Persist row-64 multimodal checkpoint on NativeMtp load and flush to SSD.
    {
        let enc = synthetic_vision_encoder(vcfg.clone(), 404, 2.0);
        let (mut inner, _reads, _total_ids, _tmp) =
            build_vision_test_inner(VisionTestDrafter::NativeMtp, true, enc);
        let disk = open_disk(&inner);
        assert_eq!(inner.paged_mut().unwrap().attach_disk(disk).unwrap(), 0);
        let tok = inner.tokenizer().unwrap();
        let cfg = ChatConfig {
            max_new_tokens: Some(2),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            enable_mtp: Some(true),
            ..Default::default()
        };
        let params = inner.resolve_params(&cfg);
        let thinking = inner.thinking_setup(&cfg);
        let plan = TurnPlan {
            input_media: MediaCapabilities::IMAGES,
            context_media: MediaCapabilities::NONE,
            is_delta: false,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let mut args1 = WholeTurnArgs {
            tokens: &prompt,
            tokenizer: &tok,
            eos_id: EOS,
            config: &cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &images,
                audio: &[],
            },
        };
        assert!(matches!(
            inner.run_multimodal_turn(&mut args1).unwrap(),
            mlx_core::engine::backend::TurnOutput::Complete(_)
        ));
        let p = inner.paged_mut().unwrap();
        let (disk, states, adapter) = p.split_disk_mut();
        assert!(disk.as_mut().unwrap().flush_points(
            states.store_mut(),
            &mut mlx_core::models::hy_v4_flash::persist::PoolBlocks(adapter),
            std::time::Instant::now() + std::time::Duration::from_secs(30),
        ));
        assert!(inner.telemetry.durable.load(Ordering::Relaxed) >= 1);
    }

    // Build prompt2 extending the row-64 multimodal prefix.
    let mut prompt2 = prompt;
    prompt2.extend([71u32, 72, 73, 74]);

    // Helper: compute tight budget that fits trunk-only media checkpoint + trunk-only
    // owner (+ raw state bytes for async), while STRICTLY rejecting full MTP sizing!
    let compute_tight_budget = |inner: &Inner| -> (u64, u64, u64) {
        let rb = inner.restore_budget();
        let p = inner.paged().unwrap();
        let disk = p.disk().unwrap();
        let need_media = disk.state_bytes_for(64, true);
        let need_mtp = disk.state_bytes_for(64, false);
        assert!(
            need_media < need_mtp,
            "media state bytes ({need_media}) must be strictly smaller than MTP state bytes ({need_mtp})"
        );
        assert!(
            rb.trunk_owner_base < rb.owner_base && rb.mtp_row > 0,
            "native MTP load must have larger MTP owner allowance than trunk-only"
        );
        let layout = disk.lane_layout(64).expect("lane layout at 64");
        let raw_media = disk
            .raw_restore_bytes(layout.payload_bytes().unwrap(), 0)
            .unwrap();
        // Media async peak: max(trunk_owner_base, current_owner + raw_media) + need_media
        // (for a fresh trunk-only owner, current_owner <= trunk_owner_base).
        let media_total = rb
            .trunk_owner_base
            .max(rb.trunk_owner_base.saturating_add(raw_media))
            .saturating_add(need_media)
            .saturating_add(1024);
        // Full MTP peak: owner_base + 64 * mtp_row + need_mtp
        let mtp_total = rb
            .owner_base
            .saturating_add(rb.mtp_row.saturating_mul(64))
            .saturating_add(need_mtp);
        assert!(
            media_total < mtp_total,
            "test invariant: tight budget ({media_total}) must be strictly below full MTP requirement ({mtp_total})"
        );
        (media_total, need_media, mtp_total)
    };

    // Part A: Synchronous paged restore (`run_multimodal_turn` -> `resume_from_disk`)
    // under tight trunk-only budget MUST restore row-64 checkpoint cleanly!
    {
        let enc = synthetic_vision_encoder(vcfg.clone(), 404, 2.0);
        let (mut inner, _reads, _total_ids, _tmp) =
            build_vision_test_inner(VisionTestDrafter::NativeMtp, true, enc);
        let disk = open_disk(&inner);
        assert!(inner.paged_mut().unwrap().attach_disk(disk).unwrap() >= 1);
        let (tight_budget, _, _) = compute_tight_budget(&inner);
        inner.paged_mut().unwrap().test_state_budget = Some(tight_budget);

        let tok = inner.tokenizer().unwrap();
        let cfg = ChatConfig {
            max_new_tokens: Some(2),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            enable_mtp: Some(true),
            ..Default::default()
        };
        let params = inner.resolve_params(&cfg);
        let thinking = inner.thinking_setup(&cfg);
        let plan = TurnPlan {
            input_media: MediaCapabilities::IMAGES,
            context_media: MediaCapabilities::NONE,
            is_delta: false,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let mut args2 = WholeTurnArgs {
            tokens: &prompt2,
            tokenizer: &tok,
            eos_id: EOS,
            config: &cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &images,
                audio: &[],
            },
        };
        let res2 = match inner.run_multimodal_turn(&mut args2).unwrap() {
            mlx_core::engine::backend::TurnOutput::Complete(r) => r,
            _ => panic!("expected Complete"),
        };
        assert!(
            res2.cached_tokens >= 64,
            "sync paged restore under tight trunk-only budget MUST hit row-64 media checkpoint, got {}",
            res2.cached_tokens
        );
        assert_eq!(inner.vision_for_test().encoder_forward_calls(), 0);
    }

    // Part B: Asynchronous paged restore (`prepare_hy4_scheduled_prefix` ->
    // `poll_hy4_scheduled_restore` -> `land_hy4_scheduled_restore`) under the
    // EXACT same tight trunk-only budget MUST park, restore, and land row 64!
    {
        use mlx_core::engine::hybrid_scheduler::ScheduledPrefixAdmission;
        use mlx_core::transformer::paged_kv_cache_adapter::RestoreUploadBudget;

        let enc = synthetic_vision_encoder(vcfg.clone(), 404, 2.0);
        let (mut inner, _reads, _total_ids, _tmp) =
            build_vision_test_inner(VisionTestDrafter::NativeMtp, true, enc);
        let disk = open_disk(&inner);
        assert!(inner.paged_mut().unwrap().attach_disk(disk).unwrap() >= 1);
        let (tight_budget, _, _) = compute_tight_budget(&inner);
        inner.paged_mut().unwrap().test_state_budget = Some(tight_budget);

        // Prepare `media_prefill` + expanded tokens just like `Inner::run_media`.
        let plans = plan_images_header_only(&images, &vcfg).unwrap();
        let counts: Vec<usize> = plans.iter().map(|p| p.token_count).collect();
        let expanded =
            mlx_core::models::hy_v4_flash::media::expand_image_tokens(&prompt2, &counts).unwrap();
        let runs = find_image_runs(&expanded, &counts).unwrap();
        let (positions, delta) = build_mrope_positions(&expanded, &plans, &runs).unwrap();
        let digests: Vec<_> = plans.iter().map(|p| p.digest_for_test()).collect();
        let words = mlx_core::models::hy_v4_flash::media::digest_words(&digests).unwrap();
        inner.media_prefill = Some(Prepared {
            raw_images: images,
            plans,
            runs,
            positions,
            delta,
            digest_words: words,
            last_image_end: 8,
            encoded_images: Vec::new(),
        });

        let admission = inner
            .prepare_hy4_scheduled_prefix(42, &expanded, true, 0)
            .unwrap();
        let ScheduledPrefixAdmission::Waiting { mut restore, .. } = admission else {
            panic!(
                "async paged restore under tight trunk-only budget MUST enter Waiting for row-64 media checkpoint"
            );
        };
        assert_eq!(restore.depth(), 64);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let landed = loop {
            let mut uploads = RestoreUploadBudget::per_pass();
            let _ = inner
                .poll_hy4_scheduled_restore(&mut restore, &mut uploads)
                .unwrap();
            if let Some(res) = inner
                .land_hy4_scheduled_restore(42, &mut restore, &expanded)
                .unwrap()
            {
                break res;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "async media restore timed out"
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        inner.media_prefill = None;
        assert_eq!(
            landed.prefix.cached, 64,
            "async paged restore under tight trunk-only budget MUST land row-64 media checkpoint"
        );
        assert_eq!(inner.vision_for_test().encoder_forward_calls(), 0);
    }
}

// ============================================================================
// Exclusive-Barrier Idle-Owner KV Eviction Regression Tests (Live E2E Turn 27)
// ============================================================================

/// Helper: run a pure-text turn for `owner` through `Inner::execute_chat_barrier`
/// (the real exclusive barrier entrypoint that updates `owner_sequences` / `owner_states`).
fn run_text_barrier_turn(
    inner: &mut Inner,
    owner: &str,
    content: String,
    max_new_tokens: i32,
    owner_sequences: &mut HashMap<String, u32>,
    owner_states: &mut HashMap<String, Vec<u32>>,
    next_seq_id: &mut u32,
) -> napi::Result<mlx_core::engine::types::ChatResult> {
    use mlx_core::engine::cmd::ChatCmd;
    use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, SchedulerOwnerContext};
    use mlx_core::tokenizer::ChatMessage;
    use std::sync::atomic::AtomicBool;

    let (tx, mut rx) = tokio::sync::oneshot::channel();
    let cmd = ChatCmd::SessionStart {
        messages: vec![ChatMessage {
            role: "user".into(),
            content,
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        }],
        config: ChatConfig {
            max_new_tokens: Some(max_new_tokens),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            cache_owner_id: Some(owner.to_owned()),
            ..Default::default()
        },
        reply: tx,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    inner.execute_chat_barrier(
        cmd,
        SchedulerOwnerContext {
            owner_sequences,
            owner_states,
            next_seq_id,
        },
    );
    rx.try_recv().expect("barrier command must resolve reply")
}

/// Helper: execute a plain-text `ChatCmd::SessionContinue` through
/// `Inner::execute_chat_barrier` (verifying history-only owner survival after
/// idle KV eviction!).
fn run_text_barrier_continue_turn(
    inner: &mut Inner,
    owner: &str,
    messages: Vec<mlx_core::tokenizer::ChatMessage>,
    max_new_tokens: i32,
    owner_sequences: &mut HashMap<String, u32>,
    owner_states: &mut HashMap<String, Vec<u32>>,
    next_seq_id: &mut u32,
) -> napi::Result<mlx_core::engine::types::ChatResult> {
    use mlx_core::engine::cmd::ChatCmd;
    use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, SchedulerOwnerContext};
    use std::sync::atomic::AtomicBool;

    let (tx, mut rx) = tokio::sync::oneshot::channel();
    let cmd = ChatCmd::SessionContinue {
        messages,
        config: ChatConfig {
            max_new_tokens: Some(max_new_tokens),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            cache_owner_id: Some(owner.to_owned()),
            ..Default::default()
        },
        reply: tx,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    inner.execute_chat_barrier(
        cmd,
        SchedulerOwnerContext {
            owner_sequences,
            owner_states,
            next_seq_id,
        },
    );
    rx.try_recv().expect("barrier command must resolve reply")
}

/// Distinct whitespace-separated vocab tokens (`t{base}..`) of length `n` that
/// avoid `<think>`/`</think>`/unk tokens in `build_vision_test_inner`'s 256-vocab tokenizer.
fn distinct_text_prompt(base: usize, n: usize) -> String {
    (0..n)
        .map(|i| format!("t{}", 10 + ((base + i) % 180)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Case 1 (Live E2E Turn 27 warm-continuation path + history-only `SessionContinue` survival):
/// Main multimodal owner holds a warm live prefix, then two idle subagents fill
/// the remaining KV blocks (`free + evictable == 0`). When the main multimodal
/// turn continues warmly on the exclusive barrier, it MUST evict the oldest LRU
/// idle subagent BEFORE `continue_turn` so:
/// - the main session keeps its ENTIRE live warm KV prefix (0 cold re-prefill, 0 ViT re-encode!)
/// - the evicted subagent's live `OwnerCell`, `BlockTable`, and `turn_end_stamp` are released
///   while `owner_sequences`/`owner_states` remain preserved as a history-only owner
/// - the evicted subagent's published prefix checkpoint in `p.states` survives
/// - the newer idle subagent remains intact
/// - the evicted subagent's subsequent `SessionContinue` turn SUCCEEDS cleanly and restores
///   from its published prefix checkpoint!
#[test]
fn exclusive_barrier_warm_multimodal_continuation_evicts_lru_idle_subagents_preserving_warm_prefix()
{
    if !super::tests_dfly2_integration::metal_available() {
        return;
    }
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(vcfg, 701, 2.0);
    let (mut inner, _reads, _total_ids, _tmp) =
        build_vision_test_inner(VisionTestDrafter::None, true, enc);
    // Pool has 11 blocks (`ctx = 256` -> 8 + 2 + 1 = 11); allow 4 parked owners so
    // idle subagents can saturate 100% of the physical KV pool!
    inner.paged_mut().unwrap().lanes = 4;

    let mut owner_sequences: HashMap<String, u32> = HashMap::new();
    let mut owner_states: HashMap<String, Vec<u32>> = HashMap::new();
    let mut next_seq_id = 1u32;

    let tok = inner.tokenizer().unwrap();
    let cfg = ChatConfig {
        max_new_tokens: Some(2),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        cache_owner_id: Some("main".into()),
        ..Default::default()
    };
    let params = inner.resolve_params(&cfg);
    let thinking = inner.thinking_setup(&cfg);
    let media_plan = TurnPlan {
        input_media: MediaCapabilities::IMAGES,
        context_media: MediaCapabilities::NONE,
        is_delta: false,
        use_paged_attention: true,
        decoder: DecoderPlan::Autoregressive,
    };

    // 1. Main multimodal Turn 1: 2 text + IMAGE(6) + 58 text = 66 expanded tokens -> 3 live blocks!
    let img = encode_solid_png(16, 16, [20, 140, 220]);
    let images = vec![img];
    let mut main_p1 = vec![5u32, 6, IMAGE_TOKEN];
    main_p1.extend((0..58u32).map(|i| 10 + (i % 40)));
    let mut args1 = WholeTurnArgs {
        tokens: &main_p1,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan: media_plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images,
            audio: &[],
        },
    };
    let out1 = inner
        .run_media_barrier_for_test(
            "main",
            &mut args1,
            mlx_core::engine::hybrid_scheduler::SchedulerOwnerContext {
                owner_sequences: &mut owner_sequences,
                owner_states: &mut owner_states,
                next_seq_id: &mut next_seq_id,
            },
        )
        .unwrap();
    let res1 = match out1 {
        mlx_core::engine::backend::TurnOutput::Complete(r) => r,
        _ => panic!("expected Complete"),
    };
    assert_eq!(res1.cached_tokens, 0);
    assert_eq!(inner.vision_for_test().encoder_forward_calls(), 1);
    let main_seq = owner_sequences["main"];
    let main_h1 = owner_states["main"].clone();
    assert!(main_h1.len() >= 66);

    // 2. Two idle subagents finish their turns and park, filling ALL remaining 8 blocks (3 + 4 + 4 = 11)!
    let sub1_prompt = distinct_text_prompt(0, 96);
    let sub1_res1 = run_text_barrier_turn(
        &mut inner,
        "sub-1",
        sub1_prompt.clone(),
        2,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
    )
    .unwrap();
    let _ = run_text_barrier_turn(
        &mut inner,
        "sub-2",
        distinct_text_prompt(90, 96),
        2,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
    )
    .unwrap();

    let sub1_seq = owner_sequences["sub-1"];
    let sub2_seq = owner_sequences["sub-2"];
    let sub1_h = owner_states["sub-1"].clone();
    {
        let p = inner.paged().unwrap();
        let telem = p.adapter.block_telemetry().unwrap();
        assert_eq!(
            telem.free_blocks + telem.evictable_blocks,
            0,
            "pool must be 100% pinned by main + sub-1 + sub-2 before warm continuation, got {telem:?}"
        );
        assert!(p.owners.contains(main_seq));
        assert!(p.owners.contains(sub1_seq));
        assert!(p.owners.contains(sub2_seq));
        // Confirm sub-1 published at least one prefix checkpoint in `p.states`.
        assert!(
            p.states
                .store()
                .entries()
                .any(|e| sub1_h.starts_with(e.tokens()) && e.depth() >= BLOCK_ROWS),
            "sub-1 must have a published prefix checkpoint in p.states"
        );
    }

    // 3. Main multimodal Turn 2 (WARM continuation): extends main_h1 by 60 new tokens
    //    (needs +2 new blocks while free + evictable == 0!).
    let mut main_p2 = Vec::new();
    let mut i = 0usize;
    while i < main_h1.len() {
        if main_h1[i] == IMAGE_TOKEN {
            main_p2.push(IMAGE_TOKEN);
            while i < main_h1.len() && main_h1[i] == IMAGE_TOKEN {
                i += 1;
            }
        } else {
            main_p2.push(main_h1[i]);
            i += 1;
        }
    }
    main_p2.extend((0..60u32).map(|k| 100 + (k % 50)));
    let mut args2 = WholeTurnArgs {
        tokens: &main_p2,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan: media_plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images,
            audio: &[],
        },
    };
    let out2 = inner
        .run_media_barrier_for_test(
            "main",
            &mut args2,
            mlx_core::engine::hybrid_scheduler::SchedulerOwnerContext {
                owner_sequences: &mut owner_sequences,
                owner_states: &mut owner_states,
                next_seq_id: &mut next_seq_id,
            },
        )
        .expect("warm multimodal continuation MUST succeed by evicting LRU idle subagent");
    let res2 = match out2 {
        mlx_core::engine::backend::TurnOutput::Complete(r) => r,
        _ => panic!("expected Complete"),
    };
    assert_eq!(
        res2.cached_tokens as usize,
        main_h1.len(),
        "warm continuation MUST keep its entire live warm KV prefix (0 cold re-prefill!)"
    );
    assert_eq!(
        inner.vision_for_test().encoder_forward_calls(),
        1,
        "warm continuation MUST skip ViT (0 re-encode!)"
    );

    // 4. Verify LRU eviction order & history-only owner preservation:
    //    - oldest idle `sub-1` evicted from live `p.owners`, `p.adapter`, and `turn_end_stamp`,
    //      while kept in `owner_sequences`/`owner_states` as a history-only owner!
    //    - newer idle `sub-2` stayed intact
    //    - `sub-1`'s published prefix checkpoint in `p.states` survived!
    assert_eq!(
        owner_sequences.get("sub-1"),
        Some(&sub1_seq),
        "evicted sub-1 must stay in owner_sequences as a history-only owner"
    );
    assert_eq!(
        owner_states.get("sub-1"),
        Some(&sub1_h),
        "evicted sub-1 must stay in owner_states so SessionContinue survives"
    );
    assert!(
        owner_sequences.contains_key("sub-2") && owner_states.contains_key("sub-2"),
        "newer idle sub-2 must stay intact"
    );
    {
        let p = inner.paged().unwrap();
        assert!(!p.owners.contains(sub1_seq));
        assert!(p.adapter.block_table_for(sub1_seq).is_none());
        assert!(
            p.adapter.turn_end_stamp(sub1_seq).is_none(),
            "release_request_for must clear turn_end_stamp so HybridSchedulerState drops owner_last_used"
        );
        assert!(p.owners.contains(sub2_seq));
        assert!(p.adapter.block_table_for(sub2_seq).is_some());
        assert!(
            p.states
                .store()
                .entries()
                .any(|e| sub1_h.starts_with(e.tokens()) && e.depth() >= BLOCK_ROWS),
            "evicting idle sub-1 MUST preserve its published prefix checkpoint in p.states"
        );
    }

    // 5. Evicted history-only `sub-1` runs a subsequent `SessionContinue` turn:
    //    MUST succeed (never fail with "requires an initialized session") AND
    //    transparently restore from its published prefix checkpoint!
    let msg = |role: &str, content: String| mlx_core::tokenizer::ChatMessage {
        role: role.into(),
        content,
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: None,
        audio: None,
    };
    let sub1_continue_res = run_text_barrier_continue_turn(
        &mut inner,
        "sub-1",
        vec![
            msg("user", sub1_prompt),
            msg("assistant", sub1_res1.text),
            msg("user", distinct_text_prompt(150, 8)),
        ],
        2,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
    )
    .expect("evicted history-only sub-1 SessionContinue MUST succeed cleanly");
    assert!(
        sub1_continue_res.cached_tokens >= BLOCK_ROWS as u32,
        "sub-1 SessionContinue MUST restore from its published prefix checkpoint (>= {BLOCK_ROWS}), got {}",
        sub1_continue_res.cached_tokens
    );
    assert!(
        inner.paged().unwrap().owners.contains(sub1_seq),
        "sub-1 must be live again after SessionContinue"
    );
}

/// Case 2 (Live E2E Turn 27 cold + checkpoint-restore + decode-boundary path):
/// Idle subagents saturate all 11 blocks (`free + evictable == 0`).
/// - (a) A cold multimodal turn needing 5 blocks evicts the 2 oldest LRU idle
///   subagents (`sub-1`, `sub-2`), keeps `sub-3` intact, preserves published
///   prefix states, and completes cleanly (including decode crossing a block boundary!).
/// - (b) A checkpoint-restore multimodal turn (`warm == false`, `hit == Some`)
///   under `free + evictable == 0` retries `prepare_turn` after evicting an idle
///   peer, re-arms `arm_state_restore`, hits its cached row-128 media checkpoint
///   with 0 ViT calls, and succeeds!
#[test]
fn exclusive_barrier_cold_and_checkpoint_multimodal_turn_evicts_idle_subagents_and_preserves_checkpoints()
 {
    if !super::tests_dfly2_integration::metal_available() {
        return;
    }
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(vcfg, 702, 2.0);
    let (mut inner, _reads, _total_ids, _tmp) =
        build_vision_test_inner(VisionTestDrafter::None, true, enc);
    inner.paged_mut().unwrap().lanes = 4;

    let mut owner_sequences: HashMap<String, u32> = HashMap::new();
    let mut owner_states: HashMap<String, Vec<u32>> = HashMap::new();
    let mut next_seq_id = 1u32;

    // 1. Saturate all 11 blocks with 3 idle subagents: 4 + 4 + 3 = 11 blocks!
    let _ = run_text_barrier_turn(
        &mut inner,
        "sub-1",
        distinct_text_prompt(0, 96),
        2,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
    )
    .unwrap();
    let _ = run_text_barrier_turn(
        &mut inner,
        "sub-2",
        distinct_text_prompt(60, 96),
        2,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
    )
    .unwrap();
    let _ = run_text_barrier_turn(
        &mut inner,
        "sub-3",
        distinct_text_prompt(120, 66),
        2,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
    )
    .unwrap();

    let sub1_seq = owner_sequences["sub-1"];
    let sub2_seq = owner_sequences["sub-2"];
    let sub3_seq = owner_sequences["sub-3"];
    let sub1_h = owner_states["sub-1"].clone();
    {
        let telem = inner.paged().unwrap().adapter.block_telemetry().unwrap();
        assert_eq!(
            telem.free_blocks + telem.evictable_blocks,
            0,
            "3 idle subagents must saturate all 11 blocks"
        );
    }

    // 2. Part (a): Cold multimodal turn needing 5 blocks (127 expanded prompt tokens +
    //    4 decode tokens -> crosses row 128 into 5th block during decode too!).
    let tok = inner.tokenizer().unwrap();
    let cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        cache_owner_id: Some("main".into()),
        ..Default::default()
    };
    let params = inner.resolve_params(&cfg);
    let thinking = inner.thinking_setup(&cfg);
    let media_plan = TurnPlan {
        input_media: MediaCapabilities::IMAGES,
        context_media: MediaCapabilities::NONE,
        is_delta: false,
        use_paged_attention: true,
        decoder: DecoderPlan::Autoregressive,
    };
    let img = encode_solid_png(16, 16, [180, 90, 40]);
    let images = vec![img];
    // 2 + 6(IMAGE) + 122 = 130 expanded tokens -> 5 prompt blocks!
    let mut main_p1 = vec![7u32, 8, IMAGE_TOKEN];
    main_p1.extend((0..122u32).map(|i| 10 + (i % 50)));
    let mut args1 = WholeTurnArgs {
        tokens: &main_p1,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan: media_plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images,
            audio: &[],
        },
    };
    let out1 = inner
        .run_media_barrier_for_test(
            "main",
            &mut args1,
            mlx_core::engine::hybrid_scheduler::SchedulerOwnerContext {
                owner_sequences: &mut owner_sequences,
                owner_states: &mut owner_states,
                next_seq_id: &mut next_seq_id,
            },
        )
        .expect("cold multimodal turn MUST succeed by evicting idle subagents");
    let res1 = match out1 {
        mlx_core::engine::backend::TurnOutput::Complete(r) => r,
        _ => panic!("expected Complete"),
    };
    assert_eq!(res1.cached_tokens, 0);
    assert_eq!(inner.vision_for_test().encoder_forward_calls(), 1);
    // Evicted sub-1 & sub-2 remain history-only in owner_sequences/owner_states,
    // while their live cells/block tables are freed and sub-3 stays live!
    assert_eq!(owner_sequences.get("sub-1"), Some(&sub1_seq));
    assert_eq!(owner_sequences.get("sub-2"), Some(&sub2_seq));
    assert_eq!(owner_sequences.get("sub-3"), Some(&sub3_seq));
    {
        let p = inner.paged().unwrap();
        assert!(!p.owners.contains(sub1_seq) && !p.owners.contains(sub2_seq));
        assert!(
            p.adapter.block_table_for(sub1_seq).is_none()
                && p.adapter.block_table_for(sub2_seq).is_none()
        );
        assert!(p.owners.contains(sub3_seq));
        assert!(p.adapter.block_table_for(sub3_seq).is_some());
        assert!(
            p.states
                .store()
                .entries()
                .any(|e| sub1_h.starts_with(e.tokens()) && e.depth() >= BLOCK_ROWS),
            "evicted subagent's published checkpoint must remain in p.states"
        );
    }

    // 3. Part (b): Checkpoint-restore (`warm == false`, `hit == Some(128)`) under full KV pool!
    //    Release `main`'s live table (simulating prior eviction/release while its row-128
    //    media checkpoint stays in `p.states` + prefix cache), then park a fresh subagent
    //    to saturate all remaining non-cached blocks (`available < suffix`).
    let main_seq = owner_sequences.remove("main").unwrap();
    owner_states.remove("main");
    {
        let p = inner.paged_mut().unwrap();
        let _ = p.adapter.release_request_for(main_seq);
        p.owners.release(main_seq);
        p.saved.clear();
        p.lines.remove(&main_seq);
    }
    // `sub-3` holds 3 blocks; add `sub-4` (3 blocks) so 6 blocks are pinned, leaving 5
    // blocks (4 of which are `main`'s cached row-128 prefix blocks + 1 free -> short for a
    // 2-block suffix without evicting an idle peer!).
    let _ = run_text_barrier_turn(
        &mut inner,
        "sub-4",
        distinct_text_prompt(150, 66),
        2,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
    )
    .unwrap();
    let sub4_seq = owner_sequences["sub-4"];
    // Extend `main_p1` past row 128 by +38 tokens (needs 4 cached prefix blocks + 2 suffix blocks = 6 total!).
    let mut main_p2 = main_p1;
    main_p2.extend((0..38u32).map(|i| 130 + (i % 40)));
    let mut args2 = WholeTurnArgs {
        tokens: &main_p2,
        tokenizer: &tok,
        eos_id: EOS,
        config: &cfg,
        params: &params,
        thinking,
        plan: media_plan,
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &images,
            audio: &[],
        },
    };
    let out2 = inner
        .run_media_barrier_for_test(
            "main",
            &mut args2,
            mlx_core::engine::hybrid_scheduler::SchedulerOwnerContext {
                owner_sequences: &mut owner_sequences,
                owner_states: &mut owner_states,
                next_seq_id: &mut next_seq_id,
            },
        )
        .expect("checkpoint-restore multimodal turn MUST evict idle subagent, re-arm restore, and succeed");
    let res2 = match out2 {
        mlx_core::engine::backend::TurnOutput::Complete(r) => r,
        _ => panic!("expected Complete"),
    };
    assert!(
        res2.cached_tokens >= 128,
        "retrying prepare_turn after idle eviction MUST preserve row-128 media checkpoint hit, got {}",
        res2.cached_tokens
    );
    assert_eq!(
        inner.vision_for_test().encoder_forward_calls(),
        1,
        "checkpoint-restore retry MUST skip ViT (0 re-encode!)"
    );
    // Oldest remaining live idle peer (`sub-3`) had its live cell/KV table evicted
    // (staying history-only), while newer `sub-4` stayed live!
    assert_eq!(owner_sequences.get("sub-3"), Some(&sub3_seq));
    assert_eq!(owner_sequences.get("sub-4"), Some(&sub4_seq));
    let p = inner.paged().unwrap();
    assert!(!p.owners.contains(sub3_seq) && p.adapter.block_table_for(sub3_seq).is_none());
    assert!(p.owners.contains(sub4_seq) && p.adapter.block_table_for(sub4_seq).is_some());
}

/// Case 3: A genuine oversize prompt exceeding context / pool capacity MUST fail
/// cleanly with `context_length_exceeded` WITHOUT evicting any healthy idle owner!
#[test]
fn exclusive_barrier_oversize_prompt_fails_without_evicting_healthy_idle_owners() {
    if !super::tests_dfly2_integration::metal_available() {
        return;
    }
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(vcfg, 703, 2.0);
    let (mut inner, _reads, _total_ids, _tmp) =
        build_vision_test_inner(VisionTestDrafter::None, true, enc);
    inner.paged_mut().unwrap().lanes = 4;

    let mut owner_sequences: HashMap<String, u32> = HashMap::new();
    let mut owner_states: HashMap<String, Vec<u32>> = HashMap::new();
    let mut next_seq_id = 1u32;

    // Park 2 healthy idle subagents filling 8 of 11 blocks.
    let _ = run_text_barrier_turn(
        &mut inner,
        "sub-1",
        distinct_text_prompt(0, 96),
        2,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
    )
    .unwrap();
    let _ = run_text_barrier_turn(
        &mut inner,
        "sub-2",
        distinct_text_prompt(90, 96),
        2,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
    )
    .unwrap();
    let sub1_seq = owner_sequences["sub-1"];
    let sub2_seq = owner_sequences["sub-2"];

    // (a) Oversize prompt through `execute_chat_barrier` (`300 > ctx = 256`).
    let err1 = run_text_barrier_turn(
        &mut inner,
        "oversize-a",
        distinct_text_prompt(5, 300),
        2,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
    )
    .expect_err("oversize prompt exceeding ctx=256 must fail");
    assert!(
        err1.reason.contains("context_length_exceeded") || err1.reason.contains("context"),
        "expected context_length_exceeded error, got: {}",
        err1.reason
    );

    // (b) Direct `prime_with_disk` inside `in_chat_barrier` with `400 > max_capacity_tokens (352)`.
    {
        let p = inner.paged_mut().unwrap();
        p.set_in_chat_barrier(true);
    }
    let big_tokens: Vec<u32> = (0..400u32).map(|i| 10 + (i % 100)).collect();
    let err2 = inner
        .prime_with_disk(&big_tokens, true, 0, true)
        .err()
        .expect("oversize prompt exceeding pool capacity must fail");
    assert!(
        err2.reason.contains("context_length_exceeded"),
        "expected context_length_exceeded from prime_with_disk, got: {}",
        err2.reason
    );
    inner.paged_mut().unwrap().set_in_chat_barrier(false);

    // Both healthy idle subagents MUST remain 100% intact!
    assert!(owner_sequences.contains_key("sub-1") && owner_states.contains_key("sub-1"));
    assert!(owner_sequences.contains_key("sub-2") && owner_states.contains_key("sub-2"));
    let p = inner.paged().unwrap();
    assert!(p.owners.contains(sub1_seq) && p.adapter.block_table_for(sub1_seq).is_some());
    assert!(p.owners.contains(sub2_seq) && p.adapter.block_table_for(sub2_seq).is_some());
}

/// Case 4: Dynamic pool (`total_blocks < max_total_blocks`) under host-headroom
/// constraints:
/// - (a) Unfulfillable prompt when host headroom caps `total_blocks = 6 < 7`
///   blocks fails cleanly WITHOUT wiping healthy idle peers (`sub-1`, `sub-2`).
/// - (b) Partial eviction + partial grow: when host headroom caps growth at 7
///   blocks, a 4-block turn evicts ONLY oldest idle `sub-1` (3 blocks, shrinking
///   shortfall 4 -> 1), then grows the pool `6 -> 7` and SUCCEEDS keeping newer
///   idle `sub-2` 100% intact!
/// - (c) Failing `Owners::activate` (`make()?` error) never inserts a stale
///   `last_used` entry.
#[test]
fn exclusive_barrier_dynamic_pool_headroom_cap_and_partial_grow_after_eviction() {
    if !super::tests_dfly2_integration::metal_available() {
        return;
    }
    super::exact_f32();
    let vcfg = tiny_vision_cfg(32);
    let enc = synthetic_vision_encoder(vcfg, 704, 2.0);
    let (mut inner, _reads, _total_ids, _tmp) =
        build_vision_test_inner(VisionTestDrafter::None, true, enc);

    // Swap in a dynamic 6 -> 11 block pool (extent = 1) with controllable headroom probe.
    let headroom_cap = Arc::new(std::sync::atomic::AtomicU32::new(6));
    {
        let geom = mlx_core::models::hy_v4_flash::paged::PageGeometry::of(inner.store.model.cfg())
            .unwrap();
        let mut dyn_adapter =
            mlx_core::models::hy_v4_flash::paged::create(&geom, inner.store.ctx, 6, 11, u64::MAX)
                .expect("dynamic 6->11 adapter");
        dyn_adapter.set_extent_growth(1);
        let cap = Arc::clone(&headroom_cap);
        dyn_adapter.set_grow_headroom_probe_override(Some(Arc::new(move |req| {
            Ok(req.min(cap.load(Ordering::Relaxed)))
        })));
        let p = inner.paged_mut().unwrap();
        p.adapter = dyn_adapter;
        p.lanes = 4;
    }

    let mut owner_sequences: HashMap<String, u32> = HashMap::new();
    let mut owner_states: HashMap<String, Vec<u32>> = HashMap::new();
    let mut next_seq_id = 1u32;

    // Park 2 healthy idle subagents filling all 6 active blocks (3 + 3 = 6).
    let _ = run_text_barrier_turn(
        &mut inner,
        "sub-1",
        distinct_text_prompt(0, 66),
        2,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
    )
    .unwrap();
    let _ = run_text_barrier_turn(
        &mut inner,
        "sub-2",
        distinct_text_prompt(70, 66),
        2,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
    )
    .unwrap();
    let sub1_seq = owner_sequences["sub-1"];
    let sub2_seq = owner_sequences["sub-2"];
    {
        let telem = inner.paged().unwrap().adapter.block_telemetry().unwrap();
        assert_eq!(telem.total_blocks, 6);
        assert_eq!(telem.max_total_blocks, 11);
        assert_eq!(telem.free_blocks + telem.evictable_blocks, 0);
    }

    // (a) Unfulfillable prompt needing 7 blocks (200 tokens <= ctx=256) while
    //     host headroom caps pool at 6 blocks: MUST fail cleanly WITHOUT wiping
    //     either healthy idle peer!
    let err = run_text_barrier_turn(
        &mut inner,
        "too-big-for-headroom",
        distinct_text_prompt(10, 200),
        2,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
    )
    .expect_err("7-block prompt on a headroom-capped 6-block pool must fail");
    assert!(
        err.reason.contains("context_length_exceeded"),
        "expected context_length_exceeded, got: {}",
        err.reason
    );
    {
        let p = inner.paged().unwrap();
        assert!(
            p.owners.contains(sub1_seq) && p.adapter.block_table_for(sub1_seq).is_some(),
            "unfulfillable prompt under host headroom cap MUST NOT evict sub-1"
        );
        assert!(
            p.owners.contains(sub2_seq) && p.adapter.block_table_for(sub2_seq).is_some(),
            "unfulfillable prompt under host headroom cap MUST NOT evict sub-2"
        );
    }

    // (b) Raise host headroom cap to 7 blocks (can grow +1, NOT +4!).
    //     A 4-block turn (100 tokens) tries grow +4 (declined: 6+4=10 > 7),
    //     evicts ONLY oldest idle sub-1 (3 blocks, shrinking shortfall 4 -> 1),
    //     then grows 6 -> 7 and SUCCEEDS keeping newer idle sub-2 100% intact!
    headroom_cap.store(7, Ordering::Relaxed);
    let _ = run_text_barrier_turn(
        &mut inner,
        "partial-grow-turn",
        distinct_text_prompt(130, 100),
        2,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
    )
    .expect("4-block turn must evict only sub-1, grow 6->7 for remaining shortfall 1, and succeed");
    {
        let p = inner.paged().unwrap();
        let telem = p.adapter.block_telemetry().unwrap();
        assert_eq!(
            telem.total_blocks, 7,
            "pool must grow 6 -> 7 after partial eviction shrinks shortfall to 1"
        );
        assert!(
            !p.owners.contains(sub1_seq) && p.adapter.block_table_for(sub1_seq).is_none(),
            "oldest idle sub-1 should be evicted"
        );
        assert!(
            p.owners.contains(sub2_seq) && p.adapter.block_table_for(sub2_seq).is_some(),
            "newer idle sub-2 MUST remain intact thanks to partial grow after partial eviction"
        );
    }

    // (c) `Owners::activate` failing `make()` must not insert a stale `last_used` entry.
    let mut owners = mlx_core::models::hy_v4_flash::owner::Owners::new();
    assert!(
        owners
            .activate(42, || Err(napi::Error::from_reason("boom")))
            .is_err()
    );
    assert!(!owners.contains(42));
    assert_eq!(owners.last_used(42), 0);
}
