use half::{bf16, f16};
use mlx_core::accelerator::{ActiveBackend, active_backend};
use mlx_core::array::alloc::OutLayout;
use mlx_core::array::{DType, MxArray};
use mlx_core::kernels::attention;
use mlx_core::kernels::gdn;
use mlx_core::kernels::gdn::test_hooks as gdn_hooks;
use mlx_core::kernels::linear;
use mlx_core::kernels::linear::test_hooks as linear_hooks;
use mlx_core::kernels::qwen4::*;
use mlx_core::models::quant_dispatch::kquant_tile_rows;
use mlx_core::utils::gguf::{GgufTensorInfo, GgufTensorType};
use mlx_core::utils::gguf_gpu::test_hooks::{
    TestRepackDst as RepackDst, alloc_for_kind, band_offset_rule, gguf_type, gpu_kind_for,
    gpu_repack_band, gpu_repack_supports_kind, k_quant_format,
};
use mlx_core::utils::gguf_gpu::{GpuRepackKind, gpu_repack_available};
use mlx_core::utils::gguf_kquant::{KQuantScales, repack_kquant};

fn cuda_available() -> bool {
    active_backend() == ActiveBackend::CudaGpu
}

pub(super) struct Rng(u64);
impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    pub(super) fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    pub(super) fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next_u32() & 0x00FF_FFFF) as f32 / 16_777_216.0)
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next_u32() >> 24) as u8).collect()
    }
}

pub(super) fn f32_to_bf16_bits(v: f32) -> u16 {
    bf16::from_f32(v).to_bits()
}
pub(super) fn bf16_bits_to_f32(b: u16) -> f32 {
    bf16::from_bits(b).to_f32()
}
pub(super) fn f32_round_bf16(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}
pub(super) fn sigmoid_f32(x: f32) -> f32 {
    let y = 1.0 / (1.0 + x.abs().exp());
    if x < 0.0 { y } else { 1.0 - y }
}
pub(super) fn silu_bf16(x: f32) -> f32 {
    let xb = f32_round_bf16(x);
    let s = f32_round_bf16(sigmoid_f32(xb));
    f32_round_bf16(xb * s)
}

pub(super) fn bf16_array(vals: &[f32], shape: &[i64]) -> MxArray {
    let bits: Vec<u16> = vals.iter().copied().map(f32_to_bf16_bits).collect();
    MxArray::from_bfloat16(&bits, shape).unwrap()
}

pub(super) fn read_bf16_f32(arr: &MxArray) -> Vec<f32> {
    arr.eval();
    arr.to_uint16_native()
        .unwrap()
        .into_iter()
        .map(bf16_bits_to_f32)
        .collect()
}

pub(super) fn assert_close(
    label: &str,
    got: &[f32],
    want: &[f32],
    max_abs_tol: f32,
    max_rel_tol: f32,
) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let mut max_abs = 0.0f32;
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &w) in got.iter().zip(want) {
        assert!(g.is_finite(), "{label}: non-finite output {g}");
        let d = (g - w).abs();
        if d > max_abs {
            max_abs = d;
        }
        diff_sq += (d as f64) * (d as f64);
        ref_sq += (w as f64) * (w as f64);
    }
    let rel = (diff_sq / (ref_sq + 1e-12)).sqrt() as f32;
    assert!(
        max_abs <= max_abs_tol || rel <= max_rel_tol,
        "{label}: max_abs={max_abs:.6} (tol {max_abs_tol}), rel={rel:.6} (tol {max_rel_tol})"
    );
}

fn repack_staging(blocks: &[u8], pad: usize) -> MxArray {
    let total = pad + blocks.len() + 16;
    let mut buf = vec![0xA5u8; total];
    buf[pad..pad + blocks.len()].copy_from_slice(blocks);
    MxArray::from_uint8(&buf, &[total as i64]).unwrap()
}

fn gguf_row_bytes(kind: GpuRepackKind, k: usize) -> usize {
    let t = gguf_type(kind);
    k / t.block_size() * t.type_size()
}

fn gguf_tensor_info(kind: GpuRepackKind, rows: usize, k: usize) -> GgufTensorInfo {
    GgufTensorInfo {
        name: "test.weight".to_string(),
        n_dims: 2,
        dims: vec![k as u64, rows as u64],
        tensor_type: gguf_type(kind),
        offset: 0,
    }
}

fn cpu_repack_oracle(
    kind: GpuRepackKind,
    layout: OutLayout,
    blocks: &[u8],
    rows: usize,
    k: usize,
) -> (Vec<u32>, Vec<u8>, Vec<u16>) {
    if let Some(format) = k_quant_format(kind) {
        let arrays = repack_kquant(format, blocks, rows, k).unwrap();
        let scales = match arrays.scales {
            KQuantScales::Unsigned(v) => v,
            KQuantScales::Signed(v) => v.into_iter().map(|x| x as u8).collect(),
        };
        if layout == OutLayout::RowMajor {
            return (arrays.weight, scales, arrays.biases);
        }
        let r = rows as i64;
        let per_group = format.scale_bytes_per_group() as i64;
        let super_ratio = format.super_ratio() as i64;
        let per_super = format.bias_entries_per_super_block() as i64;
        let w = MxArray::from_uint32(&arrays.weight, &[r, format.weight_cols(k) as i64]).unwrap();
        let s = MxArray::from_uint8(&scales, &[r, format.scales_cols(k) as i64]).unwrap();
        let b = MxArray::from_float16(&arrays.biases, &[r, format.biases_cols(k) as i64]).unwrap();
        let tw = kquant_tile_rows(&w, format.bits() as i64).unwrap();
        let ts = kquant_tile_rows(&s, super_ratio * per_group).unwrap();
        let tb = kquant_tile_rows(&b, per_super).unwrap();
        MxArray::eval_arrays_with_context(&[&tw, &ts, &tb], "cpu_repack_oracle").unwrap();
        return (
            tw.to_uint32().unwrap().to_vec(),
            ts.to_uint8().unwrap(),
            tb.to_uint16_native().unwrap(),
        );
    }
    let n_blocks = rows * (k / 32);
    match kind {
        GpuRepackKind::Q5_1 => {
            let mut weight = vec![0u32; n_blocks * 5];
            let mut scales = Vec::with_capacity(n_blocks * 2);
            let mut biases = Vec::with_capacity(n_blocks);
            for (i, blk) in blocks.as_chunks::<24>().0.iter().enumerate() {
                scales.extend_from_slice(&blk[0..2]);
                biases.push(u16::from_le_bytes([blk[2], blk[3]]));
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let qs = &blk[8..24];
                let mut acc = 0u64;
                let mut pending = 0u32;
                let mut word = i * 5;
                for val in 0..32 {
                    let (nib, bit) = if val < 16 {
                        (qs[val] & 0x0F, (qh >> val) & 1)
                    } else {
                        let j = val - 16;
                        (qs[j] >> 4, (qh >> (j + 16)) & 1)
                    };
                    acc |= u64::from(u32::from(nib) | (bit << 4)) << pending;
                    pending += 5;
                    while pending >= 32 {
                        weight[word] = acc as u32;
                        acc >>= 32;
                        pending -= 32;
                        word += 1;
                    }
                }
            }
            (weight, scales, biases)
        }
        GpuRepackKind::Q8_0 | GpuRepackKind::Q8_0Bias => {
            let mut weight = vec![0u32; n_blocks * 8];
            let mut scale_u16 = Vec::with_capacity(n_blocks);
            let mut scales = Vec::with_capacity(n_blocks * 2);
            for (i, blk) in blocks.as_chunks::<34>().0.iter().enumerate() {
                scale_u16.push(u16::from_le_bytes([blk[0], blk[1]]));
                scales.extend_from_slice(&blk[0..2]);
                for w in 0..8 {
                    let mut packed = 0u32;
                    for b in 0..4 {
                        let u = blk[2 + w * 4 + b] ^ 0x80;
                        packed |= u32::from(u) << (b * 8);
                    }
                    weight[i * 8 + w] = packed;
                }
            }
            let biases = if kind == GpuRepackKind::Q8_0Bias {
                // Matches Metal's `q8_0_derived_bias` and CPU IEEE f16 (-128 * d,
                // canonicalizing any NaN input to +qNaN 0x7E00).
                scale_u16
                    .iter()
                    .map(|&bits| {
                        if (bits & 0x7FFF) > 0x7C00 {
                            0x7E00
                        } else {
                            f16::from_f32(-128.0 * f16::from_bits(bits).to_f32()).to_bits()
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };
            (weight, scales, biases)
        }
        _ => unreachable!("unexpected affine kind {kind:?}"),
    }
}

fn read_repack_dst(dst: &RepackDst) -> (Vec<u32>, Vec<u8>, Vec<u16>) {
    let s = dst.scales.as_ref().unwrap();
    let mut all = vec![&dst.weight, s];
    all.extend(dst.biases.as_ref());
    MxArray::eval_arrays_with_context(&all, "read_repack_dst").unwrap();
    let scales = match s.dtype().unwrap() {
        DType::Float16 => s
            .to_uint16_native()
            .unwrap()
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect(),
        _ => s.to_uint8().unwrap(),
    };
    let biases = dst
        .biases
        .as_ref()
        .map(|b| b.to_uint16_native().unwrap())
        .unwrap_or_default();
    (dst.weight.to_uint32().unwrap().to_vec(), scales, biases)
}

// =========================================================================
// 1. CUDA GGUF Repack (7 kernels: Q4_K, Q4_K_t64, Q5_K, Q5_K_t64, Q5_1, Q8_0, Q8_0Bias)
// =========================================================================
#[test]
fn cuda_gguf_repack_bit_exact() {
    if !cuda_available() {
        return;
    }
    assert!(
        gpu_repack_available(),
        "CUDA GGUF repack must report available"
    );
    for k in [
        GpuRepackKind::Q4K,
        GpuRepackKind::Q5K,
        GpuRepackKind::Q6K,
        GpuRepackKind::Q5_1,
        GpuRepackKind::Q8_0,
        GpuRepackKind::Q8_0Bias,
    ] {
        assert!(gpu_repack_supports_kind(k), "{k:?} must be supported");
    }
    assert_eq!(
        gpu_kind_for(GgufTensorType::Q6K),
        Some(GpuRepackKind::Q6K),
        "gpu_kind_for(Q6K) must return Some(Q6K) on CUDA"
    );

    let mut rng = Rng::new(0x1122_3344);
    let cases: &[(GpuRepackKind, OutLayout, &[usize], usize)] = &[
        (GpuRepackKind::Q4K, OutLayout::RowMajor, &[1, 64, 65], 2560),
        (GpuRepackKind::Q4K, OutLayout::Tiled64, &[64, 128], 2560),
        (GpuRepackKind::Q5K, OutLayout::RowMajor, &[1, 64, 65], 2560),
        (GpuRepackKind::Q5K, OutLayout::Tiled64, &[64, 128], 2560),
        (GpuRepackKind::Q5_1, OutLayout::RowMajor, &[3, 64], 640),
        (GpuRepackKind::Q8_0, OutLayout::RowMajor, &[3, 64], 640),
        (GpuRepackKind::Q8_0Bias, OutLayout::RowMajor, &[3, 64], 640),
    ];
    for &(kind, layout, splits, k) in cases {
        let total_rows: usize = splits.iter().sum();
        let rb = gguf_row_bytes(kind, k);
        let blocks = rng.bytes(total_rows * rb);
        let pad = 32 + band_offset_rule(kind);
        let staging = repack_staging(&blocks, pad);
        let info = gguf_tensor_info(kind, total_rows, k);
        let mut dst = alloc_for_kind(&info, kind, layout).unwrap();
        let mut row0 = 0usize;
        for &band in splits {
            let off = pad + row0 * rb;
            dst = gpu_repack_band(
                &staging,
                off as u64,
                kind,
                layout,
                k as u32,
                row0 as u32,
                band as u32,
                dst,
            )
            .unwrap();
            row0 += band;
        }
        let got = read_repack_dst(&dst);
        let want = cpu_repack_oracle(kind, layout, &blocks, total_rows, k);
        assert_eq!(got.0, want.0, "{kind:?} {layout:?}: weight mismatch");
        assert_eq!(got.1, want.1, "{kind:?} {layout:?}: scales mismatch");
        assert_eq!(got.2, want.2, "{kind:?} {layout:?}: biases mismatch");
    }

    // Exhaustive 65,536 f16 scale bit patterns for Q8_0Bias `-128 * d` derivation.
    let kind = GpuRepackKind::Q8_0Bias;
    let k = 32 * (usize::from(u16::MAX) + 1);
    let mut blocks = rng.bytes(gguf_row_bytes(kind, k));
    for (blk, d) in blocks.as_chunks_mut::<34>().0.iter_mut().zip(0..=u16::MAX) {
        blk[..2].copy_from_slice(&d.to_le_bytes());
    }
    let staging = repack_staging(&blocks, 2);
    let dst = alloc_for_kind(&gguf_tensor_info(kind, 1, k), kind, OutLayout::RowMajor).unwrap();
    let out = gpu_repack_band(&staging, 2, kind, OutLayout::RowMajor, k as u32, 0, 1, dst).unwrap();
    let got = read_repack_dst(&out);
    let want = cpu_repack_oracle(kind, OutLayout::RowMajor, &blocks, 1, k);
    assert_eq!(got, want, "Q8_0Bias all 65,536 f16 scale bit patterns");

    // Unsupported Q6K rejected cleanly.
    let q6_blocks = rng.bytes(gguf_row_bytes(GpuRepackKind::Q6K, 256));
    let q6_staging = repack_staging(&q6_blocks, 16);
    let q6_dst = alloc_for_kind(
        &gguf_tensor_info(GpuRepackKind::Q6K, 1, 256),
        GpuRepackKind::Q6K,
        OutLayout::RowMajor,
    )
    .unwrap();
    assert!(
        gpu_repack_band(
            &q6_staging,
            16,
            GpuRepackKind::Q6K,
            OutLayout::RowMajor,
            256,
            0,
            1,
            q6_dst,
        )
        .is_err(),
        "Q6K band must return Err on CUDA"
    );
}

// =========================================================================
// 2. Qwen4 MoE Decode/Verify (`M=1,4,8,16`) & Prefill (`M=64`)
// =========================================================================
pub(super) fn build_kquant_bank(
    rng: &mut Rng,
    mode_gu: i32,
    experts: usize,
    rows_per_e: usize,
    k: usize,
) -> (MxArray, MxArray, MxArray, Vec<f32>) {
    // Pack well-scaled synthetic Q4_K (mode=0) or Q5_K (mode=1) blocks, then
    // repack on GPU and dequantize on CPU to build the exact reference weight.
    let kind = if mode_gu == 0 {
        GpuRepackKind::Q4K
    } else {
        GpuRepackKind::Q5K
    };
    let sb_bytes = gguf_type(kind).type_size();
    let sbs = k / 256;
    let total_rows = experts * rows_per_e;
    let mut raw = vec![0u8; total_rows * sbs * sb_bytes];
    for blk in raw.chunks_exact_mut(sb_bytes) {
        let d = f16::from_f32(rng.uniform(0.002, 0.006)).to_bits();
        let dmin = f16::from_f32(rng.uniform(0.001, 0.004)).to_bits();
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin.to_le_bytes());
        for byte in &mut blk[4..] {
            *byte = (rng.next_u32() >> 24) as u8;
        }
    }
    let staging = repack_staging(&raw, 16);
    let info = GgufTensorInfo {
        name: "moe.gu".to_string(),
        n_dims: 3,
        dims: vec![k as u64, rows_per_e as u64, experts as u64],
        tensor_type: gguf_type(kind),
        offset: 0,
    };
    let dst = alloc_for_kind(&info, kind, OutLayout::RowMajor).unwrap();
    let repacked = gpu_repack_band(
        &staging,
        16,
        kind,
        OutLayout::RowMajor,
        k as u32,
        0,
        total_rows as u32,
        dst,
    )
    .unwrap();
    let (w_u32, s_u8, b_u16) = read_repack_dst(&repacked);
    // Dequantize from the repacked format directly so reference math matches K-quant decode.
    let mut deq = vec![0.0f32; total_rows * k];
    let w_cols = if mode_gu == 0 { k * 4 / 32 } else { k * 5 / 32 };
    let s_cols = sbs * 16;
    let b_cols = sbs * 2;
    for row in 0..total_rows {
        let w_row = &w_u32[row * w_cols..(row + 1) * w_cols];
        let s_row = &s_u8[row * s_cols..(row + 1) * s_cols];
        let b_row = &b_u16[row * b_cols..(row + 1) * b_cols];
        let out_row = &mut deq[row * k..(row + 1) * k];
        for sb in 0..sbs {
            let d = f16::from_bits(b_row[sb * 2]).to_f32();
            let dmin = f16::from_bits(b_row[sb * 2 + 1]).to_f32();
            for sub in 0..8 {
                let sc = d * (s_row[sb * 16 + sub * 2] as f32);
                let mn = dmin * (s_row[sb * 16 + sub * 2 + 1] as f32);
                for j in 0..32 {
                    let col = sb * 256 + sub * 32 + j;
                    let q = if mode_gu == 0 {
                        (w_row[col >> 3] >> ((col & 7) * 4)) & 0xF
                    } else {
                        let bit = col * 5;
                        let wi = bit >> 5;
                        let sh = bit & 31;
                        if sh <= 27 {
                            (w_row[wi] >> sh) & 0x1F
                        } else {
                            ((w_row[wi] >> sh) | (w_row[wi + 1] << (32 - sh))) & 0x1F
                        }
                    };
                    out_row[col] = sc * (q as f32) - mn;
                }
            }
        }
    }
    (
        repacked.weight,
        repacked.scales.unwrap(),
        repacked.biases.unwrap(),
        deq,
    )
}

pub(super) fn build_affine_bank(
    rng: &mut Rng,
    bits: i32,
    experts: usize,
    rows_per_e: usize,
    k: usize,
    is_3d: bool,
) -> (MxArray, MxArray, MxArray, Vec<f32>) {
    let kind = if bits == 5 {
        GpuRepackKind::Q5_1
    } else {
        GpuRepackKind::Q8_0Bias
    };
    let blk_bytes = gguf_type(kind).type_size();
    let groups = k / 32;
    let total_rows = experts * rows_per_e;
    let mut raw = vec![0u8; total_rows * groups * blk_bytes];
    for blk in raw.chunks_exact_mut(blk_bytes) {
        if bits == 5 {
            let d = f16::from_f32(rng.uniform(0.002, 0.006)).to_bits();
            let m = f16::from_f32(rng.uniform(-0.08, 0.08)).to_bits();
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            blk[2..4].copy_from_slice(&m.to_le_bytes());
            for byte in &mut blk[4..] {
                *byte = (rng.next_u32() >> 24) as u8;
            }
        } else {
            let d = f16::from_f32(rng.uniform(0.001, 0.003)).to_bits();
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            for byte in &mut blk[2..] {
                *byte = (rng.next_u32() >> 24) as u8;
            }
        }
    }
    let staging = repack_staging(&raw, 4);
    let info = if is_3d {
        GgufTensorInfo {
            name: "moe.dn".to_string(),
            n_dims: 3,
            dims: vec![k as u64, rows_per_e as u64, experts as u64],
            tensor_type: gguf_type(kind),
            offset: 0,
        }
    } else {
        gguf_tensor_info(kind, total_rows, k)
    };
    let dst = alloc_for_kind(&info, kind, OutLayout::RowMajor).unwrap();
    let repacked = gpu_repack_band(
        &staging,
        4,
        kind,
        OutLayout::RowMajor,
        k as u32,
        0,
        total_rows as u32,
        dst,
    )
    .unwrap();
    let (w_u32, s_bytes, b_u16) = read_repack_dst(&repacked);
    let w_cols = k * (bits as usize) / 32;
    let mut deq = vec![0.0f32; total_rows * k];
    for row in 0..total_rows {
        let w_row = &w_u32[row * w_cols..(row + 1) * w_cols];
        let out_row = &mut deq[row * k..(row + 1) * k];
        for g in 0..groups {
            let idx = row * groups + g;
            let sc = f16::from_bits(u16::from_le_bytes([s_bytes[idx * 2], s_bytes[idx * 2 + 1]]))
                .to_f32();
            let bi = f16::from_bits(b_u16[idx]).to_f32();
            for j in 0..32 {
                let col = g * 32 + j;
                let q = if bits == 5 {
                    let bit = col * 5;
                    let wi = bit >> 5;
                    let sh = bit & 31;
                    if sh <= 27 {
                        (w_row[wi] >> sh) & 0x1F
                    } else {
                        ((w_row[wi] >> sh) | (w_row[wi + 1] << (32 - sh))) & 0x1F
                    }
                } else {
                    (w_row[col >> 2] >> ((col & 3) * 8)) & 0xFF
                };
                out_row[col] = sc * (q as f32) + bi;
            }
        }
    }
    (
        repacked.weight,
        repacked.scales.unwrap(),
        repacked.biases.unwrap(),
        deq,
    )
}

fn cpu_moe_ref(
    x: &[f32],
    ids: &[i32],
    scores: &[f32],
    wg: &[f32],
    wu: &[f32],
    wd: &[f32],
    shared: Option<(&[f32], &[f32], &[f32], &[f32])>,
    m: usize,
    top_k: usize,
) -> Vec<f32> {
    const H: usize = 2560;
    const DFF: usize = 640;
    let mut out = vec![0.0f32; m * H];
    let mut mid = vec![0.0f32; DFF];
    for t in 0..m {
        let xt = &x[t * H..(t + 1) * H];
        for k_idx in 0..top_k {
            let e = ids[t * top_k + k_idx] as usize;
            let w_score = scores[t * top_k + k_idx];
            let e_gu = e * DFF * H;
            for n in 0..DFF {
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                let g_row = &wg[e_gu + n * H..e_gu + (n + 1) * H];
                let u_row = &wu[e_gu + n * H..e_gu + (n + 1) * H];
                for c in 0..H {
                    let xv = xt[c] as f64;
                    g_acc += xv * (g_row[c] as f64);
                    u_acc += xv * (u_row[c] as f64);
                }
                let gf = g_acc as f32;
                let silu = gf * sigmoid_f32(gf);
                mid[n] = f32_round_bf16(silu * (u_acc as f32));
            }
            let e_dn = e * H * DFF;
            for h in 0..H {
                let mut d_acc = 0.0f64;
                let d_row = &wd[e_dn + h * DFF..e_dn + (h + 1) * DFF];
                for n in 0..DFF {
                    d_acc += (mid[n] as f64) * (d_row[n] as f64);
                }
                out[t * H + h] += w_score * f32_round_bf16(d_acc as f32);
            }
        }
        if let Some((swg, swu, swd, sgate)) = shared {
            for n in 0..DFF {
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                let g_row = &swg[n * H..(n + 1) * H];
                let u_row = &swu[n * H..(n + 1) * H];
                for c in 0..H {
                    let xv = xt[c] as f64;
                    g_acc += xv * (g_row[c] as f64);
                    u_acc += xv * (u_row[c] as f64);
                }
                let gf = g_acc as f32;
                mid[n] = f32_round_bf16(gf * sigmoid_f32(gf) * (u_acc as f32));
            }
            let sg = sigmoid_f32(sgate[t]);
            for h in 0..H {
                let mut d_acc = 0.0f64;
                let d_row = &swd[h * DFF..(h + 1) * DFF];
                for n in 0..DFF {
                    d_acc += (mid[n] as f64) * (d_row[n] as f64);
                }
                out[t * H + h] += sg * f32_round_bf16(d_acc as f32);
            }
        }
    }
    out.into_iter().map(f32_round_bf16).collect()
}

#[test]
fn qwen4_moe_few_and_prefill_parity() {
    if !cuda_available() {
        return;
    }
    const H: usize = 2560;
    const DFF: usize = 640;
    const E: usize = 16;
    const TOP_K: usize = 10;
    let mut rng = Rng::new(0x5566_7788);

    // Shared Q8_0Bias weights reused across both configs.
    let (swg, ssg, sbg, swg_f) = build_affine_bank(&mut rng, 8, 1, DFF, H, false);
    let (swu, ssu, sbu, swu_f) = build_affine_bank(&mut rng, 8, 1, DFF, H, false);
    let (swd, ssd, sbd, swd_f) = build_affine_bank(&mut rng, 8, 1, H, DFF, false);

    for &(mode_gu, bits_dn, tag) in &[(0, 5, "Q4K+Q5_1"), (1, 8, "Q5K+Q8_0")] {
        let (wg, sg, bg, wg_f) = build_kquant_bank(&mut rng, mode_gu, E, DFF, H);
        let (wu, su, bu, wu_f) = build_kquant_bank(&mut rng, mode_gu, E, DFF, H);
        let (wd, sd, bd, wd_f) = build_affine_bank(&mut rng, bits_dn, E, H, DFF, true);
        let routed = Qwen4MoeRoutedWeights {
            gate_w: &wg,
            gate_s: &sg,
            gate_b: &bg,
            up_w: &wu,
            up_s: &su,
            up_b: &bu,
            down_w: &wd,
            down_s: &sd,
            down_b: &bd,
            mode_gu,
            bits_dn,
        };

        // Few path: M in {1, 4, 8, 16}, both routed-only and routed+shared.
        for m in [1usize, 4, 8, 16] {
            let x_vals: Vec<f32> = (0..m * H)
                .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
                .collect();
            let mut ids = Vec::with_capacity(m * TOP_K);
            let mut scores = Vec::with_capacity(m * TOP_K);
            for t in 0..m {
                let mut sum = 0.0f32;
                let base = (t * 3) % E;
                for k_i in 0..TOP_K {
                    ids.push(((base + k_i) % E) as i32);
                    let s = rng.uniform(0.05, 0.35);
                    scores.push(s);
                    sum += s;
                }
                for s in &mut scores[t * TOP_K..(t + 1) * TOP_K] {
                    *s /= sum;
                }
            }
            let sg_vals: Vec<f32> = (0..m)
                .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
                .collect();

            let x_arr = bf16_array(&x_vals, &[1, m as i64, H as i64]);
            let ids_arr = MxArray::from_int32(&ids, &[1, m as i64, TOP_K as i64]).unwrap();
            let sc_arr = MxArray::from_float32(&scores, &[1, m as i64, TOP_K as i64]).unwrap();
            let sg_arr = bf16_array(&sg_vals, &[1, m as i64, 1]);

            // Routed-only
            let got_routed = moe_routed_shared_few_cuda(&x_arr, &ids_arr, &sc_arr, &routed, None)
                .unwrap()
                .expect("moe_few routed-only admitted");
            let want_routed =
                cpu_moe_ref(&x_vals, &ids, &scores, &wg_f, &wu_f, &wd_f, None, m, TOP_K);
            assert_close(
                &format!("moe_few({tag}, M={m}, routed-only)"),
                &read_bf16_f32(&got_routed),
                &want_routed,
                0.15,
                0.03,
            );

            // Routed + fused shared
            let shared = Qwen4MoeSharedWeights {
                gate_w: &swg,
                gate_s: &ssg,
                gate_b: &sbg,
                up_w: &swu,
                up_s: &ssu,
                up_b: &sbu,
                down_w: &swd,
                down_s: &ssd,
                down_b: &sbd,
                shared_gate: &sg_arr,
            };
            let got_both =
                moe_routed_shared_few_cuda(&x_arr, &ids_arr, &sc_arr, &routed, Some(&shared))
                    .unwrap()
                    .expect("moe_few routed+shared admitted");
            let want_both = cpu_moe_ref(
                &x_vals,
                &ids,
                &scores,
                &wg_f,
                &wu_f,
                &wd_f,
                Some((&swg_f, &swu_f, &swd_f, &sg_vals)),
                m,
                TOP_K,
            );
            assert_close(
                &format!("moe_few({tag}, M={m}, routed+shared)"),
                &read_bf16_f32(&got_both),
                &want_both,
                0.15,
                0.03,
            );
        }

        // Prefill path: M=64 (with hot expert 0 selected by all 64 tokens -> cnt=64 > BM=32!).
        let m = 64usize;
        let x_vals: Vec<f32> = (0..m * H)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let mut ids = Vec::with_capacity(m * TOP_K);
        let mut scores = Vec::with_capacity(m * TOP_K);
        for t in 0..m {
            let mut sum = 0.0f32;
            ids.push(0); // Force multi-tile hot expert (64 tokens -> 2 tiles of 32)
            let s0 = rng.uniform(0.1, 0.3);
            scores.push(s0);
            sum += s0;
            for k_i in 1..TOP_K {
                let e = 1 + ((t + k_i) % (E - 1));
                ids.push(e as i32);
                let s = rng.uniform(0.05, 0.25);
                scores.push(s);
                sum += s;
            }
            for s in &mut scores[t * TOP_K..(t + 1) * TOP_K] {
                *s /= sum;
            }
        }
        let x_arr = bf16_array(&x_vals, &[1, m as i64, H as i64]);
        let ids_arr = MxArray::from_int32(&ids, &[1, m as i64, TOP_K as i64]).unwrap();
        let sc_arr = MxArray::from_float32(&scores, &[1, m as i64, TOP_K as i64]).unwrap();

        let got_pf = moe_prefill_cuda(&x_arr, &ids_arr, &sc_arr, &routed, None)
            .unwrap()
            .expect("moe_prefill routed-only admitted");
        let want_pf = cpu_moe_ref(&x_vals, &ids, &scores, &wg_f, &wu_f, &wd_f, None, m, TOP_K);
        assert_close(
            &format!("moe_prefill({tag}, M={m}, routed-only)"),
            &read_bf16_f32(&got_pf),
            &want_pf,
            0.20,
            0.035,
        );

        // Prefill + shared_out/shared_gate epilogue
        let sout_vals: Vec<f32> = (0..m * H)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let sg_vals: Vec<f32> = (0..m)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let sout_arr = bf16_array(&sout_vals, &[1, m as i64, H as i64]);
        let sg_arr = bf16_array(&sg_vals, &[1, m as i64, 1]);
        let got_pf_sh = moe_prefill_cuda(
            &x_arr,
            &ids_arr,
            &sc_arr,
            &routed,
            Some((&sout_arr, &sg_arr)),
        )
        .unwrap()
        .expect("moe_prefill +shared admitted");
        let mut want_pf_sh = want_pf;
        for t in 0..m {
            let sg = sigmoid_f32(sg_vals[t]);
            for h in 0..H {
                want_pf_sh[t * H + h] =
                    f32_round_bf16(want_pf_sh[t * H + h] + sg * sout_vals[t * H + h]);
            }
        }
        assert_close(
            &format!("moe_prefill({tag}, M={m}, +shared)"),
            &read_bf16_f32(&got_pf_sh),
            &want_pf_sh,
            0.20,
            0.035,
        );
    }
}

// =========================================================================
// 3. mHC v2: inject_norm, hc_down_act, hc_up_mix (`M=1,4,8,16`)
// =========================================================================
#[test]
fn qwen4_mhc_ops_parity() {
    if !cuda_available() {
        return;
    }
    const H: usize = 2560;
    const HC: usize = 4;
    const W: usize = H * HC;
    const R: usize = 320;
    const EPS: f32 = 1e-6;
    let mut rng = Rng::new(0x99AA_BBCC);

    let nw_f32: Vec<f32> = (0..W).map(|_| rng.uniform(0.7, 1.3)).collect();
    let nw_bf16: Vec<f32> = nw_f32.iter().copied().map(f32_round_bf16).collect();
    let nw_f32_arr = MxArray::from_float32(&nw_f32, &[W as i64]).unwrap();
    let nw_bf16_arr = bf16_array(&nw_bf16, &[W as i64]);

    let (wd, sd, bd, wd_f) = build_affine_bank(&mut rng, 8, 1, R, W, false);
    let (wi_q8, si_q8, bi_q8, wi_q8_f) = build_affine_bank(&mut rng, 8, 1, HC, W, false);
    let (wu, su, bu, wu_f) = build_affine_bank(&mut rng, 8, 1, W, R, false);

    let wi_dense_vals: Vec<f32> = (0..HC * W)
        .map(|_| f32_round_bf16(rng.uniform(-0.05, 0.05)))
        .collect();
    let wi_dense_bf16 = bf16_array(&wi_dense_vals, &[HC as i64, W as i64]);
    let wi_dense_f32 = MxArray::from_float32(&wi_dense_vals, &[HC as i64, W as i64]).unwrap();

    for m in [1usize, 4, 8, 16] {
        let x_vals: Vec<f32> = (0..m * W)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let br_vals: Vec<f32> = (0..m * H)
            .map(|_| f32_round_bf16(rng.uniform(-1.2, 1.2)))
            .collect();
        let g_vals: Vec<f32> = (0..m * HC)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();

        let x_arr = bf16_array(&x_vals, &[1, m as i64, W as i64]);
        let br_arr = bf16_array(&br_vals, &[1, m as i64, H as i64]);
        let g_arr = bf16_array(&g_vals, &[1, m as i64, HC as i64]);

        // inject_norm: (a) with inject + F32 norm_w + w_off=0.0
        let (got_x, got_norm) =
            inject_norm_cuda(&x_arr, Some((&br_arr, &g_arr)), &nw_f32_arr, EPS, 0.0)
                .unwrap()
                .expect("inject_norm admitted");
        let mut ref_x = vec![0.0f32; m * W];
        let mut ref_norm = vec![0.0f32; m * W];
        for t in 0..m {
            for s in 0..HC {
                let mut sq = 0.0f64;
                for h in 0..H {
                    let sp = f32_round_bf16(br_vals[t * H + h] * g_vals[t * HC + s]);
                    let r = f32_round_bf16(x_vals[t * W + s * H + h] + sp);
                    ref_x[t * W + s * H + h] = r;
                    sq += (r as f64) * (r as f64);
                }
                let denom = ((sq / H as f64) as f32 + EPS).sqrt();
                for h in 0..H {
                    let idx = t * W + s * H + h;
                    ref_norm[idx] = f32_round_bf16((ref_x[idx] / denom) * nw_f32[s * H + h]);
                }
            }
        }
        assert_close(
            &format!("inject_norm(M={m}) x_out"),
            &read_bf16_f32(&got_x),
            &ref_x,
            1e-4,
            1e-4,
        );
        assert_close(
            &format!("inject_norm(M={m}) normed"),
            &read_bf16_f32(&got_norm),
            &ref_norm,
            2e-2,
            1e-3,
        );

        // inject_norm: (b) norm-only + BF16 norm_w + w_off=1.0
        let (got_x_noinj, got_norm_bf) = inject_norm_cuda(&x_arr, None, &nw_bf16_arr, EPS, 1.0)
            .unwrap()
            .expect("inject_norm norm-only admitted");
        let mut ref_norm_bf = vec![0.0f32; m * W];
        for t in 0..m {
            for s in 0..HC {
                let mut sq = 0.0f64;
                for h in 0..H {
                    let r = x_vals[t * W + s * H + h];
                    sq += (r as f64) * (r as f64);
                }
                let denom = ((sq / H as f64) as f32 + EPS).sqrt();
                for h in 0..H {
                    let idx = t * W + s * H + h;
                    ref_norm_bf[idx] =
                        f32_round_bf16((x_vals[idx] / denom) * (nw_bf16[s * H + h] + 1.0));
                }
            }
        }
        assert_close(
            &format!("inject_norm(M={m}, no-inject) x"),
            &read_bf16_f32(&got_x_noinj),
            &x_vals,
            0.0,
            0.0,
        );
        assert_close(
            &format!("inject_norm(M={m}, bf16+off1) normed"),
            &read_bf16_f32(&got_norm_bf),
            &ref_norm_bf,
            3e-2,
            1e-3,
        );

        // hc_down_act: inj_mode=1 (Q8_0Bias), inj_mode=0 (None), inj_mode=2 (DenseBf16), inj_mode=4 (DenseFp32)
        let norm_in = bf16_array(&ref_norm, &[1, m as i64, W as i64]);
        let (got_down, got_inj_opt) = hc_down_act_cuda(
            &norm_in,
            &wd,
            &sd,
            &bd,
            Qwen4HcInjectWeight::Q8_0Bias {
                weight: &wi_q8,
                scales: &si_q8,
                biases: &bi_q8,
            },
        )
        .unwrap()
        .expect("hc_down_act(Q8_0Bias) admitted");
        let got_inj = got_inj_opt.expect("inj_mode=1 must return inject_gate");

        let mut ref_down = vec![0.0f32; m * R];
        let mut ref_inj_q8 = vec![0.0f32; m * HC];
        let mut ref_inj_dense = vec![0.0f32; m * HC];
        for t in 0..m {
            let row = &ref_norm[t * W..(t + 1) * W];
            for n in 0..R {
                let mut acc = 0.0f64;
                let wr = &wd_f[n * W..(n + 1) * W];
                for c in 0..W {
                    acc += (row[c] as f64) * (wr[c] as f64);
                }
                let scv = f32_round_bf16(f32_round_bf16(acc as f32) * 0.25);
                ref_down[t * R + n] = silu_bf16(scv);
            }
            for s in 0..HC {
                let mut acc_q8 = 0.0f64;
                let mut acc_d = 0.0f64;
                let wr_q8 = &wi_q8_f[s * W..(s + 1) * W];
                let wr_d = &wi_dense_vals[s * W..(s + 1) * W];
                for c in 0..W {
                    acc_q8 += (row[c] as f64) * (wr_q8[c] as f64);
                    acc_d += (row[c] as f64) * (wr_d[c] as f64);
                }
                let sc_q8 = f32_round_bf16(f32_round_bf16(acc_q8 as f32) * 0.25);
                ref_inj_q8[t * HC + s] = f32_round_bf16(f32_round_bf16(sigmoid_f32(sc_q8)) * 2.0);
                let sc_d = f32_round_bf16(f32_round_bf16(acc_d as f32) * 0.25);
                ref_inj_dense[t * HC + s] = f32_round_bf16(f32_round_bf16(sigmoid_f32(sc_d)) * 2.0);
            }
        }
        assert_close(
            &format!("hc_down_act(M={m}, Q8_0Bias) down"),
            &read_bf16_f32(&got_down),
            &ref_down,
            5e-2,
            5e-3,
        );
        assert_close(
            &format!("hc_down_act(M={m}, Q8_0Bias) inj"),
            &read_bf16_f32(&got_inj),
            &ref_inj_q8,
            5e-2,
            5e-3,
        );

        // inj_mode = 0 (None)
        let (got_down0, got_inj0) =
            hc_down_act_cuda(&norm_in, &wd, &sd, &bd, Qwen4HcInjectWeight::None)
                .unwrap()
                .expect("hc_down_act(None) admitted");
        assert!(got_inj0.is_none());
        assert_close(
            &format!("hc_down_act(M={m}, None) down"),
            &read_bf16_f32(&got_down0),
            &ref_down,
            5e-2,
            5e-3,
        );

        // inj_mode = 2 (DenseBf16) & inj_mode = 4 (DenseFp32)
        for (tag_i, inj_w) in [
            ("DenseBf16", Qwen4HcInjectWeight::DenseBf16(&wi_dense_bf16)),
            ("DenseFp32", Qwen4HcInjectWeight::DenseFp32(&wi_dense_f32)),
        ] {
            let (_, got_inj_d) = hc_down_act_cuda(&norm_in, &wd, &sd, &bd, inj_w)
                .unwrap()
                .expect("hc_down_act(Dense) admitted");
            assert_close(
                &format!("hc_down_act(M={m}, {tag_i}) inj"),
                &read_bf16_f32(got_inj_d.as_ref().unwrap()),
                &ref_inj_dense,
                5e-2,
                5e-3,
            );
        }

        // hc_up_mix
        let down_in = bf16_array(&ref_down, &[1, m as i64, R as i64]);
        let got_mix = hc_up_mix_cuda(&down_in, &norm_in, &wu, &su, &bu)
            .unwrap()
            .expect("hc_up_mix admitted");
        let mut ref_mix = vec![0.0f32; m * H];
        for t in 0..m {
            let drow = &ref_down[t * R..(t + 1) * R];
            for h in 0..H {
                let mut sum4 = 0.0f32;
                for s in 0..HC {
                    let row_idx = s * H + h;
                    let mut acc = 0.0f64;
                    let wr = &wu_f[row_idx * R..(row_idx + 1) * R];
                    for c in 0..R {
                        acc += (drow[c] as f64) * (wr[c] as f64);
                    }
                    let sig = f32_round_bf16(sigmoid_f32(f32_round_bf16(acc as f32)));
                    let p = f32_round_bf16(sig * ref_norm[t * W + row_idx]);
                    sum4 += p;
                }
                ref_mix[t * H + h] = f32_round_bf16(0.25 * sum4);
            }
        }
        assert_close(
            &format!("hc_up_mix(M={m})"),
            &read_bf16_f32(&got_mix),
            &ref_mix,
            5e-2,
            5e-3,
        );
    }
}

// =========================================================================
// 4. QSA Sparse SDPA (`K=4095, Q=1,8,16` causal & tree, `Q=64` prefill)
//    + Dense `sdpa_tc_few` (`GQA=12, Q=1,8,16`)
// =========================================================================
fn cpu_qsa_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    iq: &[f32],
    pooled_k: &[f32],
    tree_mask: Option<&[u32]>,
    hq: usize,
    hkv: usize,
    q_len: usize,
    kv_len: usize,
    num_blocks: usize,
    scale: f32,
) -> Vec<f32> {
    const D: usize = 256;
    const ID: usize = 128;
    let gqa = hq / hkv;
    let base_pos = kv_len - q_len;
    let inv_sqrt_id = 1.0f32 / (ID as f32).sqrt();
    let tree_mode = tree_mask.is_some();
    let mut out = vec![0.0f32; hq * q_len * D];

    for qi in 0..q_len {
        let complete = if tree_mode {
            (base_pos / 4).min(num_blocks)
        } else {
            ((base_pos + qi + 1) / 4).min(num_blocks)
        };
        let selected_blocks: Vec<usize> = if complete <= 512 {
            (0..complete).collect()
        } else {
            let mut scored: Vec<(f32, usize)> = (0..complete)
                .map(|b| {
                    let pk = &pooled_k[b * ID..(b + 1) * ID];
                    let mut s = 0.0f32;
                    for ih in 0..4 {
                        let iqr = &iq[(ih * q_len + qi) * ID..(ih * q_len + qi + 1) * ID];
                        let mut dot = 0.0f32;
                        for d in 0..ID {
                            dot += iqr[d] * pk[d];
                        }
                        s += dot.max(0.0);
                    }
                    (s * inv_sqrt_id, b)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut top: Vec<usize> = scored.into_iter().take(512).map(|(_, b)| b).collect();
            top.sort_unstable();
            top
        };

        // Build exact allowed token list: selected complete blocks + tail tokens.
        let mut toks: Vec<usize> = Vec::with_capacity(selected_blocks.len() * 4 + 16);
        for &b in &selected_blocks {
            for j in 0..4 {
                toks.push(b * 4 + j);
            }
        }
        if let Some(tm) = tree_mask {
            let tail_start = (base_pos / 4) * 4;
            for t in tail_start..base_pos {
                toks.push(t);
            }
            let mask = tm[qi];
            for node in 0..q_len {
                if ((mask >> node) & 1) != 0 {
                    toks.push(base_pos + node);
                }
            }
        } else {
            let end = base_pos + qi + 1;
            let tail_start = complete * 4;
            for t in tail_start..end {
                toks.push(t);
            }
        }

        for h in 0..hq {
            let kh = h / gqa;
            let qrow = &q[(h * q_len + qi) * D..(h * q_len + qi + 1) * D];
            let mut logits = Vec::with_capacity(toks.len());
            let mut max_l = f32::NEG_INFINITY;
            for &ti in &toks {
                let krow = &k[(kh * kv_len + ti) * D..(kh * kv_len + ti + 1) * D];
                let mut dot = 0.0f32;
                for d in 0..D {
                    dot += qrow[d] * krow[d];
                }
                let l = dot * scale;
                if l > max_l {
                    max_l = l;
                }
                logits.push(l);
            }
            let mut sum_e = 0.0f64;
            let mut acc = [0.0f64; D];
            for (&l, &ti) in logits.iter().zip(&toks) {
                let p = ((l - max_l) as f64).exp();
                sum_e += p;
                let vrow = &v[(kh * kv_len + ti) * D..(kh * kv_len + ti + 1) * D];
                for d in 0..D {
                    acc[d] += p * (vrow[d] as f64);
                }
            }
            let inv = 1.0 / sum_e;
            let orow = &mut out[(h * q_len + qi) * D..(h * q_len + qi + 1) * D];
            for d in 0..D {
                orow[d] = f32_round_bf16((acc[d] * inv) as f32);
            }
        }
    }
    out
}

#[test]
fn qwen4_qsa_sparse_sdpa_and_dense_gqa12_parity() {
    if !cuda_available() {
        return;
    }
    const HQ: usize = 24;
    const HKV: usize = 2;
    const GQA: usize = HQ / HKV; // 12
    const D: usize = 256;
    const ID: usize = 128;
    const KV_LEN: usize = 4095;
    const NUM_BLOCKS: usize = KV_LEN / 4; // 1023
    let scale = 1.0f32 / (D as f32).sqrt();
    let idx_scale = 1.0f32 / (ID as f32).sqrt();
    let mut rng = Rng::new(0xCAFE_BABE);

    let k_vals: Vec<f32> = (0..HKV * KV_LEN * D)
        .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
        .collect();
    let v_vals: Vec<f32> = (0..HKV * KV_LEN * D)
        .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
        .collect();
    let pk_vals: Vec<f32> = (0..NUM_BLOCKS * ID)
        .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
        .collect();
    let k_arr = bf16_array(&k_vals, &[1, HKV as i64, KV_LEN as i64, D as i64]);
    let v_arr = bf16_array(&v_vals, &[1, HKV as i64, KV_LEN as i64, D as i64]);
    let pk_arr = bf16_array(&pk_vals, &[NUM_BLOCKS as i64, ID as i64]);

    // 4A. QSA Sparse SDPA causal: Q in {1, 8, 16} (split-K) and Q=64 (prefill fused)
    for q_len in [1usize, 8, 16, 64] {
        let q_vals: Vec<f32> = (0..HQ * q_len * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let iq_vals: Vec<f32> = (0..4 * q_len * ID)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let q_arr = bf16_array(&q_vals, &[1, HQ as i64, q_len as i64, D as i64]);
        let iq_arr = bf16_array(&iq_vals, &[1, 4, q_len as i64, ID as i64]);

        let got = qsa_sparse_sdpa_cuda(
            &q_arr,
            &k_arr,
            &v_arr,
            &iq_arr,
            &pk_arr,
            None,
            KV_LEN as i32,
            NUM_BLOCKS as i32,
            scale,
            idx_scale,
            0,
        )
        .unwrap()
        .expect("qsa_sparse_sdpa causal admitted");
        let want = cpu_qsa_ref(
            &q_vals, &k_vals, &v_vals, &iq_vals, &pk_vals, None, HQ, HKV, q_len, KV_LEN,
            NUM_BLOCKS, scale,
        );
        assert_close(
            &format!("qsa_sparse_sdpa(K={KV_LEN}, Q={q_len}, causal)"),
            &read_bf16_f32(&got),
            &want,
            2.5e-2,
            5e-3,
        );
    }

    // 4B. QSA Sparse SDPA tree mode: Q=8 and Q=16 with branching tree_mask
    for q_len in [8usize, 16] {
        let q_vals: Vec<f32> = (0..HQ * q_len * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let iq_vals: Vec<f32> = (0..4 * q_len * ID)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        // Build binary-like tree: node 0 is root, node i parent is (i-1)/2.
        let mut tm = vec![0u32; q_len];
        for (i, slot) in tm.iter_mut().enumerate() {
            let mut cur = i;
            let mut mask = 1u32 << i;
            while cur > 0 {
                cur = (cur - 1) / 2;
                mask |= 1u32 << cur;
            }
            *slot = mask;
        }
        let q_arr = bf16_array(&q_vals, &[1, HQ as i64, q_len as i64, D as i64]);
        let iq_arr = bf16_array(&iq_vals, &[1, 4, q_len as i64, ID as i64]);
        let tm_arr = MxArray::from_uint32(&tm, &[q_len as i64]).unwrap();

        let got = qsa_sparse_sdpa_cuda(
            &q_arr,
            &k_arr,
            &v_arr,
            &iq_arr,
            &pk_arr,
            Some(&tm_arr),
            KV_LEN as i32,
            NUM_BLOCKS as i32,
            scale,
            idx_scale,
            1,
        )
        .unwrap()
        .expect("qsa_sparse_sdpa tree admitted");
        let want = cpu_qsa_ref(
            &q_vals,
            &k_vals,
            &v_vals,
            &iq_vals,
            &pk_vals,
            Some(&tm),
            HQ,
            HKV,
            q_len,
            KV_LEN,
            NUM_BLOCKS,
            scale,
        );
        assert_close(
            &format!("qsa_sparse_sdpa(K={KV_LEN}, Q={q_len}, tree)"),
            &read_bf16_f32(&got),
            &want,
            2.5e-2,
            5e-3,
        );
    }

    // 4C. Dense SDPA `sdpa_tc_few` GQA=12 (Q=1, 8, 16 causal & Q=16 tree)
    let k_small_len = 512usize;
    let ks_vals: Vec<f32> = (0..HKV * k_small_len * D)
        .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
        .collect();
    let vs_vals: Vec<f32> = (0..HKV * k_small_len * D)
        .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
        .collect();
    let ks_arr = bf16_array(&ks_vals, &[1, HKV as i64, k_small_len as i64, D as i64]);
    let vs_arr = bf16_array(&vs_vals, &[1, HKV as i64, k_small_len as i64, D as i64]);
    let dummy_pk = bf16_array(&vec![0.0; ID], &[1, ID as i64]);

    for q_len in [1usize, 8, 16] {
        let q_vals: Vec<f32> = (0..HQ * q_len * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let q_arr = bf16_array(&q_vals, &[1, HQ as i64, q_len as i64, D as i64]);
        let got = attention::sdpa_causal_few_q1_to_16(
            &q_arr,
            &ks_arr,
            &vs_arr,
            D as i64,
            GQA as i64,
            q_len as i64,
            scale,
        )
        .unwrap()
        .expect("sdpa_tc_few GQA=12 admitted");
        // With num_blocks = 128 <= 512, cpu_qsa_ref attends to ALL causal tokens (exact dense SDPA!).
        let dummy_iq = vec![0.0f32; 4 * q_len * ID];
        let want = cpu_qsa_ref(
            &q_vals,
            &ks_vals,
            &vs_vals,
            &dummy_iq,
            &vec![0.0; 128 * ID],
            None,
            HQ,
            HKV,
            q_len,
            k_small_len,
            128,
            scale,
        );
        assert_close(
            &format!("sdpa_tc_few(GQA=12, Q={q_len}, causal)"),
            &read_bf16_f32(&got),
            &want,
            2.5e-2,
            5e-3,
        );
        let _ = &dummy_pk;
    }

    // Dense SDPA tree with GQA=12, Q=16 (exercises 2-tile M_tile=96!)
    {
        let q_len = 16usize;
        let cache_len = (k_small_len - q_len) as i32;
        let q_vals: Vec<f32> = (0..HQ * q_len * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let mut tm = vec![0u32; q_len];
        for (i, slot) in tm.iter_mut().enumerate() {
            let mut cur = i;
            let mut mask = 1u32 << i;
            while cur > 0 {
                cur = (cur - 1) / 2;
                mask |= 1u32 << cur;
            }
            *slot = mask;
        }
        let q_arr = bf16_array(&q_vals, &[1, HQ as i64, q_len as i64, D as i64]);
        let tm_arr = MxArray::from_uint32(&tm, &[q_len as i64]).unwrap();
        let got = attention::sdpa_tree_few(
            &q_arr,
            &ks_arr,
            &vs_arr,
            &tm_arr,
            cache_len,
            D as i64,
            GQA as i64,
            q_len as i64,
            scale,
        )
        .unwrap()
        .expect("sdpa_tree_few GQA=12 Q=16 admitted");
        let dummy_iq = vec![0.0f32; 4 * q_len * ID];
        let want = cpu_qsa_ref(
            &q_vals,
            &ks_vals,
            &vs_vals,
            &dummy_iq,
            &vec![0.0; 128 * ID],
            Some(&tm),
            HQ,
            HKV,
            q_len,
            k_small_len,
            128,
            scale,
        );
        assert_close(
            "sdpa_tree_few(GQA=12, Q=16)",
            &read_bf16_f32(&got),
            &want,
            2.5e-2,
            5e-3,
        );
    }
}

// =========================================================================
// 5. PLE Layer-1 Fused Gate + Dilated Causal Conv1d (`M=1, 16, 64`)
// =========================================================================
#[test]
fn qwen4_ple_gate_conv_parity() {
    if !cuda_available() {
        return;
    }
    const H: usize = 2560;
    const HC: usize = 4;
    const W: usize = H * HC;
    const KEEP: usize = 9;
    const EPS: f32 = 1e-6;
    let mut rng = Rng::new(0xDEAD_BEEF);

    let wk: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
    let wq: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
    let wc: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
    let cw: Vec<f32> = (0..W * 4).map(|_| rng.uniform(-0.4, 0.4)).collect();

    let wk_f32 = MxArray::from_float32(&wk, &[W as i64]).unwrap();
    let wq_f32 = MxArray::from_float32(&wq, &[W as i64]).unwrap();
    let wc_f32 = MxArray::from_float32(&wc, &[W as i64]).unwrap();
    let cw_f32 = MxArray::from_float32(&cw, &[W as i64, 1, 4]).unwrap();

    let wk_bf_v: Vec<f32> = wk.iter().copied().map(f32_round_bf16).collect();
    let wq_bf_v: Vec<f32> = wq.iter().copied().map(f32_round_bf16).collect();
    let wc_bf_v: Vec<f32> = wc.iter().copied().map(f32_round_bf16).collect();
    let cw_bf_v: Vec<f32> = cw.iter().copied().map(f32_round_bf16).collect();
    let wk_bf = bf16_array(&wk_bf_v, &[W as i64]);
    let wq_bf = bf16_array(&wq_bf_v, &[W as i64]);
    let wc_bf = bf16_array(&wc_bf_v, &[W as i64]);
    let cw_bf = bf16_array(&cw_bf_v, &[W as i64, 4]);

    for &(t_len, fp32_w, fuse_res, has_hist) in &[
        (1usize, true, true, true),
        (16, true, false, true),
        (16, false, true, true),
        (64, true, true, false),
    ] {
        let w_off = if fp32_w { 0.0f32 } else { 1.0f32 };
        let x_v: Vec<f32> = (0..t_len * W)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let k_v: Vec<f32> = (0..t_len * W)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let v_v: Vec<f32> = (0..t_len * H)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let h_v: Vec<f32> = (0..KEEP * W)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();

        let x_arr = bf16_array(&x_v, &[1, t_len as i64, W as i64]);
        let k_arr = bf16_array(&k_v, &[1, t_len as i64, W as i64]);
        let v_arr = bf16_array(&v_v, &[1, t_len as i64, H as i64]);
        let h_arr = bf16_array(&h_v, &[KEEP as i64, W as i64]);

        let (got_x, got_h) = ple_gate_conv_cuda(
            &x_arr,
            &k_arr,
            &v_arr,
            if fp32_w { &wk_f32 } else { &wk_bf },
            if fp32_w { &wq_f32 } else { &wq_bf },
            if fp32_w { &wc_f32 } else { &wc_bf },
            if fp32_w { &cw_f32 } else { &cw_bf },
            has_hist.then_some(&h_arr),
            EPS,
            w_off,
            fuse_res,
        )
        .unwrap()
        .expect("ple_gate_conv_cuda admitted");

        // CPU reference
        let wk_r = if fp32_w { &wk } else { &wk_bf_v };
        let wq_r = if fp32_w { &wq } else { &wq_bf_v };
        let wc_r = if fp32_w { &wc } else { &wc_bf_v };
        let cw_r = if fp32_w { &cw } else { &cw_bf_v };

        let mut gated_val = vec![0.0f32; t_len * W];
        let mut conv_in = vec![0.0f32; t_len * W];
        for t in 0..t_len {
            for s in 0..HC {
                let soff = (t * HC + s) * H;
                let woff = s * H;
                let mut sq_k = 0.0f64;
                let mut sq_q = 0.0f64;
                for h in 0..H {
                    sq_k += (k_v[soff + h] as f64).powi(2);
                    sq_q += (x_v[soff + h] as f64).powi(2);
                }
                let dk = ((sq_k / H as f64) as f32 + EPS).sqrt();
                let dq = ((sq_q / H as f64) as f32 + EPS).sqrt();
                let mut dot = 0.0f64;
                for h in 0..H {
                    let kn = f32_round_bf16((k_v[soff + h] / dk) * (wk_r[woff + h] + w_off));
                    let qn = f32_round_bf16((x_v[soff + h] / dq) * (wq_r[woff + h] + w_off));
                    dot += (kn as f64) * (qn as f64);
                }
                let sc = (dot as f32) / (H as f32).sqrt();
                let sgn = if sc > 0.0 {
                    1.0
                } else if sc < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let ssqrt = sgn * sc.abs().max(1e-6).sqrt();
                let gate = f32_round_bf16(sigmoid_f32(ssqrt));

                let mut sq_gv = 0.0f64;
                for h in 0..H {
                    let gv = f32_round_bf16(gate * v_v[t * H + h]);
                    gated_val[soff + h] = gv;
                    sq_gv += (gv as f64).powi(2);
                }
                let dc = ((sq_gv / H as f64) as f32 + EPS).sqrt();
                for h in 0..H {
                    conv_in[soff + h] =
                        f32_round_bf16((gated_val[soff + h] / dc) * (wc_r[woff + h] + w_off));
                }
            }
        }

        let load_full = |row: usize, c: usize| -> f32 {
            if row < KEEP {
                if has_hist { h_v[row * W + c] } else { 0.0 }
            } else {
                conv_in[(row - KEEP) * W + c]
            }
        };
        let mut ref_out = vec![0.0f32; t_len * W];
        let mut ref_hist = vec![0.0f32; KEEP * W];
        for t in 0..t_len {
            for c in 0..W {
                let acc = load_full(t, c) * cw_r[c * 4]
                    + load_full(t + 3, c) * cw_r[c * 4 + 1]
                    + load_full(t + 6, c) * cw_r[c * 4 + 2]
                    + load_full(t + 9, c) * cw_r[c * 4 + 3];
                let silu = silu_bf16(acc);
                let off = t * W + c;
                let ple = f32_round_bf16(gated_val[off] + silu);
                ref_out[off] = if fuse_res {
                    f32_round_bf16(x_v[off] + ple)
                } else {
                    ple
                };
            }
        }
        for r in 0..KEEP {
            for c in 0..W {
                ref_hist[r * W + c] = load_full(t_len + r, c);
            }
        }
        let tag = format!("ple(T={t_len},fp32={fp32_w},res={fuse_res},hist={has_hist})");
        assert_close(
            &format!("{tag} out"),
            &read_bf16_f32(&got_x),
            &ref_out,
            2e-2,
            1e-3,
        );
        assert_close(
            &format!("{tag} hist"),
            &read_bf16_f32(&got_h),
            &ref_hist,
            2e-2,
            1e-3,
        );
    }
}

#[test]
fn qwen4_ple_gate_conv_tree_parity() {
    if !cuda_available() {
        return;
    }
    const H: usize = 2560;
    const HC: usize = 4;
    const W: usize = H * HC;
    const KEEP: usize = 9;
    const EPS: f32 = 1e-6;
    let mut rng = Rng::new(0xBEEF_CAFE);

    let wk: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
    let wq: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
    let wc: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
    let cw: Vec<f32> = (0..W * 4).map(|_| rng.uniform(-0.4, 0.4)).collect();

    let wk_f32 = MxArray::from_float32(&wk, &[W as i64]).unwrap();
    let wq_f32 = MxArray::from_float32(&wq, &[W as i64]).unwrap();
    let wc_f32 = MxArray::from_float32(&wc, &[W as i64]).unwrap();
    let cw_f32 = MxArray::from_float32(&cw, &[W as i64, 1, 4]).unwrap();

    let wk_bf = bf16_array(&wk, &[W as i64]);
    let wq_bf = bf16_array(&wq, &[W as i64]);
    let wc_bf = bf16_array(&wc, &[W as i64]);
    let cw_bf = bf16_array(&cw, &[W as i64, 4]);

    let t_len = 16usize;
    let x_v: Vec<f32> = (0..t_len * W)
        .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
        .collect();
    let k_v: Vec<f32> = (0..t_len * W)
        .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
        .collect();
    let v_v: Vec<f32> = (0..t_len * H)
        .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
        .collect();
    let h_v: Vec<f32> = (0..KEEP * W)
        .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
        .collect();
    let x_arr = bf16_array(&x_v, &[1, t_len as i64, W as i64]);
    let k_arr = bf16_array(&k_v, &[1, t_len as i64, W as i64]);
    let v_arr = bf16_array(&v_v, &[1, t_len as i64, H as i64]);
    let h_arr = bf16_array(&h_v, &[KEEP as i64, W as i64]);

    let build_taps = |parent: &[i32]| -> MxArray {
        let step_back = |idx: i32| -> i32 {
            if idx >= 0 {
                parent[idx as usize]
            } else {
                idx - 1
            }
        };
        let back3 = |idx: i32| -> i32 { step_back(step_back(step_back(idx))) };
        let mut flat = Vec::with_capacity(parent.len() * 4);
        for i in 0..parent.len() {
            let t3 = i as i32;
            let t2 = back3(t3);
            let t1 = back3(t2);
            let t0 = back3(t1);
            flat.extend_from_slice(&[t0, t1, t2, t3]);
        }
        MxArray::from_int32(&flat, &[parent.len() as i64, 4]).unwrap()
    };

    // 1. Linear chain: taps-mode must be 0-ULP bit-identical to linear ple_gate_conv_cuda.
    let chain_parent: Vec<i32> = (0..t_len as i32).map(|i| i - 1).collect();
    let chain_taps = build_taps(&chain_parent);
    for &(fp32_w, fuse_res, has_hist) in &[
        (true, true, true),
        (false, true, true),
        (true, false, false),
    ] {
        let w_off = if fp32_w { 0.0 } else { 1.0 };
        let (lin_x, lin_h) = ple_gate_conv_cuda(
            &x_arr,
            &k_arr,
            &v_arr,
            if fp32_w { &wk_f32 } else { &wk_bf },
            if fp32_w { &wq_f32 } else { &wq_bf },
            if fp32_w { &wc_f32 } else { &wc_bf },
            if fp32_w { &cw_f32 } else { &cw_bf },
            has_hist.then_some(&h_arr),
            EPS,
            w_off,
            fuse_res,
        )
        .unwrap()
        .expect("linear ple admitted");
        let (tree_x, conv_in) = ple_gate_conv_tree_cuda(
            &x_arr,
            &k_arr,
            &v_arr,
            if fp32_w { &wk_f32 } else { &wk_bf },
            if fp32_w { &wq_f32 } else { &wq_bf },
            if fp32_w { &wc_f32 } else { &wc_bf },
            if fp32_w { &cw_f32 } else { &cw_bf },
            has_hist.then_some(&h_arr),
            Some(&chain_taps),
            EPS,
            w_off,
            fuse_res,
        )
        .unwrap()
        .expect("tree ple admitted");
        assert_eq!(
            tree_x.to_uint16_native().unwrap(),
            lin_x.to_uint16_native().unwrap(),
            "linear-chain tree PLE must be 0-ULP identical (fp32={fp32_w}, res={fuse_res}, hist={has_hist})"
        );
        // Rebuilt history from last 9 rows of conv_in (since T=16 >= 9) must match lin_h bit-for-bit.
        let rebuilt = conv_in
            .slice_axis(0, (t_len - KEEP) as i64, t_len as i64)
            .unwrap();
        assert_eq!(
            rebuilt.to_uint16_native().unwrap(),
            lin_h.to_uint16_native().unwrap(),
            "rebuilt linear PLE history must be 0-ULP identical"
        );
    }

    // 2. Arbitrary branching tree (depth up to 11 -> exercises all 4 dilated taps across
    //    both committed history and tree ancestors!) vs sequential AR step-by-step.
    // Tree topology (16 nodes, DFS preorder):
    //   0(-1) -> 1(0) -> 2(1) -> 3(2) -> 4(3) -> 5(4) -> 6(5) -> 7(6) -> 8(7) -> 9(8) -> 10(9) -> 11(10)
    //         -> 12(0) -> 13(12) -> 14(13) -> 15(14)
    let tree_parent = [-1i32, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 12, 13, 14];
    let tree_taps = build_taps(&tree_parent);
    let (got_tree_x, got_conv_in) = ple_gate_conv_tree_cuda(
        &x_arr,
        &k_arr,
        &v_arr,
        &wk_f32,
        &wq_f32,
        &wc_f32,
        &cw_f32,
        Some(&h_arr),
        Some(&tree_taps),
        EPS,
        0.0,
        true,
    )
    .unwrap()
    .expect("branching tree ple admitted");
    let got_bits = got_tree_x.to_uint16_native().unwrap();

    // Check every node against running linear ple_gate_conv_cuda along its root-to-node path!
    for node in 0..t_len {
        let mut path = Vec::new();
        let mut cur = node as i32;
        while cur >= 0 {
            path.push(cur as usize);
            cur = tree_parent[cur as usize];
        }
        path.reverse();
        let idx_i32: Vec<i32> = path.iter().map(|&p| p as i32).collect();
        let idx_arr = MxArray::from_int32(&idx_i32, &[idx_i32.len() as i64]).unwrap();
        let px = x_arr.take(&idx_arr, 1).unwrap();
        let pk = k_arr.take(&idx_arr, 1).unwrap();
        let pv = v_arr.take(&idx_arr, 1).unwrap();
        let (ref_x, ref_h) = ple_gate_conv_cuda(
            &px,
            &pk,
            &pv,
            &wk_f32,
            &wq_f32,
            &wc_f32,
            &cw_f32,
            Some(&h_arr),
            EPS,
            0.0,
            true,
        )
        .unwrap()
        .unwrap();
        let ref_bits = ref_x.to_uint16_native().unwrap();
        let last_start = (path.len() - 1) * W;
        assert_eq!(
            &got_bits[node * W..(node + 1) * W],
            &ref_bits[last_start..last_start + W],
            "branching tree PLE node {node} (path {path:?}) must be 0-ULP identical to AR path"
        );

        // Verify commit history reconstruction along this branch (both < 9 and >= 9 lengths).
        let gathered_ci = got_conv_in.take(&idx_arr, 0).unwrap();
        let combined = MxArray::concatenate(&h_arr, &gathered_ci, 0).unwrap();
        let total_rows = (KEEP + path.len()) as i64;
        let rebuilt_h = combined
            .slice_axis(0, total_rows - KEEP as i64, total_rows)
            .unwrap();
        assert_eq!(
            rebuilt_h.to_uint16_native().unwrap(),
            ref_h.to_uint16_native().unwrap(),
            "rebuilt PLE history for path {path:?} must be 0-ULP identical to AR path"
        );
    }
}

/// Regression test (Finding 1): calling `mlx_cuda_release_static_workspaces()`
/// (or `synchronize_and_clear_cache()`) while PLE / static-workspace CUDA
/// kernels are still in flight must NOT free or corrupt the workspace buffers
/// backing those kernels, AND once all streams drain, `get_active_memory()`
/// must drop back to 0.
#[test]
fn cuda_static_workspace_release_concurrent_inflight_safe_and_drains_to_zero() {
    if !cuda_available() {
        return;
    }
    const H: usize = 2560;
    const HC: usize = 4;
    const W: usize = H * HC;
    const KEEP: usize = 9;
    const T: usize = 128;
    const EPS: f32 = 1e-6;

    // Drain prior test residue so we can measure exact active memory return to 0.
    mlx_core::array::synchronize_and_clear_cache();
    let baseline_active = mlx_core::array::get_active_memory();

    {
        let mut rng = Rng::new(0x51A7_1C01);
        let wk: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
        let wq: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
        let wc: Vec<f32> = (0..W).map(|_| rng.uniform(0.5, 1.5)).collect();
        let cw: Vec<f32> = (0..W * 4).map(|_| rng.uniform(-0.4, 0.4)).collect();
        let x_v: Vec<f32> = (0..T * W)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let k_v: Vec<f32> = (0..T * W)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let v_v: Vec<f32> = (0..T * H)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let h_v: Vec<f32> = (0..KEEP * W)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();

        let wk_f32 = MxArray::from_float32(&wk, &[W as i64]).unwrap();
        let wq_f32 = MxArray::from_float32(&wq, &[W as i64]).unwrap();
        let wc_f32 = MxArray::from_float32(&wc, &[W as i64]).unwrap();
        let cw_f32 = MxArray::from_float32(&cw, &[W as i64, 1, 4]).unwrap();
        let x_arr = bf16_array(&x_v, &[1, T as i64, W as i64]);
        let k_arr = bf16_array(&k_v, &[1, T as i64, W as i64]);
        let v_arr = bf16_array(&v_v, &[1, T as i64, H as i64]);
        let h_arr = bf16_array(&h_v, &[KEEP as i64, W as i64]);

        // Clean reference bits before any concurrent workspace release.
        let (ref_x, ref_h) = ple_gate_conv_cuda(
            &x_arr,
            &k_arr,
            &v_arr,
            &wk_f32,
            &wq_f32,
            &wc_f32,
            &cw_f32,
            Some(&h_arr),
            EPS,
            0.0,
            true,
        )
        .unwrap()
        .expect("ple reference admitted");
        let ref_x_bits = ref_x.to_uint16_native().unwrap();
        let ref_h_bits = ref_h.to_uint16_native().unwrap();
        drop((ref_x, ref_h));

        // Spawn a concurrent releaser thread that continuously invokes
        // `mlx_cuda_release_static_workspaces()` while PLE kernels are queued
        // asynchronously and immediately followed by same-size allocations
        // (which would overwrite prematurely freed workspace slabs if
        // `encoder.add_temporary(...)` were missing).
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = std::sync::Arc::clone(&stop);
        let releaser = std::thread::spawn(move || {
            while !stop_bg.load(std::sync::atomic::Ordering::Relaxed) {
                unsafe {
                    mlx_sys::mlx_cuda_release_static_workspaces();
                }
                std::thread::yield_now();
            }
        });

        let mut pending = Vec::with_capacity(16);
        let mut poison_bufs = Vec::with_capacity(16);
        for _ in 0..16 {
            let (out_x, out_h) = ple_gate_conv_cuda(
                &x_arr,
                &k_arr,
                &v_arr,
                &wk_f32,
                &wq_f32,
                &wc_f32,
                &cw_f32,
                Some(&h_arr),
                EPS,
                0.0,
                true,
            )
            .unwrap()
            .expect("ple inflight admitted");
            // Queue asynchronously without synchronizing.
            MxArray::async_eval_arrays_with_context(&[&out_x, &out_h], "ple_ws_race_test").unwrap();
            // Explicitly trigger static workspace release while GPU work is in flight,
            // then allocate and fill a same-sized tensor to clobber any prematurely freed slab.
            unsafe {
                mlx_sys::mlx_cuda_release_static_workspaces();
            }
            let poison = MxArray::full(
                &[T as i64, W as i64],
                napi::Either::A(-7.5),
                Some(DType::BFloat16),
            )
            .unwrap();
            MxArray::async_eval_arrays_with_context(&[&poison], "ple_ws_poison").unwrap();
            pending.push((out_x, out_h));
            poison_bufs.push(poison);
        }

        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        releaser.join().unwrap();

        for (idx, (out_x, out_h)) in pending.into_iter().enumerate() {
            assert_eq!(
                out_x.to_uint16_native().unwrap(),
                ref_x_bits,
                "in-flight PLE output {idx} corrupted by concurrent static workspace release"
            );
            assert_eq!(
                out_h.to_uint16_native().unwrap(),
                ref_h_bits,
                "in-flight PLE history {idx} corrupted by concurrent static workspace release"
            );
        }
        drop(poison_bufs);
    }

    // Once all arrays are dropped and streams drain via `synchronize_and_clear_cache()`,
    // static workspaces must be released so active memory returns to baseline (0).
    mlx_core::array::synchronize_and_clear_cache();
    let after_active = mlx_core::array::get_active_memory();
    assert_eq!(
        after_active, baseline_active,
        "active_memory must return to baseline ({baseline_active}) after drain, got {after_active}"
    );
}

// =========================================================================
// 6. GDN with `sigmoid_gate=true` + FP32 `norm_w` + FP32 `beta`
//    (fused_step, deferred, tree, prefill_chain_gated, replay)
// =========================================================================
fn cpu_gdn_step_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    state_in: &[f32],
    z: &[f32],
    w: &[f32],
    t_len: usize,
    hk: usize,
    hv: usize,
    tiled_heads: bool,
    eps: f32,
    sigmoid_gate: bool,
) -> (Vec<f32>, Vec<f32>) {
    const D: usize = 128;
    let mut state = state_in.to_vec();
    let mut out = vec![0.0f32; t_len * hv * D];
    for h in 0..hv {
        let kh = if tiled_heads { h % hk } else { h / (hv / hk) };
        let s_off = h * D * D;
        for t in 0..t_len {
            let q_row = &q[(t * hk + kh) * D..(t * hk + kh + 1) * D];
            let k_row = &k[(t * hk + kh) * D..(t * hk + kh + 1) * D];
            let v_row = &v[(t * hv + h) * D..(t * hv + h + 1) * D];
            let decay = g[t * hv + h];
            let bt = beta[t * hv + h];
            let mut y_head = [0.0f32; D];
            for dv in 0..D {
                let s_row = &mut state[s_off + dv * D..s_off + (dv + 1) * D];
                let mut kv = 0.0f32;
                for dk in 0..D {
                    kv += s_row[dk] * k_row[dk];
                }
                let delta = (v_row[dv] - decay * kv) * bt;
                let mut y = 0.0f32;
                for dk in 0..D {
                    s_row[dk] = decay * s_row[dk] + k_row[dk] * delta;
                    y += s_row[dk] * q_row[dk];
                }
                y_head[dv] = f32_round_bf16(y);
            }
            let sq: f32 = y_head.iter().map(|&v| v * v).sum();
            let denom = (sq / D as f32 + eps).sqrt();
            let z_row = &z[(t * hv + h) * D..(t * hv + h + 1) * D];
            let o_row = &mut out[(t * hv + h) * D..(t * hv + h + 1) * D];
            for d in 0..D {
                let normed = f32_round_bf16((y_head[d] / denom) * w[d]);
                let sig = sigmoid_f32(z_row[d]);
                o_row[d] = if sigmoid_gate {
                    f32_round_bf16(sig * normed)
                } else {
                    let silu = f32_round_bf16(f32_round_bf16(sig) * z_row[d]);
                    f32_round_bf16(silu * normed)
                };
            }
        }
    }
    (out, state)
}

#[test]
fn qwen4_gdn_sigmoid_gate_and_f32_parity() {
    if !cuda_available() {
        return;
    }
    const HK: usize = 16;
    const HV: usize = 48;
    const D: usize = 128;
    const EPS: f32 = 1e-6;
    let mut rng = Rng::new(0x1357_2468);

    let state0: Vec<f32> = (0..HV * D * D).map(|_| rng.uniform(-0.2, 0.2)).collect();
    let w_f32: Vec<f32> = (0..D).map(|_| rng.uniform(0.5, 1.5)).collect();
    let state0_arr = MxArray::from_float32(&state0, &[1, HV as i64, D as i64, D as i64]).unwrap();
    let w_arr = MxArray::from_float32(&w_f32, &[D as i64]).unwrap();

    let gen_window = |rng: &mut Rng, t: usize| {
        let q: Vec<f32> = (0..t * HK * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.3, 0.3)))
            .collect();
        let k: Vec<f32> = (0..t * HK * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.3, 0.3)))
            .collect();
        let v: Vec<f32> = (0..t * HV * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let g: Vec<f32> = (0..t * HV).map(|_| rng.uniform(0.85, 0.99)).collect();
        let beta: Vec<f32> = (0..t * HV).map(|_| rng.uniform(0.05, 0.95)).collect();
        let z: Vec<f32> = (0..t * HV * D)
            .map(|_| f32_round_bf16(rng.uniform(-2.0, 2.0)))
            .collect();
        (q, k, v, g, beta, z)
    };

    // 6A. fused_step_with_gate(sigmoid_gate=true) for T in {1, 4, 8}
    for t in [1usize, 4, 8] {
        let (q, k, v, g, beta, z) = gen_window(&mut rng, t);
        let qa = bf16_array(&q, &[1, t as i64, HK as i64, D as i64]);
        let ka = bf16_array(&k, &[1, t as i64, HK as i64, D as i64]);
        let va = bf16_array(&v, &[1, t as i64, HV as i64, D as i64]);
        let ga = MxArray::from_float32(&g, &[1, t as i64, HV as i64]).unwrap();
        let ba = MxArray::from_float32(&beta, &[1, t as i64, HV as i64]).unwrap();
        let za = bf16_array(&z, &[1, t as i64, (HV * D) as i64]);

        let (got_y, got_s) = gdn_hooks::fused_step_with_gate(
            &qa,
            &ka,
            &va,
            &ga,
            &ba,
            &state0_arr,
            &za,
            &w_arr,
            EPS,
            true,
            true,
            None,
        )
        .unwrap()
        .expect("gdn::fused_step_with_gate admitted");
        let (want_y, want_s) = cpu_gdn_step_ref(
            &q, &k, &v, &g, &beta, &state0, &z, &w_f32, t, HK, HV, true, EPS, true,
        );
        assert_close(
            &format!("gdn_fused_step(T={t}, sigmoid, f32_w, f32_beta) y"),
            &read_bf16_f32(&got_y),
            &want_y,
            2e-2,
            2e-3,
        );
        got_s.eval();
        assert_close(
            &format!("gdn_fused_step(T={t}, sigmoid) state"),
            &got_s.to_float32().unwrap(),
            &want_s,
            2e-3,
            2e-4,
        );

        // Also verify FP32-beta gdn::replay matches!
        let got_rep = gdn::replay(&ka, &va, &ga, &ba, &state0_arr, t as i32, true)
            .unwrap()
            .expect("gdn::replay FP32 beta admitted");
        got_rep.eval();
        assert_close(
            &format!("gdn_replay(T={t}, f32_beta)"),
            &got_rep.to_float32().unwrap(),
            &want_s,
            2e-3,
            2e-4,
        );
    }

    // 6B. fused_step_deferred_with_gate(sigmoid_gate=true) with prev_keep=4
    {
        let (pq, pk, pv, pg, pbeta, pz) = gen_window(&mut rng, 6);
        let (q, k, v, g, beta, z) = gen_window(&mut rng, 8);
        let pka = bf16_array(&pk, &[1, 6, HK as i64, D as i64]);
        let pva = bf16_array(&pv, &[1, 6, HV as i64, D as i64]);
        let pga = MxArray::from_float32(&pg, &[1, 6, HV as i64]).unwrap();
        let pba = MxArray::from_float32(&pbeta, &[1, 6, HV as i64]).unwrap();
        let qa = bf16_array(&q, &[1, 8, HK as i64, D as i64]);
        let ka = bf16_array(&k, &[1, 8, HK as i64, D as i64]);
        let va = bf16_array(&v, &[1, 8, HV as i64, D as i64]);
        let ga = MxArray::from_float32(&g, &[1, 8, HV as i64]).unwrap();
        let ba = MxArray::from_float32(&beta, &[1, 8, HV as i64]).unwrap();
        let za = bf16_array(&z, &[1, 8, (HV * D) as i64]);

        let (got_y, got_cs) = gdn_hooks::fused_step_deferred_with_gate(
            &qa,
            &ka,
            &va,
            &ga,
            &ba,
            &state0_arr,
            Some((&pka, &pva, &pga, &pba, 4)),
            &za,
            &w_arr,
            EPS,
            true,
            true,
        )
        .unwrap()
        .expect("gdn_deferred(sigmoid) admitted");
        let (_, committed) = cpu_gdn_step_ref(
            &pq[..4 * HK * D],
            &pk[..4 * HK * D],
            &pv[..4 * HV * D],
            &pg[..4 * HV],
            &pbeta[..4 * HV],
            &state0,
            &pz[..4 * HV * D],
            &w_f32,
            4,
            HK,
            HV,
            true,
            EPS,
            true,
        );
        let (want_y, _) = cpu_gdn_step_ref(
            &q, &k, &v, &g, &beta, &committed, &z, &w_f32, 8, HK, HV, true, EPS, true,
        );
        assert_close(
            "gdn_deferred(prev=4, T=8, sigmoid) y",
            &read_bf16_f32(&got_y),
            &want_y,
            2e-2,
            2e-3,
        );
        got_cs.eval();
        assert_close(
            "gdn_deferred(prev=4, T=8, sigmoid) committed_state",
            &got_cs.to_float32().unwrap(),
            &committed,
            2e-3,
            2e-4,
        );
    }

    // 6C. tree_step_deferred_with_gate(sigmoid_gate=true) with branching tree + non-contiguous prev_indices
    {
        let (_, pk, pv, pg, pbeta, _) = gen_window(&mut rng, 6);
        let prev_idx = [0i32, 2, 5];
        let (q, k, v, g, beta, z) = gen_window(&mut rng, 8);
        // Tree: 0(-1) -> 1(0), 2(0); 1 -> 3(1), 4(1); 2 -> 5(2); 3 -> 6(3); 5 -> 7(5)
        let parent = [-1i32, 0, 0, 1, 1, 2, 3, 5];

        let pka = bf16_array(&pk, &[1, 6, HK as i64, D as i64]);
        let pva = bf16_array(&pv, &[1, 6, HV as i64, D as i64]);
        let pga = MxArray::from_float32(&pg, &[1, 6, HV as i64]).unwrap();
        let pba = MxArray::from_float32(&pbeta, &[1, 6, HV as i64]).unwrap();
        let pidx_arr = MxArray::from_int32(&prev_idx, &[3]).unwrap();
        let par_arr = MxArray::from_int32(&parent, &[8]).unwrap();
        let qa = bf16_array(&q, &[1, 8, HK as i64, D as i64]);
        let ka = bf16_array(&k, &[1, 8, HK as i64, D as i64]);
        let va = bf16_array(&v, &[1, 8, HV as i64, D as i64]);
        let ga = MxArray::from_float32(&g, &[1, 8, HV as i64]).unwrap();
        let ba = MxArray::from_float32(&beta, &[1, 8, HV as i64]).unwrap();
        let za = bf16_array(&z, &[1, 8, (HV * D) as i64]);

        let (got_y, got_cs) = gdn_hooks::tree_step_deferred_with_gate(
            &qa,
            &ka,
            &va,
            &ga,
            &ba,
            &state0_arr,
            Some((&pka, &pva, &pga, &pba, 3, Some(&pidx_arr))),
            &par_arr,
            &za,
            &w_arr,
            EPS,
            true,
            true,
        )
        .unwrap()
        .expect("gdn_tree(sigmoid) admitted");

        // Reference: fold prev_idx [0, 2, 5] into state0, then evaluate each node along its path.
        let mut gpk = Vec::new();
        let mut gpv = Vec::new();
        let mut gpg = Vec::new();
        let mut gpb = Vec::new();
        for &pi in &prev_idx {
            let idx = pi as usize;
            gpk.extend_from_slice(&pk[idx * HK * D..(idx + 1) * HK * D]);
            gpv.extend_from_slice(&pv[idx * HV * D..(idx + 1) * HV * D]);
            gpg.extend_from_slice(&pg[idx * HV..(idx + 1) * HV]);
            gpb.extend_from_slice(&pbeta[idx * HV..(idx + 1) * HV]);
        }
        let dummy_q = vec![0.0f32; 3 * HK * D];
        let dummy_z = vec![0.0f32; 3 * HV * D];
        let (_, committed) = cpu_gdn_step_ref(
            &dummy_q, &gpk, &gpv, &gpg, &gpb, &state0, &dummy_z, &w_f32, 3, HK, HV, true, EPS, true,
        );
        let mut want_y = vec![0.0f32; 8 * HV * D];
        for node in 0..8usize {
            let mut path = Vec::new();
            let mut cur = node as i32;
            while cur >= 0 {
                path.push(cur as usize);
                cur = parent[cur as usize];
            }
            path.reverse();
            let plen = path.len();
            let mut pq_p = Vec::new();
            let mut pk_p = Vec::new();
            let mut pv_p = Vec::new();
            let mut pg_p = Vec::new();
            let mut pb_p = Vec::new();
            let mut pz_p = Vec::new();
            for &ti in &path {
                pq_p.extend_from_slice(&q[ti * HK * D..(ti + 1) * HK * D]);
                pk_p.extend_from_slice(&k[ti * HK * D..(ti + 1) * HK * D]);
                pv_p.extend_from_slice(&v[ti * HV * D..(ti + 1) * HV * D]);
                pg_p.extend_from_slice(&g[ti * HV..(ti + 1) * HV]);
                pb_p.extend_from_slice(&beta[ti * HV..(ti + 1) * HV]);
                pz_p.extend_from_slice(&z[ti * HV * D..(ti + 1) * HV * D]);
            }
            let (py, _) = cpu_gdn_step_ref(
                &pq_p, &pk_p, &pv_p, &pg_p, &pb_p, &committed, &pz_p, &w_f32, plen, HK, HV, true,
                EPS, true,
            );
            let last_off = (plen - 1) * HV * D;
            want_y[node * HV * D..(node + 1) * HV * D]
                .copy_from_slice(&py[last_off..last_off + HV * D]);
        }
        assert_close(
            "gdn_tree(prev_idx=[0,2,5], T=8, sigmoid) y",
            &read_bf16_f32(&got_y),
            &want_y,
            2.5e-2,
            3e-3,
        );
        got_cs.eval();
        assert_close(
            "gdn_tree(prev_idx=[0,2,5], T=8, sigmoid) committed_state",
            &got_cs.to_float32().unwrap(),
            &committed,
            2e-3,
            2e-4,
        );
    }

    // 6D. prefill_chain_gated_with_gate(sigmoid_gate=true) for T=48
    {
        let t = 48usize;
        let (q, k, v, g, beta, z) = gen_window(&mut rng, t);
        let qa = bf16_array(&q, &[1, t as i64, HK as i64, D as i64]);
        let ka = bf16_array(&k, &[1, t as i64, HK as i64, D as i64]);
        let va = bf16_array(&v, &[1, t as i64, HV as i64, D as i64]);
        let ga = MxArray::from_float32(&g, &[1, t as i64, HV as i64]).unwrap();
        let ba = MxArray::from_float32(&beta, &[1, t as i64, HV as i64]).unwrap();
        let za = bf16_array(&z, &[1, t as i64, (HV * D) as i64]);

        let (got_y, got_s) = gdn_hooks::prefill_chain_gated_with_gate(
            &qa,
            &ka,
            &va,
            &ga,
            &ba,
            &state0_arr,
            &za,
            &w_arr,
            EPS,
            true,
            true,
        )
        .unwrap()
        .expect("gdn_prefill_chain_gated(sigmoid) admitted");
        let (want_y, want_s) = cpu_gdn_step_ref(
            &q, &k, &v, &g, &beta, &state0, &z, &w_f32, t, HK, HV, true, EPS, true,
        );
        assert_close(
            "gdn_prefill_chain_gated(T=48, sigmoid, f32_w, f32_beta) y",
            &read_bf16_f32(&got_y),
            &want_y,
            2e-2,
            2e-3,
        );
        got_s.eval();
        assert_close(
            "gdn_prefill_chain_gated(T=48, sigmoid) state",
            &got_s.to_float32().unwrap(),
            &want_s,
            2e-3,
            2e-4,
        );
    }
}

#[test]
fn cuda_router_topk_matches_ref() {
    if active_backend() != ActiveBackend::CudaGpu {
        return;
    }
    let mut rng = Rng::new(0x709_C0DE);
    for &(m, e, top_k, fp32) in &[
        (1usize, 512usize, 10usize, false),
        (4, 512, 10, false),
        (16, 512, 10, true),
        (64, 512, 10, false),
        (3, 16, 10, false),
    ] {
        let raw: Vec<f32> = (0..m * e).map(|_| rng.uniform(-3.0, 3.0)).collect();
        let logits = if fp32 {
            MxArray::from_float32(&raw, &[1, m as i64, e as i64]).unwrap()
        } else {
            bf16_array(&raw, &[1, m as i64, e as i64])
        };
        let logits_f32: Vec<f32> = if fp32 {
            raw.clone()
        } else {
            raw.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
        };
        let (got_ids, got_scores) = router_topk_cuda(&logits, top_k)
            .unwrap()
            .expect("router_topk_cuda admitted");
        got_ids.eval();
        got_scores.eval();
        assert_eq!(got_ids.dtype().unwrap(), DType::Uint32);
        assert_eq!(got_scores.dtype().unwrap(), DType::Float32);
        let ids = got_ids.to_uint32().unwrap();
        let scores = got_scores.to_float32().unwrap();
        assert_eq!(ids.len(), m * top_k);
        assert_eq!(scores.len(), m * top_k);

        for row in 0..m {
            let slice = &logits_f32[row * e..(row + 1) * e];
            let rmax = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = slice.iter().map(|&v| (v - rmax).exp()).collect();
            let rsum: f32 = exps.iter().sum();
            let mut pairs: Vec<(usize, f32)> = exps
                .iter()
                .enumerate()
                .map(|(idx, &v)| (idx, v / rsum))
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top = &pairs[..top_k];
            let top_sum: f32 = top.iter().map(|p| p.1).sum();
            for k in 0..top_k {
                assert_eq!(
                    ids[row * top_k + k] as usize,
                    top[k].0,
                    "router_topk id mismatch (m={m}, e={e}, fp32={fp32}) row={row} k={k}"
                );
                let want_s = top[k].1 / top_sum;
                let got_s = scores[row * top_k + k];
                assert!(
                    (got_s - want_s).abs() < 1e-5,
                    "router_topk score mismatch (m={m}, e={e}, fp32={fp32}) row={row} k={k}: got={got_s} want={want_s}"
                );
            }
        }
    }
}

#[test]
fn qwen4_q8_prefill_parity() {
    if !cuda_available() {
        return;
    }
    let mut rng = Rng::new(0x51A8_4B1B);
    // Covers: 128x64 (K=640, N=320 / N=48 / N=4) AND 128x128 (M=512, N=2560, K=2560: 4*20=80 -> 128x64; M=1024, N=1536, K=512: 8*12=96 -> 128x128!)
    let cases: &[(usize, usize, usize)] = &[
        (197, 320, 640),
        (197, 48, 256),
        (197, 4, 256),
        (1024, 1536, 512),
    ];
    for &(m, n, k) in cases {
        let x_vals: Vec<f32> = (0..m * k)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let x_arr = bf16_array(&x_vals, &[1, m as i64, k as i64]);
        let (w_arr, sc_arr, bi_sym_arr, _) = build_affine_bank(&mut rng, 8, 1, n, k, false);

        // Build non-symmetric biases to test general_bias = true too.
        let kg = k / 32;
        let bi_sym_f32: Vec<f32> = bi_sym_arr
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let bi_gen_f32: Vec<f32> = bi_sym_f32
            .iter()
            .map(|&v| v + rng.uniform(-0.02, 0.02))
            .collect();
        let bi_gen_arr = MxArray::from_float32(&bi_gen_f32, &[n as i64, kg as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();

        for (gen_bias, bi_arr) in [(false, &bi_sym_arr), (true, &bi_gen_arr)] {
            let w_bf16 = linear::dequant_q8_bf16_cuda(&w_arr, &sc_arr, Some(bi_arr))
                .unwrap()
                .expect("dequant_q8_bf16_cuda admitted");
            let want_arr = x_arr
                .matmul(&w_bf16.transpose(Some(&[1, 0])).unwrap())
                .unwrap();
            let want = read_bf16_f32(&want_arr);
            let mut modes = vec![0, 7, -1, -2];
            if k % 256 == 0 {
                modes.push(8);
            }
            for gs_shift in modes {
                let got_arr = linear_hooks::q8_prefill_cuda(
                    &x_arr,
                    &w_arr,
                    &sc_arr,
                    Some(bi_arr),
                    gs_shift,
                    gen_bias,
                )
                .unwrap()
                .unwrap_or_else(|| {
                    panic!("q8_prefill_cuda rejected (m={m}, n={n}, k={k}, gs={gs_shift}, gen={gen_bias})")
                });
                let got = read_bf16_f32(&got_arr);
                assert_eq!(got.len(), want.len());
                let mut se = 0.0f64;
                let mut sr = 0.0f64;
                for (&g, &w) in got.iter().zip(want.iter()) {
                    let d = (g - w) as f64;
                    se += d * d;
                    sr += (w as f64) * (w as f64);
                }
                let nrmse = (se / sr.max(1e-12)).sqrt();
                let lim = if gs_shift == -2 { 3.5e-3 } else { 1.2e-2 };
                assert!(
                    nrmse <= lim,
                    "q8_prefill_cuda mismatch (m={m}, n={n}, k={k}, gs={gs_shift}, gen={gen_bias}): nrmse={nrmse:.3e} > {lim:.1e}"
                );
            }
        }
    }

    // Odd N=1 must fall back cleanly to None.
    let x_odd = bf16_array(&vec![0.1f32; 32 * 256], &[1, 32, 256]);
    let (w_odd, s_odd, b_odd, _) = build_affine_bank(&mut rng, 8, 1, 1, 256, false);
    assert!(
        linear_hooks::q8_prefill_cuda(&x_odd, &w_odd, &s_odd, Some(&b_odd), 0, false)
            .unwrap()
            .is_none(),
        "N=1 must return None cleanly"
    );
}

#[test]
fn qwen4_hc_up_mix_prefill_and_inject_only_parity() {
    if !cuda_available() {
        return;
    }
    let mut rng = Rng::new(0x7C4B_1B00);
    // 1. inject_only_cuda bit-exact parity for M=1, 17, 197
    for &m in &[1usize, 17, 197] {
        let x_vals: Vec<f32> = (0..m * 10240)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let b_vals: Vec<f32> = (0..m * 2560)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let g_vals: Vec<f32> = (0..m * 4)
            .map(|_| f32_round_bf16(rng.uniform(0.0, 2.0)))
            .collect();
        let x = bf16_array(&x_vals, &[1, m as i64, 10240]);
        let branch = bf16_array(&b_vals, &[1, m as i64, 2560]);
        let gate = bf16_array(&g_vals, &[1, m as i64, 4]);
        let got = inject_only_cuda(&x, &branch, &gate)
            .unwrap()
            .expect("inject_only_cuda admitted");
        let want = x
            .add(
                &branch
                    .expand_dims(-2)
                    .unwrap()
                    .mul(&gate.expand_dims(-1).unwrap())
                    .unwrap()
                    .reshape(&[1, m as i64, 10240])
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(
            read_bf16_f32(&got),
            read_bf16_f32(&want),
            "inject_only_cuda must be bit-exact for M={m}"
        );
    }

    // 2. hc_up_mix_prefill_cuda parity vs dequant + matmul + prefill_hc_mix_cuda
    //    Tests both M <= 512 (exact BF16) and M > 512 (v2 INT8 MMA).
    let m = 197usize;
    let da_vals: Vec<f32> = (0..m * 320)
        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
        .collect();
    let nm_vals: Vec<f32> = (0..m * 10240)
        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
        .collect();
    let da = bf16_array(&da_vals, &[1, m as i64, 320]);
    let nm = bf16_array(&nm_vals, &[1, m as i64, 10240]);
    let (w_up, s_up, b_up, _) = build_affine_bank(&mut rng, 8, 1, 10240, 320, false);

    let w_bf16 = linear::dequant_q8_bf16_cuda(&w_up, &s_up, Some(&b_up))
        .unwrap()
        .expect("dequant admitted");
    let w_bf16_t = w_bf16.transpose(Some(&[1, 0])).unwrap();
    let da_520 = MxArray::concatenate_many(vec![&da, &da, &da], Some(1))
        .unwrap()
        .slice_axis(1, 0, 520)
        .unwrap();
    let nm_520 = MxArray::concatenate_many(vec![&nm, &nm, &nm], Some(1))
        .unwrap()
        .slice_axis(1, 0, 520)
        .unwrap();
    for (m_tag, da_cur, nm_cur) in [("M=197", &da, &nm), ("M=520", &da_520, &nm_520)] {
        let up = da_cur.matmul(&w_bf16_t).unwrap();
        let want_arr = prefill_hc_mix_cuda(&up, nm_cur)
            .unwrap()
            .expect("prefill_hc_mix admitted");
        let got_arr = hc_up_mix_prefill_cuda(da_cur, nm_cur, &w_up, &s_up, &b_up)
            .unwrap()
            .expect("hc_up_mix_prefill admitted");

        let want = read_bf16_f32(&want_arr);
        let got = read_bf16_f32(&got_arr);
        let mut se = 0.0f64;
        let mut sr = 0.0f64;
        for (&g, &w) in got.iter().zip(want.iter()) {
            let d = (g - w) as f64;
            se += d * d;
            sr += (w as f64) * (w as f64);
        }
        let nrmse = (se / sr.max(1e-12)).sqrt();
        assert!(
            nrmse <= 3.5e-3,
            "hc_up_mix_prefill_cuda({m_tag}) mismatch: nrmse={nrmse:.3e}"
        );
    }

    // 3. hc_down_act_cuda prefill (M = 197 > 16) parity across all 5 inj_modes
    let (wd, sd, bd, wd_f) = build_affine_bank(&mut rng, 8, 1, 320, 10240, false);
    let (wi_q8, si_q8, bi_q8, wi_q8_f) = build_affine_bank(&mut rng, 8, 1, 4, 10240, false);
    let wi_dense_vals: Vec<f32> = (0..4 * 10240)
        .map(|_| f32_round_bf16(rng.uniform(-0.15, 0.15)))
        .collect();
    let wi_bf16 = bf16_array(&wi_dense_vals, &[4, 10240]);
    let wi_f32 = MxArray::from_float32(&wi_dense_vals, &[4, 10240]).unwrap();
    let wi_f16 = wi_f32.astype(DType::Float16).unwrap();
    let wi_f16_vals = wi_f16.astype(DType::Float32).unwrap().to_float32().unwrap();

    let mut ref_down = vec![0.0f32; m * 320];
    let mut ref_inj_q8 = vec![0.0f32; m * 4];
    let mut ref_inj_bf = vec![0.0f32; m * 4];
    let mut ref_inj_f16 = vec![0.0f32; m * 4];
    for t in 0..m {
        let row = &nm_vals[t * 10240..(t + 1) * 10240];
        for n in 0..320 {
            let mut acc = 0.0f64;
            let wr = &wd_f[n * 10240..(n + 1) * 10240];
            for c in 0..10240 {
                acc += (row[c] as f64) * (wr[c] as f64);
            }
            let scv = f32_round_bf16(f32_round_bf16(acc as f32) * 0.25);
            ref_down[t * 320 + n] = silu_bf16(scv);
        }
        for s in 0..4 {
            let mut acc_q8 = 0.0f64;
            let mut acc_bf = 0.0f64;
            let mut acc_f16 = 0.0f64;
            let wr_q8 = &wi_q8_f[s * 10240..(s + 1) * 10240];
            let wr_bf = &wi_dense_vals[s * 10240..(s + 1) * 10240];
            let wr_f16 = &wi_f16_vals[s * 10240..(s + 1) * 10240];
            for c in 0..10240 {
                let x = row[c] as f64;
                acc_q8 += x * (wr_q8[c] as f64);
                acc_bf += x * (wr_bf[c] as f64);
                acc_f16 += x * (wr_f16[c] as f64);
            }
            let sc_q8 = f32_round_bf16(f32_round_bf16(acc_q8 as f32) * 0.25);
            ref_inj_q8[t * 4 + s] = f32_round_bf16(f32_round_bf16(sigmoid_f32(sc_q8)) * 2.0);
            let sc_bf = f32_round_bf16(f32_round_bf16(acc_bf as f32) * 0.25);
            ref_inj_bf[t * 4 + s] = f32_round_bf16(f32_round_bf16(sigmoid_f32(sc_bf)) * 2.0);
            let sc_f16 = f32_round_bf16(f32_round_bf16(acc_f16 as f32) * 0.25);
            ref_inj_f16[t * 4 + s] = f32_round_bf16(f32_round_bf16(sigmoid_f32(sc_f16)) * 2.0);
        }
    }

    let (got_d0, got_i0) = hc_down_act_cuda(&nm, &wd, &sd, &bd, Qwen4HcInjectWeight::None)
        .unwrap()
        .expect("hc_down_act prefill None admitted");
    assert!(got_i0.is_none());
    let got_d0_f = read_bf16_f32(&got_d0);
    let mut d_se = 0.0f64;
    let mut d_sr = 0.0f64;
    for (&g, &w) in got_d0_f.iter().zip(ref_down.iter()) {
        let d = (g - w) as f64;
        d_se += d * d;
        d_sr += (w as f64) * (w as f64);
    }
    let d_nrmse = (d_se / d_sr.max(1e-12)).sqrt();
    assert!(
        d_nrmse <= 8e-3,
        "hc_down_act_prefill down mismatch: nrmse={d_nrmse:.3e}"
    );

    for (tag_i, inj_w, want_inj) in [
        (
            "Q8_0Bias",
            Qwen4HcInjectWeight::Q8_0Bias {
                weight: &wi_q8,
                scales: &si_q8,
                biases: &bi_q8,
            },
            &ref_inj_q8,
        ),
        (
            "DenseBf16",
            Qwen4HcInjectWeight::DenseBf16(&wi_bf16),
            &ref_inj_bf,
        ),
        (
            "DenseFp16",
            Qwen4HcInjectWeight::DenseFp16(&wi_f16),
            &ref_inj_f16,
        ),
        (
            "DenseFp32",
            Qwen4HcInjectWeight::DenseFp32(&wi_f32),
            &ref_inj_bf,
        ),
    ] {
        let (got_d, got_i) = hc_down_act_cuda(&nm, &wd, &sd, &bd, inj_w)
            .unwrap()
            .expect("hc_down_act prefill inj admitted");
        assert_eq!(read_bf16_f32(&got_d), got_d0_f, "down changed with {tag_i}");
        assert_close(
            &format!("hc_down_act_prefill({tag_i}) inj"),
            &read_bf16_f32(got_i.as_ref().unwrap()),
            want_inj,
            3e-2,
            3e-3,
        );
    }
}

#[test]
fn qwen4_moe_prefill_v2_hot_cold_parity() {
    if !cuda_available() {
        return;
    }
    const H: usize = 2560;
    const DFF: usize = 640;
    const E: usize = 16;
    const TOP_K: usize = 4;
    const M: usize = 160;
    let mut rng = Rng::new(0x40E2_7788);
    let (wg, sg, bg, wg_f) = build_kquant_bank(&mut rng, 0, E, DFF, H);
    let (wu, su, bu, wu_f) = build_kquant_bank(&mut rng, 0, E, DFF, H);
    let (wd, sd, bd, wd_f) = build_affine_bank(&mut rng, 5, E, H, DFF, true);
    let routed = Qwen4MoeRoutedWeights {
        gate_w: &wg,
        gate_s: &sg,
        gate_b: &bg,
        up_w: &wu,
        up_s: &su,
        up_b: &bu,
        down_w: &wd,
        down_s: &sd,
        down_b: &bd,
        mode_gu: 0,
        bits_dn: 5,
    };
    // Skew routing so experts 0..4 are HOT (>64 tokens, hitting BM=64) and
    // experts 5..15 are COLD (1..25 tokens, hitting BM=32)!
    let x_vals: Vec<f32> = (0..M * H)
        .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
        .collect();
    let mut ids = Vec::with_capacity(M * TOP_K);
    let mut scores = Vec::with_capacity(M * TOP_K);
    for t in 0..M {
        let hot_a = (t % 4) as i32;
        let hot_b = ((t + 1) % 4) as i32;
        let hot_c = ((t + 2) % 4) as i32;
        let cold = (4 + (t % (E - 4))) as i32;
        ids.extend_from_slice(&[hot_a, hot_b, hot_c, cold]);
        scores.extend_from_slice(&[0.4f32, 0.3, 0.2, 0.1]);
    }
    let x_arr = bf16_array(&x_vals, &[1, M as i64, H as i64]);
    let ids_arr = MxArray::from_int32(&ids, &[1, M as i64, TOP_K as i64]).unwrap();
    let sc_arr = MxArray::from_float32(&scores, &[1, M as i64, TOP_K as i64]).unwrap();
    let got = moe_prefill_cuda(&x_arr, &ids_arr, &sc_arr, &routed, None)
        .unwrap()
        .expect("moe_prefill_v2 hot+cold admitted");
    let want = cpu_moe_ref(&x_vals, &ids, &scores, &wg_f, &wu_f, &wd_f, None, M, TOP_K);
    assert_close(
        "moe_prefill_v2(hot64+cold32)",
        &read_bf16_f32(&got),
        &want,
        0.20,
        0.035,
    );
}

#[test]
fn qwen4_qsa_v2_premerge_and_radix_race_regression() {
    if !cuda_available() {
        return;
    }
    const HQ: usize = 24;
    const HKV: usize = 2;
    const D: usize = 256;
    const ID: usize = 128;
    let scale = (D as f32).powf(-0.5);
    let idx_scale = (ID as f32).powf(-0.5);

    for &(q_len, kv_len, kv_cap, num_blocks, pk_cap) in &[
        (1035usize, 2070usize, 2560usize, 517usize, 640usize),
        (4096usize, 8192usize, 8192usize, 2048usize, 2048usize),
    ] {
        let q = MxArray::full(
            &[1, HQ as i64, q_len as i64, D as i64],
            napi::Either::A(0.1),
            Some(DType::BFloat16),
        )
        .unwrap();
        let k = MxArray::full(
            &[1, HKV as i64, kv_cap as i64, D as i64],
            napi::Either::A(0.1),
            Some(DType::BFloat16),
        )
        .unwrap();
        let v = MxArray::full(
            &[1, HKV as i64, kv_cap as i64, D as i64],
            napi::Either::A(0.1),
            Some(DType::BFloat16),
        )
        .unwrap();
        let pk = MxArray::full(
            &[pk_cap as i64, ID as i64],
            napi::Either::A(0.25),
            Some(DType::BFloat16),
        )
        .unwrap();
        let iq_rand = MxArray::random_normal(
            &[1, 4, q_len as i64, ID as i64],
            0.0,
            1.0,
            Some(DType::BFloat16),
        )
        .unwrap();
        let pk_rand =
            MxArray::random_normal(&[pk_cap as i64, ID as i64], 0.0, 1.0, Some(DType::BFloat16))
                .unwrap();
        let iq_base =
            MxArray::random_normal(&[1, 4, 1, ID as i64], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
        let iq_corr = iq_base
            .add(&iq_rand.mul_scalar(0.25).unwrap())
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let iq_zero =
            MxArray::zeros(&[1, 4, q_len as i64, ID as i64], Some(DType::BFloat16)).unwrap();
        MxArray::eval_arrays(&[&q, &k, &v, &pk, &iq_rand, &pk_rand, &iq_corr, &iq_zero]).unwrap();

        let mut outs = Vec::with_capacity(6);
        for rep in 0..6 {
            let (iq_r, pk_r) = match rep % 3 {
                0 => (&iq_zero, &pk),
                1 => (&iq_rand, &pk_rand),
                _ => (&iq_corr, &pk_rand),
            };
            let o = qsa_sparse_sdpa_cuda(
                &q,
                &k,
                &v,
                iq_r,
                pk_r,
                None,
                kv_len as i32,
                num_blocks as i32,
                scale,
                idx_scale,
                0,
            )
            .unwrap()
            .expect("admitted");
            outs.push(o);
        }
        let refs: Vec<&MxArray> = outs.iter().collect();
        MxArray::eval_arrays(&refs)
            .unwrap_or_else(|e| panic!("qsa v2 regression failed (q={q_len}, kv={kv_len}): {e}"));
    }
}

// =========================================================================
// Track 3 Parity Tests: Qwen4-35B-A3B (H=2048, W=8192, R=256, Hk=16, Hv=32),
// Parametric NVFP4 MoE (M=1, M=8, M=64), Zero-DRAM Q6_K Greedy Argmax LM Head
// =========================================================================

fn e2m1_val(nib: u32) -> f32 {
    let sign = if (nib & 8) != 0 { -1.0f32 } else { 1.0f32 };
    let mag = match nib & 7 {
        0 => 0.0,
        1 => 0.5,
        2 => 1.0,
        3 => 1.5,
        4 => 2.0,
        5 => 3.0,
        6 => 4.0,
        _ => 6.0,
    };
    sign * mag
}

fn ue4m3_val(b: u8) -> f32 {
    let b = b & 0x7F;
    let exp = (b >> 3) as i32;
    let mant = (b & 7) as f32;
    if exp == 0 {
        mant * (2.0f32).powi(-9)
    } else {
        (1.0 + mant / 8.0) * (2.0f32).powi(exp - 7)
    }
}

fn build_nvfp4_bank(
    rng: &mut Rng,
    e: usize,
    n: usize,
    k: usize,
    outer_lo: f32,
    outer_hi: f32,
) -> (MxArray, MxArray, MxArray, Vec<f32>, Vec<f32>) {
    assert_eq!(k % 16, 0);
    let k_u32 = k / 8;
    let k_g16 = k / 16;
    let mut w_u32 = vec![0u32; e * n * k_u32];
    let mut s_u8 = vec![0u8; e * n * k_g16];
    let mut outer = vec![0.0f32; e];
    let mut deq = vec![0.0f32; e * n * k];

    // Use well-behaved UE4M3 scale bytes (0x20..0x40 => ~0.0625..1.0)
    for exp in 0..e {
        outer[exp] = rng.uniform(outer_lo, outer_hi);
        for row in 0..n {
            for g in 0..k_g16 {
                let sb = (0x24u32 + (rng.next_u32() % 20)) as u8;
                s_u8[(exp * n + row) * k_g16 + g] = sb;
                let sc = ue4m3_val(sb);
                for half in 0..2 {
                    let mut word = 0u32;
                    for j in 0..8 {
                        let nib = rng.next_u32() & 0xF;
                        word |= nib << (j * 4);
                        let col = g * 16 + half * 8 + j;
                        deq[(exp * n + row) * k + col] = e2m1_val(nib) * sc * outer[exp];
                    }
                    w_u32[(exp * n + row) * k_u32 + g * 2 + half] = word;
                }
            }
        }
    }
    let w_arr = MxArray::from_uint32(&w_u32, &[e as i64, n as i64, k_u32 as i64]).unwrap();
    let s_arr = MxArray::from_uint8(&s_u8, &[e as i64, n as i64, k_g16 as i64]).unwrap();
    let o_arr = MxArray::from_float32(&outer, &[e as i64]).unwrap();
    (w_arr, s_arr, o_arr, outer, deq)
}

#[test]
fn qwen4_35b_mhc_h2048_q8_and_bf16_parity() {
    if !cuda_available() {
        return;
    }
    const H: usize = 2048;
    const HC: usize = 4;
    const W: usize = H * HC; // 8192
    const R: usize = 256;
    const EPS: f32 = 1e-6;
    let mut rng = Rng::new(0x435B_2048);

    let nw_f32: Vec<f32> = (0..W).map(|_| rng.uniform(0.7, 1.3)).collect();
    let nw_bf16: Vec<f32> = nw_f32.iter().copied().map(f32_round_bf16).collect();
    let nw_f32_arr = MxArray::from_float32(&nw_f32, &[W as i64]).unwrap();
    let nw_bf16_arr = bf16_array(&nw_bf16, &[W as i64]);

    let (wd, sd, bd, wd_f) = build_affine_bank(&mut rng, 8, 1, R, W, false);
    let (wi_q8, si_q8, bi_q8, wi_q8_f) = build_affine_bank(&mut rng, 8, 1, HC, W, false);
    let (wu, su, bu, wu_f) = build_affine_bank(&mut rng, 8, 1, W, R, false);

    let wd_bf_vals: Vec<f32> = (0..R * W)
        .map(|_| f32_round_bf16(rng.uniform(-0.04, 0.04)))
        .collect();
    let wd_bf_arr = bf16_array(&wd_bf_vals, &[R as i64, W as i64]);

    let wu_bf_vals: Vec<f32> = (0..W * R)
        .map(|_| f32_round_bf16(rng.uniform(-0.08, 0.08)))
        .collect();
    let wu_bf_arr = bf16_array(&wu_bf_vals, &[W as i64, R as i64]);

    let wi_bf_vals: Vec<f32> = (0..HC * W)
        .map(|_| f32_round_bf16(rng.uniform(-0.05, 0.05)))
        .collect();
    let wi_bf_arr = bf16_array(&wi_bf_vals, &[HC as i64, W as i64]);
    let wi_f32_arr = MxArray::from_float32(&wi_bf_vals, &[HC as i64, W as i64]).unwrap();

    for m in [1usize, 8, 32] {
        let x_vals: Vec<f32> = (0..m * W)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let br_vals: Vec<f32> = (0..m * H)
            .map(|_| f32_round_bf16(rng.uniform(-1.2, 1.2)))
            .collect();
        let g_vals: Vec<f32> = (0..m * HC)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();

        let x_arr = bf16_array(&x_vals, &[1, m as i64, W as i64]);
        let br_arr = bf16_array(&br_vals, &[1, m as i64, H as i64]);
        let g_arr = bf16_array(&g_vals, &[1, m as i64, HC as i64]);

        // 1. inject_norm (H=2048, F32 norm_w & BF16 norm_w)
        let (got_x, got_norm) =
            inject_norm_cuda(&x_arr, Some((&br_arr, &g_arr)), &nw_f32_arr, EPS, 0.0)
                .unwrap()
                .expect("inject_norm H=2048 admitted");
        let mut ref_x = vec![0.0f32; m * W];
        let mut ref_norm = vec![0.0f32; m * W];
        for t in 0..m {
            for s in 0..HC {
                let mut sq = 0.0f64;
                for h in 0..H {
                    let sp = f32_round_bf16(br_vals[t * H + h] * g_vals[t * HC + s]);
                    let r = f32_round_bf16(x_vals[t * W + s * H + h] + sp);
                    ref_x[t * W + s * H + h] = r;
                    sq += (r as f64) * (r as f64);
                }
                let denom = ((sq / H as f64) as f32 + EPS).sqrt();
                for h in 0..H {
                    let idx = t * W + s * H + h;
                    ref_norm[idx] = f32_round_bf16((ref_x[idx] / denom) * nw_f32[s * H + h]);
                }
            }
        }
        assert_close(
            &format!("h2048 inject_norm(M={m}) x"),
            &read_bf16_f32(&got_x),
            &ref_x,
            1e-4,
            1e-4,
        );
        assert_close(
            &format!("h2048 inject_norm(M={m}) normed"),
            &read_bf16_f32(&got_norm),
            &ref_norm,
            2e-2,
            1e-3,
        );

        let (_, got_norm_bf) = inject_norm_cuda(&x_arr, None, &nw_bf16_arr, EPS, 1.0)
            .unwrap()
            .expect("inject_norm H=2048 bf16 norm-only admitted");
        assert_eq!(
            got_norm_bf.shape().unwrap().as_ref(),
            &[1, m as i64, W as i64]
        );

        // 2. stream_mean & prefill_hc_mix (W=8192 -> H=2048)
        let got_mean = stream_mean_cuda(&x_arr)
            .unwrap()
            .expect("stream_mean H=2048 admitted");
        let mut ref_mean = vec![0.0f32; m * H];
        for t in 0..m {
            for h in 0..H {
                let s0 = x_vals[t * W + h];
                let s1 = x_vals[t * W + H + h];
                let s2 = x_vals[t * W + 2 * H + h];
                let s3 = x_vals[t * W + 3 * H + h];
                ref_mean[t * H + h] = f32_round_bf16((((s0 + s1) + s2) + s3) * 0.25);
            }
        }
        assert_close(
            &format!("h2048 stream_mean(M={m})"),
            &read_bf16_f32(&got_mean),
            &ref_mean,
            1e-4,
            1e-4,
        );

        let got_pmix = prefill_hc_mix_cuda(&x_arr, &got_norm)
            .unwrap()
            .expect("prefill_hc_mix H=2048 admitted");
        assert_eq!(got_pmix.shape().unwrap().as_ref(), &[1, m as i64, H as i64]);

        // 3. Q8_0 hc_down_act + hc_up_mix (H=2048, R=256, M=1,8,32)
        let norm_in = bf16_array(&ref_norm, &[1, m as i64, W as i64]);
        let (got_down_q8, got_inj_q8) = hc_down_act_cuda(
            &norm_in,
            &wd,
            &sd,
            &bd,
            Qwen4HcInjectWeight::Q8_0Bias {
                weight: &wi_q8,
                scales: &si_q8,
                biases: &bi_q8,
            },
        )
        .unwrap()
        .expect("h2048 Q8 hc_down_act admitted");
        let mut ref_down_q8 = vec![0.0f32; m * R];
        let mut ref_inj_q8 = vec![0.0f32; m * HC];
        for t in 0..m {
            let row = &ref_norm[t * W..(t + 1) * W];
            for n in 0..R {
                let mut acc = 0.0f64;
                let wr = &wd_f[n * W..(n + 1) * W];
                for c in 0..W {
                    acc += (row[c] as f64) * (wr[c] as f64);
                }
                let scv = f32_round_bf16(f32_round_bf16(acc as f32) * 0.25);
                ref_down_q8[t * R + n] = silu_bf16(scv);
            }
            for s in 0..HC {
                let mut acc = 0.0f64;
                let wr = &wi_q8_f[s * W..(s + 1) * W];
                for c in 0..W {
                    acc += (row[c] as f64) * (wr[c] as f64);
                }
                let scv = f32_round_bf16(f32_round_bf16(acc as f32) * 0.25);
                ref_inj_q8[t * HC + s] = f32_round_bf16(f32_round_bf16(sigmoid_f32(scv)) * 2.0);
            }
        }
        // `M > 64` takes the symmetric INT8-TC `qwen4_hc_down_act_prefill` kernel
        // (~0.6% activation-quant error), while `M <= 64` stays on exact BF16 MMA.
        let (down_atol, down_rtol) = if m > 64 { (0.15, 2e-2) } else { (5e-2, 5e-3) };
        assert_close(
            &format!("h2048 Q8 hc_down_act(M={m}) down"),
            &read_bf16_f32(&got_down_q8),
            &ref_down_q8,
            down_atol,
            down_rtol,
        );
        assert_close(
            &format!("h2048 Q8 hc_down_act(M={m}) inj"),
            &read_bf16_f32(got_inj_q8.as_ref().unwrap()),
            &ref_inj_q8,
            5e-2,
            5e-3,
        );

        let down_in_q8 = bf16_array(&ref_down_q8, &[1, m as i64, R as i64]);
        let got_mix_q8 = hc_up_mix_cuda(&down_in_q8, &norm_in, &wu, &su, &bu)
            .unwrap()
            .expect("h2048 Q8 hc_up_mix admitted");
        let mut ref_mix_q8 = vec![0.0f32; m * H];
        for t in 0..m {
            let drow = &ref_down_q8[t * R..(t + 1) * R];
            for h in 0..H {
                let mut sum4 = 0.0f32;
                for s in 0..HC {
                    let row_idx = s * H + h;
                    let mut acc = 0.0f64;
                    let wr = &wu_f[row_idx * R..(row_idx + 1) * R];
                    for c in 0..R {
                        acc += (drow[c] as f64) * (wr[c] as f64);
                    }
                    let sig = f32_round_bf16(sigmoid_f32(f32_round_bf16(acc as f32)));
                    sum4 += f32_round_bf16(sig * ref_norm[t * W + row_idx]);
                }
                ref_mix_q8[t * H + h] = f32_round_bf16(0.25 * sum4);
            }
        }
        assert_close(
            &format!("h2048 Q8 hc_up_mix(M={m})"),
            &read_bf16_f32(&got_mix_q8),
            &ref_mix_q8,
            5e-2,
            5e-3,
        );

        // 4. BF16 hc_down_act_bf16_cuda + hc_up_mix_bf16_cuda (H=2048, R=256, M=1,8,32)
        let (got_down_bf, got_inj_bf) = hc_down_act_bf16_cuda(
            &norm_in,
            &wd_bf_arr,
            Qwen4HcInjectWeight::DenseBf16(&wi_bf_arr),
        )
        .unwrap()
        .expect("h2048 BF16 hc_down_act admitted");
        let mut ref_down_bf = vec![0.0f32; m * R];
        let mut ref_inj_bf = vec![0.0f32; m * HC];
        for t in 0..m {
            let row = &ref_norm[t * W..(t + 1) * W];
            for n in 0..R {
                let mut acc = 0.0f64;
                let wr = &wd_bf_vals[n * W..(n + 1) * W];
                for c in 0..W {
                    acc += (row[c] as f64) * (wr[c] as f64);
                }
                let scv = f32_round_bf16(f32_round_bf16(acc as f32) * 0.25);
                ref_down_bf[t * R + n] = silu_bf16(scv);
            }
            for s in 0..HC {
                let mut acc = 0.0f64;
                let wr = &wi_bf_vals[s * W..(s + 1) * W];
                for c in 0..W {
                    acc += (row[c] as f64) * (wr[c] as f64);
                }
                let scv = f32_round_bf16(f32_round_bf16(acc as f32) * 0.25);
                ref_inj_bf[t * HC + s] = f32_round_bf16(f32_round_bf16(sigmoid_f32(scv)) * 2.0);
            }
        }
        assert_close(
            &format!("h2048 BF16 hc_down_act(M={m}) down"),
            &read_bf16_f32(&got_down_bf),
            &ref_down_bf,
            4e-2,
            4e-3,
        );
        assert_close(
            &format!("h2048 BF16 hc_down_act(M={m}) inj"),
            &read_bf16_f32(got_inj_bf.as_ref().unwrap()),
            &ref_inj_bf,
            4e-2,
            4e-3,
        );

        let (_, got_inj_f32) = hc_down_act_bf16_cuda(
            &norm_in,
            &wd_bf_arr,
            Qwen4HcInjectWeight::DenseFp32(&wi_f32_arr),
        )
        .unwrap()
        .expect("h2048 BF16 hc_down_act(DenseFp32) admitted");
        assert_close(
            &format!("h2048 BF16 hc_down_act(M={m}, Fp32 inj)"),
            &read_bf16_f32(got_inj_f32.as_ref().unwrap()),
            &ref_inj_bf,
            4e-2,
            4e-3,
        );

        let down_in_bf = bf16_array(&ref_down_bf, &[1, m as i64, R as i64]);
        let got_mix_bf = hc_up_mix_bf16_cuda(&down_in_bf, &norm_in, &wu_bf_arr)
            .unwrap()
            .expect("h2048 BF16 hc_up_mix admitted");
        let mut ref_mix_bf = vec![0.0f32; m * H];
        for t in 0..m {
            let drow = &ref_down_bf[t * R..(t + 1) * R];
            for h in 0..H {
                let mut sum4 = 0.0f32;
                for s in 0..HC {
                    let row_idx = s * H + h;
                    let mut acc = 0.0f64;
                    let wr = &wu_bf_vals[row_idx * R..(row_idx + 1) * R];
                    for c in 0..R {
                        acc += (drow[c] as f64) * (wr[c] as f64);
                    }
                    let sig = f32_round_bf16(sigmoid_f32(f32_round_bf16(acc as f32)));
                    sum4 += f32_round_bf16(sig * ref_norm[t * W + row_idx]);
                }
                ref_mix_bf[t * H + h] = f32_round_bf16(0.25 * sum4);
            }
        }
        assert_close(
            &format!("h2048 BF16 hc_up_mix(M={m})"),
            &read_bf16_f32(&got_mix_bf),
            &ref_mix_bf,
            4e-2,
            4e-3,
        );
    }
}

/// Multi-lane VerifyTree (`M in 17..=32`) parity test for `Qwen4HcDownActCuda`
/// (BF16 + Q8_0 across inject modes) and `Qwen4HcUpMixCuda` (BF16 + Q8_0) for
/// both geometries `(H=2048, R=256)` and `(H=2560, R=320)`, verifying non-multiple-of-16
/// `grid_y = (M + 15) / 16` tiles (`M = 17, 24, 31, 32`) have exact parity with
/// zero OOB reads/writes.
#[test]
fn qwen4_mhc_multi_lane_m17_32_parity() {
    if !cuda_available() {
        return;
    }
    const HC: usize = 4;
    let mut rng = Rng::new(0x4D48_C173);

    for (h_dim, rank) in [(2048usize, 256usize), (2560usize, 320usize)] {
        let w_dim = h_dim * HC;
        let (wd, sd, bd, wd_f) = build_affine_bank(&mut rng, 8, 1, rank, w_dim, false);
        let (wi_q8, si_q8, bi_q8, wi_q8_f) = build_affine_bank(&mut rng, 8, 1, HC, w_dim, false);
        let (wu, su, bu, wu_f) = build_affine_bank(&mut rng, 8, 1, w_dim, rank, false);

        let wd_bf_vals: Vec<f32> = (0..rank * w_dim)
            .map(|_| f32_round_bf16(rng.uniform(-0.04, 0.04)))
            .collect();
        let wd_bf_arr = bf16_array(&wd_bf_vals, &[rank as i64, w_dim as i64]);

        let wu_bf_vals: Vec<f32> = (0..w_dim * rank)
            .map(|_| f32_round_bf16(rng.uniform(-0.08, 0.08)))
            .collect();
        let wu_bf_arr = bf16_array(&wu_bf_vals, &[w_dim as i64, rank as i64]);

        let wi_bf_vals: Vec<f32> = (0..HC * w_dim)
            .map(|_| f32_round_bf16(rng.uniform(-0.05, 0.05)))
            .collect();
        let wi_bf_arr = bf16_array(&wi_bf_vals, &[HC as i64, w_dim as i64]);
        let wi_f32_arr = MxArray::from_float32(&wi_bf_vals, &[HC as i64, w_dim as i64]).unwrap();

        for m in [17usize, 24, 31, 32] {
            let norm_vals: Vec<f32> = (0..m * w_dim)
                .map(|_| f32_round_bf16(rng.uniform(-1.2, 1.2)))
                .collect();
            let norm_in = bf16_array(&norm_vals, &[1, m as i64, w_dim as i64]);

            // 1. Q8_0 hc_down_act (Q8_0Bias + None + DenseBf16) -> MMA grid_y = 2
            let (got_down_q8, got_inj_q8) = hc_down_act_cuda(
                &norm_in,
                &wd,
                &sd,
                &bd,
                Qwen4HcInjectWeight::Q8_0Bias {
                    weight: &wi_q8,
                    scales: &si_q8,
                    biases: &bi_q8,
                },
            )
            .unwrap()
            .expect("Q8 hc_down_act(M=17..32) admitted");
            let (got_down_q8_none, got_inj_q8_none) =
                hc_down_act_cuda(&norm_in, &wd, &sd, &bd, Qwen4HcInjectWeight::None)
                    .unwrap()
                    .expect("Q8 hc_down_act(None, M=17..32) admitted");
            assert!(got_inj_q8_none.is_none());

            let mut ref_down_q8 = vec![0.0f32; m * rank];
            let mut ref_inj_q8 = vec![0.0f32; m * HC];
            for t in 0..m {
                let row = &norm_vals[t * w_dim..(t + 1) * w_dim];
                for n in 0..rank {
                    let mut acc = 0.0f64;
                    let wr = &wd_f[n * w_dim..(n + 1) * w_dim];
                    for c in 0..w_dim {
                        acc += (row[c] as f64) * (wr[c] as f64);
                    }
                    let scv = f32_round_bf16(f32_round_bf16(acc as f32) * 0.25);
                    ref_down_q8[t * rank + n] = silu_bf16(scv);
                }
                for s in 0..HC {
                    let mut acc = 0.0f64;
                    let wr = &wi_q8_f[s * w_dim..(s + 1) * w_dim];
                    for c in 0..w_dim {
                        acc += (row[c] as f64) * (wr[c] as f64);
                    }
                    let scv = f32_round_bf16(f32_round_bf16(acc as f32) * 0.25);
                    ref_inj_q8[t * HC + s] = f32_round_bf16(f32_round_bf16(sigmoid_f32(scv)) * 2.0);
                }
            }
            assert_close(
                &format!("mhc H={h_dim} Q8 down(M={m}, Q8_0Bias)"),
                &read_bf16_f32(&got_down_q8),
                &ref_down_q8,
                5e-2,
                5e-3,
            );
            assert_close(
                &format!("mhc H={h_dim} Q8 down(M={m}, None)"),
                &read_bf16_f32(&got_down_q8_none),
                &ref_down_q8,
                5e-2,
                5e-3,
            );
            assert_close(
                &format!("mhc H={h_dim} Q8 inj(M={m}, Q8_0Bias)"),
                &read_bf16_f32(got_inj_q8.as_ref().unwrap()),
                &ref_inj_q8,
                5e-2,
                5e-3,
            );

            // 2. Q8_0 hc_up_mix
            let down_in_q8 = bf16_array(&ref_down_q8, &[1, m as i64, rank as i64]);
            let got_mix_q8 = hc_up_mix_cuda(&down_in_q8, &norm_in, &wu, &su, &bu)
                .unwrap()
                .expect("Q8 hc_up_mix(M=17..32) admitted");
            let mut ref_mix_q8 = vec![0.0f32; m * h_dim];
            for t in 0..m {
                let drow = &ref_down_q8[t * rank..(t + 1) * rank];
                for h in 0..h_dim {
                    let mut sum4 = 0.0f32;
                    for s in 0..HC {
                        let row_idx = s * h_dim + h;
                        let mut acc = 0.0f64;
                        let wr = &wu_f[row_idx * rank..(row_idx + 1) * rank];
                        for c in 0..rank {
                            acc += (drow[c] as f64) * (wr[c] as f64);
                        }
                        let sig = f32_round_bf16(sigmoid_f32(f32_round_bf16(acc as f32)));
                        sum4 += f32_round_bf16(sig * norm_vals[t * w_dim + row_idx]);
                    }
                    ref_mix_q8[t * h_dim + h] = f32_round_bf16(0.25 * sum4);
                }
            }
            assert_close(
                &format!("mhc H={h_dim} Q8 up_mix(M={m})"),
                &read_bf16_f32(&got_mix_q8),
                &ref_mix_q8,
                5e-2,
                5e-3,
            );

            // 3. BF16 hc_down_act (DenseBf16 + DenseFp32 + None) -> MMA grid_y = 2
            let (got_down_bf, got_inj_bf) = hc_down_act_bf16_cuda(
                &norm_in,
                &wd_bf_arr,
                Qwen4HcInjectWeight::DenseBf16(&wi_bf_arr),
            )
            .unwrap()
            .expect("BF16 hc_down_act(DenseBf16, M=17..32) admitted");
            let (got_down_bf_none, got_inj_bf_none) =
                hc_down_act_bf16_cuda(&norm_in, &wd_bf_arr, Qwen4HcInjectWeight::None)
                    .unwrap()
                    .expect("BF16 hc_down_act(None, M=17..32) admitted");
            assert!(got_inj_bf_none.is_none());
            let (_, got_inj_bf_f32) = hc_down_act_bf16_cuda(
                &norm_in,
                &wd_bf_arr,
                Qwen4HcInjectWeight::DenseFp32(&wi_f32_arr),
            )
            .unwrap()
            .expect("BF16 hc_down_act(DenseFp32, M=17..32) admitted");

            let mut ref_down_bf = vec![0.0f32; m * rank];
            let mut ref_inj_bf = vec![0.0f32; m * HC];
            for t in 0..m {
                let row = &norm_vals[t * w_dim..(t + 1) * w_dim];
                for n in 0..rank {
                    let mut acc = 0.0f64;
                    let wr = &wd_bf_vals[n * w_dim..(n + 1) * w_dim];
                    for c in 0..w_dim {
                        acc += (row[c] as f64) * (wr[c] as f64);
                    }
                    let scv = f32_round_bf16(f32_round_bf16(acc as f32) * 0.25);
                    ref_down_bf[t * rank + n] = silu_bf16(scv);
                }
                for s in 0..HC {
                    let mut acc = 0.0f64;
                    let wr = &wi_bf_vals[s * w_dim..(s + 1) * w_dim];
                    for c in 0..w_dim {
                        acc += (row[c] as f64) * (wr[c] as f64);
                    }
                    let scv = f32_round_bf16(f32_round_bf16(acc as f32) * 0.25);
                    ref_inj_bf[t * HC + s] = f32_round_bf16(f32_round_bf16(sigmoid_f32(scv)) * 2.0);
                }
            }
            assert_close(
                &format!("mhc H={h_dim} BF16 down(M={m}, DenseBf16)"),
                &read_bf16_f32(&got_down_bf),
                &ref_down_bf,
                4e-2,
                4e-3,
            );
            assert_close(
                &format!("mhc H={h_dim} BF16 down(M={m}, None)"),
                &read_bf16_f32(&got_down_bf_none),
                &ref_down_bf,
                4e-2,
                4e-3,
            );
            assert_close(
                &format!("mhc H={h_dim} BF16 inj(M={m}, DenseBf16)"),
                &read_bf16_f32(got_inj_bf.as_ref().unwrap()),
                &ref_inj_bf,
                4e-2,
                4e-3,
            );
            assert_close(
                &format!("mhc H={h_dim} BF16 inj(M={m}, DenseFp32)"),
                &read_bf16_f32(got_inj_bf_f32.as_ref().unwrap()),
                &ref_inj_bf,
                4e-2,
                4e-3,
            );

            // 4. BF16 hc_up_mix -> MMA grid_y = 2
            let down_in_bf = bf16_array(&ref_down_bf, &[1, m as i64, rank as i64]);
            let got_mix_bf = hc_up_mix_bf16_cuda(&down_in_bf, &norm_in, &wu_bf_arr)
                .unwrap()
                .expect("BF16 hc_up_mix(M=17..32) admitted");
            let mut ref_mix_bf = vec![0.0f32; m * h_dim];
            for t in 0..m {
                let drow = &ref_down_bf[t * rank..(t + 1) * rank];
                for h in 0..h_dim {
                    let mut sum4 = 0.0f32;
                    for s in 0..HC {
                        let row_idx = s * h_dim + h;
                        let mut acc = 0.0f64;
                        let wr = &wu_bf_vals[row_idx * rank..(row_idx + 1) * rank];
                        for c in 0..rank {
                            acc += (drow[c] as f64) * (wr[c] as f64);
                        }
                        let sig = f32_round_bf16(sigmoid_f32(f32_round_bf16(acc as f32)));
                        sum4 += f32_round_bf16(sig * norm_vals[t * w_dim + row_idx]);
                    }
                    ref_mix_bf[t * h_dim + h] = f32_round_bf16(0.25 * sum4);
                }
            }
            assert_close(
                &format!("mhc H={h_dim} BF16 up_mix(M={m})"),
                &read_bf16_f32(&got_mix_bf),
                &ref_mix_bf,
                4e-2,
                4e-3,
            );
        }
    }
}

/// Prefill (`M > 32`) parity test for `hc_down_act_bf16_cuda` covering both
/// `qwen4_hc_down_act_bf16_mma_cuda` (`M = 33, 64`) and
/// `qwen4_hc_down_act_bf16_prefill_cuda` (`M = 130, 512`) across both
/// geometries `(H=2048, R=256)` and `(H=2560, R=320)` and all dense inject
/// modes (`None`, `DenseBf16`, `DenseFp16`, `DenseFp32`).
#[test]
fn qwen4_hc_down_act_bf16_prefill_parity() {
    if !cuda_available() {
        return;
    }
    const HC: usize = 4;
    let mut rng = Rng::new(0x4D48_BF64);

    for (h_dim, rank) in [(2048usize, 256usize), (2560usize, 320usize)] {
        let w_dim = h_dim * HC;
        let wd_vals: Vec<f32> = (0..rank * w_dim)
            .map(|_| f32_round_bf16(rng.uniform(-0.04, 0.04)))
            .collect();
        let wd_bf16 = bf16_array(&wd_vals, &[rank as i64, w_dim as i64]);
        let wd_t = wd_bf16.transpose(Some(&[1, 0])).unwrap();

        let wi_vals: Vec<f32> = (0..HC * w_dim)
            .map(|_| f32_round_bf16(rng.uniform(-0.05, 0.05)))
            .collect();
        let wi_bf16 = bf16_array(&wi_vals, &[HC as i64, w_dim as i64]);
        let wi_f32 = MxArray::from_float32(&wi_vals, &[HC as i64, w_dim as i64]).unwrap();
        let wi_f16 = wi_f32.astype(DType::Float16).unwrap();
        let wi_t = wi_bf16.transpose(Some(&[1, 0])).unwrap();

        for m in [33usize, 64, 130, 512] {
            let norm_vals: Vec<f32> = (0..m * w_dim)
                .map(|_| f32_round_bf16(rng.uniform(-1.2, 1.2)))
                .collect();
            let norm_in = bf16_array(&norm_vals, &[1, m as i64, w_dim as i64]);
            let norm_2d = norm_in.reshape(&[m as i64, w_dim as i64]).unwrap();

            let ref_down_raw = read_bf16_f32(&norm_2d.matmul(&wd_t).unwrap());
            let ref_down: Vec<f32> = ref_down_raw
                .iter()
                .map(|&v| silu_bf16(f32_round_bf16(v * 0.25)))
                .collect();
            let ref_inj_raw = read_bf16_f32(&norm_2d.matmul(&wi_t).unwrap());
            let ref_inj: Vec<f32> = ref_inj_raw
                .iter()
                .map(|&v| {
                    let sc = f32_round_bf16(v * 0.25);
                    f32_round_bf16(f32_round_bf16(sigmoid_f32(sc)) * 2.0)
                })
                .collect();

            let (got_down_none, got_inj_none) =
                hc_down_act_bf16_cuda(&norm_in, &wd_bf16, Qwen4HcInjectWeight::None)
                    .unwrap()
                    .expect("BF16 hc_down_act prefill (None) admitted");
            assert!(got_inj_none.is_none());
            assert_close(
                &format!("hc_down_act_bf16 H={h_dim} M={m} (None) down"),
                &read_bf16_f32(&got_down_none),
                &ref_down,
                4e-2,
                4e-3,
            );

            for (tag, inj_w) in [
                ("DenseBf16", Qwen4HcInjectWeight::DenseBf16(&wi_bf16)),
                ("DenseFp16", Qwen4HcInjectWeight::DenseFp16(&wi_f16)),
                ("DenseFp32", Qwen4HcInjectWeight::DenseFp32(&wi_f32)),
            ] {
                let (got_down, got_inj) = hc_down_act_bf16_cuda(&norm_in, &wd_bf16, inj_w)
                    .unwrap()
                    .unwrap_or_else(|| panic!("BF16 hc_down_act prefill ({tag}, M={m}) admitted"));
                assert_close(
                    &format!("hc_down_act_bf16 H={h_dim} M={m} ({tag}) down"),
                    &read_bf16_f32(&got_down),
                    &ref_down,
                    4e-2,
                    4e-3,
                );
                assert_close(
                    &format!("hc_down_act_bf16 H={h_dim} M={m} ({tag}) inj"),
                    &read_bf16_f32(got_inj.as_ref().expect("fused inject output")),
                    &ref_inj,
                    4e-2,
                    4e-3,
                );
            }
        }
    }
}

#[test]
fn qwen4_35b_ple_h2048_and_workspace_switch_parity() {
    if !cuda_available() {
        return;
    }
    const EPS: f32 = 1e-6;
    let mut rng = Rng::new(0x501E_2048);

    // Run H=2048, then H=2560, then H=2048 again to stress Qwen4PleWorkspace cap_w switching!
    for &h_dim in &[2048usize, 2560, 2048] {
        let w_dim = h_dim * 4;
        let t_len = 6usize;
        let x_vals: Vec<f32> = (0..t_len * w_dim)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let k_vals: Vec<f32> = (0..t_len * w_dim)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let v_vals: Vec<f32> = (0..t_len * h_dim)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let nk_w: Vec<f32> = (0..w_dim).map(|_| rng.uniform(0.8, 1.2)).collect();
        let nq_w: Vec<f32> = (0..w_dim).map(|_| rng.uniform(0.8, 1.2)).collect();
        let nc_w: Vec<f32> = (0..w_dim).map(|_| rng.uniform(0.8, 1.2)).collect();
        let cw: Vec<f32> = (0..w_dim * 4).map(|_| rng.uniform(-0.3, 0.3)).collect();
        let hist: Vec<f32> = (0..9 * w_dim)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();

        let x_arr = bf16_array(&x_vals, &[1, t_len as i64, w_dim as i64]);
        let k_arr = bf16_array(&k_vals, &[1, t_len as i64, w_dim as i64]);
        let v_arr = bf16_array(&v_vals, &[1, t_len as i64, h_dim as i64]);
        let nk_arr = MxArray::from_float32(&nk_w, &[w_dim as i64]).unwrap();
        let nq_arr = MxArray::from_float32(&nq_w, &[w_dim as i64]).unwrap();
        let nc_arr = MxArray::from_float32(&nc_w, &[w_dim as i64]).unwrap();
        let cw_arr = MxArray::from_float32(&cw, &[w_dim as i64, 4]).unwrap();
        let h_arr = bf16_array(&hist, &[9, w_dim as i64]);

        // Linear mode
        let (out_lin, hist_lin) = ple_gate_conv_cuda(
            &x_arr,
            &k_arr,
            &v_arr,
            &nk_arr,
            &nq_arr,
            &nc_arr,
            &cw_arr,
            Some(&h_arr),
            EPS,
            0.0,
            true,
        )
        .unwrap()
        .expect("ple linear admitted");
        assert_eq!(
            out_lin.shape().unwrap().as_ref(),
            &[1, t_len as i64, w_dim as i64]
        );
        assert_eq!(hist_lin.shape().unwrap().as_ref(), &[9, w_dim as i64]);

        // Tree mode with linear chain taps [t-9, t-6, t-3, t] must be 0-ULP identical!
        let mut taps = Vec::with_capacity(t_len * 4);
        for t in 0..t_len as i32 {
            taps.extend_from_slice(&[t - 9, t - 6, t - 3, t]);
        }
        let taps_arr = MxArray::from_int32(&taps, &[t_len as i64, 4]).unwrap();
        let (out_tree, _conv_in) = ple_gate_conv_tree_cuda(
            &x_arr,
            &k_arr,
            &v_arr,
            &nk_arr,
            &nq_arr,
            &nc_arr,
            &cw_arr,
            Some(&h_arr),
            Some(&taps_arr),
            EPS,
            0.0,
            true,
        )
        .unwrap()
        .expect("ple tree admitted");

        assert_close(
            &format!("ple H={h_dim} linear vs tree"),
            &read_bf16_f32(&out_tree),
            &read_bf16_f32(&out_lin),
            0.0,
            0.0,
        );
    }
}

#[test]
fn qwen4_35b_gdn_tree_and_batch_hv32_parity() {
    if !cuda_available() {
        return;
    }
    const HK: usize = 16;
    const HV: usize = 32;
    const D: usize = 128;
    const W: usize = (2 * HK + HV) * D; // 8192
    const Z_DIM: usize = HV * D; // 4096
    const T: usize = 6;
    let mut rng = Rng::new(0x6D40_0032);

    // 1. Test mlx_gdn_prepare_tree_cuda with Hk=16, Hv=32 (W=8192) vs linear chain prepare
    let qkv_vals: Vec<f32> = (0..T * W)
        .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
        .collect();
    let a_vals: Vec<f32> = (0..T * HV).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let b_vals: Vec<f32> = (0..T * HV).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let conv_w: Vec<f32> = (0..W * 4).map(|_| rng.uniform(-0.3, 0.3)).collect();
    let hist_vals: Vec<f32> = (0..3 * W)
        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
        .collect();
    let scale_vals: Vec<f32> = (0..HV).map(|_| rng.uniform(-1.0, -0.1)).collect();
    let dt_vals: Vec<f32> = (0..HV).map(|_| rng.uniform(-0.5, 0.5)).collect();

    let qkv_arr = bf16_array(&qkv_vals, &[1, T as i64, W as i64]);
    let a_arr = MxArray::from_float32(&a_vals, &[1, T as i64, HV as i64]).unwrap();
    let b_arr = MxArray::from_float32(&b_vals, &[1, T as i64, HV as i64]).unwrap();
    let conv_arr = MxArray::from_float32(&conv_w, &[W as i64, 4]).unwrap();
    let hist_arr = bf16_array(&hist_vals, &[3, W as i64]);
    let scale_arr = MxArray::from_float32(&scale_vals, &[HV as i64]).unwrap();
    let dt_arr = MxArray::from_float32(&dt_vals, &[HV as i64]).unwrap();

    let mut taps = Vec::with_capacity(T * 4);
    for t in 0..T as i32 {
        taps.extend_from_slice(&[t - 3, t - 2, t - 1, t]);
    }
    let taps_arr = MxArray::from_int32(&taps, &[T as i64, 4]).unwrap();

    let tree_res = gdn_hooks::prepare_tree(
        &qkv_arr, &a_arr, &b_arr, &conv_arr, &hist_arr, &scale_arr, &dt_arr, &taps_arr, false,
        false,
    )
    .unwrap()
    .expect("gdn_prepare_tree Hk=16 Hv=32 must be admitted");
    let lin_res = gdn::prepare(
        &qkv_arr, &a_arr, &b_arr, &conv_arr, &hist_arr, &scale_arr, &dt_arr, false, false,
    )
    .unwrap()
    .expect("gdn_prepare Hk=16 Hv=32 must be admitted");

    assert_eq!(
        tree_res[0].shape().unwrap().as_ref(),
        &[1, T as i64, HK as i64, D as i64]
    );
    assert_eq!(
        tree_res[2].shape().unwrap().as_ref(),
        &[1, T as i64, HV as i64, D as i64]
    );
    assert_eq!(tree_res[5].shape().unwrap().as_ref(), &[3, W as i64]);
    assert_close(
        "gdn_prepare_tree Hv=32 q",
        &read_bf16_f32(&tree_res[0]),
        &read_bf16_f32(&lin_res[0]),
        0.0,
        0.0,
    );
    assert_close(
        "gdn_prepare_tree Hv=32 v",
        &read_bf16_f32(&tree_res[2]),
        &read_bf16_f32(&lin_res[2]),
        0.0,
        0.0,
    );
    assert_close(
        "gdn_prepare_tree Hv=32 next_hist",
        &read_bf16_f32(&tree_res[5]),
        &read_bf16_f32(&lin_res[5]),
        0.0,
        0.0,
    );

    // 2. Test gdn_verify_batch_direct_cuda + gdn_replay_settle_cuda with Hk=16, Hv=32 (2 lanes!)
    let num_lanes = 2usize;
    let z_vals: Vec<f32> = (0..T * Z_DIM)
        .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
        .collect();
    let z_arr = bf16_array(&z_vals, &[1, T as i64, Z_DIM as i64]);
    let norm_w: Vec<f32> = (0..D).map(|_| rng.uniform(0.8, 1.2)).collect();
    let norm_w_arr = MxArray::from_float32(&norm_w, &[D as i64]).unwrap();
    let state_in = MxArray::zeros(
        &[num_lanes as i64, HV as i64, D as i64, D as i64],
        Some(DType::Float32),
    )
    .unwrap();
    let conv_in = MxArray::zeros(&[num_lanes as i64, 3, W as i64], Some(DType::BFloat16)).unwrap();
    let row_offsets = MxArray::from_int32(&[0, 3, T as i32], &[3]).unwrap();

    let (direct_out, direct_next_state, direct_next_conv) = gdn_verify_batch_direct_cuda(
        &qkv_arr,
        &z_arr,
        &a_arr,
        &b_arr,
        &conv_arr,
        &scale_arr,
        &dt_arr,
        &norm_w_arr,
        &state_in,
        &conv_in,
        &row_offsets,
        1e-6,
        false,
    )
    .unwrap()
    .expect("gdn_verify_batch_direct_cuda Hv=32 must be admitted");
    assert_eq!(
        direct_out.shape().unwrap().as_ref(),
        &[1, T as i64, Z_DIM as i64]
    );
    assert_eq!(
        direct_next_state.shape().unwrap().as_ref(),
        &[num_lanes as i64, HV as i64, D as i64, D as i64]
    );
    assert_eq!(
        direct_next_conv.shape().unwrap().as_ref(),
        &[num_lanes as i64, 3, W as i64]
    );
    let out_f = read_bf16_f32(&direct_out);
    assert!(out_f.iter().all(|v| v.is_finite()));
    assert!(out_f.iter().any(|&v| v.abs() > 1e-3));

    // Also test replay_settle with Hv=32
    let prev_qkv = bf16_array(&qkv_vals, &[T as i64, W as i64]);
    let prev_k = tree_res[1]
        .reshape(&[T as i64, HK as i64, D as i64])
        .unwrap();
    let prev_v = tree_res[2]
        .reshape(&[T as i64, HV as i64, D as i64])
        .unwrap();
    let prev_g = tree_res[3].reshape(&[T as i64, HV as i64]).unwrap();
    let prev_beta = tree_res[4].reshape(&[T as i64, HV as i64]).unwrap();
    let prev_keep = MxArray::from_int32(&[2, 3], &[2]).unwrap();
    let (settled_s, settled_c) = gdn_replay_settle_cuda(
        &state_in,
        &conv_in,
        &prev_qkv,
        &prev_k,
        &prev_v,
        &prev_g,
        &prev_beta,
        &row_offsets,
        &prev_keep,
        false,
    )
    .unwrap()
    .expect("gdn_replay_settle_cuda Hv=32 must be admitted");
    assert_eq!(
        settled_s.shape().unwrap().as_ref(),
        &[num_lanes as i64, HV as i64, D as i64, D as i64]
    );
    assert_eq!(
        settled_c.shape().unwrap().as_ref(),
        &[num_lanes as i64, 3, W as i64]
    );
}

#[test]
fn qwen4_moe_nvfp4_all_regimes_parity() {
    if !cuda_available() {
        return;
    }
    const E: usize = 16;
    const H: usize = 256;
    const I: usize = 128;
    const K: usize = 4;
    let mut rng = Rng::new(0x4F4E_5646);

    let (wg, sg, go, _go_v, wg_deq) = build_nvfp4_bank(&mut rng, E, I, H, 0.05, 0.20);
    let (wu, su, uo, _uo_v, wu_deq) = build_nvfp4_bank(&mut rng, E, I, H, 0.05, 0.20);
    let (wd, sd, d_o, _do_v, wd_deq) = build_nvfp4_bank(&mut rng, E, H, I, 0.05, 0.20);

    // M=1 (AR decode), M=8 (Verify tree with colliding experts), M=64 (Prefill: hot BM=128 + cold BM=32!)
    for &m in &[1usize, 8, 64] {
        let x_vals: Vec<f32> = (0..m * H)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let sh_vals: Vec<f32> = (0..m * H)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();

        // Build routing with deliberate collisions: experts 0, 1 are HOT (>32 hits for M=64!),
        // experts 2..E are COLD (1..32 hits)!
        let mut ids = vec![0i32; m * K];
        let mut ws = vec![0.0f32; m * K];
        for t in 0..m {
            let e0 = 0i32; // hot expert 0 (64 hits when M=64 -> >32 -> BM=128!)
            let e1 = 1i32; // hot expert 1
            let e2 = (2 + (t % (E - 2))) as i32; // cold experts
            let e3 = (2 + ((t * 3 + 1) % (E - 2))) as i32;
            let chosen = [
                e0,
                e1,
                e2,
                if e3 == e2 {
                    ((e3 - 2 + 1) % (E as i32 - 2)) + 2
                } else {
                    e3
                },
            ];
            let raw = [0.40f32, 0.30, 0.20, 0.10];
            for k in 0..K {
                ids[t * K + k] = chosen[k];
                ws[t * K + k] = raw[k];
            }
        }

        let x_arr = bf16_array(&x_vals, &[m as i64, H as i64]);
        let sh_arr = bf16_array(&sh_vals, &[m as i64, H as i64]);
        let ids_i32 = MxArray::from_int32(&ids, &[m as i64, K as i64]).unwrap();
        let ids_u32_vec: Vec<u32> = ids.iter().map(|&v| v as u32).collect();
        let ids_u32 = MxArray::from_uint32(&ids_u32_vec, &[m as i64, K as i64]).unwrap();
        let w_arr = MxArray::from_float32(&ws, &[m as i64, K as i64]).unwrap();

        // CPU reference:
        // - For M <= 16: exact BF16 activations -> tight check vs FP32 reference.
        // - For M > 16 on Blackwell: native FP4xFP4 (dynamic row-scaled x + fused NVFP4 mid),
        //   so verify BOTH:
        //   (a) ULTRA-TIGHT parity against the exact FP4xFP4-quantized CPU reference
        //       (proving 0 lane/scale/tile/outer_scale bugs across hot BM=128 + cold BM=32!), AND
        //   (b) bounded quantization error against unquantized FP32!
        let f32_to_ue4m3_rn = |val: f32| -> u8 {
            if val.is_nan() || val <= 0.0 {
                return 0;
            }
            if val >= 448.0 {
                return 0x7E;
            }
            let u = val.to_bits();
            let exp32 = ((u >> 23) & 0xFF) as i32;
            let mant32 = u & 0x7F_FFFF;
            let mut e8 = exp32 - 120;
            if e8 > 0 {
                let mut m3 = mant32 >> 20;
                let rem = mant32 & 0xF_FFFF;
                if rem > 0x8_0000 || (rem == 0x8_0000 && (m3 & 1) != 0) {
                    m3 += 1;
                    if m3 == 8 {
                        m3 = 0;
                        e8 += 1;
                    }
                }
                return (((e8 as u32) << 3) | m3).min(0x7E) as u8;
            }
            (val * 512.0).round_ties_even().clamp(0.0, 8.0) as u8
        };
        let ue4m3_to_f32 = |b: u8| -> f32 {
            let b7 = b & 0x7F;
            let e = (b7 >> 3) & 0xF;
            let m = b7 & 0x7;
            if e == 0 {
                (m as f32) * (1.0 / 512.0)
            } else {
                (1.0 + (m as f32) * 0.125) * 2.0f32.powi(i32::from(e) - 7)
            }
        };
        let f32_to_e2m1_deq = |val: f32| -> f32 {
            let a = val.abs();
            let mag = if a <= 0.25 {
                0.0
            } else if a < 0.75 {
                0.5
            } else if a <= 1.25 {
                1.0
            } else if a < 1.75 {
                1.5
            } else if a <= 2.5 {
                2.0
            } else if a < 3.5 {
                3.0
            } else if a <= 5.0 {
                4.0
            } else {
                6.0
            };
            if val.is_sign_negative() { -mag } else { mag }
        };
        let quant_deq_row = |row: &[f32], dynamic_row_scale: bool| -> Vec<f32> {
            let k_len = row.len();
            let (valid, g_row, inv_g) = if dynamic_row_scale {
                let am = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                if am > 0.0 && am.is_finite() {
                    (true, 2688.0 / am, am * (1.0 / 2688.0))
                } else {
                    (false, 1.0, 0.0)
                }
            } else {
                (true, 1.0, 1.0)
            };
            let mut out = vec![0.0f32; k_len];
            for blk in 0..(k_len / 16) {
                let s = &row[blk * 16..(blk + 1) * 16];
                let bam = s.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sf8 = if valid {
                    f32_to_ue4m3_rn(g_row * bam * (1.0 / 6.0))
                } else {
                    0
                };
                let sf = ue4m3_to_f32(sf8);
                let inv_sf = if sf > 0.0 { g_row / sf } else { 0.0 };
                for j in 0..16 {
                    out[blk * 16 + j] = f32_to_e2m1_deq(s[j] * inv_sf) * sf * inv_g;
                }
            }
            out
        };

        let mut ref_no_sh = vec![0.0f32; m * H];
        let mut ref_with_sh = vec![0.0f32; m * H];
        let mut ref_fp4_no_sh = vec![0.0f32; m * H];
        let mut ref_fp4_with_sh = vec![0.0f32; m * H];
        for t in 0..m {
            let xr = &x_vals[t * H..(t + 1) * H];
            let xr_q = quant_deq_row(xr, true);
            let mut y = vec![0.0f64; H];
            let mut y_q = vec![0.0f64; H];
            for k in 0..K {
                let e = ids[t * K + k] as usize;
                let wk = ws[t * K + k] as f64;
                let mut mid = vec![0.0f64; I];
                let mut mid_q_pre = vec![0.0f32; I];
                for i in 0..I {
                    let g_row = &wg_deq[(e * I + i) * H..(e * I + i + 1) * H];
                    let u_row = &wu_deq[(e * I + i) * H..(e * I + i + 1) * H];
                    let mut g_acc = 0.0f64;
                    let mut u_acc = 0.0f64;
                    let mut gq_acc = 0.0f64;
                    let mut uq_acc = 0.0f64;
                    for h in 0..H {
                        let xv = xr[h] as f64;
                        let xvq = xr_q[h] as f64;
                        g_acc += xv * (g_row[h] as f64);
                        u_acc += xv * (u_row[h] as f64);
                        gq_acc += xvq * (g_row[h] as f64);
                        uq_acc += xvq * (u_row[h] as f64);
                    }
                    let silu_g = g_acc / (1.0 + (-g_acc).exp());
                    mid[i] = silu_g * u_acc;
                    let silu_gq = gq_acc / (1.0 + (-gq_acc).exp());
                    mid_q_pre[i] = (silu_gq * uq_acc) as f32;
                }
                let mid_q = quant_deq_row(&mid_q_pre, false);
                for h in 0..H {
                    let d_row = &wd_deq[(e * H + h) * I..(e * H + h + 1) * I];
                    let mut d_acc = 0.0f64;
                    let mut dq_acc = 0.0f64;
                    for i in 0..I {
                        d_acc += mid[i] * (d_row[i] as f64);
                        dq_acc += (mid_q[i] as f64) * (d_row[i] as f64);
                    }
                    y[h] += wk * d_acc;
                    y_q[h] += wk * dq_acc;
                }
            }
            for h in 0..H {
                ref_no_sh[t * H + h] = y[h] as f32;
                ref_with_sh[t * H + h] = (y[h] as f32) + sh_vals[t * H + h];
                ref_fp4_no_sh[t * H + h] = y_q[h] as f32;
                ref_fp4_with_sh[t * H + h] = (y_q[h] as f32) + sh_vals[t * H + h];
            }
        }

        // Test without shared_out (Int32 top_ids)
        let got_no_sh = moe_nvfp4_cuda(
            &x_arr,
            &ids_i32,
            &w_arr,
            None,
            None,
            &wg,
            &sg,
            Some(&go),
            &wu,
            &su,
            Some(&uo),
            &wd,
            &sd,
            Some(&d_o),
            K as i32,
        )
        .unwrap()
        .unwrap_or_else(|| panic!("moe_nvfp4_cuda(M={m}, no shared) must be admitted"));

        let got_no_sh_f = read_bf16_f32(&got_no_sh);
        if m <= 16 {
            assert_close(
                &format!("moe_nvfp4(M={m}, no_shared)"),
                &got_no_sh_f,
                &ref_no_sh,
                0.05,
                0.01,
            );
        } else {
            // Exact FP4xFP4 activation-quantized reference MUST match tightly (0 bugs!)
            assert_close(
                &format!("moe_nvfp4(M={m}, no_shared, exact-fp4-ref)"),
                &got_no_sh_f,
                &ref_fp4_no_sh,
                0.15,
                0.015,
            );
            // Also verify bounded quantization error vs unquantized FP32
            assert_close(
                &format!("moe_nvfp4(M={m}, no_shared, vs-fp32)"),
                &got_no_sh_f,
                &ref_no_sh,
                4.0,
                0.22,
            );
        }

        // Test with shared_out AND UInt32 top_ids (matching router_topk_cuda output dtype!)
        let got_with_sh = moe_nvfp4_cuda(
            &x_arr,
            &ids_u32,
            &w_arr,
            Some(&sh_arr),
            None,
            &wg,
            &sg,
            Some(&go),
            &wu,
            &su,
            Some(&uo),
            &wd,
            &sd,
            Some(&d_o),
            K as i32,
        )
        .unwrap()
        .unwrap_or_else(|| panic!("moe_nvfp4_cuda(M={m}, +shared) must be admitted"));

        let got_with_sh_f = read_bf16_f32(&got_with_sh);
        if m <= 16 {
            assert_close(
                &format!("moe_nvfp4(M={m}, +shared, u32 ids)"),
                &got_with_sh_f,
                &ref_with_sh,
                0.05,
                0.01,
            );
        } else {
            assert_close(
                &format!("moe_nvfp4(M={m}, +shared, exact-fp4-ref)"),
                &got_with_sh_f,
                &ref_fp4_with_sh,
                0.15,
                0.015,
            );
            assert_close(
                &format!("moe_nvfp4(M={m}, +shared, vs-fp32)"),
                &got_with_sh_f,
                &ref_with_sh,
                4.0,
                0.22,
            );
        }
    }
}

/// Multi-wave persistent `q4nv_fp4_down` parity test (`total_units > gridDim.x`):
/// forces each CTA to iterate multiple `(n_block, tile)` units and exercises
/// the `sh.st` / `sh.s_out` union `__syncthreads()` boundary across both hot
/// (`BM=128`) and cold (`BM=32`) buckets.
#[test]
fn qwen4_moe_nvfp4_persistent_down_multi_wave_parity() {
    if !cuda_available() {
        return;
    }
    const E: usize = 96;
    const H: usize = 512;
    const I: usize = 128;
    const K: usize = 4;
    const M: usize = 64;
    let mut rng = Rng::new(0x5045_5253);

    let (wg, sg, go, _go_v, wg_deq) = build_nvfp4_bank(&mut rng, E, I, H, 0.05, 0.20);
    let (wu, su, uo, _uo_v, wu_deq) = build_nvfp4_bank(&mut rng, E, I, H, 0.05, 0.20);
    let (wd, sd, d_o, _do_v, wd_deq) = build_nvfp4_bank(&mut rng, E, H, I, 0.05, 0.20);

    let x_vals: Vec<f32> = (0..M * H)
        .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
        .collect();
    let mut ids = vec![0u32; M * K];
    let mut ws = vec![0.0f32; M * K];
    for t in 0..M {
        // Expert 0 is hot (64 hits -> BM=128); experts 1..E are cold (1..3 hits -> BM=32).
        let e0 = 0u32;
        let e1 = (1 + (t % (E - 1))) as u32;
        let e2 = (1 + ((t + 31) % (E - 1))) as u32;
        let e3 = (1 + ((t + 62) % (E - 1))) as u32;
        let chosen = [e0, e1, e2, e3];
        let raw = [0.40f32, 0.30, 0.20, 0.10];
        for k in 0..K {
            ids[t * K + k] = chosen[k];
            ws[t * K + k] = raw[k];
        }
    }

    let x_arr = bf16_array(&x_vals, &[M as i64, H as i64]);
    let ids_arr = MxArray::from_uint32(&ids, &[M as i64, K as i64]).unwrap();
    let w_arr = MxArray::from_float32(&ws, &[M as i64, K as i64]).unwrap();

    let f32_to_ue4m3_rn = |val: f32| -> u8 {
        if val.is_nan() || val <= 0.0 {
            return 0;
        }
        if val >= 448.0 {
            return 0x7E;
        }
        let u = val.to_bits();
        let exp32 = ((u >> 23) & 0xFF) as i32;
        let mant32 = u & 0x7F_FFFF;
        let mut e8 = exp32 - 120;
        if e8 > 0 {
            let mut m3 = mant32 >> 20;
            let rem = mant32 & 0xF_FFFF;
            if rem > 0x8_0000 || (rem == 0x8_0000 && (m3 & 1) != 0) {
                m3 += 1;
                if m3 == 8 {
                    m3 = 0;
                    e8 += 1;
                }
            }
            return (((e8 as u32) << 3) | m3).min(0x7E) as u8;
        }
        (val * 512.0).round_ties_even().clamp(0.0, 8.0) as u8
    };
    let ue4m3_to_f32 = |b: u8| -> f32 {
        let b7 = b & 0x7F;
        let e = (b7 >> 3) & 0xF;
        let m = b7 & 0x7;
        if e == 0 {
            (m as f32) * (1.0 / 512.0)
        } else {
            (1.0 + (m as f32) * 0.125) * 2.0f32.powi(i32::from(e) - 7)
        }
    };
    let f32_to_e2m1_deq = |val: f32| -> f32 {
        let a = val.abs();
        let mag = if a <= 0.25 {
            0.0
        } else if a < 0.75 {
            0.5
        } else if a <= 1.25 {
            1.0
        } else if a < 1.75 {
            1.5
        } else if a <= 2.5 {
            2.0
        } else if a < 3.5 {
            3.0
        } else if a <= 5.0 {
            4.0
        } else {
            6.0
        };
        if val.is_sign_negative() { -mag } else { mag }
    };
    let quant_deq_row = |row: &[f32], dynamic_row_scale: bool| -> Vec<f32> {
        let k_len = row.len();
        let (valid, g_row, inv_g) = if dynamic_row_scale {
            let am = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            if am > 0.0 && am.is_finite() {
                (true, 2688.0 / am, am * (1.0 / 2688.0))
            } else {
                (false, 1.0, 0.0)
            }
        } else {
            (true, 1.0, 1.0)
        };
        let mut out = vec![0.0f32; k_len];
        for blk in 0..(k_len / 16) {
            let s = &row[blk * 16..(blk + 1) * 16];
            let bam = s.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let sf8 = if valid {
                f32_to_ue4m3_rn(g_row * bam * (1.0 / 6.0))
            } else {
                0
            };
            let sf = ue4m3_to_f32(sf8);
            let inv_sf = if sf > 0.0 { g_row / sf } else { 0.0 };
            for j in 0..16 {
                out[blk * 16 + j] = f32_to_e2m1_deq(s[j] * inv_sf) * sf * inv_g;
            }
        }
        out
    };

    let mut ref_fp4 = vec![0.0f32; M * H];
    for t in 0..M {
        let xr_q = quant_deq_row(&x_vals[t * H..(t + 1) * H], true);
        let mut y_q = vec![0.0f64; H];
        for k in 0..K {
            let e = ids[t * K + k] as usize;
            let wk = ws[t * K + k] as f64;
            let mut mid_pre = vec![0.0f32; I];
            for i in 0..I {
                let g_row = &wg_deq[(e * I + i) * H..(e * I + i + 1) * H];
                let u_row = &wu_deq[(e * I + i) * H..(e * I + i + 1) * H];
                let mut gq = 0.0f64;
                let mut uq = 0.0f64;
                for h in 0..H {
                    let xv = xr_q[h] as f64;
                    gq += xv * (g_row[h] as f64);
                    uq += xv * (u_row[h] as f64);
                }
                mid_pre[i] = ((gq / (1.0 + (-gq).exp())) * uq) as f32;
            }
            let mid_q = quant_deq_row(&mid_pre, false);
            for h in 0..H {
                let d_row = &wd_deq[(e * H + h) * I..(e * H + h + 1) * I];
                let mut dq = 0.0f64;
                for i in 0..I {
                    dq += (mid_q[i] as f64) * (d_row[i] as f64);
                }
                y_q[h] += wk * dq;
            }
        }
        for h in 0..H {
            ref_fp4[t * H + h] = y_q[h] as f32;
        }
    }

    let got = moe_nvfp4_cuda(
        &x_arr,
        &ids_arr,
        &w_arr,
        None,
        None,
        &wg,
        &sg,
        Some(&go),
        &wu,
        &su,
        Some(&uo),
        &wd,
        &sd,
        Some(&d_o),
        K as i32,
    )
    .unwrap()
    .expect("moe_nvfp4_cuda(E=96, H=512, M=64) must be admitted");

    assert_close(
        "moe_nvfp4_persistent_down_multi_wave(exact-fp4-ref)",
        &read_bf16_f32(&got),
        &ref_fp4,
        0.15,
        0.015,
    );
}

#[test]
fn qwen4_moe_nvfp4_fused_shared_logits_parity() {
    if !cuda_available() {
        return;
    }
    const E: usize = 16;
    const H: usize = 256;
    const I: usize = 128;
    const K: usize = 4;
    let mut rng = Rng::new(0x5348_4C47);

    let (wg, sg, go, _go_v, _wg_deq) = build_nvfp4_bank(&mut rng, E, I, H, 0.05, 0.20);
    let (wu, su, uo, _uo_v, _wu_deq) = build_nvfp4_bank(&mut rng, E, I, H, 0.05, 0.20);
    let (wd, sd, d_o, _do_v, _wd_deq) = build_nvfp4_bank(&mut rng, E, H, I, 0.05, 0.20);

    // Cover all 3 CUDA NVFP4 regimes including non-power-of-two prefill (M=65).
    for &m in &[1usize, 8, 65] {
        let x_vals: Vec<f32> = (0..m * H)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let sh_vals: Vec<f32> = (0..m * H)
            .map(|_| f32_round_bf16(rng.uniform(-0.75, 0.75)))
            .collect();
        let gate_vals: Vec<f32> = (0..m)
            .map(|_| f32_round_bf16(rng.uniform(-3.0, 3.0)))
            .collect();

        let mut ids = vec![0u32; m * K];
        let mut ws = vec![0.0f32; m * K];
        for t in 0..m {
            let e0 = 0u32;
            let e1 = 1u32;
            let e2 = (2 + (t % (E - 2))) as u32;
            let mut e3 = (2 + ((t * 5 + 3) % (E - 2))) as u32;
            if e3 == e2 {
                e3 = 2 + ((e3 - 2 + 1) % (E as u32 - 2));
            }
            let chosen = [e0, e1, e2, e3];
            let raw = [0.40f32, 0.30, 0.20, 0.10];
            for k in 0..K {
                ids[t * K + k] = chosen[k];
                ws[t * K + k] = raw[k];
            }
        }

        let x_arr = bf16_array(&x_vals, &[1, m as i64, H as i64]);
        let sh_arr = bf16_array(&sh_vals, &[1, m as i64, H as i64]);
        let gate_bf16 = bf16_array(&gate_vals, &[1, m as i64, 1]);
        let gate_f32 = MxArray::from_float32(&gate_vals, &[m as i64]).unwrap();
        let ids_arr = MxArray::from_uint32(&ids, &[m as i64, K as i64]).unwrap();
        let w_arr = MxArray::from_float32(&ws, &[m as i64, K as i64]).unwrap();

        // Reference: pre-gated `sigmoid(gate) * shared_out` passed with `shared_logits = None`.
        let pre_gated_vals: Vec<f32> = (0..m)
            .flat_map(|t| {
                let sig = 1.0f32 / (1.0f32 + (-gate_vals[t]).exp());
                let sh_row = &sh_vals[t * H..(t + 1) * H];
                sh_row.iter().map(move |&v| f32_round_bf16(sig * v))
            })
            .collect();
        let pre_gated_arr = bf16_array(&pre_gated_vals, &[1, m as i64, H as i64]);

        let ref_out = moe_nvfp4_cuda(
            &x_arr,
            &ids_arr,
            &w_arr,
            Some(&pre_gated_arr),
            None,
            &wg,
            &sg,
            Some(&go),
            &wu,
            &su,
            Some(&uo),
            &wd,
            &sd,
            Some(&d_o),
            K as i32,
        )
        .unwrap()
        .unwrap_or_else(|| panic!("moe_nvfp4_cuda(M={m}, pre-gated ref) must be admitted"));
        let ref_f = read_bf16_f32(&ref_out);

        for (label, gate_arr) in [("bf16_gate", &gate_bf16), ("f32_gate", &gate_f32)] {
            let fused = moe_nvfp4_cuda(
                &x_arr,
                &ids_arr,
                &w_arr,
                Some(&sh_arr),
                Some(gate_arr),
                &wg,
                &sg,
                Some(&go),
                &wu,
                &su,
                Some(&uo),
                &wd,
                &sd,
                Some(&d_o),
                K as i32,
            )
            .unwrap()
            .unwrap_or_else(|| panic!("moe_nvfp4_cuda(M={m}, {label}) must be admitted"));
            let fused_f = read_bf16_f32(&fused);
            // Fused computes `routed + sigmoid(gate) * shared` in FP32 before BF16 round,
            // vs pre-gated which rounds `sigmoid(gate) * shared` to BF16 first (<= 1-2 BF16 ULP).
            assert_close(
                &format!("moe_nvfp4_fused_shared_logits(M={m}, {label})"),
                &fused_f,
                &ref_f,
                0.02,
                0.01,
            );
        }
    }

    // Regression (Codex adversarial review): all-NaN router rows must never emit OOB IDs,
    // and OOB/negative `top_ids` with nonzero weights must be skipped safely across M=1, 8, 17
    // even after valid calls populated persistent scratch buffers.
    for &e_nan in &[256usize, 512usize] {
        let nan_logits = MxArray::from_float32(&vec![f32::NAN; e_nan], &[1, e_nan as i64]).unwrap();
        let (ids_arr, sc_arr) = router_topk_cuda(&nan_logits, K)
            .unwrap()
            .expect("router_topk_cuda(NaN) must admit");
        let ids_v = ids_arr.to_uint32().unwrap();
        let sc_v = sc_arr.to_float32().unwrap();
        assert!(
            ids_v.iter().all(|&id| (id as usize) < e_nan),
            "NaN router emitted OOB id for E={e_nan}: {:?}",
            ids_v.as_ref()
        );
        assert!(
            sc_v.iter().all(|&s| s.is_finite() && s == 0.0),
            "NaN router emitted non-zero score: {:?}",
            sc_v.as_ref()
        );
    }
    for &m in &[1usize, 8, 17] {
        let x_arr = bf16_array(&vec![0.5f32; m * H], &[1, m as i64, H as i64]);
        let mut oob_ids = vec![0u32; m * K];
        for t in 0..m {
            for k in 0..K {
                oob_ids[t * K + k] = if (t + k) % 2 == 0 { E as u32 } else { u32::MAX };
            }
        }
        let ids_arr = MxArray::from_uint32(&oob_ids, &[m as i64, K as i64]).unwrap();
        let w_arr = MxArray::from_float32(&vec![1.0f32; m * K], &[m as i64, K as i64]).unwrap();
        let out = moe_nvfp4_cuda(
            &x_arr,
            &ids_arr,
            &w_arr,
            None,
            None,
            &wg,
            &sg,
            Some(&go),
            &wu,
            &su,
            Some(&uo),
            &wd,
            &sd,
            Some(&d_o),
            K as i32,
        )
        .unwrap()
        .unwrap_or_else(|| panic!("moe_nvfp4_cuda(OOB, M={m}) must admit"));
        let out_f = read_bf16_f32(&out);
        assert!(
            out_f.iter().all(|&v| v == 0.0),
            "moe_nvfp4_cuda(OOB, M={m}) must output zeros"
        );
    }
}

/// Prefill parity covering Blackwell-specific fast paths:
/// 1) `I=512, E=64, M=256`: `preload_sd8` in `q4nv_fp4_down<128, false>`,
///    16B `sb_blk` in `q4nv_fp4_gate_up_swiglu<128, false>`, LPT descending-cnt
///    multi-tile hot experts (`cnt = 256, 160, 96, 48`) + cold experts + fused
///    v2.f32 atomic scatter into slab-major `accum_f32` + reverse-slab finalize.
/// 2) `H=2560, I=256, M=40`: `H > 2048` 2-pass quantizer + `use_sb16 && !preload_sd8`.
/// 3) `M=64` OOB `top_ids` after valid calls: exact zero output in Regime 3.
#[test]
fn qwen4_moe_nvfp4_prefill_i512_lpt_and_oob_parity() {
    if !cuda_available() {
        return;
    }
    let f32_to_ue4m3_rn = |val: f32| -> u8 {
        if val.is_nan() || val <= 0.0 {
            return 0;
        }
        if val >= 448.0 {
            return 0x7E;
        }
        let u = val.to_bits();
        let exp32 = ((u >> 23) & 0xFF) as i32;
        let mant32 = u & 0x7F_FFFF;
        let mut e8 = exp32 - 120;
        if e8 > 0 {
            let mut m3 = mant32 >> 20;
            let rem = mant32 & 0xF_FFFF;
            if rem > 0x8_0000 || (rem == 0x8_0000 && (m3 & 1) != 0) {
                m3 += 1;
                if m3 == 8 {
                    m3 = 0;
                    e8 += 1;
                }
            }
            return (((e8 as u32) << 3) | m3).min(0x7E) as u8;
        }
        (val * 512.0).round_ties_even().clamp(0.0, 8.0) as u8
    };
    let ue4m3_to_f32 = |b: u8| -> f32 {
        let b7 = b & 0x7F;
        let e = (b7 >> 3) & 0xF;
        let m = b7 & 0x7;
        if e == 0 {
            (m as f32) * (1.0 / 512.0)
        } else {
            (1.0 + (m as f32) * 0.125) * 2.0f32.powi(i32::from(e) - 7)
        }
    };
    let f32_to_e2m1_deq = |val: f32| -> f32 {
        let a = val.abs();
        let mag = if a <= 0.25 {
            0.0
        } else if a < 0.75 {
            0.5
        } else if a <= 1.25 {
            1.0
        } else if a < 1.75 {
            1.5
        } else if a <= 2.5 {
            2.0
        } else if a < 3.5 {
            3.0
        } else if a <= 5.0 {
            4.0
        } else {
            6.0
        };
        if val.is_sign_negative() { -mag } else { mag }
    };
    let quant_deq_row = |row: &[f32], dynamic_row_scale: bool| -> Vec<f32> {
        let k_len = row.len();
        let (valid, g_row, inv_g) = if dynamic_row_scale {
            let am = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            if am > 0.0 && am.is_finite() {
                (true, 2688.0 / am, am * (1.0 / 2688.0))
            } else {
                (false, 1.0, 0.0)
            }
        } else {
            (true, 1.0, 1.0)
        };
        let mut out = vec![0.0f32; k_len];
        for blk in 0..(k_len / 16) {
            let s = &row[blk * 16..(blk + 1) * 16];
            let bam = s.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let sf8 = if valid {
                f32_to_ue4m3_rn(g_row * bam * (1.0 / 6.0))
            } else {
                0
            };
            let sf = ue4m3_to_f32(sf8);
            let inv_sf = if sf > 0.0 { g_row / sf } else { 0.0 };
            for j in 0..16 {
                out[blk * 16 + j] = f32_to_e2m1_deq(s[j] * inv_sf) * sf * inv_g;
            }
        }
        out
    };

    // Case 1: M=256, E=64, H=256, I=512, K=4 (preload_sd8 + LPT multi-tile hot + cold)
    {
        const E: usize = 64;
        const H: usize = 256;
        const I: usize = 512;
        const K: usize = 4;
        const M: usize = 256;
        let mut rng = Rng::new(0x1512_0256);

        let (wg, sg, go, _go_v, wg_deq) = build_nvfp4_bank(&mut rng, E, I, H, 0.04, 0.15);
        let (wu, su, uo, _uo_v, wu_deq) = build_nvfp4_bank(&mut rng, E, I, H, 0.04, 0.15);
        let (wd, sd, d_o, _do_v, wd_deq) = build_nvfp4_bank(&mut rng, E, H, I, 0.04, 0.15);

        let x_vals: Vec<f32> = (0..M * H)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let mut ids = vec![0u32; M * K];
        let mut ws = vec![0.0f32; M * K];
        for t in 0..M {
            // Deliberate non-monotonic expert IDs for LPT descending sort:
            // expert 50 gets 256 hits (2 BM=128 tiles),
            // expert 10 gets 160 hits (2 BM=128 tiles),
            // expert 30 gets 96 hits (1 BM=128 tile),
            // expert 5 gets 48 hits (1 BM=128 tile),
            // remaining experts are cold (1..16 hits -> BM=32).
            let e0 = 50u32;
            let e1 = if t < 160 { 10u32 } else { 30u32 };
            let e2 = if t < 48 { 5u32 } else { (12 + (t % 16)) as u32 };
            let e3 = (32 + (t % 18)) as u32;
            let chosen = [e0, e1, e2, e3];
            let raw = [0.40f32, 0.30, 0.20, 0.10];
            for k in 0..K {
                ids[t * K + k] = chosen[k];
                ws[t * K + k] = raw[k];
            }
        }

        let x_arr = bf16_array(&x_vals, &[M as i64, H as i64]);
        let ids_arr = MxArray::from_uint32(&ids, &[M as i64, K as i64]).unwrap();
        let w_arr = MxArray::from_float32(&ws, &[M as i64, K as i64]).unwrap();

        let mut ref_fp4 = vec![0.0f32; M * H];
        for t in 0..M {
            let xr_q = quant_deq_row(&x_vals[t * H..(t + 1) * H], true);
            let mut y_q = vec![0.0f64; H];
            for k in 0..K {
                let e = ids[t * K + k] as usize;
                let wk = ws[t * K + k] as f64;
                let mut mid_pre = vec![0.0f32; I];
                for i in 0..I {
                    let g_row = &wg_deq[(e * I + i) * H..(e * I + i + 1) * H];
                    let u_row = &wu_deq[(e * I + i) * H..(e * I + i + 1) * H];
                    let mut gq = 0.0f64;
                    let mut uq = 0.0f64;
                    for h in 0..H {
                        let xv = xr_q[h] as f64;
                        gq += xv * (g_row[h] as f64);
                        uq += xv * (u_row[h] as f64);
                    }
                    mid_pre[i] = ((gq / (1.0 + (-gq).exp())) * uq) as f32;
                }
                let mid_q = quant_deq_row(&mid_pre, false);
                for h in 0..H {
                    let d_row = &wd_deq[(e * H + h) * I..(e * H + h + 1) * I];
                    let mut dq = 0.0f64;
                    for i in 0..I {
                        dq += (mid_q[i] as f64) * (d_row[i] as f64);
                    }
                    y_q[h] += wk * dq;
                }
            }
            for h in 0..H {
                ref_fp4[t * H + h] = y_q[h] as f32;
            }
        }

        let got = moe_nvfp4_cuda(
            &x_arr,
            &ids_arr,
            &w_arr,
            None,
            None,
            &wg,
            &sg,
            Some(&go),
            &wu,
            &su,
            Some(&uo),
            &wd,
            &sd,
            Some(&d_o),
            K as i32,
        )
        .unwrap()
        .expect("moe_nvfp4_cuda(M=256, E=64, I=512) must be admitted");

        assert_close(
            "moe_nvfp4_prefill_i512_lpt(exact-fp4-ref)",
            &read_bf16_f32(&got),
            &ref_fp4,
            0.25,
            0.02,
        );

        // Case 3 (reusing workspace after valid call): OOB top_ids at M=64 (Regime 3)
        let m_oob = 64usize;
        let x_oob = bf16_array(&vec![0.5f32; m_oob * H], &[m_oob as i64, H as i64]);
        let oob_ids: Vec<u32> = (0..m_oob * K)
            .map(|p| if p % 2 == 0 { E as u32 } else { u32::MAX })
            .collect();
        let ids_oob = MxArray::from_uint32(&oob_ids, &[m_oob as i64, K as i64]).unwrap();
        let w_oob =
            MxArray::from_float32(&vec![1.0f32; m_oob * K], &[m_oob as i64, K as i64]).unwrap();
        let out_oob = moe_nvfp4_cuda(
            &x_oob,
            &ids_oob,
            &w_oob,
            None,
            None,
            &wg,
            &sg,
            Some(&go),
            &wu,
            &su,
            Some(&uo),
            &wd,
            &sd,
            Some(&d_o),
            K as i32,
        )
        .unwrap()
        .expect("moe_nvfp4_cuda(OOB, M=64) must admit");
        let out_oob_f = read_bf16_f32(&out_oob);
        assert!(
            out_oob_f.iter().all(|&v| v == 0.0),
            "moe_nvfp4_cuda(OOB, M=64) must output zeros"
        );
    }

    // Case 2: H=2560 (> 2048 -> 2-pass quantizer), I=256 (use_sb16 && !preload_sd8), M=40
    {
        const E: usize = 8;
        const H: usize = 2560;
        const I: usize = 256;
        const K: usize = 2;
        const M: usize = 40;
        let mut rng = Rng::new(0x2560_0256);

        let (wg, sg, go, _go_v, wg_deq) = build_nvfp4_bank(&mut rng, E, I, H, 0.02, 0.08);
        let (wu, su, uo, _uo_v, wu_deq) = build_nvfp4_bank(&mut rng, E, I, H, 0.02, 0.08);
        let (wd, sd, d_o, _do_v, wd_deq) = build_nvfp4_bank(&mut rng, E, H, I, 0.02, 0.08);

        let x_vals: Vec<f32> = (0..M * H)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let mut ids = vec![0u32; M * K];
        let mut ws = vec![0.0f32; M * K];
        for t in 0..M {
            ids[t * K] = 0; // hot (40 hits > 32)
            ids[t * K + 1] = (1 + (t % (E - 1))) as u32; // cold
            ws[t * K] = 0.6;
            ws[t * K + 1] = 0.4;
        }
        let x_arr = bf16_array(&x_vals, &[M as i64, H as i64]);
        let ids_arr = MxArray::from_uint32(&ids, &[M as i64, K as i64]).unwrap();
        let w_arr = MxArray::from_float32(&ws, &[M as i64, K as i64]).unwrap();

        let mut ref_fp4 = vec![0.0f32; M * H];
        for t in 0..M {
            let xr_q = quant_deq_row(&x_vals[t * H..(t + 1) * H], true);
            let mut y_q = vec![0.0f64; H];
            for k in 0..K {
                let e = ids[t * K + k] as usize;
                let wk = ws[t * K + k] as f64;
                let mut mid_pre = vec![0.0f32; I];
                for i in 0..I {
                    let g_row = &wg_deq[(e * I + i) * H..(e * I + i + 1) * H];
                    let u_row = &wu_deq[(e * I + i) * H..(e * I + i + 1) * H];
                    let mut gq = 0.0f64;
                    let mut uq = 0.0f64;
                    for h in 0..H {
                        let xv = xr_q[h] as f64;
                        gq += xv * (g_row[h] as f64);
                        uq += xv * (u_row[h] as f64);
                    }
                    mid_pre[i] = ((gq / (1.0 + (-gq).exp())) * uq) as f32;
                }
                let mid_q = quant_deq_row(&mid_pre, false);
                for h in 0..H {
                    let d_row = &wd_deq[(e * H + h) * I..(e * H + h + 1) * I];
                    let mut dq = 0.0f64;
                    for i in 0..I {
                        dq += (mid_q[i] as f64) * (d_row[i] as f64);
                    }
                    y_q[h] += wk * dq;
                }
            }
            for h in 0..H {
                ref_fp4[t * H + h] = y_q[h] as f32;
            }
        }

        let got = moe_nvfp4_cuda(
            &x_arr,
            &ids_arr,
            &w_arr,
            None,
            None,
            &wg,
            &sg,
            Some(&go),
            &wu,
            &su,
            Some(&uo),
            &wd,
            &sd,
            Some(&d_o),
            K as i32,
        )
        .unwrap()
        .expect("moe_nvfp4_cuda(H=2560, I=256, M=40) must be admitted");

        assert_close(
            "moe_nvfp4_prefill_h2560_i256(exact-fp4-ref)",
            &read_bf16_f32(&got),
            &ref_fp4,
            0.35,
            0.025,
        );
    }
}

/// Regime-2 LPT heavy-first sorting (`q4nv_plan_few` 512-thread adaptive bitonic sort)
/// and unified intra-iter/cross-iter software prefetch (`q4nv_few_gu_fast_c1/c2` and
/// `q4nv_few_dn_fast_c1/c2`) parity test:
/// 1) `(E=64, H=2048, I=512, K=4, M=16)`: exact Qwen4 `h_w_u4=64, i_w_u4=16` with
///    deliberately inverted expert counts (`e=60, 55` -> `cnt=10, 6` MMA; `e=40, 35` ->
///    `cnt=4, 3` `c34`; low IDs -> `cnt=2, 1` `c2/c1`).
/// 2) `(E=32, H=256, I=1024, K=4, M=12)`: `h_w_u4=8 < 32` AND `i_w_u4=32` exercising
///    both the small-`H` OOB guard and `u+16` + `iter+1` down-projection prefetch.
#[test]
fn qwen4_moe_nvfp4_regime2_lpt_and_prefetch_parity() {
    if !cuda_available() {
        return;
    }

    let run_case = |label: &str,
                    seed: u64,
                    e: usize,
                    h: usize,
                    i_dim: usize,
                    k_top: usize,
                    m: usize,
                    outer_lo: f32,
                    outer_hi: f32,
                    ids: &[u32],
                    ws: &[f32]| {
        let mut rng = Rng::new(seed);
        let (wg, sg, go, _go_v, wg_deq) =
            build_nvfp4_bank(&mut rng, e, i_dim, h, outer_lo, outer_hi);
        let (wu, su, uo, _uo_v, wu_deq) =
            build_nvfp4_bank(&mut rng, e, i_dim, h, outer_lo, outer_hi);
        let (wd, sd, d_o, _do_v, wd_deq) =
            build_nvfp4_bank(&mut rng, e, h, i_dim, outer_lo, outer_hi);

        let x_vals: Vec<f32> = (0..m * h)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let x_arr = bf16_array(&x_vals, &[m as i64, h as i64]);
        let ids_arr = MxArray::from_uint32(ids, &[m as i64, k_top as i64]).unwrap();
        let w_arr = MxArray::from_float32(ws, &[m as i64, k_top as i64]).unwrap();

        let mut ref_out = vec![0.0f32; m * h];
        for t in 0..m {
            let xr = &x_vals[t * h..(t + 1) * h];
            let mut y = vec![0.0f64; h];
            for k in 0..k_top {
                let exp = ids[t * k_top + k] as usize;
                let wk = ws[t * k_top + k] as f64;
                let mut mid = vec![0.0f64; i_dim];
                for ii in 0..i_dim {
                    let g_row = &wg_deq[(exp * i_dim + ii) * h..(exp * i_dim + ii + 1) * h];
                    let u_row = &wu_deq[(exp * i_dim + ii) * h..(exp * i_dim + ii + 1) * h];
                    let mut g_acc = 0.0f64;
                    let mut u_acc = 0.0f64;
                    for hh in 0..h {
                        let xv = xr[hh] as f64;
                        g_acc += xv * (g_row[hh] as f64);
                        u_acc += xv * (u_row[hh] as f64);
                    }
                    let silu_g = g_acc / (1.0 + (-g_acc).exp());
                    mid[ii] = silu_g * u_acc;
                }
                for hh in 0..h {
                    let d_row = &wd_deq[(exp * h + hh) * i_dim..(exp * h + hh + 1) * i_dim];
                    let mut d_acc = 0.0f64;
                    for ii in 0..i_dim {
                        d_acc += mid[ii] * (d_row[ii] as f64);
                    }
                    y[hh] += wk * d_acc;
                }
            }
            for hh in 0..h {
                ref_out[t * h + hh] = y[hh] as f32;
            }
        }

        let got = moe_nvfp4_cuda(
            &x_arr,
            &ids_arr,
            &w_arr,
            None,
            None,
            &wg,
            &sg,
            Some(&go),
            &wu,
            &su,
            Some(&uo),
            &wd,
            &sd,
            Some(&d_o),
            k_top as i32,
        )
        .unwrap()
        .unwrap_or_else(|| panic!("moe_nvfp4_cuda({label}) must be admitted"));

        assert_close(label, &read_bf16_f32(&got), &ref_out, 0.05, 0.01);
    };

    // Case 1: (E=64, H=2048, I=512, K=4, M=16) -> h_w_u4=64, i_w_u4=16
    // Inverted expert counts:
    //   e=60 -> cnt=10 (MMA), e=55 -> cnt=6 (MMA)
    //   e=40 -> cnt=4 (c34),  e=35 -> cnt=3 (c34)
    //   e=1,2,3,4,5,18,20 -> cnt=2 (c2)
    //   e=0,6..14,21..34,41..43 -> cnt=1 (c1)
    {
        const E: usize = 64;
        const H: usize = 2048;
        const I: usize = 512;
        const K: usize = 4;
        const M: usize = 16;
        let mut ids = vec![0u32; M * K];
        let mut ws = vec![0.0f32; M * K];
        let slot1: [u32; M] = [
            40, 40, 40, 40, 35, 35, 35, 20, 20, 18, 18, 10, 11, 12, 13, 14,
        ];
        let slot2: [u32; M] = [2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 21, 22, 23, 24];
        let slot3: [u32; M] = [1, 1, 0, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 41, 42, 43];
        let raw = [0.40f32, 0.30, 0.20, 0.10];
        for t in 0..M {
            let e0 = if t < 10 { 60u32 } else { 55u32 };
            let chosen = [e0, slot1[t], slot2[t], slot3[t]];
            for k in 0..K {
                ids[t * K + k] = chosen[k];
                ws[t * K + k] = raw[k];
            }
        }
        run_case(
            "moe_nvfp4_regime2_lpt_h2048_i512",
            0x2048_0512,
            E,
            H,
            I,
            K,
            M,
            0.02,
            0.06,
            &ids,
            &ws,
        );
    }

    // Case 2: (E=32, H=256, I=1024, K=4, M=12) -> h_w_u4=8 (< 32) AND i_w_u4=32
    // Exercises small-H guard in gu_fast_c1/c2 + intra (u+16) & cross-iter (iter+1)
    // prefetch in dn_fast_c1/c2 + adaptive sort_n=32 LPT sort.
    {
        const E: usize = 32;
        const H: usize = 256;
        const I: usize = 1024;
        const K: usize = 4;
        const M: usize = 12;
        let mut ids = vec![0u32; M * K];
        let mut ws = vec![0.0f32; M * K];
        let slot1: [u32; M] = [24, 24, 24, 24, 22, 22, 22, 18, 18, 15, 16, 17];
        let slot2: [u32; M] = [2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9, 10];
        let slot3: [u32; M] = [1, 1, 0, 11, 12, 13, 14, 19, 20, 21, 25, 26];
        let raw = [0.40f32, 0.30, 0.20, 0.10];
        for t in 0..M {
            let e0 = if t < 7 { 30u32 } else { 28u32 };
            let chosen = [e0, slot1[t], slot2[t], slot3[t]];
            for k in 0..K {
                ids[t * K + k] = chosen[k];
                ws[t * K + k] = raw[k];
            }
        }
        run_case(
            "moe_nvfp4_regime2_small_h_large_i",
            0x0256_1024,
            E,
            H,
            I,
            K,
            M,
            0.03,
            0.10,
            &ids,
            &ws,
        );
    }
}

#[test]
fn qwen4_q6k_lm_head_greedy_argmax_parity() {
    if !cuda_available() {
        return;
    }
    const V: usize = 1027; // non-multiple of 16 to test tail rows!
    const K: usize = 512; // 2 super-blocks of 256
    let mut rng = Rng::new(0x0666_A860);

    // Build synthetic RowMajor Q6_K weight: w [V, 6*K/32] u32, scales [V, K/16] i8, d [V, K/256] f16
    let w_cols = (K * 6) / 32;
    let s_cols = K / 16;
    let d_cols = K / 256;

    let mut w_u32 = vec![0u32; V * w_cols];
    for v in w_u32.iter_mut() {
        *v = rng.next_u32();
    }
    let mut s_i8 = vec![0i8; V * s_cols];
    for s in s_i8.iter_mut() {
        *s = ((rng.next_u32() % 61) as i32 - 30) as i8;
    }
    let mut d_f32 = vec![0.0f32; V * d_cols];
    for d in d_f32.iter_mut() {
        *d = rng.uniform(0.01, 0.05);
    }

    let w_arr = MxArray::from_uint32(&w_u32, &[V as i64, w_cols as i64]).unwrap();
    let s_arr = MxArray::from_int8(&s_i8, &[V as i64, s_cols as i64]).unwrap();
    let d_arr = MxArray::from_float32(&d_f32, &[V as i64, d_cols as i64])
        .unwrap()
        .astype(DType::Float16)
        .unwrap();

    for &m in &[1usize, 4, 8, 12, 16] {
        let x_vals: Vec<f32> = (0..m * K)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let x_arr = bf16_array(&x_vals, &[m as i64, K as i64]);

        let logits = linear_hooks::kquant_matmul_few(&x_arr, &w_arr, &s_arr, &d_arr, "q6k")
            .unwrap()
            .expect("kquant_few q6k must be admitted");
        let logits_f = read_bf16_f32(&logits);

        let (got_ids_arr, got_vals_arr) =
            linear_hooks::q6k_lm_head_greedy_argmax(&x_arr, &w_arr, &s_arr, &d_arr)
                .unwrap()
                .unwrap_or_else(|| panic!("q6k_lm_head_greedy_argmax(M={m}) must be admitted"));

        assert_eq!(got_ids_arr.shape().unwrap().as_ref(), &[m as i64]);
        assert_eq!(got_vals_arr.shape().unwrap().as_ref(), &[m as i64]);
        let got_ids = got_ids_arr.to_int32().unwrap();
        let got_vals = got_vals_arr.to_float32().unwrap();

        for r in 0..m {
            let row = &logits_f[r * V..(r + 1) * V];
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for (idx, &v) in row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = idx;
                }
            }
            let gi = got_ids[r] as usize;
            let gv = got_vals[r];
            assert_eq!(
                gv.to_bits(),
                best_v.to_bits(),
                "q6k_lm_head_argmax(M={m}, row={r}): BF16-rounded max val mismatch got={gv} vs ref={best_v}"
            );
            assert_eq!(
                gi, best_i,
                "q6k_lm_head_argmax(M={m}, row={r}): exact argmax idx mismatch got={gi} vs ref={best_i}"
            );
        }
    }

    // Explicit BF16-tie test: duplicate row 37 into row 900 with a tiny positive
    // super-block scale bump on row 900 so row 900 has a strictly higher FP32
    // dot product while rounding to the EXACT same BF16 value -> both paths
    // must pick the lower token ID (37).
    {
        let mut w_tie = w_u32.clone();
        let mut s_tie = s_i8.clone();
        let mut d_tie = d_f32.clone();
        // Make row 37 and row 900 large positive winners with identical Q6K codes
        // and scales, differing only in d[1] by ~1e-4 (sub-BF16-ULP when combined).
        let x_ones = bf16_array(&vec![1.0f32; K], &[1, K as i64]);
        for c in 0..w_cols {
            w_tie[37 * w_cols + c] = 0xFFFF_FFFF;
            w_tie[900 * w_cols + c] = 0xFFFF_FFFF;
        }
        for c in 0..s_cols {
            s_tie[37 * s_cols + c] = 60;
            s_tie[900 * s_cols + c] = 60;
        }
        d_tie[37 * d_cols] = 1.0;
        d_tie[37 * d_cols + 1] = 0.0005;
        d_tie[900 * d_cols] = 1.0;
        d_tie[900 * d_cols + 1] = 0.0007;

        let w_t = MxArray::from_uint32(&w_tie, &[V as i64, w_cols as i64]).unwrap();
        let s_t = MxArray::from_int8(&s_tie, &[V as i64, s_cols as i64]).unwrap();
        let d_t = MxArray::from_float32(&d_tie, &[V as i64, d_cols as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();

        let ref_logits = linear_hooks::kquant_matmul_few(&x_ones, &w_t, &s_t, &d_t, "q6k")
            .unwrap()
            .unwrap();
        let ref_f = read_bf16_f32(&ref_logits);
        assert_eq!(
            ref_f[37].to_bits(),
            ref_f[900].to_bits(),
            "test setup must produce an exact BF16 tie between rows 37 and 900"
        );
        let ref_id = ref_logits
            .argmax(-1, Some(false))
            .unwrap()
            .to_int32()
            .unwrap()[0];
        let (got_id_arr, _) = linear_hooks::q6k_lm_head_greedy_argmax(&x_ones, &w_t, &s_t, &d_t)
            .unwrap()
            .unwrap();
        let got_id = got_id_arr.to_int32().unwrap()[0];
        assert_eq!(got_id, 37);
        assert_eq!(got_id, ref_id);
    }
}

#[test]
fn qwen4_hy4_bf16_and_symq8_lm_head_argmax_bf16_tie_parity() {
    if !cuda_available() {
        return;
    }
    const V: usize = 1027; // non-multiple of 16 to exercise tail rows
    const K: usize = 512;
    let mut rng = Rng::new(0xB416_A860);

    // 1. Dense BF16 LM head: M in {1, 4, 8, 12, 16} + explicit sub-BF16-ULP tie
    {
        let w_vals: Vec<f32> = (0..V * K)
            .map(|_| f32_round_bf16(rng.uniform(-0.25, 0.25)))
            .collect();
        let w_arr = bf16_array(&w_vals, &[V as i64, K as i64]);

        for &m in &[1usize, 4, 8, 12, 16] {
            let x_vals: Vec<f32> = (0..m * K)
                .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
                .collect();
            let x_arr = bf16_array(&x_vals, &[m as i64, K as i64]);

            let logits_f32 = mlx_core::kernels::hy4::lm_head_logits(
                &x_arr,
                &w_arr,
                None,
                mlx_core::kernels::hy4::LmHeadWeightMode::Bf16,
            )
            .unwrap()
            .expect("hy4 bf16 lm_head_logits must be admitted");
            let logits_bf16 = logits_f32.astype(DType::BFloat16).unwrap();
            let ref_f = read_bf16_f32(&logits_bf16);

            let (got_ids_arr, got_vals_arr) = mlx_core::kernels::hy4::lm_head_greedy_argmax_bf16(
                &x_arr,
                &w_arr,
                None,
                mlx_core::kernels::hy4::LmHeadWeightMode::Bf16,
            )
            .unwrap()
            .expect("hy4 bf16 lm_head_greedy_argmax_bf16 must be admitted");

            let got_ids = got_ids_arr.to_int32().unwrap();
            let got_vals = got_vals_arr.to_float32().unwrap();
            for r in 0..m {
                let row = &ref_f[r * V..(r + 1) * V];
                let mut best_v = f32::NEG_INFINITY;
                let mut best_i = 0usize;
                for (idx, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = idx;
                    }
                }
                assert_eq!(
                    got_vals[r].to_bits(),
                    best_v.to_bits(),
                    "hy4 bf16 argmax_bf16(M={m}, row={r}): max_val bits mismatch"
                );
                assert_eq!(
                    got_ids[r] as usize, best_i,
                    "hy4 bf16 argmax_bf16(M={m}, row={r}): argmax idx mismatch"
                );
            }
        }

        // Explicit sub-BF16-ULP tie: row 37 sums to 256.0, row 900 sums to 256.25.
        // At 256.0, BF16 ULP is 2.0, so both round to 256.0 in BF16!
        // out_mode=1 (FP32) must pick 900; out_mode=2 (BF16) and bf16 logits+argmax must pick 37.
        let mut w_tie = vec![0.0f32; V * K];
        for v in w_tie.iter_mut() {
            *v = f32_round_bf16(rng.uniform(-0.05, 0.05));
        }
        for c in 0..K {
            w_tie[37 * K + c] = 0.5;
            w_tie[900 * K + c] = 0.5;
        }
        w_tie[900 * K] = 0.75;
        let w_t = bf16_array(&w_tie, &[V as i64, K as i64]);
        let x_ones = bf16_array(&vec![1.0f32; K], &[1, K as i64]);

        let logits_f32 = mlx_core::kernels::hy4::lm_head_logits(
            &x_ones,
            &w_t,
            None,
            mlx_core::kernels::hy4::LmHeadWeightMode::Bf16,
        )
        .unwrap()
        .unwrap();
        let logits_bf16 = logits_f32.astype(DType::BFloat16).unwrap();
        let ref_bf16_f = read_bf16_f32(&logits_bf16);
        assert_eq!(
            ref_bf16_f[37].to_bits(),
            ref_bf16_f[900].to_bits(),
            "BF16 tie setup must round rows 37 and 900 identically"
        );
        let ref_id = logits_bf16
            .argmax(-1, Some(false))
            .unwrap()
            .to_int32()
            .unwrap()[0];
        assert_eq!(ref_id, 37);

        let (fp32_id_arr, _) = mlx_core::kernels::hy4::lm_head_greedy_argmax(
            &x_ones,
            &w_t,
            None,
            mlx_core::kernels::hy4::LmHeadWeightMode::Bf16,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            fp32_id_arr.to_int32().unwrap()[0],
            900,
            "out_mode=1 (FP32) must remain unchanged and pick row 900"
        );

        let (bf16_id_arr, bf16_val_arr) = mlx_core::kernels::hy4::lm_head_greedy_argmax_bf16(
            &x_ones,
            &w_t,
            None,
            mlx_core::kernels::hy4::LmHeadWeightMode::Bf16,
        )
        .unwrap()
        .unwrap();
        assert_eq!(bf16_id_arr.to_int32().unwrap()[0], 37);
        assert_eq!(
            bf16_val_arr.to_float32().unwrap()[0].to_bits(),
            ref_bf16_f[37].to_bits()
        );
    }

    // 2. SymQ8 LM head: M in {1, 4, 8, 12, 16} + explicit sub-BF16-ULP tie
    {
        let w_cols = K / 4;
        let s_cols = K / 32;
        let mut w_u32 = vec![0u32; V * w_cols];
        for v in w_u32.iter_mut() {
            *v = rng.next_u32();
        }
        let mut s_f32 = vec![0.0f32; V * s_cols];
        for s in s_f32.iter_mut() {
            *s = rng.uniform(0.005, 0.02);
        }
        let w_arr = MxArray::from_uint32(&w_u32, &[V as i64, w_cols as i64]).unwrap();
        let s_arr = MxArray::from_float32(&s_f32, &[V as i64, s_cols as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();

        for &m in &[1usize, 4, 8, 12, 16] {
            let x_vals: Vec<f32> = (0..m * K)
                .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
                .collect();
            let x_arr = bf16_array(&x_vals, &[m as i64, K as i64]);

            let logits_f32 = mlx_core::kernels::hy4::lm_head_logits(
                &x_arr,
                &w_arr,
                Some(&s_arr),
                mlx_core::kernels::hy4::LmHeadWeightMode::SymQ8,
            )
            .unwrap()
            .expect("hy4 symq8 lm_head_logits must be admitted");
            let logits_bf16 = logits_f32.astype(DType::BFloat16).unwrap();
            let ref_f = read_bf16_f32(&logits_bf16);

            let (got_ids_arr, got_vals_arr) = mlx_core::kernels::hy4::lm_head_greedy_argmax_bf16(
                &x_arr,
                &w_arr,
                Some(&s_arr),
                mlx_core::kernels::hy4::LmHeadWeightMode::SymQ8,
            )
            .unwrap()
            .expect("hy4 symq8 lm_head_greedy_argmax_bf16 must be admitted");

            let got_ids = got_ids_arr.to_int32().unwrap();
            let got_vals = got_vals_arr.to_float32().unwrap();
            for r in 0..m {
                let row = &ref_f[r * V..(r + 1) * V];
                let mut best_v = f32::NEG_INFINITY;
                let mut best_i = 0usize;
                for (idx, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = idx;
                    }
                }
                assert_eq!(
                    got_vals[r].to_bits(),
                    best_v.to_bits(),
                    "hy4 symq8 argmax_bf16(M={m}, row={r}): max_val bits mismatch"
                );
                assert_eq!(
                    got_ids[r] as usize, best_i,
                    "hy4 symq8 argmax_bf16(M={m}, row={r}): argmax idx mismatch"
                );
            }
        }

        // Explicit sub-BF16-ULP tie for SymQ8:
        // Row 900: all signed +127 (byte 0xFF) with scale 0.0625 -> 4064.0
        // Row 37:  one byte +120 (0xF8), rest +127 (0xFF) with scale 0.0625 -> 4063.5625
        // Both round to 4064.0 in BF16 (ULP=16 below 4096), while FP32 4064.0 > 4063.5625.
        let mut w_tie = w_u32.clone();
        let mut s_tie = s_f32.clone();
        for c in 0..w_cols {
            w_tie[37 * w_cols + c] = 0xFFFF_FFFF;
            w_tie[900 * w_cols + c] = 0xFFFF_FFFF;
        }
        w_tie[37 * w_cols] = 0xFFFF_FFF8;
        for c in 0..s_cols {
            s_tie[37 * s_cols + c] = 0.0625;
            s_tie[900 * s_cols + c] = 0.0625;
        }
        let w_t = MxArray::from_uint32(&w_tie, &[V as i64, w_cols as i64]).unwrap();
        let s_t = MxArray::from_float32(&s_tie, &[V as i64, s_cols as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let x_ones = bf16_array(&vec![1.0f32; K], &[1, K as i64]);

        let logits_f32 = mlx_core::kernels::hy4::lm_head_logits(
            &x_ones,
            &w_t,
            Some(&s_t),
            mlx_core::kernels::hy4::LmHeadWeightMode::SymQ8,
        )
        .unwrap()
        .unwrap();
        let logits_bf16 = logits_f32.astype(DType::BFloat16).unwrap();
        let ref_bf16_f = read_bf16_f32(&logits_bf16);
        assert_eq!(
            ref_bf16_f[37].to_bits(),
            ref_bf16_f[900].to_bits(),
            "SymQ8 tie setup must round rows 37 and 900 identically"
        );
        let ref_id = logits_bf16
            .argmax(-1, Some(false))
            .unwrap()
            .to_int32()
            .unwrap()[0];
        assert_eq!(ref_id, 37);

        let (fp32_id_arr, _) = mlx_core::kernels::hy4::lm_head_greedy_argmax(
            &x_ones,
            &w_t,
            Some(&s_t),
            mlx_core::kernels::hy4::LmHeadWeightMode::SymQ8,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            fp32_id_arr.to_int32().unwrap()[0],
            900,
            "SymQ8 out_mode=1 (FP32) must remain unchanged and pick row 900"
        );

        let (bf16_id_arr, bf16_val_arr) = mlx_core::kernels::hy4::lm_head_greedy_argmax_bf16(
            &x_ones,
            &w_t,
            Some(&s_t),
            mlx_core::kernels::hy4::LmHeadWeightMode::SymQ8,
        )
        .unwrap()
        .unwrap();
        assert_eq!(bf16_id_arr.to_int32().unwrap()[0], 37);
        assert_eq!(
            bf16_val_arr.to_float32().unwrap()[0].to_bits(),
            ref_bf16_f[37].to_bits()
        );
    }
}

fn build_q6k_bank_3d(
    rng: &mut Rng,
    experts: usize,
    rows_per_e: usize,
    k: usize,
) -> (MxArray, MxArray, MxArray, Vec<f32>) {
    let sbs = k / 256;
    let total_rows = experts * rows_per_e;
    let w_cols = (k * 6) / 32;
    let s_cols = k / 16;
    let b_cols = sbs;
    let mut w_u32 = vec![0u32; total_rows * w_cols];
    for v in w_u32.iter_mut() {
        *v = rng.next_u32();
    }
    let mut s_i8 = vec![0i8; total_rows * s_cols];
    for s in s_i8.iter_mut() {
        *s = ((rng.next_u32() % 41) as i32 - 20) as i8;
    }
    let mut b_u16 = vec![0u16; total_rows * b_cols];
    for b in b_u16.iter_mut() {
        *b = f16::from_f32(rng.uniform(0.001, 0.004)).to_bits();
    }
    let mut deq = vec![0.0f32; total_rows * k];
    for row in 0..total_rows {
        let w_row = &w_u32[row * w_cols..(row + 1) * w_cols];
        let s_row = &s_i8[row * s_cols..(row + 1) * s_cols];
        let b_row = &b_u16[row * b_cols..(row + 1) * b_cols];
        let out_row = &mut deq[row * k..(row + 1) * k];
        for sb in 0..sbs {
            let d = f16::from_bits(b_row[sb]).to_f32();
            for g16 in 0..16 {
                let sc = d * (s_row[sb * 16 + g16] as f32);
                for j in 0..16 {
                    let col = sb * 256 + g16 * 16 + j;
                    let bit = col * 6;
                    let wi = bit >> 5;
                    let sh = bit & 31;
                    let u = if sh <= 26 {
                        w_row[wi] >> sh
                    } else {
                        (w_row[wi] >> sh) | (w_row[wi + 1] << (32 - sh))
                    };
                    let q = ((u & 0x3F) as i32) - 32;
                    out_row[col] = sc * (q as f32);
                }
            }
        }
    }
    let w_arr =
        MxArray::from_uint32(&w_u32, &[experts as i64, rows_per_e as i64, w_cols as i64]).unwrap();
    let s_arr =
        MxArray::from_int8(&s_i8, &[experts as i64, rows_per_e as i64, s_cols as i64]).unwrap();
    let b_arr =
        MxArray::from_float16(&b_u16, &[experts as i64, rows_per_e as i64, b_cols as i64]).unwrap();
    (w_arr, s_arr, b_arr, deq)
}

#[test]
fn qwen4_35b_kquant_moe_grouped_few_parity() {
    if !cuda_available() {
        return;
    }
    const H: usize = 2048;
    const I: usize = 512;
    const E: usize = 32;
    const TOP_K: usize = 8;
    let mut rng = Rng::new(0x35B0_4C1E);

    // Also verify mlx_kquant_few K == 256 admission & parity for Q4_K, Q5_K, Q6_K!
    {
        const N_K256: usize = 64;
        const K256: usize = 256;
        let x256_vals: Vec<f32> = (0..4 * K256)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let x256 = bf16_array(&x256_vals, &[4, K256 as i64]);
        for &(mode, name) in &[(0, "q4k"), (1, "q5k"), (2, "q6k")] {
            let (w3, s3, b3, deq) = if mode == 2 {
                build_q6k_bank_3d(&mut rng, 1, N_K256, K256)
            } else {
                build_kquant_bank(&mut rng, mode, 1, N_K256, K256)
            };
            let w2 = w3
                .reshape(&[N_K256 as i64, w3.shape().unwrap()[2]])
                .unwrap();
            let s2 = s3
                .reshape(&[N_K256 as i64, s3.shape().unwrap()[2]])
                .unwrap();
            let b2 = b3
                .reshape(&[N_K256 as i64, b3.shape().unwrap()[2]])
                .unwrap();
            let got = linear_hooks::kquant_matmul_few(&x256, &w2, &s2, &b2, name)
                .unwrap()
                .unwrap_or_else(|| panic!("kquant_matmul_few(K=256, {name}) must be admitted"));
            let mut want = vec![0.0f32; 4 * N_K256];
            for m in 0..4 {
                for n in 0..N_K256 {
                    let mut acc = 0.0f64;
                    for c in 0..K256 {
                        acc += (x256_vals[m * K256 + c] as f64) * (deq[n * K256 + c] as f64);
                    }
                    want[m * N_K256 + n] = acc as f32;
                }
            }
            assert_close(
                &format!("kquant_few_k256({name})"),
                &read_bf16_f32(&got),
                &want,
                0.05,
                0.025,
            );
        }
    }

    for &(g_fmt, u_fmt, d_fmt, tag) in &[(0, 0, 1, "Q4K_Q4K_Q5K"), (1, 1, 2, "Q5K_Q5K_Q6K")] {
        let (wg, sg, bg, wg_f) = build_kquant_bank(&mut rng, g_fmt, E, I, H);
        let (wu, su, bu, wu_f) = build_kquant_bank(&mut rng, u_fmt, E, I, H);
        let (wd, sd, bd, wd_f) = if d_fmt == 2 {
            build_q6k_bank_3d(&mut rng, E, H, I)
        } else {
            build_kquant_bank(&mut rng, d_fmt, E, H, I)
        };

        for &m in &[1usize, 2, 4, 8, 12, 16] {
            let x_vals: Vec<f32> = (0..m * H)
                .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
                .collect();
            let shared_out_vals: Vec<f32> = (0..m * H)
                .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
                .collect();
            let shared_logit_vals: Vec<f32> = (0..m)
                .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
                .collect();

            // Build router logits with heavy expert collisions (experts 0, 1 hit by ALL m tokens
            // -> exercises cnt=12 and cnt=16 multi-slice MMA, plus partial collisions & cold cnt=1).
            let mut rlogits = vec![-12.0f32; m * E];
            let mut active_ids = Vec::with_capacity(m * TOP_K);
            let mut active_weights = Vec::with_capacity(m * TOP_K);
            for t in 0..m {
                let mut chosen = [0usize; TOP_K];
                chosen[0] = 0; // hot across all tokens
                chosen[1] = 1; // hot across all tokens
                chosen[2] = 2 + (t / 2) % 4; // medium collision
                chosen[3] = 6 + (t / 3) % 4; // medium collision
                for (k_i, slot) in chosen.iter_mut().enumerate().skip(4) {
                    *slot = 10 + ((t * 5 + k_i) % (E - 10));
                }
                // Deduplicate if needed
                let mut seen = [false; E];
                for slot in chosen.iter_mut() {
                    let mut e = *slot;
                    while seen[e] {
                        e = (e + 1) % E;
                    }
                    seen[e] = true;
                    *slot = e;
                }
                for (k_i, &e) in chosen.iter().enumerate() {
                    rlogits[t * E + e] = 4.0 + (TOP_K - k_i) as f32 * 0.35 + rng.uniform(0.0, 0.1);
                }
                // Exact FP32 softmax + top-K renorm reference
                let row = &rlogits[t * E..(t + 1) * E];
                let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = row.iter().map(|&v| (v - max_l).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                let mut probs: Vec<(usize, f32)> = exps
                    .iter()
                    .enumerate()
                    .map(|(i, &e)| (i, e / sum_e))
                    .collect();
                probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
                let top = &probs[..TOP_K];
                let top_sum: f32 = top.iter().map(|&(_, p)| p).sum();
                for &(eid, p) in top {
                    active_ids.push(eid);
                    active_weights.push(p / top_sum);
                }
            }

            let x_arr = bf16_array(&x_vals, &[m as i64, H as i64]);
            let r_arr = MxArray::from_float32(&rlogits, &[m as i64, E as i64]).unwrap();
            let sh_arr = bf16_array(&shared_out_vals, &[m as i64, H as i64]);
            let sl_arr = bf16_array(&shared_logit_vals, &[m as i64]);

            let got = qwen35_moe_kquant_cuda(
                &x_arr,
                &r_arr,
                false,
                &sh_arr,
                &sl_arr,
                &wg,
                &sg,
                &bg,
                &wu,
                &su,
                &bu,
                &wd,
                &sd,
                &bd,
                g_fmt,
                u_fmt,
                d_fmt,
                TOP_K as i32,
                true,
            )
            .unwrap()
            .unwrap_or_else(|| panic!("qwen35_moe_kquant_cuda({tag}, M={m}) must be admitted"));

            // Exact CPU dequant reference
            let mut want = vec![0.0f32; m * H];
            let mut mid = vec![0.0f64; I];
            for t in 0..m {
                let xt = &x_vals[t * H..(t + 1) * H];
                let mut y = vec![0.0f64; H];
                for k_i in 0..TOP_K {
                    let e = active_ids[t * TOP_K + k_i];
                    let w_sc = active_weights[t * TOP_K + k_i] as f64;
                    for i in 0..I {
                        let g_row = &wg_f[(e * I + i) * H..(e * I + i + 1) * H];
                        let u_row = &wu_f[(e * I + i) * H..(e * I + i + 1) * H];
                        let mut ga = 0.0f64;
                        let mut ua = 0.0f64;
                        for h in 0..H {
                            let xv = xt[h] as f64;
                            ga += xv * (g_row[h] as f64);
                            ua += xv * (u_row[h] as f64);
                        }
                        let silu = ga / (1.0 + (-ga).exp());
                        mid[i] = f32_round_bf16((silu * ua) as f32) as f64;
                    }
                    for h in 0..H {
                        let d_row = &wd_f[(e * H + h) * I..(e * H + h + 1) * I];
                        let mut da = 0.0f64;
                        for i in 0..I {
                            da += mid[i] * (d_row[i] as f64);
                        }
                        y[h] += w_sc * da;
                    }
                }
                let sg_val = sigmoid_f32(shared_logit_vals[t]) as f64;
                for h in 0..H {
                    want[t * H + h] = f32_round_bf16(
                        (y[h] + sg_val * (shared_out_vals[t * H + h] as f64)) as f32,
                    );
                }
            }

            assert_close(
                &format!("qwen35_moe_kquant({tag}, M={m})"),
                &read_bf16_f32(&got),
                &want,
                0.15,
                0.03,
            );
        }
    }

    // Explicit cutoff-tie regression (Codex Round 3): when two experts have
    // identical BF16 router logits straddling the top-K cutoff with distinct
    // weights, `qwen35_moe_kquant_cuda` (Qwen4 entry) must select the LOWER
    // expert ID, matching `router_topk_cuda`.
    {
        let (wg, sg, bg, wg_f) = build_kquant_bank(&mut rng, 0, E, I, H);
        let (wu, su, bu, wu_f) = build_kquant_bank(&mut rng, 0, E, I, H);
        let (wd, sd, bd, wd_f) = build_kquant_bank(&mut rng, 1, E, H, I);
        let x_vals: Vec<f32> = (0..H)
            .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
            .collect();
        let x_arr = bf16_array(&x_vals, &[1, H as i64]);
        let zeros_h = bf16_array(&vec![0.0f32; H], &[1, H as i64]);
        let zeros_1 = MxArray::from_float32(&[0.0f32], &[1]).unwrap();
        // top_k = 2: expert 0 is strictly highest (5.0); experts 3 and 11 tie at 2.0!
        let mut rlogits = vec![-12.0f32; E];
        rlogits[0] = 5.0;
        rlogits[3] = 2.0;
        rlogits[11] = 2.0;
        let rlogits_bf16 = bf16_array(&rlogits, &[1, E as i64]);

        let (ids_q4, scores_q4) = router_topk_cuda(&rlogits_bf16, 2)
            .unwrap()
            .expect("router_topk_cuda must be admitted");
        let ids_vec = ids_q4.to_uint32().unwrap();
        let scores_vec = scores_q4.to_float32().unwrap();
        assert_eq!(
            ids_vec.as_ref(),
            &[0u32, 3u32],
            "router_topk_cuda must break tie in favor of lower ID 3"
        );

        let got = qwen35_moe_kquant_cuda(
            &x_arr,
            &rlogits_bf16,
            false,
            &zeros_h,
            &zeros_1,
            &wg,
            &sg,
            &bg,
            &wu,
            &su,
            &bu,
            &wd,
            &sd,
            &bd,
            0,
            0,
            1,
            2,
            true,
        )
        .unwrap()
        .expect("qwen35_moe_kquant_cuda tie test must be admitted");

        let eval_experts = |chosen: [usize; 2]| -> Vec<f32> {
            let mut y = vec![0.0f64; H];
            let mut mid = vec![0.0f64; I];
            for (k_i, &e) in chosen.iter().enumerate() {
                let w_sc = scores_vec[k_i] as f64;
                for i in 0..I {
                    let mut ga = 0.0f64;
                    let mut ua = 0.0f64;
                    for h in 0..H {
                        let xv = x_vals[h] as f64;
                        ga += xv * (wg_f[(e * I + i) * H + h] as f64);
                        ua += xv * (wu_f[(e * I + i) * H + h] as f64);
                    }
                    let silu = ga / (1.0 + (-ga).exp());
                    mid[i] = f32_round_bf16((silu * ua) as f32) as f64;
                }
                for h in 0..H {
                    let mut da = 0.0f64;
                    for i in 0..I {
                        da += mid[i] * (wd_f[(e * H + h) * I + i] as f64);
                    }
                    y[h] += w_sc * da;
                }
            }
            y.into_iter().map(|v| f32_round_bf16(v as f32)).collect()
        };
        let want_lower = eval_experts([0, 3]);
        let want_higher = eval_experts([0, 11]);
        let got_f = read_bf16_f32(&got);
        let diff_lower: f32 = got_f
            .iter()
            .zip(&want_lower)
            .map(|(a, b)| (a - b).abs())
            .sum();
        let diff_higher: f32 = got_f
            .iter()
            .zip(&want_higher)
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            diff_lower * 3.0 < diff_higher,
            "cutoff tie must select lower expert 3 (diff_lower={diff_lower} vs diff_higher={diff_higher})"
        );
        assert_close(
            "qwen4_moe_kquant_cutoff_tie_lower_id",
            &got_f,
            &want_lower,
            0.15,
            0.03,
        );
    }
}

#[test]
fn qwen4_35b_hc_up_mix_prefill_h2048_parity() {
    if !cuda_available() {
        return;
    }
    const H: usize = 2048;
    const HC: usize = 4;
    const W: usize = H * HC;
    const R: usize = 256;
    let mut rng = Rng::new(0x435B_004C);
    let (wu, su, bu, wu_f) = build_affine_bank(&mut rng, 8, 1, W, R, false);
    for m in [32usize, 137, 576] {
        let down_vals: Vec<f32> = (0..m * R)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let norm_vals: Vec<f32> = (0..m * W)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let down_arr = bf16_array(&down_vals, &[1, m as i64, R as i64]);
        let norm_arr = bf16_array(&norm_vals, &[1, m as i64, W as i64]);
        let got = hc_up_mix_prefill_cuda(&down_arr, &norm_arr, &wu, &su, &bu)
            .unwrap()
            .expect("h2048 hc_up_mix_prefill_cuda admitted");
        // Spot-check first 8 and last 8 rows against exact f64 reference
        let got_f = read_bf16_f32(&got);
        let check_rows: Vec<usize> = (0..8).chain(m - 8..m).collect();
        let mut got_sub = Vec::with_capacity(check_rows.len() * H);
        let mut ref_sub = Vec::with_capacity(check_rows.len() * H);
        for &t in &check_rows {
            let drow = &down_vals[t * R..(t + 1) * R];
            let nrow = &norm_vals[t * W..(t + 1) * W];
            got_sub.extend_from_slice(&got_f[t * H..(t + 1) * H]);
            for h in 0..H {
                let mut sum = 0.0f32;
                for s in 0..HC {
                    let row_idx = s * H + h;
                    let wrow = &wu_f[row_idx * R..(row_idx + 1) * R];
                    let mut acc = 0.0f64;
                    for r in 0..R {
                        acc += (drow[r] as f64) * (wrow[r] as f64);
                    }
                    let sig = f32_round_bf16(sigmoid_f32(f32_round_bf16(acc as f32)));
                    sum += f32_round_bf16(sig * nrow[row_idx]);
                }
                ref_sub.push(f32_round_bf16(sum * 0.25));
            }
        }
        assert_close(
            &format!("h2048 hc_up_mix_prefill(M={m})"),
            &got_sub,
            &ref_sub,
            0.08,
            0.01,
        );
    }
}

#[test]
fn qwen4_gdn_fla64_prefill_parity() {
    if !cuda_available() {
        return;
    }
    const D: usize = 128;
    const EPS: f32 = 1e-6;
    let mut rng = Rng::new(0x6D4F_1A64);

    let make_l2_vec = |rng: &mut Rng, n_vecs: usize, scale: f32| -> Vec<f32> {
        let mut out = vec![0.0f32; n_vecs * D];
        for i in 0..n_vecs {
            let sl = &mut out[i * D..(i + 1) * D];
            let mut sq = 0.0f32;
            for v in sl.iter_mut() {
                *v = rng.uniform(-1.0, 1.0);
                sq += *v * *v;
            }
            let inv = scale / sq.sqrt().max(1e-6);
            for v in sl.iter_mut() {
                *v = f32_round_bf16(*v * inv);
            }
        }
        out
    };

    for &(tag, hk, hv, t, tiled, sigmoid, beta_bf16, extreme_decay) in &[
        (
            "q4_35b_t64",
            16usize,
            32usize,
            64usize,
            true,
            true,
            false,
            false,
        ),
        ("q4_35b_t65", 16, 32, 65, true, true, false, false),
        ("q4_35b_t137", 16, 32, 137, true, true, false, false),
        ("q4_flash_t128", 16, 48, 128, true, true, false, false),
        ("q35_t137_bf16beta", 16, 32, 137, false, false, true, false),
        (
            "q4_35b_extreme_zero_decay",
            16,
            32,
            137,
            true,
            true,
            false,
            true,
        ),
    ] {
        let q = make_l2_vec(&mut rng, t * hk, (D as f32).powf(-0.5));
        let k = make_l2_vec(&mut rng, t * hk, 1.0);
        let v: Vec<f32> = (0..t * hv * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let g: Vec<f32> = (0..t * hv)
            .map(|idx| {
                if extreme_decay && idx % 17 == 0 {
                    0.0f32
                } else if extreme_decay && idx % 7 == 0 {
                    (-55.0f32).exp()
                } else {
                    rng.uniform(0.75, 0.995)
                }
            })
            .collect();
        let beta: Vec<f32> = (0..t * hv)
            .map(|_| {
                let b = rng.uniform(0.05, 0.85);
                if beta_bf16 { f32_round_bf16(b) } else { b }
            })
            .collect();
        let z: Vec<f32> = (0..t * hv * D)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let state0: Vec<f32> = (0..hv * D * D).map(|_| rng.uniform(-0.2, 0.2)).collect();
        let w_f32: Vec<f32> = (0..D).map(|_| rng.uniform(0.7, 1.3)).collect();

        let qa = bf16_array(&q, &[1, t as i64, hk as i64, D as i64]);
        let ka = bf16_array(&k, &[1, t as i64, hk as i64, D as i64]);
        let va = bf16_array(&v, &[1, t as i64, hv as i64, D as i64]);
        let ga = MxArray::from_float32(&g, &[1, t as i64, hv as i64]).unwrap();
        let ba = if beta_bf16 {
            bf16_array(&beta, &[1, t as i64, hv as i64])
        } else {
            MxArray::from_float32(&beta, &[1, t as i64, hv as i64]).unwrap()
        };
        let za = bf16_array(&z, &[1, t as i64, (hv * D) as i64]);
        let sa = MxArray::from_float32(&state0, &[1, hv as i64, D as i64, D as i64]).unwrap();
        let wa = MxArray::from_float32(&w_f32, &[D as i64]).unwrap();

        let (got_y, got_s) = gdn_hooks::prefill_chain_gated_with_gate(
            &qa, &ka, &va, &ga, &ba, &sa, &za, &wa, EPS, tiled, sigmoid,
        )
        .unwrap()
        .expect("gdn FLA64 prefill must be admitted");
        let (want_y, want_s) = cpu_gdn_step_ref(
            &q, &k, &v, &g, &beta, &state0, &z, &w_f32, t, hk, hv, tiled, EPS, sigmoid,
        );
        assert_close(
            &format!("gdn_fla64({tag}) y"),
            &read_bf16_f32(&got_y),
            &want_y,
            5e-2,
            8e-3,
        );
        got_s.eval();
        assert_close(
            &format!("gdn_fla64({tag}) state"),
            &got_s.to_float32().unwrap(),
            &want_s,
            2e-2,
            5e-3,
        );
    }

    // Verify exact capture_step=64 (FLA boundary) and capture_step=100 (fallback)
    for &cap_step in &[64usize, 100usize] {
        let (hk, hv, t) = (16usize, 32usize, 128usize);
        let q = make_l2_vec(&mut rng, t * hk, (D as f32).powf(-0.5));
        let k = make_l2_vec(&mut rng, t * hk, 1.0);
        let v: Vec<f32> = (0..t * hv * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let g: Vec<f32> = (0..t * hv).map(|_| rng.uniform(0.8, 0.99)).collect();
        let beta: Vec<f32> = (0..t * hv).map(|_| rng.uniform(0.05, 0.7)).collect();
        let z: Vec<f32> = (0..t * hv * D)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let state0: Vec<f32> = (0..hv * D * D).map(|_| rng.uniform(-0.15, 0.15)).collect();
        let w_f32: Vec<f32> = (0..D).map(|_| rng.uniform(0.7, 1.3)).collect();

        let qa = bf16_array(&q, &[1, t as i64, hk as i64, D as i64]);
        let ka = bf16_array(&k, &[1, t as i64, hk as i64, D as i64]);
        let va = bf16_array(&v, &[1, t as i64, hv as i64, D as i64]);
        let ga = MxArray::from_float32(&g, &[1, t as i64, hv as i64]).unwrap();
        let ba = MxArray::from_float32(&beta, &[1, t as i64, hv as i64]).unwrap();
        let za = bf16_array(&z, &[1, t as i64, (hv * D) as i64]);
        let sa = MxArray::from_float32(&state0, &[1, hv as i64, D as i64, D as i64]).unwrap();
        let wa = MxArray::from_float32(&w_f32, &[D as i64]).unwrap();

        let (got_y, got_s, got_cap) = gdn_hooks::prefill_chain_gated_cap(
            &qa,
            &ka,
            &va,
            &ga,
            &ba,
            &sa,
            &za,
            &wa,
            EPS,
            false,
            cap_step as i32,
        )
        .unwrap()
        .expect("gdn FLA64 capture_step must be admitted");
        let (want_y, want_s) = cpu_gdn_step_ref(
            &q, &k, &v, &g, &beta, &state0, &z, &w_f32, t, hk, hv, false, EPS, false,
        );
        let (_, want_cap) = cpu_gdn_step_ref(
            &q, &k, &v, &g, &beta, &state0, &z, &w_f32, cap_step, hk, hv, false, EPS, false,
        );
        assert_close(
            &format!("gdn_fla64(cap={cap_step}) y"),
            &read_bf16_f32(&got_y),
            &want_y,
            5e-2,
            8e-3,
        );
        got_s.eval();
        got_cap.eval();
        assert_close(
            &format!("gdn_fla64(cap={cap_step}) final_state"),
            &got_s.to_float32().unwrap(),
            &want_s,
            2e-2,
            5e-3,
        );
        assert_close(
            &format!("gdn_fla64(cap={cap_step}) cap_state"),
            &got_cap.to_float32().unwrap(),
            &want_cap,
            2e-2,
            5e-3,
        );
    }
}

#[test]
fn qwen4_35b_qsa_paged_qtiled_gqa8_parity() {
    if !cuda_available() {
        return;
    }
    const HQ: usize = 16;
    const HKV: usize = 2;
    const GQA: usize = HQ / HKV; // 8
    const D: usize = 256;
    const ID: usize = 128;
    const PAGE: usize = 32;
    const BASE_POS: usize = 2048;
    const Q_LEN: usize = 137;
    const KV_LEN: usize = BASE_POS + Q_LEN;
    const NUM_PAGES: usize = KV_LEN.div_ceil(PAGE);
    const NUM_IDX_BLOCKS: usize = KV_LEN / 4; // complete 4-token blocks
    const TOP_K_BLOCKS: usize = 64;
    let scale = (D as f32).powf(-0.5);
    let idx_scale = (ID as f32).powf(-0.5);
    let mut rng = Rng::new(0x95A8_35B0);

    // Non-identity shuffled page table to catch any block-table indexing bugs.
    let mut phys_pages: Vec<i32> = (0..NUM_PAGES as i32).collect();
    for i in (1..NUM_PAGES).rev() {
        let j = (rng.next_u32() as usize) % (i + 1);
        phys_pages.swap(i, j);
    }
    let bt_arr = MxArray::from_int32(&phys_pages, &[1, NUM_PAGES as i64]).unwrap();

    let q_vals: Vec<f32> = (0..HQ * Q_LEN * D)
        .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
        .collect();
    let k_logical: Vec<f32> = (0..KV_LEN * HKV * D)
        .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
        .collect();
    let v_logical: Vec<f32> = (0..KV_LEN * HKV * D)
        .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
        .collect();
    let mut k_pool = vec![0.0f32; NUM_PAGES * HKV * PAGE * D];
    let mut v_pool = vec![0.0f32; NUM_PAGES * HKV * PAGE * D];
    for pos in 0..KV_LEN {
        let lp = pos / PAGE;
        let off = pos % PAGE;
        let pp = phys_pages[lp] as usize;
        for hkv in 0..HKV {
            let src = (pos * HKV + hkv) * D;
            let dst = ((pp * HKV + hkv) * PAGE + off) * D;
            k_pool[dst..dst + D].copy_from_slice(&k_logical[src..src + D]);
            v_pool[dst..dst + D].copy_from_slice(&v_logical[src..src + D]);
        }
    }
    let iq_vals: Vec<f32> = (0..4 * Q_LEN * ID)
        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
        .collect();
    let idx_logical: Vec<f32> = (0..NUM_IDX_BLOCKS * ID)
        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
        .collect();
    // Index pool is `[NUM_PAGES, PAGE/4, ID]` = `[NUM_PAGES, 8, 128]`
    let mut idx_pool = vec![0.0f32; NUM_PAGES * 8 * ID];
    for blk in 0..NUM_IDX_BLOCKS {
        let lp = blk / 8;
        let sub = blk % 8;
        let pp = phys_pages[lp] as usize;
        let dst = (pp * 8 + sub) * ID;
        idx_pool[dst..dst + ID].copy_from_slice(&idx_logical[blk * ID..(blk + 1) * ID]);
    }

    let q_arr = bf16_array(&q_vals, &[1, HQ as i64, Q_LEN as i64, D as i64]);
    let iq_arr = bf16_array(&iq_vals, &[1, 4, Q_LEN as i64, ID as i64]);
    let kp_arr = bf16_array(
        &k_pool,
        &[NUM_PAGES as i64, HKV as i64, PAGE as i64, D as i64],
    );
    let vp_arr = bf16_array(
        &v_pool,
        &[NUM_PAGES as i64, HKV as i64, PAGE as i64, D as i64],
    );
    let ip_arr = bf16_array(&idx_pool, &[NUM_PAGES as i64, 8, ID as i64]);

    let got = paged_qsa_prefill_cuda(
        &q_arr,
        Some(&iq_arr),
        None,
        &kp_arr,
        &vp_arr,
        None,
        None,
        Some(&ip_arr),
        &bt_arr,
        BASE_POS,
        Some(NUM_IDX_BLOCKS),
        scale,
        TOP_K_BLOCKS,
        None,
    )
    .unwrap()
    .expect("paged_qsa_prefill_cuda gqa=8 qtiled<8,8> must be admitted");
    let got_f = read_bf16_f32(&got);

    // Verify first 16 and last 16 queries (including incomplete causal tail!) vs exact CPU ref
    let check_qs: Vec<usize> = (0..16).chain(Q_LEN - 16..Q_LEN).collect();
    let mut got_sub = Vec::new();
    let mut ref_sub = Vec::new();
    for &qi in &check_qs {
        let qe = BASE_POS + qi + 1;
        let comp_blks = (qe / 4).min(NUM_IDX_BLOCKS);
        let tail_start = comp_blks * 4;
        // Exact indexer scores: sum_{h=0..4} relu(iq[h, qi] . idx_k[blk] * idx_scale)
        let mut blk_scores: Vec<(f32, usize)> = (0..comp_blks)
            .map(|blk| {
                let kr = &idx_logical[blk * ID..(blk + 1) * ID];
                let mut sc = 0.0f32;
                for ih in 0..4 {
                    let qr = &iq_vals[(ih * Q_LEN + qi) * ID..(ih * Q_LEN + qi + 1) * ID];
                    let mut dot = 0.0f32;
                    for d in 0..ID {
                        dot += qr[d] * kr[d];
                    }
                    let v = dot * idx_scale;
                    if v > 0.0 {
                        sc += v;
                    }
                }
                (sc, blk)
            })
            .collect();
        blk_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut sel_tokens: Vec<usize> = Vec::with_capacity(TOP_K_BLOCKS * 4 + 4);
        for &(_, blk) in blk_scores.iter().take(TOP_K_BLOCKS) {
            for off in 0..4 {
                sel_tokens.push(blk * 4 + off);
            }
        }
        for pos in tail_start..qe {
            sel_tokens.push(pos);
        }
        for hq in 0..HQ {
            let hkv = hq / GQA;
            let qrow = &q_vals[(hq * Q_LEN + qi) * D..(hq * Q_LEN + qi + 1) * D];
            let mut logits = Vec::with_capacity(sel_tokens.len());
            let mut max_l = f32::NEG_INFINITY;
            for &pos in &sel_tokens {
                let krow = &k_logical[(pos * HKV + hkv) * D..(pos * HKV + hkv + 1) * D];
                let mut dot = 0.0f32;
                for d in 0..D {
                    dot += qrow[d] * krow[d];
                }
                let l = dot * scale;
                if l > max_l {
                    max_l = l;
                }
                logits.push(l);
            }
            let mut sum_w = 0.0f32;
            let mut acc = vec![0.0f32; D];
            for (idx_t, &pos) in sel_tokens.iter().enumerate() {
                let w = (logits[idx_t] - max_l).exp();
                sum_w += w;
                let vrow = &v_logical[(pos * HKV + hkv) * D..(pos * HKV + hkv + 1) * D];
                for d in 0..D {
                    acc[d] += w * vrow[d];
                }
            }
            let inv = 1.0f32 / sum_w;
            for &val in acc.iter().take(D) {
                ref_sub.push(f32_round_bf16(val * inv));
            }
            let g_off = (hq * Q_LEN + qi) * D;
            got_sub.extend_from_slice(&got_f[g_off..g_off + D]);
        }
    }
    assert_close(
        "qwen4_35b_qsa_paged_qtiled_gqa8",
        &got_sub,
        &ref_sub,
        3e-2,
        1e-2,
    );
}

#[test]
fn qwen4_35b_q6k_moe_all_regimes_parity() {
    if !cuda_available() {
        return;
    }
    let mut rng = Rng::new(0x06C6_35B4);

    // Covers:
    //  1) All-Q6_K (UD-Q6_K_XL) on H=2048/I=512 across M=1 (vectorized M=1),
    //     M=2,7,16 (few BF16 TC MMA), M=17,33,70,137 (prefill BF16 TC MMA hot BM=64 + cold BM=32).
    //  2) All-Q6_K on H=2560/I=640 (non-pow2 N/64 tiles) across M=1,8,70.
    //  3) Mixed Q4K_Q4K_Q6K (UD-Q4_K_XL Q6_K down layers) across M=1,8,17,70.
    //  4) Mixed Q6K_Q4K_Q4K (g_fmt!=u_fmt fallback + persistent 1D down_kq) across M=1,8,70.
    let configs: &[(usize, usize, usize, i32, i32, i32, &str, &[usize])] = &[
        (
            2048,
            512,
            32,
            2,
            2,
            2,
            "Q6K_Q6K_Q6K_H2048",
            &[1, 2, 7, 16, 17, 33, 70, 137],
        ),
        (2560, 768, 32, 2, 2, 2, "Q6K_Q6K_Q6K_H2560", &[1, 8, 70]),
        (2560, 768, 32, 2, 2, 1, "Q6K_Q6K_Q5K_H2560", &[1, 8, 70]),
        (2048, 512, 32, 0, 0, 2, "Q4K_Q4K_Q6K_H2048", &[1, 8, 17, 70]),
        (2048, 512, 32, 2, 0, 0, "Q6K_Q4K_Q4K_H2048", &[1, 8, 70]),
    ];
    const TOP_K: usize = 8;

    let build_bank = |rng: &mut Rng, fmt: i32, e: usize, n: usize, k: usize| {
        if fmt == 2 {
            build_q6k_bank_3d(rng, e, n, k)
        } else {
            build_kquant_bank(rng, fmt, e, n, k)
        }
    };

    for &(h, i_dim, e_cnt, g_fmt, u_fmt, d_fmt, tag, ms) in configs {
        let (wg, sg, bg, wg_f) = build_bank(&mut rng, g_fmt, e_cnt, i_dim, h);
        let (wu, su, bu, wu_f) = build_bank(&mut rng, u_fmt, e_cnt, i_dim, h);
        let (wd, sd, bd, wd_f) = build_bank(&mut rng, d_fmt, e_cnt, h, i_dim);

        for &m in ms {
            let x_vals: Vec<f32> = (0..m * h)
                .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
                .collect();
            let shared_out_vals: Vec<f32> = (0..m * h)
                .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
                .collect();
            let shared_logit_vals: Vec<f32> = (0..m)
                .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
                .collect();

            // Craft routing with both hot experts (experts 0,1 hit by all M tokens -> >= 64 -> hot BM=64)
            // and cold experts (1..31 hits -> cold BM=32), plus occasional partial tiles.
            let mut rlogits = vec![-12.0f32; m * e_cnt];
            let mut active_ids = Vec::with_capacity(m * TOP_K);
            let mut active_weights = Vec::with_capacity(m * TOP_K);
            for t in 0..m {
                let mut chosen = [0usize; TOP_K];
                chosen[0] = 0;
                chosen[1] = 1;
                chosen[2] = 2 + (t / 3) % 4;
                chosen[3] = 6 + (t % 4);
                for (k_i, slot) in chosen.iter_mut().enumerate().skip(4) {
                    *slot = 10 + ((t * 7 + k_i * 3) % (e_cnt - 10));
                }
                let mut seen = vec![false; e_cnt];
                for slot in chosen.iter_mut() {
                    let mut e = *slot;
                    while seen[e] {
                        e = (e + 1) % e_cnt;
                    }
                    seen[e] = true;
                    *slot = e;
                }
                for (k_i, &e) in chosen.iter().enumerate() {
                    rlogits[t * e_cnt + e] =
                        4.0 + (TOP_K - k_i) as f32 * 0.3 + rng.uniform(0.0, 0.08);
                }
                let row = &rlogits[t * e_cnt..(t + 1) * e_cnt];
                let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = row.iter().map(|&v| (v - max_l).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                let mut probs: Vec<(usize, f32)> = exps
                    .iter()
                    .enumerate()
                    .map(|(idx, &v)| (idx, v / sum_e))
                    .collect();
                probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let top = &probs[..TOP_K];
                let top_sum: f32 = top.iter().map(|&(_, p)| p).sum();
                for &(eid, p) in top {
                    active_ids.push(eid);
                    active_weights.push(p / top_sum);
                }
            }

            let x_arr = bf16_array(&x_vals, &[m as i64, h as i64]);
            let r_arr = MxArray::from_float32(&rlogits, &[m as i64, e_cnt as i64]).unwrap();
            let sh_arr = bf16_array(&shared_out_vals, &[m as i64, h as i64]);
            let sl_arr = bf16_array(&shared_logit_vals, &[m as i64]);

            let got = qwen35_moe_kquant_cuda(
                &x_arr,
                &r_arr,
                false,
                &sh_arr,
                &sl_arr,
                &wg,
                &sg,
                &bg,
                &wu,
                &su,
                &bu,
                &wd,
                &sd,
                &bd,
                g_fmt,
                u_fmt,
                d_fmt,
                TOP_K as i32,
                true,
            )
            .unwrap()
            .unwrap_or_else(|| panic!("qwen35_moe_kquant_cuda({tag}, M={m}) must be admitted"));
            let got_f = read_bf16_f32(&got);

            // Spot-check a representative subset of tokens for large M (first 4, middle 4, last 4)
            // and all tokens for small M <= 16.
            let check_tokens: Vec<usize> = if m <= 16 {
                (0..m).collect()
            } else {
                let mut v = vec![0, 1, 2, 3, m / 2 - 1, m / 2, m - 2, m - 1];
                v.sort_unstable();
                v.dedup();
                v
            };

            let mut got_sub = Vec::with_capacity(check_tokens.len() * h);
            let mut want_sub = Vec::with_capacity(check_tokens.len() * h);
            let mut mid = vec![0.0f64; i_dim];
            for &t in &check_tokens {
                let xt = &x_vals[t * h..(t + 1) * h];
                let mut y = vec![0.0f64; h];
                for k_i in 0..TOP_K {
                    let e = active_ids[t * TOP_K + k_i];
                    let w_sc = active_weights[t * TOP_K + k_i] as f64;
                    for ii in 0..i_dim {
                        let g_row = &wg_f[(e * i_dim + ii) * h..(e * i_dim + ii + 1) * h];
                        let u_row = &wu_f[(e * i_dim + ii) * h..(e * i_dim + ii + 1) * h];
                        let mut ga = 0.0f64;
                        let mut ua = 0.0f64;
                        for hh in 0..h {
                            let xv = xt[hh] as f64;
                            ga += xv * (g_row[hh] as f64);
                            ua += xv * (u_row[hh] as f64);
                        }
                        let silu = ga / (1.0 + (-ga).exp());
                        mid[ii] = f32_round_bf16((silu * ua) as f32) as f64;
                    }
                    for hh in 0..h {
                        let d_row = &wd_f[(e * h + hh) * i_dim..(e * h + hh + 1) * i_dim];
                        let mut da = 0.0f64;
                        for ii in 0..i_dim {
                            da += mid[ii] * (d_row[ii] as f64);
                        }
                        y[hh] += w_sc * da;
                    }
                }
                let sg_val = sigmoid_f32(shared_logit_vals[t]) as f64;
                for hh in 0..h {
                    want_sub.push(f32_round_bf16(
                        (y[hh] + sg_val * (shared_out_vals[t * h + hh] as f64)) as f32,
                    ));
                }
                got_sub.extend_from_slice(&got_f[t * h..(t + 1) * h]);
            }

            assert_close(
                &format!("qwen4_q6k_moe({tag}, M={m})"),
                &got_sub,
                &want_sub,
                0.15,
                0.025,
            );
        }
    }
}

#[test]
fn test_paged_qsa_attention_batch_lanes_tree_cuda_parity_and_isolation() {
    if !cuda_available() {
        eprintln!(
            "skipping test_paged_qsa_attention_batch_lanes_tree_cuda_parity_and_isolation: no CUDA GPU"
        );
        return;
    }
    use mlx_core::kernels::qwen4::cuda::{
        PagedQsaTreeExtra, paged_qsa_attention_batch_lanes_tree_cuda,
    };

    const HKV: usize = 2;
    const HQ: usize = 8;
    const D: usize = 256;
    const PAGE: usize = 32;
    const ID: usize = 128;
    const IH: usize = 4;
    let scale = (D as f32).powf(-0.5);

    struct LaneSpec {
        base: usize,
        tree_len: usize,
        parents: Vec<i32>,
        pages: Vec<i32>,
    }

    let make_tree_masks = |parents: &[i32]| -> Vec<u32> {
        let t = parents.len();
        let mut masks = vec![0u32; t];
        for (i, slot) in masks.iter_mut().enumerate() {
            let mut m = 0u32;
            let mut cur = i as i32;
            while cur >= 0 {
                m |= 1u32 << (cur as usize);
                cur = parents[cur as usize];
            }
            *slot = m;
        }
        masks
    };

    let make_depths = |parents: &[i32]| -> Vec<usize> {
        let t = parents.len();
        let mut d = vec![0usize; t];
        for i in 1..t {
            d[i] = d[parents[i] as usize] + 1;
        }
        d
    };

    let mut rng = Rng::new(0x74EE_1A4E);
    const POOL_PAGES: usize = 16;
    let k_pool_vals: Vec<f32> = (0..POOL_PAGES * HKV * PAGE * D)
        .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
        .collect();
    let v_pool_vals: Vec<f32> = (0..POOL_PAGES * HKV * PAGE * D)
        .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
        .collect();
    let idx_pool_vals: Vec<f32> = (0..POOL_PAGES * 8 * ID)
        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
        .collect();
    let k_pool = bf16_array(
        &k_pool_vals,
        &[POOL_PAGES as i64, HKV as i64, PAGE as i64, D as i64],
    );
    let v_pool = bf16_array(
        &v_pool_vals,
        &[POOL_PAGES as i64, HKV as i64, PAGE as i64, D as i64],
    );
    let idx_pool = bf16_array(&idx_pool_vals, &[POOL_PAGES as i64, 8, ID as i64]);

    // -------------------------------------------------------------------------
    // Case 1: 4-lane dense tree (heterogeneous [12, 10, 6, 4], T_tot = 32)
    // Also poisons high bits >= lane_tree_len[l] in tree_mask to verify strict
    // per-lane bounds enforcement!
    // -------------------------------------------------------------------------
    {
        let lanes = [
            LaneSpec {
                base: 19,
                tree_len: 12,
                parents: vec![-1, 0, 1, 2, 0, 4, 5, 1, 7, 2, 9, 4],
                pages: vec![0],
            },
            LaneSpec {
                base: 22,
                tree_len: 10,
                parents: vec![-1, 0, 1, 2, 3, 0, 5, 6, 1, 8],
                pages: vec![1],
            },
            LaneSpec {
                base: 26,
                tree_len: 6,
                parents: vec![-1, 0, 1, 0, 3, 4],
                pages: vec![2],
            },
            LaneSpec {
                base: 11,
                tree_len: 4,
                parents: vec![-1, 0, 1, 0],
                pages: vec![3],
            },
        ];
        let num_lanes = lanes.len();
        let t_tot: usize = lanes.iter().map(|l| l.tree_len).sum();
        assert_eq!(t_tot, 32);

        let q_vals: Vec<f32> = (0..HQ * t_tot * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
            .collect();
        let q_all = bf16_array(&q_vals, &[1, HQ as i64, t_tot as i64, D as i64]);

        let max_pages = 1usize;
        let mut bt_flat = vec![-1i32; num_lanes * max_pages];
        let mut r2l = Vec::with_capacity(t_tot);
        let mut qends = Vec::with_capacity(t_tot);
        let mut lane_nb = Vec::with_capacity(num_lanes);
        let mut lane_tbase = Vec::with_capacity(num_lanes);
        let mut lane_tlen = Vec::with_capacity(num_lanes);
        let mut tmasks_poisoned = Vec::with_capacity(t_tot);

        for (l, spec) in lanes.iter().enumerate() {
            bt_flat[l] = spec.pages[0];
            lane_nb.push((spec.base / 4) as i32);
            lane_tbase.push(spec.base as i32);
            lane_tlen.push(spec.tree_len as i32);
            let poison_bits = if spec.tree_len < 32 {
                !((1u32 << spec.tree_len) - 1u32)
            } else {
                0u32
            };
            for m in make_tree_masks(&spec.parents) {
                r2l.push(l as i32);
                qends.push((spec.base + spec.tree_len) as i32);
                tmasks_poisoned.push(m | poison_bits);
            }
        }

        let bt_arr = MxArray::from_int32(&bt_flat, &[num_lanes as i64, max_pages as i64]).unwrap();
        let r2l_arr = MxArray::from_int32(&r2l, &[t_tot as i64]).unwrap();
        let qends_arr = MxArray::from_int32(&qends, &[t_tot as i64]).unwrap();
        let lnb_arr = MxArray::from_int32(&lane_nb, &[num_lanes as i64]).unwrap();
        let tm_arr = MxArray::from_uint32(&tmasks_poisoned, &[t_tot as i64]).unwrap();
        let ltbase_arr = MxArray::from_int32(&lane_tbase, &[num_lanes as i64]).unwrap();
        let ltlen_arr = MxArray::from_int32(&lane_tlen, &[num_lanes as i64]).unwrap();

        let got_batch = paged_qsa_attention_batch_lanes_tree_cuda(
            &q_all,
            None,
            None,
            &k_pool,
            &v_pool,
            None,
            None,
            None,
            &bt_arr,
            &r2l_arr,
            &qends_arr,
            &lnb_arr,
            Some(&tm_arr),
            Some(&ltbase_arr),
            Some(&ltlen_arr),
            scale,
            16,
            None,
        )
        .unwrap()
        .expect("4-lane dense tree paged QSA must be admitted");

        let mut row_off = 0i64;
        for (l, spec) in lanes.iter().enumerate() {
            let t = spec.tree_len as i64;
            let q_solo = q_all.slice_axis(2, row_off, row_off + t).unwrap();
            let bt_solo = MxArray::from_int32(&spec.pages, &[1, max_pages as i64]).unwrap();
            let r2l_solo = MxArray::zeros(&[t], Some(DType::Int32)).unwrap();
            let qends_solo = MxArray::from_int32(
                &vec![(spec.base + spec.tree_len) as i32; spec.tree_len],
                &[t],
            )
            .unwrap();
            let lnb_solo = MxArray::from_int32(&[(spec.base / 4) as i32], &[1]).unwrap();
            let tm_solo = MxArray::from_uint32(&make_tree_masks(&spec.parents), &[t]).unwrap();
            let ltbase_solo = MxArray::from_int32(&[spec.base as i32], &[1]).unwrap();
            let ltlen_solo = MxArray::from_int32(&[spec.tree_len as i32], &[1]).unwrap();
            let ref_solo = paged_qsa_attention_batch_lanes_tree_cuda(
                &q_solo,
                None,
                None,
                &k_pool,
                &v_pool,
                None,
                None,
                None,
                &bt_solo,
                &r2l_solo,
                &qends_solo,
                &lnb_solo,
                Some(&tm_solo),
                Some(&ltbase_solo),
                Some(&ltlen_solo),
                scale,
                16,
                None,
            )
            .unwrap()
            .expect("solo dense tree paged QSA must be admitted");

            let got_lane = got_batch.slice_axis(2, row_off, row_off + t).unwrap();
            assert_close(
                &format!("4-lane dense tree lane {l}"),
                &read_bf16_f32(&got_lane),
                &read_bf16_f32(&ref_solo),
                1e-2,
                1e-2,
            );
            row_off += t;
        }
    }

    // -------------------------------------------------------------------------
    // Case 2: 2x16 sparse + dense mixed AND 2x16 dual-sparse with PagedQsaTreeExtra
    // Tests both mixed (Lane 0 sparse + extra, Lane 1 dense no extra) and
    // dual-sparse (both lanes sparse + concatenated extra blocks with lane-offset
    // row_extra_ids) at top_k_blocks = 4!
    // -------------------------------------------------------------------------
    for dual_sparse in [false, true] {
        let lane0 = LaneSpec {
            base: 47, // 47 % 4 == 3 -> root completes extra block [44..=47], depth 4 completes another
            tree_len: 16,
            parents: vec![-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 10, 11, 1, 13, 2],
            pages: vec![0, 1], // 64 slots >= 47 + 16 = 63
        };
        let lane1 = if dual_sparse {
            LaneSpec {
                base: 78, // 78 % 4 == 2 -> depth 1 completes extra block [76..=79], depth 5 completes another
                tree_len: 16,
                parents: vec![-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 10, 2, 12, 13, 4],
                pages: vec![4, 5, 6], // 96 slots >= 78 + 16 = 94
            }
        } else {
            LaneSpec {
                base: 13, // lane_nb = 3 <= topk(4) -> dense lane in a sparse batch!
                tree_len: 16,
                parents: vec![-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 1, 10, 11, 2, 13, 3],
                pages: vec![8], // 32 slots >= 13 + 16 = 29
            }
        };
        let lanes = [lane0, lane1];
        let num_lanes = 2usize;
        let t_tot = 32usize;
        let topk = 4usize;
        let max_pages = lanes.iter().map(|l| l.pages.len()).max().unwrap();

        let q_vals: Vec<f32> = (0..HQ * t_tot * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
            .collect();
        let iq_vals: Vec<f32> = (0..IH * t_tot * ID)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let q_all = bf16_array(&q_vals, &[1, HQ as i64, t_tot as i64, D as i64]);
        let iq_all = bf16_array(&iq_vals, &[1, IH as i64, t_tot as i64, ID as i64]);

        // Build per-lane extra blocks and also concatenate into one flat multi-lane buffer.
        struct SoloExtra {
            eik_vals: Vec<f32>,
            eks: Vec<i32>,
            reid: Vec<i32>,
            rcnt: Vec<i32>,
            tlm: Vec<u32>,
            num_extra: usize,
        }
        let mut solo_extras: Vec<SoloExtra> = Vec::with_capacity(num_lanes);
        let mut bt_flat = vec![-1i32; num_lanes * max_pages];
        let mut r2l = Vec::with_capacity(t_tot);
        let mut qends = Vec::with_capacity(t_tot);
        let mut lane_nb = Vec::with_capacity(num_lanes);
        let mut lane_tbase = Vec::with_capacity(num_lanes);
        let mut lane_tlen = Vec::with_capacity(num_lanes);
        let mut tmasks = Vec::with_capacity(t_tot);

        let mut flat_eik_vals: Vec<f32> = Vec::new();
        let mut flat_eks: Vec<i32> = Vec::new();
        let mut flat_reid: Vec<i32> = Vec::new();
        let mut flat_rcnt: Vec<i32> = Vec::new();
        let mut flat_tlm: Vec<u32> = Vec::new();
        let mut flat_extra_offset = 0i32;

        for (l, spec) in lanes.iter().enumerate() {
            for (p_i, &pg) in spec.pages.iter().enumerate() {
                bt_flat[l * max_pages + p_i] = pg;
            }
            let depths = make_depths(&spec.parents);
            let masks = make_tree_masks(&spec.parents);
            lane_nb.push((spec.base / 4) as i32);
            lane_tbase.push(spec.base as i32);
            lane_tlen.push(spec.tree_len as i32);
            for &m in &masks {
                r2l.push(l as i32);
                qends.push((spec.base + spec.tree_len) as i32);
                tmasks.push(m);
            }

            let is_sparse_lane =
                (spec.base + depths.iter().copied().max().unwrap_or(0) + 1) / 4 > topk;
            let phys_slot = |logical_pos: usize| -> i32 {
                let pg = spec.pages[logical_pos / PAGE];
                pg * (PAGE as i32) + (logical_pos % PAGE) as i32
            };

            let mut node_eid: Vec<Option<i32>> = vec![None; spec.tree_len];
            let mut l_eik_vals: Vec<f32> = Vec::new();
            let mut l_eks: Vec<i32> = Vec::new();
            if is_sparse_lane {
                for u in 0..spec.tree_len {
                    let pos_u = spec.base + depths[u];
                    if (pos_u + 1) % 4 != 0 {
                        continue;
                    }
                    let start_pos = pos_u - 3;
                    let mut slots = [-1i32; 4];
                    let mut cur = u as i32;
                    while cur >= 0 {
                        let v = cur as usize;
                        let pos_v = spec.base + depths[v];
                        if pos_v < start_pos {
                            break;
                        }
                        slots[pos_v - start_pos] = phys_slot(spec.base + v);
                        cur = spec.parents[v];
                    }
                    for (k, slot) in slots.iter_mut().enumerate() {
                        if *slot < 0 {
                            *slot = phys_slot(start_pos + k);
                        }
                    }
                    let eid = (l_eks.len() / 4) as i32;
                    node_eid[u] = Some(eid);
                    l_eks.extend_from_slice(&slots);
                    for _ in 0..ID {
                        l_eik_vals.push(f32_round_bf16(rng.uniform(-0.5, 0.5)));
                    }
                }
            }
            let l_num_extra = l_eks.len() / 4;
            let mut l_reid = vec![-1i32; spec.tree_len * 4];
            let mut l_rcnt = vec![0i32; spec.tree_len];
            let mut l_tlm = vec![0u32; spec.tree_len];
            for q in 0..spec.tree_len {
                let mut path = Vec::new();
                let mut cur = q as i32;
                while cur >= 0 {
                    path.push(cur as usize);
                    cur = spec.parents[cur as usize];
                }
                path.reverse();
                let mut cnt = 0usize;
                for &v in &path {
                    if let Some(eid) = node_eid[v] {
                        l_reid[q * 4 + cnt] = eid;
                        cnt += 1;
                    }
                }
                l_rcnt[q] = cnt as i32;
                let tail_cut = if is_sparse_lane {
                    ((spec.base + depths[q] + 1) / 4) * 4
                } else {
                    0
                };
                let mut tm = 0u32;
                for &v in &path {
                    if spec.base + depths[v] >= tail_cut {
                        tm |= 1u32 << v;
                    }
                }
                l_tlm[q] = tm;
            }

            flat_eik_vals.extend_from_slice(&l_eik_vals);
            flat_eks.extend_from_slice(&l_eks);
            for &eid in &l_reid {
                flat_reid.push(if eid >= 0 {
                    eid + flat_extra_offset
                } else {
                    -1
                });
            }
            flat_rcnt.extend_from_slice(&l_rcnt);
            flat_tlm.extend_from_slice(&l_tlm);
            flat_extra_offset += l_num_extra as i32;

            solo_extras.push(SoloExtra {
                eik_vals: l_eik_vals,
                eks: l_eks,
                reid: l_reid,
                rcnt: l_rcnt,
                tlm: l_tlm,
                num_extra: l_num_extra,
            });
        }

        let total_extra = flat_extra_offset as usize;
        assert!((2..=32).contains(&total_extra));

        let bt_arr = MxArray::from_int32(&bt_flat, &[num_lanes as i64, max_pages as i64]).unwrap();
        let r2l_arr = MxArray::from_int32(&r2l, &[t_tot as i64]).unwrap();
        let qends_arr = MxArray::from_int32(&qends, &[t_tot as i64]).unwrap();
        let lnb_arr = MxArray::from_int32(&lane_nb, &[num_lanes as i64]).unwrap();
        let tm_arr = MxArray::from_uint32(&tmasks, &[t_tot as i64]).unwrap();
        let ltbase_arr = MxArray::from_int32(&lane_tbase, &[num_lanes as i64]).unwrap();
        let ltlen_arr = MxArray::from_int32(&lane_tlen, &[num_lanes as i64]).unwrap();
        let eik_arr = bf16_array(&flat_eik_vals, &[total_extra as i64, ID as i64]);
        let eks_arr = MxArray::from_int32(&flat_eks, &[total_extra as i64, 4]).unwrap();
        let reid_arr = MxArray::from_int32(&flat_reid, &[t_tot as i64, 4]).unwrap();
        let rcnt_arr = MxArray::from_int32(&flat_rcnt, &[t_tot as i64]).unwrap();
        let tlm_arr = MxArray::from_uint32(&flat_tlm, &[t_tot as i64]).unwrap();

        let got_batch = paged_qsa_attention_batch_lanes_tree_cuda(
            &q_all,
            Some(&iq_all),
            None,
            &k_pool,
            &v_pool,
            None,
            None,
            Some(&idx_pool),
            &bt_arr,
            &r2l_arr,
            &qends_arr,
            &lnb_arr,
            Some(&tm_arr),
            Some(&ltbase_arr),
            Some(&ltlen_arr),
            scale,
            topk,
            Some(PagedQsaTreeExtra {
                extra_index_keys: &eik_arr,
                extra_kv_slots: &eks_arr,
                row_extra_ids: &reid_arr,
                row_extra_cnt: &rcnt_arr,
                tail_mask: &tlm_arr,
            }),
        )
        .unwrap()
        .expect("2x16 sparse+extra tree paged QSA must be admitted");

        let mut row_off = 0i64;
        for (l, (spec, sex)) in lanes.iter().zip(solo_extras.iter()).enumerate() {
            let t = spec.tree_len as i64;
            let q_solo = q_all.slice_axis(2, row_off, row_off + t).unwrap();
            let iq_solo = iq_all.slice_axis(2, row_off, row_off + t).unwrap();
            let bt_solo = MxArray::from_int32(&spec.pages, &[1, spec.pages.len() as i64]).unwrap();
            let r2l_solo = MxArray::zeros(&[t], Some(DType::Int32)).unwrap();
            let qends_solo = MxArray::from_int32(
                &vec![(spec.base + spec.tree_len) as i32; spec.tree_len],
                &[t],
            )
            .unwrap();
            let lnb_solo = MxArray::from_int32(&[(spec.base / 4) as i32], &[1]).unwrap();
            let tm_solo = MxArray::from_uint32(&make_tree_masks(&spec.parents), &[t]).unwrap();
            let ltbase_solo = MxArray::from_int32(&[spec.base as i32], &[1]).unwrap();
            let ltlen_solo = MxArray::from_int32(&[spec.tree_len as i32], &[1]).unwrap();

            let (eik_s, eks_s, reid_s, rcnt_s, tlm_s) = if sex.num_extra > 0 {
                (
                    Some(bf16_array(
                        &sex.eik_vals,
                        &[sex.num_extra as i64, ID as i64],
                    )),
                    Some(MxArray::from_int32(&sex.eks, &[sex.num_extra as i64, 4]).unwrap()),
                    Some(MxArray::from_int32(&sex.reid, &[t, 4]).unwrap()),
                    Some(MxArray::from_int32(&sex.rcnt, &[t]).unwrap()),
                    Some(MxArray::from_uint32(&sex.tlm, &[t]).unwrap()),
                )
            } else {
                (None, None, None, None, None)
            };
            let solo_extra = match (&eik_s, &eks_s, &reid_s, &rcnt_s, &tlm_s) {
                (Some(a), Some(b), Some(c), Some(d), Some(e)) => Some(PagedQsaTreeExtra {
                    extra_index_keys: a,
                    extra_kv_slots: b,
                    row_extra_ids: c,
                    row_extra_cnt: d,
                    tail_mask: e,
                }),
                _ => None,
            };

            let ref_solo = paged_qsa_attention_batch_lanes_tree_cuda(
                &q_solo,
                Some(&iq_solo),
                None,
                &k_pool,
                &v_pool,
                None,
                None,
                Some(&idx_pool),
                &bt_solo,
                &r2l_solo,
                &qends_solo,
                &lnb_solo,
                Some(&tm_solo),
                Some(&ltbase_solo),
                Some(&ltlen_solo),
                scale,
                topk,
                solo_extra,
            )
            .unwrap()
            .expect("solo sparse tree paged QSA must be admitted");

            let got_lane = got_batch.slice_axis(2, row_off, row_off + t).unwrap();
            assert_close(
                &format!("2x16 dual_sparse={dual_sparse} lane {l}"),
                &read_bf16_f32(&got_lane),
                &read_bf16_f32(&ref_solo),
                1e-2,
                1e-2,
            );
            row_off += t;
        }
    }
}

// =========================================================================
// 19. Round 4 Bottleneck #2: Batched Multi-Lane GDN Tree 0-ULP Parity
// =========================================================================
fn build_conv_taps_for_tree(parent: &[i32]) -> Vec<i32> {
    let step_back = |idx: i32| -> i32 {
        if idx >= 0 {
            parent[idx as usize]
        } else {
            idx - 1
        }
    };
    let mut flat = Vec::with_capacity(parent.len() * 4);
    for i in 0..parent.len() {
        let t3 = i as i32;
        let t2 = step_back(t3);
        let t1 = step_back(t2);
        let t0 = step_back(t1);
        flat.extend_from_slice(&[t0, t1, t2, t3]);
    }
    flat
}

#[test]
fn qwen4_gdn_tree_batch_lanes_cuda_zero_ulp_parity() {
    if !cuda_available() {
        return;
    }
    const D: usize = 128;
    const EPS: f64 = 1e-6;
    let mut rng = Rng::new(0x7E3E_B47C);

    struct LaneCfg {
        parents: Vec<i32>,
        prev_keep: usize,
        /// `None` => contiguous `0..prev_keep`, `Some(idx)` => non-contiguous local indices.
        prev_local_idx: Option<Vec<i32>>,
        /// If `Some(off)`, lane shares a single `[16, ...]` wave-shared prior tape at `off`.
        shared_prev_off: Option<usize>,
    }

    let cases: Vec<(&str, usize, usize, bool, bool, bool, bool, Vec<LaneCfg>)> = vec![
        (
            "L1_f32_sigmoid_tiled",
            16,
            48,
            true,
            true,
            false,
            false,
            vec![LaneCfg {
                parents: vec![-1, 0, 1, 0, 3, 4, 1, 6],
                prev_keep: 3,
                prev_local_idx: Some(vec![0, 2, 5]),
                shared_prev_off: None,
            }],
        ),
        (
            "L4_hetero_bf16_shared_prev_tiled",
            16,
            48,
            true,
            true,
            true,
            true,
            vec![
                // Lane 0: prev_keep == 0 (inactive read-only state alias)
                LaneCfg {
                    parents: vec![-1, 0, 1, 0, 3],
                    prev_keep: 0,
                    prev_local_idx: None,
                    shared_prev_off: None,
                },
                // Lane 1: contiguous prefix prev_keep == 3
                LaneCfg {
                    parents: vec![-1, 0, 1, 2, 0, 4, 5, 1, 7],
                    prev_keep: 3,
                    prev_local_idx: None,
                    shared_prev_off: None,
                },
                // Lane 2: non-contiguous from wave-shared prior tape at offset 0
                LaneCfg {
                    parents: vec![-1],
                    prev_keep: 4,
                    prev_local_idx: Some(vec![0, 1, 3, 6]),
                    shared_prev_off: Some(0),
                },
                // Lane 3: non-contiguous from SAME wave-shared prior tape at offset 8
                LaneCfg {
                    parents: vec![-1, 0, 0, 1, 2, 3, 4],
                    prev_keep: 2,
                    prev_local_idx: Some(vec![0, 5]),
                    shared_prev_off: Some(8),
                },
            ],
        ),
        (
            "L2_hv32_silu_nontiled",
            16,
            32,
            false,
            false,
            true,
            false,
            vec![
                LaneCfg {
                    parents: vec![-1, 0, 1, 2, 3, 4],
                    prev_keep: 2,
                    prev_local_idx: Some(vec![0, 3]),
                    shared_prev_off: None,
                },
                LaneCfg {
                    parents: vec![-1, 0, 1, 0, 3],
                    prev_keep: 0,
                    prev_local_idx: None,
                    shared_prev_off: None,
                },
            ],
        ),
    ];

    for (tag, hk, hv, tiled_heads, sigmoid_gate, ab_bf16, norm_bf16, lane_cfgs) in cases {
        let num_lanes = lane_cfgs.len();
        let w = (2 * hk + hv) * D;
        let z_dim = hv * D;
        let t_tot: usize = lane_cfgs.iter().map(|c| c.parents.len()).sum();

        let qkv_v: Vec<f32> = (0..t_tot * w)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let z_v: Vec<f32> = (0..t_tot * z_dim)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let a_v: Vec<f32> = (0..t_tot * hv)
            .map(|_| {
                let v = rng.uniform(-0.5, 0.5);
                if ab_bf16 { f32_round_bf16(v) } else { v }
            })
            .collect();
        let b_v: Vec<f32> = (0..t_tot * hv)
            .map(|_| {
                let v = rng.uniform(-1.2, 1.2);
                if ab_bf16 { f32_round_bf16(v) } else { v }
            })
            .collect();
        let conv_w_v: Vec<f32> = (0..w * 4).map(|_| rng.uniform(-0.3, 0.3)).collect();
        let scale_v: Vec<f32> = (0..hv).map(|_| rng.uniform(-0.8, -0.05)).collect();
        let dt_v: Vec<f32> = (0..hv).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let norm_w_v: Vec<f32> = (0..D)
            .map(|_| {
                let v = rng.uniform(0.5, 1.5);
                if norm_bf16 { f32_round_bf16(v) } else { v }
            })
            .collect();

        let qkv_all = bf16_array(&qkv_v, &[1, t_tot as i64, w as i64]);
        let z_all = bf16_array(&z_v, &[1, t_tot as i64, z_dim as i64]);
        let a_all = if ab_bf16 {
            bf16_array(&a_v, &[1, t_tot as i64, hv as i64])
        } else {
            MxArray::from_float32(&a_v, &[1, t_tot as i64, hv as i64]).unwrap()
        };
        let b_all = if ab_bf16 {
            bf16_array(&b_v, &[1, t_tot as i64, hv as i64])
        } else {
            MxArray::from_float32(&b_v, &[1, t_tot as i64, hv as i64]).unwrap()
        };
        let conv_w = MxArray::from_float32(&conv_w_v, &[w as i64, 4]).unwrap();
        let scale = MxArray::from_float32(&scale_v, &[hv as i64]).unwrap();
        let dt = MxArray::from_float32(&dt_v, &[hv as i64]).unwrap();
        let norm_w = if norm_bf16 {
            bf16_array(&norm_w_v, &[D as i64])
        } else {
            MxArray::from_float32(&norm_w_v, &[D as i64]).unwrap()
        };

        // Shared prior wave tape [16, ...] for lanes with shared_prev_off.is_some()
        let shared_pk_v: Vec<f32> = (0..16 * hk * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.3, 0.3)))
            .collect();
        let shared_pv_v: Vec<f32> = (0..16 * hv * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
            .collect();
        let shared_pg_v: Vec<f32> = (0..16 * hv).map(|_| rng.uniform(0.85, 0.99)).collect();
        let shared_pb_v: Vec<f32> = (0..16 * hv).map(|_| rng.uniform(0.05, 0.95)).collect();
        let shared_pk = bf16_array(&shared_pk_v, &[16, hk as i64, D as i64]);
        let shared_pv = bf16_array(&shared_pv_v, &[16, hv as i64, D as i64]);
        let shared_pg = MxArray::from_float32(&shared_pg_v, &[16, hv as i64]).unwrap();
        let shared_pb = MxArray::from_float32(&shared_pb_v, &[16, hv as i64]).unwrap();

        let mut row_offsets = vec![0i32];
        let mut all_conv_taps = Vec::with_capacity(t_tot * 4);
        let mut all_parents = Vec::with_capacity(t_tot);
        let mut prev_keep_host = vec![0i32; num_lanes];
        let mut prev_indices_host = vec![0i32; num_lanes * 16];
        let mut active_prev_mask = 0u32;

        let mut state_ins = Vec::with_capacity(num_lanes);
        let mut state_in_bits = Vec::with_capacity(num_lanes);
        let mut conv_ins = Vec::with_capacity(num_lanes);
        let mut conv_in_bits = Vec::with_capacity(num_lanes);
        let mut prev_qkvs = Vec::with_capacity(num_lanes);
        let mut prev_ks = Vec::with_capacity(num_lanes);
        let mut prev_vs = Vec::with_capacity(num_lanes);
        let mut prev_gs = Vec::with_capacity(num_lanes);
        let mut prev_bs = Vec::with_capacity(num_lanes);

        let mut cursor = 0i32;
        for (l, cfg) in lane_cfgs.iter().enumerate() {
            cursor += cfg.parents.len() as i32;
            row_offsets.push(cursor);
            all_conv_taps.extend_from_slice(&build_conv_taps_for_tree(&cfg.parents));
            all_parents.extend_from_slice(&cfg.parents);

            let s_v: Vec<f32> = (0..hv * D * D).map(|_| rng.uniform(-0.2, 0.2)).collect();
            let s_arr = MxArray::from_float32(&s_v, &[1, hv as i64, D as i64, D as i64]).unwrap();
            s_arr.eval();
            state_in_bits.push(s_v.iter().map(|v| v.to_bits()).collect::<Vec<u32>>());
            state_ins.push(s_arr);

            let c_v: Vec<f32> = (0..3 * w)
                .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
                .collect();
            let c_arr = bf16_array(&c_v, &[3, w as i64]);
            c_arr.eval();
            conv_in_bits.push(c_arr.to_uint16_native().unwrap());
            conv_ins.push(c_arr);
            prev_qkvs.push(MxArray::zeros(&[1, w as i64], Some(DType::BFloat16)).unwrap());

            if cfg.prev_keep > 0 {
                active_prev_mask |= 1u32 << l;
                prev_keep_host[l] = cfg.prev_keep as i32;
                let base_off = cfg.shared_prev_off.unwrap_or(0) as i32;
                for j in 0..cfg.prev_keep {
                    let local = cfg.prev_local_idx.as_ref().map_or(j as i32, |idx| idx[j]);
                    prev_indices_host[l * 16 + j] = base_off + local;
                }
                if cfg.shared_prev_off.is_some() {
                    prev_ks.push(shared_pk.clone());
                    prev_vs.push(shared_pv.clone());
                    prev_gs.push(shared_pg.clone());
                    prev_bs.push(shared_pb.clone());
                } else {
                    let s_len = 8i64;
                    let pk_v: Vec<f32> = (0..s_len as usize * hk * D)
                        .map(|_| f32_round_bf16(rng.uniform(-0.3, 0.3)))
                        .collect();
                    let pv_v: Vec<f32> = (0..s_len as usize * hv * D)
                        .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
                        .collect();
                    let pg_v: Vec<f32> = (0..s_len as usize * hv)
                        .map(|_| rng.uniform(0.85, 0.99))
                        .collect();
                    let pb_v: Vec<f32> = (0..s_len as usize * hv)
                        .map(|_| rng.uniform(0.05, 0.95))
                        .collect();
                    prev_ks.push(bf16_array(&pk_v, &[1, s_len, hk as i64, D as i64]));
                    prev_vs.push(bf16_array(&pv_v, &[1, s_len, hv as i64, D as i64]));
                    prev_gs.push(MxArray::from_float32(&pg_v, &[1, s_len, hv as i64]).unwrap());
                    prev_bs.push(MxArray::from_float32(&pb_v, &[1, s_len, hv as i64]).unwrap());
                }
            } else {
                prev_ks.push(
                    MxArray::zeros(&[1, hk as i64, D as i64], Some(DType::BFloat16)).unwrap(),
                );
                prev_vs.push(
                    MxArray::zeros(&[1, hv as i64, D as i64], Some(DType::BFloat16)).unwrap(),
                );
                prev_gs.push(MxArray::zeros(&[1, hv as i64], Some(DType::Float32)).unwrap());
                prev_bs.push(MxArray::zeros(&[1, hv as i64], Some(DType::Float32)).unwrap());
            }
        }

        let roff_arr = MxArray::from_int32(&row_offsets, &[(num_lanes + 1) as i64]).unwrap();
        let taps_arr = MxArray::from_int32(&all_conv_taps, &[t_tot as i64, 4]).unwrap();
        let parent_arr = MxArray::from_int32(&all_parents, &[t_tot as i64]).unwrap();
        let pkeep_arr = MxArray::from_int32(&prev_keep_host, &[num_lanes as i64]).unwrap();
        let pidx_arr = MxArray::from_int32(&prev_indices_host, &[num_lanes as i64, 16]).unwrap();

        // Reference: run per-lane `prepare_tree` + `tree_step_deferred_with_gate`
        let mut ref_outs = Vec::with_capacity(num_lanes);
        let mut ref_ks = Vec::with_capacity(num_lanes);
        let mut ref_vs = Vec::with_capacity(num_lanes);
        let mut ref_gs = Vec::with_capacity(num_lanes);
        let mut ref_bs = Vec::with_capacity(num_lanes);
        let mut ref_convs = Vec::with_capacity(num_lanes);
        let mut ref_states = Vec::with_capacity(num_lanes);
        for (l, cfg) in lane_cfgs.iter().enumerate() {
            let lo = row_offsets[l] as i64;
            let hi = row_offsets[l + 1] as i64;
            let r_l = (hi - lo) as usize;
            let qkv_l = qkv_all.slice_axis(1, lo, hi).unwrap();
            let a_l = a_all.slice_axis(1, lo, hi).unwrap();
            let b_l = b_all.slice_axis(1, lo, hi).unwrap();
            let z_l = z_all.slice_axis(1, lo, hi).unwrap();
            let taps_l =
                MxArray::from_int32(&build_conv_taps_for_tree(&cfg.parents), &[r_l as i64, 4])
                    .unwrap();
            let par_l = MxArray::from_int32(&cfg.parents, &[r_l as i64]).unwrap();
            let [ql, kl, vl, gl, bl, next_conv] = gdn_hooks::prepare_tree(
                &qkv_l,
                &a_l,
                &b_l,
                &conv_w,
                &conv_ins[l],
                &scale,
                &dt,
                &taps_l,
                false,
                false,
            )
            .unwrap()
            .expect("prepare_tree admitted");

            let (pk4, pv4, pg3, pb3, pidx_opt) = if cfg.prev_keep > 0 {
                let (k4, v4, g3, b3) = if let Some(off) = cfg.shared_prev_off {
                    (
                        prev_ks[l]
                            .slice_axis(0, off as i64, off as i64 + 8)
                            .unwrap()
                            .expand_dims(0)
                            .unwrap(),
                        prev_vs[l]
                            .slice_axis(0, off as i64, off as i64 + 8)
                            .unwrap()
                            .expand_dims(0)
                            .unwrap(),
                        prev_gs[l]
                            .slice_axis(0, off as i64, off as i64 + 8)
                            .unwrap()
                            .expand_dims(0)
                            .unwrap(),
                        prev_bs[l]
                            .slice_axis(0, off as i64, off as i64 + 8)
                            .unwrap()
                            .expand_dims(0)
                            .unwrap(),
                    )
                } else {
                    (
                        prev_ks[l].clone(),
                        prev_vs[l].clone(),
                        prev_gs[l].clone(),
                        prev_bs[l].clone(),
                    )
                };
                let idx_arr = cfg
                    .prev_local_idx
                    .as_ref()
                    .map(|v| MxArray::from_int32(v, &[v.len() as i64]).unwrap());
                (Some(k4), Some(v4), Some(g3), Some(b3), idx_arr)
            } else {
                (None, None, None, None, None)
            };
            let pending = if cfg.prev_keep > 0 {
                Some((
                    pk4.as_ref().unwrap(),
                    pv4.as_ref().unwrap(),
                    pg3.as_ref().unwrap(),
                    pb3.as_ref().unwrap(),
                    cfg.prev_keep as i32,
                    pidx_opt.as_ref(),
                ))
            } else {
                None
            };
            let (out_l, state_l) = gdn_hooks::tree_step_deferred_with_gate(
                &ql,
                &kl,
                &vl,
                &gl,
                &bl,
                &state_ins[l],
                pending,
                &par_l,
                &z_l,
                &norm_w,
                EPS as f32,
                tiled_heads,
                sigmoid_gate,
            )
            .unwrap()
            .expect("tree_step_deferred_with_gate admitted");
            ref_outs.push(out_l);
            ref_ks.push(kl);
            ref_vs.push(vl);
            ref_gs.push(gl);
            ref_bs.push(bl);
            ref_convs.push(next_conv);
            ref_states.push(state_l);
        }

        // Run batched kernel with `inplace_state_mask = 0` (cloned/shared
        // snapshot preservation check: active lanes MUST allocate fresh
        // `state_outs[l]` and leave `state_ins[l]` bit-for-bit untouched!).
        let state_in_ptrs: Vec<*const std::ffi::c_void> =
            state_ins.iter().map(MxArray::storage_ptr).collect();
        let conv_in_ptrs: Vec<*const std::ffi::c_void> =
            conv_ins.iter().map(MxArray::storage_ptr).collect();
        for (l, &p) in state_in_ptrs.iter().enumerate() {
            assert!(!p.is_null(), "{tag} lane {l}: evaluated state_in ptr null");
        }
        let s_refs: Vec<&MxArray> = state_ins.iter().collect();
        let c_refs: Vec<&MxArray> = conv_ins.iter().collect();
        let pqkv_refs: Vec<&MxArray> = prev_qkvs.iter().collect();
        let pk_refs: Vec<&MxArray> = prev_ks.iter().collect();
        let pv_refs: Vec<&MxArray> = prev_vs.iter().collect();
        let pg_refs: Vec<&MxArray> = prev_gs.iter().collect();
        let pb_refs: Vec<&MxArray> = prev_bs.iter().collect();
        let got = gdn_tree_batch_lanes_cuda(
            &qkv_all,
            &z_all,
            &a_all,
            &b_all,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &roff_arr,
            &taps_arr,
            &parent_arr,
            &pkeep_arr,
            &pidx_arr,
            &s_refs,
            &c_refs,
            &pqkv_refs,
            &pk_refs,
            &pv_refs,
            &pg_refs,
            &pb_refs,
            active_prev_mask,
            0,
            0,
            EPS,
            tiled_heads,
            sigmoid_gate,
        )
        .unwrap()
        .expect("gdn_tree_batch_lanes_cuda admitted");

        let got_out_bits = got.out.to_uint16_native().unwrap();
        let got_k_bits = got.k_tape.to_uint16_native().unwrap();
        let got_v_bits = got.v_tape.to_uint16_native().unwrap();
        let got_g_f32 = got.g_tape.to_float32().unwrap();
        let got_b_f32 = got.beta_tape.to_float32().unwrap();

        for l in 0..num_lanes {
            let lo = row_offsets[l] as usize;
            let hi = row_offsets[l + 1] as usize;
            assert_eq!(
                &got_out_bits[lo * z_dim..hi * z_dim],
                &ref_outs[l].to_uint16_native().unwrap()[..],
                "{tag} lane {l}: out 0-ULP mismatch"
            );
            assert_eq!(
                &got_k_bits[lo * hk * D..hi * hk * D],
                &ref_ks[l].to_uint16_native().unwrap()[..],
                "{tag} lane {l}: k_tape 0-ULP mismatch"
            );
            assert_eq!(
                &got_v_bits[lo * hv * D..hi * hv * D],
                &ref_vs[l].to_uint16_native().unwrap()[..],
                "{tag} lane {l}: v_tape 0-ULP mismatch"
            );
            let ref_g_bits: Vec<u32> = ref_gs[l]
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let got_g_bits: Vec<u32> = got_g_f32[lo * hv..hi * hv]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                got_g_bits, ref_g_bits,
                "{tag} lane {l}: g_tape 0-ULP mismatch"
            );

            let ref_b_bits: Vec<u32> = ref_bs[l]
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let got_b_bits: Vec<u32> = got_b_f32[lo * hv..hi * hv]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                got_b_bits, ref_b_bits,
                "{tag} lane {l}: beta_tape 0-ULP mismatch"
            );

            // With `active_prev_conv_mask == 0`, `conv_outs[l]` is a zero-copy
            // read-only alias of `conv_ins[l]` (settled pre-wave conv).
            assert_eq!(
                got.conv_outs[l].to_uint16_native().unwrap(),
                conv_in_bits[l],
                "{tag} lane {l}: conv_out alias 0-ULP mismatch"
            );
            assert_eq!(
                got.conv_outs[l].storage_ptr(),
                conv_in_ptrs[l],
                "{tag} lane {l}: active_prev_conv_mask=0 MUST alias conv_in read-only"
            );
            let _ = &ref_convs[l];
            // Verify `conv_ins[l]` was NOT mutated
            assert_eq!(
                conv_ins[l].to_uint16_native().unwrap(),
                conv_in_bits[l],
                "{tag} lane {l}: conv_in was mutated!"
            );
            // Verify `state_outs[l]` matches reference 0-ULP
            let got_s_bits: Vec<u32> = got.state_outs[l]
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let ref_s_bits: Vec<u32> = ref_states[l]
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                got_s_bits, ref_s_bits,
                "{tag} lane {l}: state_out 0-ULP mismatch"
            );
            let got_s_ptr = got.state_outs[l].storage_ptr();
            assert!(
                !got_s_ptr.is_null(),
                "{tag} lane {l}: got state_out ptr null"
            );
            if (active_prev_mask & (1u32 << l)) != 0 {
                assert_ne!(
                    got_s_ptr, state_in_ptrs[l],
                    "{tag} lane {l}: inplace_state_mask=0 MUST allocate a fresh state_out buffer"
                );
            } else {
                assert_eq!(
                    got_s_ptr, state_in_ptrs[l],
                    "{tag} lane {l}: inactive prev_keep=0 lane MUST alias state_in read-only"
                );
            }
            // Verify cloned `state_ins[l]` was preserved untouched!
            let cur_in_bits: Vec<u32> = state_ins[l]
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                cur_in_bits, state_in_bits[l],
                "{tag} lane {l}: cloned state_in was mutated despite inplace_state_mask=0!"
            );
        }

        // Test in-place donation path (`inplace_state_mask = active_prev_mask`):
        // build uniquely-owned states, record their GPU storage pointers, pass
        // them into `gdn_tree_batch_lanes_cuda`, drop them BEFORE eval, and
        // assert `state_outs[l]` aliases the EXACT same GPU buffer (0 alloc!)
        // while matching `ref_states[l]` at 0-ULP!
        let (owned_ptrs, donated_out) = {
            let owned_states: Vec<MxArray> = state_ins
                .iter()
                .map(|s| {
                    let c = s.deep_copy().unwrap();
                    c.eval();
                    c
                })
                .collect();
            let ptrs: Vec<*const std::ffi::c_void> =
                owned_states.iter().map(MxArray::storage_ptr).collect();
            for (l, &p) in ptrs.iter().enumerate() {
                assert!(!p.is_null(), "{tag} lane {l}: owned_state ptr null");
            }
            let os_refs: Vec<&MxArray> = owned_states.iter().collect();
            let res = gdn_tree_batch_lanes_cuda(
                &qkv_all,
                &z_all,
                &a_all,
                &b_all,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                &roff_arr,
                &taps_arr,
                &parent_arr,
                &pkeep_arr,
                &pidx_arr,
                &os_refs,
                &c_refs,
                &pqkv_refs,
                &pk_refs,
                &pv_refs,
                &pg_refs,
                &pb_refs,
                active_prev_mask,
                0,
                active_prev_mask,
                EPS,
                tiled_heads,
                sigmoid_gate,
            )
            .unwrap()
            .expect("donated gdn_tree_batch_lanes_cuda admitted");
            (ptrs, res)
            // `owned_states` dropped here BEFORE evaluating `donated_out`!
        };
        assert_eq!(
            donated_out.out.to_uint16_native().unwrap(),
            got_out_bits,
            "{tag}: donated out 0-ULP mismatch"
        );
        for l in 0..num_lanes {
            let don_s_bits: Vec<u32> = donated_out.state_outs[l]
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let ref_s_bits: Vec<u32> = ref_states[l]
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                don_s_bits, ref_s_bits,
                "{tag} lane {l}: donated state_out 0-ULP mismatch"
            );
            let don_s_ptr = donated_out.state_outs[l].storage_ptr();
            assert_eq!(
                don_s_ptr, owned_ptrs[l],
                "{tag} lane {l}: inplace_state_mask bit=1 MUST reuse exact GPU buffer (zero alloc!)"
            );
        }

        // Mixed mask check: when >= 2 active lanes exist, allow in-place on the
        // lowest active lane only and verify the other active lanes preserve
        // their cloned snapshot untouched with distinct buffers!
        if active_prev_mask.count_ones() >= 2 {
            let mixed_mask = 1u32 << active_prev_mask.trailing_zeros();
            let mut mixed_owned: Vec<MxArray> = state_ins
                .iter()
                .map(|s| {
                    let c = s.deep_copy().unwrap();
                    c.eval();
                    c
                })
                .collect();
            let mixed_ptrs: Vec<*const std::ffi::c_void> =
                mixed_owned.iter().map(MxArray::storage_ptr).collect();
            let preserved_snapshots: Vec<Option<MxArray>> = (0..num_lanes)
                .map(|l| {
                    if (active_prev_mask & (1u32 << l)) != 0 && (mixed_mask & (1u32 << l)) == 0 {
                        Some(mixed_owned[l].clone())
                    } else {
                        None
                    }
                })
                .collect();
            let mixed_out = {
                let m_refs: Vec<&MxArray> = mixed_owned.iter().collect();
                let res = gdn_tree_batch_lanes_cuda(
                    &qkv_all,
                    &z_all,
                    &a_all,
                    &b_all,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    &roff_arr,
                    &taps_arr,
                    &parent_arr,
                    &pkeep_arr,
                    &pidx_arr,
                    &m_refs,
                    &c_refs,
                    &pqkv_refs,
                    &pk_refs,
                    &pv_refs,
                    &pg_refs,
                    &pb_refs,
                    active_prev_mask,
                    0,
                    mixed_mask,
                    EPS,
                    tiled_heads,
                    sigmoid_gate,
                )
                .unwrap()
                .expect("mixed-mask gdn_tree_batch_lanes_cuda admitted");
                mixed_owned.clear();
                res
            };
            assert_eq!(
                mixed_out.out.to_uint16_native().unwrap(),
                got_out_bits,
                "{tag}: mixed-mask out 0-ULP mismatch"
            );
            for l in 0..num_lanes {
                let mix_s_bits: Vec<u32> = mixed_out.state_outs[l]
                    .to_float32()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let ref_s_bits: Vec<u32> = ref_states[l]
                    .to_float32()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(
                    mix_s_bits, ref_s_bits,
                    "{tag} lane {l}: mixed-mask state_out 0-ULP mismatch"
                );
                let mix_ptr = mixed_out.state_outs[l].storage_ptr();
                if (active_prev_mask & (1u32 << l)) == 0 || (mixed_mask & (1u32 << l)) != 0 {
                    assert_eq!(
                        mix_ptr, mixed_ptrs[l],
                        "{tag} lane {l}: mixed-mask bit=1 or inactive MUST alias GPU buffer"
                    );
                } else {
                    assert_ne!(
                        mix_ptr, mixed_ptrs[l],
                        "{tag} lane {l}: mixed-mask bit=0 MUST allocate fresh buffer"
                    );
                    let snap_bits: Vec<u32> = preserved_snapshots[l]
                        .as_ref()
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    assert_eq!(
                        snap_bits, state_in_bits[l],
                        "{tag} lane {l}: mixed-mask bit=0 snapshot was mutated!"
                    );
                }
            }
        }
    }
}

// =========================================================================
// 20. Round 4 Bottleneck #2: Batched QSA Extra-Index Compress-Gather Parity
//     + Dummy E=1 Fixed-Topology Parity
// =========================================================================
#[test]
fn qwen4_index_kpool_compress_gather_cuda_zero_ulp_parity() {
    if !cuda_available() {
        return;
    }
    const D: usize = 128;
    const ROPE_DIMS: usize = 64;
    const ROPE_BASE: f32 = 1_000_000.0;
    const EPS: f32 = 1e-6;
    let mut rng = Rng::new(0xC049_E551);

    let t_tot = 32usize;
    let ik_v: Vec<f32> = (0..t_tot * D)
        .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
        .collect();
    let ik_all = bf16_array(&ik_v, &[t_tot as i64, D as i64]);

    let tail_rows_owned: Vec<MxArray> = (0..12)
        .map(|slot| {
            let tv: Vec<f32> = (0..D)
                .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
                .collect();
            if slot % 2 == 0 {
                bf16_array(&tv, &[1, D as i64])
            } else {
                bf16_array(&tv, &[D as i64])
            }
        })
        .collect();
    let tail_refs: Vec<&MxArray> = tail_rows_owned.iter().collect();

    let w_f32_v: Vec<f32> = (0..D).map(|_| rng.uniform(0.5, 1.5)).collect();
    let w_bf_v: Vec<f32> = w_f32_v.iter().copied().map(f32_round_bf16).collect();
    let w_f32 = MxArray::from_float32(&w_f32_v, &[D as i64]).unwrap();
    let w_bf = bf16_array(&w_bf_v, &[D as i64]);

    let inv_freq_v: Vec<f32> = (0..ROPE_DIMS / 2)
        .map(|i| {
            let exp = (2 * i) as f32 / ROPE_DIMS as f32;
            (1.0 / ROPE_BASE.powf(exp)) * 0.75
        })
        .collect();
    let inv_freq = MxArray::from_float32(&inv_freq_v, &[(ROPE_DIMS / 2) as i64]).unwrap();

    for &(e_blocks, use_yarn, w_is_f32, w_off) in &[
        (1usize, false, true, 0.0f32),
        (7, false, false, 1.0),
        (32, false, true, 0.0),
        (16, true, true, 0.0),
        (32, true, false, 1.0),
    ] {
        let mut src_indices = Vec::with_capacity(e_blocks * 4);
        let mut block_positions = Vec::with_capacity(e_blocks);
        for b in 0..e_blocks {
            // Non-monotonic and duplicate positions across 4 lanes
            let pos = match b % 5 {
                0 => 2048 + (b as i32) * 4,
                1 => 2048 + (b as i32) * 4, // duplicate pos across sibling branches!
                2 => 4096 - (b as i32) * 4, // decreasing pos
                3 => 2052,                  // repeated fixed pos
                _ => 8192 + (b as i32) * 8,
            };
            block_positions.push(pos);
            for k in 0..4 {
                if (b + k) % 3 == 0 {
                    // Use committed tail slots -1..-12 across all 12 slots!
                    let slot = (b * 3 + k) % 12;
                    src_indices.push(-(slot as i32 + 1));
                } else {
                    let row = (b * 5 + k * 7) % t_tot;
                    src_indices.push(row as i32);
                }
            }
        }
        let src_arr = MxArray::from_int32(&src_indices, &[e_blocks as i64, 4]).unwrap();
        let pos_arr = MxArray::from_int32(&block_positions, &[e_blocks as i64]).unwrap();
        let norm_w = if w_is_f32 { &w_f32 } else { &w_bf };
        let (inv_opt, mscale) = if use_yarn {
            (Some(&inv_freq), 1.125f32)
        } else {
            (None, 1.0f32)
        };

        let got = index_kpool_compress_gather_cuda(
            &ik_all, &tail_refs, &src_arr, &pos_arr, norm_w, inv_opt, ROPE_DIMS, ROPE_BASE, mscale,
            EPS, w_off,
        )
        .unwrap()
        .expect("index_kpool_compress_gather_cuda admitted");
        let got_bits = got.to_uint16_native().unwrap();

        // Compare EVERY block 0-ULP bit-for-bit against per-block `index_kpool_compress_cuda`!
        for b in 0..e_blocks {
            let mut parts = Vec::with_capacity(4);
            for k in 0..4 {
                let s = src_indices[b * 4 + k];
                if s >= 0 {
                    parts.push(ik_all.slice_axis(0, s as i64, s as i64 + 1).unwrap());
                } else {
                    let slot = (-(s + 1)) as usize;
                    parts.push(tail_rows_owned[slot].reshape(&[1, D as i64]).unwrap());
                }
            }
            let raw4 = MxArray::concatenate_many(parts.iter().collect(), Some(0)).unwrap();
            let ref_row = index_kpool_compress_cuda(
                &raw4,
                norm_w,
                inv_opt,
                ROPE_DIMS,
                ROPE_BASE,
                mscale,
                EPS,
                w_off,
                block_positions[b] as usize,
                4,
                None,
                None,
            )
            .unwrap()
            .expect("index_kpool_compress_cuda admitted");
            let ref_bits = ref_row.to_uint16_native().unwrap();
            assert_eq!(
                &got_bits[b * D..(b + 1) * D],
                &ref_bits[..],
                "compress_gather(E={e_blocks}, yarn={use_yarn}, f32w={w_is_f32}) block {b} 0-ULP mismatch"
            );
        }
    }

    // Verify dummy E=1 (`row_extra_cnt == 0`, `tail_mask == tree_mask`) produces
    // 0-ULP bit-exact output vs `tree_extra = None` in `paged_qsa_attention_batch_lanes_tree_cuda`!
    {
        const HQ: usize = 16;
        const HKV: usize = 2;
        const HD: usize = 256;
        const PAGE_SIZE: usize = 32;
        const TOPK: usize = 4; // 16 tokens -> base=20 is sparse with E=0 for a 2-node tree!
        let num_pages = 4usize;
        let base = 20usize;
        let t_l = 2usize;
        let parents = [-1i32, 0];
        let tmasks = [0b01u32, 0b11u32];

        let k_pool_v: Vec<f32> = (0..num_pages * HKV * PAGE_SIZE * HD)
            .map(|_| f32_round_bf16(rng.uniform(-0.3, 0.3)))
            .collect();
        let v_pool_v: Vec<f32> = (0..num_pages * HKV * PAGE_SIZE * HD)
            .map(|_| f32_round_bf16(rng.uniform(-0.3, 0.3)))
            .collect();
        let idx_pool_v: Vec<f32> = (0..num_pages * 8 * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.3, 0.3)))
            .collect();
        let q_v: Vec<f32> = (0..HQ * t_l * HD)
            .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
            .collect();
        let iq_v: Vec<f32> = (0..4 * t_l * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
            .collect();

        let k_pool = bf16_array(
            &k_pool_v,
            &[num_pages as i64, HKV as i64, PAGE_SIZE as i64, HD as i64],
        );
        let v_pool = bf16_array(
            &v_pool_v,
            &[num_pages as i64, HKV as i64, PAGE_SIZE as i64, HD as i64],
        );
        let idx_pool = bf16_array(&idx_pool_v, &[num_pages as i64, 8, D as i64]);
        let q = bf16_array(&q_v, &[1, HQ as i64, t_l as i64, HD as i64]);
        let iq = bf16_array(&iq_v, &[1, 4, t_l as i64, D as i64]);

        let bt = MxArray::from_int32(&[0, 1], &[1, 2]).unwrap();
        let r2l = MxArray::zeros(&[t_l as i64], Some(DType::Int32)).unwrap();
        let qends = MxArray::from_int32(&[(base + t_l) as i32; 2], &[t_l as i64]).unwrap();
        let lane_nb = MxArray::from_int32(&[(base / 4) as i32], &[1]).unwrap();
        let tm = MxArray::from_uint32(&tmasks, &[t_l as i64]).unwrap();
        let ltbase = MxArray::from_int32(&[base as i32], &[1]).unwrap();
        let ltlen = MxArray::from_int32(&[t_l as i64 as i32], &[1]).unwrap();
        let scale = (HD as f32).powf(-0.5);
        let _ = parents;

        let ref_none = paged_qsa_attention_batch_lanes_tree_cuda(
            &q,
            Some(&iq),
            None,
            &k_pool,
            &v_pool,
            None,
            None,
            Some(&idx_pool),
            &bt,
            &r2l,
            &qends,
            &lane_nb,
            Some(&tm),
            Some(&ltbase),
            Some(&ltlen),
            scale,
            TOPK,
            None,
        )
        .unwrap()
        .expect("tree_extra=None admitted");

        let dummy_src = MxArray::from_int32(&[0, 0, 0, 0], &[1, 4]).unwrap();
        let dummy_pos = MxArray::from_int32(&[0], &[1]).unwrap();
        let dummy_eik = index_kpool_compress_gather_cuda(
            &ik_all,
            &[],
            &dummy_src,
            &dummy_pos,
            &w_f32,
            None,
            ROPE_DIMS,
            ROPE_BASE,
            1.0,
            EPS,
            0.0,
        )
        .unwrap()
        .expect("dummy compress_gather admitted");
        let dummy_eks = MxArray::from_int32(&[-1, -1, -1, -1], &[1, 4]).unwrap();
        let dummy_reid = MxArray::from_int32(&[-1; 8], &[t_l as i64, 4]).unwrap();
        let dummy_rcnt = MxArray::from_int32(&[0; 2], &[t_l as i64]).unwrap();

        let got_dummy = paged_qsa_attention_batch_lanes_tree_cuda(
            &q,
            Some(&iq),
            None,
            &k_pool,
            &v_pool,
            None,
            None,
            Some(&idx_pool),
            &bt,
            &r2l,
            &qends,
            &lane_nb,
            Some(&tm),
            Some(&ltbase),
            Some(&ltlen),
            scale,
            TOPK,
            Some(PagedQsaTreeExtra {
                extra_index_keys: &dummy_eik,
                extra_kv_slots: &dummy_eks,
                row_extra_ids: &dummy_reid,
                row_extra_cnt: &dummy_rcnt,
                tail_mask: &tm,
            }),
        )
        .unwrap()
        .expect("dummy E=1 tree_extra admitted");

        assert_eq!(
            got_dummy.to_uint16_native().unwrap(),
            ref_none.to_uint16_native().unwrap(),
            "dummy E=1 row_extra_cnt=0 must be 0-ULP identical to tree_extra=None"
        );
    }
}

fn cosine_and_rel_rms(label: &str, got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let mut dot = 0.0f64;
    let mut norm_g = 0.0f64;
    let mut norm_w = 0.0f64;
    let mut diff_sq = 0.0f64;
    for (&g, &w) in got.iter().zip(want) {
        assert!(g.is_finite(), "{label}: non-finite output {g}");
        let gf = g as f64;
        let wf = w as f64;
        dot += gf * wf;
        norm_g += gf * gf;
        norm_w += wf * wf;
        let d = gf - wf;
        diff_sq += d * d;
    }
    let cos = dot / ((norm_g.sqrt() * norm_w.sqrt()).max(1e-12));
    let rel_rms = (diff_sq / norm_w.max(1e-12)).sqrt();
    (cos, rel_rms)
}

#[test]
fn nvfp4_qk_norm_rope_kv_write_and_gather_pages_parity() {
    if !cuda_available() {
        return;
    }
    const NUM_BLOCKS: usize = 4;
    const BLOCK_SIZE: usize = 32;
    const HQ: usize = 8;
    const HKV: usize = 2;
    const D: usize = 256;
    const T: usize = 19;

    let mut rng = Rng::new(0x4E56_4650_0001);
    let q_vals: Vec<f32> = (0..T * HQ * D).map(|_| rng.uniform(-3.0, 3.0)).collect();
    let k_vals: Vec<f32> = (0..T * HKV * D).map(|_| rng.uniform(-3.0, 3.0)).collect();
    let v_vals: Vec<f32> = (0..T * HKV * D).map(|_| rng.uniform(-4.0, 4.0)).collect();
    let qw_vals: Vec<f32> = (0..D).map(|_| rng.uniform(0.5, 1.5)).collect();
    let kw_vals: Vec<f32> = (0..D).map(|_| rng.uniform(0.5, 1.5)).collect();

    let q_in = bf16_array(&q_vals, &[1, T as i64, HQ as i64, D as i64]);
    let k_in = bf16_array(&k_vals, &[1, T as i64, HKV as i64, D as i64]);
    let v_in = bf16_array(&v_vals, &[1, T as i64, HKV as i64, D as i64]);
    let qw_bf16 = bf16_array(&qw_vals, &[D as i64]);
    let kw_bf16 = bf16_array(&kw_vals, &[D as i64]);
    let qw_f32 = MxArray::from_float32(&qw_vals, &[D as i64]).unwrap();
    let kw_f32 = MxArray::from_float32(&kw_vals, &[D as i64]).unwrap();

    // Non-contiguous slots spanning multiple pages.
    let slot_vec: Vec<i32> = (0..T)
        .map(|i| ((i * 5 + 3) % (NUM_BLOCKS * BLOCK_SIZE)) as i32)
        .collect();
    let pos_vec: Vec<i32> = (0..T).map(|i| (i * 11 + 7) as i32).collect();
    let slots = MxArray::from_int32(&slot_vec, &[T as i64]).unwrap();
    let positions = MxArray::from_int32(&pos_vec, &[T as i64]).unwrap();

    for &rope_dims in &[64usize, 128usize] {
        let inv_freq_vals: Vec<f32> = (0..rope_dims / 2)
            .map(|i| 1.0f32 / 1_000_000.0f32.powf((2 * i) as f32 / rope_dims as f32))
            .collect();
        let inv_freq = MxArray::from_float32(&inv_freq_vals, &[(rope_dims / 2) as i64]).unwrap();

        for &has_yarn in &[false, true] {
            for &w_is_f32 in &[false, true] {
                let (qw, kw, w_off) = if w_is_f32 {
                    (&qw_f32, &kw_f32, 1.0f32)
                } else {
                    (&qw_bf16, &kw_bf16, 0.0f32)
                };
                let inv_opt = has_yarn.then_some(&inv_freq);
                let mscale = if has_yarn { 1.15f32 } else { 1.0f32 };

                // BF16 reference pool write + gather.
                let bf16_k_pool = MxArray::zeros(
                    &[NUM_BLOCKS as i64, HKV as i64, BLOCK_SIZE as i64, D as i64],
                    Some(DType::BFloat16),
                )
                .unwrap();
                let bf16_v_pool = MxArray::zeros(
                    &[NUM_BLOCKS as i64, HKV as i64, BLOCK_SIZE as i64, D as i64],
                    Some(DType::BFloat16),
                )
                .unwrap();
                let (q_ref, kp_ref, vp_ref, _, _) = paged_qk_norm_rope_kv_write_cuda(
                    &q_in,
                    &k_in,
                    &v_in,
                    qw,
                    kw,
                    &bf16_k_pool,
                    &bf16_v_pool,
                    None,
                    None,
                    &slots,
                    &positions,
                    inv_opt,
                    1e-6,
                    rope_dims,
                    1_000_000.0,
                    1.0,
                    mscale,
                    D,
                    w_off,
                    None,
                    None,
                )
                .unwrap()
                .expect("BF16 paged_qk_norm_rope_kv_write_cuda admitted");
                let (k_ref, v_ref) =
                    gather_pages_cuda(&kp_ref, &vp_ref, None, None, &slots, HKV, D, BLOCK_SIZE)
                        .unwrap()
                        .expect("BF16 gather_pages_cuda admitted");

                // NVFP4 pool write + gather.
                let nv_k_pool = MxArray::zeros(
                    &[
                        NUM_BLOCKS as i64,
                        HKV as i64,
                        BLOCK_SIZE as i64,
                        (D / 2) as i64,
                    ],
                    Some(DType::Uint8),
                )
                .unwrap();
                let nv_v_pool = MxArray::zeros(
                    &[
                        NUM_BLOCKS as i64,
                        HKV as i64,
                        BLOCK_SIZE as i64,
                        (D / 2) as i64,
                    ],
                    Some(DType::Uint8),
                )
                .unwrap();
                let nv_k_scales = MxArray::zeros(
                    &[
                        NUM_BLOCKS as i64,
                        HKV as i64,
                        BLOCK_SIZE as i64,
                        (D / 16) as i64,
                    ],
                    Some(DType::Uint8),
                )
                .unwrap();
                let nv_v_scales = MxArray::zeros(
                    &[
                        NUM_BLOCKS as i64,
                        HKV as i64,
                        BLOCK_SIZE as i64,
                        (D / 16) as i64,
                    ],
                    Some(DType::Uint8),
                )
                .unwrap();

                let (q_nv, kp_nv, vp_nv, ks_nv, vs_nv) = paged_qk_norm_rope_kv_write_cuda(
                    &q_in,
                    &k_in,
                    &v_in,
                    qw,
                    kw,
                    &nv_k_pool,
                    &nv_v_pool,
                    Some(&nv_k_scales),
                    Some(&nv_v_scales),
                    &slots,
                    &positions,
                    inv_opt,
                    1e-6,
                    rope_dims,
                    1_000_000.0,
                    1.0,
                    mscale,
                    D,
                    w_off,
                    None,
                    None,
                )
                .unwrap()
                .expect("NVFP4 paged_qk_norm_rope_kv_write_cuda admitted");
                let ks_nv = ks_nv.expect("NVFP4 must return k_scales");
                let vs_nv = vs_nv.expect("NVFP4 must return v_scales");

                // Q output must be 0-ULP identical to BF16 reference.
                assert_eq!(
                    q_nv.to_uint16_native().unwrap(),
                    q_ref.to_uint16_native().unwrap(),
                    "Q mismatch for rope_dims={rope_dims} yarn={has_yarn} w_f32={w_is_f32}"
                );

                // Scale bytes must never contain 0x7F (NaN) or >= 0x80.
                ks_nv.eval();
                vs_nv.eval();
                assert!(
                    ks_nv.to_uint8().unwrap().iter().all(|&b| b <= 0x7E),
                    "NVFP4 k_scales emitted invalid UE4M3 byte > 0x7E"
                );
                assert!(
                    vs_nv.to_uint8().unwrap().iter().all(|&b| b <= 0x7E),
                    "NVFP4 v_scales emitted invalid UE4M3 byte > 0x7E"
                );

                let (k_nv, v_nv) = gather_pages_cuda(
                    &kp_nv,
                    &vp_nv,
                    Some(&ks_nv),
                    Some(&vs_nv),
                    &slots,
                    HKV,
                    D,
                    BLOCK_SIZE,
                )
                .unwrap()
                .expect("NVFP4 gather_pages_cuda admitted");

                let tag = format!("rope_dims={rope_dims} yarn={has_yarn} w_f32={w_is_f32}");
                let (k_cos, k_rms) = cosine_and_rel_rms(
                    &format!("K {tag}"),
                    &read_bf16_f32(&k_nv),
                    &read_bf16_f32(&k_ref),
                );
                let (v_cos, v_rms) = cosine_and_rel_rms(
                    &format!("V {tag}"),
                    &read_bf16_f32(&v_nv),
                    &read_bf16_f32(&v_ref),
                );
                assert!(
                    k_cos > 0.996 && k_rms < 0.12,
                    "K parity failed ({tag}): cos={k_cos:.6}, rel_rms={k_rms:.6}"
                );
                assert!(
                    v_cos > 0.996 && v_rms < 0.12,
                    "V parity failed ({tag}): cos={v_cos:.6}, rel_rms={v_rms:.6}"
                );
            }
        }
    }
}

#[test]
fn nvfp4_paged_kv_write_and_gather_roundtrip() {
    if !cuda_available() {
        return;
    }
    use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
    use mlx_paged_attn::metal::MetalDtype;
    use mlx_paged_attn::{BlockAllocator, LayerKVPool, PageLayout, PagedAttentionConfig};
    use std::sync::{Arc, Mutex};

    const NUM_BLOCKS: u32 = 4;
    const BLOCK_SIZE: u32 = 32;
    const HKV: usize = 2;
    const D: usize = 256;
    const T_PAGED: usize = 40;
    const T_FRESH: usize = 8;

    let cfg = PagedAttentionConfig {
        block_size: BLOCK_SIZE,
        num_kv_heads: HKV as u32,
        head_size: D as u32,
        num_layers: 1,
        gpu_memory_mb: 256,
        max_seq_len: Some(128),
        max_batch_size: Some(1),
    };
    let layout = PageLayout {
        values_token_major: true,
        keys_token_major: false,
        index_rows: 8,
        index_dimension: 128,
    };
    let pool = Arc::new(
        LayerKVPool::new_with_index_dtype(
            cfg,
            NUM_BLOCKS,
            NUM_BLOCKS,
            MetalDtype::Nvfp4,
            layout,
            MetalDtype::Fp8E4M3,
        )
        .unwrap(),
    );
    let allocator = Arc::new(Mutex::new(BlockAllocator::new(
        NUM_BLOCKS, NUM_BLOCKS, BLOCK_SIZE,
    )));
    let mut adapter = PagedKVCacheAdapter::new(allocator, Arc::clone(&pool), BLOCK_SIZE).unwrap();
    adapter.begin_request(1).unwrap();
    adapter.allocate_suffix_blocks(T_PAGED as u32).unwrap();
    let token_ids: Vec<u32> = (0..T_PAGED as u32).collect();
    adapter.record_tokens(&token_ids).unwrap();

    let (_, _, _, _, kv_mode) = adapter.native_fused_write_pool_arrays(0).unwrap();
    assert_eq!(kv_mode, 5, "NVFP4 VT pool must report kv_mode == 5");
    let (_, _, _, _, commit_mode) = adapter.native_path_commit_pool_arrays(0).unwrap();
    assert_eq!(
        commit_mode, 5,
        "NVFP4 VT path commit must report kv_mode == 5"
    );

    let mut rng = Rng::new(0x4E56_4650_0002);
    // Adapter `update_keys_values_native` expects `[T, Hkv, D]`.
    let k_vals: Vec<f32> = (0..T_PAGED * HKV * D)
        .map(|_| rng.uniform(-3.5, 3.5))
        .collect();
    let v_vals: Vec<f32> = (0..T_PAGED * HKV * D)
        .map(|_| rng.uniform(-3.5, 3.5))
        .collect();
    let k_in = bf16_array(&k_vals, &[T_PAGED as i64, HKV as i64, D as i64]);
    let v_in = bf16_array(&v_vals, &[T_PAGED as i64, HKV as i64, D as i64]);
    adapter
        .update_keys_values_native(0, &k_in, &v_in, 0)
        .unwrap();
    adapter.eval_pending_pool_writes().unwrap();

    let k_pool = adapter.key_pool_array(0).unwrap();
    let v_pool = adapter.value_pool_array(0).unwrap();
    let (k_scale, v_scale) = adapter.scale_pool_arrays(0).unwrap();
    assert_eq!(k_pool.dtype().unwrap(), DType::Uint8);
    assert_eq!(k_scale.dtype().unwrap(), DType::Uint8);

    let block_table_vec = adapter.block_table().unwrap().block_ids();
    let slot_vec: Vec<i32> = (0..T_PAGED)
        .map(|tok| {
            let b = block_table_vec[tok / BLOCK_SIZE as usize] as i32;
            b * BLOCK_SIZE as i32 + (tok % BLOCK_SIZE as usize) as i32
        })
        .collect();
    let slots = MxArray::from_int32(&slot_vec, &[T_PAGED as i64]).unwrap();

    let (k_got, v_got) = gather_pages_cuda(
        &k_pool,
        &v_pool,
        Some(&k_scale),
        Some(&v_scale),
        &slots,
        HKV,
        D,
        BLOCK_SIZE as usize,
    )
    .unwrap()
    .expect("NVFP4 gather_pages_cuda admitted");

    // Transpose `[T, Hkv, D]` -> `[1, Hkv, T, D]` to match `gather_pages_cuda`.
    let k_ref_arr = k_in
        .transpose(Some(&[1, 0, 2]))
        .unwrap()
        .reshape(&[1, HKV as i64, T_PAGED as i64, D as i64])
        .unwrap();
    let v_ref_arr = v_in
        .transpose(Some(&[1, 0, 2]))
        .unwrap()
        .reshape(&[1, HKV as i64, T_PAGED as i64, D as i64])
        .unwrap();
    let (k_cos, k_rms) = cosine_and_rel_rms(
        "PagedKVWrite NVFP4 K",
        &read_bf16_f32(&k_got),
        &read_bf16_f32(&k_ref_arr),
    );
    let (v_cos, v_rms) = cosine_and_rel_rms(
        "PagedKVWrite NVFP4 V",
        &read_bf16_f32(&v_got),
        &read_bf16_f32(&v_ref_arr),
    );
    assert!(
        k_cos > 0.996 && k_rms < 0.12,
        "K cos={k_cos:.6} rms={k_rms:.6}"
    );
    assert!(
        v_cos > 0.996 && v_rms < 0.12,
        "V cos={v_cos:.6} rms={v_rms:.6}"
    );

    // Also test `gather_window_cuda` mixing paged NVFP4 tokens, fresh BF16 tokens, and OOB tokens.
    let fresh_k_vals: Vec<f32> = (0..HKV * T_FRESH * D)
        .map(|_| rng.uniform(-2.0, 2.0))
        .collect();
    let fresh_v_vals: Vec<f32> = (0..HKV * T_FRESH * D)
        .map(|_| rng.uniform(-2.0, 2.0))
        .collect();
    let fresh_k = bf16_array(&fresh_k_vals, &[1, HKV as i64, T_FRESH as i64, D as i64]);
    let fresh_v = bf16_array(&fresh_v_vals, &[1, HKV as i64, T_FRESH as i64, D as i64]);
    let bt_i32: Vec<i32> = block_table_vec.iter().map(|&b| b as i32).collect();
    let table = MxArray::from_int32(&bt_i32, &[bt_i32.len() as i64]).unwrap();
    let win_tokens = vec![0i32, 31, 35, T_PAGED as i32, (T_PAGED + 5) as i32, -1, 999];
    let tokens_arr = MxArray::from_int32(&win_tokens, &[win_tokens.len() as i64]).unwrap();

    let (wk, wv) = gather_window_cuda(
        &k_pool,
        &v_pool,
        Some(&k_scale),
        Some(&v_scale),
        &table,
        &tokens_arr,
        &fresh_k,
        &fresh_v,
        T_PAGED,
        BLOCK_SIZE as usize,
    )
    .unwrap()
    .expect("NVFP4 gather_window_cuda admitted");

    let wk_f = read_bf16_f32(&wk);
    let wv_f = read_bf16_f32(&wv);
    let k_got_f = read_bf16_f32(&k_got);
    let v_got_f = read_bf16_f32(&v_got);
    let fk_f = read_bf16_f32(&fresh_k);
    let fv_f = read_bf16_f32(&fresh_v);
    for h in 0..HKV {
        for (wi, &tok) in win_tokens.iter().enumerate() {
            let dst_off = (h * win_tokens.len() + wi) * D;
            let got_k_slice = &wk_f[dst_off..dst_off + D];
            let got_v_slice = &wv_f[dst_off..dst_off + D];
            if tok < 0 || tok >= (T_PAGED + T_FRESH) as i32 {
                assert!(got_k_slice.iter().all(|&x| x == 0.0));
                assert!(got_v_slice.iter().all(|&x| x == 0.0));
            } else if (tok as usize) >= T_PAGED {
                let f_off = (h * T_FRESH + (tok as usize - T_PAGED)) * D;
                assert_eq!(got_k_slice, &fk_f[f_off..f_off + D]);
                assert_eq!(got_v_slice, &fv_f[f_off..f_off + D]);
            } else {
                let p_off = (h * T_PAGED + tok as usize) * D;
                assert_eq!(got_k_slice, &k_got_f[p_off..p_off + D]);
                assert_eq!(got_v_slice, &v_got_f[p_off..p_off + D]);
            }
        }
    }
}

#[test]
fn nvfp4_fp8_index_store_and_dequant_roundtrip() {
    if !cuda_available() {
        return;
    }
    use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
    use mlx_paged_attn::metal::MetalDtype;
    use mlx_paged_attn::{BlockAllocator, LayerKVPool, PageLayout, PagedAttentionConfig};
    use std::sync::{Arc, Mutex};

    const NUM_BLOCKS: u32 = 3;
    const BLOCK_SIZE: u32 = 32;
    const INDEX_ROWS: u32 = 8;
    const INDEX_DIM: usize = 128;
    const N_ROWS: usize = 12;

    let cfg = PagedAttentionConfig {
        block_size: BLOCK_SIZE,
        num_kv_heads: 2,
        head_size: 256,
        num_layers: 1,
        gpu_memory_mb: 256,
        max_seq_len: Some(96),
        max_batch_size: Some(1),
    };
    let layout = PageLayout {
        values_token_major: true,
        keys_token_major: false,
        index_rows: INDEX_ROWS,
        index_dimension: INDEX_DIM as u32,
    };
    let pool = Arc::new(
        LayerKVPool::new_with_index_dtype(
            cfg,
            NUM_BLOCKS,
            NUM_BLOCKS,
            MetalDtype::Nvfp4,
            layout,
            MetalDtype::Fp8E4M3,
        )
        .unwrap(),
    );
    let allocator = Arc::new(Mutex::new(BlockAllocator::new(
        NUM_BLOCKS, NUM_BLOCKS, BLOCK_SIZE,
    )));
    let mut adapter = PagedKVCacheAdapter::new(allocator, Arc::clone(&pool), BLOCK_SIZE).unwrap();
    adapter.begin_request(1).unwrap();
    adapter.allocate_suffix_blocks((N_ROWS * 4) as u32).unwrap();

    // Row 0 checks asymmetric pair ordering & edge clamping; rows 1..12 check random data.
    let mut rng = Rng::new(0x4650_3845_4D33);
    let mut vals: Vec<f32> = (0..N_ROWS * INDEX_DIM)
        .map(|_| rng.uniform(-6.0, 6.0))
        .collect();
    // Asymmetric pairs to catch swapped low/high bytes in cvt.rn.satfinite.e4m3x2.f32!
    vals[0] = 1.0;
    vals[1] = -2.5;
    vals[2] = -0.5;
    vals[3] = 3.25;
    // Edge cases: NaN -> 0.0, +/-500 -> +/-448, +/-inf -> +/-448.
    vals[4] = f32::NAN;
    vals[5] = 500.0;
    vals[6] = -500.0;
    vals[7] = f32::INFINITY;
    vals[8] = f32::NEG_INFINITY;
    vals[9] = 0.0;

    let rows_in = bf16_array(&vals, &[N_ROWS as i64, INDEX_DIM as i64]);
    let written_plane = adapter.store_index_rows(0, &rows_in, 0).unwrap();
    assert_eq!(written_plane.dtype().unwrap(), DType::Uint8);
    written_plane.eval();
    let raw_plane = written_plane.to_uint8().unwrap();
    assert!(
        raw_plane.iter().all(|&b| (b & 0x7F) != 0x7F),
        "FP8 E4M3 index plane must NEVER contain NaN codes 0x7F or 0xFF"
    );

    let dequant = adapter.index_rows(0, N_ROWS as u32).unwrap();
    assert_eq!(dequant.dtype().unwrap(), DType::BFloat16);
    assert_eq!(
        dequant.shape().unwrap().as_ref(),
        &[N_ROWS as i64, INDEX_DIM as i64]
    );
    let got = read_bf16_f32(&dequant);
    assert!(got.iter().all(|v| v.is_finite()), "dequant must be finite");

    // Verify exact asymmetric pair order & clamping on row 0.
    assert_eq!(
        got[0], 1.0,
        "low byte x0 mismatch (possible PTX operand swap)"
    );
    assert_eq!(
        got[1], -2.5,
        "high byte x1 mismatch (possible PTX operand swap)"
    );
    assert_eq!(got[2], -0.5);
    assert_eq!(got[3], 3.25);
    assert_eq!(got[4], 0.0, "NaN must map to 0.0");
    assert_eq!(got[5], 448.0, "+500 must clamp to +448.0");
    assert_eq!(got[6], -448.0, "-500 must clamp to -448.0");
    assert_eq!(got[7], 448.0, "+Inf must clamp to +448.0");
    assert_eq!(got[8], -448.0, "-Inf must clamp to -448.0");
    assert_eq!(got[9], 0.0);

    // Verify cosine > 0.999 on the random rows [1..N_ROWS].
    let ref_all = read_bf16_f32(&rows_in);
    let (cos, rms) = cosine_and_rel_rms(
        "FP8 E4M3 index roundtrip",
        &got[INDEX_DIM..],
        &ref_all[INDEX_DIM..],
    );
    assert!(
        cos > 0.999 && rms < 0.04,
        "FP8 index roundtrip quality failed: cos={cos:.6}, rel_rms={rms:.6}"
    );
}

#[test]
fn nvfp4_paged_kv_compact_rows_overlapping_and_cycles() {
    if !cuda_available() {
        return;
    }
    const NUM_BLOCKS: usize = 2;
    const HKV: usize = 2;
    const BLOCK_SIZE: usize = 32;
    const D_BYTES: usize = 128;
    const S_BYTES: usize = 16;

    let cases: &[(&str, Vec<i32>, Vec<i32>)] = &[
        ("keep1_single_move", vec![5], vec![2]),
        ("keep4_4cycle", vec![0, 1, 2, 3], vec![1, 2, 3, 0]),
        (
            "keep8_overlapping_shift_and_swap",
            vec![10, 11, 12, 13, 20, 21, 31, 32],
            vec![11, 12, 13, 14, 21, 20, 32, 31],
        ),
        (
            "keep16_cross_page_cycles_and_chains",
            vec![0, 1, 2, 3, 4, 5, 6, 7, 30, 31, 32, 33, 40, 41, 42, 43],
            vec![1, 2, 3, 0, 5, 6, 7, 8, 32, 33, 30, 31, 41, 40, 42, 45],
        ),
    ];

    for (label, src_slots, dst_slots) in cases {
        let keep = src_slots.len();
        let mut rng = Rng::new(0xC049_AC70 + keep as u64);
        let k_data_init: Vec<u8> = (0..NUM_BLOCKS * HKV * BLOCK_SIZE * D_BYTES)
            .map(|_| (rng.next_u32() >> 24) as u8)
            .collect();
        let v_data_init: Vec<u8> = (0..NUM_BLOCKS * HKV * BLOCK_SIZE * D_BYTES)
            .map(|_| (rng.next_u32() >> 24) as u8)
            .collect();
        let k_scale_init: Vec<u8> = (0..NUM_BLOCKS * HKV * BLOCK_SIZE * S_BYTES)
            .map(|_| ((rng.next_u32() >> 24) as u8) & 0x7E)
            .collect();
        let v_scale_init: Vec<u8> = (0..NUM_BLOCKS * HKV * BLOCK_SIZE * S_BYTES)
            .map(|_| ((rng.next_u32() >> 24) as u8) & 0x7E)
            .collect();

        // CPU simultaneous-semantics reference for all 4 planes.
        let mut k_data_ref = k_data_init.clone();
        let mut v_data_ref = v_data_init.clone();
        let mut k_scale_ref = k_scale_init.clone();
        let mut v_scale_ref = v_scale_init.clone();
        for h in 0..HKV {
            for r in 0..keep {
                let s = src_slots[r] as usize;
                let d = dst_slots[r] as usize;
                let s_row = ((s / BLOCK_SIZE) * HKV + h) * BLOCK_SIZE + (s % BLOCK_SIZE);
                let d_row = ((d / BLOCK_SIZE) * HKV + h) * BLOCK_SIZE + (d % BLOCK_SIZE);
                k_data_ref[d_row * D_BYTES..(d_row + 1) * D_BYTES]
                    .copy_from_slice(&k_data_init[s_row * D_BYTES..(s_row + 1) * D_BYTES]);
                v_data_ref[d_row * D_BYTES..(d_row + 1) * D_BYTES]
                    .copy_from_slice(&v_data_init[s_row * D_BYTES..(s_row + 1) * D_BYTES]);
                k_scale_ref[d_row * S_BYTES..(d_row + 1) * S_BYTES]
                    .copy_from_slice(&k_scale_init[s_row * S_BYTES..(s_row + 1) * S_BYTES]);
                v_scale_ref[d_row * S_BYTES..(d_row + 1) * S_BYTES]
                    .copy_from_slice(&v_scale_init[s_row * S_BYTES..(s_row + 1) * S_BYTES]);
            }
        }

        let d_shape = [
            NUM_BLOCKS as i64,
            HKV as i64,
            BLOCK_SIZE as i64,
            D_BYTES as i64,
        ];
        let s_shape = [
            NUM_BLOCKS as i64,
            HKV as i64,
            BLOCK_SIZE as i64,
            S_BYTES as i64,
        ];
        let kp = MxArray::from_uint8(&k_data_init, &d_shape).unwrap();
        let vp = MxArray::from_uint8(&v_data_init, &d_shape).unwrap();
        let ks = MxArray::from_uint8(&k_scale_init, &s_shape).unwrap();
        let vs = MxArray::from_uint8(&v_scale_init, &s_shape).unwrap();
        let src_arr = MxArray::from_int32(src_slots, &[keep as i64]).unwrap();
        let dst_arr = MxArray::from_int32(dst_slots, &[keep as i64]).unwrap();

        let (kp_out, vp_out, ks_out, vs_out) =
            paged_kv_compact_rows_cuda(&kp, &vp, Some(&ks), Some(&vs), &src_arr, &dst_arr, keep)
                .unwrap()
                .expect("NVFP4 paged_kv_compact_rows_cuda admitted");
        let ks_out = ks_out.expect("NVFP4 compact must return k_scales");
        let vs_out = vs_out.expect("NVFP4 compact must return v_scales");
        MxArray::eval_arrays_with_context(
            &[&kp_out, &vp_out, &ks_out, &vs_out],
            "nvfp4_compact_eval",
        )
        .unwrap();

        assert_eq!(
            kp_out.to_uint8().unwrap(),
            k_data_ref,
            "{label}: k_pool mismatch"
        );
        assert_eq!(
            vp_out.to_uint8().unwrap(),
            v_data_ref,
            "{label}: v_pool mismatch"
        );
        assert_eq!(
            ks_out.to_uint8().unwrap(),
            k_scale_ref,
            "{label}: k_scales mismatch"
        );
        assert_eq!(
            vs_out.to_uint8().unwrap(),
            v_scale_ref,
            "{label}: v_scales mismatch"
        );
    }
}

fn bf16_ordered_i32(bits: u16) -> i32 {
    if (bits & 0x7FFF) == 0 {
        return 0;
    }
    if (bits & 0x8000) != 0 {
        -((bits & 0x7FFF) as i32)
    } else {
        (bits & 0x7FFF) as i32
    }
}

fn assert_bf16_ulp_close(label: &str, got: &MxArray, want: &MxArray, max_ulp: i32) {
    got.eval();
    want.eval();
    let g_bits = got.to_uint16_native().unwrap();
    let w_bits = want.to_uint16_native().unwrap();
    assert_eq!(g_bits.len(), w_bits.len(), "{label}: length mismatch");
    let mut worst_ulp = 0i32;
    let mut worst_idx = 0usize;
    let mut worst_g = 0.0f32;
    let mut worst_w = 0.0f32;
    for (idx, (&gb, &wb)) in g_bits.iter().zip(w_bits.iter()).enumerate() {
        let gf = bf16_bits_to_f32(gb);
        let wf = bf16_bits_to_f32(wb);
        assert!(
            gf.is_finite() && wf.is_finite(),
            "{label}: non-finite value at {idx} (got={gf}, want={wf})"
        );
        let ulp = (bf16_ordered_i32(gb) - bf16_ordered_i32(wb)).abs();
        if ulp > worst_ulp {
            worst_ulp = ulp;
            worst_idx = idx;
            worst_g = gf;
            worst_w = wf;
        }
    }
    assert!(
        worst_ulp <= max_ulp,
        "{label}: worst BF16 ULP={worst_ulp} > {max_ulp} at idx={worst_idx} (got={worst_g}, want={worst_w})"
    );
}

fn build_bf16_pool_from_dequant_kv(
    k_dequant_f: &[f32],
    v_dequant_f: &[f32],
    pages: &[i32],
    num_pages: usize,
    hkv: usize,
    page_size: usize,
    d: usize,
    k_len: usize,
) -> (MxArray, MxArray) {
    let mut kp = vec![0.0f32; num_pages * hkv * page_size * d];
    let mut vp = vec![0.0f32; num_pages * hkv * page_size * d];
    for h in 0..hkv {
        for pos in 0..k_len {
            let pg = pages[pos / page_size] as usize;
            let off = pos % page_size;
            let src = (h * k_len + pos) * d;
            let dst = ((pg * hkv + h) * page_size + off) * d;
            kp[dst..dst + d].copy_from_slice(&k_dequant_f[src..src + d]);
            vp[dst..dst + d].copy_from_slice(&v_dequant_f[src..src + d]);
        }
    }
    let shape = [num_pages as i64, hkv as i64, page_size as i64, d as i64];
    (bf16_array(&kp, &shape), bf16_array(&vp, &shape))
}

#[test]
fn nvfp4_paged_dense_prefill_d256_ulp_parity() {
    if !cuda_available() {
        return;
    }
    const NUM_PAGES: usize = 6;
    const PAGE: usize = 32;
    const HKV: usize = 2;
    const HQ: usize = 16; // GQA = 8
    const D: usize = 256;

    let pages: Vec<i32> = vec![4, 1, 5, 0, 3, 2];
    let bt_arr = MxArray::from_int32(&pages, &[1, NUM_PAGES as i64]).unwrap();

    for &(base_pos, q_len) in &[(0usize, 75usize), (37usize, 75usize)] {
        let k_len = base_pos + q_len;
        let mut rng = Rng::new(0xD256_0001 + base_pos as u64);
        let q_raw: Vec<f32> = (0..k_len * HQ * D)
            .map(|_| rng.uniform(-1.5, 1.5))
            .collect();
        let k_raw: Vec<f32> = (0..k_len * HKV * D)
            .map(|_| rng.uniform(-2.0, 2.0))
            .collect();
        let v_raw: Vec<f32> = (0..k_len * HKV * D)
            .map(|_| rng.uniform(-2.0, 2.0))
            .collect();
        let qw_v: Vec<f32> = (0..D).map(|_| rng.uniform(0.7, 1.3)).collect();
        let kw_v: Vec<f32> = (0..D).map(|_| rng.uniform(0.7, 1.3)).collect();

        let q_in = bf16_array(&q_raw, &[1, k_len as i64, HQ as i64, D as i64]);
        let k_in = bf16_array(&k_raw, &[1, k_len as i64, HKV as i64, D as i64]);
        let v_in = bf16_array(&v_raw, &[1, k_len as i64, HKV as i64, D as i64]);
        let qw = bf16_array(&qw_v, &[D as i64]);
        let kw = bf16_array(&kw_v, &[D as i64]);

        let slot_vec: Vec<i32> = (0..k_len)
            .map(|pos| pages[pos / PAGE] * PAGE as i32 + (pos % PAGE) as i32)
            .collect();
        let pos_vec: Vec<i32> = (0..k_len).map(|p| p as i32).collect();
        let slots = MxArray::from_int32(&slot_vec, &[k_len as i64]).unwrap();
        let positions = MxArray::from_int32(&pos_vec, &[k_len as i64]).unwrap();

        let kp_nv = MxArray::zeros(
            &[NUM_PAGES as i64, HKV as i64, PAGE as i64, (D / 2) as i64],
            Some(DType::Uint8),
        )
        .unwrap();
        let vp_nv = MxArray::zeros(
            &[NUM_PAGES as i64, HKV as i64, PAGE as i64, (D / 2) as i64],
            Some(DType::Uint8),
        )
        .unwrap();
        let ks_nv = MxArray::zeros(
            &[NUM_PAGES as i64, HKV as i64, PAGE as i64, (D / 16) as i64],
            Some(DType::Uint8),
        )
        .unwrap();
        let vs_nv = MxArray::zeros(
            &[NUM_PAGES as i64, HKV as i64, PAGE as i64, (D / 16) as i64],
            Some(DType::Uint8),
        )
        .unwrap();

        let (q_all, kp_nv, vp_nv, ks_nv, vs_nv) = paged_qk_norm_rope_kv_write_cuda(
            &q_in,
            &k_in,
            &v_in,
            &qw,
            &kw,
            &kp_nv,
            &vp_nv,
            Some(&ks_nv),
            Some(&vs_nv),
            &slots,
            &positions,
            None,
            1e-6,
            64,
            1_000_000.0,
            1.0,
            1.0,
            D,
            0.0,
            None,
            None,
        )
        .unwrap()
        .expect("NVFP4 write admitted");
        let ks_nv = ks_nv.unwrap();
        let vs_nv = vs_nv.unwrap();
        let q_slice = q_all.slice_axis(2, base_pos as i64, k_len as i64).unwrap();

        // Gather exact dequantized BF16 K/V and build matching BF16 pool.
        let (k_dq, v_dq) = gather_pages_cuda(
            &kp_nv,
            &vp_nv,
            Some(&ks_nv),
            Some(&vs_nv),
            &slots,
            HKV,
            D,
            PAGE,
        )
        .unwrap()
        .expect("NVFP4 gather admitted");
        let (kp_bf16, vp_bf16) = build_bf16_pool_from_dequant_kv(
            &read_bf16_f32(&k_dq),
            &read_bf16_f32(&v_dq),
            &pages,
            NUM_PAGES,
            HKV,
            PAGE,
            D,
            k_len,
        );

        let scale = (D as f32).powf(-0.5);
        let got_nv = paged_qsa_prefill_cuda(
            &q_slice,
            None,
            None,
            &kp_nv,
            &vp_nv,
            Some(&ks_nv),
            Some(&vs_nv),
            None,
            &bt_arr,
            base_pos,
            Some(k_len / 4),
            scale,
            64, // dense: k_len <= 256
            None,
        )
        .unwrap()
        .expect("NVFP4 dense prefill admitted");

        let ref_bf16 = paged_qsa_prefill_cuda(
            &q_slice,
            None,
            None,
            &kp_bf16,
            &vp_bf16,
            None,
            None,
            None,
            &bt_arr,
            base_pos,
            Some(k_len / 4),
            scale,
            64,
            None,
        )
        .unwrap()
        .expect("BF16 dense prefill admitted");

        assert_bf16_ulp_close(
            &format!("dense_prefill_d256 base_pos={base_pos}"),
            &got_nv,
            &ref_bf16,
            2,
        );

        // Verify mismatched dtype/scale combinations are cleanly rejected.
        assert!(
            paged_qsa_prefill_cuda(
                &q_slice,
                None,
                None,
                &kp_nv,
                &vp_nv,
                None,
                None,
                None,
                &bt_arr,
                base_pos,
                Some(k_len / 4),
                scale,
                64,
                None,
            )
            .unwrap()
            .is_none(),
            "NVFP4 prefill without scales must be rejected"
        );
        assert!(
            paged_qsa_prefill_cuda(
                &q_slice,
                None,
                None,
                &kp_bf16,
                &vp_bf16,
                Some(&ks_nv),
                Some(&vs_nv),
                None,
                &bt_arr,
                base_pos,
                Some(k_len / 4),
                scale,
                64,
                None,
            )
            .unwrap()
            .is_none(),
            "BF16 prefill with unexpected scales must be rejected"
        );
    }
}

#[test]
fn nvfp4_fp8_paged_sparse_prefill_qtiled_and_indep4w_ulp_parity() {
    if !cuda_available() {
        return;
    }
    use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
    use mlx_paged_attn::metal::MetalDtype;
    use mlx_paged_attn::{BlockAllocator, LayerKVPool, PageLayout, PagedAttentionConfig};
    use std::sync::{Arc, Mutex};

    const NUM_PAGES: usize = 10;
    const PAGE: usize = 32;
    const HKV: usize = 2;
    const D: usize = 256;
    const ID: usize = 128;
    const BASE_POS: usize = 163; // non-aligned to exercise causal tail too!
    const Q_LEN: usize = 95;
    const K_LEN: usize = BASE_POS + Q_LEN; // 258
    const NUM_IDX_BLOCKS: usize = K_LEN / 4; // 64
    const TOP_K_BLOCKS: usize = 16;

    // Test both GQA=8 (qtiled<8,8,true> + index_score_tc<true>) and GQA=4 (indep4w<4,8,true>).
    for &hq in &[16usize, 8usize] {
        let cfg = PagedAttentionConfig {
            block_size: PAGE as u32,
            num_kv_heads: HKV as u32,
            head_size: D as u32,
            num_layers: 1,
            gpu_memory_mb: 256,
            max_seq_len: Some((NUM_PAGES * PAGE) as u32),
            max_batch_size: Some(1),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: ID as u32,
        };
        let pool = Arc::new(
            LayerKVPool::new_with_index_dtype(
                cfg,
                NUM_PAGES as u32,
                NUM_PAGES as u32,
                MetalDtype::Nvfp4,
                layout,
                MetalDtype::Fp8E4M3,
            )
            .unwrap(),
        );
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(
            NUM_PAGES as u32,
            NUM_PAGES as u32,
            PAGE as u32,
        )));
        let mut adapter = PagedKVCacheAdapter::new(alloc, Arc::clone(&pool), PAGE as u32).unwrap();
        adapter.begin_request(1).unwrap();
        adapter.allocate_suffix_blocks(K_LEN as u32).unwrap();
        let pages_u32 = adapter.block_table().unwrap().block_ids();
        let pages: Vec<i32> = pages_u32.iter().map(|&b| b as i32).collect();
        let bt_arr = MxArray::from_int32(&pages, &[1, pages.len() as i64]).unwrap();

        let mut rng = Rng::new(0x5A12_0000 + hq as u64);
        let q_raw: Vec<f32> = (0..K_LEN * hq * D)
            .map(|_| rng.uniform(-1.5, 1.5))
            .collect();
        let k_raw: Vec<f32> = (0..K_LEN * HKV * D)
            .map(|_| rng.uniform(-2.0, 2.0))
            .collect();
        let v_raw: Vec<f32> = (0..K_LEN * HKV * D)
            .map(|_| rng.uniform(-2.0, 2.0))
            .collect();
        let qw_v: Vec<f32> = (0..D).map(|_| rng.uniform(0.7, 1.3)).collect();
        let kw_v: Vec<f32> = (0..D).map(|_| rng.uniform(0.7, 1.3)).collect();
        let iq_vals: Vec<f32> = (0..4 * Q_LEN * ID)
            .map(|_| rng.uniform(-1.2, 1.2))
            .collect();
        let idx_vals: Vec<f32> = (0..NUM_IDX_BLOCKS * ID)
            .map(|_| rng.uniform(-1.5, 1.5))
            .collect();

        let q_in = bf16_array(&q_raw, &[1, K_LEN as i64, hq as i64, D as i64]);
        let k_in = bf16_array(&k_raw, &[1, K_LEN as i64, HKV as i64, D as i64]);
        let v_in = bf16_array(&v_raw, &[1, K_LEN as i64, HKV as i64, D as i64]);
        let qw = bf16_array(&qw_v, &[D as i64]);
        let kw = bf16_array(&kw_v, &[D as i64]);
        let iq_arr = bf16_array(&iq_vals, &[1, 4, Q_LEN as i64, ID as i64]);
        let idx_rows_in = bf16_array(&idx_vals, &[NUM_IDX_BLOCKS as i64, ID as i64]);

        let slot_vec: Vec<i32> = (0..K_LEN)
            .map(|pos| pages[pos / PAGE] * PAGE as i32 + (pos % PAGE) as i32)
            .collect();
        let pos_vec: Vec<i32> = (0..K_LEN).map(|p| p as i32).collect();
        let slots = MxArray::from_int32(&slot_vec, &[K_LEN as i64]).unwrap();
        let positions = MxArray::from_int32(&pos_vec, &[K_LEN as i64]).unwrap();

        let (kp0, vp0, ks0, vs0, kv_mode) = adapter.native_fused_write_pool_arrays(0).unwrap();
        assert_eq!(kv_mode, 5);
        let (q_all, kp_nv, vp_nv, ks_nv, vs_nv) = paged_qk_norm_rope_kv_write_cuda(
            &q_in,
            &k_in,
            &v_in,
            &qw,
            &kw,
            &kp0,
            &vp0,
            Some(&ks0),
            Some(&vs0),
            &slots,
            &positions,
            None,
            1e-6,
            64,
            1_000_000.0,
            1.0,
            1.0,
            D,
            0.0,
            None,
            None,
        )
        .unwrap()
        .expect("NVFP4 write admitted");
        let ks_nv = ks_nv.unwrap();
        let vs_nv = vs_nv.unwrap();
        adapter
            .commit_native_fused_write(
                0,
                kp_nv.clone(),
                vp_nv.clone(),
                ks_nv.clone(),
                vs_nv.clone(),
            )
            .unwrap();

        // Store FP8 index rows via adapter and fetch exact FP8 pool + dequantized BF16 rows.
        let ip_fp8 = adapter.store_index_rows(0, &idx_rows_in, 0).unwrap();
        assert_eq!(ip_fp8.dtype().unwrap(), DType::Uint8);
        let idx_dq = adapter.index_rows(0, NUM_IDX_BLOCKS as u32).unwrap();
        let idx_dq_f = read_bf16_f32(&idx_dq);

        let mut ip_bf16_buf = vec![0.0f32; NUM_PAGES * 8 * ID];
        for b in 0..NUM_IDX_BLOCKS {
            let pg = pages[b / 8] as usize;
            let row = b % 8;
            let dst = (pg * 8 + row) * ID;
            ip_bf16_buf[dst..dst + ID].copy_from_slice(&idx_dq_f[b * ID..(b + 1) * ID]);
        }
        let ip_bf16 = bf16_array(&ip_bf16_buf, &[NUM_PAGES as i64, 8, ID as i64]);

        let (k_dq, v_dq) = gather_pages_cuda(
            &kp_nv,
            &vp_nv,
            Some(&ks_nv),
            Some(&vs_nv),
            &slots,
            HKV,
            D,
            PAGE,
        )
        .unwrap()
        .expect("NVFP4 gather admitted");
        let (kp_bf16, vp_bf16) = build_bf16_pool_from_dequant_kv(
            &read_bf16_f32(&k_dq),
            &read_bf16_f32(&v_dq),
            &pages,
            NUM_PAGES,
            HKV,
            PAGE,
            D,
            K_LEN,
        );

        let q_slice = q_all.slice_axis(2, BASE_POS as i64, K_LEN as i64).unwrap();
        let scale = (D as f32).powf(-0.5);
        let got_nv = paged_qsa_prefill_cuda(
            &q_slice,
            Some(&iq_arr),
            None,
            &kp_nv,
            &vp_nv,
            Some(&ks_nv),
            Some(&vs_nv),
            Some(&ip_fp8),
            &bt_arr,
            BASE_POS,
            Some(NUM_IDX_BLOCKS),
            scale,
            TOP_K_BLOCKS,
            None,
        )
        .unwrap()
        .expect("NVFP4+FP8 sparse prefill admitted");

        let ref_bf16 = paged_qsa_prefill_cuda(
            &q_slice,
            Some(&iq_arr),
            None,
            &kp_bf16,
            &vp_bf16,
            None,
            None,
            Some(&ip_bf16),
            &bt_arr,
            BASE_POS,
            Some(NUM_IDX_BLOCKS),
            scale,
            TOP_K_BLOCKS,
            None,
        )
        .unwrap()
        .expect("BF16 dequant sparse prefill admitted");

        assert_bf16_ulp_close(
            &format!("sparse_prefill hq={hq} (gqa={})", hq / HKV),
            &got_nv,
            &ref_bf16,
            2,
        );
    }

    // Verify top-512 block recall >= 98% and score cosine > 0.999 vs full BF16 indexer.
    {
        const N_BLOCKS: usize = 768;
        const N_PAGES_R: usize = N_BLOCKS / 8;
        const TOPK_R: usize = 512;
        let cfg = PagedAttentionConfig {
            block_size: PAGE as u32,
            num_kv_heads: HKV as u32,
            head_size: D as u32,
            num_layers: 1,
            gpu_memory_mb: 256,
            max_seq_len: Some((N_PAGES_R * PAGE) as u32),
            max_batch_size: Some(1),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: ID as u32,
        };
        let pool = Arc::new(
            LayerKVPool::new_with_index_dtype(
                cfg,
                N_PAGES_R as u32,
                N_PAGES_R as u32,
                MetalDtype::Nvfp4,
                layout,
                MetalDtype::Fp8E4M3,
            )
            .unwrap(),
        );
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(
            N_PAGES_R as u32,
            N_PAGES_R as u32,
            PAGE as u32,
        )));
        let mut adapter = PagedKVCacheAdapter::new(alloc, Arc::clone(&pool), PAGE as u32).unwrap();
        adapter.begin_request(1).unwrap();
        adapter
            .allocate_suffix_blocks((N_BLOCKS * 4) as u32)
            .unwrap();

        let mut rng = Rng::new(0x5120_F8E4);
        let idx_vals: Vec<f32> = (0..N_BLOCKS * ID).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let iq_vals: Vec<f32> = (0..4 * ID).map(|_| rng.uniform(-1.5, 1.5)).collect();
        let idx_bf16 = bf16_array(&idx_vals, &[N_BLOCKS as i64, ID as i64]);
        let _ = adapter.store_index_rows(0, &idx_bf16, 0).unwrap();
        let idx_dq = adapter.index_rows(0, N_BLOCKS as u32).unwrap();
        let ref_k = read_bf16_f32(&idx_bf16);
        let fp8_k = read_bf16_f32(&idx_dq);

        let inv_sqrt_id = (ID as f32).powf(-0.5);
        let mut scores_bf16 = vec![0.0f32; N_BLOCKS];
        let mut scores_fp8 = vec![0.0f32; N_BLOCKS];
        for b in 0..N_BLOCKS {
            let mut sb = 0.0f32;
            let mut sf = 0.0f32;
            for h in 0..4 {
                let mut db = 0.0f32;
                let mut df = 0.0f32;
                for d in 0..ID {
                    let qv = f32_round_bf16(iq_vals[h * ID + d]);
                    db += qv * ref_k[b * ID + d];
                    df += qv * fp8_k[b * ID + d];
                }
                sb += db.max(0.0);
                sf += df.max(0.0);
            }
            scores_bf16[b] = sb * inv_sqrt_id;
            scores_fp8[b] = sf * inv_sqrt_id;
        }
        let (cos, _) = cosine_and_rel_rms("FP8 vs BF16 indexer scores", &scores_fp8, &scores_bf16);
        assert!(cos > 0.999, "FP8 indexer score cosine={cos:.6} <= 0.999");

        let mut ord_b: Vec<usize> = (0..N_BLOCKS).collect();
        ord_b.sort_by(|&a, &b| scores_bf16[b].total_cmp(&scores_bf16[a]).then(a.cmp(&b)));
        let mut ord_f: Vec<usize> = (0..N_BLOCKS).collect();
        ord_f.sort_by(|&a, &b| scores_fp8[b].total_cmp(&scores_fp8[a]).then(a.cmp(&b)));
        let top_b: std::collections::HashSet<usize> = ord_b[..TOPK_R].iter().copied().collect();
        let hits = ord_f[..TOPK_R]
            .iter()
            .filter(|id| top_b.contains(id))
            .count();
        let recall = hits as f64 / TOPK_R as f64;
        assert!(
            recall >= 0.98,
            "FP8 indexer top-512 recall={recall:.4} ({hits}/{TOPK_R}) < 0.98"
        );
    }
}

#[test]
fn nvfp4_fp8_paged_batch_index_and_sdpa_all_modes_ulp_parity() {
    if !cuda_available() {
        return;
    }
    use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
    use mlx_paged_attn::metal::MetalDtype;
    use mlx_paged_attn::{BlockAllocator, LayerKVPool, PageLayout, PagedAttentionConfig};
    use std::sync::{Arc, Mutex};

    const NUM_PAGES: usize = 12;
    const PAGE: usize = 32;
    const HKV: usize = 2;
    const HQ: usize = 16; // GQA = 8
    const D: usize = 256;
    const ID: usize = 128;

    let cfg = PagedAttentionConfig {
        block_size: PAGE as u32,
        num_kv_heads: HKV as u32,
        head_size: D as u32,
        num_layers: 1,
        gpu_memory_mb: 256,
        max_seq_len: Some((NUM_PAGES * PAGE) as u32),
        max_batch_size: Some(2),
    };
    let layout = PageLayout {
        values_token_major: true,
        keys_token_major: false,
        index_rows: 8,
        index_dimension: ID as u32,
    };
    let pool = Arc::new(
        LayerKVPool::new_with_index_dtype(
            cfg,
            NUM_PAGES as u32,
            NUM_PAGES as u32,
            MetalDtype::Nvfp4,
            layout,
            MetalDtype::Fp8E4M3,
        )
        .unwrap(),
    );
    let alloc = Arc::new(Mutex::new(BlockAllocator::new(
        NUM_PAGES as u32,
        NUM_PAGES as u32,
        PAGE as u32,
    )));
    let mut adapter = PagedKVCacheAdapter::new(alloc, Arc::clone(&pool), PAGE as u32).unwrap();
    // Lane 0: 6 pages (192 tokens -> sparse with topk=16); Lane 1: 4 pages (128 tokens -> sparse).
    adapter.begin_request(1).unwrap();
    adapter.allocate_suffix_blocks(192).unwrap();
    let lane0_pages: Vec<i32> = adapter
        .block_table()
        .unwrap()
        .block_ids()
        .into_iter()
        .map(|b| b as i32)
        .collect();
    adapter.begin_request(2).unwrap();
    adapter.allocate_suffix_blocks(128).unwrap();
    let lane1_pages: Vec<i32> = adapter
        .block_table()
        .unwrap()
        .block_ids()
        .into_iter()
        .map(|b| b as i32)
        .collect();

    let total_tokens = 192 + 128;
    let mut rng = Rng::new(0xBA7C_4F80);
    let q_init: Vec<f32> = (0..total_tokens * HQ * D)
        .map(|_| rng.uniform(-1.5, 1.5))
        .collect();
    let k_init: Vec<f32> = (0..total_tokens * HKV * D)
        .map(|_| rng.uniform(-2.0, 2.0))
        .collect();
    let v_init: Vec<f32> = (0..total_tokens * HKV * D)
        .map(|_| rng.uniform(-2.0, 2.0))
        .collect();
    let qw = bf16_array(
        &(0..D).map(|_| rng.uniform(0.7, 1.3)).collect::<Vec<_>>(),
        &[D as i64],
    );
    let kw = bf16_array(
        &(0..D).map(|_| rng.uniform(0.7, 1.3)).collect::<Vec<_>>(),
        &[D as i64],
    );

    let mut all_slots = Vec::with_capacity(total_tokens);
    let mut all_pos = Vec::with_capacity(total_tokens);
    for pos in 0..192 {
        all_slots.push(lane0_pages[pos / PAGE] * PAGE as i32 + (pos % PAGE) as i32);
        all_pos.push(pos as i32);
    }
    for pos in 0..128 {
        all_slots.push(lane1_pages[pos / PAGE] * PAGE as i32 + (pos % PAGE) as i32);
        all_pos.push(pos as i32);
    }
    let slots_arr = MxArray::from_int32(&all_slots, &[total_tokens as i64]).unwrap();
    let pos_arr = MxArray::from_int32(&all_pos, &[total_tokens as i64]).unwrap();
    let q_in = bf16_array(&q_init, &[1, total_tokens as i64, HQ as i64, D as i64]);
    let k_in = bf16_array(&k_init, &[1, total_tokens as i64, HKV as i64, D as i64]);
    let v_in = bf16_array(&v_init, &[1, total_tokens as i64, HKV as i64, D as i64]);

    let (kp0, vp0, ks0, vs0, _) = adapter.native_fused_write_pool_arrays(0).unwrap();
    let (_, kp_nv, vp_nv, ks_nv, vs_nv) = paged_qk_norm_rope_kv_write_cuda(
        &q_in,
        &k_in,
        &v_in,
        &qw,
        &kw,
        &kp0,
        &vp0,
        Some(&ks0),
        Some(&vs0),
        &slots_arr,
        &pos_arr,
        None,
        1e-6,
        64,
        1_000_000.0,
        1.0,
        1.0,
        D,
        0.0,
        None,
        None,
    )
    .unwrap()
    .expect("NVFP4 batch write admitted");
    let ks_nv = ks_nv.unwrap();
    let vs_nv = vs_nv.unwrap();
    adapter
        .commit_native_fused_write(
            0,
            kp_nv.clone(),
            vp_nv.clone(),
            ks_nv.clone(),
            vs_nv.clone(),
        )
        .unwrap();

    // Populate FP8 index rows for both lanes and build exact dequantized BF16 pools.
    let l0_idx_vals: Vec<f32> = (0..44 * ID).map(|_| rng.uniform(-1.5, 1.5)).collect();
    let l1_idx_vals: Vec<f32> = (0..28 * ID).map(|_| rng.uniform(-1.5, 1.5)).collect();
    adapter.activate_request(1).unwrap();
    let _ = adapter
        .store_index_rows(0, &bf16_array(&l0_idx_vals, &[44, ID as i64]), 0)
        .unwrap();
    let l0_idx_dq = read_bf16_f32(&adapter.index_rows(0, 44).unwrap());
    adapter.activate_request(2).unwrap();
    let ip_fp8 = adapter
        .store_index_rows(0, &bf16_array(&l1_idx_vals, &[28, ID as i64]), 0)
        .unwrap();
    let l1_idx_dq = read_bf16_f32(&adapter.index_rows(0, 28).unwrap());
    assert_eq!(ip_fp8.dtype().unwrap(), DType::Uint8);

    let (k_dq, v_dq) = gather_pages_cuda(
        &kp_nv,
        &vp_nv,
        Some(&ks_nv),
        Some(&vs_nv),
        &slots_arr,
        HKV,
        D,
        PAGE,
    )
    .unwrap()
    .expect("NVFP4 gather admitted");
    let k_dq_f = read_bf16_f32(&k_dq);
    let v_dq_f = read_bf16_f32(&v_dq);
    let mut kp_bf16_buf = vec![0.0f32; NUM_PAGES * HKV * PAGE * D];
    let mut vp_bf16_buf = vec![0.0f32; NUM_PAGES * HKV * PAGE * D];
    for h in 0..HKV {
        for (i, &slot) in all_slots.iter().enumerate() {
            let pg = (slot as usize) / PAGE;
            let off = (slot as usize) % PAGE;
            let src = (h * total_tokens + i) * D;
            let dst = ((pg * HKV + h) * PAGE + off) * D;
            kp_bf16_buf[dst..dst + D].copy_from_slice(&k_dq_f[src..src + D]);
            vp_bf16_buf[dst..dst + D].copy_from_slice(&v_dq_f[src..src + D]);
        }
    }
    let kp_bf16 = bf16_array(
        &kp_bf16_buf,
        &[NUM_PAGES as i64, HKV as i64, PAGE as i64, D as i64],
    );
    let vp_bf16 = bf16_array(
        &vp_bf16_buf,
        &[NUM_PAGES as i64, HKV as i64, PAGE as i64, D as i64],
    );

    let mut ip_bf16_buf = vec![0.0f32; NUM_PAGES * 8 * ID];
    for b in 0..44 {
        let pg = lane0_pages[b / 8] as usize;
        let dst = (pg * 8 + (b % 8)) * ID;
        ip_bf16_buf[dst..dst + ID].copy_from_slice(&l0_idx_dq[b * ID..(b + 1) * ID]);
    }
    for b in 0..28 {
        let pg = lane1_pages[b / 8] as usize;
        let dst = (pg * 8 + (b % 8)) * ID;
        ip_bf16_buf[dst..dst + ID].copy_from_slice(&l1_idx_dq[b * ID..(b + 1) * ID]);
    }
    let ip_bf16 = bf16_array(&ip_bf16_buf, &[NUM_PAGES as i64, 8, ID as i64]);
    let scale = (D as f32).powf(-0.5);

    // Mode 1: Single-lane T=1 dense Split-K (ALL_DENSE=true, SPLIT_K=true, MASK_MODE=0)
    {
        let q1 = bf16_array(
            &(0..HQ * D)
                .map(|_| rng.uniform(-1.5, 1.5))
                .collect::<Vec<_>>(),
            &[1, HQ as i64, 1, D as i64],
        );
        let bt1 = MxArray::from_int32(&lane0_pages, &[1, lane0_pages.len() as i64]).unwrap();
        let r2l = MxArray::from_int32(&[0], &[1]).unwrap();
        let qends = MxArray::from_int32(&[178], &[1]).unwrap();
        let lnb = MxArray::from_int32(&[44], &[1]).unwrap();
        let got = paged_qsa_attention_batch_lanes_tree_cuda(
            &q1,
            None,
            None,
            &kp_nv,
            &vp_nv,
            Some(&ks_nv),
            Some(&vs_nv),
            None,
            &bt1,
            &r2l,
            &qends,
            &lnb,
            None,
            None,
            None,
            scale,
            64, // max_pages*8 = 48 <= 64 -> ALL_DENSE=true
            None,
        )
        .unwrap()
        .expect("NVFP4 batch dense split-K admitted");
        let want = paged_qsa_attention_batch_lanes_tree_cuda(
            &q1, None, None, &kp_bf16, &vp_bf16, None, None, None, &bt1, &r2l, &qends, &lnb, None,
            None, None, scale, 64, None,
        )
        .unwrap()
        .expect("BF16 batch dense split-K admitted");
        assert_bf16_ulp_close("batch_sdpa dense T=1 split-K", &got, &want, 2);
    }

    // Mode 2: Single-lane T=1 sparse Split-K (ALL_DENSE=false, SPLIT_K=true, MASK_MODE=0, FP8 index)
    {
        let q1 = bf16_array(
            &(0..HQ * D)
                .map(|_| rng.uniform(-1.5, 1.5))
                .collect::<Vec<_>>(),
            &[1, HQ as i64, 1, D as i64],
        );
        let iq1 = bf16_array(
            &(0..4 * ID)
                .map(|_| rng.uniform(-1.2, 1.2))
                .collect::<Vec<_>>(),
            &[1, 4, 1, ID as i64],
        );
        let bt1 = MxArray::from_int32(&lane0_pages, &[1, lane0_pages.len() as i64]).unwrap();
        let r2l = MxArray::from_int32(&[0], &[1]).unwrap();
        let qends = MxArray::from_int32(&[179], &[1]).unwrap();
        let lnb = MxArray::from_int32(&[44], &[1]).unwrap();
        let got = paged_qsa_attention_batch_lanes_tree_cuda(
            &q1,
            Some(&iq1),
            None,
            &kp_nv,
            &vp_nv,
            Some(&ks_nv),
            Some(&vs_nv),
            Some(&ip_fp8),
            &bt1,
            &r2l,
            &qends,
            &lnb,
            None,
            None,
            None,
            scale,
            16, // sparse!
            None,
        )
        .unwrap()
        .expect("NVFP4+FP8 batch sparse split-K admitted");
        let want = paged_qsa_attention_batch_lanes_tree_cuda(
            &q1,
            Some(&iq1),
            None,
            &kp_bf16,
            &vp_bf16,
            None,
            None,
            Some(&ip_bf16),
            &bt1,
            &r2l,
            &qends,
            &lnb,
            None,
            None,
            None,
            scale,
            16,
            None,
        )
        .unwrap()
        .expect("BF16 batch sparse split-K admitted");
        assert_bf16_ulp_close("batch_sdpa sparse T=1 split-K FP8", &got, &want, 2);
    }

    // Mode 3: Multi-lane 2x16 tree + PagedQsaTreeExtra (MASK_MODE=1, FP8 index_pool + BF16 extra_index_keys)
    {
        const T_TOT: usize = 32;
        let q_tree = bf16_array(
            &(0..HQ * T_TOT * D)
                .map(|_| rng.uniform(-1.5, 1.5))
                .collect::<Vec<_>>(),
            &[1, HQ as i64, T_TOT as i64, D as i64],
        );
        let iq_tree = bf16_array(
            &(0..4 * T_TOT * ID)
                .map(|_| rng.uniform(-1.2, 1.2))
                .collect::<Vec<_>>(),
            &[1, 4, T_TOT as i64, ID as i64],
        );
        let mut bt_2l = lane0_pages.clone();
        bt_2l.extend_from_slice(&lane1_pages);
        bt_2l.extend_from_slice(&[-1, -1]); // pad lane 1 from 4 to 6 pages
        let bt_arr = MxArray::from_int32(&bt_2l, &[2, 6]).unwrap();
        let mut r2l_v = vec![0i32; 16];
        r2l_v.extend(vec![1i32; 16]);
        let r2l = MxArray::from_int32(&r2l_v, &[T_TOT as i64]).unwrap();
        let mut qends_v = vec![192i32; 16];
        qends_v.extend(vec![128i32; 16]);
        let qends = MxArray::from_int32(&qends_v, &[T_TOT as i64]).unwrap();
        let lnb = MxArray::from_int32(&[44, 28], &[2]).unwrap();
        let ltbase = MxArray::from_int32(&[176, 112], &[2]).unwrap();
        let ltlen = MxArray::from_int32(&[16, 16], &[2]).unwrap();

        // Simple branching tree mask (0 is root; 1..8 chain; 9..15 branch off 2).
        let parents = [-1i32, 0, 1, 2, 3, 4, 5, 6, 7, 2, 9, 10, 11, 12, 13, 14];
        let mut tmasks_1 = vec![0u32; 16];
        for i in 0..16 {
            tmasks_1[i] = if parents[i] < 0 {
                1u32 << i
            } else {
                tmasks_1[parents[i] as usize] | (1u32 << i)
            };
        }
        let mut tmasks = tmasks_1.clone();
        tmasks.extend_from_slice(&tmasks_1);
        let tm_arr = MxArray::from_uint32(&tmasks, &[T_TOT as i64]).unwrap();

        // 2 extra completed tree blocks (1 per lane) in BF16 extra_index_keys!
        // Compute their FP8-dequantized counterparts for the BF16 reference so
        // Mode 3 verifies exact kernel parity on the FP8-quantized extra keys too.
        let eik_vals: Vec<f32> = (0..2 * ID).map(|_| rng.uniform(-1.5, 1.5)).collect();
        let eik_arr = bf16_array(&eik_vals, &[2, ID as i64]);
        let eik_dq_arr = {
            let eik_pool = Arc::new(
                LayerKVPool::new_with_index_dtype(
                    PagedAttentionConfig {
                        block_size: PAGE as u32,
                        num_kv_heads: HKV as u32,
                        head_size: D as u32,
                        num_layers: 1,
                        gpu_memory_mb: 256,
                        max_seq_len: Some(PAGE as u32),
                        max_batch_size: Some(1),
                    },
                    1,
                    1,
                    MetalDtype::Nvfp4,
                    layout,
                    MetalDtype::Fp8E4M3,
                )
                .unwrap(),
            );
            let eik_alloc = Arc::new(Mutex::new(BlockAllocator::new(1, 1, PAGE as u32)));
            let mut eik_ad = PagedKVCacheAdapter::new(eik_alloc, eik_pool, PAGE as u32).unwrap();
            eik_ad.begin_request(1).unwrap();
            eik_ad.allocate_suffix_blocks(PAGE as u32).unwrap();
            let _ = eik_ad.store_index_rows(0, &eik_arr, 0).unwrap();
            eik_ad.index_rows(0, 2).unwrap()
        };
        let eks_arr = MxArray::from_int32(
            &[
                all_slots[176],
                all_slots[177],
                all_slots[178],
                all_slots[179],
                all_slots[192 + 112],
                all_slots[192 + 113],
                all_slots[192 + 114],
                all_slots[192 + 115],
            ],
            &[2, 4],
        )
        .unwrap();
        let mut reid = vec![-1i32; T_TOT * 4];
        let mut rcnt = vec![0i32; T_TOT];
        let mut tlm = tmasks.clone();
        for j in 3..16 {
            reid[j * 4] = 0;
            rcnt[j] = 1;
            tlm[j] &= !0xFu32;
            reid[(16 + j) * 4] = 1;
            rcnt[16 + j] = 1;
            tlm[16 + j] &= !0xFu32;
        }
        let reid_arr = MxArray::from_int32(&reid, &[T_TOT as i64, 4]).unwrap();
        let rcnt_arr = MxArray::from_int32(&rcnt, &[T_TOT as i64]).unwrap();
        let tlm_arr = MxArray::from_uint32(&tlm, &[T_TOT as i64]).unwrap();

        let extra_fp8 = PagedQsaTreeExtra {
            extra_index_keys: &eik_arr,
            extra_kv_slots: &eks_arr,
            row_extra_ids: &reid_arr,
            row_extra_cnt: &rcnt_arr,
            tail_mask: &tlm_arr,
        };
        let extra_bf16 = PagedQsaTreeExtra {
            extra_index_keys: &eik_dq_arr,
            extra_kv_slots: &eks_arr,
            row_extra_ids: &reid_arr,
            row_extra_cnt: &rcnt_arr,
            tail_mask: &tlm_arr,
        };
        let got = paged_qsa_attention_batch_lanes_tree_cuda(
            &q_tree,
            Some(&iq_tree),
            None,
            &kp_nv,
            &vp_nv,
            Some(&ks_nv),
            Some(&vs_nv),
            Some(&ip_fp8),
            &bt_arr,
            &r2l,
            &qends,
            &lnb,
            Some(&tm_arr),
            Some(&ltbase),
            Some(&ltlen),
            scale,
            16,
            Some(extra_fp8),
        )
        .unwrap()
        .expect("NVFP4+FP8 2x16 tree+extra admitted");
        let want = paged_qsa_attention_batch_lanes_tree_cuda(
            &q_tree,
            Some(&iq_tree),
            None,
            &kp_bf16,
            &vp_bf16,
            None,
            None,
            Some(&ip_bf16),
            &bt_arr,
            &r2l,
            &qends,
            &lnb,
            Some(&tm_arr),
            Some(&ltbase),
            Some(&ltlen),
            scale,
            16,
            Some(extra_bf16),
        )
        .unwrap()
        .expect("BF16 2x16 tree+extra admitted");
        assert_bf16_ulp_close(
            "batch_sdpa 2x16 sparse tree+extra FP8+NVFP4",
            &got,
            &want,
            2,
        );

        // Verify mismatched dtype rejection.
        assert!(
            paged_qsa_attention_batch_lanes_tree_cuda(
                &q_tree,
                Some(&iq_tree),
                None,
                &kp_nv,
                &vp_nv,
                None,
                None,
                Some(&ip_fp8),
                &bt_arr,
                &r2l,
                &qends,
                &lnb,
                Some(&tm_arr),
                Some(&ltbase),
                Some(&ltlen),
                scale,
                16,
                None,
            )
            .unwrap()
            .is_none(),
            "NVFP4 batch attention without scales must be rejected"
        );
    }
}

/// Regression test for Fix 1: when `index_pool` is FP8 E4M3, scoring a newly
/// completed 4-token tree block via `PagedQsaTreeExtra::extra_index_keys`
/// (BF16) MUST apply the exact same FP8 E4M3 round-trip as `store_index_rows`.
/// Near the sparse `topk = 512` cutoff, ordinary decode (block stored in FP8
/// `index_pool`) and tree verification (block passed in `extra_index_keys`)
/// must select identical blocks and produce 0-ULP bit-exact attention outputs
/// in both round-down and round-up boundary cases.
#[test]
fn nvfp4_fp8_tree_extra_index_keys_bit_exact_near_topk_cutoff() {
    if !cuda_available() {
        return;
    }
    use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
    use mlx_paged_attn::metal::MetalDtype;
    use mlx_paged_attn::{BlockAllocator, LayerKVPool, PageLayout, PagedAttentionConfig};
    use std::sync::{Arc, Mutex};

    const NUM_PAGES: usize = 66; // 65 full prior pages (520 blocks = 2080 tokens) + 1 page for 5 tree tokens
    const PAGE: usize = 32;
    const HKV: usize = 2;
    const HQ: usize = 8; // GQA = 4
    const D: usize = 256;
    const ID: usize = 128;
    const TOPK: usize = 512;
    const PRIOR_BLOCKS: usize = 520;
    const TREE_LEN: usize = 5; // positions 2080..2085 (4-token completed block 520 + query at 2084)
    const TOTAL_TOKENS: usize = PRIOR_BLOCKS * 4 + TREE_LEN; // 2085

    let cfg = PagedAttentionConfig {
        block_size: PAGE as u32,
        num_kv_heads: HKV as u32,
        head_size: D as u32,
        num_layers: 1,
        gpu_memory_mb: 256,
        max_seq_len: Some((NUM_PAGES * PAGE) as u32),
        max_batch_size: Some(1),
    };
    let layout = PageLayout {
        values_token_major: true,
        keys_token_major: false,
        index_rows: 8,
        index_dimension: ID as u32,
    };
    let pool = Arc::new(
        LayerKVPool::new_with_index_dtype(
            cfg,
            NUM_PAGES as u32,
            NUM_PAGES as u32,
            MetalDtype::Nvfp4,
            layout,
            MetalDtype::Fp8E4M3,
        )
        .unwrap(),
    );
    let alloc = Arc::new(Mutex::new(BlockAllocator::new(
        NUM_PAGES as u32,
        NUM_PAGES as u32,
        PAGE as u32,
    )));
    let mut adapter = PagedKVCacheAdapter::new(alloc, Arc::clone(&pool), PAGE as u32).unwrap();
    adapter.begin_request(1).unwrap();
    adapter
        .allocate_suffix_blocks((NUM_PAGES * PAGE) as u32)
        .unwrap();
    let pages: Vec<i32> = adapter
        .block_table()
        .unwrap()
        .block_ids()
        .into_iter()
        .map(|b| b as i32)
        .collect();
    assert_eq!(pages.len(), NUM_PAGES);

    let mut all_slots = Vec::with_capacity(TOTAL_TOKENS);
    let mut all_pos = Vec::with_capacity(TOTAL_TOKENS);
    for pos in 0..TOTAL_TOKENS {
        all_slots.push(pages[pos / PAGE] * PAGE as i32 + (pos % PAGE) as i32);
        all_pos.push(pos as i32);
    }

    // Give cutoff block 511 (tokens 2044..2048) and newly completed block 520
    // (tokens 2080..2084) opposite V signs (+3.0 vs -3.0) so any top-512
    // selection mismatch causes a massive output divergence.
    let q_init = vec![0.5f32; TOTAL_TOKENS * HQ * D];
    let k_init = vec![0.5f32; TOTAL_TOKENS * HKV * D];
    let mut v_init = vec![0.1f32; TOTAL_TOKENS * HKV * D];
    for t in 2044..2048 {
        for h in 0..HKV {
            for d in 0..D {
                v_init[(t * HKV + h) * D + d] = 3.0;
            }
        }
    }
    for t in 2080..2084 {
        for h in 0..HKV {
            for d in 0..D {
                v_init[(t * HKV + h) * D + d] = -3.0;
            }
        }
    }
    for h in 0..HKV {
        for d in 0..D {
            v_init[(2084 * HKV + h) * D + d] = 0.0;
        }
    }

    let qw = bf16_array(&vec![1.0f32; D], &[D as i64]);
    let kw = bf16_array(&vec![1.0f32; D], &[D as i64]);
    let slots_arr = MxArray::from_int32(&all_slots, &[TOTAL_TOKENS as i64]).unwrap();
    let pos_arr = MxArray::from_int32(&all_pos, &[TOTAL_TOKENS as i64]).unwrap();
    let q_in = bf16_array(&q_init, &[1, TOTAL_TOKENS as i64, HQ as i64, D as i64]);
    let k_in = bf16_array(&k_init, &[1, TOTAL_TOKENS as i64, HKV as i64, D as i64]);
    let v_in = bf16_array(&v_init, &[1, TOTAL_TOKENS as i64, HKV as i64, D as i64]);

    let (kp0, vp0, ks0, vs0, _) = adapter.native_fused_write_pool_arrays(0).unwrap();
    let (_, kp_nv, vp_nv, ks_nv, vs_nv) = paged_qk_norm_rope_kv_write_cuda(
        &q_in,
        &k_in,
        &v_in,
        &qw,
        &kw,
        &kp0,
        &vp0,
        Some(&ks0),
        Some(&vs0),
        &slots_arr,
        &pos_arr,
        None,
        1e-6,
        64,
        1_000_000.0,
        1.0,
        1.0,
        D,
        0.0,
        None,
        None,
    )
    .unwrap()
    .expect("NVFP4 write admitted");
    let ks_nv = ks_nv.unwrap();
    let vs_nv = vs_nv.unwrap();
    adapter
        .commit_native_fused_write(
            0,
            kp_nv.clone(),
            vp_nv.clone(),
            ks_nv.clone(),
            vs_nv.clone(),
        )
        .unwrap();

    let mut rng = Rng::new(0xF8E4_0512);
    let q_rows = bf16_array(
        &(0..HQ * TREE_LEN * D)
            .map(|_| rng.uniform(0.2, 1.0))
            .collect::<Vec<_>>(),
        &[1, HQ as i64, TREE_LEN as i64, D as i64],
    );
    let iq_rows = bf16_array(
        &vec![1.0f32; 4 * TREE_LEN * ID],
        &[1, 4, TREE_LEN as i64, ID as i64],
    );
    let bt_arr = MxArray::from_int32(&pages, &[1, NUM_PAGES as i64]).unwrap();
    let r2l = MxArray::from_int32(&[0i32; TREE_LEN], &[TREE_LEN as i64]).unwrap();
    let qends_ord =
        MxArray::from_int32(&[2081, 2082, 2083, 2084, 2085], &[TREE_LEN as i64]).unwrap();
    let qends_tree = MxArray::from_int32(&[2085i32; TREE_LEN], &[TREE_LEN as i64]).unwrap();
    let lnb_ord = MxArray::from_int32(&[(PRIOR_BLOCKS + 1) as i32], &[1]).unwrap();
    let lnb_tree = MxArray::from_int32(&[PRIOR_BLOCKS as i32], &[1]).unwrap();
    let ltbase = MxArray::from_int32(&[(PRIOR_BLOCKS * 4) as i32], &[1]).unwrap();
    let ltlen = MxArray::from_int32(&[TREE_LEN as i32], &[1]).unwrap();
    // Chain mask: 0 -> 1 -> 2 -> 3 -> 4; row 4 attends to completed extra block 0 (0..4) + tail {4}.
    let tmasks = MxArray::from_uint32(&[0x1, 0x3, 0x7, 0xF, 0x1F], &[TREE_LEN as i64]).unwrap();
    let tail_masks = MxArray::from_uint32(&[0x1, 0x3, 0x7, 0xF, 0x10], &[TREE_LEN as i64]).unwrap();
    let eks_arr = MxArray::from_int32(
        &[
            all_slots[2080],
            all_slots[2081],
            all_slots[2082],
            all_slots[2083],
        ],
        &[1, 4],
    )
    .unwrap();
    let mut reid = vec![-1i32; TREE_LEN * 4];
    reid[4 * 4] = 0;
    let reid_arr = MxArray::from_int32(&reid, &[TREE_LEN as i64, 4]).unwrap();
    let rcnt_arr = MxArray::from_int32(&[0, 0, 0, 0, 1], &[TREE_LEN as i64]).unwrap();
    let scale = 1.0 / (D as f32).sqrt();

    let extract_row4 = |out: &MxArray| -> Vec<f32> {
        // out shape: [1, HQ, TREE_LEN, D]
        let all = read_bf16_f32(out);
        let mut row4 = Vec::with_capacity(HQ * D);
        for h in 0..HQ {
            let start = (h * TREE_LEN + 4) * D;
            row4.extend_from_slice(&all[start..start + D]);
        }
        row4
    };

    // Case A (round-down flip):
    //   cutoff block 511 = 127*1.0 + 1*1.5 = 128.5 (exact in FP8 & BF16).
    //   extra block 520  = 128 * 1.0546875 (exact BF16 0x3F87 -> dot=135.0 > 128.5 in BF16,
    //                      but rounds DOWN to 1.0 in FP8 E4M3 -> dot=128.0 < 128.5 in FP8!).
    // Case B (round-up flip):
    //   cutoff block 511 = 120*1.0 + 8*2.5 = 140.0 (exact in FP8 & BF16).
    //   extra block 520  = 128 * 1.0703125 (exact BF16 0x3F89 -> dot=137.0 < 140.0 in BF16,
    //                      but rounds UP to 1.125 in FP8 E4M3 -> dot=144.0 > 140.0 in FP8!).
    let mut row4_outputs: Vec<Vec<f32>> = Vec::with_capacity(2);
    for (case_name, cutoff_hi_count, cutoff_hi_val, extra_val) in [
        ("fp8_round_down_cutoff_flip", 1usize, 1.5f32, 1.0546875f32),
        ("fp8_round_up_cutoff_flip", 8usize, 2.5f32, 1.0703125f32),
    ] {
        let mut idx_521 = vec![0.0f32; (PRIOR_BLOCKS + 1) * ID];
        // 511 high blocks (0..511): all 2.0 (dot = 256.0, always in top-512).
        for b in 0..511 {
            idx_521[b * ID..(b + 1) * ID].fill(2.0);
        }
        // Cutoff block 511: exact in both FP8 E4M3 and BF16.
        for d in 0..ID {
            idx_521[511 * ID + d] = if d < cutoff_hi_count {
                cutoff_hi_val
            } else {
                1.0
            };
        }
        // Blocks 512..520 remain 0.0 (never selected).
        // Candidate newly completed block 520:
        let extra_vec = vec![extra_val; ID];
        idx_521[520 * ID..521 * ID].copy_from_slice(&extra_vec);

        let ip_fp8 = adapter
            .store_index_rows(
                0,
                &bf16_array(&idx_521, &[(PRIOR_BLOCKS + 1) as i64, ID as i64]),
                0,
            )
            .unwrap();
        assert_eq!(ip_fp8.dtype().unwrap(), DType::Uint8);

        // Ordinary decode: block 520 is already in FP8 `index_pool` (`lane_num_blocks = 521`).
        let out_ord = paged_qsa_attention_batch_lanes_tree_cuda(
            &q_rows,
            Some(&iq_rows),
            None,
            &kp_nv,
            &vp_nv,
            Some(&ks_nv),
            Some(&vs_nv),
            Some(&ip_fp8),
            &bt_arr,
            &r2l,
            &qends_ord,
            &lnb_ord,
            None,
            None,
            None,
            scale,
            TOPK,
            None,
        )
        .unwrap()
        .expect("ordinary FP8 sparse decode admitted");

        // Tree verification: block 520 is passed via BF16 `extra_index_keys` (`lane_num_blocks = 520`).
        let eik_arr = bf16_array(&extra_vec, &[1, ID as i64]);
        let out_tree = paged_qsa_attention_batch_lanes_tree_cuda(
            &q_rows,
            Some(&iq_rows),
            None,
            &kp_nv,
            &vp_nv,
            Some(&ks_nv),
            Some(&vs_nv),
            Some(&ip_fp8),
            &bt_arr,
            &r2l,
            &qends_tree,
            &lnb_tree,
            Some(&tmasks),
            Some(&ltbase),
            Some(&ltlen),
            scale,
            TOPK,
            Some(PagedQsaTreeExtra {
                extra_index_keys: &eik_arr,
                extra_kv_slots: &eks_arr,
                row_extra_ids: &reid_arr,
                row_extra_cnt: &rcnt_arr,
                tail_mask: &tail_masks,
            }),
        )
        .unwrap()
        .expect("tree FP8 sparse verify admitted");

        let ord_r4 = extract_row4(&out_ord);
        let tree_r4 = extract_row4(&out_tree);
        let ord_r4_arr = bf16_array(&ord_r4, &[HQ as i64, D as i64]);
        let tree_r4_arr = bf16_array(&tree_r4, &[HQ as i64, D as i64]);
        assert_bf16_ulp_close(case_name, &tree_r4_arr, &ord_r4_arr, 0);
        row4_outputs.push(tree_r4);
    }

    // Confirm Case A (block 511 V=+3.0 won) and Case B (block 520 V=-3.0 won) actually
    // flipped top-512 membership rather than both picking the same block set.
    let max_diff = row4_outputs[0]
        .iter()
        .zip(&row4_outputs[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-2,
        "expected distinct top-512 selection between round-down and round-up cases, max_diff={max_diff}"
    );
}

// =========================================================================
// 26. Round 5 Fix #2: `Qwen4GdnVerifyBatchLanesCuda` In-Place State Donation
//     + Zero-Reshape Fast Path Parity (Direct & Deferred Modes)
// =========================================================================
#[test]
fn qwen4_gdn_verify_batch_lanes_cuda_inplace_donation_and_parity() {
    if !cuda_available() {
        return;
    }
    const D: usize = 128;
    const KC: usize = 4;
    const HIST: usize = KC - 1;
    const EPS: f64 = 1e-6;
    let mut rng = Rng::new(0x52D5_F102);

    let f32_bits = |arr: &MxArray| -> Vec<u32> {
        arr.to_float32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };

    // Part 1: Direct mode (`gdn_verify_batch_direct_lanes_cuda`) across
    //   - (Hk=16, Hv=48, tiled=true, 3 lanes, 3D [1, T, ...] inputs)
    //   - (Hk=16, Hv=32, tiled=false, 2 lanes, 2D [T, ...] pre-shaped inputs)
    let direct_cases: &[(usize, usize, bool, &[i32], bool)] = &[
        (16, 48, true, &[0, 1, 2, 3], false),
        (16, 32, false, &[0, 2, 5], true),
    ];

    for &(hk, hv, tiled_heads, roffs, use_2d_inputs) in direct_cases {
        let num_lanes = roffs.len() - 1;
        let t_tot = roffs[num_lanes] as usize;
        let w = (2 * hk + hv) * D;
        let z_dim = hv * D;
        let tag = format!("direct(hk={hk},hv={hv},L={num_lanes},2d={use_2d_inputs})");

        let qkv_v: Vec<f32> = (0..t_tot * w)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let z_v: Vec<f32> = (0..t_tot * z_dim)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let a_v: Vec<f32> = (0..t_tot * hv)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let b_v: Vec<f32> = (0..t_tot * hv)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let conv_w_v: Vec<f32> = (0..w * KC).map(|_| rng.uniform(-0.2, 0.2)).collect();
        let scale_v: Vec<f32> = (0..hv).map(|_| rng.uniform(-0.5, -0.05)).collect();
        let dt_v: Vec<f32> = (0..hv).map(|_| rng.uniform(-0.3, 0.3)).collect();
        let norm_w_v: Vec<f32> = (0..D).map(|_| rng.uniform(0.7, 1.3)).collect();
        let conv_in_v: Vec<f32> = (0..num_lanes * HIST * w)
            .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
            .collect();

        let (qkv, z, a, b) = if use_2d_inputs {
            (
                bf16_array(&qkv_v, &[t_tot as i64, w as i64]),
                bf16_array(&z_v, &[t_tot as i64, z_dim as i64]),
                bf16_array(&a_v, &[t_tot as i64, hv as i64]),
                bf16_array(&b_v, &[t_tot as i64, hv as i64]),
            )
        } else {
            (
                bf16_array(&qkv_v, &[1, t_tot as i64, w as i64]),
                bf16_array(&z_v, &[1, t_tot as i64, z_dim as i64]),
                bf16_array(&a_v, &[1, t_tot as i64, hv as i64]),
                bf16_array(&b_v, &[1, t_tot as i64, hv as i64]),
            )
        };
        let conv_w = MxArray::from_float32(&conv_w_v, &[w as i64, KC as i64]).unwrap();
        let scale = MxArray::from_float32(&scale_v, &[hv as i64]).unwrap();
        let dt = MxArray::from_float32(&dt_v, &[hv as i64]).unwrap();
        let norm_w = MxArray::from_float32(&norm_w_v, &[D as i64]).unwrap();
        let conv_in = bf16_array(&conv_in_v, &[num_lanes as i64, HIST as i64, w as i64]);
        let roff_arr = MxArray::from_int32(roffs, &[roffs.len() as i64]).unwrap();

        let state_ins: Vec<MxArray> = (0..num_lanes)
            .map(|_| {
                let sv: Vec<f32> = (0..hv * D * D).map(|_| rng.uniform(-0.3, 0.3)).collect();
                let s = MxArray::from_float32(&sv, &[1, hv as i64, D as i64, D as i64]).unwrap();
                s.eval();
                s
            })
            .collect();
        let state_in_bits: Vec<Vec<u32>> = state_ins.iter().map(&f32_bits).collect();
        let state_in_ptrs: Vec<*const std::ffi::c_void> =
            state_ins.iter().map(MxArray::buffer_ptr).collect();
        for (l, &p) in state_in_ptrs.iter().enumerate() {
            assert!(!p.is_null(), "{tag} lane {l}: evaluated state_in ptr null");
        }

        let state_batch = MxArray::concatenate_many(state_ins.iter().collect(), Some(0)).unwrap();
        let (ref_out, ref_next_states, ref_next_conv) = gdn_verify_batch_direct_cuda(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &state_batch,
            &conv_in,
            &roff_arr,
            EPS,
            tiled_heads,
        )
        .unwrap()
        .expect("reference gdn_verify_batch_direct_cuda admitted");
        let ref_out_bits = ref_out.to_uint16_native().unwrap();
        let ref_conv_bits = ref_next_conv.to_uint16_native().unwrap();
        let ref_state_bits: Vec<Vec<u32>> = (0..num_lanes)
            .map(|l| {
                let sl = ref_next_states
                    .slice_axis(0, l as i64, l as i64 + 1)
                    .unwrap();
                f32_bits(&sl)
            })
            .collect();

        // A. Shared inputs (`Arc::strong_count == 2`): fresh allocation + shared inputs untouched.
        let GdnDirectLanesOutcome::Ready {
            out: got_out,
            next_states: got_states,
            next_convs: got_conv,
        } = gdn_verify_batch_direct_lanes_cuda(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            state_ins.clone(),
            &conv_in,
            &roff_arr,
            EPS,
            tiled_heads,
        )
        .unwrap()
        else {
            panic!("gdn_verify_batch_direct_lanes_cuda (shared) not admitted");
        };
        assert_eq!(
            got_out.to_uint16_native().unwrap(),
            ref_out_bits,
            "{tag} shared out 0-ULP mismatch"
        );
        assert_eq!(
            got_conv.to_uint16_native().unwrap(),
            ref_conv_bits,
            "{tag} shared conv 0-ULP mismatch"
        );
        for l in 0..num_lanes {
            got_states[l].eval();
            let got_ptr = got_states[l].buffer_ptr();
            assert!(!got_ptr.is_null(), "{tag} shared lane {l}: ptr null");
            assert_ne!(
                got_ptr, state_in_ptrs[l],
                "{tag} shared lane {l}: MUST allocate fresh state buffer"
            );
            assert_eq!(
                f32_bits(&got_states[l]),
                ref_state_bits[l],
                "{tag} shared lane {l}: state_out 0-ULP mismatch"
            );
            assert_eq!(
                f32_bits(&state_ins[l]),
                state_in_bits[l],
                "{tag} shared lane {l}: shared state_in was mutated!"
            );
        }

        // B. Uniquely owned device-resident inputs (consumed by value): exact GPU buffer reuse (0 alloc) + 0-ULP parity.
        let (owned_ptrs, don_out, don_states, don_conv) = {
            let owned_states: Vec<MxArray> = state_ins
                .iter()
                .map(|s| {
                    let c = s.deep_copy().unwrap();
                    c.eval();
                    c
                })
                .collect();
            mlx_core::array::synchronize();
            let ptrs: Vec<*const std::ffi::c_void> =
                owned_states.iter().map(MxArray::buffer_ptr).collect();
            let GdnDirectLanesOutcome::Ready {
                out,
                next_states,
                next_convs,
            } = gdn_verify_batch_direct_lanes_cuda(
                &qkv,
                &z,
                &a,
                &b,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                owned_states,
                &conv_in,
                &roff_arr,
                EPS,
                tiled_heads,
            )
            .unwrap()
            else {
                panic!("gdn_verify_batch_direct_lanes_cuda (owned) not admitted");
            };
            (ptrs, out, next_states, next_convs)
        };
        assert_eq!(
            don_out.to_uint16_native().unwrap(),
            ref_out_bits,
            "{tag} owned out 0-ULP mismatch"
        );
        assert_eq!(
            don_conv.to_uint16_native().unwrap(),
            ref_conv_bits,
            "{tag} owned conv 0-ULP mismatch"
        );
        for l in 0..num_lanes {
            don_states[l].eval();
            assert_eq!(
                don_states[l].buffer_ptr(),
                owned_ptrs[l],
                "{tag} owned lane {l}: MUST reuse exact GPU buffer in-place"
            );
            assert_eq!(
                f32_bits(&don_states[l]),
                ref_state_bits[l],
                "{tag} owned lane {l}: state_out 0-ULP mismatch"
            );
        }

        // C. Mixed ownership (lane 0 uniquely owned -> in-place, remaining lanes cloned -> preserved).
        let mixed_owned: Vec<MxArray> = state_ins
            .iter()
            .map(|s| {
                let c = s.deep_copy().unwrap();
                c.eval();
                c
            })
            .collect();
        mlx_core::array::synchronize();
        let mixed_ptrs: Vec<*const std::ffi::c_void> =
            mixed_owned.iter().map(MxArray::buffer_ptr).collect();
        let preserved_snapshots: Vec<Option<MxArray>> = (0..num_lanes)
            .map(|l| (l > 0).then(|| mixed_owned[l].clone()))
            .collect();
        let GdnDirectLanesOutcome::Ready {
            out: mix_out,
            next_states: mix_states,
            next_convs: mix_conv,
        } = gdn_verify_batch_direct_lanes_cuda(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            mixed_owned,
            &conv_in,
            &roff_arr,
            EPS,
            tiled_heads,
        )
        .unwrap()
        else {
            panic!("gdn_verify_batch_direct_lanes_cuda (mixed) not admitted");
        };
        assert_eq!(
            mix_out.to_uint16_native().unwrap(),
            ref_out_bits,
            "{tag} mixed out 0-ULP mismatch"
        );
        assert_eq!(
            mix_conv.to_uint16_native().unwrap(),
            ref_conv_bits,
            "{tag} mixed conv 0-ULP mismatch"
        );
        for l in 0..num_lanes {
            mix_states[l].eval();
            let mix_ptr = mix_states[l].buffer_ptr();
            if l == 0 {
                assert_eq!(
                    mix_ptr, mixed_ptrs[0],
                    "{tag} mixed lane 0: uniquely owned MUST reuse exact GPU buffer in-place"
                );
            } else {
                assert_ne!(
                    mix_ptr, mixed_ptrs[l],
                    "{tag} mixed lane {l}: shared MUST allocate fresh buffer"
                );
                assert_eq!(
                    f32_bits(preserved_snapshots[l].as_ref().unwrap()),
                    state_in_bits[l],
                    "{tag} mixed lane {l}: preserved snapshot was mutated!"
                );
            }
            assert_eq!(
                f32_bits(&mix_states[l]),
                ref_state_bits[l],
                "{tag} mixed lane {l}: state_out 0-ULP mismatch"
            );
        }
    }

    // Part 2: Deferred mode (`gdn_verify_batch_deferred_lanes_cuda`) with 3 lanes:
    //   lane 0 active (prev_keep=2), lane 1 inactive (prev_keep=0), lane 2 active (prev_keep=3).
    //   The borrowed deferred entrypoint is strictly non-mutating: active lanes always
    //   allocate fresh buffers and preserve `state_ins`, while inactive lane 1 aliases read-only.
    {
        let hk = 16usize;
        let hv = 48usize;
        let num_lanes = 3usize;
        let w = (2 * hk + hv) * D;
        let z_dim = hv * D;
        let roffs = [0i32, 2, 4, 7];
        let t_tot = 7usize;
        let proffs = [0i32, 3, 3, 7];
        let p_tot = 7usize;
        let pkeeps = [2i32, 0, 3];
        let active_prev_mask = 0b101u32;
        let tag = "deferred(hk=16,hv=48,L=3)";

        let qkv_v: Vec<f32> = (0..t_tot * w)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let z_v: Vec<f32> = (0..t_tot * z_dim)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let a_v: Vec<f32> = (0..t_tot * hv)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let b_v: Vec<f32> = (0..t_tot * hv)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let conv_w_v: Vec<f32> = (0..w * KC).map(|_| rng.uniform(-0.2, 0.2)).collect();
        let scale_v: Vec<f32> = (0..hv).map(|_| rng.uniform(-0.5, -0.05)).collect();
        let dt_v: Vec<f32> = (0..hv).map(|_| rng.uniform(-0.3, 0.3)).collect();
        let norm_w_v: Vec<f32> = (0..D).map(|_| rng.uniform(0.7, 1.3)).collect();
        let conv_in_v: Vec<f32> = (0..num_lanes * HIST * w)
            .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
            .collect();
        let pqkv_v: Vec<f32> = (0..p_tot * w)
            .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
            .collect();
        let pk_v: Vec<f32> = (0..p_tot * hk * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let pv_v: Vec<f32> = (0..p_tot * hv * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let pg_v: Vec<f32> = (0..p_tot * hv).map(|_| rng.uniform(0.7, 0.99)).collect();
        let pb_v: Vec<f32> = (0..p_tot * hv).map(|_| rng.uniform(0.05, 0.5)).collect();

        let qkv = bf16_array(&qkv_v, &[t_tot as i64, w as i64]);
        let z = bf16_array(&z_v, &[t_tot as i64, z_dim as i64]);
        let a = bf16_array(&a_v, &[t_tot as i64, hv as i64]);
        let b = bf16_array(&b_v, &[t_tot as i64, hv as i64]);
        let conv_w = MxArray::from_float32(&conv_w_v, &[w as i64, KC as i64]).unwrap();
        let scale = MxArray::from_float32(&scale_v, &[hv as i64]).unwrap();
        let dt = MxArray::from_float32(&dt_v, &[hv as i64]).unwrap();
        let norm_w = MxArray::from_float32(&norm_w_v, &[D as i64]).unwrap();
        let conv_in = bf16_array(&conv_in_v, &[num_lanes as i64, HIST as i64, w as i64]);
        let prev_qkv = bf16_array(&pqkv_v, &[p_tot as i64, w as i64]);
        let prev_k = bf16_array(&pk_v, &[p_tot as i64, hk as i64, D as i64]);
        let prev_v = bf16_array(&pv_v, &[p_tot as i64, hv as i64, D as i64]);
        let prev_g = MxArray::from_float32(&pg_v, &[p_tot as i64, hv as i64]).unwrap();
        let prev_beta = MxArray::from_float32(&pb_v, &[p_tot as i64, hv as i64]).unwrap();
        let roff_arr = MxArray::from_int32(&roffs, &[roffs.len() as i64]).unwrap();
        let proff_arr = MxArray::from_int32(&proffs, &[proffs.len() as i64]).unwrap();
        let pkeep_arr = MxArray::from_int32(&pkeeps, &[pkeeps.len() as i64]).unwrap();

        let state_ins: Vec<MxArray> = (0..num_lanes)
            .map(|_| {
                let sv: Vec<f32> = (0..hv * D * D).map(|_| rng.uniform(-0.3, 0.3)).collect();
                let s = MxArray::from_float32(&sv, &[1, hv as i64, D as i64, D as i64]).unwrap();
                s.eval();
                s
            })
            .collect();
        let state_in_bits: Vec<Vec<u32>> = state_ins.iter().map(&f32_bits).collect();
        let state_in_ptrs: Vec<*const std::ffi::c_void> =
            state_ins.iter().map(MxArray::buffer_ptr).collect();

        // Cross-check settled `(state_out, conv_out)` against `gdn_replay_settle_cuda`.
        let state_batch = MxArray::concatenate_many(state_ins.iter().collect(), Some(0)).unwrap();
        let (settle_s, settle_c) = gdn_replay_settle_cuda(
            &state_batch,
            &conv_in,
            &prev_qkv,
            &prev_k,
            &prev_v,
            &prev_g,
            &prev_beta,
            &proff_arr,
            &pkeep_arr,
            true,
        )
        .unwrap()
        .expect("gdn_replay_settle_cuda admitted");
        let settle_conv_bits = settle_c.to_uint16_native().unwrap();
        let settle_state_bits: Vec<Vec<u32>> = (0..num_lanes)
            .map(|l| {
                let sl = settle_s.slice_axis(0, l as i64, l as i64 + 1).unwrap();
                f32_bits(&sl)
            })
            .collect();

        let s_refs: Vec<&MxArray> = state_ins.iter().collect();
        let base = gdn_verify_batch_deferred_lanes_cuda(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &s_refs,
            &conv_in,
            &prev_qkv,
            &prev_k,
            &prev_v,
            &prev_g,
            &prev_beta,
            &roff_arr,
            &proff_arr,
            &pkeep_arr,
            active_prev_mask,
            EPS,
            true,
        )
        .unwrap()
        .expect("gdn_verify_batch_deferred_lanes_cuda admitted");
        assert_eq!(
            base.conv_out.to_uint16_native().unwrap(),
            settle_conv_bits,
            "{tag} conv_out mismatch vs replay_settle"
        );
        for l in 0..num_lanes {
            base.state_outs[l].eval();
            let got_ptr = base.state_outs[l].buffer_ptr();
            if (active_prev_mask & (1u32 << l)) != 0 {
                assert_ne!(
                    got_ptr, state_in_ptrs[l],
                    "{tag} active lane {l}: borrowed deferred MUST allocate fresh buffer"
                );
            } else {
                assert_eq!(
                    got_ptr, state_in_ptrs[l],
                    "{tag} inactive lane {l}: MUST alias state_in read-only"
                );
            }
            assert_eq!(
                f32_bits(&base.state_outs[l]),
                settle_state_bits[l],
                "{tag} lane {l}: state_out mismatch vs replay_settle"
            );
            assert_eq!(
                f32_bits(&state_ins[l]),
                state_in_bits[l],
                "{tag} lane {l}: borrowed state_in was mutated!"
            );
        }
    }
}

/// Regression tests for native MLX state donation safety & chained multi-step reuse
/// in `gdn_verify_batch_direct_lanes_cuda`:
/// - (a) Retained evaluated native view (`s0.reshape(&[-1])`): even when `s0` is moved
///   by value with unique Rust `Arc`, the shared native `array::Data` buffer MUST NOT
///   be donated in-place and `view` must remain bit-for-bit untouched.
/// - (b) Retained pre-construction lazy consumer (`s0.add(&one)`): even when `s0` is
///   moved by value with unique Rust `Arc`, the shared native `ArrayDesc` MUST NOT be
///   donated in-place and `lazy` must evaluate to original `s0 + 1` bit-for-bit.
/// - (c) Post-construction lazy consumer (`s0_later = s0.clone()` before handoff, then
///   `lazy_after = s0_later.add(&one)` AFTER graph construction): retaining any handle
///   to attach a later consumer keeps `Arc::strong_count == 2`, forcing allocation so
///   evaluating the GDN step first leaves `lazy_after` bit-for-bit equal to `s0 + 1`.
/// - (d) Chained multi-step decode (`step1 -> eval -> step2 -> eval`): after
///   evaluating multi-output `step1` and dropping old handles, consuming `step1_s0`
///   into `step2` MUST donate and reuse `step1`'s exact `storage_ptr()`.
#[test]
fn qwen4_gdn_verify_batch_lanes_cuda_native_aliasing_and_chained_donation() {
    if !cuda_available() {
        return;
    }
    const D: usize = 128;
    const HIST: usize = 3;
    const KC: usize = HIST + 1;
    const EPS: f64 = 1e-6;
    const HK: usize = 16;
    const HV: usize = 32;
    const W: usize = (2 * HK + HV) * D;
    const Z_DIM: usize = HV * D;
    const T_TOT: usize = 2;

    let mut rng = Rng::new(0xA11A_5ED0);
    let f32_bits = |arr: &MxArray| -> Vec<u32> {
        arr.to_float32()
            .unwrap()
            .iter()
            .copied()
            .map(f32::to_bits)
            .collect()
    };

    let make_step_inputs = |rng: &mut Rng| {
        let qkv_v: Vec<f32> = (0..T_TOT * W)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let z_v: Vec<f32> = (0..T_TOT * Z_DIM)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let a_v: Vec<f32> = (0..T_TOT * HV)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let b_v: Vec<f32> = (0..T_TOT * HV)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        (
            bf16_array(&qkv_v, &[T_TOT as i64, W as i64]),
            bf16_array(&z_v, &[T_TOT as i64, Z_DIM as i64]),
            bf16_array(&a_v, &[T_TOT as i64, HV as i64]),
            bf16_array(&b_v, &[T_TOT as i64, HV as i64]),
        )
    };

    let (qkv1, z1, a1, b1) = make_step_inputs(&mut rng);
    let (qkv2, z2, a2, b2) = make_step_inputs(&mut rng);
    let conv_w = MxArray::from_float32(
        &(0..W * KC)
            .map(|_| rng.uniform(-0.2, 0.2))
            .collect::<Vec<_>>(),
        &[W as i64, KC as i64],
    )
    .unwrap();
    let scale = MxArray::from_float32(
        &(0..HV)
            .map(|_| rng.uniform(-0.5, -0.05))
            .collect::<Vec<_>>(),
        &[HV as i64],
    )
    .unwrap();
    let dt = MxArray::from_float32(
        &(0..HV).map(|_| rng.uniform(-0.3, 0.3)).collect::<Vec<_>>(),
        &[HV as i64],
    )
    .unwrap();
    let norm_w = MxArray::from_float32(
        &(0..D).map(|_| rng.uniform(0.7, 1.3)).collect::<Vec<_>>(),
        &[D as i64],
    )
    .unwrap();
    let conv_in = bf16_array(
        &(0..HIST * W)
            .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
            .collect::<Vec<_>>(),
        &[1, HIST as i64, W as i64],
    );
    let roff_arr = MxArray::from_int32(&[0, T_TOT as i32], &[2]).unwrap();

    let s0_vals: Vec<f32> = (0..HV * D * D).map(|_| rng.uniform(-0.3, 0.3)).collect();
    let s0_ref_bits: Vec<u32> = s0_vals.iter().copied().map(f32::to_bits).collect();
    let s0_plus_one_bits: Vec<u32> = s0_vals.iter().map(|&v| (v + 1.0f32).to_bits()).collect();
    let make_fresh_s0 = || {
        let s = MxArray::from_float32(&s0_vals, &[1, HV as i64, D as i64, D as i64]).unwrap();
        // Materialize in device VRAM via GPU copy so `s` is device-resident on
        // both unified and discrete GPUs (`from_float32` may leave a managed buffer).
        let dev = s.deep_copy().unwrap();
        dev.eval();
        mlx_core::array::synchronize();
        dev
    };

    // Reference 2-step outputs (shared clones prevent donation).
    let ref_s0 = make_fresh_s0();
    let GdnDirectLanesOutcome::Ready {
        out: ref_out1,
        next_states: ref_states1,
        next_convs: ref_conv1,
    } = gdn_verify_batch_direct_lanes_cuda(
        &qkv1,
        &z1,
        &a1,
        &b1,
        &conv_w,
        &scale,
        &dt,
        &norm_w,
        vec![ref_s0.clone()],
        &conv_in,
        &roff_arr,
        EPS,
        true,
    )
    .unwrap()
    else {
        panic!("reference step1 not admitted");
    };
    let ref_out1_bits = ref_out1.to_uint16_native().unwrap();
    let ref_conv1_bits = ref_conv1.to_uint16_native().unwrap();
    let ref_state1_bits = f32_bits(&ref_states1[0]);

    let GdnDirectLanesOutcome::Ready {
        out: ref_out2,
        next_states: ref_states2,
        next_convs: ref_conv2,
    } = gdn_verify_batch_direct_lanes_cuda(
        &qkv2,
        &z2,
        &a2,
        &b2,
        &conv_w,
        &scale,
        &dt,
        &norm_w,
        vec![ref_states1[0].clone()],
        &ref_conv1,
        &roff_arr,
        EPS,
        true,
    )
    .unwrap()
    else {
        panic!("reference step2 not admitted");
    };
    let ref_out2_bits = ref_out2.to_uint16_native().unwrap();
    let ref_conv2_bits = ref_conv2.to_uint16_native().unwrap();
    let ref_state2_bits = f32_bits(&ref_states2[0]);

    // (a) Retained evaluated native view (`reshape`) while `s0` is moved by value.
    {
        let s0 = make_fresh_s0();
        let s0_ptr = s0.buffer_ptr();
        assert!(!s0_ptr.is_null());
        let view = s0.reshape(&[-1]).unwrap();
        view.eval();
        mlx_core::array::synchronize();
        assert_eq!(
            view.buffer_ptr(),
            s0_ptr,
            "evaluated reshape view must alias s0's native storage buffer"
        );

        let GdnDirectLanesOutcome::Ready {
            out,
            next_states,
            next_convs: next_conv,
        } = gdn_verify_batch_direct_lanes_cuda(
            &qkv1,
            &z1,
            &a1,
            &b1,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            vec![s0],
            &conv_in,
            &roff_arr,
            EPS,
            true,
        )
        .unwrap()
        else {
            panic!("evaluated-view case not admitted");
        };
        assert_eq!(
            out.to_uint16_native().unwrap(),
            ref_out1_bits,
            "evaluated-view case: out mismatch"
        );
        assert_eq!(
            next_conv.to_uint16_native().unwrap(),
            ref_conv1_bits,
            "evaluated-view case: conv mismatch"
        );
        next_states[0].eval();
        assert_ne!(
            next_states[0].buffer_ptr(),
            s0_ptr,
            "evaluated-view case: MUST NOT donate buffer still shared with evaluated view"
        );
        assert_eq!(
            f32_bits(&next_states[0]),
            ref_state1_bits,
            "evaluated-view case: state_out mismatch"
        );
        assert_eq!(
            f32_bits(&view),
            s0_ref_bits,
            "evaluated-view case: retained view bytes were corrupted!"
        );
    }

    // (b) Retained pre-construction lazy consumer (`s0.add(&one)`) while `s0` is moved by value.
    {
        let s0 = make_fresh_s0();
        let s0_ptr = s0.buffer_ptr();
        assert!(!s0_ptr.is_null());
        let one = MxArray::from_float32(&[1.0f32], &[1]).unwrap();
        one.eval();
        let lazy = s0.add(&one).unwrap();

        let GdnDirectLanesOutcome::Ready {
            out,
            next_states,
            next_convs: next_conv,
        } = gdn_verify_batch_direct_lanes_cuda(
            &qkv1,
            &z1,
            &a1,
            &b1,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            vec![s0],
            &conv_in,
            &roff_arr,
            EPS,
            true,
        )
        .unwrap()
        else {
            panic!("lazy-consumer case not admitted");
        };
        // Evaluate GDN outputs FIRST so an erroneous in-place mutation would
        // clobber `s0`'s buffer before `lazy` ever executes.
        assert_eq!(
            out.to_uint16_native().unwrap(),
            ref_out1_bits,
            "lazy-consumer case: out mismatch"
        );
        assert_eq!(
            next_conv.to_uint16_native().unwrap(),
            ref_conv1_bits,
            "lazy-consumer case: conv mismatch"
        );
        next_states[0].eval();
        assert_ne!(
            next_states[0].buffer_ptr(),
            s0_ptr,
            "lazy-consumer case: MUST NOT donate buffer still referenced by lazy graph consumer"
        );
        assert_eq!(
            f32_bits(&next_states[0]),
            ref_state1_bits,
            "lazy-consumer case: state_out mismatch"
        );
        assert_eq!(
            f32_bits(&lazy),
            s0_plus_one_bits,
            "lazy-consumer case: retained lazy consumer observed mutated state!"
        );
    }

    // (c) Post-construction lazy consumer: retaining a clone (`s0_later`) to build
    // a lazy op AFTER graph construction keeps `Arc::strong_count == 2` during handoff,
    // forcing fresh allocation so evaluation order cannot alter `lazy_after`.
    {
        let s0 = make_fresh_s0();
        let s0_ptr = s0.buffer_ptr();
        assert!(!s0_ptr.is_null());
        let s0_later = s0.clone();
        let one = MxArray::from_float32(&[1.0f32], &[1]).unwrap();
        one.eval();

        let GdnDirectLanesOutcome::Ready {
            out,
            next_states,
            next_convs: next_conv,
        } = gdn_verify_batch_direct_lanes_cuda(
            &qkv1,
            &z1,
            &a1,
            &b1,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            vec![s0],
            &conv_in,
            &roff_arr,
            EPS,
            true,
        )
        .unwrap()
        else {
            panic!("post-construction lazy-consumer case not admitted");
        };
        // Attach the lazy consumer AFTER graph construction and drop `s0_later`
        // before evaluating GDN outputs first.
        let lazy_after = s0_later.add(&one).unwrap();
        drop(s0_later);

        assert_eq!(
            out.to_uint16_native().unwrap(),
            ref_out1_bits,
            "post-construction lazy case: out mismatch"
        );
        assert_eq!(
            next_conv.to_uint16_native().unwrap(),
            ref_conv1_bits,
            "post-construction lazy case: conv mismatch"
        );
        next_states[0].eval();
        assert_ne!(
            next_states[0].buffer_ptr(),
            s0_ptr,
            "post-construction lazy case: MUST NOT donate when caller retained a clone"
        );
        assert_eq!(
            f32_bits(&next_states[0]),
            ref_state1_bits,
            "post-construction lazy case: state_out mismatch"
        );
        assert_eq!(
            f32_bits(&lazy_after),
            s0_plus_one_bits,
            "post-construction lazy case: later lazy consumer observed mutated state!"
        );
    }

    // (d) Chained multi-step decode: step1 -> eval -> synchronize (drain completion worker)
    // -> drop old refs -> step2 -> eval MUST donate in-place on BOTH step1 and step2!
    {
        let init_s0 = make_fresh_s0();
        let init_ptr = init_s0.buffer_ptr();
        assert!(!init_ptr.is_null());

        let GdnDirectLanesOutcome::Ready {
            out: step1_out,
            next_states: mut step1_states,
            next_convs: step1_conv,
        } = gdn_verify_batch_direct_lanes_cuda(
            &qkv1,
            &z1,
            &a1,
            &b1,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            vec![init_s0],
            &conv_in,
            &roff_arr,
            EPS,
            true,
        )
        .unwrap()
        else {
            panic!("chained step1 not admitted");
        };
        assert_eq!(
            step1_out.to_uint16_native().unwrap(),
            ref_out1_bits,
            "chained step1: out mismatch"
        );
        assert_eq!(
            step1_conv.to_uint16_native().unwrap(),
            ref_conv1_bits,
            "chained step1: conv mismatch"
        );
        step1_states[0].eval();
        drop(step1_out);
        // Drain CUDA completion worker so temporary eval references are released
        // deterministically before constructing step2.
        mlx_core::array::synchronize();
        let step1_ptr = step1_states[0].buffer_ptr();
        assert_eq!(
            step1_ptr, init_ptr,
            "chained step1: MUST donate initial device state buffer in-place"
        );

        let step1_s0 = step1_states.pop().unwrap();
        let GdnDirectLanesOutcome::Ready {
            out: step2_out,
            next_states: step2_states,
            next_convs: step2_conv,
        } = gdn_verify_batch_direct_lanes_cuda(
            &qkv2,
            &z2,
            &a2,
            &b2,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            vec![step1_s0],
            &step1_conv,
            &roff_arr,
            EPS,
            true,
        )
        .unwrap()
        else {
            panic!("chained step2 not admitted");
        };
        assert_eq!(
            step2_out.to_uint16_native().unwrap(),
            ref_out2_bits,
            "chained step2: out mismatch"
        );
        assert_eq!(
            step2_conv.to_uint16_native().unwrap(),
            ref_conv2_bits,
            "chained step2: conv mismatch"
        );
        step2_states[0].eval();
        assert_eq!(
            step2_states[0].buffer_ptr(),
            step1_ptr,
            "chained step2: MUST reuse step1's exact GPU buffer in-place after synchronize()"
        );
        assert_eq!(
            f32_bits(&step2_states[0]),
            ref_state2_bits,
            "chained step2: state_out mismatch"
        );
    }

    // (e) Host-migrated input (`to_float32()` moves buffer to unified/host memory,
    // `CudaBuffer::device == -1`):
    //   - On GPUs without concurrent managed access (e.g. Windows WDDM / discrete),
    //     step1 MUST promote pinned host memory into fresh device VRAM (`step1_ptr != host_ptr`).
    //   - On all CUDA GPUs (including concurrent managed access), step2 MUST then
    //     donate step1's buffer in-place (`step2_ptr == step1_ptr`) with 0-ULP parity.
    {
        let host_s0 = make_fresh_s0();
        let _ = host_s0.to_float32().unwrap();
        mlx_core::array::synchronize();
        let host_ptr = host_s0.buffer_ptr();
        assert!(!host_ptr.is_null());

        let GdnDirectLanesOutcome::Ready {
            out: step1_out,
            next_states: mut step1_states,
            next_convs: step1_conv,
        } = gdn_verify_batch_direct_lanes_cuda(
            &qkv1,
            &z1,
            &a1,
            &b1,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            vec![host_s0],
            &conv_in,
            &roff_arr,
            EPS,
            true,
        )
        .unwrap()
        else {
            panic!("host-migrated step1 not admitted");
        };
        assert_eq!(
            step1_out.to_uint16_native().unwrap(),
            ref_out1_bits,
            "host-migrated step1: out mismatch"
        );
        assert_eq!(
            step1_conv.to_uint16_native().unwrap(),
            ref_conv1_bits,
            "host-migrated step1: conv mismatch"
        );
        step1_states[0].eval();
        drop(step1_out);
        mlx_core::array::synchronize();
        let step1_ptr = step1_states[0].buffer_ptr();
        #[cfg(windows)]
        assert_ne!(
            step1_ptr, host_ptr,
            "host-migrated step1: MUST promote pinned host state into fresh device VRAM on WDDM"
        );
        #[cfg(not(windows))]
        let _ = host_ptr;

        let step1_s0 = step1_states.pop().unwrap();
        let GdnDirectLanesOutcome::Ready {
            out: step2_out,
            next_states: step2_states,
            next_convs: step2_conv,
        } = gdn_verify_batch_direct_lanes_cuda(
            &qkv2,
            &z2,
            &a2,
            &b2,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            vec![step1_s0],
            &step1_conv,
            &roff_arr,
            EPS,
            true,
        )
        .unwrap()
        else {
            panic!("host-migrated step2 not admitted");
        };
        assert_eq!(
            step2_out.to_uint16_native().unwrap(),
            ref_out2_bits,
            "host-migrated step2: out mismatch"
        );
        assert_eq!(
            step2_conv.to_uint16_native().unwrap(),
            ref_conv2_bits,
            "host-migrated step2: conv mismatch"
        );
        step2_states[0].eval();
        assert_eq!(
            step2_states[0].buffer_ptr(),
            step1_ptr,
            "host-migrated step2: MUST donate step1's promoted device buffer in-place"
        );
        assert_eq!(
            f32_bits(&step2_states[0]),
            ref_state2_bits,
            "host-migrated step2: state_out mismatch"
        );
    }
}

#[test]
fn qwen4_ple_gate_conv_cuda_ckpt_parity() {
    if !cuda_available() {
        return;
    }
    const H: usize = 2560;
    const HC: usize = 4;
    const W: usize = H * HC;
    const KEEP: usize = 9;
    const EPS: f32 = 1e-6;

    let mut rng = Rng::new(0x701e_c497_0001);
    let wk: Vec<f32> = (0..W).map(|_| rng.uniform(0.7, 1.3)).collect();
    let wq: Vec<f32> = (0..W).map(|_| rng.uniform(0.7, 1.3)).collect();
    let wc: Vec<f32> = (0..W).map(|_| rng.uniform(0.7, 1.3)).collect();
    let cw: Vec<f32> = (0..W * 4).map(|_| rng.uniform(-0.5, 0.5)).collect();

    let wk_f32 = MxArray::from_float32(&wk, &[W as i64]).unwrap();
    let wq_f32 = MxArray::from_float32(&wq, &[W as i64]).unwrap();
    let wc_f32 = MxArray::from_float32(&wc, &[W as i64]).unwrap();
    let cw_f32 = MxArray::from_float32(&cw, &[W as i64, 4]).unwrap();
    let wk_bf = bf16_array(&wk, &[W as i64]);
    let wq_bf = bf16_array(&wq, &[W as i64]);
    let wc_bf = bf16_array(&wc, &[W as i64]);
    let cw_bf = bf16_array(&cw, &[W as i64, 4]);

    // Test both `ckpt_row >= 9` (pure slice of `conv_in`) and `ckpt_row < 9`
    // (prepends trailing rows of `history` or zeros when `history = None`).
    for &(t_len, ckpt_row, has_hist, fuse_res, fp32_w) in &[
        (45usize, 32usize, true, true, true),
        (45, 32, false, false, false),
        (20, 4, true, true, true),
        (20, 4, false, true, true),
    ] {
        let w_off = if fp32_w { 0.0f32 } else { 1.0f32 };
        let x_v: Vec<f32> = (0..t_len * W)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let k_v: Vec<f32> = (0..t_len * W)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let v_v: Vec<f32> = (0..t_len * H)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let h_v: Vec<f32> = (0..KEEP * W)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();

        let x_arr = bf16_array(&x_v, &[1, t_len as i64, W as i64]);
        let k_arr = bf16_array(&k_v, &[1, t_len as i64, W as i64]);
        let v_arr = bf16_array(&v_v, &[1, t_len as i64, H as i64]);
        let h_arr = bf16_array(&h_v, &[KEEP as i64, W as i64]);
        let hist_opt = has_hist.then_some(&h_arr);

        let nw_k = if fp32_w { &wk_f32 } else { &wk_bf };
        let nw_q = if fp32_w { &wq_f32 } else { &wq_bf };
        let nw_c = if fp32_w { &wc_f32 } else { &wc_bf };
        let cw_a = if fp32_w { &cw_f32 } else { &cw_bf };

        let (got_x, got_next_h, got_ckpt_h) = ple_gate_conv_cuda_ckpt(
            &x_arr, &k_arr, &v_arr, nw_k, nw_q, nw_c, cw_a, hist_opt, EPS, w_off, fuse_res,
            ckpt_row,
        )
        .unwrap()
        .expect("ple_gate_conv_cuda_ckpt admitted");

        assert_eq!(
            got_x.shape().unwrap().as_ref(),
            &[1, t_len as i64, W as i64]
        );
        assert_eq!(
            got_next_h.shape().unwrap().as_ref(),
            &[KEEP as i64, W as i64]
        );
        assert_eq!(
            got_ckpt_h.shape().unwrap().as_ref(),
            &[KEEP as i64, W as i64]
        );

        // Two-pass reference: [0..ckpt_row] then [ckpt_row..t_len].
        let r = ckpt_row as i64;
        let t = t_len as i64;
        let x1 = x_arr.slice_axis(1, 0, r).unwrap();
        let k1 = k_arr.slice_axis(1, 0, r).unwrap();
        let v1 = v_arr.slice_axis(1, 0, r).unwrap();
        let (ref_x1, ref_ckpt_h) = ple_gate_conv_cuda(
            &x1, &k1, &v1, nw_k, nw_q, nw_c, cw_a, hist_opt, EPS, w_off, fuse_res,
        )
        .unwrap()
        .expect("ple_gate_conv_cuda pass 1 admitted");

        let x2 = x_arr.slice_axis(1, r, t).unwrap();
        let k2 = k_arr.slice_axis(1, r, t).unwrap();
        let v2 = v_arr.slice_axis(1, r, t).unwrap();
        let (ref_x2, ref_next_h) = ple_gate_conv_cuda(
            &x2,
            &k2,
            &v2,
            nw_k,
            nw_q,
            nw_c,
            cw_a,
            Some(&ref_ckpt_h),
            EPS,
            w_off,
            fuse_res,
        )
        .unwrap()
        .expect("ple_gate_conv_cuda pass 2 admitted");
        let ref_x = MxArray::concatenate(&ref_x1, &ref_x2, 1).unwrap();

        let tag = format!(
            "ple_ckpt(T={t_len},r={ckpt_row},hist={has_hist},res={fuse_res},fp32w={fp32_w})"
        );
        got_x.eval();
        got_next_h.eval();
        got_ckpt_h.eval();
        ref_x.eval();
        ref_next_h.eval();
        ref_ckpt_h.eval();

        assert_eq!(
            got_x.to_uint16_native().unwrap(),
            ref_x.to_uint16_native().unwrap(),
            "{tag}: out_x mismatch"
        );
        assert_eq!(
            got_next_h.to_uint16_native().unwrap(),
            ref_next_h.to_uint16_native().unwrap(),
            "{tag}: next_hist mismatch"
        );
        assert_eq!(
            got_ckpt_h.to_uint16_native().unwrap(),
            ref_ckpt_h.to_uint16_native().unwrap(),
            "{tag}: ckpt_hist mismatch"
        );

        // Out-of-bounds checkpoint rows must return Ok(None).
        assert!(
            ple_gate_conv_cuda_ckpt(
                &x_arr, &k_arr, &v_arr, nw_k, nw_q, nw_c, cw_a, hist_opt, EPS, w_off, fuse_res, 0,
            )
            .unwrap()
            .is_none()
        );
        assert!(
            ple_gate_conv_cuda_ckpt(
                &x_arr, &k_arr, &v_arr, nw_k, nw_q, nw_c, cw_a, hist_opt, EPS, w_off, fuse_res,
                t_len,
            )
            .unwrap()
            .is_none()
        );
    }
}

#[test]
fn qwen4_gdn_cuda_ckpt_parity() {
    if !cuda_available() {
        return;
    }
    const D: usize = 128;
    const HK: usize = 16;
    const HV: usize = 32;
    const EPS: f32 = 1e-6;

    let mut rng = Rng::new(0x6d4c_c497_0002);
    let make_l2_vec = |rng: &mut Rng, count: usize, scale: f32| -> Vec<f32> {
        let mut out = vec![0.0f32; count * D];
        for i in 0..count {
            let mut sq = 0.0f64;
            for d in 0..D {
                let val = rng.uniform(-1.0, 1.0);
                out[i * D + d] = val;
                sq += (val as f64) * (val as f64);
            }
            let inv = scale / (sq.sqrt() as f32 + 1e-6);
            for d in 0..D {
                out[i * D + d] = f32_round_bf16(out[i * D + d] * inv);
            }
        }
        out
    };
    let f32_bits = |arr: &MxArray| -> Vec<u32> {
        arr.eval();
        arr.to_float32()
            .unwrap()
            .iter()
            .copied()
            .map(f32::to_bits)
            .collect()
    };

    // Cover:
    // - r=64, t=80 (r % 64 == 0, single FLA64 `prefill_chain_gated_cap_with_gate`)
    // - r=96, t=115 (r % 64 == 32, split FLA64 + prefill_chain_gated tail)
    // - r=96, t=104 (r % 64 == 32, split FLA64 + fused_step tail <= 16)
    // - r=32, t=48 (t < 64, single `prefill_chain_gated_cap_with_gate`)
    for &(r, t, tiled) in &[
        (64usize, 80usize, true),
        (64, 80, false),
        (96, 115, true),
        (96, 115, false),
        (96, 104, true),
        (32, 48, true),
    ] {
        let q = make_l2_vec(&mut rng, t * HK, (D as f32).powf(-0.5));
        let k = make_l2_vec(&mut rng, t * HK, 1.0);
        let v: Vec<f32> = (0..t * HV * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let g: Vec<f32> = (0..t * HV).map(|_| rng.uniform(0.8, 0.99)).collect();
        let beta: Vec<f32> = (0..t * HV).map(|_| rng.uniform(0.05, 0.7)).collect();
        let z: Vec<f32> = (0..t * HV * D)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let state0: Vec<f32> = (0..HV * D * D).map(|_| rng.uniform(-0.15, 0.15)).collect();
        let w_f32: Vec<f32> = (0..D).map(|_| rng.uniform(0.7, 1.3)).collect();

        let qa = bf16_array(&q, &[1, t as i64, HK as i64, D as i64]);
        let ka = bf16_array(&k, &[1, t as i64, HK as i64, D as i64]);
        let va = bf16_array(&v, &[1, t as i64, HV as i64, D as i64]);
        let ga = MxArray::from_float32(&g, &[1, t as i64, HV as i64]).unwrap();
        let ba = MxArray::from_float32(&beta, &[1, t as i64, HV as i64]).unwrap();
        // Use 4D z `[1, t, HV, D]` matching `Decoder::gdn_projections`.
        let za = bf16_array(&z, &[1, t as i64, HV as i64, D as i64]);
        let sa = MxArray::from_float32(&state0, &[1, HV as i64, D as i64, D as i64]).unwrap();
        let wa = MxArray::from_float32(&w_f32, &[D as i64]).unwrap();

        let r_i64 = r as i64;
        let t_i64 = t as i64;
        let slice_half = |start: i64, end: i64| {
            (
                qa.slice_axis(1, start, end).unwrap(),
                ka.slice_axis(1, start, end).unwrap(),
                va.slice_axis(1, start, end).unwrap(),
                ga.slice_axis(1, start, end).unwrap(),
                ba.slice_axis(1, start, end).unwrap(),
                za.slice_axis(1, start, end).unwrap(),
            )
        };

        // Two-pass reference: [0..r] then [r..t] via `prefill_chain_gated_with_gate`.
        let (q1, k1, v1, g1, b1, z1) = slice_half(0, r_i64);
        let (ref_y1, ref_cap) = gdn_hooks::prefill_chain_gated_with_gate(
            &q1, &k1, &v1, &g1, &b1, &sa, &z1, &wa, EPS, tiled, true,
        )
        .unwrap()
        .expect("gdn pass 1 admitted");
        let (q2, k2, v2, g2, b2, z2) = slice_half(r_i64, t_i64);
        let (ref_y2, ref_s) = gdn_hooks::prefill_chain_gated_with_gate(
            &q2, &k2, &v2, &g2, &b2, &ref_cap, &z2, &wa, EPS, tiled, true,
        )
        .unwrap()
        .expect("gdn pass 2 admitted");
        let ref_y = MxArray::concatenate_many(vec![&ref_y1, &ref_y2], Some(1)).unwrap();

        // Dispatch mirrors `Decoder::cuda_gdn_batch` checkpoint logic:
        // Case 1 (`r % 64 == 0 || t < 64`): single `prefill_chain_gated_cap_with_gate`.
        // Case 2 (`r % 64 != 0 && t >= 64`): split along axis 1 keeping FLA64 active.
        let (got_y, got_s, got_cap) = if r.is_multiple_of(64) || t < 64 {
            gdn_hooks::prefill_chain_gated_cap_with_gate(
                &qa, &ka, &va, &ga, &ba, &sa, &za, &wa, EPS, tiled, true, r as i32,
            )
            .unwrap()
            .expect("gdn prefill_chain_gated_cap_with_gate admitted")
        } else {
            let (y1, cap_s) = if r <= 16 {
                gdn_hooks::fused_step_with_gate(
                    &q1, &k1, &v1, &g1, &b1, &sa, &z1, &wa, EPS, tiled, true, None,
                )
                .unwrap()
                .expect("gdn split half1 fused_step admitted")
            } else {
                gdn_hooks::prefill_chain_gated_with_gate(
                    &q1, &k1, &v1, &g1, &b1, &sa, &z1, &wa, EPS, tiled, true,
                )
                .unwrap()
                .expect("gdn split half1 prefill_chain admitted")
            };
            let rem = t - r;
            let (y2, end_s) = if rem <= 16 {
                gdn_hooks::fused_step_with_gate(
                    &q2, &k2, &v2, &g2, &b2, &cap_s, &z2, &wa, EPS, tiled, true, None,
                )
                .unwrap()
                .expect("gdn split half2 fused_step admitted")
            } else {
                gdn_hooks::prefill_chain_gated_with_gate(
                    &q2, &k2, &v2, &g2, &b2, &cap_s, &z2, &wa, EPS, tiled, true,
                )
                .unwrap()
                .expect("gdn split half2 prefill_chain admitted")
            };
            let y = MxArray::concatenate_many(vec![&y1, &y2], Some(1)).unwrap();
            (y, end_s, cap_s)
        };

        let tag = format!("gdn_cuda_ckpt(r={r},t={t},tiled={tiled})");
        // Checkpoint state after `r` tokens must match Pass 1 bit-for-bit:
        // - r=64 (FLA64 chunk 0), r=96 (split half1 FLA64), r=32 (scalar chain).
        assert_eq!(
            f32_bits(&got_cap),
            f32_bits(&ref_cap),
            "{tag}: ckpt_state mismatch vs two-pass"
        );
        if !r.is_multiple_of(64) && t >= 64 && t - r > 16 {
            // Split path with `rem > 16` runs the exact same two kernels as two-pass.
            got_y.eval();
            ref_y.eval();
            assert_eq!(
                got_y.to_uint16_native().unwrap(),
                ref_y.to_uint16_native().unwrap(),
                "{tag}: split y mismatch vs two-pass"
            );
            assert_eq!(
                f32_bits(&got_s),
                f32_bits(&ref_s),
                "{tag}: split next_state mismatch vs two-pass"
            );
            // Also cross-check against a single continuous FLA64 pass over [0..t].
            let (full_y, full_s) = gdn_hooks::prefill_chain_gated_with_gate(
                &qa, &ka, &va, &ga, &ba, &sa, &za, &wa, EPS, tiled, true,
            )
            .unwrap()
            .expect("gdn continuous FLA64 admitted");
            assert_close(
                &format!("{tag} y vs full"),
                &read_bf16_f32(&got_y),
                &read_bf16_f32(&full_y),
                3e-2,
                5e-3,
            );
            got_s.eval();
            full_s.eval();
            assert_close(
                &format!("{tag} state vs full"),
                &got_s.to_float32().unwrap(),
                &full_s.to_float32().unwrap(),
                2e-2,
                5e-3,
            );
        } else {
            // When tail is <= 16 (FLA64 partial chunk vs non-FLA64 scalar / fused_step),
            // verify tight numerical parity on `y` and `next_state`.
            assert_close(
                &format!("{tag} y"),
                &read_bf16_f32(&got_y),
                &read_bf16_f32(&ref_y),
                3e-2,
                5e-3,
            );
            got_s.eval();
            ref_s.eval();
            assert_close(
                &format!("{tag} next_state"),
                &got_s.to_float32().unwrap(),
                &ref_s.to_float32().unwrap(),
                2e-2,
                5e-3,
            );
        }
    }
}

#[test]
fn qwen4_fused_hc_prefill_cuda_parity() {
    if !cuda_available() {
        return;
    }
    const HC: usize = 4;
    const EPS: f32 = 1e-6;
    let mut rng = Rng::new(0xF05E_4C64);

    for (h_dim, rank) in [(2048usize, 256usize), (2560usize, 320usize)] {
        let w_dim = h_dim * HC;
        let nw_vals: Vec<f32> = (0..w_dim)
            .map(|_| f32_round_bf16(rng.uniform(0.5, 1.5)))
            .collect();
        let nw_f32 = MxArray::from_float32(&nw_vals, &[w_dim as i64]).unwrap();
        let nw_bf16 = bf16_array(&nw_vals, &[w_dim as i64]);

        let wd_vals: Vec<f32> = (0..rank * w_dim)
            .map(|_| f32_round_bf16(rng.uniform(-0.04, 0.04)))
            .collect();
        let wd_bf16 = bf16_array(&wd_vals, &[rank as i64, w_dim as i64]);

        let wu_vals: Vec<f32> = (0..w_dim * rank)
            .map(|_| f32_round_bf16(rng.uniform(-0.05, 0.05)))
            .collect();
        let wu_bf16 = bf16_array(&wu_vals, &[w_dim as i64, rank as i64]);

        let wi_vals: Vec<f32> = (0..HC * w_dim)
            .map(|_| f32_round_bf16(rng.uniform(-0.05, 0.05)))
            .collect();
        let wi_bf16 = bf16_array(&wi_vals, &[HC as i64, w_dim as i64]);
        let wi_f32 = MxArray::from_float32(&wi_vals, &[HC as i64, w_dim as i64]).unwrap();
        let wi_f16 = wi_f32.astype(DType::Float16).unwrap();

        for &m in &[65usize, 256, 513, 1024] {
            let x_vals: Vec<f32> = (0..m * w_dim)
                .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
                .collect();
            let b_vals: Vec<f32> = (0..m * h_dim)
                .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
                .collect();
            let g_vals: Vec<f32> = (0..m * HC)
                .map(|_| f32_round_bf16(rng.uniform(0.1, 1.9)))
                .collect();

            let x_arr = bf16_array(&x_vals, &[1, m as i64, w_dim as i64]);
            let b_arr = bf16_array(&b_vals, &[1, m as i64, h_dim as i64]);
            let g_arr = bf16_array(&g_vals, &[1, m as i64, HC as i64]);

            for &(has_inject, w_fp32, weight_offset) in &[
                (false, false, 1.0f32),
                (false, true, 0.0f32),
                (true, false, 1.0f32),
                (true, true, 0.0f32),
            ] {
                let norm_w = if w_fp32 { &nw_f32 } else { &nw_bf16 };
                let inject_pair = if has_inject {
                    Some((&b_arr, &g_arr))
                } else {
                    None
                };

                // Reference 3-kernel pipeline
                let (ref_x, ref_normed) =
                    inject_norm_cuda(&x_arr, inject_pair, norm_w, EPS, weight_offset)
                        .unwrap()
                        .expect("ref inject_norm_cuda admitted");
                let ref_x_bits = {
                    ref_x.eval();
                    ref_x.to_uint16_native().unwrap()
                };

                let inj_cases: &[(&str, Qwen4HcInjectWeight<'_>)] = if m == 513 {
                    // Cover all 4 dense inject modes (0, 2, 3, 4) on multi-slice + tail
                    &[
                        ("none", Qwen4HcInjectWeight::None),
                        ("bf16", Qwen4HcInjectWeight::DenseBf16(&wi_bf16)),
                        ("fp16", Qwen4HcInjectWeight::DenseFp16(&wi_f16)),
                        ("fp32", Qwen4HcInjectWeight::DenseFp32(&wi_f32)),
                    ]
                } else {
                    &[
                        ("none", Qwen4HcInjectWeight::None),
                        ("bf16", Qwen4HcInjectWeight::DenseBf16(&wi_bf16)),
                    ]
                };

                for &(inj_tag, ref inj_w) in inj_cases {
                    let inj_ref = match inj_w {
                        Qwen4HcInjectWeight::None => Qwen4HcInjectWeight::None,
                        Qwen4HcInjectWeight::DenseBf16(w) => Qwen4HcInjectWeight::DenseBf16(w),
                        Qwen4HcInjectWeight::DenseFp16(w) => Qwen4HcInjectWeight::DenseFp16(w),
                        Qwen4HcInjectWeight::DenseFp32(w) => Qwen4HcInjectWeight::DenseFp32(w),
                        Qwen4HcInjectWeight::Q8_0Bias { .. } => unreachable!(),
                    };
                    let inj_got = match inj_w {
                        Qwen4HcInjectWeight::None => Qwen4HcInjectWeight::None,
                        Qwen4HcInjectWeight::DenseBf16(w) => Qwen4HcInjectWeight::DenseBf16(w),
                        Qwen4HcInjectWeight::DenseFp16(w) => Qwen4HcInjectWeight::DenseFp16(w),
                        Qwen4HcInjectWeight::DenseFp32(w) => Qwen4HcInjectWeight::DenseFp32(w),
                        Qwen4HcInjectWeight::Q8_0Bias { .. } => unreachable!(),
                    };

                    let (ref_down, ref_next_gate) =
                        hc_down_act_bf16_cuda(&ref_normed, &wd_bf16, inj_ref)
                            .unwrap()
                            .expect("ref hc_down_act_bf16_cuda admitted");
                    let ref_mixed = hc_up_mix_bf16_cuda(&ref_down, &ref_normed, &wu_bf16)
                        .unwrap()
                        .expect("ref hc_up_mix_bf16_cuda admitted");

                    let (got_x, got_mixed, got_next_gate) = fused_hc_prefill_cuda(
                        &x_arr,
                        inject_pair,
                        norm_w,
                        &wd_bf16,
                        &wu_bf16,
                        inj_got,
                        EPS,
                        weight_offset,
                    )
                    .unwrap()
                    .expect("fused_hc_prefill_cuda admitted");

                    let tag = format!(
                        "fused_hc_prefill(H={h_dim},M={m},inj={has_inject},wf32={w_fp32},gate={inj_tag})"
                    );
                    got_x.eval();
                    assert_eq!(
                        got_x.to_uint16_native().unwrap(),
                        ref_x_bits,
                        "{tag}: out_x bit mismatch"
                    );
                    assert_close(
                        &format!("{tag} mixed"),
                        &read_bf16_f32(&got_mixed),
                        &read_bf16_f32(&ref_mixed),
                        2e-2,
                        2e-3,
                    );
                    match (got_next_gate, ref_next_gate) {
                        (Some(gg), Some(rg)) => {
                            assert_close(
                                &format!("{tag} next_gate"),
                                &read_bf16_f32(&gg),
                                &read_bf16_f32(&rg),
                                2e-2,
                                2e-3,
                            );
                        }
                        (None, None) => {}
                        _ => panic!("{tag}: next_gate presence mismatch"),
                    }
                }
            }
        }
    }

    // Back-to-back chained calls in one eval graph to verify workspace serialization
    // and CUDA Graph child-graph update across consecutive fused HC layers.
    let (h_dim, rank, m) = (2048usize, 256usize, 512usize);
    let w_dim = h_dim * HC;
    let nw_bf16 = bf16_array(
        &(0..w_dim)
            .map(|_| rng.uniform(0.7, 1.3))
            .collect::<Vec<_>>(),
        &[w_dim as i64],
    );
    let wd_bf16 = bf16_array(
        &(0..rank * w_dim)
            .map(|_| rng.uniform(-0.04, 0.04))
            .collect::<Vec<_>>(),
        &[rank as i64, w_dim as i64],
    );
    let wu_bf16 = bf16_array(
        &(0..w_dim * rank)
            .map(|_| rng.uniform(-0.05, 0.05))
            .collect::<Vec<_>>(),
        &[w_dim as i64, rank as i64],
    );
    let wi_bf16 = bf16_array(
        &(0..HC * w_dim)
            .map(|_| rng.uniform(-0.05, 0.05))
            .collect::<Vec<_>>(),
        &[HC as i64, w_dim as i64],
    );
    let x0 = bf16_array(
        &(0..m * w_dim)
            .map(|_| rng.uniform(-1.0, 1.0))
            .collect::<Vec<_>>(),
        &[1, m as i64, w_dim as i64],
    );
    let (x1, mix1, g1) = fused_hc_prefill_cuda(
        &x0,
        None,
        &nw_bf16,
        &wd_bf16,
        &wu_bf16,
        Qwen4HcInjectWeight::DenseBf16(&wi_bf16),
        EPS,
        1.0,
    )
    .unwrap()
    .expect("chained call 1 admitted");
    let g1 = g1.expect("chained gate 1");
    let (x2, mix2, g2) = fused_hc_prefill_cuda(
        &x1,
        Some((&mix1, &g1)),
        &nw_bf16,
        &wd_bf16,
        &wu_bf16,
        Qwen4HcInjectWeight::DenseBf16(&wi_bf16),
        EPS,
        1.0,
    )
    .unwrap()
    .expect("chained call 2 admitted");
    let g2 = g2.expect("chained gate 2");

    let (rx1, rn1) = inject_norm_cuda(&x0, None, &nw_bf16, EPS, 1.0)
        .unwrap()
        .unwrap();
    let (rd1, rg1) =
        hc_down_act_bf16_cuda(&rn1, &wd_bf16, Qwen4HcInjectWeight::DenseBf16(&wi_bf16))
            .unwrap()
            .unwrap();
    let rmix1 = hc_up_mix_bf16_cuda(&rd1, &rn1, &wu_bf16).unwrap().unwrap();
    let rg1 = rg1.unwrap();
    let (rx2, rn2) = inject_norm_cuda(&rx1, Some((&rmix1, &rg1)), &nw_bf16, EPS, 1.0)
        .unwrap()
        .unwrap();
    let (rd2, rg2) =
        hc_down_act_bf16_cuda(&rn2, &wd_bf16, Qwen4HcInjectWeight::DenseBf16(&wi_bf16))
            .unwrap()
            .unwrap();
    let rmix2 = hc_up_mix_bf16_cuda(&rd2, &rn2, &wu_bf16).unwrap().unwrap();
    let rg2 = rg2.unwrap();

    assert_close(
        "chained_2layer x2",
        &read_bf16_f32(&x2),
        &read_bf16_f32(&rx2),
        3e-2,
        3e-3,
    );
    assert_close(
        "chained_2layer mix2",
        &read_bf16_f32(&mix2),
        &read_bf16_f32(&rmix2),
        3e-2,
        3e-3,
    );
    assert_close(
        "chained_2layer g2",
        &read_bf16_f32(&g2),
        &read_bf16_f32(&rg2),
        3e-2,
        3e-3,
    );
}

#[test]
fn qsa_paged_prefill_fused_gate_zero_ulp_parity() {
    if !cuda_available() {
        return;
    }
    const HKV: usize = 2;
    const D: usize = 256;
    const ID: usize = 128;
    const PAGE: usize = 32;
    let scale = (D as f32).powf(-0.5);

    // Covers all 3 prefill kernel families:
    //  - dense (`qwen4_paged_dense_prefill_d256_cuda`) with gqa=8
    //  - sparse qtiled<8, 8> (`gqa=8`, Qwen4-35B)
    //  - sparse qtiled<12, 5> (`gqa=12`)
    //  - sparse indep4w (`gqa=4`, non-qtiled path)
    let cases: &[(&str, usize, usize, usize, usize)] = &[
        ("dense_gqa8", 16, 73, 19, 64),
        ("sparse_qtiled_gqa8", 16, 45, 195, 16),
        ("sparse_qtiled_gqa12", 24, 37, 195, 16),
        ("sparse_indep4w_gqa4", 8, 37, 195, 16),
    ];

    let mut rng = Rng::new(0x515A_6A7E_0001);
    for &(label, hq, q_len, base_pos, top_k_blocks) in cases {
        let k_len = base_pos + q_len;
        let num_pages = k_len.div_ceil(PAGE) + 2;
        let num_idx_blocks = k_len / 4;
        let mut phys_pages: Vec<i32> = (0..num_pages as i32).collect();
        for i in (1..phys_pages.len()).rev() {
            let j = (rng.next_u32() as usize) % (i + 1);
            phys_pages.swap(i, j);
        }
        let needed_pages = k_len.div_ceil(PAGE);
        let bt_arr =
            MxArray::from_int32(&phys_pages[..needed_pages], &[needed_pages as i64]).unwrap();

        let q_vals: Vec<f32> = (0..hq * q_len * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.75, 0.75)))
            .collect();
        let q_arr = bf16_array(&q_vals, &[1, hq as i64, q_len as i64, D as i64]);

        let kp_vals: Vec<f32> = (0..num_pages * HKV * PAGE * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let vp_vals: Vec<f32> = (0..num_pages * HKV * PAGE * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let kp_arr = bf16_array(
            &kp_vals,
            &[num_pages as i64, HKV as i64, PAGE as i64, D as i64],
        );
        let vp_arr = bf16_array(
            &vp_vals,
            &[num_pages as i64, HKV as i64, PAGE as i64, D as i64],
        );

        let is_sparse = k_len > top_k_blocks * 4 && num_idx_blocks > top_k_blocks;
        let iq_arr = if is_sparse {
            let iq_vals: Vec<f32> = (0..4 * q_len * ID)
                .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                .collect();
            Some(bf16_array(&iq_vals, &[1, 4, q_len as i64, ID as i64]))
        } else {
            None
        };
        let ip_arr = if is_sparse {
            let ip_vals: Vec<f32> = (0..num_pages * 8 * ID)
                .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                .collect();
            Some(bf16_array(&ip_vals, &[num_pages as i64, 8, ID as i64]))
        } else {
            None
        };

        // Build a fused `[1, Q_len, hq * 512 + 2 * HKV * 256]` tensor and slice `qg`
        // out of it (exact zero-copy strided layout from fused Q+K+V GEMM!).
        let qg_cols = hq * 512;
        let kv_cols = 2 * HKV * D;
        let total_cols = qg_cols + kv_cols;
        let qkv_vals: Vec<f32> = (0..q_len * total_cols)
            .map(|_| f32_round_bf16(rng.uniform(-4.0, 4.0)))
            .collect();
        let qkv_arr = bf16_array(&qkv_vals, &[1, q_len as i64, total_cols as i64]);
        let qg_strided = qkv_arr
            .slice_axis(2, 0, qg_cols as i64)
            .unwrap()
            .reshape(&[1, q_len as i64, hq as i64, 512])
            .unwrap();

        let unfused = paged_qsa_prefill_cuda(
            &q_arr,
            iq_arr.as_ref(),
            None,
            &kp_arr,
            &vp_arr,
            None,
            None,
            ip_arr.as_ref(),
            &bt_arr,
            base_pos,
            Some(num_idx_blocks),
            scale,
            top_k_blocks,
            None,
        )
        .unwrap()
        .expect("unfused paged_qsa_prefill_cuda admitted");
        let expected =
            mlx_core::models::qwen4_exp::math::attention_output(&unfused, &qg_strided).unwrap();

        let fused_strided = paged_qsa_prefill_cuda(
            &q_arr,
            iq_arr.as_ref(),
            None,
            &kp_arr,
            &vp_arr,
            None,
            None,
            ip_arr.as_ref(),
            &bt_arr,
            base_pos,
            Some(num_idx_blocks),
            scale,
            top_k_blocks,
            Some(&qg_strided),
        )
        .unwrap()
        .expect("fused-gate strided paged_qsa_prefill_cuda admitted");

        assert_eq!(
            fused_strided.shape().unwrap().as_ref(),
            &[1, q_len as i64, (hq * D) as i64],
            "{label}: fused output shape mismatch"
        );
        assert_bf16_ulp_close(
            &format!("{label} fused_strided vs unfused+attention_output"),
            &fused_strided,
            &expected,
            0,
        );

        // Also test contiguous `qg` on the dense path + invalid `qg` rejections.
        if !is_sparse {
            let mut qg_contig_vals = Vec::with_capacity(q_len * qg_cols);
            for t in 0..q_len {
                let row_off = t * total_cols;
                qg_contig_vals.extend_from_slice(&qkv_vals[row_off..row_off + qg_cols]);
            }
            let qg_contig = bf16_array(&qg_contig_vals, &[1, q_len as i64, hq as i64, 512]);
            let fused_contig = paged_qsa_prefill_cuda(
                &q_arr,
                None,
                None,
                &kp_arr,
                &vp_arr,
                None,
                None,
                None,
                &bt_arr,
                base_pos,
                Some(num_idx_blocks),
                scale,
                top_k_blocks,
                Some(&qg_contig),
            )
            .unwrap()
            .expect("fused-gate contiguous paged_qsa_prefill_cuda admitted");
            assert_bf16_ulp_close(
                &format!("{label} fused_contig vs unfused+attention_output"),
                &fused_contig,
                &expected,
                0,
            );

            // Wrong dtype (FP32) and wrong last dim (256) must be cleanly rejected.
            let qg_f32 = qg_contig.astype(DType::Float32).unwrap();
            assert!(
                paged_qsa_prefill_cuda(
                    &q_arr,
                    None,
                    None,
                    &kp_arr,
                    &vp_arr,
                    None,
                    None,
                    None,
                    &bt_arr,
                    base_pos,
                    Some(num_idx_blocks),
                    scale,
                    top_k_blocks,
                    Some(&qg_f32),
                )
                .unwrap()
                .is_none(),
                "FP32 qg must be rejected"
            );
            let qg_bad_d = qg_contig.slice_axis(3, 0, 256).unwrap();
            assert!(
                paged_qsa_prefill_cuda(
                    &q_arr,
                    None,
                    None,
                    &kp_arr,
                    &vp_arr,
                    None,
                    None,
                    None,
                    &bt_arr,
                    base_pos,
                    Some(num_idx_blocks),
                    scale,
                    top_k_blocks,
                    Some(&qg_bad_d),
                )
                .unwrap()
                .is_none(),
                "qg with last dim != 512 must be rejected"
            );
        }
    }
}

#[test]
fn qwen4_paged_qk_norm_rope_kv_write_mrope_cos_sin_cuda_parity() {
    if !cuda_available() {
        return;
    }
    const NUM_BLOCKS: usize = 4;
    const BLOCK_SIZE: usize = 32;
    const HQ: usize = 16;
    const HKV: usize = 2; // GQA = 8
    const D: usize = 256;
    const T: usize = 23;
    const EPS: f32 = 1e-6;
    const ROPE_BASE: f32 = 1_000_000.0;

    let mut rng = Rng::new(0x4D52_4F50_0001);
    let q_vals: Vec<f32> = (0..T * HQ * D)
        .map(|_| f32_round_bf16(rng.uniform(-2.5, 2.5)))
        .collect();
    let qg_vals: Vec<f32> = (0..T * HQ * (2 * D))
        .map(|idx| {
            let d = idx % (2 * D);
            let row = idx / (2 * D);
            if d < D {
                q_vals[row * D + d]
            } else {
                f32_round_bf16(rng.uniform(-1.5, 1.5))
            }
        })
        .collect();
    let k_vals: Vec<f32> = (0..T * HKV * D)
        .map(|_| f32_round_bf16(rng.uniform(-2.5, 2.5)))
        .collect();
    let v_vals: Vec<f32> = (0..T * HKV * D)
        .map(|_| f32_round_bf16(rng.uniform(-3.0, 3.0)))
        .collect();
    let qw_vals: Vec<f32> = (0..D)
        .map(|_| f32_round_bf16(rng.uniform(0.5, 1.5)))
        .collect();
    let kw_vals: Vec<f32> = (0..D)
        .map(|_| f32_round_bf16(rng.uniform(0.5, 1.5)))
        .collect();

    let q_in = bf16_array(&q_vals, &[1, T as i64, HQ as i64, D as i64]);
    let qg_in = bf16_array(&qg_vals, &[1, T as i64, HQ as i64, (2 * D) as i64]);
    let k_in = bf16_array(&k_vals, &[1, T as i64, HKV as i64, D as i64]);
    let v_in = bf16_array(&v_vals, &[1, T as i64, HKV as i64, D as i64]);
    let qw_bf16 = bf16_array(&qw_vals, &[D as i64]);
    let kw_bf16 = bf16_array(&kw_vals, &[D as i64]);
    let qw_f32 = MxArray::from_float32(&qw_vals, &[D as i64]).unwrap();
    let kw_f32 = MxArray::from_float32(&kw_vals, &[D as i64]).unwrap();

    let slot_vec: Vec<i32> = (0..T)
        .map(|i| ((i * 5 + 2) % (NUM_BLOCKS * BLOCK_SIZE)) as i32)
        .collect();
    let pos_vec: Vec<i32> = (0..T).map(|i| i as i32).collect();
    let slots = MxArray::from_int32(&slot_vec, &[T as i64]).unwrap();
    let positions = MxArray::from_int32(&pos_vec, &[T as i64]).unwrap();

    // 3D M-RoPE positions (text + 2D image grid + shifted text).
    let mrope_pos: Vec<[f32; 3]> = (0..T)
        .map(|t| {
            if t < 4 {
                [t as f32, t as f32, t as f32]
            } else if t < 16 {
                let p = t - 4;
                [4.0, 4.0 + (p / 4) as f32, 4.0 + (p % 4) as f32]
            } else {
                let s = 10.0 + (t - 16) as f32;
                [s, s, s]
            }
        })
        .collect();

    for &rope_dims in &[64usize, 128usize] {
        let half = rope_dims / 2;
        let sec_t = half / 2;
        let sec_h = half / 4;
        let mut cos_vals = vec![0.0f32; T * half];
        let mut sin_vals = vec![0.0f32; T * half];
        for t in 0..T {
            for i in 0..half {
                let axis = if i < sec_t {
                    0
                } else if i < sec_t + sec_h {
                    1
                } else {
                    2
                };
                let inv_f = 1.0f32 / ROPE_BASE.powf((2 * i) as f32 / rope_dims as f32);
                let angle = mrope_pos[t][axis] * inv_f;
                cos_vals[t * half + i] = f32_round_bf16(angle.cos());
                sin_vals[t * half + i] = f32_round_bf16(angle.sin());
            }
        }
        let cos_tbl = bf16_array(&cos_vals, &[T as i64, half as i64]);
        let sin_tbl = bf16_array(&sin_vals, &[T as i64, half as i64]);
        let inv_freq_vals: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / ROPE_BASE.powf((2 * i) as f32 / rope_dims as f32))
            .collect();
        let inv_freq = MxArray::from_float32(&inv_freq_vals, &[half as i64]).unwrap();

        for &(strided_qg, w_is_f32) in &[(false, false), (true, false), (true, true)] {
            let (q_arg, q_stride) = if strided_qg {
                (&qg_in, 2 * D)
            } else {
                (&q_in, D)
            };
            let (qw, kw, w_off) = if w_is_f32 {
                (&qw_f32, &kw_f32, 1.0f32)
            } else {
                (&qw_bf16, &kw_bf16, 0.0f32)
            };

            let k_pool = MxArray::zeros(
                &[NUM_BLOCKS as i64, HKV as i64, BLOCK_SIZE as i64, D as i64],
                Some(DType::BFloat16),
            )
            .unwrap();
            let v_pool = MxArray::zeros(
                &[NUM_BLOCKS as i64, HKV as i64, BLOCK_SIZE as i64, D as i64],
                Some(DType::BFloat16),
            )
            .unwrap();

            // Contract rejections: partial cos/sin or simultaneous inv_freq + cos/sin.
            assert!(
                paged_qk_norm_rope_kv_write_cuda(
                    q_arg,
                    &k_in,
                    &v_in,
                    qw,
                    kw,
                    &k_pool,
                    &v_pool,
                    None,
                    None,
                    &slots,
                    &positions,
                    None,
                    EPS,
                    rope_dims,
                    ROPE_BASE,
                    1.0,
                    1.0,
                    q_stride,
                    w_off,
                    Some(&cos_tbl),
                    None,
                )
                .unwrap()
                .is_none(),
                "half-present cos_tbl without sin_tbl must be rejected"
            );
            assert!(
                paged_qk_norm_rope_kv_write_cuda(
                    q_arg,
                    &k_in,
                    &v_in,
                    qw,
                    kw,
                    &k_pool,
                    &v_pool,
                    None,
                    None,
                    &slots,
                    &positions,
                    Some(&inv_freq),
                    EPS,
                    rope_dims,
                    ROPE_BASE,
                    1.0,
                    1.0,
                    q_stride,
                    w_off,
                    Some(&cos_tbl),
                    Some(&sin_tbl),
                )
                .unwrap()
                .is_none(),
                "simultaneous inv_freq and cos_tbl/sin_tbl must be rejected"
            );

            let (q_out, kp_out, vp_out, _, _) = paged_qk_norm_rope_kv_write_cuda(
                q_arg,
                &k_in,
                &v_in,
                qw,
                kw,
                &k_pool,
                &v_pool,
                None,
                None,
                &slots,
                &positions,
                None,
                EPS,
                rope_dims,
                ROPE_BASE,
                1.0,
                1.0,
                q_stride,
                w_off,
                Some(&cos_tbl),
                Some(&sin_tbl),
            )
            .unwrap()
            .expect("M-RoPE cos/sin paged_qk_norm_rope_kv_write_cuda admitted");

            let (k_got, v_got) =
                gather_pages_cuda(&kp_out, &vp_out, None, None, &slots, HKV, D, BLOCK_SIZE)
                    .unwrap()
                    .expect("gather_pages_cuda admitted");

            let rms_rope_ref = |src: &[f32], heads: usize, w: &[f32]| -> Vec<f32> {
                let mut out = vec![0.0f32; heads * T * D];
                for t in 0..T {
                    for h in 0..heads {
                        let row = &src[(t * heads + h) * D..(t * heads + h + 1) * D];
                        let ms: f32 = row.iter().map(|&x| x * x).sum::<f32>() / (D as f32);
                        let inv_rms = 1.0f32 / (ms + EPS).sqrt();
                        let mut normed = [0.0f32; D];
                        for d in 0..D {
                            normed[d] = if !w_is_f32 && w_off == 0.0 {
                                f32_round_bf16(w[d] * f32_round_bf16(row[d] * inv_rms))
                            } else {
                                f32_round_bf16(row[d] * inv_rms * (w[d] + w_off))
                            };
                        }
                        let dst = &mut out[(h * T + t) * D..(h * T + t + 1) * D];
                        for i in 0..half {
                            let c = cos_vals[t * half + i];
                            let s = sin_vals[t * half + i];
                            let x0 = normed[i];
                            let x1 = normed[i + half];
                            dst[i] = f32_round_bf16(x0 * c - x1 * s);
                            dst[i + half] = f32_round_bf16(x1 * c + x0 * s);
                        }
                        for d in rope_dims..D {
                            dst[d] = f32_round_bf16(normed[d]);
                        }
                    }
                }
                out
            };

            let q_ref = rms_rope_ref(&q_vals, HQ, &qw_vals);
            let k_ref = rms_rope_ref(&k_vals, HKV, &kw_vals);
            let mut v_ref = vec![0.0f32; HKV * T * D];
            for t in 0..T {
                for h in 0..HKV {
                    v_ref[(h * T + t) * D..(h * T + t + 1) * D]
                        .copy_from_slice(&v_vals[(t * HKV + h) * D..(t * HKV + h + 1) * D]);
                }
            }

            let label =
                format!("mrope_paged_write(rd={rope_dims}, qg={strided_qg}, f32w={w_is_f32})");
            assert_bf16_ulp_close(
                &format!("{label} Q"),
                &q_out,
                &bf16_array(&q_ref, &[1, HQ as i64, T as i64, D as i64]),
                1,
            );
            assert_bf16_ulp_close(
                &format!("{label} K"),
                &k_got,
                &bf16_array(&k_ref, &[1, HKV as i64, T as i64, D as i64]),
                1,
            );
            assert_bf16_ulp_close(
                &format!("{label} V"),
                &v_got,
                &bf16_array(&v_ref, &[1, HKV as i64, T as i64, D as i64]),
                0,
            );
        }
    }
}

#[test]
fn qwen4_index_kpool_compress_mrope_cos_sin_cuda_parity() {
    if !cuda_available() {
        return;
    }
    const D: usize = 128;
    const ROPE_DIMS: usize = 64;
    const HALF: usize = ROPE_DIMS / 2;
    const RATIO: usize = 4;
    const BLOCKS: usize = 11;
    const T: usize = BLOCKS * RATIO;
    const EPS: f32 = 1e-6;
    const ROPE_BASE: f32 = 1_000_000.0;

    let mut rng = Rng::new(0x4D52_4F50_0002);
    let raw_vals: Vec<f32> = (0..T * D)
        .map(|_| f32_round_bf16(rng.uniform(-2.0, 2.0)))
        .collect();
    let w_vals: Vec<f32> = (0..D)
        .map(|_| f32_round_bf16(rng.uniform(0.5, 1.5)))
        .collect();
    let raw = bf16_array(&raw_vals, &[T as i64, D as i64]);
    let w_bf16 = bf16_array(&w_vals, &[D as i64]);
    let w_f32 = MxArray::from_float32(&w_vals, &[D as i64]).unwrap();

    // 3D M-RoPE per-block cos/sin tables `[BLOCKS, ROPE_DIMS / 2]`.
    let mut cos_vals = vec![0.0f32; BLOCKS * HALF];
    let mut sin_vals = vec![0.0f32; BLOCKS * HALF];
    for b in 0..BLOCKS {
        let pos3 = [b as f32 * 2.0, (b % 4) as f32 + 3.0, (b / 4) as f32 + 7.0];
        for i in 0..HALF {
            let axis = if i < 16 {
                0
            } else if i < 24 {
                1
            } else {
                2
            };
            let inv_f = 1.0f32 / ROPE_BASE.powf((2 * i) as f32 / ROPE_DIMS as f32);
            let angle = pos3[axis] * inv_f;
            cos_vals[b * HALF + i] = f32_round_bf16(angle.cos());
            sin_vals[b * HALF + i] = f32_round_bf16(angle.sin());
        }
    }
    let cos_tbl = bf16_array(&cos_vals, &[BLOCKS as i64, HALF as i64]);
    let sin_tbl = bf16_array(&sin_vals, &[BLOCKS as i64, HALF as i64]);
    let inv_freq_vals: Vec<f32> = (0..HALF)
        .map(|i| 1.0f32 / ROPE_BASE.powf((2 * i) as f32 / ROPE_DIMS as f32))
        .collect();
    let inv_freq = MxArray::from_float32(&inv_freq_vals, &[HALF as i64]).unwrap();

    // Contract rejections.
    assert!(
        index_kpool_compress_cuda(
            &raw,
            &w_bf16,
            None,
            ROPE_DIMS,
            ROPE_BASE,
            1.0,
            EPS,
            0.0,
            0,
            RATIO,
            Some(&cos_tbl),
            None,
        )
        .unwrap()
        .is_none()
    );
    assert!(
        index_kpool_compress_cuda(
            &raw,
            &w_bf16,
            Some(&inv_freq),
            ROPE_DIMS,
            ROPE_BASE,
            1.0,
            EPS,
            0.0,
            0,
            RATIO,
            Some(&cos_tbl),
            Some(&sin_tbl),
        )
        .unwrap()
        .is_none()
    );

    for &w_is_f32 in &[false, true] {
        let (norm_w, w_off) = if w_is_f32 {
            (&w_f32, 1.0f32)
        } else {
            (&w_bf16, 0.0f32)
        };
        let got = index_kpool_compress_cuda(
            &raw,
            norm_w,
            None,
            ROPE_DIMS,
            ROPE_BASE,
            1.0,
            EPS,
            w_off,
            0,
            RATIO,
            Some(&cos_tbl),
            Some(&sin_tbl),
        )
        .unwrap()
        .expect("M-RoPE cos/sin index_kpool_compress_cuda admitted");

        let mut want = vec![0.0f32; BLOCKS * D];
        for b in 0..BLOCKS {
            let mut mean = [0.0f32; D];
            for d in 0..D {
                let sum = raw_vals[(b * RATIO) * D + d]
                    + raw_vals[(b * RATIO + 1) * D + d]
                    + raw_vals[(b * RATIO + 2) * D + d]
                    + raw_vals[(b * RATIO + 3) * D + d];
                mean[d] = f32_round_bf16(sum * 0.25);
            }
            let ms: f32 = mean.iter().map(|&x| x * x).sum::<f32>() / (D as f32);
            let inv_rms = 1.0f32 / (ms + EPS).sqrt();
            let mut normed = [0.0f32; D];
            for d in 0..D {
                normed[d] = f32_round_bf16(mean[d] * inv_rms * (w_vals[d] + w_off));
            }
            let dst = &mut want[b * D..(b + 1) * D];
            for i in 0..HALF {
                let c = cos_vals[b * HALF + i];
                let s = sin_vals[b * HALF + i];
                let x0 = normed[i];
                let x1 = normed[i + HALF];
                dst[i] = f32_round_bf16(x0 * c - x1 * s);
                dst[i + HALF] = f32_round_bf16(x1 * c + x0 * s);
            }
            for d in ROPE_DIMS..D {
                dst[d] = f32_round_bf16(normed[d]);
            }
        }
        let want_arr = bf16_array(&want, &[BLOCKS as i64, D as i64]);
        assert_bf16_ulp_close(
            &format!("mrope_index_kpool_compress(f32w={w_is_f32})"),
            &got,
            &want_arr,
            1,
        );
    }
}

#[test]
fn qwen4_qsa_sparse_sdpa_flat_qtiled_gqa8_parity() {
    if !cuda_available() {
        return;
    }
    const HQ: usize = 16;
    const HKV: usize = 2; // GQA = 8
    const D: usize = 256;
    const ID: usize = 128;
    const KV_LEN: usize = 4095;
    const NUM_BLOCKS: usize = KV_LEN / 4; // 1023
    let scale = 1.0f32 / (D as f32).sqrt();
    let idx_scale = 1.0f32 / (ID as f32).sqrt();
    let mut rng = Rng::new(0x6771_6138_0001);

    let k_vals: Vec<f32> = (0..HKV * KV_LEN * D)
        .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
        .collect();
    let v_vals: Vec<f32> = (0..HKV * KV_LEN * D)
        .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
        .collect();
    let pk_vals: Vec<f32> = (0..NUM_BLOCKS * ID)
        .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
        .collect();
    let k_arr = bf16_array(&k_vals, &[1, HKV as i64, KV_LEN as i64, D as i64]);
    let v_arr = bf16_array(&v_vals, &[1, HKV as i64, KV_LEN as i64, D as i64]);
    let pk_arr = bf16_array(&pk_vals, &[NUM_BLOCKS as i64, ID as i64]);

    // Exercise split-K (`q_len <= 16`) and the fixed flat Q-tiled kernel (`q_len in {64, 128}`).
    for q_len in [1usize, 8, 16, 64, 128] {
        let q_vals: Vec<f32> = (0..HQ * q_len * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let iq_vals: Vec<f32> = (0..4 * q_len * ID)
            .map(|_| f32_round_bf16(rng.uniform(-1.0, 1.0)))
            .collect();
        let q_arr = bf16_array(&q_vals, &[1, HQ as i64, q_len as i64, D as i64]);
        let iq_arr = bf16_array(&iq_vals, &[1, 4, q_len as i64, ID as i64]);

        let got = qsa_sparse_sdpa_cuda(
            &q_arr,
            &k_arr,
            &v_arr,
            &iq_arr,
            &pk_arr,
            None,
            KV_LEN as i32,
            NUM_BLOCKS as i32,
            scale,
            idx_scale,
            0,
        )
        .unwrap()
        .expect("qsa_sparse_sdpa GQA=8 causal admitted");
        let want = cpu_qsa_ref(
            &q_vals, &k_vals, &v_vals, &iq_vals, &pk_vals, None, HQ, HKV, q_len, KV_LEN,
            NUM_BLOCKS, scale,
        );
        assert_close(
            &format!("qsa_sparse_sdpa_flat_qtiled_gqa8(K={KV_LEN}, Q={q_len})"),
            &read_bf16_f32(&got),
            &want,
            2.5e-2,
            5e-3,
        );
    }
}

// =========================================================================
// 27. Metal In-Place GDN State Donation Parity & Safety
//     (`Qwen4GdnVerifyBatchDeferredLanes` & `Qwen4GdnVerifyTreeDeferred`)
// =========================================================================

#[test]
fn qwen4_gdn_verify_batch_deferred_lanes_metal_inplace_donation_and_safety() {
    use mlx_core::kernels::qwen4::metal as km;
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    const D: usize = 128;
    const KC: usize = 4;
    const HIST: usize = KC - 1;
    const EPS: f64 = 1e-6;
    let mut rng = Rng::new(0x4D45_544C_6001);

    let f32_bits = |arr: &MxArray| -> Vec<u32> {
        arr.to_float32()
            .unwrap()
            .iter()
            .copied()
            .map(f32::to_bits)
            .collect()
    };
    let make_gpu_state = |vals: &[f32], hv: usize| -> MxArray {
        let s = MxArray::from_float32(vals, &[1, hv as i64, D as i64, D as i64]).unwrap();
        let dev = s.deep_copy().unwrap();
        dev.eval();
        mlx_core::array::synchronize();
        dev
    };

    // Part 1: Donation & 0-ULP parity across Hv=48/32 and L=2,3,6,8 (concurrent chunks).
    let cases: &[(usize, usize, bool, &[i32], &[u32])] = &[
        (16, 48, true, &[0, 2, 4, 7], &[0b1011, 0, 0b1101]),
        (16, 32, false, &[0, 3, 6], &[0b111, 0b101]),
        (
            16,
            48,
            true,
            &[0, 3, 6, 9, 12, 15, 18],
            &[0b101, 0, 0b1101, 0b11, 0, 0b111],
        ),
        (
            16,
            48,
            true,
            &[0, 3, 6, 9, 12, 15, 18, 21, 24],
            &[0b1011, 0, 0b111, 0b1, 0b1101, 0, 0b101, 0b1111],
        ),
    ];

    for &(hk, hv, tiled_heads, roffs, pmasks) in cases {
        let num_lanes = pmasks.len();
        let t_tot = roffs[num_lanes] as usize;
        let w = (2 * hk + hv) * D;
        let z_dim = hv * D;
        let mut proffs = vec![0i32; num_lanes];
        let mut p_cur = 0i32;
        for l in 0..num_lanes {
            if pmasks[l] != 0 {
                proffs[l] = p_cur;
                p_cur += 4;
            }
        }
        let p_tot = p_cur.max(1) as usize;
        let cin_idx: Vec<u32> = (0..num_lanes as u32).collect();
        let tag = format!(
            "metal_lanes(hk={hk},hv={hv},tiled={tiled_heads},L={num_lanes},vsplits={:?})",
            std::env::var("MLX_QWEN4_GDN_FORCE_VSPLITS").ok()
        );

        let qkv = bf16_array(
            &(0..t_tot * w)
                .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
                .collect::<Vec<_>>(),
            &[1, t_tot as i64, w as i64],
        );
        let z = bf16_array(
            &(0..t_tot * z_dim)
                .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
                .collect::<Vec<_>>(),
            &[1, t_tot as i64, z_dim as i64],
        );
        let a = bf16_array(
            &(0..t_tot * hv)
                .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                .collect::<Vec<_>>(),
            &[1, t_tot as i64, hv as i64],
        );
        let b = bf16_array(
            &(0..t_tot * hv)
                .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                .collect::<Vec<_>>(),
            &[1, t_tot as i64, hv as i64],
        );
        let conv_w = MxArray::from_float32(
            &(0..w * KC)
                .map(|_| rng.uniform(-0.2, 0.2))
                .collect::<Vec<_>>(),
            &[w as i64, KC as i64],
        )
        .unwrap();
        let scale = MxArray::from_float32(
            &(0..hv)
                .map(|_| rng.uniform(-0.5, -0.05))
                .collect::<Vec<_>>(),
            &[hv as i64],
        )
        .unwrap();
        let dt = MxArray::from_float32(
            &(0..hv).map(|_| rng.uniform(-0.3, 0.3)).collect::<Vec<_>>(),
            &[hv as i64],
        )
        .unwrap();
        let norm_w = MxArray::from_float32(
            &(0..D).map(|_| rng.uniform(0.7, 1.3)).collect::<Vec<_>>(),
            &[D as i64],
        )
        .unwrap();
        let conv_in = bf16_array(
            &(0..num_lanes * HIST * w)
                .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
                .collect::<Vec<_>>(),
            &[num_lanes as i64, HIST as i64, w as i64],
        );
        let prev_qkv = bf16_array(
            &(0..p_tot * w)
                .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
                .collect::<Vec<_>>(),
            &[p_tot as i64, w as i64],
        );
        let prev_k = bf16_array(
            &(0..p_tot * hk * D)
                .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                .collect::<Vec<_>>(),
            &[p_tot as i64, hk as i64, D as i64],
        );
        let prev_v = bf16_array(
            &(0..p_tot * hv * D)
                .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                .collect::<Vec<_>>(),
            &[p_tot as i64, hv as i64, D as i64],
        );
        let prev_g = MxArray::from_float32(
            &(0..p_tot * hv)
                .map(|_| rng.uniform(0.7, 0.99))
                .collect::<Vec<_>>(),
            &[p_tot as i64, hv as i64],
        )
        .unwrap();
        let prev_beta = MxArray::from_float32(
            &(0..p_tot * hv)
                .map(|_| rng.uniform(0.05, 0.5))
                .collect::<Vec<_>>(),
            &[p_tot as i64, hv as i64],
        )
        .unwrap();

        let state_vals: Vec<Vec<f32>> = (0..num_lanes)
            .map(|_| (0..hv * D * D).map(|_| rng.uniform(-0.3, 0.3)).collect())
            .collect();
        let state_ins: Vec<MxArray> = state_vals
            .iter()
            .map(|vals| make_gpu_state(vals, hv))
            .collect();
        let state_in_bits: Vec<Vec<u32>> = state_ins.iter().map(&f32_bits).collect();
        let state_in_ptrs: Vec<*const std::ffi::c_void> =
            state_ins.iter().map(MxArray::buffer_ptr).collect();

        // A. Borrowed wrapper MUST be strictly non-mutating on active lanes, read-only alias on inactive.
        let s_refs: Vec<&MxArray> = state_ins.iter().collect();
        let borrowed = km::gdn_verify_batch_deferred_lanes(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &s_refs,
            &conv_in,
            &prev_qkv,
            &prev_k,
            &prev_v,
            &prev_g,
            &prev_beta,
            roffs,
            &proffs,
            pmasks,
            &cin_idx,
            EPS,
            tiled_heads,
        )
        .unwrap()
        .expect("borrowed gdn_verify_batch_deferred_lanes admitted");
        let ref_out_bits = borrowed.out.to_uint16_native().unwrap();
        let ref_conv_bits = borrowed.conv_out.to_uint16_native().unwrap();
        let ref_k_bits = borrowed.k_tape.to_uint16_native().unwrap();
        let ref_v_bits = borrowed.v_tape.to_uint16_native().unwrap();
        let ref_g_bits = f32_bits(&borrowed.g_tape);
        let ref_beta_bits = f32_bits(&borrowed.beta_tape);
        let mut ref_state_bits = Vec::with_capacity(num_lanes);
        for l in 0..num_lanes {
            borrowed.state_outs[l].eval();
            let got_ptr = borrowed.state_outs[l].buffer_ptr();
            if pmasks[l] != 0 {
                assert_ne!(
                    got_ptr, state_in_ptrs[l],
                    "{tag} lane {l}: borrowed wrapper MUST allocate fresh buffer"
                );
            } else {
                assert_eq!(
                    got_ptr, state_in_ptrs[l],
                    "{tag} lane {l}: inactive lane MUST alias read-only"
                );
            }
            assert_eq!(
                f32_bits(&state_ins[l]),
                state_in_bits[l],
                "{tag} lane {l}: borrowed state_in was mutated!"
            );
            ref_state_bits.push(f32_bits(&borrowed.state_outs[l]));
        }

        // B. Owned uniquely (`Arc::strong_count == 1`): active lanes donate exact MTL buffer in-place,
        //    inactive lanes alias read-only, 0-ULP parity across all 6 + L outputs.
        let owned_states: Vec<MxArray> = state_vals
            .iter()
            .map(|vals| make_gpu_state(vals, hv))
            .collect();
        let owned_ptrs: Vec<*const std::ffi::c_void> =
            owned_states.iter().map(MxArray::buffer_ptr).collect();
        let GdnDeferredLanesOutcome::Ready(don) = km::gdn_verify_batch_deferred_lanes_owned(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            owned_states,
            &conv_in,
            &prev_qkv,
            &prev_k,
            &prev_v,
            &prev_g,
            &prev_beta,
            roffs,
            &proffs,
            pmasks,
            &cin_idx,
            EPS,
            tiled_heads,
        )
        .unwrap() else {
            panic!("{tag}: owned gdn_verify_batch_deferred_lanes_owned not admitted");
        };
        assert_eq!(
            don.out.to_uint16_native().unwrap(),
            ref_out_bits,
            "{tag} owned out 0-ULP mismatch"
        );
        assert_eq!(
            don.conv_out.to_uint16_native().unwrap(),
            ref_conv_bits,
            "{tag} owned conv_out 0-ULP mismatch"
        );
        assert_eq!(
            don.k_tape.to_uint16_native().unwrap(),
            ref_k_bits,
            "{tag} owned k_tape 0-ULP mismatch"
        );
        assert_eq!(
            don.v_tape.to_uint16_native().unwrap(),
            ref_v_bits,
            "{tag} owned v_tape 0-ULP mismatch"
        );
        assert_eq!(
            f32_bits(&don.g_tape),
            ref_g_bits,
            "{tag} owned g_tape 0-ULP mismatch"
        );
        assert_eq!(
            f32_bits(&don.beta_tape),
            ref_beta_bits,
            "{tag} owned beta_tape 0-ULP mismatch"
        );
        for l in 0..num_lanes {
            don.state_outs[l].eval();
            assert_eq!(
                don.state_outs[l].buffer_ptr(),
                owned_ptrs[l],
                "{tag} lane {l} (pmask={}): MUST reuse exact GPU buffer",
                pmasks[l]
            );
            assert_eq!(
                f32_bits(&don.state_outs[l]),
                ref_state_bits[l],
                "{tag} lane {l}: donated state_out 0-ULP mismatch"
            );
        }

        // C. Mixed ownership (`Arc::strong_count == 2` on odd lanes): even active lanes donate,
        //    odd active lanes allocate fresh buffers and keep snapshots untouched.
        let mixed_states: Vec<MxArray> = state_vals
            .iter()
            .map(|vals| make_gpu_state(vals, hv))
            .collect();
        let mixed_ptrs: Vec<*const std::ffi::c_void> =
            mixed_states.iter().map(MxArray::buffer_ptr).collect();
        let held_snapshots: Vec<Option<MxArray>> = (0..num_lanes)
            .map(|l| (l % 2 == 1).then(|| mixed_states[l].clone()))
            .collect();
        let GdnDeferredLanesOutcome::Ready(mix) = km::gdn_verify_batch_deferred_lanes_owned(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            mixed_states,
            &conv_in,
            &prev_qkv,
            &prev_k,
            &prev_v,
            &prev_g,
            &prev_beta,
            roffs,
            &proffs,
            pmasks,
            &cin_idx,
            EPS,
            tiled_heads,
        )
        .unwrap() else {
            panic!("{tag}: mixed owned call not admitted");
        };
        assert_eq!(mix.out.to_uint16_native().unwrap(), ref_out_bits);
        for l in 0..num_lanes {
            mix.state_outs[l].eval();
            let got_ptr = mix.state_outs[l].buffer_ptr();
            if pmasks[l] == 0 {
                assert_eq!(got_ptr, mixed_ptrs[l], "{tag} mixed inactive lane {l}");
            } else if l % 2 == 0 {
                assert_eq!(
                    got_ptr, mixed_ptrs[l],
                    "{tag} mixed owned active lane {l} MUST donate"
                );
            } else {
                assert_ne!(
                    got_ptr, mixed_ptrs[l],
                    "{tag} mixed shared active lane {l} MUST NOT donate"
                );
                assert_eq!(
                    f32_bits(held_snapshots[l].as_ref().unwrap()),
                    state_in_bits[l],
                    "{tag} mixed shared active lane {l}: snapshot mutated!"
                );
            }
            assert_eq!(f32_bits(&mix.state_outs[l]), ref_state_bits[l]);
        }
    }

    // Part 2: Native aliasing, slice/slab, duplicate handle, lazy input/consumer,
    //         pooled oversized BufferCache reuse, and chained 2-step donation (Hv=48).
    {
        const HK: usize = 16;
        const HV: usize = 48;
        const W: usize = (2 * HK + HV) * D;
        const Z_DIM: usize = HV * D;
        const T_TOT: usize = 2;
        const P_TOT: usize = 3;

        let make_wave_inputs = |rng: &mut Rng| {
            let qkv = bf16_array(
                &(0..T_TOT * W)
                    .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
                    .collect::<Vec<_>>(),
                &[1, T_TOT as i64, W as i64],
            );
            let z = bf16_array(
                &(0..T_TOT * Z_DIM)
                    .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
                    .collect::<Vec<_>>(),
                &[1, T_TOT as i64, Z_DIM as i64],
            );
            let a = bf16_array(
                &(0..T_TOT * HV)
                    .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                    .collect::<Vec<_>>(),
                &[1, T_TOT as i64, HV as i64],
            );
            let b = bf16_array(
                &(0..T_TOT * HV)
                    .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                    .collect::<Vec<_>>(),
                &[1, T_TOT as i64, HV as i64],
            );
            let prev_qkv = bf16_array(
                &(0..P_TOT * W)
                    .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
                    .collect::<Vec<_>>(),
                &[P_TOT as i64, W as i64],
            );
            let prev_k = bf16_array(
                &(0..P_TOT * HK * D)
                    .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                    .collect::<Vec<_>>(),
                &[P_TOT as i64, HK as i64, D as i64],
            );
            let prev_v = bf16_array(
                &(0..P_TOT * HV * D)
                    .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                    .collect::<Vec<_>>(),
                &[P_TOT as i64, HV as i64, D as i64],
            );
            let prev_g = MxArray::from_float32(
                &(0..P_TOT * HV)
                    .map(|_| rng.uniform(0.7, 0.99))
                    .collect::<Vec<_>>(),
                &[P_TOT as i64, HV as i64],
            )
            .unwrap();
            let prev_beta = MxArray::from_float32(
                &(0..P_TOT * HV)
                    .map(|_| rng.uniform(0.05, 0.5))
                    .collect::<Vec<_>>(),
                &[P_TOT as i64, HV as i64],
            )
            .unwrap();
            (qkv, z, a, b, prev_qkv, prev_k, prev_v, prev_g, prev_beta)
        };

        let (qkv1, z1, a1, b1, pqkv1, pk1, pv1, pg1, pb1) = make_wave_inputs(&mut rng);
        let (qkv2, z2, a2, b2, pqkv2, pk2, pv2, pg2, pb2) = make_wave_inputs(&mut rng);
        let conv_w = MxArray::from_float32(
            &(0..W * KC)
                .map(|_| rng.uniform(-0.2, 0.2))
                .collect::<Vec<_>>(),
            &[W as i64, KC as i64],
        )
        .unwrap();
        let scale = MxArray::from_float32(
            &(0..HV)
                .map(|_| rng.uniform(-0.5, -0.05))
                .collect::<Vec<_>>(),
            &[HV as i64],
        )
        .unwrap();
        let dt = MxArray::from_float32(
            &(0..HV).map(|_| rng.uniform(-0.3, 0.3)).collect::<Vec<_>>(),
            &[HV as i64],
        )
        .unwrap();
        let norm_w = MxArray::from_float32(
            &(0..D).map(|_| rng.uniform(0.7, 1.3)).collect::<Vec<_>>(),
            &[D as i64],
        )
        .unwrap();
        let conv_in = bf16_array(
            &(0..HIST * W)
                .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
                .collect::<Vec<_>>(),
            &[1, HIST as i64, W as i64],
        );

        let s0_vals: Vec<f32> = (0..HV * D * D).map(|_| rng.uniform(-0.3, 0.3)).collect();
        let s0_ref_bits: Vec<u32> = s0_vals.iter().copied().map(f32::to_bits).collect();
        let s0_plus_one_bits: Vec<u32> = s0_vals.iter().map(|&v| (v + 1.0f32).to_bits()).collect();
        let one = MxArray::from_float32(&[1.0f32], &[1]).unwrap();
        let zero = MxArray::from_float32(&[0.0f32], &[1]).unwrap();
        one.eval();
        zero.eval();

        let ref_s0 = make_gpu_state(&s0_vals, HV);
        let ref1 = km::gdn_verify_batch_deferred_lanes(
            &qkv1,
            &z1,
            &a1,
            &b1,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &[&ref_s0],
            &conv_in,
            &pqkv1,
            &pk1,
            &pv1,
            &pg1,
            &pb1,
            &[0, T_TOT as i32],
            &[0],
            &[0b101],
            &[0],
            EPS,
            true,
        )
        .unwrap()
        .expect("ref1 admitted");
        let ref1_out_bits = ref1.out.to_uint16_native().unwrap();
        let ref1_conv_bits = ref1.conv_out.to_uint16_native().unwrap();
        let ref1_state_bits = f32_bits(&ref1.state_outs[0]);

        let ref2 = km::gdn_verify_batch_deferred_lanes(
            &qkv2,
            &z2,
            &a2,
            &b2,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &[&ref1.state_outs[0]],
            &ref1.conv_out,
            &pqkv2,
            &pk2,
            &pv2,
            &pg2,
            &pb2,
            &[0, T_TOT as i32],
            &[0],
            &[0b111],
            &[0],
            EPS,
            true,
        )
        .unwrap()
        .expect("ref2 admitted");
        let ref2_out_bits = ref2.out.to_uint16_native().unwrap();
        let ref2_conv_bits = ref2.conv_out.to_uint16_native().unwrap();
        let ref2_state_bits = f32_bits(&ref2.state_outs[0]);

        let run_step1 = |states: Vec<MxArray>| -> GdnVerifyBatchLanesOutputs {
            let GdnDeferredLanesOutcome::Ready(r) = km::gdn_verify_batch_deferred_lanes_owned(
                &qkv1,
                &z1,
                &a1,
                &b1,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                states,
                &conv_in,
                &pqkv1,
                &pk1,
                &pv1,
                &pg1,
                &pb1,
                &[0, T_TOT as i32],
                &[0],
                &[0b101],
                &[0],
                EPS,
                true,
            )
            .unwrap() else {
                panic!("step1 owned call not admitted");
            };
            r
        };

        // (a) Retained evaluated native view (`reshape`): MUST NOT donate, view untouched.
        {
            let s0 = make_gpu_state(&s0_vals, HV);
            let s0_ptr = s0.buffer_ptr();
            let view = s0.reshape(&[-1]).unwrap();
            view.eval();
            mlx_core::array::synchronize();
            assert_eq!(view.buffer_ptr(), s0_ptr);
            let res = run_step1(vec![s0]);
            res.state_outs[0].eval();
            assert_ne!(
                res.state_outs[0].buffer_ptr(),
                s0_ptr,
                "evaluated native view MUST block donation"
            );
            assert_eq!(res.out.to_uint16_native().unwrap(), ref1_out_bits);
            assert_eq!(f32_bits(&res.state_outs[0]), ref1_state_bits);
            assert_eq!(f32_bits(&view), s0_ref_bits, "view was corrupted!");
        }

        // (b) Pre-existing lazy consumer (`s0 + 1`): MUST NOT donate, lazy reads original `s0`.
        {
            let s0 = make_gpu_state(&s0_vals, HV);
            let s0_ptr = s0.buffer_ptr();
            let lazy = s0.add(&one).unwrap();
            let res = run_step1(vec![s0]);
            res.state_outs[0].eval();
            assert_ne!(
                res.state_outs[0].buffer_ptr(),
                s0_ptr,
                "pre-existing lazy consumer MUST block donation"
            );
            assert_eq!(f32_bits(&res.state_outs[0]), ref1_state_bits);
            assert_eq!(
                f32_bits(&lazy),
                s0_plus_one_bits,
                "pre-existing lazy consumer observed mutated state!"
            );
        }

        // (c) Lazy unevaluated input (`s0 + 0`): `is_available == false`, allocates fresh cleanly.
        {
            let s0 = make_gpu_state(&s0_vals, HV);
            let lazy_in = s0.add(&zero).unwrap();
            drop(s0);
            let res = run_step1(vec![lazy_in]);
            assert_eq!(res.out.to_uint16_native().unwrap(), ref1_out_bits);
            assert_eq!(f32_bits(&res.state_outs[0]), ref1_state_bits);
        }

        // (d) Slice with `offset != 0` from a 2-lane slab: MUST NOT donate even after dropping slab.
        {
            let mut slab_vals = Vec::with_capacity(2 * s0_vals.len());
            slab_vals.extend_from_slice(&s0_vals);
            slab_vals.extend_from_slice(&s0_vals);
            let slab =
                MxArray::from_float32(&slab_vals, &[2, HV as i64, D as i64, D as i64]).unwrap();
            let slab_dev = slab.deep_copy().unwrap();
            slab_dev.eval();
            let slice_off = slab_dev.slice_axis(0, 1, 2).unwrap();
            slice_off.eval();
            drop(slab_dev);
            drop(slab);
            mlx_core::array::synchronize();
            let slice_ptr = slice_off.buffer_ptr();
            let res = run_step1(vec![slice_off]);
            res.state_outs[0].eval();
            assert_ne!(
                res.state_outs[0].buffer_ptr(),
                slice_ptr,
                "slice with offset != 0 MUST NOT donate slab buffer"
            );
            assert_eq!(f32_bits(&res.state_outs[0]), ref1_state_bits);
        }

        // (e) Oversized `offset == 0` slice from a 3-lane (9 MiB) slab: `buffer_size() > max_reusable_size(3 MiB)`
        //     MUST NOT donate so we never pin a 9 MiB slab for a 3 MiB state.
        {
            let mut slab_vals = Vec::with_capacity(3 * s0_vals.len());
            for _ in 0..3 {
                slab_vals.extend_from_slice(&s0_vals);
            }
            let slab =
                MxArray::from_float32(&slab_vals, &[3, HV as i64, D as i64, D as i64]).unwrap();
            let slab_dev = slab.deep_copy().unwrap();
            slab_dev.eval();
            let slice0 = slab_dev.slice_axis(0, 0, 1).unwrap();
            slice0.eval();
            drop(slab_dev);
            drop(slab);
            mlx_core::array::synchronize();
            let slice_ptr = slice0.buffer_ptr();
            let res = run_step1(vec![slice0]);
            res.state_outs[0].eval();
            assert_ne!(
                res.state_outs[0].buffer_ptr(),
                slice_ptr,
                "oversized 9 MiB slab slice MUST NOT donate into 3 MiB state"
            );
            assert_eq!(f32_bits(&res.state_outs[0]), ref1_state_bits);
        }

        // (f) Duplicate lane handles (both Rust `clone()` AND distinct-Arc native `reshape` view).
        {
            let qkv_2l = MxArray::concatenate(&qkv1, &qkv1, 1).unwrap();
            let z_2l = MxArray::concatenate(&z1, &z1, 1).unwrap();
            let a_2l = MxArray::concatenate(&a1, &a1, 1).unwrap();
            let b_2l = MxArray::concatenate(&b1, &b1, 1).unwrap();
            let conv_2l = MxArray::concatenate(&conv_in, &conv_in, 0).unwrap();
            let run_2l = |s_vec: Vec<MxArray>| -> GdnVerifyBatchLanesOutputs {
                let GdnDeferredLanesOutcome::Ready(r) = km::gdn_verify_batch_deferred_lanes_owned(
                    &qkv_2l,
                    &z_2l,
                    &a_2l,
                    &b_2l,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    s_vec,
                    &conv_2l,
                    &pqkv1,
                    &pk1,
                    &pv1,
                    &pg1,
                    &pb1,
                    &[0, T_TOT as i32, (2 * T_TOT) as i32],
                    &[0, 0],
                    &[0b101, 0b101],
                    &[0, 1],
                    EPS,
                    true,
                )
                .unwrap() else {
                    panic!("dup-lane 2L call not admitted");
                };
                r
            };

            // Rust Arc duplicate
            let s0 = make_gpu_state(&s0_vals, HV);
            let s0_ptr = s0.buffer_ptr();
            let dup_res = run_2l(vec![s0.clone(), s0]);
            for (l, state_out) in dup_res.state_outs.iter().enumerate() {
                state_out.eval();
                assert_ne!(
                    state_out.buffer_ptr(),
                    s0_ptr,
                    "duplicate Arc lane {l} MUST NOT donate"
                );
                assert_eq!(f32_bits(state_out), ref1_state_bits);
            }

            // Distinct Rust Arcs sharing identical MTL::Buffer via evaluated `reshape`
            let s_a = make_gpu_state(&s0_vals, HV);
            let s_a_ptr = s_a.buffer_ptr();
            let s_b = s_a.reshape(&[1, HV as i64, D as i64, D as i64]).unwrap();
            s_b.eval();
            mlx_core::array::synchronize();
            assert_eq!(s_b.buffer_ptr(), s_a_ptr);
            let alias_res = run_2l(vec![s_a, s_b]);
            for (l, state_out) in alias_res.state_outs.iter().enumerate() {
                state_out.eval();
                assert_ne!(
                    state_out.buffer_ptr(),
                    s_a_ptr,
                    "aliased native buffer lane {l} MUST NOT donate"
                );
                assert_eq!(f32_bits(state_out), ref1_state_bits);
            }
        }

        // (g) Pooled oversized Metal `BufferCache` buffer (3.75 MiB cached buffer reused
        //     for 3 MiB state): `buffer_size() <= max_reusable_size(3 MiB)` MUST still donate!
        {
            // Allocate host source BEFORE clearing cache so `from_float32` does not
            // pop `oversized` out of Metal's unified-memory BufferCache.
            let s_host =
                MxArray::from_float32(&s0_vals, &[1, HV as i64, D as i64, D as i64]).unwrap();
            mlx_core::array::synchronize();
            mlx_core::array::clear_cache();
            // Allocate 1.25x state size (3.75 MiB < 4.5 MiB reuse upper bound) on GPU,
            // materialize, and drop into Metal BufferCache.
            let oversized_elems = (HV * D * D) + (HV * D * D) / 4;
            let oversized = MxArray::zeros(&[oversized_elems as i64], Some(DType::Float32))
                .unwrap()
                .add(&zero)
                .unwrap();
            oversized.eval();
            mlx_core::array::synchronize();
            let oversized_ptr = oversized.buffer_ptr();
            assert!(!oversized_ptr.is_null());
            drop(oversized);

            // Now materialize the 3 MiB state via GPU op so MetalAllocator reuses the cached buffer.
            let s_pooled = s_host.add(&zero).unwrap();
            s_pooled.eval();
            drop(s_host);
            mlx_core::array::synchronize();
            let pooled_ptr = s_pooled.buffer_ptr();
            assert_eq!(
                pooled_ptr, oversized_ptr,
                "expected Metal BufferCache to recycle oversized buffer for 3 MiB state"
            );

            let res = run_step1(vec![s_pooled]);
            res.state_outs[0].eval();
            assert_eq!(
                res.state_outs[0].buffer_ptr(),
                pooled_ptr,
                "pooled 3.5 MiB BufferCache buffer within max_reusable_size(3 MiB) MUST donate in-place"
            );
            assert_eq!(res.out.to_uint16_native().unwrap(), ref1_out_bits);
            assert_eq!(res.conv_out.to_uint16_native().unwrap(), ref1_conv_bits);
            assert_eq!(f32_bits(&res.state_outs[0]), ref1_state_bits);
        }

        // (h) Chained 2-step donation with `synchronize()`: step1 -> eval -> drop siblings ->
        //     `synchronize()` -> step2 -> eval MUST reuse exact buffer across both steps!
        {
            let init_s0 = make_gpu_state(&s0_vals, HV);
            let init_ptr = init_s0.buffer_ptr();
            let mut step1 = run_step1(vec![init_s0]);
            assert_eq!(step1.out.to_uint16_native().unwrap(), ref1_out_bits);
            assert_eq!(step1.conv_out.to_uint16_native().unwrap(), ref1_conv_bits);
            step1.state_outs[0].eval();
            let step1_conv = step1.conv_out;
            let step1_s0 = step1.state_outs.pop().unwrap();
            drop(step1.out);
            drop(step1.k_tape);
            drop(step1.v_tape);
            drop(step1.g_tape);
            drop(step1.beta_tape);
            // Drain Metal completion handlers so `retain_inputs` releases `data_shared_ptr`.
            mlx_core::array::synchronize();
            let step1_ptr = step1_s0.buffer_ptr();
            assert_eq!(
                step1_ptr, init_ptr,
                "chained step1 MUST reuse init_s0 buffer in-place"
            );

            let GdnDeferredLanesOutcome::Ready(step2) = km::gdn_verify_batch_deferred_lanes_owned(
                &qkv2,
                &z2,
                &a2,
                &b2,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                vec![step1_s0],
                &step1_conv,
                &pqkv2,
                &pk2,
                &pv2,
                &pg2,
                &pb2,
                &[0, T_TOT as i32],
                &[0],
                &[0b111],
                &[0],
                EPS,
                true,
            )
            .unwrap() else {
                panic!("chained step2 not admitted");
            };
            assert_eq!(step2.out.to_uint16_native().unwrap(), ref2_out_bits);
            assert_eq!(step2.conv_out.to_uint16_native().unwrap(), ref2_conv_bits);
            step2.state_outs[0].eval();
            assert_eq!(
                step2.state_outs[0].buffer_ptr(),
                step1_ptr,
                "chained step2 MUST reuse step1 exact buffer in-place after synchronize()"
            );
            assert_eq!(f32_bits(&step2.state_outs[0]), ref2_state_bits);
        }
    }

    // Re-run in a child process with `MLX_QWEN4_GDN_FORCE_VSPLITS=2` to verify the
    // split-V (`qwen4_gdn_verify_batch_deferred_lanes_split` + `RmsGate`) donation path.
    if std::env::var_os("MLX_QWEN4_GDN_FORCE_VSPLITS").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("kernels::tests::qwen4_gdn_verify_batch_deferred_lanes_metal_inplace_donation_and_safety")
            .arg("--nocapture")
            .env("MLX_QWEN4_GDN_FORCE_VSPLITS", "2")
            .output()
            .expect("spawn split-V child test");
        assert!(
            out.status.success(),
            "split-V child test failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn qwen4_gdn_verify_tree_deferred_metal_inplace_donation_and_safety() {
    use mlx_core::kernels::qwen4::metal as km;
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    const D: usize = 128;
    const KC: usize = 4;
    const HIST: usize = KC - 1;
    const EPS: f64 = 1e-6;
    const T_TOT: usize = 6;
    const P_TOT: usize = 4;
    let mut rng = Rng::new(0x5452_4545_6002);

    let f32_bits = |arr: &MxArray| -> Vec<u32> {
        arr.to_float32()
            .unwrap()
            .iter()
            .copied()
            .map(f32::to_bits)
            .collect()
    };
    let make_gpu_state = |vals: &[f32], hv: usize| -> MxArray {
        let s = MxArray::from_float32(vals, &[1, hv as i64, D as i64, D as i64]).unwrap();
        let dev = s.deep_copy().unwrap();
        dev.eval();
        mlx_core::array::synchronize();
        dev
    };

    // Branching tree of 6 nodes:
    //   0 (root) -> 1 -> 2 -> 3
    //            \-> 4 -> 5
    let tree_ancestors_vals: [u32; T_TOT] = [
        0b000001, // 0
        0b000011, // 1
        0b000111, // 2
        0b001111, // 3
        0b010001, // 4
        0b110001, // 5
    ];
    let conv_taps_vals: [i32; T_TOT * KC] = [
        -3, -2, -1, 0, // 0
        -2, -1, 0, 1, // 1
        -1, 0, 1, 2, // 2
        0, 1, 2, 3, // 3
        -2, -1, 0, 4, // 4
        -1, 0, 4, 5, // 5
    ];
    let tree_ancestors = MxArray::from_uint32(&tree_ancestors_vals, &[T_TOT as i64]).unwrap();
    let conv_taps = MxArray::from_int32(&conv_taps_vals, &[T_TOT as i64, KC as i64]).unwrap();
    let pmask_active = MxArray::from_uint32(&[0b1011u32], &[1]).unwrap();
    let pmask_zero = MxArray::from_uint32(&[0u32], &[1]).unwrap();

    for &(hk, hv, tiled_heads, sigmoid_gate) in
        &[(16usize, 48usize, true, true), (16, 32, false, false)]
    {
        let w = (2 * hk + hv) * D;
        let z_dim = hv * D;
        let tag = format!(
            "metal_tree(hk={hk},hv={hv},tiled={tiled_heads},sig={sigmoid_gate},vsplits={:?})",
            std::env::var("MLX_QWEN4_GDN_FORCE_VSPLITS").ok()
        );

        let qkv = bf16_array(
            &(0..T_TOT * w)
                .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
                .collect::<Vec<_>>(),
            &[1, T_TOT as i64, w as i64],
        );
        let z = bf16_array(
            &(0..T_TOT * z_dim)
                .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
                .collect::<Vec<_>>(),
            &[1, T_TOT as i64, z_dim as i64],
        );
        let a = bf16_array(
            &(0..T_TOT * hv)
                .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                .collect::<Vec<_>>(),
            &[1, T_TOT as i64, hv as i64],
        );
        let b = bf16_array(
            &(0..T_TOT * hv)
                .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                .collect::<Vec<_>>(),
            &[1, T_TOT as i64, hv as i64],
        );
        let conv_w = MxArray::from_float32(
            &(0..w * KC)
                .map(|_| rng.uniform(-0.2, 0.2))
                .collect::<Vec<_>>(),
            &[w as i64, KC as i64],
        )
        .unwrap();
        let scale = MxArray::from_float32(
            &(0..hv)
                .map(|_| rng.uniform(-0.5, -0.05))
                .collect::<Vec<_>>(),
            &[hv as i64],
        )
        .unwrap();
        let dt = MxArray::from_float32(
            &(0..hv).map(|_| rng.uniform(-0.3, 0.3)).collect::<Vec<_>>(),
            &[hv as i64],
        )
        .unwrap();
        let norm_w = MxArray::from_float32(
            &(0..D).map(|_| rng.uniform(0.7, 1.3)).collect::<Vec<_>>(),
            &[D as i64],
        )
        .unwrap();
        let conv_in = bf16_array(
            &(0..HIST * w)
                .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
                .collect::<Vec<_>>(),
            &[1, HIST as i64, w as i64],
        );
        let prev_qkv = bf16_array(
            &(0..P_TOT * w)
                .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
                .collect::<Vec<_>>(),
            &[P_TOT as i64, w as i64],
        );
        let prev_k = bf16_array(
            &(0..P_TOT * hk * D)
                .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                .collect::<Vec<_>>(),
            &[P_TOT as i64, hk as i64, D as i64],
        );
        let prev_v = bf16_array(
            &(0..P_TOT * hv * D)
                .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                .collect::<Vec<_>>(),
            &[P_TOT as i64, hv as i64, D as i64],
        );
        let prev_g = MxArray::from_float32(
            &(0..P_TOT * hv)
                .map(|_| rng.uniform(0.7, 0.99))
                .collect::<Vec<_>>(),
            &[P_TOT as i64, hv as i64],
        )
        .unwrap();
        let prev_beta = MxArray::from_float32(
            &(0..P_TOT * hv)
                .map(|_| rng.uniform(0.05, 0.5))
                .collect::<Vec<_>>(),
            &[P_TOT as i64, hv as i64],
        )
        .unwrap();

        let s0_vals: Vec<f32> = (0..hv * D * D).map(|_| rng.uniform(-0.3, 0.3)).collect();
        let s0_ref_bits: Vec<u32> = s0_vals.iter().copied().map(f32::to_bits).collect();

        // A. Active `pmask != 0`: borrowed strictly non-mutating vs owned in-place donation.
        let s_borrowed = make_gpu_state(&s0_vals, hv);
        let s_borrowed_ptr = s_borrowed.buffer_ptr();
        let ref_act = km::gdn_verify_tree_deferred(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &s_borrowed,
            &conv_in,
            &prev_qkv,
            &prev_k,
            &prev_v,
            &prev_g,
            &prev_beta,
            &pmask_active,
            &tree_ancestors,
            &conv_taps,
            EPS,
            tiled_heads,
            sigmoid_gate,
        )
        .unwrap()
        .expect("borrowed gdn_verify_tree_deferred admitted");
        ref_act.state_out.eval();
        assert_ne!(
            ref_act.state_out.buffer_ptr(),
            s_borrowed_ptr,
            "{tag} borrowed tree MUST allocate fresh buffer"
        );
        assert_eq!(
            f32_bits(&s_borrowed),
            s0_ref_bits,
            "{tag} borrowed tree mutated state_in!"
        );
        let ref_out_bits = ref_act.out.to_uint16_native().unwrap();
        let ref_conv_bits = ref_act.conv_out.to_uint16_native().unwrap();
        let ref_k_bits = ref_act.k_tape.to_uint16_native().unwrap();
        let ref_v_bits = ref_act.v_tape.to_uint16_native().unwrap();
        let ref_g_bits = f32_bits(&ref_act.g_tape);
        let ref_beta_bits = f32_bits(&ref_act.beta_tape);
        let ref_state_bits = f32_bits(&ref_act.state_out);

        // Owned active -> donates exact buffer in-place.
        let s_owned = make_gpu_state(&s0_vals, hv);
        let s_owned_ptr = s_owned.buffer_ptr();
        let GdnDeferredTreeOutcome::Ready(don) = km::gdn_verify_tree_deferred_owned(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            s_owned,
            &conv_in,
            &prev_qkv,
            &prev_k,
            &prev_v,
            &prev_g,
            &prev_beta,
            &pmask_active,
            &tree_ancestors,
            &conv_taps,
            EPS,
            tiled_heads,
            sigmoid_gate,
            true,
        )
        .unwrap() else {
            panic!("{tag} owned tree active not admitted");
        };
        don.state_out.eval();
        assert_eq!(
            don.state_out.buffer_ptr(),
            s_owned_ptr,
            "{tag} owned tree active MUST donate exact GPU buffer in-place"
        );
        assert_eq!(don.out.to_uint16_native().unwrap(), ref_out_bits);
        assert_eq!(don.conv_out.to_uint16_native().unwrap(), ref_conv_bits);
        assert_eq!(don.k_tape.to_uint16_native().unwrap(), ref_k_bits);
        assert_eq!(don.v_tape.to_uint16_native().unwrap(), ref_v_bits);
        assert_eq!(f32_bits(&don.g_tape), ref_g_bits);
        assert_eq!(f32_bits(&don.beta_tape), ref_beta_bits);
        assert_eq!(f32_bits(&don.state_out), ref_state_bits);

        // Shared (`Arc::strong_count == 2`) with `allow_inplace = true` -> fresh alloc, clone untouched.
        let s_shared = make_gpu_state(&s0_vals, hv);
        let s_shared_ptr = s_shared.buffer_ptr();
        let s_snap = s_shared.clone();
        let GdnDeferredTreeOutcome::Ready(sh) = km::gdn_verify_tree_deferred_owned(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            s_shared,
            &conv_in,
            &prev_qkv,
            &prev_k,
            &prev_v,
            &prev_g,
            &prev_beta,
            &pmask_active,
            &tree_ancestors,
            &conv_taps,
            EPS,
            tiled_heads,
            sigmoid_gate,
            true,
        )
        .unwrap() else {
            panic!("{tag} shared tree active not admitted");
        };
        sh.state_out.eval();
        assert_ne!(
            sh.state_out.buffer_ptr(),
            s_shared_ptr,
            "{tag} shared tree active MUST NOT donate"
        );
        assert_eq!(f32_bits(&sh.state_out), ref_state_bits);
        assert_eq!(
            f32_bits(&s_snap),
            s0_ref_bits,
            "{tag} shared snapshot mutated!"
        );

        // B. Inactive `pmask == 0` with `allow_inplace = false`: kernel writes `s_out4` unconditionally,
        //    so caller passes `allow_inplace = false` and gets a fresh buffer with 0-ULP parity.
        let ref_zero = km::gdn_verify_tree_deferred(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &s_borrowed,
            &conv_in,
            &prev_qkv,
            &prev_k,
            &prev_v,
            &prev_g,
            &prev_beta,
            &pmask_zero,
            &tree_ancestors,
            &conv_taps,
            EPS,
            tiled_heads,
            sigmoid_gate,
        )
        .unwrap()
        .expect("borrowed tree pmask=0 admitted");
        let s_zero_owned = make_gpu_state(&s0_vals, hv);
        let s_zero_ptr = s_zero_owned.buffer_ptr();
        let GdnDeferredTreeOutcome::Ready(got_zero) = km::gdn_verify_tree_deferred_owned(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            s_zero_owned,
            &conv_in,
            &prev_qkv,
            &prev_k,
            &prev_v,
            &prev_g,
            &prev_beta,
            &pmask_zero,
            &tree_ancestors,
            &conv_taps,
            EPS,
            tiled_heads,
            sigmoid_gate,
            false,
        )
        .unwrap() else {
            panic!("{tag} owned tree pmask=0 not admitted");
        };
        got_zero.state_out.eval();
        assert_ne!(
            got_zero.state_out.buffer_ptr(),
            s_zero_ptr,
            "{tag} pmask=0 with allow_inplace=false MUST allocate fresh buffer"
        );
        assert_eq!(
            got_zero.out.to_uint16_native().unwrap(),
            ref_zero.out.to_uint16_native().unwrap()
        );
        assert_eq!(f32_bits(&got_zero.state_out), s0_ref_bits);

        // C. Safety & chained 2-step donation on Hv=48.
        if hv == 48 {
            let one = MxArray::from_float32(&[1.0f32], &[1]).unwrap();
            let zero = MxArray::from_float32(&[0.0f32], &[1]).unwrap();
            one.eval();
            zero.eval();
            let s0_plus_one_bits: Vec<u32> =
                s0_vals.iter().map(|&v| (v + 1.0f32).to_bits()).collect();

            // Pre-existing lazy consumer
            let s_l = make_gpu_state(&s0_vals, hv);
            let s_l_ptr = s_l.buffer_ptr();
            let lazy = s_l.add(&one).unwrap();
            let GdnDeferredTreeOutcome::Ready(r_l) = km::gdn_verify_tree_deferred_owned(
                &qkv,
                &z,
                &a,
                &b,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                s_l,
                &conv_in,
                &prev_qkv,
                &prev_k,
                &prev_v,
                &prev_g,
                &prev_beta,
                &pmask_active,
                &tree_ancestors,
                &conv_taps,
                EPS,
                tiled_heads,
                sigmoid_gate,
                true,
            )
            .unwrap() else {
                panic!("tree lazy consumer not admitted");
            };
            r_l.state_out.eval();
            assert_ne!(r_l.state_out.buffer_ptr(), s_l_ptr);
            assert_eq!(f32_bits(&r_l.state_out), ref_state_bits);
            assert_eq!(f32_bits(&lazy), s0_plus_one_bits);

            // Pooled oversized (1.25x) BufferCache buffer -> still donates!
            let s_host =
                MxArray::from_float32(&s0_vals, &[1, hv as i64, D as i64, D as i64]).unwrap();
            mlx_core::array::synchronize();
            mlx_core::array::clear_cache();
            let oversized_elems = (hv * D * D) + (hv * D * D) / 4;
            let oversized = MxArray::zeros(&[oversized_elems as i64], Some(DType::Float32))
                .unwrap()
                .add(&zero)
                .unwrap();
            oversized.eval();
            mlx_core::array::synchronize();
            let oversized_ptr = oversized.buffer_ptr();
            drop(oversized);
            let s_pooled = s_host.add(&zero).unwrap();
            s_pooled.eval();
            drop(s_host);
            mlx_core::array::synchronize();
            assert_eq!(s_pooled.buffer_ptr(), oversized_ptr);
            let GdnDeferredTreeOutcome::Ready(r_p) = km::gdn_verify_tree_deferred_owned(
                &qkv,
                &z,
                &a,
                &b,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                s_pooled,
                &conv_in,
                &prev_qkv,
                &prev_k,
                &prev_v,
                &prev_g,
                &prev_beta,
                &pmask_active,
                &tree_ancestors,
                &conv_taps,
                EPS,
                tiled_heads,
                sigmoid_gate,
                true,
            )
            .unwrap() else {
                panic!("tree pooled not admitted");
            };
            r_p.state_out.eval();
            assert_eq!(
                r_p.state_out.buffer_ptr(),
                oversized_ptr,
                "{tag} pooled 3.5 MiB BufferCache buffer MUST donate in-place"
            );
            assert_eq!(f32_bits(&r_p.state_out), ref_state_bits);

            // Chained 2-step tree donation with `synchronize()`
            let ref_step2 = km::gdn_verify_tree_deferred(
                &qkv,
                &z,
                &a,
                &b,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                &ref_act.state_out,
                &ref_act.conv_out,
                &prev_qkv,
                &prev_k,
                &prev_v,
                &prev_g,
                &prev_beta,
                &pmask_active,
                &tree_ancestors,
                &conv_taps,
                EPS,
                tiled_heads,
                sigmoid_gate,
            )
            .unwrap()
            .expect("tree ref step2 admitted");
            let ref_step2_state_bits = f32_bits(&ref_step2.state_out);

            let init_s = make_gpu_state(&s0_vals, hv);
            let init_ptr = init_s.buffer_ptr();
            let GdnDeferredTreeOutcome::Ready(step1) = km::gdn_verify_tree_deferred_owned(
                &qkv,
                &z,
                &a,
                &b,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                init_s,
                &conv_in,
                &prev_qkv,
                &prev_k,
                &prev_v,
                &prev_g,
                &prev_beta,
                &pmask_active,
                &tree_ancestors,
                &conv_taps,
                EPS,
                tiled_heads,
                sigmoid_gate,
                true,
            )
            .unwrap() else {
                panic!("tree chained step1 not admitted");
            };
            step1.state_out.eval();
            step1.conv_out.eval();
            let s1 = step1.state_out;
            let c1 = step1.conv_out;
            drop(step1.out);
            drop(step1.k_tape);
            drop(step1.v_tape);
            drop(step1.g_tape);
            drop(step1.beta_tape);
            mlx_core::array::synchronize();
            assert_eq!(s1.buffer_ptr(), init_ptr, "{tag} tree step1 MUST donate");

            let GdnDeferredTreeOutcome::Ready(step2) = km::gdn_verify_tree_deferred_owned(
                &qkv,
                &z,
                &a,
                &b,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                s1,
                &c1,
                &prev_qkv,
                &prev_k,
                &prev_v,
                &prev_g,
                &prev_beta,
                &pmask_active,
                &tree_ancestors,
                &conv_taps,
                EPS,
                tiled_heads,
                sigmoid_gate,
                true,
            )
            .unwrap() else {
                panic!("tree chained step2 not admitted");
            };
            step2.state_out.eval();
            assert_eq!(
                step2.state_out.buffer_ptr(),
                init_ptr,
                "{tag} tree step2 MUST reuse step1 exact buffer in-place after synchronize()"
            );
            assert_eq!(f32_bits(&step2.state_out), ref_step2_state_bits);
        }
    }

    if std::env::var_os("MLX_QWEN4_GDN_FORCE_VSPLITS").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("kernels::tests::qwen4_gdn_verify_tree_deferred_metal_inplace_donation_and_safety")
            .arg("--nocapture")
            .env("MLX_QWEN4_GDN_FORCE_VSPLITS", "2")
            .output()
            .expect("spawn tree split-V child test");
        assert!(
            out.status.success(),
            "tree split-V child test failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn qwen4_mhc_mxfp8_cuda_parity() {
    if !cuda_available() {
        return;
    }
    use mlx_core::nn::Activations;

    fn quantize_mxfp8(w: &MxArray) -> (MxArray, MxArray) {
        let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_quantize(
                w.as_raw_ptr(),
                32,
                8,
                c"mxfp8".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize mxfp8 failed");
        assert!(out_b.is_null(), "mxfp8 quantize must not return biases");
        (
            MxArray::from_handle(out_q, "mxfp8_q").unwrap(),
            MxArray::from_handle(out_s, "mxfp8_s").unwrap(),
        )
    }

    fn qmm_mxfp8(x: &MxArray, w: &MxArray, s: &MxArray) -> MxArray {
        let h = unsafe {
            mlx_sys::mlx_quantized_matmul(
                x.as_raw_ptr(),
                w.as_raw_ptr(),
                s.as_raw_ptr(),
                std::ptr::null_mut(),
                true,
                32,
                8,
                c"mxfp8".as_ptr(),
            )
        };
        assert!(!h.is_null(), "mlx_quantized_matmul mxfp8 failed");
        MxArray::from_handle(h, "mxfp8_qmm").unwrap()
    }

    const HC: usize = 4;
    let mut rng = Rng::new(0x4D58_4650);

    for (h, rank) in [(2048usize, 256usize), (2560usize, 320usize)] {
        let w = h * HC;

        // Build MXFP8 down/up/inject weights, including an explicit all-zero
        // group to exercise UE8M0 scale == 0 (2^-127).
        let mut wd_vals: Vec<f32> = (0..rank * w)
            .map(|_| f32_round_bf16(rng.uniform(-0.04, 0.04)))
            .collect();
        wd_vals[0..32].fill(0.0);
        let wd_bf16 = bf16_array(&wd_vals, &[rank as i64, w as i64]);
        let (wd_q, wd_s) = quantize_mxfp8(&wd_bf16);

        let mut wu_vals: Vec<f32> = (0..w * rank)
            .map(|_| f32_round_bf16(rng.uniform(-0.08, 0.08)))
            .collect();
        wu_vals[0..32].fill(0.0);
        let wu_bf16 = bf16_array(&wu_vals, &[w as i64, rank as i64]);
        let (wu_q, wu_s) = quantize_mxfp8(&wu_bf16);

        let mut wi_vals: Vec<f32> = (0..HC * w)
            .map(|_| f32_round_bf16(rng.uniform(-0.04, 0.04)))
            .collect();
        wi_vals[0..32].fill(0.0);
        let wi_bf16 = bf16_array(&wi_vals, &[HC as i64, w as i64]);
        let wi_fp16_bits: Vec<u16> = wi_vals
            .iter()
            .copied()
            .map(|v| f16::from_f32(v).to_bits())
            .collect();
        let wi_fp16 = MxArray::from_float16(&wi_fp16_bits, &[HC as i64, w as i64]).unwrap();
        let wi_fp32 = MxArray::from_float32(&wi_vals, &[HC as i64, w as i64]).unwrap();
        let (wi_q, wi_s) = quantize_mxfp8(&wi_bf16);
        let wi_bf16_t = wi_bf16.transpose(Some(&[1, 0])).unwrap();

        for m in [1usize, 2, 3, 4, 8, 9, 16, 17, 32, 64] {
            let norm_vals: Vec<f32> = (0..m * w)
                .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
                .collect();
            let norm_in = bf16_array(&norm_vals, &[1, m as i64, w as i64]);
            let norm_2d = norm_in.reshape(&[m as i64, w as i64]).unwrap();

            // Unfused MLX MXFP8 reference for down_act and inject_gate
            let ref_down_raw = qmm_mxfp8(&norm_in, &wd_q, &wd_s);
            let ref_down_arr = Activations::silu(&ref_down_raw.div_scalar(4.0).unwrap()).unwrap();
            let ref_down = read_bf16_f32(&ref_down_arr);

            let ref_inj_mxfp8_raw = qmm_mxfp8(&norm_in, &wi_q, &wi_s);
            let ref_inj_mxfp8_arr =
                Activations::sigmoid(&ref_inj_mxfp8_raw.div_scalar(4.0).unwrap())
                    .unwrap()
                    .mul_scalar(2.0)
                    .unwrap();
            let ref_inj_mxfp8 = read_bf16_f32(&ref_inj_mxfp8_arr);

            let ref_inj_dense_raw = norm_2d.matmul(&wi_bf16_t).unwrap();
            let ref_inj_dense_arr =
                Activations::sigmoid(&ref_inj_dense_raw.div_scalar(4.0).unwrap())
                    .unwrap()
                    .mul_scalar(2.0)
                    .unwrap();
            let ref_inj_dense = read_bf16_f32(&ref_inj_dense_arr);

            // 1. inj_mode = 0 (None)
            let (got_d0, got_i0) =
                hc_down_act_mxfp8_cuda(&norm_in, &wd_q, &wd_s, Qwen4HcInjectWeight::None, None)
                    .unwrap()
                    .expect("hc_down_act_mxfp8(None) admitted");
            assert!(got_i0.is_none());
            assert_close(
                &format!("mxfp8 hc_down_act(H={h}, M={m}, None) down"),
                &read_bf16_f32(&got_d0),
                &ref_down,
                5e-2,
                5e-3,
            );

            // 2. inj_mode = 1 (MXFP8 inject)
            let (got_d1, got_i1) = hc_down_act_mxfp8_cuda(
                &norm_in,
                &wd_q,
                &wd_s,
                Qwen4HcInjectWeight::None,
                Some((&wi_q, &wi_s)),
            )
            .unwrap()
            .expect("hc_down_act_mxfp8(MXFP8) admitted");
            assert_close(
                &format!("mxfp8 hc_down_act(H={h}, M={m}, MXFP8) down"),
                &read_bf16_f32(&got_d1),
                &ref_down,
                5e-2,
                5e-3,
            );
            assert_close(
                &format!("mxfp8 hc_down_act(H={h}, M={m}, MXFP8) inj"),
                &read_bf16_f32(got_i1.as_ref().unwrap()),
                &ref_inj_mxfp8,
                5e-2,
                5e-3,
            );

            // 3. inj_mode = 2 (DenseBf16), 3 (DenseFp16), 4 (DenseFp32)
            for (tag_i, inj_w) in [
                ("DenseBf16", Qwen4HcInjectWeight::DenseBf16(&wi_bf16)),
                ("DenseFp16", Qwen4HcInjectWeight::DenseFp16(&wi_fp16)),
                ("DenseFp32", Qwen4HcInjectWeight::DenseFp32(&wi_fp32)),
            ] {
                let (got_dd, got_id) = hc_down_act_mxfp8_cuda(&norm_in, &wd_q, &wd_s, inj_w, None)
                    .unwrap()
                    .expect("hc_down_act_mxfp8(Dense) admitted");
                assert_close(
                    &format!("mxfp8 hc_down_act(H={h}, M={m}, {tag_i}) down"),
                    &read_bf16_f32(&got_dd),
                    &ref_down,
                    5e-2,
                    5e-3,
                );
                assert_close(
                    &format!("mxfp8 hc_down_act(H={h}, M={m}, {tag_i}) inj"),
                    &read_bf16_f32(got_id.as_ref().unwrap()),
                    &ref_inj_dense,
                    5e-2,
                    5e-3,
                );
            }

            // 4. hc_up_mix_mxfp8_cuda vs unfused MLX qmm_mxfp8 + sigmoid * normed -> mean(-2)
            let got_mix = hc_up_mix_mxfp8_cuda(&ref_down_arr, &norm_in, &wu_q, &wu_s)
                .unwrap()
                .expect("hc_up_mix_mxfp8 admitted");
            let ref_up = qmm_mxfp8(&ref_down_arr, &wu_q, &wu_s);
            let ref_mix_arr = Activations::sigmoid(&ref_up)
                .unwrap()
                .mul(&norm_in)
                .unwrap()
                .reshape(&[1, m as i64, HC as i64, h as i64])
                .unwrap()
                .mean(Some(&[-2]), Some(false))
                .unwrap();
            assert_close(
                &format!("mxfp8 hc_up_mix(H={h}, M={m})"),
                &read_bf16_f32(&got_mix),
                &read_bf16_f32(&ref_mix_arr),
                5e-2,
                5e-3,
            );
        }

        // Larger prefill/batch sizes dispatched to `hc_up_mix_mxfp8_cuda` (up to M = 128).
        for m in [65usize, 128] {
            let norm_vals: Vec<f32> = (0..m * w)
                .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
                .collect();
            let norm_in = bf16_array(&norm_vals, &[1, m as i64, w as i64]);
            let ref_down_raw = qmm_mxfp8(&norm_in, &wd_q, &wd_s);
            let ref_down_arr = Activations::silu(&ref_down_raw.div_scalar(4.0).unwrap()).unwrap();

            let got_mix = hc_up_mix_mxfp8_cuda(&ref_down_arr, &norm_in, &wu_q, &wu_s)
                .unwrap()
                .expect("hc_up_mix_mxfp8(65/128) admitted");
            let ref_up = qmm_mxfp8(&ref_down_arr, &wu_q, &wu_s);
            let ref_mix_arr = Activations::sigmoid(&ref_up)
                .unwrap()
                .mul(&norm_in)
                .unwrap()
                .reshape(&[1, m as i64, HC as i64, h as i64])
                .unwrap()
                .mean(Some(&[-2]), Some(false))
                .unwrap();
            assert_close(
                &format!("mxfp8 hc_up_mix(H={h}, M={m})"),
                &read_bf16_f32(&got_mix),
                &read_bf16_f32(&ref_mix_arr),
                5e-2,
                5e-3,
            );
        }

        // Contract guard: conflicting dense + MXFP8 inject must decline cleanly.
        let norm_1 = bf16_array(&vec![0.25f32; w], &[1, 1, w as i64]);
        assert!(
            hc_down_act_mxfp8_cuda(
                &norm_1,
                &wd_q,
                &wd_s,
                Qwen4HcInjectWeight::DenseBf16(&wi_bf16),
                Some((&wi_q, &wi_s)),
            )
            .unwrap()
            .is_none(),
            "conflicting dense + MXFP8 inject must decline cleanly"
        );
    }
}

#[test]
fn qwen4_paged_qsa_batch_with_blocks_cuda_parity() {
    if !cuda_available() {
        eprintln!("skipping qwen4_paged_qsa_batch_with_blocks_cuda_parity: no CUDA GPU");
        return;
    }
    use mlx_core::kernels::qwen4::cuda::{
        PagedQsaBlockSelection, paged_qsa_attention_batch_lanes_tree_cuda,
        paged_qsa_attention_batch_lanes_tree_with_blocks_cuda,
    };

    const HKV: usize = 2;
    const HQ: usize = 8;
    const D: usize = 256;
    const PAGE: usize = 32;
    const ID: usize = 128;
    const IH: usize = 4;
    const TOPK: usize = 512;
    const SPARSE_PAGES: usize = 80; // 80 * 32 = 2560 tokens, 640 index blocks > 512
    const SPARSE_IDX_BLOCKS: usize = SPARSE_PAGES * 8;
    const T_TOT: usize = 4;
    let scale = (D as f32).powf(-0.5);

    let mut rng = Rng::new(0xB10C_4E57);
    let k_pool_vals: Vec<f32> = (0..SPARSE_PAGES * HKV * PAGE * D)
        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
        .collect();
    let v_pool_vals: Vec<f32> = (0..SPARSE_PAGES * HKV * PAGE * D)
        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
        .collect();
    let idx_pool_vals: Vec<f32> = (0..SPARSE_PAGES * 8 * ID)
        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
        .collect();
    let q_vals: Vec<f32> = (0..HQ * T_TOT * D)
        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
        .collect();
    let iq_vals: Vec<f32> = (0..T_TOT * IH * ID)
        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
        .collect();

    let k_pool = bf16_array(
        &k_pool_vals,
        &[SPARSE_PAGES as i64, HKV as i64, PAGE as i64, D as i64],
    );
    let v_pool = bf16_array(
        &v_pool_vals,
        &[SPARSE_PAGES as i64, HKV as i64, PAGE as i64, D as i64],
    );
    let idx_pool = bf16_array(&idx_pool_vals, &[SPARSE_PAGES as i64, 8, ID as i64]);
    let q = bf16_array(&q_vals, &[1, HQ as i64, T_TOT as i64, D as i64]);
    let iq = bf16_array(&iq_vals, &[T_TOT as i64, IH as i64, ID as i64]);

    // -------------------------------------------------------------------------
    // 1. Sparse case: ctx = 2560 > top_k_blocks * 4 (= 2048)
    // -------------------------------------------------------------------------
    {
        let pages: Vec<i32> = (0..SPARSE_PAGES as i32).collect();
        let bt = MxArray::from_int32(&pages, &[1, SPARSE_PAGES as i64]).unwrap();
        let r2l = MxArray::zeros(&[T_TOT as i64], Some(DType::Int32)).unwrap();
        let qends_host = [2557i32, 2558, 2559, 2560];
        let qends = MxArray::from_int32(&qends_host, &[T_TOT as i64]).unwrap();
        let lnb = MxArray::from_int32(&[SPARSE_IDX_BLOCKS as i32], &[1]).unwrap();

        let ref_attn = paged_qsa_attention_batch_lanes_tree_cuda(
            &q,
            Some(&iq),
            None,
            &k_pool,
            &v_pool,
            None,
            None,
            Some(&idx_pool),
            &bt,
            &r2l,
            &qends,
            &lnb,
            None,
            None,
            None,
            scale,
            TOPK,
            None,
        )
        .unwrap()
        .expect("sparse paged QSA baseline must be admitted");

        let (got_attn, sel): (MxArray, PagedQsaBlockSelection) =
            paged_qsa_attention_batch_lanes_tree_with_blocks_cuda(
                &q,
                Some(&iq),
                None,
                &k_pool,
                &v_pool,
                None,
                None,
                Some(&idx_pool),
                &bt,
                &r2l,
                &qends,
                &lnb,
                None,
                None,
                None,
                scale,
                TOPK,
                None,
            )
            .unwrap()
            .expect("sparse paged QSA with_blocks must be admitted");

        assert_eq!(
            got_attn.to_uint16_native().unwrap(),
            ref_attn.to_uint16_native().unwrap(),
            "sparse out_attn must be bit-identical"
        );
        assert_eq!(
            sel.block_ids.shape().unwrap().as_ref(),
            &[T_TOT as i64, TOPK as i64]
        );
        assert_eq!(sel.block_ids.dtype().unwrap(), DType::Int32);
        assert_eq!(sel.num_selected.shape().unwrap().as_ref(), &[T_TOT as i64]);
        assert_eq!(sel.num_selected.dtype().unwrap(), DType::Int32);
        assert_eq!(sel.row_is_dense.shape().unwrap().as_ref(), &[T_TOT as i64]);
        assert_eq!(sel.row_is_dense.dtype().unwrap(), DType::Int32);

        let block_ids = sel.block_ids.to_int32().unwrap();
        let num_selected = sel.num_selected.to_int32().unwrap();
        let row_is_dense = sel.row_is_dense.to_int32().unwrap();
        for r in 0..T_TOT {
            assert_eq!(
                row_is_dense[r], 0,
                "sparse row {r} must have row_is_dense==0"
            );
            assert_eq!(
                num_selected[r], TOPK as i32,
                "sparse row {r} must select exactly {TOPK} blocks"
            );
            let complete = (qends_host[r] / 4).min(SPARSE_IDX_BLOCKS as i32);
            let row_slice = &block_ids[r * TOPK..(r + 1) * TOPK];
            for i in 0..TOPK {
                let b = row_slice[i];
                assert!(
                    b >= 0 && b < complete && b < SPARSE_IDX_BLOCKS as i32,
                    "sparse row {r} slot {i}: invalid block id {b} (complete={complete})"
                );
                if i > 0 {
                    assert!(
                        row_slice[i - 1] < b,
                        "sparse row {r} block_ids must be strictly ascending: [{}]={} >= [{}]={}",
                        i - 1,
                        row_slice[i - 1],
                        i,
                        b
                    );
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Dense case: ctx = 512 <= top_k_blocks * 4 (= 2048), all_dense == true
    // -------------------------------------------------------------------------
    {
        const DENSE_PAGES: usize = 16; // 16 * 32 = 512 tokens, 128 blocks <= 512
        let pages: Vec<i32> = (0..DENSE_PAGES as i32).collect();
        let bt = MxArray::from_int32(&pages, &[1, DENSE_PAGES as i64]).unwrap();
        let r2l = MxArray::zeros(&[T_TOT as i64], Some(DType::Int32)).unwrap();
        let qends = MxArray::from_int32(&[509, 510, 511, 512], &[T_TOT as i64]).unwrap();
        let lnb = MxArray::from_int32(&[(DENSE_PAGES * 8) as i32], &[1]).unwrap();

        let ref_attn = paged_qsa_attention_batch_lanes_tree_cuda(
            &q, None, None, &k_pool, &v_pool, None, None, None, &bt, &r2l, &qends, &lnb, None,
            None, None, scale, TOPK, None,
        )
        .unwrap()
        .expect("dense paged QSA baseline must be admitted");

        let (got_attn, sel) = paged_qsa_attention_batch_lanes_tree_with_blocks_cuda(
            &q, None, None, &k_pool, &v_pool, None, None, None, &bt, &r2l, &qends, &lnb, None,
            None, None, scale, TOPK, None,
        )
        .unwrap()
        .expect("dense paged QSA with_blocks must be admitted");

        assert_eq!(
            got_attn.to_uint16_native().unwrap(),
            ref_attn.to_uint16_native().unwrap(),
            "dense out_attn must be bit-identical"
        );
        assert_eq!(
            sel.block_ids.shape().unwrap().as_ref(),
            &[T_TOT as i64, TOPK as i64]
        );
        assert_eq!(sel.block_ids.dtype().unwrap(), DType::Int32);
        assert_eq!(sel.num_selected.shape().unwrap().as_ref(), &[T_TOT as i64]);
        assert_eq!(sel.num_selected.dtype().unwrap(), DType::Int32);
        assert_eq!(sel.row_is_dense.shape().unwrap().as_ref(), &[T_TOT as i64]);
        assert_eq!(sel.row_is_dense.dtype().unwrap(), DType::Int32);

        let block_ids = sel.block_ids.to_int32().unwrap();
        let num_selected = sel.num_selected.to_int32().unwrap();
        let row_is_dense = sel.row_is_dense.to_int32().unwrap();
        for r in 0..T_TOT {
            assert_eq!(
                row_is_dense[r], 1,
                "dense row {r} must have row_is_dense==1"
            );
            assert_eq!(
                num_selected[r], 0,
                "dense row {r} must have num_selected==0"
            );
            assert!(
                block_ids[r * TOPK..(r + 1) * TOPK].iter().all(|&b| b == 0),
                "dense row {r} block_ids must be zero-filled"
            );
        }
    }

    // -------------------------------------------------------------------------
    // 3. Mixed-lane case: lane 0 dense (ctx=128), lane 1 sparse (ctx=2560)
    // -------------------------------------------------------------------------
    {
        let mut bt_flat = vec![-1i32; 2 * SPARSE_PAGES];
        for (p, slot) in bt_flat.iter_mut().enumerate().take(4) {
            *slot = p as i32;
        }
        for p in 0..SPARSE_PAGES {
            bt_flat[SPARSE_PAGES + p] = p as i32;
        }
        let bt = MxArray::from_int32(&bt_flat, &[2, SPARSE_PAGES as i64]).unwrap();
        let r2l = MxArray::from_int32(&[0, 0, 1, 1], &[T_TOT as i64]).unwrap();
        let qends_host = [127i32, 128, 2559, 2560];
        let qends = MxArray::from_int32(&qends_host, &[T_TOT as i64]).unwrap();
        let lnb = MxArray::from_int32(&[32, SPARSE_IDX_BLOCKS as i32], &[2]).unwrap();

        let ref_attn = paged_qsa_attention_batch_lanes_tree_cuda(
            &q,
            Some(&iq),
            None,
            &k_pool,
            &v_pool,
            None,
            None,
            Some(&idx_pool),
            &bt,
            &r2l,
            &qends,
            &lnb,
            None,
            None,
            None,
            scale,
            TOPK,
            None,
        )
        .unwrap()
        .expect("mixed paged QSA baseline must be admitted");

        let (got_attn, sel) = paged_qsa_attention_batch_lanes_tree_with_blocks_cuda(
            &q,
            Some(&iq),
            None,
            &k_pool,
            &v_pool,
            None,
            None,
            Some(&idx_pool),
            &bt,
            &r2l,
            &qends,
            &lnb,
            None,
            None,
            None,
            scale,
            TOPK,
            None,
        )
        .unwrap()
        .expect("mixed paged QSA with_blocks must be admitted");

        assert_eq!(
            got_attn.to_uint16_native().unwrap(),
            ref_attn.to_uint16_native().unwrap(),
            "mixed out_attn must be bit-identical"
        );
        let block_ids = sel.block_ids.to_int32().unwrap();
        let num_selected = sel.num_selected.to_int32().unwrap();
        let row_is_dense = sel.row_is_dense.to_int32().unwrap();
        for r in 0..2 {
            assert_eq!(
                row_is_dense[r], 1,
                "mixed dense row {r} must have row_is_dense==1"
            );
            assert_eq!(
                num_selected[r], 0,
                "mixed dense row {r} must have num_selected==0"
            );
        }
        for r in 2..4 {
            assert_eq!(
                row_is_dense[r], 0,
                "mixed sparse row {r} must have row_is_dense==0"
            );
            assert_eq!(num_selected[r], TOPK as i32);
            let complete = (qends_host[r] / 4).min(SPARSE_IDX_BLOCKS as i32);
            let row_slice = &block_ids[r * TOPK..(r + 1) * TOPK];
            for i in 0..TOPK {
                let b = row_slice[i];
                assert!(b >= 0 && b < complete);
                if i > 0 {
                    assert!(row_slice[i - 1] < b);
                }
            }
        }
    }
}

#[test]
fn qwen4_gdn_tree_batch_lanes_deferred_conv_zero_ulp_parity() {
    if !cuda_available() {
        return;
    }
    const D: usize = 128;
    const EPS: f64 = 1e-6;
    let mut rng = Rng::new(0xD3F3_C047);

    struct LaneCfg {
        parents: Vec<i32>,
        prev_keep: usize,
        prev_local_idx: Vec<i32>,
        shared_prev_off: Option<usize>,
        defer_conv: bool,
    }

    // 4-lane heterogeneous case exercising:
    //  - Lane 0: prev_keep == 0, defer_conv == false (read-only conv & state alias)
    //  - Lane 1: pk = 1 (< 3), non-contiguous prev_indices, per-lane [1, 8, W] prev_qkv
    //  - Lane 2: pk = 2 (< 3), non-contiguous prev_indices on wave-shared [16, W] at off=0
    //  - Lane 3: pk = 5 (>= 3), non-contiguous prev_indices on wave-shared [16, W] at off=8
    // Plus a second case where one active_prev_mask lane has defer_conv == false
    // (conv already settled, only state deferred) alongside pk=1 and pk=4 deferred conv lanes.
    let cases: Vec<(&str, usize, usize, bool, bool, Vec<LaneCfg>)> = vec![
        (
            "L4_deferred_conv_pk_lt3_and_ge3_tiled_sigmoid",
            16,
            48,
            true,
            true,
            vec![
                LaneCfg {
                    parents: vec![-1, 0, 1, 0, 3],
                    prev_keep: 0,
                    prev_local_idx: vec![],
                    shared_prev_off: None,
                    defer_conv: false,
                },
                LaneCfg {
                    parents: vec![-1, 0, 1, 2, 0, 4, 5],
                    prev_keep: 1,
                    prev_local_idx: vec![4],
                    shared_prev_off: None,
                    defer_conv: true,
                },
                LaneCfg {
                    parents: vec![-1, 0, 0, 1, 3, 4],
                    prev_keep: 2,
                    prev_local_idx: vec![1, 6],
                    shared_prev_off: Some(0),
                    defer_conv: true,
                },
                LaneCfg {
                    parents: vec![-1, 0, 1, 2, 3, 1, 5, 6],
                    prev_keep: 5,
                    prev_local_idx: vec![0, 2, 3, 5, 7],
                    shared_prev_off: Some(8),
                    defer_conv: true,
                },
            ],
        ),
        (
            "L3_mixed_conv_mask_nontiled_silu",
            16,
            32,
            false,
            false,
            vec![
                LaneCfg {
                    parents: vec![-1, 0, 1, 2],
                    prev_keep: 2,
                    prev_local_idx: vec![0, 3],
                    shared_prev_off: None,
                    defer_conv: false,
                },
                LaneCfg {
                    parents: vec![-1, 0, 0, 2, 3],
                    prev_keep: 1,
                    prev_local_idx: vec![5],
                    shared_prev_off: None,
                    defer_conv: true,
                },
                LaneCfg {
                    parents: vec![-1, 0, 1, 2, 3, 4],
                    prev_keep: 4,
                    prev_local_idx: vec![0, 1, 4, 6],
                    shared_prev_off: None,
                    defer_conv: true,
                },
            ],
        ),
    ];

    for (tag, hk, hv, tiled_heads, sigmoid_gate, lane_cfgs) in cases {
        let num_lanes = lane_cfgs.len();
        let w = (2 * hk + hv) * D;
        let z_dim = hv * D;
        let t_tot: usize = lane_cfgs.iter().map(|c| c.parents.len()).sum();

        let qkv_v: Vec<f32> = (0..t_tot * w)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let z_v: Vec<f32> = (0..t_tot * z_dim)
            .map(|_| f32_round_bf16(rng.uniform(-1.5, 1.5)))
            .collect();
        let a_v: Vec<f32> = (0..t_tot * hv)
            .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
            .collect();
        let b_v: Vec<f32> = (0..t_tot * hv)
            .map(|_| f32_round_bf16(rng.uniform(-1.2, 1.2)))
            .collect();
        let conv_w_v: Vec<f32> = (0..w * 4).map(|_| rng.uniform(-0.3, 0.3)).collect();
        let scale_v: Vec<f32> = (0..hv).map(|_| rng.uniform(-0.8, -0.05)).collect();
        let dt_v: Vec<f32> = (0..hv).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let norm_w_v: Vec<f32> = (0..D)
            .map(|_| f32_round_bf16(rng.uniform(0.5, 1.5)))
            .collect();

        let qkv_all = bf16_array(&qkv_v, &[1, t_tot as i64, w as i64]);
        let z_all = bf16_array(&z_v, &[1, t_tot as i64, z_dim as i64]);
        let a_all = bf16_array(&a_v, &[1, t_tot as i64, hv as i64]);
        let b_all = bf16_array(&b_v, &[1, t_tot as i64, hv as i64]);
        let conv_w = MxArray::from_float32(&conv_w_v, &[w as i64, 4]).unwrap();
        let scale = MxArray::from_float32(&scale_v, &[hv as i64]).unwrap();
        let dt = MxArray::from_float32(&dt_v, &[hv as i64]).unwrap();
        let norm_w = bf16_array(&norm_w_v, &[D as i64]);

        let shared_pqkv_v: Vec<f32> = (0..16 * w)
            .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
            .collect();
        let shared_pk_v: Vec<f32> = (0..16 * hk * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.3, 0.3)))
            .collect();
        let shared_pv_v: Vec<f32> = (0..16 * hv * D)
            .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
            .collect();
        let shared_pg_v: Vec<f32> = (0..16 * hv).map(|_| rng.uniform(0.85, 0.99)).collect();
        let shared_pb_v: Vec<f32> = (0..16 * hv).map(|_| rng.uniform(0.05, 0.95)).collect();
        let shared_pqkv = bf16_array(&shared_pqkv_v, &[16, w as i64]);
        shared_pqkv.eval();
        let shared_pqkv_bits = shared_pqkv.to_uint16_native().unwrap();
        let shared_pk = bf16_array(&shared_pk_v, &[16, hk as i64, D as i64]);
        let shared_pv = bf16_array(&shared_pv_v, &[16, hv as i64, D as i64]);
        let shared_pg = MxArray::from_float32(&shared_pg_v, &[16, hv as i64]).unwrap();
        let shared_pb = MxArray::from_float32(&shared_pb_v, &[16, hv as i64]).unwrap();

        let mut row_offsets = vec![0i32];
        let mut all_conv_taps = Vec::with_capacity(t_tot * 4);
        let mut all_parents = Vec::with_capacity(t_tot);
        let mut prev_keep_host = vec![0i32; num_lanes];
        let mut prev_indices_host = vec![0i32; num_lanes * 16];
        let mut active_prev_mask = 0u32;
        let mut active_prev_conv_mask = 0u32;

        let mut state_ins = Vec::with_capacity(num_lanes);
        let mut conv_ins = Vec::with_capacity(num_lanes);
        let mut conv_in_bits = Vec::with_capacity(num_lanes);
        let mut prev_qkvs = Vec::with_capacity(num_lanes);
        let mut prev_qkv_bits = Vec::with_capacity(num_lanes);
        let mut prev_ks = Vec::with_capacity(num_lanes);
        let mut prev_vs = Vec::with_capacity(num_lanes);
        let mut prev_gs = Vec::with_capacity(num_lanes);
        let mut prev_bs = Vec::with_capacity(num_lanes);

        let mut cursor = 0i32;
        for (l, cfg) in lane_cfgs.iter().enumerate() {
            cursor += cfg.parents.len() as i32;
            row_offsets.push(cursor);
            all_conv_taps.extend_from_slice(&build_conv_taps_for_tree(&cfg.parents));
            all_parents.extend_from_slice(&cfg.parents);

            let s_v: Vec<f32> = (0..hv * D * D).map(|_| rng.uniform(-0.2, 0.2)).collect();
            let s_arr = MxArray::from_float32(&s_v, &[1, hv as i64, D as i64, D as i64]).unwrap();
            s_arr.eval();
            state_ins.push(s_arr);

            let c_v: Vec<f32> = (0..3 * w)
                .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
                .collect();
            let c_arr = bf16_array(&c_v, &[3, w as i64]);
            c_arr.eval();
            conv_in_bits.push(c_arr.to_uint16_native().unwrap());
            conv_ins.push(c_arr);

            if cfg.prev_keep > 0 {
                active_prev_mask |= 1u32 << l;
                if cfg.defer_conv {
                    active_prev_conv_mask |= 1u32 << l;
                }
                prev_keep_host[l] = cfg.prev_keep as i32;
                let base_off = cfg.shared_prev_off.unwrap_or(0) as i32;
                for j in 0..cfg.prev_keep {
                    prev_indices_host[l * 16 + j] = base_off + cfg.prev_local_idx[j];
                }
                if cfg.shared_prev_off.is_some() {
                    prev_qkvs.push(shared_pqkv.clone());
                    prev_qkv_bits.push(shared_pqkv_bits.clone());
                    prev_ks.push(shared_pk.clone());
                    prev_vs.push(shared_pv.clone());
                    prev_gs.push(shared_pg.clone());
                    prev_bs.push(shared_pb.clone());
                } else {
                    let s_len = 8i64;
                    let pqkv_v: Vec<f32> = (0..s_len as usize * w)
                        .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
                        .collect();
                    let pqkv_arr = bf16_array(&pqkv_v, &[1, s_len, w as i64]);
                    pqkv_arr.eval();
                    prev_qkv_bits.push(pqkv_arr.to_uint16_native().unwrap());
                    prev_qkvs.push(pqkv_arr);

                    let pk_v: Vec<f32> = (0..s_len as usize * hk * D)
                        .map(|_| f32_round_bf16(rng.uniform(-0.3, 0.3)))
                        .collect();
                    let pv_v: Vec<f32> = (0..s_len as usize * hv * D)
                        .map(|_| f32_round_bf16(rng.uniform(-0.4, 0.4)))
                        .collect();
                    let pg_v: Vec<f32> = (0..s_len as usize * hv)
                        .map(|_| rng.uniform(0.85, 0.99))
                        .collect();
                    let pb_v: Vec<f32> = (0..s_len as usize * hv)
                        .map(|_| rng.uniform(0.05, 0.95))
                        .collect();
                    prev_ks.push(bf16_array(&pk_v, &[1, s_len, hk as i64, D as i64]));
                    prev_vs.push(bf16_array(&pv_v, &[1, s_len, hv as i64, D as i64]));
                    prev_gs.push(MxArray::from_float32(&pg_v, &[1, s_len, hv as i64]).unwrap());
                    prev_bs.push(MxArray::from_float32(&pb_v, &[1, s_len, hv as i64]).unwrap());
                }
            } else {
                let zqkv = MxArray::zeros(&[1, w as i64], Some(DType::BFloat16)).unwrap();
                zqkv.eval();
                prev_qkv_bits.push(zqkv.to_uint16_native().unwrap());
                prev_qkvs.push(zqkv);
                prev_ks.push(
                    MxArray::zeros(&[1, hk as i64, D as i64], Some(DType::BFloat16)).unwrap(),
                );
                prev_vs.push(
                    MxArray::zeros(&[1, hv as i64, D as i64], Some(DType::BFloat16)).unwrap(),
                );
                prev_gs.push(MxArray::zeros(&[1, hv as i64], Some(DType::Float32)).unwrap());
                prev_bs.push(MxArray::zeros(&[1, hv as i64], Some(DType::Float32)).unwrap());
            }
        }

        let roff_arr = MxArray::from_int32(&row_offsets, &[(num_lanes + 1) as i64]).unwrap();
        let taps_arr = MxArray::from_int32(&all_conv_taps, &[t_tot as i64, 4]).unwrap();
        let parent_arr = MxArray::from_int32(&all_parents, &[t_tot as i64]).unwrap();
        let pkeep_arr = MxArray::from_int32(&prev_keep_host, &[num_lanes as i64]).unwrap();
        let pidx_arr = MxArray::from_int32(&prev_indices_host, &[num_lanes as i64, 16]).unwrap();

        // CPU/per-lane reference: explicitly build settled pre-wave conv[l], then
        // run per-lane `prepare_tree` + `tree_step_deferred_with_gate`.
        let mut ref_settled_conv_bits = Vec::with_capacity(num_lanes);
        let mut ref_outs = Vec::with_capacity(num_lanes);
        let mut ref_ks = Vec::with_capacity(num_lanes);
        let mut ref_vs = Vec::with_capacity(num_lanes);
        let mut ref_gs = Vec::with_capacity(num_lanes);
        let mut ref_bs = Vec::with_capacity(num_lanes);
        let mut ref_states = Vec::with_capacity(num_lanes);
        for (l, cfg) in lane_cfgs.iter().enumerate() {
            let settled_bits = if (active_prev_conv_mask & (1u32 << l)) != 0 {
                let pk = cfg.prev_keep;
                let mut rows = Vec::with_capacity(3 * w);
                for hr in 0..3 {
                    let src = pk + hr;
                    if src < 3 {
                        rows.extend_from_slice(&conv_in_bits[l][src * w..(src + 1) * w]);
                    } else {
                        let idx = prev_indices_host[l * 16 + (src - 3)] as usize;
                        rows.extend_from_slice(&prev_qkv_bits[l][idx * w..(idx + 1) * w]);
                    }
                }
                rows
            } else {
                conv_in_bits[l].clone()
            };
            let settled_conv = MxArray::from_bfloat16(&settled_bits, &[3, w as i64]).unwrap();
            ref_settled_conv_bits.push(settled_bits);

            let lo = row_offsets[l] as i64;
            let hi = row_offsets[l + 1] as i64;
            let r_l = (hi - lo) as usize;
            let qkv_l = qkv_all.slice_axis(1, lo, hi).unwrap();
            let a_l = a_all.slice_axis(1, lo, hi).unwrap();
            let b_l = b_all.slice_axis(1, lo, hi).unwrap();
            let z_l = z_all.slice_axis(1, lo, hi).unwrap();
            let taps_l =
                MxArray::from_int32(&build_conv_taps_for_tree(&cfg.parents), &[r_l as i64, 4])
                    .unwrap();
            let par_l = MxArray::from_int32(&cfg.parents, &[r_l as i64]).unwrap();
            let [ql, kl, vl, gl, bl, _] = gdn_hooks::prepare_tree(
                &qkv_l,
                &a_l,
                &b_l,
                &conv_w,
                &settled_conv,
                &scale,
                &dt,
                &taps_l,
                false,
                false,
            )
            .unwrap()
            .expect("prepare_tree admitted");

            let (pk4, pv4, pg3, pb3, pidx_opt) = if cfg.prev_keep > 0 {
                let (k4, v4, g3, b3) = if let Some(off) = cfg.shared_prev_off {
                    (
                        prev_ks[l]
                            .slice_axis(0, off as i64, off as i64 + 8)
                            .unwrap()
                            .expand_dims(0)
                            .unwrap(),
                        prev_vs[l]
                            .slice_axis(0, off as i64, off as i64 + 8)
                            .unwrap()
                            .expand_dims(0)
                            .unwrap(),
                        prev_gs[l]
                            .slice_axis(0, off as i64, off as i64 + 8)
                            .unwrap()
                            .expand_dims(0)
                            .unwrap(),
                        prev_bs[l]
                            .slice_axis(0, off as i64, off as i64 + 8)
                            .unwrap()
                            .expand_dims(0)
                            .unwrap(),
                    )
                } else {
                    (
                        prev_ks[l].clone(),
                        prev_vs[l].clone(),
                        prev_gs[l].clone(),
                        prev_bs[l].clone(),
                    )
                };
                let idx_arr =
                    MxArray::from_int32(&cfg.prev_local_idx, &[cfg.prev_local_idx.len() as i64])
                        .unwrap();
                (Some(k4), Some(v4), Some(g3), Some(b3), Some(idx_arr))
            } else {
                (None, None, None, None, None)
            };
            let pending = if cfg.prev_keep > 0 {
                Some((
                    pk4.as_ref().unwrap(),
                    pv4.as_ref().unwrap(),
                    pg3.as_ref().unwrap(),
                    pb3.as_ref().unwrap(),
                    cfg.prev_keep as i32,
                    pidx_opt.as_ref(),
                ))
            } else {
                None
            };
            let (out_l, state_l) = gdn_hooks::tree_step_deferred_with_gate(
                &ql,
                &kl,
                &vl,
                &gl,
                &bl,
                &state_ins[l],
                pending,
                &par_l,
                &z_l,
                &norm_w,
                EPS as f32,
                tiled_heads,
                sigmoid_gate,
            )
            .unwrap()
            .expect("tree_step_deferred_with_gate admitted");
            ref_outs.push(out_l);
            ref_ks.push(kl);
            ref_vs.push(vl);
            ref_gs.push(gl);
            ref_bs.push(bl);
            ref_states.push(state_l);
        }

        let conv_in_ptrs: Vec<*const std::ffi::c_void> =
            conv_ins.iter().map(MxArray::storage_ptr).collect();
        let s_refs: Vec<&MxArray> = state_ins.iter().collect();
        let c_refs: Vec<&MxArray> = conv_ins.iter().collect();
        let pqkv_refs: Vec<&MxArray> = prev_qkvs.iter().collect();
        let pk_refs: Vec<&MxArray> = prev_ks.iter().collect();
        let pv_refs: Vec<&MxArray> = prev_vs.iter().collect();
        let pg_refs: Vec<&MxArray> = prev_gs.iter().collect();
        let pb_refs: Vec<&MxArray> = prev_bs.iter().collect();
        let got = gdn_tree_batch_lanes_cuda(
            &qkv_all,
            &z_all,
            &a_all,
            &b_all,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &roff_arr,
            &taps_arr,
            &parent_arr,
            &pkeep_arr,
            &pidx_arr,
            &s_refs,
            &c_refs,
            &pqkv_refs,
            &pk_refs,
            &pv_refs,
            &pg_refs,
            &pb_refs,
            active_prev_mask,
            active_prev_conv_mask,
            0,
            EPS,
            tiled_heads,
            sigmoid_gate,
        )
        .unwrap()
        .expect("deferred-conv gdn_tree_batch_lanes_cuda admitted");

        let got_out_bits = got.out.to_uint16_native().unwrap();
        let got_k_bits = got.k_tape.to_uint16_native().unwrap();
        let got_v_bits = got.v_tape.to_uint16_native().unwrap();
        let got_g_f32 = got.g_tape.to_float32().unwrap();
        let got_b_f32 = got.beta_tape.to_float32().unwrap();

        for l in 0..num_lanes {
            let lo = row_offsets[l] as usize;
            let hi = row_offsets[l + 1] as usize;
            assert_eq!(
                got.conv_outs[l].to_uint16_native().unwrap(),
                ref_settled_conv_bits[l],
                "{tag} lane {l}: settled conv_out 0-ULP mismatch"
            );
            let got_c_ptr = got.conv_outs[l].storage_ptr();
            if (active_prev_conv_mask & (1u32 << l)) != 0 {
                assert_ne!(
                    got_c_ptr, conv_in_ptrs[l],
                    "{tag} lane {l}: active_prev_conv_mask bit=1 MUST allocate fresh conv_out"
                );
            } else {
                assert_eq!(
                    got_c_ptr, conv_in_ptrs[l],
                    "{tag} lane {l}: active_prev_conv_mask bit=0 MUST alias conv_in read-only"
                );
            }
            assert_eq!(
                conv_ins[l].to_uint16_native().unwrap(),
                conv_in_bits[l],
                "{tag} lane {l}: conv_in was mutated!"
            );
            assert_eq!(
                &got_out_bits[lo * z_dim..hi * z_dim],
                &ref_outs[l].to_uint16_native().unwrap()[..],
                "{tag} lane {l}: out (q + recurrent) 0-ULP mismatch"
            );
            assert_eq!(
                &got_k_bits[lo * hk * D..hi * hk * D],
                &ref_ks[l].to_uint16_native().unwrap()[..],
                "{tag} lane {l}: k_tape 0-ULP mismatch"
            );
            assert_eq!(
                &got_v_bits[lo * hv * D..hi * hv * D],
                &ref_vs[l].to_uint16_native().unwrap()[..],
                "{tag} lane {l}: v_tape 0-ULP mismatch"
            );
            let ref_g_bits: Vec<u32> = ref_gs[l]
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let got_g_bits: Vec<u32> = got_g_f32[lo * hv..hi * hv]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                got_g_bits, ref_g_bits,
                "{tag} lane {l}: g_tape 0-ULP mismatch"
            );
            let ref_b_bits: Vec<u32> = ref_bs[l]
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let got_b_bits: Vec<u32> = got_b_f32[lo * hv..hi * hv]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                got_b_bits, ref_b_bits,
                "{tag} lane {l}: beta_tape 0-ULP mismatch"
            );
            let got_s_bits: Vec<u32> = got.state_outs[l]
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let ref_s_bits: Vec<u32> = ref_states[l]
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                got_s_bits, ref_s_bits,
                "{tag} lane {l}: state_out 0-ULP mismatch"
            );
        }
    }
}

#[test]
fn qwen4_paged_kv_compact_rows_batch_cuda_parity() {
    if !cuda_available() {
        return;
    }
    const NUM_BLOCKS: usize = 16;
    const HKV: usize = 2;
    const BLOCK_SIZE: usize = 8;
    const D_BF16: usize = 256;
    const D_NVFP4_BYTES: usize = 128; // D=256 packed 4-bit
    const S_NVFP4_BYTES: usize = 16; // D/16=16

    // 4 lanes with disjoint physical slot ranges and varying keep_l: [0, 3, 7, 16].
    // Within each active lane, src_slots and dst_slots overlap (forward shift,
    // backward shift, cyclic permutation, cross-page moves, and identity s == d)
    // so register staging is required for correctness.
    let lane_moves: [(&[i32], &[i32]); 4] = [
        // Lane 0 (pages 0..2, slots 0..16): keep = 0
        (&[], &[]),
        // Lane 1 (pages 2..4, slots 16..32): keep = 3 (3-cycle spanning page boundary)
        (&[22, 23, 24], &[23, 24, 22]),
        // Lane 2 (pages 4..8, slots 32..64): keep = 7 (overlapping forward/backward + identity)
        (&[33, 34, 35, 40, 41, 42, 43], &[34, 35, 36, 40, 42, 41, 33]),
        // Lane 3 (pages 8..16, slots 64..128): keep = 16 (overlapping permutation across 4 pages)
        (
            &[
                64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 80, 81, 88, 95,
            ],
            &[
                65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 64, 81, 80, 95, 88,
            ],
        ),
    ];

    let mut all_src = Vec::new();
    let mut all_dst = Vec::new();
    let mut lane_offsets = vec![0i32];
    for (src, dst) in lane_moves {
        assert_eq!(src.len(), dst.len());
        all_src.extend_from_slice(src);
        all_dst.extend_from_slice(dst);
        lane_offsets.push(all_src.len() as i32);
    }
    assert_eq!(lane_offsets, vec![0, 0, 3, 10, 26]);

    let src_batch_arr = MxArray::from_int32(&all_src, &[all_src.len() as i64]).unwrap();
    let dst_batch_arr = MxArray::from_int32(&all_dst, &[all_dst.len() as i64]).unwrap();

    let mut rng = Rng::new(0xBA7C_4C0D);

    // 1. BF16 pools
    {
        let n_elems = NUM_BLOCKS * HKV * BLOCK_SIZE * D_BF16;
        let k_init_bits: Vec<u16> = (0..n_elems)
            .map(|_| (rng.next_u32() >> 16) as u16)
            .collect();
        let v_init_bits: Vec<u16> = (0..n_elems)
            .map(|_| (rng.next_u32() >> 16) as u16)
            .collect();
        let shape = [
            NUM_BLOCKS as i64,
            HKV as i64,
            BLOCK_SIZE as i64,
            D_BF16 as i64,
        ];

        let mut ref_k = MxArray::from_bfloat16(&k_init_bits, &shape).unwrap();
        let mut ref_v = MxArray::from_bfloat16(&v_init_bits, &shape).unwrap();
        for (src, dst) in lane_moves {
            if src.is_empty() {
                continue;
            }
            let s_arr = MxArray::from_int32(src, &[src.len() as i64]).unwrap();
            let d_arr = MxArray::from_int32(dst, &[dst.len() as i64]).unwrap();
            let (nk, nv, ks, vs) =
                paged_kv_compact_rows_cuda(&ref_k, &ref_v, None, None, &s_arr, &d_arr, src.len())
                    .unwrap()
                    .expect("BF16 per-lane paged_kv_compact_rows_cuda admitted");
            assert!(ks.is_none() && vs.is_none());
            ref_k = nk;
            ref_v = nv;
        }
        MxArray::eval_arrays(&[&ref_k, &ref_v]).unwrap();

        let kp = MxArray::from_bfloat16(&k_init_bits, &shape).unwrap();
        let vp = MxArray::from_bfloat16(&v_init_bits, &shape).unwrap();
        let (got_k, got_v, got_ks, got_vs) = paged_kv_compact_rows_batch_cuda(
            &kp,
            &vp,
            None,
            None,
            &src_batch_arr,
            &dst_batch_arr,
            &lane_offsets,
        )
        .unwrap()
        .expect("BF16 paged_kv_compact_rows_batch_cuda admitted");
        assert!(got_ks.is_none() && got_vs.is_none());
        MxArray::eval_arrays(&[&got_k, &got_v]).unwrap();

        assert_eq!(
            got_k.to_uint16_native().unwrap(),
            ref_k.to_uint16_native().unwrap(),
            "BF16 batched compact k_pool mismatch vs per-lane"
        );
        assert_eq!(
            got_v.to_uint16_native().unwrap(),
            ref_v.to_uint16_native().unwrap(),
            "BF16 batched compact v_pool mismatch vs per-lane"
        );

        // Negative validation: per-lane segment > 16, non-monotonic offsets,
        // non-zero start, and out-of-bounds end must all return Ok(None) cleanly.
        let src_17 = MxArray::from_int32(&(0..17i32).collect::<Vec<_>>(), &[17]).unwrap();
        let dst_17 = MxArray::from_int32(&(1..18i32).collect::<Vec<_>>(), &[17]).unwrap();
        assert!(
            paged_kv_compact_rows_batch_cuda(&kp, &vp, None, None, &src_17, &dst_17, &[0, 17])
                .unwrap()
                .is_none(),
            "BF16 batched compact must reject per-lane segment > 16"
        );
        assert!(
            paged_kv_compact_rows_batch_cuda(
                &kp,
                &vp,
                None,
                None,
                &src_batch_arr,
                &dst_batch_arr,
                &[0, 5, 3]
            )
            .unwrap()
            .is_none(),
            "BF16 batched compact must reject non-monotonic lane_offsets"
        );
        assert!(
            paged_kv_compact_rows_batch_cuda(
                &kp,
                &vp,
                None,
                None,
                &src_batch_arr,
                &dst_batch_arr,
                &[1, 3]
            )
            .unwrap()
            .is_none(),
            "BF16 batched compact must reject lane_offsets[0] != 0"
        );
        assert!(
            paged_kv_compact_rows_batch_cuda(
                &kp,
                &vp,
                None,
                None,
                &src_batch_arr,
                &dst_batch_arr,
                &[0, 10, 20, 30]
            )
            .unwrap()
            .is_none(),
            "BF16 batched compact must reject lane_offsets[num_lanes] > src.shape(0)"
        );
    }

    // 2. NVFP4 pools + scale planes
    {
        let d_elems = NUM_BLOCKS * HKV * BLOCK_SIZE * D_NVFP4_BYTES;
        let s_elems = NUM_BLOCKS * HKV * BLOCK_SIZE * S_NVFP4_BYTES;
        let k_data_init: Vec<u8> = (0..d_elems).map(|_| (rng.next_u32() >> 24) as u8).collect();
        let v_data_init: Vec<u8> = (0..d_elems).map(|_| (rng.next_u32() >> 24) as u8).collect();
        let k_scale_init: Vec<u8> = (0..s_elems)
            .map(|_| ((rng.next_u32() >> 24) as u8) & 0x7E)
            .collect();
        let v_scale_init: Vec<u8> = (0..s_elems)
            .map(|_| ((rng.next_u32() >> 24) as u8) & 0x7E)
            .collect();
        let d_shape = [
            NUM_BLOCKS as i64,
            HKV as i64,
            BLOCK_SIZE as i64,
            D_NVFP4_BYTES as i64,
        ];
        let s_shape = [
            NUM_BLOCKS as i64,
            HKV as i64,
            BLOCK_SIZE as i64,
            S_NVFP4_BYTES as i64,
        ];

        let mut ref_k = MxArray::from_uint8(&k_data_init, &d_shape).unwrap();
        let mut ref_v = MxArray::from_uint8(&v_data_init, &d_shape).unwrap();
        let mut ref_ks = MxArray::from_uint8(&k_scale_init, &s_shape).unwrap();
        let mut ref_vs = MxArray::from_uint8(&v_scale_init, &s_shape).unwrap();
        for (src, dst) in lane_moves {
            if src.is_empty() {
                continue;
            }
            let s_arr = MxArray::from_int32(src, &[src.len() as i64]).unwrap();
            let d_arr = MxArray::from_int32(dst, &[dst.len() as i64]).unwrap();
            let (nk, nv, nks, nvs) = paged_kv_compact_rows_cuda(
                &ref_k,
                &ref_v,
                Some(&ref_ks),
                Some(&ref_vs),
                &s_arr,
                &d_arr,
                src.len(),
            )
            .unwrap()
            .expect("NVFP4 per-lane paged_kv_compact_rows_cuda admitted");
            ref_k = nk;
            ref_v = nv;
            ref_ks = nks.expect("NVFP4 per-lane k_scales");
            ref_vs = nvs.expect("NVFP4 per-lane v_scales");
        }
        MxArray::eval_arrays(&[&ref_k, &ref_v, &ref_ks, &ref_vs]).unwrap();

        let kp = MxArray::from_uint8(&k_data_init, &d_shape).unwrap();
        let vp = MxArray::from_uint8(&v_data_init, &d_shape).unwrap();
        let ks = MxArray::from_uint8(&k_scale_init, &s_shape).unwrap();
        let vs = MxArray::from_uint8(&v_scale_init, &s_shape).unwrap();
        let (got_k, got_v, got_ks, got_vs) = paged_kv_compact_rows_batch_cuda(
            &kp,
            &vp,
            Some(&ks),
            Some(&vs),
            &src_batch_arr,
            &dst_batch_arr,
            &lane_offsets,
        )
        .unwrap()
        .expect("NVFP4 paged_kv_compact_rows_batch_cuda admitted");
        let got_ks = got_ks.expect("NVFP4 batch k_scales");
        let got_vs = got_vs.expect("NVFP4 batch v_scales");
        MxArray::eval_arrays(&[&got_k, &got_v, &got_ks, &got_vs]).unwrap();

        assert_eq!(
            got_k.to_uint8().unwrap(),
            ref_k.to_uint8().unwrap(),
            "NVFP4 batched compact k_pool mismatch vs per-lane"
        );
        assert_eq!(
            got_v.to_uint8().unwrap(),
            ref_v.to_uint8().unwrap(),
            "NVFP4 batched compact v_pool mismatch vs per-lane"
        );
        assert_eq!(
            got_ks.to_uint8().unwrap(),
            ref_ks.to_uint8().unwrap(),
            "NVFP4 batched compact k_scales mismatch vs per-lane"
        );
        assert_eq!(
            got_vs.to_uint8().unwrap(),
            ref_vs.to_uint8().unwrap(),
            "NVFP4 batched compact v_scales mismatch vs per-lane"
        );

        // Negative validation for NVFP4: segment > 16 must return Ok(None) cleanly.
        let src_17 = MxArray::from_int32(&(0..17i32).collect::<Vec<_>>(), &[17]).unwrap();
        let dst_17 = MxArray::from_int32(&(1..18i32).collect::<Vec<_>>(), &[17]).unwrap();
        assert!(
            paged_kv_compact_rows_batch_cuda(
                &kp,
                &vp,
                Some(&ks),
                Some(&vs),
                &src_17,
                &dst_17,
                &[0, 17]
            )
            .unwrap()
            .is_none(),
            "NVFP4 batched compact must reject per-lane segment > 16"
        );
    }
}

#[test]
fn qwen4_build_archive_gather_idx_parity_cuda() {
    if !cuda_available() {
        return;
    }
    use mlx_core::models::qwen3_5::dflash2::filter_archive_blocks;

    let cpu_expected = |block_ids_flat: &[i32],
                        cols: usize,
                        num_selected: &[i32],
                        row_is_dense: &[i32],
                        row_idx: usize,
                        archive_start: i64,
                        archive_end: i64,
                        archive_cap: i64,
                        window_rows: usize,
                        max_blocks: usize,
                        min_blocks: usize|
     -> Vec<i32> {
        let evicted_end = archive_end - window_rows as i64;
        let eff_max = max_blocks.min(window_rows / 4);
        let chosen = if row_is_dense[row_idx] != 0
            || num_selected[row_idx] <= 0
            || eff_max == 0
            || evicted_end <= archive_start
        {
            Vec::new()
        } else {
            let n_sel = (num_selected[row_idx] as usize).min(cols);
            let row = &block_ids_flat[row_idx * cols..row_idx * cols + n_sel];
            filter_archive_blocks(row, archive_start, evicted_end, eff_max, min_blocks)
        };
        let n_ret = (chosen.len() * 4) as i64;
        let n_recent = window_rows as i64 - n_ret;
        let recent_start = archive_end - n_recent;
        let mut out = Vec::with_capacity(window_rows);
        for &b in &chosen {
            let base = i64::from(b) * 4;
            for off in 0..4i64 {
                out.push((base + off).rem_euclid(archive_cap) as i32);
            }
        }
        for p in recent_start..archive_end {
            out.push(p.rem_euclid(archive_cap) as i32);
        }
        out
    };

    let run_case = |label: &str,
                    block_ids_flat: &[i32],
                    t_tot: usize,
                    cols: usize,
                    num_selected: &[i32],
                    row_is_dense: &[i32],
                    row_idx: usize,
                    archive_start: i64,
                    archive_end: i64,
                    archive_cap: i64,
                    window_rows: usize,
                    max_blocks: usize,
                    min_blocks: usize| {
        let bid_arr = MxArray::from_int32(block_ids_flat, &[t_tot as i64, cols as i64]).unwrap();
        let nsel_arr = MxArray::from_int32(num_selected, &[t_tot as i64]).unwrap();
        let dense_arr = MxArray::from_int32(row_is_dense, &[t_tot as i64]).unwrap();
        let got_arr = build_archive_gather_idx_cuda(
            &bid_arr,
            &nsel_arr,
            &dense_arr,
            row_idx,
            archive_start,
            archive_end,
            archive_cap,
            window_rows,
            max_blocks,
            min_blocks,
        )
        .unwrap()
        .expect("build_archive_gather_idx_cuda admitted");
        got_arr.eval();
        let got = got_arr.to_int32().unwrap().to_vec();
        let want = cpu_expected(
            block_ids_flat,
            cols,
            num_selected,
            row_is_dense,
            row_idx,
            archive_start,
            archive_end,
            archive_cap,
            window_rows,
            max_blocks,
            min_blocks,
        );
        assert_eq!(
            got, want,
            "{label}: gather indices mismatch vs CPU reference"
        );
    };

    // Case 1: unsorted + duplicates + negatives + OOB across row_idx > 0
    {
        let t_tot = 4;
        let cols = 32;
        let mut flat = vec![5i32; t_tot * cols];
        // Populate row 2 with mixed unsorted/dup/negative/OOB values; tail >= 16 must be ignored
        let row2 = [
            -10, -1, 0, 2, 15, 7, 15, 3, 7, 18, 17, 999, 10, 3, 12, 17,
            // indices 16..32 beyond num_selected[2]=16 must be ignored even though valid
            4, 5, 6, 8, 9, 11, 13, 14, 16, 4, 5, 6, 8, 9, 11, 13,
        ];
        flat[2 * cols..3 * cols].copy_from_slice(&row2);
        run_case(
            "case1_unsorted_dup_neg_oob_row2",
            &flat,
            t_tot,
            cols,
            &[32, 32, 16, 32],
            &[1, 1, 0, 1],
            2,
            12,  // blocks >= 3
            200, // evicted_end = 200 - 127 = 73 -> blocks <= 17 (17*4+4=72 <= 73)
            1024,
            127,
            16,
            2,
        );
    }

    // Case 2: capping tot_uniq > max_blocks keeping newest ascending
    {
        let cols = 64;
        let mut row = Vec::with_capacity(cols);
        for i in (0..40).rev() {
            row.push(10 + i * 2);
        }
        // Add duplicates + OOB to fill 64 entries
        for i in 0..24 {
            row.push(if i % 2 == 0 { 10 + i * 2 } else { -3 });
        }
        run_case(
            "case2_cap_newest_ascending",
            &row,
            1,
            cols,
            &[64],
            &[0],
            0,
            0,
            1000,
            4096,
            127,
            12,
            4,
        );
    }

    // Case 3: wraparound archive_end > archive_cap
    {
        let cols = 32;
        let row = [
            81, 50, 64, 63, 75, 63, 55, 70, 82, 49, 60, 65, 78, 52, 68, 72, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
        ];
        run_case(
            "case3_wraparound_ring",
            &row,
            1,
            cols,
            &[16],
            &[0],
            0,
            200, // block 50+
            456, // > cap=256; evicted_end = 456 - 127 = 329 -> block <= 81 (81*4+4=328)
            256,
            127,
            20,
            4,
        );
    }

    // Case 4: dense fallback (row_is_dense == 1)
    {
        let cols = 32;
        let row: Vec<i32> = (0..32).collect();
        run_case(
            "case4_dense_fallback",
            &row,
            1,
            cols,
            &[32],
            &[1],
            0,
            0,
            400,
            256,
            127,
            16,
            4,
        );
    }

    // Case 5: under-min-blocks fallback (duplicates collapse below min_blocks)
    {
        let cols = 32;
        let mut row = vec![-1i32; cols];
        // Only 3 unique eligible blocks (5, 9, 12) repeated many times, min_blocks = 4
        for (i, slot) in row.iter_mut().take(20).enumerate() {
            *slot = match i % 4 {
                0 => 5,
                1 => 9,
                2 => 12,
                _ => 999,
            };
        }
        run_case(
            "case5_under_min_blocks_fallback",
            &row,
            1,
            cols,
            &[20],
            &[0],
            0,
            0,
            400,
            256,
            127,
            16,
            4,
        );
    }

    // Case 6: full cols == 512 with wraparound and > max_blocks unique eligible
    {
        let mut rng = Rng::new(0xA4C4_17E6);
        let t_tot = 2;
        let cols = 512;
        let mut flat = vec![0i32; t_tot * cols];
        // Row 1: 512 shuffled entries mixing eligible [1000..4584), duplicates, negatives, OOB
        for j in 0..cols {
            let v = match j % 11 {
                0 => -((rng.next_u32() % 50) as i32) - 1,
                1 => 5000 + (rng.next_u32() % 200) as i32,
                2 => 1500 + (j as i32 % 17), // intentional duplicates
                _ => 1000 + (rng.next_u32() % 3500) as i32,
            };
            flat[cols + j] = v;
        }
        run_case(
            "case6_cols512_wrapped_capped",
            &flat,
            t_tot,
            cols,
            &[0, 512],
            &[1, 0],
            1,
            4000,   // block >= 1000
            20_384, // > cap=16384; evicted_end = 20384 - 2047 = 18337 -> block <= 4583
            16_384,
            2047,
            256,
            16,
        );
    }
}
