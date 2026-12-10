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
        Some(&ip_arr),
        &bt_arr,
        BASE_POS,
        Some(NUM_IDX_BLOCKS),
        scale,
        TOP_K_BLOCKS,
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
