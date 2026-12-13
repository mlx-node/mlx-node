//! CPU fallback for large joint-decision prefills. Decode just the requested
//! rows once into the bounded LRU instead of repacking each K block and then
//! repeatedly unpacking its codes in the CPU gather matmul. GPU banks retain
//! their native K-quant layout.
use super::{GgufTensorType, MxArray, Result, Weight, err};
use crate::utils::gguf_kquant::{get_scale_min_k4, q4k_code, q5k_code, q6k_code};
use half::{bf16, f16};

pub(super) fn decode(
    ty: GgufTensorType,
    bytes: &[u8],
    rows: usize,
    width: usize,
) -> Result<Option<Weight>> {
    let block = match ty {
        GgufTensorType::Q4K => 144,
        GgufTensorType::Q5K => 176,
        GgufTensorType::Q6K => 210,
        _ => return Ok(None),
    };
    let elements = rows
        .checked_mul(width)
        .ok_or_else(|| err("K-quant size overflow"))?;
    if !width.is_multiple_of(256) || bytes.len() != elements / 256 * block {
        return Err(err("Invalid K-quant row payload"));
    }
    let mut values = vec![0u16; elements];
    for (src, dst) in bytes
        .chunks_exact(block)
        .zip(values.as_chunks_mut::<256>().0)
    {
        let scale = |i| f16::from_le_bytes([src[i], src[i + 1]]).to_f32();
        if ty == GgufTensorType::Q6K {
            let d = scale(208);
            for (j, group) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let step = d * f32::from(src[192 + j] as i8);
                for (i, out) in group.iter_mut().enumerate() {
                    *out =
                        bf16::from_f32(step * (q6k_code(src, j * 16 + i) as f32 - 32.)).to_bits();
                }
            }
        } else {
            let (d, min) = (scale(0), scale(2));
            for (j, group) in dst.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                let (a, b) = get_scale_min_k4(j, &src[4..16]);
                let (step, offset) = (d * f32::from(a), min * f32::from(b));
                for (i, out) in group.iter_mut().enumerate() {
                    let pos = j * 32 + i;
                    let code = if ty == GgufTensorType::Q4K {
                        q4k_code(src, pos)
                    } else {
                        q5k_code(src, pos)
                    };
                    *out = bf16::from_f32(step * code as f32 - offset).to_bits();
                }
            }
        }
    }
    Ok(Some(Weight {
        dense_bf16: None,
        values: MxArray::from_bfloat16(&values, &[rows as i64, width as i64])?,
        scales: None,
        biases: None,
        group: 0,
        bits: 0,
        mode: String::new(),
        q8_symmetric_128: false,
        qlinear: None,
    }))
}
