use mlx_core::array::alloc::{DstPtrs, OutLayout, SendPtr};
use mlx_core::moe_stream::repack::{SlotRepack, mxfp4_blocks_scalar};
use mlx_core::utils::gguf::GgufTensorType;
use mlx_core::utils::gguf_cpu_repack::decode_affine_band_into;

const MXFP4: GgufTensorType = GgufTensorType::MXFP4;
const BLOCK: usize = 17;

fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

/// Slot writes (fast path and scalar) == the loader's
/// `decode_affine_band_into`, every byte value in codes and scales.
#[test]
fn mxfp4_slot_write_equals_loader_band() {
    let (slots, rows, k) = (3usize, 24usize, 256usize);
    let per_slot = rows * k / 32;
    let mut blocks = bytes(slots * per_slot * BLOCK, 7);
    for (i, v) in (0..=255u8).enumerate() {
        blocks[i * BLOCK] = v; // scales
        blocks[i * BLOCK + 1 + i % 16] = v; // codes
    }
    let words = slots * rows * k / 8;
    let (mut w_ref, mut s_ref) = (vec![0u32; words], vec![0u8; slots * per_slot]);
    let (mut w_new, mut s_new) = (vec![0u32; words], vec![0u8; slots * per_slot]);
    let dst = |w: &mut Vec<u32>, s: &mut Vec<u8>| DstPtrs {
        weight: SendPtr(w.as_mut_ptr().cast()),
        scales: Some(SendPtr(s.as_mut_ptr())),
        biases: None,
        rows: slots * rows,
        k,
        layout: OutLayout::RowMajor,
    };
    let d_ref = dst(&mut w_ref, &mut s_ref);
    let rp = SlotRepack::from_dst(dst(&mut w_new, &mut s_new), rows).unwrap();
    for slot in [2, 0, 1] {
        let b = &blocks[slot * per_slot * BLOCK..(slot + 1) * per_slot * BLOCK];
        decode_affine_band_into(MXFP4, b, slot * rows, rows, k, &d_ref).unwrap();
        rp.write(slot, b).unwrap();
    }
    assert_eq!(w_new, w_ref);
    assert_eq!(s_new, s_ref);
    let (mut c2, mut s2) = (vec![0u8; words * 4], vec![0u8; slots * per_slot]);
    mxfp4_blocks_scalar(&blocks, &mut c2, &mut s2);
    let le: Vec<u8> = w_ref.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(c2, le);
    assert_eq!(s2, s_ref);
    assert!(rp.write(3, &blocks[..per_slot * BLOCK]).is_err());
    assert!(rp.write(0, &blocks[..per_slot * BLOCK - 1]).is_err());
    // row bands of one slot (uneven split) == the whole-slot write
    let row = rp.row_bytes();
    let (mut w_b, mut s_b) = (vec![0u32; words], vec![0u8; slots * per_slot]);
    let rb = SlotRepack::from_dst(dst(&mut w_b, &mut s_b), rows).unwrap();
    for slot in 0..slots {
        let b = &blocks[slot * per_slot * BLOCK..(slot + 1) * per_slot * BLOCK];
        for (r0, n) in [(0, 5), (5, 11), (16, 8)] {
            rb.write_rows(slot, r0, n, &b[r0 * row..(r0 + n) * row])
                .unwrap();
        }
    }
    assert_eq!((w_b, s_b), (w_ref, s_ref));
    assert!(rb.write_rows(0, 20, 5, &blocks[..5 * row]).is_err());
    assert!(rb.write_rows(0, 0, 5, &blocks[..5 * row - 1]).is_err());
}

/// Prints the CPU cost of one real-size expert matrix (2304 x 5120),
/// new path vs the loader's band decode.
#[test]
fn mxfp4_repack_rate() {
    let (rows, k) = (2304usize, 5120usize);
    let per = rows * k / 32;
    let blocks = bytes(per * BLOCK, 3);
    let (mut w, mut s) = (vec![0u32; rows * k / 8], vec![0u8; per]);
    let dst = DstPtrs {
        weight: SendPtr(w.as_mut_ptr().cast()),
        scales: Some(SendPtr(s.as_mut_ptr())),
        biases: None,
        rows,
        k,
        layout: OutLayout::RowMajor,
    };
    let rp = SlotRepack::from_dst(dst, rows).unwrap();
    let time = |f: &dyn Fn()| {
        let t = std::time::Instant::now();
        for _ in 0..5 {
            f();
        }
        t.elapsed().as_secs_f64() / 5.0 * 1e3
    };
    let new_ms = time(&|| rp.write(0, &blocks).unwrap());
    let old_ms = time(&|| decode_affine_band_into(MXFP4, &blocks, 0, rows, k, &dst).unwrap());
    println!(
        "mxfp4 repack of {:.2} MB: new {new_ms:.3} ms ({:.1} GB/s), loader band {old_ms:.3} ms ({:.1} GB/s)",
        blocks.len() as f64 / 1e6,
        blocks.len() as f64 / new_ms / 1e6,
        blocks.len() as f64 / old_ms / 1e6
    );
}
