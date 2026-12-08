pub(crate) use mlx_core::models::qwen3_5::dflash2::layers::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::MxArray;
#[allow(unused_imports)]
pub(crate) use mlx_core::array::attention::scaled_dot_product_attention;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::dspark_turn::sliding_window_mask;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::LinearProj;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::decoder_layer::DecoderLayer;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::cache::{DraftKvWindow, store_window_tail};
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::{Activations, RMSNorm, RoPE};
#[allow(unused_imports)]
pub(crate) use mlx_sys as sys;

mod ring_mask_tests {
    use super::*;

    fn cpu_ring_mask_reference(
        query_base: i64,
        rows: i64,
        start: i64,
        end: i64,
        slots: i64,
        window: i64,
        causal: bool,
    ) -> Vec<u8> {
        let key_len = slots + rows;
        let mut visible = Vec::with_capacity((rows * key_len) as usize);
        for r in 0..rows {
            let query = query_base + r;
            for slot in 0..slots {
                let row = end - 1 - (end - 1 - slot).rem_euclid(slots);
                visible.push(u8::from(
                    row >= start && row < end && query - row < window && (!causal || row <= query),
                ));
            }
            for j in 0..rows {
                visible.push(u8::from(
                    query - (end + j) < window && (!causal || end + j <= query),
                ));
            }
        }
        visible
    }

    #[test]
    fn gpu_ring_mask_matches_cpu_reference_across_wraparound_edge_cases() {
        let cases: &[(i64, i64, i64, i64, i64, i64)] = &[
            // (slots, window, rows, start, end, query_base)
            // Small ring edge cases: empty, partial, exact boundary, wrapped, multi-wrap.
            (8, 8, 4, 0, 0, 0),
            (8, 8, 4, 0, 5, 5),
            (8, 8, 4, 1, 8, 8),
            (8, 8, 4, 2, 9, 9),
            (8, 8, 4, 9, 16, 16),
            (8, 8, 4, 14, 21, 21),
            (8, 8, 4, 14, 21, 23), // positive gap
            (8, 8, 4, 14, 21, 19), // negative gap
            (8, 8, 4, 14, 21, 35), // huge gap -> all false
            (16, 12, 8, 5, 17, 17),
            (16, 16, 1, 10, 25, 25),
            // Production 2048-slot ring across end in [0, 16, 2040, 2048, 2056, 4096]
            // and multiple wrap points (including reserve=8 block width).
            (2048, 2048, 8, 0, 0, 0),
            (2048, 2048, 8, 0, 16, 16),
            (2048, 2048, 8, 0, 2040, 2040),
            (2048, 2048, 8, 1, 2048, 2048),
            (2048, 2048, 8, 9, 2056, 2056),
            (2048, 2048, 8, 500, 2547, 2547),
            (2048, 2048, 8, 2049, 4096, 4096),
            (2048, 2048, 8, 2050, 4097, 4097),
            (2048, 2048, 8, 2050, 4097, 4100),
            (2048, 2048, 8, 2050, 4097, 6200),
        ];

        for causal in [false, true] {
            for &(slots, window, rows, start, end, query_base) in cases {
                let mut memo: SlidingMaskMemo = None;
                let mask = memo_ring_mask(
                    &mut memo, query_base, rows, start, end, slots, window, causal,
                )
                .expect("memo_ring_mask")
                .expect("Some(mask)");
                assert_eq!(
                    mask.shape().unwrap().as_ref(),
                    &[1, 1, rows, slots + rows],
                    "shape mismatch for causal={causal} slots={slots} end={end} query_base={query_base}"
                );
                let bool_ref = MxArray::from_uint8(&[1], &[1])
                    .unwrap()
                    .not_equal(&MxArray::from_uint8(&[0], &[1]).unwrap())
                    .unwrap();
                assert_eq!(
                    unsafe { sys::mlx_array_dtype(mask.as_raw_ptr()) },
                    unsafe { sys::mlx_array_dtype(bool_ref.as_raw_ptr()) },
                    "GPU ring mask must have exact MLX bool dtype"
                );
                let got: Vec<u8> = mask
                    .astype(mlx_core::array::DType::Uint8)
                    .unwrap()
                    .to_uint8()
                    .unwrap();
                let expected =
                    cpu_ring_mask_reference(query_base, rows, start, end, slots, window, causal);
                assert_eq!(
                    got, expected,
                    "GPU ring mask diverged from CPU reference at causal={causal}, slots={slots}, window={window}, rows={rows}, start={start}, end={end}, query_base={query_base}"
                );

                // Second call with same ring key must hit memo and return exact cached handle.
                let hit = memo_ring_mask(
                    &mut memo, query_base, rows, start, end, slots, window, causal,
                )
                .expect("memo hit")
                .expect("Some(hit)");
                assert_eq!(hit.as_raw_ptr(), mask.as_raw_ptr());
            }
        }
    }

    #[test]
    fn batched_draft_attention_matches_per_lane_across_b1_to_b4_and_ring_masks() {
        let det_bf16 = |shape: &[i64], seed: u64| -> MxArray {
            let len = shape.iter().product::<i64>() as usize;
            let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut vals = Vec::with_capacity(len);
            for _ in 0..len {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
                vals.push(u * 0.5);
            }
            MxArray::from_float32(&vals, shape)
                .unwrap()
                .astype(mlx_core::array::DType::BFloat16)
                .unwrap()
        };

        let hq = 16i64;
        let hk = 4i64;
        let d = 128i64;
        let rows = 8i64;
        let scale = (1.0 / (d as f64).sqrt()) as f32;

        // Heterogeneous key lengths spanning short, medium, non-multiple-of-128,
        // and wrapped 2048+8 ring masks, plus mixed masked / unmasked lanes.
        let lane_specs: &[(i64, bool)] = &[(16, false), (129, true), (520, false), (2056, true)];
        for n in 1..=4usize {
            let queries = det_bf16(&[n as i64, hq, rows, d], 500 + n as u64);
            let mut ks = Vec::with_capacity(n);
            let mut vs = Vec::with_capacity(n);
            let mut masks: Vec<Option<MxArray>> = Vec::with_capacity(n);
            for (b, &(k_len, masked)) in lane_specs[..n].iter().enumerate() {
                ks.push(det_bf16(
                    &[1, hk, k_len, d],
                    1000 + (b as u64) * 17 + n as u64,
                ));
                vs.push(det_bf16(
                    &[1, hk, k_len, d],
                    2000 + (b as u64) * 17 + n as u64,
                ));
                let m = if masked {
                    let mut memo: SlidingMaskMemo = None;
                    let slots = k_len - rows;
                    let end = slots + 37;
                    let start = (end - slots + 5).max(0);
                    memo_ring_mask(&mut memo, end, rows, start, end, slots, slots, b % 2 == 1)
                        .unwrap()
                } else {
                    None
                };
                masks.push(m);
            }

            let k_refs: Vec<&MxArray> = ks.iter().collect();
            let v_refs: Vec<&MxArray> = vs.iter().collect();
            let m_refs: Vec<Option<&MxArray>> = masks.iter().map(Option::as_ref).collect();
            let Some(batched) = mlx_core::kernels::attention::sdpa_draft_masked_batched(
                &queries, &k_refs, &v_refs, &m_refs, scale, true,
            )
            .unwrap() else {
                // Skip gracefully on non-Metal / non-NAX hardware.
                return;
            };
            assert_eq!(batched.shape().unwrap().as_ref(), &[n as i64, rows, hq * d]);

            let mut per_lane = Vec::with_capacity(n);
            for b in 0..n {
                let q_b = queries.slice_axis(0, b as i64, b as i64 + 1).unwrap();
                let solo = mlx_core::kernels::attention::sdpa_draft_masked(
                    &q_b,
                    &ks[b],
                    &vs[b],
                    masks[b].as_ref(),
                    d,
                    hq,
                    hk,
                    rows,
                    scale,
                    true,
                )
                .unwrap()
                .expect("solo NAX draft attention must succeed when batched succeeded");
                let solo_bthd = solo
                    .transpose(Some(&[0, 2, 1, 3]))
                    .unwrap()
                    .reshape(&[1, rows, hq * d])
                    .unwrap();
                per_lane.push(solo_bthd);
            }
            let expected = MxArray::concatenate_many(per_lane.iter().collect(), Some(0)).unwrap();
            let got_bits = batched.to_uint16_native().unwrap();
            let exp_bits = expected.to_uint16_native().unwrap();
            assert_eq!(
                got_bits, exp_bits,
                "batched DraftAttention diverged from solo per-lane NAX at N={n}"
            );
        }
    }
}
