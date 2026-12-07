#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::config::Inkling2Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::cuda_kv::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::short_conv::{
    Inkling2ShortConvState, Inkling2ShortConvTape,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::KvFormat;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

mod tests {
    use super::*;

    fn make_row_data(cap: usize, heads: usize, dim: usize, base: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(heads * cap * dim);
        for h in 0..heads {
            for s in 0..cap {
                for d in 0..dim {
                    out.push(base + (h as f32) * 100.0 + (s as f32) * 1.0 + (d as f32) * 0.01);
                }
            }
        }
        out
    }

    #[test]
    fn test_cuda_kv_format_defaults_to_bf16_and_honors_int8_overrides() {
        assert_eq!(
            Inkling2CudaKvFormat::resolve_with_env(None, None),
            Inkling2CudaKvFormat::Bf16
        );
        assert_eq!(
            Inkling2CudaKvFormat::resolve_with_env(Some(KvFormat::Bf16), None),
            Inkling2CudaKvFormat::Bf16
        );
        assert_eq!(
            Inkling2CudaKvFormat::resolve_with_env(Some(KvFormat::Int8), None),
            Inkling2CudaKvFormat::Int8
        );
        assert_eq!(
            Inkling2CudaKvFormat::resolve_with_env(None, Some("int8")),
            Inkling2CudaKvFormat::Int8
        );
        assert_eq!(
            Inkling2CudaKvFormat::resolve_with_env(Some(KvFormat::Int8), Some("bf16")),
            Inkling2CudaKvFormat::Bf16
        );
    }

    #[test]
    fn test_swa_ring_cursor_wrap_around() {
        let mut vc = Inkling2CudaVisitCache::with_capacity(
            2,
            4,
            true,
            8,
            16,
            16,
            Inkling2CudaKvFormat::Bf16,
        )
        .unwrap();

        assert_eq!(vc.write_offset(), 0);
        assert_eq!(vc.cache_len, 0);
        assert_eq!(vc.kv_start_pos, 0);
        assert_eq!(vc.kv_phys_base, 0);

        // Prefill 6 tokens (< window=8)
        vc.ensure_capacity_for(6).unwrap();
        vc.commit_linear(6);
        assert_eq!(vc.cache_len, 6);
        assert_eq!(vc.kv_start_pos, 0);
        assert_eq!(vc.kv_phys_base, 0);
        assert_eq!(vc.write_offset(), 6);

        // Add 6 more -> total 12, drops 4, retains 8 at phys_base=4..12, next write_offset=12
        vc.ensure_capacity_for(6).unwrap();
        vc.commit_linear(6);
        assert_eq!(vc.cache_len, 8);
        assert_eq!(vc.kv_start_pos, 4);
        assert_eq!(vc.kv_phys_base, 4);
        assert_eq!(vc.write_offset(), 12);
        assert_eq!(vc.total_seen, 12);

        // Add 8 more (max chunk = ring_cap - window) -> wraps around ring_cap=16!
        // Written to slots 12,13,14,15,0,1,2,3; retained window is last 8 = slots 12..16 + 0..4!
        vc.ensure_capacity_for(8).unwrap();
        vc.commit_linear(8);
        assert_eq!(vc.cache_len, 8);
        assert_eq!(vc.kv_start_pos, 12);
        assert_eq!(vc.kv_phys_base, 12);
        assert_eq!(vc.write_offset(), 4);
        assert_eq!(vc.total_seen, 20);

        // Overflow check: 8 + 9 > 16 must fail cleanly
        assert!(vc.ensure_capacity_for(9).is_err());
    }

    #[test]
    fn test_global_slab_grow_preserves_bf16_and_int8_contents() {
        for fmt in [Inkling2CudaKvFormat::Bf16, Inkling2CudaKvFormat::Int8] {
            let mut vc = Inkling2CudaVisitCache::with_capacity(2, 4, false, 8, 0, 4, fmt).unwrap();
            let raw_k = make_row_data(4, 2, 4, 1.0);
            let raw_v = make_row_data(4, 2, 4, 50.0);
            vc.k = if fmt.is_int8() {
                let ints: Vec<i8> = raw_k.iter().map(|&x| (x as i32 % 120) as i8).collect();
                MxArray::from_int8(&ints, &[1, 2, 4, 4]).unwrap()
            } else {
                MxArray::from_float32(&raw_k, &[1, 2, 4, 4])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
            };
            vc.v = if fmt.is_int8() {
                let ints: Vec<i8> = raw_v.iter().map(|&x| (x as i32 % 120) as i8).collect();
                MxArray::from_int8(&ints, &[1, 2, 4, 4]).unwrap()
            } else {
                MxArray::from_float32(&raw_v, &[1, 2, 4, 4])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
            };
            if fmt.is_int8() {
                let s_vals: Vec<f32> = (0..8).map(|i| 0.1 + i as f32 * 0.05).collect();
                vc.k_scales = Some(MxArray::from_float32(&s_vals, &[1, 2, 4, 1]).unwrap());
                vc.v_scales = Some(
                    MxArray::from_float32(
                        &s_vals.iter().map(|x| x * 2.0).collect::<Vec<_>>(),
                        &[1, 2, 4, 1],
                    )
                    .unwrap(),
                );
            }
            vc.commit_linear(3);

            let exp_k =
                vc.k.slice_axis(2, 0, 3)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
            let exp_v =
                vc.v.slice_axis(2, 0, 3)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
            let exp_ks = vc
                .k_scales
                .as_ref()
                .map(|s| s.slice_axis(2, 0, 3).unwrap().to_float32().unwrap());

            // Request +4 tokens -> 3 + 4 = 7 > 4 -> grows to at least CUDA_GLOBAL_INITIAL_CAP
            vc.ensure_capacity_for(4).unwrap();
            assert!(vc.cap >= 7);
            assert_eq!(vc.k.shape().unwrap()[2] as usize, vc.cap);

            let got_k =
                vc.k.slice_axis(2, 0, 3)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
            let got_v =
                vc.v.slice_axis(2, 0, 3)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
            assert_eq!(got_k.as_ref(), exp_k.as_ref());
            assert_eq!(got_v.as_ref(), exp_v.as_ref());
            if let (Some(ks), Some(eks)) = (vc.k_scales.as_ref(), exp_ks) {
                let gks = ks.slice_axis(2, 0, 3).unwrap().to_float32().unwrap();
                assert_eq!(gks.as_ref(), eks.as_ref());
            }
        }
    }

    #[test]
    fn test_commit_tree_non_wrapping_and_ring_wrapping_bf16_and_int8() {
        for fmt in [Inkling2CudaKvFormat::Bf16, Inkling2CudaKvFormat::Int8] {
            // 1. Non-wrapping linear Global slab
            let mut linear =
                Inkling2CudaVisitCache::with_capacity(2, 4, false, 8, 0, 16, fmt).unwrap();
            linear.commit_linear(3); // write_offset = 3
            let mut k_vals = vec![0i8; 2 * 16 * 4];
            let mut v_vals = vec![0i8; 2 * 16 * 4];
            let mut ks_vals = vec![0.0f32; 2 * 16];
            let mut vs_vals = vec![0.0f32; 2 * 16];
            for h in 0..2 {
                for s in 0..16 {
                    for d in 0..4 {
                        let idx = (h * 16 + s) * 4 + d;
                        k_vals[idx] = ((h * 32 + s * 2 + d) % 120) as i8;
                        v_vals[idx] = -(((h * 24 + s * 3 + d) % 120) as i8);
                    }
                    ks_vals[h * 16 + s] = (h as f32) * 10.0 + s as f32 + 0.25;
                    vs_vals[h * 16 + s] = (h as f32) * 20.0 + s as f32 + 0.5;
                }
            }
            if fmt.is_int8() {
                linear.k = MxArray::from_int8(&k_vals, &[1, 2, 16, 4]).unwrap();
                linear.v = MxArray::from_int8(&v_vals, &[1, 2, 16, 4]).unwrap();
                linear.k_scales = Some(MxArray::from_float32(&ks_vals, &[1, 2, 16, 1]).unwrap());
                linear.v_scales = Some(MxArray::from_float32(&vs_vals, &[1, 2, 16, 1]).unwrap());
            } else {
                let kf: Vec<f32> = k_vals.iter().map(|&x| f32::from(x)).collect();
                let vf: Vec<f32> = v_vals.iter().map(|&x| f32::from(x)).collect();
                linear.k = MxArray::from_float32(&kf, &[1, 2, 16, 4])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                linear.v = MxArray::from_float32(&vf, &[1, 2, 16, 4])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
            }

            // Accept non-contiguous nodes [0, 2, 5] starting at write_offset = 3 -> slots 3, 5, 8
            linear.commit_tree(&[0, 2, 5], false).unwrap();
            assert_eq!(linear.cache_len, 6);
            let got_k = linear
                .k
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let got_v = linear
                .v
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            for (r, &node) in [0usize, 2, 5].iter().enumerate() {
                let dst_slot = 3 + r;
                let src_slot = 3 + node;
                for h in 0..2 {
                    for d in 0..4 {
                        assert_eq!(
                            got_k[(h * 16 + dst_slot) * 4 + d],
                            f32::from(k_vals[(h * 16 + src_slot) * 4 + d])
                        );
                        assert_eq!(
                            got_v[(h * 16 + dst_slot) * 4 + d],
                            f32::from(v_vals[(h * 16 + src_slot) * 4 + d])
                        );
                    }
                }
            }
            if let (Some(ks), Some(vs)) = (&linear.k_scales, &linear.v_scales) {
                let gks = ks.to_float32().unwrap();
                let gvs = vs.to_float32().unwrap();
                for (r, &node) in [0usize, 2, 5].iter().enumerate() {
                    for h in 0..2 {
                        assert_eq!(gks[h * 16 + 3 + r], ks_vals[h * 16 + 3 + node]);
                        assert_eq!(gvs[h * 16 + 3 + r], vs_vals[h * 16 + 3 + node]);
                    }
                }
            }

            // 2. Ring-wrapping SWA circular ring (ring_cap=16, window=8, write_offset=14)
            let mut ring =
                Inkling2CudaVisitCache::with_capacity(2, 4, true, 8, 16, 16, fmt).unwrap();
            ring.commit_linear(14); // cache_len=8, kv_phys_base=6, write_offset=14
            assert_eq!(ring.write_offset(), 14);
            if fmt.is_int8() {
                ring.k = MxArray::from_int8(&k_vals, &[1, 2, 16, 4]).unwrap();
                ring.v = MxArray::from_int8(&v_vals, &[1, 2, 16, 4]).unwrap();
                ring.k_scales = Some(MxArray::from_float32(&ks_vals, &[1, 2, 16, 1]).unwrap());
                ring.v_scales = Some(MxArray::from_float32(&vs_vals, &[1, 2, 16, 1]).unwrap());
            } else {
                let kf: Vec<f32> = k_vals.iter().map(|&x| f32::from(x)).collect();
                let vf: Vec<f32> = v_vals.iter().map(|&x| f32::from(x)).collect();
                ring.k = MxArray::from_float32(&kf, &[1, 2, 16, 4])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                ring.v = MxArray::from_float32(&vf, &[1, 2, 16, 4])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
            }

            // Nodes [0, 3, 5] at write_offset=14 -> src slots [14, 1, 3] -> dst slots [14, 15, 0]
            ring.commit_tree(&[0, 3, 5], false).unwrap();
            assert_eq!(ring.cache_len, 8);
            assert_eq!(ring.kv_phys_base, 9);
            assert_eq!(ring.write_offset(), 1);
            let got_k = ring.k.astype(DType::Float32).unwrap().to_float32().unwrap();
            let got_v = ring.v.astype(DType::Float32).unwrap().to_float32().unwrap();
            for (r, &node) in [0usize, 3, 5].iter().enumerate() {
                let dst_slot = (14 + r) % 16;
                let src_slot = (14 + node) % 16;
                for h in 0..2 {
                    for d in 0..4 {
                        assert_eq!(
                            got_k[(h * 16 + dst_slot) * 4 + d],
                            f32::from(k_vals[(h * 16 + src_slot) * 4 + d])
                        );
                        assert_eq!(
                            got_v[(h * 16 + dst_slot) * 4 + d],
                            f32::from(v_vals[(h * 16 + src_slot) * 4 + d])
                        );
                    }
                }
            }
            if let (Some(ks), Some(vs)) = (&ring.k_scales, &ring.v_scales) {
                let gks = ks.to_float32().unwrap();
                let gvs = vs.to_float32().unwrap();
                for (r, &node) in [0usize, 3, 5].iter().enumerate() {
                    let dst_slot = (14 + r) % 16;
                    let src_slot = (14 + node) % 16;
                    for h in 0..2 {
                        assert_eq!(gks[h * 16 + dst_slot], ks_vals[h * 16 + src_slot]);
                        assert_eq!(gvs[h * 16 + dst_slot], vs_vals[h * 16 + src_slot]);
                    }
                }
            }
        }
    }

    #[test]
    fn test_cuda_cache_batched_commit_tree_with_mixed_wrapping_and_pending_state() {
        for fmt in [Inkling2CudaKvFormat::Bf16, Inkling2CudaKvFormat::Int8] {
            let mut k_vals = vec![0i8; 2 * 16 * 4];
            let mut v_vals = vec![0i8; 2 * 16 * 4];
            let mut ks_vals = vec![0.0f32; 2 * 16];
            let mut vs_vals = vec![0.0f32; 2 * 16];
            for h in 0..2 {
                for s in 0..16 {
                    for d in 0..4 {
                        let idx = (h * 16 + s) * 4 + d;
                        k_vals[idx] = ((h * 32 + s * 2 + d) % 120) as i8;
                        v_vals[idx] = -(((h * 24 + s * 3 + d) % 120) as i8);
                    }
                    ks_vals[h * 16 + s] = (h as f32) * 10.0 + s as f32 + 0.25;
                    vs_vals[h * 16 + s] = (h as f32) * 20.0 + s as f32 + 0.5;
                }
            }

            let populate = |vc: &mut Inkling2CudaVisitCache| {
                if fmt.is_int8() {
                    vc.k = MxArray::from_int8(&k_vals, &[1, 2, 16, 4]).unwrap();
                    vc.v = MxArray::from_int8(&v_vals, &[1, 2, 16, 4]).unwrap();
                    vc.k_scales = Some(MxArray::from_float32(&ks_vals, &[1, 2, 16, 1]).unwrap());
                    vc.v_scales = Some(MxArray::from_float32(&vs_vals, &[1, 2, 16, 1]).unwrap());
                } else {
                    let kf: Vec<f32> = k_vals.iter().map(|&x| f32::from(x)).collect();
                    let vf: Vec<f32> = v_vals.iter().map(|&x| f32::from(x)).collect();
                    vc.k = MxArray::from_float32(&kf, &[1, 2, 16, 4])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                    vc.v = MxArray::from_float32(&vf, &[1, 2, 16, 4])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                }
            };

            // Visit 0: non-wrapping linear Global slab (write_offset = 3)
            let mut v0 = Inkling2CudaVisitCache::with_capacity(2, 4, false, 8, 0, 16, fmt).unwrap();
            v0.commit_linear(3);
            populate(&mut v0);
            // Visit 1: non-wrapping SWA ring (write_offset = 5)
            let mut v1 = Inkling2CudaVisitCache::with_capacity(2, 4, true, 8, 16, 16, fmt).unwrap();
            v1.commit_linear(5);
            populate(&mut v1);
            // Visit 2: wrapping SWA ring (write_offset = 14, nodes [0, 3, 5] wrap past 16!)
            let mut v2 = Inkling2CudaVisitCache::with_capacity(2, 4, true, 8, 16, 16, fmt).unwrap();
            v2.commit_linear(14);
            populate(&mut v2);

            let conv_state = Inkling2ShortConvState::new(3, 4, 8, 16, DType::BFloat16).unwrap();
            let mut cache = Inkling2CudaCache {
                visits: vec![v0, v1, v2],
                conv_state,
                pos_offset: 3,
                kv_format: fmt,
            };
            cache.eval_state().unwrap();

            cache.commit_tree(&[0, 3, 5], false).unwrap();
            assert_eq!(cache.pos_offset, 6);
            if mlx_core::kernels::inkling2::available() {
                // Batched visits 0 & 1 produce lazy aliased outputs picked up by eval_pending_state!
                let mut pending = Vec::new();
                cache.collect_pending_state_arrays(&mut pending);
                let expected_pending = if fmt.is_int8() { 8 } else { 4 };
                assert!(
                    pending.len() >= expected_pending,
                    "expected >= {expected_pending} lazy batched KV outputs, got {}",
                    pending.len()
                );
            }
            cache.eval_pending_state().unwrap();

            for (v_idx, write_off, ring_cap) in [(0usize, 3usize, 0usize), (1, 5, 16), (2, 14, 16)]
            {
                let vc = &cache.visits[v_idx];
                let got_k = vc.k.astype(DType::Float32).unwrap().to_float32().unwrap();
                let got_v = vc.v.astype(DType::Float32).unwrap().to_float32().unwrap();
                for (r, &node) in [0usize, 3, 5].iter().enumerate() {
                    let dst_slot = if ring_cap > 0 {
                        (write_off + r) % ring_cap
                    } else {
                        write_off + r
                    };
                    let src_slot = if ring_cap > 0 {
                        (write_off + node) % ring_cap
                    } else {
                        write_off + node
                    };
                    for h in 0..2 {
                        for d in 0..4 {
                            assert_eq!(
                                got_k[(h * 16 + dst_slot) * 4 + d],
                                f32::from(k_vals[(h * 16 + src_slot) * 4 + d]),
                                "visit={v_idx} fmt={fmt:?} K mismatch"
                            );
                            assert_eq!(
                                got_v[(h * 16 + dst_slot) * 4 + d],
                                f32::from(v_vals[(h * 16 + src_slot) * 4 + d]),
                                "visit={v_idx} fmt={fmt:?} V mismatch"
                            );
                        }
                    }
                }
                if let (Some(ks), Some(vs)) = (&vc.k_scales, &vc.v_scales) {
                    let gks = ks.to_float32().unwrap();
                    let gvs = vs.to_float32().unwrap();
                    for (r, &node) in [0usize, 3, 5].iter().enumerate() {
                        let dst_slot = if ring_cap > 0 {
                            (write_off + r) % ring_cap
                        } else {
                            write_off + r
                        };
                        let src_slot = if ring_cap > 0 {
                            (write_off + node) % ring_cap
                        } else {
                            write_off + node
                        };
                        for h in 0..2 {
                            assert_eq!(gks[h * 16 + dst_slot], ks_vals[h * 16 + src_slot]);
                            assert_eq!(gvs[h * 16 + dst_slot], vs_vals[h * 16 + src_slot]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn alloc_kv_buffer_with_fails_closed_on_cuda_and_evaluates_on_cpu() {
        let err = alloc_kv_buffer_with(&[1, 1, 2, 4], DType::BFloat16, true, |_, _| Ok(None))
            .err()
            .expect("CUDA allocation returning None must return Err instead of falling back");
        assert!(
            err.to_string()
                .contains("Inkling2 CUDA KV buffer allocation failed"),
            "unexpected error: {err}"
        );

        let gpu_buf = alloc_kv_buffer_with(&[1, 1, 2, 4], DType::BFloat16, true, |shape, dtype| {
            let arr = MxArray::zeros(shape, Some(dtype))?;
            MxArray::eval_arrays(&[&arr])?;
            Ok(Some(arr))
        })
        .expect("CUDA allocation returning Some(buf) should succeed");
        assert!(gpu_buf.is_available());
        assert_eq!(gpu_buf.shape().unwrap().as_ref(), [1, 1, 2, 4]);
        assert_eq!(gpu_buf.dtype().unwrap(), DType::BFloat16);

        let cpu_buf = alloc_kv_buffer_with(&[1, 1, 2, 4], DType::BFloat16, false, |_, _| {
            panic!("gpu_alloc must not run when cuda_available is false")
        })
        .expect("non-CUDA fallback should return a settled zero-initialized buffer");
        assert!(cpu_buf.is_available());
        assert_eq!(cpu_buf.shape().unwrap().as_ref(), [1, 1, 2, 4]);
        assert_eq!(cpu_buf.dtype().unwrap(), DType::BFloat16);
    }
}
