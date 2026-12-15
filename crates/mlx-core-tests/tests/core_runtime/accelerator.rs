use std::sync::Mutex;

use mlx_core::accelerator::{
    ActiveBackend, CudaGraphsGuard, HostGpuBackend, acquire_cuda_graphs_disable, active_backend,
    apple_gpu_gen, caps, cuda_draft_no_fuse, cuda_graphs_disable_depth_for_test,
    cuda_ops_available, cuda_sym8_available, default_stream_device, get_runtime_capabilities,
    host_has_cuda, host_has_metal, metal_cache_clear_threshold_for, release_cuda_graphs_disable,
    retained_dense_bytes_for_test, supports_async_overlap, try_retain_dense_prefill_weight,
};
use mlx_core::array::{DType, MxArray};
use mlx_core::nn::{Activations, rms_norm_scaled};
use mlx_core::stream::DeviceType;

/// Serializes live `CudaGraphsGuard` tests so parallel `cargo test` threads
/// never observe each other's temporary `CUDA_GRAPHS_DISABLE_STATE` count.
static LIVE_GRAPHS_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn active_backend_and_caps_are_consistent() {
    let c = caps();
    let active = active_backend();
    let rt = get_runtime_capabilities();
    assert_eq!(rt.is_unified_memory, c.is_unified_memory);
    assert_eq!(rt.total_memory_bytes, c.total_device_bytes as f64);
    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    assert!(mlx_core::utils::host::physical_memory().is_some());
    match c.host_gpu {
        HostGpuBackend::Metal => {
            assert_eq!(rt.backend, "metal");
            assert!(rt.supports_paged_attention);
            assert!(rt.supports_fused_gdn);
            assert!(rt.supports_dense_dflash2);
            assert!(rt.supports_moe_dflash2);
            assert!(host_has_metal());
            assert!(!host_has_cuda());
            assert!(!cuda_sym8_available());
            assert!(!cuda_draft_no_fuse());
            assert!(supports_async_overlap());
            assert!(matches!(
                active,
                ActiveBackend::MetalGpu | ActiveBackend::Cpu
            ));
        }
        HostGpuBackend::Cuda => {
            assert_eq!(rt.backend, "cuda");
            assert!(rt.supports_paged_attention);
            assert!(rt.supports_fused_gdn);
            assert!(rt.supports_dense_dflash2);
            assert!(!rt.supports_moe_dflash2);
            assert!(!host_has_metal());
            assert!(host_has_cuda());
            assert_eq!(
                cuda_sym8_available(),
                cuda_ops_available() && c.cuda_sm.is_some_and(|(major, _)| major >= 8)
            );
            assert!(cuda_draft_no_fuse());
            assert!(!supports_async_overlap());
            assert!(c.apple_gpu_gen.is_none());
            assert_eq!(apple_gpu_gen(), None);
            assert!(c.cuda_sm.is_some());
            assert!(c.total_device_bytes > 0);
            assert!(matches!(
                active,
                ActiveBackend::CudaGpu | ActiveBackend::Cpu
            ));
        }
        HostGpuBackend::None => {
            assert_eq!(rt.backend, "cpu");
            assert!(!rt.supports_paged_attention);
            assert!(!rt.supports_fused_gdn);
            assert!(!rt.supports_dense_dflash2);
            assert!(!rt.supports_moe_dflash2);
            assert!(!host_has_metal());
            assert!(!host_has_cuda());
            assert!(!cuda_sym8_available());
            assert_eq!(active, ActiveBackend::Cpu);
            assert_eq!(default_stream_device(), DeviceType::Cpu);
        }
    }
}

#[test]
fn cuda_edge_case_guards_reject_overflow_and_handle_unaligned_views() {
    if !cuda_ops_available() {
        return;
    }
    // 1. D=256 SDPA supports single-tile M <= 96 and two-tile Q_len <= 16 (gqa * 8 <= 96).
    // gqa = 52 / 4 = 13, Q_len = 8 => M = 104 > 96 (and gqa * 8 = 104 > 96).
    let q = MxArray::zeros(&[1, 52, 8, 256], Some(DType::BFloat16)).unwrap();
    let k = MxArray::zeros(&[1, 4, 32, 256], Some(DType::BFloat16)).unwrap();
    let v = MxArray::zeros(&[1, 4, 32, 256], Some(DType::BFloat16)).unwrap();
    let declined = unsafe {
        mlx_sys::mlx_sdpa_tc_few_cuda(q.as_raw_ptr(), k.as_raw_ptr(), v.as_raw_ptr(), 0.0625)
    };
    assert!(declined.is_null(), "D=256 with M=104 must decline cleanly");

    // 2. KQuantFew supports M in 1..=16 and must decline M > 16.
    let x16 = MxArray::zeros(&[16, 2048], Some(DType::BFloat16)).unwrap();
    let x17 = MxArray::zeros(&[17, 2048], Some(DType::BFloat16)).unwrap();
    let w = MxArray::zeros(&[64, 2048 * 4 / 32], Some(DType::Uint32)).unwrap();
    let s = MxArray::zeros(&[64, 2048 / 16], Some(DType::Uint8)).unwrap();
    let b = MxArray::zeros(&[64, 2048 / 128], Some(DType::Float16)).unwrap();
    let kq_accepted =
        mlx_core::kernels::linear::test_hooks::kquant_matmul_few(&x16, &w, &s, &b, "q4k").unwrap();
    assert!(
        kq_accepted.is_some(),
        "KQuantFew with M=16 must be accepted"
    );
    let kq_declined =
        mlx_core::kernels::linear::test_hooks::kquant_matmul_few(&x17, &w, &s, &b, "q4k").unwrap();
    assert!(
        kq_declined.is_none(),
        "KQuantFew with M=17 must decline cleanly"
    );

    // 3. Sliced non-16B-aligned BF16 view must not fault in Bf16GemmFew.
    let x_big = MxArray::random_normal(&[4, 1024], 0.0, 0.2, Some(DType::BFloat16)).unwrap();
    let w_big = MxArray::random_normal(&[1025, 1024], 0.0, 0.2, Some(DType::BFloat16)).unwrap();
    // Offset row 1 of x/w when K=1024*2=2048B is still 16B aligned; test non-16B offset via
    // a 1D slice of length 1024 starting at element 1 -> byte offset 2 (unaligned!).
    let flat = MxArray::random_normal(&[2 * 1024 + 3], 0.0, 0.2, Some(DType::BFloat16)).unwrap();
    let x_unaligned = flat
        .slice_axis(0, 1, 1 + 2 * 1024)
        .unwrap()
        .reshape(&[2, 1024])
        .unwrap();
    let w = w_big.slice_axis(0, 0, 1024).unwrap();
    MxArray::eval_arrays(&[&x_big, &x_unaligned, &w]).unwrap();
    let got = mlx_core::kernels::linear::test_hooks::bf16_matmul_few(&x_unaligned, &w, 1024)
        .unwrap()
        .expect("bf16_matmul_few should accept unaligned view via aligned copy");
    // Compute reference in FP32 (which creates an aligned copy — cuBLASLt itself rejects
    // 2-byte-offset BF16 pointers with CUBLAS_STATUS_NOT_SUPPORTED!).
    let want = x_unaligned
        .astype(DType::Float32)
        .unwrap()
        .matmul(
            &w.astype(DType::Float32)
                .unwrap()
                .transpose(Some(&[1, 0]))
                .unwrap(),
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    MxArray::eval_arrays(&[&got, &want]).unwrap();
    let a = got.to_float32().unwrap();
    let b = want.to_float32().unwrap();
    let max_diff = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 5e-2, "unaligned Bf16GemmFew max_diff={max_diff}");

    // 4. Dense prefill retention budget must admit typical layer weights on this host,
    //    reject impossible oversized allocations, and release tracked bytes on Drop.
    let before = retained_dense_bytes_for_test();
    let dummy = MxArray::zeros(&[2, 2], Some(DType::BFloat16)).unwrap();
    let admitted = try_retain_dense_prefill_weight(dummy.clone(), 64 * 1024 * 1024)
        .expect("64 MiB dense prefill weight should be admitted");
    assert_eq!(retained_dense_bytes_for_test(), before + 64 * 1024 * 1024);
    let rejected = try_retain_dense_prefill_weight(dummy, u64::MAX / 2);
    assert!(rejected.is_none(), "oversized weight must be rejected");
    drop(admitted);
    assert_eq!(retained_dense_bytes_for_test(), before);
}

#[test]
fn cuda_graphs_guard_refcounts_nested_and_out_of_order_drops() {
    use std::cell::{Cell, RefCell};

    struct MockGuard<'a> {
        state: &'a Mutex<(usize, bool)>,
        enabled: &'a Cell<bool>,
        set_calls: &'a RefCell<Vec<bool>>,
    }

    impl<'a> MockGuard<'a> {
        fn acquire(
            state: &'a Mutex<(usize, bool)>,
            enabled: &'a Cell<bool>,
            set_calls: &'a RefCell<Vec<bool>>,
        ) -> Self {
            acquire_cuda_graphs_disable(
                state,
                || enabled.get(),
                |v| {
                    enabled.set(v);
                    set_calls.borrow_mut().push(v);
                },
            );
            Self {
                state,
                enabled,
                set_calls,
            }
        }
    }

    impl Drop for MockGuard<'_> {
        fn drop(&mut self) {
            release_cuda_graphs_disable(self.state, |v| {
                self.enabled.set(v);
                self.set_calls.borrow_mut().push(v);
            });
        }
    }

    // Case 1: graphs initially enabled -> disabled on first acquire, stay disabled across
    // nested & out-of-order drops, and re-enabled only when the final guard drops.
    let state = Mutex::new((0usize, false));
    let enabled = Cell::new(true);
    let set_calls = RefCell::new(Vec::new());

    let g1 = MockGuard::acquire(&state, &enabled, &set_calls);
    assert_eq!(*state.lock().unwrap(), (1, true));
    assert!(!enabled.get());
    assert_eq!(*set_calls.borrow(), vec![false]);

    let g2 = MockGuard::acquire(&state, &enabled, &set_calls);
    assert_eq!(*state.lock().unwrap(), (2, true));
    assert!(!enabled.get());
    assert_eq!(*set_calls.borrow(), vec![false]);

    // Out-of-order drop of outer guard `g1` must keep graphs disabled while `g2` lives.
    drop(g1);
    assert_eq!(*state.lock().unwrap(), (1, true));
    assert!(!enabled.get());
    assert_eq!(*set_calls.borrow(), vec![false]);

    // Re-nesting while depth == 1 must not toggle FFI state.
    let g3 = MockGuard::acquire(&state, &enabled, &set_calls);
    assert_eq!(*state.lock().unwrap(), (2, true));
    assert!(!enabled.get());
    assert_eq!(*set_calls.borrow(), vec![false]);

    // Drop `g2` before `g3`: still disabled at depth 1.
    drop(g2);
    assert_eq!(*state.lock().unwrap(), (1, true));
    assert!(!enabled.get());
    assert_eq!(*set_calls.borrow(), vec![false]);

    // Final drop restores graphs to enabled and resets saved flag.
    drop(g3);
    assert_eq!(*state.lock().unwrap(), (0, false));
    assert!(enabled.get());
    assert_eq!(*set_calls.borrow(), vec![false, true]);

    // Case 2: graphs initially disabled -> never re-enabled on final drop.
    let state_off = Mutex::new((0usize, false));
    let enabled_off = Cell::new(false);
    let set_calls_off = RefCell::new(Vec::new());

    let h1 = MockGuard::acquire(&state_off, &enabled_off, &set_calls_off);
    let h2 = MockGuard::acquire(&state_off, &enabled_off, &set_calls_off);
    assert_eq!(*state_off.lock().unwrap(), (2, false));
    drop(h1);
    assert_eq!(*state_off.lock().unwrap(), (1, false));
    drop(h2);
    assert_eq!(*state_off.lock().unwrap(), (0, false));
    assert!(!enabled_off.get());
    assert!(set_calls_off.borrow().is_empty());

    // Exercise the live `CudaGraphsGuard` RAII type on this host (no-op off CUDA;
    // keeps graphs disabled across out-of-order drops on CUDA).
    let _live_lock = LIVE_GRAPHS_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let live1 = CudaGraphsGuard::disable_for_prefill();
    let live2 = CudaGraphsGuard::disable_for_prefill();
    if cuda_ops_available() {
        assert!(!unsafe { mlx_sys::mlx_cuda_get_use_graphs() });
    }
    drop(live1);
    if cuda_ops_available() {
        assert!(!unsafe { mlx_sys::mlx_cuda_get_use_graphs() });
    }
    drop(live2);
    if cuda_ops_available() {
        assert_eq!(cuda_graphs_disable_depth_for_test(), 0);
    }
}

#[test]
fn cuda_graphs_guard_concurrent_eval_matches_serial() {
    use std::sync::{Arc, Barrier};

    if !cuda_ops_available() {
        return;
    }

    let _live_lock = LIVE_GRAPHS_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    struct ClearStreamsOnDrop;
    impl Drop for ClearStreamsOnDrop {
        fn drop(&mut self) {
            #[cfg(windows)]
            unsafe {
                mlx_sys::mlx_clear_streams();
            }
        }
    }

    fn make_pattern(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let v = ((i.wrapping_mul(17).wrapping_add(seed)) % 97) as f32;
                (v - 48.0) * 0.01
            })
            .collect()
    }

    struct ChainInputs {
        x: MxArray,
        w1: MxArray,
        b1: MxArray,
        w2: MxArray,
        b2: MxArray,
        w3: MxArray,
        b3: MxArray,
        w4: MxArray,
        norm_w: MxArray,
    }

    impl ChainInputs {
        fn build(rows: i64, seed_offset: usize) -> Self {
            const D: i64 = 64;
            let make = |shape: &[i64], seed: usize| {
                let len = shape.iter().product::<i64>() as usize;
                MxArray::from_float32(&make_pattern(len, seed + seed_offset), shape)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
            };
            let x = make(&[rows, D], 1);
            let w1 = make(&[D, D], 7);
            let b1 = make(&[1, D], 13);
            let w2 = make(&[D, D], 19);
            let b2 = make(&[1, D], 23);
            let w3 = make(&[D, D], 29);
            let b3 = make(&[1, D], 31);
            let w4 = make(&[D, D], 37);
            let norm_w = MxArray::from_float32(
                &(0..D as usize)
                    .map(|i| 0.8 + ((i % 11) as f32) * 0.04)
                    .collect::<Vec<_>>(),
                &[D],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            MxArray::eval_arrays(&[&x, &w1, &b1, &w2, &b2, &w3, &b3, &w4, &norm_w]).unwrap();
            Self {
                x,
                w1,
                b1,
                w2,
                b2,
                w3,
                b3,
                w4,
                norm_w,
            }
        }

        // 4 chained matmuls + adds + rms_norm + silu -> queues multiple graph
        // nodes and cuBLAS CaptureContext scopes per eval.
        fn forward(&self) -> MxArray {
            let h1 = self.x.matmul(&self.w1).unwrap().add(&self.b1).unwrap();
            let h1 = rms_norm_scaled(&h1, &self.norm_w, 1e-5).unwrap();
            let h1 = Activations::silu(&h1).unwrap();

            let h2 = h1.matmul(&self.w2).unwrap().add(&self.b2).unwrap();
            let h2 = rms_norm_scaled(&h2, &self.norm_w, 1e-5).unwrap();
            let h2 = Activations::silu(&h2).unwrap();

            let h3 = h2.matmul(&self.w3).unwrap().add(&self.b3).unwrap();
            let h3 = Activations::silu(&h3).unwrap();

            h3.matmul(&self.w4).unwrap().add(&self.x).unwrap()
        }
    }

    // Compute deterministic serial ground truth for both worker workloads.
    let serial_a = ChainInputs::build(16, 0).forward();
    MxArray::eval_arrays(&[&serial_a]).unwrap();
    let expected_a: Vec<f32> = serial_a.to_float32().unwrap().to_vec();
    assert_eq!(expected_a.len(), 16 * 64);
    assert!(expected_a.iter().all(|v| v.is_finite()));
    assert!(expected_a.iter().any(|v| v.abs() > 1e-4));

    let serial_b = ChainInputs::build(32, 100).forward();
    MxArray::eval_arrays(&[&serial_b]).unwrap();
    let expected_b: Vec<f32> = serial_b.to_float32().unwrap().to_vec();
    assert_eq!(expected_b.len(), 32 * 64);
    assert!(expected_b.iter().all(|v| v.is_finite()));
    assert!(expected_b.iter().any(|v| v.abs() > 1e-4));

    let graphs_before = unsafe { mlx_sys::mlx_cuda_get_use_graphs() };
    assert_eq!(cuda_graphs_disable_depth_for_test(), 0);

    const ITERS: usize = 80;
    let barrier = Arc::new(Barrier::new(2));

    let barrier_a = Arc::clone(&barrier);
    let expected_a_thread = expected_a;
    let thread_a = std::thread::spawn(move || {
        let _cleanup = ClearStreamsOnDrop;
        let inputs = ChainInputs::build(16, 0);
        barrier_a.wait();
        for iter in 0..ITERS {
            let out = inputs.forward();
            match iter % 3 {
                0 => out.eval(),
                1 => {
                    let mut ptr = out.as_raw_ptr();
                    // SAFETY: single valid array handle owned by `out` on this thread.
                    unsafe {
                        mlx_sys::mlx_async_eval(&mut ptr, 1);
                    }
                }
                _ => MxArray::eval_arrays(&[&out]).unwrap(),
            }
            let got = out.to_float32().unwrap();
            assert_eq!(got.len(), expected_a_thread.len());
            let mut max_abs_err = 0.0f32;
            for (&g, &e) in got.iter().zip(expected_a_thread.iter()) {
                assert!(g.is_finite(), "Thread A iter {iter}: non-finite output {g}");
                max_abs_err = max_abs_err.max((g - e).abs());
            }
            assert_eq!(
                max_abs_err, 0.0,
                "Thread A iter {iter}: concurrent eval diverged from serial ground truth (max_abs_err={max_abs_err})"
            );
        }
    });

    let barrier_b = Arc::clone(&barrier);
    let expected_b_thread = expected_b;
    let thread_b = std::thread::spawn(move || {
        let _cleanup = ClearStreamsOnDrop;
        let inputs = ChainInputs::build(32, 100);
        barrier_b.wait();
        for iter in 0..ITERS {
            let _guard = CudaGraphsGuard::disable_for_prefill();
            assert!(
                !unsafe { mlx_sys::mlx_cuda_get_use_graphs() },
                "Thread B iter {iter}: graphs must stay disabled while CudaGraphsGuard is held"
            );
            let out = inputs.forward();
            MxArray::eval_arrays(&[&out]).unwrap();
            let got = out.to_float32().unwrap();
            assert_eq!(got.len(), expected_b_thread.len());
            let mut max_abs_err = 0.0f32;
            for (&g, &e) in got.iter().zip(expected_b_thread.iter()) {
                assert!(g.is_finite(), "Thread B iter {iter}: non-finite output {g}");
                max_abs_err = max_abs_err.max((g - e).abs());
            }
            assert_eq!(
                max_abs_err, 0.0,
                "Thread B iter {iter}: prefill eval diverged from serial ground truth (max_abs_err={max_abs_err})"
            );
        }
    });

    thread_a.join().expect("Thread A panicked");
    thread_b.join().expect("Thread B panicked");

    // Verify reference count returned to 0 and CUDA Graphs state restored cleanly.
    assert_eq!(
        cuda_graphs_disable_depth_for_test(),
        0,
        "active_disable_count must return to 0 after all guards drop"
    );
    assert_eq!(
        unsafe { mlx_sys::mlx_cuda_get_use_graphs() },
        graphs_before,
        "CUDA Graphs state must restore to initial value after all guards drop"
    );
}

#[test]
fn metal_cache_clear_threshold_scales_with_cap_and_host_memory() {
    const MIB: usize = 1 << 20;
    const GIB: u64 = 1 << 30;

    assert_eq!(metal_cache_clear_threshold_for(Some(0), 128 * GIB), 0.0);
    assert_eq!(
        metal_cache_clear_threshold_for(Some(256 * MIB), 128 * GIB),
        (128 * MIB) as f64
    );
    assert_eq!(
        metal_cache_clear_threshold_for(Some(1024 * MIB), 16 * GIB),
        (512 * MIB) as f64
    );
    assert_eq!(
        metal_cache_clear_threshold_for(Some(6 * 1024 * MIB), 128 * GIB),
        (2 * GIB) as f64
    );
    assert_eq!(
        metal_cache_clear_threshold_for(Some(8 * 1024 * MIB), 128 * GIB),
        (4 * GIB) as f64
    );
    assert_eq!(
        metal_cache_clear_threshold_for(Some(32 * 1024 * MIB), 128 * GIB),
        (4 * GIB) as f64
    );
    assert_eq!(
        metal_cache_clear_threshold_for(None, 128 * GIB),
        (2 * GIB) as f64
    );
    assert_eq!(metal_cache_clear_threshold_for(None, 32 * GIB), GIB as f64);
    assert_eq!(
        metal_cache_clear_threshold_for(None, 16 * GIB),
        (512 * MIB) as f64
    );
    assert_eq!(metal_cache_clear_threshold_for(None, 0), (512 * MIB) as f64);
}

#[test]
fn runtime_capabilities_git_sha_is_valid_lowercase_hex() {
    let rt = get_runtime_capabilities();
    if let Some(ref sha) = rt.git_sha {
        assert!(
            (7..=40).contains(&sha.len())
                && sha
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "expected 7..=40 lowercase hex chars for git_sha, got {sha:?}"
        );
    }
}
