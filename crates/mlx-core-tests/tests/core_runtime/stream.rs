mod submission_tests {
    use mlx_core::array::{MxArray, clear_cache};
    use mlx_core::stream::{DeviceType, Stream, StreamContext};

    /// Also run with MLX_MAX_OPS_PER_BUFFER=1 to exercise finalization
    /// immediately after threshold commits. Releasing temporary roots and
    /// clearing the allocator cache must not lose cross-stream event or retention work.
    #[test]
    fn asynchronous_cross_stream_views_retain_dependencies() -> napi::Result<()> {
        let first = Stream::generation();
        let second = Stream::default(DeviceType::Gpu);
        let source: Vec<f32> = (0..256).map(|i| i as f32 - 128.0).collect();
        let mut state = {
            let _ctx = StreamContext::new(first);
            MxArray::from_float32(&source, &[16, 16])?
        };
        for _ in 0..24 {
            let next = {
                let _ctx = StreamContext::new(first);
                let result = state.add_scalar(1.0)?.reshape(&[256])?;
                MxArray::async_eval_arrays(&[&result]);
                result
            };
            state = {
                let _ctx = StreamContext::new(second);
                let result = next.mul_scalar(2.0)?.reshape(&[16, 16])?;
                MxArray::async_eval_arrays(&[&result]);
                result
            };
            state = {
                let _ctx = StreamContext::new(first);
                let result = state.mul_scalar(0.5)?;
                MxArray::async_eval_arrays(&[&result]);
                result
            };
            clear_cache();
        }
        // Synchronizing a stream remains a queue-completion boundary even
        // when its current command buffer contains no new dispatches.
        second.synchronize();
        first.synchronize();
        let expected: Vec<f32> = source.into_iter().map(|x| x + 24.0).collect();
        assert_eq!(state.to_float32()?.as_ref(), expected.as_slice());
        Ok(())
    }
}

mod generation_stream_tests {
    use mlx_core::accelerator::host_has_metal as metal_backend_available;
    use mlx_core::array::MxArray;
    use mlx_core::stream::{DeviceType, Stream, StreamContext};

    fn id(stream: Stream) -> (i32, i32) {
        (stream.inner.index, stream.inner.device_type)
    }

    /// Every `mlx_new_stream` takes the next global index and adds a command
    /// queue, so a stable index proves the thread reuses one stream.
    #[test]
    fn generation_stream_is_created_once_per_thread() -> napi::Result<()> {
        let generation = Stream::generation();
        for _ in 0..64 {
            assert_eq!(id(Stream::generation()), id(generation));
        }
        {
            let _ctx = StreamContext::new(generation);
            assert_eq!(id(Stream::generation()), id(generation));
        }
        if !metal_backend_available() {
            assert_eq!(id(generation), id(Stream::default(DeviceType::Gpu)));
            return Ok(());
        }
        assert_ne!(
            generation.inner.index,
            Stream::default(DeviceType::Gpu).inner.index
        );

        let (other, values) = std::thread::spawn(|| -> napi::Result<((i32, i32), Vec<f32>)> {
            let stream = Stream::generation();
            assert_eq!(id(Stream::generation()), id(stream));
            let _ctx = StreamContext::new(stream);
            let result = MxArray::from_float32(&[1.0, 2.0], &[2])?.add_scalar(1.0)?;
            result.eval();
            Ok((id(stream), result.to_float32()?.to_vec()))
        })
        .join()
        .map_err(|_| napi::Error::from_reason("generation stream thread panicked"))??;
        assert_ne!(other, id(generation));
        assert_eq!(values, [2.0, 3.0]);
        assert_eq!(id(Stream::generation()), id(generation));
        Ok(())
    }
}

mod wired_tests {
    use std::cell::{Cell, RefCell};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use mlx_core::stream::{WiredLeases, WiredResidency};
    use mlx_paged_attn::residency::{Clock, Resident, beat_with};

    thread_local! {
        static SET_CALLS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    }

    fn record(requested: usize) -> Option<usize> {
        SET_CALLS.with(|calls| calls.borrow_mut().push(requested));
        Some(0)
    }

    fn calls() -> Vec<usize> {
        SET_CALLS.with(|calls| calls.borrow().clone())
    }

    /// The lease is the model's, not the turn's: two turns ten seconds
    /// apart keep it, it lapses only after the keep-alive without a command,
    /// and the next command takes it again (Splash `buffersStayResident`).
    ///
    /// Mutation M1: the guard releases the lease when the iteration ends
    /// (the per-turn lease).
    #[test]
    fn wired_residency_holds_across_turns() {
        SET_CALLS.with(|calls| calls.borrow_mut().clear());
        let clock = Clock::new(600.0).unwrap();
        let residency = WiredResidency::with_parts(
            clock.clone(),
            Arc::new(Mutex::new(WiredLeases::default())),
            record,
            1000,
            Box::new(|| 700),
        );
        assert_eq!(calls(), [700]);
        for _ in 0..2 {
            let mut turn = residency.begin();
            turn.mark();
            drop(turn);
            assert!(residency.leased());
        }
        let last = Instant::now();
        let residents: Vec<Arc<dyn Resident>> = vec![residency.clone()];
        assert!(beat_with(
            &clock,
            &residents,
            last + Duration::from_secs(10),
            || ()
        ));
        assert!(beat_with(
            &clock,
            &residents,
            last + Duration::from_secs(599),
            || ()
        ));
        assert_eq!(calls(), [700]);
        assert!(!beat_with(
            &clock,
            &residents,
            last + Duration::from_secs(601),
            || ()
        ));
        assert_eq!(calls(), [700, 0]);
        assert!(!residency.leased());
        let mut turn = residency.begin();
        turn.mark();
        drop(turn);
        assert!(residency.leased());
        assert_eq!(calls(), [700, 0, 700]);
        drop(residents);
        drop(residency);
        assert_eq!(calls(), [700, 0, 700, 0]);
    }

    #[test]
    fn wired_residency_never_lapses_with_a_turn_open() {
        SET_CALLS.with(|calls| calls.borrow_mut().clear());
        let clock = Clock::new(600.0).unwrap();
        let residency = WiredResidency::with_parts(
            clock.clone(),
            Arc::new(Mutex::new(WiredLeases::default())),
            record,
            1000,
            Box::new(|| 2000),
        );
        assert_eq!(calls(), [1000]);
        let mut turn = residency.begin();
        turn.mark();
        let residents: Vec<Arc<dyn Resident>> = vec![residency.clone()];
        let far = Instant::now() + Duration::from_secs(1_000_000);
        assert!(beat_with(&clock, &residents, far, || ()));
        assert!(residency.leased());
        drop(turn);
    }

    #[test]
    fn overlapping_leases_restore_zero_or_nonzero_only_after_last_owner() {
        for baseline in [0, 23] {
            for reverse in [false, true] {
                let current = Cell::new(baseline);
                let mut set = |next| Some(current.replace(next));
                let mut leases = WiredLeases::default();
                let a = leases.acquire(50, &mut set).unwrap();
                let b = leases.acquire(80, &mut set).unwrap();
                let c = leases.acquire(40, &mut set).unwrap();
                assert_eq!(current.get(), 80);
                let order = if reverse { [c, b, a] } else { [a, b, c] };
                for id in &order[..2] {
                    leases.release(*id, &mut set);
                    assert_eq!(current.get(), 80);
                }
                leases.release(order[2], &mut set);
                assert_eq!(current.get(), baseline);
                assert!(leases.baseline.is_none());
            }
        }
    }

    #[test]
    fn failed_acquisition_does_not_create_a_lease_or_replace_baseline() {
        let mut leases = WiredLeases::default();
        assert!(leases.acquire(50, |_| None).is_none());
        assert!(leases.baseline.is_none() && leases.active.is_empty());
        let a = leases.acquire(50, |_| Some(7)).unwrap();
        assert!(leases.acquire(80, |_| None).is_none());
        assert_eq!(leases.current, 50);
        assert_eq!(leases.active.len(), 1);
        leases.release(a, |next| {
            assert_eq!(next, 7);
            Some(50)
        });
        assert!(leases.baseline.is_none());
    }

    #[test]
    fn failed_restore_retries_original_baseline_after_next_lease() {
        let mut leases = WiredLeases::default();
        let a = leases.acquire(50, |_| Some(0)).unwrap();
        leases.release(a, |_| None);
        assert_eq!(leases.baseline, Some(0));
        let b = leases.acquire(80, |_| Some(50)).unwrap();
        leases.release(a, |_| panic!("released lease must be ignored"));
        leases.release(b, |next| {
            assert_eq!(next, 0);
            Some(80)
        });
        assert!(leases.baseline.is_none());
    }
}
