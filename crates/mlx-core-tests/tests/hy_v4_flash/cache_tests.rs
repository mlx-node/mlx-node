use mlx_core::array::MxArray;
use mlx_core::models::hy_v4_flash::cache::*;
use mlx_core::models::hy_v4_flash::stats;

fn pattern_f16(rows: std::ops::Range<usize>, width: usize) -> MxArray {
    let n = rows.len();
    let bits: Vec<u16> = rows
        .flat_map(|p| {
            (0..width).map(move |c| {
                // Finite non-zero f16 bit pattern unique per (p, c)
                0x3C00 | (((p * 37 + c * 13) & 0x03FF) as u16)
            })
        })
        .collect();
    MxArray::from_float16(&bits, &[n as i64, width as i64]).unwrap()
}

fn bits_of(x: &MxArray) -> Vec<u16> {
    x.to_uint16_native().unwrap().to_vec()
}

#[test]
fn circular_window_ring_wrap_around_truncate_and_snapshot_round_trip() {
    let window = 12usize;
    let width = 576usize;
    let cap = window + WINDOW_SLACK;
    let mut ring = WindowRing::new(window, WINDOW_SLACK, width as i64);

    // Prefill chunk larger than cap (Linear path) followed by decode wrap-arounds (Ring path).
    let total = cap * 2 + 7;
    let all = pattern_f16(0..total, width);
    let all_bits = bits_of(&all);
    let row_bits = |p: usize| &all_bits[p * width..(p + 1) * width];

    // 1. Large prefill chunk: 0..20 (> cap = window + WINDOW_SLACK = 18).
    match ring.append(&pattern_f16(0..20, width), 0).unwrap() {
        WindowKeys::Linear { keys, first } => {
            assert_eq!(first, 0);
            assert_eq!(keys.shape_at(0).unwrap(), 20);
        }
        WindowKeys::Ring { .. } => panic!("expected Linear for prefill chunk > cap"),
    }
    assert_eq!((ring.len(), ring.kept(), ring.cap()), (20, cap, cap));

    // 2. Decode single & multi-row appends crossing wrap boundary multiple times
    // (including B=6 speculative verify widths).
    let mut pos = 20;
    let steps = [1usize, 3, 2, 1, 6, 1, 5, 4];
    let mut si = 0;
    while pos < total {
        let step = steps[si % steps.len()];
        si += 1;
        let end = (pos + step).min(total);
        let chunk = pattern_f16(pos..end, width);
        match ring.append(&chunk, pos).unwrap() {
            WindowKeys::Ring { keys, cap: c } => {
                assert_eq!(c, cap);
                let buf_bits = bits_of(keys);
                let first_valid = end - cap;
                for p in first_valid..end {
                    let slot = p % cap;
                    assert_eq!(
                        &buf_bits[slot * width..(slot + 1) * width],
                        row_bits(p),
                        "slot {slot} for pos {p}"
                    );
                }
            }
            WindowKeys::Linear { .. } => panic!("expected Ring for decode step {step}"),
        }
        pos = end;
    }
    assert_eq!(pos, total);

    // 3. Snapshot + from_snapshot bit-exact round-trip.
    let snap = ring.snapshot().unwrap();
    assert_eq!((snap.len(), snap.kept()), (total, cap));
    let snap_bits = bits_of(snap.rows().unwrap());
    let expected_linear: Vec<u16> = (total - cap..total)
        .flat_map(|p| row_bits(p).iter().copied())
        .collect();
    assert_eq!(snap_bits, expected_linear);

    let rebuilt = WindowRing::from_snapshot(&snap, WINDOW_SLACK).unwrap();
    assert_eq!((rebuilt.len(), rebuilt.kept()), (total, cap));
    let rebuilt_buf = bits_of(rebuilt.buf().unwrap());
    for p in total - cap..total {
        let slot = p % cap;
        assert_eq!(
            &rebuilt_buf[slot * width..(slot + 1) * width],
            row_bits(p),
            "rebuilt slot {slot} for pos {p}"
        );
    }
    assert_eq!(
        bits_of(rebuilt.snapshot().unwrap().rows().unwrap()),
        snap_bits
    );

    // 4. O(1) metadata-only truncate within WINDOW_SLACK triggers zero evals and
    // preserves all remaining window rows intact.
    let evals_before = stats::thread_evals();
    let target = total - WINDOW_SLACK;
    ring.truncate(target).unwrap();
    assert_eq!(stats::thread_evals(), evals_before);
    assert_eq!((ring.len(), ring.kept()), (target, window));
    let after_trunc = bits_of(ring.snapshot().unwrap().rows().unwrap());
    let expected_after_trunc: Vec<u16> = (target - window..target)
        .flat_map(|p| row_bits(p).iter().copied())
        .collect();
    assert_eq!(after_trunc, expected_after_trunc);

    // Appending replacement rows overwrites discarded tail slots without touching snap.
    let repl = pattern_f16(1000..1002, width);
    let repl_bits = bits_of(&repl);
    ring.append(&repl, target).unwrap();
    let after_repl = bits_of(ring.snapshot().unwrap().rows().unwrap());
    assert_eq!(&after_repl[..window * width], &expected_after_trunc[..]);
    assert_eq!(&after_repl[window * width..], &repl_bits[..]);
    assert_eq!(bits_of(snap.rows().unwrap()), expected_linear);
}

#[test]
fn ring_write_non_donatable_preserves_shared_buffer() {
    let cap = 7usize;
    let width = 12usize;
    let base = pattern_f16(0..cap, width);
    MxArray::eval_arrays_with_context(&[&base], "test ring base").unwrap();
    let base_bits = bits_of(&base);

    // Holding an alias makes `is_donatable(base, out)` false, forcing a safe copy.
    let alias = base.clone();
    let patch = pattern_f16(100..103, width);
    let patch_bits = bits_of(&patch);
    let out = mlx_core::models::hy_v4_flash::ops::ring_write(&base, &patch, 5, cap).unwrap();
    MxArray::eval_arrays_with_context(&[&out], "test ring write").unwrap();

    assert_eq!(bits_of(&alias), base_bits);
    let out_bits = bits_of(&out);
    for slot in 0..cap {
        let got = &out_bits[slot * width..(slot + 1) * width];
        let want = match slot {
            5 => &patch_bits[0..width],
            6 => &patch_bits[width..2 * width],
            0 => &patch_bits[2 * width..3 * width],
            _ => &base_bits[slot * width..(slot + 1) * width],
        };
        assert_eq!(got, want, "slot {slot}");
    }
}

#[test]
fn window_ring_o1_truncate_drop_five_and_six() {
    assert_eq!(WINDOW_SLACK, 6);
    let window = 12usize;
    let width = 32usize;
    let cap = window + WINDOW_SLACK;
    let total = 30usize;
    let all = pattern_f16(0..total, width);
    let all_bits = bits_of(&all);
    let row_bits = |p: usize| &all_bits[p * width..(p + 1) * width];

    for drop_n in [5usize, 6usize] {
        let mut ring = WindowRing::new(window, WINDOW_SLACK, width as i64);
        // Prefill 0..24 then append `drop_n` speculative decode rows.
        let base = total - drop_n;
        ring.append(&pattern_f16(0..base, width), 0).unwrap();
        assert_eq!((ring.len(), ring.kept()), (base, cap));
        match ring.append(&pattern_f16(base..total, width), base).unwrap() {
            WindowKeys::Ring { .. } => {}
            WindowKeys::Linear { .. } => panic!("drop={drop_n} should stay on Ring"),
        }
        assert_eq!((ring.len(), ring.kept()), (total, cap));
        assert!(ring.can_truncate(base));

        let evals_before = stats::thread_evals();
        ring.truncate(base).unwrap();
        assert_eq!(
            stats::thread_evals(),
            evals_before,
            "drop={drop_n} truncate must be O(1) with 0 evals"
        );
        assert_eq!(ring.len(), base);
        let snap_bits = bits_of(ring.snapshot().unwrap().rows().unwrap());
        let expected: Vec<u16> = (base - ring.kept()..base)
            .flat_map(|p| row_bits(p).iter().copied())
            .collect();
        assert_eq!(snap_bits, expected, "drop={drop_n} preserved rows");
    }

    // Refuses drop = WINDOW_SLACK + 1 = 7.
    let mut ring = WindowRing::new(window, WINDOW_SLACK, width as i64);
    ring.append(&pattern_f16(0..total, width), 0).unwrap();
    assert!(!ring.can_truncate(total - WINDOW_SLACK - 1));
    assert!(ring.truncate(total - WINDOW_SLACK - 1).is_err());
}
