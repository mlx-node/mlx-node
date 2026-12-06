use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::mtp::*;

#[test]
fn waiting_rows_take_prefix_splits_mixed_chunks_without_drift() {
    let mut q = WaitingRows::default();
    let make = |start: usize, count: usize| -> (MxArray, Vec<u32>) {
        let vals: Vec<f32> = (start..start + count)
            .flat_map(|r| {
                [
                    r as f32,
                    (r * 10 + 1) as f32,
                    (r * 10 + 2) as f32,
                    (r * 10 + 3) as f32,
                ]
            })
            .collect();
        let arr = MxArray::from_float32(&vals, &[1, count as i64, 4]).unwrap();
        let toks: Vec<u32> = (start..start + count).map(|r| (r + 100) as u32).collect();
        (arr, toks)
    };
    let (a, ta) = make(0, 3);
    let (b, tb) = make(3, 1);
    let (c, tc) = make(4, 5);
    q.push_chunk(a, &ta);
    q.push_chunk(b, &tb);
    q.push_chunk(c, &tc);
    assert_eq!(q.len(), 9);

    // Drain 6 rows (spanning chunk a(3), b(1), and prefix 2 of c(5)).
    let (win1, toks1) = q.take_prefix(6).unwrap();
    assert_eq!(toks1, vec![100, 101, 102, 103, 104, 105]);
    assert_eq!(win1.shape().unwrap().as_ref(), &[1, 6, 4]);
    let flat1 = win1.to_float32().unwrap();
    for r in 0..6 {
        assert_eq!(flat1[r * 4], r as f32);
        assert_eq!(flat1[r * 4 + 3], (r * 10 + 3) as f32);
    }
    assert_eq!(q.len(), 3);

    // Drain remaining 3 rows from the split tail of c.
    let (win2, toks2) = q.take_prefix(3).unwrap();
    assert_eq!(toks2, vec![106, 107, 108]);
    assert_eq!(win2.shape().unwrap().as_ref(), &[1, 3, 4]);
    let flat2 = win2.to_float32().unwrap();
    for i in 0..3 {
        let r = 6 + i;
        assert_eq!(flat2[i * 4], r as f32);
        assert_eq!(flat2[i * 4 + 3], (r * 10 + 3) as f32);
    }
    assert_eq!(q.len(), 0);
    assert!(q.as_window().unwrap().is_none());
}
