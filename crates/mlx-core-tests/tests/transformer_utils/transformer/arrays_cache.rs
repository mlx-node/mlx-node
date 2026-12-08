use mlx_core::array::MxArray;
use mlx_core::transformer::arrays_cache::ArraysCache;

#[test]
fn stack_and_scatter_preserve_request_rows() {
    let mut a = ArraysCache::new(2);
    a.set(0, MxArray::from_float32(&[1.0, 2.0], &[1, 2]).unwrap())
        .unwrap();
    a.set(1, MxArray::from_float32(&[3.0], &[1, 1]).unwrap())
        .unwrap();
    let mut b = ArraysCache::new(2);
    b.set(0, MxArray::from_float32(&[10.0, 20.0], &[1, 2]).unwrap())
        .unwrap();
    b.set(1, MxArray::from_float32(&[30.0], &[1, 1]).unwrap())
        .unwrap();

    let stacked = ArraysCache::stack_rows(&[&a, &b]).unwrap();
    assert_eq!(stacked.get(0).unwrap().shape().unwrap().as_ref(), [2, 2]);
    let row0 = stacked.row(0, 2).unwrap();
    let row1 = stacked.row(1, 2).unwrap();
    assert_eq!(
        row0.get(0).unwrap().to_float32().unwrap().as_ref(),
        [1.0, 2.0]
    );
    assert_eq!(
        row1.get(0).unwrap().to_float32().unwrap().as_ref(),
        [10.0, 20.0]
    );
    assert_eq!(row0.get(1).unwrap().to_float32().unwrap().as_ref(), [3.0]);
    assert_eq!(row1.get(1).unwrap().to_float32().unwrap().as_ref(), [30.0]);
}
