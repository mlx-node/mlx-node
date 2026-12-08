use std::sync::Arc;

use crate::test_support::{Rng, Temp, kquant_layer};
use mlx_core::models::hy_v4_flash::MoeConfig;
use mlx_core::models::hy_v4_flash::bank::*;
use mlx_core::models::hy_v4_flash::scan::{ExpertClass, ExpertLayer, Located};
use mlx_core::models::hy_v4_flash::weights::{Dense, MmapDenseSpec};
use mlx_core::moe_stream::io::{IoPool, ShardSet};
use mlx_core::utils::gguf::{GgufTensorInfo, GgufTensorType};

#[test]
fn rset_boundary_pins_partial_layer_projections_without_exceeding_budget() {
    // SAFETY: pure process-wide Metal availability probe.
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        return;
    }
    let moe = MoeConfig {
        n_experts: 6,
        n_used: 2,
        n_shared: 1,
        ff: 256,
        latent: 256,
        route_scale: 1.0,
        norm_topk: true,
    };
    let classes = [
        None,
        Some(ExpertClass::Q6kDown),
        Some(ExpertClass::Q6kDown),
        Some(ExpertClass::Q4kDown),
    ];
    let mut rng = Rng::new(73);
    let mut file = rng.bytes(1024);
    let experts: Vec<Option<ExpertLayer>> = classes
        .iter()
        .enumerate()
        .map(|(il, c)| c.map(|c| kquant_layer(&mut rng, &moe, il, c, 32, &mut file)))
        .collect();
    let mut add_dense = |name: &str, ty: GgufTensorType| {
        file.resize(file.len() + (32 - file.len() % 32) % 32, 0);
        let off = file.len() as u64;
        let info = GgufTensorInfo {
            name: name.into(),
            n_dims: 2,
            dims: vec![64, 16],
            tensor_type: ty,
            offset: 0,
        };
        let bytes = info.data_size().unwrap();
        file.extend(rng.bytes(bytes as usize));
        Located {
            shard: 0,
            data_offset: off,
            info,
        }
    };
    let emb_loc = add_dense("token_embd.weight", GgufTensorType::Q8_0);
    let out_loc = add_dense("output.weight", GgufTensorType::BF16);
    let dir = Temp::new("bank-rset-boundary");
    let path = dir.write("data.bin", &file);
    let dense_spec = MmapDenseSpec {
        token_embd: Some((emb_loc, 16, 64)),
        output: Some((out_loc, 16, 64)),
    };
    let ps = std::slice::from_ref(&path);
    let open = |budget: u64| {
        let pool = IoPool::new(Arc::new(ShardSet::open(&[path.as_path()]).unwrap()), 2).unwrap();
        KqBank::new_mmap_with_dense(pool, &moe, &experts, ps, 0, false, budget, &dense_spec)
            .unwrap()
    };

    let (full, full_dense) = open(u64::MAX);
    let rset_supported = full.has_residency_set();
    let emb_bytes = match full_dense.token_embd {
        Some(Dense::MmapQ8_0 { ref buf, .. }) => buf.nbytes() as u64,
        _ => panic!("expected mmap token_embd"),
    };
    let out_bytes = match full_dense.output {
        Some(Dense::MmapBf16 { ref buf, .. }) => buf.nbytes() as u64,
        _ => panic!("expected mmap output"),
    };
    let l1_bytes: u64 = full
        .mmap_layer(1, 0)
        .unwrap()
        .unwrap()
        .iter()
        .map(|p| p.buf.nbytes() as u64)
        .sum();
    let l2_projs: Vec<u64> = full
        .mmap_layer(2, 0)
        .unwrap()
        .unwrap()
        .iter()
        .map(|p| p.buf.nbytes() as u64)
        .collect();
    assert_eq!(l2_projs.len(), 3);
    let (l2_gate, l2_up, l2_down) = (l2_projs[0], l2_projs[1], l2_projs[2]);
    assert!(l2_gate > 0 && l2_up > 0 && l2_down > 0);
    drop(full_dense);
    drop(full);

    let base = emb_bytes + out_bytes + l1_bytes;

    // 1. Budget fits dense + layer 1 + layer 2 gate only (1 byte short of up).
    let b1 = base + l2_gate + l2_up - 1;
    let (bank1, dense1) = open(b1);
    assert!(bank1.rset_pinned_bytes() <= b1);
    if rset_supported {
        assert_eq!(
            (bank1.rset_pinned_bytes(), bank1.rset_pinned_bufs()),
            (base + l2_gate, 6)
        );
    }
    for il in [1, 2, 3] {
        assert!(bank1.mmap_layer(il, 0).unwrap().is_some());
    }
    drop(dense1);
    drop(bank1);

    // 2. Budget fits dense + layer 1 + layer 2 gate + up (excludes down + layer 3).
    let b2 = base + l2_gate + l2_up + l2_down - 1;
    let (bank2, dense2) = open(b2);
    assert!(bank2.rset_pinned_bytes() <= b2);
    if rset_supported {
        assert_eq!(
            (bank2.rset_pinned_bytes(), bank2.rset_pinned_bufs()),
            (base + l2_gate + l2_up, 7)
        );
    }
    for il in [1, 2, 3] {
        assert!(bank2.mmap_layer(il, 0).unwrap().is_some());
    }
    drop(dense2);
    drop(bank2);

    // 3. Budget is 1 byte short of even a single projection of layer 2 (all 3 >= l2_gate).
    let min_proj = l2_gate.min(l2_up).min(l2_down);
    let b3 = base + min_proj - 1;
    let (bank3, dense3) = open(b3);
    assert!(bank3.rset_pinned_bytes() <= b3);
    if rset_supported {
        assert_eq!(
            (bank3.rset_pinned_bytes(), bank3.rset_pinned_bufs()),
            (base, 5)
        );
    }
    drop(dense3);
    drop(bank3);
}
