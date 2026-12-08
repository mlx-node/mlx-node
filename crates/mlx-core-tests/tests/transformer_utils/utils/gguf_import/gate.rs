use std::path::Path;

use mlx_core::utils::gguf_import::GgufPreload;
use mlx_core::utils::gguf_import::gate::{compare, family_from_env, manifest, preload_input};

/// `MLX_GATE_GGUF` (+ `MLX_GATE_COMPANION`), `MLX_GATE_MANIFEST`
/// (+ `MLX_GATE_COMPANION_MANIFEST`, `MLX_GATE_JOINT_HEAD_MANIFEST`),
/// `MLX_GATE_FAMILY` (default qwen3_5), `MLX_GATE_FLIP=name:byte:bit`.
#[test]
#[ignore = "reads a real GGUF; set MLX_GATE_GGUF and MLX_GATE_MANIFEST"]
fn preload_manifest_equals_golden() {
    let gguf = std::env::var_os("MLX_GATE_GGUF").expect("set MLX_GATE_GGUF");
    let golden = std::env::var_os("MLX_GATE_MANIFEST").expect("set MLX_GATE_MANIFEST");
    let companion = std::env::var_os("MLX_GATE_COMPANION");
    let companion_golden = std::env::var_os("MLX_GATE_COMPANION_MANIFEST");
    let mut input = preload_input(
        Path::new(&gguf),
        companion.as_deref().map(Path::new),
        family_from_env(),
        companion.is_some(),
    )
    .unwrap();
    if let Ok(spec) = std::env::var("MLX_GATE_FLIP") {
        let mut parts = spec.rsplitn(3, ':');
        let bit = parts.next().unwrap().parse().unwrap();
        let byte = parts.next().unwrap().parse().unwrap();
        input.flip = Some((parts.next().unwrap().to_string(), byte, bit));
    }
    let preload = GgufPreload::load(&input).unwrap();
    let s = &preload.stats;
    eprintln!(
        "PRELOAD_S {:.3} READ_WAIT_S {:.3} BYTES {} GPU {} CPU {} NOCACHE {} RESIDENT {:?}",
        s.preload_secs, s.read_secs, s.bytes, s.gpu_tensors, s.cpu_tensors, s.nocache, s.resident
    );
    let mut bad = compare("main", &manifest(&preload.main), Path::new(&golden));
    if let Some(path) = companion_golden {
        bad += compare("companion", &manifest(&preload.companion), Path::new(&path));
    }
    if let Some(path) = std::env::var_os("MLX_GATE_JOINT_HEAD_MANIFEST") {
        let head = &preload.clef_head.as_ref().expect("no CLEF head").0;
        bad += compare("joint_head", &manifest(head), Path::new(&path));
    }
    assert_eq!(bad, 0, "tensors differ from the golden");
}

/// Phase 1 G1: every listed real model, Auto vs CpuOnly vs baseline golden,
/// followed by the four source bit-flip cases on the 27B model.
#[test]
#[ignore = "reads every real G1 GGUF; set MLX_GATE_LIST and MLX_GATE_GOLDEN"]
fn gate1_whole_model() {
    super::gate1::run();
}
