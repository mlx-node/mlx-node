use std::path::PathBuf;

use mlx_core::array::{DType, MxArray};
use mlx_core::quality::cache::{
    EvalCacheMeta, EvalIdentity, invalidate_meta, new_generation, read_meta, read_row, write_meta,
    write_row,
};
use mlx_core::quality::scoring::{TeacherLogits, TeacherRow};

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mlx_eval_cache_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A cached row must come back with every tensor, at the dtype and shape the
/// scorer expects, and with `tokens` byte-identical — the ids are the whole
/// reason score mode never re-tokenizes.
/// A capture that dies partway must leave nothing `score` will read. Rows
/// keep fixed names and are overwritten in place, so a surviving `meta.json`
/// would let the new teacher's early rows be scored alongside the old
/// teacher's late ones, under the old teacher's identity.
/// A truncated digest in `meta.json` is an error, not a panic.
///
/// `meta.json` is plain text on disk. The mismatch message shows a prefix
/// of the cached digest, so a short value there would panic on the model
/// thread — killing the operation instead of reporting a corrupt cache.
#[test]
fn a_malformed_cached_digest_is_an_error_not_a_panic() {
    let candidate = EvalIdentity::fixture("a");
    for broken in ["", "abc", "zz".repeat(32).as_str()] {
        let cached = EvalIdentity {
            model_type: "qwen3_5".to_string(),
            tokenizer_sha256: broken.to_string(),
        };
        let Err(err) = candidate.require_match(&cached) else {
            panic!("a malformed digest {broken:?} must be refused");
        };
        assert!(
            err.reason.contains("64-character hex digest"),
            "message must name the cause: {}",
            err.reason
        );
    }

    // A well-formed digest still reports the ordinary mismatch.
    let Err(err) = candidate.require_match(&EvalIdentity::fixture("b")) else {
        panic!("a different well-formed digest must be refused");
    };
    assert!(
        err.reason.contains("different tokenizer"),
        "message must name the cause: {}",
        err.reason
    );
}

#[test]
fn invalidate_meta_leaves_no_readable_cache() {
    let dir = scratch("invalidate");
    let meta = EvalCacheMeta {
        teacher_path: "/models/teacher-a".to_string(),
        identity: EvalIdentity::fixture("a"),
        generation: new_generation(),
        teacher_quantized: false,
        vocab_size: 32,
        seq_len: 8,
        top_k: 4,
        rows: 3,
        positions: 21,
    };
    write_meta(&dir, &meta).unwrap();
    read_meta(&dir).expect("meta must be readable before invalidation");

    invalidate_meta(&dir).expect("invalidation must succeed");
    assert!(
        read_meta(&dir).is_err(),
        "score must fail loudly on a cache whose capture did not finish"
    );
    // Idempotent: a first-ever capture has no meta to remove.
    invalidate_meta(&dir).expect("invalidation must tolerate a missing meta");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn teacher_row_survives_a_safetensors_round_trip() {
    let dir = scratch("roundtrip");
    let tokens: Vec<u32> = vec![7, 11, 13, 17, 19];
    let p = tokens.len() as i64 - 1;
    let k = 3i64;

    let row = TeacherRow {
        tokens: tokens.clone(),
        logits: TeacherLogits {
            logits: MxArray::from_float32(&vec![0.5f32; (p * k) as usize], &[p, k]).unwrap(),
            indices: MxArray::from_uint32(&vec![2u32; (p * k) as usize], &[p, k]).unwrap(),
            lse: MxArray::from_float32(&vec![1.25f32; p as usize], &[p]).unwrap(),
            target_logprob: MxArray::from_float32(&vec![-2.5f32; p as usize], &[p]).unwrap(),
            argmax: MxArray::from_uint32(&vec![4u32; p as usize], &[p]).unwrap(),
        },
    };
    write_row(&dir, 0, &row).unwrap();

    let back = read_row(&dir, 0).unwrap();
    assert_eq!(back.tokens, tokens, "token ids must survive byte-identical");
    assert_eq!(back.logits.positions().unwrap(), p);
    assert_eq!(back.logits.support().unwrap(), k);
    assert_eq!(back.logits.logits.dtype().unwrap(), DType::Float32);
    assert_eq!(
        back.logits.indices.dtype().unwrap(),
        DType::Uint32,
        "indices must stay U32 — an astype here would silently cost ids above 2^24"
    );
    assert_eq!(back.logits.argmax.dtype().unwrap(), DType::Uint32);
    assert_eq!(back.logits.lse.dtype().unwrap(), DType::Float32);
    assert_eq!(back.logits.target_logprob.to_float32().unwrap()[0], -2.5);

    let meta = EvalCacheMeta {
        teacher_path: "/models/teacher".to_string(),
        identity: EvalIdentity::fixture("a"),
        generation: new_generation(),
        teacher_quantized: false,
        vocab_size: 32,
        seq_len: 5,
        top_k: 3,
        rows: 1,
        positions: p as u64,
    };
    write_meta(&dir, &meta).unwrap();
    let meta_back = read_meta(&dir).unwrap();
    assert_eq!(meta_back.teacher_path, meta.teacher_path);
    assert_eq!(meta_back.vocab_size, 32);
    assert_eq!(meta_back.positions, p as u64);

    std::fs::remove_dir_all(&dir).ok();
}
