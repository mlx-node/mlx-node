use std::fs;

use mlx_core::models::harrier::persistence::{load_impl, reject_quantized_checkpoint};
use serde_json::json;

mod tests {
    use super::*;

    #[test]
    fn dense_harrier_configs_remain_accepted() {
        let dense = json!({ "model_type": "harrier", "hidden_size": 1024 });
        assert!(reject_quantized_checkpoint(&dense, "/tmp/harrier").is_ok());

        let empty_stub = json!({ "model_type": "harrier", "quantization": {} });
        assert!(reject_quantized_checkpoint(&empty_stub, "/tmp/harrier").is_ok());
    }

    #[test]
    fn harrier_rejects_nonempty_quantization_metadata() {
        for block in [
            json!({ "mode": "affine", "bits": 4, "group_size": 64 }),
            json!({ "mode": "mxfp4", "bits": 4, "group_size": 32 }),
            json!({ "mode": "mxfp8", "bits": 8, "group_size": 32 }),
            json!({ "mode": "nvfp4", "bits": 4, "group_size": 16 }),
            json!({ "mode": "sym8", "bits": 8, "group_size": null }),
        ] {
            let mode = block["mode"].as_str().expect("test mode");
            let config = json!({
                "model_type": "harrier",
                "quantization": block.clone(),
                "quantization_config": block,
            });
            let err = reject_quantized_checkpoint(&config, "/tmp/harrier")
                .expect_err("Harrier's dense runtime must reject quantized metadata");
            assert!(err.reason.contains(mode), "{}", err.reason);
            assert!(
                err.reason.contains("no quantized-weight support"),
                "{}",
                err.reason
            );
        }
    }

    #[test]
    fn harrier_load_rejects_quantization_before_weight_io() {
        let dir = std::env::temp_dir().join(format!(
            "mlx-harrier-quant-reject-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).expect("create Harrier smoke directory");
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&json!({
                "model_type": "harrier",
                "hidden_size": 1024,
                "num_attention_heads": 16,
                "num_hidden_layers": 1,
                "num_key_value_heads": 2,
                "intermediate_size": 3072,
                "vocab_size": 151936,
                "quantization": {
                    "mode": "mxfp4",
                    "bits": 4,
                    "group_size": 32,
                },
            }))
            .expect("serialize config"),
        )
        .expect("write config.json");

        // There is deliberately no safetensors file: the quantization contract
        // must reject first rather than fall through to weight loading.
        let err = match load_impl(dir.to_str().expect("UTF-8 temp path")) {
            Err(err) => err,
            Ok(_) => panic!("quantized Harrier config must fail before missing weights"),
        };
        assert!(
            err.reason.contains("no quantized-weight support"),
            "{}",
            err.reason
        );

        fs::remove_dir_all(&dir).expect("remove Harrier smoke directory");
    }
}
