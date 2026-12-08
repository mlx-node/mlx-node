pub(crate) use mlx_core::models::qwen3_5::gdn_sidecar::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::config::Qwen3_5Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::layer_cache::Qwen3_5LayerCache;

mod tests {
    use super::*;

    /// 8 layers, `full_attention_interval = 4`: linear at 0,1,2,4,5,6 and full
    /// attention at 3,7. Small GDN dims so a mis-ordered round trip is visible.
    fn config() -> Qwen3_5Config {
        Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 32,
            hidden_size: 16,
            num_layers: 8,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 32,
            rms_norm_eps: 1e-6,
            head_dim: 8,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 256,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 2,
            linear_num_value_heads: 2,
            linear_num_key_heads: 1,
            linear_key_head_dim: 3,
            linear_value_head_dim: 4,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 100_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        }
    }

    fn geo_of(cfg: &Qwen3_5Config) -> GdnSidecarGeometry {
        geometry(cfg, DType::BFloat16).expect("geometry")
    }

    #[test]
    fn gdn_layers_excludes_full_attention() {
        let cfg = config();
        assert_eq!(gdn_layers(&cfg), vec![0, 1, 2, 4, 5, 6]);
        assert_eq!(geo_of(&cfg).gdn_layers, 6);
    }

    #[test]
    fn all_linear_or_no_layers_installs_no_policy() {
        // conv kernel of 1 leaves K-1 = 0: not representable.
        let mut cfg = config();
        cfg.linear_conv_kernel_dim = 1;
        assert!(geometry(&cfg, DType::BFloat16).is_none());
        // Unsupported dtype: codec cannot round-trip.
        assert!(geometry(&config(), DType::Int8).is_none());
    }

    /// Build a full-length cache vec, filling each GDN layer's conv (bf16, or
    /// f16 when `bf16` is false) and recurrent (`rec` dtype) slots with
    /// distinct patterns so a mis-ordered round trip is visible.
    fn caches_for(
        cfg: &Qwen3_5Config,
        geo: &GdnSidecarGeometry,
        bf16: bool,
        rec: DType,
    ) -> Vec<Qwen3_5LayerCache> {
        let conv_elems = geo.conv_elements().unwrap();
        let rec_elems = geo.recurrent_elements().unwrap();
        let conv_shape = geo.conv_shape();
        let rec_shape = geo.recurrent_shape();
        let mut caches: Vec<Qwen3_5LayerCache> = (0..cfg.num_layers as usize)
            .map(|i| {
                if cfg.is_linear_layer(i) {
                    Qwen3_5LayerCache::new_linear()
                } else {
                    Qwen3_5LayerCache::new_full_attention()
                }
            })
            .collect();
        for (ordinal, &layer) in gdn_layers(cfg).iter().enumerate() {
            let make = |n: usize, tag: u16, shape: &[i64], dtype: DType| -> MxArray {
                let raw: Vec<u16> = (0..n)
                    .map(|i| (i as u16).wrapping_mul(31).wrapping_add(tag))
                    .collect();
                match dtype {
                    DType::BFloat16 => MxArray::from_bfloat16(&raw, shape).unwrap(),
                    DType::Float16 => MxArray::from_float16(&raw, shape).unwrap(),
                    // Low mantissa bits set (and subnormals for small `r`):
                    // finite patterns a bf16 round trip would not preserve.
                    _ => MxArray::from_float32(
                        &raw.iter()
                            .map(|&r| f32::from_bits((u32::from(r) << 8) | 0x11))
                            .collect::<Vec<_>>(),
                        shape,
                    )
                    .unwrap(),
                }
            };
            let conv_dtype = if bf16 {
                DType::BFloat16
            } else {
                DType::Float16
            };
            if let Some(Qwen3_5LayerCache::Linear(arrays)) = caches.get_mut(layer) {
                arrays
                    .set(
                        0,
                        make(conv_elems, ordinal as u16 * 2, &conv_shape, conv_dtype),
                    )
                    .expect("test cache slot 0");
                arrays
                    .set(1, make(rec_elems, ordinal as u16 * 2 + 1, &rec_shape, rec))
                    .expect("test cache slot 1");
            }
        }
        caches
    }

    #[test]
    fn payload_round_trips_layer_major_and_bit_exact() {
        use mlx_core::models::qwen3_5::model::arrays_bits_equal_for_test;
        let cfg = config();
        let geo = geo_of(&cfg);
        let caches = caches_for(&cfg, &geo, true, DType::Float32);

        let mut cell = vec![0u8; geo.cell_bytes().unwrap() as usize];
        assert!(
            encode_into(&cfg, &geo, &caches, &mut cell).unwrap(),
            "bf16 conv + f32 recurrent caches must encode"
        );
        assert_eq!(cell.len(), 6 * (3 * 14 * 2 + 2 * 4 * 3 * 4));

        let decoded = decode_caches(&cfg, &geo, &cell)
            .unwrap()
            .expect("payload must decode");
        assert_eq!(decoded.len(), caches.len());
        for (layer, (before, after)) in caches.iter().zip(decoded.iter()).enumerate() {
            match (before, after) {
                (Qwen3_5LayerCache::FullAttention(_), Qwen3_5LayerCache::FullAttention(_)) => {}
                (Qwen3_5LayerCache::Linear(b), Qwen3_5LayerCache::Linear(a)) => {
                    assert_eq!(a.get(0).unwrap().dtype().unwrap(), DType::BFloat16);
                    assert_eq!(a.get(1).unwrap().dtype().unwrap(), DType::Float32);
                    for slot in 0..2 {
                        assert!(
                            arrays_bits_equal_for_test(b.get(slot).unwrap(), a.get(slot).unwrap())
                                .unwrap(),
                            "layer {layer} slot {slot} diverged",
                        );
                    }
                }
                _ => panic!("layer {layer} variant changed across the round trip"),
            }
        }
    }

    #[test]
    fn capture_skips_rather_than_mislabels_wrong_dtype() {
        let cfg = config();
        let geo = geo_of(&cfg);
        // f16 has the same byte width as bf16, so a length check alone would let
        // it through and the label would lie about the element type.
        let caches = caches_for(&cfg, &geo, false, DType::Float32);
        assert!(
            !encode_into(
                &cfg,
                &geo,
                &caches,
                &mut vec![0u8; geo.cell_bytes().unwrap() as usize]
            )
            .unwrap(),
            "a non-bf16 conv GDN cache must skip capture, not reinterpret its bytes"
        );
        // A bf16 recurrent state (the pre-f32 carry) must never be widened
        // into an f32-labelled blob.
        let caches = caches_for(&cfg, &geo, true, DType::BFloat16);
        assert!(
            !encode_into(
                &cfg,
                &geo,
                &caches,
                &mut vec![0u8; geo.cell_bytes().unwrap() as usize]
            )
            .unwrap(),
            "a non-f32 recurrent GDN cache must skip capture"
        );
    }

    #[test]
    fn capture_skips_on_missing_slot() {
        let cfg = config();
        let geo = geo_of(&cfg);
        let mut caches = caches_for(&cfg, &geo, true, DType::Float32);
        if let Some(Qwen3_5LayerCache::Linear(arrays)) = caches.get_mut(2) {
            arrays.reset();
        }
        assert!(
            !encode_into(
                &cfg,
                &geo,
                &caches,
                &mut vec![0u8; geo.cell_bytes().unwrap() as usize]
            )
            .unwrap()
        );
    }

    #[test]
    fn decode_refuses_short_payloads() {
        let cfg = config();
        let geo = geo_of(&cfg);
        let mut cell = vec![0u8; geo.cell_bytes().unwrap() as usize];
        assert!(
            encode_into(
                &cfg,
                &geo,
                &caches_for(&cfg, &geo, true, DType::Float32),
                &mut cell,
            )
            .unwrap()
        );
        assert!(
            decode_caches(&cfg, &geo, &cell[..cell.len() - 1])
                .unwrap()
                .is_none()
        );
        assert!(
            !encode_into(
                &cfg,
                &geo,
                &caches_for(&cfg, &geo, true, DType::Float32),
                &mut cell[1..],
            )
            .unwrap()
        );
    }

    #[test]
    fn fingerprint_component_separates_geometry_and_dtype() {
        let cfg = config();
        let base = geo_of(&cfg).fingerprint_component();

        let mut wider = cfg.clone();
        wider.linear_value_head_dim = 8;
        assert_ne!(geo_of(&wider).fingerprint_component(), base);

        assert_ne!(
            geometry(&cfg, DType::Float32)
                .unwrap()
                .fingerprint_component(),
            base
        );
    }

    /// GDN geometry of `Qwen3.6-27B` verbatim from its `config.json`
    /// (`~/.mlx-node/models/qwen3.6-27b`). Only the fields the sidecar sizes
    /// itself from are real; the rest are placeholders.
    fn qwen3_6_27b_config() -> Qwen3_5Config {
        Qwen3_5Config {
            num_layers: 64,
            full_attention_interval: 4,
            linear_conv_kernel_dim: 4,
            linear_num_key_heads: 16,
            linear_key_head_dim: 128,
            linear_num_value_heads: 48,
            linear_value_head_dim: 128,
            ..config()
        }
    }

    /// Bytes one resident GDN checkpoint costs, sized by the same code that
    /// sizes the on-disk sidecar. `GDN_PREFIX_CHECKPOINT_LIMIT` and the
    /// checkpoint ladder are both bounded against this number, so it is pinned
    /// here rather than quoted from a comment.
    #[test]
    fn one_gdn_checkpoint_of_the_27b_costs_a_known_number_of_bytes() {
        let geo = geometry(&qwen3_6_27b_config(), DType::BFloat16).expect("geometry");
        assert_eq!(geo.gdn_layers, 48);
        // conv `[1, 3, 10240]` bf16 + recurrent `[1, 48, 128, 128]` f32.
        assert_eq!(geo.conv_elements(), Some(30_720));
        assert_eq!(geo.recurrent_elements(), Some(786_432));
        assert_eq!(geo.conv_bytes(), Some(61_440));
        assert_eq!(geo.bytes_per_tensor(), Some(61_440 + 3_145_728));

        assert_eq!(geo.cell_bytes(), Some(153_944_064));
        assert_eq!(geo.namespace_gdn(), [48, 3, 10240, 48, 128, 128]);
    }

    /// Checks the shape calculation above against what the MLX allocator actually
    /// reserves. Ignored by default: needs a Metal device and allocates on the GPU.
    #[test]
    #[ignore = "allocates ~147 MiB of Metal buffers; run with --ignored"]
    fn a_27b_gdn_checkpoint_allocates_the_bytes_its_layout_claims() {
        use mlx_core::array::{DType, MxArray, get_active_memory};

        let geo = geometry(&qwen3_6_27b_config(), DType::BFloat16).expect("geometry");
        let claimed = geo.cell_bytes().expect("cell bytes") as usize;

        // Warm the allocator so the delta measures the checkpoint only.
        let warmup = MxArray::zeros(&[1024], Some(DType::BFloat16)).expect("warmup");
        warmup.eval();
        drop(warmup);
        let before = get_active_memory();

        let mut checkpoint = Vec::new();
        for _ in 0..geo.gdn_layers {
            let conv = MxArray::zeros(
                &[1, i64::from(geo.conv_rows), i64::from(geo.conv_dim)],
                Some(DType::BFloat16),
            )
            .expect("conv state");
            let recurrent = MxArray::zeros(
                &[
                    1,
                    i64::from(geo.num_v_heads),
                    i64::from(geo.v_head_dim),
                    i64::from(geo.k_head_dim),
                ],
                Some(RECURRENT_DTYPE),
            )
            .expect("recurrent state");
            conv.eval();
            recurrent.eval();
            checkpoint.push((conv, recurrent));
        }
        let resident = get_active_memory() - before;
        drop(checkpoint);

        // The allocator rounds up, so it may reserve more than the shapes ask
        // for, but never less.
        assert!(
            resident >= claimed as f64,
            "resident {resident} < claimed {claimed}"
        );
        assert!(
            resident < claimed as f64 * 1.25,
            "resident {resident} is more than 25% above claimed {claimed}"
        );
        println!(
            "one 27B GDN checkpoint: claimed {claimed} B, resident {resident} B ({:.2} MiB)",
            resident / 1024.0 / 1024.0
        );
    }
}
