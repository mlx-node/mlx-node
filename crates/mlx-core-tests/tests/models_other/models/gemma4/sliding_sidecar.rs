mod tests {
    use mlx_core::array::MxArray;
    use mlx_core::models::gemma4::config::Gemma4Config;
    use mlx_core::models::gemma4::sliding_sidecar::*;
    use mlx_core::transformer::rotating_kv_cache::RotatingKVCacheSnapshot;
    use mlx_paged_attn::ColdGroup;

    /// 6 layers: sliding at 0,1,3,4 and global at 2,5, with the last layer
    /// KV-shared — so index 5 is an alias and the PHYSICAL sliding set is
    /// {0,1,3,4}.
    fn config() -> Gemma4Config {
        let mut cfg = Gemma4Config {
            num_hidden_layers: 6,
            sliding_window: 32,
            num_key_value_heads: 2,
            head_dim: 4,
            ..Default::default()
        };
        cfg.layer_types = vec![
            "sliding_attention".to_string(),
            "sliding_attention".to_string(),
            "full_attention".to_string(),
            "sliding_attention".to_string(),
            "sliding_attention".to_string(),
            "full_attention".to_string(),
        ];
        cfg
    }

    fn geo_of(cfg: &Gemma4Config) -> SlidingSidecarGeometry {
        geometry(cfg).expect("geometry")
    }

    /// Same layer split, but a realistic 1024-token window — the size that
    /// makes typical chat prompts SUB-window, which is the case the sidecar
    /// has to cover.
    fn wide_config() -> Gemma4Config {
        Gemma4Config {
            sliding_window: 1024,
            ..config()
        }
    }

    #[test]
    fn physical_sliding_layers_excludes_global_and_shared_aliases() {
        let mut cfg = config();
        assert_eq!(physical_sliding_layers(&cfg), vec![0, 1, 3, 4]);

        // Two KV-shared trailing layers: index 4 becomes an alias even though
        // `layer_types` still calls it sliding. Counting it would shift every
        // later layer's tensors and restore garbage rather than fail.
        cfg.num_kv_shared_layers = Some(2);
        assert_eq!(physical_sliding_layers(&cfg), vec![0, 1, 3]);
        assert_eq!(geo_of(&cfg).physical_layers, 3);
    }

    #[test]
    fn all_global_config_installs_no_policy() {
        let mut cfg = config();
        cfg.layer_types = vec!["full_attention".to_string(); 6];
        assert!(geometry(&cfg).is_none());
        assert!(policy(&cfg).is_none());
    }

    #[test]
    fn layout_is_boundary_invariant_except_the_boundary() {
        let cfg = config();
        let geo = geo_of(&cfg);
        let a = layout_at(&geo, 32);
        let b = layout_at(&geo, 64);
        assert_eq!(a.boundary_tokens, 32);
        assert_eq!(b.boundary_tokens, 64);
        assert_eq!(a.dims, b.dims);
        assert_eq!(a.bytes_per_tensor, b.bytes_per_tensor);
        assert_eq!(a.num_layers, 4);
        assert_eq!(a.tensors_per_layer, 2);
        assert_eq!(a.dims, vec![1, 2, 32, 4]);
        assert_eq!(a.bytes_per_tensor, 2 * 32 * 4 * 2);

        // And the policy stamps exactly that.
        let policy = policy(&cfg).expect("policy");
        assert_eq!(policy.group(), ColdGroup::SlidingWindow);
        assert_eq!(policy.expected_at(32), a);
        assert_eq!(policy.expected_at(64), b);
    }

    /// Build a materialized snapshot vector for `boundary`, filling the
    /// physical sliding slots with distinct bf16 patterns so a mis-ordered
    /// round trip is visible rather than plausible.
    ///
    /// The row count is `min(boundary, window)` — exactly what a live
    /// `RotatingKVCache` holds at that offset (`expected_cached_tokens`), so a
    /// sub-window boundary produces a genuine PRE-WRAP snapshot rather than a
    /// padded full-window one.
    fn snapshots_for(
        cfg: &Gemma4Config,
        geo: &SlidingSidecarGeometry,
        boundary: u32,
        dtype_is_bf16: bool,
    ) -> Vec<Option<RotatingKVCacheSnapshot>> {
        let cached = boundary.min(geo.window);
        let elements = (geo.kv_heads as usize) * (cached as usize) * (geo.head_dim as usize);
        let shape = [
            1i64,
            geo.kv_heads as i64,
            cached as i64,
            geo.head_dim as i64,
        ];
        let mut out: Vec<Option<RotatingKVCacheSnapshot>> =
            (0..cfg.num_hidden_layers as usize).map(|_| None).collect();
        for (ordinal, &layer) in physical_sliding_layers(cfg).iter().enumerate() {
            let make = |tag: u16| -> MxArray {
                let raw: Vec<u16> = (0..elements)
                    .map(|i| (i as u16).wrapping_mul(31).wrapping_add(tag))
                    .collect();
                if dtype_is_bf16 {
                    MxArray::from_bfloat16(&raw, &shape).unwrap()
                } else {
                    MxArray::from_float16(&raw, &shape).unwrap()
                }
            };
            out[layer] = Some(RotatingKVCacheSnapshot {
                keys: make(ordinal as u16 * 2),
                values: make(ordinal as u16 * 2 + 1),
                offset: boundary as i32,
                max_size: geo.window as i32,
                keep: 0,
                cached_tokens: cached as i32,
            });
        }
        out
    }

    #[test]
    fn payload_round_trips_layer_major_and_bit_exact() {
        let cfg = config();
        let geo = geo_of(&cfg);
        let boundary = geo.window; // smallest representable boundary
        let snapshots = snapshots_for(&cfg, &geo, boundary, true);

        let tensors = encode_tensors(&cfg, &geo, &snapshots, boundary)
            .unwrap()
            .expect("bf16 snapshots must encode");
        let layout = layout_at(&geo, boundary);
        assert_eq!(tensors.len(), layout.tensor_count().unwrap());
        assert!(tensors.iter().all(|t| t.len() == layout.bytes_per_tensor));

        let decoded = decode_snapshots(&cfg, &geo, &tensors, boundary)
            .unwrap()
            .expect("payload must decode");
        assert_eq!(decoded.len(), snapshots.len());
        for (layer, (before, after)) in snapshots.iter().zip(decoded.iter()).enumerate() {
            match (before, after) {
                (None, None) => {}
                (Some(before), Some(after)) => {
                    assert_eq!(after.offset, boundary as i32);
                    assert_eq!(after.max_size, geo.window as i32);
                    assert_eq!(after.keep, 0);
                    assert_eq!(after.cached_tokens, geo.window as i32);
                    // Bit-exact, not approximately equal: the whole point of
                    // the u16 path is that no f32 round trip happens.
                    assert_eq!(
                        before.keys.to_uint16_native().unwrap(),
                        after.keys.to_uint16_native().unwrap(),
                        "keys diverged on layer {layer}"
                    );
                    assert_eq!(
                        before.values.to_uint16_native().unwrap(),
                        after.values.to_uint16_native().unwrap(),
                        "values diverged on layer {layer}"
                    );
                }
                _ => panic!("layer {layer} slot occupancy changed across the round trip"),
            }
        }
    }

    #[test]
    fn capture_skips_rather_than_mislabels_non_bf16_state() {
        let cfg = config();
        let geo = geo_of(&cfg);
        let boundary = geo.window;
        // f16 has the same byte width as bf16, so a length check alone would
        // let it through and the label would lie about the element type.
        let snapshots = snapshots_for(&cfg, &geo, boundary, false);
        assert!(
            encode_tensors(&cfg, &geo, &snapshots, boundary)
                .unwrap()
                .is_none(),
            "a non-bf16 sliding cache must skip capture, not reinterpret its bytes"
        );
    }

    #[test]
    fn capture_skips_on_offset_mismatch_or_missing_physical_layer() {
        let cfg = config();
        let geo = geo_of(&cfg);
        let boundary = geo.window;

        // Snapshot offsets describing a DIFFERENT boundary than the one the
        // layout would be stamped with.
        let stale = snapshots_for(&cfg, &geo, boundary, true);
        assert!(
            encode_tensors(&cfg, &geo, &stale, boundary * 2)
                .unwrap()
                .is_none()
        );

        // A physical sliding layer with no snapshot at all.
        let mut holed = snapshots_for(&cfg, &geo, boundary, true);
        holed[3] = None;
        assert!(
            encode_tensors(&cfg, &geo, &holed, boundary)
                .unwrap()
                .is_none()
        );
    }

    /// Decode is length-pinned, so a payload that does not match the byte
    /// length THIS boundary implies is a miss rather than a reshape.
    ///
    /// This was `decode_refuses_short_payloads_and_sub_window_boundaries`. The
    /// truncated / clipped cases are unchanged; the last case flipped meaning
    /// but not expectation: a sub-window boundary is now representable, yet a
    /// payload holding a FULL window of rows still cannot be read at one,
    /// because `min(b, window)` rows is fewer bytes than it carries.
    #[test]
    fn decode_refuses_payloads_that_do_not_match_the_boundary_length() {
        let cfg = config();
        let geo = geo_of(&cfg);
        let boundary = geo.window;
        let tensors = encode_tensors(
            &cfg,
            &geo,
            &snapshots_for(&cfg, &geo, boundary, true),
            boundary,
        )
        .unwrap()
        .unwrap();

        // One tensor short of the layout's count.
        let mut truncated = tensors.clone();
        truncated.pop();
        assert!(
            decode_snapshots(&cfg, &geo, &truncated, boundary)
                .unwrap()
                .is_none()
        );

        // One tensor short of the layout's byte length.
        let mut clipped = tensors.clone();
        clipped[0].pop();
        assert!(
            decode_snapshots(&cfg, &geo, &clipped, boundary)
                .unwrap()
                .is_none()
        );

        // A full-window payload read at a HALF-window boundary: that boundary
        // is representable now, but it expects half the bytes.
        assert_eq!(
            layout_at(&geo, boundary - 16).bytes_per_tensor * 2,
            layout_at(&geo, boundary).bytes_per_tensor
        );
        assert!(
            decode_snapshots(&cfg, &geo, &tensors, boundary - 16)
                .unwrap()
                .is_none()
        );

        // Boundary 0 is the policy template, never a candidate.
        assert!(decode_snapshots(&cfg, &geo, &tensors, 0).unwrap().is_none());
    }

    #[test]
    fn fingerprint_component_separates_window_and_layer_split() {
        let cfg = config();
        let base = geo_of(&cfg).fingerprint_component();

        let mut wider = cfg.clone();
        wider.sliding_window = 64;
        assert_ne!(geo_of(&wider).fingerprint_component(), base);

        // Same full-attention pool (2 global layers), different sliding split:
        // the POOL geometry is identical, so only this component separates them.
        let mut resplit = cfg.clone();
        resplit.layer_types = vec![
            "sliding_attention".to_string(),
            "full_attention".to_string(),
            "sliding_attention".to_string(),
            "sliding_attention".to_string(),
            "full_attention".to_string(),
            "sliding_attention".to_string(),
        ];
        assert_eq!(
            physical_sliding_layers(&resplit).len(),
            physical_sliding_layers(&cfg).len(),
            "this fixture keeps the layer COUNT equal on purpose"
        );
        // Counts agree, so the component agrees — the differing ORDER is
        // carried by the serialized config blob the fingerprint also folds in.
        assert_eq!(geo_of(&resplit).fingerprint_component(), base);

        let mut heads = cfg.clone();
        heads.num_key_value_heads = 4;
        assert_ne!(geo_of(&heads).fingerprint_component(), base);
    }

    // ---------------------------------------------------------------------
    // Sub-window boundaries. A rotating cache holds `min(offset, window)`
    // tokens, and `RotatingKVCache::restore_snapshot` derives `idx` from
    // exactly that (`expected_cached_tokens`), so a 512-row payload at offset
    // 512 with `max_size` 1024 is a first-class PRE-WRAP state — not a
    // truncation and not a pad. Typical chat prompts are shorter than one
    // window, so refusing them made the whole sidecar inert.
    // ---------------------------------------------------------------------

    #[test]
    fn layout_token_axis_scales_with_a_sub_window_boundary() {
        let geo = geo_of(&wide_config());
        let half = layout_at(&geo, 512);
        let full = layout_at(&geo, 1024);

        assert_eq!(half.dims[2], 512, "the token axis must follow the boundary");
        assert_eq!(full.dims[2], 1024);
        assert_eq!(
            half.bytes_per_tensor * 2,
            full.bytes_per_tensor,
            "half the tokens is exactly half the payload"
        );

        // Only the token axis moves; everything else is still geometry.
        assert_eq!(half.group, full.group);
        assert_eq!(half.num_layers, full.num_layers);
        assert_eq!(half.tensors_per_layer, full.tensors_per_layer);
        assert_eq!(half.dtype, full.dtype);
        assert_eq!(
            [half.dims[0], half.dims[1], half.dims[3]],
            [full.dims[0], full.dims[1], full.dims[3]]
        );

        // At and above the window the rule is the IDENTITY, which is what
        // keeps already-written sidecars loadable without a format bump.
        assert_eq!(layout_at(&geo, 4096).dims, full.dims);
        assert_eq!(
            layout_at(&geo, 4096).bytes_per_tensor,
            full.bytes_per_tensor
        );
    }

    #[test]
    fn payload_round_trips_at_a_sub_window_boundary() {
        let cfg = wide_config();
        let geo = geo_of(&cfg);
        let boundary = geo.window / 2; // 512: a pre-wrap cache, half full
        let snapshots = snapshots_for(&cfg, &geo, boundary, true);

        let tensors = encode_tensors(&cfg, &geo, &snapshots, boundary)
            .unwrap()
            .expect("a sub-window pre-wrap state must encode");
        let layout = layout_at(&geo, boundary);
        assert_eq!(tensors.len(), layout.tensor_count().unwrap());
        assert!(tensors.iter().all(|t| t.len() == layout.bytes_per_tensor));

        let decoded = decode_snapshots(&cfg, &geo, &tensors, boundary)
            .unwrap()
            .expect("a sub-window payload must decode");
        assert_eq!(decoded.len(), snapshots.len());
        let mut restored = 0usize;
        for (layer, (before, after)) in snapshots.iter().zip(decoded.iter()).enumerate() {
            match (before, after) {
                (None, None) => {}
                (Some(before), Some(after)) => {
                    restored += 1;
                    // The trio `restore_snapshot` cross-checks:
                    // `cached_tokens == min(offset, max_size)`.
                    assert_eq!(after.cached_tokens, 512);
                    assert_eq!(after.offset, 512);
                    assert_eq!(after.max_size, 1024);
                    assert_eq!(after.keep, 0);
                    assert_eq!(after.keys.shape().unwrap().as_ref(), &[1, 2, 512, 4]);
                    assert_eq!(
                        before.keys.to_uint16_native().unwrap(),
                        after.keys.to_uint16_native().unwrap(),
                        "keys diverged on layer {layer}"
                    );
                    assert_eq!(
                        before.values.to_uint16_native().unwrap(),
                        after.values.to_uint16_native().unwrap(),
                        "values diverged on layer {layer}"
                    );
                }
                _ => panic!("layer {layer} slot occupancy changed across the round trip"),
            }
        }
        assert_eq!(restored, geo.physical_layers as usize);
    }

    /// The bytes the PRE-CHANGE encoder produced, recomputed from the
    /// snapshots by the old rule: layer-major, `keys` then `values`, every
    /// tensor a full `kv_heads * window * head_dim` run of little-endian
    /// `to_uint16_native` words.
    fn legacy_full_window_bytes(
        cfg: &Gemma4Config,
        geo: &SlidingSidecarGeometry,
        snapshots: &[Option<RotatingKVCacheSnapshot>],
    ) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        for &layer in physical_sliding_layers(cfg).iter() {
            let snapshot = snapshots[layer].as_ref().expect("physical layer snapshot");
            for array in [&snapshot.keys, &snapshot.values] {
                let raw = array.to_uint16_native().unwrap();
                assert_eq!(
                    raw.len(),
                    (geo.kv_heads as usize) * (geo.window as usize) * (geo.head_dim as usize),
                    "this fixture must be a FULL-window payload"
                );
                out.push(raw.iter().flat_map(|v| v.to_le_bytes()).collect());
            }
        }
        out
    }

    /// NO SILENT FORMAT DRIFT for objects already on disk.
    ///
    /// Boundary-scaling is `min(b, window)`, which at and above the window is
    /// the IDENTITY. So at `b == window` and `b == 2 * window` the encoder must
    /// emit byte-for-byte what it emitted before the token axis could move, and
    /// the layout must still be the frozen full-window one — that is what lets
    /// a gemma4 sidecar written by an older process still compare equal under
    /// `load_sidecar` with no fingerprint or on-disk format bump.
    #[test]
    fn encoding_at_and_above_the_window_is_byte_identical_to_the_legacy_format() {
        let cfg = config();
        let geo = geo_of(&cfg);
        let full_bytes = (geo.kv_heads as usize)
            * (geo.window as usize)
            * (geo.head_dim as usize)
            * std::mem::size_of::<u16>();

        for boundary in [geo.window, geo.window * 2] {
            let snapshots = snapshots_for(&cfg, &geo, boundary, true);
            // `min(b, window) == window` here, so the fixture is full-window
            // and the legacy expectation is well defined.
            let expected = legacy_full_window_bytes(&cfg, &geo, &snapshots);

            let tensors = encode_tensors(&cfg, &geo, &snapshots, boundary)
                .unwrap()
                .expect("a full-window state must still encode");
            assert_eq!(
                tensors, expected,
                "encoded bytes drifted from the pre-change format at boundary {boundary}"
            );

            // And the layout the bytes are labelled with is unchanged too:
            // same dims, same byte length, only `boundary_tokens` varies.
            let layout = layout_at(&geo, boundary);
            assert_eq!(layout.boundary_tokens, boundary);
            assert_eq!(layout.dims, vec![1, geo.kv_heads, geo.window, geo.head_dim]);
            assert_eq!(layout.bytes_per_tensor, full_bytes);
            assert_eq!(layout.num_layers, geo.physical_layers);
            assert_eq!(layout.tensors_per_layer, TENSORS_PER_LAYER);
            assert_eq!(layout.dtype, SIDECAR_DTYPE);
            assert!(tensors.iter().all(|tensor| tensor.len() == full_bytes));

            // Round trip is still bit-exact through the unchanged bytes.
            let decoded = decode_snapshots(&cfg, &geo, &tensors, boundary)
                .unwrap()
                .expect("the legacy payload must decode");
            for (before, after) in snapshots.iter().zip(decoded.iter()) {
                if let (Some(before), Some(after)) = (before, after) {
                    assert_eq!(after.cached_tokens, geo.window as i32);
                    assert_eq!(
                        before.keys.to_uint16_native().unwrap(),
                        after.keys.to_uint16_native().unwrap()
                    );
                }
            }
        }
    }

    /// The read side and the write side must derive the SAME layout, because
    /// `load_sidecar` compares them for equality: `expected_at` (the policy's
    /// scaled axis) against `layout_at` (this module's own rule). A drift here
    /// would make capture write payloads no restore could ever match.
    #[test]
    fn policy_expected_at_matches_layout_at_on_every_candidate_boundary() {
        let cfg = wide_config();
        let geo = geo_of(&cfg);
        let policy = policy(&cfg).expect("policy");
        assert_eq!(policy.group(), ColdGroup::SlidingWindow);

        // 0 is included on purpose. It is not a candidate, but the two sides
        // used to mean OPPOSITE things by it — `payload_tokens` handed back a
        // full window while `expected_at` scaled to nothing — and only the
        // absence of a caller kept that from mattering.
        for boundary in [0u32, 16, 256, 512, 1008, 1024, 1040, 2048, 65536] {
            assert_eq!(
                policy.expected_at(boundary),
                layout_at(&geo, boundary),
                "capture and restore disagree at boundary {boundary}"
            );
        }
    }

    /// The policy template is the one layout that is deliberately NOT
    /// `layout_at` of its own label: full-window rows carrying the label 0.
    ///
    /// `new_boundary_scaled` clamps every scaled extent against the template's
    /// own, so building it from `layout_at(&geo, 0)` — zero rows — would peg
    /// the token axis at zero and scale every real boundary to an empty
    /// payload, turning the whole sidecar inert with no error anywhere.
    #[test]
    fn the_policy_template_carries_a_full_window_under_a_zero_label() {
        let cfg = wide_config();
        let geo = geo_of(&cfg);

        let template = template_layout(&geo);
        assert_eq!(template.boundary_tokens, 0);
        assert_eq!(template.dims, geo.dims(geo.window));
        assert_eq!(
            template.bytes_per_tensor,
            geo.bytes_per_tensor(geo.window).expect("window bytes")
        );

        assert_eq!(payload_tokens(&geo, 0), 0, "0 rows at the zero boundary");
        assert!(
            template.bytes_per_tensor > layout_at(&geo, 0).bytes_per_tensor,
            "the template must not be derivable by labelling it 0"
        );

        // The clamp the template feeds: a real boundary still scales to itself.
        let policy = policy(&cfg).expect("policy");
        assert_eq!(policy.expected_at(512).dims[2], 512);
    }
}
