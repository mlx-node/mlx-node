use std::collections::HashMap;

use mlx_core::array::MxArray;
use mlx_core::vision::qwen::encoder::{QwenVisionConfig, QwenVisionEncoder};
use mlx_core::vision::qwen::weights::{collapse_patch_embed_conv3d, load_vision_weights};

#[test]
fn collapse_patch_embed_conv3d_sums_temporal_slices() {
    // Synthetic Conv3d weight [out=2, kD=2, kH=2, kW=2, in=3] with distinct
    // values per temporal slice. The collapse must SUM over the temporal
    // axis (slice0 + slice1), not drop slice1.
    let out_c = 2i64;
    let kd = 2i64;
    let kh = 2i64;
    let kw = 2i64;
    let in_c = 3i64;
    let n = (out_c * kd * kh * kw * in_c) as usize;
    let data: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 3.0).collect();
    let pe_weight = MxArray::from_float32(&data, &[out_c, kd, kh, kw, in_c]).unwrap();

    let collapsed = collapse_patch_embed_conv3d(&pe_weight).unwrap();
    collapsed.eval();
    let shape: Vec<i64> = collapsed.shape().unwrap().as_ref().to_vec();
    assert_eq!(shape, vec![out_c, kh, kw, in_c]);

    // Expected = slice[:,0,:,:,:] + slice[:,1,:,:,:].
    let slice0 = pe_weight
        .slice(&[0, 0, 0, 0, 0], &[out_c, 1, kh, kw, in_c])
        .unwrap()
        .squeeze(Some(&[1]))
        .unwrap();
    let slice1 = pe_weight
        .slice(&[0, 1, 0, 0, 0], &[out_c, 2, kh, kw, in_c])
        .unwrap()
        .squeeze(Some(&[1]))
        .unwrap();
    let expected = slice0.add(&slice1).unwrap();
    expected.eval();

    let got: Vec<f32> = collapsed.to_float32().unwrap().to_vec();
    let exp: Vec<f32> = expected.to_float32().unwrap().to_vec();
    assert_eq!(got.len(), exp.len());
    for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
        assert!(
            (g - e).abs() < 1e-5,
            "element {i}: collapsed {g} != slice0+slice1 {e}"
        );
    }
}

#[test]
fn collapse_patch_embed_conv3d_handles_pytorch_ncdhw_layout() {
    // PyTorch HuggingFace Conv3d layout: [out=2, in=3, kD=2, kH=2, kW=2].
    let out_c = 2i64;
    let in_c = 3i64;
    let kd = 2i64;
    let kh = 2i64;
    let kw = 2i64;
    let n = (out_c * in_c * kd * kh * kw) as usize;
    let data: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 2.0).collect();
    let hf_weight = MxArray::from_float32(&data, &[out_c, in_c, kd, kh, kw]).unwrap();

    let collapsed = collapse_patch_embed_conv3d(&hf_weight).unwrap();
    collapsed.eval();
    let shape: Vec<i64> = collapsed.shape().unwrap().as_ref().to_vec();
    assert_eq!(shape, vec![out_c, kh, kw, in_c]);

    let expected = hf_weight
        .transpose(Some(&[0, 2, 3, 4, 1]))
        .unwrap()
        .sum(Some(&[1]), None)
        .unwrap();
    expected.eval();
    let got: Vec<f32> = collapsed.to_float32().unwrap().to_vec();
    let exp: Vec<f32> = expected.to_float32().unwrap().to_vec();
    assert_eq!(got.len(), exp.len());
    for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
        assert!((g - e).abs() < 1e-5, "element {i}: {g} != {e}");
    }
}

#[test]
fn load_vision_weights_merges_split_gguf_nchw_patch_embed() {
    let config = QwenVisionConfig {
        hidden_size: 4,
        intermediate_size: 8,
        num_heads: 1,
        num_layers: 0,
        patch_size: 2,
        spatial_merge_size: 1,
        image_size: 2,
        out_hidden_size: 4,
    };
    let w0_data: Vec<f32> = (0..(4 * 3 * 2 * 2)).map(|i| i as f32).collect();
    let w1_data: Vec<f32> = (0..(4 * 3 * 2 * 2))
        .map(|i| (i as f32) * 0.5 + 1.0)
        .collect();
    let w0 = MxArray::from_float32(&w0_data, &[4, 3, 2, 2]).unwrap();
    let w1 = MxArray::from_float32(&w1_data, &[4, 3, 2, 2]).unwrap();

    let array = |shape: &[i64]| {
        let len = shape.iter().map(|dim| *dim as usize).product();
        MxArray::from_float32(&vec![0.0; len], shape).expect("construct tiny vision weight")
    };
    let mut params = HashMap::new();
    params.insert("patch_embed.proj.weight".to_string(), w0.clone());
    params.insert("patch_embed.proj.weight.1".to_string(), w1.clone());
    params.insert("merger.norm.weight".to_string(), array(&[4]));
    params.insert("merger.norm.bias".to_string(), array(&[4]));
    params.insert("merger.linear_fc1.weight".to_string(), array(&[4, 4]));
    params.insert("merger.linear_fc1.bias".to_string(), array(&[4]));
    params.insert("merger.linear_fc2.weight".to_string(), array(&[4, 4]));
    params.insert("merger.linear_fc2.bias".to_string(), array(&[4]));

    let mut encoder = QwenVisionEncoder::new(config.clone()).unwrap();
    load_vision_weights(&mut encoder, &params, &config).unwrap();

    let loaded = encoder
        .get_parameters()
        .remove("visual.patch_embed.proj.weight")
        .expect("loaded patch_embed weight");
    loaded.eval();
    assert_eq!(loaded.shape().unwrap().as_ref(), &[4, 2, 2, 3]);

    let expected = w0.add(&w1).unwrap().transpose(Some(&[0, 2, 3, 1])).unwrap();
    expected.eval();
    assert_eq!(
        loaded.to_float32().unwrap().to_vec(),
        expected.to_float32().unwrap().to_vec()
    );
}

#[test]
fn vision_patch_embed_anchor_is_required_and_accepts_4d_or_5d() {
    let config = QwenVisionConfig {
        hidden_size: 4,
        intermediate_size: 8,
        num_heads: 1,
        num_layers: 0,
        patch_size: 1,
        spatial_merge_size: 1,
        image_size: 1,
        out_hidden_size: 4,
    };
    let mut missing_encoder =
        QwenVisionEncoder::new(config.clone()).expect("construct tiny vision encoder");
    let err = load_vision_weights(&mut missing_encoder, &HashMap::new(), &config)
        .expect_err("a partial vision tower must not retain the zero patch projection");
    assert_eq!(
        err.reason, "Missing vision weight: patch_embed.proj.weight",
        "the required anchor uses the normalized vision key"
    );

    let array = |shape: &[i64]| {
        let len = shape.iter().map(|dim| *dim as usize).product();
        MxArray::from_float32(&vec![0.0; len], shape).expect("construct tiny vision weight")
    };
    let patch_shapes: [&[i64]; 2] = [&[4, 1, 1, 3], &[4, 2, 1, 1, 3]];
    for patch_shape in patch_shapes {
        let mut params = HashMap::new();
        params.insert("patch_embed.proj.weight".to_string(), array(patch_shape));
        params.insert("merger.norm.weight".to_string(), array(&[4]));
        params.insert("merger.norm.bias".to_string(), array(&[4]));
        params.insert("merger.linear_fc1.weight".to_string(), array(&[4, 4]));
        params.insert("merger.linear_fc1.bias".to_string(), array(&[4]));
        params.insert("merger.linear_fc2.weight".to_string(), array(&[4, 4]));
        params.insert("merger.linear_fc2.bias".to_string(), array(&[4]));

        let mut encoder =
            QwenVisionEncoder::new(config.clone()).expect("construct tiny vision encoder");
        load_vision_weights(&mut encoder, &params, &config)
            .unwrap_or_else(|err| panic!("{patch_shape:?} patch anchor must load: {err}"));
    }
}
