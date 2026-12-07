use mlx_core::utils::foreign_weights::foreign_weights_test_hooks::{
    build_batch_norm2d_map, build_conv2d_map, build_uvdoc_batch_norm2d_map, build_uvdoc_conv2d_map,
    build_uvdoc_prelu_map, bytes_to_mxarray, normalize_numpy_dtype, normalize_uvdoc_pytorch_key,
    paddle_dtype_to_str, parse_tensor_desc, read_varint, remap_bn_key, remap_conv_key,
    remap_fc_key, remap_uvdoc_bn_key, remap_uvdoc_conv_key, remap_uvdoc_prelu_key,
    storage_class_to_dtype, strip_deepcopy_suffix,
};

#[test]
fn test_normalize_numpy_dtype() {
    assert_eq!(normalize_numpy_dtype("<f4"), "f32");
    assert_eq!(normalize_numpy_dtype("float32"), "f32");
    assert_eq!(normalize_numpy_dtype("<f2"), "f16");
    assert_eq!(normalize_numpy_dtype("<i4"), "i32");
    assert_eq!(normalize_numpy_dtype("<i8"), "i64");
}

#[test]
fn test_storage_class_to_dtype() {
    assert_eq!(storage_class_to_dtype("FloatStorage"), Some("f32"));
    assert_eq!(storage_class_to_dtype("HalfStorage"), Some("f16"));
    assert_eq!(storage_class_to_dtype("BFloat16Storage"), Some("bf16"));
    assert_eq!(storage_class_to_dtype("LongStorage"), Some("i64"));
    assert_eq!(storage_class_to_dtype("Unknown"), None);
}

#[test]
fn test_bytes_to_mxarray_f32() {
    let data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let arr = bytes_to_mxarray(&data, &[2, 2], "f32", "test").unwrap();
    arr.eval();
    let result = arr.to_float32().unwrap();
    assert_eq!(&result[..], &[1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn test_bytes_to_mxarray_i32() {
    let data: Vec<u8> = [10i32, 20, 30]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    let arr = bytes_to_mxarray(&data, &[3], "i32", "test").unwrap();
    arr.eval();
    let result = arr.to_int32().unwrap();
    assert_eq!(&result[..], &[10, 20, 30]);
}

// ===================================================================
// .pdiparams format tests
// ===================================================================

#[test]
fn test_read_varint() {
    // Single byte: 0x05 = 5
    let data = [0x05];
    let mut offset = 0;
    assert_eq!(read_varint(&data, &mut offset), 5);
    assert_eq!(offset, 1);

    // Multi-byte: 150 = 0x96 0x01
    let data = [0x96, 0x01];
    let mut offset = 0;
    assert_eq!(read_varint(&data, &mut offset), 150);
    assert_eq!(offset, 2);

    // Larger: 300 = 0xAC 0x02
    let data = [0xAC, 0x02];
    let mut offset = 0;
    assert_eq!(read_varint(&data, &mut offset), 300);
    assert_eq!(offset, 2);
}

#[test]
fn test_parse_tensor_desc() {
    // Build a minimal protobuf: field 1 = 5 (FP32), field 2 = [3, 4]
    // field 1: tag = (1 << 3) | 0 = 0x08, value = 5
    // field 2: tag = (2 << 3) | 0 = 0x10, value = 3
    // field 2: tag = 0x10, value = 4
    let proto = [0x08, 0x05, 0x10, 0x03, 0x10, 0x04];
    let (dtype, dims) = parse_tensor_desc(&proto).unwrap();
    assert_eq!(dtype, 5); // FP32
    assert_eq!(dims, vec![3, 4]);
}

#[test]
fn test_parse_tensor_desc_packed() {
    // Build protobuf with packed repeated field 2
    // field 1: tag=0x08, value=5 (FP32)
    // field 2 packed: tag = (2 << 3) | 2 = 0x12, len=2, values=[3, 4]
    let proto = [0x08, 0x05, 0x12, 0x02, 0x03, 0x04];
    let (dtype, dims) = parse_tensor_desc(&proto).unwrap();
    assert_eq!(dtype, 5);
    assert_eq!(dims, vec![3, 4]);
}

#[test]
fn test_paddle_dtype_to_str() {
    assert_eq!(paddle_dtype_to_str(2), "i32");
    assert_eq!(paddle_dtype_to_str(3), "i64");
    assert_eq!(paddle_dtype_to_str(4), "f16");
    assert_eq!(paddle_dtype_to_str(5), "f32");
    assert_eq!(paddle_dtype_to_str(6), "f64");
    assert_eq!(paddle_dtype_to_str(99), "f32"); // unknown defaults to f32
}

#[test]
fn test_strip_deepcopy_suffix() {
    assert_eq!(
        strip_deepcopy_suffix("conv2d_0.w_0_deepcopy_0"),
        "conv2d_0.w_0"
    );
    assert_eq!(
        strip_deepcopy_suffix("batch_norm2d_3.w_1_deepcopy_42"),
        "batch_norm2d_3.w_1"
    );
    assert_eq!(strip_deepcopy_suffix("conv2d_0.w_0"), "conv2d_0.w_0");
}

#[test]
fn test_remap_conv_key() {
    let map = build_conv2d_map();

    // Stem
    assert_eq!(
        remap_conv_key("conv2d_0.w_0", &map).unwrap(),
        "backbone.conv1.conv.weight"
    );
    // blocks2[0] depthwise (unified numbering)
    assert_eq!(
        remap_conv_key("conv2d_1.w_0", &map).unwrap(),
        "backbone.blocks2.0.dw_conv.conv.weight"
    );
    // blocks2[0] pointwise
    assert_eq!(
        remap_conv_key("conv2d_2.w_0", &map).unwrap(),
        "backbone.blocks2.0.pw_conv.conv.weight"
    );
    // blocks6[0] SE conv1 (with bias)
    assert_eq!(
        remap_conv_key("conv2d_24.w_0", &map).unwrap(),
        "backbone.blocks6.0.se.conv1.weight"
    );
    assert_eq!(
        remap_conv_key("conv2d_24.b_0", &map).unwrap(),
        "backbone.blocks6.0.se.conv1.bias"
    );
    // last_conv
    assert_eq!(
        remap_conv_key("conv2d_31.w_0", &map).unwrap(),
        "backbone.last_conv.conv.weight"
    );
}

#[test]
fn test_remap_bn_key() {
    let map = build_batch_norm2d_map();

    assert_eq!(
        remap_bn_key("batch_norm2d_0.w_0", &map).unwrap(),
        "backbone.conv1.bn.weight"
    );
    assert_eq!(
        remap_bn_key("batch_norm2d_0.w_1", &map).unwrap(),
        "backbone.conv1.bn.running_mean"
    );
    assert_eq!(
        remap_bn_key("batch_norm2d_0.w_2", &map).unwrap(),
        "backbone.conv1.bn.running_var"
    );
    assert_eq!(
        remap_bn_key("batch_norm2d_1.b_0", &map).unwrap(),
        "backbone.blocks2.0.dw_conv.bn.bias"
    );
    assert_eq!(
        remap_bn_key("batch_norm2d_26.w_0", &map).unwrap(),
        "backbone.blocks6.1.pw_conv.bn.weight"
    );
}

#[test]
fn test_remap_fc_key() {
    assert_eq!(remap_fc_key("fc_0.w_0").unwrap(), "head.weight");
    assert_eq!(remap_fc_key("fc_0.b_0").unwrap(), "head.bias");
    assert_eq!(remap_fc_key("linear_0.w_0").unwrap(), "head.weight");
    assert_eq!(remap_fc_key("linear_0.b_0").unwrap(), "head.bias");
}

#[test]
fn test_mapping_table_sizes() {
    // PP-LCNet x1.0 inference format has exactly:
    // 32 conv2d layers (1 stem + 13 dw + 13 pw + 4 SE + 1 last_conv)
    assert_eq!(build_conv2d_map().len(), 32);
    // 27 batch_norm2d layers (1 stem + 2*13 blocks)
    assert_eq!(build_batch_norm2d_map().len(), 27);
}

// ===================================================================
// UVDoc mapping tests
// ===================================================================

#[test]
fn test_uvdoc_mapping_table_sizes() {
    // UVDoc has 47 conv2d, 45 batch_norm2d, 2 PReLU
    assert_eq!(build_uvdoc_conv2d_map().len(), 47);
    assert_eq!(build_uvdoc_batch_norm2d_map().len(), 45);
    assert_eq!(build_uvdoc_prelu_map().len(), 2);
}

#[test]
fn test_uvdoc_conv_mapping() {
    let map = build_uvdoc_conv2d_map();

    // Head
    assert_eq!(
        remap_uvdoc_conv_key("conv2d_0.w_0", &map).unwrap(),
        "resnet_head.0.weight"
    );
    assert_eq!(
        remap_uvdoc_conv_key("conv2d_1.w_0", &map).unwrap(),
        "resnet_head.3.weight"
    );
    // Layer 1 encoder
    assert_eq!(
        remap_uvdoc_conv_key("conv2d_2.w_0", &map).unwrap(),
        "resnet_down.layer1.0.conv1.0.weight"
    );
    assert_eq!(
        remap_uvdoc_conv_key("conv2d_2.b_0", &map).unwrap(),
        "resnet_down.layer1.0.conv1.0.bias"
    );
    // Layer 2 downsample
    assert_eq!(
        remap_uvdoc_conv_key("conv2d_9.w_0", &map).unwrap(),
        "resnet_down.layer2.0.downsample.0.weight"
    );
    // Bridge (bridge_1 uses extra .0)
    assert_eq!(
        remap_uvdoc_conv_key("conv2d_30.w_0", &map).unwrap(),
        "bridge_1.0.0.0.weight"
    );
    // Bridge (bridge_4 direct)
    assert_eq!(
        remap_uvdoc_conv_key("conv2d_33.w_0", &map).unwrap(),
        "bridge_4.0.0.weight"
    );
    // Bridge concat
    assert_eq!(
        remap_uvdoc_conv_key("conv2d_42.w_0", &map).unwrap(),
        "bridge_concat.0.weight"
    );
    // Output head
    assert_eq!(
        remap_uvdoc_conv_key("conv2d_44.b_0", &map).unwrap(),
        "out_point_positions2D.3.bias"
    );
}

#[test]
fn test_uvdoc_bn_mapping() {
    let map = build_uvdoc_batch_norm2d_map();

    assert_eq!(
        remap_uvdoc_bn_key("batch_norm2d_0.w_0", &map).unwrap(),
        "resnet_head.1.weight"
    );
    assert_eq!(
        remap_uvdoc_bn_key("batch_norm2d_0.w_1", &map).unwrap(),
        "resnet_head.1.running_mean"
    );
    // Downsample BN
    assert_eq!(
        remap_uvdoc_bn_key("batch_norm2d_9.w_0", &map).unwrap(),
        "resnet_down.layer2.0.downsample.1.weight"
    );
    // Bridge BN (bridge_1 extra .0)
    assert_eq!(
        remap_uvdoc_bn_key("batch_norm2d_30.w_0", &map).unwrap(),
        "bridge_1.0.0.1.weight"
    );
}

#[test]
fn test_uvdoc_prelu_mapping() {
    let map = build_uvdoc_prelu_map();

    assert_eq!(
        remap_uvdoc_prelu_key("p_re_lu_0.w_0", &map).unwrap(),
        "out_point_positions2D.2.weight"
    );
    assert_eq!(
        remap_uvdoc_prelu_key("p_re_lu_1.w_0", &map).unwrap(),
        "out_point_positions3D.2.weight"
    );
}

#[test]
fn test_normalize_uvdoc_pytorch_key() {
    // Block 0 conv1 - should add .0.
    assert_eq!(
        normalize_uvdoc_pytorch_key("resnet_down.layer1.0.conv1.weight"),
        "resnet_down.layer1.0.conv1.0.weight"
    );
    // Block 0 conv2 - should add .0.
    assert_eq!(
        normalize_uvdoc_pytorch_key("resnet_down.layer1.0.conv2.bias"),
        "resnet_down.layer1.0.conv2.0.bias"
    );
    // Block 1+ - already has .0., should not double
    assert_eq!(
        normalize_uvdoc_pytorch_key("resnet_down.layer1.1.conv1.0.weight"),
        "resnet_down.layer1.1.conv1.0.weight"
    );
    // Non-encoder keys - should pass through
    assert_eq!(
        normalize_uvdoc_pytorch_key("resnet_head.0.weight"),
        "resnet_head.0.weight"
    );
    // bridge_1/2/3: PyTorch bridge_N.0.X -> bridge_N.0.0.X (extra Sequential nesting)
    assert_eq!(
        normalize_uvdoc_pytorch_key("bridge_1.0.0.weight"),
        "bridge_1.0.0.0.weight"
    );
    assert_eq!(
        normalize_uvdoc_pytorch_key("bridge_2.0.1.weight"),
        "bridge_2.0.0.1.weight"
    );
    // bridge_4+ should pass through (multi-conv branches, already correct)
    assert_eq!(
        normalize_uvdoc_pytorch_key("bridge_4.0.0.weight"),
        "bridge_4.0.0.weight"
    );
}
