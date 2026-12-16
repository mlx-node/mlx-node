use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use mlx_core::array::DType;
use mlx_core::utils::foreign_weights::foreign_weights_test_hooks::{
    build_batch_norm2d_map, build_conv2d_map, build_uvdoc_batch_norm2d_map, build_uvdoc_conv2d_map,
    build_uvdoc_prelu_map, bytes_to_mxarray, load_pytorch_checkpoint,
    load_pytorch_checkpoint_filtered, load_pytorch_checkpoint_filtered_with_strided_limits,
    normalize_numpy_dtype, normalize_uvdoc_pytorch_key, paddle_dtype_to_str, parse_tensor_desc,
    read_varint, remap_bn_key, remap_conv_key, remap_fc_key, remap_uvdoc_bn_key,
    remap_uvdoc_conv_key, remap_uvdoc_prelu_key, storage_class_to_dtype, strip_deepcopy_suffix,
};
use mlx_core::utils::pickle::unpickle;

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

// ===================================================================
// Pickle opcode + PyTorch checkpoint loader tests
// ===================================================================

/// Minimal helper for assembling valid Python pickle byte streams in tests.
struct PickleBuilder {
    buf: Vec<u8>,
}

impl PickleBuilder {
    fn new(proto: u8) -> Self {
        Self {
            buf: vec![0x80, proto],
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.buf.push(b'.');
        self.buf
    }

    fn op(&mut self, opcode: u8) {
        self.buf.push(opcode);
    }

    fn none(&mut self) {
        self.op(b'N');
    }

    fn bool_val(&mut self, v: bool) {
        self.op(if v { 0x88 } else { 0x89 });
    }

    fn int(&mut self, v: i64) {
        if (0..=255).contains(&v) {
            self.op(b'K');
            self.buf.push(v as u8);
        } else if (0..=65535).contains(&v) {
            self.op(b'M');
            self.buf.extend_from_slice(&(v as u16).to_le_bytes());
        } else if (i32::MIN as i64..=i32::MAX as i64).contains(&v) {
            self.op(b'J');
            self.buf.extend_from_slice(&(v as i32).to_le_bytes());
        } else {
            self.op(0x8a); // LONG1
            self.buf.push(8);
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn float(&mut self, v: f64) {
        self.op(b'G');
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn string(&mut self, s: &str) {
        let bytes = s.as_bytes();
        self.op(b'X'); // BINUNICODE
        self.buf
            .extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(bytes);
    }

    fn global(&mut self, module: &str, name: &str) {
        self.op(b'c');
        self.buf.extend_from_slice(module.as_bytes());
        self.buf.push(b'\n');
        self.buf.extend_from_slice(name.as_bytes());
        self.buf.push(b'\n');
    }

    fn int_tuple(&mut self, vals: &[i64]) {
        match vals.len() {
            0 => self.op(b')'),
            1 => {
                self.int(vals[0]);
                self.op(0x85);
            }
            2 => {
                self.int(vals[0]);
                self.int(vals[1]);
                self.op(0x86);
            }
            3 => {
                self.int(vals[0]);
                self.int(vals[1]);
                self.int(vals[2]);
                self.op(0x87);
            }
            _ => {
                self.op(b'(');
                for &v in vals {
                    self.int(v);
                }
                self.op(b't');
            }
        }
    }

    fn empty_ordered_dict(&mut self) {
        self.global("collections", "OrderedDict");
        self.op(b')');
        self.op(b'R');
    }

    fn push_storage(&mut self, storage_class: &str, key: &str, numel: i64) {
        self.op(b'(');
        self.string("storage");
        self.global("torch", storage_class);
        self.string(key);
        self.string("cpu");
        self.int(numel);
        self.op(b't');
        self.op(b'Q'); // BINPERSID
    }

    fn push_tensor_v2(
        &mut self,
        storage_class: &str,
        key: &str,
        numel: i64,
        offset: i64,
        shape: &[i64],
        stride: &[i64],
    ) {
        self.global("torch._utils", "_rebuild_tensor_v2");
        self.op(b'(');
        self.push_storage(storage_class, key, numel);
        self.int(offset);
        self.int_tuple(shape);
        self.int_tuple(stride);
        self.bool_val(false);
        self.empty_ordered_dict();
        self.op(b't');
        self.op(b'R');
    }

    fn push_tensor_v3(
        &mut self,
        storage_class: &str,
        key: &str,
        nbytes: i64,
        offset: i64,
        shape: &[i64],
        stride: &[i64],
        torch_dtype: &str,
    ) {
        self.global("torch._utils", "_rebuild_tensor_v3");
        self.op(b'(');
        self.push_storage(storage_class, key, nbytes);
        self.int(offset);
        self.int_tuple(shape);
        self.int_tuple(stride);
        self.bool_val(false);
        self.empty_ordered_dict();
        self.global("torch", torch_dtype);
        self.op(b't');
        self.op(b'R');
    }

    fn push_parameter_v2(
        &mut self,
        storage_class: &str,
        key: &str,
        numel: i64,
        offset: i64,
        shape: &[i64],
        stride: &[i64],
    ) {
        self.global("torch._utils", "_rebuild_parameter");
        self.op(b'(');
        self.push_tensor_v2(storage_class, key, numel, offset, shape, stride);
        self.bool_val(true);
        self.empty_ordered_dict();
        self.op(b't');
        self.op(b'R');
    }

    fn push_from_type_v2_tensor(
        &mut self,
        storage_class: &str,
        key: &str,
        numel: i64,
        offset: i64,
        shape: &[i64],
        stride: &[i64],
    ) {
        self.global("torch._tensor", "_rebuild_from_type_v2");
        self.op(b'(');
        self.global("torch._utils", "_rebuild_tensor_v2");
        self.global("torch.nn.parameter", "Parameter");
        // inner args tuple
        self.op(b'(');
        self.push_storage(storage_class, key, numel);
        self.int(offset);
        self.int_tuple(shape);
        self.int_tuple(stride);
        self.bool_val(false);
        self.empty_ordered_dict();
        self.op(b't');
        // state
        self.op(b'}');
        self.op(b't');
        self.op(b'R');
    }
}

struct TempZipPath {
    dir: PathBuf,
    path: PathBuf,
}

impl TempZipPath {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "mlx_core_pth_test_{}_{}",
            name,
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("checkpoint.pth");
        Self { dir, path }
    }

    fn write_archive(&self, entries: &[(&str, &[u8])]) {
        let file = File::create(&self.path).unwrap();
        let mut writer = zip::ZipWriter::new(file);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for (entry_name, data) in entries {
            writer.start_file(*entry_name, opts).unwrap();
            writer.write_all(data).unwrap();
        }
        writer.finish().unwrap();
    }
}

impl Drop for TempZipPath {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn test_pickle_extended_opcodes() {
    // 1. LONG4 (0x8b): positive, negative, zero, and 8-byte i64::MIN
    let mut pb = PickleBuilder::new(4);
    pb.op(b'(');
    // 0-byte LONG4 -> 0
    pb.op(0x8b);
    pb.buf.extend_from_slice(&0i32.to_le_bytes());
    // 2-byte positive LONG4 -> 0x1234
    pb.op(0x8b);
    pb.buf.extend_from_slice(&2i32.to_le_bytes());
    pb.buf.extend_from_slice(&[0x34, 0x12]);
    // 2-byte negative LONG4 -> -1000 (0xfc18)
    pb.op(0x8b);
    pb.buf.extend_from_slice(&2i32.to_le_bytes());
    pb.buf.extend_from_slice(&(-1000i16).to_le_bytes());
    // 8-byte LONG4 -> i64::MIN
    pb.op(0x8b);
    pb.buf.extend_from_slice(&8i32.to_le_bytes());
    pb.buf.extend_from_slice(&i64::MIN.to_le_bytes());
    // BINUNICODE8 (0x8d)
    pb.op(0x8d);
    let u8_str = "hello_unicode8";
    pb.buf
        .extend_from_slice(&(u8_str.len() as u64).to_le_bytes());
    pb.buf.extend_from_slice(u8_str.as_bytes());
    // EMPTY_SET (0x8f) + ADDITEMS (0x90)
    pb.op(0x8f);
    pb.op(b'(');
    pb.int(10);
    pb.int(20);
    pb.op(0x90);
    // FROZENSET (0x91)
    pb.op(b'(');
    pb.string("fs_a");
    pb.string("fs_b");
    pb.op(0x91);
    // BYTEARRAY8 (0x96)
    pb.op(0x96);
    let raw = [0xde, 0xad, 0xbe, 0xef];
    pb.buf.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    pb.buf.extend_from_slice(&raw);
    // PERSID (b'P')
    pb.op(b'P');
    pb.buf.extend_from_slice(b"storage_42\n");
    pb.op(b't');
    let data = pb.finish();

    let val = unpickle(&data).unwrap();
    let tup = val.as_tuple().unwrap();
    assert_eq!(tup.len(), 9);
    assert_eq!(tup[0].as_int(), Some(0));
    assert_eq!(tup[1].as_int(), Some(0x1234));
    assert_eq!(tup[2].as_int(), Some(-1000));
    assert_eq!(tup[3].as_int(), Some(i64::MIN));
    assert_eq!(tup[4].as_string(), Some("hello_unicode8"));
    let set_items = tup[5].as_list().unwrap();
    assert_eq!(set_items.len(), 2);
    assert_eq!(set_items[0].as_int(), Some(10));
    assert_eq!(set_items[1].as_int(), Some(20));
    let frozenset_items = tup[6].as_list().unwrap();
    assert_eq!(frozenset_items.len(), 2);
    assert_eq!(frozenset_items[0].as_string(), Some("fs_a"));
    assert_eq!(frozenset_items[1].as_string(), Some("fs_b"));
    assert_eq!(tup[7].as_bytes(), Some(&raw[..]));
    let (mod_name, obj_name, args, _) = tup[8].as_object().unwrap();
    assert_eq!(mod_name, "torch");
    assert_eq!(obj_name, "persistent_load");
    assert_eq!(args[0].as_string(), Some("storage_42"));
}

#[test]
fn test_pickle_long4_errors() {
    // Negative byte count
    let mut pb = PickleBuilder::new(4);
    pb.op(0x8b);
    pb.buf.extend_from_slice(&(-1i32).to_le_bytes());
    let err = unpickle(&pb.finish()).unwrap_err();
    assert!(err.reason.contains("negative"));

    // > 8 bytes
    let mut pb2 = PickleBuilder::new(4);
    pb2.op(0x8b);
    pb2.buf.extend_from_slice(&9i32.to_le_bytes());
    pb2.buf.extend_from_slice(&[0u8; 9]);
    let err2 = unpickle(&pb2.finish()).unwrap_err();
    assert!(err2.reason.contains("too large"));
}

#[test]
fn test_pickle_ordered_dict_setitem_and_setitems() {
    // OrderedDict() populated via SETITEM first, then another SETITEM, then SETITEMS
    let mut pb = PickleBuilder::new(2);
    pb.empty_ordered_dict();
    pb.string("k1");
    pb.int(1);
    pb.op(b's'); // SETITEM on OrderedDict -> converts to Dict
    pb.string("k2");
    pb.int(2);
    pb.op(b's'); // SETITEM on Dict
    pb.op(b'(');
    pb.string("k3");
    pb.int(3);
    pb.string("k4");
    pb.int(4);
    pb.op(b'u'); // SETITEMS on Dict
    let data = pb.finish();

    let val = unpickle(&data).unwrap();
    let dict = val.as_dict().unwrap();
    assert_eq!(dict.len(), 4);
    assert_eq!(dict[0].0.as_string(), Some("k1"));
    assert_eq!(dict[0].1.as_int(), Some(1));
    assert_eq!(dict[1].0.as_string(), Some("k2"));
    assert_eq!(dict[1].1.as_int(), Some(2));
    assert_eq!(dict[2].0.as_string(), Some("k3"));
    assert_eq!(dict[2].1.as_int(), Some(3));
    assert_eq!(dict[3].0.as_string(), Some("k4"));
    assert_eq!(dict[3].1.as_int(), Some(4));
}

#[test]
fn test_storage_class_and_bytes_to_mxarray_extended_dtypes() {
    assert_eq!(storage_class_to_dtype("BoolStorage"), Some("bool"));
    assert_eq!(storage_class_to_dtype("bool"), Some("bool"));
    assert_eq!(storage_class_to_dtype("ShortStorage"), Some("i16"));
    assert_eq!(storage_class_to_dtype("int16"), Some("i16"));
    assert_eq!(storage_class_to_dtype("ByteStorage"), Some("u8"));
    assert_eq!(storage_class_to_dtype("uint8"), Some("u8"));
    assert_eq!(storage_class_to_dtype("CharStorage"), Some("i8"));
    assert_eq!(storage_class_to_dtype("int8"), Some("i8"));
    assert_eq!(storage_class_to_dtype("DoubleStorage"), Some("f64"));
    assert_eq!(storage_class_to_dtype("IntStorage"), Some("i32"));
    assert_eq!(storage_class_to_dtype("UntypedStorage"), None);

    // u8
    let u8_arr = bytes_to_mxarray(&[0u8, 1, 128, 255], &[2, 2], "u8", "u8_t").unwrap();
    assert_eq!(u8_arr.dtype().unwrap(), DType::Uint8);
    assert_eq!(u8_arr.to_uint8().unwrap(), vec![0u8, 1, 128, 255]);

    // i8 (verify signed bit interpretation: 0xFF == -1, 0x80 == -128)
    let i8_arr = bytes_to_mxarray(&[0x00, 0x7f, 0xff, 0x80], &[4], "i8", "i8_t").unwrap();
    assert_eq!(i8_arr.dtype().unwrap(), DType::Int8);
    assert_eq!(i8_arr.to_int8().unwrap(), vec![0i8, 127, -1, -128]);

    // i16 (widened losslessly to i32)
    let i16_bytes: Vec<u8> = [-32768i16, -1, 0, 1234, 32767]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let i16_arr = bytes_to_mxarray(&i16_bytes, &[5], "i16", "i16_t").unwrap();
    assert_eq!(i16_arr.dtype().unwrap(), DType::Int32);
    assert_eq!(
        i16_arr.to_int32().unwrap().as_ref(),
        &[-32768, -1, 0, 1234, 32767]
    );

    // bool (non-zero byte -> true)
    let bool_arr = bytes_to_mxarray(&[0u8, 1, 2, 0], &[2, 2], "bool", "bool_t").unwrap();
    assert_eq!(bool_arr.shape().unwrap().as_ref(), &[2, 2]);
    assert_eq!(bool_arr.to_int32().unwrap().as_ref(), &[0, 1, 1, 0]);

    // empty tensor
    let empty_arr = bytes_to_mxarray(&[], &[0, 4], "f32", "empty_t").unwrap();
    assert_eq!(empty_arr.shape().unwrap().as_ref(), &[0, 4]);
    assert_eq!(empty_arr.size().unwrap(), 0);
}

#[test]
fn test_load_pytorch_checkpoint_synthetic_full() {
    let f32_vals: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|f| f.to_le_bytes()).collect();

    let bf16_vals: [u16; 4] = [
        half::bf16::from_f32(0.5).to_bits(),
        half::bf16::from_f32(-1.25).to_bits(),
        half::bf16::from_f32(3.0).to_bits(),
        half::bf16::from_f32(4.5).to_bits(),
    ];
    let bf16_bytes: Vec<u8> = bf16_vals.iter().flat_map(|u| u.to_le_bytes()).collect();

    let bool_bytes: [u8; 4] = [1, 0, 1, 1];
    let i16_bytes: Vec<u8> = [-10i16, 20, 300]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let u8_bytes: [u8; 3] = [7, 42, 250];
    let i8_bytes: [u8; 3] = [0xfe, 0x00, 0x05]; // -2, 0, 5

    // Build an OrderedDict populated via SETITEM + SETITEMS + BUILD(_metadata)
    let mut pb = PickleBuilder::new(2);
    pb.empty_ordered_dict();

    // First entry via SETITEM on OrderedDict directly
    pb.string("encoder.bias");
    pb.push_tensor_v2("FloatStorage", "0", 6, 0, &[2, 3], &[3, 1]);
    pb.op(b's'); // SETITEM

    // Remaining entries via SETITEMS
    pb.op(b'(');

    // BF16 via _rebuild_tensor_v2
    pb.string("encoder.freqs_cis");
    pb.push_tensor_v2("BFloat16Storage", "1", 4, 0, &[2, 2], &[2, 1]);

    // BOOL causal mask via _rebuild_tensor_v2
    pb.string("encoder.causal_mask");
    pb.push_tensor_v2("BoolStorage", "2", 4, 0, &[2, 2], &[2, 1]);

    // _rebuild_tensor_v3 with UntypedStorage + explicit torch.bfloat16
    pb.string("v3.bf16_weight");
    pb.push_tensor_v3("UntypedStorage", "1", 8, 1, &[3], &[1], "bfloat16");

    // _rebuild_parameter wrapping _rebuild_tensor_v2
    pb.string("param.weight");
    pb.push_parameter_v2("FloatStorage", "0", 6, 2, &[4], &[1]);

    // _rebuild_from_type_v2 wrapping _rebuild_tensor_v2
    pb.string("sub.weight");
    pb.push_from_type_v2_tensor("FloatStorage", "0", 6, 1, &[2, 2], &[2, 1]);

    // Non-contiguous transposed 2D view of [2, 3] storage -> shape [3, 2], stride [1, 3]
    pb.string("transposed.weight");
    pb.push_tensor_v2("FloatStorage", "0", 6, 0, &[3, 2], &[1, 3]);

    // Broadcasted view: shape [2, 3], stride [0, 1], offset 1 -> [[2,3,4], [2,3,4]]
    pb.string("broadcast.weight");
    pb.push_tensor_v2("FloatStorage", "0", 6, 1, &[2, 3], &[0, 1]);

    // Empty tensor (num_elements == 0)
    pb.string("empty.weight");
    pb.push_tensor_v2("FloatStorage", "0", 0, 0, &[0, 4], &[4, 1]);

    // 0-D scalar tensor at offset 4 -> 5.0
    pb.string("scalar.weight");
    pb.push_tensor_v2("FloatStorage", "0", 6, 4, &[], &[]);

    // ShortStorage / ByteStorage / CharStorage
    pb.string("short.t");
    pb.push_tensor_v2("ShortStorage", "3", 3, 0, &[3], &[1]);
    pb.string("byte.t");
    pb.push_tensor_v2("ByteStorage", "4", 3, 0, &[3], &[1]);
    pb.string("char.t");
    pb.push_tensor_v2("CharStorage", "5", 3, 0, &[3], &[1]);

    // Non-tensor metadata entries that must be skipped cleanly
    pb.string("bn.num_batches_tracked");
    pb.push_tensor_v2("LongStorage", "999", 1, 0, &[], &[]); // skipped before read
    pb.string("epoch");
    pb.int(42);
    pb.string("loss");
    pb.float(0.125);
    pb.string("tag");
    pb.string("s2-pro");
    pb.string("flag");
    pb.bool_val(true);
    pb.string("empty_meta");
    pb.none();
    pb.string("extra_cfg");
    pb.op(b'}');
    pb.string("lr");
    pb.float(1e-4);
    pb.op(b's');

    pb.op(b'u'); // SETITEMS

    // Attach `_metadata` via BUILD, just like PyTorch's state_dict()
    pb.op(b'}');
    pb.string("_metadata");
    pb.empty_ordered_dict();
    pb.string("");
    pb.op(b'}');
    pb.string("version");
    pb.int(1);
    pb.op(b's');
    pb.op(b's'); // SETITEM on _metadata OrderedDict
    pb.op(b's'); // SETITEM on BUILD state dict
    pb.op(b'b'); // BUILD

    let pkl = pb.finish();

    let tmp = TempZipPath::new("synthetic_full");
    tmp.write_archive(&[
        ("custom_prefix/data.pkl", &pkl),
        ("custom_prefix/data/0", &f32_bytes),
        ("custom_prefix/data/1", &bf16_bytes),
        ("custom_prefix/data/2", &bool_bytes),
        ("custom_prefix/data/3", &i16_bytes),
        ("custom_prefix/data/4", &u8_bytes),
        ("custom_prefix/data/5", &i8_bytes),
    ]);

    let tensors = load_pytorch_checkpoint(&tmp.path, false).unwrap();
    assert_eq!(tensors.len(), 13);

    // Verify F32
    let bias = &tensors["encoder.bias"];
    assert_eq!(bias.dtype().unwrap(), DType::Float32);
    assert_eq!(bias.shape().unwrap().as_ref(), &[2, 3]);
    assert_eq!(bias.to_float32().unwrap().as_ref(), &f32_vals);

    // Verify BF16
    let freqs = &tensors["encoder.freqs_cis"];
    assert_eq!(freqs.dtype().unwrap(), DType::BFloat16);
    assert_eq!(freqs.shape().unwrap().as_ref(), &[2, 2]);
    assert_eq!(freqs.to_uint16_native().unwrap(), bf16_vals);

    // Verify BOOL
    let mask = &tensors["encoder.causal_mask"];
    assert_eq!(mask.shape().unwrap().as_ref(), &[2, 2]);
    assert_eq!(mask.to_int32().unwrap().as_ref(), &[1, 0, 1, 1]);

    // Verify _rebuild_tensor_v3 (UntypedStorage + explicit bfloat16 + offset 1)
    let v3 = &tensors["v3.bf16_weight"];
    assert_eq!(v3.dtype().unwrap(), DType::BFloat16);
    assert_eq!(v3.shape().unwrap().as_ref(), &[3]);
    assert_eq!(v3.to_uint16_native().unwrap(), &bf16_vals[1..4]);

    // Verify _rebuild_parameter (offset 2, len 4)
    let param = &tensors["param.weight"];
    assert_eq!(param.to_float32().unwrap().as_ref(), &[3.0, 4.0, 5.0, 6.0]);

    // Verify _rebuild_from_type_v2 (offset 1, shape [2, 2])
    let sub = &tensors["sub.weight"];
    assert_eq!(sub.shape().unwrap().as_ref(), &[2, 2]);
    assert_eq!(sub.to_float32().unwrap().as_ref(), &[2.0, 3.0, 4.0, 5.0]);

    // Verify transposed 2D: [[1,2,3],[4,5,6]]^T == [[1,4],[2,5],[3,6]]
    let trans = &tensors["transposed.weight"];
    assert_eq!(trans.shape().unwrap().as_ref(), &[3, 2]);
    assert_eq!(
        trans.to_float32().unwrap().as_ref(),
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );

    // Verify broadcasted: shape [2, 3], stride [0, 1], offset 1 -> [[2,3,4],[2,3,4]]
    let bcast = &tensors["broadcast.weight"];
    assert_eq!(bcast.shape().unwrap().as_ref(), &[2, 3]);
    assert_eq!(
        bcast.to_float32().unwrap().as_ref(),
        &[2.0, 3.0, 4.0, 2.0, 3.0, 4.0]
    );

    // Verify empty tensor
    let empty = &tensors["empty.weight"];
    assert_eq!(empty.shape().unwrap().as_ref(), &[0, 4]);
    assert_eq!(empty.size().unwrap(), 0);

    // Verify 0-D scalar
    let scalar = &tensors["scalar.weight"];
    assert_eq!(scalar.shape().unwrap().as_ref(), &[] as &[i64]);
    assert_eq!(scalar.to_float32().unwrap().as_ref(), &[5.0]);

    // Verify i16 / u8 / i8
    assert_eq!(
        tensors["short.t"].to_int32().unwrap().as_ref(),
        &[-10, 20, 300]
    );
    assert_eq!(tensors["byte.t"].to_uint8().unwrap(), vec![7, 42, 250]);
    assert_eq!(tensors["char.t"].to_int8().unwrap(), vec![-2, 0, 5]);
}

#[test]
fn test_load_pytorch_checkpoint_filtered_skips_storage_read() {
    let f32_bytes: Vec<u8> = [1.5f32, -2.5]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();

    // `layer.causal_mask` points to storage key "9999" which is NOT in the ZIP!
    // If `load_pytorch_checkpoint_filtered` skips it BEFORE reading the ZIP,
    // loading succeeds cleanly.
    let mut pb = PickleBuilder::new(2);
    pb.empty_ordered_dict();
    pb.op(b'(');
    pb.string("layer.weight");
    pb.push_tensor_v2("FloatStorage", "0", 2, 0, &[2], &[1]);
    pb.string("layer.causal_mask");
    pb.push_tensor_v2("BoolStorage", "9999", 16, 0, &[4, 4], &[4, 1]);
    pb.op(b'u');
    let pkl = pb.finish();

    let tmp = TempZipPath::new("filtered");
    tmp.write_archive(&[("archive/data.pkl", &pkl), ("archive/data/0", &f32_bytes)]);

    let tensors =
        load_pytorch_checkpoint_filtered(&tmp.path, false, |k| !k.ends_with(".causal_mask"))
            .unwrap();
    assert_eq!(tensors.len(), 1);
    assert!(tensors.contains_key("layer.weight"));
    assert!(!tensors.contains_key("layer.causal_mask"));
    assert_eq!(
        tensors["layer.weight"].to_float32().unwrap().as_ref(),
        &[1.5, -2.5]
    );

    // Without the filter, attempting to read missing storage "9999" fails clearly.
    let Err(err) = load_pytorch_checkpoint(&tmp.path, false) else {
        panic!("expected missing storage error without filter");
    };
    assert!(err.reason.contains("9999"));
}

#[test]
fn test_load_pytorch_checkpoint_wrapped_and_ordered_dict_tuple_list() {
    let f32_bytes: Vec<u8> = [9.0f32, 8.0].iter().flat_map(|f| f.to_le_bytes()).collect();

    // Test all wrapper keys ("model", "generator", "weights") where inner state_dict
    // is an OrderedDict constructed from a list of 2-element (key, value) tuples:
    //   collections.OrderedDict([("w", tensor)])
    for wrapper_key in ["model", "generator", "weights"] {
        let mut pb = PickleBuilder::new(2);
        pb.op(b'}');
        pb.string("epoch");
        pb.int(7);
        pb.op(b's');
        pb.string(wrapper_key);
        // collections.OrderedDict([("w", tensor)])
        pb.global("collections", "OrderedDict");
        pb.op(b'('); // list of pairs
        pb.string("w");
        pb.push_tensor_v2("FloatStorage", "0", 2, 0, &[2], &[1]);
        pb.op(0x86); // TUPLE2 -> ("w", tensor)
        pb.op(b'l'); // LIST -> [("w", tensor)]
        pb.op(0x85); // TUPLE1 -> ([("w", tensor)],)
        pb.op(b'R'); // REDUCE -> OrderedDict([("w", tensor)])
        pb.op(b's'); // SETITEM on root dict
        let pkl = pb.finish();

        let tmp = TempZipPath::new(wrapper_key);
        tmp.write_archive(&[("data.pkl", &pkl), ("data/0", &f32_bytes)]);

        let tensors = load_pytorch_checkpoint(&tmp.path, false).unwrap();
        assert_eq!(tensors.len(), 1, "wrapper_key={wrapper_key}");
        assert_eq!(
            tensors["w"].to_float32().unwrap().as_ref(),
            &[9.0, 8.0],
            "wrapper_key={wrapper_key}"
        );
    }
}

#[test]
fn test_load_pytorch_checkpoint_rejects_oversized_broadcast_strided_view() {
    // 4-byte FloatStorage backed by a single f32, viewed with 0-stride broadcast
    // shape [1_048_576, 2_048] (~8 GiB > 4 GiB per-tensor budget). Must fail
    // cleanly before attempting any huge allocation.
    let f32_bytes: [u8; 4] = 1.25f32.to_le_bytes();

    let mut pb = PickleBuilder::new(2);
    pb.empty_ordered_dict();
    pb.op(b'(');
    pb.string("huge_broadcast.weight");
    pb.push_tensor_v2("FloatStorage", "0", 1, 0, &[1_048_576, 2_048], &[0, 0]);
    pb.op(b'u');
    let pkl = pb.finish();

    let tmp = TempZipPath::new("oversized_broadcast");
    tmp.write_archive(&[("archive/data.pkl", &pkl), ("archive/data/0", &f32_bytes)]);

    let err = match load_pytorch_checkpoint(&tmp.path, false) {
        Ok(_) => panic!("oversized 0-stride broadcast view must be rejected"),
        Err(err) => err,
    };
    assert!(
        err.reason.contains("per-tensor limit") || err.reason.contains("overflows"),
        "expected per-tensor strided budget error, got: {}",
        err.reason
    );
}

#[test]
fn test_load_pytorch_checkpoint_enforces_cumulative_strided_budget() {
    // 4-byte FloatStorage viewed by two 0-stride broadcast tensors of shape [16, 16]
    // (256 * 4 = 1024 bytes each, 2048 bytes cumulative).
    let f32_bytes: [u8; 4] = 3.5f32.to_le_bytes();

    let mut pb = PickleBuilder::new(2);
    pb.empty_ordered_dict();
    pb.op(b'(');
    pb.string("bcast_a.weight");
    pb.push_tensor_v2("FloatStorage", "0", 1, 0, &[16, 16], &[0, 0]);
    pb.string("bcast_b.weight");
    pb.push_tensor_v2("FloatStorage", "0", 1, 0, &[16, 16], &[0, 0]);
    pb.op(b'u');
    let pkl = pb.finish();

    let tmp = TempZipPath::new("cumulative_broadcast");
    tmp.write_archive(&[("archive/data.pkl", &pkl), ("archive/data/0", &f32_bytes)]);

    // Per-tensor limit too small (512 < 1024)
    let err_single = match load_pytorch_checkpoint_filtered_with_strided_limits(
        &tmp.path,
        false,
        |_| true,
        512,
        2048,
    ) {
        Ok(_) => panic!("single tensor exceeding per-tensor limit must fail"),
        Err(err) => err,
    };
    assert!(
        err_single.reason.contains("per-tensor limit"),
        "unexpected error: {}",
        err_single.reason
    );

    // Each tensor fits per-tensor limit (1024 <= 1024), but cumulative (2048) exceeds 1536
    let err_cum = match load_pytorch_checkpoint_filtered_with_strided_limits(
        &tmp.path,
        false,
        |_| true,
        1024,
        1536,
    ) {
        Ok(_) => panic!("second tensor exceeding cumulative strided budget must fail"),
        Err(err) => err,
    };
    assert!(
        err_cum.reason.contains("cumulative"),
        "expected cumulative strided budget error, got: {}",
        err_cum.reason
    );

    // Exact budget (1024 per-tensor, 2048 cumulative) succeeds cleanly
    let tensors = load_pytorch_checkpoint_filtered_with_strided_limits(
        &tmp.path,
        false,
        |_| true,
        1024,
        2048,
    )
    .expect("two 1024-byte strided views should fit 2048-byte cumulative budget");
    assert_eq!(tensors.len(), 2);
    for key in ["bcast_a.weight", "bcast_b.weight"] {
        assert_eq!(tensors[key].shape().unwrap().as_ref(), &[16, 16]);
        let vals = tensors[key].to_float32().unwrap();
        assert_eq!(vals.len(), 256);
        assert!(vals.iter().all(|&v| v == 3.5));
    }
}

#[test]
fn test_bytes_to_mxarray_aligned_and_unaligned_slices() {
    fn prepend_pad(bytes: &[u8]) -> Vec<u8> {
        let mut padded = Vec::with_capacity(bytes.len() + 1);
        padded.push(0xAA);
        padded.extend_from_slice(bytes);
        padded
    }

    // f32
    let f32_vals = [-3.25f32, 0.0, 1.5, 42.0];
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f32_pad = prepend_pad(&f32_bytes);
    for slice in [&f32_bytes[..], &f32_pad[1..]] {
        let arr = bytes_to_mxarray(slice, &[2, 2], "f32", "f32_t").unwrap();
        assert_eq!(arr.dtype().unwrap(), DType::Float32);
        assert_eq!(arr.to_float32_vec().unwrap(), f32_vals);
    }
    assert!(bytes_to_mxarray(&f32_bytes[..3], &[1], "f32", "bad_f32").is_err());

    // f64 -> f32
    let f64_vals = [-12.5f64, 7.25f64];
    let f64_bytes: Vec<u8> = f64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f64_pad = prepend_pad(&f64_bytes);
    for slice in [&f64_bytes[..], &f64_pad[1..]] {
        let arr = bytes_to_mxarray(slice, &[2], "f64", "f64_t").unwrap();
        assert_eq!(arr.dtype().unwrap(), DType::Float32);
        assert_eq!(arr.to_float32_vec().unwrap(), vec![-12.5f32, 7.25f32]);
    }
    assert!(bytes_to_mxarray(&f64_bytes[..7], &[1], "f64", "bad_f64").is_err());

    // f16 & bf16
    let u16_vals = [0x3C00u16, 0xC000u16, 0x3F80u16, 0xBF80u16];
    let u16_bytes: Vec<u8> = u16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let u16_pad = prepend_pad(&u16_bytes);
    for (dt_str, expected_dt) in [("f16", DType::Float16), ("bf16", DType::BFloat16)] {
        for slice in [&u16_bytes[..], &u16_pad[1..]] {
            let arr = bytes_to_mxarray(slice, &[4], dt_str, dt_str).unwrap();
            assert_eq!(arr.dtype().unwrap(), expected_dt);
            assert_eq!(arr.to_uint16_native().unwrap(), u16_vals);
        }
        assert!(bytes_to_mxarray(&u16_bytes[..1], &[1], dt_str, "bad_u16").is_err());
    }

    // i16 -> i32
    let i16_vals = [-32768i16, -1, 0, 32767];
    let i16_bytes: Vec<u8> = i16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let i16_pad = prepend_pad(&i16_bytes);
    for slice in [&i16_bytes[..], &i16_pad[1..]] {
        let arr = bytes_to_mxarray(slice, &[4], "i16", "i16_t").unwrap();
        assert_eq!(arr.dtype().unwrap(), DType::Int32);
        assert_eq!(
            arr.to_int32().unwrap().to_vec(),
            vec![-32768i32, -1, 0, 32767]
        );
    }

    // i32
    let i32_vals = [i32::MIN, -7, 0, i32::MAX];
    let i32_bytes: Vec<u8> = i32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let i32_pad = prepend_pad(&i32_bytes);
    for slice in [&i32_bytes[..], &i32_pad[1..]] {
        let arr = bytes_to_mxarray(slice, &[4], "i32", "i32_t").unwrap();
        assert_eq!(arr.dtype().unwrap(), DType::Int32);
        assert_eq!(arr.to_int32().unwrap().to_vec(), i32_vals);
    }

    // i64
    let i64_vals = [-100i64, 0, 999];
    let i64_bytes: Vec<u8> = i64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let i64_pad = prepend_pad(&i64_bytes);
    for slice in [&i64_bytes[..], &i64_pad[1..]] {
        let arr = bytes_to_mxarray(slice, &[3], "i64", "i64_t").unwrap();
        assert_eq!(arr.to_int32().unwrap().to_vec(), vec![-100i32, 0, 999]);
    }

    // i8 & bool
    let i8_bytes = [0x80u8, 0xFF, 0x00, 0x7F];
    let i8_arr = bytes_to_mxarray(&i8_bytes, &[4], "i8", "i8_t").unwrap();
    assert_eq!(i8_arr.dtype().unwrap(), DType::Int8);
    assert_eq!(i8_arr.to_int8().unwrap(), vec![-128i8, -1, 0, 127]);

    let bool_arr = bytes_to_mxarray(&[0u8, 1, 2, 255], &[4], "bool", "bool_t").unwrap();
    assert_eq!(bool_arr.to_int32().unwrap().to_vec(), vec![0, 1, 1, 1]);
}

#[test]
#[ignore = "requires locally cached .cache/models/s2-pro/codec.pth (1.87 GB)"]
fn test_load_real_s2_pro_codec_pth() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.cache/models/s2-pro/codec.pth");
    assert!(
        path.exists(),
        "expected cached codec.pth at {}",
        path.display()
    );

    let tensors =
        load_pytorch_checkpoint_filtered(&path, false, |k| !k.ends_with(".causal_mask")).unwrap();

    // 541 total tensors in codec.pth minus 3 *.causal_mask bool tensors = 538 tensors
    assert_eq!(tensors.len(), 538);
    assert!(!tensors.keys().any(|k| k.ends_with(".causal_mask")));

    // Spot-check F32 tensor
    let bias = tensors.get("encoder.block.0.conv.bias").unwrap();
    assert_eq!(bias.dtype().unwrap(), DType::Float32);
    assert_eq!(bias.shape().unwrap().as_ref(), &[64]);
    let bias_vals = bias.to_float32().unwrap();
    assert!(bias_vals.iter().all(|v| v.is_finite()));

    // Spot-check BF16 freqs_cis tensors
    let bf16_keys: Vec<&String> = tensors
        .iter()
        .filter(|(_, arr)| arr.dtype().ok() == Some(DType::BFloat16))
        .map(|(k, _)| k)
        .collect();
    assert_eq!(bf16_keys.len(), 3);
}
