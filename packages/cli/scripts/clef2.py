"""Stream a Cloudflare/clef-2 BF16 checkpoint into a native Qwen4 GGUF bundle.

Produces an Unsloth-compatible 2-shard split GGUF (`-00001-of-00002.gguf` for
the backbone, `-00002-of-00002.gguf` for `per_layer_token_embd.weight`) plus a
companion `mmproj-BF16.gguf` vision projector. Uses llama.cpp's
ggml_quantize_chunk ABI with no PyTorch, GPU, model code execution, or
full-size floating-point intermediate. The joint head and tokenizer remain
sidecars. `output.weight` (`lm_head.weight`) IS exported so the joint head can
look up lexical features; only MTP next-token prediction layers are omitted.
"""
import argparse
import ctypes as ct
import ctypes.util
from itertools import islice
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, NamedTuple

import numpy as np

F32, F16, Q8, Q4K, Q5K, Q6K, IQ4NL, BF16 = 0, 1, 8, 12, 13, 14, 20, 30
# (values, bytes) per ggml block.
BLOCKS = {
    F32: (1, 4), F16: (1, 2), Q8: (32, 34), Q4K: (256, 144),
    Q5K: (256, 176), Q6K: (256, 210), IQ4NL: (32, 18), BF16: (1, 2),
}
RECIPES = ("UD-Q4_K_XL", "UD-Q6_K")
FILE_TYPES = {"UD-Q4_K_XL": 15, "UD-Q6_K": 18}
ENGRAM_TYPES = {"Q8_0": Q8, "IQ4_NL": IQ4NL}
VALID_LAYER_TYPES = frozenset({"linear_attention", "full_attention", "qwen_sparse_attention"})

# GGUF v3 metadata value type codes.
GGUF_U8, GGUF_I8, GGUF_U16, GGUF_I16 = 0, 1, 2, 3
GGUF_U32, GGUF_I32, GGUF_F32, GGUF_BOOL = 4, 5, 6, 7
GGUF_STR, GGUF_ARR, GGUF_U64, GGUF_I64, GGUF_F64 = 8, 9, 10, 11, 12

_SCALAR_FMT = {
    GGUF_U8: "B",
    GGUF_I8: "b",
    GGUF_U16: "H",
    GGUF_I16: "h",
    GGUF_U32: "I",
    GGUF_I32: "i",
    GGUF_F32: "f",
    GGUF_U64: "Q",
    GGUF_I64: "q",
    GGUF_F64: "d",
}

_VISION_BLOCK_MAP = (
    ("attn.qkv", "attn_qkv"),
    ("attn.proj", "attn_out"),
    ("mlp.linear_fc1", "ffn_up"),
    ("mlp.linear_fc2", "ffn_down"),
    ("norm1", "ln1"),
    ("norm2", "ln2"),
)
_VISION_STATIC_MAP = (
    ("model.visual.patch_embed.proj.bias", "v.patch_embd.bias"),
    ("model.visual.pos_embed.weight", "v.position_embd.weight"),
    ("model.visual.merger.norm.weight", "v.post_ln.weight"),
    ("model.visual.merger.norm.bias", "v.post_ln.bias"),
    ("model.visual.merger.linear_fc1.weight", "mm.0.weight"),
    ("model.visual.merger.linear_fc1.bias", "mm.0.bias"),
    ("model.visual.merger.linear_fc2.weight", "mm.2.weight"),
    ("model.visual.merger.linear_fc2.bias", "mm.2.bias"),
)


class MetaValue(NamedTuple):
    kind: int
    value: object
    elem: int | None = None


class TensorSpec(NamedTuple):
    name: str
    shape: tuple[int, ...]
    load: Callable[[], object]


def _require_int(value, label, lo=0, hi=0xFFFFFFFF):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Expected integer {label}, got {value!r}")
    num = int(value)
    if not lo <= num <= hi:
        raise ValueError(f"Integer {label} out of range [{lo}, {hi}]: {num}")
    return num


def _require_bool(value, label="bool"):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Expected boolean {label}, got {value!r}")
    return bool(value)


def _require_f32(value, label="f32"):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"Expected float {label}, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Non-finite float {label}: {value!r}")
    return num


def u16(v):
    return MetaValue(GGUF_U16, _require_int(v, "u16", 0, 0xFFFF))


def u32(v):
    return MetaValue(GGUF_U32, _require_int(v, "u32", 0, 0xFFFFFFFF))


def i32(v):
    return MetaValue(GGUF_I32, _require_int(v, "i32", -(1 << 31), (1 << 31) - 1))


def f32(v):
    return MetaValue(GGUF_F32, _require_f32(v))


def u32_array(vs):
    return MetaValue(GGUF_ARR, [_require_int(v, "u32", 0, 0xFFFFFFFF) for v in vs], GGUF_U32)


def i32_array(vs):
    return MetaValue(GGUF_ARR, [_require_int(v, "i32", -(1 << 31), (1 << 31) - 1) for v in vs], GGUF_I32)


def u64_array(vs):
    return MetaValue(GGUF_ARR, [_require_int(v, "u64", 0, (1 << 64) - 1) for v in vs], GGUF_U64)


def f32_array(vs):
    return MetaValue(GGUF_ARR, [_require_f32(v) for v in vs], GGUF_F32)


def bool_array(vs):
    return MetaValue(GGUF_ARR, [_require_bool(v) for v in vs], GGUF_BOOL)


def quant_type(recipe, name):
    """Tensor types inspected in both unsloth/Qwen4-35B-A3B-GGUF split sets."""
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe {recipe}")
    q6 = recipe == "UD-Q6_K"
    if name == "output.weight":
        return Q8 if q6 else Q6K
    if name == "token_embd.weight":
        return Q6K if q6 else IQ4NL
    if name == "per_layer_token_embd.weight":
        return Q8 if q6 else IQ4NL
    if name.endswith((".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight")):
        layer = int(name.split(".")[1])
        if name.endswith(".ffn_down_exps.weight"):
            return Q6K if q6 or layer >= 16 else Q5K
        if q6:
            return Q5K if layer < 16 else Q6K
        return Q4K if layer < 24 else Q5K
    if name.endswith(("ple_key.weight", "ple_value.weight", "indexer.k_proj.weight", "indexer.q_proj.weight")):
        return BF16
    if name.endswith("ple_conv1d.weight"):
        return F16
    if "norm" in name or name.endswith(("ssm_a", "ssm_dt.bias", "ssm_conv1d.weight",
                                       "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight")):
        return F32
    return Q8


def mmproj_quant_type(name):
    """Tensor types matching unsloth/Qwen4-35B-A3B-GGUF mmproj-BF16.gguf."""
    if name in ("mm.0.weight", "mm.2.weight") or (
        name.startswith("v.blk.")
        and name.endswith((".attn_qkv.weight", ".attn_out.weight", ".ffn_up.weight", ".ffn_down.weight"))
    ):
        return BF16
    return F32


def checkpoint(root):
    """Index bounded, read-only views. Only the current projection is paged in."""
    root = Path(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    found = {}
    for file in sorted(set(index.values())):
        if Path(file).name != file or not file.endswith(".safetensors"):
            raise ValueError(f"Invalid shard name {file}")
        path = root / file
        size = path.stat().st_size
        with path.open("rb") as f:
            header_size, = struct.unpack("<Q", f.read(8))
            if header_size > min(size - 8, 100_000_000):
                raise ValueError(f"Invalid header in {file}")
            items = json.loads(f.read(header_size))
        shard = np.memmap(path, mode="r", dtype=np.uint8)
        for key, info in items.items():
            if key == "__metadata__":
                continue
            if index.get(key) != file:
                raise ValueError(f"Inconsistent shard index for {key}")
            dtype = {"BF16": "<u2", "I64": "<i8", "F32": "<f4"}[info["dtype"]]
            shape = tuple(info["shape"])
            start, end = info["data_offsets"]
            if (start < 0 or end + header_size + 8 > size or min(shape, default=1) < 1
                    or end - start != math.prod(shape) * np.dtype(dtype).itemsize):
                raise ValueError(f"Invalid or incomplete tensor {key}")
            found[key] = np.ndarray(shape, dtype=dtype, buffer=shard, offset=8 + header_size + start)
    if found.keys() != index.keys():
        raise ValueError("Missing indexed weights")
    return found


def fp32(x):
    if x.dtype == np.uint16:
        out = x.astype(np.uint32, order="C", copy=True)
        np.left_shift(out, 16, out=out)
        return out.view(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def _f32_to_bf16(x):
    arr = np.ascontiguousarray(x, dtype=np.float32)
    raw = arr.view(np.uint32)
    out = raw.copy()
    rounding = np.uint32(0x7FFF) + ((out >> np.uint32(16)) & np.uint32(1))
    out += rounding
    out >>= np.uint32(16)
    nan = np.isnan(arr)
    if np.any(nan):
        out = np.where(nan, (raw >> np.uint32(16)) | np.uint32(0x0040), out)
    return out.astype(np.uint16)


def validate_layer_types(text_cfg):
    layer_types = text_cfg["layer_types"]
    if (not isinstance(layer_types, list)
            or len(layer_types) != text_cfg["num_hidden_layers"]
            or not set(layer_types) <= VALID_LAYER_TYPES):
        raise ValueError(f"Unsupported layer_types: {layer_types!r}")
    return layer_types


def metadata(cfg, w, recipe):
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe {recipe}")
    c = cfg["text_config"]
    if (cfg["model_type"] != "qwen4_moe" or c["num_hidden_layers"] != 40 or c["num_experts"] != 256
            or c["hidden_size"] != 2048 or c["ple_layer_ids"] != [2] or c["split_ngram_parts"] != 128):
        raise ValueError("Expected the Clef-2 Qwen4-35B-A3B backbone")
    layer_types = validate_layer_types(c)
    eos_token_id = _require_int(c["eos_token_id"], "eos_token_id")
    image_token_id = _require_int(cfg["image_token_id"], "image_token_id")
    ple = "model.language_model.layers.1.ple.ple_embedding."
    rope = c["rope_parameters"]
    mrope_section = rope["mrope_section"]
    if not isinstance(mrope_section, list) or len(mrope_section) < 3:
        raise ValueError(f"Invalid rope mrope_section {mrope_section!r}")
    shard0 = w[ple + "ngram_embedding.shard_0.weight"]
    if shard0.ndim != 2 or shard0.shape[1] <= 0:
        raise ValueError(f"Invalid PLE embedding shard shape {shard0.shape}")
    ple_width = int(shard0.shape[1])
    expected_heads = (c["ngram_size"] - 1) * c["heads_per_ngram"]
    if "ple_embed_dim" in c and ple_width * expected_heads != c["ple_embed_dim"]:
        raise ValueError(
            f"PLE shard width {ple_width} * {expected_heads} heads != ple_embed_dim {c['ple_embed_dim']}"
        )
    info = {
        "block_count": u32(c["num_hidden_layers"]),
        "context_length": u32(c["max_position_embeddings"]),
        "embedding_length": u32(c["hidden_size"]),
        "embedding_length_per_layer_input": u32(ple_width),
        "expert_count": u32(c["num_experts"]),
        "expert_used_count": u32(c["num_experts_per_tok"]),
        "expert_feed_forward_length": u32(c["moe_intermediate_size"]),
        "expert_shared_feed_forward_length": u32(c["shared_expert_intermediate_size"]),
        "attention.head_count": u32(c["num_attention_heads"]),
        "attention.head_count_kv": u32(c["num_key_value_heads"]),
        "attention.key_length": u32(c["head_dim"]),
        "attention.value_length": u32(c["head_dim"]),
        "attention.layer_norm_rms_epsilon": f32(c["rms_norm_eps"]),
        "attention.recurrent_layers": bool_array([t == "linear_attention" for t in layer_types]),
        "full_attention_interval": u32(c["full_attention_interval"]),
        "attention.indexer.head_count": u32(c["indexer_n_heads"]),
        "attention.indexer.key_length": u32(c["indexer_head_dim"]),
        "attention.indexer.top_k": u32(c["indexer_budget"]),
        "attention.compress_ratios": u32_array(
            [c["indexer_compress_ratio"] if t != "linear_attention" else 0 for t in layer_types]
        ),
        "rope.dimension_count": u32(int(c["head_dim"] * rope["partial_rotary_factor"])),
        "rope.dimension_sections": u32_array(mrope_section),
        "rope.freq_base": f32(rope["rope_theta"]),
        "ssm.group_count": u32(c["linear_num_key_heads"]),
        "ssm.time_step_rank": u32(c["linear_num_value_heads"]),
        "ssm.state_size": u32(c["linear_key_head_dim"]),
        "ssm.conv_kernel": u32(c["linear_conv_kernel_dim"]),
        "ssm.inner_size": u32(c["linear_value_head_dim"] * c["linear_num_value_heads"]),
        "hyper_connection.count": u32(c["hc_count"]),
        "hyper_connection.low_rank": u32(c["hc_lowrank"]),
        "ple.layers": u32_array([i - 1 for i in c["ple_layer_ids"]]),
        "ple.ngram_size": u32(c["ngram_size"]),
        "ple.heads_per_ngram": u32(c["heads_per_ngram"]),
        "ple.conv_kernel": u32(c["ple_conv_kernel_size"]),
        "ple.eos_token_id": u32(eos_token_id),
        "ple.image_token_id": u32(image_token_id),
    }
    for name, source in [("layer_multipliers", "layer_multipliers"),
                         ("head_offsets", "ngram_heads_offsets"),
                         ("head_vocab_sizes", "ngram_heads_vocab_sizes")]:
        data = w[ple + source]
        if data.dtype != np.int64:
            raise ValueError(f"Expected int64 PLE constants for {source}")
        flat = data.reshape(-1)
        if np.any(flat < 0):
            raise ValueError(f"Expected non-negative PLE constants for {source}")
        info["ple." + name] = u64_array(flat.tolist())
    if (len(info["ple.head_offsets"].value) != expected_heads
            or len(info["ple.head_vocab_sizes"].value) != expected_heads):
        raise ValueError("PLE head constants do not match ngram_size * heads_per_ngram")
    return {
        "general.architecture": "qwen4exp",
        "general.type": "model",
        "general.name": "Clef-2",
        "general.quantization_version": u32(2),
        "general.file_type": u32(FILE_TYPES[recipe]),
        "general.quantized_by": "mlx-node",
        "clef.recipe": recipe,
        **{"qwen4exp." + k: v for k, v in info.items()},
    }


def shard1_metadata(base_meta, total_tensors, imatrix=None):
    info = dict(base_meta)
    if imatrix is not None:
        info["quantize.imatrix.file"] = Path(imatrix).name
    info["split.no"] = u16(0)
    info["split.count"] = u16(2)
    info["split.tensors.count"] = i32(total_tensors)
    return info


def shard2_metadata(total_tensors):
    return {
        "split.no": u16(1),
        "split.count": u16(2),
        "split.tensors.count": i32(total_tensors),
    }


def standalone_engram_metadata():
    return {
        "general.architecture": "qwen4exp",
        "general.type": "model",
        "general.name": "Clef-2",
        "general.quantization_version": u32(2),
        "general.quantized_by": "mlx-node",
    }


def mmproj_metadata(cfg):
    vc = cfg.get("vision_config")
    if not isinstance(vc, dict):
        raise ValueError("Missing vision_config for mmproj export")
    if vc.get("deepstack_visual_indexes"):
        raise ValueError("DeepStack vision layers are not supported")
    c = cfg["text_config"]
    num_pos = _require_int(vc["num_position_embeddings"], "num_position_embeddings", 1)
    side = math.isqrt(num_pos)
    if side * side != num_pos:
        raise ValueError(f"Expected perfect-square num_position_embeddings, got {num_pos}")
    depth = _require_int(vc["depth"], "vision depth", 1)
    patch_size = _require_int(vc["patch_size"], "patch_size", 1)
    return {
        "general.architecture": "clip",
        "general.type": "mmproj",
        "general.name": "Clef-2",
        "general.file_type": u32(32),
        "general.quantization_version": u32(2),
        "clip.has_vision_encoder": True,
        "clip.use_gelu": True,
        "clip.projector_type": "qwen3vl_merger",
        "clip.vision.projection_dim": u32(vc["out_hidden_size"]),
        "clip.vision.image_size": u32(side * patch_size),
        "clip.vision.patch_size": u32(patch_size),
        "clip.vision.embedding_length": u32(vc["hidden_size"]),
        "clip.vision.feed_forward_length": u32(vc["intermediate_size"]),
        "clip.vision.block_count": u32(depth),
        "clip.vision.attention.head_count": u32(vc["num_heads"]),
        "clip.vision.spatial_merge_size": u32(vc["spatial_merge_size"]),
        "clip.vision.temporal_patch_size": u32(vc["temporal_patch_size"]),
        "clip.vision.attention.layer_norm_epsilon": f32(c["rms_norm_eps"]),
        "clip.vision.image_mean": f32_array([0.5, 0.5, 0.5]),
        "clip.vision.image_std": f32_array([0.5, 0.5, 0.5]),
        "clip.vision.is_deepstack_layers": bool_array([False] * depth),
    }


def _cat_shape(name, parts):
    if not parts:
        raise ValueError(f"Empty tensor parts for {name}")
    tail = parts[0].shape[1:]
    if not all(t.shape[1:] == tail for t in parts):
        raise ValueError(f"Incompatible parts of {name}")
    return (sum(t.shape[0] for t in parts), *tail)


def _tensor_shape(name, x):
    if isinstance(x, tuple):
        return _cat_shape(name, x)
    return x.shape


def backbone_specs(cfg, w):
    """Yield lazy TensorSpec(name, shape, load) for shard-1 backbone tensors.

    Does NOT perform fancy indexing or FP32 copies until `spec.load()` is called,
    so `layout_of` computes shapes and offsets without paging weights into RAM.
    Excludes `per_layer_token_embd.weight` (shard 2) and `model.visual.*` (mmproj).
    """
    c = cfg["text_config"]
    layer_types = validate_layer_types(c)
    base = "model.language_model."

    t = w[base + "embed_tokens.weight"]
    yield TensorSpec("token_embd.weight", t.shape, lambda t=t: t)
    t = w["lm_head.weight"]
    yield TensorSpec("output.weight", t.shape, lambda t=t: t)

    mixer = base + "hyper_connection_mixer."
    t = w[mixer + "hc_norm.weight"]
    yield TensorSpec("output_hc_norm.weight", t.shape, lambda t=t: fp32(t) + 1)
    for part in ("up", "down"):
        t = w[mixer + f"input_mix_weight_{part}.weight"]
        yield TensorSpec(f"output_hc_{part}.weight", t.shape, lambda t=t: t)

    # GGUF broadcasts K heads in tiled order. Apply the same permutation
    # to V, its gates, convolution, recurrent scalars and output columns.
    kh, vh = c["linear_num_key_heads"], c["linear_num_value_heads"]
    vd = c["linear_value_head_dim"]
    heads = np.arange(vh).reshape(kh, -1).T.flatten()
    rows = (heads[:, None] * vd + np.arange(vd)).flatten()
    qk = 2 * kh * c["linear_key_head_dim"]
    qkv = np.concatenate((np.arange(qk), rows + qk))

    for i, kind in enumerate(layer_types):
        p, g = base + f"layers.{i}.", f"blk.{i}."
        for hf, gg in [("attn", "attn"), ("mlp", "ffn")]:
            hc = p + hf + "_hyper_connection."
            norm = w[hc + "hc_norm.weight"]
            yield TensorSpec(g + f"hc_{gg}_norm.weight", norm.shape, lambda t=norm: fp32(t) + 1)
            up = w[hc + "input_mix_weight_up.weight"]
            yield TensorSpec(g + f"hc_{gg}_up.weight", up.shape, lambda t=up: t)
            down, inject = w[hc + "input_mix_weight_down.weight"], w[hc + "block_inject_weight.weight"]
            name = g + f"hc_{gg}_down_inject.weight"
            yield TensorSpec(name, _cat_shape(name, (down, inject)), lambda a=down, b=inject: (a, b))

        t = w[p + "mlp.gate.weight"]
        yield TensorSpec(g + "ffn_gate_inp.weight", t.shape, lambda t=t: t)
        t = w[p + "mlp.shared_expert_gate.weight"]
        yield TensorSpec(g + "ffn_gate_inp_shexp.weight", (t.size,), lambda t=t: t.reshape(-1))
        for op in ("gate", "down", "up"):
            t = w[p + f"mlp.shared_expert.{op}_proj.weight"]
            yield TensorSpec(g + f"ffn_{op}_shexp.weight", t.shape, lambda t=t: t)

        gate_up = w[p + "mlp.experts.gate_up_proj"]
        if gate_up.ndim < 2 or gate_up.shape[1] % 2:
            raise ValueError(f"Invalid gate_up_proj shape {gate_up.shape} at layer {i}")
        half = gate_up.shape[1] // 2
        split_shape = (gate_up.shape[0], half, *gate_up.shape[2:])
        yield TensorSpec(g + "ffn_gate_exps.weight", split_shape, lambda t=gate_up, h=half: t[:, :h])
        yield TensorSpec(g + "ffn_up_exps.weight", split_shape, lambda t=gate_up, h=half: t[:, h:])
        down_exps = w[p + "mlp.experts.down_proj"]
        yield TensorSpec(g + "ffn_down_exps.weight", down_exps.shape, lambda t=down_exps: t)

        if kind == "linear_attention":
            la = p + "linear_attn."
            qkv_w, z_w = w[la + "in_proj_qkv.weight"], w[la + "in_proj_z.weight"]
            if qkv_w.shape[0] != len(qkv) or z_w.shape[0] != len(rows):
                raise ValueError(f"Invalid GDN qkv/z shape at layer {i}: {qkv_w.shape}, {z_w.shape}")
            name = g + "attn_qkv_gate.weight"
            yield TensorSpec(name, _cat_shape(name, (qkv_w, z_w)), lambda a=qkv_w, b=z_w: (a[qkv], b[rows]))

            b_w, a_w = w[la + "in_proj_b.weight"], w[la + "in_proj_a.weight"]
            if b_w.shape[0] != len(heads) or a_w.shape[0] != len(heads):
                raise ValueError(f"Invalid GDN beta/alpha shape at layer {i}: {b_w.shape}, {a_w.shape}")
            name = g + "ssm_beta_alpha.weight"
            yield TensorSpec(name, _cat_shape(name, (b_w, a_w)), lambda b=b_w, a=a_w: (b[heads], a[heads]))

            conv = w[la + "conv1d.weight"]
            if conv.ndim != 3 or conv.shape[0] != len(qkv) or conv.shape[1] != 1:
                raise ValueError(f"Invalid GDN conv1d shape {conv.shape} at layer {i}")
            yield TensorSpec(g + "ssm_conv1d.weight", (conv.shape[0], conv.shape[2]), lambda t=conv: t[qkv, 0, :])

            a_log = w[la + "A_log"]
            if a_log.shape != (len(heads),):
                raise ValueError(f"Invalid GDN A_log shape {a_log.shape} at layer {i}")
            yield TensorSpec(g + "ssm_a", a_log.shape, lambda t=a_log: -np.exp(fp32(t[heads])))

            dt_bias = w[la + "dt_bias"]
            if dt_bias.shape != (len(heads),):
                raise ValueError(f"Invalid GDN dt_bias shape {dt_bias.shape} at layer {i}")
            yield TensorSpec(g + "ssm_dt.bias", dt_bias.shape, lambda t=dt_bias: t[heads])

            ssm_norm = w[la + "norm.weight"]
            yield TensorSpec(g + "ssm_norm.weight", ssm_norm.shape, lambda t=ssm_norm: t)

            out_w = w[la + "out_proj.weight"]
            if out_w.ndim != 2 or out_w.shape[1] != len(rows):
                raise ValueError(f"Invalid GDN out_proj shape {out_w.shape} at layer {i}")
            yield TensorSpec(g + "ssm_out.weight", out_w.shape, lambda t=out_w: t[:, rows])
        else:
            attn = p + "self_attn."
            split = c["indexer_n_heads"] * c["indexer_head_dim"]
            index = w[attn + "indexer.index_qk_proj.weight"]
            if index.ndim < 2 or index.shape[0] <= split:
                raise ValueError(f"Invalid indexer.index_qk_proj shape {index.shape} at layer {i}")
            for op in ("q", "k"):
                if op == "q":
                    yield TensorSpec(g + "indexer.q_proj.weight", (split, *index.shape[1:]),
                                     lambda t=index, s=split: t[:s])
                else:
                    yield TensorSpec(g + "indexer.k_proj.weight", (index.shape[0] - split, *index.shape[1:]),
                                     lambda t=index, s=split: t[s:])
                idx_norm = w[attn + f"indexer.{op}_layernorm.weight"]
                yield TensorSpec(g + f"indexer.{op}_norm.weight", idx_norm.shape, lambda t=idx_norm: fp32(t) + 1)
                attn_norm = w[attn + f"{op}_norm.weight"]
                yield TensorSpec(g + f"attn_{op}_norm.weight", attn_norm.shape, lambda t=attn_norm: fp32(t) + 1)
            for op in ("q", "k", "v", "o"):
                out_name = "output" if op == "o" else op
                t = w[attn + op + "_proj.weight"]
                yield TensorSpec(g + f"attn_{out_name}.weight", t.shape, lambda t=t: t)

        if i + 1 in c["ple_layer_ids"]:
            for part in ("key", "value"):
                t = w[p + f"ple.{part}_proj.weight"]
                yield TensorSpec(g + f"ple_{part}.weight", t.shape, lambda t=t: t)
            for part in ("key", "query", "conv"):
                t = w[p + f"ple.norm_{part}.weight"]
                yield TensorSpec(g + f"ple_norm_{part}.weight", t.shape, lambda t=t: fp32(t) + 1)
            conv = w[p + "ple.conv1d.weight"]
            if conv.ndim != 3 or conv.shape[1] != 1:
                raise ValueError(f"Invalid PLE conv1d shape {conv.shape} at layer {i}")
            yield TensorSpec(g + "ple_conv1d.weight", (conv.shape[0], conv.shape[2]), lambda t=conv: t[:, 0, :])


def engram_spec(cfg, w):
    """Return lazy TensorSpec for shard-2 / standalone `per_layer_token_embd.weight`."""
    c = cfg["text_config"]
    ple_layer = c["ple_layer_ids"][0] - 1
    prefix = f"model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding."
    shards = tuple(w[prefix + f"shard_{i}.weight"] for i in range(c["split_ngram_parts"]))
    shape = _cat_shape("per_layer_token_embd.weight", shards)
    if len(shape) != 2:
        raise ValueError(f"Expected 2D PLE embedding shards, got shape {shape}")
    return TensorSpec("per_layer_token_embd.weight", shape, lambda s=shards: s)


def projection_specs(cfg, w):
    """Yield all LLM TensorSpecs: shard-1 backbone followed by `per_layer_token_embd.weight`."""
    yield from backbone_specs(cfg, w)
    yield engram_spec(cfg, w)


def projections(cfg, w):
    """Yield materialized (name, array or tuple of consecutive row ranges) for LLM tensors."""
    for spec in projection_specs(cfg, w):
        yield spec.name, spec.load()


def mmproj_specs(cfg, w):
    """Yield lazy TensorSpecs for all `clip` (`qwen3vl_merger`) vision tensors.

    Validates that every `model.visual.*` key in `w` is mapped and that no
    expected vision tensor for `vision_config.depth` is missing.
    """
    vc = cfg.get("vision_config")
    visual_keys = {k for k in w if k.startswith("model.visual.")}
    if not isinstance(vc, dict):
        if visual_keys:
            raise ValueError("Checkpoint contains model.visual.* tensors without vision_config")
        raise ValueError("Missing vision_config for mmproj export")
    depth = _require_int(vc["depth"], "vision depth", 1)

    expected = {"model.visual.patch_embed.proj.weight"}
    expected.update(hf_key for hf_key, _ in _VISION_STATIC_MAP)
    for n in range(depth):
        for hf_sub, _ in _VISION_BLOCK_MAP:
            for suffix in ("weight", "bias"):
                expected.add(f"model.visual.blocks.{n}.{hf_sub}.{suffix}")

    unknown = visual_keys - expected
    if unknown:
        raise ValueError(f"Unknown visual tensors: {sorted(unknown)}")
    missing = expected - visual_keys
    if missing:
        raise ValueError(f"Missing visual tensors: {sorted(missing)}")

    patch = w["model.visual.patch_embed.proj.weight"]
    if patch.ndim != 5 or patch.shape[2] != 2:
        raise ValueError(
            f"Expected 5D model.visual.patch_embed.proj.weight with shape[2] == 2, got {patch.shape}"
        )
    patch_4d = (patch.shape[0], patch.shape[1], patch.shape[3], patch.shape[4])
    yield TensorSpec("v.patch_embd.weight", patch_4d, lambda t=patch: t[:, :, 0])
    yield TensorSpec("v.patch_embd.weight.1", patch_4d, lambda t=patch: t[:, :, 1])

    for hf_key, gg_name in _VISION_STATIC_MAP:
        t = w[hf_key]
        yield TensorSpec(gg_name, t.shape, lambda t=t: t)

    for n in range(depth):
        for hf_sub, gg_sub in _VISION_BLOCK_MAP:
            for suffix in ("weight", "bias"):
                t = w[f"model.visual.blocks.{n}.{hf_sub}.{suffix}"]
                yield TensorSpec(f"v.blk.{n}.{gg_sub}.{suffix}", t.shape, lambda t=t: t)


def mmproj_projections(cfg, w):
    """Yield materialized (gguf_name, array) for all `mmproj-BF16.gguf` tensors."""
    for spec in mmproj_specs(cfg, w):
        yield spec.name, spec.load()


def text(s):
    data = s.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _encode_meta_value(value):
    if isinstance(value, MetaValue):
        kind = value.kind
        if kind == GGUF_ARR:
            elem = value.elem
            items = value.value
            prefix = struct.pack("<IIQ", GGUF_ARR, elem, len(items))
            if elem == GGUF_BOOL:
                return prefix + bytes(1 if x else 0 for x in items)
            if elem == GGUF_STR:
                return prefix + b"".join(text(x) for x in items)
            if elem in _SCALAR_FMT:
                return prefix + struct.pack(f"<{len(items)}{_SCALAR_FMT[elem]}", *items)
            raise ValueError(f"Unsupported GGUF array element type {elem}")
        if kind == GGUF_BOOL:
            return struct.pack("<IB", GGUF_BOOL, 1 if value.value else 0)
        if kind == GGUF_STR:
            return struct.pack("<I", GGUF_STR) + text(value.value)
        if kind in _SCALAR_FMT:
            return struct.pack(f"<I{_SCALAR_FMT[kind]}", kind, value.value)
        raise ValueError(f"Unsupported GGUF value type {kind}")
    if isinstance(value, (bool, np.bool_)):
        return struct.pack("<IB", GGUF_BOOL, 1 if value else 0)
    if isinstance(value, str):
        return struct.pack("<I", GGUF_STR) + text(value)
    if isinstance(value, (float, np.floating)):
        return struct.pack("<If", GGUF_F32, _require_f32(value))
    if isinstance(value, (int, np.integer)):
        return struct.pack("<II", GGUF_U32, _require_int(value, "u32"))
    if isinstance(value, list):
        if not value:
            raise ValueError("Empty list metadata requires an explicit typed array helper")
        if all(isinstance(v, (bool, np.bool_)) for v in value):
            return _encode_meta_value(bool_array(value))
        if all(isinstance(v, (float, np.floating)) for v in value):
            return _encode_meta_value(f32_array(value))
        if all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in value):
            return _encode_meta_value(u64_array(value))
        raise ValueError(f"Unsupported list metadata value: {value!r}")
    raise ValueError(f"Unsupported metadata value: {value!r}")


def header(meta, layout):
    data = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(layout), len(meta)))
    for name, value in meta.items():
        data.extend(text(name))
        data.extend(_encode_meta_value(value))
    for name, (shape, kind, offset) in layout.items():
        data.extend(text(name))
        data.extend(struct.pack(f"<I{len(shape)}QIQ", len(shape), *reversed(shape), kind, offset))
    return data + bytes(-len(data) % 32)


def _read_exact(f, n):
    buf = f.read(n)
    if len(buf) != n:
        raise ValueError("Truncated GGUF header")
    return buf


def _read_gguf_string(f):
    n, = struct.unpack("<Q", _read_exact(f, 8))
    if n > 100_000_000:
        raise ValueError(f"GGUF string length too large: {n}")
    return _read_exact(f, n).decode("utf-8")


def _read_gguf_value(f, vtype):
    if vtype == GGUF_BOOL:
        return bool(_read_exact(f, 1)[0])
    if vtype == GGUF_STR:
        return _read_gguf_string(f)
    if vtype in _SCALAR_FMT:
        fmt = "<" + _SCALAR_FMT[vtype]
        return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]
    if vtype == GGUF_ARR:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if count > 100_000_000:
            raise ValueError(f"GGUF array length too large: {count}")
        return (elem_type, [_read_gguf_value(f, elem_type) for _ in range(count)])
    raise ValueError(f"Unsupported GGUF metadata value type {vtype}")


def read_gguf_header_typed(f):
    """Parse a GGUF v3 header from binary stream `f`, preserving KV wire types."""
    magic, version, tensor_count, kv_count = struct.unpack("<4sIQQ", _read_exact(f, 24))
    if magic != b"GGUF" or version != 3:
        raise ValueError(f"Unsupported GGUF header: magic={magic!r}, version={version}")
    typed_kvs = {}
    for _ in range(kv_count):
        key = _read_gguf_string(f)
        vtype, = struct.unpack("<I", _read_exact(f, 4))
        val = _read_gguf_value(f, vtype)
        typed_kvs[key] = (vtype, val)
    tensors = []
    for _ in range(tensor_count):
        name = _read_gguf_string(f)
        ndims, = struct.unpack("<I", _read_exact(f, 4))
        if not 1 <= ndims <= 8:
            raise ValueError(f"Invalid GGUF tensor ndims {ndims} for {name}")
        dims = struct.unpack(f"<{ndims}Q", _read_exact(f, 8 * ndims))
        ttype, offset = struct.unpack("<IQ", _read_exact(f, 12))
        tensors.append((name, dims, ttype, offset))
    alignment = 32
    if "general.alignment" in typed_kvs:
        align_val = typed_kvs["general.alignment"][1]
        if isinstance(align_val, bool) or not isinstance(align_val, int) or align_val <= 0:
            raise ValueError(f"Invalid general.alignment {align_val!r}")
        alignment = align_val
    pos = f.tell()
    data_offset = pos + (-pos % alignment)
    return typed_kvs, tensors, data_offset


def read_gguf_header(path):
    """Parse a GGUF v3 file header into `(kvs, tensors, data_offset)`."""
    with Path(path).open("rb") as f:
        typed_kvs, tensors, data_offset = read_gguf_header_typed(f)
    kvs = {k: (v[1] if t == GGUF_ARR else v) for k, (t, v) in typed_kvs.items()}
    return kvs, tensors, data_offset


def layout_of(items, recipe=None, *, type_fn=None):
    """Compute `{name: (shape, kind, offset)}` without materializing lazy TensorSpecs."""
    if type_fn is None:
        if recipe is None:
            raise ValueError("Provide either recipe or type_fn")
        type_fn = lambda name: quant_type(recipe, name)
    layout = {}
    offset = 0
    for item in items:
        if isinstance(item, TensorSpec):
            name, shape = item.name, item.shape
        else:
            name, x = item
            shape = _tensor_shape(name, x)
        kind = type_fn(name)
        block, size = BLOCKS[kind]
        if name in layout or not 1 <= len(shape) <= 4 or min(shape) < 1 or shape[-1] % block:
            raise ValueError(f"Invalid GGUF tensor {name} {shape}")
        layout[name] = shape, kind, offset
        offset += math.prod(shape) // block * size
        offset += -offset % 32
    return layout


def importance(path):
    # llama.cpp GGUF imatrix stores per-channel sums of squares and a
    # count per expert. Zero-count experts get uniform weights.
    import gguf
    tensors = {t.name: t.data for t in gguf.GGUFReader(str(path)).tensors}
    result = {}
    for name, values in tensors.items():
        if name.endswith(".in_sum2"):
            key = name.removesuffix(".in_sum2")
            counts_key = key + ".counts"
            if counts_key not in tensors:
                raise ValueError(f"Missing importance counts tensor {counts_key}")
            counts = tensors[counts_key].reshape(-1, 1)
            if len(counts) == 0 or values.size % len(counts):
                raise ValueError(f"Incompatible importance counts shape for {key}")
            values = values.reshape(len(counts), -1)
            weights = np.divide(
                values.astype(np.float32, copy=False),
                counts.astype(np.float32, copy=False),
                out=np.ones_like(values, dtype=np.float32),
                where=counts > 0,
            )
            if not np.all(np.isfinite(weights)) or np.any(weights < 0):
                raise ValueError(f"Invalid importance weights for {key}")
            result[key] = np.ascontiguousarray(weights, dtype=np.float32)
    return result


def validate_imatrix(matrices, layout):
    """Verify at least one tensor matches and every matched tensor has exact shape."""
    matched = matrices.keys() & layout.keys()
    if not matched:
        raise ValueError("No matching GGUF importance tensors")
    for name in sorted(matched):
        shape, _, _ = layout[name]
        planes = shape[0] if len(shape) == 3 else 1
        expected = (planes, shape[-1])
        actual = matrices[name].shape
        if actual != expected:
            raise ValueError(
                f"Incompatible imatrix shape {actual} for {name} {shape} (expected {expected})"
            )


def find_ggml_base_library():
    library = os.environ.get("GGML_BASE_LIBRARY") or ctypes.util.find_library("ggml-base")
    if not library and sys.platform == "darwin":
        for candidate in ("/opt/homebrew/lib/libggml-base.dylib", "/usr/local/lib/libggml-base.dylib"):
            if os.path.isfile(candidate):
                return candidate
    return library


def quantizer():
    library = find_ggml_base_library()
    if not library:
        raise RuntimeError("Set GGML_BASE_LIBRARY to llama.cpp's libggml-base shared library")
    lib = ct.CDLL(library)
    quant = lib.ggml_quantize_chunk
    quant.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_void_p]
    quant.restype = ct.c_size_t
    lib.ggml_type_size.argtypes = [ct.c_int]
    lib.ggml_type_size.restype = ct.c_size_t
    lib.ggml_blck_size.argtypes = [ct.c_int]
    lib.ggml_blck_size.restype = ct.c_int64
    for kind, (block, size) in BLOCKS.items():
        if lib.ggml_type_size(kind) != size or lib.ggml_blck_size(kind) != block:
            raise ValueError("Incompatible ggml block format")
    init = getattr(lib, "ggml_quantize_init", None)
    if init is not None:
        init.argtypes = [ct.c_int]
        init.restype = None
        for kind in BLOCKS:
            init(kind)

    def encode(job):
        x, kind, imatrix = job
        if kind == BF16 and x.dtype == np.uint16:
            return np.ascontiguousarray(x)
        data = np.ascontiguousarray(fp32(x))
        width = data.shape[-1]
        block, size = BLOCKS[kind]
        if not width or width % block or (imatrix is not None and imatrix.shape != (width,)):
            raise ValueError("Misaligned quantizer input")
        if imatrix is not None and (imatrix.dtype != np.float32 or not imatrix.flags["C_CONTIGUOUS"]):
            imatrix = np.ascontiguousarray(imatrix, dtype=np.float32)
        out = np.empty(data.size // block * size, dtype=np.uint8)
        written = quant(
            kind, data.ctypes.data, out.ctypes.data, 0, data.size // width, width,
            None if imatrix is None else imatrix.ctypes.data,
        )
        if written != out.nbytes:
            raise ValueError("Invalid ggml quantizer output size")
        return out
    return encode


def encode_dense(job):
    """Pure-NumPy encoder for dense F32/BF16 tensors (used by `mmproj-BF16.gguf`)."""
    x, kind, imatrix = job
    if imatrix is not None:
        raise ValueError("Dense encoder does not accept imatrix weights")
    if kind == F32:
        return np.ascontiguousarray(fp32(x)).ravel().view(np.uint8)
    if kind == BF16:
        if x.dtype == np.uint16:
            return np.ascontiguousarray(x).ravel().view(np.uint8)
        return _f32_to_bf16(x).ravel().view(np.uint8)
    raise ValueError(f"Unsupported dense tensor type {kind}")


def jobs(x, kind, weights):
    # Gate/up slices are strided across experts. Never flatten the entire bank.
    for part in x if isinstance(x, tuple) else (x,):
        planes = part if part.ndim == 3 else (part,)
        if weights is not None and weights.shape != (len(planes), part.shape[-1]):
            raise ValueError(f"Incompatible imatrix shape {weights.shape} for {part.shape}")
        for i, plane in enumerate(planes):
            rows = plane.reshape(-1, plane.shape[-1])
            step = max(1, (1 << 20) // rows.shape[-1])
            for start in range(0, len(rows), step):
                yield rows[start:start + step], kind, None if weights is None else weights[i]


def write_gguf_specs(path, info, specs, layout, encode, matrices=None, label="", workers=None):
    matrices = matrices or {}
    if workers is None:
        workers = min(16, os.cpu_count() or 1)
    with Path(path).open("xb") as f, ThreadPoolExecutor(workers) as pool:
        f.write(header(info, layout))
        base = f.tell()
        for spec in specs:
            shape, kind, offset = layout[spec.name]
            if shape != spec.shape:
                raise ValueError(f"Layout shape mismatch for {spec.name}: {shape} != {spec.shape}")
            if f.tell() != base + offset:
                raise ValueError(f"Offset mismatch for {spec.name}")
            if label and spec.name.endswith(".ffn_gate_exps.weight"):
                print(f"{label}  {spec.name}  {offset / 1e9:.2f} GB written", flush=True)
            elif label and spec.name == "per_layer_token_embd.weight":
                block_v, block_b = BLOCKS[kind]
                print(f"{label}  {spec.name}  ({math.prod(shape) // block_v * block_b / 1e9:.2f} GB)", flush=True)
            x = spec.load()
            actual_shape = _tensor_shape(spec.name, x)
            if actual_shape != shape:
                raise ValueError(f"Materialized shape mismatch for {spec.name}: {actual_shape} != {shape}")
            # Bound outstanding FP32 conversions and packed output to two
            # batches per worker even on Python versions before 3.14.
            queue = jobs(x, kind, matrices.get(spec.name))
            while batch := list(islice(queue, workers * 2)):
                for chunk in pool.map(encode, batch):
                    f.write(chunk)
            block, size = BLOCKS[kind]
            if f.tell() != base + offset + math.prod(shape) // block * size:
                raise ValueError(f"Size mismatch for {spec.name}")
            f.write(bytes(-f.tell() % 32))


def write_mmproj(path, cfg, weights):
    info = mmproj_metadata(cfg)
    specs = list(mmproj_specs(cfg, weights))
    layout = layout_of(specs, type_fn=mmproj_quant_type)
    write_gguf_specs(path, info, specs, layout, encode_dense)


def validate_mmproj_file(path, expected_proj_dim=None):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Missing mmproj file: {path}")
    kvs, tensors, data_offset = read_gguf_header(path)
    if (kvs.get("general.architecture") != "clip"
            or kvs.get("clip.has_vision_encoder") is not True
            or kvs.get("clip.projector_type") != "qwen3vl_merger"):
        raise ValueError(f"Not a Qwen3-VL mmproj GGUF: {path}")
    split_count = kvs.get("split.count", 1)
    split_no = kvs.get("split.no", 0)
    if (isinstance(split_count, bool) or split_count != 1
            or isinstance(split_no, bool) or split_no != 0):
        raise ValueError(f"Split mmproj GGUF is not supported: {path}")
    if expected_proj_dim is not None and kvs.get("clip.vision.projection_dim") != expected_proj_dim:
        raise ValueError(
            f"mmproj projection_dim {kvs.get('clip.vision.projection_dim')} != expected {expected_proj_dim}"
        )
    deepstack = kvs.get("clip.vision.is_deepstack_layers")
    if deepstack is not None and any(deepstack):
        raise ValueError(f"DeepStack mmproj is not supported: {path}")
    if not tensors:
        raise ValueError(f"mmproj GGUF contains no tensors: {path}")
    file_size = path.stat().st_size
    for name, dims, ttype, offset in tensors:
        if ttype not in (F32, F16, BF16):
            raise ValueError(f"Unsupported mmproj tensor type {ttype} for {name}")
        if not dims or min(dims) <= 0:
            raise ValueError(f"Invalid mmproj tensor dims {dims} for {name}")
        block, size = BLOCKS[ttype]
        end = data_offset + offset + math.prod(dims) // block * size
        if end > file_size:
            raise ValueError(f"Truncated mmproj tensor {name} in {path}")


def write_standalone_engram_from_shard2(shard2_path, out_path):
    """Derive a standalone engram `.gguf_file` from shard 2 by swapping only the GGUF header."""
    shard2_path = Path(shard2_path)
    out_path = Path(out_path)
    if out_path.exists():
        raise ValueError(f"Output engram file already exists: {out_path}")
    _, tensors, data_offset = read_gguf_header(shard2_path)
    if len(tensors) != 1:
        raise ValueError(f"Expected 1 tensor in shard 2, found {len(tensors)}")
    name, dims, kind, offset = tensors[0]
    if name != "per_layer_token_embd.weight":
        raise ValueError(f"Expected per_layer_token_embd.weight in shard 2, found {name}")
    if kind not in (F32, F16, BF16, Q8, IQ4NL):
        raise ValueError(f"Unsupported engram tensor type {kind}")
    if len(dims) != 2 or min(dims) <= 0:
        raise ValueError(f"Invalid engram tensor dims {dims}")
    shape = tuple(reversed(dims))
    block, size = BLOCKS[kind]
    if shape[-1] % block:
        raise ValueError(f"Misaligned engram width {shape[-1]} for type {kind}")
    payload_bytes = math.prod(shape) // block * size
    src_start = data_offset + offset
    if src_start + payload_bytes > shard2_path.stat().st_size:
        raise ValueError(f"Truncated shard 2 file: {shard2_path}")
    meta = standalone_engram_metadata()
    layout = {name: (shape, kind, 0)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".clef2-engram-", dir=out_path.parent) as tmp:
        stage = Path(tmp) / out_path.name
        with shard2_path.open("rb") as src, stage.open("xb") as dst:
            dst.write(header(meta, layout))
            src.seek(src_start)
            remaining = payload_bytes
            chunk_size = 16 << 20
            while remaining:
                buf = src.read(min(chunk_size, remaining))
                if not buf:
                    raise ValueError(f"Unexpected EOF while copying {shard2_path}")
                dst.write(buf)
                remaining -= len(buf)
            dst.write(bytes(-dst.tell() % 32))
        stage.rename(out_path)


def convert_engram_only(root, out_path, engram_type="Q8_0", imatrix=None):
    """Quantize only `per_layer_token_embd.weight` into a standalone engram `.gguf_file`."""
    if engram_type not in ENGRAM_TYPES:
        raise ValueError(f"Unsupported engram type {engram_type}; choose from {tuple(ENGRAM_TYPES)}")
    root = Path(root)
    out_path = Path(out_path)
    if out_path.exists():
        raise ValueError(f"Output engram file already exists: {out_path}")
    cfg = json.loads((root / "config.json").read_text())
    weights = checkpoint(root)
    metadata(cfg, weights, "UD-Q6_K")
    kind = ENGRAM_TYPES[engram_type]
    spec = engram_spec(cfg, weights)
    layout = layout_of([spec], type_fn=lambda _: kind)
    matrices = {}
    if imatrix is not None:
        matrices = importance(Path(imatrix))
        validate_imatrix(matrices, layout)
    encode = quantizer()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".clef2-engram-", dir=out_path.parent) as tmp:
        stage = Path(tmp) / out_path.name
        write_gguf_specs(
            stage, standalone_engram_metadata(), [spec], layout, encode,
            matrices=matrices, label=f"engram-{engram_type}",
        )
        stage.rename(out_path)


def convert(root, output, recipe, imatrix=None, *, skip_mmproj=False, mmproj_path=None, standalone_engram=None):
    root = Path(root)
    output = Path(output)
    if output.exists():
        raise ValueError("Choose a new output directory for the Clef-2 bundle")
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe {recipe}")
    if skip_mmproj and mmproj_path is not None:
        raise ValueError("Cannot combine --skip-mmproj and --mmproj-path")
    if standalone_engram is not None:
        standalone_engram = Path(standalone_engram)
        if standalone_engram.exists():
            raise ValueError(f"Output engram file already exists: {standalone_engram}")

    cfg = json.loads((root / "config.json").read_text())
    required = ["config.json", "joint_head_config.json", "joint_head.safetensors", "tokenizer_config.json"]
    for name in required:
        if not (root / name).is_file():
            raise ValueError(f"Missing required Clef-2 asset: {name}")
    tokenizer = root / "tiktoken.model"
    if not tokenizer.is_file() and (root / "tokenizer.json").is_file():
        tokenizer = root / "tokenizer.json"
    if not tokenizer.is_file() and os.environ.get("MLX_CLEF2_TIKTOKEN_PATH"):
        tokenizer = Path(os.environ["MLX_CLEF2_TIKTOKEN_PATH"])
    if not tokenizer.is_file():
        raise ValueError("Missing tiktoken.model. Complete the download or set MLX_CLEF2_TIKTOKEN_PATH.")
    optional = [
        "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
        "generation_config.json", "LICENSE", "README.md",
    ]

    if mmproj_path is not None:
        mmproj_path = Path(mmproj_path)
        validate_mmproj_file(mmproj_path, expected_proj_dim=cfg["text_config"]["hidden_size"])

    weights = checkpoint(root)
    base_meta = metadata(cfg, weights, recipe)
    s1_specs = list(backbone_specs(cfg, weights))
    s2_spec = engram_spec(cfg, weights)
    s1_layout = layout_of(s1_specs, recipe)
    s2_layout = layout_of([s2_spec], recipe)
    total_tensors = len(s1_layout) + len(s2_layout)
    s1_meta = shard1_metadata(base_meta, total_tensors, imatrix=imatrix)
    s2_meta = shard2_metadata(total_tensors)

    export_mmproj = (
        not skip_mmproj
        and mmproj_path is None
        and (cfg.get("vision_config") is not None or any(k.startswith("model.visual.") for k in weights))
    )
    if export_mmproj:
        mm_meta = mmproj_metadata(cfg)
        mm_specs = list(mmproj_specs(cfg, weights))
        mm_layout = layout_of(mm_specs, type_fn=mmproj_quant_type)

    matrices = {}
    if imatrix is not None:
        imatrix = Path(imatrix)
        matrices = importance(imatrix)
        validate_imatrix(matrices, {**s1_layout, **s2_layout})

    encode = quantizer()

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".clef2-", dir=output.parent) as tmp:
        stage = Path(tmp) / output.name
        stage.mkdir()
        for name in required + [n for n in optional if (root / n).is_file()]:
            shutil.copyfile(root / name, stage / name)
        shutil.copyfile(
            tokenizer,
            stage / ("tokenizer.json" if tokenizer == root / "tokenizer.json" else "tiktoken.model"),
        )
        write_gguf_specs(
            stage / f"Clef-2-{recipe}-00001-of-00002.gguf",
            s1_meta, s1_specs, s1_layout, encode, matrices=matrices, label=recipe,
        )
        write_gguf_specs(
            stage / f"Clef-2-{recipe}-00002-of-00002.gguf",
            s2_meta, [s2_spec], s2_layout, encode, matrices=matrices, label=recipe,
        )
        if mmproj_path is not None:
            shutil.copyfile(mmproj_path, stage / "mmproj-BF16.gguf")
        elif export_mmproj:
            write_gguf_specs(stage / "mmproj-BF16.gguf", mm_meta, mm_specs, mm_layout, encode_dense)
        stage.rename(output)

    if standalone_engram is not None:
        write_standalone_engram_from_shard2(
            output / f"Clef-2-{recipe}-00002-of-00002.gguf", standalone_engram
        )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="Input HF Clef-2 checkpoint directory")
    parser.add_argument("output", nargs="?", type=Path, help="Output Clef-2 GGUF bundle directory")
    parser.add_argument("recipe", nargs="?", choices=RECIPES, help="Quantization recipe")
    parser.add_argument("--imatrix", type=Path, help="GGUF importance matrix file")
    parser.add_argument("--skip-mmproj", action="store_true", help="Do not write mmproj-BF16.gguf")
    parser.add_argument("--mmproj-path", type=Path, help="Reuse an existing mmproj-BF16.gguf")
    parser.add_argument(
        "--engram-only", type=Path,
        help="Quantize only per_layer_token_embd.weight to a standalone engram GGUF file at this path",
    )
    parser.add_argument(
        "--engram-type", choices=tuple(ENGRAM_TYPES), default="Q8_0",
        help="Quantization type for --engram-only (default: Q8_0)",
    )
    parser.add_argument(
        "--standalone-engram", type=Path,
        help="Derive a standalone engram GGUF file (no split.*) from shard 2 at this path",
    )
    parser.add_argument(
        "--from-shard2", type=Path,
        help="Derive --standalone-engram directly from an existing shard-2 GGUF (header swap only)",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.skip_mmproj and args.mmproj_path is not None:
        parser.error("--skip-mmproj and --mmproj-path are mutually exclusive")
    if args.from_shard2 is not None:
        if args.standalone_engram is None:
            parser.error("--from-shard2 requires --standalone-engram <out_path>")
        if (args.engram_only is not None or args.input is not None or args.output is not None
                or args.recipe is not None or args.imatrix is not None
                or args.skip_mmproj or args.mmproj_path is not None):
            parser.error("--from-shard2 cannot be combined with conversion arguments")
        write_standalone_engram_from_shard2(args.from_shard2, args.standalone_engram)
        return
    if args.engram_only is not None:
        if args.input is None or args.output is not None or args.recipe is not None:
            parser.error("--engram-only takes only <input> and --engram-only <out_path>")
        if args.standalone_engram is not None or args.skip_mmproj or args.mmproj_path is not None:
            parser.error("--engram-only cannot be combined with bundle/mmproj options")
        convert_engram_only(args.input, args.engram_only, args.engram_type, args.imatrix)
        return
    if args.input is None or args.output is None or args.recipe is None:
        parser.error("Expected positional arguments: input output recipe")
    convert(
        args.input, args.output, args.recipe, args.imatrix,
        skip_mmproj=args.skip_mmproj,
        mmproj_path=args.mmproj_path,
        standalone_engram=args.standalone_engram,
    )


if __name__ == "__main__":
    main()
