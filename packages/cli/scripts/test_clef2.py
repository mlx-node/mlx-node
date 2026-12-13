"""Run with pytest packages/cli/scripts/test_clef2.py or python -m unittest."""
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clef2 as c


def _bf16(values):
    arr = np.asarray(values, dtype=np.float32)
    return (arr.view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def _clef2_config(layer_types=None):
    if layer_types is None:
        layer_types = [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
            for i in range(40)
        ]
    return {
        "model_type": "qwen4_moe",
        "image_token_id": 248056,
        "text_config": {
            "num_hidden_layers": len(layer_types),
            "max_position_embeddings": 1048576,
            "hidden_size": 2048,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "layer_types": layer_types,
            "rope_parameters": {
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
                "rope_theta": 10000000,
            },
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ple_conv_kernel_size": 4,
            "split_ngram_parts": 128,
            "eos_token_id": 248044,
        },
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 27,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
    }


def _ple_metadata_weights(ple_width=128, heads=16):
    ple = "model.language_model.layers.1.ple.ple_embedding."
    sizes = np.arange(1000, 1000 + heads, dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(sizes[:-1]))).astype(np.int64)
    return {
        ple + "layer_multipliers": np.array([23703573157769, 20109073645365, 8052911324071], dtype=np.int64),
        ple + "ngram_heads_offsets": offsets,
        ple + "ngram_heads_vocab_sizes": sizes,
        ple + "ngram_embedding.shard_0.weight": np.zeros((4, ple_width), dtype=np.uint16),
    }


def _vision_weights(depth=27, hidden=16, inter=32, out_dim=2048):
    merge_dim = hidden * 4
    w = {
        "model.visual.patch_embed.proj.weight": _bf16(
            np.arange(hidden * 3 * 2 * 4 * 4, dtype=np.float32).reshape(hidden, 3, 2, 4, 4) / 100.0
        ),
        "model.visual.patch_embed.proj.bias": _bf16(np.ones((hidden,), dtype=np.float32)),
        "model.visual.pos_embed.weight": _bf16(np.ones((16, hidden), dtype=np.float32)),
        "model.visual.merger.norm.weight": _bf16(np.ones((hidden,), dtype=np.float32)),
        "model.visual.merger.norm.bias": _bf16(np.zeros((hidden,), dtype=np.float32)),
        "model.visual.merger.linear_fc1.weight": _bf16(np.ones((merge_dim, merge_dim), dtype=np.float32)),
        "model.visual.merger.linear_fc1.bias": _bf16(np.zeros((merge_dim,), dtype=np.float32)),
        "model.visual.merger.linear_fc2.weight": _bf16(np.ones((out_dim, merge_dim), dtype=np.float32)),
        "model.visual.merger.linear_fc2.bias": _bf16(np.zeros((out_dim,), dtype=np.float32)),
    }
    for n in range(depth):
        p = f"model.visual.blocks.{n}."
        w[p + "attn.qkv.weight"] = _bf16(np.ones((3 * hidden, hidden), dtype=np.float32))
        w[p + "attn.qkv.bias"] = _bf16(np.zeros((3 * hidden,), dtype=np.float32))
        w[p + "attn.proj.weight"] = _bf16(np.ones((hidden, hidden), dtype=np.float32))
        w[p + "attn.proj.bias"] = _bf16(np.zeros((hidden,), dtype=np.float32))
        w[p + "mlp.linear_fc1.weight"] = _bf16(np.ones((inter, hidden), dtype=np.float32))
        w[p + "mlp.linear_fc1.bias"] = _bf16(np.zeros((inter,), dtype=np.float32))
        w[p + "mlp.linear_fc2.weight"] = _bf16(np.ones((hidden, inter), dtype=np.float32))
        w[p + "mlp.linear_fc2.bias"] = _bf16(np.zeros((hidden,), dtype=np.float32))
        w[p + "norm1.weight"] = _bf16(np.ones((hidden,), dtype=np.float32))
        w[p + "norm1.bias"] = _bf16(np.zeros((hidden,), dtype=np.float32))
        w[p + "norm2.weight"] = _bf16(np.ones((hidden,), dtype=np.float32))
        w[p + "norm2.bias"] = _bf16(np.zeros((hidden,), dtype=np.float32))
    return w


def _tiny_llm_fixture():
    """Small 3-layer LLM fixture with linear, linear+PLE(128 shards), and qwen_sparse_attention."""
    cfg = {
        "model_type": "qwen4_moe",
        "image_token_id": 248056,
        "text_config": {
            "num_hidden_layers": 3,
            "hidden_size": 256,
            "num_experts": 2,
            "moe_intermediate_size": 256,
            "shared_expert_intermediate_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "indexer_n_heads": 2,
            "indexer_head_dim": 4,
            "indexer_compress_ratio": 4,
            "layer_types": ["linear_attention", "linear_attention", "qwen_sparse_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 6,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "hc_count": 4,
            "hc_lowrank": 32,
            "ple_layer_ids": [2],
            "split_ngram_parts": 128,
        },
    }
    tc = cfg["text_config"]
    H = tc["hidden_size"]
    kh, vh, kd, vd = 2, 6, 4, 16
    qk = 2 * kh * kd  # 16
    v_dim = vh * vd   # 96
    qkv_dim = qk + v_dim  # 112
    base = "model.language_model."
    w = {
        base + "embed_tokens.weight": _bf16(np.ones((8, H))),
        "lm_head.weight": _bf16(np.ones((8, H))),
        base + "hyper_connection_mixer.hc_norm.weight": _bf16(np.full((4 * H,), 0.25)),
        base + "hyper_connection_mixer.input_mix_weight_up.weight": _bf16(np.ones((4 * H, 32))),
        base + "hyper_connection_mixer.input_mix_weight_down.weight": _bf16(np.ones((32, 4 * H))),
    }
    for i, kind in enumerate(tc["layer_types"]):
        p = base + f"layers.{i}."
        for hf in ("attn", "mlp"):
            hc = p + hf + "_hyper_connection."
            w[hc + "hc_norm.weight"] = _bf16(np.full((4 * H,), 0.5 + i))
            w[hc + "input_mix_weight_up.weight"] = _bf16(np.ones((4 * H, 32)))
            w[hc + "input_mix_weight_down.weight"] = _bf16(np.full((32, 4 * H), 1.0 + i))
            w[hc + "block_inject_weight.weight"] = _bf16(np.full((4, 4 * H), 2.0 + i))
        w[p + "mlp.gate.weight"] = _bf16(np.ones((2, H)))
        w[p + "mlp.shared_expert_gate.weight"] = _bf16(np.ones((1, H)))
        for op in ("gate", "up"):
            w[p + f"mlp.shared_expert.{op}_proj.weight"] = _bf16(np.ones((32, H)))
        w[p + "mlp.shared_expert.down_proj.weight"] = _bf16(np.ones((H, 32)))
        gate_part = np.full((2, 2, H), 3.0)
        up_part = np.full((2, 2, H), 5.0)
        w[p + "mlp.experts.gate_up_proj"] = _bf16(np.concatenate([gate_part, up_part], axis=1))
        w[p + "mlp.experts.down_proj"] = _bf16(np.ones((2, 2, 256)))
        if kind == "linear_attention":
            la = p + "linear_attn."
            qkv_vals = np.arange(qkv_dim, dtype=np.float32)[:, None] * np.ones((1, H), dtype=np.float32)
            z_vals = (100.0 + np.arange(v_dim, dtype=np.float32))[:, None] * np.ones((1, H), dtype=np.float32)
            w[la + "in_proj_qkv.weight"] = _bf16(qkv_vals)
            w[la + "in_proj_z.weight"] = _bf16(z_vals)
            w[la + "in_proj_b.weight"] = _bf16(np.arange(vh, dtype=np.float32)[:, None] * np.ones((1, H)))
            w[la + "in_proj_a.weight"] = _bf16((10.0 + np.arange(vh, dtype=np.float32))[:, None] * np.ones((1, H)))
            w[la + "conv1d.weight"] = _bf16(
                np.arange(qkv_dim, dtype=np.float32)[:, None, None] * np.ones((1, 1, 4), dtype=np.float32)
            )
            w[la + "A_log"] = np.arange(vh, dtype=np.float32) * 0.25
            w[la + "dt_bias"] = np.arange(vh, dtype=np.float32) + 0.5
            w[la + "norm.weight"] = np.full((vd,), 0.75, dtype=np.float32)
            w[la + "out_proj.weight"] = _bf16(np.ones((H, 1), dtype=np.float32) * np.arange(v_dim, dtype=np.float32)[None, :])
        else:
            sa = p + "self_attn."
            idx_q = np.full((8, H), 7.0)
            idx_k = np.full((4, H), 9.0)
            w[sa + "indexer.index_qk_proj.weight"] = _bf16(np.concatenate([idx_q, idx_k], axis=0))
            for op in ("q", "k"):
                w[sa + f"indexer.{op}_layernorm.weight"] = _bf16(np.full((4,), 0.5))
                w[sa + f"{op}_norm.weight"] = _bf16(np.full((8,), 0.25))
            w[sa + "q_proj.weight"] = _bf16(np.ones((32, H)))
            w[sa + "k_proj.weight"] = _bf16(np.ones((16, H)))
            w[sa + "v_proj.weight"] = _bf16(np.ones((16, H)))
            w[sa + "o_proj.weight"] = _bf16(np.ones((H, 32)))
        if i + 1 in tc["ple_layer_ids"]:
            w[p + "ple.key_proj.weight"] = _bf16(np.ones((4 * H, H)))
            w[p + "ple.value_proj.weight"] = _bf16(np.ones((H, H)))
            for part in ("key", "query", "conv"):
                w[p + f"ple.norm_{part}.weight"] = _bf16(np.full((H,), 0.125))
            w[p + "ple.conv1d.weight"] = _bf16(np.ones((H, 1, 4)))
    ple_emb = base + "layers.1.ple.ple_embedding.ngram_embedding."
    for s in range(128):
        w[ple_emb + f"shard_{s}.weight"] = _bf16(np.full((2, 32), float(s)))
    # Also include a visual tensor to prove backbone_specs / projections exclude visual.*
    w["model.visual.pos_embed.weight"] = _bf16(np.ones((16, 16)))
    return cfg, w


class _NoIndexArray:
    """Array proxy exposing metadata (.shape/.ndim/.size/.dtype) while forbidding indexing."""

    def __init__(self, arr):
        self._arr = arr
        self.shape = arr.shape
        self.ndim = arr.ndim
        self.size = arr.size
        self.dtype = arr.dtype

    def __getitem__(self, key):
        raise AssertionError(f"Eager indexing triggered during layout calculation: {key!r}")


class Clef2Test(unittest.TestCase):
    def test_quant_type_all_groups(self):
        for recipe, gate, down in [
            ("UD-Q4_K_XL", [c.Q4K] * 24 + [c.Q5K] * 16, [c.Q5K] * 16 + [c.Q6K] * 24),
            ("UD-Q6_K", [c.Q5K] * 16 + [c.Q6K] * 24, [c.Q6K] * 40),
        ]:
            for op, expected in [("gate", gate), ("up", gate), ("down", down)]:
                names = [f"blk.{i}.ffn_{op}_exps.weight" for i in range(40)]
                self.assertEqual([c.quant_type(recipe, name) for name in names], expected)

        for recipe, expected_map in [
            ("UD-Q4_K_XL", {
                "token_embd.weight": c.IQ4NL,
                "per_layer_token_embd.weight": c.IQ4NL,
                "output.weight": c.Q6K,
            }),
            ("UD-Q6_K", {
                "token_embd.weight": c.Q6K,
                "per_layer_token_embd.weight": c.Q8,
                "output.weight": c.Q8,
            }),
        ]:
            for name, kind in expected_map.items():
                self.assertEqual(c.quant_type(recipe, name), kind)

            for name in [
                "blk.1.ple_key.weight",
                "blk.1.ple_value.weight",
                "blk.3.indexer.q_proj.weight",
                "blk.3.indexer.k_proj.weight",
            ]:
                self.assertEqual(c.quant_type(recipe, name), c.BF16)

            self.assertEqual(c.quant_type(recipe, "blk.1.ple_conv1d.weight"), c.F16)

            for name in [
                "output_hc_norm.weight",
                "blk.0.hc_attn_norm.weight",
                "blk.0.hc_ffn_norm.weight",
                "blk.0.ssm_norm.weight",
                "blk.0.ssm_a",
                "blk.0.ssm_dt.bias",
                "blk.0.ssm_conv1d.weight",
                "blk.0.ffn_gate_inp.weight",
                "blk.0.ffn_gate_inp_shexp.weight",
                "blk.1.ple_norm_key.weight",
                "blk.1.ple_norm_query.weight",
                "blk.1.ple_norm_conv.weight",
                "blk.3.attn_q_norm.weight",
                "blk.3.attn_k_norm.weight",
                "blk.3.indexer.q_norm.weight",
                "blk.3.indexer.k_norm.weight",
            ]:
                self.assertEqual(c.quant_type(recipe, name), c.F32)

            for name in [
                "output_hc_up.weight",
                "output_hc_down.weight",
                "blk.0.hc_attn_up.weight",
                "blk.0.hc_attn_down_inject.weight",
                "blk.0.attn_qkv_gate.weight",
                "blk.0.ssm_beta_alpha.weight",
                "blk.0.ssm_out.weight",
                "blk.0.ffn_gate_shexp.weight",
                "blk.0.ffn_up_shexp.weight",
                "blk.0.ffn_down_shexp.weight",
                "blk.3.attn_q.weight",
                "blk.3.attn_k.weight",
                "blk.3.attn_v.weight",
                "blk.3.attn_output.weight",
            ]:
                self.assertEqual(c.quant_type(recipe, name), c.Q8)

        with self.assertRaises(ValueError):
            c.quant_type("Q4_0", "output.weight")

    def test_metadata_qwen_sparse_and_validation(self):
        layer_types = [
            "qwen_sparse_attention" if i == 3 else ("full_attention" if (i + 1) % 4 == 0 else "linear_attention")
            for i in range(40)
        ]
        cfg = _clef2_config(layer_types)
        cfg["text_config"]["rms_norm_eps"] = 1  # int must coerce to f32
        cfg["text_config"]["rope_parameters"]["rope_theta"] = 10000000  # int must coerce to f32
        w = _ple_metadata_weights(ple_width=128)

        for recipe, expected_ftype in [("UD-Q4_K_XL", 15), ("UD-Q6_K", 18)]:
            meta = c.metadata(cfg, w, recipe)
            self.assertEqual(meta["general.architecture"], "qwen4exp")
            self.assertEqual(meta["general.type"], "model")
            self.assertEqual(meta["general.name"], "Clef-2")
            self.assertEqual(meta["general.quantization_version"], c.u32(2))
            self.assertEqual(meta["general.file_type"], c.u32(expected_ftype))
            self.assertEqual(meta["general.quantized_by"], "mlx-node")
            self.assertEqual(meta["clef.recipe"], recipe)
            self.assertEqual(meta["qwen4exp.embedding_length_per_layer_input"], c.u32(128))
            self.assertEqual(meta["qwen4exp.attention.layer_norm_rms_epsilon"], c.f32(1.0))
            self.assertEqual(meta["qwen4exp.rope.freq_base"], c.f32(10000000.0))

            rec = meta["qwen4exp.attention.recurrent_layers"]
            self.assertEqual((rec.kind, rec.elem), (c.GGUF_ARR, c.GGUF_BOOL))
            self.assertEqual(rec.value, [t == "linear_attention" for t in layer_types])
            self.assertFalse(rec.value[3])  # qwen_sparse_attention is non-recurrent

            ratios = meta["qwen4exp.attention.compress_ratios"]
            self.assertEqual((ratios.kind, ratios.elem), (c.GGUF_ARR, c.GGUF_U32))
            self.assertEqual(ratios.value[3], 4)  # qwen_sparse_attention gets compress_ratio
            self.assertEqual(ratios.value[7], 4)  # full_attention gets compress_ratio
            self.assertEqual(ratios.value[0], 0)  # linear_attention gets 0

            secs = meta["qwen4exp.rope.dimension_sections"]
            self.assertEqual((secs.kind, secs.elem, secs.value), (c.GGUF_ARR, c.GGUF_U32, [11, 11, 10]))
            self.assertEqual(meta["qwen4exp.ple.layers"], c.u32_array([1]))
            self.assertEqual(meta["qwen4exp.ple.layer_multipliers"].elem, c.GGUF_U64)
            self.assertEqual(meta["qwen4exp.ple.head_offsets"].elem, c.GGUF_U64)
            self.assertEqual(meta["qwen4exp.ple.head_vocab_sizes"].elem, c.GGUF_U64)

        # Invalid eos_token_id: list, bool, negative
        for bad_eos in ([248044, 248046], True, False, -1, "248044"):
            bad = _clef2_config()
            bad["text_config"]["eos_token_id"] = bad_eos
            with self.assertRaises(ValueError):
                c.metadata(bad, w, "UD-Q6_K")

        # Invalid layer_type
        bad = _clef2_config()
        bad["text_config"]["layer_types"][0] = "sliding_attention"
        with self.assertRaises(ValueError):
            c.metadata(bad, w, "UD-Q6_K")

        # Mismatched PLE shard width vs ple_embed_dim
        with self.assertRaises(ValueError):
            c.metadata(_clef2_config(), _ple_metadata_weights(ple_width=64), "UD-Q6_K")

    def test_header_binary_encoding_all_gguf_types(self):
        meta = {
            "k.u16": c.u16(2),
            "k.u32": c.u32(42),
            "k.i32": c.i32(-7),
            "k.i32_pos": c.i32(882),
            "k.f32": c.f32(1.5),
            "k.bool_t": True,
            "k.bool_f": False,
            "k.str": "qwen4exp",
            "k.arr_bool": c.bool_array([True, False, True]),
            "k.arr_f32": c.f32_array([0.5, 0.25, 0.125]),
            "k.arr_u64": c.u64_array([0, 1 << 40, 23703573157769]),
            "k.arr_u32": c.u32_array([0, 4, 11, 10]),
            "k.arr_i32": c.i32_array([-1, 0, 1]),
        }
        layout = {
            "t1": ((4, 32), c.Q8, 0),
            "t2": ((2, 3, 4, 5), c.F32, 160),
        }
        raw = c.header(meta, layout)
        self.assertEqual(len(raw) % 32, 0)
        typed_kvs, tensors, data_offset = c.read_gguf_header_typed(io.BytesIO(raw))
        self.assertEqual(data_offset, len(raw))

        self.assertEqual(typed_kvs["k.u16"], (c.GGUF_U16, 2))
        self.assertEqual(typed_kvs["k.u32"], (c.GGUF_U32, 42))
        self.assertEqual(typed_kvs["k.i32"], (c.GGUF_I32, -7))
        self.assertEqual(typed_kvs["k.i32_pos"], (c.GGUF_I32, 882))
        self.assertEqual(typed_kvs["k.f32"], (c.GGUF_F32, 1.5))
        self.assertEqual(typed_kvs["k.bool_t"], (c.GGUF_BOOL, True))
        self.assertEqual(typed_kvs["k.bool_f"], (c.GGUF_BOOL, False))
        self.assertEqual(typed_kvs["k.str"], (c.GGUF_STR, "qwen4exp"))
        self.assertEqual(typed_kvs["k.arr_bool"], (c.GGUF_ARR, (c.GGUF_BOOL, [True, False, True])))
        self.assertEqual(typed_kvs["k.arr_f32"], (c.GGUF_ARR, (c.GGUF_F32, [0.5, 0.25, 0.125])))
        self.assertEqual(typed_kvs["k.arr_u64"], (c.GGUF_ARR, (c.GGUF_U64, [0, 1 << 40, 23703573157769])))
        self.assertEqual(typed_kvs["k.arr_u32"], (c.GGUF_ARR, (c.GGUF_U32, [0, 4, 11, 10])))
        self.assertEqual(typed_kvs["k.arr_i32"], (c.GGUF_ARR, (c.GGUF_I32, [-1, 0, 1])))

        self.assertEqual(tensors, [
            ("t1", (32, 4), c.Q8, 0),
            ("t2", (5, 4, 3, 2), c.F32, 160),
        ])

    def test_projections_and_lazy_layout(self):
        cfg, w = _tiny_llm_fixture()

        # Lazy layout computation MUST NOT index source arrays
        spy_w = {k: _NoIndexArray(v) for k, v in w.items()}
        specs = list(c.backbone_specs(cfg, spy_w))
        s2_spec = c.engram_spec(cfg, spy_w)
        layout = c.layout_of(specs, "UD-Q6_K")
        self.assertNotIn("per_layer_token_embd.weight", layout)
        self.assertFalse(any(k.startswith(("visual.", "v.", "mm.")) for k in layout))
        self.assertEqual(s2_spec.name, "per_layer_token_embd.weight")
        self.assertEqual(s2_spec.shape, (256, 32))

        # Materialize via projections() and check every transformation
        projs = dict(c.projections(cfg, w))
        self.assertIn("per_layer_token_embd.weight", projs)
        self.assertFalse(any(k.startswith(("visual.", "v.", "mm.")) for k in projs))

        # GDN permutation: kh=2, vh=6, vd=16 => heads = [0, 3, 1, 4, 2, 5]
        heads = np.array([0, 3, 1, 4, 2, 5])
        rows = (heads[:, None] * 16 + np.arange(16)).flatten()
        qkv_idx = np.concatenate((np.arange(16), rows + 16))

        qkv_part, z_part = projs["blk.0.attn_qkv_gate.weight"]
        np.testing.assert_equal(c.fp32(qkv_part)[:, 0], qkv_idx.astype(np.float32))
        np.testing.assert_equal(c.fp32(z_part)[:, 0], (100.0 + rows).astype(np.float32))

        b_part, a_part = projs["blk.0.ssm_beta_alpha.weight"]
        np.testing.assert_equal(c.fp32(b_part)[:, 0], heads.astype(np.float32))
        np.testing.assert_equal(c.fp32(a_part)[:, 0], (10.0 + heads).astype(np.float32))

        np.testing.assert_equal(c.fp32(projs["blk.0.ssm_conv1d.weight"])[:, 0], qkv_idx.astype(np.float32))
        np.testing.assert_allclose(projs["blk.0.ssm_a"], -np.exp(heads.astype(np.float32) * 0.25))
        np.testing.assert_equal(projs["blk.0.ssm_dt.bias"], heads.astype(np.float32) + 0.5)
        np.testing.assert_equal(projs["blk.0.ssm_norm.weight"], np.full((16,), 0.75, dtype=np.float32))
        np.testing.assert_equal(c.fp32(projs["blk.0.ssm_out.weight"])[0, :], rows.astype(np.float32))

        # +1 norm offsets
        np.testing.assert_equal(projs["output_hc_norm.weight"], np.full((1024,), 1.25, dtype=np.float32))
        np.testing.assert_equal(projs["blk.0.hc_attn_norm.weight"], np.full((1024,), 1.5, dtype=np.float32))
        np.testing.assert_equal(projs["blk.1.hc_ffn_norm.weight"], np.full((1024,), 2.5, dtype=np.float32))
        np.testing.assert_equal(projs["blk.1.ple_norm_key.weight"], np.full((256,), 1.125, dtype=np.float32))
        np.testing.assert_equal(projs["blk.1.ple_norm_query.weight"], np.full((256,), 1.125, dtype=np.float32))
        np.testing.assert_equal(projs["blk.1.ple_norm_conv.weight"], np.full((256,), 1.125, dtype=np.float32))
        np.testing.assert_equal(projs["blk.2.attn_q_norm.weight"], np.full((8,), 1.25, dtype=np.float32))
        np.testing.assert_equal(projs["blk.2.indexer.k_norm.weight"], np.full((4,), 1.5, dtype=np.float32))

        # Fused hc_*_down_inject
        down, inject = projs["blk.0.hc_attn_down_inject.weight"]
        self.assertEqual((down.shape, inject.shape), ((32, 1024), (4, 1024)))
        np.testing.assert_equal(c.fp32(down)[0, 0], 1.0)
        np.testing.assert_equal(c.fp32(inject)[0, 0], 2.0)

        # Split expert gate/up and indexer q/k
        np.testing.assert_equal(c.fp32(projs["blk.0.ffn_gate_exps.weight"])[0, 0, 0], 3.0)
        np.testing.assert_equal(c.fp32(projs["blk.0.ffn_up_exps.weight"])[0, 0, 0], 5.0)
        np.testing.assert_equal(c.fp32(projs["blk.2.indexer.q_proj.weight"])[0, 0], 7.0)
        np.testing.assert_equal(c.fp32(projs["blk.2.indexer.k_proj.weight"])[0, 0], 9.0)

        # PLE 128 shards
        shards = projs["per_layer_token_embd.weight"]
        self.assertIsInstance(shards, tuple)
        self.assertEqual(len(shards), 128)
        np.testing.assert_equal(c.fp32(shards[0])[0, 0], 0.0)
        np.testing.assert_equal(c.fp32(shards[127])[0, 0], 127.0)

    def test_mmproj_mapping_metadata_and_roundtrip(self):
        cfg = _clef2_config()
        w = _vision_weights(depth=27)

        meta = c.mmproj_metadata(cfg)
        self.assertEqual(meta["general.architecture"], "clip")
        self.assertEqual(meta["general.type"], "mmproj")
        self.assertEqual(meta["general.name"], "Clef-2")
        self.assertEqual(meta["general.file_type"], c.u32(32))
        self.assertEqual(meta["general.quantization_version"], c.u32(2))
        self.assertIs(meta["clip.has_vision_encoder"], True)
        self.assertIs(meta["clip.use_gelu"], True)
        self.assertEqual(meta["clip.projector_type"], "qwen3vl_merger")
        self.assertEqual(meta["clip.vision.projection_dim"], c.u32(2048))
        self.assertEqual(meta["clip.vision.image_size"], c.u32(768))
        self.assertEqual(meta["clip.vision.patch_size"], c.u32(16))
        self.assertEqual(meta["clip.vision.embedding_length"], c.u32(1152))
        self.assertEqual(meta["clip.vision.feed_forward_length"], c.u32(4304))
        self.assertEqual(meta["clip.vision.block_count"], c.u32(27))
        self.assertEqual(meta["clip.vision.attention.head_count"], c.u32(16))
        self.assertEqual(meta["clip.vision.spatial_merge_size"], c.u32(2))
        self.assertEqual(meta["clip.vision.temporal_patch_size"], c.u32(2))
        self.assertEqual(meta["clip.vision.attention.layer_norm_epsilon"], c.f32(1e-6))
        self.assertEqual(meta["clip.vision.image_mean"], c.f32_array([0.5, 0.5, 0.5]))
        self.assertEqual(meta["clip.vision.image_std"], c.f32_array([0.5, 0.5, 0.5]))
        self.assertEqual(meta["clip.vision.is_deepstack_layers"], c.bool_array([False] * 27))

        specs = list(c.mmproj_specs(cfg, w))
        self.assertEqual(len(specs), 334)
        layout = c.layout_of(specs, type_fn=c.mmproj_quant_type)
        bf16_names = {n for n, (_, k, _) in layout.items() if k == c.BF16}
        f32_names = {n for n, (_, k, _) in layout.items() if k == c.F32}
        self.assertEqual(len(bf16_names), 27 * 4 + 2)
        self.assertEqual(len(f32_names), 334 - (27 * 4 + 2))
        self.assertIn("mm.0.weight", bf16_names)
        self.assertIn("mm.2.weight", bf16_names)
        self.assertIn("v.blk.0.attn_qkv.weight", bf16_names)
        self.assertIn("v.blk.26.ffn_down.weight", bf16_names)
        for f32_key in (
            "mm.0.bias", "mm.2.bias", "v.post_ln.weight", "v.post_ln.bias",
            "v.patch_embd.weight", "v.patch_embd.weight.1", "v.patch_embd.bias",
            "v.position_embd.weight", "v.blk.0.ln1.weight", "v.blk.0.attn_qkv.bias",
        ):
            self.assertIn(f32_key, f32_names)

        # 5D patch_embed split values
        projs = dict(c.mmproj_projections(cfg, w))
        patch5 = w["model.visual.patch_embed.proj.weight"]
        np.testing.assert_equal(projs["v.patch_embd.weight"], patch5[:, :, 0])
        np.testing.assert_equal(projs["v.patch_embd.weight.1"], patch5[:, :, 1])

        # Reject bad patch_embed shapes (4D or temporal != 2)
        bad_patch = dict(w)
        bad_patch["model.visual.patch_embed.proj.weight"] = patch5[:, :, 0]
        with self.assertRaisesRegex(ValueError, "5D"):
            list(c.mmproj_specs(cfg, bad_patch))
        bad_patch["model.visual.patch_embed.proj.weight"] = np.zeros((16, 3, 3, 4, 4), dtype=np.uint16)
        with self.assertRaisesRegex(ValueError, "shape\\[2\\] == 2"):
            list(c.mmproj_specs(cfg, bad_patch))

        # Reject unknown visual tensor
        extra = dict(w)
        extra["model.visual.deepstack_merger_list.0.weight"] = np.zeros((4, 4), dtype=np.uint16)
        with self.assertRaisesRegex(ValueError, "Unknown visual"):
            list(c.mmproj_specs(cfg, extra))

        # Reject missing visual tensor
        missing = dict(w)
        del missing["model.visual.blocks.26.norm2.bias"]
        with self.assertRaisesRegex(ValueError, "Missing visual"):
            list(c.mmproj_specs(cfg, missing))

        # End-to-end binary write & validation (tiny 2-layer vision for speed)
        small_cfg = _clef2_config()
        small_cfg["vision_config"]["depth"] = 2
        small_w = _vision_weights(depth=2, hidden=8, inter=16, out_dim=16)
        small_cfg["vision_config"]["out_hidden_size"] = 16
        with tempfile.TemporaryDirectory() as tmp:
            mm_path = Path(tmp) / "mmproj-BF16.gguf"
            c.write_mmproj(mm_path, small_cfg, small_w)
            c.validate_mmproj_file(mm_path, expected_proj_dim=16)
            with mm_path.open("rb") as f:
                typed_kvs, tensors, data_offset = c.read_gguf_header_typed(f)
                self.assertEqual(len(tensors), 2 * 12 + 10)
                self.assertEqual(typed_kvs["clip.has_vision_encoder"], (c.GGUF_BOOL, True))
                self.assertEqual(typed_kvs["clip.vision.is_deepstack_layers"], (c.GGUF_ARR, (c.GGUF_BOOL, [False, False])))
                # Verify first tensor payload (v.patch_embd.weight -> F32)
                name, dims, ttype, off = tensors[0]
                self.assertEqual(name, "v.patch_embd.weight")
                self.assertEqual(ttype, c.F32)
                self.assertEqual(dims, (4, 4, 3, 8))
                f.seek(data_offset + off)
                got = np.frombuffer(f.read(math.prod(dims) * 4), dtype=np.float32).reshape(8, 3, 4, 4)
                np.testing.assert_equal(got, c.fp32(small_w["model.visual.patch_embed.proj.weight"][:, :, 0]))

    def test_split_and_standalone_engram_headers_and_header_swap(self):
        cfg = _clef2_config()
        w = _ple_metadata_weights()
        base_meta = c.metadata(cfg, w, "UD-Q6_K")
        s1_meta = c.shard1_metadata(base_meta, 882, imatrix=Path("/tmp/im.gguf"))
        s2_meta = c.shard2_metadata(882)
        eg_meta = c.standalone_engram_metadata()

        s1_layout = {"token_embd.weight": ((4, 256), c.Q6K, 0)}
        s2_layout = {"per_layer_token_embd.weight": ((8, 128), c.Q8, 0)}

        t1, _, _ = c.read_gguf_header_typed(io.BytesIO(c.header(s1_meta, s1_layout)))
        self.assertEqual(t1["split.no"], (c.GGUF_U16, 0))
        self.assertEqual(t1["split.count"], (c.GGUF_U16, 2))
        self.assertEqual(t1["split.tensors.count"], (c.GGUF_I32, 882))
        self.assertEqual(t1["quantize.imatrix.file"], (c.GGUF_STR, "im.gguf"))

        t2, tensors2, _ = c.read_gguf_header_typed(io.BytesIO(c.header(s2_meta, s2_layout)))
        self.assertEqual(set(t2.keys()), {"split.no", "split.count", "split.tensors.count"})
        self.assertEqual(t2["split.no"], (c.GGUF_U16, 1))
        self.assertEqual(t2["split.count"], (c.GGUF_U16, 2))
        self.assertEqual(t2["split.tensors.count"], (c.GGUF_I32, 882))
        self.assertEqual(tensors2, [("per_layer_token_embd.weight", (128, 8), c.Q8, 0)])

        # Test write_standalone_engram_from_shard2 preserves quantized bytes for both Q8_0 and IQ4_NL
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tag, kind in [("Q8_0", c.Q8), ("IQ4_NL", c.IQ4NL)]:
                shape = (6, 128)
                block, bsize = c.BLOCKS[kind]
                payload = bytes(range(256)) * ((math.prod(shape) // block * bsize) // 256 + 1)
                payload = payload[: math.prod(shape) // block * bsize]
                shard2 = root / f"Clef-2-{tag}-00002-of-00002.gguf"
                hdr = c.header(s2_meta, {"per_layer_token_embd.weight": (shape, kind, 0)})
                shard2.write_bytes(hdr + payload + bytes(-(len(hdr) + len(payload)) % 32))

                out = root / "engram" / f"Clef-2-engram-{tag}.gguf_file"
                c.write_standalone_engram_from_shard2(shard2, out)

                with out.open("rb") as f:
                    tkvs, ttensors, doff = c.read_gguf_header_typed(f)
                    self.assertNotIn("split.no", tkvs)
                    self.assertNotIn("split.count", tkvs)
                    self.assertNotIn("split.tensors.count", tkvs)
                    self.assertEqual(tkvs["general.architecture"], (c.GGUF_STR, "qwen4exp"))
                    self.assertEqual(ttensors, [("per_layer_token_embd.weight", (128, 6), kind, 0)])
                    f.seek(doff)
                    self.assertEqual(f.read(len(payload)), payload)

                # Reject existing output
                with self.assertRaises(ValueError):
                    c.write_standalone_engram_from_shard2(shard2, out)

            # Reject truncated shard 2
            trunc = root / "trunc.gguf"
            trunc.write_bytes(c.header(s2_meta, {"per_layer_token_embd.weight": ((6, 128), c.Q8, 0)}) + b"\x00" * 10)
            with self.assertRaisesRegex(ValueError, "Truncated"):
                c.write_standalone_engram_from_shard2(trunc, root / "out_trunc.gguf_file")

            # Reject unsupported engram tensor type (Q4_K)
            bad_type = root / "bad_type.gguf"
            q4_payload = b"\x00" * (2 * 256 // 256 * c.BLOCKS[c.Q4K][1])
            bad_type.write_bytes(c.header(s2_meta, {"per_layer_token_embd.weight": ((2, 256), c.Q4K, 0)}) + q4_payload)
            with self.assertRaisesRegex(ValueError, "Unsupported engram tensor type"):
                c.write_standalone_engram_from_shard2(bad_type, root / "out_bad.gguf_file")

    def test_upfront_imatrix_validation_fails_before_side_effects(self):
        layout = {
            "blk.0.ffn_gate_exps.weight": ((256, 512, 2048), c.Q5K, 0),
            "blk.0.attn_qkv_gate.weight": ((12288, 2048), c.Q8, 0),
            "per_layer_token_embd.weight": ((1024, 128), c.Q8, 0),
        }
        # Valid shapes pass
        c.validate_imatrix({
            "blk.0.ffn_gate_exps.weight": np.ones((256, 2048), dtype=np.float32),
            "blk.0.attn_qkv_gate.weight": np.ones((1, 2048), dtype=np.float32),
            "per_layer_token_embd.weight": np.ones((1, 128), dtype=np.float32),
        }, layout)
        # No overlap fails
        with self.assertRaisesRegex(ValueError, "No matching"):
            c.validate_imatrix({"unknown.weight": np.ones((1, 2048), dtype=np.float32)}, layout)
        # 3D expert count or width mismatch fails
        with self.assertRaisesRegex(ValueError, "Incompatible imatrix shape"):
            c.validate_imatrix({"blk.0.ffn_gate_exps.weight": np.ones((128, 2048), dtype=np.float32)}, layout)
        with self.assertRaisesRegex(ValueError, "Incompatible imatrix shape"):
            c.validate_imatrix({"blk.0.ffn_gate_exps.weight": np.ones((256, 1024), dtype=np.float32)}, layout)
        # 2D mismatch fails
        with self.assertRaisesRegex(ValueError, "Incompatible imatrix shape"):
            c.validate_imatrix({"blk.0.attn_qkv_gate.weight": np.ones((1, 1024), dtype=np.float32)}, layout)

        # Verify convert() rejects bad imatrix BEFORE creating temp dir, copying files, or starting threads
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ckpt"
            out = Path(tmp) / "bundle"
            root.mkdir()
            cfg = _clef2_config()
            (root / "config.json").write_text(json.dumps(cfg))
            for name in ("joint_head_config.json", "joint_head.safetensors", "tokenizer_config.json", "tiktoken.model"):
                (root / name).write_bytes(b"{}")

            fake_s1 = [c.TensorSpec("blk.0.ffn_gate_exps.weight", (256, 512, 2048), lambda: None)]
            fake_s2 = c.TensorSpec("per_layer_token_embd.weight", (1024, 128), lambda: None)

            with (
                mock.patch.object(c, "checkpoint", return_value=_ple_metadata_weights()),
                mock.patch.object(c, "backbone_specs", return_value=iter(fake_s1)),
                mock.patch.object(c, "engram_spec", return_value=fake_s2),
                mock.patch.object(
                    c, "importance",
                    return_value={"blk.0.ffn_gate_exps.weight": np.ones((256, 1024), dtype=np.float32)},
                ),
                mock.patch.object(c, "quantizer") as mock_quantizer,
                mock.patch.object(c.tempfile, "TemporaryDirectory") as mock_tmpdir,
                mock.patch.object(c.shutil, "copyfile") as mock_copy,
                mock.patch.object(c, "ThreadPoolExecutor") as mock_pool,
            ):
                with self.assertRaisesRegex(ValueError, "Incompatible imatrix shape"):
                    c.convert(root, out, "UD-Q6_K", imatrix=Path(tmp) / "bad.imatrix", skip_mmproj=True)
                mock_tmpdir.assert_not_called()
                mock_copy.assert_not_called()
                mock_pool.assert_not_called()
                mock_quantizer.assert_not_called()
                self.assertFalse(out.exists())

    def test_tables_and_layout(self):
        for recipe, types in [
            ("UD-Q4_K_XL", [c.IQ4NL, c.IQ4NL, c.Q6K]),
            ("UD-Q6_K", [c.Q6K, c.Q8, c.Q8]),
        ]:
            x = np.zeros((2, 256), dtype=np.uint16)
            parts = [("token_embd.weight", x), ("per_layer_token_embd.weight", (x, x)), ("output.weight", x)]
            layout = c.layout_of(parts, recipe)
            self.assertEqual([kind for _, kind, _ in layout.values()], types)
            self.assertEqual(layout[parts[1][0]][0], (4, 256))
            self.assertTrue(all(offset % 32 == 0 for _, _, offset in layout.values()))
            hdr = c.header({"general.architecture": "qwen4exp"}, layout)
            self.assertEqual(struct.unpack_from("<4sIQQ", hdr), (b"GGUF", 3, 3, 1))
            self.assertEqual(len(hdr) % 32, 0)
            with self.assertRaises(ValueError):
                c.layout_of([("output.weight", x[:, :-1])], recipe)

    def test_fp32_inplace_and_strided(self):
        vals = np.array([[1.0, -2.0, 0.5], [3.5, 0.0, -0.25]], dtype=np.float32)
        bf = _bf16(vals)
        got = c.fp32(bf)
        self.assertTrue(got.flags["C_CONTIGUOUS"])
        np.testing.assert_equal(got, vals)
        # Non-contiguous transposed view
        got_t = c.fp32(bf.T)
        self.assertTrue(got_t.flags["C_CONTIGUOUS"])
        np.testing.assert_equal(got_t, vals.T)

    def test_darwin_library_probe_and_quantize_init(self):
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(c.ctypes.util, "find_library", return_value=None),
            mock.patch.object(c.sys, "platform", "darwin"),
            mock.patch.object(
                c.os.path, "isfile",
                side_effect=lambda p: p == "/opt/homebrew/lib/libggml-base.dylib",
            ),
        ):
            self.assertEqual(c.find_ggml_base_library(), "/opt/homebrew/lib/libggml-base.dylib")

        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(c.ctypes.util, "find_library", return_value=None),
            mock.patch.object(c.sys, "platform", "darwin"),
            mock.patch.object(
                c.os.path, "isfile",
                side_effect=lambda p: p == "/usr/local/lib/libggml-base.dylib",
            ),
        ):
            self.assertEqual(c.find_ggml_base_library(), "/usr/local/lib/libggml-base.dylib")

        # Verify quantizer() calls ggml_quantize_init serially for every kind in BLOCKS
        init_calls = []

        class FakeLib:
            def ggml_type_size(self, kind):
                return c.BLOCKS[kind][1]

            def ggml_blck_size(self, kind):
                return c.BLOCKS[kind][0]

            def ggml_quantize_chunk(self, *args):
                return 0

            def ggml_quantize_init(self, kind):
                init_calls.append(kind)

        fake_lib = FakeLib()
        fake_lib.ggml_quantize_chunk = mock.MagicMock(return_value=0)
        fake_lib.ggml_type_size = mock.MagicMock(side_effect=lambda k: c.BLOCKS[k][1])
        fake_lib.ggml_blck_size = mock.MagicMock(side_effect=lambda k: c.BLOCKS[k][0])
        fake_lib.ggml_quantize_init = mock.MagicMock(side_effect=init_calls.append)

        with (
            mock.patch.object(c, "find_ggml_base_library", return_value="/fake/libggml-base.dylib"),
            mock.patch.object(c.ct, "CDLL", return_value=fake_lib),
        ):
            c.quantizer()
        self.assertEqual(init_calls, list(c.BLOCKS.keys()))

    def test_cli_flag_dispatch(self):
        with mock.patch.object(c, "write_standalone_engram_from_shard2") as mock_swap:
            c.main(["--from-shard2", "/a/shard2.gguf", "--standalone-engram", "/b/engram.gguf_file"])
            mock_swap.assert_called_once_with(Path("/a/shard2.gguf"), Path("/b/engram.gguf_file"))

        with mock.patch.object(c, "convert_engram_only") as mock_engram:
            c.main(["/ckpt", "--engram-only", "/b/engram.gguf_file", "--engram-type", "IQ4_NL"])
            mock_engram.assert_called_once_with(Path("/ckpt"), Path("/b/engram.gguf_file"), "IQ4_NL", None)

        with mock.patch.object(c, "convert") as mock_conv:
            c.main(["/ckpt", "/out", "UD-Q6_K", "--skip-mmproj", "--standalone-engram", "/e/engram.gguf_file"])
            mock_conv.assert_called_once_with(
                Path("/ckpt"), Path("/out"), "UD-Q6_K", None,
                skip_mmproj=True, mmproj_path=None, standalone_engram=Path("/e/engram.gguf_file"),
            )

        with self.assertRaises(SystemExit):
            c.main(["/ckpt", "/out", "UD-Q6_K", "--skip-mmproj", "--mmproj-path", "/m/mmproj-BF16.gguf"])

    def test_convert_bundle_layout_mmproj_reuse_and_engram_only(self):
        def fake_encode(job):
            x, kind, _ = job
            block, size = c.BLOCKS[kind]
            return np.full(x.size // block * size, kind & 0xFF, dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ckpt"
            root.mkdir()
            cfg = _clef2_config()
            cfg["vision_config"]["depth"] = 2
            (root / "config.json").write_text(json.dumps(cfg))
            for name in (
                "joint_head_config.json", "joint_head.safetensors", "tokenizer_config.json",
                "tiktoken.model", "README.md", "generation_config.json",
            ):
                (root / name).write_bytes(b"asset")

            w = {**_ple_metadata_weights(ple_width=128), **_vision_weights(depth=2, hidden=8, inter=16, out_dim=2048)}
            s1_specs = [
                c.TensorSpec("token_embd.weight", (4, 256), lambda: np.zeros((4, 256), dtype=np.uint16)),
                c.TensorSpec("output.weight", (4, 256), lambda: np.zeros((4, 256), dtype=np.uint16)),
            ]
            s2_spec = c.TensorSpec(
                "per_layer_token_embd.weight", (8, 128),
                lambda: (np.zeros((4, 128), dtype=np.uint16), np.zeros((4, 128), dtype=np.uint16)),
            )

            out_q6 = Path(tmp) / "bundle-q6"
            engram_out = Path(tmp) / "engram" / "Clef-2-engram-Q8_0.gguf_file"
            with (
                mock.patch.object(c, "checkpoint", return_value=w),
                mock.patch.object(c, "backbone_specs", return_value=iter(s1_specs)),
                mock.patch.object(c, "engram_spec", return_value=s2_spec),
                mock.patch.object(c, "quantizer", return_value=fake_encode),
            ):
                c.convert(root, out_q6, "UD-Q6_K", standalone_engram=engram_out)

            shard1 = out_q6 / "Clef-2-UD-Q6_K-00001-of-00002.gguf"
            shard2 = out_q6 / "Clef-2-UD-Q6_K-00002-of-00002.gguf"
            mmproj = out_q6 / "mmproj-BF16.gguf"
            self.assertTrue(shard1.is_file() and shard2.is_file() and mmproj.is_file())
            self.assertTrue(engram_out.is_file())
            for sidecar in (
                "config.json", "joint_head_config.json", "joint_head.safetensors",
                "tokenizer_config.json", "tiktoken.model", "README.md", "generation_config.json",
            ):
                self.assertTrue((out_q6 / sidecar).is_file())

            with shard1.open("rb") as f:
                k1, t1, _ = c.read_gguf_header_typed(f)
            self.assertEqual(k1["split.no"], (c.GGUF_U16, 0))
            self.assertEqual(k1["split.count"], (c.GGUF_U16, 2))
            self.assertEqual(k1["split.tensors.count"], (c.GGUF_I32, 3))
            self.assertEqual([n for n, _, _, _ in t1], ["token_embd.weight", "output.weight"])

            with shard2.open("rb") as f:
                k2, t2, _ = c.read_gguf_header_typed(f)
            self.assertEqual(k2["split.no"], (c.GGUF_U16, 1))
            self.assertEqual(k2["split.count"], (c.GGUF_U16, 2))
            self.assertEqual(k2["split.tensors.count"], (c.GGUF_I32, 3))
            self.assertEqual(t2, [("per_layer_token_embd.weight", (128, 8), c.Q8, 0)])

            c.validate_mmproj_file(mmproj, expected_proj_dim=2048)

            with engram_out.open("rb") as f:
                ke, te, _ = c.read_gguf_header_typed(f)
            self.assertNotIn("split.no", ke)
            self.assertNotIn("split.count", ke)
            self.assertEqual(te, [("per_layer_token_embd.weight", (128, 8), c.Q8, 0)])

            # Reuse existing mmproj via --mmproj-path
            out_q4 = Path(tmp) / "bundle-q4"
            with (
                mock.patch.object(c, "checkpoint", return_value=w),
                mock.patch.object(c, "backbone_specs", return_value=iter(s1_specs)),
                mock.patch.object(c, "engram_spec", return_value=s2_spec),
                mock.patch.object(c, "quantizer", return_value=fake_encode),
            ):
                c.convert(root, out_q4, "UD-Q4_K_XL", mmproj_path=mmproj)
            self.assertEqual((out_q4 / "mmproj-BF16.gguf").read_bytes(), mmproj.read_bytes())

            # --engram-only directly from checkpoint with IQ4_NL
            iq4_out = Path(tmp) / "engram-iq4.gguf_file"
            with (
                mock.patch.object(c, "checkpoint", return_value=w),
                mock.patch.object(c, "engram_spec", return_value=s2_spec),
                mock.patch.object(c, "quantizer", return_value=fake_encode),
            ):
                c.convert_engram_only(root, iq4_out, "IQ4_NL")
            with iq4_out.open("rb") as f:
                ki, ti, _ = c.read_gguf_header_typed(f)
            self.assertNotIn("split.no", ki)
            self.assertNotIn("split.count", ki)
            self.assertEqual(ti, [("per_layer_token_embd.weight", (128, 8), c.IQ4NL, 0)])

    def test_incomplete_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = "model-1.safetensors"
            index = {"weight_map": {"x": file}}
            (root / "model.safetensors.index.json").write_text(json.dumps(index))
            hdr = json.dumps({"x": {"shape": [2], "dtype": "BF16", "data_offsets": [0, 4]}}).encode()
            data = struct.pack("<Q", len(hdr)) + hdr
            (root / file).write_bytes(data)
            with self.assertRaisesRegex(ValueError, "incomplete tensor"):
                c.checkpoint(root)
            (root / file).write_bytes(data + bytes.fromhex("803f00c0"))
            np.testing.assert_equal(c.fp32(c.checkpoint(root)["x"]), [1, -2])

    @unittest.skipUnless(c.find_ggml_base_library(), "requires libggml-base")
    def test_packed_bytes_for_every_format(self):
        encode = c.quantizer()
        x = np.arange(512, dtype=np.float32).reshape(2, 256) / 32
        for kind, (block, size) in c.BLOCKS.items():
            packed = encode((x, kind, None))
            self.assertEqual(packed.nbytes, 512 // block * size)
            self.assertTrue(packed.any())
            for row, part in zip(x, packed.reshape(2, -1)):
                np.testing.assert_equal(encode((row, kind, None)), part)


if __name__ == "__main__":
    unittest.main()
