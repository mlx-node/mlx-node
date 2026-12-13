"""Stream a Cloudflare/clef-2 BF16 checkpoint into a native Qwen4 GGUF bundle.

Uses llama.cpp's ggml_quantize_chunk ABI. No PyTorch, GPU, model code execution,
or full-size floating-point intermediate. The joint head and tokenizer remain
sidecars. Only the inference trunk is exported (no next-token prediction head).
"""
import argparse
import ctypes as ct
import ctypes.util
import json
import math
import os
import shutil
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

F32, F16, Q8, Q4K, Q5K, Q6K, IQ4NL, BF16 = 0, 1, 8, 12, 13, 14, 20, 30
# (values, bytes) per ggml block.
BLOCKS = {F32: (1, 4), F16: (1, 2), Q8: (32, 34), Q4K: (256, 144),
          Q5K: (256, 176), Q6K: (256, 210), IQ4NL: (32, 18), BF16: (1, 2)}
RECIPES = ("UD-Q4_K_XL", "UD-Q6_K")


def quant_type(recipe, name):
    """Tensor types inspected in both unsloth/Qwen4-35B-A3B-GGUF split sets."""
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe {recipe}")
    q6 = recipe == "UD-Q6_K"
    if name.startswith("visual."):
        return BF16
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


def checkpoint(root):
    """Index bounded, read-only views. Only the current projection is paged in."""
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    found = {}
    for file in sorted(set(index.values())):
        if Path(file).name != file or not file.endswith(".safetensors"):
            raise ValueError(f"Invalid shard name {file}")
        path = root / file
        size = path.stat().st_size
        with path.open("rb") as f:
            header, = struct.unpack("<Q", f.read(8))
            if header > min(size - 8, 100_000_000):
                raise ValueError(f"Invalid header in {file}")
            items = json.loads(f.read(header))
        shard = np.memmap(path, mode="r", dtype=np.uint8)
        for key, info in items.items():
            if key == "__metadata__":
                continue
            if index.get(key) != file:
                raise ValueError(f"Inconsistent shard index for {key}")
            dtype = {"BF16": "<u2", "I64": "<i8", "F32": "<f4"}[info["dtype"]]
            shape = tuple(info["shape"])
            start, end = info["data_offsets"]
            if (start < 0 or end + header + 8 > size or min(shape, default=1) < 1
                    or end-start != math.prod(shape) * np.dtype(dtype).itemsize):
                raise ValueError(f"Invalid or incomplete tensor {key}")
            found[key] = np.ndarray(shape, dtype=dtype, buffer=shard, offset=8+header+start)
    if found.keys() != index.keys():
        raise ValueError("Missing indexed weights")
    return found


def fp32(x):
    if x.dtype == np.uint16:
        return np.left_shift(x.astype(np.uint32), 16, out=None).view(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def metadata(cfg, w, recipe):
    c = cfg["text_config"]
    if (cfg["model_type"] != "qwen4_moe" or c["num_hidden_layers"] != 40 or c["num_experts"] != 256
            or c["hidden_size"] != 2048 or c["ple_layer_ids"] != [2] or c["split_ngram_parts"] != 128):
        raise ValueError("Expected the Clef-2 Qwen4-35B-A3B backbone")
    ple = "model.language_model.layers.1.ple.ple_embedding."
    rope = c["rope_parameters"]
    info = {
        "block_count": c["num_hidden_layers"], "context_length": c["max_position_embeddings"],
        "embedding_length": c["hidden_size"], "expert_count": c["num_experts"],
        "expert_used_count": c["num_experts_per_tok"], "expert_feed_forward_length": c["moe_intermediate_size"],
        "expert_shared_feed_forward_length": c["shared_expert_intermediate_size"],
        "attention.head_count": c["num_attention_heads"], "attention.head_count_kv": c["num_key_value_heads"],
        "attention.key_length": c["head_dim"], "attention.value_length": c["head_dim"],
        "attention.layer_norm_rms_epsilon": c["rms_norm_eps"], "full_attention_interval": c["full_attention_interval"],
        "attention.indexer.head_count": c["indexer_n_heads"], "attention.indexer.key_length": c["indexer_head_dim"],
        "attention.indexer.top_k": c["indexer_budget"],
        "attention.compress_ratios": [c["indexer_compress_ratio"] if t == "full_attention" else 0 for t in c["layer_types"]],
        "rope.dimension_count": int(c["head_dim"] * rope["partial_rotary_factor"]),
        "rope.dimension_sections": rope["mrope_section"], "rope.freq_base": float(rope["rope_theta"]),
        "ssm.group_count": c["linear_num_key_heads"], "ssm.time_step_rank": c["linear_num_value_heads"],
        "ssm.state_size": c["linear_key_head_dim"], "ssm.conv_kernel": c["linear_conv_kernel_dim"],
        "ssm.inner_size": c["linear_value_head_dim"] * c["linear_num_value_heads"],
        "hyper_connection.count": c["hc_count"], "hyper_connection.low_rank": c["hc_lowrank"],
        "ple.layers": [1], "ple.ngram_size": c["ngram_size"], "ple.heads_per_ngram": c["heads_per_ngram"],
        "ple.conv_kernel": c["ple_conv_kernel_size"], "ple.eos_token_id": c["eos_token_id"],
        "ple.image_token_id": cfg["image_token_id"],
    }
    for name, source in [("layer_multipliers", "layer_multipliers"), ("head_offsets", "ngram_heads_offsets"),
                         ("head_vocab_sizes", "ngram_heads_vocab_sizes")]:
        data = w[ple+source]
        if data.dtype != np.int64:
            raise ValueError(f"Expected int64 PLE constants for {source}")
        info["ple."+name] = data.reshape(-1).tolist()
    return {"general.architecture": "qwen4exp", "general.name": "Clef-2", "general.quantization_version": 2,
            "clef.recipe": recipe, **{"qwen4exp."+k: v for k, v in info.items()}}


def projections(cfg, w):
    """Yield (name, array or tuple of consecutive row ranges)."""
    c = cfg["text_config"]
    base = "model.language_model."
    yield "token_embd.weight", w[base+"embed_tokens.weight"]
    yield "output.weight", w["lm_head.weight"]
    mixer = base+"hyper_connection_mixer."
    yield "output_hc_norm.weight", fp32(w[mixer+"hc_norm.weight"])+1
    for part in ("up", "down"):
        yield f"output_hc_{part}.weight", w[mixer+f"input_mix_weight_{part}.weight"]
    # GGUF broadcasts K heads in tiled order. Apply the same permutation
    # to V, its gates, convolution, recurrent scalars and output columns.
    kh, vh = c["linear_num_key_heads"], c["linear_num_value_heads"]
    vd = c["linear_value_head_dim"]
    heads = np.arange(vh).reshape(kh, -1).T.flatten()
    rows = (heads[:, None]*vd + np.arange(vd)).flatten()
    qk = 2*kh*c["linear_key_head_dim"]
    qkv = np.concatenate((np.arange(qk), rows+qk))
    for i, kind in enumerate(c["layer_types"]):
        p, g = base+f"layers.{i}.", f"blk.{i}."
        for hf, gg in [("attn", "attn"), ("mlp", "ffn")]:
            hc = p+hf+"_hyper_connection."
            yield g+f"hc_{gg}_norm.weight", fp32(w[hc+"hc_norm.weight"])+1
            yield g+f"hc_{gg}_up.weight", w[hc+"input_mix_weight_up.weight"]
            yield g+f"hc_{gg}_down_inject.weight", (w[hc+"input_mix_weight_down.weight"], w[hc+"block_inject_weight.weight"])
        yield g+"ffn_gate_inp.weight", w[p+"mlp.gate.weight"]
        yield g+"ffn_gate_inp_shexp.weight", w[p+"mlp.shared_expert_gate.weight"].reshape(-1)
        for op in ("gate", "down", "up"):
            yield g+f"ffn_{op}_shexp.weight", w[p+f"mlp.shared_expert.{op}_proj.weight"]
        gate, up = np.split(w[p+"mlp.experts.gate_up_proj"], 2, axis=1)
        yield g+"ffn_gate_exps.weight", gate
        yield g+"ffn_up_exps.weight", up
        yield g+"ffn_down_exps.weight", w[p+"mlp.experts.down_proj"]
        if kind == "linear_attention":
            la = p+"linear_attn."
            yield g+"attn_qkv_gate.weight", (w[la+"in_proj_qkv.weight"][qkv], w[la+"in_proj_z.weight"][rows])
            yield g+"ssm_beta_alpha.weight", (w[la+"in_proj_b.weight"][heads], w[la+"in_proj_a.weight"][heads])
            yield g+"ssm_conv1d.weight", w[la+"conv1d.weight"][qkv, 0, :]
            yield g+"ssm_a", -np.exp(fp32(w[la+"A_log"][heads]))
            yield g+"ssm_dt.bias", w[la+"dt_bias"][heads]
            yield g+"ssm_norm.weight", w[la+"norm.weight"]
            yield g+"ssm_out.weight", w[la+"out_proj.weight"][:, rows]
        else:
            attn = p+"self_attn."
            split = c["indexer_n_heads"] * c["indexer_head_dim"]
            index = w[attn+"indexer.index_qk_proj.weight"]
            for op in ("q", "k"):
                yield g+f"indexer.{op}_proj.weight", index[:split] if op == "q" else index[split:]
                yield g+f"indexer.{op}_norm.weight", fp32(w[attn+f"indexer.{op}_layernorm.weight"])+1
                yield g+f"attn_{op}_norm.weight", fp32(w[attn+f"{op}_norm.weight"])+1
            for op in ("q", "k", "v", "o"):
                out = "output" if op == "o" else op
                yield g+f"attn_{out}.weight", w[attn+op+"_proj.weight"]
        if i+1 in c["ple_layer_ids"]:
            for part in ("key", "value"):
                yield g+f"ple_{part}.weight", w[p+f"ple.{part}_proj.weight"]
            for part in ("key", "query", "conv"):
                yield g+f"ple_norm_{part}.weight", fp32(w[p+f"ple.norm_{part}.weight"])+1
            yield g+"ple_conv1d.weight", w[p+"ple.conv1d.weight"][:, 0, :]
    for key, x in sorted(w.items()):
        if key.startswith("model.visual."):
            name = key.removeprefix("model.")
            if name == "visual.patch_embed.proj.weight":
                yield name, x[:, :, 0]
                yield name+".1", x[:, :, 1]
            else:
                yield name, x
    yield "per_layer_token_embd.weight", tuple(
        w[base+f"layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"]
        for i in range(c["split_ngram_parts"]))


def text(s):
    data = s.encode()
    return struct.pack("<Q", len(data)) + data


def header(metadata, layout):
    data = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(layout), len(metadata)))
    for name, value in metadata.items():
        data.extend(text(name))
        if isinstance(value, list):
            data.extend(struct.pack("<IIQ", 9, 10, len(value)))
            data.extend(struct.pack(f"<{len(value)}Q", *value))
        elif isinstance(value, str):
            data.extend(struct.pack("<I", 8) + text(value))
        elif isinstance(value, float):
            data.extend(struct.pack("<If", 6, value))
        else:
            data.extend(struct.pack("<II", 4, value))
    for name, (shape, kind, offset) in layout.items():
        data.extend(text(name))
        data.extend(struct.pack(f"<I{len(shape)}QIQ", len(shape), *reversed(shape), kind, offset))
    return data + bytes(-len(data) % 32)


def layout_of(items, recipe):
    layout = {}
    offset = 0
    for name, x in items:
        if isinstance(x, tuple):
            if not all(t.shape[1:] == x[0].shape[1:] for t in x):
                raise ValueError(f"Incompatible parts of {name}")
            shape = (sum(t.shape[0] for t in x), *x[0].shape[1:])
        else:
            shape = x.shape
        kind = quant_type(recipe, name)
        block, size = BLOCKS[kind]
        if name in layout or not 1 <= len(shape) <= 4 or shape[-1] % block:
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
            counts = tensors[key+".counts"].reshape(-1, 1)
            values = values.reshape(len(counts), -1)
            weights = np.divide(values, counts, out=np.ones_like(values, dtype=np.float32), where=counts > 0)
            if not np.all(np.isfinite(weights)) or np.any(weights < 0):
                raise ValueError(f"Invalid importance weights for {key}")
            result[key] = np.ascontiguousarray(weights)
    return result


def quantizer():
    library = os.environ.get("GGML_BASE_LIBRARY") or ctypes.util.find_library("ggml-base")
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

    def encode(job):
        x, kind, imatrix = job
        if kind == BF16 and x.dtype == np.uint16:
            return np.ascontiguousarray(x)
        data = np.ascontiguousarray(fp32(x))
        width = data.shape[-1]
        block, size = BLOCKS[kind]
        if not width or width % block or (imatrix is not None and imatrix.shape != (width,)):
            raise ValueError("Misaligned quantizer input")
        out = np.empty(data.size // block * size, dtype=np.uint8)
        written = quant(kind, data.ctypes.data, out.ctypes.data, 0, data.size//width, width,
                        None if imatrix is None else imatrix.ctypes.data)
        if written != out.nbytes:
            raise ValueError("Invalid ggml quantizer output size")
        return out
    return encode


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
                yield rows[start:start+step], kind, None if weights is None else weights[i]


def write_gguf(path, cfg, weights, recipe, imatrix=None):
    encode = quantizer()
    info = metadata(cfg, weights, recipe)
    layout = layout_of(projections(cfg, weights), recipe)
    matrices = importance(imatrix) if imatrix else {}
    if imatrix:
        if not matrices.keys() & layout.keys():
            raise ValueError("No matching GGUF importance tensors")
        info["quantize.imatrix.file"] = imatrix.name
    workers = min(16, os.cpu_count() or 1)
    with path.open("xb") as f, ThreadPoolExecutor(workers) as pool:
        f.write(header(info, layout))
        base = f.tell()
        for name, x in projections(cfg, weights):
            shape, kind, offset = layout[name]
            if f.tell() != base+offset:
                raise ValueError(f"Offset mismatch for {name}")
            if name.endswith(".ffn_gate_exps.weight") or name == "per_layer_token_embd.weight":
                print(f"{recipe}  {name}  {offset/1e9:.2f} GB written", flush=True)
            # Bound outstanding FP32 conversions and packed output to two
            # batches per worker even on Python versions before 3.14.
            from itertools import islice
            queue = jobs(x, kind, matrices.get(name))
            while batch := list(islice(queue, workers*2)):
                for chunk in pool.map(encode, batch):
                    f.write(chunk)
            block, size = BLOCKS[kind]
            if f.tell() != base+offset+math.prod(shape)//block*size:
                raise ValueError(f"Size mismatch for {name}")
            f.write(bytes(-f.tell() % 32))


def convert(root, output, recipe, imatrix=None):
    if output.exists():
        raise ValueError("Choose a new output directory for the Clef-2 bundle")
    cfg = json.loads((root / "config.json").read_text())
    required = ["config.json", "joint_head_config.json", "joint_head.safetensors", "tokenizer_config.json"]
    tokenizer = root/"tiktoken.model"
    if not tokenizer.is_file() and (root/"tokenizer.json").is_file():
        tokenizer = root/"tokenizer.json"
    if not tokenizer.is_file() and os.environ.get("MLX_CLEF2_TIKTOKEN_PATH"):
        tokenizer = Path(os.environ["MLX_CLEF2_TIKTOKEN_PATH"])
    if not tokenizer.is_file():
        raise ValueError("Missing tiktoken.model. Complete the download or set MLX_CLEF2_TIKTOKEN_PATH.")
    optional = ["preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
                "generation_config.json", "LICENSE", "README.md"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".clef2-", dir=output.parent) as tmp:
        stage = Path(tmp) / output.name
        stage.mkdir()
        for name in required + [n for n in optional if (root/n).is_file()]:
            shutil.copyfile(root/name, stage/name)
        shutil.copyfile(tokenizer, stage/("tokenizer.json" if tokenizer == root/"tokenizer.json" else "tiktoken.model"))
        write_gguf(stage/f"Clef-2-{recipe}.gguf", cfg, checkpoint(root), recipe, imatrix)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("recipe", choices=RECIPES)
    parser.add_argument("--imatrix", type=Path)
    args = parser.parse_args()
    convert(args.input, args.output, args.recipe, args.imatrix)
