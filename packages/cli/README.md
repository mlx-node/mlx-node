# @mlx-node/cli

Command-line tool for downloading models and datasets from HuggingFace Hub, converting model weights, synthesizing speech, redacting PII, serving local models, launching Claude Code, and running the fully-local `mlx agent`, for use with `@mlx-node/*` packages.

Top-level commands: `download`, `convert`, `calibrate`, `redact`, `serve`, `launch`, `agent`, `delegate`, `dictate`, `tts`. See [docs/cli.md](https://github.com/mlx-node/mlx-node/blob/main/docs/cli.md) for the CLI guide.

## Requirements

- macOS with Apple Silicon (M1 or later)
- Node.js 18+

## Installation

```bash
npm install -g @mlx-node/cli
```

Or run via your package manager:

```bash
npx @mlx-node/cli download model --model Qwen/Qwen3-0.6B
```

## Commands

### Dictation

```bash
mlx dictate --print-prompt --text 'Um, Friday, no, Monday.'
mlx dictate -m qwen3-0.6b --text 'Um, Friday, no, Monday.'
```

Preview a Voxt prompt offline or use a text model on `mlx serve --port 8080`.
With speech input, a failed text model still leaves the recognized words on stdout.
See [the dictation guide](../../docs/cli.md#mlx-dictate) for microphone capture,
WAV files, translation, and rewriting selected text.

### Text to Speech

```bash
mlx download model --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice
mlx tts -m ~/.mlx-node/models/qwen3-tts-12hz-0.6b-customvoice \
  --voice vivian --text '你好。' --play -o speech.wav
cat text.txt | mlx tts -m ./tts-model --voice ryan --language english --play
mlx tts -m ./base-model --reference-audio reference.wav \
  --reference-text 'Exact words in the reference.' --text 'New words.' -o clone.wav
```

`--model` is a local checkpoint directory. Choose `--text`, `--file`, or piped
stdin, and at least one of `--play` or `--output`. Input is decoded incrementally
and submitted at sentence or phrase boundaries. Select exactly one voice source:
`--voice` for CustomVoice presets, `--reference-audio` with `--reference-text`
(or `--reference-text-file`) for Base cloning, or `--voice-description` for 1.7B
VoiceDesign. Supported 1.7B voice modes also accept `--instruct` or `--instruct-file`.

`--input-format jsonl` accepts `text`, `instruct`, and `flush` event records, with
a 64 KiB record limit. `--speed` applies pitch-preserving tempo processing to
playback and WAV output (0.25–4, default 1). `--chunk-ms` defaults to 160 ms;
playback defaults to a one-second buffer and 0.32-second prebuffer, configurable
with `--buffer-seconds` and `--prebuffer-seconds`. `--max-duration` limits each
text segment (default 120 seconds), and `--seed` controls reproducible sampling.
See `mlx tts --help` and the [TTS
guide](https://github.com/mlx-node/mlx-node/blob/main/docs/tts.md) for SDK usage,
conversion and measured performance.

### Delegate Work

```bash
mlx delegate 'Review this project and explain the next steps'
mlx delegate --mode json 'Investigate the failing tests'
mlx delegate github --caller-approved --repo owner/repo --pr 123 'Explain the failed checks with evidence'
```

Runs the same runtime as `mlx agent --print`, with the same local model selection,
settings, sampling and thinking defaults, cache policy, session storage, and metrics.
The worker uses a focused task prompt and `read`/`bash` tools, without built-in
subagents or the local agent's project instructions and skills. The calling agent
supplies the relevant task context. Agent options pass through, including explicit
`--system-prompt`/`--tools` overrides, `--thinking`, `--thinking-budget`, `--model`, `--session`, and `--trace`.

`--thinking low` enables brief reasoning. For Qwen3.8, `medium` and `xhigh` use
the checkpoint's corresponding modes; `minimal` aliases `low`, and `high`/`max`
alias `xhigh`. `--thinking off` disables reasoning. An optional
`--thinking-budget 2048` caps reasoning tokens per model turn, independently of
effort, across ordinary and speculative decoding. A cap of `0` closes reasoning
immediately; omitting it adds no explicit cap for Qwen models. The overall output
limit still includes reasoning and answer tokens.

The default output is the agent's text answer. `--mode json` emits its JSON event
stream. Sessions appear in Portato's Sessions page and can be resumed with
`--session`; `--no-session` opts out as it does for `mlx agent`. Each process owns
its model, just like `mlx agent`; it does not reuse the desktop inference host.
There is no separate 16-step limit, 120-second request timeout, or JSON action loop.

The `github` form remains compatible with installed global instructions. It adds
repository, PR, and read-only task context to the worker system prompt.
`--allow-write` expresses authorization only for GitHub changes requested by the
task; it does not grant sandbox access. GitHub access uses the normal bash tool
and an authenticated [GitHub CLI](https://cli.github.com/).

When Codex launches the command, delegation inherits the caller's process sandbox,
filesystem restrictions, network environment and credentials. `CODEX_THREAD_ID`
identifies the caller; `CODEX_PERMISSION_PROFILE` and older `CODEX_SANDBOX` markers
provide optional metadata. Delegation does not read a possibly different global
config or set `MLX_AGENT_AUTO_APPROVE`. Codex authorizes the outer command; the worker
does not open a second approval UI. This is process permission inheritance, not a
bridge to Codex's per-command approval dialogs or exec-policy rules. Additional
access must be requested by the calling agent. A sandbox, network or authentication
block ends the worker with a saved handoff, its evidence-session path, a diagnostic on stderr and a nonzero
exit status instead of repeated inference or recursive delegation.
Worker bash scripts use `set -e -o pipefail` so later commands or output pipelines
cannot silently turn ordinary command failures into success.

Outside a recognized Codex invocation, approval-requiring tools still need an
explicit caller opt-in: pass `--caller-approved` after the calling agent approves
this bounded task and its tool execution. Portato installs this invocation for
Claude Code, Codex, and Grok; existing directives without the flag are offered an
update. This flag applies only to the current worker, does not set global approval
variables, and does not copy another agent's tool approval rules or grant OS access.
`--allow-write` is still required for authorized GitHub changes. Without a recognized
caller or opt-in, the worker returns an immediate handoff. The existing explicit
`MLX_AGENT_AUTO_APPROVE=1` opt-in remains supported. Normal `mlx agent` permissions
remain unchanged.

Portato's **Coding Agents** page can add the short routing instruction to a
global agent file. It writes the instruction between
`<!-- portato managed instructions: begin -->` and
`<!-- portato managed instructions: end -->` markers, finds it by those markers,
and leaves the rest of the file unchanged. This is command-line integration and
does not register an MCP server.

### Download Model

Download model weights and tokenizer files from HuggingFace Hub:

```bash
mlx download model --model Qwen/Qwen3-0.6B
```

Downloads to `~/.mlx-node/models/<model-slug>` by default, honoring `MLX_MODELS_DIR`
and the `modelsDir` setting in `~/.mlx-node/config.json`, pinned to the repo's
current revision. A successful download writes a `.mlx-download-complete.json`
marker (shared with the dashboard) recording the repo, revision, and file
list. Glob-filtered markers are explicitly partial, so a selected shard cannot
be mistaken for a complete dashboard install. Re-running the command checks the
upstream revision: when nothing changed it exits with "already up to date";
when the repo was updated it re-downloads only the files whose content hash
changed and removes files the repo no longer has — no need to delete the
directory first. Use `--force` to re-verify every file even when the local copy
looks current. If the revision cannot be resolved (offline), the previous
local-only checks apply. Full syncs recursively verify nested files already
tracked by a CLI/dashboard marker. Fresh downloads select root assets and required
child checkpoints, such as Qwen3-TTS's `speech_tokenizer`, at the same immutable
revision. A directory marked for another repo is refused; use
`--output` to choose a distinct path. Marker-less legacy directories also drop
superseded standard SafeTensors layouts in the root and declared child checkpoints
after the replacement files are complete, before the new revision is certified. Note:
`--force` without `--glob` on a GGUF directory holding only some quantization
variants downloads all remaining variants, and the marker makes the directory
dashboard-managed — a dashboard install into it may replace the contents
wholesale.

#### Options

| Flag          | Short | Default                     | Description                                           |
| ------------- | ----- | --------------------------- | ----------------------------------------------------- |
| `--model`     | `-m`  | `Qwen/Qwen3-0.6B`           | HuggingFace model name                                |
| `--output`    | `-o`  | `~/.mlx-node/models/<slug>` | Output directory (honors model-directory settings)    |
| `--glob`      | `-g`  | (all supported files)       | Filter files by glob pattern (repeatable)             |
| `--force`     |       | `false`                     | Re-verify every file against upstream by content hash |
| `--cache-dir` |       | `~/.cache/huggingface`      | HuggingFace cache directory                           |
| `--set-token` |       |                             | Set up HuggingFace authentication                     |

#### Authentication

For gated or private models, set up your HuggingFace token:

```bash
mlx download model --set-token
```

This validates the token against the HuggingFace API and stores it securely in your OS keychain. The token is automatically used for subsequent downloads.

#### File Filtering

By default, downloads config files, tokenizer files, and weight files (`.safetensors`, `.json`, `.pdiparams`, `.yml`). Use `--glob` to filter specific files:

```bash
# Download only bf16 safetensors shards
mlx download model --model Qwen/Qwen3-7B --glob "*.bf16*.safetensors"

# Download specific files
mlx download model --model org/model --glob "*.safetensors" --glob "*.json"
```

Core config and tokenizer files are always included regardless of glob filters.

### Download Dataset

Download datasets from HuggingFace Hub with automatic Parquet-to-JSONL conversion:

```bash
mlx download dataset
```

#### Options

| Flag         | Short | Default        | Env Override       | Description              |
| ------------ | ----- | -------------- | ------------------ | ------------------------ |
| `--dataset`  | `-d`  | `openai/gsm8k` | `GSM8K_DATASET`    | HuggingFace dataset name |
| `--revision` | `-r`  | `main`         | `GSM8K_REVISION`   | Dataset revision/branch  |
| `--output`   | `-o`  | `data/gsm8k`   | `GSM8K_OUTPUT_DIR` | Output directory         |

Produces `train.jsonl` and `test.jsonl` in the output directory. Automatically converts Parquet files to JSONL if the dataset doesn't include JSONL directly.

### Convert Weights

Convert model weights between formats with optional quantization:

```bash
# Dtype conversion (SafeTensors)
mlx convert --input ./model --output ./model-bf16 --dtype bfloat16

# Quantization
mlx convert --input ./model --output ./model-q4 --quantize --q-bits 4

# Mixed-precision quantization recipe
mlx convert --input ./model --output ./model-mixed --quantize --q-recipe mixed_4_6

# MXFP8 quantization
mlx convert --input ./model --output ./model-fp8 --quantize --q-mode mxfp8

# GGUF to SafeTensors
mlx convert --input ./model.gguf --output ./model-safetensors

# GGUF with vision encoder
mlx convert --input ./model.gguf --output ./model-vlm --mmproj ./mmproj.gguf

# imatrix AWQ pre-scaling with unsloth dynamic quantization
mlx convert --input ./model --output ./model-unsloth --quantize --q-recipe unsloth --imatrix-path ./imatrix.gguf

# Qwen3.5 family: fixed Unsloth tensor-class map translated to MXFP4/MXFP8
mlx convert --input ./model --output ./model-unsloth-mxfp4 --quantize \
  --q-recipe unsloth --q-mxfp

# Qwen3.6 with MTPLX-style MTP sidecar
mlx convert \
  --input .cache/models/qwen3.6-27b \
  --output .cache/models/qwen3.6-27b-unsloth-nvfp4-mtplx-sidecar \
  --model-type qwen3_5 \
  --quantize --q-mode nvfp4 --q-recipe unsloth \
  --imatrix-path ./imatrix.gguf \
  --q-mtp cyankiwi
```

#### Options

| Flag             | Short | Default       | Description                                                            |
| ---------------- | ----- | ------------- | ---------------------------------------------------------------------- |
| `--input`        | `-i`  | _required_    | Input model directory or `.gguf` file                                  |
| `--output`       | `-o`  | _required_    | Output directory                                                       |
| `--dtype`        | `-d`  | `bfloat16`    | Target dtype: `float32`, `float16`, `bfloat16`                         |
| `--model-type`   | `-m`  | auto-detected | Model type override                                                    |
| `--verbose`      | `-v`  | `false`       | Verbose logging                                                        |
| `--quantize`     | `-q`  | `false`       | Enable quantization                                                    |
| `--q-bits`       |       | `4`           | Quantization bits (4 or 8)                                             |
| `--q-group-size` |       | `64`          | Quantization group size                                                |
| `--q-mode`       |       | `affine`      | Mode: `affine`, `mxfp4`, `mxfp8`, `nvfp4`, or `sym8`                   |
| `--q-recipe`     |       |               | Per-layer mixed-bit recipe                                             |
| `--q-mtp`        |       | `off`         | Qwen MTP-quant policy: `cyankiwi`, `all`, or `split` (alias `drafter`) |
| `--imatrix-path` |       |               | imatrix GGUF for AWQ pre-scaling                                       |
| `--mmproj`       |       |               | mmproj GGUF for vision encoder weights                                 |

#### Model Types

Auto-detected from `config.json` when not specified:

| Type           | Description                                                               |
| -------------- | ------------------------------------------------------------------------- |
| (default)      | Standard SafeTensors dtype conversion                                     |
| `qwen3_5`      | Qwen3.5 Dense with FP8 dequant and key remapping                          |
| `qwen3_5_moe`  | Qwen3.5 MoE with expert stacking                                          |
| `qwen3_tts`    | Qwen3-TTS Talker/predictor conversion; codec retained at source precision |
| `paddleocr-vl` | PaddleOCR-VL weight sanitization                                          |
| `pp-lcnet-ori` | PP-LCNet orientation classifier (Paddle to SafeTensors)                   |
| `uvdoc`        | UVDoc dewarping model (Paddle/PyTorch to SafeTensors)                     |

#### Quantization Recipes

| Recipe      | Description                                                                      |
| ----------- | -------------------------------------------------------------------------------- |
| `mixed_2_6` | 2-bit base, 6-bit sensitive layers                                               |
| `mixed_3_4` | 3-bit base, 4-bit sensitive layers                                               |
| `mixed_3_6` | 3-bit base, 6-bit sensitive layers                                               |
| `mixed_4_6` | 4-bit base, 6-bit sensitive layers                                               |
| `qwen3_5`   | Optimized for Qwen3.5 hybrid architecture                                        |
| `unsloth`   | Legacy affine, fixed MXFP/DGX tensor-class maps with `--q-mxfp`/`--q-mode nvfp4` |

#### Unsloth Recipe

MLX affine equivalent of [Unsloth Dynamic 2.0](https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks) (UD) GGUF quantization. Designed for Qwen3.5's hybrid GatedDeltaNet + full attention architecture. Legacy affine requires an imatrix for AWQ pre-scaling of attention/SSM weights.

```bash
# UD-Q3_K_XL equivalent (~17 GB for 35B-A3B)
mlx convert -i ./model -o ./model-q3 -q --q-bits 3 --q-recipe unsloth --imatrix-path ./imatrix.gguf

# UD-Q4_K_XL equivalent (~20 GB for 35B-A3B)
mlx convert -i ./model -o ./model-q4 -q --q-bits 4 --q-recipe unsloth --imatrix-path ./imatrix.gguf
```

For verified Qwen3.5/Qwen3.6-family checkpoints or the exact SafeTensors
Gemma-4-26B-A4B MoE shape, select the fixed [Unsloth class
map](https://unsloth.ai/docs/models/qwen3.6#nvfp4) with either
`--q-mxfp` (NVFP4 → MXFP4, FP8 → MXFP8) or `--q-mode nvfp4` (the DGX
weight map, retaining NVFP4 and storing FP8 classes as plain per-output E4M3). An imatrix is optional
for these two fixed maps: when omitted, AWQ pre-scaling is skipped and quality
may be lower, while the class map stays unchanged. Plain affine Unsloth alone
keeps legacy Dynamic 2.0 and still requires an imatrix. A matching imatrix
remains preferred for the fixed maps when calibration data is available; add
`--imatrix-path ./imatrix.gguf` to either command below.

```bash
mlx convert -i ./model -o ./model-unsloth-mxfp4 -q \
  --q-recipe unsloth --q-mxfp

mlx convert -i ./model -o ./model-unsloth-nvfp4 -q \
  --q-recipe unsloth --q-mode nvfp4

mlx convert -m gemma4 -i ./gemma-4-26b-a4b-it \
  -o ./gemma-4-26b-a4b-it-unsloth-mxfp4 -q \
  --q-recipe unsloth --q-mxfp

mlx convert -m gemma4 -i ./gemma-4-26b-a4b-it \
  -o ./gemma-4-26b-a4b-it-unsloth-nvfp4 -q \
  --q-recipe unsloth --q-mode nvfp4
```

The two fixed maps share tensor-class boundaries but preserve different weight
formats. `fp8_e4m3` is an internal per-layer mode, not a uniform
`--q-mode`: it stores raw U8 E4M3 `[N,K]` + BF16 `[N,1]` dequant scales (and
`[E,N,K]` + `[E,N,1]` for stacked experts). Runtime currently reconstructs
BF16 weights once at load and uses A16 matmul/gather-mm. NVFP4 likewise uses
standard MLX weight-only quantized matmul with A16 activations. Without an
imatrix this is a data-free tensor-class and serialized-weight-format port; it
does not include Unsloth's calibrated NVFP4 global scales, W4A4/W8A8 activation
execution, or calibrated FP8 KV-cache scales, and does not claim upstream
numerical or performance parity.

| Weight class                                                                                 | `--q-mxfp` | `--q-mode nvfp4`                 |
| -------------------------------------------------------------------------------------------- | ---------- | -------------------------------- |
| Qwen FFNs except the final 8; all Gemma4 dense/expert FFNs                                   | MXFP4 4/32 | NVFP4 4/16                       |
| Qwen final 8 FFNs, attention, GDN qkv/z/out, head; Gemma4 attention q/k/v/o                  | MXFP8 8/32 | E4M3 FP8 + per-output BF16 scale |
| Embeddings; routers; Qwen GDN a/b; vision/audio; MTP; norms; recurrent and unmatched tensors | BF16       | BF16                             |

Gemma4 has no final-eight or `lm_head` exception. Its stacked experts remain
in the low NVFP4/MXFP4 class; plain FP8 is accepted only for the rank-2
attention weights. Flat GGUF imatrix statistics are not treated as an invented
expert-axis calibration rule.

Per-tensor bit assignments (N = `--q-bits`):

| Weight                      | Bits     | Rationale                                                  |
| --------------------------- | -------- | ---------------------------------------------------------- |
| `gate_proj`, `up_proj`      | N        | Bulk of MoE expert params, safe at low bits                |
| `down_proj`                 | N+1      | Slightly more sensitive than other FFN weights             |
| `embed_tokens`              | N+2      | Very low KLD sensitivity (~0.15)                           |
| `self_attn.q/k/v_proj`      | N+2      | AWQ-correctable via input_layernorm                        |
| `linear_attn.in_proj_qkv/z` | N+2      | AWQ-correctable via input_layernorm                        |
| `lm_head`                   | N+3      | Safest tensor (KLD ~0.05)                                  |
| Router gates                | 8        | Standard for MoE routing accuracy                          |
| `self_attn.o_proj`          | 8 affine | No preceding norm (not AWQ) — kept 8-bit for MTP/AR parity |
| `linear_attn.out_proj`      | 8 affine | Worst tensor (KLD ~6.0) — kept 8-bit for MTP/AR parity     |
| `linear_attn.in_proj_a/b`   | 8 affine | Split GDN low-rank projs — kept 8-bit for MTP/AR parity    |
| GDN params (`A_log`, etc.)  | bf16     | Recurrent state params, errors compound over time          |

## Examples

### Full Workflow

```bash
# 1. Set up authentication (one-time)
mlx download model --set-token

# 2. Download a model
mlx download model --model Qwen/Qwen3-0.6B

# 3. Download training data
mlx download dataset --dataset openai/gsm8k

# 4. Quantize the model
mlx convert \
  --input ~/.mlx-node/models/qwen3-0.6b \
  --output ~/.mlx-node/models/qwen3-0.6b-q4 \
  --quantize --q-bits 4

# 5. Use in your application
# import { homedir } from 'node:os';
# import { join } from 'node:path';
# import { loadModel } from '@mlx-node/lm';
# const model = await loadModel(join(homedir(), '.mlx-node/models/qwen3-0.6b-q4'));
```

### GGUF Conversion

```bash
# Download a GGUF model
mlx download model --model user/model-gguf --glob "*.gguf"

# Convert to SafeTensors
mlx convert --input ~/.mlx-node/models/model-gguf/model.gguf --output ./model-converted
```

## License

[MIT](https://github.com/mlx-node/mlx-node/blob/main/LICENSE)
