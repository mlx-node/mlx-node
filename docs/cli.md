# CLI (`@mlx-node/cli`)

The `mlx` binary is built from `packages/cli/` and exposes the top-level commands `download`, `convert`, `calibrate`, `redact`, `serve`, `launch`, `agent`, `dictate`, `tts`, and `rerank`.

## `mlx rerank`

```bash
mlx rerank --model ./reranker --input request.json
cat request.json | mlx rerank --model local-reranker-name --input -
```

Input is a JSON object with `query`, `documents`, and optional `top_n`,
`return_documents`, `truncate`. Documents may be strings or `{ "text": "..." }`.
The result is JSON on stdout; diagnostics use stderr. Model names resolve in
the usual models directory. See [reranking](rerank.md) for SDK/HTTP schemas,
supported checkpoints, conversion, limits and cancellation behavior.

## `mlx dictate`

The [Voxt](https://github.com/sgl-project/sglang-omni/tree/65c629ec2a9f6b066f6b2af86d4562b8fbb6007b/Voxt)
workflow takes speech or text and prints the result to stdout. Inspect the
prompt without loading a model or starting a server.

```sh
mlx dictate --print-prompt --text 'Um, send the report Friday, no, Monday.'
```

For inference, start `mlx serve --port 8080` with a text model installed.
Substitute your own model directory names from `GET /v1/models` below.
The CLI sends requests to 127.0.0.1, uses `MLX_SERVER_AUTH_TOKEN` if set,
and requests `store: false` for text generation. It waits for a slow model as
long as the model works.

```sh
echo 'Um, send the report Friday, no, Monday.' | mlx dictate -m qwen3-0.6b
mlx dictate -m qwen3-0.6b --wav note.wav --asr qwen3-asr --term 'MLX=em el ex'
mlx dictate -m qwen3-0.6b --translate fr --selected --text 'When is the meeting?'
mlx dictate -m qwen3-0.6b --rewrite --selection 'I am writing to say thanks.' --text 'Shorten it'
mlx dictate -m qwen3-0.6b --rewrite --text 'Write a short thank-you note' --json
mlx dictate -m qwen3-0.6b --mic ~/.mlx-node/models/qwen3-asr
```

- `--wav` uses [server transcription](serve-audio.md#uploaded-transcription).
  On Apple Silicon Macs, `--mic` loads a local [converted Qwen3-ASR directory](../packages/asr/README.md)
  and records until you press Enter. Only finalized speech goes to the text model.
  Use `--raw` to skip text generation.
- `--term WORD=ALIAS` names a word and what is heard in its place. The alias
  becomes the word before any text model, with `--raw` too. The speech model
  gets the words as well (not Cohere ASR, which takes no prompt), and the text
  model gets the whole list.
- Dictation removes fillers and handles self-corrections. Add `--structure` for
  paragraphs and lists. It is for dictation only. A long text goes in parts.
  When the cleanup of a part fails, its words are retained and a warning is
  printed to stderr or included in `--json`.
- `--translate` takes a target language code. `--selected` preserves the form
  of written text and skips speech examples. `--rewrite` treats speech as the
  instruction, cleans it first, and uses `--selection` as the material to edit.
  Without a selection it generates a new answer. Use `--json` to keep its title.
- `--language` sets your main language. Chinese and Cantonese use Simplified
  Chinese prompts, other languages English ones. The speech model is told
  Chinese, Cantonese, Japanese and Korean, which it often takes for English
  otherwise. English speech can then come back translated, so leave the option
  out for it. `zh-Hant` and `yue` give the recognized words in Traditional
  characters.
  `--rules FILE` supplies a trusted replacement task prompt. See the
  [TypeScript API](../packages/asr/README.md#dictation-workflow) for more options.
- When the text model fails altogether, `--wav` and `--mic` still print the
  recognized words to stdout, with the reason on stderr and exit code 1. `--mic`
  also does this when the speech model stops before the end. Text
  input prints nothing to stdout and exits with code 1. Empty input and a
  WAV file without speech are errors. `--mic` has no such check, and a speech
  model can invent a few words for silence.

## `mlx tts`

```bash
mlx tts -m ./tts-model --voice vivian --text '你好。' --play -o speech.wav
cat text.txt | mlx tts -m ./tts-model --voice ryan --language english --play
mlx tts -m ./base-model --reference-audio reference.wav \
  --reference-text 'Exact words in the reference.' --text 'New words.' -o clone.wav
```

The model argument is a local checkpoint path. Piped stdin and `--file` decode
UTF-8 incrementally and commit complete sentences. For 1.7B CustomVoice,
`--instruct` or `--instruct-file` controls delivery; for 1.7B VoiceDesign,
`--voice-description` selects the voice. `--input-format jsonl` explicitly enables
`text`, `instruct`, and `flush` records, including per-segment instruction changes.
`--speed 1.15` applies the independent Rust speech tempo processor to both playback
and WAV output; the default is 1 (unchanged PCM). `--buffer-seconds` controls playback
capacity independently of `--prebuffer-seconds`, which controls startup buffering.
`--play` alone streams, so it drops the silent bootstrap frame like `pcm` output.
Any `-o` keeps it, like `synthesize`; with `--play -o` the player gets the same
full PCM as the file.
At least one of `--play` or `--output` is required. See [TTS](tts.md) for capabilities, conversion,
buffer policies and benchmark results, or `mlx tts --help` for all flags.

## `mlx download`

### Models

```bash
mlx download model --model Qwen/Qwen3-0.6B
```

The command resolves the repo's current revision on HuggingFace and pins the
whole download to that commit. A successful download writes a
`.mlx-download-complete.json` marker into the output directory (the same
marker the dashboard reads and writes) recording the repo, the pinned
revision, the downloaded file list, and whether the selection was full or
partial. Glob-filtered runs stay marked partial so neither the CLI nor the
dashboard can mistake one selected shard for a complete model. Re-running the
command then syncs instead of skipping blindly:

- marker matches the current upstream revision and every recorded file is on
  disk → "Model already up to date", nothing is touched;
- upstream revision changed, or the marker is missing → every local file is
  verified against upstream by content hash; changed files are re-downloaded,
  unchanged files are kept, and files the upstream repo no longer has (only
  ones the old marker recorded) are removed;
- `--force` runs that hash-verify sync even when the marker looks current.

A file the sync downloads again replaces the old one by name: the old name is
removed first and the new copy is created exclusively, so nothing is written
through the old file. In a folder that the dashboard's Locate made, the old
name can be a second name of a file in the user's folder, or a link to it; the
user's file keeps its bytes, and the folder then holds the new file. The
marker keeps its `located` record.

Full syncs list the remote tree recursively so nested files already recorded
by a CLI/dashboard marker are verified or removed before the revision advances.
Fresh downloads select root assets and required child checkpoints declared by
the model family, such as Qwen3-TTS's `speech_tokenizer`, avoiding unrelated
checkpoints under directories such as `original/`. Required children are checked
for config and all indexed weight shards before a full completion marker is written.

There is no need to `rm -rf` a model directory to pick up an upstream update —
re-running the command (or `--force`) is enough. When the revision cannot be
resolved (offline, missing auth on a gated repo), the command warns and falls
back to the previous local-only completeness checks.

An output directory carrying a marker for another HuggingFace repo is refused;
choose a distinct path with `--output`. For marker-less directories created by
older CLIs, a successful full sync removes only superseded standard top-level
SafeTensors layouts (for example, an old `model.safetensors` replaced by
shards) before publishing the new marker.

Note that `--force` without `--glob` on a GGUF directory holding only some
quantization variants downloads all remaining variants, and that the marker
makes the directory dashboard-managed — a dashboard install into it may
replace the contents wholesale.

| Flag             | Default                | Purpose                                                                  |
| ---------------- | ---------------------- | ------------------------------------------------------------------------ |
| `-m`, `--model`  | `Qwen/Qwen3-0.6B`      | HuggingFace model id                                                     |
| `-g`, `--glob`   | —                      | Filename pattern filter (download only matching files)                   |
| `--assets-repo`  | —                      | Base-model repo to fetch tokenizer/config sidecars from                  |
| `--complete`     | `false`                | Marker records a full-model (catalog) install, not a partial `-g` subset |
| `--force`        | `false`                | Re-verify every file against upstream by content hash                    |
| `--cache-dir`    | `~/.cache/huggingface` | HuggingFace cache directory                                              |
| `--set-token`    | —                      | Store HuggingFace credentials                                            |
| `-o`, `--output` | —                      | Output directory                                                         |

`--complete` marks the selection as the COMPLETE prescribed model — the wizard
passes it, because a catalog install must read as installed (and update-able)
downstream while an arbitrary `-g` subset must not. `--assets-repo` exists
because GGUF quantization repos ship weights only. When
no sidecar `tokenizer.json` sits next to a `.gguf`, the native runtime extracts
the tokenizer embedded in the GGUF, and that extraction marks
`<tool_call>`/`</tool_call>` as special tokens — every decode path then skips
them, the tool-call wrapper is stripped from the output, and tool calling
silently breaks. The flag fetches the base model's `tokenizer.json`,
`tokenizer_config.json`, `chat_template.jinja`, `config.json`, and processor
configs (whichever the repo carries) beside the weights after the download; a
file the GGUF repo itself shipped wins over the base repo's copy. It is
idempotent, so re-running a command with it re-verifies the sidecars without
re-downloading them.

Before any weight byte is fetched, `mlx download model` range-reads the header
of every selected target GGUF (a few 8 MiB reads per part) and runs the same
header check a load runs (Splash `gguf_target` + `model-check`): the file and
split rules, and for qwen35 / qwen35moe (Qwen3.5 / 3.6 / 3.8) the import plan. A refusal names the
target and downloads nothing. A split GGUF is one target, so a selection must
hold every part of it.

A selected GGUF weight whose loader takes a vision projector (header
architecture `qwen35` for Qwen3.5 / 3.6 / 3.8 dense and Clairic, `gemma4`,
`inkling2`, `qwen4exp` for Qwen3.8-Flash-Next, `hy_v4_flash`) also brings the one
`mmproj-*.gguf` in its own repo folder that the loader pairs with it; for
`qwen4exp` and `hy_v4_flash`, when that folder holds none, the one in its parent
folder. Gemma 4 and Inkling 2 take `mmproj-<weight file name>`
first; otherwise the name's precision ranks it: BF16, F16, F32 for `qwen35`,
`qwen4exp`, `hy_v4_flash` and `gemma4`, BF16, F32, F16, Q8 for `inkling2`. Beside a
`qwen35`, `qwen4exp`, `hy_v4_flash` or `gemma4` weight
a name with none of these is never taken (a Q8_0 projector fails that load); beside
an `inkling2` weight it ranks last, as its loader ranks it. Nothing is added
when the globs already select a projector in that folder. The plan lists it as
`vision projector for <weight>`. A repo with none prints `No vision projector
beside <weight> in <repo>: it loads text-only.`; projectors that name no ranked
precision print `No vision projector beside <weight> names a precision its loader
takes (<names>): it loads text-only.`; two at the best precision print
`No single vision projector to take beside <weight> (<names>). Name one with -g.`
Other architectures (`qwen35moe`, `clef`, `muse-glimmer`, `deepseek41`) get
none. The projector is never a weight, so a
selection of only a projector still writes no marker. To add the projector to
an install that lacks it, run the same command again: present weights are
skipped, and a glob run whose matched files are all on disk still fetches the
projector when the header of a weight there says its loader takes one. With `--assets-repo`:

```bash
mlx download model -m unsloth/Qwen3.8-27B-GGUF -g "*UD-Q4_K_XL*" \
  --assets-repo Qwen/Qwen3.8-27B
```

### Datasets

```bash
mlx download dataset
```

Default dataset: `openai/gsm8k`. Parquet inputs are automatically converted to JSONL via `convertParquetToJsonl()`.

| Flag               | Default        | Purpose                |
| ------------------ | -------------- | ---------------------- |
| `-d`, `--dataset`  | `openai/gsm8k` | HuggingFace dataset id |
| `-r`, `--revision` | —              | Dataset revision       |
| `-o`, `--output`   | —              | Output directory       |

## `mlx convert`

The convert command uses `--input` / `--output` (not `--model`).

### Dtype conversion

```bash
mlx convert --input ./model --output ./model-bf16 --dtype bf16
```

### Quantization (affine, default)

```bash
mlx convert --input ./model --output ./model-q --quantize --q-recipe mixed_4_6
```

### Unsloth MXFP and DGX tensor-class recipes for Qwen3.5 and SafeTensors Gemma4 MoE

For verified dense and MoE Qwen3.5/Qwen3.6-family checkpoints and the exact
SafeTensors Gemma-4-26B-A4B MoE shape, the fixed
[Unsloth class map](https://unsloth.ai/docs/models/qwen3.6#nvfp4) is
available in two forms. The Apple map translates FP8-class weights to MXFP8;
the DGX map retains NVFP4 weight storage and stores plain E4M3 FP8 weights with
one scale per output channel.
Neither map accepts `--imatrix-path`. AWQ pre-scaling divides weight columns by up to ~56x,
which drives an NVFP4 block scale below the E4M3 minimum and annihilates the block, so the
converter refuses the combination. Plain affine Unsloth still requires an imatrix.
These fixed maps need no replacement: their encoders are data-free and choose
their own block scales. See [Data-free encoder tuning](#data-free-encoder-tuning).

```bash
# Apple MXFP variant: replace NVFP4 with MXFP4
mlx convert -m qwen3_5_moe -q --q-recipe unsloth --q-mxfp \
  -i ./qwen3.5-35b-a3b -o ./qwen3.5-35b-a3b-unsloth-mxfp4-mlx

# DGX weight variant: retain NVFP4
mlx convert -m qwen3_5_moe -q --q-mode nvfp4 --q-recipe unsloth \
  -i ./qwen3.5-35b-a3b -o ./qwen3.5-35b-a3b-unsloth-nvfp4-mlx

# Gemma4 MoE Apple MXFP variant
mlx convert -m gemma4 -q --q-recipe unsloth --q-mxfp \
  -i ./gemma-4-26b-a4b-it -o ./gemma-4-26b-a4b-it-unsloth-mxfp4-mlx

# Gemma4 MoE DGX weight variant
mlx convert -m gemma4 -q --q-mode nvfp4 --q-recipe unsloth \
  -i ./gemma-4-26b-a4b-it -o ./gemma-4-26b-a4b-it-unsloth-nvfp4-mlx
```

For Qwen, early FFNs use the low class; the final eight FFNs, attention
q/k/v/o, GDN qkv/z/out, and `lm_head` use the high class. For Gemma4 MoE, every
dense and expert FFN uses the low class, attention q/k/v/o uses the high class,
and there is no final-eight or `lm_head` exception. The low class is MXFP4 4/32
with `--q-mxfp`, or NVFP4 4/16 with `--q-mode nvfp4`; the high class is MXFP8
8/32 on Apple or `fp8_e4m3` (raw E4M3 `[N,K]` weights + BF16 `[N,1]` dequant
scales) in the DGX artifact. Runtime activations remain A16 for both DGX weight classes:
NVFP4 uses standard MLX weight-only quantized matmul, while plain FP8 weights
are reconstructed to BF16 once at load. This is a data-free tensor-class and
serialized-weight-format port when no imatrix is supplied. It does not include
Unsloth's calibrated NVFP4 global scales, W4A4/W8A8 activation execution, or
calibrated FP8 KV-cache scales, and it does not claim upstream numerical or
performance parity. Embeddings, routers, GDN a/b, vision/audio, MTP,
norms, recurrent parameters, and other unmatched tensors remain BF16. Gemma
expert imatrix pre-scaling is not inferred from flat GGUF statistics. Plain affine Unsloth alone keeps
the legacy Dynamic 2.0 recipe.

### Data-free encoder tuning

All three float block formats leave quality on the table in the encoder itself,
with no calibration data involved. The converter closes all three in its own
encoders: there is no flag and no untuned mode. Tuning changes what the
checkpoint stores, never what the model computes — every rule below is exact in
weight space or strictly closer to the source weights, and none of them touches
an already-quantized body.

Which rule you get follows from the **format**, not from a flag, so it does not
matter how a tensor arrived at that format: any tensor emitted as MXFP4 or MXFP8
goes through the in-tree encoders — via `--q-mxfp`, via `--q-mode mxfp4` /
`--q-mode mxfp8` directly, or via `--q-recipe nvidia`, whose fixed map emits both
without `--q-mxfp`. Any dense SwiGLU FFN whose whole `gate`/`up`/`down` trio is
emitted as NVFP4 is preceded by the power-of-two lift — the trio is the unit,
because the three exponents are solved together. One gap: the lift is a
SafeTensors-lane pass, so `mlx convert` from a **GGUF** source emits unlifted
NVFP4 (its MXFP4/MXFP8 tensors are encoder-tuned like any other).

The resulting checkpoints stay byte-compatible with mlx-lm — same codec, same
group size, same sidecars — but their block scales are not the bytes
`mlx_quantize` would have written for the same weights.

**NVFP4 — power-of-two lift.** A block's scale is `amax / 6` stored in E4M3,
whose smallest normal value is `2^-6`. Real FFN weights put essentially every
block scale below that, so the scale carries three bits instead of four and the
smallest blocks round to the zero code and dequantize to nothing. Each dense
SwiGLU FFN is rescaled by a power of two and the inverse folded into the norm
the MLP reads, moving every block scale into the normal band.

The fold is exact, not approximate. RMSNorm computes its reciprocal from the
norm's _input_, so scaling the norm _weight_ scales its output by exactly that
factor; a power of two only shifts an exponent field, so no mantissa and no
rounding decision changes anywhere downstream. silu is not homogeneous, which
pins `gate_proj`'s factor to the inverse of the norm's; the elementwise product
then passes an `up_proj`-side factor straight to `down_proj`'s input. So
`gate == up + down` is forced — three tensors, two degrees of freedom — and the
three exponents are solved together, never greedily per tensor.

A layer is lifted only when its whole `gate`/`up`/`down` trio is bound for NVFP4,
because the three exponents are solved together. A trio with a non-NVFP4 member
has no solution to apply, so it is skipped — counted and warned about, like the
cases below. This is not hypothetical: `--q-mode nvfp4 --q-recipe qwen3_5` hits
it on **every** layer, because that recipe gives `down_proj` one bit more than
the default and the NVFP4 upgrade promotes only 4-bit decisions, leaving
`gate`/`up` NVFP4 and `down` 5-bit affine. Use `--q-recipe unsloth` for a
uniformly NVFP4 FFN.

MoE expert FFNs are **skipped, not lifted** — the skip is counted, and the count
is warned about at the end of the pass, so the gap is visible in the convert and
not only here. On `qwen3_5_moe` the norm the experts read also drives the softmax
router and the sigmoid shared-expert gate, and neither is scale-invariant, so
folding the inverse there would rescale routing while weight-space error
improved. A Gemma4 MoE layer is different — its router reads the raw residual and
its experts read their own `pre_feedforward_layernorm_2`
(`crates/mlx-core/src/models/gemma4/decoder_layer.rs:442-458`) — but its expert
FFNs are skipped too for now. Each Gemma4 MoE layer also carries a dense `mlp`
whose absorber norm nothing else reads, and that dense FFN **is** lifted.

`--dtype bfloat16` (or `float32`) is what gets the full lift. Under `float16` a
layer whose folded norm would fall into the subnormal band — where the fold stops
being exact — is skipped and warned about, with the rest of the model lifted
normally.

**MXFP4 — E8M0 exponent search.** Rounding `log2(amax / 6)` to nearest (MLX's
rule before upstream `02adf7b21`) leaves the block maximum above E2M1's top code
on roughly three blocks in five and clips it. Rounding up (MLX's rule since)
never clips but spends a binade of resolution on the other thirty-one values.
The encoder tries both and keeps the lower squared error. E8M0 has no mantissa,
so those two exponents are the entire candidate set. This needs an in-tree
encoder: `mlx_quantize` takes its scales as output parameters only, so the tuned
encoder — not MLX's — writes every MXFP4 and MXFP8 tensor the converter emits.
MLX's current round-up rule survives as a `#[cfg(test)]` reference, where two
bit-identity tests pin it byte-for-byte against `mlx_quantize` and a third pins
the production dispatch to the tuned one.

**MXFP8 — E8M0 exponent ceiling.** The same defect, the larger blast radius: on
the fixed MXFP map MXFP8 carries 233 of the 401 quantized tensors — every
attention `q/k/v/o`, every GDN `in_proj_qkv`/`in_proj_z`/`out_proj`, the final
eight FFNs and `lm_head` — against MXFP4's 168.

Rounding lands the exponent within a factor of sqrt(2) either side of
`amax / 448`, so exactly half of all blocks get one below their own maximum, and
E4M3 then saturates that maximum by as much as 1.41x. The ceiling cannot: it is
the smallest exponent whose power of two is at or above `amax / 448`. Measured
on real Qwen3.5 and Qwen3.8 attention, GDN and FFN weights, that moves the
relative error from 6.6-8.1% down to a flat 2.66% — a 2.5-3x cut, and 2.66% is
E4M3's own element-grid floor, so what is left is the format rather than the
scale.

MXFP8 does not get MXFP4's two-candidate search, because at eight bits there is
nothing for it to find. E4M3 spans `2^-9` to 448, about `2^17.8` of dynamic
range, so the binade of headroom the ceiling spends costs a block of 32 nothing;
E2M1 spans 0.5 to 6 and the same binade is a quarter of the format, which is why
MXFP4's clip-versus-resolution trade is genuinely balanced and MXFP8's is not.
Run against the per-block optimum on real weights, the ceiling ties it to four
decimals on every tensor while the search costs 55% more encode time
(19.6s versus 30.4s over Qwen3.8-27B's 10.6 G MXFP8 elements). NVIDIA modelopt,
vLLM and CUTLASS all take the ceiling for E8M0, and Blackwell's
`cvt.rp.satfinite.ue8m0x2.f32` does it in hardware. MLX ceils on every backend
since upstream `02adf7b21`, so MXFP8 scale bytes from convert now equal
`mlx_quantize`'s.

The NVFP4 lift and the two MX rules are mutually exclusive by construction. The
lift is a provable no-op on MXFP4 and MXFP8 — E8M0 spans `2^±127` with no
subnormal band, so rescaling by `2^k` shifts every stored exponent by exactly
`k` and leaves every packed element alone.

```bash
# NVFP4 map: the power-of-two lift, applied automatically.
mlx convert -q --q-recipe unsloth --q-mode nvfp4 \
  -i ./Qwen3.8-27B -o ./qwen3.8-27b-unsloth-nvfp4-mlx

# MXFP map: the MXFP4 search over 168 tensors and the MXFP8 ceiling over 233.
mlx convert -q --q-recipe unsloth --q-mxfp \
  -i ./Qwen3.8-27B -o ./qwen3.8-27b-unsloth-mxfp4-mlx
```

### NVIDIA modelopt recipe (data-free MXFP4 port)

`--q-recipe nvidia` ports NVIDIA modelopt's `w4a16_nvfp4-fp8_attn-kv_fp8_cast`
recipe with MXFP4 in place of NVFP4, for both dense `qwen3_5` and MoE
`qwen3_5_moe`. It is a fixed per-layer format map (ignores `--q-bits` /
`--q-group-size`), runs under `--q-mode affine`, and needs no imatrix: FFN +
`lm_head` → mxfp4 4/32, attention q/k/v/o + GDN `in_proj_qkv`/`in_proj_z`/
`out_proj` → mxfp8 8/32, GDN `in_proj_a`/`in_proj_b` + router gates → 8-bit
affine, everything else bf16.

It is supported **only** for `qwen3_5` / `qwen3_5_moe` (the port targets the
Qwen3.5/3.6 hybrid modelopt recipe); passing it with any other `--model-type`,
an omitted one, or a GGUF input is rejected upfront. Other families (e.g.
`gemma4`) need their own recipe.

```bash
# dense
mlx convert -m qwen3_5 -q --q-recipe nvidia \
  -i ./qwen3.6-27b -o ./qwen3.6-27b-nvidia-mxfp4-mlx
# MoE
mlx convert -m qwen3_5_moe -q --q-recipe nvidia \
  -i ./qwen3.6-35b-a3b -o ./qwen3.6-35b-a3b-nvidia-mxfp4-mlx
```

### modelopt NVFP4 ingest (nemotron_h)

`nemotron_h` is an ingest, not a recipe run: the source is NVIDIA's modelopt
checkpoint `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`, which is
**already quantized** (experts, shared experts, and `lm_head` in NVFP4; the
Mamba-2 `in_proj`/`out_proj` in FP8). Ingest preserves NVFP4 byte-for-byte — the
fp4 E2M1 codes and the per-group E4M3 `weight_scale` bytes are both carried
verbatim, and the checkpoint's `weight_scale_2` is carried **separately** as a
Float32 `.global_scale` key (an `[E]` vector for the stacked experts, since it
varies per expert) applied as a scalar on the projection output at runtime.
Folding it into the E4M3 group scales, as an earlier revision did, cost ~8% mean
relative error because the product lands in E4M3's subnormal band; **checkpoints
converted before this change must be regenerated** — the loader rejects one that
has no `.global_scale`. Ingest also re-quantizes the FP8 Mamba-2 projections to
**affine 8-bit group-32** with the checkpoint's static `input_scale` threaded as
`input_amax`. (These were mxfp8 8/32 until the quantization-accuracy pass. On a
per-tensor-E4M3 source, mxfp8 costs 2.96% relative RMS against 0.64% for affine
8/32 — about 4.7x — even with the E8M0 exponent rounded up; with MLX's old
round-to-nearest it was 6.1%. Checkpoints converted before that pass are
rejected at load with a regenerate hint.) No
re-quantization flags apply (`-q`/`--q-recipe` are rejected on this
already-quantized source); the convert is a format/repack pass, not a recipe.
One consequence: the output is no longer loadable by mlx-lm as plain nvfp4.

```bash
mlx convert -m nemotron_h \
  -i .cache/models/nvidia-nemotron-3.5-lightning-30b-a3b-nvfp4 \
  -o .cache/models/nemotron-3.5-lightning-30b-a3b-nvfp4-mlx
```

### Qwen MTP quantization conversion

```bash
mlx convert \
  --input .cache/models/qwen3.6-27b \
  --output .cache/models/qwen3.6-27b-unsloth-nvfp4-mtplx-sidecar \
  --model-type qwen3_5 \
  --quantize --q-mode nvfp4 --q-recipe unsloth \
  --q-mtp cyankiwi
```

`--q-mtp cyankiwi` keeps `mtp.fc` and MTP norms BF16 and packs the MTP layer
linears as 4-bit affine group-size 32 tensors with MTPLX-compatible metadata.
Where those quantized tensors land depends on the model family:

- Dense `qwen3_5` — emitted into a separate `mtp.safetensors` sidecar.
- MoE `qwen3_5_moe` — there is **no sidecar**; the MTP tensors are quantized in
  place and stored inline in the main safetensors shards.

`--q-mtp all` additionally quantizes `mtp.fc` (same dense-sidecar / MoE-inline
split). `--q-mtp split` (alias `drafter`) emits a body checkpoint with **no
`mtp.*` tensors** plus a separate `mtp-drafter/` directory in mlx-vlm's
`qwen3_5_mtp` format (bare-keyed, BF16 MTP head); it does not require
`--quantize`/`--q-recipe` and the body may be BF16 or already-quantized.

| Flag               | Purpose                                                                                                                                                                                                     |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `-i`, `--input`    | Source model directory (required)                                                                                                                                                                           |
| `-o`, `--output`   | Output directory (required)                                                                                                                                                                                 |
| `-d`, `--dtype`    | Target dtype: `float32` / `float16` / `bfloat16`                                                                                                                                                            |
| `-q`, `--quantize` | Enable quantization                                                                                                                                                                                         |
| `--q-recipe`       | One of `mixed_2_6`, `mixed_3_4`, `mixed_3_6`, `mixed_4_6`, `qwen3_5`, `unsloth`, `nvidia`                                                                                                                   |
| `--q-mode`         | `affine` (default), `mxfp4`, `mxfp8`, `nvfp4`, or `sym8`. `mxfp4`/`mxfp8` always use the in-tree encoders, never MLX's; `nvfp4` also applies the power-of-two lift to dense FFNs (SafeTensors sources only) |
| `--q-mxfp`         | Select Unsloth's fixed MXFP tensor-class map, or upgrade eligible decisions for other recipes; MX block exponents are always encoder-tuned                                                                  |
| `--q-mtp`          | Qwen MTP-quant policy: `off`, `cyankiwi`, `all`, or `split` (alias `drafter`)                                                                                                                               |
| `--imatrix-path`   | Path to imatrix file for AWQ pre-scaling                                                                                                                                                                    |
| `--mmproj`         | Vision-encoder conversion path                                                                                                                                                                              |
| `-v`, `--verbose`  | Verbose logging                                                                                                                                                                                             |

### Load Gemma 4 GGUF directly

Gemma 4 accepts a `.gguf` file or a directory containing one text GGUF.
Keep the base model's `config.json` and tokenizer assets beside it. For a
unified vision/audio checkpoint, also keep its matching `mmproj-*.gguf` there.
For example, `Gemma4Model.load('.cache/models/gemma-4-12b-it-qat-q4_0-gguf')`
loads Google's QAT checkpoint without a separate conversion command.

Every load reads the GGUF directly and repacks its supported quantized tensors
into MLX layouts in memory, including the media companion when media is enabled.
A small asset directory holds only config/tokenizer/template files and
`gguf-source.json` (every part of the main GGUF, then the companion); it does
not hold a packed-weight copy of the model. A split qwen35 / qwen35moe GGUF
(`NAME-0000K-of-0000N.gguf`) loads from its first part: every part is found by
name beside it and read as one GGUF (Splash `GgufFile`); a later part or an
incomplete set is refused. Every tensor in a qwen35 / qwen35moe GGUF header must
be one the loader reads, or the load is refused before a weight byte is read
(for example `attn_q.bias`, `rope_freqs.weight`, a fused `ffn_gate_up_exps`).
A header `tokenizer.ggml.eog_token_ids` list and the vocabulary's
`<|endoftext|>` join the stop ids in the asset `generation_config.json`.
Supported source types are F32/F16/BF16, the affine blocks Q4_0, Q4_1, Q5_0,
Q5_1 and Q8_0, MXFP4, the K/IQ formats Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
IQ4_NL and IQ4_XS, and the grid formats IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
IQ2_S, IQ3_XXS and IQ3_S (so every Unsloth `UD-IQ*` / `UD-Q2_K_XL` mix loads
at ggml's byte size).
Later loads reuse the small asset directory, not converted weights.
`MLX_NATIVE_GGUF_CACHE_DIR` overrides that asset root; source files are not
modified. Changes to the source, companion, or tokenizer assets invalidate
asset reuse. A directory with multiple text GGUFs requires an explicit filename.
Existing SafeTensors directories keep their usual load path.

The agent model picker lists Gemma GGUF variants by filename stem and excludes
media projectors and draft files. The QAT 12B checkpoint mixes Q4_0 projections
with a Q6_K embedding; both formats retain their source quantization.

### Load Muse-Glimmer GGUF directly

Muse-Glimmer accepts primary `.gguf` checkpoints, including Q4_K_M and mixed
Dynamic Q4_K_XL variants. Keep the original model's `config.json`,
`tokenizer.json`, and tokenizer/template assets beside the GGUF files. The
agent lists each target by its filename stem, so select an exact variant with:

```bash
mlx agent --model Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL
```

The SDK also accepts the exact file path:

```typescript
import { MuseGlimmerModel } from '@mlx-node/lm';

const model = await MuseGlimmerModel.load(
  '/path/to/muse-glimmer-30b-gguf/Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf',
);
```

A directory containing one primary GGUF also works; multiple targets require
an explicit filename. Existing SafeTensors directories retain their normal
load path. Every load reads the source GGUF and repacks each tensor in memory,
preserving its source K format. Only a small config/tokenizer asset directory
is reused between loads; `MLX_NATIVE_GGUF_CACHE_DIR` overrides that asset root.

An optional DFlash companion is validated and recorded with the target, then
read and repacked alongside it when present. Selection prefers
`dflash-<target-filename>`, then the shared `dflash-kquant.gguf`, then a single
remaining `dflash-*.gguf`. Ambiguous companions produce an error. Changes to
the source, companion, or tokenizer assets invalidate asset reuse. Agent paging
and persistence settings apply to an isolated config overlay of the asset dir;
its `gguf-source.json` symlink keeps the target and DFlash source metadata
attached, and downloaded files are not modified. Muse's runtime currently
supports text input, and neither draft files nor `mmproj` projectors appear as
models.

To rerun the optional inference regression against a downloaded checkpoint (with the cached review fixture at `.cache/benchmarks/gemma4-agent-2026-09-10/inputs.json`):

```bash
MUSE_GLIMMER_GGUF_MODEL_PATH=/path/to/model.gguf \
  vp test run __test__/models/muse-glimmer-native-gguf-e2e.test.ts
```

This replays the pinned review conversation through ordinary decoding and,
when present, DFlash. It checks loading and generation, not performance targets.

### GGUF → SafeTensors

```bash
mlx convert --input ./model.gguf --output ./model-mlx
```

Auto-detected by the `.gguf` extension. Supports BF16, F16, F32, the affine
blocks Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and MXFP4 source types directly, plus the
ggml K/IQ formats Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS and the
grid formats IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S behind
`--gguf-kquant`.

The input is one GGUF file. A part of a split GGUF (`NAME-00001-of-00003.gguf`)
is refused; merge the parts first with `llama-gguf-split --merge`.

#### K-quants (Q2_K .. Q6_K, IQ4_NL, IQ4_XS, IQ1_*, IQ2_*, IQ3_XXS, IQ3_S)

```bash
mlx convert --input ./model-UD-Q6_K_XL.gguf --output ./model-mlx --gguf-kquant
```

Imports llama.cpp / Unsloth-Dynamic K-quant tensors with weights **bit-identical
to llama.cpp's**, at ggml byte size, rather than requantizing into MLX's affine
format — which is lossy, and where it is exact is _larger_ than the source (Q6_K
→ affine needs `group_size=16`, costing an fp16 scale **and** bias per 16 weights
= 8.0 bpw against ggml's 6.5625).

This works because K-quants are algebraically affine per sub-block, so the kernel
is MLX's affine kernel with the scalar `(scale, bias)` load replaced by a
two-level decode:

```
Q4_K/Q5_K   y = d*sc[j]*q - dmin*m[j]   ->  scale = d*sc[j]   bias = -dmin*m[j]
Q2_K        the same at 16-value groups  (sc, m are the two nibbles of one byte)
Q6_K        y = d*sc[j]*(q-32)          ->  scale = d*sc[j]   bias = -32*d*sc[j]
Q3_K        y = d*sc[j]*(q-4)           ->  scale = d*sc[j]   bias = -4*d*sc[j]
IQ4_NL/XS   y = d*sc[j]*grid[q]         ->  the 16-entry codebook, no bias
```

The grid formats are not affine and keep ggml's native words: `.weight` holds
the grid-index words of each 32-value unit, `.scales` the unit's sign indices /
`qh` / scale nibbles, `.biases` the f16 `d`, and the kernels look the values up
in ggml's grid tables (`kquant_grid.h`, the same source for Metal and the CPU
reference), bit-identical to `dequantize_row_*`:

```
IQ2_XXS/XS/S  y = d*(1+2*sc)/8 * (+-grid8[idx][j])    sc a nibble per 32 (XXS) or 16 (XS, S)
IQ3_XXS       y = d*(1+2*sc)/4 * (+-grid4[idx][j])
IQ3_S         y = d*(1+2*sc)   * (+-grid4[idx][j])    9-bit idx (qh), one sign bit per value
IQ1_S/M       y = d*(2*sc+1) * (grid[idx][j] +- 1/8)  computed as d*(2*sc+1)/8 * (8*g +- 1)
```

| source  | mlx-node   | ggml   | note                                  |
| ------- | ---------- | ------ | ------------------------------------- |
| Q6_K    | 6.5625 bpw | 6.5625 | exact parity                          |
| Q4_K    | 4.6250 bpw | 4.5000 | +0.125 for unpacked sub-scales        |
| Q5_K    | 5.6250 bpw | 5.5000 | +0.125, same reason                   |
| Q2_K    | 3.1250 bpw | 2.6250 | +0.5 for unpacked (sc, m) nibbles     |
| Q3_K    | 3.5625 bpw | 3.4375 | +0.125 for unpacked sub-scales        |
| IQ2_XXS | 2.0625 bpw | 2.0625 | native words, exact parity            |
| IQ2_XS  | 2.3125 bpw | 2.3125 | native words, exact parity            |
| IQ2_S   | 2.5625 bpw | 2.5625 | native words, exact parity            |
| IQ3_XXS | 3.0625 bpw | 3.0625 | native words, exact parity            |
| IQ3_S   | 3.5625 bpw | 3.4375 | +4 B/256 for whole-byte scale nibbles |
| IQ1_S   | 1.5625 bpw | 1.5625 | native words, exact parity            |
| IQ1_M   | 1.8125 bpw | 1.7500 | +2 B/256 for the explicit f16 `d`     |

The sub-scales are stored unpacked rather than in ggml's 6-bit (4-bit for Q2_K)
packing: packing would preserve the exact ggml density but breaks the affine
pointer-walk contract and puts a divergent branch in the innermost loop of the
matvec kernel. The codes themselves stay at their ggml width.

`--gguf-kquant` cannot be combined with `--quantize`, `--q-recipe`, `--q-mxfp` or
`--imatrix-path` — the blocks are imported bit-for-bit and never dequantized, so
there is nothing for a re-quantizer to act on. The combination is rejected
upfront rather than silently ignored.

Producing K-quants is not supported; they are consume-only.

#### MXFP4

ggml's MXFP4 block (one E8M0 shared exponent, 32 E2M1 codes) is the OCP MX
format MLX decodes natively, so it lands on MLX's `mxfp4` mode without
`--gguf-kquant`: the importer un-interleaves ggml's nibble halves into MLX's
code order and copies the exponent byte into the uint8 `.scales`; there are no
`.biases`. The decode is bit-identical to llama.cpp's for every exponent code
from 2 up (the only codes real weights use); `config.json` names each tensor
`{bits: 4, group_size: 32, mode: "mxfp4"}`, and 3-D MoE expert stacks take the
existing `mxfp4` gather path.

#### Symmetric formats (Q4_0, Q5_0, Q8_0)

ggml stores these as `w = d * (q - Z)` — one f16 scale per 32 weights, with the
offset derived rather than stored (Z = 8, 16, 128). MLX's affine format is
`w = scale * q + bias`, so the import used to write a `.biases` array whose
every entry was `-Z * scale`: 0.5 bpw of pure redundancy, 681 MB on
Gemma-4-12B-QAT.

The converter now records `symmetric_zero_point` in `config.json` and leaves the
companion off disk; the loader rebuilds it before any layer is constructed. The
reconstruction is bitwise equal to what was stored — `Z` is a power of two, so
the f16 product is exact — and the output lands at ggml's own density:

| source | before     | after      | ggml                                |
| ------ | ---------- | ---------- | ----------------------------------- |
| Q4_0   | 5.0000 bpw | 4.5000 bpw | 4.5000                              |
| Q8_0   | 9.0000 bpw | 8.5000 bpw | 8.5000                              |
| Q4_1   | 5.0000 bpw | unchanged  | — (stores a real per-block minimum) |

These outputs are **not mlx-lm-loadable**, since mlx-lm requires a stored
`.biases` for affine groups — the same trade-off `--q-mode sym8` already makes.
Q4_1 imports keep their biases and stay portable. Reading a symmetric checkpoint
on an mlx-node build that predates the field fails loudly on first forward
("Biases must be provided for affine quantization"), not silently.

### Model-type auto-detection

The converter auto-detects model families and applies family-specific sanitization passes:

- `qwen3_5`, `qwen3_5_moe`
- `gemma4`, `gemma4_unified`
- `paddleocr-vl`, `qianfan-ocr`
- `pp-lcnet-ori`, `uvdoc`

Sharded models are also supported (parses `model.safetensors.index.json`).

Foreign weight formats: Paddle `.pdiparams`, PyTorch `.pkl`.

## `mlx calibrate`

Calibrate per-tensor **FP8 (E4M3) activation `amax`** for an `--q-recipe nvidia`
model so a later inference run reproduces NVIDIA modelopt's
`w4a16_nvfp4-fp8_attn-kv_fp8_cast` **activation** math (W8A8 on the mxfp8
attention/GDN projections).

`mlx convert --q-recipe nvidia` only quantizes **weights**; activations stay
bf16 until calibrated. This command runs the model over the NVIDIA calibration
mix, records each attention/GDN mxfp8 projection's running `max|activation|`
(modelopt `MaxCalibrator` semantics), and writes `input_amax` into the model's
`config.json` **in place** — under the `quantization` block (plus the legacy
`quantization_config` alias when a source config carries one). At load time each
of those projections then
fake-quantizes its input to E4M3 (`from_fp8(to_fp8(x·448/amax))·amax/448`) before
the matmul. Only the mxfp8 attn/GDN sites (`self_attn.{q,k,v,o}_proj`, GDN
`in_proj_qkv`/`in_proj_z`/`out_proj`) are calibrated; the mxfp4 FFN keeps bf16
activations (modelopt is W4A16 there), and the affine a/b, gates, lm_head, and
embeddings are untouched.

> Apple GPUs have no FP8 matmul hardware — this is **fake-quant for numeric
> parity, not speed**. Expect no throughput change, only a small activation
> quantization error matching modelopt.

```bash
mlx calibrate \
  -i ./qwen3.6-27b-nvidia-mxfp4-mlx \
  --dataset ~/.cache/nvidia-calib/cnn_nemotron_v2_calib.jsonl \
  --calib-size 1024 --calib-seq 512
```

| Flag            | Purpose                                                                        |
| --------------- | ------------------------------------------------------------------------------ |
| `-i`, `--input` | Model directory to calibrate in place (an `--q-recipe nvidia` model, required) |
| `--dataset`     | Calibration JSONL of `{"text": "..."}` rows (required)                         |
| `--calib-size`  | Number of dataset rows to run (default `1024`, matching modelopt `hf_ptq`)     |
| `--calib-seq`   | Approximate prefill length per row in tokens (default `512`)                   |

The default calibration mix is `cnn_dailymail` + Nemotron-Post-Training-v2,
1024 samples at seq-len 512 (modelopt `hf_ptq` defaults); a 1024-row subset ships
at `~/.cache/nvidia-calib/cnn_nemotron_v2_calib.jsonl`. Running on a non-nvidia
(no mxfp8 attn/GDN) model calibrates 0 projections and leaves `config.json`
unchanged.

## `mlx eval`

Measures a converted checkpoint's **output quality** against a bf16 reference:
teacher-forced NLL and perplexity, top-1 agreement, and KL divergence. Every
other quality number in this repo — quantization error, AWQ deltas, recipe
comparisons — is **weight-space** error, which says how far a dequantized tensor
sits from the original and nothing about what the model emits.

Two steps. The bf16 reference runs **once**; every candidate is then scored
against what it wrote.

```bash
mlx eval cache --teacher .cache/models/qwen3.8-27b \
  --dataset eval.jsonl --cache /tmp/teacher-27b --rows 64 --seq 512

mlx eval score --model .cache/models/qwen3.8-27b-unsloth-nvfp4-mlx \
  --cache /tmp/teacher-27b
```

```text
model            .cache/models/qwen3.5-0.8b-q4
teacher          .cache/models/qwen3.5-0.8b
rows/positions   4 / 322
nll              3.6660   (teacher 3.5166, +0.1494)
perplexity       39.095   (teacher 33.669, +16.11%)
kl_topk          0.13782  (K=512, teacher tail mass 0.04045)
top1_agreement   77.64%
```

| Flag            | Purpose                                                                                                                                                                                                                                                                                                                                                                                                               |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--teacher`     | Reference checkpoint, normally bf16 (`cache` mode, required). `--teacher` and `--model` take a checkpoint directory or a prepared GGUF asset directory (the one holding `gguf-source.json`)                                                                                                                                                                                                                           |
| `--model`, `-m` | Candidate checkpoint to score (`score` mode, required)                                                                                                                                                                                                                                                                                                                                                                |
| `--dataset`     | Eval JSONL of `{"text": "..."}` rows (`cache` mode, required)                                                                                                                                                                                                                                                                                                                                                         |
| `--cache`       | Teacher cache directory (required in both modes)                                                                                                                                                                                                                                                                                                                                                                      |
| `--rows`        | Dataset rows to capture (default `64`)                                                                                                                                                                                                                                                                                                                                                                                |
| `--seq`         | Tokens kept per row (default `512`, minimum `2`)                                                                                                                                                                                                                                                                                                                                                                      |
| `--top-k`       | Retained support per position (default `1024`, clamped to the vocabulary)                                                                                                                                                                                                                                                                                                                                             |
| `--logit-chunk` | Positions per head projection (default `64`)                                                                                                                                                                                                                                                                                                                                                                          |
| `--kv-format`   | Candidate K/V format of the block-paged pool, `int8` or `bf16` (qwen3_5 and qwen3_5_moe; unset = the load default: int8 on Metal at head 256 and BF16 compute, else bf16). A paged load scores through the pool. The report's `kv_format` names the resolved one                                                                                                                                                      |
| `--activations` | Candidate int8 activations, `auto` or `bf16` (qwen3_5 and qwen3_5_moe; unset = the load default: `bf16`, the candidate loads with no DFlash2 draft): `auto` scores int8 queries over an int8 pool for rows at position 7,168 or later, on M5 and later ([models.md](models.md#int8-queries-activations-qwen3_5-and-qwen3_5_moe)). The report counts `int8QueryLaunches` / `bf16QueryLaunches` (text line `attention`) |
| `--depth-edges` | Comma-separated, strictly increasing positions, e.g. `7168,16384,32768,65536` (`score` mode): the report adds the same metrics per position range (`depth` in the JSON, one `depth` line per range in the text). Position `p` is the row at KV position `p`                                                                                                                                                           |
| `--json`        | Emit the report as one JSON object (`score` mode), for A/B scripting                                                                                                                                                                                                                                                                                                                                                  |

**Reading the numbers.** `nll`, `perplexity` and `top1_agreement` are exact over
the full vocabulary. `kl_topk` is a KL over a `K+1`-way partition: one term per
cached top-`K` token, plus a single aggregated bucket for everything outside that
support. Both sides keep their own true full-vocabulary normaliser, and
`teacher_tail_mass` is the teacher's share of that last bucket. The bucket is not
cosmetic — the top-`K` terms **alone** are not a divergence and go negative
whenever the candidate holds more mass on the teacher's support than the teacher
does, which would rank it better than the teacher's own zero. It is still coarse
outside the support, so a KL is only comparable across checkpoints while
`teacher_tail_mass` stays small; raise `--top-k` if it does not.

**One capture per cache directory.** Give each capture its own `--cache` path.
Rows are written under fixed names, so two `mlx eval cache` runs against the
same directory at the same time interleave their rows, and the one that finishes
last publishes metadata describing a mixture. Nothing detects that afterwards. A
`score` that overlaps a capture IS detected and refused — the capture clears the
metadata before its first row and stamps a new one after its last, and `score`
re-checks it after reading the rows.

**What score refuses.** A candidate must be able to answer for the cached
rows, so `score` requires the same `model_type`, the same `tokenizer.json`
(by digest) and the same vocabulary width as the capture. Width alone is not
enough: score reads its token ids from the cache and indexes the candidate's
logits with the teacher's cached vocabulary indices, so a different tokenizer
would report a finite, plausible number measured on the wrong text. `mlx convert`
copies `tokenizer.json` verbatim, so a quantized checkpoint still matches the
bf16 teacher it came from. The cache is also re-checked after scoring: if a
capture replaced it mid-run, the score is refused rather than reported.

**What the teacher is.** `--teacher` is normally the bf16 model, and every
number is a divergence _from it_. A quantized checkpoint is accepted rather than
refused — anchoring on a released reference, or A/B-ing two recipes against a
shared one, is a real comparison — but the cache records that it was quantized
and `score` prints the fact beside the teacher path. Read a report carrying that
marker as "distance from this checkpoint", never as "distance from bf16".

**Effective versus requested.** The first token of a row primes the forward and
has no target of its own, so a row under 2 tokens scores nothing: `--seq 1` is
raised to 2. `--top-k` is clamped to the teacher's vocabulary, which degrades to
an exact full-vocab KL rather than erroring. The cache records what the rows
actually hold in both cases, so a report's `K=` is the real support width.

**What it does not tell you.** The eval runs the reference AR prefill lane, so it
says nothing about paged KV, MTP or speculative decoding. It also produces no
threshold — whether `+0.15` NLL is acceptable is a judgement about the
checkpoint, not something the tool decides.

Score mode reads its token ids **from the cache** and never re-tokenizes, so a
dataset or tokenizer edit cannot silently produce a comparison against different
text; a candidate whose vocabulary differs from the cache's is refused. Use a
**held-out** eval set — scoring an imatrix-driven or activation-calibrated
checkpoint on its own calibration data is train-on-test and flatters exactly the
recipes a comparison is meant to separate.

`qwen3_5` (dense) and `qwen3_5_moe`, dispatched on `model_type` the same way
`mlx calibrate` is. Other families are refused, not silently approximated.

## `mlx serve`

Runs the shared inference host (`@mlx-node/server/host`) in the foreground: discovers models under the models dir, binds an Anthropic/OpenAI-compatible HTTP endpoint, and loads weights on the first request. By default chat/decision, ASR, TTS and rerank each have one resident slot; `--model-residency single` limits the host to one global slot. Audio-only and rerank-only directories are supported. See [Audio HTTP serving](serve-audio.md) for transcription, speech, SSE and incremental text input, and [reranking](rerank.md) for `/v1/rerank`, `--rerank-config` and resource lifecycle details.

```bash
mlx serve                                        # auto-picked free port
mlx serve --port 8080
mlx serve --port 0                               # ephemeral port, printed on startup
mlx serve --port 8080 --model qwen3.5-9b         # pin the default model
mlx serve --host 0.0.0.0 --auth-token "$(openssl rand -hex 16)"
mlx serve --verbose                              # capture every HTTP turn to a log dir
```

| Flag                          | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--port <n>`                  | Port to bind. Omitted ⇒ a free port is picked. `0` ⇒ ephemeral, real port printed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `--host <h>`                  | Bind address (default `127.0.0.1`). Non-loopback exposes local models — pair with `--auth-token`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `--models-dir <dir>`          | Discovery root (default `~/.mlx-node/models`; also `MLX_MODELS_DIR`, `~/.mlx-node/config.json`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `--model <name>`              | Default model. Falls back to `ANTHROPIC_MODEL`, then the first discovered model                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `--preload <name>`            | Start loading this discovered model at boot instead of on its first request. A failed preload is only logged                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `--model-residency <policy>`  | `capability` (default) or `single`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `--kv-format <fmt>`           | `int8` or `bf16` K/V for qwen3_5 / qwen3_5_moe (the block-paged pool; default int8 on Metal at head 256 and BF16 compute, else bf16) qwen4_exp (its pool; default int8 at head 128 or 256, else bf16) and inkling2 (default int8 on its GPU paged backend, else bf16; off that backend an explicit `int8` needs the CUDA fast path). An explicit `int8` the int8 kernels cannot serve fails the load                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `--max-memory <size>`         | Metal memory budget, e.g. `28G` or `2.5G` (K/M/G and KB/KiB… are powers of 1024; a fraction needs a unit; `auto` = unset). It can only lower the automatic budget (working set less 15% and 1 GiB). qwen3_5 / qwen3_5_moe / inkling2 loads size their KV pool and windows from it, and qwen4_exp (Flash Next) and hy_v4_flash (Hy4.1-flash) loads also size their expert store from it; other families ignore it. A value above the automatic budget is ignored with an info log line                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `--max-context <tokens>`      | Context token limit, e.g. `100K` or `1M` (K = 1024 tokens, M = 1,000,000 tokens; `auto` = unset), 1 to 1,048,576 (`1024K`); anything else fails before a load: `--max-context must be 'auto' or a token count up to 1048576, such as 100K or 1M (K = 1024 tokens, M = 1000000 tokens)`. qwen3_5 / qwen3_5_moe / qwen4_exp (Flash Next), inkling2 and hy_v4_flash (Hy4.1-flash) loads take it; other families never see it. Each has its own ceiling, and a larger N fails the load: qwen3_5 / qwen3_5_moe / qwen4_exp take at most 1,010,000 (their YaRN window; `maxContextTokens must be a token count from 1 to 1010000`); inkling2 takes at most its trained window (`max_position_embeddings`, 1,048,576 by default) and has no YaRN (`maxContextTokens N exceeds trained context window T`); hy_v4_flash takes at most 1,010,000 as a cap only: its window is the least of N, its GGUF `context_length` and 262,144, with no YaRN (its admission starts its context ladder there). For the Qwen targets, at or below the native window (262,144) it only caps the window: every published window, preflight and scheduled turn holds at most N tokens. Past the native window the target's RoPE turns on static YaRN (factor N ÷ native, beta_fast 32, beta_slow 1, attention factor 0.1·ln(factor) + 1; the DFlash2 draft keeps its own RoPE) and the plan prices N tokens; YaRN changes answers at every length, so pass more than the native window only when a request needs it. A load whose memory plan holds fewer tokens fails: `--max-context N exceeds the P tokens the model and --max-memory / this Mac's memory allow; omit it or pass at most P` (Splash `ServingRuntime::start`). Default: auto, the window the plan holds |
| `--decode-share <share>`      | Decode time owed per unit of prefill time while other requests generate (Splash `--decode-share`; a finite number of at least 0, anything else fails with `--decode-share must be a nonnegative number such as 0.5`). Higher keeps their output faster during a long prompt and slows that prompt; `0` alternates one command each. qwen3_5 / qwen3_5_moe / inkling2 loads only (their scheduler cuts prefill beside a decoding lane, see [concurrent-inference.md](concurrent-inference.md)); other families never see it. Default `0.5`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `--activations <mode>`        | `auto` (as Splash `--activations`) or `bf16` for qwen3_5 / qwen3_5_moe / inkling2 loads (unset: `auto` for a qwen3_5 load with a DFlash2 draft and for inkling2, `bf16` for a qwen3_5 load with none and for qwen3_5_moe): `auto` lets the paged attention over the int8 pool score int8 queries for every row at position 256 or later (`prefill_plan::int8_query_from`: 8 pages of 32 tokens), in prefill, verify and decode alike, on M5 and later; `bf16` keeps every query bf16. qwen3_5 / qwen3_5_moe keep one disk cache for both modes ([models.md](models.md#int8-queries-activations-qwen3_5-and-qwen3_5_moe)); inkling2's disk cache is keyed by the query precision, so on M5 and later each mode has its own. Other families never see it                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `--idle-release <duration>`   | Time without a request before the engine unwires its memory and frees the weights: seconds, or with an `s`, `m` or `h` suffix, e.g. `30m` (Splash `parse_idle_release`; a Python float before the unit, finite and positive; anything else fails with `--idle-release must be off or a positive duration such as 30m, 2h or 600`). Default `10m`. `off` keeps both, though `POST /v1/memory/release` still frees the weights. The residency of qwen3_5 / qwen3_5_moe / qwen4_exp lapses after the same time (`setResidencyKeepAlive`); the release unloads the resident chat model (its KV pool, prefix cache and sessions go too) and the next request loads it again. `mlx launch claude` and the desktop sidecar use the default                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `--max-cache-disk <size>`     | SSD quota for the DFlash2 states of qwen3_5 / qwen3_5_moe / inkling2 paged loads, with a draft or without one, and for the prefix states of qwen4_exp (Flash Next) and hy_v4_flash (Hy4.1-flash) loads (Splash `--max-cache-disk`): `auto` (default) follows the volume, a quarter of its free space beyond a floor of 10G (5% of a volume under 200G), at most 32G, and stays off when that holds fewer than two states and 1 GiB; a size such as `16G` is held as given while the volume keeps that floor; `0` disables. Anything else fails with `--max-cache-disk must be auto, 0 to disable, or a size such as 16G`. While the cache is on, the memory plan sets one state's staging aside. See [paged-cache.md](paged-cache.md#dflash2-states-on-ssd-qwen3_5--qwen3_5_moe)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `--[no-]persist-cache`        | The paged KV disk cache switch every family shares: the cold tier of qwen3, gemma4, muse_glimmer, lfm2 and lfm2_moe, the qwen3_5 / qwen3_5_moe SSD state tier (persistent on; off, a temporary cache under `$TMPDIR` removed when serve stops), and the inkling2, qwen4_exp and hy_v4_flash SSD state tiers (persistent on; off, a temporary cache under `$TMPDIR` removed when serve stops). Precedence: the flag > `MLX_PERSIST_PAGED_CACHE` > on. serve writes the resolved value to `MLX_PERSIST_PAGED_CACHE` before any load and prints `[mlx] paged KV disk cache: on` / `off`. `--max-cache-disk 0` beside it only turns the qwen3_5, inkling2, qwen4_exp and hy_v4_flash tiers off. At a clean stop serve gives the waiting restore points 6 s to reach the disk. The two forms together fail                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `--cache-dir <dir>`           | Where the persistent qwen3_5 / qwen3_5_moe, inkling2, qwen4_exp and hy_v4_flash state tiers keep their files (default `~/.cache/mlx-node/prefix-cache`, one directory per model and draft, or per model alone on a load without a draft; one shared root limit); fails when the switch is off (`--no-persist-cache` or `MLX_PERSIST_PAGED_CACHE=0`) or beside `--max-cache-disk 0`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `--persist-whole-prompt`      | With the disk cache on, one turn of the restore-allowlisted families (qwen3, gemma4, muse_glimmer, lfm2, lfm2_moe) may write the whole prompt to the cold tier: `MLX_COLD_CAPTURE_BLOCKS_PER_TURN=63125` and `MLX_COLD_CAPTURE_BUDGET_MS=10000` where the env holds no number native parses (a number you set wins). Without it the native default is 128 blocks (2,048 tokens) within 250 ms. The turn ends after the write. No effect with the cache off, and none on the qwen3_5 / qwen3_5_moe state tier. `mlx agent` always passes it. With the cache on, serve prints the limits it ended up with: `[mlx] paged KV disk capture per turn: <blocks> blocks, <ms> ms`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `--thinking-token-budget <n>` | Thinking tokens of a Messages thinking request that sets no budget (no `thinking.budget_tokens`, no `extra_body.thinking_budget`), after which its thinking closes as the chat template closes it (Qwen: `\n</think>`), so the next request's history reuses the reply's cache. Default: no cap. A request whose `max_tokens` the window lowers keeps its share: `budget × max_new ÷ min(max_tokens, budget + max_new)` (Splash)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `--thinking-cycle-guard`      | Messages requests that are not reasoning effort `none` get the native cycle guard: a thought that repeats one exact block of tokens twice, over at least 512 tokens, is closed 64 tokens later, as the budget closes it. Default off. `mlx agent` and the desktop engine pass it                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `--thinking-end-text <text>`  | Plain text (1 to 512 characters, no close tag) written before the template's close when the budget or the guard ends a Messages request's thinking (Splash `--thinking-end-text`), so the model turns to its answer. Default: the close alone. `mlx agent` passes `--thinking-token-budget 12000`, `--thinking-cycle-guard` and Splash's Qwen sentence (`AGENT_HOST_THINKING` in `@mlx-node/server/host/agent-thinking`); `mlx serve` by hand sets none of the three. An addon that predates the guard ignores it and the text                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `--thinking-levels`           | Each model family's thinking levels (`thinkingLevels`; `@mlx-node/server/host` `thinking-levels.ts`, rows in `@mlx-node/lm` family-data): `/v1/models` lists them as `reasoningEfforts`, and a Messages request's `extra_body.reasoning_effort` maps through them, on `/v1/messages/count_tokens` as on `/v1/messages`. Qwen line (qwen3, qwen3_5, qwen3_5_moe, qwen4_exp, nemotron_h, deepseek_v41): Off = effort `none`, Low = 1,024 thinking tokens, Medium = 4,096, High = nothing, and qwen3_5, qwen4_exp and deepseek_v41 (their checkpoint templates read `reasoning_effort`) send Low and Medium with the words `low` and `medium` too; hy_v4_flash: Off · Low · High · Max as its template words; inkling2: Off · Low · Medium · High as its effort numbers; k2_horizon: Low (256) · Medium · High; lfm2, lfm2_moe, muse_glimmer: Low (256) · High; gemma4: none. The default level (High) sends nothing, so a request runs as with no level; a value a family does not list maps as without the flag; `output_config.effort` is never read. Default off. `mlx agent` and the desktop engine pass it                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `--auth-token <tok>`          | Required on every route except `/health`, as `x-api-key` or `Authorization: Bearer`. Also `MLX_SERVER_AUTH_TOKEN`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `-v, --verbose`               | Write every request/response to a log dir                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `--log-dir <dir>`             | Override the log directory (implies `--verbose`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |

`GET /health` is unauthenticated and reports readiness (`ok` / `loading` / `degraded` / `error`), uptime, pid, resident models, and the last load's outcome — the same body `ServerInstance.health()` returns. With an auth token, an unauthenticated poll gets only status, uptime and pid. The full body also carries `kv`: per resident model, `maximum_context_tokens` (the window a default text turn gets) and, when known, `format` (`int8` / `bf16`), `quantization` (`symmetric_int8` / `none`) and `scale_type` (`float32` / `none`), as Splash's `/status` names them.

The full body also carries `weights` (Splash's `/status` `weights`, in `/health` casing): `idleReleaseSeconds` (`null` for `off`), `released`, `restoring` (released and a request or a load runs), `restores` and `restoreFailures` (a reload after a release that failed for want of memory), and `work.releasePending` says the idle release is armed. Released weights with nothing resident still read `ok`.

`POST /v1/memory/release` (needs the token like every route but `/health`) frees the chat weights now, `--idle-release off` included (Splash `_post_memory_release`). It takes no fields: no body, `Content-Length: 0`, or a JSON object whose fields are all `null`. Any other field, or a JSON array, is 400 `this endpoint takes no fields` / `request body must be an object`; a non-JSON `Content-Type` is 415 `Content-Type must be application/json`; a `Transfer-Encoding` is 400. The engine is never asked on those.

| State                                               | Status | Body                                                                                                                                       |
| --------------------------------------------------- | ------ | ------------------------------------------------------------------------------------------------------------------------------------------ |
| server closing                                      | 503    | `code: server_shutdown`, `server is shutting down`, `Retry-After: 1`                                                                       |
| a request in service, a load or a dispatch lease    | 409    | `code: engine_busy`, `the engine is serving requests or restoring its weights; it releases them only while idle`                           |
| otherwise (also nothing resident, already released) | 200    | `{"released": true, "weights": {"idle_release_seconds": 600, "released": true, "restoring": false, "restores": 0, "restore_failures": 0}}` |

`POST /v1/memory/standby` with `{"on": true}` keeps the chat model in memory while the host runs, and loads the one that was used last when none is there; `{"on": false}` starts the idle release again, with the whole time ahead. It needs the token, answers `200 {"on": …}` at once (the load runs behind it), and any other body is 400. While it is on, `idleReleaseSeconds` is `null`. `/v1/memory/release` and `/v1/models/unload` still free the model, until the next request. It is Portato's Standby switch ([dashboard.md](dashboard.md)), and Portato does not pass it on to paired devices; `mlx serve` has `--idle-release off`, which never loads a model by itself.

The idle clock counts from the last `/v1/messages`, `/v1/responses` or `/v1/systemone` request leaving, from the end of a load, and from start-up; `/health`, `/v1/models`, rerank and audio requests do not move it. The 30 s idle `clearCache()` drain keeps its own window. The log says `Weights released after 600 s without a request; the next request restores them` (or `on request`) and, on the reload, `Weights restored in N s`. `count_tokens` after a release loads the model again (Splash counts without the weights).

`GET /v1/models` sets `context_window`, `max_model_len` and `context_length` to the window of the lane a model's default text turn takes once it is loaded: the DFlash2 window when a draft is attached, else the pool window, else (a load off Metal) the flat window. Before a qwen3_5 / qwen3_5_moe model loads, they carry a load-free estimate of that window (`estimateQwen35ContextWindow`: the same memory plan, with the weights' and draft's file sizes as active memory, priced one model at a time in the background at host start). Before a qwen4_exp (Flash Next) model loads they carry its AR window from `estimateQwen4ExpContextWindow` (the store plan and the engine plan from the tensor descriptors alone: no payload read, no asset written; MTP is opt-in, so the default turn is AR); other families, and a model whose estimate failed or has not finished, carry the trained window. With `--max-context N` both estimators price that context, and a qwen3_5 / qwen3_5_moe / qwen4_exp entry shows N until its estimate lands (Splash serves exactly N or does not start); an estimate that refuses N leaves the trained window, and the load fails with the same refusal. Eviction or a swap returns the estimate.

`GET /v1/models?auto_compact_tokens=<n>:<base>` adds `auto_compact_threshold_percent` to each row whose `base` is that name (without case, so every quant of the model) and whose window makes `n` tokens less than 85 % of it: `floor(n × 100 / context_window)`, at least 1. The parameter can repeat, one for each model. mlx-agent reads that field as the point where it compacts a conversation; Portato sends the query for its Auto-compact setting. A value of another form is left out, and with none no row has the field. Every other route ignores the query.

A `/v1/messages` `stop_sequences` match ends decode at the step the model is running (Splash `RuntimeCall.stop`), streaming or not: the reply ends at the match, `stop_reason` is `stop_sequence`, and the turn finishes as a completion, so its KV through the match stays in the prefix cache. The match is found in the visible answer text only (Splash also matches inside thinking and tool calls). `usage.output_tokens` counts the tokens decoded, which can run past the match by the step in flight plus the chunks already queued between the model thread and the server (up to 64 each in the native mailbox, the N-API callback queue and the JS stream queue); Splash counts through the match token. A request with `stop_sequences` streams internally even when the client asked for one JSON response.

`POST /v1/models/unload` removes the resident chat model and its alias names and answers `200 {"unloaded": ["<name>"]}` (an empty list when no chat model is in memory). Like every other route except `/health`, it needs the token only when the server has one (`--auth-token` or `MLX_SERVER_AUTH_TOKEN`); with no token it is open to every client that can reach the port. It does not wait: while a request holds a model for an answer, or a load or a queued load runs, it answers `409` (`conflict_error`). The next request loads the last selected model again. Audio and rerank models stay. When a swap or an unload drops a chat model and no request holds it, the host runs one V8 garbage collection, so the model memory is free in less than a second; the idle cache drain (`MLX_IDLE_CLEAR_CACHE_MS`, default 30 s) then gives the MLX cache back.

`POST /v1/models/refresh` reads the models folder again and answers `200 {"models": <count>}` with the number of models (chat, audio and rerank) it serves now; the token rule is the same. It takes no load lock: a load, a swap or an answer in progress goes on, and a resident model that left the folder stays in memory until the next swap, unload or idle release. A name that is new is served from then on; a name that left the list answers `404`, never another model; the default model stays while it is still there. When the folder or one entry in it cannot be read, it answers `500`, without the folder's path (the engine's log has it), and the list stays as it was. Portato does not pass this route on to paired devices. Calls made during a scan share one more scan after it. `mlx serve` with no model still refuses to start; only the desktop app's engine starts empty.

Like `mlx launch claude`, it applies the launcher engine policy (`MLX_PAGED_PREFILL_CHUNK_SIZE=2048`) unless the variable is already set in the environment.

### Progress pings on `/v1/messages`

While a streaming `/v1/messages` turn runs, the server writes a standard Anthropic `ping` event every 10 s (`MLX_SSE_PROGRESS_INTERVAL_MS` overrides) carrying an `mlx_progress` extension, so a client can show prefill and decode progress on long prompts. The first ping is 10 s after the stream starts. No ping follows `message_delta`, `message_stop` or `error`, and a tick is skipped while the socket is backpressured or the client has gone. Every field is omitted while unknown. `phase` is `queued` while the model thread works on other requests, `slot` while the scheduler cannot start this one (lanes or memory), `prepare` while the thread prepares its prompt and cache, then `prefill`, then `decode`; `wait_ms`, `slot_ms` and `prepare_ms` are the native timers of those waits (integer ms; an older engine sends none). Rates cover the window since the previous ping (the first prefill ping counts from prefill start, the first decode ping from the first token) and are omitted when the window shows no progress. `elapsed_ms` is measured from the start of the response stream. There is no ETA field: clients derive it from `prefill_total - prefill_done` and the rate. Non-streaming requests and `/v1/responses` do not send it.

```
event: ping
data: {"type":"ping","mlx_progress":{"phase":"prefill","elapsed_ms":20000,"prefill_total":4000,"prefill_done":2600,"cached_tokens":96,"prefill_tokens_per_second":200}}
```

| Field                       | Meaning                                                |
| --------------------------- | ------------------------------------------------------ |
| `phase`                     | `queued`, `slot`, `prepare`, `prefill` or `decode`     |
| `elapsed_ms`                | Integer ms since the response stream started           |
| `wait_ms`                   | Native request created → picked up by the model thread |
| `slot_ms`                   | Time the scheduler could not start the request         |
| `prepare_ms`                | Time spent preparing the request before its prefill    |
| `prefill_total`             | Tokens this turn prefills, excluding the cached prefix |
| `prefill_done`              | Tokens of `prefill_total` done so far                  |
| `cached_tokens`             | Prefix tokens reused from the cache                    |
| `prefill_tokens_per_second` | Prefill rate over the last window                      |
| `generated_tokens`          | Tokens generated so far (from `decode` on)             |
| `decode_tokens_per_second`  | Decode rate over the last window                       |

The final `message_delta` of a streamed `/v1/messages` call also carries the measured prefill window in `usage` when
native measured one. `prefill_tokens_per_second` in the same `usage` is prompt tokens ÷ time to first token and
includes setup, so it is not a prefill speed.

| `usage` field    | Meaning                                                                         |
| ---------------- | ------------------------------------------------------------------------------- |
| `prefill_ms`     | The prefill window of this call: `begin_prefill` to the first token sampled, ms |
| `prefill_tokens` | Tokens that window prefilled; present with `prefill_ms`, never alone            |

## `mlx launch claude`

Launches the same inference host as `mlx serve` and spawns Claude Code against it — the entry point for using MLX-Node as a Claude Code backend. Use `mlx serve` when you want the server without a Claude Code child (for example to point another client at it, or to reproduce a wedged sidecar in a terminal).

It loads the default model before Claude Code starts and, when the loaded model publishes a window, sets `CLAUDE_CODE_MAX_CONTEXT_TOKENS` and `CLAUDE_CODE_AUTO_COMPACT_WINDOW` to it (as Splash's installer does), so Claude Code compacts before the server rejects a prompt. A failed load is printed and Claude Code starts without the two variables. A `/model` swap inside Claude Code keeps the first model's value.

## `mlx delegate`

A focused local worker for bounded investigations. It runs on the same
`mlx agent` runtime — requiring a running Portato Desktop local inference host
so concurrent workers share one loaded chat model instead of spawning a
separate `mlx serve` per worker — folded into headless print mode (`-p`) using
the isolated `mlx-delegate`
profile (`agentsMd: false`, `discoverSkills: false`, `read_file` +
`run_terminal_cmd` tools, no subagents, and Claude/Cursor vendor compatibility
turned off so global `~/.claude/CLAUDE.md` and project `CLAUDE.md` do not leak
into the worker).

From a regular terminal, Claude Code, Grok or another caller, approve the bounded
task and its tool execution before passing `--caller-approved`. This also applies
when resuming a session. After approving these read-only investigations:

```bash
mlx delegate github --caller-approved --repo owner/repo 'Inspect PR #42. Return failed checks, exact head SHA and evidence URLs.'
mlx delegate --caller-approved -r SESSION 'Which failure applies to the current head? Return its evidence only.'
```

Without `--caller-approved`, tool calls are auto-reviewed (`--permission-mode auto`).
If a permission check cancels or blocks a turn (or auto-review blocks tool execution
and no answer is produced), `mlx delegate` prints the blocker to stderr and exits
non-zero instead of returning an empty exit-0 success.

Supply the PR, issue or run number, the requested fields, and any query budget
or conditional steps. For a small status check, ask for only the exact values
or compact JSON. The worker is instructed to return an already sufficient tool
result directly, avoid repeated facts, and skip conditional comparisons when
the SHAs match. These are model instructions, not enforced output limits;
requested evidence, uncertainty and incomplete work still belong in the answer.

Delegate runs are tagged as `Delegate` sessions in `~/.mlx-agent/sessions` and
send `x-mlx-client: delegate` so Portato Desktop shows them in **Sessions**
alongside live prefill/decode metrics in **Overview**, **Engine**, and the
**Session Inspector**.

Consume the final print-mode output once. While waiting, check process
completion rather than dumping worker transcripts. `--output-format json` exposes
the structured JSON output for debugging; returning its reasoning and raw tool
results to the caller can erase any token savings. Resolve a specific gap with
a focused follow-up (`-r SESSION`) or the relevant evidence excerpt.

`--caller-approved` switches the worker to `--permission-mode bypassPermissions`;
it does not copy another coding agent's tool approval rules. `--allow-write`
supplies authorization context for GitHub changes already approved in the task;
neither flag grants extra sandbox access.

## `mlx agent`

A fully-local coding agent — MLX Agent, MLX-Node's all-in-one local coding agent (`mlx-agent`, a standalone Rust binary built from the `mlx` branch of `mlx-node/grok-build`). When Portato Desktop's inference host is already running (and no standalone server flags like `--models-dir` or `--kv-format` are passed), `mlx agent` reuses its authenticated loopback endpoint (`~/.mlx-node/desktop/inference.json`) and prefers its already-loaded chat model; otherwise `mlx agent` spawns a fresh `mlx serve --port 0 --auth-token <token>` (whereas `mlx delegate` requires Portato Desktop to be running and refuses to spawn a standalone server). The binary discovers models from the host's `/v1/models` and speaks the Anthropic Messages wire protocol — the same path `mlx launch claude` uses — wired via `GROK_MODELS_BASE_URL` / `GROK_CLI_CHAT_PROXY_BASE_URL` / `GROK_XAI_API_BASE_URL` plus the `XAI_API_KEY` bearer. When spawned standalone, both children die when `mlx agent` exits; only the agent binary owns the terminal. Requires Node.js ≥ 22.19.

```bash
mlx agent                       # interactive session (first run: setup wizard)
mlx agent -p 'summarize this repo'   # headless / print mode
mlx agent -r SESSION            # resume a saved session
mlx agent --models-dir ./models # use a specific local models directory
```

Almost every flag belongs to the agent binary and is forwarded verbatim; `mlx agent` only handles the options below before handing off (`--models-dir`, `--trace`/`--trace-dir`, `--kv-format`, `--max-memory`, `--max-context`, `--decode-share`, `--idle-release`, `--no-persist-cache`, `--max-cache-disk`, `--cache-dir`, and mlx-side help). `--kv-format int8|bf16` is passed to the spawned `mlx serve`, and so are `--max-memory <size>` (as bytes), `--max-context <tokens>` (as a token count), `--decode-share <share>`, `--idle-release <duration>` (as seconds, or `off`) and the two SSD state tier flags; a bad size, count, share, duration or cache flag is a usage error before anything starts. The paged KV disk cache is on by default, as serve's: the agent resolves `--no-persist-cache` > `MLX_PERSIST_PAGED_CACHE` > on and hands the spawned serve an explicit `--persist-cache` or `--no-persist-cache`. A signaled `mlx serve` gets 15 s (Splash `kStop`: its 5 s server close plus its 6 s cache flush) before the agent kills it. The spawned serve also always gets `--persist-whole-prompt`: with the cache on, one turn of the restore-allowlisted families writes the whole prompt prefix to the cold tier (up to 63,125 blocks within 10 s; `MLX_COLD_CAPTURE_BLOCKS_PER_TURN` / `MLX_COLD_CAPTURE_BUDGET_MS` win when set), so a restarted engine restores it instead of prefilling. The turn ends after that write.

Because the backend is the local inference host, `mlx agent` always passes `--disable-web-search` (the upstream server-side `web_search` tool is unavailable offline) and sets `GROK_IMAGE_GEN=0`, `GROK_IMAGE_EDIT=0` and `GROK_VIDEO_GEN=0` unless you exported them yourself. When spawning a standalone `mlx serve`, it passes `--preload <model>` for the `-m` model and starts the agent only once that model is resident (or its load failed), because `mlx-agent` reads the served window from `/v1/models` once at boot.

Use `--reasoning-effort` (alias `--effort`) with `mlx agent` and `mlx delegate` to select reasoning effort for models that support it.

### Model selection and first-run wizard

`mlx agent` discovers local models under the resolved models directory (`--models-dir <dir>`, else `MLX_MODELS_DIR`, else `modelsDir` in `~/.mlx-node/config.json`, else `~/.mlx-node/models`). A dash-leading path must use the `--models-dir=<dir>` form so it is not mistaken for another flag. Dense Qwen3.5/Qwen3.8 `Q<number>_K_XL.gguf` and `Q<number>_K_M.gguf` targets are also discovered when placed directly in that directory, one level inside a downloaded GGUF repository, or in a variant folder of that repository (`<repo>/UD-Q4_K_XL/*.gguf`, the layout `mlx download model -g` writes for repos such as Qwen3.8 Flash Next); each appears under its filename stem. The stem of a split set leaves out `-NNNNN-of-NNNNN` (`Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf` is `Qwen3.8-Flash-Next-UD-Q4_K_XL`), and a split stem that is only a quant tag gets the folder name that names its model in front, without packaging words such as `-gguf` or a quant tag: the repo folder's (`flash-gguf/UD-Q4_K_XL-00001-of-00002.gguf` is `flash-UD-Q4_K_XL`), or a variant folder named after a model, put after the repo folder's unless it starts with it (`pack/Qwen4-8B/Q4_K_M-00001-of-00002.gguf` is `pack-Qwen4-8B-Q4_K_M`). Every other model keeps the id it had when every GGUF went by its full file name, clash names (`<folder>-<id>`) included, so a single `pack/Qwen4-8B/Q4_K_M.gguf` is `Q4_K_M`; a split set then takes its shorter id only when no other model has it, else the same clash name. Gemma 4 GGUF variants, including Q4_0 QAT and K-quant targets, and Muse-Glimmer primary GGUF variants are also discovered by filename stem. Companion files such as imatrix, mmproj, draft, or DFlash2-only checkpoints are not advertised as agent models.

Qwen3.8-27B can use the separate [DFlash2 companion](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)
(about 3.85 GB). Install it from the desktop Models page, or download it separately:

```bash
mlx download model -m z-lab/Qwen3.8-27B-DFlash2 -o ~/.mlx-node/models/qwen3.8-27b-dflash2
```

Keep this directory beside your `Qwen3.8-27B*` target directory or GGUF repository.
The agent, desktop server, and `loadModel` / `loadSession` detect it automatically on
the next model load. One companion serves multiple Qwen3.8-27B quantizations;
it is never listed as a standalone chat model. Detection checks the draft config
and weight file before pairing; the native loader validates the tensors against
the target. It does not attach this shared draft to Qwen3.5 or MoE targets.

An embedded `draft/` takes precedence over the shared companion:

```text
~/.mlx-node/models/qwen38-q4xl/
├── config.json
├── tokenizer.json
├── tokenizer_config.json
├── Qwen3.8-27B-UD-Q4_K_XL.gguf
└── draft/
    ├── config.json
    └── model.safetensors
```

The root config and tokenizer files belong to the Qwen3.8 target. `draft/config.json` must declare `DFlash2DraftModel` in `architectures`; the draft weights stay in that directory exactly as published by z-lab. `draft/` may be a symlink to an existing local Hugging Face checkout. The agent advertises only `mlx/Qwen3.8-27B-UD-Q4_K_XL`, then passes `draft/` to the loader when that target becomes resident. mlx-vlm itself has no equivalent combined layout: it receives the same two paths explicitly through `--model` and `--draft-model`.

For SDK callers, an explicit `draftModelPath` wins over discovery. Set
`autoLoadDraft: false` to load without an automatically discovered Qwen draft.
DFlash2 uses the flat speculative cache lane; downloading it does not promise
a speedup for every workload, and an already resident model is not changed mid-session.

On a fresh run (no explicit `--model`/`--provider`/session flag), it injects the first discovered local model — honoring a persisted `/model` pick when that model is still present — so ambient cloud credentials (e.g. a stray `GROQ_API_KEY`) never win over the local model this command promises.

When no local model exists, an interactive terminal shows a first-run wizard over a curated catalog and downloads the choice via `mlx download model`. It asks at most two questions:

1. **Model to download**: one line per model, the default first, with the size of its recommended build and its description.
2. **Build of {model}**: only for a model with two or more builds, the recommended build first, with size, source and note. A one-build model skips it.

Enter on both questions installs the recommended build of the default model. In a non-interactive shell the wizard prints one `mlx download model` command per model, for its recommended build, instead.

Each model has one recommended build, and the memory of the computer decides (the memory of the card on a CUDA computer):

| Model          | Recommended build                                                              |
| -------------- | ------------------------------------------------------------------------------ |
| Qwen4-35B-A3B  | UD-Q6_K from 64 GB on, else UD-Q4_K_XL; NVFP4-MXFP8 on DGX Spark and RTX Spark |
| Inkling-2-Mini | Original (NVFP4) from 48 GB on, else UD-Q4_K_M                                 |
| Qwen3.8-27B    | UD-Q4_K_XL                                                                     |

The model picker of the app and of the phone marks the same build, and a new conversation starts on Qwen4-35B-A3B when no model is in memory.

Each build installs to its own folder under the models directory. The catalog (`MODEL_CATALOG` in `packages/agent/src/catalog.ts`):

| Model                   | Build      | HuggingFace repo                  | Folder                          | Size      | Globs (`-g`)                                                                |
| ----------------------- | ---------- | --------------------------------- | ------------------------------- | --------- | --------------------------------------------------------------------------- |
| Qwen4-35B-A3B (default) | UD-Q6_K    | `unsloth/Qwen4-35B-A3B-GGUF`      | `qwen4-35b-a3b-gguf-ud-q6_k`    | ~51.9 GB  | `*UD-Q6_K-*.gguf`, `mmproj-BF16.gguf`                                       |
| Qwen4-35B-A3B           | UD-Q4_K_XL | `unsloth/Qwen4-35B-A3B-GGUF`      | `qwen4-35b-a3b-gguf`            | ~47.8 GB  | `*UD-Q4_K_XL-00001-of-00002.gguf`, the Q8_0 Engram file, `mmproj-BF16.gguf` |
| Inkling-2-Mini          | UD-Q4_K_M  | `unsloth/Inkling-2-Mini-GGUF`     | `inkling-2-mini-gguf-ud-q4_k_m` | ~17.7 GB  | `*UD-Q4_K_M.gguf`, `mmproj-BF16.gguf`, `dspark-Inkling-2-Mini-Q8_0.gguf`    |
| Inkling-2-Mini          | UD-Q4_K_XL | `unsloth/Inkling-2-Mini-GGUF`     | `inkling-2-mini-gguf`           | ~18.7 GB  | `*UD-Q4_K_XL.gguf`, `mmproj-BF16.gguf`, `dspark-Inkling-2-Mini-Q8_0.gguf`   |
| Inkling-2-Mini          | Original   | `thinkingmachines/Inkling-2-Mini` | `inkling-2-mini`                | ~20.2 GB  | none (default filter)                                                       |
| Qwen3.8-27B             | UD-Q4_K_XL | `unsloth/Qwen3.8-27B-GGUF`        | `qwen3.8-27b-gguf`              | ~18.6 GB  | `*UD-Q4_K_XL*`, `config.json`, `mmproj-BF16.gguf`                           |
| Qwen3.8-27B             | UD-Q4_K_M  | `unsloth/Qwen3.8-27B-GGUF`        | `qwen3.8-27b-gguf-ud-q4_k_m`    | ~17.5 GB  | `*UD-Q4_K_M*`, `config.json`, `mmproj-BF16.gguf`                            |
| Qwen3.8-Flash-Next      | UD-Q4_K_XL | `unsloth/Qwen3.8-Flash-Next-GGUF` | `qwen3.8-flash-next-gguf`       | ~112.2 GB | `*UD-Q4_K_XL*`, `mmproj-BF16.gguf`                                          |
| Hy4.1-flash             | Q4_K_M     | `AngelSlim/Hy4.1-flash-GGUF`      | `hy4.1-flash-gguf`              | ~169.4 GB | `Hy4.1-flash-Q4_K_M-*`, `mmproj-hy4.1-flash-bf16.gguf`                      |

For each build the wizard runs `mlx download model -m <repo>`, one `-g` per glob,
`--assets-repo <repo>` when the build has one, `--complete`, and
`-o <models dir>/<folder>`. The assets repos are `Qwen/Qwen3.8-27B` (both
Qwen3.8-27B builds), `thinkingmachines/Inkling-2-Mini` (both Inkling-2-Mini GGUF
builds), `Qwen/Qwen3.8-Flash-Next` and `tencent/Hy4.1-flash`, so the tokenizer
sidecars land in the model folder.

The Qwen3.8-27B repo has no plain `Q4_K_M` file; `*UD-Q4_K_M*` takes only
`Qwen3.8-27B-UD-Q4_K_M.gguf`. Both Qwen3.8-27B builds take `mmproj-BF16.gguf`,
the vision tower the loader pairs from the model folder (without it the model
is text-only). The Inkling-2-Mini weight globs end in `.gguf`,
because `*UD-Q4_K_XL*` also matches
`Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file`, a second 17.6 GB copy
(the same holds for UD-Q4_K_M); both GGUF builds also take `mmproj-BF16.gguf`
and `dspark-Inkling-2-Mini-Q8_0.gguf`, which the loader pairs from the model
folder. Inkling-2-Mini Original is the safetensors release (experts NVFP4 and
MXFP8, the rest BF16, its DSpark draft in `mtp.safetensors`): no glob, so the
downloader's default filter applies, and no assets repo, because the repo has
its own `tokenizer.json`. Qwen3.8-Flash-Next's four shards keep their repo
folder and land in `<folder>/UD-Q4_K_XL/`; its second glob takes the repo-root
vision tower `mmproj-BF16.gguf`, which the loader pairs from the shard folder's
parent. The
Hy4.1-flash glob names its two shards: `*Q4_K_M*` would also take the two
`Q4_K_M_MTP_Q8_0*` split sets, 306 GB of other builds. Its second glob takes the
repo's vision tower, `mmproj-hy4.1-flash-bf16.gguf`, which the loader pairs from
the model folder.
Qwen3.8-Flash-Next and Hy4.1-flash are offered only on a machine with at least
96 GiB of RAM. The same repo serves every platform: no build sets a CUDA repo.

A folder is the last part of the build's repo in lower case
(`catalogBuildSlug`). A second build of a repo that another build already
installs adds `-<folderSuffix>` from the catalog (`ud-q4_k_m`), so the first
build of a repo keeps the folder it has always had. For a repo that two builds
share, a folder counts as the build its GGUF file name states, not the build its
name suggests. A manual
`mlx download model` without `-o` writes to `<models dir>/<repo name in lower
case>`, which for a UD-Q4_K_M build is the UD-Q4_K_XL folder; the wizard always
passes `-o`.

K-quants are read directly and repacked losslessly into MLX layout in memory on
every load; only small config/tokenizer assets are cached, not another packed
checkpoint. The Qwen3.8-27B UD-Q4_K_XL file carries its MTP layer inline in its
final GGUF block, so speculative decoding activates automatically (the repo's
separate `MTP/*.gguf` is not downloaded — nothing pairs a GGUF MTP sidecar).
Whether the UD-Q4_K_M file carries that layer is not checked. The wizard
installs no DFlash2 draft; the desktop Models page offers it, and the command
above installs it by hand. See `catalogBuildRepo` in
`packages/agent/src/catalog.ts` for why GGUF replaced the earlier MXFP4/NVFP4
split.

On CUDA, a GGUF load runs its K-quants on the CUDA K-quant kernels
(`crates/mlx-sys/src/cuda/mlx_kquant_cuda.cpp`), which refuse the IQ grid
formats. Only the Qwen3.6 models named in the README "CUDA preview" section have
been run on CUDA.

A more compact Gemma-4-12B entry (mxfp4 MLP + mxfp8 attention, ~9 GB, for smaller machines) is coming and will appear in the wizard once it is published.

### Config home

The agent binary's config home is `~/.mlx-agent` (override with `MLX_AGENT_HOME`; mlx-node passes it to the binary as `GROK_HOME`, and an inherited `GROK_HOME`, `GROK_AUTH_PATH` or `GROK_CONFIG_PATH` is grok-build's own and never reaches it) — it holds `config.toml` (including the persisted `/model` pick), saved sessions, and the rest of the binary's state. `mlx agent` seeds `MLX_PAGED_PREFILL_CHUNK_SIZE=2048` when unset so long prompts keep bounded time-to-first-token on the default paged path.

### Permission gate

The agent binary's own permission system applies. `mlx delegate` drives it headless: `--permission-mode auto` auto-reviews each tool call (the default), and `--caller-approved` switches to `bypassPermissions` once the caller has approved the bounded task.

### Binary subcommands

Leading positionals pass through to the agent binary and run without spawning the inference host — `models`, `sessions`, `export`, `doctor`, `mcp`, `plugin`, `memory`, `config`, `leader`, `login`, `logout`, `setup`, `share`, `usage`, `wrap`, `trace`. `mlx agent -h`/`--help` prints the mlx options above and then the binary's full flag list; `mlx agent --version` is answered by the binary directly, so no local model is needed for either.

`mlx agent update [--check]` is mlx-owned — the binary's own npm-style self-update would fight the managed install, so `mlx agent` intercepts it and downloads the newest `mlx-agent` release (from `mlx-node/grok-build`, pinned by `MLX_AGENT_TAG`) into `~/.mlx-node/bin`. `MLX_AGENT_BIN` points at a locally built binary instead and shadows the managed download.

### Native caches

Direct GGUF loads for Qwen3.5/3.6/3.8 dense and MoE, CLEF, Gemma 4, and
Muse-Glimmer keep small per-checkpoint asset entries under
`~/Library/Caches/mlx-node/native-gguf` on macOS (`~/.cache/mlx-node/native-gguf`
elsewhere). These entries contain config/tokenizer/template files and
`gguf-source.json`, not packed weights: every part of the original GGUF and any
companion are read and repacked in memory on every load. Leases protect assets that can still
be read lazily, while stale/debris cleanup runs under per-key locks.

Qwen3.8 Flash Next reads and repacks routed experts directly from GGUF into
anonymous banks; it writes no derived weight pack. For one release, its load
also sweeps idle, unlocked directories from the retired
`~/Library/Caches/mlx-node/qwen4-packed` cache on macOS
(`~/.cache/mlx-node/qwen4-packed` elsewhere). Exact legacy names, a one-hour
idle grace, and nonblocking legacy locks bound that cleanup; no replacement
cache directory is created.

DeepSeek V4.1 Flash builds its tokenizer and chat template in memory from the
first split's header and streams routed experts from the GGUF on every token
(`F_NOCACHE` reads into anonymous banks); it writes no cache entry and no
derived weights. Download the nine `UD-Q4_K_XL` splits (~500 GB) with
`mlx download model -m unsloth/DeepSeek-V4.1-Flash-1017-GGUF -g "*UD-Q4_K_XL*"`
to an internal SSD: decode speed follows the read rate.

| Env var                     | Effect                                                                                                                                                                                                                                |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MLX_NATIVE_GGUF_CACHE_DIR` | Override the native GGUF asset root (config/tokenizer/template files and `gguf-source.json`).                                                                                                                                         |
| `MLX_GGUF_PAGE_CACHE`       | Direct GGUF load reads: `auto` (default) uses the OS page cache unless the planned read is larger than half physical RAM; `on` always uses it; `off` requests a bypass for load reads. Bypassing does not evict pages already cached. |

## Dashboard

`mlx dashboard` was **removed**. The dashboard is now the Control Panel window of Portato,
the desktop app, opened from the tray — it is served over `app://` and a MessagePort, so
there is no port to bind and no unauthenticated HTTP surface to guard. See
[docs/dashboard.md](dashboard.md).

Its Chat page runs the same `mlx-agent` binary. Work mode runs it as `mlx agent` would, in a folder the user
chooses, with the real `HOME` and `~/.mlx-agent`: its sessions appear in `mlx agent -r` and on the Sessions page,
and a grant saved from a Work permission card (Always allow this command / tool) also applies to `mlx agent` in a
terminal. Chat mode uses its own agent home (`~/.mlx-node/chat/chat-agent`) and has no shell. See
[Chat and Work](dashboard.md#chat-and-work).
