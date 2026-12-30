# Models

## Speech synthesis

`@mlx-node/tts` supports Qwen3-TTS CustomVoice presets and Base reference voice
cloning, plus 1.7B CustomVoice instructions and VoiceDesign descriptions. It
exposes segmented incremental text and instruction events, streaming PCM, WAV
output and CoreAudio playback through one native inference path. See
[Native streaming text to speech](tts.md) for the SDK, CLI and validation details.

## Language models

All language wrappers share a uniform `ChatSession<M>` surface (`send` / `sendStream` / `sendToolResult` / `reset`) driven by the native `chatSessionStart` / `chatSessionContinue` / `chatSessionContinueTool` NAPI entry points. The legacy `model.chat()` / `model.chatStream()` methods are removed from every generative model.

| Model                      | `generate()` | Session API |  Training  | Notes                                                                              |
| -------------------------- | :----------: | :---------: | :--------: | ---------------------------------------------------------------------------------- |
| **Qwen3**                  |     yes      |     yes     | GRPO + SFT | Speculative decoding; paged attention                                              |
| **Qwen3.5 Dense**          |     yes      |     yes     | GRPO + SFT | Hybrid GDN/attention; native MTP; Qwen3.8 DFlash2; VLM variant; split GGUF: part 1 |
| **Qwen3.5 MoE**            |     yes      |     yes     | GRPO + SFT | Compiled C++ forward with expert routing; VLM variant; split GGUF: part 1          |
| **Qwen3.8-Flash-Next**     |      —       |     yes     |     —      | Memory-planned SSD loading and window; native MTP, images, paged QSA, scheduling   |
| **Gemma4**                 |     yes      |     yes     |     —      | Hybrid sliding/global attention + MoE/PLE; DSpark + assistant-MTP spec. decoding   |
| **Muse-Glimmer**           |     yes      |     yes     |     —      | Text decoder; Q4_K import; DFlash; hybrid paged AR                                 |
| **LFM2.5**                 |     yes      |     yes     |     —      | Hybrid conv + attention                                                            |
| **Nemotron 3.5 Lightning** |     yes      |     yes     |     —      | Hybrid Mamba-2 + MoE + attention; native MTP; inference-only                       |
| **DeepSeek V4.1 Flash**    |      —       |     yes     |     —      | Split GGUF; routed experts stream from the SSD; text only; 16,384-token context    |
| **Hy4.1-flash**            |      —       |     yes     |     —      | Split GGUF; experts stream from the SSD; images; 256K context; MTP; scheduling     |

`Qwen3Model | Qwen35Model | Qwen35MoeModel` is the public `TrainableModel` union in `@mlx-node/lm` — Qwen3.8-Flash-Next, Gemma4, Muse-Glimmer, LFM2.5, Nemotron 3.5 Lightning, DeepSeek V4.1 Flash, and Hy4.1-flash are inference-only.

**Freeing a model.** `Qwen35Model`, `Qwen35MoeModel` and `Qwen4ExpModel` have
`dispose()`: the model thread drops the weights, caches and state and exits,
and every later call fails. Other wrappers free at GC. These three families
hold one wired residency for the model's life (Splash `metal::Residency`): the
MLX wired limit stays leased between turns and the paged pool keeps its own
residency set, both requested every 500 ms until `setResidencyKeepAlive(seconds)`
(default 600, `Infinity` = for the model's life) passes without a command. The
server's idle release (`--idle-release`, `POST /v1/memory/release`) unloads the
resident chat model through `dispose()` and loads it again on the next request;
see [cli.md](cli.md). `HyV4FlashModel` has `dispose()` too, but it holds its
wired lease only while turns run (see [Hy4.1-flash](#hy4-flash)).

See [Qwen3.8-Flash-Next](qwen38-flash-next.md) for SSD loading, memory budgets,
the first-split GGUF path, auxiliary MTP/vision weights, and supported media.

**Nemotron 3.5 Lightning reasoning note.** Earlier revisions of this branch documented greedy (`T=0`) thinking turns looping inside the `<think>` block for hundreds of tokens and attributed it to 4-bit expert noise on the NVFP4 checkpoint. **That diagnosis was wrong and is retracted.** The cause was ours: the runtime applied a rotary embedding in all four attention paths, but this model is **NoPE** — HF (`modeling_nemotron_h.py`), vLLM (`nemotron_h.py`) and mlx-lm all run its six GQA layers with no positional encoding, and Mamba-2 carries the sequence modelling. Rotation is identity at offset 0 and grows with position, so short prompts stayed fluent and hid the corruption. `b4b7f58c` removed it and the loops are **gone**: the same prompts now close `<think>` and answer correctly (833 tokens, `finishReason: 'stop'`, verified on the real NVFP4 checkpoint). No sampling workaround is needed — `reasoningEffort` is a free choice again. One runtime behaviour is unchanged and by design: an unclosed `<think>` at the token budget is redacted to `text=""` by `finalize.rs`, so give reasoning turns a generous `maxNewTokens`, or set `thinkingTokenBudget` to force the block closed. `NemotronHConfig` no longer exposes `ropeTheta`, `numLogitsToKeep` or `tieWordEmbeddings` — nothing read any of them, and a NoPE family advertising a RoPE base only invites someone to wire it back in. A tied head is still rejected at parse time.

**MTP & flat/paged numerics note.** Synchronous MTP turns run the flat target path (`run_mtp_whole_turn`) even on paged models: the family declares `supports_paged_attention: false`, and `TurnPlan::resolve` gives a flat-only decoder the flat lane WITH its target rather than dropping the speculation. Only **streaming** MTP turns fall back to paged AR, because the flat speculative core has no streaming arm (`supports_streaming: false`, `crates/mlx-core/src/models/nemotron_h/model.rs`; asserted in both directions by the Metal unit gate `mtp_request_on_paged_model_routes_to_flat_core`). `enableMtp: false` runs the paged executor. Every verify token is forwarded as a sequential `[1,1]` decode, so the MTP committed stream is bit-identical to the flat-path greedy stream. That is asserted, not assumed: `real_mtp_t0_lossless_gate` (a `#[test]` in `crates/mlx-core/src/models/nemotron_h/mtp.rs`) runs plain greedy AR and the MTP loop from the same prompt on a real checkpoint and requires the two committed token sequences to be identical. A separate three-arm logit comparison went further and found **max |Δ logit| = 0.000 between flat AR and flat MTP across all 1497 compared positions** on the NVFP4 checkpoint. The draft head is **stateful and NoPE**: it keeps a per-turn KV cache of its own (its own `k_proj`/`v_proj`, never the backbone's), seeded over the whole prompt during prefill with vLLM's EAGLE token shift and rewound on rejection by a cursor trim to the committed length. Depth is clamped to 1. That seed costs one extra MTP-layer pass over the prompt per turn — real TTFT, so measure it on the checkpoint rather than assuming it is free.

**MTP is OFF by default on this family**, even though `hasMtpWeights()` is true on every shipped checkpoint. `ChatSession` consults the native `mtpAutoEnabled()` getter before auto-setting `enableMtp`, and `NemotronHModel` returns `false` unless `MLX_NEMOTRON_MTP_DEFAULT=1` flips the auto-default fleet-wide (the variable is inventoried in [docs/perf.md](perf.md)). Per call, `enableMtp: true` and `generation_mode: "mtp"` still run MTP regardless. **Any saved NemotronH benchmark recorded while MTP was implicitly on will not reproduce.**

**The throughput half of the justification is retracted.** The switch was originally defended by **30.2 tok/s MTP vs 49.8 tok/s AR (0.56x)**. That number is void — do not cite it. It was taken while the residual stream still escaped to f32, which forced every dense projection to run in f32 and copied the BF16 `lm_head` up to f32 on every forward (2.11 GB vs 0.71 GB peak). Re-measured after the residual-dtype and router-bias fixes landed, on the real v3 NVFP4 checkpoint, same binary and same prompt, two replicates with a cool-down between them:

| Lane     |       rep 1 |       rep 2 |
| -------- | ----------: | ----------: |
| flat AR  | 89.51 tok/s | 87.92 tok/s |
| flat MTP | 89.91 tok/s | 91.62 tok/s |
| paged AR | 90.42 tok/s | 86.29 tok/s |

MTP is now a **wash**, not a 44% loss: **1.004x** (rep 1) and **1.042x** (rep 2) against flat AR, and **0.994x** against paged AR (rep 1: 89.91 / 90.42). Draft acceptance is **0.9539**, and that gauge is `accepted_drafts / depth`, so at the pinned depth of 1 its ceiling is **1.0, not 2.0** — the cycle commits `1 + acceptance = 1.9539` tokens. Acceptance is therefore already near its ceiling; what eats the theoretical speedup is the verify forward, not a weak draft head.

**So the reason the default stays off is concurrency, not a throughput loss.** `enable_mtp == Some(true)` on a turn this model will actually speculate on trips `chat_requires_barrier` in the hybrid scheduler (`crates/mlx-core/src/engine/hybrid_scheduler.rs`), which moves the turn into the **exclusive** lane and out of continuous batching entirely. A streaming MTP turn is not one of them: the flat core has no streaming arm, so the plan resolves it to paged AR and it keeps its scheduled slot. Auto-enabling would trade every session's batching for a speedup that measures as noise. Turning it on for a single un-batched session is a fair choice and now costs nothing measurable — that is the part the old number got wrong.

The residual divergence on this family is between **lanes**, not between AR and MTP. Flat AR and flat MTP are **bit-identical** (max |Δ logit| = 0.000 over all 1497 compared positions, above). Flat and paged decode do still fork, but late and shallowly — on the v3 NVFP4 checkpoint the greedy streams now agree through generated token **#320** (it was #117 before the residual-dtype fix), and the residual is about **one bf16 ULP per position**: median |Δ logit| **0.250** against a mean |top1| of **41.01**, which is exactly one bf16 ULP at that magnitude. Attribute it to block-wise paged-attention accumulation order — not to a dtype seam, and not to speculation. The dtype seam that used to fork the lanes at the very **first** decode token is a separate, closed story.

**That dtype seam is now closed at the source.** The flat cache never had a dtype of its own — `KVCache::update_and_fetch` allocates its buffer with `keys.dtype()`, so it stores whatever the residual stream hands `k_proj`, while the paged pool is byte-allocated for 2-byte elements and hard-casts to bf16. The residual was being widened to f32 by three separate escapes, each in a different file: the Mamba gated RMSNorm (f32 scan output x f32 norm weight), the MoE block (the deliberately-f32 router's `topk_weights` promoting the routed-expert sum), and the shared expert's f32 NVFP4 `global_scale`. All three now restore the block's input dtype at its boundary, matching HF exactly — `NemotronHExperts.forward` ends with `return final_hidden_states.to(hidden_states.dtype)` **before** the shared expert is added, and vLLM's `mamba_mixer2.py` ends with `return self.weight * x.to(input_dtype)`.

Because no single module could observe the composition, the gate lives at the loader:
`loads_synthetic_bf16_checkpoint_and_forwards` (`crates/mlx-core/src/models/nemotron_h/persistence.rs`) drives an all-BF16 3-layer `["mamba", "moe", "attention"]` checkpoint through `load_inner` and asserts the flat KV keys/values **and** the logits all hold `attention::PAGED_KV_IO_DTYPE`. It fails on either the mamba escape or the MoE escape independently (both mutations verified: `left: Float32, right: BFloat16`), which is also the proof that the mamba fix alone was a no-op — `layers_block_type[1]` is `"moe"`, so the residual re-promoted at layer 1, four layers ahead of the first attention layer.

Scope of that proof: it is a synthetic-checkpoint gate over the dense BF16 path. The real NVFP4 checkpoint additionally needs re-conversion (the quantization-accuracy pass changed the on-disk format and the loader now refuses the old one), so treat `crates/mlx-core/tests/nemotron_h_paged_vs_flat_parity.rs` — re-run against a regenerated checkpoint — as the authority on end-to-end lane parity rather than this paragraph. Every stale-format rejection in the loader now ends in one shared sentence naming `mlx convert -m nemotron_h`. The three-arm flat-vs-paged logit comparison quoted above is a diagnostic run, not that gate.

## Embedding model

| Model       | Purpose                                                          |
| ----------- | ---------------------------------------------------------------- |
| **Harrier** | Embedding model (inference-only). Loaded through `@mlx-node/lm`. |

## Vision-language models

| Model               | Backbone                              | Purpose                                                                                                       |
| ------------------- | ------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| **Qwen3.5 VLM**     | Qwen3.5 dense or MoE + vision encoder | General VLM; integrated with paged attention (text-only turns); LRU image-feature cache keyed by content hash |
| **PaddleOCR-VL**    | ERNIE language model + vision encoder | OCR-first VLM; single-turn `VLModel.chat()` entry point (intentionally outside the session API)               |
| **QianfanOCRModel** | InternVL-based                        | Newer OCR/document VLM, exported from `@mlx-node/vlm`                                                         |

## Document processing pipeline

| Model                 | Purpose                                                              |
| --------------------- | -------------------------------------------------------------------- |
| **PP-DocLayoutV3**    | Document layout analysis (RT-DETR + HGNetV2 backbone, 25 categories) |
| **PP-TextDet**        | Text-line detection (DBNet with PPHGNetV2 backbone)                  |
| **PP-TextRec**        | Text recognition (SVTR neck + CTC head, character dictionary)        |
| **PP-DocOrientation** | 4-class orientation classifier (0 / 90 / 180 / 270 degrees)          |
| **PP-DocUnwarp**      | Document dewarping via 2D displacement field (UVDocNet)              |

The pipeline is exposed as `StructureV3Pipeline` from `@mlx-node/vlm`:

```typescript
import { StructureV3Pipeline } from '@mlx-node/vlm';
const pipeline = await StructureV3Pipeline.load(modelDir);
const result = await pipeline.analyze(imageBuffer);
```

## Image generation (Qwen-Image)

`@mlx-node/image` draws and edits pictures with unified **Qwen-Image-2.1** on Apple silicon and NVIDIA CUDA, combining its DiT
transformer (`unsloth/Qwen-Image-2.1-GGUF`), the Qwen3-VL-8B text encoder and vision projector
(`unsloth/Qwen3-VL-8B-Instruct-GGUF`), and the RGBA VAE and processor (`Qwen/Qwen-Image-2.1`).

| Model              | Task                                                                 | Call                   |
| ------------------ | -------------------------------------------------------------------- | ---------------------- |
| **Qwen-Image-2.1** | Draw from words or change/combine 1 to 16 pictures (PNG, JPEG, WebP) | `generate()`, `edit()` |

> **License (non-commercial):** `Qwen-Image-2.1` is licensed under the
> [Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) (Copyright (c) 2026
> Hangzhou Tongyi Laboratory Technology Co., Ltd.) for **research and evaluation only**. Commercial use requires a
> separate commercial license from Qwen (`model-business@notice.qwencloud.com`).

```typescript
import { generateImage, loadQwenImage } from '@mlx-node/image';
const model = await loadQwenImage({
  transformerPath,
  textEncoderPath,
  mmprojPath,
  vaePath,
  vaeConfigPath,
  tokenizerDir,
});
const { png, thumbnail, seed } = await generateImage(model, { prompt: 'a red boat', steps: 20 }, { signal, onStep });
```

- One loaded pipeline serves both `generate()` and `edit()` as well as both speeds: `fast` (20 steps) and `fine` (40
  steps). Guidance (`trueCfgScale: 4.0`) runs only when a non-empty `negativePrompt` is set; otherwise the model runs
  at native `trueCfgScale: 1.0`.
- `onStep` gets `{ step, total, preview }` after each denoising step. `step: 0` says the words are encoded. The preview
  is a JPEG of at most 384 px: the clean picture that the step's prediction implies, decoded by the VAE at a small size.
  Watching a run does not change its picture.
- `signal` stops a run before its next step.
- `offload: true` keeps only one of the text encoder, the transformer and the VAE loaded at a time.
- One model runs one picture at a time and takes at most 4 waiting runs.

`@mlx-node/image/catalog` is addon-free. `findImageFiles(root)` finds the files of `Qwen-Image-2.1` by name (requiring a
Qwen-Image-2.1 RGBA VAE config), at most 3 folders down, so it does not matter which folder holds which file.
`discoverImageModels(root)` lists the model and its available tasks (`create`, and `edit` when `mmproj` is present).

### Over HTTP

The inference host (`mlx serve` and the desktop app) lists `Qwen-Image-2.1` in `GET /v1/models` with `modality: "image"`
and `task: "text-to-image"`, on Apple silicon and NVIDIA CUDA. Every route takes the host's usual authentication.

| Route                         | Body or answer                                                                                           |
| ----------------------------- | -------------------------------------------------------------------------------------------------------- |
| `POST /v1/images/generations` | `{ model, prompt, size?, speed?, seed?, negative_prompt?, stream? }`                                     |
| `POST /v1/images/edits`       | the same and `images: [{ b64_json }]`, in order; without `size` the picture takes the last image's shape |
| `GET /v1/images/state`        | `{ resident: { model, tasks, speed } \| null, running, waiting }`                                        |
| `POST /v1/images/unload`      | `{ unloaded: string[] }`                                                                                 |

- `size` is `"<width>x<height>"`, each side a multiple of 32 and at most 4096. `speed` is `"fast"` (default, 20 steps)
  or `"fine"` (40 steps).
- `stream: true` sends server-sent events: `image_generation.status` (`waiting`, `loading`, `encoding`),
  `image_generation.step`, `image_generation.completed`, or `error`. Without it the answer is
  `{ data: [{ b64_json, thumbnail_b64 }], width, height, seed, steps, speed, timings }`.
- Close the connection to stop the run. One picture is drawn at a time and 4 more may wait; the next one gets `429`.
- The host keeps one unified image pipeline that serves create, edit, fast and fine without reloading. It stays beside a
  chat model only when both fit; a chat load, 10 idle minutes and `POST /v1/models/unload` free it. With less than 32 GiB
  of memory the host loads with `offload`; with less than 16 GiB it refuses.

## ChatSession

`ChatSession<M>` (`packages/lm/src/chat-session.ts`) is the cross-model chat wrapper. It holds a `SessionCapableModel` and exposes:

- `send(message)` / `sendStream(message)` — chat turn rendered from the checkpoint template
- `sendToolResult(...)` / `sendToolResultStream(...)` — feed back a structured tool result through the same template path
- `reset()` — clear conversation
- `primeHistory(history)` / `startFromHistory(history)` / `startFromHistoryStream(history)` — server-side cold-start replay
- `stop(committedText)` — end the in-flight `startFromHistoryStream` turn at the native step it is running, as a completion (Splash `RuntimeCall.stop`). The turn commits `committedText` with no tool calls, its done event carries that text with `finishReason: 'stop'`, and the next `send` replays the full history. A raw-replay family (LFM2) commits its raw reasoning block followed by `committedText`. It returns `false` and changes nothing until the native stream has started, so the caller can retry. The messages server calls it on a stop-sequence match
- `applyChatTemplate(history)` — apply tokenizer chat template (e.g. for token counting)
- `hasBlockPagedCache?()` — paged-cache routing hint

Every role-aware turn sends the full structured history to native code. The checkpoint-provided chat template renders that history, and native KV reuse is allowed only when the rendered token sequence exactly extends the committed cache. A template mismatch safely falls back to full prefill; Rust never manufactures user/tool wire-format strings.

All generative wrappers (Qwen3, Qwen3.5 Dense, Qwen3.5 MoE, Qwen3.8-Flash-Next, Gemma4,
Muse-Glimmer, LFM2.5, Nemotron 3.5 Lightning, DeepSeek V4.1 Flash, Hy4.1-flash, and the VLM
`QianfanOCRModel`) structurally satisfy `SessionCapableModel` — any of
them can be passed to `new ChatSession(model)`.

## Streaming

```typescript
import { loadSession } from '@mlx-node/lm';

const session = await loadSession('./models/Qwen3.5-0.8B');
for await (const event of session.sendStream('Hello!')) {
  if (!event.done) process.stdout.write(event.text);
}
```

The streaming bridge is implemented in `packages/lm/src/stream.ts`: native callback-based methods are captured at module load and re-exposed as `AsyncGenerator` via `_runChatStream`.

### Bounding a thought

`thinkingTokenBudget` closes a thought at its budget the way the chat template closes it (Qwen: `\n</think>`), in every decode lane. Two config inputs extend it (native, `ChatConfig`):

- `thinkingCycleGuard: true` — a thought that repeats one exact block of tokens twice, over at least 512 tokens (periods up to 2,048), gets its budget lowered so it closes 64 tokens later. It only lowers the budget, so every lane obeys it as it obeys the budget. Default off.
- `thinkingEndText` — plain text (no close tag, no special token) written before the template's close when a cut (budget or guard) ends the thought, so the model turns to its answer (Splash `--thinking-end-text`). Unset or `''`: the close alone. A text that breaks the probe's rules (special tokens, more than 64 tokens with the close) is not used.

The result (`ChatResult` and the terminal stream event) reports how the thought ended: `reasoningClose` (`model`, `budget`, `cycle`, `open`; absent when the turn did not start in thinking), `reasoningCutAt` (thinking tokens when a cut began), `reasoningCyclePeriod` and `reasoningStrayCloses` (close tokens after the thought ended). A cut never changes `finishReason`. An addon that predates them ignores the two inputs and sends none of the four outputs; the server reads them as not known (`packages/server/src/native-thinking.ts`). The server sets the three on Messages requests from its options (`thinkingTokenBudget`, `thinkingCycleGuard`, `thinkingEndText`); the desktop engine and the server `mlx agent` starts pass `AGENT_HOST_THINKING` (12,000, on, Splash's Qwen sentence), and its `levels`: the server option `thinkingLevels`, which lists each family's thinking levels on `/v1/models` and maps `extra_body.reasoning_effort` through them (`docs/cli.md`, `--thinking-levels`).

## DeepSeek V4.1 Flash

The `deepseek_v41` runtime (`DeepseekV41Model`) runs DeepSeek-V4.1-Flash-1017 from
the Unsloth split GGUF ([`unsloth/DeepSeek-V4.1-Flash-1017-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF),
`UD-Q4_K_XL`, 9 files, ~500 GB). Keep all nine files in one directory and pass
the first one. The tokenizer and chat template come from the GGUF header; no
other files are needed and nothing is written to disk.

```typescript
import { loadSession } from '@mlx-node/lm';

const session = await loadSession('/models/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf');
const reply = await session.send('Explain in one sentence why the sky is blue.', {
  config: { temperature: 0, maxNewTokens: 64, reasoningEffort: 'none' },
});
```

Scope: text only, inference only, one sequence per model (flat whole-turn
lane, no paged cache, no scheduler), context capped at 16,384 tokens, no MTP or
draft model. `reasoningEffort` maps to the reference encoder's scores (`none` =
chat mode, `minimal`/`low` = 50, `medium`/`high`/`xhigh` = 75, `max` = 100).

Tools: pass `tools` as for any family. Tool prompts are byte-equal to the
model's `encoding.py` goldens and to deepseek-recipe's dsv41 encoder on the
tested cases (tool schemas, `<tool_result>` blocks, reasoning kept in history
once tools are present); there is no `tool_choice`. The model's DSML block
(`<｜DSML｜ calls>…</｜DSML｜ calls>`) comes back as `toolCalls`
(`finishReason: 'tool_calls'`), cut at the emitted `</think>` / `｜DSML｜` ids:
`string="true"` values are strings, `string="false"` values JSON (a value that
is not JSON gives that call `invalid_json`; broken markup gives one
`parse_error` call carrying the raw block). Text the model writes after the
block is dropped, as the recipe's parser does. A literal marker in caller text
(`<｜User｜>`, `<think>`, `｜DSML｜`, …) is replaced by a space before
rendering, so it never becomes a control token. Several invokes in one turn
come back as several calls; `ChatSession` serves one call per turn, so it then
refuses `send` and `sendToolResult` until `reset()` or `primeHistory()` +
`startFromHistory*()` with every result resolved.

How it fits in memory:

```
load    dense weights (attention, router, shared experts, head; Q8_0 codes) ─► resident, ~9.9 GiB
        expert bank = [staging slots | cache slots], one buffer per projection, purgeable between turns
        cache size = admission at load: min(RAM - other apps - 12 GiB, GPU working set) - fixed
        staging    = 2 layers when >= 17 GiB of cache is left after the second (6.72 GiB), else 1
token   attention ─► router ─► expert ids to the CPU (one sync per layer)
        decode : cached experts are used in place; misses are read (pread, no page cache,
                 12 reader threads, ~12.3 GB/s) and repacked (MXFP4) into cache slots;
                 the GPU starts on the ready experts while the misses are read
        prefill: layer by layer over the whole prompt; the experts any row needs are read
                 once per layer; with 2 staging layers the next layer's experts are read
                 ahead from a router prediction for calls of 256+ rows (1K TTFT -30 %,
                 8K -11..-16 %)
        long prompts: layers 20-39 compute only the rows later layers read (same bits)
```

Output does not depend on the cache: each (row, expert) output is computed on
its own and summed in a fixed order, so any cache size, cache policy, read
order or row skip gives bitwise the same logits as the staging-only path. The
math follows the DeepSeek 1017 reference (fp32 router, activation fake-quant at
the reference's sites). The dense weights run `quantized_matmul` on the Q8_0
codes, so their rounding differs from the reference's f32 dequantization (the
greedy ids were checked equal to the reference's on the test prompts). The
model thread computes its f32 matmuls in true f32 whatever `MLX_ENABLE_TF32`
says: NAX GPUs (M5) otherwise run them in TF32, which the reference's f32
router and mixing sites do not tolerate. Other models in the same process keep
MLX's setting.

The admission runs again at every turn. If other apps grew, the expert cache is
dropped to staging only (never shrunk in place); if memory came back, it is
rebuilt larger. Between turns the bank is purgeable, so the OS can take it back.
`model.residencyInfo()` reports the dense bytes, the cache size and slot count,
the staging layers, the fixed bytes and what other apps used at the last
admission. Tuning switches are listed in [perf.md](perf.md#deepseek-v41-flash-ssd-streaming).

Measured on an M5 Max (128 GB, internal SSD), product path (`ChatSession`,
greedy, chat mode, 32 new tokens), each prompt cold in a
fresh process, auto budget. Other apps held ~69 GiB, so the admission gave the
expert cache only ~6-7 GiB:

| Prompt              | Load  | TTFT    | Decode     | Expert cache | Peak footprint |
| ------------------- | ----- | ------- | ---------- | ------------ | -------------- |
| 64 tokens           | 6.3 s | 7.89 s  | 2.09 tok/s | 6.09 GiB     | 23.6 GiB       |
| turn 2 (+63 tokens) |       | 6.83 s  | 2.49 tok/s | 6.09 GiB     | 23.6 GiB       |
| 1K tokens           | 5.9 s | 26.45 s | 2.50 tok/s | 6.69 GiB     | 25.2 GiB       |
| 8K tokens           | 5.9 s | 87.67 s | 2.23 tok/s | 6.22 GiB     | 29.7 GiB       |

Decode grows with the cache: with ~20-24 GiB of cache (other apps ~50-55 GiB)
it measured 2.6-3.0 tok/s. Every miss costs one expert read at ~12.6 GB/s, so
the SSD read rate sets the decode floor. See [perf.md](perf.md#deepseek-v41-flash-ssd-streaming)
for the full row set.

<a id="hy4-flash"></a>

## Hy4.1-flash

The `hy_v4_flash` runtime (`HyV4FlashModel`) runs `tencent/Hy4.1-flash` (and
`tencent/Hy4-flash`) from its split GGUF
([`AngelSlim/Hy4.1-flash-GGUF`](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF),
`Q4_K_M`, two files, about 157 GiB). Pass either shard, their directory, or a
single-file GGUF. The tokenizer and chat template come from the GGUF header.
The weights may be larger than RAM: the routed experts and the Engram rows
are read from the SSD.

```typescript
import { loadSession } from '@mlx-node/lm';

const session = await loadSession('/models/Hy4.1-flash-GGUF/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf');
const reply = await session.send('Explain in one sentence why the sky is blue.', {
  config: { maxNewTokens: 64, reasoningEffort: 'none' },
});
```

Scope: text and images, inference only. The context is at most 262,144 tokens.
The MTP layer (`blk.42`) loads by default and every text turn speculates with
it unless the request sets `enableMtp: false`. Depth defaults to 1; a request may
ask for up to 3; adaptive depth is never used. Sampling defaults come from
`generation_config.json`: temperature 0.9, top_p 1.0. `reasoningEffort` maps
to the template's levels: `none` = `no_think`, `minimal` and `low` = `low`,
`medium`, `high` and `xhigh` = `high`, `max` = `max`. Tool calls come back from
the model's `<tool_calls:…>` block as `toolCalls`; values stay text, object
and array literals parse as JSON, and broken markup gives one `parse_error`
call.

The load admission accepts a Mac with 39 GiB of RAM: its fixed bytes at its
smallest settings (16K context, 2,048-row chunk, MTP on, one staging layer)
are 26.52 GiB, plus the 12 GiB it keeps free for other apps. The catalog
offers the model only from 96 GiB (`minMemoryGb`): the setup wizard, the
Models page and Onboarding hide it below that. A copy already in the models
folder still lists on a smaller Mac, and loads where the admission accepts the
RAM (from 39 GiB).

How it fits in memory:

```
load    dense weights (attention, router, shared experts, head; Q8_0 codes) ─► resident
        MTP layer ─► resident, 2,189,929,600 B (MLX_HY4_MTP=0 leaves it out)
        routed experts ─► two K-quant banks: class A (Q4_K gate/up, Q6_K down, 19 layers),
                          class B (all Q4_K, 22 layers); each = [staging slots | cache slots],
                          purgeable between turns
        Engram rows ─► read by row from the F8 table (the only tensor of shard 2)
        admission: context = the max context, halved until it fits (floor 16,384)
                   chunk   = the largest of 8,192 / 4,096 / 2,048 rows that leaves >= 17 GiB of
                             expert cache, else 2,048
prefill chunks of C rows on a fixed grid; prefix states at block rows of the prompt
decode  router ─► cached experts used in place; misses read from the SSD and repacked into slots
```

The admission runs again at each turn start. It may drop the expert cache to
staging only or rebuild it larger, and then holds a bounded wired lease
(fixed + cache bytes) until the turn ends; in paged mode the lease lasts until
the last open turn closes. After that the bank is purgeable. `maxMemoryBytes`
(`--max-memory`) caps every admission and is the memory governor's limit for
the model. `maxContextTokens` (`--max-context`) caps the context: the
admission starts its ladder there. There is no YaRN past 262,144.

The load picks one of two modes and keeps it:

- **Paged** (the default): the indexed trunk layers keep their K/V in a paged
  pool of 32-row f16 blocks. Each sequence keeps its sliding windows, indexer
  tails, MTP draft and last Engram ids in an owner cell beside the pool.
  Several conversations decode together on the shared scheduler (see
  [concurrent-inference.md](concurrent-inference.md#hy4-flash-lanes)). The
  load runs the engine's warm-up first and registers with the memory governor.
- **Flat**: `MLX_SERVE_FORCE_SERIAL=1` at load, or a GPU whose decode wave holds
  fewer than 2 rows. One sequence, one whole turn at a time, no warm-up
  (`warmup` is `null`) and no governor entry. It is the reference the paged
  mode is checked against.

Both modes reuse the longest cached prefix of a prompt and keep prefix states:
at the block row before the generation prompt, every 8,192 rows below 32,768,
every 32,768 rows from there, and at the turn's end. In paged mode the newest
8 stay in RAM.
They also go to the model's own SSD tier and survive a restart (see
"hy_v4_flash (Hy4-flash) on disk" in
[paged-cache.md](paged-cache.md#ssd-cold-tier-hybrid-families-and-the-auxiliary-sidecar)).

`model.residencyInfo()` reports the admission (dense, fixed, cache and wired
bytes, cache slots per class, staging layers, other apps' bytes), the expert
hits and reads, the bytes read from the shards, the prefix states and their
`prefixDisk*` counters, and in paged mode the wave counters (`decodeWaves`,
`waveRows`, `unionExperts` / `rowExperts`, `missBytesPerToken`,
`hitRateByLanes`, `evalsPerWave`, `prefillChunkStallMs`). `contextLimits()`
gives the admitted window, the prefill chunk and `governorModelId`. Tuning
switches are listed in [perf.md](perf.md#hy4-flash-ssd-streaming). No speed
numbers have been measured yet.

Images: the load pairs a companion `mmproj-*.gguf` vision tower (SigLIP2 ViT
plus projector, `clip.projector_type = "hy_v4_flash"`) from the model's folder,
then its parent folder; it takes the BF16 file before F16 and F32. Every catalog
build (Q4_K_M, SPARK-4Bit-Fast, SPARK-4Bit) downloads
`mmproj-hy4.1-flash-bf16.gguf`. Without that file the model takes text only. A
conversation holds up to 64 images; audio is rejected. An image turn runs as
one whole turn without the MTP draft. The vision weights load on the first image
that misses the prefix cache and the feature cache.

## Qwen3.8 DFlash2

Dense Qwen3.8 targets can attach the external
[`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)
checkpoint at load time:

```typescript
import { loadSession } from '@mlx-node/lm';

const session = await loadSession('./models/qwen3.8-27b-mxfp4-mlx', {
  draftModelPath: './models/qwen3.8-27b-dflash2',
});
const result = await session.send('Explain speculative decoding briefly.', {
  config: { temperature: 0 },
});
```

The companion shares the target embedding and LM head. Its five post-layer
target taps are fused into a sliding draft context; each draft layer applies
two-tap grouped dynamic convolutions around attention and the MLP. A rank-256
selector then walks a conditional path through 16 candidates per position.
At sampled temperatures the runtime retains those sparse conditional
probabilities for exact rejection correction against the target distribution.

The checkpoint's block size 8 means one verified anchor plus seven proposals.
Qwen DFlash2 always uses the checkpoint's full proposal width; `mtpDepth`
does not override it. The final cycle still respects the remaining token budget.
`mtpAdaptiveDepth` is also ignored for this companion. Native MTP and other
draft families retain their own adaptive policies.
An external DFlash2 companion takes precedence over an inline native MTP head.

On Metal, DFlash2 runs on the block-paged KV pool, like Splash: the tapped prefill
writes the prompt into the pool and books each chunk end; every cycle drafts
seven proposals and verifies the anchor plus seven in one fixed 8-row graph
on the pool (dense and MoE), then commits the kept rows and rolls the rest
back without freeing a page. Like Splash, no GDN commit or replay runs per
cycle: each verify folds the previous cycle's kept rows from their tape into
the lane's other GDN cell before its own rows, the commit swaps the two cells
and keeps the verify's tape, and `finish` folds the last kept rows once. A
Metal load whose GDN layers the fused verify kernel cannot run (non-bf16, missing
f32 sidecars, heads not 128 wide) refuses the draft.
The draft state (a second GDN cell and the draft's K/V ring) is priced into
the one pool window, and every turn, DFlash2 or not, takes that window. A
dense DFlash2 text turn is a scheduled lane (verify waves of 2 to 4 lanes,
[concurrent-inference.md](concurrent-inference.md#dflash2-lanes-qwen35-dense));
a media turn runs alone on the Barrier lane. An AR, image or MTP turn drops
the live draft window, and a prefix hit without it prefills the draft context
from 0: parked DFlash2 states have no store on the pool yet, so there is no
cross-turn resume of a draft window that another turn dropped. A Metal load with a
draft and no pool fails.

Off Metal, dense Qwen3.8 uses an eager flat-cache DFlash2 lane. Each turn
cold-starts the draft and prefills the full prompt. Verify blocks run through
ordinary MLX operations; commit trims full-attention K/V to the accepted
frontier and replays each GDN layer's tape from its pre-verify state. Unmasked
128-wide CUDA heads use a register-resident recurrent kernel for prefill,
decode, and accepted-prefix replay; other geometries retain generic ops.
Supported K-quant prefill and verify projections share temporary dense weights
across rows, then release them at turn cleanup or single-row decode. The lane
supports streaming and reports the same DFlash2 cycle and acceptance metrics.
It does not reuse prompt prefixes or DFlash2 SSD states. MoE DFlash2 retains
its Metal pool requirement.

Loading is fail-closed: the loader requires `DFlash2DraftModel`, validates the
target hidden size, vocabulary, tap indices, every expected tensor shape, and
rejects missing or extra tensors before the model becomes available. The
checkpoint ships BF16; the loader quantizes every dense draft projection (`fc`,
attention, MLP and both convolution kernel projections) to affine Q4 with group
size 64, cutting resident draft memory from 3.58 GiB to 1.18 GiB. The selector
projection, codebooks, norms and convolution base kernels keep checkpoint
precision. Q4 was measured against BF16 and Q8 on the same transcripts:
acceptance stayed within noise and time per committed token was lowest (78.23
ms versus 80.97 ms for BF16, summed over short / 6K / 32K). Raw end-to-end
tokens/s changes sign by fixture (Q4 versus BF16: +22.9% / -24.0% / +9.3%)
because each precision decodes a different transcript.
There is no precision switch. The implementation follows the [official DFlash repository](https://github.com/z-lab/dflash)
and [DFlash2 architecture description](https://inco.ai/blog/dflash2/).

## Muse-Glimmer Q4_K and DFlash

Convert Meta's GGUF target, vision projector, and DFlash companion together.
`--gguf-kquant` imports Q4_K, Q5_K, and Q6_K blocks without dequantizing or
requantizing them:

```bash
yarn mlx convert \
  -i ./Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf \
  -o ./muse-glimmer-30b-q4k \
  --config-dir ./Muse-Glimmer-30B \
  --mmproj ./mmproj-kquant.gguf \
  --draft ./dflash-kquant.gguf \
  --gguf-kquant
```

The output contains `model.safetensors`, `vision.safetensors`, and
`draft.safetensors`. The current inference path is text-only; the converter
preserves the vision sidecar, but Muse image/video execution is not wired yet.

When `draft.safetensors` is present, `hasMtpWeights()` returns true and
`ChatSession` enables DFlash unless a call sets `enableMtp: false`. Muse DFlash uses the checkpoint's 16-token parallel
infill block by default. An explicit `mtpDepth` clamps to `[1, 16]`; leaving
both depth knobs unset enables the measured target-AR fallback guard.

Ordinary AR requests use the hybrid full/sliding paged cache and continuous
batching. The default 2 GiB cache admits up to eight sequences for the release
geometry. DFlash uses owner-isolated flat target and draft caches and is a
scheduler barrier, so simultaneous DFlash turns are serialized; set
`enableMtp: false` for request pools where batched concurrency is preferred.

Paged AR prefixes can also survive hot-cache eviction and process restart via
the SSD cold tier. `mlx serve`, `mlx agent`, `mlx launch claude` and the desktop
app turn it on by default (`--no-persist-cache` or `MLX_PERSIST_PAGED_CACHE=0`
turns it off); a library load enables it with `persist_paged_cache: true` in the
model config or `MLX_PERSIST_PAGED_CACHE=1`. Qwen3.5 dense and MoE use a separate
SSD state tier instead, persistent under the same switch (see [paged-cache.md](paged-cache.md#dflash2-states-on-ssd-qwen3_5--qwen3_5_moe)). Muse persists the 13 full-attention layers as
the authoritative block chain and all 39 sliding layers as a companion sidecar
at the same token boundary. A missing, corrupt, or mismatched sidecar discards
the full-group hit and recomputes from the start. DFlash's flat caches are not
persisted, and an unfinished in-flight AR turn uses recompute preemption rather
than publishing partial state.

## Speculative decoding: Gemma4 drafts (DSpark + assistant MTP)

Gemma4 supports two external-draft speculative decoding variants behind one load surface — the loader picks the variant from the draft checkpoint's `config.json`:

- **DSpark** (`deepseek-ai/dspark_gemma4_12b_block7`): a 5-layer draft that proposes a block of up to 7 tokens per cycle from mask tokens, conditioned on tapped target hidden states.
- **Assistant MTP** (`google/gemma-4-{12B,26B-A4B,31B}-it-assistant`, apache-2.0, ~800 MB): Google's official 4-layer draft. Its attention layers are Q-only and read the **target's own KV caches** (last non-KV-shared sliding/full layers) — the draft keeps no KV cache and never prefills. Tokens are drafted one at a time, chained through a hidden-state feedback loop, `mtpDepth` per cycle (default 3). The E2B/E4B assistants (centroid sparse lm_head) are not yet supported and are rejected at load.

Pass `draftModelPath` when loading an external draft:

```typescript
import { loadSession } from '@mlx-node/lm';

const session = await loadSession('./models/gemma-4-12b-it', {
  draftModelPath: './models/dspark_gemma4_12b_block7',
});
// The attached draft flips hasMtpWeights(), so ChatSession auto-enables the
// speculative path; pass `enableMtp: false` per call to opt out.
const result = await session.send('Give a simple recipe for pancakes.', {
  config: { temperature: 0 },
});
console.log(result.performance?.mtpCycles, result.performance?.mtpMeanAcceptedTokensTotal);
```

For a self-contained checkpoint, place the draft's `config.json` and
`model.safetensors` under `<model>/draft/`. Gemma4 discovers that directory
automatically, so `loadSession('./models/gemma-4-12b-it')` enables the same
speculative path without a load option. An explicit `draftModelPath` overrides
the embedded directory.

- **Lossless at T=0** — every committed token is verified by the target model, so greedy output matches the plain autoregressive run (up to inherent bf16 near-ties; see the oracle suites in `crates/mlx-core/tests/gemma4_dspark.rs` and `crates/mlx-core/tests/gemma4_assistant.rs`).
- **Stats** — `ChatResult.performance` reports `mtpCycles` (actual draft+verify cycles executed) and `mtpMeanAcceptedTokensTotal` (mean committed tokens per speculative cycle, including the always-verified token). DSpark's target-only calibration/fallback cycles remain part of the overall token/decode-speed metrics but are intentionally excluded from these MTP acceptance fields.
- **Knobs** — DSpark: with both knobs unset, full draft blocks (7 tokens on the v1 draft) are guarded by a short, per-turn target-AR/DSpark throughput calibration; if speculation loses on the current host and context, the remainder of that turn uses exact target-only decoding. The guard activates only when the generation budget can contain the AR probe plus two full-depth speculative probes; shorter generations preserve the fixed-block schedule. An explicit `mtpDepth` caps and pins the block, disabling the guard unless `mtpAdaptiveDepth: true` opts it back in; `mtpAdaptiveDepth: false` always disables it. Assistant: unset `mtpDepth` defaults to 3 drafts per cycle, explicit values clamp to [1, 8], and `mtpAdaptiveDepth` remains ignored.
- **Memory** — the draft loads alongside the target (~6.9 GB extra for the bf16 DSpark 12B draft; ~0.8 GB for an assistant). Both variants run on the flat KV-cache path; a target config that explicitly enables `use_block_paged_cache` is rejected at load.
- `draftModelPath` is supported by gemma4, qwen3_5 and qwen3_5_moe; other families reject it.

### Int8 K/V cache (`kvFormat`, qwen3_5, qwen3_5_moe and qwen4_exp)

For qwen3_5 and qwen3_5_moe by default on Metal with 256-wide heads, GQA up
to 8 and BF16 compute (`kvFormat: 'bf16'` opts out; `'int8'` forces it), the loader stores the full-attention K/V
(the block-paged pool, or the flat cache of a load without one) as
per-(token, head) symmetric int8 rows with one fp32 scale each
(Splash's target KV format: `scale = max|x| / 127`, quantized on write).
Flat rows are read as int8 by the segmented SDPA kernels (the MTP verify
block kernels take int8 operands straight into `matmul2d`; the AR decode row
uses the int8 vector kernels), while prefill chunks after the first dequantize
the cached prefix to a BF16 temporary for MLX's fused causal SDPA. Halves
the K/V memory (Qwen3.8-27B at 32K: ~1.0 GB saved) and the verify's K/V read
bandwidth; the quality cost is int8 rounding. Teacher-forced vs a bf16-KV
teacher at 8 x 8,192 tokens (tail = positions past the first 2,048-token
chunk, the ones that read int8): Qwen3.6-35B-A3B tail KL 0.0062, top-1
0.9699 (raw 0.0047 / 0.9775); Qwen3.8-27B not measured.
DFlash2 acceptance on 35B is not measured. Qwen3.6-122B (32 x 2 heads) defaults
to int8 pages like the 27B and 35B (its teacher-forced numbers are not measured
yet). Geometries the int8 kernels do not serve default to `bf16`: an f16-compute checkpoint
(`mlx convert --dtype float16`) also defaults to bf16 K/V: the int8 kernels take
BF16 queries. The option sets the block-paged pool (and the flat cache of a
load without one); an explicit `int8` the kernels cannot serve fails the load.
`contextLimits().kvFormat` names the format of the one window
(`effectiveWindowTokens`). `mlx serve --kv-format` and `mlx agent
--kv-format` set it for served qwen3_5 / qwen3_5_moe / qwen4_exp loads.
For qwen4_exp (Flash Next) unset is int8 where the int8 page kernels serve
the head (128 or 256, every released checkpoint), else bf16; the option sets
its one block-paged pool, whose token-major pages hold the indexer's pooled
keys too, and every turn (AR, image, MTP) takes the one window
([docs/qwen38-flash-next.md](qwen38-flash-next.md)). `mlx eval score
--kv-format int8` scores the int8 cache against the same teacher cache and
the report names the format the load resolved.

A qwen3_5 load with a DFlash2 draft, 24 / 4 heads of 256, an int8 pool and no
`paged_block_size` in its config (the Qwen3.8-27B app load) takes Splash's
attention page: 32-token blocks with keys token-major, store identity `Int8 ktm`.
Its first load moves the store an older build wrote on the 16-token page into the
new one, so every stored chat restores at the row it had
([paged-cache.md](paged-cache.md#32-token-pages-with-token-major-keys-qwen3_5-draft-loads)).
The first load after the update is longer by that one move. A downgrade to a build
without 32-token pages makes the moved chats cold.

### Int8 queries (`activations`, qwen3_5 and qwen3_5_moe)

`activations: 'auto'` (Splash `--activations auto`) lets the
paged attention over an int8 pool score int8 query codes against the int8
keys (Splash `q8q`): each (row, query head) is rounded to `clamp(rint(x * 127
/ m), ±127)` with `m` its largest magnitude, and QK is an exact integer
product. `'bf16'` keeps every query bf16. A qwen3_5 load with a DFlash2
draft that names no option takes `'auto'` (as Splash does); a qwen3_5 load
with no draft and a qwen3_5_moe load take `'bf16'` (with no draft every
decode row is an autoregressive row, which reads 5-11 % slower with int8
queries on M5 Max at 8K-25K).

**The rule is the row's position.** A query row at KV position `p` scores
int8 codes iff `p >= 7,168`, on Apple10 GPUs (M5) and later
(`prefill_plan::int8_query_from`: 32 splits × 7 pages × 32 tokens, the depth
from which Splash's verify reads 8 pages per split). It is the same in every
pass: prefill chunks and pieces, verify blocks, plain AR decode, the
scheduler's batched and ragged lanes, and the portable chunk path. A launch
that straddles 7,168 runs as two launches; in a decode launch each row takes
its own rule. So a row takes the same kernel family whatever launch holds
it. "A DFlash2 lane equals the same request alone" stays bit for bit. "Spec = AR"
and "warm equals cold" stay what they are with bf16 queries, closeness on
tie-screened fixtures (X8 in
[vllm-speculative-alignment.md](vllm-speculative-alignment.md#x8-test-contract-strict-byte-equality-not-thresholded-matching)),
but in a wider class: launch shapes round a row apart (an 8-row verify
against a 1-row decode step, a piece against a chunk), from the second layer
on those ULPs reach the queries, and int8 rounding turns some of them into
whole code steps. On the sharp test fixtures, past the threshold, the
spec-vs-AR logits gap is 0.9 to 2.2 times the bf16-query gap (four seeds),
and the teacher-forced distance of 4-row pieces, 48-row chunks, the portable
path and AR decode to one cold prefill is 1.2 to 1.7 times. Within one layer
(the same hidden rows through real 1-row and 8-row projections) a decode row
stays as close to its verify row as with bf16 queries (0.87 to 1.30 times).
Fixtures past 7,168 tokens are screened under the mode they run in, with
about twice the bf16 margin.
Below 7,168 every query is bf16: a launch that ends at or below 7,168 is bit
for bit the `'bf16'` path, and the launch that straddles it runs its rows
below 7,168 as a launch of their own, whose split plan can differ from the
whole launch's (summation order). Never: M1-M4, bf16 pools, head sizes other
than 128 / 256, other families, and drafts.

The decode kernels get the codes from one small kernel per attention layer
(`paged_prefill_attention_query_codes_d128/d256`, the tile's quantizer) and one score scale per
(row, query head); past 7,168 each AR, batched and ragged decode step pays
that one dispatch per attention layer. In one timing run at one GPU clock
(M5 Max, 4 KV heads x 256) the prefill attention's depth cost dropped 21%,
a verify's attention at 150K 17%, and one AR decode step's attention at
151K cost the same with the codes, the code dispatch included (two runs:
median -10% and -5%, minimum -3% and +2%). Teacher-forced on rows of about 7.5K tokens, int8 KV with int8 queries
against a bf16-KV teacher: Qwen3.5-0.8B top-1 0.980, KL 1.2e-3; Qwen3.8-27B
top-1 0.986, KL 1.0e-3. At depth (Qwen3.8-27B UD-Q4_K_XL, one 100K-token and two
36K-token rows of this repository's source and docs, 151,140 positions past
7,168): top-1 0.9925 and KL 1.9e-3 against the bf16-KV teacher (int8 KV with
bf16 queries: 0.9927, 1.6e-3), and top-1 0.9926, KL 2.0e-3 against the int8-KV
bf16-query teacher; every depth bucket up to 100K stays at top-1 >= 0.991 and
KL <= 4.9e-3. Splash turns it on by default on the same GPUs (Apple10 and
later) and the band for default-on is top-1 >= 0.97 and KL <= 0.05; the
qwen3_5 default follows Splash.

**Choosing the mode.** `activations: 'auto' | 'bf16'` in the qwen3_5 /
qwen3_5_moe load options, `mlx serve --activations`, or `mlx eval score
--activations`. The desktop app and `mlx agent` pass no option, so a qwen3_5
load with its DFlash2 draft runs `'auto'`, one with no draft and a
qwen3_5_moe load `'bf16'`.

The SSD state tier has one identity for both modes: its namespace and KV
fingerprint name the pool `Int8` under `'auto'` and `'bf16'` alike (as
Splash's namespace names no mode). Queries are never stored and both modes
write pages of one layout (past 7,168 their values differ, as the queries that
fed them differ), so a state written in one mode restores in the other,
and the stores older builds wrote (bf16 queries, `Int8`) restore under the
`'auto'` default with no cold prefill. A restored chat then runs its new rows
past 7,168 with int8 queries over KV that bf16 queries wrote: other bits
than a cold `'auto'` prefill, the same class as a warm turn against a cold
one. A parity run between the two modes needs a fresh cache dir.

`contextLimits().attentionQueries` is `'int8'` when the load scores int8
queries past the threshold, else `'bf16'`. `mlx serve --activations` sets it
for served qwen3_5 / qwen3_5_moe loads; `mlx eval score --activations` for the
candidate (unset: the same family default), whose report counts `int8QueryLaunches` and `bf16QueryLaunches`.
`mlx eval cache` always captures the teacher with bf16 queries.

**Context windows come from the memory plan.** A qwen3_5 / qwen3_5_moe load
evaluates one memory plan (Splash `evaluateEngineMemoryPlan`) after its
weights are resident: the hard budget is the Metal recommended working set
less 2% of it, at least 1 GiB (Splash `workingSetMarginBytes`: the memory
governor keeps the model inside it), or `maxMemoryBytes` in the load options
when lower, and
each lane's window is what that budget holds after the fixed memory, one
request's recurrent state and the lane's peak transient, in whole KV extents,
capped by the trained context. Every turn takes that one window,
`effectiveWindowTokens` (Splash's one context): AR, image, MTP and DFlash2
turns alike. With a DFlash2 draft the pool lane also holds the draft state (a
second GDN cell and the draft's K/V ring, Splash
`CompositeStateLayout::laneBytes`) beside the pool, and its transient is the
larger of the tapped prefill chunk and the 8-row verify cycle with the free
pool MLX keeps of it (twice the cycle; MLX collects that pool only at 95% of
the working set). On the M3 Pro inputs (27 GiB working set, the 27B and its
draft, int8 pool) that is 221,177 tokens for every turn. Metal DFlash2 runs on
the block-paged pool; dense off-Metal DFlash2 uses the cold-start eager flat
lane described above. On Metal every Qwen3.5 load serves its turns from the
pool (a sym8 checkpoint included); only a load off Metal has none, and it
plans its weights only. The load
log prints the plan and which bound wins (`memory` or `model`). A
`paged_cache_memory_mb` above the plan's pool fails the load with the MiB the
plan allows, and so does an unreadable Metal working set on a paged load.
These families do not read `MLX_PAGED_PER_SEQ_CTX`. A qwen4_exp (Flash Next)
load plans its expert store and its windows from the same budget; see
[Qwen3.8-Flash-Next](qwen38-flash-next.md#memory-and-ssd-residency).

**`maxContextTokens` (`--max-context`).** qwen3_5, qwen3_5_moe and qwen4_exp
loads take a context token limit from 1 to 1,010,000. At or below the native
window (`max_position_embeddings`, 262,144) it only caps: `effectiveWindowTokens`,
the paged preflight and the scheduler hold at most that many tokens. Past the native window the target's RoPE takes static YaRN
(Splash `RopeScaling` / `rotaryInverseFrequencies`: factor = N ÷ native,
beta_fast 32, beta_slow 1, the rotated q/k dims scaled by 0.1·ln(factor) + 1;
image rows take the same table; the DFlash2 draft keeps its own RoPE and is not
capped by its own trained context) and the memory plan prices N tokens. A load
whose plan holds fewer than N fails (`--max-context N exceeds the P tokens the
model and … allow; omit it or pass at most P`), and so does a load past the
native window without a memory plan (only when the device's memory is
unreadable: a load without a pool plans its flat lane, which
`--max-context` caps and refuses like the others). `trainedWindowTokens`
stays native, and the saved `config.json` never carries the factor; the SSD cold-tier key does
(`rope yarn <factor> <native>`). A checkpoint whose RoPE is already scaled
(`rope_parameters.rope_type` or `type` not `default`, or a GGUF
`rope.scaling.type` other than `none`) is refused, and training refuses a model
loaded with YaRN. A hy_v4_flash load takes the limit too, but only caps: its
context is at most the GGUF's `context_length` and 262,144, with no YaRN, and
its admission halves the context from there until it fits.

## Server-side sessions

The HTTP endpoints `/v1/responses` and `/v1/messages` live in `@mlx-node/server` (`packages/server/src/endpoints/`). Both route through a per-model `SessionRegistry` (`packages/server/src/session-registry.ts`) that owns the `ChatSession` lifetimes — clients pass `previous_response_id` and the registry handles resume vs. cold-start replay internally.
