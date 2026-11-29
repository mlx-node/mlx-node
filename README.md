<div align="center">
<img src="images/logo.png" alt="MLX-Node" width="150">
</div>

# MLX-Node

[![npm](https://img.shields.io/npm/v/@mlx-node/cli?label=%40mlx-node%2Fcli)](https://www.npmjs.com/package/@mlx-node/cli)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

MLX-Node runs [MLX](https://github.com/ml-explore/mlx) models from Node.js. It includes language and multimodal inference, an HTTP server, model conversion, and GRPO/SFT training. The public APIs are TypeScript; the native layer is Rust and C++. Python is not required at runtime.

The main target is Apple Silicon with Metal. CUDA source builds are available for Linux on NVIDIA DGX Spark and Windows ARM64 on NVIDIA RTX Spark.

## Install

The CLI requires Node.js 22.19 or newer. The published native binary requires macOS 26 or newer on Apple Silicon.

```bash
npm install --global @mlx-node/cli
mlx download model --model Qwen/Qwen3-0.6B
mlx serve --port 8080
```

Models downloaded by the CLI are stored in `~/.mlx-node/models` by default. Test the server with:

```bash
curl http://127.0.0.1:8080/v1/responses \
  -H 'content-type: application/json' \
  -d '{"model":"qwen3-0.6b","input":"Write a haiku about TypeScript."}'
```

The CLI also includes two ways to run a coding agent against a local model:

```bash
mlx agent
mlx launch claude
```

Run `mlx --help` for the full command list. See [docs/cli.md](docs/cli.md) for command options and model conversion examples.

## Library

Install the language-model package directly if you do not need the CLI:

```bash
npm install @mlx-node/lm
```

```typescript
import { homedir } from 'node:os';
import { join } from 'node:path';

import { loadSession } from '@mlx-node/lm';

const modelPath = join(homedir(), '.mlx-node', 'models', 'qwen3-0.6b');
const session = await loadSession(modelPath);

const first = await session.send('Write a haiku about TypeScript.');
console.log(first.text);

const followUp = await session.send('Make it shorter.');
console.log(followUp.text);
```

`ChatSession` owns the conversation and KV cache. The same API supports regular turns, streaming, tool results, and reset:

- `send()`
- `sendStream()`
- `sendToolResult()`
- `reset()`

See [docs/models.md](docs/models.md) for loading options and model-specific behavior.

## Models

| Type             | Models                                                                         | Notes                                                            |
| ---------------- | ------------------------------------------------------------------------------ | ---------------------------------------------------------------- |
| General          | Qwen3, Qwen3.5/3.6 Dense and MoE, Gemma4, LFM2, LFM2.5, Nemotron 3.5 Lightning | Qwen models support GRPO and SFT; others inference-only          |
| SSD              | [Qwen3.8-Flash-Next](docs/qwen38-flash-next.md)                                | Text, images, native MTP, paged cache; inference-only            |
| SSD              | [DeepSeek V4.1 Flash](docs/models.md#deepseek-v41-flash)                       | Split GGUF, experts read from the SSD per token; text only       |
| Vision           | Qwen3.5/3.6 VLM, Gemma4 VLM, PaddleOCR-VL, Qianfan OCR, PP-StructureV3         | General vision, OCR, and document processing                     |
| Audio            | Qwen3-ASR                                                                      | Offline, streaming, and meeting transcription                    |
| Speech synthesis | [Qwen3-TTS](docs/tts.md)                                                       | Streaming CustomVoice and Base voice cloning via `@mlx-node/tts` |
| Embedding        | Harrier                                                                        | Embedding inference                                              |
| Reranking        | [Jina Reranker v3 / v3.5](docs/rerank.md)                                      | BF16, affine 4-bit and MXFP4; SDK, HTTP and CLI                  |

The detailed support matrix is in [docs/models.md](docs/models.md).

## Server

`mlx serve` scans the models directory and loads a model when it is first requested. By default it keeps one chat/decision, one ASR, one TTS and one reranker resident. Use `--model-residency single` for a single global slot; see the [resource lifecycle](docs/rerank.md#architecture-and-operations) for disposal behavior.

```bash
mlx serve
mlx serve --port 8080 --model qwen3-0.6b
mlx serve --host 0.0.0.0 --auth-token "$(openssl rand -hex 16)"
```

The server implements:

- `POST /v1/responses`
- `POST /v1/messages`
- `POST /v1/messages/count_tokens`
- `GET /v1/models`
- `POST /v1/rerank` — see [reranking protocols and examples](docs/rerank.md)
- `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`, `POST /v1/audio/speech/stream`
- `GET /v1/audio/voices` — see [audio protocols and examples](docs/serve-audio.md)
- `GET /health` and `GET /v1/health`

Paged text models use continuous batching when the model supports it. Media turns and some speculative modes (adaptive MTP, Gemma4 assistant drafts, Qwen3.5 MoE DFlash2) stay on ordered paths; Qwen3.5 dense DFlash2 text turns are scheduled lanes that verify in waves. The server also bounds admission and callback queues, propagates cancellation, and honors SSE backpressure. See [docs/concurrent-inference.md](docs/concurrent-inference.md) for the scheduler details.

## Training

The training package contains GRPO and SFT trainers. This is a small GRPO example using the GSM8K dataset downloaded by `mlx download dataset`:

```typescript
import { homedir } from 'node:os';
import { join } from 'node:path';

import { GRPOTrainer, loadLocalGsm8kDataset } from '@mlx-node/trl';

const trainer = await GRPOTrainer.create({
  modelPath: join(homedir(), '.mlx-node', 'models', 'qwen3-0.6b'),
  outputDir: 'outputs/grpo',
  groupSize: 4,
  lossType: 'grpo',
  rewardFunction: async (outputs) => outputs.map(({ completion }) => (completion.text.includes('correct') ? 1 : 0)),
});

const dataset = await loadLocalGsm8kDataset('train', { limit: 100 });
await trainer.train(dataset);
```

Available GRPO loss types are `grpo`, `dapo`, `dr_grpo`, and `bnpo`. Training supports custom and built-in rewards, gradient accumulation, checkpoint resume, and the AdamW optimizer (or plain SGD updates when no optimizer is configured).

See [docs/training.md](docs/training.md) for GRPO, SFT, datasets, and checkpointing.

## Platform support

| Platform                        | Backend | Status                                       |
| ------------------------------- | ------- | -------------------------------------------- |
| macOS, Apple Silicon            | Metal   | Inference, training, and multimodal          |
| Linux aarch64, NVIDIA GB10      | CUDA    | Experimental, inference only; Portato `.deb` |
| Windows ARM64, NVIDIA RTX Spark | CUDA    | Experimental, source build                   |

The npm `darwin-arm64` binary has a macOS 26.2 deployment target. It does not load on macOS 26.1 or older. It contains NAX kernels for M5-class GPUs. A local source build needs the macOS 26.2 SDK or newer and a deployment target of at least 26.2 (the default; `MACOSX_DEPLOYMENT_TARGET` can raise it). A lower target fails the build, because MLX would build without its NAX kernels.

### CUDA preview

The CUDA path has been tested with Qwen3.6 27B Dense and 35B-A3B MoE on GB10 / DGX Spark (`sm_121`, CUDA 13.0). It currently uses eager fallbacks and has no mlx-node-specific CUDA kernels. Training, speculative decoding, x86_64 Linux, and prebuilt CUDA binaries are not supported.

The wizard's catalog models are Qwen3.8-27B, Inkling-2-Mini, Qwen3.8-Flash-Next and Hy4-flash. Qwen3.8-27B and Inkling-2-Mini offer more than one build, and each build installs to its own folder ([docs/cli.md](docs/cli.md#model-selection-and-first-run-wizard) lists them). Every build but one is **GGUF** on every platform: one quantization variant out of its repo (Unsloth **UD-Q4_K_XL** first, **UD-Q4_K_M** second; `Q4_K_M` for Hy4-flash), with base-model tokenizer sidecars fetched automatically (`--assets-repo`). The other is Inkling-2-Mini Original, the safetensors release in NVFP4 and MXFP8. Qwen3.8-Flash-Next and Hy4-flash are offered only on a machine with at least 96 GiB of RAM. Each GGUF load reads the GGUF directly and repacks K-quants losslessly into MLX layout in memory. Only a small config/tokenizer asset directory is cached; no second packed-weight checkpoint is written.

On CUDA, a GGUF load uses the CUDA K-quant implementations for its packed
embeddings, dense projections, and expert projections. The only models tested
on CUDA are the Qwen3.6 models named at the start of this section. The CUDA
implementation covers `q2k` through `q6k`, `iq4nl`, and `iq4xs`. The lower-bit
IQ grid formats still require the CPU or Metal. The NVIDIA quantization recipes in
[the CUDA benchmark notes](docs/cuda-poc-benchmark.md) apply to SafeTensors inputs.

Build it on an aarch64 glibc host with CUDA 13.0 and `nvcc` on `PATH`:

```bash
yarn install --immutable
yarn build:native
```

Paged attention is Metal-only, so off Metal a Qwen3.5 load has no pool and
serves autoregressive turns on a bf16 flat cache by itself (MTP and DFlash2
need the pool):

```bash
oxnode examples/lm.ts Qwen3.6-27B-UD-Q4_K_XL-mlx
```

Measured results and the test setup are in [docs/cuda-poc-benchmark.md](docs/cuda-poc-benchmark.md).

## Build from source

The full workspace requires Node.js 22.19 or newer and Rust 1.89 or newer.

```bash
git clone --recurse-submodules https://github.com/mlx-node/mlx-node.git
cd mlx-node
yarn install --immutable
yarn build
```

Useful development commands:

```bash
yarn build:native
yarn build:ts
yarn test
yarn typecheck
yarn lint
```

Use `yarn build:native` to build the Node addon. A direct `cargo build` does not produce it. More development notes are in [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/architecture.md](docs/architecture.md).

### Windows ARM64 CUDA

Use an ARM64 Visual Studio developer shell with MSVC and the Windows SDK. Install
ARM64 Node.js and Rust, CMake 4.4 or newer, Ninja, the Windows ARM64 CUDA Toolkit
13.4, and the matching Windows ARM64 cuDNN 9 SDK. Set `CUDA_PATH` and
`CUDNN_PATH` to the toolkit roots containing `include`, `lib/arm64`, and
`bin/arm64`.

```powershell
$env:CMAKE_GENERATOR = 'Ninja'
$env:Path = "$env:CUDA_PATH\bin;$env:CUDA_PATH\bin\arm64;$env:CUDNN_PATH\bin\arm64;$env:Path"
git submodule update --init --recursive
yarn install --immutable
yarn build
```

Prepare the runtime include tree so NVRTC can find the CUDA, CCCL, and CUTLASS
headers. Launch Node or Portato (the desktop app) from the same shell:

```powershell
$runtime = New-Item -ItemType Directory -Force .cache/cuda-runtime
$include = Join-Path $runtime.FullName include
Copy-Item -LiteralPath "$env:CUDA_PATH\include" -Destination $runtime.FullName -Recurse -Force
Copy-Item -LiteralPath "$env:CUDA_PATH\include\cccl\cuda","$env:CUDA_PATH\include\cccl\nv" -Destination $include -Recurse -Force
Copy-Item -LiteralPath packages/core/include/cute,packages/core/include/cutlass -Destination $include -Recurse -Force
$env:CUDA_HOME = $runtime.FullName.Replace('\', '/')
$env:MLX_CUDA_USE_CUDNN_SDPA = '0'
yarn workspace @mlx-node/desktop start
```

The attention setting selects MLX's CUDA implementation. The cuDNN attention
path can crash during process shutdown on this Windows configuration.

The Windows source build targets RTX Spark (`sm_121a`) by default. Qwen3-0.6B
BF16 SafeTensors is a small inference smoke test. Paged attention and DFlash2's
SSD cache are unavailable on Windows. Dense Qwen3.8 DFlash2 uses its eager
flat-cache lane with a cold full-prompt prefill on every turn. Supported K-quant
large-prefill and DFlash2 verify projections use temporary dense weights that
are released at turn cleanup or the first single-row decode batch; packed QMV
handles steady-state decode.

## Packages

- [`@mlx-node/lm`](packages/lm): model loading and chat sessions
- [`@mlx-node/server`](packages/server): HTTP inference server
- [`@mlx-node/agent`](packages/agent): local coding agent
- [`@mlx-node/trl`](packages/trl): GRPO and SFT training
- [`@mlx-node/vlm`](packages/vlm): vision-language models and document pipelines
- [`@mlx-node/asr`](packages/asr): speech recognition
- [`@mlx-node/rerank`](packages/rerank): general-purpose text reranking
- [`@mlx-node/privacy`](packages/privacy): local PII detection and redaction
- [`@mlx-node/cli`](packages/cli): CLI commands
- [`@mlx-node/core`](packages/core): internal native bindings

## Documentation

- [CLI](docs/cli.md)
- [Models and `ChatSession`](docs/models.md)
- [Reranking](docs/rerank.md)
- [Inference architecture](docs/inference-architecture.md)
- [Concurrent inference](docs/concurrent-inference.md)
- [Paged KV cache](docs/paged-cache.md)
- [Training](docs/training.md)
- [Conversion and quantization](docs/convert-quantize.md)
- [Performance notes](docs/perf.md)
- [Portato Control Panel](docs/dashboard.md)
- [Privacy filter](docs/privacy-filter.md)

## License

[MIT](LICENSE)
