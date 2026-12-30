---
title: 'Models'
description: 'Which model families run, and what each one supports.'
---

## A first model

The first-run picker in Portato and `mlx agent` offers five chat models. Qwen4-35B-A3B is the default where the picker offers it. Elsewhere Inkling-2-Mini is the default.

<!-- caption: Models the first-run picker offers -->

| Model              | Download               | Offered on                                                                          | Notes                                                                                   |
| ------------------ | ---------------------- | ----------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| Qwen4-35B-A3B      | 46.9 to 51.9 GB        | 32 GiB of RAM or more. On Windows and Linux, also an NVIDIA GPU with 32 GiB or more | The default. The 51.9 GB build needs 64 GiB of RAM. A 0.79 GB draft model comes with it |
| Inkling-2-Mini     | 17.7 to 20.2 GB        | Every supported machine                                                             | The default where Qwen4-35B-A3B is not offered. A 1.0 GB draft model comes with it      |
| Qwen3.8-27B        | 17.5 to 18.6 GB        | Every supported machine                                                             | A 3.85 GB draft model comes with it                                                     |
| Qwen3.8-Flash-Next | 112.2 GB               | 96 GiB of RAM or more                                                               | Experts are read from the SSD                                                           |
| Hy4.1-flash        | 169.4 GB (macOS build) | 96 GiB of RAM or more                                                               | Experts are read from the SSD. Inline MTP head built in                                 |

## Chat models

| Model                   | Images | Chats at once                  | Speculative decoding                      | Loads GGUF |
| ----------------------- | ------ | ------------------------------ | ----------------------------------------- | ---------- |
| Qwen3                   | No     | Yes                            | None                                      | No         |
| Qwen3.5, 3.6, 3.8 dense | Yes    | Up to 4, 8 with 256 GB or more | MTP heads, DFlash2 draft                  | Yes        |
| Qwen3.5, 3.6 MoE        | Yes    | Up to 4, 8 with 256 GB or more | MTP heads, DFlash2 draft (Metal only)     | Yes        |
| Qwen3.8-Flash-Next      | Yes    | 4                              | MTP heads, DFlash2 draft                  | Yes        |
| Qwen4-35B-A3B           | Yes    | Up to 4                        | MTP heads, DFlash2 draft                  | Yes        |
| Gemma 4                 | Yes    | Yes, text turns                | DSpark draft, assistant draft             | Yes        |
| Muse-Glimmer 30B        | No     | Yes                            | DFlash draft                              | Yes        |
| LFM2, LFM2.5            | No     | Yes                            | None                                      | No         |
| LFM2.5-8B-A1B           | No     | Yes                            | None                                      | No         |
| Nemotron 3.5 Lightning  | No     | Yes                            | MTP heads (off by default)                | No         |
| K2-Horizon              | No     | Yes                            | None                                      | No         |
| Inkling-2-Mini          | Yes    | Yes, text turns                | DFlash2 draft or its bundled DSpark draft | Yes        |
| DeepSeek V4.1 Flash     | No     | One                            | None                                      | Yes        |
| Hy4.1-flash             | Yes    | Up to 4                        | MTP heads, DFly2 draft                    | Yes        |

Images need the model's vision file. Gemma 4 also takes audio.

<!-- caption: Context window by family when the config names none -->

| Family                                                           | Context window when the model's config names none |
| ---------------------------------------------------------------- | ------------------------------------------------- |
| Qwen3                                                            | 40,960                                            |
| Qwen3.5, 3.6, 3.8 dense and MoE, Qwen3.8-Flash-Next, Hy4.1-flash | 262,144                                           |
| Gemma 4, Muse-Glimmer                                            | 131,072                                           |
| LFM2, LFM2.5                                                     | 128,000                                           |
| K2-Horizon                                                       | 524,288                                           |
| Inkling-2-Mini, Nemotron 3.5 Lightning                           | 1,048,576                                         |
| DeepSeek V4.1 Flash                                              | 16,384 (a hard cap)                               |

Qwen4-35B-A3B's config names a window of 1,048,576 tokens. A load gets as much of it as the memory allows.

## GGUF files {#gguf-files}

These families load a GGUF file as it is: Qwen3.5, 3.6 and 3.8 (dense, and 3.5 and 3.6 MoE), Qwen3.8-Flash-Next, Qwen4-35B-A3B, Gemma 4, Muse-Glimmer, Inkling-2, DeepSeek V4.1 Flash and Hy4.1-flash.

K-quant weights are repacked into MLX layout in memory on each load. Only a small folder with the config and tokenizer is cached. No second copy of the model is written to disk.

```bash
mlx download model -m unsloth/Qwen3.8-27B-GGUF -g "*UD-Q4_K_XL*" \
  --assets-repo Qwen/Qwen3.8-27B
```

Qwen3, LFM2, Nemotron and K2-Horizon load SafeTensors. Qwen3 loads unquantized weights only. A quantized Qwen3 checkpoint is refused with an error. On Windows and Linux the picker also offers an NVFP4 SafeTensors build of Qwen4-35B-A3B (46.9 GB).

## Models bigger than memory {#models-bigger-than-memory}

Three models keep their experts on the SSD and read only the ones each token needs.

<!-- caption: Models that read their experts from the SSD -->

| Model               | On disk                | Notes                                                          |
| ------------------- | ---------------------- | -------------------------------------------------------------- |
| Qwen3.8-Flash-Next  | 112.2 GB               | Offered from 96 GiB of RAM. Up to 4 chats at once              |
| Hy4.1-flash         | 169.4 GB (macOS build) | Offered from 96 GiB of RAM. Up to 262,144 tokens of context    |
| DeepSeek V4.1 Flash | about 500 GB, 9 files  | Text only, one chat at a time, context capped at 16,384 tokens |

Reading experts from the SSD is slow. DeepSeek V4.1 Flash decoded at 2.09 to 2.50 tokens per second on an M5 Max with 128 GB. The numbers and their setup are on the [performance page](/docs/performance#a-500-gb-model-on-a-128-gb-mac).

Qwen4-35B-A3B keeps a smaller part on the SSD: its Engram table, 21.8 GB of embedding rows for short runs of tokens. Each token reads only its own rows. The picker offers its 47.8 GB build from 32 GiB of RAM.

## Speculative decoding {#speculative-decoding}

Some models can guess a few tokens ahead and then check the guesses in one pass. When the guesses are right, output comes faster. The answer comes from the main model either way.

There are two ways to guess. Some models carry extra prediction heads (MTP). Others use a small draft model that sits next to the main one. For most families a draft found beside the model is picked up on load, and the first-run picker downloads it with its model.

<!-- caption: How each family guesses ahead -->

| Family                  | What it uses                                |
| ----------------------- | ------------------------------------------- |
| Qwen3.5, 3.6, 3.8 dense | MTP heads, or a DFlash2 draft               |
| Qwen3.5, 3.6 MoE        | MTP heads, or a DFlash2 draft (Metal only)  |
| Qwen3.8-Flash-Next      | MTP heads, or a DFlash2 draft               |
| Qwen4-35B-A3B           | MTP heads, or a DFlash2 draft               |
| Gemma 4                 | A DSpark draft or an assistant draft        |
| Muse-Glimmer            | A DFlash draft                              |
| Inkling-2-Mini          | A DFlash2 draft or its bundled DSpark draft |
| Hy4.1-flash             | MTP heads (on by default), or a DFly2 draft |
| Nemotron 3.5 Lightning  | MTP heads, off by default                   |

This page gives no speedup figure. How much it helps depends on the prompt.

## Other models

| Job                      | Models                                                                                        | Package             |
| ------------------------ | --------------------------------------------------------------------------------------------- | ------------------- |
| OCR and documents        | PaddleOCR-VL, Qianfan OCR, the PP-StructureV3 pipeline                                        | `@mlx-node/vlm`     |
| Speech to text           | Qwen3-ASR                                                                                     | `@mlx-node/asr`     |
| Text to speech           | Qwen3-TTS: preset voices, designed voices, voice cloning                                      | `@mlx-node/tts`     |
| Reranking                | Jina Reranker v3 and v3.5. BGE-v2-M3 loads too, but has not passed every acceptance check yet | `@mlx-node/rerank`  |
| Embeddings               | Harrier                                                                                       | `@mlx-node/lm`      |
| PII redaction            | A port of openai/privacy-filter                                                               | `@mlx-node/privacy` |
| Decisions and extraction | CLEF and Clairic, through `POST /v1/systemone`                                                | `@mlx-node/lm`      |

## Go deeper

- [Model notes](https://github.com/mlx-node/mlx-node/blob/main/docs/models.md)
- [Qwen3.8-Flash-Next and Qwen4-35B-A3B](https://github.com/mlx-node/mlx-node/blob/main/docs/qwen38-flash-next.md)
- [CLEF decisions](https://github.com/mlx-node/mlx-node/blob/main/docs/clef.md)
- [Text to speech](https://github.com/mlx-node/mlx-node/blob/main/docs/tts.md)
