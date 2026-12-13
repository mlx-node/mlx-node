# CLEF decisions

CLEF and CLEF Flash are text decision models built on the dense Qwen3.5/Qwen3.8
backbone. [Clef-2](https://huggingface.co/Cloudflare/clef-2) uses the Qwen4-35B-A3B MoE backbone and accepts images as well as text and JSON. All three models answer `noul` (yes/no probability), `choice`, and `score` questions
in one backbone pass. They are exposed separately from chat models.

## Clef-2

Choose **Clef-2 (35B-A3B)** on the **Models** page or under **System One → Decide**
to install a pre-quantized GGUF build from
[`Brooooooklyn/Clef-2-GGUF`](https://huggingface.co/Brooooooklyn/Clef-2-GGUF):

| Build        | Size    | Folder                | Memory floor                                | Notes                                            |
| ------------ | ------- | --------------------- | ------------------------------------------- | ------------------------------------------------ |
| `UD-Q6_K`    | 51.1 GB | `clef-2-gguf-ud-q6_k` | 64 GiB RAM (plus 32 GiB+ CUDA on non-macOS) | Recommended · Q8_0 Engram streams from SSD       |
| `UD-Q4_K_XL` | 36.8 GB | `clef-2-gguf`         | 32 GiB RAM (plus 32 GiB+ CUDA on non-macOS) | 14.4 GB smaller · IQ4_NL Engram streams from SSD |

Both builds bundle the split 2-shard GGUF weights, `mmproj-BF16.gguf`,
`joint_head.safetensors`, `joint_head_config.json`, `config.json`,
`tokenizer_config.json`, `tiktoken.model`, and the processor configs in one
repo. To install from the CLI instead of the app:

```sh
mlx download model -m Brooooooklyn/Clef-2-GGUF \
  --glob '*UD-Q6_K-*.gguf' --glob 'mmproj-BF16.gguf' \
  --glob 'joint_head*' --glob 'tiktoken.model' \
  --glob '*processor_config.json' \
  --output models/clef-2-gguf-ud-q6_k
```

Replace `UD-Q6_K` with `UD-Q4_K_XL` and `--output models/clef-2-gguf` for the
smaller build.

You can also download the upstream BF16 checkpoint directly with
`mlx download model -m Cloudflare/clef-2 --output models/clef-2`. Keep the 33
safetensors shards, index, config, `tiktoken.model`, `tokenizer_config.json`
and both joint-head files together. Older downloads may lack `tiktoken.model`.
Run the updated downloader again to complete them. For a read-only checkpoint,
set `MLX_CLEF2_TIKTOKEN_PATH` to the original Qwen4 rank file. A managed
install missing a required sidecar such as `tiktoken.model` also offers
**Update** in the model catalog.

### Local GGUF conversion

To convert a local `Cloudflare/clef-2` BF16 checkpoint yourself instead of
downloading `Brooooooklyn/Clef-2-GGUF`, use Python 3.10 or newer with NumPy
and a llama.cpp build with the shared `ggml-base` library. Set `PYTHON` to
the interpreter and `GGML_BASE_LIBRARY` to the shared library path if it is
outside the system search path. Each command streams one bundle (split 2-shard
GGUF weights, `mmproj-BF16.gguf`, and the copied joint head, tokenizer, and
processor configs) into a new directory.

```sh
mlx convert -i models/clef-2 -o models/clef-2-ud-q6_k -q --q-recipe UD-Q6_K
mlx convert -i models/clef-2 -o models/clef-2-ud-q4_k_xl -q --q-recipe UD-Q4_K_XL
```

These recipes follow the per-tensor types in the corresponding
[Unsloth Qwen4 splits](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
Layer numbers start at zero.

| Tensor                | UD-Q6_K                          | UD-Q4_K_XL                       |
| --------------------- | -------------------------------- | -------------------------------- |
| Routed gate and up    | Q5_K through layer 15, then Q6_K | Q4_K through layer 23, then Q5_K |
| Routed down           | Q6_K                             | Q5_K through layer 15, then Q6_K |
| Token embeddings      | Q6_K                             | IQ4_NL                           |
| PLE n-gram embeddings | Q8_0                             | IQ4_NL                           |
| Output vocabulary     | Q8_0                             | Q6_K                             |

The default conversion uses unweighted ggml quantization. An optional
`--imatrix-path calibration.gguf` accepts a matching llama.cpp importance
matrix and requires the Python `gguf` package. The original Unsloth
calibration is not bundled. The vision encoder remains BF16 and the joint
head is copied unchanged. The generation-only MTP head is omitted.

Pass the bundle directory or its GGUF path to `ClefModel.load`. Keep the
sidecars next to the GGUF. Discovery reads the Qwen4 backbone and joint-head
assets together and routes both formats to Decide. The model runs chunked
prefill once for all questions, mixes the hidden states, and gathers only
the output-vocabulary rows referenced by options. It produces no generated
tokens. The Qwen4 feature cache can reuse images across requests.

In **Decide**, attach images to a single case or import one image per row
in **Batch**. The optional `images` array accepts one to four embedded PNG, JPEG or WebP
data URIs or objects with `content_type`, `base64` and optional clockwise
`rotation` in 90-degree steps. Limits are 4 MiB per file and 8 MiB combined.
The native Qwen4 processor caps each image at 256 merged tokens. Video input
is unsupported.

### Measure Decide through the local server

After building the native addon and workspace packages, run this from the repository root.

```sh
vp exec oxnode packages/dashboard/scripts/clef2-live-smoke.ts .cache/models Clef-2-UD-Q4_K_XL 3
```

The script starts a private loopback server, checks the selected model, runs
the same yes/no case three times, and closes the server. Each line reports
whether the weights were resident, time from building the UI payload to
the completed job (`elapsedMs`), the dashboard timer (`jobMs`), the server
load time (`loadMs`), probability and token counts. The timer excludes app
startup and rendering. The test skips the dashboard's run history.

## CLEF and CLEF Flash checkpoints

A checkpoint directory must contain the Qwen config, tokenizer, backbone weights,
`joint_head_config.json`, and `joint_head.safetensors`. Model discovery identifies
CLEF from both head assets. An incomplete head is an error.

The regular model converter copies both head assets unchanged. Backbone
quantization is supported by the existing Qwen loader. `lm_head` may stay
packed: the decide path never runs it as a projection and dequantizes it on
demand for the joint head's option-embedding gather. Tied output embeddings
are unsupported.

A decision-model GGUF (`general.architecture: clef`) loads directly through
`ClefModel.load`. Each load reads the backbone and head from the GGUF and
repacks them in memory, splitting the `dec.*` / `decision.*` tensors into the
in-memory joint head. The small native-GGUF asset directory holds config and
tokenizer files, the synthesized `joint_head_config.json`, and
`gguf-source.json`; it does not contain `model.safetensors` or
`joint_head.safetensors`. The joint head itself must sit in affine ggml blocks
(the published files keep every head weight in Q8_0); a K-quant head weight is
rejected.

### Residency

A decide is one prefill forward, so each backbone weight is read once at
`M = prompt length`. The loader therefore rewrites the quantized backbone
projections at load time instead of running the checkpoint's packed matmul
kernels:

| Mode   | Storage after load                                       | GEMM route                             |
| ------ | -------------------------------------------------------- | -------------------------------------- |
| `sym8` | int8 `[N,K]` weight + f32 `[N]` per-output-channel scale | int8 W8A8 (per-token activation quant) |
| `bf16` | dense bf16                                               | MLX bf16 GEMM                          |

`sym8` is taken for a quantized checkpoint when the device can run the NAX
tensor ops (M5-class GPUs on macOS 26.2 or later; the int8 kernels are
`mpp::tensor_ops` with no dense fallback) and `bf16` otherwise (no NAX, or an
unquantized checkpoint, which is left as stored). Measured on an M5 Max at
the 9B and 27B CLEF projection shapes,
the sym8 GEMM alone is 1.3-1.8x faster than the dense bf16 GEMM at every `M`
from 128 to 1024, while every weight-only packed route (affine qmm, the tiled
`a8g64@t64` / `q4k@t64` kernels, per-group W8A8) is slower than dense bf16
from `M >= 256`. The cost is the per-token int8 activation quantization,
which the rotation below keeps inside the acceptance gate.

End to end on the published GGUFs (`ggml-org/Clef-GGUF` and
`Clef-Flash-GGUF`, Q8_0, the six acceptance inputs, M5 Max, one process per
run), against the bf16 real-weight reference results:

| Checkpoint    | Residency | Sum of 6 decides | Resident MLX memory | Max abs probability diff |
| ------------- | --------- | ---------------: | ------------------: | -----------------------: |
| Flash 9B Q8_0 | `bf16`    |           1.47 s |             19.2 GB |                   0.0012 |
| Flash 9B Q8_0 | `sym8`    |           1.14 s |              9.3 GB |                   0.0071 |
| CLEF 27B Q8_0 | `bf16`    |           8.60 s |             61.8 GB |                   0.0049 |
| CLEF 27B Q8_0 | `sym8`    |           6.78 s |             27.3 GB |                   0.0047 |

Every modal decision matched in every run. Without the rotation sym8 is
another ~10% faster but the max diff rises to 0.038 (9B) / 0.015 (27B), over
the 0.01 gate, so the rotation is always on. The Q4_K_M GGUFs are dominated
by their weight quantization (0.08 on Flash even under `bf16`).

The requantization uses the same routine as `mlx convert --q-mode sym8` and
follows its ladder: 2-D weights with `K % 16 == 0`, excluding `in_proj_ba`
(and the split `in_proj_b` / `in_proj_a` halves), which stays dense bf16.
An MLP is decided as one unit: a dense sibling in the checkpoint or one
ineligible member sends all three projections to bf16, because the MLP
installs all-or-nothing. A projection the checkpoint already stores as sym8
(`mlx convert --q-mode sym8`) is decoded to dense bf16, and its MLP with it:
its one scale per row has already spent the error budget. Measured on the
sym8 convert of Flash against the same bf16 reference, the max diff is 0.012
served as stored (unrotated W8A8), 0.010 rotated and requantized, and 0.005
dense — only dense passes the gate. This mirrors how mlx-lm treats a stored
format it cannot serve to spec (fp8 checkpoints dequantize to bf16 at load).
For sym8 speed on CLEF use the Q8_0 GGUF, which is both faster and inside
the gate. The embedding and `lm_head` are never rewritten in either mode:
the lookup and the joint head's row gather read packed rows directly.

Each requantized projection whose input width `K` is a multiple of 1024 gets
a QuaRot-style online Hadamard rotation: the dense weight is rotated along
`K` in f32 (`W' = W · H_s`, `H_s` a signed 1024-block Walsh-Hadamard with a
fixed sign vector derived from `K` alone) before the int8 quantizer, and the
built projection applies the same transform to its activation before the
W8A8 kernels, so `(x · H_s)(W · H_s)^T = x W^T` while the per-token int8
activation quant sees outlier-spread rows. Sign vectors are deterministic
per `K` (bit-identical across processes) and shared by every projection of
one width. Projections with `K % 1024 != 0` requantize without rotation; the
loader summary logs both counts.

### In the app's catalog

The Models page and System One offer:

- **CLEF Flash (9B)** and **CLEF (27B)** from the ggml-org GGUFs
  (`Clef-Flash-GGUF`, `Clef-GGUF`), one GGUF file per build and no other file:
  no `config.json`, no tokenizer, no mmproj. Q8_0 is the first build because it
  is the build inside the 0.01 gate in the table above. Q4_K_M is offered too,
  as a smaller download. The Q4_K_M number above (0.08, outside the gate) is
  for the 9B, CLEF Flash; there is no Q4_K_M measurement of the 27B, and the
  current uploads have not been measured.
- **Clef-2 (35B-A3B)** from `Brooooooklyn/Clef-2-GGUF` (`UD-Q6_K`, 51.1 GB,
  recommended at 64 GiB+ RAM; `UD-Q4_K_XL`, 36.8 GB, from 32 GiB RAM; both
  require 32 GiB+ CUDA on non-macOS hosts). Unlike CLEF and CLEF Flash, each
  Clef-2 build downloads its split 2-shard GGUF together with `mmproj-BF16.gguf`,
  `joint_head.safetensors`, `joint_head_config.json`, `config.json`,
  `tokenizer_config.json`, `tiktoken.model`, and the processor configs from the
  same repository.

The app install path is covered by tests with small fixture files only; no
install of the real weights through the app was run. See
[dashboard.md](dashboard.md) for the install rules.

## TypeScript

```ts
import { ClefModel } from '@mlx-node/lm';

const model = await ClefModel.load('/absolute/path/to/clef-flash');
const result = await model.decide({
  state: 'The customer received a damaged parcel and requests a replacement.',
  questions: {
    replace: { type: 'noul', instructions: 'Does the customer want a replacement?' },
    priority: {
      type: 'choice',
      instructions: 'Choose the support priority.',
      criteria: { normal: 'Routine support request', urgent: 'Immediate safety concern' },
    },
    sentiment: {
      type: 'score',
      instructions: 'Rate the sentiment.',
      criteria: ['Negative', 'Neutral', 'Positive'],
    },
  },
});
console.log(result.answers);
```

`decide(request, { signal })` accepts an `AbortSignal`. Cancellation is checked
between backbone layers and before and after the joint head. Work already running
inside a Metal operation must finish before cancellation takes effect.

`decideRaw(json, { signal })` preserves question order from raw JSON, including
integer-looking question IDs that JavaScript object enumeration would reorder.
State and descriptions can contain JSON values. Option names are sorted using
Unicode ordering, and structured descriptions use compact, sorted JSON.

## HTTP and TypeSafe

Put the checkpoint in a child directory of your models directory:

```sh
mlx serve --models-dir /absolute/path/to/models --model clef-flash --port 8080
```

Send `POST /v1/systemone` with `model`, `state`, `questions`, and optional
`images` (Clef-2 only: up to 4 PNG, JPEG, or WebP attachments; see
[Clef-2](#clef-2)). The response contains `model`, `answers`, and `usage`, with
`output_tokens: 0`. The `x-typesafe-request-id` response header identifies the
request. Authentication uses the server's existing bearer-token configuration.

```ts
import { TypeSafeClient } from '@typesafe-ai/sdk';

const client = new TypeSafeClient({
  baseURL: 'http://127.0.0.1:8080',
  apiKey: process.env.MLX_API_KEY,
  defaultModel: 'clef-flash',
});
const result = await client.systemOne({
  state: 'The parcel is damaged.',
  questions: { damaged: { type: 'noul', instructions: 'Is the parcel damaged?' } },
});
```

Choice confidence is normalized from the most likely option; score confidence
measures expected distance from the modal level, following the
[TypeSafe formulas](https://docs.typesafe.ai/confidence). Score values are expected
zero-based indices, and `legend` maps those indices to descriptions.

`GET /v1/models` keeps the OpenAI `data` list and adds the TypeSafe `models` list.
Unknown release dates are empty strings. Decision models are excluded from chat
and agent discovery; installing CLEF does not change an existing chat default.
Aliases share model admission and execution queues. Model swaps wait for active
inference, and disconnected requests cancel their decision work.

## Validation and limits

Committed fixtures come from Cloudflare's released Python encoder and joint head;
their provenance and Apache-2.0 license are in `__test__/fixtures/clef`. Encoder
tests compare exact token IDs and spans. Head tests compare probabilities against
the PyTorch reference, allowing `1e-4` absolute error for Metal arithmetic.

Reference fixtures were generated outside this repository using Transformers and
Cloudflare's reference implementation.
These checks validate implementation behavior, not trained-model quality.

Decisions use one unpadded request at a time,
with 1–256 questions, 1–255 choice options, and 2–10 score levels. The input limit
is 16,384 tokens: state is truncated to preserve the complete question schema;
a schema and any images that cannot fit are rejected. CLEF and CLEF Flash
accept text only. Prefix caching and cross-request batching are unsupported.

The original CLEF and CLEF Flash BF16 checkpoints passed real-weight acceptance against the Python
reference, including HTTP and TypeSafe SDK requests. This does
not establish broad model quality or real-checkpoint quantization quality.
Structured numeric values use the native JSON number representation;
arbitrary-precision integers beyond 64 bits are not a supported parity case.
