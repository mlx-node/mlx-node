# Qwen3.8-Flash-Next

The `qwen4_exp` runtime supports Qwen3.8-Flash-Next text generation, streaming,
native MTP, image input, and paged request scheduling. `loadModel()` and
`loadSession()` detect Hugging Face `qwen4_exp` / `qwen4_exp_text` configs and
GGUF's `qwen4exp` architecture.

```typescript
import { loadSession } from '@mlx-node/lm';

const session = await loadSession('/models/Qwen3.8-Flash-Next');
const response = await session.send('What is the capital of France?', {
  config: { temperature: 0, maxNewTokens: 16, reasoningEffort: 'none' },
});
console.log(response.text);
```

## Checkpoints

A Hugging Face directory needs its config, tokenizer assets, and all referenced
SafeTensors shards. Original BF16 weights are read in bounded chunks; they are
never loaded as one dense model.

For [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q4_K_XL),
place all four splits together and pass the first `.gguf` file. The loader
validates the split descriptors before inference. It extracts embedded tokenizer
assets into a small `.mlx-qwen4-assets-v3-*` directory in the writable native
GGUF asset root. As in Splash and llama.cpp, the GGUF's CONTROL rows
(`<|im_end|>`) are special tokens and its USER_DEFINED rows (`<think>`,
`</think>`, `<tool_call>`, `</tool_call>`) are not, so decoded output keeps the
tags the reasoning split and the tool-call parser read. The load refuses a
tokenizer that splits one of these tags, or the `<|im_end|>` stop text, or whose
skip-special decode drops a tag. Sidecars of an older version are never reused. `MLX_NATIVE_GGUF_CACHE_DIR` overrides that asset root;
otherwise the loader uses the XDG/OS user cache, with a temporary-directory
fallback. The source checkpoint directory only needs read access.
Quantized weight codes and scale/minimum values are preserved during import;
loading does not require a whole-checkpoint conversion or requantization.

```typescript
const session = await loadSession('/models/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf', {
  auxiliaryModelPath: '/models/Qwen3.8-Flash-Next',
});
```

`auxiliaryModelPath` supplies the matching original checkpoint's MTP and vision
weights when GGUF omits them. Geometry is checked before attachment, and those
weights load only when used. Text-only GGUF generation needs no auxiliary model.
Without `auxiliaryModelPath`, a GGUF load takes its vision tower from a Qwen3-VL
`mmproj-*.gguf` (F32, F16 or BF16 tensors, no DeepStack) in the shard folder, else
in its parent folder, BF16 before F16 before F32; the catalog build downloads the
repo-root `mmproj-BF16.gguf`. With neither, the model takes text only.

## Memory and SSD residency

One memory plan sizes everything, as Splash's `planStreamedMemory` and
`evaluateEngineMemoryPlan` do. Before any payload read the load prices, from
the tensor descriptors alone: the fixed weights (the hot set less the routed
experts, the MTP draft banks, and the vision tower when it is available), the
routed experts (all of them, and their floor of `top-k` slots), and the
decoded-row cache's share (the PLE and token rows a 128K-token prompt reads,
decoded BF16, plus the read staging). The hard budget is the device working set
less `max(1 GiB, 2%)` on Metal and unified-memory CUDA (`Margin::Ledger`,
matching Splash; discrete CUDA keeps 15% and 1 GiB), lowered by
`maxMemoryBytes` (`--max-memory`). In order:

1. The floors (fixed weights, reserves, the expert floor, the row staging and
   the smallest lane) must fit, or the load is refused before it reads a byte.
2. The KV allowance comes first: the dynamic bytes at which the load's one
   lane (with MTP weights it also holds the MTP draft state at its window,
   charged once as Splash charges a lane) holds
   `min(trained, 65,536)` tokens, or `maxContextTokens` (`--max-context`)
   tokens when it is set (Splash `allowance` for a target that cannot spill).
3. The experts load whole only where they leave the allowance and the row
   share; otherwise they stream with a cap of what the allowance and the share
   leave. The row cache takes what the allowance leaves of its share.

The store's weight budget is the fixed weights plus the expert cap plus the
row cache. The host only gates allocations: a refused allocation is smaller
(partial slots of what the host admits), but the plan keeps counting the store
at its cap, so the window does not move. After the load the engine plan is
evaluated from what is resident with the stores held back at their cap. If
the measured weights leave the lanes less than the allowance, the shortfall is
taken back from a streamed cap before any slot exists. A larger budget never
serves less context.

When the plan loads the experts whole, the load gives them full direct
residency: anonymous banks at the checkpoint's full expert count, with slot id
equal to expert id. A host gate still admits the bank set beside the fixed
weights, the row cache and the KV allowance (`anonymous_need`). On live macOS
Metal, its bank allowance is physical RAM minus a 4 GiB margin and
`anonymous_need`, without deducting other applications' RAM (macOS handles
system pressure and compression; `liveNonReclaimableBytes` is still reported
for diagnostics). On non-Metal / non-macOS hosts (and synthetic-host tests),
the gate also deducts the host's live non-reclaimable memory (wired,
compressor, and anonymous pages other than purgeable pages, less conservative
compression credit for other processes' anonymous pages). Full direct banks
have no misses or LRU replacement.

A store this host gate refused (the plan loads the experts whole and its cap
still holds every bank) asks the same gate again when the last open turn
closes (on hosts that deduct live non-reclaimable memory, with this model's
own ledgered bytes—store, KV pool, stored states—taken out of that number). When it admits the bank set
and the live host holds the move's growth (the whole banks less the partial
ones, plus a layer's staging) before any bank drops,
the store moves up layer by layer (a partial bank goes, its whole bank is
allocated) and the direct fill starts: from the next turn the store is
`direct`, as after a whole load, and stays so until unload. Prefix states,
the pool, the window and the wired lease do not change. A refused allocation
on the way leaves a partial store at the old slot count. A streamed plan, a
lowered cap and a load with the MTP head never move. `residencyPromotions`
counts the moves; `residencyPromotionRefusals` counts the closes whose gate
admitted the move but whose live host could not hold its growth.
A refused store halves its prefill passes past the gate's allowance (65,536
tokens), and a state written on halved passes is not bit-equal to the state
whole passes write at that row, so after a move the next turn resumes from
the deepest state below the first halved pass and prefills the rest once.
A model switch to Flash Next from an idle old model disposes the old model
and waits for its weights to go before the load reads live memory (a busy old
model keeps the old order: it stays in memory until the new load ends; a
request that has resolved the old model but not yet taken its dispatch lease
counts as busy), and a
failed load then leaves nothing resident and the old model selected.

Eight reader threads fill every layer's three banks from the main GGUF shard
set through the GPU repack pipeline, in layer order, with up to 64 MiB per read
window (16 MiB per-worker chunks on Metal, 8 MiB on CUDA) and two staging
buffers. A cold layer-major prefill waits only for
the layer it is about to consume. Canonically ordered split GGUFs use the same
path, including a metadata-only first shard: aligned read windows may cross
shard boundaries, and every shard's identity and tensor bounds are checked
before publication. A changed, missing, or truncated source fails the fill;
partially written banks are never published.

A streamed plan, or a host refusal of the whole bank set, gives partial
slots: the plan's expert cap (less its staging) sizes and caps the slot
capacity. A partial miss reads every missing expert of a lease in one
fill: each expert's source range rounded out to 16 KiB pages, ranges that
share a page in one read and no bytes between them, packed into 64 MiB
batches. Eight reader threads and a ring of two 64 MiB staging buffers
(`FILL_RING = 2`) are made by the first slot fill and kept; a fill waits for
its own repacks, and the GPU runs those after the work queued before them. A
prefill window above eight rows that misses runs the experts its slots hold
first, then the missing ones in last-use chunks of the capacity, so it reads
each missing expert once per layer; the reads of each next chunk, up to the
ring's two batches, are queued (victims chosen, no bank or mapping touched)
before the rows of the chunk before it are submitted, and its
lease writes the banks only after those rows completed. Windows of up to eight
rows and decode tokens keep their path. A partial store runs a prefill window on tentative device routes only
while every layer holds every expert in a slot; otherwise each window reads its
routes back from the start and is never run twice. A prompt of two or more
windows on partial slots runs as layer-major groups of up to four windows while
their arrays fit beside one pass's scratch inside the lane transient the memory
plan priced (no live host read); each layer leases the union of the group's
experts, the slots' experts first, so a missing expert is read once per layer
and group, its reads running beside the chunk before it. A group ends at every stored-state point. A turn that is the only
open one is pinned to its group ends, one group per scheduler step; with
another turn open its slices stay one pass each, and when a second turn is
admitted the first turn's rest is pinned again to pass ends, so the newcomer's
first prefill row runs in the step after the group in flight. `direct` reports only the
full identity-resident plan; partial direct fills report `direct: false`. Unsupported source layouts retain the bounded
per-row CPU checkpoint importer; they do not select another residency format.

Banks stay resident and non-volatile between turns, at any gap (Splash
`ExpertStore`: no purgeable state, no timed purge). They go only when the idle
release (`--idle-release`, default 10 minutes without a request) or
`POST /v1/memory/release` unloads the model; the next request loads it again
and refills the full planned store, not the floor first (no elastic regrow
before the expert store comes under the governor).

Fixed projections are retained within their admitted allowance. Sparse
token/PLE rows stay on SSD: the 17 rows a token needs (its embedding and 16
hashed PLE rows) are requested from 32 reader threads as soon as the token is
known, read through descriptors kept open, and imported lazily into the layer
that consumes them. Decoded rows are kept in the weight LRU. Every source read
and its F32-equivalent size are capped at 64 MiB; bank preparation accounts for
both imported chunks and their destination. A breached SSD-read safety limit
reclaims the allocator freelist and re-polls before erroring.

Flash Next does not build or open a derived weight pack. A load creates no
files or directories under the retired `qwen4-packed` cache root. The small
`.mlx-qwen4-assets-v3-*` config/tokenizer sidecar described above is separate
and remains in use.

For one release, opening a GGUF checkpoint also performs best-effort cleanup of
retired packs under `~/Library/Caches/mlx-node/qwen4-packed` on macOS
(`~/.cache/mlx-node/qwen4-packed` elsewhere). Only real directories named
`.mlx-qwen4-mapped-v3-<64 lowercase hex>` or
`.mlx-qwen4-packed-v2-<64 lowercase hex>` are eligible. They must have been
idle for one hour and yield to a nonblocking exclusive lock on the legacy
`lock` or `budget` file, respectively. Fresh directories, legacy readers that
still hold a lock, symlinks, ordinary files, foreign suffixes, and other cache
entries are retained. The sweep creates no root, marker, or replacement pack.

### Partial-capacity route replay

The test-only replay reads schema v1 `qwen4_exp_expert_route_trace` JSONL with
explicit line/schema validation, applies the production last-assignment prefill
grouping and per-layer LRU rules, and reports target and prefill-plus-target
miss bytes per output token. It accepts an optional `lru-results.json` from the
P3.0-c `replay_lru.py` tool for field-by-field comparison.

The P3.0-c real capture was blocked by host memory and produced **no valid
real-model traces**. No real capacity table or 40 GiB-hog throughput result is
claimed here. The checked replay expectations use clearly labeled synthetic
traces; fixture inference separately checks two capacities, bounded banks,
completion, refill, and source errors without representing itself as a real
model benchmark. A future valid capture can be replayed with the ignored
`real_trace_partial_replay` test and the variables below.

| Setting                       | Behavior                                                                                                    |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `QWEN4_EXP_ROUTE_TRACE`       | A valid P3.0-c JSONL route trace for the ignored partial replay test.                                       |
| `QWEN4_EXP_REPLAY_CAPACITIES` | Comma-separated replay capacities (default `128,192,256,384,512`).                                          |
| `QWEN4_EXP_REPLAY_SLOT_COST`  | Bytes charged per unique missing `(layer, expert)` (default 8 MiB).                                         |
| `QWEN4_EXP_REPLAY_EXPECTED`   | Optional P3.0-c `lru-results.json`; every replay field must match.                                          |
| `QWEN4_EXP_REPLAY_LABEL`      | Capture label selecting one expected row when the results contain multiple captures.                        |
| `QWEN4_EXP_REAL_MODEL`        | Opt-in real-model tests (ignored by default): the Qwen3.8 GGUF path.                                        |
| `QWEN4_EXP_REAL_INPUTS`       | Their prompts: path to a JSON list of `{name, tokenIds}` cases.                                             |
| `QWEN4_EXP_REAL_AUX`          | The MTP checkpoint dir the slot tests attach.                                                               |
| `QWEN4_EXP_REAL_STEPS`        | Greedy decode steps per case (default 256).                                                                 |
| `QWEN4_EXP_REAL_CASES`        | Comma-separated case names (default `6k,16k`).                                                              |
| `QWEN4_EXP_REAL_EXPECTED`     | A `QWEN4_EXP_REAL_OUT` file of an earlier run: each case's greedy argmax must equal its `reference.argmax`. |
| `QWEN4_EXP_REAL_OUT`          | Where the greedy test writes each case's argmax and tokens.                                                 |

Run them with `QWEN4_EXP_REAL_MODEL=... QWEN4_EXP_REAL_INPUTS=... cargo test -p mlx-core-tests --test qwen4_exp real_ -- --ignored --test-threads=1 --nocapture`.

`residencyInfo()` reports the admitted bytes, hot inventory, resident banks,
partial-slot capacity (the expert count at full direct residency), `direct`
and `directBytes`, and layered fill progress (`directLayers`,
`directFilledLayers`, `directFillInProgress`). The bank allowance and live
memory of the residency decision are `bankBudgetBytes` and
`liveNonReclaimableBytes`; `fallbackReason` is present when that gate selected
partial slots. `prefillChunkTokens` is the prefill window: the 1,024 rows
whose scratch the memory plan prices as the lane transient at the served
window, on a whole and a partial store alike; free memory at load or at a
turn never cuts it. When the load gate chose partial slots, the host holds
them beside the scratch of one 1,024-row chunk at the 65,536-token allowance
(or `--max-context`), so a prefill pass past that length halves its rows until
its scratch fits that reservation. The expert counters since load are `slotHits` and
`slotMisses` (routed experts served without a read, and read by a slot fill),
`checkpointBytesRead` (bytes read from the checkpoint files by expert fills
and row imports; the page cache may serve part of them), `routeTries` and
`routeMissTokens` (decode tokens that ran a tentative device-route pass, and
those of them whose routes missed the slots: misses per token are
`routeMissTokens / routeTries`), `routeReplays` (replay passes: each pass a
decode token runs again from its missed layer, on device or host routes, so
one missed token can count several, plus each prefill window replayed),
`replayedLayers` (device layers those passes built a second time) and
`hostTailLayers` (layers a missed token ran on host routes once its replays
would pass one whole pass). Every decode token tries device routes; a request's route
guard sends its next 16 tokens to host routes only when its last 32 tokens
re-ran more than 64 device-layer equivalents each on average
(`routeGuardTrips`), and the request keeps its guard when the scheduler
switches rows. Slot fills (one per lease that misses) report `fillCalls`,
`fillMicros` (wall time inside the fills) and `fillReadBytes` (bytes asked of the
files: whole 16 KiB pages, so it can exceed the wanted bytes in `checkpointBytesRead`); layer-major
prefill groups of two or more windows report `groupPasses` and
`groupWindows`. These counters count since load and mix prefill with decode;
`prefillFillCalls`, `prefillFillMicros`, `prefillFillReadBytes`,
`prefillSlotMisses`, `prefillCheckpointBytesRead` and `prefillRouteReplays`
are the share of each that prefill passes moved, so a turn's delta of
`prefillFillMicros` is its prefill's fill time. A turn trace row's delta is the
model-wide advance since the previous row: with turns that overlap it can hold
another turn's counts, and the rows still sum to the counters. The live decoded-row counters are
`decodedRowLookups`, `decodedRowMisses`, `decodedRowHitRate`,
`decodedRowEvictions`, `decodedRowEvictedBytes`, plus `prefetchedRows` /
`lateRows` (imports the reader threads had ready versus rows the model thread
read or waited for).
The budgets are runtime budgets; they do
not include every allocation made by macOS or other applications. The runtime
currently requires macOS Metal for paged inference. NAX kernels are selected
only for supported hardware and shapes; other shapes retain the native fallback.

## Execution and limits

Prefill batches projections across bounded windows. Eligible NAX expert kernels
read original token rows indirectly, fuse gate/up work, and keep weights packed.
Batched rotary tables and compact dense projections reduce intermediate arrays.
Paged K/V writes accept read-only contiguous offset views while preserving strict
mutable-pool validation. GDN recurrent state remains F32, and BF16 rounding
boundaries are retained where required for parity.

The PLE key and value projections run an admitted Q8 bank (affine, group 32,
BF16 input) through the row-exact decode kernel, four vectors per call: a
prefill window of T tokens makes ceil(T / 4) calls per weight chunk instead of
one gather GEMV per token, and MTP verification projects all of its rows' PLE
embeddings in one call before the gate and convolution advance row by row.
Every row keeps the bits of its single-row projection.

The decode mixer activation (the hyper-connection down projection, Q8
320 x 10240, with its SiLU epilogue) splits K across the eight simdgroups of a
threadgroup per output: each walks five of the forty 256-column blocks and
stores every block's term, and simdgroup 0 adds the forty terms in ascending
block order, the order of the one-simdgroup chain it replaces, before the same
`simd_sum`. Every F32 sum and BF16 output keeps its bits; a partial sum per
simdgroup would reassociate the chain and is not used.

**K/V format.** `kvFormat` (`--kv-format`) sets the page format: int8 by
default where the int8 page kernels serve the head (128 or 256 wide, every
released checkpoint), else bf16; an explicit `'int8'` they cannot serve fails
the load. An int8 page holds per-token symmetric int8 rows with one f32 scale
per row and head (Splash `kv::Format::Int8`). A page is Splash's Flash Next
page (`QwenHybridLayout::kvLayout`): K and V token-major, and the indexer's
pooled keys of its complete 4-token blocks in the page's bf16 index plane, so
the pool block is the priced page: 13,248 B per token in int8 (423,936 B per
32-token page over the 12 attention layers), 25,344 B in bf16. The keys of the
open block stay with the owner's state. The page gathers dequantize int8 rows
to BF16 before attention (Splash applies the scales inside its sparse kernel:
the same math, another BF16 rounding point). A decode step and every MTP
verify row store their row first and read it back from the pages with every
earlier row, the verify window's own included (Splash "Encode the store before
attention"), so a verify row carries the AR step's logits on either format. A
prefill window still reads its own rows unquantized, so on an int8 pool
window-prefill logits depend on how the prompt is chunked. Flash Next has no
SSD tier, so nothing round-trips its pages; the pool refuses host transfers of
a token-major page.
`contextLimits().kvFormat` names the load's format.

The shared scheduler supports up to eight live owners on `>= 96 GiB` Metal hosts
when the memory plan headroom supports it (with `--max-memory` unset or
`>= 64 GiB`, or overridden via `MLX_QWEN4_MAX_LANES`), and up to four on
smaller hosts or non-Metal backends. On a whole store a decode step of 2 to
`max_lanes` owners (up to 8) runs their rows through the verify pass's
row-exact kernels
(each weight read once for all rows, each row the bits of that owner's one-row
step) and waits for the GPU once, at the step's end: the rows' page writes
chain through the pool arrays every owner shares, so no row drains its write
before the next; the store's residency is read at every step, and a partial
store keeps the shared step. `residencyInfo().laneSteps` (and the turn trace
row's per-turn delta) counts these lane steps. The lane step is proven on small
fixtures only; on a whole store of the real checkpoint it has no measured row
yet. The QSA K/V pool starts at
the format's runway (int8 256 blocks = 8,192 tokens, bf16 96) and grows by
128 MiB extents (int8 317 blocks, bf16 165) to the plan's maximum, each
growth checked against the plan's ceiling; a turn books its pages as it writes
them. The pool, the recurrent rows (one cell per owner, kept beside the pool), the MTP
draft state and the prefill transient share the plan's one dynamic budget: a
turn's state is admitted against what the pool's blocks and the transient
leave, and a turn is refused only when that budget cannot hold its state. The
effective window is the plan's window (65,536 tokens on a 36 GB Mac, the
trained 262,144 when the experts load whole with room to spare); every turn
(AR, image, MTP) takes that one window. `maxContextTokens` (`--max-context`)
caps it; past the native 262,144 the target's RoPE, the indexer's pooled keys
included, takes static YaRN up to 1,010,000 tokens (Splash `Qwen4Exp`
`yarnContextTokens`), and a load whose window holds fewer tokens fails. The output budget is the rest of the window, and
an omitted one fills it. Inspect `contextLimits()` for the windows and
`/v1/models` for the load-free estimate before a load. Multi-owner decode keeps stateful attention per owner and batches stateless
MLP projections across ready rows. Warm continuation reuses that
owner's full state; standalone KV-only prefix restores are disabled because
recurrent, PLE, and indexer state are also required.

**Warm prefix reuse.** A turn stores the cell outside the pool (GDN conv
history, GDN recurrent matrices, PLE history: 115,642,368 B on the released
geometry, plus 4 B per token and 8 B per block of its lineage) at rows where
every cold prefill of its conversation cuts a pass. Every pass end is a pure
function of the prompt: from each end, the next is the first of the 1,024-row
window, the block row (a multiple of 32) before the next assistant opening
(`<|im_start|>assistant`), and the prompt's end. The replay point is the block
row before the last assistant opening (the generation prompt, Splash
`Engine::promptReplayBoundary`); rolling checkpoints sit every 4,096 rows, each
moved to the first block-aligned end at or after it and retiring the turn's
previous one (Splash `StateCache`). Its KV blocks below each state are
registered in the prefix cache. A later turn of the same loaded model whose
prompt starts with a stored lineage, every block of it still cached, restores
that cell and prefills only the rest; `cachedTokens` (and the usage's cached
input tokens) reports that row: the previous turn's generation prompt rounded
down to 32 tokens. A pass reads its own rows' K/V at BF16 and earlier rows from
the pool, so a turn's bits depend on where its passes are cut; since every
earlier generation prompt is also an assistant opening of every later prompt
of the conversation, a cold prefill of the later prompt cuts at the earlier
replay rows, a restored turn runs the cold turn's passes after it, and the
output at temperature 0 equals a cold prefill's (Splash does not keep this
law; this engine does). A KV block's prefix-cache key also holds the tokens and
ends of the passes over it (the prompt's last pass, which a longer prompt does
not cut at, has no key): two runs share a block only when both ran those passes
over the same tokens, and a key match below a state proves its row is a pass
end of the new prompt. A prompt that leaves the conversation inside the block
of an assistant opening resumes at an earlier state. The cost: a cold prompt
runs up to one more pass per assistant message (60K tokens with 100 assistant
messages: up to 159 passes instead of 59), and a warm tool-loop turn one more
small pass. On eligible Metal INT8 loads with a DFlash2 draft (direct store,
text only, no exclusive turn, no native MTP) and on direct BF16 paged CUDA loads
without native MTP (Design B), the live continuation of the row's own history
(prompt + generated tokens) publishes rolling decode checkpoints of the
generated tokens; the newest is promoted at turn close, so a later prompt
containing that assistant output restores past the previous prompt. Other
configurations still publish nothing for the live continuation. A state is not
published after a pass a cold prefill does not run (a scheduler budget cut of
the slice), for an image prompt or with `reuseCache: false`; the scheduled
lane slices a text prompt at its pass ends. A publication the memory checks
refuse drops no other state.

With the MTP head loaded, every published state also carries the draft
history a cold prefill has at its row (Splash keeps a lane's draft window on
every prefill): the draft K/V and indexer keys of its whole 1,024-row draft
passes, shared between the states of one conversation, and the target hidden
rows still waiting for the next draft pass (at most 20 MiB). Every text
prefill keeps a draft owner for that, an autoregressive one only until its
prefill ends, and the memory plan books it on the lane (the window's draft
indexer keys and a full window of waiting rows beside the MTP turn's draft
state). Admission charges every turn on such a load for the draft history it
may keep, an autoregressive turn too. A restored turn gets the state's draft history, so an `enableMtp` turn
that restores begins speculation at the restored row and drafts as a cold turn
does; a point whose owner does not hold the cold prefill's draft passes there
is not published. A state at 60K tokens is about 375 MiB with the head instead
of 110 MiB.

Stored states use the room the dynamic budget leaves after the pool at its
largest, one pass's transient, the rows and the MTP state (about 12 states
without the head on a busy 128 GB host, from plan numbers). The store plan
keeps room for three states of the allowance window beside the pool on every
load, under `--max-memory` too: streamed experts give those bytes up, and a
whole store whose slack cannot hold them streams. A row's admission
takes stored states back first, checkpoints before replay points, never one a
running turn uses. `resetCaches` and a GPU reset drop them and purge the
prefix cache. A turn of 2,048 prompt tokens or more also writes its replay
state, its KV blocks and its draft segments to the model's own SSD tier
behind the turn (`--max-cache-disk` / `--cache-dir`): the blocks from the
state's publication on, the state 10 s after it as one fixed-size state
record through the tier's one staging buffer, the turn running or not. With the paged cache's
disk switch on (every host by default: `mlx serve`, `mlx agent` and the
desktop engine) a GGUF load keeps that tier persistent, a locked directory
under `~/.cache/mlx-node/prefix-cache`, and a restarted engine restores the
deepest state of a prompt whose chain is whole (see paged-cache.md,
"qwen4_exp (Flash Next) on disk"). The switch off, a non-GGUF load or a
second process on the same checkpoint keep a temporary cache that takes
copies only while memory drops states and goes at the stop; a restart then
starts cold. A clean stop calls the model's `closeCache`.

Native MTP is **opt-in** (`enableMtp: true`); it drafts two tokens per cycle
unless `mtpDepth` says otherwise, capped at three. It runs
only on the shared scheduler. An ownerless `enableMtp` start or continuation runs
there as the ownerless session that ownerless AR turns continue; one that still
reaches the exclusive lane (`MLX_SERVE_FORCE_SERIAL`) is refused before prefill
instead of decoding plain AR. Proposals use private draft state; verification
runs every draft row through each layer together, reading the layer's weights
once. Full direct banks keep routes on the device with one readback at the
end; partial banks read routes back to fill their slots. It commits only
accepted target frontiers, whose head rows are written by the next proposal's
first draft pass together with its anchor row. The head's routed experts become
resident Q8 (affine, group 32) banks at load whenever the head is attached,
before the direct expert fill starts, about 2.83 GiB for the released checkpoint outside the weight
LRU, and each draft step gathers them on the device. Both banks are installed
together, only when the weight cache can stage them; otherwise the load goes on
and drafts keep streaming expert rows for the life of the process.
`residencyInfo().residentBankBytes` includes the banks from load on.
Head availability alone does not establish a latency benefit. Stochastic MTP
keeps distribution-correct verification and disables the greedy adaptive policy.

### DFlash2 draft

**Attach.** The load option `draftModelPath` names a DFlash2 checkpoint
directory (such as `incoai/Qwen3.8-Flash-Next-DFlash2`); passing `""`,
`"none"`, or `"off"`, or setting `autoLoadDraft: false`, disables draft
attachment. When `draftModelPath` is omitted and `autoLoadDraft` is not
`false`, the loader auto-discovers candidate DFlash2 directories in order: a
colocated `draft/` subdirectory (in the model directory or GGUF repo root), any
host-supplied `autoDraftModelPath`, and a matching sibling directory (such as
`qwen3.8-flash-next-dflash2/` or `qwen4-35b-a3b-dflash2/`). Auto-discovered
candidates are checked for target compatibility and whole-store residency
headroom and soft-skipped (retrying target-only) if they fail or would degrade
residency. A load serves one speculation source: when a DFlash2 draft is
attached (explicitly or via auto-discovery), it takes precedence over a
checkpoint's inline or auxiliary MTP head and disables the MTP head rather than
refusing the load. The draft's config is checked against the target before a
tensor is read; an explicit `draftModelPath` that does not serve the target, or
does not load, fails the load (as the Qwen3.8-27B draft does). With the draft
attached, `hasMtpWeights()` is true, and the memory plan prices the draft's
weights and its lane (one context, the taps of one tapped pass and the taps
kept between cycles).

**When a turn drafts.** An `enableMtp` turn runs the draft's cycle on a whole
store (`residency` `direct`, every expert slot) whose banks are filled, up to
the load's concurrent lane cap (`max_lanes`: up to 8 on `>= 96 GiB` Metal
hosts, 4 on smaller hosts or non-Metal backends). Per-sequence draft contexts
and batched propose/verify let concurrent drafted turns up to that lane cap
keep drafting together; turns during the direct fill, on a partial store, or
above the lane cap decode plain. A cycle proposes the draft's block, verifies
the anchor and up to three proposals in one row-exact pass, and commits the
accepted rows; greedy text is the target's own, and a sampled turn keeps the
target's distribution.

| request (`enableMtp` on)                                           | rows per verify                                                      |
| ------------------------------------------------------------------ | -------------------------------------------------------------------- |
| `mtpDepth` and `mtpAdaptiveDepth` unset (`generation_mode: "mtp"`) | the draft's rule: 1-4 rows from its confidence and the turn's record |
| `mtpAdaptiveDepth: true`                                           | the rule, at most `mtpDepth` + 1                                     |
| `mtpDepth` set, `mtpAdaptiveDepth` unset or `false`                | fixed `mtpDepth` + 1 (`mtpDepth` capped at 3)                        |
| `mtpAdaptiveDepth: false`, `mtpDepth` unset                        | fixed 4                                                              |
| sampled (temperature > 0)                                          | fixed, as the two rows above                                         |

`residencyInfo().draftOneRowCycles` (and the turn trace row's per-turn delta)
counts the drafted cycles whose rows the rule set to one: the draft proposed and
the verify took the anchor alone. `mtpCycles` leaves these out, so a drafted
turn's cycles are `mtpCycles` + `draftOneRowCycles`.

The draft is proven on small fixtures only. It has no real-model speed row yet.

Image turns run behind an exclusive scheduler barrier. Up to 64 images are
accepted per rendered conversation, with 16-megapixel / 32-MiB per-image and
256-megapixel / 128-MiB per-conversation input limits and bounded preprocessing. Use `releaseCacheOwner()` or `resetCaches()` to
release idle owners. Audio, video, and image-bearing MTP are unsupported.

## Validation and performance

Small checked-in fixtures compare SafeTensors/GGUF and F32/BF16 outputs against
mlx-vlm, including sparse selection, paged continuation, MTP frontiers and media
positions. Tests also cover slot lifetimes, source corruption, bounded reads,
dynamic admission, cancellation, and specialized quantized kernels. See the
[fixture provenance](../crates/mlx-core/tests/fixtures/qwen4-exp/README.md).

Historical macOS 26 runs
exceeded 90% of the published reference prefill rate with experimental arithmetic
enabled; the current macOS 27 recheck does not establish that target, and decode
remains below it. The checkpoints and prompts differ from the private reference.

Full BF16 generation and real-model contexts beyond the 2,048-token sparse
threshold remain unvalidated; the small fixtures exercise sparse boundaries.
