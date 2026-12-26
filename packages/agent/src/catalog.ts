/**
 * Curated model catalog for `mlx agent`.
 *
 * The first-run download wizard offers `visibleCatalog()` and feeds the chosen
 * build's `catalogBuildRepo()` to `mlx download model`. Slugs are verified
 * against Hugging Face — use them verbatim.
 */

import { totalmem } from 'node:os';

import {
  HY4_FLASH_DFLY2_B6,
  INKLING2_DFLASH2,
  MUSE_GLIMMER_15_NVFP4_ASSISTANT,
  QWEN38_DFLASH2,
  QWEN4_35B_DFLASH2,
} from '@mlx-node/lm/draft-companion';

const GIB = 2 ** 30;

/**
 * Host GPU/accelerator capability slice used by catalog eligibility checks.
 * Structurally compatible with `RuntimeCapabilities` from `@mlx-node/core` / `@mlx-node/lm`.
 */
export interface CatalogGpuInfo {
  /** Active host backend: `'metal'`, `'cuda'`, or `'cpu'`. */
  readonly backend: string;
  /** Total usable device memory in bytes (or host RAM on CPU-only hosts). */
  readonly totalMemoryBytes: number;
  /** Whether the active device shares unified memory with the host CPU (e.g. DGX Spark / RTX Spark). */
  readonly isUnifiedMemory?: boolean;
}

/** One downloadable build of a catalog model: a repository, the files it takes, and the folder it installs to. */
export interface CatalogBuild {
  /**
   * The build's name on every surface (`UD-Q4_K_XL`, `Original`), and the quant tag discovery reads from its weight
   * file name. Unique in its entry.
   */
  id: string;
  /** HF slug for `mlx download model`, every platform. */
  hfRepo: string;
  /**
   * HF slug on Linux + NVIDIA CUDA, when a platform-specific build exists.
   *
   * Absent means {@link hfRepo} serves both — the case for every current
   * build. {@link globs} and {@link assetsRepo} describe {@link hfRepo} only
   * and never apply to an override repo. Resolve with
   * {@link catalogBuildRepo}, never by reading the field.
   */
  hfRepoCuda?: string;
  /**
   * Download file filter for multi-variant repos (GGUF), as simple `*`-wildcard
   * globs. A file is downloaded when its basename OR its full repo path matches
   * any glob; core metadata files (config/tokenizer) present in the repo are
   * always included. Mirrors the `mlx download model --glob` semantics so the
   * wizard, the dashboard downloader, and a manual CLI run select the same
   * file set out of a repo that ships dozens of quantization variants. Absent
   * means the downloader's default filter.
   *
   * Applies to {@link hfRepo} only — the pre-converted CUDA repo has no
   * quantization variants to filter.
   */
  globs?: string[];
  /**
   * Base-model HF repo supplying the tokenizer/config/processor sidecar files
   * a GGUF repo lacks (GGUF quantization repos ship weights, no tokenizer).
   * Applies to {@link hfRepo} only.
   *
   * Mandatory for correct tool calling, not a nicety: when no sidecar
   * `tokenizer.json` sits next to the `.gguf`, the native GGUF runtime
   * extracts the embedded tokenizer, and that extraction marks
   * `<tool_call>`/`</tool_call>` `special: true` (the HF files mark them
   * false) — every decode path then skips special tokens, the tool-call
   * wrapper is stripped, and tool calling silently breaks. With the official
   * sidecar files beside the `.gguf`, the runtime copies them into its native
   * cache (the `GGUF_RUNTIME_ASSET_FILES` copy in
   * `crates/mlx-core/src/utils/gguf.rs`) and skips the embedded extraction.
   */
  assetsRepo?: string;
  /** Approximate download size in GB, for display. */
  sizeGb: number;
  /** Who made the files and in which format, for the build line: `Unsloth GGUF`, `Thinking Machines`, `MLX`. */
  source: string;
  /** One short fact after the source: `1.1 GB smaller`, `NVFP4 + MXFP8`. */
  note?: string;
  /** What comes with the weights, for the extras line. */
  included?: string;
  /**
   * Only on a build whose repository an earlier build of the catalog already installs (or historically installed via
   * {@link retiredIds}): the tail of its folder name ({@link catalogBuildSlug}). Written here, never derived from the
   * order of builds, so moving a build inside its entry never moves a folder.
   */
  folderSuffix?: string;
  /**
   * Build IDs previously shipped from {@link hfRepo} that are no longer offered (e.g. `['UD-Q4_K_XL']` after moving
   * to `UD-Q6_K`). Folders whose GGUF weights name one of these retired builds neither spoof this build's
   * `present`/`installed` state nor get silently overwritten.
   */
  retiredIds?: readonly string[];
  /**
   * Platforms where this specific build is supported (absent means every platform supported by the entry).
   * Non-matching platforms omit this build from {@link visibleCatalog}, {@link visibleSystemOneCatalog},
   * {@link catalogTargets}, and {@link catalogSharesRepo}.
   */
  platforms?: readonly NodeJS.Platform[];
  /**
   * Physical RAM in GiB below which no UI offers this build: not the wizard
   * ({@link visibleCatalog}), and not the dashboard Models page or Onboarding
   * (`buildOfferedOnHost` in `packages/dashboard/ui/src/lib/catalog.ts`).
   * Absent means this build inherits {@link CatalogEntry.minMemoryGb}.
   */
  minMemoryGb?: number;
  /**
   * Minimum CUDA device memory in GiB required on non-macOS hosts.
   * When set, non-darwin hosts offer this build only when the detected runtime backend is `'cuda'`
   * with at least `minGpuMemoryGb * GIB` bytes of usable device memory (failing closed otherwise).
   */
  minGpuMemoryGb?: number;
  /**
   * When true, stably promote this build ahead of non-preferred builds on unified-memory CUDA hosts
   * (e.g. DGX Spark / RTX Spark: `platform !== 'darwin' && gpu?.backend === 'cuda' && gpu.isUnifiedMemory === true`).
   */
  preferOnUnifiedCuda?: boolean;
  /**
   * From this much device memory in GiB on, this build comes before the other builds of its entry. Device memory is
   * the CUDA device's on a CUDA host, else the physical RAM.
   */
  preferFromMemoryGb?: number;
  /**
   * When true, offer this build ONLY on unified-memory CUDA hosts (e.g. DGX Spark / RTX Spark),
   * and hide non-`unifiedCudaOnly` sibling builds of the same entry on those hosts so Spark users
   * are recommended exclusively this build while macOS / non-Spark hosts keep their existing default.
   */
  unifiedCudaOnly?: boolean;
}

export interface CatalogEntry {
  /** Display name; unique, and the key of an entry in the dashboard and the wizard. */
  label: string;
  /** One line for the wizard. */
  description: string;
  /** Which product surface this catalog entry belongs to (default `'chat'`). */
  category?: 'chat' | 'systemone';
  /**
   * Physical RAM in GiB below which no UI offers the entry: not the wizard
   * ({@link visibleCatalog}), and not the dashboard Models page or Onboarding
   * (`offeredOnHost` in `packages/dashboard/ui/src/lib/catalog.ts`). Never
   * lower than the RAM at which the model's load admission always refuses.
   */
  minMemoryGb?: number;
  /** Exactly one entry carries this. */
  isDefault?: boolean;
  /**
   * The repo is not published yet, so no UI may offer it as a download.
   *
   * Two consumers honour this: the agent wizard via {@link visibleCatalog},
   * and the dashboard Models page, which filters `!item.hidden` before
   * rendering cards (`packages/dashboard/ui/src/pages/models.tsx`).
   * `catalogWithState()` deliberately keeps hidden entries so the UI, not the
   * dashboard core, decides.
   *
   * Also honoured by the download allowlist: {@link catalogTargets} leaves a
   * hidden entry out, so `DownloadManager.start`
   * (`packages/dashboard/src/download.ts`) refuses its folder up front rather
   * than allocating a job that fails mid-download with a 401 from Hugging
   * Face. No UI reaches that path for a hidden entry, but a direct API call
   * does.
   */
  hidden?: boolean;
  /**
   * Platforms where this entry is supported (absent means every platform).
   * Non-matching platforms omit it from {@link visibleCatalog}, {@link visibleSystemOneCatalog},
   * {@link catalogTargets}, and dashboard UI cards.
   */
  platforms?: readonly NodeJS.Platform[];
  /**
   * The family (an id of the `@mlx-node/lm` family table) of the entry's GGUF builds, set only when that family's GGUF
   * discovery needs no asset files. A folder with no `config.json` counts as a GGUF build of the entry only when the
   * header of the GGUF that names the build states this family. A GGUF build of such an entry with no
   * {@link CatalogBuild.assetsRepo} installs with no `config.json`.
   */
  ggufFamily?: string;
  /** The first build that a host can run is its recommended one ({@link catalogBuildsForHost}). */
  builds: readonly [CatalogBuild, ...CatalogBuild[]];
  /**
   * Companion draft weights, downloaded to their own folder and never offered as a chat model.
   * When `autoInstall` is true, installing a build of this entry downloads the draft alongside it.
   * Optional `platforms` restricts the companion to matching platforms (absent means every platform
   * supported by the entry).
   */
  draft?: {
    label: string;
    hfRepo: string;
    sizeGb: number;
    autoInstall?: boolean;
    platforms?: readonly NodeJS.Platform[];
  };
}

/** The files Inkling-2-Mini's GGUF builds take beside the weight: the vision tower and the root DSpark draft. */
const INKLING_COMPANIONS = ['mmproj-BF16.gguf', 'dspark-Inkling-2-Mini-Q8_0.gguf'];

/** The files a Clairic build takes beside its weight: vision tower, Clair head and its image processor. */
const CLAIRIC_SIDECARS = [
  'mmproj-BF16.gguf',
  'clair_head.safetensors',
  'clair_head_config.json',
  'preprocessor_config.json',
];

/** The files a Clef-2 SafeTensors build takes beside its sharded weights: joint head, tokenizer and processors. */
const CLEF2_SAFETENSORS_SIDECARS = [
  'joint_head.safetensors',
  'joint_head_config.json',
  'config.json',
  'tokenizer_config.json',
  'tiktoken.model',
  'preprocessor_config.json',
  'processor_config.json',
  'video_preprocessor_config.json',
];

/** The files a Clef-2 GGUF build takes beside its split weights: vision tower, joint head, tokenizer and processors. */
const CLEF2_SIDECARS = ['mmproj-BF16.gguf', ...CLEF2_SAFETENSORS_SIDECARS];

export const MODEL_CATALOG: readonly CatalogEntry[] = [
  {
    label: 'Qwen4-35B-A3B',
    description: '35B MoE (3B active) with vision and DFlash2 draft, reads 780K words',
    isDefault: true,
    minMemoryGb: 32,
    ggufFamily: 'qwen4_exp',
    builds: [
      {
        // Both shards live under `UD-Q6_K/` (shard 1 carries weights + inline
        // MTP; shard 2 is already the Q8_0 Engram table streamed from SSD),
        // paired with `mmproj-BF16.gguf` at the repo root (paired by parent
        // search, BF16 before F16). The trailing `-` in `*UD-Q6_K-*.gguf`
        // excludes `UD-Q6_K_XL/*`, and the separate `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`
        // is not globbed because the inline MTP head is carried in shard 1.
        id: 'UD-Q6_K',
        hfRepo: 'unsloth/Qwen4-35B-A3B-GGUF',
        globs: ['*UD-Q6_K-*.gguf', 'mmproj-BF16.gguf'],
        assetsRepo: 'Qwen/Qwen4-35B-A3B',
        sizeGb: 51.9,
        source: 'Unsloth GGUF',
        note: 'Recommended',
        included: 'Q8_0 Engram streams from SSD · Vision and MTP fallback included',
        folderSuffix: 'ud-q6_k',
        minMemoryGb: 64,
        minGpuMemoryGb: 32,
      },
      {
        // Shard 1 lives under `UD-Q4_K_XL/` (weights + inline MTP), paired with
        // the standalone Q8_0 Engram table under `engram/` (streamed from SSD,
        // replacing the lower-precision IQ4_NL shard 2), and `mmproj-BF16.gguf`
        // at the repo root (paired by parent search, BF16 before F16).
        // The separate `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` is not globbed because
        // the inline MTP head is carried in shard 1.
        id: 'UD-Q4_K_XL',
        hfRepo: 'unsloth/Qwen4-35B-A3B-GGUF',
        globs: ['*UD-Q4_K_XL-00001-of-00002.gguf', 'engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file', 'mmproj-BF16.gguf'],
        assetsRepo: 'Qwen/Qwen4-35B-A3B',
        sizeGb: 47.4,
        source: 'Unsloth GGUF',
        included: 'Q8_0 Engram streams from SSD · Vision and MTP fallback included',
        minGpuMemoryGb: 32,
      },
      {
        // Windows/Linux CUDA (MXFP8 dense + ModelOpt NVFP4): NVFP4 routed
        // experts, MXFP8 dense projections, BF16 vision/MTP, and FP8 PLE Engram
        // shards streamed from SSD. The default filter takes every safetensors,
        // json, and jinja file (including `tokenizer-compat/tokenizer.json` and
        // `chat_template.jinja`). Promoted to the default build on
        // unified-memory CUDA (DGX Spark / RTX Spark).
        id: 'NVFP4-MXFP8',
        hfRepo: 'Brooooooklyn/Qwen4-35B-A3B-NVFP4-MXFP8',
        sizeGb: 45.1,
        source: 'Brooooooklyn MXFP8 + ModelOpt NVFP4',
        note: 'Recommended on Spark',
        included: 'MXFP8 dense + NVFP4 experts · Vision and MTP included · FP8 Engram streams from SSD',
        platforms: ['win32', 'linux'],
        minGpuMemoryGb: 32,
        preferOnUnifiedCuda: true,
      },
    ],
    // Shared RadixArk DFlash2 draft pairs with every Qwen4-35B-A3B build
    // (GGUF and NVFP4) and takes precedence over the inline MTP head;
    // downloaded alongside any build install.
    draft: { ...QWEN4_35B_DFLASH2, autoInstall: true },
  },
  {
    label: 'Inkling-2-Mini',
    description: 'Looped MoE with vision and DFlash2 draft, reads 780K words',
    ggufFamily: 'inkling2',
    builds: [
      {
        // The glob ends in `.gguf` because `*UD-Q4_K_M*` also matches the
        // Mainline_Support copy.
        id: 'UD-Q4_K_M',
        hfRepo: 'unsloth/Inkling-2-Mini-GGUF',
        globs: ['*UD-Q4_K_M.gguf', ...INKLING_COMPANIONS],
        assetsRepo: 'thinkingmachines/Inkling-2-Mini',
        sizeGb: 17.7,
        source: 'Unsloth GGUF',
        included: 'Vision and DSpark fallback included',
        folderSuffix: 'ud-q4_k_m',
      },
      {
        // The weight glob ends in `.gguf` because `*UD-Q4_K_XL*` also matches
        // `Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file`, a second 17.6 GB
        // copy. The native loader pairs the vision tower (`mmproj-BF16.gguf`) and
        // the root DSpark draft from the model's folder (as fallback when the
        // shared DFlash2 draft is absent); the drafter under `dspark/` is never
        // scanned, so it is not globbed.
        id: 'UD-Q4_K_XL',
        hfRepo: 'unsloth/Inkling-2-Mini-GGUF',
        globs: ['*UD-Q4_K_XL.gguf', ...INKLING_COMPANIONS],
        assetsRepo: 'thinkingmachines/Inkling-2-Mini',
        sizeGb: 18.7,
        source: 'Unsloth GGUF',
        note: '1 GB larger',
        included: 'Vision and DSpark fallback included',
      },
      {
        // The original safetensors release: experts NVFP4 (layers 0-19) and
        // MXFP8 (layers 20-23), the rest BF16, vision in the same file and its
        // DSpark draft in `mtp.safetensors` (fallback when DFlash2 is absent).
        // The default filter takes every file the loader reads; it skips
        // `tiktoken/tokenizer.model`, which the loader does not read (it reads
        // `tokenizer.json`).
        id: 'Original',
        hfRepo: 'thinkingmachines/Inkling-2-Mini',
        sizeGb: 20.2,
        source: 'Thinking Machines',
        note: 'NVFP4 + MXFP8 · Recommended from 48 GB',
        included: 'Vision and DSpark fallback included',
        preferFromMemoryGb: 48,
      },
    ],
    // Shared incoai DFlash2 draft pairs with every Inkling-2-Mini build (GGUF
    // and Original) and takes precedence over bundled DSpark; downloaded
    // alongside any build install.
    draft: { ...INKLING2_DFLASH2, autoInstall: true },
  },
  {
    label: 'Qwen3.8-27B',
    description: 'Dense 27B with vision and DFlash2 draft',
    ggufFamily: 'qwen3_5',
    builds: [
      {
        // The UD-Q4_K_XL file carries its MTP layer INLINE (block 64 of 65,
        // `blk.64.nextn.*`), which the native prepare converts to `mtp.*` in the
        // cache — hasMtpWeights() is true from the primary file alone (validated:
        // ~4.8 tokens accepted per cycle). The repo's separate
        // `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` is deliberately NOT globbed: nothing
        // in the runtime pairs a GGUF MTP sidecar (`mtp_sidecar_candidates` is
        // safetensors-only), so it would be 1.28 GB of dead weight per install.
        // The vision tower is `mmproj-BF16.gguf`, the projector the loader pairs
        // from the folder (BF16 before F16); without it the model is text-only.
        id: 'UD-Q4_K_XL',
        hfRepo: 'unsloth/Qwen3.8-27B-GGUF',
        globs: ['*UD-Q4_K_XL*', 'config.json', 'mmproj-BF16.gguf'],
        assetsRepo: 'Qwen/Qwen3.8-27B',
        sizeGb: 18.6,
        source: 'Unsloth GGUF',
        included: 'Vision included',
      },
      {
        // The repo has no plain Q4_K_M file; this glob takes only
        // `Qwen3.8-27B-UD-Q4_K_M.gguf`.
        id: 'UD-Q4_K_M',
        hfRepo: 'unsloth/Qwen3.8-27B-GGUF',
        globs: ['*UD-Q4_K_M*', 'config.json', 'mmproj-BF16.gguf'],
        assetsRepo: 'Qwen/Qwen3.8-27B',
        sizeGb: 17.5,
        source: 'Unsloth GGUF',
        note: '1.1 GB smaller',
        included: 'Vision included',
        folderSuffix: 'ud-q4_k_m',
      },
    ],
    // Shared z-lab DFlash2 draft pairs with either build by name and takes
    // precedence over the inline MTP layer; downloaded alongside any build
    // install.
    draft: { ...QWEN38_DFLASH2, autoInstall: true },
  },
  {
    label: 'Muse-Glimmer-1.5-30B',
    description: 'Dense 30B with DFlash2 speculative decoding',
    minMemoryGb: 24,
    builds: [
      {
        // Unsloth Dynamic Q4_K_XL GGUF paired with its NVFP4 DFlash2 draft
        // under `dflash/` and official Meta tokenizer/config sidecars from
        // `meta-models/Muse-Glimmer-1.5-30B`.
        id: 'UD-Q4_K_XL',
        hfRepo: 'unsloth/Muse-Glimmer-1.5-30B-GGUF',
        globs: ['Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf', 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf'],
        assetsRepo: 'meta-models/Muse-Glimmer-1.5-30B',
        sizeGb: 17.6,
        source: 'Unsloth GGUF',
        included: 'DFlash2 NVFP4 draft included',
        minGpuMemoryGb: 24,
      },
      {
        // Windows/Linux CUDA (Meta ModelOpt QAT NVFP4): Blackwell FP4 Tensor
        // Core weights paired with the NVFP4 DFlash2 assistant draft. Promoted
        // to the default build on unified-memory CUDA (DGX Spark / RTX Spark).
        id: 'NVFP4',
        hfRepo: 'meta-models/Muse-Glimmer-1.5-30B-NVFP4',
        sizeGb: 17.4,
        source: 'Meta ModelOpt NVFP4',
        note: 'Recommended on Spark',
        included: 'QAT NVFP4 weights · Blackwell FP4 Tensor Cores · DFlash2 NVFP4 draft',
        platforms: ['win32', 'linux'],
        minGpuMemoryGb: 24,
        preferOnUnifiedCuda: true,
      },
    ],
    // Shared Meta NVFP4 DFlash2 assistant pairs with Muse-Glimmer-1.5-30B-NVFP4
    // on Windows/Linux CUDA; downloaded alongside installs on those platforms.
    draft: { ...MUSE_GLIMMER_15_NVFP4_ASSISTANT, autoInstall: true, platforms: ['win32', 'linux'] },
  },
  {
    label: 'Qwen3.8-Flash-Next',
    description: '125B MoE, 512 experts streamed from SSD',
    // The load has no fixed admission floor; the catalog offers it from 96 GiB.
    minMemoryGb: 96,
    ggufFamily: 'qwen4_exp',
    builds: [
      {
        // The four shards sit in the repo folder `UD-Q4_K_XL/`, and downloads keep
        // repo paths, so they install to `<slug>/UD-Q4_K_XL/`. The routed experts
        // and the shard-4 n-gram table stream from SSD, so the weights may exceed
        // RAM. The vision tower is `mmproj-BF16.gguf`, paired from the repo root
        // (BF16 before F16); the repo's MTP GGUF files are never paired, so they
        // are not globbed.
        id: 'UD-Q4_K_XL',
        hfRepo: 'unsloth/Qwen3.8-Flash-Next-GGUF',
        globs: ['*UD-Q4_K_XL*', 'mmproj-BF16.gguf'],
        assetsRepo: 'Qwen/Qwen3.8-Flash-Next',
        sizeGb: 112.2,
        source: 'Unsloth GGUF',
        included: 'Vision included · streams from SSD',
      },
    ],
  },
  {
    label: 'Hy4-flash',
    description: '512-expert MoE streamed from SSD, reads 190K words',
    // The load admission accepts 39 GiB on Metal (its fixed bytes at smallest
    // settings are 26.52 GiB + 12 GiB reserve) and ~90 GiB on unified CUDA
    // (SPARK-4Bit / SPARK-4Bit-Fast direct VRAM + SSD-streamed Q8_0 Engram).
    // The catalog offers it from 96 GiB.
    minMemoryGb: 96,
    platforms: ['darwin', 'win32', 'linux'],
    ggufFamily: 'hy_v4_flash',
    builds: [
      {
        // macOS Metal: Shard 2 is the F8_E4M3 Engram table, read by row from SSD;
        // the K-quant routed experts stream from SSD too, so the weights may exceed
        // RAM. The loader reads the embedded GGUF tokenizer, never the sidecar files.
        // `*Q4_K_M*` would also take the two `Q4_K_M_MTP_Q8_0*` split sets, 306 GB of
        // other builds. The vision tower is `mmproj-Hy4-flash-bf16.gguf`, paired from
        // the repo root (BF16 before F16).
        id: 'Q4_K_M',
        hfRepo: 'AngelSlim/Hy4-flash-GGUF',
        globs: ['Hy4-flash-Q4_K_M-*', 'mmproj-Hy4-flash-bf16.gguf'],
        assetsRepo: 'tencent/Hy4-flash',
        sizeGb: 169.4,
        source: 'AngelSlim GGUF',
        included: 'Vision included · streams from SSD',
        platforms: ['darwin'],
      },
      {
        // Windows/Linux CUDA (RTX Spark / DGX Spark): single-file GGUF with NVFP4
        // routed experts, Q8_0 dense projections, SSD-streamed Q8_0 Engram table,
        // and the root `mmproj-Hy4-flash-bf16.gguf` vision tower.
        id: 'SPARK-4Bit',
        hfRepo: 'AngelSlim/Hy4-flash-GGUF',
        globs: ['Hy4-flash-SPARK-4Bit.gguf', 'mmproj-Hy4-flash-bf16.gguf'],
        assetsRepo: 'tencent/Hy4-flash',
        sizeGb: 163.6,
        source: 'AngelSlim GGUF',
        note: 'NVFP4 experts · Q8_0 dense',
        included: 'CUDA · Vision included · Engram streams from SSD',
        folderSuffix: 'spark-4bit',
        platforms: ['win32', 'linux'],
        minGpuMemoryGb: 96,
      },
      {
        // Windows/Linux CUDA fast build: NVFP4 dense projections + NVFP4 routed
        // experts, Q8_0 attention/indexer, SSD-streamed Q8_0 Engram table, and
        // the root `mmproj-Hy4-flash-bf16.gguf` vision tower.
        id: 'SPARK-4Bit-Fast',
        hfRepo: 'AngelSlim/Hy4-flash-GGUF',
        globs: ['Hy4-flash-SPARK-4Bit-Fast.gguf', 'mmproj-Hy4-flash-bf16.gguf'],
        assetsRepo: 'tencent/Hy4-flash',
        sizeGb: 160.7,
        source: 'AngelSlim GGUF',
        note: '2.9 GB smaller · NVFP4 dense + experts',
        included: 'CUDA · Vision included · Engram streams from SSD',
        folderSuffix: 'spark-4bit-fast',
        platforms: ['win32', 'linux'],
        minGpuMemoryGb: 96,
      },
    ],
    // Shared AngelSlim DFly2-B6 draft pairs with Hy4-flash on macOS Metal and
    // Windows/Linux CUDA (SPARK) builds and takes precedence over the inline MTP
    // head; downloaded alongside any Hy4-flash build install.
    draft: { ...HY4_FLASH_DFLY2_B6, autoInstall: true },
  },
  {
    label: 'Gemma-4-12B',
    description: 'Compact (mxfp4 MLP + mxfp8 attention), fits smaller machines',
    hidden: true,
    builds: [
      {
        // Produced + validated locally as mxfp4 (MLP) + mxfp8 (attention) via
        // `mlx convert --q-recipe nvidia` on gemma-4-12b-it (coherent + tool
        // calling through `mlx agent`). Provisional slug — the user finalizes it
        // on HF upload; entry stays hidden until the repo exists.
        id: 'MXFP',
        hfRepo: 'Brooooooklyn/Gemma-4-12B-IT-mxfp-mlx',
        sizeGb: 8.6,
        source: 'MLX',
      },
    ],
  },
  {
    label: 'Nemotron-3.5-Lightning-30B-A3B',
    description: 'Hybrid Mamba-2 + MoE, native MTP, reads 780K words',
    hidden: true,
    builds: [
      {
        // NOT DOWNLOADABLE. This repo does not exist: the slug below is a
        // placeholder the user has not uploaded to, and Hugging Face answers 401
        // for it. Nothing may offer it as an install until the upload happens and
        // `hidden` is dropped — and do not guess a substitute slug, because a
        // wrong-but-live repo would install the wrong weights silently.
        //
        // The only route to this model today is local conversion from NVIDIA's
        // modelopt checkpoint:
        //   mlx convert -m nemotron_h \
        //     -i <nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4> \
        //     -o <models>/nemotron-3.5-lightning-30b-a3b-nvfp4-mlx
        // (NVFP4 preserved byte-for-byte; the FP8 Mamba-2 projections are
        // re-quantized. See docs/cli.md "modelopt NVFP4 ingest".)
        //
        // The entry is kept — rather than deleted — so the wizard, the dashboard
        // catalog state, and `catalogBuildSlug()` recognize a locally converted
        // checkpoint sitting at the canonical slug.
        id: 'NVFP4',
        hfRepo: 'Brooooooklyn/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-nvfp4-mlx',
        sizeGb: 23,
        source: 'MLX',
      },
    ],
  },
  {
    label: 'Clairic Flash (9B)',
    description: 'Fast 9B extraction, vision, PDF & forecasting',
    category: 'systemone',
    builds: [
      {
        id: 'UD-Q6_K',
        hfRepo: 'Brooooooklyn/Clairic-Flash-GGUF',
        globs: ['*UD-Q6_K.gguf', ...CLAIRIC_SIDECARS],
        assetsRepo: 'Cloudflare/clairic-flash',
        sizeGb: 10.2,
        source: 'GGUF',
        included: 'Vision and Clair head included',
        folderSuffix: 'ud-q6_k',
        retiredIds: ['UD-Q4_K_XL'],
        platforms: ['darwin'],
      },
      {
        // RTX/DGX Spark unified-memory CUDA exclusive: early FFN layers in NVFP4 (+ pow2 lift)
        // + final 8 FFN, attention, GDN, and lm_head in MXFP8 (in_proj_a/b BF16).
        // Self-contained SafeTensors layout (config, tokenizer, vision tower, and Clair head).
        id: 'NVFP4-MXFP8',
        hfRepo: 'Brooooooklyn/Clairic-Flash-NVFP4-MXFP8',
        sizeGb: 10.2,
        source: 'Brooooooklyn NVFP4 + MXFP8',
        included: 'NVFP4 FFN + MXFP8 attn/GDN · Vision and Clair head included',
        platforms: ['win32', 'linux'],
        minGpuMemoryGb: 16,
        unifiedCudaOnly: true,
      },
    ],
  },
  {
    label: 'Clairic (27B)',
    description: 'High-accuracy 27B extraction, tables & PDFs',
    category: 'systemone',
    builds: [
      {
        id: 'UD-Q6_K',
        hfRepo: 'Brooooooklyn/Clairic-GGUF',
        globs: ['*UD-Q6_K.gguf', ...CLAIRIC_SIDECARS],
        assetsRepo: 'Cloudflare/clairic',
        sizeGb: 23.2,
        source: 'GGUF',
        included: 'Vision and Clair head included',
        folderSuffix: 'ud-q6_k',
        retiredIds: ['UD-Q4_K_XL'],
        platforms: ['darwin'],
      },
      {
        // RTX/DGX Spark unified-memory CUDA exclusive: 56/64 FFN layers in NVFP4 (+ pow2 lift)
        // + final 8 FFN, attention, GDN, and lm_head in MXFP8 (in_proj_a/b BF16).
        // Self-contained SafeTensors layout (config, tokenizer, vision tower, and Clair head).
        id: 'NVFP4-MXFP8',
        hfRepo: 'Brooooooklyn/Clairic-NVFP4-MXFP8',
        sizeGb: 24.1,
        source: 'Brooooooklyn NVFP4 + MXFP8',
        included: 'NVFP4 FFN + MXFP8 attn/GDN · Vision and Clair head included',
        platforms: ['win32', 'linux'],
        minGpuMemoryGb: 32,
        unifiedCudaOnly: true,
      },
    ],
  },
  {
    label: 'CLEF Flash (9B)',
    description: 'Fast 9B decisions: yes/no, choice & score',
    category: 'systemone',
    // No assetsRepo: the GGUF carries its tokenizer and decision head, and a base config.json beside it makes
    // discovery read the folder as qwen3_5 and drop the GGUF. The globs are exact names: `*Q8_0*` also takes the mmproj.
    ggufFamily: 'clef',
    builds: [
      {
        id: 'Q8_0',
        hfRepo: 'ggml-org/Clef-Flash-GGUF',
        globs: ['Clef-Flash-Q8_0.gguf'],
        sizeGb: 9.7,
        source: 'ggml-org GGUF',
        included: 'Text only · decision head included',
      },
      {
        id: 'Q4_K_M',
        hfRepo: 'ggml-org/Clef-Flash-GGUF',
        globs: ['Clef-Flash-Q4_K_M.gguf'],
        sizeGb: 6.7,
        source: 'ggml-org GGUF',
        note: '2.9 GB smaller',
        included: 'Text only · decision head included',
        folderSuffix: 'q4_k_m',
      },
    ],
  },
  {
    label: 'CLEF (27B)',
    description: 'High-accuracy 27B calibrated decisions',
    category: 'systemone',
    // No assetsRepo, for the reason on CLEF Flash (9B).
    ggufFamily: 'clef',
    builds: [
      {
        id: 'Q8_0',
        hfRepo: 'ggml-org/Clef-GGUF',
        globs: ['Clef-Q8_0.gguf'],
        sizeGb: 28.7,
        source: 'ggml-org GGUF',
        included: 'Text only · decision head included',
      },
      {
        id: 'Q4_K_M',
        hfRepo: 'ggml-org/Clef-GGUF',
        globs: ['Clef-Q4_K_M.gguf'],
        sizeGb: 19.5,
        source: 'ggml-org GGUF',
        note: '9.2 GB smaller',
        included: 'Text only · decision head included',
        folderSuffix: 'q4_k_m',
      },
    ],
  },
  {
    label: 'Clef-2 (35B-A3B)',
    description: 'Multimodal Qwen4 decisions for text, JSON and images',
    category: 'systemone',
    minMemoryGb: 32,
    builds: [
      {
        id: 'UD-Q6_K',
        hfRepo: 'Brooooooklyn/Clef-2-GGUF',
        globs: ['*UD-Q6_K-*.gguf', ...CLEF2_SIDECARS],
        sizeGb: 51.1,
        source: 'GGUF',
        included: 'Q8_0 Engram streams from SSD · Vision and joint head included',
        folderSuffix: 'ud-q6_k',
        retiredIds: ['UD-Q4_K_XL'],
        platforms: ['darwin'],
        minMemoryGb: 64,
      },
      {
        // RTX/DGX Spark unified-memory CUDA exclusive: MXFP8 dense projections +
        // ModelOpt NVFP4 routed experts, BF16 vision tower + joint head, and FP8
        // PLE Engram shards streamed from SSD. Explicit globs are required
        // because the no-glob default skips `tiktoken.model`, and naming
        // `joint_head.safetensors` activates the completeness and repair checks.
        id: 'NVFP4-MXFP8',
        hfRepo: 'Brooooooklyn/Clef-2-NVFP4-MXFP8',
        globs: [
          'model-*.safetensors',
          'model.safetensors.index.json',
          'generation_config.json',
          ...CLEF2_SAFETENSORS_SIDECARS,
        ],
        sizeGb: 45.3,
        source: 'Brooooooklyn MXFP8 + ModelOpt NVFP4',
        included: 'MXFP8 dense + NVFP4 experts · FP8 Engram streams from SSD · Vision and joint head included',
        platforms: ['win32', 'linux'],
        minGpuMemoryGb: 32,
        unifiedCudaOnly: true,
      },
    ],
  },
];

/** What a picture model does: `create` draws from words, `edit` changes or combines pictures. */
export type CatalogPartTask = 'create' | 'edit';

/**
 * One repository of files that the picture models load (`@mlx-node/image`). It is no model by itself: it has no root
 * `config.json`, no chat list or wizard offers it, and the update sweep leaves it out. It installs to its own folder,
 * and only {@link files}: the other files of the repository can be a second copy of the model.
 */
export interface CatalogPart {
  label: string;
  hfRepo: string;
  /** The exact repository paths to install. Every one is required. */
  files: readonly string[];
  /**
   * Optional companion HF repo supplying official tokenizer / `chat_template.jinja` / `processor_config.json` /
   * `generation_config.json` sidecars for GGUF parts (so we do not use stripped sidecars from the GGUF repo).
   */
  assetsRepo?: string;
  /** Bytes of the weight files. The config and tokenizer files add about 5 MB and are not counted. */
  sizeBytes: number;
  /** The picture models that load it. */
  tasks: readonly CatalogPartTask[];
  /** True for optional enhancements (like prompt rewriters) that improve quality without blocking core image generation. */
  optional?: boolean;
  platforms?: readonly NodeJS.Platform[];
  /**
   * Minimum host unified memory in GiB required on macOS / unified-memory hosts.
   * Parts exceeding a 16 GiB unified host's wired limit (e.g. 9.5–10.4 GB Q8_0 prompt rewriters)
   * set this so they are neither offered for download nor marked ready on hosts that cannot load them.
   */
  minMemoryGb?: number;
  /**
   * Minimum CUDA device memory in GiB required on non-macOS hosts.
   * When set, non-darwin hosts offer this part only when the detected runtime backend is `'cuda'`
   * with at least `minGpuMemoryGb * GIB` bytes of usable memory (failing closed otherwise).
   */
  minGpuMemoryGb?: number;
}

/** The downloads of the picture model: transformer, text encoder, decoder, and optional prompt rewriters. */
export const IMAGE_PART_CATALOG: readonly CatalogPart[] = [
  {
    label: 'Qwen-Image-2.1',
    hfRepo: 'unsloth/Qwen-Image-2.1-GGUF',
    files: ['qwen-image-2.1-Q8_0.gguf'],
    sizeBytes: 7_640_860_384,
    tasks: ['create', 'edit'],
    platforms: ['darwin', 'win32', 'linux'],
    minGpuMemoryGb: 16,
  },
  {
    label: 'Text encoder',
    hfRepo: 'unsloth/Qwen3-VL-8B-Instruct-GGUF',
    files: ['Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf', 'mmproj-BF16.gguf'],
    sizeBytes: 5_148_699_488 + 1_162_569_280,
    tasks: ['create', 'edit'],
    platforms: ['darwin', 'win32', 'linux'],
    minGpuMemoryGb: 16,
  },
  {
    label: 'Picture decoder and tokenizer',
    hfRepo: 'Qwen/Qwen-Image-2.1',
    files: [
      'vae/config.json',
      'vae/diffusion_pytorch_model.safetensors',
      'transformer/config.json',
      'scheduler/scheduler_config.json',
      'processor/vocab.json',
      'processor/merges.txt',
      'processor/tokenizer.json',
      'processor/tokenizer_config.json',
      'processor/special_tokens_map.json',
      'processor/added_tokens.json',
    ],
    sizeBytes: 1_350_989_512,
    tasks: ['create', 'edit'],
    platforms: ['darwin', 'win32', 'linux'],
    minGpuMemoryGb: 16,
  },
  {
    label: 'Prompt rewriter (Create)',
    hfRepo: 'lightx2v/Qwen-Image-2.1-PE-T2I-GGUF-Q8_0',
    files: ['Qwen-Image-2.1-PE-T2I-Q8_0.gguf', 'system_prompt.txt'],
    assetsRepo: 'Qwen/Qwen-Image-2.1-PE-T2I',
    sizeBytes: 9_527_501_536,
    tasks: ['create'],
    optional: true,
    platforms: ['darwin', 'win32', 'linux'],
    minMemoryGb: 24,
    minGpuMemoryGb: 16,
  },
  {
    label: 'Prompt rewriter (Edit)',
    hfRepo: 'lightx2v/Qwen-Image-2.1-PE-I2I-GGUF-Q8_0',
    files: ['Qwen-Image-2.1-PE-I2I-Q8_0.gguf', 'mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf', 'system_prompt.txt'],
    assetsRepo: 'Qwen/Qwen-Image-2.1-PE-I2I',
    sizeBytes: 9_527_501_536 + 921_704_608,
    tasks: ['edit'],
    optional: true,
    platforms: ['darwin', 'win32', 'linux'],
    minMemoryGb: 24,
    minGpuMemoryGb: 16,
  },
];

/**
 * The repo THIS platform installs for `build`.
 *
 * The chat GGUF builds run on every platform: Unsloth Dynamic quants keep
 * embeddings and `lm_head` at high precision, which measured as the best
 * output quality AND 1.44× decode over MXFP4 on Qwen3.8-27B with MTP — with
 * smaller downloads on top — and ggml K-quants are losslessly repacked into
 * MLX layout at first load, so the GGUF is as native as a pre-converted
 * safetensors repo once cached. GGUF quantization repos ship no tokenizer
 * files, so each such build pairs its repo with {@link CatalogBuild.assetsRepo}
 * sidecars — required for correct tool calling (see that field's comment).
 *
 * CUDA caveat, measured not assumed: the native import repacks K-quants into
 * the `q4k`/`q5k`/`q6k` modes, and the CUDA backend's `QuantizedMatmul`,
 * `GatherQMM`, and dequantize currently throw
 * `"Quantization mode … is not implemented on the CUDA backend"`
 * (`reject_kquant`, `crates/mlx-sys/mlx/mlx/backend/cuda/quantized/
 * quantized.cpp`). Linux inference on these checkpoints therefore waits on
 * CUDA K-quant kernels; the DGX Spark PoC instead converted its GGUF with the
 * NVIDIA recipes (see README "CUDA preview"), which produce CUDA-executable
 * affine/NVFP4 layouts.
 *
 * Every consumer that turns a build into a download, a folder, or an
 * allowlist check must go through here. Reading `build.hfRepo` directly
 * installs the macOS build on a CUDA box the day a CUDA build returns. The
 * platform is a parameter so both branches can be asserted without touching
 * `process.platform`, a global shared with every test file on the worker.
 */
export function catalogBuildRepo(build: CatalogBuild, platform: NodeJS.Platform = process.platform): string {
  return platform === 'linux' && build.hfRepoCuda !== undefined ? build.hfRepoCuda : build.hfRepo;
}

/** The last part of `repo` (`owner/name`), in lower case. */
function repoFolderName(repo: string): string {
  const at = repo.lastIndexOf('/');
  return repo.slice(at + 1).toLowerCase();
}

/**
 * The folder `build` installs to under the models directory: the last part of THIS platform's repo in lower case,
 * then `-` and {@link CatalogBuild.folderSuffix} when the build has one. The first build of a repository keeps the
 * repository's folder, so an install made before a second build existed stays where it is.
 */
export function catalogBuildSlug(build: CatalogBuild, platform: NodeJS.Platform = process.platform): string {
  const folder = repoFolderName(catalogBuildRepo(build, platform));
  return build.folderSuffix === undefined ? folder : `${folder}-${build.folderSuffix}`;
}

/** The folder a companion draft installs to: its repository's name, in lower case. */
export function catalogDraftSlug(draft: NonNullable<CatalogEntry['draft']>): string {
  return repoFolderName(draft.hfRepo);
}

/** The folder a part installs to: its repository's name, in lower case. */
export function catalogPartSlug(part: CatalogPart): string {
  return repoFolderName(part.hfRepo);
}

/** One thing the dashboard downloader may start a job for, keyed by the folder it installs to. */
export type CatalogTarget =
  | {
      kind: 'build';
      slug: string;
      entry: CatalogEntry;
      build: CatalogBuild;
      /** {@link catalogBuildRepo} of the build. */
      repo: string;
      /** The build's globs, only when {@link repo} is the build's GGUF repo. */
      globs?: readonly string[];
      /** The build's sidecar source, only when {@link repo} is the build's GGUF repo. */
      assetsRepo?: string;
    }
  | { kind: 'draft'; slug: string; entry: CatalogEntry; repo: string }
  | { kind: 'part'; slug: string; part: CatalogPart; repo: string };

/** Whether `entry` or `build` is supported on `platform` (`platforms`; absent means every platform). */
export function catalogSupportedOnPlatform(
  entry: Pick<CatalogEntry, 'platforms'>,
  platform: NodeJS.Platform = process.platform,
): boolean {
  return entry.platforms === undefined || entry.platforms.includes(platform);
}

/**
 * Whether `build` is supported on a host with `platform`, optional `gpu` capabilities, and optional `totalMemBytes`.
 *
 * When `totalMemBytes` is supplied, a build declaring {@link CatalogBuild.minMemoryGb} requires at least
 * `minMemoryGb * GIB` bytes of physical RAM. On non-darwin platforms, a build declaring
 * {@link CatalogBuild.minGpuMemoryGb} fails closed: it is supported only when `gpu` reports `backend === 'cuda'`
 * with at least `minGpuMemoryGb * GIB` bytes of usable device memory.
 */
export function catalogBuildSupportedOnHost(
  build: Pick<CatalogBuild, 'platforms' | 'minMemoryGb' | 'minGpuMemoryGb' | 'unifiedCudaOnly'>,
  platform: NodeJS.Platform = process.platform,
  gpu?: CatalogGpuInfo,
  totalMemBytes?: number,
): boolean {
  if (!catalogSupportedOnPlatform(build, platform)) return false;
  if (build.unifiedCudaOnly === true && !isUnifiedCudaHost(platform, gpu)) return false;
  if (build.minMemoryGb !== undefined && totalMemBytes !== undefined && totalMemBytes < build.minMemoryGb * GIB) {
    return false;
  }
  if (build.minGpuMemoryGb !== undefined && platform !== 'darwin') {
    return gpu?.backend === 'cuda' && gpu.totalMemoryBytes >= build.minGpuMemoryGb * GIB;
  }
  return true;
}

function filterEntryForPlatform(entry: CatalogEntry, platform: NodeJS.Platform): CatalogEntry | undefined {
  if (!catalogSupportedOnPlatform(entry, platform)) return undefined;
  const [first, ...rest] = entry.builds.filter((build) => catalogSupportedOnPlatform(build, platform));
  if (first === undefined) return undefined;
  const builds: readonly [CatalogBuild, ...CatalogBuild[]] = [first, ...rest];
  const draft =
    entry.draft !== undefined && catalogSupportedOnPlatform(entry.draft, platform) ? entry.draft : undefined;
  return builds.length === entry.builds.length && draft === entry.draft ? entry : { ...entry, builds, draft };
}

function isUnifiedCudaHost(platform: NodeJS.Platform, gpu?: CatalogGpuInfo): boolean {
  return platform !== 'darwin' && gpu?.backend === 'cuda' && gpu.isUnifiedMemory === true;
}

function promote<T>(builds: readonly T[], first: (build: T) => boolean): T[] {
  return [...builds.filter(first), ...builds.filter((build) => !first(build))];
}

function orderBuildsForHost<
  T extends Pick<CatalogBuild, 'preferOnUnifiedCuda' | 'unifiedCudaOnly' | 'preferFromMemoryGb'>,
>(all: readonly T[], totalMemBytes: number, platform: NodeJS.Platform, gpu?: CatalogGpuInfo): T[] {
  const memory = platform !== 'darwin' && gpu?.backend === 'cuda' ? gpu.totalMemoryBytes : totalMemBytes;
  const builds = promote(
    all,
    (build) => build.preferFromMemoryGb !== undefined && memory >= build.preferFromMemoryGb * GIB,
  );
  if (!isUnifiedCudaHost(platform, gpu)) return builds;
  if (builds.some((build) => build.unifiedCudaOnly === true)) {
    return builds.filter((build) => build.unifiedCudaOnly === true);
  }
  return promote(builds, (build) => build.preferOnUnifiedCuda === true);
}

function filterEntryForHost(
  entry: CatalogEntry,
  totalMemBytes: number,
  platform: NodeJS.Platform,
  gpu?: CatalogGpuInfo,
): CatalogEntry | undefined {
  if (!catalogSupportedOnPlatform(entry, platform)) return undefined;
  const eligible = entry.builds.filter((build) => catalogBuildSupportedOnHost(build, platform, gpu, totalMemBytes));
  const [first, ...rest] = orderBuildsForHost(eligible, totalMemBytes, platform, gpu);
  if (first === undefined) return undefined;
  const builds: readonly [CatalogBuild, ...CatalogBuild[]] = [first, ...rest];
  const draft =
    entry.draft !== undefined && catalogSupportedOnPlatform(entry.draft, platform) ? entry.draft : undefined;
  const sameBuilds =
    builds.length === entry.builds.length && builds.every((build, index) => build === entry.builds[index]);
  return sameBuilds && draft === entry.draft ? entry : { ...entry, builds, draft };
}

/**
 * Every build and every draft of the entries that are not hidden and supported on `platform`, in catalog order. The
 * files of the picture models are no models and are not here ({@link catalogPartTargets}).
 * `globs` and `assetsRepo` describe the GGUF repo only, so a platform override repo (a plain safetensors layout) gets
 * neither: globbing it would filter out every weight, and its config/tokenizer files are its own.
 */
export function catalogTargets(platform: NodeJS.Platform = process.platform): CatalogTarget[] {
  const targets: CatalogTarget[] = [];
  for (const entry of MODEL_CATALOG) {
    if (entry.hidden) continue;
    const filtered = filterEntryForPlatform(entry, platform);
    if (filtered === undefined) continue;
    for (const build of filtered.builds) {
      const repo = catalogBuildRepo(build, platform);
      const own = repo === build.hfRepo;
      targets.push({
        kind: 'build',
        slug: catalogBuildSlug(build, platform),
        entry: filtered,
        build,
        repo,
        ...(own && build.globs !== undefined ? { globs: build.globs } : {}),
        ...(own && build.assetsRepo !== undefined ? { assetsRepo: build.assetsRepo } : {}),
      });
    }
    if (filtered.draft !== undefined) {
      targets.push({
        kind: 'draft',
        slug: catalogDraftSlug(filtered.draft),
        entry: filtered,
        repo: filtered.draft.hfRepo,
      });
    }
  }
  return targets;
}

/**
 * Whether a picture model part is supported on a host with `platform`, optional `gpu` capabilities, and optional
 * `totalMemBytes`.
 *
 * On non-darwin platforms, a part declaring {@link CatalogPart.minGpuMemoryGb} fails closed: it is supported only
 * when `gpu` reports `backend === 'cuda'` with at least `minGpuMemoryGb * GIB` bytes of usable memory (host RAM
 * when `gpu.isUnifiedMemory` is true and `totalMemBytes` is supplied, else `gpu.totalMemoryBytes`).
 */
export function catalogPartSupportedOnHost(
  part: Pick<CatalogPart, 'platforms' | 'minMemoryGb' | 'minGpuMemoryGb'>,
  platform: NodeJS.Platform = process.platform,
  gpu?: CatalogGpuInfo,
  totalMemBytes?: number,
): boolean {
  if (!catalogSupportedOnPlatform(part, platform)) return false;
  const isUnified = platform === 'darwin' || gpu?.isUnifiedMemory === true;
  if (part.minMemoryGb !== undefined && isUnified && totalMemBytes !== undefined) {
    if (totalMemBytes < part.minMemoryGb * GIB) return false;
  }
  if (part.minGpuMemoryGb !== undefined && platform !== 'darwin') {
    if (gpu?.backend !== 'cuda') return false;
    const usableBytes =
      gpu.isUnifiedMemory === true && totalMemBytes !== undefined ? totalMemBytes : gpu.totalMemoryBytes;
    return usableBytes >= part.minGpuMemoryGb * GIB;
  }
  return true;
}

/**
 * The downloads of the picture models that `platform` (and optional `gpu` / host memory) supports, in the order of
 * {@link IMAGE_PART_CATALOG}. When `gpu` is supplied, non-darwin hosts filter out parts whose CUDA requirements are
 * not met; when omitted, platform support alone is checked (matching {@link catalogTargets} /
 * {@link catalogTargetForSlug} allowlist semantics).
 */
export function catalogPartTargets(
  platform: NodeJS.Platform = process.platform,
  gpu?: CatalogGpuInfo,
  totalMemBytes?: number,
): Extract<CatalogTarget, { kind: 'part' }>[] {
  return IMAGE_PART_CATALOG.filter((part) =>
    gpu === undefined
      ? catalogSupportedOnPlatform(part, platform)
      : catalogPartSupportedOnHost(part, platform, gpu, totalMemBytes),
  ).map((part) => ({
    kind: 'part',
    slug: catalogPartSlug(part),
    part,
    repo: part.hfRepo,
  }));
}

/** The target that installs to the folder `slug`: the download allowlist and the lookup of a job. */
export function catalogTargetForSlug(
  slug: string,
  platform: NodeJS.Platform = process.platform,
): CatalogTarget | undefined {
  const isSlug = (target: CatalogTarget): boolean => target.slug === slug;
  return catalogTargets(platform).find(isSlug) ?? catalogPartTargets(platform).find(isSlug);
}

/**
 * Whether another build of the catalog supported on `platform`, hidden entries included, installs the same repository
 * as `build` on this platform, or `build` declares {@link CatalogBuild.retiredIds} previously shipped from its own
 * repository. Such a build's folder must name the build in its weight file to count as that build.
 */
export function catalogSharesRepo(build: CatalogBuild, platform: NodeJS.Platform = process.platform): boolean {
  const repo = catalogBuildRepo(build, platform);
  if (repo === build.hfRepo && (build.retiredIds?.length ?? 0) > 0) return true;
  return MODEL_CATALOG.some(
    (entry) =>
      catalogSupportedOnPlatform(entry, platform) &&
      entry.builds.some(
        (other) =>
          other !== build && catalogSupportedOnPlatform(other, platform) && catalogBuildRepo(other, platform) === repo,
      ),
  );
}

/**
 * Every repo whose upstream revision participates in update discovery: the
 * repos of {@link catalogTargets}, plus the `assetsRepo` each build sources
 * its tokenizer sidecars from.
 *
 * The download allowlist is deliberately narrower — sidecars are fetched
 * INSIDE a job, never started as one — but a tokenizer or chat-template fix
 * in the base model is an update a user must be able to see. Without these, a
 * sidecar-only upstream change raises no badge, the update endpoint never
 * reports it, and the UI's Installed button stays disabled: the repair path is
 * unreachable by design.
 */
export function catalogUpdateRepos(platform: NodeJS.Platform = process.platform): string[] {
  const repos = new Set<string>();
  for (const target of catalogTargets(platform)) {
    repos.add(target.repo);
    if (target.kind === 'build' && target.assetsRepo !== undefined) repos.add(target.assetsRepo);
  }
  return [...repos];
}

/** Whether the catalog offers `entry` on a machine with `totalMemBytes` of physical RAM ({@link CatalogEntry.minMemoryGb}). */
export function catalogFitsMemory(entry: Pick<CatalogEntry, 'minMemoryGb'>, totalMemBytes: number): boolean {
  return entry.minMemoryGb === undefined || totalMemBytes >= entry.minMemoryGb * GIB;
}

/** The builds of `entry` that a host can run, its recommended one first. Empty when the host cannot run the entry. */
export function catalogBuildsForHost(
  entry: CatalogEntry,
  totalMemBytes: number,
  platform: NodeJS.Platform = process.platform,
  gpu?: CatalogGpuInfo,
): readonly CatalogBuild[] {
  if (!catalogFitsMemory(entry, totalMemBytes)) return [];
  return filterEntryForHost(entry, totalMemBytes, platform, gpu)?.builds ?? [];
}

/** Catalog entries the wizard offers: visible chat entries supported on this host whose memory and GPU floors are met. */
export function visibleCatalog(
  totalMemBytes: number = totalmem(),
  platform: NodeJS.Platform = process.platform,
  gpu?: CatalogGpuInfo,
): CatalogEntry[] {
  const visible: CatalogEntry[] = [];
  for (const entry of MODEL_CATALOG) {
    if (entry.hidden || (entry.category ?? 'chat') !== 'chat' || !catalogFitsMemory(entry, totalMemBytes)) continue;
    const filtered = filterEntryForHost(entry, totalMemBytes, platform, gpu);
    if (filtered !== undefined) visible.push(filtered);
  }
  if (visible.length > 0 && !visible.some((entry) => entry.isDefault === true)) {
    visible[0] = { ...visible[0]!, isDefault: true };
  }
  return visible;
}

/** Visible System One (Clairic / CLEF) catalog entries supported on this host whose memory and GPU floors are met. */
export function visibleSystemOneCatalog(
  totalMemBytes: number = totalmem(),
  platform: NodeJS.Platform = process.platform,
  gpu?: CatalogGpuInfo,
): CatalogEntry[] {
  const visible: CatalogEntry[] = [];
  for (const entry of MODEL_CATALOG) {
    if (entry.hidden || entry.category !== 'systemone' || !catalogFitsMemory(entry, totalMemBytes)) continue;
    const filtered = filterEntryForHost(entry, totalMemBytes, platform, gpu);
    if (filtered !== undefined) visible.push(filtered);
  }
  return visible;
}

/**
 * Cold-tier facts and family registration data, re-exported through this
 * subpath.
 *
 * `@mlx-node/agent/catalog` is a NATIVE-FREE entry point, alongside the
 * `delegate` client and `models` discovery subpaths:
 * the package root re-exports `provider/index.ts`, which value-imports
 * `@mlx-node/core`. The dashboard is a separate viewer process that must never
 * link the addon (docs/dashboard.md: "no Metal init, instant start"), and
 * `mlx agent --help` must print without loading weights — so both reach the
 * cold-tier allowlist, the cache-root canonicalizer, and the family detection
 * data through here.
 *
 * Every module reachable from here must therefore stay free of runtime addon
 * imports. `packages/agent/__test__/catalog-native-free.test.ts` gates that in a
 * real subprocess.
 */
export { COLD_TIER_RESTORE_FAMILIES, canonicalCacheRoot, coldTierRestoreFamilyList } from './cold-tier.js';
export {
  CHAT_FAMILY_IDS,
  matchFamily,
  NON_GENERATIVE_FAMILY_IDS,
  rawModelTypeToCanonical,
} from '@mlx-node/lm/family-data';
