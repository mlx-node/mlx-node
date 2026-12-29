import { totalmem } from 'node:os';

import { familyDataFor } from '@mlx-node/lm/family-data';
import {
  ggufProjectorChecksParent,
  isGgufCompanionName,
  isGgufProjectorName,
  pickGgufProjector,
} from '@mlx-node/lm/model-discovery';
import { ggufNames, ggufVariant } from '@mlx-node/lm/model-variant';
import { describe, expect, it } from 'vite-plus/test';

import {
  type CatalogBuild,
  type CatalogGpuInfo,
  catalogBuildRepo,
  catalogBuildSlug,
  catalogBuildSupportedOnHost,
  catalogDraftSlug,
  catalogBuildsForHost,
  catalogFitsMemory,
  catalogPartSupportedOnHost,
  catalogPartTargets,
  catalogSharesRepo,
  catalogSupportedOnPlatform,
  catalogTargetForSlug,
  catalogTargets,
  catalogUpdateRepos,
  IMAGE_PART_CATALOG,
  MODEL_CATALOG,
  visibleCatalog,
  visibleSystemOneCatalog,
} from '../src/catalog.js';

const GIB = 2 ** 30;
/** A 128 GB Mac: every entry's memory floor is met. */
const BIG_MAC = 128 * GIB;
/** A 96 GB Mac: macOS reports exactly 96 GiB, the floor of the SSD-streaming entries. */
const MAC_96 = 96 * GIB;
/** A 36 GB Mac: below every memory floor. */
const SMALL_MAC = 36 * GIB;
/** Windows RTX Spark (~102 GiB unified CUDA pool). */
const WIN_SPARK_GPU: CatalogGpuInfo = { backend: 'cuda', totalMemoryBytes: 102 * GIB, isUnifiedMemory: true };
/** Linux DGX Spark (~128 GiB unified CUDA pool). */
const LINUX_SPARK_GPU: CatalogGpuInfo = { backend: 'cuda', totalMemoryBytes: 128 * GIB, isUnifiedMemory: true };
/** Desktop with a 48 GiB discrete CUDA GPU (e.g. RTX 6000 Ada). */
const DISCRETE_48G_GPU: CatalogGpuInfo = { backend: 'cuda', totalMemoryBytes: 48 * GIB, isUnifiedMemory: false };
/** Desktop with a 24 GiB discrete CUDA GPU (e.g. RTX 4090). */
const DISCRETE_24G_GPU: CatalogGpuInfo = { backend: 'cuda', totalMemoryBytes: 24 * GIB, isUnifiedMemory: false };
/** CPU-only host with 128 GiB system RAM. */
const CPU_ONLY_128G: CatalogGpuInfo = { backend: 'cpu', totalMemoryBytes: 128 * GIB };
/** The entries the catalog offers only from 96 GiB. */
const FLOORED = ['Qwen3.8-Flash-Next', 'Hy4-flash'];

/** `[path, bytes]` of every file of a repository listing. */
type RepoFiles = ReadonlyArray<readonly [string, number]>;

/** `mlx download model --glob` matching for `*`-only globs: anchored, case-insensitive. */
function globMatches(pattern: string, text: string): boolean {
  const glob = pattern.toLowerCase();
  const name = text.toLowerCase();
  const parts = glob.split('*');
  if (parts.length === 1) return name === glob;
  const head = parts[0]!;
  const tail = parts[parts.length - 1]!;
  const end = name.length - tail.length;
  if (end < head.length || !name.startsWith(head) || !name.endsWith(tail)) return false;
  let at = head.length;
  for (const part of parts.slice(1, -1)) {
    const found = name.indexOf(part, at);
    if (found === -1 || found + part.length > end) return false;
    at = found + part.length;
  }
  return true;
}

/** Repo files the downloader always takes beside a glob selection (`CORE_FILES` in `packages/dashboard/src/download.ts`). */
const CORE_FILES = new Set([
  'config.json',
  'tokenizer.json',
  'tokenizer_config.json',
  'special_tokens_map.json',
  'vocab.json',
  'merges.txt',
]);

/** The downloader's filter with no globs (`isWantedFile` in `packages/dashboard/src/download.ts`). */
function defaultWanted(path: string): boolean {
  return (
    CORE_FILES.has(path) ||
    ['.safetensors', '.json', '.pdiparams', '.yml', '.gguf', '.jinja'].some((suffix) => path.endsWith(suffix))
  );
}

/**
 * The files an install of `build` takes, in listing order: with globs, a glob matches the basename or the full repo
 * path, plus the core files; without, the default filter (`isWantedFileFor` in `packages/dashboard/src/download.ts`).
 */
function selectedFiles(build: CatalogBuild, files: RepoFiles): string[] {
  const globs = build.globs;
  return files
    .map(([path]) => path)
    .filter((path) =>
      globs === undefined
        ? defaultWanted(path)
        : CORE_FILES.has(path) ||
          globs.some((glob) => globMatches(glob, path) || globMatches(glob, path.split('/').pop()!)),
    );
}

/** The byte sum of `paths` in `files`. */
function bytesOf(files: RepoFiles, paths: readonly string[]): number {
  const sizes = new Map(files);
  return paths.reduce((sum, path) => sum + sizes.get(path)!, 0);
}

/** The build `id` of the entry `label`. */
function buildOf(label: string, id: string): CatalogBuild {
  const build = MODEL_CATALOG.find((entry) => entry.label === label)?.builds.find((candidate) => candidate.id === id);
  if (build === undefined) throw new Error(`no build ${label} ${id}`);
  return build;
}

/** Every build of every entry, hidden ones included. */
const ALL_BUILDS = MODEL_CATALOG.flatMap((entry) => entry.builds.map((build) => ({ entry, build })));

/** `unsloth/Qwen3.8-27B-GGUF` files on Hugging Face (2026-11-23, main 4af51b35). */
const QWEN_REPO_FILES: RepoFiles = [
  ['.gitattributes', 4238],
  ['BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf', 49986159616],
  ['BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf', 4671576000],
  ['MTP/mtp-Qwen3.8-27B-Q4_0.gguf', 1369590656],
  ['Qwen3.8-27B-Q4_0.gguf', 16056478688],
  ['Qwen3.8-27B-Q4_1.gguf', 17540705248],
  ['Qwen3.8-27B-Q8_0.gguf', 29047086048],
  ['Qwen3.8-27B-UD-IQ1_M.gguf', 6729166848],
  ['Qwen3.8-27B-UD-IQ1_S.gguf', 6192222208],
  ['Qwen3.8-27B-UD-IQ2_S.gguf', 8422719488],
  ['Qwen3.8-27B-UD-IQ2_XS.gguf', 7625883648],
  ['Qwen3.8-27B-UD-IQ2_XXS.gguf', 7206043648],
  ['Qwen3.8-27B-UD-IQ3_S.gguf', 12040883104],
  ['Qwen3.8-27B-UD-IQ3_XXS.gguf', 10934860704],
  ['Qwen3.8-27B-UD-IQ4_XS.gguf', 14352911264],
  ['Qwen3.8-27B-UD-Q2_K_XL.gguf', 9948666784],
  ['Qwen3.8-27B-UD-Q3_K_XL.gguf', 13146393504],
  ['Qwen3.8-27B-UD-Q4_K_M.gguf', 16564259744],
  ['Qwen3.8-27B-UD-Q4_K_S.gguf', 15358213024],
  ['Qwen3.8-27B-UD-Q4_K_XL.gguf', 17659407264],
  ['Qwen3.8-27B-UD-Q5_K_M.gguf', 19870878624],
  ['Qwen3.8-27B-UD-Q5_K_S.gguf', 18764794784],
  ['Qwen3.8-27B-UD-Q5_K_XL.gguf', 20976962464],
  ['Qwen3.8-27B-UD-Q6_K.gguf', 21980441504],
  ['Qwen3.8-27B-UD-Q6_K_L.gguf', 24181549984],
  ['Qwen3.8-27B-UD-Q6_K_M.gguf', 23087180704],
  ['Qwen3.8-27B-UD-Q6_K_XL.gguf', 25299061664],
  ['Qwen3.8-27B-UD-Q8_K_L.gguf', 28045695904],
  ['Qwen3.8-27B-UD-Q8_K_XL.gguf', 31457991680],
  ['README.md', 6945],
  ['config.json', 3760],
  ['imatrix_unsloth.gguf', 13642656],
  ['mmproj-BF16.gguf', 931146432],
  ['mmproj-F16.gguf', 927607488],
];

/** `unsloth/Inkling-2-Mini-GGUF` files on Hugging Face (2026-11-23, main 800c946d7b9c). */
const INKLING_REPO_FILES: RepoFiles = [
  ['.gitattributes', 5674],
  ['Inkling-2-Mini-UD-IQ1_M.gguf', 8024441024],
  ['Inkling-2-Mini-UD-IQ1_S.gguf', 7764291776],
  ['Inkling-2-Mini-UD-IQ2_XXS.gguf', 8486236352],
  ['Inkling-2-Mini-UD-IQ3_XXS.gguf', 11663309504],
  ['Inkling-2-Mini-UD-IQ4_XS.gguf', 15733755232],
  ['Inkling-2-Mini-UD-Q2_K_XL.gguf', 9138715328],
  ['Inkling-2-Mini-UD-Q3_K_XL.gguf', 13631778016],
  ['Inkling-2-Mini-UD-Q4_K_M.gguf', 16610543328],
  ['Inkling-2-Mini-UD-Q4_K_XL.gguf', 17629759456],
  ['Inkling-2-Mini-UD-Q8_K_XL.gguf', 22867451616],
  ['Mainline_Support/Inkling-2-Mini-UD-IQ1_M.gguf_file', 8024442304],
  ['Mainline_Support/Inkling-2-Mini-UD-IQ1_S.gguf_file', 7764293056],
  ['Mainline_Support/Inkling-2-Mini-UD-IQ2_XXS.gguf_file', 8486237632],
  ['Mainline_Support/Inkling-2-Mini-UD-IQ3_XXS.gguf_file', 11663310784],
  ['Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file', 15733756512],
  ['Mainline_Support/Inkling-2-Mini-UD-Q2_K_XL.gguf_file', 9138716608],
  ['Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file', 13631779296],
  ['Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file', 16610544608],
  ['Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file', 17629760736],
  ['Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file', 22867452896],
  ['Mainline_Support/README.md', 5733],
  ['Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file', 503889952],
  ['README.md', 56464],
  ['assets/size_vs_kld.png', 273844],
  ['assets/size_vs_top1.png', 275713],
  ['dspark-Inkling-2-Mini-Q8_0.gguf', 402278560],
  ['dspark/README.md', 4144],
  ['dspark/dspark-Inkling-2-Mini-BF16-mainline.gguf_file', 749371936],
  ['dspark/dspark-Inkling-2-Mini-BF16.gguf', 647792800],
  ['mmproj-BF16.gguf', 641805760],
  ['mmproj-F16.gguf', 639348160],
  ['mmproj-F32.gguf', 1273048512],
];

/** `thinkingmachines/Inkling-2-Mini` files on Hugging Face (2026-11-23, main 7a67ae23). */
const INKLING_ORIGINAL_REPO_FILES: RepoFiles = [
  ['.gitattributes', 1570],
  ['README.md', 54898],
  ['chat_template.jinja', 6868],
  ['config.json', 2722],
  ['generation_config.json', 98],
  ['hf_quant_config.json', 67924],
  ['model-00001-of-00001.safetensors', 19526019168],
  ['model.safetensors.index.json', 109300],
  ['mtp.safetensors', 635801416],
  ['processor_config.json', 461],
  ['special_tokens_map.json', 529],
  ['tiktoken/tokenizer.model', 3386494],
  ['tokenizer.json', 26178678],
  ['tokenizer_config.json', 13235],
];

/** `unsloth/Qwen4-35B-A3B-GGUF` files on Hugging Face (2026-12-28, main b068eeccbecf). */
const QWEN4_35B_REPO_FILES: RepoFiles = [
  ['.gitattributes', 9927],
  ['BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf', 36113704416],
  ['BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf', 35736365888],
  ['BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf', 40960917696],
  ['LICENSE', 11544],
  ['MTP/DFLASH_LICENSE', 11539],
  ['MTP/DFLASH_NOTICE', 385],
  ['MTP/README.md', 2261],
  ['MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf', 240357440],
  ['MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf', 431124544],
  ['MTP/graft_mtp.py', 4067],
  ['MTP/mtp-Qwen4-35B-A3B-BF16.gguf', 3763559936],
  ['MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf', 1578429920],
  ['MTP/mtp-Qwen4-35B-A3B-Q5_K.gguf', 1685523936],
  ['MTP/mtp-Qwen4-35B-A3B-Q6_K.gguf', 1799311328],
  ['MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf', 2006805984],
  ['Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf', 38232743776],
  ['Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf', 21760487616],
  ['README.md', 16790],
  ['UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf', 11463876704],
  ['UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00002-of-00002.gguf', 11520258240],
  ['UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf', 10373881952],
  ['UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf', 11520258240],
  ['UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf', 15092736096],
  ['UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf', 11520258240],
  ['UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf', 14020075616],
  ['UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf', 11520258240],
  ['UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf', 12999819360],
  ['UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf', 11520258240],
  ['UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf', 12396617824],
  ['UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf', 11520258240],
  ['UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf', 18365120608],
  ['UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf', 11520258240],
  ['UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf', 17301864544],
  ['UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf', 11520258240],
  ['UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf', 21581766752],
  ['UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf', 11520258240],
  ['UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf', 20516282464],
  ['UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf', 11520258240],
  ['UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf', 16161538144],
  ['UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf', 11520258240],
  ['UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf', 19360743520],
  ['UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf', 11520258240],
  ['UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf', 23664328800],
  ['UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf', 11520258240],
  ['UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf', 22655508576],
  ['UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf', 11520258240],
  ['UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', 25096552544],
  ['UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf', 11520258240],
  ['UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf', 27017822816],
  ['UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf', 15360344256],
  ['UD-Q5_K_S/Qwen4-35B-A3B-UD-Q5_K_S-00001-of-00002.gguf', 25898205792],
  ['UD-Q5_K_S/Qwen4-35B-A3B-UD-Q5_K_S-00002-of-00002.gguf', 15360344256],
  ['UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf', 27838636640],
  ['UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf', 15360344256],
  ['UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf', 29186981984],
  ['UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf', 21760487616],
  ['UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf', 30450999392],
  ['UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf', 21760487616],
  ['UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf', 41651081312],
  ['UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf', 21760487616],
  ['engram/Qwen4-35B-A3B-engram-BF16.gguf_file', 40960917696],
  ['engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file', 11520258240],
  ['engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file', 15360344256],
  ['engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file', 21760487616],
  ['engram/README.md', 5020],
  ['engram/set_split.py', 350],
  ['imatrix_unsloth.gguf_file', 389173984],
  ['mmproj-BF16.gguf', 902822144],
  ['mmproj-F16.gguf', 899283200],
  ['mmproj-F32.gguf', 1786304768],
];

/** `Brooooooklyn/Qwen4-35B-A3B-NVFP4-MXFP8` files on Hugging Face (MXFP8 dense + ModelOpt NVFP4 experts). */
const QWEN4_35B_NVFP4_MXFP8_REPO_FILES: RepoFiles = [
  ['.gitattributes', 1519],
  ['README-tokenizer.md', 6270],
  ['README.md', 6679],
  ['config.json', 26141],
  ['configuration.json', 29],
  ['encoding_qwen4.py', 31642],
  ['generation_config.json', 201],
  ['hf_quant_config.json', 19278],
  ['model-00001-of-00011.safetensors', 4320101152],
  ['model-00002-of-00011.safetensors', 4320101160],
  ['model-00003-of-00011.safetensors', 4320101160],
  ['model-00004-of-00011.safetensors', 4320101168],
  ['model-00005-of-00011.safetensors', 3200074952],
  ['model-00006-of-00011.safetensors', 4797776868],
  ['model-00007-of-00011.safetensors', 4696012568],
  ['model-00008-of-00011.safetensors', 4672329920],
  ['model-00009-of-00011.safetensors', 4671335160],
  ['model-00010-of-00011.safetensors', 4086728008],
  ['model-00011-of-00011.safetensors', 1620050576],
  ['model.safetensors.index.json', 13735040],
  ['preprocessor_config.json', 476],
  ['processing_qwen4.py', 31336],
  ['processor_config.json', 132],
  ['qwen4_detector.py', 7781],
  ['test_compat_tool_order.py', 10286],
  ['test_tokenization_qwen4.py', 4003],
  ['tiktoken.model', 4827458],
  ['tokenization_qwen4.py', 14370],
  ['tokenizer-compat/chat_template.jinja', 11373],
  ['tokenizer-compat/merges.txt', 3600846],
  ['tokenizer-compat/tokenizer.json', 13305274],
  ['tokenizer-compat/tokenizer_config.json', 8313],
  ['tokenizer-compat/vocab.json', 6970804],
  ['tokenizer_config.json', 7334],
  ['video_preprocessor_config.json', 471],
];

/** `unsloth/Qwen3.8-Flash-Next-GGUF` files on Hugging Face (2026-11-23, main f5d175de2cf7). */
const FLASH_NEXT_REPO_FILES: RepoFiles = [
  ['.gitattributes', 9116],
  ['BF16/Qwen3.8-Flash-Next-BF16-00001-of-00008.gguf', 10946368],
  ['BF16/Qwen3.8-Flash-Next-BF16-00002-of-00008.gguf', 10447201664],
  ['BF16/Qwen3.8-Flash-Next-BF16-00003-of-00008.gguf', 102400491712],
  ['BF16/Qwen3.8-Flash-Next-BF16-00004-of-00008.gguf', 48394236672],
  ['BF16/Qwen3.8-Flash-Next-BF16-00005-of-00008.gguf', 48367899040],
  ['BF16/Qwen3.8-Flash-Next-BF16-00006-of-00008.gguf', 48615233984],
  ['BF16/Qwen3.8-Flash-Next-BF16-00007-of-00008.gguf', 48367899040],
  ['BF16/Qwen3.8-Flash-Next-BF16-00008-of-00008.gguf', 47426022016],
  ['MTP/README.md', 5906],
  ['MTP/mtp-Qwen3.8-Flash-Next-BF16.gguf', 7770760320],
  ['MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf', 2786204800],
  ['MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf', 4137429120],
  ['MTP/mtp-Qwen3.8-Flash-Next-shared-BF16.gguf', 5227963456],
  ['MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf', 1907151936],
  ['MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf', 2786568256],
  ['Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf', 10946624],
  ['Q8_0/Qwen3.8-Flash-Next-Q8_0-00002-of-00006.gguf', 682434912],
  ['Q8_0/Qwen3.8-Flash-Next-Q8_0-00003-of-00006.gguf', 54400261312],
  ['Q8_0/Qwen3.8-Flash-Next-Q8_0-00004-of-00006.gguf', 49446841216],
  ['Q8_0/Qwen3.8-Flash-Next-Q8_0-00005-of-00006.gguf', 49668930400],
  ['Q8_0/Qwen3.8-Flash-Next-Q8_0-00006-of-00006.gguf', 34015618784],
  ['README.md', 60460],
  ['UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00001-of-00003.gguf', 10946618],
  ['UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00002-of-00003.gguf', 39196009888],
  ['UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00003-of-00003.gguf', 28800138432],
  ['UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf', 10946618],
  ['UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00002-of-00003.gguf', 37568095648],
  ['UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00003-of-00003.gguf', 28800138432],
  ['UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf', 10946618],
  ['UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf', 47021008288],
  ['UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf', 28800138432],
  ['UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf', 10946618],
  ['UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf', 49946027488],
  ['UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00003-of-00004.gguf', 4869325888],
  ['UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00004-of-00004.gguf', 28800138432],
  ['UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf', 10946618],
  ['UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00004.gguf', 49604491008],
  ['UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00004.gguf', 15256783680],
  ['UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf', 28800138432],
  ['UD-Q2_0/Qwen3.8-Flash-Next-UD-Q2_0-00001-of-00003.gguf', 10946618],
  ['UD-Q2_0/Qwen3.8-Flash-Next-UD-Q2_0-00002-of-00003.gguf', 41738806688],
  ['UD-Q2_0/Qwen3.8-Flash-Next-UD-Q2_0-00003-of-00003.gguf', 28800138432],
  ['UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf', 10946618],
  ['UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00004.gguf', 49732486272],
  ['UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00004.gguf', 1037181344],
  ['UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00004-of-00004.gguf', 28800138432],
  ['UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf', 10946618],
  ['UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00002-of-00004.gguf', 49742117248],
  ['UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00003-of-00004.gguf', 10911746208],
  ['UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00004-of-00004.gguf', 28800138432],
  ['UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf', 10946618],
  ['UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf', 49720539552],
  ['UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf', 32803030176],
  ['UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf', 28800138432],
  ['UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00001-of-00006.gguf', 10946618],
  ['UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00002-of-00006.gguf', 682434912],
  ['UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00003-of-00006.gguf', 54400261312],
  ['UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00004-of-00006.gguf', 49990245824],
  ['UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00005-of-00006.gguf', 49882416192],
  ['UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00006-of-00006.gguf', 3320101792],
  ['UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00001-of-00006.gguf', 10946624],
  ['UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00002-of-00006.gguf', 682434912],
  ['UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00003-of-00006.gguf', 54400261312],
  ['UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00004-of-00006.gguf', 49814108512],
  ['UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00005-of-00006.gguf', 49419317344],
  ['UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00006-of-00006.gguf', 14838313984],
  ['engram/Qwen3.8-Flash-Next-engram-BF16.gguf_file', 102400491712],
  ['engram/Qwen3.8-Flash-Next-engram-IQ4_NL.gguf_file', 28800138432],
  ['engram/Qwen3.8-Flash-Next-engram-Q5_1.gguf_file', 38400184512],
  ['engram/Qwen3.8-Flash-Next-engram-Q8_0.gguf_file', 54400261312],
  ['engram/README.md', 5097],
  ['engram/set_split.py', 350],
  ['imatrix_unsloth.gguf_file', 580038720],
  ['mmproj-BF16.gguf', 907542944],
  ['mmproj-F16.gguf', 904004000],
  ['mtp-Qwen3.8-Flash-Next-Q8_0.gguf', 4137429120],
];

/** `AngelSlim/Hy4-flash-GGUF` files on Hugging Face (2026-11-27, main c50d4dd30be4). */
const HY4_REPO_FILES: RepoFiles = [
  ['.gitattributes', 3228],
  ['Hy4-flash-IQ2_AH-00001-of-00002.gguf', 71635656768],
  ['Hy4-flash-IQ2_AH-00002-of-00002.gguf', 63360616128],
  ['Hy4-flash-Q3_K-00001-of-00002.gguf', 92010389504],
  ['Hy4-flash-Q3_K-00002-of-00002.gguf', 63360616128],
  ['Hy4-flash-Q4_K_M-00001-of-00002.gguf', 104986517504],
  ['Hy4-flash-Q4_K_M-00002-of-00002.gguf', 63360616128],
  ['Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf', 101480367104],
  ['Hy4-flash-Q4_K_M_MTP_Q8_0-00002-of-00002.gguf', 63360616128],
  ['Hy4-flash-Q4_K_M_MTP_Q8_0_Prune25-00001-of-00002.gguf', 78078488544],
  ['Hy4-flash-Q4_K_M_MTP_Q8_0_Prune25-00002-of-00002.gguf', 63360616128],
  ['Hy4-flash-SPARK-4Bit-Fast.gguf', 159611554144],
  ['Hy4-flash-SPARK-4Bit.gguf', 162509777248],
  ['LICENSE', 13942],
  ['README.md', 7331],
  ['README_CN.md', 7071],
  ['README_MAC-Metal.md', 13421],
  ['README_MAC-Metal.zh-CN.md', 6142],
  ['README_SPARK-4Bit.md', 15667],
  ['README_strata.md', 9126],
  ['README_strata.zh-CN.md', 10397],
  ['README_strata_MAC-Metal.md', 6579],
  ['angelslim-hy4flash-edge-light.gif', 8441732],
  ['hy4-flash-gguf-benchmark.png', 345363],
  ['hy4-flash_dfly_Q8_0.gguf', 903685664],
  ['mmproj-Hy4-flash-bf16.gguf', 1044397440],
  ['patch/hy4-flash-mac-minimal.patch', 626090],
  ['patch/hy4-flash-spark.patch', 1419366],
];

/** `ggml-org/Clef-Flash-GGUF` files on Hugging Face (2026-11-12, main c3d92545). */
const CLEF_FLASH_REPO_FILES: RepoFiles = [
  ['.gitattributes', 1820],
  ['.src_sha', 49],
  ['Clef-Flash-BF16.gguf', 18164488448],
  ['Clef-Flash-Q4_K_M.gguf', 6732781824],
  ['Clef-Flash-Q8_0.gguf', 9657260288],
  ['README.md', 559],
  ['convert.log', 337134],
  ['mmproj-Clef-Flash-BF16.gguf', 921704928],
  ['mmproj-Clef-Flash-Q8_0.gguf', 624229728],
];

/** `ggml-org/Clef-GGUF` files on Hugging Face (2026-11-12, main 415c1d23). */
const CLEF_REPO_FILES: RepoFiles = [
  ['.gitattributes', 1790],
  ['.src_sha', 49],
  ['Clef-BF16.gguf', 54064664736],
  ['Clef-Q4_K_M.gguf', 19540136096],
  ['Clef-Q8_0.gguf', 28732215456],
  ['README.md', 535],
  ['convert.log', 523228],
  ['mmproj-Clef-BF16.gguf', 931146336],
  ['mmproj-Clef-Q8_0.gguf', 629247456],
];

/** `Brooooooklyn/Clef-2-GGUF` files on Hugging Face (split UD-Q6_K / UD-Q4_K_XL GGUFs + mmproj + joint head + Qwen4 tokenizer). */
const CLEF2_GGUF_REPO_FILES: RepoFiles = [
  ['LICENSE', 11_544],
  ['README.md', 2_950],
  ['UD-Q4_K_XL/Clef-2-UD-Q4_K_XL-00001-of-00002.gguf', 24_114_272_544],
  ['UD-Q4_K_XL/Clef-2-UD-Q4_K_XL-00002-of-00002.gguf', 11_520_258_240],
  ['UD-Q6_K/Clef-2-UD-Q6_K-00001-of-00002.gguf', 28_260_866_336],
  ['UD-Q6_K/Clef-2-UD-Q6_K-00002-of-00002.gguf', 21_760_487_616],
  ['config.json', 3_831],
  ['generation_config.json', 201],
  ['joint_head.safetensors', 218_363_968],
  ['joint_head_config.json', 137],
  ['mmproj-BF16.gguf', 902_821_824],
  ['preprocessor_config.json', 476],
  ['processor_config.json', 132],
  ['tiktoken.model', 4_827_458],
  ['tokenizer_config.json', 7_645],
  ['video_preprocessor_config.json', 471],
];

/** `Brooooooklyn/Clef-2-NVFP4-MXFP8` files on Hugging Face (MXFP8 dense + ModelOpt NVFP4 experts + joint head + Qwen4 tokenizer). */
const CLEF2_NVFP4_REPO_FILES: RepoFiles = [
  ['.gitattributes', 1_570],
  ['LICENSE', 11_544],
  ['README.md', 2_002],
  ['config.json', 8_884],
  ['encoding_qwen4.py', 32_745],
  ['generation_config.json', 201],
  ['joint_head.safetensors', 218_363_968],
  ['joint_head_config.json', 137],
  ['joint_schema_model.py', 26_409],
  ['model-00001-of-00033.safetensors', 1_920_046_864],
  ['model-00002-of-00033.safetensors', 1_920_046_880],
  ['model-00003-of-00033.safetensors', 1_920_046_880],
  ['model-00004-of-00033.safetensors', 1_920_046_880],
  ['model-00005-of-00033.safetensors', 1_920_046_880],
  ['model-00006-of-00033.safetensors', 1_920_046_880],
  ['model-00007-of-00033.safetensors', 1_920_046_880],
  ['model-00008-of-00033.safetensors', 1_920_046_880],
  ['model-00009-of-00033.safetensors', 1_920_046_896],
  ['model-00010-of-00033.safetensors', 1_920_046_904],
  ['model-00011-of-00033.safetensors', 1_606_298_256],
  ['model-00012-of-00033.safetensors', 1_057_720_504],
  ['model-00013-of-00033.safetensors', 906_613_632],
  ['model-00014-of-00033.safetensors', 906_613_632],
  ['model-00015-of-00033.safetensors', 906_613_632],
  ['model-00016-of-00033.safetensors', 906_615_936],
  ['model-00017-of-00033.safetensors', 906_683_904],
  ['model-00018-of-00033.safetensors', 906_618_240],
  ['model-00019-of-00033.safetensors', 915_269_256],
  ['model-00020-of-00033.safetensors', 907_765_544],
  ['model-00021-of-00033.safetensors', 910_812_696],
  ['model-00022-of-00033.safetensors', 906_618_240],
  ['model-00023-of-00033.safetensors', 906_634_760],
  ['model-00024-of-00033.safetensors', 906_618_240],
  ['model-00025-of-00033.safetensors', 907_666_936],
  ['model-00026-of-00033.safetensors', 906_618_240],
  ['model-00027-of-00033.safetensors', 945_416_240],
  ['model-00028-of-00033.safetensors', 907_699_856],
  ['model-00029-of-00033.safetensors', 906_683_928],
  ['model-00030-of-00033.safetensors', 906_634_760],
  ['model-00031-of-00033.safetensors', 2_619_048_592],
  ['model-00032-of-00033.safetensors', 2_925_112_640],
  ['model-00033-of-00033.safetensors', 1_237_447_992],
  ['model.safetensors.index.json', 10_352_170],
  ['preprocessor_config.json', 476],
  ['processing_qwen4.py', 31_336],
  ['processor_config.json', 132],
  ['tiktoken.model', 4_827_458],
  ['tokenization_qwen4.py', 14_766],
  ['tokenizer_config.json', 7_645],
  ['video_preprocessor_config.json', 471],
];

/** `Brooooooklyn/Clairic-Flash-GGUF` files on Hugging Face (Clairic Flash UD-Q6_K + mmproj + Clair head). */
const CLAIRIC_FLASH_GGUF_REPO_FILES: RepoFiles = [
  ['.gitattributes', 1_704],
  ['Clairic-Flash-UD-Q4_K_XL.gguf', 6_429_716_416],
  ['Clairic-Flash-UD-Q6_K.gguf', 8_987_439_040],
  ['Clairic-Flash-UD-Q8_K_XL.gguf', 11_124_961_216],
  ['README.md', 2_464],
  ['clair_head.safetensors', 261_485_564],
  ['clair_head_config.json', 327],
  ['mmproj-BF16.gguf', 921_704_864],
  ['preprocessor_config.json', 390],
];

/** `Brooooooklyn/Clairic-GGUF` files on Hugging Face (Clairic 27B UD-Q6_K + mmproj + Clair head). */
const CLAIRIC_GGUF_REPO_FILES: RepoFiles = [
  ['.gitattributes', 1_692],
  ['Clairic-UD-Q4_K_XL.gguf', 17_659_406_176],
  ['Clairic-UD-Q6_K.gguf', 21_980_440_416],
  ['Clairic-UD-Q8_K_XL.gguf', 31_457_990_496],
  ['README.md', 2_412],
  ['clair_head.safetensors', 290_407_428],
  ['clair_head_config.json', 327],
  ['mmproj-BF16.gguf', 931_146_272],
  ['preprocessor_config.json', 390],
];

/** `unsloth/Muse-Glimmer-1.5-30B-GGUF` files on Hugging Face (2026-12-24). */
const MUSE_GLIMMER_15_GGUF_REPO_FILES: RepoFiles = [
  ['.gitattributes', 3_261],
  ['Muse-Glimmer-1.5-30B-BF16.gguf', 55_725_521_120],
  ['Muse-Glimmer-1.5-30B-NVFP4.gguf', 16_358_746_144],
  ['Muse-Glimmer-1.5-30B-Q8_0.gguf', 29_612_982_336],
  ['Muse-Glimmer-1.5-30B-UD-IQ2_M.gguf', 12_251_578_656],
  ['Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf', 11_508_309_792],
  ['Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf', 10_740_580_128],
  ['Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf', 13_354_025_248],
  ['Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf', 13_124_419_872],
  ['Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf', 15_678_766_368],
  ['Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf', 12_439_331_104],
  ['Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf', 14_115_152_160],
  ['Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf', 15_686_273_120],
  ['Muse-Glimmer-1.5-30B-UD-Q5_K_L.gguf', 19_768_552_224],
  ['Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf', 19_194_299_168],
  ['Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf', 21_777_060_128],
  ['Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf', 26_245_435_936],
  ['README.md', 13_935],
  ['dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf', 1_883_987_232],
  ['dflash/dflash-Muse-Glimmer-1.5-30B-BF16.gguf', 5_558_099_616],
  ['dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf', 1_883_991_360],
  ['dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf', 2_959_526_912],
  ['imatrix_unsloth.gguf_file', 13_422_912],
  ['mmproj-Muse-Glimmer-1.5-30B-BF16.gguf', 3_852_786_720],
  ['mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf', 1_664_293_824],
  ['mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf', 2_055_298_080],
];

/** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` files on Hugging Face (2026-12-24). */
const MUSE_GLIMMER_15_NVFP4_REPO_FILES: RepoFiles = [
  ['.gitattributes', 1_570],
  ['LICENSE', 11_358],
  ['README.md', 17_607],
  ['USAGE_POLICY.md', 5_238],
  ['chat_template.jinja', 17_034],
  ['config.json', 93_229],
  ['generation_config.json', 178],
  ['hf_quant_config.json', 88_082],
  ['model-00001-of-00005.safetensors', 4_453_729_620],
  ['model-00002-of-00005.safetensors', 4_486_716_256],
  ['model-00003-of-00005.safetensors', 4_486_716_240],
  ['model-00004-of-00005.safetensors', 2_243_357_852],
  ['model-00005-of-00005.safetensors', 1_730_909_928],
  ['model.safetensors.index.json', 269_062],
  ['processor_config.json', 1_119],
  ['qat_quantization_spec.json', 4_126],
  ['tokenizer.json', 28_129_897],
  ['tokenizer_config.json', 79_967],
];

/** The real file list of each published build’s repository. */
const REPO_FILES: ReadonlyMap<string, RepoFiles> = new Map([
  ['unsloth/Inkling-2-Mini-GGUF', INKLING_REPO_FILES],
  ['thinkingmachines/Inkling-2-Mini', INKLING_ORIGINAL_REPO_FILES],
  ['unsloth/Qwen3.8-27B-GGUF', QWEN_REPO_FILES],
  ['unsloth/Muse-Glimmer-1.5-30B-GGUF', MUSE_GLIMMER_15_GGUF_REPO_FILES],
  ['meta-models/Muse-Glimmer-1.5-30B-NVFP4', MUSE_GLIMMER_15_NVFP4_REPO_FILES],
  ['unsloth/Qwen4-35B-A3B-GGUF', QWEN4_35B_REPO_FILES],
  ['Brooooooklyn/Qwen4-35B-A3B-NVFP4-MXFP8', QWEN4_35B_NVFP4_MXFP8_REPO_FILES],
  ['unsloth/Qwen3.8-Flash-Next-GGUF', FLASH_NEXT_REPO_FILES],
  ['AngelSlim/Hy4-flash-GGUF', HY4_REPO_FILES],
  ['Brooooooklyn/Clairic-Flash-GGUF', CLAIRIC_FLASH_GGUF_REPO_FILES],
  ['Brooooooklyn/Clairic-GGUF', CLAIRIC_GGUF_REPO_FILES],
  ['ggml-org/Clef-Flash-GGUF', CLEF_FLASH_REPO_FILES],
  ['ggml-org/Clef-GGUF', CLEF_REPO_FILES],
  ['Brooooooklyn/Clef-2-GGUF', CLEF2_GGUF_REPO_FILES],
  ['Brooooooklyn/Clef-2-NVFP4-MXFP8', CLEF2_NVFP4_REPO_FILES],
]);

describe('install folders', () => {
  it('pins every install folder', () => {
    const folders = [
      ...ALL_BUILDS.map(({ entry, build }) => [entry.label, build.id, catalogBuildSlug(build, 'darwin')]),
      ...MODEL_CATALOG.flatMap((entry) =>
        entry.draft === undefined ? [] : [[entry.label, entry.draft.label, catalogDraftSlug(entry.draft)]],
      ),
    ];
    expect(folders).toEqual([
      ['Qwen4-35B-A3B', 'UD-Q6_K', 'qwen4-35b-a3b-gguf-ud-q6_k'],
      ['Qwen4-35B-A3B', 'UD-Q4_K_XL', 'qwen4-35b-a3b-gguf'],
      ['Qwen4-35B-A3B', 'NVFP4-MXFP8', 'qwen4-35b-a3b-nvfp4-mxfp8'],
      ['Inkling-2-Mini', 'UD-Q4_K_M', 'inkling-2-mini-gguf-ud-q4_k_m'],
      ['Inkling-2-Mini', 'UD-Q4_K_XL', 'inkling-2-mini-gguf'],
      ['Inkling-2-Mini', 'Original', 'inkling-2-mini'],
      ['Qwen3.8-27B', 'UD-Q4_K_XL', 'qwen3.8-27b-gguf'],
      ['Qwen3.8-27B', 'UD-Q4_K_M', 'qwen3.8-27b-gguf-ud-q4_k_m'],
      ['Muse-Glimmer-1.5-30B', 'UD-Q4_K_XL', 'muse-glimmer-1.5-30b-gguf'],
      ['Muse-Glimmer-1.5-30B', 'NVFP4', 'muse-glimmer-1.5-30b-nvfp4'],
      ['Qwen3.8-Flash-Next', 'UD-Q4_K_XL', 'qwen3.8-flash-next-gguf'],
      ['Hy4-flash', 'Q4_K_M', 'hy4-flash-gguf'],
      ['Hy4-flash', 'SPARK-4Bit', 'hy4-flash-gguf-spark-4bit'],
      ['Hy4-flash', 'SPARK-4Bit-Fast', 'hy4-flash-gguf-spark-4bit-fast'],
      ['Gemma-4-12B', 'MXFP', 'gemma-4-12b-it-mxfp-mlx'],
      ['Nemotron-3.5-Lightning-30B-A3B', 'NVFP4', 'nvidia-nemotron-3.5-lightning-30b-a3b-nvfp4-mlx'],
      ['Clairic Flash (9B)', 'UD-Q6_K', 'clairic-flash-gguf-ud-q6_k'],
      ['Clairic Flash (9B)', 'NVFP4-MXFP8', 'clairic-flash-nvfp4-mxfp8'],
      ['Clairic (27B)', 'UD-Q6_K', 'clairic-gguf-ud-q6_k'],
      ['Clairic (27B)', 'NVFP4-MXFP8', 'clairic-nvfp4-mxfp8'],
      ['CLEF Flash (9B)', 'Q8_0', 'clef-flash-gguf'],
      ['CLEF Flash (9B)', 'Q4_K_M', 'clef-flash-gguf-q4_k_m'],
      ['CLEF (27B)', 'Q8_0', 'clef-gguf'],
      ['CLEF (27B)', 'Q4_K_M', 'clef-gguf-q4_k_m'],
      ['Clef-2 (35B-A3B)', 'UD-Q6_K', 'clef-2-gguf-ud-q6_k'],
      ['Clef-2 (35B-A3B)', 'NVFP4-MXFP8', 'clef-2-nvfp4-mxfp8'],
      ['Qwen4-35B-A3B', 'Qwen4-35B-A3B DFlash2', 'qwen4-35b-a3b-dflash2'],
      ['Inkling-2-Mini', 'Inkling-2-Mini DFlash2', 'inkling-2-mini-dflash2'],
      ['Qwen3.8-27B', 'DFlash2', 'qwen3.8-27b-dflash2'],
      ['Muse-Glimmer-1.5-30B', 'Muse-Glimmer-1.5-30B NVFP4 Assistant', 'muse-glimmer-1.5-30b-nvfp4-assistant'],
      ['Hy4-flash', 'Hy4-flash DFly2-B6', 'hy4-flash-dfly2-b6'],
    ]);
    const names = folders.map((row) => row[2]);
    expect(new Set(names).size).toBe(names.length);
  });

  it('gives at most one build of a repository the folder with no suffix', () => {
    const plain = new Map<string, number>();
    for (const { build } of ALL_BUILDS) {
      if (build.folderSuffix !== undefined) continue;
      plain.set(build.hfRepo, (plain.get(build.hfRepo) ?? 0) + 1);
    }
    for (const [repo, count] of plain) expect(count, repo).toBe(1);
    // A suffix is for a build whose repository another build installs, or historically installed via `retiredIds`
    // (preserving existing install folders and avoiding collisions with retired build slugs).
    const repoBuildCounts = new Map<string, number>();
    for (const { build } of ALL_BUILDS) {
      repoBuildCounts.set(build.hfRepo, (repoBuildCounts.get(build.hfRepo) ?? 0) + 1);
    }
    for (const { build } of ALL_BUILDS) {
      if (build.folderSuffix !== undefined && (build.retiredIds?.length ?? 0) === 0) {
        expect(repoBuildCounts.get(build.hfRepo), build.id).toBeGreaterThan(1);
      }
    }
  });

  it('names the repositories shared by multiple builds (active or retired) on each platform, and only those', () => {
    const sharedOn = (platform: NodeJS.Platform) =>
      ALL_BUILDS.filter(
        ({ build }) => catalogSupportedOnPlatform(build, platform) && catalogSharesRepo(build, platform),
      ).map(({ entry, build }) => [entry.label, build.id]);
    expect(sharedOn('darwin')).toEqual([
      ['Qwen4-35B-A3B', 'UD-Q6_K'],
      ['Qwen4-35B-A3B', 'UD-Q4_K_XL'],
      ['Inkling-2-Mini', 'UD-Q4_K_M'],
      ['Inkling-2-Mini', 'UD-Q4_K_XL'],
      ['Qwen3.8-27B', 'UD-Q4_K_XL'],
      ['Qwen3.8-27B', 'UD-Q4_K_M'],
      ['Clairic Flash (9B)', 'UD-Q6_K'],
      ['Clairic (27B)', 'UD-Q6_K'],
      ['CLEF Flash (9B)', 'Q8_0'],
      ['CLEF Flash (9B)', 'Q4_K_M'],
      ['CLEF (27B)', 'Q8_0'],
      ['CLEF (27B)', 'Q4_K_M'],
      ['Clef-2 (35B-A3B)', 'UD-Q6_K'],
    ]);
    for (const platform of ['win32', 'linux'] as const) {
      expect(sharedOn(platform), platform).toEqual([
        ['Qwen4-35B-A3B', 'UD-Q6_K'],
        ['Qwen4-35B-A3B', 'UD-Q4_K_XL'],
        ['Inkling-2-Mini', 'UD-Q4_K_M'],
        ['Inkling-2-Mini', 'UD-Q4_K_XL'],
        ['Qwen3.8-27B', 'UD-Q4_K_XL'],
        ['Qwen3.8-27B', 'UD-Q4_K_M'],
        ['Hy4-flash', 'SPARK-4Bit'],
        ['Hy4-flash', 'SPARK-4Bit-Fast'],
        ['CLEF Flash (9B)', 'Q8_0'],
        ['CLEF Flash (9B)', 'Q4_K_M'],
        ['CLEF (27B)', 'Q8_0'],
        ['CLEF (27B)', 'Q4_K_M'],
      ]);
    }
  });

  it('resolves the CUDA build only when a build carries one, and its folder follows the repo', () => {
    // Via the pure parameter, never by mutating `process.platform`: that global is
    // shared with every test file on this worker.
    const withCuda: CatalogBuild = { id: 't', hfRepo: 'a/Metal', hfRepoCuda: 'a/Cuda-X', sizeGb: 1, source: 'MLX' };
    expect(catalogBuildRepo(withCuda, 'linux')).toBe('a/Cuda-X');
    expect(catalogBuildRepo(withCuda, 'darwin')).toBe('a/Metal');
    expect(catalogBuildSlug(withCuda, 'linux')).toBe('cuda-x');
    expect(catalogBuildSlug({ ...withCuda, folderSuffix: 'q4' }, 'darwin')).toBe('metal-q4');
    for (const { entry, build } of ALL_BUILDS) {
      expect(build.hfRepoCuda, entry.label).toBeUndefined();
      expect(catalogBuildRepo(build, 'linux'), entry.label).toBe(build.hfRepo);
      expect(catalogBuildRepo(build), entry.label).toBe(catalogBuildRepo(build, process.platform));
    }
  });
});

describe('builds', () => {
  it('pins the six chat models and their builds to their verified repos + sidecar sources', () => {
    // Load-bearing strings: a typo here is a 404 at best and the wrong weights
    // at worst. Verified on Hugging Face.
    expect(
      visibleCatalog(BIG_MAC, 'darwin').map((entry) => [
        entry.label,
        entry.builds.map((build) => [build.id, build.hfRepo, build.assetsRepo, build.sizeGb, build.source]),
      ]),
    ).toEqual([
      [
        'Qwen4-35B-A3B',
        [
          ['UD-Q6_K', 'unsloth/Qwen4-35B-A3B-GGUF', 'Qwen/Qwen4-35B-A3B', 51.9, 'Unsloth GGUF'],
          ['UD-Q4_K_XL', 'unsloth/Qwen4-35B-A3B-GGUF', 'Qwen/Qwen4-35B-A3B', 47.8, 'Unsloth GGUF'],
        ],
      ],
      [
        'Inkling-2-Mini',
        [
          ['Original', 'thinkingmachines/Inkling-2-Mini', undefined, 20.2, 'Thinking Machines'],
          ['UD-Q4_K_M', 'unsloth/Inkling-2-Mini-GGUF', 'thinkingmachines/Inkling-2-Mini', 17.7, 'Unsloth GGUF'],
          ['UD-Q4_K_XL', 'unsloth/Inkling-2-Mini-GGUF', 'thinkingmachines/Inkling-2-Mini', 18.7, 'Unsloth GGUF'],
        ],
      ],
      [
        'Qwen3.8-27B',
        [
          ['UD-Q4_K_XL', 'unsloth/Qwen3.8-27B-GGUF', 'Qwen/Qwen3.8-27B', 18.6, 'Unsloth GGUF'],
          ['UD-Q4_K_M', 'unsloth/Qwen3.8-27B-GGUF', 'Qwen/Qwen3.8-27B', 17.5, 'Unsloth GGUF'],
        ],
      ],
      [
        'Muse-Glimmer-1.5-30B',
        [['UD-Q4_K_XL', 'unsloth/Muse-Glimmer-1.5-30B-GGUF', 'meta-models/Muse-Glimmer-1.5-30B', 17.6, 'Unsloth GGUF']],
      ],
      [
        'Qwen3.8-Flash-Next',
        [['UD-Q4_K_XL', 'unsloth/Qwen3.8-Flash-Next-GGUF', 'Qwen/Qwen3.8-Flash-Next', 112.2, 'Unsloth GGUF']],
      ],
      ['Hy4-flash', [['Q4_K_M', 'AngelSlim/Hy4-flash-GGUF', 'tencent/Hy4-flash', 169.4, 'AngelSlim GGUF']]],
    ]);
    expect(MODEL_CATALOG.map((entry) => entry.label)).not.toContain('Gemma-4-26B-A4B');
  });

  it('every repo is a plausible HF slug, and every build id is unique in its entry', () => {
    for (const entry of MODEL_CATALOG) {
      const ids = entry.builds.map((build) => build.id);
      expect(new Set(ids).size, entry.label).toBe(ids.length);
      for (const build of entry.builds) {
        expect(build.hfRepo, entry.label).toMatch(/^[A-Za-z0-9_-]+\/[A-Za-z0-9._-]+$/);
        if (build.assetsRepo !== undefined) {
          expect(build.assetsRepo, entry.label).toMatch(/^[A-Za-z0-9_-]+\/[A-Za-z0-9._-]+$/);
        }
      }
    }
  });

  it('every GGUF build names an assetsRepo for tokenizer sidecars', () => {
    // The GGUF repos ship no tokenizer files; without the official sidecars
    // the native runtime extracts the embedded tokenizer and tool calling
    // silently breaks (see the assetsRepo field comment).
    for (const entry of visibleCatalog(BIG_MAC, 'darwin')) {
      for (const build of entry.builds) {
        if (build.hfRepo.endsWith('-GGUF')) expect(build.assetsRepo, `${entry.label} ${build.id}`).toBeDefined();
      }
    }
  });

  it('a build id is the tag discovery reads from its weight file', () => {
    // The weight file of each build, in the folder it installs to, through the
    // engine's own name parser.
    const weights: ReadonlyArray<readonly [CatalogBuild, string, string | undefined]> = [
      [buildOf('Qwen4-35B-A3B', 'UD-Q6_K'), 'Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf', 'UD-Q6_K'],
      [buildOf('Qwen4-35B-A3B', 'UD-Q4_K_XL'), 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', 'UD-Q4_K_XL'],
      [buildOf('Inkling-2-Mini', 'UD-Q4_K_XL'), 'Inkling-2-Mini-UD-Q4_K_XL.gguf', undefined],
      [buildOf('Inkling-2-Mini', 'UD-Q4_K_M'), 'Inkling-2-Mini-UD-Q4_K_M.gguf', undefined],
      [buildOf('Qwen3.8-27B', 'UD-Q4_K_XL'), 'Qwen3.8-27B-UD-Q4_K_XL.gguf', undefined],
      [buildOf('Qwen3.8-27B', 'UD-Q4_K_M'), 'Qwen3.8-27B-UD-Q4_K_M.gguf', undefined],
      [buildOf('Muse-Glimmer-1.5-30B', 'UD-Q4_K_XL'), 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf', undefined],
      [buildOf('Qwen3.8-Flash-Next', 'UD-Q4_K_XL'), 'Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf', 'UD-Q4_K_XL'],
      [buildOf('Hy4-flash', 'Q4_K_M'), 'Hy4-flash-Q4_K_M-00001-of-00002.gguf', undefined],
      [buildOf('Clairic Flash (9B)', 'UD-Q6_K'), 'Clairic-Flash-UD-Q6_K.gguf', undefined],
      [buildOf('Clairic (27B)', 'UD-Q6_K'), 'Clairic-UD-Q6_K.gguf', undefined],
      [buildOf('CLEF Flash (9B)', 'Q8_0'), 'Clef-Flash-Q8_0.gguf', undefined],
      [buildOf('CLEF Flash (9B)', 'Q4_K_M'), 'Clef-Flash-Q4_K_M.gguf', undefined],
      [buildOf('CLEF (27B)', 'Q8_0'), 'Clef-Q8_0.gguf', undefined],
      [buildOf('CLEF (27B)', 'Q4_K_M'), 'Clef-Q4_K_M.gguf', undefined],
      [buildOf('Clef-2 (35B-A3B)', 'UD-Q6_K'), 'Clef-2-UD-Q6_K-00001-of-00002.gguf', 'UD-Q6_K'],
    ];
    for (const [build, file, variantFolder] of weights) {
      const folder = catalogBuildSlug(build, 'darwin');
      const names = ggufNames(file, folder, variantFolder);
      expect(ggufVariant(names.stem, folder, variantFolder, names.id).variant, file).toBe(build.id);
    }
  });
});

describe('the files each build installs', () => {
  it('selects the real files of every published build, and its size is their byte sum', () => {
    const expected: ReadonlyArray<readonly [string, string, readonly string[], number]> = [
      ['Qwen3.8-27B', 'UD-Q4_K_XL', ['Qwen3.8-27B-UD-Q4_K_XL.gguf', 'config.json', 'mmproj-BF16.gguf'], 18_590_557_456],
      ['Qwen3.8-27B', 'UD-Q4_K_M', ['Qwen3.8-27B-UD-Q4_K_M.gguf', 'config.json', 'mmproj-BF16.gguf'], 17_495_409_936],
      [
        'Muse-Glimmer-1.5-30B',
        'UD-Q4_K_XL',
        ['Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf', 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf'],
        17_570_264_480,
      ],
      [
        'Muse-Glimmer-1.5-30B',
        'NVFP4',
        [
          'chat_template.jinja',
          'config.json',
          'generation_config.json',
          'hf_quant_config.json',
          'model-00001-of-00005.safetensors',
          'model-00002-of-00005.safetensors',
          'model-00003-of-00005.safetensors',
          'model-00004-of-00005.safetensors',
          'model-00005-of-00005.safetensors',
          'model.safetensors.index.json',
          'processor_config.json',
          'qat_quantization_spec.json',
          'tokenizer.json',
          'tokenizer_config.json',
        ],
        17_430_112_590,
      ],
      [
        'Inkling-2-Mini',
        'UD-Q4_K_XL',
        ['Inkling-2-Mini-UD-Q4_K_XL.gguf', 'dspark-Inkling-2-Mini-Q8_0.gguf', 'mmproj-BF16.gguf'],
        18_673_843_776,
      ],
      [
        'Inkling-2-Mini',
        'UD-Q4_K_M',
        ['Inkling-2-Mini-UD-Q4_K_M.gguf', 'dspark-Inkling-2-Mini-Q8_0.gguf', 'mmproj-BF16.gguf'],
        17_654_627_648,
      ],
      [
        'Inkling-2-Mini',
        'Original',
        [
          'chat_template.jinja',
          'config.json',
          'generation_config.json',
          'hf_quant_config.json',
          'model-00001-of-00001.safetensors',
          'model.safetensors.index.json',
          'mtp.safetensors',
          'processor_config.json',
          'special_tokens_map.json',
          'tokenizer.json',
          'tokenizer_config.json',
        ],
        20_188_200_399,
      ],
      [
        'Qwen4-35B-A3B',
        'UD-Q6_K',
        [
          'UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf',
          'UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf',
          'mmproj-BF16.gguf',
        ],
        51_850_291_744,
      ],
      [
        'Qwen4-35B-A3B',
        'UD-Q4_K_XL',
        [
          'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf',
          'engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file',
          'mmproj-BF16.gguf',
        ],
        47_759_862_304,
      ],
      [
        'Qwen4-35B-A3B',
        'NVFP4-MXFP8',
        [
          'config.json',
          'configuration.json',
          'generation_config.json',
          'hf_quant_config.json',
          'model-00001-of-00011.safetensors',
          'model-00002-of-00011.safetensors',
          'model-00003-of-00011.safetensors',
          'model-00004-of-00011.safetensors',
          'model-00005-of-00011.safetensors',
          'model-00006-of-00011.safetensors',
          'model-00007-of-00011.safetensors',
          'model-00008-of-00011.safetensors',
          'model-00009-of-00011.safetensors',
          'model-00010-of-00011.safetensors',
          'model-00011-of-00011.safetensors',
          'model.safetensors.index.json',
          'preprocessor_config.json',
          'processor_config.json',
          'tokenizer-compat/chat_template.jinja',
          'tokenizer-compat/tokenizer.json',
          'tokenizer-compat/tokenizer_config.json',
          'tokenizer-compat/vocab.json',
          'tokenizer_config.json',
          'video_preprocessor_config.json',
        ],
        45_058_797_558,
      ],
      [
        'Qwen3.8-Flash-Next',
        'UD-Q4_K_XL',
        [
          'UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf',
          'UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf',
          'UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf',
          'UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf',
          'mmproj-BF16.gguf',
        ],
        112_242_197_722,
      ],
      [
        'Hy4-flash',
        'Q4_K_M',
        ['Hy4-flash-Q4_K_M-00001-of-00002.gguf', 'Hy4-flash-Q4_K_M-00002-of-00002.gguf', 'mmproj-Hy4-flash-bf16.gguf'],
        169_391_531_072,
      ],
      ['Hy4-flash', 'SPARK-4Bit', ['Hy4-flash-SPARK-4Bit.gguf', 'mmproj-Hy4-flash-bf16.gguf'], 163_554_174_688],
      [
        'Hy4-flash',
        'SPARK-4Bit-Fast',
        ['Hy4-flash-SPARK-4Bit-Fast.gguf', 'mmproj-Hy4-flash-bf16.gguf'],
        160_655_951_584,
      ],
      [
        'Clairic Flash (9B)',
        'UD-Q6_K',
        [
          'Clairic-Flash-UD-Q6_K.gguf',
          'clair_head.safetensors',
          'clair_head_config.json',
          'mmproj-BF16.gguf',
          'preprocessor_config.json',
        ],
        10_170_630_185,
      ],
      [
        'Clairic (27B)',
        'UD-Q6_K',
        [
          'Clairic-UD-Q6_K.gguf',
          'clair_head.safetensors',
          'clair_head_config.json',
          'mmproj-BF16.gguf',
          'preprocessor_config.json',
        ],
        23_201_994_833,
      ],
      ['CLEF Flash (9B)', 'Q8_0', ['Clef-Flash-Q8_0.gguf'], 9_657_260_288],
      ['CLEF Flash (9B)', 'Q4_K_M', ['Clef-Flash-Q4_K_M.gguf'], 6_732_781_824],
      ['CLEF (27B)', 'Q8_0', ['Clef-Q8_0.gguf'], 28_732_215_456],
      ['CLEF (27B)', 'Q4_K_M', ['Clef-Q4_K_M.gguf'], 19_540_136_096],
      [
        'Clef-2 (35B-A3B)',
        'UD-Q6_K',
        [
          'UD-Q6_K/Clef-2-UD-Q6_K-00001-of-00002.gguf',
          'UD-Q6_K/Clef-2-UD-Q6_K-00002-of-00002.gguf',
          'config.json',
          'joint_head.safetensors',
          'joint_head_config.json',
          'mmproj-BF16.gguf',
          'preprocessor_config.json',
          'processor_config.json',
          'tiktoken.model',
          'tokenizer_config.json',
          'video_preprocessor_config.json',
        ],
        51_147_379_894,
      ],
      [
        'Clef-2 (35B-A3B)',
        'NVFP4-MXFP8',
        [
          'config.json',
          'generation_config.json',
          'joint_head.safetensors',
          'joint_head_config.json',
          ...Array.from({ length: 33 }, (_, i) => `model-${String(i + 1).padStart(5, '0')}-of-00033.safetensors`),
          'model.safetensors.index.json',
          'preprocessor_config.json',
          'processor_config.json',
          'tiktoken.model',
          'tokenizer_config.json',
          'video_preprocessor_config.json',
        ],
        45_253_856_022,
      ],
    ];
    const covered = new Set<CatalogBuild>();
    for (const [label, id, files, bytes] of expected) {
      const build = buildOf(label, id);
      covered.add(build);
      const listing = REPO_FILES.get(build.hfRepo)!;
      const selected = selectedFiles(build, listing);
      expect(selected, `${label} ${id}`).toEqual(files);
      expect(bytesOf(listing, selected), `${label} ${id}`).toBe(bytes);
      expect(Math.round(bytes / 1e8) / 10, `${label} ${id}`).toBe(build.sizeGb);
    }
    // Every chat build and every CLEF build of the catalog across darwin/win32/linux is checked here.
    const hostCases: Array<readonly [NodeJS.Platform, CatalogGpuInfo | undefined]> = [
      ['darwin', undefined],
      ['win32', WIN_SPARK_GPU],
      ['linux', LINUX_SPARK_GPU],
    ];
    for (const [platform, gpu] of hostCases) {
      for (const entry of [
        ...visibleCatalog(BIG_MAC, platform, gpu),
        ...visibleSystemOneCatalog(BIG_MAC, platform, gpu),
      ]) {
        if (entry.label.startsWith('Clairic')) continue;
        for (const build of entry.builds)
          expect(covered.has(build), `${platform} ${entry.label} ${build.id}`).toBe(true);
      }
    }
  });

  it('a CLEF glob is the exact file name: a wildcard on the quant also takes the mmproj', () => {
    const wildcard: CatalogBuild = { ...buildOf('CLEF Flash (9B)', 'Q8_0'), globs: ['*Q8_0*'] };
    expect(selectedFiles(wildcard, CLEF_FLASH_REPO_FILES)).toEqual([
      'Clef-Flash-Q8_0.gguf',
      'mmproj-Clef-Flash-Q8_0.gguf',
    ]);
    // A base config.json beside the GGUF makes discovery drop it: no CLEF build takes a sidecar repo.
    const clef = MODEL_CATALOG.filter((item) => item.ggufFamily === 'clef');
    expect(clef.map((entry) => entry.label)).toEqual(['CLEF Flash (9B)', 'CLEF (27B)']);
    for (const entry of clef) {
      expect(entry.minMemoryGb, entry.label).toBeUndefined();
      for (const build of entry.builds) expect(build.assetsRepo, `${entry.label} ${build.id}`).toBeUndefined();
    }
  });

  it('the Qwen UD-Q4_K_M glob takes one weight and not the XL file', () => {
    const selected = selectedFiles(buildOf('Qwen3.8-27B', 'UD-Q4_K_M'), QWEN_REPO_FILES);
    expect(selected.filter((path) => path.endsWith('.gguf') && !isGgufCompanionName(path))).toEqual([
      'Qwen3.8-27B-UD-Q4_K_M.gguf',
    ]);
    expect(selected).not.toContain('Qwen3.8-27B-UD-Q4_K_XL.gguf');
  });

  it('the Qwen4-35B-A3B UD-Q6_K glob selects only UD-Q6_K shards and excludes UD-Q6_K_XL', () => {
    const selected = selectedFiles(buildOf('Qwen4-35B-A3B', 'UD-Q6_K'), QWEN4_35B_REPO_FILES);
    expect(selected).toEqual([
      'UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf',
      'UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf',
      'mmproj-BF16.gguf',
    ]);
    expect(selected.some((path) => path.includes('UD-Q6_K_XL'))).toBe(false);
  });

  it('Clef-2 UD-Q6_K glob selects only its two shards and sidecars, excluding UD-Q4_K_XL and repo docs', () => {
    const q6 = selectedFiles(buildOf('Clef-2 (35B-A3B)', 'UD-Q6_K'), CLEF2_GGUF_REPO_FILES);
    expect(q6.some((path) => path.includes('UD-Q4_K_XL'))).toBe(false);
    expect(q6).toContain('mmproj-BF16.gguf');
    expect(q6).toContain('joint_head.safetensors');
    expect(q6).toContain('tiktoken.model');
    expect(q6).not.toContain('README.md');
    expect(q6).not.toContain('LICENSE');
    expect(q6).not.toContain('generation_config.json');
  });

  it('the Inkling UD-Q4_K_M glob leaves Mainline_Support alone', () => {
    // `*UD-Q4_K_M*` would also take `Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file`,
    // 16.6 GB more of the same tensors.
    const selected = selectedFiles(buildOf('Inkling-2-Mini', 'UD-Q4_K_M'), INKLING_REPO_FILES);
    expect(selected).toHaveLength(3);
    expect(selected).not.toContain('Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file');
    expect(selected).not.toContain('Inkling-2-Mini-UD-Q4_K_XL.gguf');
  });

  it('a GGUF build takes the one projector its loader pairs, and a build whose loader takes none takes none', () => {
    const projectorFamilies: string[] = [];
    const folderNames = (listing: RepoFiles, folder: string): string[] =>
      listing
        .map(([path]) => path)
        .filter((path) => path.startsWith(folder) && !path.slice(folder.length).includes('/'))
        .map((path) => path.slice(folder.length));
    for (const { entry, build } of ALL_BUILDS) {
      const listing = REPO_FILES.get(build.hfRepo);
      if (listing === undefined || entry.ggufFamily === undefined || build.globs === undefined) continue;
      const architecture = familyDataFor(entry.ggufFamily)?.ggufArchitectures?.[0];
      expect(architecture, entry.label).toBeDefined();
      const selected = selectedFiles(build, listing);
      const weight = selected.find((path) => path.endsWith('.gguf') && !isGgufCompanionName(path.split('/').pop()!))!;
      const folder = weight.includes('/') ? weight.slice(0, weight.lastIndexOf('/') + 1) : '';
      let pickedFolder = folder;
      let picked = pickGgufProjector(architecture!, weight.slice(folder.length), folderNames(listing, folder))?.name;
      if (picked === undefined && folder !== '' && ggufProjectorChecksParent(architecture!)) {
        const trimmed = folder.slice(0, -1);
        pickedFolder = trimmed.includes('/') ? trimmed.slice(0, trimmed.lastIndexOf('/') + 1) : '';
        picked = pickGgufProjector(
          architecture!,
          weight.slice(folder.length),
          folderNames(listing, pickedFolder),
        )?.name;
      }
      if (picked !== undefined) projectorFamilies.push(`${entry.label} ${build.id}`);
      const projectors = selected.filter((path) => isGgufProjectorName(path.split('/').pop()!));
      expect(projectors, `${entry.label} ${build.id}`).toEqual(
        picked === undefined ? [] : [`${pickedFolder}${picked}`],
      );
    }
    expect(projectorFamilies).toEqual([
      'Qwen4-35B-A3B UD-Q6_K',
      'Qwen4-35B-A3B UD-Q4_K_XL',
      'Inkling-2-Mini UD-Q4_K_M',
      'Inkling-2-Mini UD-Q4_K_XL',
      'Qwen3.8-27B UD-Q4_K_XL',
      'Qwen3.8-27B UD-Q4_K_M',
      'Qwen3.8-Flash-Next UD-Q4_K_XL',
      'Hy4-flash Q4_K_M',
      'Hy4-flash SPARK-4Bit',
      'Hy4-flash SPARK-4Bit-Fast',
    ]);
  });

  it('Inkling Original takes the default filter: no globs, no sidecar repo, and not the tiktoken file', () => {
    const original = buildOf('Inkling-2-Mini', 'Original');
    expect(original.globs).toBeUndefined();
    expect(original.assetsRepo).toBeUndefined();
    expect(selectedFiles(original, INKLING_ORIGINAL_REPO_FILES)).not.toContain('tiktoken/tokenizer.model');
  });
});

describe('download targets', () => {
  it('lists every build and draft of the visible entries, hidden entries left out', () => {
    expect(catalogTargets('darwin').map((target) => [target.kind, target.slug, target.repo])).toEqual([
      ['build', 'qwen4-35b-a3b-gguf-ud-q6_k', 'unsloth/Qwen4-35B-A3B-GGUF'],
      ['build', 'qwen4-35b-a3b-gguf', 'unsloth/Qwen4-35B-A3B-GGUF'],
      ['draft', 'qwen4-35b-a3b-dflash2', 'RadixArk/Qwen4-35B-A3B-Dflash2'],
      ['build', 'inkling-2-mini-gguf-ud-q4_k_m', 'unsloth/Inkling-2-Mini-GGUF'],
      ['build', 'inkling-2-mini-gguf', 'unsloth/Inkling-2-Mini-GGUF'],
      ['build', 'inkling-2-mini', 'thinkingmachines/Inkling-2-Mini'],
      ['draft', 'inkling-2-mini-dflash2', 'incoai/Inkling-2-Mini-DFlash2'],
      ['build', 'qwen3.8-27b-gguf', 'unsloth/Qwen3.8-27B-GGUF'],
      ['build', 'qwen3.8-27b-gguf-ud-q4_k_m', 'unsloth/Qwen3.8-27B-GGUF'],
      ['draft', 'qwen3.8-27b-dflash2', 'z-lab/Qwen3.8-27B-DFlash2'],
      ['build', 'muse-glimmer-1.5-30b-gguf', 'unsloth/Muse-Glimmer-1.5-30B-GGUF'],
      ['build', 'qwen3.8-flash-next-gguf', 'unsloth/Qwen3.8-Flash-Next-GGUF'],
      ['build', 'hy4-flash-gguf', 'AngelSlim/Hy4-flash-GGUF'],
      ['draft', 'hy4-flash-dfly2-b6', 'AngelSlim/Hy4-flash-DFly2-B6'],
      ['build', 'clairic-flash-gguf-ud-q6_k', 'Brooooooklyn/Clairic-Flash-GGUF'],
      ['build', 'clairic-gguf-ud-q6_k', 'Brooooooklyn/Clairic-GGUF'],
      ['build', 'clef-flash-gguf', 'ggml-org/Clef-Flash-GGUF'],
      ['build', 'clef-flash-gguf-q4_k_m', 'ggml-org/Clef-Flash-GGUF'],
      ['build', 'clef-gguf', 'ggml-org/Clef-GGUF'],
      ['build', 'clef-gguf-q4_k_m', 'ggml-org/Clef-GGUF'],
      ['build', 'clef-2-gguf-ud-q6_k', 'Brooooooklyn/Clef-2-GGUF'],
    ]);
    for (const entry of MODEL_CATALOG.filter((item) => item.hidden)) {
      for (const build of entry.builds)
        expect(catalogTargetForSlug(catalogBuildSlug(build)), entry.label).toBeUndefined();
    }
  });

  it("carries a build's globs and sidecar source", () => {
    const target = catalogTargetForSlug('qwen3.8-27b-gguf-ud-q4_k_m', 'darwin');
    expect(target?.kind).toBe('build');
    if (target?.kind !== 'build') return;
    expect(target.build).toBe(buildOf('Qwen3.8-27B', 'UD-Q4_K_M'));
    expect(target.globs).toEqual(['*UD-Q4_K_M*', 'config.json', 'mmproj-BF16.gguf']);
    const original = catalogTargetForSlug('inkling-2-mini', 'darwin');
    expect(target.assetsRepo).toBe('Qwen/Qwen3.8-27B');
    expect(original?.kind === 'build' && original.globs === undefined && original.assetsRepo === undefined).toBe(true);
    expect(catalogTargetForSlug('someone-not-in-catalog')).toBeUndefined();
  });
});

describe('the files of the picture models', () => {
  const parts = catalogPartTargets('darwin');

  it('pins each part: its folder, repository, files, assetsRepo, size, tasks and optional flag', () => {
    expect(
      parts.map(({ kind, slug, repo, part }) => [
        kind,
        slug,
        repo,
        part.files,
        part.assetsRepo,
        part.sizeBytes,
        part.tasks,
        part.optional,
      ]),
    ).toEqual([
      [
        'part',
        'qwen-image-2.1-gguf',
        'unsloth/Qwen-Image-2.1-GGUF',
        ['qwen-image-2.1-Q8_0.gguf'],
        undefined,
        7_640_860_384,
        ['create', 'edit'],
        undefined,
      ],
      [
        'part',
        'qwen3-vl-8b-instruct-gguf',
        'unsloth/Qwen3-VL-8B-Instruct-GGUF',
        ['Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf', 'mmproj-BF16.gguf'],
        undefined,
        5_148_699_488 + 1_162_569_280,
        ['create', 'edit'],
        undefined,
      ],
      [
        'part',
        'qwen-image-2.1',
        'Qwen/Qwen-Image-2.1',
        [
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
        undefined,
        1_350_989_512,
        ['create', 'edit'],
        undefined,
      ],
      [
        'part',
        'qwen-image-2.1-pe-t2i-gguf-q8_0',
        'lightx2v/Qwen-Image-2.1-PE-T2I-GGUF-Q8_0',
        ['Qwen-Image-2.1-PE-T2I-Q8_0.gguf', 'system_prompt.txt'],
        'Qwen/Qwen-Image-2.1-PE-T2I',
        9_527_501_536,
        ['create'],
        true,
      ],
      [
        'part',
        'qwen-image-2.1-pe-i2i-gguf-q8_0',
        'lightx2v/Qwen-Image-2.1-PE-I2I-GGUF-Q8_0',
        ['Qwen-Image-2.1-PE-I2I-Q8_0.gguf', 'mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf', 'system_prompt.txt'],
        'Qwen/Qwen-Image-2.1-PE-I2I',
        9_527_501_536 + 921_704_608,
        ['edit'],
        true,
      ],
    ]);
    const shared = parts.find((target) => target.slug === 'qwen-image-2.1')!.part.sizeBytes;
    // The RGBA VAE and the small config/processor files, and nothing near the full transformer/encoder weights.
    expect(shared).toBeGreaterThanOrEqual(1_300_000_000);
    expect(shared).toBeLessThan(1_500_000_000);
  });

  it('can be downloaded by folder, only where the models run, and in no folder of a chat model', () => {
    for (const { slug, part } of parts) {
      expect(catalogTargetForSlug(slug, 'darwin')?.kind).toBe('part');
      expect(catalogTargetForSlug(slug, 'linux')?.kind).toBe('part');
      expect(catalogTargetForSlug(slug, 'win32')?.kind).toBe('part');
      expect(catalogTargetForSlug(slug, 'freebsd')).toBeUndefined();

      expect(catalogPartSupportedOnHost(part, 'darwin')).toBe(true);
      expect(catalogPartSupportedOnHost(part, 'linux', LINUX_SPARK_GPU, 128 * GIB)).toBe(true);
      expect(catalogPartSupportedOnHost(part, 'win32', WIN_SPARK_GPU, 128 * GIB)).toBe(true);
      expect(catalogPartSupportedOnHost(part, 'linux', DISCRETE_24G_GPU, 64 * GIB)).toBe(true);
      expect(catalogPartSupportedOnHost(part, 'win32', { backend: 'cuda', totalMemoryBytes: 16 * GIB })).toBe(true);
      expect(catalogPartSupportedOnHost(part, 'win32', { backend: 'cuda', totalMemoryBytes: 16 * GIB - 1 })).toBe(
        false,
      );
      expect(catalogPartSupportedOnHost(part, 'linux', CPU_ONLY_128G, 128 * GIB)).toBe(false);
      expect(catalogPartSupportedOnHost(part, 'win32', undefined, 128 * GIB)).toBe(false);
      expect(catalogPartSupportedOnHost(part, 'freebsd', LINUX_SPARK_GPU, 128 * GIB)).toBe(false);
    }
    expect(catalogPartTargets('freebsd')).toEqual([]);
    expect(catalogPartTargets('linux', CPU_ONLY_128G)).toEqual([]);
    expect(catalogPartTargets('win32', CPU_ONLY_128G)).toEqual([]);
    expect(catalogPartTargets('linux', { backend: 'cuda', totalMemoryBytes: 12 * GIB })).toEqual([]);
    expect(catalogPartTargets('linux', LINUX_SPARK_GPU).map((target) => target.slug)).toEqual(
      parts.map((target) => target.slug),
    );
    expect(catalogPartTargets('win32', DISCRETE_24G_GPU).map((target) => target.slug)).toEqual(
      parts.map((target) => target.slug),
    );
    const slugs = new Set(parts.map((target) => target.slug));
    expect(slugs.size).toBe(parts.length);
    for (const platform of ['darwin', 'win32', 'linux'] as const) {
      expect(
        catalogTargets(platform).filter((target) => slugs.has(target.slug)),
        platform,
      ).toEqual([]);
    }
  });

  it('are in no list of models and in no update check', () => {
    const repos = new Set(parts.map((target) => target.repo));
    const offered = [
      ...MODEL_CATALOG,
      ...visibleCatalog(BIG_MAC, 'darwin'),
      ...visibleSystemOneCatalog(BIG_MAC, 'darwin'),
    ];
    expect(offered.flatMap((entry) => entry.builds).filter((build) => repos.has(build.hfRepo))).toEqual([]);
    expect(catalogUpdateRepos('darwin').filter((repo) => repos.has(repo))).toEqual([]);
  });
});

describe('catalogUpdateRepos — update discovery covers the sidecar sources', () => {
  it('lists each target repo and each build assetsRepo once, and no hidden repo', () => {
    const updates = catalogUpdateRepos('darwin');
    expect(new Set(updates).size).toBe(updates.length);
    for (const target of catalogTargets('darwin')) expect(updates).toContain(target.repo);
    // The assets sources are the point: a sidecar-only upstream change moves
    // nothing in the primary repo, so without these it raises no badge and the
    // repair job is unreachable.
    for (const entry of visibleCatalog(BIG_MAC, 'darwin')) {
      for (const build of entry.builds) {
        if (build.assetsRepo !== undefined) expect(updates).toContain(build.assetsRepo);
      }
    }
    // Hidden entries stay out (their repos 401).
    for (const entry of MODEL_CATALOG.filter((item) => item.hidden)) {
      for (const build of entry.builds) expect(updates).not.toContain(build.hfRepo);
    }
  });

  it('routes Hy4-flash and Qwen4-35B-A3B platform builds cleanly across darwin, win32, and linux', () => {
    expect(catalogTargetForSlug('hy4-flash-gguf', 'darwin')?.repo).toBe('AngelSlim/Hy4-flash-GGUF');
    expect(catalogTargetForSlug('hy4-flash-gguf-spark-4bit', 'darwin')).toBeUndefined();
    expect(catalogTargetForSlug('hy4-flash-gguf-spark-4bit-fast', 'darwin')).toBeUndefined();
    expect(catalogTargetForSlug('hy4-flash-dfly2-b6', 'darwin')?.repo).toBe('AngelSlim/Hy4-flash-DFly2-B6');
    expect(catalogTargetForSlug('qwen4-35b-a3b-gguf-ud-q6_k', 'darwin')?.repo).toBe('unsloth/Qwen4-35B-A3B-GGUF');
    expect(catalogTargetForSlug('qwen4-35b-a3b-gguf', 'darwin')?.repo).toBe('unsloth/Qwen4-35B-A3B-GGUF');
    expect(catalogTargetForSlug('qwen4-35b-a3b-nvfp4-mxfp8', 'darwin')).toBeUndefined();
    expect(catalogTargetForSlug('qwen4-35b-a3b-dflash2', 'darwin')?.repo).toBe('RadixArk/Qwen4-35B-A3B-Dflash2');
    expect(catalogTargetForSlug('muse-glimmer-1.5-30b-gguf', 'darwin')?.repo).toBe('unsloth/Muse-Glimmer-1.5-30B-GGUF');
    expect(catalogTargetForSlug('muse-glimmer-1.5-30b-nvfp4', 'darwin')).toBeUndefined();
    expect(catalogTargetForSlug('muse-glimmer-1.5-30b-nvfp4-assistant', 'darwin')).toBeUndefined();
    expect(catalogUpdateRepos('darwin')).toContain('AngelSlim/Hy4-flash-DFly2-B6');
    expect(catalogUpdateRepos('darwin')).toContain('unsloth/Qwen4-35B-A3B-GGUF');
    expect(catalogUpdateRepos('darwin')).toContain('Qwen/Qwen4-35B-A3B');
    expect(catalogUpdateRepos('darwin')).not.toContain('Brooooooklyn/Qwen4-35B-A3B-NVFP4-MXFP8');
    expect(catalogUpdateRepos('darwin')).toContain('RadixArk/Qwen4-35B-A3B-Dflash2');
    expect(catalogUpdateRepos('darwin')).toContain('unsloth/Muse-Glimmer-1.5-30B-GGUF');
    expect(catalogUpdateRepos('darwin')).toContain('meta-models/Muse-Glimmer-1.5-30B');
    expect(catalogUpdateRepos('darwin')).not.toContain('meta-models/Muse-Glimmer-1.5-30B-NVFP4');
    expect(catalogUpdateRepos('darwin')).not.toContain('meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant');
    for (const platform of ['win32', 'linux'] as const) {
      const slugs = catalogTargets(platform).map((t) => t.slug);
      expect(slugs, platform).toContain('qwen4-35b-a3b-gguf-ud-q6_k');
      expect(slugs, platform).toContain('qwen4-35b-a3b-gguf');
      expect(slugs, platform).toContain('qwen4-35b-a3b-nvfp4-mxfp8');
      expect(slugs, platform).toContain('qwen4-35b-a3b-dflash2');
      expect(slugs, platform).toContain('muse-glimmer-1.5-30b-gguf');
      expect(slugs, platform).toContain('muse-glimmer-1.5-30b-nvfp4');
      expect(slugs, platform).toContain('muse-glimmer-1.5-30b-nvfp4-assistant');
      expect(slugs, platform).not.toContain('hy4-flash-gguf');
      expect(slugs, platform).toContain('hy4-flash-dfly2-b6');
      expect(slugs, platform).toContain('hy4-flash-gguf-spark-4bit');
      expect(slugs, platform).toContain('hy4-flash-gguf-spark-4bit-fast');
      expect(catalogTargetForSlug('qwen4-35b-a3b-gguf-ud-q6_k', platform)?.repo).toBe('unsloth/Qwen4-35B-A3B-GGUF');
      expect(catalogTargetForSlug('qwen4-35b-a3b-gguf', platform)?.repo).toBe('unsloth/Qwen4-35B-A3B-GGUF');
      expect(catalogTargetForSlug('qwen4-35b-a3b-nvfp4-mxfp8', platform)?.repo).toBe(
        'Brooooooklyn/Qwen4-35B-A3B-NVFP4-MXFP8',
      );
      expect(catalogTargetForSlug('qwen4-35b-a3b-dflash2', platform)?.repo).toBe('RadixArk/Qwen4-35B-A3B-Dflash2');
      expect(catalogTargetForSlug('muse-glimmer-1.5-30b-gguf', platform)?.repo).toBe(
        'unsloth/Muse-Glimmer-1.5-30B-GGUF',
      );
      expect(catalogTargetForSlug('muse-glimmer-1.5-30b-nvfp4', platform)?.repo).toBe(
        'meta-models/Muse-Glimmer-1.5-30B-NVFP4',
      );
      expect(catalogTargetForSlug('muse-glimmer-1.5-30b-nvfp4-assistant', platform)?.repo).toBe(
        'meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant',
      );
      expect(catalogTargetForSlug('hy4-flash-gguf', platform)).toBeUndefined();
      expect(catalogTargetForSlug('hy4-flash-dfly2-b6', platform)?.repo).toBe('AngelSlim/Hy4-flash-DFly2-B6');
      expect(catalogTargetForSlug('hy4-flash-gguf-spark-4bit', platform)?.repo).toBe('AngelSlim/Hy4-flash-GGUF');
      expect(catalogTargetForSlug('hy4-flash-gguf-spark-4bit-fast', platform)?.repo).toBe('AngelSlim/Hy4-flash-GGUF');
      const updates = catalogUpdateRepos(platform);
      expect(updates).toContain('unsloth/Qwen4-35B-A3B-GGUF');
      expect(updates).toContain('Qwen/Qwen4-35B-A3B');
      expect(updates).toContain('Brooooooklyn/Qwen4-35B-A3B-NVFP4-MXFP8');
      expect(updates).toContain('RadixArk/Qwen4-35B-A3B-Dflash2');
      expect(updates).toContain('unsloth/Muse-Glimmer-1.5-30B-GGUF');
      expect(updates).toContain('meta-models/Muse-Glimmer-1.5-30B');
      expect(updates).toContain('meta-models/Muse-Glimmer-1.5-30B-NVFP4');
      expect(updates).toContain('meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant');
      expect(updates).toContain('AngelSlim/Hy4-flash-GGUF');
      expect(updates).toContain('AngelSlim/Hy4-flash-DFly2-B6');
      expect(updates).toContain('tencent/Hy4-flash');
      expect(updates).toContain('unsloth/Qwen3.8-27B-GGUF');
      expect(updates).toContain('unsloth/Qwen3.8-Flash-Next-GGUF');
    }
    expect(catalogTargetForSlug('qwen4-35b-a3b-gguf', 'freebsd')?.repo).toBe('unsloth/Qwen4-35B-A3B-GGUF');
    expect(catalogTargetForSlug('qwen4-35b-a3b-nvfp4-mxfp8', 'freebsd')).toBeUndefined();
    expect(catalogTargetForSlug('qwen4-35b-a3b-dflash2', 'freebsd')?.repo).toBe('RadixArk/Qwen4-35B-A3B-Dflash2');
    expect(catalogTargetForSlug('hy4-flash-gguf', 'freebsd')).toBeUndefined();
    expect(catalogTargetForSlug('hy4-flash-dfly2-b6', 'freebsd')).toBeUndefined();
    expect(catalogTargetForSlug('hy4-flash-gguf-spark-4bit', 'freebsd')).toBeUndefined();
  });
});

describe('MODEL_CATALOG', () => {
  it('has exactly one default entry', () => {
    const defaults = MODEL_CATALOG.filter((entry) => entry.isDefault);
    expect(defaults).toHaveLength(1);
    expect(defaults[0]!.label).toBe('Qwen4-35B-A3B');
    expect(MODEL_CATALOG[0]!.label).toBe('Qwen4-35B-A3B');
    expect(MODEL_CATALOG[1]!.label).toBe('Inkling-2-Mini');
  });

  it('pins the memory floor of Muse-Glimmer-1.5-30B (24 GiB), Qwen4-35B-A3B / Clef-2 (32 GiB; UD-Q6_K 64 GiB), and Qwen3.8-Flash-Next / Hy4-flash (96 GiB)', () => {
    const expectedFloors: Readonly<Record<string, number>> = {
      'Muse-Glimmer-1.5-30B': 24,
      'Qwen4-35B-A3B': 32,
      'Qwen3.8-Flash-Next': 96,
      'Hy4-flash': 96,
      'Clef-2 (35B-A3B)': 32,
    };
    for (const entry of MODEL_CATALOG) {
      expect(entry.minMemoryGb, entry.label).toBe(expectedFloors[entry.label]);
    }
    for (const { entry, build } of ALL_BUILDS) {
      const isQ6 = (entry.label === 'Qwen4-35B-A3B' || entry.label === 'Clef-2 (35B-A3B)') && build.id === 'UD-Q6_K';
      expect(build.minMemoryGb, `${entry.label} ${build.id}`).toBe(isQ6 ? 64 : undefined);
    }
    // Hy4-flash's load admission accepts 39 GiB; the catalog floor must never sit below it.
    expect(MODEL_CATALOG.find((entry) => entry.label === 'Hy4-flash')!.minMemoryGb).toBeGreaterThanOrEqual(39);
  });

  it('Qwen3.8-27B, Inkling-2-Mini, Qwen4-35B-A3B, Muse-Glimmer-1.5-30B, and Hy4-flash carry auto-installed speculative companions', () => {
    const qwen = MODEL_CATALOG.find((entry) => entry.label === 'Qwen3.8-27B');
    expect(qwen?.draft).toEqual({
      label: 'DFlash2',
      hfRepo: 'z-lab/Qwen3.8-27B-DFlash2',
      sizeGb: 3.85,
      autoInstall: true,
    });
    const inkling = MODEL_CATALOG.find((entry) => entry.label === 'Inkling-2-Mini');
    expect(inkling?.draft).toEqual({
      label: 'Inkling-2-Mini DFlash2',
      hfRepo: 'incoai/Inkling-2-Mini-DFlash2',
      sizeGb: 1.0,
      autoInstall: true,
    });
    const qwen4 = MODEL_CATALOG.find((entry) => entry.label === 'Qwen4-35B-A3B');
    expect(qwen4?.draft).toEqual({
      label: 'Qwen4-35B-A3B DFlash2',
      hfRepo: 'RadixArk/Qwen4-35B-A3B-Dflash2',
      sizeGb: 0.79,
      autoInstall: true,
    });
    const muse15 = MODEL_CATALOG.find((entry) => entry.label === 'Muse-Glimmer-1.5-30B');
    expect(muse15?.draft).toEqual({
      label: 'Muse-Glimmer-1.5-30B NVFP4 Assistant',
      hfRepo: 'meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant',
      sizeGb: 1.74,
      autoInstall: true,
      platforms: ['win32', 'linux'],
    });
    const hy4 = MODEL_CATALOG.find((entry) => entry.label === 'Hy4-flash');
    expect(hy4?.draft).toEqual({
      label: 'Hy4-flash DFly2-B6',
      hfRepo: 'AngelSlim/Hy4-flash-DFly2-B6',
      sizeGb: 6.24,
      autoInstall: true,
    });
    for (const entry of MODEL_CATALOG) {
      if (
        entry.label === 'Qwen3.8-27B' ||
        entry.label === 'Inkling-2-Mini' ||
        entry.label === 'Qwen4-35B-A3B' ||
        entry.label === 'Muse-Glimmer-1.5-30B' ||
        entry.label === 'Hy4-flash'
      ) {
        continue;
      }
      expect(entry.draft, entry.label).toBeUndefined();
    }
  });

  it('names the GGUF family of an entry only for a family whose GGUF discovery needs no asset files', () => {
    expect(
      MODEL_CATALOG.flatMap((entry) => (entry.ggufFamily === undefined ? [] : [[entry.label, entry.ggufFamily]])),
    ).toEqual([
      ['Qwen4-35B-A3B', 'qwen4_exp'],
      ['Inkling-2-Mini', 'inkling2'],
      ['Qwen3.8-27B', 'qwen3_5'],
      ['Qwen3.8-Flash-Next', 'qwen4_exp'],
      ['Hy4-flash', 'hy_v4_flash'],
      ['CLEF Flash (9B)', 'clef'],
      ['CLEF (27B)', 'clef'],
    ]);
    for (const entry of MODEL_CATALOG) {
      if (entry.ggufFamily === undefined) continue;
      const discovery = familyDataFor(entry.ggufFamily)?.ggufDiscovery;
      expect(discovery, entry.label).toBeDefined();
      expect(discovery?.requiresAssets, entry.label).toBeUndefined();
      expect(
        entry.builds.some((build) => build.hfRepo.endsWith('-GGUF')),
        entry.label,
      ).toBe(true);
    }
  });

  it('labels are unique', () => {
    const labels = MODEL_CATALOG.map((entry) => entry.label);
    expect(new Set(labels).size).toBe(labels.length);
  });

  it('every size is positive and every description and source is non-empty', () => {
    for (const { entry, build } of ALL_BUILDS) {
      expect(build.sizeGb, entry.label).toBeGreaterThan(0);
      expect(build.source.trim().length, entry.label).toBeGreaterThan(0);
      expect(entry.description.trim().length, entry.label).toBeGreaterThan(0);
    }
  });
});

describe('visibleCatalog', () => {
  it('offers Qwen4-35B-A3B on darwin (>=32 GiB) and win32/linux (>=32 GiB RAM + >=32 GiB CUDA), and Qwen3.8-Flash-Next / Hy4-flash from 96 GiB on darwin', () => {
    const qwen4 = MODEL_CATALOG.find((entry) => entry.label === 'Qwen4-35B-A3B')!;
    expect(qwen4.platforms).toBeUndefined();
    expect(
      qwen4.builds.map((build) => [
        build.id,
        build.platforms,
        build.minMemoryGb,
        build.minGpuMemoryGb,
        build.preferOnUnifiedCuda,
      ]),
    ).toEqual([
      ['UD-Q6_K', undefined, 64, 32, undefined],
      ['UD-Q4_K_XL', undefined, undefined, 32, undefined],
      ['NVFP4-MXFP8', ['win32', 'linux'], undefined, 32, true],
    ]);
    expect(qwen4.draft?.platforms).toBeUndefined();
    expect(catalogSupportedOnPlatform(qwen4, 'darwin')).toBe(true);
    expect(catalogSupportedOnPlatform(qwen4, 'linux')).toBe(true);
    expect(catalogSupportedOnPlatform(qwen4, 'win32')).toBe(true);

    const labelsOf = (entries: readonly { label: string }[]) => entries.map((e) => e.label);
    expect(labelsOf(visibleCatalog(24 * GIB, 'darwin'))).not.toContain('Qwen4-35B-A3B');
    expect(labelsOf(visibleCatalog(32 * GIB - 1, 'darwin'))).not.toContain('Qwen4-35B-A3B');
    expect(labelsOf(visibleCatalog(32 * GIB, 'darwin'))).toContain('Qwen4-35B-A3B');
    expect(labelsOf(visibleCatalog(SMALL_MAC, 'darwin'))).toContain('Qwen4-35B-A3B');
    expect(
      visibleCatalog(SMALL_MAC, 'darwin')
        .find((e) => e.label === 'Qwen4-35B-A3B')
        ?.builds.map((b) => b.id),
    ).toEqual(['UD-Q4_K_XL']);
    expect(
      visibleCatalog(64 * GIB, 'darwin')
        .find((e) => e.label === 'Qwen4-35B-A3B')
        ?.builds.map((b) => b.id),
    ).toEqual(['UD-Q6_K', 'UD-Q4_K_XL']);
    for (const [platform, sparkGpu] of [
      ['linux', LINUX_SPARK_GPU],
      ['win32', WIN_SPARK_GPU],
    ] as const) {
      expect(labelsOf(visibleCatalog(24 * GIB, platform, sparkGpu)), platform).not.toContain('Qwen4-35B-A3B');
      expect(
        visibleCatalog(32 * GIB, platform, { backend: 'cuda', totalMemoryBytes: 32 * GIB, isUnifiedMemory: false })
          .find((e) => e.label === 'Qwen4-35B-A3B')
          ?.builds.map((b) => b.id),
        `${platform} exact 32 GiB RAM discrete CUDA`,
      ).toEqual(['UD-Q4_K_XL', 'NVFP4-MXFP8']);
      expect(
        visibleCatalog(64 * GIB, platform, { backend: 'cuda', totalMemoryBytes: 32 * GIB, isUnifiedMemory: false })
          .find((e) => e.label === 'Qwen4-35B-A3B')
          ?.builds.map((b) => b.id),
        `${platform} 64 GiB RAM 32 GiB discrete CUDA`,
      ).toEqual(['UD-Q6_K', 'UD-Q4_K_XL', 'NVFP4-MXFP8']);
      expect(
        visibleCatalog(32 * GIB, platform, { backend: 'cuda', totalMemoryBytes: 32 * GIB, isUnifiedMemory: true })
          .find((e) => e.label === 'Qwen4-35B-A3B')
          ?.builds.map((b) => b.id),
        `${platform} exact 32 GiB RAM unified CUDA`,
      ).toEqual(['NVFP4-MXFP8', 'UD-Q4_K_XL']);
      expect(
        visibleCatalog(64 * GIB, platform, { backend: 'cuda', totalMemoryBytes: 64 * GIB, isUnifiedMemory: true })
          .find((e) => e.label === 'Qwen4-35B-A3B')
          ?.builds.map((b) => b.id),
        `${platform} 64 GiB RAM unified CUDA`,
      ).toEqual(['NVFP4-MXFP8', 'UD-Q6_K', 'UD-Q4_K_XL']);
      expect(
        labelsOf(visibleCatalog(32 * GIB, platform, { backend: 'cuda', totalMemoryBytes: 32 * GIB - 1 })),
        `${platform} 32 GiB - 1 CUDA`,
      ).not.toContain('Qwen4-35B-A3B');
      expect(
        labelsOf(visibleCatalog(BIG_MAC, platform, DISCRETE_24G_GPU)),
        `${platform} 24 GiB discrete CUDA`,
      ).not.toContain('Qwen4-35B-A3B');
      expect(labelsOf(visibleCatalog(BIG_MAC, platform, CPU_ONLY_128G)), `${platform} CPU-only 128 GiB`).not.toContain(
        'Qwen4-35B-A3B',
      );
    }
    for (const label of FLOORED) {
      expect(labelsOf(visibleCatalog(SMALL_MAC, 'darwin')), label).not.toContain(label);
      expect(labelsOf(visibleCatalog(64 * GIB, 'darwin')), label).not.toContain(label);
      expect(labelsOf(visibleCatalog(MAC_96 - 1, 'darwin')), label).not.toContain(label);
      expect(labelsOf(visibleCatalog(MAC_96, 'darwin')), label).toContain(label);
      expect(labelsOf(visibleCatalog(BIG_MAC, 'darwin')), label).toContain(label);
    }
    // Entries without a floor stay on the smallest machine.
    const small = visibleCatalog(SMALL_MAC, 'darwin');
    for (const entry of MODEL_CATALOG.filter(
      (item) => !item.hidden && (item.category ?? 'chat') === 'chat' && item.minMemoryGb === undefined,
    )) {
      expect(small, entry.label).toContain(entry);
    }
  });

  it('recommends one build per model, by the memory of the computer', () => {
    const first = (label: string, mem: number, platform: NodeJS.Platform = 'darwin', gpu?: CatalogGpuInfo) =>
      catalogBuildsForHost(
        MODEL_CATALOG.find((e) => e.label === label)!,
        mem,
        platform,
        gpu,
      )[0]?.id;
    expect(first('Qwen4-35B-A3B', 64 * GIB)).toBe('UD-Q6_K');
    expect(first('Qwen4-35B-A3B', 64 * GIB - 1)).toBe('UD-Q4_K_XL');
    expect(first('Qwen4-35B-A3B', 24 * GIB)).toBeUndefined();
    expect(first('Inkling-2-Mini', 48 * GIB)).toBe('Original');
    expect(first('Inkling-2-Mini', 48 * GIB - 1)).toBe('UD-Q4_K_M');
    expect(first('Muse-Glimmer-1.5-30B', 24 * GIB - 1)).toBeUndefined();
    expect(first('Muse-Glimmer-1.5-30B', 24 * GIB)).toBe('UD-Q4_K_XL');
    for (const mem of [16, 64, 512]) expect(first('Qwen3.8-27B', mem * GIB)).toBe('UD-Q4_K_XL');

    // On a CUDA host the memory of the card decides, not the RAM.
    const card = { backend: 'cuda', totalMemoryBytes: 24 * GIB, isUnifiedMemory: false };
    expect(first('Inkling-2-Mini', 128 * GIB, 'linux', card)).toBe('UD-Q4_K_M');
    expect(first('Muse-Glimmer-1.5-30B', 128 * GIB, 'linux', card)).toBe('UD-Q4_K_XL');
    const spark = { backend: 'cuda', totalMemoryBytes: 119 * GIB, isUnifiedMemory: true };
    expect(first('Inkling-2-Mini', 119 * GIB, 'linux', spark)).toBe('Original');
    expect(first('Qwen4-35B-A3B', 119 * GIB, 'linux', spark)).toBe('NVFP4-MXFP8');
    expect(first('Muse-Glimmer-1.5-30B', 119 * GIB, 'linux', spark)).toBe('NVFP4');
    expect(first('Muse-Glimmer-1.5-30B', 102 * GIB, 'win32', WIN_SPARK_GPU)).toBe('NVFP4');
  });

  it('gates Qwen4-35B-A3B UD-Q6_K at >=64 GiB and promotes Inkling-2-Mini when Qwen4-35B-A3B is not offered', () => {
    for (const mem of [32 * GIB, 48 * GIB, 63 * GIB, 64 * GIB - 1]) {
      const visible = visibleCatalog(mem, 'darwin');
      expect(visible[0]!.label, `${mem}`).toBe('Qwen4-35B-A3B');
      expect(visible[0]!.isDefault, `${mem}`).toBe(true);
      expect(
        visible[0]!.builds.map((b) => b.id),
        `${mem}`,
      ).toEqual(['UD-Q4_K_XL']);
      expect(visible.find((e) => e.label === 'Inkling-2-Mini')?.isDefault, `${mem}`).toBeUndefined();
    }

    for (const mem of [64 * GIB, 128 * GIB]) {
      const visible = visibleCatalog(mem, 'darwin');
      expect(visible[0]!.label, `${mem}`).toBe('Qwen4-35B-A3B');
      expect(visible[0]!.isDefault, `${mem}`).toBe(true);
      expect(
        visible[0]!.builds.map((b) => b.id),
        `${mem}`,
      ).toEqual(['UD-Q6_K', 'UD-Q4_K_XL']);
      expect(visible[0]!.builds[0].note, `${mem}`).toBe('Recommended');
      expect(visible.find((e) => e.label === 'Inkling-2-Mini')?.isDefault, `${mem}`).toBeUndefined();
    }

    // Fallback default promotion whenever Qwen4-35B-A3B is omitted (<32 GiB RAM, <32 GiB CUDA, CPU-only, or unknown GPU).
    const fallbackCases: Array<readonly [string, number, NodeJS.Platform, CatalogGpuInfo | undefined]> = [
      ['darwin 24 GiB', 24 * GIB, 'darwin', undefined],
      ['linux 24 GiB RAM Spark', 24 * GIB, 'linux', LINUX_SPARK_GPU],
      ['win32 24 GiB discrete CUDA', BIG_MAC, 'win32', DISCRETE_24G_GPU],
      ['linux CPU-only 128 GiB', BIG_MAC, 'linux', CPU_ONLY_128G],
      ['win32 missing GPU', BIG_MAC, 'win32', undefined],
      ['freebsd CPU-only 128 GiB', BIG_MAC, 'freebsd', CPU_ONLY_128G],
    ];
    for (const [label, mem, platform, gpu] of fallbackCases) {
      const visible = visibleCatalog(mem, platform, gpu);
      expect(
        visible.map((e) => e.label),
        label,
      ).not.toContain('Qwen4-35B-A3B');
      expect(visible[0]!.label, label).toBe('Inkling-2-Mini');
      expect(visible[0]!.isDefault, label).toBe(true);
      expect(
        visible.filter((e) => e.isDefault === true),
        label,
      ).toHaveLength(1);
    }
    // Promotion never mutates MODEL_CATALOG.
    expect(MODEL_CATALOG.find((e) => e.label === 'Inkling-2-Mini')?.isDefault).toBeUndefined();

    // Direct helper check for build-level minMemoryGb (on both darwin and CUDA hosts).
    const q6Build = buildOf('Qwen4-35B-A3B', 'UD-Q6_K');
    const q4Build = buildOf('Qwen4-35B-A3B', 'UD-Q4_K_XL');
    expect(catalogBuildSupportedOnHost(q6Build, 'darwin', undefined, 32 * GIB)).toBe(false);
    expect(catalogBuildSupportedOnHost(q6Build, 'darwin', undefined, 63 * GIB)).toBe(false);
    expect(catalogBuildSupportedOnHost(q6Build, 'darwin', undefined, 64 * GIB - 1)).toBe(false);
    expect(catalogBuildSupportedOnHost(q6Build, 'darwin', undefined, 64 * GIB)).toBe(true);
    expect(catalogBuildSupportedOnHost(q6Build, 'darwin', undefined, 128 * GIB)).toBe(true);
    expect(catalogBuildSupportedOnHost(q6Build, 'darwin', undefined, undefined)).toBe(true);
    expect(catalogBuildSupportedOnHost(q6Build, 'linux', LINUX_SPARK_GPU, 32 * GIB)).toBe(false);
    expect(catalogBuildSupportedOnHost(q6Build, 'linux', LINUX_SPARK_GPU, 64 * GIB)).toBe(true);
    expect(catalogBuildSupportedOnHost(q6Build, 'linux', LINUX_SPARK_GPU, 128 * GIB)).toBe(true);
    expect(catalogBuildSupportedOnHost(q6Build, 'linux', DISCRETE_24G_GPU, 128 * GIB)).toBe(false);
    expect(catalogBuildSupportedOnHost(q4Build, 'darwin', undefined, 32 * GIB)).toBe(true);
  });

  it('offers Hy4-flash Q4_K_M on darwin and gates SPARK-4Bit / Qwen4-35B-A3B NVFP4 builds on CUDA VRAM on win32 and linux', () => {
    const hy4 = MODEL_CATALOG.find((entry) => entry.label === 'Hy4-flash')!;
    expect(hy4.platforms).toEqual(['darwin', 'win32', 'linux']);
    expect(catalogSupportedOnPlatform(hy4, 'darwin')).toBe(true);
    expect(catalogSupportedOnPlatform(hy4, 'win32')).toBe(true);
    expect(catalogSupportedOnPlatform(hy4, 'linux')).toBe(true);
    expect(catalogSupportedOnPlatform(hy4, 'freebsd')).toBe(false);
    expect(catalogSupportedOnPlatform({}, 'win32')).toBe(true);

    // Only CUDA-gated builds carry a GPU memory floor.
    for (const { entry, build } of ALL_BUILDS) {
      const expectedGpuFloor =
        entry.label === 'Hy4-flash' && build.id.startsWith('SPARK-')
          ? 96
          : entry.label === 'Qwen4-35B-A3B' ||
              (entry.label === 'Clef-2 (35B-A3B)' && build.id === 'NVFP4-MXFP8') ||
              (entry.label === 'Clairic (27B)' && build.id === 'NVFP4-MXFP8')
            ? 32
            : entry.label === 'Muse-Glimmer-1.5-30B'
              ? 24
              : entry.label === 'Clairic Flash (9B)' && build.id === 'NVFP4-MXFP8'
                ? 16
                : undefined;
      expect(build.minGpuMemoryGb, `${entry.label} ${build.id}`).toBe(expectedGpuFloor);
    }

    // macOS Metal: no GPU probe needed; Q4_K_M streams routed experts from SSD.
    const darwinHy4 = visibleCatalog(BIG_MAC, 'darwin').find((e) => e.label === 'Hy4-flash');
    expect(darwinHy4?.builds.map((b) => b.id)).toEqual(['Q4_K_M']);

    // Windows RTX Spark (102 GiB CUDA) and Linux DGX Spark (128 GiB CUDA): offer both SPARK builds and Qwen4 NVFP4.
    const sparkCases: Array<readonly [NodeJS.Platform, CatalogGpuInfo]> = [
      ['win32', WIN_SPARK_GPU],
      ['linux', LINUX_SPARK_GPU],
    ];
    for (const [platform, sparkGpu] of sparkCases) {
      const visible = visibleCatalog(BIG_MAC, platform, sparkGpu);
      expect(
        visible.map((entry) => entry.label),
        platform,
      ).toEqual([
        'Qwen4-35B-A3B',
        'Inkling-2-Mini',
        'Qwen3.8-27B',
        'Muse-Glimmer-1.5-30B',
        'Qwen3.8-Flash-Next',
        'Hy4-flash',
      ]);
      expect(visible[0]!.isDefault, platform).toBe(true);
      const muse15Entry = visible.find((entry) => entry.label === 'Muse-Glimmer-1.5-30B')!;
      expect(
        muse15Entry.builds.map((b) => [b.id, b.hfRepo, b.assetsRepo, b.sizeGb, b.source]),
        `${platform} Spark Muse-Glimmer-1.5-30B`,
      ).toEqual([
        ['NVFP4', 'meta-models/Muse-Glimmer-1.5-30B-NVFP4', undefined, 17.4, 'Meta ModelOpt NVFP4'],
        ['UD-Q4_K_XL', 'unsloth/Muse-Glimmer-1.5-30B-GGUF', 'meta-models/Muse-Glimmer-1.5-30B', 17.6, 'Unsloth GGUF'],
      ]);
      expect(muse15Entry.draft?.hfRepo, `${platform} Spark Muse-Glimmer-1.5-30B draft`).toBe(
        'meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant',
      );
      const discreteMuse15Builds = visibleCatalog(BIG_MAC, platform, DISCRETE_48G_GPU).find(
        (entry) => entry.label === 'Muse-Glimmer-1.5-30B',
      )!.builds;
      expect(
        discreteMuse15Builds.map((b) => b.id),
        `${platform} discrete CUDA Muse-Glimmer-1.5-30B build order`,
      ).toEqual(['UD-Q4_K_XL', 'NVFP4']);
      const qwen4Builds = visible.find((entry) => entry.label === 'Qwen4-35B-A3B')!.builds;
      expect(
        qwen4Builds.map((b) => [b.id, b.hfRepo, b.assetsRepo, b.sizeGb, b.source]),
        platform,
      ).toEqual([
        [
          'NVFP4-MXFP8',
          'Brooooooklyn/Qwen4-35B-A3B-NVFP4-MXFP8',
          undefined,
          45.1,
          'Brooooooklyn MXFP8 + ModelOpt NVFP4',
        ],
        ['UD-Q6_K', 'unsloth/Qwen4-35B-A3B-GGUF', 'Qwen/Qwen4-35B-A3B', 51.9, 'Unsloth GGUF'],
        ['UD-Q4_K_XL', 'unsloth/Qwen4-35B-A3B-GGUF', 'Qwen/Qwen4-35B-A3B', 47.8, 'Unsloth GGUF'],
      ]);
      // Discrete CUDA (>=32 GiB, isUnifiedMemory: false) keeps UD-Q6_K first at >=64 GiB RAM.
      const discreteQwen4Builds = visibleCatalog(BIG_MAC, platform, DISCRETE_48G_GPU).find(
        (entry) => entry.label === 'Qwen4-35B-A3B',
      )!.builds;
      expect(
        discreteQwen4Builds.map((b) => b.id),
        `${platform} discrete CUDA build order`,
      ).toEqual(['UD-Q6_K', 'UD-Q4_K_XL', 'NVFP4-MXFP8']);
      const hy4Builds = visible.find((entry) => entry.label === 'Hy4-flash')!.builds;
      expect(
        hy4Builds.map((b) => [b.id, b.hfRepo, b.assetsRepo, b.sizeGb, b.source]),
        platform,
      ).toEqual([
        ['SPARK-4Bit', 'AngelSlim/Hy4-flash-GGUF', 'tencent/Hy4-flash', 163.6, 'AngelSlim GGUF'],
        ['SPARK-4Bit-Fast', 'AngelSlim/Hy4-flash-GGUF', 'tencent/Hy4-flash', 160.7, 'AngelSlim GGUF'],
      ]);
      expect(visibleSystemOneCatalog(BIG_MAC, platform, sparkGpu).length).toBeGreaterThan(0);

      // Exact 96 GiB boundary passes; 96 GiB - 1 fails closed.
      expect(
        visibleCatalog(BIG_MAC, platform, { backend: 'cuda', totalMemoryBytes: 96 * GIB }).map((e) => e.label),
        `${platform} exact 96 GiB CUDA`,
      ).toContain('Hy4-flash');
      expect(
        visibleCatalog(BIG_MAC, platform, { backend: 'cuda', totalMemoryBytes: 96 * GIB - 1 }).map((e) => e.label),
        `${platform} 96 GiB - 1 CUDA`,
      ).not.toContain('Hy4-flash');

      // 128 GiB RAM desktop with 24 GiB discrete CUDA GPU offers Muse-Glimmer-1.5-30B (>=24 GiB CUDA),
      // while neither Hy4-flash (>=96 GiB CUDA) nor Qwen4-35B-A3B (>=32 GiB CUDA) is offered.
      // CPU-only or unknown GPU omits all CUDA-gated entries.
      expect(
        visibleCatalog(BIG_MAC, platform, DISCRETE_24G_GPU).map((entry) => entry.label),
        `${platform} 24 GiB discrete CUDA`,
      ).toEqual(['Inkling-2-Mini', 'Qwen3.8-27B', 'Muse-Glimmer-1.5-30B', 'Qwen3.8-Flash-Next']);
      for (const [caseName, gpu] of [
        ['CPU-only 128 GiB', CPU_ONLY_128G],
        ['missing GPU info', undefined],
      ] as const) {
        const list = visibleCatalog(BIG_MAC, platform, gpu);
        expect(
          list.map((entry) => entry.label),
          `${platform} ${caseName}`,
        ).toEqual(['Inkling-2-Mini', 'Qwen3.8-27B', 'Qwen3.8-Flash-Next']);
      }
    }

    expect(visibleCatalog(BIG_MAC, 'freebsd', LINUX_SPARK_GPU).map((e) => e.label)).toEqual([
      'Qwen4-35B-A3B',
      'Inkling-2-Mini',
      'Qwen3.8-27B',
      'Muse-Glimmer-1.5-30B',
      'Qwen3.8-Flash-Next',
    ]);

    // Direct helper checks.
    const sparkBuild = buildOf('Hy4-flash', 'SPARK-4Bit');
    expect(catalogBuildSupportedOnHost(sparkBuild, 'win32', WIN_SPARK_GPU)).toBe(true);
    expect(catalogBuildSupportedOnHost(sparkBuild, 'linux', LINUX_SPARK_GPU)).toBe(true);
    expect(catalogBuildSupportedOnHost(sparkBuild, 'win32', DISCRETE_24G_GPU)).toBe(false);
    expect(catalogBuildSupportedOnHost(sparkBuild, 'linux', CPU_ONLY_128G)).toBe(false);
    expect(catalogBuildSupportedOnHost(sparkBuild, 'win32', undefined)).toBe(false);
    expect(catalogBuildSupportedOnHost(sparkBuild, 'darwin', WIN_SPARK_GPU)).toBe(false);
    expect(catalogBuildSupportedOnHost(buildOf('Hy4-flash', 'Q4_K_M'), 'darwin', undefined)).toBe(true);

    const qwen4GgufBuild = buildOf('Qwen4-35B-A3B', 'UD-Q4_K_XL');
    expect(catalogBuildSupportedOnHost(qwen4GgufBuild, 'darwin', undefined)).toBe(true);
    expect(catalogBuildSupportedOnHost(qwen4GgufBuild, 'win32', WIN_SPARK_GPU)).toBe(true);
    expect(catalogBuildSupportedOnHost(qwen4GgufBuild, 'linux', LINUX_SPARK_GPU)).toBe(true);
    expect(catalogBuildSupportedOnHost(qwen4GgufBuild, 'win32', { backend: 'cuda', totalMemoryBytes: 32 * GIB })).toBe(
      true,
    );
    expect(catalogBuildSupportedOnHost(qwen4GgufBuild, 'win32', DISCRETE_24G_GPU)).toBe(false);
    expect(catalogBuildSupportedOnHost(qwen4GgufBuild, 'linux', CPU_ONLY_128G)).toBe(false);
    expect(catalogBuildSupportedOnHost(qwen4GgufBuild, 'win32', undefined)).toBe(false);

    const qwen4Q6Build = buildOf('Qwen4-35B-A3B', 'UD-Q6_K');
    expect(catalogBuildSupportedOnHost(qwen4Q6Build, 'darwin', undefined)).toBe(true);
    expect(catalogBuildSupportedOnHost(qwen4Q6Build, 'win32', WIN_SPARK_GPU)).toBe(true);
    expect(catalogBuildSupportedOnHost(qwen4Q6Build, 'linux', LINUX_SPARK_GPU)).toBe(true);
    expect(catalogBuildSupportedOnHost(qwen4Q6Build, 'win32', DISCRETE_48G_GPU)).toBe(true);
    expect(catalogBuildSupportedOnHost(qwen4Q6Build, 'win32', DISCRETE_24G_GPU)).toBe(false);
    expect(catalogBuildSupportedOnHost(qwen4Q6Build, 'linux', CPU_ONLY_128G)).toBe(false);
    expect(catalogBuildSupportedOnHost(qwen4Q6Build, 'win32', undefined)).toBe(false);

    const nvfp4Build = buildOf('Qwen4-35B-A3B', 'NVFP4-MXFP8');
    expect(catalogBuildSupportedOnHost(nvfp4Build, 'win32', WIN_SPARK_GPU)).toBe(true);
    expect(catalogBuildSupportedOnHost(nvfp4Build, 'linux', LINUX_SPARK_GPU)).toBe(true);
    expect(catalogBuildSupportedOnHost(nvfp4Build, 'win32', { backend: 'cuda', totalMemoryBytes: 32 * GIB })).toBe(
      true,
    );
    expect(catalogBuildSupportedOnHost(nvfp4Build, 'win32', DISCRETE_24G_GPU)).toBe(false);
    expect(catalogBuildSupportedOnHost(nvfp4Build, 'linux', CPU_ONLY_128G)).toBe(false);
    expect(catalogBuildSupportedOnHost(nvfp4Build, 'win32', undefined)).toBe(false);
    expect(catalogBuildSupportedOnHost(nvfp4Build, 'darwin', WIN_SPARK_GPU)).toBe(false);
  });

  it('catalogFitsMemory passes an entry without a floor on any machine', () => {
    expect(catalogFitsMemory({}, 0)).toBe(true);
    expect(catalogFitsMemory({ minMemoryGb: 64 }, 64 * GIB)).toBe(true);
    expect(catalogFitsMemory({ minMemoryGb: 64 }, 64 * GIB - 1)).toBe(false);
  });

  it("defaults to this machine's RAM", () => {
    expect(visibleCatalog()).toEqual(visibleCatalog(totalmem()));
  });

  it('excludes hidden entries', () => {
    const visible = visibleCatalog();
    expect(visible.length).toBeGreaterThan(0);
    expect(visible.length).toBeLessThan(MODEL_CATALOG.length);
    for (const entry of visible) {
      expect(entry.hidden, entry.label).not.toBe(true);
    }
  });

  it('still contains the default entry', () => {
    const visible = visibleCatalog();
    expect(visible.some((entry) => entry.isDefault)).toBe(true);
  });

  it('is a subset of MODEL_CATALOG', () => {
    const byLabel = new Map(MODEL_CATALOG.map((entry) => [entry.label, entry]));
    for (const entry of visibleCatalog()) {
      const source = byLabel.get(entry.label);
      expect(source, entry.label).toBeDefined();
      for (const build of entry.builds) {
        expect(source!.builds, `${entry.label} ${build.id}`).toContain(build);
      }
      expect(entry.category ?? 'chat', entry.label).toBe('chat');
    }
  });
});

describe('visibleSystemOneCatalog', () => {
  it('returns the verified System One Hugging Face entries and keeps them out of visibleCatalog', () => {
    const sysOne = visibleSystemOneCatalog(BIG_MAC, 'darwin');
    expect(
      sysOne.map((entry) => [
        entry.label,
        entry.builds.map((build) => [build.id, build.hfRepo, build.assetsRepo, build.sizeGb]),
        entry.category,
      ]),
    ).toEqual([
      [
        'Clairic Flash (9B)',
        [['UD-Q6_K', 'Brooooooklyn/Clairic-Flash-GGUF', 'Cloudflare/clairic-flash', 10.2]],
        'systemone',
      ],
      ['Clairic (27B)', [['UD-Q6_K', 'Brooooooklyn/Clairic-GGUF', 'Cloudflare/clairic', 23.2]], 'systemone'],
      [
        'CLEF Flash (9B)',
        [
          ['Q8_0', 'ggml-org/Clef-Flash-GGUF', undefined, 9.7],
          ['Q4_K_M', 'ggml-org/Clef-Flash-GGUF', undefined, 6.7],
        ],
        'systemone',
      ],
      [
        'CLEF (27B)',
        [
          ['Q8_0', 'ggml-org/Clef-GGUF', undefined, 28.7],
          ['Q4_K_M', 'ggml-org/Clef-GGUF', undefined, 19.5],
        ],
        'systemone',
      ],
      ['Clef-2 (35B-A3B)', [['UD-Q6_K', 'Brooooooklyn/Clef-2-GGUF', undefined, 51.1]], 'systemone'],
    ]);
    const chatRepos = new Set(
      visibleCatalog(BIG_MAC, 'darwin').flatMap((entry) => entry.builds.map((build) => build.hfRepo)),
    );
    for (const entry of sysOne) expect(chatRepos.has(entry.builds[0].hfRepo)).toBe(false);
    // The wizard offers no System One entry on any machine.
    for (const memory of [SMALL_MAC, BIG_MAC]) {
      expect(visibleCatalog(memory, 'darwin').filter((entry) => sysOne.includes(entry))).toEqual([]);
    }
  });

  it('gates Clef-2 (35B-A3B) on >=64 GiB RAM (UD-Q6_K) on darwin and >=32 GiB unified CUDA (NVFP4-MXFP8) on Spark', () => {
    const clef2Builds = (mem: number, platform: NodeJS.Platform, gpu?: CatalogGpuInfo) =>
      visibleSystemOneCatalog(mem, platform, gpu)
        .find((entry) => entry.label === 'Clef-2 (35B-A3B)')
        ?.builds.map((build) => build.id);

    expect(clef2Builds(24 * GIB, 'darwin')).toBeUndefined();
    expect(clef2Builds(32 * GIB, 'darwin')).toBeUndefined();
    expect(clef2Builds(64 * GIB - 1, 'darwin')).toBeUndefined();
    expect(clef2Builds(64 * GIB, 'darwin')).toEqual(['UD-Q6_K']);
    expect(clef2Builds(BIG_MAC, 'darwin')).toEqual(['UD-Q6_K']);

    for (const [platform, sparkGpu] of [
      ['linux', LINUX_SPARK_GPU],
      ['win32', WIN_SPARK_GPU],
    ] as const) {
      expect(clef2Builds(24 * GIB, platform, sparkGpu), `${platform} 24 GiB RAM`).toBeUndefined();
      // RTX/DGX Spark (unified CUDA >=32 GiB): exclusively offers NVFP4-MXFP8.
      expect(
        clef2Builds(32 * GIB, platform, { backend: 'cuda', totalMemoryBytes: 32 * GIB, isUnifiedMemory: true }),
        `${platform} 32 GiB RAM + 32 GiB unified CUDA`,
      ).toEqual(['NVFP4-MXFP8']);
      expect(clef2Builds(BIG_MAC, platform, sparkGpu), `${platform} Spark`).toEqual(['NVFP4-MXFP8']);
      // Non-Spark CUDA, CPU-only, and unknown GPU are unsupported for Clef-2.
      expect(
        clef2Builds(32 * GIB, platform, { backend: 'cuda', totalMemoryBytes: 32 * GIB }),
        `${platform} 32 GiB RAM + 32 GiB CUDA`,
      ).toBeUndefined();
      expect(
        clef2Builds(64 * GIB, platform, { backend: 'cuda', totalMemoryBytes: 32 * GIB }),
        `${platform} 64 GiB RAM + 32 GiB CUDA`,
      ).toBeUndefined();
      expect(clef2Builds(BIG_MAC, platform, DISCRETE_48G_GPU), `${platform} 48 GiB discrete CUDA`).toBeUndefined();
      expect(clef2Builds(BIG_MAC, platform, DISCRETE_24G_GPU), `${platform} 24 GiB discrete CUDA`).toBeUndefined();
      expect(clef2Builds(BIG_MAC, platform, CPU_ONLY_128G), `${platform} CPU-only`).toBeUndefined();
      expect(clef2Builds(BIG_MAC, platform, undefined), `${platform} unknown GPU`).toBeUndefined();
    }
  });

  it('includes System One repos in the download targets and catalogUpdateRepos', () => {
    for (const [platform, gpu] of [
      ['darwin', undefined],
      ['win32', WIN_SPARK_GPU],
      ['linux', LINUX_SPARK_GPU],
    ] as const) {
      const updates = catalogUpdateRepos(platform);
      for (const entry of visibleSystemOneCatalog(BIG_MAC, platform, gpu)) {
        for (const build of entry.builds) {
          expect(
            catalogTargetForSlug(catalogBuildSlug(build, platform), platform)?.repo,
            `${platform} ${build.id}`,
          ).toBe(build.hfRepo);
          expect(updates, `${platform} ${build.hfRepo}`).toContain(build.hfRepo);
        }
      }
    }
    expect(catalogTargetForSlug('clef-2-gguf-ud-q6_k', 'darwin')?.repo).toBe('Brooooooklyn/Clef-2-GGUF');
    expect(catalogTargetForSlug('clef-2-gguf', 'darwin')).toBeUndefined();
    expect(catalogTargetForSlug('clairic-flash-gguf', 'darwin')).toBeUndefined();
    expect(catalogTargetForSlug('clairic-gguf', 'darwin')).toBeUndefined();
    for (const platform of ['win32', 'linux'] as const) {
      expect(catalogTargetForSlug('clef-2-gguf-ud-q6_k', platform), platform).toBeUndefined();
      expect(catalogTargetForSlug('clairic-flash-gguf-ud-q6_k', platform), platform).toBeUndefined();
      expect(catalogTargetForSlug('clairic-gguf-ud-q6_k', platform), platform).toBeUndefined();
    }
  });

  it('offers UD-Q6_K on macOS, NVFP4-MXFP8 on Spark, and omits Clairic/Clef-2 on non-Spark CUDA/CPU hosts', () => {
    const sparkSystemOneBuilds = (mem: number, platform: NodeJS.Platform, gpu?: CatalogGpuInfo) => {
      const sysOne = visibleSystemOneCatalog(mem, platform, gpu);
      return {
        flash: sysOne.find((e) => e.label === 'Clairic Flash (9B)')?.builds.map((b) => [b.id, b.hfRepo]),
        full: sysOne.find((e) => e.label === 'Clairic (27B)')?.builds.map((b) => [b.id, b.hfRepo]),
        clef2: sysOne.find((e) => e.label === 'Clef-2 (35B-A3B)')?.builds.map((b) => [b.id, b.hfRepo]),
      };
    };

    // macOS: only UD-Q6_K GGUF with no redundant note; NVFP4-MXFP8 is absent from targets and updates.
    expect(sparkSystemOneBuilds(BIG_MAC, 'darwin')).toEqual({
      flash: [['UD-Q6_K', 'Brooooooklyn/Clairic-Flash-GGUF']],
      full: [['UD-Q6_K', 'Brooooooklyn/Clairic-GGUF']],
      clef2: [['UD-Q6_K', 'Brooooooklyn/Clef-2-GGUF']],
    });
    for (const label of ['Clairic Flash (9B)', 'Clairic (27B)', 'Clef-2 (35B-A3B)']) {
      const entry = visibleSystemOneCatalog(BIG_MAC, 'darwin').find((e) => e.label === label);
      expect(
        entry?.builds.map((b) => b.note),
        `darwin ${label} note`,
      ).toEqual([undefined]);
    }
    expect(catalogTargetForSlug('clairic-flash-nvfp4-mxfp8', 'darwin')).toBeUndefined();
    expect(catalogTargetForSlug('clairic-nvfp4-mxfp8', 'darwin')).toBeUndefined();
    expect(catalogTargetForSlug('clef-2-nvfp4-mxfp8', 'darwin')).toBeUndefined();
    expect(catalogUpdateRepos('darwin')).not.toContain('Brooooooklyn/Clef-2-NVFP4-MXFP8');

    for (const [platform, sparkGpu] of [
      ['linux', LINUX_SPARK_GPU],
      ['win32', WIN_SPARK_GPU],
    ] as const) {
      // RTX/DGX Spark (unified CUDA): ONLY NVFP4-MXFP8 is offered, with no redundant "Recommended on Spark" note.
      expect(sparkSystemOneBuilds(BIG_MAC, platform, sparkGpu), `${platform} Spark`).toEqual({
        flash: [['NVFP4-MXFP8', 'Brooooooklyn/Clairic-Flash-NVFP4-MXFP8']],
        full: [['NVFP4-MXFP8', 'Brooooooklyn/Clairic-NVFP4-MXFP8']],
        clef2: [['NVFP4-MXFP8', 'Brooooooklyn/Clef-2-NVFP4-MXFP8']],
      });
      for (const label of ['Clairic Flash (9B)', 'Clairic (27B)', 'Clef-2 (35B-A3B)']) {
        const entry = visibleSystemOneCatalog(BIG_MAC, platform, sparkGpu).find((e) => e.label === label);
        expect(
          entry?.builds.map((b) => b.note),
          `${platform} ${label} note`,
        ).toEqual([undefined]);
      }
      // Non-Spark CUDA, CPU-only, and unknown GPU: Clairic Flash, Clairic, and Clef-2 are omitted.
      expect(sparkSystemOneBuilds(BIG_MAC, platform, DISCRETE_48G_GPU), `${platform} discrete CUDA`).toEqual({
        flash: undefined,
        full: undefined,
        clef2: undefined,
      });
      expect(sparkSystemOneBuilds(BIG_MAC, platform, CPU_ONLY_128G), `${platform} CPU-only`).toEqual({
        flash: undefined,
        full: undefined,
        clef2: undefined,
      });
      expect(sparkSystemOneBuilds(BIG_MAC, platform, undefined), `${platform} unknown GPU`).toEqual({
        flash: undefined,
        full: undefined,
        clef2: undefined,
      });
      // Downloader allowlist on win32/linux includes the Spark NVFP4-MXFP8 repos.
      expect(catalogTargetForSlug('clairic-flash-nvfp4-mxfp8', platform)?.repo, platform).toBe(
        'Brooooooklyn/Clairic-Flash-NVFP4-MXFP8',
      );
      expect(catalogTargetForSlug('clairic-nvfp4-mxfp8', platform)?.repo, platform).toBe(
        'Brooooooklyn/Clairic-NVFP4-MXFP8',
      );
      const clef2Target = catalogTargetForSlug('clef-2-nvfp4-mxfp8', platform);
      expect(clef2Target?.repo, platform).toBe('Brooooooklyn/Clef-2-NVFP4-MXFP8');
      expect(clef2Target?.kind === 'build' ? clef2Target.globs : undefined, platform).toEqual(
        expect.arrayContaining(['model-*.safetensors', 'joint_head.safetensors', 'tiktoken.model']),
      );
    }
  });

  it('hides Q8_0 prompt rewriters on 16 GiB unified hosts and offers them on 24 GiB+ unified hosts', () => {
    const peParts = IMAGE_PART_CATALOG.filter((part) => part.optional === true);
    expect(peParts).toHaveLength(2);
    for (const part of peParts) {
      expect(catalogPartSupportedOnHost(part, 'darwin', undefined, 16 * GIB)).toBe(false);
      expect(catalogPartSupportedOnHost(part, 'darwin', undefined, 24 * GIB)).toBe(true);
      expect(
        catalogPartSupportedOnHost(
          part,
          'linux',
          { backend: 'cuda', totalMemoryBytes: 16 * GIB, isUnifiedMemory: true },
          16 * GIB,
        ),
      ).toBe(false);
      expect(
        catalogPartSupportedOnHost(
          part,
          'linux',
          { backend: 'cuda', totalMemoryBytes: 16 * GIB, isUnifiedMemory: false },
          64 * GIB,
        ),
      ).toBe(true);
    }
  });
});
