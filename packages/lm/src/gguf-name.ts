/** GGUF file-name parsers shared by discovery, the dashboard, and the CLI. Native-free. */

const GGUF_EXTENSION = '.gguf';

/** Characters that separate name tokens: `UD-Q4_K_XL`, `mmproj-F16`, `model.mtp`. */
function isNameSeparator(char: string | undefined): boolean {
  return char === '-' || char === '_' || char === '.';
}

function isDigit(char: string | undefined): boolean {
  return char !== undefined && char >= '0' && char <= '9';
}

/** The name without a case-insensitive `.gguf` extension, or undefined when it has none. */
function withoutGgufExtension(name: string): string | undefined {
  if (name.length <= GGUF_EXTENSION.length) return undefined;
  if (name.slice(-GGUF_EXTENSION.length).toLowerCase() !== GGUF_EXTENSION) return undefined;
  return name.slice(0, -GGUF_EXTENSION.length);
}

export interface GgufFileName {
  /** Path without the `.gguf` and `-NNNNN-of-NNNNN` suffixes. */
  readonly stem: string;
  /** 1-based shard number; 1 for a single file. */
  readonly ordinal: number;
  /** Shard count; 1 for a single file. */
  readonly shards: number;
}

const SPLIT_OF = '-of-';
const SPLIT_DIGITS = 5;

/** The fixed-width decimal at `text[start, start + SPLIT_DIGITS)`, or undefined. */
function splitNumber(text: string, start: number): number | undefined {
  if (start < 0) return undefined;
  let value = 0;
  for (let index = start; index < start + SPLIT_DIGITS; index++) {
    const char = text[index];
    if (!isDigit(char)) return undefined;
    value = value * 10 + Number(char);
  }
  return value;
}

/**
 * Parse `<stem>.gguf` or llama.cpp's split name `<stem>-NNNNN-of-NNNNN.gguf`
 * (the shape `resolve_gguf_shards` rebuilds; the stem may be empty, as there).
 * Undefined for a non-GGUF path.
 */
export function parseGgufFileName(path: string): GgufFileName | undefined {
  const base = withoutGgufExtension(path);
  if (base === undefined) return undefined;
  const single: GgufFileName = { stem: base, ordinal: 1, shards: 1 };
  // Read right to left: `-` ordinal `-of-` count.
  const countStart = base.length - SPLIT_DIGITS;
  const ofStart = countStart - SPLIT_OF.length;
  const ordinalStart = ofStart - SPLIT_DIGITS;
  const dash = ordinalStart - 1;
  if (dash < 0 || base[dash] !== '-' || base.slice(ofStart, countStart).toLowerCase() !== SPLIT_OF) return single;
  const ordinal = splitNumber(base, ordinalStart);
  const shards = splitNumber(base, countStart);
  if (ordinal === undefined || shards === undefined) return single;
  return { stem: base.slice(0, dash), ordinal, shards };
}

const MAX_SPLIT_SHARDS = 1024;

function splitDigits(value: number): string {
  return String(value).padStart(SPLIT_DIGITS, '0');
}

/**
 * The files the native loader opens for the GGUF file `name` (`resolve_gguf_shards`), found among the names in its
 * own folder `siblings` (the folder of the path as given, links not resolved): `name` alone when it is not split, or
 * for `PREFIX-00001-of-NNNNN.gguf` (`-of-` in small letters) exactly one `PREFIX-0000K-of-NNNNN` with a `.gguf` of
 * any case for every K from 2 to N, in part order. N comes from the name; the loader takes it from the header's
 * `split.count` and refuses a first part whose name says another count. Undefined when the loader cannot open it.
 */
export function ggufSplitPartNames(name: string, siblings: readonly string[]): string[] | undefined {
  const base = withoutGgufExtension(name);
  const parsed = parseGgufFileName(name);
  if (base === undefined || parsed === undefined) return undefined;
  if (parsed.stem.length === base.length) return [name];
  const { stem: prefix, ordinal, shards } = parsed;
  const suffix = `${SPLIT_OF}${splitDigits(shards)}`;
  if (ordinal !== 1 || shards < 1 || shards > MAX_SPLIT_SHARDS || !base.endsWith(suffix)) return undefined;
  const parts = [name];
  for (let part = 2; part <= shards; part++) {
    const want = `${prefix}-${splitDigits(part)}${suffix}`;
    const found = siblings.filter((sibling) => withoutGgufExtension(sibling) === want);
    if (found.length !== 1) return undefined;
    parts.push(found[0]!);
  }
  return parts;
}

/**
 * The prefix parts `1..shards-1` of a multi-part split GGUF (`PREFIX-00001-of-NNNNN.gguf` with `2 <= N <= 1024` and
 * lowercase `-of-`), used when the final shard `N` is replaced by a standalone Engram sidecar. Returns the `N - 1`
 * parts in part order ONLY when every part `1..N-1` has a unique match in `siblings` (with part 1 matching `name`) and
 * part `N` has zero matches in `siblings`; ambiguous, complete, or non-last-missing sets return `undefined`.
 */
export function ggufSplitPrefixPartNames(name: string, siblings: readonly string[]): string[] | undefined {
  const base = withoutGgufExtension(name);
  const parsed = parseGgufFileName(name);
  if (base === undefined || parsed === undefined || parsed.stem.length === base.length) return undefined;
  const { stem: prefix, ordinal, shards } = parsed;
  const suffix = `${SPLIT_OF}${splitDigits(shards)}`;
  if (ordinal !== 1 || shards < 2 || shards > MAX_SPLIT_SHARDS || !base.endsWith(suffix)) return undefined;
  const first = siblings.filter((sibling) => withoutGgufExtension(sibling) === base);
  if (first.length !== 1 || first[0] !== name) return undefined;
  const parts = [name];
  for (let part = 2; part < shards; part++) {
    const want = `${prefix}-${splitDigits(part)}${suffix}`;
    const found = siblings.filter((sibling) => withoutGgufExtension(sibling) === want);
    if (found.length !== 1) return undefined;
    parts.push(found[0]!);
  }
  const lastWant = `${prefix}-${splitDigits(shards)}${suffix}`;
  if (siblings.some((sibling) => withoutGgufExtension(sibling) === lastWant)) return undefined;
  return parts;
}

/**
 * `mtp` is on the list because the catalog ships MTP weights BESIDE a target
 * (Qwen3.8's `MTP/mtp-*.gguf`, Gemma's `mtp-*.gguf`) and nothing in the runtime
 * pairs a standalone GGUF MTP file: counting one as weights certifies a
 * directory the loader cannot open, and discovery would list the sidecar as a model.
 */
const GGUF_COMPANION_TOKENS: ReadonlySet<string> = new Set(['imatrix', 'mmproj', 'dflash', 'dspark', 'draft', 'mtp']);

/**
 * True when a `.gguf` filename is a companion artifact (projector, calibration,
 * draft, MTP) rather than a loadable model payload: one of its `-`/`_`/`.`
 * separated tokens is a companion word, in any case. Discovery, the dashboard's
 * publish gate, and the CLI's weight classification all key off this one rule —
 * a file any of them certifies as weights is a file the others must accept.
 */
export function isGgufCompanionName(fileName: string): boolean {
  let start = 0;
  for (let index = 0; index <= fileName.length; index++) {
    if (index < fileName.length && !isNameSeparator(fileName[index])) continue;
    if (GGUF_COMPANION_TOKENS.has(fileName.slice(start, index).toLowerCase())) return true;
    start = index + 1;
  }
  return false;
}

/** `IQ*` mixes of the Unsloth Dynamic targets, upper case. */
const QWEN35_IQ_TAGS: readonly string[] = [
  'IQ1_S',
  'IQ1_M',
  'IQ2_XXS',
  'IQ2_XS',
  'IQ2_S',
  'IQ2_M',
  'IQ3_XXS',
  'IQ3_S',
  'IQ3_M',
  'IQ4_XS',
  'IQ4_NL',
];
/** `Q<digits><suffix>` targets, upper case: `Q4_K_XL`, `Q2_K_M`, `Q6_K`. */
const QWEN35_K_SUFFIXES: readonly string[] = ['_K_XL', '_K_M', '_K'];

/** True when a tag may start at `start`: the name start, or a separator before it. */
function tagStartsAt(base: string, start: number): boolean {
  return start === 0 || isNameSeparator(base[start - 1]);
}

/** Length of the `Q<digits><suffix>` tag ending `upper`, or 0. */
function kQuantTagLength(upper: string): number {
  for (const suffix of QWEN35_K_SUFFIXES) {
    if (!upper.endsWith(suffix)) continue;
    let start = upper.length - suffix.length;
    while (isDigit(upper[start - 1])) start--;
    if (start === upper.length - suffix.length || upper[start - 1] !== 'Q') continue;
    return upper.length - (start - 1);
  }
  return 0;
}

/**
 * The Qwen3.5/Qwen3.8 discovery filter admits the Unsloth Dynamic target names
 * users download: `Q*_K_XL` / `Q*_K_M` / `Q*_K` (`UD-Q2_K_XL`, `UD-Q6_K`
 * included) and the `UD-IQ*` mixes in {@link QWEN35_IQ_TAGS}. Every ggml tensor
 * type those mixes draw on is importable (Q2_K..Q6_K, IQ4_NL, IQ4_XS, IQ3_S,
 * the IQ1 / IQ2 / IQ3_XXS grid formats, Q8_0, F32); only the per-tensor
 * selection differs. Other variants (`Q4_0`, `Q*_K_S`), split names, and
 * companion artifacts such as imatrix/mmproj/draft stay excluded. Gemma4 and
 * Muse accept all supported tensor formats, including Q4_0 QAT checkpoints.
 */
export function isQwen35XlGgufName(name: string): boolean {
  const base = withoutGgufExtension(name);
  if (base === undefined || isGgufCompanionName(name)) return false;
  const upper = base.toUpperCase();
  const kLength = kQuantTagLength(upper);
  if (kLength > 0 && tagStartsAt(upper, upper.length - kLength)) return true;
  return QWEN35_IQ_TAGS.some((tag) => upper.endsWith(tag) && tagStartsAt(upper, upper.length - tag.length));
}

const BONSAI_PQ2_GGUF_NAME = 'ternary-bonsai-2-27b-pq2_0.gguf';

/** The one Bonsai PQ2_0 checkpoint Qwen3.5 discovery admits, matched in any case. */
export function isBonsaiPq2GgufName(name: string): boolean {
  return name.toLowerCase() === BONSAI_PQ2_GGUF_NAME;
}

const PROJECTOR_PREFIX = 'mmproj-';
const PROJECTOR_INFIX = '.mmproj-';

/** A `mmproj-*.gguf` or `*.mmproj-*.gguf` name, the names a GGUF loader scans for a vision projector. */
export function isGgufProjectorName(name: string): boolean {
  const base = withoutGgufExtension(name);
  if (base === undefined) return false;
  const lower = base.toLowerCase();
  return lower.startsWith(PROJECTOR_PREFIX) || lower.indexOf(PROJECTOR_INFIX) > 0;
}

/** Precision words a loader ranks projectors by, best first, per GGUF `general.architecture`. */
const PROJECTOR_PRECISIONS: ReadonlyMap<string, readonly string[]> = new Map([
  ['qwen35', ['bf16', 'f16', 'f32']],
  ['qwen4exp', ['bf16', 'f16', 'f32']],
  ['hy_v4_flash', ['bf16', 'f16', 'f32']],
  ['gemma4', ['bf16', 'f16', 'f32']],
  ['inkling2', ['bf16', 'f32', 'f16', 'q8']],
  ['inkling2_loop', ['bf16', 'f32', 'f16', 'q8']],
]);

/** Architectures whose loader also scans the weight's parent folder when no projector sits beside the weight. */
const PARENT_PROJECTOR_ARCHITECTURES: ReadonlySet<string> = new Set(['qwen4exp', 'hy_v4_flash']);

/**
 * True when the GGUF loader of `architecture` falls back to scanning the weight's parent folder for a vision projector
 * when none is found beside the weight (e.g. `unsloth/Qwen3.8-Flash-Next-GGUF`, where split shards sit in
 * `UD-Q4_K_XL/` and `mmproj-BF16.gguf` sits at the repo root, or variant-subfolder `hy_v4_flash` layouts).
 */
export function ggufProjectorChecksParent(architecture: string): boolean {
  return PARENT_PROJECTOR_ARCHITECTURES.has(architecture);
}

/** Architectures whose loader takes `mmproj-<weight file name>` before ranking the others. */
const EXACT_PROJECTOR_ARCHITECTURES: ReadonlySet<string> = new Set(['gemma4', 'inkling2', 'inkling2_loop']);

/**
 * Architectures whose loader ranks a name with none of the precision words last instead of passing it over: an
 * Inkling2 load drops a projector it cannot read and stays text-only.
 */
const UNRANKED_PROJECTOR_ARCHITECTURES: ReadonlySet<string> = new Set(['inkling2', 'inkling2_loop']);

export interface GgufProjectorChoice {
  /** The projector file name, or undefined when there is no single one. */
  readonly name: string | undefined;
  /** The names that share the best precision when there is no single one; else empty. */
  readonly tied: readonly string[];
}

/**
 * The vision projector the GGUF loader of `architecture` pairs with `weightName`, among `folderNames`, the names in
 * the scanned folder. Undefined when that loader takes no projector. Beside a Qwen3.5, Qwen3.8-Flash-Next, Hy4-flash,
 * or Gemma4 weight a name that holds none of the precision words is never picked: a Q8_0 projector fails that load.
 */
export function pickGgufProjector(
  architecture: string,
  weightName: string,
  folderNames: readonly string[],
): GgufProjectorChoice | undefined {
  const precisions = PROJECTOR_PRECISIONS.get(architecture);
  if (precisions === undefined) return undefined;
  const candidates = folderNames.filter(isGgufProjectorName);
  const exact = `${PROJECTOR_PREFIX}${weightName}`;
  if (EXACT_PROJECTOR_ARCHITECTURES.has(architecture) && candidates.includes(exact)) return { name: exact, tied: [] };
  const unranked = UNRANKED_PROJECTOR_ARCHITECTURES.has(architecture) ? precisions.length : -1;
  let best = precisions.length + 1;
  let atBest: string[] = [];
  for (const name of candidates) {
    const lower = name.toLowerCase();
    const found = precisions.findIndex((word) => lower.includes(word));
    const rank = found < 0 ? unranked : found;
    if (rank < 0 || rank > best) continue;
    if (rank < best) {
      best = rank;
      atBest = [];
    }
    atBest.push(name);
  }
  if (atBest.length === 1) return { name: atBest[0], tied: [] };
  return { name: undefined, tied: atBest.sort() };
}

const GGUF_ENGRAM_EXTENSION = '.gguf_file';

/** The name without a case-insensitive `.gguf_file` extension, or undefined when it has none. */
function withoutGgufEngramExtension(name: string): string | undefined {
  if (name.length <= GGUF_ENGRAM_EXTENSION.length) return undefined;
  if (name.slice(-GGUF_ENGRAM_EXTENSION.length).toLowerCase() !== GGUF_ENGRAM_EXTENSION) return undefined;
  return name.slice(0, -GGUF_ENGRAM_EXTENSION.length);
}

/** True when `token` appears in `baseLower` bounded by the string edge or a name separator (`-`, `_`, `.`). */
function hasNameToken(baseLower: string, token: string): boolean {
  let offset = 0;
  while (offset <= baseLower.length - token.length) {
    const at = baseLower.indexOf(token, offset);
    if (at < 0) return false;
    const leftOk = at === 0 || isNameSeparator(baseLower[at - 1]);
    const end = at + token.length;
    const rightOk = end === baseLower.length || isNameSeparator(baseLower[end]);
    if (leftOk && rightOk) return true;
    offset = at + 1;
  }
  return false;
}

/**
 * True when a filename is a standalone GGUF Engram table sidecar: ends in `.gguf_file` (any case) and carries a
 * `-`/`_`/`.`-separated `engram` token (any case). Excludes non-engram `.gguf_file` artifacts such as
 * `imatrix_unsloth.gguf_file`.
 */
export function isGgufEngramName(name: string): boolean {
  const base = withoutGgufEngramExtension(name);
  return base !== undefined && hasNameToken(base.toLowerCase(), 'engram');
}

/** Precision tiers for standalone Engram tables, best first. */
const ENGRAM_PRECISION_TIERS: readonly (readonly string[])[] = [
  ['f32'],
  ['bf16'],
  ['f16'],
  ['q8_0', 'q8'],
  ['q5_1'],
  ['iq4_nl', 'iq4'],
];

function engramPrecisionRank(name: string): number {
  const base = withoutGgufEngramExtension(name);
  if (base === undefined) return ENGRAM_PRECISION_TIERS.length;
  const lower = base.toLowerCase();
  const rank = ENGRAM_PRECISION_TIERS.findIndex((tokens) => tokens.some((token) => hasNameToken(lower, token)));
  return rank < 0 ? ENGRAM_PRECISION_TIERS.length : rank;
}

/**
 * Pick the highest-precision standalone Engram sidecar from `names` (`f32 < bf16 < f16 < q8_0/q8 < q5_1 <
 * iq4_nl/iq4 < other`), failing closed (`undefined`) when no entry is an Engram name or when multiple entries tie at
 * the best precision tier.
 */
export function pickGgufEngramName(names: readonly string[]): string | undefined {
  let best = ENGRAM_PRECISION_TIERS.length + 1;
  let atBest: string[] = [];
  for (const name of names) {
    if (!isGgufEngramName(name)) continue;
    const rank = engramPrecisionRank(name);
    if (rank > best) continue;
    if (rank < best) {
      best = rank;
      atBest = [];
    }
    atBest.push(name);
  }
  return atBest.length === 1 ? atBest[0] : undefined;
}

const DRAFT_PREFIX = 'dflash-';
const DRAFT_KQUANT_NAME = 'dflash-kquant.gguf';
const DRAFT_SUBDIRS: ReadonlySet<string> = new Set(['dflash', 'draft']);

/** A `dflash-*.gguf` filename (any case), the names a Muse-Glimmer GGUF loader scans for a DFlash draft companion. */
export function isGgufDraftName(name: string): boolean {
  const base = withoutGgufExtension(name);
  if (base === undefined || base.includes('/') || base.includes('\\')) return false;
  return base.toLowerCase().startsWith(DRAFT_PREFIX);
}

/**
 * Precision tiers for Muse-Glimmer DFlash drafts, best first (matching native
 * `muse_glimmer_dflash_dtype_tier_for`):
 * - Metal (`preferMetal = true`): `Q8_0`/`Q8` > `BF16` > `F16`/`F32` > `NVFP4` > `Q4_*` > other.
 * - CUDA/other (`preferMetal = false`): `NVFP4` > `Q8_0`/`Q8` > `BF16` > `F16`/`F32` > `Q4_*` > other.
 */
const DFLASH_PRECISION_TIERS_METAL: readonly (readonly string[])[] = [
  ['q8_0', 'q8'],
  ['bf16'],
  ['f16', 'f32'],
  ['nvfp4'],
  ['q4_k_m', 'q4_k', 'q4_0'],
];

const DFLASH_PRECISION_TIERS_CUDA: readonly (readonly string[])[] = [
  ['nvfp4'],
  ['q8_0', 'q8'],
  ['bf16'],
  ['f16', 'f32'],
  ['q4_k_m', 'q4_k', 'q4_0'],
];

function defaultPreferMetalDraft(): boolean {
  const proc = (globalThis as { readonly process?: { readonly platform?: string } }).process;
  return proc?.platform === 'darwin';
}

function dflashPrecisionRank(name: string, tiers: readonly (readonly string[])[]): number {
  const base = withoutGgufExtension(name);
  if (base === undefined) return tiers.length;
  const lower = base.toLowerCase();
  const rank = tiers.findIndex((tokens) => tokens.some((token) => hasNameToken(lower, token)));
  return rank < 0 ? tiers.length : rank;
}

export interface GgufDraftChoice {
  /** The draft path (relative to the weight's folder), or undefined when there is no single one. */
  readonly name: string | undefined;
  /** The paths that share the best precision when there is no single one; else empty. */
  readonly tied: readonly string[];
}

export interface PickGgufDraftOptions {
  /** Prefer Metal precision order (`Q8_0 > BF16 > F16/F32 > NVFP4`) over CUDA order (`NVFP4 > Q8_0 > ...`). Defaults to `process.platform === 'darwin'`. */
  readonly preferMetal?: boolean;
}

/**
 * The DFlash draft companion the GGUF loader of `architecture` pairs with `weightName`, among `folderNames`, the
 * entries in the weight's folder plus its `dflash/` and `draft/` subdirectories (either bare filenames or
 * `dflash/<name>` / `draft/<name>` relative paths). Undefined when that loader takes no GGUF draft.
 */
export function pickGgufDraft(
  architecture: string,
  weightName: string,
  folderNames: readonly string[],
  options?: PickGgufDraftOptions,
): GgufDraftChoice | undefined {
  if (architecture !== 'muse-glimmer') return undefined;
  const preferMetal = options?.preferMetal ?? defaultPreferMetalDraft();
  const tiers = preferMetal ? DFLASH_PRECISION_TIERS_METAL : DFLASH_PRECISION_TIERS_CUDA;
  const seen = new Set<string>();
  const rootCandidates: string[] = [];
  const allCandidates: { readonly entry: string; readonly fileName: string }[] = [];
  for (const entry of folderNames) {
    if (seen.has(entry)) continue;
    seen.add(entry);
    const slash = entry.indexOf('/');
    if (slash < 0) {
      if (!isGgufDraftName(entry)) continue;
      rootCandidates.push(entry);
      allCandidates.push({ entry, fileName: entry });
    } else {
      const dir = entry.slice(0, slash);
      const fileName = entry.slice(slash + 1);
      if (!DRAFT_SUBDIRS.has(dir) || fileName.includes('/') || !isGgufDraftName(fileName)) continue;
      allCandidates.push({ entry, fileName });
    }
  }
  const exact = `${DRAFT_PREFIX}${weightName}`;
  if (rootCandidates.includes(exact)) return { name: exact, tied: [] };
  if (rootCandidates.includes(DRAFT_KQUANT_NAME)) return { name: DRAFT_KQUANT_NAME, tied: [] };
  let best = tiers.length + 1;
  let atBest: string[] = [];
  for (const { entry, fileName } of allCandidates) {
    const rank = dflashPrecisionRank(fileName, tiers);
    if (rank > best) continue;
    if (rank < best) {
      best = rank;
      atBest = [];
    }
    atBest.push(entry);
  }
  if (atBest.length === 1) return { name: atBest[0], tied: [] };
  return { name: undefined, tied: atBest.sort() };
}
