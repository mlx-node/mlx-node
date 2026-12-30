/** Native-free metadata and discovery for optional speculative draft checkpoints. */
import {
  closeSync,
  constants,
  type Dirent,
  fstatSync,
  openSync,
  readdirSync,
  readFileSync,
  readSync,
  realpathSync,
  statSync,
} from 'node:fs';
import { basename, dirname, join } from 'node:path';

export const QWEN38_DFLASH2 = {
  label: 'DFlash2',
  hfRepo: 'z-lab/Qwen3.8-27B-DFlash2',
  sizeGb: 3.85,
} as const;

export const QWEN36_MOE_DFLASH2 = {
  label: 'DFlash2',
  hfRepo: 'incoai/Qwen3.6-35B-A3B-DFlash2',
  sizeGb: 1.1,
} as const;

export const INKLING2_DFLASH2 = {
  label: 'Inkling-2-Mini DFlash2',
  hfRepo: 'incoai/Inkling-2-Mini-DFlash2',
  sizeGb: 1.0,
} as const;

export const QWEN38_FLASH_NEXT_DFLASH2 = {
  label: 'Qwen3.8-Flash-Next DFlash2',
  hfRepo: 'incoai/Qwen3.8-Flash-Next-DFlash2',
  sizeGb: 1.21,
} as const;

export const QWEN4_35B_DFLASH2 = {
  label: 'Qwen4-35B-A3B DFlash2',
  hfRepo: 'RadixArk/Qwen4-35B-A3B-Dflash2',
  sizeGb: 0.79,
} as const;

export const HY4_FLASH_DFLY2_B6 = {
  label: 'Hy4-flash DFly2-B6',
  hfRepo: 'AngelSlim/Hy4-flash-DFly2-B6',
  sizeGb: 6.24,
} as const;

export const MUSE_GLIMMER_15_ASSISTANT = {
  label: 'Muse-Glimmer-1.5-30B Assistant',
  hfRepo: 'meta-models/Muse-Glimmer-1.5-30B-assistant',
  sizeGb: 5.16,
} as const;

export const MUSE_GLIMMER_15_INT4_ASSISTANT = {
  label: 'Muse-Glimmer-1.5-30B INT4 Assistant',
  hfRepo: 'meta-models/Muse-Glimmer-1.5-30B-INT4-assistant',
  sizeGb: 1.63,
} as const;

export const MUSE_GLIMMER_15_NVFP4_ASSISTANT = {
  label: 'Muse-Glimmer-1.5-30B NVFP4 Assistant',
  hfRepo: 'meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant',
  sizeGb: 1.74,
} as const;

export type DraftCompanion =
  | typeof QWEN38_DFLASH2
  | typeof QWEN36_MOE_DFLASH2
  | typeof INKLING2_DFLASH2
  | typeof QWEN38_FLASH_NEXT_DFLASH2
  | typeof QWEN4_35B_DFLASH2
  | typeof HY4_FLASH_DFLY2_B6
  | typeof MUSE_GLIMMER_15_ASSISTANT
  | typeof MUSE_GLIMMER_15_INT4_ASSISTANT
  | typeof MUSE_GLIMMER_15_NVFP4_ASSISTANT;

const GGUF_SCALAR_BYTES = new Map<number, number>([
  [0, 1],
  [1, 1],
  [2, 2],
  [3, 2],
  [4, 4],
  [5, 4],
  [6, 4],
  [7, 1],
  [10, 8],
  [11, 8],
  [12, 8],
]);
const MAX_GGUF_STRING_BYTES = 16 * 1024 * 1024;
const MAX_GGUF_HEADER_KEYS = 16384;
const GGUF_WINDOW_BYTES = 64 * 1024;

interface GgufDraftMetadata {
  architecture?: string;
  hasMarkovRank?: boolean;
  tokenizerPre?: string;
  hasTargetLayers?: boolean;
}

/**
 * Synchronous, native-free GGUF v3+ metadata probe for speculative draft files
 * (e.g. `dspark-Inkling-2-Mini-Q8_0.gguf`). Skips arrays without allocating
 * them and closes its descriptor even on malformed headers.
 */
function readGgufDraftMetadataSync(path: string): GgufDraftMetadata | undefined {
  let fd: number;
  try {
    fd = openSync(path, constants.O_RDONLY | constants.O_NONBLOCK);
  } catch {
    return undefined;
  }
  try {
    const info = fstatSync(fd);
    if (!info.isFile() || info.size < 24) return undefined;
    const size = info.size;
    let position = 0;
    let window = Buffer.alloc(0);
    let windowStart = 0;

    const load = (pos: number, len: number): Buffer => {
      const end = pos + len;
      if (end > size) throw new Error('truncated');
      if (pos < windowStart || end > windowStart + window.length) {
        const toRead = Math.min(Math.max(GGUF_WINDOW_BYTES, len), size - pos);
        const buf = Buffer.allocUnsafe(toRead);
        let filled = 0;
        while (filled < toRead) {
          const n = readSync(fd, buf, filled, toRead - filled, pos + filled);
          if (n <= 0) break;
          filled += n;
        }
        if (filled < len) throw new Error('truncated');
        window = buf.subarray(0, filled);
        windowStart = pos;
      }
      return window.subarray(pos - windowStart, end - windowStart);
    };

    const skip = (len: number): void => {
      if (!Number.isSafeInteger(len) || len < 0 || len > size - position) throw new Error('bounds');
      position += len;
    };

    const bytes = (len: number): Buffer => {
      const pos = position;
      skip(len);
      if (len > MAX_GGUF_STRING_BYTES) throw new Error('oversized');
      return load(pos, len);
    };

    const u32 = (): number => bytes(4).readUInt32LE(0);
    const u64 = (): number => {
      const v = bytes(8).readBigUInt64LE(0);
      if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('oversized');
      return Number(v);
    };
    const str = (): string => {
      const len = u64();
      if (len > MAX_GGUF_STRING_BYTES) throw new Error('oversized');
      return bytes(len).toString('utf8');
    };
    const skipValue = (type: number, depth = 0): void => {
      const scalar = GGUF_SCALAR_BYTES.get(type);
      if (scalar !== undefined) return skip(scalar);
      if (type === 8) return skip(u64());
      if (type !== 9 || depth > 16) throw new Error('bad type');
      const elem = u32();
      const count = u64();
      const elemSize = GGUF_SCALAR_BYTES.get(elem);
      if (elemSize !== undefined) return skip(count * elemSize);
      if (elem !== 8 && elem !== 9) throw new Error('bad array elem');
      for (let i = 0; i < count; i++) skipValue(elem, depth + 1);
    };

    if (bytes(4).toString('ascii') !== 'GGUF') return undefined;
    if (u32() < 3) return undefined;
    u64(); // tensor count
    const kvCount = u64();
    if (kvCount > MAX_GGUF_HEADER_KEYS) return undefined;

    const readPositiveInt = (type: number): boolean => {
      switch (type) {
        case 0:
          return bytes(1).readUInt8(0) > 0;
        case 1:
          return bytes(1).readInt8(0) > 0;
        case 2:
          return bytes(2).readUInt16LE(0) > 0;
        case 3:
          return bytes(2).readInt16LE(0) > 0;
        case 4:
          return bytes(4).readUInt32LE(0) > 0;
        case 5:
          return bytes(4).readInt32LE(0) > 0;
        case 10:
          return bytes(8).readBigUInt64LE(0) > 0n;
        case 11:
          return bytes(8).readBigInt64LE(0) > 0n;
        default:
          skipValue(type);
          return false;
      }
    };

    const meta: GgufDraftMetadata = {};
    for (let i = 0; i < kvCount; i++) {
      const key = str();
      const type = u32();
      if (type === 8 && key === 'general.architecture') {
        meta.architecture = str();
        if (meta.architecture !== 'dflash') break;
      } else if (key === 'dflash.dspark.markov_rank') {
        meta.hasMarkovRank = readPositiveInt(type);
      } else if (key === 'dflash.has_markov_context') {
        if (type === 7) {
          meta.hasMarkovRank = bytes(1)[0] !== 0 || meta.hasMarkovRank === true;
        } else {
          skipValue(type);
        }
      } else if (type === 8 && key === 'tokenizer.ggml.pre') {
        meta.tokenizerPre = str();
      } else if (type === 9 && key === 'dflash.target_layers') {
        const elem = u32();
        const count = u64();
        const elemSize = GGUF_SCALAR_BYTES.get(elem);
        if (elemSize !== undefined) {
          skip(count * elemSize);
        } else if (elem === 8 || elem === 9) {
          for (let j = 0; j < count; j++) skipValue(elem, 1);
        } else {
          throw new Error('bad array elem');
        }
        meta.hasTargetLayers = (elem === 4 || elem === 5 || elem === 10) && count > 0;
      } else {
        skipValue(type);
      }
      if (
        meta.architecture === 'dflash' &&
        meta.hasMarkovRank === true &&
        meta.tokenizerPre === 'inkling2' &&
        meta.hasTargetLayers === true
      ) {
        break;
      }
    }
    return meta;
  } catch {
    return undefined;
  } finally {
    try {
      closeSync(fd);
    } catch {
      // ignore close errors
    }
  }
}

/**
 * True when `path` is a DSpark GGUF companion for an Inkling2 target:
 * matches the native Rust check (`general.architecture == "dflash"`,
 * positive `dflash.dspark.markov_rank`, `tokenizer.ggml.pre == "inkling2"`,
 * and a non-empty integer `dflash.target_layers` array).
 */
export function isInkling2DSparkGguf(path: string): boolean {
  if (!regularFile(path)) return false;
  const meta = readGgufDraftMetadataSync(path);
  return (
    meta?.architecture === 'dflash' &&
    meta.hasMarkovRank === true &&
    meta.tokenizerPre === 'inkling2' &&
    meta.hasTargetLayers === true
  );
}

/**
 * True when `path` is a colocated Inkling2 `mtp.safetensors` DSpark draft paired
 * with a sibling `config.json` declaring a valid `mtp_config` (positive
 * `markov_rank` and non-empty `target_layer_ids`).
 */
export function isInkling2MtpSafetensors(path: string): boolean {
  if (!regularFile(path)) return false;
  const configPath = join(dirname(path), 'config.json');
  if (!regularFile(configPath)) return false;
  try {
    const config = JSON.parse(readFileSync(configPath, 'utf8')) as {
      mtp_config?: {
        markov_rank?: unknown;
        target_layer_ids?: unknown;
      };
    } | null;
    const mtp = config?.mtp_config;
    return (
      typeof mtp?.markov_rank === 'number' &&
      Number.isInteger(mtp.markov_rank) &&
      mtp.markov_rank > 0 &&
      Array.isArray(mtp.target_layer_ids) &&
      mtp.target_layer_ids.length > 0 &&
      mtp.target_layer_ids.every((v) => typeof v === 'number' && Number.isInteger(v) && v >= 0)
    );
  } catch {
    return false;
  }
}

/**
 * Discover a colocated DSpark companion (`mtp.safetensors` paired with
 * `config.json` `mtp_config`, or `dspark-*.gguf` carrying `dflash` + Inkling2
 * metadata) inside an Inkling2 model's directory.
 */
export function findInkling2DSparkDraft(modelPath: string): string | undefined {
  const isGguf = modelPath.toLowerCase().endsWith('.gguf');
  let resolved = modelPath;
  try {
    resolved = realpathSync(modelPath);
  } catch {
    // Unresolvable path: fall back to lexical-only lookup.
  }
  const modelDir = isGguf ? dirname(modelPath) : modelPath;
  const resolvedDir = isGguf ? dirname(resolved) : resolved;
  const dirs = resolvedDir !== modelDir ? [modelDir, resolvedDir] : [modelDir];

  for (const dir of dirs) {
    if (!isGguf) {
      const mtpPath = join(dir, 'mtp.safetensors');
      if (isInkling2MtpSafetensors(mtpPath)) return mtpPath;
    }
    try {
      const candidates = readdirSync(dir, { withFileTypes: true })
        .filter((entry) => direntKind(dir, entry) === 'file' && /^dspark-.*\.gguf$/i.test(entry.name))
        .sort((a, b) => a.name.localeCompare(b.name));
      for (const candidate of candidates) {
        const candidatePath = join(dir, candidate.name);
        if (isInkling2DSparkGguf(candidatePath)) return candidatePath;
      }
    } catch {
      // An absent/unreadable directory leaves ordinary target loading available.
    }
    if (isGguf) {
      const mtpPath = join(dir, 'mtp.safetensors');
      if (isInkling2MtpSafetensors(mtpPath)) return mtpPath;
    }
  }
  return undefined;
}

function regularFile(path: string): boolean {
  try {
    const stat = statSync(path);
    return stat.isFile() && stat.size > 0;
  } catch {
    return false;
  }
}

/**
 * Sync counterpart of `resolveDirentKind` in `model-discovery.ts`: a Dirent
 * reports the link itself, never the target, so a symlinked companion directory
 * reads as neither file nor dir and would be silently skipped. `statSync`
 * follows the link and classifies what it points at; a dangling/unreadable link
 * resolves to `'other'` (a broken link admits nothing), and non-symlink entries
 * keep their `Dirent` answer unchanged.
 */
function direntKind(dir: string, entry: Dirent): 'file' | 'dir' | 'other' {
  if (!entry.isSymbolicLink()) {
    if (entry.isFile()) return 'file';
    if (entry.isDirectory()) return 'dir';
    return 'other';
  }
  try {
    const resolved = statSync(join(dir, entry.name));
    if (resolved.isFile()) return 'file';
    if (resolved.isDirectory()) return 'dir';
    return 'other';
  } catch {
    return 'other';
  }
}

function readDraftConfigSync(dirPath: string): unknown {
  const configPath = join(dirPath, 'config.json');
  if (!regularFile(configPath)) return undefined;
  try {
    return JSON.parse(readFileSync(configPath, 'utf8')) as unknown;
  } catch {
    return undefined;
  }
}

function isHy4Dfly2Config(config: unknown): boolean {
  if (typeof config !== 'object' || config === null || Array.isArray(config)) return false;
  const record = config as { architectures?: unknown; model_type?: unknown };
  return (
    (Array.isArray(record.architectures) && record.architectures.includes('HY4DFlyDraftModel')) ||
    record.model_type === 'hy4_angelspec_draft'
  );
}

/** True when a parsed `config.json` belongs to a standalone speculative draft checkpoint, never a chat model. */
export function isDraftOnlyConfig(config: unknown): boolean {
  if (typeof config !== 'object' || config === null || Array.isArray(config)) return false;
  const record = config as { architectures?: unknown };
  return (
    (Array.isArray(record.architectures) && record.architectures.includes('DFlash2DraftModel')) ||
    isHy4Dfly2Config(config)
  );
}

/**
 * True when `dirPath` holds a readable `config.json` for a draft-only checkpoint.
 * Returns `false` on missing files or I/O errors so `EACCES` still reaches
 * `detectModelType` and discovery's `onEntryFailure` reporting.
 */
export function isDraftOnlyDirectory(dirPath: string): boolean {
  return isDraftOnlyConfig(readDraftConfigSync(dirPath));
}

/** Draft-only directories must never appear in a chat-model picker. */
export function isDFlash2DraftDirectory(path: string): boolean {
  const config = readDraftConfigSync(path) as { architectures?: unknown } | undefined;
  return Array.isArray(config?.architectures) && config.architectures.includes('DFlash2DraftModel');
}

function isSafeRelativeShard(relPath: string): boolean {
  if (relPath.length === 0 || relPath.includes('\\') || relPath.includes('\0') || relPath.startsWith('/')) {
    return false;
  }
  if (
    relPath.length >= 2 &&
    relPath[1] === ':' &&
    ((relPath[0]! >= 'a' && relPath[0]! <= 'z') || (relPath[0]! >= 'A' && relPath[0]! <= 'Z'))
  ) {
    return false;
  }
  for (const segment of relPath.split('/')) {
    if (segment === '' || segment === '.' || segment === '..') return false;
  }
  return true;
}

function hasIndexedSafetensorsSync(dirPath: string): boolean {
  const indexPath = join(dirPath, 'model.safetensors.index.json');
  if (!regularFile(indexPath)) return false;
  try {
    const parsed = JSON.parse(readFileSync(indexPath, 'utf8')) as unknown;
    if (!isPlainObject(parsed) || !isPlainObject(parsed.weight_map)) return false;
    const shards = new Set<string>();
    for (const value of Object.values(parsed.weight_map)) {
      if (typeof value !== 'string' || !isSafeRelativeShard(value)) return false;
      shards.add(value);
    }
    if (shards.size === 0) return false;
    for (const shard of shards) {
      if (!regularFile(join(dirPath, shard))) return false;
    }
    return true;
  } catch {
    return false;
  }
}

/** Cheap completeness check; the native loader validates tensor shapes and target compatibility. */
export function isDFlash2Companion(path: string): boolean {
  return (
    isDFlash2DraftDirectory(path) && (regularFile(join(path, 'model.safetensors')) || hasIndexedSafetensorsSync(path))
  );
}

/** True when `dirPath` holds a Hy4-flash DFly2 draft `config.json` (`HY4DFlyDraftModel` / `hy4_angelspec_draft`). */
export function isHy4Dfly2DraftDirectory(dirPath: string): boolean {
  return isHy4Dfly2Config(readDraftConfigSync(dirPath));
}

/** Cheap completeness check for a Hy4-flash DFly2 companion; the native loader validates tensor shapes and target compatibility. */
export function isHy4Dfly2Companion(dirPath: string): boolean {
  return isHy4Dfly2DraftDirectory(dirPath) && regularFile(join(dirPath, 'model.safetensors'));
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function hasDFlash2ConfigObject(path: string): boolean {
  const config = readDraftConfigSync(path);
  return isPlainObject(config) && isPlainObject(config.dflash_config);
}

/**
 * Whether `dirPath` is a complete speculative draft companion for `modelType`
 * (or any supported companion family when `modelType` is omitted). When
 * `companionRepo` names a released `qwen4_exp` companion (`QWEN4_35B_DFLASH2`
 * or `QWEN38_FLASH_NEXT_DFLASH2`), enforces its target-specific geometry so
 * Flash-Next (2560x48 non-causal) and Qwen4-35B-A3B (2048x40 causal) drafts
 * never satisfy each other.
 */
export function isDraftCompanion(dirPath: string, modelType?: string, companionRepo?: string): boolean {
  if (modelType === 'hy_v4_flash') return isHy4Dfly2Companion(dirPath);
  if (modelType === 'qwen4_exp') {
    if (companionRepo === QWEN4_35B_DFLASH2.hfRepo) return isEmbeddedDFlash2Companion(dirPath, 'qwen4_35b');
    if (companionRepo === QWEN38_FLASH_NEXT_DFLASH2.hfRepo) {
      return isEmbeddedDFlash2Companion(dirPath, 'qwen4_flash_next');
    }
    return isDFlash2Companion(dirPath) && hasDFlash2ConfigObject(dirPath);
  }
  if (
    modelType === 'qwen3_5' ||
    modelType === 'qwen3_5_moe' ||
    modelType === 'inkling2' ||
    modelType === 'muse_glimmer'
  ) {
    return isDFlash2Companion(dirPath);
  }
  if (modelType === undefined) return isDFlash2Companion(dirPath) || isHy4Dfly2Companion(dirPath);
  return false;
}

const QWEN38_FLASH_NEXT_PATTERN = /(?:^|[-_.])qwen3[._-]8[-_.]flash[-_.]next(?:[-_.]|$)/i;
const QWEN4_35B_PATTERN = /(?:^|[-_.])qwen4[-_.]35b[-_.]a3b(?:[-_.]|$)/i;
const QUANT_SUBDIR_PATTERN =
  /^(?:UD-)?(?:(?:I?Q|TQ)[1-8](?:_[0-9A-Z]+)*|BF16|F16|F32|FP8(?:_[A-Z0-9]+)?|MXFP[48](?:_[A-Z0-9]+)?|NVFP4(?:_[A-Z0-9]+)?)$/i;

function hasMoeDFlash2Geometry(path: string): boolean {
  try {
    const config = JSON.parse(readFileSync(join(path, 'config.json'), 'utf8')) as {
      hidden_size?: unknown;
      num_target_layers?: unknown;
      is_causal?: unknown;
    } | null;
    return config?.hidden_size === 2048 && config.num_target_layers === 40 && config.is_causal !== true;
  } catch {
    return false;
  }
}

function hasInkling2DFlash2Geometry(path: string): boolean {
  try {
    const config = JSON.parse(readFileSync(join(path, 'config.json'), 'utf8')) as {
      hidden_size?: unknown;
      num_target_layers?: unknown;
    } | null;
    return config?.hidden_size === 2304 && config.num_target_layers === 48;
  } catch {
    return false;
  }
}

function parseOptionalLayerCount(value: unknown): { valid: true; value: number | undefined } | { valid: false } {
  if (value === undefined || value === null) return { valid: true, value: undefined };
  if (typeof value === 'number' && Number.isInteger(value) && value >= 0) return { valid: true, value };
  return { valid: false };
}

/**
 * Resolve `num_target_layers` matching Rust `DFlash2Config::from_raw`:
 * require `dflash_config` to be a non-null plain object, read both top-level
 * `num_target_layers` and nested `dflash_config.num_target_layers`, reject
 * malformed values or disagreement when both are present, and otherwise
 * return whichever is set.
 */
function resolveDFlash2NumTargetLayers(
  record: Record<string, unknown>,
): { valid: true; value: number | undefined } | { valid: false } {
  const top = parseOptionalLayerCount(record.num_target_layers);
  if (!top.valid) return { valid: false };
  if (!isPlainObject(record.dflash_config)) {
    return { valid: false };
  }
  const parsedNested = parseOptionalLayerCount(record.dflash_config.num_target_layers);
  if (!parsedNested.valid) return { valid: false };
  const nested = parsedNested.value;
  if (top.value !== undefined && nested !== undefined && top.value !== nested) {
    return { valid: false };
  }
  return { valid: true, value: nested ?? top.value };
}

function hasQwen4DFlash2Geometry(
  path: string,
  expected: { hiddenSize: number; numTargetLayers: number; causal: boolean },
): boolean {
  const config = readDraftConfigSync(path);
  if (typeof config !== 'object' || config === null || Array.isArray(config)) return false;
  const record = config as Record<string, unknown>;
  if (!Array.isArray(record.architectures) || !record.architectures.includes('DFlash2DraftModel')) return false;
  if (record.hidden_size !== expected.hiddenSize) return false;
  if (record.is_causal !== undefined && typeof record.is_causal !== 'boolean') return false;
  if ((record.is_causal === true) !== expected.causal) return false;
  const targetLayers = resolveDFlash2NumTargetLayers(record);
  if (!targetLayers.valid) return false;
  return targetLayers.value === undefined || targetLayers.value === expected.numTargetLayers;
}

function hasQwen4FlashNextDFlash2Geometry(path: string): boolean {
  return hasQwen4DFlash2Geometry(path, { hiddenSize: 2560, numTargetLayers: 48, causal: false });
}

function hasQwen435BDFlash2Geometry(path: string): boolean {
  return hasQwen4DFlash2Geometry(path, { hiddenSize: 2048, numTargetLayers: 40, causal: true });
}

function isEmbeddedDFlash2Companion(
  path: string,
  requiredGeometry: 'none' | 'moe' | 'inkling2' | 'qwen4_flash_next' | 'qwen4_35b',
): boolean {
  if (!isDFlash2Companion(path)) return false;
  if (requiredGeometry === 'moe') return hasMoeDFlash2Geometry(path);
  if (requiredGeometry === 'inkling2') return hasInkling2DFlash2Geometry(path);
  if (requiredGeometry === 'qwen4_flash_next') return hasQwen4FlashNextDFlash2Geometry(path);
  if (requiredGeometry === 'qwen4_35b') return hasQwen435BDFlash2Geometry(path);
  return true;
}

function splitNameTokens(name: string): string[] {
  const tokens: string[] = [];
  let start = -1;
  for (let i = 0; i <= name.length; i++) {
    const ch = i < name.length ? name[i]! : '-';
    const isSep = ch === '-' || ch === '_' || ch === '.';
    if (isSep) {
      if (start >= 0) {
        tokens.push(name.slice(start, i).toLowerCase());
        start = -1;
      }
    } else if (start < 0) {
      start = i;
    }
  }
  return tokens;
}

function matchMuseGlimmer15Variant(name: string): 'base' | 'int4' | 'nvfp4' | undefined {
  const tokens = splitNameTokens(name);
  if (tokens.includes('assistant') || tokens.includes('dflash') || tokens.includes('dflash2')) {
    return undefined;
  }
  let matchedAt = -1;
  for (let i = 0; i + 4 < tokens.length; i++) {
    if (
      tokens[i] === 'muse' &&
      tokens[i + 1] === 'glimmer' &&
      tokens[i + 2] === '1' &&
      tokens[i + 3] === '5' &&
      tokens[i + 4] === '30b'
    ) {
      matchedAt = i;
      break;
    }
  }
  if (matchedAt < 0) return undefined;
  const tail = tokens.slice(matchedAt + 5);
  if (tail.includes('nvfp4')) return 'nvfp4';
  if (tail.includes('int4')) return 'int4';
  return 'base';
}

const HY40_FLASH_TARGET_PATTERN = /(?:^|[-_.])hy(?:_?v)?4(?:[._]0+)?[-_.]?flash(?:[-_.]|$)/i;
const HY4_NON40_FLASH_TARGET_PATTERN = /(?:^|[-_.])hy(?:_?v)?4[._]0*[1-9]\d*[-_.]?flash(?:[-_.]|$)/i;

function classifyHy4FlashTargetName(name: string): boolean | undefined {
  if (HY4_NON40_FLASH_TARGET_PATTERN.test(name)) return false;
  if (HY40_FLASH_TARGET_PATTERN.test(name)) return true;
  return undefined;
}

function isHy40FlashTarget(modelPath: string): boolean {
  const isGguf = modelPath.toLowerCase().endsWith('.gguf');
  let resolved: string | undefined;
  try {
    const real = realpathSync(modelPath);
    if (real !== modelPath) resolved = real;
  } catch {
    // Lexical-only path when target does not exist on disk.
  }
  const resolveVerdict = (names: string[]): boolean | undefined => {
    let sawTrue = false;
    for (const name of names) {
      const verdict = classifyHy4FlashTargetName(name);
      if (verdict === false) return false;
      if (verdict === true) sawTrue = true;
    }
    return sawTrue ? true : undefined;
  };
  if (isGguf) {
    const fileNames = [basename(modelPath)];
    if (resolved !== undefined) fileNames.push(basename(resolved));
    const fileVerdict = resolveVerdict(fileNames);
    if (fileVerdict !== undefined) return fileVerdict;
    const dirNames = [basename(dirname(modelPath))];
    if (resolved !== undefined) dirNames.push(basename(dirname(resolved)));
    return resolveVerdict(dirNames) === true;
  }
  const dirNames = [basename(modelPath)];
  if (resolved !== undefined) dirNames.push(basename(resolved));
  return resolveVerdict(dirNames) === true;
}

/**
 * Shared DFlash2 companion metadata for a released target model, or `undefined`
 * when `modelPath`/`modelType` does not name a released target with a shared
 * companion.
 */
export function draftCompanionForModel(modelPath: string, modelType: string): DraftCompanion | undefined {
  const isGguf = modelPath.toLowerCase().endsWith('.gguf');
  const modelDir = isGguf ? dirname(modelPath) : modelPath;
  const matchesTarget = (pattern: RegExp): boolean =>
    pattern.test(basename(modelPath)) || (isGguf && pattern.test(basename(modelDir)));

  if (modelType === 'qwen3_5') {
    return matchesTarget(/(?:^|[-_.])qwen3[._-]8[-_.]27b(?:[-_.]|$)/i) ? QWEN38_DFLASH2 : undefined;
  }
  if (modelType === 'qwen3_5_moe') {
    return matchesTarget(/(?:^|[-_.])qwen3[._-]6[-_.]35b[-_.]a3b(?:[-_.]|$)/i) ? QWEN36_MOE_DFLASH2 : undefined;
  }
  if (modelType === 'inkling2') {
    return matchesTarget(/(?:^|[-_.])inkling[-_.]?2[-_.]mini(?:[-_.]|$)/i) ? INKLING2_DFLASH2 : undefined;
  }
  if (modelType === 'muse_glimmer') {
    const variant =
      matchMuseGlimmer15Variant(basename(modelPath)) ??
      (isGguf ? matchMuseGlimmer15Variant(basename(modelDir)) : undefined);
    if (variant === 'nvfp4') return MUSE_GLIMMER_15_NVFP4_ASSISTANT;
    if (variant === 'int4') return MUSE_GLIMMER_15_INT4_ASSISTANT;
    if (variant === 'base') return MUSE_GLIMMER_15_ASSISTANT;
    return undefined;
  }
  if (modelType === 'qwen4_exp') {
    const matchesQwen4Target = (pattern: RegExp): boolean =>
      matchesTarget(pattern) ||
      (isGguf && !regularFile(join(modelDir, 'config.json')) && pattern.test(basename(dirname(modelDir))));
    if (matchesQwen4Target(QWEN38_FLASH_NEXT_PATTERN)) {
      return QWEN38_FLASH_NEXT_DFLASH2;
    }
    if (matchesQwen4Target(QWEN4_35B_PATTERN)) {
      return QWEN4_35B_DFLASH2;
    }
    return undefined;
  }
  if (modelType === 'hy_v4_flash') {
    return isHy40FlashTarget(modelPath) ? HY4_FLASH_DFLY2_B6 : undefined;
  }
  return undefined;
}

function findHy4Dfly2InRoot(root: string, slug: string): string | undefined {
  try {
    const candidates = readdirSync(root, { withFileTypes: true })
      .filter((entry) => direntKind(root, entry) === 'dir' && entry.name.toLowerCase() === slug)
      .sort((a, b) => a.name.localeCompare(b.name));
    for (const candidate of candidates) {
      const path = join(root, candidate.name);
      if (isHy4Dfly2Companion(path)) return path;
    }
  } catch {
    // An absent/unreadable companion leaves ordinary target loading available.
  }
  return undefined;
}

/**
 * Discover a Hy4-flash DFly2-B6 companion (`HY4DFlyDraftModel` /
 * `hy4_angelspec_draft`).
 *
 * Precedence:
 *   1. Colocated `<modelDir>/draft/` (and `<resolvedDir>/draft/` via `realpathSync`),
 *   2. Case-insensitive `hy4-flash-dfly2-b6` directory (following symlinks) when
 *      `modelPath` names a Hy4-flash target, across deduplicated roots
 *      (`modelsDir`, `modelDir`, `dirname(modelDir)`, `resolvedDir`,
 *      `dirname(resolvedDir)`). Does NOT gate sibling search on `config.json`
 *      because Hy4-flash GGUF directories are configless and may be symlinked.
 */
export function findHy4Dfly2Draft(modelPath: string, modelsDir?: string): string | undefined {
  const isGguf = modelPath.toLowerCase().endsWith('.gguf');
  let resolved = modelPath;
  try {
    resolved = realpathSync(modelPath);
  } catch {
    // Unresolvable path: fall back to lexical-only lookup.
  }
  const modelDir = isGguf ? dirname(modelPath) : modelPath;
  const resolvedDir = isGguf ? dirname(resolved) : resolved;

  const embedded = join(modelDir, 'draft');
  if (isHy4Dfly2Companion(embedded)) return embedded;
  if (resolvedDir !== modelDir) {
    const resolvedEmbedded = join(resolvedDir, 'draft');
    if (isHy4Dfly2Companion(resolvedEmbedded)) return resolvedEmbedded;
  }

  const companion = draftCompanionForModel(modelPath, 'hy_v4_flash');
  if (companion === undefined) return undefined;
  const slug = companion.hfRepo.split('/')[1].toLowerCase();

  const rawRoots = [
    ...(modelsDir !== undefined ? [modelsDir] : []),
    modelDir,
    dirname(modelDir),
    resolvedDir,
    dirname(resolvedDir),
  ];
  const seenRoots = new Set<string>();
  for (const root of rawRoots) {
    let key = root;
    try {
      key = realpathSync(root);
    } catch {
      // Keep lexical key when realpath is unavailable.
    }
    if (seenRoots.has(key)) continue;
    seenRoots.add(key);
    const found = findHy4Dfly2InRoot(root, slug);
    if (found !== undefined) return found;
  }
  return undefined;
}

function findDFlash2InRoot(
  root: string,
  slug: string,
  requiredGeometry: 'none' | 'moe' | 'inkling2' | 'qwen4_flash_next' | 'qwen4_35b' = 'none',
): string | undefined {
  try {
    const candidates = readdirSync(root, { withFileTypes: true })
      .filter((entry) => direntKind(root, entry) === 'dir' && entry.name.toLowerCase() === slug)
      .sort((a, b) => a.name.localeCompare(b.name));
    for (const candidate of candidates) {
      const path = join(root, candidate.name);
      if (isEmbeddedDFlash2Companion(path, requiredGeometry)) return path;
    }
  } catch {
    // An absent/unreadable companion leaves ordinary target loading available.
  }
  return undefined;
}

function dedupeKey(path: string): string {
  try {
    return realpathSync(path);
  } catch {
    return path;
  }
}

/**
 * Discover a Qwen3.8-Flash-Next or Qwen4-35B-A3B (`qwen4_exp`) DFlash2 companion.
 *
 * Handles configless quant-subfolder GGUF layouts
 * (`.../qwen3.8-flash-next-gguf/UD-Q4_K_XL/Qwen3.8-Flash-Next-*.gguf`,
 * `.../qwen4-35b-a3b-gguf/UD-Q4_K_XL/Qwen4-35B-A3B-*.gguf`),
 * symlinked repository directories (including self-symlinks via strictly
 * non-recursive directory scans and `realpathSync` root deduplication),
 * and standard repository/directory targets without ever wandering above a
 * bare flat `modelsDir` store for standalone `.gguf` files.
 */
function findQwen4DFlash2Draft(modelPath: string, modelsDir?: string): string | undefined {
  const isGguf = modelPath.toLowerCase().endsWith('.gguf');
  let resolved = modelPath;
  try {
    resolved = realpathSync(modelPath);
  } catch {
    // Unresolvable path: fall back to lexical-only lookup.
  }
  const modelDir = isGguf ? dirname(modelPath) : modelPath;
  const resolvedDir = isGguf ? dirname(resolved) : resolved;
  const modelDirHasConfig = regularFile(join(modelDir, 'config.json'));
  const resolvedDirHasConfig = regularFile(join(resolvedDir, 'config.json'));
  const companion = draftCompanionForModel(modelPath, 'qwen4_exp');
  const targetPattern =
    companion === QWEN4_35B_DFLASH2
      ? QWEN4_35B_PATTERN
      : companion === QWEN38_FLASH_NEXT_DFLASH2
        ? QWEN38_FLASH_NEXT_PATTERN
        : undefined;
  const companionGeometry: 'qwen4_flash_next' | 'qwen4_35b' | undefined =
    companion === QWEN4_35B_DFLASH2
      ? 'qwen4_35b'
      : companion === QWEN38_FLASH_NEXT_DFLASH2
        ? 'qwen4_flash_next'
        : undefined;
  const shardMatches = isGguf && targetPattern !== undefined && targetPattern.test(basename(modelPath));

  const quantRepoDirFor = (dir: string, hasConfig: boolean): string | undefined => {
    if (!isGguf || hasConfig) return undefined;
    const parent = dirname(dir);
    if (parent === dir) return undefined;
    if (
      (targetPattern !== undefined && targetPattern.test(basename(parent))) ||
      regularFile(join(parent, 'config.json')) ||
      (shardMatches && QUANT_SUBDIR_PATTERN.test(basename(dir)))
    ) {
      return parent;
    }
    return undefined;
  };

  const lexicalRepoDir = quantRepoDirFor(modelDir, modelDirHasConfig);
  const resolvedRepoDir =
    quantRepoDirFor(resolvedDir, resolvedDirHasConfig) ??
    (lexicalRepoDir !== undefined && !resolvedDirHasConfig && dirname(resolvedDir) !== resolvedDir
      ? dirname(resolvedDir)
      : undefined);

  // Check colocated `draft/` in `<modelDir>/draft/`, `<resolvedDir>/draft/`,
  // and (for quant subfolders) `<repoDir>/draft/` / `<resolvedRepoDir>/draft/`.
  // Whenever the target identifies a released Qwen4 checkpoint (`Qwen3.8-Flash-Next`
  // or `Qwen4-35B-A3B`), enforce its target-specific geometry (`2560x48` non-causal
  // vs `2048x(null|40)` causal) for ALL embedded `draft/` candidates (directory
  // targets, configured repos, and configless GGUFs alike) so an incompatible
  // Flash-Next draft inside a Qwen4-35B-A3B folder never hijacks or suppresses the
  // RadixArk companion. Renamed directory/configured targets without a released
  // companion name still accept any valid embedded DFlash2 draft.
  const embeddedDirs: Array<{ dir: string; hasConfig: boolean }> = [
    { dir: modelDir, hasConfig: modelDirHasConfig },
    ...(resolvedDir !== modelDir ? [{ dir: resolvedDir, hasConfig: resolvedDirHasConfig }] : []),
    ...(lexicalRepoDir !== undefined
      ? [{ dir: lexicalRepoDir, hasConfig: regularFile(join(lexicalRepoDir, 'config.json')) }]
      : []),
    ...(resolvedRepoDir !== undefined && resolvedRepoDir !== lexicalRepoDir
      ? [{ dir: resolvedRepoDir, hasConfig: regularFile(join(resolvedRepoDir, 'config.json')) }]
      : []),
  ];
  const seenEmbedded = new Set<string>();
  for (const { dir, hasConfig } of embeddedDirs) {
    const key = dedupeKey(dir);
    if (seenEmbedded.has(key)) continue;
    seenEmbedded.add(key);
    const candidate = join(dir, 'draft');
    const requiredGeometry = companionGeometry ?? (!isGguf || hasConfig ? 'none' : undefined);
    if (requiredGeometry !== undefined && isEmbeddedDFlash2Companion(candidate, requiredGeometry)) {
      return candidate;
    }
  }

  if (companion === undefined || targetPattern === undefined) return undefined;
  const slug = companion.hfRepo.split('/')[1].toLowerCase();

  const isModelDirRepo = !isGguf || modelDirHasConfig || targetPattern.test(basename(modelDir));
  const isResolvedDirRepo =
    !isGguf || resolvedDirHasConfig || targetPattern.test(basename(resolvedDir)) || isModelDirRepo;

  const rawRoots: string[] = [];
  if (modelsDir !== undefined) {
    rawRoots.push(modelsDir);
    // Keep an explicit modelsDir authoritative for lexical paths (matching
    // `findDFlash2Draft`), while still searching resolved symlink targets
    // whose canonical directories live outside the lexical tree.
    if (isGguf) {
      if (dedupeKey(resolvedDir) !== dedupeKey(modelDir)) {
        rawRoots.push(resolvedDir);
      }
      if (isResolvedDirRepo && dedupeKey(dirname(resolvedDir)) !== dedupeKey(dirname(modelDir))) {
        rawRoots.push(dirname(resolvedDir));
      }
      if (resolvedRepoDir !== undefined) {
        if (lexicalRepoDir === undefined || dedupeKey(resolvedRepoDir) !== dedupeKey(lexicalRepoDir)) {
          rawRoots.push(resolvedRepoDir);
        }
        if (
          lexicalRepoDir === undefined ||
          dedupeKey(dirname(resolvedRepoDir)) !== dedupeKey(dirname(lexicalRepoDir))
        ) {
          rawRoots.push(dirname(resolvedRepoDir));
        }
      }
    } else {
      if (dedupeKey(resolvedDir) !== dedupeKey(modelDir)) {
        rawRoots.push(resolvedDir);
      }
      if (dedupeKey(dirname(resolvedDir)) !== dedupeKey(dirname(modelDir))) {
        rawRoots.push(dirname(resolvedDir));
      }
    }
  } else if (isGguf) {
    rawRoots.push(modelDir);
    if (isModelDirRepo) rawRoots.push(dirname(modelDir));
    if (lexicalRepoDir !== undefined) {
      rawRoots.push(lexicalRepoDir, dirname(lexicalRepoDir));
    }
    rawRoots.push(resolvedDir);
    if (isResolvedDirRepo) rawRoots.push(dirname(resolvedDir));
    if (resolvedRepoDir !== undefined) {
      rawRoots.push(resolvedRepoDir, dirname(resolvedRepoDir));
    }
  } else {
    rawRoots.push(dirname(modelDir), resolvedDir, dirname(resolvedDir));
  }

  const seenRoots = new Set<string>();
  for (const root of rawRoots) {
    const key = dedupeKey(root);
    if (seenRoots.has(key)) continue;
    seenRoots.add(key);
    const found = findDFlash2InRoot(root, slug, companionGeometry);
    if (found !== undefined) return found;
  }
  return undefined;
}

/**
 * Prefer a target's explicit `draft/`, then its family's shared companion, and
 * for `inkling2` finally fall back to bundled DSpark (`mtp.safetensors` /
 * `dspark-*.gguf`). Shared pairing requires the released target name. Renamed
 * or fine-tuned targets can opt in with `draft/` or an explicit draftModelPath;
 * geometry compatibility alone does not establish a trained companion pairing.
 */
export function findDFlash2Draft(modelPath: string, modelType: string, modelsDir?: string): string | undefined {
  if (modelType === 'hy_v4_flash') return findHy4Dfly2Draft(modelPath, modelsDir);
  if (modelType === 'qwen4_exp') return findQwen4DFlash2Draft(modelPath, modelsDir);
  if (
    modelType !== 'qwen3_5' &&
    modelType !== 'qwen3_5_moe' &&
    modelType !== 'inkling2' &&
    modelType !== 'muse_glimmer'
  ) {
    return undefined;
  }
  const isGguf = modelPath.toLowerCase().endsWith('.gguf');
  // Discovery records the lexical symlink path, and the recorded model path
  // must stay lexical, so searches run against BOTH the lexical dir and the
  // symlink target's dir while return values keep the lexical spelling. A
  // companion beside the real GGUF is found either way; basename checks stay
  // lexical — a link named "qwen3.8-27b-*.gguf" is the caller's claim of
  // which family it wants, whatever the target file is called.
  let resolved = modelPath;
  try {
    resolved = realpathSync(modelPath);
  } catch {
    // Unresolvable path: fall back to lexical-only lookup rather than
    // disabling companion search.
  }
  const modelDir = isGguf ? dirname(modelPath) : modelPath;
  const resolvedDir = isGguf ? dirname(resolved) : resolved;
  // A standalone GGUF's directory can be a shared store, so its generic
  // `draft/` has no target ownership. MoE and Inkling2 discovery admit only
  // their released geometry there; repository and directory drafts remain explicit.
  const embeddedRequirement = (dir: string): 'none' | 'moe' | 'inkling2' => {
    if (!isGguf || regularFile(join(dir, 'config.json'))) return 'none';
    if (modelType === 'qwen3_5_moe') return 'moe';
    if (modelType === 'inkling2') return 'inkling2';
    return 'none';
  };
  const embedded = join(modelDir, 'draft');
  if (isEmbeddedDFlash2Companion(embedded, embeddedRequirement(modelDir))) return embedded;
  if (resolvedDir !== modelDir) {
    const resolvedEmbedded = join(resolvedDir, 'draft');
    if (isEmbeddedDFlash2Companion(resolvedEmbedded, embeddedRequirement(resolvedDir))) return resolvedEmbedded;
  }

  const companion = draftCompanionForModel(modelPath, modelType);
  if (companion !== undefined) {
    const slug = companion.hfRepo.split('/')[1].toLowerCase();
    const roots = modelsDir === undefined ? [isGguf ? modelDir : dirname(modelDir)] : [modelsDir];
    // The linked target's own directory and its parent get the same searches —
    // a companion shipped beside the real file attaches identically to a
    // linked entry.
    if (resolvedDir !== modelDir) {
      roots.push(resolvedDir);
      if (!isGguf) {
        // A symlinked model DIRECTORY resolves to the target itself: the
        // companion beside the real checkpoint lives in the target's parent,
        // which an explicit modelsDir must not suppress — callers pass the
        // symlink's store while the real dir can live outside it.
        const resolvedParent = dirname(resolvedDir);
        if (!roots.includes(resolvedParent)) roots.push(resolvedParent);
      }
    }
    // A sibling config identifies a downloaded model repository. Its parent
    // can hold the shared companion; a standalone GGUF's containing directory
    // is already the model store, so do not search above it. An explicit store
    // always takes precedence over this repository inference.
    if (modelsDir === undefined && isGguf && regularFile(join(modelDir, 'config.json'))) {
      roots.push(dirname(modelDir));
    }
    // The resolved repo parent is searched even with an explicit store: a
    // symlinked GGUF's target legitimately lives outside `modelsDir`, matching
    // the resolved-dir branch above for directory targets. The config.json
    // sibling check still confines the inference to real repositories.
    if (isGguf && resolvedDir !== modelDir && regularFile(join(resolvedDir, 'config.json'))) {
      const resolvedParent = dirname(resolvedDir);
      if (!roots.includes(resolvedParent)) roots.push(resolvedParent);
    }
    for (const root of roots) {
      try {
        const candidates = readdirSync(root, { withFileTypes: true })
          .filter((entry) => direntKind(root, entry) === 'dir' && entry.name.toLowerCase() === slug)
          .sort((a, b) => a.name.localeCompare(b.name));
        for (const candidate of candidates) {
          const path = join(root, candidate.name);
          if (isDFlash2Companion(path)) return path;
        }
      } catch {
        // An absent/unreadable companion leaves ordinary target loading available.
      }
    }
  }
  if (modelType === 'inkling2') return findInkling2DSparkDraft(modelPath);
  return undefined;
}

/**
 * Returns an auto-discovered Inkling-2-Mini DFlash2 companion ONLY when it
 * resides inside an external `modelsDir` outside the model's own directory and
 * parent directory (where native `Inkling2Model::load` already auto-discovers
 * `draft/`, sibling `inkling-2-mini-dflash2/`, and bundled DSpark with soft
 * fallback).
 */
export function findExternalInkling2DFlash2Draft(modelPath: string, modelsDir?: string): string | undefined {
  if (modelsDir === undefined) return undefined;
  const discovered = findDFlash2Draft(modelPath, 'inkling2', modelsDir);
  if (discovered === undefined || !isDFlash2Companion(discovered)) return undefined;
  const isGguf = modelPath.toLowerCase().endsWith('.gguf');
  const modelDir = isGguf ? dirname(modelPath) : modelPath;
  let resolved = modelPath;
  try {
    resolved = realpathSync(modelPath);
  } catch {
    // Keep lexical comparison when realpath is unavailable.
  }
  const resolvedDir = isGguf ? dirname(resolved) : resolved;
  let discoveredParent = dirname(discovered);
  try {
    discoveredParent = realpathSync(discoveredParent);
  } catch {
    // Keep lexical parent.
  }
  const nativeRoots = new Set<string>([modelDir, dirname(modelDir), resolvedDir, dirname(resolvedDir)]);
  for (const dir of Array.from(nativeRoots)) {
    try {
      nativeRoots.add(realpathSync(dir));
    } catch {
      // Ignore unresolvable paths.
    }
  }
  return nativeRoots.has(discoveredParent) ? undefined : discovered;
}

/**
 * Returns an auto-discovered external shared Hy4-flash DFly2-B6 companion in
 * `modelsDir` when `modelsDir` lies outside the model's native discovery roots
 * (`modelDir`, `dirname(modelDir)`, `resolvedDir`, `dirname(resolvedDir)`),
 * independently of whether a colocated `<modelDir>/draft/` exists.
 *
 * Native `HyV4FlashModel::load` tries colocated `<modelDir>/draft/` first and
 * soft-falls back to `autoDraftModelPath` if native validation rejects the
 * colocated draft (e.g. corrupt or target-incompatible weights).
 */
export function findExternalHy4Dfly2Draft(modelPath: string, modelsDir?: string): string | undefined {
  if (modelsDir === undefined) return undefined;
  const companion = draftCompanionForModel(modelPath, 'hy_v4_flash');
  if (companion === undefined) return undefined;
  const isGguf = modelPath.toLowerCase().endsWith('.gguf');
  const modelDir = isGguf ? dirname(modelPath) : modelPath;
  let resolved = modelPath;
  try {
    resolved = realpathSync(modelPath);
  } catch {
    // Keep lexical comparison when realpath is unavailable.
  }
  const resolvedDir = isGguf ? dirname(resolved) : resolved;
  let resolvedModelsDir = modelsDir;
  try {
    resolvedModelsDir = realpathSync(modelsDir);
  } catch {
    // Keep lexical modelsDir when realpath is unavailable.
  }
  const nativeRoots = new Set<string>([modelDir, dirname(modelDir), resolvedDir, dirname(resolvedDir)]);
  for (const dir of Array.from(nativeRoots)) {
    try {
      nativeRoots.add(realpathSync(dir));
    } catch {
      // Ignore unresolvable paths.
    }
  }
  if (nativeRoots.has(modelsDir) || nativeRoots.has(resolvedModelsDir)) return undefined;
  const slug = companion.hfRepo.split('/')[1].toLowerCase();
  return findHy4Dfly2InRoot(modelsDir, slug);
}

/**
 * Returns an auto-discovered external shared Qwen4 (`Qwen3.8-Flash-Next` /
 * `Qwen4-35B-A3B`) DFlash2 companion in `modelsDir` when `modelsDir` lies
 * outside the model's immediate native discovery roots (`modelDir`,
 * `dirname(modelDir)`, `resolvedDir`, `dirname(resolvedDir)`), independently
 * of whether a colocated `draft/` exists.
 *
 * Native `Qwen4ExpModel::load` tries colocated `draft/` first and soft-falls
 * back to `autoDraftModelPath` (or pure AR when residency/MTP gates reject it)
 * instead of hard-failing startup.
 */
export function findExternalQwen4DFlash2Draft(modelPath: string, modelsDir?: string): string | undefined {
  if (modelsDir === undefined) return undefined;
  const companion = draftCompanionForModel(modelPath, 'qwen4_exp');
  if (companion === undefined) return undefined;
  const isGguf = modelPath.toLowerCase().endsWith('.gguf');
  const modelDir = isGguf ? dirname(modelPath) : modelPath;
  let resolved = modelPath;
  try {
    resolved = realpathSync(modelPath);
  } catch {
    // Keep lexical comparison when realpath is unavailable.
  }
  const resolvedDir = isGguf ? dirname(resolved) : resolved;
  const resolvedModelsDir = dedupeKey(modelsDir);
  const nativeRoots = new Set<string>([modelDir, dirname(modelDir), resolvedDir, dirname(resolvedDir)]);
  for (const dir of Array.from(nativeRoots)) {
    nativeRoots.add(dedupeKey(dir));
  }
  if (nativeRoots.has(modelsDir) || nativeRoots.has(resolvedModelsDir)) return undefined;
  const slug = companion.hfRepo.split('/')[1].toLowerCase();
  const requiredGeometry = companion === QWEN4_35B_DFLASH2 ? 'qwen4_35b' : 'qwen4_flash_next';
  return findDFlash2InRoot(modelsDir, slug, requiredGeometry);
}
