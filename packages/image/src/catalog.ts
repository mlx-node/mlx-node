/**
 * The image models a models folder holds. Addon-free: the Control Panel and the inference host both read it.
 *
 * Qwen-Image-2.1 is several files from three repositories: its transformer, the Qwen3-VL text encoder and vision
 * projector, and the RGBA VAE and tokenizer. Each file is found by name in any folder of the models folder, at most
 * {@link MAX_DEPTH} folders down, so one download per repository and one hand-made folder both work.
 */
import type { BigIntStats } from 'node:fs';
import { open, readdir, readFile, stat } from 'node:fs/promises';
import { dirname, join } from 'node:path';

/** `create` draws from words, `edit` changes or combines pictures. */
export type ImageTask = 'create' | 'edit';

/** `fast` draws in 20 steps, `fine` in 40 steps. */
export type ImageSpeed = 'fast' | 'fine';

export const IMAGE_MODEL_NAMES = {
  create: 'Qwen-Image-2.1',
  edit: 'Qwen-Image-2.1',
} as const satisfies Record<ImageTask, string>;

export type ImageModelName = (typeof IMAGE_MODEL_NAMES)[ImageTask];

/** License metadata for a picture model. */
export interface ImageModelLicense {
  /** Official license agreement name. */
  readonly name: string;
  /** True when the model is restricted to non-commercial research or evaluation use. */
  readonly nonCommercial: boolean;
  /** Official license text URL. */
  readonly url: string;
  /** Attribution notice from the license agreement. */
  readonly attribution: string;
  /** Contact address for a separate commercial license. */
  readonly commercialContact: string;
}

/** License terms for picture models with special usage restrictions. */
export const IMAGE_MODEL_LICENSES: Readonly<Partial<Record<ImageModelName, ImageModelLicense>>> = {
  'Qwen-Image-2.1': {
    name: 'Qwen Research License Agreement',
    nonCommercial: true,
    url: 'https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE',
    attribution:
      'Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd. All Rights Reserved.',
    commercialContact: 'model-business@notice.qwencloud.com',
  },
};

/** License metadata for `name`, or undefined when the model has no special notice. */
export function imageModelLicense(name: string): ImageModelLicense | undefined {
  if (!Object.hasOwn(IMAGE_MODEL_LICENSES, name)) return undefined;
  return IMAGE_MODEL_LICENSES[name as ImageModelName];
}

/** Denoising steps of a run, by task and speed. */
export const IMAGE_STEPS = {
  create: { fast: 20, fine: 40 },
  edit: { fast: 20, fine: 40 },
} as const satisfies Record<ImageTask, Record<ImageSpeed, number>>;

/** Physical memory in GiB below which the model cannot run, even one stage at a time. */
export const IMAGE_MIN_MEMORY_GB = 16;

export const MAX_EDIT_IMAGES = 16;
export const MAX_INPUT_IMAGE_BYTES = 32 * 1024 * 1024;
export const MAX_TOTAL_INPUT_IMAGE_BYTES = 256 * 1024 * 1024;

/** The files an image model loads, by what they are. */
export type ImageFileRole = 'transformer' | 'textEncoder' | 'visionProjector' | 'vae' | 'tokenizer';

/** The files each task needs. */
export const IMAGE_TASK_ROLES = {
  create: ['transformer', 'textEncoder', 'vae', 'tokenizer'],
  edit: ['transformer', 'textEncoder', 'visionProjector', 'vae', 'tokenizer'],
} as const satisfies Record<ImageTask, readonly ImageFileRole[]>;

/** The path of each file found. `tokenizer` is a folder. */
export type ImageFiles = Partial<Record<ImageFileRole, string>>;

export interface DiscoveredImageModel {
  name: ImageModelName;
  kind: 'image';
  tasks: readonly ImageTask[];
  files: ImageFiles;
}

const MAX_DEPTH = 3;

/** Which file of an image model `name` is, when its name says so. */
export function imageFileRole(name: string): ImageFileRole | undefined {
  const file = name.toLowerCase();
  if (file.endsWith('.gguf')) {
    if (file.startsWith('qwen-image-2.1-')) return 'transformer';
    if (file.startsWith('qwen3-vl-8b-instruct-')) return 'textEncoder';
    return undefined;
  }
  return undefined;
}

const isProjector = (name: string): boolean =>
  name.toLowerCase().startsWith('mmproj') && name.toLowerCase().endsWith('.gguf');

const GGUF_HEADER_PROBE_BYTES = 64 * 1024;
const MAX_GGUF_KV_COUNT = 65536n;
const MAX_GGUF_ARRAY_DEPTH = 16;
const GGUF_TYPE_UINT32 = 4;
const GGUF_TYPE_INT32 = 5;
const GGUF_TYPE_BOOL = 7;
const GGUF_TYPE_STRING = 8;
const GGUF_TYPE_ARRAY = 9;
const GGUF_TYPE_UINT64 = 10;
const GGUF_TYPE_INT64 = 11;
const GGUF_SCALAR_BYTES = new Map<number, number>([
  [0, 1], // UINT8
  [1, 1], // INT8
  [2, 2], // UINT16
  [3, 2], // INT16
  [4, 4], // UINT32
  [5, 4], // INT32
  [6, 4], // FLOAT32
  [7, 1], // BOOL
  [10, 8], // UINT64
  [11, 8], // INT64
  [12, 8], // FLOAT64
]);

const utf8Decoder = new TextDecoder('utf-8', { fatal: true });

function readGgufIntScalar(buf: Buffer, offset: number, type: number): { value: number; next: number } | null {
  const len = buf.length;
  if (type === GGUF_TYPE_UINT32) {
    if (offset + 4 > len) return null;
    return { value: buf.readUInt32LE(offset), next: offset + 4 };
  }
  if (type === GGUF_TYPE_INT32) {
    if (offset + 4 > len) return null;
    const v = buf.readInt32LE(offset);
    return v >= 0 ? { value: v, next: offset + 4 } : null;
  }
  if (type === GGUF_TYPE_UINT64) {
    if (offset + 8 > len) return null;
    const v = buf.readBigUInt64LE(offset);
    return v <= BigInt(Number.MAX_SAFE_INTEGER) ? { value: Number(v), next: offset + 8 } : null;
  }
  if (type === GGUF_TYPE_INT64) {
    if (offset + 8 > len) return null;
    const v = buf.readBigInt64LE(offset);
    return v >= 0n && v <= BigInt(Number.MAX_SAFE_INTEGER) ? { value: Number(v), next: offset + 8 } : null;
  }
  return null;
}

function parseVisionProjectorGgufHeader(
  buf: Buffer,
  hitProbeLimit: boolean,
): { projectionDims: readonly number[] } | null {
  const len = buf.length;
  if (len < 24) return null;
  if (buf[0] !== 0x47 || buf[1] !== 0x47 || buf[2] !== 0x55 || buf[3] !== 0x46) return null;
  const version = buf.readUInt32LE(4);
  if (version !== 2 && version !== 3) return null;
  const tensorCount = buf.readBigUInt64LE(8);
  if (tensorCount === 0n) return null;
  const kvCount = buf.readBigUInt64LE(16);
  if (kvCount === 0n || kvCount > MAX_GGUF_KV_COUNT) return null;

  let offset = 24;
  const readU32 = (): number | null => {
    if (offset + 4 > len) return null;
    const value = buf.readUInt32LE(offset);
    offset += 4;
    return value;
  };
  const readU64 = (): bigint | null => {
    if (offset + 8 > len) return null;
    const value = buf.readBigUInt64LE(offset);
    offset += 8;
    return value;
  };
  const skip = (bytes: bigint): boolean => {
    if (bytes < 0n || bytes > BigInt(len - offset)) return false;
    offset += Number(bytes);
    return true;
  };
  const readString = (): { status: 'ok'; value: string } | { status: 'eof' } | { status: 'invalid' } => {
    const byteLen = readU64();
    if (byteLen === null) return { status: 'eof' };
    if (byteLen > BigInt(len - offset)) return { status: 'eof' };
    const count = Number(byteLen);
    try {
      const value = utf8Decoder.decode(buf.subarray(offset, offset + count));
      offset += count;
      return { status: 'ok', value };
    } catch {
      return { status: 'invalid' };
    }
  };
  const skipValue = (type: number, depth = 0): 'ok' | 'eof' | 'invalid' => {
    const scalarSize = GGUF_SCALAR_BYTES.get(type);
    if (scalarSize !== undefined) return skip(BigInt(scalarSize)) ? 'ok' : 'eof';
    if (type === GGUF_TYPE_STRING) {
      const byteLen = readU64();
      if (byteLen === null) return 'eof';
      return skip(byteLen) ? 'ok' : 'eof';
    }
    if (type !== GGUF_TYPE_ARRAY || depth >= MAX_GGUF_ARRAY_DEPTH) return 'invalid';
    const elemType = readU32();
    if (elemType === null) return 'eof';
    const count = readU64();
    if (count === null) return 'eof';
    const elemSize = GGUF_SCALAR_BYTES.get(elemType);
    if (elemSize !== undefined) return skip(count * BigInt(elemSize)) ? 'ok' : 'eof';
    if (elemType !== GGUF_TYPE_STRING && elemType !== GGUF_TYPE_ARRAY) return 'invalid';
    if (count > BigInt(len - offset)) return 'eof';
    for (let i = 0n; i < count; i += 1n) {
      const status = skipValue(elemType, depth + 1);
      if (status !== 'ok') return status;
    }
    return 'ok';
  };

  let seenClipArch = false;
  const projectionDims: number[] = [];
  for (let i = 0n; i < kvCount; i += 1n) {
    const key = readString();
    if (key.status !== 'ok') return key.status === 'eof' && hitProbeLimit && seenClipArch ? { projectionDims } : null;
    const valueType = readU32();
    if (valueType === null) return hitProbeLimit && seenClipArch ? { projectionDims } : null;

    if (key.value === 'general.architecture') {
      if (valueType !== GGUF_TYPE_STRING) return null;
      const arch = readString();
      if (arch.status !== 'ok' || arch.value !== 'clip') return null;
      seenClipArch = true;
    } else if (key.value === 'clip.has_vision_encoder') {
      if (valueType !== GGUF_TYPE_BOOL || offset + 1 > len) return null;
      if (buf[offset++] === 0) return null;
    } else if (key.value === 'clip.projector_type') {
      if (valueType !== GGUF_TYPE_STRING) return null;
      const projectorType = readString();
      if (projectorType.status !== 'ok' || projectorType.value !== 'qwen3vl_merger') return null;
    } else if (key.value === 'clip.vision.projection_dim') {
      const parsed = readGgufIntScalar(buf, offset, valueType);
      if (parsed === null) return null;
      offset = parsed.next;
      projectionDims.push(parsed.value);
    } else {
      const status = skipValue(valueType);
      if (status === 'invalid') return null;
      if (status === 'eof') return hitProbeLimit && seenClipArch ? { projectionDims } : null;
    }
  }
  return seenClipArch ? { projectionDims } : null;
}

/** Reads `qwen3vl.embedding_length` from a Qwen3-VL text-encoder GGUF header, or null if absent/unreadable. */
function readQwen3VlEmbeddingLengthHeader(buf: Buffer): number | null {
  const len = buf.length;
  if (len < 24) return null;
  if (buf[0] !== 0x47 || buf[1] !== 0x47 || buf[2] !== 0x55 || buf[3] !== 0x46) return null;
  const version = buf.readUInt32LE(4);
  if (version !== 2 && version !== 3) return null;
  const kvCount = buf.readBigUInt64LE(16);
  if (kvCount === 0n || kvCount > MAX_GGUF_KV_COUNT) return null;

  let offset = 24;
  const readU32 = (): number | null => {
    if (offset + 4 > len) return null;
    const v = buf.readUInt32LE(offset);
    offset += 4;
    return v;
  };
  const readU64 = (): bigint | null => {
    if (offset + 8 > len) return null;
    const v = buf.readBigUInt64LE(offset);
    offset += 8;
    return v;
  };
  const skip = (bytes: bigint): boolean => {
    if (bytes < 0n || bytes > BigInt(len - offset)) return false;
    offset += Number(bytes);
    return true;
  };
  const readString = (): string | null => {
    const byteLen = readU64();
    if (byteLen === null || byteLen > BigInt(len - offset)) return null;
    const count = Number(byteLen);
    try {
      const value = utf8Decoder.decode(buf.subarray(offset, offset + count));
      offset += count;
      return value;
    } catch {
      return null;
    }
  };
  const skipValue = (type: number, depth = 0): boolean => {
    const scalarSize = GGUF_SCALAR_BYTES.get(type);
    if (scalarSize !== undefined) return skip(BigInt(scalarSize));
    if (type === GGUF_TYPE_STRING) {
      const byteLen = readU64();
      return byteLen !== null && skip(byteLen);
    }
    if (type !== GGUF_TYPE_ARRAY || depth >= MAX_GGUF_ARRAY_DEPTH) return false;
    const elemType = readU32();
    const count = readU64();
    if (elemType === null || count === null) return false;
    const elemSize = GGUF_SCALAR_BYTES.get(elemType);
    if (elemSize !== undefined) return skip(count * BigInt(elemSize));
    if (elemType !== GGUF_TYPE_STRING && elemType !== GGUF_TYPE_ARRAY) return false;
    if (count > BigInt(len - offset)) return false;
    for (let i = 0n; i < count; i += 1n) {
      if (!skipValue(elemType, depth + 1)) return false;
    }
    return true;
  };

  for (let i = 0n; i < kvCount; i += 1n) {
    const key = readString();
    if (key === null) return null;
    const valueType = readU32();
    if (valueType === null) return null;
    if (key === 'qwen3vl.embedding_length') {
      const parsed = readGgufIntScalar(buf, offset, valueType);
      return parsed !== null && parsed.value > 0 ? parsed.value : null;
    }
    if (!skipValue(valueType)) return null;
  }
  return null;
}

const SCAN_CONCURRENCY = 16;
const MAX_PROBE_CACHE = 256;
const MAX_ROOT_CACHE = 32;

interface CachedEntry<T> {
  stamp: string;
  value: T;
}

interface WatchedPath {
  path: string;
  stamp: string;
}

interface RootScanCacheEntry {
  dirs: readonly WatchedPath[];
  files: readonly WatchedPath[];
  result: ImageFiles;
}

const projectorProbeCache = new Map<string, CachedEntry<{ projectionDims: readonly number[] } | null>>();
const embeddingLengthCache = new Map<string, CachedEntry<number | null>>();
const vaeConfigCache = new Map<string, CachedEntry<boolean>>();
const rootScanCache = new Map<string, RootScanCacheEntry>();

function cacheSet<K, V>(cache: Map<K, V>, key: K, value: V, maxSize: number): void {
  cache.delete(key);
  cache.set(key, value);
  while (cache.size > maxSize) {
    const oldest = cache.keys().next().value;
    if (oldest === undefined) break;
    cache.delete(oldest);
  }
}

function statStamp(info: BigIntStats): string {
  return `${info.dev}:${info.ino}:${info.size}:${info.mtimeNs}:${info.ctimeNs}:${info.mode}`;
}

async function pathStamp(path: string): Promise<string | null> {
  try {
    return statStamp(await stat(path, { bigint: true }));
  } catch {
    return null;
  }
}

function createLimiter(concurrency: number): <T>(task: () => Promise<T>) => Promise<T> {
  let active = 0;
  const queue: (() => void)[] = [];
  const runNext = (): void => {
    if (active >= concurrency) return;
    const next = queue.shift();
    if (next !== undefined) next();
  };
  return <T>(task: () => Promise<T>): Promise<T> =>
    new Promise<T>((resolvePromise, rejectPromise) => {
      const start = (): void => {
        active += 1;
        task().then(
          (value) => {
            active -= 1;
            runNext();
            resolvePromise(value);
          },
          (error: unknown) => {
            active -= 1;
            runNext();
            rejectPromise(error as Error);
          },
        );
      };
      if (active < concurrency) start();
      else queue.push(start);
    });
}

type GgufProbeResult =
  | { kind: 'ok'; buf: Buffer; hitProbeLimit: boolean; stamp: string }
  | { kind: 'absent' }
  | { kind: 'io-error'; error: unknown };

interface ProbeOutcome<T> {
  value: T | null;
  ioError: boolean;
  error?: unknown;
}

async function readGgufProbe(path: string): Promise<GgufProbeResult> {
  let fh;
  try {
    fh = await open(path, 'r');
  } catch (error) {
    return isAbsent(error) ? { kind: 'absent' } : { kind: 'io-error', error };
  }
  try {
    const info = await fh.stat({ bigint: true });
    if (!info.isFile()) return { kind: 'absent' };
    const stamp = statStamp(info);
    if (info.size < 24n) return { kind: 'ok', buf: Buffer.alloc(0), hitProbeLimit: false, stamp };
    const toRead = Number(info.size < BigInt(GGUF_HEADER_PROBE_BYTES) ? info.size : BigInt(GGUF_HEADER_PROBE_BYTES));
    const probe = Buffer.allocUnsafe(toRead);
    let totalRead = 0;
    while (totalRead < toRead) {
      const { bytesRead } = await fh.read(probe, totalRead, toRead - totalRead, totalRead);
      if (bytesRead === 0) break;
      totalRead += bytesRead;
    }
    const hitProbeLimit = info.size > BigInt(GGUF_HEADER_PROBE_BYTES) && totalRead === GGUF_HEADER_PROBE_BYTES;
    return { kind: 'ok', buf: probe.subarray(0, totalRead), hitProbeLimit, stamp };
  } catch (error) {
    return isAbsent(error) ? { kind: 'absent' } : { kind: 'io-error', error };
  } finally {
    await fh.close().catch(() => {});
  }
}

async function probeVisionProjectorHeader(
  path: string,
  knownStamp?: string,
): Promise<ProbeOutcome<{ projectionDims: readonly number[] }>> {
  const stamp = knownStamp ?? (await pathStamp(path));
  if (stamp === null) return { value: null, ioError: false };
  const cached = projectorProbeCache.get(path);
  if (cached !== undefined && cached.stamp === stamp) {
    cacheSet(projectorProbeCache, path, cached, MAX_PROBE_CACHE);
    return { value: cached.value, ioError: false };
  }
  const probe = await readGgufProbe(path);
  if (probe.kind === 'absent') return { value: null, ioError: false };
  if (probe.kind === 'io-error') return { value: null, ioError: true, error: probe.error };
  const parsed = parseVisionProjectorGgufHeader(probe.buf, probe.hitProbeLimit);
  cacheSet(projectorProbeCache, path, { stamp: probe.stamp, value: parsed }, MAX_PROBE_CACHE);
  return { value: parsed, ioError: false };
}

async function probeQwen3VlEmbeddingLength(path: string, knownStamp: string): Promise<ProbeOutcome<number>> {
  const cached = embeddingLengthCache.get(path);
  if (cached !== undefined && cached.stamp === knownStamp) {
    cacheSet(embeddingLengthCache, path, cached, MAX_PROBE_CACHE);
    return { value: cached.value, ioError: false };
  }
  const probe = await readGgufProbe(path);
  if (probe.kind === 'absent') return { value: null, ioError: false };
  if (probe.kind === 'io-error') return { value: null, ioError: true, error: probe.error };
  const value = readQwen3VlEmbeddingLengthHeader(probe.buf);
  cacheSet(embeddingLengthCache, path, { stamp: probe.stamp, value }, MAX_PROBE_CACHE);
  return { value, ioError: false };
}

/** Whether `path` has a valid Qwen3-VL CLIP vision projector GGUF header (rejecting corrupt, unreadable, or mismatched projectors). */
export async function isValidVisionProjectorGguf(
  path: string,
  expectedProjectionDim: number | null = null,
): Promise<boolean> {
  const { value: parsed } = await probeVisionProjectorHeader(path);
  if (parsed === null) return false;
  if (expectedProjectionDim === null) return true;
  return parsed.projectionDims.every((dim) => dim === expectedProjectionDim);
}

/** Stable on-disk identity stamp for an optional file (`path:ino:size:mtimeMs`), or undefined when absent. */
export async function fileIdentityStamp(path: string | undefined): Promise<string | undefined> {
  if (path === undefined) return undefined;
  try {
    const info = await stat(path);
    return `${path}:${info.ino}:${info.size}:${info.mtimeMs}`;
  } catch {
    return `${path}:missing`;
  }
}

/** Whether `path` is a Qwen-Image-2.1 RGBA VAE config (rejecting legacy 16-channel 2512 VAEs). */
async function isQwenImage21VaeConfig(path: string, knownStamp?: string): Promise<boolean> {
  if (knownStamp !== undefined) {
    const cached = vaeConfigCache.get(path);
    if (cached !== undefined && cached.stamp === knownStamp) {
      cacheSet(vaeConfigCache, path, cached, MAX_PROBE_CACHE);
      return cached.value;
    }
  }
  let raw: string;
  try {
    raw = await readFile(path, 'utf8');
  } catch (error) {
    if (isAbsent(error)) return false;
    throw error;
  }
  let valid = false;
  try {
    const parsed = JSON.parse(raw) as unknown;
    if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
      const config = parsed as Record<string, unknown>;
      valid = config._class_name === 'AutoencoderKLQwenImage21' || config.z_dim === 64 || config.out_channels === 4;
    }
  } catch {
    valid = false;
  }
  if (knownStamp !== undefined) {
    cacheSet(vaeConfigCache, path, { stamp: knownStamp, value: valid }, MAX_PROBE_CACHE);
  }
  return valid;
}

type DirScanItem =
  | { kind: 'dir'; child: DirScan }
  | { kind: 'file'; role: ImageFileRole; path: string; projector?: string };

interface DirScan {
  entries: readonly DirScanItem[];
  vaePair?: { vae: string; tokenizer: string };
}

async function isRootCacheFresh(
  entry: RootScanCacheEntry,
  limit: <T>(task: () => Promise<T>) => Promise<T>,
): Promise<boolean> {
  const checks = [...entry.dirs, ...entry.files];
  const results = await Promise.all(
    checks.map(({ path, stamp }) =>
      limit(async () => {
        const current = await pathStamp(path);
        return (current ?? 'missing') === stamp;
      }),
    ),
  );
  return results.every(Boolean);
}

const compareNames = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);

/** Every file of the image model under `root`. Files are taken in name order, so the answer is stable. */
export async function findImageFiles(root: string, onFailure?: (error: unknown) => void): Promise<ImageFiles> {
  const limit = createLimiter(SCAN_CONCURRENCY);
  const cached = rootScanCache.get(root);
  if (cached !== undefined && (await isRootCacheFresh(cached, limit))) {
    cacheSet(rootScanCache, root, cached, MAX_ROOT_CACHE);
    return { ...cached.result };
  }

  const watchedDirs = new Map<string, string>();
  const watchedFiles = new Map<string, string>();
  let hadFailure = false;
  const fail = (error: unknown): void => {
    hadFailure = true;
    onFailure?.(error);
  };

  const statWatchedFile = async (path: string): Promise<{ valid: boolean; stamp: string | null }> => {
    try {
      const info = await limit(() => stat(path, { bigint: true }));
      const stamp = statStamp(info);
      watchedFiles.set(path, stamp);
      return { valid: info.isFile() && info.size > 0n, stamp };
    } catch (error) {
      if (isAbsent(error)) {
        watchedFiles.set(path, 'missing');
        return { valid: false, stamp: null };
      }
      throw error;
    }
  };

  const checkTokenizer = async (folder: string): Promise<boolean> => {
    const check = (name: string): Promise<{ ok: boolean; error?: unknown }> =>
      statWatchedFile(join(folder, name)).then(
        ({ valid }) => ({ ok: valid }),
        (error: unknown) => ({ ok: false, error }),
      );
    const [tok, vocab, merges] = await Promise.all([check('tokenizer.json'), check('vocab.json'), check('merges.txt')]);
    if (tok.ok) return true;
    if (tok.error !== undefined) throw tok.error;
    if (vocab.error !== undefined) throw vocab.error;
    if (vocab.ok && merges.error !== undefined) throw merges.error;
    return vocab.ok && merges.ok;
  };

  const scanDir = async (dir: string, depth: number): Promise<DirScan | null> => {
    // Stat before readdir so any concurrent directory mutation leaves a newer stamp on disk
    // and invalidates the cache on the next scan rather than pinning a stale listing.
    let dirStamp: string | null = null;
    try {
      const dirInfo = await limit(() => stat(dir, { bigint: true }));
      dirStamp = statStamp(dirInfo);
    } catch (error) {
      if (isAbsent(error)) {
        watchedDirs.set(dir, 'missing');
        return null;
      }
      fail(error);
      return null;
    }

    let rawEntries;
    try {
      rawEntries = await limit(() => readdir(dir, { withFileTypes: true }));
    } catch (error) {
      if (isAbsent(error)) {
        watchedDirs.set(dir, 'missing');
        return null;
      }
      fail(error);
      return null;
    }
    watchedDirs.set(dir, dirStamp);

    const visible = rawEntries
      .filter((entry) => !entry.name.startsWith('.'))
      .sort((a, b) => compareNames(a.name, b.name));
    const here = new Set(visible.map((entry) => entry.name));
    const hasEncoderCandidate = visible.some((entry) => imageFileRole(entry.name) === 'textEncoder');

    type Classified =
      | { kind: 'none' }
      | { kind: 'dir'; child: DirScan }
      | { kind: 'role'; role: ImageFileRole; path: string; stamp: string }
      | { kind: 'projector'; path: string; stamp: string };

    const [classified, vaePair] = await Promise.all([
      Promise.all(
        visible.map(async (entry): Promise<Classified> => {
          const path = join(dir, entry.name);
          if (entry.isDirectory()) {
            if (depth < MAX_DEPTH) {
              const child = await scanDir(path, depth + 1);
              if (child !== null) return { kind: 'dir', child };
            }
            return { kind: 'none' };
          }
          if (entry.isSymbolicLink()) {
            try {
              const info = await limit(() => stat(path, { bigint: true }));
              if (info.isDirectory()) {
                if (depth < MAX_DEPTH) {
                  const child = await scanDir(path, depth + 1);
                  if (child !== null) return { kind: 'dir', child };
                }
                return { kind: 'none' };
              }
              const stamp = statStamp(info);
              const role = imageFileRole(entry.name);
              const proj = hasEncoderCandidate && isProjector(entry.name);
              // Track the target identity of every symlink at traversable depths so replacing a
              // symlinked regular file with a directory containing weights invalidates the cache.
              if (depth < MAX_DEPTH || role !== undefined || proj) {
                watchedFiles.set(path, stamp);
              }
              if (role === undefined && !proj) return { kind: 'none' };
              if (!info.isFile() || info.size === 0n) return { kind: 'none' };
              if (role !== undefined) return { kind: 'role', role, path, stamp };
              return { kind: 'projector', path, stamp };
            } catch (error) {
              if (isAbsent(error)) watchedFiles.set(path, 'missing');
              else fail(error);
              return { kind: 'none' };
            }
          }
          if (!entry.isFile()) return { kind: 'none' };
          const role = imageFileRole(entry.name);
          const proj = hasEncoderCandidate && isProjector(entry.name);
          if (role === undefined && !proj) return { kind: 'none' };
          try {
            const { valid, stamp } = await statWatchedFile(path);
            if (!valid || stamp === null) return { kind: 'none' };
            if (role !== undefined) return { kind: 'role', role, path, stamp };
            return { kind: 'projector', path, stamp };
          } catch (error) {
            if (!isAbsent(error)) fail(error);
            return { kind: 'none' };
          }
        }),
      ),
      (async (): Promise<{ vae: string; tokenizer: string } | undefined> => {
        // The VAE and the tokenizer/processor are two subfolders of one Qwen-Image-2.1 repository.
        if (!here.has('vae')) return undefined;
        const tokenizers = (['processor', 'tokenizer'] as const).filter((name) => here.has(name));
        if (tokenizers.length === 0) return undefined;
        try {
          // Watch vae/processor/tokenizer folders explicitly too (needed when `depth === MAX_DEPTH`).
          const vaeDir = join(dir, 'vae');
          const [vaeDirStamp, weightsInfo, configInfo] = await Promise.all([
            limit(() => pathStamp(vaeDir)),
            statWatchedFile(join(vaeDir, 'diffusion_pytorch_model.safetensors')),
            statWatchedFile(join(vaeDir, 'config.json')),
          ]);
          watchedDirs.set(vaeDir, vaeDirStamp ?? 'missing');
          if (!weightsInfo.valid || !configInfo.valid || configInfo.stamp === null) return undefined;
          const vaeConfig = join(vaeDir, 'config.json');
          const [validConfig, tokenizerResult] = await Promise.all([
            limit(() => isQwenImage21VaeConfig(vaeConfig, configInfo.stamp!)),
            (async (): Promise<{ folder: string | null; error?: unknown; degraded: boolean }> => {
              let firstError: unknown;
              for (const name of tokenizers) {
                const folder = join(dir, name);
                const folderStamp = await limit(() => pathStamp(folder));
                watchedDirs.set(folder, folderStamp ?? 'missing');
                try {
                  if (await checkTokenizer(folder)) {
                    return { folder, degraded: firstError !== undefined };
                  }
                } catch (error) {
                  if (!isAbsent(error) && firstError === undefined) firstError = error;
                }
              }
              return { folder: null, error: firstError, degraded: false };
            })(),
          ]);
          if (!validConfig) return undefined;
          if (tokenizerResult.folder === null) {
            if (tokenizerResult.error !== undefined) fail(tokenizerResult.error);
            return undefined;
          }
          if (tokenizerResult.degraded) hadFailure = true;
          return { vae: join(vaeDir, 'diffusion_pytorch_model.safetensors'), tokenizer: tokenizerResult.folder };
        } catch (error) {
          if (!isAbsent(error)) fail(error);
          return undefined;
        }
      })(),
    ]);

    const encoders = classified.filter(
      (item): item is { kind: 'role'; role: ImageFileRole; path: string; stamp: string } =>
        item.kind === 'role' && item.role === 'textEncoder',
    );
    const projectors = classified.filter(
      (item): item is { kind: 'projector'; path: string; stamp: string } => item.kind === 'projector',
    );

    // Probe all text encoders and sibling projectors in parallel when both exist in this folder.
    // Optional projector read failures stay local so an unreadable mmproj never aborts the scan,
    // while suppressing root-scan caching so transient I/O errors recover on the next scan.
    const matchedProjectorByEncoder = new Map<string, string>();
    if (encoders.length > 0 && projectors.length > 0) {
      const [encoderProbes, projectorProbes] = await Promise.all([
        Promise.all(
          encoders.map((enc) =>
            limit(() => probeQwen3VlEmbeddingLength(enc.path, enc.stamp)).catch(
              (error: unknown): ProbeOutcome<number> =>
                isAbsent(error) ? { value: null, ioError: false } : { value: null, ioError: true, error },
            ),
          ),
        ),
        Promise.all(
          projectors.map((proj) =>
            limit(() => probeVisionProjectorHeader(proj.path, proj.stamp)).catch(
              (error: unknown): ProbeOutcome<{ projectionDims: readonly number[] }> =>
                isAbsent(error) ? { value: null, ioError: false } : { value: null, ioError: true, error },
            ),
          ),
        ),
      ]);
      for (const encProbe of encoderProbes) {
        // Keep encoder header probe I/O errors out of `onFailure` so an unreadable spare quantization
        // never aborts unrelated model refreshes, while marking `hadFailure` so `rootScanCache` does
        // not pin a degraded pairing result.
        if (encProbe.ioError) hadFailure = true;
      }
      for (const projProbe of projectorProbes) {
        // Keep optional projector errors out of `onFailure` so an unreadable mmproj does not fail the scan callback,
        // while marking `hadFailure` so `rootScanCache` does not pin a degraded create-only result.
        if (projProbe.ioError) hadFailure = true;
      }
      for (let i = 0; i < encoders.length; i += 1) {
        const encProbe = encoderProbes[i]!;
        if (encProbe.ioError) continue;
        const expectedDim = encProbe.value;
        for (let j = 0; j < projectors.length; j += 1) {
          const header = projectorProbes[j]!.value;
          if (header !== null && (expectedDim === null || header.projectionDims.every((d) => d === expectedDim))) {
            matchedProjectorByEncoder.set(encoders[i]!.path, projectors[j]!.path);
            break;
          }
        }
      }
    }

    const entries: DirScanItem[] = [];
    for (const item of classified) {
      if (item.kind === 'dir') {
        entries.push({ kind: 'dir', child: item.child });
      } else if (item.kind === 'role') {
        const projector = item.role === 'textEncoder' ? matchedProjectorByEncoder.get(item.path) : undefined;
        entries.push({
          kind: 'file',
          role: item.role,
          path: item.path,
          ...(projector !== undefined ? { projector } : {}),
        });
      }
    }

    return { entries, ...(vaePair !== undefined ? { vaePair } : {}) };
  };

  const tree = await scanDir(root, 0);
  const found: ImageFiles = {};
  const add = (role: ImageFileRole, path: string): void => {
    found[role] ??= path;
  };
  const merge = (node: DirScan | null): void => {
    if (node === null) return;
    for (const item of node.entries) {
      if (item.kind === 'dir') {
        merge(item.child);
      } else {
        add(item.role, item.path);
        // A projector names no model, so it counts only beside its text encoder. An edit needs both, so an encoder
        // with one goes before an encoder without.
        if (item.role === 'textEncoder' && found.visionProjector === undefined && item.projector !== undefined) {
          found.textEncoder = item.path;
          found.visionProjector = item.projector;
        }
      }
    }
    if (node.vaePair !== undefined) {
      add('vae', node.vaePair.vae);
      add('tokenizer', node.vaePair.tokenizer);
    }
  };
  merge(tree);

  if (!hadFailure) {
    cacheSet(
      rootScanCache,
      root,
      {
        dirs: [...watchedDirs.entries()].map(([path, stamp]) => ({ path, stamp })),
        files: [...watchedFiles.entries()].map(([path, stamp]) => ({ path, stamp })),
        result: { ...found },
      },
      MAX_ROOT_CACHE,
    );
  } else {
    rootScanCache.delete(root);
  }
  return found;
}

function isAbsent(error: unknown): boolean {
  const code = (error as NodeJS.ErrnoException | null | undefined)?.code;
  return code === 'ENOENT' || code === 'ENOTDIR';
}

/** The roles `task` still needs. */
export function missingImageRoles(task: ImageTask, files: ImageFiles): ImageFileRole[] {
  return IMAGE_TASK_ROLES[task].filter((role) => files[role] === undefined);
}

/** The image models under `root` with every file in place. */
export async function discoverImageModels(
  root: string,
  onFailure?: (error: unknown) => void,
): Promise<DiscoveredImageModel[]> {
  const files = await findImageFiles(root, onFailure);
  const byName = new Map<ImageModelName, { tasks: ImageTask[]; files: ImageFiles }>();
  for (const task of ['create', 'edit'] as const) {
    if (missingImageRoles(task, files).length > 0) continue;
    const name = IMAGE_MODEL_NAMES[task];
    let entry = byName.get(name);
    if (entry === undefined) {
      entry = { tasks: [], files: {} };
      byName.set(name, entry);
    }
    entry.tasks.push(task);
    for (const role of IMAGE_TASK_ROLES[task]) entry.files[role] = files[role];
  }
  return [...byName.entries()].map(([name, { tasks, files: own }]) => ({
    name,
    kind: 'image',
    tasks,
    files: own,
  }));
}

/** The VAE config beside its weights. */
export function vaeConfigPath(vae: string): string {
  return join(dirname(vae), 'config.json');
}
