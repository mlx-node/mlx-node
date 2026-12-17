/**
 * The image models a models folder holds. Addon-free: the Control Panel and the inference host both read it.
 *
 * Qwen-Image-2.1 is several files from three repositories: its transformer, the Qwen3-VL text encoder and vision
 * projector, and the RGBA VAE and tokenizer. Each file is found by name in any folder of the models folder, at most
 * {@link MAX_DEPTH} folders down, so one download per repository and one hand-made folder both work.
 */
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

function isValidVisionProjectorGgufHeader(
  buf: Buffer,
  hitProbeLimit: boolean,
  expectedProjectionDim: number | null = null,
): boolean {
  const len = buf.length;
  if (len < 24) return false;
  if (buf[0] !== 0x47 || buf[1] !== 0x47 || buf[2] !== 0x55 || buf[3] !== 0x46) return false;
  const version = buf.readUInt32LE(4);
  if (version !== 2 && version !== 3) return false;
  const tensorCount = buf.readBigUInt64LE(8);
  if (tensorCount === 0n) return false;
  const kvCount = buf.readBigUInt64LE(16);
  if (kvCount === 0n || kvCount > MAX_GGUF_KV_COUNT) return false;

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
  let rejectedProjector = false;
  for (let i = 0n; i < kvCount; i += 1n) {
    const key = readString();
    if (key.status !== 'ok') return key.status === 'eof' && hitProbeLimit && seenClipArch && !rejectedProjector;
    const valueType = readU32();
    if (valueType === null) return hitProbeLimit && seenClipArch && !rejectedProjector;

    if (key.value === 'general.architecture') {
      if (valueType !== GGUF_TYPE_STRING) return false;
      const arch = readString();
      if (arch.status !== 'ok' || arch.value !== 'clip') return false;
      seenClipArch = true;
    } else if (key.value === 'clip.has_vision_encoder') {
      if (valueType !== GGUF_TYPE_BOOL || offset + 1 > len) return false;
      if (buf[offset++] === 0) {
        rejectedProjector = true;
        return false;
      }
    } else if (key.value === 'clip.projector_type') {
      if (valueType !== GGUF_TYPE_STRING) return false;
      const projectorType = readString();
      if (projectorType.status !== 'ok' || projectorType.value !== 'qwen3vl_merger') {
        rejectedProjector = true;
        return false;
      }
    } else if (key.value === 'clip.vision.projection_dim') {
      const parsed = readGgufIntScalar(buf, offset, valueType);
      if (parsed === null) return false;
      offset = parsed.next;
      if (expectedProjectionDim !== null && parsed.value !== expectedProjectionDim) {
        rejectedProjector = true;
        return false;
      }
    } else {
      const status = skipValue(valueType);
      if (status === 'invalid') return false;
      if (status === 'eof') return hitProbeLimit && seenClipArch && !rejectedProjector;
    }
  }
  return seenClipArch && !rejectedProjector;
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

async function readGgufProbe(path: string): Promise<{ buf: Buffer; hitProbeLimit: boolean } | null> {
  let fh;
  try {
    fh = await open(path, 'r');
  } catch {
    return null;
  }
  try {
    const info = await fh.stat();
    if (!info.isFile() || info.size < 24) return null;
    const toRead = Math.min(info.size, GGUF_HEADER_PROBE_BYTES);
    const probe = Buffer.allocUnsafe(toRead);
    let totalRead = 0;
    while (totalRead < toRead) {
      const { bytesRead } = await fh.read(probe, totalRead, toRead - totalRead, totalRead);
      if (bytesRead === 0) break;
      totalRead += bytesRead;
    }
    const hitProbeLimit = info.size > GGUF_HEADER_PROBE_BYTES && totalRead === GGUF_HEADER_PROBE_BYTES;
    return { buf: probe.subarray(0, totalRead), hitProbeLimit };
  } catch {
    return null;
  } finally {
    await fh.close();
  }
}

/** Whether `path` has a valid Qwen3-VL CLIP vision projector GGUF header (rejecting corrupt, unreadable, or mismatched projectors). */
export async function isValidVisionProjectorGguf(
  path: string,
  expectedProjectionDim: number | null = null,
): Promise<boolean> {
  const probe = await readGgufProbe(path);
  if (probe === null) return false;
  return isValidVisionProjectorGgufHeader(probe.buf, probe.hitProbeLimit, expectedProjectionDim);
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
async function isQwenImage21VaeConfig(path: string): Promise<boolean> {
  let raw: string;
  try {
    raw = await readFile(path, 'utf8');
  } catch (error) {
    if (isAbsent(error)) return false;
    throw error;
  }
  try {
    const parsed = JSON.parse(raw) as unknown;
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return false;
    const config = parsed as Record<string, unknown>;
    return config._class_name === 'AutoencoderKLQwenImage21' || config.z_dim === 64 || config.out_channels === 4;
  } catch {
    return false;
  }
}

/** Every file of the image model under `root`. Files are taken in name order, so the answer is stable. */
export async function findImageFiles(root: string, onFailure?: (error: unknown) => void): Promise<ImageFiles> {
  const found: ImageFiles = {};
  const add = (role: ImageFileRole, path: string): void => {
    found[role] ??= path;
  };
  const isFile = async (path: string): Promise<boolean> => {
    const info = await stat(path);
    return info.isFile() && info.size > 0;
  };

  const visit = async (dir: string, depth: number): Promise<void> => {
    let names: string[];
    try {
      names = (await readdir(dir)).filter((name) => !name.startsWith('.')).sort();
    } catch (error) {
      if (!isAbsent(error)) onFailure?.(error);
      return;
    }
    const here = new Set(names);
    for (const name of names) {
      const path = join(dir, name);
      try {
        const info = await stat(path);
        if (info.isDirectory()) {
          if (depth < MAX_DEPTH) await visit(path, depth + 1);
          continue;
        }
        if (!info.isFile() || info.size === 0) continue;
        const role = imageFileRole(name);
        if (role !== undefined) add(role, path);
        // A projector names no model, so it counts only beside its text encoder. An edit needs both, so an encoder
        // with one goes before an encoder without. Optional projector read failures stay local so an unreadable
        // mmproj never blocks unrelated model inventory refreshes.
        if (role === 'textEncoder' && found.visionProjector === undefined) {
          const encoderProbe = await readGgufProbe(path);
          const expectedDim = encoderProbe === null ? null : readQwen3VlEmbeddingLengthHeader(encoderProbe.buf);
          for (const projector of names) {
            if (!isProjector(projector)) continue;
            const projectorPath = join(dir, projector);
            try {
              if ((await isFile(projectorPath)) && (await isValidVisionProjectorGguf(projectorPath, expectedDim))) {
                found.textEncoder = path;
                found.visionProjector = projectorPath;
                break;
              }
            } catch {
              // Optional projector failure must not abort the scan; try remaining siblings.
            }
          }
        }
      } catch (error) {
        if (!isAbsent(error)) onFailure?.(error);
      }
    }
    // The VAE and the tokenizer/processor are two subfolders of one Qwen-Image-2.1 repository.
    if (here.has('vae')) {
      try {
        const weights = join(dir, 'vae', 'diffusion_pytorch_model.safetensors');
        const vaeConfig = join(dir, 'vae', 'config.json');
        const tokenizers = (['processor', 'tokenizer'] as const).filter((name) => here.has(name));
        if (
          tokenizers.length > 0 &&
          (await isFile(weights)) &&
          (await isFile(vaeConfig)) &&
          (await isQwenImage21VaeConfig(vaeConfig))
        ) {
          for (const name of tokenizers) {
            const folder = join(dir, name);
            if (await isTokenizer(folder, isFile)) {
              add('vae', weights);
              add('tokenizer', folder);
              break;
            }
          }
        }
      } catch (error) {
        if (!isAbsent(error)) onFailure?.(error);
      }
    }
  };
  await visit(root, 0);
  return found;
}

async function isTokenizer(folder: string, isFile: (path: string) => Promise<boolean>): Promise<boolean> {
  const has = (name: string): Promise<boolean> =>
    isFile(join(folder, name)).catch((error: unknown) => {
      if (isAbsent(error)) return false;
      throw error;
    });
  return (await has('tokenizer.json')) || ((await has('vocab.json')) && (await has('merges.txt')));
}

function isAbsent(error: unknown): boolean {
  const code = (error as NodeJS.ErrnoException).code;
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
