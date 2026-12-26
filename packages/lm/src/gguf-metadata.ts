/** Read GGUF metadata without linking the native addon or loading tensor weights. */
import { closeSync, constants, fstatSync, openSync, readdirSync, readSync } from 'node:fs';
import { open, readdir, type FileHandle } from 'node:fs/promises';
import { basename, dirname, join } from 'node:path';

const MAX_GGUF_LENGTH = 256 * 1024 * 1024;
const SCALAR_BYTES = new Map([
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

/** Splash `install/gguf.py` `MAX_BYTES`: a GGUF header is refused past this. */
const MAX_HEADER_BYTES = 128 * 1024 * 1024;
/** Splash `install/gguf.py` `MAX_FIELDS`: metadata keys and tensors of one GGUF. */
const MAX_HEADER_COUNT = 16384;
/** Splash `install/hub.py` `HubRepo.open` block size: a header costs a few range reads. */
const HUB_READ_BYTES = 8 * 1024 * 1024;

/** Refuses a header that counts more keys or tensors than {@link MAX_HEADER_COUNT}, as the native parser does. */
function checkHeaderCounts(tensors: number, keys: number): void {
  if (tensors > MAX_HEADER_COUNT || keys > MAX_HEADER_COUNT) {
    throw new Error(`implausible GGUF header counts: ${tensors} tensors, ${keys} keys`);
  }
}

/** Refuses a header read past {@link MAX_HEADER_BYTES}. */
function checkHeaderEnd(position: number): void {
  if (position > MAX_HEADER_BYTES) throw new Error(`GGUF header exceeds ${MAX_HEADER_BYTES} bytes`);
}

/** `length` bytes of the source from `position` (fewer only at its end). */
export type GgufByteSource = (position: number, length: number) => Promise<Uint8Array>;

/** Sequential header cursor over a byte source; `load` decides what is kept. */
abstract class HeaderCursor {
  position = 0;

  constructor(
    protected readonly read: GgufByteSource,
    protected readonly size: number,
    protected readonly chunk: number,
  ) {}

  /** Bytes `[position, position + length)`, already bounds-checked by `skip`. */
  protected abstract load(position: number, length: number): Promise<Uint8Array>;

  skip(length: number): void {
    if (!Number.isSafeInteger(length) || length < 0 || length > this.size - this.position) {
      throw new Error('Truncated or oversized GGUF metadata');
    }
    this.position += length;
    checkHeaderEnd(this.position);
  }

  async bytes(length: number): Promise<Buffer> {
    const position = this.position;
    this.skip(length);
    if (length > MAX_GGUF_LENGTH) throw new Error('GGUF string exceeds maximum length');
    return Buffer.from(await this.load(position, length));
  }

  async u32(): Promise<number> {
    return (await this.bytes(4)).readUInt32LE();
  }
  async u64(): Promise<number> {
    const value = (await this.bytes(8)).readBigUInt64LE();
    if (value > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('Oversized GGUF metadata length');
    return Number(value);
  }
  async length(): Promise<number> {
    const length = await this.u64();
    if (length > MAX_GGUF_LENGTH) throw new Error('GGUF metadata exceeds maximum length');
    return length;
  }
  async string(): Promise<string> {
    return new TextDecoder('utf-8', { fatal: true }).decode(await this.bytes(await this.length()));
  }

  async skipArrayBody(element: number, count: number, depth = 0): Promise<void> {
    if (depth > 16) throw new Error('Unsupported GGUF metadata type');
    const elementSize = SCALAR_BYTES.get(element);
    if (elementSize !== undefined) return this.skip(count * elementSize);
    if (element !== 8 && element !== 9) throw new Error('Unsupported GGUF array element type');
    for (let index = 0; index < count; index++) await this.skipValue(element, depth + 1);
  }

  async skipValue(type: number, depth = 0): Promise<void> {
    const size = SCALAR_BYTES.get(type);
    if (size !== undefined) return this.skip(size);
    if (type === 8) return this.skip(await this.length());
    if (type !== 9 || depth > 16) throw new Error('Unsupported GGUF metadata type');
    const element = await this.u32();
    const count = await this.length();
    await this.skipArrayBody(element, count, depth);
  }
}

/** Holds one window of `chunk` bytes: a skipped array is never read or kept. */
class WindowReader extends HeaderCursor {
  private window: Uint8Array = new Uint8Array(0);
  private start = 0;

  protected async load(position: number, length: number): Promise<Uint8Array> {
    const end = position + length;
    if (position < this.start || end > this.start + this.window.length) {
      const stop = Math.min(position + Math.max(this.chunk, length), this.size);
      const parts: Uint8Array[] = [];
      let at = position;
      while (at < stop) {
        const bytes = await this.read(at, stop - at);
        if (bytes.length === 0) break;
        parts.push(bytes);
        at += bytes.length;
      }
      if (at < end) throw new Error('Truncated GGUF metadata');
      this.window = parts.length === 1 ? parts[0] : Buffer.concat(parts);
      this.start = position;
    }
    return this.window.subarray(position - this.start, end - this.start);
  }
}

/** Keeps every byte from 0 to the furthest one read, so the header can be returned as read. */
class HeaderReader extends HeaderCursor {
  private readonly chunks: Uint8Array[] = [];
  private fetched = 0;

  /** Reads until every byte before `end` is held. */
  async fill(end: number): Promise<void> {
    while (this.fetched < end) {
      const length = Math.min(Math.max(this.chunk, end - this.fetched), this.size - this.fetched);
      const bytes = await this.read(this.fetched, length);
      if (bytes.length === 0) throw new Error('Truncated GGUF metadata');
      this.chunks.push(bytes);
      this.fetched += bytes.length;
    }
  }

  /** Bytes `[start, end)` of what was read. */
  slice(start: number, end: number): Uint8Array {
    const result = new Uint8Array(end - start);
    let at = 0;
    for (const bytes of this.chunks) {
      const from = Math.max(start - at, 0);
      const to = Math.min(end - at, bytes.length);
      if (from < to) result.set(bytes.subarray(from, to), at + from - start);
      at += bytes.length;
      if (at >= end) break;
    }
    return result;
  }

  protected async load(position: number, length: number): Promise<Uint8Array> {
    await this.fill(position + length);
    return this.slice(position, position + length);
  }
}

function fileSource(file: FileHandle): GgufByteSource {
  return async (position, length) => {
    const buffer = Buffer.alloc(length);
    const { bytesRead } = await file.read(buffer, 0, length, position);
    return buffer.subarray(0, bytesRead);
  };
}

/**
 * The raw header of a GGUF, bytes `[0, end of the tensor table)`, as Splash's
 * installer keeps it (`install/gguf.py` `Metadata(.., tensors=True).raw`):
 * every metadata value and every tensor descriptor, no tensor data. At most
 * 16384 keys and 16384 tensors, 128 MiB in all; reads of `chunk` bytes.
 */
export async function readGgufHeader(read: GgufByteSource, size: number, chunk = HUB_READ_BYTES): Promise<Uint8Array> {
  const reader = new HeaderReader(read, size, chunk);
  if ((await reader.bytes(4)).toString() !== 'GGUF') throw new Error('Not a GGUF file');
  if ((await reader.u32()) < 3) throw new Error('Unsupported GGUF version (only v3+ supported)');
  const tensors = await reader.u64();
  const keys = await reader.u64();
  checkHeaderCounts(tensors, keys);
  for (let index = 0; index < keys; index++) {
    reader.skip(await reader.length());
    await reader.skipValue(await reader.u32());
  }
  for (let index = 0; index < tensors; index++) {
    reader.skip(await reader.length());
    const rank = await reader.u32();
    if (rank === 0 || rank > 4) throw new Error('invalid GGUF tensor rank');
    reader.skip(rank * 8 + 4 + 8);
  }
  await reader.fill(reader.position);
  return reader.slice(0, reader.position);
}

/** Maximum length of `tokenizer.chat_template` decoded during lightweight discovery. */
const MAX_CHAT_TEMPLATE_BYTES = 1024 * 1024;
/** Maximum length of `tokenizer.ggml.model` decoded during lightweight discovery (`"gpt2"` is 4 bytes). */
const MAX_TOKENIZER_MODEL_BYTES = 64;
/** Maximum length of `clip.vision.projector_type` / `clip.projector_type` decoded during lightweight discovery. */
const MAX_PROJECTOR_TYPE_BYTES = 64;
const GGUF_TYPE_UINT8 = 0;
const GGUF_TYPE_INT8 = 1;
const GGUF_TYPE_UINT16 = 2;
const GGUF_TYPE_INT16 = 3;
const GGUF_TYPE_UINT32 = 4;
const GGUF_TYPE_INT32 = 5;
const GGUF_TYPE_FLOAT32 = 6;
const GGUF_TYPE_BOOL = 7;
const GGUF_TYPE_STRING = 8;
const GGUF_TYPE_ARRAY = 9;
const GGUF_TYPE_UINT64 = 10;
const GGUF_TYPE_INT64 = 11;
const GGUF_TYPE_FLOAT64 = 12;
const MAX_INT32 = 2_147_483_647;
const MAX_UINT32 = 4_294_967_295n;
const MAX_PLE_ARRAY_LENGTH = 4096;
const DEFAULT_GGUF_ALIGNMENT = 32n;
const MAX_GGUF_ALIGNMENT = 65536n;
const MAX_UINT64 = 0xffff_ffff_ffff_ffffn;
const EMBEDDING_LENGTH_SUFFIX = '.embedding_length';
const CONTEXT_LENGTH_SUFFIX = '.context_length';
/** Maximum split shard count accepted by the native GGUF loader (`resolve_gguf_shards`). */
const MAX_SPLIT_SHARDS = 1024;
const SPLIT_DIGITS = 5;

interface GgmlTypeLayout {
  readonly blockSize: bigint;
  readonly typeSize: bigint;
}

/**
 * GGML tensor block layouts matching standard GGML formats and native
 * `GgufTensorType::block_size` / `type_size` (`crates/mlx-core/src/utils/gguf.rs`).
 * Unknown formats (including `Q8_K = 15`, which native refuses) are omitted so
 * validation fails closed.
 */
const GGML_TYPE_LAYOUT = new Map<number, GgmlTypeLayout>([
  [0, { blockSize: 1n, typeSize: 4n }], // F32
  [1, { blockSize: 1n, typeSize: 2n }], // F16
  [2, { blockSize: 32n, typeSize: 18n }], // Q4_0
  [3, { blockSize: 32n, typeSize: 20n }], // Q4_1
  [6, { blockSize: 32n, typeSize: 22n }], // Q5_0
  [7, { blockSize: 32n, typeSize: 24n }], // Q5_1
  [8, { blockSize: 32n, typeSize: 34n }], // Q8_0
  [10, { blockSize: 256n, typeSize: 84n }], // Q2_K
  [11, { blockSize: 256n, typeSize: 110n }], // Q3_K
  [12, { blockSize: 256n, typeSize: 144n }], // Q4_K
  [13, { blockSize: 256n, typeSize: 176n }], // Q5_K
  [14, { blockSize: 256n, typeSize: 210n }], // Q6_K
  [16, { blockSize: 256n, typeSize: 66n }], // IQ2_XXS
  [17, { blockSize: 256n, typeSize: 74n }], // IQ2_XS
  [18, { blockSize: 256n, typeSize: 98n }], // IQ3_XXS
  [19, { blockSize: 256n, typeSize: 50n }], // IQ1_S
  [20, { blockSize: 32n, typeSize: 18n }], // IQ4_NL
  [21, { blockSize: 256n, typeSize: 110n }], // IQ3_S
  [22, { blockSize: 256n, typeSize: 82n }], // IQ2_S
  [23, { blockSize: 256n, typeSize: 136n }], // IQ4_XS
  [24, { blockSize: 1n, typeSize: 1n }], // I8
  [25, { blockSize: 1n, typeSize: 2n }], // I16
  [26, { blockSize: 1n, typeSize: 4n }], // I32
  [27, { blockSize: 1n, typeSize: 8n }], // I64
  [28, { blockSize: 1n, typeSize: 8n }], // F64
  [29, { blockSize: 256n, typeSize: 56n }], // IQ1_M
  [30, { blockSize: 1n, typeSize: 2n }], // BF16
  [39, { blockSize: 32n, typeSize: 17n }], // MXFP4
  [40, { blockSize: 64n, typeSize: 36n }], // NVFP4
  [43, { blockSize: 32n, typeSize: 33n }], // MXFP8
]);

/**
 * Supported standalone Qwen4 Engram tensor types and precision tiers, matching native
 * `is_supported_qwen4_engram_type` and `engram_dtype_tier` (`crates/mlx-core/src/utils/gguf.rs`).
 */
const QWEN4_ENGRAM_DTYPE_TIER = new Map<number, number>([
  [0, 0], // F32
  [30, 1], // BF16
  [1, 2], // F16
  [8, 3], // Q8_0
  [7, 4], // Q5_1
  [20, 5], // IQ4NL
  [2, 6], // Q4_0
  [3, 6], // Q4_1
]);

/**
 * Compute raw payload size in bytes for a GGUF tensor, failing closed (`undefined`)
 * on unknown dtypes, zero/overflowing dimensions, or non-block-aligned innermost rows.
 */
function ggufTensorByteSize(dims: readonly bigint[], dtype: number): bigint | undefined {
  if (dims.length === 0) return undefined;
  const layout = GGML_TYPE_LAYOUT.get(dtype);
  if (layout === undefined) return undefined;
  let elements = 1n;
  for (const dim of dims) {
    if (dim === 0n) return undefined;
    elements *= dim;
    if (elements > MAX_UINT64) return undefined;
  }
  if (dims[0]! % layout.blockSize !== 0n) return undefined;
  const byteSize = (elements / layout.blockSize) * layout.typeSize;
  if (byteSize > MAX_UINT64) return undefined;
  return byteSize;
}

/**
 * Tensor-name infixes that disqualify a `general.architecture = "qwen3"` GGUF
 * from the dense Qwen3 loader, matching native `is_qwen3_dense_main_gguf`
 * (`crates/mlx-core/src/utils/gguf.rs`).
 */
const QWEN3_NON_DENSE_TENSOR_MARKERS = [
  '.ssm_',
  '.attn_qkv.',
  '.attn_gate.',
  '.ffn_gate_exps.',
  '.ffn_gate_inp.',
  '.linear_attn.',
] as const;

function isQwen3NonDenseMetadataKey(key: string): boolean {
  return key === 'qwen3.full_attention_interval' || key === 'qwen3.expert_count' || key.startsWith('qwen3.ssm.');
}

function isQwen3NonDenseTensorName(name: string): boolean {
  return QWEN3_NON_DENSE_TENSOR_MARKERS.some((marker) => name.includes(marker));
}

/**
 * Mirrors native `is_qwen3_dense_main_gguf`'s tensor scan
 * (`is_qwen35_hybrid_gguf` + non-dense tensor marker check) without allocating
 * remapped HF strings for every tensor.
 */
class Qwen3TensorShapeTracker {
  private hasFullAttn = false;
  private hasGdnQkv = false;
  private hasGdnZ = false;
  private hasGdnOut = false;

  inspect(name: string): boolean {
    if (isQwen3NonDenseTensorName(name)) return true;
    if (!name.startsWith('v.blk.') && name.endsWith('.weight')) {
      if (name.includes('.attn_q.') || name.includes('self_attn.q_proj')) this.hasFullAttn = true;
      if (name.includes('linear_attn.in_proj_qkv')) this.hasGdnQkv = true;
      if (name.includes('linear_attn.in_proj_z')) this.hasGdnZ = true;
      if (name.includes('linear_attn.out_proj')) this.hasGdnOut = true;
      if (this.hasFullAttn && this.hasGdnQkv && this.hasGdnZ && this.hasGdnOut) return true;
    }
    return false;
  }
}

interface SplitTarget {
  readonly stem: string;
  readonly total: number;
  readonly extension: string;
}

/**
 * Mirrors native `resolve_main_parts` + `resolve_gguf_shards`
 * (`crates/mlx-core/src/utils/gguf_source.rs`, `gguf.rs`): a file is split only
 * when part 1 declares `split.count` in `2..=MAX_SPLIT_SHARDS`, `split.no` is
 * absent or `0`, and the filename matches `<stem>-00001-of-<count:05>.gguf`
 * (literal lowercase `-of-`, case-insensitive `.gguf`).
 */
function splitTargetFor(
  name: string,
  splitCount: bigint | undefined,
  splitNo: bigint | undefined,
): SplitTarget | undefined {
  if (splitCount === undefined || splitCount <= 1n || splitCount > BigInt(MAX_SPLIT_SHARDS)) return undefined;
  if (splitNo !== undefined && splitNo !== 0n) return undefined;
  if (name.length <= 5 || name.slice(-5).toLowerCase() !== '.gguf') return undefined;
  const total = Number(splitCount);
  const base = name.slice(0, -5);
  const suffix = `-00001-of-${String(total).padStart(SPLIT_DIGITS, '0')}`;
  if (!base.endsWith(suffix)) return undefined;
  return {
    stem: base.slice(0, -suffix.length),
    total,
    extension: name.slice(-5),
  };
}

function selectSplitSiblingNames(entries: readonly string[], target: SplitTarget): string[] {
  const totalDigits = String(target.total).padStart(SPLIT_DIGITS, '0');
  const expectedByStem = new Map<string, number>();
  for (let part = 2; part <= target.total; part++) {
    expectedByStem.set(`${target.stem}-${String(part).padStart(SPLIT_DIGITS, '0')}-of-${totalDigits}`, part);
  }
  const matches: Array<{ ordinal: number; entry: string }> = [];
  for (const entry of entries) {
    if (entry.length <= 5 || entry.slice(-5).toLowerCase() !== '.gguf') continue;
    const ordinal = expectedByStem.get(entry.slice(0, -5));
    if (ordinal !== undefined) matches.push({ ordinal, entry });
  }
  matches.sort((a, b) => a.ordinal - b.ordinal || (a.entry < b.entry ? -1 : a.entry > b.entry ? 1 : 0));
  return matches.map((m) => m.entry);
}

function fallbackSplitSiblingNames(target: SplitTarget): string[] {
  const totalDigits = String(target.total).padStart(SPLIT_DIGITS, '0');
  const names: string[] = [];
  for (let part = 2; part <= target.total; part++) {
    const partDigits = String(part).padStart(SPLIT_DIGITS, '0');
    names.push(`${target.stem}-${partDigits}-of-${totalDigits}${target.extension}`);
  }
  return names;
}

interface SplitKeyValues {
  /** Mirrors native `split_key` (`gguf_source.rs`): integers cast to u64, bool as 0/1. */
  readonly raw: bigint | undefined;
  /** Mirrors native `GgufMetaValue::as_u32` (`gguf.rs`): u8/u16/u32 or non-negative i32/u64/i64 <= u32::MAX. */
  readonly u32: number | undefined;
}

/**
 * Decode a `split.count` or `split.no` metadata value for both `qwen3`
 * (`split_key` in `gguf_source.rs`) and `qwen4exp` (`GgufMetaValue::as_u32` in `gguf.rs`).
 */
async function readSplitKeyValues(reader: HeaderCursor, type: number): Promise<SplitKeyValues> {
  if (type === GGUF_TYPE_UINT8) {
    const value = (await reader.bytes(1)).readUInt8();
    return { raw: BigInt(value), u32: value };
  }
  if (type === GGUF_TYPE_INT8) {
    return { raw: BigInt.asUintN(64, BigInt((await reader.bytes(1)).readInt8())), u32: undefined };
  }
  if (type === GGUF_TYPE_UINT16) {
    const value = (await reader.bytes(2)).readUInt16LE();
    return { raw: BigInt(value), u32: value };
  }
  if (type === GGUF_TYPE_INT16) {
    return { raw: BigInt.asUintN(64, BigInt((await reader.bytes(2)).readInt16LE())), u32: undefined };
  }
  if (type === GGUF_TYPE_UINT32) {
    const value = (await reader.bytes(4)).readUInt32LE();
    return { raw: BigInt(value), u32: value };
  }
  if (type === GGUF_TYPE_INT32) {
    const value = (await reader.bytes(4)).readInt32LE();
    return { raw: BigInt.asUintN(64, BigInt(value)), u32: value >= 0 ? value : undefined };
  }
  if (type === GGUF_TYPE_UINT64) {
    const value = (await reader.bytes(8)).readBigUInt64LE();
    return { raw: value, u32: value <= MAX_UINT32 ? Number(value) : undefined };
  }
  if (type === GGUF_TYPE_INT64) {
    const value = (await reader.bytes(8)).readBigInt64LE();
    return {
      raw: BigInt.asUintN(64, value),
      u32: value >= 0n && value <= MAX_UINT32 ? Number(value) : undefined,
    };
  }
  if (type === GGUF_TYPE_BOOL) {
    return { raw: (await reader.bytes(1))[0] !== 0 ? 1n : 0n, u32: undefined };
  }
  await reader.skipValue(type);
  return { raw: undefined, u32: undefined };
}

function readSplitKeyValuesSync(reader: SyncWindowReader, type: number): SplitKeyValues {
  if (type === GGUF_TYPE_UINT8) {
    const value = reader.bytes(1).readUInt8();
    return { raw: BigInt(value), u32: value };
  }
  if (type === GGUF_TYPE_INT8) {
    return { raw: BigInt.asUintN(64, BigInt(reader.bytes(1).readInt8())), u32: undefined };
  }
  if (type === GGUF_TYPE_UINT16) {
    const value = reader.bytes(2).readUInt16LE();
    return { raw: BigInt(value), u32: value };
  }
  if (type === GGUF_TYPE_INT16) {
    return { raw: BigInt.asUintN(64, BigInt(reader.bytes(2).readInt16LE())), u32: undefined };
  }
  if (type === GGUF_TYPE_UINT32) {
    const value = reader.bytes(4).readUInt32LE();
    return { raw: BigInt(value), u32: value };
  }
  if (type === GGUF_TYPE_INT32) {
    const value = reader.bytes(4).readInt32LE();
    return { raw: BigInt.asUintN(64, BigInt(value)), u32: value >= 0 ? value : undefined };
  }
  if (type === GGUF_TYPE_UINT64) {
    const value = reader.bytes(8).readBigUInt64LE();
    return { raw: value, u32: value <= MAX_UINT32 ? Number(value) : undefined };
  }
  if (type === GGUF_TYPE_INT64) {
    const value = reader.bytes(8).readBigInt64LE();
    return {
      raw: BigInt.asUintN(64, value),
      u32: value >= 0n && value <= MAX_UINT32 ? Number(value) : undefined,
    };
  }
  if (type === GGUF_TYPE_BOOL) {
    return { raw: reader.bytes(1)[0] !== 0 ? 1n : 0n, u32: undefined };
  }
  reader.skipValue(type);
  return { raw: undefined, u32: undefined };
}

function decodeNonNegativeIntArray(element: number, length: number, bytes: Buffer): number[] | undefined {
  const out: number[] = [];
  if (element === GGUF_TYPE_UINT32) {
    for (let i = 0; i < length; i++) out.push(bytes.readUInt32LE(i * 4));
    return out;
  }
  if (element === GGUF_TYPE_INT32) {
    for (let i = 0; i < length; i++) {
      const value = bytes.readInt32LE(i * 4);
      if (value < 0) return undefined;
      out.push(value);
    }
    return out;
  }
  if (element === GGUF_TYPE_UINT64) {
    for (let i = 0; i < length; i++) {
      const value = bytes.readBigUInt64LE(i * 8);
      if (value > BigInt(Number.MAX_SAFE_INTEGER)) return undefined;
      out.push(Number(value));
    }
    return out;
  }
  if (element === GGUF_TYPE_INT64) {
    for (let i = 0; i < length; i++) {
      const value = bytes.readBigInt64LE(i * 8);
      if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER)) return undefined;
      out.push(Number(value));
    }
    return out;
  }
  return undefined;
}

/**
 * Mirrors native `meta_non_negative_u64_array` (`crates/mlx-core/src/utils/gguf.rs`):
 * accepts `ArrayU64`, non-negative `ArrayI64`, `ArrayU32`, or non-negative `ArrayI32`.
 */
async function readNonNegativeIntArray(reader: HeaderCursor, type: number): Promise<number[] | undefined> {
  if (type !== GGUF_TYPE_ARRAY) {
    await reader.skipValue(type);
    return undefined;
  }
  const element = await reader.u32();
  const length = await reader.length();
  const elemSize =
    element === GGUF_TYPE_UINT32 || element === GGUF_TYPE_INT32
      ? 4
      : element === GGUF_TYPE_UINT64 || element === GGUF_TYPE_INT64
        ? 8
        : 0;
  if (elemSize === 0 || length === 0 || length > MAX_PLE_ARRAY_LENGTH) {
    await reader.skipArrayBody(element, length);
    return undefined;
  }
  return decodeNonNegativeIntArray(element, length, await reader.bytes(length * elemSize));
}

function readNonNegativeIntArraySync(reader: SyncWindowReader, type: number): number[] | undefined {
  if (type !== GGUF_TYPE_ARRAY) {
    reader.skipValue(type);
    return undefined;
  }
  const element = reader.u32();
  const length = reader.length();
  const elemSize =
    element === GGUF_TYPE_UINT32 || element === GGUF_TYPE_INT32
      ? 4
      : element === GGUF_TYPE_UINT64 || element === GGUF_TYPE_INT64
        ? 8
        : 0;
  if (elemSize === 0 || length === 0 || length > MAX_PLE_ARRAY_LENGTH) {
    reader.skipArrayBody(element, length);
    return undefined;
  }
  return decodeNonNegativeIntArray(element, length, reader.bytes(length * elemSize));
}

function buildQwen4PleMetadata(
  pleWidth: number | undefined,
  hasPleLayers: boolean,
  pleHeadOffsets: readonly number[] | undefined,
  pleHeadVocabSizes: readonly number[] | undefined,
): GgufQwen4PleMetadata | undefined {
  if (!hasPleLayers || pleWidth === undefined || pleWidth <= 0) return undefined;
  if (
    pleHeadOffsets === undefined ||
    pleHeadOffsets.length === 0 ||
    pleHeadVocabSizes === undefined ||
    pleHeadVocabSizes.length !== pleHeadOffsets.length
  ) {
    return undefined;
  }
  let minRows = 0;
  for (let index = 0; index < pleHeadVocabSizes.length; index++) {
    const size = pleHeadVocabSizes[index]!;
    const offset = pleHeadOffsets[index]!;
    if (size <= 0 || offset !== minRows) return undefined;
    const next = minRows + size;
    if (!Number.isSafeInteger(next)) return undefined;
    minRows = next;
  }
  return { width: pleWidth, minRows };
}

async function readUnsignedIntValue(reader: HeaderCursor, type: number): Promise<number | undefined> {
  if (type === GGUF_TYPE_UINT8) return (await reader.bytes(1)).readUInt8();
  if (type === GGUF_TYPE_INT8) {
    const value = (await reader.bytes(1)).readInt8();
    return value >= 0 ? value : undefined;
  }
  if (type === GGUF_TYPE_UINT16) return (await reader.bytes(2)).readUInt16LE();
  if (type === GGUF_TYPE_INT16) {
    const value = (await reader.bytes(2)).readInt16LE();
    return value >= 0 ? value : undefined;
  }
  if (type === GGUF_TYPE_UINT32) return (await reader.bytes(4)).readUInt32LE();
  if (type === GGUF_TYPE_INT32) {
    const value = (await reader.bytes(4)).readInt32LE();
    return value >= 0 ? value : undefined;
  }
  if (type === GGUF_TYPE_UINT64) {
    const value = (await reader.bytes(8)).readBigUInt64LE();
    return value <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(value) : undefined;
  }
  if (type === GGUF_TYPE_INT64) {
    const value = (await reader.bytes(8)).readBigInt64LE();
    return value >= 0n && value <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(value) : undefined;
  }
  await reader.skipValue(type);
  return undefined;
}

function readUnsignedIntValueSync(reader: SyncWindowReader, type: number): number | undefined {
  if (type === GGUF_TYPE_UINT8) return reader.bytes(1).readUInt8();
  if (type === GGUF_TYPE_INT8) {
    const value = reader.bytes(1).readInt8();
    return value >= 0 ? value : undefined;
  }
  if (type === GGUF_TYPE_UINT16) return reader.bytes(2).readUInt16LE();
  if (type === GGUF_TYPE_INT16) {
    const value = reader.bytes(2).readInt16LE();
    return value >= 0 ? value : undefined;
  }
  if (type === GGUF_TYPE_UINT32) return reader.bytes(4).readUInt32LE();
  if (type === GGUF_TYPE_INT32) {
    const value = reader.bytes(4).readInt32LE();
    return value >= 0 ? value : undefined;
  }
  if (type === GGUF_TYPE_UINT64) {
    const value = reader.bytes(8).readBigUInt64LE();
    return value <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(value) : undefined;
  }
  if (type === GGUF_TYPE_INT64) {
    const value = reader.bytes(8).readBigInt64LE();
    return value >= 0n && value <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(value) : undefined;
  }
  reader.skipValue(type);
  return undefined;
}

async function readFloatValue(reader: HeaderCursor, type: number): Promise<number | undefined> {
  if (type === GGUF_TYPE_FLOAT32) {
    const value = (await reader.bytes(4)).readFloatLE();
    return Number.isFinite(value) ? value : undefined;
  }
  if (type === GGUF_TYPE_FLOAT64) {
    const value = (await reader.bytes(8)).readDoubleLE();
    return Number.isFinite(value) ? value : undefined;
  }
  await reader.skipValue(type);
  return undefined;
}

function readFloatValueSync(reader: SyncWindowReader, type: number): number | undefined {
  if (type === GGUF_TYPE_FLOAT32) {
    const value = reader.bytes(4).readFloatLE();
    return Number.isFinite(value) ? value : undefined;
  }
  if (type === GGUF_TYPE_FLOAT64) {
    const value = reader.bytes(8).readDoubleLE();
    return Number.isFinite(value) ? value : undefined;
  }
  reader.skipValue(type);
  return undefined;
}

/** Contiguous PLE table metadata read from a `qwen4exp` GGUF header (`discover_qwen4_engram_sidecar`). */
export interface GgufQwen4PleMetadata {
  /** `qwen4exp.embedding_length_per_layer_input` (expected row width of `per_layer_token_embd.weight`). */
  readonly width: number;
  /** Sum of contiguous `qwen4exp.ple.head_vocab_sizes` (minimum row count of `per_layer_token_embd.weight`). */
  readonly minRows: number;
}

/** Validated single-tensor standalone Qwen4 Engram sidecar header (`per_layer_token_embd.weight`). */
export interface GgufStandaloneEngramMetadata {
  /** Row width (`dims[0]`). */
  readonly width: number;
  /** Row count (`dims[1]`). */
  readonly rows: number;
  /** GGML tensor dtype code (`0=F32`, `1=F16`, `2=Q4_0`, `3=Q4_1`, `7=Q5_1`, `8=Q8_0`, `20=IQ4NL`, `30=BF16`). */
  readonly dtype: number;
  /** Precision ranking tier matching native `engram_dtype_tier` (lower is higher precision). */
  readonly dtypeTier: number;
}

/** Per-checkpoint sampling defaults embedded under GGUF `general.sampling.*`. */
export interface GgufSamplingMetadata {
  temperature?: number;
  topP?: number;
  topK?: number;
  minP?: number;
  repetitionPenalty?: number;
}

export interface GgufDiscoveryMetadata {
  architecture: string;
  /**
   * True when a `general.architecture = "qwen3"` header carries non-dense
   * markers rejected by native `is_qwen3_dense_main_gguf`
   * (`crates/mlx-core/src/utils/gguf.rs`): legacy Qwen3.5 hybrid metadata
   * (`qwen3.full_attention_interval`, `qwen3.ssm.*`), MoE metadata
   * (`qwen3.expert_count`), or hybrid/MoE tensor descriptors.
   */
  isQwen3NonDense?: boolean;
  chatTemplate?: string;
  /**
   * Whether the GGUF carries the embedded GPT-2 BPE metadata that native
   * `write_embedded_gpt2_tokenizer` (`crates/mlx-core/src/utils/gguf.rs`)
   * reconstructs when no sidecar `tokenizer.json` is present.
   */
  hasEmbeddedGpt2Tokenizer?: boolean;
  /** `clip.vision.projector_type` of a vision projector GGUF (e.g. `"inkling2v"`). */
  projectorType?: string;
  /** `clip.projector_type` of a vision projector GGUF (e.g. `"qwen3vl_merger"`). */
  clipProjectorType?: string;
  /** `clip.has_vision_encoder` of a vision projector GGUF. */
  hasVisionEncoder?: boolean;
  /** `clip.vision.projection_dim` of a vision projector GGUF. */
  projectionDim?: number;
  /** `${architecture}.embedding_length` of the backbone GGUF. */
  embeddingLength?: number;
  /** `${architecture}.context_length` of the backbone GGUF. */
  contextLength?: number;
  /** True when a `qwen4exp` GGUF header carries inline `visual.*` vision tensors. */
  hasInlineVision?: boolean;
  /**
   * `split.count` of a `qwen4exp` GGUF header (decoded via native `GgufMetaValue::as_u32`).
   * Populated only for `architecture === "qwen4exp"`.
   */
  splitCount?: number;
  /**
   * `split.no` of a `qwen4exp` GGUF header (decoded via native `GgufMetaValue::as_u32`).
   * Populated only for `architecture === "qwen4exp"`.
   */
  splitNo?: number;
  /** True when a `qwen4exp` GGUF header already carries `per_layer_token_embd.weight`. */
  hasPerLayerTokenEmbd?: boolean;
  /** Validated PLE metadata of a `qwen4exp` GGUF header, used to match standalone Engram sidecars. */
  qwen4Ple?: GgufQwen4PleMetadata;
  /** Per-checkpoint `general.sampling.*` metadata (`temp`, `top_p`, `top_k`, `min_p`, `penalty_repeat`). */
  sampling?: GgufSamplingMetadata;
}

interface DiscoveryReadResult {
  readonly metadata: GgufDiscoveryMetadata;
  readonly splitCount: bigint | undefined;
  readonly splitNo: bigint | undefined;
  readonly qwen3Tracker: Qwen3TensorShapeTracker | undefined;
}

async function scanQwen3SourceSplitSibling(
  read: GgufByteSource,
  size: number,
  tracker: Qwen3TensorShapeTracker,
  chunk = 64 * 1024,
): Promise<boolean> {
  const reader = new WindowReader(read, size, chunk);
  if ((await reader.bytes(4)).toString() !== 'GGUF') throw new Error('Not a GGUF file');
  if ((await reader.u32()) < 3) throw new Error('Unsupported GGUF version (only v3+ supported)');
  const tensors = await reader.u64();
  const count = await reader.u64();
  checkHeaderCounts(tensors, count);
  const keys = new Set<string>();
  // Native `merge_split_headers` keeps only part 1's metadata and merges only
  // tensor descriptors from parts 2..N, so validate and skip sibling KV pairs.
  for (let index = 0; index < count; index++) {
    const key = await reader.string();
    if (keys.has(key)) throw new Error(`duplicate GGUF metadata key: ${key}`);
    keys.add(key);
    await reader.skipValue(await reader.u32());
  }
  for (let index = 0; index < tensors; index++) {
    const name = await reader.string();
    const rank = await reader.u32();
    if (rank === 0 || rank > 4) throw new Error('invalid GGUF tensor rank');
    reader.skip(rank * 8 + 4 + 8);
    if (tracker.inspect(name)) return true;
  }
  return false;
}

async function scanQwen3SplitSibling(path: string, tracker: Qwen3TensorShapeTracker): Promise<boolean> {
  let file: FileHandle;
  try {
    file = await open(path, constants.O_RDONLY | constants.O_NONBLOCK);
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === 'ENOENT' || code === 'ENOTDIR') return false;
    if (code === 'EISDIR') throw new Error('GGUF path must be a regular file');
    throw error;
  }
  try {
    const info = await file.stat();
    if (!info.isFile()) throw new Error('GGUF path must be a regular file');
    return await scanQwen3SourceSplitSibling(fileSource(file), info.size, tracker);
  } finally {
    await file.close();
  }
}

async function hasNonDenseQwen3SplitSibling(
  path: string,
  splitCount: bigint | undefined,
  splitNo: bigint | undefined,
  tracker: Qwen3TensorShapeTracker,
): Promise<boolean> {
  const dir = dirname(path);
  const name = basename(path);
  const target = splitTargetFor(name, splitCount, splitNo);
  if (target === undefined) return false;
  let siblingNames: string[];
  try {
    const entries = await readdir(dir);
    siblingNames = selectSplitSiblingNames(entries, target);
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === 'ENOENT' || code === 'ENOTDIR') return false;
    siblingNames = fallbackSplitSiblingNames(target);
  }
  for (const siblingName of siblingNames) {
    if (await scanQwen3SplitSibling(join(dir, siblingName), tracker)) return true;
  }
  return false;
}

export async function readGgufDiscoveryMetadata(path: string): Promise<GgufDiscoveryMetadata> {
  let result: DiscoveryReadResult;
  // O_NONBLOCK plus the descriptor type check prevents a renamed FIFO from
  // hanging model discovery in the control-panel worker.
  const file = await open(path, constants.O_RDONLY | constants.O_NONBLOCK);
  try {
    const info = await file.stat();
    if (!info.isFile()) throw new Error('GGUF path must be a regular file');
    result = await readGgufSourceDiscoveryMetadataInternal(fileSource(file), info.size);
  } finally {
    await file.close();
  }
  if (
    result.metadata.architecture === 'qwen3' &&
    !result.metadata.isQwen3NonDense &&
    result.qwen3Tracker !== undefined &&
    (await hasNonDenseQwen3SplitSibling(path, result.splitCount, result.splitNo, result.qwen3Tracker))
  ) {
    return { ...result.metadata, isQwen3NonDense: true };
  }
  return result.metadata;
}

export async function readGgufArchitecture(path: string): Promise<string> {
  return (await readGgufDiscoveryMetadata(path)).architecture;
}

async function readGgufSourceDiscoveryMetadataInternal(
  read: GgufByteSource,
  size: number,
  chunk = 64 * 1024,
): Promise<DiscoveryReadResult> {
  const reader = new WindowReader(read, size, chunk);
  if ((await reader.bytes(4)).toString() !== 'GGUF') throw new Error('Not a GGUF file');
  if ((await reader.u32()) < 3) throw new Error('Unsupported GGUF version (only v3+ supported)');
  const tensors = await reader.u64();
  const count = await reader.u64();
  checkHeaderCounts(tensors, count);
  let architecture: string | undefined;
  let chatTemplate: string | undefined;
  let tokenizerModel: string | undefined;
  let projectorType: string | undefined;
  let clipProjectorType: string | undefined;
  let hasVisionEncoder: boolean | undefined;
  let projectionDim: number | undefined;
  let splitCount: bigint | undefined;
  let splitNo: bigint | undefined;
  let splitCountU32: number | undefined;
  let splitNoU32: number | undefined;
  let pleWidth: number | undefined;
  let hasPleLayers = false;
  let pleHeadOffsets: number[] | undefined;
  let pleHeadVocabSizes: number[] | undefined;
  const embeddingLengths = new Map<string, number>();
  const contextLengths = new Map<string, number>();
  let tokensCount: number | undefined;
  let tokenTypeCount: number | undefined;
  let hasMerges = false;
  let hasQwen3NonDenseKey = false;
  let sampling: GgufSamplingMetadata | undefined;
  const setSampling = <K extends keyof GgufSamplingMetadata>(field: K, value: number): void => {
    sampling ??= {};
    sampling[field] = value;
  };
  const keys = new Set<string>();
  for (let index = 0; index < count; index++) {
    const key = await reader.string();
    if (keys.has(key)) throw new Error(`duplicate GGUF metadata key: ${key}`);
    keys.add(key);
    if (isQwen3NonDenseMetadataKey(key)) hasQwen3NonDenseKey = true;
    const type = await reader.u32();
    if (key === 'general.architecture') {
      architecture = type === GGUF_TYPE_STRING ? await reader.string() : undefined;
      if (type !== GGUF_TYPE_STRING) await reader.skipValue(type);
    } else if (key === 'split.count') {
      const split = await readSplitKeyValues(reader, type);
      splitCount = split.raw;
      splitCountU32 = split.u32;
    } else if (key === 'split.no') {
      const split = await readSplitKeyValues(reader, type);
      splitNo = split.raw;
      splitNoU32 = split.u32;
    } else if (key === 'qwen4exp.embedding_length_per_layer_input') {
      pleWidth = await readUnsignedIntValue(reader, type);
    } else if (key === 'qwen4exp.ple.layers') {
      hasPleLayers = (await readNonNegativeIntArray(reader, type)) !== undefined;
    } else if (key === 'qwen4exp.ple.head_offsets') {
      pleHeadOffsets = await readNonNegativeIntArray(reader, type);
    } else if (key === 'qwen4exp.ple.head_vocab_sizes') {
      pleHeadVocabSizes = await readNonNegativeIntArray(reader, type);
    } else if (key === 'tokenizer.chat_template' && type === GGUF_TYPE_STRING) {
      const length = await reader.length();
      if (length <= MAX_CHAT_TEMPLATE_BYTES) {
        chatTemplate = new TextDecoder('utf-8').decode(await reader.bytes(length));
      } else {
        reader.skip(length);
      }
    } else if (key === 'tokenizer.ggml.model' && type === GGUF_TYPE_STRING) {
      const length = await reader.length();
      if (length <= MAX_TOKENIZER_MODEL_BYTES) {
        tokenizerModel = new TextDecoder('utf-8').decode(await reader.bytes(length));
      } else {
        reader.skip(length);
      }
    } else if (key === 'clip.vision.projector_type' && type === GGUF_TYPE_STRING) {
      const length = await reader.length();
      if (length <= MAX_PROJECTOR_TYPE_BYTES) {
        projectorType = new TextDecoder('utf-8').decode(await reader.bytes(length));
      } else {
        reader.skip(length);
      }
    } else if (key === 'clip.projector_type' && type === GGUF_TYPE_STRING) {
      const length = await reader.length();
      if (length <= MAX_PROJECTOR_TYPE_BYTES) {
        clipProjectorType = new TextDecoder('utf-8').decode(await reader.bytes(length));
      } else {
        reader.skip(length);
      }
    } else if (key === 'clip.has_vision_encoder' && type === GGUF_TYPE_BOOL) {
      hasVisionEncoder = (await reader.bytes(1))[0] !== 0;
    } else if (key === 'clip.vision.projection_dim') {
      projectionDim = await readUnsignedIntValue(reader, type);
    } else if (key.endsWith(EMBEDDING_LENGTH_SUFFIX)) {
      const value = await readUnsignedIntValue(reader, type);
      if (value !== undefined) embeddingLengths.set(key.slice(0, -EMBEDDING_LENGTH_SUFFIX.length), value);
    } else if (key.endsWith(CONTEXT_LENGTH_SUFFIX)) {
      const value = await readUnsignedIntValue(reader, type);
      if (value !== undefined && value > 0) contextLengths.set(key.slice(0, -CONTEXT_LENGTH_SUFFIX.length), value);
    } else if (key === 'general.sampling.temp') {
      const value = await readFloatValue(reader, type);
      if (value !== undefined && value >= 0) setSampling('temperature', value);
    } else if (key === 'general.sampling.top_p') {
      const value = await readFloatValue(reader, type);
      if (value !== undefined && value >= 0) setSampling('topP', value);
    } else if (key === 'general.sampling.top_k') {
      const value = await readUnsignedIntValue(reader, type);
      if (value !== undefined && value <= MAX_INT32) setSampling('topK', value);
    } else if (key === 'general.sampling.min_p') {
      const value = await readFloatValue(reader, type);
      if (value !== undefined && value >= 0) setSampling('minP', value);
    } else if (key === 'general.sampling.penalty_repeat') {
      const value = await readFloatValue(reader, type);
      if (value !== undefined && value > 0) setSampling('repetitionPenalty', value);
    } else if (key === 'tokenizer.ggml.tokens' && type === GGUF_TYPE_ARRAY) {
      const element = await reader.u32();
      const length = await reader.length();
      if (element === GGUF_TYPE_STRING) tokensCount = length;
      await reader.skipArrayBody(element, length);
    } else if (key === 'tokenizer.ggml.token_type' && type === GGUF_TYPE_ARRAY) {
      const element = await reader.u32();
      const length = await reader.length();
      if (element === GGUF_TYPE_INT32) tokenTypeCount = length;
      await reader.skipArrayBody(element, length);
    } else if (key === 'tokenizer.ggml.merges' && type === GGUF_TYPE_ARRAY) {
      const element = await reader.u32();
      const length = await reader.length();
      if (element === GGUF_TYPE_STRING) hasMerges = true;
      await reader.skipArrayBody(element, length);
    } else {
      await reader.skipValue(type);
    }
  }
  if (!architecture) throw new Error('GGUF does not declare a non-empty general.architecture');
  let isQwen3NonDense = architecture === 'qwen3' && hasQwen3NonDenseKey;
  let hasInlineVision = false;
  let hasPerLayerTokenEmbd = false;
  const qwen3Tracker = architecture === 'qwen3' && !isQwen3NonDense ? new Qwen3TensorShapeTracker() : undefined;
  const scanQwen4Tensors = architecture === 'qwen4exp';
  if ((qwen3Tracker !== undefined || scanQwen4Tensors) && tensors > 0) {
    for (let index = 0; index < tensors; index++) {
      const name = await reader.string();
      const rank = await reader.u32();
      if (rank === 0 || rank > 4) throw new Error('invalid GGUF tensor rank');
      reader.skip(rank * 8 + 4 + 8);
      if (qwen3Tracker !== undefined && qwen3Tracker.inspect(name)) {
        isQwen3NonDense = true;
        break;
      }
      if (scanQwen4Tensors) {
        if (name.startsWith('visual.')) hasInlineVision = true;
        if (name === 'per_layer_token_embd.weight') hasPerLayerTokenEmbd = true;
        if (hasInlineVision && hasPerLayerTokenEmbd) break;
      }
    }
  }
  const embeddingLength = embeddingLengths.get(architecture);
  const contextLength = contextLengths.get(architecture);
  const qwen4Ple =
    architecture === 'qwen4exp'
      ? buildQwen4PleMetadata(pleWidth, hasPleLayers, pleHeadOffsets, pleHeadVocabSizes)
      : undefined;
  const hasEmbeddedGpt2Tokenizer =
    tokenizerModel === 'gpt2' &&
    tokensCount !== undefined &&
    tokenTypeCount !== undefined &&
    tokensCount === tokenTypeCount &&
    hasMerges;
  return {
    metadata: {
      architecture,
      ...(isQwen3NonDense ? { isQwen3NonDense: true } : {}),
      ...(chatTemplate !== undefined ? { chatTemplate } : {}),
      ...(hasEmbeddedGpt2Tokenizer ? { hasEmbeddedGpt2Tokenizer: true } : {}),
      ...(projectorType !== undefined ? { projectorType } : {}),
      ...(clipProjectorType !== undefined ? { clipProjectorType } : {}),
      ...(hasVisionEncoder !== undefined ? { hasVisionEncoder } : {}),
      ...(projectionDim !== undefined ? { projectionDim } : {}),
      ...(embeddingLength !== undefined ? { embeddingLength } : {}),
      ...(contextLength !== undefined ? { contextLength } : {}),
      ...(hasInlineVision ? { hasInlineVision: true } : {}),
      ...(architecture === 'qwen4exp' && splitCountU32 !== undefined ? { splitCount: splitCountU32 } : {}),
      ...(architecture === 'qwen4exp' && splitNoU32 !== undefined ? { splitNo: splitNoU32 } : {}),
      ...(hasPerLayerTokenEmbd ? { hasPerLayerTokenEmbd: true } : {}),
      ...(qwen4Ple !== undefined ? { qwen4Ple } : {}),
      ...(sampling !== undefined ? { sampling } : {}),
    },
    splitCount,
    splitNo,
    qwen3Tracker: isQwen3NonDense ? undefined : qwen3Tracker,
  };
}

async function readAlignmentValue(reader: HeaderCursor, type: number): Promise<bigint | undefined> {
  if (type === GGUF_TYPE_UINT8) return BigInt((await reader.bytes(1)).readUInt8());
  if (type === GGUF_TYPE_UINT16) return BigInt((await reader.bytes(2)).readUInt16LE());
  if (type === GGUF_TYPE_UINT32) return BigInt((await reader.bytes(4)).readUInt32LE());
  if (type === GGUF_TYPE_INT32) return BigInt.asUintN(64, BigInt((await reader.bytes(4)).readInt32LE()));
  if (type === GGUF_TYPE_UINT64) return (await reader.bytes(8)).readBigUInt64LE();
  if (type === GGUF_TYPE_INT64) return BigInt.asUintN(64, (await reader.bytes(8)).readBigInt64LE());
  await reader.skipValue(type);
  return undefined;
}

/**
 * Validate a standalone Qwen4 Engram sidecar GGUF (`engram/*engram*.gguf_file`)
 * matching native `discover_qwen4_engram_sidecar` (`crates/mlx-core/src/utils/gguf.rs`):
 * non-split GGUF v3+, single 2-D `per_layer_token_embd.weight` tensor with a
 * supported Engram dtype, block-aligned width, aligned offset, and in-bounds payload.
 * Returns `undefined` when unreadable, malformed, wrong-tensor, unsupported-dtype,
 * or truncated.
 */
export async function readStandaloneQwen4EngramMetadata(
  path: string,
): Promise<GgufStandaloneEngramMetadata | undefined> {
  let file: FileHandle | undefined;
  try {
    file = await open(path, constants.O_RDONLY | constants.O_NONBLOCK);
    const info = await file.stat();
    if (!info.isFile()) return undefined;
    const reader = new WindowReader(fileSource(file), info.size, 64 * 1024);
    if ((await reader.bytes(4)).toString() !== 'GGUF') return undefined;
    if ((await reader.u32()) < 3) return undefined;
    const tensors = await reader.u64();
    const count = await reader.u64();
    checkHeaderCounts(tensors, count);
    if (tensors !== 1) return undefined;
    let alignment = DEFAULT_GGUF_ALIGNMENT;
    const keys = new Set<string>();
    for (let index = 0; index < count; index++) {
      const key = await reader.string();
      if (keys.has(key)) return undefined;
      keys.add(key);
      const type = await reader.u32();
      if (key === 'general.alignment') {
        const value = await readAlignmentValue(reader, type);
        if (value === undefined || value === 0n || value > MAX_GGUF_ALIGNMENT || (value & (value - 1n)) !== 0n) {
          return undefined;
        }
        alignment = value;
      } else if (key === 'split.no') {
        if ((await readUnsignedIntValue(reader, type)) !== 0) return undefined;
      } else if (key === 'split.count') {
        const splitCount = await readUnsignedIntValue(reader, type);
        if (splitCount === undefined || splitCount > 1) return undefined;
      } else {
        await reader.skipValue(type);
      }
    }
    const name = await reader.string();
    if (name !== 'per_layer_token_embd.weight') return undefined;
    const rank = await reader.u32();
    if (rank !== 2) return undefined;
    const width = (await reader.bytes(8)).readBigUInt64LE();
    const rows = (await reader.bytes(8)).readBigUInt64LE();
    if (
      width === 0n ||
      rows === 0n ||
      width > BigInt(Number.MAX_SAFE_INTEGER) ||
      rows > BigInt(Number.MAX_SAFE_INTEGER)
    ) {
      return undefined;
    }
    const dtype = await reader.u32();
    const dtypeTier = QWEN4_ENGRAM_DTYPE_TIER.get(dtype);
    if (dtypeTier === undefined) return undefined;
    const dataSize = ggufTensorByteSize([width, rows], dtype);
    if (dataSize === undefined) return undefined;
    const offset = (await reader.bytes(8)).readBigUInt64LE();
    if (offset % alignment !== 0n) return undefined;
    const headerEnd = BigInt(reader.position);
    const dataOffset = ((headerEnd + alignment - 1n) / alignment) * alignment;
    const tensorEnd = dataOffset + offset + dataSize;
    if (tensorEnd > MAX_UINT64 || tensorEnd > BigInt(info.size)) return undefined;
    return {
      width: Number(width),
      rows: Number(rows),
      dtype,
      dtypeTier,
    };
  } catch {
    return undefined;
  } finally {
    if (file !== undefined) {
      await file.close().catch(() => undefined);
    }
  }
}

/**
 * Validate a GGUF split shard (`00002-of-NNNNN.gguf` .. `NNNNN-of-NNNNN.gguf`):
 * regular file, valid GGUF v3+ header without duplicate keys or tensor names,
 * matching `split.no` and `split.count`, at least one tensor, block-aligned
 * dimensions with a known GGML dtype, aligned offsets, and every tensor's
 * payload within `fileSize` (matching native `parse_gguf` + `check_tensor_bounds`).
 */
export async function isValidGgufSplitPart(
  path: string,
  expectedSplitNo: number,
  expectedSplitCount: number,
): Promise<boolean> {
  if (
    !Number.isSafeInteger(expectedSplitNo) ||
    !Number.isSafeInteger(expectedSplitCount) ||
    expectedSplitCount < 2 ||
    expectedSplitCount > MAX_SPLIT_SHARDS ||
    expectedSplitNo < 0 ||
    expectedSplitNo >= expectedSplitCount
  ) {
    return false;
  }
  let file: FileHandle | undefined;
  try {
    file = await open(path, constants.O_RDONLY | constants.O_NONBLOCK);
    const info = await file.stat();
    if (!info.isFile()) return false;
    const fileSize = BigInt(info.size);
    const reader = new WindowReader(fileSource(file), info.size, 64 * 1024);
    if ((await reader.bytes(4)).toString() !== 'GGUF') return false;
    if ((await reader.u32()) < 3) return false;
    const tensors = await reader.u64();
    const count = await reader.u64();
    checkHeaderCounts(tensors, count);
    if (tensors === 0) return false;

    let alignment = DEFAULT_GGUF_ALIGNMENT;
    let splitNo: number | undefined;
    let splitCount: number | undefined;
    const keys = new Set<string>();
    for (let index = 0; index < count; index++) {
      const key = await reader.string();
      if (keys.has(key)) return false;
      keys.add(key);
      const type = await reader.u32();
      if (key === 'general.alignment') {
        const value = await readAlignmentValue(reader, type);
        if (value === undefined || value === 0n || value > MAX_GGUF_ALIGNMENT || (value & (value - 1n)) !== 0n) {
          return false;
        }
        alignment = value;
      } else if (key === 'split.no') {
        splitNo = (await readSplitKeyValues(reader, type)).u32;
      } else if (key === 'split.count') {
        splitCount = (await readSplitKeyValues(reader, type)).u32;
      } else {
        await reader.skipValue(type);
      }
    }

    if (splitNo !== expectedSplitNo || splitCount !== expectedSplitCount) return false;

    const tensorNames = new Set<string>();
    const tensorBounds: Array<{ readonly offset: bigint; readonly byteSize: bigint }> = [];
    for (let index = 0; index < tensors; index++) {
      const name = await reader.string();
      if (tensorNames.has(name)) return false;
      tensorNames.add(name);
      const rank = await reader.u32();
      if (rank === 0 || rank > 4) return false;
      const dims: bigint[] = [];
      for (let d = 0; d < rank; d++) {
        dims.push((await reader.bytes(8)).readBigUInt64LE());
      }
      const dtype = await reader.u32();
      const byteSize = ggufTensorByteSize(dims, dtype);
      if (byteSize === undefined) return false;
      const offset = (await reader.bytes(8)).readBigUInt64LE();
      if (offset % alignment !== 0n) return false;
      tensorBounds.push({ offset, byteSize });
    }

    const headerEnd = BigInt(reader.position);
    const dataOffset = ((headerEnd + alignment - 1n) / alignment) * alignment;
    if (dataOffset > fileSize) return false;
    for (const { offset, byteSize } of tensorBounds) {
      const tensorEnd = dataOffset + offset + byteSize;
      if (tensorEnd > MAX_UINT64 || tensorEnd > fileSize) return false;
    }
    return true;
  } catch {
    return false;
  } finally {
    if (file !== undefined) {
      await file.close().catch(() => undefined);
    }
  }
}

/** `general.architecture` (plus lightweight tokenizer/template metadata) of a GGUF source, read in one pass. */
export async function readGgufSourceDiscoveryMetadata(
  read: GgufByteSource,
  size: number,
  chunk = 64 * 1024,
): Promise<GgufDiscoveryMetadata> {
  return (await readGgufSourceDiscoveryMetadataInternal(read, size, chunk)).metadata;
}

/** `general.architecture` of a GGUF source, read through one `chunk`-byte window. */
export async function readGgufSourceArchitecture(
  read: GgufByteSource,
  size: number,
  chunk = 64 * 1024,
): Promise<string> {
  return (await readGgufSourceDiscoveryMetadata(read, size, chunk)).architecture;
}

/**
 * {@link HeaderCursor} for a caller that cannot wait: the same checks, over a descriptor read with `readSync` through
 * one `chunk`-byte window.
 */
class SyncWindowReader {
  position = 0;
  private window: Buffer = Buffer.alloc(0);
  private start = 0;

  constructor(
    private readonly fd: number,
    private readonly size: number,
    private readonly chunk: number,
  ) {}

  skip(length: number): void {
    if (!Number.isSafeInteger(length) || length < 0 || length > this.size - this.position) {
      throw new Error('Truncated or oversized GGUF metadata');
    }
    this.position += length;
    checkHeaderEnd(this.position);
  }

  bytes(length: number): Buffer {
    const position = this.position;
    this.skip(length);
    if (length > MAX_GGUF_LENGTH) throw new Error('GGUF string exceeds maximum length');
    const end = position + length;
    if (position < this.start || end > this.start + this.window.length) {
      const window = Buffer.alloc(Math.min(Math.max(this.chunk, length), this.size - position));
      let at = 0;
      while (at < window.length) {
        const read = readSync(this.fd, window, at, window.length - at, position + at);
        if (read === 0) break;
        at += read;
      }
      if (position + at < end) throw new Error('Truncated GGUF metadata');
      this.window = window.subarray(0, at);
      this.start = position;
    }
    return this.window.subarray(position - this.start, end - this.start);
  }

  u32(): number {
    return this.bytes(4).readUInt32LE();
  }
  u64(): number {
    const value = this.bytes(8).readBigUInt64LE();
    if (value > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('Oversized GGUF metadata length');
    return Number(value);
  }
  length(): number {
    const length = this.u64();
    if (length > MAX_GGUF_LENGTH) throw new Error('GGUF metadata exceeds maximum length');
    return length;
  }
  string(): string {
    return new TextDecoder('utf-8', { fatal: true }).decode(this.bytes(this.length()));
  }

  skipArrayBody(element: number, count: number, depth = 0): void {
    if (depth > 16) throw new Error('Unsupported GGUF metadata type');
    const elementSize = SCALAR_BYTES.get(element);
    if (elementSize !== undefined) return this.skip(count * elementSize);
    if (element !== 8 && element !== 9) throw new Error('Unsupported GGUF array element type');
    for (let index = 0; index < count; index++) this.skipValue(element, depth + 1);
  }

  skipValue(type: number, depth = 0): void {
    const size = SCALAR_BYTES.get(type);
    if (size !== undefined) return this.skip(size);
    if (type === 8) return this.skip(this.length());
    if (type !== 9 || depth > 16) throw new Error('Unsupported GGUF metadata type');
    const element = this.u32();
    const count = this.length();
    this.skipArrayBody(element, count, depth);
  }
}

function scanQwen3SplitSiblingSync(path: string, tracker: Qwen3TensorShapeTracker): boolean {
  let fd: number;
  try {
    fd = openSync(path, constants.O_RDONLY | constants.O_NONBLOCK);
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === 'ENOENT' || code === 'ENOTDIR') return false;
    if (code === 'EISDIR') throw new Error('GGUF path must be a regular file');
    throw error;
  }
  try {
    const info = fstatSync(fd);
    if (!info.isFile()) throw new Error('GGUF path must be a regular file');
    const reader = new SyncWindowReader(fd, info.size, 64 * 1024);
    if (reader.bytes(4).toString() !== 'GGUF') throw new Error('Not a GGUF file');
    if (reader.u32() < 3) throw new Error('Unsupported GGUF version (only v3+ supported)');
    const tensors = reader.u64();
    const count = reader.u64();
    checkHeaderCounts(tensors, count);
    const keys = new Set<string>();
    // Native `merge_split_headers` keeps only part 1's metadata and merges only
    // tensor descriptors from parts 2..N, so validate and skip sibling KV pairs.
    for (let index = 0; index < count; index++) {
      const key = reader.string();
      if (keys.has(key)) throw new Error(`duplicate GGUF metadata key: ${key}`);
      keys.add(key);
      reader.skipValue(reader.u32());
    }
    for (let index = 0; index < tensors; index++) {
      const name = reader.string();
      const rank = reader.u32();
      if (rank === 0 || rank > 4) throw new Error('invalid GGUF tensor rank');
      reader.skip(rank * 8 + 4 + 8);
      if (tracker.inspect(name)) return true;
    }
    return false;
  } finally {
    closeSync(fd);
  }
}

function hasNonDenseQwen3SplitSiblingSync(
  path: string,
  splitCount: bigint | undefined,
  splitNo: bigint | undefined,
  tracker: Qwen3TensorShapeTracker,
): boolean {
  const dir = dirname(path);
  const name = basename(path);
  const target = splitTargetFor(name, splitCount, splitNo);
  if (target === undefined) return false;
  let siblingNames: string[];
  try {
    const entries = readdirSync(dir);
    siblingNames = selectSplitSiblingNames(entries, target);
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === 'ENOENT' || code === 'ENOTDIR') return false;
    siblingNames = fallbackSplitSiblingNames(target);
  }
  for (const siblingName of siblingNames) {
    if (scanQwen3SplitSiblingSync(join(dir, siblingName), tracker)) return true;
  }
  return false;
}

function readGgufSingleDiscoveryMetadataSync(path: string): DiscoveryReadResult {
  const fd = openSync(path, constants.O_RDONLY | constants.O_NONBLOCK);
  try {
    const info = fstatSync(fd);
    if (!info.isFile()) throw new Error('GGUF path must be a regular file');
    const reader = new SyncWindowReader(fd, info.size, 64 * 1024);
    if (reader.bytes(4).toString() !== 'GGUF') throw new Error('Not a GGUF file');
    if (reader.u32() < 3) throw new Error('Unsupported GGUF version (only v3+ supported)');
    const tensors = reader.u64();
    const count = reader.u64();
    checkHeaderCounts(tensors, count);
    let architecture: string | undefined;
    let chatTemplate: string | undefined;
    let tokenizerModel: string | undefined;
    let projectorType: string | undefined;
    let clipProjectorType: string | undefined;
    let hasVisionEncoder: boolean | undefined;
    let projectionDim: number | undefined;
    let splitCount: bigint | undefined;
    let splitNo: bigint | undefined;
    let splitCountU32: number | undefined;
    let splitNoU32: number | undefined;
    let pleWidth: number | undefined;
    let hasPleLayers = false;
    let pleHeadOffsets: number[] | undefined;
    let pleHeadVocabSizes: number[] | undefined;
    const embeddingLengths = new Map<string, number>();
    const contextLengths = new Map<string, number>();
    let tokensCount: number | undefined;
    let tokenTypeCount: number | undefined;
    let hasMerges = false;
    let hasQwen3NonDenseKey = false;
    let sampling: GgufSamplingMetadata | undefined;
    const setSampling = <K extends keyof GgufSamplingMetadata>(field: K, value: number): void => {
      sampling ??= {};
      sampling[field] = value;
    };
    const keys = new Set<string>();
    for (let index = 0; index < count; index++) {
      const key = reader.string();
      if (keys.has(key)) throw new Error(`duplicate GGUF metadata key: ${key}`);
      keys.add(key);
      if (isQwen3NonDenseMetadataKey(key)) hasQwen3NonDenseKey = true;
      const type = reader.u32();
      if (key === 'general.architecture') {
        architecture = type === GGUF_TYPE_STRING ? reader.string() : undefined;
        if (type !== GGUF_TYPE_STRING) reader.skipValue(type);
      } else if (key === 'split.count') {
        const split = readSplitKeyValuesSync(reader, type);
        splitCount = split.raw;
        splitCountU32 = split.u32;
      } else if (key === 'split.no') {
        const split = readSplitKeyValuesSync(reader, type);
        splitNo = split.raw;
        splitNoU32 = split.u32;
      } else if (key === 'qwen4exp.embedding_length_per_layer_input') {
        pleWidth = readUnsignedIntValueSync(reader, type);
      } else if (key === 'qwen4exp.ple.layers') {
        hasPleLayers = readNonNegativeIntArraySync(reader, type) !== undefined;
      } else if (key === 'qwen4exp.ple.head_offsets') {
        pleHeadOffsets = readNonNegativeIntArraySync(reader, type);
      } else if (key === 'qwen4exp.ple.head_vocab_sizes') {
        pleHeadVocabSizes = readNonNegativeIntArraySync(reader, type);
      } else if (key === 'tokenizer.chat_template' && type === GGUF_TYPE_STRING) {
        const length = reader.length();
        if (length <= MAX_CHAT_TEMPLATE_BYTES) {
          chatTemplate = new TextDecoder('utf-8').decode(reader.bytes(length));
        } else {
          reader.skip(length);
        }
      } else if (key === 'tokenizer.ggml.model' && type === GGUF_TYPE_STRING) {
        const length = reader.length();
        if (length <= MAX_TOKENIZER_MODEL_BYTES) {
          tokenizerModel = new TextDecoder('utf-8').decode(reader.bytes(length));
        } else {
          reader.skip(length);
        }
      } else if (key === 'clip.vision.projector_type' && type === GGUF_TYPE_STRING) {
        const length = reader.length();
        if (length <= MAX_PROJECTOR_TYPE_BYTES) {
          projectorType = new TextDecoder('utf-8').decode(reader.bytes(length));
        } else {
          reader.skip(length);
        }
      } else if (key === 'clip.projector_type' && type === GGUF_TYPE_STRING) {
        const length = reader.length();
        if (length <= MAX_PROJECTOR_TYPE_BYTES) {
          clipProjectorType = new TextDecoder('utf-8').decode(reader.bytes(length));
        } else {
          reader.skip(length);
        }
      } else if (key === 'clip.has_vision_encoder' && type === GGUF_TYPE_BOOL) {
        hasVisionEncoder = reader.bytes(1)[0] !== 0;
      } else if (key === 'clip.vision.projection_dim') {
        projectionDim = readUnsignedIntValueSync(reader, type);
      } else if (key.endsWith(EMBEDDING_LENGTH_SUFFIX)) {
        const value = readUnsignedIntValueSync(reader, type);
        if (value !== undefined) embeddingLengths.set(key.slice(0, -EMBEDDING_LENGTH_SUFFIX.length), value);
      } else if (key.endsWith(CONTEXT_LENGTH_SUFFIX)) {
        const value = readUnsignedIntValueSync(reader, type);
        if (value !== undefined && value > 0) contextLengths.set(key.slice(0, -CONTEXT_LENGTH_SUFFIX.length), value);
      } else if (key === 'general.sampling.temp') {
        const value = readFloatValueSync(reader, type);
        if (value !== undefined && value >= 0) setSampling('temperature', value);
      } else if (key === 'general.sampling.top_p') {
        const value = readFloatValueSync(reader, type);
        if (value !== undefined && value >= 0) setSampling('topP', value);
      } else if (key === 'general.sampling.top_k') {
        const value = readUnsignedIntValueSync(reader, type);
        if (value !== undefined && value <= MAX_INT32) setSampling('topK', value);
      } else if (key === 'general.sampling.min_p') {
        const value = readFloatValueSync(reader, type);
        if (value !== undefined && value >= 0) setSampling('minP', value);
      } else if (key === 'general.sampling.penalty_repeat') {
        const value = readFloatValueSync(reader, type);
        if (value !== undefined && value > 0) setSampling('repetitionPenalty', value);
      } else if (key === 'tokenizer.ggml.tokens' && type === GGUF_TYPE_ARRAY) {
        const element = reader.u32();
        const length = reader.length();
        if (element === GGUF_TYPE_STRING) tokensCount = length;
        reader.skipArrayBody(element, length);
      } else if (key === 'tokenizer.ggml.token_type' && type === GGUF_TYPE_ARRAY) {
        const element = reader.u32();
        const length = reader.length();
        if (element === GGUF_TYPE_INT32) tokenTypeCount = length;
        reader.skipArrayBody(element, length);
      } else if (key === 'tokenizer.ggml.merges' && type === GGUF_TYPE_ARRAY) {
        const element = reader.u32();
        const length = reader.length();
        if (element === GGUF_TYPE_STRING) hasMerges = true;
        reader.skipArrayBody(element, length);
      } else {
        reader.skipValue(type);
      }
    }
    if (!architecture) throw new Error('GGUF does not declare a non-empty general.architecture');
    let isQwen3NonDense = architecture === 'qwen3' && hasQwen3NonDenseKey;
    let hasInlineVision = false;
    let hasPerLayerTokenEmbd = false;
    const qwen3Tracker = architecture === 'qwen3' && !isQwen3NonDense ? new Qwen3TensorShapeTracker() : undefined;
    const scanQwen4Tensors = architecture === 'qwen4exp';
    if ((qwen3Tracker !== undefined || scanQwen4Tensors) && tensors > 0) {
      for (let index = 0; index < tensors; index++) {
        const name = reader.string();
        const rank = reader.u32();
        if (rank === 0 || rank > 4) throw new Error('invalid GGUF tensor rank');
        reader.skip(rank * 8 + 4 + 8);
        if (qwen3Tracker !== undefined && qwen3Tracker.inspect(name)) {
          isQwen3NonDense = true;
          break;
        }
        if (scanQwen4Tensors) {
          if (name.startsWith('visual.')) hasInlineVision = true;
          if (name === 'per_layer_token_embd.weight') hasPerLayerTokenEmbd = true;
          if (hasInlineVision && hasPerLayerTokenEmbd) break;
        }
      }
    }
    const embeddingLength = embeddingLengths.get(architecture);
    const contextLength = contextLengths.get(architecture);
    const qwen4Ple =
      architecture === 'qwen4exp'
        ? buildQwen4PleMetadata(pleWidth, hasPleLayers, pleHeadOffsets, pleHeadVocabSizes)
        : undefined;
    const hasEmbeddedGpt2Tokenizer =
      tokenizerModel === 'gpt2' &&
      tokensCount !== undefined &&
      tokenTypeCount !== undefined &&
      tokensCount === tokenTypeCount &&
      hasMerges;
    return {
      metadata: {
        architecture,
        ...(isQwen3NonDense ? { isQwen3NonDense: true } : {}),
        ...(chatTemplate !== undefined ? { chatTemplate } : {}),
        ...(hasEmbeddedGpt2Tokenizer ? { hasEmbeddedGpt2Tokenizer: true } : {}),
        ...(projectorType !== undefined ? { projectorType } : {}),
        ...(clipProjectorType !== undefined ? { clipProjectorType } : {}),
        ...(hasVisionEncoder !== undefined ? { hasVisionEncoder } : {}),
        ...(projectionDim !== undefined ? { projectionDim } : {}),
        ...(embeddingLength !== undefined ? { embeddingLength } : {}),
        ...(contextLength !== undefined ? { contextLength } : {}),
        ...(hasInlineVision ? { hasInlineVision: true } : {}),
        ...(architecture === 'qwen4exp' && splitCountU32 !== undefined ? { splitCount: splitCountU32 } : {}),
        ...(architecture === 'qwen4exp' && splitNoU32 !== undefined ? { splitNo: splitNoU32 } : {}),
        ...(hasPerLayerTokenEmbd ? { hasPerLayerTokenEmbd: true } : {}),
        ...(qwen4Ple !== undefined ? { qwen4Ple } : {}),
        ...(sampling !== undefined ? { sampling } : {}),
      },
      splitCount,
      splitNo,
      qwen3Tracker: isQwen3NonDense ? undefined : qwen3Tracker,
    };
  } finally {
    closeSync(fd);
  }
}

/** {@link readGgufDiscoveryMetadata} without waiting, for a synchronous caller. */
export function readGgufDiscoveryMetadataSync(path: string): GgufDiscoveryMetadata {
  const result = readGgufSingleDiscoveryMetadataSync(path);
  if (
    result.metadata.architecture === 'qwen3' &&
    !result.metadata.isQwen3NonDense &&
    result.qwen3Tracker !== undefined &&
    hasNonDenseQwen3SplitSiblingSync(path, result.splitCount, result.splitNo, result.qwen3Tracker)
  ) {
    return { ...result.metadata, isQwen3NonDense: true };
  }
  return result.metadata;
}

/** {@link readGgufArchitecture} without waiting, for a synchronous caller: the same answer and the same refusals. */
export function readGgufArchitectureSync(path: string): string {
  return readGgufDiscoveryMetadataSync(path).architecture;
}

/** Minimal target text-decoder geometry needed to validate a Muse-Glimmer DFlash/DFlash2 GGUF. */
export interface MuseDFlashTargetGeometry {
  readonly hiddenSize: number;
  readonly numHiddenLayers: number;
  readonly vocabSize: number;
}

function isPlainJsonObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function readPositiveSafeInteger(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0 ? value : undefined;
}

/**
 * Extract target text-decoder geometry (`hidden_size`, `num_hidden_layers`, `vocab_size`)
 * from a parsed Muse-Glimmer `config.json`, matching Rust `MuseGlimmerConfig::from_json_str`.
 * Reads from `text_config` when present (falling back to top-level keys only when
 * `text_config` is omitted) and returns `null` if any field is missing or not a positive
 * safe integer.
 */
export function parseMuseTargetGeometryFromConfig(config: unknown): MuseDFlashTargetGeometry | null {
  if (!isPlainJsonObject(config)) return null;
  let source: Record<string, unknown>;
  if (config.text_config !== undefined) {
    if (!isPlainJsonObject(config.text_config)) return null;
    source = config.text_config;
  } else {
    source = config;
  }
  const hiddenSize = readPositiveSafeInteger(source.hidden_size);
  const numHiddenLayers = readPositiveSafeInteger(source.num_hidden_layers);
  const vocabSize = readPositiveSafeInteger(source.vocab_size);
  if (hiddenSize === undefined || numHiddenLayers === undefined || vocabSize === undefined) {
    return null;
  }
  return { hiddenSize, numHiddenLayers, vocabSize };
}

const GGML_TYPE_F32 = 0;
const GGML_TYPE_F16 = 1;
const GGML_TYPE_BF16 = 30;
const GGML_TYPE_NVFP4 = 40;
const GGML_TYPE_PQ2_0 = 142;
const GGML_PQ2_0_LAYOUT: GgmlTypeLayout = { blockSize: 128n, typeSize: 34n };

/**
 * Resolve the GGML block layout accepted by native `GgufTensorType::from_u32`
 * (`crates/mlx-core/src/utils/gguf.rs`): omits `Q8_K = 15`, integer/F64 types
 * `24..=28`, and all unknown codes, while accepting `PQ2_0 = 142`.
 */
function museDflashGgmlTypeLayout(dtype: number): GgmlTypeLayout | undefined {
  if (dtype === GGML_TYPE_PQ2_0) return GGML_PQ2_0_LAYOUT;
  if (dtype >= 24 && dtype <= 28) return undefined;
  return GGML_TYPE_LAYOUT.get(dtype);
}

function readAlignmentValueSync(reader: SyncWindowReader, type: number): bigint | undefined {
  if (type === GGUF_TYPE_UINT8) return BigInt(reader.bytes(1).readUInt8());
  if (type === GGUF_TYPE_UINT16) return BigInt(reader.bytes(2).readUInt16LE());
  if (type === GGUF_TYPE_UINT32) return BigInt(reader.bytes(4).readUInt32LE());
  if (type === GGUF_TYPE_INT32) return BigInt.asUintN(64, BigInt(reader.bytes(4).readInt32LE()));
  if (type === GGUF_TYPE_UINT64) return reader.bytes(8).readBigUInt64LE();
  if (type === GGUF_TYPE_INT64) return BigInt.asUintN(64, reader.bytes(8).readBigInt64LE());
  reader.skipValue(type);
  return undefined;
}

function readF32MetaValueSync(reader: SyncWindowReader, type: number): number | undefined {
  if (type === GGUF_TYPE_FLOAT32) return reader.bytes(4).readFloatLE();
  if (type === GGUF_TYPE_FLOAT64) return Math.fround(reader.bytes(8).readDoubleLE());
  reader.skipValue(type);
  return undefined;
}

/**
 * Decode `dflash.target_layers` matching native `muse_dflash_config_value` and
 * `MuseGlimmerDFlashConfig::validate`: non-empty array of `u32`/`i32`/`u64`/`i64`
 * strictly-ascending 1-based layer indices fitting in `u32`, returned 0-based.
 */
function readDflashTargetLayersSync(reader: SyncWindowReader, type: number): number[] | undefined {
  if (type !== GGUF_TYPE_ARRAY) {
    reader.skipValue(type);
    return undefined;
  }
  const element = reader.u32();
  const length = reader.length();
  if (
    element !== GGUF_TYPE_UINT32 &&
    element !== GGUF_TYPE_INT32 &&
    element !== GGUF_TYPE_UINT64 &&
    element !== GGUF_TYPE_INT64
  ) {
    reader.skipArrayBody(element, length);
    return undefined;
  }
  if (length === 0) return undefined;
  const layers: number[] = [];
  let previous: number | undefined;
  for (let i = 0; i < length; i++) {
    let raw: bigint;
    if (element === GGUF_TYPE_UINT32) {
      raw = BigInt(reader.bytes(4).readUInt32LE());
    } else if (element === GGUF_TYPE_INT32) {
      raw = BigInt(reader.bytes(4).readInt32LE());
    } else if (element === GGUF_TYPE_UINT64) {
      raw = reader.bytes(8).readBigUInt64LE();
    } else {
      raw = reader.bytes(8).readBigInt64LE();
    }
    if (raw < 1n || raw > MAX_UINT32) return undefined;
    const layer = Number(raw) - 1;
    if (previous !== undefined && layer <= previous) return undefined;
    previous = layer;
    layers.push(layer);
  }
  return layers;
}

function trimLeadingOnes(dims: readonly bigint[], targetRank: number): bigint[] {
  const actual: bigint[] = [];
  for (let i = dims.length - 1; i >= 0; i--) {
    actual.push(dims[i]!);
  }
  while (actual.length > targetRank && actual[0] === 1n) {
    actual.shift();
  }
  return actual;
}

function dimsEqual(actual: readonly bigint[], expected: readonly bigint[]): boolean {
  if (actual.length !== expected.length) return false;
  for (let i = 0; i < actual.length; i++) {
    if (actual[i] !== expected[i]) return false;
  }
  return true;
}

function isMuseDFlash2TensorName(name: string): boolean {
  return (
    name === 'selector_hidden.weight' ||
    name === 'selector_predecessor.weight' ||
    name === 'selector_successor.weight' ||
    name.endsWith('.attn_conv_base') ||
    name.endsWith('.attn_conv_proj.weight') ||
    name.endsWith('.ffn_conv_base') ||
    name.endsWith('.ffn_conv_proj.weight')
  );
}

/**
 * Pure-JS synchronous validator for Muse-Glimmer DFlash / DFlash2 companion GGUFs,
 * mirroring native `parse_gguf` + `reject_split` + `preflight_muse_dflash_gguf_parsed` +
 * `MuseGlimmerDFlashConfig::validate` + `validate_muse_dflash_tensor_descriptors_with_vocab`
 * (`crates/mlx-core/src/utils/gguf.rs`, `crates/mlx-core/src/models/muse_glimmer/config.rs`).
 *
 * When `targetGeometry` is provided (non-null), also enforces target compatibility
 * (`hidden_size`, non-final `target_layers`, `mask_token_id`, and DFlash2 selector vocab).
 */
export function isValidMuseDFlashGgufSync(filePath: string, targetGeometry?: MuseDFlashTargetGeometry | null): boolean {
  let fd: number | undefined;
  try {
    fd = openSync(filePath, constants.O_RDONLY | constants.O_NONBLOCK);
    const info = fstatSync(fd);
    if (!info.isFile()) return false;
    const fileSize = BigInt(info.size);
    const reader = new SyncWindowReader(fd, info.size, 64 * 1024);

    if (reader.bytes(4).toString('ascii') !== 'GGUF') return false;
    if (reader.u32() < 3) return false;
    const tensors = reader.u64();
    const kvCount = reader.u64();
    checkHeaderCounts(tensors, kvCount);
    if (tensors === 0) return false;

    let alignment = DEFAULT_GGUF_ALIGNMENT;
    let splitCount: bigint | undefined;
    let splitTensorsCount: bigint | undefined;
    let architecture: string | undefined;
    let hasDsparkMarkovRank = false;
    let hasMarkovContextTrue = false;
    let tokenizerPre: string | undefined;

    let numHiddenLayers: number | undefined;
    let blockSize: number | undefined;
    let hiddenSize: number | undefined;
    let intermediateSize: number | undefined;
    let numAttentionHeads: number | undefined;
    let numKeyValueHeads: number | undefined;
    let headDim: number | undefined;
    let slidingWindow: number | undefined;
    let maxPositionEmbeddings: number | undefined;
    let maskTokenId: number | undefined;
    let rmsNormEps: number | undefined;
    let ropeTheta: number | undefined;
    let targetLayers: number[] | undefined;
    let causalInvalid = false;

    let hasDflash2MetaKey = false;
    let convKernelSize: number | undefined;
    let convGroupSize: number | undefined;
    let selectorRank: number | undefined;
    let selectorTopK: number | undefined;

    const keys = new Set<string>();
    for (let index = 0; index < kvCount; index++) {
      const key = reader.string();
      if (keys.has(key)) return false;
      keys.add(key);
      const type = reader.u32();

      switch (key) {
        case 'general.alignment': {
          const value = readAlignmentValueSync(reader, type);
          if (value === undefined || value === 0n || value > MAX_GGUF_ALIGNMENT || (value & (value - 1n)) !== 0n) {
            return false;
          }
          alignment = value;
          break;
        }
        case 'split.count':
          splitCount = readSplitKeyValuesSync(reader, type).raw;
          break;
        case 'split.tensors.count':
          splitTensorsCount = readSplitKeyValuesSync(reader, type).raw;
          break;
        case 'general.architecture':
          if (type === GGUF_TYPE_STRING) {
            architecture = reader.string();
          } else {
            reader.skipValue(type);
          }
          break;
        case 'dflash.dspark.markov_rank':
          hasDsparkMarkovRank = true;
          reader.skipValue(type);
          break;
        case 'dflash.has_markov_context':
          if (type === GGUF_TYPE_BOOL) {
            hasMarkovContextTrue = reader.bytes(1)[0] !== 0;
          } else {
            reader.skipValue(type);
          }
          break;
        case 'tokenizer.ggml.pre':
          if (type === GGUF_TYPE_STRING) {
            tokenizerPre = reader.string();
          } else {
            reader.skipValue(type);
          }
          break;
        case 'dflash.block_count':
          numHiddenLayers = readSplitKeyValuesSync(reader, type).u32;
          break;
        case 'dflash.block_size':
          blockSize = readSplitKeyValuesSync(reader, type).u32;
          break;
        case 'dflash.embedding_length':
          hiddenSize = readSplitKeyValuesSync(reader, type).u32;
          break;
        case 'dflash.feed_forward_length':
          intermediateSize = readSplitKeyValuesSync(reader, type).u32;
          break;
        case 'dflash.attention.head_count':
          numAttentionHeads = readSplitKeyValuesSync(reader, type).u32;
          break;
        case 'dflash.attention.head_count_kv':
          numKeyValueHeads = readSplitKeyValuesSync(reader, type).u32;
          break;
        case 'dflash.attention.key_length':
          headDim = readSplitKeyValuesSync(reader, type).u32;
          break;
        case 'dflash.attention.sliding_window':
          slidingWindow = readSplitKeyValuesSync(reader, type).u32;
          break;
        case 'dflash.context_length':
          maxPositionEmbeddings = readSplitKeyValuesSync(reader, type).u32;
          break;
        case 'tokenizer.ggml.mask_token_id':
          maskTokenId = readSplitKeyValuesSync(reader, type).u32;
          break;
        case 'dflash.attention.layer_norm_rms_epsilon':
          rmsNormEps = readF32MetaValueSync(reader, type);
          break;
        case 'dflash.rope.freq_base':
          ropeTheta = readF32MetaValueSync(reader, type);
          break;
        case 'dflash.attention.causal':
          if (type === GGUF_TYPE_BOOL) {
            if (reader.bytes(1)[0] !== 0) causalInvalid = true;
          } else {
            causalInvalid = true;
            reader.skipValue(type);
          }
          break;
        case 'dflash.target_layers':
          targetLayers = readDflashTargetLayersSync(reader, type);
          if (targetLayers === undefined) return false;
          break;
        case 'dflash.conv_kernel_size':
          hasDflash2MetaKey = true;
          convKernelSize = readSplitKeyValuesSync(reader, type).u32;
          break;
        case 'dflash.conv_group_size':
          hasDflash2MetaKey = true;
          convGroupSize = readSplitKeyValuesSync(reader, type).u32;
          break;
        case 'dflash.selector_rank':
          hasDflash2MetaKey = true;
          selectorRank = readSplitKeyValuesSync(reader, type).u32;
          break;
        case 'dflash.selector_top_k':
          hasDflash2MetaKey = true;
          selectorTopK = readSplitKeyValuesSync(reader, type).u32;
          break;
        default:
          reader.skipValue(type);
          break;
      }
    }

    // Architecture, Inkling2 DSpark exclusion, and reject_split.
    if (architecture !== 'dflash') return false;
    if ((hasDsparkMarkovRank || hasMarkovContextTrue) && tokenizerPre === 'inkling2') return false;
    if (splitCount !== undefined && splitCount > 1n) return false;
    if (splitTensorsCount !== undefined && splitTensorsCount !== BigInt(tensors)) return false;
    if (causalInvalid) return false;

    // Required DFlash metadata invariants.
    if (
      numHiddenLayers === undefined ||
      numHiddenLayers === 0 ||
      blockSize === undefined ||
      blockSize === 0 ||
      hiddenSize === undefined ||
      hiddenSize === 0 ||
      intermediateSize === undefined ||
      intermediateSize === 0 ||
      numAttentionHeads === undefined ||
      numAttentionHeads === 0 ||
      numKeyValueHeads === undefined ||
      numKeyValueHeads === 0 ||
      headDim === undefined ||
      headDim === 0 ||
      slidingWindow === undefined ||
      slidingWindow === 0 ||
      maxPositionEmbeddings === undefined ||
      maxPositionEmbeddings === 0 ||
      maskTokenId === undefined
    ) {
      return false;
    }
    if (numAttentionHeads % numKeyValueHeads !== 0) return false;
    if (rmsNormEps === undefined || !Number.isFinite(rmsNormEps) || rmsNormEps <= 0) return false;
    if (ropeTheta === undefined || !Number.isFinite(ropeTheta) || ropeTheta <= 0) return false;
    if (targetLayers === undefined || targetLayers.length === 0) return false;

    // Optional target-compatibility checks (matching MuseGlimmerDFlashConfig::validate).
    if (targetGeometry != null) {
      if (hiddenSize !== targetGeometry.hiddenSize) return false;
      if (targetGeometry.numHiddenLayers <= 1) return false;
      const maxNonFinal = targetGeometry.numHiddenLayers - 1;
      for (const layer of targetLayers) {
        if (layer >= maxNonFinal) return false;
      }
      if (maskTokenId >= targetGeometry.vocabSize) return false;
    }

    // Parse full tensor descriptor table and verify bounds against fileSize.
    const descriptors = new Map<
      string,
      {
        readonly dims: readonly bigint[];
        readonly dtype: number;
        readonly offset: bigint;
        readonly byteSize: bigint;
      }
    >();
    let hasDflash2Tensor = false;
    for (let index = 0; index < tensors; index++) {
      const name = reader.string();
      if (descriptors.has(name)) return false;
      const rank = reader.u32();
      if (rank === 0 || rank > 4) return false;
      const dims: bigint[] = [];
      let elements = 1n;
      for (let d = 0; d < rank; d++) {
        const dim = reader.bytes(8).readBigUInt64LE();
        if (dim === 0n && rank !== 1) return false;
        elements *= dim;
        if (elements > MAX_UINT64) return false;
        dims.push(dim);
      }
      const dtype = reader.u32();
      const layout = museDflashGgmlTypeLayout(dtype);
      if (layout === undefined) return false;
      if (dims[0]! === 0n && layout.blockSize > 1n) return false;
      if (dims[0]! % layout.blockSize !== 0n) return false;
      const byteSize = (elements / layout.blockSize) * layout.typeSize;
      if (byteSize > MAX_UINT64) return false;
      const offset = reader.bytes(8).readBigUInt64LE();
      if (offset % alignment !== 0n) return false;
      descriptors.set(name, { dims, dtype, offset, byteSize });
      if (isMuseDFlash2TensorName(name)) hasDflash2Tensor = true;
    }

    const headerEnd = BigInt(reader.position);
    const dataOffset = ((headerEnd + alignment - 1n) / alignment) * alignment;
    if (dataOffset > fileSize) return false;
    for (const { offset, byteSize } of descriptors.values()) {
      const tensorEnd = dataOffset + offset + byteSize;
      if (tensorEnd > MAX_UINT64 || tensorEnd > fileSize) return false;
    }

    // Guard against absurdly large `numHiddenLayers` before building required tensor list.
    const isDflash2 = hasDflash2MetaKey || hasDflash2Tensor;
    const minRequiredTensors = isDflash2 ? 6 + numHiddenLayers * 15 : 3 + numHiddenLayers * 11;
    if (minRequiredTensors > tensors) return false;

    const hidden = BigInt(hiddenSize);
    const intermediate = BigInt(intermediateSize);
    const headDimB = BigInt(headDim);
    const queryWidth = BigInt(numAttentionHeads) * headDimB;
    const kvWidth = BigInt(numKeyValueHeads) * headDimB;
    const contextWidth = hidden * BigInt(targetLayers.length);
    if (queryWidth > MAX_UINT64 || kvWidth > MAX_UINT64 || contextWidth > MAX_UINT64) return false;

    const required: Array<readonly [string, readonly bigint[]]> = [
      ['fc.weight', [hidden, contextWidth]],
      ['enc.output_norm.weight', [hidden]],
      ['output_norm.weight', [hidden]],
    ];
    for (let index = 0; index < numHiddenLayers; index++) {
      const base = `blk.${index}`;
      required.push(
        [`${base}.attn_norm.weight`, [hidden]],
        [`${base}.ffn_norm.weight`, [hidden]],
        [`${base}.attn_q_norm.weight`, [headDimB]],
        [`${base}.attn_k_norm.weight`, [headDimB]],
        [`${base}.attn_q.weight`, [queryWidth, hidden]],
        [`${base}.attn_k.weight`, [kvWidth, hidden]],
        [`${base}.attn_v.weight`, [kvWidth, hidden]],
        [`${base}.attn_output.weight`, [hidden, queryWidth]],
        [`${base}.ffn_gate.weight`, [intermediate, hidden]],
        [`${base}.ffn_up.weight`, [intermediate, hidden]],
        [`${base}.ffn_down.weight`, [hidden, intermediate]],
      );
    }

    if (isDflash2) {
      if (
        convKernelSize === undefined ||
        convKernelSize === 0 ||
        convGroupSize === undefined ||
        convGroupSize === 0 ||
        hiddenSize % convGroupSize !== 0 ||
        selectorRank === undefined ||
        selectorRank === 0 ||
        selectorTopK === undefined ||
        selectorTopK === 0
      ) {
        return false;
      }
      const convKernelB = BigInt(convKernelSize);
      const groups = hidden / BigInt(convGroupSize);
      const convProjWidth = 2n * convKernelB * groups;
      if (convProjWidth > MAX_UINT64) return false;
      for (let index = 0; index < numHiddenLayers; index++) {
        const base = `blk.${index}`;
        required.push(
          [`${base}.attn_conv_base`, [2n, convKernelB, hidden]],
          [`${base}.attn_conv_proj.weight`, [convProjWidth, hidden]],
          [`${base}.ffn_conv_base`, [2n, convKernelB, hidden]],
          [`${base}.ffn_conv_proj.weight`, [convProjWidth, hidden]],
        );
      }
      required.push(['selector_hidden.weight', [BigInt(selectorRank), hidden]]);
    }

    const expectedNames = new Set<string>();
    for (const [name, expected] of required) {
      const tensor = descriptors.get(name);
      if (tensor === undefined) return false;
      if (!dimsEqual(trimLeadingOnes(tensor.dims, expected.length), expected)) return false;
      if (!name.endsWith('_norm.weight') && tensor.dtype === GGML_TYPE_NVFP4 && name.endsWith('.weight')) {
        const base = name.slice(0, -'.weight'.length);
        for (const suffix of ['.scale', '.input_scale'] as const) {
          const sidecarName = `${base}${suffix}`;
          const sidecar = descriptors.get(sidecarName);
          if (sidecar === undefined) continue;
          if (sidecar.dtype !== GGML_TYPE_F32 && sidecar.dtype !== GGML_TYPE_F16 && sidecar.dtype !== GGML_TYPE_BF16) {
            return false;
          }
          const actual = trimLeadingOnes(sidecar.dims, 1);
          if (actual.length !== 0 && !(actual.length === 1 && actual[0] === 1n)) return false;
          expectedNames.add(sidecarName);
        }
      }
      expectedNames.add(name);
    }

    if (isDflash2) {
      const selectorRankB = BigInt(selectorRank!);
      const selectorTopKB = BigInt(selectorTopK!);
      const maskTokenIdB = BigInt(maskTokenId);
      let codebookVocab: bigint | undefined = targetGeometry != null ? BigInt(targetGeometry.vocabSize) : undefined;
      for (const name of ['selector_predecessor.weight', 'selector_successor.weight'] as const) {
        const tensor = descriptors.get(name);
        if (tensor === undefined) return false;
        const actual = trimLeadingOnes(tensor.dims, 2);
        if (actual.length !== 2 || actual[1] !== selectorRankB) return false;
        const vocab = actual[0]!;
        if (vocab === 0n || vocab <= maskTokenIdB || vocab < selectorTopKB) return false;
        if (codebookVocab !== undefined) {
          if (vocab !== codebookVocab) return false;
        } else {
          codebookVocab = vocab;
        }
        // Selector codebooks load via Embedding, never linear .scale/.input_scale sidecars.
        expectedNames.add(name);
      }
    }

    // Strict tensor accounting: every descriptor must be accounted for (zero unexpected extras).
    return descriptors.size === expectedNames.size;
  } catch {
    return false;
  } finally {
    if (fd !== undefined) {
      try {
        closeSync(fd);
      } catch {
        // best-effort close
      }
    }
  }
}
