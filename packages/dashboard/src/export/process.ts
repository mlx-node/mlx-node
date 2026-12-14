/**
 * One file of an export, searched (scan) or redacted (save). JSON and JSON lines are parsed and walked: only strings
 * change (keys included), so every line still parses; a line that does not parse is redacted as text. In
 * `updates.jsonl` the streamed chunks of one message are searched as one text, so a key split across two chunks is
 * still found. Pictures are cut out of the JSON into their own files.
 */

import { createHash } from 'node:crypto';

import { parseBrowserResultText } from '../chat/browser/result-text.js';
import { isSecretName } from './detect.js';
import { hasSecretInPicture, recordPictureFindings, redactPieces, type RedactContext } from './findings.js';

export type FileFormat = 'text' | 'json' | 'jsonl' | 'updates';

/** One file of a snapshot, before redaction. `groups`: the contents it belongs to; all must be picked. */
export interface SnapFile {
  path: string;
  groups: readonly string[];
  format: FileFormat;
  raw: string;
  /** The place a finding in this file is named by, before a line's message number. */
  label: string;
  /** For conversation files: name places by message number. */
  messages: boolean;
  /** Sidecar `use_tool` browser screenshots captured for non-rewound tool calls in `updates.jsonl`, by toolCallId. */
  browserShots?: ReadonlyMap<string, Buffer>;
}

export interface Picture {
  path: string;
  mediaType: string;
  bytes: Buffer;
}

/** The pictures of one run, by content: the same picture is one file. Bytes are kept only when pictures are picked. */
export class PictureBox {
  private readonly byHash = new Map<string, Picture>();
  private size = 0;

  private readonly keep: boolean;

  constructor(keep: boolean) {
    this.keep = keep;
  }

  /** The text that stands in the JSON for a picture. */
  put(base64: string, mediaType: string): string {
    const hash = createHash('sha256').update(base64).digest('hex');
    const known = this.byHash.get(hash);
    if (known === undefined) {
      const path = `pictures/${this.byHash.size + 1}.${extensionOf(mediaType)}`;
      const bytes = this.keep ? Buffer.from(base64, 'base64') : Buffer.alloc(0);
      this.size += Math.floor((base64.length * 3) / 4);
      this.byHash.set(hash, { path, mediaType, bytes });
      return this.keep ? path : NOT_EXPORTED;
    }
    return this.keep ? known.path : NOT_EXPORTED;
  }

  list(): Picture[] {
    return this.keep ? [...this.byHash.values()] : [];
  }

  count(): number {
    return this.byHash.size;
  }

  bytes(): number {
    return this.size;
  }
}

const NOT_EXPORTED = '[picture not exported]';

function extensionOf(mediaType: string): string {
  if (mediaType === 'image/png') return 'png';
  if (mediaType === 'image/jpeg' || mediaType === 'image/jpg') return 'jpg';
  if (mediaType === 'image/webp') return 'webp';
  if (mediaType === 'image/gif') return 'gif';
  return 'bin';
}

const MEDIA_KEYS = ['mimeType', 'mediaType', 'media_type', 'mime_type'];
const PICTURE_MIN_CHARS = 64;
const TRUNCATED_B64_MIN_CHARS = 16;
const TRUNCATED_MAGIC_MIN_CHARS = 4;
const DATA_URL = 'data:image/';
const BASE64_MARK = ';base64,';
const SHOT_SEPARATE_LINE = '[image content will be provided separately]';
const BROWSER_SHOT_MEDIA_TYPES: readonly string[] = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp', 'image/gif'];

function pictureMedia(holder: Record<string, unknown>): string | null {
  for (const key of MEDIA_KEYS) {
    const value = holder[key];
    if (typeof value === 'string' && value.startsWith('image/')) return value;
  }
  return holder.type === 'image' ? 'image/png' : null;
}

/**
 * A key whose value is an opaque hash (a thinking block's `signature`, a file `sha256`): no token shapes there. An id key
 * gets them: the session's own ids are exempt by value (`knownIds`), and anything else under an id key, a tool's output
 * included, is checked.
 */
export function opaqueKey(key: string): boolean {
  const lower = key.toLowerCase();
  return ['signature', 'hash', 'sha', 'sha256', 'digest', 'etag', 'checksum', 'fingerprint'].some((end) =>
    lower.endsWith(end),
  );
}

type TextPart =
  | { kind: 'text'; value: string }
  | { kind: 'picture'; value: string }
  | { kind: 'redacted-picture'; rawLine: string; decoded: Buffer };

interface Leaf {
  holder: Record<string, unknown> | unknown[];
  prop: string | number;
  key: string | null;
  parts?: TextPart[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Strict canonical base64 (`A-Za-z0-9+/` with optional trailing `=` padding, no `-`/`_`, at least 64 chars). */
function isStrictBase64(text: string): boolean {
  if (text.length < PICTURE_MIN_CHARS || text.length % 4 === 1) return false;
  let padStart = text.length;
  while (padStart > 0 && text.charCodeAt(padStart - 1) === 0x3d) padStart--;
  const padLen = text.length - padStart;
  if (padLen > 2) return false;
  if (padLen > 0 && text.length % 4 !== 0) return false;
  for (let i = 0; i < padStart; i++) {
    const c = text.charCodeAt(i);
    const ok =
      (c >= 0x41 && c <= 0x5a) || (c >= 0x61 && c <= 0x7a) || (c >= 0x30 && c <= 0x39) || c === 0x2b || c === 0x2f;
    if (!ok) return false;
  }
  return true;
}

/** Verifies decoded bytes start with the magic header for a raster `BROWSER_SHOT` image type. */
function hasImageMagicBytes(bytes: Buffer, mediaType: string): boolean {
  if (mediaType === 'image/jpeg' || mediaType === 'image/jpg') {
    return bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
  }
  if (mediaType === 'image/png') {
    return (
      bytes.length >= 8 &&
      bytes[0] === 0x89 &&
      bytes[1] === 0x50 &&
      bytes[2] === 0x4e &&
      bytes[3] === 0x47 &&
      bytes[4] === 0x0d &&
      bytes[5] === 0x0a &&
      bytes[6] === 0x1a &&
      bytes[7] === 0x0a
    );
  }
  if (mediaType === 'image/webp') {
    return (
      bytes.length >= 12 &&
      bytes[0] === 0x52 &&
      bytes[1] === 0x49 &&
      bytes[2] === 0x46 &&
      bytes[3] === 0x46 &&
      bytes[8] === 0x57 &&
      bytes[9] === 0x45 &&
      bytes[10] === 0x42 &&
      bytes[11] === 0x50
    );
  }
  if (mediaType === 'image/gif') {
    return (
      bytes.length >= 6 &&
      bytes[0] === 0x47 &&
      bytes[1] === 0x49 &&
      bytes[2] === 0x46 &&
      bytes[3] === 0x38 &&
      (bytes[4] === 0x37 || bytes[4] === 0x39) &&
      bytes[5] === 0x61
    );
  }
  return false;
}

function hasAnyRasterMagic(bytes: Buffer): boolean {
  return (
    hasImageMagicBytes(bytes, 'image/jpeg') ||
    hasImageMagicBytes(bytes, 'image/png') ||
    hasImageMagicBytes(bytes, 'image/webp') ||
    hasImageMagicBytes(bytes, 'image/gif')
  );
}

interface ParsedBrowserShotDataUrl {
  mediaType: string;
  base64: string;
  decoded: Buffer;
}

/** Parses line 5 of a validated 6-line `BROWSER_SHOT` result: strict raster `data:image/<raster>;base64,<canonical>`. */
function parseBrowserShotDataUrl(line: string): ParsedBrowserShotDataUrl | null {
  if (!line.startsWith(DATA_URL)) return null;
  const mark = line.indexOf(BASE64_MARK);
  if (mark === -1 || mark > 64) return null;
  const mediaType = line.slice(5, mark);
  if (!BROWSER_SHOT_MEDIA_TYPES.includes(mediaType)) return null;
  const base64 = line.slice(mark + BASE64_MARK.length);
  if (!isStrictBase64(base64)) return null;
  const decoded = Buffer.from(base64, 'base64');
  if (!hasImageMagicBytes(decoded, mediaType)) return null;
  return { mediaType, base64, decoded };
}

function isBrowserShotRecord(value: Record<string, unknown>): boolean {
  return value.type === 'MCP' && value.server_name === 'mlx_browser' && value.tool_name === 'browser_screenshot';
}

function isToolResultRecord(value: Record<string, unknown>): boolean {
  return value.type === 'tool_result' || value.role === 'tool';
}

type ExtractedPictures = { kind: 'none' } | { kind: 'whole'; value: string } | { kind: 'parts'; parts: TextPart[] };

/**
 * Extracts standalone `data:image/…;base64,…` strings and — strictly inside validated 6-line `BROWSER_SHOT` tool
 * results — the embedded raster image data-URL line into `pictures`. Malformed `BROWSER_SHOT` lines or payloads
 * failing raster magic bytes stay as ordinary text so `redactPieces` catches and redacts them; valid `BROWSER_SHOT`
 * image lines tripping `hasSecretInPicture` are never written to `pictures` and are replaced with
 * `[picture not exported]` while recording their findings.
 */
function extractPictures(
  text: string,
  pictures: PictureBox,
  ctx: RedactContext,
  allowBrowserShot: boolean,
  shotCallId: string | null = null,
  readBrowserShot?: (callId: string) => Buffer | null,
): ExtractedPictures {
  if (text.startsWith(DATA_URL)) {
    const mark = text.indexOf(BASE64_MARK);
    if (mark === -1 || mark > 64) return { kind: 'none' };
    return { kind: 'whole', value: pictures.put(text.slice(mark + BASE64_MARK.length), text.slice(5, mark)) };
  }
  if (!allowBrowserShot || !text.includes('\n')) return { kind: 'none' };
  const lines = text.split('\n');
  if (lines.length < 6) return { kind: 'none' };
  const header = lines.slice(0, 5).join('\n');
  if (parseBrowserResultText(header)?.kind !== 'shot') return { kind: 'none' };
  const rawLine = lines[5]!;
  const cr = rawLine.endsWith('\r');
  const line = cr ? rawLine.slice(0, -1) : rawLine;
  let picturePart: TextPart | null = null;
  const pic = parseBrowserShotDataUrl(line);
  if (pic !== null) {
    picturePart = hasSecretInPicture(line, pic.decoded, ctx)
      ? { kind: 'redacted-picture', rawLine: line, decoded: pic.decoded }
      : { kind: 'picture', value: pictures.put(pic.base64, pic.mediaType) };
  } else if (line === SHOT_SEPARATE_LINE && shotCallId !== null && readBrowserShot !== undefined) {
    const sidecar = readBrowserShot(shotCallId);
    if (sidecar !== null && hasImageMagicBytes(sidecar, 'image/jpeg')) {
      picturePart = hasSecretInPicture('', sidecar, ctx)
        ? { kind: 'redacted-picture', rawLine: '', decoded: sidecar }
        : { kind: 'picture', value: pictures.put(sidecar.toString('base64'), 'image/jpeg') };
    }
  }
  if (picturePart === null) return { kind: 'none' };
  const parts: TextPart[] = [{ kind: 'text', value: `${header}\n` }, picturePart];
  const tail = `${cr ? '\r' : ''}${lines.length > 6 ? `\n${lines.slice(6).join('\n')}` : ''}`;
  if (tail !== '') parts.push({ kind: 'text', value: tail });
  return { kind: 'parts', parts };
}

/** Collects a string leaf, replacing standalone data URLs directly and splitting validated `BROWSER_SHOT` outputs. */
function collectString(
  holder: Record<string, unknown> | unknown[],
  prop: string | number,
  key: string | null,
  leaves: Leaf[],
  pictures: PictureBox,
  ctx: RedactContext,
  allowBrowserShot: boolean,
  shotCallId: string | null = null,
  readBrowserShot?: (callId: string) => Buffer | null,
): void {
  const text = (holder as Record<string | number, unknown>)[prop] as string;
  const extracted = extractPictures(text, pictures, ctx, allowBrowserShot, shotCallId, readBrowserShot);
  if (extracted.kind === 'whole') {
    (holder as Record<string | number, unknown>)[prop] = extracted.value;
    return;
  }
  if (extracted.kind === 'parts') {
    leaves.push({ holder, prop, key, parts: extracted.parts });
    return;
  }
  leaves.push({ holder, prop, key });
}

/** Every string under `value`, with the key it sits under; pictures replaced on the way. Keys are listed apart. */
function collect(
  value: unknown,
  key: string | null,
  leaves: Leaf[],
  keys: Record<string, unknown>[],
  pictures: PictureBox,
  skip: ReadonlySet<object>,
  ctx: RedactContext,
  browserShotOut = false,
  shotCallId: string | null = null,
  readBrowserShot?: (callId: string) => Buffer | null,
): void {
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      const item = value[i];
      if (typeof item === 'string') {
        collectString(value, i, key, leaves, pictures, ctx, false);
      } else collect(item, key, leaves, keys, pictures, skip, ctx, false, null, readBrowserShot);
    }
    return;
  }
  if (!isRecord(value)) return;
  keys.push(value);
  const browserShot = isBrowserShotRecord(value);
  const toolResult = isToolResultRecord(value);
  const updateCallId =
    (value.sessionUpdate === 'tool_call' || value.sessionUpdate === 'tool_call_update') &&
    typeof value.toolCallId === 'string' &&
    value.toolCallId !== ''
      ? value.toolCallId
      : null;
  const media = typeof value.data === 'string' && value.data.length >= PICTURE_MIN_CHARS ? pictureMedia(value) : null;
  for (const [k, item] of Object.entries(value)) {
    if (k === 'data' && media !== null) {
      value.data = pictures.put(item as string, media);
      continue;
    }
    if (typeof item === 'string') {
      if (skip.has(value) && k === 'text') continue;
      const isShotOkay = browserShotOut && k === 'OkayOutput';
      collectString(
        value,
        k,
        k,
        leaves,
        pictures,
        ctx,
        isShotOkay || (toolResult && k === 'content'),
        isShotOkay ? shotCallId : null,
        isShotOkay ? readBrowserShot : undefined,
      );
    } else {
      const nextCallId = k === 'rawOutput' ? updateCallId : browserShot && k === 'output' ? shotCallId : null;
      collect(item, k, leaves, keys, pictures, skip, ctx, browserShot && k === 'output', nextCallId, readBrowserShot);
    }
  }
}

/** The streamed text chunks of `updates.jsonl` whose lines follow one another, as one text each. */
const CHUNK_KINDS = ['agent_message_chunk', 'agent_thought_chunk', 'user_message_chunk'];

function chunkOf(line: unknown): { kind: string; content: Record<string, unknown> } | null {
  if (!isRecord(line) || !isRecord(line.params)) return null;
  const update = line.params.update;
  if (!isRecord(update) || typeof update.sessionUpdate !== 'string') return null;
  if (!CHUNK_KINDS.includes(update.sessionUpdate)) return null;
  const content = update.content;
  if (!isRecord(content) || content.type !== 'text' || typeof content.text !== 'string') return null;
  return { kind: update.sessionUpdate, content };
}

function isUserChunk(line: unknown): boolean {
  return chunkOf(line)?.kind === 'user_message_chunk';
}

export interface FileRun {
  ctx: RedactContext;
  pictures: PictureBox;
  /** Reads a sidecar `use_tool` browser screenshot for `callId` (used only for `updates.jsonl`). */
  readBrowserShot?: (callId: string) => Buffer | null;
}

function isBase64DataChar(code: number): boolean {
  return (
    (code >= 0x41 && code <= 0x5a) ||
    (code >= 0x61 && code <= 0x7a) ||
    (code >= 0x30 && code <= 0x39) ||
    code === 0x2b ||
    code === 0x2f
  );
}

function isMimeSubtypeChar(code: number): boolean {
  return (
    (code >= 0x41 && code <= 0x5a) ||
    (code >= 0x61 && code <= 0x7a) ||
    (code >= 0x30 && code <= 0x39) ||
    code === 0x2b ||
    code === 0x2e ||
    code === 0x5f ||
    code === 0x2d
  );
}

function isJsonSpace(code: number): boolean {
  return code === 0x20 || code === 0x09 || code === 0x0a || code === 0x0d;
}

function isDataUrlBoundary(code: number): boolean {
  return (
    code <= 0x20 ||
    code === 0x22 ||
    code === 0x27 ||
    code === 0x5c ||
    code === 0x2c ||
    code === 0x7d ||
    code === 0x5d ||
    code === 0x29 ||
    code === 0x3e
  );
}

/** Matches `data:image/<subtype>;base64,` at `start`, returning the payload offset or -1 (bounded O(1) scan). */
function matchDataUrlPrefix(raw: string, start: number): number {
  const subStart = start + DATA_URL.length;
  const limit = Math.min(raw.length, start + 64 + BASE64_MARK.length);
  const rel = raw.slice(subStart, limit).indexOf(BASE64_MARK);
  if (rel <= 0) return -1;
  const mark = subStart + rel;
  if (mark - start > 64) return -1;
  for (let k = subStart; k < mark; k++) {
    if (!isMimeSubtypeChar(raw.charCodeAt(k))) return -1;
  }
  return mark + BASE64_MARK.length;
}

interface ScannedBase64 {
  end: number;
  b64: string;
  padLen: number;
  atEof: boolean;
}

/**
 * Scans a base64 payload from `start`, unescaping JSON `\/` to `/` (and optional `\f` for data URLs).
 * In `stopAtQuote` mode (JSON `"data": "..."`), rejects immediately on any non-base64 character before `"` or EOF.
 */
function scanBase64Payload(
  raw: string,
  start: number,
  allowFormFeed: boolean,
  stopAtQuote: boolean,
): ScannedBase64 | null {
  const chunks: string[] = [];
  let chunkStart = start;
  let padLen = 0;
  let j = start;
  while (j < raw.length) {
    const c = raw.charCodeAt(j);
    if (isBase64DataChar(c)) {
      if (padLen > 0) {
        if (stopAtQuote) return null;
        break;
      }
      j++;
      continue;
    }
    if (c === 0x3d) {
      if (padLen >= 2) {
        if (stopAtQuote) return null;
        break;
      }
      padLen++;
      j++;
      continue;
    }
    if (c === 0x5c) {
      if (j + 1 >= raw.length) break;
      const next = raw.charCodeAt(j + 1);
      if (next === 0x2f) {
        if (padLen > 0) {
          if (stopAtQuote) return null;
          break;
        }
        if (j > chunkStart) chunks.push(raw.slice(chunkStart, j));
        chunks.push('/');
        j += 2;
        chunkStart = j;
        continue;
      }
      if (allowFormFeed && next === 0x66) {
        if (j > chunkStart) chunks.push(raw.slice(chunkStart, j));
        j += 2;
        chunkStart = j;
        continue;
      }
      if (stopAtQuote) return null;
      break;
    }
    if (allowFormFeed && c === 0x0c) {
      if (j > chunkStart) chunks.push(raw.slice(chunkStart, j));
      j++;
      chunkStart = j;
      continue;
    }
    if (stopAtQuote && c === 0x22) break;
    if (stopAtQuote) return null;
    break;
  }
  if (j > chunkStart) chunks.push(raw.slice(chunkStart, j));
  const b64 = chunks.length === 0 ? '' : chunks.length === 1 ? chunks[0]! : chunks.join('');
  const atEof = j === raw.length || (j === raw.length - 1 && raw.charCodeAt(j) === 0x5c);
  return { end: j, b64, padLen, atEof };
}

/** Decodes a complete or mid-write truncated base64 payload, trimming an orphan `len % 4 === 1` char. */
function decodeTruncatedBase64(b64: string): Buffer {
  let end = b64.length;
  while (end > 0 && b64.charCodeAt(end - 1) === 0x3d) end--;
  const clean = end === b64.length ? b64 : b64.slice(0, end);
  const usable = clean.length % 4 === 1 ? clean.slice(0, -1) : clean;
  return usable.length === 0 ? Buffer.alloc(0) : Buffer.from(usable, 'base64');
}

function acceptsMalformedLength(b64Len: number, padLen: number, atEof: boolean, hasMagic: boolean): boolean {
  if (atEof) return b64Len >= TRUNCATED_B64_MIN_CHARS || (b64Len >= TRUNCATED_MAGIC_MIN_CHARS && hasMagic);
  if (padLen > 0 && b64Len % 4 !== 0) return false;
  return b64Len >= PICTURE_MIN_CHARS || hasMagic;
}

/** Advances past a JSON string starting at `openQuote`, returning the index after the closing `"` (or `raw.length`). */
function skipJsonString(raw: string, openQuote: number, budget: { left: number }): number {
  let k = openQuote + 1;
  budget.left--;
  while (k < raw.length && budget.left > 0) {
    const c = raw.charCodeAt(k);
    if (c === 0x5c) {
      k += 2;
      budget.left -= 2;
      continue;
    }
    k++;
    budget.left--;
    if (c === 0x22) return k;
  }
  return k;
}

/**
 * Checks whether the JSON object opening at `objStart` has a top-level `"type":"image"` or image media-type key
 * (`mimeType`/`mediaType`/`media_type`/`mime_type` starting with `"image/"`), ignoring nested `{...}` / `[...]`.
 */
function enclosingObjectHasImageSignal(
  raw: string,
  objStart: number,
  cache: Map<number, boolean>,
  budget: { left: number },
): boolean {
  const cached = cache.get(objStart);
  if (cached !== undefined) return cached;
  let result = false;
  let k = objStart + 1;
  let depth = 0;
  while (k < raw.length && budget.left > 0) {
    const c = raw.charCodeAt(k);
    if (depth > 0) {
      if (c === 0x22) {
        k = skipJsonString(raw, k, budget);
        continue;
      }
      if (c === 0x7b || c === 0x5b) depth++;
      else if (c === 0x7d || c === 0x5d) depth--;
      k++;
      budget.left--;
      continue;
    }
    if (isJsonSpace(c) || c === 0x2c) {
      k++;
      budget.left--;
      continue;
    }
    if (c === 0x7d) break;
    if (c !== 0x22) {
      if (c === 0x7b || c === 0x5b) depth++;
      k++;
      budget.left--;
      continue;
    }
    const keyStart = k + 1;
    const keyAfter = skipJsonString(raw, k, budget);
    const key = keyAfter > keyStart && raw.charCodeAt(keyAfter - 1) === 0x22 ? raw.slice(keyStart, keyAfter - 1) : '';
    k = keyAfter;
    while (k < raw.length && budget.left > 0 && isJsonSpace(raw.charCodeAt(k))) {
      k++;
      budget.left--;
    }
    if (k >= raw.length || raw.charCodeAt(k) !== 0x3a) continue;
    k++;
    budget.left--;
    while (k < raw.length && budget.left > 0 && isJsonSpace(raw.charCodeAt(k))) {
      k++;
      budget.left--;
    }
    if (k >= raw.length || budget.left <= 0) break;
    const vc = raw.charCodeAt(k);
    if (vc === 0x22) {
      if (key === 'type' && raw.startsWith('"image"', k)) {
        result = true;
        break;
      }
      if (MEDIA_KEYS.includes(key) && (raw.startsWith('"image/', k) || raw.startsWith('"image\\/', k))) {
        result = true;
        break;
      }
      k = skipJsonString(raw, k, budget);
      continue;
    }
    if (vc === 0x7b || vc === 0x5b) {
      depth++;
      k++;
      budget.left--;
      continue;
    }
    while (k < raw.length && budget.left > 0) {
      const pc = raw.charCodeAt(k);
      if (pc === 0x2c || pc === 0x7d || isJsonSpace(pc)) break;
      k++;
      budget.left--;
    }
  }
  cache.set(objStart, result);
  return result;
}

/**
 * Redacts a truncated or unparseable JSON/JSONL line while withholding embedded `data:image/...;base64,...` URLs and
 * JSON image `"data"` payloads as `[picture not exported]` without ever putting malformed payloads into `PictureBox`.
 */
function redactMalformedJson(raw: string, run: FileRun, where: string, group: string): string {
  if (!raw.includes(DATA_URL) && !raw.includes('"data"')) return textPieces(raw, run, where, group);
  const parts: TextPart[] = [];
  const containers: Array<{ kind: '{' | '['; start: number }> = [];
  const signalCache = new Map<number, boolean>();
  const signalBudget = { left: Math.max(raw.length * 2, 65_536) };
  let inString = false;
  let textStart = 0;
  let replaced = false;
  let i = 0;

  const tryDataUrl = (): boolean => {
    const payloadStart = matchDataUrlPrefix(raw, i);
    if (payloadStart === -1) return false;
    const scanned = scanBase64Payload(raw, payloadStart, true, false);
    if (scanned === null) return false;
    if (!scanned.atEof && !isDataUrlBoundary(raw.charCodeAt(scanned.end))) return false;
    const decoded = decodeTruncatedBase64(scanned.b64);
    const hasMagic = hasAnyRasterMagic(decoded);
    if (!acceptsMalformedLength(scanned.b64.length, scanned.padLen, scanned.atEof, hasMagic)) return false;
    if (i > textStart) parts.push({ kind: 'text', value: raw.slice(textStart, i) });
    const rawSpan = raw.slice(i, scanned.end);
    parts.push(
      hasSecretInPicture(rawSpan, decoded, run.ctx)
        ? { kind: 'redacted-picture', rawLine: rawSpan, decoded }
        : { kind: 'picture', value: NOT_EXPORTED },
    );
    replaced = true;
    textStart = scanned.end;
    i = scanned.end;
    return true;
  };

  while (i < raw.length) {
    const c = raw.charCodeAt(i);
    if (inString) {
      if (c === 0x5c) {
        i += 2;
        continue;
      }
      if (c === 0x22) {
        inString = false;
        i++;
        continue;
      }
      if (c === 0x64 && raw.startsWith(DATA_URL, i) && tryDataUrl()) continue;
      i++;
      continue;
    }
    if (c === 0x7b) {
      containers.push({ kind: '{', start: i });
      i++;
      continue;
    }
    if (c === 0x5b) {
      containers.push({ kind: '[', start: i });
      i++;
      continue;
    }
    if (c === 0x7d || c === 0x5d) {
      const expect = c === 0x7d ? '{' : '[';
      if (containers.length > 0 && containers[containers.length - 1]!.kind === expect) containers.pop();
      i++;
      continue;
    }
    if (c === 0x22) {
      const top = containers.at(-1);
      if ((top === undefined || top.kind === '{') && raw.startsWith('"data"', i)) {
        let p = i + 6;
        while (p < raw.length && isJsonSpace(raw.charCodeAt(p))) p++;
        if (p < raw.length && raw.charCodeAt(p) === 0x3a) {
          p++;
          while (p < raw.length && isJsonSpace(raw.charCodeAt(p))) p++;
          if (p < raw.length && raw.charCodeAt(p) === 0x22) {
            const valStart = p + 1;
            const scanned = scanBase64Payload(raw, valStart, false, true);
            if (scanned !== null) {
              const decoded = decodeTruncatedBase64(scanned.b64);
              const hasMagic = hasAnyRasterMagic(decoded);
              if (
                acceptsMalformedLength(scanned.b64.length, scanned.padLen, scanned.atEof, hasMagic) &&
                (hasMagic ||
                  (top !== undefined && enclosingObjectHasImageSignal(raw, top.start, signalCache, signalBudget)))
              ) {
                if (valStart > textStart) parts.push({ kind: 'text', value: raw.slice(textStart, valStart) });
                const rawVal = raw.slice(valStart, scanned.end);
                parts.push(
                  hasSecretInPicture(rawVal, decoded, run.ctx)
                    ? { kind: 'redacted-picture', rawLine: rawVal, decoded }
                    : { kind: 'picture', value: NOT_EXPORTED },
                );
                replaced = true;
                textStart = scanned.end;
                i = scanned.end < raw.length && raw.charCodeAt(scanned.end) === 0x22 ? scanned.end + 1 : scanned.end;
                continue;
              }
            }
            inString = true;
            i = valStart;
            continue;
          }
        }
      }
      inString = true;
      i++;
      continue;
    }
    if (c === 0x64 && raw.startsWith(DATA_URL, i) && tryDataUrl()) continue;
    i++;
  }
  if (!replaced) return textPieces(raw, run, where, group);
  if (textStart < raw.length) parts.push({ kind: 'text', value: raw.slice(textStart) });
  return redactParts(parts, run, where, group, true, false);
}

function textPieces(text: string, run: FileRun, where: string, group: string, shapes = true, field = false): string {
  return redactPieces([text], run.ctx, { where, group }, shapes, field).join('');
}

function redactParts(
  parts: readonly TextPart[],
  run: FileRun,
  where: string,
  group: string,
  shapes: boolean,
  field: boolean,
): string {
  return parts
    .map((part) => {
      if (part.kind === 'picture') return part.value;
      if (part.kind === 'redacted-picture') {
        recordPictureFindings(part.rawLine, part.decoded, run.ctx, { where, group });
        return NOT_EXPORTED;
      }
      return textPieces(part.value, run, where, group, shapes, field);
    })
    .join('');
}

function redactValue(
  value: unknown,
  run: FileRun,
  where: string,
  group: string,
  skip: ReadonlySet<object> = new Set(),
  readBrowserShot?: (callId: string) => Buffer | null,
): unknown {
  if (typeof value === 'string') return textPieces(value, run, where, group);
  const leaves: Leaf[] = [];
  const keys: Record<string, unknown>[] = [];
  collect(value, null, leaves, keys, run.pictures, skip, run.ctx, false, null, readBrowserShot);
  for (const leaf of leaves) {
    const opaque = leaf.key !== null && opaqueKey(leaf.key);
    const field = leaf.key !== null && isSecretName(leaf.key);
    if (leaf.parts !== undefined) {
      (leaf.holder as Record<string | number, unknown>)[leaf.prop] = redactParts(
        leaf.parts,
        run,
        where,
        group,
        !opaque,
        field,
      );
    } else {
      const text = (leaf.holder as Record<string | number, unknown>)[leaf.prop] as string;
      (leaf.holder as Record<string | number, unknown>)[leaf.prop] = textPieces(
        text,
        run,
        where,
        group,
        !opaque,
        field,
      );
    }
  }
  for (const holder of keys) renameKeys(holder, run, where, group);
  return value;
}

/** Keys hold paths at times (a map of files): they are redacted as text, in place, keeping the order. */
function renameKeys(holder: Record<string, unknown>, run: FileRun, where: string, group: string): void {
  const entries = Object.entries(holder);
  let changed = false;
  const next: Array<[string, unknown]> = [];
  for (const [key, item] of entries) {
    const put = textPieces(key, run, where, group, false);
    if (put !== key) changed = true;
    next.push([put, item]);
  }
  if (!changed) return;
  for (const key of Object.keys(holder)) delete holder[key];
  for (const [key, item] of next) if (!(key in holder)) holder[key] = item;
}

function parse(line: string): { ok: true; value: unknown } | { ok: false } {
  try {
    return { ok: true, value: JSON.parse(line) as unknown };
  } catch {
    return { ok: false };
  }
}

/** `Message 3`, or `Subagent 1a2b3c4d, message 3` under a label. */
export function messagePlace(label: string, n: number): string {
  return label === '' ? `Message ${n}` : `${label}, message ${n}`;
}

/** One file searched or redacted; the redacted text (also while scanning, unused there). */
export function processFile(file: SnapFile, run: FileRun): string {
  const group = file.groups.join('+');
  if (file.format === 'text') return textPieces(file.raw, run, file.label, group);
  if (file.format === 'json') {
    const parsed = parse(file.raw);
    if (!parsed.ok) return redactMalformedJson(file.raw, run, file.label, group);
    return `${JSON.stringify(redactValue(parsed.value, run, file.label, group), null, 2)}\n`;
  }
  const lines = file.raw.split('\n');
  if (lines.at(-1) === '') lines.pop();
  const values = lines.map((line) => (line.trim() === '' ? { ok: false as const } : parse(line)));
  const where: string[] = [];
  let message = 0;
  let userBefore = false;
  for (let i = 0; i < lines.length; i++) {
    const value = values[i]!;
    const user = value.ok && isUserChunk(value.value);
    if (user && !userBefore) message++;
    userBefore = user;
    where.push(file.messages ? messagePlace(file.label, Math.max(message, 1)) : `${file.label}, line ${i + 1}`);
  }
  const skip = new Set<object>();
  if (file.format === 'updates') {
    let i = 0;
    while (i < lines.length) {
      const first = values[i]!;
      const chunk = first.ok ? chunkOf(first.value) : null;
      if (chunk === null) {
        i++;
        continue;
      }
      const runContents: Record<string, unknown>[] = [chunk.content];
      let j = i + 1;
      while (j < lines.length) {
        const next = values[j]!;
        const nextChunk = next.ok ? chunkOf(next.value) : null;
        if (nextChunk === null || nextChunk.kind !== chunk.kind) break;
        runContents.push(nextChunk.content);
        j++;
      }
      const pieces = runContents.map((content) => content.text as string);
      const out = redactPieces(pieces, run.ctx, { where: where[i]!, group }, true, false);
      runContents.forEach((content, k) => {
        content.text = out[k];
        skip.add(content);
      });
      i = j;
    }
  }
  const readBrowserShot = file.format === 'updates' ? run.readBrowserShot : undefined;
  const out: string[] = [];
  for (let i = 0; i < lines.length; i++) {
    const value = values[i]!;
    if (!value.ok) {
      out.push(lines[i]!.trim() === '' ? lines[i]! : redactMalformedJson(lines[i]!, run, where[i]!, group));
      continue;
    }
    out.push(JSON.stringify(redactValue(value.value, run, where[i]!, group, skip, readBrowserShot)));
  }
  return out.length === 0 ? '' : `${out.join('\n')}\n`;
}
