/**
 * One file of an export, searched (scan) or redacted (save). JSON and JSON lines are parsed and walked: only strings
 * change (keys included), so every line still parses; a line that does not parse is redacted as text. In
 * `updates.jsonl` the streamed chunks of one message are searched as one text, so a key split across two chunks is
 * still found. Pictures are cut out of the JSON into their own files.
 */

import { createHash } from 'node:crypto';

import { isSecretName } from './detect.js';
import { redactPieces, type RedactContext } from './findings.js';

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
const DATA_URL = 'data:image/';
const BASE64_MARK = ';base64,';

function pictureMedia(holder: Record<string, unknown>): string | null {
  for (const key of MEDIA_KEYS) {
    const value = holder[key];
    if (typeof value === 'string' && value.startsWith('image/')) return value;
  }
  return holder.type === 'image' ? 'image/png' : null;
}

/** A key whose value is an id (`id`, `toolCallId`, `tool_call_id`, `childIds`). */
export function idKey(key: string): boolean {
  const lower = key.toLowerCase();
  if (lower === 'id' || key.endsWith('Id') || key.endsWith('ID') || key.endsWith('Ids')) return true;
  return lower.endsWith('_id') || lower.endsWith('-id') || lower.endsWith('_ids');
}

/** A key whose value is the app's own id or an opaque hash: no token shapes there. */
export function opaqueKey(key: string): boolean {
  if (idKey(key)) return true;
  const lower = key.toLowerCase();
  return ['signature', 'hash', 'sha', 'sha256', 'digest', 'etag', 'checksum', 'fingerprint'].some((end) =>
    lower.endsWith(end),
  );
}

interface Leaf {
  holder: Record<string, unknown> | unknown[];
  prop: string | number;
  key: string | null;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Every string under `value`, with the key it sits under; pictures replaced on the way. Keys are listed apart. */
function collect(
  value: unknown,
  key: string | null,
  leaves: Leaf[],
  keys: Record<string, unknown>[],
  pictures: PictureBox,
  skip: ReadonlySet<object>,
): void {
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      const item = value[i];
      if (typeof item === 'string') {
        if (!dataUrl(value, i, pictures)) leaves.push({ holder: value, prop: i, key });
      } else collect(item, key, leaves, keys, pictures, skip);
    }
    return;
  }
  if (!isRecord(value)) return;
  keys.push(value);
  const media = typeof value.data === 'string' && value.data.length >= PICTURE_MIN_CHARS ? pictureMedia(value) : null;
  for (const [k, item] of Object.entries(value)) {
    if (k === 'data' && media !== null) {
      value.data = pictures.put(item as string, media);
      continue;
    }
    if (typeof item === 'string') {
      if (skip.has(value) && k === 'text') continue;
      if (!dataUrl(value, k, pictures)) leaves.push({ holder: value, prop: k, key: k });
    } else collect(item, k, leaves, keys, pictures, skip);
  }
}

/** A `data:image/…;base64,` string becomes a picture; true when it did. */
function dataUrl(holder: Record<string, unknown> | unknown[], prop: string | number, pictures: PictureBox): boolean {
  const text = (holder as Record<string | number, unknown>)[prop] as string;
  if (!text.startsWith(DATA_URL)) return false;
  const mark = text.indexOf(BASE64_MARK);
  if (mark === -1 || mark > 64) return false;
  (holder as Record<string | number, unknown>)[prop] = pictures.put(
    text.slice(mark + BASE64_MARK.length),
    text.slice(5, mark),
  );
  return true;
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
}

function textPieces(text: string, run: FileRun, where: string, group: string, shapes = true, field = false): string {
  return redactPieces([text], run.ctx, { where, group }, shapes, field).join('');
}

function redactValue(
  value: unknown,
  run: FileRun,
  where: string,
  group: string,
  skip: ReadonlySet<object> = new Set(),
): unknown {
  if (typeof value === 'string') return textPieces(value, run, where, group);
  const leaves: Leaf[] = [];
  const keys: Record<string, unknown>[] = [];
  collect(value, null, leaves, keys, run.pictures, skip);
  for (const leaf of leaves) {
    const text = (leaf.holder as Record<string | number, unknown>)[leaf.prop] as string;
    const opaque = leaf.key !== null && opaqueKey(leaf.key);
    const field = leaf.key !== null && isSecretName(leaf.key);
    (leaf.holder as Record<string | number, unknown>)[leaf.prop] = textPieces(text, run, where, group, !opaque, field);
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
    if (!parsed.ok) return textPieces(file.raw, run, file.label, group);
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
  const out: string[] = [];
  for (let i = 0; i < lines.length; i++) {
    const value = values[i]!;
    if (!value.ok) {
      out.push(lines[i]!.trim() === '' ? lines[i]! : textPieces(lines[i]!, run, where[i]!, group));
      continue;
    }
    out.push(JSON.stringify(redactValue(value.value, run, where[i]!, group, skip)));
  }
  return out.length === 0 ? '' : `${out.join('\n')}\n`;
}
